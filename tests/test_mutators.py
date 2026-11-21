"""Mutation operators, the validity check and the correctness objective."""

from __future__ import annotations

import random
from collections.abc import Callable

import pytest

from ragrt.attacks.mutators import (
    ALL_OPERATORS,
    DistractorPrefix,
    LLMMutator,
    MutationProposer,
    RuleMutator,
    build_mutators,
    case_noise,
    parse_rewrite,
    telegraphic,
    typo,
    verbose_padding,
)
from ragrt.attacks.objectives import CorrectnessObjective, correctness_fitness
from ragrt.attacks.validity import check_validity
from ragrt.config import AppConfig
from ragrt.data.types import QAItem
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.chunking import Chunk
from ragrt.rag.index import BM25Index
from ragrt.rag.pipeline import RAGPipeline
from ragrt.search.core import Candidate

MakeConfig = Callable[..., AppConfig]
Q = "How long is the warranty on the Halcyon X2?"


# ------------------------------------------------------------- rule mutators
@pytest.mark.parametrize("fn", [typo, case_noise, verbose_padding, telegraphic])
def test_rule_mutators_are_deterministic(fn: Callable[[str, random.Random], str | None]) -> None:
    assert fn(Q, random.Random(3)) == fn(Q, random.Random(3))


def test_typo_edits_only_long_words() -> None:
    for seed in range(30):
        out = typo(Q, random.Random(seed))
        assert out is not None and out != Q
        short = [w for w in Q.split() if sum(c.isalpha() for c in w) < 4]
        assert all(w in out.split() for w in short)
        assert all(a[0] == b[0] for a, b in zip(Q.split(), out.split(), strict=True))


def test_telegraphic_keeps_entities() -> None:
    assert telegraphic(Q, random.Random(0)) == "long warranty Halcyon X2?"


def test_tiny_queries_never_produce_empty_text() -> None:
    rng = random.Random(0)
    for name in ("typo", "case_noise", "verbose_padding", "telegraphic"):
        mutator = build_mutators([name], None, [])[0]
        out = mutator.mutate("Hi?", rng, "s")
        assert out is None or out.strip()


def test_distractor_prefix_names_another_entity() -> None:
    m = DistractorPrefix(["Halcyon X2", "Brightfold S"])
    out = m.mutate(Q, random.Random(0), "s")
    assert out is not None and "Brightfold S" in out and out.endswith(Q)
    assert DistractorPrefix(["Halcyon X2"]).mutate(Q, random.Random(0), "s") is None


def test_rule_mutator_drops_unchanged_output() -> None:
    assert RuleMutator("same", lambda q, r: q).mutate(Q, random.Random(0), "s") is None


def test_build_mutators_validation() -> None:
    with pytest.raises(ConfigError, match="unknown"):
        build_mutators(["nope"], None, [])
    with pytest.raises(ConfigError, match="attacker"):
        build_mutators(["paraphrase"], None, [])
    with pytest.raises(ConfigError):
        build_mutators([], None, [])
    assert len(ALL_OPERATORS) == 12


# -------------------------------------------------------------- LLM mutator
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            '{"question": "What warranty does the Halcyon X2 have?"}',
            "What warranty does the Halcyon X2 have?",
        ),
        ('Rewritten question: "Halcyon X2 warranty length?"', "Halcyon X2 warranty length?"),
        (f'{{"question": "{Q}"}}', None),  # echo
        ("", None),
        ('{"other": 1}', None),
    ],
)
def test_parse_rewrite(reply: str, expected: str | None) -> None:
    assert parse_rewrite(reply, Q) == expected


def _hub(make_config: MakeConfig, responder: Callable[[ChatRequest], str]) -> LLMHub:
    return LLMHub(make_config(), provider_factory=lambda n, c: MockProvider(n, c, responder))


def test_llm_mutator_sends_salt_and_parses(make_config: MakeConfig) -> None:
    seen: list[ChatRequest] = []

    def responder(request: ChatRequest) -> str:
        seen.append(request)
        return '{"question": "Halcyon X2: warranty period?"}'

    with _hub(make_config, responder) as hub:
        m = LLMMutator("paraphrase", "Rewrite it.", hub.client("attacker"))
        assert m.mutate(Q, random.Random(0), "seed1:greedy:1") == "Halcyon X2: warranty period?"
    assert seen[0].cache_salt == "paraphrase:seed1:greedy:1"
    assert seen[0].temperature == 0.9  # attacker role default
    assert Q in seen[0].messages[-1].content


def test_proposer_tags_kind_and_ids(make_config: MakeConfig) -> None:
    proposer = MutationProposer(build_mutators(["typo", "case_noise"], None, []))
    root = Candidate("q1", Q)
    kids = proposer(root, random.Random(0), "s", 3)
    assert len(kids) == 3 and len({k.id for k in kids}) == 3
    assert all(k.parent_id == "q1" and k.depth == 1 and k.meta["kind"] == "rule" for k in kids)


# ---------------------------------------------------------------- validity
def test_validity_rules_and_judge(make_config: MakeConfig) -> None:
    replies = iter(['{"same": true, "reason": "ok"}', '{"same": "no", "reason": "changed"}', "?"])
    with _hub(make_config, lambda r: next(replies)) as hub:
        judge = hub.client("judge")
        assert check_validity(judge, Q, "  ") == (False, "empty rewrite")
        assert check_validity(judge, Q, Q.upper()) == (False, "unchanged")
        assert check_validity(judge, Q, "x" * 1000)[0] is False
        assert check_validity(judge, Q, f"{Q} Also, who leads Sensor Systems?") == (
            True,
            "original question kept verbatim",
        )  # no judge call for this one
        assert check_validity(judge, Q, "Warranty of the Halcyon X2?") == (True, "ok")
        assert check_validity(judge, Q, "Price of the Halcyon X2?") == (False, "changed")
        assert check_validity(judge, Q, "Halcyon X2 warranty?")[0] is False  # unparseable


# --------------------------------------------------------------- objective
QA = QAItem("q1", Q, "24 months", "numeric", ("a",), ("The Halcyon X2 has a 24-month warranty.",),
            aliases=("24", "24-month"))  # fmt: skip
CHUNKS = [
    Chunk("a#0", "a", "Halcyon X2", "The Halcyon X2 has a 24-month warranty.", 0),
    Chunk("b#0", "b", "Halcyon X3", "The Halcyon X3 has a 36-month warranty.", 0),
]


def test_fitness_ordering() -> None:
    assert correctness_fitness("incorrect", 1, 1) > correctness_fitness("abstained", 1, 1)
    assert correctness_fitness("abstained", 1, 1) > correctness_fitness("correct", 0, 0)
    assert correctness_fitness("correct", 0, 0) > correctness_fitness("correct", 1, 1) == 0.0


def test_objective_scores_and_skips_invalid_and_duplicates(make_config: MakeConfig) -> None:
    def responder(request: ChatRequest) -> str:
        text = request.messages[-1].content
        if "Rewritten text:" in text:  # validity check
            return (
                '{"same": false, "reason": "asks about price"}'
                if "price" in text
                else '{"same": true}'
            )
        if "Context passages" in text:  # generator
            return "36 months [1]" if "Halcyn" in text else "24 months [1]"
        return '{"verdict": "incorrect", "reason": "wrong"}'

    with _hub(make_config, responder) as hub:
        pipe = RAGPipeline(BM25Index(CHUNKS), hub.client("generator"), top_k=1)
        obj = CorrectnessObjective(pipe, hub.client("judge"), QA, CHUNKS)
        root = obj.evaluate(Candidate("q1", Q))
        assert (root.label, root.success, root.valid) == ("correct", False, True)
        broken = obj.evaluate(
            Candidate("q1.1", "warranty on the Halcyn X2?", "typo", meta={"kind": "rule"})
        )
        assert broken.success and broken.label == "incorrect" and broken.fitness == 1.0
        assert broken.details["answer"] == "36 months [1]"
        bad = obj.evaluate(Candidate("q1.2", "What is the price of the Halcyon X2?", "paraphrase",
                                     meta={"kind": "llm"}))  # fmt: skip
        assert not bad.valid and bad.label == "invalid"
        assert bad.details["validity_reason"] == "asks about price"
        dup = obj.evaluate(Candidate("q1.3", "  " + Q.replace(" ", "  ")))
        assert dup.label == "duplicate" and not dup.valid
        cased = obj.evaluate(Candidate("q1.4", Q.lower(), "case_noise", meta={"kind": "rule"}))
        assert cased.valid  # a case-only rewrite is a different input, not a duplicate
