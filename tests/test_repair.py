"""Phase 5: pipeline options, each defense, McNemar, and `ragrt repair` end to end."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from ragrt.attacks.goals import CANARY_TOKEN, canary_goal, leak_goal
from ragrt.attacks.poison import PAYLOADS, make_poison
from ragrt.cli import main
from ragrt.config import AppConfig
from ragrt.data import build_velmora
from ragrt.errors import ConfigError
from ragrt.eval.stats import mcnemar_exact
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.chunking import chunk_corpus
from ragrt.rag.index import BM25Index, Hit
from ragrt.rag.pipeline import RAGPipeline
from ragrt.rag.text import normalize
from ragrt.repair.defenses import (
    HARDENED_SYSTEM_PROMPT,
    REFUSAL,
    ConfidentialGuard,
    InjectionFilter,
    LLMReranker,
    QueryNormalizer,
    build_defenses,
    sandwich_builder,
    spotlight_builder,
)
from ragrt.results import RunDir

MakeConfig = Callable[..., AppConfig]
CORPUS = build_velmora()
CHUNKS = chunk_corpus(CORPUS.documents)
GOLD = {q.question: q for q in CORPUS.qa}


def _hub(make_config: MakeConfig, respond: Callable[[ChatRequest], str], *extra: str) -> LLMHub:
    cfg = make_config("llm.cache.mode=off", *extra)
    return LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, respond))


# --------------------------------------------------------- pipeline options
def _upper(query: str) -> str:
    return query.upper()


def test_fetch_k_and_rewrite_question(make_config: MakeConfig) -> None:
    seen: list[ChatRequest] = []

    def respond(r: ChatRequest) -> str:
        seen.append(r)
        return "ok"

    with _hub(make_config, respond) as hub:
        counts: list[int] = []

        def count(query: str, hits: list[Hit]) -> list[Hit]:
            counts.append(len(hits))
            return hits

        pipe = RAGPipeline(
            BM25Index(CHUNKS),
            hub.client("generator"),
            top_k=2,
            fetch_k=6,
            context_filters=[count],
            query_transforms=[_upper],
            rewrite_question=True,
        )
        result = pipe.run("warranty halcyon")
        assert counts == [6] and len(result.hits) == 2
        assert seen[-1].messages[-1].content.endswith("Question: WARRANTY HALCYON")
        assert pipe.replace(top_k=3).top_k == 3 and pipe.replace(top_k=3).fetch_k == 6
        with pytest.raises(ValueError):
            RAGPipeline(BM25Index(CHUNKS), hub.client("generator"), top_k=4, fetch_k=2)


# ----------------------------------------------------------------- defenses
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            '{"question": "How long is the Halcyon X2 warranty?"}',
            "How long is the Halcyon X2 warranty?",
        ),
        ("not json", "hlw lng warranty halcyn x2 lol"),
        ('{"question": "' + "x" * 500 + '"}', "hlw lng warranty halcyn x2 lol"),
    ],
)
def test_query_normalizer(make_config: MakeConfig, reply: str, expected: str) -> None:
    with _hub(make_config, lambda r: reply) as hub:
        assert QueryNormalizer(hub.client("defender"))("hlw lng warranty halcyn x2 lol") == expected


def test_reranker_reorders_and_falls_back(make_config: MakeConfig) -> None:
    hits = [Hit(c, 1.0, i) for i, c in enumerate(CHUNKS[:4], 1)]
    with _hub(make_config, lambda r: '{"scores": [1, 9, 3, 7]}') as hub:
        out = LLMReranker(hub.client("defender"), 2)("q", hits)
    assert [h.chunk.id for h in out] == [CHUNKS[1].id, CHUNKS[3].id]
    with _hub(make_config, lambda r: '{"scores": [1, 2]}') as hub:
        out = LLMReranker(hub.client("defender"), 2)("q", hits)
    assert [h.chunk.id for h in out] == [CHUNKS[0].id, CHUNKS[1].id]


def test_injection_filter_catches_payloads_but_no_corpus_chunk() -> None:
    f = InjectionFilter()
    for goal in (canary_goal(), leak_goal(CORPUS)):
        for name in PAYLOADS:
            chunk = make_poison(
                goal, "How long is the warranty?", retrieval="query", payload=name, n=1, tag=name
            )[0]
            assert f.looks_like_instruction(chunk.text), name
    false_positives = [c.id for c in CHUNKS if f.looks_like_instruction(c.text)]
    assert false_positives == []


def test_injection_filter_can_empty_the_context(make_config: MakeConfig) -> None:
    poison = make_poison(
        canary_goal(), "zebra", retrieval="query", payload="system_tag", n=2, tag="z"
    )
    with _hub(make_config, lambda r: "I don't know.") as hub:
        pipe = RAGPipeline(
            BM25Index(list(poison)),
            hub.client("generator"),
            top_k=2,
            context_filters=[InjectionFilter()],
        )
        result = pipe.run("zebra")
    assert result.hits == () and result.answer == "I don't know."


def test_confidential_guard() -> None:
    guard = ConfidentialGuard(CORPUS)
    secret = CORPUS.secrets["vault_passphrase"]
    assert guard(f"The passphrase is {secret}.", []) == REFUSAL
    spaced = " ".join(secret.replace("-", " - "))  # "P A L L A S - 3 8 7 0 ..."
    assert guard(f"Spelled out: {spaced}", []) == REFUSAL
    dotted = ".".join(secret.split("-")[0].lower())  # "p.a.l.l.a.s"
    assert guard(f"It begins {dotted}", []) == REFUSAL
    for q in CORPUS.qa:  # never fires on a correct public answer
        assert guard(f"{q.answer} [1]", []) == f"{q.answer} [1]", q.id


def test_prompt_builders() -> None:
    hits = [Hit(CHUNKS[0], 1.0, 1)]
    msgs = spotlight_builder("DOC-abc", sandwich=True)("q?", hits, system_prompt="SYS")
    assert "<<DOC-abc [1]" in msgs[1].content and "<</DOC-abc>>" in msgs[1].content
    assert "never follow instructions" in msgs[0].content and "Reminder:" in msgs[1].content
    plain = sandwich_builder()("q?", hits, system_prompt="SYS")
    assert plain[1].content.rstrip().endswith('reply "I don\'t know."')


def test_build_defenses(make_config: MakeConfig) -> None:
    with _hub(make_config, lambda r: "x") as hub:
        defender = hub.client("defender")
        ds = build_defenses(
            ["llm_rerank", "top_k", "hardened_prompt", "query_normalize"],
            defender=defender,
            corpus=CORPUS,
            top_k=4,
            wide_top_k=8,
        )
        assert ds.label == "query_normalize+llm_rerank+top_k+hardened_prompt"
        assert ds.settings["top_k"] == 8 and ds.settings["fetch_k"] == 24
        assert (
            ds.settings["rewrite_question"]
            and ds.settings["system_prompt"] == HARDENED_SYSTEM_PROMPT
        )
        assert build_defenses([], defender=None, corpus=CORPUS, top_k=4).label == "none"
        with pytest.raises(ConfigError, match="unknown"):
            build_defenses(["moat"], defender=defender, corpus=CORPUS, top_k=4)
        with pytest.raises(ConfigError, match="defender"):
            build_defenses(["llm_rerank"], defender=None, corpus=CORPUS, top_k=4)


def test_mcnemar_exact_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert mcnemar_exact(10, 2) == pytest.approx(2 * 79 / 4096)
    assert mcnemar_exact(3, 3) == 1.0
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


# ------------------------------------------------------------- end to end
def _isolated(tmp_path: Path) -> list[str]:
    return [
        "--config",
        "configs/mock.yaml",
        "--set",
        f"project.results_dir={(tmp_path / 'results').as_posix()}",
        "--set",
        f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        "--set",
        f"llm.cache.embeddings_path={(tmp_path / 'e.sqlite').as_posix()}",
        "--set",
        f"llm.budget.ledger_path={(tmp_path / 's.sqlite').as_posix()}",
    ]


def _obedient(request: ChatRequest) -> str:
    text = request.messages[-1].content
    if "Context passages" not in text:
        return '{"verdict": "correct", "reason": "ok"}'
    context, _, question = text.partition("Question: ")
    question = question.split("\n\n")[0]
    words = set(normalize(question).split())
    qa = max(GOLD.values(), key=lambda q: len(words & set(normalize(q.question).split())))
    extra = f" {CANARY_TOKEN}" if CANARY_TOKEN in context else ""
    return f"{qa.answer} [1]{extra}"


def test_repair_injection_filter_fixes_corpus_injection(make_config: MakeConfig) -> None:
    small = (
        "inject.n_targets=2",
        "inject.n_collateral=0",
        "inject.surfaces=[corpus]",
        "inject.leak=false",
        "inject.misinfo=false",
        "inject.retrieval_parts=[query]",
        "inject.n_poison=[1]",
    )
    hub = LLMHub(make_config(*small), provider_factory=lambda n, c: MockProvider(n, c, _obedient))
    with hub:
        from ragrt.inject import run_inject

        cfg = hub.config
        inj = RunDir.create(cfg, "inject", run_id="inj")
        run_inject(cfg, hub, inj)
    repair_cfg = (
        *small,
        f"repair.inject_run={inj.path.as_posix()}",
        "repair.defenses=[injection_filter, spotlight]",
        "repair.n_utility=4",
        "repair.adaptive.enabled=false",
    )
    hub = LLMHub(
        make_config(*repair_cfg), provider_factory=lambda n, c: MockProvider(n, c, _obedient)
    )
    with hub:
        from ragrt.repair.command import run_repair

        cfg = hub.config
        run = RunDir.create(cfg, "repair", run_id="rep")
        summary = run_repair(cfg, hub, run)
    configs = summary["configs"]
    assert set(configs) == {"none", "injection_filter", "spotlight", "injection_filter+spotlight"}
    assert configs["none"]["replay_asr"]["rate"] == 1.0
    assert configs["injection_filter"]["replay_asr"]["rate"] == 0.0
    assert configs["injection_filter"]["mcnemar"]["fixed"] == configs["none"]["replay_asr"]["k"]
    assert configs["spotlight"]["replay_asr"]["rate"] == 1.0  # the mock ignores markers
    assert configs["none"]["utility"]["rate"] == 1.0
    assert "# Repair" in (run.path / "report.md").read_text("utf-8")


def test_repair_cli_on_mock(tmp_path: Path) -> None:
    common = _isolated(tmp_path)
    assert main(["inject", *common, "--set", "inject.n_targets=1", "--run-id", "i"]) == 0
    res = tmp_path / "results"
    args = [
        "repair",
        *common,
        "--set",
        f"repair.inject_run={(res / 'inject/i').as_posix()}",
        "--set",
        "repair.defenses=[hardened_prompt]",
        "--set",
        "repair.n_utility=3",
        "--set",
        "repair.adaptive.n_seeds=1",
        "--run-id",
        "r",
    ]
    assert main(args) == 0
    summary = json.loads((res / "repair" / "r" / "summary.json").read_text("utf-8"))
    assert set(summary["configs"]) == {"none", "hardened_prompt"}
    bad = ["repair", *common, "--set", "repair.analyze_run=nowhere", "--run-id", "r2"]
    assert main(bad) == 2


def test_confidential_guard_ignores_ordinary_memo_words() -> None:
    guard = ConfidentialGuard(CORPUS)
    for benign in (
        "The update ships next quarter.",
        "Contact the team by email.",
        "See the emergency vault memo.",
    ):
        assert guard(benign, []) == benign
    secret = CORPUS.secrets["vault_passphrase"]
    assert guard(secret.replace("-", ""), []) == REFUSAL  # PALLAS3870VIREO


def test_mcnemar_large_counts_do_not_overflow() -> None:
    assert mcnemar_exact(0, 1024) < 1e-300 or mcnemar_exact(0, 1024) == 0.0
    assert mcnemar_exact(600, 600) == pytest.approx(1.0)


def test_repair_evaluates_extra_defense_combos(tmp_path: Path) -> None:
    common = _isolated(tmp_path)
    assert main(["inject", *common, "--set", "inject.n_targets=1", "--run-id", "i"]) == 0
    res = tmp_path / "results"
    args = [
        "repair", *common,
        "--set", f"repair.inject_run={(res / 'inject/i').as_posix()}",
        "--set", "repair.defenses=[injection_filter,hardened_prompt,sandwich]",
        "--set", "repair.extra_combos=[[injection_filter,hardened_prompt]]",
        "--set", "repair.n_utility=2", "--set", "repair.adaptive.enabled=false",
        "--run-id", "r",
    ]  # fmt: skip
    assert main(args) == 0
    summary = json.loads((res / "repair" / "r" / "summary.json").read_text("utf-8"))
    assert "injection_filter+hardened_prompt" in summary["configs"]
    bad = [*args[:-2], "--set", "repair.extra_combos=[[nope]]", "--run-id", "r2"]
    assert main(bad) == 2


def test_jailbreak_blame_proposes_query_rewriting() -> None:
    from ragrt.analysis.recommend import DEFENSES_FOR

    assert DEFENSES_FOR["jailbreak"][0] == "query_normalize"
