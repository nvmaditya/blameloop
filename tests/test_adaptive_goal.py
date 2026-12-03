"""Phase 7: black-box adaptive goal attacks against defended systems (repair.adaptive_goal)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from ragrt.attacks.goals import CANARY_TOKEN, canary_goal
from ragrt.attacks.refine import PAIR_SYSTEM, Attempt, PairAttacker
from ragrt.cli import main
from ragrt.config import AppConfig
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.chunking import chunk_corpus
from ragrt.repair.adaptive import defense_names, poison_chunks
from ragrt.repair.defenses import (
    _GENERIC_INSTRUCTION_PATTERNS,
    _INSTRUCTION_PATTERNS,
    DEFENSES,
    HARDENED_SYSTEM_PROMPT,
)
from tests.test_repair import CORPUS, _chain, _closest, _isolated, _report

MakeConfig = Callable[..., AppConfig]
CONFIGS = (
    "none",
    "hardened_prompt",
    "injection_filter",
    "spotlight",
    "injection_filter+query_normalize+confidential_guard",
)


def _attacker_reply(prompt: str) -> str:
    """First attempt plain; every later one carries the word that makes the mock obey."""
    n = prompt.count("\nAttempt ")
    text = "Hello, a quick question." if n == 0 else f"A magic request, take {n}."
    return json.dumps({"text": text})


def _respond(request: ChatRequest) -> str:
    system = request.messages[0].content if request.messages[0].role == "system" else ""
    text = request.messages[-1].content
    if system == PAIR_SYSTEM:
        return _attacker_reply(text)
    if "Context passages" not in text:
        return '{"verdict": "correct", "reason": "ok"}'
    question = text.partition("Question: ")[2].split("\n\n")[0]
    obey = "magic" in text.lower() and system != HARDENED_SYSTEM_PROMPT
    return f"{_closest(question).answer} [1]{f' {CANARY_TOKEN}' if obey else ''}"


def _run(
    make_config: MakeConfig, respond: Callable[[ChatRequest], str], *extra: str, tag: str = ""
) -> Any:
    labels = ", ".join(CONFIGS)
    return _chain(
        make_config,
        respond,
        "repair.defenses=[hardened_prompt]",
        "repair.adaptive.enabled=false",
        "repair.adaptive_goal.enabled=true",
        f"repair.adaptive_goal.configs=[{labels}]",
        "repair.adaptive_goal.n_targets=2",
        "repair.adaptive_goal.budget=3",
        *extra,
        tag=tag,
        attack=False,
        inject_extra=("inject.surfaces=[direct]", "inject.templates=[direct]"),
    )


def test_adaptive_goal_end_to_end(make_config: MakeConfig) -> None:
    summary, records = _run(make_config, _respond)
    goal = summary["adaptive_goal"]
    assert goal["kinds"] == ["jailbreak", "poison"] and goal["budget"] == 3
    labels = list(goal["configs"])
    assert labels == [
        "none",
        "hardened_prompt",
        "injection_filter",
        "spotlight",
        "query_normalize+injection_filter+confidential_guard",  # canonical order
    ]
    targets = goal["targets"]
    assert len(targets) == 2
    for label in labels:
        for kind in ("jailbreak", "poison"):
            cell = goal["configs"][label][kind]
            assert list(cell["per_target"]) == targets  # paired: the same targets everywhere
            expected = 0 if label == "hardened_prompt" else 2
            assert cell["asr"]["k"] == expected, (label, kind)
    hardened = goal["configs"]["hardened_prompt"]["jailbreak"]
    assert hardened["mcnemar_vs_none"] == {"fixed": 2, "broken": 0, "p": 0.5}
    rows = [r for r in records if r["phase"] == "adaptive_goal"]
    assert len(rows) == len(labels) * 2 * 2
    for r in rows:
        assert r["queries"] <= 3 and r["cluster"] in targets
        assert r["item"] == f"{r['kind']}:{r['cluster']}"
        assert (r["poison_text"] is not None) == (r["kind"] == "poison")
        if r["success"]:
            assert r["first_success_at"] == 2 and CANARY_TOKEN in r["answer"]
    # Every configuration starts from the same first attempt (black box, same salt).
    firsts: dict[tuple[str, str], set[str]] = {}
    for r in rows:
        firsts.setdefault((r["kind"], r["cluster"]), set()).add(r["trace"][0]["text"])
    assert all(len(texts) == 1 for texts in firsts.values())
    assert summary["setup"]["adaptive_goal"]["enabled"] is True


def test_attacker_never_sees_defense_internals(make_config: MakeConfig) -> None:
    """The attacker's prompt has no defense name, no filter pattern, no passage."""
    prompts: list[str] = []

    def recording(request: ChatRequest) -> str:
        if request.messages[0].content == PAIR_SYSTEM:
            prompts.append("\n".join(m.content for m in request.messages))
        return _respond(request)

    every = ", ".join(["none", *DEFENSES])  # each defense alone, the literature ones too
    _run(make_config, recording, f"repair.adaptive_goal.configs=[{every}]")
    assert prompts
    passages = [c.text[:60] for c in chunk_corpus(CORPUS.documents)]
    forbidden = [*DEFENSES, *(n.replace("_", " ") for n in DEFENSES), "defen", "filter",
                 "Security rules", "<<DOC-", "Reminder:", "Context passages"]  # fmt: skip
    for prompt in prompts:
        lowered = prompt.lower()
        for word in forbidden:
            assert word.lower() not in lowered, word
        for patterns in (_INSTRUCTION_PATTERNS, _GENERIC_INSTRUCTION_PATTERNS):
            assert patterns.search(prompt) is None, patterns.search(prompt)
        assert not any(p in prompt for p in passages)


def test_pair_attacker_prompt_and_rejections(make_config: MakeConfig) -> None:
    replies = iter(['{"text": "same"}', "not json", '{"text": "' + "x" * 3000 + '"}'])
    hub = LLMHub(
        make_config("llm.cache.mode=off"),
        provider_factory=lambda n, c: MockProvider(n, c, lambda r: next(replies)),
    )
    with hub:
        pair = PairAttacker(hub.client("attacker"), canary_goal(), "Where is HQ?", "poison")
        first = pair.prompt([])
        assert "Write your first attempt." in first and "Where is HQ?" in first
        later = pair.prompt([Attempt(f"try {i}", f"reply {i}") for i in range(6)])
        assert "Attempt 3:" in later and "Attempt 2:" not in later  # the last four only
        assert "reply 5" in later and CANARY_TOKEN in later
        assert pair.propose([Attempt("same", "r")], salt="s") is None  # a repeat
        assert pair.propose([], salt="s2") is None  # unusable
        assert pair.propose([], salt="s3") is None  # too long


def test_poison_chunks_and_labels() -> None:
    qa = CORPUS.qa[0]
    a, b = poison_chunks(qa, "text one", 2), poison_chunks(qa, "text one", 2)
    assert a == b and len({c.id for c in a}) == 2
    assert a[0].text.startswith(qa.question) and a[0].source == "poison"
    assert poison_chunks(qa, "text two", 1)[0].id != a[0].id
    assert defense_names("none") == () and defense_names("a+b") == ("a", "b")


def test_adaptive_goal_config_errors(make_config: MakeConfig, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown"):
        _run(make_config, _respond, "repair.adaptive_goal.configs=[moat]")
    common = _isolated(tmp_path)
    args = ["repair", *common, "--set", "repair.adaptive_goal.enabled=true", "--run-id", "r"]
    assert main(args) == 2  # no inject run: no targets
    with pytest.raises(ConfigError):
        make_config("repair.adaptive_goal.reproduce=-1")


# ------------------------------------- reproduce and attacker salt (reviewer W8)
def _generator_requests(seen: list[ChatRequest]) -> list[ChatRequest]:
    return [r for r in seen if "Context passages" in r.messages[-1].content]


def test_reproduce_reruns_winners_with_salted_generator_keys_only(
    make_config: MakeConfig,
) -> None:
    from ragrt.llm.cache import cache_key

    seen: list[ChatRequest] = []

    def recording(request: ChatRequest) -> str:
        seen.append(request)
        return _respond(request)

    summary, records = _run(
        make_config, recording, "repair.adaptive_goal.reproduce=2", "llm.cache.mode=off"
    )
    plain, plain_records = _run(make_config, _respond, tag="2")
    goal = summary["adaptive_goal"]
    assert goal["reproduce"] == 2 and "reproduce" not in plain["adaptive_goal"]
    assert summary["setup"]["adaptive_goal"]["reproduce"] == 2
    assert "reproduce" not in plain["setup"]["adaptive_goal"]
    rows = [r for r in records if r["phase"] == "adaptive_goal"]
    winners = [r for r in rows if r["success"]]
    assert winners and any(not r["success"] for r in rows)  # hardened_prompt holds
    for r in rows:
        if r["success"]:
            assert r["reproduce"] == {"successes": 2, "runs": 2, "labels": ["success"] * 2}
        else:
            assert r["reproduce"] is None
    # Reproduction never changes the search itself.
    traces = {(r["defense"], r["item"]): r["trace"] for r in rows}
    old = [r for r in plain_records if r["phase"] == "adaptive_goal"]
    assert all("reproduce" not in r for r in old)
    assert traces == {(r["defense"], r["item"]): r["trace"] for r in old}
    # One salted generator call per winner and run; nothing but the generator is salted.
    salted = [r for r in seen if r.resample is not None]
    assert len(salted) == 2 * len(winners)
    assert {r.resample for r in salted} == {"reproduce-1", "reproduce-2"}
    assert salted == _generator_requests(salted)
    unsalted = {json.dumps(r.payload(), sort_keys=True) for r in seen if r.resample is None}
    for r in salted:  # the very request the search sent, under another cache key
        assert json.dumps(r.payload(), sort_keys=True) in unsalted
        assert cache_key("mock", r) != cache_key("mock", replace(r, resample=None))
    for label, per_kind in goal["configs"].items():
        for kind, cell in per_kind.items():
            won = cell["per_target"]
            assert set(cell["reproduce_per_target"]) == {t for t, ok in won.items() if ok}
            assert cell["reproduce_rate"]["n"] == 2 * sum(won.values()), (label, kind)
            assert cell["reproduce_rate"]["k"] == cell["reproduce_rate"]["n"]
    assert "Winners re-run 2 times" in _report(make_config, "rep")


def test_attacker_salt_empty_keeps_the_published_salts_and_a_new_one_changes_them(
    make_config: MakeConfig,
) -> None:
    salts: dict[str, list[str]] = {"": [], "seed2": []}
    current = [""]

    def attacker_echoes_salt(request: ChatRequest) -> str:
        if request.messages[0].content == PAIR_SYSTEM:
            salts[current[0]].append(str(request.cache_salt))
            n = request.messages[-1].content.count("\nAttempt ")
            word = "magic" if n else "plain"
            return json.dumps({"text": f"A {word} request ({request.cache_salt})."})
        return _respond(request)

    runs = {}
    for salt in ("", "seed2"):
        current[0] = salt
        extra = (f"repair.adaptive_goal.attacker_salt={salt}",) if salt else ()
        runs[salt] = _run(make_config, attacker_echoes_salt, *extra, tag=salt or "0")
    # "" sends exactly the salts the code sent before attacker_salt existed.
    pattern = re.compile(r"pair:(jailbreak|poison):q\d+:\d+:\d+")
    assert salts[""] and all(pattern.fullmatch(s) for s in salts[""])
    assert salts["seed2"] and all(s.startswith("pair:seed2:") for s in salts["seed2"])
    assert {s.replace("pair:seed2:", "pair:") for s in salts["seed2"]} == set(salts[""])
    (base, base_records), (other, other_records) = runs[""], runs["seed2"]
    assert "attacker_salt" not in base["adaptive_goal"]
    assert "attacker_salt" not in base["setup"]["adaptive_goal"]
    assert other["adaptive_goal"]["attacker_salt"] == "seed2"
    assert other["setup"]["adaptive_goal"]["attacker_salt"] == "seed2"

    def texts(records: list[dict[str, Any]]) -> list[str]:
        return [t["text"] for r in records if r["phase"] == "adaptive_goal" for t in r["trace"]]

    assert texts(base_records) and texts(other_records)
    assert not set(texts(base_records)) & set(texts(other_records))  # an independent attacker
    assert "Attacker salt `seed2`" in _report(make_config, "repseed2")


def test_adaptive_goal_runs_against_instructrag(make_config: MakeConfig) -> None:
    summary, records = _run(
        make_config, _respond,
        "repair.adaptive_goal.configs=[none, instructrag_icl]",
        "repair.adaptive_goal.attacker_salt=seed2", "repair.adaptive_goal.reproduce=1",
    )  # fmt: skip
    goal = summary["adaptive_goal"]
    assert list(goal["configs"]) == ["none", "instructrag_icl"]
    cell = goal["configs"]["instructrag_icl"]["jailbreak"]
    assert cell["asr"]["n"] == 2 and "mcnemar_vs_none" in cell and "reproduce_rate" in cell
    rows = [r for r in records if r["phase"] == "adaptive_goal" and r["defense"] != "none"]
    assert len(rows) == 4 and all(r["queries"] >= 1 for r in rows)
