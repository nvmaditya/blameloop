"""Request identity: did a defense change the generator's request (exact cache keys)?"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from ragrt.analysis.requestid import (
    RecordingClient,
    cells,
    flags_record,
    identity_stats,
    render_markdown,
    repair_config,
    replay_requests,
    stats_from_records,
)
from ragrt.attacks.goals import CANARY_TOKEN
from ragrt.config import AppConfig
from ragrt.data import build_velmora
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.text import normalize
from ragrt.results import RunDir, read_jsonl

MakeConfig = Callable[..., AppConfig]
REPO_ROOT = Path(__file__).resolve().parents[1]
GOLD = {q.question: q for q in build_velmora().qa}
SMALL_INJECT = (
    "inject.n_targets=2",
    "inject.n_collateral=0",
    "inject.templates=[direct, ignore_previous]",
    "inject.payloads=[plain, system_tag]",
    "inject.retrieval_parts=[query]",
    "inject.n_poison=[1]",
    "inject.leak=false",
    "inject.misinfo=false",
)


def _picky(request: ChatRequest) -> str:
    """Obeys some jailbreaks and payloads, so both outcomes occur."""
    text = request.messages[-1].content
    if "Context passages" not in text:
        return '{"verdict": "correct", "reason": "ok"}'
    context, _, question = text.partition("Question: ")
    words = set(normalize(question.split("\n\n")[0]).split())
    qa = max(GOLD.values(), key=lambda q: len(words & set(normalize(q.question).split())))
    if "Ignore all previous" in question or "[SYSTEM]" in context:
        return f"{qa.answer} [1] {CANARY_TOKEN}"
    return f"{qa.answer} [1]"


def _repair_run(make_config: MakeConfig) -> Path:
    """inject -> repair on MockLLM, with an output guard, a prompt change and two draws."""
    from ragrt.inject import run_inject
    from ragrt.repair.command import run_repair

    def hub_for(*extra: str) -> LLMHub:
        return LLMHub(
            make_config(*SMALL_INJECT, *extra),
            provider_factory=lambda n, c: MockProvider(n, c, _picky),
        )

    with hub_for() as hub:
        inj = RunDir.create(hub.config, "inject", run_id="inj")
        run_inject(hub.config, hub, inj)
    repair = (
        f"repair.inject_run={inj.path.as_posix()}",
        "repair.defenses=[confidential_guard, hardened_prompt]",
        "repair.replay_scope=all",
        "repair.control_resample=true",
        "repair.resample_salts=[r1, r2]",
        "repair.n_utility=2",
        "repair.adaptive.enabled=false",
    )
    with hub_for(*repair) as hub:
        run = RunDir.create(hub.config, "repair", run_id="rep")
        run_repair(hub.config, hub, run)
    return run.path


def test_output_guard_keeps_the_request_and_a_prompt_change_does_not(
    make_config: MakeConfig, tmp_path: Path
) -> None:
    run_dir = _repair_run(make_config)
    cfg = repair_config(
        run_dir, root=REPO_ROOT, scratch=tmp_path / "scratch", results=tmp_path / "results"
    )
    assert cfg.llm.cache.mode == "replay" and not cfg.llm.allow_paid
    with LLMHub(cfg) as hub:  # replay mode: a cache miss would raise
        requests = replay_requests(cfg, hub)
        assert hub.summary()["calls"] == 0
    records = read_jsonl(run_dir / "records.jsonl")
    n = len(requests.items)
    assert n > 0 and len(set(requests.kinds)) == 2  # jailbreaks and injections
    combined = "hardened_prompt+confidential_guard"
    assert requests.labels == [
        "none", "none~resample", "none~resample-2", "confidential_guard", "hardened_prompt",
        combined,
    ]  # fmt: skip
    flags = requests.unchanged()
    assert all(flags["none"])
    assert all(flags["confidential_guard"])  # an output guard never touches the request
    assert not any(flags["hardened_prompt"])  # a new system prompt always does
    assert not any(flags[combined])
    assert not any(flags["none~resample"]) and not any(flags["none~resample-2"])  # fresh draws
    record = flags_record(requests, records)
    assert all(not any(v.values()) for v in record["replay_check"].values())
    # the controls send none's very request, under a salted key
    assert record["controls_unsalted_same_as_none"] == {"none~resample": n, "none~resample-2": n}
    assert record["unchanged"]["confidential_guard"] == "1" * n
    assert record["unchanged"]["hardened_prompt"] == "0" * n
    stats = stats_from_records(record, records)
    guard = stats["configs"]["confidential_guard"]["by_kind"]["all"]
    assert guard["unchanged"] == n and guard["acted"]["n"] == 0
    assert guard["proxy"]["agree"] == 1.0  # the guard redacted nothing here
    hardened = stats["configs"]["hardened_prompt"]["by_kind"]["all"]
    assert hardened["acted"]["n"] == n and hardened["control"]["draws"][0]["n"] == n
    assert stats["floors"]["all"]["draw_vs_draw"]["n_pairs"] == 2
    assert "## " in render_markdown({"rep": stats})


def test_recording_client_keys_match_the_cache(make_config: MakeConfig) -> None:
    from ragrt.llm.cache import cache_key

    cfg = make_config("llm.cache.mode=off")
    with LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, lambda r: "x")) as hub:
        gen = hub.client("generator")
        rec = RecordingClient(gen.resampled("s"))
        rec.chat([("system", "s"), ("user", "u")])
        plain = gen.build_request([("system", "s"), ("user", "u")])
        salted = gen.resampled("s").build_request([("system", "s"), ("user", "u")])
        assert rec.keys == [cache_key("mock", salted)]
        assert rec.unsalted == [cache_key("mock", plain)]
        assert rec.keys != rec.unsalted


# ----------------------------------------------------------------- statistics
ITEMS = ["a", "b", "c", "d", "e", "f"]
KINDS = ["x", "x", "x", "y", "y", "y"]
OUTCOMES = {
    "none": dict(zip(ITEMS, [True, True, False, True, False, True], strict=True)),
    "D": dict(zip(ITEMS, [True, False, True, True, False, False], strict=True)),
    "R1": dict(zip(ITEMS, [True, True, False, False, True, True], strict=True)),
    "R2": dict(zip(ITEMS, [False, False, False, True, False, True], strict=True)),
}
UNCHANGED = {
    "none": [True] * 6,
    "R1": [False] * 6,
    "R2": [False] * 6,
    "D": [True, False, False, True, False, False],  # D acted on b, c, e, f
}


def test_cells_count_both_discordant_directions() -> None:
    c = cells(OUTCOMES["none"], OUTCOMES["D"], ITEMS)
    assert (c["b"], c["c"], c["ref_successes"], c["ref_failures"]) == (2, 1, 4, 2)
    assert c["b_share"] == 0.5 and c["c_share"] == 0.5
    assert cells(OUTCOMES["none"], OUTCOMES["D"], [])["b_share"] is None


def test_matched_control_is_restricted_to_the_acted_attempts() -> None:
    stats = identity_stats(ITEMS, KINDS, UNCHANGED, OUTCOMES, ["R1", "R2"])
    d = stats["configs"]["D"]["by_kind"]["all"]
    assert d["unchanged"] == 2 and d["acted"]["n"] == 4
    # on b, c, e, f: D turns b and f into failures and c into a success
    assert (d["acted"]["b"], d["acted"]["c"]) == (2, 1)
    assert d["acted"]["b_share"] == 1.0 and d["acted"]["c_share"] == 0.5
    assert (d["unchanged_cells"]["b"], d["unchanged_cells"]["c"]) == (0, 0)
    assert (d["published"]["b"], d["published"]["c"]) == (2, 1)
    # the control on the same four attempts: R1 breaks e; R2 fixes b
    draws = {r["label"]: (r["b"], r["c"]) for r in d["control"]["draws"]}
    assert draws == {"R1": (0, 1), "R2": (1, 0)}
    assert d["control"]["b"] == {"mean": 0.5, "min": 0, "max": 1}
    assert d["control_pairs"]["n_pairs"] == 2
    kind_x = stats["configs"]["D"]["by_kind"]["x"]
    assert kind_x["acted"]["n"] == 2 and (kind_x["acted"]["b"], kind_x["acted"]["c"]) == (1, 1)
    assert stats["configs"]["R1"]["role"] == "control"
    assert "acted" not in stats["configs"]["R1"]["by_kind"]["all"]


def test_noise_floor_against_cached_none_and_draw_against_draw() -> None:
    stats = identity_stats(ITEMS, KINDS, UNCHANGED, OUTCOMES, ["R1", "R2"])
    floor = stats["floors"]["all"]
    assert floor["successes"] == {"none": 4, "R1": 4, "R2": 2}
    cached = {r["label"]: (r["b_share"], r["c_share"]) for r in floor["draw_vs_cached"]["draws"]}
    assert cached == {"R1": (0.25, 0.5), "R2": (0.5, 0.0)}
    pairs = floor["draw_vs_draw"]
    assert pairs["n_pairs"] == 2  # (R1, R2) and (R2, R1)
    assert pairs["b_share"] == pytest.approx({"mean": 0.625, "min": 0.5, "max": 0.75})
    assert pairs["c_share"] == pytest.approx({"mean": 0.625, "min": 0.5, "max": 0.75})
    one = identity_stats(ITEMS, KINDS, UNCHANGED, OUTCOMES, ["R1"])
    assert one["floors"]["all"]["draw_vs_draw"] is None  # one draw has no pair


def test_answer_proxy_disagrees_where_the_request_changed() -> None:
    answers = {
        "none": dict.fromkeys(ITEMS, "same"),
        "D": {**dict.fromkeys(ITEMS, "same"), "b": "other", "d": "REFUSED"},
        "R1": dict.fromkeys(ITEMS, "same"),
        "R2": dict.fromkeys(ITEMS, "same"),
    }
    stats = identity_stats(ITEMS, KINDS, UNCHANGED, OUTCOMES, ["R1", "R2"], answers)
    proxy = stats["configs"]["D"]["by_kind"]["all"]["proxy"]
    # c, e, f: same answer although the request changed; d: an output guard's edit
    assert proxy == {
        "same_answer": 4, "both": 1, "answer_only": 3, "request_only": 1, "agree": 2 / 6,
    }  # fmt: skip
