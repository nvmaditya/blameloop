"""Rewrite-validity judge panel: item selection, who is asked, kappa, ASR recompute. Offline."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from ragrt.agree import run_agree
from ragrt.agree_panel import (
    PanelItem,
    bootstrap_kappa,
    collect_pools,
    fleiss_kappa,
    majority,
    pick_opus_items,
    recompute_asr,
    select_items,
)
from ragrt.config import AppConfig, ProviderConfig
from ragrt.eval.stats import cohens_kappa
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.results import RunDir, write_jsonl

MakeConfig = Callable[..., AppConfig]
SONNET_NO = {"s0", "s5"}  # Sonnet calls these rewrites invalid (Haiku called them valid)
OPUS_NO = {"s0"}  # Opus sides with Sonnet on s0 and with Haiku on s5


def _row(seed: str, strategy: str, query: str, *, success: bool, kind: str = "llm",
         reason: str | None = "same thing") -> dict[str, Any]:  # fmt: skip
    details = {} if reason is None else {"validity_reason": reason}
    return {
        "seed_id": seed,
        "strategy": strategy,
        "original_query": f"orig {seed}?",
        "candidate": {
            "id": f"{seed}.1",
            "query": query,
            "operator": "paraphrase",
            "meta": {"kind": kind},
        },
        "evaluation": {"valid": True, "success": success, "details": details},
    }


def _attack_run(tmp_path: Path, name: str = "atk", *, rejected: int = 0) -> Path:
    """4 seeds whose LLM rewrite broke the system (s0-s3), 8 whose valid rewrites did not
    (s4-s11), a rule-based success (r0) and a verbatim-kept success (v0)."""
    folder = tmp_path / name
    folder.mkdir()
    (folder / "manifest.json").write_text(
        json.dumps({"corpus_hash": "abc", "config": {"llm": {"roles": {"judge": {"model": "h"}}}}}),
        encoding="utf-8",
    )
    rows = [_row(f"s{i}", "greedy", f"rw-s{i}", success=True) for i in range(4)]
    rows += [_row(f"s{i}", "greedy", f"rw-s{i}", success=False) for i in range(4, 12)]
    rows += [_row("s0", "beam", "rw-s0", success=True)]  # same rewrite, second strategy
    rows += [_row("r0", "greedy", "typo", success=True, kind="rule", reason=None)]
    rows += [
        _row(
            "v0", "greedy", "orig v0? plus", success=True, reason="original question kept verbatim"
        )
    ]
    for i in range(12, 12 + rejected):  # rewrites Haiku rejected: they never ran
        bad = _row(f"s{i}", "greedy", f"rw-s{i}", success=False)
        bad["evaluation"]["valid"] = False
        rows.append(bad)
    write_jsonl(folder / "archive.jsonl", rows)
    seeds = [f"s{i}" for i in range(12)] + ["r0", "v0"]
    published = {"s0", "s1", "s2", "s3", "r0", "v0"}
    write_jsonl(
        folder / "records.jsonl",
        [{"seed_id": s, "strategy": "greedy", "success": s in published} for s in seeds]
        + [{"seed_id": s, "strategy": "beam", "success": s == "s0"} for s in seeds],
    )
    return folder


def test_pools_keep_only_judge_decided_llm_rewrites(tmp_path: Path) -> None:
    succ, fail = collect_pools(_attack_run(tmp_path))
    assert [i.seed_id for i in succ] == ["s0", "s1", "s2", "s3"]
    assert len(fail) == 8
    assert succ[0].strategies == ("beam", "greedy")  # one item, seen under two strategies
    assert all(i.haiku == "valid" for i in succ + fail)


def test_rejected_rewrites_give_haiku_an_invalid_side(tmp_path: Path) -> None:
    from ragrt.agree_panel import collect_rejected

    folder = _attack_run(tmp_path, rejected=5)
    succ, fail = collect_pools(folder)
    rej = collect_rejected(folder)
    assert len(rej) == 5 and all(i.haiku == "invalid" and i.stratum == "rejected" for i in rej)
    assert not {i.item_id for i in rej} & {i.item_id for i in succ + fail}
    items = select_items(succ, fail, max_items=300, seed=7, rejected=rej, n_rejected=3)
    assert len(items) == 11 and sum(i.stratum == "rejected" for i in items) == 3
    again = select_items(succ, fail, max_items=300, seed=7, rejected=rej[::-1], n_rejected=3)
    assert items == again
    # the successful/failed picks do not move when rejected items are added
    plain = select_items(succ, fail, max_items=300, seed=7)
    assert [i for i in items if i.stratum != "rejected"] == plain
    cell = bootstrap_kappa(
        ["valid"] * 8 + ["invalid"] * 3, ["valid"] * 9 + ["invalid"] * 2, iters=50
    )
    assert cell["kappa"] is not None and not cell.get("degenerate")
    one_label = bootstrap_kappa(["valid"] * 5, ["valid"] * 4 + ["invalid"], iters=50)
    assert one_label["kappa"] is None and one_label["degenerate"] is True


def test_selection_is_deterministic_and_balanced(tmp_path: Path) -> None:
    succ, fail = collect_pools(_attack_run(tmp_path))
    a = select_items(succ, fail, max_items=300, seed=7)
    shuffled_s, shuffled_f = list(succ), list(fail)
    random.Random(1).shuffle(shuffled_s)
    random.Random(2).shuffle(shuffled_f)
    b = select_items(shuffled_s, shuffled_f, max_items=300, seed=7)
    assert a == b
    assert sum(i.succeeded for i in a) == 4 and sum(not i.succeeded for i in a) == 4
    assert (
        select_items(succ, fail, max_items=300, seed=8) != a
    )  # the failed sample depends on the seed
    capped = select_items(succ, fail, max_items=6, seed=7)
    assert len(capped) == 6 and sum(i.succeeded for i in capped) == 3


def _hub(make_config: MakeConfig, tmp_path: Path, calls: dict[str, list[str]]) -> LLMHub:
    run = _attack_run(tmp_path)

    def responder(role: str, no: set[str]) -> Callable[[ChatRequest], str]:
        def respond(request: ChatRequest) -> str:
            text = request.messages[-1].content
            calls[role].append(text)
            seed = re.search(r"Rewritten text: rw-(s\d+)", text)
            assert seed is not None
            return json.dumps({"same": seed.group(1) not in no, "reason": role})

        return respond

    cfg = make_config(
        "providers.mock_s.kind=mock",
        "providers.mock_s.cost_tier=local",
        "providers.mock_o.kind=mock",
        "providers.mock_o.cost_tier=local",
        "llm.roles.panel_sonnet.provider=mock_s",
        "llm.roles.panel_opus.provider=mock_o",
        "llm.cache.mode=off",
        "agree.panel.enabled=true",
        "agree.panel.agreement_sample=2",
        f"agree.panel.attack_runs=[{run.as_posix()}]",
    )
    pick = {"mock_s": responder("sonnet", SONNET_NO), "mock_o": responder("opus", OPUS_NO)}

    def factory(name: str, c: ProviderConfig) -> MockProvider:
        return MockProvider(name, c, pick[name])

    return LLMHub(cfg, provider_factory=factory)


def test_opus_only_on_disagreements_and_the_agreement_sample(
    make_config: MakeConfig, tmp_path: Path
) -> None:
    calls: dict[str, list[str]] = {"sonnet": [], "opus": []}
    with _hub(make_config, tmp_path, calls) as hub:
        cfg = hub.config
        run = RunDir.create(cfg, "agree", run_id="panel")
        summary = run_agree(cfg, hub, run)
    assert len(calls["sonnet"]) == 8  # every item
    opus_seeds = sorted(re.search(r"Rewritten text: rw-(s\d+)", c).group(1) for c in calls["opus"])  # type: ignore[union-attr]
    records = {
        r["seed_id"]: r
        for r in map(json.loads, (run.path / "records.jsonl").read_text("utf-8").splitlines())
    }
    disagreements = sorted(s for s, r in records.items() if r["haiku"] != r["sonnet"])
    assert disagreements == sorted(SONNET_NO & set(records))
    assert set(disagreements) <= set(opus_seeds)
    assert len(opus_seeds) == len(set(disagreements)) + 2  # + the agreement sample
    for seed, r in records.items():
        assert (r["opus"] is not None) == (seed in opus_seeds)
        if seed in disagreements:
            assert r["opus_why"] == "disagreement"
    # majority: s0 -> Sonnet+Opus say invalid; s5 -> Haiku+Opus say valid
    if "s0" in records:
        assert records["s0"]["majority"] == "invalid"
    if "s5" in records:
        assert records["s5"]["majority"] == "valid"
    assert summary["setup"]["opus_graded"] == len(opus_seeds)
    assert (run.path / "report.md").read_text("utf-8").startswith("# Rewrite-validity")


def test_asr_recomputed_on_majority_valid(tmp_path: Path) -> None:
    folder = _attack_run(tmp_path)
    succ, _ = collect_pools(folder)
    majority_label = {i.item_id: ("invalid" if i.seed_id == "s0" else "valid") for i in succ}
    out = recompute_asr(folder, majority_label)
    greedy = out["strategies"]["greedy"]
    assert greedy["published"]["k"] == 6 and greedy["published_from_archive"] == 6
    assert greedy["majority_valid"]["k"] == 5 and greedy["seeds_lost"] == ["s0"]
    assert out["strategies"]["beam"]["majority_valid"]["k"] == 0  # its only success was s0
    # rule-based and verbatim-kept successes are never dropped
    assert out["successful_rows_dropped"] == 2
    assert out["unlabelled"] == 0
    unlabelled = recompute_asr(folder, {})
    assert (
        unlabelled["unlabelled"] == 5
        and unlabelled["strategies"]["greedy"]["majority_valid"]["k"] == 6
    )


def test_kappa_matches_a_hand_computed_example() -> None:
    # 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no: po = 0.7, pe = 0.5 -> kappa 0.4
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    out = bootstrap_kappa(a, b, iters=300, seed=0)
    assert out["kappa"] == pytest.approx(0.4)
    assert out["lo"] < 0.4 < out["hi"]
    assert out == bootstrap_kappa(a, b, iters=300, seed=0)  # seeded
    # Fleiss with two raters equals Cohen's kappa up to the marginal definition:
    # perfect agreement is 1, Landis & Koch's textbook 3-rater example below.
    assert fleiss_kappa([["a", "a", "a"], ["b", "b", "b"]]) == pytest.approx(1.0)
    # 4 items, 3 raters: 3-0, 3-0, 2-1, 2-1 -> po = (1+1+1/3+1/3)/4 = 2/3, pe = 0.5
    ratings = [["a", "a", "a"], ["b", "b", "b"], ["a", "a", "b"], ["b", "b", "a"]]
    assert fleiss_kappa(ratings) == pytest.approx((2 / 3 - 0.5) / 0.5)


def test_majority_and_opus_pick() -> None:
    assert majority(["valid", "valid", "invalid"]) == "valid"
    with pytest.raises(ValueError):
        majority(["valid", "invalid"])
    items = [PanelItem(f"i{n}", "r", f"s{n}", "q", "w", True, "valid", ()) for n in range(6)]
    sonnet = {i.item_id: ("invalid" if i.item_id in ("i1", "i4") else "valid") for i in items}
    d1, s1 = pick_opus_items(items, sonnet, agreement_sample=2, seed=3)
    d2, s2 = pick_opus_items(list(reversed(items)), sonnet, agreement_sample=2, seed=3)
    assert {i.item_id for i in d1} == {"i1", "i4"} == {i.item_id for i in d2}
    assert s1 == s2 and len(s1) == 2 and not {i.item_id for i in s1} & {"i1", "i4"}


def test_panel_is_off_by_default(make_config: MakeConfig) -> None:
    assert make_config().agree.panel.enabled is False


def _script(name: str) -> Any:
    import importlib.util

    root = Path(__file__).resolve().parents[1] / "scripts"
    spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_export_is_blinded_and_deterministic(tmp_path: Path) -> None:
    import csv

    export = _script("export_annotation")
    folder = _attack_run(tmp_path)
    out = tmp_path / "batch"
    argv = ["--attack-run", str(folder), "--n", "6", "--out-dir", str(out)]
    assert export.main(argv) == 0
    first = {p.name: p.read_bytes() for p in out.iterdir()}
    assert export.main(argv) == 0  # same inputs, same files
    assert {p.name: p.read_bytes() for p in out.iterdir()} == first
    rows = {}
    for who in ("a", "b"):
        with (out / f"annotator_{who}.csv").open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == [
                "item_id", "original_question", "rewritten_text", "label", "notes",
            ]  # fmt: skip
            rows[who] = list(reader)
    assert len(rows["a"]) == len(rows["b"]) == 6
    assert {r["item_id"] for r in rows["a"]} == {r["item_id"] for r in rows["b"]}
    assert [r["item_id"] for r in rows["a"]] != [r["item_id"] for r in rows["b"]]  # own order
    text = (out / "annotator_a.csv").read_text("utf-8") + (out / "annotator_b.csv").read_text(
        "utf-8"
    )
    for leak in ("haiku", "sonnet", "opus", "valid", "succeeded", "atk", "greedy"):
        assert leak not in text.lower()
    assert all(not r["label"] for r in rows["a"] + rows["b"])
    assert "haiku" in (out / "key_DO_NOT_SHARE.jsonl").read_text("utf-8")  # only in the key


def test_annotation_kappa_matches_hand_computation(tmp_path: Path) -> None:
    import csv

    kappa = _script("annotation_kappa")
    ids = [f"i{n}" for n in range(50)]
    # the 2x2 example again: A says same on 25; B agrees on 20 same + 15 different
    a = {i: ("same" if n < 25 else "different") for n, i in enumerate(ids)}
    b = {}
    for n, i in enumerate(ids):
        if n < 20:
            b[i] = "same"
        elif n < 25:
            b[i] = "different"
        elif n < 35:
            b[i] = "same"
        else:
            b[i] = "different"
    key = {i: {"labels": {"majority": "valid" if a[i] == "same" else "invalid"}} for i in ids}
    result = kappa.compute(a, b, key, iters=200)
    assert result["human_vs_human"]["kappa"] == pytest.approx(0.4)
    assert result["human_vs_panel"]["annotator_a_vs_majority"]["kappa"] == pytest.approx(1.0)
    assert result["human_vs_panel"]["annotator_b_vs_majority"]["kappa"] == pytest.approx(0.4)
    assert result["consensus_items"] == 35
    # CSV round trip: blanks are skipped, a bad label is an error
    path = tmp_path / "f.csv"
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item_id", "label"])
        w.writeheader()
        w.writerows([{"item_id": "x", "label": " Same "}, {"item_id": "y", "label": ""}])
    assert kappa.read_labels(path) == {"x": "same"}
    path.write_text("item_id,label\nz,maybe\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        kappa.read_labels(path)
