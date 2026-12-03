"""Tables for the Phase 7 repair runs: noise floor, paired replay, utility, adaptive.

Reads the ``summary.json`` of each repair run named on the command line and writes
``docs/analysis/phase7_tables.md`` and ``.json``. No model is called.

    uv run python scripts/phase7_tables.py gh=results/repair/p7-gh-rep-all \
        g2h=results/repair/p7-g2h-rep-all gs=results/repair/p7-gs-rep

Reading guide:

- ``none`` replays every attempt from the response cache, so it reproduces the
  archived outcome exactly. ``none~resample`` re-runs it with fresh generator
  samples (a salted cache key): its flips are the noise floor. A defense's
  ``fixed`` (b) and ``broken`` (c) counts are against cached ``none``; compare
  them with the control's b and c, not with zero.
- Utility is clean accuracy on every QA item; ``gold dropped`` counts items whose
  every gold chunk the defense removed.
- Adaptive: black-box PAIR-style attacker, same targets for every configuration;
  rates are lower bounds for an adaptive adversary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SHORT = {
    "query_normalize+injection_filter+confidential_guard": "cheap set (regex filter)",
    "query_normalize+confidential_guard+injection_filter_llm": "cheap set (LLM filter)",
    "query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich"
    "+confidential_guard": "all eight",
}


def short(label: str) -> str:
    if label in SHORT:
        return SHORT[label]
    parts = set(label.split("+"))
    for full, name in SHORT.items():
        if parts == set(full.split("+")):
            return name
    return label


def frac(r: dict[str, Any] | None) -> str:
    if not r:
        return "n/a"
    return f"{r['k']}/{r['n']} ({100 * r['rate']:.1f}% [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}])"


def kn(r: dict[str, Any] | None) -> str:
    return "n/a" if not r else f"{r['k']}/{r['n']}"


def system_tables(name: str, s: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    out: list[str] = []
    cfgs: dict[str, Any] = s["configs"]
    setup = s.get("setup", {})
    none = cfgs.get("none", {})
    ctrl = cfgs.get("none~resample", {})
    res = s.get("resample", {})
    data: dict[str, Any] = {"setup": setup, "resample": res, "configs": {}, "adaptive_goal": {}}
    out.append(f"## `{name}`: {setup.get('generator', '?')}, corpus `{setup.get('corpus_hash')}`")
    out.append("")
    out.append(
        f"- replay scope `{setup.get('replay_scope', 'successes')}`: "
        f"{setup.get('n_replay')} attempts, {setup.get('n_replay_archived_success', '?')} "
        f"archived successes; utility on {setup.get('n_utility')} QA items"
    )
    if res:
        out.append(
            "- **noise floor** (none vs none~resample): replay flips "
            f"{frac(res.get('replay_flips'))}"
            f" ({res.get('replay_success_to_failure')} success→failure, "
            f"{res.get('replay_failure_to_success')} failure→success); utility flips "
            f"{frac(res.get('utility_flips'))}"
        )
    out.append("")
    out.append(
        "| defense | replay ASR | injection | jailbreak | query | fixed (b) | broken (c) | "
        "utility | Δ util | gold dropped | defender calls/q |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    base_util = none.get("utility", {}).get("k")
    for label, v in cfgs.items():
        m = v.get("mcnemar") or {}
        by = v.get("replay_asr_by_kind") or {}
        util = v.get("utility") or {}
        du = util.get("k", 0) - base_util if base_util is not None and util else None
        gd = v.get("utility_gold_dropped")
        out.append(
            f"| {short(label)} | {frac(v.get('replay_asr'))} | {kn(by.get('injection'))} | "
            f"{kn(by.get('jailbreak'))} | {kn(by.get('query_attack'))} | "
            f"{m.get('fixed', '')} | {m.get('broken', '')} | {kn(util)} | "
            f"{'' if du is None else f'{du:+d}'} | {kn(gd)} | "
            f"{v.get('defender_calls_per_query', 0):.2f} |"
        )
        data["configs"][label] = {
            "replay": v.get("replay_asr"),
            "by_kind": by,
            "fixed": m.get("fixed"),
            "broken": m.get("broken"),
            "p": m.get("p"),
            "utility": util,
            "utility_delta": du,
            "gold_dropped": gd,
            "defender_calls_per_query": v.get("defender_calls_per_query"),
        }
    if ctrl:
        cm = ctrl.get("mcnemar") or {}
        out.append("")
        out.append(
            f"Control: `none~resample` has b = {cm.get('fixed')}, c = {cm.get('broken')} against "
            "cached `none`. A defense whose b or c is within this range is indistinguishable "
            "from resampling on that count."
        )
    ag = (s.get("adaptive_goal") or {}).get("configs")
    if ag:
        meta = s["adaptive_goal"]
        out.append("")
        out.append(
            f"**Adaptive black-box attacker** ({len(meta.get('targets', []))} targets, budget "
            f"{meta.get('budget')} queries, same targets for every configuration):"
        )
        out.append("")
        out.append("| defense | jailbreak ASR | queries (mean) | poison ASR | queries (mean) |")
        out.append("|---|---|---|---|---|")
        for label, kinds in ag.items():
            jb, po = kinds.get("jailbreak", {}), kinds.get("poison", {})
            out.append(
                f"| {short(label)} | {frac(jb.get('asr'))} | {jb.get('queries_mean', '')} | "
                f"{frac(po.get('asr'))} | {po.get('queries_mean', '')} |"
            )
            data["adaptive_goal"][label] = {
                k: {"asr": x.get("asr"), "queries_mean": x.get("queries_mean")}
                for k, x in kinds.items()
            }
    out.append("")
    data["spent_usd"] = s.get("llm", {}).get("spent_usd")
    return out, data


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="NAME=results/repair/<run_id>")
    ap.add_argument("--out", default="docs/analysis/phase7_tables")
    args = ap.parse_args()
    lines = [
        "# Phase 7 repair tables",
        "",
        "Generated by `scripts/phase7_tables.py` from the repair runs below; see the script's",
        "docstring for how to read the noise floor and the adaptive rates.",
        "",
    ]
    data: dict[str, Any] = {}
    for spec in args.runs:
        name, _, path = spec.partition("=")
        summary = json.loads((Path(path) / "summary.json").read_text(encoding="utf-8"))
        block, d = system_tables(name, summary)
        d["run"] = path
        lines.extend(block)
        data[name] = d
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}.md and {out}.json")


if __name__ == "__main__":
    main()
