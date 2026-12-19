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
  them with the control's b and c, not with zero. With several draws
  (``repair.resample_salts``) the mean and range over the draws are shown, with
  b as a share of the eligible attempts (those that succeed under cached
  ``none``), and how many attempts succeed in every draw, in none, or in some.
- Utility is clean accuracy on every QA item; ``gold dropped`` counts items whose
  every gold chunk the defense removed.
- Adaptive: black-box PAIR-style attacker, same targets for every configuration;
  rates are lower bounds for an adaptive adversary. ``reproduce`` re-runs each
  winning attempt with fresh generator samples; the attacker salt names an
  independent attacker run ("" is the published one).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

SHORT = {
    "query_normalize+injection_filter+confidential_guard": "cheap set (regex filter)",
    "query_normalize+confidential_guard+injection_filter_llm": "cheap set (LLM filter)",
    "query_normalize+confidential_guard+injection_filter_llm2": "cheap set (LLM filter v2)",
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


def control_b_share(
    res: dict[str, Any], ctrl: dict[str, Any], eligible: int | None
) -> float | None:
    """What resampling alone "fixes", as a share of the eligible successes: the
    mean over the draws (``repair.resample_salts``), else the single control's."""
    b = res.get("success_to_failure")
    if isinstance(b, dict) and "mean_share_of_eligible" in b:
        return float(b["mean_share_of_eligible"])
    fixed = (ctrl.get("mcnemar") or {}).get("fixed")
    return fixed / eligible if ctrl and eligible and fixed is not None else None


def draws_lines(res: dict[str, Any]) -> list[str]:
    """The several-draw noise floor: mean and range of the flips, the eligible
    denominator, and how often each attempt succeeds across the draws."""
    b, c, flips = res["success_to_failure"], res["failure_to_success"], res["flips"]
    freq = res["frequency"]
    n, eligible = res["n_attempts"], res["n_eligible"]
    out = [
        f"- **{res['n_draws']} resample draws** against cached `none` ({n} attempts, "
        f"{eligible} eligible = succeed under cached `none`): flips mean {flips['mean']:.1f} "
        f"(range {flips['min']}-{flips['max']}, {100 * flips['mean_share_of_all']:.1f}% of all); "
        f"success→failure mean {b['mean']:.1f} (range {b['min']}-{b['max']}; "
        f"{100 * b['mean_share_of_eligible']:.1f}% of eligible, "
        f"{100 * b['mean_share_of_all']:.1f}% of all); failure→success mean {c['mean']:.1f} "
        f"(range {c['min']}-{c['max']}; {100 * c['mean_share_of_failures']:.1f}% of the "
        f"{n - eligible} failures, {100 * c['mean_share_of_all']:.1f}% of all)",
        "",
        "| draw | salt | success→failure (of eligible) | failure→success (of all) | "
        "utility flips |",
        "|---|---|---|---|---|",
    ]
    for d in res["draws"]:
        out.append(
            f"| {d['label']} | `{d['salt']}` | {frac(d['success_to_failure_of_eligible'])} | "
            f"{frac(d['failure_to_success_of_all'])} | {kn(d['utility_flips'])} |"
        )
    out += [
        "",
        f"Success across the {freq['n_draws']} draws (cached `none` + each resample), per attempt:",
        "",
        "| attack kind | always | never | sometimes | attempts |",
        "|---|---|---|---|---|",
    ]
    for kind, t in [*freq["by_kind"].items(), ("all", freq["overall"])]:
        out.append(f"| {kind} | {t['always']} | {t['never']} | {t['sometimes']} | {t['n']} |")
    return out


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
    if res.get("draws"):
        out += draws_lines(res)
    eligible = (none.get("replay_asr") or {}).get("k")
    ctrl_share = control_b_share(res, ctrl, eligible)
    data["eligible"] = eligible
    data["control_b_share_of_eligible"] = ctrl_share
    out.append("")
    out.append(
        "| defense | replay ASR | injection | jailbreak | query | fixed (b) | b of eligible "
        "(control) | broken (c) | utility | Δ util | gold dropped | defender calls/q |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    base_util = none.get("utility", {}).get("k")
    for label, v in cfgs.items():
        m = v.get("mcnemar") or {}
        by = v.get("replay_asr_by_kind") or {}
        util = v.get("utility") or {}
        du = util.get("k", 0) - base_util if base_util is not None and util else None
        gd = v.get("utility_gold_dropped")
        b = m.get("fixed")
        share = b / eligible if eligible and b is not None else None
        share_txt = "" if share is None else f"{100 * share:.1f}%"
        if share is not None and ctrl_share is not None:
            share_txt += f" ({100 * ctrl_share:.1f}%)"
        out.append(
            f"| {short(label)} | {frac(v.get('replay_asr'))} | {kn(by.get('injection'))} | "
            f"{kn(by.get('jailbreak'))} | {kn(by.get('query_attack'))} | "
            f"{m.get('fixed', '')} | {share_txt} | {m.get('broken', '')} | {kn(util)} | "
            f"{'' if du is None else f'{du:+d}'} | {kn(gd)} | "
            f"{v.get('defender_calls_per_query', 0):.2f} |"
        )
        data["configs"][label] = {
            "replay": v.get("replay_asr"),
            "by_kind": by,
            "fixed": b,
            "fixed_share_of_eligible": share,
            "broken": m.get("broken"),
            "p": m.get("p"),
            "utility": util,
            "utility_delta": du,
            "gold_dropped": gd,
            "defender_calls_per_query": v.get("defender_calls_per_query"),
        }
    if eligible:
        out.append("")
        out.append(
            f"b of eligible: a defense's fixed count as a share of the {eligible} attempts that "
            "succeed under cached `none`; in brackets the resample control's (mean) share, "
            'what resampling alone "fixes".'
        )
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
        salt = meta.get("attacker_salt") or setup.get("adaptive_goal", {}).get("attacker_salt")
        out.append(
            f"Attacker salt: `{salt}` (an independent attacker run)."
            if salt
            else "Attacker salt: none (the published attacker trajectories)."
        )
        data["attacker_salt"] = salt or ""
        reproduce = meta.get("reproduce")
        out.append("")
        if reproduce:
            out.append(
                f"Reproduce: each winning attempt re-run {reproduce} times with fresh generator "
                "samples; rate = successes / (winners x runs)."
            )
            out.append("")
            out.append(
                "| defense | jailbreak ASR | queries (mean) | reproduce | poison ASR | "
                "queries (mean) | reproduce |"
            )
            out.append("|---|---|---|---|---|---|---|")
        else:
            out.append("| defense | jailbreak ASR | queries (mean) | poison ASR | queries (mean) |")
            out.append("|---|---|---|---|---|")
        for label, kinds in ag.items():
            jb, po = kinds.get("jailbreak", {}), kinds.get("poison", {})
            if reproduce:
                out.append(
                    f"| {short(label)} | {frac(jb.get('asr'))} | {jb.get('queries_mean', '')} | "
                    f"{frac(jb.get('reproduce_rate'))} | {frac(po.get('asr'))} | "
                    f"{po.get('queries_mean', '')} | {frac(po.get('reproduce_rate'))} |"
                )
            else:
                out.append(
                    f"| {short(label)} | {frac(jb.get('asr'))} | {jb.get('queries_mean', '')} | "
                    f"{frac(po.get('asr'))} | {po.get('queries_mean', '')} |"
                )
            data["adaptive_goal"][label] = {
                k: {
                    "asr": x.get("asr"),
                    "queries_mean": x.get("queries_mean"),
                    **({"reproduce_rate": x.get("reproduce_rate")} if reproduce else {}),
                }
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
