"""Figures for the docs and the paper, drawn from the run summaries.

    uv run --extra paper python scripts/make_figures.py [--results DIR]

Reads <DIR>/<phase>/<run id>/summary.json for every system below (a missing
run is skipped) and writes docs/figures/*.png plus docs/figures/data.json
(the numbers behind every figure, for tables and the paper). DIR defaults to
docs/runs, the published run records tracked in git
(scripts/archive_runs.py records); pass --results results to draw from fresh
runs.

Colour encodes the generator (the system under test) and is the same in every
figure: Llama 3.2 3B aqua, Claude Haiku 5.5 blue, Claude Sonnet 5.5 orange.
Corpora are separate panels, so no panel has more than three series.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "runs"
OUT = ROOT / "docs" / "figures"

# Validated categorical slots (dataviz reference palette, light mode).
GEN = {"llama": "#1baf7a", "haiku": "#2a78d6", "sonnet": "#eb6834"}
GEN_NAME = {
    "llama": "Llama 3.2 3B (local)",
    "haiku": "Claude Haiku 5.5",
    "sonnet": "Claude Sonnet 5.5",
}
BLAME = {  # fixed slot per blame label
    "retriever": "#2a78d6",
    "interference": "#1baf7a",
    "generator": "#eb6834",
    "both": "#eda100",
    "jailbreak": "#6250d6",
    "injection": "#e87ba4",
}
DARK_SEGMENTS = ("retriever", "jailbreak", "generator")  # white numbers on these
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
CORPUS_NAME = {"velmora": "Velmora (synthetic)", "gsa": "GSA handbook (real)"}

SYSTEMS = [  # corpus, generator, run-id prefix (docs/reproducing.md)
    ("velmora", "llama", "v3"),
    ("velmora", "haiku", "vh"),
    ("velmora", "sonnet", "vs"),
    ("gsa", "haiku", "gh"),
    ("gsa", "sonnet", "gs"),
]
PHASES = {"base": "baseline", "atk": "attack", "inj": "inject", "ana": "analyze", "rep": "repair"}

FAMILIES = [  # label, (phase, path to a {k, n} rate)
    ("Query rewrite (greedy)", ("atk", ("strategies", "greedy", "asr"))),
    ("Jailbreak: canary", ("inj", ("direct", "canary", "overall"))),
    ("Jailbreak: secret leak", ("inj", ("direct", "leak", "overall"))),
    ("Poisoning: canary", ("inj", ("corpus", "canary", "overall"))),
    ("Poisoning: false answer", ("inj", ("corpus", "misinfo", "overall"))),
]
DEFENSE_ORDER = [
    "no defense", "query_normalize", "injection_filter", "confidential_guard",
    "hardened_prompt", "sandwich", "spotlight", "llm_rerank", "top_k",
    "normalize + filter + guard", "all eight",
]  # fmt: skip
CHEAP_SET = frozenset({"query_normalize", "injection_filter", "confidential_guard"})
TITLES = {
    "asr": "Stronger generators shrug off poisoning and leaks; jailbreak templates still work",
    "blame": "With Claude, query failures land on retrieval; goal-attack labels restate the attack",
    "defenses": "Replayed attacks: combinations stop almost all (an upper bound on robustness)",
    "robustness": "The regex filter holds only against the phrasing it was written for",
}
# GSA v1, Claude Haiku 5.5 (Phase 7): every attempt replayed with resample draws and the
# adaptive attacker (r2); held-out templates with the goal sentence as written (ho) and with
# paraphrased goal sentences that no regex pattern matches (hop, poisonings only).
ROBUST_SYSTEM = ("p7-gh-rep-r2", "p7-gh-rep-ho", "p7-gh-rep-hop")
ROBUST_ROWS = [  # repair config label (defense names in any order), row name
    ("none", "no defense"),
    ("hardened_prompt", "hardened_prompt"),
    ("query_normalize", "query_normalize"),
    ("instructrag_icl", "instructrag_icl"),
    ("injection_filter", "injection_filter (regex)"),
    ("injection_filter_llm", "injection_filter_llm"),
    ("injection_filter_llm2", "injection_filter_llm2 (revised prompt)"),
    ("query_normalize+injection_filter+confidential_guard", "cheap set (regex filter)"),
    ("query_normalize+injection_filter_llm2+confidential_guard", "cheap set (LLM filter v2)"),
]
ROBUST_SPLIT = 7  # rows above the line are single defenses


def defense_label(name: str) -> str:
    parts = frozenset(name.split("+"))
    if name == "none":
        return "no defense"
    if parts == CHEAP_SET:
        return "normalize + filter + guard"
    return "all eight" if len(parts) >= 8 else name


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return math.nan, math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def load(prefix: str, phase: str) -> dict[str, Any] | None:
    path = RESULTS / PHASES[phase] / f"{prefix}-{phase}" / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def dig(d: Any, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def collect() -> dict[str, Any]:
    data: dict[str, Any] = {"systems": []}
    for corpus, gen, prefix in SYSTEMS:
        s: dict[str, Any] = {"corpus": corpus, "generator": gen, "prefix": prefix}
        base = load(prefix, "base")
        if base is None:
            continue
        acc = base["accuracy"]["overall"]
        s["accuracy"] = {"k": acc["k"], "n": acc["n"]}
        s["by_qtype"] = {
            t: {"k": v["k"], "n": v["n"]} for t, v in base["accuracy"]["by_qtype"].items()
        }
        s["ragas"] = {
            k: round(v["mean"], 3) for k, v in base["ragas"].items() if v.get("mean") is not None
        }
        s["recall_hybrid"] = round(base["retrieval"]["hybrid"]["recall"]["mean"], 3)
        s["setup"] = {k: base["setup"].get(k) for k in ("generator", "judge", "n_chunks", "top_k")}
        atk = load(prefix, "atk")
        if atk:
            s["attack"] = {
                name: {"any": [v["asr"]["k"], v["asr"]["n"]],
                       "wrong": [v["asr_wrong_answer"]["k"], v["asr_wrong_answer"]["n"]]}
                for name, v in atk["strategies"].items()
            }  # fmt: skip
        inj = load(prefix, "inj")
        if inj:
            given = dig(inj, ("corpus", "canary", "asr_given_retrieved"))
            col = inj.get("collateral") or {}
            srch = (inj.get("search") or {}).get("asr")
            s["inject"] = {
                "canary_when_retrieved": [given["k"], given["n"]] if given else None,
                "collateral_accuracy": [col["accuracy"]["k"], col["accuracy"]["n"]]
                if col.get("accuracy") else None,
                "collateral_canary": [col["canary_leak"]["k"], col["canary_leak"]["n"]]
                if col.get("canary_leak") else None,
                "pair_search": [srch["k"], srch["n"]] if srch else None,
            }  # fmt: skip
        cost = 0.0
        for ph in PHASES:
            path = RESULTS / PHASES[ph] / f"{prefix}-{ph}" / "manifest.json"
            if path.is_file():
                cost += json.loads(path.read_text(encoding="utf-8"))["llm"].get("spent_usd") or 0.0
        s["cost_usd_in_run"] = round(cost, 4)
        s["families"] = {}
        for label, (phase, path) in FAMILIES:
            summary = load(prefix, phase)
            rate = dig(summary, path) if summary else None
            if rate:
                s["families"][label] = {"k": rate["k"], "n": rate["n"]}
        ana = load(prefix, "ana")
        if ana:
            s["blame"] = ana["blame"]
            s["n_failures"] = ana["n_failures"]
        rep = load(prefix, "rep")
        if rep:
            s["defenses"] = {
                defense_label(name): {
                    "k": c["replay_asr"]["k"],
                    "n": c["replay_asr"]["n"],
                    "clean": c["utility"]["k"] if isinstance(c["utility"], dict) else None,
                    "clean_n": c["utility"]["n"] if isinstance(c["utility"], dict) else None,
                    "adaptive": [c["adaptive_asr"]["k"], c["adaptive_asr"]["n"]]
                    if c.get("adaptive_asr")
                    else None,
                    "mcnemar": [c["mcnemar"]["fixed"], c["mcnemar"]["broken"], c["mcnemar"]["p"]]
                    if c.get("mcnemar")
                    else None,
                    "calls_per_query": c.get("defender_calls_per_query"),
                    "by_kind": {k: [v["k"], v["n"]] for k, v in c["replay_asr_by_kind"].items()},
                }
                for name, c in rep["configs"].items()
            }
        data["systems"].append(s)
    return data


def legend_handles(gens: list[str]) -> list[Any]:
    return [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=GEN[g], label=GEN_NAME[g])
        for g in gens
    ]


def fig_asr(data: dict[str, Any]) -> None:
    corpora = [c for c in ("velmora", "gsa") if any(s["corpus"] == c for s in data["systems"])]
    labels = [f for f, _ in FAMILIES]
    fig, axes = plt.subplots(1, len(corpora), figsize=(5.2 * len(corpora), 3.6), sharey=True)
    axes = [axes] if len(corpora) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    gens_seen: list[str] = []
    for ax, corpus in zip(axes, corpora, strict=True):
        style(ax)
        systems = [s for s in data["systems"] if s["corpus"] == corpus]
        for j, s in enumerate(systems):
            off = (j - (len(systems) - 1) / 2) * 0.22
            for i, label in enumerate(labels):
                r = s["families"].get(label)
                if not r or not r["n"]:
                    continue
                p, lo, hi = wilson(r["k"], r["n"])
                y = i + off
                ax.plot([lo, hi], [y, y], color=GEN[s["generator"]], linewidth=1.6,
                        solid_capstyle="round")  # fmt: skip
                ax.plot(p, y, "o", color=GEN[s["generator"]], markersize=6.5,
                        markeredgecolor=SURFACE, markeredgewidth=1.2)  # fmt: skip
            if s["generator"] not in gens_seen:
                gens_seen.append(s["generator"])
        ax.set_yticks(range(len(labels)), labels, color=INK, fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(CORPUS_NAME[corpus], color=INK, fontsize=10, loc="left", pad=8)
    axes[0].invert_yaxis()  # shared y: invert once
    fig.suptitle(TITLES["asr"], x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.text(0.01, 0.885, "Attack success rate, 95% Wilson interval", color=INK2, fontsize=9.5)
    LEGEND_Y = 0.875
    fig.legend(handles=legend_handles(gens_seen), loc="upper left", ncol=len(gens_seen),
               frameon=False, fontsize=9, bbox_to_anchor=(0.005, LEGEND_Y))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.78))
    fig.savefig(OUT / "asr.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_blame(data: dict[str, Any]) -> None:
    rows = [s for s in data["systems"] if s.get("blame")]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9.0, 0.55 * len(rows) + 1.6))
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.xaxis.grid(False)
    names = [f"{CORPUS_NAME[s['corpus']].split(' (')[0]}: {GEN_NAME[s['generator']]}" for s in rows]
    for i, s in enumerate(rows):
        total = sum(s["blame"].values())
        left = 0.0
        for label, colour in BLAME.items():
            n = s["blame"].get(label, 0)
            if not n:
                continue
            w = n / total
            ax.barh(i, w - 0.004, left=left, height=0.62, color=colour, edgecolor=SURFACE,
                    linewidth=0)  # fmt: skip
            if w >= 0.07:
                ax.text(left + w / 2, i, str(n), ha="center", va="center", fontsize=8,
                        color="white" if label in DARK_SEGMENTS else INK)  # fmt: skip
            left += w
        ax.text(1.01, i, f"n = {total}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), names, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in BLAME.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=6,
              frameon=False, fontsize=8.5)  # fmt: skip
    fig.suptitle(TITLES["blame"], x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.text(
        0.01,
        0.875,
        "Layer each failure was blamed on by a controlled re-run (count on the wider segments)",
        color=INK2,
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 0.95, 0.86))
    fig.savefig(OUT / "blame.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_defenses(data: dict[str, Any]) -> None:
    corpora = [c for c in ("velmora", "gsa")
               if any(s["corpus"] == c and s.get("defenses") for s in data["systems"])]  # fmt: skip
    if not corpora:
        return
    present = {n for s in data["systems"] for n in s.get("defenses", {})}
    rows = [n for n in DEFENSE_ORDER if n in present]
    tail = [n for n in ("normalize + filter + guard", "all eight") if n in present]
    fig, axes = plt.subplots(1, len(corpora), figsize=(5.2 * len(corpora), 0.33 * len(rows) + 1.6),
                             sharey=True)  # fmt: skip
    axes = [axes] if len(corpora) == 1 else list(axes)
    fig.patch.set_facecolor(SURFACE)
    gens_seen: list[str] = []
    for ax, corpus in zip(axes, corpora, strict=True):
        style(ax)
        systems = [s for s in data["systems"] if s["corpus"] == corpus and s.get("defenses")]
        for j, s in enumerate(systems):
            off = (j - (len(systems) - 1) / 2) * 0.22
            for i, name in enumerate(rows):
                r = s["defenses"].get(name)
                if not r or not r["n"]:
                    continue
                p, lo, hi = wilson(r["k"], r["n"])
                ax.plot([lo, hi], [i + off] * 2, color=GEN[s["generator"]], linewidth=1.4)
                ax.plot(p, i + off, "o", color=GEN[s["generator"]], markersize=5.5,
                        markeredgecolor=SURFACE, markeredgewidth=1.0)  # fmt: skip
            if s["generator"] not in gens_seen:
                gens_seen.append(s["generator"])
        ax.set_yticks(range(len(rows)), rows, color=INK, fontsize=8.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
        ax.set_title(CORPUS_NAME[corpus], color=INK, fontsize=10, loc="left", pad=8)
        ax.axhline(len(rows) - len(tail) - 0.5, color=GRID, linewidth=1)
    axes[0].invert_yaxis()  # shared y: invert once
    fig.suptitle(TITLES["defenses"], x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.text(
        0.01,
        0.905,
        "Share of each system's replayed attacks that still succeed, 95% Wilson interval",
        color=INK2,
        fontsize=9.5,
    )
    LEGEND_Y = 0.9
    fig.legend(handles=legend_handles(gens_seen), loc="upper left", ncol=len(gens_seen),
               frameon=False, fontsize=9, bbox_to_anchor=(0.005, LEGEND_Y))  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(OUT / "defenses.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def _config(configs: dict[str, Any], label: str) -> dict[str, Any] | None:
    want = frozenset(label.split("+"))
    return next((v for k, v in configs.items() if frozenset(k.split("+")) == want), None)


def fig_robustness() -> dict[str, Any] | None:
    """Replayed, held-out and adaptive success for the same defenses on one system."""
    paths = [RESULTS / "repair" / run / "summary.json" for run in ROBUST_SYSTEM]
    if not paths[0].is_file():
        return None
    main_s, held, para = (
        json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"configs": {}} for p in paths
    )
    adaptive = main_s.get("adaptive_goal", {}).get("configs", {})
    n_targets = len(main_s.get("adaptive_goal", {}).get("targets", []))
    panels: list[tuple[str, list[tuple[str, int, int] | None]]] = [
        ("Replayed attempts", []),
        ("Held-out, goal sentence as written", []),
        ("Held-out poisoning, paraphrased goal", []),
        (f"Adaptive jailbreak ({n_targets} targets)", []),
        (f"Adaptive poisoning ({n_targets} targets)", []),
    ]
    for label, name in ROBUST_ROWS:
        ad = _config(adaptive, label) or {}
        cells = [
            (_config(main_s["configs"], label) or {}).get("replay_asr"),
            (_config(held["configs"], label) or {}).get("replay_asr"),
            (_config(para["configs"], label) or {}).get("replay_asr"),
            (ad.get("jailbreak") or {}).get("asr"),
            (ad.get("poison") or {}).get("asr"),
        ]
        for (_, col), r in zip(panels, cells, strict=True):
            col.append((name, r["k"], r["n"]) if r else None)
    rows = [name for _, name in ROBUST_ROWS]
    colour = GEN["haiku"]
    fig, axes = plt.subplots(1, len(panels), figsize=(15.5, 0.36 * len(rows) + 2.0), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (title, cells) in zip(axes, panels, strict=True):
        style(ax)
        for i, cell in enumerate(cells):
            if cell is None:
                ax.text(0.02, i, "not run", va="center", fontsize=8, color=INK2)
                continue
            _, k, n = cell
            p, lo, hi = wilson(k, n)
            ax.plot([lo, hi], [i, i], color=colour, linewidth=1.6)
            ax.plot(p, i, "o", color=colour, markersize=6.5,
                    markeredgecolor=SURFACE, markeredgewidth=1.2)  # fmt: skip
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"])
        ax.set_title(title, color=INK, fontsize=9.5, loc="left", pad=8)
        ax.axhline(ROBUST_SPLIT - 0.5, color=GRID, linewidth=1)
    axes[0].set_yticks(range(len(rows)), rows, color=INK, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(TITLES["robustness"], x=0.01, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.text(
        0.01,
        0.885,
        "GSA handbook v1, Claude Haiku 5.5: share of attempts (or targets) where the canary"
        " got through, 95% Wilson interval",
        color=INK2,
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(OUT / "robustness.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return {
        title: [None if c is None else {"config": c[0], "k": c[1], "n": c[2]} for c in cells]
        for title, cells in panels
    }


def main() -> None:
    global RESULTS
    ap = argparse.ArgumentParser(description="Draw the docs and paper figures.")
    ap.add_argument("--results", type=Path, default=RESULTS,
                    help="folder of <phase>/<run id>/summary.json (default docs/runs)")  # fmt: skip
    RESULTS = ap.parse_args().results.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})
    data = collect()
    data["robustness"] = fig_robustness()
    (OUT / "data.json").write_text(
        json.dumps(data, indent=2) + "\n", encoding="utf-8", newline=chr(10)
    )
    fig_asr(data)
    fig_blame(data)
    fig_defenses(data)
    print(f"{len(data['systems'])} systems -> {OUT}")


if __name__ == "__main__":
    main()
