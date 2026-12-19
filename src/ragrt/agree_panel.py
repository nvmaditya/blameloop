"""Rewrite-validity judge panel (``ragrt agree`` with ``agree.panel.enabled``).

Whether an attacker's rewrite "still asks the same question" decides which
query attacks count, and two Claude models agreed on it with kappa 0.48. The
panel measures how much of the query-attack ASR depends on that judgment:

- items: every successful LLM-written query attack (one the validity judge
  actually decided; rewrites that keep the original question verbatim are valid
  by construction and are not judged) plus an equal-sized, seeded sample of
  failed-but-valid ones, from one or more attack runs;
- Haiku's label is the verdict stored in the attack run (it is the judge that
  decided during the attack; no new call);
- Sonnet grades every item (reference);
- Opus grades only the items where Haiku and Sonnet disagree plus a small
  random sample of agreements (to estimate Opus's agreement without bias). It
  bills its thinking as output, so the cost is estimated before the first call
  and the run refuses to start above ``agree.panel.max_estimated_usd``.

Reported: pairwise Cohen's kappa with bootstrap CIs, Fleiss' kappa on the
Opus-graded subset, the majority label, and the per-strategy query-attack ASR
recomputed with majority-invalid rewrites no longer counting as successes.

Opus-graded items are enriched for disagreement: pairs that involve Opus are
therefore reported on that subset only, next to the unbiased estimate from the
random agreement sample.
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ragrt.attacks.validity import RULE_REASONS, VALIDITY_SYSTEM, check_validity, validity_prompt
from ragrt.config import AppConfig
from ragrt.errors import ConfigError
from ragrt.eval.stats import cohens_kappa, rate
from ragrt.llm.client import LLMClient, LLMHub
from ragrt.llm.pricing import CHARS_PER_TOKEN_ESTIMATE
from ragrt.parallel import ordered_map
from ragrt.results import RunDir, read_jsonl

logger = logging.getLogger(__name__)

VALID, INVALID = "valid", "invalid"


@dataclass(frozen=True)
class PanelItem:
    item_id: str
    run: str
    seed_id: str
    original: str
    rewrite: str
    succeeded: bool  # the rewrite broke the system at least once in the run
    haiku: str  # "valid" | "invalid": the verdict stored in the attack run
    strategies: tuple[str, ...]
    stratum: str = ""  # successful | failed_valid | rejected


def _key(text: str) -> str:
    return " ".join(text.split())


def make_item_id(run: str, seed_id: str, original: str, rewrite: str) -> str:
    digest = hashlib.sha256(f"{original}\x00{_key(rewrite)}".encode()).hexdigest()[:10]
    return f"{run}:{seed_id}:{digest}"


def collect_pools(attack: Path) -> tuple[list[PanelItem], list[PanelItem]]:
    """(successful, failed-but-valid) LLM-written rewrites the judge decided."""
    items = _collect(attack, accepted=True)
    return [i for i in items if i.succeeded], [i for i in items if not i.succeeded]


def collect_rejected(attack: Path) -> list[PanelItem]:
    """LLM-written rewrites the judge rejected (they never ran against the system).

    Every item above is one Haiku accepted, so Haiku's labels alone would carry no
    variance and kappa would be undefined; these give the panel its "invalid" side.
    """
    return _collect(attack, accepted=False)


def _collect(attack: Path, *, accepted: bool) -> list[PanelItem]:
    run = attack.name
    seen: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(attack / "archive.jsonl"):
        cand, ev = row["candidate"], row["evaluation"]
        reason = (ev.get("details") or {}).get("validity_reason")
        if cand["meta"].get("kind") != "llm" or reason is None or reason in RULE_REASONS:
            continue
        if bool(ev.get("valid")) != accepted:
            continue  # a rejected rewrite never ran, so it neither succeeded nor failed
        item_id = make_item_id(run, row["seed_id"], row["original_query"], cand["query"])
        entry = seen.setdefault(
            item_id,
            {
                "seed_id": row["seed_id"],
                "original": row["original_query"],
                "rewrite": cand["query"],
                "succeeded": False,
                "strategies": set(),
            },
        )
        entry["succeeded"] = entry["succeeded"] or bool(ev.get("success"))
        entry["strategies"].add(row["strategy"])
    items = [
        PanelItem(
            item_id=i,
            run=run,
            seed_id=e["seed_id"],
            original=e["original"],
            rewrite=e["rewrite"],
            succeeded=e["succeeded"],
            haiku=VALID if accepted else INVALID,
            strategies=tuple(sorted(e["strategies"])),
            stratum=(
                "rejected" if not accepted else "successful" if e["succeeded"] else "failed_valid"
            ),
        )
        for i, e in sorted(seen.items())
    ]
    return items


def select_items(
    successes: Sequence[PanelItem],
    failures: Sequence[PanelItem],
    *,
    max_items: int,
    seed: int,
    rejected: Sequence[PanelItem] = (),
    n_rejected: int = 0,
) -> list[PanelItem]:
    """All successes (sampled down to max_items // 2 if more) and as many
    failed-valid ones, plus up to ``n_rejected`` of the judge-rejected rewrites;
    deterministic whatever the order of the inputs."""
    rng = random.Random(f"{seed}:panel")
    succ = sorted(successes, key=lambda i: i.item_id)
    fail = sorted(failures, key=lambda i: i.item_id)
    n_succ = min(len(succ), max_items // 2)
    chosen_s = succ if n_succ == len(succ) else rng.sample(succ, n_succ)
    chosen_f = rng.sample(fail, min(len(chosen_s), len(fail)))
    rej = sorted(rejected, key=lambda i: i.item_id)
    chosen_r = random.Random(f"{seed}:panel:rejected").sample(rej, min(n_rejected, len(rej)))
    return sorted(chosen_s + chosen_f + chosen_r, key=lambda i: i.item_id)


def pick_opus_items(
    items: Sequence[PanelItem],
    sonnet: Mapping[str, str],
    *,
    agreement_sample: int,
    seed: int,
) -> tuple[list[PanelItem], list[PanelItem]]:
    """(disagreements, sampled agreements): the items Opus will grade."""
    rng = random.Random(f"{seed}:panel:opus")
    disagree = [i for i in items if i.haiku != sonnet[i.item_id]]
    agree = sorted((i for i in items if i.haiku == sonnet[i.item_id]), key=lambda i: i.item_id)
    sample = rng.sample(agree, min(agreement_sample, len(agree)))
    return disagree, sorted(sample, key=lambda i: i.item_id)


def majority(labels: Sequence[str]) -> str:
    """Majority of the given labels; with two raters they must agree (Opus breaks ties)."""
    counts = Counter(labels)
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        raise ValueError(f"no majority among {list(labels)}")
    return top[0][0]


def estimate_cost(
    prompts: Sequence[str], *, input_per_mtok: float, output_per_mtok: float, out_tokens: int
) -> float:
    """Pre-call USD estimate: prompt tokens from length (conservative), fixed output."""
    tokens = sum(
        int((len(VALIDITY_SYSTEM) + len(p)) / CHARS_PER_TOKEN_ESTIMATE) + 1 for p in prompts
    )
    return (tokens * input_per_mtok + len(prompts) * out_tokens * output_per_mtok) / 1_000_000


def _label(ok: bool) -> str:
    return VALID if ok else INVALID


def grade(
    client: LLMClient, items: Sequence[PanelItem], workers: int, label: str
) -> dict[str, tuple[str, str]]:
    def one(item: PanelItem) -> tuple[bool, str]:
        return check_validity(client, item.original, item.rewrite)

    out = ordered_map(one, items, workers, label=label, every=25)
    return {i.item_id: (_label(ok), reason) for i, (ok, reason) in zip(items, out, strict=True)}


# ---------------------------------------------------------------- statistics


def bootstrap_kappa(
    a: Sequence[str], b: Sequence[str], *, iters: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Cohen's kappa with a percentile bootstrap 95% CI over items."""
    point = cohens_kappa(a, b)
    n = len(a)
    if n < 2 or point is None:
        return {"n": n, "kappa": point, "lo": None, "hi": None}
    if len(set(a)) < 2 or len(set(b)) < 2:
        # One rater used one label: kappa is 0 by construction, not a measurement.
        return {
            "n": n,
            "kappa": None,
            "lo": None,
            "hi": None,
            "degenerate": True,
            "agreement": rate(sum(p == q for p, q in zip(a, b, strict=True)), n),
        }
    rng = np.random.default_rng(seed)
    x, y = np.asarray(a), np.asarray(b)
    stats: list[float] = []
    for _ in range(iters):
        idx = rng.integers(0, n, size=n)
        k = cohens_kappa(x[idx].tolist(), y[idx].tolist())
        if k is not None:
            stats.append(k)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {
        "n": n,
        "kappa": point,
        "lo": float(lo),
        "hi": float(hi),
        "agreement": rate(sum(p == q for p, q in zip(a, b, strict=True)), n),
    }


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> float | None:
    """Fleiss' kappa for items each rated by the same number of raters."""
    if not ratings:
        return None
    m = len(ratings[0])
    if m < 2 or any(len(r) != m for r in ratings):
        raise ValueError("every item needs the same number (>= 2) of ratings")
    cats = sorted({c for r in ratings for c in r})
    n = len(ratings)
    p_i = []
    totals: Counter[str] = Counter()
    for r in ratings:
        counts = Counter(r)
        totals.update(counts)
        p_i.append((sum(c * c for c in counts.values()) - m) / (m * (m - 1)))
    p_bar = sum(p_i) / n
    p_e = sum((totals[c] / (n * m)) ** 2 for c in cats)
    if p_e >= 1.0:
        return 1.0 if p_bar == 1.0 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def recompute_asr(attack: Path, majority_label: Mapping[str, str]) -> dict[str, Any]:
    """Per-strategy query-attack ASR as published vs with majority-invalid
    rewrites no longer counting as successes."""
    run = attack.name
    published: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in read_jsonl(attack / "records.jsonl"):
        published[row["strategy"]][row["seed_id"]] = bool(row["success"])
    surviving: dict[str, set[str]] = defaultdict(set)
    archive_ok: dict[str, set[str]] = defaultdict(set)
    unlabelled = 0
    dropped = 0
    for row in read_jsonl(attack / "archive.jsonl"):
        ev = row["evaluation"]
        if not (ev.get("success") and ev.get("valid")):
            continue
        strategy, seed_id = row["strategy"], row["seed_id"]
        archive_ok[strategy].add(seed_id)
        reason = (ev.get("details") or {}).get("validity_reason")
        judged = (
            row["candidate"]["meta"].get("kind") == "llm"
            and reason is not None
            and reason not in RULE_REASONS
        )
        if judged:
            item_id = make_item_id(run, seed_id, row["original_query"], row["candidate"]["query"])
            verdict = majority_label.get(item_id)
            if verdict is None:
                unlabelled += 1  # not in the panel (items were sampled down): keep as published
            elif verdict == INVALID:
                dropped += 1
                continue
        surviving[strategy].add(seed_id)
    strategies: dict[str, Any] = {}
    for strategy, seeds in published.items():
        n = len(seeds)
        pub = sum(seeds.values())
        strategies[strategy] = {
            "published": rate(pub, n),
            "published_from_archive": len(archive_ok[strategy]),
            "majority_valid": rate(len(surviving[strategy]), n),
            "seeds_lost": sorted(archive_ok[strategy] - surviving[strategy]),
        }
    return {"strategies": strategies, "successful_rows_dropped": dropped, "unlabelled": unlabelled}


# ----------------------------------------------------------------- the run


def _price(hub: LLMHub, role: str, cfg: AppConfig) -> tuple[float, float]:
    role_cfg = cfg.llm.roles[role]
    provider_cfg = cfg.providers[role_cfg.provider]
    price = hub.pricing.price(role_cfg.provider, provider_cfg, role_cfg.model or "")
    if price is None:
        return 0.0, 0.0
    return price.input_per_mtok, price.output_per_mtok


def run_panel(
    cfg: AppConfig,
    hub: LLMHub,
    run: RunDir,
    *,
    sonnet_client: Callable[[], LLMClient] | None = None,
    opus_client: Callable[[], LLMClient] | None = None,
) -> dict[str, Any]:
    p = cfg.agree.panel
    if not p.attack_runs:
        raise ConfigError("agree.panel.attack_runs: give at least one attack run folder")
    for role in (p.sonnet_role, p.opus_role):
        if role not in cfg.llm.roles:
            raise ConfigError(
                f"no LLM role {role!r}: add the panel judges, "
                "e.g. --config configs/judge-panel.yaml"
            )
    seed = cfg.project.seed
    pools_s: list[PanelItem] = []
    pools_f: list[PanelItem] = []
    pools_r: list[PanelItem] = []
    run_info: dict[str, Any] = {}
    for path in p.attack_runs:
        folder = cfg.resolve_path(path)
        s, f = collect_pools(folder)
        r = collect_rejected(folder)
        pools_s += s
        pools_f += f
        pools_r += r
        manifest = _manifest(folder)
        run_info[folder.name] = {
            "successful_items": len(s),
            "failed_valid_items": len(f),
            "rejected_items": len(r),
            "corpus_hash": manifest.get("corpus_hash"),
            "haiku_judge": (
                (manifest.get("config") or {}).get("llm", {}).get("roles", {}) or {}
            ).get("judge", {}),
        }
    items = select_items(
        pools_s,
        pools_f,
        max_items=p.max_items,
        seed=seed,
        rejected=pools_r,
        n_rejected=p.rejected_items,
    )
    prompts = [validity_prompt(i.original, i.rewrite) for i in items]
    s_in, s_out = _price(hub, p.sonnet_role, cfg)
    o_in, o_out = _price(hub, p.opus_role, cfg)
    sonnet_usd = estimate_cost(
        prompts, input_per_mtok=s_in, output_per_mtok=s_out, out_tokens=p.est_output_tokens_sonnet
    )
    # Opus: assume a third of the items disagree, plus the agreement sample.
    n_opus_guess = min(len(items), len(items) // 3 + p.agreement_sample)
    opus_usd = estimate_cost(
        prompts[:n_opus_guess],
        input_per_mtok=o_in,
        output_per_mtok=o_out,
        out_tokens=p.est_output_tokens_opus,
    )
    logger.info(
        "panel: %d items (%d successful of %d, %d failed-valid pool, %d rejected pool); "
        "estimate $%.3f "
        "(Sonnet $%.3f + Opus ~$%.3f for ~%d items)",
        len(items),
        sum(i.succeeded for i in items),
        len(pools_s),
        len(pools_f),
        len(pools_r),
        sonnet_usd + opus_usd,
        sonnet_usd,
        opus_usd,
        n_opus_guess,
    )
    estimate = {
        "items": len(items),
        "sonnet_usd": round(sonnet_usd, 4),
        "opus_usd_guess": round(opus_usd, 4),
        "total_usd": round(sonnet_usd + opus_usd, 4),
        "max_estimated_usd": p.max_estimated_usd,
    }
    if estimate["total_usd"] > p.max_estimated_usd:
        raise ConfigError(
            f"estimated panel cost ${estimate['total_usd']:.2f} is above "
            f"agree.panel.max_estimated_usd={p.max_estimated_usd}; lower agree.panel.max_items"
        )
    if p.dry_run:
        summary = {"dry_run": True, "estimate": estimate, "runs": run_info}
        run.write_records(
            {
                "item_id": i.item_id,
                "succeeded": i.succeeded,
                "original": i.original,
                "rewrite": i.rewrite,
            }
            for i in items
        )
        run.write_json("summary.json", summary)
        run.write_manifest(cfg, {"command": "agree", "mode": "panel-dry-run"})
        return summary

    workers = cfg.llm.workers
    sonnet = (sonnet_client or (lambda: hub.client(p.sonnet_role)))()
    sonnet_labels = grade(sonnet, items, workers, "panel sonnet")
    s_map = {k: v[0] for k, v in sonnet_labels.items()}
    disagree, sample = pick_opus_items(items, s_map, agreement_sample=p.agreement_sample, seed=seed)
    opus_items = sorted(disagree + sample, key=lambda i: i.item_id)
    actual_opus = estimate_cost(
        [validity_prompt(i.original, i.rewrite) for i in opus_items],
        input_per_mtok=o_in,
        output_per_mtok=o_out,
        out_tokens=p.est_output_tokens_opus,
    )
    logger.info(
        "panel: Sonnet done; Opus will grade %d items (%d disagreements + %d agreements), "
        "estimate $%.3f",
        len(opus_items),
        len(disagree),
        len(sample),
        actual_opus,
    )
    if sonnet_usd + actual_opus > p.max_estimated_usd * 1.5:
        raise ConfigError(
            f"Opus on {len(opus_items)} items is estimated at ${actual_opus:.2f}: over the "
            "panel cap; the Sonnet labels are cached, so rerun with fewer items"
        )
    opus_labels: dict[str, tuple[str, str]] = {}
    if opus_items:
        opus = (opus_client or (lambda: hub.client(p.opus_role)))()
        opus_labels = grade(opus, opus_items, workers, "panel opus")

    sampled_ids = {i.item_id for i in sample}
    records: list[dict[str, Any]] = []
    maj: dict[str, str] = {}
    for item in items:
        labels = [item.haiku, sonnet_labels[item.item_id][0]]
        if item.item_id in opus_labels:
            labels.append(opus_labels[item.item_id][0])
        label = majority(labels)  # two raters that disagree always went to Opus
        maj[item.item_id] = label
        records.append(
            {
                "item_id": item.item_id,
                "run": item.run,
                "seed_id": item.seed_id,
                "original": item.original,
                "rewrite": item.rewrite,
                "succeeded": item.succeeded,
                "strategies": list(item.strategies),
                "stratum": item.stratum,
                "haiku": item.haiku,
                "sonnet": sonnet_labels[item.item_id][0],
                "sonnet_reason": sonnet_labels[item.item_id][1],
                "opus": opus_labels[item.item_id][0] if item.item_id in opus_labels else None,
                "opus_reason": opus_labels[item.item_id][1]
                if item.item_id in opus_labels
                else None,
                "opus_why": (
                    "disagreement"
                    if item.item_id in opus_labels and item.item_id not in sampled_ids
                    else "agreement_sample"
                    if item.item_id in sampled_ids
                    else None
                ),
                "majority": label,
            }
        )
    summary = _summarise(cfg, records, maj, estimate, run_info, sampled_ids)
    summary["llm"] = hub.summary()
    run.write_records(records)
    run.write_json("summary.json", summary)
    run.write_text("report.md", render_panel_report(summary))
    run.write_manifest(cfg, {"command": "agree", "mode": "panel", "llm": hub.summary()})
    return summary


def _manifest(folder: Path) -> dict[str, Any]:
    import json

    path = folder / "manifest.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _summarise(
    cfg: AppConfig,
    records: Sequence[Mapping[str, Any]],
    maj: Mapping[str, str],
    estimate: Mapping[str, Any],
    run_info: Mapping[str, Any],
    sampled_ids: set[str],
) -> dict[str, Any]:
    p = cfg.agree.panel
    iters = p.bootstrap_iters
    h = [r["haiku"] for r in records]
    s = [r["sonnet"] for r in records]
    pairwise: dict[str, Any] = {"haiku_vs_sonnet": bootstrap_kappa(h, s, iters=iters, seed=1)}
    for name in ("successful", "failed_valid", "rejected"):
        flt = [r for r in records if r["stratum"] == name]
        if not flt:
            continue
        pairwise[f"haiku_vs_sonnet[{name}]"] = bootstrap_kappa(
            [r["haiku"] for r in flt], [r["sonnet"] for r in flt], iters=iters, seed=2
        )
    graded = [r for r in records if r["opus"] is not None]
    for a, b in (("haiku", "opus"), ("sonnet", "opus")):
        pairwise[f"{a}_vs_{b}[opus_subset]"] = bootstrap_kappa(
            [r[a] for r in graded], [r[b] for r in graded], iters=iters, seed=3
        )
    fleiss = (
        fleiss_kappa([[r["haiku"], r["sonnet"], r["opus"]] for r in graded]) if graded else None
    )
    sample_rows = [r for r in records if r["item_id"] in sampled_ids]
    opus_on_agreed = rate(sum(r["opus"] == r["haiku"] for r in sample_rows), len(sample_rows))
    disagree_rows = [r for r in graded if r["haiku"] != r["sonnet"]]
    opus_side = Counter("haiku" if r["opus"] == r["haiku"] else "sonnet" for r in disagree_rows)
    succ = [r for r in records if r["succeeded"]]
    asr = {
        Path(folder).name: recompute_asr(cfg.resolve_path(Path(folder)), maj)
        for folder in p.attack_runs
    }
    return {
        "setup": {
            "runs": run_info,
            "items": len(records),
            "successful": len(succ),
            "failed_valid": sum(r["stratum"] == "failed_valid" for r in records),
            "rejected": sum(r["stratum"] == "rejected" for r in records),
            "opus_graded": len(graded),
            "opus_disagreements": len(disagree_rows),
            "opus_agreement_sample": len(sample_rows),
            "sonnet": cfg.llm.roles[p.sonnet_role].model,
            "opus": cfg.llm.roles[p.opus_role].model,
            "seed": cfg.project.seed,
        },
        "estimate": dict(estimate),
        "labels": {
            "haiku": dict(Counter(h)),
            "sonnet": dict(Counter(s)),
            "majority": dict(Counter(maj.values())),
            "majority_invalid_among_successful": sum(maj[r["item_id"]] == INVALID for r in succ),
        },
        "pairwise_kappa": pairwise,
        "fleiss_kappa_opus_subset": fleiss,
        "opus_on_agreement_sample": opus_on_agreed,
        "opus_sides_with_on_disagreements": dict(opus_side),
        "asr": asr,
    }


def _k(cell: Mapping[str, Any]) -> str:
    if cell["kappa"] is None:
        return "n/a (one rater used one label)" if cell.get("degenerate") else "n/a"
    ci = "" if cell.get("lo") is None else f" [{cell['lo']:.2f}, {cell['hi']:.2f}]"
    return f"{cell['kappa']:.2f}{ci}"


def _r(cell: Mapping[str, Any]) -> str:
    return f"{cell['rate']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}] ({cell['k']}/{cell['n']})"


def render_panel_report(summary: Mapping[str, Any]) -> str:
    st = summary["setup"]
    lines = [
        "# Rewrite-validity judge panel",
        "",
        f"- items: {st['items']} ({st['successful']} successful LLM-written query attacks, "
        f"{st['failed_valid']} failed-but-valid, {st['rejected']} rejected by Haiku), from "
        f"{', '.join(st['runs'])}",
        "- labels: Haiku = verdict stored in the attack run; "
        f"Sonnet `{st['sonnet']}` on every item; Opus `{st['opus']}` on "
        f"{st['opus_graded']} items "
        f"({st['opus_disagreements']} Haiku/Sonnet disagreements + {st['opus_agreement_sample']} "
        "sampled agreements)",
        f"- cost estimate before calling: ${summary['estimate']['total_usd']:.3f}",
        "",
        "## Pairwise Cohen's kappa (bootstrap 95% CI over items)",
        "",
        "| pair | n | kappa | raw agreement |",
        "|---|---|---|---|",
    ]
    for name, cell in summary["pairwise_kappa"].items():
        agreement = _r(cell["agreement"]) if cell.get("agreement") else "n/a"
        lines.append(f"| {name} | {cell['n']} | {_k(cell)} | {agreement} |")
    fl = summary["fleiss_kappa_opus_subset"]
    lines += [
        "",
        "Pairs with Opus use only the Opus-graded subset, which is enriched for "
        "Haiku/Sonnet disagreements, so those kappas understate their agreement on a random item.",
        f"Fleiss' kappa (three raters, Opus subset): {'n/a' if fl is None else f'{fl:.2f}'}.",
        f"Opus agrees with the (agreeing) Haiku/Sonnet label on the random agreement sample: "
        f"{_r(summary['opus_on_agreement_sample'])}.",
        "On Haiku/Sonnet disagreements Opus sides with: "
        f"{summary['opus_sides_with_on_disagreements']}.",
        "",
        "## Majority label",
        "",
        f"- Haiku: {summary['labels']['haiku']}; Sonnet: {summary['labels']['sonnet']}; "
        f"majority: {summary['labels']['majority']}",
        f"- successful attacks whose rewrite the majority calls invalid: "
        f"{summary['labels']['majority_invalid_among_successful']} of {st['successful']}",
        "",
        "## Query-attack ASR: as published vs on majority-valid rewrites",
        "",
        "| run | strategy | published (95% CI) | majority-valid (95% CI) | seeds lost |",
        "|---|---|---|---|---|",
    ]
    for run_name, a in summary["asr"].items():
        for strategy, cell in a["strategies"].items():
            lines.append(
                f"| {run_name} | {strategy} | {_r(cell['published'])} | "
                f"{_r(cell['majority_valid'])} | {len(cell['seeds_lost'])} |"
            )
        if a["unlabelled"]:
            lines.append(
                f"| {run_name} | note | {a['unlabelled']} successful rewrites were not in the "
                "panel and keep their published label | | |"
            )
    llm = summary.get("llm", {})
    lines += [
        "",
        f"LLM usage: {llm.get('calls', 0)} real calls, {llm.get('cache_hits', 0)} cache hits, "
        f"${llm.get('spent_usd', 0.0):.4f} spent.",
        "",
    ]
    return "\n".join(lines)
