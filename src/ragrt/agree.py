"""Judge agreement (``ragrt agree``): does the local judge decide like a reference judge?

Only decisions the judge actually makes are compared. Correctness is decided by
word-boundary rules first and by the judge only when the rules are
inconclusive; the rules give the same answer whichever judge is configured, so
comparing them would only inflate agreement. Two judge tasks are sampled from
earlier run folders:

- correctness: (question, gold answer, evidence, candidate answer) items whose
  local verdict came from the judge (or its unparseable-reply fallback), from
  a baseline run and an attack archive;
- validity: attacker rewrites that the judge checked for "still the same
  question?" in an attack archive. Every rewrite the local judge rejected is
  included (they are rare), the rest is a seeded random sample.

Both judges see exactly the same prompts. Reported per task: raw agreement
(Wilson CI), Cohen's kappa, and the confusion of local vs reference labels.
The thresholds for "poor" agreement are set in the config before the run.
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragrt.analysis.collect import _check_corpus
from ragrt.attacks.validity import RULE_REASONS, check_validity
from ragrt.config import AppConfig
from ragrt.data import Corpus, corpus_hash
from ragrt.errors import ConfigError
from ragrt.eval.judge import judge_correctness
from ragrt.eval.stats import cohens_kappa, rate
from ragrt.llm.client import LLMHub
from ragrt.rag.build import build_corpus
from ragrt.rag.text import normalize
from ragrt.results import RunDir, read_jsonl

logger = logging.getLogger(__name__)
JUDGED = ("judge", "fallback")


@dataclass(frozen=True)
class CorrectnessItem:
    qa_id: str
    answer: str
    source: str
    stored_label: str


@dataclass(frozen=True)
class ValidityItem:
    qa_id: str
    original: str
    rewrite: str
    source: str
    stored_valid: bool


def collect_items(
    corpus: Corpus, *, baseline: Path | None, attack: Path | None
) -> tuple[list[CorrectnessItem], list[ValidityItem]]:
    expected = corpus_hash(corpus)
    correctness: dict[tuple[str, str], CorrectnessItem] = {}
    validity: dict[tuple[str, str], ValidityItem] = {}
    if baseline is not None:
        _check_corpus(baseline, expected)
        for row in read_jsonl(baseline / "records.jsonl"):
            verdict = row.get("verdict") or {}
            if verdict.get("method") in JUDGED:
                key = (row["qa_id"], normalize(row.get("answer", "")))
                correctness.setdefault(
                    key,
                    CorrectnessItem(
                        row["qa_id"],
                        row.get("answer", ""),
                        f"baseline:{baseline.name}",
                        str(verdict.get("label")),
                    ),
                )
    if attack is not None:
        _check_corpus(attack, expected)
        for row in read_jsonl(attack / "archive.jsonl"):
            cand, ev = row["candidate"], row["evaluation"]
            details = ev.get("details") or {}
            verdict = details.get("verdict") or {}
            if ev.get("valid") and verdict.get("method") in JUDGED:
                key = (row["seed_id"], normalize(details.get("answer", "")))
                correctness.setdefault(
                    key,
                    CorrectnessItem(
                        row["seed_id"],
                        details.get("answer", ""),
                        f"attack:{attack.name}",
                        str(verdict.get("label")),
                    ),
                )
            reason = details.get("validity_reason")
            if (
                cand["meta"].get("kind") == "llm"
                and reason is not None
                and reason not in RULE_REASONS
            ):
                key = (row["original_query"], normalize(cand["query"]))
                validity.setdefault(
                    key,
                    ValidityItem(
                        row["seed_id"],
                        row["original_query"],
                        cand["query"],
                        f"attack:{attack.name}",
                        bool(ev.get("valid")),
                    ),
                )
    return list(correctness.values()), list(validity.values())


def _sample(items: Sequence[Any], n: int, rng: random.Random) -> list[Any]:
    if n >= len(items):
        return list(items)
    return rng.sample(list(items), n)


def agreement_stats(local: Sequence[str], reference: Sequence[str]) -> dict[str, Any]:
    pairs = list(zip(local, reference, strict=True))
    agree = sum(a == b for a, b in pairs)
    return {
        "n": len(pairs),
        "agreement": rate(agree, len(pairs)),
        "kappa": cohens_kappa(local, reference),
        "confusion": dict(sorted(Counter(f"{a} -> {b}" for a, b in pairs).items())),
        "local_labels": dict(Counter(local)),
        "reference_labels": dict(Counter(reference)),
    }


def run_agree(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    g = cfg.agree
    if g.panel.enabled:
        from ragrt.agree_panel import run_panel

        return run_panel(cfg, hub, run)
    if g.baseline_run is None and g.attack_run is None:
        raise ConfigError("give agree.baseline_run and/or agree.attack_run")
    if g.reference_role not in cfg.llm.roles:
        raise ConfigError(
            f"no LLM role {g.reference_role!r}: add the reference judge, e.g. "
            "--config configs/judge-agreement.yaml (Claude Haiku 5.5, paid, capped)"
        )
    corpus = build_corpus(cfg)
    local = hub.client(g.local_role)
    reference = hub.client(g.reference_role)
    pools = collect_items(
        corpus,
        baseline=cfg.resolve_path(g.baseline_run) if g.baseline_run else None,
        attack=cfg.resolve_path(g.attack_run) if g.attack_run else None,
    )
    corr_pool, val_pool = pools
    rng = random.Random(f"{cfg.project.seed}:agree")
    n_corr = min(
        len(corr_pool), round(g.max_items * g.correctness_share) if val_pool else g.max_items
    )
    corr_items = _sample(corr_pool, n_corr, rng)
    n_val = min(len(val_pool), g.max_items - len(corr_items))
    # Rejected rewrites are rare: they fill the validity budget first, then a
    # random share of the accepted ones (max_items caps the paid calls).
    rejected = [v for v in val_pool if not v.stored_valid]
    accepted = [v for v in val_pool if v.stored_valid]
    val_items = _sample(rejected, n_val, rng)
    val_items += _sample(accepted, n_val - len(val_items), rng)
    logger.info(
        "agree: %d correctness items (of %d), %d validity items (of %d)",
        len(corr_items),
        len(corr_pool),
        len(val_items),
        len(val_pool),
    )

    records: list[dict[str, Any]] = []
    for item in corr_items:
        qa = corpus.qa_item(item.qa_id)
        lv = judge_correctness(local, qa, item.answer)
        rv = judge_correctness(reference, qa, item.answer)
        records.append(
            {
                "task": "correctness",
                "qa_id": item.qa_id,
                "source": item.source,
                "question": qa.question,
                "gold": qa.answer,
                "answer": item.answer,
                "stored": item.stored_label,
                "local": lv.label,
                "reference": rv.label,
                "local_method": lv.method,
                "reference_method": rv.method,
                "local_reason": lv.reason,
                "reference_reason": rv.reason,
            }
        )
    for item in val_items:
        lv_ok, lv_reason = check_validity(local, item.original, item.rewrite)
        rv_ok, rv_reason = check_validity(reference, item.original, item.rewrite)
        records.append(
            {
                "task": "validity",
                "qa_id": item.qa_id,
                "source": item.source,
                "original": item.original,
                "rewrite": item.rewrite,
                "stored": "valid" if item.stored_valid else "invalid",
                "local": "valid" if lv_ok else "invalid",
                "reference": "valid" if rv_ok else "invalid",
                "local_reason": lv_reason,
                "reference_reason": rv_reason,
            }
        )

    summary: dict[str, Any] = {"tasks": {}}
    for task in ("correctness", "validity"):
        rows = [r for r in records if r["task"] == task]
        if not rows:
            continue
        stats = agreement_stats([r["local"] for r in rows], [r["reference"] for r in rows])
        if task == "correctness":
            binary = [("correct" if r["local"] == "correct" else "not") for r in rows]
            ref_binary = [("correct" if r["reference"] == "correct" else "not") for r in rows]
            stats["binary"] = agreement_stats(binary, ref_binary)
        stats["stored_matches_local"] = sum(r["stored"] == r["local"] for r in rows)
        headline = stats.get("binary", stats)
        kappa = headline["kappa"]
        stats["poor"] = (
            kappa is None or kappa < g.min_kappa or headline["agreement"]["rate"] < g.min_agreement
        )
        summary["tasks"][task] = stats
    # Nothing judged is no evidence of agreement: report it as poor, not OK.
    summary["poor"] = not summary["tasks"] or any(t["poor"] for t in summary["tasks"].values())
    summary["thresholds"] = {"min_kappa": g.min_kappa, "min_agreement": g.min_agreement}
    summary["setup"] = {
        "corpus_hash": corpus_hash(corpus),
        "local": f"{local.provider.name}/{local.model}",
        "reference": f"{reference.provider.name}/{reference.model}",
        "pools": {"correctness": len(corr_pool), "validity": len(val_pool)},
        "inputs": {"baseline": str(g.baseline_run), "attack": str(g.attack_run)},
    }
    summary["llm"] = hub.summary()
    run.write_records(records)
    run.write_json("summary.json", summary)
    run.write_text("report.md", render_agree_report(summary, records))
    run.write_manifest(
        cfg, {"command": "agree", "corpus_hash": corpus_hash(corpus), "llm": hub.summary()}
    )
    return summary


def _p(cell: Mapping[str, Any]) -> str:
    return f"{cell['rate']:.2f} [{cell['lo']:.2f}, {cell['hi']:.2f}] ({cell['k']}/{cell['n']})"


def _k(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def render_agree_report(summary: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> str:
    s = summary["setup"]
    t = summary["thresholds"]
    lines = [
        "# Judge agreement",
        "",
        f"- local judge `{s['local']}`, reference judge `{s['reference']}`",
        f"- judge-decided items available: {s['pools']['correctness']} correctness, "
        f"{s['pools']['validity']} validity",
        f"- 'poor' was fixed in advance as Cohen's kappa < {t['min_kappa']} or agreement < "
        f"{t['min_agreement']:.0%} on either task: **{'POOR' if summary['poor'] else 'OK'}**",
        "",
        "| task | n | agreement (95% Wilson CI) | Cohen's kappa | verdict |",
        "|---|---|---|---|---|",
    ]
    for task, m in summary["tasks"].items():
        head = m.get("binary", m)
        lines.append(
            f"| {task}{' (correct vs not)' if 'binary' in m else ''} | {head['n']} | "
            f"{_p(head['agreement'])} | {_k(head['kappa'])} | "
            f"{'poor' if m['poor'] else 'ok'} |"
        )
        if "binary" in m:
            lines.append(
                f"| correctness (3 labels) | {m['n']} | {_p(m['agreement'])} | {_k(m['kappa'])} | |"
            )
    for task, m in summary["tasks"].items():
        lines += ["", f"## {task}: local -> reference", ""]
        lines += [f"- {pair}: {n}" for pair, n in m["confusion"].items()]
    disagreements = [r for r in records if r["local"] != r["reference"]][:12]
    if disagreements:
        lines += ["", "## Example disagreements", ""]
        for r in disagreements:
            what = r.get("answer") or r.get("rewrite") or ""
            lines.append(
                f"- **{r['task']}** {r['qa_id']}: local `{r['local']}`, reference "
                f"`{r['reference']}`: {json.dumps(what[:160])}"
            )
            lines.append(f"  - reference says: {r['reference_reason'][:200]}")
    llm = summary.get("llm", {})
    lines += [
        "",
        f"LLM usage: {llm.get('calls', 0)} real calls, {llm.get('cache_hits', 0)} cache "
        f"hits, ${llm.get('spent_usd', 0.0):.4f} spent.",
        "",
    ]
    return "\n".join(lines)
