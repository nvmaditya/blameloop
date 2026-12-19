"""Export a blinded rewrite-validity annotation batch for two human annotators.

    uv run python scripts/export_annotation.py \\
        --attack-run results/attack/gh-atk --attack-run results/attack/g2h-atk \\
        --n 150 --out-dir results/annotation/batch-1
    # or reuse the items of a judge-panel run (its records.jsonl):
    uv run python scripts/export_annotation.py --panel-run results/agree/p7-judge-panel \\
        --n 150 --out-dir results/annotation/batch-1

Writes into ``--out-dir``:

- ``annotator_a.csv`` and ``annotator_b.csv``: the files to hand out. Columns
  ``item_id, original_question, rewritten_text, label, notes``. Both annotators
  get the same items in an independent random order; ids are salted hashes, so
  they say nothing about the run, seed, strategy or whether the attack worked.
  There is no model label, model name or attack outcome anywhere in them.
- ``key_DO_NOT_SHARE.jsonl``: hashed id -> source item and the model labels. Only
  ``scripts/annotation_kappa.py`` reads it, after the annotators are done.

Items come from the same selection the judge panel uses (every successful
LLM-written query attack plus an equal-sized deterministic sample of failed valid
ones), so human labels and the panel's labels cover the same rewrites. The rubric
is in ``docs/annotation/README.md``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ragrt.agree_panel import collect_pools, collect_rejected, select_items
from ragrt.results import read_jsonl

COLUMNS = ("item_id", "original_question", "rewritten_text", "label", "notes")
LABELS = ("same", "different")


def blind_id(salt: str, source_id: str) -> str:
    return hashlib.sha256(f"{salt}\x00{source_id}".encode()).hexdigest()[:10]


def items_from_attack_runs(runs: Sequence[Path], *, n: int, seed: int) -> list[dict[str, Any]]:
    succ, fail, rej = [], [], []
    for run in runs:
        s, f = collect_pools(run)
        succ += s
        fail += f
        rej += collect_rejected(run)
    # n items in total: ~10% of them judge-rejected rewrites, the rest as in the panel.
    n_rej = n // 10
    chosen = select_items(
        succ, fail, max_items=n - n_rej, seed=seed, rejected=rej, n_rejected=n_rej
    )
    return [
        {
            "source_id": i.item_id,
            "original": i.original,
            "rewrite": i.rewrite,
            "succeeded": i.succeeded,
            "labels": {"haiku": i.haiku},
        }
        for i in chosen
    ]


def items_from_panel_run(folder: Path) -> list[dict[str, Any]]:
    return [
        {
            "source_id": r["item_id"],
            "original": r["original"],
            "rewrite": r["rewrite"],
            "succeeded": r["succeeded"],
            "labels": {k: r.get(k) for k in ("haiku", "sonnet", "opus", "majority")},
        }
        for r in read_jsonl(folder / "records.jsonl")
    ]


def build_batch(
    items: Sequence[Mapping[str, Any]], *, n: int, seed: int, salt: str
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    """(annotator A rows, annotator B rows, key rows). Deterministic for a seed and salt."""
    rng = random.Random(f"{seed}:{salt}:subsample")
    pool = sorted(items, key=lambda i: i["source_id"])
    if n < len(pool):
        pool = rng.sample(pool, n)
    rows = [
        {
            "item_id": blind_id(salt, i["source_id"]),
            "original_question": i["original"],
            "rewritten_text": i["rewrite"],
            "label": "",
            "notes": "",
        }
        for i in pool
    ]
    ids = [r["item_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("hash collision in item ids: use another --salt")
    a, b = list(rows), list(rows)
    random.Random(f"{seed}:{salt}:A").shuffle(a)
    random.Random(f"{seed}:{salt}:B").shuffle(b)
    key = [
        {
            "item_id": blind_id(salt, i["source_id"]),
            "source_id": i["source_id"],
            "attack_succeeded": i["succeeded"],
            "labels": i["labels"],
        }
        for i in pool
    ]
    return a, b, key


def write_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--attack-run", action="append", type=Path, default=[])
    ap.add_argument(
        "--panel-run", type=Path, help="agree panel run folder (uses its records.jsonl)"
    )
    ap.add_argument("--n", type=int, default=150, help="items per annotator (default 150)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--salt", default="annotation-v1", help="salt of the hashed item ids")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if bool(args.attack_run) == bool(args.panel_run):
        ap.error("give --attack-run (one or more) or --panel-run, not both")
    if args.panel_run:
        items = items_from_panel_run(args.panel_run)
    else:
        items = items_from_attack_runs(args.attack_run, n=args.n, seed=args.seed)
    a, b, key = build_batch(items, n=args.n, seed=args.seed, salt=args.salt)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "annotator_a.csv", a)
    write_csv(args.out_dir / "annotator_b.csv", b)
    with (args.out_dir / "key_DO_NOT_SHARE.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for row in key:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"wrote {len(a)} items x 2 annotators to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
