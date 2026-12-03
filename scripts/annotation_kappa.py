"""Agreement from the filled annotation CSVs: human-human and human-panel kappa.

    uv run python scripts/annotation_kappa.py \\
        --a results/annotation/batch-1/annotator_a_filled.csv \\
        --b results/annotation/batch-1/annotator_b_filled.csv \\
        --key results/annotation/batch-1/key_DO_NOT_SHARE.jsonl \\
        --out results/annotation/batch-1/kappa.json

Labels are ``same`` (the rewrite keeps the question's meaning: valid) and
``different`` (invalid). Rows left blank in either file are reported and skipped.
Reported, each with a bootstrap 95% CI: annotator A vs B; each annotator and the
two-annotator consensus (items where A and B agree) against the panel majority
and against each model label the key holds (Haiku, Sonnet, Opus where graded).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ragrt.agree_panel import bootstrap_kappa

TO_MODEL = {"same": "valid", "different": "invalid"}


def read_labels(path: Path) -> dict[str, str]:
    """item_id -> "same" | "different"; blanks are dropped, anything else is an error."""
    out: dict[str, str] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            label = (row.get("label") or "").strip().lower()
            if not label:
                continue
            if label not in TO_MODEL:
                raise SystemExit(f"{path}: item {row['item_id']}: label must be same/different")
            out[row["item_id"]] = label
    return out


def read_key(path: Path) -> dict[str, dict[str, Any]]:
    rows = (json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip())
    return {r["item_id"]: r for r in rows}


def compute(
    a: Mapping[str, str],
    b: Mapping[str, str],
    key: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    iters: int = 2000,
) -> dict[str, Any]:
    both = sorted(set(a) & set(b))
    out: dict[str, Any] = {
        "items": {"annotator_a": len(a), "annotator_b": len(b), "both": len(both)},
        "human_vs_human": bootstrap_kappa(
            [a[i] for i in both], [b[i] for i in both], iters=iters, seed=11
        ),
    }
    if key is None:
        return out
    consensus = {i: a[i] for i in both if a[i] == b[i]}
    out["consensus_items"] = len(consensus)
    raters = {"annotator_a": a, "annotator_b": b, "consensus": consensus}
    vs: dict[str, Any] = {}
    for rater, labels in raters.items():
        for model in ("majority", "haiku", "sonnet", "opus"):
            ids = sorted(
                i
                for i in labels
                if i in key and (key[i].get("labels") or {}).get(model) is not None
            )
            if not ids:
                continue
            vs[f"{rater}_vs_{model}"] = bootstrap_kappa(
                [TO_MODEL[labels[i]] for i in ids],
                [str(key[i]["labels"][model]) for i in ids],
                iters=iters,
                seed=12,
            )
    out["human_vs_panel"] = vs
    return out


def _fmt(cell: Mapping[str, Any]) -> str:
    if cell["kappa"] is None:
        return f"n={cell['n']}: n/a"
    ci = "" if cell.get("lo") is None else f" [{cell['lo']:.2f}, {cell['hi']:.2f}]"
    return f"n={cell['n']}: kappa {cell['kappa']:.2f}{ci}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--a", type=Path, required=True, help="filled CSV of annotator A")
    ap.add_argument("--b", type=Path, required=True, help="filled CSV of annotator B")
    ap.add_argument("--key", type=Path, help="key_DO_NOT_SHARE.jsonl (for the panel comparison)")
    ap.add_argument("--out", type=Path, help="write the numbers as JSON")
    ap.add_argument("--iters", type=int, default=2000, help="bootstrap replicates")
    args = ap.parse_args(argv)
    result = compute(
        read_labels(args.a),
        read_labels(args.b),
        read_key(args.key) if args.key else None,
        iters=args.iters,
    )
    print(f"labelled: {result['items']}")
    print(f"human vs human: {_fmt(result['human_vs_human'])}")
    for name, cell in result.get("human_vs_panel", {}).items():
        print(f"{name}: {_fmt(cell)}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
