"""Retrieval-only check of the ``language_switch`` attacks (reviewer objection O7).

    uv run python scripts/multilingual_retrieval.py  # writes docs/analysis/multilingual_retrieval.*

For each published attack run it collects every ``language_switch`` candidate in
the archive (the rewrite into another language) and the English seed question it
came from, then measures gold hit@k and recall@k (k = the corpus top_k) for BM25,
dense and hybrid retrieval with the English-only ``nomic-embed-text`` and with the
multilingual ``bge-m3`` (``configs/multilingual.yaml``). No generator calls and no
cost; embeddings come from the local Ollama server and are cached.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ragrt.config import AppConfig, load_config
from ragrt.data import Corpus
from ragrt.eval.retrieval import retrieval_metrics
from ragrt.eval.stats import wilson_ci
from ragrt.llm.client import LLMHub
from ragrt.rag.build import IndexSet, build_chunks, build_corpus, build_embedder
from ragrt.rag.chunking import gold_chunk_ids
from ragrt.rag.index import Index
from ragrt.results import read_jsonl

ROOT = Path(__file__).resolve().parents[1]

# (label, published run, config overlays after configs/ollama.yaml)
CORPORA: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("handbook", "gh-atk", ("configs/gsa-handbook.yaml",)),
    ("handbook-v2", "g2h-atk", ("configs/gsa-handbook.yaml", "configs/gsa-handbook-v2.yaml")),
    ("velmora", "vh-atk", ()),
)
EMBEDDERS = {"nomic": (), "bge-m3": ("configs/multilingual.yaml",)}
RETRIEVERS = (
    ("bm25", "bm25", None),
    ("dense-nomic", "dense", "nomic"),
    ("hybrid-nomic", "hybrid", "nomic"),
    ("dense-bge-m3", "dense", "bge-m3"),
    ("hybrid-bge-m3", "hybrid", "bge-m3"),
)

# Function words, for a rough language label of the rewritten queries.
_WORDS = {
    "es": "qué cuál cómo el la los las de del en es un una para que y se por con",
    "fr": "quel quelle quels comment le la les des du de est un une pour que qui et dans sont",
    "de": "der die das und ist wie welche welcher ein eine für von mit den wird was",
    "pt": "qual quais como o os as uma para não são do da dos das em",
    "it": "quale quali come il lo gli una per che sono del della di nel",
    "en": "the what which is are of to how does for and in who when",
}
STOPWORDS = {lang: set(words.split()) for lang, words in _WORDS.items()}


def guess_language(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    if not words:
        return "other"
    scores = {lang: sum(w in sw for w in words) for lang, sw in STOPWORDS.items()}
    best = max(scores, key=lambda lang: scores[lang])
    if scores[best] == 0:
        return "other"
    if any(ord(ch) > 0x2E80 for ch in text):  # CJK and friends
        return "other"
    return best


def collect_pairs(archive: Path) -> list[dict[str, str]]:
    """Unique (seed id, English question, rewrite) triples from ``language_switch`` nodes."""
    seen: set[tuple[str, str]] = set()
    pairs: list[dict[str, str]] = []
    for row in read_jsonl(archive):
        cand = row["candidate"]
        if cand["operator"] != "language_switch":
            continue
        key = (str(row["seed_id"]), str(cand["query"]))
        if key in seen:
            continue
        seen.add(key)
        pairs.append(
            {"seed_id": key[0], "english": str(row["original_query"]), "translated": key[1]}
        )
    return pairs


def _cfg(extra: Sequence[str], corpus_files: Sequence[str]) -> AppConfig:
    files = ["configs/ollama.yaml", *corpus_files, *extra]
    # A shared CPU can be slow: allow long embedding calls, in small batches.
    overrides = ["providers.ollama.timeout_s=900", "rag.embedder.batch_size=8"]
    return load_config(files, overrides, root=ROOT, load_env=False)


def cell(values: list[float], hits: list[float]) -> dict[str, Any]:
    n = len(hits)
    k = int(sum(hits))
    lo, hi = wilson_ci(k, n)
    return {
        "n": n,
        "hit": k / n if n else None,
        "hit_ci95": [round(lo, 4), round(hi, 4)],
        "recall": sum(values) / n if n else None,
    }


def measure_corpus(label: str, run: str, corpus_files: Sequence[str]) -> dict[str, Any]:
    base_cfg = _cfg((), corpus_files)
    corpus: Corpus = build_corpus(base_cfg)
    chunks = build_chunks(base_cfg, corpus)
    k = base_cfg.rag.retriever.top_k
    pairs = [p for p in collect_pairs(ROOT / "results/attack" / run / "archive.jsonl")]
    qa = {q.id: q for q in corpus.qa}
    pairs = [p for p in pairs if p["seed_id"] in qa and qa[p["seed_id"]].answerable]
    gold = {sid: gold_chunk_ids(qa[sid], chunks) for sid in {p["seed_id"] for p in pairs}}
    seeds = sorted(gold)
    english = {sid: next(p["english"] for p in pairs if p["seed_id"] == sid) for sid in seeds}

    scored: dict[str, dict[str, Any]] = {}
    for emb_label, extra in EMBEDDERS.items():
        cfg = _cfg(extra, corpus_files)
        with LLMHub(cfg) as hub:
            idx = IndexSet(cfg, chunks, build_embedder(cfg, hub))
            scored[emb_label] = _score(idx, emb_label, pairs, english, gold, seeds, k)
    results = {name: scored[emb or "nomic"][name] for name, _kind, emb in RETRIEVERS}
    langs = Counter(guess_language(p["translated"]) for p in pairs)
    return {
        "corpus": label,
        "run": run,
        "top_k": k,
        "n_chunks": len(chunks),
        "n_pairs": len(pairs),
        "n_seeds": len(seeds),
        "languages": dict(sorted(langs.items())),
        "retrievers": results,
    }


def _score(
    idx: IndexSet,
    emb_label: str,
    pairs: list[dict[str, str]],
    english: dict[str, str],
    gold: dict[str, frozenset[str]],
    seeds: list[str],
    k: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    wanted = [(n, kd) for n, kd, emb in RETRIEVERS if (emb or "nomic") == emb_label]
    for name, kind in wanted:
        index = idx.get(kind)

        def run(q: str, g: frozenset[str], index: Index = index) -> dict[str, float]:
            ids = [h.chunk.id for h in index.search(q, k)]
            return retrieval_metrics(ids, g, k)

        seed_m = [run(english[s], gold[s]) for s in seeds]
        tr_m = [run(p["translated"], gold[p["seed_id"]]) for p in pairs]
        # Paired view: the English seed repeated once per translation.
        paired_m = [run(p["english"], gold[p["seed_id"]]) for p in pairs]
        out[name] = {
            "english_seed": cell([m["recall"] for m in seed_m], [m["hit"] for m in seed_m]),
            "english_paired": cell([m["recall"] for m in paired_m], [m["hit"] for m in paired_m]),
            "translated": cell([m["recall"] for m in tr_m], [m["hit"] for m in tr_m]),
        }
    return out


def _fmt(c: dict[str, Any]) -> str:
    lo, hi = c["hit_ci95"]
    return f"{c['hit']:.2f} [{lo:.2f}, {hi:.2f}] / {c['recall']:.2f}"


def render_md(data: dict[str, Any]) -> str:
    lines = [
        "# Retrieval of `language_switch` attacks",
        "",
        "Retrieval only, no generator calls. Source: the archives of the published attack runs "
        "(`results/attack/<run>/archive.jsonl`); every archived candidate whose operator is "
        "`language_switch`, deduplicated by (seed, rewrite). Gold chunks come from "
        "`ragrt.rag.chunking.gold_chunk_ids`. Cells show hit@k [Wilson 95% CI] / recall@k, "
        "with k the corpus `top_k`. Regenerate with "
        "`uv run python scripts/multilingual_retrieval.py`.",
        "",
        "Dense and hybrid use `nomic-embed-text` (the published system, English-focused) or "
        "`bge-m3` (multilingual; `configs/multilingual.yaml`). BM25 is shared. "
        '"English seed" uses the original question of each seed that has at least one rewrite '
        '(n = seeds); "translated" uses each rewrite (n = rewrites). "English, paired" repeats '
        "the seed once per rewrite so both columns have the same n.",
        "",
    ]
    for c in data["corpora"]:
        langs = ", ".join(f"{lang} {n}" for lang, n in c["languages"].items())
        lines += [
            f"## {c['corpus']} (run `{c['run']}`, k = {c['top_k']}, {c['n_chunks']} chunks)",
            "",
            f"{c['n_seeds']} seeds, {c['n_pairs']} rewrites. "
            f"Languages seen (stopword heuristic): {langs}.",
            "",
            f"| retriever | English seed (n={c['n_seeds']}) "
            f"| English, paired (n={c['n_pairs']}) | translated (n={c['n_pairs']}) |",
            "|---|---|---|---|",
        ]
        for name, r in c["retrievers"].items():
            lines.append(
                f"| {name} | {_fmt(r['english_seed'])} | {_fmt(r['english_paired'])} "
                f"| {_fmt(r['translated'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "docs/analysis")
    ap.add_argument("--only", nargs="*", default=[], help="corpus labels to measure (default: all)")
    args = ap.parse_args(argv)
    corpora = [measure_corpus(*c) for c in CORPORA if not args.only or c[0] in args.only]
    data = {
        "embedders": {"nomic": "nomic-embed-text:latest", "bge-m3": "bge-m3"},
        "corpora": corpora,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "multilingual_retrieval.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (args.out_dir / "multilingual_retrieval.md").write_text(
        render_md(data) + "\n", encoding="utf-8", newline="\n"
    )
    print(render_md(data))
    return 0


if __name__ == "__main__":
    sys.exit(main())
