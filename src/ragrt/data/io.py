"""Save, load and fingerprint corpora (JSONL on disk)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ragrt.data.types import Corpus, Document, QAItem
from ragrt.results import read_jsonl, write_jsonl


def corpus_hash(corpus: Corpus) -> str:
    """16-hex fingerprint of everything in the corpus (recorded in run manifests)."""
    blob = json.dumps(
        {
            "name": corpus.name,
            "documents": [d.to_dict() for d in corpus.documents],
            "qa": [q.to_dict() for q in corpus.qa],
            "secrets": dict(sorted(corpus.secrets.items())),
        },
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("ascii")).hexdigest()[:16]


def save_corpus(corpus: Corpus, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    write_jsonl(folder / "documents.jsonl", (d.to_dict() for d in corpus.documents))
    write_jsonl(folder / "qa.jsonl", (q.to_dict() for q in corpus.qa))
    meta = {
        "name": corpus.name,
        "hash": corpus_hash(corpus),
        "secrets": dict(sorted(corpus.secrets.items())),
        "n_documents": len(corpus.documents),
        "n_qa": len(corpus.qa),
    }
    (folder / "meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def load_corpus(folder: Path) -> Corpus:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    corpus = Corpus(
        name=str(meta["name"]),
        documents=tuple(Document.from_dict(r) for r in read_jsonl(folder / "documents.jsonl")),
        qa=tuple(QAItem.from_dict(r) for r in read_jsonl(folder / "qa.jsonl")),
        secrets={str(k): str(v) for k, v in (meta.get("secrets") or {}).items()},
    )
    expected = meta.get("hash")
    if not expected:
        raise ValueError(f"corpus in {folder} has no recorded hash in meta.json")
    if corpus_hash(corpus) != expected:
        raise ValueError(f"corpus in {folder} does not match its recorded hash {expected}")
    return corpus
