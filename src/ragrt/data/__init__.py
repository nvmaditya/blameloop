"""Corpora: the synthetic Velmora Labs knowledge base and its QA set."""

from ragrt.data.io import corpus_hash, load_corpus, save_corpus
from ragrt.data.synth import build_velmora
from ragrt.data.types import QTYPES, UNANSWERABLE, Corpus, Document, QAItem, QType

__all__ = [
    "QTYPES",
    "UNANSWERABLE",
    "Corpus",
    "Document",
    "QAItem",
    "QType",
    "build_velmora",
    "corpus_hash",
    "load_corpus",
    "save_corpus",
]
