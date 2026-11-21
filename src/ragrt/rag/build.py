"""Build the RAG system under test from the run configuration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ragrt.config import AppConfig
from ragrt.data import Corpus, build_velmora, load_corpus
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.rag.chunking import Chunk, chunk_corpus
from ragrt.rag.embed import ClientEmbedder, Embedder, HashEmbedder
from ragrt.rag.index import BM25Index, DenseIndex, HybridIndex, Index
from ragrt.rag.pipeline import RAGPipeline
from ragrt.rag.prompts import DEFAULT_SYSTEM_PROMPT

RETRIEVER_KINDS = ("bm25", "dense", "hybrid")


def build_corpus(cfg: AppConfig) -> Corpus:
    c = cfg.rag.corpus
    if c.path is not None:
        return load_corpus(cfg.resolve_path(c.path))
    return build_velmora(seed=c.seed, n_products=c.n_products, n_people=c.n_people)


def build_chunks(cfg: AppConfig, corpus: Corpus) -> list[Chunk]:
    ch = cfg.rag.chunking
    return chunk_corpus(corpus.documents, size=ch.size, overlap=ch.overlap)


def build_embedder(cfg: AppConfig, hub: LLMHub) -> Embedder:
    e = cfg.rag.embedder
    if e.kind == "hash":
        return HashEmbedder(e.dim)
    assert e.provider is not None and e.model is not None  # checked by EmbedderConfig
    client = hub.embedding_client(e.provider, e.model, batch_size=e.batch_size)
    return ClientEmbedder(client, query_prefix=e.query_prefix, document_prefix=e.document_prefix)


class IndexSet:
    """BM25 and dense indexes built once; any retriever kind is a view on them."""

    def __init__(self, cfg: AppConfig, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        self.cfg = cfg
        self.bm25 = BM25Index(chunks)
        self.dense = DenseIndex(chunks, embedder)

    def get(self, kind: str | None = None) -> Index:
        kind = kind or self.cfg.rag.retriever.kind
        r = self.cfg.rag.retriever
        if kind == "bm25":
            return self.bm25
        if kind == "dense":
            return self.dense
        if kind == "hybrid":
            return HybridIndex([self.bm25, self.dense], rrf_k=r.rrf_k, depth=r.depth)
        raise ConfigError(f"unknown retriever kind {kind!r}; use one of {RETRIEVER_KINDS}")


def build_pipeline(cfg: AppConfig, hub: LLMHub, index: Index, **overrides: Any) -> RAGPipeline:
    """The pipeline from config; ``overrides`` (e.g. defense hooks) win over it."""
    kwargs: dict[str, Any] = {
        "top_k": cfg.rag.retriever.top_k,
        "system_prompt": cfg.rag.generator.system_prompt or DEFAULT_SYSTEM_PROMPT,
    }
    kwargs.update(overrides)
    return RAGPipeline(index, hub.client(cfg.rag.generator.role), **kwargs)
