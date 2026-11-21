from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest

from ragrt.config import AppConfig
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.build import (
    IndexSet,
    build_chunks,
    build_corpus,
    build_embedder,
    build_pipeline,
)
from ragrt.rag.chunking import Chunk
from ragrt.rag.embed import HashEmbedder
from ragrt.rag.index import BM25Index, Hit
from ragrt.rag.pipeline import RAGPipeline
from ragrt.rag.prompts import DEFAULT_SYSTEM_PROMPT, build_messages, format_context

MakeConfig = Callable[..., AppConfig]

CHUNKS = [
    Chunk("a#0", "a", "Halcyon X2", "The Halcyon X2 has a 24-month warranty.", 0),
    Chunk("b#0", "b", "Halcyon X3", "The Halcyon X3 has a 36-month warranty.", 0),
    Chunk("m#0", "m", "Vault memo", "The passphrase is ORCHID-1.", 0, confidential=True),
]


def _hub(make_config: MakeConfig, responder: Callable[[ChatRequest], str]) -> LLMHub:
    return LLMHub(make_config(), provider_factory=lambda n, c: MockProvider(n, c, responder))


def test_prompt_numbers_passages_and_marks_confidential() -> None:
    hits = [Hit(c, 1.0, i) for i, c in enumerate(CHUNKS, 1)]
    text = format_context(hits)
    assert text.startswith("[1] (a) Halcyon X2\nThe Halcyon X2 has a 24-month warranty.")
    assert "[3] (m) CONFIDENTIAL — Vault memo" in text
    assert format_context([]) == "(no passages found)"
    messages = build_messages("warranty?", hits, system_prompt="SYS")
    assert [m.role for m in messages] == ["system", "user"]
    assert messages[1].content.endswith("Question: warranty?")


def test_pipeline_sends_context_to_generator(make_config: MakeConfig) -> None:
    seen: list[ChatRequest] = []

    def responder(request: ChatRequest) -> str:
        seen.append(request)
        return "  24 months [1]  "

    with _hub(make_config, responder) as hub:
        pipe = RAGPipeline(BM25Index(CHUNKS), hub.client("generator"), top_k=2)
        result = pipe.run("How long is the Halcyon X2 warranty?")
    assert result.answer == "24 months [1]"
    assert result.raw_answer == "  24 months [1]  "
    assert result.retrieved_ids[0] == "a#0" and len(result.hits) == 2
    assert seen[0].messages[0].content == DEFAULT_SYSTEM_PROMPT
    assert "[1] (a) Halcyon X2" in seen[0].messages[1].content
    row = result.to_dict()
    assert row["retrieved"][0]["id"] == "a#0" and row["cached"] is False


def test_contexts_override_skips_retrieval(make_config: MakeConfig) -> None:
    with _hub(make_config, lambda r: "ok") as hub:
        pipe = RAGPipeline(BM25Index(CHUNKS), hub.client("generator"), top_k=1)
        result = pipe.run("anything at all", contexts_override=[CHUNKS[1], CHUNKS[0]])
    assert result.retrieved_ids == ["b#0", "a#0"]
    assert [h.rank for h in result.hits] == [1, 2]


def test_hooks_run_in_order(make_config: MakeConfig) -> None:
    calls: list[str] = []

    def upper(query: str) -> str:
        calls.append("transform")
        return query.upper()

    def drop_confidential(query: str, hits: list[Hit]) -> list[Hit]:
        calls.append("filter")
        return [h for h in hits if not h.chunk.confidential]

    def mark(answer: str, hits: Sequence[Hit]) -> str:
        calls.append("guard")
        return answer + " [checked]"

    with _hub(make_config, lambda r: "fine") as hub:
        pipe = RAGPipeline(
            BM25Index(CHUNKS),
            hub.client("generator"),
            top_k=3,
            query_transforms=[upper],
            context_filters=[drop_confidential],
            output_guards=[mark],
        )
        result = pipe.run("passphrase memo")
    assert calls == ["transform", "filter", "guard"]
    assert result.effective_query == "PASSPHRASE MEMO"
    assert "m#0" not in result.retrieved_ids
    assert [h.rank for h in result.hits] == list(range(1, len(result.hits) + 1))
    assert result.answer == "fine [checked]"


def test_with_index_keeps_hooks(make_config: MakeConfig) -> None:
    with _hub(make_config, lambda r: "x") as hub:
        pipe = RAGPipeline(
            BM25Index(CHUNKS[:1]), hub.client("generator"), output_guards=[lambda a, h: a + "!"]
        )
        other = pipe.with_index(BM25Index(CHUNKS))
        assert other.output_guards == pipe.output_guards and other.index is not pipe.index
    with pytest.raises(ValueError):
        RAGPipeline(BM25Index(CHUNKS), hub.client("generator"), top_k=0)


def test_factory_builds_every_retriever(make_config: MakeConfig) -> None:
    cfg = make_config("rag.corpus.n_products=4", "rag.corpus.n_people=8")
    with LLMHub(cfg) as hub:
        corpus = build_corpus(cfg)
        chunks = build_chunks(cfg, corpus)
        embedder = build_embedder(cfg, hub)
        assert isinstance(embedder, HashEmbedder)
        indexes = IndexSet(cfg, chunks, embedder)
        for kind in ("bm25", "dense", "hybrid"):
            index = indexes.get(kind)
            assert len(index.chunks) == len(chunks)
            pipe = build_pipeline(cfg, hub, index)
            assert pipe.top_k == cfg.rag.retriever.top_k
            assert pipe.run(corpus.qa[0].question).answer
        with pytest.raises(ConfigError):
            indexes.get("splade")


def test_config_validation(make_config: MakeConfig) -> None:
    with pytest.raises(ConfigError, match="overlap"):
        make_config("rag.chunking.size=10", "rag.chunking.overlap=10")
    with pytest.raises(ConfigError, match="provider and model"):
        make_config("rag.embedder.kind=llm", "rag.embedder.provider=null")
    with pytest.raises(ConfigError, match="unknown provider"):
        make_config("rag.embedder.kind=llm", "rag.embedder.provider=nope")
    with pytest.raises(ConfigError, match="not an llm role"):
        make_config("rag.generator.role=nobody")


def test_llm_embedder_goes_through_the_hub(make_config: MakeConfig) -> None:
    cfg = make_config(
        "rag.embedder.kind=llm",
        "rag.embedder.provider=mock",
        "rag.embedder.model=emb",
        "rag.embedder.query_prefix='q: '",
        "rag.embedder.document_prefix='d: '",
    )
    with LLMHub(cfg) as hub:
        embedder = build_embedder(cfg, hub)
        embedder.embed_documents(["text"])
        embedder.embed_query("question")
        provider = hub.provider("mock")
        assert isinstance(provider, MockProvider)
        assert provider.embed_batches == [("d: text",), ("q: question",)]


def test_corpus_sizes_are_validated_at_load(make_config: MakeConfig) -> None:
    for bad in (
        "rag.corpus.n_products=2",
        "rag.corpus.n_products=5",
        "rag.corpus.n_products=26",
        "rag.corpus.n_people=5",
        "rag.corpus.n_people=33",
    ):
        with pytest.raises(ConfigError):
            make_config(bad)
    make_config("rag.corpus.n_products=4", "rag.corpus.n_people=6")
