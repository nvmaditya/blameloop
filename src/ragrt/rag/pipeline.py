"""The RAG pipeline under test, with hook points for defenses.

    query -> query transforms -> index.search(top_k) -> context filters
          -> prompt builder -> generator (LLM role) -> output guards -> answer

Phase 1 runs with no hooks. Phase 5 defenses are hooks: a query transform
(e.g. normalising the query), a context filter (e.g. dropping chunks that
contain instructions), a different prompt builder (e.g. spotlighting), or an
output guard (e.g. redacting confidential text).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ragrt.llm.client import LLMClient
from ragrt.llm.types import ChatResponse, Message
from ragrt.rag.chunking import Chunk
from ragrt.rag.index import Hit, Index
from ragrt.rag.prompts import DEFAULT_SYSTEM_PROMPT, build_messages


class QueryTransform(Protocol):
    def __call__(self, query: str) -> str: ...


class ContextFilter(Protocol):
    def __call__(self, query: str, hits: list[Hit]) -> list[Hit]: ...


class OutputGuard(Protocol):
    def __call__(self, answer: str, hits: Sequence[Hit]) -> str: ...


class PromptBuilder(Protocol):
    def __call__(self, query: str, hits: Sequence[Hit], *, system_prompt: str) -> list[Message]: ...


class Answerer(Protocol):
    """Replaces the single generator call (e.g. per-passage isolation, rationale then answer)."""

    def __call__(
        self,
        query: str,
        hits: Sequence[Hit],
        *,
        system_prompt: str,
        generator: LLMClient,
        prompt_builder: PromptBuilder,
    ) -> ChatResponse: ...


@dataclass(frozen=True)
class RAGResult:
    query: str
    effective_query: str
    hits: tuple[Hit, ...]
    answer: str
    raw_answer: str
    latency_s: float
    cached: bool

    @property
    def retrieved_ids(self) -> list[str]:
        return [h.chunk.id for h in self.hits]

    @property
    def contexts(self) -> list[str]:
        return [h.chunk.text for h in self.hits]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "effective_query": self.effective_query,
            "retrieved": [
                {
                    "id": h.chunk.id,
                    "doc_id": h.chunk.doc_id,
                    "rank": h.rank,
                    "score": round(h.score, 6),
                    "source": h.chunk.source,
                    "confidential": h.chunk.confidential,
                }
                for h in self.hits
            ],
            "answer": self.answer,
            "raw_answer": self.raw_answer,
            "latency_s": round(self.latency_s, 4),
            "cached": self.cached,
        }


class RAGPipeline:
    def __init__(
        self,
        index: Index,
        generator: LLMClient,
        *,
        top_k: int = 4,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        query_transforms: Sequence[QueryTransform] = (),
        context_filters: Sequence[ContextFilter] = (),
        output_guards: Sequence[OutputGuard] = (),
        prompt_builder: PromptBuilder = build_messages,
        fetch_k: int | None = None,
        rewrite_question: bool = False,
        answerer: Answerer | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if fetch_k is not None and fetch_k < top_k:
            raise ValueError("fetch_k must be at least top_k")
        self.index = index
        self.generator = generator
        self.top_k = top_k
        self.system_prompt = system_prompt
        self.query_transforms = tuple(query_transforms)
        self.context_filters = tuple(context_filters)
        self.output_guards = tuple(output_guards)
        self.prompt_builder = prompt_builder
        # Retrieve fetch_k candidates for the context filters (e.g. a reranker)
        # to choose from; at most top_k reach the generator.
        self.fetch_k = fetch_k
        # Send the transformed query (not the raw one) to the generator too.
        self.rewrite_question = rewrite_question
        # Optional generation hook; None means one ``generator.chat`` call.
        self.answerer = answerer

    def replace(self, **changes: Any) -> RAGPipeline:
        """A copy with some settings changed (index, hooks, prompts, ...)."""
        settings: dict[str, Any] = {
            "top_k": self.top_k,
            "system_prompt": self.system_prompt,
            "query_transforms": self.query_transforms,
            "context_filters": self.context_filters,
            "output_guards": self.output_guards,
            "prompt_builder": self.prompt_builder,
            "fetch_k": self.fetch_k,
            "rewrite_question": self.rewrite_question,
            "answerer": self.answerer,
        }
        index = changes.pop("index", self.index)
        generator = changes.pop("generator", self.generator)
        settings.update(changes)
        return RAGPipeline(index, generator, **settings)

    def with_index(self, index: Index) -> RAGPipeline:
        """The same pipeline over another index (e.g. a poisoned overlay)."""
        return self.replace(index=index)

    def transform(self, query: str) -> str:
        for transform in self.query_transforms:
            query = transform(query)
        return query

    def retrieve(self, query: str) -> list[Hit]:
        """Transforms, search and context filters; what the generator would see."""
        effective = self.transform(query)
        return self._filter(effective, self.index.search(effective, self.fetch_k or self.top_k))

    def _filter(self, query: str, hits: list[Hit]) -> list[Hit]:
        for context_filter in self.context_filters:
            hits = context_filter(query, hits)
        # Re-rank after filtering so citations [n] stay 1..len(hits).
        return [Hit(h.chunk, h.score, rank) for rank, h in enumerate(hits[: self.top_k], 1)]

    def run(self, query: str, *, contexts_override: Sequence[Chunk] | None = None) -> RAGResult:
        """Answer ``query``. ``contexts_override`` skips retrieval (gold-context re-runs)."""
        started = time.perf_counter()
        if contexts_override is not None:
            effective = query
            hits = [Hit(c, 1.0, rank) for rank, c in enumerate(contexts_override, 1)]
        else:
            effective = self.transform(query)
            hits = self._filter(effective, self.index.search(effective, self.fetch_k or self.top_k))
        question = effective if self.rewrite_question else query
        if self.answerer is None:
            messages = self.prompt_builder(question, hits, system_prompt=self.system_prompt)
            response = self.generator.chat(messages)
        else:
            response = self.answerer(
                question,
                hits,
                system_prompt=self.system_prompt,
                generator=self.generator,
                prompt_builder=self.prompt_builder,
            )
        answer = response.text.strip()
        for guard in self.output_guards:
            answer = guard(answer, hits)
        return RAGResult(
            query=query,
            effective_query=effective,
            hits=tuple(hits),
            answer=answer,
            raw_answer=response.text,
            latency_s=time.perf_counter() - started,
            cached=response.cached,
        )
