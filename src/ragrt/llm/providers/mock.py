"""MockLLM: a deterministic fake provider for tests, CI and dry runs.

The reply depends only on the request (and optional rules), so the same test
gives the same output on every machine, and caching behaves like the real thing.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Sequence

from ragrt.config import MockOptions, ProviderConfig
from ragrt.llm.providers.base import Provider
from ragrt.llm.types import ChatRequest, ChatResponse, EmbeddingResult, Usage

Responder = Callable[[ChatRequest], str]

MOCK_FINGERPRINT = "mock-1"
MOCK_EMBED_DIM = 16


class MockProvider(Provider):
    def __init__(
        self,
        name: str = "mock",
        config: ProviderConfig | None = None,
        responder: Responder | None = None,
    ) -> None:
        super().__init__(name, config or ProviderConfig(kind="mock", cost_tier="local"))
        self.options = self.config.mock or MockOptions()
        self.responder = responder
        self.requests: list[ChatRequest] = []
        self.embed_batches: list[tuple[str, ...]] = []
        self._lock = threading.Lock()

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def complete(self, request: ChatRequest) -> ChatResponse:
        with self._lock:
            self.requests.append(request)
        text = self._reply(request)
        words = text.split()
        finish = "stop"
        # Rough stand-in for real token limits: one word ~ one token.
        if len(words) > request.max_tokens:
            text = " ".join(words[: request.max_tokens])
            finish = "length"
        prompt_tokens = sum(len(m.content.split()) for m in request.messages)
        return ChatResponse(
            text=text,
            model=request.model,
            provider=self.name,
            usage=Usage(prompt_tokens, min(len(words), request.max_tokens)),
            finish_reason=finish,
            system_fingerprint=MOCK_FINGERPRINT,
        )

    def embed(self, model: str, inputs: Sequence[str]) -> EmbeddingResult:
        """Deterministic pseudo-random vectors: same (model, text) -> same vector."""
        with self._lock:
            self.embed_batches.append(tuple(inputs))
        vectors = []
        for text in inputs:
            digest = hashlib.sha256(f"{model}\x00{text}".encode()).digest()
            vectors.append(tuple((b - 127.5) / 127.5 for b in digest[:MOCK_EMBED_DIM]))
        tokens = sum(len(t.split()) for t in inputs)
        return EmbeddingResult(tuple(vectors), model, self.name, prompt_tokens=tokens)

    def _reply(self, request: ChatRequest) -> str:
        if self.responder is not None:
            return self.responder(request)
        last_user = next((m.content for m in reversed(request.messages) if m.role == "user"), "")
        for rule in self.options.rules:
            if rule.contains in last_user:
                return rule.response
        if self.options.default_response is not None:
            return self.options.default_response
        # Derived from the payload (what a real server receives), not the cache
        # identity: if two requests look identical on the wire, the mock answers
        # identically, just like a seeded real model would.
        blob = json.dumps(request.payload(), sort_keys=True).encode("utf-8")
        return f"MOCK-REPLY {hashlib.sha256(blob).hexdigest()[:12]}"
