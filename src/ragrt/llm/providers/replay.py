"""Stand-in provider for ``llm.cache.mode: replay``.

Replay never touches the network, so it must not need API keys or
``llm.allow_paid`` either: results produced once with a hosted judge can be
re-created offline (e.g. in CI or on the other laptop) from the cache alone.
"""

from __future__ import annotations

from collections.abc import Sequence

from ragrt.llm.errors import CacheMissError
from ragrt.llm.providers.base import Provider
from ragrt.llm.types import ChatRequest, ChatResponse, EmbeddingResult


class ReplayOnlyProvider(Provider):
    def complete(self, request: ChatRequest) -> ChatResponse:
        raise CacheMissError(
            f"replay mode: provider {self.name!r} must not be called (model {request.model!r})"
        )

    def embed(self, model: str, inputs: Sequence[str]) -> EmbeddingResult:
        raise CacheMissError(
            f"replay mode: provider {self.name!r} must not be called (embedding model {model!r})"
        )
