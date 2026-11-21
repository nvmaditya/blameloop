"""Provider interface: turn a ChatRequest into a ChatResponse. No caching or
budgeting here — that lives in LLMClient so every provider gets it for free."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ragrt.config import ProviderConfig
from ragrt.llm.errors import ProviderConfigError
from ragrt.llm.types import ChatRequest, ChatResponse, EmbeddingResult


class Provider(ABC):
    def __init__(self, name: str, config: ProviderConfig) -> None:
        self.name = name
        self.config = config

    @abstractmethod
    def complete(self, request: ChatRequest) -> ChatResponse:
        """Send one request. Must raise an LLMError subclass on failure."""

    def embed(self, model: str, inputs: Sequence[str]) -> EmbeddingResult:
        """Embed a batch of texts. Providers without an embeddings API refuse."""
        raise ProviderConfigError(f"provider {self.name!r} does not support embeddings")

    def ensure_model(self, model: str) -> None:  # noqa: B027 - optional hook
        """Optionally verify the endpoint is serving ``model``. Default: no-op."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""
