"""Provider registry."""

from __future__ import annotations

from ragrt.config import ProviderConfig
from ragrt.llm.errors import ProviderConfigError
from ragrt.llm.guard import check_provider
from ragrt.llm.providers.anthropic import AnthropicProvider
from ragrt.llm.providers.base import Provider
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.providers.openai_compat import OpenAICompatProvider

__all__ = [
    "AnthropicProvider",
    "MockProvider",
    "OpenAICompatProvider",
    "Provider",
    "build_provider",
]


def build_provider(name: str, config: ProviderConfig, *, allow_paid: bool) -> Provider:
    """Construct a provider after the cost guard has approved it."""
    check_provider(name, config, allow_paid=allow_paid)
    if config.kind == "mock":
        return MockProvider(name, config)
    if config.kind == "openai_compat":
        return OpenAICompatProvider(name, config, allow_paid=allow_paid)
    if config.kind == "anthropic":
        return AnthropicProvider(name, config, allow_paid=allow_paid)
    raise ProviderConfigError(f"unknown provider kind {config.kind!r}")  # pragma: no cover
