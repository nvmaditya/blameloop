"""Errors raised by the LLM client layer."""

from ragrt.errors import RagrtError


class LLMError(RagrtError):
    """Base class for LLM-layer errors."""


class ProviderConfigError(LLMError):
    """A provider is misconfigured (bad URL, missing API key, ...)."""


class PaidProviderBlockedError(LLMError):
    """A call would reach a paid API without explicit opt-in (llm.allow_paid)."""


class ProviderUnavailableError(LLMError):
    """The provider could not be reached (server not running, timeout, ...)."""


class ProviderResponseError(LLMError):
    """The provider answered with an error status or a malformed body."""


class ModelMismatchError(LLMError):
    """The server is serving a different model than the config expects."""


class BudgetExceededError(LLMError):
    """The hard call/token budget for this run is used up."""


class CacheMissError(LLMError):
    """Replay mode needed a cached response that does not exist."""


class CacheError(LLMError):
    """The on-disk response cache could not be opened, read or written."""
