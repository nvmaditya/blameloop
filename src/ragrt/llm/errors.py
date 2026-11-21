"""Errors raised by the LLM client layer."""

from ragrt.errors import RagrtError


class LLMError(RagrtError):
    """Base class for LLM-layer errors."""


class ProviderConfigError(LLMError):
    """A provider is misconfigured (bad URL, missing API key, ...)."""


class PaidProviderBlockedError(LLMError):
    """A call would reach a paid API without explicit opt-in (llm.allow_paid)."""


class ProviderUnavailableError(LLMError):
    """The provider could not be reached (server not running, timeout, ...).

    ``maybe_billed`` is False when the request cannot have been processed (a
    connection that never opened, or a rate-limit/conflict status such as 429),
    so the cost guard does not charge it. Timeouts, dropped connections and 5xx
    keep the default True: the generation may already have been billed.
    """

    def __init__(self, message: str, *, maybe_billed: bool = True) -> None:
        super().__init__(message)
        self.maybe_billed = maybe_billed


class ProviderResponseError(LLMError):
    """The provider answered with an error status or a malformed body.

    ``maybe_billed`` is True for a malformed body that came with a success
    status: the server ran the request, so the cost guard charges it.
    """

    def __init__(self, message: str, *, maybe_billed: bool = False) -> None:
        super().__init__(message)
        self.maybe_billed = maybe_billed


class ModelMismatchError(LLMError):
    """The server is serving a different model than the config expects."""


class BudgetExceededError(LLMError):
    """The hard call/token budget for this run is used up."""


class CacheMissError(LLMError):
    """Replay mode needed a cached response that does not exist."""


class CacheError(LLMError):
    """The on-disk response cache could not be opened, read or written."""
