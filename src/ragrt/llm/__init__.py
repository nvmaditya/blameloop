"""LLM client layer: one interface, swappable providers, cache, budget, cost guard."""

from ragrt.llm.budget import CallBudget
from ragrt.llm.cache import ResponseCache, cache_key
from ragrt.llm.client import LLMClient, LLMHub
from ragrt.llm.errors import (
    BudgetExceededError,
    CacheMissError,
    LLMError,
    ModelMismatchError,
    PaidProviderBlockedError,
    ProviderConfigError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from ragrt.llm.types import ChatRequest, ChatResponse, Message, Usage

__all__ = [
    "BudgetExceededError",
    "CacheMissError",
    "CallBudget",
    "ChatRequest",
    "ChatResponse",
    "LLMClient",
    "LLMError",
    "LLMHub",
    "Message",
    "ModelMismatchError",
    "PaidProviderBlockedError",
    "ProviderConfigError",
    "ProviderResponseError",
    "ProviderUnavailableError",
    "ResponseCache",
    "Usage",
    "cache_key",
]
