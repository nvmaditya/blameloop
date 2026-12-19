"""Plain data types passed between the client, cache and providers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal, cast

Role = Literal["system", "user", "assistant"]
_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


MessageLike = Message | Mapping[str, str] | tuple[str, str]


def to_messages(items: str | Sequence[MessageLike]) -> tuple[Message, ...]:
    """Normalise a prompt string or a list of messages into ``Message`` objects."""
    if isinstance(items, str):
        return (Message("user", items),)
    out: list[Message] = []
    for item in items:
        if isinstance(item, Message):
            msg = item
        elif isinstance(item, tuple):
            role, content = item
            msg = _make(role, content)
        else:
            msg = _make(item.get("role", ""), item.get("content", ""))
        out.append(msg)
    if not out:
        raise ValueError("at least one message is required")
    return tuple(out)


def _make(role: str, content: str) -> Message:
    if role not in _ROLES:
        raise ValueError(f"message role must be one of {sorted(_ROLES)}, got {role!r}")
    if not isinstance(content, str):
        raise TypeError("message content must be a string")
    return Message(cast(Role, role), content)


def derive_seed(seed: int, salt: str) -> int:
    """Deterministic per-sample seed: same (seed, salt) -> same seed, 31-bit."""
    digest = hashlib.sha256(f"{seed}:{salt}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True)
class ChatRequest:
    """A fully-resolved chat completion request (defaults already applied)."""

    model: str
    messages: tuple[Message, ...]
    temperature: float
    top_p: float
    max_tokens: int
    seed: int | None
    stop: tuple[str, ...] = ()
    response_format: Mapping[str, Any] | None = None
    # Distinguishes deliberate repeated samples of the same prompt (e.g. an
    # attacker drawing 5 rewrites at temperature 0.9). It is part of the cache
    # key but never sent; instead the client derives a distinct seed per salt
    # (see derive_seed), so samples really differ and stay reproducible.
    cache_salt: str | None = None
    # A fresh sample of an otherwise identical request (LLMClient.resampled):
    # part of the cache key only. Unlike cache_salt it changes nothing that is
    # sent, not even the seed, so the reply measures the model's own variance.
    resample: str | None = None

    def payload(self) -> dict[str, Any]:
        """OpenAI-compatible request body."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_dict() for m in self.messages],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            body["seed"] = self.seed
        if self.stop:
            body["stop"] = list(self.stop)
        if self.response_format is not None:
            body["response_format"] = dict(self.response_format)
        return body

    def cache_identity(self) -> dict[str, Any]:
        """Everything that can change the output — the input to the cache key.

        ``resample`` is added only when set, so every earlier key is unchanged."""
        identity = {**self.payload(), "cache_salt": self.cache_salt}
        if self.resample is not None:
            identity["resample"] = self.resample
        return identity


@dataclass(frozen=True)
class EmbeddingResult:
    """Vectors for a batch of inputs, in input order."""

    vectors: tuple[tuple[float, ...], ...]
    model: str
    provider: str
    prompt_tokens: int = 0


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class ChatResponse:
    text: str
    model: str
    provider: str
    usage: Usage = Usage()
    finish_reason: str | None = None
    system_fingerprint: str | None = None
    latency_s: float = 0.0
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ChatResponse:
        fields = dict(data)
        fields["usage"] = Usage(**fields.get("usage", {}))
        return cls(**fields)

    def as_cached(self) -> ChatResponse:
        return replace(self, cached=True)
