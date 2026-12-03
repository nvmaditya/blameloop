"""Claude through the official ``anthropic`` SDK (paid; opt-in only).

Built for Claude Haiku 5.5 as a cheap judge:

- sampling parameters (temperature, top_p) and the seed are never sent: Haiku
  5.5 rejects non-default values with a 400. They stay in the cache key, so
  caching and replay work exactly as for local models;
- thinking is ``disabled`` by default (``{"type": "disabled"}`` is accepted at
  the default effort): thinking tokens are billed as output and a judge does
  not need them;
- ``thinking: omit`` sends no thinking field and ``effort`` sends
  ``output_config.effort`` (Claude Opus 5.5 rejects ``disabled``); thinking
  blocks in the reply are ignored for the text, but their tokens are part of
  ``output_tokens`` and so are billed and counted;
- the conversation must end with a user turn (prefill returns a 400);
- ``allowed_models`` in the preset pins which models may be called at all,
  even with ``llm.allow_paid`` (so an accidental Opus run is impossible).

Retries follow the m0 rule: only statuses where the request was not processed
(429, 5xx, 529 overloaded) are retried; timeouts and dropped connections are
not, because the generation may already have been billed. The SDK's own retry
loop is therefore switched off.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from ragrt.config import ProviderConfig
from ragrt.llm.errors import ProviderConfigError, ProviderResponseError, ProviderUnavailableError
from ragrt.llm.guard import check_model, check_provider
from ragrt.llm.providers.base import Provider
from ragrt.llm.types import ChatRequest, ChatResponse, Usage

logger = logging.getLogger(__name__)

RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
# Refused before any generation ran: never billed, even once retries run out.
NOT_PROCESSED_STATUS = frozenset({408, 409, 425, 429})
MAX_BACKOFF_S = 30.0
CACHE_WRITE_FACTOR = 2
_NEVER_SENT = frozenset({"ConnectError", "ConnectTimeout", "PoolTimeout"})


class AnthropicProvider(Provider):
    def __init__(
        self,
        name: str,
        config: ProviderConfig,
        *,
        allow_paid: bool,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(name, config)
        api_key = check_provider(name, config, allow_paid=allow_paid)
        self._allow_paid = allow_paid
        self._sleep = sleep
        if client is None:
            import anthropic

            client = anthropic.Anthropic(
                api_key=api_key,
                base_url=config.base_url,
                timeout=config.timeout_s,
                max_retries=0,  # see module docstring
            )
        self._client = client

    def ensure_model(self, model: str) -> None:
        check_model(self.name, self.config, model, allow_paid=self._allow_paid)

    def complete(self, request: ChatRequest) -> ChatResponse:
        self.ensure_model(request.model)
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        messages = [m.to_dict() for m in request.messages if m.role != "system"]
        if not messages or messages[-1]["role"] != "user":
            raise ProviderConfigError(
                f"{self.name}: the last message must be from the user (prefill is not supported)"
            )
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_tokens,
            "messages": messages,
        }
        if self.config.thinking != "omit":
            kwargs["thinking"] = {"type": self.config.thinking}
        if self.config.effort is not None:
            # Opus 5.5 has no temperature and cannot switch thinking off: depth
            # is set by effort. Thinking blocks are billed as output tokens.
            kwargs["output_config"] = {"effort": self.config.effort}
        if system:
            kwargs["system"] = system
        if request.stop:
            kwargs["stop_sequences"] = list(request.stop)
        started = time.perf_counter()
        message = self._create(kwargs)
        latency = time.perf_counter() - started
        return self._parse(message, request, latency)

    def _create(self, kwargs: dict[str, Any]) -> Any:
        import anthropic

        attempt = 0
        while True:
            try:
                return self._client.messages.create(**kwargs)
            except anthropic.APIStatusError as exc:
                status = int(getattr(exc, "status_code", 0) or 0)
                if status in RETRY_STATUS and attempt < self.config.max_retries:
                    delay = min(2.0**attempt, MAX_BACKOFF_S)
                    logger.warning(
                        "%s: HTTP %s, retry %d in %.1fs", self.name, status, attempt + 1, delay
                    )
                    self._sleep(delay)
                    attempt += 1
                    continue
                message = f"{self.name}: HTTP {status}: {_message(exc)}"
                if status in RETRY_STATUS:
                    raise ProviderUnavailableError(
                        message, maybe_billed=status not in NOT_PROCESSED_STATUS
                    ) from exc
                raise ProviderResponseError(message) from exc
            except anthropic.APIConnectionError as exc:  # includes APITimeoutError
                # 5: a connection that never opened sent nothing and costs nothing;
                # a read timeout or dropped connection may have been billed.
                raise ProviderUnavailableError(
                    f"{self.name}: {type(exc).__name__}: {_message(exc)} (not retried: the "
                    "request may already have been processed)",
                    maybe_billed=not _never_sent(exc),
                ) from exc

    def _parse(self, message: Any, request: ChatRequest, latency: float) -> ChatResponse:
        try:
            blocks = list(message.content or [])
            text = "".join(
                str(getattr(b, "text", "")) for b in blocks if getattr(b, "type", None) == "text"
            )
            usage = message.usage
            prompt = int(getattr(usage, "input_tokens", 0) or 0)
            # This client sends no cache_control, so prompt caching should never
            # happen. If it does, never under-report: count a cache read as a full
            # input token (it bills at 0.1x) and a cache write at the highest
            # write rate (2x, the 1-hour cache).
            prompt += CACHE_WRITE_FACTOR * int(
                getattr(usage, "cache_creation_input_tokens", 0) or 0
            )
            prompt += int(getattr(usage, "cache_read_input_tokens", 0) or 0)
            completion = int(getattr(usage, "output_tokens", 0) or 0)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ProviderResponseError(
                f"{self.name}: malformed message: {exc}", maybe_billed=True
            ) from exc
        stop = getattr(message, "stop_reason", None)
        return ChatResponse(
            text=text,
            model=str(getattr(message, "model", None) or request.model),
            provider=self.name,
            usage=Usage(prompt, completion),
            finish_reason=stop if isinstance(stop, str) else None,
            system_fingerprint=None,
            latency_s=round(latency, 4),
        )

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()


def _never_sent(exc: BaseException) -> bool:
    """Did the SDK fail before the request left (no connection opened)?"""
    cause: BaseException | None = exc.__cause__ or exc.__context__
    seen = 0
    while cause is not None and seen < 5:
        if type(cause).__name__ in _NEVER_SENT:
            return True
        cause, seen = cause.__cause__ or cause.__context__, seen + 1
    return False


def _message(exc: Exception) -> str:
    return str(getattr(exc, "message", None) or exc)[:300]
