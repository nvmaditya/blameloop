"""Provider for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

Covers llama.cpp ``llama-server`` (default), LM Studio, mlx_lm.server, Ollama,
Groq, Gemini's OpenAI-compatible endpoint, OpenRouter and OpenAI. We talk HTTP
with httpx directly instead of using the ``openai`` SDK because the SDK falls
back to api.openai.com when no base_url is set; here every request goes to the
configured URL, and only after the cost guard has approved it.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

import httpx

from ragrt import __version__
from ragrt.config import ProviderConfig
from ragrt.llm.errors import (
    ModelMismatchError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from ragrt.llm.guard import check_model, check_provider
from ragrt.llm.providers.base import Provider
from ragrt.llm.types import ChatRequest, ChatResponse, Usage

logger = logging.getLogger(__name__)

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
MAX_BACKOFF_S = 60.0


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        name: str,
        config: ProviderConfig,
        *,
        allow_paid: bool,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name, config)
        # Defence in depth: the hub already checked, but a provider built by
        # hand must not be able to skip the cost guard either.
        api_key = check_provider(name, config, allow_paid=allow_paid)
        self._allow_paid = allow_paid
        self._sleep = sleep
        self._clock = clock
        headers = {"User-Agent": f"ragrt/{__version__}"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        assert config.base_url is not None  # guaranteed by ProviderConfig validation
        self._client = httpx.Client(
            base_url=config.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=config.timeout_s,
            transport=transport,
            # Never route localhost traffic through an HTTP(S)_PROXY.
            trust_env=config.cost_tier != "local",
        )
        self._verified: set[str] = set()
        self._min_interval = 60.0 / config.rpm if config.rpm else 0.0
        self._next_slot = 0.0
        self._throttle_lock = threading.Lock()

    # ------------------------------------------------------------------ public
    def ensure_model(self, model: str) -> None:
        check_model(self.name, self.config, model, allow_paid=self._allow_paid)
        if not self.config.verify_model or model in self._verified:
            return
        try:
            resp = self._client.get("models")
        except httpx.TransportError as exc:
            raise ProviderUnavailableError(self._unreachable(exc)) from exc
        if resp.status_code >= 400:
            logger.warning(
                "%s: cannot list models (HTTP %s); skipping model check",
                self.name,
                resp.status_code,
            )
            self._verified.add(model)
            return
        served = _served_model_ids(resp)
        if model not in served:
            raise ModelMismatchError(
                f"provider {self.name!r} at {self.config.base_url} serves {sorted(served)}, "
                f"but the config expects {model!r}. Start the matching server "
                f"(uv run ragrt-serve {self.name}) or fix the role's model."
            )
        self._verified.add(model)

    def complete(self, request: ChatRequest) -> ChatResponse:
        self.ensure_model(request.model)
        body = request.payload()
        if self.config.max_tokens_field != "max_tokens":
            body[self.config.max_tokens_field] = body.pop("max_tokens")

        attempt = 0
        while True:
            self._throttle()
            started = time.perf_counter()
            try:
                resp = self._client.post("chat/completions", json=body)
            except httpx.ConnectError as exc:
                # Connection refused = server not running. Fail fast with a hint.
                if self.config.cost_tier == "local" or attempt >= self.config.max_retries:
                    raise ProviderUnavailableError(self._unreachable(exc)) from exc
                self._backoff(attempt, None, f"{type(exc).__name__}")
                attempt += 1
                continue
            except httpx.TransportError as exc:  # timeouts, resets, ...
                if attempt >= self.config.max_retries:
                    raise ProviderUnavailableError(self._unreachable(exc)) from exc
                self._backoff(attempt, None, f"{type(exc).__name__}")
                attempt += 1
                continue
            latency = time.perf_counter() - started

            if resp.status_code in RETRY_STATUS and attempt < self.config.max_retries:
                self._backoff(attempt, resp, f"HTTP {resp.status_code}")
                attempt += 1
                continue
            if resp.status_code >= 400:
                raise ProviderResponseError(
                    f"{self.name}: HTTP {resp.status_code} from chat/completions: {resp.text[:500]}"
                )
            return self._parse(resp, request, latency)

    def close(self) -> None:
        self._client.close()

    # ----------------------------------------------------------------- helpers
    def _parse(self, resp: httpx.Response, request: ChatRequest, latency: float) -> ChatResponse:
        try:
            data: dict[str, Any] = resp.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderResponseError(
                f"{self.name}: malformed response: {resp.text[:300]}"
            ) from exc
        usage = data.get("usage") or {}
        return ChatResponse(
            text=text,
            # llama-server echoes the requested name here, so this is not proof
            # of what was served — ensure_model() checks /v1/models instead.
            model=str(data.get("model") or request.model),
            provider=self.name,
            usage=Usage(
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
            ),
            finish_reason=choice.get("finish_reason"),
            system_fingerprint=data.get("system_fingerprint"),
            latency_s=round(latency, 4),
        )

    def _throttle(self) -> None:
        """Client-side rate limit (``rpm``) so free tiers do not reject us."""
        if not self._min_interval:
            return
        with self._throttle_lock:
            now = self._clock()
            wait = self._next_slot - now
            self._next_slot = max(now, self._next_slot) + self._min_interval
        if wait > 0:
            self._sleep(wait)

    def _backoff(self, attempt: int, resp: httpx.Response | None, reason: str) -> None:
        delay = min(2.0**attempt, MAX_BACKOFF_S)
        if resp is not None:
            # Retry-After may also be an HTTP date; then keep the exponential delay.
            with contextlib.suppress(ValueError):
                seconds = float(resp.headers.get("retry-after", ""))
                if math.isfinite(seconds):
                    delay = min(max(seconds, 0.0), MAX_BACKOFF_S)
        logger.warning("%s: %s, retry %d in %.1fs", self.name, reason, attempt + 1, delay)
        self._sleep(delay)

    def _unreachable(self, exc: Exception) -> str:
        hint = (
            f"Is llama-server running? Start it with: uv run ragrt-serve {self.name}"
            if self.config.serve is not None
            else "Is the server running and is base_url correct?"
        )
        return (
            f"cannot reach provider {self.name!r} at {self.config.base_url} "
            f"({type(exc).__name__}: {exc}). {hint}"
        )


def _served_model_ids(resp: httpx.Response) -> set[str]:
    """Model ids from an OpenAI-style /v1/models listing (plus llama.cpp aliases)."""
    try:
        data = resp.json()
    except ValueError:
        return set()
    ids: set[str] = set()
    for entry in data.get("data") or []:
        if isinstance(entry, dict):
            if isinstance(entry.get("id"), str):
                ids.add(entry["id"])
            aliases = entry.get("aliases")
            if isinstance(aliases, list):
                ids.update(a for a in aliases if isinstance(a, str))
    return ids
