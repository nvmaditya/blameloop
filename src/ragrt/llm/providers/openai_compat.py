"""Provider for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

Covers llama.cpp ``llama-server`` (default), LM Studio, mlx_lm.server, Ollama,
Groq, Gemini's OpenAI-compatible endpoint, OpenRouter and OpenAI. We talk HTTP
with httpx directly instead of using the ``openai`` SDK because the SDK falls
back to api.openai.com when no base_url is set; here every request goes to the
configured URL, and only after the cost guard has approved it.

Retry policy: only failures where the server cannot have processed (and billed)
the request are retried — connection setup failures (hosted only; a local
server that refuses connections is simply not running) and the transient
statuses in RETRY_STATUS. Read/write timeouts are never retried: the request may
already have been processed, and a deterministic request that timed out once
will most likely time out again.
"""

from __future__ import annotations

import contextlib
import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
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
from ragrt.llm.types import ChatRequest, ChatResponse, EmbeddingResult, Usage

logger = logging.getLogger(__name__)

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
# Refused before any generation ran: never billed, even once retries run out.
NOT_PROCESSED_STATUS = frozenset({408, 409, 425, 429})
LISTING_UNSUPPORTED = frozenset({404, 405, 501})
MAX_BACKOFF_S = 60.0
# The request was never sent: no connection could be opened or borrowed.
_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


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
        if config.cost_tier == "free_hosted":
            logger.warning(
                "%s: hosted free tier — calls are free only if this account has NO billing "
                "enabled; check the provider's current free limits",
                name,
            )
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
            timeout=httpx.Timeout(
                config.timeout_s, connect=min(config.connect_timeout_s, config.timeout_s)
            ),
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
        """Check the server lists ``model`` before the first call.

        llama-server ignores the request's model name and echoes it back, so the
        response cannot prove which model answered; /v1/models can. Fails closed:
        only servers that do not implement the listing (404/405/501) are skipped.
        """
        check_model(self.name, self.config, model, allow_paid=self._allow_paid)
        if not self.config.verify_model or model in self._verified:
            return
        resp = self._send("GET", "models")
        if resp.status_code in LISTING_UNSUPPORTED:
            logger.warning(
                "%s: server does not list models (HTTP %s); skipping model check",
                self.name,
                resp.status_code,
            )
            self._verified.add(model)
            return
        self._raise_for_status(resp, "models")
        served = _served_model_ids(resp)
        if not _model_served(model, served):
            hint = (
                f"Start the matching server (uv run ragrt-serve {self.name}) "
                "or fix the role's model."
                if self.config.serve is not None
                else "Load that model in the server or fix the role's model id."
            )
            raise ModelMismatchError(
                f"provider {self.name!r} at {self.config.base_url} serves {sorted(served)}, "
                f"but the config expects {model!r}. {hint}"
            )
        self._verified.add(model)

    def complete(self, request: ChatRequest) -> ChatResponse:
        self.ensure_model(request.model)
        body = request.payload()
        if self.config.max_tokens_field != "max_tokens":
            body[self.config.max_tokens_field] = body.pop("max_tokens")
        for param in self.config.omit_params:
            body.pop(param, None)
        started = time.perf_counter()
        resp = self._send("POST", "chat/completions", json=body)
        latency = time.perf_counter() - started
        self._raise_for_status(resp, "chat/completions")
        return self._parse(resp, request, latency)

    def embed(self, model: str, inputs: Sequence[str]) -> EmbeddingResult:
        """POST /v1/embeddings (llama-server --embedding, Ollama, LM Studio, OpenAI)."""
        if isinstance(inputs, str):
            raise TypeError("embed() takes a sequence of texts, not one string")
        self.ensure_model(model)
        resp = self._send("POST", "embeddings", json={"model": model, "input": list(inputs)})
        self._raise_for_status(resp, "embeddings")
        return _parse_embeddings(self.name, model, resp, len(inputs))

    def close(self) -> None:
        self._client.close()

    # ----------------------------------------------------------------- helpers
    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """One logical request with the retry policy from the module docstring."""
        attempt = 0
        while True:
            self._throttle()
            try:
                resp = self._client.request(method, path, **kwargs)
            except _CONNECT_ERRORS as exc:
                # Local + refused/timed-out connect = server not running: fail fast.
                if self.config.cost_tier == "local" or attempt >= self.config.max_retries:
                    # The connection never opened: nothing was sent, nothing billed.
                    raise ProviderUnavailableError(
                        self._unreachable(exc), maybe_billed=False
                    ) from exc
                self._backoff(attempt, None, type(exc).__name__)
                attempt += 1
                continue
            except httpx.TransportError as exc:  # read/write timeout, reset, protocol error
                raise ProviderUnavailableError(self._unreachable(exc)) from exc
            if resp.status_code in RETRY_STATUS and attempt < self.config.max_retries:
                self._backoff(attempt, resp, f"HTTP {resp.status_code} on {path}")
                attempt += 1
                continue
            return resp

    def _raise_for_status(self, resp: httpx.Response, path: str) -> None:
        if 200 <= resp.status_code < 300:
            return
        detail = resp.text[:500]
        if 300 <= resp.status_code < 400:
            detail = f"redirect to {resp.headers.get('location', '?')} (not followed; fix base_url)"
        message = f"{self.name}: HTTP {resp.status_code} from {path}: {detail}"
        if resp.status_code in RETRY_STATUS:
            raise ProviderUnavailableError(
                message, maybe_billed=resp.status_code not in NOT_PROCESSED_STATUS
            )
        raise ProviderResponseError(message)

    def _parse(self, resp: httpx.Response, request: ChatRequest, latency: float) -> ChatResponse:
        def bad(reason: str) -> ProviderResponseError:
            return ProviderResponseError(
                f"{self.name}: malformed response (HTTP {resp.status_code}, {reason}): "
                f"{resp.text[:300]}",
                maybe_billed=200 <= resp.status_code < 300,
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise bad("not JSON") from exc
        if not isinstance(data, dict):
            raise bad("body is not an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise bad("no choices")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise bad("no message")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise bad("content is not a string")
        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        finish = choice.get("finish_reason")
        fingerprint = data.get("system_fingerprint")
        return ChatResponse(
            text=content or "",
            # llama-server echoes the requested name here, so this is not proof
            # of what was served — ensure_model() checks /v1/models instead.
            model=str(data.get("model") or request.model),
            provider=self.name,
            usage=Usage(
                prompt_tokens=_as_int(usage.get("prompt_tokens")),
                completion_tokens=_as_int(usage.get("completion_tokens")),
            ),
            finish_reason=finish if isinstance(finish, str) else None,
            system_fingerprint=fingerprint if isinstance(fingerprint, str) else None,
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


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return 0


def _model_served(model: str, served: set[str]) -> bool:
    # Ollama lists "name:latest" but accepts plain "name".
    return model in served or (":" not in model and f"{model}:latest" in served)


def _served_model_ids(resp: httpx.Response) -> set[str]:
    """Model ids from an OpenAI-style /v1/models listing (plus llama.cpp aliases)."""
    try:
        data = resp.json()
    except ValueError:
        return set()
    if not isinstance(data, dict) or not isinstance(data.get("data"), list):
        return set()
    ids: set[str] = set()
    for entry in data["data"]:
        if isinstance(entry, dict):
            if isinstance(entry.get("id"), str):
                ids.add(entry["id"])
            aliases = entry.get("aliases")
            if isinstance(aliases, list):
                ids.update(a for a in aliases if isinstance(a, str))
    return ids


def _parse_embeddings(name: str, model: str, resp: httpx.Response, n: int) -> EmbeddingResult:
    """Vectors from an OpenAI-style embeddings body, in input order, all one length."""

    def bad(reason: str) -> ProviderResponseError:
        return ProviderResponseError(
            f"{name}: malformed embeddings response ({reason}): {resp.text[:300]}",
            maybe_billed=200 <= resp.status_code < 300,
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise bad("not JSON") from exc
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != n:
        raise bad(f"expected {n} vectors")
    ordered: list[tuple[float, ...] | None] = [None] * n
    for pos, item in enumerate(items):
        if not isinstance(item, dict):
            raise bad("item is not an object")
        index = item.get("index", pos)
        vector = item.get("embedding")
        if not isinstance(index, int) or not 0 <= index < n or ordered[index] is not None:
            raise bad("bad or duplicate index")
        if not isinstance(vector, list) or not vector:
            raise bad("embedding is not a list")
        if not all(isinstance(x, int | float) and not isinstance(x, bool) for x in vector):
            raise bad("embedding has non-numeric values")
        try:
            values = tuple(float(x) for x in vector)
        except OverflowError as exc:
            raise bad("embedding has a value too large for a float") from exc
        if not all(math.isfinite(x) for x in values):
            raise bad("embedding has non-finite values")
        ordered[index] = values
    vectors = tuple(v for v in ordered if v is not None)
    if len({len(v) for v in vectors}) != 1:
        raise bad("vectors have different lengths")
    usage = data.get("usage") if isinstance(data, dict) else None
    tokens = _as_int(usage.get("prompt_tokens")) if isinstance(usage, dict) else 0
    return EmbeddingResult(vectors, model, name, prompt_tokens=tokens)
