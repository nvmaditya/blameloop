"""The single entry point for every LLM call in the project.

    with LLMHub(load_config()) as hub:
        judge = hub.client("judge")
        verdict = judge.complete("Is this answer grounded? ...")

Each call goes: build request -> cache lookup -> budget reserve -> provider
-> record usage -> cache write. Roles share one cache and one budget per hub.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from types import TracebackType
from typing import Any

from ragrt.config import AppConfig, CacheMode, GenerationParams, ProviderConfig
from ragrt.errors import ConfigError
from ragrt.llm.budget import CallBudget
from ragrt.llm.cache import ResponseCache, cache_key
from ragrt.llm.embeddings import EmbeddingCache, EmbeddingClient
from ragrt.llm.errors import (
    CacheError,
    CacheMissError,
    LLMError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from ragrt.llm.guard import check_model
from ragrt.llm.ledger import SpendLedger
from ragrt.llm.pricing import CostMeter, PriceTable
from ragrt.llm.providers import Provider, build_provider
from ragrt.llm.providers.replay import ReplayOnlyProvider
from ragrt.llm.types import (
    ChatRequest,
    ChatResponse,
    Message,
    MessageLike,
    derive_seed,
    to_messages,
)

logger = logging.getLogger(__name__)

ProviderFactory = Callable[[str, ProviderConfig], Provider]
MOCK_DEFAULT_MODEL = "mock-model"


class _Unset:
    """Marker for "argument not given" where None is a meaningful value."""

    def __repr__(self) -> str:
        return "UNSET"


UNSET = _Unset()


class LLMClient:
    """One role's handle on the LLM layer (e.g. the 'judge')."""

    def __init__(
        self,
        *,
        role: str,
        provider: Provider,
        model: str,
        params: GenerationParams,
        cache: ResponseCache | None,
        cache_mode: CacheMode,
        budget: CallBudget,
        meter: CostMeter | None = None,
        resample: str | None = None,
    ) -> None:
        self.role = role
        self.provider = provider
        self.model = model
        self.params = params
        self.cache = cache
        self.cache_mode = cache_mode
        self.budget = budget
        self.meter = meter
        self.resample = resample

    def resampled(self, salt: str) -> LLMClient:
        """This role with every cache key salted: a cache miss for each request it
        has not made under ``salt``, so the provider is asked again, with exactly
        the same request. Other roles (and this client) keep their keys."""
        if not salt:
            raise ValueError("a resample salt must be a non-empty string")
        return LLMClient(
            role=self.role,
            provider=self.provider,
            model=self.model,
            params=self.params,
            cache=self.cache,
            cache_mode=self.cache_mode,
            budget=self.budget,
            meter=self.meter,
            resample=salt,
        )

    def build_request(
        self,
        messages: str | Sequence[MessageLike],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | _Unset | None = UNSET,
        stop: str | Sequence[str] = (),
        response_format: Mapping[str, Any] | None = None,
        cache_salt: str | None = None,
    ) -> ChatRequest:
        """Apply role defaults. ``seed=None`` disables seeding for this call;
        leaving it out uses the role's seed, and with ``cache_salt`` a distinct
        seed is derived per salt so repeated samples really differ."""
        p = self.params
        if isinstance(seed, _Unset):
            seed = p.seed
            if cache_salt is not None and seed is not None:
                seed = derive_seed(seed, cache_salt)
        return ChatRequest(
            model=self.model,
            messages=to_messages(messages),
            # float() so 0 and 0.0 produce the same cache key.
            temperature=float(p.temperature if temperature is None else temperature),
            top_p=float(p.top_p if top_p is None else top_p),
            max_tokens=int(p.max_tokens if max_tokens is None else max_tokens),
            seed=seed,
            # A bare string is ONE stop sequence (tuple("END") would be E, N, D).
            stop=(stop,) if isinstance(stop, str) else tuple(stop),
            response_format=response_format,
            cache_salt=cache_salt,
            resample=self.resample,
        )

    def chat(
        self,
        messages: str | Sequence[MessageLike],
        *,
        refresh_cache: bool = False,
        **params: Any,
    ) -> ChatResponse:
        """Send a chat request. ``params`` are the keyword args of build_request.

        ``refresh_cache=True`` skips the cache lookup (forces a real call) but
        still stores the new response.
        """
        request = self.build_request(messages, **params)
        key = cache_key(self.provider.name, request)
        mode = self.cache_mode
        if refresh_cache and mode == "replay":
            raise LLMError("refresh_cache=True is not allowed in replay mode (no network)")

        owner = False
        if self.cache is not None and mode in ("readwrite", "replay") and not refresh_cache:
            hit = self.cache.get(key)
            if hit is None and mode == "readwrite":
                waiting = self.cache.claim(key)
                if waiting is None:
                    owner = True
                else:
                    waiting.wait()  # an identical request is in flight: use its answer
                    hit = self.cache.get(key)
            if hit is not None:
                self.budget.record_cache_hit(self.role)
                logger.debug("%s: cache hit %s", self.role, key[:12])
                return hit
        try:
            return self._call(request, key, mode)
        finally:
            if owner and self.cache is not None:
                self.cache.release(key)

    def _call(self, request: ChatRequest, key: str, mode: str) -> ChatResponse:
        if mode == "replay":
            raise CacheMissError(
                f"replay mode: no cached response for role {self.role!r} "
                f"(provider {self.provider.name!r}, model {self.model!r}, key {key[:12]}); "
                "run once with llm.cache.mode=readwrite to populate the cache"
            )

        est = 0.0
        if self.meter is not None:
            chars = sum(len(m.content) for m in request.messages)
            est = self.meter.estimate(chars, request.max_tokens)
        self.budget.reserve(self.role, est_usd=est)
        try:
            response = self.provider.complete(request)
        except (ProviderUnavailableError, ProviderResponseError) as exc:
            charged = 0.0
            if self.meter is not None and est and exc.maybe_billed:
                # Possibly processed and billed (timeout, dropped connection, or a
                # 5xx after the server started): charge the estimate, to the
                # persistent ledger too, so later runs' lifetime cap sees it.
                charged = self.meter.charge_unknown(self.role, self.model, est)
            self.budget.settle(self.role, est, charged)
            raise
        except Exception:
            # Refused before or without generation (bad request, config): not billed.
            self.budget.settle(self.role, est, 0.0)
            raise
        self.budget.record_usage(self.role, response.usage)
        meter = self.meter
        # 4: the ledger write and the release of the estimate happen together,
        # so a concurrent reserve never counts this call twice.
        self.budget.commit(
            self.role,
            est,
            (lambda: meter.charge(self.role, self.model, response.usage))
            if meter is not None
            else None,
        )
        logger.debug(
            "%s: %s/%s %.2fs tokens=%d+%d",
            self.role,
            self.provider.name,
            self.model,
            response.latency_s,
            response.usage.prompt_tokens,
            response.usage.completion_tokens,
        )
        if self.cache is not None and mode in ("readwrite", "refresh"):
            try:
                self.cache.put(key, request, response)
            except CacheError:
                # The call already happened (and may have cost something): never
                # throw the answer away just because it could not be stored.
                logger.exception("%s: could not write response to cache", self.role)
        return response

    def complete(self, prompt: str, *, system: str | None = None, **params: Any) -> str:
        """Convenience wrapper: one user prompt (+ optional system) -> reply text."""
        messages: list[MessageLike] = []
        if system is not None:
            messages.append(Message("system", system))
        messages.append(Message("user", prompt))
        return self.chat(messages, **params).text


class LLMHub:
    """Builds per-role clients that share one cache, one budget and one
    provider instance per endpoint."""

    def __init__(
        self,
        config: AppConfig,
        *,
        provider_factory: ProviderFactory | None = None,
        run_id: str | None = None,
    ) -> None:
        self.config = config
        self.run_id = run_id or (
            f"adhoc-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
        )
        llm = config.llm
        self.cache: ResponseCache | None = (
            None if llm.cache.mode == "off" else ResponseCache(config.resolve_path(llm.cache.path))
        )
        self.budget = CallBudget(
            max_calls=llm.budget.max_calls,
            max_total_tokens=llm.budget.max_total_tokens,
            role_caps={r: c.max_calls for r, c in llm.roles.items() if c.max_calls is not None},
            max_usd=llm.budget.max_usd,
            max_usd_total=llm.budget.max_usd_total,
        )
        self._pricing: PriceTable | None = None
        self._ledger: SpendLedger | None = None
        self._replay = llm.cache.mode == "replay"
        if self._replay:
            # Replay never makes a call, so it needs no keys, no allow_paid and
            # no running server: every provider is a stub that refuses to run.
            self._factory: ProviderFactory = ReplayOnlyProvider
        else:
            self._factory = provider_factory or (
                lambda name, cfg: build_provider(name, cfg, allow_paid=llm.allow_paid)
            )
        self._providers: dict[str, Provider] = {}
        self._clients: dict[str, LLMClient] = {}
        self._embed_cache: EmbeddingCache | None = None
        self._embedders: dict[tuple[str, str, int], EmbeddingClient] = {}

    def provider(self, name: str) -> Provider:
        if name not in self._providers:
            if name not in self.config.providers:
                raise ConfigError(f"unknown provider {name!r}")
            self._providers[name] = self._factory(name, self.config.providers[name])
        return self._providers[name]

    def client(self, role: str) -> LLMClient:
        if role in self._clients:
            return self._clients[role]
        roles = self.config.llm.roles
        if role not in roles:
            raise ConfigError(f"unknown LLM role {role!r}; configured roles: {sorted(roles)}")
        role_cfg = roles[role]
        provider_cfg = self.config.providers[role_cfg.provider]
        model = role_cfg.model or (provider_cfg.serve.alias if provider_cfg.serve else None)
        if model is None and provider_cfg.kind == "mock":
            model = MOCK_DEFAULT_MODEL
        if model is None:
            raise ConfigError(f"role {role!r} needs a model (llm.roles.{role}.model)")
        if not self._replay:
            # Fail before any traffic if the model itself is not allowed.
            check_model(
                role_cfg.provider, provider_cfg, model, allow_paid=self.config.llm.allow_paid
            )
        client = LLMClient(
            role=role,
            provider=self.provider(role_cfg.provider),
            model=model,
            params=role_cfg.generation_params(self.config.llm.defaults),
            cache=self.cache,
            cache_mode=self.config.llm.cache.mode,
            budget=self.budget,
            meter=self._meter(role_cfg.provider, provider_cfg, model),
        )
        self._clients[role] = client
        return client

    @property
    def pricing(self) -> PriceTable:
        if self._pricing is None:
            self._pricing = PriceTable.load(self.config.resolve_path(self.config.llm.pricing_file))
        return self._pricing

    def ledger(self) -> SpendLedger:
        """The persistent spend ledger (opened on first paid use)."""
        if self._ledger is None:
            self._ledger = SpendLedger(self.config.resolve_path(self.config.llm.budget.ledger_path))
            self.budget.ledger_base_usd = self._ledger.total_usd()
            self.budget.ledger_total = self._ledger.total_usd
        return self._ledger

    def _meter(self, name: str, provider_cfg: ProviderConfig, model: str) -> CostMeter | None:
        """A dollar meter for paid providers (never in replay: no calls happen)."""
        if self._replay or provider_cfg.cost_tier != "paid":
            return None
        price = self.pricing.price(name, provider_cfg, model)
        if price is None:  # pragma: no cover - paid always has a price or raises
            return None
        return CostMeter(price, self.ledger(), provider=name, run_id=self.run_id)

    def embedding_client(
        self, provider: str, model: str, *, batch_size: int = 32
    ) -> EmbeddingClient:
        """An embedder for ``provider``/``model`` sharing this hub's budget and guard."""
        key = (provider, model, batch_size)
        if key in self._embedders:
            return self._embedders[key]
        if provider not in self.config.providers:
            raise ConfigError(f"unknown provider {provider!r}")
        provider_cfg = self.config.providers[provider]
        if not self._replay:
            check_model(provider, provider_cfg, model, allow_paid=self.config.llm.allow_paid)
        cache_cfg = self.config.llm.cache
        if cache_cfg.mode != "off" and self._embed_cache is None:
            self._embed_cache = EmbeddingCache(self.config.resolve_path(cache_cfg.embeddings_path))
        meter = self._meter(provider, provider_cfg, model)
        client = EmbeddingClient(
            provider=self.provider(provider),
            model=model,
            cache=self._embed_cache,
            cache_mode=cache_cfg.mode,
            budget=self.budget,
            batch_size=batch_size,
            meter=meter,
        )
        self._embedders[key] = client
        return client

    def summary(self) -> dict[str, Any]:
        out = self.budget.summary()
        out["cache"] = None if self.cache is None else self.cache.stats()
        return out

    def close(self) -> None:
        for provider in self._providers.values():
            provider.close()
        if self.cache is not None:
            self.cache.close()
        if self._embed_cache is not None:
            self._embed_cache.close()
        if self._ledger is not None:
            self._ledger.close()

    def __enter__(self) -> LLMHub:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
