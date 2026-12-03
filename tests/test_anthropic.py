"""Anthropic provider, price table, spend ledger and dollar caps — all offline."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from ragrt.config import AppConfig, ProviderConfig
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.llm.errors import (
    BudgetExceededError,
    PaidProviderBlockedError,
    ProviderConfigError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from ragrt.llm.ledger import SpendLedger
from ragrt.llm.pricing import Price, PriceTable
from ragrt.llm.providers.anthropic import AnthropicProvider
from ragrt.llm.types import ChatRequest, Message, Usage

MakeConfig = Callable[..., AppConfig]
HAIKU = "claude-haiku-5-5"
PAID_JUDGE = (
    "llm.allow_paid=true",
    "llm.roles.judge.provider=anthropic",
    f"llm.roles.judge.model={HAIKU}",
)


def _cfg(**kw: Any) -> ProviderConfig:
    base: dict[str, Any] = {
        "kind": "anthropic",
        "cost_tier": "paid",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "allowed_models": [HAIKU],
    }
    base.update(kw)
    return ProviderConfig.model_validate(base)


def _message(text: str = "ok", stop: str = "end_turn", inp: int = 1000, out: int = 100) -> Any:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=inp, output_tokens=out),
        stop_reason=stop,
        model=HAIKU,
    )


class FakeClient:
    def __init__(self, *results: Any) -> None:
        self.results = list(results)
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self.results.pop(0) if self.results else _message()
        if isinstance(result, Exception):
            raise result
        return result


def _req(*messages: Message, **kw: Any) -> ChatRequest:
    params: dict[str, Any] = {
        "model": HAIKU,
        "messages": messages or (Message("system", "be brief"), Message("user", "hello")),
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 64,
        "seed": 42,
    }
    params.update(kw)
    return ChatRequest(**params)


def _status_error(cls: type[anthropic.APIStatusError], status: int) -> anthropic.APIStatusError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


@pytest.fixture
def key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")


# ----------------------------------------------------------------- provider
def test_paid_needs_allow_paid(key: None) -> None:
    with pytest.raises(PaidProviderBlockedError):
        AnthropicProvider("anthropic", _cfg(), allow_paid=False, client=FakeClient())


def test_paid_needs_key() -> None:
    with pytest.raises(ProviderConfigError, match="ANTHROPIC_API_KEY"):
        AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=FakeClient())


def test_allowlist_applies_even_with_allow_paid(key: None) -> None:
    provider = AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=FakeClient())
    with pytest.raises(PaidProviderBlockedError, match="only allows"):
        provider.complete(_req(model="claude-opus-5-5"))


def test_request_shape_has_no_sampling_params(key: None) -> None:
    fake = FakeClient(_message("hi [1]"))
    provider = AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=fake)
    response = provider.complete(_req(stop=("END",)))
    call = fake.calls[0]
    assert call["model"] == HAIKU and call["max_tokens"] == 64
    assert call["system"] == "be brief"
    assert call["messages"] == [{"role": "user", "content": "hello"}]
    assert call["thinking"] == {"type": "disabled"}
    assert call["stop_sequences"] == ["END"]
    assert not {"temperature", "top_p", "seed", "top_k"} & set(call)
    assert response.text == "hi [1]" and response.usage == Usage(1000, 100)
    assert response.finish_reason == "end_turn" and response.provider == "anthropic"


def test_refusal_passes_through(key: None) -> None:
    fake = FakeClient(_message("", stop="refusal"))
    provider = AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=fake)
    response = provider.complete(_req())
    assert response.finish_reason == "refusal" and response.text == ""


def test_prefill_is_refused(key: None) -> None:
    provider = AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=FakeClient())
    with pytest.raises(ProviderConfigError, match="last message"):
        provider.complete(_req(Message("user", "hi"), Message("assistant", "Sure")))


def test_retries_overloaded_then_succeeds(key: None) -> None:
    fake = FakeClient(_status_error(anthropic.InternalServerError, 529), _message("done"))
    slept: list[float] = []
    provider = AnthropicProvider(
        "anthropic", _cfg(), allow_paid=True, client=fake, sleep=slept.append
    )
    assert provider.complete(_req()).text == "done"
    assert len(fake.calls) == 2 and slept == [1.0]


def test_bad_request_is_not_retried(key: None) -> None:
    fake = FakeClient(_status_error(anthropic.BadRequestError, 400))
    provider = AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=fake)
    with pytest.raises(ProviderResponseError, match="HTTP 400"):
        provider.complete(_req())
    assert len(fake.calls) == 1


def test_timeouts_are_never_retried(key: None) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    fake = FakeClient(anthropic.APITimeoutError(request=request))
    provider = AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=fake)
    with pytest.raises(ProviderUnavailableError, match="not retried"):
        provider.complete(_req())
    assert len(fake.calls) == 1


def test_config_rules() -> None:
    with pytest.raises(ValueError, match="paid"):
        _cfg(cost_tier="local")
    assert _cfg().thinking == "disabled"


# ------------------------------------------------------------------ pricing
def test_price_tiers() -> None:
    price = Price(
        0.10, 0.50, long_threshold=100_000, long_input_per_mtok=0.5, long_output_per_mtok=2.5
    )
    assert price.cost(Usage(100_000, 0)) == pytest.approx(0.01)  # at the threshold: base rate
    assert price.cost(Usage(0, 1_000_000)) == pytest.approx(0.50)
    assert price.cost(Usage(200_000, 1000)) == pytest.approx(0.2 * 0.5 + 0.001 * 2.5)


def test_price_table_loads_repo_file_and_refuses_unknown_paid_models(tmp_path: Path) -> None:
    table = PriceTable.load(Path(__file__).resolve().parents[1] / "configs" / "pricing.yaml")
    assert table.prices[HAIKU].input_per_mtok == pytest.approx(0.10)
    assert table.price("anthropic", _cfg(), HAIKU) is not None
    with pytest.raises(PaidProviderBlockedError, match="no price"):
        table.price("anthropic", _cfg(), "claude-new-model")
    local = ProviderConfig(kind="mock", cost_tier="local")
    assert table.price("mock", local, "anything") is None
    bad = tmp_path / "bad.yaml"
    bad.write_text("models:\n  m: {input: x, output: 1}\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        PriceTable.load(bad)
    assert PriceTable.load(tmp_path / "missing.yaml").prices == {}


def test_ledger_persists(tmp_path: Path) -> None:
    path = tmp_path / "spend.sqlite"
    ledger = SpendLedger(path)
    ledger.record(provider="a", model="m", role="judge", usage=Usage(10, 2), usd=0.25, run_id="r")
    ledger.close()
    again = SpendLedger(path)
    again.record(provider="a", model="m", role="judge", usage=Usage(1, 1), usd=0.5, run_id="s")
    assert again.total_usd() == pytest.approx(0.75)
    assert again.by_model() == {"a/m": pytest.approx(0.75)}
    again.close()


# -------------------------------------------------------- hub integration
def _paid_hub(make_config: MakeConfig, fake: FakeClient, *extra: str) -> LLMHub:
    cfg = make_config(*PAID_JUDGE, *extra)

    def factory(name: str, c: ProviderConfig) -> Any:
        if c.kind == "anthropic":
            return AnthropicProvider(name, c, allow_paid=True, client=fake)
        from ragrt.llm.providers.mock import MockProvider

        return MockProvider(name, c)

    return LLMHub(cfg, provider_factory=factory, run_id="test-run")


def test_paid_calls_are_charged_and_cache_hits_are_free(make_config: MakeConfig, key: None) -> None:
    fake = FakeClient(_message(inp=1000, out=100))
    with _paid_hub(make_config, fake) as hub:
        judge = hub.client("judge")
        judge.complete("grade this")
        judge.complete("grade this")  # cache hit
        expected = (1000 * 0.10 + 100 * 0.50) / 1e6
        assert hub.budget.spent_usd == pytest.approx(expected)
        assert len(fake.calls) == 1
        assert hub.ledger().total_usd() == pytest.approx(expected)
        assert hub.summary()["spent_usd"] == pytest.approx(expected)


def test_max_usd_refuses_a_call_that_could_overshoot(make_config: MakeConfig, key: None) -> None:
    fake = FakeClient()
    # max_tokens 64 at $0.50/M is ~3.2e-5 per call: a 1e-5 cap refuses before sending.
    with (
        _paid_hub(make_config, fake, "llm.budget.max_usd=0.00001") as hub,
        pytest.raises(BudgetExceededError, match="max_usd"),
    ):
        hub.client("judge").complete("x", max_tokens=64)
    assert fake.calls == []


def test_lifetime_cap_uses_the_persisted_ledger(make_config: MakeConfig, key: None) -> None:
    cfg = make_config(*PAID_JUDGE)
    ledger = SpendLedger(cfg.resolve_path(cfg.llm.budget.ledger_path))
    ledger.record(
        provider="anthropic",
        model=HAIKU,
        role="judge",
        usage=Usage(0, 0),
        usd=49.99999,
        run_id="earlier",
    )
    ledger.close()
    fake = FakeClient()
    with (
        _paid_hub(make_config, fake, "llm.budget.max_usd_total=50") as hub,
        pytest.raises(BudgetExceededError, match="lifetime"),
    ):
        hub.client("judge").complete("x", max_tokens=400)
    assert fake.calls == []


def test_unpriced_paid_model_is_refused_at_client_creation(
    make_config: MakeConfig, key: None, tmp_path: Path
) -> None:
    empty = tmp_path / "pricing.yaml"
    empty.write_text("models: {}\n", encoding="utf-8")
    with (
        _paid_hub(make_config, FakeClient(), f"llm.pricing_file={empty.as_posix()}") as hub,
        pytest.raises(PaidProviderBlockedError, match="no price"),
    ):
        hub.client("judge")


def test_replay_needs_no_key_and_charges_nothing(make_config: MakeConfig, key: None) -> None:
    fake = FakeClient(_message())
    with _paid_hub(make_config, fake) as hub:
        hub.client("judge").complete("cached prompt")
    cfg = make_config(*PAID_JUDGE, "llm.cache.mode=replay")
    with LLMHub(cfg) as hub:
        assert hub.client("judge").complete("cached prompt") == "ok"
        assert hub.budget.spent_usd == 0.0


# ------------------------------------------- regressions (Grok review 611d486)
def test_a_timeout_is_charged_to_the_ledger_and_seen_by_the_next_run(
    make_config: MakeConfig, key: None
) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    fake = FakeClient(anthropic.APITimeoutError(request=request))
    with _paid_hub(make_config, fake) as hub:
        with pytest.raises(ProviderUnavailableError):
            hub.client("judge").complete("x", max_tokens=400)
        charged = hub.budget.spent_usd
        assert charged > 0 and hub.budget.pending_usd == 0
        assert hub.ledger().total_usd() == pytest.approx(charged)
    with _paid_hub(make_config, FakeClient()) as hub:
        hub.client("judge")
        assert hub.budget.ledger_base_usd == pytest.approx(charged)


def test_unbilled_errors_are_not_charged(make_config: MakeConfig, key: None) -> None:
    fake = FakeClient(_status_error(anthropic.BadRequestError, 400))
    with _paid_hub(make_config, fake) as hub:
        with pytest.raises(ProviderResponseError):
            hub.client("judge").complete("x")
        assert hub.budget.spent_usd == 0 and hub.budget.pending_usd == 0
        assert hub.ledger().total_usd() == 0


def test_long_prompts_are_estimated_at_the_long_context_rate() -> None:
    from ragrt.llm.pricing import CostMeter

    price = Price(
        0.10, 0.50, long_threshold=100_000, long_input_per_mtok=0.5, long_output_per_mtok=2.5
    )
    meter = CostMeter(price, None, provider="anthropic", run_id="r")
    est = meter.estimate(270_000, 0)
    assert est >= 100_000 * 0.5 / 1e6  # priced at the long tier, not the base rate


def test_in_flight_estimates_count_against_the_cap() -> None:
    from ragrt.llm.budget import CallBudget

    budget = CallBudget(None, max_usd=0.05)
    budget.reserve("judge", est_usd=0.04)
    with pytest.raises(BudgetExceededError):
        budget.reserve("judge", est_usd=0.04)  # the first is still in flight
    budget.settle("judge", 0.04, 0.01)
    budget.reserve("judge", est_usd=0.03)  # 0.01 spent + 0.03 fits


def test_paid_embeddings_respect_the_dollar_cap(make_config: MakeConfig) -> None:
    from ragrt.llm.budget import CallBudget
    from ragrt.llm.embeddings import EmbeddingClient
    from ragrt.llm.pricing import CostMeter
    from ragrt.llm.providers.mock import MockProvider

    provider = MockProvider("paid-emb", ProviderConfig(kind="mock", cost_tier="local"))
    meter = CostMeter(Price(1000.0, 0.0), None, provider="paid-emb", run_id="r")
    budget = CallBudget(None, max_usd=0.0001)
    client = EmbeddingClient(
        provider=provider, model="m", cache=None, cache_mode="off", budget=budget, meter=meter
    )
    with pytest.raises(BudgetExceededError):
        client.embed(["a fairly long text " * 10])
    assert provider.embed_batches == []


# ------------------------------------------- regressions (Grok review 994b133)
@pytest.mark.parametrize(
    ("status", "cls", "billed"),
    [
        (429, anthropic.RateLimitError, False),
        (409, anthropic.ConflictError, False),
        (529, anthropic.InternalServerError, True),
        (500, anthropic.InternalServerError, True),
    ],
)
def test_exhausted_retries_charge_only_what_may_have_run(
    make_config: MakeConfig,
    key: None,
    status: int,
    cls: type[anthropic.APIStatusError],
    billed: bool,
) -> None:
    fake = FakeClient(*[_status_error(cls, status) for _ in range(8)])  # > max_retries
    cfg = make_config(*PAID_JUDGE)

    def factory(name: str, c: ProviderConfig) -> Any:
        if c.kind == "anthropic":
            return AnthropicProvider(name, c, allow_paid=True, client=fake, sleep=lambda s: None)
        from ragrt.llm.providers.mock import MockProvider

        return MockProvider(name, c)

    with LLMHub(cfg, provider_factory=factory, run_id="test-run") as hub:
        with pytest.raises(ProviderUnavailableError) as info:
            hub.client("judge").complete("x", max_tokens=400)
        assert info.value.maybe_billed is billed
        assert hub.budget.pending_usd == 0
        assert (hub.budget.spent_usd > 0) is billed
        assert (hub.ledger().total_usd() > 0) is billed


# ------------------------------------------- regressions (Grok cost review)
def _hub_with(make_config: MakeConfig, fake: FakeClient) -> LLMHub:
    cfg = make_config(*PAID_JUDGE)

    def factory(name: str, c: ProviderConfig) -> Any:
        if c.kind == "anthropic":
            return AnthropicProvider(name, c, allow_paid=True, client=fake, sleep=lambda s: None)
        from ragrt.llm.providers.mock import MockProvider

        return MockProvider(name, c)

    return LLMHub(cfg, provider_factory=factory, run_id="test-run")


def _connection_error(cause: BaseException) -> anthropic.APIConnectionError:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    exc = anthropic.APIConnectionError(request=request)
    exc.__cause__ = cause
    return exc


@pytest.mark.parametrize(
    ("cause", "billed"),
    [(httpx2.ConnectError("refused"), False), (httpx2.ReadError("reset"), True)],
)
def test_connection_errors_are_charged_only_if_the_request_left(
    make_config: MakeConfig, key: None, cause: BaseException, billed: bool
) -> None:
    with _hub_with(make_config, FakeClient(_connection_error(cause))) as hub:
        with pytest.raises(ProviderUnavailableError) as info:
            hub.client("judge").complete("x", max_tokens=400)
        assert info.value.maybe_billed is billed
        assert (hub.ledger().total_usd() > 0) is billed and hub.budget.pending_usd == 0


def test_a_malformed_success_body_is_still_charged(make_config: MakeConfig, key: None) -> None:
    bad = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="ok")],
        usage=SimpleNamespace(input_tokens="lots", output_tokens=100),
        stop_reason="end_turn",
        model=HAIKU,
    )
    with _hub_with(make_config, FakeClient(bad)) as hub:
        with pytest.raises(ProviderResponseError):
            hub.client("judge").complete("x", max_tokens=400)
        assert hub.ledger().total_usd() > 0 and hub.budget.pending_usd == 0


def test_cache_writes_are_never_under_counted(key: None) -> None:
    message = _message(inp=1000, out=0)
    message.usage.cache_creation_input_tokens = 500
    message.usage.cache_read_input_tokens = 300
    provider = AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=FakeClient(message))
    assert provider.complete(_req()).usage.prompt_tokens == 1000 + 2 * 500 + 300


def test_long_prompt_tier_is_estimated_from_characters() -> None:
    price = Price(0.10, 0.50, long_threshold=100_000, long_input_per_mtok=0.50,
                  long_output_per_mtok=2.50)  # fmt: skip
    from ragrt.llm.pricing import CostMeter

    meter = CostMeter(price, None, provider="p", run_id="r")
    near = meter.estimate(199_998, 400)
    assert near == pytest.approx(price.cost(Usage(100_000, 400), long=True))
    assert near > 4 * price.cost(Usage(100_000, 400), long=False)  # the long rate
    assert meter.estimate(1_000, 400) == pytest.approx(price.cost(Usage(501, 400)))


def test_negative_usage_never_lowers_spend() -> None:
    price = Price(0.10, 0.50)
    assert price.cost(Usage(-10_000_000, -5)) == 0.0


def test_sonnet_thinking_is_switched_off_with_between_tools(key: None) -> None:
    fake = FakeClient(_message("ok"))
    provider = AnthropicProvider(
        "anthropic-sonnet",
        _cfg(allowed_models=["claude-sonnet-5-5"], thinking="between_tools"),
        allow_paid=True,
        client=fake,
    )
    provider.complete(_req(model="claude-sonnet-5-5"))
    call = fake.calls[0]
    assert call["thinking"] == {"type": "between_tools"}
    assert "temperature" not in call and "top_p" not in call


def test_opus_omits_thinking_and_sends_effort(key: None) -> None:
    # Opus 5.5 rejects thinking "disabled"; depth is set with output_config.effort.
    thinking_block = SimpleNamespace(type="thinking", thinking="hmm", signature="x")
    text_block = SimpleNamespace(type="text", text='{"same": true}')
    message = SimpleNamespace(
        content=[thinking_block, text_block],
        usage=SimpleNamespace(input_tokens=300, output_tokens=900),  # includes thinking
        stop_reason="end_turn",
        model="claude-opus-5-5",
    )
    fake = FakeClient(message)
    provider = AnthropicProvider(
        "anthropic-opus",
        _cfg(allowed_models=["claude-opus-5-5"], thinking="omit", effort="low"),
        allow_paid=True,
        client=fake,
    )
    response = provider.complete(_req(model="claude-opus-5-5"))
    call = fake.calls[0]
    assert "thinking" not in call
    assert call["output_config"] == {"effort": "low"}
    assert not {"temperature", "top_p", "seed", "top_k"} & set(call)
    assert response.text == '{"same": true}'  # the thinking block is not part of the text
    assert response.usage == Usage(300, 900)  # thinking output is billed and counted


def test_default_providers_send_no_output_config(key: None) -> None:
    fake = FakeClient(_message("ok"))
    AnthropicProvider("anthropic", _cfg(), allow_paid=True, client=fake).complete(_req())
    assert "output_config" not in fake.calls[0]


def test_opus_provider_preset_and_price() -> None:
    from ragrt.config import load_config
    from ragrt.llm.pricing import PriceTable

    cfg = load_config(["configs/ollama.yaml"])
    opus = cfg.providers["anthropic-opus"]
    assert opus.thinking == "omit" and opus.effort == "low"
    assert opus.allowed_models == ("claude-opus-5-5",)
    price = PriceTable.load(Path("configs/pricing.yaml")).prices["claude-opus-5-5"]
    assert (price.input_per_mtok, price.output_per_mtok) == (4.0, 20.0)


def test_phase6_overlays_route_every_role_to_claude() -> None:
    from ragrt.config import load_config

    cfg = load_config(["configs/ollama.yaml", "configs/claude-haiku.yaml"])
    assert all(cfg.llm.roles[r].model == "claude-haiku-5-5"
               for r in ("generator", "judge", "attacker", "defender"))  # fmt: skip
    assert cfg.rag.embedder.provider == "ollama"  # Claude has no embedding model
    sonnet = load_config(
        ["configs/ollama.yaml", "configs/claude-haiku.yaml", "configs/claude-sonnet.yaml"]
    )
    assert sonnet.llm.roles["generator"].model == "claude-sonnet-5-5"
    assert sonnet.llm.roles["judge"].model == "claude-haiku-5-5"
    assert sonnet.llm.budget.max_usd_total == 95.0
