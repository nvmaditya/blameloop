"""LLMClient / LLMHub: cache modes, budget interplay, role wiring."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from ragrt.config import AppConfig, ProviderConfig
from ragrt.errors import ConfigError
from ragrt.llm.client import MOCK_DEFAULT_MODEL, LLMHub
from ragrt.llm.errors import BudgetExceededError, CacheMissError, LLMError
from ragrt.llm.providers import MockProvider, Provider
from ragrt.llm.types import Message

MakeConfig = Callable[..., AppConfig]


def hub_with_mock(cfg: AppConfig) -> tuple[LLMHub, MockProvider]:
    mock = MockProvider()

    def factory(name: str, pcfg: ProviderConfig) -> Provider:
        return mock

    return LLMHub(cfg, provider_factory=factory), mock


def test_second_identical_call_is_free(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config())
    with hub:
        judge = hub.client("judge")
        first = judge.chat("Is the sky blue?")
        second = judge.chat("Is the sky blue?")
    assert not first.cached and second.cached
    assert first.text == second.text
    assert mock.call_count == 1
    s = hub.summary()
    assert s["calls"] == 1 and s["cache_hits"] == 1
    assert s["cache"] == {"hits": 1, "misses": 1, "writes": 1}


def test_cache_persists_across_hubs(make_config: MakeConfig) -> None:
    cfg = make_config()
    hub1, _ = hub_with_mock(cfg)
    with hub1:
        hub1.client("judge").chat("q")
    hub2, mock2 = hub_with_mock(cfg)
    with hub2:
        out = hub2.client("judge").chat("q")
    assert out.cached and mock2.call_count == 0


def test_cache_salt_gives_distinct_cached_samples(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config())
    with hub:
        attacker = hub.client("attacker")
        a = attacker.chat("rewrite", cache_salt="0").text
        b = attacker.chat("rewrite", cache_salt="1").text
        a_again = attacker.chat("rewrite", cache_salt="0")
    assert a != b
    assert a_again.cached and a_again.text == a
    assert mock.call_count == 2


def test_replay_mode_never_calls_provider(make_config: MakeConfig) -> None:
    cfg = make_config()
    hub, _ = hub_with_mock(cfg)
    with hub:
        hub.client("judge").chat("seen")
    replay_hub, mock = hub_with_mock(make_config("llm.cache.mode=replay"))
    with replay_hub:
        judge = replay_hub.client("judge")
        assert judge.chat("seen").cached
        with pytest.raises(CacheMissError, match="replay"):
            judge.chat("never seen")
        with pytest.raises(LLMError, match="replay"):
            judge.chat("seen", refresh_cache=True)
    assert mock.call_count == 0


def test_refresh_mode_always_calls_and_overwrites(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config("llm.cache.mode=refresh"))
    with hub:
        j = hub.client("judge")
        j.chat("q")
        j.chat("q")
        assert hub.cache is not None and len(hub.cache) == 1
    assert mock.call_count == 2


def test_off_mode_has_no_cache(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config("llm.cache.mode=off"))
    with hub:
        j = hub.client("judge")
        j.chat("q")
        j.chat("q")
    assert hub.cache is None and mock.call_count == 2


def test_refresh_cache_flag_forces_call(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config())
    with hub:
        j = hub.client("judge")
        j.chat("q")
        forced = j.chat("q", refresh_cache=True)
        after = j.chat("q")
    assert not forced.cached and after.cached
    assert mock.call_count == 2


def test_budget_cap_blocks_before_provider(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config("llm.budget.max_calls=2"))
    with hub:
        j = hub.client("judge")
        j.chat("1")
        j.chat("2")
        j.chat("1")  # cache hit: free, allowed even though budget is spent
        with pytest.raises(BudgetExceededError):
            j.chat("3")
    assert mock.call_count == 2


def test_budget_is_shared_across_roles(make_config: MakeConfig) -> None:
    hub, _ = hub_with_mock(make_config("llm.budget.max_calls=1"))
    with hub:
        hub.client("judge").chat("a")
        with pytest.raises(BudgetExceededError):
            hub.client("generator").chat("b")


def test_role_cap(make_config: MakeConfig) -> None:
    hub, _ = hub_with_mock(make_config("llm.roles.attacker.max_calls=1"))
    with hub:
        hub.client("attacker").chat("a")
        with pytest.raises(BudgetExceededError, match="attacker"):
            hub.client("attacker").chat("b")
        hub.client("judge").chat("c")


def test_role_params_flow_into_request(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config())
    with hub:
        hub.client("attacker").chat("x")  # attacker has temperature 0.9 in default.yaml
        hub.client("judge").chat("y", max_tokens=7, seed=3, stop=["END"])
    attacker_req, judge_req = mock.requests
    assert attacker_req.temperature == 0.9
    assert judge_req.temperature == 0.0
    assert judge_req.max_tokens == 7 and judge_req.seed == 3 and judge_req.stop == ("END",)


def test_int_and_float_temperature_share_cache_entry(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config())
    with hub:
        j = hub.client("judge")
        j.chat("q", temperature=0)
        assert j.chat("q", temperature=0.0).cached
    assert mock.call_count == 1


def test_complete_with_system_prompt(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config())
    with hub:
        text = hub.client("judge").complete("question", system="be terse")
    assert text.startswith("MOCK-REPLY")
    assert mock.requests[0].messages == (Message("system", "be terse"), Message("user", "question"))


def test_message_formats_accepted(make_config: MakeConfig) -> None:
    hub, mock = hub_with_mock(make_config())
    with hub:
        j = hub.client("judge")
        j.chat([("system", "s"), {"role": "user", "content": "u"}, Message("assistant", "a")])
        with pytest.raises(ValueError):
            j.chat([("robot", "x")])
        with pytest.raises(ValueError):
            j.chat([])
    assert [m.role for m in mock.requests[0].messages] == ["system", "user", "assistant"]


def test_unknown_role(mock_hub: LLMHub) -> None:
    with pytest.raises(ConfigError, match="unknown LLM role"):
        mock_hub.client("nobody")


def test_mock_role_without_model_gets_default(make_config: MakeConfig) -> None:
    cfg = make_config("llm.roles.judge.model=null")
    with LLMHub(cfg) as hub:
        assert hub.client("judge").model == MOCK_DEFAULT_MODEL


def test_local_role_without_model_uses_serve_alias(make_config: MakeConfig) -> None:
    cfg = make_config(
        "llm.roles.generator.provider=llamacpp_generator", "llm.roles.generator.model=null"
    )
    with LLMHub(cfg) as hub:
        client = hub.client("generator")  # building a client makes no network call
        assert client.model == cfg.providers["llamacpp_generator"].serve.alias  # type: ignore[union-attr]


def test_clients_and_providers_are_reused(mock_hub: LLMHub) -> None:
    assert mock_hub.client("judge") is mock_hub.client("judge")
    assert mock_hub.client("judge").provider is mock_hub.client("generator").provider


def test_real_mock_provider_via_default_factory(mock_hub: LLMHub) -> None:
    out = mock_hub.client("smoke").chat("ping")
    assert out.text.startswith("MOCK-REPLY") and out.provider == "mock"
