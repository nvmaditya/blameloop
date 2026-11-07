"""The cost guard is the line between "free" and "surprise bill"; test it hard."""

from __future__ import annotations

import pytest

from ragrt.config import ProviderConfig
from ragrt.llm.client import LLMHub
from ragrt.llm.errors import PaidProviderBlockedError, ProviderConfigError
from ragrt.llm.guard import check_model, check_provider, is_known_paid_host, is_loopback
from ragrt.llm.providers import OpenAICompatProvider, build_provider


def pc(**kw: object) -> ProviderConfig:
    base: dict[str, object] = {"kind": "openai_compat", "cost_tier": "local"}
    base.update(kw)
    return ProviderConfig.model_validate(base)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.1.2.3", "::1", "foo.localhost"])
def test_loopback_hosts(host: str) -> None:
    assert is_loopback(host)


@pytest.mark.parametrize("host", ["192.168.1.2", "example.com", "api.openai.com", ""])
def test_non_loopback_hosts(host: str) -> None:
    assert not is_loopback(host)


def test_known_paid_hosts_include_subdomains() -> None:
    assert is_known_paid_host("api.openai.com")
    assert is_known_paid_host("myorg.openai.azure.com")
    assert not is_known_paid_host("notapi.openai.com.evil")  # suffix must be a label boundary
    assert not is_known_paid_host("api.groq.com")


def test_local_provider_ok_without_key() -> None:
    assert check_provider("x", pc(base_url="http://127.0.0.1:8080/v1"), allow_paid=False) is None


def test_local_provider_must_be_loopback() -> None:
    with pytest.raises(ProviderConfigError, match="localhost"):
        check_provider("x", pc(base_url="http://10.0.0.5:8080/v1"), allow_paid=False)


def test_local_provider_remote_allowed_when_explicit() -> None:
    cfg = pc(base_url="http://10.0.0.5:8080/v1", allow_remote=True)
    assert check_provider("x", cfg, allow_paid=False) is None


@pytest.mark.parametrize("tier", ["local", "free_hosted"])
def test_mislabelled_paid_host_is_blocked(tier: str) -> None:
    cfg = pc(
        base_url="https://api.openai.com/v1",
        cost_tier=tier,
        allow_remote=True,
        api_key_env="OPENAI_API_KEY",
    )
    with pytest.raises(PaidProviderBlockedError, match="label it 'paid'"):
        check_provider("sneaky", cfg, allow_paid=True, environ={"OPENAI_API_KEY": "sk-x"})


def test_paid_blocked_without_allow_paid_even_with_key() -> None:
    cfg = pc(base_url="https://api.openai.com/v1", cost_tier="paid", api_key_env="OPENAI_API_KEY")
    with pytest.raises(PaidProviderBlockedError, match="allow_paid"):
        check_provider("openai", cfg, allow_paid=False, environ={"OPENAI_API_KEY": "sk-x"})


def test_paid_blocked_with_allow_paid_but_no_key() -> None:
    cfg = pc(base_url="https://api.openai.com/v1", cost_tier="paid", api_key_env="OPENAI_API_KEY")
    with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
        check_provider("openai", cfg, allow_paid=True, environ={"OPENAI_API_KEY": "  "})


def test_paid_allowed_with_both() -> None:
    cfg = pc(base_url="https://api.openai.com/v1", cost_tier="paid", api_key_env="OPENAI_API_KEY")
    key = check_provider("openai", cfg, allow_paid=True, environ={"OPENAI_API_KEY": "sk-x"})
    assert key == "sk-x"


def test_free_hosted_needs_key() -> None:
    cfg = pc(
        base_url="https://api.groq.com/openai/v1",
        cost_tier="free_hosted",
        api_key_env="GROQ_API_KEY",
    )
    with pytest.raises(ProviderConfigError, match="GROQ_API_KEY"):
        check_provider("groq", cfg, allow_paid=False, environ={})
    assert check_provider("groq", cfg, allow_paid=False, environ={"GROQ_API_KEY": "k"}) == "k"


def test_hosted_without_api_key_env_is_rejected() -> None:
    cfg = pc(base_url="https://api.groq.com/openai/v1", cost_tier="free_hosted")
    with pytest.raises(ProviderConfigError, match="api_key_env"):
        check_provider("groq", cfg, allow_paid=False, environ={})


def test_openrouter_free_suffix_rule() -> None:
    cfg = pc(
        base_url="https://openrouter.ai/api/v1",
        cost_tier="free_hosted",
        api_key_env="OPENROUTER_API_KEY",
        required_model_suffix=":free",
    )
    check_model("openrouter", cfg, "meta-llama/llama-3.3-70b-instruct:free", allow_paid=False)
    with pytest.raises(PaidProviderBlockedError):
        check_model("openrouter", cfg, "openai/gpt-4o", allow_paid=False)
    check_model("openrouter", cfg, "openai/gpt-4o", allow_paid=True)


def test_mock_needs_nothing() -> None:
    assert (
        check_provider("mock", ProviderConfig(kind="mock", cost_tier="local"), allow_paid=False)
        is None
    )


def test_provider_constructor_enforces_guard_too() -> None:
    """Building OpenAICompatProvider directly must not bypass the guard."""
    cfg = pc(base_url="https://api.openai.com/v1", cost_tier="paid", api_key_env="OPENAI_API_KEY")
    with pytest.raises(PaidProviderBlockedError):
        OpenAICompatProvider("openai", cfg, allow_paid=False)
    with pytest.raises(PaidProviderBlockedError):
        build_provider("openai", cfg, allow_paid=False)


def test_shipped_openai_preset_is_blocked_by_default(make_config) -> None:
    cfg = make_config("llm.roles.judge.provider=openai", "llm.roles.judge.model=gpt-x")
    with LLMHub(cfg) as hub, pytest.raises(PaidProviderBlockedError):
        hub.client("judge")


def test_shipped_openrouter_paid_model_blocked_before_any_traffic(
    make_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    cfg = make_config("llm.roles.judge.provider=openrouter", "llm.roles.judge.model=openai/gpt-4o")
    with LLMHub(cfg) as hub, pytest.raises(PaidProviderBlockedError):
        hub.client("judge")
