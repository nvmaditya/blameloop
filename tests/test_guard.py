"""The cost guard is the line between "free" and "surprise bill"; test it hard.

Invariant under test: any host that is not loopback, LAN, or a known free tier
is treated as paid, however the preset is labelled.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from ragrt.config import ProviderConfig
from ragrt.llm.client import LLMHub
from ragrt.llm.errors import PaidProviderBlockedError, ProviderConfigError
from ragrt.llm.guard import check_model, check_provider, host_of, is_lan, is_loopback
from ragrt.llm.providers import OpenAICompatProvider, build_provider


def pc(**kw: object) -> ProviderConfig:
    base: dict[str, object] = {"kind": "openai_compat", "cost_tier": "local"}
    base.update(kw)
    return ProviderConfig.model_validate(base)


KEYS = {"OPENAI_API_KEY": "sk-x", "OPENROUTER_API_KEY": "or-x", "GROQ_API_KEY": "gsk-x"}


# --------------------------------------------------------------- host parsing
@pytest.mark.parametrize(
    ("url", "host"),
    [
        ("https://api．openai．com/v1", "api.openai.com"),  # fullwidth full stops
        ("https://api。openai。com/v1", "api.openai.com"),  # ideographic full stops
        ("https://api｡openai｡com/v1", "api.openai.com"),  # halfwidth ideographic
        ("HTTPS://API.OpenAI.COM/v1", "api.openai.com"),  # case
        ("https://api.openai.com./v1", "api.openai.com."),  # trailing dot kept: a DNS name
        ("http://127.0.0.1@api.openai.com/v1", "api.openai.com"),  # userinfo trick
        ("http://[::1]:8080/v1", "::1"),
        ("http://bücher.de/v1", "xn--bcher-kva.de"),  # IDN -> punycode, as sent
        ("not a url", ""),
    ],
)
def test_host_of_matches_what_httpx_sends(url: str, host: str) -> None:
    assert host_of(url) == host


@pytest.mark.parametrize(
    "host",
    ["localhost", "127.0.0.1", "127.1.2.3", "::1", "2130706433", "0x7f.1", "::ffff:127.0.0.1"],
)
def test_loopback_hosts(host: str) -> None:
    assert is_loopback(host)


@pytest.mark.parametrize("host", ["foo.localhost", "127.0.0.1.", "localhost.", "8.8.8.8"])
def test_names_that_only_look_like_loopback(host: str) -> None:
    """These go through DNS, so they are not trusted as loopback."""
    assert not is_loopback(host)


@pytest.mark.parametrize(
    "host",
    ["192.168.1.20", "10.0.0.5", "172.16.3.4", "100.101.1.2", "fe80::1", "my-desktop",
     "macbook.local", "box.lan", "nas.home.arpa", "gpu.internal"],
)  # fmt: skip
def test_lan_hosts(host: str) -> None:
    assert is_lan(host)


@pytest.mark.parametrize(
    "host",
    ["api.openai.com", "openrouter.ai", "8.8.8.8", "0.0.0.0", "localhost.evil.com",
     "127.0.0.1.nip.io", "example.com", "",
     # Legacy numeric spellings of 8.8.8.8 that the OS resolver accepts:
     "134744072", "0x8080808", "01002004010", "0x8.0x8.0x8.0x8",
     # Public IPv4 wrapped in IPv6 (mapped, 6to4, NAT64 well-known and local-use):
     "::ffff:8.8.8.8", "2002:808:808::1", "64:ff9b::808:808", "64:ff9b:1::808:808",
     # Unparseable numeric, and a DNS name posing as an IP:
     "999999999999", "10.0.0.5."],
)  # fmt: skip
def test_public_or_invalid_hosts_are_not_lan(host: str) -> None:
    """Review re-check: classify by the address the OS will really connect to."""
    assert not is_lan(host)


# ------------------------------------------------------------------ local tier
def test_local_provider_ok_without_key() -> None:
    assert check_provider("x", pc(base_url="http://127.0.0.1:8080/v1"), allow_paid=False) is None


def test_local_provider_must_be_loopback_by_default() -> None:
    with pytest.raises(ProviderConfigError, match="localhost"):
        check_provider("x", pc(base_url="http://10.0.0.5:8080/v1"), allow_paid=False)


@pytest.mark.parametrize(
    "url", ["http://192.168.1.20:8080/v1", "http://macbook.local:8080/v1",
            "http://100.101.1.2:8080/v1"],
)  # fmt: skip
def test_allow_remote_permits_lan(url: str) -> None:
    assert check_provider("lan", pc(base_url=url, allow_remote=True), allow_paid=False) is None


def test_local_lan_server_may_use_a_key() -> None:
    """llama-server --api-key on the other laptop is legitimate."""
    cfg = pc(base_url="http://192.168.1.20:8080/v1", allow_remote=True, api_key_env="LAN_KEY")
    assert check_provider("lan", cfg, allow_paid=False, environ={"LAN_KEY": "k"}) == "k"


@pytest.mark.parametrize(
    "url",
    ["https://openrouter.ai/api/v1", "https://api.openai.com/v1", "https://api.groq.com/openai/v1",
     "https://api．openai．com/v1", "http://127.0.0.1.nip.io:8080/v1", "http://8.8.8.8:8080/v1"],
)  # fmt: skip
def test_allow_remote_never_permits_public_hosts(url: str) -> None:
    """Review finding guard-1: 'local' + allow_remote must not reach hosted APIs."""
    cfg = pc(base_url=url, allow_remote=True, api_key_env="OPENROUTER_API_KEY")
    with pytest.raises(PaidProviderBlockedError, match="public host"):
        check_provider("lan", cfg, allow_paid=True, environ=KEYS)


# ------------------------------------------------------------ free_hosted tier
def test_free_hosted_needs_key() -> None:
    cfg = pc(
        base_url="https://api.groq.com/openai/v1", cost_tier="free_hosted",
        api_key_env="GROQ_API_KEY",
    )  # fmt: skip
    with pytest.raises(ProviderConfigError, match="GROQ_API_KEY"):
        check_provider("groq", cfg, allow_paid=False, environ={})
    assert check_provider("groq", cfg, allow_paid=False, environ={"GROQ_API_KEY": "k"}) == "k"


@pytest.mark.parametrize(
    "url",
    ["https://api.openai.com/v1", "https://api．openai．com/v1", "https://api.anthropic.com/v1",
     "https://some-new-llm-api.example/v1", "https://127.0.0.1:8443/v1"],
)  # fmt: skip
def test_free_hosted_only_for_allowlisted_hosts(url: str) -> None:
    """Unknown hosts are paid by default (review finding guard-2: Unicode dots)."""
    cfg = pc(base_url=url, cost_tier="free_hosted", api_key_env="OPENAI_API_KEY")
    with pytest.raises(PaidProviderBlockedError, match="not a known free-tier host"):
        check_provider("sneaky", cfg, allow_paid=True, environ=KEYS)


@pytest.mark.parametrize("tier", ["free_hosted", "paid"])
def test_hosted_requires_https(tier: str) -> None:
    """Review re-check: the API key must never travel in cleartext."""
    cfg = pc(base_url="http://api.groq.com/openai/v1", cost_tier=tier, api_key_env="GROQ_API_KEY")
    with pytest.raises(ProviderConfigError, match="https"):
        check_provider("groq", cfg, allow_paid=True, environ=KEYS)


@pytest.mark.parametrize("model", ["gpt-oss:120b-cloud", "deepseek-v3.1:671b-cloud", "x:cloud"])
def test_ollama_cloud_models_count_as_paid(model: str) -> None:
    cfg = pc(base_url="http://127.0.0.1:11434/v1")
    with pytest.raises(PaidProviderBlockedError, match="cloud"):
        check_model("ollama", cfg, model, allow_paid=False)
    check_model("ollama", cfg, model, allow_paid=True)
    check_model("ollama", cfg, "llama3.2:3b", allow_paid=False)


def test_hosted_without_api_key_env_is_rejected() -> None:
    cfg = pc(base_url="https://api.groq.com/openai/v1", cost_tier="free_hosted")
    with pytest.raises(ProviderConfigError, match="api_key_env"):
        check_provider("groq", cfg, allow_paid=False, environ={})


# ------------------------------------------------------------------ paid tier
def test_paid_blocked_without_allow_paid_even_with_key() -> None:
    cfg = pc(base_url="https://api.openai.com/v1", cost_tier="paid", api_key_env="OPENAI_API_KEY")
    with pytest.raises(PaidProviderBlockedError, match="allow_paid"):
        check_provider("openai", cfg, allow_paid=False, environ=KEYS)


def test_paid_blocked_with_allow_paid_but_no_key() -> None:
    cfg = pc(base_url="https://api.openai.com/v1", cost_tier="paid", api_key_env="OPENAI_API_KEY")
    with pytest.raises(ProviderConfigError, match="OPENAI_API_KEY"):
        check_provider("openai", cfg, allow_paid=True, environ={"OPENAI_API_KEY": "  "})


def test_paid_allowed_with_both() -> None:
    cfg = pc(base_url="https://api.openai.com/v1", cost_tier="paid", api_key_env="OPENAI_API_KEY")
    assert check_provider("openai", cfg, allow_paid=True, environ=KEYS) == "sk-x"


# ----------------------------------------------------------------- model rules
def test_openrouter_free_rule_applies_to_any_preset_on_that_host() -> None:
    """Review finding guard-3: the rule follows the host, not the preset field."""
    homemade = pc(
        base_url="https://openrouter.ai/api/v1", cost_tier="free_hosted",
        api_key_env="OPENROUTER_API_KEY",
    )  # fmt: skip
    assert homemade.required_model_suffix is None
    check_model("my_or", homemade, "meta-llama/llama-3.3-70b-instruct:free", allow_paid=False)
    with pytest.raises(PaidProviderBlockedError, match=":free"):
        check_model("my_or", homemade, "openai/gpt-4o", allow_paid=False)
    check_model("my_or", homemade, "openai/gpt-4o", allow_paid=True)


def test_required_model_suffix_adds_restrictions() -> None:
    cfg = pc(base_url="http://127.0.0.1:1234/v1", required_model_suffix="-q4")
    with pytest.raises(PaidProviderBlockedError):
        check_model("lm", cfg, "model-q8", allow_paid=False)
    check_model("lm", cfg, "model-q4", allow_paid=False)


def test_mock_needs_nothing() -> None:
    cfg = ProviderConfig(kind="mock", cost_tier="local")
    assert check_provider("mock", cfg, allow_paid=False) is None
    check_model("mock", cfg, "anything", allow_paid=False)


# ------------------------------------------------------- integration with hub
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


def test_openrouter_paid_model_blocked_before_any_traffic(
    make_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    cfg = make_config("llm.roles.judge.provider=openrouter", "llm.roles.judge.model=openai/gpt-4o")
    with LLMHub(cfg) as hub, pytest.raises(PaidProviderBlockedError):
        hub.client("judge")


def test_override_cannot_lift_openrouter_rule(make_config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    cfg = make_config(
        "providers.openrouter.required_model_suffix=null",
        "llm.roles.judge.provider=openrouter",
        "llm.roles.judge.model=anthropic/claude-x",
    )
    with LLMHub(cfg) as hub, pytest.raises(PaidProviderBlockedError):
        hub.client("judge")


def test_free_hosted_build_logs_billing_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "k")
    cfg = pc(
        base_url="https://api.groq.com/openai/v1", cost_tier="free_hosted",
        api_key_env="GROQ_API_KEY",
    )  # fmt: skip
    with caplog.at_level(logging.WARNING, logger="ragrt"):
        p = OpenAICompatProvider(
            "groq",
            cfg,
            allow_paid=False,
            transport=httpx.MockTransport(lambda r: httpx.Response(500)),
        )
        p.close()
    assert "billing" in caplog.text
