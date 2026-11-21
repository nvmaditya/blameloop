"""OpenAI-compatible provider against httpx.MockTransport (no sockets) and a
real loopback fake server (real sockets)."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest

from ragrt.config import ProviderConfig, ServeConfig
from ragrt.llm.errors import (
    ModelMismatchError,
    PaidProviderBlockedError,
    ProviderResponseError,
    ProviderUnavailableError,
)
from ragrt.llm.providers.openai_compat import OpenAICompatProvider
from ragrt.llm.types import ChatRequest, Message
from tests.fake_server import FakeState, fake_llama_server

Handler = Callable[[httpx.Request], httpx.Response]

OK_BODY = {
    "model": "served-name",
    "system_fingerprint": "b1-abc",
    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hi!"}}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
}


def cfg(**kw: object) -> ProviderConfig:
    base: dict[str, object] = {
        "kind": "openai_compat",
        "cost_tier": "local",
        "base_url": "http://127.0.0.1:8080/v1",
    }
    base.update(kw)
    return ProviderConfig.model_validate(base)


def req(model: str = "m", **kw: object) -> ChatRequest:
    params: dict[str, object] = {
        "model": model,
        "messages": (Message("system", "be brief"), Message("user", "hello")),
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 32,
        "seed": 42,
    }
    params.update(kw)
    return ChatRequest(**params)  # type: ignore[arg-type]


class Recorder:
    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def provider(
    rec: Recorder,
    config: ProviderConfig | None = None,
    *,
    allow_paid: bool = False,
    sleeps: list[float] | None = None,
    clock: Callable[[], float] | None = None,
) -> OpenAICompatProvider:
    sleep_log = sleeps if sleeps is not None else []
    return OpenAICompatProvider(
        "p",
        config or cfg(),
        allow_paid=allow_paid,
        transport=httpx.MockTransport(rec),
        sleep=sleep_log.append,
        clock=clock or (lambda: 0.0),
    )


def test_request_body_and_parsing() -> None:
    rec = Recorder(httpx.Response(200, json=OK_BODY))
    out = provider(rec).complete(req(stop=("\n",), response_format={"type": "json_object"}))
    sent = rec.requests[0]
    assert sent.url == "http://127.0.0.1:8080/v1/chat/completions"
    body = json.loads(sent.content)
    assert body == {
        "model": "m",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hello"},
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 32,
        "seed": 42,
        "stop": ["\n"],
        "response_format": {"type": "json_object"},
    }
    assert "authorization" not in sent.headers  # local: no key
    assert out.text == "hi!"
    assert out.usage.prompt_tokens == 5 and out.usage.completion_tokens == 2
    assert out.finish_reason == "stop"
    assert out.system_fingerprint == "b1-abc"
    assert out.provider == "p"
    assert not out.cached


def test_max_completion_tokens_field() -> None:
    rec = Recorder(httpx.Response(200, json=OK_BODY))
    provider(rec, cfg(max_tokens_field="max_completion_tokens")).complete(req())
    body = json.loads(rec.requests[0].content)
    assert "max_tokens" not in body and body["max_completion_tokens"] == 32


def test_hosted_sends_bearer_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    rec = Recorder(httpx.Response(200, json=OK_BODY))
    hosted = cfg(
        base_url="https://api.groq.com/openai/v1",
        cost_tier="free_hosted",
        api_key_env="GROQ_API_KEY",
    )
    provider(rec, hosted).complete(req())
    assert rec.requests[0].headers["authorization"] == "Bearer gsk-test"


def test_retries_on_429_then_succeeds() -> None:
    sleeps: list[float] = []
    rec = Recorder(
        httpx.Response(429, headers={"retry-after": "3"}),
        httpx.Response(503),
        httpx.Response(200, json=OK_BODY),
    )
    out = provider(rec, cfg(max_retries=2), sleeps=sleeps).complete(req())
    assert out.text == "hi!"
    assert sleeps == [3.0, 2.0]  # Retry-After honoured, then exponential backoff
    assert len(rec.requests) == 3


def test_retries_exhausted_raises_unavailable() -> None:
    rec = Recorder(httpx.Response(500), httpx.Response(500, text="boom"))
    with pytest.raises(ProviderUnavailableError, match=r"HTTP 500.*boom"):
        provider(rec, cfg(max_retries=1)).complete(req())
    assert len(rec.requests) == 2


def test_no_retries_when_max_retries_zero() -> None:
    rec = Recorder(httpx.Response(429))
    with pytest.raises(ProviderUnavailableError, match="429"):
        provider(rec, cfg(max_retries=0)).complete(req())
    assert len(rec.requests) == 1


def test_client_error_not_retried() -> None:
    rec = Recorder(httpx.Response(400, text="bad request"))
    with pytest.raises(ProviderResponseError, match="400"):
        provider(rec, cfg(max_retries=3)).complete(req())
    assert len(rec.requests) == 1


def test_connect_error_local_fails_fast_with_hint() -> None:
    serve = ServeConfig(alias="a", hf_repo="r", hf_file="f.gguf")
    rec = Recorder(httpx.ConnectError("refused"))
    with pytest.raises(ProviderUnavailableError, match="ragrt-serve p"):
        provider(rec, cfg(serve=serve, max_retries=3)).complete(req())
    assert len(rec.requests) == 1


@pytest.mark.parametrize("tier", ["local", "free_hosted"])
@pytest.mark.parametrize(
    "exc", [httpx.ReadTimeout("slow"), httpx.WriteTimeout("w"), httpx.RemoteProtocolError("x")]
)
def test_possibly_processed_requests_are_never_retried(
    tier: str, exc: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server may already have run (and billed) it: one budget call = one POST."""
    monkeypatch.setenv("GROQ_API_KEY", "k")
    url = "http://127.0.0.1:8080/v1" if tier == "local" else "https://api.groq.com/openai/v1"
    rec = Recorder(exc, httpx.Response(200, json=OK_BODY))
    conf = cfg(base_url=url, cost_tier=tier, api_key_env="GROQ_API_KEY", max_retries=3)
    with pytest.raises(ProviderUnavailableError):
        provider(rec, conf).complete(req())
    assert len(rec.requests) == 1


def test_local_connect_timeout_fails_fast() -> None:
    rec = Recorder(httpx.ConnectTimeout("asleep"), httpx.Response(200, json=OK_BODY))
    with pytest.raises(ProviderUnavailableError, match="ConnectTimeout"):
        provider(rec, cfg(max_retries=3)).complete(req())
    assert len(rec.requests) == 1


def test_hosted_connect_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "k")
    rec = Recorder(httpx.ConnectError("dns"), httpx.Response(200, json=OK_BODY))
    conf = cfg(
        base_url="https://api.groq.com/openai/v1", cost_tier="free_hosted",
        api_key_env="GROQ_API_KEY",
    )  # fmt: skip
    assert provider(rec, conf).complete(req()).text == "hi!"
    assert len(rec.requests) == 2


def test_connect_timeout_is_separate_from_read_timeout() -> None:
    p = provider(Recorder(), cfg(timeout_s=300, connect_timeout_s=5))
    timeout = p._client.timeout
    assert timeout.connect == 5 and timeout.read == 300


@pytest.mark.parametrize(
    "body",
    [
        {"choices": []},
        {"nope": 1},
        {"choices": [{"message": None}]},
        {"choices": "x"},
        {"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]},
        [1, 2],
        "not json",
    ],
)
def test_malformed_response(body: object) -> None:
    response = (
        httpx.Response(200, text=body) if isinstance(body, str) else httpx.Response(200, json=body)
    )
    with pytest.raises(ProviderResponseError, match="malformed"):
        provider(Recorder(response)).complete(req())


def test_odd_usage_shapes_do_not_crash() -> None:
    for usage in ([1, 2], {"prompt_tokens": "many", "completion_tokens": None}, "x"):
        body = {"choices": [{"message": {"content": "ok"}}], "usage": usage}
        out = provider(Recorder(httpx.Response(200, json=body))).complete(req())
        assert out.text == "ok" and out.usage.total_tokens == 0


def test_redirect_reports_status_and_location() -> None:
    rec = Recorder(httpx.Response(308, headers={"location": "https://x/v1/chat/completions"}))
    with pytest.raises(ProviderResponseError, match=r"HTTP 308.*https://x/v1"):
        provider(rec).complete(req())


def test_omit_params_drops_fields_from_body() -> None:
    rec = Recorder(httpx.Response(200, json=OK_BODY))
    provider(rec, cfg(omit_params=["temperature", "top_p", "seed"])).complete(req())
    body = json.loads(rec.requests[0].content)
    assert not {"temperature", "top_p", "seed"} & set(body)
    assert body["max_tokens"] == 32


def test_null_content_becomes_empty_string() -> None:
    body = {"choices": [{"finish_reason": "stop", "message": {"content": None}}]}
    out = provider(Recorder(httpx.Response(200, json=body))).complete(req())
    assert out.text == ""
    assert out.model == "m"  # falls back to the requested model


def test_verify_model_ok_and_cached() -> None:
    models = {"data": [{"id": "alias-a", "aliases": ["alias-b"]}]}
    rec = Recorder(
        httpx.Response(200, json=models),
        httpx.Response(200, json=OK_BODY),
        httpx.Response(200, json=OK_BODY),
    )
    p = provider(rec, cfg(verify_model=True))
    p.complete(req("alias-b"))
    p.complete(req("alias-b"))
    assert [r.url.path for r in rec.requests] == [
        "/v1/models",
        "/v1/chat/completions",
        "/v1/chat/completions",
    ]


def test_verify_model_mismatch() -> None:
    rec = Recorder(httpx.Response(200, json={"data": [{"id": "/models/other.gguf"}]}))
    with pytest.raises(ModelMismatchError, match=r"other\.gguf"):
        provider(rec, cfg(verify_model=True)).complete(req("expected-alias"))


@pytest.mark.parametrize("status", [404, 405, 501])
def test_verify_model_skipped_when_listing_unsupported(status: int) -> None:
    rec = Recorder(httpx.Response(status), httpx.Response(200, json=OK_BODY))
    out = provider(rec, cfg(verify_model=True)).complete(req())
    assert out.text == "hi!"


def test_verify_model_fails_closed_on_server_errors() -> None:
    """Review finding verify-1: a 503 must not mark the model as verified."""
    rec = Recorder(
        httpx.Response(503), httpx.Response(503),  # first call: retried, then gives up
        httpx.Response(200, json={"data": [{"id": "other"}]}),  # next call checks again
    )  # fmt: skip
    p = provider(rec, cfg(verify_model=True, max_retries=1))
    with pytest.raises(ProviderUnavailableError, match="503"):
        p.complete(req("m"))
    with pytest.raises(ModelMismatchError):
        p.complete(req("m"))
    assert all(r.url.path == "/v1/models" for r in rec.requests)


def test_verify_model_auth_error_is_reported() -> None:
    rec = Recorder(httpx.Response(401, text="bad key"))
    with pytest.raises(ProviderResponseError, match="401"):
        provider(rec, cfg(verify_model=True)).complete(req())


def test_mismatch_hint_depends_on_provider_type() -> None:
    listing = {"data": [{"id": "llama3.2:latest"}]}
    no_serve = provider(Recorder(httpx.Response(200, json=listing)), cfg(verify_model=True))
    with pytest.raises(ModelMismatchError) as exc:
        no_serve.complete(req("qwen"))
    assert "ragrt-serve" not in str(exc.value)


def test_ollama_latest_tag_is_equivalent() -> None:
    listing = {"data": [{"id": "llama3.2:latest"}]}
    rec = Recorder(httpx.Response(200, json=listing), httpx.Response(200, json=OK_BODY))
    assert provider(rec, cfg(verify_model=True)).complete(req("llama3.2")).text == "hi!"


def test_model_suffix_rule_enforced_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    rec = Recorder()
    orc = cfg(
        base_url="https://openrouter.ai/api/v1",
        cost_tier="free_hosted",
        api_key_env="OPENROUTER_API_KEY",
        required_model_suffix=":free",
    )
    with pytest.raises(PaidProviderBlockedError):
        provider(rec, orc).complete(req("openai/gpt-4o"))
    assert rec.requests == []


def test_rate_limit_spaces_requests() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    rec = Recorder(*[httpx.Response(200, json=OK_BODY) for _ in range(3)])
    p = OpenAICompatProvider(
        "p",
        cfg(rpm=60),
        allow_paid=False,
        transport=httpx.MockTransport(rec),
        sleep=fake_sleep,
        clock=lambda: now[0],
    )
    for _ in range(3):
        p.complete(req())
    assert sleeps == [1.0, 1.0]  # 60 rpm -> one request per second


def test_against_real_loopback_server() -> None:
    with fake_llama_server(FakeState(alias="tiny")) as (url, state):
        p = OpenAICompatProvider("fake", cfg(base_url=url, verify_model=True), allow_paid=False)
        out = p.complete(req("tiny"))
        p.close()
    assert out.text == "Retrieval-Augmented Generation."
    assert out.system_fingerprint == "b12182-fake"
    assert state.chat_requests[0]["seed"] == 42


def test_real_connection_refused() -> None:
    # Bind then close a socket to get a loopback port with nothing listening.
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    p = OpenAICompatProvider("dead", cfg(base_url=f"http://127.0.0.1:{port}/v1"), allow_paid=False)
    with pytest.raises(ProviderUnavailableError, match="cannot reach"):
        p.complete(req())
    p.close()


# ------------------------------------------- regressions (Grok review 994b133)
@pytest.mark.parametrize(
    ("item", "billed"),
    [
        (httpx.ConnectError("refused"), False),
        (httpx.ConnectTimeout("asleep"), False),
        (httpx.ReadTimeout("slow"), True),
        (httpx.Response(429, json={}), False),
        (httpx.Response(425, json={}), False),
        (httpx.Response(503, json={}), True),
    ],
)
def test_unavailable_errors_say_whether_they_may_be_billed(
    item: httpx.Response | Exception, billed: bool
) -> None:
    rec = Recorder(*[item] * 3)
    with pytest.raises(ProviderUnavailableError) as info:
        provider(rec, cfg(max_retries=2)).complete(req())
    assert info.value.maybe_billed is billed


def test_pool_timeout_was_never_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "k")
    rec = Recorder(httpx.PoolTimeout("busy"), httpx.Response(200, json=OK_BODY))
    conf = cfg(base_url="https://api.groq.com/openai/v1", cost_tier="free_hosted",
               api_key_env="GROQ_API_KEY")  # fmt: skip
    assert provider(rec, conf).complete(req()).text == "hi!"  # retried: nothing was sent
    rec2 = Recorder(httpx.PoolTimeout("busy"))
    with pytest.raises(ProviderUnavailableError) as info:
        provider(rec2, cfg()).complete(req())
    assert info.value.maybe_billed is False


def test_malformed_success_body_may_be_billed() -> None:
    from ragrt.llm.errors import ProviderResponseError

    rec = Recorder(httpx.Response(200, json={"choices": [], "usage": {"prompt_tokens": 5}}))
    with pytest.raises(ProviderResponseError) as info:
        provider(rec).complete(req())
    assert info.value.maybe_billed is True
