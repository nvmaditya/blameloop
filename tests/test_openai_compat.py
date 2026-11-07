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


def test_retries_exhausted_raises_response_error() -> None:
    rec = Recorder(httpx.Response(500), httpx.Response(500, text="boom"))
    with pytest.raises(ProviderResponseError, match="HTTP 500"):
        provider(rec, cfg(max_retries=1)).complete(req())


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


def test_timeout_retried_then_unavailable() -> None:
    rec = Recorder(httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderUnavailableError):
        provider(rec, cfg(max_retries=1)).complete(req())
    assert len(rec.requests) == 2


@pytest.mark.parametrize(
    "body", [{"choices": []}, {"nope": 1}, {"choices": [{"message": None}]}, "not json"]
)
def test_malformed_response(body: object) -> None:
    response = (
        httpx.Response(200, text=body) if isinstance(body, str) else httpx.Response(200, json=body)
    )
    with pytest.raises(ProviderResponseError, match="malformed"):
        provider(Recorder(response)).complete(req())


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


def test_verify_model_skipped_when_listing_unsupported() -> None:
    rec = Recorder(httpx.Response(404), httpx.Response(200, json=OK_BODY))
    out = provider(rec, cfg(verify_model=True)).complete(req())
    assert out.text == "hi!"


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
