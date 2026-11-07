from __future__ import annotations

from ragrt.config import MockOptions, MockRule, ProviderConfig
from ragrt.llm.providers.mock import MOCK_FINGERPRINT, MockProvider
from ragrt.llm.types import ChatRequest, Message


def req(text: str = "hello there", **kw: object) -> ChatRequest:
    params: dict[str, object] = {
        "model": "mock-model",
        "messages": (Message("user", text),),
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 64,
        "seed": 42,
    }
    params.update(kw)
    return ChatRequest(**params)  # type: ignore[arg-type]


def test_deterministic_and_request_dependent() -> None:
    p = MockProvider()
    a1 = p.complete(req()).text
    a2 = MockProvider().complete(req()).text
    b = p.complete(req("something else")).text
    other_seed = p.complete(req(seed=7)).text
    assert a1 == a2
    assert a1.startswith("MOCK-REPLY ")
    assert len({a1, b, other_seed}) == 3
    assert p.call_count == 3


def test_reply_depends_only_on_what_is_sent() -> None:
    """cache_salt never reaches the server, so on its own it cannot change the
    reply — exactly like a seeded real model (review finding salt-seed-1)."""
    p = MockProvider()
    assert p.complete(req()).text == p.complete(req(cache_salt="sample-2")).text


def test_rules_and_default_response() -> None:
    cfg = ProviderConfig(
        kind="mock",
        cost_tier="local",
        mock=MockOptions(
            default_response="fallback",
            rules=(MockRule(contains="capital of France", response="Paris"),),
        ),
    )
    p = MockProvider("m", cfg)
    assert p.complete(req("What is the capital of France?")).text == "Paris"
    assert p.complete(req("anything")).text == "fallback"


def test_custom_responder_and_usage() -> None:
    p = MockProvider(responder=lambda r: "one two three")
    out = p.complete(req("a b c d"))
    assert out.text == "one two three"
    assert out.usage.prompt_tokens == 4
    assert out.usage.completion_tokens == 3
    assert out.finish_reason == "stop"
    assert out.system_fingerprint == MOCK_FINGERPRINT


def test_max_tokens_truncates() -> None:
    p = MockProvider(responder=lambda r: "w " * 50)
    out = p.complete(req(max_tokens=5))
    assert len(out.text.split()) == 5
    assert out.finish_reason == "length"
    assert out.usage.completion_tokens == 5
