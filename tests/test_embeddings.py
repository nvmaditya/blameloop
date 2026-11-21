"""Embedding client: cache, batching, budget, guard, replay, HTTP parsing."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import numpy as np
import pytest

from ragrt.config import AppConfig, ProviderConfig
from ragrt.llm.client import LLMHub
from ragrt.llm.errors import (
    BudgetExceededError,
    CacheMissError,
    PaidProviderBlockedError,
    ProviderConfigError,
    ProviderResponseError,
)
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.providers.openai_compat import OpenAICompatProvider
from ragrt.llm.types import EmbeddingResult

MakeConfig = Callable[..., AppConfig]


def _mock(hub: LLMHub) -> MockProvider:
    provider = hub.provider("mock")
    assert isinstance(provider, MockProvider)
    return provider


def test_vectors_are_normalised_and_cached(make_config: MakeConfig) -> None:
    with LLMHub(make_config()) as hub:
        client = hub.embedding_client("mock", "emb")
        first = client.embed(["alpha", "beta", "alpha"])
        assert first.shape == (3, 16) and first.dtype == np.float32
        assert np.allclose(np.linalg.norm(first, axis=1), 1.0)
        assert np.array_equal(first[0], first[2])
        assert len(_mock(hub).embed_batches) == 1  # duplicate text embedded once
        assert _mock(hub).embed_batches[0] == ("alpha", "beta")
        again = client.embed(["beta", "alpha"])
        assert len(_mock(hub).embed_batches) == 1  # all cache hits
        assert np.array_equal(again[0], first[1])
        assert hub.budget.summary()["roles"]["embed"]["calls"] == 1


def test_cache_persists_across_hubs(make_config: MakeConfig) -> None:
    cfg = make_config()
    with LLMHub(cfg) as hub:
        hub.embedding_client("mock", "emb").embed(["one", "two"])
    with LLMHub(cfg) as hub:
        hub.embedding_client("mock", "emb").embed(["one", "two"])
        assert _mock(hub).embed_batches == []


def test_batches_count_against_budget(make_config: MakeConfig) -> None:
    with LLMHub(make_config("llm.budget.max_calls=3")) as hub:
        client = hub.embedding_client("mock", "emb", batch_size=32)
        out = client.embed([f"text {i}" for i in range(70)])
        assert out.shape[0] == 70
        assert [len(b) for b in _mock(hub).embed_batches] == [32, 32, 6]
        assert hub.budget.calls == 3
        with pytest.raises(BudgetExceededError):
            client.embed(["one more"])


def test_replay_miss_raises(make_config: MakeConfig) -> None:
    cfg = make_config()
    with LLMHub(cfg) as hub:
        hub.embedding_client("mock", "emb").embed(["known"])
    replay = make_config("llm.cache.mode=replay")
    with LLMHub(replay) as hub:
        client = hub.embedding_client("mock", "emb")
        assert client.embed(["known"]).shape == (1, 16)
        with pytest.raises(CacheMissError):
            client.embed(["unknown"])


def test_off_mode_never_caches(make_config: MakeConfig) -> None:
    with LLMHub(make_config("llm.cache.mode=off")) as hub:
        client = hub.embedding_client("mock", "emb")
        client.embed(["x"])
        client.embed(["x"])
        assert len(_mock(hub).embed_batches) == 2


def test_empty_input(make_config: MakeConfig) -> None:
    with LLMHub(make_config()) as hub:
        assert hub.embedding_client("mock", "emb").embed([]).shape == (0, 0)


def test_paid_embedding_provider_is_blocked(make_config: MakeConfig) -> None:
    with (
        LLMHub(make_config()) as hub,
        pytest.raises((PaidProviderBlockedError, ProviderConfigError)),
    ):
        hub.embedding_client("openai", "text-embedding-3-small").embed(["x"])


def test_provider_without_embeddings_refuses() -> None:
    from ragrt.llm.providers.replay import ReplayOnlyProvider

    with pytest.raises(CacheMissError):
        ReplayOnlyProvider("x", ProviderConfig(kind="mock", cost_tier="local")).embed("m", ["a"])


# ---------------------------------------------------------------- HTTP parsing
def _provider(handler: Callable[[httpx.Request], httpx.Response]) -> OpenAICompatProvider:
    cfg = ProviderConfig.model_validate(
        {"kind": "openai_compat", "cost_tier": "local", "base_url": "http://127.0.0.1:8083/v1"}
    )
    return OpenAICompatProvider(
        "emb", cfg, allow_paid=False, transport=httpx.MockTransport(handler)
    )


def test_http_embeddings_are_reordered_by_index() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.url.path == "/v1/embeddings"
        body = {
            "data": [
                {"index": 1, "embedding": [0.0, 1.0]},
                {"index": 0, "embedding": [1.0, 0.0]},
            ],
            "usage": {"prompt_tokens": 4},
        }
        return httpx.Response(200, json=body)

    result = _provider(handler).embed("nomic", ["a", "b"])
    assert seen == [{"model": "nomic", "input": ["a", "b"]}]
    assert result.vectors == ((1.0, 0.0), (0.0, 1.0))
    assert result.prompt_tokens == 4


@pytest.mark.parametrize(
    "body",
    [
        {"data": [{"index": 0, "embedding": [1.0]}]},  # one vector for two inputs
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [1.0, 2.0]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]},
        {"data": [{"index": 0, "embedding": ["x"]}, {"index": 1, "embedding": [2.0]}]},
        {"data": [{"index": 0, "embedding": []}, {"index": 1, "embedding": [2.0]}]},
        {"nope": 1},
        [1, 2],
    ],
)
def test_http_malformed_embeddings_raise(body: object) -> None:
    provider = _provider(lambda request: httpx.Response(200, json=body))
    with pytest.raises(ProviderResponseError):
        provider.embed("nomic", ["a", "b"])


def test_bad_vectors_never_reach_the_cache(make_config: MakeConfig) -> None:
    from ragrt.llm.types import EmbeddingResult

    class Short(MockProvider):
        def embed(self, model: str, inputs: object) -> EmbeddingResult:
            return EmbeddingResult(((1.0, 0.0),), model, self.name)

    cfg = make_config()
    hub = LLMHub(cfg, provider_factory=lambda name, c: Short(name, c))
    with hub:
        client = hub.embedding_client("mock", "emb")
        with pytest.raises(ProviderResponseError):
            client.embed(["a", "b"])
        assert hub._embed_cache is not None and len(hub._embed_cache) == 0


class _Dims(MockProvider):
    """Embeds with a vector length that can be changed between calls."""

    dim = 4

    def embed(self, model: str, inputs: object) -> EmbeddingResult:
        texts = list(inputs)  # type: ignore[call-overload]
        self.embed_batches.append(tuple(texts))
        return EmbeddingResult(tuple((1.0,) * self.dim for _ in texts), model, self.name)


def test_a_new_vector_length_is_refused_before_caching(make_config: MakeConfig) -> None:
    cfg = make_config()
    provider = _Dims("mock", ProviderConfig(kind="mock", cost_tier="local"))
    with LLMHub(cfg, provider_factory=lambda n, c: provider) as hub:
        client = hub.embedding_client("mock", "emb")
        client.embed(["old"])
        provider.dim = 8
        with pytest.raises(ProviderResponseError, match="length 8"):
            client.embed(["brand-new"])
        assert hub._embed_cache is not None and len(hub._embed_cache) == 1
    # A new process (new hub) learns the length from the cache.
    with (
        LLMHub(cfg, provider_factory=lambda n, c: provider) as hub,
        pytest.raises(ProviderResponseError, match="cached"),
    ):
        hub.embedding_client("mock", "emb").embed(["another"])


def test_bare_string_is_rejected(make_config: MakeConfig) -> None:
    with LLMHub(make_config()) as hub, pytest.raises(TypeError):
        hub.embedding_client("mock", "emb").embed("ab")


def test_huge_values_do_not_become_zero_vectors(make_config: MakeConfig) -> None:
    from ragrt.llm.embeddings import l2_normalize

    row = l2_normalize(np.array([[1e20, -1e20]], dtype=np.float32))
    assert np.allclose(np.abs(row), np.sqrt(0.5))

    class Zero(MockProvider):
        def embed(self, model: str, inputs: object) -> EmbeddingResult:
            return EmbeddingResult(((0.0, 0.0),), model, self.name)

    with (
        LLMHub(make_config(), provider_factory=lambda n, c: Zero(n, c)) as hub,
        pytest.raises(ProviderResponseError, match="all-zero"),
    ):
        hub.embedding_client("mock", "emb").embed(["x"])


def test_huge_integer_is_a_response_error() -> None:
    provider = _provider(
        lambda request: httpx.Response(
            200, content=b'{"data": [{"index": 0, "embedding": [1' + b"0" * 400 + b"]}]}"
        )
    )
    with pytest.raises(ProviderResponseError, match="too large"):
        provider.embed("nomic", ["a"])


def test_embedding_cache_hits_are_counted(make_config: MakeConfig) -> None:
    with LLMHub(make_config()) as hub:
        client = hub.embedding_client("mock", "emb")
        client.embed(["alpha"])
        client.embed(["alpha", "alpha"])
        assert hub.budget.summary()["roles"]["embed"] == {
            "calls": 1,
            "cache_hits": 2,
            "prompt_tokens": 1,
            "completion_tokens": 0,
            "usd": 0.0,
        }
