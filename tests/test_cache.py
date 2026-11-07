from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

from ragrt.llm.cache import ResponseCache, cache_key
from ragrt.llm.types import ChatRequest, ChatResponse, Message, Usage


def req(**kw: object) -> ChatRequest:
    base = ChatRequest(
        model="m",
        messages=(Message("user", "hi"),),
        temperature=0.0,
        top_p=1.0,
        max_tokens=16,
        seed=42,
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def resp(text: str = "hello") -> ChatResponse:
    return ChatResponse(
        text=text, model="m", provider="p", usage=Usage(3, 1), finish_reason="stop", latency_s=0.5
    )


def test_key_is_stable() -> None:
    assert cache_key("p", req()) == cache_key("p", req())


def test_key_depends_on_everything_that_changes_output() -> None:
    base = cache_key("p", req())
    variants = [
        cache_key("other", req()),
        cache_key("p", req(model="m2")),
        cache_key("p", req(messages=(Message("user", "hi!"),))),
        cache_key("p", req(messages=(Message("system", "hi"),))),
        cache_key("p", req(temperature=0.5)),
        cache_key("p", req(top_p=0.9)),
        cache_key("p", req(max_tokens=17)),
        cache_key("p", req(seed=1)),
        cache_key("p", req(seed=None)),
        cache_key("p", req(stop=("\n",))),
        cache_key("p", req(response_format={"type": "json_object"})),
        cache_key("p", req(cache_salt="sample-1")),
    ]
    assert base not in variants
    assert len(set(variants)) == len(variants)


def test_key_ignores_mapping_order() -> None:
    a = req(response_format={"type": "json_object", "x": 1})
    b = req(response_format={"x": 1, "type": "json_object"})
    assert cache_key("p", a) == cache_key("p", b)


def test_roundtrip_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "c.sqlite"
    cache = ResponseCache(path)
    key = cache_key("p", req())
    assert cache.get(key) is None
    cache.put(key, req(), resp())
    hit = cache.get(key)
    assert hit is not None and hit.cached and hit.text == "hello"
    assert hit.usage == Usage(3, 1)
    assert cache.stats() == {"hits": 1, "misses": 1, "writes": 1}
    cache.close()

    reopened = ResponseCache(path)
    again = reopened.get(key)
    assert again is not None and again.text == "hello" and again.cached
    assert len(reopened) == 1
    reopened.close()


def test_put_overwrites(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c.sqlite")
    key = cache_key("p", req())
    cache.put(key, req(), resp("one"))
    cache.put(key, req(), resp("two"))
    hit = cache.get(key)
    assert hit is not None and hit.text == "two"
    assert len(cache) == 1
    cache.close()


def test_unicode_survives(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c.sqlite")
    request = req(messages=(Message("user", "naïve café — 日本語"),))
    key = cache_key("p", request)
    cache.put(key, request, resp("réponse ✓"))
    hit = cache.get(key)
    assert hit is not None and hit.text == "réponse ✓"
    cache.close()


def test_threaded_writes(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "c.sqlite")

    def work(i: int) -> None:
        r = req(seed=i)
        cache.put(cache_key("p", r), r, resp(str(i)))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(cache) == 20
    cache.close()
