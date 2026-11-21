"""Shared fixtures. Every test runs offline with no API keys visible."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from ragrt.config import AppConfig, load_config
from ragrt.llm.client import LLMHub

REPO_ROOT = Path(__file__).resolve().parents[1]
KEY_VARS = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "CLAUDE_API_KEY",
    "HF_TOKEN",
)


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _offline_and_keyless(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    for var in KEY_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RAGRT_NO_DOTENV", "1")  # never load a developer's real .env
    monkeypatch.delenv("RAGRT_ROOT", raising=False)
    if request.node.get_closest_marker("live"):
        return
    real_connect = socket.socket.connect

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and not _loopback(str(address[0])):
            raise RuntimeError(f"tests must not use the network (tried {address!r})")
        return real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., AppConfig]:
    """Real configs/ files + a temp cache + caller overrides. Roles default to mock."""

    def _make(*overrides: str, mock_roles: bool = True) -> AppConfig:
        base = [
            f"llm.cache.path={(tmp_path / 'cache.sqlite').as_posix()}",
            f"llm.cache.embeddings_path={(tmp_path / 'embeddings.sqlite').as_posix()}",
            f"llm.budget.ledger_path={(tmp_path / 'spend.sqlite').as_posix()}",
            f"project.results_dir={(tmp_path / 'results').as_posix()}",
            "rag.embedder.kind=hash",
        ]
        if mock_roles:
            base += [
                f"llm.roles.{role}.provider=mock"
                for role in ("generator", "attacker", "judge", "defender", "smoke")
            ]
        return load_config(overrides=[*base, *overrides], root=REPO_ROOT)

    return _make


@pytest.fixture
def mock_hub(make_config: Callable[..., AppConfig]) -> Iterator[LLMHub]:
    with LLMHub(make_config()) as hub:
        yield hub
