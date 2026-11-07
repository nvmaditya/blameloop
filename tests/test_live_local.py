"""Live checks against real local llama-server processes. Deselected by default.

uv run ragrt-serve llamacpp_generator      # in another terminal
uv run pytest -m live
"""

from __future__ import annotations

import pytest

from ragrt.config import load_config
from ragrt.llm.client import LLMHub
from tests.conftest import REPO_ROOT


@pytest.mark.live
@pytest.mark.parametrize("role", ["smoke"])
def test_local_model_replies(role: str, tmp_path: object) -> None:
    cfg = load_config(overrides=["llm.cache.mode=off"], root=REPO_ROOT)
    with LLMHub(cfg) as hub:
        out = hub.client(role).chat("Reply with the single word: pong", max_tokens=8)
    assert out.text.strip()
    assert out.usage.completion_tokens > 0
