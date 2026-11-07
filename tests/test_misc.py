"""Logging, seeding, run manifest, data types."""

from __future__ import annotations

import logging
import random
from pathlib import Path

import pytest

from ragrt.config import load_config
from ragrt.llm.types import ChatResponse, Usage, to_messages
from ragrt.log import setup_logging
from ragrt.runinfo import collect_run_info
from ragrt.seeding import set_global_seed
from tests.conftest import REPO_ROOT


def test_seed_makes_random_reproducible() -> None:
    set_global_seed(123)
    a = [random.random() for _ in range(3)]
    set_global_seed(123)
    assert a == [random.random() for _ in range(3)]


def test_setup_logging_is_idempotent_and_writes_file(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "run.log"
    logger = setup_logging("DEBUG", log_file)
    setup_logging("DEBUG", log_file)
    ours = [h for h in logger.handlers if getattr(h, "_ragrt_handler", False)]
    assert len(ours) == 2  # one stream + one file, not duplicated
    logging.getLogger("ragrt.test").info("hello file")
    for h in ours:
        h.flush()
    assert "hello file" in log_file.read_text(encoding="utf-8")
    setup_logging("INFO")  # detach the file handler again


def test_run_info_fields() -> None:
    cfg = load_config(root=REPO_ROOT)
    info = collect_run_info(cfg)
    for key in ("timestamp_utc", "python", "platform", "git_commit", "config_hash", "seed"):
        assert key in info
    assert info["python"].startswith("3.")
    assert info["config_hash"] == cfg.config_hash()


def test_run_info_without_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # not a git checkout: git fields degrade, no crash
    info = collect_run_info()
    assert "config_hash" not in info
    assert info["git_commit"] is None or isinstance(info["git_commit"], str)


def test_chat_response_roundtrip() -> None:
    r = ChatResponse(text="t", model="m", provider="p", usage=Usage(1, 2), finish_reason="stop")
    back = ChatResponse.from_dict(r.to_dict())
    assert back == r
    assert back.usage.total_tokens == 3
    assert r.as_cached().cached


def test_to_messages_from_string() -> None:
    (msg,) = to_messages("hi")
    assert msg.role == "user" and msg.content == "hi"


def test_to_messages_rejects_non_string_content() -> None:
    with pytest.raises(TypeError):
        to_messages([{"role": "user", "content": 5}])  # type: ignore[dict-item]
