"""End-to-end: the smoke CLI against MockLLM and against a real loopback server."""

from __future__ import annotations

from pathlib import Path

import pytest

from ragrt.llm import smoke
from tests.fake_server import FakeState, fake_llama_server


def run(capsys: pytest.CaptureFixture[str], tmp_path: Path, *sets: str) -> tuple[int, str, str]:
    argv = ["--set", f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}"]
    for s in sets:
        argv += ["--set", s]
    code = smoke.main(argv)
    out, err = capsys.readouterr()
    return code, out, err


def test_smoke_with_mock(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, out, _ = run(capsys, tmp_path, "llm.roles.smoke.provider=mock")
    assert code == 0, out
    assert "SMOKE OK" in out
    assert "cache HIT" in out
    assert '"calls": 1' in out


def test_smoke_against_fake_llama_server(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    with fake_llama_server(FakeState(alias="llama-3.2-3b-instruct-q4_k_m")) as (url, state):
        code, out, err = run(capsys, tmp_path, f"providers.llamacpp_generator.base_url={url}")
    assert code == 0, out + err
    assert "Retrieval-Augmented Generation." in out
    assert "b12182-fake" in out
    assert len(state.chat_requests) == 1  # second ask came from the cache


def test_smoke_model_mismatch(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    with fake_llama_server(FakeState(alias="some-other-model")) as (url, _):
        code, _, err = run(capsys, tmp_path, f"providers.llamacpp_generator.base_url={url}")
    assert code == 1
    assert "some-other-model" in err


def test_smoke_server_down(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    import socket

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    code, _, err = run(
        capsys, tmp_path, f"providers.llamacpp_generator.base_url=http://127.0.0.1:{port}/v1"
    )
    assert code == 1
    assert "ragrt-serve llamacpp_generator" in err


def test_smoke_paid_provider_blocked(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, err = run(
        capsys, tmp_path, "llm.roles.smoke.provider=openai", "llm.roles.smoke.model=gpt-x"
    )
    assert code == 2
    assert "allow_paid" in err


def test_smoke_budget_zero(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, err = run(capsys, tmp_path, "llm.roles.smoke.provider=mock", "llm.budget.max_calls=0")
    assert code == 2
    assert "budget" in err


def test_smoke_config_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, _, err = run(capsys, tmp_path, "llm.nonsense=1")
    assert code == 2
    assert "CONFIG ERROR" in err


def test_smoke_replay_mode(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert run(capsys, tmp_path, "llm.roles.smoke.provider=mock")[0] == 0
    code, out, _ = run(capsys, tmp_path, "llm.roles.smoke.provider=mock", "llm.cache.mode=replay")
    assert code == 0
    assert '"calls": 0' in out


def test_python_dash_m_smoke(tmp_path: Path) -> None:
    """The Phase 0 done-criterion, run exactly as a user would: `python -m ragrt.llm.smoke`."""
    import os
    import subprocess
    import sys

    from tests.conftest import REPO_ROOT

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ragrt.llm.smoke",
            "--set",
            "llm.roles.smoke.provider=mock",
            "--set",
            f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "RAGRT_NO_DOTENV": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SMOKE OK" in proc.stdout


@pytest.mark.parametrize("bad", ["logging.file=", "llm.cache.path=.", "llm=x"])
def test_smoke_bad_paths_are_config_errors(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, bad: str
) -> None:
    code = smoke.main(["--set", "llm.roles.smoke.provider=mock", "--set", bad])
    assert code == 2
    assert "CONFIG ERROR" in capsys.readouterr().err


def test_smoke_unopenable_cache_is_config_error(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    (tmp_path / "isdir").mkdir()
    code = smoke.main(
        ["--set", "llm.roles.smoke.provider=mock",
         "--set", f"llm.cache.path={(tmp_path / 'isdir').as_posix()}"]
    )  # fmt: skip
    assert code == 2
    assert "cannot open response cache" in capsys.readouterr().err
