from __future__ import annotations

from pathlib import Path

import pytest

from ragrt.config import ProviderConfig, ServeConfig
from ragrt.errors import ConfigError
from ragrt.llm import serve
from tests.conftest import REPO_ROOT


def test_command_for_shipped_generator_preset() -> None:
    from ragrt.config import load_config

    cfg = load_config(root=REPO_ROOT)
    cmd = serve.build_command("llamacpp_generator", cfg.providers["llamacpp_generator"])
    assert cmd[0] == "llama-server"
    joined = " ".join(cmd)
    assert "--hf-repo bartowski/Llama-3.2-3B-Instruct-GGUF" in joined
    assert "--hf-file Llama-3.2-3B-Instruct-Q4_K_M.gguf" in joined
    assert "--alias llama-3.2-3b-instruct-q4_k_m" in joined
    assert "--host 127.0.0.1 --port 8080" in joined
    assert "--parallel 1" in joined


def test_command_with_local_model_path_and_extras() -> None:
    pcfg = ProviderConfig(
        kind="openai_compat",
        cost_tier="local",
        base_url="http://localhost:9000/v1",
        serve=ServeConfig(
            alias="x", model_path="/m/x.gguf", n_gpu_layers=0, extra_args=("--threads", "4")
        ),
    )
    cmd = serve.build_command("p", pcfg, binary="/bin/llama-server", extra=["--verbose"])
    assert cmd[:3] == ["/bin/llama-server", "--model", str(Path("/m/x.gguf"))]
    assert cmd[-3:] == ["--threads", "4", "--verbose"]
    assert "9000" in cmd and "localhost" in cmd


def test_provider_without_serve_block() -> None:
    pcfg = ProviderConfig(kind="openai_compat", cost_tier="local", base_url="http://127.0.0.1:1/v1")
    with pytest.raises(ConfigError, match="serve"):
        serve.build_command("lmstudio", pcfg)


def test_serve_config_needs_exactly_one_source() -> None:
    with pytest.raises(ValueError):
        ServeConfig(alias="a")
    with pytest.raises(ValueError):
        ServeConfig(alias="a", hf_repo="r", hf_file="f", model_path="/x")


def test_main_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert serve.main(["llamacpp_judge", "--dry-run", "--", "--threads", "2"]) == 0
    out = capsys.readouterr().out
    assert "Qwen3-4B-Instruct-2507-Q4_K_M.gguf" in out
    assert "--port 8081" in out and out.rstrip().endswith("--threads 2")


def test_main_unknown_provider(capsys: pytest.CaptureFixture[str]) -> None:
    assert serve.main(["nope", "--dry-run"]) == 2
    assert "unknown provider" in capsys.readouterr().err


def test_main_missing_binary(capsys: pytest.CaptureFixture[str]) -> None:
    code = serve.main(["llamacpp_tiny", "--binary", "definitely-not-a-real-binary-xyz"])
    assert code == 127
    assert "brew install llama.cpp" in capsys.readouterr().err


def test_relative_model_path_resolves_against_project_root(tmp_path: Path) -> None:
    """Review finding path-1: works from any working directory."""
    pcfg = ProviderConfig(
        kind="openai_compat",
        cost_tier="local",
        base_url="http://127.0.0.1:8090/v1",
        serve=ServeConfig(alias="x", model_path="models/x.gguf"),
    )
    cmd = serve.build_command("p", pcfg, root=tmp_path)
    assert cmd[cmd.index("--model") + 1] == str(tmp_path / "models" / "x.gguf")
