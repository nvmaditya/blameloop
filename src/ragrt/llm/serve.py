"""Launch a local llama.cpp ``llama-server`` exactly as configured in providers.yaml.

    uv run ragrt-serve llamacpp_generator            # foreground; Ctrl+C to stop
    uv run ragrt-serve llamacpp_judge --dry-run      # just print the command
    uv run ragrt-serve llamacpp_tiny -- --threads 8  # extra llama-server flags

One cross-platform Python launcher instead of separate .sh/.ps1 scripts, so the
Windows (CUDA) and macOS (Metal) machines start byte-identical configurations.
On first run llama-server downloads the pinned GGUF from Hugging Face into its
own cache (set LLAMA_CACHE to move it).
"""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlsplit

from ragrt.config import ProviderConfig, load_config
from ragrt.errors import ConfigError

BINARY_ENV = "LLAMA_SERVER_BIN"
INSTALL_HINT = f"""\
llama-server not found. Install llama.cpp:
  Windows : winget install llama.cpp
            (or a CUDA build from github.com/ggml-org/llama.cpp/releases)
  macOS   : brew install llama.cpp
or point {BINARY_ENV} at the binary."""


def build_command(
    name: str,
    config: ProviderConfig,
    *,
    binary: str = "llama-server",
    extra: Sequence[str] = (),
    root: Path | None = None,
) -> list[str]:
    """``root`` resolves a relative ``model_path`` (default: as given)."""
    serve = config.serve
    if serve is None:
        raise ConfigError(f"provider {name!r} has no 'serve' block; it is not a llama.cpp preset")
    url = urlsplit(config.base_url or "")
    host = url.hostname or "127.0.0.1"
    port = url.port  # validated: a provider with a serve block has an explicit port
    cmd = [binary]
    if serve.model_path is not None:
        model_path = serve.model_path.expanduser()
        if not model_path.is_absolute() and root is not None:
            model_path = root / model_path
        cmd += ["--model", str(model_path)]
    else:
        assert serve.hf_repo is not None and serve.hf_file is not None
        cmd += ["--hf-repo", serve.hf_repo, "--hf-file", serve.hf_file]
    cmd += [
        "--alias", serve.alias,
        "--host", host,
        "--port", str(port),
        "--ctx-size", str(serve.ctx_size),
        "--n-gpu-layers", str(serve.n_gpu_layers),
        "--parallel", str(serve.parallel),
    ]  # fmt: skip
    cmd += [*serve.extra_args, *extra]
    return cmd


def _display(cmd: Sequence[str]) -> str:
    return subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1 :]

    p = argparse.ArgumentParser(prog="ragrt-serve", description=__doc__.split("\n")[0])
    p.add_argument("provider", help="provider name from providers.yaml, e.g. llamacpp_generator")
    p.add_argument("--config", action="append", default=[])
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--binary", default=os.environ.get(BINARY_ENV, "llama-server"))
    p.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = p.parse_args(argv)

    try:
        cfg = load_config(args.config, args.set)
        if args.provider not in cfg.providers:
            raise ConfigError(f"unknown provider {args.provider!r}; known: {sorted(cfg.providers)}")
        cmd = build_command(
            args.provider,
            cfg.providers[args.provider],
            binary=args.binary,
            extra=extra,
            root=cfg.root,
        )
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    print("$ " + _display(cmd), flush=True)
    if args.dry_run:
        return 0
    exe = shutil.which(cmd[0])
    if exe is None:
        print(INSTALL_HINT, file=sys.stderr)
        return 127
    cmd[0] = exe
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
