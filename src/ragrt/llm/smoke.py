"""Smoke test: get one reply from the configured model, then prove the cache works.

    uv run python -m ragrt.llm.smoke                       # role 'smoke' (local llama-server)
    uv run python -m ragrt.llm.smoke --set llm.roles.smoke.provider=mock
    uv run python -m ragrt.llm.smoke --role judge

Exit codes: 0 ok | 1 provider unreachable / bad reply | 2 config, guard or budget error.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from ragrt.config import load_config
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.llm.errors import (
    BudgetExceededError,
    CacheMissError,
    LLMError,
    PaidProviderBlockedError,
    ProviderConfigError,
)
from ragrt.log import setup_logging
from ragrt.runinfo import collect_run_info
from ragrt.seeding import set_global_seed

DEFAULT_PROMPT = "In one short sentence: what does the abbreviation RAG stand for in AI?"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragrt-smoke", description=__doc__.split("\n")[0])
    p.add_argument("--config", action="append", default=[], help="extra YAML config (repeatable)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override")
    p.add_argument("--role", default="smoke", help="LLM role to test (default: smoke)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Model output can contain any Unicode; never crash on a cp1252 Windows pipe.
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")
    try:
        cfg = load_config(args.config, args.set)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        setup_logging(
            cfg.logging.level, cfg.resolve_path(cfg.logging.file) if cfg.logging.file else None
        )
        hub = LLMHub(cfg)
    except (OSError, LLMError) as exc:  # unwritable log file, unopenable cache, ...
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    set_global_seed(cfg.project.seed)

    mode = cfg.llm.cache.mode
    with hub:
        try:
            client = hub.client(args.role)
            print(f"role      : {args.role}")
            print(f"provider  : {client.provider.name} ({client.provider.config.cost_tier})")
            print(f"model     : {client.model}")
            print(f"cache     : {mode}")
            # First call always goes to the model (unless replaying) so the
            # smoke test really proves the server answers.
            first = client.chat(args.prompt, refresh_cache=mode != "replay")
            second = client.chat(args.prompt) if mode == "readwrite" else None
        except (
            PaidProviderBlockedError,
            ProviderConfigError,
            BudgetExceededError,
            CacheMissError,
            ConfigError,
        ) as exc:
            print(f"BLOCKED: {exc}", file=sys.stderr)
            return 2
        except LLMError as exc:
            print(f"FAILED: {exc}", file=sys.stderr)
            return 1

        print(f"reply     : {first.text.strip()!r}")
        print(
            f"latency   : {first.latency_s:.2f}s   tokens: {first.usage.prompt_tokens} prompt + "
            f"{first.usage.completion_tokens} completion   finish: {first.finish_reason}"
        )
        print(f"server fp : {first.system_fingerprint}")
        if second is not None:
            status = "HIT (no extra call)" if second.cached else "MISS (unexpected)"
            print(f"re-ask    : cache {status}")
        print("budget    : " + json.dumps(hub.summary(), sort_keys=True))
        print("run info  : " + json.dumps(collect_run_info(cfg), sort_keys=True))

        if not first.text.strip():
            print("FAILED: the model returned an empty reply", file=sys.stderr)
            return 1
        if second is not None and not second.cached:
            print("FAILED: identical request was not served from cache", file=sys.stderr)
            return 1
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
