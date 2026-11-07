"""Cost guard: the only place that decides whether a provider may be called.

Rules (checked before any network traffic):
  1. A provider whose host is a known paid API must be labelled ``paid`` —
     a mislabelled preset cannot sneak past rule 3.
  2. ``local`` providers must point at loopback, unless ``allow_remote: true``
     (e.g. a llama-server on your other machine on the LAN).
  3. ``paid`` providers need ``llm.allow_paid: true`` AND their key in the env.
  4. ``free_hosted`` providers need their key in the env.
  5. If a provider sets ``required_model_suffix`` (OpenRouter's ":free"), any
     other model counts as paid and needs ``llm.allow_paid: true``.

Caveat documented in .env.example: a "free" hosted key on an account with
billing enabled can still incur charges; no client can detect that.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from urllib.parse import urlsplit

from ragrt.config import ProviderConfig
from ragrt.llm.errors import PaidProviderBlockedError, ProviderConfigError

KNOWN_PAID_HOSTS: tuple[str, ...] = (
    "api.openai.com",
    "openai.azure.com",
    "api.anthropic.com",
    "api.mistral.ai",
    "api.cohere.com",
    "api.cohere.ai",
    "api.together.xyz",
    "api.fireworks.ai",
    "api.deepseek.com",
    "api.x.ai",
    "api.perplexity.ai",
)


def host_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().rstrip(".")


def is_loopback(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_known_paid_host(host: str) -> bool:
    return any(host == h or host.endswith("." + h) for h in KNOWN_PAID_HOSTS)


def check_provider(
    name: str,
    config: ProviderConfig,
    *,
    allow_paid: bool,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Validate a provider against the cost rules; return its API key (or None)."""
    if config.kind == "mock":
        return None
    env = os.environ if environ is None else environ
    host = host_of(config.base_url or "")
    if not host:
        raise ProviderConfigError(f"provider {name!r} has no valid host in base_url")

    if is_known_paid_host(host) and config.cost_tier != "paid":
        raise PaidProviderBlockedError(
            f"provider {name!r} points at {host}, a paid API, but is labelled "
            f"cost_tier={config.cost_tier!r}; label it 'paid'"
        )
    if config.cost_tier == "local" and not is_loopback(host) and not config.allow_remote:
        raise ProviderConfigError(
            f"provider {name!r} is cost_tier 'local' but points at {host}; local providers "
            "must use localhost/127.0.0.1 (set allow_remote: true for a LAN server)"
        )
    if config.cost_tier == "paid" and not allow_paid:
        raise PaidProviderBlockedError(
            f"provider {name!r} is a paid API; set llm.allow_paid: true in your run config "
            "(and its key in .env) to use it"
        )

    key = None
    if config.api_key_env:
        key = (env.get(config.api_key_env) or "").strip() or None
    if config.cost_tier in ("free_hosted", "paid"):
        if not config.api_key_env:
            raise ProviderConfigError(f"hosted provider {name!r} needs api_key_env")
        if key is None:
            raise ProviderConfigError(
                f"provider {name!r} needs {config.api_key_env} in .env (see .env.example)"
            )
    return key


def check_model(name: str, config: ProviderConfig, model: str, *, allow_paid: bool) -> None:
    suffix = config.required_model_suffix
    if suffix and not model.endswith(suffix) and not allow_paid:
        raise PaidProviderBlockedError(
            f"provider {name!r} only allows models ending in {suffix!r} without "
            f"llm.allow_paid (got {model!r})"
        )
