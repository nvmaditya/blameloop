"""Cost guard: the only place that decides whether a provider may be called.

Invariant: **any host that is not loopback, LAN, or a known free tier is
treated as paid.** This is an allowlist on purpose: a denylist of paid APIs can
never be complete.

Rules (checked before any network traffic):
  1. The host is taken from ``httpx.URL(base_url).raw_host``, i.e. exactly the
     IDNA-encoded name the transport will connect to (so look-alike Unicode dots
     cannot disguise a host).
  2. ``local``: loopback always. With ``allow_remote: true`` also LAN hosts:
     non-global IP literals (private, link-local, CGNAT/Tailscale 100.64/10),
     single-label names, or names ending in .local/.lan/.home.arpa/.internal.
     A public host can never be ``local``.
  3. ``free_hosted``: the host must be in FREE_HOSTED_HOSTS and the API key
     must be in the environment.
  4. ``paid``: needs ``llm.allow_paid: true`` AND the API key.
  5. Model rules by host: on openrouter.ai only ``...:free`` models are allowed
     unless ``llm.allow_paid`` (no matter how the preset is written).
     ``required_model_suffix`` in a preset can add a restriction, never lift one.

Caveat (also in README and .env.example): a "free" hosted key on an account
with billing enabled can still incur charges; no client can detect that.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Iterable, Mapping

import httpx

from ragrt.config import ProviderConfig
from ragrt.llm.errors import PaidProviderBlockedError, ProviderConfigError

FREE_HOSTED_HOSTS: tuple[str, ...] = (
    "api.groq.com",
    "generativelanguage.googleapis.com",
    "openrouter.ai",
)
HOST_MODEL_SUFFIX: dict[str, str] = {"openrouter.ai": ":free"}
LAN_SUFFIXES: tuple[str, ...] = (".local", ".lan", ".home.arpa", ".internal")


def host_of(url: str) -> str:
    """The ASCII (IDNA-encoded) host httpx would connect to, lowercased."""
    try:
        raw = httpx.URL(url).raw_host
    except (httpx.InvalidURL, TypeError, ValueError):
        return ""
    try:
        return raw.decode("ascii").lower().rstrip(".")
    except UnicodeDecodeError:
        return ""


def _matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _matches_any(host: str, domains: Iterable[str]) -> bool:
    return any(_matches(host, d) for d in domains)


def is_loopback(host: str) -> bool:
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_lan(host: str) -> bool:
    """True for hosts that cannot be a public internet API."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return bool(host) and ("." not in host or host.endswith(LAN_SUFFIXES))
    return not (ip.is_global or ip.is_unspecified or ip.is_multicast)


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

    tier = config.cost_tier
    if tier == "local" and not is_loopback(host):
        if not config.allow_remote:
            raise ProviderConfigError(
                f"provider {name!r} is cost_tier 'local' but points at {host}; local "
                "providers must use localhost/127.0.0.1 (set allow_remote: true for a LAN server)"
            )
        if not is_lan(host):
            raise PaidProviderBlockedError(
                f"provider {name!r} is cost_tier 'local' but {host} is a public host; "
                "allow_remote only permits LAN hosts (private IPs, *.local, *.lan, ...). "
                "Hosted APIs must be labelled 'free_hosted' or 'paid'."
            )
    elif tier == "free_hosted" and not _matches_any(host, FREE_HOSTED_HOSTS):
        raise PaidProviderBlockedError(
            f"provider {name!r} is labelled 'free_hosted' but {host} is not a known free-tier "
            f"host ({', '.join(FREE_HOSTED_HOSTS)}); label it 'paid' (or 'local' for your own "
            "server)"
        )
    elif tier == "paid" and not allow_paid:
        raise PaidProviderBlockedError(
            f"provider {name!r} is a paid API; set llm.allow_paid: true in your run config "
            "(and its key in .env) to use it"
        )

    key = None
    if config.api_key_env:
        key = (env.get(config.api_key_env) or "").strip() or None
    if tier in ("free_hosted", "paid"):
        if not config.api_key_env:
            raise ProviderConfigError(f"hosted provider {name!r} needs api_key_env")
        if key is None:
            raise ProviderConfigError(
                f"provider {name!r} needs {config.api_key_env} in .env (see .env.example)"
            )
    return key


def required_model_suffixes(config: ProviderConfig) -> list[str]:
    host = host_of(config.base_url or "")
    suffixes = [s for domain, s in HOST_MODEL_SUFFIX.items() if host and _matches(host, domain)]
    if config.required_model_suffix:
        suffixes.append(config.required_model_suffix)
    return suffixes


def check_model(name: str, config: ProviderConfig, model: str, *, allow_paid: bool) -> None:
    if allow_paid or config.kind == "mock":
        return
    for suffix in required_model_suffixes(config):
        if not model.endswith(suffix):
            raise PaidProviderBlockedError(
                f"provider {name!r} only allows models ending in {suffix!r} without "
                f"llm.allow_paid (got {model!r})"
            )
