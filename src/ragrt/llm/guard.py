"""Cost guard: the only place that decides whether a provider may be called.

Invariant: **any host that is not loopback, LAN, or a known free tier is
treated as paid.** This is an allowlist on purpose: a denylist of paid APIs can
never be complete.

Rules (checked before any network traffic):
  1. The host is taken from ``httpx.URL(base_url).raw_host``, i.e. exactly the
     IDNA-encoded name the transport will connect to (so look-alike Unicode dots
     cannot disguise a host).
  2. ``local``: loopback always (exactly ``localhost`` or a loopback IP). With
     ``allow_remote: true`` also LAN hosts: non-global IP literals (private,
     link-local, CGNAT/Tailscale 100.64/10), single-label names, or names ending
     in .local/.lan/.home.arpa/.internal. IPs are classified by the address the
     OS will actually connect to: legacy numeric forms (``134744072``,
     ``0x8080808``) and IPv4 wrapped in IPv6 (mapped, 6to4, Teredo, NAT64) are
     unwrapped first. A public host can never be ``local``.
  3. ``free_hosted``: the host must be in FREE_HOSTED_HOSTS, the URL must be
     https (the key must not travel in cleartext), and the key must be set.
  4. ``paid``: https, ``llm.allow_paid: true`` AND the API key.
  5. Model rules: on openrouter.ai only ``...:free`` models are allowed unless
     ``llm.allow_paid`` (no matter how the preset is written); on local servers
     Ollama ``-cloud`` models (relayed to ollama.com) count as paid.
     ``required_model_suffix`` in a preset can add a restriction, never lift one.

Caveat (also in README and .env.example): a "free" hosted key on an account
with billing enabled can still incur charges; no client can detect that.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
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
# Ollama "cloud" models are relayed by the local daemon to ollama.com.
LOCAL_PAID_MODEL = re.compile(r"[-:]cloud$")
# Legacy IPv4 spellings that the OS resolver accepts but `ipaddress` does not.
_NUMERIC_HOST = re.compile(r"^(?:0x[0-9a-f]*|[0-9]+)(?:\.(?:0x[0-9a-f]*|[0-9]+)){0,3}$")
_NAT64 = (ipaddress.ip_network("64:ff9b::/96"), ipaddress.ip_network("64:ff9b:1::/48"))

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address


def host_of(url: str) -> str:
    """The ASCII (IDNA-encoded) host httpx would connect to, lowercased.

    A trailing dot is kept: ``127.0.0.1.`` is a DNS name, not an IP literal.
    """
    try:
        raw = httpx.URL(url).raw_host
    except (httpx.InvalidURL, TypeError, ValueError):
        return ""
    try:
        return raw.decode("ascii").lower()
    except UnicodeDecodeError:
        return ""


def scheme_of(url: str) -> str:
    try:
        return httpx.URL(url).scheme
    except (httpx.InvalidURL, TypeError, ValueError):
        return ""


def ip_of(host: str) -> IPAddress | None:
    """The address the OS will connect to for an IP-literal host, else None."""
    try:
        ip: IPAddress = ipaddress.ip_address(host)
    except ValueError:
        if not _NUMERIC_HOST.match(host):
            return None
        try:  # e.g. 134744072, 0x8080808, 01002004010 -> 8.8.8.8
            return ipaddress.IPv4Address(socket.inet_aton(host))
        except OSError:
            return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        if ip.sixtofour is not None:
            return ip.sixtofour
        if ip.teredo is not None:
            return ip.teredo[1]
        if any(ip in net for net in _NAT64):
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip


def _matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def _matches_any(host: str, domains: Iterable[str]) -> bool:
    return any(_matches(host, d) for d in domains)


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    ip = ip_of(host)
    return ip is not None and ip.is_loopback


def is_lan(host: str) -> bool:
    """True for hosts that cannot be a public internet API."""
    ip = ip_of(host)
    if ip is None:
        if _NUMERIC_HOST.match(host) or host.endswith("."):
            return False  # numeric but unparseable, or a DNS name posing as an IP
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
    if tier != "local" and scheme_of(config.base_url or "") != "https":
        raise ProviderConfigError(
            f"provider {name!r} is a hosted API and must use https:// (the API key would "
            "otherwise travel in cleartext)"
        )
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
    if config.kind == "mock":
        return
    if config.allowed_models and model not in config.allowed_models:
        # Applies even with allow_paid: it is what stops an accidental Opus run.
        raise PaidProviderBlockedError(
            f"provider {name!r} only allows {list(config.allowed_models)} (got {model!r}); "
            "change allowed_models in providers.yaml to permit another model"
        )
    if allow_paid:
        return
    if config.cost_tier == "local" and LOCAL_PAID_MODEL.search(model):
        raise PaidProviderBlockedError(
            f"provider {name!r}: {model!r} looks like an Ollama cloud model, which the local "
            "daemon relays to ollama.com; set llm.allow_paid to use it"
        )
    for suffix in required_model_suffixes(config):
        if not model.endswith(suffix):
            raise PaidProviderBlockedError(
                f"provider {name!r} only allows models ending in {suffix!r} without "
                f"llm.allow_paid (got {model!r})"
            )
