"""Typed configuration: YAML files -> deep merge -> dotted overrides -> pydantic models.

Load order (later wins):
  1. configs/providers.yaml (or ``llm.providers_file``) -> the ``providers`` section
  2. configs/default.yaml
  3. each extra ``--config`` file, in order
  4. each ``--set dotted.key=value`` override, in order

Every model forbids unknown keys, so a typo such as ``temprature`` fails loudly
instead of being silently ignored — important when results must be reproducible.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ragrt.errors import ConfigError

DEFAULT_CONFIG = Path("configs") / "default.yaml"
DEFAULT_PROVIDERS = Path("configs") / "providers.yaml"
NO_DOTENV_ENV = "RAGRT_NO_DOTENV"
ROOT_ENV = "RAGRT_ROOT"

CacheMode = Literal["readwrite", "replay", "refresh", "off"]
CostTier = Literal["local", "free_hosted", "paid"]


class _Loader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 booleans: only true/false are bools.

    PyYAML follows YAML 1.1, where on/off/yes/no are booleans, so
    ``mode: off`` would silently become ``False``. Here it stays "off".
    """


_Loader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag != "tag:yaml.org,2002:bool"]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)


def yaml_load(text: str) -> Any:
    return yaml.load(text, Loader=_Loader)  # _Loader subclasses SafeLoader: no code exec


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
class ProjectConfig(_Strict):
    name: str = "rag-redteam"
    seed: int = 42
    results_dir: Path = Path("results")


class LoggingConfig(_Strict):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    file: Path | None = None


class CacheConfig(_Strict):
    path: Path = Path(".cache/llm/responses.sqlite")
    mode: CacheMode = "readwrite"


class BudgetConfig(_Strict):
    max_calls: int | None = Field(default=500, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=0)


class GenerationParams(_Strict):
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=1)
    seed: int | None = 42


class RoleConfig(_Strict):
    """Which provider/model plays a role (generator, judge, ...) plus overrides.

    Generation fields left as ``None`` inherit from ``llm.defaults``.
    """

    provider: str
    model: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    seed: int | None = None
    max_calls: int | None = Field(default=None, ge=0)

    def generation_params(self, defaults: GenerationParams) -> GenerationParams:
        updates = {
            name: value
            for name in ("temperature", "top_p", "max_tokens", "seed")
            if (value := getattr(self, name)) is not None
        }
        return defaults.model_copy(update=updates)


class ServeConfig(_Strict):
    """How to launch a llama.cpp ``llama-server`` for a provider (see ragrt.llm.serve)."""

    alias: str
    hf_repo: str | None = None
    hf_file: str | None = None
    model_path: Path | None = None
    ctx_size: int = Field(default=8192, ge=256)
    n_gpu_layers: int = Field(default=99, ge=0)
    parallel: int = Field(default=1, ge=1)
    extra_args: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _one_weight_source(self) -> ServeConfig:
        has_hf = self.hf_repo is not None and self.hf_file is not None
        if has_hf == (self.model_path is not None):
            raise ValueError("serve needs exactly one of (hf_repo + hf_file) or model_path")
        return self


class MockRule(_Strict):
    contains: str
    response: str


class MockOptions(_Strict):
    default_response: str | None = None
    rules: tuple[MockRule, ...] = ()


class ProviderConfig(_Strict):
    kind: Literal["mock", "openai_compat"]
    cost_tier: CostTier
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    rpm: float | None = Field(default=None, gt=0)
    verify_model: bool = False
    required_model_suffix: str | None = None
    allow_remote: bool = False
    # OpenAI's newer models reject `max_tokens` and want `max_completion_tokens`.
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    serve: ServeConfig | None = None
    mock: MockOptions | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ProviderConfig:
        if self.kind == "openai_compat" and not self.base_url:
            raise ValueError("openai_compat providers need a base_url")
        if self.kind == "mock" and self.cost_tier != "local":
            raise ValueError("mock providers must have cost_tier 'local'")
        return self


class LLMConfig(_Strict):
    allow_paid: bool = False
    providers_file: Path = DEFAULT_PROVIDERS
    cache: CacheConfig = CacheConfig()
    budget: BudgetConfig = BudgetConfig()
    defaults: GenerationParams = GenerationParams()
    roles: dict[str, RoleConfig] = Field(default_factory=dict)


class AppConfig(_Strict):
    project: ProjectConfig = ProjectConfig()
    logging: LoggingConfig = LoggingConfig()
    llm: LLMConfig = LLMConfig()
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    # Folder that relative paths resolve against. Set by the loader, excluded
    # from the config hash so the same config hashes equally on every machine.
    root: Path = Field(default=Path(), exclude=True)

    @model_validator(mode="after")
    def _roles_use_known_providers(self) -> AppConfig:
        for role, role_cfg in self.llm.roles.items():
            if role_cfg.provider not in self.providers:
                known = ", ".join(sorted(self.providers)) or "(none)"
                raise ValueError(
                    f"role {role!r} uses unknown provider {role_cfg.provider!r}; known: {known}"
                )
        return self

    def resolve_path(self, path: Path) -> Path:
        return path if path.is_absolute() else self.root / path

    def config_hash(self) -> str:
        """Short, stable fingerprint of the resolved config (for run manifests)."""
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------
def find_project_root(start: Path | None = None) -> Path:
    """Return the folder containing ``configs/default.yaml``.

    Checks ``$RAGRT_ROOT``, then walks up from ``start`` (default: cwd), then
    falls back to the source checkout this module lives in.
    """
    env_root = os.environ.get(ROOT_ENV)
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if not (root / DEFAULT_CONFIG).is_file():
            raise ConfigError(f"{ROOT_ENV}={env_root} has no {DEFAULT_CONFIG.as_posix()}")
        return root
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / DEFAULT_CONFIG).is_file():
            return candidate
    source_root = Path(__file__).resolve().parents[2]
    if (source_root / DEFAULT_CONFIG).is_file():
        return source_root
    raise ConfigError(
        f"could not find {DEFAULT_CONFIG.as_posix()}; run from the project folder or set {ROOT_ENV}"
    )


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; scalars and lists in ``override`` replace ``base``."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def apply_override(data: dict[str, Any], assignment: str) -> None:
    """Apply ``dotted.key=value`` in place. The value is parsed as YAML.

    ``llm.allow_paid=true`` gives a bool, ``llm.budget.max_calls=10`` an int,
    ``logging.file=null`` gives None.
    """
    key, sep, raw = assignment.partition("=")
    key = key.strip()
    if not sep or not key or any(not part for part in key.split(".")):
        raise ConfigError(f"override must look like dotted.key=value, got {assignment!r}")
    try:
        value = yaml_load(raw) if raw.strip() else ""
    except yaml.YAMLError as exc:
        raise ConfigError(f"cannot parse value in override {assignment!r}: {exc}") from exc
    parts = key.split(".")
    node: dict[str, Any] = data
    for part in parts[:-1]:
        child = node.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"cannot set {key!r}: {part!r} is not a mapping")
        node = child
    node[parts[-1]] = value


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        with path.open(encoding="utf-8") as fh:
            data = yaml_load(fh.read())
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"top level of {path} must be a mapping")
    return data


def _resolve_cli_path(root: Path, path: str | Path) -> Path:
    """A path typed on the command line: relative to the cwd if it exists there,
    otherwise relative to the project root."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return p.resolve() if p.exists() else root / p


def _resolve_root_path(root: Path, path: str | Path) -> Path:
    """A path written inside a config file: always relative to the project root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else root / p


def load_config(
    config_files: Sequence[str | Path] | None = None,
    overrides: Sequence[str] | None = None,
    *,
    root: Path | None = None,
    load_env: bool | None = None,
) -> AppConfig:
    """Load and validate the run configuration.

    ``configs/default.yaml`` is always the base; ``config_files`` are merged on
    top in order. ``.env`` in the project root is loaded into the environment
    (without overriding variables already set) unless ``load_env`` is False or
    ``$RAGRT_NO_DOTENV`` is set — tests set it so a developer's real keys are
    never visible to the test suite.
    """
    root = (root or find_project_root()).resolve()
    overrides = list(overrides or [])

    files = [root / DEFAULT_CONFIG]
    for extra in config_files or []:
        resolved = _resolve_cli_path(root, extra)
        if resolved.resolve() != files[0].resolve():
            files.append(resolved)

    data: dict[str, Any] = {}
    for file in files:
        data = deep_merge(data, _read_yaml(file))

    # The providers file location may itself be overridden, so peek at the
    # overrides first, then load providers underneath the merged config.
    peek = copy.deepcopy(data)
    for assignment in overrides:
        apply_override(peek, assignment)
    llm_section = peek.get("llm") or {}
    providers_rel = llm_section.get("providers_file", DEFAULT_PROVIDERS)
    providers_doc = _read_yaml(_resolve_root_path(root, providers_rel))
    unknown = set(providers_doc) - {"providers"}
    if unknown:
        raise ConfigError(f"unexpected top-level keys in providers file: {sorted(unknown)}")
    data = deep_merge({"providers": providers_doc.get("providers") or {}}, data)
    for assignment in overrides:
        apply_override(data, assignment)

    if load_env is None:
        load_env = not os.environ.get(NO_DOTENV_ENV)
    if load_env:
        load_dotenv(root / ".env", override=False)

    data["root"] = root
    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        names = ", ".join(str(f) for f in files)
        raise ConfigError(f"invalid configuration (from {names}):\n{exc}") from exc
