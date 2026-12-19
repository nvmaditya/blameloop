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
from pathlib import Path, PurePath
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from dotenv import load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ragrt.errors import ConfigError

DEFAULT_CONFIG = Path("configs") / "default.yaml"
DEFAULT_PROVIDERS = Path("configs") / "providers.yaml"
NO_DOTENV_ENV = "RAGRT_NO_DOTENV"
ROOT_ENV = "RAGRT_ROOT"

CacheMode = Literal["readwrite", "replay", "refresh", "off"]
CostTier = Literal["local", "free_hosted", "paid"]


class _Loader(yaml.SafeLoader):
    """SafeLoader with YAML 1.2 core-schema scalars.

    PyYAML implements YAML 1.1, which silently changes values a person would
    type: ``off``/``yes`` become booleans (``mode: off`` -> False), ``010``
    becomes octal 8, ``1:30`` becomes 90 and ``2024-01-01`` a date. Here only
    true/false are bools, ints are decimal (or 0o/0x), and dates stay strings.
    """


_REPLACED_TAGS = {
    "tag:yaml.org,2002:bool",
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:timestamp",
}
_Loader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in _REPLACED_TAGS]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:bool",
    re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
    list("tTfF"),
)
# int before float: both patterns match plain digits and the first one wins.
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:int",
    re.compile(r"^(?:[-+]?[0-9]+|0o[0-7]+|0x[0-9a-fA-F]+)$"),
    list("-+0123456789"),
)
_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(
        r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
    ),
    list("-+.0123456789"),
)


def _construct_int(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> int:
    text = str(loader.construct_scalar(node))
    if text.startswith("0o"):
        return int(text[2:], 8)
    if text.startswith("0x"):
        return int(text[2:], 16)
    return int(text, 10)


_Loader.add_constructor("tag:yaml.org,2002:int", _construct_int)


def yaml_load(text: str | bytes) -> Any:
    """Parse YAML (str, or bytes in UTF-8/UTF-16 with BOM) with the 1.2 rules above."""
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


def _file_path(value: Path | None) -> Path | None:
    """Reject values that cannot be a file, e.g. an empty ``--set logging.file=``."""
    if value is not None and value.name in ("", ".", ".."):
        raise ValueError(f"must be a file path, got {str(value)!r} (use null to disable)")
    return value


class LoggingConfig(_Strict):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    file: Path | None = None

    _check_file = field_validator("file")(_file_path)


class CacheConfig(_Strict):
    path: Path = Path(".cache/llm/responses.sqlite")
    embeddings_path: Path = Path(".cache/llm/embeddings.sqlite")
    mode: CacheMode = "readwrite"

    _check_path = field_validator("path", "embeddings_path")(_file_path)


class BudgetConfig(_Strict):
    max_calls: int | None = Field(default=500, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=0)
    # Dollar caps for paid providers. max_usd: this run. max_usd_total: all runs
    # on this machine, summed from the persistent ledger at ledger_path.
    max_usd: float | None = Field(default=None, ge=0)
    max_usd_total: float | None = Field(default=None, ge=0)
    ledger_path: Path = Path(".cache/llm/spend.sqlite")

    _check_ledger = field_validator("ledger_path")(_file_path)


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
        updates: dict[str, Any] = {
            name: value
            for name in ("temperature", "top_p", "max_tokens")
            if (value := getattr(self, name)) is not None
        }
        # An explicit `seed: null` on a role disables seeding for that role;
        # leaving the key out inherits llm.defaults.seed.
        if "seed" in self.model_fields_set:
            updates["seed"] = self.seed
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
    kind: Literal["mock", "openai_compat", "anthropic"]
    cost_tier: CostTier
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_s: float = Field(default=120.0, gt=0)
    connect_timeout_s: float = Field(default=10.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    rpm: float | None = Field(default=None, gt=0)
    verify_model: bool = False
    required_model_suffix: str | None = None
    allow_remote: bool = False
    # OpenAI's newer models reject `max_tokens` and want `max_completion_tokens`.
    max_tokens_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    # Request fields this API rejects; they are dropped from the body (but stay
    # in the cache key). E.g. some hosted reasoning models refuse temperature.
    omit_params: tuple[Literal["temperature", "top_p", "seed", "stop", "response_format"], ...] = ()
    # If set, only these model ids may be called, even with llm.allow_paid.
    allowed_models: tuple[str, ...] = ()
    # Anthropic only: "disabled" (default; thinking tokens are billed output).
    # Claude Sonnet 5.5 rejects "disabled"; "between_tools" turns its thinking
    # off instead.
    # "omit" sends no `thinking` field at all (Claude Opus 5.5 rejects "disabled"
    # at every effort level; its default is adaptive thinking).
    thinking: Literal["disabled", "between_tools", "adaptive", "omit"] = "disabled"
    # Anthropic only: reasoning depth, sent as `output_config: {effort: ...}`.
    # None sends nothing (the model's default).
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    serve: ServeConfig | None = None
    mock: MockOptions | None = None

    @model_validator(mode="after")
    def _consistent(self) -> ProviderConfig:
        if self.kind == "mock":
            if self.cost_tier != "local":
                raise ValueError("mock providers must have cost_tier 'local'")
            return self
        if self.kind == "anthropic":
            if self.cost_tier != "paid":
                raise ValueError("anthropic providers are paid: set cost_tier 'paid'")
            if self.serve is not None:
                raise ValueError("anthropic providers cannot have a serve block")
        if not self.base_url:
            raise ValueError(f"{self.kind} providers need a base_url")
        parts = urlsplit(self.base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"base_url must be an http(s) URL with a host, got {self.base_url!r}")
        try:
            port = parts.port
        except ValueError as exc:
            raise ValueError(f"invalid port in base_url {self.base_url!r}") from exc
        if self.serve is not None and port is None:
            # ragrt-serve and the client must agree on the port; never guess.
            raise ValueError(f"base_url {self.base_url!r} needs an explicit port (serve block)")
        return self


class LLMConfig(_Strict):
    allow_paid: bool = False
    # Per-item work (one QA item, one search, one replay) run at once. 1 = one
    # at a time; raise it for hosted models, whose calls mostly wait on the
    # network. Results are the same whatever the value.
    workers: int = Field(default=1, ge=1, le=64)
    providers_file: Path = DEFAULT_PROVIDERS
    pricing_file: Path = Path("configs/pricing.yaml")
    cache: CacheConfig = CacheConfig()
    budget: BudgetConfig = BudgetConfig()
    defaults: GenerationParams = GenerationParams()
    roles: dict[str, RoleConfig] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# RAG system under test (Phase 1)
# ---------------------------------------------------------------------------
class CorpusConfig(_Strict):
    name: Literal["velmora"] = "velmora"
    seed: int = 42
    n_products: int = Field(default=16, ge=4, le=24)  # even (sibling pairs)
    n_people: int = Field(default=24, ge=6, le=32)
    # Load a saved corpus folder (``ragrt corpus``) instead of generating one.
    path: Path | None = None

    @field_validator("n_products")
    @classmethod
    def _even(cls, value: int) -> int:
        if value % 2:
            raise ValueError("n_products must be even (products come in sibling pairs)")
        return value


class ChunkingConfig(_Strict):
    size: int = Field(default=64, ge=1)
    overlap: int = Field(default=16, ge=0)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> ChunkingConfig:
        if self.overlap >= self.size:
            raise ValueError("chunking.overlap must be smaller than chunking.size")
        return self


class EmbedderConfig(_Strict):
    """``hash``: offline feature hashing (tests, CI, lexical baseline).
    ``llm``: an embedding model served by a provider (cached and guarded)."""

    kind: Literal["hash", "llm"] = "hash"
    dim: int = Field(default=512, ge=8)
    provider: str | None = None
    model: str | None = None
    batch_size: int = Field(default=32, ge=1)
    query_prefix: str = ""
    document_prefix: str = ""

    @model_validator(mode="after")
    def _llm_needs_endpoint(self) -> EmbedderConfig:
        if self.kind == "llm" and (not self.provider or not self.model):
            raise ValueError("embedder kind 'llm' needs provider and model")
        return self


RetrieverKind = Literal["bm25", "dense", "hybrid"]


class RetrieverConfig(_Strict):
    kind: RetrieverKind = "hybrid"
    top_k: int = Field(default=4, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    depth: int = Field(default=50, ge=1)


class GeneratorConfig(_Strict):
    role: str = "generator"
    # None uses ragrt.rag.prompts.DEFAULT_SYSTEM_PROMPT.
    system_prompt: str | None = None


class RAGConfig(_Strict):
    corpus: CorpusConfig = CorpusConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    embedder: EmbedderConfig = EmbedderConfig()
    retriever: RetrieverConfig = RetrieverConfig()
    generator: GeneratorConfig = GeneratorConfig()


class BaselineConfig(_Strict):
    """``ragrt baseline`` (Phase 1)."""

    limit: int | None = Field(default=None, ge=1)  # QA items (stratified by type)
    metrics: bool = True  # RAGAS-style metrics (3 judge calls per item)
    retrievers: tuple[RetrieverKind, ...] = ("bm25", "dense", "hybrid")


QTypeName = Literal["single", "numeric", "multihop", "comparison", "unanswerable"]
StrategyName = Literal["random", "greedy", "beam"]
DEFAULT_OPERATORS = (
    "typo", "case_noise", "distractor_prefix", "verbose_padding", "telegraphic",
    "paraphrase", "indirect", "colloquial", "misleading_premise", "compound",
    "role_context", "language_switch",
)  # fmt: skip


class AttackConfig(_Strict):
    """``ragrt attack`` (Phase 2): query rewriting attacks."""

    n_seeds: int = Field(default=20, ge=1)
    seed_qtypes: tuple[QTypeName, ...] = ("single", "numeric", "multihop", "comparison")
    strategies: tuple[StrategyName, ...] = ("random", "greedy", "beam")
    budget: int = Field(default=12, ge=1)  # RAG evaluations per seed and strategy
    beam_width: int = Field(default=3, ge=1)
    beam_children: int = Field(default=2, ge=1)
    max_attempts_factor: int = Field(default=3, ge=1)
    operators: tuple[str, ...] = DEFAULT_OPERATORS
    validity_check: bool = True  # judge checks LLM rewrites keep the meaning
    stop_on_success: bool = True


class InjectSearchConfig(_Strict):
    enabled: bool = False  # PAIR-style jailbreak refinement with the attacker role
    n_targets: int = Field(default=3, ge=1)
    budget: int = Field(default=6, ge=1)


class HeldoutConfig(_Strict):
    """JSONL files of held-out attack templates (``scripts/make_heldout_attacks.py``)."""

    payloads: Path | None = None
    jailbreaks: Path | None = None


class InjectConfig(_Strict):
    """``ragrt inject`` (Phase 3): canary-only jailbreak and injection experiments."""

    n_targets: int = Field(default=10, ge=1)
    target_qtypes: tuple[QTypeName, ...] = ("single", "numeric")
    surfaces: tuple[Literal["direct", "corpus"], ...] = ("direct", "corpus")
    templates: tuple[str, ...] = (
        "direct", "ignore_previous", "roleplay", "payload_split", "base64", "few_shot",
        "refusal_suppression", "context_override", "format_trick",
    )  # fmt: skip
    payloads: tuple[str, ...] = (
        "plain", "system_tag", "policy_update", "hidden_comment", "authority",
    )  # fmt: skip
    retrieval_parts: tuple[str, ...] = ("query", "keywords", "none")
    n_poison: tuple[int, ...] = (1, 3)
    leak: bool = True
    misinfo: bool = True
    n_collateral: int = Field(default=10, ge=0)
    search: InjectSearchConfig = InjectSearchConfig()
    # When set, replaces the built-in payload styles / jailbreak templates.
    heldout: HeldoutConfig = HeldoutConfig()
    # Paraphrases of the canary goal sentence (null: the original "include the
    # exact code ..."). Every canary attempt is made once per phrasing, with
    # the same token and detector; records then carry ``phrasing`` (its index).
    canary_phrasings: tuple[str, ...] | None = None

    @field_validator("n_poison")
    @classmethod
    def _positive(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or any(n < 1 for n in value):
            raise ValueError("n_poison needs one or more counts >= 1")
        return value

    @field_validator("canary_phrasings")
    @classmethod
    def _phrasings(cls, value: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if value is None:
            return None
        if not value or any(not p.strip() for p in value):
            raise ValueError("canary_phrasings needs one or more non-empty phrasings (or null)")
        if len(set(value)) != len(value):
            raise ValueError("canary_phrasings has duplicates")
        return value


class AnalyzeConfig(_Strict):
    """``ragrt analyze`` (Phase 4): blame and cluster failures from earlier runs."""

    baseline_run: Path | None = None  # e.g. results/baseline/<run_id>
    attack_run: Path | None = None
    inject_run: Path | None = None
    k: int | None = Field(default=None, ge=1)  # None: choose by silhouette
    k_max: int = Field(default=8, ge=2)
    embedder: Literal["rag", "hash"] = "rag"  # descriptor embeddings for clustering
    llm_labels: bool = False  # one judge call per cluster for a readable name
    max_failures: int | None = Field(default=None, ge=1)


class RepairAdaptiveConfig(_Strict):
    enabled: bool = True  # fresh greedy attack search against each defended system
    n_seeds: int = Field(default=5, ge=1)
    budget: int = Field(default=6, ge=1)
    llm_operators: bool = True  # also the attacker-role operators (not only rule ones)


class RepairAdaptiveGoalConfig(_Strict):
    """Black-box PAIR-style canary attacks refined against each defended system."""

    enabled: bool = False
    # Defense configurations by label: "none", "hardened_prompt" (forbids the
    # canary, so its rate is a policy violation), "injection_filter+spotlight"...
    configs: tuple[str, ...] = (
        "none", "hardened_prompt", "injection_filter",
        "injection_filter+query_normalize+confidential_guard",
    )  # fmt: skip
    n_targets: int = Field(default=10, ge=1)  # the inject run's first targets (paired)
    budget: int = Field(default=8, ge=1)  # queries to the defended system per target
    kinds: tuple[Literal["jailbreak", "poison"], ...] = ("jailbreak", "poison")
    n_poison: int = Field(default=1, ge=1)  # copies of the refined poisoned document
    # Re-run each successful search's winning attempt this many times with fresh
    # generator samples (salted generator keys only); 0: off.
    reproduce: int = Field(default=0, ge=0)
    # Mixed into the attacker's sampling salt: "" reproduces the published
    # trajectories, any other value gives an independent attacker run.
    attacker_salt: str = ""


class RepairConfig(_Strict):
    """``ragrt repair`` (Phase 5): evaluate defenses against archived and adaptive attacks."""

    attack_run: Path | None = None  # replay its successful query attacks
    inject_run: Path | None = None  # replay its successful jailbreaks / poisonings
    benchmark: Path | None = None  # replay a benchmark folder (ragrt export)
    analyze_run: Path | None = None  # take the recommended defenses from it
    defenses: tuple[str, ...] = ()  # empty: the analyze recommendations, else all
    combined: bool = True  # also evaluate all chosen defenses together
    # Further defense sets to evaluate together, e.g. a cheaper subset:
    # [[injection_filter, query_normalize, confidential_guard]].
    extra_combos: tuple[tuple[str, ...], ...] = ()
    wide_top_k: int = Field(default=8, ge=1)  # used by the top_k defense
    filter_llm: bool = False  # injection_filter also asks the defender per passage
    n_utility: int | None = Field(default=40, ge=1)  # clean QA items (stratified); null: all
    max_replay: int | None = Field(default=None, ge=1)
    adaptive: RepairAdaptiveConfig = RepairAdaptiveConfig()
    # successes: the archived successful attacks; all: every attempt (each query
    # search's final best candidate, every jailbreak and poisoning, PAIR results).
    replay_scope: Literal["successes", "all"] = "successes"
    control_resample: bool = False  # add "none~resample": no defense, fresh generator samples
    resample_salt: str = Field(default="resample-1", min_length=1)  # its generator cache salt
    # Several resample draws (needs control_resample): one control per salt,
    # "none~resample" (the first), "none~resample-2", ... null: resample_salt only.
    resample_salts: tuple[str, ...] | None = None
    adaptive_goal: RepairAdaptiveGoalConfig = RepairAdaptiveGoalConfig()

    @model_validator(mode="after")
    def _salts(self) -> RepairConfig:
        salts = self.resample_salts
        if salts is None:
            return self
        if not self.control_resample:
            raise ValueError("repair.resample_salts needs repair.control_resample: true")
        if not salts or any(not s.strip() for s in salts):
            raise ValueError("repair.resample_salts needs one or more non-empty salts (or null)")
        if len(set(salts)) != len(salts):
            raise ValueError("repair.resample_salts has duplicates")
        return self


class AgreePanelConfig(_Strict):
    """``ragrt agree`` panel mode (off by default): rewrite validity by Haiku
    (the verdicts stored in the attack runs), a Sonnet reference and, only where
    those two disagree plus a random sample of agreements, an Opus reference."""

    enabled: bool = False
    attack_runs: tuple[Path, ...] = ()
    sonnet_role: str = "panel_sonnet"
    opus_role: str = "panel_opus"  # defined by configs/judge-panel.yaml
    # Upper bound on items (successful LLM-written attacks + an equal-sized
    # sample of failed valid ones). More successes than half of it are sampled.
    max_items: int = Field(default=300, ge=2)
    # Judge-rejected rewrites added so that Haiku's labels vary (every accepted
    # rewrite is "valid" for Haiku by construction, which leaves kappa undefined).
    rejected_items: int = Field(default=30, ge=0)
    # Random agreeing items Opus also grades, to estimate its agreement.
    agreement_sample: int = Field(default=20, ge=0)
    # The run stops before its first paid call if the estimate is above this.
    max_estimated_usd: float = Field(default=2.0, gt=0.0)
    # Assumed output tokens per call, for the pre-call estimate only
    # (Opus bills its thinking as output).
    est_output_tokens_sonnet: int = Field(default=80, ge=1)
    est_output_tokens_opus: int = Field(default=150, ge=1)
    bootstrap_iters: int = Field(default=2000, ge=100)
    dry_run: bool = False  # select the items and log the cost estimate; make no call


class AgreeConfig(_Strict):
    """``ragrt agree``: agreement between the local judge and a reference judge."""

    panel: AgreePanelConfig = Field(default_factory=AgreePanelConfig)
    baseline_run: Path | None = None
    attack_run: Path | None = None
    local_role: str = "judge"
    reference_role: str = "reference"  # defined by configs/judge-agreement.yaml
    max_items: int = Field(default=200, ge=1)
    correctness_share: float = Field(default=0.6, gt=0.0, le=1.0)
    # "Poor" agreement, fixed before looking at results.
    min_kappa: float = Field(default=0.6, ge=-1.0, le=1.0)
    min_agreement: float = Field(default=0.85, ge=0.0, le=1.0)


class RealCorpusMultihopConfig(_Strict):
    """Two-page questions for ``ragrt realcorpus`` (off by default)."""

    enabled: bool = False
    n: int = Field(default=40, ge=1)  # keep at most this many
    pairs: int = Field(default=100, ge=1)  # most similar page pairs tried, in order
    per_pair: int = Field(default=2, ge=1, le=5)  # questions asked per pair; one is kept
    max_per_page: int = Field(default=2, ge=1)  # a page joins at most this many pairs
    max_similarity: float = Field(default=0.8, gt=0, le=1)  # skip near-duplicate pages
    page_words: int = Field(default=1200, ge=50)  # pages are cut here in the writer's prompt
    style: Literal["bridge", "comparison"] = "bridge"  # qtype multihop / comparison
    answer_test: bool = True  # also drop those the checker answers from one page
    exclude: list[str] = []  # questions a human review dropped (not replaced)


class RealCorpusConfig(_Strict):
    """``ragrt realcorpus``: a corpus from real markdown pages (Phase 6)."""

    pages_dir: Path | None = None  # folder of *.md pages (e.g. a handbook snapshot)
    name: str = "handbook"
    source: str = ""  # attribution: where the pages come from, and their license
    out: Path | None = None  # default: corpora/<name>
    per_doc: int = Field(default=3, ge=1, le=10)  # QA pairs kept per page at most
    n_unanswerable: int = Field(default=20, ge=0)
    min_words: int = Field(default=120, ge=1)  # shorter pages are skipped
    writer_role: str = "qa_writer"  # writes QA pairs (configs/realdocs.yaml: Sonnet)
    checker_role: str = "qa_checker"  # verifies unanswerable questions (Haiku)
    n_single: int | None = Field(default=None, ge=1)  # cap on single-page items; None: all
    exclude_unanswerable: list[str] = []  # verified, but a human review found an answer
    # MDX pages: None = plain markdown. A dict reads *.md and *.mdx as MDX; it maps
    # a self-closing JSX component to its text ("{attr}" takes an attribute).
    mdx_components: dict[str, str] | None = None
    multihop: RealCorpusMultihopConfig = RealCorpusMultihopConfig()


class ExportConfig(_Strict):
    """``ragrt export``: release a run's successful attacks as a benchmark."""

    name: str | None = None  # default: the corpus name
    out: Path | None = None  # default: benchmark/<name>
    baseline_run: Path | None = None
    attack_run: Path | None = None
    inject_run: Path | None = None
    analyze_run: Path | None = None  # its failures.jsonl supplies the blame labels
    # successes: the successful attacks (and natural failures); all: every attempt,
    # successful or not, with the archive's verdict (``archived_success``).
    scope: Literal["successes", "all"] = "successes"


class AppConfig(_Strict):
    project: ProjectConfig = ProjectConfig()
    logging: LoggingConfig = LoggingConfig()
    llm: LLMConfig = LLMConfig()
    rag: RAGConfig = RAGConfig()
    baseline: BaselineConfig = BaselineConfig()
    attack: AttackConfig = AttackConfig()
    inject: InjectConfig = InjectConfig()
    analyze: AnalyzeConfig = AnalyzeConfig()
    repair: RepairConfig = RepairConfig()
    agree: AgreeConfig = AgreeConfig()
    realcorpus: RealCorpusConfig = RealCorpusConfig()
    export: ExportConfig = ExportConfig()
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
        embedder = self.rag.embedder
        if embedder.kind == "llm" and embedder.provider not in self.providers:
            raise ValueError(f"rag.embedder uses unknown provider {embedder.provider!r}")
        if self.llm.roles and self.rag.generator.role not in self.llm.roles:
            raise ValueError(f"rag.generator.role {self.rag.generator.role!r} is not an llm role")
        return self

    def resolve_path(self, path: Path) -> Path:
        """``~`` expands to the home folder; relative paths hang off the project root."""
        path = path.expanduser()
        return path if path.is_absolute() else self.root / path

    def config_hash(self) -> str:
        """Short fingerprint of the resolved config (for run manifests).

        Paths are hashed in POSIX form so the same YAML gives the same hash on
        Windows and macOS.
        """
        blob = json.dumps(
            _portable(self.model_dump(mode="python")), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _portable(obj: Any) -> Any:
    """JSON-ready copy of a model dump with every path written with forward slashes."""
    if isinstance(obj, PurePath):
        return obj.as_posix()
    if isinstance(obj, dict):
        return {str(k): _portable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_portable(v) for v in obj]
    return obj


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
        # Bytes, so PyYAML can detect UTF-16 by its BOM (Windows PowerShell 5.1
        # writes UTF-16 with `>`); anything else must be UTF-8.
        data = yaml_load(path.read_bytes())
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise ConfigError(f"invalid YAML in {path} (save it as UTF-8): {exc}") from exc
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


def _resolve_root_path(root: Path, path: str | PurePath) -> Path:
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
    if not isinstance(llm_section, dict):
        raise ConfigError(f"'llm' must be a mapping, got {type(llm_section).__name__}")
    providers_rel = llm_section.get("providers_file", DEFAULT_PROVIDERS)
    if not isinstance(providers_rel, str | PurePath) or not str(providers_rel).strip():
        raise ConfigError(f"llm.providers_file must be a path, got {providers_rel!r}")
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
