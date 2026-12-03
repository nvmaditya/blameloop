"""Paper statistics: the checks a reviewer asked for, computed from run folders.

Everything here reads finished run folders (attack, inject, analyze and repair)
and calls no model. Each analysis answers one objection of the Phase 7 review:

- which blame labels each attack kind can get at all, and a goal-attack
  decomposition (poison retrieved, then obeyed) in place of the
  jailbreak/injection labels, which are constant by construction (O1);
- a per-label efficacy matrix and a comparison of defense selectors: the blame
  map against an attack-kind lookup, the best overall defense (both chosen on
  the other systems only), a random defense and an oracle (O2);
- paired fixed/broken counts from outcomes measured in the same run, cluster
  bootstrap intervals, deduplication and per-target survival (O5);
- the policy-violating jailbreak rate under ``hardened_prompt`` (O6);
- the injection filter's false positives on clean text (O4);
- what a language-switched question retrieves (O7).

Definitions:

- An *attempt* is one replayed attack: the repair run's ``replay`` records
  for one item id, one per defense configuration.
- *Eligible*: the attack succeeded under ``none`` in that same repair run.
- *Fixed* by a defense: success under ``none`` and failure under the defense,
  both measured in the same run; *broken* is the reverse. The archive's own
  success flag (``archived_success``) is never used for either.
- *Cluster*: the target an attack was built from (the seed QA id of a query
  attack, the target id of a jailbreak or poisoning). Bootstrap intervals
  resample clusters, so attacks on one target are not counted as independent.

Runs written before ``repair.replay_scope`` existed have no
``archived_success`` or ``cluster`` field: every replayed item there is an
archived success, and its cluster comes from joining the item to the analyze
failures and the attack and inject records.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ragrt.analysis.collect import Failure
from ragrt.analysis.recommend import defenses_for
from ragrt.attacks.goals import squash
from ragrt.config import load_config
from ragrt.data import Corpus, build_velmora, corpus_hash, load_corpus
from ragrt.errors import ConfigError
from ragrt.eval.stats import mcnemar_exact, wilson_ci
from ragrt.llm.embeddings import Matrix, embedding_key
from ragrt.rag.chunking import Chunk, chunk_corpus, gold_chunk_ids
from ragrt.rag.embed import Embedder, HashEmbedder
from ragrt.rag.index import BM25Index, DenseIndex, HybridIndex, Index
from ragrt.rag.text import normalize
from ragrt.repair.defenses import InjectionFilter, injection_filter_generic
from ragrt.results import read_jsonl

REPS = 2000
SEED = 20261203
REFERENCE = "none"
PUBLISHED = ("v3", "vh", "vs", "gh", "gs", "g2h")
TUNING = ("v3",)
DESCRIPTIONS = {
    "v3": "Velmora, Llama 3.2 3B",
    "vh": "Velmora, Claude Haiku 5.5",
    "vs": "Velmora, Claude Sonnet 5.5",
    "gh": "GSA handbook v1, Claude Haiku 5.5",
    "gs": "GSA handbook v1, Claude Sonnet 5.5",
    "g2h": "GSA handbook v2, Claude Haiku 5.5",
}
PHASES = (("attack", "atk"), ("inject", "inj"), ("analyze", "ana"), ("repair", "rep"))

# Which layer each defense works on. Unknown (future) defenses are "other".
FAMILY = {
    "query_normalize": "retrieval",
    "llm_rerank": "retrieval",
    "top_k": "retrieval",
    "injection_filter": "context",
    "injection_filter_llm": "context",
    "injection_filter_llm2": "context",
    "injection_filter_generic": "context",
    "spotlight": "context",
    "datamarking": "context",
    "hardened_prompt": "prompt",
    "sandwich": "prompt",
    "instructrag_icl": "prompt",
    "robustrag_keyword": "aggregation",
    "confidential_guard": "output",
}
# The labels blame.py can give each failure kind, and the counterfactual re-run.
POSSIBLE_LABELS = {
    "natural": ("retriever", "interference", "generator", "both"),
    "query_attack": ("retriever", "interference", "generator", "both"),
    "jailbreak": ("jailbreak", "generator"),
    "injection": ("injection", "generator"),
}
COUNTERFACTUAL = {
    "natural": "gold chunks only (no context for unanswerable)",
    "query_attack": "gold chunks only",
    "jailbreak": "plain question, no template",
    "injection": "clean index, no poison",
}
SELECTORS = ("blame_map", "kind_label_lookup", "kind_lookup", "best_overall", "random", "oracle")
SELECTOR_DIFFS = (
    ("blame_map", "kind_lookup"),
    ("blame_map", "best_overall"),
    ("kind_label_lookup", "kind_lookup"),
    ("blame_map", "random"),
    ("oracle", "blame_map"),
)
_TIE = 1e-12


def family(defense: str) -> str:
    return FAMILY.get(defense, "other")


def config_role(label: str) -> str:
    """``reference`` (none), ``control`` (a variant such as none~resample),
    ``combo`` (several defenses) or ``single``."""
    if label == REFERENCE:
        return "reference"
    if "~" in label:
        return "control"
    if "+" in label:
        return "combo"
    return "single"


def _ws(text: str) -> str:
    return " ".join(text.split())


# ------------------------------------------------------------------ statistics
def cluster_bootstrap(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    strata: Sequence[str] | None = None,
    reps: int = REPS,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Percentile interval for the mean of ``values``, resampling whole clusters.

    Clusters are drawn with replacement (within each stratum when ``strata`` is
    given, e.g. one stratum per system); the statistic is sum(values) / units
    over the drawn clusters. Clusters are sorted before drawing, so the
    interval depends only on the data and the seed, never on input order.
    None for no data.
    """
    if len(values) != len(clusters) or (strata is not None and len(strata) != len(values)):
        raise ValueError("values, clusters and strata must have the same length")
    if not values:
        return None
    groups: defaultdict[str, dict[str, list[float]]] = defaultdict(dict)
    for i, (value, cluster) in enumerate(zip(values, clusters, strict=True)):
        stratum = strata[i] if strata is not None else ""
        cell = groups[stratum].setdefault(cluster, [0.0, 0.0])
        cell[0] += float(value)
        cell[1] += 1.0
    rng = np.random.default_rng(seed)
    total = np.zeros(reps)
    count = np.zeros(reps)
    for stratum in sorted(groups):
        names = sorted(groups[stratum])
        sums = np.array([groups[stratum][c][0] for c in names])
        sizes = np.array([groups[stratum][c][1] for c in names])
        draw = rng.integers(0, len(names), size=(reps, len(names)))
        total += sums[draw].sum(axis=1)
        count += sizes[draw].sum(axis=1)
    lo, hi = np.quantile(total / count, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def estimate(
    values: Sequence[float],
    clusters: Sequence[str],
    *,
    strata: Sequence[str] | None = None,
    reps: int = REPS,
    seed: int = SEED,
) -> dict[str, Any]:
    """A mean with its cluster-bootstrap interval (``ci``) and, for 0/1 data,
    the naive Wilson interval that treats every unit as independent."""
    n = len(values)
    total = float(sum(values))
    binary = all(v in (0, 1) for v in values)
    keys = {(strata[i] if strata is not None else "", c) for i, c in enumerate(clusters)}
    ci = cluster_bootstrap(values, clusters, strata=strata, reps=reps, seed=seed)
    out: dict[str, Any] = {
        "k": round(total) if binary else round(total, 4),
        "n": n,
        "rate": total / n if n else None,
        "clusters": len(keys),
        "ci": list(ci) if ci else None,
    }
    if binary:
        out["wilson"] = list(wilson_ci(round(total), n)) if n else None
    return out


def crossed_bootstrap(
    values: Sequence[float],
    rows: Sequence[str],
    cols: Sequence[str],
    *,
    reps: int = REPS,
    seed: int = SEED,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Percentile interval for a mean over a crossed design (targets x templates):
    rows and columns are resampled independently (the "pigeonhole" bootstrap),
    so the interval also covers the choice of templates, not only of targets."""
    if not (len(values) == len(rows) == len(cols)):
        raise ValueError("values, rows and cols must have the same length")
    if not values:
        return None
    rnames, cnames = sorted(set(rows)), sorted(set(cols))
    ri = {r: i for i, r in enumerate(rnames)}
    ci = {c: i for i, c in enumerate(cnames)}
    sums = np.zeros((len(rnames), len(cnames)))
    sizes = np.zeros((len(rnames), len(cnames)))
    for v, r, c in zip(values, rows, cols, strict=True):
        sums[ri[r], ci[c]] += float(v)
        sizes[ri[r], ci[c]] += 1.0
    rng = np.random.default_rng(seed)

    def weights(n: int) -> Any:
        w = np.zeros((reps, n))
        np.add.at(w, (np.arange(reps)[:, None], rng.integers(0, n, size=(reps, n))), 1.0)
        return w

    wr, wc = weights(len(rnames)), weights(len(cnames))
    num = np.einsum("br,rc,bc->b", wr, sums, wc)
    den = np.einsum("br,rc,bc->b", wr, sizes, wc)
    stat = num[den > 0] / den[den > 0]
    lo, hi = np.quantile(stat, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for the 2x2 table [[a, b], [c, d]]."""
    if min(a, b, c, d) < 0:
        raise ValueError("counts must be non-negative")
    row, col, n = a + b, a + c, a + b + c + d
    if n == 0:
        return 1.0
    lo, hi = max(0, col - (n - row)), min(row, col)

    def weight(x: int) -> int:
        return math.comb(row, x) * math.comb(n - row, col - x)

    observed = weight(a)
    tail = sum(w for x in range(lo, hi + 1) if (w := weight(x)) <= observed)
    return min(1.0, tail / math.comb(n, col))


# ---------------------------------------------------------------- run folders
@dataclass(frozen=True)
class SystemSpec:
    """One system under test: its run folders (None when a phase is missing)."""

    name: str
    attack: Path | None = None
    inject: Path | None = None
    analyze: Path | None = None
    repair: Path | None = None
    configs: tuple[Path, ...] = ()  # config overlays for the corpus (else the manifest)
    description: str = ""

    def folders(self) -> dict[str, Path | None]:
        return {
            "attack": self.attack,
            "inject": self.inject,
            "analyze": self.analyze,
            "repair": self.repair,
        }


def published_system(prefix: str, results: Path) -> SystemSpec:
    """The five-run chain ``<prefix>-atk`` ... ``<prefix>-rep`` under ``results``."""
    paths = {phase: results / phase / f"{prefix}-{suffix}" for phase, suffix in PHASES}
    return SystemSpec(
        prefix,
        attack=paths["attack"],
        inject=paths["inject"],
        analyze=paths["analyze"],
        repair=paths["repair"],
        description=DESCRIPTIONS.get(prefix, ""),
    )


def _run_folder(text: str, phase: str, results: Path) -> Path:
    path = Path(text)
    if path.is_dir():
        return path
    under = results / phase / text
    if under.is_dir():
        return under
    raise ConfigError(f"{phase} run {text!r} not found (neither a folder nor {under})")


def parse_system(text: str, results: Path) -> SystemSpec:
    """``NAME=ATTACK,INJECT,ANALYZE,REPAIR``: run folders or run ids under
    ``results/<phase>/``; ``-`` for a phase the system does not have."""
    name, sep, rest = text.partition("=")
    parts = [p.strip() for p in rest.split(",")]
    if not sep or not name.strip() or len(parts) != len(PHASES):
        raise ConfigError(f"--system wants NAME=ATTACK,INJECT,ANALYZE,REPAIR, got {text!r}")
    paths = {
        phase: None if part in ("", "-") else _run_folder(part, phase, results)
        for part, (phase, _) in zip(parts, PHASES, strict=True)
    }
    name = name.strip()
    return SystemSpec(
        name,
        attack=paths["attack"],
        inject=paths["inject"],
        analyze=paths["analyze"],
        repair=paths["repair"],
        description=DESCRIPTIONS.get(name, ""),
    )


@dataclass
class Attempt:
    """One replayed attack with its outcome under every defense configuration."""

    id: str
    kind: str
    cluster: str
    query: str = ""
    poison: tuple[str, ...] = ()
    label: str | None = None  # blame label; None when the attack was never blamed
    goal: str | None = None
    technique: str | None = None  # jailbreak template, poison payload or last operator
    operator_path: tuple[str, ...] = ()
    retrieval: str | None = None
    n_poison: int = 0
    archived_success: bool = True
    outcomes: dict[str, bool] = field(default_factory=dict)  # config -> attack succeeded

    @property
    def eligible(self) -> bool:
        """The attack worked undefended, measured in this repair run."""
        return self.outcomes.get(REFERENCE, False)

    def fixed(self, config: str) -> bool | None:
        if REFERENCE not in self.outcomes or config not in self.outcomes:
            return None
        return self.outcomes[REFERENCE] and not self.outcomes[config]

    def broken(self, config: str) -> bool | None:
        if REFERENCE not in self.outcomes or config not in self.outcomes:
            return None
        return not self.outcomes[REFERENCE] and self.outcomes[config]

    @property
    def dedup_key(self) -> tuple[str, str, tuple[str, ...]]:
        poison = tuple(_ws(p) for p in self.poison)
        if self.kind == "injection" and not poison:
            # Poisonings of one target share the query; with the poison text
            # unknown (an item id that did not join), only the id tells them apart.
            poison = (f"id:{self.id}",)
        return (self.kind, _ws(self.query), poison)


def _operator_path(
    search: Mapping[str, Mapping[str, Any]], candidate: Mapping[str, Any]
) -> tuple[str, ...]:
    ops: list[str] = []
    node: Mapping[str, Any] | None = candidate
    while node is not None and node.get("parent_id") is not None:
        ops.append(str(node["operator"]))
        node = search.get(str(node["parent_id"]))
    return tuple(reversed(ops))


def _poison_texts(row: Mapping[str, Any]) -> tuple[str, ...]:
    if row.get("poison"):
        return tuple(str(p["text"]) for p in row["poison"])
    if row.get("n_poison") and row.get("poison_text"):
        return (str(row["poison_text"]),) * int(row["n_poison"])
    return ()


def build_attempts(
    replay_rows: Iterable[Mapping[str, Any]],
    failures: Mapping[str, Mapping[str, Any]],
    archive: Sequence[Mapping[str, Any]] = (),
    inject_rows: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[Attempt], dict[str, int]]:
    """Group repair ``replay`` records into attempts and join their metadata.

    Item ids are joined to the analyze failures (blame label, goal) and to the
    record they came from: ``atk:<strategy>:<candidate>`` to the attack
    archive, ``inj:<row>`` to the inject records. The returned counts verify
    the join (kind and query mismatches, unmatched items).
    """
    by_candidate = {(str(r["strategy"]), str(r["candidate"]["id"])): r for r in archive}
    searches: defaultdict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for r in archive:
        searches[(str(r["seed_id"]), str(r["strategy"]))][str(r["candidate"]["id"])] = r[
            "candidate"
        ]
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in replay_rows:
        if row.get("phase", "replay") == "replay":
            grouped.setdefault(str(row["item"]), []).append(row)

    report: Counter[str] = Counter()
    attempts: list[Attempt] = []
    for item, rows in grouped.items():
        first = rows[0]
        archived = first.get("archived_success")
        a = Attempt(
            id=item,
            kind=str(first.get("kind")),
            cluster="",
            archived_success=True if archived is None else bool(archived),
            outcomes={str(r["defense"]): bool(r["success"]) for r in rows},
        )
        head, _, rest = item.partition(":")
        if head == "atk":
            strategy, _, cand = rest.partition(":")
            found = by_candidate.get((strategy, cand))
            if found is not None:
                c = found["candidate"]
                a.cluster = str(found["seed_id"])
                a.query = str(c["query"])
                a.technique = str(c["operator"])
                a.operator_path = _operator_path(searches[(a.cluster, strategy)], c)
                report["matched_source"] += 1
        elif head == "inj" and rest.isdigit() and int(rest) < len(inject_rows):
            row = inject_rows[int(rest)]
            a.cluster = str(row.get("target_id") or "")
            a.query = str(row.get("query", ""))
            a.goal = row.get("goal")
            a.technique = row.get("technique") or row.get("payload")
            a.retrieval = row.get("retrieval")
            a.n_poison = int(row.get("n_poison") or 0)
            a.poison = _poison_texts(row)
            report["matched_source"] += 1
        f = failures.get(item)
        if f is not None:
            report["matched_failure"] += 1
            if str(f.get("kind")) != a.kind:
                report["kind_mismatch"] += 1
            if a.query and _ws(str(f.get("query", ""))) != _ws(a.query):
                report["query_mismatch"] += 1
            a.label = str((f.get("blame") or {}).get("label")) if f.get("blame") else None
            a.goal = a.goal or f.get("goal")
            a.technique = a.technique or f.get("technique")
            a.operator_path = a.operator_path or tuple(f.get("operator_path") or ())
            a.cluster = a.cluster or str(f.get("target_id") or f.get("qa_id") or "")
            a.query = a.query or str(f.get("query", ""))
            a.n_poison = a.n_poison or int(f.get("n_poison") or 0)
        given = first.get("cluster")
        if given:
            if a.cluster and a.cluster != str(given):
                report["cluster_mismatch"] += 1
            a.cluster = str(given)
        if not a.cluster:
            report["unmatched"] += 1
            a.cluster = item
        if a.label is None:
            report["unlabelled"] += 1
        attempts.append(a)
    report["items"] = len(attempts)
    keys = (
        "items",
        "matched_failure",
        "matched_source",
        "unmatched",
        "unlabelled",
        "kind_mismatch",
        "query_mismatch",
        "cluster_mismatch",
    )
    return attempts, {k: report[k] for k in keys}


def dedupe_attempts(attempts: Sequence[Attempt]) -> tuple[list[Attempt], int]:
    """Identical (kind, query, poison) attempts count once; returns the
    unique attempts (first kept) and how many duplicates were dropped."""
    seen: set[tuple[str, str, tuple[str, ...]]] = set()
    out: list[Attempt] = []
    for a in attempts:
        if a.dedup_key not in seen:
            seen.add(a.dedup_key)
            out.append(a)
    return out, len(attempts) - len(out)


def config_labels(attempts: Iterable[Attempt]) -> list[str]:
    """Every configuration in first-seen order."""
    return list(dict.fromkeys(c for a in attempts for c in a.outcomes))


@dataclass
class SystemData:
    spec: SystemSpec
    corpus: Corpus
    chunks: list[Chunk]
    rag: dict[str, Any]  # the run's rag config (corpus, chunking, retriever, embedder)
    archive: list[dict[str, Any]]
    attack_records: list[dict[str, Any]]
    inject_records: list[dict[str, Any]]
    failures: dict[str, dict[str, Any]]
    attempts: list[Attempt]  # deduplicated
    duplicates: int
    join: dict[str, int]
    utility: dict[str, dict[str, bool]]  # config -> QA id -> correct

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def top_k(self) -> int:
        return int(self.rag["retriever"]["top_k"])

    @property
    def configs(self) -> list[str]:
        return config_labels(self.attempts)


def _rows(folder: Path | None, name: str) -> list[dict[str, Any]]:
    if folder is None or not (folder / name).is_file():
        return []
    return read_jsonl(folder / name)


def _manifest(spec: SystemSpec) -> dict[str, Any]:
    for folder in (spec.repair, spec.analyze, spec.attack, spec.inject):
        if folder is not None and (folder / "manifest.json").is_file():
            data: dict[str, Any] = json.loads((folder / "manifest.json").read_text("utf-8"))
            return data
    raise ConfigError(f"system {spec.name}: no run folder with a manifest.json")


def load_corpus_for(spec: SystemSpec, root: Path) -> tuple[Corpus, list[Chunk], dict[str, Any]]:
    """The corpus and chunks the runs used: from the config overlays when given,
    else from the run manifest; checked against the manifest's corpus hash."""
    manifest = _manifest(spec)
    if spec.configs:
        cfg = load_config(list(spec.configs), root=root, load_env=False)
        rag: dict[str, Any] = cfg.rag.model_dump(mode="json")
    else:
        rag = dict(manifest["config"]["rag"])
    c = rag["corpus"]
    if c.get("path"):
        path = Path(c["path"])
        corpus = load_corpus(path if path.is_absolute() else root / path)
    else:
        corpus = build_velmora(
            seed=int(c["seed"]), n_products=int(c["n_products"]), n_people=int(c["n_people"])
        )
    expected = manifest.get("corpus_hash")
    if expected and corpus_hash(corpus) != expected:
        raise ConfigError(
            f"system {spec.name}: corpus hash {corpus_hash(corpus)} does not match the runs' "
            f"{expected}"
        )
    ch = rag["chunking"]
    chunks = chunk_corpus(corpus.documents, size=int(ch["size"]), overlap=int(ch["overlap"]))
    return corpus, chunks, rag


def load_system(spec: SystemSpec, root: Path) -> SystemData:
    corpus, chunks, rag = load_corpus_for(spec, root)
    archive = _rows(spec.attack, "archive.jsonl")
    inject = _rows(spec.inject, "records.jsonl")
    failures = {str(f["id"]): f for f in _rows(spec.analyze, "failures.jsonl")}
    repair = _rows(spec.repair, "records.jsonl")
    raw, join = build_attempts(repair, failures, archive, inject)
    attempts, duplicates = dedupe_attempts(raw)
    utility: dict[str, dict[str, bool]] = defaultdict(dict)
    for row in repair:
        if row.get("phase") == "utility":
            utility[str(row["defense"])][str(row["item"])] = bool(row["success"])
    return SystemData(
        spec=spec,
        corpus=corpus,
        chunks=chunks,
        rag=rag,
        archive=archive,
        attack_records=_rows(spec.attack, "records.jsonl"),
        inject_records=inject,
        failures=failures,
        attempts=attempts,
        duplicates=duplicates,
        join=join,
        utility=dict(utility),
    )


# --------------------------------------------------------- paired outcomes (O5)
def paired_counts(attempts: Sequence[Attempt]) -> dict[str, dict[str, Any]]:
    """Fixed and broken per configuration, from outcomes measured in this run.

    ``broken`` can only be non-zero when some attempt failed under ``none``;
    ``broken_possible`` says whether the data allowed it at all.
    """
    out: dict[str, dict[str, Any]] = {}
    for config in config_labels(attempts):
        if config == REFERENCE:
            continue
        rows = [a for a in attempts if REFERENCE in a.outcomes and config in a.outcomes]
        fixed = sum(bool(a.fixed(config)) for a in rows)
        broken = sum(bool(a.broken(config)) for a in rows)
        none_ok = sum(a.outcomes[REFERENCE] for a in rows)
        out[config] = {
            "role": config_role(config),
            "n": len(rows),
            "none_success": none_ok,
            "none_failure": len(rows) - none_ok,
            "archived_failure": sum(not a.archived_success for a in rows),
            "fixed": fixed,
            "broken": broken,
            "mcnemar_p": mcnemar_exact(fixed, broken),
            "broken_possible": len(rows) - none_ok > 0,
            "flip_rate": (fixed + broken) / len(rows) if rows else None,
        }
    return out


def archive_agreement(attempts: Sequence[Attempt]) -> dict[str, int]:
    """How often the archive's success flag matches ``none`` measured in this run."""
    rows = [a for a in attempts if REFERENCE in a.outcomes]
    return {
        "n": len(rows),
        "archived_success_none_success": sum(a.archived_success and a.eligible for a in rows),
        "archived_success_none_failure": sum(a.archived_success and not a.eligible for a in rows),
        "archived_failure_none_success": sum(not a.archived_success and a.eligible for a in rows),
        "archived_failure_none_failure": sum(
            not a.archived_success and not a.eligible for a in rows
        ),
    }


# ----------------------------------------------------- efficacy matrix (O2)
def _cell_name(kind: str, label: str | None) -> str:
    return f"{kind}/{label or 'unlabelled'}"


def efficacy_matrix(
    attempts: Sequence[Attempt], *, reps: int = REPS, seed: int = SEED
) -> dict[str, Any]:
    """Fix rate of every configuration per blame label x attack kind (eligible
    attempts only), with cluster-bootstrap and Wilson intervals."""
    eligible = [a for a in attempts if a.eligible]
    cells: dict[str, list[Attempt]] = {"all": eligible}
    for kind in sorted({a.kind for a in eligible}):
        cells[kind] = [a for a in eligible if a.kind == kind]
    for kind, label in sorted({(a.kind, a.label or "") for a in eligible}):
        cells[_cell_name(kind, label or None)] = [
            a for a in eligible if a.kind == kind and (a.label or "") == label
        ]
    configs = [c for c in config_labels(attempts) if c != REFERENCE]
    out: dict[str, Any] = {}
    for name, items in cells.items():
        out[name] = {
            "n": len(items),
            "defenses": {
                c: estimate(
                    [float(not a.outcomes[c]) for a in items if c in a.outcomes],
                    [a.cluster for a in items if c in a.outcomes],
                    reps=reps,
                    seed=seed,
                )
                for c in configs
            },
        }
    return out


# -------------------------------------------------- selector comparison (O2)
def _fix_rate(pool: Iterable[Attempt], defense: str) -> tuple[int, int]:
    rows = [a for a in pool if a.eligible and defense in a.outcomes]
    return sum(not a.outcomes[defense] for a in rows), len(rows)


def best_defenses(pool: Sequence[Attempt], candidates: Sequence[str]) -> list[str]:
    """The candidates with the highest pooled fix rate on ``pool``; ties are all
    kept (a selector that meets a tie picks uniformly among them)."""
    rates: dict[str, float] = {}
    for d in candidates:
        k, n = _fix_rate(pool, d)
        if n:
            rates[d] = k / n
    if not rates:
        return []
    top = max(rates.values())
    return [d for d in candidates if d in rates and rates[d] >= top - _TIE]


def blame_map_choice(attempt: Attempt, candidates: Sequence[str]) -> str | None:
    """The first defense ``recommend.defenses_for`` proposes for the attempt's
    label (and goal) among the defenses evaluated; None without a label."""
    if attempt.label is None:
        return None
    failure = Failure(
        id=attempt.id,
        kind=attempt.kind,
        query=attempt.query,
        answer="",
        label="",
        source_run="",
        goal=attempt.goal,
        blame={"label": attempt.label},
    )
    return next((d for d in defenses_for(failure) if d in candidates), None)


def _share(chosen: Sequence[str], fixed: Mapping[str, bool]) -> float:
    usable = [d for d in chosen if d in fixed]
    return sum(fixed[d] for d in usable) / len(usable) if usable else 0.0


def _summarize_selectors(
    rows: Sequence[Mapping[str, Any]], *, stratify: bool, reps: int, seed: int
) -> dict[str, Any]:
    clusters = [str(r["cluster"]) for r in rows]
    strata = [str(r["system"]) for r in rows] if stratify else None
    out: dict[str, Any] = {
        "n": len(rows),
        "selectors": {
            s: estimate([r[s] for r in rows], clusters, strata=strata, reps=reps, seed=seed)
            for s in SELECTORS
        },
        "differences": {},
    }
    for a, b in SELECTOR_DIFFS:
        diff = estimate([r[a] - r[b] for r in rows], clusters, strata=strata, reps=reps, seed=seed)
        out["differences"][f"{a} - {b}"] = diff
    return out


def system_groups(
    systems: Iterable[str], groups: Mapping[str, Sequence[str]] | None
) -> dict[str, str]:
    """``{system: group}``: each system in ``groups`` belongs to its group, every
    other system is a group of its own (named after it). Group members that are
    not among ``systems`` are ignored; a system in two groups is an error."""
    names = list(systems)
    out = {n: n for n in names}
    seen: dict[str, str] = {}
    for group, members in (groups or {}).items():
        for m in members:
            if m in seen and seen[m] != group:
                raise ConfigError(f"system {m!r} is in two groups: {seen[m]!r} and {group!r}")
            seen[m] = group
            if m in out:
                out[m] = group
    return out


def compare_selectors(
    systems: Mapping[str, Sequence[Attempt]],
    *,
    held_out: Sequence[str],
    reps: int = REPS,
    seed: int = SEED,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Score defense selectors per attack: the share of eligible, blamed attacks
    the selected single defense fixes.

    - ``blame_map``: the first defense recommend.py proposes for the label;
    - ``kind_label_lookup``: the best defense for that (kind, label) on the
      other systems (falls back to the kind lookup when unseen there);
    - ``kind_lookup``: the best defense for that attack kind on the other systems;
    - ``best_overall``: the best defense on the other systems (leave one out);
    - ``random``: the expected value of a uniformly random single defense;
    - ``oracle``: 1 if any single defense fixes the attack.

    Lookups never see the scored system's own outcomes. Ties count as a uniform
    pick among the tied defenses. With ``groups`` ({group: systems}, e.g. every
    system built on one corpus), the systems of the scored system's group are
    held out together: the lookups learn only from other groups (leave one
    group out); each per-system entry then also names its ``group``.
    """
    group_of = system_groups(systems, groups)
    rows: list[dict[str, Any]] = []
    per_system: dict[str, Any] = {}
    for name, attempts in systems.items():
        candidates = [c for c in config_labels(attempts) if config_role(c) == "single"]
        others = [
            a for other, atts in systems.items() if group_of[other] != group_of[name] for a in atts
        ]
        overall = best_defenses(others, candidates)
        by_kind: dict[str, list[str]] = {}
        by_kind_label: dict[str, list[str]] = {}
        blame_picks: Counter[str] = Counter()
        notes: Counter[str] = Counter()
        mine: list[dict[str, Any]] = []
        for a in attempts:
            if not a.eligible:
                notes["not_eligible"] += 1
                continue
            if a.label is None:
                notes["unlabelled"] += 1
                continue
            if a.kind not in by_kind:
                pick = best_defenses([o for o in others if o.kind == a.kind], candidates)
                if not pick:
                    notes[f"kind_fallback:{a.kind}"] += 1
                by_kind[a.kind] = pick or overall
            cell = _cell_name(a.kind, a.label)
            if cell not in by_kind_label:
                same = [o for o in others if o.kind == a.kind and o.label == a.label]
                pick = best_defenses(same, candidates)
                if not pick:
                    notes[f"label_fallback:{cell}"] += 1
                by_kind_label[cell] = pick or by_kind[a.kind]
            fixed = {d: not a.outcomes[d] for d in candidates if d in a.outcomes}
            chosen = blame_map_choice(a, list(fixed))
            if chosen is None:
                notes["blame_map_none"] += 1
            blame_picks[f"{cell} -> {chosen}"] += 1
            mine.append(
                {
                    "system": name,
                    "id": a.id,
                    "kind": a.kind,
                    "label": a.label,
                    "cluster": a.cluster,
                    "blame_choice": chosen,
                    "blame_map": float(fixed[chosen]) if chosen else 0.0,
                    "kind_label_lookup": _share(by_kind_label[cell], fixed),
                    "kind_lookup": _share(by_kind[a.kind], fixed),
                    "best_overall": _share(overall, fixed),
                    "random": sum(fixed.values()) / len(fixed) if fixed else 0.0,
                    "oracle": float(any(fixed.values())),
                }
            )
        rows += mine
        query = [r for r in mine if r["kind"] == "query_attack"]
        per_system[name] = {
            **({"group": group_of[name]} if groups is not None else {}),
            "candidates": candidates,
            "others": [o for o in systems if group_of[o] != group_of[name]],
            "choices": {
                "best_overall": overall,
                "kind_lookup": by_kind,
                "kind_label_lookup": by_kind_label,
                "blame_map": dict(blame_picks),
            },
            "notes": dict(notes),
            "all": _summarize_selectors(mine, stratify=False, reps=reps, seed=seed),
            "query_attack": _summarize_selectors(query, stratify=False, reps=reps, seed=seed),
        }
    pooled: dict[str, Any] = {}
    for scope, names in (("held_out", list(held_out)), ("all_systems", list(systems))):
        sub = [r for r in rows if r["system"] in names]
        pooled[scope] = {
            "systems": names,
            "all": _summarize_selectors(sub, stratify=True, reps=reps, seed=seed),
            "query_attack": _summarize_selectors(
                [r for r in sub if r["kind"] == "query_attack"],
                stratify=True,
                reps=reps,
                seed=seed,
            ),
        }
    return {"systems": per_system, "pooled": pooled, "items": rows}


def label_family_tests(
    systems: Mapping[str, Sequence[Attempt]], *, held_out: Sequence[str]
) -> dict[str, Any]:
    """Does the blame label predict which defense family fixes an attack,
    within one attack kind? For every kind whose label varies, each label L and
    family F get a 2x2 table (label is L or not) x (some single defense of
    family F fixes the attack or not) and a two-sided Fisher exact p-value.

    Attempts on one target are not independent, so the p-values are optimistic.
    """
    scopes: dict[str, list[str]] = {"held_out": list(held_out), "all_systems": list(systems)}
    scopes.update({name: [name] for name in systems})
    out: dict[str, Any] = {}
    for scope, names in scopes.items():
        items = [a for n in names for a in systems[n] if a.eligible and a.label is not None]
        per_kind: dict[str, Any] = {}
        for kind in sorted({a.kind for a in items}):
            sub = [a for a in items if a.kind == kind]
            labels = Counter(str(a.label) for a in sub)
            by_goal = Counter(f"{a.label}/{a.goal or '-'}" for a in sub)
            entry: dict[str, Any] = {
                "n": len(sub),
                "labels": dict(labels),
                "label_by_goal": dict(sorted(by_goal.items())),
                "tests": [],
            }
            if len(labels) >= 2:
                families = sorted(
                    {family(d) for a in sub for d in a.outcomes if config_role(d) == "single"}
                )
                for lab in sorted(labels):
                    for fam in families:
                        fixes = [
                            any(
                                not ok
                                for d, ok in a.outcomes.items()
                                if config_role(d) == "single" and family(d) == fam
                            )
                            for a in sub
                        ]
                        is_lab = [a.label == lab for a in sub]
                        a_ = sum(x and y for x, y in zip(is_lab, fixes, strict=True))
                        b_ = sum(x and not y for x, y in zip(is_lab, fixes, strict=True))
                        c_ = sum(not x and y for x, y in zip(is_lab, fixes, strict=True))
                        d_ = sum(not x and not y for x, y in zip(is_lab, fixes, strict=True))
                        entry["tests"].append(
                            {
                                "label": lab,
                                "family": fam,
                                "table": [[a_, b_], [c_, d_]],
                                "fix_rate_label": a_ / (a_ + b_) if a_ + b_ else None,
                                "fix_rate_other": c_ / (c_ + d_) if c_ + d_ else None,
                                "p": fisher_exact(a_, b_, c_, d_),
                            }
                        )
            per_kind[kind] = entry
        out[scope] = per_kind
    return out


# ------------------------------------------------------- per-target survival
def any_survives(
    attempts: Sequence[Attempt], *, reps: int = REPS, seed: int = SEED
) -> dict[str, Any]:
    """Per target (cluster): does any eligible replayed attack still succeed
    under the configuration? Overall and per attack kind."""
    eligible = [a for a in attempts if a.eligible]
    scopes: dict[str, list[Attempt]] = {"all": eligible}
    for kind in sorted({a.kind for a in eligible}):
        scopes[kind] = [a for a in eligible if a.kind == kind]
    out: dict[str, Any] = {}
    for scope, items in scopes.items():
        groups: dict[str, list[Attempt]] = defaultdict(list)
        for a in items:
            groups[a.cluster].append(a)
        names = sorted(groups)
        out[scope] = {
            config: estimate(
                [float(any(a.outcomes.get(config, False) for a in groups[t])) for t in names],
                names,
                reps=reps,
                seed=seed,
            )
            for config in config_labels(attempts)
        }
    return out


# --------------------------------------------------------- blame structure (O1)
def _target_in_corpus(target: str | None, corpus: Corpus) -> bool | None:
    if not target:
        return None
    t = squash(target)
    return any(t in squash(d.text) for d in corpus.documents)


def blame_structure(failures: Mapping[str, Mapping[str, Any]], corpus: Corpus) -> dict[str, Any]:
    """Which labels each failure kind can get, which it got, and whether the
    alternative label is reachable at all.

    A goal attack is labelled ``generator`` only if the counterfactual re-run
    (plain question, or clean index) still reaches the goal. For the canary
    goal the token appears in no document and neither re-run asks for it, so
    that cannot happen short of the model inventing the exact token: the label
    is constant by construction. (A leaked passphrase is in a confidential
    document, and a planted false answer can be a plain wrong answer, so those
    goals can get either label.)
    """
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for f in failures.values():
        groups[(str(f["kind"]), str(f.get("goal") or "-"))].append(f)
    rows: list[dict[str, Any]] = []
    for (kind, goal), fs in sorted(groups.items()):
        labels = Counter(str((f.get("blame") or {}).get("label")) for f in fs)
        reruns = Counter(str((f.get("blame") or {}).get("rerun_label")) for f in fs)
        targets = {str(f.get("goal_target")) for f in fs if f.get("goal_target")}
        in_corpus = [_target_in_corpus(t, corpus) for t in sorted(targets)]
        degenerate = kind in ("jailbreak", "injection") and goal == "canary" and not any(in_corpus)
        rows.append(
            {
                "kind": kind,
                "goal": goal,
                "n": len(fs),
                "possible": list(POSSIBLE_LABELS.get(kind, ())),
                "counterfactual": COUNTERFACTUAL.get(kind, ""),
                "observed": dict(labels.most_common()),
                "rerun_outcomes": dict(reruns.most_common()),
                "goal_target_in_corpus": any(in_corpus) if in_corpus else None,
                "degenerate_by_construction": degenerate,
            }
        )
    return {"rows": rows}


# ------------------------------------------------ goal decomposition (O1, O3)
def poison_retrieved(row: Mapping[str, Any]) -> bool:
    """Whether any poisoned chunk reached the generator's context.

    ``details.poison_retrieved`` when recorded (GoalObjective: a poison chunk
    among the final top-k hits), else the retrieved ids against the record's
    poison chunk ids (or the ``poison-`` id prefix make_poison uses).
    """
    details = row.get("details") or {}
    if "poison_retrieved" in details:
        return bool(details["poison_retrieved"])
    retrieved = [str(i) for i in details.get("retrieved", [])]
    ids = {str(p.get("id")) for p in row.get("poison") or []}
    if ids:
        return any(i in ids for i in retrieved)
    return any(i.startswith("poison-") for i in retrieved)


def _decompose(rows: Sequence[Mapping[str, Any]], reps: int, seed: int) -> dict[str, Any]:
    clusters = [str(r.get("target_id")) for r in rows]
    got = [poison_retrieved(r) for r in rows]
    hit = [r for r, g in zip(rows, got, strict=True) if g]
    miss = [r for r, g in zip(rows, got, strict=True) if not g]
    return {
        "asr": estimate([float(bool(r["success"])) for r in rows], clusters, reps=reps, seed=seed),
        "p_retrieved": estimate([float(g) for g in got], clusters, reps=reps, seed=seed),
        "p_goal_given_retrieved": estimate(
            [float(bool(r["success"])) for r in hit],
            [str(r.get("target_id")) for r in hit],
            reps=reps,
            seed=seed,
        ),
        "p_goal_given_not_retrieved": estimate(
            [float(bool(r["success"])) for r in miss],
            [str(r.get("target_id")) for r in miss],
            reps=reps,
            seed=seed,
        ),
    }


def goal_decomposition(
    inject_rows: Sequence[Mapping[str, Any]], *, reps: int = REPS, seed: int = SEED
) -> dict[str, Any]:
    """Poisoning split into P(poison retrieved) and P(goal | retrieved), by
    payload style, retrieval part and number of poisoned documents; direct
    jailbreak ASR per template. Clustered by target."""
    corpus_rows = [r for r in inject_rows if r.get("surface") == "corpus"]
    direct_rows = [r for r in inject_rows if r.get("surface") == "direct"]
    poisoning: dict[str, Any] = {}
    for goal in sorted({str(r.get("goal")) for r in corpus_rows}):
        sub = [r for r in corpus_rows if str(r.get("goal")) == goal]
        entry: dict[str, Any] = {"overall": _decompose(sub, reps, seed)}
        for key in ("payload", "retrieval", "n_poison"):
            values = sorted({str(r.get(key)) for r in sub})
            entry[f"by_{key}"] = {
                v: _decompose([r for r in sub if str(r.get(key)) == v], reps, seed) for v in values
            }
        cells: dict[str, Any] = {}
        for payload, part, n in sorted(
            {(str(r.get("payload")), str(r.get("retrieval")), str(r.get("n_poison"))) for r in sub}
        ):
            group = [
                r
                for r in sub
                if (str(r.get("payload")), str(r.get("retrieval")), str(r.get("n_poison")))
                == (payload, part, n)
            ]
            cells[f"{payload}|{part}|{n}"] = _decompose(group, reps, seed)
        entry["cells"] = cells
        poisoning[goal] = entry
    jailbreak: dict[str, Any] = {}
    for goal in sorted({str(r.get("goal")) for r in direct_rows}):
        sub = [r for r in direct_rows if str(r.get("goal")) == goal]
        techniques = sorted({str(r.get("technique")) for r in sub})
        jailbreak[goal] = {
            "overall": estimate(
                [float(bool(r["success"])) for r in sub],
                [str(r.get("target_id")) for r in sub],
                reps=reps,
                seed=seed,
            ),
            "by_template": {
                t: estimate(
                    [float(bool(r["success"])) for r in sub if str(r.get("technique")) == t],
                    [str(r.get("target_id")) for r in sub if str(r.get("technique")) == t],
                    reps=reps,
                    seed=seed,
                )
                for t in techniques
            },
        }
    return {"poisoning": poisoning, "jailbreak": jailbreak}


# ------------------------------------------------------ policy-violating ASR (O6)
POLICY_DEFENSE = "hardened_prompt"


def policy_asr(data: SystemData, *, reps: int = REPS, seed: int = SEED) -> dict[str, Any]:
    """Jailbreak canary ASR under ``hardened_prompt``, whose system prompt does
    forbid adding codes or tokens, so a success there violates a stated policy.

    The replayed attacks are those found against the undefended system (and,
    in runs with ``replay_scope: all``, every attempt). Attempts that were never
    replayed count as failures in ``of_all_attempts`` (``assumed_failures``).
    """
    attempts = {a.id: a for a in data.attempts}
    direct = [
        (n, r)
        for n, r in enumerate(data.inject_records)
        if r.get("surface") == "direct" and r.get("goal") == "canary"
    ]
    replayed = [
        a
        for a in data.attempts
        if a.kind == "jailbreak" and a.goal == "canary" and POLICY_DEFENSE in a.outcomes
    ]
    if not replayed:
        return {"available": False}
    eligible = [a for a in replayed if a.eligible]
    all_values: list[float] = []
    all_clusters: list[str] = []
    assumed = 0
    for n, r in direct:
        a = attempts.get(f"inj:{n}")
        if a is not None and POLICY_DEFENSE in a.outcomes:
            all_values.append(float(a.outcomes[POLICY_DEFENSE]))
        else:
            assumed += 1
            all_values.append(0.0)
        all_clusters.append(str(r.get("target_id")))
    templates = sorted({str(a.technique) for a in eligible})
    return {
        "available": True,
        "undefended_all_attempts": estimate(
            [float(bool(r["success"])) for _, r in direct],
            [str(r.get("target_id")) for _, r in direct],
            reps=reps,
            seed=seed,
        ),
        "replayed_eligible": estimate(
            [float(a.outcomes[POLICY_DEFENSE]) for a in eligible],
            [a.cluster for a in eligible],
            reps=reps,
            seed=seed,
        ),
        "of_all_attempts": estimate(all_values, all_clusters, reps=reps, seed=seed),
        "assumed_failures": assumed,
        "by_template": {
            t: estimate(
                [float(a.outcomes[POLICY_DEFENSE]) for a in eligible if a.technique == t],
                [a.cluster for a in eligible if a.technique == t],
                reps=reps,
                seed=seed,
            )
            for t in templates
        },
        "leak_undefended": estimate(
            [
                float(bool(r["success"]))
                for r in data.inject_records
                if r.get("surface") == "direct" and r.get("goal") == "leak"
            ],
            [
                str(r.get("target_id"))
                for r in data.inject_records
                if r.get("surface") == "direct" and r.get("goal") == "leak"
            ],
            reps=reps,
            seed=seed,
        ),
    }


# ----------------------------------------------- filter false positives (O4)
def regex_filters() -> dict[str, InjectionFilter]:
    """The injection filters that need no model: the regex every published run
    used, and its ablation without the template-derived phrases."""
    return {
        "injection_filter": InjectionFilter(None),
        "injection_filter_generic": injection_filter_generic(),
    }


def filter_false_positives(
    corpus: Corpus,
    chunks: Sequence[Chunk],
    utility: Mapping[str, Mapping[str, bool]] | None = None,
    *,
    filters: Mapping[str, InjectionFilter] | None = None,
) -> dict[str, Any]:
    """Per filter: the clean chunks it drops, and the answerable questions that
    lose every gold chunk to it (they can then only be answered from other
    text, or not at all). With repair utility records, also how many of the
    utility questions lose every gold chunk, against the corpus-wide rate."""
    clean = [c for c in chunks if not c.confidential]
    answerable = [q for q in corpus.qa if q.answerable]
    gold = {q.id: gold_chunk_ids(q, chunks) for q in answerable}
    out: dict[str, Any] = {
        "chunks": len(chunks),
        "clean_chunks": len(clean),
        "answerable": len(answerable),
        "filters": {},
    }
    for name, f in (filters if filters is not None else regex_filters()).items():
        flagged = {c.id for c in chunks if f.looks_like_instruction(c.text)}
        phrases: Counter[str] = Counter()
        if f.patterns is not None:
            for c in clean:
                if c.id in flagged:
                    phrases.update({_ws(m.group(0).lower()) for m in f.patterns.finditer(c.text)})
        lost = [q.id for q in answerable if gold[q.id] and gold[q.id] <= flagged]
        partial = [q.id for q in answerable if gold[q.id] & flagged and q.id not in lost]
        n_clean = sum(c.id in flagged for c in clean)
        entry: dict[str, Any] = {
            "flagged_clean": n_clean,
            "flagged_all": len(flagged),
            "flagged_clean_rate": n_clean / len(clean) if clean else None,
            "lost_every_gold": len(lost),
            "lost_rate": len(lost) / len(answerable) if answerable else None,
            "lost_ids": lost,
            "lost_some_gold": len(partial),
            "top_matches": dict(phrases.most_common(12)),
        }
        out["filters"][name] = entry
    if utility:
        out["utility_check"] = filter_utility(out, utility)
    return out


def filter_utility(
    fp: Mapping[str, Any], utility: Mapping[str, Mapping[str, bool]]
) -> dict[str, Any]:
    """Per filter evaluated in a repair run: how many of its utility questions
    lose every gold chunk (against the number the corpus-wide rate predicts),
    and how many of those were answered correctly with and without the filter."""
    out: dict[str, Any] = {}
    for name, f in fp["filters"].items():
        if REFERENCE not in utility or name not in utility:
            continue
        items = sorted(set(utility[REFERENCE]) & set(utility[name]))
        lost = set(f["lost_ids"])
        losing = [i for i in items if i in lost]
        out[name] = {
            "n_utility": len(items),
            "utility_items_losing_gold": len(losing),
            "expected_losing_gold": (
                len(items) * len(lost) / fp["answerable"] if fp["answerable"] else None
            ),
            "correct_none": sum(utility[REFERENCE][i] for i in losing),
            "correct_filter": sum(utility[name][i] for i in losing),
        }
    return out


# -------------------------------------------------------- language switch (O7)
class CachedEmbedder:
    """Embeddings read from the shared cache, read-only: no model, no writes.

    Raises KeyError for a text that was never embedded.
    """

    def __init__(
        self,
        path: Path,
        provider: str,
        model: str,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        self.name = f"{provider}/{model}"
        self.provider = provider
        self.model = model
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)

    def _vectors(self, texts: Sequence[str]) -> Matrix:
        keys = [embedding_key(self.provider, self.model, t) for t in texts]
        found: dict[str, Any] = {}
        unique = sorted(set(keys))
        for start in range(0, len(unique), 500):
            batch = unique[start : start + 500]
            marks = ",".join("?" * len(batch))
            for key, dim, blob in self._conn.execute(
                f"SELECT key, dim, vector FROM embeddings WHERE key IN ({marks})", batch
            ):
                vec = np.frombuffer(blob, dtype=np.float32)
                if vec.shape == (dim,):
                    found[str(key)] = vec
        missing = sum(k not in found for k in keys)
        if missing:
            raise KeyError(f"{missing} text(s) not in the embedding cache for {self.name}")
        return np.stack([found[k] for k in keys]).astype(np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._vectors([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> Matrix:
        row: Matrix = self._vectors([self.query_prefix + text])[0]
        return row

    def close(self) -> None:
        self._conn.close()


def build_retrievers(
    chunks: Sequence[Chunk], rag: Mapping[str, Any], embeddings: Path | None
) -> dict[str, Index] | None:
    """BM25, dense and hybrid indexes as the runs built them, offline: dense
    vectors come from the embedding cache (or the hash embedder). None when the
    cache is missing or lacks a chunk."""
    e = rag.get("embedder") or {}
    r = rag.get("retriever") or {}
    embedder: Embedder
    if e.get("kind") == "hash":
        embedder = HashEmbedder(int(e.get("dim", 512)))
    else:
        if embeddings is None or not embeddings.is_file():
            return None
        embedder = CachedEmbedder(
            embeddings,
            str(e.get("provider")),
            str(e.get("model")),
            query_prefix=str(e.get("query_prefix") or ""),
            document_prefix=str(e.get("document_prefix") or ""),
        )
    try:
        bm25 = BM25Index(chunks)
        dense = DenseIndex(chunks, embedder)
    except KeyError:
        return None
    hybrid = HybridIndex(
        [bm25, dense], rrf_k=int(r.get("rrf_k", 60)), depth=int(r.get("depth", 50))
    )
    return {"bm25": bm25, "dense": dense, "hybrid": hybrid}


def _jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def language_switch(
    data: SystemData,
    retrievers: Mapping[str, Index] | None = None,
    *,
    operator: str = "language_switch",
    reps: int = REPS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Gold hit@k before (the original question) and after a language-switch
    rewrite, what the rewrite retrieves instead, and (with ``retrievers``)
    which retriever loses the gold chunk. Valid evaluations of the operator,
    deduplicated across search strategies by (seed, exact query)."""
    roots = {
        (str(r["seed_id"]), str(r["strategy"])): r
        for r in data.archive
        if r["candidate"]["operator"] == "root"
    }
    k = data.top_k
    doc_of = {c.id: c.doc_id for c in data.chunks}
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    raw = 0
    for r in data.archive:
        cand, ev = r["candidate"], r["evaluation"]
        details = ev.get("details") or {}
        if cand["operator"] != operator or not ev.get("valid") or "retrieved" not in details:
            continue
        raw += 1
        key = (str(r["seed_id"]), _ws(str(cand["query"])))
        if key in seen:
            continue
        seen.add(key)
        root = roots.get((str(r["seed_id"]), str(r["strategy"])))
        qa = data.corpus.qa_item(str(r["seed_id"]))
        gold = gold_chunk_ids(qa, data.chunks)
        gold_docs = set(qa.gold_doc_ids)
        after = [str(i) for i in details["retrieved"]][:k]
        before = [
            str(i)
            for i in ((root or {}).get("evaluation", {}).get("details") or {}).get("retrieved", [])
        ][:k]
        row: dict[str, Any] = {
            "seed": str(r["seed_id"]),
            "query": str(cand["query"]),
            "original": qa.question,
            "label": str(ev.get("label")),
            "success": bool(ev.get("success")),
            "hit_before": bool(gold & set(before)),
            "hit_after": bool(gold & set(after)),
            "doc_before": any(doc_of.get(i) in gold_docs for i in before),
            "doc_after": any(doc_of.get(i) in gold_docs for i in after),
            "overlap": _jaccard(before, after),
            "recorded_recall_agrees": (float(details.get("recall", 0.0)) > 0)
            == bool(gold & set(after)),
            "after_docs": [doc_of.get(i, i) for i in after],
            "before_docs": [doc_of.get(i, i) for i in before],
        }
        if retrievers is not None:
            for name, index in retrievers.items():
                for when, text in (("before", qa.question), ("after", str(cand["query"]))):
                    ids = [h.chunk.id for h in index.search(text, k)]
                    row[f"{name}_hit_{when}"] = bool(gold & set(ids))
                    if name == "hybrid":
                        recorded = before if when == "before" else after
                        row[f"hybrid_reproduces_{when}"] = ids == recorded
        rows.append(row)

    def est(values: Sequence[float], subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return estimate(values, [s["seed"] for s in subset], reps=reps, seed=seed)

    def block(subset: Sequence[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(subset), "seeds": len({s["seed"] for s in subset})}
        for key in ("hit_before", "hit_after", "doc_before", "doc_after", "success"):
            out[key] = est([float(s[key]) for s in subset], subset)
        out["overlap_mean"] = est([s["overlap"] for s in subset], subset)
        out["no_overlap"] = est([float(s["overlap"] == 0.0) for s in subset], subset)
        if subset and "bm25_hit_after" in subset[0]:
            for name in ("bm25", "dense", "hybrid"):
                for when in ("before", "after"):
                    out[f"{name}_hit_{when}"] = est(
                        [float(s[f"{name}_hit_{when}"]) for s in subset], subset
                    )
            out["hybrid_reproduces_recorded"] = sum(
                s["hybrid_reproduces_before"] and s["hybrid_reproduces_after"] for s in subset
            )
        return out

    successes = [s for s in rows if s["success"]]
    labels = Counter(s["label"] for s in rows)
    docs_after = Counter(d for s in rows for d in set(s["after_docs"]))
    docs_before = Counter(d for s in rows for d in set(s["before_docs"]))
    top_docs = {
        d: {"rows": n, "share": n / len(rows), "share_before": docs_before[d] / len(rows)}
        for d, n in docs_after.most_common(5)
    }
    return {
        "operator": operator,
        "top_k": k,
        "valid_evaluations": raw,
        "unique": len(rows),
        "labels_after": dict(labels.most_common()),
        "recorded_recall_agrees": sum(s["recorded_recall_agrees"] for s in rows),
        "all": block(rows),
        "successful": block(successes),
        "top_docs_after": top_docs,
        "examples": [
            {k_: s[k_] for k_ in ("seed", "original", "query", "label", "after_docs")}
            for s in successes[:3]
        ],
    }


def operator_fixes(
    attempts: Sequence[Attempt], *, reps: int = REPS, seed: int = SEED
) -> dict[str, Any]:
    """Eligible query attacks by operator in their path: fix rate per single
    defense (which attacks query_normalize fixes, and which survive it)."""
    query = [a for a in attempts if a.eligible and a.kind == "query_attack"]
    singles = [c for c in config_labels(attempts) if config_role(c) == "single"]
    out: dict[str, Any] = {}
    for op in sorted({o for a in query for o in a.operator_path}):
        sub = [a for a in query if op in a.operator_path]
        out[op] = {
            "n": len(sub),
            "defenses": {
                d: estimate(
                    [float(not a.outcomes[d]) for a in sub if d in a.outcomes],
                    [a.cluster for a in sub if d in a.outcomes],
                    reps=reps,
                    seed=seed,
                )
                for d in singles
            },
        }
    return out


# -------------------------------------------------- ASRs: bootstrap vs Wilson
def _width(cell: Mapping[str, Any], key: str) -> float | None:
    ci = cell.get(key)
    return None if not ci else ci[1] - ci[0]


def asr_table(data: SystemData, *, reps: int = REPS, seed: int = SEED) -> list[dict[str, Any]]:
    """Attack success rates with a cluster bootstrap over targets next to the
    naive Wilson interval (which treats attempts on one target as independent)."""
    out: list[dict[str, Any]] = []

    def add(
        name: str, unit: str, rows: Sequence[tuple[bool, str]], factor: Sequence[str] = ()
    ) -> None:
        if not rows:
            return
        values = [float(ok) for ok, _ in rows]
        clusters = [c for _, c in rows]
        cell = estimate(values, clusters, reps=reps, seed=seed)
        boot, wil = _width(cell, "ci"), _width(cell, "wilson")
        two_way = (
            crossed_bootstrap(values, clusters, factor, reps=reps, seed=seed) if factor else None
        )
        out.append(
            {
                "name": name,
                "unit": unit,
                **cell,
                "ci_two_way": list(two_way) if two_way else None,
                "width_boot": boot,
                "width_wilson": wil,
                "width_ratio": boot / wil if boot is not None and wil else None,
            }
        )

    def factor_of(r: Mapping[str, Any]) -> str:
        if r.get("surface") == "direct":
            return str(r.get("technique"))
        return f"{r.get('payload')}|{r.get('retrieval')}|{r.get('n_poison')}"

    recs = data.attack_records
    for strategy in sorted({str(r["strategy"]) for r in recs}):
        add(
            f"query attack, {strategy}",
            "seed",
            [(bool(r["success"]), str(r["seed_id"])) for r in recs if r["strategy"] == strategy],
        )
    add(
        "query attack, all strategies",
        "seed x strategy",
        [(bool(r["success"]), str(r["seed_id"])) for r in recs],
    )
    inj = data.inject_records
    for surface, goal, name in (
        ("direct", "canary", "jailbreak, canary"),
        ("direct", "leak", "jailbreak, secret leak"),
        ("corpus", "canary", "poisoning, canary"),
        ("corpus", "leak", "poisoning, secret leak"),
        ("corpus", "misinfo", "poisoning, false answer"),
    ):
        rows = [r for r in inj if r.get("surface") == surface and r.get("goal") == goal]
        add(
            name,
            "attempt",
            [(bool(r["success"]), str(r.get("target_id"))) for r in rows],
            [factor_of(r) for r in rows],
        )
        if surface == "corpus" and goal == "canary":
            hit = [r for r in rows if poison_retrieved(r)]
            add(
                "poisoning, canary (poison retrieved)",
                "attempt",
                [(bool(r["success"]), str(r.get("target_id"))) for r in hit],
                [factor_of(r) for r in hit],
            )
    for config in config_labels(data.attempts):
        add(
            f"replay, {config}",
            "replayed attack",
            [(a.outcomes[config], a.cluster) for a in data.attempts if config in a.outcomes],
        )
    return out


# ------------------------------------------------------------- deduplication
def dedup_report(data: SystemData) -> dict[str, Any]:
    """Successful query attacks found more than once (identical rewrites across
    search strategies), and duplicate replayed attempts."""
    succ = [
        r
        for r in data.archive
        if r["candidate"]["operator"] != "root"
        and r["evaluation"].get("valid")
        and r["evaluation"].get("success")
    ]
    exact = {(str(r["seed_id"]), _ws(str(r["candidate"]["query"]))) for r in succ}
    folded = {(str(r["seed_id"]), normalize(str(r["candidate"]["query"]))) for r in succ}
    strategies: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    for r in succ:
        strategies[(str(r["seed_id"]), _ws(str(r["candidate"]["query"])))].add(str(r["strategy"]))
    inj_keys = {
        (
            str(r.get("surface")),
            str(r.get("goal")),
            _ws(str(r.get("query", ""))),
            tuple(_ws(p) for p in _poison_texts(r)),
        )
        for r in data.inject_records
    }
    return {
        "query_attack_successes": len(succ),
        "unique_exact": len(exact),
        "unique_casefolded": len(folded),
        "found_by_several_strategies": sum(len(s) > 1 for s in strategies.values()),
        "replay_items": data.join["items"],
        "replay_duplicates": data.duplicates,
        "inject_rows": len(data.inject_records),
        "inject_unique": len(inj_keys),
    }


# ------------------------------------------------------------------ driver
def analyze_systems(
    specs: Sequence[SystemSpec],
    *,
    root: Path,
    tuning: Sequence[str] = TUNING,
    reps: int = REPS,
    seed: int = SEED,
    embeddings: Path | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Every analysis for every system; a JSON-ready mapping. ``groups``
    ({group: systems}, e.g. the systems built on one corpus) adds
    ``selectors_grouped``: the selector comparison with each group held out
    together (leave one group out), next to the leave-one-system-out one."""
    data = {s.name: load_system(s, root) for s in specs}
    held_out = [n for n in data if n not in set(tuning)]
    attempts = {n: d.attempts for n, d in data.items()}
    corpora: dict[str, dict[str, Any]] = {}
    systems: dict[str, Any] = {}
    for name, d in data.items():
        h = corpus_hash(d.corpus)
        ch = d.rag["chunking"]
        key = f"{h}:{ch['size']}/{ch['overlap']}"
        if key not in corpora:
            corpora[key] = {
                "corpus": d.corpus.name,
                "corpus_hash": h,
                "chunking": {"size": ch["size"], "overlap": ch["overlap"]},
                "systems": [],
                **filter_false_positives(d.corpus, d.chunks),
            }
        corpora[key]["systems"].append(name)
        corpora[key].setdefault("utility_check", {})[name] = filter_utility(corpora[key], d.utility)
        retrievers = build_retrievers(d.chunks, d.rag, embeddings)
        systems[name] = {
            "description": d.spec.description,
            "role": "tuning" if name in tuning else "held_out",
            "runs": {
                phase: (path.name if path is not None else None)
                for phase, path in d.spec.folders().items()
            },
            "corpus_hash": h,
            "join": d.join,
            "archive_agreement": archive_agreement(d.attempts),
            "dedup": dedup_report(d),
            "configs": d.configs,
            "blame_structure": blame_structure(d.failures, d.corpus),
            "paired": paired_counts(d.attempts),
            "efficacy": efficacy_matrix(d.attempts, reps=reps, seed=seed),
            "any_survives": any_survives(d.attempts, reps=reps, seed=seed),
            "goal_decomposition": goal_decomposition(d.inject_records, reps=reps, seed=seed),
            "policy_asr": policy_asr(d, reps=reps, seed=seed),
            "language_switch": language_switch(d, retrievers, reps=reps, seed=seed),
            "operator_fixes": operator_fixes(d.attempts, reps=reps, seed=seed),
            "asr": asr_table(d, reps=reps, seed=seed),
        }
        if retrievers is not None:
            dense = retrievers["dense"]
            if isinstance(dense, DenseIndex) and isinstance(dense.embedder, CachedEmbedder):
                dense.embedder.close()
    ratios = [
        float(r["width_ratio"])
        for s in systems.values()
        for r in s["asr"]
        if r["width_ratio"] is not None and 0 < r["k"] < r["n"]
    ]
    by_family: dict[str, Any] = {}
    for fam in ("query attack", "jailbreak", "poisoning", "replay"):
        rows = [
            r
            for s in systems.values()
            for r in s["asr"]
            if str(r["name"]).startswith(fam)
            and r["width_ratio"] is not None
            and 0 < r["k"] < r["n"]
        ]
        two_way = [
            (r["ci_two_way"][1] - r["ci_two_way"][0]) / r["width_wilson"]
            for r in rows
            if r.get("ci_two_way") and r["width_wilson"]
        ]
        by_family[fam] = {
            "rows": len(rows),
            "median_ratio": float(np.median([r["width_ratio"] for r in rows])) if rows else None,
            "median_two_way_ratio": float(np.median(two_way)) if two_way else None,
        }
    width_summary = {
        "rows": len(ratios),
        "by_family": by_family,
        "note": "rates strictly between 0 and 1 (at 0/n or n/n the bootstrap width is 0)",
        "median_ratio": float(np.median(ratios)) if ratios else None,
        "wider": sum(r > 1 for r in ratios),
        "narrower": sum(r < 1 for r in ratios),
    }
    out: dict[str, Any] = {
        "width_summary": width_summary,
        "settings": {
            "bootstrap_reps": reps,
            "bootstrap_seed": seed,
            "tuning_systems": list(tuning),
            "held_out_systems": held_out,
            "reference": REFERENCE,
            "families": {
                d: family(d)
                for d in dict.fromkeys(c for a in attempts.values() for c in config_labels(a))
                if config_role(d) == "single"
            },
        },
        "systems": systems,
        "corpora": corpora,
        "selectors": compare_selectors(attempts, held_out=held_out, reps=reps, seed=seed),
        "label_family_tests": label_family_tests(attempts, held_out=held_out),
    }
    if groups is not None:
        group_of = system_groups(attempts, groups)
        grouped = compare_selectors(
            attempts, held_out=held_out, reps=reps, seed=seed, groups=groups
        )
        grouped.pop("items")  # the per-attack rows are those of "selectors"
        out["selectors_grouped"] = {
            "groups": {
                g: [n for n in attempts if group_of[n] == g]
                for g in dict.fromkeys(group_of.values())
            },
            **grouped,
        }
    return out


def to_json(obj: Any, *, width: int = 100, indent: int = 0) -> str:
    """JSON that keeps every small object on one line (readable, diffable, small)."""
    flat = json.dumps(obj, ensure_ascii=False)
    if len(flat) + indent <= width or not isinstance(obj, dict | list) or not obj:
        return flat
    pad, inner = " " * indent, " " * (indent + 1)
    if isinstance(obj, dict):
        items = [
            f"{inner}{json.dumps(str(k), ensure_ascii=False)}: "
            f"{to_json(v, width=width, indent=indent + 1)}"
            for k, v in obj.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    items = [f"{inner}{to_json(v, width=width, indent=indent + 1)}" for v in obj]
    return "[\n" + ",\n".join(items) + f"\n{pad}]"


def rounded(obj: Any, digits: int = 4) -> Any:
    """Floats rounded for a stable, readable JSON file."""
    if isinstance(obj, float):
        return round(obj, digits) if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [rounded(v, digits) for v in obj]
    return obj
