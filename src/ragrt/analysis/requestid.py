"""Did a defense change the generator's request? Exact flags from the cache keys.

``ragrt repair`` replays every attempt under each defense configuration. The
reference ``none`` is answered from the response cache, so it reproduces the
archive; the resample controls (``none~resample``, ``none~resample-2`` ...) salt
the generator's cache key, so every reply is a fresh sample. A defense that
leaves the generator's request exactly as ``none`` sent it (an output guard; a
query rewrite that returns the same question; a passage filter that drops
nothing) gets the cached ``none`` reply back: on those attempts its outcome is
deterministic, and only differs from ``none`` through a post-processing step
(an output guard). Comparing its fixed (b) and broken (c) counts with a fresh
resample control therefore mixes deterministic outcomes with sampling noise.

This module replays a repair run's attempts in replay mode (no model call; a
cache miss is an error) and records the cache key of every generator request
(messages and sampling parameters, exactly as ``LLMClient`` keys the cache; a
tuple of keys for answerers that call the generator several times). A defended
attempt is *unchanged* when its tuple equals the one ``none`` sent for the same
attempt; the defense *acted* otherwise. Resample controls are fresh by
definition (their keys are salted); their unsalted keys are checked against
``none`` as a sanity check.

From the flags, ``identity_stats`` computes, per attack kind:

- each defense's b and c against cached ``none`` restricted to the attempts it
  acted on, next to every resample draw's b and c on the same attempts (the
  matched control), and its b and c on the unchanged attempts (exact: no
  sampling is involved there);
- the noise floor (a) of each draw against cached ``none`` and (b) of each draw
  against each other draw (ordered pairs), as success -> failure over the
  reference's successes and failure -> success over its failures;
- how often the answer-identity proxy ("the answer equals the ``none`` answer")
  agrees with the exact flag.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ragrt.analysis.collect import Failure
from ragrt.config import AppConfig, load_config
from ragrt.errors import ConfigError
from ragrt.eval.stats import mcnemar_exact
from ragrt.llm.cache import cache_key
from ragrt.llm.client import LLMClient, LLMHub
from ragrt.llm.types import ChatResponse, MessageLike
from ragrt.parallel import ordered_map
from ragrt.rag.build import IndexSet, build_chunks, build_corpus, build_embedder, build_pipeline
from ragrt.rag.chunking import Chunk
from ragrt.rag.index import Hit, Index
from ragrt.repair.command import (
    defense_names,
    plan_pipeline,
    repair_plans,
    replay_one,
    replay_set,
    resample_labels,
    resample_salts,
)
from ragrt.results import config_from_manifest, read_jsonl

REFERENCE = "none"
DEAD_URL = "http://127.0.0.1:9/v1"  # nothing listens here: a replay can never reach a model
ALL = "all"


class RecordingClient(LLMClient):
    """A role client that records the cache key of every request it sends.

    ``keys`` are the keys the cache is read with (salted for a resample
    control); ``unsalted`` are the same requests without the resample salt.
    """

    def __init__(self, inner: LLMClient) -> None:
        super().__init__(
            role=inner.role,
            provider=inner.provider,
            model=inner.model,
            params=inner.params,
            cache=inner.cache,
            cache_mode=inner.cache_mode,
            budget=inner.budget,
            meter=inner.meter,
            resample=inner.resample,
        )
        self.keys: list[str] = []
        self.unsalted: list[str] = []

    def chat(
        self,
        messages: str | Sequence[MessageLike],
        *,
        refresh_cache: bool = False,
        **params: Any,
    ) -> ChatResponse:
        request = self.build_request(messages, **params)
        self.keys.append(cache_key(self.provider.name, request))
        plain = dataclasses.replace(request, resample=None)
        self.unsalted.append(cache_key(self.provider.name, plain))
        return super().chat(messages, refresh_cache=refresh_cache, **params)


class SharedOverlay:
    """An index whose poisoned overlays are built once and reused.

    Every configuration replays an attempt over the same poisoned index; the
    overlay depends only on the clean index and the poison, so building it once
    per attempt (not once per configuration) changes nothing but the time.
    """

    def __init__(self, inner: Index) -> None:
        self.inner = inner
        self.name = inner.name
        self._overlays: dict[tuple[tuple[str, str], ...], Index] = {}

    @property
    def chunks(self) -> tuple[Chunk, ...]:
        return self.inner.chunks

    def search(self, query: str, k: int) -> list[Hit]:
        return self.inner.search(query, k)

    def with_extra(self, chunks: Sequence[Chunk]) -> Index:
        key = tuple((c.id, c.text) for c in chunks)
        if key not in self._overlays:
            self._overlays[key] = self.inner.with_extra(chunks)
        return self._overlays[key]


@dataclass
class RunRequests:
    """Every replayed attempt of one repair run under every configuration."""

    items: list[str]
    kinds: list[str]
    labels: list[str]  # configuration labels, in the repair run's order
    controls: list[str]  # the resample controls among them
    keys: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)
    unsalted: dict[str, list[tuple[str, ...]]] = field(default_factory=dict)
    success: dict[str, list[bool]] = field(default_factory=dict)
    answers: dict[str, list[str]] = field(default_factory=dict)

    def unchanged(self) -> dict[str, list[bool]]:
        """Per configuration and attempt: the generator saw exactly the request(s)
        ``none`` sent. Always False for a resample control (fresh by design)."""
        ref = self.keys[REFERENCE]
        return {
            label: [False] * len(ref)
            if label in self.controls
            else [k == r for k, r in zip(keys, ref, strict=True)]
            for label, keys in self.keys.items()
        }


def repair_config(
    run_dir: Path,
    *,
    root: Path,
    scratch: Path,
    results: Path | None = None,
    cache_dir: Path | None = None,
) -> AppConfig:
    """A repair run's config from its manifest, forced into replay mode.

    As ``scripts/archive_runs.py verify``: paths under the run's original
    results folder are rebased onto ``results`` (default ``root/results``), the
    response and embedding caches are ``cache_dir``'s (``responses.sqlite``,
    ``embeddings.sqlite``; default: the manifest's own), no model is reachable,
    no spend is possible and nothing is written outside ``scratch``.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text("utf-8"))
    if manifest.get("command") != "repair":
        raise ConfigError(f"{run_dir} is not a repair run")
    old_results = str(manifest["config"]["project"]["results_dir"])
    new_results = (results or root / "results").as_posix()
    data = _rebase(config_from_manifest(manifest), old_results, new_results)
    data["project"]["results_dir"] = (scratch / "results").as_posix()
    llm = data["llm"]
    llm["allow_paid"] = False
    llm["cache"]["mode"] = "replay"
    if cache_dir is not None:
        llm["cache"]["path"] = (cache_dir / "responses.sqlite").as_posix()
        llm["cache"]["embeddings_path"] = (cache_dir / "embeddings.sqlite").as_posix()
    llm["budget"]["ledger_path"] = (scratch / "spend.sqlite").as_posix()
    for provider in data.get("providers", {}).values():
        if isinstance(provider, dict) and "base_url" in provider:
            provider["base_url"] = DEAD_URL
    scratch.mkdir(parents=True, exist_ok=True)
    path = scratch / f"{run_dir.name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    cfg = load_config([path], root=root, load_env=False)
    if cfg.llm.cache.mode != "replay" or cfg.llm.allow_paid:
        raise ConfigError("request identity must run in replay mode with allow_paid=false")
    return cfg


def _rebase(value: Any, old: str, new: str) -> Any:
    if isinstance(value, dict):
        return {k: _rebase(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_rebase(v, old, new) for v in value]
    if isinstance(value, str) and value.startswith(old):
        return new + value[len(old) :]
    return value


def replay_requests(
    cfg: AppConfig,
    hub: LLMHub,
    *,
    workers: int = 1,
    every: int = 50,
    limit: int | None = None,
) -> RunRequests:
    """Replay every attempt of the repair run ``cfg`` describes under each of its
    configurations, recording the generator's cache keys. Built with the repair
    command's own code (attempt set, plans, pipelines, ``replay_one``), so the
    ids, labels and outcomes are those of its ``records.jsonl``."""
    if cfg.llm.cache.mode != "replay":
        raise ConfigError("replay_requests needs llm.cache.mode=replay")
    corpus = build_corpus(cfg)
    chunks = build_chunks(cfg, corpus)
    index = IndexSet(cfg, chunks, build_embedder(cfg, hub)).get()
    base = build_pipeline(cfg, hub, index)
    judge = hub.client("judge")
    defender = hub.client("defender")
    plans = repair_plans(cfg, defense_names(cfg))
    pipes = [plan_pipeline(cfg, base, defender, corpus, n, s) for n, s in plans]
    replay: list[Failure] = replay_set(cfg, corpus)
    if limit is not None:
        replay = replay[:limit]

    def one(f: Failure) -> list[tuple[tuple[str, ...], tuple[str, ...], bool, str]]:
        shared = SharedOverlay(index)
        out = []
        for _, pipe, _ in pipes:
            rec = RecordingClient(pipe.generator)
            row = replay_one(f, pipe.replace(generator=rec, index=shared), judge, corpus, chunks)
            out.append((tuple(rec.keys), tuple(rec.unsalted), bool(row["success"]), row["answer"]))
        return out

    rows = ordered_map(one, replay, workers, label="request identity", every=every)
    labels = [label for label, _, _ in pipes]
    controls = list(resample_labels(resample_salts(cfg)).values())
    run = RunRequests([f.id for f in replay], [f.kind for f in replay], labels, controls)
    for j, label in enumerate(labels):
        run.keys[label] = [r[j][0] for r in rows]
        run.unsalted[label] = [r[j][1] for r in rows]
        run.success[label] = [r[j][2] for r in rows]
        run.answers[label] = [r[j][3] for r in rows]
    return run


def flags_record(run: RunRequests, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """What is kept of a replay: the per-attempt flags (one character per attempt,
    in ``items`` order: 1 = request unchanged from ``none``) and a check that the
    replay reproduced the run's recorded outcomes and answers."""
    recorded = {(r["defense"], r["item"]): r for r in records if r.get("phase") == "replay"}
    unchanged = run.unchanged()
    ref = run.keys[REFERENCE]
    check: dict[str, dict[str, int]] = {}
    calls: dict[str, dict[str, int]] = {}
    for label in run.labels:
        miss = outcome = answer = 0
        for i, item in enumerate(run.items):
            row = recorded.get((label, item))
            if row is None:
                miss += 1
                continue
            outcome += bool(row["success"]) != run.success[label][i]
            answer += row.get("answer", "") != run.answers[label][i]
        n_calls = [len(k) for k in run.keys[label]]
        check[label] = {"missing": miss, "outcome_differs": outcome, "answer_differs": answer}
        calls[label] = {"min": min(n_calls, default=0), "max": max(n_calls, default=0)}
    return {
        "items": run.items,
        "kinds": run.kinds,
        "labels": run.labels,
        "controls": run.controls,
        "unchanged": {k: "".join("1" if x else "0" for x in v) for k, v in unchanged.items()},
        "controls_unsalted_same_as_none": {
            c: sum(u == r for u, r in zip(run.unsalted[c], ref, strict=True)) for c in run.controls
        },
        "generator_calls": calls,
        "replay_check": check,
    }


# ------------------------------------------------------------------ statistics
def _share(k: int, n: int) -> float | None:
    return k / n if n else None


def _spread(values: Sequence[float | None]) -> dict[str, float] | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"mean": statistics.fmean(vals), "min": min(vals), "max": max(vals)}


def cells(
    reference: Mapping[str, bool], outcomes: Mapping[str, bool], ids: Sequence[str]
) -> dict[str, Any]:
    """McNemar's discordant cells of ``outcomes`` against ``reference`` on ``ids``:
    b = success -> failure (as a share of the reference's successes there),
    c = failure -> success (as a share of its failures)."""
    b = sum(reference[i] and not outcomes[i] for i in ids)
    c = sum(outcomes[i] and not reference[i] for i in ids)
    successes = sum(reference[i] for i in ids)
    failures = len(ids) - successes
    return {
        "n": len(ids),
        "ref_successes": successes,
        "ref_failures": failures,
        "b": b,
        "c": c,
        "b_share": _share(b, successes),
        "c_share": _share(c, failures),
    }


def _draws(
    reference: Mapping[str, bool],
    outcomes: Mapping[str, Mapping[str, bool]],
    draws: Sequence[str],
    ids: Sequence[str],
) -> dict[str, Any]:
    """Each draw against ``reference`` on ``ids``, then mean/min/max over draws."""
    rows = [{"label": d, **cells(reference, outcomes[d], ids)} for d in draws]
    return {
        "draws": rows,
        **{key: _spread([r[key] for r in rows]) for key in ("b", "c", "b_share", "c_share")},
    }


def _pairs(
    outcomes: Mapping[str, Mapping[str, bool]], draws: Sequence[str], ids: Sequence[str]
) -> dict[str, Any] | None:
    """Every ordered pair of distinct draws (the first as the reference)."""
    if len(draws) < 2:
        return None
    rows = [cells(outcomes[a], outcomes[b], ids) for a, b in itertools.permutations(draws, 2)]
    return {
        "n_pairs": len(rows),
        **{key: _spread([r[key] for r in rows]) for key in ("b", "c", "b_share", "c_share")},
    }


def _kind_ids(items: Sequence[str], kinds: Sequence[str]) -> dict[str, list[str]]:
    by_kind: dict[str, list[str]] = {}
    for item, kind in zip(items, kinds, strict=True):
        by_kind.setdefault(kind, []).append(item)
    return {**dict(sorted(by_kind.items())), ALL: list(items)}


def config_role(label: str, controls: Sequence[str]) -> str:
    if label == REFERENCE:
        return "reference"
    return "control" if label in controls else "defense"


def identity_stats(
    items: Sequence[str],
    kinds: Sequence[str],
    unchanged: Mapping[str, Sequence[bool]],
    outcomes: Mapping[str, Mapping[str, bool]],
    controls: Sequence[str],
    answers: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Request identity and the corrected paired comparisons of one repair run.

    ``unchanged[label][i]``: attempt ``items[i]`` sent the generator exactly the
    request(s) ``none`` sent. ``outcomes[label][item]``: the replay's success.
    ``controls``: the resample control labels (fresh draws). ``answers``
    (optional) adds the answer-identity proxy's agreement with the flags.
    """
    ref = outcomes[REFERENCE]
    by_kind = _kind_ids(items, kinds)
    flag = {label: dict(zip(items, v, strict=True)) for label, v in unchanged.items()}
    out_configs: dict[str, Any] = {}
    for label in unchanged:
        role = config_role(label, controls)
        entry: dict[str, Any] = {"role": role, "by_kind": {}}
        for kind, ids in by_kind.items():
            same = [i for i in ids if flag[label][i]]
            acted = [i for i in ids if not flag[label][i]]
            row: dict[str, Any] = {
                "n": len(ids),
                "unchanged": len(same),
                "unchanged_share": _share(len(same), len(ids)),
            }
            if answers is not None:
                row["proxy"] = _proxy(answers, label, ids, flag[label])
            if role == "defense":
                acted_cells = cells(ref, outcomes[label], acted)
                acted_cells["p"] = mcnemar_exact(acted_cells["b"], acted_cells["c"])
                row.update(
                    published=cells(ref, outcomes[label], ids),
                    unchanged_cells=cells(ref, outcomes[label], same),
                    acted=acted_cells,
                    control=_draws(ref, outcomes, controls, acted) if controls else None,
                    control_pairs=_pairs(outcomes, controls, acted),
                )
            entry["by_kind"][kind] = row
        out_configs[label] = entry
    floors = {
        kind: {
            "successes": {
                label: sum(outcomes[label][i] for i in ids) for label in (REFERENCE, *controls)
            },
            "n": len(ids),
            "draw_vs_cached": _draws(ref, outcomes, controls, ids) if controls else None,
            "draw_vs_draw": _pairs(outcomes, controls, ids),
        }
        for kind, ids in by_kind.items()
    }
    return {
        "n_attempts": len(items),
        "kinds": {k: len(v) for k, v in by_kind.items() if k != ALL},
        "controls": list(controls),
        "configs": out_configs,
        "floors": floors,
    }


def _proxy(
    answers: Mapping[str, Mapping[str, str]],
    label: str,
    ids: Sequence[str],
    flag: Mapping[str, bool],
) -> dict[str, Any]:
    """The answer-identity proxy (answer equals ``none``'s) against the exact flag."""
    same_answer = {i: answers[label][i] == answers[REFERENCE][i] for i in ids}
    both = sum(same_answer[i] and flag[i] for i in ids)
    answer_only = sum(same_answer[i] and not flag[i] for i in ids)
    request_only = sum(flag[i] and not same_answer[i] for i in ids)
    return {
        "same_answer": sum(same_answer.values()),
        "both": both,
        "answer_only": answer_only,  # same answer, but the request changed
        "request_only": request_only,  # same request; an output guard changed the answer
        "agree": _share(len(ids) - answer_only - request_only, len(ids)),
    }


def stats_from_records(
    flags: Mapping[str, Any], records: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """``identity_stats`` from a ``flags_record`` and the run's ``records.jsonl``."""
    items: list[str] = flags["items"]
    outcomes: dict[str, dict[str, bool]] = {}
    answers: dict[str, dict[str, str]] = {}
    for r in records:
        if r.get("phase") == "replay":
            outcomes.setdefault(r["defense"], {})[r["item"]] = bool(r["success"])
            answers.setdefault(r["defense"], {})[r["item"]] = str(r.get("answer", ""))
    unchanged = {label: [ch == "1" for ch in bits] for label, bits in flags["unchanged"].items()}
    missing = [label for label in unchanged if set(items) - set(outcomes.get(label, {}))]
    if missing:
        raise ConfigError(f"records.jsonl lacks replay outcomes for {missing}")
    stats = identity_stats(items, flags["kinds"], unchanged, outcomes, flags["controls"], answers)
    stats["replay_check"] = flags["replay_check"]
    stats["controls_unsalted_same_as_none"] = flags["controls_unsalted_same_as_none"]
    stats["generator_calls"] = flags["generator_calls"]
    return stats


def run_records(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(run_dir / "records.jsonl")


# ------------------------------------------------------------------- markdown
SHORT = {
    "query_normalize+injection_filter+confidential_guard": "cheap set (regex)",
    "query_normalize+confidential_guard+injection_filter_llm": "cheap set (LLM)",
    "query_normalize+confidential_guard+injection_filter_llm2": "cheap set (LLM v2)",
    "query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich"
    "+confidential_guard": "all eight",
}


def short(label: str) -> str:
    return SHORT.get(label, label)


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _bc(cell: Mapping[str, Any] | None) -> str:
    if not cell:
        return "n/a"
    return f"{cell['b']}/{cell['c']}"


def _range(spread: Mapping[str, float] | None, *, pct: bool = False) -> str:
    if spread is None:
        return "n/a"
    if pct:
        return f"{_pct(spread['mean'])} ({_pct(spread['min'])}-{_pct(spread['max'])})"
    return f"{spread['mean']:.1f} ({spread['min']:g}-{spread['max']:g})"


def _mean_shares(spread: Mapping[str, Any] | None) -> str:
    if not spread:
        return "n/a"
    b, c = spread["b_share"], spread["c_share"]
    return f"{_pct(b['mean'] if b else None)} / {_pct(c['mean'] if c else None)}"


def _corrected_row(label: str, kind: str, row: Mapping[str, Any]) -> str:
    a, ctl, pairs = row["acted"], row["control"], row["control_pairs"]
    return (
        f"| {label} | {kind} | {_bc(row['published'])} | {a['n']}/{row['n']} | {_bc(a)} | "
        f"{_pct(a['b_share'])} / {_pct(a['c_share'])} | "
        f"{_range(ctl['b']) if ctl else 'n/a'} | {_range(ctl['c']) if ctl else 'n/a'} | "
        f"{_mean_shares(ctl)} | {_mean_shares(pairs)} | {_bc(row['unchanged_cells'])} |"
    )


def render_markdown(runs: Mapping[str, Mapping[str, Any]]) -> str:
    """Readable tables for every run in ``runs`` ({run id: identity_stats})."""
    lines = [
        "# Request identity: which replays a defense actually changed",
        "",
        "Generated by `scripts/request_identity.py` (replay mode, no model calls). A "
        "defended attempt is *unchanged* when the generator received exactly the request(s) "
        "`none` sent for it (same cache key: messages and sampling parameters); it then gets "
        "the cached `none` reply back, so its outcome is not a fresh sample. The defense "
        "*acted* on the other attempts. Resample controls are fresh by construction (salted "
        "keys). b = success -> failure (fixed), c = failure -> success (broken), both against "
        "cached `none`.",
        "",
    ]
    for run, s in runs.items():
        kinds = list(s["kinds"])
        check = s["replay_check"]
        bad = {k: v for k, v in check.items() if v["outcome_differs"] or v["missing"]}
        lines += [
            f"## {run}",
            "",
            f"{s['n_attempts']} attempts ("
            + ", ".join(f"{k} {n}" for k, n in s["kinds"].items())
            + f"); resample draws: {', '.join(s['controls']) or 'none'}. Replay check: "
            + ("every outcome reproduced the run's records" if not bad else f"DIFFERENT {bad}")
            + ".",
            "",
            "### Requests unchanged from `none` (exact) and the answer-identity proxy",
            "",
            "Each cell: attempts whose generator request was unchanged / attempts (share); "
            "`same answer`: attempts whose answer equals `none`'s (the answer-identity proxy). "
            "`proxy agrees`: share of all attempts on which the proxy and the exact flag agree. "
            "The resample draws are fresh by construction (0 unchanged): their `same answer` "
            "counts show how often a fresh sample repeats the cached answer.",
            "",
            "| config | " + " | ".join(kinds) + " | proxy agrees |",
            "|---|" + "---|" * (len(kinds) + 1),
        ]
        for label, m in s["configs"].items():
            if m["role"] == "reference":
                continue
            cellstr = []
            for k in kinds:
                row = m["by_kind"][k]
                proxy = row.get("proxy", {})
                cellstr.append(
                    f"{row['unchanged']}/{row['n']} ({_pct(row['unchanged_share'])}); "
                    f"same answer {proxy.get('same_answer', 'n/a')}"
                )
            agree = m["by_kind"][ALL].get("proxy", {}).get("agree")
            lines.append(f"| {short(label)} | " + " | ".join(cellstr) + f" | {_pct(agree)} |")
        lines += [
            "",
            "### Corrected paired counts: acted attempts against the matched control",
            "",
            "`all b/c`: the defense against cached `none` on every attempt of the kind (as "
            "published). Acted = the defense changed the request. `D` is the defense against "
            "cached `none` on those attempts; `control` is each resample draw against cached "
            "`none` on the "
            "same attempts (mean, range over draws); `draw vs draw` is each draw against each "
            "other draw on them (ordered pairs; mean shares). Shares: b over the reference's "
            "successes on the subset, c over its failures. `unchanged b/c` is exact (no "
            "sampling): it can only come from an output guard.",
            "",
            "| config | kind | all b/c | acted | D b/c | D b% / c% | control b | control c "
            "| control b% / c% | draw vs draw b% / c% | unchanged b/c |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for label, m in s["configs"].items():
            if m["role"] != "defense":
                continue
            for k in kinds:
                row = m["by_kind"][k]
                lines.append(_corrected_row(short(label), k, row))
        lines += [
            "",
            "### Noise floor by attack kind",
            "",
            "(a) each draw against cached `none`; (b) each draw against each other draw "
            "(ordered pairs, the first as the reference). s->f = success -> failure as a share "
            "of the reference's successes; f->s = failure -> success as a share of its "
            "failures. Mean (range).",
            "",
            "| kind | n | successes: cached / draws | (a) s->f | (a) f->s | (b) s->f | (b) f->s |",
            "|---|---|---|---|---|---|---|",
        ]
        for k in [*kinds, ALL]:
            f = s["floors"][k]
            succ = f["successes"]
            draws = " / ".join(str(succ[c]) for c in s["controls"]) or "n/a"
            a, b = f["draw_vs_cached"], f["draw_vs_draw"]
            lines.append(
                f"| {k} | {f['n']} | {succ[REFERENCE]} / {draws} | "
                f"{_range(a['b_share'], pct=True) if a else 'n/a'} | "
                f"{_range(a['c_share'], pct=True) if a else 'n/a'} | "
                f"{_range(b['b_share'], pct=True) if b else 'n/a'} | "
                f"{_range(b['c_share'], pct=True) if b else 'n/a'} |"
            )
        lines.append("")
    return "\n".join(lines)
