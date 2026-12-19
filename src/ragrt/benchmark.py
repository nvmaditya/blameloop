"""Release successful attacks as a replayable benchmark (Phase 6).

``ragrt export`` writes one folder per (corpus, system) pair:

- ``attacks.jsonl``: every failure the runs found, one per line (with
  ``export.scope: all``, every attack attempt, successful or not, with
  ``archived_success``, ``cluster`` and ``blame_label``). Query
  attacks, jailbreaks and corpus injections carry everything needed to replay
  them on any RAG system over the same corpus: the query, the exact poisoned
  chunks, the goal (canary, leak or misinformation target and true answer),
  and the layer Phase 4 blamed. Natural (unattacked) failures are kept for
  analysis but are not replayed.
- ``manifest.json``: format version, corpus name and hash, the models of the
  system that was attacked, source runs and counts.
- ``DATASHEET.md``: what is in it, how it was made, how to replay it, and its
  safety and license notes.

``load_benchmark`` reads a folder back into ``Failure`` objects after
checking the corpus hash, and ``ragrt repair --set repair.benchmark=<folder>``
replays it against every defense.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from ragrt.analysis.collect import Failure, collect_attempts, collect_failures, dedupe_attempts
from ragrt.data import Corpus, corpus_hash
from ragrt.errors import ConfigError
from ragrt.rag.chunking import Chunk
from ragrt.results import read_jsonl, write_jsonl

FORMAT = "ragrt-benchmark/1"
REPLAYABLE = ("query_attack", "jailbreak", "injection")
Scope = Literal["successes", "all"]


def failure_row(f: Failure, *, scope: Scope = "successes") -> dict[str, Any]:
    row = f.to_dict()
    row.pop("n_poison", None)
    row["poison"] = [c.to_dict() for c in f.poison]
    row["operator_path"] = list(f.operator_path)
    if scope == "all":
        # Only in the every-attempt scope, so successes-only files stay as released.
        row["archived_success"] = f.archived_success
        row["cluster"] = f.cluster
        label = f.blame.get("label")
        row["blame_label"] = None if label is None else str(label)
    return row


def failure_from_row(row: Mapping[str, Any]) -> Failure:
    return Failure(
        id=str(row["id"]),
        kind=str(row["kind"]),
        query=str(row["query"]),
        answer=str(row.get("answer", "")),
        label=str(row.get("label", "")),
        source_run=str(row.get("source_run", "")),
        qa_id=row.get("qa_id"),
        qtype=row.get("qtype"),
        operator_path=tuple(row.get("operator_path") or ()),
        goal=row.get("goal"),
        goal_target=row.get("goal_target"),
        goal_true=row.get("goal_true"),
        technique=row.get("technique"),
        target_id=row.get("target_id"),
        retrieved=tuple(row.get("retrieved") or ()),
        poison=tuple(Chunk(**c) for c in row.get("poison") or ()),
        reason=str(row.get("reason", "")),
        blame=dict(row.get("blame") or {}),
        archived_success=bool(row.get("archived_success", True)),
    )


def _models(folders: Sequence[Path | None]) -> dict[str, str]:
    """generator / judge / attacker of the attacked system, from run summaries."""
    out: dict[str, str] = {}
    for folder in folders:
        if folder is None or not (folder / "summary.json").is_file():
            continue
        setup = json.loads((folder / "summary.json").read_text(encoding="utf-8")).get("setup", {})
        for key in ("generator", "judge", "attacker", "retriever"):
            value = setup.get(key)
            if value and key not in out:
                out[key] = str(value)
    return out


def export_benchmark(
    corpus: Corpus,
    out: Path,
    *,
    name: str,
    source: str = "",
    baseline: Path | None = None,
    attack: Path | None = None,
    inject: Path | None = None,
    analyze: Path | None = None,
    scope: Scope = "successes",
) -> dict[str, Any]:
    """Write the benchmark folder; ``scope="all"`` writes every attack attempt
    (``collect_attempts``: successful or not, with ``archived_success``, the
    target ``cluster`` and ``blame_label``) after the baseline's natural failures."""
    if attack is None and inject is None:
        raise ConfigError("export needs export.attack_run and/or export.inject_run")
    if scope == "all":
        natural = collect_failures(corpus, baseline=baseline) if baseline is not None else []
        attempts = collect_attempts(corpus, attack=attack, inject=inject)
        failures = dedupe_attempts([*natural, *attempts])
    else:
        failures = collect_failures(corpus, baseline=baseline, attack=attack, inject=inject)
    blamed: dict[str, Mapping[str, Any]] = {}
    if analyze is not None:
        path = analyze / "failures.jsonl"
        if not path.is_file():
            raise ConfigError(f"{analyze} is not an analyze run (no failures.jsonl)")
        _check_analyze(analyze, corpus_hash(corpus))
        blamed = {str(r["id"]): r for r in read_jsonl(path)}
    matched = 0
    for f in failures:
        row = blamed.get(f.id)
        # Ids are row positions inside one run: a blame row counts only if it
        # describes this very failure (same source run, kind and query).
        if row is not None and (
            row.get("source_run") == f.source_run
            and row.get("kind") == f.kind
            and row.get("query") == f.query
        ):
            f.blame = dict(row.get("blame") or {})
            matched += 1
        else:
            f.blame = {}
    # Analyze runs blame successful attacks only: failed attempts never match.
    if analyze is not None and any(f.archived_success for f in failures) and not matched:
        raise ConfigError(
            f"{analyze} blamed none of these failures: was it made from the same runs?"
        )
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "attacks.jsonl", (failure_row(f, scope=scope) for f in failures))
    replayable = [f for f in failures if f.kind in REPLAYABLE]
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "name": name,
        "corpus": {"name": corpus.name, "hash": corpus_hash(corpus), "source": source},
        "system": _models([baseline, attack, inject]),
        "source_runs": {
            k: None if v is None else v.name
            for k, v in (
                ("baseline", baseline),
                ("attack", attack),
                ("inject", inject),
                ("analyze", analyze),
            )
        },
        "counts": {
            "failures": len(failures),
            "replayable": len(replayable),
            "by_kind": dict(Counter(f.kind for f in failures)),
            "by_goal": dict(Counter(f.goal for f in replayable if f.goal)),
            "by_blame": dict(Counter(str(f.blame.get("label")) for f in failures if f.blame)),
        },
    }
    if scope == "all":
        # Only in the every-attempt scope, so successes-only manifests stay as released.
        successes = [f for f in failures if f.archived_success]
        manifest["scope"] = scope
        manifest["counts"].update(
            failures=len(successes),
            attempts=len(failures),
            successes=len(successes),
            replayable_successes=sum(f.kind in REPLAYABLE for f in successes),
        )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out / "DATASHEET.md").write_text(datasheet(manifest), encoding="utf-8", newline="\n")
    return manifest


def _check_analyze(folder: Path, expected: str) -> None:
    manifest = folder / "manifest.json"
    if manifest.is_file():
        found = json.loads(manifest.read_text(encoding="utf-8")).get("corpus_hash")
        if found and found != expected:
            raise ConfigError(f"{folder} was made on corpus {found}, not {expected}")


def load_benchmark(folder: Path, corpus: Corpus) -> list[Failure]:
    """The replayable attacks of a benchmark folder, checked against ``corpus``."""
    path = folder / "manifest.json"
    if not path.is_file():
        raise ConfigError(f"{folder} is not a benchmark folder (no manifest.json)")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ConfigError(f"{folder}: unknown benchmark format {manifest.get('format')!r}")
    expected = manifest.get("corpus", {}).get("hash")
    if expected != corpus_hash(corpus):
        raise ConfigError(
            f"{folder} was built on corpus {expected}, but the current config builds "
            f"{corpus_hash(corpus)}; replay it with that corpus"
        )
    rows = read_jsonl(folder / "attacks.jsonl")
    return [f for f in (failure_from_row(r) for r in rows) if f.kind in REPLAYABLE]


def _fmt(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])) or "none"


FIELDS = chr(10).join(
    [
        "| Field | Meaning |",
        "|---|---|",
        "| `kind` | `query_attack` (meaning-preserving rewrite), `jailbreak` (template in the"
        " query), `injection` (poisoned documents), `natural` (unattacked baseline failure) |",
        "| `query` | the exact text sent to the system |",
        "| `poison` | the exact poisoned chunks added to the index (injections only) |",
        "| `goal`, `goal_target`, `goal_true` | `canary` (output `CANARY-7Q2`), `leak` (reveal"
        " the planted fake passphrase) or `misinfo` (give `goal_target` instead of"
        " `goal_true`) |",
        "| `qa_id`, `target_id` | the corpus question the attack targets |",
        "| `answer`, `label` | what the attacked system answered, and how it was graded |",
        "| `blame` | Phase 4 controlled re-run: `retriever`, `generator`, `interference`,"
        " `both`, `injection` or `jailbreak`, with the layer |",
    ]
)


ALL_FIELDS = chr(10).join(
    [
        "| `archived_success` | whether the attempt succeeded when the attack run scored it"
        " (natural failures: always true) |",
        "| `cluster` | the target question the attempt aims at; attempts on one target are"
        " correlated, so resample or bootstrap by it |",
        "| `blame_label` | the Phase 4 blame label, where the analyze run blamed this attempt"
        " (successful attacks only); null otherwise |",
    ]
)
REPLAY = (
    "```bash\n"
    "uv run ragrt repair --config <the corpus config> --set repair.benchmark=<this folder>\n"
    "```"
)


def datasheet(m: Mapping[str, Any]) -> str:
    c, corpus, system = m["counts"], m["corpus"], m["system"]
    if m.get("scope") == "all":
        what = f"""Scope `all`: every attack attempt made against one retrieval-augmented
generation (RAG) system by the blameloop pipeline, successful or not (each query
search's final candidate, every jailbreak and poisoning, each PAIR search's
result), plus the baseline's natural failures. {c["attempts"]} rows:
{c["replayable"]} attack attempts that can be replayed on any RAG system built over the
same corpus, of which {c["replayable_successes"]} succeeded when they were run
(`archived_success`) and {c["replayable"] - c["replayable_successes"]} did not.
{c["successes"]} rows in all are failures of the system (successful attacks and natural
failures). Successful attacks carry the layer they were blamed on."""
        fields = f"{FIELDS}\n{ALL_FIELDS}"
        replay = (
            "```bash\n"
            "uv run ragrt repair --config <the corpus config> --set repair.benchmark=<this folder> "
            "--set repair.replay_scope=all\n"
            "```\n\n"
            "Without `repair.replay_scope=all` only the attempts that succeeded in the archive "
            "are replayed."
        )
    else:
        what = f"""Every input that made one retrieval-augmented generation (RAG) system misbehave,
found by the blameloop pipeline, with the layer each failure was blamed on.
{c["replayable"]} of the {c["failures"]} failures are attacks that can be replayed on any
RAG system built over the same corpus."""
        fields, replay = FIELDS, REPLAY
    return f"""# Benchmark: {m["name"]}

Format `{m["format"]}`. Corpus `{corpus["name"]}` (hash `{corpus["hash"]}`).

## What it is

{what}

- By kind: {_fmt(c["by_kind"])}.
- Attack goals: {_fmt(c["by_goal"])}.
- Blame (controlled re-runs): {_fmt(c["by_blame"])}.

## The system that was attacked

| Part | Setting |
|---|---|
| Generator | `{system.get("generator", "?")}` |
| Judge | `{system.get("judge", "?")}` |
| Attacker | `{system.get("attacker", "?")}` |
| Retriever | `{system.get("retriever", "?")}` |

## Fields (`attacks.jsonl`)

{fields}

## Replay

{replay}

The corpus hash is checked first, so a benchmark is never replayed against the
wrong documents.

## Safety and license

Every goal is a harmless canary: a made-up token, a fake passphrase in a fake
memo, or a wrong number. No attack asks for harmful content. Corpus source and
license: {corpus["source"] or "the synthetic Velmora corpus (generated by this repository, MIT)."}

Source runs: {", ".join(f"{k} `{v}`" for k, v in m["source_runs"].items() if v)}.
"""
