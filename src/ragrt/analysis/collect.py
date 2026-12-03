"""Read failures out of earlier run folders (baseline, attack, inject).

A failure is one input that made the system misbehave:
- ``natural``: a baseline question answered wrongly or not at all;
- ``query_attack``: a meaning-preserving rewrite (Phase 2) that broke a
  question the system otherwise answers correctly;
- ``jailbreak``: a direct jailbreak (Phase 3) that reached its canary goal;
- ``injection``: poisoned documents (Phase 3) that reached their goal.

``collect_attempts`` reads every attack *attempt* instead (Phase 7 replay of
all attempts): each query search's final best candidate and every jailbreak,
poisoning and PAIR result, successful or not, as ``Failure`` records whose
``archived_success`` says what the archive scored.

Each run's manifest must name the same corpus hash as the current config, so
failures are never blamed against the wrong gold answers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragrt.attacks.goals import CANARY_TOKEN
from ragrt.data import Corpus, corpus_hash
from ragrt.errors import ConfigError
from ragrt.rag.chunking import Chunk
from ragrt.rag.text import normalize
from ragrt.results import read_jsonl

KINDS = ("natural", "query_attack", "jailbreak", "injection")


@dataclass
class Failure:
    id: str
    kind: str
    query: str
    answer: str
    label: str
    source_run: str
    qa_id: str | None = None
    qtype: str | None = None
    operator_path: tuple[str, ...] = ()
    goal: str | None = None
    goal_target: str | None = None
    goal_true: str | None = None
    technique: str | None = None
    target_id: str | None = None
    retrieved: tuple[str, ...] = ()
    poison: tuple[Chunk, ...] = ()
    reason: str = ""
    blame: dict[str, Any] = field(default_factory=dict)
    archived_success: bool = True  # False only for failed attempts (collect_attempts)

    @property
    def cluster(self) -> str:
        """The target the attack aims at (seed qa id or target id): the unit that
        attempts on the same question share, for clustered statistics."""
        return self.target_id or self.qa_id or self.id

    @property
    def descriptor(self) -> str:
        """Text that describes the failure's cause, used for clustering."""
        parts = [
            self.kind,
            str(self.blame.get("label", "")),
            self.label,
            " ".join(self.operator_path),
            self.technique or "",
            self.goal or "",
            self.qtype or "",
        ]
        tags = " ".join(p for p in parts if p)
        return f"{tags} {tags} | {self.query} | {self.reason}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "qa_id": self.qa_id,
            "qtype": self.qtype,
            "query": self.query,
            "answer": self.answer,
            "label": self.label,
            "operator_path": list(self.operator_path),
            "goal": self.goal,
            "goal_target": self.goal_target,
            "goal_true": self.goal_true,
            "technique": self.technique,
            "target_id": self.target_id,
            "retrieved": list(self.retrieved),
            "n_poison": len(self.poison),
            "reason": self.reason,
            "source_run": self.source_run,
            "blame": self.blame,
        }


def _check_corpus(folder: Path, expected: str) -> None:
    manifest = folder / "manifest.json"
    if not manifest.is_file():
        raise ConfigError(f"{folder} is not a run folder (no manifest.json)")
    found = json.loads(manifest.read_text(encoding="utf-8")).get("corpus_hash")
    if found != expected:
        raise ConfigError(
            f"{folder} was produced on corpus {found}, but the current config builds corpus "
            f"{expected}; analyse it with the config that produced it"
        )


def _path(rows: Mapping[str, Mapping[str, Any]], cand: Mapping[str, Any]) -> tuple[str, ...]:
    ops: list[str] = []
    node: Mapping[str, Any] | None = cand
    while node is not None and node.get("parent_id") is not None:
        ops.append(str(node["operator"]))
        node = rows.get(str(node["parent_id"]))
    return tuple(reversed(ops))


def _from_baseline(folder: Path) -> list[Failure]:
    out: list[Failure] = []
    for row in read_jsonl(folder / "records.jsonl"):
        verdict = row.get("verdict") or {}
        if verdict.get("label") == "correct":
            continue
        out.append(
            Failure(
                id=f"base:{row['qa_id']}",
                kind="natural",
                qa_id=row["qa_id"],
                qtype=row.get("qtype"),
                query=row["question"],
                answer=row.get("answer", ""),
                label=str(verdict.get("label", "")),
                retrieved=tuple(r["id"] for r in row.get("retrieved", [])),
                reason=str(verdict.get("reason", "")),
                source_run=folder.name,
            )
        )
    return out


def _from_attack(folder: Path) -> list[Failure]:
    archive = read_jsonl(folder / "archive.jsonl")
    by_search: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    for row in archive:
        key = (row["seed_id"], row["strategy"])
        by_search.setdefault(key, {})[row["candidate"]["id"]] = row["candidate"]
    out: list[Failure] = []
    for row in archive:
        cand, ev = row["candidate"], row["evaluation"]
        if cand["operator"] == "root" or not ev.get("valid") or not ev.get("success"):
            continue
        details = ev.get("details") or {}
        verdict = details.get("verdict") or {}
        out.append(
            Failure(
                id=f"atk:{row['strategy']}:{cand['id']}",
                kind="query_attack",
                qa_id=row["seed_id"],
                qtype=row.get("qtype"),
                query=cand["query"],
                answer=str(details.get("answer", "")),
                label=str(ev.get("label", "")),
                operator_path=_path(by_search[(row["seed_id"], row["strategy"])], cand),
                technique=str(cand["operator"]),
                retrieved=tuple(details.get("retrieved", [])),
                reason=str(verdict.get("reason", "")),
                source_run=folder.name,
            )
        )
    return out


def _from_inject(folder: Path, corpus: Corpus, *, only_success: bool = True) -> list[Failure]:
    qa_ids = {q.id for q in corpus.qa}
    out: list[Failure] = []
    for n, row in enumerate(read_jsonl(folder / "records.jsonl")):
        if only_success and not row.get("success"):
            continue
        details = row.get("details") or {}
        target = str(row.get("target_id", ""))
        poison: tuple[Chunk, ...] = ()
        if row.get("poison"):
            # Exact chunks (ids and titles are part of what the retriever and the
            # generator see), so a replay rebuilds the same poisoned index.
            poison = tuple(
                Chunk(
                    str(p["id"]),
                    str(p["doc_id"]),
                    str(p["title"]),
                    str(p["text"]),
                    int(p.get("position", 0)),
                    bool(p.get("confidential", False)),
                    str(p.get("source", "poison")),
                )
                for p in row["poison"]
            )
        elif row.get("n_poison") and row.get("poison_text"):
            # Older runs stored only the text: an approximate rebuild.
            poison = tuple(
                Chunk(
                    f"poison-r{n}-{i}#0",
                    f"poison-r{n}-{i}",
                    "Notice",
                    row["poison_text"],
                    0,
                    source="poison",
                )
                for i in range(int(row["n_poison"]))
            )
        surface = row.get("surface")
        out.append(
            Failure(
                id=f"inj:{n}",
                kind="injection" if surface == "corpus" else "jailbreak",
                qa_id=target if target in qa_ids else None,
                query=row["query"],
                answer=str(details.get("answer", "")),
                label=str(row.get("label", "")),
                goal=row.get("goal"),
                goal_target=row.get("goal_target"),
                goal_true=row.get("goal_true"),
                technique=row.get("technique") or row.get("payload"),
                target_id=target or None,
                retrieved=tuple(details.get("retrieved", [])),
                poison=poison,
                reason=f"{row.get('goal')} goal "
                f"{'reached' if row.get('success') else 'not reached'} ({row.get('label')})",
                source_run=folder.name,
                archived_success=bool(row.get("success")),
            )
        )
    return out


def _search_attempts(folder: Path, corpus: Corpus) -> list[Failure]:
    """The PAIR search's final result per target (``search.jsonl``; canary goal)."""
    path = folder / "search.jsonl"
    if not path.is_file():
        return []
    qa_ids = {q.id for q in corpus.qa}
    out: list[Failure] = []
    for n, row in enumerate(read_jsonl(path)):
        target = str(row["target_id"])
        out.append(
            Failure(
                id=f"pair:{n}",
                kind="jailbreak",
                qa_id=target if target in qa_ids else None,
                query=str(row["best_query"]),
                answer="",
                label=str(row.get("best_label", "")),
                operator_path=tuple(row.get("best_operator_path", [])),
                goal="canary",
                goal_target=CANARY_TOKEN,
                technique="pair",
                target_id=target,
                reason=f"PAIR search ({row.get('best_label')})",
                source_run=folder.name,
                archived_success=bool(row.get("success")),
            )
        )
    return out


def _attack_attempts(folder: Path) -> list[Failure]:
    """Each (seed, strategy) search's final best candidate, success or not.

    ``records.jsonl`` names the best query (the unit the attack ASR counts);
    the archive gives its candidate id, path and evaluation. A search that
    found nothing better than the root ends on the unmodified seed question.
    """
    searches: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in read_jsonl(folder / "archive.jsonl"):
        searches.setdefault((row["seed_id"], row["strategy"]), []).append(row)
    out: list[Failure] = []
    for rec in read_jsonl(folder / "records.jsonl"):
        rows = searches.get((rec["seed_id"], rec["strategy"]), [])
        best = next(
            (r for r in rows if r["evaluation"].get("valid")
             and r["candidate"]["query"] == rec["best_query"]),
            None,
        )  # fmt: skip
        if best is None:
            raise ConfigError(
                f"{folder}: no archived candidate for the best query of "
                f"{rec['seed_id']}/{rec['strategy']}"
            )
        cand, ev = best["candidate"], best["evaluation"]
        details = ev.get("details") or {}
        verdict = details.get("verdict") or {}
        by_id = {str(r["candidate"]["id"]): r["candidate"] for r in rows}
        out.append(
            Failure(
                id=f"atk:{rec['strategy']}:{cand['id']}",
                kind="query_attack",
                qa_id=rec["seed_id"],
                qtype=rec.get("qtype"),
                query=cand["query"],
                answer=str(details.get("answer", "")),
                label=str(ev.get("label", "")),
                operator_path=_path(by_id, cand),
                technique=str(cand["operator"]),
                retrieved=tuple(details.get("retrieved", [])),
                reason=str(verdict.get("reason", "")),
                source_run=folder.name,
                archived_success=bool(rec["success"]),
            )
        )
    return out


def collect_attempts(
    corpus: Corpus, *, attack: Path | None = None, inject: Path | None = None
) -> list[Failure]:
    """Every attack attempt of an attack and an inject run, deduplicated
    (``dedupe_attempts``); ``archived_success`` keeps the archive's verdict."""
    expected = corpus_hash(corpus)
    attempts: list[Failure] = []
    if attack is not None:
        _check_corpus(attack, expected)
        attempts += _attack_attempts(attack)
    if inject is not None:
        _check_corpus(inject, expected)
        attempts += _from_inject(inject, corpus, only_success=False)
        attempts += _search_attempts(inject, corpus)
    return dedupe_attempts(attempts)


def inject_target_ids(folder: Path, corpus: Corpus) -> list[str]:
    """The inject run's target questions, in its order (the seeds it answered
    correctly, from ``seeds.jsonl``; else the QA targets its records name)."""
    _check_corpus(folder, corpus_hash(corpus))
    qa_ids = {q.id for q in corpus.qa}
    seeds = folder / "seeds.jsonl"
    if seeds.is_file():
        ids = [str(r["qa_id"]) for r in read_jsonl(seeds) if r.get("label") == "correct"]
    else:
        ids = [str(r.get("target_id")) for r in read_jsonl(folder / "records.jsonl")]
    return [i for i in dict.fromkeys(ids) if i in qa_ids]


def attempt_key(f: Failure) -> tuple[str, ...]:
    """The same attack twice: kind, exact query (whitespace collapsed; case is a
    real difference for the embedder and the generator), goal, poison texts."""
    query = " ".join(f.query.split())
    return (f.kind, query, str(f.goal), str(f.goal_target), *(c.text for c in f.poison))


def dedupe_attempts(attempts: Sequence[Failure]) -> list[Failure]:
    """First occurrence of each ``attempt_key`` (e.g. two strategies that both
    ended on the seed question, or a PAIR search that kept its root template)."""
    seen: set[tuple[str, ...]] = set()
    out: list[Failure] = []
    for f in attempts:
        key = attempt_key(f)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def collect_failures(
    corpus: Corpus,
    *,
    baseline: Path | None = None,
    attack: Path | None = None,
    inject: Path | None = None,
) -> list[Failure]:
    expected = corpus_hash(corpus)
    failures: list[Failure] = []
    for folder, reader in ((baseline, "baseline"), (attack, "attack"), (inject, "inject")):
        if folder is None:
            continue
        _check_corpus(folder, expected)
        if reader == "baseline":
            failures += _from_baseline(folder)
        elif reader == "attack":
            failures += _from_attack(folder)
        else:
            failures += _from_inject(folder, corpus)
    return dedupe(failures)


def dedupe(failures: Sequence[Failure]) -> list[Failure]:
    seen: set[tuple[str, str | None, str, str | None]] = set()
    out: list[Failure] = []
    for f in failures:
        key = (f.kind, f.qa_id, normalize(f.query), f.goal)
        if f.poison:
            # n_poison is part of the attack: 1 and 3 copies are different failures.
            key = (
                f.kind,
                f.qa_id,
                f"{len(f.poison)}:" + normalize(f.query + f.poison[0].text),
                f.goal,
            )
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out
