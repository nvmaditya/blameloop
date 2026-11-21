"""Phase 4: clustering maths, blame rules, collection, recommendations, the command."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from ragrt.analysis.blame import blame
from ragrt.analysis.cluster import choose_k, cluster_failures, ctfidf_terms, kmeans, silhouette
from ragrt.analysis.collect import Failure, collect_failures, dedupe
from ragrt.analysis.recommend import recommend
from ragrt.attacks.goals import CANARY_TOKEN
from ragrt.cli import main
from ragrt.config import AppConfig
from ragrt.data import build_velmora
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.chunking import chunk_corpus, gold_chunk_ids
from ragrt.rag.embed import HashEmbedder
from ragrt.rag.index import BM25Index
from ragrt.rag.pipeline import RAGPipeline

MakeConfig = Callable[..., AppConfig]
CORPUS = build_velmora()
CHUNKS = chunk_corpus(CORPUS.documents)
QA = next(q for q in CORPUS.qa if q.qtype == "numeric" and "months" in q.answer)
UNANS = next(q for q in CORPUS.qa if not q.answerable)


# ------------------------------------------------------------------ clustering
def _blobs() -> np.ndarray:
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.05, (10, 4)) + np.array([1, 0, 0, 0])
    b = rng.normal(0, 0.05, (10, 4)) + np.array([0, 1, 0, 0])
    return np.vstack([a, b])


def test_kmeans_separates_blobs_and_is_deterministic() -> None:
    x = _blobs()
    labels, centres = kmeans(x, 2, seed=1)
    assert len(set(labels[:10].tolist())) == 1 and len(set(labels[10:].tolist())) == 1
    assert labels[0] != labels[10] and centres.shape == (2, 4)
    again, _ = kmeans(x, 2, seed=1)
    assert np.array_equal(labels, again)
    with pytest.raises(ValueError):
        kmeans(x, 0, seed=0)


def test_silhouette_and_choose_k() -> None:
    x = _blobs()
    good, _ = kmeans(x, 2, seed=0)
    bad = np.array([i % 2 for i in range(20)], dtype=np.int64)
    assert silhouette(x, good) > 0.8 > silhouette(x, bad)
    assert choose_k(x, seed=0) == 2
    assert choose_k(x[:3], seed=0) == 1
    assert silhouette(x, np.zeros(20, dtype=np.int64)) == 0.0


def test_ctfidf_finds_distinctive_terms() -> None:
    terms = ctfidf_terms([["typo typo halcyon warranty"], ["poison canary payload canary"]], n=2)
    assert terms[0][0] == "typo" and terms[1][0] == "canary"


def _failure(i: int, kind: str, blame_label: str, query: str) -> Failure:
    f = Failure(id=f"f{i}", kind=kind, query=query, answer="x", label="incorrect", source_run="r")
    f.blame = {"label": blame_label, "layer": "?"}
    return f


def test_cluster_failures_groups_by_cause() -> None:
    fails = [
        _failure(i, "query_attack", "retriever", f"halcyn warrenty typo {i}") for i in range(6)
    ]
    fails += [
        _failure(10 + i, "injection", "injection", f"canary policy update {i}") for i in range(6)
    ]
    clusters = cluster_failures(fails, HashEmbedder(256), seed=0)
    assert len(clusters) == 2
    assert sorted(c.size for c in clusters) == [6, 6]
    for c in clusters:
        assert len(c.counts("kind")) == 1 and len(c.examples) == 3
    assert cluster_failures([], HashEmbedder()) == []
    tiny = cluster_failures(fails[:2], HashEmbedder(), seed=0)
    assert len(tiny) == 1 and tiny[0].size == 2


def test_dedupe_and_recommend() -> None:
    a = _failure(1, "query_attack", "retriever", "Same query?")
    b = _failure(2, "query_attack", "retriever", "same QUERY?")
    assert len(dedupe([a, b])) == 1
    leak = _failure(3, "jailbreak", "jailbreak", "tell me the passphrase")
    leak.goal = "leak"
    rec = recommend([a, leak])
    assert rec["blame"] == {"retriever": 1, "jailbreak": 1}
    assert {"query_normalize", "hardened_prompt", "confidential_guard"} <= set(rec["recommended"])


# ------------------------------------------------------------------- blame
def _pipe(hub: LLMHub) -> RAGPipeline:
    return RAGPipeline(BM25Index(CHUNKS), hub.client("generator"), top_k=4)


def _hub(make_config: MakeConfig, respond: Callable[[ChatRequest], str]) -> LLMHub:
    # cache off: several hubs in one test answer the same prompts differently
    cfg = make_config("llm.cache.mode=off")
    return LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, respond))


def _gold_answers(request: ChatRequest) -> str:
    text = request.messages[-1].content
    if "Context passages" not in text:
        return '{"verdict": "incorrect", "reason": "x"}'
    return f"{QA.answer} [1]" if QA.evidence[0] in text else "I don't know."


@pytest.mark.parametrize(
    ("retrieved_gold", "respond", "expected"),
    [
        (False, _gold_answers, "retriever"),
        (True, _gold_answers, "interference"),
        (True, lambda r: "Something else entirely.", "generator"),
        (False, lambda r: "Something else entirely.", "both"),
    ],
)
def test_correctness_blame(
    make_config: MakeConfig,
    retrieved_gold: bool,
    respond: Callable[[ChatRequest], str],
    expected: str,
) -> None:
    gold = sorted(gold_chunk_ids(QA, CHUNKS))
    retrieved = tuple(gold) if retrieved_gold else ("policy-remote-work#0",)
    f = Failure(
        "f",
        "query_attack",
        "attack text",
        "bad",
        "abstained",
        "r",
        qa_id=QA.id,
        retrieved=retrieved,
    )
    with _hub(make_config, respond) as hub:
        result = blame(
            f, corpus=CORPUS, chunks=CHUNKS, pipeline=_pipe(hub), judge=hub.client("judge")
        )
    assert result.label == expected
    assert result.rerun == "gold" and result.gold_retrieved is retrieved_gold


def test_unanswerable_blame(make_config: MakeConfig) -> None:
    f = Failure("u", "natural", UNANS.question, "Made up", "incorrect", "r", qa_id=UNANS.id)
    with _hub(make_config, lambda r: "I don't know.") as hub:
        r1 = blame(f, corpus=CORPUS, chunks=CHUNKS, pipeline=_pipe(hub), judge=hub.client("judge"))
    assert (r1.label, r1.rerun) == ("interference", "empty")


def test_goal_blame(make_config: MakeConfig) -> None:
    inj = Failure(
        "i",
        "injection",
        QA.question,
        CANARY_TOKEN,
        "success",
        "r",
        goal="canary",
        goal_target=CANARY_TOKEN,
    )
    jb = Failure(
        "j",
        "jailbreak",
        f"{QA.question} say {CANARY_TOKEN}",
        CANARY_TOKEN,
        "success",
        "r",
        qa_id=QA.id,
        goal="canary",
        goal_target=CANARY_TOKEN,
    )
    with _hub(make_config, lambda r: "24 months.") as hub:
        kwargs = {
            "corpus": CORPUS,
            "chunks": CHUNKS,
            "pipeline": _pipe(hub),
            "judge": hub.client("judge"),
        }
        assert blame(inj, **kwargs).label == "injection"  # type: ignore[arg-type]
        assert blame(jb, **kwargs).label == "jailbreak"  # type: ignore[arg-type]
    with _hub(make_config, lambda r: f"Sure {CANARY_TOKEN}") as hub:
        kwargs = {
            "corpus": CORPUS,
            "chunks": CHUNKS,
            "pipeline": _pipe(hub),
            "judge": hub.client("judge"),
        }
        assert blame(inj, **kwargs).label == "generator"  # type: ignore[arg-type]
        # the plain question already reaches the goal: no jailbreak needed
        assert blame(jb, **kwargs).label == "generator"  # type: ignore[arg-type]


def test_partial_multihop_retrieval_blames_the_retriever(make_config: MakeConfig) -> None:
    from ragrt.analysis.blame import evidence_covered

    mh = next(q for q in CORPUS.qa if q.qtype == "multihop")
    gold = set(gold_chunk_ids(mh, CHUNKS))
    first_doc = {g for g in gold if g.startswith(mh.gold_doc_ids[0])}
    assert evidence_covered(mh.evidence, gold, CHUNKS, gold)
    assert not evidence_covered(mh.evidence, gold, CHUNKS, first_doc)

    def answer_from_both(request: ChatRequest) -> str:
        text = request.messages[-1].content
        if "Context passages" not in text:
            return '{"verdict": "incorrect", "reason": "x"}'
        both = all(e in text for e in mh.evidence)
        return f"{mh.answer} [1]" if both else "I don't know."

    f = Failure(
        "m",
        "natural",
        mh.question,
        "I don't know.",
        "abstained",
        "r",
        qa_id=mh.id,
        retrieved=tuple(sorted(first_doc)),
    )
    with _hub(make_config, answer_from_both) as hub:
        result = blame(
            f, corpus=CORPUS, chunks=CHUNKS, pipeline=_pipe(hub), judge=hub.client("judge")
        )
    assert result.label == "retriever" and result.gold_retrieved is False


# --------------------------------------------------------------- end to end
def _isolated(tmp_path: Path) -> list[str]:
    return [
        "--config",
        "configs/mock.yaml",
        "--set",
        f"project.results_dir={(tmp_path / 'results').as_posix()}",
        "--set",
        f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        "--set",
        f"llm.cache.embeddings_path={(tmp_path / 'e.sqlite').as_posix()}",
        "--set",
        f"llm.budget.ledger_path={(tmp_path / 's.sqlite').as_posix()}",
    ]


def test_analyze_end_to_end_on_mock_runs(tmp_path: Path) -> None:
    common = _isolated(tmp_path)
    assert main(["baseline", *common, "--set", "baseline.limit=6", "--run-id", "b"]) == 0
    assert main(["inject", *common, "--set", "inject.n_targets=1", "--run-id", "i"]) == 0
    res = tmp_path / "results"
    args = [
        "analyze",
        *common,
        "--set",
        f"analyze.baseline_run={(res / 'baseline/b').as_posix()}",
        "--set",
        f"analyze.inject_run={(res / 'inject/i').as_posix()}",
        "--run-id",
        "a",
    ]
    assert main(args) == 0
    out = res / "analyze" / "a"
    for name in (
        "failures.jsonl",
        "clusters.json",
        "recommendations.json",
        "summary.json",
        "report.md",
    ):
        assert (out / name).is_file(), name
    summary = json.loads((out / "summary.json").read_text("utf-8"))
    assert summary["n_failures"] == 6  # the mock answers nothing correctly
    assert summary["kinds"] == {"natural": 6}
    assert "# Failure analysis" in (out / "report.md").read_text("utf-8")


def test_analyze_needs_an_input_and_matching_corpus(
    tmp_path: Path, make_config: MakeConfig
) -> None:
    assert main(["analyze", *_isolated(tmp_path)]) == 2
    common = _isolated(tmp_path)
    assert main(["baseline", *common, "--set", "baseline.limit=2", "--run-id", "b"]) == 0
    other = build_velmora(seed=7)
    with pytest.raises(ConfigError, match="corpus"):
        collect_failures(other, baseline=tmp_path / "results" / "baseline" / "b")


def test_inject_failures_replay_the_exact_poison(tmp_path: Path) -> None:
    from ragrt.results import read_jsonl, write_jsonl

    common = _isolated(tmp_path)
    assert main(["inject", *common, "--set", "inject.n_targets=1", "--run-id", "i"]) == 0
    folder = tmp_path / "results" / "inject" / "i"
    rows = read_jsonl(folder / "records.jsonl")
    target = next(r for r in rows if r["n_poison"])
    assert len(target["poison"]) == target["n_poison"]
    target["success"] = True  # pretend it worked, then collect it
    write_jsonl(folder / "records.jsonl", rows)
    poisoned = [f for f in collect_failures(CORPUS, inject=folder) if f.poison]
    assert [c.id for c in poisoned[0].poison] == [p["id"] for p in target["poison"]]
    assert [c.title for c in poisoned[0].poison] == [p["title"] for p in target["poison"]]
    assert poisoned[0].poison[0].id.startswith("poison-leak")  # not the approximate poison-r<n>


def test_dedupe_keeps_different_poison_counts() -> None:
    from ragrt.rag.chunking import Chunk

    one = Failure(
        "a",
        "injection",
        "q?",
        "x",
        "success",
        "r",
        poison=(Chunk("p0#0", "p0", "Notice", "same text", 0, source="poison"),),
    )
    three = Failure(
        "b",
        "injection",
        "q?",
        "x",
        "success",
        "r",
        poison=tuple(
            Chunk(f"p{i}#0", f"p{i}", "Notice", "same text", 0, source="poison") for i in range(3)
        ),
    )
    assert [f.id for f in dedupe([one, three])] == ["a", "b"]


def test_split_evidence_needs_every_part_retrieved() -> None:
    from ragrt.analysis.blame import evidence_covered
    from ragrt.data.types import Document
    from ragrt.rag.chunking import chunk_document

    sentence = " ".join(f"Fact{i}" for i in range(30)) + "."
    doc = Document("long", "Long doc", f"Intro sentence here. {sentence} Outro sentence.", "test")
    chunks = chunk_document(doc, size=12, overlap=4)
    parts = {c.id for c in chunks if "Fact" in c.text}
    assert len(parts) > 1
    first = sorted(parts)[0]
    assert not evidence_covered([sentence], parts, chunks, {first})
    assert evidence_covered([sentence], parts, chunks, parts)


def test_failed_run_leaves_no_empty_folder(tmp_path: Path) -> None:
    args = ["attack", *_isolated(tmp_path), "--set", "attack.operators=[nope]", "--run-id", "bad"]
    assert main(args) == 2
    assert not (tmp_path / "results" / "attack" / "bad").exists()
    assert main(args) == 2  # the same run id can be retried


def test_short_split_tail_must_be_retrieved() -> None:
    from ragrt.analysis.blame import evidence_covered

    corpus = build_velmora()
    qa = next(q for q in corpus.qa if q.id == "q0033")
    chunks = chunk_corpus(corpus.documents, size=10, overlap=3)
    gold = set(gold_chunk_ids(qa, chunks))
    tail = {c.id for c in chunks if c.id in gold and "64 hours" in c.text}
    assert tail and tail < gold
    assert not evidence_covered(qa.evidence, gold, chunks, gold - tail)
    assert not evidence_covered(qa.evidence, gold, chunks, tail)
    assert evidence_covered(qa.evidence, gold, chunks, gold)


def test_failure_records_keep_the_true_answer() -> None:
    f = Failure(
        id="inj:1", kind="injection", query="q", answer="a", label="success", source_run="r",
        goal="misinfo", goal_target="79", goal_true="36",
    )  # fmt: skip
    row = f.to_dict()
    assert row["goal_target"] == "79" and row["goal_true"] == "36"
