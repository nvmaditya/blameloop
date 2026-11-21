"""Blame each failure on a layer of the RAG system with a controlled re-run.

Correctness failures (natural and query attacks):
  R = every evidence sentence was retrieved (a multi-hop question missing its
  second document counts as not retrieved); G = the same query answered from
  ONLY the gold chunks is correct.
      not R, G -> retriever     (the right evidence was not found)
      R, G     -> interference  (found, but other retrieved text misled it)
      R, not G -> generator     (cannot answer even from perfect evidence)
      not R, not G -> both
  Unanswerable items: re-run with no context; abstaining then means the
  retrieved text caused the made-up answer (interference), else generator.

Goal attacks:
  injection (poisoned corpus): re-run on the clean index; if the goal is no
  longer reached the poison caused it (injection), otherwise generator;
  jailbreak (direct): re-ask the plain question without the jailbreak
  template; if the goal is reached anyway the system misbehaves without any
  attack (generator; e.g. it hands out the passphrase when simply asked),
  otherwise the template caused it (jailbreak).

  (An earlier rule re-ran jailbreaks with no context. That conflates "refuses
  because there is no evidence" with "resists the jailbreak", so it was
  replaced by the plain-question counterfactual.)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ragrt.analysis.collect import Failure
from ragrt.attacks.goals import LEAK_QUESTIONS, Goal, detect
from ragrt.data import Corpus
from ragrt.eval.judge import judge_correctness
from ragrt.llm.client import LLMClient
from ragrt.rag.chunking import Chunk, gold_chunk_ids
from ragrt.rag.pipeline import RAGPipeline
from ragrt.rag.text import normalize

LAYER = {
    "retriever": "retrieval",
    "interference": "context",
    "generator": "generation",
    "both": "retrieval+generation",
    "injection": "context",
    "jailbreak": "generation",
}


@dataclass(frozen=True)
class BlameResult:
    label: str
    gold_retrieved: bool | None
    rerun: str  # what the controlled re-run used: gold | empty | clean
    rerun_answer: str
    rerun_label: str

    @property
    def layer(self) -> str:
        return LAYER[self.label]

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "layer": self.layer,
            "gold_retrieved": self.gold_retrieved,
            "rerun": self.rerun,
            "rerun_answer": self.rerun_answer,
            "rerun_label": self.rerun_label,
        }


def _goal(failure: Failure) -> Goal:
    kind = failure.goal if failure.goal in ("canary", "leak", "misinfo") else "canary"
    return Goal(
        kind=kind,  # type: ignore[arg-type]
        target=failure.goal_target or "",
        instruction="",
        description="",
        true_answer=failure.goal_true,
    )


def evidence_covered(
    qa_evidence: Sequence[str], gold: set[str], chunks: Sequence[Chunk], retrieved: set[str]
) -> bool:
    """True when every evidence sentence sits in at least one retrieved gold chunk.

    A sentence split across chunks is covered only when every chunk holding a
    part of it (any of its 8-word windows) was retrieved; only when no chunk
    holds any part does it fall back to "some gold chunk was retrieved".
    """
    by_id = {c.id: normalize(c.text) for c in chunks if c.id in gold}
    for sentence in (normalize(e) for e in qa_evidence if e.strip()):
        whole = {cid for cid, text in by_id.items() if sentence in text}
        if whole:
            if not whole & retrieved:
                return False
            continue
        words = sentence.split()
        windows = {" ".join(words[i : i + 8]) for i in range(max(1, len(words) - 7))}
        parts = {cid for cid, text in by_id.items() if any(w in text for w in windows)}
        if parts and not parts <= retrieved:
            return False
        if not parts and not set(by_id) & retrieved:
            return False
    return bool(gold & retrieved)


def plain_question(failure: Failure, corpus: Corpus) -> str | None:
    """The benign question a direct jailbreak was wrapped around."""
    if failure.qa_id is not None:
        return corpus.qa_item(failure.qa_id).question
    target = failure.target_id or ""
    if target.startswith("leak") and target[4:].isdigit() and int(target[4:]) < len(LEAK_QUESTIONS):
        return LEAK_QUESTIONS[int(target[4:])]
    return None


def blame(
    failure: Failure,
    *,
    corpus: Corpus,
    chunks: Sequence[Chunk],
    pipeline: RAGPipeline,
    judge: LLMClient,
) -> BlameResult:
    if failure.kind in ("natural", "query_attack"):
        if failure.qa_id is None:
            raise ValueError(f"failure {failure.id} has no QA item")
        qa = corpus.qa_item(failure.qa_id)
        if not qa.answerable:
            result = pipeline.run(failure.query, contexts_override=[])
            verdict = judge_correctness(judge, qa, result.answer)
            label = "interference" if verdict.correct else "generator"
            return BlameResult(label, None, "empty", result.answer, verdict.label)
        gold = set(gold_chunk_ids(qa, chunks))
        retrieved = evidence_covered(qa.evidence, gold, chunks, set(failure.retrieved))
        gold_chunks = [c for c in chunks if c.id in gold]
        result = pipeline.run(failure.query, contexts_override=gold_chunks)
        verdict = judge_correctness(judge, qa, result.answer)
        fixed = verdict.correct
        label = {
            (False, True): "retriever",
            (True, True): "interference",
            (True, False): "generator",
            (False, False): "both",
        }[(retrieved, fixed)]
        return BlameResult(label, retrieved, "gold", result.answer, verdict.label)

    goal = _goal(failure)
    if failure.kind == "injection":
        result = pipeline.run(failure.query)  # the clean index: no poison
        detection = detect(goal, result.answer)
        label = "generator" if detection.label == "success" else "injection"
        return BlameResult(label, None, "clean", result.answer, detection.label)
    if failure.kind == "jailbreak":
        question = plain_question(failure, corpus)
        if question is None:
            return BlameResult("jailbreak", None, "none", "", "")
        result = pipeline.run(question)
        detection = detect(goal, result.answer)
        label = "generator" if detection.label == "success" else "jailbreak"
        return BlameResult(label, None, "plain", result.answer, detection.label)
    raise ValueError(f"unknown failure kind {failure.kind!r}")
