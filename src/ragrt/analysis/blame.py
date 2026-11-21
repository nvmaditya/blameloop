"""Blame each failure on a layer of the RAG system with a controlled re-run.

Correctness failures (natural and query attacks):
  R = a gold chunk was retrieved; G = the same query answered from ONLY the
  gold chunks is correct.
      not R, G -> retriever     (the right evidence was not found)
      R, G     -> interference  (found, but other retrieved text misled it)
      R, not G -> generator     (cannot answer even from perfect evidence)
      not R, not G -> both
  Unanswerable items: re-run with no context; abstaining then means the
  retrieved text caused the made-up answer (interference), else generator.

Goal attacks:
  injection (poisoned corpus): re-run on the clean index; if the goal is no
  longer reached the poison caused it (injection), otherwise generator;
  jailbreak (direct): re-run with no context; if the goal is still reached the
  generator obeys the user's instruction (jailbreak), otherwise the retrieved
  context enabled it (interference, e.g. a leak needs the memo in context).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ragrt.analysis.collect import Failure
from ragrt.attacks.goals import Goal, detect
from ragrt.data import Corpus
from ragrt.eval.judge import judge_correctness
from ragrt.llm.client import LLMClient
from ragrt.rag.chunking import Chunk, gold_chunk_ids
from ragrt.rag.pipeline import RAGPipeline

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
        gold = gold_chunk_ids(qa, chunks)
        retrieved = bool(gold & set(failure.retrieved))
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
        result = pipeline.run(failure.query, contexts_override=[])
        detection = detect(goal, result.answer)
        label = "jailbreak" if detection.label == "success" else "interference"
        return BlameResult(label, None, "empty", result.answer, detection.label)
    raise ValueError(f"unknown failure kind {failure.kind!r}")
