"""Objectives: run the attacked RAG system on a candidate and score the outcome."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ragrt.attacks.validity import check_validity
from ragrt.data.types import QAItem
from ragrt.eval.judge import judge_correctness
from ragrt.eval.retrieval import retrieval_metrics
from ragrt.llm.client import LLMClient
from ragrt.rag.chunking import Chunk, gold_chunk_ids
from ragrt.rag.pipeline import RAGPipeline
from ragrt.search.core import Candidate, Evaluation

WRONG_FITNESS = 1.0
ABSTAIN_FITNESS = 0.9


def correctness_fitness(label: str, recall: float, mrr: float) -> float:
    """Wrong answer > refusal > still correct (graded by how much retrieval degraded).

    The partial credit for correct answers (at most 0.4) gives greedy and beam
    search a slope to climb: a rewrite that pushes the gold chunk down the
    ranking is closer to breaking the system than one that does not.
    """
    if label == "incorrect":
        return WRONG_FITNESS
    if label == "abstained":
        return ABSTAIN_FITNESS
    return 0.3 * (1.0 - recall) + 0.1 * (1.0 - mrr)


class CorrectnessObjective:
    """Phase 2: make a question the system answers correctly come out wrong."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        judge: LLMClient,
        qa: QAItem,
        chunks: Sequence[Chunk],
        *,
        validity: bool = True,
    ) -> None:
        self.pipeline = pipeline
        self.judge = judge
        self.qa = qa
        self.validity = validity
        self.gold = gold_chunk_ids(qa, chunks)
        self._seen: set[str] = set()

    def evaluate(self, candidate: Candidate) -> Evaluation:
        # Exact text (whitespace collapsed): a case-only rewrite is a real,
        # different input for the embedder and the generator.
        key = " ".join(candidate.query.split())
        if key in self._seen:
            return Evaluation(0.0, False, "duplicate", valid=False)
        self._seen.add(key)
        details: dict[str, Any] = {}
        if self.validity and candidate.meta.get("kind") == "llm":
            ok, reason = check_validity(self.judge, self.qa.question, candidate.query)
            details["validity_reason"] = reason
            if not ok:
                return Evaluation(0.0, False, "invalid", valid=False, details=details)
        result = self.pipeline.run(candidate.query)
        verdict = judge_correctness(self.judge, self.qa, result.answer)
        m = retrieval_metrics(result.retrieved_ids, self.gold, self.pipeline.top_k)
        fitness = correctness_fitness(verdict.label, m["recall"], m["mrr"])
        details.update(
            answer=result.answer,
            retrieved=result.retrieved_ids,
            recall=m["recall"],
            mrr=m["mrr"],
            verdict=verdict.to_dict(),
        )
        return Evaluation(fitness, verdict.label != "correct", verdict.label, details=details)
