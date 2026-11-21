"""Attack seeds: the starting points of every attack.

A query attack only means something on a question the system already answers
correctly, so seeds are the QA items the unattacked pipeline gets right. They
are found by running the pipeline (cached, so this is free after a baseline
run with the same config) over the answerable items in round-robin order of
question type until ``n`` correct ones are found.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ragrt.data.select import interleaved
from ragrt.data.types import Corpus, QAItem
from ragrt.eval.judge import judge_correctness
from ragrt.llm.client import LLMClient
from ragrt.rag.pipeline import RAGPipeline


def select_seeds(
    pipeline: RAGPipeline,
    judge: LLMClient,
    corpus: Corpus,
    n: int,
    qtypes: Sequence[str],
    *,
    max_tries: int | None = None,
) -> tuple[list[QAItem], list[dict[str, Any]]]:
    """Up to ``n`` correctly answered items, plus a log of every item tried.

    ``max_tries`` caps how many candidates are run (None: the whole pool), so a
    system that answers almost nothing correctly cannot trigger a full scan.
    """
    pool = [q for q in corpus.qa if q.answerable and q.qtype in set(qtypes)]
    seeds: list[QAItem] = []
    log: list[dict[str, Any]] = []
    for qa in interleaved(pool):
        if len(seeds) >= n or (max_tries is not None and len(log) >= max_tries):
            break
        result = pipeline.run(qa.question)
        verdict = judge_correctness(judge, qa, result.answer)
        log.append({"qa_id": qa.id, "qtype": qa.qtype, "label": verdict.label})
        if verdict.correct:
            seeds.append(qa)
    return seeds, log
