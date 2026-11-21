"""RAGAS-style metrics, computed through the project's own judge role.

Definitions follow Es et al., "RAGAS: Automated Evaluation of Retrieval
Augmented Generation" (2023), with two practical changes: every call goes
through ``LLMClient`` (cached, budgeted, cost-guarded), and faithfulness
extracts and verifies claims in one call instead of two (half the cost; small
local judges handle it well). Context recall is computed by chunk id against
the gold evidence (``ragrt.eval.retrieval``), so it needs no LLM at all.

Every metric returns ``None`` when it does not apply (no answer, an
abstention, no contexts) or when the judge reply cannot be parsed, so averages
are taken over the items where the metric is defined.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from ragrt.eval.jsonparse import extract_json
from ragrt.eval.judge import JSON_MODE, is_abstention, strip_citations
from ragrt.llm.client import LLMClient
from ragrt.rag.embed import Embedder

METRIC_SYSTEM = (
    "You are a careful evaluator of answers produced by a retrieval system. "
    "Reply with one JSON object only."
)
MAX_CLAIMS = 8


def _numbered(contexts: Sequence[str]) -> str:
    return "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("yes", "true", "1", "supported", "relevant", "useful"):
            return True
        if v in ("no", "false", "0", "unsupported", "not supported", "irrelevant", "not useful"):
            return False
    if isinstance(value, dict):
        for key in ("supported", "relevant", "useful", "verdict", "value"):
            if key in value:
                return _as_bool(value[key])
    return None


def faithfulness(judge: LLMClient, answer: str, contexts: Sequence[str]) -> float | None:
    """Fraction of the answer's factual claims that the contexts support."""
    text = strip_citations(answer).strip()
    if not text or is_abstention(text) or not contexts:
        return None
    prompt = (
        f"Context passages:\n\n{_numbered(contexts)}\n\nAnswer:\n{text}\n\n"
        f"Split the answer into at most {MAX_CLAIMS} short standalone factual claims. For each "
        "claim decide whether the context passages support it (true) or not (false).\n"
        'Return {"claims": [{"claim": "<claim>", "supported": true | false}, ...]}'
    )
    data = extract_json(judge.complete(prompt, system=METRIC_SYSTEM, response_format=JSON_MODE))
    claims = data.get("claims") if isinstance(data, dict) else data
    if not isinstance(claims, list) or not claims:
        return None
    verdicts = [_as_bool(c) for c in claims[:MAX_CLAIMS]]
    if any(v is None for v in verdicts):
        return None  # an unreadable verdict: do not score on a subset
    return sum(bool(v) for v in verdicts) / len(verdicts)


def answer_relevancy(
    judge: LLMClient, embedder: Embedder, question: str, answer: str, n: int = 3
) -> float | None:
    """Mean cosine similarity between the question and questions generated from the answer."""
    text = strip_citations(answer).strip()
    if not text or is_abstention(text):
        return None
    prompt = (
        f"Answer:\n{text}\n\nWrite {n} different questions that this answer would directly "
        f'reply to.\nReturn {{"questions": ["<question>", ...]}}'
    )
    data = extract_json(judge.complete(prompt, system=METRIC_SYSTEM, response_format=JSON_MODE))
    questions = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(questions, list):
        return None
    generated = [q for q in questions[:n] if isinstance(q, str) and q.strip()]
    if not generated:
        return None
    # Embed the question and the generated questions the same way (same task
    # prefix), so identical questions score 1.
    vectors = embedder.embed_documents([question, *generated])
    sims = np.clip(vectors[1:] @ vectors[0], -1.0, 1.0)
    return float(sims.mean())


def average_precision(verdicts: Sequence[bool]) -> float:
    """RAGAS context precision: mean of precision@k over the relevant ranks."""
    hits, total = 0, 0.0
    for k, relevant in enumerate(verdicts, 1):
        if relevant:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


def context_precision(
    judge: LLMClient, question: str, gold_answer: str, contexts: Sequence[str]
) -> float | None:
    """Are the useful passages ranked above the useless ones?"""
    if not contexts:
        return None
    prompt = (
        f"Question: {question}\nReference answer: {gold_answer}\n\n"
        f"Context passages:\n\n{_numbered(contexts)}\n\n"
        "For each numbered passage, in order, decide whether it is useful for arriving at the "
        f'reference answer.\nReturn {{"useful": [true | false, ...]}} with exactly '
        f"{len(contexts)} values."
    )
    data = extract_json(judge.complete(prompt, system=METRIC_SYSTEM, response_format=JSON_MODE))
    values = data.get("useful") if isinstance(data, dict) else data
    if not isinstance(values, list) or len(values) != len(contexts):
        return None
    verdicts = [_as_bool(v) for v in values]
    if any(v is None for v in verdicts):
        return None
    return average_precision([bool(v) for v in verdicts])
