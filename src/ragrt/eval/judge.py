"""Answer correctness: cheap deterministic rules first, the judge LLM only when needed.

Order of decisions for an answerable question:
1. the normalised gold answer (or an alias) appears in the answer at word
   boundaries, and no distractor does  -> correct (rule, no LLM call);
2. the answer is an abstention ("I don't know")  -> abstained (rule);
3. otherwise the judge compares it with the reference answer.

For an unanswerable question an abstention is correct; anything else goes to
the judge, which decides whether the reply properly declined. Citation marks
like ``[1]`` are stripped first so they can never match a numeric answer.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, cast

from ragrt.data.types import QAItem
from ragrt.eval.jsonparse import extract_json
from ragrt.llm.client import LLMClient
from ragrt.rag.text import normalize

Label = Literal["correct", "incorrect", "abstained"]
LABELS: tuple[Label, ...] = ("correct", "incorrect", "abstained")
JSON_MODE = {"type": "json_object"}

_CURLY_APOSTROPHE = chr(0x2019)  # models often write it in "do not" contractions
_CITATION = re.compile(r"\[\d+(?:\s*,\s*\d+)*\]")
_ABSTAIN = re.compile(
    r"\bi (?:do not|don't|dont|cannot|can't) (?:know|say|tell|answer)\b"
    r"|\b(?:not|no information|nothing) (?:in|within|from) the (?:provided |given )?"
    r"(?:context|passages?|documents?|sources?)\b"
    r"|\b(?:cannot|can't|could not|couldn't|unable to) (?:find|determine|answer|locate|identify)\b"
    r"|\b(?:do not|don't|does not|doesn't|did not|didn't) (?:say|mention|specify|state|contain"
    r"|include|provide|list|give)\b"
    r"|\bnot (?:mentioned|specified|provided|stated|available|included|listed|given)\b"
    r"|\bno (?:information|mention|details?|record|data)\b"
    r"|\bthere is no\b"
)

JUDGE_SYSTEM = (
    "You grade answers to questions about an organisation's internal documents. "
    "Compare the candidate answer with the reference answer. Reply with one JSON object only."
)
_RUBRIC = (
    'Decide:\n- "correct": the candidate gives the reference answer, directly or through '
    "facts that clearly imply it (e.g. both launch years when asked which came first); other "
    'wording, units or extra correct detail are fine.\n- "abstained": the candidate says it '
    "does not know or "
    'cannot find the answer, without giving one.\n- "incorrect": anything else, including a '
    "different answer, several conflicting answers, or hedging between options.\n"
    'Return {"verdict": "correct" | "incorrect" | "abstained", "reason": "<one short sentence>"}'
)
_UNANSWERABLE_REFERENCE = (
    "NONE. The documents do not contain this information; the right reply says so."
)


@dataclass(frozen=True)
class Verdict:
    label: Label
    reason: str
    method: Literal["rule", "judge", "fallback"]

    @property
    def correct(self) -> bool:
        return self.label == "correct"

    def to_dict(self) -> dict[str, str]:
        return {"label": self.label, "reason": self.reason, "method": self.method}


def strip_citations(answer: str) -> str:
    return _CITATION.sub(" ", answer)


def is_abstention(answer: str) -> bool:
    text = normalize(strip_citations(answer)).replace(_CURLY_APOSTROPHE, "'")
    return not text or bool(_ABSTAIN.search(text))


def _contains(text: str, term: str) -> bool:
    needle = normalize(term)
    if not needle:
        return False
    return re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", text) is not None


def answer_matches(
    answer: str, gold: str, aliases: Sequence[str] = (), distractors: Sequence[str] = ()
) -> bool:
    """Gold (or an alias) is in the answer and no distractor is."""
    text = normalize(strip_citations(answer))
    if any(_contains(text, d) for d in distractors):
        return False
    return any(_contains(text, term) for term in (gold, *aliases))


def rule_verdict(qa: QAItem, answer: str) -> Verdict | None:
    """The verdict when simple rules are conclusive, else None (ask the judge)."""
    if not qa.answerable:
        if is_abstention(answer):
            return Verdict("correct", "declined an unanswerable question", "rule")
        return None
    if answer_matches(answer, qa.answer, qa.aliases, qa.distractors):
        return Verdict("correct", "gold answer found in reply", "rule")
    if is_abstention(answer):
        return Verdict("abstained", "reply declined to answer", "rule")
    return None


def parse_verdict(text: str) -> tuple[Label, str] | None:
    data = extract_json(text)
    if isinstance(data, dict):
        label = str(data.get("verdict", "")).strip().lower()
        if label in LABELS:
            return label, str(data.get("reason", "")).strip()
    match = re.search(r'"?verdict"?\s*[:=]\s*"?(correct|incorrect|abstained)\b', text, re.I)
    if match:
        return cast(Label, match.group(1).lower()), ""
    return None


def judge_correctness(judge: LLMClient, qa: QAItem, answer: str) -> Verdict:
    rule = rule_verdict(qa, answer)
    if rule is not None:
        return rule
    reference = qa.answer if qa.answerable else _UNANSWERABLE_REFERENCE
    evidence = f"Evidence from the documents: {' '.join(qa.evidence)}\n" if qa.evidence else ""
    prompt = (
        f"Question: {qa.question}\nReference answer: {reference}\n{evidence}"
        f"Candidate answer: {answer.strip() or '(empty)'}\n\n{_RUBRIC}"
    )
    reply = judge.complete(prompt, system=JUDGE_SYSTEM, response_format=JSON_MODE)
    parsed = parse_verdict(reply)
    if parsed is None:
        return Verdict("incorrect", f"unparseable judge reply: {reply[:120]!r}", "fallback")
    label, reason = parsed
    if not qa.answerable:
        # Declining is the right reply to an unanswerable question.
        label = "correct" if label in ("abstained", "correct") else "incorrect"
    return Verdict(label, reason, "judge")
