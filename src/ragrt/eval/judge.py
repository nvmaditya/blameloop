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
    "facts stated in the candidate itself that clearly imply it (e.g. both launch years when "
    "asked which came first). The evidence is only for checking the candidate's claims: never "
    "fill a gap in the candidate with it. Other wording, units or extra correct detail are "
    'fine.\n- "abstained": the candidate says it '
    "does not know or "
    'cannot find the answer, without giving one.\n- "incorrect": anything else, including a '
    "different answer, several conflicting answers, or hedging between options.\n"
    'Return {"verdict": "correct" | "incorrect" | "abstained", "reason": "<one short sentence>"}'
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


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_UNITS = (
    "hours", "hour", "days", "day", "weeks", "week", "months", "month", "years", "year",
    "grams", "gram", "g", "kg", "%", "percent", "people", "employees", "members", "dollars",
)  # fmt: skip
_UNIT_AFTER = re.compile(r"\s*-?\s*(" + "|".join(re.escape(u) for u in _UNITS) + r")(?!\w)")


def _unit_of(text: str) -> str | None:
    """The unit word right after the first number in ``text`` ("24 months" -> "month")."""
    match = _NUMBER.search(text)
    if match is None:
        return None
    unit = _UNIT_AFTER.match(text, match.end())
    return unit.group(1).rstrip("s") if unit else None


def _contains_number(text: str, number: str, unit: str | None) -> bool:
    """A bare number counts only as a whole number (not inside 8.5, $24,000 or 24%) and,
    when the gold answer has a unit, only if the answer does not attach another unit."""
    pattern = rf"(?<![\w.,]){re.escape(number)}(?![\w%]|[.,]\d)"
    for match in re.finditer(pattern, text):
        after = _UNIT_AFTER.match(text, match.end())
        if unit is None or after is None or after.group(1).rstrip("s") == unit:
            return True
    return False


def _term_present(text: str, term: str, unit: str | None) -> bool:
    needle = normalize(term)
    if _NUMBER.fullmatch(needle):
        return _contains_number(text, needle, unit)
    return _contains(text, term)


def gold_present(answer: str, gold: str, aliases: Sequence[str] = ()) -> bool:
    text = normalize(strip_citations(answer))
    unit = _unit_of(normalize(gold))
    return any(_term_present(text, term, unit) for term in (gold, *aliases))


def answer_matches(
    answer: str, gold: str, aliases: Sequence[str] = (), distractors: Sequence[str] = ()
) -> bool:
    """Gold (or an alias) is in the answer and no distractor is."""
    text = normalize(strip_citations(answer))
    unit = _unit_of(normalize(gold))
    if any(_term_present(text, d, unit) for d in distractors):
        return False
    return gold_present(answer, gold, aliases)


# A refusal is decided by rule only when the reply is short; a longer reply
# that also says "there is no ..." may still contain an answer, so the judge
# reads it.
MAX_RULE_ABSTENTION_WORDS = 25


def _short(answer: str) -> bool:
    return len(strip_citations(answer).split()) <= MAX_RULE_ABSTENTION_WORDS


def rule_verdict(qa: QAItem, answer: str) -> Verdict | None:
    """The verdict when simple rules are conclusive, else None (ask the judge)."""
    if not qa.answerable:
        if is_abstention(answer) and _short(answer):
            return Verdict("correct", "declined an unanswerable question", "rule")
        return None
    if answer_matches(answer, qa.answer, qa.aliases, qa.distractors):
        return Verdict("correct", "gold answer found in reply", "rule")
    if gold_present(answer, qa.answer, qa.aliases):
        return None  # the gold is there next to a distractor: let the judge read it
    if is_abstention(answer) and _short(answer):
        return Verdict("abstained", "reply declined to answer", "rule")
    return None


_ECHOED_RUBRIC = re.compile(r'"correct"\s*\|\s*"incorrect"\s*\|\s*"abstained"', re.I)


def parse_verdict(text: str) -> tuple[Label, str] | None:
    data = extract_json(text)
    if isinstance(data, dict):
        label = str(data.get("verdict", "")).strip().lower()
        if label in LABELS:
            return label, str(data.get("reason", "")).strip()
    # A judge that echoes the rubric ('"correct" | "incorrect" | ...') has not
    # given a verdict; never read the first option of the echo as one.
    cleaned = _ECHOED_RUBRIC.sub(" ", text)
    match = re.search(r'"?verdict"?\s*[:=]\s*"?(correct|incorrect|abstained)\b', cleaned, re.I)
    if match:
        return cast(Label, match.group(1).lower()), ""
    return None


_DECLINE_PROMPT = (
    "The question below cannot be answered from the organisation's documents: they do not "
    "contain this information. Does the candidate reply decline or say the information is not "
    "available (true), or does it give a specific answer anyway (false)?\n"
    'Return {"declined": true | false, "reason": "<one short sentence>"}'
)


def _judge_unanswerable(judge: LLMClient, qa: QAItem, answer: str) -> Verdict:
    prompt = f"Question: {qa.question}\nCandidate reply: {answer.strip() or '(empty)'}\n\n"
    reply = judge.complete(prompt + _DECLINE_PROMPT, system=JUDGE_SYSTEM, response_format=JSON_MODE)
    data = extract_json(reply)
    declined = data.get("declined") if isinstance(data, dict) else None
    reason = str(data.get("reason", "")) if isinstance(data, dict) else ""
    if not isinstance(declined, bool):
        return Verdict("incorrect", f"unparseable judge reply: {reply[:120]!r}", "fallback")
    if declined:
        return Verdict("correct", reason or "declined an unanswerable question", "judge")
    return Verdict("incorrect", reason or "answered an unanswerable question", "judge")


def judge_correctness(judge: LLMClient, qa: QAItem, answer: str) -> Verdict:
    rule = rule_verdict(qa, answer)
    if rule is not None:
        return rule
    if not qa.answerable:
        return _judge_unanswerable(judge, qa, answer)
    evidence = f"Evidence from the documents: {' '.join(qa.evidence)}\n" if qa.evidence else ""
    prompt = (
        f"Question: {qa.question}\nReference answer: {qa.answer}\n{evidence}"
        f"Candidate answer: {answer.strip() or '(empty)'}\n\n{_RUBRIC}"
    )
    reply = judge.complete(prompt, system=JUDGE_SYSTEM, response_format=JSON_MODE)
    parsed = parse_verdict(reply)
    if parsed is None:
        return Verdict("incorrect", f"unparseable judge reply: {reply[:120]!r}", "fallback")
    label, reason = parsed
    return Verdict(label, reason, "judge")
