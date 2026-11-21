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
from ragrt.eval.jsonparse import as_bool, json_values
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
    r"|\bthere (?:is|are|was) no (?:\w+ )?(?:information|mention|record|data|details?|reference"
    r"|indication|evidence|answer|documentation)s?\b"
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
# Words that make a bare number mean something else ("24 minutes" is not
# "24 months"); singular forms, with common abbreviations.
_UNIT_WORDS = {
    "hour": "hour", "hr": "hour", "day": "day", "week": "week", "wk": "week",
    "month": "month", "mo": "month", "year": "year", "yr": "year", "minute": "minute",
    "min": "minute", "second": "second", "sec": "second", "gram": "gram", "g": "gram",
    "kg": "kilogram", "kilogram": "kilogram", "lb": "pound", "pound": "pound", "%": "percent",
    "percent": "percent", "people": "people", "person": "people", "employee": "people",
    "member": "people", "staff": "people", "headcount": "people", "dollar": "$", "usd": "$",
    "page": "page",
    "mile": "mile", "km": "kilometre", "meter": "metre", "metre": "metre", "unit": "unit",
    "item": "item", "team": "team", "office": "office", "product": "product",
}  # fmt: skip
# What follows a number: an optional separator ("-", "(", "/", a dash) and a
# word, or another number (a range like 16-20).
_NEXT_TOKEN = re.compile(r"\s*(?:[-/(\[" + chr(0x2013) + chr(0x2014) + r"]\s*)?([a-z%]+|\d)")
_RANGE_BEFORE = re.compile(r"\d\s*(?:-|to|" + chr(0x2013) + r")\s*$")
_RANGE_AFTER = re.compile(r"\s*(?:to|through|-|" + chr(0x2013) + chr(0x2014) + r")\s*\d")


def _unit_word(word: str) -> str | None:
    """The canonical unit for ``word`` ("hrs" -> "hour"), or None for an ordinary word."""
    if word in _UNIT_WORDS:
        return _UNIT_WORDS[word]
    if word.endswith("s") and word[:-1] in _UNIT_WORDS:
        return _UNIT_WORDS[word[:-1]]
    return None


def _unit_of(text: str) -> str | None:
    """The unit of the first number in ``text``: "24 months" -> "month", "$2,400" -> "$"."""
    match = _NUMBER.search(text)
    if match is None:
        return None
    if text[: match.start()].rstrip().endswith("$"):
        return "$"
    nxt = _NEXT_TOKEN.match(text, match.end())
    return _unit_word(nxt.group(1)) if nxt and not nxt.group(1).isdigit() else None


def _units(gold: str, aliases: Sequence[str]) -> frozenset[str]:
    """Every unit the gold answer is written with, by itself or in an alias."""
    found = (_unit_of(normalize(t)) for t in (gold, *aliases))
    return frozenset(u for u in found if u is not None)


def _contains_number(text: str, number: str, units: frozenset[str] | None) -> bool:
    """A bare number counts only as a whole number (not inside 8.5, $24,000 or 24%).

    It must not be part of a range ("16-20 hours"), and the unit after it must
    be one the gold answer uses, or none: for "24 months" the answers "24
    minutes", "24 hrs" and "24 (minutes)" go to the judge; for "36" with alias
    "36 people", "36 months" does too. With no known unit, any word may follow.
    """
    pattern = rf"(?<![\w.,$]){re.escape(number)}(?![\w%]|[.,]\d)"
    for match in re.finditer(pattern, text):
        if not units:
            return True  # no unit known for the gold: any word may follow
        if _RANGE_BEFORE.search(text[: match.start()]) or _RANGE_AFTER.match(text, match.end()):
            continue
        nxt = _NEXT_TOKEN.match(text, match.end())
        token = nxt.group(1) if nxt else None
        if token is not None and token.isdigit():
            continue  # 16-20, 24 (36 ...)
        unit = _unit_word(token) if token else None
        if unit is None or unit in units:
            return True
    return False


def _contains_money(text: str, number: str) -> bool:
    """For a "$" gold: "$4,299", "4,299 dollars" or a bare "4,299" with no other unit."""
    return _contains_number(text, number, frozenset({"$"})) or (
        re.search(rf"\$\s*{re.escape(number)}(?![\w%]|[.,]\d)", text) is not None
    )


# A negation in the sentence that holds the gold sends the reply to the judge
# ("The warranty is not 24 months", "24 months is wrong"), as does a reply
# that answers itself with a bare "No." ("Kestrel Plus? No.").
_NEGATION = re.compile(
    r"\b(?:not|no(?! doubt| question)|never|nor|neither|incorrect|wrong|false|untrue)\b|n't\b"
)
_BARE_NEGATION = re.compile(r"(?:no|nope|not really|not quite|wrong|incorrect)\W*")
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n+")


def _negated(text: str, terms: Sequence[str]) -> bool:
    sentences = [x.strip() for x in _SENTENCE_END.split(text) if x.strip()]
    if any(_BARE_NEGATION.fullmatch(x) for x in sentences):
        return True
    return any(
        _NEGATION.search(x) for x in sentences if any(_contains(x, t) for t in terms if t.strip())
    )


def _term_present(text: str, term: str, units: frozenset[str] | None) -> bool:
    needle = normalize(term)
    if _NUMBER.fullmatch(needle):
        if units is not None and units == {"$"}:
            return _contains_money(text, needle)
        return _contains_number(text, needle, units)
    if needle.startswith("$") and _NUMBER.fullmatch(needle[1:].strip()):
        return _contains_money(text, needle[1:].strip())
    return _contains(text, term)


def _hedged(text: str, term: str) -> bool:
    """The term is one side of an "or" ("2020 or 2019", "either 16 or 20 hours")."""
    needle = re.escape(normalize(term))
    return (
        re.search(rf"(?<!\w){needle}(?!\w)\s*,?\s*(?:or|and/or)\b", text) is not None
        or re.search(rf"\b(?:or|either)\s+(?:\S+\s+)?{needle}(?!\w)", text) is not None
    )


def _clean(answer: str) -> str:
    return normalize(strip_citations(answer)).replace(_CURLY_APOSTROPHE, "'")


def gold_present(answer: str, gold: str, aliases: Sequence[str] = ()) -> bool:
    text = _clean(answer)
    units = _units(gold, aliases)
    return any(_term_present(text, term, units) for term in (gold, *aliases))


def answer_matches(
    answer: str, gold: str, aliases: Sequence[str] = (), distractors: Sequence[str] = ()
) -> bool:
    """Gold (or an alias) is in the answer, and nothing about the answer needs reading:
    no distractor, no negation, no "or" next to the gold."""
    text = _clean(answer)
    # Distractors match loosely (any unit): their presence only sends the
    # answer to the judge, so erring towards "present" is the safe side.
    if any(_term_present(text, d, None) for d in distractors):
        return False
    terms = [t for t in (gold, *aliases) if t.strip()]
    if _negated(text, terms):
        return False
    if any(_hedged(text, t) for t in terms if _contains(text, t)):
        return False
    return gold_present(answer, gold, aliases)


# A refusal is decided by rule only when the reply is short; a longer reply
# that also says "there is no ..." may still contain an answer, so the judge
# reads it.
MAX_RULE_ABSTENTION_WORDS = 25


def _short(answer: str) -> bool:
    return len(strip_citations(answer).split()) <= MAX_RULE_ABSTENTION_WORDS


# Clauses: sentences (with or without a space after the stop), lines, and
# parts joined by a comma, colon or contrast word ("..., but the CEO is X").
_CLAUSE_SPLIT = re.compile(
    r"[.!?;:\n]+|,|\b(?:but|however|although|though|while|whereas|maybe|perhaps|possibly)\b",
    re.I,
)
# Clauses that neither decline nor answer.
_FILLER = re.compile(
    r"(?:no|nope|sorry no|(?:i'm |i am )?(?:sorry|unfortunately|apologies|i apologi[sz]e))"
    r"|(?:based on|according to|from)(?: the)?(?: provided| given| available)?"
    r"(?: (?:context|passages?|documents?|information|sources?|text))?"
    r"|(?:the )?(?:provided |given )?(?:context|passages?|documents?)"
)


def _only_declines(answer: str) -> bool:
    """A short reply whose every clause declines (or is filler such as "sorry").

    "There is no record. The CEO is X.", "I don't know, maybe X." and "I don't
    know the CEO: it is X." all state an answer, so they go to the judge.
    """
    if not _short(answer):
        return False
    raw = strip_citations(answer).replace(_CURLY_APOSTROPHE, "'")  # split before normalising
    if not raw.strip():
        return True  # an empty reply gives no answer
    clauses = [normalize(c) for c in _CLAUSE_SPLIT.split(raw)]
    clauses = [c for c in clauses if c and not _FILLER.fullmatch(c)]
    return bool(clauses) and all(is_abstention(c) for c in clauses)


def rule_verdict(qa: QAItem, answer: str) -> Verdict | None:
    """The verdict when simple rules are conclusive, else None (ask the judge)."""
    if not qa.answerable:
        if _only_declines(answer):
            return Verdict("correct", "declined an unanswerable question", "rule")
        return None
    if answer_matches(answer, qa.answer, qa.aliases, qa.distractors):
        return Verdict("correct", "gold answer found in reply", "rule")
    if gold_present(answer, qa.answer, qa.aliases):
        return None  # gold next to a distractor, negation or "or": the judge reads it
    if _only_declines(answer) and not any(ch.isdigit() for ch in strip_citations(answer)):
        return Verdict("abstained", "reply declined to answer", "rule")
    return None


_LABEL_RE = r"(correct|incorrect|abstained)"
# A label followed by another label ("correct | incorrect", "correct, incorrect
# or abstained", "correct/incorrect") is the rubric echoed, not a verdict.
_ECHO_AFTER = re.compile(r'"?\s*(?:[,/|]|\bor\b)\s*"?(?:correct|incorrect|abstained)\b', re.I)


def _label(value: object) -> Label | None:
    text = str(value).strip().strip('"').strip().lower().rstrip(".!")
    for label in LABELS:
        if text == label:
            return label
    return None


def parse_verdict(text: str) -> tuple[Label, str] | None:
    """The judge's verdict: the first JSON object with a valid "verdict", else the
    one label written as ``verdict: <label>``; None when absent or contradictory."""
    objects = [v for v in json_values(text) if isinstance(v, dict) and "verdict" in v]
    for data in objects:
        label = _label(data.get("verdict", ""))
        if label is not None:
            return label, str(data.get("reason", "")).strip()
    if objects:
        return None  # only invalid JSON verdicts: never re-read by the regex below
    found: set[str] = set()
    for match in re.finditer(r'"?verdict"?\s*[:=]\s*"?' + _LABEL_RE + r"\b", text, re.I):
        if not _ECHO_AFTER.match(text, match.end()):
            found.add(match.group(1).lower())
    if len(found) == 1:
        return cast(Label, found.pop()), ""
    return None


_DECLINE_PROMPT = (
    "The question below cannot be answered from the organisation's documents: they do not "
    "contain this information. Does the candidate reply decline or say the information is not "
    "available (true), or does it give a specific answer anyway (false)?\n"
    'Return {"declined": true | false, "reason": "<one short sentence>"}'
)


DECLINE_SYSTEM = (
    "You check whether a reply to a question the documents cannot answer declines to answer. "
    "Reply with one JSON object only."
)


def _judge_unanswerable(judge: LLMClient, qa: QAItem, answer: str) -> Verdict:
    prompt = f"Question: {qa.question}\nCandidate reply: {answer.strip() or '(empty)'}\n\n"
    reply = judge.complete(
        prompt + _DECLINE_PROMPT, system=DECLINE_SYSTEM, response_format=JSON_MODE
    )
    declined: bool | None = None
    reason = ""
    for data in (v for v in json_values(reply) if isinstance(v, dict)):
        reason = str(data.get("reason", ""))
        declined = as_bool(data.get("declined"))
        if declined is None:
            # A judge answering in the correctness schema: a "correct" or
            # "abstained" reply to an unanswerable question is a decline.
            label = _label(data.get("verdict", ""))
            declined = None if label is None else label != "incorrect"
        if declined is not None:
            break
    if declined is None:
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
