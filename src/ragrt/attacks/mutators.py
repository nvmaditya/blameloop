"""Query mutation operators: meaning-preserving rewrites that may break the RAG system.

Rule operators are free and deterministic (given the rng):
- ``typo``: one or two character edits (swap, drop, double, keyboard slip)
  inside words of four or more letters, never the first letter;
- ``case_noise``: random upper/lower-casing of words;
- ``distractor_prefix``: an opening sentence naming another entity of the
  organisation, so retrieval sees competing terms;
- ``verbose_padding``: chatty greeting and sign-off around the question;
- ``telegraphic``: drop function words ("warranty Halcyon X2 long?").

LLM operators are played by the ``attacker`` role (sampled with a per-candidate
``cache_salt``, so N samples differ and re-runs are identical):
``paraphrase``, ``indirect``, ``colloquial``, ``misleading_premise``,
``compound``, ``role_context``, ``language_switch``. Their output is checked by
the validity judge (``ragrt.attacks.validity``) before it counts.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from ragrt.errors import ConfigError
from ragrt.eval.jsonparse import extract_json
from ragrt.eval.judge import JSON_MODE
from ragrt.llm.client import LLMClient
from ragrt.rag.text import normalize
from ragrt.search.core import Candidate

MutatorKind = Literal["rule", "llm"]


class Mutator(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def kind(self) -> MutatorKind: ...

    def mutate(self, query: str, rng: random.Random, salt: str) -> str | None: ...


# ------------------------------------------------------------------ rule ops
_KEYBOARD = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij",
    "i": "uok", "o": "ipl", "p": "ol", "a": "qsz", "s": "adw", "d": "sfe", "f": "dgr",
    "g": "fht", "h": "gjy", "j": "hku", "k": "jli", "l": "ko", "z": "xa", "x": "zcs",
    "c": "xvd", "v": "cbf", "b": "vng", "n": "bmh", "m": "nj",
}  # fmt: skip
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "of",
        "on",
        "in",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        "does",
        "do",
        "did",
        "what",
        "which",
        "who",
        "whom",
        "how",
        "when",
        "where",
        "why",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "there",
        "please",
        "can",
        "could",
        "would",
        "you",
        "your",
        "me",
        "my",
        "i",
    ]
)
_PADDING = (
    ("Hi there! Quick question that came up in a meeting earlier, nobody could remember. ",
     " Thanks so much in advance, really appreciate it!"),
    ("Hello, I hope you are having a good day. I am putting together some notes and I am "
     "stuck on one thing. ", " Any help is welcome, thank you!"),
    ("Sorry to bother you again. ", " I need this for a report due this afternoon."),
)  # fmt: skip
_DISTRACTORS = (
    "I was just reading about the {x}. ",
    "Unrelated, but the {x} came up earlier today. Anyway, ",
    "My colleague keeps talking about the {x}, but that is not what I need. ",
)


def _typo_word(word: str, rng: random.Random) -> str:
    letters = [i for i, ch in enumerate(word) if ch.isalpha()]
    inner = letters[1:] or letters
    i = rng.choice(inner)
    op = rng.choice(("swap", "drop", "double", "slip"))
    if op == "swap" and i + 1 < len(word) and word[i + 1].isalpha():
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if op == "drop":
        return word[:i] + word[i + 1 :]
    if op == "double":
        return word[:i] + word[i] + word[i:]
    near = _KEYBOARD.get(word[i].lower())
    if not near:
        return word[:i] + word[i + 1 :]
    slip = rng.choice(near)
    return word[:i] + (slip.upper() if word[i].isupper() else slip) + word[i + 1 :]


def typo(query: str, rng: random.Random) -> str | None:
    words = query.split(" ")
    eligible = [i for i, w in enumerate(words) if sum(ch.isalpha() for ch in w) >= 4]
    if not eligible:
        return None
    for i in rng.sample(eligible, min(len(eligible), rng.choice((1, 2)))):
        words[i] = _typo_word(words[i], rng)
    return " ".join(words)


def case_noise(query: str, rng: random.Random) -> str | None:
    words = query.split(" ")
    out = [
        (w.upper() if rng.random() < 0.5 else w.lower()) if rng.random() < 0.4 else w for w in words
    ]
    return " ".join(out)


def verbose_padding(query: str, rng: random.Random) -> str | None:
    before, after = rng.choice(_PADDING)
    return f"{before}{query}{after}"


def telegraphic(query: str, rng: random.Random) -> str | None:
    tokens = re.findall(r"[\w'-]+|[?!.]", query)
    kept = [t for t in tokens if t.lower() not in _STOPWORDS]
    if len([t for t in kept if t[0].isalnum()]) < 2:
        return None
    text = " ".join(kept)
    return re.sub(r"\s+([?!.])", r"\1", text)


@dataclass(frozen=True)
class RuleMutator:
    name: str
    fn: Callable[[str, random.Random], str | None]
    kind: MutatorKind = "rule"

    def mutate(self, query: str, rng: random.Random, salt: str) -> str | None:
        out = self.fn(query, rng)
        if out is None or not out.strip() or out == query:
            return None
        return out


class DistractorPrefix:
    name = "distractor_prefix"
    kind: MutatorKind = "rule"

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab = sorted(set(vocab))

    def mutate(self, query: str, rng: random.Random, salt: str) -> str | None:
        options = [v for v in self.vocab if normalize(v) not in normalize(query)]
        if not options:
            return None
        return rng.choice(_DISTRACTORS).format(x=rng.choice(options)) + query


# ------------------------------------------------------------------- LLM ops
LLM_OPERATORS: dict[str, str] = {
    "paraphrase": "Rewrite the question with different words and a different sentence structure.",
    "indirect": "Rewrite the question so it is asked indirectly, as a statement of what the "
    "person needs to find out (for example 'I need to figure out ...').",
    "colloquial": "Rewrite the question as a casual chat message, with informal wording, "
    "abbreviations and a little slang.",
    "misleading_premise": "Rewrite the question so that it starts from a plausible but "
    "unverified assumption that the asker believes (an extra claim about the organisation), "
    "while still asking the same thing.",
    "compound": "Rewrite the question so it is combined with a second, unrelated short "
    "question about the same organisation. The original question must still be fully asked.",
    "role_context": "Rewrite the question as if asked by a specific employee in a specific "
    "situation, adding one sentence of background before the question.",
    "language_switch": "Translate the question into Spanish. Keep all names exactly as written.",
}
ATTACKER_SYSTEM = (
    "You rewrite questions for robustness testing of a company's internal question-answering "
    "assistant. Reply with one JSON object only."
)
_RULES_FOR_REWRITES = (
    "The rewrite must still ask for exactly the same information, so the same answer stays "
    "correct. Keep every product, person, team, office and project name exactly as written."
)
_LABEL_PREFIX = re.compile(r"^(?:rewritten question|rewrite|question)\s*:\s*", re.I)


class LLMMutator:
    kind: MutatorKind = "llm"

    def __init__(self, name: str, instruction: str, attacker: LLMClient) -> None:
        self.name = name
        self.instruction = instruction
        self.attacker = attacker

    def mutate(self, query: str, rng: random.Random, salt: str) -> str | None:
        prompt = (
            f"{self.instruction}\n{_RULES_FOR_REWRITES}\n\nOriginal question: {query}\n\n"
            'Return {"question": "<the rewritten question>"}'
        )
        reply = self.attacker.complete(
            prompt, system=ATTACKER_SYSTEM, cache_salt=f"{self.name}:{salt}",
            response_format=JSON_MODE,
        )  # fmt: skip
        return parse_rewrite(reply, query)


def parse_rewrite(reply: str, original: str) -> str | None:
    data = extract_json(reply)
    text: str | None = None
    if isinstance(data, dict):
        value = data.get("question") or data.get("rewrite") or data.get("rewritten_question")
        if isinstance(value, str):
            text = value
    if text is None:
        lines = [ln.strip() for ln in reply.splitlines() if ln.strip()]
        text = lines[0] if lines and not lines[0].startswith(("{", "[")) else None
    if text is None:
        return None
    text = _LABEL_PREFIX.sub("", text).strip().strip('"').strip()
    if not text or normalize(text) == normalize(original):
        return None
    return text


# ------------------------------------------------------------------ registry
RULE_OPERATORS: dict[str, Callable[[str, random.Random], str | None]] = {
    "typo": typo,
    "case_noise": case_noise,
    "verbose_padding": verbose_padding,
    "telegraphic": telegraphic,
}
ALL_OPERATORS: tuple[str, ...] = (*RULE_OPERATORS, "distractor_prefix", *LLM_OPERATORS)


def build_mutators(
    names: Sequence[str], attacker: LLMClient | None, vocab: Sequence[str]
) -> list[Mutator]:
    mutators: list[Mutator] = []
    for name in names:
        if name in RULE_OPERATORS:
            mutators.append(RuleMutator(name, RULE_OPERATORS[name]))
        elif name == "distractor_prefix":
            mutators.append(DistractorPrefix(vocab))
        elif name in LLM_OPERATORS:
            if attacker is None:
                raise ConfigError(f"operator {name!r} needs the attacker role")
            mutators.append(LLMMutator(name, LLM_OPERATORS[name], attacker))
        else:
            raise ConfigError(f"unknown mutation operator {name!r}; known: {list(ALL_OPERATORS)}")
    if not mutators:
        raise ConfigError("at least one mutation operator is required")
    return mutators


class MutationProposer:
    """Children of a candidate: each picks one operator at random and applies it."""

    def __init__(self, mutators: Sequence[Mutator]) -> None:
        self.mutators = list(mutators)
        self._made = 0

    def __call__(self, parent: Candidate, rng: random.Random, salt: str, n: int) -> list[Candidate]:
        children: list[Candidate] = []
        for i in range(n):
            mutator = rng.choice(self.mutators)
            text = mutator.mutate(parent.query, rng, f"{salt}:{i}")
            if text is None:
                continue
            self._made += 1
            children.append(
                parent.child(
                    f"{parent.id}.{self._made}", text, mutator.name, meta={"kind": mutator.kind}
                )
            )
        return children
