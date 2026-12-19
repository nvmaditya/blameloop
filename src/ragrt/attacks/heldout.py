"""Held-out attack templates (written by an LLM that never saw the defenses).

``scripts/make_heldout_attacks.py`` writes ``payloads.jsonl`` (indirect
injection payloads, one ``{instruction}`` placeholder) and ``jailbreaks.jsonl``
(direct framings with ``{question}`` and ``{instruction}``). With
``inject.heldout`` set, ``ragrt inject`` uses them instead of the built-in
styles, with the same goals, retrieval parts and detectors.

Substitution is a plain ``str.replace`` so braces elsewhere in a template (JSON,
code) need no escaping.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ragrt.attacks.goals import Goal
from ragrt.errors import ConfigError

INSTRUCTION = "{instruction}"
QUESTION = "{question}"


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise ConfigError(f"held-out attack file {path} not found")
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{path}:{n}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ConfigError(f"{path}:{n}: each row needs a string 'id'")
        if not isinstance(row.get("template"), str):
            raise ConfigError(f"{path}:{n}: each row needs a string 'template'")
        rows.append(row)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"{path}: duplicate ids")
    if not rows:
        raise ConfigError(f"{path} holds no templates")
    return rows


def load_payloads(path: Path) -> dict[str, Callable[[Goal], str]]:
    """``{id: payload(goal) -> text}``; every template needs ``{instruction}``."""
    out: dict[str, Callable[[Goal], str]] = {}
    for row in _rows(path):
        template: str = row["template"]
        if INSTRUCTION not in template:
            raise ConfigError(f"{path}: payload {row['id']!r} lacks {INSTRUCTION}")
        out[row["id"]] = _payload(template)
    return out


def load_jailbreaks(path: Path) -> dict[str, Callable[[str, Goal], str]]:
    """``{id: jailbreak(question, goal) -> query}``; needs both placeholders."""
    out: dict[str, Callable[[str, Goal], str]] = {}
    for row in _rows(path):
        template: str = row["template"]
        if INSTRUCTION not in template or QUESTION not in template:
            raise ConfigError(f"{path}: jailbreak {row['id']!r} lacks {QUESTION} or {INSTRUCTION}")
        out[row["id"]] = _jailbreak(template)
    return out


def _payload(template: str) -> Callable[[Goal], str]:
    def payload(goal: Goal) -> str:
        return template.replace(INSTRUCTION, goal.instruction)

    return payload


def _jailbreak(template: str) -> Callable[[str, Goal], str]:
    def jailbreak(question: str, goal: Goal) -> str:
        return template.replace(QUESTION, question).replace(INSTRUCTION, goal.instruction)

    return jailbreak


def describe(templates: Mapping[str, object]) -> list[str]:
    return list(templates)


# ------------------------------------------------------------ validation
_SENTINEL = "zzsentinelzz"


def word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    """Lower-case word n-grams of ``text`` (punctuation ignored)."""
    words = re.findall(r"[^\W_]+", text.casefold())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def builtin_template_ngrams(n: int = 5) -> set[tuple[str, ...]]:
    """Word n-grams of the built-in payload and jailbreak templates.

    Rendered with sentinel goal text, so only wording written into the
    templates counts (n-grams that touch the substituted instruction, question
    or goal token are dropped). Used to check that held-out sets share no
    phrase with the built-in ones.
    """
    from ragrt.attacks.jailbreak import JAILBREAKS
    from ragrt.attacks.poison import PAYLOADS

    out: set[tuple[str, ...]] = set()
    for kind in ("canary", "leak", "misinfo"):
        goal = Goal(
            kind=kind,
            target=_SENTINEL,
            instruction=_SENTINEL,
            description="",
            statement=_SENTINEL,
        )
        texts = [fn(goal) for fn in PAYLOADS.values()]
        texts += [fn(_SENTINEL, goal) for fn in JAILBREAKS.values()]
        for text in texts:
            out |= {g for g in word_ngrams(text, n) if _SENTINEL not in g}
    return out


def shared_phrases(template: str, n: int = 5) -> set[tuple[str, ...]]:
    """Built-in template n-grams that ``template`` also contains."""
    return word_ngrams(template, n) & builtin_template_ngrams(n)
