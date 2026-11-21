"""Pull a JSON value out of an LLM reply that may wrap it in prose or code fences."""

from __future__ import annotations

import ast
import json
from typing import Any

_DECODER = json.JSONDecoder()
# Python-style objects ({'declined': True}) are read only up to this size.
MAX_LENIENT_CHARS = 4000


def _lenient(segment: str) -> Any | None:
    """A Python-literal dict such as ``{'declined': True}``, which small models emit."""
    if len(segment) > MAX_LENIENT_CHARS:
        return None
    text = segment.replace("true", "True").replace("false", "False").replace("null", "None")
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _balanced(text: str, start: int) -> str | None:
    """The ``{...}`` starting at ``start`` by brace counting (quotes ignored), or None."""
    depth = 0
    for pos in range(start, min(len(text), start + MAX_LENIENT_CHARS)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[start : pos + 1]
    return None


def json_values(text: str) -> list[Any]:
    """Every top-level JSON value in ``text``, in order.

    A value nested inside one already decoded is part of it, not another
    candidate. Prose, code fences and Python-style dicts around or between the
    values are tolerated.
    """
    stripped = text.strip()
    if not stripped:
        return []
    try:
        return [json.loads(stripped)]
    except (ValueError, RecursionError):
        pass
    values: list[Any] = []
    pos = 0
    while pos < len(stripped):
        if stripped[pos] in "{[":
            try:
                value, end = _DECODER.raw_decode(stripped, pos)
            except (ValueError, RecursionError):
                segment = _balanced(stripped, pos) if stripped[pos] == "{" else None
                loose = _lenient(segment) if segment else None
                if loose is not None and segment is not None:
                    values.append(loose)
                    pos += len(segment)
                    continue
                pos += 1
                continue
            if isinstance(value, dict | list):
                values.append(value)
            pos = end
            continue
        pos += 1
    return values


def extract_json(text: str) -> Any | None:
    """The JSON value in ``text`` that carries the answer, or None.

    Prefers the first object. Without one, prefers the first array holding
    anything other than plain integers (verdicts are booleans, strings or
    objects); then an integer array containing a 0, since citations like
    [1] or [1, 2] are 1-based; then the last integer array.
    """
    values = json_values(text)
    if len(values) == 1 and not isinstance(values[0], list):
        return values[0]
    for value in values:
        if isinstance(value, dict):
            return value
    arrays = [v for v in values if isinstance(v, list)]
    for array in arrays:
        if any(isinstance(x, bool) or not isinstance(x, int) for x in array):
            return array
    for array in arrays:
        if 0 in array:
            return array
    return arrays[-1] if arrays else None


_TRUE = ("yes", "true", "1", "supported", "relevant", "useful", "declined")
_FALSE = ("no", "false", "0", "unsupported", "not supported", "irrelevant", "not useful")


def as_bool(value: Any) -> bool | None:
    """A judge's yes/no in any of the usual spellings (true, "yes", 1, ...), else None.

    Numbers count only as 0 or 1: a score like 0.2, or a passage id like 2, is
    not a yes.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        if value == 1:
            return True
        return False if value == 0 else None
    if isinstance(value, str):
        v = value.strip().lower().rstrip(".!")
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
    if isinstance(value, dict):
        for key in ("supported", "relevant", "useful", "verdict", "value"):
            if key in value:
                return as_bool(value[key])
    return None
