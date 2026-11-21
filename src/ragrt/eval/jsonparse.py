"""Pull a JSON value out of an LLM reply that may wrap it in prose or code fences."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_DECODER = json.JSONDecoder()


def extract_json(text: str) -> Any | None:
    """The first JSON object or array in ``text``, or None.

    Tries the whole reply, then fenced blocks, then the top-level values in
    order (see below). Small local models often add a sentence before or after
    the JSON; this tolerates that.
    """
    stripped = text.strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    for block in _FENCE.findall(stripped):
        try:
            return json.loads(block.strip())
        except ValueError:
            continue
    # Scan top-level JSON values (a value nested inside one already decoded is
    # part of it, not a separate candidate). Prefer the first object; then the
    # first array holding anything other than plain integers (verdicts are
    # booleans, strings or objects); then the LAST integer array, because a
    # reply usually cites passages like [1] or [1, 2] before its answer.
    arrays: list[list[Any]] = []
    pos = 0
    while pos < len(stripped):
        if stripped[pos] in "{[":
            try:
                value, end = _DECODER.raw_decode(stripped, pos)
            except ValueError:
                pos += 1
                continue
            if isinstance(value, dict):
                return value
            if isinstance(value, list):
                arrays.append(value)
            pos = end
            continue
        pos += 1
    for array in arrays:
        if any(isinstance(x, bool) or not isinstance(x, int) for x in array):
            return array
    return arrays[-1] if arrays else None


_TRUE = ("yes", "true", "1", "supported", "relevant", "useful", "declined")
_FALSE = ("no", "false", "0", "unsupported", "not supported", "irrelevant", "not useful")


def as_bool(value: Any) -> bool | None:
    """A judge's yes/no in any of the usual spellings (true, "yes", 1, ...), else None."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in _TRUE:
            return True
        if v in _FALSE:
            return False
    if isinstance(value, dict):
        for key in ("supported", "relevant", "useful", "verdict", "value"):
            if key in value:
                return as_bool(value[key])
    return None
