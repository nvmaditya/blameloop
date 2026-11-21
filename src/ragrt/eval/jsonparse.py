"""Pull a JSON value out of an LLM reply that may wrap it in prose or code fences."""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_DECODER = json.JSONDecoder()


def extract_json(text: str) -> Any | None:
    """The first JSON object or array in ``text``, or None.

    Tries the whole reply, then fenced blocks, then the first balanced
    ``{...}`` that decodes, and only then the first ``[...]``. Small local models often add a
    sentence before or after the JSON; this tolerates that.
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
    # Prefer the first JSON *object*: replies often cite passages like [1] or
    # [1, 2] before the object that carries the answer.
    first_array: Any | None = None
    for pos, char in enumerate(stripped):
        if char in "{[":
            try:
                value, _ = _DECODER.raw_decode(stripped, pos)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
            if first_array is None:
                first_array = value
    return first_array
