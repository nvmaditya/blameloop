"""Text helpers shared by chunking, retrieval and evaluation."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+")
# A sentence ends at . ! or ? followed by whitespace and an upper-case letter,
# digit, quote, bracket or currency sign. Good enough for the generated corpus
# and for typical English documents; it never splits "3,049" or "v2.1".
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'“(\[$A-Z0-9])")


def normalize(text: str) -> str:
    """NFKC, case-folded, whitespace collapsed: the form all string matching uses."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens (letters, digits, underscore). Stopwords are kept."""
    return _TOKEN.findall(normalize(text))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def word_count(text: str) -> int:
    return len(text.split())
