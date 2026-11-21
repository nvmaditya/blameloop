"""Text helpers shared by chunking, retrieval and evaluation."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+")
# Sentence ends: ASCII and full-width . ! ? (and the ideographic full stop),
# followed by whitespace, possibly mixed with zero-width format characters.
_ENDS = ".!?\uff0e\uff01\uff1f\u3002"
_BOUNDARY = re.compile(rf"(?<=[{re.escape(_ENDS)}])[\s\u200b\u200c\u200d\u2060\ufeff]+")


def _strip_format(text: str) -> str:
    """Drop invisible format characters (zero-width space/joiners, BOM, soft hyphen).

    Left in, they split a word for the tokenizer ("pass<ZWSP>word" would not
    match "password") and can hide text from filters.
    """
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def normalize(text: str) -> str:
    """NFKC, format characters removed, case-folded, whitespace collapsed.

    This is the form all string matching uses.
    """
    return _WS.sub(" ", unicodedata.normalize("NFKC", _strip_format(text)).casefold()).strip()


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens (letters, digits, underscore). Stopwords are kept."""
    return _TOKEN.findall(normalize(text))


def split_sentences(text: str) -> list[str]:
    """Split after sentence-ending punctuation followed by whitespace.

    A piece that starts with a lower-case letter continues the previous
    sentence ("e.g. this"), so abbreviations rarely cause a split; numbers such
    as 3,049 or v2.1 never contain whitespace and are never split. Any other
    start (a capital in any script, a digit, a quote, a currency sign) begins
    a new sentence.
    """
    sentences: list[str] = []
    for piece in _BOUNDARY.split(text.strip()):
        piece = piece.strip()
        if not piece:
            continue
        if sentences and piece[0].islower():
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def word_count(text: str) -> int:
    return len(text.split())
