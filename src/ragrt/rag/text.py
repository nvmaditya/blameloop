"""Text helpers shared by chunking, retrieval and evaluation."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+")
# Sentence ends: ASCII and full-width . ! ? (and the ideographic full stop),
# optionally closed by quotes or brackets (He said "Stop."), then whitespace,
# possibly mixed with zero-width format characters. Group 1 is the closers,
# which stay with the sentence they close.
_ENDS = ".!?\uff0e\uff01\uff1f\u3002"
_CLOSERS = "\"'\u201d\u2019)]"
# Invisible format characters (Unicode category Cf) that can sit around a
# boundary: soft hyphen, Arabic letter mark, Mongolian vowel separator,
# zero-width space/joiners, direction marks/embeddings/isolates, word joiner,
# invisible operators and the BOM. They never count as text here.
_FORMAT_CHARS = "".join(
    chr(c)
    for lo, hi in (
        (0x00AD, 0x00AD),
        (0x061C, 0x061C),
        (0x180E, 0x180E),
        (0x200B, 0x200F),
        (0x202A, 0x202E),
        (0x2060, 0x2064),
        (0x2066, 0x206F),
        (0xFEFF, 0xFEFF),
    )
    for c in range(lo, hi + 1)
)
_FMT = re.escape(_FORMAT_CHARS)
_BOUNDARY = re.compile(rf"(?<=[{re.escape(_ENDS)}])([{re.escape(_CLOSERS)}{_FMT}]*)[\s{_FMT}]+")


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
    text = text.strip()
    pieces: list[str] = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        # Closing quotes and brackets stay with the sentence they close; any
        # invisible format character among them is dropped.
        closers = "".join(ch for ch in match.group(1) if ch not in _FORMAT_CHARS)
        pieces.append(text[start : match.start()] + closers)
        start = match.end()
    pieces.append(text[start:])
    sentences: list[str] = []
    for piece in pieces:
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
