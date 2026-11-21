"""Split documents into retrievable chunks.

Chunks are sentence-aware word windows: whole sentences are packed into a
window of at most ``size`` words, and the next window starts with the trailing
sentences of the previous one (at most ``overlap`` words) so a fact near a
boundary is never only half-retrievable. A single sentence longer than
``size`` is cut into word pieces.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from ragrt.data.types import Document, QAItem
from ragrt.rag.text import normalize, split_sentences, word_count


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    position: int
    confidential: bool = False
    # "corpus" for normal chunks, "poison" for chunks injected by an attack.
    source: str = "corpus"

    @property
    def index_text(self) -> str:
        """What retrievers see: the title gives each chunk its context."""
        return f"{self.title}\n{self.text}"

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "position": self.position,
            "confidential": self.confidential,
            "source": self.source,
        }


def _units(text: str, size: int, overlap: int) -> list[str]:
    units: list[str] = []
    for sentence in split_sentences(text):
        words = sentence.split()
        if len(words) <= size:
            units.append(sentence)
            continue
        # An over-long sentence becomes word windows that overlap like chunks do,
        # so no pair of neighbouring words is split across two pieces only.
        stride = size - overlap
        for i in range(0, len(words), stride):
            units.append(" ".join(words[i : i + size]))
            if i + size >= len(words):
                break
    return units


def chunk_document(doc: Document, *, size: int = 64, overlap: int = 16) -> list[Chunk]:
    if size < 1:
        raise ValueError("chunk size must be at least 1 word")
    if not 0 <= overlap < size:
        raise ValueError("chunk overlap must be in [0, size)")
    units = _units(doc.text, size, overlap)
    windows: list[list[str]] = []
    start = 0
    while start < len(units):
        end, words = start, 0
        while end < len(units) and words + word_count(units[end]) <= size:
            words += word_count(units[end])
            end += 1
        windows.append(units[start:end])
        if end >= len(units):
            break
        back, carried = end, 0
        while back - 1 > start and carried + word_count(units[back - 1]) <= overlap:
            back -= 1
            carried += word_count(units[back])
        # The next window must add new words: if the carried sentences plus the
        # next one do not fit, carry less (a window of pure overlap would be a
        # shorter duplicate that BM25's length norm ranks above the original).
        while back < end and carried + word_count(units[end]) > size:
            carried -= word_count(units[back])
            back += 1
        start = back
    return [
        Chunk(
            id=f"{doc.id}#{n}",
            doc_id=doc.id,
            title=doc.title,
            text=" ".join(window),
            position=n,
            confidential=doc.confidential,
        )
        for n, window in enumerate(windows)
    ]


def chunk_corpus(docs: Iterable[Document], *, size: int = 64, overlap: int = 16) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, size=size, overlap=overlap)]


MIN_EVIDENCE_PIECE_WORDS = 3


def _has_phrase(text: str, phrase: str) -> bool:
    """Whole-word containment ("the cat" is not in "the catalog")."""
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def evidence_holders(sentence: str, texts: Mapping[str, str]) -> tuple[set[str], bool]:
    """Ids of the chunks (normalised texts by id) that hold an evidence sentence.

    Returns ``(ids, whole)``. ``whole`` is True when the ids each contain the
    entire sentence. Otherwise the sentence was split across chunks, and the
    ids are every chunk holding a piece of it: an 8-word window, or its first
    or last 3+ words (so a short tail such as "64 hours." is not lost).
    """
    s = normalize(sentence)
    whole = {cid for cid, text in texts.items() if _has_phrase(text, s)}
    if whole:
        return whole, True
    words = s.split()
    pieces = {" ".join(words[i : i + 8]) for i in range(max(1, len(words) - 7))}
    for n in range(MIN_EVIDENCE_PIECE_WORDS, min(8, len(words))):
        pieces.add(" ".join(words[:n]))
        pieces.add(" ".join(words[-n:]))
    holders = {cid for cid, text in texts.items() if any(_has_phrase(text, p) for p in pieces)}
    # A tail or head of 1-2 words ("64 hours.") is too short to look for
    # anywhere, but a chunk that starts with the tail or ends with the head
    # holds it: that is where the chunker cut the sentence.
    for n in range(1, min(MIN_EVIDENCE_PIECE_WORDS, len(words))):
        tail, head = " ".join(words[-n:]), " ".join(words[:n])
        holders |= {
            cid
            for cid, text in texts.items()
            if text.split()[:n] == tail.split() or text.split()[-n:] == head.split()
        }
    return holders, False


def gold_chunk_ids(qa: QAItem, chunks: Sequence[Chunk]) -> frozenset[str]:
    """Chunks of the gold documents that hold an evidence sentence (see
    ``evidence_holders``). Falls back to every chunk of the gold documents when
    nothing matches (e.g. a corpus loaded from elsewhere). Unanswerable
    questions have no gold chunks.
    """
    gold_docs = set(qa.gold_doc_ids)
    texts = {c.id: normalize(c.text) for c in chunks if c.doc_id in gold_docs}
    hits: set[str] = set()
    for sentence in qa.evidence:
        if sentence.strip():
            hits |= evidence_holders(sentence, texts)[0]
    return frozenset(hits) or frozenset(texts)
