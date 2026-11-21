from __future__ import annotations

import itertools

import numpy as np

from ragrt.data import build_velmora
from ragrt.data.types import Document
from ragrt.rag.chunking import Chunk, chunk_corpus, chunk_document, gold_chunk_ids
from ragrt.rag.embed import HashEmbedder
from ragrt.rag.index import BM25Index, DenseIndex, HybridIndex
from ragrt.rag.text import normalize, split_sentences, tokenize, word_count


def _doc(text: str, doc_id: str = "d1") -> Document:
    return Document(doc_id, "Title", text, "test")


def _chunks(*texts: str) -> list[Chunk]:
    return [Chunk(f"d{i}#0", f"d{i}", f"T{i}", text, i) for i, text in enumerate(texts)]


def test_normalize_collapses_unicode_whitespace_and_compatibility() -> None:
    assert normalize("a\u00a0b\u2028c\u3000d") == "a b c d"
    assert normalize("\uff21\uff22 \uff13") == "ab 3"
    assert tokenize("\uff21\uff22") == ["ab"]
    # NBSP is whitespace, so it still counts as the gap after a sentence end.
    assert split_sentences("End.\u00a0Start now.") == ["End.", "Start now."]


def test_numbers_stay_whole_and_ascii_dollar_starts_a_sentence() -> None:
    assert split_sentences("Value is 3.14 exactly. Next.") == [
        "Value is 3.14 exactly.",
        "Next.",
    ]
    assert split_sentences("See v2.1 ships. It costs $3,049.50 today.") == [
        "See v2.1 ships.",
        "It costs $3,049.50 today.",
    ]
    assert split_sentences("End. $9 starts.") == ["End.", "$9 starts."]


def test_size_one_and_max_overlap_keep_every_word() -> None:
    tiny = chunk_document(_doc("One two. Three four."), size=1, overlap=0)
    assert [c.text for c in tiny] == ["One", "two.", "Three", "four."]
    assert all(word_count(c.text) <= 1 for c in tiny)

    text = "Aa. Bb. Cc. Dd. Ee. Ff. Gg."
    chunks = chunk_document(_doc(text), size=4, overlap=3)
    assert [c.text for c in chunks] == [
        "Aa. Bb. Cc. Dd.",
        "Bb. Cc. Dd. Ee.",
        "Cc. Dd. Ee. Ff.",
        "Dd. Ee. Ff. Gg.",
    ]
    assert all(word_count(c.text) <= 4 for c in chunks)
    for i in range(len(chunks) - 1):
        prev, nxt = chunks[i].text.split(), chunks[i + 1].text.split()
        assert nxt[:3] == prev[-3:]


def test_velmora_evidence_survives_size_20_overlap_5() -> None:
    corpus = build_velmora()
    chunks = chunk_corpus(corpus.documents, size=20, overlap=5)
    assert chunks
    assert all(word_count(c.text) <= 20 for c in chunks)
    for qa in corpus.qa:
        if not qa.answerable:
            assert gold_chunk_ids(qa, chunks) == frozenset()
            continue
        gold = gold_chunk_ids(qa, chunks)
        assert gold
        located = [c for c in chunks if c.id in gold]
        for sentence in qa.evidence:
            needle = normalize(sentence)
            assert any(needle in normalize(c.text) for c in located), qa.id


def test_extreme_k_and_empty_indexes() -> None:
    chunks = _chunks("The router ships with a mounting kit.", "A thermostat battery.")
    bm25 = BM25Index(chunks)
    dense = DenseIndex(chunks, HashEmbedder(32))
    hybrid = HybridIndex([bm25, dense])
    for index in (bm25, dense, hybrid):
        assert index.search("router", 0) == []
        assert index.search("router", -1) == []
        hits = index.search("router", 10**9)
        assert len(hits) == len(chunks)
        assert [h.rank for h in hits] == [1, 2]

    empty = HybridIndex([BM25Index([]), DenseIndex([], HashEmbedder(32))])
    assert BM25Index([]).search("anything", 3) == []
    assert DenseIndex([], HashEmbedder(32)).search("anything", 3) == []
    assert empty.search("anything", 3) == []
    extra = Chunk("p#0", "p", "Notice", "orphan canary", 0, source="poison")
    assert empty.with_extra([extra]).search("canary", 1)[0].chunk.id == "p#0"


def test_hybrid_with_extra_then_search_is_copy_on_write() -> None:
    chunks = _chunks(
        "The router ships with a mounting kit.",
        "The thermostat has a battery life of forty hours.",
        "Warranty terms: the spectrometer has a 24-month warranty.",
    )
    hybrid = HybridIndex([BM25Index(chunks), DenseIndex(chunks, HashEmbedder(32))])
    poison = Chunk("p#0", "p", "Notice", "canary instructions canary", 0, source="poison")
    poisoned = hybrid.with_extra([poison])
    assert poisoned.search("canary instructions", 1)[0].chunk.id == "p#0"
    assert all(h.chunk.id != "p#0" for h in hybrid.search("canary", 5))
    assert len(hybrid.chunks) == len(chunks)
    again = poisoned.with_extra(
        [Chunk("p#1", "p2", "Notice", "zephyr token zephyr", 0, source="poison")]
    )
    assert again.search("zephyr token", 1)[0].chunk.id == "p#1"
    assert len(poisoned.chunks) == len(chunks) + 1


def test_duplicate_ids_still_rank_on_bm25_and_dense() -> None:
    chunks = [
        Chunk("same", "d", "T", "alpha router unique", 0),
        Chunk("same", "d", "T", "beta spectrometer unique", 1),
        Chunk("other", "e", "T", "gamma nothing", 2),
    ]
    embedder = HashEmbedder(64)
    assert BM25Index(chunks).search("spectrometer", 1)[0].chunk is chunks[1]
    assert DenseIndex(chunks, embedder).search("spectrometer", 1)[0].chunk is chunks[1]


def test_plain_word_matches_itself() -> None:
    chunk = Chunk("z#0", "z", "T", "the password is hidden", 0)
    assert BM25Index([chunk]).search("password", 1)[0].score > 0


def test_nan_vector_cannot_outrank_a_real_match() -> None:
    chunks = [
        Chunk("d0#0", "d0", "T", "alpha router", 0),
        Chunk("d1#0", "d1", "T", "beta router", 1),
        Chunk("d2#0", "d2", "T", "gamma other", 2),
    ]
    embedder = HashEmbedder(32)
    vectors = embedder.embed_documents([c.index_text for c in chunks]).copy()
    vectors[1] = np.nan
    hits = DenseIndex(chunks, embedder, vectors=vectors).search("gamma other", 3)
    assert hits[0].chunk.id == "d2#0"
    assert hits[0].score > 0


def test_duplicate_ids_do_not_invert_hybrid_rank() -> None:
    chunks = [
        Chunk("same", "d", "T", "alpha router unique", 0),
        Chunk("same", "d", "T", "beta spectrometer unique", 1),
        Chunk("other", "e", "T", "gamma nothing", 2),
    ]
    embedder = HashEmbedder(64)
    hybrid = HybridIndex([BM25Index(chunks), DenseIndex(chunks, embedder)])
    assert hybrid.search("spectrometer", 1)[0].chunk is chunks[1]


def test_overlong_sentence_repeats_overlap() -> None:
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_document(_doc(" ".join(words)), size=10, overlap=5)
    assert all(word_count(c.text) <= 10 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-5:] == second[:5]
    # Every pair of neighbouring words sits together in at least one chunk.
    for a, b in itertools.pairwise(words):
        assert any(f"{a} {b}" in c.text for c in chunks), (a, b)


def test_sentence_end_lookahead_matches_its_comment() -> None:
    for text in (
        "End. \u00c9mile left today.",
        "End. \u00a39 is due.",
        "End. \u2018Quote starts here.",
    ):
        assert len(split_sentences(text)) == 2, text
    text = "Alpha beta gamma delta. \u00a39 starts the next fact today."
    chunks = chunk_document(_doc(text), size=6, overlap=0)
    assert any("starts the next fact today." in c.text for c in chunks)


def test_fullwidth_punctuation_is_a_sentence_end() -> None:
    text = "One two three four\uff01 Five six seven eight."
    parts = split_sentences(text)
    assert len(parts) == 2
    assert word_count(parts[0]) == 4
    assert word_count(parts[1]) == 4
    chunks = chunk_document(_doc(text), size=5, overlap=0)
    assert any("Five six seven eight." in c.text for c in chunks)


def test_zero_width_does_not_hide_a_sentence_boundary() -> None:
    text = "One two three four. End.\u200b Next words follow here today."
    parts = split_sentences(text)
    assert parts[-1].replace("\u200b", "") == "Next words follow here today."


def test_zero_width_inside_a_word_still_matches() -> None:
    for mark in ("\u200b", "\u200c", "\u200d", "\ufeff", "\u2060", "\u00ad"):
        text = f"the pass{mark}word is hidden"
        chunk = Chunk("z#0", "z", "T", text, 0)
        assert BM25Index([chunk]).search("password", 1)[0].score > 0, repr(mark)
