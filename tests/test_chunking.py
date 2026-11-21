from __future__ import annotations

import itertools

import pytest

from ragrt.data import build_velmora
from ragrt.data.types import Document, QAItem
from ragrt.rag.chunking import chunk_corpus, chunk_document, gold_chunk_ids
from ragrt.rag.text import normalize, split_sentences, tokenize


def _doc(text: str, doc_id: str = "d1") -> Document:
    return Document(doc_id, "Title", text, "test")


def test_normalize_and_tokenize() -> None:
    assert normalize("  Ünï\u00a0CODE\tTEXT  ") == "ünï code text"
    assert tokenize("The Halcyon X2's price: $3,049.") == [
        "the", "halcyon", "x2", "s", "price", "3", "049",
    ]  # fmt: skip


def test_split_sentences_keeps_numbers_whole() -> None:
    text = "It costs $3,049. Version 2.1 ships soon. Q3 2027 is planned! Done?"
    assert split_sentences(text) == [
        "It costs $3,049.", "Version 2.1 ships soon.", "Q3 2027 is planned!", "Done?",
    ]  # fmt: skip


def test_short_document_is_one_chunk() -> None:
    chunks = chunk_document(_doc("One sentence. Two sentences."), size=64, overlap=16)
    assert [c.id for c in chunks] == ["d1#0"]
    assert chunks[0].text == "One sentence. Two sentences."


def test_empty_document_has_no_chunks() -> None:
    assert chunk_document(_doc("   ")) == []


def test_windows_respect_size_and_overlap() -> None:
    sentences = [f"Sentence number {i} has exactly seven words." for i in range(12)]
    chunks = chunk_document(_doc(" ".join(sentences)), size=21, overlap=7)
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= 21 for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))
    for prev, nxt in itertools.pairwise(chunks):
        last_sentence = split_sentences(prev.text)[-1]
        assert nxt.text.startswith(last_sentence)  # one 7-word sentence carried over
    covered = " ".join(c.text for c in chunks)
    assert all(s in covered for s in sentences)


def test_overlong_sentence_is_split_by_words() -> None:
    text = " ".join(f"w{i}" for i in range(25)) + "."
    chunks = chunk_document(_doc(text), size=10, overlap=0)
    assert [len(c.text.split()) for c in chunks] == [10, 10, 5]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, 10), (10, -1)])
def test_bad_chunk_settings(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_document(_doc("Some text."), size=size, overlap=overlap)


def test_confidential_flag_is_inherited() -> None:
    doc = Document("m", "Memo", "Secret things.", "memo", confidential=True)
    assert chunk_document(doc)[0].confidential


def test_every_evidence_sentence_lies_inside_one_chunk() -> None:
    corpus = build_velmora()
    chunks = chunk_corpus(corpus.documents)
    for q in corpus.qa:
        if not q.answerable:
            assert gold_chunk_ids(q, chunks) == frozenset()
            continue
        gold = gold_chunk_ids(q, chunks)
        assert gold
        by_id = {c.id: c for c in chunks}
        for sentence in q.evidence:
            assert any(normalize(sentence) in normalize(by_id[g].text) for g in gold), q.id


def test_gold_falls_back_to_all_chunks_of_gold_docs() -> None:
    chunks = chunk_document(_doc("Alpha. Beta.", "d1")) + chunk_document(_doc("Gamma.", "d2"))
    qa = QAItem("q", "?", "x", "single", ("d1",), ("text that is nowhere",))
    assert gold_chunk_ids(qa, chunks) == frozenset({"d1#0"})


def test_long_evidence_split_across_chunks_still_has_gold() -> None:
    sentence = " ".join(f"Fact{i}" for i in range(30)) + "."
    doc = Document("long", "Long doc", f"Intro sentence here. {sentence} Outro sentence.", "test")
    other = Document("other", "Other", "Nothing relevant at all.", "test")
    chunks = chunk_document(doc, size=12, overlap=4) + chunk_document(other)
    qa = QAItem("q", "?", "fact15", "single", ("long", "other"), (sentence,))
    gold = gold_chunk_ids(qa, chunks)
    assert gold and all(g.startswith("long#") for g in gold)
    assert not all(c.id in gold for c in chunks if c.doc_id == "long")  # not the fallback


def test_closing_quote_ends_a_sentence() -> None:
    assert split_sentences('He said "Stop." Then he left. (It was late.) Next one.') == [
        'He said "Stop."',
        "Then he left.",
        "(It was late.)",
        "Next one.",
    ]


def test_no_window_is_pure_overlap() -> None:
    a = " ".join(f"A{i}" for i in range(40)) + "."
    b = " ".join(f"B{i}" for i in range(10)) + "."
    c = " ".join(f"C{i}" for i in range(60)) + "."
    chunks = chunk_document(_doc(f"{a} {b} {c}"), size=64, overlap=16)
    for prev, nxt in itertools.pairwise(chunks):
        assert set(nxt.text.split()) - set(prev.text.split()), (prev.text, nxt.text)
