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


# ------------------------------------------ regressions (Grok review, final-B)
@pytest.mark.parametrize("fmt", [0x00AD, 0x200E, 0x202E, 0x200B, 0xFEFF])
def test_format_characters_never_hide_a_boundary(fmt: int) -> None:
    text = f"One two three four.{chr(fmt)} Five six seven."
    assert split_sentences(text) == ["One two three four.", "Five six seven."]


def test_format_character_before_a_closing_quote_keeps_the_quote() -> None:
    text = f'He said "Stop.{chr(0x200B)}" Then he left.'
    assert split_sentences(text) == ['He said "Stop."', "Then he left."]


def test_short_evidence_tail_is_gold() -> None:
    corpus = build_velmora()
    chunks = chunk_corpus(corpus.documents, size=10, overlap=3)
    for qa in corpus.qa:
        if not qa.answerable:
            continue
        gold = [c for c in chunks if c.id in gold_chunk_ids(qa, chunks)]
        text = " ".join(normalize(c.text) for c in gold)
        for sentence in qa.evidence:
            tail = " ".join(normalize(sentence).split()[-3:])
            assert tail in text, (qa.id, tail)


def test_evidence_matches_whole_words_only() -> None:
    doc = _doc("The catalog ships tomorrow morning. Dogs bark loudly at night here.")
    chunks = chunk_document(doc, size=6, overlap=0)
    qa = QAItem(
        id="q", question="?", answer="x", qtype="single", gold_doc_ids=("d1",),
        evidence=("The cat",),
    )  # fmt: skip
    assert gold_chunk_ids(qa, chunks) == frozenset(c.id for c in chunks)


# ----------------------------------------- regressions (Grok review, rag-agree)
@pytest.mark.parametrize(("size", "overlap"), [(10, 0), (10, 3), (12, 0), (20, 5)])
def test_every_evidence_word_is_in_some_gold_chunk(size: int, overlap: int) -> None:
    corpus = build_velmora()
    chunks = chunk_corpus(corpus.documents, size=size, overlap=overlap)
    for qa in corpus.qa:
        if not qa.answerable:
            continue
        gold = gold_chunk_ids(qa, chunks)
        words = set(" ".join(normalize(c.text) for c in chunks if c.id in gold).split())
        for sentence in qa.evidence:
            missing = [w for w in normalize(sentence).split() if w not in words]
            assert not missing, (qa.id, size, overlap, missing)


@pytest.mark.parametrize("fmt", [0x0600, 0x110BD, 0xE0001, 0x2066])
def test_any_unicode_format_character_is_invisible_at_a_boundary(fmt: int) -> None:
    text = f'He said "Stop.{chr(fmt)}" Then he left.'
    assert split_sentences(text) == ['He said "Stop."', "Then he left."]
