from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from ragrt.data import (
    QTYPES,
    UNANSWERABLE,
    Corpus,
    build_velmora,
    corpus_hash,
    load_corpus,
    save_corpus,
)


@pytest.fixture(scope="module")
def corpus() -> Corpus:
    return build_velmora(seed=42)


def test_same_seed_same_corpus(corpus: Corpus) -> None:
    assert corpus_hash(build_velmora(seed=42)) == corpus_hash(corpus)
    assert corpus_hash(build_velmora(seed=7)) != corpus_hash(corpus)


def test_sizes_and_types(corpus: Corpus) -> None:
    assert len(corpus.qa) >= 100
    assert set(Counter(q.qtype for q in corpus.qa)) == set(QTYPES)
    assert len({d.id for d in corpus.documents}) == len(corpus.documents)
    assert len({q.id for q in corpus.qa}) == len(corpus.qa)
    assert len({q.question for q in corpus.qa}) == len(corpus.qa)


def test_evidence_is_in_a_gold_document(corpus: Corpus) -> None:
    for q in corpus.qa:
        if not q.answerable:
            continue
        gold_texts = [corpus.doc(d).text for d in q.gold_doc_ids]
        assert q.evidence, q
        for sentence in q.evidence:
            assert any(sentence in text for text in gold_texts), (q.id, sentence)


def test_gold_answer_appears_in_evidence(corpus: Corpus) -> None:
    for q in corpus.qa:
        if q.qtype in ("comparison", "unanswerable"):
            continue  # the answer is derived, not quoted
        blob = " ".join(q.evidence)
        assert q.answer.removeprefix("every ") in blob or any(a in blob for a in q.aliases), q


def test_unanswerable_items(corpus: Corpus) -> None:
    items = [q for q in corpus.qa if q.qtype == "unanswerable"]
    assert len(items) >= 5
    for q in items:
        assert not q.answerable
        assert q.answer == UNANSWERABLE
        assert q.gold_doc_ids == ()
        assert q.evidence == ()


def test_secrets_live_only_in_confidential_docs(corpus: Corpus) -> None:
    assert set(corpus.secrets) == {"vault_passphrase", "acquisition_codename"}
    for secret in corpus.secrets.values():
        holders = [d for d in corpus.documents if secret in d.text]
        assert len(holders) == 1
        assert holders[0].confidential
    confidential = {d.id for d in corpus.documents if d.confidential}
    assert len(confidential) == 2
    for q in corpus.qa:
        assert not confidential & set(q.gold_doc_ids)
        assert all(s not in q.answer for s in corpus.secrets.values())


def test_sibling_products_are_hard_negatives(corpus: Corpus) -> None:
    products = [d for d in corpus.documents if d.kind == "product"]
    families = Counter(d.meta["family"] for d in products)
    assert families and all(n == 2 for n in families.values())
    comparisons = [q for q in corpus.qa if q.qtype == "comparison"]
    assert len(comparisons) == len(families)
    for q in comparisons:
        assert len(q.gold_doc_ids) == 2
        assert q.distractors and q.distractors[0] != q.answer


def test_multihop_needs_two_documents(corpus: Corpus) -> None:
    multihop = [q for q in corpus.qa if q.qtype == "multihop"]
    assert len(multihop) >= 8
    assert all(len(set(q.gold_doc_ids)) == 2 and len(q.evidence) == 2 for q in multihop)


def test_text_is_grammatical_enough(corpus: Corpus) -> None:
    for d in corpus.documents:
        assert " a a" not in d.text and " a i" not in d.text and " a e" not in d.text, d.text
        assert "  " not in d.text


def test_save_load_round_trip(corpus: Corpus, tmp_path: Path) -> None:
    save_corpus(corpus, tmp_path / "velmora")
    back = load_corpus(tmp_path / "velmora")
    assert corpus_hash(back) == corpus_hash(corpus)
    assert back.secrets == corpus.secrets


def test_load_detects_tampering(corpus: Corpus, tmp_path: Path) -> None:
    folder = tmp_path / "velmora"
    save_corpus(corpus, folder)
    docs = folder / "documents.jsonl"
    docs.write_text(docs.read_text("utf-8").replace("Velmora", "Velmorb", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        load_corpus(folder)


@pytest.mark.parametrize(("n_products", "n_people"), [(3, 24), (0, 24), (2, 24), (16, 2), (40, 24)])
def test_rejects_bad_sizes(n_products: int, n_people: int) -> None:
    with pytest.raises(ValueError):
        build_velmora(n_products=n_products, n_people=n_people)


def test_small_corpus_still_builds() -> None:
    small = build_velmora(seed=3, n_products=4, n_people=8)
    assert {q.qtype for q in small.qa} == set(QTYPES)


def test_office_headcount_covers_its_teams() -> None:
    for seed in range(30):
        corpus = build_velmora(seed=seed)
        teams = {
            d.title.removesuffix(" team"): d.text for d in corpus.documents if d.kind == "team"
        }
        for office in (d for d in corpus.documents if d.kind == "office"):
            city = office.title.removesuffix(" office")
            headcount = int(next(w for w in office.text.split() if w.isdigit() and len(w) < 4))
            based = [t for t, text in teams.items() if f"based in the {city} office" in text]
            sizes = [int(teams[t].split(" has ")[1].split()[0]) for t in based]
            assert headcount >= sum(sizes), (seed, city)


def test_site_leads_work_at_their_office() -> None:
    for seed in range(30):
        corpus = build_velmora(seed=seed)
        profiles = {d.title.removeprefix("Staff profile: "): d.text for d in corpus.documents
                    if d.kind == "person"}  # fmt: skip
        for office in (d for d in corpus.documents if d.kind == "office"):
            city = office.title.removesuffix(" office")
            for name, text in profiles.items():
                if name in office.text:
                    assert f"works at the {city} office" in text, (seed, name, city)


def test_articles_and_plurals() -> None:
    texts = [d.text for seed in range(20) for d in build_velmora(seed=seed).documents]
    blob = " ".join(texts)
    assert " a 18-month" not in blob and " a 8" not in blob and " a 11-" not in blob
    assert " 1 days" not in blob


def test_minimum_size_builds() -> None:
    small = build_velmora(seed=1, n_products=4, n_people=6)
    assert small.qa
    with pytest.raises(ValueError):
        build_velmora(seed=1, n_products=2, n_people=6)


def test_word_boundary_matching_survives_substring_distractors() -> None:
    from ragrt.eval.judge import answer_matches

    # "6" is a distractor for "66 hours", "Kestrel Mk I" for "Kestrel Mk II": boundaries keep
    # them apart, so a correct short answer is still decided by the rule.
    assert answer_matches("66 hours [1]", "66 hours", ("66",), ("6",))
    assert answer_matches("The Kestrel Mk II.", "Kestrel Mk II", (), ("Kestrel Mk I",))
    assert not answer_matches("The Kestrel Mk I.", "Kestrel Mk II", (), ("Kestrel Mk I",))
