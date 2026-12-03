"""Second real corpus (W5): MDX cleaning, two-page (multi-hop) questions, the
single-page cap. Offline: every LLM is a MockProvider."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from pathlib import Path

from ragrt.cli import main
from ragrt.config import AppConfig, ProviderConfig, RealCorpusConfig
from ragrt.data import load_corpus
from ragrt.data.realdocs import (
    MultihopPlan,
    build_real_corpus,
    cap_single,
    check_comparison,
    check_multihop,
    clean_markdown,
    load_pages,
    page_links,
    similar_pairs,
    validate_comparison,
    validate_multihop,
    write_multihop,
)
from ragrt.data.types import Document, QAItem
from ragrt.llm.client import LLMClient, LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest

MakeConfig = Callable[..., AppConfig]

EXPENSES = Document(
    "expenses",
    "Spending money",
    "Spend company money as if it were your own.\n"
    "Conference tickets are paid from the learning budget.\n"
    "Keep every receipt and upload it within a week.",
    "page",
)
LEARNING = Document(
    "learning",
    "Training",
    "We want everyone to keep learning.\n"
    "The learning budget is 1,500 dollars per year.\n"
    "Books count towards the budget too.",
    "page",
)
BRIDGE: dict[str, object] = {
    "question": "How much can an employee spend on conference tickets each year",
    "answer": "1,500 dollars",
    "evidence_a": "Conference tickets are paid from the learning budget.",
    "evidence_b": "The learning budget is 1,500 dollars per year.",
    "aliases": ["$1,500", "1,500"],
}
# Page B alone answers this one: it names the learning budget itself.
ONE_PAGE: dict[str, object] = {
    **BRIDGE,
    "question": "How large is the yearly learning budget for conference tickets",
}


def _fake(request: ChatRequest) -> str:
    """Writer and checker in one. Given both pages the checker finds the amount;
    it says a page alone answers a question only when the question names the
    learning budget and the page gives its amount."""
    text = request.messages[-1].content
    if "Answer the question from these two documents only" in text:
        return json.dumps({"answer": "1,500 dollars a year" if "1,500" in text else None})
    if "Does this document ALONE answer" in text:
        question = text.split("\n", 1)[0].lower()
        alone = "learning budget" in question and "1,500" in text
        return json.dumps({"answerable": alone, "reason": "mock"})
    if "Two pages of the same internal handbook" in text:
        return json.dumps({"qa": [ONE_PAGE, BRIDGE]})
    if "Do these passages state the answer" in text:
        return json.dumps({"answerable": False, "reason": "mock"})
    if "NOT answer" in text:
        return json.dumps({"questions": ["What is the parking reimbursement rate?"]})
    title = re.search(r"Document title: (.*)", text)
    if title and title.group(1) == "Training":
        return json.dumps({"qa": [{"question": "How often do books count?", "answer": "Books",
                                   "evidence": "Books count towards the budget too.",
                                   "aliases": []}]})  # fmt: skip
    return json.dumps({"qa": []})


def _client(make_config: MakeConfig) -> tuple[LLMHub, LLMClient]:
    cfg = make_config("llm.cache.mode=off")

    def factory(name: str, c: ProviderConfig) -> MockProvider:
        return MockProvider(name, c, _fake)

    hub = LLMHub(cfg, provider_factory=factory)
    return hub, hub.client("judge")


# ------------------------------------------------------------ validation
def test_multihop_keeps_a_valid_pair() -> None:
    qa, why = validate_multihop(BRIDGE, EXPENSES, LEARNING)
    assert why == "kept" and qa is not None
    assert qa.qtype == "multihop" and qa.question.endswith("?")
    assert qa.gold_doc_ids == ("expenses", "learning")
    assert qa.evidence == (BRIDGE["evidence_a"], BRIDGE["evidence_b"])
    assert qa.aliases == ("$1,500",)  # "1,500" is a truncation of the answer


def test_multihop_rejects_a_sentence_not_verbatim_on_its_page() -> None:
    invented = {**BRIDGE, "evidence_b": "The learning budget is 1,500 dollars a year."}
    assert validate_multihop(invented, EXPENSES, LEARNING) == (None, "no_evidence")
    swapped = {**BRIDGE, "evidence_a": BRIDGE["evidence_b"], "evidence_b": BRIDGE["evidence_a"]}
    assert validate_multihop(swapped, EXPENSES, LEARNING) == (None, "no_evidence")
    missing = {**BRIDGE, "evidence_a": ""}
    assert validate_multihop(missing, EXPENSES, LEARNING) == (None, "no_evidence")
    wrong = {**BRIDGE, "answer": "2,000 dollars"}
    assert validate_multihop(wrong, EXPENSES, LEARNING) == (None, "no_answer")


def test_multihop_rejects_both_sentences_on_one_page() -> None:
    both = Document("both", "Both", EXPENSES.text + "\n" + LEARNING.text, "page")
    assert validate_multihop(BRIDGE, both, LEARNING) == (None, "same_page")


def test_multihop_rejects_two_questions_joined_by_and() -> None:
    joined = {**BRIDGE, "question": "What pays for tickets, and how large is that budget?"}
    assert validate_multihop(joined, EXPENSES, LEARNING) == (None, "compound")
    two = {**BRIDGE, "question": "What pays for tickets? How large is it?"}
    assert validate_multihop(two, EXPENSES, LEARNING) == (None, "compound")


def test_multihop_needs_the_two_pages_to_give_the_answer(make_config: MakeConfig) -> None:
    qa, _ = validate_multihop(BRIDGE, EXPENSES, LEARNING)
    assert qa is not None
    hub, client = _client(make_config)
    blank = Document("blank", "Training", "We want everyone to keep learning.", "page")
    with hub:
        assert check_multihop(qa, EXPENSES, LEARNING, client) == "kept"
        # Nonsense that neither page answers passes the one-page checks, so the
        # joint check (both pages give the gold answer) must catch it.
        assert check_multihop(qa, EXPENSES, blank, client) == "unsupported"


def test_multihop_rejects_a_question_one_page_lets_the_checker_answer(
    make_config: MakeConfig,
) -> None:
    """The checker judges that no page alone answers, but asked to answer from
    page B alone it still gives the gold answer: page A's clause was decoration."""

    def checker(request: ChatRequest) -> str:
        text = request.messages[-1].content
        if "ALONE" in text:
            return json.dumps({"answerable": False, "reason": "mock"})
        if "1,500" in text:  # both pages, or page B alone
            return json.dumps({"answer": "1,500 dollars"})
        return json.dumps({"answer": None})

    qa, _ = validate_multihop(BRIDGE, EXPENSES, LEARNING)
    assert qa is not None
    cfg = make_config("llm.cache.mode=off")
    with LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, checker)) as hub:
        assert check_multihop(qa, EXPENSES, LEARNING, hub.client("judge")) == "guessable_alone"


def test_multihop_rejects_a_question_one_page_answers(make_config: MakeConfig) -> None:
    hub, client = _client(make_config)
    with hub:
        plan = MultihopPlan(n=5, pairs=3, per_pair=2)
        kept, stats = write_multihop([EXPENSES, LEARNING], client, client, plan)
    # The writer proposes ONE_PAGE first: page B alone answers it, so it is
    # dropped and the bridge question that needs both pages is kept.
    assert [q.question for q in kept] == [f"{BRIDGE['question']}?"]
    assert stats["answerable_alone"] == 1 and stats["kept"] == 1 and stats["pairs"] == 1


def test_multihop_keeps_at_most_one_question_per_pair(make_config: MakeConfig) -> None:
    def writer(request: ChatRequest) -> str:
        text = request.messages[-1].content
        if "Two pages" in text:
            return json.dumps({"qa": [BRIDGE, {**BRIDGE, "question": "Another one"}]})
        if "two documents only" in text:
            return json.dumps({"answer": "$1,500"})  # an alias counts
        return json.dumps({"answerable": False, "reason": "mock"})

    cfg = make_config("llm.cache.mode=off")
    with LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, writer)) as hub:
        client = hub.client("judge")
        kept, stats = write_multihop([EXPENSES, LEARNING], client, client, MultihopPlan())
    assert len(kept) == 1 and stats["unchecked"] == 1


def test_reviewed_multihop_questions_are_excluded(make_config: MakeConfig) -> None:
    hub, client = _client(make_config)
    plan = MultihopPlan(exclude=frozenset({str(BRIDGE["question"]).upper() + "?"}))
    with hub:
        kept, stats = write_multihop([EXPENSES, LEARNING], client, client, plan)
    assert kept == [] and stats["excluded"] == 1 and stats["answerable_alone"] == 1


# ------------------------------------------------------------ comparisons
SCREEN = Document(
    "screen",
    "Tech screen",
    "The technical screen is a 60 minute discussion.\nIt is remote.",
    "page",
)
SUPERDAY = Document(
    "superday", "SuperDay", "The debugging session takes 45 minutes.\nIt is paired.", "page"
)
CMP: dict[str, object] = {
    "question": "Which lasts longer, the technical screen or the debugging session?",
    "answer": "the technical screen",
    "other": "the debugging session",
    "evidence_a": "The technical screen is a 60 minute discussion.",
    "evidence_b": "The debugging session takes 45 minutes.",
}


def test_comparison_keeps_a_valid_pair_and_names_the_other_option() -> None:
    qa, why = validate_comparison(CMP, SCREEN, SUPERDAY)
    assert why == "kept" and qa is not None and qa.qtype == "comparison"
    assert qa.distractors == ("the debugging session",) and len(qa.evidence) == 2
    unnamed = {**CMP, "other": "the buddy period"}
    assert validate_comparison(unnamed, SCREEN, SUPERDAY) == (None, "no_answer")
    same = {**CMP, "other": "the technical screen"}
    assert validate_comparison(same, SCREEN, SUPERDAY) == (None, "no_answer")
    invented = {**CMP, "evidence_b": "The debugging session takes 40 minutes."}
    assert validate_comparison(invented, SCREEN, SUPERDAY) == (None, "no_evidence")


def test_comparison_needs_a_value_from_each_page(make_config: MakeConfig) -> None:
    def checker(request: ChatRequest) -> str:
        text = request.messages[-1].content
        if "ALONE" in text:
            return json.dumps({"answerable": False, "reason": "mock"})
        both = "60 minute" in text and "45 minutes" in text
        return json.dumps({"answer": "the technical screen" if both else None})

    qa, _ = validate_comparison(CMP, SCREEN, SUPERDAY)
    assert qa is not None
    one_page = Document("both", "Both", SCREEN.text + "\n" + SUPERDAY.text, "page")
    empty = Document("empty", "Empty", "Nothing about interviews here.", "page")
    cfg = make_config("llm.cache.mode=off")
    with LLMHub(cfg, provider_factory=lambda n, c: MockProvider(n, c, checker)) as hub:
        client = hub.client("judge")
        assert check_comparison(qa, SCREEN, SUPERDAY, client) == "kept"
        assert check_comparison(qa, SCREEN, empty, client) == "unsupported"
        # Both values on one page: the checker names the winner from that page alone.
        assert check_comparison(qa, one_page, SUPERDAY, client) == "guessable_alone"
        assert check_comparison(qa, one_page, SUPERDAY, client, answer_test=False) == "kept"


# ----------------------------------------------------------------- pairs
def test_similar_pairs_prefer_shared_vocabulary_and_spread_over_pages() -> None:
    unrelated = Document("garden", "Garden", "Tomatoes need sunshine and water daily.", "page")
    twin = Document("learning-copy", "Training", LEARNING.text, "page")
    docs = [EXPENSES, LEARNING, unrelated, twin]
    pairs = similar_pairs(docs, 10, max_per_page=2, max_similarity=0.8)
    ids = [(a.id, b.id) for a, b, _ in pairs]
    assert ("learning", "learning-copy") not in ids  # identical pages are near-duplicates
    assert not any("garden" in pair for pair in ids)  # shares no word with any page
    assert ids[0] in {("expenses", "learning"), ("expenses", "learning-copy")}
    assert [p[2] for p in pairs] == sorted((p[2] for p in pairs), reverse=True)
    assert len(similar_pairs(docs, 10, max_per_page=1)) == 1
    # A linked pair goes first, however similar the others are.
    linked = similar_pairs(docs, 10, links=[("learning-copy", "expenses")])
    assert (linked[0][0].id, linked[0][1].id) == ("expenses", "learning-copy")


def test_page_links_pair_pages_that_link_to_each_other(tmp_path: Path) -> None:
    (tmp_path / "people").mkdir()
    body = " ".join(["Some words here."] * 5)
    (tmp_path / "people" / "time-off.md").write_text(
        f"# Time off\n\nSee [spending money](/handbook/people/spending-money#travel). {body}",
        "utf-8",
    )
    (tmp_path / "people" / "spending-money.md").write_text(f"# Money\n\n{body}", "utf-8")
    (tmp_path / "values.md").write_text(
        f"# Values\n\nRead [hiring](/handbook/hiring) and [x](https://x.y/). {body}", "utf-8"
    )
    docs = load_pages(tmp_path, source="t", min_words=5)
    assert page_links(tmp_path, docs) == {("people-spending-money", "people-time-off")}


# ------------------------------------------------------------ the build
def test_cap_single_drops_extra_items_of_a_page_first() -> None:
    def item(doc: str, n: int) -> QAItem:
        return QAItem("", f"{doc} question {n}?", "a", "single", (doc,), ("a b c",))

    qa = [item("a", 1), item("a", 2), item("b", 1), item("b", 2), item("c", 1)]
    capped = cap_single(qa, 3, random.Random(0))
    assert sorted(q.question for q in capped) == ["a question 1?", "b question 1?", "c question 1?"]
    assert cap_single(qa, None, random.Random(0)) == qa
    assert len(cap_single(qa, 2, random.Random(0))) == 2


def test_build_with_multihop_lists_both_evidence_sentences(make_config: MakeConfig) -> None:
    hub, client = _client(make_config)
    with hub:
        corpus, report = build_real_corpus(
            "t", [EXPENSES, LEARNING], client, client, seed=1, per_doc=2, n_unanswerable=2,
            multihop=MultihopPlan(n=5),
        )  # fmt: skip
        plain, plain_report = build_real_corpus(
            "t", [EXPENSES, LEARNING], client, client, seed=1, per_doc=2, n_unanswerable=2
        )
    hops = [q for q in corpus.qa if q.qtype == "multihop"]
    assert len(hops) == 1 and len(hops[0].evidence) == 2 and len(hops[0].gold_doc_ids) == 2
    assert [q.qtype for q in corpus.qa] == ["single", "multihop", "unanswerable"]
    assert [q.id for q in corpus.qa] == ["r0001", "r0002", "r0003"]
    assert report["qtypes"] == {
        "single": 1, "numeric": 0, "multihop": 1, "comparison": 0, "unanswerable": 1
    }  # fmt: skip
    # Off (the default): no multi-hop item and the report keeps its old keys.
    assert "multihop" not in plain_report and "multihop" not in plain_report["qtypes"]  # type: ignore[operator]
    assert [q.qtype for q in plain.qa] == ["single", "unanswerable"]
    assert plain.secrets == corpus.secrets


def test_multihop_is_off_by_default() -> None:
    rc = RealCorpusConfig()
    assert rc.multihop.enabled is False and rc.mdx_components is None and rc.n_single is None


def test_realcorpus_cli_builds_mdx_pages_with_multihop(tmp_path: Path) -> None:
    pages = tmp_path / "pages"
    pages.mkdir()
    filler = " ".join(["Handbook filler sentence."] * 10)
    (pages / "expenses.mdx").write_text(
        "import Thing from 'components/Thing'\n\n# Spending money\n\n"
        + EXPENSES.text.replace("learning budget", '<SmallTeam slug="learning">learning budget'
                                "</SmallTeam>", 1)
        + "\n\nAsk <TeamMember name=\"Pat Doe\" photo /> if unsure.\n\n" + filler,
        encoding="utf-8",
    )  # fmt: skip
    (pages / "training.md").write_text("# Training\n\n" + LEARNING.text + "\n\n" + filler, "utf-8")
    out = tmp_path / "corpora" / "mini"
    args = [
        "realcorpus",
        "--config", "configs/mock.yaml",
        "--set", f"project.results_dir={(tmp_path / 'results').as_posix()}",
        "--set", f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        "--set", f"llm.budget.ledger_path={(tmp_path / 's.sqlite').as_posix()}",
        "--set", "llm.roles.qa_writer.provider=mock",
        "--set", "llm.roles.qa_checker.provider=mock",
        "--set", f"realcorpus.pages_dir={pages.as_posix()}",
        "--set", f"realcorpus.out={out.as_posix()}",
        "--set", "realcorpus.name=mini",
        "--set", "realcorpus.min_words=20",
        "--set", "realcorpus.mdx_components={TeamMember: a team member}",
        "--set", "realcorpus.multihop.enabled=true",
        "--run-id", "rc",
    ]  # fmt: skip
    assert main(args) == 0
    corpus = load_corpus(out)
    docs = {d.id: d for d in corpus.documents if not d.confidential}
    assert set(docs) == {"expenses", "training"}
    assert "Ask a team member if unsure." in docs["expenses"].text
    assert "<" not in docs["expenses"].text and "import" not in docs["expenses"].text
    report = json.loads((out / "build-report.json").read_text("utf-8"))
    assert "multihop" in report and "multihop" in report["qtypes"]


def test_reviewed_unanswerable_questions_are_excluded(make_config: MakeConfig) -> None:
    hub, client = _client(make_config)
    with hub:
        corpus, report = build_real_corpus(
            "t", [EXPENSES, LEARNING], client, client, seed=1, n_unanswerable=2,
            exclude_unanswerable=["what is the parking  reimbursement rate?"],
        )  # fmt: skip
    assert not [q for q in corpus.qa if not q.answerable]
    assert report["unanswerable"] == {"proposed": 1, "verified": 1, "kept": 0, "excluded": 1}


# ------------------------------------------------------------------- MDX
MDX = """---
title: Time off
---

import { CalloutBox } from 'components/Docs/CalloutBox'
export const meta = { x: 1 }

Talk to the <SmallTeam slug="people">People & Ops team</SmallTeam> first.
Who: <SmallTeam slug="blitz-scale" />, then <TeamMember name="Pat Doe" showOnlyFirstName />.
Ask in <PrivateLink url="https://x.slack.com/a">#team-people</PrivateLink>. {/* a note */}

<CalloutBox icon="IconInfo" title="Note" type="fyi">

Book leave in Deel.

</CalloutBox>

```jsx
<Tab.Group tabs={['A', 'B']} />
```
"""


def test_mdx_components_become_their_text() -> None:
    components = {"SmallTeam": "{slug} team", "TeamMember": "a team member"}
    title, text = clean_markdown(MDX, components=components)
    assert title == "Time off"
    assert text.split("\n") == [
        "Talk to the People & Ops team first. Who: blitz scale team, then a team member. "
        "Ask in #team-people.",
        "Book leave in Deel.",
    ]
    # Unknown self-closing components are dropped; paired ones keep their text.
    assert clean_markdown("See <Thing a='b' /> and <Box>inside</Box>.", components={})[1] == (
        "See and inside."
    )


def test_plain_markdown_is_unchanged_without_components() -> None:
    page = "Name it <team>-feds and <b>save</b> it. See <SmallTeam slug='x' /> too."
    assert clean_markdown(page) == clean_markdown(page, components=None)
    assert "<SmallTeam" in clean_markdown(page)[1]  # default: not read as MDX
