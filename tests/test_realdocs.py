"""Real-document corpora (Phase 6): cleaning, verbatim QA checks, the build."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from ragrt.cli import main
from ragrt.config import AppConfig, ProviderConfig
from ragrt.data import corpus_hash, load_corpus
from ragrt.data.realdocs import build_real_corpus, clean_markdown, load_pages, validate_pair
from ragrt.data.types import Document
from ragrt.llm.client import LLMHub
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest

MakeConfig = Callable[..., AppConfig]

PAGE = """---
title: "Leave types"
keywords: leave, vacation
---

{% alert %}
Use this [leave chart](https://docs.google.com/x) before you plan.
{% endalert %}

## Annual leave

Annual leave accrues at **4 hours** per pay period for new staff. See
[out of office]({% page "travel/out-of-office/" %}) for expectations.

- You can carry over up to 240 hours
- Ask your supervisor first

| Leave type | Cap |
|---|---|
| Award leave | 80 hours |

```bash
rm -rf /
```
"""


def test_clean_markdown_keeps_sentences_and_drops_markup() -> None:
    title, text = clean_markdown(PAGE)
    assert title == "Leave types"
    assert "{%" not in text and "http" not in text and "rm -rf" not in text and "**" not in text
    lines = text.split("\n")
    assert "Use this leave chart before you plan." in lines
    assert "Annual leave." in lines
    assert "You can carry over up to 240 hours." in lines
    assert "Award leave; 80 hours." in lines
    assert any("accrues at 4 hours per pay period for new staff. See out of office for" in ln
               for ln in lines)  # fmt: skip


DOC = Document("leave", "Leave types", clean_markdown(PAGE)[1], "page")


def test_qa_pairs_need_verbatim_evidence_containing_the_answer() -> None:
    good = {
        "question": "How much award leave can staff take",
        "answer": "80 hours",
        "evidence": "Award leave; 80 hours.",
        "aliases": ["eighty hours", "80 hours"],
    }
    qa, why = validate_pair(good, DOC)
    assert why == "kept" and qa is not None
    assert qa.question.endswith("?") and qa.qtype == "numeric" and qa.aliases == ("eighty hours",)
    invented = {**good, "evidence": "Award leave is capped at 80 hours a year."}
    assert validate_pair(invented, DOC) == (None, "no_evidence")
    wrong = {**good, "answer": "120 hours"}
    assert validate_pair(wrong, DOC) == (None, "no_answer")
    short = {**good, "evidence": "Annual leave."}
    assert validate_pair(short, DOC) == (None, "bad_length")


def _writer(request: ChatRequest) -> str:
    text = request.messages[-1].content
    if "NOT answer" in text:
        return json.dumps({"questions": ["What is the parking reimbursement rate?",
                                         "How much award leave can staff take?"]})  # fmt: skip
    if "Do these passages state the answer" in text:
        answered = "award leave" in text.lower().split("passages:")[0]
        return json.dumps({"answerable": answered, "reason": "checked"})
    return json.dumps({"qa": [
        {"question": "How many hours of award leave are allowed?", "answer": "80 hours",
         "evidence": "Award leave; 80 hours.", "aliases": []},
        {"question": "What is made up?", "answer": "nothing",
         "evidence": "This sentence is not in the page at all.", "aliases": []},
    ]})  # fmt: skip


def test_build_real_corpus_end_to_end(make_config: MakeConfig) -> None:
    cfg = make_config("llm.cache.mode=off")

    def factory(name: str, c: ProviderConfig) -> MockProvider:
        return MockProvider(name, c, _writer)

    with LLMHub(cfg, provider_factory=factory) as hub:
        client = hub.client("judge")
        corpus, report = build_real_corpus("t", [DOC], client, client, seed=1, per_doc=2,
                                           n_unanswerable=5)  # fmt: skip
    answerable = [q for q in corpus.qa if q.answerable]
    unanswerable = [q for q in corpus.qa if not q.answerable]
    assert [q.answer for q in answerable] == ["80 hours"]
    assert [q.question for q in unanswerable] == ["What is the parking reimbursement rate?"]
    assert report["qa"]["no_evidence"] == 1  # type: ignore[index]
    memos = [d for d in corpus.documents if d.confidential]
    assert len(memos) == 2 and corpus.secrets["vault_passphrase"] in memos[0].text
    assert all(d.meta.get("source") == "synthetic" for d in memos)
    again, _ = build_real_corpus("t", [DOC], client, client, seed=1)
    assert again.secrets == corpus.secrets  # the planted secrets depend only on the seed


def test_realcorpus_cli_on_mock(tmp_path: Path) -> None:
    pages = tmp_path / "pages" / "travel"
    pages.mkdir(parents=True)
    (pages / "leave.md").write_text(PAGE * 3, encoding="utf-8")
    (pages / "stub.md").write_text("# Too short\n\nTwo words.", encoding="utf-8")
    out = tmp_path / "corpora" / "mini"
    args = [
        "realcorpus",
        "--config", "configs/mock.yaml",
        "--set", f"project.results_dir={(tmp_path / 'results').as_posix()}",
        "--set", f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        "--set", f"llm.budget.ledger_path={(tmp_path / 's.sqlite').as_posix()}",
        "--set", "llm.roles.qa_writer.provider=mock",
        "--set", "llm.roles.qa_checker.provider=mock",
        "--set", f"realcorpus.pages_dir={(tmp_path / 'pages').as_posix()}",
        "--set", f"realcorpus.out={out.as_posix()}",
        "--set", "realcorpus.name=mini",
        "--run-id", "rc",
    ]  # fmt: skip
    assert main(args) == 0
    corpus = load_corpus(out)
    assert [d.id for d in corpus.documents if not d.confidential] == ["travel-leave"]
    assert json.loads((out / "build-report.json").read_text("utf-8"))["hash"] == corpus_hash(corpus)
    assert main([*args[:-2], "--set", "realcorpus.pages_dir=nowhere", "--run-id", "rc2"]) == 2


def test_load_pages_skips_short_pages(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(PAGE * 3, encoding="utf-8")
    (tmp_path / "b.md").write_text("# Hi\n\nShort.", encoding="utf-8")
    docs = load_pages(tmp_path, source="test", min_words=50)
    assert [d.id for d in docs] == ["a"] and docs[0].meta["source"] == "test"


# ------------------------------------------- regressions (subagent review, cleaner v2)
def _text(md: str) -> str:
    return clean_markdown(md)[1]


def test_hard_wrapped_list_items_stay_one_sentence() -> None:
    md = (
        "- IAA is our shorthand for using form 7600A"
        + chr(10)
        + "  and 7600B, along with terms."
        + chr(10)
    )
    assert _text(md) == "IAA is our shorthand for using form 7600A and 7600B, along with terms."
    md = "- **Bold that wraps" + chr(10) + "  over two lines** ends here" + chr(10)
    assert _text(md) == "Bold that wraps over two lines ends here."


def test_angle_brackets_and_placeholders_are_text() -> None:
    assert _text("Purchases < $10,000 and > $2,500 need approval.") == (
        "Purchases < $10,000 and > $2,500 need approval."
    )
    assert (
        _text("Name it <team>-feds, then <b>save</b> it.") == "Name it <team>-feds, then save it."
    )


def test_shortcodes_keep_slack_channels_and_drop_comments() -> None:
    md = (
        'Ask in {% slack_channel "admins-slack" %} for help. '
        "{% comment %}TODO: Link it{% endcomment %}"
    )
    assert _text(md) == "Ask in #admins-slack for help."
    assert _text("- First part {{ site.x }} second part.") == "First part second part."


def test_underscores_and_stars_inside_words_are_kept() -> None:
    assert _text("Use my_var_name and 2*3*4 here.") == "Use my_var_name and 2*3*4 here."
    assert _text("This is _optional_ and **bold**.") == "This is optional and bold."


def test_entities_reference_links_and_footnotes() -> None:
    md = chr(10).join(
        [
            r"Travel &amp; leave[^1] uses [the docs][d] and [\[COPY\] form](https://x.y/(a)).",
            "",
            "[d]: https://example.com/docs",
            "[^1]: A footnote.",
        ]
    )
    assert _text(md) == "Travel & leave uses the docs and [COPY] form."


def test_folded_titles_and_setext_headings() -> None:
    md = chr(10).join(
        ["---", "title: >-", "  Leave <em>before</em>", "  travel", "---", "", "Body text here."]
    )
    assert clean_markdown(md)[0] == "Leave before travel"
    assert clean_markdown("Intro" + chr(10) + "=====" + chr(10) + chr(10) + "Text.")[0] == "Intro"


def test_truncated_aliases_and_partial_numbers_are_rejected() -> None:
    doc = Document(
        "p",
        "P",
        "Contractors' access is set by the Contracting Officer (CO). Limit is $100.",
        "page",
    )
    pair = {
        "question": "Who sets access",
        "answer": "the Contracting Officer (CO)",
        "evidence": "Contractors' access is set by the Contracting Officer (CO).",
        "aliases": ["CO", "Contracting Officer", "the CO"],
    }
    qa, why = validate_pair(pair, doc)
    assert why == "kept" and qa is not None and qa.aliases == ("the CO",)
    assert validate_pair({"question": "Limit", "answer": "10", "evidence": "Limit is $100.",
                          "aliases": []}, doc) == (None, "no_answer")  # fmt: skip
