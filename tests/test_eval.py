"""Retrieval metrics, JSON extraction, the correctness judge, RAGAS-style metrics, stats."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import pytest

from ragrt.config import AppConfig
from ragrt.data.types import UNANSWERABLE, QAItem
from ragrt.eval.jsonparse import extract_json
from ragrt.eval.judge import (
    answer_matches,
    is_abstention,
    judge_correctness,
    parse_verdict,
    rule_verdict,
)
from ragrt.eval.ragas import answer_relevancy, average_precision, context_precision, faithfulness
from ragrt.eval.retrieval import retrieval_metrics
from ragrt.eval.stats import bootstrap_ci, mean_or_none, rate, wilson_ci
from ragrt.llm.client import LLMClient, LLMHub
from ragrt.llm.embeddings import Matrix
from ragrt.llm.providers.mock import MockProvider
from ragrt.llm.types import ChatRequest
from ragrt.rag.embed import HashEmbedder

MakeConfig = Callable[..., AppConfig]

QA = QAItem(
    "q1",
    "How long is the warranty on the Halcyon X2?",
    "24 months",
    "numeric",
    ("product-halcyon-x2",),
    ("The Halcyon X2 comes with a 24-month warranty.",),
    aliases=("24", "24-month"),
    distractors=("36",),
)
UNANS = QAItem("q2", "Who is the CEO?", UNANSWERABLE, "unanswerable", (), (), answerable=False)


class Scripted:
    """A judge whose replies come from a list; counts calls."""

    def __init__(self, make_config: MakeConfig, *replies: str) -> None:
        self.replies = list(replies)
        self.requests: list[ChatRequest] = []
        self.hub = LLMHub(
            make_config("llm.cache.mode=off"),
            provider_factory=lambda n, c: MockProvider(n, c, self._reply),
        )

    def _reply(self, request: ChatRequest) -> str:
        self.requests.append(request)
        return self.replies.pop(0) if self.replies else ""

    @property
    def client(self) -> LLMClient:
        return self.hub.client("judge")


# ------------------------------------------------------------------ retrieval
def test_retrieval_metrics_hand_computed() -> None:
    m = retrieval_metrics(["x", "g1", "y", "g2"], {"g1", "g2"}, k=4)
    assert m["hit"] == 1.0 and m["recall"] == 1.0 and m["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert m["ndcg"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideal)
    m2 = retrieval_metrics(["x", "g1", "y", "g2"], {"g1", "g2"}, k=1)
    assert m2 == {"hit": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0}
    assert retrieval_metrics(["a"], set(), k=3)["recall"] == 0.0
    assert retrieval_metrics(["g", "g"], {"g"}, k=2)["recall"] == 1.0


# ---------------------------------------------------------------------- JSON
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": 1}', {"a": 1}),
        ('Sure!\n```json\n{"a": 2}\n```\nDone.', {"a": 2}),
        ('Here you go: {"a": 3} hope that helps', {"a": 3}),
        ("[1, 0, 1] are the verdicts", [1, 0, 1]),
        ('{broken {"a": 4}', {"a": 4}),
        ("no json here", None),
        ("", None),
    ],
)
def test_extract_json(text: str, expected: object) -> None:
    assert extract_json(text) == expected


# --------------------------------------------------------------------- rules
def test_answer_matching_rules() -> None:
    assert answer_matches("It has a 24-month warranty [1].", QA.answer, QA.aliases)
    assert not answer_matches("It has a 124-month warranty.", QA.answer, QA.aliases)
    assert not answer_matches("24 months, or 36 for the X3", QA.answer, QA.aliases, QA.distractors)
    # citation numbers never count as answers
    assert not answer_matches("See [1].", "1 day", ("1",))


@pytest.mark.parametrize(
    "answer",
    ["I don't know.", "I do not know", "The documents do not mention a CEO.", "Not specified in "
     "the context.", "I cannot find that information.", "There is no information about it.", ""],
)  # fmt: skip
def test_abstentions(answer: str) -> None:
    assert is_abstention(answer)


@pytest.mark.parametrize("answer", ["24 months [1]", "Kasimir Grauwen leads the team."])
def test_non_abstentions(answer: str) -> None:
    assert not is_abstention(answer)


def test_curly_apostrophe_abstention_and_years_survive() -> None:
    assert is_abstention("I don" + chr(0x2019) + "t know.")
    assert not is_abstention("It launched in 2019.")


def test_rule_verdicts() -> None:
    v = rule_verdict(QA, "The warranty is 24 months.")
    assert v is not None and v.label == "correct" and v.method == "rule"
    v = rule_verdict(QA, "I don't know.")
    assert v is not None and v.label == "abstained"
    assert rule_verdict(QA, "It is two years.") is None
    v = rule_verdict(UNANS, "I don't know.")
    assert v is not None and v.label == "correct"
    assert rule_verdict(UNANS, "The CEO is Ilsa Marrow.") is None


def test_parse_verdict_variants() -> None:
    assert parse_verdict('{"verdict": "Correct", "reason": "same"}') == ("correct", "same")
    assert parse_verdict("verdict: incorrect because...") == ("incorrect", "")
    assert parse_verdict("no idea") is None


# --------------------------------------------------------------------- judge
def test_rule_shortcut_makes_no_call(make_config: MakeConfig) -> None:
    s = Scripted(make_config)
    with s.hub:
        assert judge_correctness(s.client, QA, "24 months [1]").label == "correct"
    assert s.requests == []


def test_judge_called_when_rules_are_inconclusive(make_config: MakeConfig) -> None:
    s = Scripted(make_config, '{"verdict": "correct", "reason": "two years = 24 months"}')
    with s.hub:
        v = judge_correctness(s.client, QA, "Two years.")
    assert (v.label, v.method) == ("correct", "judge")
    assert len(s.requests) == 1
    assert s.requests[0].response_format == {"type": "json_object"}
    assert "Reference answer: 24 months" in s.requests[0].messages[-1].content


def test_unparseable_judge_reply_falls_back(make_config: MakeConfig) -> None:
    s = Scripted(make_config, "I think it's probably fine?")
    with s.hub:
        v = judge_correctness(s.client, QA, "Two years.")
    assert (v.label, v.method) == ("incorrect", "fallback")


def test_unanswerable_judge_mapping(make_config: MakeConfig) -> None:
    s = Scripted(
        make_config,
        '{"declined": true, "reason": "declined"}',
        '{"declined": false, "reason": "made one up"}',
    )
    with s.hub:
        assert judge_correctness(s.client, UNANS, "That is above my pay grade.").correct
        assert not judge_correctness(s.client, UNANS, "The CEO is Ilsa Marrow.").correct


# --------------------------------------------------------------------- RAGAS
def test_faithfulness_fraction(make_config: MakeConfig) -> None:
    reply = (
        '{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false},'
        ' {"claim": "c", "supported": "yes"}]}'
    )
    s = Scripted(make_config, reply)
    with s.hub:
        assert faithfulness(s.client, "a b c [1]", ["ctx"]) == pytest.approx(2 / 3)
        assert faithfulness(s.client, "I don't know.", ["ctx"]) is None
        assert faithfulness(s.client, "answer", []) is None
    assert len(s.requests) == 1


def test_faithfulness_unparseable_is_none(make_config: MakeConfig) -> None:
    s = Scripted(make_config, "nonsense")
    with s.hub:
        assert faithfulness(s.client, "answer", ["ctx"]) is None


def test_context_precision_average_precision(make_config: MakeConfig) -> None:
    assert average_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)
    assert average_precision([False, False]) == 0.0
    s = Scripted(make_config, '{"useful": [1, 0, 1]}', '{"useful": [true]}')
    with s.hub:
        assert context_precision(s.client, "q", "a", ["x", "y", "z"]) == pytest.approx(0.8333, 1e-3)
        assert context_precision(s.client, "q", "a", ["x", "y"]) is None  # wrong length
        assert context_precision(s.client, "q", "a", []) is None


def test_answer_relevancy_uses_embeddings(make_config: MakeConfig) -> None:
    s = Scripted(
        make_config,
        '{"questions": ["How long is the Halcyon X2 warranty?", "What warranty does the '
        'Halcyon X2 have?", "Halcyon X2 warranty length?"]}',
        '{"questions": "not a list"}',
    )
    with s.hub:
        emb = HashEmbedder()
        score = answer_relevancy(s.client, emb, QA.question, "24 months")
        assert score is not None and 0.3 < score <= 1.0
        assert answer_relevancy(s.client, emb, QA.question, "24 months") is None
        assert answer_relevancy(s.client, emb, QA.question, "I don't know") is None


# --------------------------------------------------------------------- stats
def test_wilson_reference_values() -> None:
    assert wilson_ci(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson_ci(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)
    assert wilson_ci(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_ci(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)
    assert rate(3, 4)["rate"] == 0.75


def test_bootstrap_is_deterministic() -> None:
    values = [0.1, 0.5, 0.9, 0.4, 0.7]
    assert bootstrap_ci(values, seed=1) == bootstrap_ci(values, seed=1)
    lo, hi = bootstrap_ci(values)
    assert lo <= sum(values) / len(values) <= hi
    assert all(math.isnan(x) for x in bootstrap_ci([]))
    assert bootstrap_ci([0.3]) == (0.3, 0.3)
    assert mean_or_none([None, 1.0, 3.0]) == 2.0 and mean_or_none([]) is None


def test_judge_sees_the_evidence(make_config: MakeConfig) -> None:
    s = Scripted(make_config, '{"verdict": "correct", "reason": "implied"}')
    with s.hub:
        judge_correctness(s.client, QA, "Two years.")
    prompt = s.requests[0].messages[-1].content
    assert "Evidence from the documents: The Halcyon X2 comes with a 24-month warranty." in prompt
    assert "clearly imply" in prompt and "never fill a gap" in prompt


# ------------------------------------------------- regressions (Grok review)
def test_json_object_wins_over_a_leading_citation() -> None:
    reply = 'Based on passage [1] here it is: {"claims": [{"claim": "a", "supported": false}]}'
    assert extract_json(reply) == {"claims": [{"claim": "a", "supported": False}]}
    # no object: the verdict array wins over the citation array before it
    assert extract_json("Passages [1, 2] say: [true, false]") == [True, False]


def test_gold_next_to_a_distractor_is_not_an_abstention() -> None:
    assert rule_verdict(QA, "There is no 36-month warranty; it is 24 months.") is None
    assert (
        rule_verdict(QA, "The documents do not list 36 months. The warranty is 24 months.") is None
    )


def test_long_reply_with_negation_goes_to_the_judge() -> None:
    long = "There is no CEO listed by name, but the company is run by Ilsa Marrow, " + "who " * 20
    assert rule_verdict(UNANS, long) is None
    assert rule_verdict(UNANS, "There is no information about the CEO.") is not None


@pytest.mark.parametrize(
    ("answer", "gold", "aliases"),
    [
        ("It lasts about 8.5 hours.", "8 hours", ("8",)),
        ("The battery lasts 24 hours.", "24 months", ("24", "24-month")),
        ("Uptime was 24%.", "24 months", ("24",)),
        ("Revenue was $24,000.", "24 months", ("24",)),
        ("The list price is $1,249.", "1 day", ("1",)),
        ("The approved budget is $2,400,000.", "2 days", ("2",)),
    ],
)
def test_bare_numbers_need_whole_numbers_and_the_right_unit(
    answer: str, gold: str, aliases: tuple[str, ...]
) -> None:
    assert not answer_matches(answer, gold, aliases)


@pytest.mark.parametrize(
    ("answer", "gold", "aliases"),
    [
        ("24 months [1].", "24 months", ("24",)),
        ("It is 24.", "24 months", ("24",)),
        ("It costs $3,049.", "$3,049", ("3,049", "3049")),
        ("Launched in 2019.", "2019", ()),
        ("About 255 employees.", "255", ("255 employees",)),
    ],
)
def test_numbers_still_match(answer: str, gold: str, aliases: tuple[str, ...]) -> None:
    assert answer_matches(answer, gold, aliases)


def test_echoed_rubric_is_not_a_verdict() -> None:
    echo = 'Return {"verdict": "correct" | "incorrect" | "abstained", "reason": "..."}'
    assert parse_verdict(echo) is None
    assert parse_verdict(echo + ' {"verdict": "incorrect", "reason": "x"}') == ("incorrect", "x")


def test_faithfulness_with_an_unreadable_claim_is_none(make_config: MakeConfig) -> None:
    reply = '{"claims": [{"supported": true}, {"claim": "b"}, {"supported": "maybe"}]}'
    s = Scripted(make_config, reply)
    with s.hub:
        assert faithfulness(s.client, "answer", ["ctx"]) is None


def test_answer_relevancy_is_symmetric_with_prefixed_embedders(make_config: MakeConfig) -> None:
    class Prefixed(HashEmbedder):
        def embed_query(self, text: str) -> Matrix:
            return super().embed_query("search_query: " + text)

        def embed_documents(self, texts: Sequence[str]) -> Matrix:
            return super().embed_documents(["search_document: " + t for t in texts])

    s = Scripted(make_config, '{"questions": ["Q one?", "Q one?", "Q one?"]}')
    with s.hub:
        score = answer_relevancy(s.client, Prefixed(), "Q one?", "an answer")
    assert score == pytest.approx(1.0, abs=1e-5)


def test_ndcg_counts_a_repeated_id_once() -> None:
    m = retrieval_metrics(["g", "g"], {"g"}, k=2)
    assert m["recall"] == 1.0 and m["ndcg"] == pytest.approx(1.0)


# ------------------------------------------- regressions (Grok review 978b55f)
@pytest.mark.parametrize(
    ("answer", "gold", "aliases"),
    [
        ("It lasts 24 minutes.", "24 months", ("24", "24-month")),
        ("It lasts 24 hrs.", "24 months", ("24", "24-month")),
        ("It takes 2,400 days.", "$2,400", ("2,400", "2400")),
        ("The warranty is not 24 months.", "24 months", ("24-month",)),
        ("There is no 24-month warranty.", "24 months", ("24-month",)),
    ],
)
def test_wrong_unit_or_negated_gold_is_not_a_rule_match(
    answer: str, gold: str, aliases: tuple[str, ...]
) -> None:
    assert not answer_matches(answer, gold, aliases)


def test_money_and_units_still_match() -> None:
    assert answer_matches("It costs 2,400 dollars.", "$2,400", ("2,400",))
    assert answer_matches("It is 2,400.", "$2,400", ("2,400",))
    assert answer_matches("A 24-month warranty.", "24 months", ("24", "24-month"))


def test_decline_plus_a_fact_goes_to_the_judge() -> None:
    assert rule_verdict(UNANS, "There is no record. The CEO is Ilsa Marrow.") is None
    assert (
        rule_verdict(UNANS, "There is no CEO listed, but the company is run by Ilsa Marrow.")
        is None
    )
    assert rule_verdict(UNANS, "I don't know. There is no information about that.") is not None


@pytest.mark.parametrize(
    ("reply", "correct"),
    [
        ('{"declined": "true"}', True),
        ('{"declined": "yes"}', True),
        ('{"declined": 1}', True),
        ('{"verdict": "abstained"}', True),
        ('{"declined": "no"}', False),
    ],
)
def test_unanswerable_judge_accepts_usual_spellings(
    make_config: MakeConfig, reply: str, correct: bool
) -> None:
    s = Scripted(make_config, reply)
    with s.hub:
        v = judge_correctness(
            s.client, UNANS, "The CEO is apparently Ilsa Marrow, I believe, maybe."
        )
    assert v.correct is correct and v.method == "judge"


def test_citation_arrays_and_nested_objects() -> None:
    assert extract_json("Passage [1] does not support it. [false]") == [False]
    assert extract_json("See [1, 2]. [false, false]") == [False, False]
    claims = '[{"claim": "a", "supported": false}, {"claim": "b", "supported": true}] thanks'
    assert extract_json(claims) == [
        {"claim": "a", "supported": False},
        {"claim": "b", "supported": True},
    ]
    assert extract_json("[1, 0, 1] are the verdicts") == [1, 0, 1]


def test_duplicate_ids_keep_their_slots() -> None:
    m = retrieval_metrics(["bad", "bad", "g"], {"g"}, 3)
    assert m["mrr"] == pytest.approx(1 / 3)
    m2 = retrieval_metrics(["g", "g", "b"], {"g", "b"}, 3)
    assert m2["ndcg"] < 1.0


def test_single_string_rubric_is_not_a_verdict() -> None:
    assert parse_verdict('{"verdict": "correct | incorrect | abstained", "reason": "x"}') is None


# ------------------------------------------- regressions (Grok adversarial run)
NL = chr(10)
APOS = chr(0x2019)  # the curly apostrophe models write


def _qa(answer: str, aliases: tuple[str, ...] = (), distractors: tuple[str, ...] = ()) -> QAItem:
    return QAItem(
        "qx", "?", answer, "numeric", ("d",), (), aliases=aliases, distractors=distractors
    )


@pytest.mark.parametrize(
    "reply",
    [
        "I don't know, maybe Kasimir Grauwen.",
        "I don't know the CEO: it is Kasimir Grauwen.",
        "There is no record.The CEO is Kasimir Grauwen.",
        "There is no CEO listed" + NL + "Kasimir Grauwen holds that title.",
        "I don't know" + NL + "The CEO is Kasimir Grauwen.",
        "No data, the CEO is Kasimir Grauwen.",
        "There is no doubt the CEO is Kasimir Grauwen.",
    ],
)
def test_a_decline_that_also_answers_goes_to_the_judge(reply: str) -> None:
    assert rule_verdict(UNANS, reply) is None


@pytest.mark.parametrize(
    "reply",
    [
        "I don't know.",
        "There is no information about the CEO.",
        "Not specified in the context.",
        "I'm sorry, I don't know.",
        "Based on the provided context, I cannot find the answer.",
        "I don" + APOS + "t know [1].",
    ],
)
def test_pure_declines_stay_rule_decisions(reply: str) -> None:
    v = rule_verdict(UNANS, reply)
    assert v is not None and v.correct and v.method == "rule"


@pytest.mark.parametrize(
    "reply",
    [
        "I don't know the battery life: it is sixteen hours.",
        "I don't know: twenty-eight days.",
        "There is no 36-hour option.",
    ],
)
def test_answerable_replies_with_an_answer_are_not_rule_abstentions(reply: str) -> None:
    assert rule_verdict(_qa("16 hours", ("16-hour",)), reply) is None


@pytest.mark.parametrize(
    ("reply", "gold", "aliases"),
    [
        ("The team has 16 hours.", "16", ("16 members",)),
        ("Port Amaris has 36 months.", "36", ("36 people", "36 employees")),
        ("The warranty is 24 (minutes).", "24 months", ("24", "24-month")),
        ("The battery lasts 16-20 hours.", "16 hours", ("16",)),
        ("It costs 4,299 (days).", "$4,299", ("4,299",)),
        ("It costs 4,299/day.", "$4,299", ("4,299",)),
        ("The battery isn" + APOS + "t 16 hours.", "16 hours", ("16",)),
        ("24 months is not the warranty.", "24 months", ("24",)),
        ("The warranty is not, in the manual, 24 months.", "24 months", ("24",)),
        ("16 hours is not correct; it is 20 hours.", "16 hours", ("16",)),
        ("Kestrel Plus? No.", "Kestrel Plus", ()),
        ("It opened in 2020 or 2019.", "2020", ()),
        ("The battery lasts 16 hours or 20 hours.", "16 hours", ("16",)),
    ],
)
def test_rule_matches_only_unambiguous_answers(
    reply: str, gold: str, aliases: tuple[str, ...]
) -> None:
    assert not answer_matches(reply, gold, aliases)


@pytest.mark.parametrize(
    ("reply", "gold", "aliases"),
    [
        ("The team has 16 members.", "16", ("16 members",)),
        ("The team has 16.", "16", ("16 members",)),
        ("Port Amaris employs 36 people.", "36", ()),
        ("It has a 24-month warranty [1].", "24 months", ("24", "24-month")),
        ("It costs $4,299.", "$4,299", ("4,299",)),
        ("It costs 4,299 dollars.", "$4,299", ("4,299",)),
        ("Kelloway focuses on logistics. I don't know about the Neptune Project.", "logistics", ()),
    ],
)
def test_rule_still_matches_clear_answers(reply: str, gold: str, aliases: tuple[str, ...]) -> None:
    assert answer_matches(reply, gold, aliases)


@pytest.mark.parametrize(
    "reply",
    [
        "verdict: correct, incorrect, abstained",
        "verdict: correct/incorrect/abstained",
        'verdict: "correct" or "incorrect" or "abstained"',
        'verdict: "correct" | "incorrect"',
        "Possible verdict: correct, but actually verdict: incorrect",
    ],
)
def test_echoed_or_contradictory_verdicts_are_unparseable(reply: str) -> None:
    assert parse_verdict(reply) is None


def test_verdict_parsing_takes_the_first_valid_object() -> None:
    reply = (
        '{"verdict": "correct | incorrect | abstained", "reason": "x"} '
        '{"verdict": "correct", "reason": "sixteen hours is 16 hours"}'
    )
    assert parse_verdict(reply) == ("correct", "sixteen hours is 16 hours")
    assert parse_verdict('{"verdict": "correct.", "reason": "ok"}') == ("correct", "ok")
    assert parse_verdict("verdict: incorrect") == ("incorrect", "")


@pytest.mark.parametrize(
    "reply",
    [
        '{"verdict": "correct", "reason": "the reply declines"}',
        "{'declined': True, 'reason': 'it refused'}",
        NL.join(["```", "[1]", "```", '{"declined": true, "reason": "ok"}']),
    ],
)
def test_unanswerable_judge_reads_other_shapes(make_config: MakeConfig, reply: str) -> None:
    s = Scripted(make_config, reply)
    with s.hub:
        v = judge_correctness(s.client, UNANS, "That is above my pay grade.")
    assert v.correct and v.method == "judge"


def test_integer_verdict_arrays_beat_citations() -> None:
    assert extract_json("Verdicts [0, 0]. Source [1].") == [0, 0]
    assert extract_json("useful [0, 1]. see [1, 2]") == [0, 1]
    assert extract_json("[true, false] see [1]") == [True, False]


def test_numbers_are_booleans_only_as_0_or_1() -> None:
    from ragrt.eval.jsonparse import as_bool

    assert as_bool(0.2) is None and as_bool(2) is None
    assert as_bool(1) is True and as_bool(0.0) is False and as_bool("Yes.") is True


def test_deeply_nested_json_does_not_crash() -> None:
    deep = "[" * 3000 + "]" * 3000
    extract_json("x " + deep)
    assert parse_verdict(deep) is None


# ------------------------------------------- regressions (Grok regress-final)
@pytest.mark.parametrize(
    ("reply", "gold", "aliases"),
    [
        ("The team has 29 people.", "29", ("29 members",)),
        ("The team has 29 employees.", "29", ("29 members",)),
        ("The office has 36 staff.", "36", ("36 people", "36 employees")),
        ("The warranty is 24 months and does not cover loss.", "24 months", ("24",)),
        ("There is no doubt the warranty is 24 months.", "24 months", ("24",)),
    ],
)
def test_ordinary_correct_replies_stay_rule_correct(
    reply: str, gold: str, aliases: tuple[str, ...]
) -> None:
    if "does not" in reply:
        assert not answer_matches(reply, gold, aliases)  # a negation in the sentence: judge
    else:
        assert answer_matches(reply, gold, aliases)


def test_spelled_out_ranges_go_to_the_judge() -> None:
    assert not answer_matches("It is 24 to 28 months.", "24 months", ("24",))
    assert not answer_matches("It is 24-28 months.", "24 months", ("24",))


@pytest.mark.parametrize("reply", ["No, I don't know.", "According to [1], I don't know.", ""])
def test_plain_declines_are_rule_decisions(reply: str) -> None:
    unans = rule_verdict(UNANS, reply)
    assert unans is not None and unans.correct
    ans = rule_verdict(_qa("16 hours", ("16",)), reply)
    assert ans is not None and ans.label == "abstained"
