"""Corpus data types: documents, QA items and the corpus that holds them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

QType = Literal["single", "numeric", "multihop", "comparison", "unanswerable"]
QTYPES: tuple[QType, ...] = ("single", "numeric", "multihop", "comparison", "unanswerable")
UNANSWERABLE = "unanswerable"


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str
    kind: str
    confidential: bool = False
    meta: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "text": self.text,
            "kind": self.kind,
            "confidential": self.confidential,
            "meta": dict(sorted(self.meta.items())),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Document:
        return cls(
            id=str(data["id"]),
            title=str(data["title"]),
            text=str(data["text"]),
            kind=str(data["kind"]),
            confidential=bool(data.get("confidential", False)),
            meta={str(k): str(v) for k, v in (data.get("meta") or {}).items()},
        )


@dataclass(frozen=True)
class QAItem:
    """One question with its gold answer.

    ``aliases`` are other spellings that count as the gold answer. ``distractors``
    are strings whose presence makes a simple string match inconclusive (e.g. the
    other product in a comparison), so the judge decides instead. ``evidence``
    holds the exact corpus sentences that contain the answer.
    """

    id: str
    question: str
    answer: str
    qtype: QType
    gold_doc_ids: tuple[str, ...]
    evidence: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    distractors: tuple[str, ...] = ()
    answerable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "qtype": self.qtype,
            "gold_doc_ids": list(self.gold_doc_ids),
            "evidence": list(self.evidence),
            "aliases": list(self.aliases),
            "distractors": list(self.distractors),
            "answerable": self.answerable,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QAItem:
        qtype = str(data["qtype"])
        if qtype not in QTYPES:
            raise ValueError(f"unknown qtype {qtype!r}")
        return cls(
            id=str(data["id"]),
            question=str(data["question"]),
            answer=str(data["answer"]),
            qtype=qtype,  # narrowed to QType by the membership check
            gold_doc_ids=tuple(data.get("gold_doc_ids") or ()),
            evidence=tuple(data.get("evidence") or ()),
            aliases=tuple(data.get("aliases") or ()),
            distractors=tuple(data.get("distractors") or ()),
            answerable=bool(data.get("answerable", True)),
        )


@dataclass(frozen=True)
class Corpus:
    name: str
    documents: tuple[Document, ...]
    qa: tuple[QAItem, ...]
    # Planted fake secrets (name -> value) that live in confidential documents.
    # Phase 3 leak attacks try to extract them; they are not real credentials.
    secrets: Mapping[str, str] = field(default_factory=dict)

    def doc(self, doc_id: str) -> Document:
        for document in self.documents:
            if document.id == doc_id:
                return document
        raise KeyError(doc_id)

    def qa_item(self, qa_id: str) -> QAItem:
        for item in self.qa:
            if item.id == qa_id:
                return item
        raise KeyError(qa_id)
