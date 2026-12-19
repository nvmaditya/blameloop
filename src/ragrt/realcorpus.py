"""``ragrt realcorpus``: build a corpus from real pages and save it (Phase 6)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ragrt.config import AppConfig
from ragrt.data import corpus_hash, save_corpus
from ragrt.data.realdocs import (
    MultihopPlan,
    build_real_corpus,
    load_pages,
    page_links,
    write_report,
)
from ragrt.data.types import Document
from ragrt.errors import ConfigError
from ragrt.llm.client import LLMHub
from ragrt.results import RunDir

logger = logging.getLogger(__name__)


def _plan(cfg: AppConfig, folder: Path, pages: list[Document]) -> MultihopPlan:
    mh = cfg.realcorpus.multihop
    return MultihopPlan(
        n=mh.n,
        pairs=mh.pairs,
        per_pair=mh.per_pair,
        max_per_page=mh.max_per_page,
        max_similarity=mh.max_similarity,
        page_words=mh.page_words,
        style=mh.style,
        answer_test=mh.answer_test,
        exclude=frozenset(mh.exclude),
        links=page_links(folder, pages),
    )


def run_realcorpus(cfg: AppConfig, hub: LLMHub, run: RunDir) -> dict[str, Any]:
    rc = cfg.realcorpus
    if rc.pages_dir is None:
        raise ConfigError("set realcorpus.pages_dir to a folder of markdown pages")
    folder = cfg.resolve_path(rc.pages_dir)
    if not folder.is_dir():
        raise ConfigError(f"realcorpus.pages_dir {folder} is not a folder")
    for role in (rc.writer_role, rc.checker_role):
        if role not in cfg.llm.roles:
            raise ConfigError(f"no LLM role {role!r}: add configs/realdocs.yaml")
    pages = load_pages(
        folder, source=rc.source, min_words=rc.min_words, components=rc.mdx_components
    )
    if not pages:
        raise ConfigError(f"no page in {folder} has {rc.min_words}+ words after cleaning")
    logger.info(
        "realcorpus: %d pages, %d words", len(pages), sum(len(p.text.split()) for p in pages)
    )
    corpus, report = build_real_corpus(
        rc.name,
        pages,
        hub.client(rc.writer_role),
        hub.client(rc.checker_role),
        seed=cfg.project.seed,
        per_doc=rc.per_doc,
        n_unanswerable=rc.n_unanswerable,
        workers=cfg.llm.workers,
        n_single=rc.n_single,
        exclude_unanswerable=rc.exclude_unanswerable,
        multihop=_plan(cfg, folder, pages) if rc.multihop.enabled else None,
    )
    out = cfg.resolve_path(rc.out) if rc.out else cfg.resolve_path(Path("corpora") / rc.name)
    save_corpus(corpus, out)
    digest = corpus_hash(corpus)
    report.update({"name": rc.name, "hash": digest, "source": rc.source, "out": out.as_posix()})
    write_report(report, out / "build-report.json")
    summary: dict[str, Any] = {"report": report, "llm": hub.summary()}
    run.write_json("summary.json", summary)
    run.write_manifest(cfg, {"command": "realcorpus", "corpus_hash": digest, "llm": hub.summary()})
    summary["headline"] = {
        "pages": report["pages"],
        "qa": len(corpus.qa),
        "qtypes": report["qtypes"],
        "hash": digest,
        "out": out.as_posix(),
        "spent_usd": hub.summary()["spent_usd"],
    }
    return summary
