"""The paper draft stays consistent: citations resolve, figures exist, no placeholders."""

from __future__ import annotations

import importlib.util
import itertools
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"


def _paper() -> str:
    return (PAPER / "paper.md").read_text(encoding="utf-8")


def test_every_citation_is_in_the_bibliography() -> None:
    cited = {
        key.strip().lstrip("@")
        for group in re.findall(r"\[(@[^\]]+)\]", _paper())
        for key in group.split(";")
    }
    bib = set(re.findall(r"@\w+\{([^,\s]+),", (PAPER / "references.bib").read_text("utf-8")))
    assert cited, "the paper cites nothing"
    assert cited <= bib, sorted(cited - bib)


def test_every_figure_exists_and_no_placeholder_is_left() -> None:
    text = _paper()
    figures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert figures
    assert all((PAPER / f).resolve().is_file() for f in figures), figures
    assert "RESULTS-" not in text and "TODO" not in text


def test_no_wrapped_line_turns_into_a_list_item() -> None:
    # A soft-wrapped line that starts with "+ " renders as a bullet in Markdown.
    lines = _paper().split("\n")
    for prev, line in itertools.pairwise(lines):
        if line.startswith("+ "):
            assert not prev.strip() or prev.lstrip().startswith("+ "), line


def _builder() -> ModuleType:
    pytest.importorskip("reportlab")  # the `paper` extra
    pytest.importorskip("markdown_it")
    spec = importlib.util.spec_from_file_location(
        "build_paper", ROOT / "scripts" / "build_paper.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dollar_amounts_are_not_math() -> None:
    bp = _builder()
    assert bp.MATH.sub(r"<i>\1</i>", "cost $0.08, then $30.68 (Sonnet $26.08)") == (
        "cost $0.08, then $30.68 (Sonnet $26.08)"
    )
    assert bp.MATH.sub(r"<i>\1</i>", "fusion ($k = 60$) and top-$k$") == (
        "fusion (<i>k = 60</i>) and top-<i>k</i>"
    )


def test_the_paper_builds(tmp_path: Path) -> None:
    out = _builder().build(tmp_path / "paper.pdf")
    assert out.read_bytes()[:5] == b"%PDF-" and out.stat().st_size > 100_000
