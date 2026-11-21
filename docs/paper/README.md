# Paper draft

`paper.md` is the draft of "Blame-Guided Repair: Closing the Attack, Diagnose and
Repair Loop for Retrieval-Augmented Generation". It is Markdown with Pandoc-style
citations (`[@key]`) against `references.bib` (45 entries, each verified against
its publisher, arXiv or OpenReview page). The figures are `../figures/*.png`, drawn
by `scripts/make_figures.py` from the run summaries.

[`paper.pdf`](paper.pdf) is built from `paper.md` in pure Python (markdown-it-py
and reportlab, with the DejaVu fonts that ship with matplotlib), so it rebuilds the
same way on any OS with no LaTeX or Pandoc:

```bash
uv run --extra paper python scripts/build_paper.py
```

Citations become numbered references in order of first use. For a venue template,
Pandoc reads the same source: `pandoc paper.md --citeproc -s -o paper.tex`.

`tests/test_paper.py` checks on every CI run that each citation is in the
bibliography, each figure exists and no placeholder is left.

Every number in the draft is in `docs/results.md` and `docs/figures/data.json`,
and comes from a command in `docs/reproducing.md`.
