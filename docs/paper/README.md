# Paper draft

`paper.md` is the draft of "Blame-Guided Repair: Closing the Attack, Diagnose and
Repair Loop for Retrieval-Augmented Generation". It is Markdown with Pandoc
citations against `references.bib` (45 entries, each verified against its
publisher, arXiv or OpenReview page). The figures are `../figures/*.png`, drawn by
`scripts/make_figures.py` from the run summaries.

Build a PDF or LaTeX source with [Pandoc](https://pandoc.org):

```bash
cd docs/paper
pandoc paper.md --citeproc -o paper.pdf
pandoc paper.md --citeproc -s -o paper.tex
```

Every number in the draft is in `docs/results.md` and `docs/figures/data.json`,
and comes from a command in `docs/reproducing.md`.
