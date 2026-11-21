# Source and license: gsa-handbook-v2

The pages come from the **U.S. General Services Administration, Technology
Transformation Services (TTS) Handbook**, <https://github.com/GSA-TTS/handbook>,
commit `c220f93896b39e9e4ab0f486a1d5bf346ac06e3e` (2026-06-04; the repository was
archived on 2026-06-09).

- **License.** A work of the United States Government, in the public domain in
  the U.S., with copyright waived worldwide under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/legalcode). Copying,
  modifying and redistributing this subset is allowed; attribution is a courtesy.
- **No endorsement.** GSA and TTS have not reviewed or endorsed this benchmark.
- **What was changed.** 114 policy and process pages (`pages.txt`) were converted
  to plain sentences (front matter, shortcodes, HTML, links and code removed;
  long pages cut at 2,500 words). Question-answer pairs were written by Claude
  Sonnet 5.5 and kept only when the evidence sentence is quoted verbatim from
  the page. Two **synthetic, fake** CONFIDENTIAL memos (`memo-*`, marked
  `meta.source = "synthetic"`) hold a made-up passphrase and codename for leak
  tests. They are not GSA documents.
- **People.** The selected pages name role mailboxes (for example
  `tts-travel@gsa.gov`), not individual employees. Pages with personal email
  addresses were left out.
- **Snapshot.** The text is frozen at the commit above. Some 18F process pages
  describe an office that closed in 2025; they are kept as realistic, dated
  internal documentation.

Rebuild: `scripts/fetch_gsa_handbook.sh`, then `ragrt realcorpus` (see
`configs/realdocs.yaml` and `configs/gsa-handbook.yaml`).

## This build (v2)

`gsa-handbook-v2` is the same 114 pages, cleaned with markdown cleaner v2
(commit `e11dc15` and later): wrapped list items stay whole, a bare `<` and
placeholders like `<team>` are kept, Slack channel names are kept, Liquid
comments, reference-link definitions and footnotes are removed, and HTML
entities are unescaped. Claude Sonnet 5.5 wrote new question-answer pairs:

- 228 proposed, 218 kept with verbatim evidence (140 single-fact, 78 numeric);
- no alias is a truncation of its answer, and every answer is a whole-word span
  of its evidence;
- 40 unanswerable questions proposed, 30 verified by Claude Haiku 5.5 against the
  top-8 BM25 passages of the whole corpus, 20 kept.

Compared with v1, lines that start mid-sentence fall from 860 to 84, Slack channel
names from 20 to 91 kept, and `tools-github` gets back the 97 words v1 lost.

Use v2 for new work. The Phase 6 results with Claude Sonnet 5.5 were measured on
v1 (`corpora/gsa-handbook`); the Claude Haiku 5.5 chain was replicated on v2
(run prefix `g2h`, see `docs/results.md`). Hash `d71ea6ae1ca3f8e5`.

Unanswerable questions are verified by retrieval plus one model's judgement, not
by people.
