# Source and license: gsa-handbook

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

A corrected rebuild of the same pages is in [`../gsa-handbook-v2`](../gsa-handbook-v2/SOURCE.md).

## Known issues of this build (v1)

The corpus was built with the markdown cleaner at commit `dc439eb`. A later
review found the defects below. They are fixed for new builds (cleaner v2,
`ragrt realcorpus` at any later commit), but this corpus is kept as built,
because every Phase 6 handbook run is tied to its hash (`f38c3584dd8dfa2a`).
Checking out `dc439eb` rebuilds it byte for byte.

- **Hard-wrapped list items are split.** A list item that wraps onto a second
  line became two sentences, with a full stop inserted at the wrap. Nine
  evidence sentences end at such a break; the text the RAG system sees and the
  evidence agree, so grading is unaffected, but the prose is less natural.
- **Text between a bare `<` and the next `>` was dropped.** In `tools-github`
  about 107 words are missing.
- **Slack channel shortcodes were dropped,** so a few sentences read "ask in"
  without the channel name.
- **Two "unanswerable" questions are answered by the pages:** `r0223` (signing up
  for the EAP) and `r0232` (paid parental leave for adoption).
- **91 items have an alias that is a truncation of the answer** (for example `CO`
  for "the Contracting Officer (CO)"). A sensitivity re-grade with those aliases
  removed, letting the judge decide, changed no correct grade to incorrect in the
  handbook runs (baseline and every attack evaluation, both generators). New
  builds drop such aliases.
