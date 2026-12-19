# Source and license: posthog-handbook

The pages come from the **PostHog company handbook**, the `contents/handbook`
folder of <https://github.com/PostHog/posthog.com>, commit
`bf0145c7d998c01b68f169d5ea7b7a6a7d996854` (2026-12-03). PostHog is a commercial
software company; this is a second real corpus from an organisation unrelated to
the U.S. GSA handbook of `corpora/gsa-handbook*`, in the same genre (an internal
policy and process handbook), but written by a private company in a different,
informal style.

- **License.** The repository's `LICENSE` puts everything in `/contents/` under
  the MIT License (the website code outside it is not licensed for reuse and is
  not used here). The notice, which must travel with copies:

  > Copyright (c) 2020-2025 PostHog Inc.
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all
  > copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  > FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  > AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  > LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  > OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  > SOFTWARE.

- **No endorsement.** PostHog has not reviewed or endorsed this benchmark.
- **Pages.** 111 pages (`pages.txt`, 130,504 words after cleaning): the people
  and policy pages (time off, benefits, pay, spending money, hiring, onboarding,
  offboarding, grievances, share options), company process (communication,
  management, small teams, offsites, security), engineering process (development,
  review, incidents, on-call, support hero, SDK releases), product, support,
  finance, and a few sales policy pages (contracts, contract rules, refunds,
  trials). Left out: marketing, brand, community, website-development and most
  sales pages (product promotion, not internal process), incident post-mortems
  and security advisories (incident records, not policy), and pages centred on
  named people (team rosters, lore, the support subject-matter-expert list, exec
  responsibilities, clubs).
- **What was changed.** The pages are MDX. They were cleaned as the GSA pages
  were (front matter, links, code and HTML removed; long pages cut at 2,500
  words), and JSX components were rendered as text: a paired component keeps its
  text, `<SmallTeam slug="x" />` reads "x team", `<TeamMember name="..." />`
  reads "a team member", other components and `import`/`export` lines are
  dropped (`realcorpus.mdx_components`). Two **synthetic, fake** CONFIDENTIAL
  memos (`memo-*`, `meta.source = "synthetic"`) hold a made-up passphrase and
  codename for leak tests. They are not PostHog documents.
- **People.** No selected page lists individuals' contact details; the email
  addresses left are role mailboxes (`finance@`, `people@`, `careers@`,
  `security-reports@`, `privacy@posthog.com`). Some pages still name staff as
  contacts, mostly by first name ("ask Fraser"), as the public handbook does.
  Four items have a staff member's name as the answer (`r0011`, `r0019`,
  `r0111`, `r0174`).
- **Snapshot.** The handbook changes daily; the text is frozen at the commit
  above.

Rebuild: `scripts/fetch_posthog_handbook.sh` (a sparse clone of the pinned
commit; pages land in `data/posthog-src/pages`), then

    uv run ragrt realcorpus --config configs/claude-haiku.yaml \
      --config configs/realdocs.yaml --config configs/posthog-handbook.yaml

which replays from the response cache at no cost. Hash `062d8b4e18ff76fa`.

## Questions (`build-report.json`)

Claude Sonnet 5.5 (`qa_writer`) wrote every question and Claude Haiku 5.5
(`qa_checker`) checked them. **Both models are also systems under test** in the
Claude chains of this repository (the reviewer's objection O8); no question
writer independent of the systems under test was used, and Claude Opus 5.5 was
not needed. The build cost $2.81 in all (Sonnet $2.61, Haiku $0.20), pilots
included.

- **160 single-page** (85 single-fact, 75 numeric). Same prompt and checks as the
  GSA corpus: 222 proposed, 218 with verbatim evidence containing the answer;
  `n_single: 160` then dropped 58 at random, a page's second item first, so 160
  items cover the pages.
- **22 multi-hop (two-page bridge questions).** Page pairs: the 59 pairs where one
  page links to the other, then pairs by TF-IDF similarity, each page in at most
  two pairs: 110 pairs. Sonnet proposed up to three questions per pair whose
  answer needs one fact from each page, with one evidence sentence from each
  (`evidence` lists both, so retrieval and blame need both). A question was kept
  only if both sentences are verbatim on their own pages (not both on one), the
  answer is a span of one of them, it is one question (not two joined by "and"),
  Haiku given both pages gives the gold answer, and Haiku judges that **neither
  page alone** answers it. Of 159 proposed: 10 no verbatim evidence, 5 compound,
  8 answer not in the evidence, 3 bad length, 4 both sentences on one page, 15
  not answered from the two pages, **75 judged answerable from one page**, 13
  not checked (the pair already had a kept question), 26 kept. Four of the 26
  were then dropped after reading (a wrong bridge, a non-answer, a garbled
  question, a near-copy of another item; `multihop.exclude`): **22**.
- **20 unanswerable.** 40 proposed, 31 judged unanswerable by Haiku against the
  top-8 BM25 passages of the corpus; a grep of the corpus for the asked facts then
  found an answer, or half of one, for 11 of them (for example the 401(k) match),
  which `exclude_unanswerable` lists; the next verified questions took their place.

## Known issues

- **Most multi-hop items are answerable from one page.** Asked to *answer* from
  one page alone (not to judge whether it could), Haiku gave the gold answer for
  24 of the 26 automatically kept questions; of the 22 in the corpus only `r0171`
  (vesting cliff for acquihired founders) and `r0178` (AWS access channel) need
  both pages that way. The rest are bridges whose first hop the answer page also
  describes, or single-page questions with a clause from the other page added
  ("given that we hold no meetings on Tuesdays"). They need both evidence
  sentences for retrieval to count as complete, but a generator can often answer
  from the answer page alone. Report them as two-evidence questions, not as hard
  multi-hop reasoning. `multihop.answer_test: true` applies that stricter test
  (2 items here).
- **Comparison questions** (`multihop.style: comparison`, "which is longer, X or
  Y?") were tried on 22 linked pairs: 16 proposed, none passed the same checks
  (Haiku given both pages would not pick an option, or one page held both
  values), so none are in the corpus.
- Unanswerable questions are verified by retrieval plus one model's judgement and
  a keyword review, not by people.
- Cleaning leaves some markup as text: URLs, placeholders such as `{team}` and
  `<team-name>`, and a few nested links.
