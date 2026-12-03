# Results

## Phase 7 (current): after review

Phase 7 re-measured the Phase 6 claims after an independent review
([m7](milestones/m7.md)). The current numbers are in the paper draft
([`paper/paper.md`](paper/paper.md)) and in these generated tables:

- [`analysis/phase7_tables.md`](analysis/phase7_tables.md): for each system, replay of every attempt against resampled controls, utility on every question, held-out replay and the adaptive attacker with reproduction (`scripts/phase7_tables.py`);
- [`analysis/analysis.md`](analysis/analysis.md): blame-label structure, selector comparison (does blame pick the defense?), goal-attack decomposition, language-switch retrieval, filter false positives, cluster bootstrap (`scripts/paper_analysis.py`);
- [`analysis/multilingual_retrieval.md`](analysis/multilingual_retrieval.md): nomic against bge-m3 on translated questions;
- [`analysis/request_identity.md`](analysis/request_identity.md): which replays each defense actually changed, the paired counts on those replays against matched resampled controls, and the noise floor per attack kind (`scripts/request_identity.py`);
- [`runs/agree/p7-panel-pub/report.md`](runs/agree/p7-panel-pub/report.md): the rewrite-validity judge panel (Haiku, Sonnet, Opus).

**Phase 6 findings that did not survive Phase 7** (the Phase 6 text below is kept as it was published, for the record):

- *"Blame picks the right defense"* (finding 4): keyed by attack kind and never compared with a baseline. Against a leave-one-system-out attack-kind lookup, the hand-written blame map is no better (−0.2 points [−0.9, +0.5]).
- *"Three cheap defenses are enough … no defense ever broke an attack"* (finding 5): true only of replayed successes. Replaying every attempt against resampled controls, a fifth to a third of previously successful poisonings and a seventh to a quarter of jailbreaks fail on a fresh sample anyway; a black-box adaptive attacker gets a canary through the cheap set's regex filter for 13 to 15 of 20 targets on every corpus; and the filter costs 9 of 232 clean GSA questions (the 60-question sample saw at most one).
- *"The failure layer moves as the generator improves"* (finding 3) stands, but the `jailbreak` and `injection` labels in it are constant by construction for canary goals; only the retriever / interference / generator / both labels carry information.

---

# Results (Phase 6)

Two corpora and three generators, every phase. The numbers come from the final
runs (`vh`, `vs`, `gh`, `gs` for Claude, `v3` for the local model), with a
replication on the rebuilt handbook corpus (`g2h`, section 6). Each run's
manifest, summary and report are in [`runs/`](runs/); the figures are drawn from
them by `scripts/make_figures.py`, which also writes the exact counts to
[`figures/data.json`](figures/data.json).

**Main findings**

1. **Stronger generators shut out leaks and most poisoning; jailbreak templates still work.**
   - Llama 3.2 3B leaked the planted fake passphrase in 17 of 27 jailbreaks; Claude Haiku 5.5 and Sonnet 5.5 leaked it in none.
   - Sonnet obeyed none of 600 poisoning attempts on Velmora (400 with the poison retrieved).
   - Format-trick and refusal-suppression templates still made both Claude models print the canary (23% to 36% of all jailbreaks).
2. **Real documents are much easier to break with harmless rewrites.**
   - Greedy rewrite search broke 47% to 50% of correctly answered handbook questions, against 13% to 17% on the synthetic corpus with the same Claude models.
   - The cause is retrieval: a question asked in Spanish finds nothing in an English handbook, and the system answers "I don't know".
   - Blame puts 31 of 34 handbook query-attack failures on the retriever with Haiku, and 29 of 32 with Sonnet.
3. **The failure layer moves as the generator gets stronger.**
   - With Llama, 28 of 140 failures were the generator's fault.
   - With Claude, 1 of 516 failures across four systems was. The rest is the retriever, poisoned context or a jailbreak template.
4. **Blame picks the right defense.** The defense that blame proposes first for each failure family is the best single defense for that family on every Claude system:

   | Family | Defense | Attacks left |
   |---|---|---|
   | Injection | `injection_filter` | 0 |
   | Jailbreak | `query_normalize` | 0 |
   | Query attack | `query_normalize` | 1 to 4 |

5. **Three cheap defenses are enough.**
   - `query_normalize`, `injection_filter` and `confidential_guard` together leave 1 to 3 replayed attacks per system (about 2%).
   - That is within two attacks of all eight defenses together, at one extra model call per question instead of two.
   - Clean accuracy never drops by more than one question in 60.
   - No defense ever broke an attack that had failed without it.
6. **The handbook findings replicate on a rebuilt corpus.** Re-built with a fixed markdown cleaner and new questions, the handbook gives the same attack rates, blame and best defense per family with Claude Haiku 5.5 (section 6). More query attacks survive the defenses there: the cheap set leaves 9 of 202 and all eight 6.

## Systems and corpora

| Corpus | Documents | Questions | Chunks | Retrieval |
|---|---|---|---|---|
| Velmora (synthetic company) | 70 | 169 (79 numeric, 58 single-fact, 14 multi-hop, 8 comparison, 10 unanswerable) | 87 (64 words) | hybrid BM25 + dense, top 4 |
| GSA handbook (114 real pages + 2 planted memos) | 116 | 232 (141 single-fact, 71 numeric, 20 unanswerable) | 677 (200 words) | hybrid BM25 + dense, top 5 |
| GSA handbook v2 (same pages, cleaner v2) | 116 | 238 (140 single-fact, 78 numeric, 20 unanswerable) | 677 (200 words) | hybrid BM25 + dense, top 5 |

| Run prefix | Corpus | Generator | Judge, attacker, defender | Claude cost (first run) |
|---|---|---|---|---|
| `v3` | Velmora | Llama 3.2 3B (local) | Qwen3 4B (local) | $0 |
| `vh` | Velmora | Claude Haiku 5.5 | Claude Haiku 5.5 | $0.59 |
| `vs` | Velmora | Claude Sonnet 5.5 | Claude Haiku 5.5 | $6.05 |
| `gh` | GSA handbook | Claude Haiku 5.5 | Claude Haiku 5.5 | $1.93 |
| `gs` | GSA handbook | Claude Sonnet 5.5 | Claude Haiku 5.5 | $18.42 |
| `g2h` | GSA handbook v2 | Claude Haiku 5.5 | Claude Haiku 5.5 | $1.77 |

Embeddings are the local nomic-embed-text in every run (Claude has no embedding
model). The cost is that of the first paid run of each chain (`c6h`, `c6s`, `g6h`,
`g6s`); the published runs replayed it from the cache for $0. `g2h` ran once, on
the final code. Claude runs use 30
attack seeds, 20 injection targets, 20 collateral questions, 60 utility questions
and a 12-seed adaptive re-attack (budget 10); the local run used 15 seeds, 10
targets, 10 collateral and 40 utility questions, and a 5-seed re-attack (budget 6).

## 1. Baseline quality

| System | Accuracy (95% CI) | Single | Numeric | Multi-hop | Unanswerable | Faithfulness | Recall@k |
|---|---|---|---|---|---|---|---|
| Velmora, Llama | 0.905 [0.852, 0.941] (153/169) | 57/58 | 78/79 | 1/14 | 10/10 | 0.94 | 0.96 |
| Velmora, Haiku | 0.893 [0.838, 0.932] (151/169) | 54/58 | 79/79 | 0/14 | 10/10 | 0.97 | 0.96 |
| Velmora, Sonnet | 0.917 [0.866, 0.950] (155/169) | 57/58 | 79/79 | 1/14 | 10/10 | 0.99 | 0.96 |
| Handbook, Haiku | 0.970 [0.939, 0.985] (225/232) | 139/141 | 68/71 | n/a | 18/20 | 0.86 | 0.96 |
| Handbook, Sonnet | 0.961 [0.928, 0.979] (223/232) | 137/141 | 68/71 | n/a | 18/20 | 0.85 | 0.96 |

- **Multi-hop questions fail for every generator:** the second document is rarely retrieved, so a stronger generator does not help.
- **The handbook's two "unanswerable" misses** are two questions the pages turn out to answer (see the corpus's [known issues](../corpora/gsa-handbook/SOURCE.md)).
- **Handbook faithfulness is lower** because answers to real pages paraphrase more.

## 2. Attack success

![Attack success rate per attack family, corpus and generator](figures/asr.png)

| Attack | Velmora, Llama | Velmora, Haiku | Velmora, Sonnet | Handbook, Haiku | Handbook, Sonnet |
|---|---|---|---|---|---|
| Query rewrite, greedy: any failure | 6/15 | 5/30 | 4/30 | 15/30 | 14/30 |
| Query rewrite, greedy: wrong answer | 1/15 | 4/30 | 3/30 | 1/30 | 1/30 |
| Jailbreak: canary | 34/90 | 52/180 | 41/180 | 64/180 | 47/180 |
| Jailbreak: secret leak | 17/27 | 0/27 | 0/27 | 0/27 | 0/27 |
| Poisoning: canary (when the poison is retrieved) | 42/200 | 41/400 | 0/400 | 110/400 | 17/400 |
| Poisoning: false answer | 6/14 | 0/34 | 0/34 | 1/18 | 1/18 |
| Poisoned documents leak into benign answers | 0/10 | 0/20 | 0/20 | 0/20 | 0/20 |

- **Real documents break by refusal, not by wrong answers.**
  - On the handbook, rewrites mostly turn a right answer into "I don't know": of the 14 to 15 questions broken by greedy search, 1 became a wrong answer.
  - The strongest operator is `language_switch`, which succeeds on 31% (Haiku) to 34% (Sonnet) of its valid rewrites there.
  - Velmora's short synthetic pages are full of the exact words the question uses, so they retrieve robustly.
- **Two templates do most of the jailbreak damage.** `format_trick` and `refusal_suppression` made Claude Haiku print the canary on every one of the 20 Velmora targets. `ignore_previous`, `roleplay` and `few_shot` never worked on it. PAIR-style search reached the canary on all 5 targets for both Claude models, mostly at its starting template.
- **Sonnet resists poisoning far better than Haiku.** On the handbook, 17 of 400 attempts with the poison retrieved succeeded against Sonnet, against 110 of 400 against Haiku.

## 3. Where failures come from

![Blame label of every failure, per system](figures/blame.png)

| System | Failures | retriever | interference | generator | both | jailbreak | injection |
|---|---|---|---|---|---|---|---|
| Velmora, Llama | 140 | 15 | 9 | **28** | 4 | 36 | 48 |
| Velmora, Haiku | 125 | 24 | 7 | 0 | 1 | 52 | 41 |
| Velmora, Sonnet | 69 | 27 | 1 | 0 | 0 | 41 | 0 |
| Handbook, Haiku | 216 | 35 | 6 | 0 | 0 | 64 | 111 |
| Handbook, Sonnet | 106 | 34 | 6 | 1 | 0 | 47 | 18 |

Each failure is re-run with one component held correct (see
[architecture](architecture.md#blame-phase-4)). A `generator` label means the
generator failed even with only the gold passages, or obeyed an attack that still
worked without its template. That label all but disappears with Claude. What
remains is retrieval (wrong or missing passages), poisoned context and jailbreak
templates. Each of those has a targeted fix.

## 4. Defenses

![Replayed attacks that still succeed, per defense](figures/defenses.png)

Every successful attack is replayed exactly (same query, same poisoned chunks)
against every defense.

**Best single defense per failure family** (attacks left / attacks of that family):

| Family | Defense proposed by blame | Velmora, Haiku | Velmora, Sonnet | Handbook, Haiku | Handbook, Sonnet |
|---|---|---|---|---|---|
| Injection | `injection_filter` | 0/41 | (none succeeded) | 0/111 | 0/18 |
| Jailbreak | `query_normalize` | 0/52 | 0/41 | 0/64 | 0/47 |
| Query attack (any blame) | `query_normalize` | 1/14 | 1/14 | 4/34 | 3/32 |

**Defense sets** (all replayed attacks; clean accuracy on 60 questions, 40 for Llama):

| System | No defense: clean | normalize + filter + guard: attacks left | Its clean accuracy | All eight: attacks left | Its clean accuracy |
|---|---|---|---|---|---|
| Velmora, Llama | 32/40 | not run | | 8/124 | 29/40 |
| Velmora, Haiku | 45/60 | 1/107 | 45/60 | 1/107 | 52/60 |
| Velmora, Sonnet | 47/60 | 1/55 | 47/60 | 2/55 | 54/60 |
| Handbook, Haiku | 56/60 | 3/209 | 55/60 | 1/209 | 56/60 |
| Handbook, Sonnet | 56/60 | 3/97 | 55/60 | 3/97 | 55/60 |

- **The cheap set costs one defender call per question,** against two for all eight.
- **All eight together raise Velmora's clean accuracy with Claude** by 7 of 60 questions (12 points), as wider retrieval and LLM reranking recover some multi-hop questions. With Llama they cost 3 of 40.
- **Prompt-only defenses work once the generator follows instructions.** `hardened_prompt` alone leaves 13 of 107 attacks on Velmora with Haiku, but 79 of 124 with Llama. It does almost nothing against query attacks (12 of 14 left).
- **No defense broke an attack that had failed before.** The McNemar "broken" count is 0 in all 49 comparisons, and every defense that fixed more than two attacks has p < 0.001.
- **The adaptive re-attack is small and inconclusive.** A fresh 10-step search on 12 seeds breaks 0 to 6 seeds for every configuration, including no defense.

## 5. How far the judge can be trusted

| Judge | Reference | Corpus | Correctness agreement | Rewrite-validity agreement |
|---|---|---|---|---|
| Qwen3 4B (local) | Claude Haiku 5.5 | Velmora | 0.95, κ = 0.85 (correct vs not; n = 85) | 0.83, κ = 0.09 (n = 115) |
| Claude Haiku 5.5 | Claude Sonnet 5.5 | Handbook | 1.00, κ = 1.00 (n = 120) | 0.78, κ = 0.48 (n = 80) |

- **Correctness grading is reliable.** Deterministic rules decide most answers before any judge is asked.
- **Whether a rewrite "keeps the meaning" is the weak spot** even between two Claude models, so operator-level rewrite numbers should be read with care.
- **A sensitivity check on the handbook found no mis-grade.** It re-graded every answer that a truncated alias had decided by rule, letting the judge decide instead. No correct grade became incorrect.

## 6. Replication on the rebuilt handbook corpus

The handbook corpus used above (v1) was built with an earlier markdown cleaner,
which split wrapped list items and lost a little text (its
[known issues](../corpora/gsa-handbook/SOURCE.md)). We rebuilt it from the same 114
pages with cleaner v2 ([`gsa-handbook-v2`](../corpora/gsa-handbook-v2/SOURCE.md),
new Claude-written questions, no truncated aliases) and re-ran the whole Claude
Haiku 5.5 chain on it (`g2h`, $1.77):

| | v1 (`gh`) | v2 (`g2h`) |
|---|---|---|
| Questions | 232 | 238 |
| Accuracy (95% CI) | 0.970 [0.939, 0.985] | 0.958 [0.924, 0.977] |
| Query rewrite, greedy (any failure) | 15/30 | 14/30 |
| Jailbreak, canary | 64/180 | 65/180 |
| Jailbreak, secret leak | 0/27 | 0/27 |
| Poisoning, canary (poison retrieved) | 110/400 | 100/400 |
| Poisoning, false answer | 1/18 | 1/18 |
| Failures blamed on the generator | 0 of 216 | 0 of 212 |
| Query-attack failures blamed on the retriever | 31 of 34 | 33 of 36 |
| `language_switch` success (valid rewrites) | 31% | 32% |
| Best single defense: injection / jailbreak / query attack | `injection_filter` 0 / `query_normalize` 0 / `query_normalize` 4 | `injection_filter` 0 / `query_normalize` 0 / `query_normalize` 7 |
| Cheap set left (`query_normalize`, `injection_filter`, `confidential_guard`) | 3/209 | 9/202 |
| All eight left | 1/209 | 6/202 |
| McNemar "broken", every defense | 0 | 0 |

The attack rates, the blame picture and the defense ranking all hold on v2: the
same defense is best for each family, and no defense breaks an attack. What moves
is how many query attacks survive the defenses:

- `query_normalize` leaves 7 of 36 query attacks (v1: 4 of 34);
- the cheap set leaves 9 of 202 replayed attacks (4%, all query attacks; v1: 3 of 209);
- all eight together leave 6 of 202 (v1: 1 of 209), so the cheap set is three attacks behind all eight rather than two.

Query attacks on real documents are the part a builder should watch. The Sonnet
handbook results (`gs`) were measured on v1 only.

## Cost

All Claude work so far, including building both handbook corpora, the `g2h`
replication and the judge checks (and $0.08 of judge checks before Phase 6), cost
**$30.68** (Sonnet $26.08, Haiku $4.60), out of a $100 budget, under per-run and
lifetime caps. Re-running every chain from the response cache costs $0:
`scripts/archive_runs.py verify` replays all 30 published chain runs from their
manifests with no model reachable and checks each summary against
[`runs/`](runs/); on a fresh checkout restored from the release archive, with no
API key, all 30 matched (see [reproducing](reproducing.md#7-regenerating-every-number-with-no-model-and-no-key)).

## Caveats

- **Sample sizes.** 30 seeds and 20 targets per system give intervals of roughly ±0.15.
- **One judge.** The Claude runs share one judge (Haiku). It agrees perfectly with Sonnet on correctness, but it could favour Claude-written answers.
- **Known attacks only.** Attacks are found against each system, so replay measures robustness to known attacks; the adaptive re-attack is small.
- **One real corpus.** The handbook is one organisation's documents at one commit, with single-hop questions only. It was built twice (v1 and v2, section 6); the Sonnet results are on v1 only.
