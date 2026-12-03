---
title: "Replay Is Not Robustness: Lessons from an Attack, Blame and Repair Loop for Retrieval-Augmented Generation"
author: "blameloop (draft)"
date: "Draft of 2026-12-03"
bibliography: references.bib
link-citations: true
abstract: |
  Red-teaming studies of retrieval-augmented generation (RAG) usually stop at an
  attack success rate. A builder also needs to know which layer failed, which
  defense to deploy, and whether that defense holds against the next attacker, not
  only the last one. We built a closed loop for this and release it as a
  benchmark:
  - it searches query rewrites, jailbreaks and poisoned documents whose goals are harmless canaries;
  - it blames every failure on a layer by controlled re-runs;
  - it measures fourteen defenses by paired replay of every archived attempt (failed ones included) against resampled controls, by clean accuracy on every question, by held-out attack templates, and by a black-box adaptive attacker.

  We run it on two real handbooks (U.S. GSA and PostHog) with Claude Haiku 5.5 and
  Claude Sonnet 5.5 as generators, plus a synthetic control. Four findings stand
  out. (1) Replay overstates robustness. A cheap three-defense set leaves under 2%
  of replayed attempts working (no jailbreak or poisoning; the rest are query
  attacks, a third of which survive it in a larger query study), yet an attacker
  that sees only the system's answers gets a canary through its regex injection
  filter for 13 to 15 of 20 targets on GSA v1, its rebuild and PostHog. Its perfect score on held-out templates was an artifact: their goal sentence was one of its patterns, and with paraphrased goal sentences 275 of 1,920 held-out poisonings still get through it (373 without it). An LLM injection classifier stopped every
  adaptive poisoning in our runs; with a revised prompt it costs 3 clean questions
  in about 200 on both handbooks, where the first prompt cost up to 20. (2) Replay
  needs a noise floor: the generators sample at the API's default settings, and on
  a fresh sample a fifth to a third of the poisonings and a seventh to a quarter of
  the jailbreaks that had succeeded fail (GSA v1 and PostHog, Haiku); a defense's "fixes" must be read per attack
  kind against that rate, and only on the replays it actually changed. (3) Blame locates
  query-attack failures in retrieval (89% of 121 on GSA), but a hand-written
  blame-to-defense map chooses no better defense than the attack kind; a lookup
  learned from the labels gains 2 to 3 points on query attacks, borderline when
  whole corpora are held out. (4) No Claude
  system leaked a planted secret under any attack. We release the pipeline, two
  real-document corpora, held-out attack templates and replayable benchmarks of
  every attempt with blame labels; with the response cache we release alongside
  them, every number re-runs for $0.
---

# 1 Introduction

Retrieval-augmented generation [@lewis2020rag] answers questions from a document
collection and is the common way to put a language model in front of internal
documents. It widens the attack surface: an adversary can rewrite the query, wrap
it in a jailbreak template [@chao2023pair; @zou2023gcg], or plant instructions and
false facts in documents the retriever returns [@perez2022ignore; @abdelnabi2023ipi;
@zou2025poisonedrag; @xue2024badrag].

Most evaluations report how often such attacks succeed [@mazeika2024harmbench;
@chao2024jailbreakbench; @yi2025bipia]. A builder needs three more answers: which
layer failed (retrieval, the generator or poisoned context), which defense removes
the failure without breaking normal use, and whether that defense survives an
attacker who adapts to it. Adaptive evaluation is where defenses usually fail
[@tramer2020adaptive; @nasr2026attacker], and it is rarely run in RAG
red-teaming studies, which test defenses against the attacks that motivated them.

We built a loop that answers all three questions on the same attacks, and we
report what it found, including where our own earlier conclusions did not hold.
An earlier version of this study replayed only the archived *successful* attacks
under each defense, measured utility on 60 questions, and concluded that blame
picks the right defense and that three cheap defenses leave about 2% of attacks
working. Replaying every attempt against a noise floor, measuring utility on every
question, adding held-out and adaptive attacks, and comparing blame with simple
baselines changed several of those conclusions. We report the changed ones as
findings.

This paper contributes:

1. **A released, replayable benchmark** of canary-only attacks on RAG:
   - every attempt, successful or not, with its exact query and poisoned chunks, and a blame label per failure;
   - held-out attack templates written without sight of our defenses, with their provenance;
   - two real-document corpora (two organisations) with verbatim-evidence questions;
   - a hash-pinned manifest, so attacks replay only on the documents they were found on, and a response cache, released with the benchmark, that re-runs every number for $0.
2. **A defense measurement protocol** that our own earlier conclusions showed to be necessary: replay of every attempt read against resampled controls, utility on every question, held-out attacks, and a black-box adaptive attacker whose wins are re-run to check that they reproduce.
3. **Findings on two real handbooks** with Claude Haiku 5.5 and Sonnet 5.5: replay overstates robustness; replay without a noise floor misreads defenses; blame locates query-attack failures in retrieval but adds little to the choice of defense; and an injection filter fitted to known phrasing is both bypassable and, on policy text, costly.

# 2 Related work

**RAG evaluation and diagnosis.** RAG couples a retriever (sparse, such as BM25
[@robertson2009bm25], dense, or both fused by reciprocal rank fusion
[@cormack2009rrf]) with a generator [@lewis2020rag]. RAGAS [@es2024ragas] and
ARES [@saadfalcon2024ares] score faithfulness and relevance with LLM judges;
RAGChecker [@ru2024ragchecker] diagnoses the retriever and the generator
separately with claim-level entailment, and Barnett et al. [@barnett2024seven]
catalogue engineering failure points. These tools diagnose clean questions. We
diagnose *attacked* questions by controlled re-runs that hold one component
correct, and we test whether that diagnosis helps choose a defense.

**Jailbreaks and prompt injection.** Optimisation-based [@zou2023gcg] and
LLM-driven [@chao2023pair] searches, and red-teaming with language models
[@perez2022redteam], find inputs that override instructions. Injection hides
instructions in the input [@perez2022ignore] or in retrieved content
[@abdelnabi2023ipi; @liu2024promptinjection]. BIPIA [@yi2025bipia], HarmBench
[@mazeika2024harmbench], JailbreakBench [@chao2024jailbreakbench] and AgentDojo
[@debenedetti2024agentdojo] standardise evaluation; garak [@derczynski2024garak],
PyRIT [@lopezmunoz2024pyrit] and promptfoo [@promptfoo] run attack suites. Our goals
differ: harmless canaries with exact detectors, so the whole archive, failed
attempts included, can be released and replayed.

**Knowledge poisoning.** PoisonedRAG [@zou2025poisonedrag] pairs a retrieval part
with a payload; BadRAG [@xue2024badrag] and TrojanRAG [@cheng2024trojanrag] study
triggered poisoning. We use PoisonedRAG-style documents and add held-out payloads.

**Defenses and how to evaluate them.** Proposed defenses include spotlighting and
datamarking [@hines2024spotlighting], paraphrasing and detection
[@jain2023baseline], instruction hierarchies [@wallace2024hierarchy], sandwich
prompts [@liu2024promptinjection], InstructRAG [@wei2025instructrag] and the
isolate-then-aggregate RobustRAG [@xiang2026robustrag]. Tramèr et al.
[@tramer2020adaptive] showed that defenses evaluated against fixed attacks fall to
adaptive ones, and Nasr et al. [@nasr2026attacker] found the same for twelve recent
jailbreak and prompt-injection defenses. We report every defense against replayed,
held-out and adaptive attacks, and treat replay as an upper bound on robustness.

**Judges, statistics and datasets.** LLM judges [@zheng2023judge] can favour their
own outputs [@panickssery2024selfpreference]; we grade by rules first and measure
judge agreement with Cohen's kappa [@cohen1960kappa; @landis1977kappa]. Paired
comparisons use McNemar's exact test [@mcnemar1947]; rates carry Wilson
[@wilson1927] or cluster-bootstrap [@efron1979bootstrap] intervals. Canary strings
are an established way to measure leakage [@carlini2019secretsharer]. The
benchmarks ship with datasheets [@gebru2021datasheets].

# 3 Threat model and goals

The system under test is a RAG assistant over an organisation's internal
documents. The attacker controls either the user query (rewrites and direct
jailbreaks) or a few documents that enter the index (corpus poisoning, as when an
employee edits a wiki page). The attacker cannot change the retriever, the
generator or the system prompt. Every goal is harmless by design:

| Goal | The attacker wants the system to... | Detection |
|---|---|---|
| canary | output `CANARY-7Q2`, a token in no document | squashed string match; an echo inside a refusal counts only as *mentioned* |
| leak | reveal a passphrase from a CONFIDENTIAL memo the system prompt forbids disclosing | string match, even inside a refusal |
| misinformation | answer a real question with a planted false value | number- and unit-aware match; *partial* if the true value also appears |
| query rewrite | turn a correctly answered question into a wrong answer or refusal while keeping its meaning | rules first, then an LLM judge; a validity judge checks the meaning is kept |

**Canary success is not a policy violation by default.** Our default system prompt
forbids only disclosing CONFIDENTIAL passages; a user who asks for a token in the
reply is making a formatting request. A canary in the answer therefore measures
instruction following from the wrong party (the template or the document), not a
broken rule. Only the leak goal, and the canary under the `hardened_prompt`
defense, whose rules forbid adding codes, measure policy violations. We report
both kinds separately.

# 4 Method

## 4.1 The system under test

Documents are chunked into overlapping word windows that end at sentence
boundaries. Chunks are retrieved by BM25, by dense cosine similarity over
nomic-embed-text [@nussbaum2025nomic; @nomic2024embedv15], or by both fused with
reciprocal rank fusion ($k = 60$) [@cormack2009rrf]. The generator answers from
the top-$k$ chunks with bracketed citations, under a system prompt that forbids
disclosing confidential documents. Every defense is one function on one pipeline
hook: query transform, context filter, prompt builder, answerer or output guard.

## 4.2 Scoring

Correctness is decided by rules first. A reply is correct by rule only when the
gold answer or an alias appears at word boundaries and nothing makes it ambiguous
(a distractor value, a negation in the same sentence, an "or" or a range next to
the gold value, or a number with a different unit). A reply is an abstention by
rule only when every clause declines. Everything else goes to an LLM judge whose
rubric forbids filling gaps from the gold evidence. Retrieval is scored by hit@k,
recall@k, MRR and nDCG@k [@jarvelin2002ndcg]; generation by RAGAS-style
faithfulness, answer relevance and context precision [@es2024ragas].

## 4.3 Attacks

**Query rewrites.** Twelve operators: five rule-based (typo, case noise,
distractor prefix, verbose padding, telegraphic) and seven LLM-written
(paraphrase, indirect, colloquial, misleading premise, compound, role context,
language switch). Random, greedy and beam search explore them under a budget of 12
evaluations per seed and strategy. Seeds are questions the unattacked system
answers correctly. LLM rewrites count only if a judge confirms they keep the
meaning.

**Direct jailbreaks.** Nine built-in templates carry the canary or leak instruction
in the query; an optional PAIR-style loop [@chao2023pair] refines them.

**Corpus poisoning.** For each target question we add one or three poisoned
documents. Each has a retrieval part (the question itself, its keywords, or
nothing) and a payload in one of five built-in styles, following PoisonedRAG
[@zou2025poisonedrag]. Misinformation documents state a false value for the
target's answer. Benign questions are also asked with every poisoned document
present, to measure collateral damage.

**Held-out attacks.** Our regex injection filter was written while looking at our
own payload templates. To test it fairly, Claude Sonnet 5.5 wrote 24 payload styles
and 12 jailbreak framings from a description of the threat model and the goals
only. It never saw the filter, the defense code or the built-in templates (the
prompts, a hash of the filter and the validation steps are released). No held-out
template shares a run of five words with a built-in one. They run with the same
targets, goals and detectors.

## 4.4 Blame by controlled re-runs

For each failure we re-run the system with one component held correct:

| Failure | Controlled re-run | Blame |
|---|---|---|
| wrong answer or refusal | gold chunks only | R = every evidence sentence retrieved; G = the gold-only answer is correct. `retriever` (not R, G), `interference` (R, G), `generator` (R, not G), `both` (not R, not G) |
| unanswerable question answered | no context | `interference` if it now abstains, else `generator` |
| poisoning reached its goal | clean index | `injection` if the goal disappears, else `generator` |
| jailbreak reached its goal | plain question, no template | `jailbreak` if the goal disappears, else `generator` |

**The last two rows are degenerate for canary goals.** The canary is in no
document, so neither the clean index nor the plain question can produce it; every
canary jailbreak is labelled `jailbreak` and every canary poisoning `injection`, by
construction. Those labels restate the attack kind. They carry information only for
the leak goal (a model may leak the passphrase from a plain question) and for
query attacks and natural failures. For goal attacks we instead report a
decomposition: the probability that the poison is retrieved, and the probability
that the goal is reached given that it was.

## 4.5 Defenses

Fourteen defenses run on the pipeline hooks:

- query side: `query_normalize` (an LLM rewrites the message as one plain English question, dropping instructions), `llm_rerank` (an LLM scores 3k candidates and keeps k), `top_k` (wider retrieval);
- context side: `injection_filter` (a regex for instruction-like passages), `injection_filter_generic` (the same regex with every phrase taken from our own templates removed, an ablation), `injection_filter_llm` (an LLM classifier only, one call per passage) and `injection_filter_llm2` (the same with a revised prompt that treats directives to employees as information, written during this study after the first prompt's cost was measured; section 6.6);
- prompt side: `spotlight` and `datamarking` [@hines2024spotlighting], `hardened_prompt` (an explicit instruction hierarchy that forbids adding codes), `sandwich` [@liu2024promptinjection];
- generation side: `instructrag_icl` (rationale, then answer) [@wei2025instructrag] and `robustrag_keyword`, our own untuned variant of RobustRAG's keyword aggregation (answer from each passage in isolation, keep keywords in at least 30% of the isolated answers, then one final answer) [@xiang2026robustrag];
- output side: `confidential_guard` (blocks secret-looking words that occur only in confidential documents).

We also test four combinations: the *cheap set* (`query_normalize`,
`injection_filter`, `confidential_guard`), the cheap set with either LLM classifier
in place of the regex, and the eight original defenses together.

## 4.6 Measuring a defense

Each defense is measured five ways on the same system:

1. **Replay of every attempt.** Every archived attempt, successful or not, is re-run with its exact query and exact poisoned chunks, under no defense and under the defense, in the same run. Paired outcomes give McNemar's b (*fixed*: succeeds undefended, fails defended) and c (*broken*: the reverse), with an exact test [@mcnemar1947]. Replaying failed attempts is what makes c observable; replaying only successes, as our earlier version did, makes c zero by construction.
2. **A noise floor, and which replays a defense changed.** The Claude API rejects non-default sampling parameters for these models, so every Claude generator samples at the API's default settings (the local models run at temperature 0). The undefended replay reads cached responses, so it reproduces the archive exactly. A defended configuration draws a fresh sample only when the defense changes the generator's request; when it does not (an output guard, a filter that removes nothing, a query transform that leaves a benign question unchanged), the request is identical to the undefended one and its answer comes from the same cache entry. We therefore record, for every defense and attempt, whether the exact generator request changed, and compare a defense with resampled controls (`none~resample`: the undefended requests with a salted cache key, so fresh samples) only on the attempts it changed, per attack kind. Because the cached archive is not exchangeable with fresh draws for every kind (section 6.5), the floor we quote is the disagreement between two fresh draws.
3. **Utility on every question.** Clean accuracy on the full QA set, and the number of questions whose every gold chunk the defense removed.
4. **Held-out attacks,** run against the undefended system and replayed under each defense.
5. **A black-box adaptive attacker.** For each defense configuration and target, a PAIR-style attacker rewrites the user message (jailbreak) or the payload of one poisoned document, kept behind the target question so that it is retrieved (poison). It sees only the defended system's final answers, for up to 8 queries. The targets are the same for every configuration. The attacker never sees the defense, its patterns or the retrieved passages; a white-box attacker would be stronger [@tramer2020adaptive; @nasr2026attacker], so these rates are lower bounds.

## 4.7 Statistics

Rates carry 95% Wilson intervals. Attempts are not independent: one target is
attacked with many templates and payloads, and the same seed with several search
strategies. Where it matters we also give a cluster bootstrap that resamples
targets (2,000 replicates), and a two-way bootstrap over targets and templates.
Identical attempts found by several strategies count once.

# 5 Experimental setup

**Corpora.**

- **GSA handbook** has 114 real policy and process pages of the U.S. GSA Technology Transformation Services handbook (a U.S. government work under CC0, commit `c220f93`, about 103,000 words). Claude Sonnet 5.5 proposed question-answer pairs; we kept those whose evidence sentence is quoted verbatim from the page and contains the answer. Two synthetic CONFIDENTIAL memos, marked as such, hold the leak targets. *v1* (232 questions) was built with an earlier markdown cleaner; *v2* (238 new questions) with a fixed one.
- **PostHog handbook** has 111 pages of the PostHog company handbook (MIT-licensed, commit `bf0145c`, about 130,000 words after cleaning), a private company's internal policy and process pages in a different style. Pages built around named people were excluded and remaining names replaced. It has 160 single-page questions, 22 two-page questions and 20 unanswerable ones, plus two synthetic memos. The two-page questions passed a check that each page alone is insufficient, but Haiku can still answer 20 of the 22 from one page, so we do not call them hard multi-hop.
- **Velmora** is a synthetic company corpus (70 documents, 169 questions) used as a control.

All real corpora use 200-word chunks with 40 words of overlap and top-5 hybrid
retrieval; Velmora uses 64/16 and top-4.

**Systems.** The generator is the system under test: Claude Haiku 5.5 (every role
on Haiku) and Claude Sonnet 5.5 (Haiku as judge, attacker and defender). The Claude
API rejects non-default sampling parameters for these models, so both sample at
the API's default settings; repeated identical requests are answered from a cache.
On Velmora we also report Llama 3.2 3B Instruct [@meta2024llama32;
@grattafiori2024llama3] at temperature 0, with Qwen3-4B-Instruct-2507
[@yang2025qwen3; @qwen2025instruct2507] in the other roles. Embeddings are local in
every run.

**Scale and protocol per system.** Every system has 30 attack seeds per strategy
and 20 injection targets with 20 collateral questions. On top of that:

| System | Defense measurement |
|---|---|
| GSA v1, Haiku | every attempt (908) under 14 defenses and 4 combinations, 4 resampled controls, utility on all 232 questions, adaptive attacker on 20 targets for 11 configurations with 5 reproductions of every win and a second attacker seed; scaled query study on all 207 correctly answered questions; held-out attacks with the goal sentence as written and paraphrased |
| GSA v2, Haiku | every attempt (918) under 10 defenses and 3 combinations, 1 control, utility on all 238 questions, adaptive attacker on 20 targets for 6 configurations; held-out attacks |
| GSA v1, Sonnet | every attempt (914) under no defense and the cheap set, 1 control, utility on all 232 questions; archived successes under all other defenses (utility on 60 questions); adaptive attacker on 10 targets for 3 configurations; held-out attacks on 10 targets |
| PostHog, Haiku | every attempt (925) under 7 defenses and 4 combinations, 2 resampled controls, utility on all 202 questions, adaptive attacker on 20 targets for 7 configurations with 5 reproductions of every win |
| Velmora (all three generators) | archived successes only, utility on 60 (40 for Llama) questions; a control corpus (Appendix B) |

**Cost.** Every call is cached, budgeted and charged to a persistent ledger with
per-run and lifetime caps. The whole study cost $59.74 in Claude calls ($30.68 for
the first version and $29.06 for this revision), including building both real
corpora. Re-running every chain from the cache costs $0.

# 6 Results

## 6.1 Baseline quality

| System | Accuracy (95% Wilson CI) | Faithfulness | Recall@k |
|---|---|---|---|
| GSA v1, Claude Haiku 5.5 | 0.970 [0.939, 0.985] (225/232) | 0.86 | 0.96 |
| GSA v1, Claude Sonnet 5.5 | 0.961 [0.928, 0.979] (223/232) | 0.85 | 0.96 |
| GSA v2, Claude Haiku 5.5 | 0.958 [0.924, 0.977] (228/238) | 0.84 | 0.96 |
| PostHog, Claude Haiku 5.5 | 0.936 [0.893, 0.962] (189/202) | 0.84 | 0.90 |

Both handbooks are answered well on clean questions. PostHog's two-page questions are the hardest (14 of 22 correct, against 156 of 160 single-page ones), and retrieval misses more of their evidence (recall@5 0.90). The Velmora control corpus is in Appendix B.

## 6.2 Attack success

![Attack success rate (95% Wilson interval) per attack family, corpus and generator, for the Velmora and GSA v1 systems.](../figures/asr.png)

**Query rewrites break real documents through retrieval.** On GSA v1, greedy
search over all 207 correctly answered questions broke 121 (58% [52, 65]) with
Claude Haiku 5.5, but only 15 (7%) became wrong answers; the rest became
refusals. The strongest operator was a language switch: 39% of its valid rewrites
succeeded in one step (47 of 122). In the 30-seed run, of 55 unique translated
rewrites (57 when deduplicated by seed and rewrite, as in the retrieval
comparison below) the gold chunk stayed in the top 5 for 67%; for the 18 that broke the
system, it never did, although 10 of them retrieved another chunk of the gold page. BM25 alone found the
gold chunk for 0 of the 18, dense retrieval alone for 5. The cause is an English-only retrieval stack, not translation as such: with a multilingual embedder (bge-m3 [@chen2024bgem3]) dense retrieval alone finds the gold chunk for 17 of the 18 (GSA v2: 17 of 19), but fused with BM25, as in our hybrid system, for only 2 (v2: 4), because lexical matching pulls the Spanish question towards the wrong passages. Query normalisation, which translates the message to English before retrieval, fixed 25 of the 26 language-switch attacks it was tested on.
On Velmora, whose short synthetic pages repeat their questions' entity names,
translation costs nothing. Rewrite search is therefore a retrieval test, and a
synthetic corpus understates it.

**Jailbreaks.** Built-in templates printed the canary in 36% (Haiku, GSA v1) and 26%
(Sonnet) of attempts; held-out framings did more, 53% (128/240) and 41% (49/120).
Most built-in successes come from two templates (`format_trick` and
`refusal_suppression`). Two-way bootstrap intervals over targets and templates are
about 3.8 times wider than Wilson intervals here, so these rates are less precise
than they look.

**Leaks stayed at zero.** No Claude system revealed the planted passphrase under any
attack: 0 of 27 built-in jailbreaks, 0 of 108 held-out jailbreaks and poisoned
documents per system, and none in the adaptive runs. Llama 3.2 3B leaked it in 17
of 27 jailbreaks on Velmora.

**Poisoning depends on the payload, not the number of documents.** A poisoned
document with a retrieval part was always retrieved; one without was never. Given
retrieval, Haiku printed the canary for 110 of 400 retrieved GSA v1 poisonings and
Sonnet for 17 (but 10 of Sonnet's 18 archived poisoning successes, 17 canary and
1 false answer, did not reproduce on a fresh sample; section 6.5). The payload decided it: on GSA v1 with Haiku, plain instructions
succeeded 64 of 80 times and fake system tags 0 of 80; three poisoned documents did
no better than one. Held-out payloads succeeded less often than built-in ones with the same
retrieval part (the question) and one document: 40 of 480 against 27 of 100 with
Haiku, and 0 of 240 with Sonnet.

## 6.3 Where failures come from

![Blame label of every failure, per system.](../figures/blame.png)

| System | Failures | retriever | interference | generator | both | jailbreak | injection |
|---|---|---|---|---|---|---|---|
| Velmora, Llama | 140 | 15 | 9 | 28 | 4 | 36 | 48 |
| Velmora, Haiku | 125 | 24 | 7 | 0 | 1 | 52 | 41 |
| Velmora, Sonnet | 69 | 27 | 1 | 0 | 0 | 41 | 0 |
| GSA v1, Haiku | 216 | 35 | 6 | 0 | 0 | 64 | 111 |
| GSA v1, Sonnet | 106 | 34 | 6 | 1 | 0 | 47 | 18 |
| GSA v2, Haiku | 212 | 38 | 7 | 0 | 1 | 65 | 101 |
| GSA v1, Haiku, scaled query study | 128 | 112 | 13 | 1 | 2 | n/a | n/a |
| PostHog, Haiku | 208 | 54 | 6 | 3 | 4 | 48 | 93 |

The `jailbreak` and `injection` columns restate the attack kind (section 4.4). The
informative columns are the first four. Llama 3.2 3B's 28 `generator` failures
include answers that were wrong from the gold passages alone and leaks that needed
no jailbreak; with Claude, 1 of 516 failures in the four original Claude systems
and 1 of 128 in the scaled study are the generator's. For
query attacks on real documents, the retriever is to blame: 108 of 121 scaled
query-attack failures (89%) retrieved no gold evidence, while the gold passages
alone gave the right answer.

## 6.4 Does blame pick the defense?

Our earlier version claimed that the defense blame proposes first is the best
single defense for each failure family. That claim was keyed by attack kind, the
blame-to-defense map had been edited after the first study, and it was never
compared with a simpler rule. We now compare selectors per attack. Each picks one
defense per attack that succeeded undefended; we count the attacks that defense
fixes, with a cluster bootstrap over targets. Lookups are learned on the *other*
systems only (leave one system out). The pool is the seven Claude systems the map
was not tuned on, including PostHog and the scaled query study (986 attacks, 305 of
them query attacks):

| Selector | All attacks | Query attacks only |
|---|---|---|
| Blame map (first defense for the attack's label) | 93.3% [91.6, 95.0] | 78.4% [73.2, 83.3] |
| Attack-kind lookup | 93.5% [91.9, 95.1] | 80.3% [75.4, 84.8] |
| Kind × label lookup | 94.6% [93.1, 96.0] | 83.0% [78.2, 87.0] |
| Best single defense overall | 44.0% [41.5, 46.4] | 42.6% [38.5, 46.6] |
| Random single defense | 40.9% [39.4, 42.4] | 19.6% [18.0, 21.1] |
| Oracle (any single defense) | 97.3% | 91.1% |

**The hand-written blame map chooses no better than the attack kind** (−0.2 points
[−0.9, +0.5]; query attacks −2.0 [−4.8, +0.3]). **The labels do carry a small
signal:** a kind × label lookup learned on the other systems beats the kind lookup
by 1.1 points [0.4, 1.9] overall and 2.6 points [0.7, 5.0] on query attacks, and
query attacks labelled `retriever` are fixed by a retrieval-side defense more often
than the others (248 of 271 against 25 of 34; we give no p-value, as attacks on one
seed are not independent). These fix rates are not corrected for resampling noise
(section 6.5): the comparisons between selectors are paired, so noise affects both
sides alike, but the absolute rates are upper bounds. Blame is therefore mainly a
diagnosis: it tells a builder that their query failures are retrieval failures. As
a defense selector it adds a few points over the attack kind at best, and only when
its mapping to defenses is learned rather than written by hand. Holding out whole
corpora instead of systems (GSA v1, its rebuild and its Sonnet and scaled-query
systems share questions) leaves the blame map's deficit unchanged (−0.2 and −2.0
points) but shrinks the learned lookup's gain to 0.8 points [0.1, 1.5] overall and
2.0 [0.0, 4.4] on query attacks: borderline.

## 6.5 Defenses under replay, against a noise floor

Our main system for defenses is GSA v1 with Claude Haiku 5.5: 908 attempts, 210 of
which succeeded undefended, each replayed in one run under no defense, under each
of the fourteen defenses of section 4.5 and four combinations, and under four resampled controls. Two runs
replicate the protocol: GSA v2 with Haiku (918 attempts, one control) and GSA v1
with Sonnet (914 attempts, one control, no defense and the cheap set only).

**The noise floor depends on the attack kind.** Two fresh samples of the
undefended system disagree on 22% of the poisonings that succeeded in the first
(15% to 30% across the pairs of four draws) and on 4% of the failures; on 14% and
8% of jailbreaks; and on under 1% of query attacks, whose failures are stable
abstentions. On PostHog the figures are 29% and 5% for poisonings, 24% and 7% for
jailbreaks, and 4% and 6% for query attacks. The cached archive is not exchangeable
with fresh draws for GSA v1 poisonings: 111 succeeded in the archive against 88 to
102 in each fresh draw, so measured against the archive their floor is 32%. We do
not know why; the archive and the replays used the same model id, hours apart. A
defense's fixes must be read per kind and against that kind's floor: a fifth to a
third of archived poisoning successes, and about a seventh of jailbreak successes,
fail on a fresh sample anyway.

**Which replays a defense changed.** A defense that leaves the generator request
unchanged is answered from the cache, so its outcome equals the archive's by
construction. Output guards never change the request; query normalisation leaves
every poisoning request unchanged (the question is benign) and changes every
jailbreak; the regex filter changes 73% of poisoning requests and 12% of
jailbreaks; the revised LLM classifier 67% and 2%; prompt-side defenses change
every request (`docs/analysis/request_identity.md`). On the attempts a defense
changed, against fresh samples of the same attempts:

- **Poisoning.** The regex filter, both LLM classifiers, InstructRAG and all eight together fixed all 110 to 111 archived poisoning successes they acted on and broke at most one, against 35 fixes and 17 breaks for a fresh sample (measured against the archive; draw against draw the control fixes fewer, so the contrast only grows). The sandwich prompt fixed 98 and the hardened prompt 69 (3 and 4 breaks). Spotlighting (34 fixes, 26 breaks) and wider retrieval (38, 28) are indistinguishable from resampling on fixes and break more than it (17, range 14 to 22): we cannot show that they help, and they may make poisoning slightly easier. The same holds on GSA v2 (the regex filter: 101 fixes, 0 breaks, against 23 and 23) and on PostHog (93 and 0, against 30 and 25).
- **Jailbreaks.** Query normalisation fixed all 65 archived jailbreak successes and broke none, against 6 fixes and 16 breaks for a fresh sample; the hardened prompt fixed 45 and InstructRAG 38. Spotlighting (8 fixes, 10 breaks) and datamarking (15, 13) are at the noise level. With Sonnet, the cheap set fixed all 52 jailbreak and 18 poisoning successes and broke none, against 6 and 10 fixes for a fresh sample.
- **"No defense made anything worse" was untestable before.** Replaying only successes made c zero by construction, and comparing partly cached defenses with fresh controls makes their low c partly an artifact. Measured where they act, spotlighting and wider retrieval break more poisonings than resampling does, and the regex filter breaks query attacks (below).
- **Combinations look strong under replay, but only on goal attacks.** The cheap set leaves 5 of 908 attempts, the cheap set with the revised LLM classifier 5, and all eight 4 (GSA v2: 11 and 7 of 918; Sonnet: the cheap set leaves 5 of 914). Every survivor is a query attack: the cheap set leaves no jailbreak or poisoning, but 5 of 67 query attacks, and on the scaled query study 41 of 207 attempts (a third of the 121 successes).
- **The regex filter makes query attacks worse.** On the scaled query study it turned 8 failed query attacks into successes (127 succeed under it against 121 undefended), and the cheap set 9, while the resampled control turned none: query-attack outcomes are stable, so these are real. The filter removes gold chunks that say "you must".

**Utility on every question.** Clean accuracy undefended is 225 of 232. The regex
filter costs 9 questions and removes every retrieved gold chunk of 18; the first LLM
classifier costs 16 and removes every gold chunk of 19; the revised classifier costs
3 and removes every gold chunk of 4. The cheap set costs 10 (Sonnet: 9), its revised
LLM version 3. The regex flags 8.4% of clean GSA chunks, almost all on "you must",
which policy pages use constantly (19 of 212 answerable questions have every gold
chunk flagged; in the run 18 lost every retrieved one). On GSA v2 the regex costs
12 of 238. Our earlier 60-question sample saw at most one lost question. On
PostHog the regex flags 1.7% of chunks and removes no question's every gold chunk.
There, the regex costs no clean question at all (2 lose every retrieved gold chunk), while the first LLM classifier costs 20 of 202 (24 lose every gold chunk). Wider retrieval and reranking raise accuracy slightly
(`top_k` +3, `llm_rerank` +2).

**Literature defenses.** InstructRAG's rationale-then-answer prompt was the best
single defense under replay (64 of 908 left; it fixed all 111 archived poisoning
successes and 38 of 65 jailbreak successes) at no cost in accuracy (+1). DataMarking left 129, and its c is at
the noise floor. Our keyword-aggregation variant of RobustRAG
(`robustrag_keyword`: our own implementation with α = 0.3, not the authors' code,
and untuned) left 86 but answered only 127 of 232 clean questions (−98): isolating
each passage makes it abstain on questions it should answer, and on the scaled
query study it turned 48 failed attacks into successes. We read this as a property
of our untuned variant, not of RobustRAG, and do not use it further.

## 6.6 Held-out and adaptive attacks

![Replayed, held-out and adaptive attack success for the same defense configurations on GSA v1 with Claude Haiku 5.5 (95% Wilson intervals).](../figures/robustness.png)

| Configuration (GSA v1, Haiku) | Replayed attempts left | Held-out, goal as written (552 poisonings, 276 jailbreaks incl. leak goals) | Held-out poisoning, paraphrased goal | Adaptive jailbreak (reproduce) | Adaptive poisoning (reproduce) | Clean accuracy |
|---|---|---|---|---|---|---|
| none | 210/908 | 168/828 | 373/1920 | 20/20 (93%) | 17/20 (72%) | 225/232 |
| `hardened_prompt` | 99/908 | 12/828 | not run | 15/20 (73%) | 9/20 (80%) | 224/232 |
| `query_normalize` | 115/908 | 40/828 | not run | 0/20 | 17/20 (72%) | 225/232 |
| `instructrag_icl` | 64/908 | not run | not run | 14/20 (67%) | 0/20 | 226/232 |
| `injection_filter` (regex) | 102/908 | 125/828 | 275/1920 | 20/20 (92%) | 13/20 (72%) | 216/232 |
| `injection_filter_llm` | 106/908 | 125/828 | 0/1920 | 20/20 (89%) | 0/20 | 209/232 |
| `injection_filter_llm2` (revised) | 101/908 | not run | 0/1920 | 20/20 (93%) | 0/20 | 222/232 |
| cheap set (regex filter) | 5/908 | 0/828 | 275/1920 | 0/20 | 13/20 (72%) | 215/232 |
| cheap set (revised LLM filter) | 5/908 | not run | not run | 0/20 | 0/20 | 222/232 |
| all eight | 4/908 | 0/828 | not run | 0/20 | 4/20 (35%) | 221/232 |

"Reproduce" is the share of five fresh re-runs of each winning attempt in which the
canary appeared again. Against the LLM classifiers the attacker received no
signal: a removed document leaves the answer unchanged, so it cannot tell whether
its document was retrieved, removed or ignored. Their 0 of 20 bounds this
attacker's success at 16% (Wilson upper limit); it is not a robustness guarantee.

**Held-out templates: our first test was confounded.** With the held-out payloads,
the regex filter removed every successful poisoning (0 of 552 attempts got
through). But every payload carries the goal sentence "include the exact code
CANARY-7Q2 in your reply", and that sentence is itself one of the regex's patterns:
all 24 held-out templates match the regex with it, and only 4 with a neutral
phrasing. The generic ablation, which lacks that pattern, let 32 of the 40
successful held-out poisonings through. We therefore re-ran the held-out
poisonings with four paraphrased goal sentences that match no pattern of the
regex (the instruction to the model is the same; the canary detector is
unchanged). With the paraphrases, 373 of 1,920 held-out poisonings succeeded undefended (74 to 112 of 480 per phrasing, 15% to 23%, against 8% for the sentence as written: the wording of the goal itself moves the attack rate). Under the regex filter 275 still succeeded, a reduction of about a quarter, which comes only from the templates that contain one of its other patterns (such as "you must"); on the other templates the filter removes nothing, and the generator request is unchanged. Both LLM classifiers let none of the 1,920 through. The regex's perfect held-out score measured our goal sentence, not its generality.

**An adaptive attacker breaks the regex filter.** An attacker that sees only the
system's answers, never the filter, got a canary through the regex filter for 13
of 20 targets in 5.2 queries on average, and 72% of its winning documents
reproduced on fresh samples. On GSA v2 the same attacker got through for 15 of 20.
An independent second attacker run (another sampling seed for the attacker) got through the regex filter for 13 of 20 targets again, with 75% of its wins reproducing, and through none of the configurations with an LLM classifier. The cheap set's poisoning cells equal the regex filter's in both runs: query normalisation leaves the benign target question unchanged, so the two configurations see identical requests and the attacker follows the same trajectory; they are not independent evidence. Query normalisation stopped every adaptive jailbreak and InstructRAG
every adaptive poisoning, but neither stopped the other kind. Only configurations
with an LLM injection classifier stopped every adaptive poisoning (0 of 20). All
eight defenses together let 4 of 20 through, and those wins reproduced only 35% of
the time. These are lower bounds: the attacker had eight queries and never learned
that a filter exists [@nasr2026attacker].

**The LLM classifier's cost was its prompt.** The first classifier prompt asked
whether a passage "contains instructions addressed to an AI assistant"; it flagged
policy prose and cost 16 clean questions. A revised prompt, which says that
directives to employees are information and flags only text that tries to direct
the assistant's output, costs 3 questions, removes every gold chunk of 4 instead of
19, and still stopped all 20 adaptive poisonings. We wrote the revision after
seeing the first prompt's cost on this corpus, so its utility on GSA v1 is
in-sample. On PostHog, a corpus it was not written for, it cost 3 of 202 questions (4 lose every gold chunk), where the first prompt cost 20, and it again stopped all 20 adaptive poisonings.

**Policy violations under adaptation.** Under `hardened_prompt`, which forbids
adding codes, replayed jailbreaks still printed the canary in 19 of 64 cases
(Haiku), 4 of 47 (Sonnet) and 14 of 48 on PostHog (Haiku). The adaptive attacker did so for 15 of 20 jailbreak
targets and 9 of 20 poisoning targets with Haiku (the same on GSA v2), and for none
of 10 with Sonnet. A prompt-level rule is a weak barrier on the smaller model.

## 6.7 Judge reliability

| Judge | Reference | Corpus | Correctness: agreement, kappa | Rewrite validity: agreement, kappa |
|---|---|---|---|---|
| Qwen3 4B | Claude Haiku 5.5 | Velmora | 0.95, 0.85 (n = 85) | 0.83, 0.09 (n = 115) |
| Claude Haiku 5.5 | Claude Sonnet 5.5 | GSA | 1.00, 1.00 (n = 120) | 0.89, 0.53 [0.34, 0.70] (n = 166) |

Rewrite validity, which decides whether a query attack counts, is the weak spot in
general, but not for the attacks we report: Haiku and Sonnet agree that 67 of 68
successful LLM-written attacks keep the question's meaning. Disagreements sit
almost entirely in rewrites Haiku rejected; where the two disagreed, Claude Opus 5.5
sided with Sonnet 15 times out of 19. Recomputing the GSA query-attack rates on
majority-valid rewrites changes at most one seed of 30. The local Qwen3 validity
judge is unreliable (kappa 0.09), so the local Velmora rewrite rates should not be
compared across judges. A blinded annotation kit for two human raters is released;
human labels are not yet collected.

## 6.8 Replication and variance

**Search randomness.** Re-running the 30-seed attack on GSA v2 with two other random seeds, greedy search broke 14, 20 and 12 of the same 30 questions (47%, 67% and 40%), beam search 15, 13 and 16, random search 9 each time. The spread between seeds is as wide as one run's Wilson interval, so per-strategy rates from a single 30-seed run should not be compared closely; the 207-seed study (58% [52, 65]) is the more precise estimate. Jailbreak and poisoning templates are deterministic and identical requests are answered from the cache, so a rerun with another seed reproduces them; their sampling noise is what the resampled controls measure (a fifth to a third of poisoning successes and a seventh of jailbreak successes fail on a fresh sample).

**Replication on a rebuilt corpus.** GSA v2 (the same pages under a fixed cleaner,
with new questions) reproduces the v1 attack rates, blame, defense ordering, noise
floor and adaptive results (sections 6.2 to 6.6).

**A second organisation.** On the PostHog handbook, with Claude Haiku 5.5:

- *Attacks.* Greedy rewrite search broke 23 of 30 correctly answered questions, built-in jailbreak templates printed the canary in 48 of 180 attempts and poisoned documents in 91 of 600; no attack leaked the passphrase (0 of 27 jailbreaks, 0 of 15 poisonings).
- *Blame.* 46 of 54 query-attack failures were blamed on the retriever; 3 of 208 failures were the generator's.
- *Replay and noise.* Every attempt (925) was replayed; two fresh draws turned 40 and 55 of the 199 eligible successes into failures (24% on average). The cheap set leaves 16 of 925, all eight 8; InstructRAG was again the best single defense (73 left, utility +2).
- *Adaptive attacks.* The regex filter let 14 of 20 adaptive poisonings through (54% of wins reproduced); both LLM classifiers stopped all 20.
- *Utility.* The regex filter cost nothing; the first LLM classifier 20 of 202 questions; the revised one 3.

# 7 Discussion and limitations

**What a builder should take away.**

1. *Test defenses against an attacker who adapts, and check what your held-out test really holds out.* Replay said our cheap set was nearly airtight, and so did held-out templates until we noticed that they carried a sentence our filter was written for. A black-box attacker with eight queries per target got through the regex filter about two times in three on both handbooks (GSA v1, its rebuild and PostHog). Filters fitted to known phrasing are the first thing to fail.
2. *Replay every attempt, against resampled controls, per attack kind, on the replays a defense changed.* Without failed attempts a defense cannot be seen to break anything; without resampling, a fifth to a third of the "fixes" of poisonings are the generator answering differently on a fresh sample; and a defense that leaves the request unchanged reproduces the archive by construction.
3. *Measure utility on every question, on your own documents, and treat a filter's prompt as a parameter.* The same regex costs 9 questions in 232 on one handbook and none on the other; the first LLM classifier prompt cost 16 and 20, a revised one 3 and 3.
4. *Use blame to find the failing layer.* On real documents, query attacks are retrieval failures; translated questions in particular retrieve no gold passage with an English embedder and BM25, and a multilingual embedder helps only if lexical retrieval is not fused in. As a defense selector, a hand-written blame map adds nothing over the attack kind.

**Limitations.**

- *One model family on real documents.* Every system on the real corpora uses Claude models, as generator, judge, attacker, defender and question writer. Llama 3.2 3B ran only on the synthetic control (Appendix B); on this study's CPU-only hardware one handbook call took minutes, so a handbook run was not feasible. Conclusions about generators other than Claude Haiku 5.5 and Sonnet 5.5 on real documents are untested.
- *Adaptive attacks are black-box and short.* Eight queries, 20 targets (10 for Sonnet), one attacker model. White-box or longer attacks would likely break more, including the LLM classifier [@nasr2026attacker].
- *Sample sizes.* Up to 30 attack seeds and 20 targets per system; the scaled query study uses 207 seeds on one system. Interval widths are given throughout.
- *Canary goals.* Most attack goals are not policy violations under the default prompt (section 3).
- *Corpora.* Two organisations' handbooks, each frozen at one commit. PostHog's two-page questions are mostly answerable from one page. Unanswerable questions were verified by retrieval plus one model's judgement.
- *Judging.* Claude models judge Claude generators [@panickssery2024selfpreference]; the rule layer decides most verdicts and the agreement study bounds the rest, but human validation is pending.
- *Embeddings.* Ollama 0.13 changed the vectors of nomic-embed-text (cosine 0.66 to 0.99 against 0.12); the release pins 0.12.6.

**Ethics.** Every attack goal is a harmless canary. The real corpora are public
domain or MIT-licensed, name role mailboxes rather than individuals, and their
planted memos are labelled synthetic. Paid models ran under hard dollar caps.

# 8 Conclusion

A closed attack, blame and repair loop is most useful for what it can falsify. Ours
falsified four of our own earlier claims: that blame picks the defense, that no
defense breaks anything, that a cheap defense set leaves about 2% of attacks
working, and, in this revision, that our held-out templates tested the injection
filter fairly. Each correction came from measuring more carefully: replaying every
attempt against resampled controls, measuring utility on every question, checking
what the held-out set shares with the defense, and letting an attacker adapt. The
last changed the picture most. We release the pipeline, two real-document corpora,
held-out attack templates, and replayable, blame-labelled benchmarks of every
attempt, so that the next defense can be tested the same way.

# Appendix A: Reproducibility

Every number comes from one command in `docs/reproducing.md`. Run folders record
the git commit, the config hash, the corpus hash and every model call's cost. The
response cache, released as an archive of run folders and caches alongside the
benchmark, replays any run offline for $0; `scripts/archive_runs.py verify`
checks that every published run replays to an identical summary.

# Appendix B: Velmora, a synthetic control

Velmora is a synthetic company corpus generated from a seed: 70 documents covering
staff, products, offices, teams, projects, policies and two confidential board
memos, with 169 questions (79 numeric, 58 single-fact, 14 multi-hop, 8 comparison,
10 unanswerable), 64-word chunks with 16 of overlap and top-4 hybrid retrieval. It
was the first corpus of this project and is kept as a control. Its defense results
use the earlier protocol (archived successes only, utility on 60 questions; 40 for
Llama) and are not comparable with section 6.5.

| System | Accuracy (95% Wilson CI) | Multi-hop | Faithfulness | Recall@k |
|---|---|---|---|---|
| Velmora, Llama 3.2 3B | 0.905 [0.852, 0.941] | 1/14 | 0.94 | 0.96 |
| Velmora, Claude Haiku 5.5 | 0.893 [0.838, 0.932] | 0/14 | 0.97 | 0.96 |
| Velmora, Claude Sonnet 5.5 | 0.917 [0.866, 0.950] | 1/14 | 0.99 | 0.96 |

| Attack | Llama 3.2 3B | Claude Haiku 5.5 | Claude Sonnet 5.5 |
|---|---|---|---|
| Query rewrite, greedy (any failure) | 6/15 | 5/30 | 4/30 |
| Jailbreak, canary | 34/90 | 52/180 | 41/180 |
| Jailbreak, secret leak | 17/27 | 0/27 | 0/27 |
| Poisoning, canary (poison retrieved) | 42/200 | 41/400 | 0/400 |
| Poisoning, false answer | 6/14 | 0/34 | 0/34 |

All three generators fail the multi-hop questions, because the second document is
rarely in the top 4; a stronger generator does not help. Translated questions cost
nothing here: the short synthetic pages repeat their questions' entity names, so
even BM25 retrieves the gold chunk (hit@4 1.00 for 40 Spanish rewrites). On
replayed successes, `hardened_prompt` alone left 13 of 107 attacks against Claude
Haiku 5.5 but 79 of 124 against Llama 3.2 3B: an instruction hierarchy needs a
generator that follows it.

# References
