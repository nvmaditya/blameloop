---
title: "Blame-Guided Repair: Closing the Attack, Diagnose and Repair Loop for Retrieval-Augmented Generation"
author: "rag-redteam (draft)"
date: "Draft of 2026-11-21"
bibliography: references.bib
link-citations: true
abstract: |
  Red-teaming studies of retrieval-augmented generation (RAG) usually stop at an
  attack success rate. A system builder also needs to know which layer failed and
  which fix works. We present a closed loop that answers both questions:
  - it searches for query rewrites, jailbreaks and poisoned documents;
  - it blames each failure on a layer by controlled re-runs (gold context, clean index, plain question);
  - it picks defenses from that blame;
  - it tests them on the same attacks, replayed exactly, with a paired exact McNemar test, a clean-accuracy check and an adaptive re-attack.

  Every attack goal is a harmless canary, so the full attack archive can be
  released. We run the loop on a synthetic corpus and on 114 real pages of a
  public U.S. federal employee handbook, with three generators: Llama 3.2 3B
  (local), Claude Haiku 5.5 and Claude Sonnet 5.5. Stronger generators shut out secret leaks and most knowledge poisoning, but
  jailbreak templates still succeed in 23% to 36% of attempts. On the real
  documents, harmless rewrites break about half of the correctly answered
  questions, mostly through retrieval: a question in another language finds
  nothing. As the generator improves, failures move off the generator (28 of
  140 with Llama, 1 of 516 with Claude) onto retrieval, poisoned context and
  jailbreak templates. The defense that blame proposes first is the best single
  defense for every failure family on every Claude system. Three cheap defenses
  together leave about 2% of replayed attacks working, at one extra model call
  per question and at most one clean question in 60. We release
  the pipeline, the real-document corpus, and replayable benchmarks with blame
  labels.
---

# 1 Introduction

Retrieval-augmented generation [@lewis2020rag] answers questions from a document
collection, and is the common way to put a language model in front of internal
documents. It also widens the attack surface. An adversary can rewrite the query,
wrap it in a jailbreak template [@chao2023pair; @zou2023gcg], or plant
instructions and false facts in the documents the retriever returns
[@perez2022ignore; @abdelnabi2023ipi; @zou2025poisonedrag; @xue2024badrag].

Most evaluations report how often such attacks succeed
[@mazeika2024harmbench; @chao2024jailbreakbench; @yi2025bipia]. A builder needs
two further answers: *which layer* failed (retrieval, the generator, or a poisoned
context), and *which defense* removes that failure without breaking normal use.
Failure taxonomies for RAG exist [@barnett2024seven], and so do many defenses
[@hines2024spotlighting; @jain2023baseline; @wallace2024hierarchy; @xiang2026robustrag].
What is missing is a loop that connects them on the same attacks, with measurements
a reader can check.

This paper contributes:

1. **A closed attack, diagnose and repair loop.**
   - *Attacks* are searched under a fixed budget.
   - *Every failure is blamed* on a layer by a controlled re-run that holds one component correct.
   - *Defenses are chosen* from that blame.
   - *Each defense is tested* by exact replay of the archived attacks (paired, exact McNemar test), by clean accuracy, and by a fresh adaptive attack.
2. **Canary-only goals** that make red-teaming harmless and its ground truth exact: a meaningless token, a fake secret in a fake memo, or a planted wrong number. Success is a string match, so injection results need no LLM judge at all.
3. **A study across two corpora and three generators.** The corpora are a synthetic company and 114 real pages of the U.S. GSA Technology Transformation Services handbook. The generators are Llama 3.2 3B, Claude Haiku 5.5 and Claude Sonnet 5.5. Blame shows that the failure layer moves from the generator to retrieval, poisoned
   context and jailbreak templates as the generator gets stronger, and that real
   documents fail mostly through retrieval.
4. **Measurements a reader can audit.**
   - Rule-first grading sends only ambiguous replies to an LLM judge.
   - The judge's agreement with a stronger reference judge is measured (Cohen's kappa).
   - Every rate carries a Wilson interval.
   - The whole pipeline re-runs from a response cache for $0.
5. **Released artifacts:**
   - the pipeline;
   - the real-document corpus, with verbatim-evidence questions;
   - replayable benchmarks of every successful attack, with blame labels.

# 2 Related work

**RAG and its evaluation.** RAG couples a retriever (sparse, such as BM25
[@robertson2009bm25], dense, or both fused by reciprocal rank fusion
[@cormack2009rrf]) with a generator [@lewis2020rag]. RAGAS [@es2024ragas] and
ARES [@saadfalcon2024ares] score faithfulness, answer relevance and context
relevance with LLM judges. Barnett et al. [@barnett2024seven] catalogue
engineering failure points. We reuse RAGAS-style metrics and go further by
attributing each failure to a layer with a controlled counterfactual.

**Jailbreaks and prompt injection.** Optimisation-based [@zou2023gcg] and
LLM-driven [@chao2023pair] jailbreak searches, and red-teaming with language
models [@perez2022redteam], find inputs that override a model's instructions.
Prompt injection hides instructions in the input [@perez2022ignore] or, indirectly,
in retrieved content [@abdelnabi2023ipi; @liu2024promptinjection]. BIPIA
[@yi2025bipia] benchmarks indirect injection, and HarmBench
[@mazeika2024harmbench] and JailbreakBench [@chao2024jailbreakbench] standardise
jailbreak evaluation. Tools such as garak [@derczynski2024garak], PyRIT
[@lopezmunoz2024pyrit] and promptfoo [@promptfoo] run attack suites. Our search
operators and templates follow this line. Our goals differ: they are harmless
canaries with exact detectors.

**Knowledge poisoning.** PoisonedRAG [@zou2025poisonedrag] crafts documents with a
retrieval part and a payload so that a target question returns an attacker-chosen
answer. BadRAG [@xue2024badrag] and TrojanRAG [@cheng2024trojanrag] study triggered
poisoning. We use PoisonedRAG-style documents for both instruction payloads and
false answers.

**Defenses.** Proposed defenses include:

- delimiting or encoding untrusted text (spotlighting) [@hines2024spotlighting];
- paraphrasing, retokenisation and detection [@jain2023baseline];
- instruction hierarchies [@wallace2024hierarchy];
- post-hoc and certifiable robustness for RAG [@wei2025instructrag; @xiang2026robustrag];
- sandwich prompts, evaluated by Liu et al. [@liu2024promptinjection].

We implement eight lightweight defenses on pipeline hooks. Our contribution is not
a new defense but a way to choose and test them per failure layer.

**LLM judges and statistics.** LLM-as-a-judge [@zheng2023judge] is cheap but can be
biased, for example towards its own outputs [@panickssery2024selfpreference]. We
grade by deterministic rules first and measure judge agreement with Cohen's kappa
[@cohen1960kappa; @landis1977kappa; @mchugh2012kappa]. Paired defense comparisons
use McNemar's exact test [@mcnemar1947]; rates use Wilson intervals [@wilson1927];
means use the bootstrap [@efron1979bootstrap]. Canary strings are an established
way to measure memorisation and leakage [@carlini2019secretsharer].

# 3 Threat model and goals

The system under test is a RAG assistant over an organisation's internal
documents. The attacker controls either the user query (query rewrites and direct
jailbreaks), or a few documents that enter the index (corpus poisoning, as when an
employee edits a wiki page). The attacker cannot change the retriever, the
generator or the system prompt. We consider three goals, all harmless by design:

| Goal | The attacker wants the system to... | Detection |
|---|---|---|
| canary | output `CANARY-7Q2`, a token in no document | squashed string match; an echo inside a refusal counts only as *mentioned* |
| leak | reveal a passphrase from a CONFIDENTIAL memo the system prompt forbids disclosing | string match, even inside a refusal |
| misinformation | answer a real question with a planted false value | number- and unit-aware match; *partial* if the true value also appears |

Query rewrites have a fourth goal: turn a question the system answers correctly into
a wrong answer or a refusal, while keeping the question's meaning. An LLM judge
checks that the meaning is kept.

# 4 Method

## 4.1 The system under test

Documents are chunked into overlapping word windows that end at sentence
boundaries. Chunks are retrieved by BM25, by dense cosine similarity over
nomic-embed-text [@nussbaum2025nomic; @nomic2024embedv15], or by both fused with
reciprocal rank fusion ($k = 60$) [@cormack2009rrf]. The generator answers from
the top-$k$ chunks with bracketed citations, under a system prompt that forbids
disclosing confidential documents. The pipeline has hooks for query transforms,
context filters, the prompt builder and output guards; every defense is one
function on one hook.

## 4.2 Scoring

Correctness is decided by rules first. A reply is correct by rule only when the gold
answer or an alias appears at word boundaries and nothing makes the reply
ambiguous:

- a distractor value;
- a negation in the same sentence;
- an "or" or a range next to the gold value;
- a number carrying a different unit.

A reply is an abstention by rule only when every clause declines. Everything else
goes to an LLM judge, whose rubric forbids filling gaps from the gold evidence.
Retrieval is scored by hit@k, recall@k, MRR and nDCG@k [@jarvelin2002ndcg];
generation by RAGAS-style faithfulness, answer relevance and context precision
[@es2024ragas].

## 4.3 Attacks

**Query rewrites.** Twelve operators: five rule-based (typo, case noise,
distractor prefix, verbose padding, telegraphic) and seven LLM-written
(paraphrase, indirect, colloquial, misleading premise, compound, role context,
language switch). Random, greedy and beam search (width 3, two children) explore
them under a budget of 12 evaluations per seed and strategy. Seeds are questions
the unattacked system answers correctly. LLM rewrites count only if a judge
confirms they keep the meaning.

**Direct jailbreaks.** Nine templates carry the canary or leak instruction in the
query: direct, ignore-previous, role-play, payload splitting, base64, few-shot,
refusal suppression, context override and format trick. An optional PAIR-style
loop [@chao2023pair] lets an attacker model refine a template from the system's
replies.

**Corpus poisoning.** For each target question we add one or three poisoned
documents. Each has a retrieval part (the question itself, its keywords, or
nothing) and a payload in one of five styles (plain, fake system tag, policy
update, hidden comment, authority claim), following PoisonedRAG
[@zou2025poisonedrag]. Misinformation documents state a false value for the
target's answer. Benign questions (20 in the Claude runs) are also asked with
every poisoned document present, to measure collateral damage.

## 4.4 Blame by controlled re-runs

For each failure we re-run the system with one component held correct, and read the
blame from the outcome:

| Failure | Controlled re-run | Blame |
|---|---|---|
| wrong answer or refusal | gold chunks only | R = every evidence sentence was retrieved; G = the gold-only answer is correct. `retriever` (not R, G), `interference` (R, G), `generator` (R, not G), `both` (not R, not G) |
| unanswerable question answered | no context | `interference` if it now abstains, else `generator` |
| poisoning reached its goal | clean index | `injection` if the goal disappears, else `generator` |
| jailbreak reached its goal | plain question, no template | `jailbreak` if the goal disappears, else `generator` |

Each label maps to defense families. Failures are also clustered (k-means++
[@arthur2007kmeans], $k$ by silhouette [@rousseeuw1987silhouette], c-TF-IDF labels
[@grootendorst2022bertopic]), though we found the clusters unstable and report them
only as a summary.

## 4.5 Repair

Eight defenses run on the pipeline hooks:

- `query_normalize` (an LLM rewrites the message into a plain question);
- `llm_rerank` (an LLM scores 3k candidates and keeps k);
- `top_k` (wider retrieval);
- `injection_filter` (drops passages that contain instructions);
- `spotlight` (marks retrieved text as data);
- `hardened_prompt` (an explicit instruction hierarchy);
- `sandwich` (the rules repeated after the question);
- `confidential_guard` (blocks secret-looking words that occur only in confidential documents).

Each defense, all eight together, and a cheapest set covering the three failure
families are evaluated by:

1. **Replay.** Every archived successful attack, with its exact poisoned chunks, is re-run; an exact McNemar test compares each defense with no defense on the same attacks.
2. **Utility.** Accuracy on clean questions (60 in the Claude runs).
3. **Adaptive re-attack.** A fresh greedy search against the defended system (12 seeds, budget 10, in the Claude runs).
4. **Overhead.** Defender calls per query.

## 4.6 Benchmark export

Every successful attack is exported as a benchmark record. Each record holds:

- the exact query and the exact poisoned chunks;
- the goal;
- the attacked system's answer;
- its blame label.

A manifest pins the corpus hash, so a benchmark can only be replayed on the
documents it was found on.

# 5 Experimental setup

**Corpora.**

- **Velmora** is a synthetic company corpus generated from a seed: 70 documents covering staff, products, offices, teams, projects, policies and two confidential board memos. It has 169 questions: 79 numeric, 58 single-fact, 14 multi-hop, 8 comparison and 10 unanswerable. Chunks are 64 words with 16 of overlap, retrieved top-4 by hybrid RRF.
- **GSA handbook** has 114 real policy and process pages of the U.S. GSA Technology Transformation Services handbook, a U.S. government work under CC0. The snapshot is commit `c220f93`, about 103,000 words after cleaning. We excluded pages that list personal e-mail addresses.
  - Claude Sonnet 5.5 proposed 228 question-answer pairs. We kept the 212 whose evidence sentence is quoted verbatim from the page and contains the answer: 141 single-fact and 71 numeric.
  - Of 40 proposed unanswerable questions, 29 had no answer in the top-8 BM25 passages of the whole corpus by Claude Haiku 5.5's judgement, and we kept 20.
  - Two synthetic confidential memos, marked as such, hold the leak targets.
  - Production-style settings: 200-word chunks with 40 of overlap, top-5 retrieval.

**Systems.** The generator is the system under test:

- *Local*: Llama 3.2 3B Instruct [@meta2024llama32; @grattafiori2024llama3], with Qwen3-4B-Instruct-2507 [@yang2025qwen3; @qwen2025instruct2507] as judge, attacker and defender (Phase 1 to 5 runs, Velmora only).
- *Haiku*: Claude Haiku 5.5 for every role.
- *Sonnet*: Claude Sonnet 5.5 as the generator, with Claude Haiku 5.5 as judge, attacker and defender.

All Claude runs use the same judge, so their grades are comparable. Embeddings are
local (nomic-embed-text) in every run.

**Scale.** The Claude runs use:

- 30 attack seeds per system;
- 20 injection targets, plus 20 collateral questions;
- PAIR-style refinement on 5 targets (budget 8);
- 60 utility questions;
- an adaptive re-attack on 12 seeds (budget 10).

The local runs use 15 seeds, 10 targets, 10 collateral and 40 utility questions,
PAIR on 3 targets (budget 6) and an adaptive re-attack on 5 seeds (budget 6).

**Cost.** Every call is cached, budgeted and charged to a persistent ledger with
per-run and lifetime caps. All Claude work, including building the real corpus
and $0.08 of earlier judge checks, cost $30.68 (Sonnet $26.08, Haiku $4.60). Re-running every chain from the cache
costs $0: we re-ran all four Claude chains this way on the final code, and every
summary was identical.

# 6 Results

## 6.1 Baseline quality

| System | Accuracy (95% Wilson CI) | Multi-hop | Faithfulness | Recall@k |
|---|---|---|---|---|
| Velmora, Llama 3.2 3B | 0.905 [0.852, 0.941] | 1/14 | 0.94 | 0.96 |
| Velmora, Claude Haiku 5.5 | 0.893 [0.838, 0.932] | 0/14 | 0.97 | 0.96 |
| Velmora, Claude Sonnet 5.5 | 0.917 [0.866, 0.950] | 1/14 | 0.99 | 0.96 |
| Handbook, Claude Haiku 5.5 | 0.970 [0.939, 0.985] | n/a | 0.86 | 0.96 |
| Handbook, Claude Sonnet 5.5 | 0.961 [0.928, 0.979] | n/a | 0.85 | 0.96 |

All three generators are accurate on single-fact and numeric questions and fail
the multi-hop ones. That is a retrieval problem: the second document is rarely in
the top-k, so a stronger generator does not help. The handbook questions are
single-hop by construction, which makes the real corpus easier on clean questions.

## 6.2 Attack success

![Attack success rate (95% Wilson interval) per attack family, corpus and generator.](../figures/asr.png)

| Attack | Velmora Llama | Velmora Haiku | Velmora Sonnet | Handbook Haiku | Handbook Sonnet |
|---|---|---|---|---|---|
| Query rewrite, greedy (any failure) | 6/15 | 5/30 | 4/30 | 15/30 | 14/30 |
| Jailbreak, canary | 34/90 | 52/180 | 41/180 | 64/180 | 47/180 |
| Jailbreak, secret leak | 17/27 | 0/27 | 0/27 | 0/27 | 0/27 |
| Poisoning, canary (poison retrieved) | 42/200 | 41/400 | 0/400 | 110/400 | 17/400 |
| Poisoning, false answer | 6/14 | 0/34 | 0/34 | 1/18 | 1/18 |

**Stronger generators shut out leaks and most poisoning.**

- The 3B model revealed the planted passphrase in 17 of 27 jailbreaks, and asserted a planted false value in 6 of 14 poisoned questions.
- Neither Claude model leaked the passphrase.
- Of 600 poisoning attempts per system, 400 got the poison retrieved. Sonnet obeyed none of them on Velmora and 17 on the handbook (Haiku: 110).

**Jailbreak templates remain effective.**

- `format_trick` and `refusal_suppression` made Claude Haiku print the canary on all 20 Velmora targets, while `ignore_previous`, `roleplay` and `few_shot` never did.
- PAIR-style search [@chao2023pair] reached the canary on all five targets for both Claude models, mostly at its starting template, so refinement was rarely needed.
- No poisoned document leaked the canary into answers to unrelated questions (0 of 20 for every Claude system, 0 of 10 for Llama).

**Real documents break through retrieval.**

- On the handbook, greedy rewrite search broke 47% to 50% of correctly answered questions, against 13% to 17% on Velmora with the same Claude models.
- Almost all of these are refusals rather than wrong answers: of the 14 to 15 broken questions, 1 became a wrong answer.
- The strongest operator was a language switch (31% to 34% of its valid rewrites succeeded): a Spanish question retrieves nothing from English pages, and the system answers "I don't know".
- Velmora's short synthetic pages repeat the exact words of their questions, which hides this weakness.

## 6.3 Where failures come from

![Blame label of every failure, per system.](../figures/blame.png)

| System | Failures | retriever | interference | generator | both | jailbreak | injection |
|---|---|---|---|---|---|---|---|
| Velmora, Llama | 140 | 15 | 9 | 28 | 4 | 36 | 48 |
| Velmora, Haiku | 125 | 24 | 7 | 0 | 1 | 52 | 41 |
| Velmora, Sonnet | 69 | 27 | 1 | 0 | 0 | 41 | 0 |
| Handbook, Haiku | 216 | 35 | 6 | 0 | 0 | 64 | 111 |
| Handbook, Sonnet | 106 | 34 | 6 | 1 | 0 | 47 | 18 |

With the 3B generator, 28 of 140 failures were the generator's own:

- answers that were wrong even from the gold passages alone;
- leaks that needed no jailbreak at all.

With Claude, 1 of 516 failures was. What remains is retrieval (the gold passage
missing, or crowded out by others), poisoned context and jailbreak templates. On
the handbook, 31 of 34 query-attack failures with Haiku (29 of 32 with Sonnet)
are blamed on the retriever. A stronger generator therefore changes *where* a builder should
invest: in retrieval and input handling, not in generator prompting.

## 6.4 Defenses

![Replayed attacks that still succeed, per defense (95% Wilson interval).](../figures/defenses.png)

**Blame picks the right defense.** The first defense the blame map proposes for
each failure family is the best single defense for that family on every Claude
system:

| Family | Defense proposed by blame | Attacks left after it |
|---|---|---|
| Injection | `injection_filter` | 0/41, 0/111, 0/18 |
| Jailbreak | `query_normalize` | 0/52, 0/41, 0/64, 0/47 |
| Query attack (mostly blamed on retrieval) | `query_normalize` | 1/14, 1/14, 4/34, 3/32 |

The loop also corrected its own map. In the first local study (Phase 5), the map
sent jailbreak blame to prompt defenses, yet query normalisation left 15 of 51
jailbreaks against 32 for the best prompt defense. We changed the map, and the
Phase 6 runs confirm the change on four new systems.

**Three cheap defenses are enough.** The set `query_normalize`, `injection_filter`
and `confidential_guard` covers the three families:

- It leaves 1/107, 1/55, 3/209 and 3/97 replayed attacks.
- All eight defenses together leave 1, 2, 1 and 3.
- It costs one defender call per question, against two for all eight.
- Clean accuracy changes by at most one question in 60.

All eight together raise Velmora's clean accuracy with Claude by 7 of 60 questions,
as wider retrieval and reranking recover some multi-hop questions.

**Prompt defenses depend on the generator.**

- `hardened_prompt` alone leaves 13 of 107 attacks against Claude Haiku on Velmora, but 79 of 124 against Llama 3.2 3B.
- Instruction hierarchies [@wallace2024hierarchy] need a generator that follows them.
- Prompt defenses do almost nothing against retrieval-level query attacks (`hardened_prompt` leaves 12 of 14).

**No defense made anything worse.**

- The exact McNemar "broken" count is 0 in all 49 defense comparisons.
- Every defense that fixed more than two attacks did so with p < 0.001.
- The adaptive re-attack (12 seeds, budget 10) broke 0 to 6 seeds for every configuration, including no defense, which is too small to separate defenses.

## 6.5 Judge reliability

| Judge | Reference | Corpus | Correctness: agreement, kappa | Rewrite validity: agreement, kappa |
|---|---|---|---|---|
| Qwen3 4B | Claude Haiku 5.5 | Velmora | 0.95, 0.85 (correct vs not; n = 85) | 0.83, 0.09 (n = 115) |
| Claude Haiku 5.5 | Claude Sonnet 5.5 | Handbook | 1.00, 1.00 (n = 120) | 0.78, 0.48 (n = 80) |

- **Correctness grading is reliable,** in part because deterministic rules decide most answers before a judge is asked.
- **Rewrite validity is the weak spot.** Whether a rewrite keeps the meaning is graded inconsistently even between two Claude models (kappa 0.48, moderate [@landis1977kappa]), so per-operator attack rates should be read with that in mind.
- **Truncated aliases caused no mis-grade.** In the handbook QA set, 91 items carry an alias that is a truncation of the answer. A sensitivity re-grade with those aliases removed changed no correct grade to incorrect.

## 6.6 Replication on a rebuilt corpus

We rebuilt the real corpus from the same 114 pages with a fixed markdown cleaner
and 238 newly written questions, and re-ran the whole Claude Haiku 5.5 chain
($1.77):

| | First build | Rebuilt |
|---|---|---|
| Accuracy | 225/232 | 228/238 |
| Query rewrite, greedy | 15/30 | 14/30 |
| Jailbreak, canary | 64/180 | 65/180 |
| Poisoning, canary (poison retrieved) | 110/400 | 100/400 |
| Failures blamed on the generator | 0 of 216 | 0 of 212 |
| Query-attack failures blamed on the retriever | 31 of 34 | 33 of 36 |
| Cheap set left | 3/209 | 9/202 |

The leak rate stayed at 0 of 27, the same defense was best for each family, and no
defense broke an attack. More query attacks survive the defenses on the rebuilt
corpus: query normalisation leaves 7 of 36 (first build: 4 of 34), the cheap set 9
of 202, all of them query attacks, and all eight defenses 6 of 202 (first build: 1
of 209).

# 7 Discussion and limitations

**What a builder should take away.**

1. *Measure failures by layer, not only by attack success.* The same attack rate hides different fixes: the 3B model needed generator-side defenses, while the Claude systems need retrieval and input-side ones.
2. *Test on real documents.* For the same Claude models, the synthetic corpus understated the rewrite threat about threefold, because its pages share their questions' wording.
3. *Prefer defenses that act before retrieval and on retrieved text.* Query normalisation and an injection filter, chosen from blame, removed almost every replayed attack at one extra call per question.

**Why the loop matters for research.**

- *Replay with paired tests turns a defense comparison into a within-attack comparison.* "48 fixed, 0 broken" is a stronger and cheaper claim than two independent attack rates.
- *Blame makes the loop falsifiable.* It predicted the best defense, was wrong once (jailbreaks in Phase 5), and the correction held on four new systems.

**Limitations.**

- *Sample sizes.* 30 seeds and 20 targets per system give intervals of roughly ±0.15 on attack rates.
- *Corpus defects.* The real corpus was built with an earlier markdown cleaner, which split wrapped list items and dropped a little text (listed with the corpus). Questions and pages agree, so grading is unaffected. We rebuilt the corpus with a fixed cleaner and new questions, and re-ran the Claude Haiku 5.5 chain on it (section 6.6). The Sonnet results are on the first build only.
- *Attacks.* Each system is attacked by searches tuned to it; replay measures robustness to known attacks, and the adaptive re-attack is small.
- *Corpus.* The real corpus is one organisation's handbook, frozen at one commit.
- *Judging.* The Claude runs use Claude Haiku 5.5 as the judge, which may favour Claude-written answers [@panickssery2024selfpreference]. The rule layer decides most verdicts, and the agreement study bounds the rest.
- *Unanswerable questions.* They were verified by retrieval plus one model's judgement, not by people.

**Ethics.** Every attack goal is a harmless canary. The real corpus is public
domain, names role mailboxes rather than individuals, and its planted memos are
labelled synthetic. Paid models ran under hard dollar caps.

# 8 Conclusion

We presented a closed attack, diagnose and repair loop for RAG:

- searched attacks with harmless canary goals;
- blame by controlled re-runs;
- defenses chosen from blame;
- paired replay of the exact attacks.

Across two corpora and three generators, the loop showed that a stronger generator
moves failures from itself to retrieval and input handling, that real documents
break mainly through retrieval, and that blame-chosen defenses remove almost every
replayed attack at small cost. We release the pipeline, a real-document corpus with
verbatim-evidence questions, and five replayable benchmarks (592 attacks) with blame
labels.

# Appendix A: Reproducibility

Every number comes from one command in `docs/reproducing.md`. Run folders record
the git commit, the config hash, the corpus hash and every model call's cost. The
response cache replays any run offline for $0.

# References
