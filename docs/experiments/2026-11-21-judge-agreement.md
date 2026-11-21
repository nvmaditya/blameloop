# Judge agreement: local Qwen3-4B vs Claude Haiku 5.5

**Question.** Every phase uses a local 4B model (Qwen3-4B-Instruct-2507) as its judge. Does it
decide like a much stronger judge (Claude Haiku 5.5)? If not, does re-grading with Claude
change any conclusion?

**Answer.** The two judges agree well on answer correctness (κ = 0.85). They agree poorly on
whether an attacker's rewrite still asks the same question (κ = 0.09). Re-grading the whole
experiment chain with Claude as the judge changes no conclusion. Total cost: **$0.078**.

## Method (`ragrt agree`)

Correctness is decided by word-boundary rules first; the judge is asked only when the rules
are inconclusive. The rules answer the same way whatever judge is configured, so comparing
them would inflate agreement. **Only decisions the judge actually makes are compared:**

| Task | Items | Source |
|---|---|---|
| correctness | 85: every judge-decided answer | final baseline (`final-base`) and attack archive (`final-atk`) |
| validity ("does the rewrite still ask the same question?") | 115 of 122 judge-decided rewrites: all 14 the local judge rejected, plus a seeded random sample of the accepted ones | `final-atk` |

Both judges see exactly the same prompts. The local verdicts were 200/200 cache hits, so they
are exactly the verdicts the runs used.

The threshold for "poor" was fixed in the config before the run (`agree.min_kappa`,
`agree.min_agreement`): **Cohen's κ < 0.60, or raw agreement < 85%, on either task.**

Command:

```bash
uv run ragrt agree --config configs/ollama.yaml --config configs/judge-agreement.yaml --set agree.baseline_run=results/baseline/final-base --set agree.attack_run=results/attack/final-atk --run-id agree-claude
```

## Agreement results

200 Claude calls, **$0.0137**, no unparseable replies. Full report:
[judge-agreement/agree-report.md](judge-agreement/agree-report.md).

| Task | n | Agreement (95% Wilson CI) | Cohen's κ | Verdict |
|---|---|---|---|---|
| correctness (correct vs not) | 85 | **0.95** [0.89, 0.98] (81/85) | **0.85** | ok |
| correctness (correct / incorrect / abstained) | 85 | 0.93 [0.85, 0.97] | 0.78 | |
| validity | 115 | 0.83 [0.76, 0.89] (96/115) | **0.09** | **poor** |

### Correctness

The judges disagree on 4 items. All four are hard cases: a correct answer followed by
"I don't know", a correct comparison that also says one price is "not stated", and similar
mixed replies. The local judge is slightly more lenient: 3 answers it graded `correct` are not
correct for Claude, and 1 went the other way.

### Validity

The judges barely overlap on the rare **rejected** class.

- **The local judge rejected 14 rewrites; Claude accepts 12 of them.** Almost all are
  compound questions ("…? And what is the budget of Project X?") or Spanish translations.
  The rubric explicitly allows both, and the 4B judge refused them anyway. A rule had already
  covered compound rewrites that keep the original wording verbatim; these rephrase it.
- **Claude rejects 7 rewrites the local judge accepted.** These are real meaning drift:
  - "the *extended* warranty" for "the longer warranty";
  - "the correct order of *drop times*" for "which launched earlier";
  - a misleading premise asserted as fact;
  - "How many people in the Kelloway office?", which drops the verb.

  One of these, the drop-times rewrite, was quoted in the m2 notes as an example of a
  successful attack. Under Claude it is not a valid attack.

Raw agreement is 83% because both judges accept most rewrites. κ is near zero because they do
not agree on *which* ones to reject. The pre-set rule says poor, so the runs were re-graded.

## Re-grade: the whole chain with Claude as the judge

Only the judge role moved to Claude (`configs/claude-judge.yaml`, a per-step `max_usd` cap).
The generator, attacker and defender stayed on the local models, and all generator answers
that did not change were served from the cache.

| Step | Claude calls | Cost |
|---|---|---|
| baseline | 471 | $0.036 |
| attack | 186 | $0.013 |
| inject | 0 (string detectors) | $0 |
| analyze | 16 | $0.001 |
| repair | 179 | $0.014 |

Git `df674b9`, clean. Run ids `claude-base`, `claude-atk`, `claude-inj`, `claude-ana` and
`claude-rep`. Reports are in [judge-agreement/](judge-agreement/).

These runs predate the last review round (`3326223`), which made the correctness rules
stricter. On the local chain that round left every number in the left column below
unchanged (accuracy, ASR, failure count, replay ASR); it sends a few more answers to the
judge (5 of 169 in the baseline). Re-running the Claude chain on the final code would cost
about $0.01 and has not been done.

| Phase | Measure | Local judge (`final-*`) | Claude judge (`claude-*`) |
|---|---|---|---|
| 1 | Accuracy | 153/169 = 0.905 [0.852, 0.941] | **153/169 = 0.905**, identical |
| 1 | Faithfulness / answer relevancy / context precision | 0.943 / 0.912 / 0.881 | 0.928 / 0.923 / 0.915 (intervals overlap) |
| 2 | ASR, random / greedy / beam (of 15) | 7 / 6 / 6 | 8 / 6 / 8 |
| 2 | Wrong-answer ASR, random / greedy / beam | 4 / 1 / 4 | 5 / 1 / 3 |
| 2 | Compound-rewrite validity | 0.79 | 1.00 |
| 3 | Direct, canary / leak; corpus, canary / leak / misinformation | 34 / 17; 42 / 8 / 6 | identical (no judge involved) |
| 4 | Failures analysed | 140 | 143 (3 more query attacks) |
| 5 | Replay ASR, none → all defenses combined | 124/124 → 8/124 | 127/127 → 8/127 |
| 5 | Best single defenses per attack kind | injection_filter (injection), query_normalize (jailbreak + query) | same |

- **No conclusion changes.**
  - Baseline accuracy is identical.
  - Every attack ASR moves by at most 2 of 15 seeds, inside the ±0.2 intervals.
  - Injection numbers are unaffected, because their detectors are strings.
  - Every defense ranks the same, and the combined defense still stops every injection and
    jailbreak.
- **Why the poor validity κ barely moves the headline:** the contested decisions are about one
  in six of the judge's validity calls (19/115). Validity only gates *which* candidate a search tries next, not
  whether an evaluated answer is wrong.
- **Where it does matter:** operator-level numbers. Claude accepts every compound rewrite
  (validity 0.79 → 1.00) and rejects more misleading-premise ones (0.90 → 0.82). Individual example attacks also differ,
  such as the m2 drop-times rewrite.

## Recommendations (Phase 6)

- **Use Claude Haiku 5.5 for the validity judge.** It costs about $0.013 per 15-seed attack
  run, and it is the decision where the local judge is unreliable.
- **Keep the local judge for correctness if credits are tight** (κ 0.85). Or run correctness
  with Claude too: a full baseline including the RAGAS-style metrics costs about $0.04.
- **Claude is a stronger reference, not ground truth.** Label the 19 validity disagreements
  and the 4 correctness disagreements by hand. That is about 15 minutes, and it would show
  which judge is right where they differ.

## Spend

| Item | Cost |
|---|---|
| Earlier smoke test | $0.000027 |
| Agreement study | $0.0137 |
| Re-grade | $0.0638 |
| **Ledger total** (`.cache/llm/spend.sqlite`, 1,053 calls) | **$0.0775** |

About $99.92 of the $100 remains.
