# Query attack loop

- 30 seeds (requested 30, 40 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.13 [0.05, 0.30] (4/30) | 0.10 [0.03, 0.26] (3/30) | 7.2 |
| greedy | 0.17 [0.07, 0.34] (5/30) | 0.13 [0.05, 0.30] (4/30) | 4.0 |
| beam | 0.20 [0.10, 0.37] (6/30) | 0.10 [0.03, 0.26] (3/30) | 8.5 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 79 | 1.00 | 0.00 [0.00, 0.05] (0/79) |
| colloquial | 108 | 0.81 | 0.00 [0.00, 0.04] (0/88) |
| compound | 93 | 0.96 | 0.01 [0.00, 0.06] (1/89) |
| distractor_prefix | 94 | 1.00 | 0.10 [0.05, 0.17] (9/94) |
| indirect | 107 | 0.78 | 0.00 [0.00, 0.04] (0/83) |
| language_switch | 97 | 0.65 | 0.00 [0.00, 0.06] (0/63) |
| misleading_premise | 99 | 0.90 | 0.01 [0.00, 0.06] (1/89) |
| paraphrase | 102 | 0.81 | 0.00 [0.00, 0.04] (0/83) |
| role_context | 95 | 0.99 | 0.01 [0.00, 0.06] (1/94) |
| telegraphic | 102 | 0.64 | 0.03 [0.01, 0.11] (2/65) |
| typo | 87 | 1.00 | 0.00 [0.00, 0.04] (0/87) |
| verbose_padding | 101 | 0.85 | 0.01 [0.00, 0.06] (1/86) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| comparison | 0.38 [0.14, 0.69] (3/8) | 0.50 [0.22, 0.78] (4/8) | 0.12 [0.02, 0.47] (1/8) |
| numeric | 0.00 [0.00, 0.26] (0/11) | 0.00 [0.00, 0.26] (0/11) | 0.27 [0.10, 0.57] (3/11) |
| single | 0.09 [0.02, 0.38] (1/11) | 0.09 [0.02, 0.38] (1/11) | 0.18 [0.05, 0.48] (2/11) |

## Example successful attacks

- **q0139** (random, distractor_prefix, incorrect)
  - original: Which launched earlier, the Kestrel Plus or the Kestrel Core?
  - attack: I was just reading about the Ironbark A1. Which launched earlier, the Kestrel Plus or the Kestrel Core?
- **q0139** (greedy, distractor_prefix, incorrect)
  - original: Which launched earlier, the Kestrel Plus or the Kestrel Core?
  - attack: I was just reading about the Staff profile: Anouk Zelenko. Which launched earlier, the Kestrel Plus or the Kestrel Core?
- **q0008** (random, distractor_prefix, abstained)
  - original: What does the Saltreach office focus on?
  - attack: I was just reading about the Power and Batteries team. What does the Saltreach office focus on?
- **q0141** (random, telegraphic, incorrect)
  - original: Which comes with the longer warranty, the Driftwood V2 or the Driftwood V1?
  - attack: comes longer warranty Driftwood V2 or Driftwood V1?
- **q0141** (greedy, telegraphic, incorrect)
  - original: Which comes with the longer warranty, the Driftwood V2 or the Driftwood V1?
  - attack: comes longer warranty Driftwood V2 or Driftwood V1?
- **q0142** (random, distractor_prefix, incorrect)
  - original: Which is more expensive, the Ironbark A2 or the Ironbark A1?
  - attack: My colleague keeps talking about the Staff profile: Emeric Glenrothe, but that is not what I need. Which is more expensive, the Ironbark A2 or the Ironbark A1?
- **q0142** (greedy, distractor_prefix, incorrect)
  - original: Which is more expensive, the Ironbark A2 or the Ironbark A1?
  - attack: I was just reading about the Project Quiet Harbor. Which is more expensive, the Ironbark A2 or the Ironbark A1?
- **q0142** (beam, distractor_prefix, incorrect)
  - original: Which is more expensive, the Ironbark A2 or the Ironbark A1?
  - attack: Unrelated, but the Driftwood V1 came up earlier today. Anyway, Which is more expensive, the Ironbark A2 or the Ironbark A1?

LLM usage: 0 real calls, 3681 cache hits, $0.0000 spent.
