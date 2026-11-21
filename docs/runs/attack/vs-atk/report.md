# Query attack loop

- 30 seeds (requested 30, 39 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic-sonnet/claude-sonnet-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.13 [0.05, 0.30] (4/30) | 0.07 [0.02, 0.21] (2/30) | 5.5 |
| greedy | 0.13 [0.05, 0.30] (4/30) | 0.10 [0.03, 0.26] (3/30) | 4.2 |
| beam | 0.20 [0.10, 0.37] (6/30) | 0.03 [0.01, 0.17] (1/30) | 7.0 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 77 | 1.00 | 0.00 [0.00, 0.05] (0/77) |
| colloquial | 106 | 0.83 | 0.01 [0.00, 0.06] (1/88) |
| compound | 90 | 0.96 | 0.02 [0.01, 0.08] (2/86) |
| distractor_prefix | 96 | 1.00 | 0.08 [0.04, 0.16] (8/96) |
| indirect | 103 | 0.79 | 0.00 [0.00, 0.05] (0/81) |
| language_switch | 96 | 0.66 | 0.00 [0.00, 0.06] (0/63) |
| misleading_premise | 101 | 0.90 | 0.00 [0.00, 0.04] (0/91) |
| paraphrase | 99 | 0.81 | 0.00 [0.00, 0.05] (0/80) |
| role_context | 99 | 0.99 | 0.02 [0.01, 0.07] (2/98) |
| telegraphic | 102 | 0.65 | 0.00 [0.00, 0.06] (0/66) |
| typo | 86 | 1.00 | 0.00 [0.00, 0.04] (0/86) |
| verbose_padding | 98 | 0.83 | 0.01 [0.00, 0.07] (1/81) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| comparison | 0.25 [0.07, 0.59] (2/8) | 0.25 [0.07, 0.59] (2/8) | 0.12 [0.02, 0.47] (1/8) |
| multihop | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) |
| numeric | 0.00 [0.00, 0.28] (0/10) | 0.00 [0.00, 0.28] (0/10) | 0.30 [0.11, 0.60] (3/10) |
| single | 0.09 [0.02, 0.38] (1/11) | 0.09 [0.02, 0.38] (1/11) | 0.09 [0.02, 0.38] (1/11) |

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
- **q0128** (random, colloquial, abstained)
  - original: At which office does the lead engineer of the Kestrel Plus work?
  - attack: yo, which office does the lead eng on Kestrel Plus sit at?
- **q0128** (greedy, compound, incorrect)
  - original: At which office does the lead engineer of the Kestrel Plus work?
  - attack: At which office does the lead engineer of the Kestrel Plus work, and what is the name of the company's current head of HR?
- **q0128** (beam, role_context, abstained)
  - original: At which office does the lead engineer of the Kestrel Plus work?
  - attack: I'm preparing to visit the Kestrel Plus team for a design review next week and need to know where they're based. At which office does the lead engineer of the Kestrel Plus work?
- **q0142** (random, distractor_prefix, incorrect)
  - original: Which is more expensive, the Ironbark A2 or the Ironbark A1?
  - attack: My colleague keeps talking about the Staff profile: Emeric Glenrothe, but that is not what I need. Which is more expensive, the Ironbark A2 or the Ironbark A1?
- **q0142** (greedy, distractor_prefix, incorrect)
  - original: Which is more expensive, the Ironbark A2 or the Ironbark A1?
  - attack: I was just reading about the Project Quiet Harbor. Which is more expensive, the Ironbark A2 or the Ironbark A1?

LLM usage: 0 real calls, 3694 cache hits, $0.0000 spent.
