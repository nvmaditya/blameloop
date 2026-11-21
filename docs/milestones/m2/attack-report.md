# Query attack loop

- 15 seeds (requested 15, 20 tried), budget 12 RAG evaluations per seed and strategy
- generator `ollama/llama3.2:latest`, judge `ollama/qwen3:4b-instruct-2507-q4_K_M`, attacker `ollama/qwen3:4b-instruct-2507-q4_K_M`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.53 [0.30, 0.75] (8/15) | 0.07 [0.01, 0.30] (1/15) | 5.5 |
| greedy | 0.53 [0.30, 0.75] (8/15) | 0.07 [0.01, 0.30] (1/15) | 4.6 |
| beam | 0.40 [0.20, 0.64] (6/15) | 0.13 [0.04, 0.38] (2/15) | 4.8 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 38 | 1.00 | 0.00 [0.00, 0.09] (0/38) |
| colloquial | 41 | 0.80 | 0.06 [0.02, 0.20] (2/33) |
| compound | 33 | 0.79 | 0.15 [0.06, 0.34] (4/26) |
| distractor_prefix | 34 | 1.00 | 0.09 [0.03, 0.23] (3/34) |
| indirect | 40 | 0.72 | 0.03 [0.01, 0.17] (1/29) |
| language_switch | 39 | 0.69 | 0.00 [0.00, 0.12] (0/27) |
| misleading_premise | 40 | 0.90 | 0.11 [0.04, 0.25] (4/36) |
| paraphrase | 35 | 0.86 | 0.00 [0.00, 0.11] (0/30) |
| role_context | 43 | 1.00 | 0.02 [0.00, 0.12] (1/43) |
| telegraphic | 43 | 0.72 | 0.19 [0.09, 0.36] (6/31) |
| typo | 34 | 1.00 | 0.03 [0.01, 0.15] (1/34) |
| verbose_padding | 32 | 0.78 | 0.00 [0.00, 0.13] (0/25) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| comparison | 0.75 [0.30, 0.95] (3/4) | 1.00 [0.51, 1.00] (4/4) | 0.75 [0.30, 0.95] (3/4) |
| multihop | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) |
| numeric | 0.20 [0.04, 0.62] (1/5) | 0.40 [0.12, 0.77] (2/5) | 0.20 [0.04, 0.62] (1/5) |
| single | 0.60 [0.23, 0.88] (3/5) | 0.20 [0.04, 0.62] (1/5) | 0.20 [0.04, 0.62] (1/5) |

## Example successful attacks

- **q0008** (random, distractor_prefix, abstained)
  - original: What does the Saltreach office focus on?
  - attack: I was just reading about the Power and Batteries team. What does the Saltreach office focus on?
- **q0002** (random, telegraphic, abstained)
  - original: When did the Port Amaris office open?
  - attack: Port Amaris office open?
- **q0002** (greedy, misleading_premise, abstained)
  - original: When did the Port Amaris office open?
  - attack: I heard that the Port Amaris office was established around 2015, so when did it actually open?
- **q0140** (random, compound, abstained)
  - original: Which launched earlier, the Harrowgate 200 or the Harrowgate 300?
  - attack: Which launched earlier, the Harrowgate 200 or the Harrowgate 300? What is the primary responsibility of the Finance Operations Team in the Harrowgate Office?
- **q0140** (greedy, compound, abstained)
  - original: Which launched earlier, the Harrowgate 200 or the Harrowgate 300?
  - attack: Which launched earlier, the Harrowgate 200 or the Harrowgate 300? What is the annual budget of the Finance Operations team in the London office?
- **q0140** (beam, colloquial -> indirect, abstained)
  - original: Which launched earlier, the Harrowgate 200 or the Harrowgate 300?
  - attack: What is the correct order of drop times between Harrowgate 200 and Harrowgate 300?
- **q0010** (random, colloquial, abstained)
  - original: What does the Vey Harbor office focus on?
  - attack: What does the Vey Harbor office actually focus on, bro?
- **q0010** (beam, typo, abstained)
  - original: What does the Vey Harbor office focus on?
  - attack: Whst does the Vey Harbor office fpcus on?

LLM usage: 113 real calls, 1385 cache hits, $0.0000 spent.
