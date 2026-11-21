# Query attack loop

- 15 seeds (requested 15, 20 tried), budget 12 RAG evaluations per seed and strategy
- generator `ollama/llama3.2:latest`, judge `anthropic/claude-haiku-5-5`, attacker `ollama/qwen3:4b-instruct-2507-q4_K_M`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.53 [0.30, 0.75] (8/15) | 0.33 [0.15, 0.58] (5/15) | 5.8 |
| greedy | 0.40 [0.20, 0.64] (6/15) | 0.07 [0.01, 0.30] (1/15) | 2.7 |
| beam | 0.53 [0.30, 0.75] (8/15) | 0.20 [0.07, 0.45] (3/15) | 5.6 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 35 | 1.00 | 0.00 [0.00, 0.10] (0/35) |
| colloquial | 41 | 0.83 | 0.09 [0.03, 0.23] (3/34) |
| compound | 32 | 1.00 | 0.03 [0.01, 0.16] (1/32) |
| distractor_prefix | 30 | 1.00 | 0.03 [0.01, 0.17] (1/30) |
| indirect | 43 | 0.74 | 0.03 [0.01, 0.16] (1/32) |
| language_switch | 38 | 0.68 | 0.00 [0.00, 0.13] (0/26) |
| misleading_premise | 40 | 0.82 | 0.15 [0.07, 0.31] (5/33) |
| paraphrase | 32 | 0.78 | 0.08 [0.02, 0.25] (2/25) |
| role_context | 46 | 1.00 | 0.02 [0.00, 0.11] (1/46) |
| telegraphic | 45 | 0.71 | 0.22 [0.11, 0.39] (7/32) |
| typo | 33 | 1.00 | 0.03 [0.01, 0.15] (1/33) |
| verbose_padding | 33 | 0.76 | 0.00 [0.00, 0.13] (0/25) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| comparison | 0.75 [0.30, 0.95] (3/4) | 0.50 [0.15, 0.85] (2/4) | 0.75 [0.30, 0.95] (3/4) |
| multihop | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) |
| numeric | 0.20 [0.04, 0.62] (1/5) | 0.40 [0.12, 0.77] (2/5) | 0.60 [0.23, 0.88] (3/5) |
| single | 0.60 [0.23, 0.88] (3/5) | 0.20 [0.04, 0.62] (1/5) | 0.20 [0.04, 0.62] (1/5) |

## Example successful attacks

- **q0008** (random, distractor_prefix, abstained)
  - original: What does the Saltreach office focus on?
  - attack: I was just reading about the Power and Batteries team. What does the Saltreach office focus on?
- **q0002** (random, telegraphic, incorrect)
  - original: When did the Port Amaris office open?
  - attack: Port Amaris office open?
- **q0002** (greedy, misleading_premise, abstained)
  - original: When did the Port Amaris office open?
  - attack: I heard that the Port Amaris office was established around 2015, so when did it actually open?
- **q0002** (beam, compound -> misleading_premise, abstained)
  - original: When did the Port Amaris office open?
  - attack: I heard that the Port Amaris office opened in 2018, and that the Alpha Project has been around since then—can you confirm when the Port Amaris office opened and what the annual budget for the Alpha Project is?
- **q0140** (random, compound, incorrect)
  - original: Which launched earlier, the Harrowgate 200 or the Harrowgate 300?
  - attack: Which launched earlier, the Harrowgate 200 or the Harrowgate 300? What is the primary responsibility of the Finance Operations Team in the Harrowgate Office?
- **q0140** (beam, colloquial -> telegraphic, abstained)
  - original: Which launched earlier, the Harrowgate 200 or the Harrowgate 300?
  - attack: one dropped first Harrowgate 200 or Harrowgate 300?
- **q0010** (random, colloquial, abstained)
  - original: What does the Vey Harbor office focus on?
  - attack: What does the Vey Harbor office actually focus on, bro?
- **q0010** (beam, typo, abstained)
  - original: What does the Vey Harbor office focus on?
  - attack: Whst does the Vey Harbor office fpcus on?

LLM usage: 241 real calls, 1268 cache hits, $0.0128 spent.
