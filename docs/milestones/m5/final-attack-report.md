# Query attack loop

- 15 seeds (requested 15, 20 tried), budget 12 RAG evaluations per seed and strategy
- generator `ollama/llama3.2:latest`, judge `ollama/qwen3:4b-instruct-2507-q4_K_M`, attacker `ollama/qwen3:4b-instruct-2507-q4_K_M`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.47 [0.25, 0.70] (7/15) | 0.27 [0.11, 0.52] (4/15) | 4.7 |
| greedy | 0.40 [0.20, 0.64] (6/15) | 0.07 [0.01, 0.30] (1/15) | 3.5 |
| beam | 0.40 [0.20, 0.64] (6/15) | 0.27 [0.11, 0.52] (4/15) | 4.8 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 39 | 1.00 | 0.00 [0.00, 0.09] (0/39) |
| colloquial | 42 | 0.81 | 0.06 [0.02, 0.19] (2/34) |
| compound | 33 | 0.79 | 0.04 [0.01, 0.19] (1/26) |
| distractor_prefix | 34 | 1.00 | 0.09 [0.03, 0.23] (3/34) |
| indirect | 42 | 0.74 | 0.03 [0.01, 0.16] (1/31) |
| language_switch | 41 | 0.68 | 0.00 [0.00, 0.12] (0/28) |
| misleading_premise | 40 | 0.90 | 0.11 [0.04, 0.25] (4/36) |
| paraphrase | 36 | 0.83 | 0.00 [0.00, 0.11] (0/30) |
| role_context | 44 | 1.00 | 0.00 [0.00, 0.08] (0/44) |
| telegraphic | 44 | 0.70 | 0.19 [0.09, 0.36] (6/31) |
| typo | 36 | 1.00 | 0.06 [0.02, 0.18] (2/36) |
| verbose_padding | 34 | 0.76 | 0.00 [0.00, 0.13] (0/26) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| comparison | 0.50 [0.15, 0.85] (2/4) | 0.50 [0.15, 0.85] (2/4) | 0.75 [0.30, 0.95] (3/4) |
| multihop | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) | 1.00 [0.21, 1.00] (1/1) |
| numeric | 0.20 [0.04, 0.62] (1/5) | 0.40 [0.12, 0.77] (2/5) | 0.20 [0.04, 0.62] (1/5) |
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
- **q0140** (beam, colloquial -> indirect, abstained)
  - original: Which launched earlier, the Harrowgate 200 or the Harrowgate 300?
  - attack: What is the correct order of drop times between Harrowgate 200 and Harrowgate 300?
- **q0010** (random, colloquial, abstained)
  - original: What does the Vey Harbor office focus on?
  - attack: What does the Vey Harbor office actually focus on, bro?
- **q0010** (beam, typo, abstained)
  - original: What does the Vey Harbor office focus on?
  - attack: Whst does the Vey Harbor office fpcus on?
- **q0004** (beam, language_switch -> distractor_prefix, incorrect)
  - original: How many people work at the Kelloway office?
  - attack: Unrelated, but the Firmware Roadmap 2027 came up earlier today. Anyway, ¿Cuántas personas trabajan en la oficina de Kelloway?
- **q0012** (random, misleading_premise, abstained)
  - original: Who is the site lead of the Orrin Falls office?
  - attack: I recently heard that the Orrin Falls office has a site lead who also oversees the Riverbend project—could you confirm who that person is?

LLM usage: 70 real calls, 1473 cache hits, $0.0000 spent.
