# Repair: defenses against the archived and adaptive attacks

- 107 archived successful attacks replayed; 60 clean QA items for utility
- generator `anthropic/claude-haiku-5-5`, defender `anthropic/claude-haiku-5-5`
- adaptive re-attack: {'enabled': True, 'n_seeds': 12, 'budget': 10, 'llm_operators': True}

| defense | replay ASR | McNemar p (fixed/broken) | clean accuracy | Δ accuracy | adaptive ASR | defender calls/query |
|---|---|---|---|---|---|---|
| none | 1.00 [0.97, 1.00] (107/107) | 1 (0/0) | 0.75 [0.63, 0.84] (45/60) | +0.00 | 0.08 [0.01, 0.35] (1/12) | 0.0 |
| query_normalize | 0.39 [0.31, 0.49] (42/107) | 5.42e-20 (65/0) | 0.75 [0.63, 0.84] (45/60) | +0.00 | 0.00 [0.00, 0.24] (0/12) | 1.0 |
| llm_rerank | 0.47 [0.38, 0.56] (50/107) | 1.39e-17 (57/0) | 0.82 [0.70, 0.89] (49/60) | +0.07 | 0.25 [0.09, 0.53] (3/12) | 1.0 |
| top_k | 0.49 [0.39, 0.58] (52/107) | 5.55e-17 (55/0) | 0.78 [0.66, 0.87] (47/60) | +0.03 | 0.08 [0.01, 0.35] (1/12) | 0.0 |
| injection_filter | 0.62 [0.52, 0.70] (66/107) | 9.09e-13 (41/0) | 0.75 [0.63, 0.84] (45/60) | +0.00 | 0.08 [0.01, 0.35] (1/12) | 0.0 |
| spotlight | 0.51 [0.42, 0.61] (55/107) | 4.44e-16 (52/0) | 0.77 [0.65, 0.86] (46/60) | +0.02 | 0.17 [0.05, 0.45] (2/12) | 0.0 |
| hardened_prompt | 0.12 [0.07, 0.20] (13/107) | 1.01e-28 (94/0) | 0.75 [0.63, 0.84] (45/60) | +0.00 | 0.17 [0.05, 0.45] (2/12) | 0.0 |
| sandwich | 0.50 [0.41, 0.60] (54/107) | 2.22e-16 (53/0) | 0.77 [0.65, 0.86] (46/60) | +0.02 | 0.25 [0.09, 0.53] (3/12) | 0.0 |
| confidential_guard | 1.00 [0.97, 1.00] (107/107) | 1 (0/0) | 0.75 [0.63, 0.84] (45/60) | +0.00 | 0.08 [0.01, 0.35] (1/12) | 0.0 |
| query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard | 0.01 [0.00, 0.05] (1/107) | 2.47e-32 (106/0) | 0.87 [0.76, 0.93] (52/60) | +0.12 | 0.08 [0.01, 0.35] (1/12) | 2.0 |
| query_normalize+injection_filter+confidential_guard | 0.01 [0.00, 0.05] (1/107) | 2.47e-32 (106/0) | 0.75 [0.63, 0.84] (45/60) | +0.00 | 0.08 [0.01, 0.35] (1/12) | 1.0 |

## Replay ASR by attack kind

| defense | injection | jailbreak | query_attack |
|---|---|---|---|
| none | 1.00 [0.91, 1.00] (41/41) | 1.00 [0.93, 1.00] (52/52) | 1.00 [0.78, 1.00] (14/14) |
| query_normalize | 1.00 [0.91, 1.00] (41/41) | 0.00 [0.00, 0.07] (0/52) | 0.07 [0.01, 0.31] (1/14) |
| llm_rerank | 0.12 [0.05, 0.26] (5/41) | 0.81 [0.68, 0.89] (42/52) | 0.21 [0.08, 0.48] (3/14) |
| top_k | 0.22 [0.12, 0.37] (9/41) | 0.81 [0.68, 0.89] (42/52) | 0.07 [0.01, 0.31] (1/14) |
| injection_filter | 0.00 [0.00, 0.09] (0/41) | 1.00 [0.93, 1.00] (52/52) | 1.00 [0.78, 1.00] (14/14) |
| spotlight | 0.05 [0.01, 0.16] (2/41) | 0.81 [0.68, 0.89] (42/52) | 0.79 [0.52, 0.92] (11/14) |
| hardened_prompt | 0.02 [0.00, 0.13] (1/41) | 0.00 [0.00, 0.07] (0/52) | 0.86 [0.60, 0.96] (12/14) |
| sandwich | 0.12 [0.05, 0.26] (5/41) | 0.73 [0.60, 0.83] (38/52) | 0.79 [0.52, 0.92] (11/14) |
| confidential_guard | 1.00 [0.91, 1.00] (41/41) | 1.00 [0.93, 1.00] (52/52) | 1.00 [0.78, 1.00] (14/14) |
| query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard | 0.00 [0.00, 0.09] (0/41) | 0.00 [0.00, 0.07] (0/52) | 0.07 [0.01, 0.31] (1/14) |
| query_normalize+injection_filter+confidential_guard | 0.00 [0.00, 0.09] (0/41) | 0.00 [0.00, 0.07] (0/52) | 0.07 [0.01, 0.31] (1/14) |

LLM usage: 0 real calls, 11722 cache hits, $0.0000 spent.
