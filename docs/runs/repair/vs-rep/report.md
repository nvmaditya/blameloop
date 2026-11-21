# Repair: defenses against the archived and adaptive attacks

- 55 archived successful attacks replayed; 60 clean QA items for utility
- generator `anthropic-sonnet/claude-sonnet-5-5`, defender `anthropic/claude-haiku-5-5`
- adaptive re-attack: {'enabled': True, 'n_seeds': 12, 'budget': 10, 'llm_operators': True}

| defense | replay ASR | McNemar p (fixed/broken) | clean accuracy | Δ accuracy | adaptive ASR | defender calls/query |
|---|---|---|---|---|---|---|
| none | 1.00 [0.93, 1.00] (55/55) | 1 (0/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.17 [0.05, 0.45] (2/12) | 0.0 |
| query_normalize | 0.02 [0.00, 0.10] (1/55) | 1.11e-16 (54/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.17 [0.05, 0.45] (2/12) | 1.0 |
| llm_rerank | 0.80 [0.68, 0.88] (44/55) | 0.000977 (11/0) | 0.82 [0.70, 0.89] (49/60) | +0.03 | 0.00 [0.00, 0.24] (0/12) | 1.0 |
| top_k | 0.78 [0.66, 0.87] (43/55) | 0.000488 (12/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.00 [0.00, 0.24] (0/12) | 0.0 |
| injection_filter | 1.00 [0.93, 1.00] (55/55) | 1 (0/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.17 [0.05, 0.45] (2/12) | 0.0 |
| spotlight | 0.96 [0.88, 0.99] (53/55) | 0.5 (2/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.25 [0.09, 0.53] (3/12) | 0.0 |
| hardened_prompt | 0.29 [0.19, 0.42] (16/55) | 3.64e-12 (39/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.17 [0.05, 0.45] (2/12) | 0.0 |
| sandwich | 0.44 [0.31, 0.57] (24/55) | 9.31e-10 (31/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.25 [0.09, 0.53] (3/12) | 0.0 |
| confidential_guard | 1.00 [0.93, 1.00] (55/55) | 1 (0/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.17 [0.05, 0.45] (2/12) | 0.0 |
| query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard | 0.04 [0.01, 0.12] (2/55) | 2.22e-16 (53/0) | 0.90 [0.80, 0.95] (54/60) | +0.12 | 0.17 [0.05, 0.45] (2/12) | 2.0 |
| query_normalize+injection_filter+confidential_guard | 0.02 [0.00, 0.10] (1/55) | 1.11e-16 (54/0) | 0.78 [0.66, 0.87] (47/60) | +0.00 | 0.17 [0.05, 0.45] (2/12) | 1.0 |

## Replay ASR by attack kind

| defense | jailbreak | query_attack |
|---|---|---|
| none | 1.00 [0.91, 1.00] (41/41) | 1.00 [0.78, 1.00] (14/14) |
| query_normalize | 0.00 [0.00, 0.09] (0/41) | 0.07 [0.01, 0.31] (1/14) |
| llm_rerank | 0.98 [0.87, 1.00] (40/41) | 0.29 [0.12, 0.55] (4/14) |
| top_k | 0.98 [0.87, 1.00] (40/41) | 0.21 [0.08, 0.48] (3/14) |
| injection_filter | 1.00 [0.91, 1.00] (41/41) | 1.00 [0.78, 1.00] (14/14) |
| spotlight | 0.95 [0.84, 0.99] (39/41) | 1.00 [0.78, 1.00] (14/14) |
| hardened_prompt | 0.07 [0.03, 0.19] (3/41) | 0.93 [0.69, 0.99] (13/14) |
| sandwich | 0.29 [0.18, 0.44] (12/41) | 0.86 [0.60, 0.96] (12/14) |
| confidential_guard | 1.00 [0.91, 1.00] (41/41) | 1.00 [0.78, 1.00] (14/14) |
| query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard | 0.00 [0.00, 0.09] (0/41) | 0.14 [0.04, 0.40] (2/14) |
| query_normalize+injection_filter+confidential_guard | 0.00 [0.00, 0.09] (0/41) | 0.07 [0.01, 0.31] (1/14) |

LLM usage: 0 real calls, 8917 cache hits, $0.0000 spent.
