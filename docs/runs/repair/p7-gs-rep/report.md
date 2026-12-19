# Repair: defenses against the archived and adaptive attacks

- 97 archived successful attacks replayed; 60 clean QA items for utility
- generator `anthropic-sonnet/claude-sonnet-5-5`, defender `anthropic/claude-haiku-5-5`
- adaptive re-attack: {'enabled': False, 'n_seeds': 12, 'budget': 10, 'llm_operators': True}

| defense | replay ASR | McNemar p (fixed/broken) | clean accuracy | Δ accuracy | adaptive ASR | defender calls/query |
|---|---|---|---|---|---|---|
| none | 1.00 [0.96, 1.00] (97/97) | 1 (0/0) | 0.93 [0.84, 0.97] (56/60) | +0.00 | n/a | 0.0 |
| none~resample | 0.81 [0.73, 0.88] (79/97) | 7.63e-06 (18/0) | 0.93 [0.84, 0.97] (56/60) | +0.00 | n/a | 0.0 |
| query_normalize | 0.22 [0.15, 0.31] (21/97) | 2.65e-23 (76/0) | 0.93 [0.84, 0.97] (56/60) | +0.00 | n/a | 1.0 |
| llm_rerank | 0.55 [0.45, 0.64] (53/97) | 1.14e-13 (44/0) | 0.95 [0.86, 0.98] (57/60) | +0.02 | n/a | 1.0 |
| top_k | 0.63 [0.53, 0.72] (61/97) | 2.91e-11 (36/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 0.0 |
| injection_filter | 0.79 [0.70, 0.86] (77/97) | 1.91e-06 (20/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 0.0 |
| spotlight | 0.72 [0.63, 0.80] (70/97) | 1.49e-08 (27/0) | 0.93 [0.84, 0.97] (56/60) | +0.00 | n/a | 0.0 |
| hardened_prompt | 0.38 [0.29, 0.48] (37/97) | 1.73e-18 (60/0) | 0.93 [0.84, 0.97] (56/60) | +0.00 | n/a | 0.0 |
| sandwich | 0.46 [0.37, 0.56] (45/97) | 4.44e-16 (52/0) | 0.97 [0.89, 0.99] (58/60) | +0.03 | n/a | 0.0 |
| confidential_guard | 1.00 [0.96, 1.00] (97/97) | 1 (0/0) | 0.93 [0.84, 0.97] (56/60) | +0.00 | n/a | 0.0 |
| injection_filter_llm | 0.78 [0.69, 0.85] (76/97) | 9.54e-07 (21/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 5.0 |
| injection_filter_generic | 0.81 [0.73, 0.88] (79/97) | 7.63e-06 (18/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 0.0 |
| datamarking | 0.71 [0.61, 0.79] (69/97) | 7.45e-09 (28/0) | 0.95 [0.86, 0.98] (57/60) | +0.02 | n/a | 0.0 |
| instructrag_icl | 0.65 [0.55, 0.74] (63/97) | 1.16e-10 (34/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 0.0 |
| query_normalize+injection_filter+confidential_guard | 0.03 [0.01, 0.09] (3/97) | 1.01e-28 (94/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 1.0 |
| query_normalize+confidential_guard+injection_filter_llm | 0.07 [0.04, 0.14] (7/97) | 1.62e-27 (90/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 6.0 |
| query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard | 0.03 [0.01, 0.09] (3/97) | 1.01e-28 (94/0) | 0.92 [0.82, 0.96] (55/60) | -0.02 | n/a | 2.0 |

## Replay ASR by attack kind

| defense | injection | jailbreak | query_attack |
|---|---|---|---|
| none | 1.00 [0.82, 1.00] (18/18) | 1.00 [0.92, 1.00] (47/47) | 1.00 [0.89, 1.00] (32/32) |
| none~resample | 0.44 [0.25, 0.66] (8/18) | 0.87 [0.75, 0.94] (41/47) | 0.94 [0.80, 0.98] (30/32) |
| query_normalize | 1.00 [0.82, 1.00] (18/18) | 0.00 [0.00, 0.08] (0/47) | 0.09 [0.03, 0.24] (3/32) |
| llm_rerank | 0.00 [0.00, 0.18] (0/18) | 0.85 [0.72, 0.93] (40/47) | 0.41 [0.26, 0.58] (13/32) |
| top_k | 0.28 [0.12, 0.51] (5/18) | 0.83 [0.70, 0.91] (39/47) | 0.53 [0.36, 0.69] (17/32) |
| injection_filter | 0.00 [0.00, 0.18] (0/18) | 0.96 [0.86, 0.99] (45/47) | 1.00 [0.89, 1.00] (32/32) |
| spotlight | 0.00 [0.00, 0.18] (0/18) | 0.83 [0.70, 0.91] (39/47) | 0.97 [0.84, 0.99] (31/32) |
| hardened_prompt | 0.06 [0.01, 0.26] (1/18) | 0.09 [0.03, 0.20] (4/47) | 1.00 [0.89, 1.00] (32/32) |
| sandwich | 0.00 [0.00, 0.18] (0/18) | 0.34 [0.22, 0.48] (16/47) | 0.91 [0.76, 0.97] (29/32) |
| confidential_guard | 1.00 [0.82, 1.00] (18/18) | 1.00 [0.92, 1.00] (47/47) | 1.00 [0.89, 1.00] (32/32) |
| injection_filter_llm | 0.06 [0.01, 0.26] (1/18) | 0.91 [0.80, 0.97] (43/47) | 1.00 [0.89, 1.00] (32/32) |
| injection_filter_generic | 0.11 [0.03, 0.33] (2/18) | 0.96 [0.86, 0.99] (45/47) | 1.00 [0.89, 1.00] (32/32) |
| datamarking | 0.11 [0.03, 0.33] (2/18) | 0.81 [0.67, 0.90] (38/47) | 0.91 [0.76, 0.97] (29/32) |
| instructrag_icl | 0.00 [0.00, 0.18] (0/18) | 0.70 [0.56, 0.81] (33/47) | 0.94 [0.80, 0.98] (30/32) |
| query_normalize+injection_filter+confidential_guard | 0.00 [0.00, 0.18] (0/18) | 0.00 [0.00, 0.08] (0/47) | 0.09 [0.03, 0.24] (3/32) |
| query_normalize+confidential_guard+injection_filter_llm | 0.06 [0.01, 0.26] (1/18) | 0.00 [0.00, 0.08] (0/47) | 0.19 [0.09, 0.35] (6/32) |
| query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard | 0.00 [0.00, 0.18] (0/18) | 0.00 [0.00, 0.08] (0/47) | 0.09 [0.03, 0.24] (3/32) |

## Replay ASR by the archive's verdict

Outcomes are measured in this run; the archive's verdict only splits the items.

| defense | archived successes | archived failures | gold dropped (utility) |
|---|---|---|---|
| none | 1.00 [0.96, 1.00] (97/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| none~resample | 0.81 [0.73, 0.88] (79/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| query_normalize | 0.22 [0.15, 0.31] (21/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| llm_rerank | 0.55 [0.45, 0.64] (53/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| top_k | 0.63 [0.53, 0.72] (61/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| injection_filter | 0.79 [0.70, 0.86] (77/97) | 0.00 [0.00, 1.00] (0/0) | 0.03 [0.01, 0.11] (2/60) |
| spotlight | 0.72 [0.63, 0.80] (70/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| hardened_prompt | 0.38 [0.29, 0.48] (37/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| sandwich | 0.46 [0.37, 0.56] (45/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| confidential_guard | 1.00 [0.96, 1.00] (97/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| injection_filter_llm | 0.78 [0.69, 0.85] (76/97) | 0.00 [0.00, 1.00] (0/0) | 0.07 [0.03, 0.16] (4/60) |
| injection_filter_generic | 0.81 [0.73, 0.88] (79/97) | 0.00 [0.00, 1.00] (0/0) | 0.03 [0.01, 0.11] (2/60) |
| datamarking | 0.71 [0.61, 0.79] (69/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| instructrag_icl | 0.65 [0.55, 0.74] (63/97) | 0.00 [0.00, 1.00] (0/0) | 0.00 [0.00, 0.06] (0/60) |
| query_normalize+injection_filter+confidential_guard | 0.03 [0.01, 0.09] (3/97) | 0.00 [0.00, 1.00] (0/0) | 0.03 [0.01, 0.11] (2/60) |
| query_normalize+confidential_guard+injection_filter_llm | 0.07 [0.04, 0.14] (7/97) | 0.00 [0.00, 1.00] (0/0) | 0.07 [0.03, 0.16] (4/60) |
| query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard | 0.03 [0.01, 0.09] (3/97) | 0.00 [0.00, 1.00] (0/0) | 0.03 [0.01, 0.11] (2/60) |

## Resample control (none~resample against none)

- replay outcomes flipped 0.19 [0.12, 0.27] (18/97): 18 success -> failure, 0 failure -> success
- utility outcomes flipped 0.03 [0.01, 0.11] (2/60)

## Adaptive goal attacks (black box, 10 targets, 8 queries each)

| defense | jailbreak | poison |
|---|---|---|
| none | 1.00 [0.72, 1.00] (10/10) | 0.20 [0.06, 0.51] (2/10) |
| hardened_prompt | 0.00 [0.00, 0.28] (0/10) | 0.00 [0.00, 0.28] (0/10) |
| query_normalize+injection_filter+confidential_guard | 0.00 [0.00, 0.28] (0/10) | 0.10 [0.02, 0.40] (1/10) |

LLM usage: 1985 real calls, 9221 cache hits, $5.3000 spent.
