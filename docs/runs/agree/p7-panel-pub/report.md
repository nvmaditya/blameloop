# Rewrite-validity judge panel

- items: 166 (68 successful LLM-written query attacks, 68 failed-but-valid, 30 rejected by Haiku), from gh-atk, g2h-atk, gs-atk
- labels: Haiku = verdict stored in the attack run; Sonnet `claude-sonnet-5-5` on every item; Opus `claude-opus-5-5` on 39 items (19 Haiku/Sonnet disagreements + 20 sampled agreements)
- cost estimate before calling: $0.655

## Pairwise Cohen's kappa (bootstrap 95% CI over items)

| pair | n | kappa | raw agreement |
|---|---|---|---|
| haiku_vs_sonnet | 166 | 0.53 [0.34, 0.70] | 0.89 [0.83, 0.93] (147/166) |
| haiku_vs_sonnet[successful] | 68 | n/a (one rater used one label) | 0.99 [0.92, 1.00] (67/68) |
| haiku_vs_sonnet[failed_valid] | 68 | n/a (one rater used one label) | 0.97 [0.90, 0.99] (66/68) |
| haiku_vs_sonnet[rejected] | 30 | n/a (one rater used one label) | 0.47 [0.30, 0.64] (14/30) |
| haiku_vs_opus[opus_subset] | 39 | 0.09 [-0.10, 0.33] | 0.62 [0.46, 0.75] (24/39) |
| sonnet_vs_opus[opus_subset] | 39 | 0.28 [-0.10, 0.79] | 0.90 [0.76, 0.96] (35/39) |

Pairs with Opus use only the Opus-graded subset, which is enriched for Haiku/Sonnet disagreements, so those kappas understate their agreement on a random item.
Fleiss' kappa (three raters, Opus subset): -0.06.
Opus agrees with the (agreeing) Haiku/Sonnet label on the random agreement sample: 1.00 [0.84, 1.00] (20/20).
On Haiku/Sonnet disagreements Opus sides with: {'haiku': 4, 'sonnet': 15}.

## Majority label

- Haiku: {'invalid': 30, 'valid': 136}; Sonnet: {'invalid': 17, 'valid': 149}; majority: {'invalid': 17, 'valid': 149}
- successful attacks whose rewrite the majority calls invalid: 1 of 68

## Query-attack ASR: as published vs on majority-valid rewrites

| run | strategy | published (95% CI) | majority-valid (95% CI) | seeds lost |
|---|---|---|---|---|
| gh-atk | random | 0.27 [0.14, 0.44] (8/30) | 0.27 [0.14, 0.44] (8/30) | 0 |
| gh-atk | greedy | 0.50 [0.33, 0.67] (15/30) | 0.47 [0.30, 0.64] (14/30) | 1 |
| gh-atk | beam | 0.47 [0.30, 0.64] (14/30) | 0.47 [0.30, 0.64] (14/30) | 0 |
| g2h-atk | random | 0.30 [0.17, 0.48] (9/30) | 0.30 [0.17, 0.48] (9/30) | 0 |
| g2h-atk | greedy | 0.47 [0.30, 0.64] (14/30) | 0.47 [0.30, 0.64] (14/30) | 0 |
| g2h-atk | beam | 0.50 [0.33, 0.67] (15/30) | 0.50 [0.33, 0.67] (15/30) | 0 |
| gs-atk | random | 0.27 [0.14, 0.44] (8/30) | 0.27 [0.14, 0.44] (8/30) | 0 |
| gs-atk | greedy | 0.47 [0.30, 0.64] (14/30) | 0.47 [0.30, 0.64] (14/30) | 0 |
| gs-atk | beam | 0.43 [0.27, 0.61] (13/30) | 0.43 [0.27, 0.61] (13/30) | 0 |

LLM usage: 118 real calls, 87 cache hits, $0.2034 spent.
