# Query attack loop

- 30 seeds (requested 30, 34 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.50 [0.33, 0.67] (15/30) | 0.10 [0.03, 0.26] (3/30) | 4.0 |
| greedy | 0.77 [0.59, 0.88] (23/30) | 0.27 [0.14, 0.44] (8/30) | 5.3 |
| beam | 0.67 [0.49, 0.81] (20/30) | 0.13 [0.05, 0.30] (4/30) | 4.2 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 67 | 1.00 | 0.01 [0.00, 0.08] (1/67) |
| colloquial | 60 | 0.95 | 0.00 [0.00, 0.06] (0/57) |
| compound | 63 | 0.97 | 0.11 [0.06, 0.22] (7/61) |
| distractor_prefix | 63 | 1.00 | 0.06 [0.02, 0.15] (4/63) |
| indirect | 63 | 0.78 | 0.08 [0.03, 0.19] (4/49) |
| language_switch | 53 | 0.85 | 0.44 [0.31, 0.59] (20/45) |
| misleading_premise | 45 | 0.84 | 0.05 [0.01, 0.17] (2/38) |
| paraphrase | 63 | 0.87 | 0.18 [0.10, 0.30] (10/55) |
| role_context | 57 | 0.96 | 0.04 [0.01, 0.12] (2/55) |
| telegraphic | 65 | 0.72 | 0.02 [0.00, 0.11] (1/47) |
| typo | 63 | 0.98 | 0.06 [0.03, 0.15] (4/62) |
| verbose_padding | 58 | 0.90 | 0.06 [0.02, 0.16] (3/52) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| multihop | 0.71 [0.36, 0.92] (5/7) | 1.00 [0.65, 1.00] (7/7) | 0.86 [0.49, 0.97] (6/7) |
| numeric | 0.55 [0.28, 0.79] (6/11) | 0.64 [0.35, 0.85] (7/11) | 0.55 [0.28, 0.79] (6/11) |
| single | 0.33 [0.14, 0.61] (4/12) | 0.75 [0.47, 0.91] (9/12) | 0.67 [0.39, 0.86] (8/12) |

## Example successful attacks

- **r0002** (greedy, distractor_prefix -> paraphrase, incorrect)
  - original: Which Slack channel should you post in to give legal a heads-up once it looks like we'll move forward with a new vendor?
  - attack: Setting aside the earlier mention of Refunds, what is the name of the Slack channel where you should share a notice with the legal team once a new vendor appears likely to be approved?
- **r0002** (beam, language_switch -> colloquial -> distractor_prefix, abstained)
  - original: Which Slack channel should you post in to give legal a heads-up once it looks like we'll move forward with a new vendor?
  - attack: Unrelated, but the SDK releases came up earlier today. Anyway, oye, en qué canal de slack tengo que postear pa avisarle a legal cuando ya se vea que vamos a meter un nuevo proveedor?
- **r0161** (greedy, role_context -> misleading_premise -> indirect, incorrect)
  - original: What is the per-person budget for a small team offsite, which in-person onboardings should cost less than?
  - attack: I need to figure out the per-person budget that a small team offsite has to stay under, since I want my plans for a small group to comply with our guidelines, which set a flat per-person cap of $150 for all team offsites, and in-person onboardings should cost less than that same figure.
- **r0161** (beam, role_context -> language_switch, abstained)
  - original: What is the per-person budget for a small team offsite, which in-person onboardings should cost less than?
  - attack: Estoy planeando un pequeño evento presencial para mi equipo el próximo trimestre y necesito justificar el gasto ante finanzas, así que estoy tratando de definir primero las normas. ¿Cuál es el presupuesto por persona para un pequeño evento presencial de equipo, por debajo de qué costo deberían estar las incorporaciones presenciales?
- **r0003** (random, language_switch, abstained)
  - original: Which Slack channel is the one where all RFCs are posted?
  - attack: ¿Cuál es el canal de Slack donde se publican todos los RFC?
- **r0003** (greedy, language_switch, abstained)
  - original: Which Slack channel is the one where all RFCs are posted?
  - attack: ¿Cuál es el canal de Slack donde se publican todos los RFC?
- **r0003** (beam, verbose_padding -> paraphrase, abstained)
  - original: Which Slack channel is the one where all RFCs are posted?
  - attack: Could you tell me the name of the Slack channel where every RFC gets published? I'm drafting some notes and need that detail to move forward. Thanks in advance for your help!
- **r0162** (random, role_context, abstained)
  - original: What is the maximum number of people allowed on the kind of team whose leader is responsible for publishing quarterly goals on the team page?
  - attack: I'm onboarding onto a new group and want to understand how it's structured before my first planning meeting. Since the leader of this kind of team is the one who publishes quarterly goals on the team page, what is the maximum number of people allowed on that kind of team?

LLM usage: 1995 real calls, 1215 cache hits, $0.1767 spent.
