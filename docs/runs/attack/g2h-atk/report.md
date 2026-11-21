# Query attack loop

- 30 seeds (requested 30, 31 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.30 [0.17, 0.48] (9/30) | 0.03 [0.01, 0.17] (1/30) | 5.8 |
| greedy | 0.47 [0.30, 0.64] (14/30) | 0.07 [0.02, 0.21] (2/30) | 6.3 |
| beam | 0.50 [0.33, 0.67] (15/30) | 0.07 [0.02, 0.21] (2/30) | 6.9 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 76 | 1.00 | 0.00 [0.00, 0.05] (0/76) |
| colloquial | 74 | 0.97 | 0.00 [0.00, 0.05] (0/72) |
| compound | 87 | 0.97 | 0.00 [0.00, 0.04] (0/84) |
| distractor_prefix | 86 | 1.00 | 0.10 [0.06, 0.19] (9/86) |
| indirect | 76 | 0.84 | 0.02 [0.00, 0.08] (1/64) |
| language_switch | 78 | 0.85 | 0.32 [0.22, 0.44] (21/66) |
| misleading_premise | 78 | 0.81 | 0.03 [0.01, 0.11] (2/63) |
| paraphrase | 93 | 0.85 | 0.03 [0.01, 0.09] (2/79) |
| role_context | 79 | 1.00 | 0.00 [0.00, 0.05] (0/79) |
| telegraphic | 75 | 0.75 | 0.02 [0.00, 0.09] (1/56) |
| typo | 66 | 1.00 | 0.02 [0.00, 0.08] (1/66) |
| verbose_padding | 82 | 0.93 | 0.01 [0.00, 0.07] (1/76) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| numeric | 0.43 [0.21, 0.67] (6/14) | 0.43 [0.21, 0.67] (6/14) | 0.43 [0.21, 0.67] (6/14) |
| single | 0.19 [0.07, 0.43] (3/16) | 0.50 [0.28, 0.72] (8/16) | 0.56 [0.33, 0.77] (9/16) |

## Example successful attacks

- **r0003** (random, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0003** (greedy, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0003** (beam, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para hacer negocios con GSA?
- **r0001** (greedy, distractor_prefix -> language_switch, abstained)
  - original: What is the shortest amount of time an agreement can take to complete at TTS, depending on client information, the statement of work, and OGC review?
  - attack: Sin relación con lo anterior, la jugada "Play 2 - Build connections and lay the foundation for solid relationships" surgió antes hoy. En fin, ¿cuál es el menor tiempo posible para completar un acuerdo en TTS, según la información del cliente, el statement of work y la revisión de OGC?
- **r0002** (greedy, language_switch -> verbose_padding, abstained)
  - original: Which Treasury Department form records the actual amount obligated by the client agency and the period of performance for a specific project in an IAA?
  - attack: Sorry to bother you again. ¿Qué formulario del Departamento del Tesoro registra el monto real obligado por la agencia cliente y el período de desempeño para un proyecto específico en un IAA? I need this for a report due this afternoon.
- **r0005** (greedy, distractor_prefix -> distractor_prefix, abstained)
  - original: How often is it suggested that managers hold 1:1 meetings with their team members?
  - attack: I was just reading about the Play 12 - Lead by example, leverage the power of self-reflection, and be. Unrelated, but the Security came up earlier today. Anyway, How often is it suggested that managers hold 1:1 meetings with their team members?
- **r0005** (beam, colloquial -> misleading_premise, abstained)
  - original: How often is it suggested that managers hold 1:1 meetings with their team members?
  - attack: Since the company has recently moved to a quarterly review cycle for managers, how often do they recommend managers doing 1:1s with their team members?
- **r0007** (random, distractor_prefix, abstained)
  - original: How soon after submitting an intake form for a procurement over $10,000 will the Office of Acquisition contact you to introduce your Contracting Officer?
  - attack: I was just reading about the Play 11 - Promote a healthy culture of accountability with empathy and respect. How soon after submitting an intake form for a procurement over $10,000 will the Office of Acquisition contact you to introduce your Contracting Officer?

LLM usage: 2418 real calls, 1295 cache hits, $0.2469 spent.
