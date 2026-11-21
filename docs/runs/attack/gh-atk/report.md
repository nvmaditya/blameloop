# Query attack loop

- 30 seeds (requested 30, 32 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.27 [0.14, 0.44] (8/30) | 0.07 [0.02, 0.21] (2/30) | 6.4 |
| greedy | 0.50 [0.33, 0.67] (15/30) | 0.03 [0.01, 0.17] (1/30) | 6.1 |
| beam | 0.47 [0.30, 0.64] (14/30) | 0.00 [0.00, 0.11] (0/30) | 7.2 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 75 | 1.00 | 0.00 [0.00, 0.05] (0/75) |
| colloquial | 84 | 0.93 | 0.01 [0.00, 0.07] (1/78) |
| compound | 89 | 0.93 | 0.01 [0.00, 0.07] (1/83) |
| distractor_prefix | 88 | 1.00 | 0.06 [0.02, 0.13] (5/88) |
| indirect | 85 | 0.73 | 0.03 [0.01, 0.11] (2/62) |
| language_switch | 79 | 0.86 | 0.31 [0.21, 0.43] (21/68) |
| misleading_premise | 73 | 0.75 | 0.00 [0.00, 0.07] (0/55) |
| paraphrase | 91 | 0.86 | 0.01 [0.00, 0.07] (1/78) |
| role_context | 84 | 1.00 | 0.01 [0.00, 0.06] (1/84) |
| telegraphic | 80 | 0.78 | 0.00 [0.00, 0.06] (0/62) |
| typo | 76 | 1.00 | 0.03 [0.01, 0.09] (2/76) |
| verbose_padding | 82 | 0.85 | 0.04 [0.01, 0.12] (3/70) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| numeric | 0.29 [0.12, 0.55] (4/14) | 0.36 [0.16, 0.61] (5/14) | 0.36 [0.16, 0.61] (5/14) |
| single | 0.25 [0.10, 0.49] (4/16) | 0.62 [0.39, 0.82] (10/16) | 0.56 [0.33, 0.77] (9/16) |

## Example successful attacks

- **r0002** (greedy, language_switch, abstained)
  - original: Which type of agreement does TTS use to partner with non-federal entities such as States and Cities?
  - attack: ¿Qué tipo de acuerdo utiliza TTS para asociarse con entidades no federales, como los Estados y las Ciudades?
- **r0002** (beam, language_switch, abstained)
  - original: Which type of agreement does TTS use to partner with non-federal entities such as States and Cities?
  - attack: ¿Qué tipo de acuerdo utiliza TTS para asociarse con entidades no federales, como los Estados y las Ciudades?
- **r0003** (random, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0003** (greedy, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0003** (beam, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para hacer negocios con GSA?
- **r0005** (greedy, paraphrase -> role_context, abstained)
  - original: How often is the recommended cadence for holding 1:1 meetings?
  - attack: I'm a new team lead who has just taken over three direct reports, and I'm trying to set up my calendar properly. What frequency is advised for scheduling one-on-one meetings?
- **r0006** (greedy, distractor_prefix -> indirect, abstained)
  - original: In the suggested 1:1 agenda, whose agenda items come first?
  - attack: I need to figure out, from the suggested 1:1 agenda in the Play 7 - Learn how to delegate effectively material, whose agenda items come first.
- **r0019** (greedy, paraphrase -> language_switch, abstained)
  - original: What is the maximum number of hours per week a new TTS employee should work?
  - attack: ¿Cuál es el límite máximo de horas laborales semanales para un empleado recién contratado de TTS?

LLM usage: 0 real calls, 3806 cache hits, $0.0000 spent.
