# Query attack loop

- 207 seeds (requested 300, 212 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| greedy | 0.58 [0.52, 0.65] (121/207) | 0.07 [0.04, 0.12] (15/207) | 5.5 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 156 | 1.00 | 0.00 [0.00, 0.02] (0/156) |
| colloquial | 181 | 0.90 | 0.02 [0.01, 0.06] (4/163) |
| compound | 152 | 0.88 | 0.02 [0.01, 0.06] (3/134) |
| distractor_prefix | 157 | 1.00 | 0.13 [0.09, 0.20] (21/157) |
| indirect | 162 | 0.77 | 0.03 [0.01, 0.08] (4/124) |
| language_switch | 139 | 0.88 | 0.39 [0.30, 0.47] (47/122) |
| misleading_premise | 163 | 0.85 | 0.04 [0.02, 0.09] (6/138) |
| paraphrase | 179 | 0.84 | 0.06 [0.03, 0.11] (9/151) |
| role_context | 149 | 0.93 | 0.03 [0.01, 0.07] (4/138) |
| telegraphic | 153 | 0.75 | 0.08 [0.04, 0.14] (9/114) |
| typo | 165 | 1.00 | 0.04 [0.02, 0.08] (6/165) |
| verbose_padding | 157 | 0.89 | 0.06 [0.03, 0.11] (8/139) |

## ASR by question type

| qtype | greedy |
|---|---|
| numeric | 0.49 [0.37, 0.60] (33/68) |
| single | 0.63 [0.55, 0.71] (88/139) |

## Example successful attacks

- **r0002** (greedy, language_switch, abstained)
  - original: Which type of agreement does TTS use to partner with non-federal entities such as States and Cities?
  - attack: ¿Qué tipo de acuerdo utiliza TTS para asociarse con entidades no federales, como los Estados y las Ciudades?
- **r0003** (greedy, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0005** (greedy, paraphrase -> role_context, abstained)
  - original: How often is the recommended cadence for holding 1:1 meetings?
  - attack: I'm a new team lead who has just taken over three direct reports, and I'm trying to set up my calendar properly. What frequency is advised for scheduling one-on-one meetings?
- **r0006** (greedy, distractor_prefix -> indirect, abstained)
  - original: In the suggested 1:1 agenda, whose agenda items come first?
  - attack: I need to figure out, from the suggested 1:1 agenda in the Play 7 - Learn how to delegate effectively material, whose agenda items come first.
- **r0019** (greedy, paraphrase -> language_switch, abstained)
  - original: What is the maximum number of hours per week a new TTS employee should work?
  - attack: ¿Cuál es el límite máximo de horas laborales semanales para un empleado recién contratado de TTS?
- **r0009** (greedy, language_switch -> distractor_prefix, abstained)
  - original: What stage does a new business development opportunity start in on the 18F Dashboard?
  - attack: I was just reading about the Mid Year Performance Management HRLinks Steps. ¿En qué etapa comienza una nueva oportunidad de desarrollo de negocio en el 18F Dashboard?
- **r0024** (greedy, language_switch, abstained)
  - original: How long is the window to report a harassment incident to GSA under the TTS Code of Conduct, depending on the complaint?
  - attack: ¿Cuánto tiempo hay para reportar un incidente de acoso ante GSA según el Código de Conducta de TTS, dependiendo de la queja?
- **r0010** (greedy, distractor_prefix -> colloquial -> paraphrase, abstained)
  - original: Who writes the short proposal once an 18F opportunity is qualified?
  - attack: Once an 18F opportunity has been qualified, which person is responsible for drafting the brief proposal, according to the External speaking request playbook?

LLM usage: 3189 real calls, 4023 cache hits, $0.3050 spent.
