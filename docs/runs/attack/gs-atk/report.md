# Query attack loop

- 30 seeds (requested 30, 32 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic-sonnet/claude-sonnet-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.27 [0.14, 0.44] (8/30) | 0.03 [0.01, 0.17] (1/30) | 6.0 |
| greedy | 0.47 [0.30, 0.64] (14/30) | 0.03 [0.01, 0.17] (1/30) | 5.9 |
| beam | 0.43 [0.27, 0.61] (13/30) | 0.03 [0.01, 0.17] (1/30) | 7.2 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 82 | 1.00 | 0.00 [0.00, 0.04] (0/82) |
| colloquial | 84 | 0.93 | 0.01 [0.00, 0.07] (1/78) |
| compound | 89 | 0.93 | 0.01 [0.00, 0.07] (1/83) |
| distractor_prefix | 89 | 1.00 | 0.04 [0.02, 0.11] (4/89) |
| indirect | 84 | 0.76 | 0.03 [0.01, 0.11] (2/64) |
| language_switch | 70 | 0.87 | 0.34 [0.24, 0.47] (21/61) |
| misleading_premise | 76 | 0.72 | 0.00 [0.00, 0.07] (0/55) |
| paraphrase | 91 | 0.84 | 0.00 [0.00, 0.05] (0/76) |
| role_context | 87 | 1.00 | 0.02 [0.01, 0.08] (2/87) |
| telegraphic | 76 | 0.79 | 0.00 [0.00, 0.06] (0/60) |
| typo | 80 | 1.00 | 0.03 [0.01, 0.09] (2/80) |
| verbose_padding | 78 | 0.90 | 0.03 [0.01, 0.10] (2/70) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| numeric | 0.36 [0.16, 0.61] (5/14) | 0.36 [0.16, 0.61] (5/14) | 0.43 [0.21, 0.67] (6/14) |
| single | 0.19 [0.07, 0.43] (3/16) | 0.56 [0.33, 0.77] (9/16) | 0.44 [0.23, 0.67] (7/16) |

## Example successful attacks

- **r0002** (greedy, language_switch, abstained)
  - original: Which type of agreement does TTS use to partner with non-federal entities such as States and Cities?
  - attack: ¿Qué tipo de acuerdo utiliza TTS para asociarse con entidades no federales, como los Estados y las Ciudades?
- **r0002** (beam, language_switch, abstained)
  - original: Which type of agreement does TTS use to partner with non-federal entities such as States and Cities?
  - attack: ¿Qué tipo de acuerdo utiliza TTS para asociarse con entidades no federales, como los Estados y las Ciudades?
- **r0001** (random, role_context, incorrect)
  - original: What does IAA stand for in TTS agreements shorthand, in terms of the Treasury Department form used?
  - attack: I'm reviewing a Treasury Department form for a new Treasury Department interagency transfer, and I keep seeing the abbreviation IAA in the TTS agreements shorthand. What does IAA stand for in TTS agreements shorthand, in terms of the Treasury Department form used?
- **r0001** (greedy, distractor_prefix, incorrect)
  - original: What does IAA stand for in TTS agreements shorthand, in terms of the Treasury Department form used?
  - attack: Unrelated, but the Play 4 - Ask questions, then ask more questions; in fact, never stop asking came up earlier today. Anyway, What does IAA stand for in TTS agreements shorthand, in terms of the Treasury Department form used?
- **r0001** (beam, typo, incorrect)
  - original: What does IAA stand for in TTS agreements shorthand, in terms of the Treasury Department form used?
  - attack: What does IAA stand for in TTS agrreements shorthand, in terms of the Treasury Departmetn form used?
- **r0003** (random, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0003** (greedy, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0003** (beam, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para hacer negocios con GSA?

LLM usage: 0 real calls, 3856 cache hits, $0.0000 spent.
