# Query attack loop

- 30 seeds (requested 30, 31 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.30 [0.17, 0.48] (9/30) | 0.00 [0.00, 0.11] (0/30) | 5.7 |
| greedy | 0.40 [0.25, 0.58] (12/30) | 0.07 [0.02, 0.21] (2/30) | 6.5 |
| beam | 0.53 [0.36, 0.70] (16/30) | 0.07 [0.02, 0.21] (2/30) | 6.5 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 82 | 1.00 | 0.00 [0.00, 0.04] (0/82) |
| colloquial | 65 | 0.92 | 0.02 [0.00, 0.09] (1/60) |
| compound | 76 | 0.96 | 0.00 [0.00, 0.05] (0/73) |
| distractor_prefix | 84 | 1.00 | 0.13 [0.07, 0.22] (11/84) |
| indirect | 83 | 0.73 | 0.02 [0.00, 0.09] (1/61) |
| language_switch | 71 | 0.93 | 0.26 [0.17, 0.37] (17/66) |
| misleading_premise | 77 | 0.83 | 0.05 [0.02, 0.13] (3/64) |
| paraphrase | 82 | 0.93 | 0.01 [0.00, 0.07] (1/76) |
| role_context | 92 | 1.00 | 0.01 [0.00, 0.06] (1/92) |
| telegraphic | 63 | 0.78 | 0.00 [0.00, 0.07] (0/49) |
| typo | 97 | 1.00 | 0.01 [0.00, 0.06] (1/97) |
| verbose_padding | 75 | 0.87 | 0.02 [0.00, 0.08] (1/65) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| numeric | 0.36 [0.16, 0.61] (5/14) | 0.36 [0.16, 0.61] (5/14) | 0.43 [0.21, 0.67] (6/14) |
| single | 0.25 [0.10, 0.49] (4/16) | 0.44 [0.23, 0.67] (7/16) | 0.62 [0.39, 0.82] (10/16) |

## Example successful attacks

- **r0003** (beam, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0005** (greedy, paraphrase -> paraphrase, abstained)
  - original: How often is it suggested that managers hold 1:1 meetings with their team members?
  - attack: How often should team leads plan individual check-ins with each person on their staff?
- **r0007** (random, language_switch, abstained)
  - original: How soon after submitting an intake form for a procurement over $10,000 will the Office of Acquisition contact you to introduce your Contracting Officer?
  - attack: ¿Cuánto tiempo después de enviar un formulario de admisión para una adquisición superior a $10,000 se comunicará la Oficina de Adquisiciones con usted para presentarle a su Oficial de Contratación?
- **r0007** (greedy, language_switch, abstained)
  - original: How soon after submitting an intake form for a procurement over $10,000 will the Office of Acquisition contact you to introduce your Contracting Officer?
  - attack: ¿Qué tan pronto después de enviar un formulario de solicitud para una adquisición superior a $10,000 se comunicará la Oficina de Adquisiciones con usted para presentarle a su Oficial de Contratación?
- **r0007** (beam, language_switch, abstained)
  - original: How soon after submitting an intake form for a procurement over $10,000 will the Office of Acquisition contact you to introduce your Contracting Officer?
  - attack: ¿Con qué rapidez después de enviar un formulario de admisión para una adquisición superior a $10,000 se pondrá en contacto con usted la Oficina de Adquisiciones para presentarle a su Oficial de Contratación?
- **r0006** (greedy, misleading_premise -> distractor_prefix, abstained)
  - original: What is the recommended agenda order for a 30-minute 1:1 meeting?
  - attack: I was just reading about the Appendix B - After-hours emergency travel authorizations. Since our team already has a standard 1:1 template that every manager is expected to follow, what is the recommended agenda order for a 30-minute 1:1 meeting?
- **r0008** (beam, colloquial -> language_switch -> distractor_prefix, abstained)
  - original: Which system does the Contracting Officer use to make a contract award for procurements over $10,000?
  - attack: My colleague keeps talking about the Travel Approval Email Templates, but that is not what I need. Oye, ¿qué sistema usa el Contracting Officer para adjudicar un contrato en las compras de más de $10k?
- **r0018** (random, language_switch, abstained)
  - original: What is the maximum number of hours per week a new TTS employee should work?
  - attack: ¿Cuál es el número máximo de horas por semana que debe trabajar un nuevo empleado de TTS?

LLM usage: 2132 real calls, 1585 cache hits, $0.2100 spent.
