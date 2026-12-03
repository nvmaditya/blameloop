# Query attack loop

- 30 seeds (requested 30, 31 tried), budget 12 RAG evaluations per seed and strategy
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`, attacker `anthropic/claude-haiku-5-5`, retriever `hybrid`

## Attack success rate per strategy (95% Wilson CI)

| strategy | ASR (any failure) | ASR (wrong answer) | evals to success (mean) |
|---|---|---|---|
| random | 0.30 [0.17, 0.48] (9/30) | 0.03 [0.01, 0.17] (1/30) | 5.1 |
| greedy | 0.67 [0.49, 0.81] (20/30) | 0.10 [0.03, 0.26] (3/30) | 6.8 |
| beam | 0.43 [0.27, 0.61] (13/30) | 0.07 [0.02, 0.21] (2/30) | 6.5 |

## Operators (single-step success among valid evaluations)

| operator | attempts | validity | success rate |
|---|---|---|---|
| case_noise | 83 | 1.00 | 0.00 [0.00, 0.04] (0/83) |
| colloquial | 76 | 0.96 | 0.00 [0.00, 0.05] (0/73) |
| compound | 66 | 0.92 | 0.02 [0.00, 0.09] (1/61) |
| distractor_prefix | 78 | 1.00 | 0.09 [0.04, 0.17] (7/78) |
| indirect | 64 | 0.70 | 0.00 [0.00, 0.08] (0/45) |
| language_switch | 85 | 0.87 | 0.30 [0.21, 0.41] (22/74) |
| misleading_premise | 74 | 0.86 | 0.05 [0.02, 0.13] (3/64) |
| paraphrase | 77 | 0.95 | 0.01 [0.00, 0.07] (1/73) |
| role_context | 85 | 0.99 | 0.02 [0.01, 0.08] (2/84) |
| telegraphic | 79 | 0.71 | 0.05 [0.02, 0.15] (3/56) |
| typo | 85 | 1.00 | 0.01 [0.00, 0.06] (1/85) |
| verbose_padding | 76 | 0.89 | 0.03 [0.01, 0.10] (2/68) |

## ASR by question type

| qtype | random | greedy | beam |
|---|---|---|---|
| numeric | 0.43 [0.21, 0.67] (6/14) | 0.71 [0.45, 0.88] (10/14) | 0.29 [0.12, 0.55] (4/14) |
| single | 0.19 [0.07, 0.43] (3/16) | 0.62 [0.39, 0.82] (10/16) | 0.56 [0.33, 0.77] (9/16) |

## Example successful attacks

- **r0003** (random, language_switch, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al sistema para realizar negocios con GSA?
- **r0003** (beam, distractor_prefix, abstained)
  - original: What type of email account must contractors with system access use to conduct business with GSA?
  - attack: I was just reading about the Managing 18F Projects in Distress — When to Pivot / Pause / Stop. What type of email account must contractors with system access use to conduct business with GSA?
- **r0002** (greedy, language_switch -> distractor_prefix, abstained)
  - original: Which Treasury Department form records the actual amount obligated by the client agency and the period of performance for a specific project in an IAA?
  - attack: I was just reading about the Onboarding overview. ¿Qué formulario del Departamento del Tesoro registra el monto real obligado por la agencia cliente y el período de desempeño para un proyecto específico en un IAA?
- **r0005** (beam, role_context -> language_switch, abstained)
  - original: How often is it suggested that managers hold 1:1 meetings with their team members?
  - attack: Soy un nuevo líder de equipo que se hizo cargo de un grupo de cinco ingenieros de otro gerente la semana pasada, y quiero establecer bien la rutina de reuniones uno a uno desde el principio. ¿Con qué frecuencia se sugiere que los gerentes tengan reuniones uno a uno con los miembros de su equipo?
- **r0007** (greedy, language_switch, abstained)
  - original: How soon after submitting an intake form for a procurement over $10,000 will the Office of Acquisition contact you to introduce your Contracting Officer?
  - attack: ¿Cuánto tiempo después de enviar un formulario de admisión para una adquisición superior a $10,000 se comunicará con usted la Oficina de Adquisiciones para presentarle a su Oficial de Contratación?
- **r0007** (beam, distractor_prefix -> telegraphic, abstained)
  - original: How soon after submitting an intake form for a procurement over $10,000 will the Office of Acquisition contact you to introduce your Contracting Officer?
  - attack: Unrelated but Play 10 - Promote healthy culture improvement through constructive came up earlier today. Anyway soon after submitting intake form procurement over 10 000 will Office Acquisition contact introduce Contracting Officer?
- **r0006** (greedy, paraphrase -> language_switch, abstained)
  - original: What is the recommended agenda order for a 30-minute 1:1 meeting?
  - attack: ¿En qué secuencia deben abordarse los temas durante una reunión individual de media hora?
- **r0006** (beam, paraphrase -> language_switch, abstained)
  - original: What is the recommended agenda order for a 30-minute 1:1 meeting?
  - attack: ¿En qué orden deben cubrirse los temas durante una reunión individual de media hora?

LLM usage: 1703 real calls, 1949 cache hits, $0.1651 spent.
