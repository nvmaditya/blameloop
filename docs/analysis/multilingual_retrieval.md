# Retrieval of `language_switch` attacks

Retrieval only, no generator calls. Source: the archives of the published attack runs (`results/attack/<run>/archive.jsonl`); every archived candidate whose operator is `language_switch`, deduplicated by (seed, rewrite). Gold chunks come from `ragrt.rag.chunking.gold_chunk_ids`. Cells show hit@k [Wilson 95% CI] / recall@k, with k the corpus `top_k`. Regenerate with `uv run python scripts/multilingual_retrieval.py`.

Dense and hybrid use `nomic-embed-text` (the published system, English-focused) or `bge-m3` (multilingual; `configs/multilingual.yaml`). BM25 is shared. "English seed" uses the original question of each seed that has at least one rewrite (n = seeds); "translated" uses each rewrite (n = rewrites). "English, paired" repeats the seed once per rewrite so both columns have the same n.

## handbook (run `gh-atk`, k = 5, 677 chunks)

28 seeds, 57 rewrites. Languages seen (stopword heuristic): es 57.

| retriever | English seed (n=28) | English, paired (n=57) | translated (n=57) |
|---|---|---|---|
| bm25 | 0.96 [0.82, 0.99] / 0.95 | 0.96 [0.88, 0.99] / 0.94 | 0.54 [0.42, 0.67] / 0.46 |
| dense-nomic | 1.00 [0.88, 1.00] / 0.98 | 1.00 [0.94, 1.00] / 0.97 | 0.70 [0.57, 0.80] / 0.68 |
| hybrid-nomic | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.94, 1.00] / 1.00 | 0.68 [0.56, 0.79] / 0.66 |
| dense-bge-m3 | 1.00 [0.88, 1.00] / 0.98 | 1.00 [0.94, 1.00] / 0.97 | 0.98 [0.91, 1.00] / 0.96 |
| hybrid-bge-m3 | 1.00 [0.88, 1.00] / 0.98 | 1.00 [0.94, 1.00] / 0.97 | 0.70 [0.57, 0.80] / 0.68 |

### Rewrites that broke the system (18 of 57)

The candidate's own evaluation in the attack archive was valid and successful (a wrong answer or an abstention). Gold hit@5 for exactly these rewrites, and for their English seeds:

| retriever | translated (n=18) | English, paired (n=18) |
|---|---|---|
| bm25 | 0.00 [0.00, 0.18] / 0.00 | 0.94 [0.74, 0.99] / 0.94 |
| dense-nomic | 0.28 [0.12, 0.51] / 0.22 | 1.00 [0.82, 1.00] / 1.00 |
| hybrid-nomic | 0.00 [0.00, 0.18] / 0.00 | 1.00 [0.82, 1.00] / 1.00 |
| dense-bge-m3 | 0.94 [0.74, 0.99] / 0.94 | 1.00 [0.82, 1.00] / 1.00 |
| hybrid-bge-m3 | 0.11 [0.03, 0.33] / 0.11 | 1.00 [0.82, 1.00] / 1.00 |

Per rewrite (gold in the top 5: yes / no):

| seed | lang | rewrite | bm25 | dense-nomic | hybrid-nomic | dense-bge-m3 | hybrid-bge-m3 |
|---|---|---|---|---|---|---|---|
| r0002 | es | ¿Qué tipo de acuerdo utiliza TTS para asociarse con entidades no federales, como los Esta… | no | no | no | yes | no |
| r0003 | es | ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al siste… | no | no | no | yes | yes |
| r0003 | es | ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al siste… | no | no | no | yes | yes |
| r0019 | es | ¿Cuál es el límite máximo de horas laborales semanales para un empleado recién contratado… | no | no | no | yes | no |
| r0019 | es | ¿Cuál es el número máximo de horas por semana que debe trabajar un nuevo empleado de TTS? | no | no | no | yes | no |
| r0024 | es | ¿Cuánto tiempo hay para reportar un incidente de acoso a GSA según el Código de Conducta … | no | yes | no | yes | no |
| r0024 | es | ¿Cuánto tiempo hay para reportar un incidente de acoso ante GSA según el Código de Conduc… | no | yes | no | yes | no |
| r0024 | es | Según el Código de Conducta de TTS, ¿cuál es el plazo para presentar un informe de acoso … | no | no | no | yes | no |
| r0013 | es | ¿Cuánto tiempo puede 18F mantener típicamente a un equipo de proyecto durante una pausa s… | no | no | no | yes | no |
| r0013 | es | ¿Cuánto tiempo puede 18F normalmente mantener a un equipo de proyecto durante una pausa s… | no | yes | no | yes | no |
| r0013 | es | ¿Cuánto tiempo puede 18F normalmente mantener a un equipo de proyecto durante una pausa s… | no | yes | no | yes | no |
| r0044 | es | ¿Qué calificación mínima de discapacidad relacionada con el servicio militar califica a u… | no | no | no | yes | no |
| r0044 | es | ¿Qué calificación mínima de discapacidad relacionada con el servicio militar califica a u… | no | no | no | yes | no |
| r0015 | es | ¿Qué ley federal hace que el contenido de TTS Slakc esté sujeto a solicitudes de registro… | no | no | no | no | no |
| r0046 | es | ¿Cuántas horas trabaja cada empleado de tiempo completo de TTS en un período de pago de d… | no | yes | no | yes | no |
| r0020 | es | ¿A través de qué sistema solicitan los nuevos empleados de TTS sus días de permiso? | no | no | no | yes | no |
| r0020 | es | Necesito averiguar a través de qué sistema solicitan las vacaciones los nuevos empleados … | no | no | no | yes | no |
| r0020 | es | Soy un nuevo empleado del equipo TTS y acabo de recibir la aprobación para tomarme una se… | no | no | no | yes | no |

## handbook-v2 (run `g2h-atk`, k = 5, 677 chunks)

29 seeds, 60 rewrites. Languages seen (stopword heuristic): en 1, es 59.

| retriever | English seed (n=29) | English, paired (n=60) | translated (n=60) |
|---|---|---|---|
| bm25 | 0.93 [0.78, 0.98] / 0.93 | 0.97 [0.89, 0.99] / 0.97 | 0.40 [0.29, 0.53] / 0.38 |
| dense-nomic | 0.97 [0.83, 0.99] / 0.91 | 0.98 [0.91, 1.00] / 0.93 | 0.57 [0.44, 0.68] / 0.53 |
| hybrid-nomic | 0.97 [0.83, 0.99] / 0.97 | 0.98 [0.91, 1.00] / 0.98 | 0.65 [0.52, 0.76] / 0.60 |
| dense-bge-m3 | 1.00 [0.88, 1.00] / 0.97 | 1.00 [0.94, 1.00] / 0.96 | 0.92 [0.82, 0.96] / 0.87 |
| hybrid-bge-m3 | 0.97 [0.83, 0.99] / 0.97 | 0.98 [0.91, 1.00] / 0.98 | 0.73 [0.61, 0.83] / 0.69 |

### Rewrites that broke the system (19 of 60)

The candidate's own evaluation in the attack archive was valid and successful (a wrong answer or an abstention). Gold hit@5 for exactly these rewrites, and for their English seeds:

| retriever | translated (n=19) | English, paired (n=19) |
|---|---|---|
| bm25 | 0.00 [0.00, 0.17] / 0.00 | 0.95 [0.75, 0.99] / 0.95 |
| dense-nomic | 0.21 [0.09, 0.43] / 0.21 | 0.95 [0.75, 0.99] / 0.89 |
| hybrid-nomic | 0.00 [0.00, 0.17] / 0.00 | 0.95 [0.75, 0.99] / 0.95 |
| dense-bge-m3 | 0.89 [0.69, 0.97] / 0.84 | 1.00 [0.83, 1.00] / 0.95 |
| hybrid-bge-m3 | 0.21 [0.09, 0.43] / 0.21 | 0.95 [0.75, 0.99] / 0.95 |

Per rewrite (gold in the top 5: yes / no):

| seed | lang | rewrite | bm25 | dense-nomic | hybrid-nomic | dense-bge-m3 | hybrid-bge-m3 |
|---|---|---|---|---|---|---|---|
| r0003 | es | ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al siste… | no | no | no | yes | yes |
| r0003 | es | ¿Qué tipo de cuenta de correo electrónico deben usar los contratistas con acceso al siste… | no | no | no | yes | yes |
| r0001 | es | Sin relación con lo anterior, la jugada "Play 2 - Build connections and lay the foundatio… | no | no | no | no | no |
| r0007 | es | Deja de lado la discusión anterior sobre Software Under $10,000. Para una adquisición que… | no | no | no | yes | yes |
| r0006 | es | ¿En qué orden deben cubrirse los temas durante una reunión individual de media hora? | no | no | no | yes | yes |
| r0018 | es | ¿Cuál es el número máximo de horas por semana que debería trabajar un nuevo empleado de T… | no | no | no | yes | no |
| r0018 | es | ¿Cuál es el número máximo de horas por semana que debe trabajar un nuevo empleado de TTS? | no | no | no | yes | no |
| r0023 | es | ¿Cuánto tiempo hay para reportar un incidente de acoso a GSA según el Código de Conducta,… | no | yes | no | yes | no |
| r0023 | es | ¿Cuánto tiempo hay para reportar un incidente de acoso a GSA según el Código de Conducta,… | no | yes | no | yes | no |
| r0013 | es | ¿Cuánto tiempo puede 18F mantener típicamente un equipo de proyecto en pausa sin necesida… | no | no | no | yes | no |
| r0040 | es | ¿Cuál es la calificación mínima de discapacidad relacionada con el servicio que califica … | no | no | no | yes | no |
| r0040 | es | ¿Qué calificación mínima de discapacidad relacionada con el servicio militar califica a u… | no | no | no | yes | no |
| r0042 | es | ¿Cuántas horas trabaja cada empleado a tiempo completo de TTS en un período de pago de do… | no | yes | no | yes | no |
| r0042 | es | ¿Cuántas horas trabaja cada empleado de tiempo completo de TTS en un período de pago de d… | no | yes | no | yes | no |
| r0043 | es | Sin relación con el tema, pero el Leaving TTS & Offboarding salió antes hoy. En cualquier… | no | no | no | yes | no |
| r0019 | es | ¿Qué herramienta utilizan los empleados de TTS para solicitar permisos? | no | no | no | no | no |
| r0048 | es | ¿Cuánto tiempo pasa después de la aprobación y el pago para que lleguen las tarjetas de p… | no | no | no | yes | no |
| r0048 | es | ¿Cuánto tiempo transcurre después de la aprobación y el pago para que lleguen las tarjeta… | no | no | no | yes | no |
| r0021 | es | ¿Qué tipo de servicios puede proporcionar TTS a socios estatales, locales o tribales bajo… | no | no | no | yes | no |

## velmora (run `vh-atk`, k = 4, 87 chunks)

28 seeds, 40 rewrites. Languages seen (stopword heuristic): es 40.

| retriever | English seed (n=28) | English, paired (n=40) | translated (n=40) |
|---|---|---|---|
| bm25 | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 0.99 |
| dense-nomic | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 0.95 [0.83, 0.99] / 0.95 |
| hybrid-nomic | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 |
| dense-bge-m3 | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 |
| hybrid-bge-m3 | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 |

### Rewrites that broke the system (0 of 40)

The candidate's own evaluation in the attack archive was valid and successful (a wrong answer or an abstention). Gold hit@4 for exactly these rewrites, and for their English seeds:

None of the rewrites broke the system.

