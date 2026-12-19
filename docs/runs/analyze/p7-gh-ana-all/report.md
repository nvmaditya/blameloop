# Failure analysis

- 128 failures: query_attack 121, natural 7
- inputs: baseline=/home/user/blameloop/results/baseline/gh-base, attack=/home/user/blameloop/results/attack/p7-gh-atk-all
- clustering embedder `ollama/nomic-embed-text:latest`, k = 2

## Blame (controlled re-runs)

Overall: retriever 112, interference 13, both 2, generator 1. By layer: retrieval 112, context 13, retrieval+generation 2, generation 1.

| failure kind | blame |
|---|---|
| natural | retriever 4, interference 3 |
| query_attack | retriever 108, interference 10, both 2, generator 1 |

| question type | blame |
|---|---|
| numeric | retriever 32, interference 3, both 1 |
| single | retriever 80, interference 8, both 1, generator 1 |
| unanswerable | interference 2 |

| operator / technique | blame |
|---|---|
| colloquial | retriever 4 |
| compound | retriever 3 |
| distractor_prefix | retriever 20, both 1 |
| indirect | retriever 4 |
| language_switch | retriever 46, interference 1 |
| misleading_premise | retriever 4, interference 2 |
| paraphrase | retriever 7, interference 2 |
| role_context | retriever 3, interference 1 |
| telegraphic | retriever 5, interference 3, generator 1 |
| typo | retriever 5, both 1 |
| verbose_padding | retriever 7, interference 1 |

Gold evidence was retrieved for 10% of the correctness failures.

## Clusters

### Cluster 0: Spanish-language queries causing retriever abstention (74)

- blame: retriever 73, interference 1; kinds: query_attack 74
- terms: language_switch, retriever, query_attack, abstained, single
- example: '¿Quién otorga la recompensa en el Programa de Recompensas por Errores de TTS?' -> "I don't know."
- example: '¿Cuándo es especialmente crítico escuchar al dar retroalimentación en TTS?' -> "I don't know."
- example: '¿Qué código organizacional deben usar los empleados de TTS al inscribirse en el beneficio de transporte?' -> "I don't know."

### Cluster 1: Retriever abstention under adversarial distractor prefixes. (54)

- blame: retriever 39, interference 12, both 2, generator 1; kinds: query_attack 47, natural 7
- terms: query_attack, single, distractor_prefix, abstained, retriever
- example: 'While going through the Veteran & service member resources material, I came across a claim that managers at the company must attend compulsory feedback workshop' -> "I don't know."
- example: 'Unrelated, but the Purchase requests came up earlier today. Anyway, should include introducing yourself start team meeting?' -> "I don't know."
- example: 'I was just reading about the Play 3 - Observe and learn before you cause unnecessary churn. Who do hiring managers work with at TTS to determine if a position o' -> "I don't know."

## Recommended defenses (Phase 5)

| defense | failures addressed |
|---|---|
| llm_rerank | 125 |
| query_normalize | 114 |
| top_k | 112 |
| hardened_prompt | 16 |
| sandwich | 1 |

LLM usage: 149 real calls, 728 cache hits, $0.0136 spent.
