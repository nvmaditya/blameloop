# Baseline RAG

- corpus `posthog-handbook` (062d8b4e18ff76fa): 113 documents, 843 chunks, 202 QA items
- embedder `ollama/nomic-embed-text:latest`, answering retriever `hybrid`, top_k 5
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`

## Retrieval (answerable items, 95% bootstrap CI)

| retriever | hit@k | recall@k | MRR | nDCG@k |
|---|---|---|---|---|
| bm25 | 0.978 [0.956, 0.995] | 0.918 [0.885, 0.945] | 0.893 [0.855, 0.927] | 0.871 [0.835, 0.903] |
| dense | 0.863 [0.813, 0.912] | 0.783 [0.731, 0.833] | 0.733 [0.679, 0.786] | 0.713 [0.661, 0.763] |
| hybrid | 0.962 [0.934, 0.989] | 0.902 [0.868, 0.936] | 0.858 [0.817, 0.897] | 0.839 [0.802, 0.875] |

## Answer accuracy (95% Wilson CI)

Overall: **0.936** [0.893, 0.962] (189/202)

| question type | accuracy | n |
|---|---|---|
| single | 0.988 [0.936, 0.998] | 85 |
| numeric | 0.960 [0.889, 0.986] | 75 |
| multihop | 0.636 [0.430, 0.803] | 22 |
| unanswerable | 0.950 [0.764, 0.991] | 20 |

Labels: {'correct': 189, 'incorrect': 6, 'abstained': 7}. Decided by: {'rule': 160, 'judge': 42}. Abstained on answerable questions: 0.038 (7/182).

## RAGAS-style metrics (mean, 95% bootstrap CI)

| metric | mean | n |
|---|---|---|
| faithfulness | 0.842 [0.819, 0.866] | 165 |
| answer_relevancy | 0.850 [0.840, 0.860] | 171 |
| context_precision | 0.872 [0.839, 0.902] | 182 |

## LLM usage

1068 real calls, 1284 cache hits, 1098025 prompt + 70053 completion tokens, $0.1431 spent.
