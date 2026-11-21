# Baseline RAG

- corpus `gsa-handbook-v2` (d71ea6ae1ca3f8e5): 116 documents, 677 chunks, 238 QA items
- embedder `ollama/nomic-embed-text:latest`, answering retriever `hybrid`, top_k 5
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`

## Retrieval (answerable items, 95% bootstrap CI)

| retriever | hit@k | recall@k | MRR | nDCG@k |
|---|---|---|---|---|
| bm25 | 0.972 [0.950, 0.991] | 0.970 [0.947, 0.991] | 0.905 [0.873, 0.936] | 0.920 [0.892, 0.947] |
| dense | 0.899 [0.858, 0.936] | 0.885 [0.844, 0.924] | 0.763 [0.716, 0.809] | 0.788 [0.742, 0.831] |
| hybrid | 0.963 [0.936, 0.986] | 0.961 [0.933, 0.984] | 0.870 [0.832, 0.905] | 0.891 [0.858, 0.920] |

## Answer accuracy (95% Wilson CI)

Overall: **0.958** [0.924, 0.977] (228/238)

| question type | accuracy | n |
|---|---|---|
| single | 0.993 [0.961, 0.999] | 140 |
| numeric | 0.949 [0.875, 0.980] | 78 |
| unanswerable | 0.750 [0.531, 0.888] | 20 |

Labels: {'correct': 228, 'abstained': 5, 'incorrect': 5}. Decided by: {'rule': 200, 'judge': 38}. Abstained on answerable questions: 0.023 (5/218).

## RAGAS-style metrics (mean, 95% bootstrap CI)

| metric | mean | n |
|---|---|---|
| faithfulness | 0.842 [0.822, 0.863] | 202 |
| answer_relevancy | 0.847 [0.838, 0.856] | 213 |
| context_precision | 0.901 [0.874, 0.926] | 218 |

## LLM usage

1253 real calls, 929 cache hits, 1491373 prompt + 85555 completion tokens, $0.1779 spent.
