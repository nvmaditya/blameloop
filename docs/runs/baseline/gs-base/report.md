# Baseline RAG

- corpus `gsa-handbook` (f38c3584dd8dfa2a): 116 documents, 677 chunks, 232 QA items
- embedder `ollama/nomic-embed-text:latest`, answering retriever `hybrid`, top_k 5
- generator `anthropic-sonnet/claude-sonnet-5-5`, judge `anthropic/claude-haiku-5-5`

## Retrieval (answerable items, 95% bootstrap CI)

| retriever | hit@k | recall@k | MRR | nDCG@k |
|---|---|---|---|---|
| bm25 | 0.972 [0.948, 0.991] | 0.967 [0.941, 0.988] | 0.923 [0.890, 0.952] | 0.931 [0.902, 0.957] |
| dense | 0.915 [0.877, 0.948] | 0.899 [0.858, 0.934] | 0.802 [0.757, 0.846] | 0.818 [0.776, 0.857] |
| hybrid | 0.962 [0.934, 0.986] | 0.962 [0.934, 0.986] | 0.889 [0.854, 0.924] | 0.904 [0.873, 0.934] |

## Answer accuracy (95% Wilson CI)

Overall: **0.961** [0.928, 0.979] (223/232)

| question type | accuracy | n |
|---|---|---|
| single | 0.972 [0.929, 0.989] | 141 |
| numeric | 0.958 [0.883, 0.986] | 71 |
| unanswerable | 0.900 [0.699, 0.972] | 20 |

Labels: {'correct': 223, 'incorrect': 5, 'abstained': 4}. Decided by: {'judge': 39, 'rule': 193}. Abstained on answerable questions: 0.019 (4/212).

## RAGAS-style metrics (mean, 95% bootstrap CI)

| metric | mean | n |
|---|---|---|
| faithfulness | 0.848 [0.828, 0.869] | 197 |
| answer_relevancy | 0.838 [0.830, 0.846] | 208 |
| context_precision | 0.906 [0.878, 0.930] | 210 |

## LLM usage

0 real calls, 3064 cache hits, 0 prompt + 0 completion tokens, $0.0000 spent.
