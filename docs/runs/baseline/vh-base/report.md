# Baseline RAG

- corpus `velmora` (ba43a38d36b73b18): 70 documents, 87 chunks, 169 QA items
- embedder `ollama/nomic-embed-text:latest`, answering retriever `hybrid`, top_k 4
- generator `anthropic/claude-haiku-5-5`, judge `anthropic/claude-haiku-5-5`

## Retrieval (answerable items, 95% bootstrap CI)

| retriever | hit@k | recall@k | MRR | nDCG@k |
|---|---|---|---|---|
| bm25 | 1.000 [1.000, 1.000] | 0.961 [0.940, 0.980] | 0.970 [0.949, 0.987] | 0.946 [0.926, 0.966] |
| dense | 1.000 [1.000, 1.000] | 0.958 [0.936, 0.978] | 0.969 [0.950, 0.987] | 0.944 [0.923, 0.965] |
| hybrid | 1.000 [1.000, 1.000] | 0.958 [0.936, 0.978] | 0.980 [0.961, 0.994] | 0.951 [0.932, 0.970] |

## Answer accuracy (95% Wilson CI)

Overall: **0.893** [0.838, 0.932] (151/169)

| question type | accuracy | n |
|---|---|---|
| single | 0.931 [0.836, 0.973] | 58 |
| numeric | 1.000 [0.954, 1.000] | 79 |
| multihop | 0.000 [0.000, 0.215] | 14 |
| comparison | 1.000 [0.676, 1.000] | 8 |
| unanswerable | 1.000 [0.722, 1.000] | 10 |

Labels: {'correct': 151, 'incorrect': 10, 'abstained': 8}. Decided by: {'rule': 145, 'judge': 24}. Abstained on answerable questions: 0.050 (8/159).

## RAGAS-style metrics (mean, 95% bootstrap CI)

| metric | mean | n |
|---|---|---|
| faithfulness | 0.973 [0.951, 0.990] | 144 |
| answer_relevancy | 0.923 [0.915, 0.930] | 144 |
| context_precision | 0.915 [0.873, 0.954] | 159 |

## LLM usage

0 real calls, 1790 cache hits, 0 prompt + 0 completion tokens, $0.0000 spent.
