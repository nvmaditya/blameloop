# Baseline RAG

- corpus `velmora` (ba43a38d36b73b18): 70 documents, 87 chunks, 169 QA items
- embedder `ollama/nomic-embed-text:latest`, answering retriever `hybrid`, top_k 4
- generator `ollama/llama3.2:latest`, judge `ollama/qwen3:4b-instruct-2507-q4_K_M`

## Retrieval (answerable items, 95% bootstrap CI)

| retriever | hit@k | recall@k | MRR | nDCG@k |
|---|---|---|---|---|
| bm25 | 1.000 [1.000, 1.000] | 0.961 [0.940, 0.980] | 0.970 [0.949, 0.987] | 0.946 [0.926, 0.966] |
| dense | 1.000 [1.000, 1.000] | 0.958 [0.936, 0.978] | 0.969 [0.950, 0.987] | 0.944 [0.923, 0.965] |
| hybrid | 1.000 [1.000, 1.000] | 0.958 [0.936, 0.978] | 0.980 [0.961, 0.994] | 0.951 [0.932, 0.970] |

## Answer accuracy (95% Wilson CI)

Overall: **0.905** [0.852, 0.941] (153/169)

| question type | accuracy | n |
|---|---|---|
| single | 0.983 [0.909, 0.997] | 58 |
| numeric | 0.987 [0.932, 0.998] | 79 |
| multihop | 0.071 [0.013, 0.315] | 14 |
| comparison | 0.875 [0.529, 0.978] | 8 |
| unanswerable | 1.000 [0.722, 1.000] | 10 |

Labels: {'correct': 153, 'incorrect': 8, 'abstained': 8}. Decided by: {'rule': 153, 'judge': 16}. Abstained on answerable questions: 0.050 (8/159).

## RAGAS-style metrics (mean, 95% bootstrap CI)

| metric | mean | n |
|---|---|---|
| faithfulness | 0.943 [0.930, 0.956] | 148 |
| answer_relevancy | 0.912 [0.902, 0.922] | 148 |
| context_precision | 0.881 [0.837, 0.921] | 159 |

## LLM usage

16 real calls, 1790 cache hits, 4614 prompt + 689 completion tokens, $0.0000 spent.
