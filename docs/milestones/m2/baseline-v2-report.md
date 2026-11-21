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

Overall: **0.911** [0.859, 0.945] (154/169)

| question type | accuracy | n |
|---|---|---|
| single | 0.983 [0.909, 0.997] | 58 |
| numeric | 0.987 [0.932, 0.998] | 79 |
| multihop | 0.143 [0.040, 0.399] | 14 |
| comparison | 0.875 [0.529, 0.978] | 8 |
| unanswerable | 1.000 [0.722, 1.000] | 10 |

Labels: {'correct': 154, 'abstained': 10, 'incorrect': 5}. Decided by: {'rule': 156, 'judge': 13}. Abstained on answerable questions: 0.063 (10/159).

## RAGAS-style metrics (mean, 95% bootstrap CI)

| metric | mean | n |
|---|---|---|
| faithfulness | 0.943 [0.930, 0.956] | 148 |
| answer_relevancy | 0.821 [0.811, 0.832] | 148 |
| context_precision | 0.881 [0.837, 0.921] | 159 |

## LLM usage

719 real calls, 106 cache hits, 193515 prompt + 38692 completion tokens, $0.0000 spent.
