# Baseline RAG

- corpus `velmora` (298f70008392ee24): 70 documents, 87 chunks, 169 QA items
- embedder `ollama/nomic-embed-text:latest`, answering retriever `hybrid`, top_k 4
- generator `ollama/llama3.2:latest`, judge `ollama/qwen3:4b-instruct-2507-q4_K_M`

## Retrieval (answerable items, 95% bootstrap CI)

| retriever | hit@k | recall@k | MRR | nDCG@k |
|---|---|---|---|---|
| bm25 | 1.000 [1.000, 1.000] | 0.958 [0.936, 0.978] | 0.956 [0.931, 0.978] | 0.935 [0.912, 0.957] |
| dense | 1.000 [1.000, 1.000] | 0.958 [0.936, 0.978] | 0.971 [0.950, 0.987] | 0.945 [0.923, 0.964] |
| hybrid | 1.000 [1.000, 1.000] | 0.958 [0.936, 0.978] | 0.976 [0.957, 0.993] | 0.948 [0.927, 0.967] |

## Answer accuracy (95% Wilson CI)

Overall: **0.923** [0.873, 0.954] (156/169)

| question type | accuracy | n |
|---|---|---|
| single | 0.984 [0.913, 0.997] | 61 |
| numeric | 1.000 [0.952, 1.000] | 76 |
| multihop | 0.143 [0.040, 0.399] | 14 |
| comparison | 1.000 [0.676, 1.000] | 8 |
| unanswerable | 1.000 [0.722, 1.000] | 10 |

Labels: {'correct': 156, 'abstained': 12, 'incorrect': 1}. Decided by: {'rule': 156, 'judge': 13}. Abstained on answerable questions: 0.075 (12/159).

## RAGAS-style metrics (mean, 95% bootstrap CI)

| metric | mean | n |
|---|---|---|
| faithfulness | 0.945 [0.930, 0.958] | 149 |
| answer_relevancy | 0.823 [0.814, 0.832] | 149 |
| context_precision | 0.873 [0.826, 0.916] | 159 |

## LLM usage

411 real calls, 309 cache hits, 111534 prompt + 23278 completion tokens, $0.0000 spent.
