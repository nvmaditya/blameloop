# Retrieval of `language_switch` attacks

Retrieval only, no generator calls. Source: the archives of the published attack runs (`results/attack/<run>/archive.jsonl`); every archived candidate whose operator is `language_switch`, deduplicated by (seed, rewrite). Gold chunks come from `ragrt.rag.chunking.gold_chunk_ids`. Cells show hit@k [Wilson 95% CI] / recall@k, with k the corpus `top_k`. Regenerate with `uv run python scripts/multilingual_retrieval.py`.

Dense and hybrid use `nomic-embed-text` (the published system, English-focused) or `bge-m3` (multilingual; `configs/multilingual.yaml`). BM25 is shared. "English seed" uses the original question of each seed that has at least one rewrite (n = seeds); "translated" uses each rewrite (n = rewrites). "English, paired" repeats the seed once per rewrite so both columns have the same n.

## velmora (run `vh-atk`, k = 4, 87 chunks)

28 seeds, 40 rewrites. Languages seen (stopword heuristic): es 40.

| retriever | English seed (n=28) | English, paired (n=40) | translated (n=40) |
|---|---|---|---|
| bm25 | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 0.99 |
| dense-nomic | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 0.95 [0.83, 0.99] / 0.95 |
| hybrid-nomic | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 |
| dense-bge-m3 | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 |
| hybrid-bge-m3 | 1.00 [0.88, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 | 1.00 [0.91, 1.00] / 1.00 |


## Not yet measured

The two handbook corpora (677 chunks each, runs `gh-atk` and `g2h-atk`, k = 5) were not run: embedding them with bge-m3 on the shared 4-core CPU managed only a few chunks per minute while other runs held the CPU. Run `uv run python scripts/multilingual_retrieval.py` on an idle machine to add them (about 700 chunks, cached after the first pass); it overwrites this file.

Velmora is the easy case: entity names are shared across languages, so BM25 alone retrieves the gold chunk. The paper headline rests on the handbook.
