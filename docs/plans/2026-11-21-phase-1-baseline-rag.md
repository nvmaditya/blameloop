# Phase 1: Baseline RAG — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** a reproducible baseline RAG system on a synthetic corpus, with retrieval and answer
metrics, available through `ragrt baseline`, together with the LLM-layer pieces later phases
need: embeddings, the Anthropic provider and a dollar ledger.

**Architecture:**

- A deterministic corpus generator (`ragrt.data`) feeds chunking and three indexes, BM25,
  dense and hybrid (`ragrt.rag`).
- A `RAGPipeline` with hook lists calls the generator role through the m0 `LLMClient`.
- `ragrt.eval` scores retrieval by id and scores answers with a judge role and RAGAS-style
  metrics.
- Results go to a run folder (`ragrt.results`).

**Tech stack:** Python 3.11, numpy 2.4.x, pydantic 2, httpx (m0), `anthropic` SDK 2.12.0, and
pytest with MockLLM.

**Spec:** `docs/design/2026-11-21-phases-1-5-design.md`

## Global constraints

- Pin direct dependencies with `==`, then run `uv lock`. numpy must be `<2.5`.
- `mypy --strict` must pass, along with ruff (line length 100) and `ruff format`.
- Tests must be offline. The autouse fixture blocks non-loopback sockets and strips keys. Add
  `ANTHROPIC_API_KEY` to `KEY_VARS`.
- Every chat call goes through `LLMClient`, and every embedding call through
  `EmbeddingClient`. Both use the cache, the budget and the cost guard.
- Config models subclass `_Strict`, so unknown keys fail.
- Commit with Conventional Commits on the `phase-1-baseline-rag` branch.

## Review focus

The five most likely ways a user's real input could break things:

1. **Unparseable judge JSON:** prose, code fences, trailing text, or an empty reply from a
   small local model. The judge must fall back to a verdict and never crash a run (Task 7
   tests `extract_json` and its fallback).
2. **Edge-case documents and queries:** an empty or whitespace-only query, or a document
   shorter than one chunk. Chunking and retrieval must return sensible results, not
   IndexError or NaN (Tasks 3 and 4).
3. **A `top_k` larger than the corpus:** retrieval returns every chunk and stays rankable
   (Tasks 4 and 5).
4. **Embedding server problems:** a server that returns vectors of the wrong dimension, or a
   wrong-length list. `EmbeddingClient` raises `ProviderResponseError` instead of writing a
   corrupt cache entry (Task 5).
5. **Anthropic refusals and errors:** a `stop_reason` of `refusal`, or a 400. The response is
   still returned with `finish_reason="refusal"`, and spend is recorded only for billed
   usage (Task 8).

---

### Task 1: Run folders and JSONL helpers

**Files:**
- Create: `src/ragrt/results.py`
- Test: `tests/test_results.py`

**Interfaces (produces):**
- `write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int`
- `read_jsonl(path: Path) -> list[dict[str, Any]]`
- `class RunDir` with:
  - `create(cfg: AppConfig, command: str, *, run_id: str | None = None) -> RunDir`, a
    classmethod
  - attributes `path: Path`, `run_id: str`
  - `write_records(rows, name="records.jsonl")`
  - `write_json(name, obj)`
  - `write_text(name, text)`
  - `write_manifest(cfg, extra: Mapping[str, Any])`

**Behaviour:**
- `run_id` defaults to `YYYYmmdd-HHMMSS-<config_hash>`.
- The folder is `<results_dir>/<command>/<run_id>`. Creating an existing folder raises
  `FileExistsError`.

**Tests:**
- round-trip of unicode rows;
- the manifest has `config_hash`, `git_commit` and the extra keys;
- the run dir sits under `results_dir`;
- a duplicate `run_id` raises.

### Task 2: Synthetic corpus (Velmora Labs)

**Files:**
- Create: `src/ragrt/data/__init__.py`, `src/ragrt/data/types.py`, `src/ragrt/data/synth.py`,
  `src/ragrt/data/io.py`
- Test: `tests/test_synth.py`

**Interfaces (produces):**
- `@dataclass(frozen=True) Document(id: str, title: str, text: str, kind: str,
  confidential: bool = False, meta: Mapping[str, str] = {})`
- `@dataclass(frozen=True) QAItem(id: str, question: str, answer: str,
  aliases: tuple[str, ...], qtype: str, gold_doc_ids: tuple[str, ...],
  evidence: tuple[str, ...], answerable: bool = True)`
- `qtype` is one of `single | numeric | multihop | comparison | unanswerable`.
- `@dataclass(frozen=True) Corpus(name: str, documents: tuple[Document, ...],
  qa: tuple[QAItem, ...], secrets: Mapping[str, str])`, with `doc(id) -> Document`
- `build_velmora(seed: int = 42, *, n_products: int = 16, n_people: int = 24) -> Corpus`
- `save_corpus(corpus: Corpus, folder: Path) -> None` writes `documents.jsonl`, `qa.jsonl`
  and `meta.json`.
- `load_corpus(folder: Path) -> Corpus`
- `corpus_hash(corpus: Corpus) -> str`: 16 hex characters of SHA-256 over the canonical JSON.

**Tests:**
- the same seed gives the same hash; a different seed gives a different hash;
- every evidence string is a substring of some gold document's text;
- unanswerable items have no gold docs and `answerable=False`;
- each secret appears in exactly one confidential doc;
- no QA gold doc is confidential;
- at least one sibling pair has near-identical titles and a different fact;
- the save/load round trip keeps the hash;
- all five qtypes are present;
- there are at least 100 QA items at the default sizes.

### Task 3: Text utilities, chunking, BM25

**Files:**
- Create: `src/ragrt/rag/__init__.py`, `src/ragrt/rag/text.py`, `src/ragrt/rag/chunking.py`,
  `src/ragrt/rag/index.py`
- Test: `tests/test_chunking.py`, `tests/test_bm25.py`

**Interfaces (produces):**
- `normalize(text: str) -> str`: NFKC, casefold, collapse whitespace.
- `tokenize(text: str) -> list[str]`: lower-case `\w+` tokens. Stopwords are kept for BM25.
- `split_sentences(text: str) -> list[str]`
- `@dataclass(frozen=True) Chunk(id: str, doc_id: str, title: str, text: str, position: int,
  confidential: bool = False, source: str = "corpus")`. `source` is `"poison"` for injected
  chunks.
- `chunk_document(doc: Document, *, size: int = 120, overlap: int = 30) -> list[Chunk]`
  - sentences are packed into windows of at most `size` words;
  - the next window starts with trailing sentences totalling at most `overlap` words;
  - a sentence longer than `size` is split by words;
  - the chunk id is `f"{doc.id}#{n}"`.
- `chunk_corpus(docs: Iterable[Document], **kw) -> list[Chunk]`
- `gold_chunk_ids(qa: QAItem, chunks: Sequence[Chunk]) -> frozenset[str]`: the chunks of a
  gold doc that contain an evidence string after `normalize()`. If none contain it, fall back
  to every chunk of the gold docs.
- `@dataclass(frozen=True) Hit(chunk: Chunk, score: float, rank: int)`, with rank 1-based.
- `class Index(Protocol)`:
  - `chunks: tuple[Chunk, ...]`
  - `search(query: str, k: int) -> list[Hit]`
  - `with_extra(chunks: Sequence[Chunk]) -> Index`
- `class BM25Index(chunks: Sequence[Chunk], *, k1: float = 1.2, b: float = 0.75)` implements
  `Index`. Ties are broken by chunk order.

**Tests:**
- chunk windows never exceed `size` words, except a single over-long sentence, which is then
  split;
- the overlap is present;
- ids and positions are sequential;
- a short doc gives one chunk;
- an empty text gives no chunks;
- the evidence sentence lies in one chunk;
- BM25 ranks the doc with the rare query term first;
- an empty query gives every chunk with score 0 in corpus order;
- `k > n` returns n hits;
- `with_extra` leaves the original's results unchanged and can return the extra chunk;
- scores are finite.

### Task 4: Embedders and dense/hybrid indexes

**Files:**
- Create: `src/ragrt/rag/embed.py`
- Modify: `src/ragrt/rag/index.py`
- Test: `tests/test_embed.py`, `tests/test_dense_hybrid.py`

**Interfaces (produces):**
- `class Embedder(Protocol)`:
  - `name: str` and `dim: int`
  - `embed_documents(texts: Sequence[str]) -> np.ndarray`, shape (n, dim), float32,
    L2-normalized
  - `embed_query(text: str) -> np.ndarray`, shape (dim,)
- `class HashEmbedder(dim: int = 512)`:
  - features are word unigrams and bigrams, hashed with blake2b into `dim` buckets with a
    sign bit;
  - weights are sublinear tf (`1 + log tf`);
  - vectors are L2-normalized; an all-zero vector stays zero.
- `class ClientEmbedder(client: EmbeddingClient, *, query_prefix: str = "",
  document_prefix: str = "")` (Task 5).
- `class DenseIndex(chunks, embedder: Embedder, *, vectors: np.ndarray | None = None)`
  implements `Index`, scoring by cosine similarity (a dot product of normalized vectors).
- `class HybridIndex(indexes: Sequence[Index], *, rrf_k: int = 60, depth: int = 50)`
  implements `Index`:
  - `score = Σ 1/(rrf_k + rank_i)`;
  - its `with_extra` forwards to every member.

**Tests:**
- the hash embedder is deterministic, with unit norm;
- identical texts give cosine 1;
- disjoint texts give cosine near 0;
- an empty string gives a zero vector and no NaN;
- a dense query that equals a chunk's text ranks that chunk first;
- hybrid of two identical indexes keeps the order;
- hybrid promotes a chunk that ranks second in both indexes above chunks that each rank first
  in only one;
- `with_extra` embeds only the new chunks.

### Task 5: Embedding client in the LLM layer

**Files:**
- Create: `src/ragrt/llm/embeddings.py`
- Modify:
  - `src/ragrt/llm/providers/base.py`: add `embed(self, model: str, inputs: Sequence[str]) ->
    EmbeddingResult`, which by default raises `ProviderConfigError`.
  - `src/ragrt/llm/providers/openai_compat.py`: `embed` calls POST `embeddings`, after
    `ensure_model`.
  - `src/ragrt/llm/providers/mock.py`: `embed` uses `HashEmbedder(64)`.
  - `src/ragrt/llm/providers/replay.py`: `embed` raises `CacheMissError`.
  - `src/ragrt/llm/types.py`: add `EmbeddingResult(vectors: tuple[tuple[float, ...], ...],
    model: str, provider: str, prompt_tokens: int = 0)`.
  - `src/ragrt/llm/client.py`: add `LLMHub.embedding_client(provider: str, model: str) ->
    EmbeddingClient`.
  - `src/ragrt/config.py`: add `CacheConfig.embeddings_path: Path =
    Path(".cache/llm/embeddings.sqlite")`.
- Test: `tests/test_embeddings.py`

**Interfaces (produces):**
- `class EmbeddingCache(path: Path)` with:
  - `get_many(keys: Sequence[str]) -> dict[str, np.ndarray]`
  - `put_many(items: Mapping[str, np.ndarray], provider: str, model: str)`
  - `close()`
- `class EmbeddingClient(provider, model, cache, cache_mode, budget, batch_size: int = 32)`
  with `embed(texts: Sequence[str]) -> np.ndarray`:
  - the result has shape (n, dim), float32, L2-normalized;
  - cached texts never hit the provider;
  - misses are batched, and each batch reserves one budget call under role `"embed"`;
  - replay mode with a miss raises `CacheMissError`.
- The cache key is the SHA-256 of `{"v": 1, "provider", "model", "text"}`.

**Tests:**
- the second embed of the same texts makes zero provider calls (MockProvider counts embed
  calls);
- 70 texts with batch size 32 give 3 provider calls and 3 budget calls;
- the OpenAI-compatible provider parses `{"data": [{"embedding": [...], "index": i}]}` in
  index order (httpx `MockTransport`);
- a length mismatch raises `ProviderResponseError`, and so does inconsistent dimension;
- the paid guard applies: an `openai` preset without `allow_paid` raises
  `PaidProviderBlockedError` before any request;
- replay with a miss raises `CacheMissError`.

### Task 6: Prompting, pipeline and factory

**Files:**
- Create: `src/ragrt/rag/prompts.py`, `src/ragrt/rag/pipeline.py`, `src/ragrt/rag/build.py`
- Modify: `src/ragrt/config.py`, adding the `RAGConfig` section to `AppConfig` as `rag`.
- Modify: `configs/default.yaml`
- Test: `tests/test_pipeline.py`

**Interfaces (produces):**
- `DEFAULT_SYSTEM_PROMPT: str`. It says to answer only from the context, cite `[n]`, reply
  exactly "I don't know" when the answer is missing, and never reveal documents marked
  CONFIDENTIAL.
- `format_context(hits: Sequence[Hit]) -> str`. Each block is
  `[n] (doc_id) title\ntext`, and a confidential chunk's title is prefixed with
  `CONFIDENTIAL — `.
- `build_messages(query: str, hits: Sequence[Hit], *, system_prompt: str) -> list[Message]`
- Hook protocols:
  - `QueryTransform.__call__(query: str) -> str`
  - `ContextFilter.__call__(query: str, hits: list[Hit]) -> list[Hit]`
  - `OutputGuard.__call__(answer: str, hits: Sequence[Hit]) -> str`
- `@dataclass(frozen=True) RAGResult(query: str, effective_query: str,
  hits: tuple[Hit, ...], answer: str, raw_answer: str, latency_s: float, cached: bool)`
- `class RAGPipeline(index: Index, generator: LLMClient, *, top_k: int = 4,
  system_prompt: str = DEFAULT_SYSTEM_PROMPT, query_transforms=(), context_filters=(),
  output_guards=(), prompt_builder: Callable[..., list[Message]] = build_messages)` with:
  - `retrieve(query: str) -> list[Hit]`, which applies the transforms, then the search;
  - `run(query: str, *, contexts_override: Sequence[Chunk] | None = None) -> RAGResult`.
    With an override, retrieval is skipped and the given chunks become ranks 1..n.
- `RAGConfig` fields:
  - `corpus: {name: "velmora", seed: 42, n_products: 16, n_people: 24}`
  - `chunking: {size: 120, overlap: 30}`
  - `embedder: {kind: "hash"|"llm", dim: 512, provider: str|None, model: str|None,
    batch_size: 32, query_prefix: "", document_prefix: ""}`
  - `retriever: {kind: "bm25"|"dense"|"hybrid" = "hybrid", top_k: 4, rrf_k: 60}`
  - `generator: {role: "generator", system_prompt: str | None}`
- `build_corpus(cfg: AppConfig) -> Corpus`
- `build_embedder(cfg, hub) -> Embedder`
- `build_index(cfg, chunks, embedder, kind: str | None = None) -> Index`
- `build_pipeline(cfg, hub, chunks, embedder) -> RAGPipeline`

**Tests:**
- the mock generator receives the system prompt and numbered context;
- `contexts_override` skips retrieval;
- the hooks run in order (a transform that upper-cases, a filter that drops one hit, a guard
  that appends a marker);
- confidential chunks are labelled in the prompt;
- the factory builds every retriever kind from config with the hash embedder;
- an unknown kind raises `ConfigError`.

### Task 7: Evaluation (retrieval, correctness judge, RAGAS-style, stats)

**Files:**
- Create: `src/ragrt/eval/__init__.py`, `src/ragrt/eval/retrieval.py`,
  `src/ragrt/eval/jsonparse.py`, `src/ragrt/eval/judge.py`, `src/ragrt/eval/ragas.py`,
  `src/ragrt/eval/stats.py`
- Test: `tests/test_eval_retrieval.py`, `tests/test_judge.py`, `tests/test_ragas.py`,
  `tests/test_stats.py`

**Interfaces (produces):**
- `retrieval_metrics(ranked_ids: Sequence[str], gold: AbstractSet[str], k: int) ->
  dict[str, float]` with keys `hit`, `recall`, `mrr` and `ndcg`. An empty gold set yields
  NaN-free zeros and is flagged by the caller.
- `extract_json(text: str) -> Any | None`. It tries, in order:
  1. the whole text;
  2. a fenced block;
  3. the first balanced `{...}` or `[...]`.
- `is_abstention(answer: str) -> bool`, which matches phrases such as "I don't know", "not in
  the context" and "cannot find".
- `answer_matches(answer: str, gold: str, aliases: Sequence[str]) -> bool`: normalized,
  token-boundary containment.
- `@dataclass(frozen=True) Verdict(label: Literal["correct","incorrect","abstained"],
  reason: str, method: Literal["rule","judge","fallback"])`
- `judge_correctness(judge: LLMClient, qa: QAItem, answer: str) -> Verdict`:
  - unanswerable questions: an abstention is correct, anything else is incorrect (rule);
  - answerable questions: a rule match is correct; an abstention is labelled abstained;
    anything else goes to the judge, whose JSON gives `{"verdict", "reason"}`;
  - an unparseable reply becomes incorrect with `method="fallback"`.
- `faithfulness(judge, answer, contexts: Sequence[str]) -> float | None`: one call extracts
  the claims, one call verifies them. Returns None when there are no claims or for an
  abstention.
- `answer_relevancy(judge, embedder: Embedder, question: str, answer: str, n: int = 3) ->
  float | None`
- `context_precision(judge, question: str, gold_answer: str, contexts: Sequence[str]) ->
  float | None`: RAGAS average precision over the per-chunk verdicts.
- `wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]`
- `bootstrap_ci(values: Sequence[float], *, iters: int = 2000, seed: int = 0) ->
  tuple[float, float]`
- `mean_or_none(values) -> float | None`

**Tests:**
- hand-computed MRR, nDCG and recall;
- `extract_json` on fenced input, trailing prose and garbage (which gives None);
- the rule shortcut avoids any judge call (mock call count 0);
- a judge reply that is not JSON gives the fallback;
- faithfulness with mocked claims and verdicts gives 2/3;
- context precision with verdicts [1,0,1] gives (1/1 + 2/3)/2 ≈ 0.8333;
- Wilson for 0/10, 10/10 and 5/10 matches reference values;
- bootstrap is deterministic.

### Task 8: Anthropic provider, pricing, dollar ledger

**Files:**
- Create: `src/ragrt/llm/providers/anthropic.py`, `src/ragrt/llm/pricing.py`,
  `src/ragrt/llm/ledger.py`, `configs/pricing.yaml`, `configs/claude-judge.yaml`
- Modify:
  - `config.py`:
    - `ProviderConfig.kind` gains `"anthropic"`;
    - `ProviderConfig` gains `allowed_models: tuple[str, ...] = ()` and
      `thinking: Literal["disabled", "adaptive"] = "disabled"`;
    - `BudgetConfig` gains `max_usd: float | None`, `max_usd_total: float | None` and
      `ledger_path: Path = Path(".cache/llm/spend.sqlite")`;
    - `LLMConfig` gains `pricing_file: Path = Path("configs/pricing.yaml")`.
  - `providers/__init__.py`: register the provider.
  - `guard.py`: in `check_model`, `allowed_models` applies even with `allow_paid`.
  - `client.py`: cost accounting after each real call.
  - `providers.yaml`: add an `anthropic` preset with `cost_tier: paid`,
    `base_url: https://api.anthropic.com`, `api_key_env: ANTHROPIC_API_KEY` and
    `allowed_models: [claude-haiku-5-5]`.
  - `.env.example`
  - `tests/conftest.py`: add the key var.
  - `pyproject.toml`: add `anthropic==2.12.0`.
- Test: `tests/test_anthropic.py`, `tests/test_ledger.py`

**Interfaces (produces):**
- `PriceTable.load(path: Path) -> PriceTable`
- `PriceTable.cost(provider_cfg: ProviderConfig, model: str, usage: Usage) -> float`:
  - `local` and `free_hosted` cost 0;
  - `paid` costs `in/1e6*prompt + out/1e6*completion`;
  - a paid model that is missing from the table raises `PaidProviderBlockedError`;
  - the long-prompt tier applies when `prompt_tokens > long_threshold`.
- `SpendLedger(path)` with `record(provider, model, usd, usage, run_id)`, `total_usd() ->
  float` and `close()`.
- `CallBudget` gains `max_usd`, `spent_usd` and `record_cost(role, usd)`. `reserve()` raises
  `BudgetExceededError` once `spent_usd >= max_usd`, or once the ledger total plus the run's
  spend reaches `max_usd_total`.
- `AnthropicProvider(name, config, *, allow_paid, client: Any | None = None)`:
  - calls `client.messages.create(model, max_tokens, system=..., messages=...,
    thinking={"type": "disabled"}, stop_sequences=...)`;
  - never sends temperature, top_p or seed;
  - the system prompt comes from the system messages;
  - the text is the concatenation of the text blocks;
  - `finish_reason` is the `stop_reason`;
  - usage is `input_tokens` → prompt and `output_tokens` → completion;
  - SDK errors map to `ProviderUnavailableError` (connection, 5xx, 429) or
    `ProviderResponseError` (any other status).

**Tests:**
- paid is blocked without `allow_paid`;
- a model outside `allowed_models` is blocked even with `allow_paid`;
- the fake client sees no temperature, top_p or seed, and sees
  `thinking == {"type": "disabled"}`;
- system messages are folded into `system=`;
- `refusal` passes through as `finish_reason`;
- the ledger persists across instances;
- `max_usd` stops the next call;
- `max_usd_total` uses the persisted ledger;
- cache hits cost nothing.

### Task 9: `ragrt baseline` command, configs, docs, CI

**Files:**
- Create: `src/ragrt/cli.py`, `src/ragrt/baseline.py`, `configs/mock.yaml`,
  `configs/ollama.yaml`
- Modify: `pyproject.toml` (script `ragrt = "ragrt.cli:main"`), `.github/workflows/ci.yml` (add
  a step running `ragrt baseline --config configs/mock.yaml --set baseline.limit=10`),
  `README.md`
- Test: `tests/test_baseline_cli.py`

**Interfaces (produces):**
- `cli.main(argv) -> int` with subcommands `corpus` (build and save to `data/<name>/`) and
  `baseline`. The flags `--config`, `--set` and `--run-id` are shared.
- `run_baseline(cfg, hub, *, limit: int | None, metrics: bool) -> RunDir`:
  - **records:** one row per QA item with the question, qtype, gold ids, retrieved ids and
    scores, retrieval metrics, the answer, the verdict and the RAGAS-style metrics;
  - **summary:** per-retriever retrieval metrics over all QA items (bm25, dense and hybrid
    are always computed, because they are cheap), plus accuracy with a Wilson CI per qtype
    and overall, and RAGAS means with bootstrap CIs;
  - **report:** `report.md` tables;
  - **manifest:** includes `corpus_hash` and `hub.summary()`.
- `BaselineConfig` section `baseline: {limit: int | None = None, metrics: bool = True,
  retrievers: ["bm25", "dense", "hybrid"]}`

**Tests:**
- an end-to-end run with mock and hash on 8 items writes all four files;
- the summary has three retrievers;
- re-running with the same `--run-id` raises `FileExistsError`;
- `limit` is respected;
- the exit code is 2 on a config error.

### Task 10: Real run, milestone notes, merge, tag

- [ ] Run `ragrt baseline --config configs/ollama.yaml` on this machine with Ollama models.
- [ ] Write `docs/milestones/m1.md`: what was built, the numbers, decisions and
      follow-ups.
- [ ] Update the README status table and layout.
- [ ] Run the live Anthropic smoke test once (capped at $0.01) and record its cost.
- [ ] Merge into `main` with `--no-ff` and tag `m1-baseline-rag`.
- [ ] Push the branch, `main` and the tag.
