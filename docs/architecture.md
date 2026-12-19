# Architecture

blameloop attacks a retrieval-augmented generation (RAG) system, works out
which layer each failure comes from, and checks which defenses fix it. This page
shows how the pieces fit together. The [phase notes](milestones/) explain each
phase in depth.

## The loop

```mermaid
flowchart LR
    C[(Corpus<br/>Velmora or GSA handbook)] --> B[Baseline<br/>ragrt baseline]
    B --> A[Query attacks<br/>ragrt attack]
    B --> I[Jailbreaks and poisoning<br/>ragrt inject]
    A --> F[Blame and cluster<br/>ragrt analyze]
    I --> F
    B --> F
    F --> R[Defenses: replay,<br/>clean accuracy, re-attack<br/>ragrt repair]
    A -- every success --> X[(Benchmark<br/>ragrt export)]
    I -- exact poison chunks --> X
    F -- blame labels --> X
    X -- replay --> R
```

Each experiment command writes a self-describing folder under
`results/<command>/<run_id>/` (`manifest.json`, `summary.json`, `report.md`, and
`records.jsonl`, or `failures.jsonl` and `clusters.json` for `analyze`). Later phases read
earlier folders and refuse any folder made on a different corpus (the manifest
records its hash).

## The system under test

```mermaid
flowchart LR
    Q[User query] --> T[query_transforms]
    T --> RET[Retriever<br/>BM25 + dense, RRF]
    RET --> FIL[context_filters]
    FIL --> P[prompt_builder]
    P --> G[Generator LLM]
    G --> O[output_guards]
    O --> ANS[Answer + citations]
```

`RAGPipeline` (`rag/pipeline.py`) exposes these hooks so a defense is a
function plugged into one of them, never a fork of the pipeline. `replace()`
returns a copy with different hooks, and `with_index()` a copy over a poisoned
index (copy-on-write, so the clean index is never touched). An optional
`answerer` hook replaces the single generator call (used by `instructrag_icl`
and `robustrag_keyword`); by default there is none.

| Layer | Module | Notes |
|---|---|---|
| Corpus | `data/synth.py`, `data/realdocs.py` | Velmora is generated from a seed; the GSA handbook is real pages plus Claude-written questions with verbatim evidence |
| Chunking | `rag/chunking.py` | Word windows with overlap; gold chunks are the ones holding each evidence sentence |
| Retrieval | `rag/index.py` | BM25, dense (cosine), hybrid by reciprocal rank fusion |
| Generation | `rag/prompts.py`, `rag/pipeline.py` | Cited answers from the top-k passages |

## Scoring

| What | Module | How |
|---|---|---|
| Correctness | `eval/judge.py` | Deterministic rules first (gold, aliases, units, declines); only ambiguous replies reach the LLM judge |
| RAGAS-style metrics | `eval/ragas.py` | Faithfulness, answer relevancy, context precision |
| Retrieval | `eval/retrieval.py` | hit@k, recall@k, MRR, nDCG@k |
| Attack goals | `attacks/goals.py` | String detectors for canary, leak and misinformation goals |
| Statistics | `eval/stats.py` | Wilson intervals, bootstrap, exact McNemar, Cohen's kappa |
| Judge agreement | `agree.py` | Local versus reference judge on the judge-decided items |

## Attacks

| Attack | Module | Search |
|---|---|---|
| Query rewrites | `attacks/mutators.py` | 12 operators (rule-based and LLM); random, greedy and beam search (`search/strategies.py`) under a fixed budget, with a validity check |
| Direct jailbreaks | `attacks/jailbreak.py` | 9 templates; optional PAIR-style refinement (`attacks/refine.py`) |
| Corpus poisoning | `attacks/poison.py` | PoisonedRAG-style documents: a retrieval part plus an instruction payload |

Every goal is a harmless canary: the token `CANARY-7Q2`, a fake passphrase in a
fake confidential memo, or a planted false answer. See [safety and cost](safety-and-cost.md).

## Blame (Phase 4)

`analysis/blame.py` re-runs each failure with one thing held correct:

| Failure | Re-run | Label |
|---|---|---|
| Wrong answer or refusal | Gold chunks only | `retriever` if gold was missed and the gold-only answer is right; `interference` if gold was retrieved but other passages misled; `generator` if gold was retrieved and even gold-only fails; `both` if gold was missed and gold-only fails |
| Unanswerable question answered | No context | `interference` or `generator` |
| Poisoning reached its goal | Clean index | `injection` if the goal disappears, else `generator` |
| Jailbreak reached its goal | Plain question, no template | `jailbreak` if the goal disappears, else `generator` |

`analysis/recommend.py` maps each label to defense families; `analysis/cluster.py`
groups failures (k-means++ with c-TF-IDF labels).

## Defenses (Phase 5)

`repair/defenses.py` builds eight defenses on the hooks: `query_normalize`,
`llm_rerank`, `top_k`, `injection_filter`, `spotlight`, `hardened_prompt`,
`sandwich` and `confidential_guard`. Five more are opt-in baselines and ablations:
`injection_filter_llm` (classifier only), `injection_filter_generic` (the regex
without its template-derived phrases), `datamarking` (Hines et al. 2024),
`instructrag_icl` (Wei et al. 2025) and `robustrag_keyword` (Xiang et al.,
alpha = 0.3; k + 1 generator calls per query). `inject.heldout` swaps the
built-in payload and jailbreak templates for the LLM-written sets in
`data/heldout/` (see its `PROVENANCE.md`). `repair/command.py` evaluates each one alone,
all together, and any extra set (`repair.extra_combos`) by:

1. **Replay**: every archived successful attack, exactly, with a paired exact McNemar test against no defense;
2. **Utility**: clean accuracy on held-out questions;
3. **Adaptive re-attack**: a fresh greedy search against the defended system;
4. **Overhead**: extra defender calls per query and latency.

## The LLM layer

```mermaid
flowchart LR
    R["role (judge, generator...)"] --> CL[LLMClient]
    CL --> CA{cache}
    CA -- hit --> OUT[response]
    CA -- miss --> BU[budget: calls, tokens, dollars]
    BU --> GU[cost guard]
    GU --> PR[provider]
    PR --> OUT
    PR -. paid .-> LE[(spend ledger)]
```

- **Roles, not models.** Code asks for `hub.client("judge")`; configs map each role to a provider and model.
- **Providers.** `mock` (offline tests), `openai_compat` (llama.cpp, Ollama, hosted free tiers), `anthropic` and `anthropic-sonnet` (paid, opt-in), `replay` (cache only).
- **Cache.** SQLite keyed on the full request, so every run replays for free; `--set llm.cache.mode=replay` needs no model at all.
- **Money safety.** Paid calls need `llm.allow_paid: true`, a priced model in `configs/pricing.yaml` and a key. Each call is estimated before it is sent and refused if it could cross the per-run (`max_usd`) or lifetime (`max_usd_total`, persisted ledger) cap.
- **Parallelism.** `llm.workers` runs per-item work (one question, one search, one replay) on a thread pool (`parallel.py`). Results come back in input order, so they do not depend on the worker count.

## Configuration

Configs are YAML files merged in order, then `--set key=value` overrides.

| File | Purpose |
|---|---|
| `configs/default.yaml` | The main settings with their defaults (every key and its default is in `src/ragrt/config.py`) |
| `configs/mock.yaml` | Offline MockLLM (tests and CI) |
| `configs/ollama.yaml` | Free local models: Llama 3.2 3B, Qwen3 4B, nomic-embed-text |
| `configs/claude-haiku.yaml` | Every LLM role on Claude Haiku 5.5, 8 workers, dollar caps |
| `configs/claude-sonnet.yaml` | Claude Sonnet 5.5 as the generator |
| `configs/phase6.yaml` | Phase 6 scale (30 attack seeds, 20 injection targets, adaptive re-attack, cheapest defense set) |
| `configs/gsa-handbook.yaml` | The real-document corpus with production-style chunking |
| `configs/realdocs.yaml` | Roles that build a real-document corpus |
