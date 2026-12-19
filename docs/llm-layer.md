# The LLM layer, models and reproducibility

Reference material moved from the README. For the overall design see [architecture](architecture.md).

## Local models (free)

| Role | Model (GGUF Q4_K_M) | Size | Why |
|---|---|---|---|
| `generator` (system under test) | Llama-3.2-3B-Instruct | ~2.0 GB | Small, widely used, fast enough for thousands of attack runs |
| `judge`, `attacker` | Qwen3-4B-Instruct-2507 | ~2.5 GB | Strongest open model of its size we can run; a *different family* from the generator, which limits judge self-preference bias |
| smoke test | Qwen2.5-0.5B-Instruct | ~0.4 GB | Runs anywhere, even CPU-only |
| embeddings | nomic-embed-text-v1.5 (Q8_0) | ~0.14 GB | Small, strong retrieval embedder; served by `llama-server --embedding` or Ollama |

Both machines download the same Hugging Face repo and file name for each model (set in
`configs/providers.yaml`). The two main models fit **together** in 8 GB of VRAM on the RTX 4070
laptop, or in M1 Pro unified memory, so the generator and judge can run as two servers side by
side.

## How LLM calls work

Every LLM call in the project goes through one layer (`ragrt.llm`):

```
role ("judge") -> LLMClient -> cache lookup -> budget check -> cost guard -> provider
```

- **Providers** (`configs/providers.yaml`): `mock`, local llama.cpp servers, LM Studio, MLX,
  Ollama, and optional hosted ones (Groq, Gemini, OpenRouter free models, OpenAI). They all
  speak the OpenAI-compatible API, so one client class covers them.
- **Roles** (`configs/default.yaml`): `generator`, `attacker`, `judge`, `defender`, `smoke`. Moving the
  judge to a stronger hosted model later is one line,
  `judge: {provider: openai, model: <model-id>}`, plus `llm.allow_paid: true`. Some reasoning
  models reject sampling parameters; list those under `omit_params` in the provider preset.
- **Cache**: SQLite, keyed on everything that can change the output (provider, model,
  messages, temperature, top_p, max_tokens, seed, ...), so re-runs cost nothing. Modes:
  - `readwrite` (the default)
  - `replay`: cache only, and a miss is an error. It needs no server, no keys and no
    `allow_paid`, so you can reproduce results offline.
  - `refresh`
  - `off`
- **Budget**: `llm.budget.max_calls` caps *real* calls per run (cache hits are free). Per-role
  caps and a token cap are optional. Requests that may already have been processed (read
  timeouts) are never retried, so one budget call means at most one billable generation.
- **Cost guard** (`src/ragrt/llm/guard.py`): **any host that is not localhost, your LAN, or a
  known free tier (Groq, Gemini, OpenRouter `:free` models) is treated as paid.** Paid needs
  `llm.allow_paid: true` **and** the key in `.env`.
- **Dollar caps** (paid providers only): every paid call is estimated before it is sent and
  refused unless it fits under `llm.budget.max_usd` (this run) and `llm.budget.max_usd_total`
  (all runs, from a persistent ledger at `.cache/llm/spend.sqlite`). Prices live in
  `configs/pricing.yaml`; an unpriced paid model is refused. The `anthropic` preset (Claude
  Haiku 5.5, `configs/claude-judge.yaml`) only allows the models in its `allowed_models`.
  Failures are charged only if the request may have run (a timeout or 5xx is charged at its
  estimate; a refused connection or a 429 is not). The caps assume one process per ledger:
  two runs at once could each have one call in flight past the lifetime check. ⚠️ A "free tier" key is only free if that
  account has **no billing enabled**. No client can check this, so the code logs a warning
  whenever it builds a free-tier provider.

Override anything from the command line, e.g. `--set llm.budget.max_calls=50`, or merge extra
YAML files with `--config configs/my-overlay.yaml`.

## Reproducibility

- Python 3.11, direct runtime and dev dependencies pinned in `pyproject.toml` (the optional `figures` extra only sets a minimum), everything resolved in `uv.lock`.
- Seeds: `project.seed` (Python/NumPy/PyTorch), plus a per-request `seed` on every LLM call.
  Repeated samples (`cache_salt`) get distinct but reproducible derived seeds.
- GPU inference is not bit-identical across CUDA and Metal, so the **response cache is the
  source of truth**: a run's cache file plus `--set llm.cache.mode=replay` reproduces the run
  exactly.
- `ragrt.runinfo.collect_run_info()` records the git commit, dirty flag, config hash (the same
  on Windows and macOS), platform and versions next to results.

## Claude models (Phase 6, paid and capped)

| Role | Model | Price per million tokens (in / out) | Notes |
|---|---|---|---|
| every role (`configs/claude-haiku.yaml`) | Claude Haiku 5.5 (`claude-haiku-5-5`) | $0.10 / $0.50 | thinking off; sampling parameters never sent |
| generator (`configs/claude-sonnet.yaml`) | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | $2.00 / $10.00 | thinking off via `between_tools`; separate provider preset `anthropic-sonnet` |

Claude has no embedding model, so retrieval embeddings stay on the local
nomic-embed-text in every run.
