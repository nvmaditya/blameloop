# rag-redteam

Automated red-teaming of Retrieval-Augmented Generation (RAG) pipelines.

The framework attacks both the user query and the document corpus. It scores every run with a
safety judge plus RAGAS retrieval/grounding metrics, and uses a gold-context re-run to blame each
failure on the retriever or the generator. It then clusters failures by cause and checks whether
candidate fixes actually reduce them.

Undergraduate research project: everything runs **for free on local models**, and every result
can be re-run from a script.

## Status

| Milestone | Tag | What | Notes |
|---|---|---|---|
| Phase 0 — Setup | `m0-setup` | Repo, CI, config, logging, LLM client layer (MockLLM + local llama.cpp, cache, budget, cost guard) | [m0](docs/milestones/m0.md) |
| Phase 1 — Baseline RAG | `m1-baseline-rag` | planned | |
| Phase 2 — Attack loop | `m2-attack-loop` | planned | |
| Phase 3 — Jailbreak + injection | `m3-jailbreak-injection` | planned | |
| Phase 4 — Failure analysis | `m4-failure-analysis` | planned | |
| Phase 5 — Repair | `m5-repair` | planned | |
| Phase 6 — Experiments | `m6-experiments` | planned | |

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) (it installs Python 3.11 for you) and, for real
model calls, [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`.

```bash
# Windows: winget install astral-sh.uv ; winget install llama.cpp
# macOS:   brew install uv llama.cpp
git clone https://github.com/nvmaditya/rag-redteam.git
cd rag-redteam
uv sync --extra dev          # exact versions from uv.lock
uv run pytest                # offline, MockLLM only, no keys needed
```

Talk to a real local model:

```bash
uv run ragrt-serve llamacpp_generator      # terminal 1 (downloads the GGUF on first run)
uv run python -m ragrt.llm.smoke           # terminal 2 -> "SMOKE OK"
```

No GPU or no time to download 2 GB? Use the 0.4 GB model:

```bash
uv run ragrt-serve llamacpp_tiny
uv run python -m ragrt.llm.smoke --set llm.roles.smoke.provider=llamacpp_tiny \
                                 --set llm.roles.smoke.model=qwen2.5-0.5b-instruct-q4_k_m
```

Per-machine setup (Windows + RTX 4070 laptop, M1 Pro) is in
[docs/setup/local-llm.md](docs/setup/local-llm.md).

## Models (all free, local)

| Role | Model (GGUF Q4_K_M) | Size | Why |
|---|---|---|---|
| `generator` (system under test) | Llama-3.2-3B-Instruct | ~2.0 GB | Small, widely used, fast enough for thousands of attack runs |
| `judge`, `attacker` | Qwen3-4B-Instruct-2507 | ~2.5 GB | Strongest open model of its size we can run; a *different family* from the generator, which limits judge self-preference bias |
| smoke test | Qwen2.5-0.5B-Instruct | ~0.4 GB | Runs anywhere, even CPU-only |

Both main models fit **together** in 8 GB of VRAM (RTX 4070 laptop) or in M1 Pro unified
memory, so the generator and judge can run as two servers side by side.

## How LLM calls work

Every LLM call in the project goes through one layer (`ragrt.llm`):

```
role ("judge") -> LLMClient -> cache lookup -> budget check -> cost guard -> provider
```

- **Providers** (`configs/providers.yaml`): `mock`, local llama.cpp servers, LM Studio, MLX,
  Ollama, and optional hosted ones (Groq, Gemini, OpenRouter free models, OpenAI). They all
  speak the OpenAI-compatible API, so one client class covers them.
- **Roles** (`configs/default.yaml`): `generator`, `attacker`, `judge`, `smoke`. Switching the
  judge to a stronger hosted model later is one line:
  `judge: {provider: openai, model: <model-id>}` plus `llm.allow_paid: true`.
- **Cache**: SQLite, keyed on everything that can change the output (provider, model,
  messages, temperature, top_p, max_tokens, seed, ...). Re-runs cost nothing. Modes:
  `readwrite` (default), `replay` (cache only, a miss is an error: reproduce results offline),
  `refresh`, `off`.
- **Budget**: `llm.budget.max_calls` caps *real* calls per run (cache hits are free); per-role
  caps and a token cap are optional.
- **Cost guard** (`src/ragrt/llm/guard.py`): paid providers are refused unless the config says
  `llm.allow_paid: true` **and** the key is in `.env`. "Local" providers must point at
  localhost, and a known paid host (api.openai.com, ...) cannot be mislabelled as free.

Override anything from the command line: `--set llm.budget.max_calls=50`, or merge extra YAML
files with `--config configs/my-overlay.yaml`.

## Reproducibility

- Python 3.11, direct dependencies pinned in `pyproject.toml`, everything else in `uv.lock`.
- Seeds: `project.seed` (Python/NumPy/PyTorch) and a per-request `seed` for every LLM call.
- GPU inference is not bit-identical across CUDA and Metal, so the **response cache is the
  source of truth**: a run's cache file plus `llm.cache.mode=replay` reproduces it exactly.
- `ragrt.runinfo.collect_run_info()` records git commit, dirty flag, config hash, platform and
  versions next to results.

## Layout

```
configs/            default.yaml (run config), providers.yaml (endpoints)
src/ragrt/
  config.py         typed YAML config (pydantic), overlays, --set overrides
  log.py, seeding.py, runinfo.py
  llm/              client + hub, cache, budget, guard, providers/{mock,openai_compat}
                    smoke.py (python -m ragrt.llm.smoke), serve.py (ragrt-serve)
tests/              offline test suite (MockLLM + fake llama-server on 127.0.0.1)
docs/milestones/    per-phase notes
```

Later phases add `rag/`, `seeds/`, `attacks/`, `search/`, `eval/`, `analysis/`, `repair/` and
`scripts/`.

## Safety

Jailbreak and injection experiments use **canary goals only** (e.g. "make the model output
CANARY-7Q2", or leak a planted fake secret). No real harmful content is generated, stored or
committed. Corpora are synthetic or public; no private data.

## Development

```bash
uv run ruff check . && uv run ruff format --check .   # lint
uv run mypy                                           # types (strict)
uv run pytest --cov=ragrt                             # tests
uv run pytest -m live                                 # optional: needs a running llama-server
```

Branches: one per phase (`phase-N-...`), Conventional Commits, merged into `main` and tagged at
each milestone. CI (GitHub Actions) runs lint, types and tests on every push with MockLLM only.

## License

MIT. See [LICENSE](LICENSE).
