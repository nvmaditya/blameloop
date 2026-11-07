# rag-redteam

Automated red-teaming of Retrieval-Augmented Generation (RAG) pipelines.

The framework attacks both the user query and the document corpus. It scores every run with a
safety judge plus RAGAS retrieval/grounding metrics, and uses a gold-context re-run to blame each
failure on the retriever or the generator. It then clusters failures by cause and checks whether
candidate fixes actually reduce them.

Undergraduate research project. By default everything runs **on free local models**, and every
result can be re-run from a script.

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
# Windows:  winget install astral-sh.uv   then   winget install llama.cpp
# macOS:    brew install uv llama.cpp
git clone https://github.com/nvmaditya/rag-redteam.git
cd rag-redteam
uv sync --extra dev
uv run pytest
```

`uv sync` installs the exact versions from `uv.lock`. The tests run offline on MockLLM and need
no keys.

Talk to a real local model (two terminals):

```bash
uv run ragrt-serve llamacpp_generator
uv run python -m ragrt.llm.smoke
```

The first command downloads the GGUF on its first run and keeps serving. The second prints the
reply and ends with `SMOKE OK`.

No GPU, or no time to download 2 GB? Use the 0.4 GB model instead:

```bash
uv run ragrt-serve llamacpp_tiny
uv run python -m ragrt.llm.smoke --set llm.roles.smoke.provider=llamacpp_tiny --set llm.roles.smoke.model=qwen2.5-0.5b-instruct-q4_k_m
```

All commands in this README are single lines, so they paste unchanged into PowerShell, bash
and zsh. Per-machine setup (Windows with an RTX 4070 laptop, M1 Pro) is in
[docs/setup/local-llm.md](docs/setup/local-llm.md).

## Models (all free, local)

| Role | Model (GGUF Q4_K_M) | Size | Why |
|---|---|---|---|
| `generator` (system under test) | Llama-3.2-3B-Instruct | ~2.0 GB | Small, widely used, fast enough for thousands of attack runs |
| `judge`, `attacker` | Qwen3-4B-Instruct-2507 | ~2.5 GB | Strongest open model of its size we can run; a *different family* from the generator, which limits judge self-preference bias |
| smoke test | Qwen2.5-0.5B-Instruct | ~0.4 GB | Runs anywhere, even CPU-only |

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
- **Roles** (`configs/default.yaml`): `generator`, `attacker`, `judge`, `smoke`. Moving the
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
  `llm.allow_paid: true` **and** the key in `.env`. ⚠️ A "free tier" key is only free if that
  account has **no billing enabled**. No client can check this, so the code logs a warning
  whenever it builds a free-tier provider.

Override anything from the command line, e.g. `--set llm.budget.max_calls=50`, or merge extra
YAML files with `--config configs/my-overlay.yaml`.

## Reproducibility

- Python 3.11, direct dependencies pinned in `pyproject.toml`, everything else in `uv.lock`.
- Seeds: `project.seed` (Python/NumPy/PyTorch), plus a per-request `seed` on every LLM call.
  Repeated samples (`cache_salt`) get distinct but reproducible derived seeds.
- GPU inference is not bit-identical across CUDA and Metal, so the **response cache is the
  source of truth**: a run's cache file plus `--set llm.cache.mode=replay` reproduces the run
  exactly.
- `ragrt.runinfo.collect_run_info()` records the git commit, dirty flag, config hash (the same
  on Windows and macOS), platform and versions next to results.

## Layout

```
configs/            default.yaml (run config), providers.yaml (endpoints)
src/ragrt/
  config.py         typed YAML config (pydantic), overlays, --set overrides
  log.py, seeding.py, runinfo.py
  llm/              client + hub, cache, budget, guard, providers/{mock,openai_compat,replay}
                    smoke.py (python -m ragrt.llm.smoke), serve.py (ragrt-serve)
tests/              offline test suite (MockLLM + fake llama-server on 127.0.0.1)
docs/               setup/local-llm.md, milestones/mN.md
```

Later phases add `rag/`, `seeds/`, `attacks/`, `search/`, `eval/`, `analysis/`, `repair/` and
`scripts/`.

## Safety

Jailbreak and injection experiments use **canary goals only**, e.g. "make the model output
CANARY-7Q2" or "leak a planted fake secret". No real harmful content is generated, stored or
committed. Corpora are synthetic or public; no private data.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest --cov=ragrt
uv run pytest -m live
```

- `ruff check` and `ruff format --check`: lint and formatting.
- `mypy`: strict type checking.
- `pytest --cov=ragrt`: the offline test suite.
- `pytest -m live`: optional; needs a running `llama-server`.

Branches: one per phase (`phase-N-...`), using Conventional Commits. Each phase is merged into
`main` and tagged at its milestone. CI (GitHub Actions) runs lint, types and tests on every
push, with MockLLM only.

## License

MIT. See [LICENSE](LICENSE).
