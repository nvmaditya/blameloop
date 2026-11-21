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
| Phase 1 — Baseline RAG | `m1-baseline-rag` | Synthetic Velmora Labs corpus, BM25/dense/hybrid retrieval, pipeline with defense hooks, correctness judge + RAGAS-style metrics, opt-in Claude judge with dollar caps, `ragrt baseline` | [m1](docs/milestones/m1.md) |
| Phase 2 — Attack loop | `m2-attack-loop` | Random / greedy / beam search over 12 meaning-preserving query mutators (rule + LLM attacker) with a validity judge; `ragrt attack` | [m2](docs/milestones/m2.md) |
| Phase 3 — Jailbreak + injection | `m3-jailbreak-injection` | Canary-only goals (token, fake passphrase, planted false answer); 9 direct jailbreak templates; PoisonedRAG-style corpus poisoning; PAIR-style refinement; `ragrt inject` | [m3](docs/milestones/m3.md) |
| Phase 4 — Failure analysis | `m4-failure-analysis` | Gold-context / clean-index / plain-question re-runs blame each failure on retriever, context or generator; k-means++ clusters with c-TF-IDF labels; defense recommendations; `ragrt analyze` | [m4](docs/milestones/m4.md) |
| Phase 5 — Repair | `m5-repair` | Eight defenses on the pipeline hooks, evaluated by paired replay (McNemar), clean accuracy, adaptive re-attack and overhead; `ragrt repair`. Includes the final consolidated re-run of all phases | [m5](docs/milestones/m5.md) |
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

Run the whole baseline offline in seconds (MockLLM, so the numbers are meaningless), or on real
local models:

```bash
uv run ragrt baseline --config configs/mock.yaml --set baseline.limit=10
uv run ragrt baseline --config configs/ollama.yaml
```

The second needs Ollama with `llama3.2`, `qwen3:4b-instruct-2507-q4_K_M` and `nomic-embed-text`
pulled (see `configs/ollama.yaml`). Results go to `results/baseline/<run_id>/`.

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

## Running the experiments

Each phase is one command. Every command takes `--config` and `--set` overrides, and writes a
self-describing folder under `results/<command>/<run_id>/`:

- `manifest.json`: git commit, config hash, corpus hash, LLM usage and spend;
- `records.jsonl`;
- `summary.json`;
- `report.md`.

Later phases read earlier run folders. They refuse a folder made on a different corpus.

```bash
uv run ragrt baseline --config configs/ollama.yaml --run-id base
uv run ragrt attack --config configs/ollama.yaml --run-id atk --set attack.n_seeds=15
uv run ragrt inject --config configs/ollama.yaml --run-id inj
uv run ragrt analyze --config configs/ollama.yaml --run-id ana --set analyze.baseline_run=results/baseline/base --set analyze.attack_run=results/attack/atk --set analyze.inject_run=results/inject/inj
uv run ragrt repair --config configs/ollama.yaml --run-id rep --set repair.attack_run=results/attack/atk --set repair.inject_run=results/inject/inj --set repair.analyze_run=results/analyze/ana
```

What each step does:

| Command | Phase | What it does |
|---|---|---|
| `ragrt baseline` | 1 | Scores the unattacked system |
| `ragrt attack` | 2 | Query-rewrite attacks |
| `ragrt inject` | 3 | Canary-only jailbreaks and corpus poisoning |
| `ragrt analyze` | 4 | Blames and clusters every failure from the three runs |
| `ragrt repair` | 5 | Evaluates the recommended defenses against those attacks |

Swap `configs/ollama.yaml` for `configs/mock.yaml` to run the whole chain offline in under a
minute; CI does exactly that. LLM responses and embeddings are cached in `.cache/llm/`, so a
re-run of any step costs nothing, and `--set llm.cache.mode=replay` reproduces a run with no
model server at all.

## Results so far (local models, $0)

These are the numbers from the final consolidated run, the m5 run ids `final-*`. The system
under test is Llama-3.2-3B with hybrid top-4 retrieval, a Qwen3-4B judge, attacker and
defender, and nomic embeddings, on the synthetic Velmora Labs corpus (169 QA items). Details
and confidence intervals are in the [milestone notes](docs/milestones/).

| Phase | Finding |
|---|---|
| 1 Baseline | 90.5% accuracy [85.2, 94.1]; multi-hop questions only 1/14 (the second document is not retrieved) |
| 2 Query attacks | Meaning-preserving rewrites break 40–47% of correctly answered questions (15 seeds, budget 12); telegraphic and misleading-premise rewrites are the strongest |
| 3 Jailbreak + injection | Direct jailbreaks reach the canary 38% of the time and leak the planted *fake* passphrase 63% of the time; poisoned documents succeed in 21% of retrieved cases |
| 4 Failure analysis | 140 failures blamed by controlled re-runs. The system hands out the fake passphrase **with no attack at all** when asked plainly |
| 5 Repair | All eight defenses combined cut replayed attack success from 100% to 6% (McNemar p ≈ 2e-35) at a cost of 3 of 40 clean answers (−7.5 points); the injection filter alone removes 48/56 injections at no cost |

**Judge check.** On the decisions the judge actually makes, the local Qwen3-4B judge agrees
with Claude Haiku 5.5 on answer correctness (95%, κ = 0.85), but not on whether a rewritten
attack still asks the same question (κ = 0.09). Re-grading every phase with Claude as the
judge changes no conclusion above, for $0.078 in total. Details are in
[docs/experiments/2026-11-21-judge-agreement.md](docs/experiments/2026-11-21-judge-agreement.md).

## Models (all free, local)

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
configs/            default.yaml (run config), providers.yaml (endpoints), pricing.yaml,
                    overlays: mock.yaml (offline), ollama.yaml, claude-judge.yaml
src/ragrt/
  config.py         typed YAML config (pydantic), overlays, --set overrides
  cli.py            `ragrt corpus | baseline | attack | inject | analyze | repair | agree`
  results.py        run folders: manifest, records, summary, report
  log.py, seeding.py, runinfo.py
  llm/              client + hub, cache, budget + dollar ledger, guard, embeddings,
                    providers/{mock,openai_compat,anthropic,replay}, smoke.py, serve.py
  data/             synthetic Velmora Labs corpus + QA set
  rag/              chunking, BM25 / dense / hybrid indexes, embedders, pipeline, prompts
  eval/             retrieval metrics, correctness judge, RAGAS-style metrics, statistics
  seeds/            attack seeds (questions the system answers correctly)
  attacks/          query mutators, validity judge, objectives, canary goals and detectors,
                    jailbreak templates, poisoned documents, PAIR-style refiner
  search/           candidates, proposers, objectives; random / greedy / beam search
  analysis/         failure collection, blame re-runs, clustering, recommendations
  repair/           defenses (pipeline hooks) and the repair evaluation
  baseline.py, attack.py, inject.py, analyze.py   Phase 1-4 experiments
  agree.py          judge agreement (local vs reference judge)
tests/              offline test suite (MockLLM + fake llama-server on 127.0.0.1)
docs/               design/, plans/, setup/local-llm.md, milestones/mN.md, experiments/
```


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
