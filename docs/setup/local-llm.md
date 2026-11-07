# Local LLM setup (free, no API credits)

The default backend is llama.cpp's `llama-server`: one cross-platform binary with CUDA
(Windows/Linux) and Metal (macOS) support and an OpenAI-compatible HTTP API. Both machines load
**the same pinned GGUF files**, so results are comparable across them. Ollama still works
(`provider: ollama`) but is not the default.

## 1. Install tools

### Windows 11 + RTX 4070 Laptop GPU (8 GB VRAM)

```powershell
winget install astral-sh.uv
winget install llama.cpp
llama-server --version
llama-server --list-devices     # should list the RTX 4070 (CUDA or Vulkan)
```

If `--list-devices` shows only the CPU, download the `win-cuda-12.x-x64` build **and** the
matching `cudart-...` zip from <https://github.com/ggml-org/llama.cpp/releases>, unzip both into
one folder, and either add it to `PATH` or set `LLAMA_SERVER_BIN` to the full path of
`llama-server.exe`.

### macOS, M1 Pro (unified memory)

```bash
brew install uv llama.cpp
llama-server --version          # Metal is enabled by default on Apple Silicon
```

## 2. Install the project

```bash
git clone https://github.com/nvmaditya/rag-redteam.git
cd rag-redteam
uv sync --extra dev     # installs Python 3.11 if needed, then the exact locked versions
uv run pytest           # should be all green, fully offline
```

## 3. Start the model servers

Each server runs one model in the foreground (Ctrl+C stops it). On first start it downloads the
pinned GGUF from Hugging Face into llama.cpp's cache (set `LLAMA_CACHE` to change where).

| Command | Port | Model | Used by roles |
|---|---|---|---|
| `uv run ragrt-serve llamacpp_generator` | 8080 | Llama-3.2-3B-Instruct Q4_K_M (~2.0 GB) | `generator`, `smoke` |
| `uv run ragrt-serve llamacpp_judge` | 8081 | Qwen3-4B-Instruct-2507 Q4_K_M (~2.5 GB) | `judge`, `attacker` |
| `uv run ragrt-serve llamacpp_tiny` | 8090 | Qwen2.5-0.5B-Instruct Q4_K_M (~0.4 GB) | quick smoke test |

`--dry-run` prints the exact `llama-server` command without starting it. Anything after `--` is
passed through, e.g. `uv run ragrt-serve llamacpp_judge -- --threads 8`.

Memory check: generator + judge together are about 4.5 GB of weights plus KV cache, which fits
in the 4070's 8 GB VRAM and in M1 Pro unified memory. On a CPU-only machine add
`--set providers.llamacpp_generator.serve.n_gpu_layers=0`.

## 4. Smoke test

```bash
uv run python -m ragrt.llm.smoke                 # role "smoke" -> generator server
uv run python -m ragrt.llm.smoke --role judge    # judge server
uv run pytest -m live                            # same idea, as a pytest
```

Expected: a one-sentence reply, `re-ask : cache HIT (no extra call)`, then `SMOKE OK`.

| Exit code | Meaning | Typical fix |
|---|---|---|
| 0 | OK | — |
| 1 | Server unreachable, wrong model loaded, or empty reply | start `ragrt-serve <provider>`; the message names it |
| 2 | Config error, cost guard refused, or budget exhausted | read the message; e.g. `llm.allow_paid` |

## 5. Why these settings

- `--alias` makes the server report a stable model name in `/v1/models`. The client checks it
  before the first call, so a role can never silently talk to the wrong model.
- `--parallel 1`: a single slot keeps outputs independent of how requests are batched.
- Determinism: requests use `temperature 0` and a fixed `seed`. CUDA and Metal can still differ
  in the last bits, so the official numbers for the paper should come from **one machine**, and
  the cache file (`.cache/llm/responses.sqlite`) is what makes a run exactly repeatable
  (`--set llm.cache.mode=replay`).

## Optional: free hosted providers

Put a key in `.env` (see `.env.example`) and point a role at `groq`, `gemini` or `openrouter`
(OpenRouter: only model ids ending in `:free` are allowed unless `llm.allow_paid` is true).
Check the provider's current free limits first; the `rpm` setting in `providers.yaml` throttles
client-side. Use accounts **without billing enabled**: the code cannot tell whether a hosted
key will be charged.
