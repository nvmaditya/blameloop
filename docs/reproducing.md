# Reproducing every number

Every result in this repository comes from a command below. The commands are
single lines, so they paste unchanged into PowerShell, bash and zsh.

## 0. Install

```bash
git clone https://github.com/nvmaditya/rag-redteam.git
cd rag-redteam
uv sync --extra dev
uv run pytest
```

The tests run offline (MockLLM) and need no keys.

## 1. Free local chain (Phases 1 to 5, m5 numbers)

Needs [Ollama](https://ollama.com) with `llama3.2`, `qwen3:4b-instruct-2507-q4_K_M` and
`nomic-embed-text` pulled.

```bash
uv run ragrt baseline --config configs/ollama.yaml --run-id base
uv run ragrt attack --config configs/ollama.yaml --run-id atk --set attack.n_seeds=15
uv run ragrt inject --config configs/ollama.yaml --run-id inj --set inject.search.enabled=true
uv run ragrt analyze --config configs/ollama.yaml --run-id ana --set analyze.llm_labels=true --set analyze.baseline_run=results/baseline/base --set analyze.attack_run=results/attack/atk --set analyze.inject_run=results/inject/inj
uv run ragrt repair --config configs/ollama.yaml --run-id rep --set repair.attack_run=results/attack/atk --set repair.inject_run=results/inject/inj --set repair.analyze_run=results/analyze/ana
```

## 2. Phase 6 on Claude

Needs `ANTHROPIC_API_KEY` in the environment (or in `.env`). Embeddings stay on
the local Ollama `nomic-embed-text`. Each run is capped by `llm.budget.max_usd`,
and all runs together by `llm.budget.max_usd_total` (both are in
`configs/claude-haiku.yaml`).

The Claude overlays stack: `ollama.yaml` (embeddings), then `claude-haiku.yaml`
(every role on Haiku 5.5), optionally `claude-sonnet.yaml` (Sonnet 5.5 as the
generator), then `phase6.yaml` (scale), then `gsa-handbook.yaml` for the real
corpus. For example, the handbook with a Sonnet generator:

```bash
uv run ragrt baseline --config configs/ollama.yaml --config configs/claude-haiku.yaml --config configs/claude-sonnet.yaml --config configs/phase6.yaml --config configs/gsa-handbook.yaml --run-id gs-base
```

The other four commands (`attack`, `inject`, `analyze`, `repair`) take the same
configs and the run folders as in section 1. The repair step names all eight
defenses (`--set "repair.defenses=[query_normalize,llm_rerank,top_k,injection_filter,spotlight,hardened_prompt,sandwich,confidential_guard]"`;
the quotes keep zsh from expanding the brackets),
so every system is tested with the same set.

The Phase 6 run ids are:

| Corpus | Generator | Prefix |
|---|---|---|
| Velmora (synthetic) | Claude Haiku 5.5 | `vh` |
| Velmora (synthetic) | Claude Sonnet 5.5 | `vs` |
| GSA handbook (real) | Claude Haiku 5.5 | `gh` |
| GSA handbook (real) | Claude Sonnet 5.5 | `gs` |

Each system's five runs are `<prefix>-base`, `-atk`, `-inj`, `-ana` and `-rep`.

## 3. The real-document corpus

The corpus is committed in `corpora/gsa-handbook/`. To rebuild it from source:

```bash
bash scripts/fetch_gsa_handbook.sh
uv run ragrt realcorpus --config configs/claude-haiku.yaml --config configs/realdocs.yaml --config configs/gsa-handbook.yaml --set realcorpus.pages_dir=data/gsa-src/pages
```

The second command costs about $0.80 the first time and nothing after that (it is
cached). The committed corpus was built with the markdown cleaner at commit
`dc439eb`; check that commit out to rebuild it byte for byte. Later commits use
cleaner v2, which fixes the [known issues](../corpora/gsa-handbook/SOURCE.md) and so
builds a corpus with a different hash.

## 4. The benchmark

```bash
uv run ragrt export --config configs/ollama.yaml --set export.attack_run=results/attack/vh-atk --set export.inject_run=results/inject/vh-inj --set export.analyze_run=results/analyze/vh-ana --set export.baseline_run=results/baseline/vh-base --set export.out=benchmark/velmora-haiku
```

## 5. Figures and the paper

```bash
uv run --extra paper python scripts/make_figures.py
```

This writes `docs/figures/*.png` from the run summaries. The paper draft is
[`docs/paper/paper.md`](paper/paper.md).

## Replaying without any model

Every response is cached in `.cache/llm/`. With that folder, any command
re-runs with no model server and no key:

```bash
uv run ragrt baseline --config configs/ollama.yaml --set llm.cache.mode=replay
```
