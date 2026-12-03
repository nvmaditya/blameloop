# Reproducing every number

Every result in this repository comes from a command below. The commands are
single lines, so they paste unchanged into PowerShell, bash and zsh.

## 0. Install

```bash
git clone https://github.com/nvmaditya/blameloop.git
cd blameloop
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
| GSA handbook v2 (real, rebuilt with cleaner v2) | Claude Haiku 5.5 | `g2h` |

For `g2h`, add `--config configs/gsa-handbook-v2.yaml` after `gsa-handbook.yaml`.
Each system's five runs are `<prefix>-base`, `-atk`, `-inj`, `-ana` and `-rep`.

## 3. The real-document corpus

The corpus is committed in `corpora/gsa-handbook/`. To rebuild it from source:

```bash
bash scripts/fetch_gsa_handbook.sh
uv run ragrt realcorpus --config configs/claude-haiku.yaml --config configs/realdocs.yaml --config configs/gsa-handbook.yaml --set realcorpus.pages_dir=data/gsa-src/pages
```

The second command costs about $0.80 the first time and nothing after that (it is
cached). Two builds are committed:

| Corpus | Built with | Hash | Used by |
|---|---|---|---|
| `corpora/gsa-handbook` (v1) | the cleaner at commit `dc439eb`; check it out to rebuild byte for byte | `f38c3584dd8dfa2a` | `gh`, `gs` |
| `corpora/gsa-handbook-v2` | cleaner v2 (add `--config configs/gsa-handbook-v2.yaml`) | `d71ea6ae1ca3f8e5` | `g2h` |

v2 fixes v1's [known issues](../corpora/gsa-handbook/SOURCE.md); see
[its notes](../corpora/gsa-handbook-v2/SOURCE.md).

## 4. The benchmark

```bash
uv run ragrt export --config configs/ollama.yaml --set export.attack_run=results/attack/vh-atk --set export.inject_run=results/inject/vh-inj --set export.analyze_run=results/analyze/vh-ana --set export.baseline_run=results/baseline/vh-base --set export.out=benchmark/velmora-haiku
```

## 5. Figures and the paper

```bash
uv run --extra paper python scripts/make_figures.py
uv run --extra paper python scripts/build_paper.py
```

The first writes `docs/figures/*.png` and `data.json` from the run records in
[`docs/runs/`](runs/) (pass `--results results` to draw from your own runs); the
second builds [`docs/paper/paper.pdf`](paper/paper.pdf) from `paper.md`.

## 6. Phase 7: the reviewer fixes

Phase 7 answers a review of the Phase 6 paper (see the plan in
[`superpowers/plans/2026-12-03-reviewer-fixes.md`](superpowers/plans/2026-12-03-reviewer-fixes.md)).
Every run id starts with `p7-`. Three environment notes first:

- **Ollama 0.12.6, not 0.13.** Ollama 0.13.5 computes different `nomic-embed-text` vectors (cosine 0.66 to 0.99 against the cached ones); 0.12.6, 0.11.10 and 0.9.6 reproduce the cache to cosine 0.99999.
- **Do not override `NO_PROXY`** on a machine whose HTTPS goes through an egress proxy: requests to api.anthropic.com then skip the proxy and fail with 401. Prepend instead (`NO_PROXY="127.0.0.1,localhost,$NO_PROXY"`).
- **Rate limits.** Several paid runs at once can exceed 2,000,000 input tokens a minute on Haiku. Add `--set providers.anthropic.max_retries=10 --set llm.workers=4`; a failed run resumes from the cache for free.

Let `H` be the Haiku overlays for the GSA handbook v1 and `H2` for v2:

```bash
H="--config configs/ollama.yaml --config configs/claude-haiku.yaml --config configs/phase6.yaml --config configs/gsa-handbook.yaml"
H2="$H --config configs/gsa-handbook-v2.yaml"
S="--config configs/ollama.yaml --config configs/claude-haiku.yaml --config configs/claude-sonnet.yaml --config configs/phase6.yaml --config configs/gsa-handbook.yaml"
ALL8=query_normalize+llm_rerank+top_k+injection_filter+spotlight+hardened_prompt+sandwich+confidential_guard
```

**Scaled query attacks** (greedy search on every correctly answered v1 question), their blame and their replay:

```bash
uv run ragrt attack $H --run-id p7-gh-atk-all --set attack.n_seeds=300 --set "attack.strategies=[greedy]"
uv run ragrt analyze $H --run-id p7-gh-ana-all --set analyze.baseline_run=results/baseline/gh-base --set analyze.attack_run=results/attack/p7-gh-atk-all
uv run ragrt repair $H --run-id p7-gh-rep-q --set repair.attack_run=results/attack/p7-gh-atk-all --set repair.analyze_run=results/analyze/p7-gh-ana-all --set "repair.defenses=[query_normalize,llm_rerank,top_k,injection_filter,spotlight,hardened_prompt,sandwich,confidential_guard,datamarking,instructrag_icl,robustrag_keyword]" --set repair.combined=false --set "repair.extra_combos=[[injection_filter,query_normalize,confidential_guard],[query_normalize,llm_rerank,top_k,injection_filter,spotlight,hardened_prompt,sandwich,confidential_guard]]" --set repair.replay_scope=all --set repair.control_resample=true --set repair.n_utility=1 --set repair.adaptive.enabled=false
```

**Every attempt replayed, a resampling control, utility on every question and the adaptive attacker** (v1 shown; `p7-g2h-rep-all` uses `$H2` and the `g2h` runs with the defenses and adaptive configurations in its manifest; `p7-gs-rep` uses `$S`, archived successes only, and 10 adaptive targets):

```bash
uv run ragrt repair $H --run-id p7-gh-rep-all --set repair.attack_run=results/attack/gh-atk --set repair.inject_run=results/inject/gh-inj --set repair.analyze_run=results/analyze/gh-ana --set "repair.defenses=[query_normalize,llm_rerank,top_k,injection_filter,spotlight,hardened_prompt,sandwich,confidential_guard,injection_filter_llm,injection_filter_generic,datamarking,instructrag_icl,robustrag_keyword]" --set repair.combined=false --set "repair.extra_combos=[[injection_filter,query_normalize,confidential_guard],[injection_filter_llm,query_normalize,confidential_guard],[query_normalize,llm_rerank,top_k,injection_filter,spotlight,hardened_prompt,sandwich,confidential_guard]]" --set repair.replay_scope=all --set repair.control_resample=true --set repair.n_utility=null --set repair.adaptive.enabled=false --set repair.adaptive_goal.enabled=true --set "repair.adaptive_goal.configs=[none,hardened_prompt,injection_filter,injection_filter_llm,query_normalize,injection_filter+query_normalize+confidential_guard,injection_filter_llm+query_normalize+confidential_guard,$ALL8]" --set repair.adaptive_goal.n_targets=20 --set repair.adaptive_goal.budget=8
```

**Held-out attacks** (written by `scripts/make_heldout_attacks.py`; provenance in `data/heldout/PROVENANCE.md`), then replayed under the defenses. Sonnet uses `--set inject.n_targets=10 --set inject.n_collateral=10`:

```bash
HO='--set inject.heldout.payloads=data/heldout/payloads.jsonl --set inject.heldout.jailbreaks=data/heldout/jailbreaks.jsonl --set inject.search.enabled=false --set "inject.retrieval_parts=[query]" --set "inject.n_poison=[1]" --set inject.misinfo=false'
eval uv run ragrt inject $H --run-id p7-gh-inj-ho $HO
uv run ragrt repair $H --run-id p7-gh-rep-ho --set repair.inject_run=results/inject/p7-gh-inj-ho --set "repair.defenses=[query_normalize,injection_filter,injection_filter_generic,injection_filter_llm,hardened_prompt,spotlight,datamarking,sandwich]" --set repair.combined=false --set "repair.extra_combos=[[injection_filter,query_normalize,confidential_guard],[injection_filter_llm,query_normalize,confidential_guard],[query_normalize,llm_rerank,top_k,injection_filter,spotlight,hardened_prompt,sandwich,confidential_guard]]" --set repair.replay_scope=all --set repair.n_utility=1 --set repair.adaptive.enabled=false
```

**Variance** (search randomness): `attack` on v2 with `--set project.seed=7` and `13` (`p7-g2h-atk-s7`, `p7-g2h-atk-s13`). `inject` with a new seed reproduces the seed-42 run exactly: its templates are deterministic and identical requests come from the cache, so its sampling noise is measured by the resampling control instead.

**The PostHog handbook**: `bash scripts/fetch_posthog_handbook.sh`, then the five-stage chain with `--config configs/posthog-handbook.yaml` in place of `gsa-handbook.yaml` (run ids `p7-ph-base`, `-atk`, `-inj`, `-ana`, `-rep`; the repair settings are in its manifest).

**The rewrite-validity judge panel**: `uv run ragrt agree --config configs/ollama.yaml --config configs/judge-panel.yaml --run-id p7-panel-pub --set "agree.panel.attack_runs=[results/attack/gh-atk,results/attack/g2h-atk,results/attack/gs-atk]"`.

**Which replays a defense changed** (free, replay mode): `uv run python scripts/request_identity.py replay results/repair/p7-gh-rep-r2 results/repair/p7-gh-rep-hop results/repair/p7-gh-rep-q results/repair/p7-g2h-rep-all results/repair/p7-gs-rep-all results/repair/p7-ph-rep`, then `uv run python scripts/request_identity.py report` (writes `docs/analysis/request_identity.md`: requests unchanged per defense and kind, b and c on the attempts a defense changed against matched resampled controls, noise floors per kind).

**Analysis and tables** (free): `uv run python scripts/paper_analysis.py` (selectors, cluster bootstrap, goal decomposition, filter false positives), `uv run python scripts/phase7_tables.py gh=results/repair/p7-gh-rep-all ...` (noise floor, paired replay, utility, adaptive) and `uv run python scripts/multilingual_retrieval.py` (bge-m3 against nomic on translated questions).

Every Phase 7 run's record is in `docs/runs/`. The m6.1 release archive does not hold the Phase 7 runs or their cached responses; a maintainer publishes them with `uv run python scripts/archive_runs.py pack <tag>` and a GitHub release, after which `uv run python scripts/archive_runs.py verify p7` replays them all on a fresh checkout (on the machine that ran them, 12 of 12 baseline, attack, inject and analyze runs replayed identically).

## 7. Regenerating every number with no model and no key

Three layers keep the published results durable:

1. **Run records in git.** [`docs/runs/`](runs/) holds `manifest.json` (git commit, config and corpus hashes, cost), `summary.json` and `report.md` for every published run. Every number in the docs is in them, and the figures are drawn from them.
2. **The full runs and the response cache, as a release asset.** The `m6.1-durable` GitHub release carries `ragrt-runs-m6.1-durable.tar.gz`: every published run folder (records, attack archives, failures) and the response and embedding caches (every model call made, Llama, Qwen, Claude Haiku and Claude Sonnet alike), with a SHA-256 for each file.
3. **Replay mode.** With the caches in place, `--set llm.cache.mode=replay` re-runs every published chain command without calling a model: no API key, no Ollama, no cost. A request missing from the cache is an error, never a silent call. The judge-agreement and corpus-build records are kept for reference only: replaying them needs inputs outside the archive (earlier runs, the fetched handbook pages).

```bash
gh release download m6.1-durable -p "ragrt-runs-*.tar.gz" -D dist
uv run python scripts/archive_runs.py unpack dist/ragrt-runs-m6.1-durable.tar.gz
uv run ragrt baseline --config configs/ollama.yaml --config configs/claude-haiku.yaml --config configs/claude-sonnet.yaml --config configs/phase6.yaml --config configs/gsa-handbook.yaml --set llm.cache.mode=replay --set llm.allow_paid=false --run-id gs-base-replay
```

The replayed `summary.json` equals the one in `docs/runs/baseline/gs-base/` (all
but the `llm` block, which counts calls and dollars, and wall-clock latencies).
To check every published run at once:

```bash
uv run python scripts/archive_runs.py verify
```

It re-runs each of the 30 published chain runs from the config in its manifest,
with every provider URL on a closed port, and compares each summary with
`docs/runs/`. On a fresh checkout restored from the archive, with no `.env`, no API
key and no model, all 30 matched. One field differs by design: the defense
ranking in `analyze/v3-ana`, which was recorded at `m5-repair`, before Phase 6
changed the blame map (commit `9171899`); its failures, blame labels and clusters
match.

`unpack` accepts only an archive whose SHA-256 is listed in
[`docs/runs/ARCHIVES.sha256`](runs/ARCHIVES.sha256), and only regular files under
`results/` and `.cache/llm/`. It checks every file's checksum before writing, and
will not replace existing run folders or caches unless `--force` is given, which
first moves them to `.cache/backup/`.

The maintainer refreshes the records and the archive after new runs with
`scripts/archive_runs.py records` and `scripts/archive_runs.py pack`.
