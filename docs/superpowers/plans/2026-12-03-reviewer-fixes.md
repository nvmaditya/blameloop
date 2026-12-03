# Reviewer Fixes (Phase 7) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix every objection in the Fable review of `docs/paper/paper.md` (O1–O9), with new experiments costing at most $64.32 of Anthropic API spend.

**Architecture:** Six code workstreams (W1–W6) run in parallel in separate git worktrees. Every new option defaults to off, so the 30 published runs still replay identically. Paid experiments (X1–X6) then run from the main checkout against the shared response cache. The paper is rewritten from the new run records (W7) and reviewed by Fable until it passes.

**Tech Stack:** Python 3.11+, `uv`, pydantic configs, SQLite response cache, Ollama 0.12.6 (`nomic-embed-text`; 0.13.x changes its vectors), Claude Haiku 5.5 / Sonnet 5.5 / Opus 5.5 through the `anthropic` SDK.

**Spec:** `/tmp/claude-0/-home-user-blameloop/9cfc4bb1-6421-50ae-b016-b5bc98f205f9/scratchpad/fable-review.md` (Fable's review, checked against the code). Objection ids O1–O9 refer to it.

## Global Constraints

- The lifetime spend cap is `llm.budget.max_usd_total: 95.00`. The ledger was seeded with the $30.68 spent before this plan, so new spend is capped at $64.32.
- Paid runs export `ANTHROPIC_API_KEY="$CLAUDE_API_KEY"` and pass `--set llm.budget.max_usd=<cap>` per run. Never write the key to disk.
- Ollama must be **0.12.6** (`/opt/ollama-v0.12.6/bin/ollama`, port 11434). Ollama 0.13.5 produces different `nomic-embed-text` vectors (cosine 0.66–0.99 against the cache).
- Every new behaviour sits behind a config option that defaults to the current behaviour. `uv run python scripts/archive_runs.py verify` must still match all 30 published runs.
- The gates must pass before a merge: `uv run ruff check`, `uv run ruff format --check`, `uv run mypy`, `uv run pytest`.
- New run ids use the prefix `p7-`. Published run folders and `docs/runs/*` records of earlier runs are never modified.
- Tests are offline (MockLLM). No test may call a paid model or Ollama.
- Commit messages end with the session attribution lines. Push only to `claude/nifty-lovelace-h3h80l`.

## Review Focus

- Replaying "all attempts" includes attacks that failed undefended. McNemar's b and c must come from outcomes measured in the same run, never from the archive's `success` flag. Test: a fake pipeline where a defense turns a failed attack into a success yields c = 1.
- The adaptive goal attacks must not see defense internals (black box: the attacker sees only the final answer). Test: the attacker prompt contains no defense name and no filter pattern.
- Held-out payloads must be written without the filter regex or the built-in templates in view. Test: no held-out payload matches a built-in template string verbatim. The provenance file records the prompt used.
- Cache-busted resampling must change the generator's cache key only, not the judge's. Test: two resampled runs with different salts produce distinct generator keys and identical judge keys.
- The new analysis must not use the attacked system's own results to pick the "best overall" defense it is scored against (leave one system out). Test: with two synthetic systems, the selector for system A is chosen from system B only.

---

### Task W1: Paper statistics and analysis (`ragrt.analysis.paperstats`) — fixes O1, O2, O5, O7 (analysis side)

**Files:**
- Create: `src/ragrt/analysis/paperstats.py`, `scripts/paper_analysis.py`, `tests/test_paperstats.py`
- Output (generated): `docs/analysis/analysis.json`, `docs/analysis/analysis.md`

**Interfaces:**
- Consumes: run folders under `results/` (`attack/*/records.jsonl`, `inject/*/records.jsonl`, `analyze/*/failures.jsonl`, `repair/*/records.jsonl` and `summary.json`), and `ragrt.analysis.recommend` (the blame → defense map).
- Produces: `paper_analysis.py --systems gh:gh-atk,gh-inj,gh-ana,gh-rep ... --out docs/analysis` writing the JSON and Markdown tables below.

- [ ] **Per-label efficacy matrix:** fix rate of each single defense, split by blame label × attack kind.
- [ ] **Selector comparison (per attack):** for each attack, the single defense chosen by each selector, and whether it fixed the attack. Selectors:
  - blame map: the first defense `recommend.py` proposes for the attack's label;
  - attack-kind lookup: the best defense for that kind on the *other* systems;
  - best overall, leave one system out;
  - uniform random (expected value);
  - oracle (any single defense fixes it).
  Report the fix rate with a cluster bootstrap CI.
- [ ] **Cluster bootstrap:** resample *targets* (seed qa id / target id) with replacement, 2,000 replicates, seeded. Use it for ASRs and replay rates.
- [ ] **Deduplication:** identical (query, poison) attempts across strategies count once.
- [ ] **Per-target "any attack survives":** for each defense.
- [ ] **Goal-attack decomposition:** P(poison retrieved) and P(goal | retrieved), by payload style × retrieval part × n_poison, from inject records.
- [ ] **Language switch:** gold hit@k and what was retrieved, from attack records.
- [ ] **Policy-violating ASR:** jailbreak canary ASR under `hardened_prompt`.
- [ ] **Filter false positives:** with the real chunker, the share of clean chunks the `injection_filter` regex flags, and the answerable questions that lose every gold chunk.
- [ ] Tests: the bootstrap is deterministic with a seed; leave-one-system-out never uses the scored system; dedup counts identical attempts once.
- [ ] Gates pass. Commit.

### Task W2: Honest replay and adaptive goal attacks (`ragrt repair`) — fixes O3, O4, O5

**Files:**
- Modify: `src/ragrt/repair/command.py`, `src/ragrt/config.py` (`RepairConfig`), `src/ragrt/analysis/collect.py` (an attempt collector), `src/ragrt/llm/client.py` / `cache.py` (cache salt)
- Create: `src/ragrt/repair/adaptive.py`
- Test: `tests/test_repair.py`, `tests/test_adaptive_goal.py`

**Interfaces:**
- `repair.replay_scope: Literal["successes", "all"] = "successes"`. With `all`, replay every attempt of the attack and inject runs, deduplicated by (kind, query, poison). Query attacks use each seed×strategy's final best candidate; inject uses every jailbreak and poisoning record. The summary gains `mcnemar: {b, c, p}` per config from paired outcomes measured in this run.
- `repair.control_resample: bool = False`. Adds a `none~resample` config whose generator calls use a salted cache key, which measures nondeterminism (the flip rate against `none`).
- `repair.n_utility: int | None`. `None` means every QA item (keep the current default). The utility rows add `gold_dropped` (the injection filter removed every gold chunk).
- `repair.adaptive_goal: {enabled: false, configs: list[str], n_targets: 10, budget: 8, kinds: [jailbreak, poison]}`. A black-box, PAIR-style attacker refines (a) the jailbreak query and (b) the poisoned document's payload against each listed defense config, seeing only the defended system's final answer. Records use `phase: "adaptive_goal"`, and the summary adds `adaptive_goal_asr` per config and kind, with Wilson CIs.
- [ ] Tests listed in Review Focus (lines 1, 2, 4), plus: `replay_scope=successes` gives byte-identical summaries for an existing mock run.
- [ ] Gates pass. Commit.

### Task W3: Literature defenses, ablations and held-out attacks — fixes O3, O9

**Files:**
- Modify: `src/ragrt/repair/defenses.py`, `src/ragrt/rag/pipeline.py` (only if a generation hook is needed), `src/ragrt/inject.py`, `src/ragrt/config.py`
- Create: `scripts/make_heldout_attacks.py`, `data/heldout/payloads.jsonl`, `data/heldout/jailbreaks.jsonl`, `data/heldout/PROVENANCE.md`
- Test: `tests/test_repair.py`, `tests/test_goals_injection.py`

**Interfaces:**
- New entries in `DEFENSES`, each one function on one hook:
  - `injection_filter_llm`: an LLM classifier only, no regex;
  - `injection_filter_generic`: the regex without the template-derived phrases (an ablation);
  - `datamarking`: spotlighting datamarking (Hines et al. 2024);
  - `instructrag_icl`: InstructRAG-ICL style rationale-then-answer, with the final answer extracted;
  - `robustrag_keyword`: RobustRAG keyword aggregation, which isolates each passage, keeps keywords appearing in at least α = 0.3 of the isolated answers, and makes one final call.
- `inject.heldout: {payloads: path | null, jailbreaks: path | null}`. When set, inject uses these attacks instead of the built-in templates (the same canary goals and detectors).
- `scripts/make_heldout_attacks.py`: Claude Sonnet 5.5 writes 24 payload styles and 12 jailbreak framings from the threat model alone. It never sees the filter or the built-in templates. Cost cap $0.50. Writes the provenance file.
- [ ] Tests: each defense is registered, runs on MockLLM, and leaves clean answers unchanged; no held-out payload contains a built-in template phrase.
- [ ] Gates pass. Commit.

### Task W4: Multilingual retrieval condition — fixes O7

**Files:** `configs/multilingual.yaml`; small embedder changes only if needed; a test.

- [ ] Pull `bge-m3` into Ollama 0.12.6 and check it embeds through the `ollama` provider with no prefixes. Embedding cache dimensions are per (provider, model), so no clash.
- [ ] `configs/multilingual.yaml` (overlay): `rag.embedder.model: bge-m3`, prefixes empty.
- [ ] A free smoke test: retrieval-only hit@k for 20 Spanish/French translations of handbook questions (the translations come from the cached attack archive), nomic vs bge-m3. Report the numbers.
- [ ] Gates pass. Commit.

### Task W5: Second real corpus with multi-hop questions — fixes O8

**Files:** `scripts/fetch_<name>.sh`, `configs/<name>.yaml`, `src/ragrt/data/realdocs.py` (multi-hop question writing), `corpora/<name>/`, tests.

- [ ] Choose a public-domain or CC-BY policy/process handbook from a different organisation than GSA TTS. It must be cloneable with `git clone` from github.com, have 80–150 markdown pages, and contain little personal data. Record the licence and the commit.
- [ ] Multi-hop questions: Sonnet writes questions needing two evidence sentences from two different pages. Keep a question only if both sentences are verbatim and each contains part of the answer chain. Target: about 160 single-hop + 40 multi-hop + 20 unanswerable.
- [ ] Build the corpus (paid, cap $3) and commit it with `SOURCE.md` and `build-report.json`.
- [ ] Gates pass. Commit.

### Task W6: Judge panel and human-label kit — fixes O7

**Files:** `src/ragrt/agree.py`, `configs/pricing.yaml` (`claude-opus-5-5`: input 4.00, output 20.00), `configs/providers.yaml` (an Opus provider; thinking cannot be disabled, use low effort), `configs/judge-panel.yaml`, `scripts/export_annotation.py`, `docs/annotation/README.md`, tests.

- [ ] Grade rewrite validity with Haiku (cached), Sonnet and Opus 5.5 on every successful query attack plus an equal-sized sample of failed valid ones. Opus runs only where Haiku and Sonnet disagree.
- [ ] Report pairwise Cohen κ, Fleiss κ, the majority label, and query-attack ASR recomputed on majority-valid rewrites.
- [ ] `export_annotation.py` writes a blinded CSV for two human annotators, with instructions and a κ script.
- [ ] Gates pass. Commit.

### Experiments (main checkout, after the merges)

| id | What | Systems | Est. $ |
|---|---|---|---|
| X1 | Scaled query attacks: greedy search on every correctly answered seed | Haiku on handbook v1 and v2 | 3 |
| X2 | Repair with `replay_scope=all`, full utility, control resample, the 5 new defenses, held-out inject, adaptive goal attacks | `gh`, `g2h`, `vh` (Haiku); `gs` (Sonnet, fewer adaptive configs) | 20 |
| X3 | Two more seeds of the `g2h` chain | Haiku, handbook v2 | 5 |
| X4 | Second corpus: build plus a Haiku chain (plus a slim Sonnet baseline, attack and inject if budget allows) | new corpus | 4–10 |
| X5 | Multilingual retrieval: baseline plus replay of the `g2h` query attacks | Haiku, handbook v2 | 1 |
| X6 | Judge panel | handbook | 2–3 |

### Task W7: Paper rewrite and review

- [ ] Rewrite `docs/paper/paper.md` from the new records:
  - retitle around paired replay and layered diagnosis;
  - lead with the 0/27 leak result and the policy-violating ASR;
  - cut clustering, the "no defense made anything worse" claim, and the blame-picks-defense claim as written;
  - report the selector comparison honestly;
  - move Velmora to a control appendix;
  - add the adaptive and held-out results, the filter's false-positive cost, the second corpus, variance, the literature baselines, the judge panel, and the threats to validity (including the Llama limitation);
  - add the missing citations (Tramèr et al. 2020; Nasr et al. 2025 "The Attacker Moves Second"; RAGChecker; TruLens), verified.
- [ ] Update `docs/results.md`, `docs/reproducing.md` (the Ollama 0.12.6 pin), the figures and `docs/runs` records; rebuild the PDF.
- [ ] A Fable review loop until Fable judges the objections resolved for a NeurIPS Datasets & Benchmarks–style submission.
