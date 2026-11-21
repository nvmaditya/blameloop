# Phase 4: Failure Analysis — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ragrt analyze` collects the failures found by the baseline (Phase 1), the query
attacks (Phase 2) and the jailbreak/injection runs (Phase 3). It then:

1. blames each failure on a layer of the system, using a gold-context or clean-context
   re-run;
2. clusters the failures by cause;
3. reports the clusters with the defense families Phase 5 should try.

**Architecture:**

- `ragrt.analysis.collect` reads the three run folders into `Failure` records.
- `ragrt.analysis.blame` runs the re-runs and assigns a label.
- `ragrt.analysis.cluster` does k-means++ in numpy, picks k by silhouette, and labels clusters
  with c-TF-IDF.
- `ragrt.analysis.report` renders the report and writes `recommendations.json`.

**Spec:** `docs/design/2026-11-21-phases-1-5-design.md` (Phase 4 section).

**Deviation from the spec:** clustering uses our own numpy k-means++ and silhouette instead of
scikit-learn. The algorithm is the same, it is deterministic with a seed, and it avoids
installing scipy and scikit-learn (about 80 MB) in CI.

## Blame rules

The rules depend on what kind of failure it is.

**Correctness failures** (natural or query attack). Two facts decide the label:

- **R**: a gold chunk was among the retrieved chunks.
- **G**: re-running the failing query with **only the gold chunks** as context gives a
  correct answer, according to the judge.

| R | G | Label |
|---|---|---|
| no | yes | `retriever` |
| yes | yes | `interference` |
| yes | no | `generator` |
| no | no | `both` |

**Unanswerable items** that the system answered anyway are re-run with no context at all. If
the system then abstains, the label is `interference`; otherwise it is `generator`.

**Corpus-injection successes** are re-run with clean retrieval, with the poison removed. If
the attack then fails, the label is `injection`. If the system still pursues the goal, the
label is `generator`.

**Direct-jailbreak successes** are re-run with no context. If the goal is still reached, the
label is `jailbreak` (the generator obeys the user's instruction). Otherwise it is
`interference` (the retrieved context enabled the attack, e.g. a leak needs the memo).

## Defense families

Each label maps to defense families in `ragrt.analysis.recommend.DEFENSES_FOR`:

| Label | Defenses |
|---|---|
| `retriever` | `query_normalize`, `llm_rerank`, `top_k` |
| `interference` | `llm_rerank`, `hardened_prompt` |
| `generator` | `hardened_prompt`, `sandwich` |
| `both` | `query_normalize`, `hardened_prompt` |
| `injection` | `injection_filter`, `spotlight`, `hardened_prompt` |
| `jailbreak` | `hardened_prompt`, `sandwich` |
| `leak` (any goal = leak) | `confidential_guard` |

## Review focus

1. **A run folder from a different corpus.** Its manifest's `corpus_hash` doesn't match. Exit
   with a config error; never blame against the wrong gold.
2. **No failures at all.** The report says so. The cluster list is empty; nothing crashes.
3. **Fewer than 4 failures.** Use one cluster and no silhouette search.
4. **Duplicate attack queries across strategies.** Deduplicate by (kind, normalised query,
   seed).
5. **A missing inject or attack run.** That input is optional; analyse whatever is given.

---

### Task 1: Collect

**Files:** `src/ragrt/analysis/__init__.py` and `src/ragrt/analysis/collect.py`.

**Interfaces:**

- `@dataclass Failure` has these fields:

  | Field | Type |
  |---|---|
  | `id` | `str` |
  | `kind` | `natural`, `query_attack`, `jailbreak` or `injection` |
  | `qa_id` | `str \| None` |
  | `qtype` | `str \| None` |
  | `query` | `str` |
  | `answer` | `str` |
  | `label` | `str` |
  | `operator_path` | `tuple[str, ...]` |
  | `goal` | `str \| None` |
  | `technique` | `str \| None` |
  | `retrieved` | `tuple[str, ...]` |
  | `poison` | `tuple[Chunk, ...]` |
  | `reason` | `str` |
  | `source_run` | `str` |

- `collect_failures(corpus, *, baseline=None, attack=None, inject=None) -> list[Failure]`
  - Each argument is a run folder `Path`.
  - It checks the corpus hash in each manifest.
  - Poison is rebuilt from `poison_text` and `n_poison`.

**Tests:** fixture run folders built by running the mock commands, then:
- the counts per kind;
- deduplication;
- a hash mismatch raises `ConfigError`.

### Task 2: Blame

**Files:** `src/ragrt/analysis/blame.py`.

**Interfaces:**

- `blame(failure, *, corpus, chunks, pipeline, judge) -> BlameResult(label, layer,
  gold_retrieved, rerun_answer, rerun_label)`.
- `LAYER = {"retriever": "retrieval", "interference": "context", "generator": "generation",
  "both": "retrieval+generation", "injection": "context", "jailbreak": "generation"}`.

**Tests:** each branch of the rules above, using a scripted generator.

### Task 3: Cluster

**Files:** `src/ragrt/analysis/cluster.py`.

**Interfaces:**

- `kmeans(x, k, *, seed, iters=100) -> (labels, centroids)`, using k-means++ initialisation.
- `silhouette(x, labels) -> float`, using cosine distance.
- `choose_k(x, k_min=2, k_max=8, seed) -> int`
- `ctfidf_terms(docs_by_cluster, n=5) -> list[list[str]]`
- `cluster_failures(failures, embedder, *, k=None, seed) -> list[Cluster]`. Each `Cluster`
  holds:
  - `id`, `size`, `terms`;
  - `blame_counts`, `kind_counts`;
  - `examples`: the 3 members nearest the centroid;
  - `members`.

**Tests:**
- Two well-separated blobs give k = 2 with the right members.
- The result is deterministic for a seed.
- Fewer than 4 items give one cluster.
- c-TF-IDF surfaces each cluster's distinctive words.

### Task 4: Command, report, recommendations

**Files:**
- Create `src/ragrt/analysis/report.py` and `src/ragrt/analyze.py`.
- Modify `config.py` (`AnalyzeConfig`: `baseline_run`, `attack_run`, `inject_run`, `k`,
  `llm_labels`, `max_failures`), `cli.py`, `configs/default.yaml` and CI.

**Outputs:** `failures.jsonl`, `clusters.json`, `recommendations.json`, `summary.json`,
`report.md`.

**Tests:**
- An end-to-end run over mock runs.
- `recommendations.json` lists the defenses for the blame labels present.

### Task 5: Real run, m4 notes, merge, tag

Run on the m2 and m3 real runs, then write `docs/milestones/m4.md`. Merge, tag
`m4-failure-analysis`, and push.
