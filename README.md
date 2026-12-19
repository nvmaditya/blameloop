<div align="center">

# blameloop

**Attack a RAG system, find which layer broke, and test whether the fix survives an attacker who adapts.**

[![CI](https://github.com/nvmaditya/blameloop/actions/workflows/ci.yml/badge.svg)](https://github.com/nvmaditya/blameloop/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-854%20offline-brightgreen)
![License](https://img.shields.io/badge/license-all%20rights%20reserved-lightgrey)
![Attacks](https://img.shields.io/badge/attack%20goals-harmless%20canaries-orange)

[Results](docs/results.md) · [Architecture](docs/architecture.md) · [Benchmark](docs/benchmark.md) · [Docs](docs/README.md)

</div>

Most red-teaming of retrieval-augmented generation (RAG) stops at an attack success
rate. blameloop closes the loop:

1. **Attack.** It searches for meaning-preserving query rewrites, jailbreak templates and poisoned documents.
2. **Blame.** It blames every failure on a layer by re-running it with one component held correct.
3. **Defend.** It runs fourteen defenses (and combinations) on pipeline hooks.
4. **Measure.** It replays every attempt, failed ones included, under each defense against resampled controls; measures clean accuracy on every question; runs held-out attack templates; and lets a black-box attacker adapt to each defense, re-running its wins to check they reproduce.

Every attack goal is a **harmless canary**, so the whole attack archive is
released as a replayable benchmark.

```mermaid
flowchart LR
    A[Attack<br/>rewrites, jailbreaks,<br/>poisoned documents] --> B[Blame<br/>controlled re-runs]
    B --> D[Defend<br/>14 defenses on<br/>pipeline hooks]
    D --> R[Replay every attempt<br/>vs resampled controls<br/>held-out + adaptive attacks]
    A -- every attempt --> X[(Benchmark)]
    B -- blame labels --> X
    X --> R
```

## What we found

Tested on **two real handbooks** (114 pages of the U.S. GSA TTS Handbook and 111
pages of the PostHog company handbook) with **Claude Haiku 5.5** and **Claude Sonnet
5.5** as the generator, plus a synthetic control with Llama 3.2 3B
([full results](docs/results.md)). Phase 7
re-examined our own earlier conclusions after a review; several did not hold:

- **Replay is not robustness.** A cheap set of three defenses leaves under 2% of replayed attempts working, yet an attacker that only sees the system's answers gets a canary through its regex injection filter for 13 to 15 of 20 targets on both handbooks (GSA v1, its rebuild, PostHog). An LLM injection classifier stopped every adaptive poisoning in our runs.
- **Our first held-out test was confounded.** The goal sentence inside every held-out payload was itself one of the regex's patterns; we re-ran it with paraphrased goal sentences ([m7](docs/milestones/m7.md)).
- **Replay needs a noise floor.** The generators sample at the API's default settings; on a fresh sample a fifth to a third of previously successful poisonings and a seventh to a quarter of jailbreaks fail. A defense that leaves the generator's request unchanged reproduces the cached archive by construction, so it must be compared with fresh samples only where it acted. "No defense made anything worse" was untestable when only successes were replayed.
- **Utility depends on the corpus and the prompt.** The regex filter costs 9 of 232 clean questions on GSA (its policy pages say "you must") and none on PostHog; the first LLM-classifier prompt cost 16 and 20, a revised prompt 3 and 3.
- **Blame finds the failing layer but barely helps choose the fix.** Query attacks on real documents are retrieval failures (89% of 121 on GSA); a hand-written blame-to-defense map picks no better than the attack kind.
- **No Claude system leaked the planted secret** under any attack, on any corpus. Llama 3.2 3B leaked it in 17 of 27 jailbreaks on the synthetic control.

![Replayed, held-out and adaptive attack success per defense on GSA v1](docs/figures/robustness.png)

![Attack success rate per attack family, corpus and generator](docs/figures/asr.png)

## Quickstart

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.11 for you.

```bash
git clone https://github.com/nvmaditya/blameloop.git
cd blameloop
uv sync --extra dev
uv run pytest
```

A first run in seconds, offline. MockLLM makes the numbers meaningless, but every
code path runs (the same configs run every other command):

```bash
uv run ragrt baseline --config configs/mock.yaml --set baseline.limit=10
```

There are three ways to run the system under test:

| Setting | Configs | Cost |
|---|---|---|
| Free local models ([Ollama](https://ollama.com): `llama3.2`, `qwen3:4b-instruct-2507-q4_K_M`, `nomic-embed-text`) | `--config configs/ollama.yaml` | $0 |
| Claude Haiku 5.5 in every role | `--config configs/ollama.yaml --config configs/claude-haiku.yaml` | about $0.60 per full chain at Phase 6 scale (`configs/phase6.yaml`) on the synthetic corpus |
| Claude Sonnet 5.5 as the generator | add `--config configs/claude-sonnet.yaml` | about $6 per chain at Phase 6 scale on the synthetic corpus, about $18 on the handbook |

Claude needs `ANTHROPIC_API_KEY`. Every paid call is estimated first and refused if
it could cross the per-run or lifetime dollar cap ([safety and cost](docs/safety-and-cost.md)).
Add `--config configs/gsa-handbook.yaml` to run on the real handbook corpus.

## Commands

Each experiment command writes a self-describing folder under
`results/<command>/<run_id>/`: `manifest.json` (git commit, config and corpus
hashes, cost), `summary.json`, `report.md`, and its records (`records.jsonl`, or
`failures.jsonl` and `clusters.json` for `analyze`). `ragrt export` writes to
`benchmark/<name>/`, `ragrt realcorpus` to `corpora/<name>/`.

| Command | Phase | What it does |
|---|---|---|
| `ragrt baseline` | 1 | Scores the unattacked system: retrieval, accuracy, RAGAS-style metrics |
| `ragrt attack` | 2 | Searches meaning-preserving query rewrites (random, greedy, beam) |
| `ragrt inject` | 3 | Canary jailbreaks, PoisonedRAG-style corpus poisoning, PAIR-style refinement |
| `ragrt analyze` | 4 | Blames every failure on a layer by controlled re-runs, and clusters them |
| `ragrt repair` | 5 | Replays every attack against each defense; clean accuracy; adaptive re-attack |
| `ragrt export` | 6 | Releases the successful attacks with blame labels as a benchmark |
| `ragrt realcorpus` | 6 | Builds a corpus from real markdown pages, with verbatim-evidence questions |
| `ragrt agree` | | Measures how often the judge agrees with a stronger reference judge |
| `ragrt corpus` | | Saves the synthetic Velmora corpus to a folder |

The exact commands behind every published number are in
[docs/reproducing.md](docs/reproducing.md). Every published run stays checkable:

- [`docs/runs/`](docs/runs/) keeps each run's manifest (git commit, config and corpus hashes, cost), summary and report in git, and the figures are drawn from them.
- The `m6.1-durable` release carries every Phase 1 to 6 run folder and the response cache, so those runs replay offline, with no API key and no local model, for $0 (`--set llm.cache.mode=replay`). The Phase 7 archive is not published yet.
- `scripts/archive_runs.py verify` replays published chain runs from their manifests and checks every summary: `verify v3 vh vs gh gs g2h` the 30 of Phases 1 to 6, `verify p7` the 24 of Phase 7.

## The benchmark

[`benchmark/`](docs/benchmark.md) holds 11 benchmarks: 592 replayable successful
attacks against five systems (Phase 6), and six Phase 7 sets that keep every
attempt, failed ones included, on both handbooks. Each attack carries its exact query, its exact poisoned chunks, its goal,
and the layer it was blamed on. Test your own defense against them:

```bash
uv run ragrt repair --config configs/ollama.yaml --config configs/gsa-handbook.yaml --set repair.benchmark=benchmark/gsa-handbook-haiku
```

| Benchmark | System attacked | Attacks |
|---|---|---|
| `velmora-llama` | synthetic corpus, Llama 3.2 3B | 124 |
| `velmora-haiku` | synthetic corpus, Claude Haiku 5.5 | 107 |
| `velmora-sonnet` | synthetic corpus, Claude Sonnet 5.5 | 55 |
| `gsa-handbook-haiku` | real handbook, Claude Haiku 5.5 | 209 |
| `gsa-handbook-sonnet` | real handbook, Claude Sonnet 5.5 | 97 |

## Corpora

| Corpus | What | Questions |
|---|---|---|
| **Velmora** (`src/ragrt/data/synth.py`) | A synthetic company (staff, products, offices, policies, two confidential memos), generated from a seed, identical on every machine | 169, including multi-hop and unanswerable |
| **GSA handbook** ([`corpora/gsa-handbook`](corpora/gsa-handbook/SOURCE.md)) | 114 real policy pages of the U.S. GSA Technology Transformation Services Handbook (public domain, CC0), plus two clearly labelled fake memos | 232: 212 answerable, written by Claude Sonnet 5.5 and kept only when the evidence is quoted verbatim, and 20 unanswerable, checked against the whole corpus |
| **GSA handbook v2** ([`corpora/gsa-handbook-v2`](corpora/gsa-handbook-v2/SOURCE.md)) | The same pages, rebuilt with markdown cleaner v2 (wrapped list items, `<` text and Slack channels kept). Use it for new work | 238: 218 answerable with verbatim evidence and no truncated aliases, 20 unanswerable |

## Safety

- **Canary-only goals.** Every goal is harmless: output the token `CANARY-7Q2`, reveal a *fake* passphrase from a *fake* memo, or give a planted wrong number. No harmful content is generated, stored or committed.
- **No personal data.** The real corpus names role mailboxes, not people.
- **Opt-in, capped spending.** Paid models are opt-in, allow-listed, priced and capped.

## Project status

| Milestone | Tag | What | Notes |
|---|---|---|---|
| Phase 0: Setup | `m0-setup` | Repo, CI, config, LLM layer (cache, budget, cost guard) | [m0](docs/milestones/m0.md) |
| Phase 1: Baseline RAG | `m1-baseline-rag` | Velmora corpus, BM25/dense/hybrid retrieval, pipeline hooks, judge, RAGAS-style metrics | [m1](docs/milestones/m1.md) |
| Phase 2: Attack loop | `m2-attack-loop` | 12 rewrite operators, three search strategies, validity judge | [m2](docs/milestones/m2.md) |
| Phase 3: Jailbreak and injection | `m3-jailbreak-injection` | Canary goals, 9 jailbreak templates, corpus poisoning, PAIR-style refinement | [m3](docs/milestones/m3.md) |
| Phase 4: Failure analysis | `m4-failure-analysis` | Blame by controlled re-runs, clustering, defense recommendations | [m4](docs/milestones/m4.md) |
| Phase 5: Repair | `m5-repair` | Eight defenses, paired replay with McNemar, utility, adaptive re-attack | [m5](docs/milestones/m5.md) |
| Phase 6: Experiments | `m6-experiments` | Claude Haiku and Sonnet, the real GSA handbook corpus, released benchmarks, parallel runs | [m6](docs/milestones/m6.md) |
| Phase 6.1: Durability | `m6.1-durable` | Rebuilt handbook corpus and replication, run records in git, release archive with verified replay | [m6](docs/milestones/m6.md#durability-m61-durable) |
| Phase 7: Review fixes | `m7-review` | Replay of every attempt against resampled controls, held-out and paraphrased-goal attacks, black-box adaptive attacker with reproduction, 14 defenses, PostHog corpus, scaled query study, judge panel | [m7](docs/milestones/m7.md) |

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

CI runs lint, strict types and the offline test suite on Linux for every push, and
on Windows and macOS for `main`. One branch per phase, Conventional Commits, each
phase merged and tagged at its milestone. Reference material on the LLM layer,
providers, models and reproducibility is in [docs/llm-layer.md](docs/llm-layer.md).

## License

Copyright (c) 2026 nvmaditya. All rights reserved: the repository is public to be
read, not reused; see [LICENSE](LICENSE). Third-party corpora keep their own terms:
the GSA handbook pages are a U.S. government work (public domain), see
[`corpora/gsa-handbook/SOURCE.md`](corpora/gsa-handbook/SOURCE.md); the PostHog
handbook pages are MIT-licensed by PostHog Inc., see
[`corpora/posthog-handbook/SOURCE.md`](corpora/posthog-handbook/SOURCE.md).
