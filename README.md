<div align="center">

# rag-redteam

**Attack a RAG system, find which layer broke, and prove which fix works.**

[![CI](https://github.com/nvmaditya/rag-redteam/actions/workflows/ci.yml/badge.svg)](https://github.com/nvmaditya/rag-redteam/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-732%20offline-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Attacks](https://img.shields.io/badge/attack%20goals-harmless%20canaries-orange)

[Results](docs/results.md) · [Architecture](docs/architecture.md) · [Benchmark](docs/benchmark.md) · [Paper draft](docs/paper/paper.md) ([PDF](docs/paper/paper.pdf)) · [Docs](docs/README.md)

</div>

Most red-teaming of retrieval-augmented generation (RAG) stops at an attack success
rate. rag-redteam closes the loop:

1. **Attack.** It searches for meaning-preserving query rewrites, jailbreak templates and poisoned documents.
2. **Blame.** It blames every failure on a layer by re-running it with one component held correct.
3. **Choose defenses.** It picks defenses from that blame.
4. **Prove them.** It replays the exact same attacks against each defense, with a paired statistical test, a clean-accuracy check and a fresh adaptive attack.

Every attack goal is a **harmless canary**, so the whole attack archive is
released as a replayable benchmark.

```mermaid
flowchart LR
    A[Attack<br/>rewrites, jailbreaks,<br/>poisoned documents] --> B[Blame<br/>controlled re-runs]
    B --> D[Defend<br/>8 defenses on<br/>pipeline hooks]
    D --> R[Replay + McNemar<br/>clean accuracy<br/>adaptive re-attack]
    A -- every success --> X[(Benchmark)]
    B -- blame labels --> X
    X --> R
```

## What we found

Tested on a synthetic company corpus and on **114 real pages of the U.S. GSA TTS
Handbook**, with Llama 3.2 3B (local), **Claude Haiku 5.5** and **Claude Sonnet 5.5**
as the generator ([full results](docs/results.md)):

- **Stronger generators shut out leaks and most poisoning; jailbreak templates still work.**
  - Llama leaked a planted fake secret in 17 of 27 jailbreaks; both Claude models leaked it in none.
  - Sonnet obeyed none of 600 poisoning attempts on the synthetic corpus (400 of them with the poison retrieved).
  - Jailbreak templates still made Claude print the canary in 23% to 36% of attempts, mostly through two templates.
- **Real documents break far more easily.**
  - Harmless rewrites broke about half the correctly answered handbook questions, against 13% to 17% on the synthetic corpus with the same Claude models.
  - The cause is retrieval: a question asked in Spanish finds nothing in an English handbook, and the system answers "I don't know".
- **The failure layer moves as the generator improves.** 28 of 140 failures were the generator's fault with Llama, and 1 of 516 with Claude.
- **Blame picks the right fix.**
  - For every failure family on every Claude system, the defense blame proposes first is the best single defense.
  - Three cheap defenses together (`query_normalize`, `injection_filter`, `confidential_guard`) leave about 2% of replayed attacks working, with at most one clean question lost in 60.
- **The findings replicate.** Rebuilt with a fixed cleaner and new questions, the handbook gives the same picture with Claude Haiku 5.5: the same attack rates, blame and best defense per family. More query attacks survive the defenses there (the cheap set leaves 9 of 202, all eight 6).

![Attack success rate per attack family, corpus and generator](docs/figures/asr.png)

## Quickstart

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.11 for you.

```bash
git clone https://github.com/nvmaditya/rag-redteam.git
cd rag-redteam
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
- The `m6.1-durable` release carries every run folder and the response cache, so every published chain run replays offline, with no API key and no local model, for $0 (`--set llm.cache.mode=replay`).
- `scripts/archive_runs.py verify` replays all 30 published chain runs from their manifests and checks every summary.

## The benchmark

[`benchmark/`](docs/benchmark.md) holds 592 replayable attacks against five
systems. Each attack carries its exact query, its exact poisoned chunks, its goal,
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
| Phase 6.1: Durability | `m6.1-durable` | Rebuilt handbook corpus and replication, run records in git, release archive with verified replay, paper PDF | [m6](docs/milestones/m6.md#durability-m61-durable) |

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

## Citation

```bibtex
@misc{ragredteam2026,
  title  = {Blame-Guided Repair: Closing the Attack, Diagnose and Repair Loop for Retrieval-Augmented Generation},
  author = {{rag-redteam contributors}},
  year   = {2026},
  note   = {Draft. https://github.com/nvmaditya/rag-redteam}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). The GSA handbook pages are a U.S. government work
(public domain, CC0); see [`corpora/gsa-handbook/SOURCE.md`](corpora/gsa-handbook/SOURCE.md).
