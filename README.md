<div align="center">

# blameloop

**Break a RAG system, find the layer that failed, and test whether the fix holds.**

[![CI](https://github.com/nvmaditya/blameloop/actions/workflows/ci.yml/badge.svg)](https://github.com/nvmaditya/blameloop/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Tests](https://img.shields.io/badge/tests-854%20offline-brightgreen)
![License](https://img.shields.io/badge/license-all%20rights%20reserved-lightgrey)

</div>

Most red-teaming of retrieval-augmented generation (RAG) ends with an attack
success rate. That number says the system broke, not which part broke or which
fix is worth shipping. blameloop runs the whole loop: it attacks a RAG pipeline,
blames every failure on one layer, applies defenses, and measures what each
defense really stops, including against an attacker who adapts to it.

![One real attack, start to finish: a question asked in Spanish makes the system answer "I don't know"; blame re-runs it with the right passage and names the retriever; the query_normalize defense is added; on replay, query attacks still working drop from 34 to 4, and all 209 saved attacks drop to 3 with three cheap defenses.](docs/media/blameloop-loop.gif)

<sub>One real attack from a run on the U.S. GSA TTS Handbook with Claude Haiku 5.5. These numbers replay saved attacks; an attacker who adapts to the defenses gets much further (see below).</sub>

## How it works

The system under test is an ordinary RAG pipeline:
`query_transforms → retriever → context_filters → prompt_builder → generator → output_guards`.

1. **Attack.** Rewrite questions without changing their meaning (typos, paraphrase, another language), wrap them in jailbreak templates, and plant poisoned documents in the index.
2. **Blame.** Re-run each failure with one part held correct (the right passages, the clean index, the plain question). If the failure goes away, that part was the cause.
3. **Defend.** Fourteen defenses plug into the pipeline's stages, alone or combined.
4. **Measure.** Replay every attempt under each defense against fresh samples, check the cost on clean questions, try held-out attack templates, and let a black-box attacker adapt to each defense.

Every attack goal is a harmless canary (a made-up token, a fake passphrase from a
fake memo, a planted wrong number), so every attack can be kept and shared as a
replayable [benchmark](docs/benchmark.md).

## What it found

Tested on two real handbooks (114 pages of the U.S. GSA TTS Handbook, 111 pages of
the PostHog handbook) with Claude Haiku 5.5 and Claude Sonnet 5.5, plus a
synthetic company corpus with Llama 3.2 3B:

- **Saved attacks are easy to stop; adaptive ones are not.** Three cheap defenses leave under 2% of replayed attempts working, yet an attacker that only sees the answers gets past the regex injection filter for 13 to 15 of 20 targets. An LLM injection classifier stopped every adaptive poisoning.
- **On real documents, retrieval is what breaks.** 89% of successful query attacks on the GSA handbook are blamed on the retriever: asked in Spanish, the system finds nothing in an English handbook.
- **Blame finds the failing layer, but not always the fix.** Mapping blame labels to defenses picks no better than the attack's kind does.
- **Defenses have a corpus-dependent cost.** The regex filter loses 9 of 232 clean questions on the GSA handbook and none on PostHog.
- **No Claude model leaked the planted secret** under any attack. Llama 3.2 3B leaked it in 17 of 27 jailbreaks.

![Attack success per defense on the GSA handbook: replayed, held-out and adaptive attacks](docs/figures/robustness.png)

![Attack success rate per attack family, corpus and generator](docs/figures/asr.png)

## Try it

You need [uv](https://docs.astral.sh/uv/); it installs Python 3.11 for you.

```bash
git clone https://github.com/nvmaditya/blameloop.git
cd blameloop
uv sync --extra dev
uv run pytest
uv run ragrt baseline --config configs/mock.yaml --set baseline.limit=10
```

The last command runs offline in seconds with a mock model. Real runs use local
models through [Ollama](https://ollama.com) for free, or Claude with per-run and
lifetime dollar caps ([safety and cost](docs/safety-and-cost.md)).

## Learn more

- [Results](docs/results.md): the full numbers and tables
- [Architecture](docs/architecture.md): the pipeline hooks, the loop and the LLM layer
- [Benchmark](docs/benchmark.md): the released attacks and how to replay them
- [Reproducing](docs/reproducing.md): the exact command behind every number
- [All docs](docs/README.md)

## License

Copyright (c) 2026 nvmaditya. All rights reserved: this repository is public to be
read, not reused; see [LICENSE](LICENSE). The third-party corpora keep their own
terms (see each folder's `SOURCE.md`).
