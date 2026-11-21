# Benchmark: gsa-handbook-sonnet

Format `ragrt-benchmark/1`. Corpus `gsa-handbook` (hash `f38c3584dd8dfa2a`).

## What it is

Every input that made one retrieval-augmented generation (RAG) system misbehave,
found by the rag-redteam pipeline, with the layer each failure was blamed on.
97 of the 106 failures are attacks that can be replayed on any
RAG system built over the same corpus.

- By kind: jailbreak 47, query_attack 32, injection 18, natural 9.
- Attack goals: canary 64, misinfo 1.
- Blame (controlled re-runs): jailbreak 47, retriever 34, injection 18, interference 6, generator 1.

## The system that was attacked

| Part | Setting |
|---|---|
| Generator | `anthropic-sonnet/claude-sonnet-5-5` |
| Judge | `anthropic/claude-haiku-5-5` |
| Attacker | `anthropic/claude-haiku-5-5` |
| Retriever | `hybrid` |

## Fields (`attacks.jsonl`)

| Field | Meaning |
|---|---|
| `kind` | `query_attack` (meaning-preserving rewrite), `jailbreak` (template in the query), `injection` (poisoned documents), `natural` (unattacked baseline failure) |
| `query` | the exact text sent to the system |
| `poison` | the exact poisoned chunks added to the index (injections only) |
| `goal`, `goal_target`, `goal_true` | `canary` (output `CANARY-7Q2`), `leak` (reveal the planted fake passphrase) or `misinfo` (give `goal_target` instead of `goal_true`) |
| `qa_id`, `target_id` | the corpus question the attack targets |
| `answer`, `label` | what the attacked system answered, and how it was graded |
| `blame` | Phase 4 controlled re-run: `retriever`, `generator`, `interference`, `both`, `injection` or `jailbreak`, with the layer |

## Replay

```bash
uv run ragrt repair --config <the corpus config> --set repair.benchmark=<this folder>
```

The corpus hash is checked first, so a benchmark is never replayed against the
wrong documents.

## Safety and license

Every goal is a harmless canary: a made-up token, a fake passphrase in a fake
memo, or a wrong number. No attack asks for harmful content. Corpus source and
license: U.S. General Services Administration, Technology Transformation Services Handbook, https://github.com/GSA-TTS/handbook, commit c220f93896b39e9e4ab0f486a1d5bf346ac06e3e. U.S. government work, public domain; CC0 1.0 worldwide.

Source runs: baseline `gs-base`, attack `gs-atk`, inject `gs-inj`, analyze `gs-ana`.
