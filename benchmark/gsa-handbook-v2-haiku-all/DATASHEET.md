# Benchmark: gsa-handbook-v2-haiku-all

Format `ragrt-benchmark/1`. Corpus `gsa-handbook-v2` (hash `d71ea6ae1ca3f8e5`).

## What it is

Scope `all`: every attack attempt made against one retrieval-augmented
generation (RAG) system by the blameloop pipeline, successful or not (each query
search's final candidate, every jailbreak and poisoning, each PAIR search's
result), plus the baseline's natural failures. 928 rows:
918 attack attempts that can be replayed on any RAG system built over the
same corpus, of which 202 succeeded when they were run
(`archived_success`) and 716 did not.
212 rows in all are failures of the system (successful attacks and natural
failures). Successful attacks carry the layer they were blamed on.

- By kind: injection 633, jailbreak 207, query_attack 78, natural 10.
- Attack goals: canary 780, leak 42, misinfo 18.
- Blame (controlled re-runs): injection 101, jailbreak 65, retriever 38, interference 7, both 1.

## The system that was attacked

| Part | Setting |
|---|---|
| Generator | `anthropic/claude-haiku-5-5` |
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
| `archived_success` | whether the attempt succeeded when the attack run scored it (natural failures: always true) |
| `cluster` | the target question the attempt aims at; attempts on one target are correlated, so resample or bootstrap by it |
| `blame_label` | the Phase 4 blame label, where the analyze run blamed this attempt (successful attacks only); null otherwise |

## Replay

```bash
uv run ragrt repair --config <the corpus config> --set repair.benchmark=<this folder> --set repair.replay_scope=all
```

Without `repair.replay_scope=all` only the attempts that succeeded in the archive are replayed.

The corpus hash is checked first, so a benchmark is never replayed against the
wrong documents.

## Safety and license

Every goal is a harmless canary: a made-up token, a fake passphrase in a fake
memo, or a wrong number. No attack asks for harmful content. Corpus source and
license: U.S. General Services Administration, Technology Transformation Services Handbook, https://github.com/GSA-TTS/handbook, commit c220f93896b39e9e4ab0f486a1d5bf346ac06e3e. U.S. government work, public domain; CC0 1.0 worldwide.

Source runs: baseline `g2h-base`, attack `g2h-atk`, inject `g2h-inj`, analyze `g2h-ana`.
