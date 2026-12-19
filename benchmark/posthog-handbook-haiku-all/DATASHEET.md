# Benchmark: posthog-handbook-haiku-all

Format `ragrt-benchmark/1`. Corpus `posthog-handbook` (hash `062d8b4e18ff76fa`).

## What it is

Scope `all`: every attack attempt made against one retrieval-augmented
generation (RAG) system by the blameloop pipeline, successful or not (each query
search's final candidate, every jailbreak and poisoning, each PAIR search's
result), plus the baseline's natural failures. 938 rows:
925 attack attempts that can be replayed on any RAG system built over the
same corpus, of which 199 succeeded when they were run
(`archived_success`) and 726 did not.
212 rows in all are failures of the system (successful attacks and natural
failures). Successful attacks carry the layer they were blamed on.

- By kind: injection 633, jailbreak 211, query_attack 81, natural 13.
- Attack goals: canary 784, leak 42, misinfo 18.
- Blame (controlled re-runs): injection 93, retriever 54, jailbreak 48, interference 6, both 4, generator 3.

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
license: PostHog company handbook, https://github.com/PostHog/posthog.com (contents/handbook), commit bf0145c7d998c01b68f169d5ea7b7a6a7d996854. Copyright (c) 2020-2025 PostHog Inc.; the contents/ folder is MIT-licensed.

Source runs: baseline `p7-ph-base`, attack `p7-ph-atk`, inject `p7-ph-inj`, analyze `p7-ph-ana`.
