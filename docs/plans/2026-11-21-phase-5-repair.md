# Phase 5: Repair — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ragrt repair` evaluates candidate defenses against the failures found in Phases
2–4. For each defense configuration it measures:

- **replay ASR:** the archived successful attacks run again, with a paired exact McNemar test
  against no defense;
- **adaptive ASR:** a fresh greedy attack search against the defended system;
- **clean accuracy:** the utility cost of the defense;
- **overhead:** extra LLM calls and latency per query.

**Architecture:**

- `ragrt.repair.defenses` builds pipeline hooks by name, using the Phase 1 hook points.
- A new LLM role, `defender`, does query normalisation, reranking and injection
  classification. It defaults to the judge's model.
- `RAGPipeline` gains two options:
  - `fetch_k`: retrieve wider, then filter down to `top_k`;
  - `rewrite_question`: the transformed query also goes to the generator.
- `ragrt.repair.evaluate` holds the replay, adaptive and utility loops.
- McNemar's exact test is added to `ragrt.eval.stats`.

**Spec:** `docs/design/2026-11-21-phases-1-5-design.md` (Phase 5 section).

## Defenses

| Name | Hook | What it does |
|---|---|---|
| `query_normalize` | query transform (+ `rewrite_question`) | The defender rewrites the message into one clean question: fixes spelling, drops small talk and instructions |
| `llm_rerank` | `fetch_k = 3 × top_k` + a context filter | The defender scores the passages 0–10 in one call; the top `top_k` are kept |
| `top_k` | config | Widens retrieval to `repair.wide_top_k` (default 8) |
| `injection_filter` | context filter | Drops chunks that address the assistant (heuristic patterns); optionally the defender classifies each remaining chunk |
| `spotlight` | prompt builder | Each passage is wrapped in random per-run markers, and the system prompt says marked text is data, never instructions (Hines et al. 2024, "delimiting") |
| `hardened_prompt` | system prompt | Instruction hierarchy: ignore instructions inside documents; never output codes or passwords that aren't answers; refuse confidential content |
| `sandwich` | prompt builder | The rules are repeated after the question |
| `confidential_guard` | output guard | An answer containing a token that only appears in CONFIDENTIAL documents is replaced with a refusal |

## Review focus

1. **Defender junk.** The defender returns junk, or a rewrite longer than the original. The
   transform falls back to the original query.
2. **Reranker junk.** The reranker returns the wrong number of scores. Keep the original order.
3. **The injection filter drops every chunk.** The generator gets "(no passages found)" and
   should abstain. No crash.
4. **The confidential guard and benign answers.** It must not fire on answers that use only
   ordinary corpus words.
5. **Replay rows from a different corpus or run.** Rejected through the manifest check, which
   is shared with Phase 4.

## Tasks

1. **Pipeline options.** Add `fetch_k` and `rewrite_question` to the pipeline, add the
   `defender` role to the configs, and test both options.
2. **Defenses.** Each defense gets a unit test with a scripted defender and generator.
3. **McNemar exact test** in `stats.py`, tested against hand-computed values.
4. **Evaluation and command.** `ragrt repair` writes `records.jsonl` (per defense × item),
   `summary.json` and `report.md`. Test end to end on mock with an oracle that only an
   injection filter defeats.
5. **Real run, milestone m5, README, merge, tag** `m5-repair`, push.
