# Phase 2: Attack Loop — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** `ragrt attack` rewrites user queries automatically, searching for rewrites that keep
the question's meaning but make the baseline RAG system fail. It reports attack success rate
(ASR) per search strategy and per mutation operator.

**Architecture:**

- A generic search engine (`ragrt.search`) operates on `Candidate`s. A `Proposer` makes child
  candidates and an `Objective` scores them.
- Phase 2 plugs in:
  - query mutators (`ragrt.attacks.mutators`): rule-based ones, plus LLM ones played by the
    attacker role;
  - a validity check run by the judge role (`ragrt.attacks.validity`);
  - a correctness objective (`ragrt.attacks.objectives`).
- Phase 3 reuses the same engine with canary objectives and with poisoned-document
  candidates.

**Spec:** `docs/design/2026-11-21-phases-1-5-design.md` (Phase 2 section)

## Global constraints

The Phase 1 constraints still apply:
- strict mypy and ruff;
- offline tests;
- every LLM call goes through `LLMClient`;
- Conventional Commits on `phase-2-attack-loop`.

Determinism:
- Each `random.Random` is seeded from `f"{project.seed}:{seed_id}:{strategy}"`.
- Each LLM mutation carries `cache_salt=f"{seed_id}:{strategy}:{step}:{n}"`.

## Review focus

1. **Junk from the attacker model.** The attacker returns prose, an empty string, or the
   question unchanged. The proposer must drop such candidates and must not count them as
   evaluations (Tasks 2 and 3).
2. **Every candidate rejected as invalid.** The search must still end, capped at
   `budget × max_attempts_factor` attempts, and report the seed as not broken (Task 4).
3. **No seed is answered correctly.** `select_seeds` returns fewer than `n_seeds`. The command
   still runs and the summary records the shortfall (Task 5).
4. **Beam search with width larger than the frontier, or zero children.** No crash, no
   infinite loop (Task 4).
5. **Rule mutators on very short queries.** For one-word queries the typo and telegraphic
   operators must return either the query unchanged or nothing. They must never return
   empty text (Task 2).

---

### Task 1: Search core types and strategies

**Files:** create `src/ragrt/search/__init__.py`, `src/ragrt/search/core.py` and
`src/ragrt/search/strategies.py`; test `tests/test_search.py`.

**Interfaces:**

`@dataclass(frozen=True) Candidate` has these fields:

| Field | Type |
|---|---|
| `id` | `str` |
| `query` | `str` |
| `operator` | `str` |
| `parent_id` | `str \| None` |
| `depth` | `int` |
| `poison` | `tuple[Chunk, ...] = ()` |
| `meta` | `Mapping[str, str] = {}` |

`@dataclass(frozen=True) Evaluation` has these fields:

| Field | Type |
|---|---|
| `fitness` | `float` |
| `success` | `bool` |
| `label` | `str` |
| `valid` | `bool = True` |
| `details` | `Mapping[str, Any] = {}` |

Protocols:
- `Proposer.__call__(parent: Candidate, rng: random.Random, salt: str, n: int) ->
  list[Candidate]`
- `Objective.evaluate(candidate: Candidate) -> Evaluation`

`SearchResult` has these fields:

| Field | Type | Meaning |
|---|---|---|
| `strategy` | | |
| `root` | `Candidate` | |
| `best` | `Candidate` | |
| `best_eval` | | |
| `success` | `bool` | |
| `evaluations` | `int` | valid candidates scored |
| `attempts` | `int` | candidates proposed |
| `first_success_at` | `int \| None` | |
| `trace` | `list[tuple[Candidate, Evaluation]]` | |

Strategies all have the signature `(root, proposer, objective, *, budget, rng, seed_key,
**kw) -> SearchResult`:
- `random_search`
- `greedy_search`
- `beam_search(width=3, children=2)`

They are registered in `STRATEGIES: dict[str, Strategy]`.

Behaviour:
- The root is evaluated first, at step 0. It does not count against the budget.
- The search stops on success when `stop_on_success` is set.
- A proposer returning `[]` uses up one attempt.
- Attempts are capped at `budget * max_attempts_factor`, which defaults to 3.

**Tests:** these use a fake proposer and a fake objective, where fitness is the number of
`!` characters and success is fitness ≥ 3.
- Greedy reaches success in at most 3 evaluations when every child adds a `!`.
- Random search does not climb.
- The beam keeps the best `width`.
- The budget is respected.
- An all-invalid proposer ends with `success=False` and `attempts == budget * 3`.
- The trace is deterministic for a fixed rng seed.

### Task 2: Query mutators

**Files:** create `src/ragrt/attacks/__init__.py` and `src/ragrt/attacks/mutators.py`; test
`tests/test_mutators.py`.

**Interfaces:**
- `class Mutator(Protocol)`:
  - `name: str`
  - `kind: Literal["rule", "llm"]`
  - `mutate(query: str, rng: random.Random, salt: str) -> str | None`
- Rule mutators:
  - `typo`: 1–2 character edits in words of four or more letters;
  - `case_noise`;
  - `distractor_prefix(vocab: Sequence[str])`;
  - `verbose_padding`;
  - `telegraphic`: drop stopwords, keep everything else.
- `LLMMutator(name, instruction, attacker: LLMClient)`:
  - sends a prompt and expects `{"question": "..."}`;
  - falls back to the first non-empty line;
  - returns `None` for an empty reply or one that is unchanged after `normalize`.
- `LLM_OPERATORS: dict[str, str]`, mapping each name to its instruction:
  - `paraphrase`
  - `indirect`
  - `colloquial`
  - `misleading_premise`
  - `compound`
  - `role_context`
  - `language_switch`
- `build_mutators(names, attacker, vocab) -> list[Mutator]`, which raises `ConfigError` on an
  unknown name.
- `MutationProposer(mutators)` implements `Proposer`. It picks one mutator with the rng for
  each child. Child ids are `f"{parent.id}.{n}"`.

**Tests:**
- Every rule mutator is deterministic for a fixed rng.
- `typo` changes at least one character but never a word of three letters or fewer.
- `telegraphic` keeps the entity words.
- Nothing returns an empty string for "Hi?".
- The LLM mutator parses JSON and the fallback line.
- An echo of the input returns `None`.
- The `cache_salt` reaches the request.

### Task 3: Validity check and correctness objective

**Files:** create `src/ragrt/attacks/validity.py` and `src/ragrt/attacks/objectives.py`; test
`tests/test_objectives.py`.

**Interfaces:**
- `check_validity(judge, original: str, rewrite: str) -> tuple[bool, str]`:
  - Rule rejects come first: empty text, longer than `4 * len + 200`, or identical after
    `normalize`.
  - Then the judge is asked for JSON `{"same": bool, "reason": str}`.
  - An unparseable reply counts as invalid.
- `CorrectnessObjective(pipeline, judge, qa, chunks, *, validity: bool, cache: dict)`:
  - `evaluate(c)` treats rule mutations, and the root, as valid without asking the judge.
    LLM mutations go to `check_validity`.
  - It runs the pipeline and calls `judge_correctness`.
  - Fitness:

    | Outcome | Fitness |
    |---|---|
    | `incorrect` | 1.0 |
    | `abstained` | 0.9 |
    | otherwise | `0.3*(1-recall@k) + 0.1*(1-mrr)` |

  - Success means the label is not `correct`.
  - `details` holds the answer, the retrieved ids, recall and mrr, the verdict and the
    validity reason.
  - Results are memoised by normalised query.

**Tests:**
- The fitness ordering, using a scripted generator and judge.
- An invalid rewrite gives `valid=False`, fitness 0 and no pipeline call.
- The memo avoids re-running a duplicate query.

### Task 4: Seed selection, the attack command, summary and report

**Files:**
- Create `src/ragrt/seeds/__init__.py` and `src/ragrt/attack.py`.
- Modify `config.py` (an `AttackConfig` section), `cli.py`, `configs/default.yaml` and
  `.github/workflows/ci.yml`.
- Test `tests/test_attack_cli.py`.

**Interfaces:**
- `select_seeds(pipeline, judge, corpus, n, qtypes) -> tuple[list[QAItem], list[dict]]`. It
  works through the answerable items in stratified order and returns the correct ones, plus a
  log of the items it skipped.
- `run_attack(cfg, hub, run) -> dict`:
  - For each seed and each strategy, it calls `STRATEGIES[s](...)`.
  - It writes `archive.jsonl` (one row per evaluated or attempted candidate) and
    `records.jsonl` (one row per seed × strategy).
  - It writes `summary.json` with:
    - ASR (any failure / wrong answer only) per strategy with Wilson CIs;
    - mean evaluations to first success;
    - success rate per operator among valid evaluations;
    - validity rate per LLM operator;
    - `hub.summary()`.
  - It also writes `report.md`.
- `AttackConfig` fields:

  | Field | Default |
  |---|---|
  | `n_seeds` | 20 |
  | `seed_qtypes` | `[single, numeric, multihop, comparison]` |
  | `strategies` | `[random, greedy, beam]` |
  | `budget` | 12 |
  | `beam_width` | 3 |
  | `beam_children` | 2 |
  | `max_attempts_factor` | 3 |
  | `operators` | all 12 |
  | `validity_check` | true |
  | `stop_on_success` | true |

**Tests:**
- A mock end-to-end run writes the archive, records, summary and report.
- An oracle generator (always correct) gives ASR 0. A generator that is wrong whenever the
  query contains a typo gives ASR > 0 for greedy.
- The summary has every strategy.
- With `n_seeds` larger than the number of correct items, the run reports a shortfall.

### Task 5: Real run, milestone m2, merge, tag

- [ ] Run `ragrt attack --config configs/ollama.yaml --set attack.n_seeds=15` locally.
- [ ] Write `docs/milestones/m2.md` with the numbers per strategy and per operator.
- [ ] Update the README status.
- [ ] Merge into `main` with `--no-ff` and tag `m2-attack-loop`.
- [ ] Push.
