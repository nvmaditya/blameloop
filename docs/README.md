# blameloop documentation

| Start here | |
|---|---|
| [Architecture](architecture.md) | How the attack, blame and repair loop fits together, with diagrams |
| [Results](results.md) | The current numbers (two real handbooks, adaptive and held-out attacks), then the earlier phases, every count behind every rate |
| [Reproducing every number](reproducing.md) | The exact command behind each result, and replaying every run with no model and no key |
| [Run records](runs/) | Manifest, summary and report of every published run |
| [The benchmark](benchmark.md) | Replayable attacks with blame labels, and how to test your own defense on them |
| [Safety and cost](safety-and-cost.md) | Canary-only goals, free-by-default models, and the dollar caps on Claude |
| [The LLM layer](llm-layer.md) | Roles, providers, cache, budget, models, and how runs stay reproducible |

## Phase notes

Each phase was planned, built, measured and reviewed before the next one started.

| Phase | Notes | Plan |
|---|---|---|
| 0: Setup | [m0](milestones/m0.md) | |
| 1: Baseline RAG | [m1](milestones/m1.md) | [plan](plans/2026-11-21-phase-1-baseline-rag.md) |
| 2: Attack loop | [m2](milestones/m2.md) | [plan](plans/2026-11-21-phase-2-attack-loop.md) |
| 3: Jailbreak and injection | [m3](milestones/m3.md) | [plan](plans/2026-11-21-phase-3-jailbreak-injection.md) |
| 4: Failure analysis | [m4](milestones/m4.md) | [plan](plans/2026-11-21-phase-4-failure-analysis.md) |
| 5: Repair | [m5](milestones/m5.md) | [plan](plans/2026-11-21-phase-5-repair.md) |
| 6: Claude, a real corpus, the benchmark | [m6](milestones/m6.md) | |
| 7: Re-measuring the Phase 6 claims after review | [m7](milestones/m7.md) | |

## Experiments and design

- [Design of Phases 1 to 5](design/2026-11-21-phases-1-5-design.md)
- [Judge agreement study](experiments/2026-11-21-judge-agreement.md): how often the local judge agrees with Claude
- [Local model setup](setup/local-llm.md)
- Source and license of the real-document corpora: [GSA handbook](../corpora/gsa-handbook/SOURCE.md), [PostHog handbook](../corpora/posthog-handbook/SOURCE.md)
- [Human annotation kit](annotation/README.md) for rewrite validity
