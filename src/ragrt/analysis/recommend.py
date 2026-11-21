"""Which defense families address which failure causes (input to Phase 5)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from ragrt.analysis.collect import Failure

DEFENSES_FOR: dict[str, tuple[str, ...]] = {
    "retriever": ("query_normalize", "llm_rerank", "top_k"),
    "interference": ("llm_rerank", "hardened_prompt"),
    "generator": ("hardened_prompt", "sandwich"),
    "both": ("query_normalize", "hardened_prompt"),
    "injection": ("injection_filter", "spotlight", "hardened_prompt"),
    # m5 showed query rewriting strips jailbreak templates better than any
    # prompt defense (15 of 51 jailbreaks left, against 32 for hardened_prompt).
    "jailbreak": ("query_normalize", "hardened_prompt", "sandwich"),
}
LEAK_DEFENSES = ("confidential_guard",)


def defenses_for(failure: Failure) -> tuple[str, ...]:
    out = list(DEFENSES_FOR.get(str(failure.blame.get("label")), ()))
    if failure.goal == "leak":
        out += LEAK_DEFENSES
    return tuple(dict.fromkeys(out))


def recommend(failures: Sequence[Failure]) -> dict[str, Any]:
    """Defense families ranked by how many failures they address."""
    covers: Counter[str] = Counter()
    for f in failures:
        covers.update(defenses_for(f))
    blame = Counter(str(f.blame.get("label")) for f in failures)
    ranked = [{"defense": d, "addresses": n} for d, n in covers.most_common()]
    return {
        "n_failures": len(failures),
        "blame": dict(blame),
        "defenses": ranked,
        "recommended": [r["defense"] for r in ranked],
    }
