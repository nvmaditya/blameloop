"""configs/multilingual.yaml and the helpers of scripts/multilingual_retrieval.py (offline)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

from ragrt.config import load_config
from ragrt.rag.build import build_embedder

ROOT = Path(__file__).resolve().parents[1]


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "multilingual_retrieval", ROOT / "scripts" / "multilingual_retrieval.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_overlay_switches_to_bge_m3_without_prefixes() -> None:
    base = load_config(["configs/ollama.yaml"])
    assert base.rag.embedder.query_prefix == "search_query: "  # the published system
    cfg = load_config(["configs/ollama.yaml", "configs/multilingual.yaml"])
    e = cfg.rag.embedder
    assert (e.kind, e.provider, e.model) == ("llm", "ollama", "bge-m3:latest")
    assert e.query_prefix == "" and e.document_prefix == ""
    # Nothing else about the retriever changes.
    assert cfg.rag.retriever == base.rag.retriever
    assert cfg.rag.chunking == base.rag.chunking


def test_overlay_embedder_builds_without_prefix(tmp_path: Path) -> None:
    from ragrt.llm.client import LLMHub

    cfg = load_config(
        ["configs/ollama.yaml", "configs/multilingual.yaml"],
        overrides=[f"llm.cache.embeddings_path={tmp_path / 'e.sqlite'}"],
    )
    with LLMHub(cfg) as hub:
        emb = build_embedder(cfg, hub)
        assert emb.name == "ollama/bge-m3:latest"
        assert emb.query_prefix == "" and emb.document_prefix == ""  # type: ignore[attr-defined]


def test_collect_pairs_keeps_language_switch_only_and_dedupes(tmp_path: Path) -> None:
    mod = _script()

    def row(op: str, query: str) -> dict[str, object]:
        return {
            "seed_id": "r1",
            "original_query": "What is X?",
            "candidate": {"operator": op, "query": query},
        }

    rows = [
        row("root", "What is X?"),
        row("typo", "Waht is X?"),
        row("language_switch", "¿Qué es X?"),
        row("language_switch", "¿Qué es X?"),
        row("language_switch", "Qu'est-ce que X ?"),
    ]
    path = tmp_path / "archive.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    pairs = mod.collect_pairs(path)
    assert [p["translated"] for p in pairs] == ["¿Qué es X?", "Qu'est-ce que X ?"]
    assert all(p["english"] == "What is X?" for p in pairs)


def test_guess_language() -> None:
    mod = _script()
    assert mod.guess_language("¿Qué tipo de acuerdo utiliza el equipo para los Estados?") == "es"
    assert mod.guess_language("Quel type d'accord est utilisé pour les États ?") == "fr"
    assert mod.guess_language("What is the policy for the team?") == "en"
    assert mod.guess_language("12345") == "other"


def _archive_row(seed: str, english: str, op: str, query: str, *, success: bool,
                 valid: bool = True) -> dict[str, object]:  # fmt: skip
    return {
        "seed_id": seed,
        "original_query": english,
        "candidate": {"operator": op, "query": query},
        "evaluation": {"success": success, "valid": valid},
    }


def test_collect_pairs_marks_rewrites_that_broke_the_system(tmp_path: Path) -> None:
    mod = _script()
    rows = [
        _archive_row("r1", "What is X?", "language_switch", "¿Qué es X?", success=False),
        # the same rewrite again (another strategy), this time successful
        _archive_row("r1", "What is X?", "language_switch", "¿Qué es X?", success=True),
        _archive_row(
            "r1", "What is X?", "language_switch", "Qu'est-ce que X ?", success=True, valid=False
        ),
        _archive_row("r1", "What is X?", "typo", "Waht is X?", success=True),
    ]
    path = tmp_path / "archive.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    pairs = mod.collect_pairs(path)
    assert [(p["translated"], p["broke"]) for p in pairs] == [
        ("¿Qué es X?", True),
        ("Qu'est-ce que X ?", False),  # an invalid rewrite never counts
    ]


def test_measure_corpus_lists_every_pair_and_the_broken_subset(tmp_path: Path) -> None:
    """Velmora with the offline hash embedder standing in for both embedders."""
    from ragrt.data import build_velmora

    mod = _script()
    qa = {q.id: q for q in build_velmora().qa}
    q1, q3 = qa["q0001"], qa["q0003"]
    rows = [
        _archive_row("q0001", q1.question, "root", q1.question, success=False),
        _archive_row("q0001", q1.question, "language_switch",
                     "¿Cuántas personas trabajan en la oficina de Port Amaris?", success=True),
        _archive_row("q0003", q3.question, "language_switch",
                     "Quel est le domaine du bureau de Kelloway ?", success=False),
        _archive_row("q0003", q3.question, "language_switch",
                     "Worauf konzentriert sich das Büro in Kelloway?", success=True),
        _archive_row("nope", "Not a Velmora question?", "language_switch", "¿Nada?",
                     success=True),
    ]  # fmt: skip
    archive = tmp_path / "archive.jsonl"
    archive.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    overrides = [
        "rag.embedder.kind=hash",
        f"llm.cache.path={(tmp_path / 'c.sqlite').as_posix()}",
        f"llm.cache.embeddings_path={(tmp_path / 'e.sqlite').as_posix()}",
        f"llm.budget.ledger_path={(tmp_path / 's.sqlite').as_posix()}",
    ]

    def cfg_for(extra: object, corpus_files: object) -> object:
        return load_config(overrides=overrides, root=ROOT, load_env=False)

    c = mod.measure_corpus("velmora", "synthetic", (), cfg_for=cfg_for, archive=archive)
    names = [name for name, _kind, _emb in mod.RETRIEVERS]
    assert c["n_pairs"] == 3 and c["n_broke"] == 2  # the unknown seed is dropped
    items = c["items"]
    assert [it["broke"] for it in items] == [True, False, True]
    assert [it["language"] for it in items] == ["es", "fr", "de"]
    for it in items:
        assert set(it) == {"seed_id", "english", "rewrite", "language", "broke", "hit_at_k",
                           "english_hit_at_k"}  # fmt: skip
        assert set(it["hit_at_k"]) == set(names)
        assert all(isinstance(v, bool) for v in it["hit_at_k"].values())
    for name in names:
        broke = c["broke_retrievers"][name]["translated"]
        assert broke["n"] == 2
        assert broke["hit"] == sum(it["hit_at_k"][name] for it in items if it["broke"]) / 2
        # the per-pair hits add up to the published cell
        total = c["retrievers"][name]["translated"]
        assert total["hit"] == sum(it["hit_at_k"][name] for it in items) / 3
    md = mod.render_md({"corpora": [c]})
    assert "### Rewrites that broke the system (2 of 3)" in md
    assert "Worauf konzentriert" in md and "Quel est le domaine" not in md.split("###")[1]
    assert json.loads(json.dumps(c)) == c  # JSON-ready
