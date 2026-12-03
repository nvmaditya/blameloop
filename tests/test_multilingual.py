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
