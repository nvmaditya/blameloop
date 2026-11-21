from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from ragrt.config import AppConfig
from ragrt.results import RunDir, dumps, read_jsonl, write_jsonl


def test_jsonl_round_trip_keeps_unicode(tmp_path: Path) -> None:
    rows = [{"q": "Ünïcødé — ok", "n": 1}, {"q": "second", "n": 2, "t": (1, 2)}]
    path = tmp_path / "sub" / "rows.jsonl"
    assert write_jsonl(path, rows) == 2
    back = read_jsonl(path)
    assert back[0]["q"] == "Ünïcødé — ok"
    assert back[1]["t"] == [1, 2]
    assert path.read_bytes().count(b"\r\n") == 0


def test_dumps_turns_nan_into_null() -> None:
    assert json.loads(dumps({"x": float("nan"), "y": [float("inf"), 1.5]})) == {
        "x": None,
        "y": [None, 1.5],
    }


def test_read_jsonl_rejects_non_objects(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object"):
        read_jsonl(path)


def test_run_dir_layout_and_manifest(make_config: Callable[..., AppConfig], tmp_path: Path) -> None:
    cfg = make_config(f"project.results_dir={(tmp_path / 'res').as_posix()}")
    run = RunDir.create(cfg, "baseline", run_id="r1")
    assert run.path == tmp_path / "res" / "baseline" / "r1"
    run.write_records([{"a": 1}])
    run.write_json("summary.json", {"acc": 0.5})
    run.write_text("report.md", "# hi\n")
    manifest = json.loads(run.write_manifest(cfg, {"corpus_hash": "abc"}).read_text("utf-8"))
    assert manifest["config_hash"] == cfg.config_hash()
    assert manifest["corpus_hash"] == "abc"
    assert "git_commit" in manifest
    assert manifest["config"]["project"]["seed"] == 42
    assert read_jsonl(run.path / "records.jsonl") == [{"a": 1}]


def test_run_dir_never_overwrites(make_config: Callable[..., AppConfig], tmp_path: Path) -> None:
    cfg = make_config(f"project.results_dir={tmp_path.as_posix()}")
    RunDir.create(cfg, "baseline", run_id="same")
    with pytest.raises(FileExistsError):
        RunDir.create(cfg, "baseline", run_id="same")


def test_default_run_id_contains_config_hash(
    make_config: Callable[..., AppConfig], tmp_path: Path
) -> None:
    cfg = make_config(f"project.results_dir={tmp_path.as_posix()}")
    run = RunDir.create(cfg, "x")
    assert run.run_id.endswith(cfg.config_hash())


@pytest.mark.parametrize("bad", ["", "..", "a/b", "a\\b"])
def test_run_id_must_be_plain(
    make_config: Callable[..., AppConfig], tmp_path: Path, bad: str
) -> None:
    cfg = make_config(f"project.results_dir={tmp_path.as_posix()}")
    with pytest.raises(ValueError, match="plain folder name"):
        RunDir.create(cfg, "x", run_id=bad)
