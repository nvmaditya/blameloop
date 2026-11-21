from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from ragrt.config import AppConfig, load_config
from ragrt.results import RunDir, config_from_manifest, dumps, read_jsonl, write_jsonl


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


@pytest.mark.parametrize(
    "bad",
    ["", "..", ".", "a/b", "a\\b", "C:", "C:evil", "D:outside", "foo.", "foo ", "NUL",
     "con.txt", "...", ".. ", "a" * 200],
)  # fmt: skip
def test_run_id_must_be_plain(
    make_config: Callable[..., AppConfig], tmp_path: Path, bad: str
) -> None:
    cfg = make_config(f"project.results_dir={tmp_path.as_posix()}")
    with pytest.raises(ValueError, match="plain folder or file name"):
        RunDir.create(cfg, "x", run_id=bad)


def test_default_run_ids_never_collide(
    make_config: Callable[..., AppConfig], tmp_path: Path
) -> None:
    cfg = make_config(f"project.results_dir={tmp_path.as_posix()}")
    ids = {RunDir.create(cfg, "x").run_id for _ in range(3)}
    assert len(ids) == 3


def test_command_and_file_names_cannot_escape(
    make_config: Callable[..., AppConfig], tmp_path: Path
) -> None:
    cfg = make_config(f"project.results_dir={tmp_path.as_posix()}")
    with pytest.raises(ValueError, match="command"):
        RunDir.create(cfg, "../..", run_id="rid")
    run = RunDir.create(cfg, "x", run_id="safe")
    with pytest.raises(ValueError, match="file name"):
        run.write_json("../out.json", {})


def test_lone_surrogates_are_written_as_escapes(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    lone = "bad" + chr(0xD800) + "end"
    write_jsonl(path, [{"q": lone}])
    assert read_jsonl(path) == [{"q": lone}]


def test_manifest_extra_cannot_override_identity(
    make_config: Callable[..., AppConfig], tmp_path: Path
) -> None:
    cfg = make_config(f"project.results_dir={tmp_path.as_posix()}")
    run = RunDir.create(cfg, "x", run_id="r")
    manifest = json.loads(run.write_manifest(cfg, {"run_id": "fake"}).read_text("utf-8"))
    assert manifest["run_id"] == "r"


@pytest.mark.parametrize("explicit_null", [False, True])
def test_manifest_config_reloads_with_the_same_seeds(
    make_config: Callable[..., AppConfig], tmp_path: Path, explicit_null: bool
) -> None:
    extra = ["llm.roles.judge.seed=null"] if explicit_null else []
    cfg = make_config(*extra)
    run = RunDir.create(cfg, "baseline", run_id="seeds")
    manifest = json.loads(run.write_manifest(cfg).read_text("utf-8"))
    path = tmp_path / "again.yaml"
    path.write_text(yaml.safe_dump(config_from_manifest(manifest)), encoding="utf-8")
    again = load_config([path], load_env=False)
    for role in ("generator", "judge"):
        want = cfg.llm.roles[role].generation_params(cfg.llm.defaults).seed
        assert again.llm.roles[role].generation_params(again.llm.defaults).seed == want
    assert (manifest["explicit_role_seeds"] == ["judge"]) is explicit_null


def test_old_manifests_without_the_seed_record_inherit_the_default_seed(
    make_config: Callable[..., AppConfig], tmp_path: Path
) -> None:
    cfg = make_config()
    manifest = json.loads(
        RunDir.create(cfg, "baseline", run_id="old").write_manifest(cfg).read_text("utf-8")
    )
    del manifest["explicit_role_seeds"]  # manifests written before the field existed
    assert manifest["config"]["llm"]["roles"]["generator"]["seed"] is None  # the dump says null
    path = tmp_path / "again.yaml"
    path.write_text(yaml.safe_dump(config_from_manifest(manifest)), encoding="utf-8")
    again = load_config([path], load_env=False)
    assert again.llm.roles["generator"].generation_params(again.llm.defaults).seed == 42
