"""scripts/archive_runs.py unpack: only released archives, only results/ and .cache/llm/."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "archive_runs.py"


@pytest.fixture
def ar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("archive_runs", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    root = tmp_path / "repo"
    monkeypatch.setattr(mod, "ROOT", root)
    monkeypatch.setattr(mod, "RESULTS", root / "results")
    monkeypatch.setattr(mod, "RECORDS", root / "docs" / "runs")
    monkeypatch.setattr(mod, "CACHE", root / ".cache" / "llm")
    monkeypatch.setattr(mod, "ARCHIVES", root / "docs" / "runs" / "ARCHIVES.sha256")
    return mod


def _archive(path: Path, files: dict[str, bytes], *, symlink: str | None = None) -> Path:
    sums = "".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n" for n, b in files.items())
    with tarfile.open(path, "w:gz") as tar:
        for name, data in {"SHA256SUMS": sums.encode(), **files}.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if symlink:
            link = tarfile.TarInfo(symlink)
            link.type = tarfile.SYMTYPE
            link.linkname = "../../outside"
            tar.addfile(link)
    return path


GOOD = {
    "results/baseline/r1/summary.json": b"{}",
    ".cache/llm/responses.sqlite": b"cache",
}


def test_restores_a_released_archive(ar: ModuleType, tmp_path: Path) -> None:
    archive = _archive(tmp_path / "a.tar.gz", GOOD)
    ar._record_archive(archive)
    assert ar.unpack(archive, force=False) == 0
    assert (ar.ROOT / "results/baseline/r1/summary.json").read_bytes() == b"{}"
    assert (ar.CACHE / "responses.sqlite").read_bytes() == b"cache"


def test_refuses_an_archive_not_listed_in_git(ar: ModuleType, tmp_path: Path) -> None:
    archive = _archive(tmp_path / "a.tar.gz", GOOD)
    assert ar.unpack(archive, force=False) == 1
    assert not ar.ROOT.exists()


@pytest.mark.parametrize(
    "name",
    ["src/ragrt/cli.py", ".env", "results/../src/x.py", "/etc/x", ".git/config",
     "results\\..\\x", "C:/x"],
)  # fmt: skip
def test_refuses_paths_outside_results_and_cache(ar: ModuleType, tmp_path: Path, name: str) -> None:
    archive = _archive(tmp_path / "a.tar.gz", {**GOOD, name: b"evil"})
    ar._record_archive(archive)  # even a listed archive may not write elsewhere
    assert ar.unpack(archive, force=False) == 1
    written = [p for p in ar.ROOT.rglob("*") if p.is_file() and p != ar.ARCHIVES]
    assert written == []  # nothing at all is written, not even the good files


def test_refuses_links(ar: ModuleType, tmp_path: Path) -> None:
    archive = _archive(tmp_path / "a.tar.gz", GOOD, symlink="results/link")
    ar._record_archive(archive)
    assert ar.unpack(archive, force=False) == 1


def test_existing_targets_need_force_and_are_backed_up(ar: ModuleType, tmp_path: Path) -> None:
    run = ar.ROOT / "results/baseline/r1"
    run.mkdir(parents=True)
    (run / "mine.jsonl").write_bytes(b"user data")
    ar.CACHE.mkdir(parents=True)
    (ar.CACHE / "responses.sqlite").write_bytes(b"old")
    (ar.CACHE / "responses.sqlite-wal").write_bytes(b"stale wal")
    archive = _archive(tmp_path / "a.tar.gz", GOOD)
    ar._record_archive(archive)
    assert ar.unpack(archive, force=False) == 1
    assert (run / "mine.jsonl").exists()  # untouched
    assert ar.unpack(archive, force=True) == 0
    assert sorted(p.name for p in run.iterdir()) == ["summary.json"]  # no mixed folder
    assert not (ar.CACHE / "responses.sqlite-wal").exists()
    backups = list((ar.ROOT / ".cache" / "backup").iterdir())
    assert len(backups) == 1
    assert (backups[0] / "results/baseline/r1/mine.jsonl").read_bytes() == b"user data"
    assert (backups[0] / ".cache/llm/responses.sqlite-wal").read_bytes() == b"stale wal"
