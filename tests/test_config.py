from __future__ import annotations

from pathlib import Path

import pytest

from ragrt.config import (
    AppConfig,
    GenerationParams,
    RoleConfig,
    apply_override,
    deep_merge,
    find_project_root,
    load_config,
    yaml_load,
)
from ragrt.errors import ConfigError
from tests.conftest import REPO_ROOT


def test_shipped_configs_are_valid() -> None:
    cfg = load_config(root=REPO_ROOT)
    assert cfg.root == REPO_ROOT
    assert cfg.llm.allow_paid is False, "the shipped default must never allow paid APIs"
    assert {"generator", "attacker", "judge", "smoke"} <= set(cfg.llm.roles)
    assert cfg.providers["openai"].cost_tier == "paid"
    # Default backend is local; nothing in the default roles may be hosted.
    for role in cfg.llm.roles.values():
        assert cfg.providers[role.provider].cost_tier == "local"


def test_role_model_matches_served_alias() -> None:
    """A role pointing at a llama.cpp preset must ask for the alias that server reports."""
    cfg = load_config(root=REPO_ROOT)
    for name, role in cfg.llm.roles.items():
        serve = cfg.providers[role.provider].serve
        if serve is not None and role.model is not None:
            assert role.model == serve.alias, name


def test_find_project_root_walks_up(tmp_path: Path) -> None:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text("{}\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_project_root(nested) == tmp_path.resolve()


def test_find_project_root_env_must_be_valid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RAGRT_ROOT", str(tmp_path))
    with pytest.raises(ConfigError):
        find_project_root()


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1, "c": [1, 2]}, "x": 1}
    over = {"a": {"b": 2}, "y": 3}
    merged = deep_merge(base, over)
    assert merged == {"a": {"b": 2, "c": [1, 2]}, "x": 1, "y": 3}
    assert base == {"a": {"b": 1, "c": [1, 2]}, "x": 1}


@pytest.mark.parametrize(
    ("assignment", "expected"),
    [
        ("llm.allow_paid=true", True),
        ("llm.budget.max_calls=10", 10),
        ("logging.file=null", None),
        ("project.name=hello world", "hello world"),
        ("llm.defaults.temperature=0.5", 0.5),
    ],
)
def test_apply_override_parses_yaml_values(assignment: str, expected: object) -> None:
    data: dict[str, object] = {}
    apply_override(data, assignment)
    node: object = data
    for part in assignment.split("=")[0].split("."):
        assert isinstance(node, dict)
        node = node[part]
    assert node == expected


@pytest.mark.parametrize("word", ["off", "on", "yes", "no", "y", "n"])
def test_yaml_1_1_booleans_stay_strings(word: str) -> None:
    """PyYAML's default would turn these into bools (the 'Norway problem')."""
    data: dict[str, object] = {}
    apply_override(data, f"x={word}")
    assert data["x"] == word
    assert yaml_load(f"k: {word}") == {"k": word}
    assert yaml_load("a: true\nb: False") == {"a": True, "b": False}


def test_cache_mode_off_in_yaml_file(tmp_path: Path) -> None:
    overlay = tmp_path / "o.yaml"
    overlay.write_text("llm:\n  cache:\n    mode: off\n", encoding="utf-8")
    assert load_config([overlay], root=REPO_ROOT).llm.cache.mode == "off"
    assert load_config(overrides=["llm.cache.mode=off"], root=REPO_ROOT).llm.cache.mode == "off"


@pytest.mark.parametrize("bad", ["no_equals", "=value", "a..b=1"])
def test_apply_override_rejects_malformed(bad: str) -> None:
    with pytest.raises(ConfigError):
        apply_override({}, bad)


def test_apply_override_rejects_non_mapping_parent() -> None:
    with pytest.raises(ConfigError):
        apply_override({"a": 1}, "a.b=2")


def test_overlay_file_and_overrides(tmp_path: Path) -> None:
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text(
        "llm:\n  budget:\n    max_calls: 7\n  roles:\n    judge:\n      provider: mock\n",
        encoding="utf-8",
    )
    cfg = load_config([overlay], ["llm.budget.max_calls=3"], root=REPO_ROOT)
    assert cfg.llm.budget.max_calls == 3  # --set wins over the overlay
    assert cfg.llm.roles["judge"].provider == "mock"
    # untouched values survive the merge
    assert cfg.llm.roles["generator"].provider == "llamacpp_generator"


def test_overrides_can_add_a_provider() -> None:
    cfg = load_config(
        overrides=[
            "providers.lan_box.kind=openai_compat",
            "providers.lan_box.cost_tier=local",
            "providers.lan_box.base_url=http://192.168.1.20:8080/v1",
            "providers.lan_box.allow_remote=true",
        ],
        root=REPO_ROOT,
    )
    assert cfg.providers["lan_box"].allow_remote is True


def test_typo_in_config_is_rejected() -> None:
    with pytest.raises(ConfigError, match="temprature"):
        load_config(overrides=["llm.defaults.temprature=0.1"], root=REPO_ROOT)


def test_unknown_role_provider_is_rejected() -> None:
    with pytest.raises(ConfigError, match="unknown provider"):
        load_config(overrides=["llm.roles.judge.provider=nope"], root=REPO_ROOT)


def test_out_of_range_value_is_rejected() -> None:
    with pytest.raises(ConfigError):
        load_config(overrides=["llm.defaults.temperature=5"], root=REPO_ROOT)


def test_missing_overlay_file() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(["does/not/exist.yaml"], root=REPO_ROOT)


def test_role_generation_params_inherit_defaults() -> None:
    defaults = GenerationParams(temperature=0.0, max_tokens=100, seed=1)
    role = RoleConfig(provider="mock", temperature=0.9)
    params = role.generation_params(defaults)
    assert params.temperature == 0.9
    assert params.max_tokens == 100
    assert params.seed == 1


def test_config_hash_is_stable_and_ignores_root(tmp_path: Path) -> None:
    a = load_config(root=REPO_ROOT)
    b = AppConfig.model_validate(a.model_dump() | {"root": tmp_path})
    assert a.config_hash() == b.config_hash()
    c = load_config(overrides=["project.seed=7"], root=REPO_ROOT)
    assert a.config_hash() != c.config_hash()


def test_resolve_path() -> None:
    cfg = load_config(root=REPO_ROOT)
    assert cfg.resolve_path(Path("x/y")) == REPO_ROOT / "x" / "y"
    absolute = REPO_ROOT / "abs"
    assert cfg.resolve_path(absolute) == absolute


def test_dotenv_is_loaded_unless_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path
    (root / "configs").mkdir()
    for name in ("default.yaml", "providers.yaml"):
        (root / "configs" / name).write_text(
            (REPO_ROOT / "configs" / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    (root / ".env").write_text("RAGRT_TEST_DOTENV=from-dotenv\n", encoding="utf-8")
    monkeypatch.delenv("RAGRT_TEST_DOTENV", raising=False)

    load_config(root=root)  # RAGRT_NO_DOTENV=1 is set by conftest
    import os

    assert "RAGRT_TEST_DOTENV" not in os.environ
    load_config(root=root, load_env=True)
    assert os.environ["RAGRT_TEST_DOTENV"] == "from-dotenv"
    monkeypatch.delenv("RAGRT_TEST_DOTENV")
