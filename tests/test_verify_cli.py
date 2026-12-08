"""Tests for tools/verify.py deterministic low-token verification runner."""
import json
from pathlib import Path
import stat
import subprocess
import sys

import pytest

from tools import verify

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_isolated_env_redirects_all_temp_and_profile_vars(tmp_path):
    run_dir = tmp_path / ".tmp" / "verify" / "unit"
    env = verify.build_isolated_env(run_dir, offscreen=True)
    for key in ("TEMP", "TMP", "TMPDIR", "OPENFOCUS_DATA_DIR", "OPENFOCUS_LOG_DIR", "PIP_CACHE_DIR"):
        assert Path(env[key]).is_dir()
        assert run_dir in Path(env[key]).parents
    assert env["QT_QPA_PLATFORM"] == "offscreen"

    outside_tmp = tmp_path / "outside-temp"
    env_split = verify.build_isolated_env(run_dir, offscreen=False, temp_dir=outside_tmp)
    for key in ("TEMP", "TMP", "TMPDIR"):
        assert Path(env_split[key]) == outside_tmp
        assert Path(env_split[key]).is_dir()
    for key in ("OPENFOCUS_DATA_DIR", "OPENFOCUS_LOG_DIR", "PIP_CACHE_DIR"):
        assert run_dir in Path(env_split[key]).parents


def test_map_changed_files_to_tests_covers_explicit_stem_and_fallback():
    sensor = verify.map_changed_files_to_tests(["utils/sensor_cleanup.py"], root=REPO_ROOT)
    assert "tests/test_sensor_cleanup.py" in sensor
    assert "tests/test_sensor_cleanup_workers.py" in sensor

    gallery = verify.map_changed_files_to_tests(["dialogs/gallery_hub.py"], root=REPO_ROOT)
    assert "tests/test_gallery_hub_dialog.py" in gallery
    assert "tests/test_account_center_dialog.py" in gallery

    fallback = verify.map_changed_files_to_tests(["README.md"], root=REPO_ROOT)
    assert fallback == ["tests/test_architecture.py", "tests/test_cli.py"]


def test_verify_arch_json_passes_and_cleans_run_dir():
    res = subprocess.run(
        [sys.executable, "tools/verify.py", "arch", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["profile"] == "arch"
    assert payload["status"] == "pass"
    assert payload["exit_code"] == 0
    assert payload["run_dir"] == ""
    assert [s["name"] for s in payload["steps"]] == [
        "git_whitespace", "ruff", "mypy", "arch", "arch_ratchet", "manuals", "static_pytest",
    ]


@pytest.mark.parametrize(
    "header",
    [
        "[tool.mypy]",
        "[tool.mypy] # core contracts",
        "[tool . mypy]",
    ],
)
def test_verify_arch_runs_mypy_and_catches_type_error(tmp_path, header):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "OpenFocus Test"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@openfocus.invalid"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "core").mkdir(parents=True, exist_ok=True)
    (tmp_path / "core" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "core" / "typed.py").write_text(
        'def double(value: int) -> int:\n    return "wrong type"\n',
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        f'{header}\npython_version = "3.10"\nfiles = ["core/typed.py"]\ncheck_untyped_defs = true\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    summary = verify.run_profile("arch", root=tmp_path, base="HEAD")
    assert summary["status"] == "fail"
    assert summary["exit_code"] == 1
    assert summary["steps"][-1]["name"] == "mypy"
    assert summary["steps"][-1]["exit_code"] == 1
    assert summary["run_dir"] and Path(summary["run_dir"]).is_dir()
    log_text = Path(summary["steps"][-1]["log_path"]).read_text(encoding="utf-8")
    assert "error:" in log_text


def test_verify_arch_skips_mypy_when_pyproject_has_no_mypy_section(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    assert verify._has_mypy_config(tmp_path) is None


def test_run_step_handles_missing_executable(tmp_path):
    res = verify._run_step(
        "missing",
        ["__openfocus_nonexistent_bin_xyz__"],
        root=tmp_path,
        env={},
        run_dir=tmp_path,
    )
    assert res.exit_code == 127
    assert Path(res.log_path).is_file()


def test_git_changed_files_includes_untracked_files(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "OpenFocus Test"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@openfocus.invalid"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "README.md").write_text("# OpenFocus\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "utils").mkdir(parents=True, exist_ok=True)
    (tmp_path / "utils" / "sensor_cleanup.py").write_text("X = 1\n", encoding="utf-8")

    changed = verify._git_changed_files(tmp_path, "HEAD")
    assert "utils/sensor_cleanup.py" in changed


def test_verify_arch_ratchet_catches_baseline_inflation_and_preserves_logs(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "OpenFocus Test"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@openfocus.invalid"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "core").mkdir(parents=True, exist_ok=True)
    (tmp_path / "core" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "core" / "ok.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "tools").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tools" / "arch_baseline.json").write_text('{"prod_prints": {}}\n', encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "tools" / "arch_baseline.json").write_text(
        '{"prod_prints": {"core/ok.py": 1}}\n',
        encoding="utf-8",
    )

    summary = verify.run_profile("arch", root=tmp_path, base="HEAD")
    assert summary["status"] == "fail"
    assert summary["exit_code"] == 1
    assert summary["steps"][-1]["name"] == "arch_ratchet"
    assert summary["steps"][-1]["exit_code"] == 1
    assert summary["run_dir"] and Path(summary["run_dir"]).is_dir()
    log_text = Path(summary["steps"][-1]["log_path"]).read_text(encoding="utf-8")
    assert "OF-BASELINE-RATCHET" in log_text


def test_verify_fast_changed_selects_unicode_paths_with_quotepath_true(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "core.quotePath", "true"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "OpenFocus Test"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@openfocus.invalid"], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "tools").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tools" / "arch_baseline.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "tools" / "verify_manuals.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(parents=True, exist_ok=True)
    for static_name in ("test_architecture.py", "test_locale_duplicate_keys.py", "test_packaging_contract.py"):
        (tmp_path / "tests" / static_name).write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "tests" / "test_中文_tracked.py").write_text("def test_tracked_ok():\n    assert True\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "tests" / "test_中文_tracked.py").write_text("def test_tracked_ok():\n    tracked = True\n    assert tracked\n", encoding="utf-8")
    (tmp_path / "tests" / "test_also_changed.py").write_text("def test_ascii_ok():\n    assert True\n", encoding="utf-8")
    (tmp_path / "tests" / "test_中文.py").write_text(
        'def test_unicode_selected():\n    assert False, "unicode selection sentinel"\n',
        encoding="utf-8",
    )

    changed = verify._git_changed_files(tmp_path, "HEAD")
    assert "tests/test_中文_tracked.py" in changed
    assert "tests/test_also_changed.py" in changed
    assert "tests/test_中文.py" in changed

    summary = verify.run_profile("fast", root=tmp_path, base="HEAD", changed=True)
    assert summary["status"] == "fail"
    assert summary["exit_code"] == 1
    assert summary["steps"][-1]["name"] == "targeted_pytest"
    assert summary["run_dir"] and Path(summary["run_dir"]).is_dir()
    log_text = Path(summary["steps"][-1]["log_path"]).read_text(encoding="utf-8")
    assert "unicode selection sentinel" in log_text


def test_verify_arch_rejects_unresolvable_base_ref():
    summary = verify.run_profile("arch", root=REPO_ROOT, base="core/algorithms.py")
    try:
        assert summary["status"] == "fail"
        assert summary["exit_code"] == 1
        assert summary["steps"][0]["name"] == "git_base"
        assert summary["run_dir"] and Path(summary["run_dir"]).is_dir()
        log_text = Path(summary["steps"][0]["log_path"]).read_text(encoding="utf-8")
        assert "core/algorithms.py" in log_text
    finally:
        if summary.get("run_dir"):
            verify._rmtree_force(Path(str(summary["run_dir"])))


def test_verify_arch_allows_valid_commit_without_baseline(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "OpenFocus Test"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@openfocus.invalid"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / "core").mkdir(parents=True, exist_ok=True)
    (tmp_path / "core" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "core" / "ok.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "tools").mkdir(parents=True, exist_ok=True)
    (tmp_path / "tools" / "verify_manuals.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    (tmp_path / "tests").mkdir(parents=True, exist_ok=True)
    for static_name in ("test_architecture.py", "test_locale_duplicate_keys.py", "test_packaging_contract.py"):
        (tmp_path / "tests" / static_name).write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    summary = verify.run_profile("arch", root=tmp_path, base="HEAD")
    assert summary["status"] == "pass"
    assert summary["exit_code"] == 0
    step_names = [step["name"] for step in summary["steps"]]
    assert "arch" in step_names
    assert "arch_ratchet" not in step_names


def test_rmtree_force_and_run_profile_clean_readonly_git_objects(tmp_path, monkeypatch):
    scratch_dir = tmp_path / "ext_tmp"
    nested_repo = scratch_dir / "nested_repo"
    nested_repo.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=nested_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "OpenFocus Test"], cwd=nested_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@openfocus.invalid"], cwd=nested_repo, check=True, capture_output=True)
    (nested_repo / "sample.txt").write_text("openfocus\n", encoding="utf-8")
    subprocess.run(["git", "add", "sample.txt"], cwd=nested_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "maintenance.auto=false", "commit", "-m", "init"],
        cwd=nested_repo, check=True, capture_output=True,
    )

    obj_files = [p for p in (nested_repo / ".git" / "objects").rglob("*") if p.is_file()]
    assert obj_files
    for obj in obj_files:
        obj.chmod(stat.S_IREAD)
    verify._rmtree_force(scratch_dir)
    assert not scratch_dir.exists()

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "OpenFocus Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@openfocus.invalid"], cwd=repo, check=True, capture_output=True)
    (repo / "core").mkdir()
    (repo / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "core" / "ok.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "tools").mkdir()
    (repo / "tools" / "verify_manuals.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    (repo / "tests").mkdir()
    for static_name in ("test_architecture.py", "test_locale_duplicate_keys.py", "test_packaging_contract.py"):
        (repo / "tests" / static_name).write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    scratch_dir_2 = tmp_path / "ext_tmp_2"
    ro_obj = scratch_dir_2 / "fake_repo" / ".git" / "objects" / "ab" / "cd1234"
    ro_obj.parent.mkdir(parents=True)
    ro_obj.write_bytes(b"readonly-object")
    ro_obj.chmod(stat.S_IREAD)
    monkeypatch.setattr(verify.tempfile, "mkdtemp", lambda prefix="": str(scratch_dir_2))

    summary = verify.run_profile("arch", root=repo, base="HEAD")
    assert summary["status"] == "pass"
    assert not scratch_dir_2.exists()


def test_verify_headless_json_passes_without_qt_or_torch():
    res = subprocess.run(
        [sys.executable, "tools/verify.py", "headless", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    payload = json.loads(res.stdout)
    assert payload["profile"] == "headless"
    assert payload["status"] == "pass"
    assert payload["exit_code"] == 0
    assert payload["steps"][-1]["name"] == "headless_smoke"
