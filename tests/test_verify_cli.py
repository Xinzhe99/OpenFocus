"""Tests for tools/verify.py deterministic low-token verification runner."""
import json
from pathlib import Path
import subprocess
import sys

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
        "git_whitespace", "ruff", "arch", "arch_ratchet", "manuals", "static_pytest",
    ]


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
