"""Tests for tools/measure_startup.py and packaging_report --compare mode."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools import measure_startup, packaging_report

REPO_ROOT = Path(__file__).resolve().parent.parent
MB = 1024 * 1024


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    """Env for measurement subprocesses: offscreen Qt and scratch on tmp_path."""
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    for key in ("TEMP", "TMP", "TMPDIR"):
        env[key] = str(tmp_path)
    env["OPENFOCUS_DATA_DIR"] = str(tmp_path / "data")
    env["OPENFOCUS_LOG_DIR"] = str(tmp_path / "logs")
    return env


def test_measure_startup_runs_once_and_writes_schema(tmp_path):
    out_path = tmp_path / "startup.json"
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "measure_startup.py"),
         "--runs", "1", "--json", str(out_path)],
        capture_output=True, text=True, env=_isolated_env(tmp_path),
        cwd=REPO_ROOT, timeout=300)
    assert proc.returncode == 0, proc.stderr
    for name in measure_startup.METRIC_ORDER:
        assert name in proc.stdout
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["schema"] == 1
    assert report["runs"] == 1
    assert set(report["metrics"]) == set(measure_startup.METRIC_ORDER)
    for name in measure_startup.METRIC_ORDER:
        metric = report["metrics"][name]
        assert metric["median_ms"] > 0
        assert len(metric["runs_ms"]) == 1
        assert metric["runs_ms"] == [metric["median_ms"]]
        assert set(metric["heavy_modules"]) <= set(measure_startup.HEAVY_MODULES)
    # main.py imports PyQt6 at module level, so window init must see it.
    assert "PyQt6" in report["metrics"]["window_init_ms"]["heavy_modules"]
    eager = report["eager_imports"]
    assert eager["checked"] is False
    assert eager["forbidden_modules"] == list(measure_startup.FORBIDDEN_CLI_MODULES)
    # Violation reporting is consistent even though --check-eager-imports was
    # not requested (exit code stays 0 unless the gate is active).
    assert eager["violations"] == measure_startup.eager_import_violations(report)
    for item in eager["violations"]:
        assert item["metric"] in {"cli_version_ms", "import_cli_ms"}
        assert set(item["modules"]) <= set(measure_startup.FORBIDDEN_CLI_MODULES)


def _synthetic_report(**heavy_by_metric) -> dict:
    metrics = {}
    for name in measure_startup.METRIC_ORDER:
        metrics[name] = {"median_ms": 1.0, "runs_ms": [1.0],
                         "heavy_modules": heavy_by_metric.get(name, [])}
    return {"schema": 1, "runs": 1, "metrics": metrics}


def test_eager_import_check_fails_on_forbidden_cli_modules(tmp_path, monkeypatch, capsys):
    report = _synthetic_report(
        cli_version_ms=["numpy", "PIL"], import_cli_ms=["cv2"],
        import_main_ms=["numpy", "PyQt6"], window_init_ms=["numpy", "PyQt6"])
    monkeypatch.setattr(measure_startup, "collect_measurements", lambda runs: report)
    out_path = tmp_path / "report.json"
    exit_code = measure_startup.main(
        ["--runs", "1", "--check-eager-imports", "--json", str(out_path)])
    assert exit_code == 1
    captured = capsys.readouterr().out
    assert "eager-import FAIL cli_version_ms: numpy" in captured
    assert "eager-import FAIL import_cli_ms: cv2" in captured
    data = json.loads(out_path.read_text(encoding="utf-8"))
    # PIL is tracked but not forbidden; GUI-path modules are not gated.
    assert data["eager_imports"]["violations"] == [
        {"metric": "cli_version_ms", "modules": ["numpy"]},
        {"metric": "import_cli_ms", "modules": ["cv2"]}]


def test_eager_import_check_passes_when_cli_paths_are_clean(tmp_path, monkeypatch, capsys):
    report = _synthetic_report(cli_version_ms=["PIL"], import_cli_ms=["urllib.request"],
                               import_main_ms=["numpy", "PyQt6"],
                               window_init_ms=["numpy", "PyQt6"])
    monkeypatch.setattr(measure_startup, "collect_measurements", lambda runs: report)
    exit_code = measure_startup.main(["--runs", "1", "--check-eager-imports",
                                      "--json", str(tmp_path / "report.json")])
    assert exit_code == 0
    assert "eager-import check: OK" in capsys.readouterr().out


def _group(original: int, compressed):
    return {"original_bytes": original, "compressed_bytes": compressed,
            "unknown_original_entries": 0,
            "unknown_compressed_entries": 0 if compressed is not None else 1}


def _package(name: str, container_bytes, groups: dict, kind="opaque_file") -> dict:
    return {"path": f"build/{name}", "kind": kind, "container_bytes": container_bytes,
            "entries": [], "groups": groups}


def _write_report(tmp_path: Path, name: str, packages: list[dict]) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"schema": 1, "tocs": [], "packages": packages}),
                    encoding="utf-8")
    return path


def test_compare_reports_exact_mb_and_percent(tmp_path, capsys):
    baseline = _write_report(tmp_path, "baseline.json", [_package(
        "OpenFocus-setup.exe", 200 * MB,
        {"dependencies/numpy": _group(50 * MB, 20 * MB),
         "resources/assets": _group(10 * MB, 4 * MB)})])
    candidate = _write_report(tmp_path, "candidate.json", [_package(
        "OpenFocus-setup.exe", 150 * MB,
        {"dependencies/numpy": _group(30 * MB, 12 * MB),
         "resources/assets": _group(10 * MB, 4 * MB)})])
    exit_code = packaging_report.main(["--compare", str(baseline), str(candidate)])
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "50.00 MB" in captured and "-25.00%" in captured
    assert "dependencies/numpy" in captured and "resources/assets" in captured

    result = packaging_report.compare_reports(
        json.loads(baseline.read_text(encoding="utf-8")),
        json.loads(candidate.read_text(encoding="utf-8")))
    container = result["containers"][0]
    assert container == {"name": "OpenFocus-setup.exe", "status": "paired",
                         "baseline_bytes": 200 * MB, "candidate_bytes": 150 * MB,
                         "delta_mb": -50.0, "change_pct": -25.0}
    numpy, assets = result["top_group_deltas"]
    assert numpy == {"group": "dependencies/numpy", "delta_original_mb": -20.0,
                     "delta_compressed_mb": -8.0}
    assert assets == {"group": "resources/assets", "delta_original_mb": 0.0,
                      "delta_compressed_mb": 0.0}


def test_compare_top_15_sorted_by_absolute_change(tmp_path):
    groups = {f"dependencies/pkg{i:02d}": _group((17 - i) * MB, None) for i in range(17)}
    result = packaging_report.compare_reports(
        {"packages": [_package("a.zip", None, groups)]},
        {"packages": []})
    assert result["group_count"] == 17
    top = result["top_group_deltas"]
    assert len(top) == 15
    assert top[0]["group"] == "dependencies/pkg00"
    assert top[0]["delta_original_mb"] == -17.0
    assert top[-1]["group"] == "dependencies/pkg14"
    assert top[-1]["delta_original_mb"] == -3.0
    # ZIP with container_bytes None -> container delta unavailable.
    assert result["containers"] == [{"name": "a.zip", "status": "removed",
                                     "baseline_bytes": None, "candidate_bytes": None,
                                     "delta_mb": None, "change_pct": None}]
    # Filesystem-style groups without compressed sizes stay None.
    assert all(item["delta_compressed_mb"] is None for item in top)


def test_compare_adds_removed_packages_and_directory_groups(tmp_path):
    baseline = _write_report(tmp_path, "baseline.json", [
        _package("OpenFocus-setup.exe", 100 * MB, {"dependencies/numpy": _group(5 * MB, 2 * MB)}),
        _package("OpenFocus", None, {"application": _group(3 * MB, None)}, kind="directory")])
    candidate = _write_report(tmp_path, "candidate.json", [
        _package("OpenFocus-setup.exe", 120 * MB, {"dependencies/numpy": _group(5 * MB, 2 * MB)}),
        _package("OpenFocus-linux.tar.gz", 80 * MB, {"resources/assets": _group(8 * MB, 3 * MB)})])
    result = packaging_report.compare_reports(
        json.loads(baseline.read_text(encoding="utf-8")),
        json.loads(candidate.read_text(encoding="utf-8")))
    by_name = {item["name"]: item for item in result["containers"]}
    assert by_name["OpenFocus-setup.exe"]["change_pct"] == 20.0
    assert by_name["OpenFocus-setup.exe"]["delta_mb"] == 20.0
    assert by_name["OpenFocus"]["status"] == "removed"
    assert by_name["OpenFocus-linux.tar.gz"]["status"] == "added"
    deltas = {item["group"]: item for item in result["top_group_deltas"]}
    assert deltas["dependencies/numpy"]["delta_original_mb"] == 0.0
    assert deltas["dependencies/numpy"]["delta_compressed_mb"] == 0.0
    assert deltas["application"]["delta_original_mb"] == -3.0
    assert deltas["application"]["delta_compressed_mb"] is None


def test_compare_cli_rejects_combinations_and_missing_output(tmp_path):
    baseline = _write_report(tmp_path, "baseline.json", [])
    candidate = _write_report(tmp_path, "candidate.json", [])
    with pytest.raises(SystemExit):
        packaging_report.main(["--compare", str(baseline), str(candidate),
                               "--output", str(tmp_path / "out.json")])
    with pytest.raises(SystemExit):
        packaging_report.main(["--output", str(tmp_path / "out.json")])
    assert packaging_report.main(["--compare", str(baseline), str(candidate)]) == 0