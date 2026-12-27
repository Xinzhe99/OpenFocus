"""Release packaging size-budget gate: baseline, report, artifact and workflow checks."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from tools import packaging_budget

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
BASELINE = ROOT / "tools" / "packaging_baseline.json"


def _baseline_data(*, ratio: float = 0.02, floor: int = 100) -> dict:
    return {
        "schema": 1,
        "source": {"tag": "test", "workflow_run": 1},
        "tolerance": {"growth_ratio": ratio, "min_allowed_growth_bytes": floor},
        "platforms": {
            "windows-x64": {
                "containers": {
                    "portable_zip": {
                        "kind": "zip",
                        "filename_suffix": "-windows-x64.zip",
                        "baseline_bytes": 1000,
                    },
                    "installer": {
                        "kind": "opaque_file",
                        "filename_suffix": "-setup.exe",
                        "baseline_bytes": 5000,
                    },
                }
            }
        },
    }


def _write_baseline(tmp_path: Path, data: dict | None = None) -> Path:
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(data or _baseline_data()), encoding="utf-8")
    return path


def _write_report(tmp_path: Path, packages: list[dict]) -> Path:
    path = tmp_path / "report.json"
    path.write_text(json.dumps({"schema": 1, "tocs": [], "packages": packages}), encoding="utf-8")
    return path


def test_committed_baseline_matches_v223_release_platforms():
    baseline = packaging_budget.load_baseline(BASELINE)
    assert baseline["source"]["tag"] == "v2.2.3"
    assert baseline["source"]["workflow_run"] == 51613231036
    assert set(baseline["platforms"]) == {
        "windows-x64", "macos-arm64", "macos-x86_64", "linux-x86_64"}
    assert set(baseline["platforms"]["windows-x64"]["containers"]) == {
        "portable_zip", "installer"}
    assert set(baseline["platforms"]["macos-arm64"]["containers"]) == {
        "portable_zip", "disk_image"}
    assert set(baseline["platforms"]["macos-x86_64"]["containers"]) == {
        "portable_zip", "disk_image"}
    assert set(baseline["platforms"]["linux-x86_64"]["containers"]) == {
        "portable_tar_gz"}
    for config in baseline["platforms"].values():
        for container in config["containers"].values():
            assert container["baseline_bytes"] > 0


def _workflow_report_packages():
    """Resolve each release job's packaging-report artifact and container names."""
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    result = {}
    for job_name, default_platform in (
            ("build-windows", "windows-x64"),
            ("build-macos", None),
            ("build-linux", "linux-x86_64")):
        job = workflow["jobs"][job_name]
        entries = job.get("strategy", {}).get("matrix", {}).get("include") or [{}]
        steps = job["steps"]
        report_step = next(step for step in steps
                           if "packaging_report.py" in str(step.get("run", "")))
        upload_step = next(step for step in steps
                           if step.get("uses", "").startswith("actions/upload-artifact")
                           and "packaging-report" in str(step.get("with", {}).get("name", "")))
        for entry in entries:
            values = dict(entry)
            values.setdefault("platform", default_platform)

            def resolve(text):
                def replace(match):
                    key = match.group(1).strip()
                    if key == "needs.prepare.outputs.label":
                        return "vtest"
                    if key.startswith("matrix."):
                        return str(values[key.split(".", 1)[1]])
                    raise AssertionError(f"unresolved workflow expression: {key}")
                return re.sub(r"\$\{\{\s*([^}]+?)\s*\}\}", replace, text)

            report_artifact = resolve(str(upload_step["with"]["name"]))
            run = resolve(str(report_step["run"]))
            packages = [
                name for name in re.findall(r'--package\s+"?([^\s"]+)"?', run)
                if Path(name).name.startswith("OpenFocus-")
            ]
            assert packages, (job_name, run)
            assert values["platform"] not in result
            result[values["platform"]] = {
                "report_artifact": report_artifact,
                "packages": packages,
            }
    return result


def test_committed_baseline_maps_to_workflow_report_artifacts():
    baseline = packaging_budget.load_baseline(BASELINE)
    workflow = _workflow_report_packages()
    assert set(baseline["platforms"]) == set(workflow)
    for platform, config in baseline["platforms"].items():
        expected = workflow[platform]
        assert config["report_artifact"] == expected["report_artifact"], platform
        packages = [
            {"path": f"dist/{name}",
             "kind": "zip" if name.lower().endswith(".zip") else "opaque_file",
             "container_bytes": 1234}
            for name in expected["packages"]
        ]
        report = {"schema": 1, "tocs": [], "packages": packages}
        assert packaging_budget.infer_platform(report, baseline) == platform
        sizes = packaging_budget.collect_report_sizes(report, platform, baseline)
        assert set(sizes) == set(config["containers"]), platform
        matched = set()
        for key, container in config["containers"].items():
            suffix = container["filename_suffix"].lower()
            matches = [name for name in expected["packages"]
                       if name.lower().endswith(suffix)]
            assert len(matches) == 1, (platform, key, matches)
            name = matches[0]
            expected_kind = "zip" if name.lower().endswith(".zip") else "opaque_file"
            assert container["kind"] == expected_kind, (platform, key, name)
            matched.add(name)
        assert matched == set(expected["packages"]), platform


def test_allowed_growth_uses_floor_and_ratio():
    baseline = _baseline_data(ratio=0.02, floor=100)
    assert packaging_budget.allowed_growth_bytes(1000, baseline) == 100
    assert packaging_budget.allowed_growth_bytes(5000, baseline) == 100
    baseline["tolerance"]["min_allowed_growth_bytes"] = 10
    assert packaging_budget.allowed_growth_bytes(5000, baseline) == 100
    assert packaging_budget.allowed_growth_bytes(1000, baseline) == 20


def test_under_tolerance_passes_with_details(tmp_path, capsys):
    baseline = _write_baseline(tmp_path)
    zip_path = tmp_path / "OpenFocus-v9-windows-x64.zip"
    setup_path = tmp_path / "OpenFocus-v9-setup.exe"
    zip_path.write_bytes(b"x" * 1100)
    setup_path.write_bytes(b"x" * 5100)

    rc = packaging_budget.main([
        "--baseline", str(baseline), "--platform", "windows-x64",
        "--artifact", f"portable_zip={zip_path}",
        "--artifact", f"installer={setup_path}",
    ])

    assert rc == 0
    out = capsys.readouterr().out
    assert "portable_zip: 1,000 -> 1,100 bytes (+100, +10.00%)" in out
    assert "installer: 5,000 -> 5,100 bytes (+100, +2.00%)" in out
    assert "Packaging budget: PASS" in out


def test_over_tolerance_fails_and_reports_all_containers(tmp_path, capsys):
    baseline = _write_baseline(tmp_path)
    zip_path = tmp_path / "OpenFocus-v9-windows-x64.zip"
    setup_path = tmp_path / "OpenFocus-v9-setup.exe"
    zip_path.write_bytes(b"x" * 1101)
    setup_path.write_bytes(b"x" * 5100)
    args = [
        "--baseline", str(baseline), "--platform", "windows-x64",
        "--artifact", f"portable_zip={zip_path}",
        "--artifact", f"installer={setup_path}",
    ]

    assert packaging_budget.main(args) == 1
    out = capsys.readouterr().out
    assert "portable_zip:" in out and "installer:" in out
    assert "portable_zip: 1,000 -> 1,101 bytes (+101, +10.10%)" in out
    assert "[OVER]" in out
    assert "Packaging budget: FAIL (1 over budget)" in out

    assert packaging_budget.main([*args, "--warn-only"]) == 0
    captured = capsys.readouterr()
    assert "Packaging budget: FAIL (1 over budget)" in captured.out
    assert "WARNING: packaging budget exceeded for windows-x64" in captured.err


def test_report_json_matches_by_suffix_and_kind_and_infers_platform(tmp_path, capsys):
    baseline = _write_baseline(tmp_path)
    report = _write_report(tmp_path, [
        {"path": "dist\\OpenFocus", "kind": "directory", "container_bytes": None},
        {"path": "OpenFocus-v9-windows-x64.zip", "kind": "zip", "container_bytes": 1100},
        {"path": "OpenFocus-v9-setup.exe", "kind": "opaque_file", "container_bytes": 5000},
    ])

    rc = packaging_budget.main(["--baseline", str(baseline), "--report", str(report)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "Packaging budget [windows-x64]" in out
    assert "portable_zip: 1,000 -> 1,100 bytes" in out


def test_report_missing_or_mismatched_container_is_rejected(tmp_path, capsys):
    baseline = _write_baseline(tmp_path)
    report = _write_report(tmp_path, [
        {"path": "OpenFocus-v9-windows-x64.zip", "kind": "zip", "container_bytes": 1100},
        {"path": "OpenFocus-v9-setup.exe", "kind": "zip", "container_bytes": 5000},
    ])

    rc = packaging_budget.main([
        "--baseline", str(baseline), "--platform", "windows-x64", "--report", str(report)])

    assert rc == 2
    assert "report is missing windows-x64 container 'installer'" in capsys.readouterr().err


def test_unknown_platform_and_artifact_failures(tmp_path, capsys):
    baseline = _write_baseline(tmp_path)
    artifact = tmp_path / "artifact.bin"
    artifact.write_bytes(b"x")

    assert packaging_budget.main([
        "--baseline", str(baseline), "--platform", "solaris",
        "--artifact", f"portable_zip={artifact}",
    ]) == 2
    assert "unknown platform 'solaris'" in capsys.readouterr().err

    assert packaging_budget.main([
        "--baseline", str(baseline), "--platform", "windows-x64",
        "--artifact", f"unknown={artifact}",
    ]) == 2
    assert "unknown container 'unknown'" in capsys.readouterr().err

    assert packaging_budget.main([
        "--baseline", str(baseline), "--platform", "windows-x64",
        "--artifact", "portable_zip",
    ]) == 2
    assert "--artifact expects KEY=PATH" in capsys.readouterr().err

    assert packaging_budget.main([
        "--baseline", str(baseline), "--platform", "windows-x64",
        "--artifact", f"portable_zip={tmp_path / 'missing'}",
    ]) == 2
    assert "artifact for 'portable_zip' not found" in capsys.readouterr().err


def test_invalid_baseline_schema_is_rejected(tmp_path, capsys):
    baseline = tmp_path / "bad-baseline.json"
    baseline.write_text(json.dumps({"schema": 2}), encoding="utf-8")

    assert packaging_budget.main([
        "--baseline", str(baseline), "--platform", "windows-x64",
        "--artifact", f"portable_zip={tmp_path / 'missing'}",
    ]) == 2
    assert "baseline schema must be 1" in capsys.readouterr().err


def test_release_workflow_checks_budget_after_uploading_each_report():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    expected = {
        "build-windows": ("windows-packaging-report.json", "windows-x64"),
        "build-macos": ("macos-packaging-report.json", "${{ matrix.platform }}"),
        "build-linux": ("linux-packaging-report.json", "linux-x86_64"),
    }
    for job, (report_name, platform) in expected.items():
        steps = workflow["jobs"][job]["steps"]
        report_index = next(
            index for index, step in enumerate(steps)
            if report_name in str(step.get("run", ""))
        )
        upload_index = next(
            index for index, step in enumerate(steps)
            if step.get("uses", "").startswith("actions/upload-artifact")
            and "packaging-report" in str(step.get("with", {}).get("name", ""))
        )
        budget_index = next(
            index for index, step in enumerate(steps)
            if "packaging_budget.py" in str(step.get("run", ""))
        )
        assert report_index < upload_index < budget_index, job
        budget_run = str(steps[budget_index]["run"])
        assert f"--platform {platform}" in budget_run
        assert report_name in budget_run


def test_default_cli_requires_a_size_source(capsys):
    with pytest.raises(SystemExit) as exc:
        packaging_budget.main([])
    assert exc.value.code == 2
