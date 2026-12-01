"""Low-token deterministic verification entrypoint for OpenFocus.

Wraps static guardrails, changed-file pytest mapping, headless PyPI/CLI smoke,
offscreen/native GUI checks, and full suite orchestration behind isolated scratch
directories under ``.tmp/verify/``.

Usage:
    python tools/verify.py arch [--json]
    python tools/verify.py fast [--changed | --paths ...] [--base REF] [--json]
    python tools/verify.py headless [--json]
    python tools/verify.py gui [--screenshots] [--themes dark,light] [--json]
    python tools/verify.py full [--json]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any, TypedDict
import uuid

REPO_ROOT = Path(__file__).resolve().parent.parent

# Explicit domain test mapping for key modules so targeted runs never miss siblings.
_EXPLICIT_TEST_MAP: dict[str, tuple[str, ...]] = {
    "core/algorithms.py": ("tests/test_algorithms.py", "tests/test_cli.py"),
    "core/cli.py": ("tests/test_cli.py", "tests/test_cli_fusion_color.py"),
    "core/resource_policy.py": ("tests/test_resource_policy.py",),
    "core/control/server.py": ("tests/test_control_channel.py",),
    "core/control/client.py": ("tests/test_control_channel.py",),
    "core/models/stackmff_v4/network.py": ("tests/test_stackmffv4.py",),
    "fusion_methods/neural_runtime.py": ("tests/test_stackmffv4.py", "tests/test_neural_runtime.py"),
    "fusion_methods/neural_common.py": ("tests/test_stackmffv4.py", "tests/test_inference_dispatch.py"),
    "fusion_methods/openfocus_ab.py": ("tests/test_fusion_methods.py", "tests/test_fusion_sources.py"),
    "utils/sensor_cleanup.py": ("tests/test_sensor_cleanup.py", "tests/test_sensor_cleanup_workers.py"),
    "utils/image_utils.py": ("tests/test_arch_weeds_cleanup.py",),
    "locales/__init__.py": ("tests/test_arch_weeds_cleanup.py", "tests/test_locale_duplicate_keys.py"),
    "dialogs/gallery_hub.py": ("tests/test_gallery_hub_dialog.py", "tests/test_account_center_dialog.py"),
    "dialogs/mosaic_control_points.py": ("tests/test_mosaic_control.py", "tests/test_arch_weeds_cleanup.py"),
    "ui/context_help.py": ("tests/test_context_help.py", "tests/test_arch_weeds_cleanup.py"),
    "tools/check_arch.py": ("tests/test_architecture.py",),
    "tools/verify.py": ("tests/test_verify_cli.py",),
    "docs/FEATURE_MAP.md": ("tests/test_architecture.py",),
}

_FALLBACK_FAST_TESTS = ("tests/test_architecture.py", "tests/test_cli.py")
_STATIC_TESTS = (
    "tests/test_architecture.py",
    "tests/test_locale_duplicate_keys.py",
    "tests/test_packaging_contract.py",
)
_GUI_SMOKE_TESTS = (
    "tests/test_arch_weeds_cleanup.py",
    "tests/test_gui_lifecycle.py",
    "tests/test_ui_themes.py",
)


class StepSummaryDict(TypedDict):
    name: str
    exit_code: int
    elapsed_s: float
    log_path: str
    tail: str


class ProfileSummaryDict(TypedDict):
    profile: str
    status: str
    exit_code: int
    elapsed_s: float
    run_dir: str
    steps: list[StepSummaryDict]
    artifacts: list[str]


@dataclass
class StepResult:
    name: str
    command: list[str]
    exit_code: int
    elapsed_s: float
    log_path: str
    tail: str

    def to_dict(self) -> StepSummaryDict:
        return {
            "name": self.name,
            "exit_code": self.exit_code,
            "elapsed_s": round(self.elapsed_s, 3),
            "log_path": self.log_path,
            "tail": self.tail if self.exit_code else "",
        }


def build_isolated_env(
    run_dir: Path,
    base_env: dict[str, str] | None = None,
    *,
    offscreen: bool = False,
    temp_dir: Path | None = None,
) -> dict[str, str]:
    """Redirect profile, logs, and pip cache into *run_dir* and temp dirs into *temp_dir*."""
    env = dict(os.environ if base_env is None else base_env)
    tmp_dir = (run_dir / "tmp") if temp_dir is None else temp_dir
    data_dir = run_dir / "data"
    log_dir = run_dir / "logs"
    cache_dir = run_dir / "cache"
    for d in (tmp_dir, data_dir, log_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    tmp_str = str(tmp_dir)
    env["TEMP"] = tmp_str
    env["TMP"] = tmp_str
    env["TMPDIR"] = tmp_str
    env["OPENFOCUS_DATA_DIR"] = str(data_dir)
    env["OPENFOCUS_LOG_DIR"] = str(log_dir)
    env["PIP_CACHE_DIR"] = str(cache_dir)
    env["PYTHONIOENCODING"] = "utf-8"
    if offscreen:
        env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def create_run_dir(root: Path, profile: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = root / ".tmp" / "verify" / f"{profile}-{stamp}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def map_changed_files_to_tests(changed_paths: list[str], root: Path = REPO_ROOT) -> list[str]:
    """Map changed repository paths to targeted pytest files without duplicating work."""
    tests_dir = root / "tests"
    selected: list[str] = []
    seen: set[str] = set()

    def add(rel: str) -> None:
        if rel not in seen and (root / rel).is_file():
            seen.add(rel)
            selected.append(rel)

    for raw_path in changed_paths:
        rel = Path(raw_path).as_posix()
        while rel.startswith("./"):
            rel = rel[2:]
        if not rel:
            continue
        if rel.startswith("tests/") and rel.endswith(".py") and Path(rel).name.startswith("test_"):
            add(rel)
            continue
        for mapped in _EXPLICIT_TEST_MAP.get(rel, ()):
            add(mapped)
        stem = Path(rel).stem.lstrip("_")
        if stem and len(stem) >= 3 and tests_dir.is_dir():
            for cand in sorted(tests_dir.glob(f"test_*{stem}*.py")):
                add(cand.relative_to(root).as_posix())

    if not selected:
        for fallback in _FALLBACK_FAST_TESTS:
            add(fallback)
    return selected


def _rmtree_force(path: Path) -> None:
    """Remove *path* recursively, clearing read-only attributes (e.g. git pack/object files on Windows)."""
    if not path.exists() and not path.is_symlink():
        return

    def _on_rm_error(func, target: str, _exc_info) -> None:
        target_path = Path(target)
        for candidate in (target_path.parent, target_path):
            try:
                os.chmod(candidate, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
            except OSError:
                pass
        func(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_on_rm_error)
    else:
        shutil.rmtree(path, onerror=_on_rm_error)


def _resolve_base_commit(root: Path, base: str) -> tuple[str | None, str]:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        return None, str(exc)
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip(), ""
    detail = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
    return None, detail or f"git rev-parse exited with code {proc.returncode}"


def _git_changed_files(root: Path, base: str, base_sha: str | None = None) -> list[str]:
    resolved_base = base_sha
    if resolved_base is None:
        resolved_base, _ = _resolve_base_commit(root, base)
    cmds: list[list[str]] = []
    if resolved_base is not None:
        cmds.append(["git", "diff", "--name-only", "-z", "--diff-filter=ACMR", resolved_base, "--"])
    cmds.append(["git", "ls-files", "--others", "--exclude-standard", "-z"])
    paths: list[str] = []
    seen: set[str] = set()
    for cmd in cmds:
        try:
            out = subprocess.check_output(cmd, cwd=root)
        except (subprocess.CalledProcessError, OSError):
            continue
        for raw in out.split(b"\x00"):
            if not raw:
                continue
            rel = raw.decode("utf-8", errors="surrogateescape")
            if rel not in seen:
                seen.add(rel)
                paths.append(rel)
    return paths


def _tail_lines(text: str, count: int = 12) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[-count:])


def _run_step(name: str, cmd: list[str], *, root: Path, env: dict[str, str], run_dir: Path) -> StepResult:
    t0 = time.perf_counter()
    log_file = run_dir / f"{name}.log"
    try:
        proc = subprocess.run(
            cmd,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        exit_code = proc.returncode
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    except OSError as exc:
        exit_code = 127
        combined = f"Failed to execute {cmd[0] if cmd else name}: {exc}\n"
    elapsed_s = time.perf_counter() - t0
    log_file.write_text(combined, encoding="utf-8", errors="replace")
    return StepResult(
        name=name,
        command=cmd,
        exit_code=exit_code,
        elapsed_s=elapsed_s,
        log_path=str(log_file),
        tail=_tail_lines(combined),
    )


def _ruff_cmd(python_exe: str) -> list[str]:
    sibling = Path(python_exe).with_name("ruff.exe" if os.name == "nt" else "ruff")
    if sibling.is_file():
        return [str(sibling), "check", "."]
    which_ruff = shutil.which("ruff")
    if which_ruff:
        return [which_ruff, "check", "."]
    return [python_exe, "-m", "ruff", "check", "."]


def _mypy_cmd(python_exe: str, config_path: Path, cache_dir: Path) -> list[str]:
    base_args = ["--config-file", str(config_path), "--cache-dir", str(cache_dir)]
    sibling = Path(python_exe).with_name("mypy.exe" if os.name == "nt" else "mypy")
    if sibling.is_file():
        return [str(sibling), *base_args]
    which_mypy = shutil.which("mypy")
    if which_mypy:
        return [which_mypy, *base_args]
    return [python_exe, "-m", "mypy", *base_args]


def _load_toml(path: Path) -> dict[str, Any] | None:
    text = path.read_text(encoding="utf-8", errors="replace")
    if sys.version_info >= (3, 11):
        import tomllib

        return tomllib.loads(text)
    try:
        import tomli

        return tomli.loads(text)
    except ModuleNotFoundError:
        return None


def _has_mypy_config(root: Path) -> Path | None:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return None
    try:
        data = _load_toml(pyproject)
    except ValueError:
        return pyproject
    if data is not None:
        tool = data.get("tool")
        return pyproject if isinstance(tool, dict) and "mypy" in tool else None
    text = pyproject.read_text(encoding="utf-8", errors="replace")
    if re.search(r"^\s*\[\s*tool\s*\.\s*mypy\s*\](?:\s*#.*)?$", text, re.MULTILINE):
        return pyproject
    return None


def _extract_base_baseline(root: Path, base_sha: str, run_dir: Path) -> tuple[Path | None, str | None]:
    try:
        exists_proc = subprocess.run(
            ["git", "cat-file", "-e", f"{base_sha}:tools/arch_baseline.json"],
            cwd=root,
            capture_output=True,
        )
    except OSError as exc:
        return None, f"Failed to inspect tools/arch_baseline.json at {base_sha}: {exc}"
    if exists_proc.returncode != 0:
        return None, None
    try:
        proc = subprocess.run(
            ["git", "show", f"{base_sha}:tools/arch_baseline.json"],
            cwd=root,
            capture_output=True,
        )
    except OSError as exc:
        return None, f"Failed to read tools/arch_baseline.json from {base_sha}: {exc}"
    if proc.returncode != 0 or not proc.stdout.strip():
        err_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        return None, err_text or f"git show exited with code {proc.returncode} for {base_sha}:tools/arch_baseline.json"
    out_path = run_dir / "base_arch_baseline.json"
    out_path.write_bytes(proc.stdout)
    return out_path, None


def _run_arch_steps(root: Path, env: dict[str, str], run_dir: Path, base: str) -> tuple[list[StepResult], str | None]:
    t_resolve = time.perf_counter()
    base_sha, err = _resolve_base_commit(root, base)
    if base_sha is None:
        cmd = ["git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"]
        msg = f"Cannot resolve --base '{base}' to a git commit:\n{err}\n"
        log_file = run_dir / "git_base.log"
        log_file.write_text(msg, encoding="utf-8", errors="replace")
        return [StepResult(
            name="git_base",
            command=cmd,
            exit_code=1,
            elapsed_s=time.perf_counter() - t_resolve,
            log_path=str(log_file),
            tail=_tail_lines(msg),
        )], None

    t_baseline = time.perf_counter()
    base_baseline, baseline_err = _extract_base_baseline(root, base_sha, run_dir)
    if baseline_err is not None:
        cmd = ["git", "show", f"{base_sha}:tools/arch_baseline.json"]
        log_file = run_dir / "arch_ratchet.log"
        log_file.write_text(baseline_err + "\n", encoding="utf-8", errors="replace")
        return [StepResult(
            name="arch_ratchet",
            command=cmd,
            exit_code=1,
            elapsed_s=time.perf_counter() - t_baseline,
            log_path=str(log_file),
            tail=_tail_lines(baseline_err),
        )], base_sha

    py = sys.executable
    arch_script = root / "tools" / "check_arch.py"
    if not arch_script.is_file():
        arch_script = REPO_ROOT / "tools" / "check_arch.py"

    steps_spec: list[tuple[str, list[str]]] = [
        ("git_whitespace", ["git", "-c", "core.whitespace=trailing-space,space-before-tab,cr-at-eol", "diff", "--check", base_sha, "--"]),
        ("ruff", _ruff_cmd(py)),
    ]
    mypy_cfg = _has_mypy_config(root)
    if mypy_cfg is not None:
        steps_spec.append(("mypy", _mypy_cmd(py, mypy_cfg, run_dir / "mypy_cache")))
    if base_baseline is not None:
        steps_spec.append(("arch", [py, str(arch_script), "--root", str(root), "--baseline", str(base_baseline)]))
        steps_spec.append(("arch_ratchet", [py, str(arch_script), "--root", str(root), "--check-baseline-ratchet", str(base_baseline)]))
    else:
        steps_spec.append(("arch", [py, str(arch_script), "--root", str(root)]))
    steps_spec.extend([
        ("manuals", [py, "tools/verify_manuals.py"]),
        ("static_pytest", [py, "-m", "pytest", "--noconftest", "-q", *_STATIC_TESTS]),
    ])
    results: list[StepResult] = []
    for name, cmd in steps_spec:
        res = _run_step(name, cmd, root=root, env=env, run_dir=run_dir)
        results.append(res)
        if res.exit_code != 0:
            break
    return results, base_sha


def _run_headless_probe(root: Path, env: dict[str, str], run_dir: Path) -> StepResult:
    code = """
import importlib.abc
from pathlib import Path
import sys
import tempfile

class _BlockGuiAndTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split('.')[0]
        if top in ('PyQt6', 'PySide6', 'PyQt5', 'torch', 'torchvision'):
            raise ModuleNotFoundError('blocked in headless verification: ' + fullname)
        return None

sys.meta_path.insert(0, _BlockGuiAndTorch())

import numpy as np
import core.algorithms
import core.cli
import locales
import utils.app_paths
import utils.sensor_cleanup
from utils.image_utils import imread_unicode, imwrite_auto
from fusion_methods.openfocus_ab import _require_fusion_frames

msg = locales.trans.get('msg_render_need_images_text')
assert isinstance(msg, str) and msg
try:
    _require_fusion_frames([np.zeros((8, 8, 3), dtype=np.uint8)])
except ValueError as exc:
    assert str(exc) == msg
else:
    raise AssertionError('Expected ValueError for single frame')

with tempfile.TemporaryDirectory(prefix='of-headless-') as td:
    base = Path(td)
    src_dir = base / '源图栈'
    src_dir.mkdir(parents=True, exist_ok=True)
    img0 = np.full((48, 64, 3), 8000, dtype=np.uint16)
    img0[12:36, 16:48, 0] = 52000
    img1 = np.full((48, 64, 3), 12000, dtype=np.uint16)
    img1[12:36, 16:48, 2] = 48000
    assert imwrite_auto(str(src_dir / '帧-0.tif'), img0)
    assert imwrite_auto(str(src_dir / '帧-1.tif'), img1)

    out_path = base / '融合结果.tif'
    rc = core.cli.run_cli([
        '-i', str(src_dir), '-o', str(out_path),
        '--method', 'openfocus_b', '--cpu', '--threads', '1',
        '--no-exposure-match', '--base-frame', 'none',
    ])
    assert rc == 0, f'CLI returned {rc}'
    fused = imread_unicode(out_path)
    assert fused is not None and fused.shape == (48, 64, 3) and fused.dtype == np.uint16
print('HEADLESS_VERIFY_OK')
"""
    headless_env = dict(env)
    headless_env["PYTHONPATH"] = str(root)
    return _run_step("headless_smoke", [sys.executable, "-c", code], root=root, env=headless_env, run_dir=run_dir)


def run_profile(
    profile: str,
    *,
    root: Path = REPO_ROOT,
    base: str = "HEAD",
    paths: list[str] | None = None,
    changed: bool = False,
    screenshots: bool = False,
    themes: list[str] | None = None,
    keep_artifacts: bool = False,
) -> ProfileSummaryDict:
    root = root.resolve()
    run_dir = create_run_dir(root, profile)
    # Keep TEMP/TMP/TMPDIR outside the repository install root so tests creating fake
    # HOME/LOCALAPPDATA dirs in pytest tmp_path satisfy core/gallery_cache.py's install check.
    scratch_tmp = Path(tempfile.mkdtemp(prefix=f"openfocus-verify-{profile}-"))
    env = build_isolated_env(run_dir, offscreen=(profile == "gui"), temp_dir=scratch_tmp)
    t0 = time.perf_counter()
    steps: list[StepResult] = []
    artifacts: list[str] = []

    try:
        if profile == "arch":
            steps, _ = _run_arch_steps(root, env, run_dir, base)
        elif profile == "fast":
            steps, base_sha = _run_arch_steps(root, env, run_dir, base)
            if all(s.exit_code == 0 for s in steps):
                target_inputs = list(paths or [])
                if changed or not target_inputs:
                    target_inputs.extend(_git_changed_files(root, base, base_sha=base_sha))
                test_files = map_changed_files_to_tests(target_inputs, root=root)
                steps.append(_run_step("targeted_pytest", [sys.executable, "-m", "pytest", "-q", *test_files], root=root, env=env, run_dir=run_dir))
        elif profile == "headless":
            steps, _ = _run_arch_steps(root, env, run_dir, base)
            if all(s.exit_code == 0 for s in steps):
                steps.append(_run_headless_probe(root, env, run_dir))
        elif profile == "gui":
            steps.append(_run_step("gui_pytest", [sys.executable, "-m", "pytest", "-q", *_GUI_SMOKE_TESTS], root=root, env=env, run_dir=run_dir))
            if screenshots and steps[-1].exit_code == 0:
                native_env = build_isolated_env(run_dir, offscreen=False, temp_dir=scratch_tmp)
                for theme in (themes or ["dark", "light"]):
                    out_dir = run_dir / f"ui_{theme}"
                    res = _run_step(f"ui_audit_{theme}", [sys.executable, "tools/ui_audit.py", "--theme", theme, "--out", str(out_dir)], root=root, env=native_env, run_dir=run_dir)
                    steps.append(res)
                    if out_dir.is_dir():
                        artifacts.extend(str(p) for p in sorted(out_dir.glob("*.png")))
        elif profile == "full":
            steps, _ = _run_arch_steps(root, env, run_dir, base)
            if all(s.exit_code == 0 for s in steps):
                steps.append(_run_step("parallel_tests", [sys.executable, "tools/parallel_tests.py"], root=root, env=env, run_dir=run_dir))
    finally:
        _rmtree_force(scratch_tmp)

    failed = [s for s in steps if s.exit_code != 0]
    exit_code = failed[0].exit_code if failed else 0
    elapsed_s = round(time.perf_counter() - t0, 3)

    preserved_dir = str(run_dir)
    if exit_code == 0 and not keep_artifacts and not artifacts:
        _rmtree_force(run_dir)
        preserved_dir = ""

    return {
        "profile": profile,
        "status": "pass" if exit_code == 0 else "fail",
        "exit_code": exit_code,
        "elapsed_s": elapsed_s,
        "run_dir": preserved_dir,
        "steps": [s.to_dict() for s in steps],
        "artifacts": artifacts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Low-token OpenFocus verification runner.")
    parser.add_argument("profile", choices=("arch", "fast", "headless", "gui", "full"), help="Verification profile.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root.")
    parser.add_argument("--base", default="HEAD", help="Git ref for diff/changed checks.")
    parser.add_argument("--changed", action="store_true", help="Map git-changed files to tests in 'fast' profile.")
    parser.add_argument("--paths", nargs="*", default=None, help="Explicit changed paths for 'fast' profile.")
    parser.add_argument("--screenshots", action="store_true", help="Capture native theme screenshots in 'gui' profile.")
    parser.add_argument("--themes", default="dark,light", help="Comma-separated themes for --screenshots.")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep isolated temp/log folder even on pass.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON summary.")
    args = parser.parse_args(argv)

    theme_list = [t.strip() for t in args.themes.split(",") if t.strip()]
    summary = run_profile(
        args.profile,
        root=args.root,
        base=args.base,
        paths=args.paths,
        changed=args.changed,
        screenshots=args.screenshots,
        themes=theme_list,
        keep_artifacts=args.keep_artifacts,
    )

    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"verify[{summary['profile']}] {summary['status'].upper()} in {summary['elapsed_s']:.2f}s (exit={summary['exit_code']})")
        for step in summary["steps"]:
            tag = "OK" if step["exit_code"] == 0 else f"FAIL({step['exit_code']})"
            print(f"  {tag:10s} {step['name']} ({step['elapsed_s']:.2f}s)")
            if step["exit_code"] != 0:
                print(f"    log: {step['log_path']}")
                if step["tail"]:
                    for line in step["tail"].splitlines()[-8:]:
                        print(f"      {line}")
        if summary["artifacts"]:
            print(f"  artifacts ({len(summary['artifacts'])} PNGs): {Path(summary['artifacts'][0]).parent}")
        if summary["run_dir"]:
            print(f"  preserved run_dir: {summary['run_dir']}")

    return int(summary["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
