"""Measure OpenFocus startup speed and eager-import hygiene.

Each metric runs in a fresh isolated subprocess with QT_QPA_PLATFORM=offscreen:

  cli_version_ms   wall time of ``python main.py --version``
  import_cli_ms    wall time of ``python -c "import core.cli"`` + heavy modules
  import_main_ms   wall time of ``python -c "import main"`` + heavy modules
  window_init_ms   wall time of importing main, constructing QApplication and
                   OpenFocus(), then closing it + heavy modules

Heavy modules are read back from the child's ``sys.modules`` after the
measured work (the CLI-version probe wraps ``main.py`` in ``runpy`` so it can
report them without changing what is timed). ``--check-eager-imports`` exits
non-zero when the lightweight CLI paths load forbidden heavy modules.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent

# Modules whose presence after CLI-side work signals eager heavy imports.
HEAVY_MODULES = ("numpy", "cv2", "scipy", "PIL", "pillow_heif", "rawpy",
                 "onnxruntime", "numba", "llvmlite", "pyopencl", "dtcwt",
                 "urllib.request", "PyQt6")

# Forbidden on the lightweight CLI startup paths.
FORBIDDEN_CLI_MODULES = ("numpy", "cv2", "scipy", "onnxruntime", "numba", "PyQt6")

METRIC_ORDER = ("cli_version_ms", "import_cli_ms", "import_main_ms", "window_init_ms")

_CHILD_TIMEOUT_S = 300
_HEAVY_MARKER = "##HEAVY##"

_WINDOW_INIT_BODY = (
    "import main\n"
    "from PyQt6.QtWidgets import QApplication\n"
    "_app = QApplication([])\n"
    "_window = main.OpenFocus()\n"
    "_window.close()\n"
)


def _heavy_dump() -> str:
    """Child code appending the loaded heavy modules to stdout as one line."""
    return ("import json, sys\n"
            f"print('{_HEAVY_MARKER}' + json.dumps("
            f"[m for m in {HEAVY_MODULES!r} if m in sys.modules]))\n")


def _probe_code(body: str) -> str:
    return f"{body}{_heavy_dump()}"


def _version_probe_code(root: Path = REPO_ROOT) -> str:
    """Run ``main.py --version`` via runpy so heavy modules can be reported."""
    main_py = (root / "main.py").as_posix()
    return ("import runpy, sys\n"
            "sys.argv = ['main.py', '--version']\n"
            "try:\n"
            f"    runpy.run_path({main_py!r}, run_name='__main__')\n"
            "except SystemExit:\n"
            "    pass\n"
            f"{_heavy_dump()}")


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    return env


def _run_timed(args: list[str], env: dict[str, str], root: Path = REPO_ROOT) -> tuple[float, list[str]]:
    started = time.perf_counter()
    try:
        proc = subprocess.run(args, cwd=root, env=env, capture_output=True,
                              text=True, timeout=_CHILD_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{' '.join(args[:3])} timed out after {_CHILD_TIMEOUT_S}s") from exc
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-12:])
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(args[:3])}\n{tail}")
    heavy: list[str] = []
    for line in (proc.stdout or "").splitlines():
        if line.startswith(_HEAVY_MARKER):
            heavy = json.loads(line[len(_HEAVY_MARKER):])
    return elapsed_ms, heavy


def _metric(run_ms: list[float], heavy: list[str]) -> dict:
    return {"median_ms": round(statistics.median(run_ms), 1),
            "runs_ms": [round(value, 1) for value in run_ms],
            "heavy_modules": heavy}


def collect_measurements(runs: int, env: dict[str, str] | None = None,
                         root: Path | None = None) -> dict:
    """Run every metric in fresh subprocesses and return the structured report."""
    root = REPO_ROOT if root is None else Path(root).resolve()
    env = _child_env() if env is None else env
    version_ms: list[float] = []
    for _ in range(runs):
        elapsed, _ = _run_timed([sys.executable, str(root / "main.py"), "--version"], env, root)
        version_ms.append(elapsed)
    _, version_heavy = _run_timed([sys.executable, "-c", _version_probe_code(root)], env, root)
    metrics = {"cli_version_ms": _metric(version_ms, version_heavy)}
    for name, body in (("import_cli_ms", "import core.cli\n"),
                       ("import_main_ms", "import main\n"),
                       ("window_init_ms", _WINDOW_INIT_BODY)):
        run_ms: list[float] = []
        heavy: list[str] = []
        for _ in range(runs):
            elapsed, heavy = _run_timed([sys.executable, "-c", _probe_code(body)], env, root)
            run_ms.append(elapsed)
        metrics[name] = _metric(run_ms, heavy)
    return {"schema": 1, "runs": runs, "metrics": metrics}


def eager_import_violations(report: dict) -> list[dict]:
    """Forbidden heavy modules loaded by the cli_version or import_cli paths."""
    violations = []
    for name in ("cli_version_ms", "import_cli_ms"):
        loaded = set(report["metrics"][name]["heavy_modules"])
        if bad := sorted(loaded & set(FORBIDDEN_CLI_MODULES)):
            violations.append({"metric": name, "modules": bad})
    return violations


def _format_report(report: dict) -> str:
    lines = [f"OpenFocus startup measurement ({report['runs']} run(s) per metric, "
             "offscreen Qt, fresh subprocesses)", ""]
    lines.append(f"{'metric':<18}{'median ms':>10}  runs ms        heavy modules")
    for name in METRIC_ORDER:
        metric = report["metrics"][name]
        runs = ", ".join(f"{value:.1f}" for value in metric["runs_ms"])
        heavy = ", ".join(metric["heavy_modules"]) or "-"
        lines.append(f"{name:<18}{metric['median_ms']:>10.1f}  {runs:<14}  {heavy}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3,
                        help="fresh subprocess runs per metric; the median is reported")
    parser.add_argument("--json", type=Path, default=None,
                        help="write the structured JSON report to this path")
    parser.add_argument("--check-eager-imports", action="store_true",
                        help="exit non-zero when cli_version or import_cli loads "
                             "forbidden heavy modules")
    parser.add_argument("--cwd", type=Path, default=None,
                        help="repository root to measure (default: this checkout)")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if args.cwd is not None and not args.cwd.is_dir():
        parser.error(f"--cwd is not a directory: {args.cwd}")
    report = (collect_measurements(args.runs) if args.cwd is None
              else collect_measurements(args.runs, root=args.cwd))
    print(_format_report(report))
    violations = eager_import_violations(report)
    report["eager_imports"] = {"checked": args.check_eager_imports,
                               "forbidden_modules": list(FORBIDDEN_CLI_MODULES),
                               "violations": violations}
    if args.check_eager_imports:
        if violations:
            for item in violations:
                print(f"eager-import FAIL {item['metric']}: {', '.join(item['modules'])}")
        else:
            print("eager-import check: OK (no forbidden heavy modules on CLI paths)")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 1 if args.check_eager_imports and violations else 0


if __name__ == "__main__":
    raise SystemExit(main())