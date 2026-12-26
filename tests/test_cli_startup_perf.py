"""Startup-cost guards for the headless CLI entry point.

`import core.cli` and `--version` must answer without loading the scientific
or GUI stacks: those imports dominate cold-start time and are only needed by
the heavy execution paths.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from constants import app_display_version

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HEAVY_MODULES = ("numpy", "cv2", "scipy", "PIL", "rawpy", "onnxruntime", "numba", "PyQt6")
_HEAVY = ", ".join(repr(name) for name in HEAVY_MODULES)

_IMPORT_SCRIPT = (
    "import sys\n"
    "import core.cli\n"
    f"print(','.join(sorted(n for n in ({_HEAVY},) if n in sys.modules)))\n"
)
_VERSION_SCRIPT = (
    "import sys\n"
    "from core.cli import run_cli\n"
    "code = run_cli(['--version'])\n"
    f"print(','.join(sorted(n for n in ({_HEAVY},) if n in sys.modules)), file=sys.stderr)\n"
    "sys.exit(code)\n"
)


def _run_subprocess(script: str, *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=180, cwd=str(PROJECT_ROOT), env=env,
    )


def test_importing_core_cli_loads_no_heavy_modules():
    result = _run_subprocess(_IMPORT_SCRIPT)
    assert result.returncode == 0, f"import core.cli failed:\n{result.stderr}"
    heavy = result.stdout.strip()
    assert not heavy, f"import core.cli loaded heavy modules: {heavy}"


def test_version_command_exits_zero_without_heavy_imports():
    result = _run_subprocess(_VERSION_SCRIPT)
    assert result.returncode == 0, f"openfocus --version failed:\n{result.stderr}"
    heavy = result.stderr.strip()
    assert not heavy, f"openfocus --version loaded heavy modules: {heavy}"
    assert result.stdout.strip() == app_display_version(), result.stdout


def test_help_command_and_cli_spec_load_no_heavy_modules():
    script = (
        "import sys\n"
        "from core._cli.spec import build_parser\n"
        "build_parser()\n"
        f"print(','.join(sorted(n for n in ({_HEAVY},) if n in sys.modules)))\n"
    )
    result = _run_subprocess(script)
    assert result.returncode == 0, f"build_parser() failed:\n{result.stderr}"
    heavy = result.stdout.strip()
    assert not heavy, f"core._cli.spec loaded heavy modules: {heavy}"

    help_script = (
        "import sys\n"
        "from core.cli import run_cli\n"
        "code = run_cli(['--help'])\n"
        f"print(','.join(sorted(n for n in ({_HEAVY},) if n in sys.modules)), file=sys.stderr)\n"
        "sys.exit(code)\n"
    )
    help_result = _run_subprocess(help_script)
    assert help_result.returncode == 0, f"openfocus --help failed:\n{help_result.stderr}"
    help_heavy = help_result.stderr.strip()
    assert not help_heavy, f"openfocus --help loaded heavy modules: {help_heavy}"
    assert "usage:" in help_result.stdout.lower()


@pytest.mark.parametrize(("argv", "visible"), [
    (("preview", "--help"), "--size"),
    (("retouch", "--help"), "replay"),
    (("retouch", "replay", "--help"), "--base"),
    (("inspect", "--help"), "--json"),
    (("doctor", "--help"), "--json"),
])
def test_subcommand_help_does_not_load_heavy_modules(tmp_path, argv, visible):
    script = (
        "import runpy, sys\n"
        f"sys.argv = ['main.py', *{argv!r}]\n"
        "try:\n"
        "    runpy.run_path('main.py', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    code = exc.code if isinstance(exc.code, int) else 0\n"
        "else:\n"
        "    code = 0\n"
        f"print(','.join(sorted(n for n in ({_HEAVY},) if n in sys.modules)), file=sys.stderr)\n"
        "sys.exit(code)\n"
    )
    env = dict(os.environ)
    env.update({
        "OPENFOCUS_DATA_DIR": str(tmp_path / "data"),
        "OPENFOCUS_LOG_DIR": str(tmp_path / "logs"),
        "TEMP": str(tmp_path), "TMP": str(tmp_path), "TMPDIR": str(tmp_path),
    })
    result = _run_subprocess(script, env=env)
    assert result.returncode == 0, result.stderr
    heavy = result.stderr.strip()
    assert not heavy, f"openfocus {argv[0]} --help loaded heavy modules: {heavy}"
    assert "usage:" in result.stdout.lower() and visible in result.stdout


def test_main_version_skips_numeric_runtime_environment_setup():
    script = (
        "import runpy, sys\n"
        "sys.argv = ['main.py', '--version']\n"
        "try:\n"
        "    runpy.run_path('main.py', run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    code = exc.code if isinstance(exc.code, int) else 0\n"
        "else:\n"
        "    code = 0\n"
        "loaded = ','.join(n for n in ('utils.runtime_limits', 'multiprocessing') if n in sys.modules)\n"
        "print(loaded, file=sys.stderr)\n"
        "sys.exit(code)\n"
    )
    result = _run_subprocess(script)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == app_display_version()
    assert result.stderr.strip() == ''


def test_diagnostics_import_defers_crash_fallback_dependencies():
    script = (
        "import sys\n"
        "import utils.diagnostics\n"
        "print(','.join(n for n in ('hashlib', 'tempfile', 'fractions') if n in sys.modules))\n"
    )
    result = _run_subprocess(script)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ''