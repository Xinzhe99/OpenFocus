"""`import main` must not load heavy scientific/media stacks at startup."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN = ("numpy", "cv2", "scipy", "PIL", "pillow_heif", "rawpy",
             "onnxruntime", "numba", "llvmlite", "urllib.request")

_CHECK_CODE = "import sys\n{import_line}\nprint('HEAVY:' + ','.join(m for m in {forbidden!r} if m in sys.modules))\n"


def _isolated_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    for key in ("TEMP", "TMP", "TMPDIR"):
        env[key] = str(tmp_path)
    env["OPENFOCUS_DATA_DIR"] = str(tmp_path / "data")
    env["OPENFOCUS_LOG_DIR"] = str(tmp_path / "logs")
    return env


def _loaded_forbidden(import_line: str, tmp_path: Path) -> list[str]:
    """Import in a clean subprocess and report which forbidden modules loaded."""
    proc = subprocess.run(
        [sys.executable, "-c", _CHECK_CODE.format(import_line=import_line, forbidden=FORBIDDEN)],
        capture_output=True, text=True, env=_isolated_env(tmp_path),
        cwd=REPO_ROOT, timeout=300)
    assert proc.returncode == 0, proc.stderr
    heavy = [line for line in proc.stdout.splitlines() if line.startswith("HEAVY:")]
    assert heavy, proc.stdout
    return [item for item in heavy[-1][len("HEAVY:"):] .split(",") if item]


def test_import_main_loads_no_heavy_modules(tmp_path):
    assert _loaded_forbidden("import main", tmp_path) == []


_WINDOW_CODE = (
    "import sys\n"
    "import main\n"
    "from PyQt6.QtWidgets import QApplication\n"
    "_app = QApplication([])\n"
    "_window = main.OpenFocus()\n"
    "print('HEAVY:' + ','.join(m for m in {forbidden!r} if m in sys.modules))\n"
)

_WINDOW_FORBIDDEN = ("numpy", "cv2", "scipy", "PIL", "pillow_heif", "rawpy",
                     "onnxruntime", "numba", "llvmlite")


def test_openfocus_window_construction_loads_no_heavy_modules(tmp_path):
    """Full OpenFocus() construction must stay free of the heavy scientific/media stacks."""
    proc = subprocess.run(
        [sys.executable, "-c", _WINDOW_CODE.format(forbidden=_WINDOW_FORBIDDEN)],
        capture_output=True, text=True, env=_isolated_env(tmp_path),
        cwd=REPO_ROOT, timeout=300)
    assert proc.returncode == 0, proc.stderr
    heavy = [line for line in proc.stdout.splitlines() if line.startswith("HEAVY:")]
    assert heavy, proc.stdout
    assert [item for item in heavy[-1][len("HEAVY:"):].split(",") if item] == []


@pytest.mark.parametrize("module_name", ("controllers.label_manager", "controllers.output_manager",
                                         "controllers.transform_manager"))
def test_controller_imports_load_no_heavy_modules(module_name, tmp_path):
    assert _loaded_forbidden(f"import {module_name}", tmp_path) == []


def test_managers_instantiate_and_work():
    from controllers.label_manager import LabelManager
    from controllers.output_manager import OutputManager, OutputRecord
    from controllers.transform_manager import TransformManager
    from utils.label_model import LabelSet

    window = SimpleNamespace()

    labels = LabelManager(window)
    assert isinstance(labels.labels, LabelSet) and labels.revision == 0
    labels._bump_revision()
    assert labels.revision == 1

    outputs = OutputManager(window)
    assert outputs.window is window and outputs.MAX_HISTORY == 20
    record = OutputRecord.create(None, "aligned")
    assert record.label == "aligned" and not record.retouchable
    assert outputs._record_icc_for_frame(record, 0) == b""

    transforms = TransformManager(window)
    assert transforms._is_heavy_non_source(SimpleNamespace(shape=(99999, 99999)))
    assert not transforms._is_heavy_non_source(SimpleNamespace(shape=(2, 2)))