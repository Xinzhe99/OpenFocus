"""Exercise the darktable worker with PowerShell and the actual OpenFocus CLI."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import ImageCms
import pytest
import tifffile


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "integrations/darktable/stack_worker.ps1"


def _tiff(path, pixels, profile, **kwargs):
    tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=profile, **kwargs)


def _frames():
    rng = np.random.default_rng(861)
    texture = rng.integers(2000, 54000, size=(96, 144, 3), dtype=np.uint16)
    blurred = cv2.GaussianBlur(texture, (13, 13), 3)
    front, back = texture.copy(), texture.copy()
    front[:, 72:] = blurred[:, 72:]
    back[:, :72] = blurred[:, :72]
    return front, back


@pytest.fixture
def cli_and_worker(tmp_path):
    powershell = shutil.which("powershell.exe" if os.name == "nt" else "pwsh")
    if not powershell:
        pytest.skip("Requires PowerShell")
    executable = os.environ.get("OPENFOCUS_DARKTABLE_TEST_CLI")
    if not executable:
        # CI runs against the checkout. Create the same console entry wrapper
        # that pip installs, using the interpreter that owns this test run.
        scripts = pytest.importorskip("pip._vendor.distlib.scripts")
        maker = scripts.ScriptMaker(None, str(tmp_path))
        maker.executable = sys.executable
        maker.variants = {""}
        executable, = maker.make("openfocus = core.cli:main")
    executable = Path(executable).resolve()
    worker_dir = tmp_path / "script %PATH% & 中文 ' 😀"
    worker_dir.mkdir()
    worker = worker_dir / WORKER.name
    shutil.copyfile(WORKER, worker)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = {
        **os.environ,
        "TMP": str(scratch),
        "TEMP": str(scratch),
        "TMPDIR": str(scratch),
        "OPENFOCUS_DATA_DIR": str(tmp_path / "openfocus-data"),
        "PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
        "PYTHONUTF8": "1",
    }

    def run_worker(*arguments, expected=0):
        shell_args = ["-NoLogo", "-NoProfile", "-NonInteractive"]
        if os.name == "nt":
            shell_args += ["-ExecutionPolicy", "Bypass"]
        result = subprocess.run(
            [powershell, *shell_args, "-File", worker, *map(str, arguments)],
            env=env, capture_output=True, timeout=120,
        )
        assert result.returncode == expected, (result.stdout, result.stderr)
        return result

    return executable, run_worker, env


def _prepare(tmp_path, executable, worker):
    work = tmp_path / "scratch" / "openfocus-输入 & %PATH%"
    destination = tmp_path / "结果 %TEMP% ' 😀"
    destination.mkdir()
    stage = destination / ".openfocus-owned"
    worker("prepare", work, stage, executable)
    return work, destination, stage


def test_darktable_worker_preserves_order_depth_and_profile(tmp_path, cli_and_worker):
    executable, worker, env = cli_and_worker
    work, destination, stage = _prepare(tmp_path, executable, worker)
    frames = work / "frames"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    first, second = frames / "00000001.tif", frames / "00000002.tif"
    front, back = _frames()
    # Store completion can differ from the chosen order.
    _tiff(second, back, profile, byteorder=">")
    _tiff(first, front, profile)
    expected = tmp_path / "ordered.tif"
    args = ["--frame-order", "name", "--sort", "off", "--align", "none", "--no-exposure-match"]
    direct = subprocess.run(
        [executable, "--input", first, second, "--output", expected, *args],
        env=env, capture_output=True, timeout=120,
    )
    assert direct.returncode == 0, (direct.stdout, direct.stderr)

    occupied = destination / "OpenFocus Stack.tif"
    occupied.write_bytes(b"keep existing result")
    sidecar = destination / "OpenFocus Stack 1.tif.xmp"
    sidecar.write_bytes(b"keep existing sidecar")
    worker("fuse", work, stage, executable, 2)
    assert sorted(p.name for p in destination.glob("*.tif")) == [occupied.name]
    worker("publish", stage, destination, "owned", expected=102)
    worker("cleanup", work, stage)

    result = destination / "OpenFocus Stack 2.tif"
    with tifffile.TiffFile(result) as tiff:
        page = tiff.pages[0]
        assert page.dtype == np.uint16
        assert page.shape == front.shape
        assert page.tags[34675].value == profile
        np.testing.assert_array_equal(page.asarray(), tifffile.imread(expected))
    assert occupied.read_bytes() == b"keep existing result"
    assert sidecar.read_bytes() == b"keep existing sidecar"
    assert not work.exists() and not stage.exists()


def test_darktable_worker_cancel_and_failed_cli_leave_no_result(tmp_path, cli_and_worker):
    executable, worker, _ = cli_and_worker
    work, destination, stage = _prepare(tmp_path, executable, worker)
    frames = work / "frames"
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    front, back = _frames()
    first, second = frames / "00000001.tif", frames / "00000002.tif"
    _tiff(first, front, profile)
    worker("fuse", work, stage, executable, 2, expected=3)
    assert not list(stage.iterdir())

    _tiff(second, back, profile, compression="deflate")
    with tifffile.TiffFile(second) as tiff:
        offset, *_ = tiff.pages[0].dataoffsets
    with second.open("r+b") as stream:
        stream.seek(offset)
        stream.write(b"\x00\x00")
    failed = worker("fuse", work, stage, executable, 2, expected=5)
    assert b"The OpenFocus CLI exited with code" in failed.stderr
    assert not list(stage.iterdir())

    worker("cancel", work)
    worker("fuse", work, stage, executable, 2, expected=6)
    worker("cleanup", work, stage)
    assert not work.exists()
    assert not list(destination.iterdir())
