"""End-to-end tests for the standalone pure-C++17 openfocus-native CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import pytest
import tifffile

from constants import APP_VERSION
from fusion_methods.openfocus_a import openfocus_a_impl
from fusion_methods.openfocus_bc import openfocus_b_impl, openfocus_c_impl
from utils.image_utils import quantize_fuse_output


ROOT = Path(__file__).resolve().parents[1]
CMAKE_TEXT = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
NATIVE_CLI_SOURCES = (
    "cpp/native_cli_main.cpp",
    "cpp/native_ecc_align.hpp",
    "cpp/native_ecc_align.cpp",
    "cpp/native_exposure.hpp",
    "cpp/native_exposure.cpp",
    "cpp/native_openfocus_align.hpp",
    "cpp/native_openfocus_align.cpp",
    "cpp/native_tiff_io.hpp",
    "cpp/native_tiff_io.cpp",
)


def _find_built_binary(build_dir: Path) -> Path:
    names = ("openfocus-native.exe", "openfocus-native")
    candidates = [
        *(build_dir / name for name in names),
        *(build_dir / "Release" / name for name in names),
        *(build_dir / "RelWithDebInfo" / name for name in names),
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"openfocus-native executable not found under {build_dir}")


def _make_synthetic_focus_stack(
    *,
    num_frames: int = 5,
    height: int = 128,
    width: int = 160,
    dtype: np.dtype = np.dtype(np.uint8),
) -> list[np.ndarray]:
    """Generate a deterministic RGB stack where each Z-slice is sharpest in its own band."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    scale = 255.0 if dtype == np.uint8 else 65535.0

    # Rich high-frequency RGB texture so all three channels carry distinct contrast.
    r_tex = 0.5 + 0.35 * np.sin(xx * 0.45) * np.cos(yy * 0.35) + 0.12 * np.cos((xx + yy) * 0.7)
    g_tex = 0.5 + 0.35 * np.cos(xx * 0.31 + 0.4) * np.sin(yy * 0.52) + 0.12 * np.sin((xx - yy) * 0.6)
    b_tex = 0.5 + 0.35 * np.sin(xx * 0.62 + 1.1) * np.sin(yy * 0.41 + 0.2) + 0.10 * np.cos(xx * 0.9)
    sharp = np.stack([r_tex, g_tex, b_tex], axis=-1)
    sharp = np.clip(sharp, 0.05, 0.95)

    # Smooth low-frequency base to represent out-of-focus blur cleanly without OpenCV dependency.
    base_r = 0.45 + 0.15 * (xx / max(1, width - 1))
    base_g = 0.50 + 0.12 * (yy / max(1, height - 1))
    base_b = 0.48 - 0.10 * (xx / max(1, width - 1))
    blurred = np.stack([base_r, base_g, base_b], axis=-1)

    frames: list[np.ndarray] = []
    centers = np.linspace(0.12 * width, 0.88 * width, num_frames, dtype=np.float32)
    sigma = max(10.0, width / (num_frames * 1.3))
    for cx in centers:
        focus_mask = np.exp(-0.5 * ((xx - cx) / sigma) ** 2)[:, :, None]
        blended = focus_mask * sharp + (1.0 - focus_mask) * blurred
        quantized = np.clip(np.rint(blended * scale), 0.0, scale).astype(dtype)
        frames.append(np.ascontiguousarray(quantized))
    return frames


def _run_python_reference(method: str, rgb_frames: list[np.ndarray], *, radius: int = 8, smoothing: float = 4.0) -> np.ndarray:
    """Run Python OpenFocus A/B/C reference path on RGB frames (converted to/from BGR)."""
    bgr_frames = [np.ascontiguousarray(frame[:, :, ::-1]) for frame in rgb_frames]
    is_16bit = rgb_frames[0].dtype == np.uint16
    if method == "a":
        raw = openfocus_a_impl(
            bgr_frames,
            kernel_size=2 * radius + 1,
            blend_smoothing=smoothing,
            thread_count=2,
            use_gpu=False,
        )
    elif method == "b":
        raw = openfocus_b_impl(
            bgr_frames,
            kernel_size=2 * radius + 1,
            depth_smoothing=smoothing * 0.24,
            feather=3,
            thread_count=2,
            use_gpu=False,
        )
    elif method == "c":
        raw = openfocus_c_impl(
            bgr_frames,
            blend_smoothing=smoothing * 0.6,
            thread_count=2,
            use_gpu=False,
        )
    else:
        raise ValueError(f"unexpected method {method!r}")

    quantized = quantize_fuse_output(raw, is_16bit)
    return np.ascontiguousarray(quantized[:, :, ::-1])


@pytest.fixture(scope="session")
def native_cli_binary():
    """Build standalone openfocus-native with OPENFOCUS_BUILD_PYTHON=OFF under .tmp/."""
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake is not available")

    tmp_root = ROOT / ".tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    build_dir = tmp_root / f"pytest-native-cli-build-{os.getpid()}"
    if build_dir.exists():
        shutil.rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir(parents=True, exist_ok=True)

    try:
        configure_cmd = [
            cmake,
            "-S", str(ROOT),
            "-B", str(build_dir),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DOPENFOCUS_BUILD_PYTHON=OFF",
            "-DOPENFOCUS_BUILD_NATIVE_CLI=ON",
        ]
        if shutil.which("ninja") is not None:
            configure_cmd.extend(["-G", "Ninja"])
        subprocess.run(configure_cmd, check=True, capture_output=True, text=True)

        build_cmd = [
            cmake,
            "--build", str(build_dir),
            "--target", "openfocus-native",
            "--config", "Release",
            "--parallel", str(max(1, os.cpu_count() or 2)),
        ]
        subprocess.run(build_cmd, check=True, capture_output=True, text=True)
        binary = _find_built_binary(build_dir)
        yield binary
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)


@pytest.mark.parametrize("source", NATIVE_CLI_SOURCES)
def test_native_cli_sources_are_pure_cpp17(source: str):
    text = (ROOT / source).read_text(encoding="utf-8", errors="replace")
    assert not re.search(r'#\s*include\s*[<"](?:nanobind|Python\.h|Qt|Q[A-Z]|opencv2)', text), (
        f"{source} must not include Python, nanobind, Qt, or OpenCV headers"
    )


def test_cmake_option_defaults_off_for_packaging_isolation():
    assert re.search(
        r'option\s*\(\s*OPENFOCUS_BUILD_NATIVE_CLI\s+"[^"]*"\s+OFF\s*\)',
        CMAKE_TEXT,
    ), "OPENFOCUS_BUILD_NATIVE_CLI must default to OFF so Python wheel packaging is unaffected"


def test_version_and_help(native_cli_binary: Path):
    ver = subprocess.run([str(native_cli_binary), "--version"], capture_output=True, text=True, check=False)
    assert ver.returncode == 0
    assert ver.stdout.strip() == f"openfocus-native {APP_VERSION}"

    hlp = subprocess.run([str(native_cli_binary), "--help"], capture_output=True, text=True, check=False)
    assert hlp.returncode == 0
    for token in (
        "devices", "info", "inspect", "doctor", "fuse", "--method", "--align", "openfocus",
        "--exposure", "--exposure-rgb", "--output", "--radius",
        "--smoothing", "--threads", "--benchmark",
    ):
        assert token in hlp.stdout

    if sys.platform.startswith("linux") and shutil.which("ldd"):
        ldd = subprocess.run(["ldd", str(native_cli_binary)], capture_output=True, text=True, check=True)
        lowered = ldd.stdout.lower()
        for forbidden in ("libpython", "libqt", "libopencv", "libtiff"):
            assert forbidden not in lowered, f"openfocus-native must not link {forbidden}:\n{ldd.stdout}"


def test_devices_command_human_and_json(native_cli_binary: Path):
    res_human = subprocess.run(
        [str(native_cli_binary), "devices"],
        capture_output=True, text=True, check=False,
    )
    assert res_human.returncode == 0, res_human.stderr
    assert "CPU:" in res_human.stdout
    assert "simd:" in res_human.stdout
    assert "OpenCL:" in res_human.stdout

    res_json = subprocess.run(
        [str(native_cli_binary), "devices", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert res_json.returncode == 0, res_json.stderr
    payload = json.loads(res_json.stdout)
    assert payload["version"] == APP_VERSION
    assert payload["cpu"]["simd"] in {"AVX-512", "AVX2", "NEON", "Scalar"}
    assert isinstance(payload["cpu"]["threads"], int) and payload["cpu"]["threads"] >= 1
    ocl = payload["opencl"]
    assert isinstance(ocl["available"], bool)
    assert isinstance(ocl["library_path"], str)
    assert isinstance(ocl["devices"], list)
    assert ocl["device_count"] == len(ocl["devices"])
    assert ocl["available"] == (ocl["device_count"] > 0)
    for idx, dev in enumerate(ocl["devices"]):
        assert dev["index"] == idx
        assert isinstance(dev["platform"], str)
        assert isinstance(dev["name"], str)
        assert isinstance(dev["vendor"], str)
        assert isinstance(dev["is_gpu"], bool)
        assert isinstance(dev["compute_units"], int)
        assert isinstance(dev["global_mem_bytes"], int)
        assert isinstance(dev["max_alloc_bytes"], int)
        assert isinstance(dev["has_fp64"], bool)
        assert isinstance(dev["unified_memory"], bool)

    res_help = subprocess.run(
        [str(native_cli_binary), "devices", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert res_help.returncode == 0
    assert "devices [--json]" in res_help.stdout

    res_bad_flag = subprocess.run(
        [str(native_cli_binary), "devices", "--unknown"],
        capture_output=True, text=True, check=False,
    )
    assert res_bad_flag.returncode == 2

    res_bad_pos = subprocess.run(
        [str(native_cli_binary), "devices", "extra_arg"],
        capture_output=True, text=True, check=False,
    )
    assert res_bad_pos.returncode == 2


def test_info_command_variants(native_cli_binary: Path, tmp_path: Path):
    rgb8 = np.zeros((32, 48, 3), dtype=np.uint8)
    rgb16 = np.zeros((40, 24, 3), dtype=np.uint16)
    gray8 = np.zeros((20, 20), dtype=np.uint8)

    p_u8 = tmp_path / "u8_uncomp.tif"
    p_u16_ms = tmp_path / "u16_multistrip_be.tif"
    p_pb = tmp_path / "u8_packbits.tif"
    p_gray = tmp_path / "gray8.tif"
    p_gray_tiled = tmp_path / "gray8_tiled.tif"

    tifffile.imwrite(p_u8, rgb8, photometric="rgb", compression=None)
    tifffile.imwrite(p_u16_ms, rgb16, photometric="rgb", compression=None, rowsperstrip=8, byteorder=">")
    tifffile.imwrite(p_pb, rgb8, photometric="rgb", compression="packbits", rowsperstrip=8)
    tifffile.imwrite(p_gray, gray8, photometric="minisblack", compression=None)
    tifffile.imwrite(p_gray_tiled, gray8, photometric="minisblack", tile=(16, 16))

    res_human = subprocess.run([str(native_cli_binary), "info", str(p_u8)], capture_output=True, text=True, check=False)
    assert res_human.returncode == 0
    assert "48 x 32" in res_human.stdout
    assert "8-bit" in res_human.stdout
    assert "streamable:     yes" in res_human.stdout

    res_json = subprocess.run(
        [str(native_cli_binary), "info", "--json",
         str(p_u8), str(p_u16_ms), str(p_pb), str(p_gray), str(p_gray_tiled)],
        capture_output=True, text=True, check=False,
    )
    assert res_json.returncode == 0
    records = json.loads(res_json.stdout)
    assert len(records) == 5

    assert records[0]["width"] == 48 and records[0]["height"] == 32
    assert records[0]["bits_per_sample"] == 8 and records[0]["channels"] == 3
    assert records[0]["compression"] == "none" and records[0]["streamable"] is True

    assert records[1]["width"] == 24 and records[1]["height"] == 40
    assert records[1]["bits_per_sample"] == 16 and records[1]["endian"] == "big"
    assert records[1]["strip_count"] == 5 and records[1]["streamable"] is True

    assert records[2]["compression"] == "packbits" and records[2]["strip_count"] == 4
    assert records[2]["streamable"] is True

    assert records[3]["channels"] == 1 and records[3]["photometric"] == "minisblack"
    assert records[3]["streamable"] is True
    assert records[4]["channels"] == 1 and records[4]["tiled"] is True
    assert records[4]["streamable"] is False
    assert "tiled TIFFs" in records[4]["streamable_reason"]


def test_inspect_command_json_and_human(native_cli_binary: Path, tmp_path: Path):
    stack = tmp_path / "stack"
    stack.mkdir()
    for idx in range(3):
        tifffile.imwrite(
            stack / f"frame_{idx:02d}.tif",
            np.full((32, 48, 3), idx * 40, dtype=np.uint8),
            photometric="rgb",
            compression=None,
        )

    res_json = subprocess.run(
        [str(native_cli_binary), "inspect", "--json", str(stack)],
        capture_output=True, text=True, check=False,
    )
    assert res_json.returncode == 0, res_json.stderr
    payload = json.loads(res_json.stdout)
    assert payload == {
        "schema": "openfocus-native/inspect/1",
        "ok": True,
        "input_kind": "folder",
        "inputs": [str(stack)],
        "file_count": 3,
        "frame_count": 3,
        "frame_order": "name",
        "width": 48,
        "height": 32,
        "uniform_size": True,
        "unique_sizes": [{"height": 32, "width": 48}],
        "dtype": "uint8",
        "dtypes": ["uint8"],
        "bit_depth": 8,
        "channels": [3],
        "has_alpha": False,
        "raw_file_count": 0,
        "multi_page_file_count": 0,
        "streamable_count": 3,
        "storage_estimate": None,
        "recommendation": {"method": "b", "align": "none", "notes": []},
    }

    res_human = subprocess.run(
        [str(native_cli_binary), "inspect", str(stack)],
        capture_output=True, text=True, check=False,
    )
    assert res_human.returncode == 0, res_human.stderr
    assert "folder (3 frames, 3 files)" in res_human.stdout
    assert "48x32 (uniform), 8-bit (uint8), channels=[3]" in res_human.stdout
    assert "header-only IFD0 scan; 3/3 streamable" in res_human.stdout


def test_inspect_command_mixed_explicit_alpha_and_multipage(
    native_cli_binary: Path, tmp_path: Path
):
    rgb8 = tmp_path / "a_rgb8.tif"
    rgb16 = tmp_path / "b_rgb16.tif"
    rgba = tmp_path / "c_rgba.tif"
    multi = tmp_path / "d_multi.tif"
    tifffile.imwrite(rgb8, np.zeros((32, 48, 3), dtype=np.uint8), photometric="rgb", compression=None)
    tifffile.imwrite(rgb16, np.zeros((40, 24, 3), dtype=np.uint16), photometric="rgb", compression=None)
    tifffile.imwrite(rgba, np.zeros((16, 16, 4), dtype=np.uint8), photometric="rgb", extrasamples=[2])
    with tifffile.TiffWriter(multi) as writer:
        writer.write(np.zeros((16, 16, 3), dtype=np.uint8), photometric="rgb")
        writer.write(np.zeros((16, 16, 3), dtype=np.uint8), photometric="rgb")

    res = subprocess.run(
        [str(native_cli_binary), "inspect", "--json", str(rgb8), str(rgb16), str(rgba), str(multi)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["schema"] == "openfocus-native/inspect/1"
    assert payload["input_kind"] == "files"
    assert payload["frame_order"] == "explicit"
    assert payload["file_count"] == 4 and payload["frame_count"] == 4
    assert payload["width"] == 48 and payload["height"] == 32
    assert payload["uniform_size"] is False
    assert payload["unique_sizes"] == [
        {"height": 16, "width": 16},
        {"height": 32, "width": 48},
        {"height": 40, "width": 24},
    ]
    assert payload["dtype"] == "uint8"
    assert payload["dtypes"] == ["uint16", "uint8"]
    assert payload["bit_depth"] == 8
    assert payload["channels"] == [3, 4]
    assert payload["has_alpha"] is True
    assert payload["multi_page_file_count"] == 1
    # RGBA is not streamable; the multi-page TIFF's IFD0 is streamable.
    assert payload["streamable_count"] == 3
    assert payload["storage_estimate"] is None
    assert len(payload["recommendation"]["notes"]) == 2


def test_inspect_and_doctor_errors_emit_json_envelopes(
    native_cli_binary: Path, tmp_path: Path
):
    missing = tmp_path / "missing.tif"
    corrupt = tmp_path / "corrupt.tif"
    corrupt.write_bytes(b"not a tiff file at all")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    res_missing = subprocess.run(
        [str(native_cli_binary), "inspect", "--json", str(missing)],
        capture_output=True, text=True, check=False,
    )
    assert res_missing.returncode == 1
    payload = json.loads(res_missing.stdout)
    assert payload["schema"] == "openfocus/error/1"
    assert payload["ok"] is False and payload["exit_code"] == 1
    assert payload["command"] == "inspect"
    assert payload["error"]["code"] == "processing_error"

    res_corrupt = subprocess.run(
        [str(native_cli_binary), "inspect", "--json", str(corrupt)],
        capture_output=True, text=True, check=False,
    )
    assert res_corrupt.returncode == 1
    assert json.loads(res_corrupt.stdout)["error"]["code"] == "processing_error"

    res_empty_dir = subprocess.run(
        [str(native_cli_binary), "inspect", "--json", str(empty_dir)],
        capture_output=True, text=True, check=False,
    )
    assert res_empty_dir.returncode == 1
    assert json.loads(res_empty_dir.stdout)["ok"] is False

    res_no_input = subprocess.run(
        [str(native_cli_binary), "inspect", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert res_no_input.returncode == 2
    payload = json.loads(res_no_input.stdout)
    assert payload["exit_code"] == 2 and payload["error"]["code"] == "usage_error"

    res_bad_flag = subprocess.run(
        [str(native_cli_binary), "inspect", "--json", "--bogus", str(corrupt)],
        capture_output=True, text=True, check=False,
    )
    assert res_bad_flag.returncode == 2
    assert json.loads(res_bad_flag.stdout)["error"]["code"] == "usage_error"

    res_doctor_bad = subprocess.run(
        [str(native_cli_binary), "doctor", "--json", "--bogus"],
        capture_output=True, text=True, check=False,
    )
    assert res_doctor_bad.returncode == 2
    payload = json.loads(res_doctor_bad.stdout)
    assert payload["command"] == "doctor"
    assert payload["error"]["code"] == "usage_error"

    res_doctor_pos = subprocess.run(
        [str(native_cli_binary), "doctor", "extra"],
        capture_output=True, text=True, check=False,
    )
    assert res_doctor_pos.returncode == 2
    assert "error:" in res_doctor_pos.stderr


def test_doctor_command_human_and_json(native_cli_binary: Path):
    res_human = subprocess.run(
        [str(native_cli_binary), "doctor"],
        capture_output=True, text=True, check=False,
    )
    assert res_human.returncode == 0, res_human.stderr
    assert f"OpenFocus {APP_VERSION}" in res_human.stdout
    assert "Native C++17 kernels: built-in" in res_human.stdout
    assert "OpenCL GPU:" in res_human.stdout
    assert "Python dependencies: none" in res_human.stdout

    res_json = subprocess.run(
        [str(native_cli_binary), "doctor", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert res_json.returncode == 0, res_json.stderr
    payload = json.loads(res_json.stdout)
    assert payload["schema"] == "openfocus-native/doctor/1"
    assert payload["ok"] is True
    assert payload["version"] == APP_VERSION
    assert payload["platform"] in {"windows", "linux", "macos", "unknown"}
    assert payload["machine"] in {"x86_64", "arm64", "unknown"}
    assert isinstance(payload["cpu_count"], int) and payload["cpu_count"] >= 1
    assert payload["cpu"]["simd"] in {"AVX-512", "AVX2", "NEON", "Scalar"}
    assert isinstance(payload["cpu"]["threads"], int) and payload["cpu"]["threads"] >= 1
    assert payload["native_extension"] == {
        "available": True,
        "simd": payload["cpu"]["simd"],
    }
    ram = payload["ram"]
    if ram:
        assert isinstance(ram["total_mb"], int) and ram["total_mb"] > 0
        assert isinstance(ram["available_mb"], int) and ram["available_mb"] >= 0
        assert 0.0 <= ram["percent_used"] <= 100.0
    ocl = payload["opencl"]
    assert isinstance(ocl["available"], bool)
    assert isinstance(ocl["device_count"], int) and ocl["device_count"] >= len(ocl["gpu_devices"])
    assert ocl["available"] == (ocl["device_count"] > 0)
    for dev in ocl["gpu_devices"]:
        assert isinstance(dev["platform"], str)
        assert isinstance(dev["name"], str)
        assert isinstance(dev["vram_mb"], int) and dev["vram_mb"] >= 0

    res_help = subprocess.run(
        [str(native_cli_binary), "doctor", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert res_help.returncode == 0
    assert "doctor [--json]" in res_help.stdout

    res_inspect_help = subprocess.run(
        [str(native_cli_binary), "inspect", "--help"],
        capture_output=True, text=True, check=False,
    )
    assert res_inspect_help.returncode == 0
    assert "inspect [--json]" in res_inspect_help.stdout


def _logical_cpu_count() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 0


@pytest.mark.parametrize("method", ("a", "b", "c"))
def test_default_threads_capped_and_explicit_override_preserved(
    native_cli_binary: Path, tmp_path: Path, method: str
):
    frames = _make_synthetic_focus_stack(num_frames=4, height=96, width=128, dtype=np.dtype(np.uint8))
    frame_paths: list[Path] = []
    for idx, img in enumerate(frames):
        path = tmp_path / f"frame_{idx}.tif"
        tifffile.imwrite(path, img, photometric="rgb", compression=None)
        frame_paths.append(path)

    devices = subprocess.run(
        [str(native_cli_binary), "devices", "--json"],
        capture_output=True, text=True, check=False,
    )
    assert devices.returncode == 0, devices.stderr
    auto_pool_threads = json.loads(devices.stdout)["cpu"]["threads"]
    assert 1 <= auto_pool_threads <= 32
    expected_auto = min(auto_pool_threads, 16) if method == "b" else auto_pool_threads

    results: dict[str, tuple[dict, Path]] = {}
    for label, extra_args in (
        ("default", []),
        ("zero", ["--threads", "0"]),
        ("explicit_high", ["--threads", "97"]),
        ("explicit_low", ["--threads", "2"]),
    ):
        out_path = tmp_path / f"fused_{method}_{label}.tif"
        res = subprocess.run(
            [
                str(native_cli_binary), "fuse", "--method", method,
                *extra_args, "--json", "--output", str(out_path),
                *(str(p) for p in frame_paths),
            ],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        results[label] = (json.loads(res.stdout), out_path)

    assert results["default"][0]["threads"] == expected_auto
    assert results["zero"][0]["threads"] == expected_auto
    assert results["explicit_high"][0]["threads"] == 97
    assert results["explicit_low"][0]["threads"] == 2

    default_pixels = tifffile.imread(results["default"][1])
    for label in ("zero", "explicit_high", "explicit_low"):
        np.testing.assert_array_equal(default_pixels, tifffile.imread(results[label][1]))


@pytest.mark.skipif(_logical_cpu_count() <= 32, reason="requires more than 32 logical CPUs")
def test_method_c_large_frame_uncaps_automatic_threads(
    native_cli_binary: Path, tmp_path: Path
):
    # Two 12.3 MP frames sit just above the 4K-class automatic C cap threshold.
    frames = [np.zeros((1600, 7680, 3), dtype=np.uint8) for _ in range(2)]
    frame_paths: list[Path] = []
    for idx, img in enumerate(frames):
        path = tmp_path / f"large_c_{idx}.tif"
        tifffile.imwrite(path, img, photometric="rgb", compression=None)
        frame_paths.append(path)

    auto_out = tmp_path / "large_c_auto.tif"
    explicit_out = tmp_path / "large_c_explicit.tif"
    auto = subprocess.run(
        [
            str(native_cli_binary), "fuse", "--method", "c", "--threads", "0",
            "--json", "--output", str(auto_out), *(str(p) for p in frame_paths),
        ],
        capture_output=True, text=True, check=False,
    )
    assert auto.returncode == 0, auto.stderr
    explicit = subprocess.run(
        [
            str(native_cli_binary), "fuse", "--method", "c", "--threads", "32",
            "--json", "--output", str(explicit_out), *(str(p) for p in frame_paths),
        ],
        capture_output=True, text=True, check=False,
    )
    assert explicit.returncode == 0, explicit.stderr
    auto_threads = json.loads(auto.stdout)["threads"]
    assert auto_threads > 32
    assert auto_threads <= _logical_cpu_count()
    assert json.loads(explicit.stdout)["threads"] == 32
    np.testing.assert_array_equal(tifffile.imread(auto_out), tifffile.imread(explicit_out))


def test_error_handling(native_cli_binary: Path, tmp_path: Path):
    # Unknown subcommand -> usage error (2)
    r = subprocess.run([str(native_cli_binary), "bogus"], capture_output=True, text=True, check=False)
    assert r.returncode == 2

    # Missing output -> usage error (2)
    f1 = tmp_path / "f1.tif"
    f2 = tmp_path / "f2.tif"
    f_mismatch = tmp_path / "f_mismatch.tif"
    f_u16 = tmp_path / "f_u16.tif"
    f_corrupt = tmp_path / "corrupt.tif"
    tifffile.imwrite(f1, np.zeros((32, 32, 3), dtype=np.uint8), photometric="rgb")
    tifffile.imwrite(f2, np.zeros((32, 32, 3), dtype=np.uint8), photometric="rgb")
    tifffile.imwrite(f_mismatch, np.zeros((32, 40, 3), dtype=np.uint8), photometric="rgb")
    tifffile.imwrite(f_u16, np.zeros((32, 32, 3), dtype=np.uint16), photometric="rgb")
    f_corrupt.write_bytes(b"not a tiff file at all")

    r = subprocess.run([str(native_cli_binary), "fuse", "--method", "a", str(f1), str(f2)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 2

    # Invalid method -> usage error (2)
    r = subprocess.run([str(native_cli_binary), "fuse", "--method", "z", "-o", str(tmp_path / "o.tif"), str(f1), str(f2)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 2

    # Invalid align -> usage error (2)
    r = subprocess.run([str(native_cli_binary), "fuse", "--method", "b", "--align", "bogus",
                        "-o", str(tmp_path / "o.tif"), str(f1), str(f2)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 2

    # Fewer than 2 frames -> usage error (2)
    r = subprocess.run([str(native_cli_binary), "fuse", "--method", "a", "-o", str(tmp_path / "o.tif"), str(f1)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 2

    # Missing file -> processing error (1)
    r = subprocess.run([str(native_cli_binary), "fuse", "--method", "a", "-o", str(tmp_path / "o.tif"),
                        str(f1), str(tmp_path / "does_not_exist.tif")],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 1
    assert "not found" in r.stderr.lower()

    # Corrupt file -> processing error (1)
    r = subprocess.run([str(native_cli_binary), "info", str(f_corrupt)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 1

    # Mismatched dimensions -> processing error (1)
    r = subprocess.run([str(native_cli_binary), "fuse", "--method", "b", "-o", str(tmp_path / "o.tif"),
                        str(f1), str(f_mismatch)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 1
    assert "does not match" in r.stderr.lower()

    # Mismatched bit depths -> processing error (1)
    r = subprocess.run([str(native_cli_binary), "fuse", "--method", "c", "-o", str(tmp_path / "o.tif"),
                        str(f1), str(f_u16)],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 1
    assert "does not match" in r.stderr.lower()


@pytest.mark.parametrize("method", ("a", "b", "c"))
@pytest.mark.parametrize("dtype", (np.uint8, np.uint16), ids=("u8", "u16"))
def test_fuse_parity_with_python_reference(native_cli_binary: Path, tmp_path: Path, method: str, dtype):
    frames = _make_synthetic_focus_stack(num_frames=5, height=128, width=160, dtype=np.dtype(dtype))
    frame_paths: list[Path] = []
    for idx, img in enumerate(frames):
        path = tmp_path / f"frame_{idx:02d}.tif"
        # Exercise single-strip, multi-strip, and PackBits inputs in the same stack.
        if idx == 1:
            tifffile.imwrite(path, img, photometric="rgb", compression=None, rowsperstrip=32)
        elif idx == 2:
            tifffile.imwrite(path, img, photometric="rgb", compression="packbits", rowsperstrip=32)
        elif idx == 3 and dtype == np.uint16:
            tifffile.imwrite(path, img, photometric="rgb", compression=None, byteorder=">")
        else:
            tifffile.imwrite(path, img, photometric="rgb", compression=None)
        frame_paths.append(path)

    out_path = tmp_path / f"fused_{method}_{np.dtype(dtype).name}.tif"
    cmd = [
        str(native_cli_binary),
        "fuse",
        "--method", method,
        "--radius", "8",
        "--smoothing", "4",
        "--threads", "2",
        "--benchmark",
        "--json",
        "--output", str(out_path),
        *(str(p) for p in frame_paths),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr: {res.stderr}"
    payload = json.loads(res.stdout)
    assert payload["status"] == "ok"
    assert payload["method"] == f"openfocus_{method}"
    assert payload["frames"] == len(frames)
    assert payload["width"] == 160 and payload["height"] == 128
    assert payload["bits_per_sample"] == (8 if dtype == np.uint8 else 16)
    assert payload["benchmark"]["total_ms"] >= 0.0
    assert out_path.is_file()
    # Atomic write must not leave any sibling temp files behind.
    assert not list(tmp_path.glob(".*.tmp.*"))

    native_out = tifffile.imread(out_path)
    assert native_out.shape == (128, 160, 3)
    assert native_out.dtype == np.dtype(dtype)

    ref_out = _run_python_reference(method, frames, radius=8, smoothing=4.0)
    assert ref_out.shape == native_out.shape
    assert ref_out.dtype == native_out.dtype

    abs_diff = np.abs(native_out.astype(np.int64) - ref_out.astype(np.int64))
    max_diff = int(abs_diff.max())
    mean_diff = float(abs_diff.mean())
    print(
        f"[parity] method={method} dtype={np.dtype(dtype).name}: "
        f"max_abs_diff={max_diff}, mean_abs_diff={mean_diff:.6f}, "
        f"fuse_ms={payload['benchmark']['fuse_ms']:.2f}"
    )

    if dtype == np.uint8:
        assert max_diff <= 1, f"u8 method={method}: max_diff={max_diff}, mean_diff={mean_diff}"
        assert mean_diff <= 0.05
    else:
        # 16-bit full scale is 65535; RGB vs BGR float32 addition order differs at most ~1-2 LSB.
        assert max_diff <= 4, f"u16 method={method}: max_diff={max_diff}, mean_diff={mean_diff}"
        assert mean_diff <= 0.25


@pytest.mark.parametrize("dtype", (np.uint8, np.uint16), ids=("u8", "u16"))
def test_fuse_png_output_parity_with_tiff(native_cli_binary: Path, tmp_path: Path, dtype):
    import cv2

    frames = _make_synthetic_focus_stack(num_frames=3, height=64, width=80, dtype=np.dtype(dtype))
    frame_paths = []
    for idx, img in enumerate(frames):
        path = tmp_path / f"png_frame_{idx:02d}.tif"
        tifffile.imwrite(path, img, photometric="rgb", compression=None)
        frame_paths.append(path)

    out_tif = tmp_path / f"fused_{np.dtype(dtype).name}.tif"
    out_png = tmp_path / f"fused_{np.dtype(dtype).name}.png"
    for out_path, expected_format in ((out_tif, "tiff"), (out_png, "png")):
        res = subprocess.run(
            [
                str(native_cli_binary), "fuse", "--method", "b",
                "--threads", "2", "--json", "--output", str(out_path),
                *(str(p) for p in frame_paths),
            ],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"stderr: {res.stderr}"
        payload = json.loads(res.stdout)
        assert payload["format"] == expected_format
        assert payload["width"] == 80 and payload["height"] == 64
        assert payload["bits_per_sample"] == (8 if dtype == np.uint8 else 16)
        assert not list(tmp_path.glob(".*.tmp.*"))

    tif_pixels = tifffile.imread(out_tif)
    assert out_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    png_bgr = cv2.imread(str(out_png), cv2.IMREAD_UNCHANGED)
    assert png_bgr is not None
    png_pixels = png_bgr[:, :, ::-1]
    assert png_pixels.dtype == np.dtype(dtype)
    assert png_pixels.shape == tif_pixels.shape
    np.testing.assert_array_equal(png_pixels, tif_pixels)


def test_fuse_explicit_format_selection_and_rejection(native_cli_binary: Path, tmp_path: Path):
    import cv2

    frames = _make_synthetic_focus_stack(num_frames=2, height=32, width=48, dtype=np.dtype(np.uint8))
    frame_paths = []
    for idx, img in enumerate(frames):
        path = tmp_path / f"fmt_frame_{idx}.tif"
        tifffile.imwrite(path, img, photometric="rgb", compression=None)
        frame_paths.append(path)
    inputs = [str(p) for p in frame_paths]

    inferred_png = tmp_path / "inferred.png"
    explicit_png = tmp_path / "explicit.dat"
    inferred_tif = tmp_path / "inferred.tif"
    for out_path, extra_args, expected_format in (
        (inferred_png, [], "png"),
        (explicit_png, ["--format", "PNG"], "png"),
        (inferred_tif, ["--format", "tif"], "tiff"),
    ):
        res = subprocess.run(
            [
                str(native_cli_binary), "fuse", "--method", "b", *extra_args,
                "--threads", "2", "--json", "--output", str(out_path), *inputs,
            ],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        assert json.loads(res.stdout)["format"] == expected_format

    assert explicit_png.read_bytes() == inferred_png.read_bytes()
    np.testing.assert_array_equal(
        cv2.imread(str(explicit_png), cv2.IMREAD_UNCHANGED),
        cv2.imread(str(inferred_png), cv2.IMREAD_UNCHANGED),
    )
    np.testing.assert_array_equal(
        tifffile.imread(inferred_tif),
        cv2.imread(str(inferred_png), cv2.IMREAD_UNCHANGED)[:, :, ::-1],
    )

    for args, needle in (
        (["--format", "jpg", "-o", str(tmp_path / "bad.png")], "unsupported output format"),
        (["-o", str(tmp_path / "bad.jpg")], "unsupported output extension"),
    ):
        res = subprocess.run(
            [str(native_cli_binary), "fuse", "--method", "b", *args, *inputs],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 2
        assert needle in res.stderr.lower()
        assert "png" in res.stderr.lower() and "tif" in res.stderr.lower()
    assert not list(tmp_path.glob("bad.*"))
    assert not list(tmp_path.glob(".*.tmp.*"))


def test_cold_start_latency_vs_python_cli(native_cli_binary: Path):
    def _measure(cmd: list[str], runs: int) -> float:
        samples = []
        for _ in range(runs):
            t0 = time.perf_counter()
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            assert res.returncode == 0, f"{cmd} failed: {res.stderr}"
            samples.append(dt_ms)
        return statistics.median(samples)

    native_ms = _measure([str(native_cli_binary), "--help"], runs=5)
    python_ms = _measure([sys.executable, "-m", "core.cli", "--help"], runs=3)
    speedup = python_ms / max(native_ms, 0.01)
    print(
        f"[cold-start] openfocus-native --help={native_ms:.2f} ms vs "
        f"python -m core.cli --help={python_ms:.2f} ms ({speedup:.1f}x faster)"
    )
    assert native_ms < python_ms, (
        f"Expected openfocus-native ({native_ms:.2f} ms) to cold-start faster than Python CLI ({python_ms:.2f} ms)"
    )


def _make_shifted_focus_stack(
    *,
    shifts: list[tuple[int, int]],
    height: int = 160,
    width: int = 200,
    dtype: np.dtype = np.dtype(np.uint8),
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build unshifted ground-truth and translated RGB focus stacks with non-periodic features."""
    pad = max(max(abs(dx), abs(dy)) for dx, dy in shifts) + 4
    big_h, big_w = height + 2 * pad, width + 2 * pad
    yy, xx = np.mgrid[0:big_h, 0:big_w].astype(np.float32)
    scale = 255.0 if dtype == np.uint8 else 65535.0

    # Non-periodic scene: smooth radial/linear gradient + localized multi-scale spots & rings + fine texture.
    rng = np.random.default_rng(20260401)
    r_tex = 0.35 + 0.15 * (xx / big_w) + 0.12 * np.sin(xx * 0.23 + 0.002 * yy * yy) * np.cos(yy * 0.19)
    g_tex = 0.38 + 0.14 * (yy / big_h) + 0.12 * np.cos(xx * 0.17 - 0.0015 * xx * yy) * np.sin(yy * 0.27)
    b_tex = 0.42 - 0.12 * (xx / big_w) + 0.12 * np.sin((xx + 0.6 * yy) * 0.21)
    for _ in range(32):
        cx = float(rng.uniform(pad * 0.5, big_w - pad * 0.5))
        cy = float(rng.uniform(pad * 0.5, big_h - pad * 0.5))
        rad = float(rng.uniform(5.0, 18.0))
        amp = rng.uniform(-0.35, 0.35, size=3).astype(np.float32)
        blob = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (rad * rad)))
        r_tex += amp[0] * blob
        g_tex += amp[1] * blob
        b_tex += amp[2] * blob
    sharp = np.clip(np.stack([r_tex, g_tex, b_tex], axis=-1), 0.04, 0.96)

    # Realistic optical defocus: separable Gaussian blur of sharp scene (pure NumPy).
    kx = np.arange(-7, 8, dtype=np.float32)
    kern = np.exp(-0.5 * (kx / 3.5) ** 2)
    kern /= kern.sum()
    padded_x = np.pad(sharp, ((0, 0), (7, 7), (0, 0)), mode="reflect")
    blur_x = sum(kern[k] * padded_x[:, k : k + big_w, :] for k in range(len(kern)))
    padded_y = np.pad(blur_x, ((7, 7), (0, 0), (0, 0)), mode="reflect")
    blurred = sum(kern[k] * padded_y[k : k + big_h, :, :] for k in range(len(kern)))

    num_frames = len(shifts)
    centers = np.linspace(pad + 0.15 * width, pad + 0.85 * width, num_frames, dtype=np.float32)
    sigma = max(18.0, width / (num_frames * 0.95))

    unshifted: list[np.ndarray] = []
    shifted: list[np.ndarray] = []
    for cx, (dx, dy) in zip(centers, shifts):
        focus_mask = (0.25 + 0.75 * np.exp(-0.5 * ((xx - cx) / sigma) ** 2))[:, :, None]
        blended = focus_mask * sharp + (1.0 - focus_mask) * blurred
        full = np.clip(np.rint(blended * scale), 0.0, scale).astype(dtype)
        unshifted.append(np.ascontiguousarray(full[pad : pad + height, pad : pad + width]))
        shifted.append(np.ascontiguousarray(full[pad - dy : pad - dy + height, pad - dx : pad - dx + width]))
    return unshifted, shifted


def _interior_psnr_mse(actual: np.ndarray, reference: np.ndarray, margin: int = 12) -> tuple[float, float]:
    max_val = 255.0 if reference.dtype == np.uint8 else 65535.0
    a = actual[margin:-margin, margin:-margin].astype(np.float64)
    r = reference[margin:-margin, margin:-margin].astype(np.float64)
    mse = float(np.mean((a - r) ** 2))
    psnr = float("inf") if mse <= 1e-12 else float(10.0 * np.log10((max_val * max_val) / mse))
    return psnr, mse


@pytest.mark.parametrize("method", ("a", "b", "c"))
@pytest.mark.parametrize("dtype", (np.uint8, np.uint16), ids=("u8", "u16"))
def test_fuse_align_ecc_recovers_shifted_stack(native_cli_binary: Path, tmp_path: Path, method: str, dtype):
    shifts = [(-6, -4), (-3, 2), (0, 0), (4, -3), (6, 5)]
    unshifted, shifted = _make_shifted_focus_stack(shifts=shifts, height=160, width=200, dtype=np.dtype(dtype))

    gt_paths: list[Path] = []
    sh_paths: list[Path] = []
    for idx, (u_img, s_img) in enumerate(zip(unshifted, shifted)):
        pu = tmp_path / f"gt_{idx}.tif"
        ps = tmp_path / f"sh_{idx}.tif"
        tifffile.imwrite(pu, u_img, photometric="rgb", compression=None)
        tifffile.imwrite(ps, s_img, photometric="rgb", compression=None)
        gt_paths.append(pu)
        sh_paths.append(ps)

    out_gt = tmp_path / f"gt_{method}_{dtype.__name__}.tif"
    out_none = tmp_path / f"none_{method}_{dtype.__name__}.tif"
    out_ecc = tmp_path / f"ecc_{method}_{dtype.__name__}.tif"

    for out_p, align_flag, inputs in (
        (out_gt, "none", gt_paths),
        (out_none, "none", sh_paths),
        (out_ecc, "ecc", sh_paths),
    ):
        cmd = [
            str(native_cli_binary),
            "fuse",
            "--method", method,
            "--align", align_flag,
            "--threads", "2",
            "--benchmark",
            "--json",
            "--output", str(out_p),
            *(str(p) for p in inputs),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"align={align_flag} failed: {res.stderr}"
        payload = json.loads(res.stdout)
        assert payload["status"] == "ok"
        assert payload["align"] == align_flag
        assert payload["benchmark"]["align_ms"] >= 0.0
        if align_flag == "ecc":
            align_ms = payload["benchmark"]["align_ms"]

    gt_img = tifffile.imread(out_gt)
    none_img = tifffile.imread(out_none)
    ecc_img = tifffile.imread(out_ecc)

    psnr_none, mse_none = _interior_psnr_mse(none_img, gt_img, margin=24)
    psnr_ecc, mse_ecc = _interior_psnr_mse(ecc_img, gt_img, margin=24)
    print(
        f"[cli-ecc] method={method} dtype={dtype.__name__}: "
        f"none PSNR={psnr_none:.2f} dB (MSE={mse_none:.2f}) -> "
        f"ecc PSNR={psnr_ecc:.2f} dB (MSE={mse_ecc:.2f}), align_ms={align_ms:.2f}"
    )
    assert psnr_ecc >= 40.0, f"Expected sharp ECC recovery >= 40 dB, got {psnr_ecc:.2f} dB"
    assert psnr_ecc > psnr_none + 15.0, (
        f"Expected ECC ({psnr_ecc:.2f} dB) to beat unaligned ({psnr_none:.2f} dB) by > 15 dB"
    )
    assert mse_ecc < mse_none * 0.03


def _bilinear_sample_rgb(img: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> np.ndarray:
    h, w, _ = img.shape
    sx_c = np.clip(sx, 0.0, float(w - 1))
    sy_c = np.clip(sy, 0.0, float(h - 1))
    x0 = np.floor(sx_c).astype(np.int32)
    y0 = np.floor(sy_c).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (sx_c - x0)[:, :, None]
    fy = (sy_c - y0)[:, :, None]
    top = (1.0 - fx) * img[y0, x0] + fx * img[y0, x1]
    bot = (1.0 - fx) * img[y1, x0] + fx * img[y1, x1]
    return (1.0 - fy) * top + fy * bot


def _make_transformed_focus_stack(
    *,
    transforms: list[tuple[float, float, float, float]],
    exposure_scales: list[tuple[float, float, float]] | None = None,
    height: int = 180,
    width: int = 220,
    dtype: np.dtype = np.dtype(np.uint8),
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build ground-truth and transformed (dx, dy, rot_deg, mag) + exposure-drifted RGB stacks."""
    pad = 28
    big_h, big_w = height + 2 * pad, width + 2 * pad
    yy, xx = np.mgrid[0:big_h, 0:big_w].astype(np.float64)
    scale = 255.0 if dtype == np.uint8 else 65535.0

    rng = np.random.default_rng(20261222)
    r_tex = 0.36 + 0.08 * (xx / big_w) + 0.09 * np.sin(xx * 0.21 + 0.0018 * yy * yy) * np.cos(yy * 0.17)
    g_tex = 0.39 + 0.08 * (yy / big_h) + 0.09 * np.cos(xx * 0.16 - 0.0014 * xx * yy) * np.sin(yy * 0.24)
    b_tex = 0.41 - 0.07 * (xx / big_w) + 0.09 * np.sin((xx + 0.55 * yy) * 0.19)
    for _ in range(36):
        cx = float(rng.uniform(pad * 0.5, big_w - pad * 0.5))
        cy = float(rng.uniform(pad * 0.5, big_h - pad * 0.5))
        rad = float(rng.uniform(5.0, 18.0))
        amp = rng.uniform(-0.22, 0.22, size=3)
        blob = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (rad * rad)))
        r_tex += amp[0] * blob
        g_tex += amp[1] * blob
        b_tex += amp[2] * blob
    sharp = np.clip(np.stack([r_tex, g_tex, b_tex], axis=-1), 0.12, 0.74)

    kx = np.arange(-7, 8, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / 3.5) ** 2)
    kern /= kern.sum()
    padded_x = np.pad(sharp, ((0, 0), (7, 7), (0, 0)), mode="reflect")
    blur_x = sum(kern[k] * padded_x[:, k : k + big_w, :] for k in range(len(kern)))
    padded_y = np.pad(blur_x, ((7, 7), (0, 0), (0, 0)), mode="reflect")
    blurred = sum(kern[k] * padded_y[k : k + big_h, :, :] for k in range(len(kern)))

    num_frames = len(transforms)
    if exposure_scales is None:
        exposure_scales = [(1.0, 1.0, 1.0)] * num_frames
    centers = np.linspace(pad + 0.15 * width, pad + 0.85 * width, num_frames, dtype=np.float64)
    sigma = max(20.0, width / (num_frames * 0.90))

    oy, ox = np.mgrid[0:height, 0:width].astype(np.float64)
    rx = ox - (width - 1) * 0.5
    ry = oy - (height - 1) * 0.5
    cx_big = pad + (width - 1) * 0.5
    cy_big = pad + (height - 1) * 0.5

    gt_frames: list[np.ndarray] = []
    perturbed_frames: list[np.ndarray] = []
    for cx, (dx, dy, rot_deg, mag), rgb_gain in zip(centers, transforms, exposure_scales):
        focus_mask = (0.30 + 0.70 * np.exp(-0.5 * ((xx - cx) / sigma) ** 2))[:, :, None]
        blended = focus_mask * sharp + (1.0 - focus_mask) * blurred

        gt_crop = blended[pad : pad + height, pad : pad + width]
        gt_frames.append(np.ascontiguousarray(np.clip(np.rint(gt_crop * scale), 0.0, scale).astype(dtype)))

        if dx == 0.0 and dy == 0.0 and rot_deg == 0.0 and mag == 1.0:
            warped = gt_crop
        else:
            theta = np.deg2rad(rot_deg)
            ct = float(np.cos(theta))
            st = float(np.sin(theta))
            sx = cx_big + (ct * (rx - dx) + st * (ry - dy)) / mag
            sy = cy_big + (-st * (rx - dx) + ct * (ry - dy)) / mag
            warped = _bilinear_sample_rgb(blended, sx, sy)
        gain_arr = np.asarray(rgb_gain, dtype=np.float64)[None, None, :]
        drifted = warped * gain_arr
        perturbed_frames.append(np.ascontiguousarray(np.clip(np.rint(drifted * scale), 0.0, scale).astype(dtype)))
    return gt_frames, perturbed_frames


def test_fuse_directory_input_auto_sorts_tiff_files(native_cli_binary: Path, tmp_path: Path):
    frames = _make_synthetic_focus_stack(num_frames=5, height=96, width=128, dtype=np.dtype(np.uint8))
    stack_dir = tmp_path / "stack_dir"
    stack_dir.mkdir()

    # Non-zero-padded names + mixed .tif/.TIFF extensions test natural sorting.
    natural_names = ["frame_1.TIFF", "frame_2.tif", "frame_3.tif", "frame_9.tiff", "frame_10.tif"]
    written_paths: list[Path] = []
    # Write in shuffled order on disk so directory listing order differs from natural order.
    for idx in (4, 1, 0, 3, 2):
        p = stack_dir / natural_names[idx]
        tifffile.imwrite(p, frames[idx], photometric="rgb", compression=None)
    for name in natural_names:
        written_paths.append(stack_dir / name)

    # Non-TIFF files and dotfiles inside the directory must be ignored cleanly.
    (stack_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    tifffile.imwrite(stack_dir / ".hidden.tif", np.zeros((16, 16, 3), dtype=np.uint8), photometric="rgb")

    # info on directory returns naturally sorted records.
    info_res = subprocess.run(
        [str(native_cli_binary), "info", "--json", str(stack_dir)],
        capture_output=True, text=True, check=False,
    )
    assert info_res.returncode == 0, info_res.stderr
    info_records = json.loads(info_res.stdout)
    assert [Path(r["path"]).name for r in info_records] == natural_names

    # fuse with directory argument matches explicit naturally sorted file list bit-for-bit.
    out_dir = tmp_path / "fused_from_dir.tif"
    out_exp = tmp_path / "fused_explicit.tif"
    r_dir = subprocess.run(
        [str(native_cli_binary), "fuse", "--method", "b", "--threads", "2", "--json", "-o", str(out_dir), str(stack_dir)],
        capture_output=True, text=True, check=False,
    )
    assert r_dir.returncode == 0, r_dir.stderr
    payload = json.loads(r_dir.stdout)
    assert payload["frames"] == 5

    r_exp = subprocess.run(
        [
            str(native_cli_binary), "fuse", "--method", "b", "--threads", "2", "--json",
            "-o", str(out_exp), *(str(p) for p in written_paths),
        ],
        capture_output=True, text=True, check=False,
    )
    assert r_exp.returncode == 0, r_exp.stderr
    np.testing.assert_array_equal(tifffile.imread(out_dir), tifffile.imread(out_exp))

    # Empty directory -> processing error (1).
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    r_empty = subprocess.run(
        [str(native_cli_binary), "fuse", "-o", str(tmp_path / "x.tif"), str(empty_dir)],
        capture_output=True, text=True, check=False,
    )
    assert r_empty.returncode == 1
    assert "no .tif/.tiff" in r_empty.stderr.lower()

    # Single-frame directory -> usage error (2).
    one_dir = tmp_path / "one_dir"
    one_dir.mkdir()
    tifffile.imwrite(one_dir / "only.tif", frames[0], photometric="rgb", compression=None)
    r_one = subprocess.run(
        [str(native_cli_binary), "fuse", "-o", str(tmp_path / "x2.tif"), str(one_dir)],
        capture_output=True, text=True, check=False,
    )
    assert r_one.returncode == 2


@pytest.mark.parametrize("method", ("a", "b", "c"))
@pytest.mark.parametrize("dtype", (np.uint8, np.uint16), ids=("u8", "u16"))
def test_fuse_exposure_matching_recovers_drifted_stack(
    native_cli_binary: Path,
    tmp_path: Path,
    method: str,
    dtype,
):
    drifts = [(0.75, 0.75, 0.75), (0.88, 0.88, 0.88), (1.0, 1.0, 1.0), (1.12, 1.12, 1.12), (1.25, 1.25, 1.25)]
    identity = [(0.0, 0.0, 0.0, 1.0)] * len(drifts)
    gt_frames, drifted_frames = _make_transformed_focus_stack(
        transforms=identity, exposure_scales=drifts, height=128, width=160, dtype=np.dtype(dtype)
    )

    gt_paths, dr_paths = [], []
    for idx, (g_img, d_img) in enumerate(zip(gt_frames, drifted_frames)):
        pg = tmp_path / f"exp_gt_{idx}.tif"
        pd = tmp_path / f"exp_dr_{idx}.tif"
        tifffile.imwrite(pg, g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pd, d_img, photometric="rgb", compression=None)
        gt_paths.append(pg)
        dr_paths.append(pd)

    out_gt = tmp_path / f"exp_gt_{method}_{dtype.__name__}.tif"
    out_none = tmp_path / f"exp_none_{method}_{dtype.__name__}.tif"
    out_exp = tmp_path / f"exp_on_{method}_{dtype.__name__}.tif"

    exp_ms = 0.0
    for out_p, extra_flags, inputs, expect_exp in (
        (out_gt, [], gt_paths, "none"),
        (out_none, [], dr_paths, "none"),
        (out_exp, ["--exposure"], dr_paths, "scalar"),
    ):
        cmd = [
            str(native_cli_binary), "fuse",
            "--method", method,
            *extra_flags,
            "--threads", "2",
            "--benchmark", "--json",
            "--output", str(out_p),
            *(str(p) for p in inputs),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"failed: {res.stderr}"
        payload = json.loads(res.stdout)
        assert payload["status"] == "ok"
        assert payload["exposure"] == expect_exp
        assert payload["benchmark"]["exposure_ms"] >= 0.0
        if extra_flags:
            exp_ms = payload["benchmark"]["exposure_ms"]

    gt_img = tifffile.imread(out_gt)
    none_img = tifffile.imread(out_none)
    exp_img = tifffile.imread(out_exp)

    psnr_none, mse_none = _interior_psnr_mse(none_img, gt_img, margin=8)
    psnr_exp, mse_exp = _interior_psnr_mse(exp_img, gt_img, margin=8)
    print(
        f"[cli-exposure] method={method} dtype={dtype.__name__}: "
        f"none PSNR={psnr_none:.2f} dB (MSE={mse_none:.2f}) -> "
        f"exposure PSNR={psnr_exp:.2f} dB (MSE={mse_exp:.2f}), exposure_ms={exp_ms:.2f}"
    )
    assert psnr_exp >= 42.0
    assert psnr_exp > psnr_none + 18.0
    assert mse_exp < mse_none * 0.02


def test_fuse_exposure_rgb_recovers_color_cast(native_cli_binary: Path, tmp_path: Path):
    rgb_drifts = [
        (0.78, 1.08, 1.22),
        (0.88, 1.04, 1.12),
        (1.00, 1.00, 1.00),
        (1.14, 0.96, 0.88),
        (1.24, 0.90, 0.76),
    ]
    identity = [(0.0, 0.0, 0.0, 1.0)] * len(rgb_drifts)
    gt_frames, drifted_frames = _make_transformed_focus_stack(
        transforms=identity, exposure_scales=rgb_drifts, height=128, width=160, dtype=np.dtype(np.uint8)
    )
    gt_paths, dr_paths = [], []
    for idx, (g_img, d_img) in enumerate(zip(gt_frames, drifted_frames)):
        pg = tmp_path / f"rgb_gt_{idx}.tif"
        pd = tmp_path / f"rgb_dr_{idx}.tif"
        tifffile.imwrite(pg, g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pd, d_img, photometric="rgb", compression=None)
        gt_paths.append(pg)
        dr_paths.append(pd)

    out_gt = tmp_path / "rgb_gt.tif"
    out_scalar = tmp_path / "rgb_scalar.tif"
    out_rgb = tmp_path / "rgb_matched.tif"

    for out_p, extra_flags, inputs, expect_exp in (
        (out_gt, [], gt_paths, "none"),
        (out_scalar, ["--exposure"], dr_paths, "scalar"),
        (out_rgb, ["--exposure-rgb"], dr_paths, "rgb"),
    ):
        res = subprocess.run(
            [
                str(native_cli_binary), "fuse", "--method", "b", *extra_flags,
                "--threads", "2", "--json", "--output", str(out_p), *(str(p) for p in inputs),
            ],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        assert json.loads(res.stdout)["exposure"] == expect_exp

    gt_img = tifffile.imread(out_gt)
    scalar_img = tifffile.imread(out_scalar)
    rgb_img = tifffile.imread(out_rgb)
    psnr_scalar, mse_scalar = _interior_psnr_mse(scalar_img, gt_img, margin=8)
    psnr_rgb, mse_rgb = _interior_psnr_mse(rgb_img, gt_img, margin=8)
    assert psnr_rgb >= 42.0
    assert psnr_rgb > psnr_scalar + 12.0
    assert mse_rgb < mse_scalar * 0.05


@pytest.mark.parametrize("method", ("a", "b", "c"))
@pytest.mark.parametrize("dtype", (np.uint8, np.uint16), ids=("u8", "u16"))
def test_fuse_align_openfocus_recovers_transformed_stack(
    native_cli_binary: Path,
    tmp_path: Path,
    method: str,
    dtype,
):
    transforms = [
        (-5.0, -3.5, -2.0, 0.980),
        (-2.5, 1.5, -1.0, 0.990),
        (0.0, 0.0, 0.0, 1.000),
        (3.0, -2.0, 1.2, 1.010),
        (5.5, 3.5, 2.2, 1.020),
    ]
    gt_frames, perturbed_frames = _make_transformed_focus_stack(
        transforms=transforms, height=180, width=220, dtype=np.dtype(dtype)
    )

    gt_paths, pt_paths = [], []
    for idx, (g_img, p_img) in enumerate(zip(gt_frames, perturbed_frames)):
        pg = tmp_path / f"of_gt_{idx}.tif"
        pp = tmp_path / f"of_pt_{idx}.tif"
        tifffile.imwrite(pg, g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pp, p_img, photometric="rgb", compression=None)
        gt_paths.append(pg)
        pt_paths.append(pp)

    out_gt = tmp_path / f"of_gt_{method}_{dtype.__name__}.tif"
    out_none = tmp_path / f"of_none_{method}_{dtype.__name__}.tif"
    out_of = tmp_path / f"of_aligned_{method}_{dtype.__name__}.tif"

    align_ms = 0.0
    for out_p, align_flag, inputs in (
        (out_gt, "none", gt_paths),
        (out_none, "none", pt_paths),
        (out_of, "openfocus", pt_paths),
    ):
        res = subprocess.run(
            [
                str(native_cli_binary), "fuse",
                "--method", method,
                "--align", align_flag,
                "--threads", "2",
                "--benchmark", "--json",
                "--output", str(out_p),
                *(str(p) for p in inputs),
            ],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, f"align={align_flag} failed: {res.stderr}"
        payload = json.loads(res.stdout)
        assert payload["status"] == "ok"
        assert payload["align"] == align_flag
        assert payload["benchmark"]["align_ms"] >= 0.0
        if align_flag == "openfocus":
            align_ms = payload["benchmark"]["align_ms"]

    gt_img = tifffile.imread(out_gt)
    none_img = tifffile.imread(out_none)
    of_img = tifffile.imread(out_of)

    psnr_none, mse_none = _interior_psnr_mse(none_img, gt_img, margin=28)
    psnr_of, mse_of = _interior_psnr_mse(of_img, gt_img, margin=28)
    print(
        f"[cli-openfocus] method={method} dtype={dtype.__name__}: "
        f"none PSNR={psnr_none:.2f} dB (MSE={mse_none:.2f}) -> "
        f"openfocus PSNR={psnr_of:.2f} dB (MSE={mse_of:.2f}), align_ms={align_ms:.2f}"
    )
    assert psnr_of >= 38.0, f"Expected sharp OpenFocusAlign recovery >= 38 dB, got {psnr_of:.2f} dB"
    assert psnr_of > psnr_none + 12.0
    assert mse_of < mse_none * 0.05


def test_fuse_directory_openfocus_align_and_exposure_combined(native_cli_binary: Path, tmp_path: Path):
    transforms = [
        (-4.5, -3.0, -1.8, 0.985),
        (-2.0, 1.5, -0.9, 0.992),
        (0.0, 0.0, 0.0, 1.000),
        (2.5, -1.5, 1.0, 1.008),
        (4.5, 3.0, 1.8, 1.015),
    ]
    drifts = [(0.75, 0.75, 0.75), (0.87, 0.87, 0.87), (1.0, 1.0, 1.0), (1.13, 1.13, 1.13), (1.25, 1.25, 1.25)]
    gt_frames, perturbed_frames = _make_transformed_focus_stack(
        transforms=transforms, exposure_scales=drifts, height=180, width=220, dtype=np.dtype(np.uint8)
    )

    gt_dir = tmp_path / "gt_dir"
    pt_dir = tmp_path / "pt_dir"
    gt_dir.mkdir()
    pt_dir.mkdir()
    for idx, (g_img, p_img) in enumerate(zip(gt_frames, perturbed_frames), start=1):
        tifffile.imwrite(gt_dir / f"slice_{idx}.tif", g_img, photometric="rgb", compression=None)
        tifffile.imwrite(pt_dir / f"slice_{idx}.tif", p_img, photometric="rgb", compression=None)

    out_gt = tmp_path / "comb_gt.tif"
    out_raw = tmp_path / "comb_raw.tif"
    out_fixed = tmp_path / "comb_fixed.tif"

    for out_p, flags, src_dir in (
        (out_gt, [], gt_dir),
        (out_raw, [], pt_dir),
        (out_fixed, ["--align", "openfocus", "--exposure"], pt_dir),
    ):
        res = subprocess.run(
            [
                str(native_cli_binary), "fuse", "--method", "b", *flags,
                "--threads", "2", "--benchmark", "--json", "--output", str(out_p), str(src_dir),
            ],
            capture_output=True, text=True, check=False,
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        assert payload["frames"] == 5
        if flags:
            assert payload["align"] == "openfocus"
            assert payload["exposure"] == "scalar"
            # Exposure means were collected in the single align pass, so exposure_ms is near-zero.
            assert payload["benchmark"]["exposure_ms"] < 50.0

    psnr_raw, mse_raw = _interior_psnr_mse(tifffile.imread(out_raw), tifffile.imread(out_gt), margin=28)
    psnr_fixed, mse_fixed = _interior_psnr_mse(tifffile.imread(out_fixed), tifffile.imread(out_gt), margin=28)
    assert psnr_fixed >= 38.0
    assert psnr_fixed > psnr_raw + 15.0
    assert mse_fixed < mse_raw * 0.03


def test_tiff_multipage_with_reduced_thumbnails_scan(native_cli_binary: Path, tmp_path: Path):
    multi = tmp_path / "multipage_thumbnails.tif"
    with tifffile.TiffWriter(multi) as writer:
        for idx in range(24):
            full = np.full((32, 48, 3), idx * 8, dtype=np.uint8)
            writer.write(full, photometric="rgb", compression=None, subfiletype=0)
            thumb = np.full((8, 12, 3), idx * 8, dtype=np.uint8)
            writer.write(thumb, photometric="rgb", compression=None, subfiletype=1)
    res = subprocess.run(
        [str(native_cli_binary), "info", "--json", str(multi)],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["width"] == 48 and payload["height"] == 32
    assert payload["multi_page"] is True
    assert payload["streamable"] is True


def test_fuse_miniswhite_grayscale_tiff(native_cli_binary: Path, tmp_path: Path):
    yy, xx = np.mgrid[0:32, 0:48]
    gray = ((yy * 3 + xx * 5) % 200).astype(np.uint8)
    paths = []
    for idx in range(3):
        path = tmp_path / f"miniswhite_{idx}.tif"
        tifffile.imwrite(path, gray, photometric="miniswhite", compression=None)
        paths.append(path)
    out = tmp_path / "miniswhite_out.tif"
    res = subprocess.run(
        [
            str(native_cli_binary), "fuse", "--method", "b", "--threads", "2",
            "--json", "--output", str(out), *(str(p) for p in paths),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    actual = tifffile.imread(out)
    expected_gray = (255 - gray).astype(np.uint8)
    expected = np.stack([expected_gray, expected_gray, expected_gray], axis=-1)
    assert actual.shape == expected.shape and actual.dtype == np.uint8
    assert int(np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16)))) <= 1


def _strip_tiff_extrasamples_tag(path: Path) -> None:
    import struct
    raw = bytearray(path.read_bytes())
    bo = "<" if raw[:2] == b"II" else ">"
    ifd_off = struct.unpack_from(f"{bo}I", raw, 4)[0]
    count = struct.unpack_from(f"{bo}H", raw, ifd_off)[0]
    entries = [raw[ifd_off + 2 + i * 12:ifd_off + 14 + i * 12] for i in range(count)]
    kept = [e for e in entries if struct.unpack_from(f"{bo}H", e, 0)[0] != 338]
    next_ifd = raw[ifd_off + 2 + count * 12:ifd_off + 6 + count * 12]
    struct.pack_into(f"{bo}H", raw, ifd_off, len(kept))
    pos = ifd_off + 2
    for e in kept:
        raw[pos:pos + 12] = e
        pos += 12
    raw[pos:pos + 4] = next_ifd
    path.write_bytes(raw)


def test_fuse_uncompressed_untagged_rgb64_tiff(native_cli_binary: Path, tmp_path: Path):
    yy, xx = np.mgrid[0:24, 0:32]
    base = np.stack([
        (yy * 7 + xx * 3) % 65536,
        (yy * 5 + xx * 11 + 17) % 65536,
        (yy * 13 + xx * 2 + 29) % 65536,
    ], axis=-1).astype(np.uint16)
    rgba = np.concatenate(
        [base, np.full((24, 32, 1), 65535, dtype=np.uint16)], axis=-1)
    paths = []
    for idx in range(2):
        path = tmp_path / f"rgb64_{idx}.tif"
        tifffile.imwrite(path, rgba, photometric="rgb", compression=None)
        _strip_tiff_extrasamples_tag(path)
        with tifffile.TiffFile(path) as tif:
            assert "ExtraSamples" not in tif.pages[0].tags
        paths.append(path)
    out = tmp_path / "rgb64_out.tif"
    res = subprocess.run(
        [
            str(native_cli_binary), "fuse", "--method", "b", "--threads", "2",
            "--json", "--output", str(out), *(str(p) for p in paths),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, res.stderr
    actual = tifffile.imread(out)
    assert actual.shape == base.shape and actual.dtype == np.uint16
    assert int(np.max(np.abs(actual.astype(np.int64) - base.astype(np.int64)))) <= 2
