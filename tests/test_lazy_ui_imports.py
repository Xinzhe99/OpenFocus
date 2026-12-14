"""Startup import-budget guards for the lazy controller/UI/utility facades."""
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HEAVY_MODULES = ("numpy", "cv2", "scipy", "pillow_heif", "rawpy", "onnxruntime", "numba", "urllib.request")

# Modules whose import must stay free of the heavy scientific/network stack.
_LAZY_MODULES = (
    "controllers",
    "controllers.source_manager",
    "controllers.render_manager",
    "utils.image_utils",
    "utils.feature_telemetry",
)


def _probe(module: str, heavy: tuple = _HEAVY_MODULES) -> subprocess.CompletedProcess:
    code = (
        "import sys\n"
        f"__import__({module!r})\n"
        f"loaded = [name for name in {heavy!r} if name in sys.modules]\n"
        "assert not loaded, f'{module!r} pulled in heavy modules: {loaded}'\n"
    )
    return subprocess.run([sys.executable, "-c", code], cwd=str(_REPO_ROOT),
                          capture_output=True, text=True, timeout=180)


@pytest.mark.parametrize("module", _LAZY_MODULES)
def test_module_import_stays_free_of_heavy_dependencies(module):
    result = _probe(module)
    assert result.returncode == 0, result.stderr


def test_controllers_facade_resolves_managers_lazily():
    import controllers

    assert controllers.__all__ == [
        "SourceManager", "RenderManager", "ExportManager", "LabelManager",
        "OutputManager", "TransformManager", "BatchManager",
    ]
    for name in controllers.__all__:
        assert isinstance(getattr(controllers, name), type)
    assert set(controllers.__all__) <= set(dir(controllers))


def test_source_manager_lazy_frame_pixel_helpers():
    from controllers import source_manager
    from utils.frame_pixels import block_signals, window_unavailable

    assert source_manager._resolve_lazy("window_unavailable") is window_unavailable
    assert source_manager._resolve_lazy("block_signals") is block_signals
    assert source_manager._resolve_lazy("MESSAGE_BOX_STYLE")


def test_render_manager_ai_gate_stays_patchable(monkeypatch):
    from controllers import render_manager

    monkeypatch.setattr(render_manager, "is_ai_fusion_available", lambda: True)
    assert render_manager.is_ai_fusion_available() is True


def test_image_utils_cv2_to_pixmap_works(qapp):
    import numpy as np
    from utils.image_utils import cv2_to_pixmap

    pixmap = cv2_to_pixmap(np.zeros((4, 6, 3), dtype=np.uint8))
    assert pixmap is not None and not pixmap.isNull()


def test_image_loader_defers_pillow_heif_registration():
    result = _probe("core.image_loader", heavy=("pillow_heif",))
    assert result.returncode == 0, result.stderr

    from importlib.util import find_spec

    import core.image_loader as image_loader

    expected = find_spec("pillow_heif") is not None
    assert image_loader.HEIF_AVAILABLE is expected
    assert (".heic" in image_loader.ImageStackLoader.SUPPORTED_FORMATS) is expected


def test_heic_stack_loads_end_to_end(tmp_path):
    pillow_heif = pytest.importorskip("pillow_heif")
    import numpy as np
    from core.image_loader import ImageStackLoader

    pixels = np.full((32, 32, 3), 120, dtype=np.uint8)
    heif_path = tmp_path / "stack.heic"
    try:
        pillow_heif.from_bytes("RGB", (32, 32), pixels.tobytes()).save(str(heif_path))
    except Exception as exc:
        pytest.skip(f"HEIF encoder unavailable: {exc}")
    ok, msg, images, names = ImageStackLoader().load_from_filepaths([str(heif_path)])
    assert ok, msg
    assert names == ["stack.heic"] and images and images[0].shape == (32, 32, 3)