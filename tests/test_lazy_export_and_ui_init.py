"""Startup import-budget and smoke guards for the lazy export/UI/widget modules."""
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_HEAVY_MODULES = ("numpy", "cv2", "scipy", "PIL", "pillow_heif", "rawpy", "onnxruntime", "numba")

# Modules whose import must stay free of the heavy imaging/scientific stack.
_LAZY_MODULES = (
    "controllers.export_manager",
    "ui",
    "widgets",
    "widgets.source_list",
    "utils.frame_pixels",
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


def test_ui_facade_resolves_public_symbols():
    import ui
    from ui import image_panels, menus, right_panel

    assert ui.__all__ == [
        "create_source_panel", "create_result_panel", "setup_menus",
        "create_right_panel", "bind_right_panel",
    ]
    for name in ui.__all__:
        assert callable(getattr(ui, name)), name
    assert set(ui.__all__) <= set(dir(ui))
    assert ui.create_source_panel is image_panels.create_source_panel
    assert ui.create_result_panel is image_panels.create_result_panel
    assert ui.setup_menus is menus.setup_menus
    assert ui.create_right_panel is right_panel.create_right_panel
    assert ui.bind_right_panel is right_panel.bind_right_panel


def test_widgets_facade_resolves_public_symbols():
    import widgets
    from widgets import magnifier_label, output_list, update_banner

    assert widgets.__all__ == ["MagnifierLabel", "OutputListWidget", "UpdateBanner"]
    for name in widgets.__all__:
        assert isinstance(getattr(widgets, name), type), name
    assert set(widgets.__all__) <= set(dir(widgets))
    assert widgets.MagnifierLabel is magnifier_label.MagnifierLabel
    assert widgets.OutputListWidget is output_list.OutputListWidget
    assert widgets.UpdateBanner is update_banner.UpdateBanner


def test_export_manager_lazy_bindings_resolve_and_respect_patches(monkeypatch):
    from controllers import export_manager
    from core.source_frames import materialize_frames, resolve_frame
    from utils import _export_guards, scalebar

    manager = export_manager.ExportManager(object())
    assert manager.active_workers() == ()
    manager.cancel_active_exports()  # No workers: safe no-op.

    assert export_manager._resolve_lazy("resolve_frame") is resolve_frame
    assert export_manager._resolve_lazy("materialize_frames") is materialize_frames
    assert export_manager.scalebar is scalebar
    assert export_manager._export_guards is _export_guards

    sentinel = object()
    monkeypatch.setattr(export_manager, "resolve_frame", sentinel)
    assert export_manager._resolve_lazy("resolve_frame") is sentinel


def test_frame_pixels_helpers_run_with_deferred_numpy():
    from utils import frame_pixels

    class _SignalDouble:
        def __init__(self):
            self.state, self.calls = False, []

        def blockSignals(self, value):
            self.calls.append(value)
            old, self.state = self.state, value
            return old

    double = _SignalDouble()
    with frame_pixels.block_signals(double):
        pass
    assert double.calls == [True, False]
    assert frame_pixels.is_qobject_alive(None) is False
    assert frame_pixels.window_unavailable(None) is True
    frame_pixels.safe_disconnect(None)  # None signal: no-op.

    config = {"x_location": 10.0, "y_location": 20.0, "font_size": 10.0}
    mapped = frame_pixels.preview_label_config(config, (200, 100), (100, 50))
    assert mapped == {"x_location": 5.0, "y_location": 10.0, "font_size": 5.0}
    scaled = frame_pixels.preview_scale_config({"px_um": 2.0, "font_size": 10}, (200, 200), (100, 100))
    assert scaled["px_um"] == 4.0 and scaled["font_size"] == 5.0


def test_bounded_preview_worker_accepts_raw_arrays(qapp):
    import numpy as np

    from utils.frame_pixels import BoundedPreviewWorker

    pixels = np.zeros((4, 4, 3), np.uint8)
    worker = BoundedPreviewWorker(pixels, None, "raw-array")
    result, is_display = worker._available(lambda: False)
    assert result is pixels and is_display is False