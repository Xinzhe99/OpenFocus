"""Capture every OpenFocus surface to PNG for a visual audit: python tools/ui_audit.py [--theme dark|light|gray] [--out DIR]."""
import argparse
import gc
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import Qt, QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402
from utils.design_tokens import PALETTES  # noqa: E402


def _wait_for_gpu_probe(win, app, timeout_ms=15000):
    """Block (pumping events) until the status bar leaves its placeholder."""
    label = getattr(win, "lbl_status_gpu", None)
    if label is None:
        return
    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        if label.text().split(":", 1)[-1].strip() not in ("\u2026", "-", ""):
            return
        app.processEvents()
        time.sleep(0.05)


def _settle(app, ms=350):
    """Let Qt lay out and paint before grabbing."""
    from PyQt6.QtCore import QEventLoop
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()
    app.processEvents()


def _grab(widget, path):
    _settle(QApplication.instance())
    if not widget.grab().save(path):
        raise OSError(f"Could not save screenshot: {path}")
    print(f"  {os.path.basename(path)}  {widget.width()}x{widget.height()}")


args_theme, args_lang = ["dark"], [""]


def _main_window(app, windows, out_dir):
    import main as M
    import numpy as np
    from core.render_context import build_render_context

    win = M.OpenFocus()
    windows.append(win)
    if args_lang[0]:
        win.set_language(args_lang[0])
    win.resize(1500, 950)
    win.apply_theme(args_theme[0])
    win.resize(1500, 950)
    win.show()
    _settle(app)
    _grab(win, os.path.join(out_dir, "01_main_empty.png"))

    xx, yy = np.meshgrid(np.arange(900), np.arange(650))
    base = ((np.sin(xx / 9.0) * np.sin(yy / 7.0) + 1) * 110).astype(np.uint8)
    frame = np.ascontiguousarray(np.dstack([base, np.roll(base, 40, 1), 255 - base]))
    frames = [frame, np.roll(frame, 30, axis=0), np.roll(frame, 60, axis=1)]
    win.raw_images, win.base_images = frames, list(frames)
    win.image_filenames = [f"frame_{i:02d}.png" for i in range(len(frames))]
    win.stack_images = [None] * len(frames)
    win.transform_manager.reload_image_stack(initial_index=0)
    win.fusion_result = frame.copy()
    context = build_render_context(
        frames, win.fusion_result, filenames=win.image_filenames,
        source_indices=tuple(range(len(frames))), source_revision=getattr(win, "source_revision", 0),
        algorithm="ui_audit_fixture", parameters={"synthetic": True},
    )
    if context is None:
        raise RuntimeError("Could not build synthetic output context")
    win.output_manager.update_output_list_for_fusion("Synthetic output", context=context)
    if not win.output_manager.display_specific_fusion_result(win.fusion_result):
        raise RuntimeError("Could not display synthetic output")
    record = win.output_manager.record_for_row(win.output_list.currentRow())
    if record is None or record.context is None or len(record.context.frames) != len(frames):
        raise RuntimeError("Synthetic output has no complete source context")
    _wait_for_gpu_probe(win, app, timeout_ms=20000)
    _settle(app)
    _grab(win, os.path.join(out_dir, "02_main_loaded.png"))

    for act in win.menuBar().actions():
        if (menu := act.menu()) is None:
            continue
        menu.popup(win.mapToGlobal(win.rect().center()))
        _settle(app, 250)
        _grab(menu, os.path.join(out_dir, f"10_menu_{act.text().strip().replace('/', '_') or 'menu'}.png"))
        menu.close()

    win.set_wipe_mode(True)
    _settle(app)
    record, index = win._wipe_record(), win._wipe_left_index()
    left, right, widget = win._wipe_left_frame(), win._wipe_right_image(), win.wipe_widget
    if (record is None or record.context is None or len(record.context.frames) != len(frames)
            or not 0 <= index < len(frames) or left is None or left.image is None or not left.image.size
            or right is None or not right.size or not widget.has_images()
            or widget._left_pixmap.isNull() or widget._right_pixmap.isNull()):
        raise RuntimeError("Synthetic wipe requires a record and pixels on both sides")
    _grab(win, os.path.join(out_dir, "03_main_wipe.png"))
    win.set_wipe_mode(False)
    return win


def _dialogs(app, win, out_dir, made):
    from dialogs import about, batch, help as help_dlg, roi, scalebar, settings, welcome
    from dialogs.advanced_settings import AdvancedSettingsDialog

    specs = (
        ("environment", lambda: about.EnvironmentInfoDialog(win)),
        ("contact", lambda: about.ContactInfoDialog(win)),
        ("help_render", lambda: help_dlg.RenderMethodHelpDialog(win)),
        ("help_registration", lambda: help_dlg.RegistrationHelpDialog(win)),
        ("help_tile", lambda: help_dlg.TileHelpDialog(win)),
        ("roi", lambda: roi.ROIRenderOptionsDialog(3, win)),
        ("scalebar", lambda: scalebar.ScaleBarDialog(win)),
        ("welcome", lambda: welcome.WelcomeDialog(win)),
        ("settings_advanced", lambda: AdvancedSettingsDialog(win)),
        ("settings_thread", lambda: settings.ThreadSettingsDialog(win)),
        ("settings_ai_batch", lambda: settings.AIBatchSettingsDialog(win)),
        ("settings_downsample", lambda: settings.DownsampleDialog(win)),
        ("settings_duration", lambda: settings.DurationDialog(win)),
        ("batch", lambda: batch.BatchProcessingDialog(win)),
        ("folder_import", lambda: batch.FolderImportDialog(r"F:/Working/OpenFocus", win)),
    )
    for name, factory in specs:
        try:
            dlg = factory()
        except Exception as exc:
            print(f"  {name} skipped: {type(exc).__name__}: {exc}")
            continue
        made.append(dlg)
        dlg.show()
        _settle(app, 300)
        _grab(dlg, os.path.join(out_dir, f"20_dlg_{name}.png"))
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", default="dark", choices=PALETTES)
    ap.add_argument("--lang", default="", help="UI language code (en, de, ko, …)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out_dir = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "_ui_audit", args.theme + (f"_{args.lang}" if args.lang else ""),
    )
    os.makedirs(out_dir, exist_ok=True)
    from utils import settings_store
    if settings_store._settings_singleton is not None or QApplication.instance() is not None:
        raise RuntimeError("UI audit requires a fresh independent process")

    previous_env = {k: os.environ.get(k) for k in ("OPENFOCUS_DATA_DIR", "OPENFOCUS_LOG_DIR")}
    with tempfile.TemporaryDirectory(prefix="openfocus-ui-audit-") as root:
        os.environ["OPENFOCUS_DATA_DIR"] = root
        os.environ["OPENFOCUS_LOG_DIR"] = os.path.join(root, "logs")
        app = win = None
        windows, dialogs = [], []
        try:
            from PyQt6.QtCore import QSettings
            from core.frame_storage import configure_storage_directory
            import ui.styles as st

            s = QSettings(os.path.join(root, "settings.ini"), QSettings.Format.IniFormat)
            for k, v in (("usage/enabled", False), ("ui/first_run_done", "1"), ("ui/ask_load_scale", False),
                         ("updates/last_check_epoch", 9999999999), ("rendering/storage_directory", root)):
                s.setValue(k, v)
            s.sync()
            if s.status() != QSettings.Status.NoError:
                raise RuntimeError("Could not initialize private audit settings")
            del s
            configure_storage_directory(root)
            app = QApplication([])
            args_theme[0], args_lang[0] = args.theme, args.lang
            st.set_current_theme(args.theme)
            app.setStyleSheet(st.get_theme_style(args.theme))
            print(f"theme={args.theme} -> {out_dir}")
            win = _main_window(app, windows, out_dir)
            _dialogs(app, win, out_dir, dialogs)
            print("done")
        finally:
            if app is not None:
                for dlg in reversed(dialogs):
                    dlg.close()
                for w in windows:
                    w.close()
                while any(w.isVisible() for w in windows):
                    app.processEvents()
                    time.sleep(0.01)
                app.processEvents()
                dialogs.clear()
                windows.clear()
                from PyQt6.QtCore import QCoreApplication, QEvent
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                win = None
                gc.collect()
            from core.frame_storage import configure_storage_directory
            from utils.logging_setup import shutdown_logging
            configure_storage_directory(None)
            settings_store.reset_settings_singleton()
            shutdown_logging()
            for k, v in previous_env.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


if __name__ == "__main__":
    main()
