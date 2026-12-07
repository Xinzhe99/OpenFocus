"""Check every shipped language UI for clipped strings in an isolated profile."""
import gc
import os
from pathlib import Path
import sys
import tempfile
import time

# Offscreen font metrics substitute another face (~2x wide); confirm candidate clips on desktop.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import QCoreApplication, QEvent, QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication, QCheckBox, QGroupBox, QLabel, QPushButton, QRadioButton  # noqa: E402


def _label_of(widget):
    """Label text for any of the audited widget types (GroupBox uses title(), not text())."""
    return widget.title() if isinstance(widget, QGroupBox) else widget.text()


def _available_text_width(widget):
    """Pixels actually available to the label's text inside contentsRect()."""
    width = widget.contentsRect().width()
    if isinstance(widget, (QCheckBox, QRadioButton)):
        style = widget.style()
        width -= (style.pixelMetric(style.PixelMetric.PM_IndicatorWidth, None, widget)
                  + style.pixelMetric(style.PixelMetric.PM_CheckBoxLabelSpacing, None, widget))
    return width


def clipped(root):
    bad = []
    for cls in (QPushButton, QCheckBox, QRadioButton, QGroupBox):
        for w in root.findChildren(cls):
            if not w.isVisible():
                continue
            text = _label_of(w)
            if not text or not isinstance(text, str) or text.endswith("\u2026"):
                continue
            if getattr(w, "toolTip", lambda: "")() and text.rstrip().endswith("\u2026"):
                continue
            avail, need = _available_text_width(w), w.fontMetrics().horizontalAdvance(text)
            if need > avail + 2:
                if not w.toolTip():
                    bad.append(f"{cls.__name__}:{text[:24]}:{avail}<{need}")
                elif need - avail > 80:
                    bad.append(f"{cls.__name__}(needs tooltip):{text[:22]}:{avail}<{need}")
    for w in root.findChildren(QLabel):
        if not w.isVisible() or w.wordWrap():
            continue
        text = w.text()
        if not text or "<" in text or len(text) < 6 or w.width() <= 40 or w.width() >= w.sizeHint().width():
            continue
        need = w.fontMetrics().horizontalAdvance(text)
        if need > w.width() + 2:
            bad.append(f"QLabel:{text[:24]}:{w.width()}<{need}")
    return bad


def _run_audit(lang, app):
    import ui.styles as styles
    styles.set_current_theme("dark")
    app.setStyleSheet(styles.get_theme_style("dark"))

    import main as app_main
    from dialogs import about, batch, help as help_dlg, roi, scalebar, settings, welcome
    from dialogs.advanced_settings import AdvancedSettingsDialog

    win = app_main.OpenFocus()
    win._force_quit = True
    win.resize(1500, 950)
    win.show()

    dialogs = [
        ("main", None),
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
        ("settings_ai", lambda: settings.AIBatchSettingsDialog(win)),
        ("settings_down", lambda: settings.DownsampleDialog(win)),
        ("settings_dur", lambda: settings.DurationDialog(win)),
        ("batch", lambda: batch.BatchProcessingDialog(win)),
        ("folder_import", lambda: batch.FolderImportDialog(os.getcwd(), win)),
    ]

    failure = None

    def run():
        nonlocal failure
        try:
            win.set_language(lang)
            app.processEvents()
            issues = []
            for name, factory in dialogs:
                if factory is None:
                    issues += [f"{name}|{b}" for b in clipped(win)]
                    continue
                dlg = factory()
                try:
                    dlg.show()
                    app.processEvents()
                    issues += [f"{name}|{b}" for b in clipped(dlg)]
                finally:
                    dlg.close()
                    dlg.deleteLater()
                    app.processEvents()
            print(f"### {lang}: {len(issues)} clipped")
            for item in issues[:15]:
                print("   ", item)
        except BaseException as exc:
            failure = exc
        finally:
            app.quit()

    QTimer.singleShot(400, run)
    app.exec()
    if failure is not None:
        raise failure


def _close_all(app):
    if app is None:
        return
    widgets = app.topLevelWidgets()
    for with_parent in (True, False):
        for widget in widgets:
            if widget.isWindow() and ((widget.parent() is not None) is with_parent):
                widget.close()
    while any(widget.isVisible() for widget in widgets):
        app.processEvents()
        time.sleep(0.01)
    for widget in widgets:
        widget.deleteLater()
    widgets.clear()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def main():
    from utils import settings_store
    if settings_store._settings_singleton is not None or QApplication.instance() is not None:
        raise RuntimeError("Language audit requires a fresh process; run it in a separate process")

    lang = sys.argv[1] if len(sys.argv) > 1 else "en"
    names = ("OPENFOCUS_DATA_DIR", "OPENFOCUS_LOG_DIR")
    previous = {name: os.environ.get(name) for name in names}
    try:
        with tempfile.TemporaryDirectory(prefix="openfocus-lang-audit-") as scratch:
            os.environ["OPENFOCUS_DATA_DIR"] = scratch
            os.environ["OPENFOCUS_LOG_DIR"] = str(Path(scratch) / "logs")
            Path(scratch, "settings.ini").write_text(
                "[usage]\nenabled=false\n[ui]\nfirst_run_done=1\nask_load_scale=false\n"
                "[updates]\nlast_check_epoch=9999999999\n[rendering]\nuse_gpu=false\nai_cpu_warning_dismissed=true\n",
                encoding="utf-8",
            )
            from core.frame_storage import configure_storage_directory
            app = None
            try:
                configure_storage_directory(scratch)
                app = QApplication([])
                app.setQuitOnLastWindowClosed(False)
                _run_audit(lang, app)
            finally:
                try:
                    _close_all(app)
                finally:
                    try:
                        settings_store.reset_settings_singleton()
                    finally:
                        try:
                            configure_storage_directory(None)
                            gc.collect()
                        finally:
                            if (logging_setup := sys.modules.get("utils.logging_setup")) is not None:
                                logging_setup.shutdown_logging()
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


if __name__ == "__main__":
    main()
