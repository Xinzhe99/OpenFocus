"""Regression tests for Phase 1A architecture & boundary cleanups."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def test_locales_and_openfocus_ab_work_without_pyqt6():
    code = """
import importlib.abc
import sys
import numpy as np

class _BlockPyQt(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'PyQt6' or fullname.startswith('PyQt6.'):
            raise ModuleNotFoundError("blocked for headless test: " + fullname)
        return None

sys.meta_path.insert(0, _BlockPyQt())

import locales
from locales import trans
assert isinstance(trans.get('msg_render_need_images_text'), str) and trans.get('msg_render_need_images_text')

from fusion_methods.openfocus_ab import _require_fusion_frames
try:
    _require_fusion_frames([np.zeros((4, 4, 3), dtype=np.uint8)])
except ValueError as exc:
    assert str(exc) == trans.get('msg_render_need_images_text')
else:
    raise AssertionError('Expected ValueError for single frame')
print('HEADLESS_LOCALES_OK')
"""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    res = subprocess.run(
        [sys.executable, '-c', code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding='utf-8',
        env=env,
        check=True,
    )
    assert 'HEADLESS_LOCALES_OK' in res.stdout


def test_ui_context_help_imports_standalone_without_cycle():
    code = """
import ui.context_help
assert hasattr(ui.context_help, 'register_help_target')
print('UI_CYCLE_OK')
"""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    res = subprocess.run(
        [sys.executable, '-c', code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding='utf-8',
        env=env,
        check=True,
    )
    assert 'UI_CYCLE_OK' in res.stdout


def test_imread_unicode_reads_non_ascii_windows_path(tmp_path):
    from utils.image_utils import imread_unicode, imwrite_auto

    target = tmp_path / '中文路径' / '测试样本.png'
    target.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((12, 16, 3), 123, dtype=np.uint8)
    img[2:6, 3:7, 0] = 210
    assert imwrite_auto(str(target), img)
    loaded = imread_unicode(target)
    assert loaded is not None
    np.testing.assert_array_equal(loaded, img)


def test_mosaic_control_points_uses_theme_tokens_not_yellow(qapp):
    from dialogs.mosaic_control_points import _SourcePreview
    from ui import styles
    from utils.design_tokens import palette

    view = _SourcePreview()
    view.resize(120, 120)
    view.set_markers([((20.0, 20.0), True, True, 'P1'), ((50.0, 50.0), False, True, 'P2')])
    pix = view.grab()
    assert not pix.isNull()
    pal = palette(styles.CURRENT_THEME)
    assert pal['accent'] != '#ffff00'
    view.close()


def test_gallery_wait_for_idle_survives_wa_delete_on_close_in_subprocess():
    code = """
import sys
import time
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QDialog
from dialogs.gallery_hub import _BoundedMediaLoader, _DialogTaskRunner

app = QApplication(sys.argv)

dlg1 = QDialog()
dlg1.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
runner = _DialogTaskRunner(dlg1, object())
runner.submit(lambda: time.sleep(0.15))
QTimer.singleShot(20, dlg1.close)
assert runner.wait_for_idle(0.9) is True

dlg2 = QDialog()
dlg2.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
loader = _BoundedMediaLoader(dlg2, fetcher=lambda _url: (time.sleep(0.15) or b''))
loader.load_for_work({'full_url': 'https://example.invalid/test.jpg'}, on_ready=lambda _pix: None)
QTimer.singleShot(20, dlg2.close)
assert loader.wait_for_idle(0.9) is True

print('WA_DELETE_ON_CLOSE_OK')
"""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    res = subprocess.run(
        [sys.executable, '-c', code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding='utf-8',
        env=env,
        timeout=15,
        check=True,
    )
    assert 'No such signal' not in res.stderr
    assert 'WA_DELETE_ON_CLOSE_OK' in res.stdout


def test_gallery_wait_for_idle_stops_on_app_quit_without_loop_spin():
    code = """
import sys
import threading
import time
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication, QDialog
import dialogs.gallery_hub as gh

app = QApplication(sys.argv)
dlg = QDialog()
runner = gh._DialogTaskRunner(dlg, object())
ev = threading.Event()
loop_count = 0
orig_loop = gh.QEventLoop

def _counting_loop(*args, **kwargs):
    global loop_count
    loop_count += 1
    return orig_loop(*args, **kwargs)

gh.QEventLoop = _counting_loop
results = {}

def _run_probe():
    runner.submit(lambda: ev.wait(0.5))
    QTimer.singleShot(20, app.quit)
    t0 = time.monotonic()
    settled = runner.wait_for_idle(0.25)
    results['elapsed'] = time.monotonic() - t0
    results['settled'] = settled
    ev.set()

QTimer.singleShot(0, _run_probe)
app.exec()
assert loop_count == 1, f'expected single loop, got {loop_count}'
assert results['settled'] is False
assert results['elapsed'] < 0.18, f"loop spun too long: {results['elapsed']:.3f}s"
print(f"APP_QUIT_SINGLE_LOOP_OK loops={loop_count} elapsed={results['elapsed']:.4f}")
"""
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    res = subprocess.run(
        [sys.executable, '-c', code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding='utf-8',
        env=env,
        timeout=15,
        check=True,
    )
    assert 'APP_QUIT_SINGLE_LOOP_OK' in res.stdout
