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
