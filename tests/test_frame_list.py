"""Regression test for update_file_list Qt check states, exclusions, and drag-drop reorder."""
import os

import numpy as np
import pytest

pytest.importorskip("PyQt6.QtWidgets")
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QLabel

from controllers.source_manager import SourceManager
from tests.test_gui_units import _source_window


def test_update_file_list_is_checkable_and_does_not_crash(qapp):
    names = ["a.png", "b.png", "c.png"]
    thumbs = []
    for _ in names:
        pm = QPixmap(8, 8)
        pm.fill()
        thumbs.append(pm)
    w = _source_window(names)
    w.source_images_label = QLabel()
    w.raw_images = [np.zeros((8, 8, 3), np.uint8) for _ in names]
    sm = SourceManager(w)

    sm.update_file_list(names, thumbs)
    assert w.file_list.count() == 3
    for row in range(3):
        item = w.file_list.item(row)
        assert item.flags() & Qt.ItemFlag.ItemIsUserCheckable
        assert item.checkState() == Qt.CheckState.Checked
        assert item.data(Qt.ItemDataRole.UserRole) == row

    w.file_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    sm.on_item_changed(w.file_list.item(1))
    assert w.excluded_frames == {1}
    sm.update_file_list(names, thumbs)
    assert w.file_list.item(1).checkState() == Qt.CheckState.Unchecked

    w.exposure_reference_index = 1
    w.file_list.insertItem(0, w.file_list.takeItem(2))
    sm.apply_list_order()
    assert [os.path.basename(n) for n in w.image_filenames] == ["c.png", "a.png", "b.png"]
    assert w.excluded_frames == {2}
    assert w.exposure_reference_index == 2
