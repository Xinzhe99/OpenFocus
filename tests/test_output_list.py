"""Drag exports retain the color profile of each selected output."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageCms

pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QAbstractItemView

from controllers.output_manager import OutputRecord
from widgets.output_list import OutputListWidget


@pytest.mark.parametrize("extension", [".jpg", ".png"])
def test_drag_selected_outputs_use_their_own_profiles(qapp, tmp_path, monkeypatch, extension):
    from utils import scalebar
    import widgets.output_list as output_list

    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    other_profile = profile[:-1] + bytes([profile[-1] ^ 1])
    image = np.full((12, 15, 3), 120, np.uint8)
    baked_path = tmp_path / "baked.png"
    Image.fromarray(image).save(baked_path, icc_profile=other_profile)

    context_record = OutputRecord.create(image, "context", context=SimpleNamespace(icc_profile=profile))
    context_record.icc_profile = other_profile
    record_profile = OutputRecord.create(image, "record")
    record_profile.icc_profile = other_profile
    untagged = OutputRecord.create(image, "untagged", context=SimpleNamespace(icc_profile=b""))
    untagged.icc_profile = profile
    baked = OutputRecord.create(image, "baked", context=SimpleNamespace(icc_profile=profile))
    baked.annotations_baked = True
    baked.export_path = str(baked_path)
    records = [context_record, record_profile, untagged, baked, None]
    labels = SimpleNamespace(prepare_bgr_image=lambda _target, pixels, _index, **kwargs: pixels)
    widget = OutputListWidget()
    widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    for name in ("context", "record", "untagged", "baked", "unknown"):
        widget.addItem(name)
    manager = SimpleNamespace(
        record_for_item=lambda item: records[widget.row(item)],
        record_for_row=lambda row: records[row],
    )
    window = SimpleNamespace(
        output_manager=manager, fusion_results=[image] * len(records), fusion_result=image,
        image_loader=SimpleNamespace(source_icc_profile=other_profile),
        label_manager=SimpleNamespace(snapshot=lambda: labels), drag_export_format=extension,
    )
    widget.set_window(window)
    monkeypatch.setattr(scalebar, "export_cfg", lambda *args, **kwargs: None)
    paths = []

    class Drag:
        def __init__(self, _widget):
            pass

        def setMimeData(self, mime):
            paths.extend(url.toLocalFile() for url in mime.urls())

        def exec(self, _actions):
            pass

    monkeypatch.setattr(output_list, "QDrag", Drag)
    for row in range(widget.count()):
        widget.item(row).setSelected(True)
    try:
        widget.startDrag(Qt.DropAction.CopyAction)
        assert len(paths) == len(records)
        for path, expected in zip(paths, [profile, other_profile, None, other_profile, None]):
            with Image.open(path) as saved:
                assert saved.info.get("icc_profile") == expected
    finally:
        widget.cleanup_temp_files()


def test_drag_native_raw_exports_the_developed_colors(qapp, tmp_path, monkeypatch):
    import cv2
    import rawpy
    from utils import scalebar
    from utils.linear_dng import LinearDNGMetadata, write_linear_dng

    image = np.full((128, 128, 3), [7000, 11000, 14000], np.uint16)
    metadata = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275),
         (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), 'Canon', 'Canon EOS R6')
    source = tmp_path / 'reference.dng'
    write_linear_dng(source, image, metadata)
    with rawpy.imread(str(source)) as raw:
        expected = raw.postprocess(use_camera_wb=True, no_auto_bright=True,
                                   output_bps=16, gamma=(2.4, 12.92))

    record = OutputRecord.create(image, 'linear')
    record.linear_dng_metadata = metadata
    labels = SimpleNamespace(prepare_bgr_image=lambda _target, pixels, _index, **kw: pixels)
    widget = OutputListWidget()
    widget.set_window(SimpleNamespace(
        fusion_results=[image], fusion_result=image,
        output_manager=SimpleNamespace(record_for_row=lambda _row: record),
        label_manager=SimpleNamespace(snapshot=lambda: labels), drag_export_format='.png'))
    monkeypatch.setattr(scalebar, 'export_cfg', lambda *args, **kwargs: None)
    path = widget._write_temp_jpg(widget._get_output_image_for_row(0), 'linear', record)
    try:
        saved = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        assert saved.dtype == np.uint16
        assert saved.shape == expected.shape
        difference = np.abs(saved[4:-4, 4:-4, ::-1].astype(np.int32)
                            - expected[4:-4, 4:-4].astype(np.int32))
        assert difference.mean() < 100
        assert difference.max() < 512
    finally:
        import os
        os.remove(path)


def test_output_history_rename_and_move_preserve_record_identity(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QModelIndex, QItemSelectionModel, QSignalBlocker, QTimer
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QLineEdit, QMenu
    from controllers.output_manager import ALIGNED_DIR_ROLE, workspace_fusions
    from core.render_context import RenderContext, SourceFrame, new_context_id
    from locales import trans
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    try:
        window.show()
        qapp.processEvents()
        widget = window.output_list
        manager = window.output_manager
        frame = np.full((24, 32, 3), 31, np.uint8)
        context = RenderContext(new_context_id(), 'openfocus_a', ('none',), 32, 24,
                                frame.dtype, (SourceFrame('frame', 'frame.png', frame),))
        parent = OutputRecord.create(frame, 'stack.png', context=context)
        parent.export_path = str(tmp_path / parent.label)
        parent.exported = True
        parent.exported_image = frame
        derived_label = manager.next_retouch_label(parent.label)
        derived = OutputRecord.create(frame.copy(), derived_label, context=context,
                                      kind='retouch', parent_id=parent.output_id)
        aligned = OutputRecord.create(None, 'Aligned', kind='aligned')
        aligned.aligned_frames = (frame,)
        historical = OutputRecord.create(frame.copy(), 'Older pass', context=context)

        with QSignalBlocker(widget):
            parent_item = manager._insert_output(parent.image, parent.label, parent)
            derived_item = manager._insert_output(derived.image, derived.label, derived)
            aligned_item = manager._insert_output(aligned.image, aligned.label, aligned)
            aligned_item.setData(ALIGNED_DIR_ROLE, str(tmp_path / 'aligned'))
            historical_item = manager._insert_output(historical.image, historical.label, historical)

        widget.setCurrentItem(parent_item, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        widget.setFocus()

        def commit_name(text, key=Qt.Key.Key_Return):
            qapp.processEvents()
            editors = [child for child in widget.findChildren(QLineEdit) if child.isVisible()]
            assert len(editors) == 1
            editor = editors[0]
            editor.setText(text)
            QTest.keyClick(editor, key)
            qapp.processEvents()

        def rename(text, key=Qt.Key.Key_Return):
            edit_key = Qt.Key.Key_Return if sys.platform == 'darwin' else Qt.Key.Key_F2
            QTest.keyClick(widget, edit_key)
            commit_name(text, key)

        rename('  Preferred result  ')
        assert parent_item.text() == 'Preferred result'
        assert parent_item.toolTip().splitlines()[0] == 'Preferred result'
        assert parent_item.toolTip().splitlines()[-1] == parent.export_path
        assert window.export_manager.selected_output()[1] == 'stack.png'
        rename('Discard me', Qt.Key.Key_Escape)
        assert parent_item.text() == 'Preferred result'
        rename(' ')
        assert parent_item.text() == 'stack.png'
        rename('Preferred result')

        def click_rename_action():
            menu = qapp.activePopupWidget()
            if not isinstance(menu, QMenu):
                return
            for action in menu.actions():
                if action.text() == trans.t('action_rename_output'):
                    QTest.mouseClick(menu, Qt.MouseButton.LeftButton,
                                     pos=menu.actionGeometry(action).center())
                    return
            menu.close()

        QTimer.singleShot(0, click_rename_action)
        manager.show_output_context_menu(widget.visualItemRect(derived_item).center())
        commit_name('局部 [2] & detail')
        assert derived_item.text() == '局部 [2] & detail'
        assert parent_item.text() == 'Preferred result'
        assert manager.next_retouch_label(parent.label) != derived_label
        parent_item.setSelected(True)
        selection = {derived.output_id, parent.output_id}
        window.slider_wipe_right.setRange(0, 3)
        window.chk_wipe_follow_right.setChecked(False)
        window.slider_wipe_right.setValue(widget.row(aligned_item))

        # Native multi-row model movement keeps persistent item identities.
        model = widget.model()
        root = QModelIndex()
        assert model.moveRows(root, 2, 2, root, 0)
        new_records = (derived, parent, historical, aligned)
        assert tuple(manager.record_for_row(i).output_id for i in range(4)) == tuple(
            record.output_id for record in new_records)
        assert all(pixel is record.image for pixel, record in zip(window.fusion_results, new_records))
        assert {manager.record_for_item(item).output_id for item in widget.selectedItems()} == selection
        assert widget.currentItem() is derived_item
        assert window.fusion_result is derived.image
        assert manager.stacked_source(derived) is parent
        assert window._wipe_right_image() is frame
        assert window.slider_wipe_right.value() == widget.row(aligned_item)
        assert aligned_item.data(ALIGNED_DIR_ROLE) == str(tmp_path / 'aligned')
        assert [record.output_id for record in workspace_fusions(window)] == [historical.output_id, parent.output_id]

        manager.MAX_HISTORY = 4
        newest = OutputRecord.create(frame.copy(), 'New result')
        with QSignalBlocker(widget):
            manager._insert_output(newest.image, newest.label, newest)
        assert widget.count() == 4
        assert manager.record_for_image(parent.image) is None
        assert widget.row(historical_item) == 2
        assert widget.row(aligned_item) == 3
    finally:
        _destroy_main_window(qapp, window)
