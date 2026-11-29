"""Open microscopy stacks through the standard desktop file action."""
from pathlib import Path

import numpy as np
import pytest
import tifffile

pytest.importorskip('PyQt6')
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QDialog

from dialogs.batch import BatchProcessingDialog
from locales import trans
from tests.test_control_channel import _destroy_main_window, _new_main_window, wait_until
from tests.test_ome_tiff_batch import OME, _read_ome_output
from utils.file_dialogs import FileDialog


def _select_file(monkeypatch, source, inspect):
    monkeypatch.setattr(FileDialog, 'getOpenFileNames', lambda *_args, **_kwargs: ([str(source)], ''))
    errors = []
    exec_dialog = BatchProcessingDialog.exec

    def execute(dialog):
        def inspect_when_ready():
            try:
                assert wait_until(dialog._ome_ready, timeout=8)
                inspect(dialog)
            except BaseException as exc:
                errors.append(exc)
            finally:
                if not dialog.result() and dialog.isVisible():
                    dialog.reject()
        QTimer.singleShot(0, inspect_when_ready)
        return exec_dialog(dialog)

    monkeypatch.setattr(BatchProcessingDialog, 'exec', execute)
    return errors


def test_open_images_groups_120_ome_planes_and_publishes_six_results(qapp, tmp_path, monkeypatch):
    source = tmp_path / 'study.ome.tf8'
    output = tmp_path / 'output'
    output.mkdir()
    levels = (1000 + 1000 * np.arange(6, dtype=np.uint16).reshape(3, 2, 1)
              + 10 * np.arange(20, dtype=np.uint16))
    images = np.empty((3, 2, 20, 48, 64), dtype=np.uint16)
    images[...] = levels[..., None, None]
    tifffile.imwrite(source, images, ome=True, bigtiff=True, photometric='minisblack', metadata={
        'axes': 'TCZYX', 'Channel': {'Name': ['Brightfield', 'GFP']},
        'PhysicalSizeX': .23, 'PhysicalSizeY': .42, 'PhysicalSizeZ': 1.7,
        'TimeIncrement': 2.0, 'TimeIncrementUnit': 's',
    })
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    messages = []
    monkeypatch.setattr(window.batch_manager, '_show_message', lambda **details: messages.append(details))
    try:
        window.set_fusion_method('openfocus_a')
        window.set_alignment_method('none')

        def inspect(dialog):
            assert dialog.windowTitle() == trans.t('batch_ome_title')
            assert dialog.import_mode_group.isHidden()
            assert dialog.format_combo.currentText().upper() == 'TIFF'
            assert not dialog._can_open_ome_as_regular()
            assert dialog.ome_list.topLevelItem(0).child(0).text(1) == trans.t(
                'batch_ome_series_detail').format(times=3, channels=2, depth=20)
            dialog.rb_custom_folder.setChecked(True)
            dialog.custom_folder_path.setText(str(output))
            dialog.btn_start.click()
            assert dialog.result() == QDialog.DialogCode.Accepted

        errors = _select_file(monkeypatch, source, inspect)
        window.ui_objs['action_open_frames'].trigger()
        assert not errors, errors
        assert wait_until(lambda: bool(messages), timeout=55)
        results = window.batch_manager.last_results
        assert results['success'] == results['total'] == 6, results
        assert window.output_list.count() == 6
        assert not window.raw_images
        for filename in results['outputs']:
            assert Path(filename).parent == output
            image, metadata, pixels = _read_ome_output(filename)
            t, c = metadata['time_index'], metadata['channel_index']
            assert image.shape == (48, 64) and image.dtype == np.uint16
            assert levels[t, c, 0] <= image[0, 0] <= levels[t, c, -1]
            assert pixels.find(f'{OME}Channel').get('Name') == ['Brightfield', 'GFP'][c]
            assert float(pixels.find(f'{OME}Plane').get('DeltaT')) == 2.0 * t
            assert float(pixels.get('PhysicalSizeX')) == pytest.approx(.23)
            assert float(pixels.get('PhysicalSizeY')) == pytest.approx(.42)
            assert metadata['source_physical_sizes']['Z']['value'] == pytest.approx(1.7)
    finally:
        _destroy_main_window(qapp, window)


def test_single_z_group_can_be_opened_for_normal_editing(qapp, tmp_path, monkeypatch):
    source = tmp_path / 'single.ome.tif'
    tifffile.imwrite(source, np.full((3, 48, 64), 1200, dtype=np.uint16), ome=True,
                     photometric='minisblack', metadata={'axes': 'ZYX'})
    window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
    monkeypatch.setattr(window.source_manager, '_ask_load_scale', lambda **_options: 1.0)
    try:
        def inspect(dialog):
            assert dialog._can_open_ome_as_regular()
            dialog._open_ome_as_regular()

        errors = _select_file(monkeypatch, source, inspect)
        window.ui_objs['action_open_frames'].trigger()
        assert not errors, errors
        assert wait_until(lambda: len(window.raw_images) == 3, timeout=15)
        assert window.output_list.count() == 0
        assert [frame.page for frame in window.raw_images] == [0, 1, 2]
    finally:
        _destroy_main_window(qapp, window)
