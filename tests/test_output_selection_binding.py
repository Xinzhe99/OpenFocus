"""Output selection is displayed once per actual row change."""
from types import SimpleNamespace

from PyQt6.QtWidgets import QWidget

from ui.right_panel import bind_right_panel, create_right_panel


def test_bound_output_selection_ignores_repeated_clicks(qapp):
    calls = []
    class Window(QWidget):
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    window = Window()
    components = create_right_panel()
    output = components.output_list
    window.output_manager = SimpleNamespace(
        show_output_context_menu=lambda *args: None,
        sync_output_slider_from_list=lambda row: None,
        display_current_output_row=lambda row: calls.append(row) if row >= 0 else None,
        display_output_image_in_result_view=lambda item: calls.append('clicked'),
        delete_selected_output_images=lambda: None)
    window.source_manager = SimpleNamespace(**{name: lambda *args: None for name in (
        'bind_source_actions', 'show_source_context_menu', 'sync_slider_from_list',
        'on_item_changed', 'apply_list_order', 'delete_selected_source_images')})
    window.render_manager = SimpleNamespace(start_render=lambda: None)
    bind_right_panel(window, components)
    output.addItems(['A', 'B'])
    output.setCurrentRow(0)
    calls.clear()
    output.setCurrentRow(1)
    output.itemClicked.emit(output.item(1))
    output.itemClicked.emit(output.item(1))
    assert calls == [1]
    output.setCurrentRow(0)
    assert calls == [1, 0]


def test_defect_map_export_follows_clicked_output(qapp, tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from PyQt6.QtCore import QItemSelectionModel
    from PyQt6.QtWidgets import QListWidget, QListWidgetItem

    from controllers import export_manager
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputManager, OutputRecord
    from core.render_context import FusionDetails
    from locales import trans
    from utils import output_share, settings_store
    from utils.sensor_cleanup import DefectRepairReport

    window = QWidget()
    window.output_list = QListWidget(window)
    window.output_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
    window.export_manager = export_manager.ExportManager(window)
    manager = OutputManager(window)
    original_source = tmp_path / 'old_source.png'
    original_source.write_bytes(b'original input')
    image = np.zeros((8, 8), dtype=np.uint8)
    nonempty = DefectRepairReport(24, 20, 1, site_indices=np.array([7 * 24 + 6], dtype=np.intp).tobytes())
    empty = DefectRepairReport(24, 20, 0)
    records = []
    for label, report in [('clicked', nonempty), ('other', empty), ('legacy', None)]:
        details = FusionDetails('unknown', (8, 8), (), (('auto_defect_repair', True),), defect_repair=report)
        record = OutputRecord.create(image, label, fusion_details=details)
        records.append(record)
        item = QListWidgetItem(label, window.output_list)
        item.setData(OUTPUT_RECORD_ROLE, record)
        manager._refresh_output_tooltip(window.output_list.row(item))
    clicked, other, legacy = (window.output_list.item(row) for row in range(3))
    records[0].source_paths = (str(original_source),)
    name = trans.t('chk_auto_defect_repair')
    state = trans.t('output_fusion_on')
    count = trans.t('output_defect_repair_count')
    assert f'{name} {count.format(state=state, count=1)}' in clicked.toolTip().splitlines()
    assert f'{name} {count.format(state=state, count=0)}' in other.toolTip().splitlines()
    assert f'{name} {state}' in legacy.toolTip().splitlines()

    window.output_list.setCurrentItem(other, QItemSelectionModel.SelectionFlag.NoUpdate)
    clicked.setSelected(True)
    other.setSelected(True)
    action_name = trans.t('action_export_defect_map')
    menu = manager._build_output_context_menu(clicked)
    exports = next(action.menu() for action in menu.actions()
                   if action.text() == trans.t('output_export_menu'))
    assert all(action.text() != action_name for action in menu.actions())
    action = next(action for action in exports.actions() if action.text() == action_name)
    assert action.toolTip().splitlines() == [
        trans.t('action_export_defect_map_hint'), trans.t('export_without_watermark'),
    ]
    for item, offered in [(other, True), (legacy, False), (None, False)]:
        candidate_menu = manager._build_output_context_menu(item)
        candidate_exports = next(action.menu() for action in candidate_menu.actions()
                                 if action.text() == trans.t('output_export_menu'))
        assert any(candidate.text() == action_name for candidate in candidate_exports.actions()) == offered

    window.image_source_paths = (str(tmp_path / 'new_source.png'),)
    destination = tmp_path / 'defects'
    chosen_paths = iter([str(original_source), str(destination)])
    defaults, remembered, saved, errors = [], [], [], []

    def choose_path(_window, _title, default, _filter):
        defaults.append(default)
        return next(chosen_paths), ''

    monkeypatch.setattr(export_manager.FileDialog, 'getSaveFileName', choose_path)
    monkeypatch.setattr(settings_store, 'image_save_default', lambda name: name)
    monkeypatch.setattr(settings_store, 'remember_image_save', remembered.append)
    monkeypatch.setattr(output_share, 'notify_saved_path', lambda _window, path, **kw: saved.append(path))
    monkeypatch.setattr(export_manager, 'show_error_box', lambda *args: errors.append(args[-1]))
    action.trigger()
    assert len(errors) == 1 and str(original_source) in errors[0]
    assert original_source.read_bytes() == b'original input'
    action.trigger()

    written = destination.with_suffix('.png')
    assert saved == remembered == [str(written)]
    assert defaults == ['clicked_defects.png'] * 2
    pixels = cv2.imdecode(np.frombuffer(written.read_bytes(), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    assert pixels.shape == (20, 24) and pixels.dtype == np.uint8
    assert pixels[7, 6] == 255 and np.count_nonzero(pixels == 255) == 1
    assert any(0 < value < 255 for value in np.unique(pixels))
    assert all(not record.exported and not record.export_path for record in records)
