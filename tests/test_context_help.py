"""Regression tests for compact parameters, single-row controls, and context help."""
from PyQt6.QtCore import QEvent, QPoint, QTimer, Qt, QUrl
from PyQt6.QtGui import QImage, QKeyEvent, QMouseEvent, QTextDocument
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QPushButton, QVBoxLayout, QWidget
import pytest

from core.algorithms import get_fusion, get_registration
from dialogs.help import HelpDialog
from locales import trans
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import (
    ContextHelpBeacon,
    ContextHelpManager,
    IllustratedHelpDialog,
    register_help_target,
    resolve_help_target,
)
from ui.context_help_diagrams import render_help_diagram
from ui.right_panel import create_right_panel


@pytest.fixture
def help_host(qapp):
    owner = QWidget()
    layout = QVBoxLayout(owner)
    manager = ContextHelpManager(owner)
    yield owner, layout, manager
    manager.uninstall()
    owner.close()
    owner.deleteLater()


@pytest.fixture
def make_help_window(qapp, tmp_path, monkeypatch):
    from main import OpenFocus
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    created = []

    def create(lang="zh"):
        monkeypatch.setattr(trans, "current_lang", lang)
        monkeypatch.setattr(OpenFocus, "_probe_stackmff_availability_async", lambda self: None)
        monkeypatch.setattr(OpenFocus, "_probe_device_kind_async", lambda self: None)
        window = _new_main_window(qapp, tmp_path, monkeypatch, use_gpu=False)
        created.append(window)
        return window

    yield create
    for window in created:
        _destroy_main_window(qapp, window)


def _press_left(widget):
    local = widget.rect().center()
    press = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        local.toPointF(),
        widget.mapToGlobal(local).toPointF(),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, press)


def test_context_help_beacon_click_pick_and_escape_restores_cursor(qapp, help_host):
    owner, layout, manager = help_host
    beacon = ContextHelpBeacon(owner)
    target = QPushButton("Target", owner)
    register_help_target(target, "fusion")
    layout.addWidget(beacon)
    layout.addWidget(target)
    manager.attach_beacon(beacon)
    owner.resize(320, 180)
    owner.show()
    qapp.processEvents()
    assert QApplication.overrideCursor() is None
    manager.toggle_pick_mode(beacon)
    assert manager.mode() == "pick"
    assert beacon.isChecked()
    assert QApplication.overrideCursor() is not None

    esc = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(owner, esc)
    qapp.processEvents()
    assert manager.mode() == "idle"
    assert not beacon.isChecked()
    assert QApplication.overrideCursor() is None


def test_dragging_beacon_onto_target_opens_illustrated_help(qapp, monkeypatch, help_host):
    monkeypatch.setattr(trans, "current_lang", "zh")
    owner, layout, manager = help_host
    beacon = ContextHelpBeacon(owner)
    target = QPushButton("Fusion Area", owner)
    register_help_target(target, "fusion")
    layout.addWidget(beacon)
    layout.addWidget(target)
    manager.attach_beacon(beacon)
    owner.resize(360, 220)
    owner.show()
    qapp.processEvents()
    shown = []

    def capture():
        dlg = owner.findChild(HelpDialog)
        if dlg is None:
            return
        doc = dlg.text_browser.document()
        img = doc.resource(QTextDocument.ResourceType.ImageResource.value, QUrl("parameter-help.png"))
        shown.append((dlg.windowTitle(), doc.toPlainText(), img))
        dlg.accept()

    manager.begin_drag_help(beacon)
    assert manager.mode() == "drag"
    drop_pos = target.mapToGlobal(target.rect().center())
    manager.update_pointer(drop_pos)

    QTimer.singleShot(0, capture)
    manager.finish_drag_help(drop_pos)
    assert len(shown) == 1
    title, text, img = shown[0]
    assert title == trans.t("ctx_help_fusion_title")
    assert trans.t("ctx_help_fusion_body") in text
    assert isinstance(img, QImage) and not img.isNull()
    assert QApplication.overrideCursor() is None


def test_beacon_real_mouse_drag_and_stray_release_open_illustrated_help(qapp, monkeypatch, help_host):
    monkeypatch.setattr(trans, "current_lang", "zh")
    owner, layout, manager = help_host
    beacon = ContextHelpBeacon(owner)
    target = QPushButton("Fusion Area", owner)
    register_help_target(target, "fusion")
    layout.addWidget(beacon)
    layout.addWidget(target)
    manager.attach_beacon(beacon)
    owner.resize(360, 220)
    owner.show()
    qapp.processEvents()
    shown = []
    seen = set()

    def capture():
        dlg = owner.findChild(HelpDialog)
        if dlg is not None and id(dlg) not in seen:
            seen.add(id(dlg))
            shown.append(dlg.windowTitle())
            dlg.accept()

    timer = QTimer(owner, interval=20)
    timer.timeout.connect(capture)
    timer.start()
    end_global = target.mapToGlobal(target.rect().center())
    end_local_on_beacon = beacon.mapFromGlobal(end_global)
    try:
        # Grab-delivered sequence: press on the beacon, move (delivered to
        # the grabber), release over the target.
        QTest.mousePress(beacon, Qt.MouseButton.LeftButton, pos=beacon.rect().center())
        QTest.mouseMove(beacon, end_local_on_beacon)
        assert manager.mode() == "drag" and beacon._dragging
        QTest.mouseRelease(beacon, Qt.MouseButton.LeftButton, pos=end_local_on_beacon)
        for _ in range(30):
            qapp.processEvents()
            if shown:
                break
            QTest.qWait(10)
        assert shown == [trans.t("ctx_help_fusion_title")]
        assert manager.mode() == "idle"

        # A release that never reaches the beacon still finishes the drag.
        shown.clear()
        QTest.mousePress(beacon, Qt.MouseButton.LeftButton, pos=beacon.rect().center())
        QTest.mouseMove(beacon, end_local_on_beacon)
        assert manager.mode() == "drag"
        stray_release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            owner.mapFromGlobal(end_global).toPointF(), end_global.toPointF(),
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(owner, stray_release)
        for _ in range(30):
            qapp.processEvents()
            if shown:
                break
            QTest.qWait(10)
        assert shown == [trans.t("ctx_help_fusion_title")]
        assert manager.mode() == "idle"
        assert beacon._press_pos is None and not beacon._dragging
    finally:
        timer.stop()
        manager.cancel()


def test_hold_h_intercepts_click_in_dialog_and_skips_text_inputs(qapp, monkeypatch, help_host):
    monkeypatch.setattr(trans, "current_lang", "en")
    owner, lay, manager = help_host
    edit = QLineEdit(owner)
    btn_clicks = {"n": 0}
    action_btn = QPushButton("Trigger", owner)
    action_btn.clicked.connect(lambda: btn_clicks.__setitem__("n", btn_clicks["n"] + 1))
    register_help_target(action_btn, "render_action")
    lay.addWidget(edit)
    lay.addWidget(action_btn)
    owner.resize(320, 180)
    owner.show()
    qapp.processEvents()
    # While typing in a QLineEdit, bare H must NOT enter hold_h help mode.
    edit.setFocus()
    qapp.processEvents()
    QApplication.sendEvent(edit, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_H, Qt.KeyboardModifier.NoModifier))
    assert manager.mode() == "idle"
    assert QApplication.overrideCursor() is None

    # When focus is on a non-text widget, holding H enters hold_h and intercepts clicks.
    action_btn.setFocus()
    qapp.processEvents()
    QApplication.sendEvent(action_btn, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_H, Qt.KeyboardModifier.NoModifier))
    assert manager.mode() == "hold_h"
    assert QApplication.overrideCursor() is not None

    shown = []

    def capture():
        dlg = owner.findChild(IllustratedHelpDialog)
        if dlg is not None:
            shown.append(dlg.windowTitle())
            dlg.accept()

    QTimer.singleShot(0, capture)
    _press_left(action_btn)
    qapp.processEvents()
    assert btn_clicks["n"] == 0
    assert shown == [trans.t("ctx_help_render_action_title")]
    assert QApplication.overrideCursor() is None


@pytest.mark.parametrize('theme', ['light', 'dark', 'gray'])
def test_illustrated_help_from_child_dialog_matches_owning_window_theme(qapp, theme):
    from PyQt6.QtGui import QColor
    from PyQt6.QtWidgets import QDialog
    from utils.design_tokens import palette

    owner = QWidget()
    owner.ui_theme = theme
    child = QDialog(owner)
    target = QPushButton(child)
    help_dialog = IllustratedHelpDialog('render_settings', target)
    try:
        document = help_dialog.text_browser.document()
        colors = palette(theme)
        heading = document.find(help_dialog.windowTitle())
        assert heading.charFormat().foreground().color() == QColor(colors['text'])
        tip = document.find(trans.t('ctx_help_footer_tip'))
        assert tip.charFormat().foreground().color() == QColor(colors['textMuted'])
        image = document.resource(QTextDocument.ResourceType.ImageResource.value,
                                  QUrl('parameter-help.png'))
        assert image == render_help_diagram('render_settings', theme)
    finally:
        owner.deleteLater()


@pytest.mark.parametrize("theme", ["light", "dark", "gray"])
@pytest.mark.parametrize(
    "kind",
    [
        "overview", "registration", "fusion", "align_area", "align_preview",
        "source_canvas", "sharpness_curve", "result_canvas", "wipe_compare",
        "render_action", "live_preview", "render_settings", "reset_defaults",
        "render_queue", "source_list", "output_list", "status_panel",
        "radius", "blend", "kernel", "levels", "ai_mode", "reference",
        "tiles", "registration_width", "align_limits", "align_auto_crop",
        "align_interpolation", "live_preview_histogram", "live_preview_split",
        "live_preview_size", "live_preview_stack",
    ],
)
def test_all_help_diagrams_render_cleanly(qapp, theme, kind):
    img = render_help_diagram(kind, theme)
    assert isinstance(img, QImage) and not img.isNull()
    assert img.pixelColor(0, 0) != img.pixelColor(60, 37)


def test_compact_parameter_panel_keeps_label_inline_and_bounds_spinbox_width(qapp, monkeypatch):
    monkeypatch.setattr(trans, "current_lang", "zh")
    panel = AlgorithmParameterPanel()
    panel.set_parameters(get_fusion("openfocus_b").parameters)
    panel.resize(340, 120)
    panel.show()
    qapp.processEvents()
    try:
        radius_lbl = panel._labels["radius"]
        radius_spin = panel.editors["radius"]
        smoothing_lbl = panel._labels["smoothing"]
        smoothing_spin = panel.editors["smoothing"]
        assert abs(radius_lbl.y() - radius_spin.y()) <= 6
        assert abs(radius_spin.y() - smoothing_spin.y()) <= 6
        assert abs(smoothing_lbl.y() - smoothing_spin.y()) <= 6
        assert radius_spin.width() <= 96
        assert smoothing_spin.width() <= 96
        reg_panel = AlgorithmParameterPanel()
        reg_panel.set_parameters(get_registration("ecc").parameters)
        reg_panel.resize(340, 220)
        reg_panel.show()
        qapp.processEvents()
        try:
            for key in ("max_shift_x_ratio", "max_rotation_deg"):
                assert abs(reg_panel._labels[key].y() - reg_panel.editors[key].y()) <= 6
                assert reg_panel.editors[key].width() <= 96
                assert resolve_help_target(reg_panel.editors[key])[1] == "align_limits"
        finally:
            reg_panel.close()
            reg_panel.deleteLater()
    finally:
        panel.close()
        panel.deleteLater()


def test_render_more_menu_mirrors_queue_and_compare_buttons(qapp):
    parts = create_right_panel()
    parts.widget.resize(380, 680)
    parts.widget.show()
    qapp.processEvents()
    try:
        more = parts.btn_render_more
        assert more.isVisible()
        menu = more._popup_menu
        menu.aboutToShow.emit()
        assert [a.text() for a in menu.actions()] == [
            parts.btn_enqueue.full_text(), parts.btn_render_queue.full_text(), '',
            parts.btn_compare.full_text(),
        ]
        assert menu.actions()[2].isSeparator()
        more.set_badge_count(3)
        assert more._badge_count == 3
    finally:
        parts.widget.close()
        parts.widget.deleteLater()


def test_hold_h_works_inside_sub_dialogs(qapp, make_help_window):
    from dialogs.render_settings import RenderSettingsDialog

    window = make_help_window("zh")
    dlg = RenderSettingsDialog(window)
    try:
        dlg.show()
        qapp.processEvents()
        option = dlg._options["reverse_order"]
        before = option.isChecked()
        dlg.activateWindow()
        option.setFocus()
        qapp.processEvents()

        h_press = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_H, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(dlg, h_press)
        assert window._context_help_manager.mode() == "hold_h"

        shown = []

        def capture():
            help_dlg = dlg.findChild(IllustratedHelpDialog) or window.findChild(IllustratedHelpDialog)
            if help_dlg is not None:
                shown.append(help_dlg.windowTitle())
                help_dlg.accept()

        QTimer.singleShot(0, capture)
        _press_left(option)
        qapp.processEvents()
        assert shown == [trans.t("ctx_help_opt_reverse_order_title")]
        assert option.isChecked() == before
        assert window.chk_reverse_order.isChecked() == before
        assert QApplication.overrideCursor() is None
    finally:
        dlg.close()
        dlg.deleteLater()


def test_context_help_topic_catalog_is_complete_and_audited(qapp):
    import ast
    from pathlib import Path
    from locales.context_help_i18n import _EN_TOPICS, _ZH_TOPICS

    assert set(_EN_TOPICS) == set(_ZH_TOPICS)
    root = Path(__file__).resolve().parent.parent
    registered_topics: set[str] = set()
    for folder in ("ui", "dialogs"):
        for py_file in (root / folder).glob("*.py"):
            tree = ast.parse(py_file.read_text("utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "register_help_target"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                ):
                    registered_topics.add(node.args[1].value)
    assert registered_topics
    static_topics = registered_topics - {"widget_tip"}
    expected_keys = {
        f"ctx_help_{topic}_{part}"
        for topic in static_topics
        for part in ("title", "body", "tips")
    }
    for language, table in trans.translations.items():
        missing = sorted(key for key in expected_keys if not table.get(key))
        assert not missing, f"{language}: missing help keys for registered topics: {missing}"

    for topic in sorted(set(_EN_TOPICS) | static_topics):
        for theme in ("light", "dark", "gray"):
            img = render_help_diagram(topic, theme)
            assert isinstance(img, QImage) and not img.isNull()


def test_widget_tip_fallback_and_form_label_resolution(qapp, monkeypatch):
    from PyQt6.QtWidgets import QFormLayout, QLabel

    monkeypatch.setattr(trans, "current_lang", "en")
    host = QWidget()
    form = QFormLayout(host)
    lbl = QLabel("Custom Knob:")
    btn = QPushButton("Apply Custom Knob")
    btn.setToolTip("Applies custom knob calibration immediately.")
    form.addRow(lbl, btn)
    try:
        assert resolve_help_target(btn) == (btn, "widget_tip")
        assert resolve_help_target(lbl) == (btn, "widget_tip")

        dlg = IllustratedHelpDialog("widget_tip", btn)
        try:
            text = dlg.text_browser.document().toPlainText()
            assert dlg.windowTitle() == "Apply Custom Knob"
            assert "Applies custom knob calibration immediately." in text
            assert trans.t("ctx_help_overview_body") not in text
        finally:
            dlg.close()
            dlg.deleteLater()
    finally:
        host.close()
        host.deleteLater()


def test_advanced_settings_removes_inline_captions_and_covers_all_tabs(make_help_window):
    from PyQt6.QtWidgets import QLabel
    from dialogs.advanced_settings import AdvancedSettingsDialog

    dlg = AdvancedSettingsDialog(make_help_window("zh"))
    try:
        label_texts = {lbl.text() for lbl in dlg.findChildren(QLabel)}
        for banned in (
            trans.t("experimental_features_hint"),
            trans.t("legacy_features_hint"),
            trans.t("raw_develop_dng_hint"),
        ):
            assert banned not in label_texts

        assert dlg.chk_experimental_features.toolTip() == trans.t("experimental_features_hint")
        assert dlg.chk_legacy_features.toolTip() == trans.t("legacy_features_hint")
        assert dlg.raw_dng_converter_path.toolTip() == trans.t("raw_develop_dng_hint")

        checks = (
            (dlg.chk_experimental_features, "adv_experimental"),
            (dlg.chk_legacy_features, "adv_legacy"),
            (dlg.chk_auto_error_reports, "adv_privacy"),
            (dlg.storage_directory, "adv_storage"),
            (dlg.output_template, "adv_naming"),
            (dlg.chk_strip_exif_on_export, "adv_export_color"),
            (dlg.raw_dng_converter_path, "adv_raw_decode"),
            (dlg.combo_resources, "adv_resources"),
            (dlg.spin_block, "tiles"),
            (dlg.openfocus_registration_panel, "registration"),
            (dlg.chk_restore, "adv_startup"),
            (dlg.chk_danmaku_enabled, "adv_gallery"),
        )
        for widget, expected in checks:
            assert resolve_help_target(widget)[1] == expected
    finally:
        dlg.close()
        dlg.deleteLater()


def test_subdialogs_resolve_specific_help_topics(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QLabel, QWidget
    from core.render_queue import RenderQueueManager
    from dialogs.batch import BatchProcessingDialog
    from dialogs.batch_converter import BatchConverterDialog
    from dialogs.dustmap import DustMapDialog
    from dialogs.font_size import FontSizeDialog
    from dialogs.html_animation import HtmlAnimationDialog
    from dialogs.raw_develop import RawDevelopDialog
    from dialogs.render_queue import RenderQueueDialog
    from dialogs.render_substacks import RenderSubstacksDialog
    from dialogs.roi import ROIRenderOptionsDialog
    from dialogs.scalebar import ScaleBarDialog
    from dialogs.stereo_3d_export import AnaglyphExportDialog, StereoPairExportDialog, TurntableExportDialog
    from dialogs.watch_folder import WatchFolderDialog

    monkeypatch.setattr(trans, "current_lang", "zh")
    dust_host = QWidget()
    raw_dlg = RawDevelopDialog(sample_paths=())
    substack_dlg = RenderSubstacksDialog(frame_count=12, fusion_method="openfocus_b", alignment_method="ecc")
    batch_dlg = BatchProcessingDialog()
    watch_dlg = WatchFolderDialog()
    dust_dlg = DustMapDialog(dust_host)
    scale_dlg = ScaleBarDialog()
    ana_dlg = AnaglyphExportDialog()
    pair_dlg = StereoPairExportDialog()
    turn_dlg = TurntableExportDialog()
    anim_dlg = HtmlAnimationDialog()
    roi_dlg = ROIRenderOptionsDialog(4)
    font_dlg = FontSizeDialog(10)
    queue_dlg = RenderQueueDialog(RenderQueueManager())
    conv_dlg = BatchConverterDialog()
    dialogs = (
        raw_dlg, substack_dlg, batch_dlg, watch_dlg, dust_dlg, scale_dlg,
        ana_dlg, pair_dlg, turn_dlg, anim_dlg, roi_dlg, font_dlg, queue_dlg, conv_dlg,
    )
    try:
        raw_labels = {lbl.text() for lbl in raw_dlg.findChildren(QLabel)}
        assert trans.t("raw_develop_dng_hint") not in raw_labels
        assert raw_dlg.edit_dng_path.toolTip() == trans.t("raw_develop_dng_hint")

        assert resolve_help_target(raw_dlg.combo_wb_mode)[1] == "raw_wb_exposure"
        assert resolve_help_target(raw_dlg.combo_demosaic)[1] == "raw_demosaic_color"
        assert resolve_help_target(raw_dlg.edit_dng_path)[1] == "adv_raw_decode"
        assert resolve_help_target(substack_dlg.spin_overlap)[1] == "substacks"
        assert resolve_help_target(batch_dlg.fusion_combo)[1] == "batch_methods"
        assert resolve_help_target(batch_dlg.folder_list)[1] == "batch_folders"
        assert resolve_help_target(watch_dlg.settle_spin)[1] == "watch_settle"
        assert resolve_help_target(dust_dlg.spin_sigma)[1] == "dust_map"
        assert resolve_help_target(scale_dlg.px_spin)[1] == "scalebar"
        assert resolve_help_target(ana_dlg.sep_slider)[1] == "stereo_3d"
        assert resolve_help_target(pair_dlg.divider_chk)[1] == "stereo_3d"
        assert resolve_help_target(turn_dlg.fps_spin)[1] == "stereo_3d"
        assert resolve_help_target(anim_dlg.fps_spin)[1] == "html_animation"
        assert resolve_help_target(roi_dlg.rb_crop)[1] == "roi_options"
        assert resolve_help_target(font_dlg.size_spin)[1] == "font_size"
        assert resolve_help_target(queue_dlg.btn_enqueue_current)[1] == "render_queue"
        assert resolve_help_target(conv_dlg.output_mode)[1] == "batch_converter"
    finally:
        for d in dialogs:
            d.close()
            d.deleteLater()
        dust_host.deleteLater()


def test_help_overlay_paints_without_name_error(qapp):
    from PyQt6.QtCore import QRect
    from ui.context_help import _HelpTargetOverlay

    host = QWidget()
    host.resize(640, 420)
    overlay = _HelpTargetOverlay(host, "light")
    try:
        overlay.update_highlight(QRect(24, 64, 160, 40), "Source List", "Help Mode Banner")
        pm = overlay.grab()
        assert not pm.isNull()
    finally:
        host.close()
        host.deleteLater()


def test_illustrated_help_dialog_centers_on_window_for_child_target(qapp):
    host = QWidget()
    host.move(320, 220)
    host.resize(900, 650)
    child = QPushButton("Target", host)
    child.setGeometry(12, 12, 100, 30)
    host.show()
    qapp.processEvents()

    dlg = IllustratedHelpDialog("source_list", child)
    try:
        assert dlg.parentWidget() is host
        screen = host.screen() or dlg.screen()
        avail = screen.availableGeometry()
        geom = dlg.geometry()
        assert avail.contains(geom)
        host_center = host.frameGeometry().center()
        dlg_center = geom.center()
        expected_x = max(avail.left(), min(avail.right() - geom.width() + 1, host_center.x() - geom.width() // 2))
        expected_y = max(avail.top(), min(avail.bottom() - geom.height() + 1, host_center.y() - geom.height() // 2))
        assert abs(geom.x() - expected_x) <= 2
        assert abs(geom.y() - expected_y) <= 2
    finally:
        dlg.close()
        dlg.deleteLater()
        host.close()
        host.deleteLater()


def test_right_panel_icon_action_tooltips_and_help_beacon_labels(qapp, monkeypatch):
    from ui.right_panel import IconActionButton

    # Icon-only buttons hide their caption visually, so even a matching explicit
    # tooltip must never be stripped back to "".
    plain_btn = IconActionButton("reset", "Reset Default")
    plain_btn.setToolTip("Reset Default")
    assert plain_btn.toolTip() == "Reset Default"
    plain_btn.deleteLater()

    for lang, expected_beacon in (
        ("zh", "帮助"),
        ("en", "Help"),
    ):
        monkeypatch.setattr(trans, "current_lang", lang)
        parts = create_right_panel()
        try:
            assert parts.btn_context_help.text() == expected_beacon
            for button in (
                parts.btn_live_preview,
                parts.btn_render_settings,
                parts.btn_reset,
                parts.btn_render_more,
            ):
                tip = button.toolTip()
                assert "\n" in tip, (lang, button.full_text(), tip)
                title, hint = tip.split("\n", 1)
                assert title.strip()
                assert hint.strip()
                assert title != hint
        finally:
            parts.widget.close()
            parts.widget.deleteLater()


def test_right_panel_method_groups_resolve_to_context_help_topics(qapp, make_help_window):
    window = make_help_window("en")
    parts = window.right_panel_components

    assert not hasattr(parts, "btn_method_help")
    assert not hasattr(parts, "btn_reg_help")
    assert resolve_help_target(parts.combo_fusion) == (parts.combo_fusion, "fusion")
    assert resolve_help_target(parts.combo_align) == (parts.combo_align, "registration")
    assert resolve_help_target(parts.method_group) == (parts.method_group, "fusion")
    assert resolve_help_target(parts.registration_group) == (
        parts.registration_group, "registration")


def test_output_list_height_follows_count_until_level_with_sources(qapp, make_help_window):
    window = make_help_window("en")
    parts = window.right_panel_components
    window.resize(1440, 900)
    qapp.processEvents()
    splitter = parts.splitter
    output_min = splitter.widget(2).minimumSizeHint().height()

    def pump():
        for _ in range(40):
            qapp.processEvents()
            timer = getattr(parts, "_fit_config_timer", None)
            if timer is None or not timer.isActive():
                break
            QTest.qWait(5)

    parts.fit_configuration(output_changed=True)
    qapp.processEvents()
    assert splitter.sizes()[2] == output_min
    assert splitter.sizes()[1] > splitter.sizes()[2]

    for i in range(2):
        parts.output_list.addItem(f"output-{i}")
    pump()
    assert splitter.sizes()[2] > output_min

    for i in range(2, 40):
        parts.output_list.addItem(f"output-{i}")
    pump()
    capped = splitter.sizes()
    assert abs(capped[2] - capped[1]) <= 2

    for i in range(40, 45):
        parts.output_list.addItem(f"output-{i}")
    pump()
    assert splitter.sizes()[2] == capped[2]

    parts.output_list.clear()
    pump()
    assert splitter.sizes()[2] == output_min


def test_help_beacon_mounts_in_menubar_corner_and_retranslates_without_clipping(qapp, make_help_window):
    from ui.utility_pills import command_finder_shortcut_label

    window = make_help_window("zh")
    beacon = window.btn_context_help
    finder = window.btn_find_command
    menubar = window.menuBar()
    assert beacon is not None
    assert finder is not None
    assert beacon._glyph_kind == "help_circle"
    assert finder._glyph_kind == "search"
    assert finder.text() == command_finder_shortcut_label()
    if not menubar.isNativeMenuBar():
        corner = menubar.cornerWidget(Qt.Corner.TopRightCorner)
        assert corner is not None and corner.isAncestorOf(beacon) and corner.isAncestorOf(finder)
        assert not window.right_panel_components.context_help_host.isVisible()
        assert finder.geometry().right() < beacon.geometry().left()
        assert beacon.text() == "帮助"
        assert beacon.width() >= beacon.sizeHint().width()
        assert finder.width() >= finder.sizeHint().width()

        trans.current_lang = "en"
        window.update_ui_text()
        qapp.processEvents()
        assert beacon.text() == "Help"
        assert beacon.width() >= beacon.sizeHint().width()
        assert finder.width() >= finder.sizeHint().width()
        assert "Find a command" in finder.toolTip()

    triggered = []
    action = window.ui_objs["action_find_command"]
    action.triggered.disconnect()
    action.triggered.connect(lambda _checked=False: triggered.append(True))
    finder.click()
    assert triggered == [True]
