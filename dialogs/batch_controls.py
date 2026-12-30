"""Small translated form controls shared by batch processing and folder import."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QLabel, QSlider, QSpinBox, QWidget

from locales import trans
from ui._qt_builders import make_group, make_vbox
from ui.context_help import register_help_target
from ui.sensor_cleanup import SensorCleanupControls
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, MAX_SHARPEN_STRENGTH


def label(text: str = "", *, obj: str | None = "mutedLabel", wrap: bool = False,
          visible: bool = True, tip_key: str | None = None) -> QLabel:
    widget = QLabel(text, wordWrap=wrap)
    if obj:
        widget.setObjectName(obj)
    if tip_key:
        widget.setToolTip(trans.t(tip_key))
    if not visible:
        widget.hide()
    return widget


def make_checkable(cls, text_key: str, slot=None, *, checked: bool = False, tooltip_key: str | None = None):
    widget = cls(trans.t(text_key))
    widget.setChecked(checked)
    if tooltip_key:
        widget.setToolTip(trans.t(tooltip_key))
    if slot is not None:
        widget.toggled.connect(slot)
    return widget


def make_spin(lo: int, hi: int, val: int, *, suffix: str = "", slot=None, tooltip_key: str | None = None) -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(lo, hi)
    spin.setKeyboardTracking(False)
    spin.setValue(val)
    if suffix:
        spin.setSuffix(suffix)
    if tooltip_key:
        spin.setToolTip(trans.t(tooltip_key))
    if slot is not None:
        spin.valueChanged.connect(slot)
    return spin


def percent_slider(lo: int, hi: int, val: int, *, step: int = 1, page: int = 10,
                   width: int | None = None, tip_key: str | None = None) -> tuple[QSlider, QLabel]:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(lo, hi)
    slider.setSingleStep(step)
    slider.setPageStep(page)
    slider.setValue(val)
    if width is not None:
        slider.setFixedWidth(width)
    if tip_key:
        slider.setToolTip(trans.t(tip_key))
    value = QLabel(f"{val}%")
    slider.valueChanged.connect(lambda v: value.setText(f"{v}%"))
    return slider, value


def build_options_tab(dialog) -> QWidget:
    """Build the Batch dialog Options tab with full Render Settings parity."""
    from dialogs.batch_frame_range import BatchFrameRangeControls
    from dialogs.batch_motion import (
        BatchMotionFilterControls, bind_folder_list_motion_menu,
        refresh_folder_list_motion_badges, sync_dialog_motion_sources,
    )

    advanced = QWidget()
    adv_lay = make_vbox(advanced, margins=10, spacing=12)

    order_card, order_lay = make_group(trans.t('batch_options_order_brightness'), spacing=8)
    dialog._add_checkables(order_lay, QCheckBox, (
        ('chk_reverse_order', 'chk_reverse_order', None, False, 'chk_reverse_order_hint'),
        ('chk_auto_defect_repair', 'chk_auto_defect_repair', None, False, 'chk_auto_defect_repair_hint'),
        ('chk_exposure_match', 'chk_exposure_match', dialog._sync_exposure_rgb, True, 'chk_exposure_match_hint'),
    ))
    dialog.chk_exposure_match_rgb = make_checkable(
        QCheckBox, 'chk_exposure_match_rgb', tooltip_key='chk_exposure_match_rgb_hint',
    )
    dialog.exposure_match_rgb_row = dialog._indented_row(order_lay, dialog.chk_exposure_match_rgb, stretch=True)
    dialog._add_checkables(order_lay, QCheckBox, (
        ('chk_base_correct', 'chk_base_correct', None, False, 'chk_base_correct_hint'),
    ))

    sensor_card, sensor_lay = make_group(trans.t('sensor_section'), spacing=8)
    dialog.sensor_cleanup = SensorCleanupControls('', False, show_scope=False)
    dialog.sensor_cleanup.path.textChanged.connect(lambda: dialog.update_single_folder_preview())
    dialog.finished.connect(lambda _res: dialog.sensor_cleanup.stop_inspection())
    sensor_lay.addWidget(dialog.sensor_cleanup)

    post_card, post_lay = make_group(trans.t('batch_options_postprocess'), spacing=8)
    dialog.chk_sharpen_output = make_checkable(
        QCheckBox, 'chk_sharpen_output', dialog._sync_sharpen_strength, tooltip_key='chk_sharpen_output_hint',
    )
    post_lay.addWidget(dialog.chk_sharpen_output)
    dialog.sharpen_strength_spin = make_spin(0, MAX_SHARPEN_STRENGTH, DEFAULT_SHARPEN_STRENGTH, suffix='%')
    strength_label = QLabel(trans.t('render_sharpen_strength'))
    strength_label.setBuddy(dialog.sharpen_strength_spin)
    dialog.sharpen_strength_row = dialog._indented_row(
        post_lay, strength_label, dialog.sharpen_strength_spin, stretch=True,
    )

    dialog.frame_range_controls = BatchFrameRangeControls(advanced)
    dialog.frame_range_controls.btn_preview.clicked.connect(
        lambda: dialog.frame_range_controls.open_preview(dialog),
    )
    dialog.frame_range_controls.changed.connect(
        lambda: sync_dialog_motion_sources(dialog, invalidate_scores=True),
    )

    dialog.motion_filter_controls = BatchMotionFilterControls(advanced)
    dialog.motion_filter_controls.filterChanged.connect(lambda: refresh_folder_list_motion_badges(dialog))
    dialog.finished.connect(lambda _res: dialog.motion_filter_controls.stop_scan())
    bind_folder_list_motion_menu(dialog)

    for widget, topic in (
        (dialog.chk_reverse_order, 'opt_reverse_order'),
        (dialog.chk_auto_defect_repair, 'opt_auto_defect_repair'),
        (dialog.chk_exposure_match, 'opt_exposure_match'),
        (dialog.chk_exposure_match_rgb, 'opt_exposure_match_rgb'),
        (dialog.chk_base_correct, 'opt_base_correct'),
        (dialog.chk_sharpen_output, 'opt_sharpen_output'),
        (sensor_card, 'sensor_cleanup'),
    ):
        register_help_target(widget, topic)

    for w in (order_card, sensor_card, post_card, dialog.frame_range_controls, dialog.motion_filter_controls):
        adv_lay.addWidget(w)
    return advanced
