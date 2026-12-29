"""UI layout builders, filmstrip sizing, window geometry, and shortcuts help mixin for RetouchDialog."""
from __future__ import annotations

import sys

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QDialog, QFrame,
    QGridLayout, QLabel, QListWidget, QRadioButton, QScrollArea,
    QSizePolicy, QSlider, QSpinBox, QSplitter, QStyle, QWidget,
)

from dialogs._retouch_widgets import (
    _ColorSwatchWidget,
    _FilmstripDelegate,
    _NumberRow,
    _RetouchCanvas,
    _RetouchIconButton,
    _add_wrapped_option,
    _canvas_shortcut_tip,
    _eliding_btn,
    _make_bold_label,
    _make_check_option,
    _muted_label,
)
from locales import trans
from ui._qt_builders import make_button, make_card, make_hbox, make_vbox
from ui.context_help import ContextHelpBeacon, ContextHelpManager, register_help_target
from utils.design_tokens import SPACE
from utils.logging_setup import get_logger
from utils.retouch import _STRIP_EDGE

_logger = get_logger(__name__)


def _retouch_attr(name: str, default=None):
    """Resolve monkeypatchable or shared symbols through dialogs.retouch when loaded."""
    mod = sys.modules.get("dialogs.retouch")
    return getattr(mod, name, default) if mod is not None else default


class _RetouchUiMixin:
    """Widget tree construction, filmstrip zoom/sizing, geometry persistence, and shortcuts dialog."""

    @staticmethod
    def _make_number_row(label: str, lo: int, hi: int, val: int, tooltip: str,
                         on_change, *, control_prefix: str | None = None,
                         header_widget: QWidget | None = None) -> _NumberRow:
        row = _NumberRow(label, lo, hi, val, header_widget=header_widget)
        row.setToolTip(tooltip)
        for child in (row.slider, row.spin, row._label):
            child.setToolTip(tooltip)
        if control_prefix:
            row.slider.setProperty("controlId", f"{control_prefix}_slider")
            row.spin.setProperty("controlId", f"{control_prefix}_spin")
        row.valueChanged.connect(on_change)
        return row

    def _build_ui(self) -> None:
        outer = make_vbox(self, margins=(8, 6, 8, 4), spacing=3)
        no_key = trans.t("retouch_no_shortcut")
        top, toolbar = self._build_header_and_toolbar(no_key)
        self._build_canvases()
        self._build_side_panel(no_key)
        strip, status = self._build_filmstrip_and_status()
        outer.addLayout(top)
        outer.addWidget(toolbar)
        outer.addWidget(self.splitter, 1)
        outer.addWidget(strip)
        outer.addLayout(status)
        self._stroke_lock_widgets = [
            self.btn_undo, self.btn_redo, self.btn_save_checkpoint,
            self.btn_load_checkpoint, self.btn_save_project, self.btn_before,
            self.btn_locate_frame, self.btn_shortcuts,
            self.frame_list, self.frame_spin, self.frame_slider, self.btn_prev, self.btn_next,
            self.rb_source, self.rb_detail, self.rb_restore, self.rb_exposure, self.rb_clone,
            self.num_detail_strength, self.chk_detail_auto, self.num_exposure, self.num_diameter, self.num_hardness, self.num_opacity,
            self.num_color_tolerance, self.num_brightness, self.chk_auto_brightness,
            self.spin_offset_x, self.spin_offset_y, self.btn_auto_align, self.btn_reset_offset,
            self.rb_clone_area, self.rb_clone_pattern, self.btn_pick_clone,
            self.chk_sharp, self.chk_depth_map, self.depth_overlay_controls,
            self.btn_restore_all, self.btn_tones, self.btn_auto_bg, self.chk_missing,
            self.btn_save_missing, self.btn_apply,
        ]

    def _build_header_and_toolbar(self, no_key: str):
        save_key = _retouch_attr("_CHECKPOINT_SAVE_KEY", "Ctrl+Shift+K")
        load_key = _retouch_attr("_CHECKPOINT_LOAD_KEY", "Ctrl+Shift+L")
        top = make_hbox(spacing=8)
        self.lbl_title = _make_bold_label()
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_source_summary = _muted_label(ignored=True)
        self.lbl_unsaved = _muted_label()
        title_col = make_vbox(margins=0, spacing=0)
        title_col.addWidget(self.lbl_title)
        title_col.addWidget(self.lbl_source_summary)
        top.addLayout(title_col, 1)
        top.addWidget(self.lbl_unsaved)

        toolbar = QWidget()
        toolbar_layout = make_hbox(toolbar, margins=0, spacing=4)
        for attr, kind, name_key, cid, tip, slot in (
            ("btn_undo", "undo", "retouch_undo", "retouch_undo",
             trans.t("retouch_tip_undo") + " (Ctrl+Z)", self._undo),
            ("btn_redo", "redo", "retouch_redo", "retouch_redo",
             trans.t("retouch_tip_redo") + " (Ctrl+Y / Ctrl+Shift+Z)", self._redo),
            ("btn_save_checkpoint", "save_checkpoint", "retouch_checkpoint_save", "retouch_save_checkpoint",
             f"{trans.t('retouch_tip_save')} ({save_key})\n{trans.t('retouch_shortcut_scope')}",
             self._save_checkpoint),
            ("btn_load_checkpoint", "load_checkpoint", "retouch_checkpoint_load", "retouch_load_checkpoint",
             f"{trans.t('retouch_tip_load')} ({load_key})\n{trans.t('retouch_shortcut_scope')}",
             self._load_checkpoint),
            ("btn_before", "before", "retouch_before_short", "retouch_before",
             f"{trans.t('retouch_shortcut_before')} (Tab)\n{trans.t('retouch_shortcut_scope')}", None),
            ("btn_locate_frame", "locate_frame", "retouch_locate_frame_short", "retouch_locate_frame",
             trans.t("retouch_locate_frame_hint") + " (F9)", self._locate_contributing_frame),
            ("btn_shortcuts", "shortcuts", "retouch_open_shortcuts", "retouch_shortcuts",
             trans.t("retouch_tip_shortcuts") + "\n" + no_key, self._show_shortcuts),
        ):
            btn = _RetouchIconButton(kind, trans.t(name_key), parent=toolbar)
            btn.setProperty("controlId", cid)
            btn.setToolTip(tip)
            if slot is not None:
                btn.clicked.connect(slot)
            setattr(self, attr, btn)
        self.btn_before.pressed.connect(lambda: self._press_preview("before"))
        self.btn_before.released.connect(lambda: self._release_preview("before"))
        self.btn_save_project = make_button(
            trans.t("retouch_project_save"), self._save_resumable_project,
            object_name="secondaryButton", auto_default=False, control_id="retouch_save_project",
            tooltip=trans.t("retouch_project_save_tip"), parent=toolbar)
        register_help_target(self.btn_save_project, "retouch_resumable_project")
        self.btn_context_help = ContextHelpBeacon(toolbar)
        parent_mgr = getattr(self.parent(), "_context_help_manager", None)
        self._owned_help_manager = None if parent_mgr is not None else ContextHelpManager(self)
        self.btn_context_help._manager = parent_mgr or self._owned_help_manager

        for group in ((self.btn_undo, self.btn_redo),
                      (self.btn_save_checkpoint, self.btn_load_checkpoint, self.btn_save_project),
                      (self.btn_before, self.btn_locate_frame)):
            for widget in group:
                toolbar_layout.addWidget(widget)
            if group[0] is not self.btn_before:
                sep = QFrame(toolbar)
                sep.setFrameShape(QFrame.Shape.VLine)
                sep.setFrameShadow(QFrame.Shadow.Sunken)
                sep.setFixedHeight(20)
                toolbar_layout.addWidget(sep)
        toolbar_layout.addStretch(1)
        toolbar_layout.addWidget(self.btn_shortcuts)
        toolbar_layout.addWidget(self.btn_context_help)
        register_help_target(toolbar, "retouch_toolbar")
        register_help_target(self, "retouch_tools")
        return top, toolbar

    def _build_canvases(self) -> None:
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.left_panel = QWidget()
        left_layout = make_vbox(self.left_panel, margins=0, spacing=3)
        self.lbl_source_header = _muted_label(trans.t("retouch_stack"), ignored=True)
        self.source_canvas = _RetouchCanvas(self, "source")
        left_layout.addWidget(self.lbl_source_header)
        left_layout.addWidget(self.source_canvas, 1)

        right_panel = QWidget()
        right_layout = make_vbox(right_panel, margins=0, spacing=3)
        self.lbl_result_header = _muted_label(trans.t("retouch_result_title"), ignored=True)
        self.lbl_zoom = QLabel(trans.t("retouch_zoom_level").format(percent=100))
        self.lbl_zoom.setObjectName("retouchZoom")
        self.lbl_zoom.setProperty("controlId", "retouch_zoom")
        result_heading = make_hbox(margins=0)
        result_heading.addWidget(self.lbl_result_header, 1)
        result_heading.addWidget(self.lbl_zoom, 0, Qt.AlignmentFlag.AlignRight)
        self.result_canvas = _RetouchCanvas(self, "result")
        right_layout.addLayout(result_heading)
        self.lbl_zoom.ensurePolished()
        self.lbl_source_header.setMinimumHeight(self.lbl_zoom.sizeHint().height())
        right_layout.addWidget(self.result_canvas, 1)
        for panel in (self.left_panel, right_panel):
            self.splitter.addWidget(panel)

    def _build_side_panel(self, no_key: str) -> None:
        exposure_key = _retouch_attr("_EXPOSURE_KEY", Qt.Key.Key_X)
        self.side_scroll = QScrollArea()
        self.side_scroll.setWidgetResizable(True)
        self.side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.side_scroll.setMinimumWidth(240)
        self.side_scroll.setMaximumWidth(340)
        self.side_panel = QWidget()
        side = make_vbox(self.side_panel, margins=(6, 0, 12, 4), spacing=6)

        tools_card, tools_layout = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        tools_hdr = make_hbox(margins=0, spacing=6)
        self.lbl_active_tool = _muted_label(trans.t("retouch_tool_source"))
        self.lbl_active_tool.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tools_hdr.addWidget(_make_bold_label(trans.t("retouch_tools")))
        tools_hdr.addWidget(self.lbl_active_tool, 1)
        tools_layout.addLayout(tools_hdr)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        tool_strip = make_hbox(margins=0, spacing=6)
        for idx, (attr, tool, name_key, tip, cid) in enumerate((
            ("rb_source", "source", "retouch_tool_source", trans.t("retouch_help") + " (B)", None),
            ("rb_detail", "detail", "retouch_tool_detail", trans.t("retouch_detail_hint") + " (D)", "retouch_tool_detail"),
            ("rb_restore", "restore", "retouch_tool_restore", trans.t("retouch_help_restore") + " (E)", None),
            ("rb_exposure", "exposure", "retouch_tool_exposure",
             _canvas_shortcut_tip("retouch_exposure_hint", exposure_key), None),
            ("rb_clone", "clone", "retouch_tool_clone", trans.t("retouch_clone_hint") + " (S)", "retouch_tool_clone"),
        )):
            btn = _RetouchIconButton(tool, trans.t(name_key), checkable=True, size=34)
            btn.setToolTip(tip)
            if cid:
                btn.setProperty("controlId", cid)
            btn.toggled.connect(lambda on, t=tool: self._set_tool(t) if on else None)
            self.tool_group.addButton(btn, idx)
            tool_strip.addWidget(btn)
            setattr(self, attr, btn)
        tool_strip.addStretch(1)
        tools_layout.addLayout(tool_strip)
        side.addWidget(tools_card)
        register_help_target(tools_card, "retouch_tools")

        brush_card, brush_layout = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        for attr, label, lo, hi, val, tip, cb, cprefix in (
            ("num_exposure", trans.t("retouch_exposure_amount"), -200, 200, 50,
             trans.t("retouch_exposure_hint") + "\n" + no_key,
             lambda v: None if self.doc.stroke_active else setattr(self.doc, "exposure", v / 100.0), None),
            ("num_diameter", trans.t("retouch_diameter"), 1, 2048, self.doc.diameter,
             trans.t("retouch_brush_wheel_hint") + " ([ / ])", self._on_brush_changed, "retouch_diameter"),
            ("num_hardness", "", 0, 100, int(round(self.doc.hardness * 100)),
             trans.t("retouch_tip_hardness") + "\n" + no_key, self._on_brush_changed, "retouch_hardness"),
            ("num_opacity", "", 1, 100, int(round(self.doc.opacity * 100)),
             trans.t("retouch_tip_opacity") + "\n" + no_key, self._on_brush_changed, "retouch_opacity"),
        ):
            row = self._make_number_row(label, lo, hi, val, tip, cb, control_prefix=cprefix)
            brush_layout.addWidget(row)
            setattr(self, attr, row)
        side.addWidget(brush_card)
        register_help_target(brush_card, "retouch_brush_params")

        self._build_source_and_clone_cards(side, no_key)
        self._build_overlays_card_and_footer(side, no_key)

    def _build_source_and_clone_cards(self, side, no_key: str) -> None:
        self.source_options_box, src_opts = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        self.color_tolerance_swatch = _ColorSwatchWidget(size=18)
        self.color_tolerance_swatch.setProperty("controlId", "retouch_color_tolerance_swatch")
        self.color_tolerance_swatch.setToolTip(trans.t("retouch_color_swatch_empty"))
        self.num_color_tolerance = self._make_number_row(
            "", 0, 100, self.doc.color_tolerance,
            trans.t("retouch_color_tolerance_hint") + "\n" + no_key,
            self._on_color_tolerance_changed, control_prefix="retouch_color_tolerance",
            header_widget=self.color_tolerance_swatch)
        self.num_brightness = self._make_number_row(
            "", -50, 50, self.doc.brush_brightness,
            trans.t("retouch_brightness_hint") + "\n" + no_key,
            self._on_brightness_changed, control_prefix="retouch_brightness")
        src_opts.addWidget(self.num_color_tolerance)
        src_opts.addWidget(self.num_brightness)
        self.chk_auto_brightness, _ = _make_check_option(
            src_opts, "retouch_brightness_auto", trans.t("retouch_brightness_auto_hint") + "\n" + no_key,
            lambda on: None if self.doc.stroke_active else self.doc.set_brush_auto_brightness(on),
            control_id="retouch_brightness_auto")
        lbl_offset = QLabel(trans.t("retouch_local_offset"))
        lbl_offset.setWordWrap(True)
        lbl_offset.setToolTip(trans.t("retouch_local_offset_hint"))
        src_opts.addWidget(lbl_offset)
        offset_row = make_hbox(margins=0, spacing=SPACE["xs"])
        for attr, prefix in (("spin_offset_x", "X "), ("spin_offset_y", "Y ")):
            spin = QSpinBox()
            spin.setProperty("compactSpin", True)
            spin.setRange(-self.doc.MAX_SOURCE_OFFSET, self.doc.MAX_SOURCE_OFFSET)
            spin.setPrefix(prefix)
            spin.setMinimumWidth(68)
            spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            spin.setKeyboardTracking(False)
            spin.setToolTip(trans.t("retouch_local_offset_hint"))
            spin.valueChanged.connect(self._on_source_offset_changed)
            offset_row.addWidget(spin, 1)
            setattr(self, attr, spin)
        src_opts.addLayout(offset_row)
        offset_btns = make_hbox(margins=0, spacing=SPACE["xs"])
        self.btn_auto_align = _eliding_btn(
            trans.t("retouch_auto_align_patch"), self._auto_align_patch,
            tip=trans.t("retouch_auto_align_patch_hint"), layout=offset_btns, stretch=2,
            control_id="retouch_auto_align_patch")
        self.btn_reset_offset = _eliding_btn(
            trans.t("retouch_reset_offset"), self._reset_source_offset,
            tip=trans.t("retouch_reset_offset_hint"), layout=offset_btns, stretch=1,
            control_id="retouch_reset_offset")
        src_opts.addLayout(offset_btns)
        side.addWidget(self.source_options_box)
        register_help_target(self.source_options_box, "retouch_source_options")

        self._build_detail_card(side, no_key)
        self.clone_options_box, clone_opts = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        self.clone_mode_group = QButtonGroup(self)
        for idx, (attr, mode, key, tip) in enumerate((
            ("rb_clone_area", "area", "retouch_clone_mode_area", "retouch_clone_mode_area_hint"),
            ("rb_clone_pattern", "pattern", "retouch_clone_mode_pattern", "retouch_clone_mode_pattern_hint"),
        )):
            rb = QRadioButton(trans.t(key))
            rb.setToolTip(trans.t(tip))
            rb.toggled.connect(lambda on, m=mode: self._set_clone_mode(m) if on else None)
            self.clone_mode_group.addButton(rb, idx)
            _add_wrapped_option(clone_opts, rb)
            setattr(self, attr, rb)
        self.rb_clone_area.setChecked(True)
        self.btn_pick_clone = _eliding_btn(
            trans.t("retouch_clone_pick"), self._toggle_pick_clone, checkable=True,
            tip=trans.t("retouch_clone_pick_hint"), layout=clone_opts, control_id="retouch_clone_pick")
        self.lbl_clone_origin = _muted_label(trans.t("retouch_clone_origin_unset"), wrap=True)
        clone_opts.addWidget(self.lbl_clone_origin)
        side.addWidget(self.clone_options_box)
        register_help_target(self.clone_options_box, "retouch_clone_options")

    def _build_overlays_card_and_footer(self, side, no_key: str) -> None:
        tones_key = _retouch_attr("_TONES_KEY", Qt.Key.Key_T)
        auto_bg_key = _retouch_attr("_AUTO_BACKGROUND_KEY", Qt.Key.Key_A)
        overlays_card, ov_layout = make_card("card", margins=SPACE["sm"], spacing=SPACE["xs"])
        self.chk_sharp, _ = _make_check_option(
            ov_layout, "retouch_show_sharpness",
            f"{trans.t('retouch_show_sharpness_hint')}\n{trans.t('retouch_sharpness_legend')}\n{no_key}",
            self._toggle_sharpness, control_id="retouch_sharpness")
        self.lbl_sharp_state = _muted_label(wrap=True, visible=False)
        ov_layout.addWidget(self.lbl_sharp_state)
        self.chk_depth_map, _ = _make_check_option(
            ov_layout, "retouch_show_depth_map", trans.t("retouch_show_depth_map_hint") + "\n" + no_key,
            self._toggle_depth_map, control_id="retouch_depth_map")
        self.lbl_depth_state = _muted_label(wrap=True, visible=False)
        ov_layout.addWidget(self.lbl_depth_state)
        self.depth_overlay_controls = self._build_depth_overlay_controls()
        ov_layout.addWidget(self.depth_overlay_controls)
        self.chk_changes, _ = _make_check_option(
            ov_layout, "retouch_show_changes", trans.t("retouch_show_changes_hint") + "\n" + no_key,
            self._toggle_changes, control_id="retouch_show_changes")
        self.btn_auto_bg = _eliding_btn(
            trans.t("retouch_auto_bg") + "…", self._auto_background, layout=ov_layout,
            tip=_canvas_shortcut_tip("retouch_auto_bg_hint", auto_bg_key),
            control_id="retouch_auto_background")
        self.chk_missing, self.missing_option_row = _make_check_option(
            ov_layout, "retouch_missing_show", trans.t("retouch_missing_legend") + "\n" + no_key,
            self._toggle_missing, control_id="retouch_missing_data")
        self.btn_save_missing = _eliding_btn(
            trans.t("retouch_missing_save"), self._save_missing, layout=ov_layout, visible=False,
            tip=f"{trans.t('retouch_missing_save')}\n{trans.t('retouch_missing_legend')}\n{no_key}",
            control_id="retouch_save_missing")
        self.btn_tones = _eliding_btn(
            trans.t("retouch_tones_title") + "…", self._adjust_tones, layout=ov_layout,
            tip=_canvas_shortcut_tip("retouch_tones_hint", tones_key))
        self.btn_restore_all = _eliding_btn(
            trans.t("retouch_restore_all"), self._restore_all,
            tip=trans.t("retouch_restore_all_confirm") + "\n" + no_key, control_id="retouch_restore")
        side.addWidget(overlays_card)
        register_help_target(overlays_card, "retouch_overlays")
        side.addStretch(1)

        self.btn_apply = _eliding_btn(
            trans.t("retouch_apply"), self._apply, object_name="primaryButton",
            tip=trans.t("retouch_apply_hint") + " (Ctrl+Enter)", control_id="retouch_apply")
        self.btn_apply.setDefault(False)
        self.btn_cancel = make_button(
            trans.t("btn_cancel"), self.reject, control_id="retouch_cancel",
            tooltip=trans.t("retouch_tip_cancel") + " (Esc)", auto_default=False)

        self.side_scroll.setWidget(self.side_panel)
        self.side_container = QWidget()
        side_outer = make_vbox(self.side_container, margins=0, spacing=4)
        side_outer.addWidget(self.side_scroll, 1)
        footer = QWidget()
        footer_layout = make_vbox(footer, margins=(6, 0, 12, 0), spacing=8)
        footer_layout.addWidget(self.btn_restore_all)
        footer_actions = make_hbox(margins=0, spacing=6)
        footer_actions.addWidget(self.btn_cancel, 1)
        footer_actions.addWidget(self.btn_apply, 2)
        footer_layout.addLayout(footer_actions)
        side_outer.addWidget(footer)
        self.side_container.setMinimumWidth(240)
        self.side_container.setMaximumWidth(340)
        self.splitter.addWidget(self.side_container)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setSizes([470, 470, 276])

    def _build_filmstrip_and_status(self):
        from ui.right_panel import ElidingLabel

        strip = QWidget()
        self._filmstrip = strip
        strip_layout = make_vbox(strip, margins=(4, 2, 4, 2), spacing=2)
        strip_row = make_hbox(spacing=4)
        self.btn_prev = make_button(
            "◀", self._prev_frame, object_name="retouchStripNav",
            tooltip=trans.t("label_preview_prev"), auto_default=False)
        self.btn_prev.setAccessibleName(trans.t("label_preview_prev"))
        self.btn_prev.setFixedWidth(32)
        self.frame_list = QListWidget()
        self.frame_list.setObjectName("retouchFilmstrip")
        self.frame_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.frame_list.setFlow(QListWidget.Flow.LeftToRight)
        self.frame_list.setWrapping(False)
        self.frame_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.frame_list.setMovement(QListWidget.Movement.Static)
        self.frame_list.setUniformItemSizes(True)
        self.frame_list.setToolTip(trans.t('retouch_filmstrip_size_hint'))
        self.frame_list.setAccessibleDescription(self.frame_list.toolTip())
        self.frame_list.setAccessibleName(trans.t("label_preview_frame"))
        self._filmstrip_delegate = _FilmstripDelegate(self.frame_list, self.doc)
        self.frame_list.setItemDelegate(self._filmstrip_delegate)
        self.frame_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.frame_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.frame_list.currentRowChanged.connect(
            lambda r: None if (self._syncing_frames or r < 0) else self._select_frame(r))
        self.btn_next = make_button(
            "▶", self._next_frame, object_name="retouchStripNav",
            tooltip=trans.t("label_preview_next"), auto_default=False)
        self.btn_next.setAccessibleName(trans.t("label_preview_next"))
        self.btn_next.setFixedWidth(32)
        self.frame_spin = QSpinBox()
        self.frame_spin.setProperty("compactSpin", True)
        self.frame_spin.setRange(1, 1)
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.setAccessibleName(trans.t("label_preview_frame"))
        self.frame_spin.ensurePolished()
        self.frame_spin.setFixedWidth(self.frame_spin.minimumSizeHint().width())
        self.frame_spin.valueChanged.connect(
            lambda v: None if self._syncing_frames else self._select_frame(int(v) - 1))
        for w, st in ((self.btn_prev, 0), (self.frame_list, 1), (self.btn_next, 0), (self.frame_spin, 0)):
            strip_row.addWidget(w, st) if st else strip_row.addWidget(w)
        strip_layout.addLayout(strip_row)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setProperty("controlId", "retouch_frame")
        self.frame_slider.setRange(0, 0)
        self.frame_slider.setSingleStep(1)
        self.frame_slider.setPageStep(1)
        self.frame_slider.setToolTip(trans.t("retouch_stack_hint"))
        self.frame_slider.setAccessibleName(trans.t("label_preview_frame"))
        self.frame_slider.valueChanged.connect(
            lambda v: None if self._syncing_frames else self._select_frame(int(v)))
        strip_layout.addWidget(self.frame_slider)
        self._size_filmstrip(_STRIP_EDGE)
        strip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        register_help_target(strip, "retouch_filmstrip")

        status = make_vbox(margins=(6, 0, 6, 0), spacing=2)
        status_row = make_hbox()
        self.lbl_coords = QLabel()
        self.lbl_frame_status = ElidingLabel("", elide_mode=Qt.TextElideMode.ElideMiddle)
        self.lbl_state = ElidingLabel("")
        self.lbl_state.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_undo_status = ElidingLabel("")
        self.lbl_undo_status.setProperty("controlId", "retouch_undo_status")
        status_row.addWidget(self.lbl_coords)
        status_row.addWidget(self.lbl_frame_status, 1)
        status_row.addWidget(self.lbl_state, 1)
        status.addLayout(status_row)
        status.addWidget(self.lbl_undo_status)
        return strip, status

    def _size_filmstrip(self, size):
        view = self.frame_list
        view.ensurePolished()
        grid_height = size + max(18, view.fontMetrics().height() + 4) + 12
        list_height = grid_height + max(14, view.horizontalScrollBar().sizeHint().height()) + 6
        view.setIconSize(QSize(size, size))
        view.setGridSize(QSize(size + 16, grid_height))
        view.setFixedHeight(list_height)
        self._filmstrip.setFixedHeight(list_height + max(20, self.frame_slider.sizeHint().height()) + 8)

    def _zoom_filmstrip(self, event):
        from utils.settings_store import RETOUCH_FILMSTRIP_SIZE_KEY, get_settings

        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta:
            return
        size_min = _retouch_attr("_FILMSTRIP_SIZE_MIN", 48)
        size_max = _retouch_attr("_FILMSTRIP_SIZE_MAX", 112)
        size_step = _retouch_attr("_FILMSTRIP_SIZE_STEP", 16)
        view = self.frame_list
        size = view.iconSize().width()
        steps = max(1, abs(delta) // 120)
        target = max(size_min, min(size_max, size + (size_step if delta > 0 else -size_step) * steps))
        if target != size:
            row = view.indexAt(event.position().toPoint()).row()
            self._size_filmstrip(target)
            item = view.item(row) if row >= 0 else view.currentItem()
            if item is not None:
                view.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            get_settings().setValue(RETOUCH_FILMSTRIP_SIZE_KEY, target)

    def _restore_geometry(self) -> None:
        from utils.settings_store import RETOUCH_FILMSTRIP_SIZE_KEY, get_settings
        size_min = _retouch_attr("_FILMSTRIP_SIZE_MIN", 48)
        size_max = _retouch_attr("_FILMSTRIP_SIZE_MAX", 112)
        settings = get_settings()
        try:
            size = settings.value(RETOUCH_FILMSTRIP_SIZE_KEY, _STRIP_EDGE, type=int)
        except (TypeError, ValueError):
            size = _STRIP_EDGE
        self._size_filmstrip(max(size_min, min(size_max, size)))
        geometry = settings.value("retouch/geometry")
        restored = self.restoreGeometry(geometry) if geometry is not None else False
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            style = self.style()
            frame = style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, self)
            title = style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, self)
            max_w, max_h = max(1, avail.width() - 2 * frame), max(1, avail.height() - title - 2 * frame)
            self.setMinimumSize(min(900, max_w), min(600, max_h))
            if not restored:
                self.resize(min(1280, max(900, avail.width() - 80)), min(820, max(600, avail.height() - 100)))
            self.resize(min(self.width(), max_w), min(self.height(), max_h))
        state = settings.value("retouch/splitter")
        if state is not None:
            self.splitter.restoreState(state)
            sizes = self.splitter.sizes()
            if len(sizes) >= 2 and min(sizes[:2]) == 0:
                self.splitter.setSizes([1, 1, max(240, sizes[2])])

    def _save_geometry(self) -> None:
        try:
            from utils.settings_store import get_settings
            settings = get_settings()
            if not self.isFullScreen():
                settings.setValue("retouch/geometry", self.saveGeometry())
            settings.setValue("retouch/splitter", self.splitter.saveState())
        except Exception:
            _logger.debug("retouch geometry save failed", exc_info=True)

    def _show_shortcuts(self) -> None:
        exposure_key = _retouch_attr("_EXPOSURE_KEY", Qt.Key.Key_X)
        tones_key = _retouch_attr("_TONES_KEY", Qt.Key.Key_T)
        auto_bg_key = _retouch_attr("_AUTO_BACKGROUND_KEY", Qt.Key.Key_A)
        save_key = _retouch_attr("_CHECKPOINT_SAVE_KEY", "Ctrl+Shift+K")
        load_key = _retouch_attr("_CHECKPOINT_LOAD_KEY", "Ctrl+Shift+L")
        dialog = QDialog(self)
        dialog.setWindowTitle(trans.t('retouch_shortcuts_help'))
        dialog.setProperty('controlId', 'retouch_shortcuts_dialog')
        root = make_vbox(dialog)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        page = QWidget()
        content = make_vbox(page)
        note = QLabel(trans.t('retouch_shortcut_scope'))
        note.setWordWrap(True)
        content.addWidget(note)
        for title, entries in (
            ('retouch_shortcut_navigation', (
                ('F', 'retouch_fit'), ('1', 'retouch_zoom_100'), ('+ / −', 'retouch_shortcut_zoom'),
                (', / .', 'retouch_shortcut_frames'), ('F9', 'retouch_locate_frame_hint'),
                ('F11', 'compare_fullscreen'))),
            ('retouch_tools', (
                ('B', 'retouch_tool_source'), ('D', 'retouch_tool_detail'), ('E', 'retouch_tool_restore'),
                ('S', 'retouch_tool_clone'),
                (chr(exposure_key), 'retouch_tool_exposure'), ('Alt + Click', 'retouch_clone_pick_hint'),
                ('Shift + ↑↓←→', 'retouch_local_offset_hint'), ('[ / ]', 'retouch_diameter'),
                (trans.t('retouch_shortcut_ctrl_wheel'), 'retouch_diameter'),
                (trans.t('retouch_shortcut_left_drag'), 'retouch_shortcut_paint'))),
            ('retouch_shortcut_preview', (
                ('Tab', 'retouch_shortcut_before'), ('Alt', 'retouch_shortcut_source'),
                (trans.t('retouch_shortcut_wheel'), 'retouch_shortcut_zoom'),
                (trans.t('retouch_shortcut_pan_keys'), 'retouch_shortcut_pan'))),
            ('retouch_shortcut_actions', (
                (chr(tones_key), 'retouch_tones_title'), (chr(auto_bg_key), 'retouch_auto_bg'),
                ('Ctrl+Z', 'retouch_undo'), ('Ctrl+Y / Ctrl+Shift+Z', 'retouch_redo'),
                (save_key, 'retouch_checkpoint_save'),
                (load_key, 'retouch_checkpoint_load'),
                ('Ctrl+Enter', 'retouch_apply'), ('Esc', 'retouch_shortcut_escape'))),
        ):
            content.addWidget(_make_bold_label(trans.t(title)))
            grid = QGridLayout()
            grid.setHorizontalSpacing(20)
            grid.setVerticalSpacing(8)
            grid.setColumnStretch(1, 1)
            for row, (keys, key) in enumerate(entries):
                shortcut, description = QLabel(keys), QLabel(trans.t(key))
                shortcut.setTextFormat(Qt.TextFormat.PlainText)
                description.setWordWrap(True)
                grid.addWidget(shortcut, row, 0, Qt.AlignmentFlag.AlignTop)
                grid.addWidget(description, row, 1)
            content.addLayout(grid)
        content.addStretch()
        scroll.setWidget(page)
        root.addWidget(scroll, 1)
        root.addWidget(make_button(trans.t('dialog_close'), dialog.accept), 0, Qt.AlignmentFlag.AlignRight)
        dialog.resize(680, 650)
        dialog.exec()
        dialog.deleteLater()
