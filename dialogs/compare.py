"""Interactive comparison using one aligned stack and one inspection region."""
from constants import RESOURCE_PREFERENCE_DEFAULT
import os
from collections import OrderedDict
from collections.abc import Mapping

from PyQt6.QtCore import QByteArray, QEvent, QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QFrame, QGridLayout, QLabel, QProgressBar, QScrollArea,
    QSizePolicy, QSlider, QSplitter, QStackedWidget, QTabWidget, QWidget,
)

from controllers.output_manager import workspace_fusions
from core.algorithms import (
    FUSION_DEFAULT, alignment_steps, default_base_frame, desktop_registration_parameters,
    fusion_algorithms, get_fusion, get_fusion_or_none, registration_parameter_specs,
    resolve_fusion_parameters,
)
from ui.compare_worker import AlignmentWorker, DisplayWorker, PreviewWorker
from core.experimental import alignment_is_locked
from core.source_frames import (
    PREVIEW_EDGE, ProcessedFrame, SourceFrame, display_image, preview_ready, validate_frame_source,
)
from core.source_previews import DISPLAY_REGION_MAX_SIDE
from ui.source_preview_workers import SourcePreviewWorker, SourceRegionWorker
from dialogs.compare_controls import ActionFlowPanel, FittingRow, MethodFlowPanel, add_combo_setting, make_preview_size_controls
from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.algorithm_combo import (
    desktop_alignment_lock_reason, fill_alignment_combo, fusion_label, fusion_lock_reason,
    fusion_method_groups, selected_item_enabled, visible_fusion_algorithms)
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import register_help_target
from ui.frame_pixels import PREVIEW_MAX_SIDE, BoundedPreviewWorker
from ui.qt_image_utils import cv2_to_pixmap
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH
from utils.settings_store import get_settings
from widgets._canvas_pyramid import compare_array_pyramid, compare_dialog_entry_pyramid
from widgets.compare_canvas import DEFAULT_DETAIL_SIZE, DetailCanvas, SourceCanvas
from widgets.flow_layout import FlowPanel


def _method_label(method):
    return trans.t(get_fusion(method).label_key)


def _supports_resize(algorithm):
    spec = get_fusion_or_none(algorithm)
    return True if spec is None else spec.supports_resize


def _contains(bounds, region):
    if region is None:
        return False
    bx, by, bw, bh = bounds
    x, y, width, height = region
    return width > 0 and height > 0 and x >= bx and y >= by and x + width <= bx + bw and y + height <= by + bh


class CompareDialog(QDialog):
    """Edit each method independently; publish only current preview requests."""

    _MAX_FRAME_PREVIEW_ENTRIES = 16
    _MAX_FRAME_PREVIEW_BYTES = 64 * 1024 * 1024

    def __init__(self, window_main, parent=None):
        super().__init__(parent or window_main)
        self.window_main = window_main
        self.setWindowTitle(trans.t("compare_title"))
        self.resize(1280, 820)
        self._default_width = 1280
        if (screen := self.screen() or QApplication.primaryScreen()) is not None:
            avail = screen.availableGeometry()
            self._default_width = min(1280, max(480, avail.width() - 80))
            self.resize(self._default_width, min(820, max(360, avail.height() - 100)))
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        self._windowed_geometry = None
        if hasattr(window_main, "effective_stack"):
            images, names, indices = window_main.effective_stack()
            self._raw_frames, self._source_names, self._source_indices = list(images), list(names), list(indices)
        else:
            self._raw_frames = list(getattr(window_main, "raw_images", None) or [])
            self._source_names = list(getattr(window_main, "image_filenames", None) or [])
            self._source_indices = list(range(len(self._raw_frames)))
        self._total_frames = len(getattr(window_main, "raw_images", None) or [])
        self._frames = self._raw_frames
        self._aligned_frames = self._defect_repair = self._worker = self._reference_worker = None
        self._worker_kind = self._layout_state = self._viewport_request = self._editing_alignment = None
        self._reverse_registration = self._working_inputs = self._published = self._publishing = False
        self._cancel_requested = self._auto_enabled = self._closing = self._finalized = False
        self._epoch = self._revision = self._source_preview_generation = self._frame_preview_bytes = 0
        self._viewport_next = self._viewport_serial = self._ref_index = 0
        self._active_revision = -1
        self._viewport_tiles = ()
        self._active_method = self._selected_method = ""
        self._close_code = QDialog.DialogCode.Rejected
        self._frame_preview_cache = OrderedDict()
        self._source_preview_workers, self._display_workers, self._active_keys = {}, {}, {}
        self._results, self._full_results, self._reused_full, self._errors = {}, {}, {}, {}
        self._cards, self._card_status, self._canvases = {}, {}, {}
        self._method_params, self._parameter_panels, self._param_rows, self.param_widgets = {}, {}, {}, {}
        self._registration_drafts = {}
        self._stale_methods, self._cancelled_methods, self._edited_parameters = set(), set(), set()
        self._detail_size = max(160, min(960, get_settings().value("compare/preview_size", DEFAULT_DETAIL_SIZE, type=int)))
        self._shared = self._collect_shared_settings()
        if (masks := getattr(window_main, "fusion_masks", {})):
            self._shared["fusion_masks"] = {
                idx: masks[row] for idx, row in enumerate(self._source_indices) if row in masks
            }
        self._source_revision = int(getattr(window_main, "source_revision", 0))
        self._source_content_revision = int(getattr(window_main, "source_content_revision", 0))
        self._workspace_outputs = [
            rec for rec in workspace_fusions(window_main)
            if rec.context.matches_stack(
                self._source_revision, self._source_indices, content_revision=self._source_content_revision)
        ]
        manager = getattr(window_main, "label_manager", None)
        frame_ids = manager.frame_ids("input") if manager is not None else []
        self._frame_ids = [frame_ids[i] for i in self._source_indices] if frame_ids else None
        from core.fusion_color import plan_fusion_colors
        from core.image_loader import stack_icc_profile
        from utils.scalebar import effective_px_um

        def _pick(attr):
            seq = getattr(window_main, attr, ())
            return [seq[i] for i in self._source_indices] if len(seq) == self._total_frames else []

        self._calibration = {
            "pixel_size_um": effective_px_um(window_main),
            "source_px_um": getattr(window_main, "source_px_um", None),
            "source_scale_factor": getattr(window_main, "current_scale_factor", 1.0),
            "icc_profile": stack_icc_profile(window_main, self._source_indices),
            "linear_dng_metadata": getattr(window_main, "linear_dng_metadata", None),
            "source_paths": _pick("image_source_paths"),
            "frame_exif": _pick("image_source_exifs"),
            "frame_icc_profiles": _pick("image_icc_profiles"),
        }
        self._fusion_color = plan_fusion_colors(self._raw_frames, self._calibration["frame_icc_profiles"])
        if self._fusion_color is not None:
            self._calibration["icc_profile"] = self._fusion_color.output_profile

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(180)
        self._preview_timer.timeout.connect(self._start_request)
        self._layout_timer = QTimer(self)
        self._layout_timer.setSingleShot(True)
        self._layout_timer.timeout.connect(self._refresh_layout)
        self._build_ui()
        settings = get_settings()
        if isinstance(geometry := settings.value("compare/geometry"), QByteArray):
            # Qt keeps a restored window inside the current screen; honour the size it kept.
            self.restoreGeometry(geometry)
        if isinstance(splitter_state := settings.value("compare/splitter"), QByteArray):
            self.split.restoreState(splitter_state)
            self.split.setChildrenCollapsible(False)
            stored = self.split.sizes()
            # A stored split wider than this window would widen it to the preview minimum.
            if sum(stored) <= self.width():
                self.split.setSizes(stored)
        if isinstance(vertical_state := settings.value("compare/settings_splitter"), QByteArray):
            self._settings_splitter.restoreState(vertical_state)
            self._settings_splitter.setChildrenCollapsible(False)
        self._update_source_summary()
        method = (window_main.current_fusion_method()
                  if hasattr(window_main, "current_fusion_method") else FUSION_DEFAULT)
        box = self._checks.get(self._first_available_method() if method == "none" else method)
        self._reuse_workspace_outputs()
        self._show_frame(0)
        if self._selected_methods():
            self._sync_method_panels()
            self._refresh_panes()
            self.btn_run.setEnabled(len(self._raw_frames) >= 2)
            self._update_adopt_actions()
            self._preview_timer.stop()
            self._set_idle()
        elif box is not None and box.isEnabled():
            box.setChecked(True)
        else:
            self._sync_method_panels()
            self._sync_inspection()
            self._update_adopt_actions()
            self.btn_run.setEnabled(False)
            if box is not None:
                self.status_label.setText(box.property("unavailableReason"))
        for ctrl in ("btn_run", "btn_adopt_params", "btn_adopt_output", "btn_retry", "btn_verify",
                     "align_combo", "mode_combo", "view_combo", "registration_parameter_panel"):
            if (widget := getattr(self, ctrl, None)) is not None:
                widget.setProperty("controlId", ctrl)
        for m_id, m_box in self._checks.items():
            m_box.setProperty("controlId", f"method_{m_id}")
        if (revision_changed := getattr(window_main, "source_revision_changed", None)) is not None:
            revision_changed.connect(self._update_adopt_actions)

    def _first_available_method(self) -> str:
        if self._checks[FUSION_DEFAULT].isEnabled():
            return FUSION_DEFAULT
        return next((name for name, box in self._checks.items() if box.isEnabled()), FUSION_DEFAULT)

    def _apply_method_availability(self) -> None:
        """Keep locked methods visible with their opt-in and dependency guidance."""
        from core.multi_focus_fusion import is_ai_fusion_available

        available = bool(is_ai_fusion_available())
        for spec in fusion_algorithms():
            if (box := self._checks.get(spec.id)) is None:
                continue
            reason = fusion_lock_reason(spec, self.window_main, available)
            box.setText(fusion_label(spec))
            box.setEnabled(not reason)
            box.setProperty("unavailableReason", reason)
            hint = trans.t(spec.hint_key) if spec.hint_key else ""
            box.setToolTip("\n\n".join(text for text in (hint, reason) if text))

    def _update_source_summary(self):
        """State which frames are compared, including excluded ones."""
        if (label := getattr(self, "source_summary", None)) is None:
            return
        used = len(self._raw_frames)
        total = max(used, int(getattr(self, "_total_frames", used) or used))
        label.setText(trans.t("compare_source_summary").format(used=used, total=total))

    def _collect_shared_settings(self):
        window = self.window_main
        reg_width = getattr(window, "reg_downscale_width", 1024)
        reference_row = getattr(window, "exposure_reference_index", None)
        settings = {
            "use_gpu": bool(getattr(window, "use_gpu", False)),
            "tile_enabled": bool(getattr(window, "tile_enabled", True)),
            "ai_batch_size": max(1, int(getattr(window, "ai_batch_size", 2))),
            "thread_count": max(0, int(getattr(window, "thread_count", 0))),
            "resource_preference": getattr(window, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
            "reg_downscale_width": int(reg_width) if reg_width is not None else None,
            "exposure_match": bool(getattr(window, "exposure_match", False)),
            "exposure_reference_index": (
                self._source_indices.index(reference_row)
                if reference_row is not None and reference_row in self._source_indices else None
            ),
            "exposure_match_rgb": bool(getattr(window, "exposure_match_rgb", False)),
            "auto_defect_repair": bool(getattr(window, "auto_defect_repair", False)),
            "sharpen_output": bool(getattr(window, "sharpen_output", False)),
            "sharpen_strength": getattr(window, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
            "sort_mode": "desc" if getattr(window, "stack_reverse_order", False) else "asc",
        }
        for key in ("tile_block_size", "tile_overlap", "tile_threshold"):
            if (value := getattr(window, key, None)) is not None:
                settings[key] = value
        getter = getattr(window, "brightness_option_for", None)
        settings["method_options"] = {
            spec.id: {
                "exposure_match": bool(getter("exposure_match", spec.id)) if callable(getter) else (
                    bool(window.exposure_match) if hasattr(window, "exposure_match") else spec.default_exposure_match
                ),
                "base_frame": default_base_frame(
                    spec.id,
                    bool(getter("base_correct", spec.id)) if callable(getter) else (
                        bool(window.base_frame_correct) if hasattr(window, "base_frame_correct") else spec.default_base_correct
                    ),
                ),
            }
            for spec in fusion_algorithms()
        }
        return settings

    def _build_ui(self):
        outer = make_vbox(self)
        settings_pane = QWidget()
        settings_pane_layout = make_vbox(settings_pane, margins=0, spacing=8)
        settings_pane.setMinimumHeight(110)
        settings_pane.setMaximumHeight(360)
        settings_scroll = QScrollArea()
        self.settings_scroll = settings_scroll
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        settings_scroll.setMinimumHeight(64)
        settings_scroll.viewport().installEventFilter(self)
        settings_content = QWidget()
        root = make_hbox(settings_content, margins=0, spacing=8)
        settings_scroll.setWidget(settings_content)

        settings_left = QWidget()
        left_settings_layout = make_vbox(settings_left, margins=0, spacing=8)
        methods_host = QWidget()
        methods_layout = make_vbox(methods_host, margins=0, spacing=4)
        self.method_heading = QLabel(trans.t("compare_pick"), objectName="settingsSection")
        methods_layout.addWidget(self.method_heading)
        methods_policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        methods_policy.setHeightForWidth(True)
        methods_host.setSizePolicy(methods_policy)
        self._checks = {}
        current_method = (self.window_main.current_fusion_method()
                          if hasattr(self.window_main, "current_fusion_method") else None)
        for label, members in fusion_method_groups(
            visible_fusion_algorithms(self.window_main, include_current=current_method)
        ):
            header = QLabel(label)
            header.setObjectName("sectionLabel")
            methods_layout.addWidget(header)
            flow = MethodFlowPanel(h_spacing=12, v_spacing=6)
            methods_layout.addWidget(flow)
            for spec in members:
                box = QCheckBox(trans.t(spec.label_key), flow)
                box.toggled.connect(self._methods_changed)
                flow.add(box)
                self._checks[spec.id] = box
        self._apply_method_availability()
        left_settings_layout.addWidget(methods_host, 1)
        self.btn_run = make_button(trans.t("compare_run"), self.run_comparison, object_name="primaryButton")

        self.source_summary = QLabel("")
        self.source_summary.setObjectName("mutedLabel")
        self.source_summary.setWordWrap(True)
        left_settings_layout.addWidget(self.source_summary)
        root.addWidget(settings_left, 2)

        settings_right = QWidget()
        right_settings_layout = make_vbox(settings_right, margins=0, spacing=8)
        root.addWidget(settings_right, 3)

        settings = FlowPanel(h_spacing=12, v_spacing=6)
        self.align_combo = add_combo_setting(settings, "group_registration", ())
        current_align = (self.window_main.current_alignment_method()
                         if hasattr(self.window_main, "current_alignment_method") else "none")
        fill_alignment_combo(self.align_combo, self.window_main, include_current=current_align)
        self.align_combo.setCurrentIndex(max(0, self.align_combo.findData(current_align)))
        self.align_combo.currentIndexChanged.connect(self._alignment_changed)
        self.mode_combo = add_combo_setting(
            settings, "compare_mode", [(trans.t("compare_full"), False), (trans.t("compare_roi"), True)],
            tooltip_key="compare_mode_hint",
        )
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.mode_combo.setToolTip("\n\n".join(
            text for text in (self.mode_combo.toolTip(), trans.t("compare_preview_note")) if text))
        view_tools = FlowPanel(h_spacing=8, v_spacing=4)
        self.view_combo = add_combo_setting(
            view_tools, "compare_view", [(trans.t("compare_view_full"), "full"), (trans.t("compare_view_detail"), "detail")],
            tooltip_key="compare_view_hint",
        )
        self.view_combo.currentIndexChanged.connect(self._view_changed)
        self.fit_button = make_button(trans.t("retouch_fit"), tooltip=trans.t("compare_hint"))
        self.actual_button = make_button(trans.t("retouch_zoom_100"), tooltip=trans.t("compare_hint"))
        self.fullscreen_button = make_button(trans.t("compare_fullscreen"), self._toggle_fullscreen)
        self.settings_toolbar = settings
        compute_row = make_hbox(margins=0)
        compute_row.addWidget(settings, 1)
        compute_row.addWidget(self.fullscreen_button)
        compute_row.addWidget(self.btn_run)
        settings_pane_layout.addLayout(compute_row)
        settings_pane_layout.addWidget(settings_scroll, 1)

        self.registration_parameter_panel = AlgorithmParameterPanel(self)
        self.registration_parameter_panel.valuesChanged.connect(self._registration_parameters_changed)
        registration_page = QWidget()
        registration_layout = make_vbox(registration_page, margins=0, spacing=0)
        registration_layout.addWidget(self.registration_parameter_panel, 0,
                                      Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._sync_registration_parameters()

        self.param_host = FlowPanel(h_spacing=12, v_spacing=6)
        self.settings_tabs = QTabWidget()
        self.settings_tabs.addTab(registration_page, trans.t("group_registration"))
        self.settings_tabs.addTab(self.param_host, trans.t("group_fusion"))
        right_settings_layout.addWidget(self.settings_tabs)
        self._build_param_rows()
        self.settings_tabs.setCurrentWidget(self.param_host)

        preview_pane = QWidget()
        preview_root = make_vbox(preview_pane, margins=0, spacing=8)

        self.split = QSplitter(Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        left = QWidget()
        left_layout = make_vbox(left, margins=0)
        self.ref_canvas = SourceCanvas(trans.t("compare_reference"), left)
        self.ref_canvas.setToolTip(trans.t("compare_hint"))
        self.ref_canvas.set_detail_size(self._detail_size)
        self.ref_canvas.regionChanged.connect(self._region_changed)
        self.ref_canvas.viewportChanged.connect(self._refresh_reference_viewport)
        self.fit_button.clicked.connect(self.ref_canvas.fit)
        self.actual_button.clicked.connect(self.ref_canvas.actual_size)
        QShortcut(QKeySequence("F"), self).activated.connect(self.ref_canvas.fit)
        QShortcut(QKeySequence("F11"), self).activated.connect(self._toggle_fullscreen)
        source_tools = make_hbox()
        source_tools.addWidget(self.fit_button)
        source_tools.addWidget(self.actual_button)
        source_tools.addStretch(1)
        left_layout.addLayout(source_tools)
        left_layout.addWidget(self.ref_canvas, 1)

        navigation = make_hbox()
        self.btn_prev_frame = make_button("◀", lambda: self.frame_slider.setValue(self._ref_index - 1))
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, max(0, len(self._frames) - 1))
        self.frame_slider.valueChanged.connect(self._show_frame)
        self.btn_next_frame = make_button("▶", lambda: self.frame_slider.setValue(self._ref_index + 1))
        for btn, key in ((self.btn_prev_frame, "label_preview_prev"), (self.btn_next_frame, "label_preview_next")):
            btn.setToolTip(trans.t(key))
            btn.setAccessibleName(btn.toolTip())
            btn.setAutoDefault(False)
        self.frame_slider.setAccessibleName(trans.t("label_preview_frame"))
        navigation.addWidget(self.btn_prev_frame)
        navigation.addWidget(self.frame_slider, 1)
        navigation.addWidget(self.btn_next_frame)
        left_layout.addLayout(navigation)
        self.frame_label = QLabel()
        self.frame_label.setObjectName("mutedLabel")
        self.frame_label.setWordWrap(True)
        left_layout.addWidget(self.frame_label)
        self.split.addWidget(left)

        right = QWidget()
        right_layout = make_vbox(right, margins=0)
        size_tools, self.preview_size_slider, self.preview_size_spin = make_preview_size_controls(
            self._detail_size, self._preview_size_changed,
        )
        self.view_tools = view_tools

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(8)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.result_scroll = QScrollArea()
        self.result_scroll.setWidgetResizable(True)
        self.result_scroll.setWidget(self.grid_host)
        self.result_scroll.viewport().installEventFilter(self)
        self.result_views = QStackedWidget(right)
        self.result_views.addWidget(self.result_scroll)
        inspector = QWidget(self.result_views)
        inspector_layout = make_vbox(inspector, margins=0)
        self.result_detail = SourceCanvas(trans.t("compare_inspect_result"), inspector, fit_upscale=True)
        self.result_detail.set_region_enabled(False)
        hint = trans.t("compare_inspect_hint")
        self.result_detail.setToolTip(hint)
        self.result_detail.setAccessibleDescription(hint)
        register_help_target(self.result_detail, "compare_view")
        inspector_layout.addWidget(self.result_detail, 1)
        detail_tools = make_hbox()
        detail_tools.addWidget(make_button(trans.t("retouch_fit"), self.result_detail.fit, tooltip=hint, parent=inspector))
        detail_tools.addStretch(1)
        inspector_layout.addLayout(detail_tools)
        self.result_views.addWidget(inspector)
        self.empty_results = QLabel(trans.t("compare_need_method"), objectName="mutedLabel", wordWrap=True)
        self.empty_results.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_views.addWidget(self.empty_results)
        self._inspected_method, self._inspected_pixels = "", None
        self.results_row = FittingRow()
        self.results_row.add(view_tools)
        self.results_row.add(size_tools)
        right_layout.addWidget(self.results_row)
        right_layout.addWidget(self.result_views, 1)
        self.split.addWidget(right)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 3)
        self.split.setSizes([340, 900])
        self.split.splitterMoved.connect(lambda *_: self._layout_timer.start(0))
        preview_root.addWidget(self.split, 1)

        for method in self._checks:
            canvas = DetailCanvas(_method_label(method), self.grid_host)
            canvas.setFixedSize(self._detail_size, self._detail_size)
            canvas.setToolTip(trans.t("compare_candidate_hint"))
            canvas.hide()
            canvas.installEventFilter(self)
            canvas.setProperty("compare_method", method)
            self._canvases[method] = canvas
            card = QWidget(self.grid_host)
            card_layout = make_vbox(card, margins=0)
            card_layout.addWidget(canvas)
            state = QLabel()
            state.setWordWrap(True)
            state.setFixedWidth(self._detail_size)
            card_layout.addWidget(state)
            self._cards[method], self._card_status[method] = card, state

        footer = make_hbox()
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(180)
        self.progress.hide()
        footer.addWidget(self.progress)
        preview_root.addLayout(footer)

        self._settings_splitter = QSplitter(Qt.Orientation.Vertical)
        self._settings_splitter.setHandleWidth(10)
        self._settings_splitter.setChildrenCollapsible(False)
        self._settings_splitter.addWidget(settings_pane)
        self._settings_splitter.addWidget(preview_pane)
        self._settings_splitter.setStretchFactor(0, 1)
        self._settings_splitter.setStretchFactor(1, 5)
        preview_pane.setMinimumHeight(220)
        self._settings_splitter.setSizes([210, 560])
        self._settings_splitter.splitterMoved.connect(lambda *_: self._layout_timer.start(0))
        outer.addWidget(self._settings_splitter, 1)

        actions_row = make_hbox()
        self.candidate_hint = QLabel(trans.t("compare_candidate_hint"), objectName="mutedLabel", wordWrap=True)
        actions_row.addWidget(self.candidate_hint, 1)
        actions = self.candidate_actions = FlowPanel(h_spacing=8, v_spacing=4)
        self.inspect_button = make_button(
            trans.t("compare_inspect_result"), self._toggle_inspection,
            enabled=False, tooltip=trans.t("compare_candidate_hint"),
        )
        self.btn_verify = make_button(trans.t("compare_verify_full"), self._verify_full)
        self.btn_retry = make_button(trans.t("compare_retry_method"), self._retry_method)
        for btn in (self.inspect_button, self.btn_verify, self.btn_retry):
            actions.add(btn)
        actions_row.addWidget(actions, 1)

        primary_actions = ActionFlowPanel(h_spacing=8, v_spacing=4)
        self.btn_adopt_params = make_button(trans.t("compare_adopt_params"), self._adopt_params, enabled=False)
        self.btn_adopt_output = make_button(
            trans.t("compare_adopt_output"), self._adopt_output, enabled=False, object_name="primaryButton")
        close_button = make_button(trans.t("btn_close"), self.reject)
        for btn in (close_button, self.btn_adopt_params, self.btn_adopt_output):
            primary_actions.add(btn)
        actions_row.addWidget(primary_actions)
        outer.addLayout(actions_row)

        for topic, widgets in (
            ("compare_methods", (methods_host, self.btn_run, self.align_combo, self.settings_tabs)),
            ("registration", (self.registration_parameter_panel,)),
            ("compare_view", (self.mode_combo, self.view_combo, self.ref_canvas,
                              self.preview_size_slider, self.preview_size_spin, self.result_scroll)),
            ("compare_adopt", (self.btn_verify, self.btn_retry, self.btn_adopt_params, self.btn_adopt_output)),
        ):
            for widget in widgets:
                register_help_target(widget, topic)
        self._layout_timer.start(0)

    def _initial_params(self, method):
        getter = getattr(self.window_main, "fusion_parameters_for", None)
        return getter(method) if callable(getter) else resolve_fusion_parameters(method)

    def _build_param_rows(self):
        for method in self._checks:
            params = self._initial_params(method)
            self._method_params[method] = params
            if not (specs := get_fusion(method).parameters):
                self.param_widgets[method] = {}
                continue
            group = QFrame(self.param_host)
            group.setFrameShape(QFrame.Shape.StyledPanel)
            group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            row = make_vbox(group, margins=(8, 4, 8, 4), spacing=6)
            title = QLabel(_method_label(method), group)
            font = title.font()
            font.setBold(True)
            title.setFont(font)
            row.addWidget(title)
            panel = AlgorithmParameterPanel(group)
            panel.set_parameters(specs, params)
            self._parameter_panels[method] = panel
            panel.valuesChanged.connect(lambda values, m=method: self._params_changed(m, values))
            row.addWidget(panel)
            self.param_widgets[method] = panel.editors
            self.param_host.add(group)
            self._param_rows[method] = group
            group.hide()

    def _selected_methods(self):
        return [m for m, check in self._checks.items() if check.isChecked()]

    def _cancel_display_workers(self, methods=None):
        targets = (self._display_workers.values() if methods is None
                   else (self._display_workers.get(m) for m in methods))
        for worker in tuple(targets):
            if worker is not None:
                worker.cancel()

    def _drop_method_cache(self, method):
        for store in (self._results, self._full_results, self._reused_full, self._errors):
            store.pop(method, None)

    def _clear_compare_results(self):
        self._stale_methods.update(self._results)
        self._cancel_display_workers()
        for store in (self._results, self._full_results, self._reused_full, self._errors):
            store.clear()

    def _sync_method_panels(self):
        selected = self._selected_methods()
        self.method_heading.setText(f"{trans.t('compare_pick')} {len(selected)}")
        for method, group in self._param_rows.items():
            group.setVisible(method in selected)
        self.param_host.relayout()
        self._layout_timer.start(0)

    def _methods_changed(self, _checked):
        selected = self._selected_methods()
        if self._selected_method and self._selected_method not in selected:
            self._canvases[self._selected_method].set_selected(False)
            self._selected_method = ""
        deselected = set(self._results) - set(selected)
        for method in deselected:
            self._drop_method_cache(method)
            self._canvases[method].set_result(None, None)
        self._cancel_display_workers(deselected)
        if (reverse := self._registration_is_reversed(selected)) != self._reverse_registration:
            self._reverse_registration = reverse
            self._invalidate_alignment()
        self._sync_method_panels()
        self._request_changed()

    def _params_changed(self, method, values):
        if self._method_params[method] == values:
            return
        self._method_params[method] = dict(values)
        self._edited_parameters.add(method)
        self._stale_methods.add(method)
        self._drop_method_cache(method)
        self._update_adopt_actions()
        self._request_changed()

    def _registration_is_reversed(self, methods):
        from core.workers import _ordered_openfocus_registration

        alignment = self.align_combo.currentData()
        return any(_ordered_openfocus_registration(alignment, method, self._shared["sort_mode"]) for method in methods)

    def _direction_matches_single_method(self, method):
        return self._reverse_registration == self._registration_is_reversed([method])

    def _sync_registration_parameters(self):
        method = self.align_combo.currentData()
        if method not in self._registration_drafts:
            getter = getattr(self.window_main, "registration_parameters_for", None)
            self._registration_drafts[method] = (
                getter(method) if callable(getter) else desktop_registration_parameters(method))
        self._editing_alignment = method
        with QSignalBlocker(self.registration_parameter_panel):
            self.registration_parameter_panel.set_parameters(
                registration_parameter_specs(method), self._registration_drafts[method],
                visible_parameters=("failure_policy",) if method == "openfocus" else None,
            )
        self.registration_parameter_panel.setVisible(bool(self.registration_parameter_panel.editors))
        self._shared["registration_parameters"] = dict(self._registration_drafts[method])

    def _registration_parameters_changed(self, values):
        self._registration_drafts[self._editing_alignment] = dict(values)
        self._alignment_changed(0)

    def _alignment_changed(self, _index):
        self._sync_registration_parameters()
        self._reverse_registration = self._registration_is_reversed(self._selected_methods())
        self._invalidate_alignment()
        self._request_changed()

    def _invalidate_alignment(self):
        self._epoch += 1
        self._aligned_frames = self._defect_repair = None
        self._frames = self._raw_frames
        self._working_inputs = False
        self._clear_frame_preview_cache()
        self._reused_full.clear()
        self._clear_compare_results()
        self._show_frame(self._ref_index)
        self._update_adopt_actions()

    def _schedule_or_idle(self, pending, selected):
        self._auto_enabled = bool(pending)
        self._refresh_panes()
        self.btn_run.setEnabled(len(self._raw_frames) >= 2 and bool(selected))
        if self._auto_enabled:
            self._preview_timer.start(180)
        else:
            self._preview_timer.stop()
            if self._worker is None:
                self._set_idle()

    def _mode_changed(self, _index):
        roi = bool(self.mode_combo.currentData())
        if self._closing:
            return
        self._revision += 1
        if self._worker is not None:
            self._worker.cancel()
        region = self.ref_canvas.region()
        selected = self._selected_methods()
        preserved = {}
        for method in selected:
            entry, full_entry = self._results.get(method), self._full_result_entry(method)
            if roi:
                source = entry if (entry is not None and entry.get("full")) else full_entry
                if (source is not None and region is not None and _contains(source["bounds"], region)
                        and source["key"][:1] == (self._epoch,)
                        and source["key"][2:4] == self._result_key(method)[2:4]):
                    preserved[method] = {
                        "key": self._result_key(method), "image": source["image"],
                        "bounds": source["bounds"], "full": False, "record": source.get("record"),
                        "display": None, "fusion_details": source.get("fusion_details"),
                    }
            elif full_entry is not None and full_entry["key"] == self._result_key(method):
                preserved[method] = full_entry
        self._stale_methods.update(set(self._results) - set(preserved))
        self._cancel_display_workers()
        self._results = preserved
        self._errors.clear()
        if len(self._raw_frames) >= 2:
            self._reuse_workspace_outputs(selected)
        self._update_adopt_actions()
        if len(self._raw_frames) < 2:
            self.status_label.setText(trans.t("depth_need_two_frames").format(n=len(self._raw_frames)))
        self._schedule_or_idle(self._pending_methods(selected) if len(self._raw_frames) >= 2 else [], selected)

    def _clear_frame_preview_cache(self):
        self._frame_preview_cache.clear()
        self._frame_preview_bytes = 0

    def _frame_preview_key(self, frame):
        return (
            id(frame), getattr(frame, "shape", None), self._source_revision, self._epoch,
            self._working_inputs, bool(self._calibration.get("linear_dng_metadata") is not None), PREVIEW_MAX_SIDE,
        )

    def _get_cached_frame_preview(self, key):
        if (pixels := self._frame_preview_cache.get(key)) is not None:
            self._frame_preview_cache.move_to_end(key)
        return pixels

    def _evict_frame_preview(self, key):
        if key is not None and (evicted := self._frame_preview_cache.pop(key, None)) is not None:
            self._frame_preview_bytes -= int(getattr(evicted, "nbytes", 0))

    def _remember_frame_preview(self, key, pixels):
        if key is None or pixels is None:
            return
        nbytes = int(getattr(pixels, "nbytes", 0))
        if nbytes <= 0 or nbytes > self._MAX_FRAME_PREVIEW_BYTES:
            return
        self._evict_frame_preview(key)
        self._frame_preview_cache[key] = pixels
        self._frame_preview_bytes += nbytes
        while (len(self._frame_preview_cache) > self._MAX_FRAME_PREVIEW_ENTRIES
               or self._frame_preview_bytes > self._MAX_FRAME_PREVIEW_BYTES):
            _, evicted = self._frame_preview_cache.popitem(last=False)
            self._frame_preview_bytes -= int(getattr(evicted, "nbytes", 0))

    def _show_frame(self, index):
        self._cancel_source_previews()
        if self._closing or not self._frames:
            return
        self._ref_index = max(0, min(index, len(self._frames) - 1))
        frame = self._frames[self._ref_index]
        self.ref_canvas.setToolTip("")
        cached = isinstance(frame, SourceFrame) and preview_ready(frame) and frame.preview_is_available
        small_array = not isinstance(frame, (SourceFrame, ProcessedFrame)) and max(frame.shape[:2]) <= PREVIEW_EDGE
        cache_key = None if (cached or small_array or isinstance(frame, SourceFrame)) else self._frame_preview_key(frame)
        cached_pixels = self._get_cached_frame_preview(cache_key) if cache_key is not None else None
        if cached_pixels is not None and isinstance(frame, ProcessedFrame):
            try:
                validate_frame_source(frame)
            except OSError:
                self._evict_frame_preview(cache_key)
                cached_pixels = None
        if cached or small_array:
            self._set_reference_image(frame, display_image(frame), getattr(frame, "preview_is_display", False))
        elif cached_pixels is not None:
            self._set_reference_image(frame, cached_pixels, True)
        else:
            with QSignalBlocker(self.ref_canvas):
                self.ref_canvas.set_pixmap(None, source_size=(frame.shape[1], frame.shape[0]))
            request = self._source_preview_generation
            if isinstance(frame, SourceFrame):
                worker = SourcePreviewWorker(self._frames, request, [self._ref_index], selected_display=True)
                worker.ready.connect(self._source_preview_ready)
                worker.failed.connect(self._source_preview_failed)
                self._source_preview_workers[worker] = worker.request_cancel
            else:
                worker = BoundedPreviewWorker(frame, self._calibration["linear_dng_metadata"], request)
                worker._preview_cache_key = cache_key
                self._source_preview_workers[worker] = worker.requestInterruption
            worker.finished.connect(self._source_preview_finished)
            worker.start()
        names = self._source_names
        name = os.path.basename(str(names[self._ref_index])) if self._ref_index < len(names) else ""
        self.frame_label.setText(trans.t("compare_frame_of").format(
            i=self._ref_index + 1, n=len(self._frames), name=name))
        self.btn_prev_frame.setEnabled(self._ref_index > 0)
        self.btn_next_frame.setEnabled(self._ref_index < len(self._frames) - 1)
        self._refresh_panes()

    def _cancel_source_previews(self):
        self._source_preview_generation += 1
        for cancel in self._source_preview_workers.values():
            cancel()
        self._viewport_tiles, self._viewport_request = (), None
        if self._reference_worker is not None:
            self._reference_worker.request_cancel()
        self.ref_canvas.clear_tiles()
        self.ref_canvas.set_native_status("")

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        from ui.display_profiles import watch_display_profile

        watch_display_profile(self, self._screen_profile_changed)

    def _screen_profile_changed(self):
        if not self._closing and getattr(self.window_main, "enable_ui_icc_preview", True):
            self._cancel_display_workers()
            self._show_frame(self._ref_index)

    def _reference_profile(self):
        profiles = self._calibration["frame_icc_profiles"]
        if self._working_inputs:
            return self._fusion_color.output_profile
        return profiles[self._ref_index] if self._ref_index < len(profiles) else b""

    def _set_reference_image(self, frame, image, is_display):
        metadata = self._calibration["linear_dng_metadata"]
        if image is not None and metadata is not None and not is_display:
            from utils.linear_dng import develop_linear
            image = develop_linear(image, metadata)
        from ui.display_profiles import display_profile_for

        icc, disp = self._reference_profile() if metadata is None else b"", display_profile_for(self)
        apply_icc = getattr(self.window_main, "enable_ui_icc_preview", True)
        pyr = compare_array_pyramid(frame, metadata=metadata, icc_profile=icc, display_profile=disp, apply_icc=apply_icc)
        pix = cv2_to_pixmap(image, icc_profile=icc, display_profile=disp, apply_icc=apply_icc) if image is not None else None
        with QSignalBlocker(self.ref_canvas):
            self.ref_canvas.set_pixmap(
                pix, source_size=(frame.shape[1], frame.shape[0]),
                preview_only=isinstance(frame, (SourceFrame, ProcessedFrame)), preserve_tiles=True, pyramid=pyr,
            )
        self._refresh_reference_viewport()

    def _source_preview_ready(self, request, index, identity, _thumbnail):
        if (self._closing or request != self._source_preview_generation or index != self._ref_index
                or not 0 <= index < len(self._frames) or identity != id(self._frames[index])):
            return
        frame = self._frames[index]
        if preview_ready(frame):
            image = display_image(frame) if frame.preview_is_available else None
            self._set_reference_image(frame, image, frame.preview_is_display)
            self._reference_preview_published()

    def _reference_preview_published(self):
        self._refresh_panes()
        if self._auto_enabled and self._worker is None and self._pending_methods():
            self._preview_timer.start(0)

    def _source_preview_failed(self, request, message):
        if not self._closing and request == self._source_preview_generation:
            self.ref_canvas.set_native_status(trans.t("msg_display_error_title"))
            self.ref_canvas.setToolTip(message)

    def _source_preview_finished(self):
        if (worker := self.sender()) is None:
            return
        self._source_preview_workers.pop(worker, None)
        if (isinstance(worker, BoundedPreviewWorker) and not self._closing
                and worker.key == self._source_preview_generation and 0 <= self._ref_index < len(self._frames)):
            if worker.error:
                self._source_preview_failed(worker.key, worker.error)
            elif worker.pixels is not None:
                self._remember_frame_preview(getattr(worker, "_preview_cache_key", None), worker.pixels)
                self._set_reference_image(self._frames[self._ref_index], worker.pixels, True)
                self._reference_preview_published()
        worker.deleteLater()
        if self._closing:
            self._finalize_close()

    def _refresh_reference_viewport(self):
        if self._closing:
            return
        tiles = self.ref_canvas.viewport_tiles(DISPLAY_REGION_MAX_SIDE)
        if tiles == self._viewport_tiles:
            return
        self._viewport_tiles, self._viewport_next, self._viewport_request = tiles, 0, None
        self.ref_canvas.stash_tiles() if tiles else self.ref_canvas.clear_tiles()
        self.ref_canvas.set_native_status(trans.t("native_detail_loading") if tiles else "")
        self.ref_canvas.setToolTip(trans.t("compare_hint"))
        if tiles:
            self._submit_reference_tile()
        elif self._reference_worker is not None:
            self._reference_worker.request_cancel()

    def _submit_reference_tile(self):
        if self._viewport_next >= len(self._viewport_tiles):
            self.ref_canvas.clear_retained_tiles()
            self.ref_canvas.set_native_status("")
            return
        worker = self._reference_worker
        if worker is None:
            from ui.display_profiles import display_profile_for

            metadata = self._calibration["linear_dng_metadata"]
            managed = getattr(self.window_main, "enable_ui_icc_preview", True)
            worker = SourceRegionWorker(
                self._frames[self._ref_index], self._source_preview_generation, metadata=metadata,
                icc_profile=self._reference_profile() if managed and metadata is None else b"",
                display_profile=display_profile_for(self) if managed else b"",
            )
            worker.ready.connect(self._reference_tile_ready)
            worker.failed.connect(self._reference_tile_failed)
            worker.finished.connect(self._reference_worker_finished)
            self._reference_worker = worker
            worker.start()
        elif worker.cancelled:
            return
        rect, size = self._viewport_tiles[self._viewport_next]
        self._viewport_serial += 1
        self._viewport_request = ("viewport", self._viewport_serial, rect, size)
        worker.submit(self._viewport_request)

    def _reference_tile_ready(self, generation, request, pixels, bounds):
        if self._closing or generation != self._source_preview_generation or request != self._viewport_request:
            return
        pixmap = cv2_to_pixmap(pixels) if pixels is not None else None
        if pixmap is None or pixmap.isNull():
            self._reference_tile_failed(generation, trans.t("msg_display_error_title"))
            return
        self.ref_canvas.add_tile(bounds, pixmap)
        self._viewport_request = None
        self._viewport_next += 1
        self._submit_reference_tile()

    def _reference_tile_failed(self, generation, message):
        if (self._closing or generation != self._source_preview_generation
                or self._reference_worker is None or self._reference_worker.cancelled):
            return
        self.ref_canvas.clear_retained_tiles()
        self.ref_canvas.set_native_status(trans.t("msg_display_error_title"))
        self.ref_canvas.setToolTip(message)
        self._viewport_next = len(self._viewport_tiles)
        self._viewport_request = None
        self._reference_worker.request_cancel()

    def _reference_worker_finished(self):
        worker = self.sender()
        self._reference_worker = None
        worker.deleteLater()
        if self._closing:
            self._finalize_close()
        elif self._viewport_next < len(self._viewport_tiles):
            self._submit_reference_tile()

    def _preview_size_changed(self, value):
        size = int(value)
        if size == self._detail_size:
            return
        self._detail_size = size
        with QSignalBlocker(self.preview_size_slider), QSignalBlocker(self.preview_size_spin):
            self.preview_size_slider.setValue(size)
            self.preview_size_spin.setValue(size)
        for canvas in self._canvases.values():
            canvas.setFixedSize(size, size)
        for label in self._card_status.values():
            label.setFixedWidth(size)
        self.ref_canvas.set_detail_size(size)
        self._layout_timer.start(0)
        self._refresh_panes()

    def _view_changed(self, _index):
        """Switch detail/overview without recomputing anything."""
        mode = self.view_combo.currentData()
        for canvas in self._canvases.values():
            canvas.set_view_mode(mode)
        self._refresh_panes()

    def _region_changed(self, _region):
        if self._closing:
            return
        methods = self._selected_methods()
        if self.mode_combo.currentData():
            if (region := self.ref_canvas.region()) is not None:
                for method in methods:
                    entry = self._results.get(method)
                    if entry is not None and _contains(entry["bounds"], region):
                        expected = self._result_key(method)
                        if entry["key"][:-1] == expected[:-1]:
                            entry["key"] = expected
                if len(self._raw_frames) >= 2 and self._pending_methods(methods):
                    self._reuse_workspace_outputs(methods)
        self._refresh_panes()
        if not self.mode_combo.currentData() or self._worker_kind == "alignment":
            return
        self._update_adopt_actions()
        if len(self._raw_frames) >= 2 and self._pending_methods(methods):
            self._auto_enabled = True
            if not self._preview_timer.isActive():
                self._preview_timer.start()
        elif self._worker is None:
            self._auto_enabled = False
            self._preview_timer.stop()
            self._set_idle()

    def _workspace_record_params(self, record):
        ctx = record.context
        method = ctx.algorithm
        spec, options = get_fusion(method), ctx.parameters
        if options.get("fusion_masks", {}) != self._shared.get("fusion_masks", {}):
            return None
        details_options = dict(ctx.fusion_details.options) if ctx.fusion_details is not None else {}

        def _opt(key, default=None):
            return options[key] if key in options else details_options.get(key, default)

        brightness = self._shared["method_options"][method]
        ctx_exp = bool(_opt("exposure_match", False))
        ctx_base = (
            options.get("base_frame", "none") if "base_frame" in options
            else default_base_frame(method, bool(options.get("base_correct"))) if "base_correct" in options
            else details_options.get("base_frame", "none")
        )
        strength = self._shared["sharpen_strength"] if self._shared["sharpen_output"] else 0
        saved_strength = _opt("sharpen_strength", DEFAULT_SHARPEN_STRENGTH) if _opt("sharpen_output", False) else 0
        if ctx_exp != brightness["exposure_match"] or ctx_base != brightness["base_frame"] or saved_strength != strength:
            return None
        if (_opt("defect_mask_path") or _opt("sensor_denoise") or details_options.get("defect_mask")
                or bool(options.get("auto_defect_repair", False)) != self._shared["auto_defect_repair"]):
            return None
        if self._fusion_color is not None and ctx.icc_profile != self._fusion_color.output_profile:
            return None
        ctx_sort = (
            options.get("sort_mode", "asc") if "sort_mode" in options
            else ("desc" if options.get("stack_reverse_order") else "asc") if "stack_reverse_order" in options
            else ("desc" if details_options.get("reverse_order") else "asc")
        )
        if spec.sort_frames and ctx_sort != self._shared["sort_mode"]:
            return None
        if ctx_exp:
            last_index = len(self._source_indices) - 1
            first = last_index if spec.sort_frames and ctx_sort == "desc" else 0
            reference = self._shared["exposure_reference_index"]
            legacy = first if default_base_frame(method, True) == "first" else last_index - first
            saved_ref = details_options.get("exposure_reference_index", options.get("exposure_reference_index", legacy))
            saved_rgb = details_options.get("exposure_match_rgb", options.get("exposure_match_rgb", False))
            if ((first if saved_ref is None else saved_ref) != (first if reference is None else reference)
                    or saved_rgb != self._shared["exposure_match_rgb"]):
                return None
        saved = options.get("fusion_parameters")
        if saved is None and ctx.fusion_details is not None:
            saved = dict(ctx.fusion_details.parameters)
        if not isinstance(saved := options if saved is None else saved, Mapping):
            return None
        try:
            params = resolve_fusion_parameters(
                method, {p.key: saved[p.key] for p in spec.parameters if p.key in saved})
        except ValueError:
            return None
        return None if (method in self._edited_parameters and self._method_params[method] != params) else params

    def _context_frames_aligned_match(self, ctx, aligned: bool) -> bool:
        return not ctx.frames or (
            len(ctx.frames) == len(self._raw_frames) and all(f.aligned == aligned for f in ctx.frames)
        )

    def _registration_matches(self, context, alignment, reg_params, downscale, reverse):
        steps = alignment_steps(alignment)
        if steps != context.alignment_steps or not self._context_frames_aligned_match(context, bool(steps)):
            return False
        if not steps:
            return True
        from core.workers import _ordered_openfocus_registration

        ctx_reg = desktop_registration_parameters(alignment, context.parameters.get("registration_parameters"))
        if ctx_reg != desktop_registration_parameters(alignment, reg_params):
            return False
        if "reg_downscale_width" in context.parameters and context.parameters.get("reg_downscale_width") != downscale:
            return False
        return _ordered_openfocus_registration(steps, context.algorithm, context.parameters.get("sort_mode", "asc")) == reverse

    def _adopt_workspace_alignment(self, pending, roi):
        by_method = {}
        for record in self._workspace_outputs:
            ctx = record.context
            method = ctx.algorithm
            if (method in pending and method not in by_method and self._workspace_record_params(record) is not None
                    and self._context_frames_aligned_match(ctx, bool(ctx.alignment_steps))
                    and self._workspace_geometry(record, roi, aligned=bool(ctx.alignment_steps)) is not None):
                by_method[method] = record
        if not by_method or len(steps_set := {rec.context.alignment_steps for rec in by_method.values()}) != 1:
            return None
        target_steps = next(iter(steps_set))
        target_align = next(
            (self.align_combo.itemData(i) for i in range(self.align_combo.count())
             if alignment_steps(self.align_combo.itemData(i)) == target_steps),
            None,
        )
        idx = self.align_combo.findData(target_align) if target_align is not None else -1
        model_item = self.align_combo.model().item(idx) if idx >= 0 else None
        can_select = (
            target_align is not None and idx >= 0 and (model_item is None or model_item.isEnabled())
            and not alignment_is_locked(self.window_main, target_align)
        )
        newest_ctx = next(iter(by_method.values())).context
        if not can_select:
            return target_steps, None, None, False
        reg_params = desktop_registration_parameters(target_align, newest_ctx.parameters.get("registration_parameters"))
        downscale = newest_ctx.parameters.get("reg_downscale_width", self._shared["reg_downscale_width"])
        with QSignalBlocker(self.align_combo):
            self.align_combo.setCurrentIndex(idx)
        self._registration_drafts[target_align] = dict(reg_params)
        self._sync_registration_parameters()
        self._shared["reg_downscale_width"] = downscale
        return target_align, reg_params, downscale, True

    def _apply_workspace_reuses(self, records, pending, roi, *, opening, alignment,
                                reg_params, downscale, adopt_grid, check_registration=True):
        matched = 0
        if alignment != "none" and self._aligned_frames is None:
            records = sorted(
                records,
                key=lambda rec: (
                    not _supports_resize(rec.context.algorithm),
                    not self._registration_is_reversed([rec.context.algorithm])
                    if opening and not self._results else False,
                ),
            )
        for record in records:
            ctx = record.context
            method = ctx.algorithm
            if method not in pending or (params := self._workspace_record_params(record)) is None:
                continue
            reverse = (self._registration_is_reversed([method]) if opening and not self._results
                       else self._reverse_registration)
            if check_registration and not self._registration_matches(ctx, alignment, reg_params, downscale, reverse):
                continue
            candidate = self._workspace_geometry(record, roi, aligned=bool(ctx.alignment_steps))
            if candidate is None or (not adopt_grid and ctx.roi_rect is not None):
                continue
            image, bounds, aligned_grid = candidate
            if opening and check_registration:
                self._reverse_registration = reverse
            if opening:
                with QSignalBlocker(self._checks[method]):
                    self._checks[method].setChecked(True)
            if self._method_params[method] != params:
                self._method_params[method] = params
                if method in self._parameter_panels:
                    self._parameter_panels[method].set_parameters(get_fusion(method).parameters, params)
            previous = self._results.get(method)
            details = getattr(record, "fusion_details", None) or ctx.fusion_details
            entry = {
                "key": self._result_key(method), "image": image, "bounds": bounds, "full": not roi, "record": record,
                "display": (previous.get("display") if previous and previous.get("record") is record else None),
                "fusion_details": details,
            }
            self._results[method] = entry
            if not roi:
                self._reused_full[method] = entry
            elif ctx.roi_rect is None:
                full_key = (
                    self._epoch, False, tuple(sorted(self._method_params[method].items())),
                    self._shared["sharpen_strength"] if self._shared["sharpen_output"] else 0, None,
                )
                self._reused_full[method] = {**entry, "key": full_key, "full": True}
            self._errors.pop(method, None)
            pending.remove(method)
            matched += 1
            if adopt_grid and aligned_grid:
                defect_repair = getattr(details, "defect_repair", None)
                if not self._shared["auto_defect_repair"] or defect_repair is not None:
                    self._aligned_frames = [frame.image for frame in ctx.frames]
                    self._frames = self._aligned_frames
                    self._working_inputs = self._fusion_color is not None
                    self._defect_repair = defect_repair
            if not pending:
                break
        return matched

    def _reuse_workspace_outputs(self, methods=None):
        if not self._workspace_outputs or len(self._raw_frames) < 2:
            return
        opening = methods is None
        pending = ({m for m, box in self._checks.items() if box.isEnabled()} if opening
                   else {m for m in methods if not self._result_is_current(m)})
        if not pending:
            return
        had_alignment = self._aligned_frames is not None
        alignment, roi = self.align_combo.currentData(), bool(self.mode_combo.currentData())
        align_allowed = (
            selected_item_enabled(self.align_combo)
            and not alignment_is_locked(self.window_main, alignment)
        )
        matched = 0
        if align_allowed:
            matched = self._apply_workspace_reuses(
                self._workspace_outputs, pending, roi, opening=opening, alignment=alignment,
                reg_params=self._shared["registration_parameters"],
                downscale=self._shared["reg_downscale_width"], adopt_grid=True,
            )
        if opening and not matched and (adopted := self._adopt_workspace_alignment(pending, roi)) is not None:
            target_align, reg_params, downscale, can_select = adopted
            if can_select:
                self._apply_workspace_reuses(
                    self._workspace_outputs, pending, roi, opening=True, alignment=target_align,
                    reg_params=reg_params, downscale=downscale, adopt_grid=True,
                )
            else:
                compatible = [rec for rec in self._workspace_outputs if rec.context.alignment_steps == target_align]
                self._apply_workspace_reuses(
                    compatible, pending, roi, opening=True, alignment=alignment,
                    reg_params=None, downscale=None, adopt_grid=False, check_registration=False,
                )
        if not opening and not had_alignment and self._aligned_frames is not None:
            self._show_frame(self._ref_index)

    def _workspace_geometry(self, record, roi, *, aligned=None):
        ctx, image = record.context, record.image
        height, width = image.shape[:2]
        if (width, height) != (ctx.width, ctx.height) or image.dtype != ctx.dtype:
            return None
        x = y = 0
        frame_offset = (0, 0)
        if aligned is None:
            aligned = self.align_combo.currentData() != "none"
        grid_h, grid_w = self._frames[0].shape[:2]
        grid_unknown = aligned and self._aligned_frames is None
        has_context_frames = len(ctx.frames) == len(self._raw_frames) and all(f.image is not None for f in ctx.frames)
        if ctx.roi_rect is not None:
            if not roi or grid_unknown or ctx.roi_mode not in ("crop", "paste"):
                return None
            x, y, rw, rh = ctx.roi_rect
            if not _contains((0, 0, grid_w, grid_h), ctx.roi_rect):
                return None
            if ctx.roi_mode == "paste":
                if (width, height) != (grid_w, grid_h):
                    return None
                frame_offset = (x, y)
                image = image[y:y + rh, x:x + rw]
                height, width = image.shape[:2]
            if not _contains(ctx.roi_rect, (x, y, width, height)):
                return None
        elif not grid_unknown and (width, height) != (grid_w, grid_h) and _supports_resize(ctx.algorithm):
            return None
        if has_context_frames and any(
            (f.offset_x, f.offset_y) != frame_offset or f.image.shape[:2] != (height, width) for f in ctx.frames
        ):
            return None
        bounds = (x, y, width, height)
        if not _contains((0, 0, grid_w, grid_h), bounds) or (roi and not _contains(bounds, self.ref_canvas.region())):
            return None
        if grid_unknown and has_context_frames and not _supports_resize(ctx.algorithm) and (width, height) != (grid_w, grid_h):
            if ctx.fusion_details is None or ctx.fusion_details.input_size != (width, height):
                return None
        return image, bounds, (grid_unknown and has_context_frames)

    def _result_key(self, method):
        roi = bool(self.mode_combo.currentData())
        strength = self._shared["sharpen_strength"] if self._shared["sharpen_output"] else 0
        return (self._epoch, roi, tuple(sorted(self._method_params[method].items())),
                strength, self.ref_canvas.region() if roi else None)

    def _refresh_panes(self):
        from controllers.output_manager import fusion_device_lines
        from core.multi_focus_fusion import short_render_device_name

        region = self.ref_canvas.region()
        for method in self._selected_methods():
            canvas, key, entry = self._canvases[method], self._result_key(method), self._results.get(method)
            current = entry is not None and entry["key"] == key
            device_lines = []
            if current:
                record = entry.get("record")
                status = (trans.t("compare_workspace_result").format(name=record.label)
                          if record is not None else trans.t("compare_state_current"))
                details = entry.get("fusion_details")
                if (device_lines := fusion_device_lines(details)):
                    status += " · " + short_render_device_name(details.device)
            elif self._errors.get(method, (None,))[0] == key:
                status = trans.t("msg_error") + ": " + self._errors[method][1]
            elif self._worker is not None and self._active_revision != self._revision:
                status = trans.t("compare_stopping")
            elif self._worker is not None and method == self._active_method:
                status = trans.t("render_stage_fuse")
            elif self._auto_enabled:
                status = trans.t("compare_state_queued")
            elif method in self._cancelled_methods:
                status = trans.t("compare_cancelled")
            else:
                status = trans.t("depth_stale" if method in self._stale_methods else "compare_no_image")
            self._card_status[method].setText(status)
            self._card_status[method].setToolTip("\n".join([status, *device_lines]))
            canvas.set_region(region)
            canvas.set_view_mode(self.view_combo.currentData())
            same_fusion = entry is not None and entry["key"][:-1] == key[:-1]
            pending, display_error = False, ""
            if current:
                pending, display_error = self._request_display(method, entry, region)
            elif same_fusion:
                pending = True
            elif (worker := self._display_workers.get(method)) is not None:
                worker.cancel()
            cache = entry.get("display") if same_fusion else None
            if cache is not None:
                pyr = compare_dialog_entry_pyramid(self, entry, priority=method == self._selected_method)
                canvas.set_result(
                    cache[1], cache[2], full=cache[3], pending=pending, pyramid=pyr, pyramid_bounds=entry["bounds"])
            else:
                canvas.set_result(None, None)
            canvas.set_status(
                display_error or (trans.t("native_detail_loading") if pending else "") if current else status)
        self._sync_inspection()

    def _toggle_inspection(self):
        if self._inspected_method:
            self._close_inspection()
            self._canvases[self._selected_method].setFocus()
        else:
            self._inspected_method = self._selected_method
            self.result_detail.set_title(_method_label(self._inspected_method))
            self.result_views.setCurrentIndex(1)
            self._sync_inspection()

    def _close_inspection(self):
        self._inspected_method, self._inspected_pixels = "", None
        self.result_views.setCurrentIndex(0)
        self.result_detail.set_pixmap(None)
        self._sync_inspection()

    def _sync_inspection(self):
        method, selected = self._selected_method, self._selected_methods()
        available = method and method in selected
        if self._inspected_method and (not available or self._inspected_method != method):
            return self._close_inspection()
        if not self._inspected_method:
            self.result_views.setCurrentWidget(self.result_scroll if selected else self.empty_results)
        pixels = self._canvases[method].displayed_pixels() if available else None
        self.inspect_button.setEnabled(self._inspected_method != "" or pixels is not None)
        self.inspect_button.setText(trans.t("compare_back_to_results" if self._inspected_method else "compare_inspect_result"))
        if not self._inspected_method or pixels == self._inspected_pixels:
            return
        previous, self._inspected_pixels = self._inspected_pixels, pixels
        if pixels is None:
            return self.result_detail.set_pixmap(None)
        pixmap, source, bounds, whole = pixels
        entry = self._results.get(method)
        pyr = compare_dialog_entry_pyramid(self, entry, priority=True) if (whole and entry and entry.get("bounds") == bounds) else None
        self.result_detail.set_pixmap(
            pixmap, reset=(previous is None or (bounds, whole) != previous[2:]),
            source_size=bounds[2:], pixmap_rect=source, preserve_tiles=True, pyramid=pyr)

    def _request_display(self, method, entry, region):
        canvas = self._canvases[method]
        full = self.view_combo.currentData() == "full" and entry["full"]
        if not full and not _contains(entry["bounds"], region):
            return False, ""
        size = max(1, round(canvas.width() * canvas.devicePixelRatioF()))
        from ui.display_profiles import display_profile_for

        managed = getattr(self.window_main, "enable_ui_icc_preview", True)
        display_profile = display_profile_for(self) if managed else b""
        display_key = (entry["key"], full, None if full else region, size, managed, display_profile)
        entry["display_target"] = display_key
        if (cached := entry.get("display")) is not None and cached[0] == display_key:
            return False, ""
        if entry.get("display_error_key") == display_key:
            return False, entry["display_error"]
        if (worker := self._display_workers.get(method)) is not None:
            if worker.entry is not entry:
                worker.cancel()
            return True, ""
        retained = sum(c["display"][1].width() * c["display"][1].height() * 4
                       for c in self._results.values() if c.get("display"))
        retained += max(0, len(self._selected_methods()) - 1) * size * size * 4
        record = entry.get("record")
        metadata = self._calibration.get("linear_dng_metadata")
        profile = record.context.icc_profile if record is not None else self._calibration["icc_profile"]
        worker = DisplayWorker(
            entry["image"], entry["bounds"], region, full, size, metadata, retained,
            source_profile=profile if metadata is None else b"",
            display_profile=display_profile, apply_icc=managed,
        )
        worker.entry, worker.display_key = entry, display_key
        self._display_workers[method] = worker
        worker.ready.connect(lambda px, b, w_flag, m=method, wk=worker: self._display_ready(m, wk, px, b, w_flag))
        worker.failed.connect(lambda msg, m=method, wk=worker: self._display_failed(m, wk, msg))
        worker.finished.connect(lambda m=method, wk=worker: self._display_finished(m, wk))
        worker.start()
        return True, ""

    def _display_ready(self, method, worker, pixels, bounds, whole):
        if not self._current_display(method, worker):
            return
        cached = worker.entry.get("display")
        if cached is not None and cached[0] == worker.entry.get("display_target"):
            return
        if (pixmap := cv2_to_pixmap(pixels)).isNull():
            self._display_failed(method, worker, trans.t("msg_proc_error"))
            return
        worker.entry["display"] = (worker.display_key, pixmap, tuple(bounds), whole)

    def _current_display(self, method, worker):
        return (
            not self._closing and self._display_workers.get(method) is worker
            and self._results.get(method) is worker.entry and not worker._should_cancel()
            and worker.entry["key"][:-1] == self._result_key(method)[:-1]
        )

    def _display_failed(self, method, worker, message):
        if self._current_display(method, worker):
            worker.entry["display_error_key"] = worker.display_key
            worker.entry["display_error"] = message

    def _display_finished(self, method, worker):
        if self._display_workers.get(method) is not worker:
            return
        self._display_workers.pop(method, None)
        worker.deleteLater()
        self._finalize_close() if self._closing else self._refresh_panes()

    def _pending_methods(self, methods=None):
        return [
            m for m in (self._selected_methods() if methods is None else methods)
            if not self._result_is_current(m) and self._errors.get(m, (None,))[0] != self._result_key(m)
        ]

    def _request_changed(self):
        if self._closing:
            return
        self._revision += 1
        if len(self._raw_frames) < 2:
            self.status_label.setText(trans.t("depth_need_two_frames").format(n=len(self._raw_frames)))
        selected = self._selected_methods()
        if self._worker is not None:
            self._worker.cancel()
        if len(self._raw_frames) >= 2 and selected:
            self._reuse_workspace_outputs(selected)
        pending = self._pending_methods(selected) if len(self._raw_frames) >= 2 else []
        self._update_adopt_actions()
        self._schedule_or_idle(pending, selected)

    def run_comparison(self):
        if self._worker is not None:
            self._cancel_requested = True
            self._auto_enabled = False
            self._revision += 1
            self._preview_timer.stop()
            self._worker.cancel()
            self.status_label.setText(trans.t("compare_stopping"))
            self.btn_run.setEnabled(False)
            self._refresh_panes()
            return
        for method in self._selected_methods():
            self._errors.pop(method, None)
        self._request_changed()
        self._preview_timer.start(0)

    def _abort_request(self, message=None):
        self._set_idle()
        if message is not None:
            self.status_label.setText(message)

    def _start_request(self):
        if self._closing or not self._auto_enabled or self._worker is not None:
            return
        if not self._source_revision_matches():
            self._update_adopt_actions()
            return
        if reason := desktop_alignment_lock_reason(self.window_main, self.align_combo.currentData()):
            self._abort_request(reason)
            return
        if not selected_item_enabled(self.align_combo):
            self._abort_request(self.align_combo.currentData(Qt.ItemDataRole.ToolTipRole))
            return
        self._apply_method_availability()
        for method in self._selected_methods():
            if not self._checks[method].isEnabled():
                self._abort_request(self._checks[method].property("unavailableReason"))
                return
        methods = self._selected_methods()
        if not methods or len(self._raw_frames) < 2:
            self._abort_request()
            return
        self._reuse_workspace_outputs(methods)
        region = self.ref_canvas.region()
        if region is None and self.mode_combo.currentData():
            return
        if not (pending := self._pending_methods(methods)):
            self._refresh_panes()
            self._update_adopt_actions()
            self._set_idle()
            return
        if self._aligned_frames is None:
            alignment = self.align_combo.currentData()
            if alignment == "none" and not self._shared["auto_defect_repair"]:
                self._aligned_frames = self._frames = self._raw_frames
            else:
                from ui.progress import show_waiting

                worker = AlignmentWorker(
                    self._raw_frames, alignment, self._shared, self, reverse_registration=self._reverse_registration)
                worker.ready.connect(self._alignment_ready)
                worker.failed.connect(self._alignment_failed)
                self.status_label.setText(trans.t(
                    "render_stage_prepare" if alignment == "none" else "render_stage_align"))
                show_waiting(self.progress)
                self._launch_worker(worker, "alignment")
                return
        self._active_keys = {method: self._result_key(method) for method in pending}
        shared = dict(self._shared, fusion_color=None if self._working_inputs else self._fusion_color)
        worker = PreviewWorker(
            self._aligned_frames, pending, self._method_params, shared, region,
            bool(self.mode_combo.currentData()), self, linear_metadata=self._calibration["linear_dng_metadata"],
            defect_repair=self._defect_repair, aligned=self.align_combo.currentData() != "none",
        )
        worker.result_ready.connect(self._preview_ready)
        worker.method_failed.connect(self._preview_failed)
        worker.progress.connect(self._progress_changed)
        worker.cpu_fallback.connect(self._preview_cpu_fallback)
        self.status_label.setText(trans.t("render_stage_fuse"))
        self.progress.setRange(0, len(pending))
        self.progress.setValue(0)
        self._launch_worker(worker, "preview")

    def _launch_worker(self, worker, kind):
        self._worker, self._worker_kind, self._active_revision = worker, kind, self._revision
        self._active_method = ""
        self._cancelled_methods.clear()
        self._refresh_panes()
        worker.finished.connect(self._worker_finished)
        self.btn_run.setText(trans.t("compare_cancel"))
        self.progress.show()
        worker.start()

    def _current_worker(self):
        return not self._closing and self.sender() is self._worker and self._active_revision == self._revision

    def _alignment_ready(self, frames):
        if not self._current_worker():
            return
        self._clear_frame_preview_cache()
        self._aligned_frames = self._frames = list(frames)
        self._defect_repair = self._worker.defect_repair
        self._working_inputs = False
        self._show_frame(self._ref_index)
        self._refresh_panes()

    def _alignment_failed(self, message):
        if not self._current_worker():
            return
        self._auto_enabled = False
        self.status_label.setText(f"{trans.t('msg_error')}: {message}")
        for method in self._selected_methods():
            self._canvases[method].set_status(message)

    def _select_method(self, method: str) -> None:
        """Mark one result as the adoption candidate."""
        if method not in self._canvases:
            return
        self._selected_method = "" if self._selected_method == method else method
        for name, canvas in self._canvases.items():
            canvas.set_selected(name == self._selected_method and bool(self._selected_method))
        self._update_adopt_actions()
        self._sync_inspection()

    def _full_result_entry(self, method: str):
        """Return the active full-frame result for method, including reused workspace outputs."""
        return (self._full_results.get(method) or self._reused_full.get(method)) if method else None

    def _source_revision_matches(self):
        return self._source_revision == getattr(self.window_main, "source_revision", 0)

    def _update_adopt_actions(self) -> None:
        if not self._source_revision_matches():
            self._auto_enabled = False
            self._preview_timer.stop()
            for btn in (self.btn_run, self.btn_adopt_params, self.btn_adopt_output, self.btn_verify, self.btn_retry):
                btn.setEnabled(False)
            self.status_label.setText(trans.t("msg_dialog_stack_changed"))
            return
        method = self._selected_method
        selected = self._selected_methods()
        candidate = method in selected
        self.candidate_hint.setText(trans.t("compare_candidate_hint" if candidate else "compare_candidate_prompt"))
        self.candidate_hint.setVisible(bool(selected))
        self.candidate_actions.setVisible(candidate)
        self.btn_adopt_params.setVisible(candidate)
        self.btn_adopt_output.setVisible(candidate)
        available = candidate and self._worker is None and not self._closing
        direction_mismatch = (bool(method) and self._result_is_current(method)
                              and not self._direction_matches_single_method(method))
        roi_mode = bool(self.mode_combo.currentData())
        self.btn_verify.setVisible(bool(method) and (roi_mode or direction_mismatch))
        reason = trans.t("compare_direction_needs_verify") if direction_mismatch else ""
        self.btn_adopt_params.setToolTip(reason)
        self.btn_verify.setToolTip(reason)
        self.btn_verify.setEnabled(available and self._result_is_current(method))
        self.btn_retry.setVisible(bool(method) and method in self._errors)
        self.btn_retry.setEnabled(available and method in self._errors)
        if (overview := self.view_combo.model().item(self.view_combo.findData("full"))) is not None:
            overview.setEnabled(not roi_mode)
        if roi_mode and self.view_combo.currentData() == "full":
            self.view_combo.setCurrentIndex(self.view_combo.findData("detail"))
        eligible = available and self._result_is_current(method) and not self._published and not self._publishing
        self.btn_adopt_params.setEnabled(eligible and not direction_mismatch)
        result = self._full_result_entry(method)
        self.btn_adopt_output.setEnabled(eligible and bool(result) and result["key"] == self._result_key(method))

    def _retry_method(self):
        if (method := self._selected_method) and self._worker is None:
            self._errors.pop(method, None)
            self._request_changed()
            self._preview_timer.start(0)

    def _verify_full(self):
        method = self._selected_method
        if not method or self._worker is not None or not self._result_is_current(method):
            return
        for name, check in self._checks.items():
            with QSignalBlocker(check):
                check.setChecked(name == method)
        self._methods_changed(True)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(False))
        self._preview_timer.start(0)

    def _result_is_current(self, method: str) -> bool:
        cached = self._results.get(method)
        return bool(cached) and cached["key"] == self._result_key(method)

    def _adopt_params(self) -> None:
        """Copy the candidate's parameters to the main window; no render."""
        if not self._source_revision_matches():
            self._update_adopt_actions()
            return
        method = self._selected_method
        if (not method or not self.btn_adopt_params.isEnabled()
                or not self._result_is_current(method) or not self._direction_matches_single_method(method)):
            return
        window, params = self.window_main, dict(self._method_params.get(method, {}))
        record = self._results[method].get("record")
        options = record.context.parameters if record is not None else self._shared["method_options"][method]
        previous = window._capture_parameter_state()
        try:
            with window._restore_scope():
                if hasattr(window, "set_alignment_method"):
                    window.set_alignment_method(self.align_combo.currentData())
                if hasattr(window, "chk_reverse_order"):
                    window.chk_reverse_order.setChecked(self._shared["sort_mode"] == "desc")
                if hasattr(window, "set_fusion_method"):
                    window.set_fusion_method(method)
                window.set_fusion_parameters(method, params)
                window.set_registration_parameters(
                    self.align_combo.currentData(), self.registration_parameter_panel.values())
                if hasattr(window, "set_brightness_option"):
                    window.set_brightness_option("exposure_match", method, options.get("exposure_match", False))
                    window.set_brightness_option("base_correct", method, options.get("base_frame", "none") != "none")
            window.persist_settings()
            if hasattr(window, "push_parameter_undo"):
                window.push_parameter_undo(previous)
        except Exception as exc:
            if hasattr(window, "_restore_parameter_state"):
                try:
                    window._restore_parameter_state(previous)
                except Exception as restore_error:
                    self.status_label.setText(f"{exc}\n{restore_error}")
                    return
            self.status_label.setText(str(exc))
            return
        if hasattr(window, "statusBar"):
            window.statusBar().showMessage(trans.t("compare_params_adopted"), 6000)
        self.accept()

    def _adopt_output(self) -> None:
        """Publish the selected full-frame result as a new output."""
        if not self._source_revision_matches():
            self._update_adopt_actions()
            return
        method = self._selected_method
        if not method or self._published or self._publishing or self._worker is not None:
            return
        entry = self._full_result_entry(method)
        if not entry or entry["key"] != self._result_key(method) or not self._result_is_current(method):
            return
        image = entry["image"]
        self._publishing = True
        self._update_adopt_actions()
        try:
            from controllers.output_manager import OutputRecord
            from core.render_context import build_render_context

            label = f"{_method_label(method)} · {trans.t('compare_output_suffix')}"
            alignment = self.align_combo.currentData()
            frames = self._aligned_frames or self._raw_frames
            depth, excluded, reused = entry.get("rendered_depth"), entry.get("source_exclusions"), entry.get("record")
            already_converted = self._working_inputs
            calibration = dict(self._calibration)
            if reused is not None:
                source = reused.context
                frames, excluded = [frame.image for frame in source.frames], source.source_exclusions
                calibration["frame_icc_profiles"] = source.frame_icc_profiles
                already_converted = self._fusion_color is not None
                if (retained := source.rendered_depth) is not None:
                    depth = {
                        "index": retained.index, "valid_rect": retained.valid_rect,
                        "valid_mask": retained.valid_mask, "reverse_order": retained.reverse_order,
                        "parameters": retained.parameters, "frame_count": len(source.frames),
                        "method": source.algorithm, "roi_rect": source.roi_rect,
                    }
            if already_converted:
                calibration["frame_icc_profiles"] = (calibration["icc_profile"],) * len(frames)
            context = build_render_context(
                frames, image, filenames=self._source_names, algorithm=method,
                alignment_options=alignment_steps(alignment), aligned=alignment != "none",
                source_indices=self._source_indices, source_revision=self._source_revision,
                source_content_revision=self._source_content_revision, frame_ids=self._frame_ids,
                parameters={
                    **{k: v for k, v in self._shared.items() if k != "method_options"},
                    **self._shared["method_options"][method], "fusion_parameters": self._method_params[method],
                },
                fusion_details=entry.get("fusion_details"), rendered_depth=depth, source_exclusions=excluded,
                fusion_color=None if already_converted else self._fusion_color, **calibration,
            )
            record = OutputRecord.create(
                image, label, context=context, kind="compare", exported=False,
                fusion_details=entry.get("fusion_details"),
            )
            if reused is not None:
                record.elapsed_seconds = reused.elapsed_seconds
            self.window_main.output_manager.publish_compare_output(record)
            self._published = True
        except Exception as exc:
            self.status_label.setText(f"{trans.t('msg_error')}: {exc}")
        finally:
            self._publishing = False
            self._update_adopt_actions()
        if self._published:
            self.accept()

    def _preview_ready(self, method, image, bounds):
        if not self._current_worker() or method not in self._selected_methods():
            return
        if (key := self._active_keys.get(method)) != self._result_key(method):
            return
        x, y, width, height = tuple(bounds)
        is_full = (not key[1] and x == 0 and y == 0 and (height, width) == self._aligned_frames[0].shape[:2]
                   and (height, width) == image.shape[:2])
        previous = self._results.get(method)
        same_fusion = previous is not None and previous["key"][:-1] == key[:-1]
        entry = {
            "key": key, "image": image, "bounds": tuple(bounds), "full": is_full,
            "display": previous.get("display") if same_fusion else None,
            "fusion_details": self._worker.fusion_details.get(method), "source_exclusions": self._worker.source_exclusions.get(method),
            "rendered_depth": self._worker.rendered_depth.get(method) if is_full else None,
        }
        self._results[method] = entry
        self._full_results[method] = entry if is_full else self._full_results.pop(method, None)
        if not is_full:
            self._full_results.pop(method, None)
        self._errors.pop(method, None)
        self._update_adopt_actions()
        self._refresh_panes()

    def _preview_failed(self, method, message):
        if self._current_worker():
            self._errors[method] = (self._active_keys[method], message)
            self._refresh_panes()

    def _progress_changed(self, done, total, method):
        if not self._current_worker():
            return
        self._active_method = method
        self._refresh_panes()
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(done)
        if method:
            self.status_label.setToolTip("")
            self.status_label.setText(f"{trans.t('render_stage_fuse')} {_method_label(method)}")

    def _preview_cpu_fallback(self, method, reasons):
        if self._current_worker() and not self._cancel_requested:
            text = f"{_method_label(method)} · {trans.t('render_gpu_cpu_fallback')}"
            self.status_label.setText(text)
            self.status_label.setToolTip("\n".join([text, *reasons]))

    def _worker_finished(self):
        if (worker := self.sender()) is not self._worker:
            return
        self._worker = self._worker_kind = None
        worker.deleteLater()
        if self._closing:
            self._finalize_close()
            return
        if self._cancel_requested:
            self._cancelled_methods.update(m for m in self._selected_methods() if not self._result_is_current(m))
            self._cancel_requested = False
            self.status_label.setText(trans.t("compare_cancelled"))
            self._set_idle(preserve_status=True)
            self.btn_run.setEnabled(len(self._raw_frames) >= 2 and bool(self._selected_methods()))
            self._update_adopt_actions()
            self._refresh_panes()
            return
        self.btn_run.setEnabled(len(self._raw_frames) >= 2 and bool(self._selected_methods()))
        self._set_idle()
        if self._auto_enabled and not self._preview_timer.isActive() and self._pending_methods():
            self._preview_timer.start(0)

    def _set_idle(self, *, preserve_status: bool = False):
        self.btn_run.setText(trans.t("compare_run"))
        self.progress.hide()
        self.status_label.setToolTip("")
        methods = self._selected_methods()
        failed = [m for m in methods if self._errors.get(m, (None,))[0] == self._result_key(m)]
        done = [m for m in methods if self._result_is_current(m)]
        if not preserve_status:
            if failed or done:
                summary = trans.t("compare_done_summary").format(done=len(done), total=len(methods))
                self.status_label.setText(summary + (" · " + trans.t("msg_error") if failed else ""))
            elif self._auto_enabled or (not methods and len(self._raw_frames) >= 2):
                self.status_label.setText("")
        self._update_adopt_actions()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Resize:
            self._layout_timer.start(0)
        method = watched.property("compare_method") if hasattr(watched, "property") else None
        if method and event.type() == QEvent.Type.MouseButtonPress:
            self._select_method(str(method))
            return True
        if method and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
                if not event.isAutoRepeat():
                    self._select_method(str(method))
                return True
        if method and event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            watched.update()
        return super().eventFilter(watched, event)

    def _toggle_fullscreen(self):
        self.set_fullscreen(not self.isFullScreen())

    def set_fullscreen(self, enabled: bool):
        """Toggle fullscreen, restoring the windowed geometry on exit."""
        if bool(enabled):
            if not self.isFullScreen():
                self._windowed_geometry = self.saveGeometry()
                self.showFullScreen()
        elif self.isFullScreen():
            self.showNormal()
            if self._windowed_geometry is not None:
                self.restoreGeometry(self._windowed_geometry)
                self._windowed_geometry = None
        self._sync_fullscreen_button()
        self._layout_timer.start(0)

    def _sync_fullscreen_button(self):
        self.fullscreen_button.setText(trans.t(
            "compare_exit_fullscreen" if self.isFullScreen() else "compare_fullscreen"))

    def event(self, event):
        result = super().event(event)
        screen_events = (
            getattr(QEvent.Type, "ScreenChangeInternal", None),
            getattr(QEvent.Type, "DevicePixelRatioChange", None),
        )
        if event.type() in screen_events and hasattr(self, "ref_canvas") and not self._closing:
            self._layout_timer.start(0)
            self.ref_canvas.display_density_changed()
            self.result_detail.display_density_changed()
        return result

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._sync_fullscreen_button()

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == Qt.Key.Key_Escape and self.isFullScreen():
            self.set_fullscreen(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def _refresh_layout(self):
        if self._closing:
            return
        self._refresh_panes()
        selected = tuple(self._selected_methods())
        width, spacing = max(1, self.result_scroll.viewport().width()), self.grid.spacing()
        columns = max(1, (width + spacing) // (self._detail_size + spacing))
        if (state := (columns, selected)) == self._layout_state:
            return
        self._layout_state = state
        while self.grid.count():
            self.grid.takeAt(0)
        for method, canvas in self._canvases.items():
            canvas.setVisible(method in selected)
            self._cards[method].setVisible(method in selected)
        for index, method in enumerate(selected):
            self.grid.addWidget(self._cards[method], index // columns, index % columns)

    def done(self, result):
        if self._closing:
            return
        settings = get_settings()
        settings.setValue("compare/preview_size", self._detail_size)
        if (geometry := self._windowed_geometry if self.isFullScreen() else self.saveGeometry()) is not None:
            settings.setValue("compare/geometry", geometry)
        settings.setValue("compare/splitter", self.split.saveState())
        settings.setValue("compare/settings_splitter", self._settings_splitter.saveState())
        self._closing, self._close_code, self._auto_enabled = True, result, False
        self._revision += 1
        self._preview_timer.stop()
        self._layout_timer.stop()
        self._cancel_display_workers()
        self._cancel_source_previews()
        if self._worker is not None:
            self._worker.cancel()
        if self._has_workers():
            self.status_label.setText(trans.t("compare_stopping"))
            self.setEnabled(False)
            return
        self._finalize_close()

    def shutdown_running(self):
        if not self._closing:
            self.reject()
        return self._has_workers()

    def _has_workers(self):
        return bool(
            self._worker is not None or self._reference_worker is not None
            or self._source_preview_workers or self._display_workers
        )

    def _finalize_close(self):
        if self._finalized or self._has_workers():
            return
        self._finalized = True
        for store in (self._results, self._full_results, self._reused_full,
                      self._errors, self._active_keys, self._workspace_outputs):
            store.clear()
        self._clear_frame_preview_cache()
        for canvas in self._canvases.values():
            canvas.set_result(None, None)
        self._inspected_pixels = None
        self.result_detail.set_pixmap(None)
        with QSignalBlocker(self.ref_canvas):
            self.ref_canvas.set_pixmap(None)
        self._aligned_frames = self._defect_repair = None
        self._frames, self._raw_frames, self._calibration = [], [], {}
        super().done(self._close_code)
        self.deleteLater()

    def closeEvent(self, event):  # noqa: N802
        self.done(QDialog.DialogCode.Rejected)
        event.ignore() if self._has_workers() else event.accept()
