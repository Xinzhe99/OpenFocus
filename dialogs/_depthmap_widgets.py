"""Reusable Qt widgets, vector export icons, custom color scheme editor, and UI builders for DepthMapDialog."""
from __future__ import annotations

import cv2
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout,
    QGroupBox, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QTabWidget, QToolButton, QWidget,
)

from core.algorithms import alignment_steps, depth_algorithms
from dialogs.depth_measurement import (
    DepthMeasurementCanvas, DepthMeasurementCoordinates, DepthProfilePlot,
)
from locales import trans
from locales.depth_measurement_i18n import measurement_text
from ui._qt_builders import button_bar, labeled_row, make_button, make_card, make_hbox, make_vbox
from ui.algorithm_combo import fill_alignment_combo
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import register_help_target
from ui.styles import depth_color_swatch_qss
from utils import colormap as cmap
from utils.design_tokens import FIXED, palette
from widgets.flow_layout import FlowPanel
from widgets.stepper import StepperSpinBox
from widgets.workspace import bind_fullscreen_button

_DEFAULT_METHOD_COLORMAP = "turbo"


def _draw_depth_export_pixmap(kind: str, color_hex: str) -> QPixmap:
    """Render a crisp 16x16 (@2x) monochrome vector icon for depth export buttons."""
    pm = QPixmap(32, 32)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    col = QColor(color_hex)
    p.setPen(QPen(col, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    if kind == "color":
        for x, y in ((2.5, 2.5), (9.0, 2.5), (2.5, 9.0), (9.0, 9.0)):
            p.drawRoundedRect(QRectF(x, y, 4.5, 4.5), 1.0, 1.0)
        p.setBrush(col)
        p.drawRoundedRect(QRectF(9.0, 2.5, 4.5, 4.5), 1.0, 1.0)
    elif kind == "raw":
        for x, top in ((3.0, 9.0), (6.3, 5.5), (9.6, 3.0), (12.9, 7.0)):
            p.drawLine(QPointF(x, 13.0), QPointF(x, top))
    elif kind == "indices":
        for dy in (0.0, 3.3, 6.6):
            p.drawLine(QPointF(3.0, 5.2 + dy), QPointF(8.0, 2.7 + dy))
            p.drawLine(QPointF(8.0, 2.7 + dy), QPointF(13.0, 5.2 + dy))
        p.drawLine(QPointF(13.0, 5.2), QPointF(8.0, 7.7))
        p.drawLine(QPointF(8.0, 7.7), QPointF(3.0, 5.2))
    elif kind == "render":
        p.drawRoundedRect(QRectF(2.2, 2.8, 11.6, 10.4), 1.5, 1.5)
        pts = ((3.8, 11.4), (6.8, 7.8), (9.2, 10.0), (11.0, 8.2), (12.6, 11.4))
        for a, b in zip(pts, pts[1:]):
            p.drawLine(QPointF(*a), QPointF(*b))
    elif kind == "contrast":
        p.drawEllipse(QRectF(2.5, 2.5, 11.0, 11.0))
        p.setBrush(col)
        p.drawPie(QRectF(2.5, 2.5, 11.0, 11.0), 90 * 16, 180 * 16)
    elif kind == "physical":
        p.drawLine(QPointF(5.5, 2.5), QPointF(5.5, 13.5))
        for y, w in ((3.5, 4.0), (6.5, 2.5), (9.5, 4.0), (12.5, 2.5)):
            p.drawLine(QPointF(5.5, y), QPointF(5.5 + w, y))
        for a, b in (((12.2, 3.0), (12.2, 13.0)), ((10.5, 4.7), (12.2, 3.0)), ((13.9, 4.7), (12.2, 3.0))):
            p.drawLine(QPointF(*a), QPointF(*b))
    elif kind == "mesh3d":
        p.drawPolygon(QPolygonF([QPointF(*pt) for pt in (
            (8.0, 2.0), (13.4, 5.0), (13.4, 11.0), (8.0, 14.0), (2.6, 11.0), (2.6, 5.0))]))
        for end in ((8.0, 14.0), (2.6, 5.0), (13.4, 5.0)):
            p.drawLine(QPointF(8.0, 8.0), QPointF(*end))
    elif kind == "html3d":
        p.drawEllipse(QRectF(2.4, 2.4, 11.2, 11.2))
        p.drawEllipse(QRectF(5.2, 2.4, 5.6, 11.2))
        p.drawLine(QPointF(2.6, 8.0), QPointF(13.4, 8.0))
    p.end()
    return pm


def _make_depth_export_icon(kind: str, theme: str = "light") -> QIcon:
    """Build Normal/Disabled monochrome QIcon consistent with active theme tokens."""
    t = palette(theme if theme in ("light", "dark", "gray") else "light")
    icon = QIcon()
    icon.addPixmap(_draw_depth_export_pixmap(kind, t["text"]), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_draw_depth_export_pixmap(kind, t["textFaint"]), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def _lut_to_pixmap(lut, *, width=None, height=None, scaled=False) -> QPixmap:
    strip = cmap.lut_preview_bgr(lut, width=width, height=height) if width else cmap.lut_preview_bgr(lut)
    rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
    pm = QPixmap.fromImage(QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format.Format_RGB888))
    if scaled and width and height:
        return pm.scaled(width, height, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.FastTransformation)
    return pm


def _cfg_widget(widget, *, obj=None, tip=None, acc=None, acc_desc=None, wrap=False, policy=None, max_w=None, min_h=None):
    if obj:
        widget.setObjectName(obj)
    if tip:
        widget.setToolTip(tip)
    if acc:
        widget.setAccessibleName(acc)
    if acc_desc:
        widget.setAccessibleDescription(acc_desc)
    if wrap:
        widget.setWordWrap(True)
    if policy is not None:
        widget.setSizePolicy(*policy)
    if max_w is not None:
        widget.setMaximumWidth(max_w)
    if min_h is not None:
        widget.setMinimumHeight(min_h)
    return widget


class _GradientBar(QLabel):
    """Thin color legend: LUT gradient with endpoint labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lut, self._right, self._left, self._middle = None, "N-1", "1", ""
        self.setMinimumHeight(36)
        self.setText("")

    def set_lut(self, lut, right_label="N", left_label="1", middle_label=""):
        self._lut, self._right = lut, right_label
        self._left, self._middle = str(left_label), str(middle_label)
        self.setToolTip("")
        self.update()

    def paintEvent(self, event):
        from ui.styles import CURRENT_THEME

        p = QPainter(self)
        p.fillRect(self.rect(), QColor(palette(CURRENT_THEME)["surfaceSunken"]))
        if self._lut is None:
            return
        m, bar, n = 12, max(1, self.height() - 18), max(1, self.width() - 24)
        for i in range(n):
            c = self._lut[int(i / n * 255)]
            p.setPen(QColor(c[2], c[1], c[0]))
            p.drawLine(m + i, 0, m + i, bar)
        p.setPen(QColor(palette(CURRENT_THEME)["textMuted"]))
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        y = self.height() - 3
        p.drawText(2, y, self._left)
        p.drawText((self.width() - p.fontMetrics().horizontalAdvance(self._middle)) // 2, y, self._middle)
        p.drawText(self.width() - 8 - p.fontMetrics().horizontalAdvance(self._right), y, self._right)


def _contrasting_text_color(color: QColor) -> str:
    """Return dark or light foreground hex color with readable contrast."""
    if not color.isValid():
        return FIXED["contrastLight"]
    return FIXED["contrastDark"] if (0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()) >= 140 else FIXED["contrastLight"]


class _CustomSchemeDialog(QDialog):
    """Edit one custom scheme: named list of (position, color) stops."""

    def __init__(self, name, stops, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("depth_custom_scheme_title"))
        self.setMinimumWidth(460)
        self.stops = [list(s) for s in (stops or cmap.default_stops())]

        v = make_vbox(self)
        self.name_edit = QLineEdit(name)
        v.addLayout(labeled_row(trans.t("depth_scheme_name"), self.name_edit)[0])
        self.listw = QListWidget()
        self.listw.setMaximumHeight(150)
        v.addWidget(self.listw)
        v.addLayout(button_bar(
            ((trans.t("depth_add_stop"), self._add_stop), (trans.t("depth_del_stop"), self._del_stop)),
            stretch_before=False, stretch_after=True,
        )[0])
        self.preview = _cfg_widget(QLabel(), min_h=18)
        v.addWidget(self.preview)
        close_row, (_, ok_button) = button_bar((
            (trans.t("btn_cancel"), self.reject),
            (trans.t("btn_ok"), self.accept, {"object_name": "primaryButton"}),
        ))
        ok_button.setDefault(True)
        v.addLayout(close_row)
        self._refresh()

    def _add_stop(self):
        pos = 1.0 if not self.stops else round(min(1.0, self.stops[-1][0] + 0.25), 3)
        self.stops.append([pos, FIXED["contrastLight"]])
        self._refresh()

    def _del_stop(self):
        if len(self.stops) > 1 and self.listw.currentRow() >= 0:
            del self.stops[self.listw.currentRow()]
            self._refresh()

    def _refresh(self):
        self.listw.clear()
        for pos, color in self.stops:
            item = QListWidgetItem(f"{pos:.2f}   {color}")
            bg = QColor(color)
            item.setBackground(bg)
            item.setForeground(QColor(_contrasting_text_color(bg)))
            self.listw.addItem(item)
        try:
            self.preview.setPixmap(_lut_to_pixmap(cmap.build_lut_from_stops(self.stops), width=256, height=16, scaled=True))
        except Exception:
            self.preview.clear()

    def _edit_stop(self, item):
        """Double-click: edit this stop's position and color in one mini form."""
        row = self.listw.row(item)
        pos, color = self.stops[row]
        d = QDialog(self)
        d.setWindowTitle(trans.t("depth_edit_stop"))
        lay = QFormLayout(d)
        lay.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        spin = QDoubleSpinBox(d)
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.05)
        spin.setValue(pos)
        holder = {"color": color}
        color_btn = QPushButton(color, objectName="depthColorSwatch")

        def apply_swatch(hex_color):
            color_btn.setText(hex_color)
            color_btn.setStyleSheet(depth_color_swatch_qss(hex_color, _contrasting_text_color(QColor(hex_color))))

        def pick():
            if (c := QColorDialog.getColor(QColor(holder["color"]), d, trans.t("depth_pick_color"))).isValid():
                holder["color"] = c.name().upper()
                apply_swatch(holder["color"])

        apply_swatch(color)
        color_btn.clicked.connect(pick)
        lay.addRow(trans.t("depth_stop_position"), spin)
        lay.addRow(trans.t("depth_stop_color"), color_btn)
        footer, _ = button_bar(((trans.t("btn_ok"), d.accept),))
        lay.addRow(footer)
        if d.exec():
            self.stops[row] = [round(float(spin.value()), 3), holder["color"]]
            self._refresh()


class _DepthMapUiBuilderMixin:
    """Layout construction and context-help registration for DepthMapDialog."""

    def _build_preview_pane(self):
        from widgets.depth_surface import DepthSurface

        pv = QWidget()
        pvlay = make_vbox(pv, margins=0)
        self.preview_lbl = DepthMeasurementCanvas(trans.t("depth_no_map_yet"))
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setMinimumSize(180, 130)
        _cfg_widget(self.preview_lbl, obj="depthPreview",
                    policy=(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored))
        self.tabs = QTabWidget()

        map_page = QWidget()
        map_lay = make_vbox(map_page, margins=0)
        measurement_bar = FlowPanel(h_spacing=6, v_spacing=4)
        for attr, key, tip_key, slot in (
            ("btn_measure_profile", "profile", "profile_tip", lambda: self._begin_measurement("profile")),
            ("btn_measure_step", "step", "step_tip", lambda: self._begin_measurement("step")),
            ("btn_measure_clear", "clear", "clear_tip", self._clear_measurement),
            ("btn_measure_csv", "export", "export_tip", self._save_measurement_csv),
        ):
            btn = make_button(measurement_text(key), slot, object_name="secondaryButton",
                              auto_default=False, tooltip=measurement_text(tip_key))
            setattr(self, attr, btn)
            measurement_bar.add(btn)
        self.preview_lbl.selection_changed.connect(self._measure_selection)
        map_lay.addWidget(measurement_bar)
        self.measurement_coordinates = tuple(DepthMeasurementCoordinates(i) for i in range(2))
        for row in self.measurement_coordinates:
            row.applied.connect(self.preview_lbl.set_selection)
            map_lay.addWidget(row)
        self.preview_lbl.coordinates_changed.connect(
            lambda index, points: self.measurement_coordinates[index].set_points(points))
        map_lay.addWidget(self.preview_lbl, 1)
        self.measurement_plot = DepthProfilePlot()
        map_lay.addWidget(self.measurement_plot)
        self.measurement_status = _cfg_widget(QLabel(), obj="mutedLabel", wrap=True)
        self.measurement_status.setTextFormat(Qt.TextFormat.PlainText)
        self.measurement_status.hide()
        map_lay.addWidget(self.measurement_status)
        self.tabs.addTab(map_page, trans.t("depth_tab_map"))

        surf_page = QWidget()
        surf_lay = make_vbox(surf_page, margins=(0, 4, 0, 0), spacing=6)
        toolbar_3d = FlowPanel(h_spacing=6, v_spacing=4)
        self.render_mode_combo = QComboBox()
        for mode_id, mode_key in (
            ("textured", "depth_3d_mode_textured"), ("shaded_clay", "depth_3d_mode_clay"),
            ("depth_color", "depth_3d_mode_depth_color"), ("wireframe", "depth_3d_mode_wireframe"),
            ("textured_wireframe", "depth_3d_mode_textured_wireframe"),
        ):
            self.render_mode_combo.addItem(trans.t(mode_key), mode_id)
        self.render_mode_combo.currentIndexChanged.connect(self._on_render_mode_changed)
        mode_wrap = QWidget()
        mode_wrap.setLayout(labeled_row(trans.t("depth_3d_render_mode"), self.render_mode_combo, stretch=0, spacing=4)[0])
        toolbar_3d.add(mode_wrap)
        self.surface = DepthSurface()
        self.surface.setMinimumSize(180, 160)
        self.surface.setToolTip(trans.t("depth_3d_surface_gestures"))
        for attr, title_key, tip_key, slot in (
            ("btn_export_anaglyph", "depth_3d_export_anaglyph", None,
             lambda: self._export_stereo_kind("anaglyph", "depth_3d_anaglyph_title", "depth_anaglyph_3d")),
            ("btn_export_stereo_pair", "depth_3d_export_stereo_pair", None,
             lambda: self._export_stereo_kind("stereo_pair", "depth_3d_stereo_pair_title", "depth_stereo_pair")),
            ("btn_export_turntable", "depth_3d_export_turntable", None, self._export_turntable),
            ("btn_export_html_3d", "depth_3d_export_html", "depth_3d_export_html_hint", self._export_html_3d),
            ("btn_surface_reset", "depth_3d_reset", None, self.surface.reset_view),
        ):
            btn = make_button(trans.t(title_key), slot, object_name="secondaryButton",
                              auto_default=False, tooltip=trans.t(tip_key) if tip_key else None)
            setattr(self, attr, btn)
            toolbar_3d.add(btn)
        surf_lay.addWidget(toolbar_3d)
        surf_lay.addWidget(self.surface, 1)
        self.lbl_surface_state = _cfg_widget(QLabel(""), obj="mutedLabel", wrap=True)
        surf_lay.addWidget(self.lbl_surface_state)

        geom_row = make_hbox(margins=0, spacing=10)
        self.relief_row = QWidget()
        self.relief_spin = _cfg_widget(
            StepperSpinBox(minimum=1, maximum=100, decimals=0, step=1, value=15),
            tip=trans.t("depth_relief_hint"), max_w=116,
        )
        self.relief_spin.setSuffix(" %")
        self.relief_spin.valueChanged.connect(lambda v: self.surface.set_relief(v / 100.0))
        relief_lay, relief_lbl = labeled_row(trans.t("depth_relief"), self.relief_spin, stretch=0)
        self.relief_row.setLayout(relief_lay)
        relief_lbl.setBuddy(self.relief_spin)
        geom_row.addWidget(self.relief_row)

        self.surface_smooth_slider = QSlider(Qt.Orientation.Horizontal)
        self.surface_smooth_slider.setRange(0, 100)
        self.surface_smooth_slider.setSingleStep(5)
        self.surface_smooth_slider.setPageStep(10)
        self.surface_smooth_slider.setValue(50)
        self.surface_smooth_slider.setToolTip(trans.t("depth_3d_smoothing_hint"))
        self.surface_smooth_val = QLabel("50")
        self.surface_smooth_val.setMinimumWidth(max(32, self.surface_smooth_val.fontMetrics().horizontalAdvance("100") + 6))
        self.surface_smooth_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.surface_smooth_slider.sliderPressed.connect(lambda: self.surface.set_interactive(True))
        self.surface_smooth_slider.sliderReleased.connect(lambda: self.surface.set_interactive(False))
        self.surface_smooth_slider.valueChanged.connect(
            lambda v: (self.surface_smooth_val.setText(str(v)), self.surface.set_smoothing(float(v))))
        smooth_row = make_hbox(margins=0, spacing=6)
        smooth_row.addWidget(QLabel(trans.t("depth_3d_smoothing")))
        smooth_row.addWidget(self.surface_smooth_slider, 1)
        smooth_row.addWidget(self.surface_smooth_val)
        geom_row.addLayout(smooth_row, 1)

        self.surface_quality_combo = QComboBox()
        for q_id, q_key in (
            ("low", "depth_3d_quality_low"), ("medium", "depth_3d_quality_medium"),
            ("high", "depth_3d_quality_high"), ("ultra", "depth_3d_quality_ultra"),
        ):
            self.surface_quality_combo.addItem(trans.t(q_key), q_id)
        self.surface_quality_combo.setCurrentIndex(2)
        self.surface_quality_combo.setToolTip(trans.t("depth_3d_detail_hint"))
        self.surface_quality_combo.currentIndexChanged.connect(self._on_surface_quality_changed)
        qual_lay, _ = labeled_row(trans.t("depth_3d_surface_quality"), self.surface_quality_combo, stretch=0, spacing=4)
        geom_row.addLayout(qual_lay)

        self.detail_slider = QSlider(Qt.Orientation.Horizontal)
        self.detail_slider.setRange(20, 100)
        self.detail_slider.setSingleStep(5)
        self.detail_slider.setPageStep(10)
        self.detail_slider.setValue(60)
        self.detail_slider.setToolTip(trans.t("depth_3d_detail_hint"))
        self.detail_value = QLabel("0.60x")
        self.detail_value.setMinimumWidth(max(48, self.detail_value.fontMetrics().horizontalAdvance("1.00x") + 10))
        self.detail_value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.detail_slider.sliderPressed.connect(lambda: self.surface.set_interactive(True))
        self.detail_slider.sliderReleased.connect(lambda: self.surface.set_interactive(False))
        self.detail_slider.valueChanged.connect(
            lambda v: (self.detail_value.setText(f"{v / 100.0:.2f}x"), self.surface.set_detail(v)))
        detail_row = make_hbox(margins=0, spacing=6)
        detail_row.addWidget(QLabel(trans.t("depth_3d_detail")))
        detail_row.addWidget(self.detail_slider, 1)
        detail_row.addWidget(self.detail_value)
        geom_row.addLayout(detail_row, 1)

        surf_lay.addLayout(geom_row)

        opts_3d_row = make_hbox(margins=0, spacing=10)
        self.chk_surface_texture = _cfg_widget(
            QCheckBox(trans.t("depth_3d_texture_toggle")), tip=trans.t("depth_3d_texture_toggle_hint"))
        self.chk_surface_texture.setChecked(True)
        self.chk_surface_texture.toggled.connect(self._on_surface_texture_toggled)
        opts_3d_row.addWidget(self.chk_surface_texture)

        self.chk_surface_bbox = _cfg_widget(
            QCheckBox(trans.t("depth_3d_show_bbox")), tip=trans.t("depth_3d_show_bbox_hint"))
        self.chk_surface_bbox.toggled.connect(self.surface.set_show_bbox)
        opts_3d_row.addWidget(self.chk_surface_bbox)

        self.btn_surface_bg = _cfg_widget(
            QPushButton(QColor(0, 0, 0).name().upper()), obj="depthColorSwatch",
            tip=trans.t("depth_3d_bg_color_hint"), max_w=88)
        self.btn_surface_bg.setAutoDefault(False)
        self.btn_surface_bg.clicked.connect(self._pick_surface_bg_color)
        bg_lay, _ = labeled_row(trans.t("depth_3d_bg_color"), self.btn_surface_bg, stretch=0, spacing=4)
        opts_3d_row.addLayout(bg_lay)
        opts_3d_row.addStretch(1)

        self.btn_lighting_toggle = QToolButton()
        self.btn_lighting_toggle.setObjectName("paramDisclosureButton")
        self.btn_lighting_toggle.setCheckable(True)
        self.btn_lighting_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_lighting_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.btn_lighting_toggle.setText(trans.t("depth_3d_lighting_group"))
        self.btn_lighting_toggle.toggled.connect(self._set_lighting_expanded)
        opts_3d_row.addWidget(self.btn_lighting_toggle)
        surf_lay.addLayout(opts_3d_row)

        self.lighting_group = QGroupBox(trans.t("depth_3d_lighting_group"))
        light_grid = QGridLayout(self.lighting_group)
        light_grid.setContentsMargins(8, 6, 8, 6)
        light_grid.setHorizontalSpacing(8)
        light_grid.setVerticalSpacing(4)
        for row_idx, col_base, s_attr, v_attr, title_key, lo, hi, init, fmt_fn, setter in (
            (0, 0, "light_azimuth_slider", "light_azimuth_val", "depth_3d_light_azimuth",
             0, 360, 315, lambda v: f"{v}°", lambda v: self.surface.set_key_azimuth(float(v))),
            (0, 3, "light_elevation_slider", "light_elevation_val", "depth_3d_light_elevation",
             5, 90, 50, lambda v: f"{v}°", lambda v: self.surface.set_key_elevation(float(v))),
            (1, 0, "light_key_slider", "light_key_val", "depth_3d_light_key",
             0, 150, 75, lambda v: f"{v}%", lambda v: self.surface.set_key_intensity(v / 100.0)),
            (1, 3, "light_fill_slider", "light_fill_val", "depth_3d_light_fill",
             0, 100, 25, lambda v: f"{v}%", lambda v: self.surface.set_fill_intensity(v / 100.0)),
            (2, 0, "light_ambient_slider", "light_ambient_val", "depth_3d_light_ambient",
             0, 100, 35, lambda v: f"{v}%", lambda v: self.surface.set_ambient(v / 100.0)),
        ):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(init)
            slider.setMinimumWidth(56)
            val_lbl = QLabel(fmt_fn(init))
            val_lbl.setMinimumWidth(max(42, val_lbl.fontMetrics().horizontalAdvance("360°") + 8))
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            slider.sliderPressed.connect(lambda: self.surface.set_interactive(True))
            slider.sliderReleased.connect(lambda: self.surface.set_interactive(False))
            slider.valueChanged.connect(lambda v, lbl=val_lbl, f=fmt_fn, fn=setter: (lbl.setText(f(v)), fn(v)))
            setattr(self, s_attr, slider)
            setattr(self, v_attr, val_lbl)
            light_grid.addWidget(QLabel(trans.t(title_key)), row_idx, col_base)
            light_grid.addWidget(slider, row_idx, col_base + 1)
            light_grid.addWidget(val_lbl, row_idx, col_base + 2)
        self.btn_light_reset = make_button(
            trans.t("depth_3d_light_reset"), self._reset_lighting, object_name="secondaryButton", auto_default=False)
        light_grid.addWidget(self.btn_light_reset, 2, 3, 1, 3)
        for c in (1, 4):
            light_grid.setColumnStretch(c, 1)
        self.lighting_group.setVisible(False)
        surf_lay.addWidget(self.lighting_group)

        self.tabs.addTab(surf_page, trans.t("depth_tab_3d"))
        pvlay.addWidget(self.tabs, 1)
        self.lbl_map_state = _cfg_widget(QLabel(trans.t("depth_previous_map")), obj="mutedLabel", wrap=True)
        self.lbl_map_state.hide()
        pvlay.addWidget(self.lbl_map_state)
        self.legend = _GradientBar()
        pvlay.addWidget(self.legend)
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(pv)
        return scroll

    def _build_side_tabs(self):
        self._side_controls = QTabWidget()
        source_page, form = self._settings_form()
        appearance_page, appearance = self._settings_form()
        export_page = QScrollArea()
        export_page.setFrameShape(QFrame.Shape.NoFrame)
        export_page.setWidgetResizable(True)
        export_content = QWidget()
        export_lay = make_vbox(export_content, margins=10, spacing=10)
        export_page.setWidget(export_content)
        self._source_form = form

        self.source_combo = QComboBox()
        self.source_combo.addItem(trans.t("depth_source_current"), "current")
        self.source_combo.addItem(trans.t("depth_source_from_output"), "output")
        prefer_output = self._output_selected and (self._output_context is not None or len(self._current_images) < 2)
        self.source_combo.setCurrentIndex(1 if prefer_output else 0)
        self._source_mode = self.source_combo.currentData()
        self.lbl_source = _cfg_widget(QLabel(""), obj="mutedLabel", wrap=True)
        form.addRow(trans.t("depth_source_label"), self.source_combo)
        form.addRow(self.lbl_source)

        self.align_combo = QComboBox()
        self.align_combo.setEnabled(self._source_mode == "current")
        current_alignment = getattr(self.window_main, "current_alignment_method", lambda: "none")()
        alignment_steps(current_alignment)
        fill_alignment_combo(self.align_combo, self.window_main, include_current=current_alignment)
        self.align_combo.setCurrentIndex(self.align_combo.findData(current_alignment))
        self.registration_parameter_panel = AlgorithmParameterPanel(self)
        self.registration_parameter_panel.valuesChanged.connect(self._on_registration_parameter_changed)
        form.addRow(trans.t("group_registration"), self.align_combo)
        form.addRow(self.registration_parameter_panel)
        self._sync_registration_controls()

        self.method_combo = QComboBox()
        from ui.algorithm_combo import fill_fusion_combo
        fill_fusion_combo(self.method_combo, depth_algorithms(), window=self.window_main)
        self._apply_method_availability()
        self.method_combo.setCurrentIndex(max(0, self.method_combo.findData(self._current_window_method())))
        self.fusion_parameter_panel = AlgorithmParameterPanel(self)
        form.addRow(trans.t("depth_method"), self.method_combo)
        form.addRow(self.fusion_parameter_panel)
        self._sync_method_controls()

        self.map_combo = QComboBox()
        self._fill_colormaps()
        appearance.addRow(trans.t("depth_colormap"), self.map_combo)
        self.invert_chk = QCheckBox(trans.t("depth_invert"))
        scheme_row = make_hbox()
        scheme_row.addWidget(make_button(trans.t("depth_edit_custom"), self._edit_custom_scheme))
        scheme_row.addWidget(self.invert_chk)
        appearance.addRow(scheme_row)
        self.gamma_spin = StepperSpinBox(minimum=0.4, maximum=2.5, decimals=2, step=0.05, value=1.0)
        self.smooth_spin = _cfg_widget(
            StepperSpinBox(minimum=0, maximum=5, decimals=0, step=1), tip=trans.t("depth_smooth_hint"))
        appearance.addRow(trans.t("depth_gamma"), self.gamma_spin)
        appearance.addRow(trans.t("depth_smooth"), self.smooth_spin)

        self.overlay_chk = _cfg_widget(QCheckBox(trans.t("depth_overlay")), tip=trans.t("depth_overlay_hint"))
        self.opacity_spin = _cfg_widget(
            StepperSpinBox(minimum=0.05, maximum=1.0, decimals=2, step=0.05, value=0.55),
            acc=trans.t("depth_overlay"), acc_desc=trans.t("depth_overlay_hint"), tip=trans.t("depth_overlay_hint"),
        )
        self.opacity_spin.setVisible(False)
        self.overlay_chk.toggled.connect(self._sync_and_refresh)
        overlay_row = make_hbox()
        overlay_row.addWidget(self.overlay_chk)
        overlay_row.addWidget(self.opacity_spin)
        overlay_row.addStretch(1)
        appearance.addRow(overlay_row)

        self.physical_chk = _cfg_widget(QCheckBox(trans.t("depth_physical")), acc=trans.t("depth_physical"))
        appearance.addRow(self.physical_chk)
        self.physical_panel = QWidget()
        phys_form = QFormLayout(self.physical_panel)
        phys_form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        phys_form.setContentsMargins(18, 0, 0, 0)
        phys_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        phys_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.z_start = StepperSpinBox(minimum=-1e9, maximum=1e9, decimals=9, step=1)
        self.z_step = StepperSpinBox(minimum=0, maximum=1e9, decimals=9, step=1)
        self.z_unit, self.z_direction = QComboBox(), QComboBox()
        for unit, factor in (("µm", 1.0), ("nm", 0.001), ("mm", 1000.0)):
            self.z_unit.addItem(unit, factor)
        for text, sign in (("+Z", 1), ("−Z", -1)):
            self.z_direction.addItem(text, sign)
        for key, ctrl in (("depth_z_start", self.z_start), ("depth_z_step", self.z_step),
                          ("depth_z_unit", self.z_unit), ("depth_z_direction", self.z_direction)):
            if isinstance(ctrl, StepperSpinBox):
                ctrl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            ctrl.setAccessibleName(trans.t(key))
            phys_form.addRow(trans.t(key), ctrl)
        self.z_mapping = _cfg_widget(QCheckBox(trans.t("depth_z_mapping")),
                                     tip=trans.t("depth_axis_hint"), acc=trans.t("depth_z_mapping"))
        phys_form.addRow(self.z_mapping)
        self.measurement_x_spacing = StepperSpinBox(maximum=1e9, decimals=9, step=0.1)
        self.measurement_y_spacing = StepperSpinBox(maximum=1e9, decimals=9, step=0.1)
        for key, ctrl in (("x_spacing", self.measurement_x_spacing), ("y_spacing", self.measurement_y_spacing)):
            ctrl.setSpecialValueText(measurement_text("source_spacing"))
            _cfg_widget(ctrl, acc=measurement_text(key), tip=measurement_text("spacing_tip"),
                        policy=(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed))
            phys_form.addRow(measurement_text(key), ctrl)
            ctrl.valueChanged.connect(self._on_calibration_changed)
        appearance.addRow(self.physical_panel)

        self.mesh_size = _cfg_widget(StepperSpinBox(minimum=2, maximum=4096, decimals=0, step=20, value=600), max_w=120)
        self.texture_combo = _cfg_widget(QComboBox(), tip=trans.t("depth_texture_hint"), acc=trans.t("depth_texture"))
        self._fill_textures()
        appearance.addRow(trans.t("depth_texture"), self.texture_combo)
        self.lbl_texture_source = _cfg_widget(QLabel(trans.t("depth_no_map_yet")), obj="mutedLabel", wrap=True)
        appearance.addRow(self.lbl_texture_source)

        self.physical_chk.toggled.connect(self._sync_and_refresh)
        for ctrl in (self.z_start, self.z_step, self.z_unit, self.z_direction,
                     self.z_mapping, self.mesh_size, self.texture_combo):
            (getattr(ctrl, "currentIndexChanged", None) or getattr(ctrl, "valueChanged", None)
             or ctrl.toggled).connect(self._refresh_preview)
        for sig in (self.physical_chk.toggled, self.z_start.valueChanged, self.z_step.valueChanged,
                    self.z_unit.currentIndexChanged, self.z_direction.currentIndexChanged, self.z_mapping.toggled):
            sig.connect(self._on_calibration_changed)

        self._side_controls.addTab(source_page, trans.t("depth_source_label"))
        self._side_controls.addTab(appearance_page, trans.t("watermark_section_appearance"))
        self._side_controls.addTab(export_page, trans.t("depth_export_tab"))
        for combo in self._side_controls.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(3 if combo in (self.z_unit, self.z_direction) else 12)
        return export_lay

    def _build_footer(self, export_lay):
        theme_name = getattr(self.window_main, "ui_theme", None) or getattr(self.window_main, "theme_mode", None) or "light"
        for attr, title_key, tip_key, slot, icon_kind in (
            ("btn_save_color", "depth_save_color", None, lambda: self._save(colorized=True), "color"),
            ("btn_save_raw", "depth_save_raw", None, lambda: self._save(colorized=False), "raw"),
            ("btn_save_indices", "depth_save_indices", "depth_products_hint", lambda: self._export_product(False), "indices"),
            ("btn_save_render", "depth_save_render", "depth_products_hint", lambda: self._export_product(True), "render"),
            ("btn_save_contrast", "action_export_contrast_map", None, self._save_contrast_map, "contrast"),
            ("btn_save_physical", "depth_save_physical", None, self._save_physical, "physical"),
            ("btn_save_3d", "depth_export_3d", "depth_export_3d_hint", self._export_3d, "mesh3d"),
            ("btn_save_html_3d", "depth_3d_export_html", "depth_3d_export_html_hint", self._export_html_3d, "html3d"),
        ):
            btn = make_button(trans.t(title_key), slot, object_name="secondaryButton", auto_default=False,
                              tooltip=trans.t(tip_key) if tip_key else None)
            btn.setIcon(_make_depth_export_icon(icon_kind, theme_name))
            btn.setIconSize(QSize(16, 16))
            _cfg_widget(btn, min_h=34, policy=(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed))
            btn.setAccessibleName(btn.text())
            setattr(self, attr, btn)

        def _make_export_card(title_key, buttons, extra_row=None):
            card, lay = make_card("card", margins=(12, 10, 12, 12), spacing=6)
            lay.addWidget(_cfg_widget(QLabel(trans.t(title_key), card), obj="sectionLabel"))
            if extra_row is not None:
                lay.addLayout(extra_row)
            for b in buttons:
                lay.addWidget(b)
            export_lay.addWidget(card)
            return card

        self._export_maps_card = _make_export_card("depth_export_maps_group", (
            self.btn_save_color, self.btn_save_raw, self.btn_save_indices,
            self.btn_save_render, self.btn_save_contrast, self.btn_save_physical,
        ))
        mesh_row, mesh_lbl = labeled_row(trans.t("depth_mesh_size"), self.mesh_size, stretch=0)
        mesh_lbl.setBuddy(self.mesh_size)
        mesh_row.addStretch(1)
        self._export_mesh_card = _make_export_card(
            "depth_export_mesh_group", (self.btn_save_3d, self.btn_save_html_3d), extra_row=mesh_row)
        export_lay.addStretch(1)

        self.compute_btn = make_button(trans.t("depth_compute"), self._compute, object_name="primaryButton",
                                       tooltip=trans.t("depth_manual_compute_hint"))
        self.cancel_btn = make_button(trans.t("btn_cancel_compute"), self._cancel,
                                      object_name="secondaryButton", auto_default=False)
        self.btn_fullscreen = QPushButton()
        bind_fullscreen_button(self, self.btn_fullscreen, on_state_changed=self._on_window_state_changed)
        close_btn = make_button(trans.t("btn_close"), self.reject, object_name="secondaryButton", auto_default=False)
        footer_bar = make_hbox(margins=0, spacing=6)
        footer_bar.addWidget(self.btn_fullscreen)
        footer_bar.addStretch(1)
        for button in (close_btn, self.cancel_btn, self.compute_btn):
            footer_bar.addWidget(button)
        return footer_bar

    def _register_context_help(self):
        for topic, names in {
            "depth_source_method": ("source_combo", "align_combo", "registration_parameter_panel",
                                    "method_combo", "fusion_parameter_panel", "compute_btn"),
            "depth_postprocess": ("map_combo", "invert_chk", "gamma_spin", "smooth_spin", "physical_chk",
                                  "physical_panel", "texture_combo", "overlay_chk", "opacity_spin"),
            "depth_3d_surface": ("surface", "render_mode_combo", "relief_spin", "surface_smooth_slider",
                                 "surface_quality_combo", "detail_slider", "chk_surface_texture",
                                 "chk_surface_bbox", "btn_surface_bg", "btn_surface_reset"),
            "depth_3d_lighting": ("lighting_group", "btn_light_reset"),
            "depth_export": ("_export_maps_card", "_export_mesh_card", "mesh_size", "btn_save_3d",
                             "btn_save_color", "btn_save_raw", "btn_save_indices", "btn_save_render",
                             "btn_save_contrast", "btn_save_physical", "btn_export_anaglyph",
                             "btn_export_stereo_pair", "btn_export_turntable", "btn_export_html_3d", "btn_save_html_3d"),
            "widget_tip": ("btn_measure_profile", "btn_measure_step", "btn_measure_clear",
                           "btn_measure_csv", "measurement_x_spacing", "measurement_y_spacing"),
        }.items():
            for name in names:
                register_help_target(getattr(self, name, None), topic)

    @staticmethod
    def _settings_form():
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(10, 10, 10, 10)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(content)
        return scroll, form
