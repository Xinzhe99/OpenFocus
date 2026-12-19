"""Minimal studio application shell: icon-only 48px top bar, centered viewport mode switcher,
collapsible right inspector, unified bottom filmstrip and native OS title-bar theme sync.
"""
from __future__ import annotations

import math

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QLinearGradient, QPainter, QPen, QShortcut
from PyQt6.QtWidgets import QFrame, QLabel, QPushButton, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from locales import trans
from ui.studio_filmstrip import StudioFilmstrip
from ui.studio_widgets import (
    AnimatedSegmentedControl,
    apply_card_shadow,
    apply_native_titlebar_theme,
    draw_studio_icon,
    make_studio_icon,
    safe_theme,
)

_THEMES = ("light", "dark", "gray")
_MODE_SOURCE, _MODE_SPLIT, _MODE_RESULT, _MODE_COMPARE = 0, 1, 2, 3


def _is_deleted(obj) -> bool:
    return isinstance(obj, sip.simplewrapper) and sip.isdeleted(obj)


def _view_mode_labels() -> tuple[str, str, str, str]:
    if trans.current_lang == "zh":
        return ("源图", "并排", "结果", "对比")
    return ("Source", "Split", "Result", "Compare")


def _sidebar_tip() -> str:
    return "收起 / 展开右侧栏 (⌘\\)" if trans.current_lang == "zh" else "Toggle Inspector Sidebar (⌘\\)"


class BrandMark(QWidget):
    """Minimal aperture brand emblem rendered once in the studio header."""

    def __init__(self, size: int = 24, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size = size
        self.setFixedSize(size, size)

    def paintEvent(self, _event) -> None:
        from utils.design_tokens import palette

        t = palette(safe_theme(getattr(self.window(), "ui_theme", "light")))
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = QRectF(0.5, 0.5, self._size - 1.0, self._size - 1.0)
            grad = QLinearGradient(0, 0, self._size, self._size)
            grad.setColorAt(0.0, QColor(t["accentHover"]))
            grad.setColorAt(1.0, QColor(t["accentPressed"]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawRoundedRect(rect, self._size * 0.29, self._size * 0.29)
            c = self._size / 2.0
            fg = QColor(t["textOnAccent"])
            fg.setAlpha(240)
            painter.setPen(QPen(fg, max(1.35, self._size * 0.065),
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(c, c), self._size * 0.19, self._size * 0.19)
            for angle in (0, 120, 240):
                rad = math.radians(angle + 30)
                painter.drawLine(
                    QPointF(c + self._size * 0.19 * math.cos(rad), c + self._size * 0.19 * math.sin(rad)),
                    QPointF(c + self._size * 0.31 * math.cos(rad), c + self._size * 0.31 * math.sin(rad)),
                )
        finally:
            painter.end()


class WorkspaceHeader(QFrame):
    """Unified 48px studio top bar with pure icon actions, hover tooltips and centered viewport switcher."""

    commandRequested = pyqtSignal()
    actionTriggered = pyqtSignal(str)
    viewModeChanged = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("workspaceHeader")
        self.setFixedHeight(48)
        self._theme = "light"
        from ui._qt_builders import make_hbox

        layout = make_hbox(self, margins=(14, 0, 14, 0), spacing=6)

        self._brand_mark = BrandMark(24, self)
        layout.addWidget(self._brand_mark, 0, Qt.AlignmentFlag.AlignVCenter)
        title = QLabel("OpenFocus", self)
        title.setObjectName("workspaceBrandTitle")
        layout.addWidget(title, 0, Qt.AlignmentFlag.AlignVCenter)

        self._sep = QFrame(self)
        self._sep.setObjectName("headerDivider")
        self._sep.setFixedSize(1, 16)
        self._sep.hide()
        layout.addWidget(self._sep, 0, Qt.AlignmentFlag.AlignVCenter)

        self.subtitle = QLabel("", self)
        self.subtitle.setObjectName("workspaceSubtitle")
        self.subtitle.hide()
        layout.addWidget(self.subtitle, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addSpacing(6)
        self.btn_open = self._make_icon_btn("folder", trans.t("action_open_folder"), "open")
        self.btn_batch = self._make_icon_btn("batch", trans.t("action_batch_process"), "batch")
        layout.addWidget(self.btn_open, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.btn_batch, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        self.mode_switcher = AnimatedSegmentedControl(_view_mode_labels(), parent=self)
        self.mode_switcher.currentIndexChanged.connect(self.viewModeChanged.emit)
        layout.addWidget(self.mode_switcher, 0, Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        self.command_button = self._make_icon_btn("search", f"{trans.t('action_find_command')} (⌘K)", "command")
        self.command_button.clicked.disconnect()
        self.command_button.clicked.connect(self.commandRequested.emit)
        self.btn_tour = self._make_icon_btn("compass", trans.t("menu_guided_tour"), "tour")
        self.btn_theme = self._make_icon_btn("moon", trans.t("menu_appearance"), "theme")
        self.btn_settings = self._make_icon_btn("settings", trans.t("settings_title"), "settings")

        self.btn_sidebar = self._make_icon_btn("sidebar", _sidebar_tip(), "toggle_sidebar", checkable=True)
        self.btn_sidebar.setChecked(True)

        for w in (self.command_button, self.btn_tour, self.btn_theme, self.btn_settings):
            layout.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addSpacing(4)
        layout.addWidget(self.btn_sidebar, 0, Qt.AlignmentFlag.AlignVCenter)

        self.apply_theme("light")

    def _make_icon_btn(self, kind: str, tooltip: str, action: str, *, checkable: bool = False) -> QToolButton:
        btn = QToolButton(self)
        btn.setObjectName("headerIconButton")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCheckable(checkable)
        btn.setFixedSize(32, 32)
        btn.setIconSize(QSize(17, 17))
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        btn.setToolTip(tooltip)
        btn.setAccessibleName(tooltip)
        btn.setProperty("iconKind", kind)
        btn.clicked.connect(lambda _checked=False, act=action: self.actionTriggered.emit(act))
        return btn

    def apply_theme(self, theme: str) -> None:
        from utils.design_tokens import palette

        resolved = safe_theme(theme)
        self._theme = resolved
        t = palette(resolved)
        theme_icon = {"light": "moon", "dark": "contrast", "gray": "sun"}[resolved]
        self.btn_theme.setProperty("iconKind", theme_icon)
        for btn in (self.btn_open, self.btn_batch, self.command_button, self.btn_tour, self.btn_theme, self.btn_settings, self.btn_sidebar):
            kind = str(btn.property("iconKind") or "settings")
            col = t["accent"] if (btn is self.btn_sidebar and btn.isChecked()) else t["textMuted"]
            btn.setIcon(make_studio_icon(kind, col, 17, disabled_color=t["textFaint"]))
        self.mode_switcher.apply_theme(resolved)
        self._brand_mark.update()

    def set_subtitle(self, text: str) -> None:
        clean = (text or "").strip()
        self.subtitle.setText(clean)
        has_text = bool(clean)
        self._sep.setVisible(has_text)
        self.subtitle.setVisible(has_text)

    def retranslate(self) -> None:
        self.btn_open.setToolTip(trans.t("action_open_folder"))
        self.btn_batch.setToolTip(trans.t("action_batch_process"))
        self.command_button.setToolTip(f"{trans.t('action_find_command')} (⌘K)")
        self.btn_tour.setToolTip(trans.t("menu_guided_tour"))
        self.btn_theme.setToolTip(trans.t("menu_appearance"))
        self.btn_settings.setToolTip(trans.t("settings_title"))
        self.btn_sidebar.setToolTip(_sidebar_tip())
        self.mode_switcher.set_labels(_view_mode_labels())


class _HeroIconTile(QWidget):
    """Soft elevated studio tile with the stacked-frames emblem."""

    def paintEvent(self, _event) -> None:
        from utils.design_tokens import palette

        t = palette(safe_theme(getattr(self.window(), "ui_theme", "light")))
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            grad = QLinearGradient(0, 0, self.width(), self.height())
            grad.setColorAt(0.0, QColor(t["accentSoft"]))
            grad.setColorAt(1.0, QColor(t["surfaceSunken"]))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(grad)
            painter.drawRoundedRect(QRectF(0.0, 0.0, self.width(), self.height()), 16, 16)
            draw_studio_icon(painter, "stack", self.width() / 2.0, self.height() / 2.0, QColor(t["accent"]), stroke=1.7)
        finally:
            painter.end()


class EmptyStateHero(QWidget):
    """Spacious minimal welcome stage over an empty source canvas."""

    def __init__(self, window, parent: QWidget) -> None:
        super().__init__(parent)
        self._window = window
        self.setObjectName("emptyStateHero")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAcceptDrops(True)
        parent.installEventFilter(self)
        self._card_shadow = None
        self._build()

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 32, 32, 32)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        card = QFrame(self)
        card.setObjectName("heroCard")
        card.setMaximumWidth(460)
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._card = card
        self._card_shadow = apply_card_shadow(card, "light", blur=34, y_offset=10)

        body = QVBoxLayout(card)
        body.setContentsMargins(36, 34, 36, 30)
        body.setSpacing(10)
        body.setAlignment(Qt.AlignmentFlag.AlignHCenter)

        icon_host = _HeroIconTile(card)
        icon_host.setObjectName("heroIconTile")
        icon_host.setFixedSize(56, 56)
        self.icon_host = icon_host
        body.addWidget(icon_host, 0, Qt.AlignmentFlag.AlignHCenter)
        body.addSpacing(4)

        lines = [ln.strip() for ln in trans.t("drag_hint").splitlines() if ln.strip()]
        self.title = QLabel(lines[0] if lines else "", card)
        self.title.setObjectName("heroTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)
        body.addWidget(self.title)

        self.hint = QLabel(" ".join(lines[1:]), card)
        self.hint.setObjectName("heroHint")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setWordWrap(True)
        body.addWidget(self.hint)
        body.addSpacing(10)

        buttons = QWidget(card)
        from ui._qt_builders import make_hbox
        row = make_hbox(buttons, margins=0, spacing=10)
        row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.btn_open = QPushButton(f" {trans.t('action_open_folder')}", buttons)
        self.btn_open.setObjectName("primaryButton")
        self.btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open.setFixedHeight(38)
        self.btn_open.setMinimumWidth(140)
        self.btn_open.setIconSize(QSize(16, 16))
        self.btn_open.clicked.connect(lambda: self._window.open_folder_dialog())
        self.btn_demo = QPushButton(f" {trans.t('btn_load_demo')}", buttons)
        self.btn_demo.setObjectName("secondaryButton")
        self.btn_demo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_demo.setFixedHeight(38)
        self.btn_demo.setMinimumWidth(146)
        self.btn_demo.setIconSize(QSize(16, 16))
        self.btn_demo.clicked.connect(lambda: self._window.load_demo_stack())
        row.addWidget(self.btn_open)
        row.addWidget(self.btn_demo)
        body.addWidget(buttons)

        self.btn_tour = QPushButton(trans.t("btn_start_guided_tour"), card)
        self.btn_tour.setObjectName("heroTourLink")
        self.btn_tour.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tour.setFlat(True)
        self.btn_tour.clicked.connect(lambda: self._window.start_guided_tour(load_demo_if_empty=True))
        body.addWidget(self.btn_tour, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addWidget(card)
        self.apply_theme("light")

    def apply_theme(self, theme: str) -> None:
        from utils.design_tokens import palette

        resolved = safe_theme(theme)
        t = palette(resolved)
        self.btn_open.setIcon(make_studio_icon("folder", t["textOnAccent"], 16))
        self.btn_demo.setIcon(make_studio_icon("sparkles", t["accent"], 16))
        if self._card_shadow is not None:
            self._card_shadow.setColor(QColor(15, 23, 42, 24) if resolved == "light" else QColor(0, 0, 0, 120))
        self.update()
        self.icon_host.update()

    def retranslate(self) -> None:
        lines = [ln.strip() for ln in trans.t("drag_hint").splitlines() if ln.strip()]
        self.title.setText(lines[0] if lines else "")
        self.hint.setText(" ".join(lines[1:]))
        self.btn_open.setText(f" {trans.t('action_open_folder')}")
        self.btn_demo.setText(f" {trans.t('btn_load_demo')}")
        self.btn_tour.setText(trans.t("btn_start_guided_tour"))

    def paintEvent(self, event) -> None:
        from utils.design_tokens import palette

        t = palette(safe_theme(getattr(self._window, "ui_theme", "light")))
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor(t["canvas"]))
        finally:
            painter.end()
        super().paintEvent(event)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self.setGeometry(watched.rect())
        return super().eventFilter(watched, event)

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        self._window.dragEnterEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        self._window.dropEvent(event)


def _cycle_theme(window) -> None:
    current = safe_theme(getattr(window, "ui_theme", "light"))
    nxt = _THEMES[(_THEMES.index(current) + 1) % len(_THEMES)]
    action = getattr(window, "ui_objs", {}).get(f"theme_{nxt}")
    if action is not None:
        action.trigger()
    elif hasattr(window, "set_theme"):
        window.set_theme(nxt)


def toggle_right_sidebar(window, visible: bool | None = None) -> None:
    """Collapse or expand the right inspector sidebar so the canvas can take 100% width."""
    if window is None or _is_deleted(window):
        return
    rpc = getattr(window, "right_panel_components", None)
    panel = getattr(rpc, "widget", None) if rpc is not None else None
    if panel is None or _is_deleted(panel):
        return
    target = (not panel.isVisible()) if visible is None else bool(visible)
    splitter = getattr(window, "main_splitter", None)
    if not target and splitter is not None and not _is_deleted(splitter):
        sizes = splitter.sizes()
        if len(sizes) >= 2 and sizes[1] > 0:
            window._saved_sidebar_width = sizes[1]
    panel.setVisible(target)
    if target and splitter is not None and not _is_deleted(splitter):
        total = sum(splitter.sizes()) or splitter.width()
        w = min(max(316, getattr(window, "_saved_sidebar_width", 336)), max(316, total // 2))
        splitter.setSizes([max(200, total - w), w])
    header = getattr(window, "_workspace_header", None)
    if header is not None and not _is_deleted(header):
        header.btn_sidebar.blockSignals(True)
        header.btn_sidebar.setChecked(target)
        header.btn_sidebar.blockSignals(False)
        header.apply_theme(safe_theme(getattr(window, "ui_theme", "light")))


def _run_header_action(window, action: str) -> None:
    handlers = {
        "open": window.open_folder_dialog,
        "batch": window.show_batch_processing_dialog,
        "tour": lambda: window.start_guided_tour(load_demo_if_empty=True),
        "theme": lambda: _cycle_theme(window),
        "settings": window.show_advanced_settings_dialog,
        "toggle_sidebar": lambda: toggle_right_sidebar(window),
    }
    if (handler := handlers.get(action)) is not None:
        handler()


def set_viewport_mode(window, mode: int, *, animate: bool = True) -> None:
    """Switch the primary canvas stage between Source, 50/50 Split, Result and Wipe Compare."""
    if window is None or _is_deleted(window):
        return
    panels = getattr(window, "_panel_widgets", None)
    splitter = getattr(window, "view_splitter", None)
    btn_wipe = getattr(window, "btn_wipe", None)
    header: WorkspaceHeader | None = getattr(window, "_workspace_header", None)
    if not panels or len(panels) < 2 or splitter is None or _is_deleted(splitter):
        return
    src_w, res_w = panels[0], panels[1]
    window._studio_view_mode = mode
    if header is not None and not _is_deleted(header):
        header.mode_switcher.set_current_index(mode, animate=animate, emit=False)

    if mode == _MODE_COMPARE:
        src_w.hide()
        res_w.show()
        if btn_wipe is not None and not btn_wipe.isChecked():
            btn_wipe.setChecked(True)
    else:
        if btn_wipe is not None and btn_wipe.isChecked():
            btn_wipe.setChecked(False)
        if mode == _MODE_SOURCE:
            src_w.show()
            res_w.hide()
        elif mode == _MODE_RESULT:
            src_w.hide()
            res_w.show()
        else:
            src_w.show()
            res_w.show()
            total = max(400, sum(splitter.sizes()) or splitter.width())
            half = total // 2
            splitter.setSizes([half, total - half])


def sync_chrome_state(window) -> None:
    """Keep header mode availability, output auto-focus, filmstrip and inspector badges in sync."""
    if window is None or _is_deleted(window):
        return
    header: WorkspaceHeader | None = getattr(window, "_workspace_header", None)
    if header is None or _is_deleted(header):
        return
    file_list = getattr(window, "file_list", None)
    output_list = getattr(window, "output_list", None)
    src_count = file_list.count() if file_list is not None and not _is_deleted(file_list) else len(getattr(window, "raw_images", ()))
    out_count = output_list.count() if output_list is not None and not _is_deleted(output_list) else len(getattr(window, "stack_images", ()))

    btn_wipe = getattr(window, "btn_wipe", None)
    was_wipe = getattr(window, "_studio_was_wipe", False)
    is_wipe = bool(btn_wipe.isChecked()) if btn_wipe is not None else False
    window._studio_was_wipe = is_wipe
    if is_wipe:
        header.mode_switcher.set_current_index(_MODE_COMPARE, animate=False, emit=False)
    elif was_wipe:
        header.mode_switcher.set_current_index(_MODE_SPLIT, animate=False, emit=False)
        window._studio_view_mode = _MODE_SPLIT
    else:
        prev_out = getattr(window, "_studio_last_out_count", 0)
        if out_count > 0 and prev_out == 0 and getattr(window, "_studio_view_mode", _MODE_SOURCE) == _MODE_SOURCE:
            set_viewport_mode(window, _MODE_SPLIT, animate=False)
    window._studio_last_out_count = out_count

    rpc = getattr(window, "right_panel_components", None)
    if rpc is not None and hasattr(rpc, "update_tab_counts"):
        rpc.update_tab_counts(src_count, out_count)


def _bind_chrome_signals(window) -> None:
    if window is None or _is_deleted(window) or getattr(window, "_chrome_signals_bound", False):
        return
    window._chrome_signals_bound = True
    sync = lambda *_args: sync_chrome_state(window)

    if (filmstrip := getattr(window, "_studio_filmstrip", None)) is not None and not _is_deleted(filmstrip):
        filmstrip.attach_workspace_controls(window)
        if (fl := getattr(window, "file_list", None)) is not None:
            filmstrip.bind_source_list(fl)

    for owner, sig_name in (
        (window, "source_revision_changed"),
        (getattr(window, "btn_wipe", None), "toggled"),
    ):
        sig = getattr(owner, sig_name, None)
        if sig is not None:
            sig.connect(sync)

    rm = getattr(window, "render_manager", None)
    if rm is not None and hasattr(rm, "signals") and hasattr(rm.signals, "render_finished"):
        rm.signals.render_finished.connect(
            lambda produced: set_viewport_mode(window, _MODE_RESULT, animate=True) if produced else None
        )

    for lst in (getattr(window, "file_list", None), getattr(window, "output_list", None)):
        if lst is not None and not _is_deleted(lst):
            model = lst.model()
            for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset):
                sig.connect(sync)

    sc = QShortcut(QKeySequence("Ctrl+\\"), window)
    sc.setContext(Qt.ShortcutContext.WindowShortcut)
    sc.activated.connect(lambda: toggle_right_sidebar(window))
    window._sidebar_shortcut = sc

    trans.languageChanged.connect(lambda: _retranslate_chrome(window))
    set_viewport_mode(window, _MODE_SOURCE, animate=False)
    sync_chrome_theme(window, safe_theme(getattr(window, "ui_theme", "light")))
    sync_chrome_state(window)


def _retranslate_chrome(window) -> None:
    if window is None or _is_deleted(window):
        return
    if (header := getattr(window, "_workspace_header", None)) is not None and not _is_deleted(header):
        header.retranslate()
    if (hero := getattr(window, "_source_hero", None)) is not None and not _is_deleted(hero):
        hero.retranslate()
    if (filmstrip := getattr(window, "_studio_filmstrip", None)) is not None and not _is_deleted(filmstrip):
        filmstrip.retranslate()
    rpc = getattr(window, "right_panel_components", None)
    if rpc is not None and hasattr(rpc, "retranslate_studio"):
        rpc.retranslate_studio()


def install_workspace_shell(window, main_container):
    """Install the clean 48px studio top bar and return the primary content vbox."""
    from ui._qt_builders import make_vbox

    main_layout = make_vbox(main_container, margins=0, spacing=0)
    header = WorkspaceHeader(main_container)
    header.commandRequested.connect(lambda: _trigger_command_palette(window))
    header.actionTriggered.connect(lambda act: _run_header_action(window, act))
    header.viewModeChanged.connect(lambda mode: set_viewport_mode(window, mode, animate=True))
    main_layout.addWidget(header)
    window._workspace_header = header
    QTimer.singleShot(0, lambda: _bind_chrome_signals(window))
    return main_layout


def install_source_hero(window, label) -> None:
    hero = EmptyStateHero(window, label)
    label.displayPixmapChanged.connect(lambda has: hero.setVisible(not has))
    hero.setGeometry(label.rect())
    hero.setVisible(not label._has_pixmap())
    window._source_hero = hero


def prepare_source_canvas(window, label) -> None:
    label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    install_source_hero(window, label)


def _trigger_command_palette(window) -> None:
    action = getattr(window, "ui_objs", {}).get("action_find_command")
    if action is not None:
        action.trigger()


def build_layouts(window, main_container, image_display_container):
    """Build the studio header shell plus padded canvas column with unified bottom filmstrip."""
    from ui._qt_builders import make_vbox

    main_layout = install_workspace_shell(window, main_container)
    outer_canvas = make_vbox(image_display_container, margins=(12, 12, 10, 12), spacing=10)
    stage = QWidget(image_display_container)
    stage_layout = make_vbox(stage, margins=0, spacing=0)
    outer_canvas.addWidget(stage, 1)

    filmstrip = StudioFilmstrip(image_display_container)
    outer_canvas.addWidget(filmstrip, 0)
    window._studio_filmstrip = filmstrip
    return main_layout, stage_layout


def sync_chrome_theme(window, theme: str) -> None:
    resolved = safe_theme(theme)
    apply_native_titlebar_theme(window, dark=(resolved != "light"))
    if (header := getattr(window, "_workspace_header", None)) is not None and not _is_deleted(header):
        header.apply_theme(resolved)
    if (hero := getattr(window, "_source_hero", None)) is not None and not _is_deleted(hero):
        hero.apply_theme(resolved)
    if (filmstrip := getattr(window, "_studio_filmstrip", None)) is not None and not _is_deleted(filmstrip):
        filmstrip.apply_theme(resolved)
    rpc = getattr(window, "right_panel_components", None)
    if rpc is not None and hasattr(rpc, "apply_studio_theme"):
        rpc.apply_studio_theme(resolved)
    sync_chrome_state(window)


def set_header_subtitle(window, text: str) -> None:
    if (header := getattr(window, "_workspace_header", None)) is not None and not _is_deleted(header):
        header.set_subtitle(text)
    sync_chrome_state(window)
