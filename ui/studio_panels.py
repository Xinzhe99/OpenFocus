"""Studio panel helpers: visual output gallery cards, source empty state and modern settings sidebar."""
from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QSize, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QStackedWidget,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from locales import trans
from ui._qt_builders import make_card, make_hbox, make_vbox
from ui.studio_widgets import apply_native_titlebar_theme, make_studio_icon, resolve_widget_theme, safe_theme
from utils.design_tokens import palette


def _is_deleted(obj) -> bool:
    return isinstance(obj, sip.simplewrapper) and sip.isdeleted(obj)


class _EmptyListPlaceholder(QFrame):
    """Centered minimal empty-state card inside the inspector frames/outputs tabs."""

    def __init__(self, icon_kind: str, title_zh: str, title_en: str, hint_zh: str, hint_en: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("inspectorEmptyCard")
        self._icon_kind = icon_kind
        self._texts = (title_zh, title_en, hint_zh, hint_en)
        layout = make_vbox(self, margins=(20, 28, 20, 28), spacing=8)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._icon_lbl = QLabel(self)
        self._icon_lbl.setObjectName("inspectorEmptyIcon")
        self._icon_lbl.setFixedSize(44, 44)
        self._icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._icon_lbl, 0, Qt.AlignmentFlag.AlignHCenter)

        self._title = QLabel(self)
        self._title.setObjectName("inspectorEmptyTitle")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setWordWrap(True)
        layout.addWidget(self._title)

        self._hint = QLabel(self)
        self._hint.setObjectName("inspectorEmptyHint")
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)
        self.retranslate()
        self.apply_theme("light")

    def retranslate(self) -> None:
        zh = trans.current_lang == "zh"
        self._title.setText(self._texts[0] if zh else self._texts[1])
        self._hint.setText(self._texts[2] if zh else self._texts[3])

    def apply_theme(self, theme: str) -> None:
        t = palette(safe_theme(theme))
        pix = make_studio_icon(self._icon_kind, t["accent"], 22).pixmap(22, 22)
        self._icon_lbl.setPixmap(pix)


class OutputGallerySection(QWidget):
    """Visual card-based outputs panel with icon action bar and clean empty state."""

    def __init__(self, output_list: QListWidget, header_label: QLabel, window=None, parent=None) -> None:
        super().__init__(parent)
        self._window = window
        self._list = output_list
        self._theme = "light"

        layout = make_vbox(self, margins=(12, 8, 12, 8), spacing=8)
        header_row = make_hbox(margins=0, spacing=4)
        header_label.setObjectName("sectionHeader")
        header_row.addWidget(header_label, 1)

        self._actions: list[tuple[QToolButton, str, str]] = []
        action_specs = (
            ("compare", "btn_wipe", lambda: getattr(self._window, "btn_wipe", None) and self._window.btn_wipe.toggle()),
            ("brush", "menu_retouch", lambda: callable(fn := getattr(self._window, "show_retouch_dialog", None)) and fn()),
            ("depth", "menu_depth_map", lambda: callable(fn := getattr(self._window, "show_depth_map_dialog", None)) and fn()),
            ("export", "action_save_result", lambda: callable(fn := getattr(self._window, "save_result", None)) and fn()),
        )
        for kind, tip_key, cb in action_specs:
            btn = QToolButton(self)
            btn.setObjectName("galleryActionButton")
            btn.setFixedSize(28, 28)
            btn.setIconSize(QSize(15, 15))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(trans.t(tip_key))
            btn.setAccessibleName(trans.t(tip_key))
            btn.clicked.connect(lambda _checked=False, fn=cb: fn())
            header_row.addWidget(btn)
            self._actions.append((btn, kind, tip_key))
        layout.addLayout(header_row)

        output_list.setIconSize(QSize(60, 44))
        output_list.setSpacing(4)
        output_list.setMinimumHeight(56)
        output_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        output_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        output_list.setObjectName("outputList")
        output_list.setFrameShape(QFrame.Shape.NoFrame)
        output_list.setToolTip(trans.t("output_list_interaction_hint"))

        self._stack = QStackedWidget(self)
        self._empty = _EmptyListPlaceholder(
            "image",
            "暂无渲染结果", "No Rendered Outputs Yet",
            "点击下方「开始渲染」生成全景深作品", "Click Render below to build a stacked result",
            self._stack,
        )
        card, card_layout = make_card("listCard", margins=4, spacing=0)
        card_layout.addWidget(output_list)
        self._stack.addWidget(self._empty)
        self._stack.addWidget(card)
        layout.addWidget(self._stack, 1)

        model = output_list.model()
        for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset):
            sig.connect(self.sync_state)
        self.apply_theme("light")
        self.sync_state()

    def sync_state(self) -> None:
        if _is_deleted(self) or _is_deleted(self._list):
            return
        has_items = self._list.count() > 0
        self._stack.setCurrentIndex(1 if has_items else 0)
        for btn, _kind, _key in self._actions:
            btn.setEnabled(has_items)

    def apply_theme(self, theme: str) -> None:
        self._theme = safe_theme(theme)
        t = palette(self._theme)
        self._empty.apply_theme(self._theme)
        for btn, kind, _key in self._actions:
            btn.setIcon(make_studio_icon(kind, t["textMuted"], 15, disabled_color=t["textFaint"]))

    def retranslate(self) -> None:
        self._empty.retranslate()
        for btn, _kind, tip_key in self._actions:
            tip = trans.t(tip_key)
            btn.setToolTip(tip)
            btn.setAccessibleName(tip)


class SourceFramesSection(QWidget):
    """Source frames list section with clean empty placeholder."""

    def __init__(self, file_list: QListWidget, header_label: QLabel, parent=None) -> None:
        super().__init__(parent)
        self._list = file_list
        layout = make_vbox(self, margins=(12, 8, 12, 8), spacing=6)
        header_label.setObjectName("sectionHeader")
        header_label.setToolTip(trans.t("source_list_interaction_hint"))
        layout.addWidget(header_label)

        file_list.setIconSize(QSize(44, 34))
        file_list.setMinimumHeight(48)
        file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        file_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        file_list.setObjectName("sourceList")
        file_list.setFrameShape(QFrame.Shape.NoFrame)
        file_list.setToolTip(trans.t("source_list_interaction_hint"))

        self._stack = QStackedWidget(self)
        self._empty = _EmptyListPlaceholder(
            "folder",
            "尚未导入源图像", "No Source Frames",
            "拖入图像文件夹或点击顶栏打开按钮导入", "Drop a folder or use the top bar to open a stack",
            self._stack,
        )
        card, card_layout = make_card("listCard", margins=2, spacing=0)
        card_layout.addWidget(file_list)
        self._stack.addWidget(self._empty)
        self._stack.addWidget(card)
        layout.addWidget(self._stack, 1)

        model = file_list.model()
        for sig in (model.rowsInserted, model.rowsRemoved, model.modelReset):
            sig.connect(self.sync_state)
        self.sync_state()

    def sync_state(self) -> None:
        if not _is_deleted(self) and not _is_deleted(self._list):
            self._stack.setCurrentIndex(1 if self._list.count() > 0 else 0)

    def apply_theme(self, theme: str) -> None:
        self._empty.apply_theme(safe_theme(theme))

    def retranslate(self) -> None:
        self._empty.retranslate()


class _SettingsSidebarSync(QObject):
    """Keep the modern left sidebar list synchronized with AdvancedSettingsDialog.tabs."""

    _ICON_MAP = ("sliders", "layers", "target", "rocket", "image", "code")

    def __init__(self, dialog: QWidget, tabs: QTabWidget, sidebar: QListWidget) -> None:
        super().__init__(dialog)
        self._dialog = dialog
        self._tabs = tabs
        self._sidebar = sidebar
        self._syncing = False
        sidebar.currentRowChanged.connect(self._on_sidebar_row)
        tabs.currentChanged.connect(self._on_tab_changed)
        dialog.installEventFilter(self)
        self.rebuild()

    def _icon_for(self, index: int, title: str) -> str:
        low = title.lower()
        if "fusion" in low or "融合" in title:
            return "layers"
        if "reg" in low or "align" in low or "配准" in title:
            return "target"
        if "start" in low or "update" in low or "启动" in title or "更新" in title:
            return "rocket"
        if "gallery" in low or "社区" in title or "画廊" in title:
            return "image"
        if "dev" in low or "开发" in title:
            return "code"
        return self._ICON_MAP[index % len(self._ICON_MAP)]

    def rebuild(self) -> None:
        if _is_deleted(self._tabs) or _is_deleted(self._sidebar):
            return
        theme = resolve_widget_theme(self._dialog)
        t = palette(theme)
        self._syncing = True
        try:
            self._sidebar.clear()
            for i in range(self._tabs.count()):
                title = self._tabs.tabText(i)
                item = QListWidgetItem(title)
                item.setIcon(make_studio_icon(self._icon_for(i, title), t["textMuted"], 16))
                item.setHidden(not self._tabs.isTabVisible(i))
                self._sidebar.addItem(item)
            cur = self._tabs.currentIndex()
            if 0 <= cur < self._sidebar.count():
                self._sidebar.setCurrentRow(cur)
        finally:
            self._syncing = False

    def sync_visibility(self) -> None:
        if _is_deleted(self._tabs) or _is_deleted(self._sidebar):
            return
        if self._sidebar.count() != self._tabs.count():
            self.rebuild()
            return
        for i in range(self._tabs.count()):
            if (item := self._sidebar.item(i)) is not None:
                item.setHidden(not self._tabs.isTabVisible(i))
                item.setText(self._tabs.tabText(i))

    def _on_sidebar_row(self, row: int) -> None:
        if not self._syncing and 0 <= row < self._tabs.count() and self._tabs.currentIndex() != row:
            self._syncing = True
            try:
                self._tabs.setCurrentIndex(row)
            finally:
                self._syncing = False

    def _on_tab_changed(self, idx: int) -> None:
        if not self._syncing and 0 <= idx < self._sidebar.count() and self._sidebar.currentRow() != idx:
            self._syncing = True
            try:
                self._sidebar.setCurrentRow(idx)
            finally:
                self._syncing = False

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        dialog = getattr(self, "_dialog", None)
        if dialog is not None and not _is_deleted(dialog) and watched is dialog and event.type() == QEvent.Type.Show:
            theme = resolve_widget_theme(dialog)
            apply_native_titlebar_theme(dialog, dark=(theme != "light"))
            QTimer.singleShot(0, self.sync_visibility)
        return False


def make_settings_section_card(parent_layout, title=None):
    """Build a borderless rounded settings group card with an aligned QFormLayout."""
    from PyQt6.QtWidgets import QFormLayout

    card = QFrame(objectName="settingsGroupCard")
    card_layout = make_vbox(card, margins=(14, 12, 14, 12), spacing=8)
    head = None
    if title:
        head = QLabel(title, objectName="settingsSection")
        card_layout.addWidget(head)
    form = QFormLayout()
    form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
    form.setHorizontalSpacing(16)
    form.setVerticalSpacing(8)
    card_layout.addLayout(form)
    parent_layout.addWidget(card)
    card._settings_filter_card = (form, head)
    return form


def install_settings_sidebar(dialog: QWidget, root_layout: QVBoxLayout, tabs: QTabWidget) -> QListWidget:
    """Replace the legacy top tab bar in AdvancedSettingsDialog with a modern sidebar rail."""
    idx = root_layout.indexOf(tabs)
    if idx >= 0:
        root_layout.removeWidget(tabs)
    tabs.tabBar().hide()
    tabs.setDocumentMode(True)
    tabs.setObjectName("settingsContentTabs")

    body = QWidget(dialog)
    row = QHBoxLayout(body)
    row.setContentsMargins(0, 6, 0, 6)
    row.setSpacing(12)

    sidebar = QListWidget(body)
    sidebar.setObjectName("settingsSidebar")
    sidebar.setFixedWidth(186)
    sidebar.setIconSize(QSize(16, 16))
    sidebar.setSpacing(3)
    sidebar.setFrameShape(QFrame.Shape.NoFrame)
    sidebar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sidebar.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    row.addWidget(sidebar, 0)
    row.addWidget(tabs, 1)
    if idx >= 0:
        root_layout.insertWidget(idx, body, 1)
    else:
        root_layout.addWidget(body, 1)

    sync = _SettingsSidebarSync(dialog, tabs, sidebar)
    dialog._settings_sidebar = sidebar
    dialog._settings_sidebar_sync = sync
    if (screen := dialog.screen()) is not None:
        dialog.resize(min(880, screen.availableGeometry().width() - 24), 560)
    if (search := getattr(dialog, "settings_search", None)) is not None:
        search.textChanged.connect(lambda *_: sync.sync_visibility())
    return sidebar
