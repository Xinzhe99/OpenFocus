import os
import sys
from typing import Optional

from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QApplication, QDialogButtonBox, QLabel, QMessageBox, QStyle
from PyQt6.QtGui import QPixmap, QImage


def size_dialog_to_content(dialog, scroll, preferred_width=0):
    """Fit a dialog's scrollable content and fixed controls to its screen."""
    content, layout = scroll.widget(), dialog.layout()
    content.ensurePolished()
    dialog.ensurePolished()
    content.layout().activate()
    layout.activate()
    hint = content.sizeHint().expandedTo(content.minimumSizeHint())
    scroll_hint, dialog_hint = scroll.sizeHint(), dialog.sizeHint()
    extra_w = max(0, dialog_hint.width() - scroll_hint.width())
    extra_h = max(0, dialog_hint.height() - scroll_hint.height())
    screen = dialog.screen() or QApplication.primaryScreen()
    if screen is None:
        dialog.resize(max(preferred_width, hint.width() + extra_w), hint.height() + extra_h)
        return
    available, style = screen.availableGeometry(), dialog.style()
    frame = style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, dialog)
    title = style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, dialog)
    max_w = max(1, available.width() - 2 * frame)
    max_h = max(1, available.height() - title - 2 * frame)
    width = min(max_w, max(preferred_width, hint.width() + extra_w))
    content_layout = content.layout()
    height = hint.height()
    if content_layout.hasHeightForWidth():
        height = max(height, content_layout.totalHeightForWidth(max(1, width - extra_w)))
    dialog.resize(width, min(max_h, height + extra_h))


def make_folder_path_editable(dialog) -> None:
    """Add a portable address bar; Enter navigates and never accepts a pick."""
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QKeySequence, QShortcut
    from PyQt6.QtWidgets import QFileDialog, QLineEdit, QSplitter, QVBoxLayout
    from locales import trans

    if getattr(dialog, "_folder_path_edit", None) is not None:
        return

    class _DirectoryPathEdit(QLineEdit):
        def keyPressEvent(self, event):
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.navigate()
                event.accept()
                return
            super().keyPressEvent(event)

        def navigate(self):
            from utils.file_dialogs import expand_dialog_path
            target = expand_dialog_path(self.text(), dialog.directory().absolutePath())
            if target and os.path.isdir(target):
                dialog.setDirectory(target)
                self.setText(dialog.directory().absolutePath())
                self.setToolTip("")
            elif (target and dialog.fileMode() != QFileDialog.FileMode.Directory
                  and os.path.isdir(os.path.dirname(target))
                  and (os.path.isfile(target) or dialog.acceptMode() == QFileDialog.AcceptMode.AcceptSave)):
                dialog.setDirectory(os.path.dirname(target))
                dialog.selectFile(os.path.basename(target))
                self.setText(target)
                self.setToolTip("")
            else:
                self.setToolTip(trans.t("batch_path_invalid"))

    path_edit = _DirectoryPathEdit(dialog)
    dialog._folder_path_edit = path_edit
    path_edit.setObjectName("folderPathEdit")
    path_edit.setAccessibleName(trans.t("batch_pick_path_hint"))
    path_edit.setPlaceholderText(trans.t("batch_pick_path_hint") + " · Ctrl+L")
    path_edit.setClearButtonEnabled(True)
    path_edit.setText(dialog.directory().absolutePath())

    def entered(directory):
        path_edit.setText(directory)
        path_edit.setToolTip("")
        if dialog.fileMode() == QFileDialog.FileMode.Directory:
            if (filename := dialog.findChild(QLineEdit, "fileNameEdit")) is not None:
                filename.clear()

    dialog.directoryEntered.connect(entered)

    def focus_address():
        path_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        path_edit.selectAll()

    for sequence in ("Ctrl+L", "Meta+L") if sys.platform == "darwin" else ("Ctrl+L",):
        shortcut = QShortcut(QKeySequence(sequence), dialog)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(focus_address)

    layout = dialog.layout()
    splitter = dialog.findChild(QSplitter, "splitter")
    index = layout.indexOf(splitter) if splitter is not None else -1
    if index >= 0:
        row, col, rspan, cspan = layout.getItemPosition(index)
        layout.removeWidget(splitter)
        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.addWidget(path_edit)
        content.addWidget(splitter, 1)
        layout.addLayout(content, row, col, rspan, cspan)
    else:
        layout.addWidget(path_edit, layout.rowCount(), 0, 1, layout.columnCount())


def _is_project_root(base_path: str) -> bool:
    if os.path.exists(os.path.join(base_path, "OpenFocus.spec")):
        return True
    if os.path.exists(os.path.join(base_path, "main.py")) and any(
        os.path.isdir(os.path.join(base_path, d)) for d in ("utils", "core", "ui", "dialogs")
    ):
        return True
    if os.path.exists(os.path.join(base_path, ".git")) and any(
        os.path.exists(os.path.join(base_path, f)) for f in ("main.py", "README.md", "AGENTS.md")
    ):
        return True
    return os.path.exists(os.path.join(base_path, "README.md"))


def resource_path(*relative_parts: str) -> str:
    """Get the absolute path for resources, compatible with PyInstaller."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base_path = sys._MEIPASS
    else:
        original_base = base_path = os.path.dirname(os.path.abspath(__file__))
        while not _is_project_root(base_path):
            parent = os.path.dirname(base_path)
            if parent == base_path:
                base_path = original_base
                break
            base_path = parent
    return os.path.normpath(os.path.join(base_path, *relative_parts))


def dialog_theme(parent) -> str:
    """'light' or 'dark' for a dialog whose parent is the main window."""
    return "light" if getattr(parent, "ui_theme", "dark") == "light" else "dark"


def apply_dialog_theme(dialog, parent, dark_qss: str) -> None:
    """Apply `dark_qss` only in dark mode."""
    if dialog_theme(parent) == "dark":
        dialog.setStyleSheet(dark_qss)


def _configure_message_box_confirmation(box: QMessageBox) -> None:
    """Lay out the confirmation and mark its sole affirmative action."""
    if not isinstance(box, QMessageBox):
        return
    roles = QMessageBox.ButtonRole
    negative = []
    affirmative = []
    buttons = box.buttons()
    for button in buttons:
        role = box.buttonRole(button)
        if role in (roles.RejectRole, roles.NoRole):
            negative.append(role)
        elif role in (roles.AcceptRole, roles.YesRole, roles.DestructiveRole):
            affirmative.append((role, button))
    if len(negative) != 1 or not affirmative or (button_box := box.findChild(QDialogButtonBox)) is None:
        return

    from ui._qt_builders import set_confirmation_button_order

    # A lone destructive action or an AcceptRole paired with No needs the order
    # that places both negative roles before the primary action.
    layouts = QDialogButtonBox.ButtonLayout
    layout = layouts.GnomeLayout
    affirmative_roles = {role for role, _button in affirmative}
    if affirmative_roles == {roles.DestructiveRole} or (
        roles.AcceptRole in affirmative_roles and negative[0] == roles.NoRole
    ):
        layout = layouts.AndroidLayout
    if len(affirmative) == 1:
        _, primary = affirmative[0]
        for button in buttons:
            button.setProperty("confirmationPrimary", button is primary)
    if hasattr(QMessageBox, "Option"):
        box.setOption(QMessageBox.Option.DontUseNativeDialog)
    set_confirmation_button_order(button_box, layout)


def style_message_box(box):
    """Apply the current theme and confirmation roles to a populated QMessageBox."""
    _configure_message_box_confirmation(box)
    if isinstance(box, QMessageBox):
        if hasattr(QMessageBox, "Option"):
            box.setOption(QMessageBox.Option.DontUseNativeDialog)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        for lbl in box.findChildren(QLabel):
            lbl.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            lbl.setAutoFillBackground(False)
            if lbl.hasSelectedText():
                lbl.setSelection(0, 0)
    try:
        from ui.styles import CURRENT_MESSAGE_BOX_STYLE, sync_dialog_titlebar
        box.setStyleSheet(CURRENT_MESSAGE_BOX_STYLE)
        box._sync_titlebar_fn = sync_dialog_titlebar
    except Exception:
        pass
    if isinstance(box, QObject) and getattr(box, "_button_width_guard", None) is None:
        box._button_width_guard = _ButtonWidthGuard(box)
        box.installEventFilter(box._button_width_guard)
    return box


class _ButtonWidthGuard(QObject):
    """Keep a styled message box's buttons at their full width."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Show and isinstance(obj, QMessageBox):
            if callable(sync_fn := getattr(obj, "_sync_titlebar_fn", None)):
                sync_fn(obj)
            for button in obj.buttons():
                button.ensurePolished()
                button.setMinimumWidth(button.sizeHint().width())
        return False


def ask_confirmation(
    parent, title: str, text: str, *, cancel: QMessageBox.StandardButton = QMessageBox.StandardButton.Cancel,
    default_cancel: bool = True,
) -> bool:
    """Ask a Yes/Cancel or Yes/No question with its negative button on the left."""
    yes = QMessageBox.StandardButton.Yes
    box = QMessageBox(QMessageBox.Icon.Question, title, text, yes | cancel, parent)
    try:
        if default_cancel:
            box.setDefaultButton(cancel)
        style_message_box(box)
        return box.exec() == yes
    finally:
        box.deleteLater()


def show_custom_message_box(
    parent: Optional[QMessageBox],
    title: str,
    text: str,
    informative_text: str = "",
    icon: QMessageBox.Icon = QMessageBox.Icon.Information,
    style_sheet: str = None,
) -> None:
    if style_sheet is None:
        from ui.styles import CURRENT_MESSAGE_BOX_STYLE
        style_sheet = CURRENT_MESSAGE_BOX_STYLE
    msg_box = QMessageBox(parent)
    if hasattr(QMessageBox, "Option"):
        msg_box.setOption(QMessageBox.Option.DontUseNativeDialog)
    msg_box.setWindowTitle(title)
    msg_box.setText(text)
    if informative_text:
        msg_box.setInformativeText(informative_text)
    msg_box.setIcon(icon)
    style_message_box(msg_box)
    if style_sheet:
        msg_box.setStyleSheet(style_sheet)
    msg_box.exec()


def show_message_box(parent: Optional[QMessageBox], title: str, text: str,
                     informative_text: str = "", icon: QMessageBox.Icon = QMessageBox.Icon.Information) -> None:
    show_custom_message_box(parent, title, text, informative_text, icon)


def show_warning_box(parent: Optional[QMessageBox], title: str, text: str, informative_text: str = "") -> None:
    show_custom_message_box(parent, title, text, informative_text, QMessageBox.Icon.Warning)


def show_error_box(parent: Optional[QMessageBox], title: str, text: str, informative_text: str = "") -> None:
    show_custom_message_box(parent, title, text, informative_text, QMessageBox.Icon.Critical)


def show_success_box(parent: Optional[QMessageBox], title: str, text: str, informative_text: str = "") -> None:
    show_custom_message_box(parent, title, text, informative_text, QMessageBox.Icon.Information)
