"""Find desktop actions by their localized name or menu path."""
from PyQt6.QtCore import QEvent, QItemSelectionModel, Qt
from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QDialog, QHeaderView, QLabel, QLineEdit, QTreeWidget, QTreeWidgetItem,
)

from locales import trans
from ui._qt_builders import button_bar, make_vbox
from utils.design_tokens import SPACE


def _commands(menu, path, registered):
    for action in menu.actions():
        if action.isSeparator() or not action.isVisible():
            continue
        if child := action.menu():
            if action.isEnabled():
                yield from _commands(child, (*path, action.iconText()), registered)
        elif action in registered:
            yield action, '  ›  '.join(path)


class CommandFinder(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle(trans.t('action_find_command').rstrip('…'))
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        root = make_vbox(self, margins=SPACE['md'], spacing=SPACE['sm'])
        self.search = QLineEdit(placeholderText=trans.t('find_command_hint'), clearButtonEnabled=True)
        self.search.setAccessibleName(self.search.placeholderText())
        self.search.installEventFilter(self)
        root.addWidget(self.search)
        self.results = QTreeWidget(objectName='commandResults')
        self.results.setColumnCount(3)
        self.results.setHeaderHidden(True)
        self.results.setRootIsDecorated(False)
        self.results.setUniformRowHeights(True)
        self.results.setAccessibleName(self.windowTitle())
        header = self.results.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self.results, 1)
        self.hint = QLabel(objectName='mutedLabel', wordWrap=True, textFormat=Qt.TextFormat.PlainText)
        root.addWidget(self.hint)
        footer, (_, self.run) = button_bar((
            (trans.t('btn_cancel'), self.reject, {'auto_default': False}),
            (trans.t('find_command_run'), self._activate, {'object_name': 'primaryButton'}),
        ))
        self.run.setDefault(True)
        root.addLayout(footer)

        # Only stable menu entries belong here. Recent files and projects are rebuilt on demand.
        registered = {action for action in window.ui_objs.values() if isinstance(action, QAction)}
        registered.discard(window.ui_objs['action_find_command'])
        self._rows = []
        for action, path in _commands(window.menuBar(), (), registered):
            name = action.iconText()
            shortcut = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            item = QTreeWidgetItem(self.results, (name, path, shortcut))
            item.setToolTip(0, action.toolTip())
            item.setToolTip(1, path)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
            if action.isCheckable():
                item.setCheckState(0, Qt.CheckState.Checked if action.isChecked() else Qt.CheckState.Unchecked)
            item.setDisabled(not action.isEnabled())
            self._rows.append((item, action, f'{name} {path} {shortcut}'.casefold()))
        self.results.currentItemChanged.connect(self._selection_changed)
        self.results.itemActivated.connect(self._activate)
        self.search.textChanged.connect(self._filter)
        self._filter('')
        self.search.setFocus()
        screen = self.screen().availableGeometry()
        self.resize(min(720, screen.width() - 40), min(480, screen.height() - 60))

    def eventFilter(self, watched, event):
        if watched is self.search and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_PageDown, Qt.Key.Key_PageUp):
                QApplication.sendEvent(self.results, event)
                return True
        return super().eventFilter(watched, event)

    def _filter(self, text):
        terms = text.casefold().split()
        first = first_enabled = None
        for item, action, keywords in self._rows:
            matches = action.isVisible() and all(term in keywords for term in terms)
            item.setHidden(not matches)
            if matches:
                if first is None:
                    first = item
                if first_enabled is None and action.isEnabled():
                    first_enabled = item
        target = first_enabled if first_enabled is not None else first
        if target is None:
            self.results.setCurrentItem(None)
        elif target.isDisabled():
            self.results.selectionModel().setCurrentIndex(
                self.results.indexFromItem(target),
                QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows,
            )
        else:
            self.results.setCurrentItem(target)
        self.results.scrollToTop()
        self._selection_changed()

    def _current_action(self):
        index = self.results.indexOfTopLevelItem(self.results.currentItem())
        return self._rows[index][1] if index >= 0 else None

    def _selection_changed(self):
        action = self._current_action()
        self.run.setEnabled(bool(action and action.isVisible() and action.isEnabled()))
        hint = action.toolTip() if action else trans.t('search_empty')
        self.hint.setText('' if action and hint == action.iconText() else hint)

    def _activate(self):
        action = self._current_action()
        if action and action.isVisible() and action.isEnabled():
            self.accept()
            action.trigger()
