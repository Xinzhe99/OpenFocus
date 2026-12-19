"""Filter the existing preference layouts without rebuilding their controls."""
import unicodedata

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import QAbstractButton, QComboBox, QFormLayout, QGridLayout, QLabel, QLineEdit

from locales import trans


class SettingsSearch(QLineEdit):
    def __init__(self, parent):
        super().__init__(parent)
        self.setProperty("controlId", "advanced_settings_search")
        self.setAccessibleName(trans.t("settings_search"))
        find = QKeySequence(QKeySequence.StandardKey.Find)
        self.setPlaceholderText(f"{self.accessibleName()}  ·  {find.toString(QKeySequence.SequenceFormat.NativeText)}")
        self.setMaxLength(256)
        self.setClearButtonEnabled(True)
        shortcut = QShortcut(find, parent)
        shortcut.activated.connect(self.setFocus)
        shortcut.activated.connect(self.selectAll)

    def keyPressEvent(self, event):  # noqa: N802
        if event.key() == Qt.Key.Key_Escape and self.text():
            self.clear()
        elif event.key() not in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            super().keyPressEvent(event)


def search_text(text):
    return unicodedata.normalize('NFKC', text.replace('&', '')).casefold()


def _widgets(item):
    if item.widget() is not None:
        yield item.widget()
    elif (layout := item.layout()) is not None:
        for index in range(layout.count()):
            yield from _widgets(layout.itemAt(index))


def _row_text(widgets):
    for widget in widgets:
        if isinstance(widget, (QLabel, QAbstractButton)):
            yield widget.text()
        elif isinstance(widget, QComboBox):
            yield from (widget.itemText(i) for i in range(widget.count()))
        elif widget.layout() is not None:
            yield from (button.text() for button in widget.findChildren(QAbstractButton))


class _Row:
    def __init__(self, widgets):
        self.widgets = tuple(widgets)
        self.text = search_text(' '.join(_row_text(self.widgets)))
        self.available = next((w._settings_filter_available for w in self.widgets
                               if hasattr(w, '_settings_filter_available')), None)
        self.base_visibility = tuple(not w.isHidden() for w in self.widgets)

    def filter(self, query, inherited):
        text = f'{inherited} {self.text}'
        matches = all(term in text for term in query)
        available = self.available() if self.available else any(self.base_visibility)
        for widget, visible in zip(self.widgets, self.base_visibility):
            widget.setVisible(matches and available and (self.available is not None or visible))
        return matches and available


class _Group:
    def __init__(self, layout, heading=None, disclosure=None, container=None):
        self.heading, self.disclosure, self.container = heading or disclosure, disclosure, container
        self.was_open = disclosure.isChecked() if disclosure is not None else False
        self.rows = tuple(_rows(layout))

    def filter(self, query, inherited=''):
        if self.heading is not None:
            inherited += ' ' + search_text(self.heading.text())
        matches = False
        for row in self.rows:
            matches = row.filter(query, inherited) or matches
        if self.container is not None:
            self.container.setVisible(matches or not query)
        if self.heading is not None:
            self.heading.setVisible(matches or not query)
        if self.disclosure is not None:
            self.disclosure.setChecked(self.disclosure.isEnabled() and (matches if query else self.was_open))
        return matches


def _rows(layout):
    if isinstance(layout, QFormLayout):
        for row in range(layout.rowCount()):
            yield _Row(w for role in QFormLayout.ItemRole
                       if (item := layout.itemAt(row, role)) is not None
                       for w in _widgets(item))
        return
    if isinstance(layout, QGridLayout):
        rows = {}
        for index in range(layout.count()):
            rows.setdefault(layout.getItemPosition(index)[0], []).extend(_widgets(layout.itemAt(index)))
        for widgets in rows.values():
            yield _Row(widgets)
        return
    index = 0
    while index < layout.count():
        item = layout.itemAt(index)
        widget = item.widget()
        if widget is not None and hasattr(widget, '_settings_filter_card'):
            form, head = widget._settings_filter_card
            yield _Group(form, heading=head, container=widget)
            index += 1
        elif widget is not None and hasattr(widget, '_settings_filter_content'):
            yield _Group(widget._settings_filter_content.layout(), disclosure=widget)
            index += 2
        elif widget is not None and hasattr(widget, '_settings_filter_section'):
            yield _Group(widget._settings_filter_section, heading=widget)
            index += 2
        elif widget is not None and widget.property('settingsFilterLiveStatus'):
            index += 1
        else:
            if (widgets := tuple(_widgets(item))):
                yield _Row(widgets)
            index += 1


class SettingsFilter:
    def __init__(self, page):
        self.root = _Group(page.layout())

    def apply(self, query, title):
        return self.root.filter(search_text(query).split(), search_text(title))
