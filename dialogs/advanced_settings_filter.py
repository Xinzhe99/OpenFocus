"""Filter the existing preference layouts without rebuilding their controls."""
import unicodedata

from PyQt6.QtWidgets import QAbstractButton, QFormLayout, QGridLayout, QLabel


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
        elif widget.layout() is not None:
            # Composite form fields can have an action caption but typed values
            # and dynamic child labels are not part of the search index.
            yield from (button.text() for button in widget.findChildren(QAbstractButton))


class _Row:
    def __init__(self, widgets):
        self.widgets = tuple(widgets)
        self.text = search_text(' '.join(_row_text(self.widgets)))
        self.available = next((widget._settings_filter_available for widget in self.widgets
                               if hasattr(widget, '_settings_filter_available')), None)
        self.base_visibility = tuple(not widget.isHidden() for widget in self.widgets)

    def filter(self, query, inherited):
        text = f'{inherited} {self.text}'
        matches = all(term in text for term in query)
        available = self.available() if self.available else any(self.base_visibility)
        for widget, visible in zip(self.widgets, self.base_visibility):
            widget.setVisible(matches and available and (self.available is not None or visible))
        return matches and available


class _Group:
    def __init__(self, layout, heading=None, disclosure=None):
        self.heading = heading or disclosure
        self.disclosure = disclosure
        self.was_open = disclosure.isChecked() if disclosure is not None else False
        self.rows = tuple(_rows(layout))

    def filter(self, query, inherited=''):
        if self.heading is not None:
            inherited += ' ' + search_text(self.heading.text())
        matches = False
        for row in self.rows:
            matches = row.filter(query, inherited) or matches
        if self.heading is not None:
            self.heading.setVisible(matches or not query)
        if self.disclosure is not None:
            enabled = self.disclosure.isEnabled()
            self.disclosure.setChecked(enabled and (matches if query else self.was_open))
        return matches


def _rows(layout):
    if isinstance(layout, QFormLayout):
        for row in range(layout.rowCount()):
            yield _Row(widget for role in QFormLayout.ItemRole
                       if (item := layout.itemAt(row, role)) is not None
                       for widget in _widgets(item))
        return
    if isinstance(layout, QGridLayout):
        rows = {}
        for index in range(layout.count()):
            row = layout.getItemPosition(index)[0]
            rows.setdefault(row, []).extend(_widgets(layout.itemAt(index)))
        for widgets in rows.values():
            yield _Row(widgets)
        return
    index = 0
    while index < layout.count():
        item = layout.itemAt(index)
        widget = item.widget()
        if widget is not None and hasattr(widget, '_settings_filter_content'):
            yield _Group(widget._settings_filter_content.layout(), disclosure=widget)
            index += 2
            continue
        if widget is not None and hasattr(widget, '_settings_filter_section'):
            yield _Group(widget._settings_filter_section, heading=widget)
            index += 2
            continue
        if widget is not None and widget.property('settingsFilterLiveStatus'):
            index += 1
            continue
        widgets = tuple(_widgets(item))
        if widgets:
            yield _Row(widgets)
        index += 1


class SettingsFilter:
    def __init__(self, page):
        self.root = _Group(page.layout())

    def apply(self, query, title):
        return self.root.filter(search_text(query).split(), search_text(title))
