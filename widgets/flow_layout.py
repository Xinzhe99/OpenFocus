"""Row-major wrapping flow layout for option checkboxes and chip bars."""
from PyQt6 import sip
from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtWidgets import QLayout, QSizePolicy, QWidget


class FlowLayout(QLayout):
    """Left-to-right, wrapping layout that honours each item's sizeHint."""

    def __init__(self, parent=None, margin: int = 0, h_spacing: int = 10, v_spacing: int = 6):
        super().__init__(parent)
        self._items, self._h, self._v = [], int(h_spacing), int(v_spacing)
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item):  # noqa: N802
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, width):  # noqa: N802
        return self._layout(QRect(0, 0, width, 0), apply=False)

    def setGeometry(self, rect):  # noqa: N802
        super().setGeometry(rect)
        self._layout(rect, apply=True)

    def sizeHint(self):  # noqa: N802
        return self.minimumSize()

    def _live_items(self):
        for item in self._items:
            if item is None or sip.isdeleted(item):
                continue
            widget = item.widget()
            if (widget is not None and sip.isdeleted(widget)) or item.isEmpty():
                continue
            yield item, item.sizeHint()

    def minimumSize(self):  # noqa: N802
        margins = self.contentsMargins()
        hints = [hint for _item, hint in self._live_items()]
        widest = max((h.width() for h in hints), default=0)
        tallest = max((h.height() for h in hints), default=0)
        margins_w = margins.left() + margins.right()
        avail = self.geometry().width() if self.geometry().width() > margins_w else widest + margins_w
        return QSize(widest + margins_w, max(self.heightForWidth(max(1, avail - margins_w)), tallest))

    def _layout(self, rect: QRect, apply: bool) -> int:
        margins = self.contentsMargins()
        area = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        x, y, row_h, width = area.x(), area.y(), 0, max(1, area.width())
        for item, hint in self._live_items():
            w, h = hint.width(), hint.height()
            if x > area.x() and x - area.x() + w > width:
                x, y, row_h = area.x(), y + row_h + self._v, 0
            if apply:
                item.setGeometry(QRect(QPoint(x, y), QSize(w, h)))
            x, row_h = x + w + self._h, max(row_h, h)
        return (y + row_h) - rect.y() + margins.bottom()


class FlowPanel(QWidget):
    """Widget wrapper so callers can add FlowPanel to a QVBoxLayout directly."""

    def __init__(self, parent=None, h_spacing: int = 10, v_spacing: int = 6):
        super().__init__(parent)
        self._flow = FlowLayout(self, 0, h_spacing, v_spacing)
        self.setLayout(self._flow)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setStyleSheet("FlowPanel { background: transparent; }")
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def add(self, widget):
        self._flow.addWidget(widget)
        return widget

    def sizeHint(self):  # noqa: N802
        return self._flow.minimumSize()

    def minimumSizeHint(self):  # noqa: N802
        return self._flow.minimumSize()

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, width):  # noqa: N802
        return self._flow.heightForWidth(width)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self.relayout()

    def relayout(self):
        self._flow.setGeometry(self.rect())
        self.updateGeometry()
