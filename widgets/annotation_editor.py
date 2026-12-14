"""Editing pages, interactive preview overlay, and confirmation controls for annotations."""
from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPalette, QPen
from PyQt6.QtWidgets import (
    QDialogButtonBox, QFormLayout, QGroupBox, QScrollArea, QSizePolicy, QStyle,
    QStyleOptionGroupBox, QWidget,
)

from locales import trans
from ui._qt_builders import make_vbox, set_confirmation_button_order
from utils.design_tokens import SPACE
from widgets.magnifier_label import MagnifierLabel


class _DefaultKeeper(QObject):
    """Keep Apply primary while Qt reassigns the dialog default as buttons appear."""

    def __init__(self, button, box):
        super().__init__(box)
        self._button = button

    def eventFilter(self, _watched, event):  # noqa: N802
        if event.type() in (QEvent.Type.Show, QEvent.Type.FocusIn) and not self._button.isDefault():
            self._button.setDefault(True)
        return False


class _FormGroupBox(QGroupBox):
    """QGroupBox that propagates height-for-width of wrapped form rows and labels."""

    def __init__(self, title: str, parent=None):
        super().__init__(title, parent)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _frame_margins(self) -> tuple[int, int]:
        opt = QStyleOptionGroupBox()
        self.initStyleOption(opt)
        probe = QRectF(0, 0, 400, 400).toRect()
        opt.rect = probe
        contents = self.style().subControlRect(
            QStyle.ComplexControl.CC_GroupBox, opt, QStyle.SubControl.SC_GroupBoxContents, self,
        )
        m = self.contentsMargins()
        extra_w = max(0, probe.width() - contents.width()) + m.left() + m.right()
        extra_h = max(0, probe.height() - contents.height()) + m.top() + m.bottom()
        return extra_w, extra_h

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return self.layout() is not None and self.layout().hasHeightForWidth()

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        layout = self.layout()
        if layout is None or not layout.hasHeightForWidth():
            return super().heightForWidth(width)
        extra_w, extra_h = self._frame_margins()
        inner_w = max(1, width - extra_w)
        inner_h = layout.heightForWidth(inner_w)
        if inner_h < 0:
            inner_h = layout.sizeHint().height()
        return max(self.minimumSizeHint().height(), inner_h + extra_h)


def editor_page(tabs, title_key):
    scroll = QScrollArea(widgetResizable=True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    host = QWidget()
    outer = make_vbox(host, margins=SPACE["sm"], spacing=SPACE["sm"])
    inner = QWidget()
    layout = make_vbox(inner, margins=0, spacing=SPACE["sm"])
    outer.addWidget(inner)
    outer.addStretch(1)
    scroll.setWidget(host)
    tabs.addTab(scroll, trans.t(title_key))
    return layout


def editor_form(column, title_key):
    box = _FormGroupBox(trans.t(title_key))
    form = QFormLayout(box)
    form.setHorizontalSpacing(SPACE["md"])
    form.setVerticalSpacing(SPACE["sm"])
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    column.addWidget(box)
    return form


def apply_buttons(layout, accept, reject):
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    set_confirmation_button_order(buttons)
    buttons.setObjectName("dialogButtonBar")
    buttons.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    buttons.setContentsMargins(SPACE["sm"], SPACE["xs"], SPACE["sm"], SPACE["xs"])
    apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
    apply.setText(trans.t("label_apply_close"))
    apply.setObjectName("primaryButton")
    cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
    cancel.setText(trans.t("btn_cancel"))
    cancel.setObjectName("secondaryButton")
    buttons.accepted.connect(accept)
    keeper = _DefaultKeeper(apply, buttons)
    buttons.installEventFilter(keeper)
    apply.installEventFilter(keeper)
    buttons.rejected.connect(reject)
    layout.addWidget(buttons)
    return apply


class InteractiveAnnotationPreview(MagnifierLabel):
    """MagnifierLabel with optional direct drag and wheel-resize over an annotation box."""

    overlayDragged = pyqtSignal(float, float)
    overlayWheelResized = pyqtSignal(int)

    _HIT_PAD = 6.0

    def __init__(self, parent=None, *, drag_to_pan: bool = True):
        super().__init__(parent=parent, drag_to_pan=drag_to_pan)
        self._overlay_boxes: list[tuple[float, float, float, float]] = []
        self._overlay_draggable = False
        self._overlay_wheel_resize = False
        self._overlay_show_box = False
        self._overlay_hovered = False
        self._overlay_drag: tuple[QPointF, tuple[float, float, float, float]] | None = None

    def set_overlay_interaction(
        self,
        boxes,
        *,
        draggable: bool = False,
        wheel_resize: bool = False,
        show_box: bool = False,
    ) -> None:
        """Configure interactive source-space bounding box(es) ``(x, y, w, h)``."""
        if boxes is None:
            parsed: list[tuple[float, float, float, float]] = []
        elif len(boxes) == 4 and all(isinstance(v, (int, float)) for v in boxes):
            parsed = [(float(boxes[0]), float(boxes[1]), float(boxes[2]), float(boxes[3]))]
        else:
            parsed = [(float(b[0]), float(b[1]), float(b[2]), float(b[3])) for b in boxes]
        self._overlay_boxes = parsed
        self._overlay_draggable = bool(draggable and parsed)
        self._overlay_wheel_resize = bool(wheel_resize and parsed)
        self._overlay_show_box = bool(show_box and parsed)
        if not self._overlay_draggable:
            self._overlay_drag = None
        if not parsed:
            self._overlay_hovered = False
        self.update()

    def _source_box_to_widget_rect(self, box: tuple[float, float, float, float]) -> QRectF | None:
        if not self._has_pixmap() or self._source_size.isEmpty():
            return None
        scale, dx, dy = self._get_layout_params()
        if scale <= 0:
            return None
        x, y, w, h = box
        return QRectF(x * scale + dx, y * scale + dy, w * scale, h * scale)

    def _hit_test_overlay(self, pos: QPointF) -> bool:
        if not self._overlay_boxes or not self._has_pixmap() or self._source_size.isEmpty():
            return False
        pad = self._HIT_PAD
        for box in self._overlay_boxes:
            rect = self._source_box_to_widget_rect(box)
            if rect is not None and rect.adjusted(-pad, -pad, pad, pad).contains(pos):
                return True
        return False

    def wheelEvent(self, event):  # noqa: N802
        delta_y = event.angleDelta().y()
        if (
            self._overlay_wheel_resize
            and not self._magnifier_active
            and delta_y != 0
            and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            and self._hit_test_overlay(event.position())
        ):
            self.overlayWheelResized.emit(1 if delta_y > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event):  # noqa: N802
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._overlay_draggable
            and self._overlay_boxes
            and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
            and self._hit_test_overlay(event.position())
        ):
            self._overlay_drag = (event.position(), self._overlay_boxes[0])
            self._overlay_hovered = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):  # noqa: N802
        if self._overlay_drag is not None:
            if self._has_pixmap() and not self._source_size.isEmpty():
                scale, _dx, _dy = self._get_layout_params()
                if scale > 0:
                    start, (ox, oy, bw, bh) = self._overlay_drag
                    src_w = float(self._source_size.width())
                    src_h = float(self._source_size.height())
                    nx = max(0.0, min(max(0.0, src_w - bw), ox + (event.position().x() - start.x()) / scale))
                    ny = max(0.0, min(max(0.0, src_h - bh), oy + (event.position().y() - start.y()) / scale))
                    self.overlayDragged.emit(nx, ny)
            event.accept()
            return
        if (
            self._is_panning
            or self._magnifier_active
            or (self._loupe_hold_timer is not None and self._loupe_hold_timer.isActive())
        ):
            super().mouseMoveEvent(event)
            return
        hovered = self._hit_test_overlay(event.position())
        if hovered != self._overlay_hovered:
            self._overlay_hovered = hovered
            self.update()
        if hovered and self._overlay_draggable:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            event.accept()
            return
        if not hovered and self.cursor().shape() == Qt.CursorShape.SizeAllCursor:
            self.unsetCursor()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802
        if self._overlay_drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._overlay_drag = None
            hovered = self._hit_test_overlay(event.position())
            self._overlay_hovered = hovered
            if hovered and self._overlay_draggable:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.unsetCursor()
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event):  # noqa: N802
        if self._overlay_hovered:
            self._overlay_hovered = False
            if self._overlay_drag is None and self.cursor().shape() == Qt.CursorShape.SizeAllCursor:
                self.unsetCursor()
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        if not (self._overlay_show_box and self._overlay_boxes):
            return
        rect = self._source_box_to_widget_rect(self._overlay_boxes[0])
        if rect is None or rect.width() <= 0 or rect.height() <= 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        accent = QColor(self.palette().color(QPalette.ColorRole.Highlight))
        accent.setAlpha(230 if (self._overlay_hovered or self._overlay_drag is not None) else 155)
        pen = QPen(accent, 1.5 if (self._overlay_hovered or self._overlay_drag is not None) else 1.0, Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
        if self._overlay_draggable:
            painter.setBrush(accent)
            painter.drawEllipse(QPointF(rect.left(), rect.bottom()), 3.0, 3.0)
        painter.end()
