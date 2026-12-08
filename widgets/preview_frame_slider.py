"""Frame navigation shared by the annotation editors."""
from PyQt6.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import QSlider

from locales import trans


class PreviewFrameSlider(QSlider):
    """Keep the one-based slider, numeric input and step buttons in sync."""

    frame_edited = pyqtSignal()
    frame_scrubbed = pyqtSignal()

    def __init__(self, index, previous, next_button):
        super().__init__(Qt.Orientation.Horizontal)
        self.setObjectName("previewFrameSlider")
        self.setAccessibleName(trans.t("label_preview_frame"))
        self._index, self._previous, self._next = index, previous, next_button
        self.set_frame_count(0)
        self.valueChanged.connect(self._slider_changed)
        index.valueChanged.connect(self._index_changed)

    def set_frame_count(self, total: int, selected: int | None = None) -> None:
        maximum = max(1, total)
        if selected is None and maximum == self.maximum():
            return
        with QSignalBlocker(self._index), QSignalBlocker(self):
            self.setSliderDown(False)
            self._index.setRange(1, maximum)
            if selected is not None:
                self._index.setValue(selected)
            self.setRange(1, maximum)
            self.setValue(self._index.value())
        self.setEnabled(total > 1)
        self._index.setEnabled(total > 1)
        self._sync_buttons()

    def _sync_buttons(self) -> None:
        value = self._index.value()
        self._previous.setEnabled(value > self._index.minimum())
        self._next.setEnabled(value < self._index.maximum())

    def _index_changed(self, value: int) -> None:
        with QSignalBlocker(self):
            self.setValue(value)
        self._sync_buttons()
        self.frame_edited.emit()

    def _slider_changed(self, value: int) -> None:
        with QSignalBlocker(self._index):
            self._index.setValue(value)
        self._sync_buttons()
        self.frame_scrubbed.emit()
