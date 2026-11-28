"""Waiting progress bars stay still and empty instead of animating."""

from PyQt6.QtWidgets import QProgressBar, QProgressDialog, QWidget

from ui.progress import is_waiting, show_waiting


def test_waiting_bar_is_still_empty_and_textless(qapp):
    bar = QProgressBar()
    bar.setRange(0, 10)
    bar.setValue(4)
    show_waiting(bar)
    assert bar.maximum() != 0          # never Qt's animated busy mode
    assert is_waiting(bar) and bar.text() == ""
    bar.setRange(0, 5)
    bar.setValue(2)
    assert not is_waiting(bar) and bar.value() == 2


def test_waiting_dialog_stays_open(qapp):
    parent = QWidget()
    dialog = QProgressDialog("Working", "Cancel", 0, 0, parent)
    try:
        dialog.setMinimumDuration(0)
        dialog.show()
        show_waiting(dialog)
        assert dialog.isVisible() and is_waiting(dialog)
        assert dialog.findChild(QProgressBar).maximum() == 1
    finally:
        dialog.close()
        parent.deleteLater()
