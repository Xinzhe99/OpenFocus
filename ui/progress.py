"""Progress bars for work whose size is not known yet."""
from PyQt6.QtWidgets import QProgressBar, QProgressDialog


def _bar(widget) -> QProgressBar:
    # The dialog's own reset() hides it; reset only its bar.
    return widget.findChild(QProgressBar) if isinstance(widget, QProgressDialog) else widget


def show_waiting(widget) -> None:
    """Show a QProgressBar or QProgressDialog as still and empty, with no text."""
    bar = _bar(widget)
    if bar.minimum() != 0 or bar.maximum() != 1:
        bar.setRange(0, 1)
    bar.reset()


def is_waiting(widget) -> bool:
    """True while `show_waiting` holds the bar empty."""
    bar = _bar(widget)
    return bar.minimum() == 0 and bar.maximum() == 1 and bar.value() < bar.minimum()
