"""Help and information dialogs."""
from PyQt6 import sip
from PyQt6.QtGui import QTextOption
from PyQt6.QtWidgets import QApplication, QDialog, QPushButton, QTextBrowser, QVBoxLayout

from locales import trans


class HelpDialog(QDialog):
    """Help information dialog."""

    def __init__(self, title, content, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(500, 400)
        layout = QVBoxLayout(self)

        self.text_browser = QTextBrowser()
        self.text_browser.setHtml(content)
        self.text_browser.setOpenExternalLinks(True)
        self.text_browser.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        layout.addWidget(self.text_browser)

        close_btn = QPushButton(trans.t('btn_close'))
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)
        self._center_on_host(parent)

    def _center_on_host(self, host=None):
        """Center inside the host top-level window and available screen bounds."""
        if host is not None and not sip.isdeleted(host):
            anchor = host.window()
        elif self.parentWidget() is not None and not sip.isdeleted(self.parentWidget()):
            anchor = self.parentWidget().window()
        else:
            anchor = QApplication.activeWindow()

        valid_anchor = anchor is not None and not sip.isdeleted(anchor)
        screen = (anchor.screen() if valid_anchor else None) or self.screen() or QApplication.primaryScreen()
        w, h = self.width(), self.height()
        if screen is not None:
            avail = screen.availableGeometry()
            w, h = min(w, max(240, avail.width() - 24)), min(h, max(200, avail.height() - 24))
            if (w, h) != (self.width(), self.height()):
                self.resize(w, h)
            center = anchor.frameGeometry().center() if valid_anchor and anchor.isVisible() else avail.center()
            self.move(
                max(avail.left(), min(avail.right() - w + 1, center.x() - w // 2)),
                max(avail.top(), min(avail.bottom() - h + 1, center.y() - h // 2)),
            )
        elif valid_anchor:
            center = anchor.frameGeometry().center()
            self.move(center.x() - w // 2, center.y() - h // 2)


class TileHelpDialog(HelpDialog):
    """Tile parameter help dialog."""

    def __init__(self, parent=None):
        super().__init__(trans.t("help_tile_title"), trans.t("help_tile_body"), parent)
