"""In-window update banner shown above image views when a newer release exists."""
from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QLabel, QWidget

from locales import trans
from ui._qt_builders import make_button, make_hbox


class UpdateBanner(QWidget):
    """One-line notification: version found, primary action, dismiss."""

    update_requested = pyqtSignal()
    whats_new_requested = pyqtSignal()
    dismissed = pyqtSignal(str)

    def __init__(self, parent: Any | None = None) -> None:
        super().__init__(parent)
        self._tag, self._current_version, self._ready, self._theme = "", "", False, "dark"
        self.setObjectName("updateBanner")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = make_hbox(self, margins=(12, 6, 12, 6), spacing=10)
        self.lbl_text, self.lbl_hint = QLabel("", self), QLabel("", self)
        self.lbl_text.setObjectName("updateBannerText")
        self.lbl_hint.setObjectName("updateBannerHint")
        self.btn_update = make_button("", self.update_requested.emit, parent=self)
        self.btn_update.setDefault(True)
        self.btn_details = make_button("", self.whats_new_requested.emit, parent=self)
        self.btn_dismiss = make_button(
            "\u2715", self._on_dismiss, tooltip=trans.t("update_hide_version"),
            object_name="updateBannerClose", parent=self,
        )
        self.btn_dismiss.setFixedSize(22, 22)
        self.btn_dismiss.setFlat(True)
        layout.addWidget(self.lbl_text)
        layout.addWidget(self.lbl_hint)
        layout.addStretch(1)
        for btn in (self.btn_update, self.btn_details, self.btn_dismiss):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            layout.addWidget(btn)
        self.hide()
        self.apply_theme(self._theme)
        self.retranslate()

    def apply_theme(self, theme: str) -> None:
        from utils.design_tokens import palette

        self._theme = theme
        p = palette(theme)
        self.setStyleSheet(
            f"QWidget#updateBanner {{ background-color: {p['surface']}; border-bottom: 1px solid {p['border']}; }}"
            f" QLabel#updateBannerText {{ color: {p['text']}; background: transparent; font-weight: 600; }}"
            f" QLabel#updateBannerHint {{ color: {p['textMuted']}; background: transparent; font-size: 10pt; }}"
            f" QPushButton#updateBannerClose {{ background: transparent; border: none; font-size: 15px; padding: 0; color: {p['text']}; }}"
            f" QPushButton#updateBannerClose:hover {{ background: {p['surfaceActive']}; border-radius: 10px; }}"
        )

    @property
    def tag(self) -> str:
        return self._tag

    def show_for(self, tag: str, current_version: str, ready: bool = False) -> None:
        if not tag:
            return self.hide_banner()
        self._tag, self._current_version = tag, current_version
        self.set_ready(ready)
        self.show()

    def set_ready(self, ready: bool) -> None:
        self._ready = bool(ready)
        self.lbl_text.setText(trans.t("update_banner_ready" if self._ready else "update_banner_new_version").format(version=self._tag))
        self.btn_update.setText(trans.t("btn_restart_now" if self._ready else "btn_update_now"))
        self.lbl_hint.setText(trans.t("update_banner_hint").format(current=self._current_version))
        self.btn_details.setText(trans.t("btn_see_whats_new"))
        self.btn_details.setVisible(True)

    def hide_banner(self) -> None:
        self._tag = ""
        self.hide()

    def retranslate(self) -> None:
        self.btn_dismiss.setToolTip(trans.t("update_hide_version"))
        if self._tag:
            self.set_ready(self._ready)

    def _on_dismiss(self) -> None:
        tag = self._tag
        self.hide_banner()
        self.dismissed.emit(tag)
