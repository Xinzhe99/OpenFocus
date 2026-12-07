"""Clickable EXIF dynamic macro chip bar for text label and watermark editors."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QLineEdit, QPushButton, QSizePolicy, QWidget

from core.exif_macros import EXIF_MACRO_TOKENS, expand_exif_macros
from locales import trans
from ui._qt_builders import make_button, make_vbox
from ui.context_help import register_help_target
from utils.design_tokens import FONT, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes
from widgets.flow_layout import FlowPanel

_TOKEN_TIP_KEYS = {t: f"exif_macro_tip_{t[1:-1]}" for t in EXIF_MACRO_TOKENS}


def macro_chip_bar_stylesheet(theme: str = "dark") -> str:
    """Return theme-aware QSS for EXIF macro chips and live preview badge."""
    from ui import styles as ui_styles

    t, f = palette(theme), ui_font_sizes(getattr(ui_styles, "CURRENT_FONT_SIZE", FONT["body"]))
    return (
        f"QPushButton#macroChipButton {{ background-color: {t['surfaceSunken']}; color: {t['textMuted']};"
        f" border: 1px solid {t['border']}; border-radius: 11px; padding: 2px 8px; min-height: 20px;"
        f" font-size: {f['caption']}pt; font-weight: {WEIGHT['medium']}; }}\n"
        f"QPushButton#macroChipButton[hasSample=\"true\"], QPushButton#macroChipButton:hover {{"
        f" background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border: 1px solid {t['controlBorder']}; }}\n"
        f"QPushButton#macroChipButton:hover {{ border-color: {t['accent']}; }}\n"
        f"QPushButton#macroChipButton:pressed {{ background-color: {t['surfaceActive']}; color: {t['text']}; border-color: {t['accentPressed']}; }}\n"
        f"QPushButton#macroChipButton:focus {{ border-color: {t['borderFocus']}; outline: none; }}\n"
        f"QLabel#macroPreviewLabel {{ background-color: {t['surfaceSunken']}; color: {t['text']};"
        f" border: 1px solid {t['border']}; border-left: 3px solid {t['accent']};"
        f" border-radius: {RADIUS['xs']}px; padding: {SPACE['xs']}px {SPACE['sm']}px; font-size: {f['caption']}pt; }}\n"
    )


def create_macro_preview_label(parent: Optional[QWidget] = None) -> QLabel:
    """Create a themed live preview badge for resolved EXIF macro templates."""
    label = QLabel("", parent)
    label.setObjectName("macroPreviewLabel")
    label.setProperty("controlId", "exif_macro_preview_label")
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
    label.hide()
    return label


class ExifMacroChipBar(QWidget):
    """Compact flow bar of clickable EXIF macro chips that insert into a QLineEdit."""

    def __init__(
        self, target_edit: QLineEdit, *, tokens: Sequence[str] = EXIF_MACRO_TOKENS,
        sample_meta: Optional[Mapping[str, str]] = None, theme: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._target_edit, self._buttons, self._theme = target_edit, {}, theme
        layout = make_vbox(self, margins=(0, 2, 0, 2), spacing=4)
        hint_text = trans.t("exif_macros_hint")
        self.setToolTip(hint_text)
        self.setAccessibleName(hint_text)
        register_help_target(self, "watermark")
        self.setProperty("controlId", "exif_macro_chip_bar")
        self._flow = FlowPanel(h_spacing=4, v_spacing=4)
        for token in tokens:
            btn = make_button(
                token, lambda _checked=False, tok=token: self._insert_token(tok),
                auto_default=False, control_id=f"macro_chip_{token[1:-1]}", object_name="macroChipButton",
            )
            btn.setProperty("hasSample", False)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._flow.add(btn)
            self._buttons[token] = btn
        layout.addWidget(self._flow)
        self.apply_theme(theme)
        self.update_sample_meta(sample_meta or {})

    @property
    def buttons(self) -> dict[str, QPushButton]:
        return self._buttons

    def apply_theme(self, theme: Optional[str] = None) -> None:
        if theme is None:
            from ui import styles as ui_styles

            theme = getattr(ui_styles, "CURRENT_THEME", "dark")
        self._theme = str(theme)
        self.setStyleSheet(macro_chip_bar_stylesheet(self._theme))

    def update_sample_meta(self, sample_meta: Mapping[str, str]) -> None:
        for token, btn in self._buttons.items():
            key, name = _TOKEN_TIP_KEYS.get(token, ""), token[1:-1]
            desc = trans.t(key) if key else token
            sample = (
                expand_exif_macros(token, sample_meta, extract_time_from_filename=False)
                if name in ("filename", "date_compact", "time_short")
                else str(sample_meta.get(name, "") or "").strip()
            )
            has_sample = bool(sample) or token == "{value}"
            detail = (
                trans.t("exif_macro_tip_current").format(value=sample or "1")
                if has_sample else trans.t("exif_macro_tip_unavailable")
            )
            btn.setToolTip(f"{token} — {desc}\n{detail}")
            btn.setAccessibleName(f"{token} {desc}")
            if bool(btn.property("hasSample")) != has_sample:
                btn.setProperty("hasSample", has_sample)
                if (style := btn.style()) is not None:
                    style.unpolish(btn)
                    style.polish(btn)

    def _insert_token(self, token: str) -> None:
        if (edit := self._target_edit) is None:
            return
        current, pos = edit.text(), edit.cursorPosition()
        prefix = " " if (pos > 0 and current[pos - 1] not in (" ", "\t", "-", "|", "/", "(", "[")) else ""
        edit.insert(prefix + token)
        edit.setFocus()
