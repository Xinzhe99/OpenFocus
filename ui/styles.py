"""Theme stylesheets, generated from the design tokens.

Public API:
    PRIMARY_BLUE, CURRENT_THEME, CURRENT_MESSAGE_BOX_STYLE
    get_theme_style(theme), get_app_light_style(), set_current_theme(theme)
    MESSAGE_BOX_STYLE, PROGRESS_DIALOG_STYLE, WHITE_COMBOBOX_STYLE
    SOURCE_LIST_STYLE, OUTPUT_LIST_STYLE, HELP_BUTTON_STYLE
    HOVER_HIGHLIGHT_BUTTON_STYLE, DIALOG_CONTROL_DARK_QSS, arrow_qss()
    help_button_style(theme)
"""
from __future__ import annotations

from typing import Dict, Iterable

from utils.design_tokens import FIXED, FONT, PALETTES, RADIUS, SPACE, WEIGHT, palette, rgba, ui_font_sizes


def _asset_url(name: str) -> str:
    """QSS url() needs forward slashes and an absolute path."""
    try:
        from utils import resource_path
        return resource_path("assets", name).replace("\\", "/")
    except (ImportError, OSError, AttributeError):
        return ""


_ASSETS = {
    name.removesuffix(".svg"): _asset_url(name)
    for name in (
        "check_white.svg", "check_gray.svg",
        "radio_dot_blue.svg", "radio_dot_dark.svg", "radio_dot_gray.svg",
        "arrow_down_light.svg", "arrow_down_dark.svg",
        "arrow_right_light.svg", "arrow_right_dark.svg",
        "minus_light.svg", "minus_dark.svg", "plus_light.svg", "plus_dark.svg",
    )
}

_UI_FONT = '"Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif'


def _rules(entries: Iterable[tuple[str, str]]) -> str:
    return "\n".join(f"{sel} {{ {body} }}" for sel, body in entries)


def confirmation_button_layout_qss(layout: int) -> str:
    return _rules([("QDialogButtonBox", f"button-layout: {layout};")])


def _surface_button_rules(
    sel: str, t: dict[str, str], radius: int, padding: str, *,
    extra: str = "", include_pressed: bool = True, include_disabled: bool = True,
    disabled_border: bool = False, focus: bool = False,
) -> list[tuple[str, str]]:
    base = f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['controlBorder']}; border-radius: {radius}px; padding: {padding};"
    out = [(sel, f"{base} {extra}" if extra else base), (f"{sel}:hover", f"background-color: {t['surfaceHover']};")]
    if include_pressed:
        out.append((f"{sel}:pressed", f"background-color: {t['surfaceActive']};"))
    if include_disabled:
        bd = f" border-color: {t['border']};" if disabled_border else ""
        out.append((f"{sel}:disabled", f"background-color: {t['controlDisabled']}; color: {t['textFaint']};{bd}"))
    if focus:
        out.append((f"{sel}:focus", f"border-color: {t['borderFocus']}; outline: none;"))
    return out


def _input_rules(
    sel: str, t: dict[str, str], radius: int, padding: str, *,
    extra: str = "", focus_sel: str | None = None, hover: bool = False, disabled_sel: str | None = None,
) -> list[tuple[str, str]]:
    base = f"background-color: {t['controlBg']}; color: {t['text']}; border: 1px solid {t['controlBorder']}; border-radius: {radius}px; padding: {padding};"
    out = [(sel, f"{base} {extra}" if extra else base)]
    if hover:
        out.append((", ".join(f"{p.strip()}:hover" for p in sel.split(",")), f"border-color: {t['borderStrong']};"))
    out.append((focus_sel or ", ".join(f"{p.strip()}:focus" for p in sel.split(",")), f"border-color: {t['borderFocus']};"))
    if disabled_sel is not None:
        out.append((disabled_sel, f"background-color: {t['controlDisabled']}; color: {t['textFaint']};"))
    return out


def _progress_rules(t: dict[str, str], radius: int, min_height: int, *, font_pt: int | None = None) -> list[tuple[str, str]]:
    font_decl = f" font-size: {font_pt}pt;" if font_pt is not None else ""
    return [
        ("QProgressBar", f"background-color: {t['surfaceActive']}; border: none; border-radius: {radius}px; text-align: center; color: {t['text']};{font_decl} min-height: {min_height}px;"),
        ("QProgressBar::chunk", f"background-color: {t['accent']}; border-radius: {radius}px;"),
    ]


def _list_item_rules(sel: str, t: dict[str, str], radius: int, s: dict[str, int], *, hover_accent: bool = False, with_color: bool = True) -> list[tuple[str, str]]:
    color_decl = f" color: {t['text']};" if with_color else ""
    hover_color = f" color: {t['accentSoftText']};" if hover_accent else ""
    return [
        (f"{sel}::item", f"padding: {s['xs'] + 2}px {s['sm']}px; border: none; border-radius: {radius}px;{color_decl}"),
        (f"{sel}::item:selected", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
        (f"{sel}::item:hover", f"background-color: {t['surfaceHover']};{hover_color}"),
    ]


def _dialog_base_rule(sel: str, t: dict[str, str], font_pt: int | None = None) -> tuple[str, str]:
    font_decl = f" font-size: {font_pt}pt;" if font_pt is not None else ""
    return (sel, f"background-color: {t['surface']}; color: {t['text']}; font-family: {_UI_FONT};{font_decl}")


def arrow_qss(theme: str = "dark", button_bg: str = None, button_hover: str = None, border: str = None) -> str:
    """Arrows for QComboBox / QSpinBox. Colours default to the theme palette."""
    t, r = palette(theme), RADIUS
    down = _ASSETS["arrow_down_dark" if theme == "light" else "arrow_down_light"]
    minus = _ASSETS["minus_light" if theme == "light" else "minus_dark"]
    plus = _ASSETS["plus_light" if theme == "light" else "plus_dark"]
    bg, hover, bd = button_bg or t["surfaceHover"], button_hover or t["surfaceActive"], border or t["controlBorder"]
    spin_btn = lambda state="": ", ".join(f"{w}::{b}{state}" for w in ("QSpinBox", "QDoubleSpinBox") for b in ("up-button", "down-button"))
    return _rules([
        ("QComboBox::drop-down", "subcontrol-origin: padding; subcontrol-position: center right; width: 22px; border: none; background: transparent;"),
        ("QComboBox::down-arrow", f'image: url("{down}"); width: 10px; height: 10px;'),
        (spin_btn(), f"subcontrol-origin: border; width: 20px; background-color: {bg}; border: none; border-left: 1px solid {bd};"),
        ("QSpinBox::up-button, QDoubleSpinBox::up-button", f"subcontrol-position: top right; border-top-right-radius: {r['sm']}px;"),
        ("QSpinBox::down-button, QDoubleSpinBox::down-button", f"subcontrol-position: bottom right; border-bottom-right-radius: {r['sm']}px;"),
        (spin_btn(":hover"), f"background-color: {hover};"),
        (spin_btn(":pressed"), f"background-color: {t['accentSoft']};"),
        (spin_btn(":disabled"), f"background-color: {t['controlDisabled']}; border-color: {t['border']};"),
        ("QSpinBox::up-arrow, QDoubleSpinBox::up-arrow", f'image: url("{plus}"); width: 9px; height: 9px;'),
        ("QSpinBox::down-arrow, QDoubleSpinBox::down-arrow", f'image: url("{minus}"); width: 9px; height: 9px;'),
        *_surface_button_rules("QToolButton", t, r["xs"], "2px 4px", include_disabled=False),
    ])


def _shadow_radius() -> Dict[str, int]:
    return RADIUS


def build_stylesheet(theme: str = "dark", *, font_size=FONT["body"]) -> str:
    """Render the full application stylesheet for the chosen theme and text size."""
    t, r, s, f = palette(theme), _shadow_radius(), SPACE, ui_font_sizes(font_size)
    if theme == "gray":
        check, dot = _ASSETS["check_gray"], _ASSETS["radio_dot_gray"]
    else:
        check = _ASSETS["check_white"]
        dot = _ASSETS["radio_dot_blue" if theme == "light" else "radio_dot_dark"]
    arrow_right = _ASSETS["arrow_right_dark" if theme == "light" else "arrow_right_light"]

    pad_btn, pad_input = f"{s['xs'] + 2}px {s['md']}px", f"{s['xs'] + 2}px {s['sm']}px"
    text_sels = "QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser"
    view_sels = "QListView, QTreeView, QTableView, QListWidget, QTreeWidget, QTableWidget"

    # Menus require explicit opaque fills on QMenu and QMenu::item (and no
    # border-radius on QMenu) because base QWidget is transparent.
    entries: list[tuple[str, str]] = [
        ("QWidget", f"color: {t['text']}; font-family: {_UI_FONT}; font-size: {f['body']}pt; background: transparent;"),
        ("QMainWindow, QDialog", f"background-color: {t['bg']};"),
        ("QMainWindow > QWidget", f"background-color: {t['bg']};"),
        ("QToolTip", f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: {r['sm']}px; padding: {s['xs'] + 2}px {s['sm']}px;"),
        ("QSplitter::handle", f"background-color: {t['border']};"),
        ("QSplitter::handle:hover", f"background-color: {t['borderStrong']};"),
        ("QSplitter::handle:horizontal", "width: 1px;"),
        ("QSplitter::handle:vertical", "height: 1px;"),
        ("QMenuBar", f"background-color: {t['surface']}; color: {t['text']}; border-bottom: 1px solid {t['border']}; padding: 2px {s['sm']}px;"),
        ("QMenuBar::item", f"background: transparent; padding: {s['xs'] + 2}px {s['md']}px; border-radius: {r['sm']}px;"),
        ("QMenuBar::item:selected", f"background-color: {t['surfaceHover']};"),
        ("QMenuBar::item:pressed", f"background-color: {t['surfaceActive']};"),
        ("QMenuBar::item:disabled", f"color: {t['textFaint']}; background-color: transparent;"),
        ("QMenu", f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; padding: {s['xs']}px;"),
        ("QMenu::item", f"padding: {s['sm'] - 2}px {s['xl']}px {s['sm'] - 2}px {s['md']}px; background-color: {t['surface']}; padding-right: {s['2xl']}px;"),
        ("QMenu::item:selected", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-radius: {r['sm']}px;"),
        ("QMenu::item:disabled", f"color: {t['textFaint']};"),
        ("QMenu::separator", f"height: 1px; background-color: {t['border']}; margin: {s['xs']}px {s['sm']}px;"),
        ("QMenu::icon", f"padding-left: {s['sm']}px;"),
        ("QMenu::right-arrow", f'image: url("{arrow_right}"); width: 12px; height: 12px; subcontrol-origin: padding; subcontrol-position: center right; right: {s["sm"]}px;'),
        *_surface_button_rules("QPushButton", t, r["sm"], pad_btn, extra="min-height: 20px;", disabled_border=True, focus=True),
        ("QPushButton#primaryButton", f"background-color: {t['accent']}; color: {t['textOnAccent']}; border: 1px solid transparent; font-weight: {WEIGHT['semibold']};"),
        ("QPushButton#primaryButton:hover", f"background-color: {t['accentHover']};"),
        ("QPushButton#primaryButton:pressed", f"background-color: {t['accentPressed']};"),
        ("QPushButton#primaryButton:disabled", f"background-color: {t['controlDisabled']}; color: {t['textFaint']};"),
        ("QPushButton#helpButton", f"background-color: {t['surfaceHover']}; color: {t['textMuted']}; border: 1px solid {t['border']}; border-radius: {r['pill']}px; padding: 0; min-width: 26px; max-width: 26px; min-height: 26px; max-height: 26px; font-weight: {WEIGHT['semibold']}; font-size: {f['caption']}pt;"),
        ("QPushButton#helpButton:hover", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accentSoftText']};"),
        ("QPushButton#stepButton", f"padding: 0; min-width: 26px; max-width: 26px; background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['controlBorder']}; border-radius: {r['xs']}px;"),
        ("QPushButton#stepButton:hover", f"background-color: {t['surfaceHover']}; border-color: {t['accent']};"),
        ("QPushButton#stepButton:pressed", f"background-color: {t['surfaceActive']};"),
        ("QPushButton#macroChipButton", f"background-color: {t['surfaceSunken']}; color: {t['textMuted']}; border: 1px solid {t['border']}; border-radius: 11px; padding: 1px 8px; min-height: 20px; max-height: 22px; font-size: {f['caption']}pt; font-weight: {WEIGHT['medium']};"),
        ('QPushButton#macroChipButton[hasSample="true"]', f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border: 1px solid {t['controlBorder']};"),
        ("QPushButton#macroChipButton:hover", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accent']};"),
        ("QPushButton#macroChipButton:pressed", f"background-color: {t['surfaceActive']}; color: {t['text']}; border-color: {t['accentPressed']};"),
        ("QLabel#macroPreviewLabel", f"background-color: {t['surfaceSunken']}; color: {t['text']}; border: 1px solid {t['border']}; border-left: 3px solid {t['accent']}; border-radius: {r['xs']}px; padding: {s['xs']}px {s['sm']}px; font-size: {f['caption']}pt;"),
        *_input_rules(text_sels, t, r["sm"], pad_input, extra=f"min-height: 20px; selection-background-color: {t['accent']}; selection-color: {t['textOnAccent']};", disabled_sel="QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled"),
        ('QLineEdit[readOnly="true"]', f"background-color: {t['surfaceSunken']};"),
        *_input_rules("QComboBox", t, r["sm"], pad_input, extra=f"padding-right: {s['xl']}px; min-height: 20px;", focus_sel="QComboBox:focus, QComboBox:on", hover=True, disabled_sel="QComboBox:disabled"),
        ("QComboBox QAbstractItemView", f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: {r['sm']}px; padding: {s['xs']}px; selection-background-color: {t['accentSoft']}; selection-color: {t['accentSoftText']}; outline: none;"),
        ("QComboBox#wipeLeftChoice, QComboBox#wipeRightChoice", f"padding: 0px {s['sm']}px; padding-right: {s['xl']}px; min-height: 0px;"),
        *_input_rules("QSpinBox, QDoubleSpinBox", t, r["sm"], f"{s['xs'] + 2}px 4px {s['xs'] + 2}px {s['sm']}px", extra=f"min-height: 20px; selection-background-color: {t['accent']}; selection-color: {t['textOnAccent']};", hover=True, disabled_sel="QSpinBox:disabled, QDoubleSpinBox:disabled"),
        ("QSpinBox QLineEdit, QDoubleSpinBox QLineEdit", "background: transparent; border: none; padding: 0 2px 0 6px; min-height: 0;"),
        (view_sels, f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: {r['sm']}px; outline: none; alternate-background-color: {t['surfaceSunken']}; selection-background-color: {t['accentSoft']}; selection-color: {t['accentSoftText']};"),
        ("QListView::item, QTreeView::item, QListWidget::item, QTreeWidget::item", f"padding: {s['xs'] + 2}px {s['sm']}px; border: none; margin: 0px;"),
        ("QListView::item:hover, QTreeView::item:hover, QListWidget::item:hover, QTreeWidget::item:hover", f"background-color: {t['surfaceHover']};"),
        ("QListView::item:selected, QTreeView::item:selected, QListWidget::item:selected, QTreeWidget::item:selected", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QListWidget#retouchFilmstrip::item", f"padding: 3px 4px; border-radius: {r['xs']}px;"),
        ("QPushButton#retouchStripNav", "padding: 0px; min-width: 32px; max-width: 32px;"),
        ("QHeaderView::section", f"background-color: {t['surfaceSunken']}; color: {t['textMuted']}; border: none; border-bottom: 1px solid {t['border']}; padding: {s['xs'] + 2}px {s['sm']}px; font-weight: {WEIGHT['medium']}; font-size: {f['caption']}pt;"),
        ("QTableCornerButton::section", f"background-color: {t['surfaceSunken']}; border: none;"),
        ("QGroupBox", f"background-color: {t['surface']}; border: 1px solid {t['border']}; border-radius: {r['md']}px; margin-top: {max(18, f['caption'] + 10)}px; padding: {s['sm']}px; font-weight: {WEIGHT['semibold']};"),
        ("QGroupBox::title", f"subcontrol-origin: margin; subcontrol-position: top left; top: 0px; left: {s['sm']}px; padding: 0 {s['xs']}px; color: {t['textMuted']}; background: transparent; font-size: {f['caption']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QCheckBox, QRadioButton", f"spacing: {s['sm']}px; background: transparent;"),
        ("QCheckBox::indicator, QRadioButton::indicator", f"width: 16px; height: 16px; border: 1px solid {t['controlBorder']};"),
        ("QCheckBox::indicator", f"background-color: {t['controlBg']}; border-radius: {r['xs']}px;"),
        ("QRadioButton::indicator", f"background: transparent; border: 1px solid {t['controlBorder']}; border-radius: 8px;"),
        ("QCheckBox::indicator:hover, QRadioButton::indicator:hover", f"border-color: {t['accent']};"),
        ("QCheckBox::indicator:checked", f'background-color: {t["accent"]}; border-color: {t["accent"]}; image: url("{check}");'),
        ("QRadioButton::indicator:checked", f'background-color: {t["accent"]}; border-color: {t["accent"]}; border-radius: 8px; image: url("{dot}");'),
        ("QCheckBox:disabled, QRadioButton:disabled", f"color: {t['textFaint']};"),
        ("QListWidget::indicator, QListView::indicator", f"width: 16px; height: 16px; border: 1px solid {t['controlBorder']}; border-radius: {r['xs']}px; background-color: {t['controlBg']}; margin-left: {s['xs']}px;"),
        ("QListWidget::indicator:hover, QListView::indicator:hover", f"border-color: {t['accent']};"),
        ("QListWidget::indicator:checked, QListView::indicator:checked", f'background-color: {t["accent"]}; border-color: {t["accent"]}; image: url("{check}");'),
        ("QSlider::groove:horizontal", f"height: 4px; background: {t['surfaceActive']}; border-radius: 2px;"),
        ("QSlider::sub-page:horizontal", f"background: {t['accent']}; border-radius: 2px;"),
        ("QSlider::handle:horizontal", f"background: {t['surface']}; border: 1px solid {t['borderStrong']}; width: 14px; height: 14px; margin: -6px 0; border-radius: 7px;"),
        ("QSlider::handle:horizontal:hover", f"border-color: {t['accent']};"),
        ("QSlider::handle:horizontal:pressed", f"background: {t['accentSoft']};"),
        ("QSlider::groove:horizontal:disabled", f"background: {t['controlDisabled']};"),
        ("QSlider::sub-page:horizontal:disabled", f"background: {t['borderStrong']};"),
        ("QSlider::handle:horizontal:disabled", f"background: {t['controlDisabled']}; border-color: {t['border']};"),
        *_progress_rules(t, r["xs"], 6, font_pt=f["caption"]),
        ("QTabWidget::pane", f"border: 1px solid {t['border']}; border-radius: {r['md']}px; background: {t['surface']}; top: -1px;"),
        ("QTabBar::tab", f"background: transparent; color: {t['textMuted']}; padding: {s['sm'] - 2}px {s['md']}px; border: none; border-bottom: 2px solid transparent; margin-right: 2px;"),
        ("QTabBar::tab:hover", f"color: {t['text']};"),
        ("QTabBar::tab:selected", f"color: {t['text']}; border-bottom: 2px solid {t['accent']}; font-weight: {WEIGHT['medium']};"),
        ("QDialog QTabBar::tab:hover", f"background: {t['surfaceHover']};"),
        ("QDialog QTabBar::tab:selected", f"background: {t['accentSoft']}; color: {t['accentSoftText']}; border-bottom: 2px solid {t['accent']}; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#settingsSection", f"color: {t['accentSoftText']}; font-weight: {WEIGHT['semibold']}; padding: {s['xs']}px 0; border-bottom: 1px solid {t['border']};"),
        ("QTreeWidget#commandResults::item", f"padding: {s['sm']}px;"),
        ("QTreeWidget#commandResults::item:selected", f"background: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QTreeWidget#commandResults::item:disabled", f"color: {t['textFaint']};"),
        ("QDialog QSplitter::handle:hover", f"background-color: {t['accent']};"),
        ("QDialog QSplitter::handle:horizontal", "width: 4px;"),
        ("QDialog QSplitter::handle:vertical", "height: 4px;"),
        ("QScrollBar:vertical", "background: transparent; width: 10px; margin: 2px;"),
        ("QScrollBar:horizontal", "background: transparent; height: 10px; margin: 2px;"),
        ("QScrollBar::handle:vertical, QScrollBar::handle:horizontal", f"background: {t['borderStrong']}; border-radius: 5px; min-height: 24px; min-width: 24px;"),
        ("QScrollBar::handle:hover", f"background: {t['textFaint']};"),
        ("QScrollBar::add-line, QScrollBar::sub-line", "height: 0; width: 0; border: none;"),
        ("QScrollBar::add-page, QScrollBar::sub-page", "background: transparent;"),
        ("QStatusBar", f"background-color: {t['surface']}; color: {t['textMuted']}; border-top: 1px solid {t['border']}; font-size: {f['caption']}pt;"),
        ("QStatusBar::item", "border: none;"),
        ("QStatusBar QLabel", f"color: {t['textMuted']}; font-size: {f['caption']}pt;"),
        ("QStatusBar QPushButton", f"background-color: transparent; color: {t['accentSoftText']}; border: none; border-radius: {r['xs']}px; padding: 1px 6px; min-height: 18px; font-size: {f['caption']}pt;"),
        ("QStatusBar QPushButton:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
        ("QStatusBar QPushButton:pressed", f"background-color: {t['surfaceActive']};"),
        ("QStatusBar QPushButton:disabled", f"background-color: transparent; color: {t['textFaint']};"),
        ("QLabel", "background: transparent;"),
        ("QLabel:disabled, QWidget:disabled", f"color: {t['textFaint']};"),
        ("QLabel#sectionLabel", f"color: {t['textFaint']}; font-size: {f['caption']}pt; font-weight: {WEIGHT['semibold']}; letter-spacing: 0.6px;"),
        ("QLabel#metricValue", f"color: {t['text']}; font-size: {f['display']}pt; font-weight: {WEIGHT['bold']};"),
        ("QLabel#retouchZoom", f"color: {t['text']}; font-size: {f['subtitle']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#mutedLabel", f"color: {t['textMuted']}; font-size: {f['caption']}pt;"),
        ("QLabel#errorLabel", f"color: {t['danger']};"),
        ("QLabel#acceleratorStatus", f"color: {t['text']}; font-size: {f['title']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#batchDropArea", f"background: {t['surfaceSunken']}; border: 1px dashed {t['borderStrong']}; border-radius: {r['md']}px; color: {t['textMuted']};"),
        ("QLabel#labelPreview", f"background-color: {t['canvas']}; color: {t['canvasText']};"),
        ("QLabel#depthPreview", f"background-color: {t['inspectionCanvas']}; border: 1px solid {t['border']}; color: {t['canvasText']};"),
        ("QFrame#card", f"background-color: {t['surface']}; border: 1px solid {t['border']}; border-radius: {r['md']}px;"),
        ("QFrame#rightPanel", f"background-color: {t['surface']}; border-left: 1px solid {t['border']};"),
        ("QWidget#dialogButtonBar", f"background-color: {t['surface']}; border-top: 1px solid {t['border']};"),
        ("QFrame#statusPanel", f"background-color: {t['surfaceSunken']}; border-top: 1px solid {t['border']};"),
        ("QFrame#statusPanel QLabel", f"color: {t['textMuted']}; font-size: {f['body']}pt; font-family: {_UI_FONT};"),
        *_surface_button_rules("QPushButton#secondaryButton", t, r["sm"], pad_btn),
        ("QPushButton#iconActionButton", f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['controlBorder']}; border-radius: {r['sm']}px; padding: 0px; min-width: 34px; max-width: 34px; min-height: 34px; max-height: 34px;"),
        ("QPushButton#iconActionButton:hover", f"background-color: {t['surfaceHover']}; border-color: {t['borderStrong']};"),
        ("QPushButton#iconActionButton:pressed", f"background-color: {t['surfaceActive']};"),
        ('QPushButton#iconActionButton:checked, QPushButton#iconActionButton[activeIndicator="true"]', f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accent']};"),
        ("QPushButton#iconActionButton:disabled", f"background-color: {t['controlDisabled']}; color: {t['textFaint']}; border-color: {t['border']};"),
        ("QToolButton#paramDisclosureButton", f"background-color: {t['controlBg']}; color: {t['textMuted']}; border: 1px solid {t['controlBorder']}; border-radius: {r['sm']}px; padding: 4px 8px; min-height: 22px; font-size: {f['caption']}pt; font-weight: {WEIGHT['medium']};"),
        ("QToolButton#paramDisclosureButton:hover", f"background-color: {t['surfaceHover']}; color: {t['text']}; border-color: {t['borderStrong']};"),
        ("QToolButton#paramDisclosureButton:checked", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accent']};"),
        ("QPushButton#commandFinderPill, QPushButton#contextHelpBeacon", f"background-color: {t['surfaceHover']}; color: {t['textMuted']}; border: 1px solid {t['borderStrong']}; border-radius: 11px; padding: 0px; min-height: 22px; font-size: {f['caption']}pt; font-weight: {WEIGHT['medium']};"),
        ("QPushButton#commandFinderPill:hover, QPushButton#contextHelpBeacon:hover", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accent']};"),
        ("QPushButton#commandFinderPill:pressed, QPushButton#contextHelpBeacon:pressed", f"background-color: {t['surfaceActive']}; color: {t['text']}; border-color: {t['borderStrong']};"),
        ("QPushButton#contextHelpBeacon:checked", f"background-color: {t['accent']}; color: {t['textOnAccent']}; border-color: {t['accent']};"),
        ('QSpinBox[compactSpin="true"], QDoubleSpinBox[compactSpin="true"]', "padding: 2px 3px 2px 6px; min-height: 18px; max-height: 26px;"),
        ("QFrame#listCard", f"background-color: {t['surface']}; border: 1px solid {t['borderStrong']}; border-radius: {r['sm']}px;"),
        ("QFrame#listCard QListWidget", f"background: transparent; border: none; padding: {s['xs']}px;"),
        *_list_item_rules("QFrame#listCard QListWidget", t, r["xs"], s, hover_accent=True),
        ("QFrame#divider", f"background-color: {t['border']}; max-height: 1px; border: none;"),
        ("QWidget#badge", f"border-radius: {r['pill']}px; padding: 1px {s['sm']}px;"),
        ("FlowPanel", "background: transparent;"),
        ("ElidingButton", "padding-left: 5px; padding-right: 5px;"),
        ('QSpinBox[hideSpinButtons="true"]', "padding-right: 8px;"),
        ('QSpinBox[hideSpinButtons="true"]::up-button, QSpinBox[hideSpinButtons="true"]::down-button', "width: 0px; height: 0px; border: none;"),
        ('QSpinBox[hideSpinButtons="true"]::up-arrow, QSpinBox[hideSpinButtons="true"]::down-arrow', "image: none; width: 0px; height: 0px;"),
        ('QCheckBox[retouchCompactOption="true"], QRadioButton[retouchCompactOption="true"]', "padding: 0; margin: 0; spacing: 0;"),
        ('QLabel[overlayState="failed"]', f"color: {t['danger']};"),
        ("QLabel#welcomeHeading", f"font-size: {f['title']}pt; font-weight: {WEIGHT['bold']};"),
        ("QFrame#welcomeStepCard", f"background-color: {t['surfaceSunken']}; border: 1px solid {t['border']}; border-radius: {r['md']}px;"),
        ("QLabel#welcomeStepTitle", f"color: {t['text']}; font-weight: {WEIGHT['semibold']}; background: transparent;"),
        ("QLabel#welcomeStepDesc", f"color: {t['textMuted']}; background: transparent;"),
        ("QFrame#devStatusCard", f"background-color: {t['surfaceSunken']}; border: 1px solid {t['border']}; border-radius: 8px;"),
        ("QLabel#devStatusBadge", f"background-color: {t['surfaceHover']}; color: {t['textMuted']}; border: 1px solid {t['borderStrong']}; border-radius: 6px; padding: 2px 10px; font-weight: 600;"),
        ('QLabel#devStatusBadge[devUnlocked="true"]', f"background-color: {t['successSoft']}; color: {t['success']}; border: 1px solid {t['success']};"),
        ("QLabel#devStatusDetail", f"color: {t['textMuted']};"),
        ('QLabel#devStatusDetail[devUnlocked="true"]', f"color: {t['text']};"),
        ('QLabel#lbl_developer_feedback', f"color: {t['textMuted']};"),
        ('QLabel#lbl_developer_feedback[devTone="success"]', f"color: {t['success']};"),
        ('QLabel#lbl_developer_feedback[devTone="danger"]', f"color: {t['danger']};"),
        ("QWidget#updateBanner", f"background-color: {t['accentSoft']}; border-bottom: 1px solid {t['accentSoftText']};"),
        ("QLabel#updateBannerText", f"color: {t['text']}; background: transparent;"),
        ("QLabel#updateBannerHint", f"color: {t['textMuted']}; background: transparent;"),
        ("QPushButton#updateBannerClose", f"background: transparent; border: none; font-size: 15px; padding: 0; color: {t['text']};"),
        ("QPushButton#updateBannerClose:hover", f"background: {t['surfaceActive']}; border-radius: 11px;"),
        ("QLabel#gallery_screensaver_toast", f"background-color: {rgba(PALETTES['dark']['bg'], 0.72)}; color: {PALETTES['dark']['text']}; border: 1px solid {rgba(PALETTES['dark']['borderStrong'], 0.65)}; border-radius: {RADIUS['pill']}px; padding: 6px 16px; font-size: {FONT['body']}pt; font-weight: {WEIGHT['medium']};"),
    ]
    return _rules(entries) + "\n" + arrow_qss(theme)


GLOBAL_DARK_STYLE = build_stylesheet("dark")
LIGHT_STYLE = build_stylesheet("light")
LIGHT_APP_STYLE = LIGHT_STYLE


def get_theme_style(theme: str = "dark", *, font_size=FONT["body"]) -> str:
    return build_stylesheet(theme, font_size=font_size)


def get_app_light_style() -> str:
    return LIGHT_APP_STYLE


def _message_box_qss(theme: str, font_size=FONT["body"]) -> str:
    t, r, s, f = palette(theme), RADIUS, SPACE, ui_font_sizes(font_size)
    button = "QMessageBox QPushButton"
    primary = f'{button}[confirmationPrimary="true"]'
    secondary = f'{button}[confirmationPrimary="false"]'
    return _rules([
        _dialog_base_rule("QMessageBox", t, f["body"]),
        ("QMessageBox QLabel", f"color: {t['text']}; background: transparent;"),
        *_surface_button_rules(button, t, r["sm"], f"{s['xs'] + 2}px {s['lg']}px", extra="min-width: 72px;", include_pressed=False, include_disabled=False, focus=True),
        (f"{button}:default, {primary}", f"background-color: {t['accent']}; color: {t['textOnAccent']}; border-color: transparent;"),
        (f"{button}:default:hover, {primary}:hover", f"background-color: {t['accentHover']};"),
        (f"{secondary}:default", f"background-color: {t['surface']}; color: {t['text']}; border-color: {t['controlBorder']};"),
        (f"{secondary}:default:hover", f"background-color: {t['surfaceHover']};"),
        (f"{secondary}:focus", f"border-color: {t['borderFocus']}; outline: none;"),
    ])


def _add_label_dialog_qss(theme: str, font_size=FONT["body"]) -> str:
    """Style for the add-label dialog in controllers/label_manager.py."""
    t, r, s, f = palette(theme), RADIUS, SPACE, ui_font_sizes(font_size)
    return _rules([
        _dialog_base_rule("QDialog", t, f["body"]),
        *_input_rules("QDialog QLineEdit, QDialog QComboBox", t, r["sm"], f"{s['xs']}px {s['sm']}px", extra="min-height: 20px;"),
        ("QDialog QComboBox QAbstractItemView", f"background-color: {t['surface']}; color: {t['text']}; selection-background-color: {t['accent']}; selection-color: {t['textOnAccent']};"),
        *_surface_button_rules("QDialog QPushButton", t, r["sm"], f"{s['xs'] + 2}px {s['lg']}px", extra="min-height: 26px;", include_pressed=False, include_disabled=False),
        ("QDialog QPushButton#previewNavButton", "padding: 0px; min-width: 30px; font-weight: bold;"),
        ("QDialog QCheckBox", f"color: {t['text']}; spacing: {s['sm']}px;"),
        ("QFrame#labelPreviewCanvas", f"background: {t['canvas']}; border: 1px solid {t['border']}; border-radius: {r['sm']}px;"),
        ("QLabel#mutedLabel", f"color: {t['textMuted']};"),
        ("QLabel#labelError", f"color: {t['danger']};"),
        ("QPushButton:checked", f"background: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QPushButton#primaryButton:enabled", f"background: {t['accent']}; color: {t['textOnAccent']};"),
        ("QPushButton#primaryButton:enabled:hover", f"background: {t['accentHover']};"),
        ("QPushButton:focus", f"border-color: {t['borderFocus']};"),
        ("QPushButton:disabled", f"background: {t['controlDisabled']}; color: {t['textFaint']};"),
    ])


ADD_LABEL_DIALOG_STYLE = _add_label_dialog_qss("dark")
ADD_LABEL_DIALOG_STYLE_LIGHT = _add_label_dialog_qss("light")


def get_add_label_dialog_style(theme: str) -> str:
    if CURRENT_FONT_SIZE != FONT["body"] or theme == "gray":
        return _add_label_dialog_qss(theme, CURRENT_FONT_SIZE)
    return ADD_LABEL_DIALOG_STYLE_LIGHT if theme == "light" else ADD_LABEL_DIALOG_STYLE


def environment_report_qss(family: str) -> str:
    """Monospace font for the environment report text view."""
    safe = family.replace("\\", "\\\\").replace('"', '\\"')
    return _rules([("QTextEdit#environmentReport", f'font-family: "{safe}";')])


def label_color_swatch_qss(red: int, green: int, blue: int) -> str:
    """QSS for the add-label dialog's background and font color swatches."""
    dark_text = (red * 299 + green * 587 + blue * 114) / 1000 > 150
    text_color = FIXED["contrastDark"] if dark_text else FIXED["contrastLight"]
    return _rules([("QPushButton#labelColorSwatch:enabled", f"background-color: rgb({red}, {green}, {blue}); color: {text_color};")])


def depth_color_swatch_qss(hex_color: str, text_color: str) -> str:
    """QSS for a custom depth-map color stop swatch."""
    return _rules([("QPushButton#depthColorSwatch", f"background: {hex_color}; color: {text_color};")])


def font_preview_qss(role: str, points: int) -> str:
    """QSS for a font-size preview line, keyed by dynamic property fontPreview."""
    size = ui_font_sizes(points)[role]
    weight = f" font-weight: {WEIGHT['semibold']};" if role == "title" else ""
    return _rules([(f'QLabel[fontPreview="{role}"]', f"font-size: {size}pt;{weight}")])


MESSAGE_BOX_STYLE_DARK = _message_box_qss("dark")


def _progress_qss(theme: str) -> str:
    t, r, s = palette(theme), RADIUS, SPACE
    return _rules([
        _dialog_base_rule("QProgressDialog", t),
        ("QProgressDialog QLabel", f"color: {t['text']};"),
        *_surface_button_rules("QProgressDialog QPushButton", t, r["sm"], f"{s['xs'] + 2}px {s['lg']}px", include_pressed=False, include_disabled=False),
        *_progress_rules(t, r["xs"], 8),
    ])


PROGRESS_DIALOG_STYLE_DARK = _progress_qss("dark")


def _combo_qss(theme: str) -> str:
    t, r, s = palette(theme), RADIUS, SPACE
    return _rules([
        ("QComboBox", f"background-color: {t['controlBg']}; color: {t['text']}; border: 1px solid {t['controlBorder']}; border-radius: {r['sm']}px; padding: {s['xs'] + 2}px {s['sm']}px; padding-right: {s['xl']}px;"),
        ("QComboBox QAbstractItemView", f"background-color: {t['surface']}; color: {t['text']}; selection-background-color: {t['accentSoft']}; selection-color: {t['accentSoftText']};"),
    ]) + "\n" + arrow_qss(theme)


WHITE_COMBOBOX_STYLE = _combo_qss("light")


def _list_qss(theme: str) -> str:
    t, r, s = palette(theme), RADIUS, SPACE
    return _rules([
        ("QListWidget", f"background-color: {t['surface']}; border: 1px solid {t['border']}; border-radius: {r['sm']}px; padding: {s['xs']}px;"),
        *_list_item_rules("QListWidget", t, r["xs"], s),
    ])


SOURCE_LIST_STYLE = _list_qss("dark")
OUTPUT_LIST_STYLE = SOURCE_LIST_STYLE


def _help_button_qss(theme: str) -> str:
    t = palette(theme)
    return _rules([
        ("QPushButton#helpButton", f"background-color: {t['surfaceHover']}; color: {t['textMuted']}; border: 1px solid {t['controlBorder']}; border-radius: {RADIUS['pill']}px; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['semibold']}; padding: 0; min-width: 26px; max-width: 26px; min-height: 26px; max-height: 26px;"),
        ("QPushButton#helpButton:hover", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
    ])


_HELP_BUTTON_STYLES = {theme: _help_button_qss(theme) for theme in PALETTES}
HELP_BUTTON_STYLE_DARK = _HELP_BUTTON_STYLES["dark"]
HELP_BUTTON_STYLE = HELP_BUTTON_STYLE_DARK


def help_button_style(theme: str = None) -> str:
    """Inline style for the small round "?" button, for the active theme."""
    return _HELP_BUTTON_STYLES.get(theme or CURRENT_THEME, HELP_BUTTON_STYLE_DARK)


_DARK = palette("dark")
HOVER_HIGHLIGHT_BUTTON_STYLE = _rules([
    ("QPushButton", f"background-color: {_DARK['surface']}; color: {_DARK['text']}; border: 1px solid {_DARK['controlBorder']}; border-radius: {RADIUS['sm']}px; padding: 6px 14px;"),
    ("QPushButton:hover", f"background-color: {_DARK['accent']}; color: {_DARK['textOnAccent']}; border-color: transparent;"),
])

DIALOG_CONTROL_DARK_QSS = _rules([
    ("QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QLineEdit, QTextEdit", f"background-color: {_DARK['controlBg']}; color: {_DARK['text']}; border: 1px solid {_DARK['controlBorder']}; border-radius: {RADIUS['sm']}px; padding: 4px; selection-background-color: {_DARK['accent']};"),
    *_surface_button_rules("QPushButton", _DARK, RADIUS["sm"], "6px 16px", include_pressed=False, include_disabled=False),
    ("QCheckBox", f"color: {_DARK['text']};"),
    ("QCheckBox::indicator", "width: 16px; height: 16px;"),
]) + "\n" + arrow_qss("dark")

PRIMARY_BLUE = palette("light")["accent"]
CURRENT_THEME = "dark"
CURRENT_FONT_SIZE = FONT["body"]
CURRENT_MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE_DARK


def get_message_box_style(theme: str) -> str:
    return _message_box_qss(theme, CURRENT_FONT_SIZE)


def get_progress_dialog_style(theme: str) -> str:
    return _progress_qss(theme)


MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE_DARK
PROGRESS_DIALOG_STYLE = PROGRESS_DIALOG_STYLE_DARK
WARNING_MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE_DARK
ERROR_MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE_DARK
SUCCESS_MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE_DARK


def set_current_theme(theme: str, *, font_size=FONT["body"]) -> None:
    global CURRENT_THEME, CURRENT_FONT_SIZE, CURRENT_MESSAGE_BOX_STYLE
    global MESSAGE_BOX_STYLE, PROGRESS_DIALOG_STYLE
    global WARNING_MESSAGE_BOX_STYLE, ERROR_MESSAGE_BOX_STYLE, SUCCESS_MESSAGE_BOX_STYLE
    CURRENT_THEME = theme if theme in PALETTES else "dark"
    CURRENT_FONT_SIZE = font_size
    CURRENT_MESSAGE_BOX_STYLE = get_message_box_style(CURRENT_THEME)
    MESSAGE_BOX_STYLE = CURRENT_MESSAGE_BOX_STYLE
    PROGRESS_DIALOG_STYLE = get_progress_dialog_style(CURRENT_THEME)
    WARNING_MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE
    ERROR_MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE
    SUCCESS_MESSAGE_BOX_STYLE = MESSAGE_BOX_STYLE


def tokens(theme: str = None) -> Dict[str, str]:
    """Colour tokens for the active theme (convenience for widgets)."""
    return palette(theme or CURRENT_THEME)


def widget_theme(widget) -> str:
    """Find the nearest owning widget's theme, including across dialogs."""
    from PyQt6 import sip

    while widget is not None and not sip.isdeleted(widget):
        theme = getattr(widget, "ui_theme", None)
        if theme in PALETTES:
            return theme
        widget = widget.parentWidget()
    return CURRENT_THEME


def community_dialog_qss(theme: str) -> str:
    c, f = palette(theme), ui_font_sizes(CURRENT_FONT_SIZE)
    return _rules([
        ("QDialog#communityDialog, QWidget#communityContent, QScrollArea#communityScroll", f"background: {c['bg']};"),
        ("QFrame#communityCard", f"background: {c['surface']}; border: 1px solid {c['border']}; border-radius: {RADIUS['lg']}px;"),
        ("QLabel#communityTitle", f"font-size: {f['display']}pt; font-weight: {WEIGHT['bold']}; color: {c['text']};"),
        ("QLabel#communitySection", f"font-size: {f['subtitle']}pt; font-weight: {WEIGHT['semibold']}; color: {c['text']};"),
        ("QLabel#communityMuted", f"color: {c['textMuted']};"),
        ("QLabel#communityAccent", f"color: {c['accentSoftText']};"),
        ("QLabel#communityLink", "border: 1px solid transparent;"),
        ("QLabel#communityLink:focus", f"border-color: {c['borderFocus']}; border-radius: {RADIUS['xs']}px;"),
        ('QLabel[qrCanvas="true"]', "background: white;"),
        ("QListWidget#communityNames", "background: transparent; border: none;"),
        ("QListWidget#communityNames::item", f"padding: {SPACE['sm']}px; border-radius: {RADIUS['sm']}px; background: {c['surfaceSunken']}; color: {c['text']};"),
        ("QListWidget#communityNames::item:selected", f"background: {c['accentSoft']}; color: {c['accentSoftText']};"),
    ])


def account_dialog_qss(theme: str) -> str:
    c, f = palette(theme), ui_font_sizes(CURRENT_FONT_SIZE)
    return _rules([
        ("QDialog#accountDialog", f"background: {c['bg']};"),
        ("QFrame#accountCard", f"background: {c['surface']}; border: 1px solid {c['border']}; border-radius: 18px;"),
        ("QLabel#accountHeading", f"color: {c['text']}; font-size: {f['display']}pt; font-weight: 700;"),
        ("QLabel#accountSubtitle, QLabel#accountSeparator", f"color: {c['textMuted']}; font-size: {f['body']}pt;"),
        ("QLabel#accountAgreement, QLabel#accountStatus", f"color: {c['textMuted']};"),
        ("QCheckBox#accountConsent::indicator", f"width: 16px; height: 16px; border: 2px solid {c['textMuted']}; border-radius: 4px; background: {c['controlBg']};"),
        ("QCheckBox#accountConsent::indicator:checked", f'background: {c["accent"]}; border-color: {c["accent"]}; image: url("{_ASSETS["check_white"]}");'),
        ("QPushButton#accountSocial", f"background: {c['surfaceHover']}; color: {c['text']}; border: 0; border-radius: 10px; min-height: 36px; font-weight: 600;"),
        ("QPushButton#accountSocial:hover", f"background: {c['surfaceActive']};"),
        ("QPushButton#accountEmail, QPushButton#primaryButton", f"background: {c['accent']}; color: {c['textOnAccent']}; border: 0; border-radius: 10px; min-height: 36px; font-weight: 600;"),
        ("QPushButton#accountEmail:hover, QPushButton#primaryButton:hover", f"background: {c['accentHover']};"),
        ("QPushButton#accountClose", f"background: transparent; color: {c['textMuted']}; border: 0; padding: 4px;"),
        ("QPushButton#accountClose:hover", f"color: {c['accent']};"),
        ("QPushButton#accountSocial:disabled, QPushButton#accountEmail:disabled, QPushButton#primaryButton:disabled", f"background: {c['controlDisabled']}; color: {c['textFaint']};"),
        ("QLineEdit#accountEmailInput", f"background: {c['controlBg']}; color: {c['text']}; border: 1px solid {c['controlBorder']}; border-radius: 10px; padding: 0 14px; min-height: 36px;"),
        ("QLineEdit#accountEmailInput:focus", f"border: 1px solid {c['accent']};"),
    ])


def render_substacks_qss(theme: str) -> str:
    t, f = palette(theme), ui_font_sizes(CURRENT_FONT_SIZE)
    return _rules([
        ("QDialog#renderSubstacksDialog", f"background-color: {t['bg']}; color: {t['text']};"),
        ("QLabel#substackDialogTitle", f"color: {t['text']}; font-size: {f['title']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QFrame#substackDivider", f"color: {t['border']}; background-color: {t['border']}; max-height: 1px; margin: {SPACE['xs']}px 0;"),
        ("QLabel#substackSummaryPill", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border: 1px solid {t['border']}; border-radius: {RADIUS['sm']}px; padding: {SPACE['xs']}px {SPACE['sm']}px; font-weight: {WEIGHT['medium']};"),
        ("QListWidget#substackPreviewList", f"background-color: {t['surfaceSunken']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: {RADIUS['sm']}px; padding: {SPACE['xs']}px;"),
        ("QListWidget#substackPreviewList::item", f"padding: {SPACE['xs']}px {SPACE['sm']}px; border-bottom: 1px solid {t['border']};"),
    ])


def watch_folder_qss(theme: str) -> str:
    t, f = palette(theme), ui_font_sizes(CURRENT_FONT_SIZE)
    return _rules([
        ("QDialog#watchFolderDialog", f"background-color: {t['bg']}; color: {t['text']};"),
        ("QDialog#watchFolderDialog QScrollArea#watchConfigScroll, QDialog#watchFolderDialog QWidget#watchConfigContent", "background: transparent; border: none;"),
        ("QDialog#watchFolderDialog QLabel#watchTitleLabel", f"color: {t['text']}; font-size: {f['title']}pt; font-weight: {WEIGHT['semibold']}; background: transparent;"),
        ("QDialog#watchFolderDialog QLabel#watchCountBadge", f"color: {t['textMuted']}; background-color: {t['surfaceSunken']}; border: 1px solid {t['border']}; border-radius: 10px; padding: 4px 12px; font-weight: 500;"),
        ("QLabel#watchStatusBadge", f"color: {t['textMuted']}; background-color: {t['surfaceActive']}; border: 1px solid {t['border']}; border-radius: 10px; padding: 4px 12px; font-weight: 600;"),
        ('QLabel#watchStatusBadge[watchActive="true"]', f"color: {t['accentSoftText']}; background-color: {t['accentSoft']}; border: 1px solid {t['accent']};"),
    ])


def timeseries_compare_qss(theme: str) -> str:
    t = palette(theme)
    return _rules([
        ("QDialog#timeseriesCompareDialog", f"background-color: {t['bg']}; color: {t['text']};"),
        ("QFrame#tsPathsCard, QFrame#tsControlCard", f"background-color: {t['surface']}; border: 1px solid {t['border']}; border-radius: {RADIUS['md']}px;"),
        ('QLineEdit#tsPathInput[dropActive="true"]', f"background-color: {t['accentSoft']}; border: 2px dashed {t['accent']}; color: {t['accentSoftText']};"),
        ("QScrollArea#tsPathChipsScroll, QWidget#tsPathChipsContainer", "background: transparent;"),
        ("QFrame#tsPathChip", f"background-color: {t['accentSoft']}; border: 1px solid {t['border']}; border-radius: {RADIUS['sm']}px;"),
        ("QLabel#tsPathChipLabel", f"color: {t['accentSoftText']}; background: transparent; font-size: {FONT['caption']}pt;"),
        ("QToolButton#tsPathChipClose", f"background: transparent; border: none; color: {t['accentSoftText']}; padding: 0 2px; font-weight: {WEIGHT['semibold']};"),
        ("QToolButton#tsPathChipClose:hover", f"background-color: {t['surfaceActive']}; border-radius: 3px; color: {t['text']};"),
    ])


def onboarding_coach_qss(theme: str) -> str:
    t = palette(theme)
    return _rules([
        ("QFrame#onboardingCoachCard", f"background-color: {t['surface']}; border: 2px solid {t['accent']}; border-radius: {RADIUS['md']}px;"),
        ("QLabel#onboardingStepBadge", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-radius: {RADIUS['sm']}px; padding: 2px 8px; font-weight: {WEIGHT['semibold']}; font-size: 8.5pt;"),
        ("QLabel#onboardingTitle", f"color: {t['text']}; font-size: 11.5pt; font-weight: {WEIGHT['bold']};"),
        ("QLabel#onboardingBody", f"color: {t['textMuted']}; font-size: 9.5pt;"),
        ("QLabel#onboardingShortcuts", f"background-color: {t['surfaceSunken']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: {RADIUS['sm']}px; padding: 8px 10px; font-size: 8.5pt;"),
        ("QLabel#onboardingHintPill", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-radius: {RADIUS['sm']}px; padding: 5px 8px; font-size: 8.5pt; font-weight: {WEIGHT['semibold']};"),
        ('QLabel#onboardingHintPill[completed="true"]', f"background-color: {t['successSoft']}; color: {t['success']};"),
        ("QPushButton#onboardingCloseBtn", f"background: transparent; color: {t['textMuted']}; border: none; border-radius: 11px; font-size: 12pt; font-weight: {WEIGHT['semibold']}; padding: 0; min-height: 22px;"),
        ("QPushButton#onboardingCloseBtn:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
        ("QPushButton#onboardingSkipBtn", f"background: transparent; color: {t['textMuted']}; border: none; padding: 4px 6px;"),
        ("QPushButton#onboardingSkipBtn:hover", f"color: {t['text']};"),
        ('QWidget[tourDot="active"]', f"background-color: {t['accent']}; border-radius: 3px; border: none;"),
        ('QWidget[tourDot="complete"]', f"background-color: {t['success']}; border-radius: 3px; border: none;"),
        ('QWidget[tourDot="pending"]', f"background-color: {t['borderStrong']}; border-radius: 3px; border: none;"),
    ])


def danmaku_popover_qss(theme: str) -> str:
    p = palette(theme)
    bg = rgba(p["surface"], 0.96 if theme == "light" else 0.94)
    return _rules([
        ("QFrame#danmaku_action_popover", f"background-color: {bg}; border: 1px solid {p['borderStrong']}; border-radius: {RADIUS['md']}px;"),
        ("QLabel#danmakuPopoverPreview", f"color: {p['text']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['medium']}; background: transparent;"),
        ("QLabel#danmakuPopoverOriginal, QLabel#danmakuReportTitle", f"color: {p['textMuted']}; font-size: {FONT['caption']}pt; background: transparent;"),
        ("QScrollArea#danmakuReportPanel, QWidget#danmakuReportOptions", "background: transparent;"),
        ("QPushButton", f"background-color: {p['surfaceHover']}; color: {p['text']}; border: 1px solid {p['border']}; border-radius: {RADIUS['sm']}px; padding: 3px 8px; font-size: {FONT['caption']}pt;"),
        ("QPushButton:hover", f"background-color: {p['surfaceActive']};"),
        ("QPushButton#btn_danmaku_upvote:checked", f"background-color: {p['accent']}; color: {p['textOnAccent']}; border-color: {p['accent']};"),
        ("QPushButton#btn_danmaku_downvote:checked", f"background-color: {p['danger']}; color: {p['textOnAccent']}; border-color: {p['danger']};"),
        ("QPushButton#danmakuPopoverClose", f"background: transparent; border: none; color: {p['textMuted']}; padding: 0;"),
        ("QPushButton#danmakuPopoverClose:hover", f"color: {p['text']};"),
    ])


def danmaku_composer_qss(theme: str) -> str:
    p = palette(theme)
    bg = rgba(p["surface"], 0.96 if theme == "light" else 0.92)
    return _rules([
        ("QFrame#gallery_danmaku_composer", f"background-color: {bg}; border: 1px solid {p['borderStrong']}; border-radius: {RADIUS['md']}px;"),
        ("QLineEdit#gallery_danmaku_input", f"background-color: {p['controlBg']}; color: {p['text']}; border: 1px solid {p['controlBorder']}; border-radius: {RADIUS['sm']}px; padding: 4px 8px; font-size: {FONT['body']}pt;"),
        ("QLineEdit#gallery_danmaku_input:focus", f"border-color: {p['borderFocus']};"),
        ("QLabel#danmakuCharCounter", f"color: {p['textMuted']}; font-size: {FONT['caption']}pt; background: transparent;"),
        ("QLabel#danmakuCooldownLabel", f"color: {p['warning']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['semibold']}; background: transparent;"),
        ("QPushButton#btn_danmaku_send", f"background-color: {p['accent']}; color: {p['textOnAccent']}; border: none; border-radius: {RADIUS['sm']}px; padding: 4px 10px; font-weight: {WEIGHT['semibold']};"),
        ("QPushButton#btn_danmaku_send:disabled", f"background-color: {p['controlDisabled']}; color: {p['textFaint']};"),
        ("QPushButton#btn_danmaku_cancel, QPushButton#btn_danmaku_all_comments", f"background-color: {p['surfaceHover']}; color: {p['text']}; border: 1px solid {p['border']}; border-radius: {RADIUS['sm']}px; padding: 4px 8px;"),
    ])


def gallery_comment_drawer_qss(theme: str) -> str:
    p = palette(theme)
    bg = rgba(p["surface"], 0.96 if theme == "light" else 0.94)
    card_bg = rgba(p["surfaceHover"], 0.90 if theme == "light" else 0.85)
    return _rules([
        ("QFrame#gallery_comment_drawer", f"background-color: {bg}; border-left: 1px solid {p['borderStrong']}; border-radius: {RADIUS['md']}px;"),
        ("QScrollArea#commentDrawerScroll, QScrollArea#commentDrawerScroll > QWidget > QWidget", "background: transparent;"),
        ("QLabel#commentDrawerTitle", f"color: {p['text']}; font-size: {FONT['subtitle']}pt; font-weight: {WEIGHT['semibold']}; background: transparent;"),
        ("QLabel#commentAuthor", f"color: {p['text']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['semibold']}; background: transparent;"),
        ("QLabel#commentAuthorTag", f"background-color: {p['accentSoft']}; color: {p['accentSoftText']}; border-radius: {RADIUS['xs']}px; padding: 1px 5px; font-size: {FONT['caption']}pt;"),
        ("QLabel#commentBody", f"color: {p['text']}; font-size: {FONT['body']}pt; background: transparent;"),
        ("QLabel#commentEmpty", f"color: {p['textMuted']}; font-size: {FONT['body']}pt; background: transparent;"),
        ("QFrame#commentCard, QFrame#replyCard", f"background-color: {card_bg}; border: 1px solid {p['border']}; border-radius: {RADIUS['sm']}px;"),
        ("QPushButton", f"background: transparent; color: {p['textMuted']}; border: none; font-size: {FONT['caption']}pt; padding: 2px 4px;"),
        ("QPushButton:hover", f"color: {p['text']};"),
        ("QPushButton:checked", f"color: {p['accent']}; font-weight: {WEIGHT['semibold']};"),
    ])


def gallery_showcase_qss(theme: str) -> str:
    p, is_light = palette(theme), theme == "light"
    glass = rgba(p["surface"], 0.86) if is_light else rgba(p["bg"], 0.68)
    glass_hover = rgba(p["surfaceHover"], 0.94) if is_light else rgba(p["surfaceActive"], 0.85)
    slide_bg = rgba(p["surface"], 0.78) if is_light else rgba(p["bg"], 0.48)
    slide_hover = rgba(p["surfaceHover"], 0.95) if is_light else rgba(p["surfaceActive"], 0.85)
    accent, danger = p["accent"], p["danger"]
    return _rules([
        ("QLabel#gallery_source_badge", f"background-color: {glass}; color: {p['text']}; border: 1px solid {rgba(p['borderStrong'], 0.75 if is_light else 0.65)}; border-radius: {RADIUS['sm']}px; padding: 2px 8px; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QFrame#gallery_meta_panel, QFrame#gallery_action_bar", f"background-color: {glass}; border: 1px solid {rgba(p['borderStrong'], 0.75 if is_light else 0.55)}; border-radius: {RADIUS['md']}px;"),
        ("QPushButton#btn_gallery_author", f"background: transparent; color: {p['text']}; border: none; padding: 0; font-size: {FONT['subtitle']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QPushButton#btn_gallery_author:hover", f"color: {accent};"),
        ("QLabel#gallery_openfocus_badge", f"background-color: {rgba(accent, 0.14 if is_light else 0.16)}; color: {p['accentSoftText']}; border: 1px solid {rgba(accent, 0.40)}; border-radius: {RADIUS['xs']}px; padding: 1px 5px; font-size: 8pt; font-weight: {WEIGHT['medium']};"),
        ("QLabel#gallery_exif_summary", f"color: {p['textMuted']}; font-size: {FONT['caption']}pt; background: transparent;"),
        ("QFrame#gallery_action_bar QPushButton", f"background: transparent; color: {p['text']}; border: 1px solid transparent; border-radius: {RADIUS['sm']}px; padding: 4px 8px; font-size: {FONT['body']}pt;"),
        ("QFrame#gallery_action_bar QPushButton:hover", f"background-color: {glass_hover};"),
        ("QPushButton#btn_gallery_prev_slide, QPushButton#btn_gallery_next_slide", f"background-color: {slide_bg}; color: {p['text']}; border: 1px solid {rgba(p['borderStrong'], 0.68 if is_light else 0.42)}; border-radius: 18px; padding: 0;"),
        ("QPushButton#btn_gallery_prev_slide:hover, QPushButton#btn_gallery_next_slide:hover", f"background-color: {slide_hover}; border-color: {accent};"),
        ("QPushButton#btn_gallery_like:checked", f"color: {danger}; font-weight: {WEIGHT['semibold']};"),
    ])


def gallery_showcase_window_qss(theme: str) -> str:
    p, is_light = palette(theme), theme == "light"
    glass = rgba(p["surface"], 0.86) if is_light else rgba(p["bg"], 0.72)
    border_rule = f"1px solid {rgba(p['borderStrong'], 0.55)}" if is_light else "none"
    hover_bg = rgba(p["surfaceHover"] if is_light else p["surfaceActive"], 0.92)
    frame_border = rgba(p["borderStrong"], 0.70 if is_light else 0.50)
    return _rules([
        ("QWidget#gallery_showcase_window", f"background-color: {p['canvas']}; border: {border_rule};"),
        ("QFrame#gallery_window_controls, QFrame#galleryFusionStatusBar", f"background-color: {glass}; border: 1px solid {frame_border}; border-radius: {RADIUS['md']}px;"),
        ("QFrame#gallery_window_controls QPushButton", f"background: transparent; color: {p['textMuted']}; border: none; border-radius: {RADIUS['sm']}px; font-size: {FONT['body']}pt; padding: 0;"),
        ("QFrame#gallery_window_controls QPushButton:hover", f"color: {p['text']}; background-color: {hover_bg};"),
        ("QPushButton#btn_gallery_win_close:hover", f"color: {p['danger']}; background-color: {rgba(p['danger'], 0.20)};"),
        ("QLabel#galleryFusionStatusLabel", f"color: {p['text']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['medium']}; background: transparent;"),
        ("QProgressBar#galleryFusionProgress", f"background: {p['bg']}; border: none; border-radius: 3px;"),
        ("QProgressBar#galleryFusionProgress::chunk", f"background: {p['accent']}; border-radius: 3px;"),
        ("QPushButton#btn_gallery_return_workspace", f"background: transparent; color: {p['text']}; border: none; border-radius: {RADIUS['sm']}px; padding: 3px 10px; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['medium']};"),
        ("QPushButton#btn_gallery_return_workspace:hover", f"color: {p['text']}; background-color: {hover_bg};"),
        ('QPushButton#btn_gallery_return_workspace[primary="true"]', f"background-color: {p['accent']}; color: {p['textOnAccent']}; border: none; padding: 3px 12px; font-weight: {WEIGHT['semibold']};"),
        ('QPushButton#btn_gallery_return_workspace[primary="true"]:hover', f"background-color: {p['accentHover']};"),
    ])
