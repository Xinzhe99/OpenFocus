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

from utils.design_tokens import FONT, PALETTES, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes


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

_UI_FONT = '"PingFang SC", "Helvetica Neue", "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif'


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
        ("QComboBox::drop-down", "subcontrol-origin: border; subcontrol-position: top right; width: 26px; top: 1px; right: 2px; bottom: 1px; border: none; background: transparent;"),
        ("QComboBox::down-arrow", f'image: url("{down}"); width: 10px; height: 10px;'),
        (spin_btn(), f"subcontrol-origin: border; width: 20px; background-color: {bg}; border: none; border-left: 1px solid {bd};"),
        ("QSpinBox::up-button, QDoubleSpinBox::up-button", f"subcontrol-position: top right; top: 1px; right: 1px; border-top-right-radius: {r['sm'] - 1}px;"),
        ("QSpinBox::down-button, QDoubleSpinBox::down-button", f"subcontrol-position: bottom right; bottom: 1px; right: 1px; border-bottom-right-radius: {r['sm'] - 1}px;"),
        (spin_btn(":hover"), f"background-color: {hover};"),
        (spin_btn(":pressed"), f"background-color: {t['accentSoft']};"),
        (spin_btn(":disabled"), f"background-color: {t['controlDisabled']}; border-color: {t['border']};"),
        ("QSpinBox::up-arrow, QDoubleSpinBox::up-arrow", f'image: url("{plus}"); width: 9px; height: 9px;'),
        ("QSpinBox::down-arrow, QDoubleSpinBox::down-arrow", f'image: url("{minus}"); width: 9px; height: 9px;'),
        *_surface_button_rules("QToolButton", t, r["xs"], "2px 6px", include_disabled=False),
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

    pad_btn, pad_input = f"0px {s['lg'] - 2}px", f"0px {s['md'] - 2}px"
    text_sels = "QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser"
    view_sels = "QListView, QTreeView, QTableView, QListWidget, QTreeWidget, QTableWidget"

    # Menus require explicit opaque fills on QMenu and QMenu::item (and no
    # border-radius on QMenu) because base QWidget is transparent.
    entries: list[tuple[str, str]] = [
        ("QWidget", f"color: {t['text']}; font-family: {_UI_FONT}; font-size: {f['body']}pt; background: transparent;"),
        ("QMainWindow, QDialog", f"background-color: {t['bg']};"),
        ("QMainWindow > QWidget", f"background-color: {t['bg']};"),
        ("QToolTip", f"background-color: {t['tooltipBg']}; color: {t['tooltipText']}; border: 1px solid {t['tooltipBorder']}; border-radius: 0px; padding: 3px 7px; font-size: {max(8, f['caption'])}pt;"),
        ("QSplitter::handle", "background-color: transparent;"),
        ("QSplitter::handle:hover", f"background-color: {t['borderStrong']};"),
        ("QSplitter::handle:horizontal", "width: 6px;"),
        ("QSplitter::handle:vertical", "height: 6px;"),
        ("QMenuBar", f"background-color: {t['bg']}; color: {t['text']}; border: none; padding: 2px {s['sm']}px;"),
        ("QMenuBar::item", f"background: transparent; padding: 4px {s['sm'] + 2}px; border-radius: {r['xs']}px;"),
        ("QMenuBar::item:selected", f"background-color: {t['surfaceHover']};"),
        ("QMenuBar::item:pressed", f"background-color: {t['surfaceActive']};"),
        ("QMenuBar::item:disabled", f"color: {t['textFaint']}; background-color: transparent;"),
        ("QMenu", f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['borderStrong']}; border-radius: {r['md']}px; padding: {s['sm']}px;"),
        ("QMenu::item", f"padding: {s['sm']}px {s['xl']}px {s['sm']}px {s['md']}px; background-color: transparent; padding-right: {s['2xl']}px; border-radius: {r['xs']}px; margin: 1px {s['xs']}px;"),
        ("QMenu::item:selected", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QMenu::item:disabled", f"color: {t['textFaint']};"),
        ("QMenu::separator", f"height: 1px; background-color: {t['border']}; margin: {s['xs']}px {s['sm']}px;"),
        ("QMenu::icon", f"padding-left: {s['sm']}px;"),
        ("QMenu::right-arrow", f'image: url("{arrow_right}"); width: 12px; height: 12px; subcontrol-origin: padding; subcontrol-position: center right; right: {s["sm"]}px;'),
        *_surface_button_rules("QPushButton", t, r["sm"], pad_btn, extra=f"min-height: 30px; border-color: {t['controlBorder']};", disabled_border=True, focus=True),
        ("QPushButton#primaryButton", f"background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {t['accentHover']}, stop:1 {t['accent']}); color: {t['textOnAccent']}; border: 1px solid {t['accentPressed']}; border-radius: {r['sm']}px; font-weight: {WEIGHT['semibold']};"),
        ("QPushButton#primaryButton:hover", f"background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {t['accentHover']}, stop:1 {t['accentHover']}); border-color: {t['accentHover']};"),
        ("QPushButton#primaryButton:pressed", f"background-color: {t['accentPressed']}; border-color: {t['accentPressed']};"),
        ("QPushButton#primaryButton:disabled", f"background-color: {t['controlDisabled']}; color: {t['textFaint']}; border-color: {t['border']};"),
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
        *_input_rules(text_sels, t, r["sm"], pad_input, extra=f"min-height: 30px; selection-background-color: {t['accent']}; selection-color: {t['textOnAccent']};", disabled_sel="QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled"),
        ("QPlainTextEdit, QTextEdit, QTextBrowser", f"padding: {s['sm']}px {s['md'] - 2}px;"),
        ('QLineEdit[readOnly="true"]', f"background-color: {t['surfaceSunken']};"),
        *_input_rules("QComboBox", t, r["sm"], "0px 28px 0px 10px", extra="min-height: 30px;", focus_sel="QComboBox:focus, QComboBox:on", hover=True, disabled_sel="QComboBox:disabled"),
        ("QComboBox QAbstractItemView", f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['borderStrong']}; border-radius: {r['sm']}px; padding: {s['xs']}px; selection-background-color: {t['accentSoft']}; selection-color: {t['accentSoftText']}; outline: none;"),
        *_input_rules("QSpinBox, QDoubleSpinBox", t, r["sm"], "0px 22px 0px 8px", extra=f"min-height: 30px; selection-background-color: {t['accent']}; selection-color: {t['textOnAccent']};", hover=True, disabled_sel="QSpinBox:disabled, QDoubleSpinBox:disabled"),
        ("QSpinBox QLineEdit, QDoubleSpinBox QLineEdit", "background: transparent; border: none; padding: 0 2px 0 6px; min-height: 0;"),
        (view_sels, f"background-color: {t['surface']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: {r['md']}px; outline: none; alternate-background-color: {t['surfaceSunken']}; selection-background-color: {t['accentSoft']}; selection-color: {t['accentSoftText']};"),
        ("QListView::item, QTreeView::item, QListWidget::item, QTreeWidget::item", f"padding: {s['sm']}px {s['sm']}px; border: none; margin: 1px {s['xs']}px; border-radius: {r['xs']}px;"),
        ("QListView::item:hover, QTreeView::item:hover, QListWidget::item:hover, QTreeWidget::item:hover", f"background-color: {t['surfaceHover']};"),
        ("QListView::item:selected, QTreeView::item:selected, QListWidget::item:selected, QTreeWidget::item:selected", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QListWidget#retouchFilmstrip::item", f"padding: 3px 4px; border-radius: {r['xs']}px;"),
        ("QPushButton#retouchStripNav", "padding: 0px; min-width: 32px; max-width: 32px;"),
        ("QHeaderView::section", f"background-color: {t['surfaceSunken']}; color: {t['textMuted']}; border: none; border-bottom: 1px solid {t['border']}; padding: {s['xs'] + 2}px {s['sm']}px; font-weight: {WEIGHT['medium']}; font-size: {f['caption']}pt;"),
        ("QTableCornerButton::section", f"background-color: {t['surfaceSunken']}; border: none;"),
        ("QGroupBox", f"background-color: {t['surface']}; border: none; border-radius: {r['md']}px; margin-top: 0px; padding: {max(28, f['caption'] + 19)}px {s['md']}px {s['md']}px {s['md']}px; font-weight: {WEIGHT['semibold']};"),
        ("QGroupBox::title", f"subcontrol-origin: padding; subcontrol-position: top left; top: 8px; left: {s['md']}px; padding: 0px; color: {t['textMuted']}; background: transparent; font-size: {f['caption']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QCheckBox, QRadioButton", f"spacing: {s['sm']}px; background: transparent;"),
        ("QCheckBox::indicator, QRadioButton::indicator", f"width: 18px; height: 18px; border: 1px solid {t['controlBorder']};"),
        ("QCheckBox::indicator", f"background-color: {t['controlBg']}; border-radius: {r['xs']}px;"),
        ("QRadioButton::indicator", f"background: transparent; border: 1px solid {t['controlBorder']}; border-radius: 9px;"),
        ("QCheckBox::indicator:hover, QRadioButton::indicator:hover", f"border-color: {t['accent']};"),
        ("QCheckBox::indicator:checked", f'background-color: {t["accent"]}; border-color: {t["accent"]}; image: url("{check}");'),
        ("QRadioButton::indicator:checked", f'background-color: {t["accent"]}; border-color: {t["accent"]}; border-radius: 9px; image: url("{dot}");'),
        ("QCheckBox:disabled, QRadioButton:disabled", f"color: {t['textFaint']};"),
        ("QListWidget::indicator, QListView::indicator", f"width: 18px; height: 18px; border: 1px solid {t['controlBorder']}; border-radius: {r['xs']}px; background-color: {t['controlBg']}; margin-left: {s['xs']}px;"),
        ("QListWidget::indicator:hover, QListView::indicator:hover", f"border-color: {t['accent']};"),
        ("QListWidget::indicator:checked, QListView::indicator:checked", f'background-color: {t["accent"]}; border-color: {t["accent"]}; image: url("{check}");'),
        ("QSlider::groove:horizontal", f"height: 4px; background: {t['surfaceActive']}; border-radius: 2px;"),
        ("QSlider::sub-page:horizontal", f"background: {t['accent']}; border-radius: 2px;"),
        ("QSlider::handle:horizontal", f"background: {t['surface']}; border: 2px solid {t['accent']}; width: 14px; height: 14px; margin: -6px 0; border-radius: 8px;"),
        ("QSlider::handle:horizontal:hover", f"border-color: {t['accent']};"),
        ("QSlider::handle:horizontal:pressed", f"background: {t['accentSoft']};"),
        ("QSlider::groove:horizontal:disabled", f"background: {t['controlDisabled']};"),
        ("QSlider::sub-page:horizontal:disabled", f"background: {t['borderStrong']};"),
        ("QSlider::handle:horizontal:disabled", f"background: {t['controlDisabled']}; border-color: {t['border']};"),
        *_progress_rules(t, r["xs"], 6, font_pt=f["caption"]),
        ("QTabWidget::pane", f"border: 1px solid {t['border']}; border-radius: {r['md']}px; background: {t['surface']}; top: -1px;"),
        ("QTabBar::tab", f"background: transparent; color: {t['textMuted']}; padding: {s['sm']}px {s['md']}px; border: none; border-bottom: 2px solid transparent; margin-right: 4px;"),
        ("QTabBar::tab:hover", f"color: {t['text']};"),
        ("QTabBar::tab:selected", f"color: {t['text']}; border-bottom: 2px solid {t['accent']}; font-weight: {WEIGHT['medium']};"),
        ("QDialog QTabBar::tab", f"border-top-left-radius: {r['xs']}px; border-top-right-radius: {r['xs']}px;"),
        ("QDialog QTabBar::tab:hover", f"background: {t['surfaceHover']};"),
        ("QDialog QTabBar::tab:selected", f"background: {t['accentSoft']}; color: {t['accentSoftText']}; border-bottom: 2px solid {t['accent']}; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#settingsSection", f"color: {t['text']}; font-size: {f['subtitle']}pt; font-weight: {WEIGHT['semibold']}; padding: 0px 0px {s['xs']}px 0px; border: none;"),
        ("QFrame#settingsGroupCard", f"background-color: {t['surface']}; border: none; border-radius: {r['md']}px;"),
        ("QListWidget#settingsSidebar", f"background-color: {t['surfaceSunken']}; border: none; border-radius: {r['md']}px; padding: 6px; outline: none;"),
        ("QListWidget#settingsSidebar::item", f"padding: 8px 10px; border-radius: {r['sm']}px; color: {t['textMuted']}; font-weight: {WEIGHT['medium']};"),
        ("QListWidget#settingsSidebar::item:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
        ("QListWidget#settingsSidebar::item:selected", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; font-weight: {WEIGHT['semibold']};"),
        ("QTabWidget#settingsContentTabs::pane", "border: none; background: transparent; top: 0px;"),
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
        ("QStatusBar", f"background-color: {t['bg']}; color: {t['textMuted']}; border: none; font-size: {f['caption']}pt;"),
        ("QStatusBar::item", "border: none;"),
        ("QStatusBar QLabel", f"color: {t['textMuted']}; font-size: {f['caption']}pt;"),
        ("QStatusBar QPushButton", f"background-color: transparent; color: {t['accentSoftText']}; border: none; border-radius: {r['xs']}px; padding: 1px 6px; min-height: 18px; font-size: {f['caption']}pt;"),
        ("QStatusBar QPushButton:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
        ("QStatusBar QPushButton:pressed", f"background-color: {t['surfaceActive']};"),
        ("QStatusBar QPushButton:disabled", f"background-color: transparent; color: {t['textFaint']};"),
        ("QLabel", "background: transparent;"),
        ("QLabel:disabled, QWidget:disabled", f"color: {t['textFaint']};"),
        ("QLabel#sectionLabel", f"color: {t['textFaint']}; font-size: {f['caption']}pt; font-weight: {WEIGHT['semibold']}; letter-spacing: 0.6px;"),
        ("QLabel#sectionHeader", f"color: {t['textMuted']}; font-size: {f['caption']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#metricValue", f"color: {t['text']}; font-size: {f['display']}pt; font-weight: {WEIGHT['bold']};"),
        ("QLabel#retouchZoom", f"color: {t['text']}; font-size: {f['subtitle']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#mutedLabel", f"color: {t['textMuted']}; font-size: {f['caption']}pt;"),
        ("QLabel#errorLabel", f"color: {t['danger']};"),
        ("QLabel#acceleratorStatus", f"color: {t['text']}; font-size: {f['title']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#batchDropArea", f"background: {t['surfaceSunken']}; border: 1px dashed {t['borderStrong']}; border-radius: {r['md']}px; color: {t['textMuted']};"),
        ("QLabel#labelPreview", f"background-color: {t['canvas']}; color: {t['canvasText']};"),
        ("QLabel#depthPreview", f"background-color: {t['inspectionCanvas']}; border: 1px solid {t['border']}; color: {t['canvasText']};"),
        ("QFrame#card", f"background-color: {t['surface']}; border: none; border-radius: {r['md']}px;"),
        ("QFrame#rightPanel", f"background-color: {t['bg']}; border: none;"),
        ("QFrame#rightPanel QScrollArea, QFrame#rightPanel QScrollArea > QWidget > QWidget", "background: transparent; border: none;"),
        ("QFrame#inspectorDock", "background-color: transparent; border: none;"),
        ("QLabel#inspectorOptionLabel", f"color: {t['text']}; font-size: {f['body'] - 1}pt;"),
        ("QFrame#workspaceHeader", f"background-color: {t['bg']}; border: none;"),
        ("QFrame#headerDivider", f"background-color: {t['border']}; border: none;"),
        ("QLabel#workspaceBrandTitle", f"color: {t['text']}; font-size: {f['subtitle'] + 1}pt; font-weight: {WEIGHT['bold']};"),
        ("QLabel#workspaceSubtitle", f"color: {t['textMuted']}; font-size: {f['caption'] + 1}pt;"),
        ("QToolButton#headerActionButton", f"background-color: transparent; border: 1px solid transparent; border-radius: 8px; padding: 0px 9px; color: {t['textMuted']}; font-size: {f['caption'] + 1}pt; font-weight: {WEIGHT['medium']};"),
        ("QToolButton#headerActionButton:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
        ("QToolButton#headerActionButton:pressed", f"background-color: {t['surfaceActive']};"),
        ("QToolButton#headerIconButton", "background-color: transparent; border: 1px solid transparent; border-radius: 8px; padding: 0px;"),
        ("QToolButton#headerIconButton:hover", f"background-color: {t['surfaceHover']};"),
        ("QToolButton#headerIconButton:pressed", f"background-color: {t['surfaceActive']};"),
        ("QToolButton#headerIconButton:checked", f"background-color: {t['accentSoft']};"),
        ("QToolButton#galleryActionButton", "background-color: transparent; border: 1px solid transparent; border-radius: 7px; padding: 0px;"),
        ("QToolButton#galleryActionButton:hover", f"background-color: {t['surfaceHover']}; border-color: {t['border']};"),
        ("QToolButton#galleryActionButton:pressed", f"background-color: {t['surfaceActive']};"),
        ("QToolButton#filmstripStepBtn", "background-color: transparent; border: 1px solid transparent; border-radius: 6px; padding: 0px;"),
        ("QToolButton#filmstripStepBtn:hover", f"background-color: {t['surfaceHover']};"),
        ("QFrame#inspectorEmptyCard", f"background-color: {t['surfaceSunken']}; border: 1px dashed {t['borderStrong']}; border-radius: {r['md']}px;"),
        ("QLabel#inspectorEmptyIcon", f"background-color: {t['accentSoft']}; border-radius: 12px;"),
        ("QLabel#inspectorEmptyTitle", f"color: {t['text']}; font-size: {f['body']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#inspectorEmptyHint", f"color: {t['textMuted']}; font-size: {f['caption']}pt;"),
        ("QFrame#listCard QListWidget#outputList::item", f"background-color: {t['surfaceSunken']}; border: 1px solid {t['border']}; border-radius: {r['sm']}px; padding: 8px; margin: 2px 2px;"),
        ("QFrame#listCard QListWidget#outputList::item:hover", f"background-color: {t['surfaceHover']}; border-color: {t['borderStrong']};"),
        ("QFrame#listCard QListWidget#outputList::item:selected", f"background-color: {t['accentSoft']}; border: 1px solid {t['accent']}; color: {t['accentSoftText']};"),
        ("QToolButton#commandButton", f"background-color: {t['surfaceSunken']}; border: 1px solid {t['border']}; border-radius: 8px; padding: 0px 10px; color: {t['textMuted']}; font-size: {f['caption']}pt; font-weight: {WEIGHT['medium']};"),
        ("QToolButton#commandButton:hover", f"background-color: {t['surfaceHover']}; border-color: {t['borderStrong']}; color: {t['text']};"),
        ("QFrame#studioFilmstrip", f"background-color: {t['surface']}; border: none; border-radius: {r['md']}px;"),
        ("QLabel#filmstripCount", f"background-color: {t['surfaceSunken']}; color: {t['textMuted']}; border-radius: 6px; padding: 1px 7px; font-size: {f['caption']}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#filmstripActiveName", f"color: {t['textMuted']}; font-size: {f['caption']}pt;"),
        ("QListWidget#filmstripList", "background: transparent; border: none; outline: none;"),
        ("QListWidget#filmstripList::item", f"background-color: {t['surfaceSunken']}; border: 2px solid transparent; border-radius: {r['sm']}px; padding: 2px 3px 3px 3px; color: {t['textMuted']}; font-size: {f['caption']}pt;"),
        ("QListWidget#filmstripList::item:hover", f"border-color: {t['borderStrong']}; background-color: {t['surfaceHover']};"),
        ("QListWidget#filmstripList::item:selected", f"background-color: {t['accentSoft']}; border: 2px solid {t['accent']}; color: {t['accentSoftText']}; font-weight: {WEIGHT['semibold']};"),
        ("QFrame#heroCard", f"background-color: {t['surface']}; border: none; border-radius: 20px;"),
        ("QLabel#heroTitle", f"color: {t['text']}; font-size: {f['title'] + 2}pt; font-weight: {WEIGHT['bold']};"),
        ("QLabel#heroHint", f"color: {t['textMuted']}; font-size: {f['body'] - 1}pt;"),
        ("QPushButton#heroTourLink", f"background: transparent; color: {t['accentSoftText']}; border: none; padding: 2px 8px; min-height: 24px; font-size: {f['caption'] + 1}pt; font-weight: {WEIGHT['medium']};"),
        ("QPushButton#heroTourLink:hover", f"color: {t['accent']}; text-decoration: underline;"),
        ("QWidget#dialogButtonBar", f"background-color: {t['bg']}; border: none;"),
        ("QFrame#statusPanel", f"background-color: {t['surfaceSunken']}; border: none; border-radius: {r['sm'] + 2}px;"),
        ("QWidget#inlineBanner", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border: none;"),
        ("QWidget#inlineBanner QLabel", f"color: {t['accentSoftText']}; font-size: {f['caption'] + 1}pt; font-weight: {WEIGHT['medium']};"),
        ("QWidget#inlineBanner QPushButton", f"background-color: {t['surface']}; color: {t['text']}; border: none; border-radius: {r['xs'] + 1}px; padding: 0px 10px; min-height: 24px; max-height: 24px; font-size: {f['caption']}pt; font-weight: {WEIGHT['medium']};"),
        ("QWidget#inlineBanner QPushButton:hover", f"background-color: {t['surfaceHover']};"),
        ("QFrame#statusPanel QLabel", f"color: {t['textMuted']}; font-size: {f['caption'] + 1}pt; font-family: {_UI_FONT};"),
        *_surface_button_rules("QPushButton#secondaryButton", t, r["sm"], pad_btn),
        ("QPushButton#iconActionButton", f"background-color: {t['surface']}; color: {t['text']}; border: none; border-radius: {r['sm']}px; padding: 0px; min-width: 36px; min-height: 34px; max-height: 34px;"),
        ("QPushButton#iconActionButton:hover", f"background-color: {t['surfaceHover']};"),
        ("QPushButton#iconActionButton:pressed", f"background-color: {t['surfaceActive']};"),
        ('QPushButton#iconActionButton:checked, QPushButton#iconActionButton[activeIndicator="true"]', f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QPushButton#iconActionButton:disabled", f"background-color: {t['controlDisabled']}; color: {t['textFaint']};"),
        ("QToolButton#paramDisclosureButton", f"background-color: {t['surfaceSunken']}; color: {t['textMuted']}; border: none; border-radius: {r['sm']}px; padding: 0px 10px; min-height: 30px; max-height: 30px; font-size: {f['caption']}pt; font-weight: {WEIGHT['medium']};"),
        ("QToolButton#paramDisclosureButton:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
        ("QToolButton#paramDisclosureButton:checked", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QPushButton#contextHelpBeacon", f"background-color: {t['surfaceSunken']}; color: {t['textMuted']}; border: none; border-radius: {r['pill']}px; padding: 1px 10px; min-height: 22px; max-height: 24px; font-size: {f['caption']}pt;"),
        ("QPushButton#contextHelpBeacon:hover", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']};"),
        ("QPushButton#contextHelpBeacon:checked", f"background-color: {t['accent']}; color: {t['textOnAccent']};"),
        ('QSpinBox[compactSpin="true"], QDoubleSpinBox[compactSpin="true"]', "padding: 2px 3px 2px 6px; min-height: 18px; max-height: 26px;"),
        ("QFrame#listCard", f"background-color: {t['surface']}; border: none; border-radius: {r['md']}px;"),
        ("QFrame#listCard QListWidget", f"background: transparent; border: none; padding: {s['xs']}px;"),
        *_list_item_rules("QFrame#listCard QListWidget", t, r["xs"], s, hover_accent=True),
        ("QFrame#divider", f"background-color: {t['border']}; max-height: 1px; border: none;"),
        ("QWidget#badge", f"border-radius: {r['pill']}px; padding: 1px {s['sm']}px;"),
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
        ("QMessageBox QLabel", f"color: {t['text']}; background-color: transparent; selection-background-color: {t['accentSoft']}; selection-color: {t['accentSoftText']};"),
        ("QMessageBox QLabel#qt_msgbox_label", f"color: {t['text']}; font-size: {f['subtitle']}pt; font-weight: {WEIGHT['semibold']}; background-color: transparent;"),
        ("QMessageBox QLabel#qt_msgbox_informativelabel", f"color: {t['textMuted']}; font-size: {f['body']}pt; background-color: transparent;"),
        ("QMessageBox QDialogButtonBox", "dialogbuttonbox-buttons-have-icons: 0;"),
        *_surface_button_rules(button, t, r["sm"], f"0px {s['lg']}px", extra="min-width: 78px; min-height: 30px; max-height: 30px; font-weight: 500;", include_pressed=True, include_disabled=False, focus=True),
        (f"{button}:default, {primary}", f"background-color: {t['accent']}; color: {t['textOnAccent']}; border: 1px solid {t['accentPressed']}; font-weight: {WEIGHT['semibold']};"),
        (f"{button}:default:hover, {primary}:hover", f"background-color: {t['accentHover']}; border-color: {t['accentHover']};"),
        (f"{button}:default:pressed, {primary}:pressed", f"background-color: {t['accentPressed']};"),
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
    ])


ADD_LABEL_DIALOG_STYLE = _add_label_dialog_qss("dark")
ADD_LABEL_DIALOG_STYLE_LIGHT = _add_label_dialog_qss("light")


def get_add_label_dialog_style(theme: str) -> str:
    if CURRENT_FONT_SIZE != FONT["body"] or theme == "gray":
        return _add_label_dialog_qss(theme, CURRENT_FONT_SIZE)
    return ADD_LABEL_DIALOG_STYLE_LIGHT if theme == "light" else ADD_LABEL_DIALOG_STYLE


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
        ("QComboBox", f"background-color: {t['controlBg']}; color: {t['text']}; border: 1px solid {t['controlBorder']}; border-radius: {r['sm']}px; padding: 0px 28px 0px 10px; min-height: 30px;"),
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


def sync_dialog_titlebar(widget) -> None:
    """Apply native OS title-bar appearance matching CURRENT_THEME to a dialog/message box."""
    from ui.studio_widgets import apply_native_titlebar_theme
    apply_native_titlebar_theme(widget, dark=(CURRENT_THEME != "light"))


def widget_theme(widget) -> str:
    """Find the nearest owning widget's theme, including across dialogs."""
    from PyQt6 import sip

    while widget is not None and not sip.isdeleted(widget):
        theme = getattr(widget, "ui_theme", None)
        if theme in PALETTES:
            return theme
        widget = widget.parentWidget()
    return CURRENT_THEME
