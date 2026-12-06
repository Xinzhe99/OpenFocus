"""Theme stylesheets, generated from the design tokens.

Before this module the stylesheet was 648 lines of hand-written QSS with the
colours pasted in, plus a `_to_light()` regex that rewrote the dark sheet by
string substitution. Both are gone: `build_stylesheet(theme)` renders every
rules from `utils.design_tokens`, so the themes share the same design
with different values, and a new widget cannot drift off-palette.

Public API (kept compatible with the old module so call sites do not churn):
    PRIMARY_BLUE, CURRENT_THEME, CURRENT_MESSAGE_BOX_STYLE
    get_theme_style(theme), get_app_light_style(), set_current_theme(theme)
    MESSAGE_BOX_STYLE, PROGRESS_DIALOG_STYLE, WHITE_COMBOBOX_STYLE
    SOURCE_LIST_STYLE, OUTPUT_LIST_STYLE, HELP_BUTTON_STYLE
    HOVER_HIGHLIGHT_BUTTON_STYLE, DIALOG_CONTROL_DARK_QSS, arrow_qss()
    help_button_style(theme)
"""
from __future__ import annotations

from typing import Dict

from utils.design_tokens import FONT, PALETTES, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes


def _asset_url(name: str) -> str:
    """QSS url() needs forward slashes and an absolute path."""
    try:
        from utils import resource_path
        return resource_path("assets", name).replace("\\", "/")
    except Exception:
        return ""


_CHECK_SVG = _asset_url("check_white.svg")
_CHECK_GRAY = _asset_url("check_gray.svg")
_RADIO_DOT_LIGHT = _asset_url("radio_dot_blue.svg")
_RADIO_DOT_DARK = _asset_url("radio_dot_dark.svg")
_RADIO_DOT_GRAY = _asset_url("radio_dot_gray.svg")
_ARROW_DOWN_LIGHT = _asset_url("arrow_down_light.svg")
_ARROW_DOWN_DARK = _asset_url("arrow_down_dark.svg")
# Right-pointing glyph for QMenu submenu indicators. Qt draws its own
# triangle when the stylesheet leaves QMenu::right-arrow alone; that triangle
# sits flush against the popup edge and ignores the theme, which is what made
# the submenu column look wrong next to the padded items.
_ARROW_RIGHT_LIGHT = _asset_url("arrow_right_light.svg")
_ARROW_RIGHT_DARK = _asset_url("arrow_right_dark.svg")
# Spin-box steppers draw a - and a + instead of up/down chevrons, so the
# control reads as "increase this number" rather than "sort".
_MINUS_LIGHT = _asset_url("minus_light.svg")
_MINUS_DARK = _asset_url("minus_dark.svg")
_PLUS_LIGHT = _asset_url("plus_light.svg")
_PLUS_DARK = _asset_url("plus_dark.svg")

_UI_FONT = '"Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif'
_MONO_FONT = 'Consolas, "Segoe UI", monospace'


def arrow_qss(theme: str = "dark", button_bg: str = None,
              button_hover: str = None, border: str = None) -> str:
    """Arrows for QComboBox / QSpinBox.

    Use light glyphs on dark controls. Colours default to the theme palette.
    """
    t = palette(theme)
    down = _ARROW_DOWN_DARK if theme == "light" else _ARROW_DOWN_LIGHT
    minus = _MINUS_LIGHT if theme == "light" else _MINUS_DARK
    plus = _PLUS_LIGHT if theme == "light" else _PLUS_DARK
    bg = button_bg or t["surfaceHover"]
    hover = button_hover or t["surfaceActive"]
    r = RADIUS
    bd = border or t["controlBorder"]
    return f"""
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: center right;
    width: 22px; border: none; background: transparent;
}}
QComboBox::down-arrow {{ image: url("{down}"); width: 10px; height: 10px; }}
/* Keep Qt's native spin box interaction while giving each step a compact,
   separately highlighted target. Qt reserves the stepper column itself. */
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    width: 20px;
    background-color: {bg};
    border: none;
    border-left: 1px solid {bd};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-position: top right;
    border-top-right-radius: {r['sm']}px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right;
    border-bottom-right-radius: {r['sm']}px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {hover};
}}
QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {{
    background-color: {t['accentSoft']};
}}
QSpinBox::up-button:disabled, QDoubleSpinBox::up-button:disabled,
QSpinBox::down-button:disabled, QDoubleSpinBox::down-button:disabled {{
    background-color: {t['controlDisabled']};
    border-color: {t['border']};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{plus}"); width: 9px; height: 9px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{minus}"); width: 9px; height: 9px;
}}

QToolButton {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['xs']}px;
    padding: 2px 4px;
}}
QToolButton:hover {{ background-color: {t['surfaceHover']}; }}
QToolButton:pressed {{ background-color: {t['surfaceActive']}; }}
"""


def _shadow_radius() -> Dict[str, int]:
    return RADIUS


def build_stylesheet(theme: str = 'dark', *, font_size=FONT['body']) -> str:
    """Render the full application stylesheet for the chosen theme and text size."""
    t = palette(theme)
    r = _shadow_radius()
    s = SPACE
    f = ui_font_sizes(font_size)
    if theme == "gray":
        check, dot = _CHECK_GRAY, _RADIO_DOT_GRAY
    else:
        check = _CHECK_SVG
        dot = _RADIO_DOT_LIGHT if theme == "light" else _RADIO_DOT_DARK
    arrow_right = _ARROW_RIGHT_DARK if theme == "light" else _ARROW_RIGHT_LIGHT


    return f"""
/* ===================== base ===================== */
QWidget {{
    color: {t['text']};
    font-family: {_UI_FONT};
    font-size: {f['body']}pt;
    background: transparent;
}}
QMainWindow, QDialog {{ background-color: {t['bg']}; }}
QMainWindow > QWidget {{ background-color: {t['bg']}; }}

QToolTip {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: {r['sm']}px;
    padding: {s['xs'] + 2}px {s['sm']}px;
}}

QSplitter::handle {{ background-color: {t['border']}; }}
QSplitter::handle:hover {{ background-color: {t['borderStrong']}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}

/* ===================== menu bar / menus ===================== */
QMenuBar {{
    background-color: {t['surface']};
    color: {t['text']};
    border-bottom: 1px solid {t['border']};
    padding: 2px {s['sm']}px;
}}
QMenuBar::item {{
    background: transparent;
    padding: {s['xs'] + 2}px {s['md']}px;
    border-radius: {r['sm']}px;
}}
QMenuBar::item:selected {{ background-color: {t['surfaceHover']}; }}
QMenuBar::item:pressed {{ background-color: {t['surfaceActive']}; }}
QMenuBar::item:disabled {{ color: {t['textFaint']}; background-color: transparent; }}

/* Menus need an explicit opaque fill on BOTH the frame and every item.
   The base rule `QWidget {{ background: transparent; }}` applies to QMenu
   too, and QMenu::item inherits it: the popup then painted its text over
   whatever was behind it, which on the dark theme looked like a white
   translucent panel with unreadable labels. */
/* No border-radius: Qt makes a rounded QMenu a translucent window, and
   without a compositor the corner pixels show the desktop as a pale fringe
   around the popup. A square menu paints cleanly on every platform. */
QMenu {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['border']};
    padding: {s['xs']}px;
}}
QMenu::item {{
    padding: {s['sm'] - 2}px {s['xl']}px {s['sm'] - 2}px {s['md']}px;
    background-color: {t['surface']};
    /* No border-radius here. An unselected item's background is the same
       colour as the menu, so a rounded corner has nothing to round against:
       Qt still antialiases the corner and the row edge shows a column of
       little arcs along the popup's right side. The radius belongs to the
       highlight only. */
    padding-right: {s['2xl']}px;
}}
QMenu::item:selected {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
    border-radius: {r['sm']}px;
}}
QMenu::item:disabled {{ color: {t['textFaint']}; }}
QMenu::separator {{ height: 1px; background-color: {t['border']}; margin: {s['xs']}px {s['sm']}px; }}
QMenu::icon {{ padding-left: {s['sm']}px; }}
/* The indicator gets its own column, vertically centred in the row, instead
   of the default flush-right triangle. The image is swapped per theme so the
   glyph keeps contrast on both backgrounds. */
QMenu::right-arrow {{
    image: url("{arrow_right}");
    width: 12px; height: 12px;
    subcontrol-origin: padding;
    subcontrol-position: center right;
    right: {s['sm']}px;
}}

/* ===================== buttons ===================== */
QPushButton {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: {s['xs'] + 2}px {s['md']}px;
    min-height: 20px;
}}
QPushButton:hover {{ background-color: {t['surfaceHover']}; }}
QPushButton:pressed {{ background-color: {t['surfaceActive']}; }}
QPushButton:disabled {{
    background-color: {t['controlDisabled']};
    color: {t['textFaint']};
    border-color: {t['border']};
}}
QPushButton:focus {{ border-color: {t['borderFocus']}; outline: none; }}

QPushButton#primaryButton {{
    background-color: {t['accent']};
    color: {t['textOnAccent']};
    border: 1px solid transparent;
    font-weight: {WEIGHT['semibold']};
}}
QPushButton#primaryButton:hover {{ background-color: {t['accentHover']}; }}
QPushButton#primaryButton:pressed {{ background-color: {t['accentPressed']}; }}
QPushButton#primaryButton:disabled {{
    background-color: {t['controlDisabled']};
    color: {t['textFaint']};
}}

QPushButton#helpButton {{
    background-color: {t['surfaceHover']};
    color: {t['textMuted']};
    border: 1px solid {t['border']};
    border-radius: {r['pill']}px;
    padding: 0;
    /* 26 px is the smallest square that still centres the glyph on the same
       baseline as a 34 px control, so the "?" chip reads as a companion to
       the dropdown instead of a smaller unrelated button. */
    min-width: 26px; max-width: 26px;
    min-height: 26px; max-height: 26px;
    font-weight: {WEIGHT['semibold']};
    font-size: {f['caption']}pt;
}}
QPushButton#helpButton:hover {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
    border-color: {t['accentSoftText']};
}}

/* Stepper +- buttons: an explicit surface so the glyph and the glyph's box
   read the same way across themes. Inheriting the base button left them as
   white chips with a visible frame in light mode and as bare glyphs in dark
   mode, which made the same dialog look like two different designs. */
QPushButton#stepButton {{
    padding: 0;
    min-width: 26px; max-width: 26px;
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['xs']}px;
}}
QPushButton#stepButton:hover {{
    background-color: {t['surfaceHover']};
    border-color: {t['accent']};
}}
QPushButton#stepButton:pressed {{ background-color: {t['surfaceActive']}; }}

/* EXIF dynamic macro chip buttons and resolved live preview badge */
QPushButton#macroChipButton {{
    background-color: {t['surfaceSunken']};
    color: {t['textMuted']};
    border: 1px solid {t['border']};
    border-radius: 11px;
    padding: 1px 8px;
    min-height: 20px;
    max-height: 22px;
    font-size: {f['caption']}pt;
    font-weight: {WEIGHT['medium']};
}}
QPushButton#macroChipButton[hasSample="true"] {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
    border: 1px solid {t['controlBorder']};
}}
QPushButton#macroChipButton:hover {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
    border-color: {t['accent']};
}}
QPushButton#macroChipButton:pressed {{
    background-color: {t['surfaceActive']};
    color: {t['text']};
    border-color: {t['accentPressed']};
}}
QLabel#macroPreviewLabel {{
    background-color: {t['surfaceSunken']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-left: 3px solid {t['accent']};
    border-radius: {r['xs']}px;
    padding: {s['xs']}px {s['sm']}px;
    font-size: {f['caption']}pt;
}}

/* ===================== text inputs ===================== */
QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser {{
    background-color: {t['controlBg']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    /* Matches the combo box exactly, so an input and a dropdown in the same
       row are the same height and their text starts at the same offset. */
    padding: {s['xs'] + 2}px {s['sm']}px;
    /* Same floor as QComboBox. Without it a line edit computed 30 px while a
       dropdown next to it computed 34 px, so form rows looked ragged. */
    min-height: 20px;
    selection-background-color: {t['accent']};
    selection-color: {t['textOnAccent']};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QTextBrowser:focus {{
    border-color: {t['borderFocus']};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QTextEdit:disabled {{
    background-color: {t['controlDisabled']};
    color: {t['textFaint']};
}}
QLineEdit[readOnly="true"] {{ background-color: {t['surfaceSunken']}; }}

/* ===================== combo box ===================== */
/* Inputs share the button's vertical padding so a dropdown and a button in
   the same row come out exactly the same height. */
QComboBox {{
    background-color: {t['controlBg']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: {s['xs'] + 2}px {s['sm']}px;
    padding-right: {s['xl']}px;
    min-height: 20px;
}}
QComboBox:hover {{ border-color: {t['borderStrong']}; }}
QComboBox:focus, QComboBox:on {{ border-color: {t['borderFocus']}; }}
QComboBox:disabled {{ background-color: {t['controlDisabled']}; color: {t['textFaint']}; }}
QComboBox QAbstractItemView {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: {r['sm']}px;
    padding: {s['xs']}px;
    selection-background-color: {t['accentSoft']};
    selection-color: {t['accentSoftText']};
    outline: none;
}}

/* ===================== spin boxes ===================== */
QSpinBox, QDoubleSpinBox {{
    background-color: {t['controlBg']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    /* Qt already subtracts the stepper width from the edit field. */
    padding: {s['xs'] + 2}px 4px {s['xs'] + 2}px {s['sm']}px;
    min-height: 20px;
    selection-background-color: {t['accent']};
    selection-color: {t['textOnAccent']};
}}
QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {t['borderStrong']}; }}
QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {t['borderFocus']}; }}
QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background-color: {t['controlDisabled']}; color: {t['textFaint']};
}}
/* A spin box owns its border and padding. Styling its internal line edit as
   a standalone input applies a second set of padding and a minimum height,
   which can leave no room to paint the value. */
QSpinBox QLineEdit, QDoubleSpinBox QLineEdit {{
    background: transparent;
    border: none;
    padding: 0 2px 0 6px;
    min-height: 0;
}}


/* ===================== item views ===================== */
QListView, QTreeView, QTableView, QListWidget, QTreeWidget, QTableWidget {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['border']};
    border-radius: {r['sm']}px;
    outline: none;
    alternate-background-color: {t['surfaceSunken']};
    selection-background-color: {t['accentSoft']};
    selection-color: {t['accentSoftText']};
}}
QListView::item, QTreeView::item, QListWidget::item, QTreeWidget::item {{
    padding: {s['xs'] + 2}px {s['sm']}px;
    border: none;
    margin: 0px;
}}
QListView::item:hover, QTreeView::item:hover,
QListWidget::item:hover, QTreeWidget::item:hover {{
    background-color: {t['surfaceHover']};
}}
QListView::item:selected, QTreeView::item:selected,
QListWidget::item:selected, QTreeWidget::item:selected {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
}}
QListWidget#retouchFilmstrip::item {{
    padding: 3px 4px;
    border-radius: {r['xs']}px;
}}
QPushButton#retouchStripNav {{
    padding: 0px;
    min-width: 32px;
    max-width: 32px;
}}
QHeaderView::section {{
    background-color: {t['surfaceSunken']};
    color: {t['textMuted']};
    border: none;
    border-bottom: 1px solid {t['border']};
    padding: {s['xs'] + 2}px {s['sm']}px;
    font-weight: {WEIGHT['medium']};
    font-size: {f['caption']}pt;
}}
QTableCornerButton::section {{ background-color: {t['surfaceSunken']}; border: none; }}

/* ===================== group boxes (cards) ===================== */
QGroupBox {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: {r['md']}px;
    margin-top: {max(18, f['caption'] + 10)}px;
    padding: {s['sm']}px {s['sm']}px {s['sm']}px {s['sm']}px;
    font-weight: {WEIGHT['semibold']};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    top: 0px;
    left: {s['sm']}px;
    padding: 0 {s['xs']}px;
    color: {t['textMuted']};
    background: transparent;
    font-size: {f['caption']}pt;
    font-weight: {WEIGHT['semibold']};
}}

/* ===================== check / radio ===================== */
QCheckBox, QRadioButton {{ spacing: {s['sm']}px; background: transparent; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px; height: 16px;
    border: 1px solid {t['controlBorder']};
}}
/* The unchecked radio must be a hollow ring. Any background colour here is
   painted as a filled disc by Qt 6, which looked like a solid dot on the dark
   theme (controlBg is only a few steps above the panel). The checked state
   fills the same 18 px box, so toggling never resizes the control. */
QCheckBox::indicator {{ background-color: {t['controlBg']}; }}
QRadioButton::indicator {{
    background: transparent;
    border: 1px solid {t['controlBorder']};
    border-radius: 8px;
}}
QCheckBox::indicator {{ border-radius: {r['xs']}px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
    border-color: {t['accent']};
}}
QCheckBox::indicator:checked {{
    background-color: {t['accent']};
    border-color: {t['accent']};
    image: url("{check}");
}}
QRadioButton::indicator:checked {{
    background-color: {t['accent']};
    border-color: {t['accent']};
    border-radius: 8px;
    image: url("{dot}");
}}
QCheckBox:disabled, QRadioButton:disabled {{ color: {t['textFaint']}; }}

/* List rows that carry a check state (the source-frame list, where a row can
   be excluded from the render) need the SAME indicator as QCheckBox.
   Without these rules Qt has no QListWidget::indicator styling to apply, so
   the check box fell back to the QRadioButton rules declared above — which
   have `border-radius: 8px` — and every row showed a filled blue disc instead
   of a ticked square. */
QListWidget::indicator, QListView::indicator {{
    width: 16px; height: 16px;
    border: 1px solid {t['controlBorder']};
    border-radius: {r['xs']}px;
    background-color: {t['controlBg']};
    margin-left: {s['xs']}px;
}}
QListWidget::indicator:hover, QListView::indicator:hover {{
    border-color: {t['accent']};
}}
QListWidget::indicator:checked, QListView::indicator:checked {{
    background-color: {t['accent']};
    border-color: {t['accent']};
    image: url("{check}");
}}

/* ===================== sliders ===================== */
QSlider::groove:horizontal {{
    height: 4px;
    background: {t['surfaceActive']};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {t['accent']};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {t['surface']};
    border: 1px solid {t['borderStrong']};
    width: 14px; height: 14px;
    margin: -6px 0;
    border-radius: 7px;
}}
QSlider::handle:horizontal:hover {{ border-color: {t['accent']}; }}
QSlider::handle:horizontal:pressed {{ background: {t['accentSoft']}; }}
QSlider::groove:horizontal:disabled {{ background: {t['controlDisabled']}; }}
QSlider::sub-page:horizontal:disabled {{ background: {t['borderStrong']}; }}
QSlider::handle:horizontal:disabled {{
    background: {t['controlDisabled']}; border-color: {t['border']};
}}

/* ===================== progress ===================== */
QProgressBar {{
    background-color: {t['surfaceActive']};
    border: none;
    border-radius: {r['xs']}px;
    text-align: center;
    color: {t['text']};
    font-size: {f['caption']}pt;
    min-height: 6px;
}}
QProgressBar::chunk {{ background-color: {t['accent']}; border-radius: {r['xs']}px; }}

/* ===================== tabs ===================== */
QTabWidget::pane {{
    border: 1px solid {t['border']};
    border-radius: {r['md']}px;
    background: {t['surface']};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {t['textMuted']};
    padding: {s['sm'] - 2}px {s['md']}px;
    border: none;
    border-bottom: 2px solid transparent;
    margin-right: 2px;
}}
QTabBar::tab:hover {{ color: {t['text']}; }}
QTabBar::tab:selected {{
    color: {t['text']};
    border-bottom: 2px solid {t['accent']};
    font-weight: {WEIGHT['medium']};
}}

/* ===================== scroll bars ===================== */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: {t['borderStrong']};
    border-radius: 5px;
    min-height: 24px;
    min-width: 24px;
}}
QScrollBar::handle:hover {{ background: {t['textFaint']}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; border: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* ===================== status bar ===================== */
QStatusBar {{
    background-color: {t['surface']};
    color: {t['textMuted']};
    border-top: 1px solid {t['border']};
    font-size: {f['caption']}pt;
}}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {t['textMuted']}; font-size: {f['caption']}pt; }}
QStatusBar QPushButton {{
    background-color: transparent;
    color: {t['accentSoftText']};
    border: none;
    border-radius: {r['xs']}px;
    padding: 1px 6px;
    min-height: 18px;
    font-size: {f['caption']}pt;
}}
QStatusBar QPushButton:hover {{
    background-color: {t['surfaceHover']};
    color: {t['text']};
}}
QStatusBar QPushButton:pressed {{
    background-color: {t['surfaceActive']};
}}
QStatusBar QPushButton:disabled {{
    background-color: transparent;
    color: {t['textFaint']};
}}

/* ===================== misc ===================== */
QLabel {{ background: transparent; }}
QLabel:disabled {{ color: {t['textFaint']}; }}
QWidget:disabled {{ color: {t['textFaint']}; }}

QLabel#sectionLabel {{
    color: {t['textFaint']};
    font-size: {f['caption']}pt;
    font-weight: {WEIGHT['semibold']};
    letter-spacing: 0.6px;
}}
QLabel#metricValue {{
    color: {t['text']};
    font-size: {f['display']}pt;
    font-weight: {WEIGHT['bold']};
}}
QLabel#retouchZoom {{
    color: {t['text']};
    font-size: {f['subtitle']}pt;
    font-weight: {WEIGHT['semibold']};
}}
QLabel#mutedLabel {{ color: {t['textMuted']}; font-size: {f['caption']}pt; }}
QLabel#errorLabel {{ color: {t['danger']}; }}
QLabel#acceleratorStatus {{ color: {t['text']}; font-size: {f['title']}pt; font-weight: {WEIGHT['semibold']}; }}
QLabel#labelPreview {{ background-color: {t['canvas']}; color: {t['canvasText']}; }}
QLabel#depthPreview {{
    background-color: {t['inspectionCanvas']};
    border: 1px solid {t['border']};
    color: {t['canvasText']};
}}

QFrame#card {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: {r['md']}px;
}}
QFrame#rightPanel {{
    background-color: {t['surface']};
    border-left: 1px solid {t['border']};
}}
QWidget#dialogButtonBar {{
    background-color: {t['surface']};
    border-top: 1px solid {t['border']};
}}
QFrame#statusPanel {{
    background-color: {t['surfaceSunken']};
    border-top: 1px solid {t['border']};
}}
QFrame#statusPanel QLabel {{
    color: {t['textMuted']};
    font-size: {f['body']}pt;
    font-family: {_UI_FONT};
}}
/* Same padding as the base QPushButton on purpose: a different value here made
   secondary buttons a couple of pixels taller than the primary next to them,
   which reads as a broken row rather than a hierarchy. The hierarchy comes
   from the colours, not the height. */
QPushButton#secondaryButton {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: {s['xs'] + 2}px {s['md']}px;
}}
QPushButton#secondaryButton:hover {{ background-color: {t['surfaceHover']}; }}
QPushButton#secondaryButton:pressed {{ background-color: {t['surfaceActive']}; }}
QPushButton#secondaryButton:disabled {{
    background-color: {t['controlDisabled']}; color: {t['textFaint']};
}}
QPushButton#iconActionButton {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: 0px;
    min-width: 34px; max-width: 34px;
    min-height: 34px; max-height: 34px;
}}
QPushButton#iconActionButton:hover {{
    background-color: {t['surfaceHover']};
    border-color: {t['borderStrong']};
}}
QPushButton#iconActionButton:pressed {{
    background-color: {t['surfaceActive']};
}}
QPushButton#iconActionButton:checked,
QPushButton#iconActionButton[activeIndicator="true"] {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
    border-color: {t['accent']};
}}
QPushButton#iconActionButton:disabled {{
    background-color: {t['controlDisabled']};
    color: {t['textFaint']};
    border-color: {t['border']};
}}
QToolButton#paramDisclosureButton {{
    background-color: {t['controlBg']};
    color: {t['textMuted']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: 4px 8px;
    min-height: 22px;
    font-size: {f['caption']}pt;
    font-weight: {WEIGHT['medium']};
}}
QToolButton#paramDisclosureButton:hover {{
    background-color: {t['surfaceHover']};
    color: {t['text']};
    border-color: {t['borderStrong']};
}}
QToolButton#paramDisclosureButton:checked {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
    border-color: {t['accent']};
}}
QPushButton#contextHelpBeacon {{
    background-color: {t['surface']};
    color: {t['textMuted']};
    border: 1px solid {t['controlBorder']};
    border-radius: 12px;
    padding: 2px 10px;
    min-height: 22px;
    max-height: 24px;
    font-size: {f['caption']}pt;
    font-weight: {WEIGHT['semibold']};
}}
QPushButton#contextHelpBeacon:hover {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
    border-color: {t['accent']};
}}
QPushButton#contextHelpBeacon:checked {{
    background-color: {t['accent']};
    color: {t['textOnAccent']};
    border-color: {t['accent']};
}}
QSpinBox[compactSpin="true"], QDoubleSpinBox[compactSpin="true"] {{
    padding: 2px 3px 2px 6px;
    min-height: 18px;
    max-height: 26px;
}}
/* Lists sit inside a bordered card: Qt draws a QListWidget's own border
   beneath its viewport, so a QSS border on the list itself never shows. The
   card carries the border/radius, the list stays transparent. */
QFrame#listCard {{
    background-color: {t['surface']};
    border: 1px solid {t['borderStrong']};
    border-radius: {r['sm']}px;
}}
QFrame#listCard QListWidget {{
    background: transparent;
    border: none;
    padding: {s['xs']}px;
}}
QFrame#listCard QListWidget::item {{
    padding: {s['xs'] + 2}px {s['sm']}px;
    border: none;
    border-radius: {r['xs']}px;
    color: {t['text']};
}}
QFrame#listCard QListWidget::item:selected {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
}}
QFrame#listCard QListWidget::item:hover {{
    background-color: {t['surfaceHover']};
    color: {t['accentSoftText']};
}}
QFrame#divider {{ background-color: {t['border']}; max-height: 1px; border: none; }}

QWidget#badge {{
    border-radius: {r['pill']}px;
    padding: 1px {s['sm']}px;
}}
""" + arrow_qss(theme)


# --------------------------------------------------------------------------
# Derived styles
# --------------------------------------------------------------------------
GLOBAL_DARK_STYLE = build_stylesheet("dark")
LIGHT_STYLE = build_stylesheet("light")

# The light theme used to be a separate hand-written sheet; both now come from
# the same generator, so the app-level sheet is the same as the window sheet.
LIGHT_APP_STYLE = LIGHT_STYLE


def get_theme_style(theme: str = 'dark', *, font_size=FONT['body']) -> str:
    return build_stylesheet(theme, font_size=font_size)


def get_app_light_style() -> str:
    return LIGHT_APP_STYLE


def _message_box_qss(theme: str, font_size=FONT['body']) -> str:
    t = palette(theme)
    r = RADIUS
    s = SPACE
    f = ui_font_sizes(font_size)
    return f"""
QMessageBox {{
    background-color: {t['surface']};
    color: {t['text']};
    font-family: {_UI_FONT};
    font-size: {f['body']}pt;
}}
QMessageBox QLabel {{ color: {t['text']}; background: transparent; }}
QMessageBox QPushButton {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: {s['xs'] + 2}px {s['lg']}px;
    min-width: 72px;
}}
QMessageBox QPushButton:hover {{ background-color: {t['surfaceHover']}; }}
QMessageBox QPushButton:default {{
    background-color: {t['accent']};
    color: {t['textOnAccent']};
    border-color: transparent;
}}
QMessageBox QPushButton:default:hover {{ background-color: {t['accentHover']}; }}
"""


def _add_label_dialog_qss(theme: str, font_size=FONT['body']) -> str:
    """Style for the "add label" dialog (controllers/label_manager.py).

    The dialog is built inline rather than as a dialogs/ module, and it was the
    one place still importing a constant that the v1.62 visual-layer rewrite
    deleted. The import failed inside the action handler, so the menu entry did
    nothing at all instead of opening the panel.
    """
    t = palette(theme)
    r = RADIUS
    s = SPACE
    f = ui_font_sizes(font_size)
    return f"""
QDialog {{
    background-color: {t['surface']};
    color: {t['text']};
    font-family: {_UI_FONT};
    font-size: {f['body']}pt;
}}
QDialog QLineEdit, QDialog QComboBox {{
    background-color: {t['controlBg']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    padding: {s['xs']}px {s['sm']}px;
    border-radius: {r['sm']}px;
    min-height: 20px;
}}
QDialog QLineEdit:focus, QDialog QComboBox:focus {{
    border-color: {t['borderFocus']};
}}
QDialog QComboBox QAbstractItemView {{
    background-color: {t['surface']};
    color: {t['text']};
    selection-background-color: {t['accent']};
    selection-color: {t['textOnAccent']};
}}
QDialog QPushButton {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: {s['xs'] + 2}px {s['lg']}px;
    min-height: 26px;
}}
QDialog QPushButton:hover {{ background-color: {t['surfaceHover']}; }}
/* Compact navigation buttons: the generic padding above is wider than a
   34 px button, which clipped the glyph and left an empty box. */
QDialog QPushButton#previewNavButton {{
    padding: 0px;
    min-width: 30px;
    font-weight: bold;
}}
QDialog QCheckBox {{ color: {t['text']}; spacing: {s['sm']}px; }}
"""


ADD_LABEL_DIALOG_STYLE = _add_label_dialog_qss("dark")
ADD_LABEL_DIALOG_STYLE_LIGHT = _add_label_dialog_qss("light")


def get_add_label_dialog_style(theme: str) -> str:
    if CURRENT_FONT_SIZE != FONT['body'] or theme == "gray":
        return _add_label_dialog_qss(theme, CURRENT_FONT_SIZE)
    return (ADD_LABEL_DIALOG_STYLE_LIGHT if theme == "light"
            else ADD_LABEL_DIALOG_STYLE)


MESSAGE_BOX_STYLE_DARK = _message_box_qss("dark")


def _progress_qss(theme: str) -> str:
    t = palette(theme)
    r = RADIUS
    s = SPACE
    return f"""
QProgressDialog {{
    background-color: {t['surface']};
    color: {t['text']};
    font-family: {_UI_FONT};
}}
QProgressDialog QLabel {{ color: {t['text']}; }}
QProgressDialog QPushButton {{
    background-color: {t['surface']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    padding: {s['xs'] + 2}px {s['lg']}px;
}}
QProgressDialog QPushButton:hover {{ background-color: {t['surfaceHover']}; }}
QProgressBar {{
    background-color: {t['surfaceActive']};
    border: none; border-radius: {r['xs']}px;
    text-align: center; color: {t['text']};
    min-height: 8px;
}}
QProgressBar::chunk {{ background-color: {t['accent']}; border-radius: {r['xs']}px; }}
"""


PROGRESS_DIALOG_STYLE_DARK = _progress_qss("dark")


def _combo_qss(theme: str) -> str:
    t = palette(theme)
    r = RADIUS
    s = SPACE
    return f"""
QComboBox {{
    background-color: {t['controlBg']};
    color: {t['text']};
    border: 1px solid {t['controlBorder']};
    border-radius: {r['sm']}px;
    /* Must stay identical to the main QComboBox rule: this second rule wins
       when arrow_qss() is appended, and a stale padding here silently made
       every dropdown 2 px shorter than the buttons beside them. */
    padding: {s['xs'] + 2}px {s['sm']}px;
    padding-right: {s['xl']}px;
}}
QComboBox QAbstractItemView {{
    background-color: {t['surface']};
    color: {t['text']};
    selection-background-color: {t['accentSoft']};
    selection-color: {t['accentSoftText']};
}}
""" + arrow_qss(theme)


WHITE_COMBOBOX_STYLE = _combo_qss("light")


def _list_qss(theme: str) -> str:
    t = palette(theme)
    r = RADIUS
    s = SPACE
    return f"""
QListWidget {{
    background-color: {t['surface']};
    border: 1px solid {t['border']};
    border-radius: {r['sm']}px;
    padding: {s['xs']}px;
}}
QListWidget::item {{
    padding: {s['xs'] + 2}px {s['sm']}px;
    border-radius: {r['xs']}px;
    color: {t['text']};
}}
QListWidget::item:selected {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
}}
QListWidget::item:hover {{ background-color: {t['surfaceHover']}; }}
"""


SOURCE_LIST_STYLE = _list_qss("dark")
OUTPUT_LIST_STYLE = SOURCE_LIST_STYLE


def _help_button_qss(theme: str) -> str:
    t = palette(theme)
    return f"""
QPushButton#helpButton {{
    background-color: {t['surfaceHover']};
    color: {t['textMuted']};
    border: 1px solid {t['controlBorder']};
    border-radius: {RADIUS['pill']}px;
    font-size: {FONT['caption']}pt;
    font-weight: {WEIGHT['semibold']};
    padding: 0;
    min-width: 26px; max-width: 26px;
    min-height: 26px; max-height: 26px;
}}
QPushButton#helpButton:hover {{
    background-color: {t['accentSoft']};
    color: {t['accentSoftText']};
}}
"""

_HELP_BUTTON_STYLES = {theme: _help_button_qss(theme) for theme in PALETTES}
HELP_BUTTON_STYLE_DARK = _HELP_BUTTON_STYLES["dark"]
HELP_BUTTON_STYLE = HELP_BUTTON_STYLE_DARK


def help_button_style(theme: str = None) -> str:
    """Inline style for the small round "?" button, for the active theme."""
    return _HELP_BUTTON_STYLES.get(theme or CURRENT_THEME, HELP_BUTTON_STYLE_DARK)


HOVER_HIGHLIGHT_BUTTON_STYLE = f"""
QPushButton {{
    background-color: {palette('dark')['surface']};
    color: {palette('dark')['text']};
    border: 1px solid {palette('dark')['controlBorder']};
    border-radius: {RADIUS['sm']}px;
    padding: 6px 14px;
}}
QPushButton:hover {{
    background-color: {palette('dark')['accent']};
    color: {palette('dark')['textOnAccent']};
    border-color: transparent;
}}
"""

DIALOG_CONTROL_DARK_QSS = f"""
QComboBox, QSpinBox, QDoubleSpinBox, QListWidget, QLineEdit, QTextEdit {{
    background-color: {palette('dark')['controlBg']};
    color: {palette('dark')['text']};
    border: 1px solid {palette('dark')['controlBorder']};
    border-radius: {RADIUS['sm']}px;
    padding: 4px;
    selection-background-color: {palette('dark')['accent']};
}}
QPushButton {{
    background-color: {palette('dark')['surface']};
    color: {palette('dark')['text']};
    border: 1px solid {palette('dark')['controlBorder']};
    border-radius: {RADIUS['sm']}px;
    padding: 6px 16px;
}}
QPushButton:hover {{ background-color: {palette('dark')['surfaceHover']}; }}
QCheckBox {{ color: {palette('dark')['text']}; }}
QCheckBox::indicator {{ width: 16px; height: 16px; }}
""" + arrow_qss("dark")

PRIMARY_BLUE = palette("light")["accent"]

# --------------------------------------------------------------------------
# Current theme state (read by widgets that paint by hand)
# --------------------------------------------------------------------------
CURRENT_THEME = "dark"
CURRENT_FONT_SIZE = FONT['body']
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


def set_current_theme(theme: str, *, font_size=FONT['body']) -> None:
    global CURRENT_THEME, CURRENT_FONT_SIZE, CURRENT_MESSAGE_BOX_STYLE
    global MESSAGE_BOX_STYLE, PROGRESS_DIALOG_STYLE
    global WARNING_MESSAGE_BOX_STYLE, ERROR_MESSAGE_BOX_STYLE
    global SUCCESS_MESSAGE_BOX_STYLE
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
        theme = getattr(widget, 'ui_theme', None)
        if theme in PALETTES:
            return theme
        widget = widget.parentWidget()
    return CURRENT_THEME
