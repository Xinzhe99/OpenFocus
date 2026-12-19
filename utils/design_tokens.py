"""Design tokens: the single source of truth for the app's visual language.

Every colour, radius, spacing step and type size comes from here. Before this
module the app carried 80 distinct hard-coded hex values, ten different corner
radii and seven padding steps, each chosen locally — which is why the UI never
looked coherent no matter how many individual screens were polished.

Rules for new code:
  * never write a hex colour outside this file (use a semantic token);
  * pick a radius from RADIUS, a gap from SPACE, a size from FONT;
  * light and dark expose the *same keys*, so a widget can be written once.
"""
from __future__ import annotations

from typing import Dict

_LIGHT: Dict[str, str] = {
    "bg": "#F2F4F8", "surface": "#FFFFFF", "surfaceSunken": "#EAEEF4", "surfaceHover": "#E5EAF1",
    "surfaceActive": "#DCE3EC", "border": "#E3E7EE", "borderStrong": "#CBD3DF", "borderFocus": "#2563EB",
    "text": "#111827", "textMuted": "#5B6472", "textFaint": "#94A0B2", "textOnAccent": "#FFFFFF",
    "accent": "#2563EB", "accentHover": "#1D4ED8", "accentPressed": "#1E40AF", "accentSoft": "#EBF2FF",
    "accentSoftText": "#1D4ED8", "link": "#0969DA", "success": "#059669", "successSoft": "#E9FBF4",
    "warning": "#B45309", "warningSoft": "#FFF8E8", "danger": "#C0392B", "dangerSoft": "#FEF2F2",
    "controlBg": "#FFFFFF", "controlBorder": "#D6DDE8", "controlDisabled": "#EFF2F6", "canvas": "#E7ECF2",
    "canvasText": "#525D6E", "wipeCanvas": "#FFFFFF", "retouchCanvas": "#161616",
    "inspectionCanvas": "#F2F4F8", "curveLine": "#2563EB",
    "tooltipBg": "#1E2430", "tooltipText": "#F8FAFC", "tooltipBorder": "#2D3648",
    "shadow": "rgba(15, 23, 42, 0.08)", "shadowStrong": "rgba(15, 23, 42, 0.16)",
    "scrim": "rgba(15, 23, 42, 0.36)",
    "railBg": "#F2F4F8", "railHover": "#E5EAF1", "railActive": "#DCE9FF", "railText": "#475569",
}

_DARK: Dict[str, str] = {
    "bg": "#0B0E14", "surface": "#151A24", "surfaceSunken": "#1B212E", "surfaceHover": "#212838",
    "surfaceActive": "#2A3346", "border": "#222938", "borderStrong": "#353F54", "borderFocus": "#5A9BFF",
    "text": "#F1F5F9", "textMuted": "#94A3B8", "textFaint": "#64748B", "textOnAccent": "#FFFFFF",
    "accent": "#3B82F6", "accentHover": "#5B9BFF", "accentPressed": "#2563EB", "accentSoft": "#172744",
    "accentSoftText": "#8CBCFF", "link": "#6FB1FF", "success": "#34D399", "successSoft": "#103026",
    "warning": "#F3C05A", "warningSoft": "#33280E", "danger": "#FF6B6B", "dangerSoft": "#361619",
    "controlBg": "#1A202D", "controlBorder": "#323C50", "controlDisabled": "#131720", "canvas": "#07090D",
    "canvasText": "#8E9AAD", "wipeCanvas": "#141416", "retouchCanvas": "#101010",
    "inspectionCanvas": "#0E1117", "curveLine": "#5AA2FF",
    "tooltipBg": "#232B3A", "tooltipText": "#F8FAFC", "tooltipBorder": "#3A465C",
    "shadow": "rgba(0, 0, 0, 0.50)", "shadowStrong": "rgba(0, 0, 0, 0.72)", "scrim": "rgba(0, 0, 0, 0.60)",
    "railBg": "#0E1117", "railHover": "#181E29", "railActive": "#182C4A", "railText": "#94A3B8",
}

_GRAY_CANVAS = "#606060"

_GRAY: Dict[str, str] = {
    "bg": "#2E2E2E", "surface": "#3A3A3A", "surfaceSunken": "#434343", "surfaceHover": "#4B4B4B",
    "surfaceActive": "#555555", "border": "#505050", "borderStrong": "#808080", "borderFocus": "#97C9C3",
    "text": "#F1F1F1", "textMuted": "#C4C4C4", "textFaint": "#A6A6A6", "textOnAccent": "#182825",
    "accent": "#97C9C3", "accentHover": "#ABD7D1", "accentPressed": "#83B4AE", "accentSoft": "#424A49",
    "accentSoftText": "#BDE0DB", "link": "#B2D8D3", "success": "#8ED3B3", "successSoft": "#2E443B",
    "warning": "#F2CB7E", "warningSoft": "#4B3D29", "danger": "#FF9C9C", "dangerSoft": "#4D3335",
    "controlBg": "#404040", "controlBorder": "#747474", "controlDisabled": "#333333",
    "canvas": _GRAY_CANVAS, "canvasText": "#E2E2E2", "wipeCanvas": _GRAY_CANVAS,
    "retouchCanvas": _GRAY_CANVAS, "inspectionCanvas": _GRAY_CANVAS, "curveLine": "#C4C4C4",
    "tooltipBg": "#222222", "tooltipText": "#F5F5F5", "tooltipBorder": "#4E4E4E",
    "shadow": "rgba(0, 0, 0, 0.30)", "shadowStrong": "rgba(0, 0, 0, 0.52)", "scrim": "rgba(0, 0, 0, 0.55)",
    "railBg": "#2B2B2B", "railHover": "#3A3A3A", "railActive": "#43504E", "railText": "#D2D2D2",
}

PALETTES: Dict[str, Dict[str, str]] = {"light": _LIGHT, "dark": _DARK, "gray": _GRAY}

# Fixed painter colours that are the same in every theme by design: the
# high-contrast glyph pair for colour stops, wipe-compare chrome drawn over
# image scrims, help-diagram swatches, and the label calibration guide.
FIXED: Dict[str, str] = {
    "contrastLight": "#FFFFFF", "contrastDark": "#111111", "dangerFallback": "#DC2626",
    "aiModeDark": "#242933", "aiModeLight": "#DCE4F0", "aiModeMid": "#8F99A8",
    "calibrationGuide": "#40C8D5", "wipeTicks": "#333333", "wipeChipText": "#DDDDDD",
}

SPACE = {"xs": 4, "sm": 8, "md": 12, "lg": 16, "xl": 24, "2xl": 32, "3xl": 48}

# Qt rejects border-radius > half the box; 14px is half of the 28px "?" chip so it stays circular.
RADIUS = {"xs": 5, "sm": 8, "md": 12, "lg": 16, "xl": 22, "pill": 14}

FONT = {"caption": 9, "body": 11, "label": 11, "subtitle": 12, "title": 14, "display": 22}

UI_FONT_PRESETS = {'small': 10, 'medium': FONT['body'], 'large': 14}
UI_FONT_RANGE = (9, 18)


def ui_font_sizes(body_size):
    if body_size == FONT['body']:
        return FONT
    return {role: max(7, round(points * body_size / FONT['body'])) for role, points in FONT.items()}


WEIGHT = {"regular": 400, "medium": 500, "semibold": 600, "bold": 700}

ICON_FONT = "Segoe Fluent Icons"
ICON_FALLBACK = "Segoe MDL2 Assets"

ICONS = {
    "home": "\uE80F", "settings": "\uE713", "search": "\uE721", "grid": "\uE8FD",
    "person": "\uE77B", "image": "\uEB9F", "photo": "\uE91B", "folder": "\uE8B7",
    "save": "\uE74E", "open": "\uE8E5", "export": "\uEDE1", "undo": "\uE7A7",
    "redo": "\uE7A6", "play": "\uE768", "stop": "\uE71A", "refresh": "\uE72C",
    "zoomIn": "\uE8A3", "zoomOut": "\uE71F", "fit": "\uE9A6", "compare": "\uE8AB",
    "layers": "\uE81E", "depth": "\uE81E", "brush": "\uE70F", "ruler": "\uE8EF",
    "dust": "\uE74D", "batch": "\uE8F1", "update": "\uE777", "help": "\uE897",
    "close": "\uE711", "check": "\uE73E", "chevronDown": "\uE70D", "chevronRight": "\uE76C",
    "warning": "\uE7BA", "info": "\uE946", "error": "\uEA39",
}


def palette(theme: str = "dark") -> Dict[str, str]:
    """Semantic colours for the named theme, with dark as the fallback."""
    return PALETTES.get(theme, _DARK)


def color(name: str, theme: str = "dark") -> str:
    """One token by name; raises in development, falls back to text colour."""
    table = palette(theme)
    return table.get(name, table["text"])


def rgba(hex_colour: str, alpha: float) -> str:
    """'#RRGGBB' + alpha -> 'rgba(r, g, b, a)' for QSS."""
    h = hex_colour.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"
