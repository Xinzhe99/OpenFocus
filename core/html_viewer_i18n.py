"""12-language offline UI dictionary shared by standalone HTML5 exports.

Keeps both standalone viewers (HTML5 WebGL 3D Viewer and HTML5 Focus-Stack
Animation Viewer) zero-dependency, defaulting to the active OpenFocus desktop
language while allowing recipients to switch languages instantaneously offline.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

from locales._catalog import load_catalog

SUPPORTED_VIEWER_LANGS: Tuple[str, ...] = (
    "en", "zh", "ja", "es", "de", "fr", "ru", "ko", "pt", "it", "nl", "pl",
)

VIEWER_LANG_NAMES: Dict[str, str] = {
    "en": "English", "zh": "简体中文", "ja": "日本語", "es": "Español",
    "de": "Deutsch", "fr": "Français", "ru": "Русский", "ko": "한국어",
    "pt": "Português", "it": "Italiano", "nl": "Nederlands", "pl": "Polski",
}


def normalize_viewer_lang(lang: Optional[str]) -> str:
    """Map an OpenFocus locale tag to one of the 12 viewer language codes."""
    raw = str(lang or "").strip().lower().replace("_", "-")
    if raw in VIEWER_LANG_NAMES:
        return raw
    base = raw.split("-", 1)[0]
    return base if base in VIEWER_LANG_NAMES else "en"


def _build_i18n(keys: Iterable[str], rows: Dict[str, Iterable[str]]) -> Dict[str, Dict[str, str]]:
    key_tuple = tuple(keys)
    return {lang: dict(zip(key_tuple, vals)) for lang, vals in rows.items()}


_DATA = load_catalog("html_viewer")
_3D_KEYS = tuple(_DATA["3d_keys"])
_3D_ROWS = {k: tuple(v) for k, v in _DATA["3d_rows"].items()}
_ANIM_KEYS = tuple(_DATA["anim_keys"])
_ANIM_ROWS = {k: tuple(v) for k, v in _DATA["anim_rows"].items()}

HTML_3D_VIEWER_I18N: Dict[str, Dict[str, str]] = _build_i18n(_3D_KEYS, _3D_ROWS)
HTML_ANIM_VIEWER_I18N: Dict[str, Dict[str, str]] = _build_i18n(_ANIM_KEYS, _ANIM_ROWS)
