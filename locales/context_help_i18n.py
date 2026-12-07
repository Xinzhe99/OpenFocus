"""Localized plain-language and illustrated context help entries."""
from __future__ import annotations

from ._catalog import load_context_help

_DATA = load_context_help()
_EN_TOPICS: dict[str, tuple[str, str, str]] = {k: tuple(v) for k, v in _DATA["en_topics"].items()}  # type: ignore[misc]
_ZH_TOPICS: dict[str, tuple[str, str, str]] = {k: tuple(v) for k, v in _DATA["zh_topics"].items()}  # type: ignore[misc]
_EXTRA_KEYS: dict[str, dict[str, str]] = _DATA["extra_keys"]
_GIF_EXPORT_TOPICS: dict[str, tuple[str, str, str]] = {k: tuple(v) for k, v in _DATA["gif_export_topics"].items()}  # type: ignore[misc]
_WATCH_SETTLE_TOPICS: dict[str, tuple[str, str, str]] = {k: tuple(v) for k, v in _DATA["watch_settle_topics"].items()}  # type: ignore[misc]


def _flatten_topics(lang: str, topics: dict[str, tuple[str, str, str]]) -> dict[str, str]:
    out = dict(_EXTRA_KEYS.get(lang, {}))
    for topic, (title, body, tips) in topics.items():
        out[f"ctx_help_{topic}_title"] = title
        out[f"ctx_help_{topic}_body"] = body
        out[f"ctx_help_{topic}_tips"] = tips
    return out


CONTEXT_HELP_TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": _flatten_topics("en", _EN_TOPICS),
    "zh": _flatten_topics("zh", _ZH_TOPICS),
    **{
        code: _flatten_topics(code, {"gif_export": topic, "watch_settle": _WATCH_SETTLE_TOPICS[code]})
        for code, topic in _GIF_EXPORT_TOPICS.items()
    },
}


def _context_help_pack(code: str) -> dict[str, str]:
    """Return localized context help strings with full English fallback."""
    en = CONTEXT_HELP_TRANSLATIONS["en"]
    pack = CONTEXT_HELP_TRANSLATIONS.get(code)
    if not pack:
        return dict(en)
    merged = dict(en)
    merged.update(pack)
    return merged
