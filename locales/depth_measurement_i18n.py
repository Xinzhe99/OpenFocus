"""Localized depth measurement controls and results."""
from locales import trans
from ._catalog import load_feature

_TEXT = load_feature("depth_measurement")


def measurement_text(key: str) -> str:
    return _TEXT.get(trans.current_lang, {}).get(key, _TEXT["en"][key])
