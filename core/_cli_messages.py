"""Human-facing stack CLI messages for the shipped OpenFocus languages."""
from locales._catalog import load_catalog

_DATA = load_catalog("cli_messages")
_LANGS = tuple(_DATA["langs"])
_RAW = {k: tuple(v) for k, v in _DATA["raw"].items()}

MESSAGES = {key: dict(zip(_LANGS, values)) for key, values in _RAW.items()}
