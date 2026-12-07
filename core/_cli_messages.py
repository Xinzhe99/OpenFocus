"""Human-facing stack CLI messages for the shipped OpenFocus languages."""
import json
from pathlib import Path
import sys

# Read the catalog directly because importing locales initializes Qt.
_ROOT = Path(sys._MEIPASS) if hasattr(sys, "_MEIPASS") else Path(__file__).resolve().parents[1]
_CATALOG = _ROOT / "locales" / "catalog" / "cli_messages.json"
_DATA = json.loads(_CATALOG.read_text(encoding="utf-8"))
_LANGS = tuple(_DATA["langs"])
_RAW = {k: tuple(v) for k, v in _DATA["raw"].items()}

MESSAGES = {key: dict(zip(_LANGS, values)) for key, values in _RAW.items()}
