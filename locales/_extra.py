"""Core Japanese and Spanish translation packs loaded from JSON catalog."""
from ._catalog import load_base_pack

EXTRA_TRANSLATIONS = {
    "ja": load_base_pack("ja"),
    "es": load_base_pack("es"),
}
