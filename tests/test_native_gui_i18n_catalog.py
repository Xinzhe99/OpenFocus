"""Guard the native Qt6 GUI catalog mapping and generated translations."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "tools" / "gen_native_gui_i18n_catalog.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("gen_native_gui_i18n_catalog", GENERATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXPECTED_LANGUAGES = {
    "en", "zh", "ja", "ko", "fr", "de", "es", "ru", "pt", "it", "nl", "pl",
}


def test_native_gui_catalog_covers_all_languages():
    gen = _load_generator()
    assert set(("en", "zh", *gen.LANGUAGES)) == EXPECTED_LANGUAGES
    assert len(gen.LANGUAGES) == 10
    packs = gen.load_packs()
    assert set(packs) == EXPECTED_LANGUAGES - {"zh"}
    assert (gen.CATALOG_DIR / "zh.json").is_file()
    for _english, key in gen.mapping_items():
        for pack in packs.values():
            assert pack.get(key)


def test_native_gui_catalog_include_is_in_sync():
    gen = _load_generator()
    assert gen.OUTPUT.read_text(encoding="utf-8") == gen.render()


def test_native_gui_catalog_mapping_is_explicit_and_complete():
    gen = _load_generator()
    native = gen.native_add_strings()
    packs = gen.load_packs()
    mapping = gen.NATIVE_CATALOG_KEYS
    aliases = gen.NATIVE_CATALOG_ALIAS_KEYS
    items = gen.mapping_items()
    assert len(items) >= 80
    assert len(items) == len(set(gen.NATIVE_CATALOG_KEYS) | set(aliases))
    assert len(mapping) >= 70
    for english, key in items:
        assert english in native
        for code in gen.LANGUAGES:
            assert packs[code][key]
    for english, key in mapping.items():
        assert gen.canonical(packs["en"][key]) == gen.canonical(english)
    for english, (key, expected) in aliases.items():
        assert gen.normalize(packs["en"][key]) == gen.normalize(expected)
    # Native strings without an explicit mapping stay English fallbacks.
    assert "Start Render" in native and "Start Render" not in mapping
    assert "Reset Parameters" in native and "Reset Parameters" not in mapping
    assert "Start Render" not in aliases and "Reset Parameters" not in aliases
