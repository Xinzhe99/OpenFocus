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


def test_native_gui_catalog_include_is_in_sync():
    gen = _load_generator()
    assert gen.OUTPUT.read_text(encoding="utf-8") == gen.render()


def test_native_gui_catalog_mapping_is_explicit_and_complete():
    gen = _load_generator()
    native = gen.native_add_strings()
    packs = gen.load_packs()
    mapping = gen.NATIVE_CATALOG_KEYS
    assert len(mapping) >= 50
    assert len(set(mapping.values())) == len(mapping)
    for english, key in mapping.items():
        assert english in native
        assert gen.normalize(packs["en"][key]) == gen.normalize(english)
        for code in gen.LANGUAGES:
            assert packs[code][key]
    # Native strings without an explicit mapping stay English fallbacks.
    assert "Start Render" in native and "Start Render" not in mapping
    assert "Reset Parameters" in native and "Reset Parameters" not in mapping
