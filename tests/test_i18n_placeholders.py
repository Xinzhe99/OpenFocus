"""Every shipped language pack must be complete, loadable, placeholder-safe, and menu-wired."""
import importlib
import logging
import os
import re
from types import SimpleNamespace

import pytest

import locales
from locales import TranslationManager, trans

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_PCT = re.compile(r"%[sdf]")

# Ships with the repo; keep this list in sync only when adding a pack.
EXPECTED_PACKS = {"de", "fr", "ru", "ko", "pt", "it", "nl", "pl"}


def _placeholders(text):
    return set(_PLACEHOLDER.findall(str(text)))


def _break_de_pack(monkeypatch):
    original_import = importlib.import_module

    def import_pack(name, package=None):
        if name == ".de" and package == "locales":
            raise ImportError("simulated broken pack")
        return original_import(name, package)

    monkeypatch.setattr(locales.os, "listdir", lambda _: [])
    monkeypatch.setattr(importlib, "import_module", import_pack)


def test_every_pack_is_discovered():
    """No pack file may exist without being loaded (import errors are loud)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    package = os.path.join(here, "locales")
    on_disk = {
        name[:-3]
        for name in os.listdir(package)
        if name.endswith(".py") and not name.startswith("_") and len(name[:-3]) == 2
    } - {"en", "zh"}
    missing = on_disk - set(trans.translations)
    assert not missing, (
        f"language pack modules exist but did not load: {sorted(missing)} — "
        "check the warning printed by TranslationManager._load_language_packs"
    )


def test_new_and_extra_packs_are_present():
    import locales._extra  # noqa: F401  SyntaxError must surface directly

    assert EXPECTED_PACKS | {"ja", "es"} <= set(trans.translations), (
        f"missing packs: {sorted((EXPECTED_PACKS | {'ja', 'es'}) - set(trans.translations))}"
    )


def test_every_pack_completeness_placeholders_and_translation_coverage():
    english = trans.translations["en"]
    assert english, "English translation table is empty"
    placeholder_keys = [k for k, v in english.items() if _placeholders(v)]
    pct_keys = [k for k, v in english.items() if _PCT.search(str(v))]
    assert placeholder_keys, "no format-string keys found; the test lost its purpose"

    for code, table in trans.translations.items():
        if code == "en":
            continue
        missing = set(english) - set(table)
        assert not missing, f"{code}: {len(missing)} missing keys, e.g. {sorted(missing)[:5]}"
        for key in placeholder_keys:
            want, got = _placeholders(english[key]), _placeholders(table[key])
            assert got == want, f"{code}: '{key}' must use {sorted(want)}, got {sorted(got)}"
        for key in pct_keys:
            want = set(_PCT.findall(str(english[key])))
            got = set(_PCT.findall(str(table[key])))
            assert got == want, f"{code}: '{key}' lost a %-specifier"
        identical = sum(1 for k, v in table.items() if v == english.get(k))
        ratio = identical / max(1, len(english))
        assert ratio < 0.35, (
            f"{code}: {ratio:.0%} of strings are identical to English — the pack looks untranslated"
        )


def test_available_languages_and_menu_labels():
    langs = trans.available_languages()
    codes = [c for c, _label in langs]
    assert "en" in codes
    for code in trans.translations:
        assert code in codes, f"{code} is loaded but absent from the language menu"
    assert len(codes) == len(set(codes)), "duplicate language codes in the menu"
    for code, label in langs:
        assert label and label.strip(), f"{code} has an empty menu label"


@pytest.mark.parametrize("locale_name,expected", [
    ("zh_CN", "zh"), ("zh_Hans_CN", "zh"), ("ja_JP", "ja"), ("ko_KR", "ko"),
    ("de_DE", "de"), ("fr_FR", "fr"), ("pt_BR", "pt"), ("ru_RU", "ru"),
    ("it_IT", "it"), ("nl_NL", "nl"), ("pl_PL", "pl"), ("en_US", "en"),
    ("C", None), ("", None),
])
def test_locale_matching(locale_name, expected):
    assert TranslationManager._match_locale(locale_name) == expected


def test_set_language_and_autodetect_fallback():
    manager = TranslationManager()
    assert manager.current_lang in manager.translations
    for code in manager.translations:
        manager.set_language(code)
        assert manager.current_lang == code
        assert manager.t("menu_file")
    manager.set_language("en")


@pytest.mark.parametrize("scan_error", [False, True])
def test_known_packs_load_without_source_directory(monkeypatch, scan_error):
    def scan(_path):
        if scan_error:
            raise FileNotFoundError("archived modules")
        return []

    monkeypatch.setattr(locales.os, "listdir", scan)
    manager = TranslationManager()
    assert [code for code, _ in manager.available_languages()] == list(manager.PACK_ORDER)
    for code in manager.PACK_ORDER:
        manager.set_language(code)
        assert manager.current_lang == code
        assert manager.t("menu_file") == manager.translations[code]["menu_file"]


@pytest.mark.parametrize("locale_name,code", [("de_DE", "de"), ("ko_KR", "ko"), ("pl_PL", "pl")])
def test_autodetect_with_archived_packs(monkeypatch, locale_name, code):
    detected = TranslationManager._match_locale(locale_name)
    monkeypatch.setattr(locales.os, "listdir", lambda _: [])
    monkeypatch.setattr(TranslationManager, "_match_locale", staticmethod(lambda _: detected))
    assert TranslationManager().current_lang == code


def test_extra_source_pack_is_still_discovered(monkeypatch):
    original_import = importlib.import_module

    def import_pack(name, package=None):
        if name == ".xx" and package == "locales":
            return SimpleNamespace(PACK={"menu_file": "Example"})
        if name == ".yy" and package == "locales":
            return SimpleNamespace(PACK={})
        return original_import(name, package)

    monkeypatch.setattr(locales.os, "listdir", lambda _: ["xx.py", "yy.py", "_x.py", "long.py"])
    monkeypatch.setattr(importlib, "import_module", import_pack)
    manager = TranslationManager()
    offered = dict(manager.menu_languages())
    assert "xx" in offered and "yy" not in offered
    assert manager.translations["xx"]["menu_file"] == "Example"
    assert "xx" in dict(manager.available_languages())


def test_syntax_error_in_discovered_pack_keeps_language_menu_usable(monkeypatch, tmp_path, caplog):
    (tmp_path / "zz.py").write_text("PACK = {\n", encoding="utf-8")
    monkeypatch.setattr(locales, "__path__", [*locales.__path__, str(tmp_path)])
    monkeypatch.setattr(TranslationManager, "_scan_extra_pack_codes", lambda *_a, **_kw: {"zz"})
    with caplog.at_level(logging.WARNING, logger="openfocus.locales"):
        languages = dict(TranslationManager().menu_languages())
    assert "en" in languages and "fr" in languages and "zz" not in languages
    assert "language pack 'zz' failed to load" in caplog.text


@pytest.mark.parametrize("invalid", [[], {"zz": {}}])
def test_malformed_extra_pack_keeps_valid_languages_available(monkeypatch, caplog, invalid):
    from locales import _extra

    monkeypatch.setattr(_extra, "EXTRA_TRANSLATIONS", invalid)
    with caplog.at_level(logging.WARNING, logger="openfocus.locales"):
        languages = dict(TranslationManager().available_languages())
    assert "en" in languages and "fr" in languages and "zz" not in languages
    assert "extra language pack failed to load" in caplog.text


def test_failed_pack_does_not_hide_other_packs(monkeypatch, caplog):
    _break_de_pack(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="openfocus.locales"):
        manager = TranslationManager()
    assert [code for code, _ in manager.available_languages()] == [
        code for code in manager.PACK_ORDER if code != "de"
    ]
    manager.set_language("en")
    assert manager.get("menu_file") == manager.translations["en"]["menu_file"]
    manager.set_language("de")
    assert manager.current_lang == "en"
    manager.set_language("fr")
    manager.translations["fr"].pop("menu_file", None)
    assert manager.get("menu_file") == manager.translations["en"]["menu_file"]
    assert "simulated broken pack" in caplog.text


def test_frozen_missing_locales_dir_scan_is_silent(monkeypatch, caplog):
    def missing_dir(_path):
        raise FileNotFoundError("no frozen locales dir")

    monkeypatch.setattr(locales.os, "listdir", missing_dir)
    manager = TranslationManager()
    with caplog.at_level(logging.WARNING, logger="openfocus.locales"):
        assert manager._scan_extra_pack_codes(warn_on_error=True) == set()
    assert "cannot scan for language packs" not in caplog.text


def test_failed_pack_warning_reaches_session_log(monkeypatch, tmp_path):
    from utils.logging_setup import session_log_excerpt, setup_logging, shutdown_logging

    _break_de_pack(monkeypatch)
    setup_logging(tmp_path)
    try:
        manager = TranslationManager()
        assert "fr" in dict(manager.available_languages())
        logging.getLogger("openfocus").warning("control session sentinel")
        excerpt = session_log_excerpt()
    finally:
        shutdown_logging()

    assert "control session sentinel" in excerpt
    assert "simulated broken pack" in excerpt
