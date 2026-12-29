"""OpenFocus localization package with lazy JSON catalog loading."""
import datetime
import importlib
import logging
import os
from importlib.util import find_spec
from typing import Any

from constants import LANGUAGE_PACK_ORDER

_logger = logging.getLogger("openfocus.locales")


_locale_detector = None
_slot_alive_check = None


def register_qt_hooks(*, locale_detector=None, slot_alive_check=None) -> None:
    """Register optional desktop Qt hooks for system locale and QObject slot liveness."""
    global _locale_detector, _slot_alive_check
    if locale_detector is not None:
        _locale_detector = locale_detector
    if slot_alive_check is not None:
        _slot_alive_check = slot_alive_check


def _detect_system_locale_name() -> str:
    if _locale_detector is not None:
        try:
            if name := _locale_detector():
                return str(name)
        except Exception:
            _logger.debug("Registered locale detector failed", exc_info=True)
    for env_key in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        val = (os.environ.get(env_key) or "").strip()
        if val and val.upper() not in ("C", "POSIX", "C.UTF-8"):
            return val.split(":", 1)[0].split(".", 1)[0]
    try:
        import locale as _locale
        loc = _locale.getlocale()[0]
        if loc:
            return str(loc)
    except Exception:
        _logger.debug("stdlib locale.getlocale() failed", exc_info=True)
    return ""


class _Signal:
    """Lightweight pure-Python signal matching Qt's connect/disconnect/emit API."""

    def __init__(self) -> None:
        self._slots: list[Any] = []

    def connect(self, slot: Any, *_args: object, **_kwargs: object) -> None:
        if callable(slot) and slot not in self._slots:
            self._slots.append(slot)

    def disconnect(self, slot: Any = None) -> None:
        if slot is None:
            self._slots.clear()
            return
        try:
            self._slots.remove(slot)
        except ValueError:
            pass

    def emit(self, *args: object) -> None:
        alive_check = _slot_alive_check
        stale: list[Any] = []
        for slot in list(self._slots):
            if alive_check is not None:
                try:
                    if not alive_check(slot):
                        stale.append(slot)
                        continue
                except Exception:
                    _logger.debug("Slot liveness check failed", exc_info=True)
            try:
                slot(*args)
            except RuntimeError:
                stale.append(slot)
        for dead in stale:
            try:
                self._slots.remove(dead)
            except ValueError:
                pass


from ._catalog import load_feature

_OVERLAY_CACHE: dict[str, Any] = {}
_OVERLAY_EXPORTS = {
    "_INIT_OVERLAYS": "overlays",
    "_GALLERY_EXTRA_KEYS": "gallery_keys",
    "_GALLERY_EXTRA_TEXT": "gallery_text",
    "_ALIGNMENT_CONTROLS_KEYS": "alignment_keys",
    "_DEVELOPER_OPTIONS_KEYS": "developer_keys",
}


def _overlays() -> dict[str, Any]:
    """Parse the large init_overlays catalog once, on first translation-table build."""
    if not _OVERLAY_CACHE:
        data = load_feature("init_overlays")
        _OVERLAY_CACHE.update(
            overlays=data,
            gallery_keys=tuple(data["gallery_extra_keys"]),
            gallery_text={k: tuple(v) for k, v in data["gallery_extra_text"].items()},
            alignment_keys=tuple(data["alignment_controls_keys"]),
            developer_keys=tuple(data["developer_options_keys"]),
        )
    return _OVERLAY_CACHE

_LAZY_EXPORT_FEATURES = {
    "BATCH_OME_TRANSLATIONS": "batch_ome",
    "FUSION_MASK_TRANSLATIONS": "fusion_mask",
    "MICROSCOPE_SCAN_TRANSLATIONS": "microscope_scan",
    "RETOUCH_PROJECT_TRANSLATIONS": "retouch_project",
    "SHARPNESS_CURVE_TRANSLATIONS": "sharpness_curve",
    "RETOUCH_MACRO_TRANSLATIONS": "retouch_macro",
}


def __getattr__(name: str) -> Any:
    """Keep optional package-level translation attributes available on demand."""
    if name == "ZH":
        from .zh import ZH
        return ZH
    if name == "EN":
        from .en import EN
        return EN
    if name in _OVERLAY_EXPORTS:
        return _overlays()[_OVERLAY_EXPORTS[name]]
    feature = _LAZY_EXPORT_FEATURES.get(name)
    if feature is not None:
        return load_feature(feature)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_PACK_CACHE: dict[str, Any] = {}


def _feature_pack(name: str, code: str) -> dict[str, str] | None:
    if name not in _PACK_CACHE:
        try:
            _PACK_CACHE[name] = load_feature(name)
        except Exception:
            _PACK_CACHE[name] = {}
    return _PACK_CACHE[name].get(code)


def _gallery_pack(code: str) -> dict[str, str] | None:
    if "gallery" not in _PACK_CACHE:
        try:
            from .gallery_i18n import GALLERY_TRANSLATIONS
            _PACK_CACHE["gallery"] = GALLERY_TRANSLATIONS
        except Exception:
            _PACK_CACHE["gallery"] = {}
    return _PACK_CACHE["gallery"].get(code)


def _context_help_pack(code: str) -> dict[str, str] | None:
    try:
        from .context_help_i18n import _context_help_pack as _load_pack
        return _load_pack(code)
    except Exception:
        _logger.debug("context help pack failed for %s", code, exc_info=True)
        return None


_KEYED_FEATURE_PACKS = (
    "raw_develop",
    "render_queue",
    "substack",
    "retouch_macro",
    "live_preview",
    "watch_templates",
    "pro_exports",
    "export_3d",
    "batch_ome",
    "fusion_mask",
    "microscope_scan",
    "retouch_project",
    "ui_polish",
    "stackmff_v4",
    "sharpness_curve",
    "advanced_settings",
    "batch_frame_range",
    "multi_instance",
    "recover_detail",
    "retouch_detail",
)


def _apply_pack_overlays(code: str, table: dict) -> dict:
    """Apply runtime overrides to a loaded pack without touching other packs."""
    cache = _overlays()
    ov = cache["overlays"]
    title = ov["manual_titles"].get(code)
    if title is not None:
        table["menu_github_manual"] = f"{title} (GitHub)"
    about = ov["about_labels"].get(code)
    if about is not None:
        table.update(zip(("menu_about", "about_license", "about_eula"), about))
    support = ov["support_text"].get(code)
    if support is not None:
        table.update(zip(ov["support_keys"], support))
        table["support_alipay"] = "支付宝 Alipay" if code == "zh" else "Alipay"
    labels = ov["slider_labels"].get(code)
    if labels is not None:
        table.update(zip(
            ("label_of_radius", "label_of_smoothing", "label_of_feather", "label_of_smoothing_a_hint"),
            labels,
        ))
    hint = ov["whole_level_hints"].get(code)
    if hint is not None:
        table["whole_level_saved_value"] = hint
    examples = ov["parameter_help_examples"].get(code)
    if examples is not None:
        table.update(zip(ov["parameter_help_keys"], examples))
    bound = ov["upper_bounds"].get(code)
    if bound is not None:
        table["storage_available_upper_bound"] = bound
    gallery = _gallery_pack(code)
    if gallery:
        table.update(gallery)
    for text_field, keys in (
        ("gallery_extra_text", cache["gallery_keys"]),
        ("alignment_controls_text", cache["alignment_keys"]),
        ("developer_options_text", cache["developer_keys"]),
    ):
        vals = ov[text_field].get(code)
        if vals is not None:
            table.update(zip(keys, vals))
    table.update(zip(
        ("roi_input_x", "roi_input_y", "roi_input_width", "roi_input_height"),
        ov["roi_coordinate_labels"].get(code, ov["roi_coordinate_labels"]["en"]),
    ))
    render_timings = ov["render_timing_labels"].get(code)
    if render_timings:
        seconds = "초" if code == "ko" else " с" if code == "ru" else " s"
        table.update((key, f"{label}: {{:.2f}}{seconds}") for key, label in zip(ov["render_timing_keys"], render_timings))
    for feat in ("raw_develop", "render_queue", "substack", "retouch_macro", "live_preview", "watch_templates", "pro_exports", "export_3d"):
        pack = _feature_pack(feat, code)
        if pack:
            table.update(pack)
    context_help = _context_help_pack(code)
    if context_help:
        table.update(context_help)
    for feat in _KEYED_FEATURE_PACKS[8:]:
        pack = _feature_pack(feat, code)
        if pack:
            table.update(pack)
    return table


class TranslationManager:
    def __init__(self):
        self.languageChanged = _Signal()

        detected = None
        try:
            name = _detect_system_locale_name()
            detected = self._match_locale(name) if name else None
        except Exception:
            detected = None
        if detected is None:
            try:
                offset = datetime.datetime.now().astimezone().utcoffset()
                if offset is not None and int(offset.total_seconds()) == 28800:
                    detected = "zh"
            except Exception:
                _logger.debug("UTC offset detection failed", exc_info=True)

        self._translations = {}
        self._unavailable_packs = set()
        self._extra_attempted = False
        self._all_loaded = False

        self._current_lang = (
            detected if detected in self.PACK_ORDER
            else (detected if detected and self.has_language(detected) else "en")
        )

    def _ensure_en(self) -> None:
        """Build the English table on first use instead of at package import time."""
        if "en" not in self._translations:
            from .en import EN
            self._translations["en"] = _apply_pack_overlays("en", dict(EN))

    @property
    def current_lang(self):
        return self._current_lang

    @current_lang.setter
    def current_lang(self, lang_code):
        self.has_language(lang_code)
        self._current_lang = lang_code

    @property
    def translations(self):
        self._ensure_all_packs_loaded()
        return self._translations

    @translations.setter
    def translations(self, value):
        self._translations = value
        self._all_loaded = True

    PACK_ORDER = LANGUAGE_PACK_ORDER
    LANG_NAMES = {
        "en": "English", "zh": "中文", "ja": "日本語", "es": "Español",
        "de": "Deutsch", "fr": "Français", "ru": "Русский",
        "ko": "한국어", "pt": "Português", "it": "Italiano",
        "nl": "Nederlands", "pl": "Polski",
    }

    @staticmethod
    def _match_locale(name: str):
        """Map a QLocale name ('pt_BR', 'zh_Hans_CN') onto a pack code."""
        if not name:
            return None
        low = name.lower().replace("-", "_")
        primary = low.split("_")[0]
        if primary in ("c", "posix"):
            return None
        if primary in ("zh", "ja", "ko", "pt"):
            return primary
        return primary or None

    def _load_extra_packs(self) -> None:
        if self._extra_attempted:
            return
        self._extra_attempted = True
        try:
            from ._extra import EXTRA_TRANSLATIONS
            if not isinstance(EXTRA_TRANSLATIONS, dict):
                raise TypeError("extra language packs must be a dictionary")
            self._ensure_en()
            loaded = {}
            for lang_code, lang_dict in EXTRA_TRANSLATIONS.items():
                if not isinstance(lang_code, str) or not isinstance(lang_dict, dict) or not lang_dict:
                    raise ValueError("extra language pack has no non-empty language dictionary")
                merged = {**self._translations.get(lang_code, {}), **lang_dict}
                loaded[lang_code] = _apply_pack_overlays(lang_code, merged)
            self._translations.update(loaded)
        except (ImportError, OSError, SyntaxError, ValueError, TypeError, KeyError) as exc:
            _logger.warning("extra language pack failed to load: %s", exc)

    def _scan_extra_pack_codes(self, warn_on_error: bool = False):
        here = os.path.dirname(os.path.abspath(__file__))
        try:
            files = os.listdir(here)
        except FileNotFoundError:
            return set()
        except OSError as exc:
            if warn_on_error:
                _logger.warning("cannot scan for language packs: %s", exc)
            return set()
        return {
            fname[:-3]
            for fname in files
            if fname.endswith(".py") and not fname.startswith("_") and len(fname) == 5
        }

    def _load_pack(self, code: str) -> None:
        self._ensure_en()
        if code in self._translations or code in self._unavailable_packs:
            return
        if code in ("ja", "es"):
            self._load_extra_packs()
            if code in self._translations:
                return
        try:
            if code == "zh":
                from .zh import ZH
                pack = ZH
            else:
                module = importlib.import_module(f".{code}", __name__)
                pack = getattr(module, "PACK", None)
            if not isinstance(pack, dict) or not pack:
                raise ValueError("module has no non-empty language dictionary")
            self._translations[code] = _apply_pack_overlays(code, dict(pack))
        except (ImportError, OSError, SyntaxError, ValueError, TypeError, KeyError) as exc:
            self._unavailable_packs.add(code)
            _logger.warning("language pack '%s' failed to load: %s", code, exc)

    def _ensure_all_packs_loaded(self) -> None:
        if self._all_loaded:
            return
        self._ensure_en()
        self._load_pack("zh")
        self._load_extra_packs()
        candidates = set(self.PACK_ORDER) | self._scan_extra_pack_codes(warn_on_error=True)
        for code in sorted(candidates):
            self._load_pack(code)
        self._all_loaded = True

    def has_language(self, code):
        """Check that a language can be used, loading its pack on demand."""
        if code == "en":
            return True
        if code in self._translations:
            return True
        if not code or self._all_loaded or code in self._unavailable_packs:
            return False
        if code in self.PACK_ORDER or code in self._scan_extra_pack_codes():
            self._load_pack(code)
        return code in self._translations

    def _language_labels(self, codes):
        shipped = [code for code in self.PACK_ORDER if code == "en" or code in codes]
        extras = sorted(codes - set(self.PACK_ORDER))
        return [(code, self.LANG_NAMES.get(code, code.upper())) for code in (*shipped, *extras)]

    def menu_languages(self):
        """List installed languages without importing unused shipped packs."""
        if self._all_loaded:
            return self.available_languages()
        self._ensure_en()
        codes = set(self._translations)
        for code in self.PACK_ORDER:
            if code in codes or code in self._unavailable_packs:
                continue
            if (code in ("ja", "es") and not self._extra_attempted
                    and find_spec("._extra", __name__) is not None) or find_spec(f".{code}", __name__) is not None:
                codes.add(code)
        for code in sorted(self._scan_extra_pack_codes() - set(self.PACK_ORDER)):
            self._load_pack(code)
            if code in self._translations:
                codes.add(code)
        return self._language_labels(codes)

    def available_languages(self):
        """Return the labels of the packs that loaded successfully, in menu order."""
        self._ensure_all_packs_loaded()
        return self._language_labels(self._translations.keys())

    def set_language(self, lang_code):
        if self.has_language(lang_code):
            self._current_lang = lang_code
            self.languageChanged.emit()

    def get(self, key, default=None):
        self._ensure_en()
        lang = self.current_lang
        if lang != "en" and lang not in self._translations and not self.has_language(lang):
            lang = "en"
        val = self._translations.get(lang, {}).get(key)
        if val is None:
            val = self._translations.get("en", {}).get(key)
        return val if val is not None else (default if default is not None else key)

    def t(self, key):
        return self.get(key)


trans = TranslationManager()
