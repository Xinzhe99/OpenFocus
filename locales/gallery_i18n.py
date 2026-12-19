"""12-language localization dictionary for OpenFocus Gallery & Community UI."""
from __future__ import annotations

from collections.abc import Callable, Iterator, MutableMapping
from html import escape
import logging
import sys
from typing import Any, Mapping

from ._catalog import load_gallery_pack

_logger = logging.getLogger(__name__)

GALLERY_LANGUAGES: tuple[str, ...] = (
    "en", "zh", "ja", "es", "de", "fr", "it", "ko", "nl", "pl", "pt", "ru",
)

AI_TAG_KEYS: tuple[str, ...] = (
    "insects", "arachnids", "botanical", "fungi", "minerals", "microscopy",
    "watches_jewelry", "electronics", "wildlife", "water_ice",
    "product_still_life", "abstract_texture", "other",
)

INTEREST_KEYS: tuple[str, ...] = AI_TAG_KEYS[:-1]

REPORT_REASON_KEYS: tuple[str, ...] = (
    "nsfw_explicit", "spam_advertising", "harassment_hate",
    "copyright_plagiarism", "off_topic_low_quality", "privacy_violation", "other",
)

NOTIFICATION_TYPE_KEYS: tuple[str, ...] = (
    "work_liked", "work_commented", "comment_replied", "comment_upvoted",
    "work_downloaded", "user_followed", "work_featured", "leaderboard_ranked",
    "honor_card_awarded", "points_granted", "points_recharged", "work_removed",
    "comment_removed", "system_announcement", "comment_liked", "new_follower",
    "work_rejected_nsfw", "work_hidden_reports", "comment_removed_policy",
    "leaderboard_award", "points_redeemed", "points_purchased", "points_gifted",
)

BADGE_KEYS: tuple[str, ...] = (
    "pioneer_creator", "top_7d", "top_1m", "top_6m", "top_1y",
    "top_3y", "top_5y", "featured_work", "pro_supporter",
)

CONTENT_REJECTION_REASON_KEYS: tuple[str, ...] = (
    "nsfw_explicit", "violence_gore", "hate_symbol", "spam_watermark", "policy_violation",
)

ERROR_CODE_KEYS: tuple[str, ...] = (
    "unauthorized", "account_disabled", "gallery_disabled", "gallery_terms_required",
    "privacy_restricted", "forbidden", "not_found", "invalid_request",
    "invalid_nickname", "nickname_taken", "invalid_media", "file_too_large",
    "danmaku_too_long", "comment_too_long", "danmaku_reply_not_allowed",
    "cannot_follow_self", "download_disabled", "content_rejected", "already_reported",
    "report_limit_reached", "danmaku_cooldown", "rate_limited", "insufficient_points",
    "upload_not_found", "upload_expired", "upload_incomplete", "batch_limit_exceeded",
    "invalid_redeem_code", "redeem_code_used", "redeem_code_expired", "invalid_pack",
    "payments_unavailable", "moderation_unavailable", "provider_error", "internal_error",
)

LEADERBOARD_PERIOD_KEYS: tuple[str, ...] = ("7d", "1m", "6m", "1y", "3y", "5y")

_EN: dict[str, str] = load_gallery_pack("en")

_LAZY_PACK_BUILDERS: dict[str, Callable[[], dict[str, str]]] = {
    lang: (lambda code=lang: load_gallery_pack(code))
    for lang in GALLERY_LANGUAGES
    if lang != "en"
}


class _LazyGalleryTranslations(MutableMapping[str, dict[str, str]]):
    """Mapping of all 12 gallery translation packs that materializes inactive locales lazily."""

    def __init__(self, initial: dict[str, dict[str, str]], builders: Mapping[str, Callable[[], dict[str, str]]]) -> None:
        self._loaded: dict[str, dict[str, str]] = dict(initial)
        self._builders = dict(builders)

    def _ensure(self, key: str) -> dict[str, str]:
        table = self._loaded.get(key)
        if table is None:
            builder = self._builders.get(key)
            if builder is None:
                raise KeyError(key)
            table = builder()
            self._loaded[key] = table
        return table

    def __getitem__(self, key: str) -> dict[str, str]:
        return self._ensure(key)

    def __setitem__(self, key: str, value: dict[str, str]) -> None:
        self._loaded[key] = value

    def __delitem__(self, key: str) -> None:
        if key in self._loaded or key in self._builders:
            self._loaded.pop(key, None)
            self._builders.pop(key, None)
            return
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        seen: set[str] = set()
        for lang in GALLERY_LANGUAGES:
            if lang in self._loaded or lang in self._builders:
                seen.add(lang)
                yield lang
        for lang in list(self._loaded):
            if lang not in seen:
                yield lang

    def __len__(self) -> int:
        return len(set(self._loaded) | set(self._builders))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in self._loaded or key in self._builders)


GALLERY_TRANSLATIONS: MutableMapping[str, dict[str, str]] = _LazyGalleryTranslations(
    {"en": _EN},
    _LAZY_PACK_BUILDERS,
)


def _get_trans() -> Any:
    mod = sys.modules.get("locales")
    if mod is not None:
        trans_obj = getattr(mod, "trans", None)
        if trans_obj is not None:
            return trans_obj
    try:
        from locales import trans
        return trans
    except Exception:
        _logger.debug("locales.trans lazy import failed", exc_info=True)
        return None


def t_gallery(key: str, lang: str | None = None, **kwargs: Any) -> str:
    """Resolve a Gallery/Account i18n string across all 12 OpenFocus languages."""
    template: str | None = None
    active_lang = lang

    if active_lang is None:
        try:
            trans = _get_trans()
            if trans is None:
                active_lang = "en"
            else:
                active_lang = getattr(trans, "current_lang", "en") or "en"
                loaded = getattr(trans, "_translations", None)
                if isinstance(loaded, Mapping):
                    lang_table = loaded.get(active_lang)
                    if isinstance(lang_table, Mapping) and key in lang_table:
                        template = lang_table[key]
                else:
                    lang_table = getattr(trans, "translations", {}).get(active_lang, {})
                    if key in lang_table:
                        template = trans.t(key)
        except Exception:
            active_lang = "en"

    if template is None:
        table = GALLERY_TRANSLATIONS.get(active_lang or "en", {})
        template = table.get(key)
    if template is None:
        template = GALLERY_TRANSLATIONS["en"].get(key, key)

    if kwargs:
        try:
            return template.format(**kwargs)
        except (KeyError, ValueError, IndexError):
            return template
    return template


_PERIOD_ALIASES: dict[str, str] = {
    "weekly": "7d",
    "monthly": "1m",
    "half_yearly": "6m",
    "yearly": "1y",
    "annual": "1y",
}


def normalize_period_key(period_key: Any) -> str:
    """Normalize server period names (e.g. weekly/monthly/yearly) to canonical keys."""
    raw = str(period_key or "").strip().lower()
    return _PERIOD_ALIASES.get(raw, raw)


def translate_tag(tag_key: str, lang: str | None = None) -> str:
    return t_gallery(f"gallery_tag_{tag_key}", lang=lang)


def translate_report_reason(reason_key: str, lang: str | None = None) -> str:
    report_key = f"gallery_report_reason_{reason_key}"
    if report_key in GALLERY_TRANSLATIONS["en"]:
        return t_gallery(report_key, lang=lang)
    reject_key = f"gallery_reject_reason_{reason_key}"
    if reject_key in GALLERY_TRANSLATIONS["en"]:
        return t_gallery(reject_key, lang=lang)
    return t_gallery(report_key, lang=lang)


def translate_rejection_reason(reason_key: str, lang: str | None = None) -> str:
    key = f"gallery_reject_reason_{reason_key}"
    if key in GALLERY_TRANSLATIONS["en"]:
        return t_gallery(key, lang=lang)
    report_key = f"gallery_report_reason_{reason_key}"
    if report_key in GALLERY_TRANSLATIONS["en"]:
        return t_gallery(report_key, lang=lang)
    return translate_error(reason_key, lang=lang)


def translate_badge(badge_key: str, lang: str | None = None) -> str:
    return t_gallery(f"gallery_badge_{badge_key}", lang=lang)


def translate_period(period_key: str, lang: str | None = None) -> str:
    normalized = normalize_period_key(period_key)
    key = f"gallery_period_{normalized}"
    if key in GALLERY_TRANSLATIONS["en"]:
        return t_gallery(key, lang=lang)
    return str(period_key or "")


def translate_error(error_code: str, lang: str | None = None) -> str:
    key = f"gallery_err_{error_code}"
    if key in GALLERY_TRANSLATIONS["en"]:
        return t_gallery(key, lang=lang)
    return t_gallery("gallery_err_internal_error", lang=lang)


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def format_notification(notification: Any, lang: str | None = None) -> str:
    """Render a notification purely from its structured English type & fields."""
    notif_type = str(
        _field(notification, "type")
        or _field(notification, "notification_type")
        or "system_announcement"
    )
    payload = (
        _field(notification, "params")
        or _field(notification, "payload")
        or _field(notification, "data")
        or {}
    )
    if not isinstance(payload, Mapping):
        payload = {}

    def _get(name: str, default: Any = "") -> Any:
        val = _field(notification, name, None)
        if val is not None and val != "":
            return val
        val = payload.get(name)
        return default if val is None else val

    actors = _get("actors", None)
    actor_raw = _get("actor_nickname", "") or _get("actor_name", "") or _get("actor", "")
    if isinstance(actor_raw, Mapping):
        actor = str(actor_raw.get("nickname") or actor_raw.get("name") or "")
    else:
        actor = str(actor_raw or "")
    if not actor and isinstance(actors, (list, tuple)) and actors:
        first = actors[0]
        actor = str(first.get("nickname", first) if isinstance(first, Mapping) else first)
    if not actor:
        actor = t_gallery("gallery_author_label", lang=lang)

    count_raw = _get("actor_count", None)
    if count_raw is None:
        count_raw = _get("count", 1)
    try:
        count = max(1, int(count_raw))
    except (TypeError, ValueError):
        count = 1
    others = max(0, count - 1)

    work_title = str(_get("work_title", "") or t_gallery("gallery_untitled_work", lang=lang))
    period_raw = str(_get("period", "7d") or "7d")
    period = translate_period(period_raw, lang=lang) or period_raw
    rank = _get("rank", 1)
    points_val = _get("points", None)
    if points_val is None or points_val == "":
        points_val = _get("points_awarded", None)
    points = 0 if (points_val is None or points_val == "") else points_val
    reason_raw = str(_get("reason", "") or "policy_violation")
    reason = translate_rejection_reason(reason_raw, lang=lang)
    detail = str(_get("detail", "") or _get("message_key", ""))
    if detail and detail in GALLERY_TRANSLATIONS["en"]:
        detail = t_gallery(detail, lang=lang)

    if notif_type == "work_liked" and others <= 0:
        template_key = "gallery_notif_work_liked_single"
    else:
        template_key = f"gallery_notif_{notif_type}"
        if template_key not in GALLERY_TRANSLATIONS["en"]:
            template_key = "gallery_notif_system_announcement"

    return t_gallery(
        template_key,
        lang=lang,
        actor=actor,
        others=others,
        count=count,
        work_title=work_title,
        period=period,
        rank=rank,
        points=points,
        reason=reason,
        detail=detail or notif_type,
    )


def normalize_lang_code(raw: Any) -> str:
    """Normalize a language/locale code to its lowercase primary subtag."""
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip().lower().replace("_", "-")
    if not cleaned:
        return ""
    primary = cleaned.split("-", 1)[0]
    if 2 <= len(primary) <= 8 and primary.isascii() and primary.isalpha():
        return primary
    return ""


def current_ui_language(default: str = "en") -> str:
    """Return the active OpenFocus UI language code normalized for Gallery APIs."""
    try:
        trans = _get_trans()
        if trans is None:
            return normalize_lang_code(default) or "en"
        lang = normalize_lang_code(getattr(trans, "current_lang", default))
        return lang or normalize_lang_code(default) or "en"
    except Exception:
        _logger.debug("UI language resolution failed", exc_info=True)
        return normalize_lang_code(default) or "en"


def resolve_comment_translation(
    comment: Any,
    *,
    mode: str = "auto",
    target_lang: str | None = None,
) -> tuple[str, bool]:
    """Return ``(display_text, is_translated)`` for a comment or danmaku item."""
    original = str(_field(comment, "content", "") or "").strip()
    if mode != "auto" or not original:
        return original, False
    translated = str(_field(comment, "translated_content", "") or "").strip()
    if not translated or translated == original:
        return original, False
    target = normalize_lang_code(target_lang or current_ui_language())
    translated_lang = normalize_lang_code(_field(comment, "translated_lang", ""))
    if translated_lang and target and translated_lang != target:
        return original, False
    return translated, True


def should_display_comment_for_mode(comment: Any, mode: str, target_lang: str) -> bool:
    """Keep same-language and unclassified comments in same-language mode."""
    source = normalize_lang_code(_field(comment, "src_lang", ""))
    target = normalize_lang_code(target_lang)
    return mode != "same_language" or not source or not target or source == target


def original_comment_tooltip(content: str) -> str:
    text = t_gallery("gallery_danmaku_original_tooltip", original=content)
    return f"<qt>{escape(text)}</qt>"
