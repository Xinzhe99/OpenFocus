"""Central state, models, danmaku pre-validator, and low-frequency sync store
for OpenFocus Gallery & Light Community.

All dataclasses are pure Python and cleanly importable by UI widgets/dialogs.
``GalleryStateStore(QObject)`` manages remote config & circuit breaker,
account profile, low-frequency polling, compute-avoidance (``fusion_busy``),
offline built-in showcase fallbacks, and client-side danmaku validation.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence


from locales.gallery_i18n import normalize_lang_code
from utils.gallery_client import (
    AI_TAG_KEYS,
    INTEREST_KEYS,
    REPORT_REASONS,
)
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

DEFAULT_POLL_INTERVAL_SEC: int = 300
MIN_POLL_INTERVAL_SEC: int = 300
MAX_POLL_INTERVAL_SEC: int = 600

_DEFAULT_SENSITIVE_PATTERNS: tuple[str, ...] = (
    r"\b(?:https?://|www\.)\S+",
    r"\b(?:free\s+money|click\s+here\s+to\s+win|crypto\s+giveaway)\b",
    r"\b(?:fuck|shit|bitch|cunt|nigger|faggot|kys|kill\s+yourself)\b",
    r"(?:加微信|加v|vx\s*[:：]?\s*[a-z0-9_-]{5,}|代开发票|赌博|色情|操你妈|傻逼)",
)


def _as_bool(value: Any, default: bool = False) -> bool:
    return value if isinstance(value, bool) else default


def _as_number(value: Any, caster: type, default: Any, *, minimum: Any = None, maximum: Any = None) -> Any:
    result = default if (isinstance(value, bool) or not isinstance(value, (int, float))) else caster(value)
    if minimum is not None:
        result = max(minimum, result)
    if maximum is not None:
        result = min(maximum, result)
    return result


def _as_int(value: Any, default: int = 0, *, minimum: Optional[int] = None, maximum: Optional[int] = None) -> int:
    return _as_number(value, int, default, minimum=minimum, maximum=maximum)


def _as_float(
    value: Any, default: float = 0.0, *, minimum: Optional[float] = None, maximum: Optional[float] = None,
) -> float:
    return _as_number(value, float, default, minimum=minimum, maximum=maximum)


def _as_str(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


def _first_str(data: Mapping[str, Any], *keys: str, default: str = "") -> str:
    for key in keys:
        if isinstance(val := data.get(key), str) and val:
            return val
    return default


def _as_timestamp_str(value: Any, default: str = "") -> str:
    """Convert Unix epoch seconds/milliseconds or ISO strings into a clean timestamp string."""
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return default
    seconds = float(value) / 1000.0 if abs(value) >= 1e12 else float(value)
    try:
        return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OverflowError, OSError, ValueError):
        return default


def _parse_lang_map(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, str] = {}
    for raw_lang, raw_text in value.items():
        if isinstance(raw_text, str) and (cleaned := raw_text.strip()):
            if code := normalize_lang_code(raw_lang):
                result[code] = cleaned
    return result


def _localized_text(mapping: Mapping[str, str], lang: str = "en", fallback: str = "") -> str:
    code = normalize_lang_code(lang) or "en"
    return mapping.get(code) or mapping.get("en") or next((v for v in mapping.values() if v), fallback)


def _parse_localized_field(
    data: Mapping[str, Any],
    key: str,
    fallback_pairs: tuple[tuple[str, str], ...],
    *,
    raw_str_fallback: bool = False,
    legacy_en_key: Optional[str] = None,
) -> dict[str, str]:
    parsed = _parse_lang_map(data.get(key))
    if parsed:
        return parsed
    for lang_k, src_k in fallback_pairs:
        if text := _as_str(data.get(src_k)).strip():
            parsed[lang_k] = text
    if raw_str_fallback and isinstance(raw_val := data.get(key), str) and raw_val.strip():
        parsed["en"] = raw_val.strip()
    if legacy_en_key and "en" not in parsed:
        if legacy := _as_str(data.get(legacy_en_key)).strip():
            parsed["en"] = legacy
    return parsed


def _as_str_tuple(value: Any, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return default
    return tuple(item for item in value if isinstance(item, str) and item)


def _badge_keys(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    keys = (item.get("badge_key") if isinstance(item, Mapping) else item for item in value)
    return tuple(key for key in keys if isinstance(key, str) and key)


def _extract_actor(data: Mapping[str, Any], nested_key: str, prefix: str) -> tuple[str, str, str, tuple[str, ...]]:
    nested = data.get(nested_key)
    sub = nested if isinstance(nested, Mapping) else {}
    uid = _as_str(data.get(f"{prefix}id")) or _first_str(sub, "user_id", "id")
    nick = _as_str(data.get(f"{prefix}nickname")) or _as_str(sub.get("nickname"))
    avatar = _as_str(data.get(f"{prefix}avatar_url")) or _as_str(sub.get("avatar_url"))
    badges = _badge_keys(data.get(f"{prefix}badges")) or _badge_keys(sub.get("badges"))
    return uid, nick, avatar, badges


def _extract_specs(
    data: Mapping[str, Any],
    *,
    strs: Sequence[str | tuple[str, str]] = (),
    ints: Sequence[tuple[str, int, Optional[int], Optional[int]]] = (),
    bools: Sequence[tuple[str, bool]] = (),
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for spec in strs:
        key, default = (spec, "") if isinstance(spec, str) else spec
        out[key] = _as_str(data.get(key), default)
    for key, default, lo, hi in ints:
        out[key] = _as_int(data.get(key), default, minimum=lo, maximum=hi)
    for key, default in bools:
        out[key] = _as_bool(data.get(key), default)
    return out


def _parse_models(raw: Any, factory: Callable[[Mapping[str, Any]], Any], pred: Optional[Callable[[Any], bool]] = None) -> list[Any]:
    if not isinstance(raw, (list, tuple)):
        return []
    out = []
    for item in raw:
        if isinstance(item, Mapping):
            obj = factory(item)
            if pred is None or pred(obj):
                out.append(obj)
    return out


@dataclass(frozen=True)
class CatalogEntry:
    """Server-driven localized catalog descriptor (interest, badge, or report reason)."""
    key: str
    labels: dict[str, str] = field(default_factory=dict)
    description: dict[str, str] = field(default_factory=dict)
    icon: str = ""

    def localized_label(self, lang: str = "en", fallback: str = "") -> str:
        return _localized_text(self.labels, lang, fallback or self.key.replace("_", " ").title())

    def localized_description(self, lang: str = "en") -> str:
        return _localized_text(self.description, lang, "")

    @classmethod
    def from_dict(cls, data: Any) -> "CatalogEntry":
        if isinstance(data, cls):
            return data
        if isinstance(data, str):
            return cls(key=data.strip())
        if not isinstance(data, Mapping):
            return cls(key="")
        return cls(
            key=_first_str(data, "key", "id").strip(),
            labels=_parse_localized_field(data, "labels", (("en", "en"), ("zh", "zh")), legacy_en_key="label"),
            description=_parse_localized_field(data, "description", (("en", "description_en"), ("zh", "description_zh"))),
            icon=_as_str(data.get("icon")).strip(),
        )


def _parse_catalog_entries(value: Any) -> tuple[CatalogEntry, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    entries: list[CatalogEntry] = []
    seen: set[str] = set()
    for item in value:
        if isinstance(item, Mapping) and item.get("enabled") is False:
            continue
        entry = CatalogEntry.from_dict(item)
        if entry.key and entry.key not in seen:
            seen.add(entry.key)
            entries.append(entry)
    return tuple(entries)


@dataclass(frozen=True)
class GalleryAnnouncement:
    """Server-driven active community announcement."""

    announcement_id: str
    level: str = "info"
    title: dict[str, str] = field(default_factory=dict)
    body: dict[str, str] = field(default_factory=dict)
    link_url: str = ""
    starts_at: str = ""
    ends_at: str = ""

    @property
    def id(self) -> str:
        return self.announcement_id

    def localized_title(self, lang: str = "en") -> str:
        return _localized_text(self.title, lang)

    def localized_body(self, lang: str = "en") -> str:
        return _localized_text(self.body, lang)

    @classmethod
    def from_dict(cls, data: Any) -> "GalleryAnnouncement":
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            return cls(announcement_id="")
        level = _as_str(data.get("level"), "info").strip().lower() or "info"
        if level not in ("info", "notice", "warning", "maintenance"):
            level = "info"
        return cls(
            announcement_id=_first_str(data, "id", "announcement_id").strip(),
            level=level,
            title=_parse_localized_field(data, "title", (("en", "title_en"), ("zh", "title_zh")), raw_str_fallback=True),
            body=_parse_localized_field(data, "body", (("en", "body_en"), ("zh", "body_zh")), raw_str_fallback=True),
            link_url=_as_str(data.get("link_url")).strip(),
            starts_at=_as_timestamp_str(data.get("starts_at")),
            ends_at=_as_timestamp_str(data.get("ends_at")),
        )


def _parse_announcements(value: Any) -> tuple[GalleryAnnouncement, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    parsed: list[GalleryAnnouncement] = []
    seen: set[str] = set()
    for item in value:
        ann = GalleryAnnouncement.from_dict(item)
        if not ann.title and not ann.body:
            continue
        if ann.announcement_id:
            if ann.announcement_id in seen:
                continue
            seen.add(ann.announcement_id)
        parsed.append(ann)
    return tuple(parsed)


@dataclass(frozen=True)
class BoostPackage:
    """Server-driven optional fusion-showcase exposure boost tier."""

    package_id: str
    impressions: int
    points: int
    label: str = ""
    recommended: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoostPackage":
        if not isinstance(data, Mapping):
            return cls(package_id="", impressions=0, points=0)
        return cls(
            package_id=_first_str(data, "package_id", "id"),
            impressions=_as_int(data.get("impressions", data.get("views", 0)), 0, minimum=0),
            points=_as_int(data.get("points", data.get("cost_points", 0)), 0, minimum=0),
            label=_as_str(data.get("label")),
            recommended=_as_bool(data.get("recommended"), False),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_BOOST_PACKAGES: tuple[BoostPackage, ...] = (
    BoostPackage(package_id="boost_100", impressions=100, points=50),
    BoostPackage(package_id="boost_500", impressions=500, points=200, recommended=True),
    BoostPackage(package_id="boost_2000", impressions=2000, points=600),
)


def _parse_boost_packages(value: Any) -> tuple[BoostPackage, ...]:
    if not isinstance(value, (list, tuple)):
        return DEFAULT_BOOST_PACKAGES
    parsed = []
    for item in value:
        pkg = item if isinstance(item, BoostPackage) else (BoostPackage.from_dict(item) if isinstance(item, Mapping) else None)
        if pkg is not None and pkg.package_id and pkg.impressions > 0 and pkg.points >= 0:
            parsed.append(pkg)
    return tuple(parsed) if parsed else DEFAULT_BOOST_PACKAGES


@dataclass(frozen=True)
class GalleryConfig:
    """Remote /api/v1/config settings including the global circuit breaker."""

    gallery_enabled: bool = True
    slide_interval_sec: int = 5
    upload_prompt_probability: float = 1.0
    upload_cost_points: int = 0
    max_batch_upload: int = 10
    danmaku_max_chars: int = 50
    danmaku_cooldown_sec: int = 10
    report_daily_limit: int = 10
    comment_max_chars: int = 500
    nickname_max_chars: int = 32
    cdn_base_url: str = ""
    web_gallery_url: str = ""
    web_recharge_url: str = ""
    gallery_terms_version: str = ""
    payment_region: str = "global"
    ai_tag_keys: tuple[str, ...] = AI_TAG_KEYS
    interest_keys: tuple[str, ...] = INTEREST_KEYS
    interest_catalog: tuple[CatalogEntry, ...] = ()
    badge_catalog: tuple[CatalogEntry, ...] = ()
    report_reasons: tuple[str, ...] = REPORT_REASONS
    report_reason_catalog: tuple[CatalogEntry, ...] = ()
    announcements: tuple[GalleryAnnouncement, ...] = ()
    leaderboard_window_30d: bool = False
    leaderboard_min_likes: int = 0
    leaderboard_rewards: dict[str, Any] = field(default_factory=dict)
    boost_enabled: bool = True
    boost_packages: tuple[BoostPackage, ...] = DEFAULT_BOOST_PACKAGES

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GalleryConfig":
        if not isinstance(data, Mapping):
            return cls()
        region = _as_str(data.get("payment_region"), "global").lower()
        region = region if region in ("global", "cn") else "global"
        rewards = data.get("leaderboard_rewards")
        raw_cost = data["upload_cost_points"] if "upload_cost_points" in data else data.get("publish_cost", 0)
        interest_catalog = _parse_catalog_entries(data.get("interest_catalog"))
        badge_catalog = _parse_catalog_entries(data.get("badge_catalog"))
        report_reason_catalog = _parse_catalog_entries(data.get("report_reason_catalog"))
        parsed_interests = _as_str_tuple(data.get("interest_keys"), ()) or tuple(e.key for e in interest_catalog)
        parsed_reasons = _as_str_tuple(data.get("report_reasons"), ()) or tuple(e.key for e in report_reason_catalog)
        return cls(
            **_extract_specs(
                data,
                strs=("cdn_base_url", "web_gallery_url", "web_recharge_url", "gallery_terms_version"),
                ints=(
                    ("slide_interval_sec", 5, 1, 3600), ("max_batch_upload", 10, 1, 50),
                    ("danmaku_max_chars", 50, 1, 200), ("danmaku_cooldown_sec", 10, 0, 3600),
                    ("report_daily_limit", 10, 1, 1000), ("comment_max_chars", 500, 1, 5000),
                    ("nickname_max_chars", 32, 1, 128), ("leaderboard_min_likes", 0, 0, None),
                ),
                bools=(("gallery_enabled", True), ("leaderboard_window_30d", False), ("boost_enabled", True)),
            ),
            upload_prompt_probability=_as_float(data.get("upload_prompt_probability"), 1.0, minimum=0.0, maximum=1.0),
            upload_cost_points=_as_int(raw_cost, 0, minimum=0),
            payment_region=region,
            ai_tag_keys=_as_str_tuple(data.get("ai_tag_keys"), AI_TAG_KEYS) or AI_TAG_KEYS,
            interest_keys=parsed_interests or INTEREST_KEYS,
            interest_catalog=interest_catalog, badge_catalog=badge_catalog,
            report_reasons=parsed_reasons or REPORT_REASONS, report_reason_catalog=report_reason_catalog,
            announcements=_parse_announcements(data.get("announcements")),
            leaderboard_rewards=copy.deepcopy(dict(rewards)) if isinstance(rewards, Mapping) else {},
            boost_packages=_parse_boost_packages(data.get("boost_packages")),
        )


@dataclass(frozen=True)
class HonorCard:
    """Pending or acknowledged leaderboard champion honor card."""

    card_id: str
    badge_key: str = ""
    period: str = ""
    period_key: str = ""
    rank: int = 1
    work_id: str = ""
    work_title: str = ""
    work_thumb_url: str = ""
    points_awarded: int = 0
    awarded_at: str = ""
    acknowledged: bool = False

    @property
    def id(self) -> str:
        return self.card_id

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HonorCard":
        if not isinstance(data, Mapping):
            return cls(card_id="")
        return cls(
            card_id=_first_str(data, "card_id", "id"),
            **_extract_specs(
                data,
                strs=("badge_key", "period", "period_key", "work_id", "work_title", "work_thumb_url"),
                ints=(("rank", 1, 1, None), ("points_awarded", 0, 0, None)),
                bools=(("acknowledged", False),),
            ),
            awarded_at=_as_timestamp_str(data.get("awarded_at")) or _as_timestamp_str(data.get("created_at")),
        )


@dataclass(frozen=True)
class AccountPrivacy:
    """User-configurable social visibility toggles (default all ON)."""

    show_gallery: bool = True
    show_following: bool = True
    show_followers: bool = True

    @classmethod
    def from_dict(cls, data: Any) -> "AccountPrivacy":
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            show_gallery=_as_bool(data.get("show_gallery"), True),
            show_following=_as_bool(data.get("show_following"), True),
            show_followers=_as_bool(data.get("show_followers"), True),
        )

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True)
class AccountProfile:
    """Signed-in account profile snapshot.

    Note: ``can_hide_gallery`` is an internal backend capability flag and MUST
    NEVER be surfaced in any user-facing UI element or ``to_ui_dict()`` output.
    """

    user_id: str = ""
    nickname: str = ""
    email: str = ""
    avatar_url: str = ""
    points_balance: int = 0
    can_hide_gallery: bool = False
    interests: tuple[str, ...] = ()
    privacy: AccountPrivacy = field(default_factory=AccountPrivacy)
    badges: tuple[str, ...] = ()
    pending_honor_cards: tuple[HonorCard, ...] = ()
    unread_notifications_count: int = 0
    gallery_terms_accepted_version: Optional[str] = None
    followers_count: int = 0
    following_count: int = 0
    works_count: int = 0

    def to_ui_dict(self) -> dict[str, Any]:
        """Return UI-safe profile fields (strictly omits ``can_hide_gallery``)."""
        return {
            "user_id": self.user_id, "nickname": self.nickname, "email": self.email,
            "avatar_url": self.avatar_url, "points_balance": self.points_balance,
            "interests": list(self.interests), "privacy": self.privacy.to_dict(),
            "badges": list(self.badges), "pending_honor_cards": list(self.pending_honor_cards),
            "unread_notifications_count": self.unread_notifications_count,
            "gallery_terms_accepted_version": self.gallery_terms_accepted_version,
            "followers_count": self.followers_count, "following_count": self.following_count,
            "works_count": self.works_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AccountProfile":
        if not isinstance(data, Mapping):
            return cls()
        cards = _parse_models(data.get("pending_honor_cards"), HonorCard.from_dict, lambda c: bool(c.card_id))
        terms_ver = data.get("gallery_terms_accepted_version")
        return cls(
            user_id=_first_str(data, "user_id", "id"),
            **_extract_specs(
                data,
                strs=("nickname", "email", "avatar_url"),
                ints=(("unread_notifications_count", 0, 0, None), ("following_count", 0, 0, None), ("works_count", 0, 0, None)),
                bools=(("can_hide_gallery", False),),
            ),
            points_balance=_as_int(data.get("points_balance", data.get("points", 0)), 0, minimum=0),
            interests=_as_str_tuple(data.get("interests")),
            privacy=AccountPrivacy.from_dict(data.get("privacy")),
            badges=_badge_keys(data.get("badges")),
            pending_honor_cards=tuple(cards),
            gallery_terms_accepted_version=terms_ver if isinstance(terms_ver, str) and terms_ver else None,
            followers_count=_as_int(data.get("followers_count", data.get("follower_count", 0)), 0, minimum=0),
        )


@dataclass(frozen=True)
class GalleryWork:
    """Gallery work item for showcase, square grid, leaderboard, and detail views."""

    work_id: str
    author_id: str = ""
    author_nickname: str = ""
    author_avatar_url: str = ""
    author_badges: tuple[str, ...] = ()
    title: str = ""
    full_url: str = ""
    thumb_url: str = ""
    local_path: str = ""
    width: int = 0
    height: int = 0
    exif: dict[str, Any] = field(default_factory=dict)
    ai_tags: tuple[str, ...] = ()
    source_badge: Optional[str] = None
    openfocus_badge: bool = False
    watermark_enabled: bool = False
    allow_download: bool = True
    likes_count: int = 0
    comments_count: int = 0
    downloads_count: int = 0
    viewer_liked: bool = False
    viewer_following: bool = False
    created_at: str = ""
    is_builtin_fallback: bool = False
    rank: Optional[int] = None
    showcase_impressions_remaining: int = 0
    showcase_impressions_total: int = 0
    is_ad: bool = False
    ad_id: str = ""
    target_url: str = ""
    placement: str = ""

    @property
    def id(self) -> str:
        return self.work_id

    @property
    def tags(self) -> tuple[str, ...]:
        return self.ai_tags

    @property
    def liked_by_me(self) -> bool:
        return self.viewer_liked

    @property
    def author_followed_by_me(self) -> bool:
        return self.viewer_following

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["id"] = self.work_id
        d["author_badges"] = list(self.author_badges)
        d["ai_tags"] = list(self.ai_tags)
        d["exif"] = copy.deepcopy(self.exif)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GalleryWork":
        if not isinstance(data, Mapping):
            return cls(work_id="")
        work_id = _first_str(data, "work_id", "id")
        author_id, author_nick, author_avatar, author_badges = _extract_actor(data, "author", "author_")
        ad_id = _as_str(data.get("ad_id"))
        is_ad = _as_bool(data.get("is_ad"), False) or bool(ad_id) or work_id.startswith("ad_")
        raw_badge = data.get("source_badge")
        source_badge = raw_badge if raw_badge in ("ad", "following") else ("ad" if is_ad else None)
        raw_tags = data["ai_tags"] if data.get("ai_tags") is not None else data.get("tags")
        raw_liked = data["viewer_liked"] if "viewer_liked" in data else data.get("liked_by_me")
        raw_follow = data["viewer_following"] if "viewer_following" in data else data.get("author_followed_by_me")
        raw_exif, raw_rank = data.get("exif"), data.get("rank")
        rank = _as_int(raw_rank, 1, minimum=1) if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) else None
        return cls(
            work_id=work_id, author_id=author_id, author_nickname=author_nick,
            author_avatar_url=author_avatar, author_badges=author_badges,
            **_extract_specs(
                data,
                strs=("title", "local_path", "target_url", "placement"),
                ints=(
                    ("width", 0, 0, None), ("height", 0, 0, None),
                    ("showcase_impressions_remaining", 0, 0, None), ("showcase_impressions_total", 0, 0, None),
                ),
                bools=(
                    ("openfocus_badge", False), ("watermark_enabled", False),
                    ("allow_download", True), ("is_builtin_fallback", False),
                ),
            ),
            full_url=_first_str(data, "full_url", "image_url", "url"),
            thumb_url=_first_str(data, "thumb_url", "thumbnail_url", "image_url"),
            exif=copy.deepcopy(dict(raw_exif)) if isinstance(raw_exif, Mapping) else {},
            ai_tags=_as_str_tuple(raw_tags), source_badge=source_badge,
            likes_count=_as_int(data.get("likes_count", data.get("like_count", 0)), 0, minimum=0),
            comments_count=_as_int(data.get("comments_count", data.get("comment_count", 0)), 0, minimum=0),
            downloads_count=_as_int(data.get("downloads_count", data.get("download_count", 0)), 0, minimum=0),
            viewer_liked=_as_bool(raw_liked, False), viewer_following=_as_bool(raw_follow, False),
            created_at=_as_timestamp_str(data.get("created_at")),
            rank=rank, is_ad=is_ad, ad_id=ad_id,
        )


@dataclass(frozen=True)
class GalleryComment:
    """Top-level danmaku comment or threaded reply."""

    comment_id: str
    work_id: str = ""
    author_id: str = ""
    author_nickname: str = ""
    author_badges: tuple[str, ...] = ()
    content: str = ""
    is_danmaku: bool = True
    parent_id: Optional[str] = None
    upvotes: int = 0
    downvotes: int = 0
    viewer_vote: str = "none"
    created_at: str = ""
    is_author_reply: bool = False
    replies: tuple["GalleryComment", ...] = ()
    src_lang: str = ""
    translated_content: str = ""
    translated_lang: str = ""
    can_delete: bool = False

    @property
    def id(self) -> str:
        return self.comment_id

    @property
    def is_reply(self) -> bool:
        return bool(self.parent_id)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GalleryComment":
        if not isinstance(data, Mapping):
            return cls(comment_id="")
        author_id, author_nick, _, author_badges = _extract_actor(data, "author", "author_")
        parent = data.get("parent_id")
        parent_id = parent if isinstance(parent, str) and parent.strip() else None
        raw_vote = _as_str(data.get("viewer_vote"), "none").lower()
        viewer_vote = raw_vote if raw_vote in ("up", "down", "none") else "none"
        return cls(
            comment_id=_first_str(data, "comment_id", "id"),
            author_id=author_id, author_nickname=author_nick, author_badges=author_badges,
            **_extract_specs(
                data, strs=("work_id", "content", "translated_content"),
                bools=(("is_author_reply", False),),
            ),
            is_danmaku=False if parent_id else _as_bool(data.get("is_danmaku"), True),
            parent_id=parent_id,
            upvotes=_as_int(data.get("up_count", data.get("upvotes", data.get("upvote_count", 0))), 0, minimum=0),
            downvotes=_as_int(data.get("down_count", data.get("downvotes", data.get("downvote_count", 0))), 0, minimum=0),
            viewer_vote=viewer_vote,
            created_at=_as_timestamp_str(data.get("created_at")),
            src_lang=normalize_lang_code(data.get("src_lang")),
            translated_lang=normalize_lang_code(data.get("translated_lang")),
            can_delete=_as_bool(data.get("can_delete", data.get("is_mine")), False),
            replies=tuple(_parse_models(data.get("replies"), cls.from_dict)),
        )


@dataclass(frozen=True)
class GalleryNotification:
    """Structured notification item localized via canonical English ``type`` key."""

    notification_id: str
    type: str = "system_announcement"
    is_read: bool = False
    created_at: str = ""
    actor_id: str = ""
    actor_nickname: str = ""
    work_id: str = ""
    work_title: str = ""
    work_thumb_url: str = ""
    comment_id: str = ""
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.notification_id

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GalleryNotification":
        if not isinstance(data, Mapping):
            return cls(notification_id="")
        payload = data.get("payload", data.get("params"))
        raw_params = payload if isinstance(payload, Mapping) else {}
        actor_id, actor_nick, _, _ = _extract_actor(data, "actor", "actor_")
        return cls(
            notification_id=_first_str(data, "notification_id", "id"),
            type=_as_str(data.get("type"), "system_announcement"),
            is_read=_as_bool(data.get("is_read", data.get("read", bool(data.get("read_at")))), False),
            created_at=_as_timestamp_str(data.get("created_at")),
            actor_id=actor_id, actor_nickname=actor_nick,
            work_id=_as_str(data.get("work_id")) or _as_str(raw_params.get("work_id")),
            work_title=_as_str(data.get("work_title")) or _as_str(raw_params.get("work_title")),
            work_thumb_url=_as_str(data.get("work_thumb_url")) or _as_str(raw_params.get("work_thumb_url")),
            comment_id=_as_str(data.get("comment_id")),
            params=copy.deepcopy(dict(raw_params)),
        )


@dataclass(frozen=True)
class DanmakuValidationResult:
    """Result of client-side danmaku pre-validation."""

    ok: bool
    error_code: Optional[str] = None
    retry_after_sec: float = 0.0
    sanitized_text: str = ""


class DanmakuValidator:
    """Client-side danmaku validator: char limit, cooldown, and sensitive-word filter."""

    def __init__(
        self, *, max_chars: int = 50, cooldown_sec: float = 10.0,
        sensitive_patterns: Sequence[str] = _DEFAULT_SENSITIVE_PATTERNS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_chars = max(1, int(max_chars))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self._clock = clock
        self._lock = threading.Lock()
        self._last_sent_by_user: dict[str, float] = {}
        self._regexes: tuple[re.Pattern[str], ...] = tuple(re.compile(p, re.IGNORECASE) for p in sensitive_patterns)

    @staticmethod
    def _user_key(user_id: Optional[str]) -> str:
        return (user_id or "").strip() or "__anonymous__"

    def update_limits(self, *, max_chars: Optional[int] = None, cooldown_sec: Optional[float] = None) -> None:
        with self._lock:
            if max_chars is not None and max_chars >= 1:
                self.max_chars = int(max_chars)
            if cooldown_sec is not None and cooldown_sec >= 0:
                self.cooldown_sec = float(cooldown_sec)

    def cooldown_remaining(self, user_id: Optional[str] = None, *, now: Optional[float] = None) -> float:
        key = self._user_key(user_id)
        ts = self._clock() if now is None else float(now)
        with self._lock:
            last = self._last_sent_by_user.get(key)
            return 0.0 if last is None else max(0.0, self.cooldown_sec - (ts - last))

    def record_sent(self, user_id: Optional[str] = None, *, now: Optional[float] = None) -> None:
        key = self._user_key(user_id)
        ts = self._clock() if now is None else float(now)
        with self._lock:
            self._last_sent_by_user[key] = ts

    def reset_cooldown(self, user_id: Optional[str] = None) -> None:
        with self._lock:
            if user_id is None:
                self._last_sent_by_user.clear()
            else:
                self._last_sent_by_user.pop(self._user_key(user_id), None)

    def validate(
        self, text: str, *, user_id: Optional[str] = None, parent_id: Optional[str] = None, now: Optional[float] = None,
    ) -> DanmakuValidationResult:
        if parent_id is not None and str(parent_id).strip():
            return DanmakuValidationResult(ok=False, error_code="danmaku_reply_not_allowed")
        if not isinstance(text, str):
            return DanmakuValidationResult(ok=False, error_code="invalid_request")
        sanitized = re.sub(r"\s+", " ", text).strip()
        if not sanitized:
            return DanmakuValidationResult(ok=False, error_code="invalid_request")

        with self._lock:
            max_chars, cooldown_sec = self.max_chars, self.cooldown_sec
            ts = self._clock() if now is None else float(now)
            last_sent = self._last_sent_by_user.get(self._user_key(user_id))

        if len(sanitized) > max_chars:
            return DanmakuValidationResult(ok=False, error_code="danmaku_too_long", sanitized_text=sanitized)
        if last_sent is not None and (remaining := cooldown_sec - (ts - last_sent)) > 0.0:
            return DanmakuValidationResult(
                ok=False, error_code="danmaku_cooldown", retry_after_sec=remaining, sanitized_text=sanitized,
            )
        for pattern in self._regexes:
            if pattern.search(sanitized):
                return DanmakuValidationResult(ok=False, error_code="content_rejected", sanitized_text=sanitized)
        return DanmakuValidationResult(ok=True, sanitized_text=sanitized)


def _bundled_assets_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "assets"
    return Path(__file__).resolve().parent.parent / "assets"


def build_builtin_fallback_works(assets_dir: Optional[Path] = None) -> list[GalleryWork]:
    """Build deterministic offline fallback showcase works from bundled assets."""
    root = assets_dir if assets_dir is not None else _bundled_assets_dir()
    candidates = (
        ("builtin_openfocus_stack_01", "OpenFocus Macro Focus Stack", os.path.join("Examples", "a00.jpg"),
         ("botanical", "microscopy"), {"lens": "Macro 90mm f/2.8"}),
        ("builtin_openfocus_brand_03", "OpenFocus Community Gallery", "comparison_ai_vs_gff.png",
         ("microscopy",), {"lens": "Macro Focus Stack"}),
    )
    works = [
        GalleryWork(
            work_id=wid, author_id="openfocus_official", author_nickname="OpenFocus",
            title=title, local_path=str(root / rel_path), exif=exif, ai_tags=tags,
            openfocus_badge=True, allow_download=False, is_builtin_fallback=True,
        )
        for wid, title, rel_path, tags, exif in candidates
        if (root / rel_path).is_file()
    ]
    return works or [
        GalleryWork(
            work_id="builtin_openfocus_default", author_id="openfocus_official", author_nickname="OpenFocus",
            title="OpenFocus Focus Stacking Showcase", exif={"lens": "Macro Focus Stack"},
            ai_tags=("other",), openfocus_badge=True, allow_download=False, is_builtin_fallback=True,
        )
    ]


def apply_config_snapshot(store: Any, raw: Mapping[str, Any]) -> GalleryConfig:
    """Synchronous helper to apply a parsed /api/v1/config payload onto a store."""
    cfg = GalleryConfig.from_dict(raw)
    store._apply_config(cfg)
    return cfg


def apply_profile_snapshot(store: Any, raw: Mapping[str, Any]) -> AccountProfile:
    """Synchronous helper to apply a parsed /api/v1/account/me payload onto a store."""
    profile = AccountProfile.from_dict(raw)
    store._apply_profile(store._account_generation, profile)
    return profile
