"""Central state, models, danmaku pre-validator, and low-frequency sync store
for OpenFocus Gallery & Light Community.

All dataclasses are pure Python and cleanly importable by UI widgets/dialogs.
``GalleryStateStore(QObject)`` manages remote config & circuit breaker,
account profile, low-frequency polling, compute-avoidance (``fusion_busy``),
offline built-in showcase fallbacks, and client-side danmaku validation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from locales.gallery_i18n import normalize_lang_code
from utils.frame_pixels import is_qobject_alive
from utils.gallery_client import (
    AI_TAG_KEYS,
    GalleryClient,
    GalleryClientError,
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


class GalleryStateStore(QObject):
    """Central state & low-frequency sync store for OpenFocus Gallery."""

    config_changed = pyqtSignal(object)
    gallery_enabled_changed = pyqtSignal(bool)
    profile_changed = pyqtSignal(object)
    feed_changed = pyqtSignal(list)
    notifications_changed = pyqtSignal(list, int)
    honor_cards_pending = pyqtSignal(list)
    fusion_busy_changed = pyqtSignal(bool)
    sync_error = pyqtSignal(str, str)

    _config_loaded = pyqtSignal(object)
    _profile_loaded = pyqtSignal(int, object, int)
    _feed_loaded = pyqtSignal(int, object)
    _notifications_loaded = pyqtSignal(int, object)
    _operation_failed = pyqtSignal(object, str, str)

    def __init__(
        self, client: Optional[GalleryClient] = None, *,
        poll_interval_sec: int = DEFAULT_POLL_INTERVAL_SEC, poll_interval_ms: Optional[int] = None,
        fallback_works: Optional[Sequence[GalleryWork]] = None,
        danmaku_validator: Optional[DanmakuValidator] = None,
        background_runner: Optional[Callable[[Callable[[], None]], None]] = None,
        network_checker: Optional[Callable[[], bool]] = None, parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._client = client or GalleryClient()
        self._config = GalleryConfig()
        self._profile: Optional[AccountProfile] = None
        self._feed_works: list[GalleryWork] = []
        self._notifications: list[GalleryNotification] = []
        self._notifications_has_more: bool = False
        self._unread_notifications_count: int = 0
        self._fallback_works: list[GalleryWork] = (
            list(fallback_works) if fallback_works is not None else build_builtin_fallback_works()
        )
        self._danmaku_validator = danmaku_validator or DanmakuValidator(
            max_chars=self._config.danmaku_max_chars, cooldown_sec=self._config.danmaku_cooldown_sec,
        )
        self._network_checker = network_checker or self._client.is_unmetered_network
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="openfocus-gallery-sync")
            if background_runner is None else None
        )
        self._background_runner = background_runner or self._submit_pool_task
        self._fusion_busy = self._deferred_poll = self._closed = False
        self._account_generation = self._profile_refresh_revision = 0
        self._inflight_lock = threading.Lock()
        self._inflight_ops: set[tuple[str, Optional[int]]] = set()

        self._config_loaded.connect(self._apply_config)
        self._profile_loaded.connect(self._apply_profile)
        self._feed_loaded.connect(self._apply_feed)
        self._notifications_loaded.connect(self._apply_notifications)
        self._operation_failed.connect(self._handle_operation_failed)
        self.destroyed.connect(self.shutdown)

        self._poll_timer = QTimer(self)
        self._poll_timer.setSingleShot(False)
        interval_ms = (
            max(1, int(poll_interval_ms))
            if poll_interval_ms is not None
            else max(MIN_POLL_INTERVAL_SEC, min(int(poll_interval_sec), MAX_POLL_INTERVAL_SEC)) * 1000
        )
        self._poll_timer.setInterval(interval_ms)
        self._poll_timer.timeout.connect(self._on_poll_tick)

    @property
    def client(self) -> GalleryClient:
        return self._client

    @property
    def config(self) -> GalleryConfig:
        return self._config

    @property
    def gallery_enabled(self) -> bool:
        """Global circuit breaker controlled by remote /api/v1/config."""
        return self._config.gallery_enabled

    @property
    def profile(self) -> Optional[AccountProfile]:
        return self._profile

    @property
    def can_hide_gallery(self) -> bool:
        """Internal backend capability flag; NEVER expose in any UI control."""
        return bool(self._profile.can_hide_gallery) if self._profile is not None else False

    @property
    def feed_works(self) -> list[GalleryWork]:
        return list(self._feed_works)

    @property
    def fallback_works(self) -> list[GalleryWork]:
        return list(self._fallback_works)

    @property
    def notifications(self) -> list[GalleryNotification]:
        return list(self._notifications)

    @property
    def unread_notifications_count(self) -> int:
        if self._profile is not None:
            return self._profile.unread_notifications_count
        page_unread = sum(1 for item in self._notifications if not item.is_read)
        return max(self._unread_notifications_count, page_unread) if self._notifications_has_more else page_unread

    @property
    def fusion_busy(self) -> bool:
        return self._fusion_busy

    @property
    def danmaku_validator(self) -> DanmakuValidator:
        return self._danmaku_validator

    def ui_profile_dict(self) -> Optional[dict[str, Any]]:
        """Return UI-safe profile dict (strictly omits ``can_hide_gallery``)."""
        return None if self._profile is None else self._profile.to_ui_dict()

    def effective_showcase_works(self) -> list[GalleryWork]:
        """Return active showcase works, offline fallbacks, or ``[]`` when disabled."""
        if not self._config.gallery_enabled:
            return []
        return list(self._feed_works or self._fallback_works)

    def can_remote_fetch(self) -> bool:
        """True when remote gallery fetches are permitted right now."""
        return (not self._closed) and (not self._fusion_busy) and self._config.gallery_enabled

    def can_prefetch_media(self) -> bool:
        """True when background showcase media prefetch is permitted."""
        if not self.can_remote_fetch():
            return False
        try:
            return bool(self._network_checker())
        except Exception:
            _logger.debug('Network prefetch permission check failed', exc_info=True)
            return True

    def _resolve_uid(self, user_id: Optional[str]) -> Optional[str]:
        return user_id if user_id is not None else (self._profile.user_id if self._profile else None)

    def validate_danmaku(
        self, text: str, *, user_id: Optional[str] = None, parent_id: Optional[str] = None, now: Optional[float] = None,
    ) -> DanmakuValidationResult:
        return self._danmaku_validator.validate(text, user_id=self._resolve_uid(user_id), parent_id=parent_id, now=now)

    def record_danmaku_sent(self, *, user_id: Optional[str] = None, now: Optional[float] = None) -> None:
        self._danmaku_validator.record_sent(user_id=self._resolve_uid(user_id), now=now)

    def danmaku_cooldown_remaining(self, *, user_id: Optional[str] = None, now: Optional[float] = None) -> float:
        return self._danmaku_validator.cooldown_remaining(user_id=self._resolve_uid(user_id), now=now)

    def set_fusion_busy(self, busy: bool) -> None:
        """Pause all new remote fetches/downloads during active fusion."""
        flag = bool(busy)
        if flag == self._fusion_busy:
            return
        self._fusion_busy = flag
        self.fusion_busy_changed.emit(flag)
        if not flag and self._deferred_poll and not self._closed:
            self._deferred_poll = False
            self._on_poll_tick()

    def set_poll_interval_sec(self, seconds: int) -> None:
        clamped = max(MIN_POLL_INTERVAL_SEC, min(int(seconds), MAX_POLL_INTERVAL_SEC))
        self._poll_timer.setInterval(clamped * 1000)

    def poll_interval_ms(self) -> int:
        return int(self._poll_timer.interval())

    def start_polling(self, *, immediate: bool = False) -> None:
        if self._closed:
            return
        if not self._poll_timer.isActive():
            self._poll_timer.start()
        if immediate:
            self._on_poll_tick()

    def stop_polling(self) -> None:
        self._deferred_poll = False
        if is_qobject_alive(self._poll_timer) and self._poll_timer.isActive():
            self._poll_timer.stop()

    def shutdown(self) -> None:
        self._closed = True
        self.stop_polling()
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                _logger.debug('Executor shutdown failed', exc_info=True)

    def _safe_emit(self, signal_name: str, *args: Any) -> None:
        if not self._closed:
            try:
                getattr(self, signal_name).emit(*args)
            except RuntimeError:
                pass

    def clear_account_state(self) -> None:
        """Clear signed-in account state on sign-out without touching config."""
        self._account_generation += 1
        self._profile = None
        self._notifications = []
        self._notifications_has_more = False
        self._unread_notifications_count = 0
        had_feed = bool(self._feed_works)
        self._feed_works = []
        self.profile_changed.emit(None)
        self.notifications_changed.emit([], 0)
        if had_feed:
            self.feed_changed.emit(self.effective_showcase_works())

    def _submit_pool_task(self, task: Callable[[], None]) -> None:
        if not self._closed and self._executor is not None:
            try:
                self._executor.submit(task)
            except RuntimeError:
                pass

    @staticmethod
    def _spawn_daemon_thread(task: Callable[[], None]) -> None:
        threading.Thread(target=task, name="openfocus-gallery-sync", daemon=True).start()

    def _submit(self, op_name: str, worker_fn: Callable[[], None], *, generation: Optional[int] = None) -> bool:
        if self._closed:
            return False
        key = (op_name, generation)
        with self._inflight_lock:
            if key in self._inflight_ops:
                return False
            self._inflight_ops.add(key)

        def _wrapped() -> None:
            try:
                if not self._closed and (generation is None or generation == self._account_generation):
                    worker_fn()
            finally:
                with self._inflight_lock:
                    self._inflight_ops.discard(key)

        bind = getattr(self._client, "bind_account_operation", None)
        self._background_runner(bind(_wrapped) if bind is not None else _wrapped)
        return True

    def _run_sync(
        self, op_name: str, op_key: str, work_fn: Callable[[], None],
        *, generation: Optional[int] = None, check_enabled: bool = False, require_session: bool = False,
    ) -> bool:
        if self._closed or self._fusion_busy:
            return False
        if check_enabled and not self._config.gallery_enabled:
            return False
        if require_session and not self._client.has_session():
            return False

        def _work() -> None:
            try:
                work_fn()
            except GalleryClientError as exc:
                self._safe_emit("_operation_failed", generation, op_name, exc.code)
            except Exception:
                _logger.debug("Unexpected gallery %s refresh error", op_name, exc_info=True)
                self._safe_emit("_operation_failed", generation, op_name, "internal_error")

        return self._submit(op_key, _work, generation=generation)

    def _on_poll_tick(self) -> None:
        if self._closed:
            return
        if self._fusion_busy:
            self._deferred_poll = True
            return
        self.refresh_config(force_refresh=False)
        if self._config.gallery_enabled and self._client.has_session():
            self.refresh_account_silently(bypass_backoff=False)

    def refresh_config(self, *, force_refresh: bool = False) -> bool:
        """Fetch /api/v1/config off the UI thread (paused while fusion_busy)."""
        return self._run_sync(
            "config", "config",
            lambda: self._safe_emit("_config_loaded", GalleryConfig.from_dict(self._client.get_config(force_refresh=force_refresh))),
        )

    def refresh_account_silently(self, *, bypass_backoff: bool = True) -> bool:
        """Silently refresh /api/v1/account/me without raising or showing dialogs."""
        generation = self._account_generation
        revision = self._profile_refresh_revision
        return self._run_sync(
            "account", f"account:{revision}",
            lambda: self._safe_emit(
                "_profile_loaded", generation,
                AccountProfile.from_dict(self._client.get_me(bypass_backoff=bypass_backoff)), revision,
            ),
            generation=generation, check_enabled=True, require_session=True,
        )

    def refresh_account_after_points_change(self) -> None:
        """Refresh the shared profile after a publish, boost, or voucher changes points."""
        self._profile_refresh_revision += 1
        if self._fusion_busy:
            self._deferred_poll = True
        else:
            self.refresh_account_silently()

    def apply_work_boost_local(
        self, work_id: str, *, showcase_impressions_remaining: Optional[int] = None,
        impressions_added: int = 0, points_balance: Optional[int] = None,
    ) -> None:
        """Update cached points balance and work showcase impressions locally after a boost."""
        if self._closed:
            return
        if points_balance is not None and self._profile is not None:
            new_balance = max(0, int(points_balance))
            if new_balance != self._profile.points_balance:
                self._profile = replace(self._profile, points_balance=new_balance)
                self.profile_changed.emit(self._profile)
        if work_id and any(w.work_id == work_id for w in self._feed_works):
            added = max(0, int(impressions_added))

            def _boost(work: GalleryWork) -> GalleryWork:
                if work.work_id != work_id:
                    return work
                next_rem = (
                    max(0, int(showcase_impressions_remaining))
                    if showcase_impressions_remaining is not None
                    else max(0, work.showcase_impressions_remaining + added)
                )
                next_total = max(work.showcase_impressions_total, work.showcase_impressions_total + added, next_rem)
                return replace(work, showcase_impressions_remaining=next_rem, showcase_impressions_total=next_total)

            self._feed_works = [_boost(w) for w in self._feed_works]
            self.feed_changed.emit(self.effective_showcase_works())

    def refresh_feed(
        self, *, tag: Optional[str] = None, sort: Optional[str] = None, source: Optional[str] = None,
        limit: Optional[int] = None, bypass_backoff: bool = False,
    ) -> bool:
        """Fetch /api/v1/gallery/feed off the UI thread."""
        generation = self._account_generation

        def _fetch() -> None:
            raw = self._client.get_feed(tag=tag, sort=sort, source=source, limit=limit, bypass_backoff=bypass_backoff)
            items = raw.get("items") if isinstance(raw, Mapping) else None
            works = _parse_models(items, GalleryWork.from_dict, lambda w: bool(w.work_id))
            self._safe_emit("_feed_loaded", generation, works)

        return self._run_sync("feed", "feed", _fetch, generation=generation, check_enabled=True)

    def refresh_notifications(self, *, limit: Optional[int] = None, bypass_backoff: bool = False) -> bool:
        """Fetch /api/v1/account/notifications off the UI thread."""
        generation = self._account_generation

        def _fetch() -> None:
            raw = self._client.get_notifications(limit=limit, bypass_backoff=bypass_backoff)
            items = raw.get("items") if isinstance(raw, Mapping) else None
            parsed = _parse_models(items, GalleryNotification.from_dict, lambda n: bool(n.notification_id))
            raw_unread = raw.get("unread_count") if isinstance(raw, Mapping) else None
            server_unread = (
                max(0, int(raw_unread))
                if isinstance(raw_unread, int) and not isinstance(raw_unread, bool)
                else None
            )
            has_more = bool(raw.get("next_cursor")) if isinstance(raw, Mapping) else False
            self._safe_emit("_notifications_loaded", generation, (parsed, server_unread, has_more))

        return self._run_sync(
            "notifications", "notifications", _fetch,
            generation=generation, check_enabled=True, require_session=True,
        )

    def _apply_config(self, cfg: GalleryConfig) -> None:
        if self._closed:
            return
        prev_enabled = self._config.gallery_enabled
        self._config = cfg
        sync_reasons = getattr(self._client, "set_allowed_report_reasons", None)
        if callable(sync_reasons):
            try:
                sync_reasons(list(cfg.report_reasons) + [entry.key for entry in cfg.report_reason_catalog])
            except (TypeError, ValueError):
                _logger.debug("Failed to sync dynamic report reasons onto client", exc_info=True)
        self._danmaku_validator.update_limits(max_chars=cfg.danmaku_max_chars, cooldown_sec=cfg.danmaku_cooldown_sec)
        self.config_changed.emit(cfg)
        if cfg.gallery_enabled != prev_enabled:
            self.gallery_enabled_changed.emit(cfg.gallery_enabled)
            if not cfg.gallery_enabled:
                self.feed_changed.emit([])

    def _apply_profile(self, generation: int, profile: AccountProfile, revision: int | None = None) -> None:
        if self._closed or generation != self._account_generation:
            return
        if revision is not None and revision != self._profile_refresh_revision:
            return
        self._profile = profile
        self._unread_notifications_count = profile.unread_notifications_count
        self.profile_changed.emit(profile)
        unacked = [card for card in profile.pending_honor_cards if not card.acknowledged]
        if unacked and generation == self._account_generation:
            self.honor_cards_pending.emit(unacked)

    def _apply_feed(self, generation: int, works: list[GalleryWork]) -> None:
        if not self._closed and generation == self._account_generation and self._config.gallery_enabled:
            self._feed_works = list(works)
            self.feed_changed.emit(self.effective_showcase_works())

    def _commit_notifications(self, unread: int) -> None:
        self._unread_notifications_count = unread
        if self._profile is not None:
            self._profile = replace(self._profile, unread_notifications_count=unread)
        self.notifications_changed.emit(list(self._notifications), unread)

    def _apply_notifications(
        self, generation: int,
        notifications: (
            list[GalleryNotification]
            | tuple[list[GalleryNotification], Optional[int]]
            | tuple[list[GalleryNotification], Optional[int], bool]
        ),
    ) -> None:
        if self._closed or generation != self._account_generation:
            return
        server_unread: Optional[int] = None
        has_more = False
        if isinstance(notifications, tuple):
            self._notifications = list(notifications[0])
            server_unread = notifications[1]
            if len(notifications) == 3:
                has_more = bool(notifications[2])
        else:
            self._notifications = list(notifications)
        page_unread = sum(1 for item in self._notifications if not item.is_read)
        prev_unread = self.unread_notifications_count
        unread = (
            max(0, server_unread) if server_unread is not None
            else (max(prev_unread, page_unread) if has_more else page_unread)
        )
        self._notifications_has_more = has_more
        self._commit_notifications(unread)

    def mark_notifications_read_local(
        self, ids: Optional[Sequence[str]] = None, all: bool = False,
        *, unread_count: Optional[int] = None, marked_count: Optional[int] = None,
    ) -> int:
        """Synchronize local notification read state and unread count without hitting the network."""
        if self._closed:
            return self.unread_notifications_count
        mark_all = bool(all)
        id_set = {str(nid) for nid in ids if nid} if ids is not None else set()
        if not mark_all and not id_set:
            return self.unread_notifications_count

        prev_unread = self.unread_notifications_count
        to_mark = [not item.is_read and (mark_all or item.notification_id in id_set) for item in self._notifications]
        newly_read = sum(to_mark)
        self._notifications = [replace(item, is_read=True) if flag else item for item, flag in zip(self._notifications, to_mark)]

        page_unread = sum(1 for item in self._notifications if not item.is_read)
        if unread_count is not None and not isinstance(unread_count, bool):
            unread = max(page_unread, int(unread_count))
        elif mark_all:
            unread = 0
        else:
            delta = max(0, int(marked_count)) if marked_count is not None and not isinstance(marked_count, bool) else newly_read
            if self._notifications_has_more or prev_unread > page_unread + newly_read:
                unread = max(page_unread, prev_unread - delta)
            elif self._notifications:
                unread = page_unread
            else:
                unread = max(0, prev_unread - (delta if marked_count is not None else len(id_set))) if self._profile is not None else 0
        self._commit_notifications(unread)
        return unread

    def _handle_operation_failed(self, generation: Optional[int], operation: str, error_code: str) -> None:
        if self._closed or (generation is not None and generation != self._account_generation):
            return
        self.sync_error.emit(operation, error_code)


def apply_config_snapshot(store: GalleryStateStore, raw: Mapping[str, Any]) -> GalleryConfig:
    """Synchronous helper to apply a parsed /api/v1/config payload onto a store."""
    cfg = GalleryConfig.from_dict(raw)
    store._apply_config(cfg)
    return cfg


def apply_profile_snapshot(store: GalleryStateStore, raw: Mapping[str, Any]) -> AccountProfile:
    """Synchronous helper to apply a parsed /api/v1/account/me payload onto a store."""
    profile = AccountProfile.from_dict(raw)
    store._apply_profile(store._account_generation, profile)
    return profile
