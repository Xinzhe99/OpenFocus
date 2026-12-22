"""Shared constants, data helpers, Qt widget primitives, and base dialog for Gallery Hub."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
import urllib.parse

from PyQt6.QtCore import QEvent, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QLayout, QLineEdit,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from core.gallery_media import extract_exif_summary, format_exif_summary
from core.gallery_state import BoostPackage, CatalogEntry, DEFAULT_BOOST_PACKAGES, GalleryAnnouncement
from locales.gallery_i18n import normalize_lang_code, t_gallery
from ui._qt_builders import make_button
from utils.design_tokens import RADIUS, palette, rgba
from utils.gallery_client import _extract_upload_target
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

MAX_BATCH_UPLOAD = 10
DEFAULT_UPLOAD_COST_POINTS = 0
DEFAULT_COMMENT_MAX_CHARS = 500
MEDIA_TIMEOUT_SEC = 5.0
MAX_MEDIA_BYTES = 8 * 1024 * 1024
MAX_MEDIA_CACHE_ENTRIES = 64
_IMAGE_FILE_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp);;All Files (*)"
_DEFINITIVE_NO_CHARGE_ERRORS = frozenset({
    "unauthorized", "account_disabled", "gallery_disabled", "gallery_terms_required", "forbidden",
    "invalid_request", "invalid_media", "file_too_large", "content_rejected", "insufficient_points",
    "upload_not_found", "upload_expired", "upload_incomplete", "batch_limit_exceeded",
})
_PERIOD_REWARD_KEYS: dict[str, tuple[str, ...]] = {
    "7d": ("7d", "weekly"), "1m": ("1m", "monthly"), "6m": ("6m", "half_yearly"),
    "1y": ("1y", "yearly"), "3y": ("3y",), "5y": ("5y",),
    "weekly": ("weekly", "7d"), "monthly": ("monthly", "1m"),
    "half_yearly": ("half_yearly", "6m"), "yearly": ("yearly", "1y"),
}
_EXIF_FIELDS: tuple[tuple[str, str], ...] = (
    ("camera", "gallery_publish_exif_camera"), ("lens", "gallery_publish_exif_lens"),
    ("focal_length", "gallery_publish_exif_focal"), ("aperture", "gallery_publish_exif_aperture"),
    ("shutter", "gallery_publish_exif_shutter"), ("iso", "gallery_publish_exif_iso"),
)


def _set_cid(widget: QWidget, cid: str, *, object_name: str | None = None) -> None:
    """Assign stable ``controlId`` and ``objectName`` for ``openfocus ctl``."""
    widget.setProperty("controlId", cid)
    widget.setObjectName(object_name or cid)


def _clear_layout(layout: QLayout) -> None:
    """Remove and schedule deletion of all child widgets in a Qt layout."""
    while layout.count():
        widget = layout.takeAt(0).widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _work_id(work: Any) -> str:
    return str(_get(work, "work_id", "") or _get(work, "id", ""))


def _is_ad_work(work: Any) -> bool:
    """Return True for Square feed ad cards (never real gallery works)."""
    if work is None:
        return False
    return (
        bool(_get(work, "is_ad", False))
        or bool(str(_get(work, "ad_id", "") or "").strip())
        or _work_id(work).startswith("ad_")
    )


def _is_safe_https_url(url: Any) -> bool:
    """Strictly allow only https:// URLs with a non-empty network location."""
    cleaned = url.strip() if isinstance(url, str) else ""
    if not cleaned:
        return False
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError:
        return False
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


def _btn(
    text: str, on_click: Callable[..., Any] | None = None, *, cid: str | None = None,
    object_name: str | None = None, primary: bool = False, flat: bool = False,
    checkable: bool = False, checked: bool = False, auto_default: bool | None = False,
    pointer: bool = False, visible: bool = True, props: Mapping[str, Any] | None = None, **kwargs: Any,
) -> QPushButton:
    """Create a configured QPushButton reusing ``ui._qt_builders.make_button``."""
    btn = make_button(
        text, on_click, checkable=checkable, checked=checked, auto_default=auto_default,
        control_id=cid, object_name=(object_name or cid) if (object_name or cid) else None, **kwargs,
    )
    if flat:
        btn.setFlat(True)
    if primary:
        btn.setProperty("primary", True)
    if pointer:
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if not visible:
        btn.setVisible(False)
    for k, v in (props or {}).items():
        btn.setProperty(k, v)
    return btn


def _lbl(
    text: str = "", *, cid: str | None = None, object_name: str | None = None,
    word_wrap: bool = False, align: Qt.AlignmentFlag | None = None,
    text_role: str | None = None, visible: bool = True,
) -> QLabel:
    lbl = QLabel(text)
    if cid:
        _set_cid(lbl, cid, object_name=object_name)
    elif object_name:
        lbl.setObjectName(object_name)
    if word_wrap:
        lbl.setWordWrap(True)
    if align is not None:
        lbl.setAlignment(align)
    if text_role:
        lbl.setProperty("textRole", text_role)
    if not visible:
        lbl.setVisible(False)
    return lbl


def _line_edit(
    cid: str, *, object_name: str | None = None, placeholder: str = "", text: str = "",
    max_len: int | None = None, clear_btn: bool = False, on_changed: Callable[..., Any] | None = None,
    on_edited: Callable[..., Any] | None = None, on_return: Callable[..., Any] | None = None,
) -> QLineEdit:
    edit = QLineEdit()
    _set_cid(edit, cid, object_name=object_name)
    if placeholder:
        edit.setPlaceholderText(placeholder)
    if text:
        edit.setText(text)
    if max_len is not None:
        edit.setMaxLength(max_len)
    if clear_btn:
        edit.setClearButtonEnabled(True)
    for sig, slot in ((edit.textChanged, on_changed), (edit.textEdited, on_edited), (edit.returnPressed, on_return)):
        if slot is not None:
            sig.connect(slot)
    return edit


def _check_box(i18n_key: str, cid: str, checked: bool = False, slot: Callable[..., Any] | None = None) -> QCheckBox:
    cb = QCheckBox(t_gallery(i18n_key))
    _set_cid(cb, cid)
    cb.setChecked(checked)
    if slot is not None:
        cb.toggled.connect(slot)
    return cb


def _scroll_panel(
    layout_cls: type = QVBoxLayout, *, host_cid: str | None = None,
    margins: int | tuple[int, int, int, int] | None = None, spacing: int | None = None,
) -> tuple[QScrollArea, QWidget, Any]:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    host = QWidget()
    if host_cid:
        _set_cid(host, host_cid)
    lay = layout_cls(host)
    if margins is not None:
        lay.setContentsMargins(*((margins,) * 4 if isinstance(margins, int) else margins))
    if spacing is not None:
        lay.setSpacing(spacing)
    scroll.setWidget(host)
    return scroll, host, lay


def _build_boost_tier_buttons(
    layout: QHBoxLayout, packages: Sequence[BoostPackage], selected_id: str,
    cid_prefix: str, on_select: Callable[[BoostPackage], None], target: dict[str, QPushButton],
) -> None:
    _clear_layout(layout)
    target.clear()
    for pkg in packages:
        label = pkg.label or t_gallery("gallery_boost_tier_label", impressions=pkg.impressions, points=pkg.points)
        if pkg.recommended and cid_prefix == "gallery_boost_tier":
            label = f"★ {label}"
        btn = _btn(
            label, lambda _=False, p=pkg: on_select(p), cid=f"{cid_prefix}_{pkg.package_id}",
            checkable=True, checked=pkg.package_id == selected_id, pointer=True, props={"boostTier": True},
        )
        layout.addWidget(btn, 1)
        target[pkg.package_id] = btn


def _parse_items(resp: Any) -> list[Any]:
    items = _get(resp, "items", resp) if isinstance(resp, Mapping) else resp
    return list(items or ())


def _append_unique_works(target: list[Any], incoming: Sequence[Any]) -> list[Any]:
    seen = {_work_id(w) for w in target if _work_id(w)}
    added: list[Any] = []
    for work in incoming:
        wid = _work_id(work)
        if not wid or wid not in seen:
            if wid:
                seen.add(wid)
            target.append(work)
            added.append(work)
    return added


def _resolve_catalog_entry(
    raw: Any, lang: str, fallback_fn: Callable[[str], str], i18n_prefix: str,
) -> tuple[str, str] | None:
    """Resolve ``(key, localized_label)`` from a CatalogEntry, mapping, or string key."""
    code = normalize_lang_code(lang) or "en"
    if isinstance(raw, CatalogEntry):
        key, label = raw.key.strip(), raw.labels.get(code) or raw.labels.get("en") or ""
    elif isinstance(raw, Mapping):
        if raw.get("enabled") is False:
            return None
        key = str(raw.get("key") or raw.get("id") or "").strip()
        labels = raw.get("labels") if isinstance(raw.get("labels"), Mapping) else {}
        label = str(
            labels.get(code) or labels.get("en") or raw.get(code) or raw.get("en") or raw.get("label") or ""
        ).strip()
    else:
        key, label = str(raw or "").strip(), ""
    if not key:
        return None
    if not label:
        translated = fallback_fn(key)
        label = key.replace("_", " ").title() if translated == f"{i18n_prefix}{key}" else translated
    return key, label


def _build_catalog_specs(
    raw_specs: Sequence[Any], lang: str, fallback_fn: Callable[[str], str], i18n_prefix: str,
) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for raw in raw_specs:
        resolved = _resolve_catalog_entry(raw, lang, fallback_fn, i18n_prefix)
        if resolved is not None and resolved[0] not in seen:
            seen.add(resolved[0])
            out.append(resolved)
    return out


def _resolve_announcement_parts(ann: Any, lang: str) -> tuple[str, str, str, str]:
    parsed = GalleryAnnouncement.from_dict(ann) if isinstance(ann, Mapping) else ann
    if isinstance(parsed, GalleryAnnouncement):
        return (parsed.announcement_id, parsed.localized_title(lang), parsed.localized_body(lang), parsed.link_url)
    return ("", "", "", "")


def _work_title(work: Any) -> str:
    return str(_get(work, "title", "") or "").strip() or t_gallery("gallery_untitled_work")


def _work_liked(work: Any) -> bool:
    val = _get(work, "viewer_liked", None)
    return bool(_get(work, "liked_by_me", False) if val is None else val)


def _work_tags(work: Any) -> list[str]:
    tags = _get(work, "ai_tags", None)
    return [str(t) for t in ((_get(work, "tags", ()) if tags is None else tags) or ())]


def _work_author(work: Any) -> tuple[str, str, tuple[str, ...]]:
    """Normalize author fields from flat keys or nested ``author`` objects."""
    nested = _get(work, "author", None)
    author_id = str(
        _get(work, "author_id", "") or _get(work, "user_id", "")
        or (_get(nested, "user_id", "") or _get(nested, "id", "") if nested is not None else "")
    )
    nickname = str(
        _get(work, "author_nickname", "") or _get(work, "author_name", "")
        or (_get(nested, "nickname", "") or _get(nested, "name", "") if nested is not None else "")
        or t_gallery("gallery_author_label")
    )
    raw_badges = _get(work, "author_badges", None) or (_get(nested, "badges", None) if nested is not None else None) or ()
    return author_id, nickname, tuple(str(b) for b in raw_badges)


def _comment_author(comment: Any) -> str:
    nested = _get(comment, "author", None)
    name = (
        _get(comment, "author_nickname", "") or _get(comment, "author_name", "")
        or (_get(nested, "nickname", "") or _get(nested, "name", "") if nested is not None else "")
    )
    return str(name or t_gallery("gallery_author_label"))


def _error_code_from_exc(exc: Exception) -> str:
    for attr in ("error", "code", "error_code", "category"):
        val = getattr(exc, attr, None)
        if isinstance(val, str) and val:
            return val
    return "internal_error"


def _error_details_from_exc(exc: Exception) -> dict[str, Any]:
    details = getattr(exc, "details", None)
    return dict(details) if isinstance(details, Mapping) else {}


def _is_ambiguous_confirm_error(exc: Exception) -> bool:
    """Return True when a confirm error may have succeeded server-side."""
    code = _error_code_from_exc(exc)
    if code in _DEFINITIVE_NO_CHARGE_ERRORS:
        return False
    is_transient = getattr(exc, "is_transient", None)
    if callable(is_transient):
        try:
            if is_transient():
                return True
        except Exception as err:
            _logger.debug("is_transient check failed: %s", err)
    return code in (
        "network_error", "timeout", "rate_limited", "provider_error", "internal_error",
        "http_error", "invalid_response",
    ) or isinstance(exc, (TimeoutError, ConnectionError, OSError))


def _extract_exif_dict(source: Any, media_helper: Any = None) -> dict[str, str]:
    extractor = (
        media_helper.extract_exif_summary
        if media_helper is not None and hasattr(media_helper, "extract_exif_summary")
        else extract_exif_summary
    )
    try:
        res = extractor(source)
        if isinstance(res, Mapping):
            return {str(k): str(v) for k, v in res.items() if v not in (None, "")}
    except Exception:
        _logger.debug("EXIF summary extraction failed", exc_info=True)
    return {}


format_exif_line = format_exif_summary


def _paint_pill(painter: QPainter, rect: QRectF, bg: QColor, fg: QColor, text: str, radius: float) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    painter.fillPath(path, bg)
    painter.setPen(fg)
    if text:
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def _make_font(px: int | None = None, pt: int | None = None, weight: QFont.Weight = QFont.Weight.DemiBold) -> QFont:
    font = QFont()
    if px is not None:
        font.setPixelSize(px)
    if pt is not None:
        font.setPointSize(pt)
    font.setWeight(weight)
    return font


def _extract_upload_urls(inspect_resp: Mapping[str, Any]) -> tuple[str, dict[str, str], str, dict[str, str]]:
    return (*_extract_upload_target(inspect_resp, "full"), *_extract_upload_target(inspect_resp, "thumb"))


def _normalize_boost_packages(raw_packages: Any) -> list[BoostPackage]:
    if not isinstance(raw_packages, (list, tuple)):
        return list(DEFAULT_BOOST_PACKAGES)
    parsed = [
        pkg for item in raw_packages
        for pkg in (item if isinstance(item, BoostPackage) else (BoostPackage.from_dict(item) if isinstance(item, Mapping) else None),)
        if pkg is not None and pkg.package_id and pkg.impressions > 0 and pkg.points >= 0
    ]
    return parsed if parsed else list(DEFAULT_BOOST_PACKAGES)


def _dialog_stylesheet(theme: str = "dark") -> str:
    c, r = palette(theme), RADIUS
    rules = (
        ("QDialog", f"background: {c['bg']}; color: {c['text']};"),
        ("QWidget", f"color: {c['text']};"),
        ("QScrollArea", "background: transparent; border: none;"),
        ("QScrollArea > QWidget > QWidget", "background: transparent;"),
        ("QTabWidget::pane", f"border: none; background: {c['bg']};"),
        ("QFrame#hubNavRail", f"background: {c['surface']}; border-right: 1px solid {c['border']};"),
        ("QFrame#hubNavDivider", f"background: {c['border']}; max-height: 1px;"),
        ("QFrame#hubPointsCard", f"background: {c['surfaceSunken']}; border: 1px solid {c['border']}; border-radius: {r['md']}px;"),
        ("QLabel#hubBrandTitle", f"font-size: 13pt; font-weight: 700; color: {c['text']};"),
        ("QLabel#hubBrandSubtitle", f"font-size: 8.5pt; color: {c['textMuted']};"),
        ('QLabel[textRole="heading"]', "font-size: 13pt; font-weight: 700;"),
        ('QLabel[textRole="honorHeading"]', "font-size: 15pt; font-weight: 700;"),
        ('QLabel[textRole="trophy"]', "font-size: 30pt;"),
        ('QLabel[textRole="bold"], QLabel#publishBalanceTitle', f"font-weight: 600; color: {c['text']};"),
        ('QPushButton[navItem="true"]', f"background: transparent; color: {c['textMuted']}; border: none; border-radius: {r['md']}px; padding: 9px 12px; text-align: left; font-size: 10pt; font-weight: 500;"),
        ('QPushButton[navItem="true"]:hover', f"background: {c['surfaceHover']}; color: {c['text']};"),
        ('QPushButton[navItem="true"]:checked', f"background: {c['accentSoft']}; color: {c['accentSoftText']}; font-weight: 700;"),
        ("QLineEdit#squareSearchInput", f"background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['pill']}px; padding: 6px 14px; min-height: 20px; selection-background-color: {c['accent']}; selection-color: {c['textOnAccent']};"),
        ("QLineEdit#squareSearchInput:focus, QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus", f"border-color: {c['borderFocus']};"),
        ("QLineEdit, QPlainTextEdit, QComboBox, QListWidget", f"background: {c['controlBg']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['sm']}px; padding: 4px 8px;"),
        ("QComboBox::drop-down", "border: none; width: 20px;"),
        ("QListWidget::item", f"padding: 6px 8px; border-radius: {r['xs']}px;"),
        ("QListWidget::item:selected", f"background: {c['accentSoft']}; color: {c['accentSoftText']};"),
        ("QFrame#galleryCard, QFrame#honorCardFrame, QFrame#publishCostCard, QFrame#publishBoostCard", f"background: {c['surface']}; border: 1px solid {c['border']}; border-radius: {r['md']}px;"),
        ("QFrame#discoveryCard", f"background: {c['surface']}; border: 1px solid {c['border']}; border-radius: {r['lg']}px;"),
        ("QFrame#discoveryCard:hover", f"border-color: {c['borderStrong']};"),
        ("QLabel#cardTitleLabel", f"color: {c['text']}; font-weight: 600; font-size: 9.5pt;"),
        ("QLabel#mutedLabel", f"color: {c['textMuted']};"),
        ("QLabel#warningBanner", f"background: {c['warningSoft']}; color: {c['warning']}; border: 1px solid {c['warning']}; border-radius: {r['sm']}px; padding: 6px 10px;"),
        ("QLabel#freeBadge", f"background: {c['successSoft']}; color: {c['success']}; border: 1px solid {c['success']}; border-radius: {r['xs']}px; padding: 2px 7px; font-size: 8.5pt; font-weight: 600;"),
        ("QLabel#badgeOpenFocus", f"background: {c['accentSoft']}; color: {c['accentSoftText']}; border: 1px solid {c['accent']}; border-radius: {r['xs']}px; padding: 2px 6px; font-size: 8pt; font-weight: 600;"),
        ("QLabel#badgeSource", f"background: {c['surfaceHover']}; color: {c['textMuted']}; border-radius: {r['xs']}px; padding: 2px 6px;"),
        ("QLabel#badgeAd", f"background: {c['surfaceHover']}; color: {c['textMuted']}; border: 1px solid {c['border']}; border-radius: {r['xs']}px; padding: 1px 6px; font-size: 8pt; font-weight: 600;"),
        ("QFrame#announcementBanner", f"background: {c['accentSoft']}; border: 1px solid {c['border']}; border-left: 3px solid {c['accent']}; border-radius: {r['sm']}px;"),
        ("QLabel#announcementTitle", f"color: {c['text']}; font-weight: 600; font-size: 9pt;"),
        ("QLabel#announcementBody", f"color: {c['textMuted']}; font-size: 8.5pt;"),
        ("QLabel#publishCostWarn", f"color: {c['warning']}; font-weight: 600;"),
        ("QPushButton", f"background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['sm']}px; padding: 5px 12px;"),
        ("QPushButton:hover", f"background: {c['surfaceHover']}; border-color: {c['borderStrong']};"),
        ("QPushButton:disabled", f"background: {c['controlDisabled']}; color: {c['textFaint']}; border-color: {c['border']};"),
        ('QPushButton[flat="true"]', f"background: transparent; border: none; color: {c['link']}; padding: 3px 6px;"),
        ('QPushButton[flat="true"]:hover', f"background: {c['surfaceHover']};"),
        ('QPushButton[cardAuthor="true"]', f"background: transparent; border: none; color: {c['textMuted']}; text-align: left; padding: 0px; font-size: 8.5pt;"),
        ('QPushButton[cardAuthor="true"]:hover', f"background: transparent; color: {c['text']};"),
        ('QPushButton[likeChip="true"]', f"background: transparent; border: none; color: {c['textMuted']}; padding: 2px 4px; font-size: 9pt; font-weight: 500;"),
        ('QPushButton[likeChip="true"]:hover', f"background: transparent; color: {c['danger']};"),
        ('QPushButton[likeChip="true"][liked="true"]', f"color: {c['danger']}; font-weight: 600;"),
        ('QPushButton[chip="true"]', f"background: {c['surface']}; color: {c['textMuted']}; border: 1px solid {c['border']}; border-radius: {r['pill']}px; padding: 4px 13px; min-height: 18px; font-size: 9pt; font-weight: 500;"),
        ('QPushButton[chip="true"]:hover', f"background: {c['surfaceHover']}; color: {c['text']};"),
        ('QPushButton[chip="true"]:checked', f"background: {c['text']}; color: {c['surface']}; border-color: {c['text']}; font-weight: 600;"),
        ('QPushButton[boostTier="true"]', f"background: {c['surfaceSunken']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['sm']}px; padding: 7px 11px; font-weight: 500;"),
        ('QPushButton[boostTier="true"]:hover', f"background: {c['surfaceHover']}; border-color: {c['borderStrong']};"),
        ('QPushButton[boostTier="true"]:checked', f"background: {c['accentSoft']}; color: {c['accentSoftText']}; border: 1.5px solid {c['accent']}; font-weight: 700;"),
        ('QPushButton[primary="true"]', f"background: {c['accent']}; color: {c['textOnAccent']}; border: none; border-radius: {r['sm']}px; padding: 7px 16px; font-weight: 600;"),
        ('QPushButton[primary="true"]:hover', f"background: {c['accentHover']};"),
        ('QPushButton[primary="true"]:pressed', f"background: {c['accentPressed']};"),
        ('QPushButton[primary="true"]:disabled', f"background: {c['controlDisabled']}; color: {c['textFaint']};"),
        ("QScrollBar:vertical", "background: transparent; width: 8px; margin: 2px 0;"),
        ("QScrollBar::handle:vertical", f"background: {rgba(c['textMuted'], 0.30)}; border-radius: 4px; min-height: 28px;"),
        ("QScrollBar::handle:vertical:hover", f"background: {rgba(c['textMuted'], 0.50)};"),
        ("QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal", "width: 0px; height: 0px;"),
        ("QScrollBar:horizontal", "background: transparent; height: 6px; margin: 0 2px;"),
        ("QScrollBar::handle:horizontal", f"background: {rgba(c['textMuted'], 0.25)}; border-radius: 3px; min-width: 24px;"),
    )
    return "\n".join(f"{sel} {{ {body} }}" for sel, body in rules)


@dataclass
class PublishQueueItem:
    """Single queued image in the Publish Work tab."""

    source: Any
    label: str
    title: str = ""
    exif: dict[str, str] = field(default_factory=dict)
    manual_exif_overrides: dict[str, str] = field(default_factory=dict)
    stage: str = "pending"
    status_message: str = ""
    points_deducted: bool | None = False
    openfocus_badge: bool = False
    work_id: str = ""
    upload_id: str = ""
    idempotency_key: str = ""
    preview_base_qimage: QImage | None = field(default=None, repr=False, compare=False)


class _GalleryBaseDialog(QDialog):
    """Shared lifecycle, theme, and async-wait shell for gallery dialogs."""

    def _init_shell(
        self, cid: str, object_name: str, title: str, theme: str, *,
        size: tuple[int, int] | None = None, min_width: int | None = None, delete_on_close: bool = False,
    ) -> None:
        if delete_on_close:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        _set_cid(self, cid, object_name=object_name)
        self._theme = theme
        self.setWindowTitle(title)
        if size is not None:
            self.resize(*size)
        if min_width is not None:
            self.setMinimumWidth(min_width)
        self.setStyleSheet(_dialog_stylesheet(theme))

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        self.setStyleSheet(_dialog_stylesheet(theme))
        self._on_theme_applied(theme)

    def _on_theme_applied(self, _theme: str) -> None:
        pass

    def _can_close(self) -> bool:
        return True

    def _on_shutdown(self) -> None:
        pass

    def _shutdown_dialog(self) -> None:
        self._on_shutdown()
        for attr in ("_runner", "_media_loader"):
            helper = getattr(self, attr, None)
            if helper is not None:
                helper.shutdown()

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        return all(
            getattr(self, attr).wait_for_idle(timeout)
            for attr in ("_runner", "_media_loader") if getattr(self, attr, None) is not None
        )

    def done(self, result: int) -> None:
        if not self._can_close():
            return
        self._shutdown_dialog()
        super().done(result)

    def closeEvent(self, event: QEvent) -> None:
        if not self._can_close():
            event.ignore()
            return
        self._shutdown_dialog()
        super().closeEvent(event)
