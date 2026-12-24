"""Standalone OpenFocus Gallery Hub, Author Showcase, Upload Prompt, and Honor Card dialogs.

All UI copy resolves through ``locales.gallery_i18n`` (12 languages). Every
network request and upload media preparation runs off the Qt GUI thread via
``_DialogTaskRunner`` / ``_BoundedMediaLoader`` so slow connections never freeze
the interface.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from PyQt6.QtCore import QEvent, QEventLoop, QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QMessageBox, QPushButton, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from core.gallery_state import BoostPackage
from dialogs._gallery_common import (
    DEFAULT_COMMENT_MAX_CHARS, DEFAULT_UPLOAD_COST_POINTS, MAX_BATCH_UPLOAD,
    MAX_MEDIA_BYTES, MAX_MEDIA_CACHE_ENTRIES, MEDIA_TIMEOUT_SEC, PublishQueueItem,
    _DEFINITIVE_NO_CHARGE_ERRORS, _EXIF_FIELDS, _GalleryBaseDialog, _IMAGE_FILE_FILTER,
    _PERIOD_REWARD_KEYS, _append_unique_works, _btn, _build_boost_tier_buttons,
    _build_catalog_specs, _check_box, _clear_layout, _comment_author, _dialog_stylesheet,
    _error_code_from_exc, _error_details_from_exc, _extract_exif_dict, _extract_upload_urls,
    _get, _is_ad_work, _is_ambiguous_confirm_error, _is_safe_https_url, _lbl, _line_edit,
    _make_font, _normalize_boost_packages, _paint_pill, _parse_items,
    _resolve_announcement_parts, _resolve_catalog_entry, _scroll_panel, _set_cid,
    _work_author, _work_id, _work_liked, _work_tags, _work_title, format_exif_line,
)
from dialogs._gallery_companions import (
    AuthorShowcaseDialog, BoostWorkDialog, GalleryAgreementDialog, HonorCardDialog,
    ReportContentDialog, UploadPromptDialog, _open_boost_dialog_for,
)
from dialogs._gallery_detail import WorkDetailDialog, _AuthorAvatarDot, _RoundedCoverButton
from dialogs._gallery_media import (
    _array_to_uint8_rgb, _draw_watermark_on_qimage, _encode_webp_pair, _image_from_any,
    _load_path_qimage, _pixmap_from_any, _rgb_to_qimage, render_watermark_preview,
)
from dialogs._gallery_publish import _GalleryPublishMixin
from dialogs._gallery_workers import (
    _AsyncQtQueue, _BoundedMediaLoader, _DialogTaskRunner, _bind_thumb_slot,
    _submit_action_toggle, _wait_for_idle_signal,
)
from locales import trans
from locales.gallery_i18n import (
    AI_TAG_KEYS, LEADERBOARD_PERIOD_KEYS, current_ui_language, t_gallery, translate_error,
    translate_period, translate_tag,
)
from ui._qt_builders import make_card, make_hbox, make_vbox
from ui.frame_pixels import block_signals, is_qobject_alive, safe_disconnect
from ui.ui_utils import ask_confirmation
from utils.design_tokens import SPACE
from utils.gallery_client import _accepted_kwargs
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

__all__ = [
    "MAX_BATCH_UPLOAD",
    "DEFAULT_UPLOAD_COST_POINTS",
    "DEFAULT_COMMENT_MAX_CHARS",
    "MEDIA_TIMEOUT_SEC",
    "MAX_MEDIA_BYTES",
    "MAX_MEDIA_CACHE_ENTRIES",
    "QEventLoop",
    "PublishQueueItem",
    "GalleryAgreementDialog",
    "ReportContentDialog",
    "UploadPromptDialog",
    "HonorCardDialog",
    "AuthorShowcaseDialog",
    "BoostWorkDialog",
    "WorkDetailDialog",
    "GalleryHubDialog",
    "format_exif_line",
    "render_watermark_preview",
    "_AsyncQtQueue",
    "_DialogTaskRunner",
    "_BoundedMediaLoader",
    "_GalleryBaseDialog",
    "_RoundedCoverButton",
    "_AuthorAvatarDot",
    "_clear_layout",
    "_error_code_from_exc",
    "_get",
    "_set_cid",
    "_wait_for_idle_signal",
    "_dialog_stylesheet",
    "_DEFINITIVE_NO_CHARGE_ERRORS",
    "_EXIF_FIELDS",
    "_IMAGE_FILE_FILTER",
    "_PERIOD_REWARD_KEYS",
    "_array_to_uint8_rgb",
    "_rgb_to_qimage",
    "_load_path_qimage",
    "_image_from_any",
    "_pixmap_from_any",
    "_draw_watermark_on_qimage",
    "_encode_webp_pair",
    "_extract_exif_dict",
    "_extract_upload_urls",
    "_build_boost_tier_buttons",
    "_comment_author",
    "_error_details_from_exc",
    "_is_ambiguous_confirm_error",
    "_make_font",
    "_paint_pill",
    "_resolve_catalog_entry",
]


class GalleryHubDialog(_GalleryPublishMixin, _GalleryBaseDialog):
    """Standalone OpenFocus Community Square & Gallery Hub (100% non-blocking GUI).

    Modern Xiaohongshu-style discovery shell with left navigation rail + 4 tabs:
      0. Discover / Community Square (search, category chips, rounded-card feed, pagination)
      1. Leaderboard (UTC 7d/1m/6m/1y/3y/5y ranking & reward tier info)
      2. Publish Work (free 0-pt community publish, optional paid fusion-showcase boost,
         10-image batch cap, top-left watermark default OFF, per-row EXIF preservation)
      3. My Showcase (own works, stats, boost exposure, inline Allow Download toggle, delete)
    """

    download_work_requested = pyqtSignal(object)
    work_published = pyqtSignal(object)
    publication_finished = pyqtSignal()
    account_center_requested = pyqtSignal()
    downloads_folder_requested = pyqtSignal()

    def __init__(
        self, *, client: Any = None, state_store: Any = None, media_helper: Any = None,
        media_fetcher: Callable[[str], bytes] | None = None, disk_cache: Any = None,
        parent: QWidget | None = None, theme: str = "dark", initial_tab: int = 0,
        prefill_images: Sequence[Any] | None = None, prefill_openfocus_badge: bool = False,
    ):
        super().__init__(parent)
        self._client, self._state_store = client, state_store
        self._media_helper, self._media_fetcher = media_helper, media_fetcher
        self._danmaku_translation_mode: str | None = None
        self._did_initial_refresh = False
        self._runner = _DialogTaskRunner(self, client)
        self._media_loader = _BoundedMediaLoader(self, fetcher=media_fetcher, disk_cache=disk_cache)

        self._active_tag: str | None = None
        self._active_sort, self._active_search, self._active_period = "latest", "", "7d"
        self._square_works: list[Any] = []
        self._square_next_cursor: str | None = None
        self._square_feed_generation = 0
        self._leaderboard_works: list[Any] = []
        self._my_works: list[Any] = []
        self._my_work_checkboxes: dict[str, QCheckBox] = {}
        self._my_work_boost_buttons: dict[str, QPushButton] = {}
        self._publish_queue: list[PublishQueueItem] = []
        self._publishing = False
        self._cached_profile: Any = {}
        self._selected_publish_boost: BoostPackage | None = None
        self._watermark_preview_has_overlay, self._watermark_preview_rendered_text = False, ""
        self._watermark_debounce_timer = self._single_shot(100, self._update_watermark_preview)
        self._search_debounce_timer = self._single_shot(200, self._apply_search_query)

        self._init_shell("gallery_hub_dialog", "galleryHubDialog", t_gallery("gallery_hub_title"), theme, size=(1080, 720))
        root = make_hbox(self, margins=0, spacing=0)
        self._nav_rail = self._build_nav_rail()
        root.addWidget(self._nav_rail)
        content_host = QWidget()
        content_lay = make_vbox(content_host, margins=SPACE["md"], spacing=0)
        self.tabs = QTabWidget()
        _set_cid(self.tabs, "gallery_hub_tabs", object_name="galleryHubTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().hide()
        content_lay.addWidget(self.tabs, 1)
        root.addWidget(content_host, 1)

        self._square_tab, self._leaderboard_tab = self._build_square_tab(), self._build_leaderboard_tab()
        self._publish_tab, self._my_showcase_tab = self._build_publish_tab(), self._build_my_showcase_tab()
        for widget, key in (
            (self._square_tab, "gallery_tab_square"), (self._leaderboard_tab, "gallery_tab_leaderboard"),
            (self._publish_tab, "gallery_tab_publish"), (self._my_showcase_tab, "gallery_tab_my_showcase"),
        ):
            self.tabs.addTab(widget, t_gallery(key))
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self._toggle_store_signals(True)
        trans.languageChanged.connect(self._retranslate_billing)
        self._retranslate_billing()
        if prefill_images:
            self.add_publish_files(prefill_images, openfocus_badge=prefill_openfocus_badge)
            if prefill_openfocus_badge:
                self.openfocus_badge_check.setChecked(True)
        if 0 <= initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(initial_tab)
        self._sync_nav_selection(self.tabs.currentIndex())

    def _single_shot(self, ms: int, slot: Callable[[], None]) -> QTimer:
        t = QTimer(self)
        t.setSingleShot(True)
        t.setInterval(ms)
        t.timeout.connect(slot)
        return t

    def _build_nav_rail(self) -> QFrame:
        rail, lay = make_card("hubNavRail", QVBoxLayout, margins=(SPACE["md"], SPACE["lg"], SPACE["md"], SPACE["md"]), spacing=SPACE["xs"])
        _set_cid(rail, "gallery_hub_nav_rail", object_name="hubNavRail")
        rail.setFixedWidth(212)
        lay.addWidget(_lbl("OpenFocus", object_name="hubBrandTitle"))
        self._nav_subtitle = _lbl(t_gallery("gallery_tab_square"), object_name="hubBrandSubtitle")
        lay.addWidget(self._nav_subtitle)
        lay.addSpacing(SPACE["md"])

        self.nav_buttons: dict[int, QPushButton] = {}
        for tab_idx, cid, glyph, i18n_key in (
            (0, "gallery_nav_square", "✦", "gallery_nav_discover"),
            (2, "gallery_nav_publish", "＋", "gallery_tab_publish"),
            (1, "gallery_nav_leaderboard", "★", "gallery_tab_leaderboard"),
            (3, "gallery_nav_my_showcase", "◈", "gallery_tab_my_showcase"),
        ):
            btn = _btn(f" {glyph}   {t_gallery(i18n_key)}", lambda _=False, idx=tab_idx: self.tabs.setCurrentIndex(idx), cid=cid, checkable=True, pointer=True, props={"navItem": True})
            lay.addWidget(btn)
            self.nav_buttons[tab_idx] = btn

        lay.addSpacing(SPACE["sm"])
        divider = QFrame()
        divider.setObjectName("hubNavDivider")
        divider.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(divider)
        lay.addSpacing(SPACE["sm"])

        self.nav_downloads_btn = _btn(f" ↓   {t_gallery('gallery_nav_downloads')}", self.downloads_folder_requested.emit, cid="gallery_nav_downloads", pointer=True, props={"navItem": True})
        self.nav_account_btn = _btn(f" ○   {t_gallery('gallery_nav_account')}", self.account_center_requested.emit, cid="gallery_nav_account", pointer=True, props={"navItem": True})
        lay.addWidget(self.nav_downloads_btn)
        lay.addWidget(self.nav_account_btn)
        lay.addStretch(1)

        points_card, card_lay = make_card("hubPointsCard", QVBoxLayout, margins=SPACE["sm"], spacing=SPACE["xs"])
        self.hub_points_badge = _lbl("", cid="gallery_hub_points_badge", object_name="badgeOpenFocus", align=Qt.AlignmentFlag.AlignCenter)
        self.hub_points_badge.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.hub_top_up_btn = _btn("", self.account_center_requested.emit, cid="gallery_hub_top_up_btn", flat=True, pointer=True)
        card_lay.addWidget(self.hub_points_badge)
        card_lay.addWidget(self.hub_top_up_btn)
        lay.addWidget(points_card)
        return rail

    def _sync_nav_selection(self, index: int) -> None:
        for tab_idx, btn in self.nav_buttons.items():
            btn.setChecked(tab_idx == index)

    @property
    def is_publishing(self) -> bool:
        return self._publishing

    def _can_close(self) -> bool:
        return not self._publishing

    def _on_shutdown(self) -> None:
        self._watermark_debounce_timer.stop()
        self._search_debounce_timer.stop()
        safe_disconnect(trans.languageChanged, self._retranslate_billing)
        self._toggle_store_signals(False)

    def _on_theme_applied(self, theme: str) -> None:
        for cls in (_RoundedCoverButton, _AuthorAvatarDot):
            for w in self.findChildren(cls):
                if is_qobject_alive(w):
                    w.set_theme(theme)
        for child in self.findChildren((WorkDetailDialog, AuthorShowcaseDialog, BoostWorkDialog)):
            if is_qobject_alive(child):
                child.apply_theme(theme)
        if not self._publish_queue:
            self._update_watermark_preview()

    def _toggle_store_signals(self, connect: bool) -> None:
        if self._state_store is None:
            return
        for sig_name, slot in (("profile_changed", self._on_store_profile_changed), ("config_changed", self._on_store_config_changed)):
            sig = getattr(self._state_store, sig_name, None)
            if connect and sig is not None and hasattr(sig, "connect"):
                sig.connect(slot)
            elif not connect:
                safe_disconnect(sig, slot)

    def _on_store_profile_changed(self, profile: Any) -> None:
        self._cached_profile = profile or {}
        self._refresh_points_summary()

    def _on_store_config_changed(self, cfg: Any) -> None:
        if cfg is None:
            return
        tag_reset = self._rebuild_tag_chips()
        self._rebuild_announcements()
        self._rebuild_publish_boost_tiers()
        self._sync_boost_visibility()
        self._refresh_points_summary()
        self.lb_reward_banner.setText(self._leaderboard_reward_text(self._active_period))
        if tag_reset:
            self.refresh_square()

    def _is_boost_enabled(self) -> bool:
        raw = _get(self._get_config(), "boost_enabled", True)
        return bool(raw) if isinstance(raw, bool) else True

    def _sync_boost_visibility(self) -> None:
        enabled = self._is_boost_enabled()
        if hasattr(self, "publish_boost_card") and is_qobject_alive(self.publish_boost_card):
            self.publish_boost_card.setVisible(enabled)
        if not enabled and hasattr(self, "boost_enable_check") and is_qobject_alive(self.boost_enable_check):
            with block_signals(self.boost_enable_check):
                self.boost_enable_check.setChecked(False)
            if hasattr(self, "_publish_boost_tiers_host") and is_qobject_alive(self._publish_boost_tiers_host):
                self._publish_boost_tiers_host.setVisible(False)
        for btn in list(self._my_work_boost_buttons.values()):
            if is_qobject_alive(btn):
                btn.setVisible(enabled)
        for child in self.findChildren((WorkDetailDialog, BoostWorkDialog)):
            if is_qobject_alive(child):
                child.set_boost_enabled(enabled)

    def _get_boost_packages(self) -> list[BoostPackage]:
        return _normalize_boost_packages(_get(self._get_config(), "boost_packages", None))

    def _on_tab_changed(self, index: int) -> None:
        self._sync_nav_selection(index)
        self._refresh_current_tab()

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        if not self._did_initial_refresh:
            self._did_initial_refresh = True
            self.refresh_silently()

    def refresh_silently(self) -> None:
        """Silently refresh profile/points and active tab off the GUI thread."""
        if self._state_store is not None and hasattr(self._state_store, "refresh_account_silently"):
            try:
                self._state_store.refresh_account_silently()
            except Exception as err:
                _logger.debug("refresh_account_silently failed: %s", err)
        elif self._client is not None and hasattr(self._client, "get_me"):
            self._runner.submit(self._client.get_me, key="hub_get_me", on_success=self._on_store_profile_changed)
        self._refresh_current_tab()

    def _refresh_current_tab(self) -> None:
        fn = {0: self.refresh_square, 1: self.refresh_leaderboard, 3: self.refresh_my_showcase}.get(self.tabs.currentIndex())
        if fn is not None:
            fn()

    def _current_nickname(self) -> str:
        return str(_get(self._get_profile(), "nickname", "") or "").strip()

    def _current_user_id(self) -> str:
        p = self._get_profile()
        return str(_get(p, "user_id", "") or _get(p, "id", "") or "").strip()

    def _get_profile(self) -> Any:
        if self._state_store is not None:
            for attr in ("profile", "account_profile"):
                val = getattr(self._state_store, attr, None)
                if val is not None:
                    return val
        return self._cached_profile

    def _get_config(self) -> Any:
        cfg = getattr(self._state_store, "config", None) if self._state_store is not None else None
        return cfg if cfg is not None else {}

    def _build_square_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_square", object_name="galleryTabSquare")
        layout = make_vbox(tab, margins=(SPACE["xs"], 0, SPACE["xs"], 0), spacing=SPACE["sm"])
        top_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.search_input = _line_edit(
            "gallery_square_search_input", object_name="squareSearchInput",
            placeholder=t_gallery("gallery_search_placeholder"), clear_btn=True,
            on_changed=lambda _t: self._search_debounce_timer.start(), on_return=self._apply_search_query,
        )
        self.sort_combo = QComboBox()
        _set_cid(self.sort_combo, "gallery_sort_combo")
        for key in ("latest", "popular", "recommended"):
            self.sort_combo.addItem(t_gallery(f"gallery_sort_{key}"), key)
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        self.square_refresh_btn = _btn(t_gallery("gallery_btn_refresh"), self.refresh_square, cid="gallery_square_refresh", pointer=True)
        top_row.addWidget(self.search_input, 1)
        top_row.addWidget(self.sort_combo)
        top_row.addWidget(self.square_refresh_btn)
        layout.addLayout(top_row)

        chip_scroll, _chip_host, self._chip_row = _scroll_panel(QHBoxLayout, margins=(0, 2, 0, 2), spacing=SPACE["sm"])
        chip_scroll.setFixedHeight(42)
        chip_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        chip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tag_chips: dict[str | None, QPushButton] = {}
        self._rebuild_tag_chips()
        layout.addWidget(chip_scroll)

        self.announcements_container = QWidget()
        _set_cid(self.announcements_container, "gallery_square_announcements")
        self._announcements_layout = make_vbox(self.announcements_container, margins=0, spacing=SPACE["xs"])
        self.announcements_container.setVisible(False)
        layout.addWidget(self.announcements_container)
        self._rebuild_announcements()

        self.square_scroll, self._square_grid_host, self._square_grid = _scroll_panel(
            QGridLayout, host_cid="gallery_square_grid", margins=(0, SPACE["xs"], SPACE["xs"], SPACE["md"])
        )
        self._square_grid.setHorizontalSpacing(SPACE["md"])
        self._square_grid.setVerticalSpacing(SPACE["md"])
        for col in range(3):
            self._square_grid.setColumnStretch(col, 1)
        layout.addWidget(self.square_scroll, 1)
        self.load_more_btn = _btn(t_gallery("gallery_load_more"), self.load_more_square, cid="gallery_square_load_more", pointer=True, visible=False)
        layout.addWidget(self.load_more_btn)
        return tab

    def _rebuild_tag_chips(self) -> bool:
        if not hasattr(self, "_chip_row"):
            return False
        prev_tag = self._active_tag
        _clear_layout(self._chip_row)
        self.tag_chips.clear()
        cfg, lang = self._get_config(), current_ui_language()
        raw_catalog = _get(cfg, "interest_catalog", None)
        catalog_map = dict(_build_catalog_specs(raw_catalog, lang, translate_tag, "gallery_tag_")) if isinstance(raw_catalog, Sequence) and not isinstance(raw_catalog, (str, bytes)) else {}
        raw_tags = _get(cfg, "ai_tag_keys", None)
        tag_specs: list[tuple[str, str]] = []
        if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes)) and len(raw_tags) > 0:
            for key, default_lbl in _build_catalog_specs(raw_tags, lang, translate_tag, "gallery_tag_"):
                tag_specs.append((key, catalog_map.get(key, default_lbl)))
        elif catalog_map:
            tag_specs = list(catalog_map.items())
        else:
            tag_specs = [(k, translate_tag(k)) for k in AI_TAG_KEYS]

        if self._active_tag is not None and self._active_tag not in {k for k, _ in tag_specs}:
            self._active_tag = None

        specs: list[tuple[str | None, str, str]] = [(None, t_gallery("gallery_filter_all"), "gallery_tag_chip_all")]
        specs.extend((tk, label, f"gallery_tag_chip_{tk}") for tk, label in tag_specs)
        for tk, label, cid in specs:
            btn = _btn(label, lambda _=False, k=tk: self.select_tag_filter(k), cid=cid, checkable=True, checked=self._active_tag == tk, pointer=True, props={"chip": True})
            self._chip_row.addWidget(btn)
            self.tag_chips[tk] = btn
        self._chip_row.addStretch()
        return prev_tag is not None and self._active_tag is None

    def _rebuild_announcements(self) -> None:
        if not hasattr(self, "_announcements_layout"):
            return
        _clear_layout(self._announcements_layout)
        raw_anns = _get(self._get_config(), "announcements", None)
        if not isinstance(raw_anns, Sequence) or isinstance(raw_anns, (str, bytes)):
            self.announcements_container.setVisible(False)
            return
        lang, shown = current_ui_language(), 0
        for idx, ann in enumerate(raw_anns):
            ann_id, title_txt, body_txt, link_url = _resolve_announcement_parts(ann, lang)
            if not title_txt and not body_txt:
                continue
            cid_suffix = ann_id or str(idx)
            banner, b_row = make_card("announcementBanner", QHBoxLayout, margins=(SPACE["sm"], SPACE["xs"] + 2, SPACE["sm"], SPACE["xs"] + 2), spacing=SPACE["sm"])
            _set_cid(banner, f"gallery_announcement_{cid_suffix}", object_name="announcementBanner")
            text_col = make_vbox(margins=0, spacing=2)
            if title_txt:
                text_col.addWidget(_lbl(title_txt, object_name="announcementTitle", word_wrap=True))
            if body_txt:
                text_col.addWidget(_lbl(body_txt, object_name="announcementBody", word_wrap=True))
            b_row.addLayout(text_col, 1)
            if _is_safe_https_url(link_url) and (target_url := link_url.strip()):
                b_row.addWidget(_btn(t_gallery("gallery_btn_open"), lambda _=False, target=target_url: QDesktopServices.openUrl(QUrl(target)), cid=f"gallery_announcement_link_{cid_suffix}", flat=True, pointer=True))
            self._announcements_layout.addWidget(banner)
            shown += 1
        self.announcements_container.setVisible(shown > 0)

    def _apply_search_query(self) -> None:
        self._search_debounce_timer.stop()
        query = self.search_input.text().strip() if hasattr(self, "search_input") else ""
        if query == self._active_search:
            return
        self._active_search = query
        if self._client is not None and hasattr(self._client, "get_feed"):
            self.refresh_square()
        else:
            self._render_square_grid()

    def _matches_search(self, work: Any) -> bool:
        q = self._active_search.casefold()
        if not q:
            return True
        title = _work_title(work).casefold()
        if _is_ad_work(work):
            return q in title
        _, author_name, _ = _work_author(work)
        tags_text = " ".join(f"{tk} {translate_tag(tk)}" for tk in _work_tags(work)).casefold()
        return q in title or q in author_name.casefold() or q in tags_text

    def select_tag_filter(self, tag_key: str | None) -> None:
        self._active_tag = tag_key
        for key, btn in self.tag_chips.items():
            btn.setChecked(key == tag_key)
        self.refresh_square()

    def _on_sort_changed(self, _index: int) -> None:
        self._active_sort = str(self.sort_combo.currentData() or "latest")
        self.refresh_square()

    def _call_get_feed(self, *, cursor: str | None = None) -> Any:
        fn = self._client.get_feed
        kwargs: dict[str, Any] = {"tag": self._active_tag, "sort": self._active_sort, "source": "square"}
        if cursor is not None:
            kwargs["cursor"] = cursor
        if self._active_search:
            kwargs.update(_accepted_kwargs(fn, {"q": self._active_search}))
        return fn(**kwargs)

    def _apply_feed_page(self, gen: int, resp: Any, *, append: bool) -> None:
        if gen != self._square_feed_generation:
            return
        next_cur = _get(resp, "next_cursor", None) if isinstance(resp, Mapping) else None
        self._square_next_cursor = str(next_cur) if next_cur else None
        incoming = _parse_items(resp)
        if not append or not self._square_works:
            if is_qobject_alive(self.load_more_btn):
                self.load_more_btn.setEnabled(True)
            self.set_square_works(incoming)
            return
        visible_before = sum(1 for w in self._square_works if self._matches_search(w))
        added = _append_unique_works(self._square_works, incoming)
        matching_added = [w for w in added if self._matches_search(w)]
        if visible_before == 0 and matching_added:
            _clear_layout(self._square_grid)
        for offset, work in enumerate(matching_added):
            idx = visible_before + offset
            self._square_grid.addWidget(self._build_work_card(work), idx // 3, idx % 3, Qt.AlignmentFlag.AlignTop)
        self.load_more_btn.setVisible(bool(self._square_next_cursor))

    def refresh_square(self) -> None:
        self._square_feed_generation += 1
        gen = self._square_feed_generation
        if self._client is None or not hasattr(self._client, "get_feed"):
            self.set_square_works(self._square_works)
            return
        self._square_next_cursor = None
        if is_qobject_alive(self.load_more_btn):
            self.load_more_btn.setEnabled(False)
            self.load_more_btn.setVisible(False)

        def _on_err(_exc: Exception) -> None:
            if gen == self._square_feed_generation:
                self._square_next_cursor = None
                if is_qobject_alive(self.load_more_btn):
                    self.load_more_btn.setEnabled(True)
                self.set_square_works([])

        self._runner.submit(self._call_get_feed, key="square_feed", on_success=lambda r: self._apply_feed_page(gen, r, append=False), on_error=_on_err)

    def load_more_square(self) -> None:
        """Fetch next page using ``next_cursor`` off-thread and append works."""
        cursor = self._square_next_cursor
        if not cursor or self._client is None or not hasattr(self._client, "get_feed"):
            return
        gen = self._square_feed_generation
        self.load_more_btn.setEnabled(False)
        self._runner.submit(
            lambda: self._call_get_feed(cursor=cursor), key="square_feed_more",
            on_success=lambda r: self._apply_feed_page(gen, r, append=True),
            on_finally=lambda: self.load_more_btn.setEnabled(True) if (gen == self._square_feed_generation and is_qobject_alive(self.load_more_btn)) else None,
        )

    def set_square_works(self, works: Sequence[Any]) -> None:
        self._square_works = list(works)
        self._render_square_grid()

    def _render_square_grid(self) -> None:
        _clear_layout(self._square_grid)
        self.load_more_btn.setVisible(bool(self._square_next_cursor))
        visible = [w for w in self._square_works if self._matches_search(w)]
        if not visible:
            self._square_grid.addWidget(_lbl(t_gallery("gallery_empty_square"), object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter), 0, 0, 1, 3)
            return
        for idx, work in enumerate(visible):
            self._square_grid.addWidget(self._build_work_card(work), idx // 3, idx % 3, Qt.AlignmentFlag.AlignTop)

    def _open_ad_target(self, work: Any) -> bool:
        target_url = str(_get(work, "target_url", "") or "").strip()
        return bool(QDesktopServices.openUrl(QUrl(target_url))) if _is_safe_https_url(target_url) else False

    def _build_work_card(self, work: Any) -> QFrame:
        wid, is_ad = _work_id(work), _is_ad_work(work)
        card, lay = make_card("discoveryCard", QVBoxLayout, margins=(0, 0, 0, SPACE["sm"]), spacing=SPACE["xs"])
        _set_cid(card, f"gallery_work_card_{wid}", object_name="discoveryCard")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        w_px, h_px = int(_get(work, "width", 0) or 0), int(_get(work, "height", 0) or 0)
        thumb_btn = _RoundedCoverButton(
            _work_title(work), theme=self._theme, aspect_ratio=(w_px / float(h_px)) if (w_px > 0 and h_px > 0) else None,
            source_badge="ad" if is_ad else _get(work, "source_badge", None),
            openfocus_badge=False if is_ad else bool(_get(work, "openfocus_badge", False)),
        )
        _set_cid(thumb_btn, f"gallery_work_thumb_{wid}")
        on_open = (lambda _=False, w=work: self._open_ad_target(w)) if is_ad else (lambda _=False, w=work: self.open_work_detail(w))
        thumb_btn.clicked.connect(on_open)
        lay.addWidget(thumb_btn)
        self._media_loader.load_for_work(work, size=QSize(340, 340), on_ready=lambda pix, b=thumb_btn: b.set_cover_pixmap(pix) if is_qobject_alive(b) else None)

        body = make_vbox(margins=(SPACE["sm"] + 2, SPACE["xs"], SPACE["sm"] + 2, 0), spacing=6)
        title_lbl = _lbl(_work_title(work), object_name="cardTitleLabel", word_wrap=True)
        title_lbl.setMaximumHeight(42)
        title_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        title_lbl.mousePressEvent = lambda _ev, fn=on_open: fn()
        body.addWidget(title_lbl)

        footer = make_hbox(margins=0, spacing=6)
        if is_ad:
            ad_badge = _lbl(t_gallery("gallery_ad_badge"), cid=f"gallery_work_ad_badge_{wid}", object_name="badgeAd")
            ad_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            footer.addWidget(ad_badge)
            footer.addStretch(1)
            body.addLayout(footer)
            lay.addLayout(body)
            return card

        author_id, author_name, _ = _work_author(work)
        footer.addWidget(_AuthorAvatarDot(author_name, theme=self._theme))
        author_btn = _btn(author_name, lambda _=False, aid=author_id, aname=author_name: self.open_author_showcase(aid, aname), flat=True, pointer=True, props={"cardAuthor": True})
        author_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        footer.addWidget(author_btn, 1)

        state = [_work_liked(work), int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0)]
        like_btn = _btn("", cid=f"gallery_work_like_{wid}", pointer=True, props={"likeChip": True})
        like_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        def _paint_like() -> None:
            like_btn.setText(f"{'♥' if state[0] else '♡'} {state[1]}")
            like_btn.setProperty("liked", state[0])
            like_btn.style().unpolish(like_btn)
            like_btn.style().polish(like_btn)

        def _toggle_card_like() -> None:
            prev_liked, prev_cnt = state[0], state[1]
            next_liked = not prev_liked
            state[0], state[1] = next_liked, max(0, prev_cnt + (1 if next_liked else -1))
            if isinstance(work, dict):
                work["viewer_liked"], work["likes_count"] = next_liked, state[1]
            _paint_like()
            if self._client is None:
                return

            def _rollback(_exc: Exception) -> None:
                state[0], state[1] = prev_liked, prev_cnt
                if isinstance(work, dict):
                    work["viewer_liked"], work["likes_count"] = prev_liked, prev_cnt
                if is_qobject_alive(like_btn):
                    _paint_like()

            _submit_action_toggle(self._runner, self._client, wid, next_liked, true_method="like_work", false_method="unlike_work", key=f"card_like_{wid}", on_rollback=_rollback)

        _paint_like()
        like_btn.clicked.connect(_toggle_card_like)
        footer.addWidget(like_btn)
        body.addLayout(footer)
        lay.addLayout(body)
        return card

    def set_danmaku_translation_mode(self, mode: str) -> None:
        self._danmaku_translation_mode = mode
        for dialog in self.findChildren(WorkDetailDialog):
            if dialog.isVisible():
                dialog.set_danmaku_translation_mode(mode)

    def open_work_detail(self, work: Any) -> WorkDetailDialog | None:
        if _is_ad_work(work):
            self._open_ad_target(work)
            return None
        dlg = WorkDetailDialog(
            work, client=self._client, state_store=self._state_store, media_fetcher=self._media_fetcher,
            current_user_id=self._current_user_id(), points_balance=self._current_points_balance(),
            boost_packages=self._get_boost_packages(), boost_enabled=self._is_boost_enabled(),
            parent=self, theme=self._theme, translation_mode=self._danmaku_translation_mode,
        )
        dlg.author_clicked.connect(self.open_author_showcase)
        dlg.download_requested.connect(self.download_work_requested.emit)
        dlg.account_center_requested.connect(self.account_center_requested.emit)
        dlg.work_boosted.connect(self._on_work_boosted_from_dialog)
        dlg.show()
        return dlg

    def open_work_by_id(self, work_id: str) -> WorkDetailDialog | None:
        """Open work detail by ID (fetches off-thread if not yet loaded locally)."""
        if str(work_id or "").startswith("ad_"):
            for work in self._square_works:
                if _work_id(work) == work_id:
                    self._open_ad_target(work)
                    break
            return None
        for collection in (self._square_works, self._leaderboard_works, self._my_works):
            for work in collection:
                if _work_id(work) == work_id:
                    return self.open_work_detail(work)
        if self._client is not None and hasattr(self._client, "get_work"):
            self._runner.submit(
                lambda: self._client.get_work(work_id), key="open_work_by_id",
                on_success=lambda r: self.open_work_detail(_get(r, "work", r) if isinstance(r, Mapping) else r) if r is not None else None,
            )
        return None

    def open_author_showcase(
        self, author_id: str, author_name: str = "", *, initial_data: Mapping[str, Any] | None = None,
    ) -> AuthorShowcaseDialog:
        dlg = AuthorShowcaseDialog(
            author_id, author_name=author_name, client=self._client, media_fetcher=self._media_fetcher,
            initial_data=initial_data, current_user_id=self._current_user_id(), parent=self, theme=self._theme,
        )
        dlg.work_selected.connect(self.open_work_detail)
        dlg.show()
        return dlg

    def _build_leaderboard_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_leaderboard", object_name="galleryTabLeaderboard")
        layout = make_vbox(tab, margins=SPACE["sm"], spacing=SPACE["sm"])
        layout.addWidget(_lbl(t_gallery("gallery_leaderboard_title"), text_role="heading"))
        period_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.period_buttons: dict[str, QPushButton] = {}
        for period in LEADERBOARD_PERIOD_KEYS:
            btn = _btn(translate_period(period), lambda _=False, p=period: self.select_leaderboard_period(p), cid=f"gallery_lb_period_{period}", checkable=True, checked=period == self._active_period, props={"chip": True})
            period_row.addWidget(btn)
            self.period_buttons[period] = btn
        period_row.addStretch()
        layout.addLayout(period_row)
        self.lb_reward_banner = _lbl(self._leaderboard_reward_text(self._active_period), cid="gallery_lb_reward_banner", object_name="mutedLabel", word_wrap=True)
        layout.addWidget(self.lb_reward_banner)
        self.leaderboard_list = QListWidget()
        _set_cid(self.leaderboard_list, "gallery_leaderboard_list")
        self.leaderboard_list.itemDoubleClicked.connect(self._on_lb_item_activated)
        layout.addWidget(self.leaderboard_list, 1)
        return tab

    def _leaderboard_reward_text(self, period: str) -> str:
        hint = t_gallery("gallery_leaderboard_rewards_hint")
        rewards = _get(self._get_config(), "leaderboard_rewards", None)
        if not isinstance(rewards, Mapping):
            return hint
        tier = next((rewards[k] for k in _PERIOD_REWARD_KEYS.get(period, (period,)) if k in rewards), None)
        if tier is None:
            return hint
        is_num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        nums: list[int] = []
        if isinstance(tier, Sequence) and not isinstance(tier, (str, bytes)):
            nums = [int(x) for x in tier if is_num(x)]
        elif isinstance(tier, Mapping):
            f, s, t = tier.get("first", tier.get("champion", 0)), tier.get("second"), tier.get("third")
            nums = [int(x) for x in (f, s, t) if is_num(x)] if all(is_num(x) for x in (f, s, t)) else ([int(f)] if is_num(f) else [])
        elif is_num(tier):
            nums = [int(tier)]
        detail = ""
        if len(nums) >= 3 and any(n > 0 for n in nums[:3]):
            detail = t_gallery("gallery_leaderboard_podium_rewards", first=nums[0], second=nums[1], third=nums[2])
        elif nums and nums[0] > 0:
            detail = t_gallery("gallery_leaderboard_champion_reward", points=nums[0])
        return f"{hint} ({detail})" if detail else hint

    def select_leaderboard_period(self, period: str) -> None:
        if period not in LEADERBOARD_PERIOD_KEYS:
            return
        self._active_period = period
        for p, btn in self.period_buttons.items():
            btn.setChecked(p == period)
        self.lb_reward_banner.setText(self._leaderboard_reward_text(period))
        self.refresh_leaderboard()

    def refresh_leaderboard(self) -> None:
        if self._client is None or not hasattr(self._client, "get_leaderboard"):
            self.set_leaderboard_works(self._leaderboard_works)
            return
        period = self._active_period
        self._runner.submit(lambda: _parse_items(self._client.get_leaderboard(period=period)), key="leaderboard", on_success=self.set_leaderboard_works, on_error=lambda _exc: self.set_leaderboard_works([]))

    def set_leaderboard_works(self, works: Sequence[Any]) -> None:
        self._leaderboard_works = list(works)
        self.leaderboard_list.clear()
        if not self._leaderboard_works:
            placeholder = QListWidgetItem(t_gallery("gallery_leaderboard_empty"))
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self.leaderboard_list.addItem(placeholder)
            return
        medals = {1: "🥇", 2: "🥈", 3: "🥉"}
        for idx, work in enumerate(self._leaderboard_works, start=1):
            rank = int(_get(work, "rank", idx) or idx)
            _aid, author, _ = _work_author(work)
            likes = int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0)
            item = QListWidgetItem(f"{medals.get(rank, '')} {t_gallery('gallery_leaderboard_rank', rank=rank)}  {_work_title(work)} — {author}  ({t_gallery('gallery_leaderboard_likes', count=likes)})".strip())
            item.setData(Qt.ItemDataRole.UserRole, work)
            self.leaderboard_list.addItem(item)

    def _on_lb_item_activated(self, item: QListWidgetItem) -> None:
        work = item.data(Qt.ItemDataRole.UserRole)
        if work is not None:
            self.open_work_detail(work)

    def _build_my_showcase_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_my_showcase", object_name="galleryTabMyShowcase")
        layout = make_vbox(tab, margins=SPACE["sm"], spacing=SPACE["sm"])
        top = make_hbox(margins=0, spacing=SPACE["sm"])
        self.my_showcase_status = _lbl("", object_name="mutedLabel")
        top.addWidget(self.my_showcase_status, 1)
        top.addWidget(_btn(t_gallery("gallery_btn_refresh"), self.refresh_my_showcase, cid="gallery_my_showcase_refresh"))
        layout.addLayout(top)
        self.my_showcase_scroll, self._my_showcase_host, self._my_showcase_layout = _scroll_panel(QVBoxLayout, host_cid="gallery_my_showcase_list", spacing=SPACE["sm"])
        layout.addWidget(self.my_showcase_scroll, 1)
        return tab

    def refresh_my_showcase(self) -> None:
        if self._client is None or not hasattr(self._client, "get_my_works"):
            self.set_my_works(self._my_works)
            return
        self._runner.submit(lambda: _parse_items(self._client.get_my_works()), key="my_showcase", on_success=self.set_my_works, on_error=lambda _exc: self.set_my_works([]))

    def set_my_works(self, works: Sequence[Any]) -> None:
        self._my_works = list(works)
        self._my_work_checkboxes.clear()
        self._my_work_boost_buttons.clear()
        _clear_layout(self._my_showcase_layout)
        if not self._my_works:
            self._my_showcase_layout.addWidget(_lbl(t_gallery("gallery_my_works_empty"), object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter))
            self._my_showcase_layout.addStretch()
            return
        for work in self._my_works:
            wid = _work_id(work)
            row_card, row = make_card("galleryCard", QHBoxLayout, margins=SPACE["sm"], spacing=SPACE["sm"])
            row.addWidget(_bind_thumb_slot(self._media_loader, work, QSize(56, 56)))
            info = make_vbox(margins=0, spacing=2)
            info.addWidget(_lbl(_work_title(work), text_role="bold"))
            info.addWidget(_lbl(t_gallery(
                "gallery_my_works_stats",
                likes=int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0),
                comments=int(_get(work, "comments_count", 0) or _get(work, "comment_count", 0) or 0),
                downloads=int(_get(work, "downloads_count", 0) or _get(work, "download_count", 0) or 0),
            ), object_name="mutedLabel"))
            rem_views = int(_get(work, "showcase_impressions_remaining", 0) or 0)
            if rem_views > 0:
                boost_badge = _lbl(t_gallery("gallery_boost_remaining", count=rem_views), cid=f"gallery_my_work_boost_badge_{wid}", object_name="badgeOpenFocus")
                boost_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                info.addWidget(boost_badge)
            row.addLayout(info, 1)

            allow_cb = _check_box("gallery_publish_allow_download", f"gallery_my_work_allow_dl_{wid}", bool(_get(work, "allow_download", True)), lambda checked, w_id=wid: self._on_toggle_my_work_download(w_id, checked))
            self._my_work_checkboxes[wid] = allow_cb
            row.addWidget(allow_cb)
            boost_btn = _btn(t_gallery("gallery_boost_btn"), lambda _=False, w=work: self.open_boost_dialog(w), cid=f"gallery_my_work_boost_{wid}", primary=True, pointer=True, visible=self._is_boost_enabled())
            self._my_work_boost_buttons[wid] = boost_btn
            row.addWidget(boost_btn)
            row.addWidget(_btn(t_gallery("gallery_my_works_delete"), lambda _=False, w=work: self._confirm_delete_my_work(w), cid=f"gallery_my_work_delete_{wid}"))
            self._my_showcase_layout.addWidget(row_card)
        self._my_showcase_layout.addStretch()

    def open_boost_dialog(self, work: Any) -> BoostWorkDialog | None:
        """Open the optional Fusion-Showcase Exposure Boost dialog for a published work."""
        if not self._is_boost_enabled():
            return None
        return _open_boost_dialog_for(
            self, work, client=self._client, state_store=self._state_store, packages=self._get_boost_packages(),
            points_balance=self._current_points_balance(), theme=self._theme,
            on_account=self.account_center_requested.emit, on_boosted=self._on_work_boosted_from_dialog,
        )

    def _on_work_boosted_from_dialog(self, work_id: str, new_remaining: int, new_balance: Any) -> None:
        if new_balance is not None and isinstance(self._cached_profile, dict):
            self._cached_profile["points_balance"] = int(new_balance)
        changed = False
        for work in self._my_works:
            if _work_id(work) == work_id:
                if isinstance(work, dict):
                    work["showcase_impressions_remaining"] = new_remaining
                changed = True
        if changed:
            self.set_my_works(self._my_works)
        self.my_showcase_status.setText(t_gallery("gallery_boost_remaining", count=new_remaining))
        self._refresh_points_summary()

    def _on_toggle_my_work_download(self, work_id: str, allow_download: bool) -> None:
        prev_state = next((bool(_get(w, "allow_download", not allow_download)) for w in self._my_works if _work_id(w) == work_id), not allow_download)

        def _commit_local(val: bool) -> None:
            for work in self._my_works:
                if _work_id(work) == work_id:
                    if isinstance(work, dict):
                        work["allow_download"] = val
                    elif hasattr(work, "allow_download"):
                        try:
                            setattr(work, "allow_download", val)
                        except Exception:
                            _logger.debug("allow_download attribute set failed", exc_info=True)

        def _rollback(exc: Exception) -> None:
            cb = self._my_work_checkboxes.get(work_id)
            if is_qobject_alive(cb):
                with block_signals(cb):
                    cb.setChecked(prev_state)
            _commit_local(prev_state)
            self.my_showcase_status.setText(translate_error(_error_code_from_exc(exc)))

        if self._client is None or not hasattr(self._client, "update_work"):
            _commit_local(allow_download)
            return
        self._runner.submit(
            lambda: self._client.update_work(work_id, allow_download=allow_download),
            key=f"update_work_{work_id}", on_success=lambda _res: _commit_local(allow_download), on_error=_rollback,
        )

    def _confirm_delete_my_work(self, work: Any, *, skip_confirm: bool = False) -> bool:
        wid, title = _work_id(work), _work_title(work)
        if not skip_confirm and not ask_confirmation(
            self, t_gallery("gallery_my_works_delete_confirm_title"),
            t_gallery("gallery_my_works_delete_confirm_body", title=title), cancel=QMessageBox.StandardButton.No,
        ):
            return False

        def _remove_local() -> None:
            self._my_works = [w for w in self._my_works if _work_id(w) != wid]
            self.set_my_works(self._my_works)
            self.my_showcase_status.setText(t_gallery("gallery_my_works_deleted"))

        if self._client is None or not hasattr(self._client, "delete_work"):
            _remove_local()
            return True
        self._runner.submit(
            lambda: self._client.delete_work(wid), key=f"delete_work_{wid}",
            on_success=lambda _res: _remove_local(),
            on_error=lambda exc: self.my_showcase_status.setText(translate_error(_error_code_from_exc(exc))),
        )
        return True
