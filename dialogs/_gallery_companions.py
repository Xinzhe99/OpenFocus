"""Companion community dialogs: Agreement, Report, Upload Prompt, Honor Card, Author Showcase, and Boost."""
from __future__ import annotations

import threading
from typing import Any, Callable, Mapping, Sequence

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from core.gallery_state import BoostPackage
from dialogs._gallery_common import (
    _GalleryBaseDialog, _append_unique_works, _btn, _build_boost_tier_buttons, _build_catalog_specs,
    _clear_layout, _error_code_from_exc, _error_details_from_exc, _get, _lbl,
    _normalize_boost_packages, _scroll_panel, _set_cid, _work_id, _work_title,
)
from dialogs._gallery_media import _image_from_any, _pixmap_from_any
from dialogs._gallery_workers import (
    _BoundedMediaLoader, _DialogTaskRunner, _bind_thumb_slot, _submit_action_toggle,
)
from locales.gallery_i18n import (
    REPORT_REASON_KEYS, current_ui_language, t_gallery, translate_badge, translate_error,
    translate_period, translate_report_reason,
)
from ui._qt_builders import button_bar, make_card, make_hbox, make_vbox
from ui.frame_pixels import is_qobject_alive, safe_disconnect
from utils.design_tokens import SPACE
from utils.logging_setup import get_logger

_logger = get_logger(__name__)


class GalleryAgreementDialog(_GalleryBaseDialog):
    """Concise Gallery User Agreement viewer dialog."""

    def __init__(self, parent: QWidget | None = None, *, theme: str = "dark"):
        super().__init__(parent)
        self._init_shell("gallery_agreement_dialog", "galleryAgreementDialog", t_gallery("gallery_agreement_title"), theme, size=(520, 340))
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        root.addWidget(_lbl(t_gallery("gallery_agreement_title"), text_role="heading"))
        body = QPlainTextEdit()
        _set_cid(body, "gallery_agreement_text")
        body.setReadOnly(True)
        body.setPlainText(t_gallery("gallery_agreement_body"))
        root.addWidget(body, 1)
        row, _ = button_bar([(t_gallery("gallery_btn_close"), self.accept, {"control_id": "btn_gallery_agreement_close", "object_name": "btn_gallery_agreement_close"})])
        root.addLayout(row)


class ReportContentDialog(_GalleryBaseDialog):
    """Structured content report dialog using canonical English reason keys."""

    def __init__(self, parent: QWidget | None = None, *, theme: str = "dark", report_reasons: Sequence[Any] | None = None):
        super().__init__(parent)
        self._init_shell("gallery_report_dialog", "galleryReportDialog", t_gallery("gallery_report_dialog_title"), theme, size=(420, 260))
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        root.addWidget(QLabel(t_gallery("gallery_report_reason_label")))
        self.reason_combo = QComboBox()
        _set_cid(self.reason_combo, "gallery_report_reason_combo")
        specs = _build_catalog_specs(
            report_reasons if report_reasons else REPORT_REASON_KEYS,
            current_ui_language(), translate_report_reason, "gallery_report_reason_",
        ) or [(k, translate_report_reason(k)) for k in REPORT_REASON_KEYS]
        for key, label in specs:
            self.reason_combo.addItem(label, key)
        root.addWidget(self.reason_combo)

        self.detail_edit = QPlainTextEdit()
        _set_cid(self.detail_edit, "gallery_report_detail_input")
        self.detail_edit.setPlaceholderText(t_gallery("gallery_report_detail_placeholder"))
        self.detail_edit.setMaximumHeight(96)
        root.addWidget(self.detail_edit)

        row, btns = button_bar([
            (t_gallery("gallery_btn_cancel"), self.reject, {"control_id": "btn_gallery_report_cancel", "object_name": "btn_gallery_report_cancel"}),
            (t_gallery("gallery_report_submit"), self.accept, {"control_id": "btn_gallery_report_submit", "object_name": "btn_gallery_report_submit"}),
        ])
        btns[1].setProperty("primary", True)
        root.addLayout(row)

    @property
    def selected_reason(self) -> str:
        return str(self.reason_combo.currentData() or "other")

    @property
    def detail_text(self) -> str:
        return self.detail_edit.toPlainText().strip()


class UploadPromptDialog(_GalleryBaseDialog):
    """Lightweight post-fusion prompt offering one-click upload to Gallery."""

    upload_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None, *, preview_source: Any = None, theme: str = "dark"):
        super().__init__(parent)
        self._init_shell("upload_prompt_dialog", "uploadPromptDialog", t_gallery("gallery_upload_prompt_title"), theme, min_width=400, delete_on_close=True)
        self.wants_upload, self._runner, self._preview_source = False, _DialogTaskRunner(self, None), preview_source

        root = make_vbox(self, margins=(SPACE["lg"], SPACE["md"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])
        root.addWidget(_lbl(t_gallery("gallery_upload_prompt_title"), word_wrap=True, text_role="heading"))
        self.preview_label: QLabel | None = None
        if preview_source is not None:
            preview = _lbl(cid="upload_prompt_preview", align=Qt.AlignmentFlag.AlignCenter, visible=False)
            self.preview_label = preview
            root.addWidget(preview)
            if isinstance(preview_source, QPixmap):
                pix = _pixmap_from_any(preview_source, size=QSize(340, 200))
                if not pix.isNull():
                    preview.setPixmap(pix)
                    preview.show()
                self._preview_source = None
            else:
                src_ref = preview_source

                def _apply_preview(img: Any) -> None:
                    self._preview_source = None
                    if isinstance(img, QImage) and not img.isNull() and is_qobject_alive(preview):
                        preview.setPixmap(QPixmap.fromImage(img))
                        preview.show()

                self._runner.submit(
                    lambda: _image_from_any(src_ref, size=QSize(340, 200)), key="upload_prompt_preview",
                    on_success=_apply_preview, on_error=lambda _exc: setattr(self, "_preview_source", None),
                )

        root.addWidget(_lbl(t_gallery("gallery_upload_prompt_body"), object_name="mutedLabel", word_wrap=True))
        self.dismiss_btn = _btn(t_gallery("gallery_upload_prompt_dismiss"), self.reject, cid="btn_upload_prompt_dismiss", auto_default=None)
        self.upload_btn = _btn(t_gallery("gallery_upload_prompt_upload"), self._on_upload_clicked, cid="btn_upload_prompt_accept", primary=True, auto_default=None)
        btns = make_hbox(margins=0, spacing=SPACE["sm"])
        btns.addStretch()
        btns.addWidget(self.dismiss_btn)
        btns.addWidget(self.upload_btn)
        root.addLayout(btns)

    def _on_shutdown(self) -> None:
        self._preview_source = None

    def _on_upload_clicked(self) -> None:
        self.wants_upload = True
        self.upload_requested.emit()
        self.accept()


class HonorCardDialog(_GalleryBaseDialog):
    """Champion celebration card for leaderboard winners; acknowledges on close."""

    acknowledged = pyqtSignal(str)

    def __init__(
        self, card: Any, *, on_acknowledge: Callable[[str], Any] | None = None, client: Any = None,
        media_fetcher: Callable[[str], bytes] | None = None, parent: QWidget | None = None, theme: str = "dark",
    ):
        super().__init__(parent)
        self._init_shell("honor_card_dialog", "honorCardDialog", t_gallery("gallery_honor_card_title"), theme, min_width=420)
        self.card, self.card_id = card, str(_get(card, "card_id", "") or _get(card, "id", ""))
        self._on_acknowledge, self._client, self._acked = on_acknowledge, client, False
        self._media_loader = _BoundedMediaLoader(self, fetcher=media_fetcher)

        author = str(_get(card, "author_nickname", "") or _get(card, "nickname", "") or "") or t_gallery("gallery_author_label")
        period_raw = str(_get(card, "period", "7d") or "7d")
        period_label = translate_period(period_raw) or period_raw
        rank = int(_get(card, "rank", 1) or 1)
        points = int(_get(card, "points_awarded", 0) or _get(card, "reward_points", 0) or _get(card, "points", 0) or 0)
        work_title = str(_get(card, "work_title", "") or "").strip()

        root = make_vbox(self, margins=(SPACE["lg"], SPACE["lg"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])
        frame, card_layout = make_card("honorCardFrame", margins=SPACE["lg"], spacing=SPACE["sm"])
        card_layout.addWidget(_lbl("🏆", align=Qt.AlignmentFlag.AlignCenter, text_role="trophy"))
        self.thumb_label = _bind_thumb_slot(self._media_loader, card, QSize(260, 140))
        card_layout.addWidget(self.thumb_label)
        self.congrats_label = _lbl(t_gallery("gallery_honor_card_congrats", author=author), cid="honor_card_congrats_label", align=Qt.AlignmentFlag.AlignCenter, word_wrap=True, text_role="honorHeading")
        self.rank_label = _lbl(t_gallery("gallery_honor_card_period_rank", rank=rank, period=period_label), cid="honor_card_rank_label", align=Qt.AlignmentFlag.AlignCenter, word_wrap=True)
        card_layout.addWidget(self.congrats_label)
        card_layout.addWidget(self.rank_label)
        if work_title:
            card_layout.addWidget(_lbl(f"“{work_title}”", object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter))
        self.reward_label: QLabel | None = None
        if points > 0:
            self.reward_label = _lbl(t_gallery("gallery_honor_card_reward_points", points=points), cid="honor_card_reward_label", object_name="badgeOpenFocus", align=Qt.AlignmentFlag.AlignCenter)
            card_layout.addWidget(self.reward_label)
        root.addWidget(frame)

        btn_row = make_hbox(margins=0, spacing=SPACE["sm"])
        btn_row.addStretch()
        self.close_btn = _btn(t_gallery("gallery_honor_card_close"), self.accept, cid="btn_honor_card_close", primary=True, auto_default=None)
        btn_row.addWidget(self.close_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

    def _acknowledge_once(self) -> None:
        if self._acked:
            return
        self._acked = True
        if self._on_acknowledge is not None:
            try:
                self._on_acknowledge(self.card_id)
            except Exception as err:
                _logger.debug("Honor card acknowledge callback failed: %s", err)
        elif self._client is not None and hasattr(self._client, "ack_honor_card") and self.card_id:
            client, card_id = self._client, self.card_id
            threading.Thread(target=lambda: client.ack_honor_card(card_id) if hasattr(client, "ack_honor_card") else None, daemon=True).start()
        self.acknowledged.emit(self.card_id)

    def _on_shutdown(self) -> None:
        self._acknowledge_once()


class AuthorShowcaseDialog(_GalleryBaseDialog):
    """Displays another creator's showcase or a clean privacy-restricted empty state."""

    follow_changed = pyqtSignal(str, bool)
    work_selected = pyqtSignal(object)

    def __init__(
        self, author_id: str, *, author_name: str = "", client: Any = None,
        media_fetcher: Callable[[str], bytes] | None = None, initial_data: Mapping[str, Any] | None = None,
        current_user_id: str = "", parent: QWidget | None = None, theme: str = "dark",
    ):
        super().__init__(parent)
        self.author_id = str(author_id)
        self.author_name = author_name or t_gallery("gallery_author_label")
        self._client, self._current_user_id = client, str(current_user_id or "")
        self._viewer_following, self._privacy_restricted = False, False
        self._works: list[Any] = []
        self._next_cursor: str | None = None
        self._runner, self._media_loader = _DialogTaskRunner(self, client), _BoundedMediaLoader(self, fetcher=media_fetcher)

        self._init_shell("author_showcase_dialog", "authorShowcaseDialog", t_gallery("gallery_author_showcase_title", author=self.author_name), theme, size=(680, 520), delete_on_close=True)
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        header_frame, header_row = make_card("galleryCard", QHBoxLayout, margins=(SPACE["md"], SPACE["sm"], SPACE["md"], SPACE["sm"]), spacing=SPACE["sm"])
        info_col = make_vbox(margins=0, spacing=2)
        self.name_label = _lbl(self.author_name, cid="author_name_label", text_role="heading")
        self.badges_label = _lbl("", object_name="mutedLabel", word_wrap=True)
        info_col.addWidget(self.name_label)
        info_col.addWidget(self.badges_label)
        header_row.addLayout(info_col, 1)
        self.follow_btn = _btn(t_gallery("gallery_author_follow"), self._toggle_follow, cid="author_follow_btn", primary=True, visible=not (self._current_user_id and self._current_user_id == self.author_id))
        header_row.addWidget(self.follow_btn)
        root.addWidget(header_frame)

        self.privacy_empty_label = _lbl(t_gallery("gallery_author_privacy_restricted"), cid="author_privacy_empty_state", object_name="authorPrivacyEmptyState", align=Qt.AlignmentFlag.AlignCenter, word_wrap=True, visible=False)
        root.addWidget(self.privacy_empty_label)
        self.works_scroll, self._works_host, self._works_grid = _scroll_panel(QGridLayout, spacing=SPACE["sm"])
        root.addWidget(self.works_scroll, 1)
        self.load_more_btn = _btn(t_gallery("gallery_load_more"), self.load_more_works, cid="author_load_more_btn", visible=False)
        root.addWidget(self.load_more_btn)

        bottom = make_hbox(margins=0, spacing=SPACE["sm"])
        self.status_label = _lbl("", object_name="mutedLabel")
        bottom.addWidget(self.status_label, 1)
        bottom.addWidget(_btn(t_gallery("gallery_btn_close"), self.accept, cid="btn_author_showcase_close"))
        root.addLayout(bottom)

        if initial_data is not None:
            self.apply_payload(initial_data)
        elif self._client is not None:
            self.load_author_works()

    @property
    def is_privacy_restricted(self) -> bool:
        return self._privacy_restricted

    @property
    def is_following(self) -> bool:
        return self._viewer_following

    def load_author_works(self, *, cursor: str | None = None, append: bool = False) -> None:
        if self._client is None or not hasattr(self._client, "get_user_works"):
            return

        def _fetch() -> Any:
            if cursor is not None:
                try:
                    return self._client.get_user_works(self.author_id, cursor=cursor)
                except TypeError:
                    return self._client.get_user_works(self.author_id)
            return self._client.get_user_works(self.author_id)

        def _on_error(exc: Exception) -> None:
            if _error_code_from_exc(exc) == "privacy_restricted":
                d = _error_details_from_exc(exc)
                self.apply_payload({"privacy_restricted": True, "profile": d.get("profile") or {}, "viewer_following": d.get("viewer_following", False), "items": []})
            elif not append:
                self.apply_payload({"items": []})

        self._runner.submit(_fetch, key="author_works", on_success=lambda p: self.apply_payload(p, append=append), on_error=_on_error)

    def load_more_works(self) -> None:
        if self._next_cursor:
            self.load_author_works(cursor=self._next_cursor, append=True)

    def apply_payload(self, payload: Any, *, append: bool = False) -> None:
        profile = _get(payload, "profile", None) or {}
        nickname = str(_get(profile, "nickname", "") or _get(payload, "nickname", "") or "")
        if nickname:
            self.author_name = nickname
            self.name_label.setText(nickname)
            self.setWindowTitle(t_gallery("gallery_author_showcase_title", author=nickname))
        badges = _get(profile, "badges", None) or _get(payload, "badges", ()) or ()
        if badges or not append:
            self.badges_label.setText(" · ".join(translate_badge(str(b)) for b in badges) if badges else "")

        following = _get(payload, "viewer_following", None)
        if following is None:
            following = _get(payload, "author_followed_by_me", None)
        if following is not None:
            self._viewer_following = bool(following)
            self._update_follow_button()

        self._privacy_restricted = bool(_get(payload, "privacy_restricted", False))
        if self._privacy_restricted:
            self._works, self._next_cursor = [], None
            self.load_more_btn.setVisible(False)
            self._clear_grid()
            self.works_scroll.setVisible(False)
            self.privacy_empty_label.setText(t_gallery("gallery_author_privacy_restricted"))
            self.privacy_empty_label.setVisible(True)
            return

        self.privacy_empty_label.setVisible(False)
        self.works_scroll.setVisible(True)
        items = _get(payload, "items", None)
        new_items = list((_get(payload, "works", ()) if items is None else items) or ())
        if append:
            _append_unique_works(self._works, new_items)
        else:
            self._works = new_items
        next_cur = _get(payload, "next_cursor", None)
        self._next_cursor = str(next_cur) if next_cur else None
        self.load_more_btn.setVisible(bool(self._next_cursor))
        self._render_works()

    def _update_follow_button(self) -> None:
        self.follow_btn.setText(t_gallery("gallery_author_unfollow" if self._viewer_following else "gallery_author_follow"))
        self.follow_btn.setProperty("primary", not self._viewer_following)
        self.follow_btn.style().unpolish(self.follow_btn)
        self.follow_btn.style().polish(self.follow_btn)

    def _toggle_follow(self) -> None:
        prev, target = self._viewer_following, not self._viewer_following
        self._viewer_following = target
        self._update_follow_button()
        if self._client is None:
            self.follow_changed.emit(self.author_id, target)
            return

        def _rollback(exc: Exception) -> None:
            self._viewer_following = prev
            self._update_follow_button()
            self.status_label.setText(translate_error(_error_code_from_exc(exc)))

        _submit_action_toggle(
            self._runner, self._client, self.author_id, target, true_method="follow_user", false_method="unfollow_user",
            key="author_follow", on_success=lambda _res: self.follow_changed.emit(self.author_id, target), on_rollback=_rollback,
        )

    def _clear_grid(self) -> None:
        _clear_layout(self._works_grid)

    def _render_works(self) -> None:
        self._clear_grid()
        if not self._works:
            self._works_grid.addWidget(_lbl(t_gallery("gallery_author_works_empty"), object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter), 0, 0, 1, 2)
            return
        for idx, work in enumerate(self._works):
            card, col_lay = make_card("galleryCard", QVBoxLayout, margins=SPACE["sm"], spacing=SPACE["xs"])
            col_lay.addWidget(_bind_thumb_slot(self._media_loader, work, QSize(240, 130)))
            col_lay.addWidget(_btn(_work_title(work), lambda _=False, w=work: self.work_selected.emit(w), flat=True))
            likes = int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0)
            col_lay.addWidget(_lbl(t_gallery("gallery_leaderboard_likes", count=likes), object_name="mutedLabel"))
            self._works_grid.addWidget(card, idx // 2, idx % 2)


class BoostWorkDialog(_GalleryBaseDialog):
    """Lightweight dialog to purchase optional fusion-showcase exposure impressions."""

    boost_completed = pyqtSignal(str, int, object)
    account_center_requested = pyqtSignal()

    def __init__(
        self, work: Any, *, client: Any = None, state_store: Any = None, packages: Sequence[Any] | None = None,
        points_balance: int | None = None, parent: QWidget | None = None, theme: str = "dark",
    ):
        super().__init__(parent)
        self.work, self.work_id = work, _work_id(work)
        self._client, self._state_store, self._points_balance = client, state_store, points_balance
        self._packages = _normalize_boost_packages(packages)
        self._remaining = int(_get(work, "showcase_impressions_remaining", 0) or 0)
        self._selected_package = next((p for p in self._packages if p.recommended), self._packages[0])
        self._submitting = False
        cfg = getattr(state_store, "config", None) if state_store is not None else None
        raw_be = _get(cfg, "boost_enabled", True) if cfg is not None else True
        self._boost_enabled = bool(raw_be) if isinstance(raw_be, bool) else True
        self._runner = _DialogTaskRunner(self, client)

        self._init_shell("boost_work_dialog", "boostWorkDialog", t_gallery("gallery_boost_dialog_title"), theme, min_width=460, delete_on_close=True)
        root = make_vbox(self, margins=(SPACE["lg"], SPACE["lg"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])
        root.addWidget(_lbl(t_gallery("gallery_boost_dialog_title"), text_role="heading"))
        root.addWidget(_lbl(t_gallery("gallery_boost_dialog_subtitle", title=_work_title(work)), object_name="mutedLabel", word_wrap=True))

        meta_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.balance_label = _lbl("", cid="boost_dialog_balance_label", object_name="badgeOpenFocus")
        self.remaining_label = _lbl("", cid="boost_dialog_remaining_label", object_name="badgeSource")
        self.top_up_btn = _btn(t_gallery("gallery_hub_top_up_btn"), self.account_center_requested.emit, cid="boost_dialog_top_up_btn", flat=True, pointer=True)
        meta_row.addWidget(self.balance_label)
        meta_row.addWidget(self.remaining_label)
        meta_row.addStretch()
        meta_row.addWidget(self.top_up_btn)
        root.addLayout(meta_row)

        tiers_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.tier_buttons: dict[str, QPushButton] = {}
        _build_boost_tier_buttons(tiers_row, self._packages, self._selected_package.package_id, "gallery_boost_tier", self.select_package, self.tier_buttons)
        root.addLayout(tiers_row)

        self.insufficient_label = _lbl(t_gallery("gallery_publish_insufficient_points"), cid="boost_dialog_insufficient_label", object_name="publishCostWarn", word_wrap=True, visible=False)
        self.status_label = _lbl("", cid="boost_dialog_status_label", object_name="mutedLabel", word_wrap=True)
        root.addWidget(self.insufficient_label)
        root.addWidget(self.status_label)

        buttons = make_hbox(margins=0, spacing=SPACE["sm"])
        buttons.addStretch()
        self.cancel_btn = _btn(t_gallery("gallery_btn_cancel"), self.reject, cid="btn_boost_cancel")
        self.confirm_btn = _btn("", self._submit_boost, cid="btn_boost_confirm", primary=True)
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.confirm_btn)
        root.addLayout(buttons)

        self._refresh_ui()
        cfg_sig = getattr(self._state_store, "config_changed", None) if self._state_store is not None else None
        if cfg_sig is not None and hasattr(cfg_sig, "connect"):
            cfg_sig.connect(self._on_store_config_changed)

    @property
    def selected_package(self) -> BoostPackage:
        return self._selected_package

    def _on_shutdown(self) -> None:
        if self._state_store is not None:
            safe_disconnect(getattr(self._state_store, "config_changed", None), self._on_store_config_changed)

    def _on_store_config_changed(self, cfg: Any) -> None:
        if cfg is not None:
            raw_be = _get(cfg, "boost_enabled", True)
            self.set_boost_enabled(bool(raw_be) if isinstance(raw_be, bool) else True)

    def set_boost_enabled(self, enabled: bool) -> None:
        self._boost_enabled = bool(enabled)
        if not self._boost_enabled:
            if is_qobject_alive(self.status_label):
                self.status_label.setText(t_gallery("gallery_boost_unavailable"))
            self._refresh_ui()
            if self.isVisible():
                self.reject()
        else:
            self._refresh_ui()

    def select_package(self, pkg: BoostPackage) -> None:
        self._selected_package = pkg
        for pid, btn in self.tier_buttons.items():
            btn.setChecked(pid == pkg.package_id)
        self._refresh_ui()

    def _refresh_ui(self) -> None:
        bal = self._points_balance
        self.balance_label.setText(t_gallery("gallery_hub_points_badge", points=bal if bal is not None else "—"))
        self.remaining_label.setVisible(self._remaining > 0)
        if self._remaining > 0:
            self.remaining_label.setText(t_gallery("gallery_boost_remaining", count=self._remaining))
        self.confirm_btn.setText(t_gallery("gallery_boost_confirm", points=self._selected_package.points))
        insufficient = bal is not None and bal < self._selected_package.points
        self.insufficient_label.setVisible(insufficient)
        self.confirm_btn.setEnabled(self._boost_enabled and not self._submitting and not insufficient)

    def _submit_boost(self) -> None:
        if self._submitting:
            return
        if self._state_store is not None:
            cfg = getattr(self._state_store, "config", None)
            if cfg is not None and _get(cfg, "boost_enabled", True) is False:
                self._boost_enabled = False
        if not self._boost_enabled or self._client is None or not hasattr(self._client, "boost_work"):
            self.status_label.setText(t_gallery("gallery_boost_unavailable"))
            self._refresh_ui()
            return

        pkg = self._selected_package
        self._submitting = True
        self._refresh_ui()

        def _on_success(resp: Any) -> None:
            new_rem = int(_get(resp, "showcase_impressions_remaining", self._remaining + pkg.impressions) or (self._remaining + pkg.impressions))
            new_bal = _get(resp, "points_balance", None)
            if new_bal is None and self._points_balance is not None:
                new_bal = max(0, self._points_balance - pkg.points)
            self._remaining = new_rem
            if new_bal is not None:
                self._points_balance = int(new_bal)
            if self._state_store is not None:
                updater = getattr(self._state_store, "apply_work_boost_local", None)
                if callable(updater):
                    updater(self.work_id, showcase_impressions_remaining=new_rem, impressions_added=pkg.impressions, points_balance=self._points_balance)
                refresh = getattr(self._state_store, "refresh_account_after_points_change", None)
                if callable(refresh):
                    refresh()
            self.status_label.setText(t_gallery("gallery_boost_success", impressions=pkg.impressions))
            self.boost_completed.emit(self.work_id, new_rem, self._points_balance)
            self._refresh_ui()

        def _on_error(exc: Exception) -> None:
            code = _error_code_from_exc(exc)
            self.status_label.setText(t_gallery("gallery_boost_unavailable") if code in ("boost_unavailable", "not_found") else translate_error(code))

        def _on_finally() -> None:
            self._submitting = False
            if is_qobject_alive(self):
                self._refresh_ui()

        self._runner.submit(
            lambda: self._client.boost_work(self.work_id, package_id=pkg.package_id, impressions=pkg.impressions, points=pkg.points),
            key="boost_work", on_success=_on_success, on_error=_on_error, on_finally=_on_finally,
        )


def _open_boost_dialog_for(
    parent: QWidget, work: Any, *, client: Any, state_store: Any, packages: Sequence[Any],
    points_balance: int | None, theme: str, on_account: Callable[[], Any],
    on_boosted: Callable[[str, int, Any], Any],
) -> BoostWorkDialog:
    dlg = BoostWorkDialog(
        work, client=client, state_store=state_store, packages=packages,
        points_balance=points_balance, parent=parent, theme=theme,
    )
    dlg.account_center_requested.connect(on_account)
    dlg.boost_completed.connect(on_boosted)
    dlg.show()
    return dlg
