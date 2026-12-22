"""Publish tab UI, queue/EXIF/watermark state, points billing, and batch publish orchestration for GalleryHubDialog."""
from __future__ import annotations

import os
from typing import Any, Callable, Mapping, Sequence

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtWidgets import (
    QFormLayout, QFrame, QLineEdit, QListWidget, QPushButton, QSizePolicy, QToolButton,
    QVBoxLayout, QWidget,
)

from core.gallery_media import DEFAULT_WATERMARK_POSITION
from core.gallery_state import BoostPackage
from dialogs._gallery_common import (
    DEFAULT_UPLOAD_COST_POINTS, MAX_BATCH_UPLOAD, PublishQueueItem, _EXIF_FIELDS,
    _IMAGE_FILE_FILTER, _btn, _build_boost_tier_buttons, _check_box, _extract_exif_dict, _get,
    _lbl, _line_edit, _scroll_panel, _set_cid, format_exif_line,
)
from dialogs._gallery_companions import GalleryAgreementDialog
from dialogs._gallery_media import _draw_watermark_on_qimage, _image_from_any
from dialogs._gallery_workers import (
    apply_optional_post_publish_boost, do_confirm_step, emit_pre_confirm_failure,
    run_single_upload_worker,
)
from locales.gallery_i18n import t_gallery
from ui._qt_builders import make_card, make_hbox, make_vbox
from ui.file_dialogs import FileDialog
from ui.frame_pixels import block_signals
from utils.design_tokens import SPACE, palette


class _GalleryPublishMixin:
    """Publish Work tab, watermark preview, billing summary, and batch publish flow."""

    def _build_publish_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_publish", object_name="galleryTabPublish")
        outer = make_hbox(tab, margins=SPACE["sm"], spacing=SPACE["md"])

        left_col = make_vbox(margins=0, spacing=SPACE["sm"])
        picker_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.add_files_btn = _btn(t_gallery("gallery_publish_add_files"), self._pick_publish_files, cid="gallery_publish_add_btn")
        self.clear_files_btn = _btn(t_gallery("gallery_publish_clear"), self.clear_publish_queue, cid="gallery_publish_clear_btn")
        self.selected_count_label = _lbl(t_gallery("gallery_publish_selected_count", count=0, max_batch=MAX_BATCH_UPLOAD), cid="gallery_publish_selected_count", object_name="mutedLabel")
        for w in (self.add_files_btn, self.clear_files_btn, self.selected_count_label):
            picker_row.addWidget(w)
        picker_row.addStretch()
        left_col.addLayout(picker_row)

        self.batch_warning_label = _lbl("", cid="gallery_publish_batch_warning", object_name="warningBanner", word_wrap=True, visible=False)
        left_col.addWidget(self.batch_warning_label)
        self.publish_queue_list = QListWidget()
        _set_cid(self.publish_queue_list, "gallery_publish_queue")
        self.publish_queue_list.setMaximumHeight(160)
        self.publish_queue_list.currentRowChanged.connect(self._on_publish_selection_changed)
        left_col.addWidget(self.publish_queue_list)
        left_col.addWidget(_lbl(t_gallery("gallery_publish_preview_title"), text_role="bold"))
        self.watermark_preview_label = _lbl(t_gallery("gallery_publish_preview_empty"), cid="gallery_publish_watermark_preview", align=Qt.AlignmentFlag.AlignCenter)
        self.watermark_preview_label.setMinimumSize(320, 220)
        self.watermark_preview_label.setFrameShape(QFrame.Shape.StyledPanel)
        left_col.addWidget(self.watermark_preview_label, 1)
        outer.addLayout(left_col, 5)

        right_scroll, _right_host, right_col = _scroll_panel(QVBoxLayout, margins=(0, 0, SPACE["xs"], 0), spacing=SPACE["sm"])
        title_form = QFormLayout()
        self.publish_title_edit = _line_edit("gallery_publish_title", placeholder=t_gallery("gallery_publish_title_placeholder"))
        title_form.addRow(t_gallery("gallery_publish_title_label"), self.publish_title_edit)
        right_col.addLayout(title_form)

        self.watermark_enabled_check = _check_box("gallery_publish_watermark_enable", "gallery_publish_watermark_check", False, self._update_watermark_preview)
        right_col.addWidget(self.watermark_enabled_check)
        wm_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.watermark_text_edit = _line_edit("gallery_publish_watermark_input", placeholder=t_gallery("gallery_publish_watermark_placeholder"), text=self._current_nickname(), on_changed=lambda _t: self._watermark_debounce_timer.start())
        self.use_nickname_btn = _btn(t_gallery("gallery_publish_use_nickname"), self._fill_watermark_with_nickname, cid="gallery_publish_use_nickname_btn")
        wm_row.addWidget(self.watermark_text_edit, 1)
        wm_row.addWidget(self.use_nickname_btn)
        right_col.addLayout(wm_row)

        self.auto_exif_label = _lbl(t_gallery("gallery_publish_exif_none"), cid="gallery_publish_auto_exif", object_name="mutedLabel", word_wrap=True)
        right_col.addWidget(self.auto_exif_label)
        self.advanced_exif_toggle = QToolButton()
        _set_cid(self.advanced_exif_toggle, "gallery_publish_advanced_toggle")
        self.advanced_exif_toggle.setText(t_gallery("gallery_publish_advanced_toggle"))
        self.advanced_exif_toggle.setCheckable(True)
        self.advanced_exif_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_exif_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_exif_toggle.toggled.connect(self._toggle_advanced_exif)
        right_col.addWidget(self.advanced_exif_toggle)

        self.advanced_exif_panel = QWidget()
        _set_cid(self.advanced_exif_panel, "gallery_publish_advanced_panel")
        self.advanced_exif_panel.setVisible(False)
        exif_form = QFormLayout(self.advanced_exif_panel)
        exif_form.setContentsMargins(SPACE["sm"], SPACE["xs"], 0, SPACE["xs"])
        self.manual_exif_edits: dict[str, QLineEdit] = {}
        for field_key, label_key in _EXIF_FIELDS:
            edit = _line_edit(f"gallery_publish_exif_{field_key}", on_edited=lambda val, fk=field_key: self._set_manual_exif(self.publish_queue_list.currentRow(), fk, val))
            exif_form.addRow(t_gallery(label_key), edit)
            self.manual_exif_edits[field_key] = edit
        right_col.addWidget(self.advanced_exif_panel)

        self.allow_download_check = _check_box("gallery_publish_allow_download", "gallery_publish_allow_download", True)
        self.openfocus_badge_check = _check_box("gallery_publish_openfocus_badge", "gallery_publish_openfocus_badge", False)
        right_col.addWidget(self.allow_download_check)
        right_col.addWidget(self.openfocus_badge_check)

        agree_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.agreement_check = _check_box("gallery_publish_agreement_check", "gallery_publish_agreement_check", True, self._update_publish_button_state)
        self.agreement_view_btn = _btn(t_gallery("gallery_publish_agreement_view"), self.open_agreement_dialog, cid="gallery_publish_agreement_btn", flat=True)
        agree_row.addWidget(self.agreement_check, 1)
        agree_row.addWidget(self.agreement_view_btn)
        right_col.addLayout(agree_row)

        cost_card, cost_lay = make_card("publishCostCard", QVBoxLayout, margins=SPACE["sm"], spacing=4)
        cost_hdr = make_hbox(margins=0, spacing=SPACE["sm"])
        self.publish_balance_label = _lbl("", cid="gallery_publish_balance_label", object_name="publishBalanceTitle", word_wrap=True)
        self.publish_free_badge = _lbl(t_gallery("gallery_publish_free_badge"), cid="gallery_publish_free_badge", object_name="freeBadge")
        self.publish_free_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        cost_hdr.addWidget(self.publish_balance_label, 1)
        cost_hdr.addWidget(self.publish_free_badge)
        cost_lay.addLayout(cost_hdr)
        self.cost_hint_label = _lbl("", cid="gallery_publish_cost_hint", object_name="mutedLabel", word_wrap=True)
        self.insufficient_points_label = _lbl("", cid="gallery_publish_insufficient_points", object_name="publishCostWarn", word_wrap=True, visible=False)
        cost_lay.addWidget(self.cost_hint_label)
        cost_lay.addWidget(self.insufficient_points_label)
        right_col.addWidget(cost_card)

        boost_card, boost_lay = make_card("publishBoostCard", QVBoxLayout, margins=SPACE["sm"], spacing=SPACE["xs"])
        _set_cid(boost_card, "gallery_publish_boost_card", object_name="publishBoostCard")
        self.publish_boost_card = boost_card
        self.boost_enable_check = _check_box("gallery_publish_boost_enable", "gallery_publish_boost_check", False, self._on_publish_boost_toggled)
        self.boost_hint_label = _lbl(t_gallery("gallery_publish_boost_hint"), object_name="mutedLabel", word_wrap=True)
        boost_lay.addWidget(self.boost_enable_check)
        boost_lay.addWidget(self.boost_hint_label)
        self._publish_boost_tiers_host = QWidget()
        self._publish_boost_tiers_layout = make_hbox(self._publish_boost_tiers_host, margins=(0, SPACE["xs"], 0, 0), spacing=SPACE["xs"])
        self._publish_boost_tiers_host.setVisible(False)
        self.publish_boost_tier_buttons: dict[str, QPushButton] = {}
        boost_lay.addWidget(self._publish_boost_tiers_host)
        right_col.addWidget(boost_card)
        self._rebuild_publish_boost_tiers()
        self._sync_boost_visibility()

        self.publish_feedback_label = _lbl("", cid="gallery_publish_feedback", word_wrap=True)
        self.publish_btn = _btn(t_gallery("gallery_publish_start"), self.publish_all, cid="gallery_publish_submit_btn", primary=True)
        right_col.addWidget(self.publish_feedback_label)
        right_col.addWidget(self.publish_btn)
        right_col.addStretch()
        outer.addWidget(right_scroll, 5)
        self._update_publish_button_state()
        return tab

    def _toggle_advanced_exif(self, checked: bool) -> None:
        self.advanced_exif_panel.setVisible(checked)
        self.advanced_exif_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

    def _set_manual_exif(self, row: int, field_key: str, value: str, *, sync_widget: bool = False) -> None:
        if 0 <= row < len(self._publish_queue):
            clean = value.strip()
            overrides = self._publish_queue[row].manual_exif_overrides
            if clean:
                overrides[field_key] = clean
            else:
                overrides.pop(field_key, None)
            if sync_widget and self.publish_queue_list.currentRow() == row and field_key in self.manual_exif_edits:
                self.manual_exif_edits[field_key].setText(clean)

    def set_manual_exif_override(self, row: int, field_key: str, value: str) -> None:
        """Explicitly set a manual EXIF override for a single queued row."""
        self._set_manual_exif(row, field_key, value, sync_widget=True)

    def _pick_publish_files(self) -> None:
        paths, _ = FileDialog.getOpenFileNames(self, t_gallery("gallery_publish_add_files"), "", _IMAGE_FILE_FILTER)
        if paths:
            self.add_publish_files(paths)

    def open_publish_with_image(
        self, image_or_path: Any, *, title: str = "", exif: Mapping[str, str] | None = None,
        openfocus_badge: bool = True, switch_to_tab: bool = True,
    ) -> None:
        """Public alias to open Publish prefilled with an image."""
        self.prefill_fused_image(image_or_path, title=title, exif=exif, openfocus_badge=openfocus_badge, switch_to_tab=switch_to_tab)

    def _rebuild_publish_boost_tiers(self) -> None:
        if not hasattr(self, "_publish_boost_tiers_layout"):
            return
        packages = self._get_boost_packages()
        prev_id = self._selected_publish_boost.package_id if self._selected_publish_boost else ""
        matched = next((p for p in packages if p.package_id == prev_id), None) or next((p for p in packages if p.recommended), packages[0])
        self._selected_publish_boost = matched
        _build_boost_tier_buttons(
            self._publish_boost_tiers_layout, packages, matched.package_id,
            "gallery_publish_boost_tier", self.select_publish_boost_package, self.publish_boost_tier_buttons,
        )

    def _on_publish_boost_toggled(self, checked: bool) -> None:
        self._publish_boost_tiers_host.setVisible(checked)
        self._refresh_points_summary()

    def select_publish_boost_package(self, pkg: BoostPackage) -> None:
        self._selected_publish_boost = pkg
        for pid, btn in self.publish_boost_tier_buttons.items():
            btn.setChecked(pid == pkg.package_id)
        self._refresh_points_summary()

    def active_publish_boost_package(self) -> BoostPackage | None:
        return self._selected_publish_boost if (self._is_boost_enabled() and hasattr(self, "boost_enable_check") and self.boost_enable_check.isChecked()) else None

    def prefill_fused_image(
        self, image_or_path: Any, *, title: str = "", exif: Mapping[str, str] | None = None,
        openfocus_badge: bool = True, switch_to_tab: bool = True,
    ) -> None:
        """Pre-populate Tab 3 for right-click 'Upload to Gallery' with a fused image."""
        if self._publishing:
            return
        self.clear_publish_queue()
        self.add_publish_files([image_or_path], title=title, exif=exif, openfocus_badge=openfocus_badge)
        self.openfocus_badge_check.setChecked(bool(openfocus_badge))
        if title:
            self.publish_title_edit.setText(title)
        if switch_to_tab:
            self.tabs.setCurrentIndex(2)

    def add_publish_files(
        self, sources: Sequence[Any], *, title: str = "", exif: Mapping[str, str] | None = None, openfocus_badge: bool = False,
    ) -> int:
        """Append images to the publish queue, strictly capping total items at 10."""
        if self._publishing:
            return 0
        remaining = max(0, MAX_BATCH_UPLOAD - len(self._publish_queue))
        source_list = list(sources)
        accepted, has_explicit_exif = source_list[:remaining], bool(exif)
        new_items: list[PublishQueueItem] = []
        for idx, src in enumerate(accepted):
            label = (
                (os.path.basename(os.fspath(src)) or f"image_{len(self._publish_queue) + 1}")
                if isinstance(src, (str, os.PathLike))
                else (title or f"OpenFocus_fused_{len(self._publish_queue) + idx + 1}.webp")
            )
            item = PublishQueueItem(
                source=src, label=label, title=title, exif=dict(exif) if has_explicit_exif else {},
                openfocus_badge=openfocus_badge,
                preview_base_qimage=_image_from_any(src, size=QSize(360, 240)) if isinstance(src, QPixmap) else None,
            )
            self._publish_queue.append(item)
            new_items.append(item)

        self.batch_warning_label.setVisible(len(source_list) > remaining)
        if len(source_list) > remaining:
            self.batch_warning_label.setText(t_gallery("gallery_publish_batch_capped", max_batch=MAX_BATCH_UPLOAD))
        self._refresh_publish_queue_ui()
        if self._publish_queue and self.publish_queue_list.currentRow() < 0:
            self.publish_queue_list.setCurrentRow(0)
            self._on_publish_selection_changed(0)
        else:
            self._update_watermark_preview()
        self._update_publish_button_state()

        for item in new_items:
            if item.preview_base_qimage is not None and (has_explicit_exif or isinstance(item.source, QPixmap)):
                if not has_explicit_exif:
                    item.exif = _extract_exif_dict(item.source, self._media_helper)
                continue
            src_ref, need_img, need_exif = item.source, item.preview_base_qimage is None, not has_explicit_exif

            def _on_prepped(res: tuple[QImage | None, dict[str, str]], q_item: PublishQueueItem = item) -> None:
                if res[0] is not None:
                    q_item.preview_base_qimage = res[0]
                if res[1] and not q_item.exif:
                    q_item.exif = res[1]
                try:
                    row_idx = self._publish_queue.index(q_item)
                except ValueError:
                    return
                if (max(0, self.publish_queue_list.currentRow()) if self._publish_queue else -1) == row_idx:
                    self._on_publish_selection_changed(row_idx)

            self._runner.submit(
                lambda s=src_ref, wi=need_img, we=need_exif: (
                    _image_from_any(s, size=QSize(360, 240)) if wi else None,
                    _extract_exif_dict(s, self._media_helper) if we else {},
                ),
                on_success=_on_prepped,
            )
        return len(accepted)

    def clear_publish_queue(self) -> None:
        if self._publishing:
            return
        self._publish_queue.clear()
        self.batch_warning_label.setVisible(False)
        self.publish_feedback_label.setText("")
        self._refresh_publish_queue_ui()
        self._on_publish_selection_changed(-1)
        self._update_watermark_preview()
        self._update_publish_button_state()

    @property
    def publish_queue(self) -> list[PublishQueueItem]:
        return list(self._publish_queue)

    def _stage_label(self, item: PublishQueueItem) -> str:
        if item.stage in ("failed", "confirm_unknown"):
            return item.status_message or t_gallery(f"gallery_publish_status_{item.stage}", reason="")
        return t_gallery(f"gallery_publish_status_{item.stage}")

    def _refresh_publish_queue_ui(self) -> None:
        current = self.publish_queue_list.currentRow()
        with block_signals(self.publish_queue_list):
            self.publish_queue_list.clear()
            for item in self._publish_queue:
                self.publish_queue_list.addItem(f"{item.label}  —  {self._stage_label(item)}")
            if 0 <= current < len(self._publish_queue):
                self.publish_queue_list.setCurrentRow(current)
        self.selected_count_label.setText(t_gallery("gallery_publish_selected_count", count=len(self._publish_queue), max_batch=MAX_BATCH_UPLOAD))
        has_unknown = any(it.stage == "confirm_unknown" for it in self._publish_queue)
        self.publish_btn.setText(t_gallery("gallery_publish_retry_confirm" if has_unknown else "gallery_publish_start"))

    def _on_publish_selection_changed(self, row: int) -> None:
        valid = 0 <= row < len(self._publish_queue)
        merged = self._merged_exif_for_item(self._publish_queue[row]) if valid else {}
        summary = format_exif_line(merged) if valid else ""
        self.auto_exif_label.setText(t_gallery("gallery_publish_exif_auto", summary=summary) if summary else t_gallery("gallery_publish_exif_none"))
        for key, edit in self.manual_exif_edits.items():
            with block_signals(edit):
                edit.setText(str(merged.get(key, ""))) if valid else edit.clear()
                edit.setModified(False)
        self._update_watermark_preview()

    def _fill_watermark_with_nickname(self) -> None:
        nickname = self._current_nickname()
        if nickname:
            with block_signals(self.watermark_text_edit):
                self.watermark_text_edit.setText(nickname)
            self._update_watermark_preview()

    def _update_watermark_preview(self) -> None:
        self._watermark_debounce_timer.stop()
        enabled = self.watermark_enabled_check.isChecked()
        self.watermark_text_edit.setEnabled(enabled)
        self.use_nickname_btn.setEnabled(enabled)

        row = max(0, self.publish_queue_list.currentRow()) if self._publish_queue else -1
        if 0 <= row < len(self._publish_queue):
            item = self._publish_queue[row]
            if item.preview_base_qimage is None and isinstance(item.source, QPixmap):
                item.preview_base_qimage = _image_from_any(item.source, size=QSize(360, 240))
            base_img = item.preview_base_qimage
        else:
            base_img = QImage(320, 200, QImage.Format.Format_ARGB32_Premultiplied)
            base_img.fill(QColor(palette(self._theme)["canvas"]))

        attribution = self.watermark_text_edit.text().strip()
        if base_img is None or base_img.isNull():
            self._watermark_preview_has_overlay, self._watermark_preview_rendered_text = False, ""
            self.watermark_preview_label.setText(t_gallery("gallery_publish_preview_empty"))
            return
        self._watermark_preview_has_overlay = bool(enabled and attribution)
        self._watermark_preview_rendered_text = (attribution if attribution.startswith("©") else f"© {attribution}") if self._watermark_preview_has_overlay else ""
        self.watermark_preview_label.setPixmap(QPixmap.fromImage(_draw_watermark_on_qimage(base_img, attribution, enabled=enabled, position=DEFAULT_WATERMARK_POSITION)))

    def _current_points_balance(self) -> int | None:
        profile = self._get_profile()
        if not profile:
            return None
        for key in ("points_balance", "points"):
            raw = _get(profile, key, None)
            if raw is not None and not isinstance(raw, bool):
                try:
                    return int(raw)
                except (TypeError, ValueError):
                    continue
        return None

    def _upload_cost_points(self) -> int:
        cfg = self._get_config()
        raw = _get(cfg, "upload_cost_points", None)
        if raw is None:
            raw = _get(cfg, "publish_cost", DEFAULT_UPLOAD_COST_POINTS)
        try:
            return max(0, int(raw if raw is not None else DEFAULT_UPLOAD_COST_POINTS))
        except (TypeError, ValueError):
            return DEFAULT_UPLOAD_COST_POINTS

    def _retranslate_billing(self) -> None:
        self.hub_top_up_btn.setText(t_gallery("gallery_hub_top_up_btn"))
        self.insufficient_points_label.setText(t_gallery("gallery_publish_insufficient_points"))
        for attr, key in (("publish_free_badge", "gallery_publish_free_badge"), ("boost_enable_check", "gallery_publish_boost_enable"), ("boost_hint_label", "gallery_publish_boost_hint")):
            if hasattr(self, attr):
                getattr(self, attr).setText(t_gallery(key))
        self._rebuild_tag_chips()
        self._rebuild_announcements()
        self._rebuild_publish_boost_tiers()
        self._sync_boost_visibility()
        self._refresh_points_summary()
        if hasattr(self, "lb_reward_banner"):
            self.lb_reward_banner.setText(self._leaderboard_reward_text(self._active_period))

    def _refresh_points_summary(self) -> None:
        balance, unit_cost = self._current_points_balance(), self._upload_cost_points()
        boost_pkg = self.active_publish_boost_package()
        boost_cost = int(boost_pkg.points) if boost_pkg is not None else 0
        effective_unit = unit_cost + boost_cost

        if hasattr(self, "hub_points_badge"):
            has_session = getattr(self._client, "has_session", None)
            self.hub_points_badge.setText(
                t_gallery("gallery_hub_points_badge", points=balance if balance is not None else "—")
                if (balance is not None or (callable(has_session) and has_session()))
                else t_gallery("gallery_hub_points_signed_out")
            )
        if hasattr(self, "publish_free_badge"):
            self.publish_free_badge.setVisible(unit_cost == 0 and boost_cost == 0)
        if hasattr(self, "publish_balance_label"):
            bal_disp = balance if balance is not None else "\u2014"
            if unit_cost == 0 and boost_cost == 0:
                bal_txt = t_gallery("gallery_publish_free_balance_summary", balance=bal_disp)
            elif unit_cost == 0 and boost_cost > 0:
                bal_txt = t_gallery("gallery_boost_cost_summary", balance=bal_disp, cost=boost_cost)
            else:
                bal_txt = t_gallery("gallery_publish_cost_summary", balance=bal_disp, cost=effective_unit)
            self.publish_balance_label.setText(bal_txt)
        pending_count = sum(item.stage in ("pending", "inspecting", "uploading", "confirming") for item in self._publish_queue)
        total = pending_count * effective_unit
        if hasattr(self, "cost_hint_label"):
            if pending_count > 0:
                hint_txt = t_gallery("gallery_publish_free_batch_summary", count=pending_count) if total == 0 else t_gallery("gallery_publish_batch_estimate", count=pending_count, total=total)
            else:
                hint_txt = t_gallery("gallery_publish_free_hint") if effective_unit == 0 else t_gallery("gallery_publish_cost_hint", cost=effective_unit)
            self.cost_hint_label.setText(hint_txt)
        if hasattr(self, "insufficient_points_label"):
            self.insufficient_points_label.setVisible(pending_count > 0 and total > 0 and balance is not None and balance < total)

    def _update_publish_button_state(self) -> None:
        has_pending = any(item.stage != "done" for item in self._publish_queue)
        self.publish_btn.setEnabled(not self._publishing and has_pending and self.agreement_check.isChecked())
        self.add_files_btn.setEnabled(not self._publishing)
        self.clear_files_btn.setEnabled(not self._publishing and bool(self._publish_queue))
        self._refresh_points_summary()

    def open_agreement_dialog(self) -> GalleryAgreementDialog:
        dlg = GalleryAgreementDialog(self, theme=self._theme)
        dlg.show()
        return dlg

    def _merged_exif_for_item(self, item: PublishQueueItem) -> dict[str, str]:
        return {**item.exif, **{k: v for k, v in item.manual_exif_overrides.items() if v}}

    def publish_all(self, *, wait: bool = False) -> list[PublishQueueItem]:
        """Run off-thread per-image atomic upload flow (inspect -> upload -> confirm)."""
        if self._publishing:
            return list(self._publish_queue)
        if not self.agreement_check.isChecked():
            self.publish_feedback_label.setText(t_gallery("gallery_publish_agreement_required"))
            return list(self._publish_queue)
        if not self._publish_queue:
            return []

        cfg, profile = self._get_config(), self._get_profile()
        terms_version = str(_get(cfg, "gallery_terms_version", "") or "")
        accepted_terms = str(_get(profile, "gallery_terms_accepted_version", "") or "")
        opts = {
            "attribution": self.watermark_text_edit.text().strip(),
            "watermark_enabled": self.watermark_enabled_check.isChecked(),
            "allow_download": self.allow_download_check.isChecked(),
            "boost_package": self.active_publish_boost_package(),
        }
        default_title = self.publish_title_edit.text().strip()
        openfocus_badge = self.openfocus_badge_check.isChecked()
        jobs: list[tuple[int, PublishQueueItem, str, dict[str, str], bool]] = []
        for idx, item in enumerate(self._publish_queue):
            if item.stage == "done":
                continue
            if item.stage == "failed":
                item.stage = "pending"
            jobs.append((idx, item, default_title or item.title or os.path.splitext(item.label)[0], self._merged_exif_for_item(item), openfocus_badge or item.openfocus_badge))
        if not jobs:
            return list(self._publish_queue)

        self._publishing = True
        self._update_publish_button_state()

        def _worker(emit_progress: Callable[[Any], None]) -> list[tuple[int, Any]]:
            results: list[tuple[int, Any]] = []
            batch_terms, terms_synced = terms_version, False

            def _ensure_terms() -> str:
                nonlocal batch_terms, terms_synced
                if not batch_terms:
                    batch_terms = str(_get(self._client.get_config(), "gallery_terms_version", "") or "")
                if batch_terms and not terms_synced:
                    if accepted_terms != batch_terms:
                        self._client.update_profile(accept_gallery_terms_version=batch_terms)
                    terms_synced = True
                return batch_terms

            for idx, item, item_title, item_exif, item_badge in jobs:
                res = self._run_single_upload_worker(
                    idx, item, title=item_title, exif=item_exif, openfocus_badge=item_badge,
                    ensure_terms=_ensure_terms, emit_progress=emit_progress, **opts,
                )
                if res is not None:
                    results.append((idx, res))
            return results

        def _on_progress(payload: Any) -> None:
            idx, stage, status_msg, points_deducted, work_id, upload_id, idem_key = payload
            if 0 <= idx < len(self._publish_queue):
                row_item = self._publish_queue[idx]
                row_item.stage, row_item.status_message, row_item.points_deducted = stage, status_msg, points_deducted
                if work_id:
                    row_item.work_id = work_id
                if upload_id:
                    row_item.upload_id = upload_id
                if idem_key:
                    row_item.idempotency_key = idem_key
                if status_msg and stage in ("failed", "confirm_unknown"):
                    self.publish_feedback_label.setText(status_msg)
            self._refresh_publish_queue_ui()
            self._refresh_points_summary()

        def _on_success(published_results: list[tuple[int, Any]]) -> None:
            for _idx, res in published_results:
                self.work_published.emit(res)
            if published_results or any(item.stage == "confirm_unknown" for item in self._publish_queue):
                refresh = getattr(self._state_store, "refresh_account_after_points_change", None)
                if callable(refresh):
                    refresh()
            self._refresh_publish_queue_ui()

        def _on_finally() -> None:
            self._publishing = False
            self._update_publish_button_state()
            self._refresh_publish_queue_ui()
            self.publication_finished.emit()

        if self._runner.submit(_worker, key="publish_batch", on_progress=_on_progress, on_success=_on_success, on_finally=_on_finally) < 0:
            _on_finally()
        if wait:
            self._runner.wait_for_idle()
        return list(self._publish_queue)

    def _run_single_upload_worker(
        self, idx: int, item: PublishQueueItem, *, title: str, exif: dict[str, str],
        attribution: str, watermark_enabled: bool, allow_download: bool, openfocus_badge: bool,
        boost_package: BoostPackage | None = None, ensure_terms: Callable[[], str], emit_progress: Callable[[Any], None],
    ) -> Any:
        return run_single_upload_worker(
            self._client, self._media_helper, idx, item, title=title, exif=exif,
            attribution=attribution, watermark_enabled=watermark_enabled, allow_download=allow_download,
            openfocus_badge=openfocus_badge, boost_package=boost_package, ensure_terms=ensure_terms,
            emit_progress=emit_progress,
        )

    @staticmethod
    def _apply_optional_post_publish_boost(
        client: Any, work_id: str, confirm_result: Any, boost_package: BoostPackage | None, idem_key: str,
    ) -> str:
        return apply_optional_post_publish_boost(client, work_id, confirm_result, boost_package, idem_key)

    def _do_confirm_step(
        self, client: Any, upload_id: str, idem_key: str, emit_fn: Callable[..., None], *,
        previous_outcome_unknown: bool = False, boost_package: BoostPackage | None = None,
    ) -> Any:
        return do_confirm_step(
            client, upload_id, idem_key, emit_fn,
            previous_outcome_unknown=previous_outcome_unknown, boost_package=boost_package,
        )

    @staticmethod
    def _emit_pre_confirm_failure(exc: Exception, emit_fn: Callable[..., None]) -> None:
        emit_pre_confirm_failure(exc, emit_fn)
