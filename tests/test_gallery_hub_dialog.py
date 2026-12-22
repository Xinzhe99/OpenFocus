"""Offscreen Qt tests for GalleryHubDialog and companion community dialogs."""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
import os
from pathlib import Path
from threading import Event
import time
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from PIL import Image
import pytest
from PyQt6 import sip
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QColor, QDesktopServices, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QListWidget, QPushButton

from core.gallery_state import GalleryConfig, GalleryWork, apply_config_snapshot, apply_profile_snapshot
from ui.gallery_state_store import GalleryStateStore
from dialogs.gallery_hub import (
    MAX_BATCH_UPLOAD,
    AuthorShowcaseDialog,
    BoostWorkDialog,
    GalleryHubDialog,
    HonorCardDialog,
    ReportContentDialog,
    UploadPromptDialog,
    WorkDetailDialog,
    render_watermark_preview,
)
from locales import trans
from locales.gallery_i18n import AI_TAG_KEYS, LEADERBOARD_PERIOD_KEYS, t_gallery
from tests._support import wait_until
from utils.gallery_client import GalleryClient, HttpResponse


@pytest.fixture(autouse=True)
def _english_locale(qapp):
    prev_lang = trans.current_lang
    trans.set_language("en")
    yield
    trans.set_language(prev_lang)


class FakeGalleryError(Exception):
    def __init__(
        self,
        error: str,
        *,
        details: dict[str, Any] | None = None,
        points_deducted: bool | None = False,
        stage: str = "",
        transient: bool = False,
    ):
        super().__init__(error)
        self.error = error
        self.details = details or {}
        self.points_deducted = points_deducted
        self.stage = stage
        self._transient = transient

    def is_transient(self) -> bool:
        return self._transient


class FakeStateStore:
    def __init__(self, nickname: str = "MacroMaster", *, accepted_terms: str = "2026-11"):
        self.profile = {
            "user_id": "user-self",
            "email": "macro@openfocus.top",
            "nickname": nickname,
            "points_balance": 500,
            "gallery_terms_accepted_version": accepted_terms,
        }
        self.config = {
            "upload_cost_points": 0,
            "gallery_terms_version": "2026-11",
            "leaderboard_rewards": {"7d": {"first": 300}, "1m": {"first": 800}},
        }
        self.refresh_calls = 0

    def refresh_account_silently(self):
        self.refresh_calls += 1


class FakeGalleryClient:
    def __init__(self):
        self.feed_calls: list[dict[str, Any]] = []
        self.leaderboard_calls: list[str] = []
        self.upload_calls: list[dict[str, Any]] = []
        self.update_work_calls: list[tuple[str, bool]] = []
        self.deleted_works: list[str] = []
        self.boost_calls: list[dict[str, Any]] = []
        self.liked_works: list[str] = []
        self.unliked_works: list[str] = []
        self.followed: list[str] = []
        self.unfollowed: list[str] = []
        self.acked_cards: list[str] = []
        self.profile_updates: list[dict[str, Any]] = []
        self.upload_behavior = "ok"
        self.boost_error: str | None = None
        self.update_work_error: str | None = None
        self.feed_delay_sec: float = 0.0
        self.user_works_response: Any = None
        self.pages: dict[str | None, dict[str, Any]] | None = None

    def get_feed(self, *, cursor=None, tag=None, sort="latest", source=None):
        if self.feed_delay_sec > 0:
            time.sleep(self.feed_delay_sec)
        self.feed_calls.append({"cursor": cursor, "tag": tag, "sort": sort, "source": source})
        if self.pages is not None:
            return self.pages.get(cursor, {"items": [], "next_cursor": None})
        return {
            "items": [{
                "id": "w1", "title": "Dewdrop",
                "author": {"user_id": "u2", "nickname": "LensArtist", "badges": ["top_7d"]},
                "likes_count": 42, "comments_count": 3, "downloads_count": 5,
                "allow_download": True, "openfocus_badge": True, "ai_tags": ["water_ice"],
                "thumb_url": "https://cdn.openfocus.top/w1_thumb.webp",
            }],
            "next_cursor": None,
        }

    def get_leaderboard(self, *, period="7d"):
        self.leaderboard_calls.append(period)
        return {"items": [{"id": f"lb-{period}-1", "rank": 1, "title": "Crystal Focus",
                           "author_id": "u3", "author_nickname": "Mineralist", "likes_count": 120}]}

    def get_my_works(self):
        return {"items": [{"id": "mine-1", "title": "Beetle Stack", "likes_count": 18,
                           "comments_count": 4, "downloads_count": 9, "allow_download": True}]}

    def update_profile(self, **kwargs):
        self.profile_updates.append(dict(kwargs))
        return {}

    def update_work(self, work_id: str, allow_download: bool):
        self.update_work_calls.append((work_id, allow_download))
        if self.update_work_error:
            raise FakeGalleryError(self.update_work_error)

    def delete_work(self, work_id: str):
        self.deleted_works.append(work_id)

    def like_work(self, work_id: str):
        self.liked_works.append(work_id)
        return {"liked": True}

    def unlike_work(self, work_id: str):
        self.unliked_works.append(work_id)
        return {"liked": False}

    def boost_work(self, work_id: str, *, package_id=None, impressions=None, points=None, idempotency_key=None):
        self.boost_calls.append({"work_id": work_id, "package_id": package_id, "impressions": impressions,
                                 "points": points, "idempotency_key": idempotency_key})
        if self.boost_error:
            raise FakeGalleryError(self.boost_error, points_deducted=False, stage="boost")
        return {"work_id": work_id, "showcase_impressions_remaining": int(impressions or 100),
                "points_balance": max(0, 500 - int(points or 0))}

    def upload_work_atomic(self, thumb_webp, full_webp, meta, *, on_stage=None, idempotency_key=None):
        self.upload_calls.append({"thumb": thumb_webp, "full": full_webp, "meta": meta,
                                  "idempotency_key": idempotency_key})
        if on_stage:
            on_stage("inspecting")
        if self.upload_behavior == "reject_nsfw":
            raise FakeGalleryError("content_rejected", details={"reason": "nsfw_explicit"},
                                   points_deducted=False, stage="inspect")
        if on_stage:
            on_stage("uploading")
        if self.upload_behavior == "upload_fail":
            raise FakeGalleryError("upload_incomplete", points_deducted=False, stage="uploading")
        if on_stage:
            on_stage("confirming")
        return {"id": f"work-new-{len(self.upload_calls)}", "title": meta.get("title", "")}

    def get_user_works(self, user_id: str, *, cursor=None):
        if isinstance(self.user_works_response, Exception):
            raise self.user_works_response
        if self.user_works_response is not None:
            return self.user_works_response
        return {"profile": {"user_id": user_id, "nickname": "LensArtist", "badges": ["top_7d"]},
                "viewer_following": False, "items": [{"id": "w1", "title": "Dewdrop", "likes_count": 42}],
                "next_cursor": None}

    def follow_user(self, user_id: str):
        self.followed.append(user_id)

    def unfollow_user(self, user_id: str):
        self.unfollowed.append(user_id)

    def ack_honor_card(self, card_id: str):
        self.acked_cards.append(card_id)


def _write_test_png(path: Path, color: tuple[int, int, int] = (40, 120, 200)) -> Path:
    img = QImage(160, 120, QImage.Format.Format_RGB32)
    img.fill(QColor(*color))
    assert img.save(os.fspath(path), "PNG")
    return path


def _png_bytes(color: tuple[int, int, int] = (70, 150, 210)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buf, format="PNG")
    return buf.getvalue()


def _sync_store(client=None) -> GalleryStateStore:
    return GalleryStateStore(
        client=client or GalleryClient(token="qa"),
        fallback_works=[],
        background_runner=lambda fn: fn(),
    )


def _find_ctrl(parent, control_id: str, cls=QPushButton):
    return next(w for w in parent.findChildren(cls) if w.property("controlId") == control_id)


def test_gallery_hub_four_tabs_control_ids_and_silent_refresh(qapp):
    store, client, fetched_urls = FakeStateStore(), FakeGalleryClient(), []
    dlg = GalleryHubDialog(client=client, state_store=store,
                           media_fetcher=lambda url: fetched_urls.append(url) or _png_bytes())
    assert dlg.tabs.count() == 4
    assert dlg.property("controlId") == "gallery_hub_dialog"
    assert dlg.tabs.property("controlId") == "gallery_hub_tabs"
    for idx, expected_cid in enumerate(("gallery_tab_square", "gallery_tab_leaderboard",
                                        "gallery_tab_publish", "gallery_tab_my_showcase")):
        assert dlg.tabs.widget(idx).property("controlId") == expected_cid

    dlg.show()
    assert dlg.wait_for_idle() and store.refresh_calls == 1 and len(client.feed_calls) >= 1
    assert "https://cdn.openfocus.top/w1_thumb.webp" in fetched_urls
    assert len(dlg.tag_chips) == 1 + len(AI_TAG_KEYS)

    dlg.select_tag_filter("insects")
    assert dlg.wait_for_idle() and client.feed_calls[-1]["tag"] == "insects"
    dlg.sort_combo.setCurrentIndex(dlg.sort_combo.findData("recommended"))
    assert dlg.wait_for_idle()
    assert client.feed_calls[-1] == {"cursor": None, "tag": "insects", "sort": "recommended", "source": "square"}

    dlg.tabs.setCurrentIndex(1)
    assert dlg.wait_for_idle() and set(dlg.period_buttons.keys()) == set(LEADERBOARD_PERIOD_KEYS)
    dlg.select_leaderboard_period("1m")
    assert dlg.wait_for_idle() and client.leaderboard_calls[-1] == "1m" and "800" in dlg.lb_reward_banner.text()
    dlg.close()


def test_slow_api_keeps_qt_timer_heartbeat_ticking_smoothly(qapp):
    client = FakeGalleryClient()
    client.feed_delay_sec = 0.25
    dlg = GalleryHubDialog(client=client, state_store=FakeStateStore(), media_fetcher=lambda _u: _png_bytes())
    ticks = 0
    heartbeat = QTimer()
    heartbeat.setInterval(20)

    def _tick():
        nonlocal ticks
        ticks += 1

    heartbeat.timeout.connect(_tick)
    heartbeat.start()
    try:
        dlg.refresh_square()
        assert dlg.wait_for_idle(timeout=3.0)
    finally:
        heartbeat.stop()
    assert ticks >= 4 and len(dlg._square_works) == 1
    dlg.close()


def test_square_next_cursor_pagination_appends_older_pages(qapp):
    client = FakeGalleryClient()
    client.pages = {
        None: {"items": [{"id": "w-page1", "title": "First Page Work", "likes_count": 10}], "next_cursor": "cursor-2"},
        "cursor-2": {"items": [{"id": "w-page2", "title": "Second Page Work", "likes_count": 5}], "next_cursor": None},
    }
    dlg = GalleryHubDialog(client=client, state_store=FakeStateStore())
    dlg.refresh_square()
    assert dlg.wait_for_idle() and len(dlg._square_works) == 1 and not dlg.load_more_btn.isHidden()
    dlg.load_more_btn.click()
    assert dlg.wait_for_idle()
    assert [w["id"] for w in dlg._square_works] == ["w-page1", "w-page2"]
    assert client.feed_calls[-1]["cursor"] == "cursor-2" and dlg.load_more_btn.isHidden()
    dlg.close()


def test_publish_batch_cap_strictly_10_and_prefill_openfocus_badge(qapp, tmp_path):
    dlg = GalleryHubDialog(client=FakeGalleryClient(), state_store=FakeStateStore(), initial_tab=2)
    paths = [_write_test_png(tmp_path / f"img_{i}.png") for i in range(14)]
    assert dlg.add_publish_files(paths) == MAX_BATCH_UPLOAD == 10
    assert len(dlg.publish_queue) == 10 and not dlg.batch_warning_label.isHidden()

    fused = _write_test_png(tmp_path / "fused.png", color=(20, 180, 90))
    dlg.prefill_fused_image(fused, title="Stacked Beetle", openfocus_badge=True)
    assert dlg.tabs.currentIndex() == 2 and len(dlg.publish_queue) == 1
    assert dlg.openfocus_badge_check.isChecked() is True and dlg.publish_title_edit.text() == "Stacked Beetle"
    dlg.close()


def test_watermark_preview_default_off_top_left_nickname_fill_and_16bit(qapp, tmp_path):
    store = FakeStateStore(nickname="FocusWizard")
    client = FakeGalleryClient()
    dlg = GalleryHubDialog(client=client, state_store=store, initial_tab=2)
    dlg.add_publish_files([_write_test_png(tmp_path / "sample.png", color=(230, 230, 230))])
    assert dlg.wait_for_idle()

    assert dlg.watermark_enabled_check.isChecked() is False
    assert dlg._watermark_preview_has_overlay is False and dlg._watermark_preview_rendered_text == ""
    assert dlg.watermark_text_edit.isEnabled() is False and dlg.use_nickname_btn.isEnabled() is False
    off_pix = dlg.watermark_preview_label.pixmap()
    assert off_pix is not None and not off_pix.isNull()
    off_img = off_pix.toImage()

    items = dlg.publish_all(wait=True)
    assert items[0].stage == "done" and client.upload_calls[-1]["meta"]["watermark_enabled"] is False

    dlg.watermark_enabled_check.setChecked(True)
    assert dlg.watermark_text_edit.isEnabled() is True and dlg.use_nickname_btn.isEnabled() is True
    dlg.watermark_text_edit.clear()
    dlg.use_nickname_btn.click()
    assert dlg.watermark_text_edit.text() == "FocusWizard"
    assert dlg._watermark_preview_has_overlay is True and dlg._watermark_preview_rendered_text == "© FocusWizard"

    on_img = dlg.watermark_preview_label.pixmap().toImage()
    assert on_img != off_img
    w, h = on_img.width(), on_img.height()
    assert on_img.copy(0, 0, w // 2, h // 2) != off_img.copy(0, 0, w // 2, h // 2)
    assert on_img.copy(w // 2, h // 2, w - w // 2, h - h // 2) == off_img.copy(w // 2, h // 2, w - w // 2, h - h // 2)
    assert on_img.copy(0, h // 2, w // 2, h - h // 2) == off_img.copy(0, h // 2, w // 2, h - h // 2)

    img16 = np.full((140, 220, 3), 32768, dtype=np.uint16)
    pix16_off = render_watermark_preview(img16, "Studio16", enabled=False)
    pix16_on = render_watermark_preview(img16, "Studio16", enabled=True)
    assert not pix16_off.isNull()
    off16_img, on16_img = pix16_off.toImage(), pix16_on.toImage()
    assert 120 <= off16_img.pixelColor(10, 10).red() <= 136
    assert on16_img.copy(0, 0, 110, 70) != off16_img.copy(0, 0, 110, 70)
    assert on16_img.copy(110, 70, 110, 70) == off16_img.copy(110, 70, 110, 70)
    dlg.close()


def test_agreement_default_checked_and_atomic_zero_deduction_errors(qapp, tmp_path):
    client = FakeGalleryClient()
    dlg = GalleryHubDialog(client=client, state_store=FakeStateStore(), initial_tab=2)
    assert dlg.agreement_check.isChecked() is True
    dlg.add_publish_files([_write_test_png(tmp_path / "shot.png")])
    assert dlg.publish_btn.isEnabled() is True
    dlg.agreement_check.setChecked(False)
    assert dlg.publish_btn.isEnabled() is False
    dlg.agreement_check.setChecked(True)
    assert dlg.publish_btn.isEnabled() is True

    assert dlg.advanced_exif_panel.isHidden() is True
    dlg.advanced_exif_toggle.setChecked(True)
    assert dlg.advanced_exif_panel.isHidden() is False
    dlg.set_manual_exif_override(0, "camera", "Nikon Z8")
    dlg.set_manual_exif_override(0, "lens", "105mm MC")

    for behavior in ("reject_nsfw", "upload_fail"):
        client.upload_behavior = behavior
        items = dlg.publish_all(wait=True)
        assert items[0].stage == "failed" and items[0].points_deducted is False
        assert "0 points deducted" in items[0].status_message
    assert client.upload_calls[0]["meta"]["exif"]["camera"] == "Nikon Z8"

    client.upload_behavior = "ok"
    items = dlg.publish_all(wait=True)
    assert items[0].stage == "done" and items[0].points_deducted is True and items[0].work_id.startswith("work-new-")
    dlg.close()


def test_terms_consent_and_safe_confirm_retry_zero_double_charge(qapp, tmp_path):
    terms_version = "2026-11-26"

    class ThreeStageClient:
        def __init__(self):
            self.terms_accepted: list[str] = []
            self.inspect_calls = 0
            self.put_calls = 0
            self.confirm_calls: list[tuple[str, str | None]] = []

        def get_config(self):
            return {"gallery_terms_version": terms_version}

        def update_profile(self, *, accept_gallery_terms_version=None, **_kwargs):
            if accept_gallery_terms_version is not None:
                self.terms_accepted.append(accept_gallery_terms_version)
            return {}

        def inspect_upload(self, _thumb_webp, meta):
            self.inspect_calls += 1
            assert self.terms_accepted == [terms_version] and meta["terms_version"] == terms_version
            return {
                "upload_id": "upl-safe-42",
                "upload_urls": {
                    "full": {"url": "https://r2.example/full", "headers": {"Content-Type": "image/webp"}},
                    "thumb": {"url": "https://r2.example/thumb", "headers": {"Content-Type": "image/webp"}},
                },
            }

        def put_presigned_webp(self, _url, _webp_bytes, *, headers=None, stage="uploading"):
            self.put_calls += 1

        def confirm_upload(self, upload_id: str, *, idempotency_key=None):
            self.confirm_calls.append((upload_id, idempotency_key))
            if len(self.confirm_calls) == 1:
                raise FakeGalleryError("timeout", points_deducted=None, stage="confirm", transient=True)
            if len(self.confirm_calls) == 2:
                raise FakeGalleryError("unauthorized", stage="confirm")
            return {"work": {"id": "work-confirmed-42"}, "points_balance": 400}

    store = FakeStateStore(accepted_terms="")
    store.config["gallery_terms_version"] = ""
    client = ThreeStageClient()
    dlg = GalleryHubDialog(client=client, state_store=store, initial_tab=2)
    dlg.show()
    dlg.add_publish_files([_write_test_png(tmp_path / "safe.png")])

    items = dlg.publish_all(wait=True)
    assert client.terms_accepted == [terms_version] and client.inspect_calls == 1 and client.put_calls == 2
    assert len(client.confirm_calls) == 1
    assert items[0].stage == "confirm_unknown" and items[0].points_deducted is None
    assert items[0].upload_id == "upl-safe-42" and items[0].idempotency_key
    first_idem = items[0].idempotency_key
    assert "no double charge" in items[0].status_message.lower()
    store.profile["points_balance"] = 0
    dlg._on_store_profile_changed(store.profile)
    assert not dlg.insufficient_points_label.isVisible()
    assert dlg.cost_hint_label.text() == t_gallery("gallery_publish_free_hint")

    items = dlg.publish_all(wait=True)
    assert items[0].stage == "confirm_unknown" and items[0].points_deducted is None
    items = dlg.publish_all(wait=True)
    assert client.inspect_calls == 1 and client.put_calls == 2
    assert client.confirm_calls == [("upl-safe-42", first_idem)] * 3
    assert items[0].stage == "done" and items[0].points_deducted is True and items[0].work_id == "work-confirmed-42"
    dlg.close()


def test_publish_owns_the_queue_until_background_upload_finishes(qapp, tmp_path):
    entered, release = Event(), Event()

    class SlowClient(FakeGalleryClient):
        def upload_work_atomic(self, *args, **kwargs):
            entered.set()
            assert release.wait(8)
            return super().upload_work_atomic(*args, **kwargs)

    client = SlowClient()
    dialog = GalleryHubDialog(client=client, state_store=FakeStateStore(), initial_tab=2)
    dialog.add_publish_files([_write_test_png(tmp_path / "stack.png")])
    dialog.show()
    dialog.publish_btn.click()
    try:
        assert entered.wait(5)
        dialog.agreement_check.setChecked(False)
        dialog.agreement_check.setChecked(True)
        assert not dialog.publish_btn.isEnabled() and not dialog.clear_files_btn.isEnabled()
        dialog.publish_all()
        dialog.clear_publish_queue()
        assert len(dialog.publish_queue) == 1
        assert not dialog.close() and dialog.isVisible()
    finally:
        release.set()
        assert dialog.wait_for_idle()
        dialog.close()
    assert len(client.upload_calls) == 1 and dialog.publish_queue[0].stage == "done"


def test_per_row_publish_isolation_and_per_image_exif_preservation(qapp, tmp_path):
    class FakeMediaHelper:
        def extract_exif_summary(self, src):
            return {
                "nikon.png": {"camera": "Nikon Z8", "lens": "105mm MC", "iso": "ISO 100"},
                "sony.png": {"camera": "Sony A7R V", "lens": "90mm Macro", "iso": "ISO 200"},
            }.get(os.path.basename(os.fspath(src)), {})

        def prepare_gallery_upload(self, src, *, attribution="", watermark_enabled=True):
            if os.path.basename(os.fspath(src)) == "corrupt.png":
                raise RuntimeError("corrupt image header")
            return {"thumb_webp": b"RIFFthumb", "main_webp": b"RIFFfull",
                    "width": 160, "height": 120, "exif": self.extract_exif_summary(src)}

    p_nikon = _write_test_png(tmp_path / "nikon.png")
    p_corrupt = tmp_path / "corrupt.png"
    p_corrupt.write_bytes(b"not-an-image")
    p_sony = _write_test_png(tmp_path / "sony.png")

    client = FakeGalleryClient()
    dlg = GalleryHubDialog(client=client, state_store=FakeStateStore(),
                           media_helper=FakeMediaHelper(), initial_tab=2)
    dlg.add_publish_files([p_nikon, p_corrupt, p_sony])
    dlg.publish_queue_list.setCurrentRow(0)
    dlg.set_manual_exif_override(0, "lens", "Custom 105mm")
    dlg.publish_queue_list.setCurrentRow(2)

    items = dlg.publish_all(wait=True)
    assert items[0].stage == "done" and items[1].stage == "failed" and items[2].stage == "done"
    assert items[1].points_deducted is False and "0 points deducted" in items[1].status_message
    assert len(client.upload_calls) == 2
    assert client.upload_calls[0]["meta"]["exif"]["camera"] == "Nikon Z8"
    assert client.upload_calls[0]["meta"]["exif"]["lens"] == "Custom 105mm"
    assert client.upload_calls[1]["meta"]["exif"]["camera"] == "Sony A7R V"
    assert client.upload_calls[1]["meta"]["exif"]["lens"] == "90mm Macro"
    dlg.close()


def test_gps_and_private_exif_stripped_before_inspect(qapp, tmp_path):
    class LeakyExifMediaHelper:
        def extract_exif_summary(self, _src):
            return {"camera": "OM-1", "lens": "90mm Macro", "iso": "ISO 200", "date_time": "2026:11:25 10:00:00",
                    "GPSLatitude": "37.7749", "GPSLongitude": "-122.4194", "gps": "37.77,-122.42",
                    "SerialNumber": "SN-SECRET-999", "Artist": "Private Real Name", "UserComment": "home backyard"}

        def prepare_gallery_upload(self, _src, *, attribution="", watermark_enabled=True):
            return {"thumb_webp": b"RIFFthumb", "main_webp": b"RIFFfull",
                    "width": 160, "height": 120, "exif": self.extract_exif_summary(_src)}

    seen_meta: list[dict[str, Any]] = []

    class InspectCaptureClient:
        def inspect_upload(self, _thumb, meta):
            seen_meta.append(meta)
            return {"upload_id": "upl-exif-1", "upload_urls": {
                "full": {"url": "https://r2.example/full", "headers": {}},
                "thumb": {"url": "https://r2.example/thumb", "headers": {}},
            }}

        def put_presigned_webp(self, _url, _data, *, headers=None, stage="uploading"):
            pass

        def confirm_upload(self, _uid, *, idempotency_key=None):
            return {"id": "work-exif-1"}

    dlg = GalleryHubDialog(client=InspectCaptureClient(), state_store=FakeStateStore(),
                           media_helper=LeakyExifMediaHelper(), initial_tab=2)
    dlg.add_publish_files([_write_test_png(tmp_path / "gps.png")])
    assert dlg.publish_all(wait=True)[0].stage == "done"
    assert seen_meta[0]["exif"] == {"camera": "OM-1", "lens": "90mm Macro", "iso": "ISO 200",
                                    "date_time": "2026:11:25 10:00:00"}
    dlg.close()


def test_my_showcase_download_toggle_rollback_and_delete(qapp):
    client = FakeGalleryClient()
    dlg = GalleryHubDialog(client=client, initial_tab=3)
    dlg.refresh_my_showcase()
    assert dlg.wait_for_idle() and len(dlg._my_works) == 1
    cb = dlg._my_work_checkboxes["mine-1"]
    assert cb.isChecked() is True

    client.update_work_error = "internal_error"
    cb.setChecked(False)
    assert dlg.wait_for_idle() and cb.isChecked() is True and dlg.my_showcase_status.text()

    client.update_work_error = None
    cb.setChecked(False)
    assert dlg.wait_for_idle() and cb.isChecked() is False and client.update_work_calls[-1] == ("mine-1", False)

    assert dlg._confirm_delete_my_work(dlg._my_works[0], skip_confirm=True) is True
    assert dlg.wait_for_idle() and client.deleted_works == ["mine-1"] and dlg._my_works == []
    dlg.close()


def test_author_showcase_privacy_restricted_and_follow_toggle(qapp):
    client = FakeGalleryClient()
    client.user_works_response = FakeGalleryError(
        "privacy_restricted",
        details={"profile": {"user_id": "u9", "nickname": "PrivateCreator", "badges": ["pioneer_creator"]},
                 "viewer_following": False},
    )
    dlg = AuthorShowcaseDialog("u9", client=client)
    assert dlg.wait_for_idle() and dlg.is_privacy_restricted is True
    assert dlg.privacy_empty_label.isVisibleTo(dlg) is True and dlg.name_label.text() == "PrivateCreator"
    assert dlg.follow_btn.isVisibleTo(dlg) is True

    dlg.follow_btn.click()
    assert dlg.wait_for_idle() and dlg.is_following is True and client.followed == ["u9"]
    dlg.follow_btn.click()
    assert dlg.wait_for_idle() and dlg.is_following is False and client.unfollowed == ["u9"]
    dlg.close()


def test_upload_prompt_and_honor_card_acknowledge_once(qapp):
    prompt = UploadPromptDialog()
    emitted = []
    prompt.upload_requested.connect(lambda: emitted.append(True))
    prompt.upload_btn.click()
    assert prompt.wants_upload is True and emitted == [True]

    acked: list[str] = []
    honor = HonorCardDialog({"id": "card-7d-2026w48", "author_nickname": "Ada", "period": "7d",
                             "rank": 1, "reward_points": 300, "work_title": "Emerald Beetle"},
                            on_acknowledge=acked.append)
    assert "Ada" in honor.congrats_label.text() and "#1" in honor.rank_label.text() and "300" in honor.reward_label.text()
    honor.close_btn.click()
    honor.close()
    assert acked == ["card-7d-2026w48"]


def test_pr264_model_interop_honor_card_nested_replies_and_report_kwarg(qapp, monkeypatch):
    @dataclass
    class Pr264HonorCard:
        card_id: str
        period: str = "1m"
        rank: int = 1
        work_title: str = "Crystal"
        points_awarded: int = 800

    acked: list[str] = []
    honor = HonorCardDialog(Pr264HonorCard("card-1m-1"), on_acknowledge=acked.append)
    assert honor.card_id == "card-1m-1" and "800" in honor.reward_label.text()
    honor.accept()
    assert acked == ["card-1m-1"]

    @dataclass
    class Pr264Comment:
        comment_id: str
        author_nickname: str
        content: str
        parent_id: str | None = None
        is_author_reply: bool = False
        replies: tuple = ()

    class StrictKwargReportClient:
        def __init__(self):
            self.reports: list[tuple[str, str, str | None]] = []

        def report_work(self, work_id: str, reason: str, *, detail: str | None = None):
            self.reports.append((work_id, reason, detail))

        def get_comments(self, _work_id: str):
            reply = Pr264Comment("c-reply-1", "Creator", "Thanks!", parent_id="c-top-1", is_author_reply=True)
            return {"items": [Pr264Comment("c-top-1", "Viewer", "Great stack!", replies=(reply,))]}

    client = StrictKwargReportClient()
    detail = WorkDetailDialog(
        {"id": "w-9", "title": "Spider", "author": {"user_id": "u-nested", "nickname": "NestedAuthor"},
         "full_url": "https://cdn.openfocus.top/w9_full.webp"},
        client=client, media_fetcher=lambda _u: _png_bytes((20, 100, 180)),
    )
    assert detail.wait_for_idle() and detail.author_btn.text() == "NestedAuthor"
    assert not detail.preview_label.pixmap().isNull() and detail.comments_list.count() == 2
    assert "Great stack!" in detail.comments_list.item(0).text()
    row1 = detail.comments_list.item(1).text()
    assert "↳" in row1 and "[Author]" in row1 and "Thanks!" in row1

    monkeypatch.setattr(ReportContentDialog, "exec", lambda _self: ReportContentDialog.DialogCode.Accepted)
    monkeypatch.setattr(ReportContentDialog, "selected_reason", property(lambda _self: "spam_advertising"))
    monkeypatch.setattr(ReportContentDialog, "detail_text", property(lambda _self: "promo link"))
    detail._on_report()
    assert detail.wait_for_idle() and client.reports == [("w-9", "spam_advertising", "promo link")]
    detail.close()


@pytest.mark.parametrize('badged', [False, True])
def test_work_detail_distinguishes_studio_badge_from_author_name(qapp, badged):
    detail = WorkDetailDialog({'id': 'w-studio', 'title': 'Photo', 'openfocus_badge': badged,
                               'author': {'user_id': 'u-studio', 'nickname': 'OpenFocus Studio'}})
    assert detail.author_btn.text() == 'OpenFocus Studio'
    badge = detail.findChild(QLabel, 'badgeOpenFocus')
    if badged:
        assert badge.text() == '◆' and badge.accessibleName() == 'OpenFocus Studio'
    else:
        assert badge is None
    detail.close()


@pytest.mark.parametrize("lang", ["de", "ru", "fr", "pl", "zh", "ja"])
def test_large_translated_layouts_render_cleanly_across_locales(qapp, lang):
    trans.set_language(lang)
    dlg = GalleryHubDialog()
    dlg.show()
    qapp.processEvents()
    assert dlg.width() > 0 and dlg.height() > 0
    for idx in range(dlg.tabs.count()):
        assert dlg.tabs.tabText(idx).strip()
    dlg.close()


def test_work_detail_dialog_passes_lang_and_renders_translated_comment_with_tooltip(qapp):
    requested, posted = [], []

    class _Client:
        def get_comments(self, work_id, *, cursor=None, limit=None, lang=None, danmaku=None):
            requested.append((work_id, lang))
            return {"items": [{"id": "c1", "author_nickname": "Kenji",
                               "content": "素晴らしいピント合成！ <b>&</b>", "src_lang": "ja",
                               "translated_content": "Awesome focus stack!", "translated_lang": "en"}]}

        def post_comment(self, work_id, content, parent_id=None, *, is_danmaku=None, client_lang=None):
            posted.append((work_id, content, parent_id, is_danmaku, client_lang))
            return {"comment": {"id": "c2", "author_nickname": "Me", "content": content}}

    dlg = WorkDetailDialog(
        work={"id": "w_tl", "title": "Beetle", "author_nickname": "Kenji", "likes_count": 3}, client=_Client())
    dlg.show()
    lw = dlg.findChild(QListWidget)
    wait_until(lambda: lw.count() > 0, qapp=qapp)
    assert requested and requested[0] == ("w_tl", "en") and lw.count() == 1
    item = lw.item(0)
    assert "Awesome focus stack!" in item.text() and "\U0001f310" not in item.text()
    assert item.toolTip().startswith("<qt>")
    assert "素晴らしいピント合成！ &lt;b&gt;&amp;&lt;/b&gt;" in item.toolTip()

    dlg.comment_input.setText("Great work!")
    dlg._submit_comment()
    wait_until(lambda: posted, qapp=qapp)
    assert posted[0] == ("w_tl", "Great work!", None, False, "en")
    dlg.close()


def test_work_detail_discards_pending_comments_in_previous_locale(qapp):
    english_request_started, release_english_request = Event(), Event()
    initial_comment = {"id": "c1", "author_nickname": "Kenji", "content": "素晴らしい！",
                       "src_lang": "ja", "translated_content": "Great!"}

    class Client:
        def get_comments(self, _work_id, *, lang=None):
            if lang == "en":
                english_request_started.set()
                assert release_english_request.wait(8)
                return {"items": [{**initial_comment, "translated_content": "Old response"}]}
            assert lang == "fr"
            return {"items": [{**initial_comment, "translated_content": "Superbe !"}]}

    detail = WorkDetailDialog({"id": "w1", "comments": [initial_comment]}, client=Client(), translation_mode="auto")
    try:
        assert english_request_started.wait(5)
        assert detail.comments_list.item(0).text() == "Kenji: Great!"
        trans.set_language("fr")
        assert detail.comments_list.item(0).text() == "Kenji: 素晴らしい！"
        assert not detail.comments_list.item(0).toolTip()

        wait_until(lambda: detail.comments_list.item(0).text() == "Kenji: Superbe !", qapp=qapp)
        release_english_request.set()
        assert detail.wait_for_idle()
        assert detail.comments_list.count() == 1 and detail.comments_list.item(0).text() == "Kenji: Superbe !"
    finally:
        release_english_request.set()
        detail.close()


def test_hub_updates_open_and_future_details_for_same_language_mode(qapp):
    work = {"id": "w1", "comments": [
        {"id": "parent", "author_nickname": "Camille", "content": "Magnifique !", "src_lang": "fr",
         "replies": [{"id": "reply", "author_nickname": "Alex", "content": "Agreed!", "src_lang": "en-US"}]},
        {"id": "unknown", "author_nickname": "Sam", "content": "👍"},
    ]}

    def rows(detail):
        return [detail.comments_list.item(i).text().strip() for i in range(detail.comments_list.count())]

    hub = GalleryHubDialog()
    hub.set_danmaku_translation_mode("original")
    hub.show()
    detail = hub.open_work_detail(work)
    try:
        assert rows(detail) == ["Camille: Magnifique !", "↳ Alex: Agreed!", "Sam: 👍"]
        hub.set_danmaku_translation_mode("same_language")
        assert rows(detail) == ["↳ Alex: Agreed!", "Sam: 👍"]
        trans.set_language("fr")
        assert rows(detail) == ["Camille: Magnifique !", "Sam: 👍"]
        future_detail = hub.open_work_detail(work)
        try:
            assert rows(future_detail) == rows(detail)
        finally:
            future_detail.close()
    finally:
        detail.close()
        hub.close()


def test_gallery_hub_displays_points_balance_and_dynamic_publish_cost(qapp, tmp_path):
    class _Store:
        def __init__(self):
            self.profile = {"user_id": "u1", "nickname": "Tester", "points_balance": 100}
            self.config = {"upload_cost_points": 100}

        def refresh_account_silently(self):
            return True

    img1, img2 = tmp_path / "shot1.png", tmp_path / "shot2.png"
    for p in (img1, img2):
        QImage(24, 24, QImage.Format.Format_RGB32).save(str(p))

    store = _Store()
    dlg = GalleryHubDialog(state_store=store, initial_tab=2)
    dlg.show()
    qapp.processEvents()
    assert "100" in dlg.hub_points_badge.text() and "100" in dlg.publish_balance_label.text()
    assert dlg.insufficient_points_label.isVisible() is False

    account_requests = []
    dlg.account_center_requested.connect(lambda: account_requests.append(True))
    dlg.hub_top_up_btn.setFocus()
    dlg.publish_title_edit.setFocus()
    QTest.keyClick(dlg.publish_title_edit, Qt.Key.Key_Return)
    assert not account_requests
    dlg.hub_top_up_btn.click()
    assert account_requests == [True]

    dlg.add_publish_files([str(img1)])
    qapp.processEvents()
    assert "100" in dlg.cost_hint_label.text() and dlg.insufficient_points_label.isVisible() is False

    dlg.add_publish_files([str(img2)])
    qapp.processEvents()
    assert "200" in dlg.cost_hint_label.text() and dlg.insufficient_points_label.isVisible() is True
    trans.set_language("de")
    dlg.resize(760, 560)
    qapp.processEvents()
    assert dlg.hub_top_up_btn.isVisible() and dlg.hub_top_up_btn.text() == t_gallery("gallery_hub_top_up_btn")
    assert dlg.insufficient_points_label.text() == t_gallery("gallery_publish_insufficient_points")

    store.config["upload_cost_points"] = 0
    dlg._on_store_config_changed(store.config)
    assert dlg.cost_hint_label.text() == t_gallery("gallery_publish_free_batch_summary", count=2)
    assert not dlg.insufficient_points_label.isVisible()
    dlg.close()


def test_discovery_square_nav_rail_search_inline_like_free_upload_and_boost_flows(qapp, tmp_path):
    store = FakeStateStore()
    store.profile["points_balance"] = 300
    client = FakeGalleryClient()
    dlg = GalleryHubDialog(client=client, state_store=store, media_fetcher=lambda _u: _png_bytes((60, 140, 190)))
    dlg.show()
    assert dlg.wait_for_idle()

    dl_clicks, acct_clicks = [], []
    dlg.downloads_folder_requested.connect(lambda: dl_clicks.append(True))
    dlg.account_center_requested.connect(lambda: acct_clicks.append(True))
    dlg.nav_buttons[2].click()
    assert dlg.tabs.currentIndex() == 2
    dlg.nav_buttons[0].click()
    assert dlg.tabs.currentIndex() == 0
    dlg.nav_downloads_btn.click()
    dlg.nav_account_btn.click()
    assert dl_clicks == [True] and acct_clicks == [True]

    dlg.search_input.setText("nonexistent-beetle-xyz")
    dlg._apply_search_query()
    assert dlg.wait_for_idle() and dlg._square_grid.count() == 1
    dlg.search_input.clear()
    dlg._apply_search_query()
    assert dlg.wait_for_idle()

    like_btn = dlg.findChild(QPushButton, "gallery_work_like_w1")
    assert like_btn is not None and "♡" in like_btn.text()
    like_btn.click()
    assert dlg.wait_for_idle() and "♥" in like_btn.text() and client.liked_works == ["w1"]

    store.profile["points_balance"] = 0
    dlg._on_store_profile_changed(store.profile)
    dlg.open_publish_with_image(_write_test_png(tmp_path / "free_shot.png"), title="Free Macro")
    assert dlg.tabs.currentIndex() == 2 and dlg.publish_free_badge.isVisible() is True
    assert dlg.boost_enable_check.isChecked() is False and dlg.insufficient_points_label.isVisible() is False

    dlg.boost_enable_check.setChecked(True)
    assert dlg.insufficient_points_label.isVisible() is True
    store.profile["points_balance"] = 500
    dlg._on_store_profile_changed(store.profile)
    assert dlg.insufficient_points_label.isVisible() is False
    items = dlg.publish_all(wait=True)
    assert items[0].stage == "done" and len(client.boost_calls) == 1
    assert client.boost_calls[0]["package_id"] == "boost_500"

    dlg.tabs.setCurrentIndex(3)
    assert dlg.wait_for_idle()
    dlg.findChild(QPushButton, "gallery_my_work_boost_mine-1").click()
    boost_dlg = dlg.findChild(BoostWorkDialog)
    assert boost_dlg is not None
    boost_dlg.tier_buttons["boost_100"].click()
    boost_dlg.confirm_btn.click()
    assert boost_dlg.wait_for_idle()
    assert client.boost_calls[-1]["work_id"] == "mine-1" and client.boost_calls[-1]["package_id"] == "boost_100"
    assert "100" in boost_dlg.status_label.text()

    client.boost_error = "boost_unavailable"
    boost_dlg.confirm_btn.click()
    assert boost_dlg.wait_for_idle()
    assert boost_dlg.status_label.text() == t_gallery("gallery_boost_unavailable")
    boost_dlg.close()
    dlg.close()


def test_hub_unwrap_envelopes_return_pressed_send_disable_append_and_theme(qapp):
    release_post, entered_post = Event(), Event()

    class EnvelopeClient(FakeGalleryClient):
        def get_work(self, work_id: str):
            return {"work": {"id": work_id, "title": "Wrapped Work", "author_id": "u-wrap",
                             "author_nickname": "WrapAuthor", "likes_count": 3}}

        def post_comment(self, work_id: str, content: str, **_kwargs):
            entered_post.set()
            release_post.wait(timeout=2.0)
            return {"comment": {"id": "c-wrapped-1", "work_id": work_id,
                                "author_nickname": "Commenter", "content": content}}

    client = EnvelopeClient()
    client.pages = {
        None: {"items": [{"id": "w-p1", "title": "Page 1"}], "next_cursor": "c2"},
        "c2": {"items": [{"id": "w-p2", "title": "Page 2"}], "next_cursor": None},
    }
    hub = GalleryHubDialog(client=client, state_store=FakeStateStore())
    hub.refresh_square()
    assert hub.wait_for_idle()
    card_p1 = hub._square_grid.itemAt(0).widget()
    assert card_p1 is not None

    hub.load_more_btn.click()
    assert hub.wait_for_idle() and hub._square_grid.itemAt(0).widget() is card_p1 and len(hub._square_works) == 2

    hub.open_work_by_id("w-remote-42")
    assert hub.wait_for_idle()
    detail = hub.findChild(WorkDetailDialog)
    assert detail is not None and detail.work_id == "w-remote-42"
    assert detail.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose) is True

    detail.comment_input.setText("Sharp wing veins!")
    detail.comment_input.returnPressed.emit()
    wait_until(entered_post.is_set, timeout=1.0, qapp=qapp)
    assert detail.send_comment_btn.isEnabled() is False
    release_post.set()
    assert detail.wait_for_idle() and detail.send_comment_btn.isEnabled() is True
    assert any("Commenter: Sharp wing veins!" in detail.comments_list.item(i).text()
               for i in range(detail.comments_list.count()))

    hub.apply_theme("light")
    assert hub._theme == "light" and detail._theme == "light"

    prompt = UploadPromptDialog(preview_source=np.full((80, 120, 3), 120, dtype=np.uint8))
    assert prompt.wait_for_idle() and prompt.preview_label is not None and not prompt.preview_label.pixmap().isNull()
    prompt.close()
    detail.close()
    hub.close()


def test_square_ad_cards_render_ad_badge_hide_social_controls_and_open_safe_https_only(qapp, monkeypatch):
    opened_urls: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        staticmethod(lambda qurl: opened_urls.append(qurl.toString()) or True))
    get_work_calls: list[str] = []

    class GuardedClient(FakeGalleryClient):
        def get_work(self, work_id: str):
            get_work_calls.append(work_id)
            return {"work": {"id": work_id, "title": "Should not be fetched"}}

    hub = GalleryHubDialog(client=GuardedClient(), state_store=FakeStateStore())
    ad_valid = GalleryWork.from_dict({
        "id": "ad_promo_1", "ad_id": "promo_1", "is_ad": True, "source_badge": "ad",
        "title": "Precision Macro Stage", "thumb_url": "https://cdn.openfocus.top/ad_stage.webp",
        "target_url": "https://openfocus.top/partners/stage", "placement": "square",
    })
    ad_bad_js = GalleryWork.from_dict({"id": "ad_bad_js", "ad_id": "bad_js", "is_ad": True,
                                       "title": "Unsafe JS Ad", "target_url": "javascript:alert(1)", "placement": "square"})
    ad_bad_http = GalleryWork.from_dict({"id": "ad_bad_http", "ad_id": "bad_http", "is_ad": True,
                                         "title": "Insecure HTTP Ad", "target_url": "http://insecure.example/promo",
                                         "placement": "square"})
    normal_work = GalleryWork.from_dict({"id": "w_real_1", "title": "Real Spider", "author_id": "u_2",
                                         "author_nickname": "SpiderFan", "likes_count": 9})
    hub.set_square_works([ad_valid, ad_bad_js, ad_bad_http, normal_work])

    ad_card = hub.findChild(QLabel, "badgeAd")
    assert ad_card is not None and ad_card.property("controlId") == "gallery_work_ad_badge_ad_promo_1"
    assert ad_card.text() == t_gallery("gallery_ad_badge")
    assert hub.findChild(QPushButton, "gallery_work_like_ad_promo_1") is None
    assert hub.findChild(QPushButton, "gallery_work_like_w_real_1") is not None

    ad_thumb_valid = _find_ctrl(hub._square_grid_host, "gallery_work_thumb_ad_promo_1")
    assert not [b for b in ad_thumb_valid.parentWidget().findChildren(QPushButton) if b.property("cardAuthor") is True]

    ad_thumb_valid.click()
    assert opened_urls == ["https://openfocus.top/partners/stage"] and hub.findChild(WorkDetailDialog) is None
    assert get_work_calls == []

    for bad_cid in ("gallery_work_thumb_ad_bad_js", "gallery_work_thumb_ad_bad_http"):
        _find_ctrl(hub._square_grid_host, bad_cid).click()
    assert opened_urls == ["https://openfocus.top/partners/stage"] and hub.findChild(WorkDetailDialog) is None

    assert hub.open_work_detail(ad_valid) is None
    assert opened_urls == ["https://openfocus.top/partners/stage"] * 2
    assert hub.open_work_detail({"id": "ad_raw_99", "title": "Raw Ad"}) is None
    assert hub.open_work_by_id("ad_unknown_404") is None
    assert hub.findChild(WorkDetailDialog) is None and get_work_calls == []
    hub.close()


def test_leaderboard_reward_text_shapes_and_boost_enabled_false_hides_all_boost_ui(qapp):
    store = FakeStateStore()
    store.config = GalleryConfig.from_dict({
        "boost_enabled": False,
        "leaderboard_rewards": {"weekly": [300, 200, 100], "monthly": [500, 300, 200], "yearly": [1500, 1000, 500]},
    })
    hub = GalleryHubDialog(client=FakeGalleryClient(), state_store=store)

    for period, alias, nums in (("7d", "weekly", ("300", "200", "100")),
                                ("1m", "monthly", ("500", "300", "200")),
                                ("1y", "yearly", ("1500", "1000", "500"))):
        txt = hub._leaderboard_reward_text(period)
        assert all(n in txt for n in nums) and hub._leaderboard_reward_text(alias) == txt

    trans.set_language("zh")
    zh_txt = hub._leaderboard_reward_text("7d")
    assert all(n in zh_txt for n in ("300", "200", "100", "积分"))
    trans.set_language("en")

    store.config = {"boost_enabled": False, "leaderboard_rewards": {
        "7d": {"first": 350, "second": 250, "third": 150}, "1m": {"first": 800}, "1y": 2000}}
    podium = hub._leaderboard_reward_text("7d")
    assert all(n in podium for n in ("350", "250", "150"))
    assert "800" in hub._leaderboard_reward_text("1m") and "2000" in hub._leaderboard_reward_text("1y")

    assert hub.publish_boost_card.isHidden() is True and hub.active_publish_boost_package() is None
    hub.set_my_works([{"id": "mine-1", "title": "My Beetle", "author_id": "user-self"}])
    my_boost_btn = hub.findChild(QPushButton, "gallery_my_work_boost_mine-1")
    assert my_boost_btn is not None and my_boost_btn.isHidden() is True
    assert hub.open_boost_dialog({"id": "mine-1", "title": "My Beetle"}) is None

    detail = hub.open_work_detail({"id": "mine-1", "title": "My Beetle", "author_id": "user-self"})
    assert detail is not None and detail.boost_btn.isHidden() is True and detail._open_boost_dialog() is None

    store.config["boost_enabled"] = True
    hub._on_store_config_changed(store.config)
    assert not hub.publish_boost_card.isHidden() and not my_boost_btn.isHidden() and not detail.boost_btn.isHidden()

    hub.boost_enable_check.setChecked(True)
    store.config["boost_enabled"] = False
    hub._on_store_config_changed(store.config)
    assert hub.publish_boost_card.isHidden() and not hub.boost_enable_check.isChecked()
    assert my_boost_btn.isHidden() and detail.boost_btn.isHidden()
    detail.close()
    hub.close()


def test_honor_card_period_localization_and_dynamic_catalogs_announcements(qapp, monkeypatch):
    card = {"id": "hc_weekly_1", "author_nickname": "Ada", "period": "weekly", "rank": 1, "points_awarded": 300}
    for lang, expected_fragment in (("en", "7 Days"), ("zh", "7 天榜")):
        trans.set_language(lang)
        honor = HonorCardDialog(card)
        assert expected_fragment in honor.rank_label.text() and "weekly" not in honor.rank_label.text()
        honor.close()
    trans.set_language("en")

    opened_urls: list[str] = []
    monkeypatch.setattr(QDesktopServices, "openUrl",
                        staticmethod(lambda qurl: opened_urls.append(qurl.toString()) or True))
    store = FakeStateStore()
    store.config = GalleryConfig.from_dict({
        "ai_tag_keys": ["insects", "amber_fossil"],
        "interest_catalog": [{"key": "insects", "labels": {"en": "Insects", "zh": "昆虫"}},
                             {"key": "amber_fossil", "labels": {"en": "Amber Fossil", "zh": "琥珀化石"}}],
        "report_reason_catalog": [
            {"key": "ai_generated", "labels": {"en": "Unmarked AI image", "zh": "未标注 AI 图像"}},
            {"key": "spam_advertising", "labels": {"en": "Spam / Ads", "zh": "垃圾广告"}},
        ],
        "announcements": [
            {"id": "ann_spring", "level": "info",
             "title": {"en": "Spring Contest", "zh": "春季大赛"},
             "body": {"en": "Share your best macro stack.", "zh": "分享你的微距佳作。"},
             "link_url": "https://openfocus.top/contest"},
            {"id": "ann_unsafe_link", "level": "notice",
             "title": {"en": "Maintenance Notice", "zh": "维护通知"},
             "body": {"en": "Brief upgrade tonight.", "zh": "今晚短时维护。"},
             "link_url": "javascript:alert(1)"},
        ],
    })
    hub = GalleryHubDialog(client=FakeGalleryClient(), state_store=store)
    assert set(hub.tag_chips.keys()) == {None, "insects", "amber_fossil"}
    assert hub.tag_chips["amber_fossil"].text() == "Amber Fossil" and hub.announcements_container.isHidden() is False
    hub.findChild(QPushButton, "gallery_announcement_link_ann_spring").click()
    assert opened_urls == ["https://openfocus.top/contest"]
    assert hub.findChild(QPushButton, "gallery_announcement_link_ann_unsafe_link") is None

    report_dlg = ReportContentDialog(report_reasons=store.config.report_reason_catalog)
    assert [(report_dlg.reason_combo.itemData(i), report_dlg.reason_combo.itemText(i))
            for i in range(report_dlg.reason_combo.count())] == [
        ("ai_generated", "Unmarked AI image"), ("spam_advertising", "Spam / Ads")]
    report_dlg.close()

    fallback_dlg = ReportContentDialog(report_reasons=[])
    assert fallback_dlg.reason_combo.count() == 7
    fallback_dlg.close()
    hub.close()


def test_square_refetches_all_on_removed_tag_and_disabling_boost_guards_open_dialog(qapp):
    class TagFeedClient(FakeGalleryClient):
        def get_feed(self, *, cursor=None, tag=None, sort="latest", source=None):
            self.feed_calls.append({"cursor": cursor, "tag": tag, "sort": sort, "source": source})
            wid = "unfiltered" if tag is None else "filtered"
            return {"items": [{"id": wid, "title": wid, "ai_tags": ["insects"]}], "next_cursor": None}

    store, client = _sync_store(), TagFeedClient()
    hub = GalleryHubDialog(client=client, state_store=store)
    boost_dlg = None
    try:
        apply_config_snapshot(store, {"boost_enabled": True, "interest_catalog": [{"key": "insects"}],
                                      "ai_tag_keys": ["insects", "other"]})
        apply_profile_snapshot(store, {"user_id": "qa", "points_balance": 5000})

        hub.tag_chips["insects"].click()
        assert hub.wait_for_idle() and client.feed_calls[-1]["tag"] == "insects"

        apply_config_snapshot(store, {"boost_enabled": True, "interest_catalog": [{"key": "minerals"}],
                                      "ai_tag_keys": ["minerals", "other"]})
        assert hub.tag_chips[None].isChecked() is True and hub.wait_for_idle()
        assert client.feed_calls[-1]["tag"] is None
        assert hub.findChild(QPushButton, "gallery_work_thumb_unfiltered") is not None

        hub.set_my_works([{"id": "my-work", "title": "My work", "author_id": "qa"}])
        hub.findChild(QPushButton, "gallery_my_work_boost_my-work").click()
        boost_dlg = hub.findChild(BoostWorkDialog)
        assert boost_dlg is not None and boost_dlg.isVisible() and boost_dlg.confirm_btn.isEnabled()

        apply_config_snapshot(store, {"boost_enabled": False})
        qapp.processEvents()
        assert hub.publish_boost_card.isHidden() is True and hub.open_boost_dialog({"id": "my-work"}) is None
        if not sip.isdeleted(boost_dlg) and boost_dlg.isVisible():
            boost_dlg.confirm_btn.click()
            assert boost_dlg.wait_for_idle()
        assert client.boost_calls == []
    finally:
        if boost_dlg is not None and not sip.isdeleted(boost_dlg):
            boost_dlg.close()
        hub.close()
        store.shutdown()


def test_work_detail_submits_dynamic_server_catalog_report_reason_via_gallery_client(qapp):
    reports: list[dict[str, Any]] = []
    reason = "misleading_caption"

    def transport(method, url, _h, body, _t):
        path = urlsplit(url).path
        if method == "POST" and path.endswith("/works/w-dyn/report"):
            reports.append(json.loads(body.decode("utf-8")))
            return HttpResponse(status=200, headers={}, body=b'{"ok": true}')
        if method == "GET" and path.endswith("/works/w-dyn/comments"):
            return HttpResponse(status=200, headers={}, body=b'{"items": []}')
        return HttpResponse(status=200, headers={}, body=b"{}")

    client = GalleryClient(token="tok", transport=transport)
    store = _sync_store(client)
    apply_config_snapshot(store, {
        "report_reasons": [reason],
        "report_reason_catalog": [{"key": reason, "labels": {"en": "Misleading caption", "zh": "误导性说明"}}],
    })
    detail = WorkDetailDialog({"id": "w-dyn", "title": "Sample"}, client=client, state_store=store)

    def _submit():
        dlg = QApplication.activeModalWidget()
        if isinstance(dlg, ReportContentDialog):
            btn = dlg.findChild(QPushButton, "btn_gallery_report_submit")
            if btn is not None:
                btn.click()
                return
        if dlg is not None:
            dlg.reject()

    try:
        QTimer.singleShot(0, _submit)
        detail.report_btn.click()
        assert detail.wait_for_idle() and [r["reason"] for r in reports] == [reason]
    finally:
        detail.close()
        store.shutdown()


def test_removed_tag_discards_inflight_square_pagination_page(qapp):
    old_page_started, release_old_page = Event(), Event()

    class RacyFeedClient(FakeGalleryClient):
        def get_feed(self, *, cursor=None, tag=None, sort="latest", source=None):
            self.feed_calls.append({"tag": tag, "cursor": cursor})
            if cursor == "old-page-2":
                old_page_started.set()
                assert release_old_page.wait(5)
                return {"items": [{"id": "old-page-item", "title": "Stale filtered page"}], "next_cursor": "old-page-3"}
            if tag == "insects":
                return {"items": [{"id": "old-first", "title": "Insects"}], "next_cursor": "old-page-2"}
            if cursor is None:
                return {"items": [{"id": "all-first", "title": "All works"}], "next_cursor": "all-page-2"}
            return {"items": [{"id": "all-second", "title": "More works"}], "next_cursor": None}

    store, feed = _sync_store(), RacyFeedClient()
    apply_config_snapshot(store, {"ai_tag_keys": ["insects", "other"]})
    hub = GalleryHubDialog(client=feed, state_store=store)
    try:
        hub.tag_chips["insects"].click()
        assert hub.wait_for_idle()
        hub.load_more_btn.click()
        assert old_page_started.wait(2)

        apply_config_snapshot(store, {"ai_tag_keys": ["minerals", "other"]})
        assert hub.tag_chips[None].isChecked() is True
        wait_until(lambda: hub.findChild(QPushButton, "gallery_work_thumb_all-first") is not None,
                   interval=0.005, qapp=qapp)
        release_old_page.set()
        assert hub.wait_for_idle()
        assert hub.findChild(QPushButton, "gallery_work_thumb_old-page-item") is None
        hub.load_more_btn.click()
        assert hub.wait_for_idle() and feed.feed_calls[-1] == {"tag": None, "cursor": "all-page-2"}
    finally:
        release_old_page.set()
        hub.close()
        store.shutdown()


def test_refresh_square_clears_stale_cursor_and_hides_load_more_while_inflight(qapp):
    first_page_requested, release_first_page = Event(), Event()
    calls: list[tuple[str | None, str | None]] = []

    class SlowResetFeed(FakeGalleryClient):
        def get_feed(self, *, cursor=None, tag=None, sort="latest", source=None):
            calls.append((tag, cursor))
            if tag == "insects":
                return {"items": [{"id": "insects-first", "title": "Insects"}], "next_cursor": "insects-page-2"}
            if cursor is None:
                first_page_requested.set()
                assert release_first_page.wait(5)
                return {"items": [{"id": "all-first", "title": "All"}], "next_cursor": "all-page-2"}
            return {"items": [{"id": "all-second", "title": "More"}], "next_cursor": None}

    store = _sync_store()
    apply_config_snapshot(store, {"ai_tag_keys": ["insects", "other"]})
    hub = GalleryHubDialog(client=SlowResetFeed(), state_store=store)
    try:
        hub.tag_chips["insects"].click()
        assert hub.wait_for_idle()
        assert not hub.load_more_btn.isHidden() and hub.load_more_btn.isEnabled()

        apply_config_snapshot(store, {"ai_tag_keys": ["minerals", "other"]})
        assert first_page_requested.wait(2)
        assert hub.load_more_btn.isHidden() and not hub.load_more_btn.isEnabled()
        hub.load_more_btn.click()

        release_first_page.set()
        assert hub.wait_for_idle() and (None, "insects-page-2") not in calls
        assert not hub.load_more_btn.isHidden() and hub.load_more_btn.isEnabled()
        hub.load_more_btn.click()
        assert hub.wait_for_idle() and calls[-1] == (None, "all-page-2")
    finally:
        release_first_page.set()
        hub.close()
        store.shutdown()
