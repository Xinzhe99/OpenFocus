"""Main-window Gallery & Light Community integration + openfocus ctl regression suite."""
from __future__ import annotations

import gc as py_gc
import io
import os
from pathlib import Path
from threading import Event
import threading
import time
import weakref

import cv2
import numpy as np
from PIL import Image
import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRectF, QSettings, QTimer, Qt
from PyQt6.QtGui import QContextMenuEvent, QImage, QMouseEvent, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog

from core.control.protocol import encode
from ui.control.server import ControlServer
from core.gallery_cache import resolve_gallery_download_dir
from core.gallery_state import GalleryComment, GalleryWork, apply_config_snapshot, apply_profile_snapshot
from ui.gallery_state_store import GalleryStateStore
from dialogs.advanced_settings import AdvancedSettingsDialog
from locales import trans
from locales.gallery_i18n import t_gallery
from tests._support import wait_until
from ui.control_surface import widget_tree
from utils import gallery_client as gc_mod
from utils.gallery_client import GalleryClient, GalleryClientError, HttpResponse
from utils.image_utils import imwrite_auto
from widgets.danmaku_overlay import DanmakuSettings
from widgets.magnifier_label import MagnifierLabel

_ORIG_REFRESH_CONFIG = GalleryStateStore.refresh_config
_ORIG_REFRESH_FEED = GalleryStateStore.refresh_feed
_ORIG_REFRESH_ACCOUNT = GalleryStateStore.refresh_account_silently


def _make_webp_bytes(color=(40, 120, 200), size=(64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="WEBP", quality=85)
    return buf.getvalue()


def _make_pixmap(color=Qt.GlobalColor.darkCyan, size=(96, 64)) -> QPixmap:
    img = QImage(size[0], size[1], QImage.Format.Format_RGB32)
    img.fill(color)
    return QPixmap.fromImage(img)


class _StubAccountClient:
    def __init__(self, signed_in: bool = True, user_id: str = "usr_alpha",
                 email: str = "alpha@example.com", tok: str = "tok_alpha"):
        self._signed_in = signed_in
        self._user_id = user_id
        self._email = email
        self._tok = tok

    def is_signed_in(self) -> bool:
        return self._signed_in

    def token(self, *, expected_owner=None, deadline=None):
        return self._tok if self._signed_in and expected_owner in (None, self._user_id) else None

    def current_user(self):
        if not self._signed_in:
            return None
        return {"user_id": self._user_id, "email": self._email, "nickname": self._user_id}


def _sign_in(window, user_id="usr_alpha", email="alpha@example.com", tok="tok_alpha", *, signed_in=True):
    account = _StubAccountClient(signed_in, user_id, email, tok)
    window._account_client = account
    window._refresh_account_action()
    return account


def _ctl_call(server: ControlServer, cmd: str, **args):
    return server.handle_line(encode({"id": "1", "cmd": cmd, "args": args, "token": server.token}), token=server.token)


def _wait_until(predicate, timeout: float = 3.0) -> None:
    wait_until(predicate, timeout=timeout, qapp=QApplication.instance())


@pytest.fixture
def integrated_window(qapp, monkeypatch, tmp_path):
    """Real OpenFocus window with sandboxed settings & zero live network calls."""
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("OPENFOCUS_LOG_DIR", str(tmp_path / "logs"))

    from core import developer_options as dev_opts, frame_storage
    from main import OpenFocus
    from ui import styles
    from utils import account_client, recovery, settings_store

    original_stylesheet = qapp.styleSheet()
    original_theme = styles.CURRENT_THEME
    original_language = trans.current_lang
    monkeypatch.setattr(frame_storage, "automatic_preflight_may_block", lambda: False)

    acct_cls = account_client.AccountClient

    def _sandbox_account_client():
        def _offline_request(*_a, **_k):
            raise account_client.AccountError("network")

        return acct_cls(store=account_client.TokenStore(path=tmp_path / "account-session"), request=_offline_request)

    if isinstance(acct_cls, type):
        monkeypatch.setattr(account_client, "AccountClient", _sandbox_account_client)

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.clear()
    settings.setValue("ui/first_run_done", "1")
    settings.setValue("updates/last_check_epoch", 9999999999)
    settings.setValue("rendering/ai_cpu_warning_dismissed", True)
    settings.setValue("gallery/cache_dir", str(tmp_path / "gallery_cache"))
    settings.setValue("gallery/download_dir", str(tmp_path / "gallery_downloads"))
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    monkeypatch.setattr(recovery, "_base_dir", lambda: str(tmp_path / "recovery"))
    monkeypatch.setenv("OPENFOCUS_CONTROL_FILE", str(tmp_path / "control.json"))

    dev_opts.save_developer_grant(
        dev_opts.DeveloperGrant(
            key_prefix="ofdev_test...", label="Integration Fixture",
            features=[dev_opts.FEATURE_COMMUNITY], verified_at="2026-11-27T00:00:00Z", server_validated=True,
        ),
        settings=settings,
    )
    dev_opts.set_developer_feature_enabled(dev_opts.FEATURE_COMMUNITY, True, settings=settings)
    monkeypatch.setattr(dev_opts, "revalidate_saved_developer_grant", lambda **_k: None)

    for method in ("refresh_config", "refresh_feed", "refresh_account_silently", "refresh_notifications"):
        monkeypatch.setattr(GalleryStateStore, method, lambda self, **k: False)

    window = OpenFocus()
    window.ask_load_scale = False
    window.load_scale_default = 1.0
    window.thread_count = 1
    window.use_gpu = False
    window.tile_enabled = False
    window.align_cache_enabled = False
    window.restore_last_stack = False
    window.set_alignment_method("none")
    window.show()
    qapp.processEvents()

    server = ControlServer(window, socket_name=f"OpenFocus-gallery-test-{os.getpid()}-{id(tmp_path)}")
    try:
        yield window, server, settings, tmp_path
    finally:
        server.close()
        window._force_quit = True
        window.source_manager.clear_image_stack()
        window.close()
        deadline = time.monotonic() + 5.0
        while window.isVisible() and time.monotonic() < deadline:
            QTest.qWait(10)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        styles.set_current_theme(original_theme)
        qapp.setStyleSheet(original_stylesheet)
        if trans.current_lang != original_language:
            trans.set_language(original_language)
        qapp.processEvents()


def test_top_level_account_and_gallery_menus_via_ctl_and_unread_dot(integrated_window, qapp):
    window, server, _settings, tmp_path = integrated_window
    gc = window.gallery_controller

    top_menus = [act.menu() for act in window.menuBar().actions() if act.menu() is not None]
    assert window.ui_objs["menu_account"] in top_menus and window.ui_objs["menu_gallery"] in top_menus

    res = _ctl_call(server, "ui.actions")
    assert res["ok"] is True
    keys = {item["key"] for item in res["result"]["actions"]}
    for expected in ("action_my_account", "action_message_box", "action_my_downloads",
                     "action_open_gallery", "action_gallery_showcase", "action_gallery_screensaver"):
        assert expected in keys

    opened_folders = []
    gc._folder_opener = lambda path: opened_folders.append(path) or True
    assert _ctl_call(server, "ui.trigger", key="action_my_downloads")["ok"] is True
    _wait_until(lambda: opened_folders == [str(tmp_path / "gallery_downloads")])

    assert _ctl_call(server, "ui.trigger", key="action_open_gallery")["ok"] is True
    _wait_until(lambda: gc.hub_dialog is not None and gc.hub_dialog.isVisible())
    assert gc.hub_dialog.tabs.count() == 4
    gc.hub_dialog.reject()
    qapp.processEvents()

    assert _ctl_call(server, "ui.trigger", key="action_message_box")["ok"] is True
    _wait_until(lambda: gc.account_dialog is not None and gc.account_dialog.isVisible())
    assert gc.account_dialog.tabs.currentIndex() == 1
    gc.account_dialog.reject()
    qapp.processEvents()

    apply_profile_snapshot(gc.state_store, {
        "user_id": "u1", "nickname": "MacroPro", "email": "macro@example.com",
        "unread_notifications_count": 3, "can_hide_gallery": True,
    })
    qapp.processEvents()
    account_menu, msg_action, gallery_menu = (
        window.ui_objs["menu_account"], window.ui_objs["action_message_box"], window.ui_objs["menu_gallery"])
    assert "\u25cf" in account_menu.title() and account_menu.property("hasUnreadDot") is True
    assert "\u25cf" in msg_action.text() and "(3)" in msg_action.text()
    assert "\u25cf" not in gallery_menu.title() and gallery_menu.property("hasUnreadDot") is False

    trans.set_language("zh")
    qapp.processEvents()
    assert account_menu.title().startswith(trans.t("menu_account")) and "\u25cf" in account_menu.title()
    assert "\u25cf" not in gallery_menu.title() and gallery_menu.title() == trans.t("menu_gallery")

    gc.update_unread_indicators(0)
    assert "\u25cf" not in account_menu.title() and "\u25cf" not in msg_action.text()


def test_showcase_startup_hide_result_and_upload_to_gallery(integrated_window, qapp):
    from ui.progress import is_waiting

    window, _server, _settings, _tmp_path = integrated_window
    gc = window.gallery_controller
    assert window.view_stack.currentIndex() == 0 and gc.is_showing_showcase() is False and gc.showcase_window is None

    gc.on_render_started()
    qapp.processEvents()
    assert window.view_stack.currentIndex() == 0 and gc.is_showing_showcase() is True
    assert gc.showcase_window is not None and gc.showcase_window.fusion_bar.isVisible() is True

    window.render_manager.on_render_stage("fusion")
    window.render_manager.on_render_progress(2, 5)
    assert gc.showcase_window.fusion_progress.maximum() == 5 and gc.showcase_window.fusion_progress.value() == 2
    assert "40%" in gc.showcase_window.lbl_fusion_status.text()
    assert gc.show_gallery_showcase(force=True) and gc.showcase_window.fusion_progress.value() == 2
    window.render_manager.on_render_stage("publish")
    assert is_waiting(gc.showcase_window.fusion_progress)
    assert gc.showcase_window.lbl_fusion_status.text() == trans.t("render_stage_publish")
    window.render_manager._hide_progress_bar()

    fused = np.full((64, 96, 3), 140, dtype=np.uint8)
    window.fusion_result = fused
    assert window.output_manager.display_specific_fusion_result(fused) is True
    gc.on_fusion_completed(fused, interactive=True)
    qapp.processEvents()
    assert window.view_stack.currentIndex() == 0 and gc.is_showing_showcase() is False

    gc.on_render_started()
    gc.showcase.open_danmaku_composer()
    qapp.processEvents()
    gc.on_fusion_completed(fused, interactive=True)
    qapp.processEvents()
    assert gc.is_showing_showcase() is True
    gc.showcase_window.btn_return.click()
    qapp.processEvents()
    assert gc.is_showing_showcase() is False

    actions_by_name = {act.objectName(): act for act in gc.build_result_context_menu(window.lbl_result_img).actions()}
    assert "action_upload_to_gallery" in actions_by_name and actions_by_name["action_upload_to_gallery"].isEnabled()
    actions_by_name["action_upload_to_gallery"].trigger()
    qapp.processEvents()
    _wait_until(lambda: gc.hub_dialog is not None and gc.hub_dialog.isVisible())
    hub = gc.hub_dialog
    assert hub.tabs.currentIndex() == 2 and len(hub._publish_queue) == 1 and hub._publish_queue[0].openfocus_badge is True
    hub.reject()
    qapp.processEvents()


def test_showcase_reopens_and_preserves_workspace_during_fusion(integrated_window, qapp):
    window, _server, _settings, _tmp_path = integrated_window
    gallery = window.gallery_controller
    gallery.show_gallery_showcase(force=True)
    showcase = gallery.showcase_window
    qapp.processEvents()
    assert showcase.showcase.slide_timer.isActive()

    showcase.close()
    gallery.show_gallery_showcase(force=True)
    qapp.processEvents()
    assert showcase.showcase.slide_timer.isActive()

    gallery.on_render_started()
    window.view_stack.setCurrentWidget(window.live_preview_page)
    showcase.btn_return.click()
    assert not showcase.isVisible() and window.view_stack.currentWidget() is window.live_preview_page
    gallery.on_render_ended()

    gallery.on_render_started()
    showcase.showcase.open_danmaku_composer()
    assert showcase.showcase.danmaku_overlay.is_composing()
    gallery.on_render_ended()
    assert showcase.isVisible() and not showcase.fusion_bar.isVisible()


def test_showcase_opens_automatically_with_current_fusion_progress(integrated_window, qapp):
    window, _server, _settings, _tmp_path = integrated_window
    gallery = window.gallery_controller
    assert gallery.set_auto_show_during_fusion(False) is True and gallery.auto_show_during_fusion() is True

    gallery.on_render_started()
    gallery.on_render_progress(2, 3, "Working")
    qapp.processEvents()
    showcase = gallery.showcase_window
    assert showcase is not None and showcase.isVisible()
    assert showcase.fusion_progress.maximum() == 3 and showcase.fusion_progress.value() == 2

    showcase.btn_return.click()
    assert not showcase.isVisible()
    gallery.on_fusion_completed(np.zeros((8, 8, 3), np.uint8), interactive=False)
    assert not showcase.isVisible() and not showcase.fusion_bar.isVisible()

    gallery.on_render_started()
    qapp.processEvents()
    assert showcase.isVisible()
    gallery.on_render_ended()


@pytest.mark.parametrize("first_open", ["cached-during-fusion", "uncached-during-fusion", "idle"])
def test_showcase_first_open_loads_a_single_remote_work(integrated_window, first_open):
    window, _server, _settings, _tmp_path = integrated_window
    gallery = window.gallery_controller
    url = "https://media.example/remote.webp"
    gallery.state_store._apply_feed(gallery.state_store._account_generation,
                                    [GalleryWork(work_id="remote", full_url=url, title="Remote image")])
    fetched, data = [], _make_webp_bytes()
    gallery._media_fetcher = lambda media_url: fetched.append(media_url) or data
    if first_open == "cached-during-fusion":
        assert gallery.disk_cache.put(url, data) is not None
    assert gallery.showcase_window is None
    if first_open == "idle":
        assert gallery.show_gallery_showcase(force=True)
        _wait_until(lambda: gallery.showcase.current_work.load_local_pixmap() is not None)
        assert fetched == [url]
    else:
        gallery.on_render_started()
        current = gallery.showcase.current_work
        assert current.load_local_pixmap() is not None
        assert current.id == "remote" if first_open == "cached-during-fusion" else current.id.startswith("builtin_")
        assert not fetched
        gallery.on_render_ended()


def test_danmaku_composer_pauses_and_resumes_slide_timer_and_screensaver(integrated_window, qapp):
    window, _server, _settings, _tmp_path = integrated_window
    assert window.gallery_controller.show_gallery_showcase(force=True) is True
    showcase = window.gallery_showcase_page
    showcase.set_works([
        {"id": "w1", "title": "Slide 1", "author_id": "a1", "author_nickname": "Alice",
         "pixmap": _make_pixmap(Qt.GlobalColor.red)},
        {"id": "w2", "title": "Slide 2", "author_id": "a2", "author_nickname": "Bob",
         "pixmap": _make_pixmap(Qt.GlobalColor.blue)},
    ])
    qapp.processEvents()
    assert showcase.slide_interval_sec == 5.0 and showcase.slide_timer.isActive() is True

    showcase.open_danmaku_composer()
    qapp.processEvents()
    # A delayed startup timer firing after the user opened showcase must not reset active slides or close the composer.
    window._gallery_start_timer.stop()
    window.gallery_controller.start(fetch_remote=False)
    qapp.processEvents()
    assert [w.id for w in showcase.works] == ["w1", "w2"]
    assert showcase.is_slideshow_paused() and "danmaku_compose" in showcase.active_pause_reasons()
    assert not showcase.slide_timer.isActive()

    showcase.close_danmaku_composer()
    qapp.processEvents()
    assert not showcase.is_slideshow_paused() and showcase.slide_timer.isActive()

    showcase.open_danmaku_composer()
    qapp.processEvents()
    showcase.danmaku_overlay.composer.input_edit.setText("Sharp stack!")
    showcase.danmaku_overlay.composer.btn_send.click()
    qapp.processEvents()
    assert not showcase.is_slideshow_paused() and showcase.slide_timer.isActive()

    scr = window.gallery_controller.open_screensaver()
    assert scr is not None
    qapp.processEvents()
    assert scr.isVisible() and bool(scr.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
    assert bool(scr.windowFlags() & Qt.WindowType.FramelessWindowHint)
    closed_events = []
    scr.closed.connect(lambda: closed_events.append(True))
    QTest.keyClick(scr, Qt.Key.Key_Escape)
    _wait_until(lambda: not scr.isVisible())
    assert closed_events == [True]


def test_fusion_busy_session_fence_and_no_can_hide_gallery_in_ui(integrated_window, qapp, monkeypatch):
    window, _server, _settings, _tmp_path = integrated_window
    gc = window.gallery_controller

    fetched_urls = []
    gc._media_fetcher = lambda url: fetched_urls.append(url) or _make_webp_bytes()
    gc.set_fusion_busy(True)
    gc.showcase.set_works([
        {"id": "cached_1", "title": "Cached", "pixmap": _make_pixmap()},
        {"id": "remote_2", "title": "Remote", "image_url": "https://cdn.example.com/r2.webp"},
    ])
    assert gc.fusion_busy and gc.state_store.fusion_busy and gc.showcase.fusion_busy and gc.showcase.prefetch_paused
    assert gc._prefetch_work_image("remote_2") is False and fetched_urls == []

    gc.set_fusion_busy(False)
    assert not gc.fusion_busy and not gc.state_store.fusion_busy and not gc.showcase.fusion_busy

    call_order = []
    orig_clear = gc.state_store.clear_account_state
    monkeypatch.setattr(gc.state_store, "clear_account_state", lambda: call_order.append("clear_account_state") or orig_clear())
    monkeypatch.setattr(gc.state_store, "refresh_account_silently", lambda **k: call_order.append("refresh_account_silently") or True)

    user_a = _StubAccountClient(True, "user_a", "a@example.com", "tok_a")
    user_b = _StubAccountClient(True, "user_b", "b@example.com", "tok_b")
    window._account_client = user_a
    gc.sync_account_session(user_a)
    apply_profile_snapshot(gc.state_store, {"user_id": "user_a", "nickname": "UserA",
                                            "unread_notifications_count": 4, "can_hide_gallery": True})
    assert gc.state_store.can_hide_gallery is True

    call_order.clear()
    window._account_client = user_b
    gc.sync_account_session(user_b)
    assert call_order[:2] == ["clear_account_state", "refresh_account_silently"]
    assert gc.state_store.profile is None and gc.state_store.unread_notifications_count == 0

    call_order.clear()
    signed_out = _StubAccountClient(False)
    window._account_client = signed_out
    gc.sync_account_session(signed_out)
    assert call_order == ["clear_account_state"]

    apply_profile_snapshot(gc.state_store, {"user_id": "user_b", "nickname": "UserB", "can_hide_gallery": True})
    assert gc.state_store.can_hide_gallery is True and "can_hide_gallery" not in (gc.state_store.ui_profile_dict() or {})

    acct_dlg = gc.open_account_center(0)
    qapp.processEvents()
    assert "can_hide_gallery" not in str(widget_tree(acct_dlg, max_depth=8)).lower()
    acct_dlg.reject()

    adv_dlg = AdvancedSettingsDialog(window)
    qapp.processEvents()
    assert "can_hide_gallery" not in str(widget_tree(adv_dlg, max_depth=8)).lower()
    adv_dlg.reject()
    adv_dlg.deleteLater()
    qapp.processEvents()


def test_webp_to_jpg_download_honor_card_upload_prompt_and_advanced_settings(integrated_window, qapp, tmp_path):
    window, _server, _settings, _root = integrated_window
    gc = window.gallery_controller

    webp_bytes = _make_webp_bytes(color=(20, 180, 90))
    gc._media_fetcher = lambda _url: webp_bytes
    gc.client.record_download = lambda _work_id: {"download_url": "https://cdn.example.com/beetle.webp"}
    revealed, downloaded = [], []
    gc._file_revealer = revealed.append
    gc.download_completed.connect(downloaded.append)

    gc.showcase.set_works([{
        "id": "dl_work_1", "title": "Beetle Macro", "author_id": "a1", "author_nickname": "MacroLab",
        "allow_download": True, "image_url": "https://cdn.example.com/beetle.webp", "pixmap": _make_pixmap(),
    }])
    assert gc.download_work("dl_work_1") is True
    _wait_until(lambda: len(downloaded) == 1)
    saved = Path(downloaded[0])
    assert saved.is_file() and saved.suffix.lower() == ".jpg"
    with Image.open(saved) as im:
        assert im.format == "JPEG"
    assert gc._reveal_button is not None and gc._reveal_button.isVisible()
    gc._reveal_button.click()
    assert revealed == [str(saved)]

    acked = []
    window._account_client = _StubAccountClient(True, "champ_1", "champ@example.com", "tok_champ")
    gc.client.ack_honor_card = lambda cid: acked.append(cid) or {"acknowledged": True}
    apply_profile_snapshot(gc.state_store, {
        "user_id": "champ_1", "nickname": "Champion",
        "pending_honor_cards": [{"card_id": "hc_7d_01", "badge_key": "top_7d", "period": "7d",
                                 "rank": 1, "work_id": "w_champ", "work_title": "Winning Stack", "points_awarded": 500}],
    })
    _wait_until(lambda: len(gc._honor_dialogs) == 1)
    gc._honor_dialogs[0].close_btn.click()
    _wait_until(lambda: acked == ["hc_7d_01"])

    fused = np.full((32, 32, 3), 200, dtype=np.uint8)
    apply_config_snapshot(gc.state_store, {"gallery_enabled": True, "upload_prompt_probability": 0.2,
                                           "gallery_terms_version": "2026-11-26"})
    assert gc.on_fusion_completed(fused, interactive=True) is None
    gc.allow_headless_upload_prompt = True
    assert gc.on_fusion_completed(fused, interactive=True, is_batch=True) is None

    prompt1 = gc.on_fusion_completed(fused, interactive=True, is_batch=False)
    assert prompt1 is not None and prompt1.isVisible()
    assert prompt1.upload_btn.text() == t_gallery("gallery_upload_prompt_upload")
    prompt1.dismiss_btn.click()
    qapp.processEvents()

    prompt2 = gc.on_fusion_completed(fused, interactive=True, is_batch=False)
    assert prompt2 is not None and prompt2.isVisible()
    prompt2.upload_btn.click()
    _wait_until(lambda: gc.hub_dialog is not None and gc.hub_dialog.isVisible())
    assert gc.hub_dialog.tabs.currentIndex() == 2 and len(gc.hub_dialog.publish_queue) == 1
    assert gc.hub_dialog.publish_queue[0].openfocus_badge is True
    gc.hub_dialog.reject()
    qapp.processEvents()

    gc.disk_cache.put("test_key_1", b"x" * 2048)
    assert gc.cache_usage_bytes() >= 2048
    adv = AdvancedSettingsDialog(window)
    adv.chk_danmaku_enabled.setChecked(False)
    adv.combo_danmaku_position.setCurrentIndex(adv.combo_danmaku_position.findData("bottom"))
    adv.spin_danmaku_font_size.setValue(22)
    adv.spin_danmaku_opacity.setValue(60)
    adv.combo_danmaku_density.setCurrentIndex(adv.combo_danmaku_density.findData("low"))
    assert not hasattr(adv, "chk_gallery_auto_show_fusion")

    custom_dl, custom_cache = tmp_path / "custom_dl", tmp_path / "custom_cache"
    adv.gallery_download_dir.setText(str(custom_dl))
    adv.gallery_cache_dir.setText(str(custom_cache))
    adv.spin_gallery_cache_limit.setValue(150)
    adv.btn_clear_gallery_cache.click()
    _wait_until(lambda: adv.btn_clear_gallery_cache.isEnabled(), timeout=5.0)
    assert gc.cache_usage_bytes() == 0

    adv._apply()
    assert adv.result() == QDialog.DialogCode.Accepted
    gc.show_gallery_showcase(force=True)
    live_dm = window.gallery_showcase_page.danmaku_overlay.settings
    assert live_dm.enabled is False and live_dm.position == "bottom" and live_dm.font_size == 22
    assert abs(live_dm.opacity - 0.60) < 0.01 and live_dm.density == "low"
    assert gc.auto_show_during_fusion() is True and gc.cache_max_mb() == 150
    assert resolve_gallery_download_dir(create=False) == custom_dl and gc.disk_cache.cache_dir == custom_cache
    adv.deleteLater()
    qapp.processEvents()

    gc.show_gallery_showcase(force=True)
    assert gc.is_showing_showcase() is True
    apply_config_snapshot(gc.state_store, {"gallery_enabled": False})
    qapp.processEvents()
    assert gc.is_showing_showcase() is False and window.view_stack.currentIndex() == 0


def test_16bit_fusion_and_export_zero_regression_with_gallery_mounted(integrated_window, tmp_path):
    from tests.test_control_channel import _load_stack_for_render, _wait_render

    window, server, _settings, _root = integrated_window
    gc = window.gallery_controller
    stack_dir = tmp_path / "stack16"
    stack_dir.mkdir()
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w]
    for idx in range(3):
        img = np.zeros((h, w, 3), dtype=np.uint16)
        band = slice(idx * 16, (idx + 1) * 16)
        pattern = (((xx + yy) % 2) * 50000 + 8000).astype(np.uint16)
        img[band, :, 0] = pattern[band, :]
        img[band, :, 1] = np.clip(pattern[band, :].astype(np.int32) + 4000, 0, 65535).astype(np.uint16)
        img[band, :, 2] = 30000
        imwrite_auto(str(stack_dir / f"frame_{idx:02d}.tif"), img)

    frames = _load_stack_for_render(server, stack_dir)
    assert frames["count"] == 3 and frames["dtype"] == "uint16", frames

    window.set_fusion_method("openfocus_a")
    reply = _ctl_call(server, "render.start", confirm=True)
    assert reply["ok"] and reply["result"]["started"], reply
    state = _wait_render(server, timeout=15.0)
    assert state["state"] == "done", state
    assert window.fusion_result is not None and window.fusion_result.dtype == np.uint16
    assert window.fusion_result.shape == (h, w, 3) and window.view_stack.currentIndex() == 0 and not gc.fusion_busy

    out_path = tmp_path / "fused_16bit.tif"
    reply = _ctl_call(server, "output.export", path=str(out_path))
    assert reply["ok"], reply
    assert out_path.is_file()
    reloaded = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)
    assert reloaded is not None and reloaded.dtype == np.uint16 and reloaded.shape == (h, w, 3)


def test_http_404_config_and_me_degrade_silently_and_preserve_local_account(integrated_window, qapp, monkeypatch):
    window, _server, _settings, _root = integrated_window
    gc = window.gallery_controller
    requested_paths = []

    local_account = _sign_in(window, "usr_local_404", "local@example.com", "tok_local_404")
    client_404 = GalleryClient(
        account_client=gc._account_proxy,
        transport=lambda _m, u, *_a: requested_paths.append(u) or HttpResponse(
            status=404, headers={}, body=b'{"error":"not_found"}'),
    )
    gc.client = gc.state_store._client = client_404
    gc.state_store._background_runner = lambda fn: fn()
    monkeypatch.setattr(GalleryStateStore, "refresh_config", _ORIG_REFRESH_CONFIG)
    monkeypatch.setattr(GalleryStateStore, "refresh_feed", _ORIG_REFRESH_FEED)
    monkeypatch.setattr(GalleryStateStore, "refresh_account_silently", _ORIG_REFRESH_ACCOUNT)

    sync_errors = []
    gc.state_store.sync_error.connect(lambda op, code: sync_errors.append((op, code)))
    assert gc.state_store.refresh_config(force_refresh=True) is True
    assert gc.state_store.refresh_feed() is True
    assert gc.state_store.refresh_account_silently(bypass_backoff=True) is True
    qapp.processEvents()

    assert any("/api/v1/config" in u for u in requested_paths)
    assert any("/api/v1/account/me" in u for u in requested_paths)
    assert ("config", "not_found") in sync_errors and ("account", "not_found") in sync_errors
    assert QApplication.activeModalWidget() is None

    assert window.view_stack.currentIndex() == 0 and gc.show_gallery_showcase(force=True) is True
    assert gc.is_showing_showcase() and any(w.id.startswith("builtin_") for w in window.gallery_showcase_page.works)
    gc.show_result_canvas()
    gc.allow_headless_upload_prompt = True
    assert gc.on_fusion_completed(np.zeros((8, 8, 3), np.uint8)) is None

    assert "local@example.com" in window.ui_objs["action_account"].text()
    acct_dlg = gc.open_account_center(0)
    qapp.processEvents()
    assert acct_dlg is not None and acct_dlg.isVisible() and "local@example.com" in acct_dlg.email_label.text()
    assert QApplication.activeModalWidget() is None
    hub = gc.open_gallery_hub(initial_tab=2)
    assert hub.hub_points_badge.text() == t_gallery("gallery_hub_points_badge", points="—")
    hub.reject()
    acct_dlg.reject()
    qapp.processEvents()

    local_account._signed_in = False
    window._refresh_account_action()
    qapp.processEvents()
    assert gc.state_store.profile is None and gc.state_store.unread_notifications_count == 0
    assert QApplication.activeModalWidget() is None


def test_account_switch_drops_queued_gallery_write_and_retires_old_account_view(integrated_window, monkeypatch):
    window, _server, _settings, _root = integrated_window
    gallery = window.gallery_controller
    _sign_in(window, "old", "old@example.com", "old-bearer")
    account = gallery.open_account_center()
    assert "old@example.com" in account.email_label.text()

    queued, writes = [], []
    monkeypatch.setattr(gallery._executor, "submit", queued.append)

    def transport(method, url, headers, _b, _t):
        if method == "POST" and url.endswith("/like"):
            writes.append((url.rsplit("/", 2)[-2], headers["Authorization"]))
        return HttpResponse(status=200, headers={}, body=b"{}")

    monkeypatch.setattr(gallery.client, "_transport", transport)
    gallery.showcase.like_toggled.emit("old-selection", True)
    _sign_in(window, "new", "new@example.com", "new-bearer")
    assert not account.isVisible()

    gallery.showcase.like_toggled.emit("new-selection", True)
    assert len(queued) == 2
    for operation in queued:
        operation()
    assert writes == [("new-selection", "Bearer new-bearer")]


def test_hub_balance_follows_publish_and_voucher_redeem(integrated_window, monkeypatch):
    window, _server, _settings, root = integrated_window
    gallery = window.gallery_controller
    _sign_in(window)
    store = gallery.state_store
    store.stop_polling()
    terms = "2026-11-26"
    apply_config_snapshot(store, {"gallery_terms_version": terms, "upload_cost_points": 100})
    balance = 250

    def get_me(**_kwargs):
        return {"user_id": "usr_alpha", "points_balance": balance, "gallery_terms_accepted_version": terms}

    def confirm(*_args, **_kwargs):
        nonlocal balance
        balance -= 100
        return {"work": {"id": "published"}, "points_balance": balance}

    def redeem(code):
        nonlocal balance
        assert code == "TEST-CODE"
        balance += 100
        return {"points_added": 100, "points_balance": balance}

    monkeypatch.setattr(GalleryStateStore, "refresh_account_silently", _ORIG_REFRESH_ACCOUNT)
    monkeypatch.setattr(gallery.client, "get_me", get_me)
    monkeypatch.setattr(gallery.client, "inspect_upload", lambda *_a: {
        "upload_id": "upload-points",
        "upload_urls": {"full": {"url": "https://media.example/full"}, "thumb": {"url": "https://media.example/thumb"}},
    })
    monkeypatch.setattr(gallery.client, "put_presigned_webp", lambda *_a, **_kw: None)
    monkeypatch.setattr(gallery.client, "confirm_upload", confirm)
    monkeypatch.setattr(gallery.client, "redeem_code", redeem)
    apply_profile_snapshot(store, get_me())
    hub = gallery.open_gallery_hub(initial_tab=2)
    paths = [root / f"points-{i}.png" for i in range(3)]
    for path in paths:
        assert imwrite_auto(str(path), np.full((48, 64, 3), 130, np.uint8))
    hub.add_publish_files([str(paths[0])])
    hub.publish_btn.click()
    _wait_until(lambda: hub.hub_points_badge.text() == t_gallery("gallery_hub_points_badge", points=150))
    hub.add_publish_files([str(path) for path in paths[1:]])
    assert hub.insufficient_points_label.isVisible()

    hub.hub_top_up_btn.click()
    account = gallery.account_dialog
    assert account is not None
    account.redeem_input.setText("TEST-CODE")
    account.redeem_btn.click()
    _wait_until(lambda: hub.hub_points_badge.text() == t_gallery("gallery_hub_points_badge", points=250))
    assert not hub.insufficient_points_label.isVisible()
    assert account.points_label.text() == t_gallery("account_center_points_value", points=250)
    account.reject()
    hub.reject()


@pytest.mark.parametrize("force", [False, True])
def test_close_waits_for_gallery_publish_receipt(integrated_window, monkeypatch, force):
    window, _server, _settings, root = integrated_window
    gallery = window.gallery_controller
    _sign_in(window)
    terms = "2026-11-26"
    apply_config_snapshot(gallery.state_store, {"gallery_terms_version": terms})
    apply_profile_snapshot(gallery.state_store, {"user_id": "usr_alpha", "gallery_terms_accepted_version": terms})
    entered, release = Event(), Event()
    receipts, authorization = [], []

    def transport(method, url, headers, _b, _t):
        if method == "POST" and url.endswith("/confirm"):
            authorization.append(headers.get("Authorization"))
            entered.set()
            assert release.wait(8)
            return HttpResponse(status=201, headers={}, body=b'{"work":{"id":"published-work"},"points_balance":150}')
        return HttpResponse(status=200, headers={}, body=b"{}")

    monkeypatch.setattr(gallery.client, "_transport", transport)
    monkeypatch.setattr(gallery.client, "inspect_upload", lambda *_a: {
        "upload_id": "upload-publish",
        "upload_urls": {"full": {"url": "https://media.example/full"}, "thumb": {"url": "https://media.example/thumb"}},
    })
    monkeypatch.setattr(gallery.client, "put_presigned_webp", lambda *_a, **_kw: None)
    path = root / "publish.png"
    assert imwrite_auto(str(path), np.full((48, 64, 3), 130, np.uint8))
    hub = window.open_gallery_hub(2)
    hub.add_publish_files([str(path)])
    hub.work_published.connect(receipts.append)
    hub.publish_btn.click()
    decisions = []

    def confirm(_key):
        decisions.append(window._project_edit_revision)
        return len(decisions) == 1

    def accept_work_prompt():
        box = QApplication.activeModalWidget()
        assert box.text() == trans.t("msg_quit_during_render")
        next(button for button in box.buttons() if button.text() == trans.t("btn_quit_anyway")).click()

    try:
        _wait_until(entered.is_set)
        assert window._has_work_in_flight()
        window._force_quit = force
        if not force:
            window._mark_project_dirty()
            monkeypatch.setattr(window, "_confirm_discard_project_changes", confirm)
            QTimer.singleShot(0, accept_work_prompt)
        assert not window.close()
        assert window.isVisible() and hub.isVisible() and not window.isEnabled() and not hub.isEnabled()
        assert not getattr(window.render_manager, "_closing", False)
        if not force:
            window._mark_project_dirty()
        assert not receipts
        release.set()
        if force:
            _wait_until(lambda: not window.isVisible())
        else:
            _wait_until(lambda: len(decisions) == 2)
            assert decisions[1] == decisions[0] + 1
            assert window.isVisible() and window.isEnabled() and hub.isEnabled()
            assert window._project_dirty and not window._shutting_down
            assert not getattr(window.render_manager, "_closing", False) and not window.render_queue.is_paused()
        assert [receipt["work"]["id"] for receipt in receipts] == ["published-work"]
        assert authorization == ["Bearer tok_alpha"]
    finally:
        release.set()


def test_gallery_download_paths_honor_permission_and_preserve_existing_files(integrated_window, monkeypatch):
    window, _server, _settings, root = integrated_window
    gallery = window.gallery_controller
    work = {"id": "work-download", "title": "Beetle", "allow_download": True}
    blocked = {"id": "work-denied", "title": "Private", "allow_download": True}
    gallery.showcase.set_works([dict(work, pixmap=_make_pixmap())])
    downloads = root / "gallery_downloads"
    downloads.mkdir(exist_ok=True)
    existing = downloads / "Beetle.jpg"
    existing.write_bytes(b"previous download")
    requests, fetched, saved, failed = [], [], [], []
    granted_url = "https://media.example/authorized.webp"
    webp = _make_webp_bytes()

    def transport(method, url, _h, _b, _t):
        if method == "POST" and url.endswith("/download"):
            requests.append(url.rsplit("/", 2)[-2])
            if "/work-denied/" in url:
                return HttpResponse(status=403, headers={}, body=b'{"error":"download_disabled"}')
            return HttpResponse(status=200, headers={}, body=b'{"download_url":"https://media.example/authorized.webp"}')
        return HttpResponse(status=200, headers={}, body=b"{}")

    monkeypatch.setattr(gallery.client, "_transport", transport)
    monkeypatch.setattr(gallery, "_media_fetcher", lambda url: fetched.append(url) or webp)
    gallery.download_completed.connect(saved.append)
    gallery.download_failed.connect(failed.append)

    gallery.showcase.download_requested.emit(work["id"])
    _wait_until(lambda: len(saved) == 1)
    hub = window.open_gallery_hub()
    detail = hub.open_work_detail(work)
    detail.download_btn.click()
    _wait_until(lambda: len(saved) == 2)
    assert requests == ["work-download", "work-download"] and fetched == [granted_url]
    assert [Path(path).name for path in saved] == ["Beetle_2.jpg", "Beetle_3.jpg"]
    assert existing.read_bytes() == b"previous download"
    for path in saved:
        with Image.open(path) as image:
            assert image.format == "JPEG"

    denied_detail = hub.open_work_detail(blocked)
    denied_detail.download_btn.click()
    _wait_until(lambda: len(failed) == 1)
    assert requests[-1] == "work-denied" and fetched == [granted_url] and len(saved) == 2
    assert not (downloads / "Private.jpg").exists()
    denied_detail.reject()
    detail.reject()
    hub.reject()


def test_magnifier_label_context_menu_single_emit_and_pan_roi_suppression(qapp):
    label = MagnifierLabel()
    label.resize(200, 150)
    label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
    label.set_display_pixmap(_make_pixmap(size=(200, 150)))

    emitted = []
    label.customContextMenuRequested.connect(lambda pt: emitted.append((pt.x(), pt.y())))

    def _send_right_mouse(event_type, pos):
        right = Qt.MouseButton.RightButton
        no_button = Qt.MouseButton.NoButton
        event = QMouseEvent(
            event_type,
            QPointF(pos),
            QPointF(label.mapToGlobal(pos)),
            no_button if event_type == QEvent.Type.MouseMove else right,
            no_button if event_type == QEvent.Type.MouseButtonRelease else right,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(label, event)

    def _send_mouse_ctx(pos):
        QApplication.sendEvent(label, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, label.mapToGlobal(pos)))

    try:
        # 1. Plain right-click + trailing platform QContextMenuEvent(Reason.Mouse): emits ONCE.
        p0 = QPoint(60, 60)
        _send_right_mouse(QEvent.Type.MouseButtonPress, p0)
        _send_right_mouse(QEvent.Type.MouseButtonRelease, p0)
        _send_mouse_ctx(p0)
        assert emitted == [(60, 60)]

        # A drag that returns to its starting point still suppresses the menu.
        emitted.clear()
        p1 = QPoint(90, 80)
        _send_right_mouse(QEvent.Type.MouseButtonPress, p0)
        _send_right_mouse(QEvent.Type.MouseMove, p1)
        _send_right_mouse(QEvent.Type.MouseMove, p0)
        _send_right_mouse(QEvent.Type.MouseButtonRelease, p0)
        _send_mouse_ctx(p0)
        assert emitted == []

        # A right-click outside the selected ROI exits without opening a menu.
        roi_exited = []
        label.roiModeExitRequested.connect(lambda: roi_exited.append(True))
        label.roi_mode = True
        label.set_roi_rect(QRectF(100, 90, 40, 30))
        _send_right_mouse(QEvent.Type.MouseButtonPress, p0)
        _send_right_mouse(QEvent.Type.MouseButtonRelease, p0)
        _send_mouse_ctx(p0)
        assert roi_exited == [True]
        assert label.get_roi_rect() is None
        assert emitted == []

        label.roi_mode = False
        emitted.clear()
        _send_mouse_ctx(p0)
        assert emitted == [(60, 60)]
    finally:
        label.close()
        label.deleteLater()
        qapp.processEvents()


def test_danmaku_translation_settings_and_controller_comment_language_sync(integrated_window, qapp):
    window, _server, _settings, _tmp_path = integrated_window
    gc = window.gallery_controller
    requested_langs = []

    def _mock_get_comments(work_id, *, cursor=None, limit=None, lang=None, danmaku=None):
        requested_langs.append((work_id, lang))
        translated = "きれいな深度合成" if lang == "ja" else "干净的景深合成"
        return {"items": [{"id": "c_remote", "work_id": work_id, "content": "Clean focus stack",
                           "src_lang": "en", "translated_content": translated,
                           "translated_lang": lang or "zh"}]}

    gc.client.get_comments = _mock_get_comments
    for mode in ("same_language", "auto"):
        adv = AdvancedSettingsDialog(window)
        assert adv.combo_danmaku_translation.findData("auto") >= 0
        adv.combo_danmaku_translation.setCurrentIndex(adv.combo_danmaku_translation.findData(mode))
        adv._apply()
        assert window.gallery_showcase_page.danmaku_overlay.settings.translation_mode == mode

    gc.set_fusion_busy(True)
    assert gc._fetch_work_comments("w_trans") is False
    gc.set_fusion_busy(False)

    trans.set_language("zh")
    qapp.processEvents()
    gc.state_store._feed_works = [GalleryWork.from_dict({
        "work_id": "w_trans", "title": "Trans Test", "full_url": "https://cdn.openfocus.top/w_trans.webp"})]
    gc._on_feed_changed(list(gc.state_store._feed_works))
    _wait_until(lambda: ("w_trans", "zh") in requested_langs)
    _wait_until(lambda: any(b.translated_content == "干净的景深合成"
                            for b in window.gallery_showcase_page.danmaku_overlay.active_bullets))

    trans.set_language("ja")
    gc.retranslate()
    _wait_until(lambda: ("w_trans", "ja") in requested_langs)
    _wait_until(lambda: any(b.translated_content == "きれいな深度合成"
                            for b in window.gallery_showcase_page.danmaku_overlay.active_bullets))


def test_showcase_discards_old_account_comment_response(integrated_window, monkeypatch):
    window, _server, _settings, _root = integrated_window
    gallery = window.gallery_controller
    monkeypatch.setattr(gallery.state_store, "refresh_account_silently", lambda: False)
    queued = []
    monkeypatch.setattr(gallery._executor, "submit", queued.append)
    monkeypatch.setattr(gallery, "_prefetch_work_image", lambda _work_id: False)

    responses = iter([
        {"items": [{"id": "old", "content": "old session", "viewer_vote": "up"}]},
        {"items": [{"id": "new", "content": "new session", "viewer_vote": "down",
                    "up_count": 4, "author": {"user_id": "writer", "nickname": "Macro Fan"}}]},
    ])
    monkeypatch.setattr(gallery.client, "get_comments", lambda *_a, **_kw: next(responses))

    def open_same_work(account_id):
        account = _StubAccountClient(True, account_id, f"{account_id}@example.com", account_id)
        window._account_client = account
        gallery.sync_account_session(account)
        work = GalleryWork.from_dict({"work_id": "shared-work", "title": "Focus stack"})
        gallery.showcase.set_works([work])
        queued.clear()
        assert gallery._fetch_work_comments(work.work_id)
        request, = queued
        return request

    old_request = open_same_work("old-account")
    new_request = open_same_work("new-account")
    old_request()
    assert gallery.showcase.current_work.comments == []
    new_request()
    comment, = gallery.showcase.current_work.comments
    assert (comment.id, comment.viewer_vote, comment.upvotes, comment.author_nickname) == (
        "new", "down", 4, "Macro Fan")


def test_showcase_keeps_pending_danmaku_across_language_fetch_and_reconciles_votes(integrated_window, monkeypatch):
    window, _server, _settings, _root = integrated_window
    gallery = window.gallery_controller
    account = _StubAccountClient(True, "writer", "writer@example.com", "writer")
    window._account_client = account
    monkeypatch.setattr(gallery.state_store, "refresh_account_silently", lambda: False)
    gallery.sync_account_session(account)
    queued = []
    monkeypatch.setattr(gallery._executor, "submit", queued.append)
    monkeypatch.setattr(gallery, "_prefetch_work_image", lambda _work_id: False)

    ordinary = {"id": "regular", "content": "Regular reply", "is_danmaku": False}
    floating = {"id": "floating", "content": "Older danmaku", "is_danmaku": True}
    requests, votes = [], []

    def get_comments(work_id, *, lang=None, danmaku=None):
        requests.append((work_id, danmaku))
        return {"items": [floating]} if danmaku else {"items": [ordinary], "next_cursor": "next"}

    def vote_comment(comment_id, vote):
        votes.append((comment_id, vote))
        return {"vote": vote, "up_count": int(vote == "up"), "down_count": 0}

    monkeypatch.setattr(gallery.client, "get_comments", get_comments)
    monkeypatch.setattr(gallery.client, "post_comment",
                        lambda wid, text, **_kw: {"comment": {"id": "posted", "work_id": wid,
                                                              "content": text, "is_danmaku": True}})
    monkeypatch.setattr(gallery.client, "vote_comment", vote_comment)
    gallery.state_store._apply_feed(gallery.state_store._account_generation,
                                    [GalleryWork.from_dict({"work_id": "w", "title": "Focus stack"})])
    assert not queued and gallery.show_gallery_showcase(force=True) and len(queued) == 1
    queued.pop(0)()
    assert requests == [("w", None), ("w", True)]
    assert {c.id for c in gallery.showcase.current_work.comments} == {"regular", "floating"}
    assert [i.comment_id for i in gallery.showcase.danmaku_overlay.active_bullets] == ["floating"]

    gallery.showcase.open_danmaku_composer()
    gallery.showcase.danmaku_overlay.comment_submitted.emit("New danmaku")
    gallery.apply_danmaku_settings(DanmakuSettings(translation_mode="original"), persist=False)
    post_request, language_request = queued
    queued.clear()
    language_request()
    assert any(i.content == "New danmaku" and i.comment_id.startswith("local-")
               for i in gallery.showcase.danmaku_overlay.active_bullets)
    post_request()

    overlay = gallery.showcase.danmaku_overlay
    assert overlay.open_popover_for("posted")
    assert not any(i.comment_id.startswith("local-") for i in overlay.active_bullets)
    overlay.popover.btn_upvote.click()
    queued.pop(0)()
    gallery.showcase.show_slide(0)
    assert overlay.open_popover_for("posted")
    overlay.popover.btn_upvote.click()
    queued.pop(0)()
    assert votes == [("posted", "up"), ("posted", "none")]


def test_shutdown_closes_visible_showcase_window(integrated_window, qapp):
    window, _server, _settings, _tmp_path = integrated_window
    gallery = window.gallery_controller
    assert gallery.show_gallery_showcase(force=True)
    qapp.processEvents()
    showcase = gallery.showcase_window
    assert showcase is not None and showcase.isVisible()
    gallery.shutdown()
    qapp.processEvents()
    assert not showcase.isVisible() and gallery.showcase_window is None


def test_controller_fluency_lifecycle_rollback_delete_screensaver_pause_and_theme(integrated_window, qapp, monkeypatch):
    window, _server, _settings, _root = integrated_window
    gallery = window.gallery_controller
    window._gallery_start_timer.stop()
    gallery.start(fetch_remote=False)

    assert gallery.show_gallery_showcase(force=True)
    showcase = gallery.showcase
    showcase.set_works([
        {"id": "w1", "title": "One", "pixmap": _make_pixmap(Qt.GlobalColor.red)},
        {"id": "w2", "title": "Two", "pixmap": _make_pixmap(Qt.GlobalColor.blue)},
    ])
    qapp.processEvents()
    scr = gallery.open_screensaver()
    assert scr is not None
    qapp.processEvents()
    assert showcase.is_slideshow_paused() and "screensaver" in showcase.active_pause_reasons()
    assert showcase.danmaku_overlay._paused is True
    scr.exit_screensaver()
    _wait_until(lambda: not scr.isVisible())
    assert "screensaver" not in showcase.active_pause_reasons() and showcase.danmaku_overlay._paused is False

    gallery.sync_account_session(_StubAccountClient(False))
    showcase.show_slide(0)
    showcase.open_danmaku_composer()
    showcase.danmaku_overlay.comment_submitted.emit("Signed out comment")
    qapp.processEvents()
    assert gallery.state_store.danmaku_cooldown_remaining() == 0.0
    assert not any(getattr(c, "content", None) == "Signed out comment" or (isinstance(c, dict) and c.get("content") == "Signed out comment")
                   for c in showcase.current_work.comments)
    assert showcase.danmaku_overlay._toast_text == t_gallery("gallery_err_unauthorized")

    showcase._on_like_clicked()
    qapp.processEvents()
    assert showcase.current_work.viewer_liked is False and showcase.current_work.like_count == 0

    acct = _StubAccountClient(True, "usr_fluency", "f@example.com", "tok_f")
    window._account_client = acct
    gallery.sync_account_session(acct)
    queued = []
    orig_submit = gallery._executor.submit
    monkeypatch.setattr(gallery._executor, "submit", queued.append)
    monkeypatch.setattr(gallery.client, "post_comment", lambda *_a, **_k: (_ for _ in ()).throw(GalleryClientError("rate_limited")))
    monkeypatch.setattr(gallery.client, "like_work", lambda *_a, **_k: (_ for _ in ()).throw(GalleryClientError("forbidden")))
    deleted_ids = []
    monkeypatch.setattr(gallery.client, "delete_comment", lambda cid: deleted_ids.append(cid) or {"deleted": True})

    showcase.open_danmaku_composer()
    showcase.danmaku_overlay.comment_submitted.emit("Visit https://spam.example now")
    assert queued == [] and gallery.state_store.danmaku_cooldown_remaining() == 0.0
    assert showcase.danmaku_overlay._toast_text == t_gallery("gallery_err_content_rejected")

    showcase.open_danmaku_composer()
    showcase.danmaku_overlay.comment_submitted.emit("Valid focus stack")
    assert len(queued) == 1
    queued.pop(0)()
    qapp.processEvents()
    assert showcase.danmaku_overlay._toast_text == t_gallery("gallery_err_rate_limited") and showcase.current_work.comments == []

    showcase._on_like_clicked()
    assert showcase.current_work.viewer_liked is True and len(queued) == 1
    queued.pop(0)()
    qapp.processEvents()
    assert not showcase.current_work.viewer_liked and showcase.current_work.like_count == 0
    assert showcase.danmaku_overlay._toast_text == t_gallery("gallery_err_forbidden")

    cmt = GalleryComment(comment_id="cmt_del_1", work_id="w1", content="Delete me", can_delete=True)
    gallery._comments_cache[("w1", "en")] = (time.monotonic(), [cmt])
    showcase.set_work_comments("w1", [cmt])
    showcase.comment_deleted.emit("cmt_del_1")
    assert len(queued) == 1
    queued.pop(0)()
    qapp.processEvents()
    assert deleted_ids == ["cmt_del_1"] and gallery._comments_cache[("w1", "en")][1] == []
    assert showcase.current_work.comments == []

    monkeypatch.setattr(gallery._executor, "submit", orig_submit)
    is_main_thread_calls, main_ident = [], threading.get_ident()
    gc_mod.set_unmetered_network_checker(lambda: is_main_thread_calls.append(threading.get_ident()) or True)
    try:
        webp = _make_webp_bytes()
        gallery._media_fetcher = lambda _url: webp
        remote_works = [GalleryWork(work_id=wid, full_url=f"https://cdn.example/{wid}.webp", title=wid)
                        for wid in ("w_bg", "w_bg2", "w_bg3")]
        gallery.state_store._apply_feed(gallery.state_store._account_generation, remote_works)
        _wait_until(lambda: gallery.showcase.works[0].pixmap is not None)
        assert gallery._prefetch_work_image("w_bg3") is True
        _wait_until(lambda: gallery.showcase.works[2].pixmap is not None)
        assert all(tid != main_ident for tid in is_main_thread_calls)
    finally:
        gc_mod.set_unmetered_network_checker(None)

    refresh_calls = []
    monkeypatch.setattr(gallery.state_store, "refresh_account_silently", lambda **k: refresh_calls.append("acct") or True)
    monkeypatch.setattr(gallery.state_store, "refresh_notifications", lambda **k: refresh_calls.append("notif") or True)
    hub = gallery.open_gallery_hub(initial_tab=0)
    qapp.processEvents()
    assert refresh_calls.count("acct") == 1
    themed, mode_calls = [], []
    hub.apply_theme = themed.append
    gallery.apply_theme("light")
    assert themed == ["light"]
    hub.set_danmaku_translation_mode = mode_calls.append
    hub.reject()
    qapp.processEvents()
    assert gallery.hub_dialog is None
    gallery.danmaku_translation_mode_changed.emit("original")
    assert mode_calls == []

    refresh_calls.clear()
    acct_dlg = gallery.open_account_center(0)
    qapp.processEvents()
    assert refresh_calls.count("acct") == 1 and refresh_calls.count("notif") == 1
    acct_dlg.reject()
    qapp.processEvents()
    assert gallery.account_dialog is None

    class _ArrayHolder(np.ndarray):
        pass

    arr = np.zeros((16, 16, 3), dtype=np.uint8).view(_ArrayHolder)
    arr_ref = weakref.ref(arr)
    apply_config_snapshot(gallery.state_store, {
        "gallery_enabled": True, "upload_prompt_probability": 1.0, "gallery_terms_version": "2026-11-26"})
    gallery.allow_headless_upload_prompt = True
    prompt = gallery.on_fusion_completed(arr, interactive=True)
    del arr
    assert prompt is not None
    prompt.reject()
    qapp.processEvents()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()
    py_gc.collect()
    assert arr_ref() is None

    showcase_win = gallery.showcase_window
    assert showcase_win is not None and not hasattr(showcase_win, "auto_show_toggled")
    gallery.shutdown()
    assert gallery.showcase_window is None and gallery._closed is True


def test_shutdown_honor_dialog_teardown_error_logs_honor_dialog(integrated_window, monkeypatch):
    import controllers.gallery_controller as gc_mod

    window, _server, _settings, _tmp_path = integrated_window
    gallery = window.gallery_controller

    class _FailingHonorDialog(QDialog):
        def reject(self):
            raise RuntimeError("honor teardown boom")

    gallery._honor_dialogs.append(_FailingHonorDialog())
    logged = []
    monkeypatch.setattr(gc_mod._logger, "debug",
                        lambda msg, *args, **kwargs: logged.append(msg % args if args else str(msg)))
    gallery.shutdown()
    assert gallery._honor_dialogs == []
    assert any("honor dialog" in entry.lower() for entry in logged)
    assert all("_upload_prompt_dialog" not in entry for entry in logged)
