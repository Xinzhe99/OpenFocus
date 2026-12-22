"""Tests for core.gallery_state (models, circuit breaker, polling, danmaku, fusion-busy)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import QEvent
import pytest

from core import gallery_state as gs
from ui.gallery_state_store import GalleryStateStore
from tests._support import FakeClock
from utils import gallery_client as gc


def _json_response(data: dict[str, Any], status: int = 200) -> gc.HttpResponse:
    return gc.HttpResponse(status=status, headers={}, body=json.dumps(data).encode("utf-8"))


def _make_store(transport=None, *, sync=True, **client_kw):
    client = gc.GalleryClient(transport=transport, **({"token": "tok"} if "token_provider" not in client_kw else {}), **client_kw)
    runner = (lambda fn: fn()) if sync else client_kw.pop("background_runner", None)
    return GalleryStateStore(client=client, background_runner=runner)


def test_dataclasses_parse_contract_fields_and_fallbacks():
    cfg = gs.GalleryConfig.from_dict({
        "gallery_enabled": True, "slide_interval_sec": 7, "upload_prompt_probability": 0.35,
        "upload_cost_points": 100, "max_batch_upload": 10, "danmaku_max_chars": 50,
        "danmaku_cooldown_sec": 10, "report_daily_limit": 10, "comment_max_chars": 500,
        "nickname_max_chars": 32, "payment_region": "cn", "gallery_terms_version": "2026-11",
    })
    assert cfg.slide_interval_sec == 7 and cfg.payment_region == "cn" and cfg.gallery_terms_version == "2026-11"
    assert len(cfg.ai_tag_keys) == 13 and len(cfg.interest_keys) == 12

    profile = gs.AccountProfile.from_dict({
        "user_id": "u_42", "nickname": "StackMaster", "points_balance": 1250, "can_hide_gallery": True,
        "interests": ["insects", "minerals"],
        "privacy": {"show_gallery": True, "show_following": False, "show_followers": True},
        "badges": [{"badge_key": "pioneer_creator"}, {"badge_key": "top_7d"}],
        "pending_honor_cards": [{"card_id": "hc_7d_1", "badge_key": "top_7d", "period": "7d", "rank": 1, "points_awarded": 500}],
        "unread_notifications_count": 3, "gallery_terms_accepted_version": "2026-11",
        "follower_count": 88, "following_count": 12,
    })
    assert profile.can_hide_gallery is True
    ui_dict = profile.to_ui_dict()
    assert "can_hide_gallery" not in ui_dict
    assert ui_dict["points_balance"] == 1250 and ui_dict["followers_count"] == 88
    assert ui_dict["badges"] == ["pioneer_creator", "top_7d"]
    assert len(profile.pending_honor_cards) == 1 and profile.pending_honor_cards[0].badge_key == "top_7d"

    w1 = gs.GalleryWork.from_dict({
        "work_id": "w_1", "author": {"user_id": "u_1", "nickname": "Alice", "badges": ["featured_work"]},
        "full_url": "https://cdn.example/full.webp", "thumb_url": "https://cdn.example/thumb.webp",
        "ai_tags": ["botanical"], "source_badge": "following", "openfocus_badge": True,
        "watermark_enabled": True, "allow_download": False,
        "viewer_liked": True, "viewer_following": True, "likes_count": 42,
    })
    assert w1.author_nickname == "Alice" and w1.ai_tags == ("botanical",) and w1.tags == ("botanical",)
    assert w1.viewer_liked and w1.liked_by_me and w1.viewer_following and w1.author_followed_by_me
    assert w1.source_badge == "following" and w1.openfocus_badge and w1.watermark_enabled and not w1.allow_download

    w2 = gs.GalleryWork.from_dict({"id": "w_2", "tags": ["fungi"], "liked_by_me": True, "author_followed_by_me": True})
    assert w2.work_id == "w_2" and w2.ai_tags == ("fungi",) and w2.viewer_liked and w2.viewer_following

    c_top = gs.GalleryComment.from_dict({
        "id": "c_1", "content": "Sharp details!", "is_danmaku": True, "up_count": 7, "down_count": 2,
        "replies": [{"id": "c_2", "parent_id": "c_1", "content": "Thank you!", "is_author_reply": True}],
    })
    assert not c_top.is_reply and c_top.is_danmaku and (c_top.upvotes, c_top.downvotes) == (7, 2)
    assert len(c_top.replies) == 1 and c_top.replies[0].is_reply and not c_top.replies[0].is_danmaku

    note = gs.GalleryNotification.from_dict({
        "id": "n_1", "type": "work_downloaded", "read_at": 1795680000,
        "work_id": "w_1", "work_title": "Spider eyes", "payload": {"count": 5},
    })
    assert note.type == "work_downloaded" and note.params == {"count": 5}
    assert note.is_read and note.work_title == "Spider eyes"


def test_danmaku_validator_length_cooldown_and_sensitive_filter():
    clock = FakeClock(50.0)
    validator = gs.DanmakuValidator(max_chars=50, cooldown_sec=10.0, clock=clock)

    res = validator.validate("a" * 50, user_id="u1")
    assert res.ok and res.sanitized_text == "a" * 50
    res_long = validator.validate("a" * 51, user_id="u1")
    assert not res_long.ok and res_long.error_code == "danmaku_too_long"

    res_ml = validator.validate("  Great\nfocus\tstack!  ", user_id="u1")
    assert res_ml.ok and res_ml.sanitized_text == "Great focus stack!"

    res_reply = validator.validate("Nice!", user_id="u1", parent_id="cmt_1")
    assert not res_reply.ok and res_reply.error_code == "danmaku_reply_not_allowed"

    assert validator.validate("Visit https://spam.example now", user_id="u1").error_code == "content_rejected"
    assert validator.validate("free money click here to win", user_id="u1").error_code == "content_rejected"

    validator.record_sent(user_id="u1")
    clock.advance(4.0)
    cooled = validator.validate("Second comment", user_id="u1")
    assert not cooled.ok and cooled.error_code == "danmaku_cooldown"
    assert pytest.approx(cooled.retry_after_sec, abs=0.05) == 6.0
    assert validator.validate("From user 2", user_id="u2").ok is True
    clock.advance(6.1)
    assert validator.validate("Allowed again", user_id="u1").ok is True


def test_state_store_circuit_breaker_and_can_hide_gallery(qapp):
    calls: list[str] = []
    config_enabled = {"value": False}

    def transport(method, url, headers, body, timeout):
        calls.append(url)
        if url.endswith("/api/v1/config"):
            return _json_response({"gallery_enabled": config_enabled["value"], "slide_interval_sec": 6, "danmaku_max_chars": 40})
        if url.endswith("/api/v1/account/me"):
            return _json_response({
                "user_id": "u_9", "nickname": "QuietUser", "points_balance": 300, "can_hide_gallery": True,
                "pending_honor_cards": [{"card_id": "hc_1", "badge_key": "top_1m", "period": "1m", "rank": 1}],
                "unread_notifications_count": 2,
            })
        if url.endswith("/api/v1/gallery/feed"):
            return _json_response({"items": [{"work_id": "w_remote", "title": "Remote Work"}]})
        return _json_response({})

    store = _make_store(transport)
    enabled_events, honor_events = [], []
    store.gallery_enabled_changed.connect(enabled_events.append)
    store.honor_cards_pending.connect(honor_events.append)

    assert store.refresh_config(force_refresh=True) is True
    assert store.gallery_enabled is False and enabled_events == [False]
    assert not store.can_remote_fetch() and store.effective_showcase_works() == []

    before_calls = len(calls)
    assert not store.refresh_feed() and not store.refresh_account_silently() and len(calls) == before_calls

    config_enabled["value"] = True
    assert store.refresh_config(force_refresh=True) is True
    assert store.gallery_enabled and enabled_events == [False, True]
    assert store.config.slide_interval_sec == 6 and store.danmaku_validator.max_chars == 40

    assert store.refresh_account_silently() is True
    assert store.can_hide_gallery and store.profile is not None and store.profile.can_hide_gallery
    ui_profile = store.ui_profile_dict()
    assert ui_profile is not None and "can_hide_gallery" not in ui_profile
    assert len(honor_events) == 1 and honor_events[0][0].card_id == "hc_1"
    store.shutdown()


def test_state_store_fusion_busy_pauses_fetches_and_resumes_deferred_poll(qapp):
    calls: list[str] = []

    def transport(method, url, headers, body, timeout):
        calls.append(url)
        if url.endswith("/api/v1/config"):
            return _json_response({"gallery_enabled": True, "slide_interval_sec": 5})
        if url.endswith("/api/v1/account/me"):
            return _json_response({"user_id": "u_1", "nickname": "User", "points_balance": 500})
        if url.endswith("/api/v1/gallery/feed"):
            return _json_response({"items": [{"work_id": "w_1", "title": "Macro"}]})
        return _json_response({})

    is_unmetered = {"value": True}
    store = _make_store(transport, network_checker=lambda: is_unmetered["value"])
    busy_events: list[bool] = []
    store.fusion_busy_changed.connect(busy_events.append)

    assert store.poll_interval_ms() == 300_000
    store.set_poll_interval_sec(600)
    assert store.poll_interval_ms() == 600_000
    store.set_poll_interval_sec(10)
    assert store.poll_interval_ms() == 300_000

    is_unmetered["value"] = False
    assert store.can_remote_fetch() and not store.can_prefetch_media()
    is_unmetered["value"] = True
    assert store.can_prefetch_media()

    store.set_fusion_busy(True)
    assert busy_events == [True] and not store.can_remote_fetch() and not store.can_prefetch_media()
    assert not store.refresh_config(force_refresh=True) and not store.refresh_feed() and not store.refresh_account_silently()
    store._on_poll_tick()
    assert calls == []

    store.set_fusion_busy(False)
    assert busy_events == [True, False]
    assert any(u.endswith("/api/v1/config") for u in calls) and any(u.endswith("/api/v1/account/me") for u in calls)
    store.shutdown()


def test_state_store_offline_builtin_fallback_and_silent_degradation(qapp):
    def failing_transport(*_args):
        raise gc.GalleryClientError("network_error", "Offline")

    store = _make_store(failing_transport)
    errors: list[tuple[str, str]] = []
    store.sync_error.connect(lambda op, code: errors.append((op, code)))

    works = store.effective_showcase_works()
    assert len(works) >= 1 and all(w.is_builtin_fallback and w.openfocus_badge for w in works)
    assert any(w.local_path and Path(w.local_path).is_file() for w in works)
    assert store.refresh_feed(bypass_backoff=True) is True
    assert ("feed", "network_error") in errors and store.effective_showcase_works() == works

    empty_fallback = gs.build_builtin_fallback_works(assets_dir=Path(os.devnull))
    assert len(empty_fallback) == 1 and empty_fallback[0].is_builtin_fallback is True
    store.shutdown()


def test_state_store_worker_can_finish_after_qt_destruction(qapp):
    started, finish = Event(), Event()
    pending, errors = [], []

    def transport(*_args):
        started.set()
        assert finish.wait(5)
        return _json_response({"gallery_enabled": True})

    def run():
        try:
            pending[0]()
        except Exception as exc:
            errors.append(exc)

    store = GalleryStateStore(client=gc.GalleryClient(token="tok", transport=transport), background_runner=pending.append)
    store.start_polling()
    assert store.refresh_config(force_refresh=True)
    worker = Thread(target=run)
    worker.start()
    try:
        assert started.wait(5)
        store.deleteLater()
        qapp.sendPostedEvents(store, QEvent.Type.DeferredDelete)
        assert sip.isdeleted(store)
    finally:
        finish.set()
        worker.join(5)
    assert not worker.is_alive() and errors == []


def test_scheduled_gallery_poll_respects_backoff_and_stop(qapp):
    clock = FakeClock(100.0)
    paths = []
    client = gc.GalleryClient(
        token="tok",
        transport=lambda _m, url, *_a: (paths.append(url.removeprefix(gc.BASE_URL)), _json_response({}))[1],
        clock=clock,
    )
    client.backoff.record_failure("rate_limited", retry_after=15)
    store = GalleryStateStore(client=client, background_runner=lambda work: work())
    store.start_polling(immediate=True)
    assert paths == []

    store.set_fusion_busy(True)
    store.start_polling(immediate=True)
    store.stop_polling()
    clock.advance(16)
    store.set_fusion_busy(False)
    assert paths == []

    store.start_polling(immediate=True)
    assert paths == [gc.ROUTES["config"], gc.ROUTES["me"]]
    store.shutdown()


def test_points_refresh_supersedes_an_earlier_profile_read(qapp):
    running, release = Event(), Event()
    tasks = []
    balances = iter((100, 200))

    def transport(*_args):
        balance = next(balances)
        if balance == 100:
            running.set()
            assert release.wait(5)
        return _json_response({"user_id": "u", "points_balance": balance})

    store = GalleryStateStore(gc.GalleryClient(token="tok", transport=transport), background_runner=tasks.append)
    assert store.refresh_account_silently()
    worker = Thread(target=tasks.pop())
    worker.start()
    try:
        assert running.wait(5)
        store.refresh_account_after_points_change()
        tasks.pop()()
    finally:
        release.set()
        worker.join(timeout=5)
    assert not worker.is_alive()
    qapp.processEvents()
    assert store.profile.points_balance == 200
    store.shutdown()


@pytest.mark.parametrize("retired_request_fails", [False, True])
def test_retired_gallery_responses_cannot_replace_new_session(qapp, retired_request_fails):
    release, requested, pending = Event(), Queue(), []
    token = "retired"

    def transport(method, url, headers, body, timeout):
        _, user = headers["Authorization"].split()
        operation = url.rsplit("/", 1)[-1]
        if user == "retired":
            requested.put(operation)
            assert release.wait(10)
            if retired_request_fails:
                raise gc.GalleryClientError("unauthorized", status=401)
        if operation == "me":
            return _json_response({"user_id": user, "nickname": user})
        if operation == "notifications":
            return _json_response({"items": [{"notification_id": f"notice-{user}"}]})
        return _json_response({"items": [{"work_id": f"work-{user}"}]})

    store = GalleryStateStore(gc.GalleryClient(token_provider=lambda: token, transport=transport), background_runner=pending.append)
    errors = []
    store.sync_error.connect(lambda *args: errors.append(args))
    refreshes = (store.refresh_account_silently, store.refresh_notifications, store.refresh_feed)
    for refresh in refreshes:
        assert refresh()
    workers = [Thread(target=run) for run in pending]
    pending.clear()
    for worker in workers:
        worker.start()
    try:
        assert {requested.get(timeout=5) for _ in workers} == {"me", "notifications", "feed"}
        store.clear_account_state()
        token = "replacement"
        for refresh in refreshes:
            assert refresh()
        for run in pending:
            run()
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=5)
            assert not worker.is_alive()

    qapp.processEvents()
    assert errors == [] and store.profile.user_id == "replacement"
    assert [n.notification_id for n in store.notifications] == ["notice-replacement"]
    assert [w.work_id for w in store.feed_works] == ["work-replacement"]
    store.clear_account_state()
    assert store.profile is None and store.notifications == [] and store.feed_works == []
    store.shutdown()


def test_gallery_comment_translation_and_builtin_exif():
    c = gs.GalleryComment.from_dict({
        "comment_id": "cmt_1", "work_id": "wrk_1", "content": "Clean antennae!",
        "src_lang": "en-US", "translated_content": "触角很清晰！", "translated_lang": "zh_CN",
    })
    assert (c.src_lang, c.translated_content, c.translated_lang) == ("en", "触角很清晰！", "zh")
    c_plain = gs.GalleryComment.from_dict({"comment_id": "cmt_2", "content": "Legacy comment"})
    assert (c_plain.src_lang, c_plain.translated_content, c_plain.translated_lang) == ("", "", "")

    works = gs.build_builtin_fallback_works()
    assert works and all("openfocus" not in str(w.exif.get("camera", "") or "").lower() for w in works)


def test_state_store_syncs_unread_notifications_and_uses_bounded_executor(qapp):
    from concurrent.futures import ThreadPoolExecutor

    store = GalleryStateStore(client=gc.GalleryClient(token="tok"))
    try:
        assert isinstance(store._executor, ThreadPoolExecutor) and store._executor._max_workers == 2
        gs.apply_profile_snapshot(store, {"user_id": "u1", "nickname": "Macro", "unread_notifications_count": 5})
        assert store.unread_notifications_count == 5

        emitted = []
        store.notifications_changed.connect(lambda items, count: emitted.append((len(items), count)))
        notes = [
            gs.GalleryNotification(notification_id="n1", type="work_liked", is_read=False),
            gs.GalleryNotification(notification_id="n2", type="user_followed", is_read=False),
            gs.GalleryNotification(notification_id="n3", type="points_recharged", is_read=True),
        ]
        store._apply_notifications(store._account_generation, notes)
        assert store.unread_notifications_count == 2 and store.profile.unread_notifications_count == 2 and emitted[-1] == (3, 2)

        assert store.mark_notifications_read_local(ids=["n1"]) == 1
        assert store.unread_notifications_count == 1 and store.profile.unread_notifications_count == 1
        assert store.notifications[0].is_read and emitted[-1] == (3, 1)

        assert store.mark_notifications_read_local(all=True) == 0
        assert store.unread_notifications_count == 0 and store.profile.unread_notifications_count == 0
        assert all(item.is_read for item in store.notifications) and emitted[-1] == (3, 0)
    finally:
        store.shutdown()


def test_free_upload_defaults_boost_packages_and_local_boost_update(qapp):
    default_cfg = gs.GalleryConfig()
    assert default_cfg.upload_cost_points == 0 and default_cfg.upload_prompt_probability == 1.0
    assert default_cfg.boost_enabled and len(default_cfg.boost_packages) >= 3

    parsed_cfg = gs.GalleryConfig.from_dict({
        "publish_cost": 0,
        "boost_packages": [
            {"package_id": "starter", "impressions": 200, "points": 80},
            {"package_id": "pro", "impressions": 1000, "points": 320, "recommended": True},
        ],
    })
    assert parsed_cfg.upload_cost_points == 0
    assert [p.package_id for p in parsed_cfg.boost_packages] == ["starter", "pro"]
    assert parsed_cfg.boost_packages[1].recommended is True

    work = gs.GalleryWork.from_dict({
        "work_id": "w_boost", "title": "Amber Wing",
        "showcase_impressions_remaining": 150, "showcase_impressions_total": 500,
    })
    assert (work.showcase_impressions_remaining, work.showcase_impressions_total) == (150, 500)

    store = GalleryStateStore(client=gc.GalleryClient(token="tok"))
    try:
        gs.apply_profile_snapshot(store, {"user_id": "u1", "nickname": "Creator", "points_balance": 400})
        store._apply_feed(store._account_generation, [work])
        store.apply_work_boost_local("w_boost", showcase_impressions_remaining=650, impressions_added=500, points_balance=200)
        assert store.profile.points_balance == 200
        assert store.feed_works[0].showcase_impressions_remaining == 650
        assert store.feed_works[0].showcase_impressions_total == 1000
    finally:
        store.shutdown()


def test_square_ad_card_metadata_preserved_in_from_dict_and_to_dict():
    ad = gs.GalleryWork.from_dict({
        "id": "ad_promo_9", "ad_id": "promo_9", "is_ad": True, "source_badge": "ad",
        "title": "Macro Rail Pro", "image_url": "https://cdn.openfocus.top/ad_9.webp",
        "target_url": "https://openfocus.top/partners/macro-rail", "placement": "square",
    })
    assert (ad.work_id, ad.is_ad, ad.ad_id, ad.source_badge, ad.placement) == ("ad_promo_9", True, "promo_9", "ad", "square")
    assert ad.target_url == "https://openfocus.top/partners/macro-rail"
    assert ad.full_url == ad.thumb_url == "https://cdn.openfocus.top/ad_9.webp"

    serialized = ad.to_dict()
    assert serialized["is_ad"] is True and serialized["ad_id"] == "promo_9"
    assert serialized["target_url"] == "https://openfocus.top/partners/macro-rail"
    assert serialized["placement"] == "square" and serialized["source_badge"] == "ad"

    ad_prefixed = gs.GalleryWork.from_dict({"id": "ad_legacy_1", "title": "Legacy Ad"})
    assert ad_prefixed.is_ad is True and ad_prefixed.source_badge == "ad"

    boosted = gs.GalleryWork.from_dict({"id": "w_boosted_1", "title": "Boosted Spider", "source_badge": "ad"})
    assert boosted.is_ad is False and boosted.source_badge == "ad"


def test_gallery_config_dynamic_catalogs_announcements_and_leaderboard_flags():
    cfg = gs.GalleryConfig.from_dict({
        "boost_enabled": False, "leaderboard_window_30d": True, "leaderboard_min_likes": 5,
        "leaderboard_rewards": {"weekly": [300, 200, 100], "monthly": [500, 300, 200], "yearly": [1500, 1000, 500]},
        "interest_catalog": [
            {"key": "amber_fossil", "labels": {"en": "Amber Fossil", "zh": "琥珀化石"}},
            {"key": "hidden_topic", "labels": {"en": "Hidden"}, "enabled": False},
        ],
        "badge_catalog": [{
            "key": "macro_legend",
            "labels": {"en": "Macro Legend", "zh": "微距传奇"},
            "description": {"en": "Top annual contributor", "zh": "年度杰出创作者"},
            "icon": "trophy",
        }],
        "report_reason_catalog": [
            {"key": "ai_generated_unmarked", "labels": {"en": "Unlabeled AI image", "zh": "未标注 AI 图像"}},
            {"key": "spam_advertising", "labels": {"en": "Spam", "zh": "广告垃圾"}},
        ],
        "announcements": [{
            "id": "ann_1", "level": "info",
            "title": {"en": "Spring Challenge", "zh": "春季挑战赛"},
            "body": {"en": "Submit botanical stacks!", "zh": "欢迎提交植物微距作品！"},
            "link_url": "https://openfocus.top/events/spring",
            "starts_at": 1795680000, "ends_at": 1796284800000,
        }],
    })
    assert not cfg.boost_enabled and cfg.leaderboard_window_30d and cfg.leaderboard_min_likes == 5
    assert cfg.leaderboard_rewards["weekly"] == [300, 200, 100]
    assert [e.key for e in cfg.interest_catalog] == ["amber_fossil"]
    assert cfg.interest_catalog[0].localized_label("zh") == "琥珀化石" and cfg.interest_keys == ("amber_fossil",)
    assert len(cfg.badge_catalog) == 1 and cfg.badge_catalog[0].localized_label("en") == "Macro Legend"
    assert cfg.badge_catalog[0].localized_description("zh") == "年度杰出创作者" and cfg.badge_catalog[0].icon == "trophy"
    assert [r.key for r in cfg.report_reason_catalog] == ["ai_generated_unmarked", "spam_advertising"]
    assert cfg.report_reasons == ("ai_generated_unmarked", "spam_advertising")
    assert len(cfg.announcements) == 1 and cfg.announcements[0].id == "ann_1"
    assert cfg.announcements[0].localized_title("zh") == "春季挑战赛"
    assert (cfg.announcements[0].starts_at, cfg.announcements[0].ends_at) == ("2026-11-26T08:00:00Z", "2026-12-03T08:00:00Z")

    malformed = gs.GalleryConfig.from_dict({
        "interest_catalog": "not-a-list", "badge_catalog": 123, "report_reason_catalog": None,
        "announcements": [{"id": "empty_ann"}], "leaderboard_window_30d": "yes", "leaderboard_min_likes": -7,
    })
    assert (malformed.interest_catalog, malformed.badge_catalog, malformed.report_reason_catalog, malformed.announcements) == ((), (), (), ())
    assert not malformed.leaderboard_window_30d and malformed.leaderboard_min_likes == 0


def test_epoch_timestamps_parsed_as_utc_iso_strings_across_models(qapp):
    assert gs.GalleryWork.from_dict({"id": "w_ts", "created_at": 1795680000}).created_at == "2026-11-26T08:00:00Z"
    assert gs.GalleryComment.from_dict({"id": "c_ts", "content": "Nice", "created_at": 1795680000.0}).created_at == "2026-11-26T08:00:00Z"

    notif = gs.GalleryNotification.from_dict({
        "id": "n_ts", "type": "honor_card_awarded", "created_at": 1795680000000,
        "payload": {"work_title": "Amber Ant", "work_thumb_url": "https://cdn.openfocus.top/ant.webp", "points_awarded": 300},
    })
    assert (notif.created_at, notif.work_title, notif.work_thumb_url) == ("2026-11-26T08:00:00Z", "Amber Ant", "https://cdn.openfocus.top/ant.webp")

    card = gs.HonorCard.from_dict({
        "id": "hc_epoch", "period": "weekly", "period_key": "2026-W48", "rank": 1, "points_awarded": 300,
        "work_title": "Dewdrop", "work_thumb_url": "https://cdn.openfocus.top/dew.webp", "created_at": 1795680000,
    })
    assert (card.awarded_at, card.period_key, card.work_title, card.work_thumb_url) == (
        "2026-11-26T08:00:00Z", "2026-W48", "Dewdrop", "https://cdn.openfocus.top/dew.webp",
    )
    assert gs.HonorCard.from_dict({"id": "hc_str", "awarded_at": "2026-11-25 12:00 UTC"}).awarded_at == "2026-11-25 12:00 UTC"

    for bad in (None, False, True, 0, -5, float("nan"), float("inf"), {}):
        assert gs._as_timestamp_str(bad) == ""

    store = _make_store(lambda *_a: _json_response({"items": [{"id": "n1", "type": "work_liked", "created_at": 1795680000}], "unread_count": 7}))
    try:
        gs.apply_profile_snapshot(store, {"user_id": "u1", "unread_notifications_count": 1})
        assert store.refresh_notifications(bypass_backoff=True) is True
        assert store.unread_notifications_count == 7 and store.notifications[0].created_at == "2026-11-26T08:00:00Z"
    finally:
        store.shutdown()
