"""Offscreen Qt tests for GalleryShowcaseWidget and GalleryScreensaverWindow."""
from __future__ import annotations

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QFrame, QLabel, QPushButton

from tests._support import FakeClock
from ui.control_surface import control_id
from widgets.danmaku_overlay import REPORT_REASONS, DanmakuSettings
from widgets.gallery_screensaver import GalleryScreensaverWindow
from widgets.gallery_showcase import (
    CommentReplyDrawer,
    GalleryShowcaseWidget,
    GalleryShowcaseWindow,
    ShowcaseWork,
    StaticBlurBackgroundCache,
    format_exif_summary,
)


def _make_pixmap(width: int, height: int, color: QColor) -> QPixmap:
    img = QImage(width, height, QImage.Format.Format_RGBA8888)
    img.fill(color)
    return QPixmap.fromImage(img)


def _sample_works() -> list[ShowcaseWork]:
    portrait = _make_pixmap(180, 320, QColor(40, 140, 220))
    landscape = _make_pixmap(320, 180, QColor(210, 110, 45))
    return [
        ShowcaseWork(
            id="w1", title="Dewdrop Beetle", author_id="author_1", author_nickname="MacroMaster",
            source_badge="following", openfocus_badge=True, allow_download=True,
            like_count=12, viewer_liked=False, comment_count=2,
            exif={"camera": "OM-1", "lens": "M.Zuiko 90mm Macro", "aperture": "f/5.6", "shutter": "1/160s", "iso": "200"},
            pixmap=portrait,
            comments=[
                {"id": "c1", "work_id": "w1", "author_nickname": "ViewerA", "content": "Incredible compound eye sharpness!",
                 "is_reply": False, "is_danmaku": True},
                {"id": "c2", "work_id": "w1", "author_nickname": "MacroMaster", "content": "Thanks! 45 frames stacked in OpenFocus.",
                 "is_reply": True, "parent_id": "c1", "is_danmaku": False, "is_author": True, "can_delete": True},
            ],
        ),
        ShowcaseWork(
            id="w2", title="Crystal Cluster", author_id="author_2", author_nickname="MineralLab",
            source_badge="ad", openfocus_badge=False, allow_download=False,
            like_count=5, viewer_liked=True, comment_count=0,
            exif={"make": "Sony", "model": "A7R V", "lens": "FE 90mm Macro"},
            pixmap=landscape,
        ),
        ShowcaseWork(
            id="w3", title="Remote Uncached Work", author_id="author_3", author_nickname="FieldWalker",
            source_badge=None, openfocus_badge=False, allow_download=True,
            image_url="https://cdn.openfocus.top/works/w3.webp", pixmap=None,
        ),
    ]


def _make_showcase(qapp, width=640, height=360, works=None, start_index=0, show=False, **kwargs):
    showcase = GalleryShowcaseWidget(**kwargs)
    showcase.resize(width, height)
    if show:
        showcase.show()
        qapp.processEvents()
    if works is not None:
        showcase.set_works(works, start_index=start_index)
        if show:
            qapp.processEvents()
    return showcase


def _click_canvas_control(showcase, control):
    point = control.mapTo(showcase, control.rect().center())
    assert showcase.childAt(point) is control, control.objectName()
    QTest.mouseClick(showcase.windowHandle(), Qt.MouseButton.LeftButton, pos=point)


def test_static_blur_cache_reused_across_repaints_and_zero_black_bars(qapp):
    cache = StaticBlurBackgroundCache(max_entries=8)
    works = _sample_works()
    showcase = _make_showcase(qapp, 640, 360, [works[0]], show=True, blur_cache=cache)
    assert cache.compute_count == 1

    grab1 = showcase.grab()
    showcase.repaint()
    grab2 = showcase.grab()
    showcase.repaint()
    qapp.processEvents()
    assert cache.compute_count == 1 and not grab1.isNull() and not grab2.isNull()

    edge_img = grab1.toImage()
    left_pixel = edge_img.pixelColor(8, edge_img.height() // 2)
    assert left_pixel.blue() > 80 and left_pixel.blue() > left_pixel.red()

    for w, h in ((800, 450), (640, 360)):
        showcase.resize(w, h)
        qapp.processEvents()
        assert cache.compute_count == 1

    hits_before = cache.cache_hits
    showcase2 = _make_showcase(qapp, 640, 360, [works[0]], blur_cache=cache)
    qapp.processEvents()
    assert cache.compute_count == 1 and cache.cache_hits > hits_before
    showcase2.deleteLater()

    showcase.resize(800, 450)
    assert showcase.set_work_pixmap("w1", _make_pixmap(180, 320, QColor(220, 45, 30)))
    showcase.resize(640, 360)
    qapp.processEvents()
    replacement = showcase.grab().toImage().pixelColor(8, 180)
    assert replacement.red() > 100 and replacement.red() > replacement.blue()
    showcase.deleteLater()


def test_fusion_busy_pauses_prefetch_and_rotates_only_cached_slides(qapp):
    prefetched: list[str] = []
    showcase = _make_showcase(qapp, 640, 360, prefetch_callback=prefetched.append)
    works = _sample_works()

    showcase.set_fusion_busy(True)
    assert showcase.prefetch_paused is True
    showcase.set_works(works, start_index=2)
    assert prefetched == []

    assert showcase.current_work is not None and showcase.current_work.id == "w1"
    for expected_id in ("w2", "w1", "w2"):
        showcase.next_slide()
        assert showcase.current_work.id == expected_id
    assert prefetched == []

    showcase.set_fusion_busy(False)
    assert showcase.prefetch_paused is False and prefetched == ["w3"]

    showcase.show_slide(2)
    assert showcase.current_work.id == "w3"
    showcase.set_fusion_busy(True)
    assert showcase.current_work.id == "w1" and prefetched == ["w3"]
    showcase.deleteLater()


def test_danmaku_composer_pauses_5s_timer_and_send_or_cancel_resumes(qapp):
    clock = FakeClock(200.0)
    showcase = _make_showcase(qapp, 720, 420, _sample_works()[:2], show=True, clock=clock)
    assert showcase.slide_interval_sec == 5.0
    assert showcase.slide_timer.interval() == 5000 and showcase.slide_timer.isActive() is True

    submitted: list[tuple[str, str, str]] = []
    showcase.comment_submitted.connect(lambda wid, text, pid: submitted.append((wid, text, pid)))

    showcase.btn_comment.click()
    assert showcase.danmaku_overlay.is_composing() is True and showcase.slide_timer.isActive() is False
    assert "danmaku_compose" in showcase.active_pause_reasons()

    showcase.danmaku_overlay.composer.input_edit.setText("Super crisp stack!")
    showcase.danmaku_overlay.composer.btn_send.click()
    assert showcase.danmaku_overlay.is_composing() is False and showcase.slide_timer.isActive() is True
    assert "danmaku_compose" not in showcase.active_pause_reasons()
    assert submitted == [("w1", "Super crisp stack!", "")]
    assert any(b.content == "Super crisp stack!" for b in showcase.danmaku_overlay.active_bullets)

    clock.advance(12.0)
    showcase.btn_comment.click()
    assert showcase.slide_timer.isActive() is False
    input_edit = showcase.danmaku_overlay.composer.input_edit
    input_edit.setText("Cancel this draft")
    QTest.keyClick(input_edit, Qt.Key.Key_Escape)
    assert input_edit.text() == "" and not showcase.danmaku_overlay.is_composing() and showcase.slide_timer.isActive()

    showcase.open_danmaku_composer()
    showcase.open_comment_drawer()
    assert showcase.active_pause_reasons() == frozenset({"danmaku_compose", "comment_drawer"})
    assert showcase.slide_timer.isActive() is False
    showcase.close_danmaku_composer()
    assert showcase.slide_timer.isActive() is False
    showcase.close_comment_drawer()
    assert showcase.slide_timer.isActive() is True

    showcase.set_slide_interval(7.5)
    assert showcase.slide_timer.interval() == 7500
    showcase.deleteLater()


def test_open_danmaku_draft_retains_work_on_feed_refresh_and_cancels_when_removed(qapp):
    clock = FakeClock(500.0)
    showcase = _make_showcase(qapp, 640, 360, _sample_works()[:2], show=True, clock=clock)
    composer = showcase.danmaku_overlay.composer
    submitted = []
    showcase.comment_submitted.connect(lambda *args: submitted.append(args))

    showcase.open_danmaku_composer()
    composer.input_edit.setText("Draft for the beetle")
    w1, w2 = _sample_works()[:2]
    w1.pixmap = None
    showcase.set_works([w2, w1], start_index=0)
    assert showcase.current_work.id == "w1" and composer.input_edit.text() == "Draft for the beetle"
    showcase.set_fusion_busy(True)
    assert showcase.current_work.id == "w2"
    qapp.processEvents()
    _click_canvas_control(showcase, composer.btn_send)
    assert submitted == [("w1", "Draft for the beetle", "")]
    assert w1.comments[-1]["content"] == "Draft for the beetle" and w2.comments == []

    clock.advance(11)
    showcase.set_fusion_busy(False)
    for remaining in ([w2], []):
        showcase.set_works([w1, w2])
        showcase.open_danmaku_composer()
        composer.input_edit.setText("Draft for a removed work")
        showcase.set_works(remaining)
        assert not composer.is_open() and composer.input_edit.text() == ""
        assert not composer.submit_text("Draft for a removed work") and composer.cooldown_remaining() == 0
        assert len(submitted) == 1 and "danmaku_compose" not in showcase.active_pause_reasons()
    showcase.deleteLater()


def test_canvas_clicks_reach_composer_and_popover_over_drawer_at_narrow_sizes(qapp):
    showcase = _make_showcase(qapp, 640, 360, show=True, clock=FakeClock(500.0))
    showcase.set_danmaku_limits(cooldown_sec=0)
    overlay = showcase.danmaku_overlay
    composer, popover = overlay.composer, overlay.popover
    submitted, votes, reports = [], [], []
    showcase.comment_submitted.connect(lambda *args: submitted.append(args))
    showcase.comment_voted.connect(lambda *args: votes.append(args))
    showcase.comment_reported.connect(lambda *args: reports.append(args))

    for width, height in ((640, 360), (320, 200)):
        showcase.resize(width, height)
        showcase.set_works(_sample_works()[:2])
        showcase.open_danmaku_composer()
        qapp.processEvents()
        _click_canvas_control(showcase, composer.btn_all_comments)
        assert showcase.comment_drawer.is_open()
        composer.input_edit.setText(f"Canvas {width}")
        _click_canvas_control(showcase, composer.btn_send)
        assert submitted[-1] == ("w1", f"Canvas {width}", "")
        assert not composer.is_open() and showcase.comment_drawer.is_open()

        showcase.open_danmaku_composer()
        composer.input_edit.setText("Cancel this draft")
        qapp.processEvents()
        _click_canvas_control(showcase, composer.btn_cancel)
        assert not composer.is_open() and composer.input_edit.text() == ""

        bullet = next(item for item in overlay.active_bullets if item.comment_id == "c1")
        bullet.x = 30
        point = QPoint(49, int(bullet.y + bullet.height / 2))
        assert showcase.childAt(point) is overlay
        QTest.mouseClick(showcase.windowHandle(), Qt.MouseButton.LeftButton, pos=point)
        assert popover.current_item is bullet
        _click_canvas_control(showcase, popover.btn_upvote)
        assert votes[-1] == ("c1", 1)
        _click_canvas_control(showcase, popover.btn_report)
        qapp.processEvents()
        reason = popover.reason_buttons["other"]
        popover.report_panel.ensureWidgetVisible(reason)
        qapp.processEvents()
        assert showcase.rect().contains(popover.geometry())
        _click_canvas_control(showcase, reason)
        assert reports[-1] == ("c1", "other") and not popover.isVisible() and showcase.comment_drawer.is_open()
        showcase.close_comment_drawer()

    assert len(submitted) == len(votes) == len(reports) == 2
    showcase.deleteLater()


def test_pending_danmaku_is_visible_but_only_server_comments_can_vote_or_report(qapp):
    showcase = _make_showcase(qapp, 640, 360, [ShowcaseWork(id="w1")], show=True)
    votes, reports = [], []
    showcase.comment_voted.connect(lambda *args: votes.append(args))
    showcase.comment_reported.connect(lambda *args: reports.append(args))

    showcase.open_danmaku_composer()
    overlay = showcase.danmaku_overlay
    overlay.composer.input_edit.setText("Pending comment")
    qapp.processEvents()
    _click_canvas_control(showcase, overlay.composer.btn_send)
    (pending,) = overlay.active_bullets
    assert pending.content == "Pending comment" and pending.comment_id.startswith("local-")

    showcase.open_comment_drawer()
    card = showcase.comment_drawer.findChild(QFrame, "commentCard")
    assert card is not None
    actions = card.findChildren(QPushButton)
    assert len(actions) == 2 and all(not button.isEnabled() for button in actions)
    for button in actions:
        button.click()

    assert overlay.open_popover_for(pending)
    popover = overlay.popover
    for button in (popover.btn_upvote, popover.btn_downvote, popover.btn_report):
        assert not button.isEnabled()
        button.click()
    assert not popover.report_panel.isVisible() and votes == reports == []

    showcase.set_work_comments("w1", [{"id": "c-confirmed", "content": pending.content}])
    assert overlay.open_popover_for("c-confirmed")
    assert popover.btn_upvote.isEnabled() and popover.btn_report.isEnabled()
    popover.btn_upvote.click()
    assert votes == [("c-confirmed", 1)]
    showcase.deleteLater()


def test_spec_3_3_hud_layout_order_allow_download_gating_and_control_ids(qapp):
    works = _sample_works()
    showcase = _make_showcase(qapp, 800, 450, works, start_index=0, show=True)

    for widget, cid in (
        (showcase, "gallery_showcase"),
        (showcase.btn_like, "btn_gallery_like"),
        (showcase.btn_comment, "btn_gallery_comment"),
        (showcase.btn_download, "btn_gallery_download"),
        (showcase.btn_fullscreen, "btn_gallery_fullscreen"),
        (showcase.btn_report, "btn_gallery_report"),
        (showcase.danmaku_overlay.composer.input_edit, "gallery_danmaku_input"),
    ):
        assert widget.objectName() == cid and control_id(widget) == cid

    buttons = showcase.action_buttons
    assert [b.objectName() for b in buttons] == [
        "btn_gallery_like", "btn_gallery_comment", "btn_gallery_download", "btn_gallery_fullscreen", "btn_gallery_report",
    ]
    xs = [b.x() for b in buttons]
    assert xs == sorted(xs) and len(set(xs)) == 5

    assert showcase.lbl_source_badge.isVisible() is True
    assert showcase.lbl_source_badge.property("sourceBadge") == "following"
    assert showcase.lbl_openfocus_badge.isVisible() is True
    assert showcase.lbl_openfocus_badge.text() == "OpenFocus Studio"
    assert "OM-1" in showcase.lbl_exif.text() and "M.Zuiko 90mm Macro" in showcase.lbl_exif.text()
    assert "ISO 200" in format_exif_summary(works[0].exif)

    floating_ids = {b.comment_id for b in showcase.danmaku_overlay.active_bullets + showcase.danmaku_overlay.queued_comments}
    assert floating_ids == {"c1"}

    deleted: list[str] = []
    showcase.comment_deleted.connect(deleted.append)
    showcase.open_comment_drawer()
    delete_btn = showcase.comment_drawer.findChild(type(showcase.btn_like), "btn_delete_comment_c2")
    assert delete_btn is not None
    delete_btn.click()
    assert deleted == ["c2"]
    showcase.close_comment_drawer()

    likes, downloads, fullscreens, authors, work_reports = [], [], [], [], []
    showcase.like_toggled.connect(lambda wid, liked: likes.append((wid, liked)))
    showcase.download_requested.connect(downloads.append)
    showcase.fullscreen_requested.connect(lambda: fullscreens.append(True))
    showcase.author_clicked.connect(authors.append)
    showcase.report_work_requested.connect(lambda wid, r: work_reports.append((wid, r)))

    assert showcase.btn_download.isVisible() is True and showcase.btn_download.isEnabled() is True
    showcase.btn_like.click()
    assert likes == [("w1", True)] and showcase.btn_like.isChecked() and "13" in showcase.btn_like.text()
    showcase.btn_download.click()
    showcase.btn_fullscreen.click()
    showcase.btn_author.click()
    assert downloads == ["w1"] and fullscreens == [True] and authors == ["author_1"]
    assert showcase.report_current_work(REPORT_REASONS[0]) is True
    assert work_reports == [("w1", "nsfw_explicit")]

    showcase.show_slide(1)
    qapp.processEvents()
    assert showcase.lbl_source_badge.isVisible() and showcase.lbl_source_badge.property("sourceBadge") == "ad"
    assert not showcase.lbl_openfocus_badge.isVisible() and not showcase.btn_download.isVisible()
    assert not showcase.btn_download.isEnabled()

    showcase.show_slide(2)
    qapp.processEvents()
    assert showcase.lbl_source_badge.isVisible() is False
    showcase.deleteLater()


def test_fullscreen_screensaver_always_on_top_toast_and_esc_exit(qapp):
    source = GalleryShowcaseWidget()
    source.set_works(_sample_works()[:2], start_index=1)
    source.set_danmaku_settings(DanmakuSettings(position="bottom", font_size=18))
    source.set_fusion_busy(True)

    win = GalleryScreensaverWindow(toast_hold_ms=20, toast_fade_ms=50)
    win.sync_from_showcase(source)
    assert not win.showcase.slide_timer.isActive()

    flags = win.windowFlags()
    assert bool(flags & Qt.WindowType.WindowStaysOnTopHint) and bool(flags & Qt.WindowType.FramelessWindowHint)
    assert win.objectName() == "gallery_screensaver" and control_id(win) == "gallery_screensaver"
    assert win.showcase.current_work is not None and win.showcase.current_work.id == "w2"
    assert win.showcase.fusion_busy is True and win.showcase.danmaku_overlay.settings.position == "bottom"

    closed_count = 0

    def _on_closed():
        nonlocal closed_count
        closed_count += 1

    win.closed.connect(_on_closed)
    toast_fade_finished = QSignalSpy(win._toast_fade.finished)
    win.launch()
    qapp.processEvents()
    assert win.isVisible() and win.showcase.slide_timer.isActive() and win.lbl_exit_toast.isVisible()
    assert "ESC" in win.lbl_exit_toast.text()

    if not toast_fade_finished:
        assert toast_fade_finished.wait(1000)
    qapp.processEvents()
    assert win.lbl_exit_toast.isVisible() is False

    win.showcase.open_danmaku_composer()
    composer = win.showcase.danmaku_overlay.composer
    composer.input_edit.setText("Fullscreen draft")
    assert qapp.focusWidget() is composer.input_edit
    QTest.keyClick(composer.input_edit, Qt.Key.Key_Escape)
    qapp.processEvents()
    assert win.isVisible() is False and closed_count == 1
    win.exit_screensaver()
    assert closed_count == 1
    assert win.showcase.active_pause_reasons() == frozenset({"hidden", "screensaver_closed"})

    win.launch()
    qapp.processEvents()
    assert win.isVisible() and win.showcase.slide_timer.isActive() and not composer.is_open() and composer.input_edit.text() == ""
    win.showcase.btn_fullscreen.click()
    qapp.processEvents()
    assert win.isVisible() is False and closed_count == 2
    win.deleteLater()
    source.deleteLater()


def test_popover_and_visibility_pause_resume_slideshow(qapp):
    showcase = _make_showcase(qapp, 720, 420, _sample_works()[:2], start_index=0)
    overlay = showcase.danmaku_overlay
    assert not showcase.slide_timer.isActive() and not overlay._anim_timer.isActive()
    showcase.show()
    qapp.processEvents()
    assert overlay._anim_timer.isActive() and showcase.slide_timer.isActive() is True

    assert showcase.danmaku_overlay.open_popover_for("c1") is True
    assert "hover_popover" in showcase.active_pause_reasons() and not showcase.slide_timer.isActive()
    pinned = overlay.popover.current_item
    assert pinned is not None and pinned.paused
    showcase.resize(320, 200)
    qapp.processEvents()
    assert not overlay.popover.isVisible() and not pinned.paused
    assert "hover_popover" not in showcase.active_pause_reasons() and showcase.slide_timer.isActive()

    showcase.hide()
    qapp.processEvents()
    assert "hidden" in showcase.active_pause_reasons() and not showcase.slide_timer.isActive() and not overlay._anim_timer.isActive()
    showcase.show()
    qapp.processEvents()
    assert "hidden" not in showcase.active_pause_reasons() and showcase.slide_timer.isActive() and overlay._anim_timer.isActive()
    showcase.deleteLater()


def test_switching_danmaku_popover_does_not_freeze_slideshow(qapp):
    works = _sample_works()[:2]
    works[0].comments = [
        {"id": "c1", "work_id": "w1", "content": "Bullet A", "is_reply": False},
        {"id": "c2", "work_id": "w1", "content": "Bullet B", "is_reply": False},
    ]
    showcase = _make_showcase(qapp, 720, 420, works, start_index=0, show=True)
    assert showcase.slide_timer.isActive() is True
    assert showcase.danmaku_overlay.open_popover_for("c1") is True
    assert showcase.danmaku_overlay.open_popover_for("c2") is True
    assert showcase.slide_timer.isActive() is False and showcase._pause_reasons.get("hover_popover") == 1
    showcase.danmaku_overlay.popover.dismiss()
    assert "hover_popover" not in showcase.active_pause_reasons() and showcase.slide_timer.isActive() is True
    showcase.deleteLater()


def test_nested_replies_and_is_author_reply_badge_in_drawer(qapp):
    works = _sample_works()[:1]
    works[0].comments = [{
        "id": "top1", "work_id": "w1", "author_nickname": "ViewerOne", "content": "How many frames?",
        "is_reply": False, "is_danmaku": True,
        "replies": [{
            "id": "rep1", "work_id": "w1", "author_nickname": "MacroMaster", "content": "64 frames stacked!",
            "parent_id": "top1", "is_reply": True, "is_danmaku": False, "is_author_reply": True,
        }],
    }]
    showcase = _make_showcase(qapp, 720, 420, works, start_index=0)
    floating_ids = {b.comment_id for b in showcase.danmaku_overlay.active_bullets + showcase.danmaku_overlay.queued_comments}
    assert floating_ids == {"top1"}

    showcase.open_comment_drawer()
    reply_cards = showcase.comment_drawer.findChildren(QFrame, "replyCard")
    assert len(reply_cards) == 1 and len(reply_cards[0].findChildren(QLabel, "commentAuthorTag")) == 1
    assert "64 frames stacked!" in [lbl.text() for lbl in reply_cards[0].findChildren(QLabel, "commentBody")]
    showcase.deleteLater()


def test_blur_cache_evicts_lru_and_previous_slide_single_cached_guard(qapp):
    cache = StaticBlurBackgroundCache(max_entries=2)
    showcase = _make_showcase(qapp, 400, 300, blur_cache=cache)
    w1 = ShowcaseWork(id="w1", pixmap=_make_pixmap(100, 100, QColor(10, 80, 200)))
    w2 = ShowcaseWork(id="w2", image_url="https://cdn.openfocus.top/w2.webp", pixmap=None)
    w3 = ShowcaseWork(id="w3", image_url="https://cdn.openfocus.top/w3.webp", pixmap=None)

    showcase.set_fusion_busy(True)
    showcase.set_works([w1, w2, w3], start_index=0)
    changes: list[str] = []
    showcase.slide_changed.connect(changes.append)
    assert showcase.previous_slide() is False and changes == []

    showcase.set_work_pixmap("w1", _make_pixmap(100, 100, QColor(20, 90, 210)))
    showcase.show_slide(1)
    showcase.set_work_pixmap("w2", _make_pixmap(100, 100, QColor(30, 100, 220)))
    showcase.show_slide(2)
    showcase.set_work_pixmap("w3", _make_pixmap(100, 100, QColor(40, 110, 230)))
    assert len(cache) == 2
    showcase.deleteLater()


def test_comment_drawer_renders_translation_with_original_toggle(qapp):
    from locales import trans

    prev_lang = trans.current_lang
    try:
        trans.set_language("zh")
        showcase = _make_showcase(qapp, 640, 360)
        showcase.set_danmaku_settings(DanmakuSettings(translation_mode="auto"))
        showcase.set_works([ShowcaseWork(
            id="w1", comment_count=85, pixmap=_make_pixmap(120, 80, QColor(30, 80, 140)),
            comments=[{"id": "c1", "author_nickname": "Hiro", "content": "Sharp compound eyes!",
                       "src_lang": "en", "translated_content": "锐利的复眼！", "translated_lang": "zh"}],
        )])
        assert showcase.set_work_comments("w1", showcase.current_work.comments)
        assert showcase.current_work.comment_count == 85 and showcase.btn_comment.text().endswith("85")
        assert "85" in showcase.danmaku_overlay.composer.btn_all_comments.text()
        showcase.open_comment_drawer()
        qapp.processEvents()

        card = showcase.comment_drawer.findChild(QFrame, "commentCard")
        assert card is not None
        body = card.findChild(QLabel, "commentBody")
        toggle = card.findChild(QPushButton, "btn_toggle_comment_translation")
        assert body is not None and toggle is not None and body.textFormat() == Qt.TextFormat.PlainText
        assert body.text() == "锐利的复眼！"
        toggle.click()
        assert body.text() == "Sharp compound eyes!"
        toggle.click()
        assert body.text() == "锐利的复眼！"
        showcase.deleteLater()
    finally:
        trans.set_language(prev_lang)


def test_showcase_distinguishes_studio_badge_from_author_name(qapp):
    showcase = _make_showcase(qapp, 640, 360, show=True)
    showcase.set_works([ShowcaseWork(
        id="w_official", author_id="openfocus_official", author_nickname="OpenFocus",
        openfocus_badge=True, exif={"lens": "Macro 60mm f/4"}, pixmap=_make_pixmap(120, 80, QColor(40, 90, 150)),
    )])
    qapp.processEvents()
    assert showcase.btn_author.text() == "OpenFocus" and showcase.lbl_openfocus_badge.isVisible()
    assert showcase.lbl_openfocus_badge.text() == "OpenFocus Studio" and showcase.lbl_exif.text() == "Macro 60mm f/4"

    showcase.set_works([ShowcaseWork(
        id="w_studio_dup", author_id="openfocus_studio", author_nickname="OpenFocus Studio",
        openfocus_badge=True, exif={"lens": "Macro 90mm f/2.8"}, pixmap=_make_pixmap(120, 80, QColor(40, 90, 150)),
    )])
    qapp.processEvents()
    assert showcase.btn_author.text() == "OpenFocus Studio" and showcase.lbl_openfocus_badge.isVisible()
    assert showcase.lbl_openfocus_badge.text() == "◆"
    showcase.current_work.openfocus_badge = False
    showcase.show_slide(0)
    assert showcase.btn_author.text() == "OpenFocus Studio" and not showcase.lbl_openfocus_badge.isVisible()
    showcase.deleteLater()


def test_standalone_showcase_window_fusion_bar_and_return_flow(qapp):
    win = GalleryShowcaseWindow()
    assert bool(win.windowFlags() & Qt.WindowType.FramelessWindowHint)
    w1 = ShowcaseWork(id="w1", title="Beetle", pixmap=_make_pixmap(100, 80, QColor(40, 80, 120)))
    w2 = ShowcaseWork(id="w2", title="Spider", pixmap=_make_pixmap(100, 80, QColor(80, 120, 40)))
    win.set_works([w1, w2])
    assert not win.fusion_bar.isVisible() and not hasattr(win, "chk_auto_show")

    returned = []
    win.return_to_workspace_requested.connect(lambda: returned.append(True))
    win.show()
    qapp.processEvents()
    assert win.showcase.btn_prev_slide.isVisible() and win.showcase.btn_next_slide.isVisible()
    assert win.showcase.current_work.id == "w1"
    win.showcase.btn_next_slide.click()
    assert win.showcase.current_work.id == "w2"
    win.showcase.btn_prev_slide.click()
    assert win.showcase.current_work.id == "w1"

    win.set_fusion_in_progress("Fusing 2/4", done=2, total=4)
    assert win.fusion_bar.isVisible() and win.btn_return.isVisible()
    assert not win.lbl_fusion_status.isVisible() and not win.fusion_progress.isVisible()
    assert (win.fusion_progress.maximum(), win.fusion_progress.value()) == (4, 2)
    assert "2/4" in win.lbl_fusion_status.text()

    win.set_fusion_completed()
    assert not win.lbl_fusion_status.isVisible() and not win.fusion_progress.isVisible() and win.fusion_progress.value() == 1

    win.btn_return.click()
    assert returned == [True] and not win.isVisible()
    win.deleteLater()


def test_foreground_scaled_cache_slide_lru_eviction_and_drawer_upvote_toggle(qapp, tmp_path):
    slides = []
    for idx in range(7):
        img_file = tmp_path / f"slide_{idx}.png"
        _make_pixmap(200, 120, QColor(20 + idx * 25, 90, 180)).save(str(img_file))
        slides.append(ShowcaseWork(id=f"s{idx}", local_path=str(img_file)))

    showcase = _make_showcase(qapp, 480, 300, slides, start_index=0)
    for slide in slides:
        slide.load_local_pixmap()
    showcase.show_slide(0)
    assert slides[0].pixmap is not None and slides[1].pixmap is not None and slides[6].pixmap is not None
    assert slides[3].pixmap is None and slides[3].local_path and slides[4].pixmap is None and slides[4].local_path

    showcase.grab()
    fg_key_1, fg_pm_1 = showcase._cached_fg_key, showcase._cached_fg_pixmap
    assert fg_pm_1 is not None and not fg_pm_1.isNull()
    showcase.repaint()
    assert showcase._cached_fg_key == fg_key_1 and showcase._cached_fg_pixmap is fg_pm_1
    showcase.deleteLater()

    drawer = CommentReplyDrawer()
    votes: list[tuple[str, int]] = []
    drawer.comment_voted.connect(lambda cid, v: votes.append((cid, v)))
    drawer.set_comments([
        {"id": "c-unvoted", "author_nickname": "A", "content": "One", "upvotes": 2, "viewer_vote": 0},
        {"id": "c-voted", "author_nickname": "B", "content": "Two", "upvotes": 5, "viewer_vote": 1},
    ])
    up_btns = drawer.findChildren(QPushButton, "btn_comment_upvote")
    assert len(up_btns) == 2 and all(not b.icon().isNull() for b in up_btns)
    assert up_btns[0].isCheckable() and not up_btns[0].isChecked()
    assert up_btns[1].isCheckable() and up_btns[1].isChecked()
    up_btns[0].click()
    up_btns[1].click()
    assert votes == [("c-unvoted", 1), ("c-voted", 0)]
    drawer.deleteLater()

    win = GalleryShowcaseWindow()
    win.resize(700, 480)
    unpolish_calls = []
    orig_unpolish = win.btn_return.style().unpolish
    win.btn_return.style().unpolish = lambda w: (unpolish_calls.append(w), orig_unpolish(w))  # type: ignore[method-assign]
    win.set_fusion_in_progress("1/3", done=1, total=3)
    count_after_first = len(unpolish_calls)
    win.set_fusion_in_progress("2/3", done=2, total=3)
    assert len(unpolish_calls) == count_after_first
    win.set_fusion_completed()
    assert len(unpolish_calls) == count_after_first + 1
    assert win._resize_edges_at(QPoint(2, 2)) == (Qt.Edge.LeftEdge | Qt.Edge.TopEdge)
    assert win._resize_edges_at(QPoint(698, 240)) == Qt.Edge.RightEdge
    assert win._resize_edges_at(QPoint(350, 240)) == Qt.Edge(0)
    win.deleteLater()


def test_comment_drawer_clears_empty_label_and_avoids_window_controls_overlap(qapp):
    win = GalleryShowcaseWindow()
    win.resize(800, 500)
    win.show()
    qapp.processEvents()
    win.showcase.comment_drawer.set_comments(
        [{"id": "c1", "author_nickname": "Alex", "content": "hi", "upvotes": 1, "viewer_vote": 0}]
    )
    assert win.showcase.comment_drawer.list_container.findChildren(QLabel, "commentEmpty") == []
    win.showcase.open_comment_drawer()
    win.showcase._layout_overlays()
    qapp.processEvents()
    assert win.showcase.comment_drawer.geometry().top() > win.window_controls.geometry().bottom()
    win.close()
    win.deleteLater()
    qapp.processEvents()


def test_minimalist_line_icons_and_light_dark_theme_consistency(qapp):
    from utils.design_tokens import palette, rgba

    win = GalleryShowcaseWindow()
    win.resize(900, 560)
    works = [
        {
            "id": "w-1", "title": "Macro Study", "author_id": "a1", "author_nickname": "OpenFocus",
            "allow_download": True, "like_count": 14, "comment_count": 3,
            "pixmap": _make_pixmap(400, 300, QColor("#2a4d69")),
            "comments": [{"id": "c1", "author_nickname": "Alex", "content": "Clean focus plane!", "upvotes": 2, "downvotes": 0, "viewer_vote": 0}],
        },
        {
            "id": "w-2", "title": "Second Study", "author_id": "a2", "author_nickname": "Studio",
            "allow_download": True, "like_count": 5, "comment_count": 0,
            "pixmap": _make_pixmap(400, 300, QColor("#6b4f3b")), "comments": [],
        },
    ]
    win.set_works(works)
    win.set_fusion_in_progress("1/4", done=1, total=4)
    win.show()
    qapp.processEvents()

    assert not win.lbl_fusion_status.isVisible() and not win.fusion_progress.isVisible() and win.btn_return.isVisible()
    bullets = win.showcase.danmaku_overlay.active_bullets
    assert bullets and all(b.y > win.window_controls.geometry().bottom() for b in bullets)

    for btn in (
        win.showcase.btn_like, win.showcase.btn_comment, win.showcase.btn_download,
        win.showcase.btn_fullscreen, win.showcase.btn_report, win.showcase.btn_prev_slide,
        win.showcase.btn_next_slide, win.btn_win_min, win.btn_win_max, win.btn_win_close,
    ):
        assert not btn.icon().isNull()

    for sym, btn in (("\U0001f4ac", win.showcase.btn_comment), ("\u2b07", win.showcase.btn_download),
                     ("\u26f6", win.showcase.btn_fullscreen), ("\u2691", win.showcase.btn_report), ("\u2661", win.showcase.btn_like)):
        assert sym not in btn.text()
    assert "14" in win.showcase.btn_like.text() and "3" in win.showcase.btn_comment.text()

    win.apply_theme("light")
    light_p = palette("light")
    assert win._theme == "light" and win.showcase._theme == "light"
    assert win.showcase.danmaku_overlay._theme == "light"
    assert win.showcase.danmaku_overlay.popover._theme == "light"
    assert win.showcase.danmaku_overlay.composer._theme == "light"
    assert win.showcase.comment_drawer._theme == "light"
    assert light_p["canvas"] in win.styleSheet() and light_p["text"] in win.showcase.styleSheet()
    assert rgba(light_p["surface"], 0.96) in win.showcase.comment_drawer.styleSheet()
    assert light_p["text"] in win.showcase.comment_drawer.styleSheet() and win.showcase.grab() is not None

    win.apply_theme("dark")
    assert palette("dark")["canvas"] in win.styleSheet()
    assert win.showcase.danmaku_overlay._theme == "dark" and win.showcase.grab() is not None

    screensaver = GalleryScreensaverWindow()
    screensaver.apply_theme("light")
    assert screensaver.showcase._theme == "dark"
    screensaver.deleteLater()

    win.close()
    win.deleteLater()
    qapp.processEvents()
