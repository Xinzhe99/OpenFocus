"""The Source Brush copies a photo in the brightness that the merge gave it."""
import json

import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion
from core.render_context import FusionDetails, build_render_context
from utils._retouch_exposure import PhotoGains, merge_matching
from utils.retouch import RetouchDocument, apply_dab


def _photos(dtype=np.uint8, scales=(1.0, 0.8)):
    ramp = np.linspace(60, 180, 96, dtype=np.float32)
    scene = np.repeat(np.repeat(ramp[None, :, None], 96, 0), 3, 2) * np.array([0.9, 1.0, 1.1], np.float32)
    unit = 257 if dtype == np.uint16 else 1
    return [np.rint(scene * scale * unit).astype(dtype) for scale in scales]


def _details(**options):
    return FusionDetails("openfocus_b", (96, 96), (), tuple(options.items()))


def _document(photos, base=None, **options):
    base = photos[0] if base is None else base
    details = _details(**options) if options else None
    return RetouchDocument(base.copy(), build_render_context(
        photos, base, filenames=["near", "far"], algorithm="openfocus_b", fusion_details=details))


MATCHED = {"exposure_match": True, "exposure_reference_index": 0, "exposure_match_rgb": False}


def _paint(doc, index=1):
    doc.set_frame(index)
    doc.set_brush(diameter=40, hardness=1.0, opacity=1.0)
    assert doc.begin_stroke(48, 48)
    doc.stroke_to(56, 48)
    return doc.end_stroke()


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_painting_the_background_photo_over_a_real_merge_keeps_its_brightness(dtype):
    photos = _photos(dtype)
    fusion = MultiFocusFusion("openfocus_b", use_gpu=False)
    fused = np.asarray(fusion.fuse(photos))
    doc = RetouchDocument(fused, build_render_context(photos, fused, algorithm="openfocus_b",
                                                      fusion_details=fusion.fusion_details))
    before = doc.working.astype(np.float32).copy()
    _paint(doc)
    level = 257 if dtype == np.uint16 else 1
    assert np.abs(doc.working.astype(np.float32) - before).max() <= 2 * level


def test_unmatched_merge_copies_the_photo_unchanged():
    photos = _photos()
    for options in ({}, {**MATCHED, "exposure_match": False}):
        doc = _document(photos, **options)
        assert _paint(doc) == "committed"
        np.testing.assert_array_equal(doc.working[48, 48], photos[1][48, 48])
        assert "photo_gain" not in doc._operations[0]


def test_gain_by_color_corrects_a_tint_and_auto_brightness_does_not_undo_it():
    photos = _photos()
    photos[1] = np.rint(photos[0] * np.array([0.7, 0.8, 0.9], np.float32)).astype(np.uint8)
    for auto in (False, True):
        doc = _document(photos, **{**MATCHED, "exposure_match_rgb": True})
        doc.set_brush_auto_brightness(auto)
        _paint(doc)
        if doc._operations:
            assert len(doc._operations[0]["photo_gain"]) == 3
        np.testing.assert_allclose(doc.working[48, 48].astype(int), photos[0][48, 48].astype(int), atol=2)


def test_gain_by_color_on_a_gray_result_is_weighted_like_its_luminance():
    target = np.full((32, 32), 50, np.uint8)
    apply_dab(target, np.full((32, 32), 100, np.uint8), 16, 16, 10, hardness=1.0, brightness_gain=(1.0, 1.2, 1.4))
    assert target[16, 16] == 124


def test_reference_photo_follows_parameters_when_fusion_details_are_gone():
    photos = _photos()
    def context(**parameters):
        return build_render_context(photos, photos[0], algorithm="openfocus_b", parameters=parameters)
    assert merge_matching(context()) is None
    assert merge_matching(context(exposure_match=False)) is None
    assert merge_matching(context(exposure_match=True, exposure_reference_index=None, sort_mode="asc")) == (0, False)
    assert merge_matching(context(exposure_match=True, exposure_reference_index=None, sort_mode="desc")) == (1, False)
    assert merge_matching(context(exposure_match=True, exposure_reference_index=1, exposure_match_rgb=True)) == (1, True)
    assert merge_matching(context(exposure_match=True, exposure_reference_index=9)) is None
    assert PhotoGains(context(exposure_match=True)).gain(1) == pytest.approx(1.25, abs=0.01)


def test_saved_strokes_replay_with_their_own_gain(tmp_path):
    photos = _photos()
    base = np.full_like(photos[0], 30)
    doc = _document(photos, base, **MATCHED)
    doc.initialize_checkpoint()
    assert _paint(doc) == "committed"
    assert json.loads(json.dumps(doc._operations[0]))["photo_gain"] == pytest.approx(1.25, abs=0.01)
    path = tmp_path / "matched.ofretouch"
    doc.save_checkpoint(path)
    # The merge settings are unknown here, as they are when a saved history is opened later.
    restored = _document(photos, base)
    restored.initialize_checkpoint()
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.working, doc.working)


def test_strokes_saved_without_a_gain_replay_unchanged(tmp_path):
    photos = _photos()
    base = np.full_like(photos[0], 30)
    old = _document(photos, base)
    old.initialize_checkpoint()
    assert _paint(old) == "committed"
    path = tmp_path / "old.ofretouch"
    old.save_checkpoint(path)
    restored = _document(photos, base, **MATCHED)
    restored.initialize_checkpoint()
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.working, old.working)


@pytest.mark.parametrize("gain", [0.0, -1.0, float("inf"), "1", True, [1.0, 1.0], [1.0, 1.0, -2.0], None])
def test_invalid_saved_gain_is_rejected(gain):
    from utils.retouch_checkpoint import _validate_and_apply_operation
    photos = _photos()
    doc = _document(photos, np.full_like(photos[0], 30), **MATCHED)
    _paint(doc)
    operation = json.loads(json.dumps(doc._operations[0]))
    _validate_and_apply_operation(doc, operation, 1e6, 0)
    with pytest.raises(ValueError):
        _validate_and_apply_operation(doc, {**operation, "photo_gain": gain}, 1e6, 0)


def test_photo_is_measured_in_the_background_after_it_is_shown(qapp):
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog
    from PyQt6.QtTest import QTest
    photos = _photos()
    context = build_render_context(photos, photos[0], filenames=["near", "far"], algorithm="openfocus_b",
                                   fusion_details=_details(**MATCHED))
    dialog = RetouchDialog(None, record=OutputRecord.create(photos[0], "result", context=context),
                           apply_callback=lambda *_: (True, ""))
    try:
        assert not dialog.doc.photo_gains.known(1)
        dialog._select_frame(1)
        for _ in range(500):
            if dialog.doc.photo_gains.known(1) and dialog._gain_worker is None:
                break
            QTest.qWait(10)
        assert dialog.doc.photo_gains.known(1) and dialog._gain_worker is None
    finally:
        dialog.close()


@pytest.mark.parametrize("by_color", [False, True])
def test_photos_are_matched_as_the_merge_did(by_color):
    photos = _photos(scales=(1.0, 0.8, 1.15))
    photos[1] = np.rint(photos[1] * np.array([0.9, 1.0, 1.05], np.float32)).astype(np.uint8)
    for photo in photos[:2]:
        photo[..., 0] = 0                                   # nothing to measure in a channel of the reference
    details = _details(**{**MATCHED, "exposure_match_rgb": by_color})
    doc = RetouchDocument(photos[0].copy(), build_render_context(
        photos, photos[0], algorithm="openfocus_b", fusion_details=details))
    merged = MultiFocusFusion("openfocus_b", use_gpu=False, exposure_match_rgb=by_color)._exposure_gains_for_source(photos)
    for index in range(3):
        np.testing.assert_allclose(doc.photo_gains.gain(index), merged[index])
    _paint(doc)
    assert "photo_gain" in doc._operations[0]


def test_a_photo_with_nothing_to_measure_keeps_its_brightness():
    photos = _photos()
    photos[0][:] = 0
    assert _document(photos, **MATCHED).photo_gains.gain(1) == 1.0


def test_a_stroke_with_a_very_small_gain_can_be_opened_again(tmp_path):
    photos = [np.full_like(photo, 200) for photo in _photos()[:2]]
    photos[0][..., 0] = 0
    photos[0][5, 5, 0] = 1
    base = np.full_like(photos[0], 30)
    doc = _document(photos, base, **{**MATCHED, "exposure_match_rgb": True})
    doc.initialize_checkpoint()
    assert _paint(doc) == "committed" and 0 < doc._operations[0]["photo_gain"][0] < 1e-6
    path = tmp_path / "small.ofretouch"
    doc.save_checkpoint(path)
    restored = _document(photos, base)
    restored.initialize_checkpoint()
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.working, doc.working)


@pytest.mark.parametrize("stored", [True, False])
def test_a_reopened_project_still_matches_new_strokes(tmp_path, stored):
    from controllers.output_manager import OutputRecord
    from utils.retouch_project import load_retouch_project, save_retouch_project
    photos = _photos()
    context = build_render_context(photos, photos[0], filenames=["near", "far"], algorithm="openfocus_b",
                                   fusion_details=_details(**MATCHED))
    doc, path = RetouchDocument(photos[0].copy(), context), tmp_path / "saved.ofproj"
    save_retouch_project(doc, OutputRecord.create(photos[0], "result", context=context), path)
    state = json.loads(path.read_text(encoding="utf-8"))
    if not stored:                                          # as an earlier version saved it
        del state["retouch_session"]["brightness_match"]
    reopened = load_retouch_project(path, state)[0]
    assert reopened.photo_gains.gain(1) == pytest.approx(1.25 if stored else 1.0, abs=0.01)


def test_factors_that_the_render_reports_are_used_and_saved(tmp_path):
    """A streaming render measures photos before it aligns them, so the aligned ones give other factors."""
    from dataclasses import replace
    from controllers.output_manager import OutputRecord
    from utils.retouch_project import load_retouch_project, save_retouch_project, validate_retouch_project_state
    photos = _photos()
    context = build_render_context(photos, photos[0], filenames=["near", "far"], algorithm="openfocus_b",
                                   fusion_details=replace(_details(**MATCHED), exposure_gains=(1.0, 1.1)))
    doc, path = RetouchDocument(photos[0].copy(), context), tmp_path / "saved.ofproj"
    assert doc.photo_gains.known(1) and doc.photo_gains.gain(1) == 1.1
    save_retouch_project(doc, OutputRecord.create(photos[0], "result", context=context), path)
    state = json.loads(path.read_text(encoding="utf-8"))
    assert load_retouch_project(path, state)[0].photo_gains.gain(1) == 1.1
    for gains in ([1.0], [1.0, 0], [1.0, True], [1.0, [1.0, 1.0]], [1.0, "1"], 1.1):
        state["retouch_session"]["brightness_match"] = [False, 0, gains]
        with pytest.raises(ValueError):
            validate_retouch_project_state(path, state)
    # Factors for another set of photos say nothing about these.
    other = replace(context, fusion_details=replace(context.fusion_details, exposure_gains=(1.0, 1.1, 1.2)))
    assert RetouchDocument(photos[0].copy(), other).photo_gains.gain(1) == pytest.approx(1.25, abs=0.01)


def test_photos_are_measured_from_the_copies_once_the_files_are_gone(tmp_path):
    import cv2
    from core.source_frames import scan_source
    paths = [str(tmp_path / f"{index}.png") for index in range(2)]
    for path, photo in zip(paths, _photos()):
        assert cv2.imwrite(path, photo)
    photos = [scan_source(path)[0] for path in paths]
    doc = _document(photos, _photos()[0], **MATCHED)
    doc.initialize_checkpoint()
    for path in paths:
        (tmp_path / path).unlink()
    assert doc.photo_gains.gain(1) == pytest.approx(1.25, abs=0.01)


def _jpeg_photos(folder, count=3):
    """Equal photos in a strong color, where a gray thumbnail and the mean of all channels differ by a factor of two."""
    import cv2
    from core.source_frames import scan_source
    paths = [str(folder / f"{index}.jpg") for index in range(count)]
    for path in paths:
        assert cv2.imwrite(path, np.full((1024, 1100, 3), (240, 20, 20), np.uint8))
    return [scan_source(path)[0] for path in paths]


def _details_for(photos, **options):
    return FusionDetails("openfocus_b", photos[0].shape[1::-1], (), tuple(options.items()))


@pytest.mark.parametrize("decoded", [[], [0], [1], [0, 1, 2]])
def test_photos_are_measured_in_the_same_way_whichever_are_decoded_already(tmp_path, decoded):
    from core.source_frames import SOURCE_CACHE, resolve_frame
    photos = _jpeg_photos(tmp_path)
    SOURCE_CACHE.clear()
    held = [resolve_frame(photos[index]) for index in decoded]
    assert [photo.cached_pixels() is not None for photo in photos] == [index in decoded for index in range(3)]
    gains = MultiFocusFusion("openfocus_b", use_gpu=False)._exposure_gains_for_source(photos)
    np.testing.assert_allclose(gains, 1.0, atol=0.01)
    del held


@pytest.mark.parametrize("replaced", [(0,), (2,), (0, 1, 2)])
def test_photos_that_a_project_replaced_by_copies_match_the_others(tmp_path, replaced):
    from dataclasses import replace
    from core.source_frames import SOURCE_CACHE, resolve_frame
    photos = _jpeg_photos(tmp_path)
    SOURCE_CACHE.clear()
    base = np.array(resolve_frame(photos[0]))
    doc = RetouchDocument(base, build_render_context(photos, base, algorithm="openfocus_b",
                                                     fusion_details=_details_for(photos, **MATCHED)))
    SOURCE_CACHE.clear()
    assert doc.photo_gains.gain(1) == pytest.approx(1.0, abs=0.01)
    for index in replaced:
        doc.frames[index] = replace(doc.frames[index], image=base)
    assert doc.photo_gains.gain(2) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("order", ["asc", "desc"])
@pytest.mark.parametrize("algorithm", ["openfocus_a", "dct", "guided_filter"])
def test_renders_report_their_factors_in_the_order_of_the_photos(tmp_path, algorithm, order):
    import cv2
    from core.source_frames import scan_source
    levels, paths = np.array([1.0, 0.8, 0.9]), [str(tmp_path / f"{index}.jpg") for index in range(3)]
    for path, level in zip(paths, levels):
        assert cv2.imwrite(path, np.full((1024, 1100, 3), round(200 * level), np.uint8))
    photos = [scan_source(path)[0] for path in paths]
    fusion = MultiFocusFusion(algorithm, use_gpu=False, sort_mode=order)
    fused = np.asarray(fusion.fuse(photos))
    details = fusion.fusion_details
    reference = dict(details.options)["exposure_reference_index"]
    np.testing.assert_allclose(details.exposure_gains, levels[reference] / levels, atol=0.02)
    doc = RetouchDocument(fused, build_render_context(photos, fused, algorithm=algorithm, fusion_details=details))
    assert all(doc.photo_gains.known(index) for index in range(3))
    unmatched = MultiFocusFusion(algorithm, use_gpu=False, sort_mode=order, exposure_match=False)
    unmatched.fuse(photos)
    assert unmatched.fusion_details.exposure_gains is None


def test_a_result_edited_from_a_reopened_project_keeps_the_factors(tmp_path):
    from dataclasses import replace
    from controllers.output_manager import OutputRecord
    from utils.retouch_project import load_retouch_project, save_retouch_project
    photos = _photos()
    context = build_render_context(photos, photos[0], filenames=["near", "far"], algorithm="openfocus_b",
                                   parameters={"exposure_match": False},
                                   fusion_details=replace(_details(**MATCHED), exposure_gains=(1.0, 1.1)))
    path = tmp_path / "saved.ofproj"
    for _ in range(2):                      # also after it is saved and opened once more
        doc = RetouchDocument(photos[0].copy(), context)
        assert doc.photo_gains.gain(1) == 1.1
        save_retouch_project(doc, OutputRecord.create(photos[0], "result", context=context), path)
        context = load_retouch_project(path, json.loads(path.read_text(encoding="utf-8")))[1]
    assert context.fusion_details is None and PhotoGains(context).gain(1) == 1.1


def test_auto_brightness_ignores_what_the_matching_clips():
    photos = [np.full((96, 96, 3), 255, np.uint8), np.full((96, 96, 3), 240, np.uint8)]
    from dataclasses import replace
    details = replace(_details(**MATCHED), exposure_gains=(1.0, 1.5))
    doc = RetouchDocument(photos[0].copy(), build_render_context(photos, photos[0], algorithm="openfocus_b", fusion_details=details))
    assert doc._estimate_auto_brightness_gain(1, 48, 48, (0, 0), 40, 1.5) == 1.0


@pytest.mark.parametrize("target, photo, brightness, painted", [
    (200, 200, 0, 200),         # the photo is clipped to 255 first, and then brought to 200
    (255, 200, 0, 255),         # what the merge shows is painted again
    (255, 200, -20, 204),
    (120, 100, 0, 120),
])
def test_auto_brightness_reaches_the_brightness_around_it(target, photo, brightness, painted):
    from dataclasses import replace
    photos = [np.full((96, 96, 3), target, np.uint8), np.full((96, 96, 3), photo, np.uint8)]
    details = replace(_details(**MATCHED), exposure_gains=(1.0, 1.5))
    doc = RetouchDocument(photos[0].copy(), build_render_context(photos, photos[0], algorithm="openfocus_b", fusion_details=details))
    doc.set_brush_auto_brightness(True)
    doc.set_brush_brightness(brightness)
    _paint(doc)
    assert np.abs(doc.working[48, 48].astype(int) - painted).max() <= 1


def test_replay_paints_with_the_recorded_brightness(tmp_path, monkeypatch):
    photos = _photos()
    base = np.full_like(photos[0], 90)
    doc = _document(photos, base, **MATCHED)
    doc.initialize_checkpoint()
    doc.set_brush_auto_brightness(True)
    assert _paint(doc) == "committed"
    recorded = doc._operations[0]["auto_brightness_gain"]
    assert recorded != 1.0
    path = tmp_path / "auto.ofretouch"
    doc.save_checkpoint(path)
    monkeypatch.setattr(RetouchDocument, "_estimate_auto_brightness_gain", lambda *_: 1.7)
    restored = _document(photos, base, **MATCHED)
    restored.initialize_checkpoint()
    restored.load_checkpoint(path)
    np.testing.assert_array_equal(restored.working, doc.working)
    assert restored._operations[0]["auto_brightness_gain"] == recorded


@pytest.mark.parametrize("gains", [["bad", "val"], "ab", {"a": 1, "b": 2}, [1.0, 0.0], [1.0, -2.0], [1.0, True],
                                   [1.0, [1.0, 2.0]], [1.0, float("nan")], [1.0]])
def test_damaged_factors_of_a_project_are_measured_again(gains):
    photos = _photos()
    context = build_render_context(photos, photos[0], algorithm="openfocus_b", parameters={**MATCHED, "exposure_gains": gains})
    assert PhotoGains(context).gain(1) == pytest.approx(1.25, abs=0.01)


def _colored_photos(folder, kinds):
    """Equal photos in a strong color, as files of the given kinds."""
    import cv2
    from core.source_frames import SOURCE_CACHE, scan_source
    scene, photos = np.full((1024, 1100, 3), (240, 20, 20), np.uint8), []
    for index, kind in enumerate(kinds):
        path = str(folder / f"{index}.{kind}")
        assert cv2.imwrite(path, scene, [cv2.IMWRITE_TIFF_COMPRESSION, 1] if kind == "tif" else [])
        photos.append(scan_source(path)[0])
    SOURCE_CACHE.clear()
    return photos


@pytest.mark.parametrize("kinds, proxies", [(("jpg", "tif", "jpg"), 0), (("tif", "tif", "jpg"), 0), (("jpg", "png", "jpg"), 0),
                                            (("jpg", "jpg", "jpg"), 3), (("tif", "tif", "tif"), 3)])
def test_photos_of_different_kinds_are_measured_whole(tmp_path, monkeypatch, kinds, proxies):
    from core import exposure_proxy
    photos, asked, measure = _colored_photos(tmp_path, kinds), [], exposure_proxy.fast_proxy_exposure_mean
    monkeypatch.setattr(exposure_proxy, "fast_proxy_exposure_mean", lambda frame, *a, **k: asked.append(frame) or measure(frame, *a, **k))
    gains = MultiFocusFusion("openfocus_b", use_gpu=False)._exposure_gains_for_source(photos)
    np.testing.assert_allclose(gains, 1.0, atol=0.01)
    assert len(asked) == proxies


@pytest.mark.parametrize("threads", [1, 4])
def test_a_thumbnail_that_fails_ends_the_thumbnail_pass(tmp_path, monkeypatch, threads):
    from core import exposure_proxy, frame_resolution_cache
    photos, asked = _colored_photos(tmp_path, ("jpg",) * 12), []
    monkeypatch.setattr(exposure_proxy, "fast_proxy_exposure_mean", lambda frame, *a, **k: asked.append(frame))
    with frame_resolution_cache.render_scope(photos) as scope:
        before = scope.read_only
        gains = MultiFocusFusion("openfocus_b", use_gpu=False)._exposure_gains_for_source(photos, thread_count=threads)
        assert scope.read_only == before
    np.testing.assert_allclose(gains, 1.0, atol=0.01)
    assert len(asked) <= threads


def _flipped(image):
    return image[:, ::-1].copy()


@pytest.mark.parametrize("order", ["asc", "desc"])
def test_a_render_from_kept_photos_reports_their_factors_again(tmp_path, order):
    import cv2
    from core.frame_resolution_cache import render_scope
    from core.frame_transport import FrameDecoder, FrameEncoder
    from core.source_frames import NativePreparedCache, process_frame, scan_source
    levels, frames = np.array([1.0, 0.8, 0.9]), []
    for index, level in enumerate(levels):
        path = str(tmp_path / f"{index}.png")
        assert cv2.imwrite(path, np.full((48, 56, 3), round(200 * level), np.uint8))
        frames.append(process_frame(scan_source(path)[0], _flipped))

    def render(kept=None):
        fusion = MultiFocusFusion("openfocus_b", use_gpu=False, sort_mode=order, base_frame="none", tile_enabled=True,
                                  tile_threshold=24, tile_block_size=32, tile_overlap=8)
        fusion.retain_preparation, fusion.prepared_cache = True, kept
        with render_scope(frames):
            fusion.fuse(frames, thread_count=1)
        return fusion

    first = render()
    reference = 0 if order == "asc" else 2
    assert isinstance(first.prepared_cache, NativePreparedCache)
    np.testing.assert_allclose(first.fusion_details.exposure_gains, levels[reference] / levels, atol=0.02)
    kept = FrameDecoder().decode(FrameEncoder().encode(first.prepared_cache))       # as another process gets it
    again = render(kept)
    assert again.prepared_cache is kept
    assert again.fusion_details.exposure_gains == pytest.approx(first.fusion_details.exposure_gains)


def test_a_photo_that_cannot_be_measured_shows_an_error(qapp, monkeypatch):
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog
    photos = _photos()
    context = build_render_context(photos, photos[0], filenames=["near", "far"], algorithm="openfocus_b",
                                   fusion_details=_details(**MATCHED))
    dialog = RetouchDialog(None, record=OutputRecord.create(photos[0], "result", context=context),
                           apply_callback=lambda *_: (True, ""))
    try:
        failed = []
        def broken(_index):
            raise ValueError("not a photo")
        monkeypatch.setattr(dialog, "_has_current_source", lambda: True)
        monkeypatch.setattr(dialog, "_stroke_failed", failed.append)
        monkeypatch.setattr(dialog.doc.photo_gains, "stroke_entry", broken)
        assert not dialog.begin_stroke(48, 48) and str(failed[0]) == "not a photo"
    finally:
        dialog.close()


def test_the_brush_waits_for_the_measurement_without_freezing_the_window(qapp, monkeypatch):
    from threading import Event
    from PyQt6.QtTest import QTest
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog
    photos, release = _photos(), Event()
    context = build_render_context(photos, photos[0], filenames=["near", "far"], algorithm="openfocus_b",
                                   fusion_details=_details(**MATCHED))
    measure = PhotoGains._measure
    def slow(self, index, cancelled):
        assert release.wait(20)
        return measure(self, index, cancelled)
    monkeypatch.setattr(PhotoGains, "_measure", slow)
    dialog = RetouchDialog(None, record=OutputRecord.create(photos[0], "result", context=context),
                           apply_callback=lambda *_: (True, ""))
    def until(condition):
        for _ in range(500):
            if condition():
                return True
            QTest.qWait(10)
        return False
    try:
        dialog._select_frame(1)
        assert until(lambda: dialog._source_ready and dialog._gain_worker is not None)
        assert not dialog.begin_stroke(48, 48) and dialog.lbl_state.text().endswith("…")
        release.set()
        assert until(lambda: dialog._gain_worker is None)
        assert not dialog.lbl_state.text().endswith("…") and dialog.begin_stroke(48, 48)
        assert dialog.doc._stroke["photo_gain"] == pytest.approx(dialog.doc.photo_gains.gain(1))
        dialog.end_stroke()
        with dialog.doc.photo_gains._lock:      # another photo is being measured
            assert dialog.doc.photo_gains.gain(1) != 1.0
    finally:
        release.set()
        dialog.close()


def test_a_failed_measurement_is_reported_and_tried_again_beside_the_window(qapp, monkeypatch):
    from threading import get_ident
    from PyQt6.QtTest import QTest
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog
    photos, threads, measure = _photos(scales=(1.0, 0.8, 0.9)), [], PhotoGains._measure
    context = build_render_context(photos, photos[0], filenames=["near", "mid", "far"], algorithm="openfocus_b",
                                   fusion_details=_details(**MATCHED))
    broken = [True]
    def failing(self, index, cancelled):
        threads.append(get_ident())
        if broken[0]:
            raise OSError("no such photo")
        return measure(self, index, cancelled)
    monkeypatch.setattr(PhotoGains, "_measure", failing)
    dialog = RetouchDialog(None, record=OutputRecord.create(photos[0], "result", context=context),
                           apply_callback=lambda *_: (True, ""))
    notices = []
    monkeypatch.setattr(dialog, "_set_notice", notices.append)
    def until(condition):
        for _ in range(500):
            if condition():
                return True
            QTest.qWait(10)
        return False
    try:
        dialog._select_frame(1)
        assert until(lambda: len(notices) == 1) and "no such photo" in notices[0]
        assert dialog.btn_auto_align.isEnabled() and dialog._has_current_source()      # it does not need the brightness
        assert not dialog.begin_stroke(48, 48) and until(lambda: len(notices) == 2)
        broken[0] = False
        assert not dialog.begin_stroke(48, 48) and until(lambda: dialog.doc.photo_gains.known(1) and dialog._gain_worker is None)
        assert dialog.begin_stroke(48, 48)
        dialog.end_stroke()
        assert len(notices) == 2 and get_ident() not in threads
    finally:
        dialog.close()


def test_choosing_another_photo_stops_the_measurement(qapp, monkeypatch):
    import time
    from PyQt6.QtTest import QTest
    from controllers.output_manager import OutputRecord
    from dialogs.retouch import RetouchDialog
    photos, stopped = _photos(scales=(1.0, 0.8, 0.9)), []
    context = build_render_context(photos, photos[0], filenames=["near", "mid", "far"], algorithm="openfocus_b",
                                   fusion_details=_details(**MATCHED))
    measure = PhotoGains._measure
    def endless(self, index, cancelled):
        if index == 1:
            while not cancelled():
                time.sleep(0.005)
            stopped.append(index)
            raise RuntimeError("cancelled")
        return measure(self, index, cancelled)
    monkeypatch.setattr(PhotoGains, "_measure", endless)
    dialog = RetouchDialog(None, record=OutputRecord.create(photos[0], "result", context=context),
                           apply_callback=lambda *_: (True, ""))
    notices = []
    monkeypatch.setattr(dialog, "_set_notice", notices.append)
    try:
        dialog._select_frame(1)
        for _ in range(500):
            if dialog._gain_worker is not None:
                break
            QTest.qWait(10)
        assert dialog._gain_worker is not None
        dialog._select_frame(2)
        assert dialog._gain_worker is None
        for _ in range(500):
            if dialog.doc.photo_gains.known(2):
                break
            QTest.qWait(10)
        assert dialog.doc.photo_gains.known(2) and stopped == [1] and not notices
    finally:
        dialog.close()
