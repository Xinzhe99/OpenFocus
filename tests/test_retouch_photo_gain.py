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
