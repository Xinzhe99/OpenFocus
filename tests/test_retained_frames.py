"""Bounded, validated alignment pixels survive isolated render handoffs."""
from ui.workers import render_process as _ui_rp
from dataclasses import replace
import gc
from pathlib import Path

import numpy as np
import pytest

from core import frame_resolution_cache as cache, frame_storage as storage, source_frames as sources
from core.registration import RegistrationCancelled
from core.render_context import build_render_context


def _cached_only_child(*args):
    from core import image_loader, render_process
    import cv2

    forbidden = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("Retained render decoded or warped a source"))
    image_loader.decode_image = cv2.warpPerspective = forbidden
    render_process._render_child(*args)


def _retained(tmp_path, monkeypatch):
    from utils.image_utils import imwrite_auto

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(storage, "_storage_directory", str(tmp_path))
    pixels = np.arange(12 * 16 * 3, dtype=np.uint16).reshape(12, 16, 3)
    path = tmp_path / "source.tif"
    assert imwrite_auto(str(path), pixels)
    source = sources.scan_source(str(path), header_only=True)[0]
    aligned = sources.crop_frame(source, 0, 0, 16, 12)
    with cache.render_scope([source]):
        sources.resolve_frame(aligned)
        result = cache.retain_aligned_frames([aligned])[0]
    assert isinstance(result, sources.RetainedFrame)
    return result, pixels, path


def test_retained_frame_checks_bounds_and_invalidates_cleanly(tmp_path, monkeypatch):
    from core import image_loader
    from core.aligned_previews import can_preview, registered_preview
    from core.frame_transport import FrameDecoder, FrameEncoder
    from utils.image_utils import imwrite_auto

    # 1. Checks source, cancellation, and avoids decode
    retained, expected, path = _retained(tmp_path / "r1", monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(image_loader, "decode_image", lambda *_a, **_kw: pytest.fail("decoded"))
        actual = sources.resolve_frame(retained)
        np.testing.assert_array_equal(actual, expected)
        assert not actual.flags.writeable
        assert sources.frame_resolution_bytes(retained) == 0 and sources.source_cache_growth_bytes([retained]) == 0
        with pytest.raises(RegistrationCancelled):
            sources.resolve_frame(retained, should_cancel=lambda: True)
        path.write_bytes(b"changed")
        with pytest.raises(OSError, match="Source changed"):
            sources.resolve_frame(retained)

    # 2. Retention is optional, bounded, and doesn't plan unplanned scopes
    r2, _, _ = _retained(tmp_path / "r2", monkeypatch)
    aligned = r2.source
    with monkeypatch.context() as m:
        m.setattr(sources, "resolve_frame", lambda *_a, **_kw: pytest.fail("resolved"))
        with cache.render_scope([aligned]) as scope:
            assert cache.retain_aligned_frames([aligned]) == [aligned]
            m.setattr(cache, "RETAINED_FRAME_LIMIT_BYTES", 1)
            m.setattr(scope, "get", lambda _frame: pytest.fail("over-budget lookup"))
            assert cache.retain_aligned_frames([aligned]) == [aligned]
        assert cache.retain_aligned_frames([aligned]) == [aligned]
    with cache.render_scope([aligned]) as scope:
        monkeypatch.setattr(scope, "_plan", lambda: pytest.fail("planned"))
        assert cache.retain_aligned_frames([aligned]) == [aligned]

    # 3. Source change after fusion forfeits retention without failing
    with monkeypatch.context() as m:
        m.setattr(storage, "_storage_directory", str(tmp_path / "r3"))
        p3 = tmp_path / "r3" / "source.tif"
        p3.parent.mkdir(parents=True)
        assert imwrite_auto(str(p3), np.zeros((12, 16, 3), np.uint16))
        s3 = sources.scan_source(str(p3), header_only=True)[0]
        al3 = sources.crop_frame(s3, 0, 0, 16, 12)
        with cache.render_scope([s3]):
            sources.resolve_frame(al3)
            p3.write_bytes(b"changed after fusion")
            assert cache.retain_aligned_frames([al3]) == [al3]

    # 4. Repeated access, changed processing, and geometric preview
    r4, exp4, _ = _retained(tmp_path / "r4", monkeypatch)
    with monkeypatch.context() as m:
        m.setattr(sources, "materialize_frames", lambda *_a, **_kw: pytest.fail("copied retained pixels"))
        frames = [r4]
        assert sources.materialize_for_repeated_access(frames, required=True) is frames
        np.testing.assert_array_equal(sources.resolve_frame(frames[0]), exp4)
    changed = sources.process_frame(r4, lambda pixels: pixels + np.uint16(5))
    np.testing.assert_array_equal(sources.resolve_frame(changed), exp4 + 5)
    exp_prev = registered_preview(r4.source)
    with monkeypatch.context() as m:
        m.setattr(sources.RetainedFrame, "full_resolution", lambda *_a, **_kw: pytest.fail("read full retained image"))
        assert can_preview(r4)
        act_prev = registered_preview(r4)
        np.testing.assert_array_equal(act_prev[0], exp_prev[0])
        assert act_prev[1] == exp_prev[1]

    # 5. Mapping transfer preserves provenance & releases; retaining derived releases older mapping
    r5, exp5, _ = _retained(tmp_path / "r5", monkeypatch)
    enc = FrameEncoder()
    dec = FrameDecoder().decode(enc.encode(r5))
    assert isinstance(dec, sources.RetainedFrame)
    np.testing.assert_array_equal(sources.resolve_frame(dec), exp5)
    assert dec.source.source.path == r5.source.source.path and dec.linear_metadata == r5.linear_metadata
    dec_path = Path(storage.describe_frame(dec.pixels)["path"])
    del r5, enc, dec
    sources.SOURCE_CACHE.clear()
    gc.collect()
    assert not dec_path.exists()

    older, exp6, _ = _retained(tmp_path / "r6", monkeypatch)
    older_path = Path(storage.describe_frame(older.pixels)["path"])
    derived = sources.crop_frame(older, 1, 1, 8, 6)
    with cache.render_scope([derived]):
        sources.resolve_frame(derived)
        res6 = cache.retain_aligned_frames([derived])[0]
    assert isinstance(res6, sources.RetainedFrame)
    np.testing.assert_array_equal(sources.resolve_frame(res6), exp6[1:7, 1:9])
    link = res6.source
    while isinstance(link, sources.ProcessedFrame):
        assert not isinstance(link, sources.RetainedFrame)
        link = link.source
    assert link.path == older.source.source.path
    del older, derived, link
    sources.SOURCE_CACHE.clear()
    gc.collect()
    assert not older_path.exists()
    np.testing.assert_array_equal(sources.resolve_frame(res6), exp6[1:7, 1:9])


@pytest.mark.parametrize("space_available", [True, False])
def test_background_collects_pre_exposure_pixels_during_fusion(tmp_path, monkeypatch, space_available):
    retained, expected, _ = _retained(tmp_path, monkeypatch)
    aligned = retained.source
    calls = []
    before_exposure = sources.process_frame(aligned, lambda pixels: (calls.append(1), pixels + 17)[1])
    matched = sources.process_frame(before_exposure, lambda pixels: pixels // 2, store_source=False)
    with cache.render_scope([aligned]) as scope:
        if not space_available:
            monkeypatch.setattr(cache.ResolutionCache, "_admit", lambda _self, _size: False)
        observed = []
        with sources.observe_resolved_frames(lambda frame, _px: observed.append(frame)):
            with cache.capture_background_frames([before_exposure]) as background, scope.reuse_only():
                np.testing.assert_array_equal(sources.resolve_frame(matched), (expected + 17) // 2)
        assert any(f is before_exposure for f in observed) and len(calls) == 1
    np.testing.assert_array_equal(sources.resolve_frame(background[0]), expected + 17)
    assert len(calls) == (1 if space_available else 2)


@pytest.mark.parametrize("as_iterator", [False, True])
def test_materialize_retained_mapping_and_scratch_admission(tmp_path, monkeypatch, as_iterator):
    retained, expected, _ = _retained(tmp_path, monkeypatch)
    assert storage.is_mapped_frame(retained.pixels)
    monkeypatch.setattr(storage, "_space", lambda _dir: (None, 0, 0))
    result = sources.materialize_frames(iter([retained]) if as_iterator else [retained])
    assert len(result) == 1 and storage.is_mapped_frame(result[0]) and np.shares_memory(result[0], retained.pixels)
    np.testing.assert_array_equal(result[0], expected)

    for case in ("nonmapped", "staging"):
        item = replace(retained, pixels=np.array(retained.pixels)) if case == "nonmapped" else retained
        with pytest.raises(storage.ScratchSpaceError):
            sources.materialize_frames(iter([item]) if as_iterator else [item], staging_bytes=1 if case == "staging" else 0)


@pytest.mark.parametrize("crop", [False, True])
def test_history_and_context_borrowing_lifecycle(tmp_path, monkeypatch, crop):
    from core import image_loader

    retained, expected, _ = _retained(tmp_path / "hist", monkeypatch)
    m_path = Path(storage.describe_frame(retained.pixels)["path"])
    frame = sources.crop_frame(retained, 1, 1, 8, 6) if crop else retained
    exp = expected[1:7, 1:9] if crop else expected
    context = build_render_context([frame], exp)
    assert context is not None
    del retained, frame
    sources.SOURCE_CACHE.clear()
    gc.collect()
    assert not m_path.exists()
    np.testing.assert_array_equal(sources.resolve_frame(context.frames[0].image), exp)

    if not crop:
        r_b, exp_b, p_b = _retained(tmp_path / "borrow", monkeypatch)
        ctx_b = build_render_context([r_b], exp_b)
        desc = ctx_b.frames[0].image
        assert not isinstance(desc, sources.RetainedFrame) and cache.borrow_retained_frame(desc) is desc
        cache.publish_retained_frames([r_b])
        borrowed = cache.borrow_retained_frame(desc)
        assert borrowed is r_b
        with monkeypatch.context() as m:
            m.setattr(image_loader, "decode_image", lambda *_a, **_kw: pytest.fail("decoded"))
            np.testing.assert_array_equal(sources.resolve_frame(borrowed), exp_b)
        p_b.write_bytes(b"changed")
        with pytest.raises(OSError, match="Source changed"):
            sources.resolve_frame(borrowed)

        r_p, exp_p, _ = _retained(tmp_path / "pub_rel", monkeypatch)
        map_p = Path(storage.describe_frame(r_p.pixels)["path"])
        ctx_p = build_render_context([r_p], exp_p)
        cache.publish_retained_frames([r_p])
        del r_p
        sources.SOURCE_CACHE.clear()
        gc.collect()
        assert not map_p.exists() and cache.borrow_retained_frame(ctx_p.frames[0].image) is ctx_p.frames[0].image
        np.testing.assert_array_equal(sources.resolve_frame(ctx_p.frames[0].image), exp_p)

        r_ig, exp_ig, _ = _retained(tmp_path / "ignore", monkeypatch)
        cache.publish_retained_frames([r_ig, exp_ig])
        assert cache.borrow_retained_frame(exp_ig) is exp_ig
        other = sources.crop_frame(r_ig.source, 0, 0, 8, 6)
        assert cache.borrow_retained_frame(other) is other


def _aligned_pair(tmp_path, monkeypatch, calls):
    from utils.image_utils import imwrite_auto

    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(storage, "_storage_directory", str(tmp_path))
    descriptors = []
    for name, value in (("a.tif", 20000), ("b.tif", 31000)):
        pixels = np.full((12, 16, 3), value, np.uint16)
        pixels[3:9, 4:12] += 5000
        path = tmp_path / name
        assert imwrite_auto(str(path), pixels)
        descriptors.append(sources.scan_source(str(path), header_only=True)[0])
    return descriptors, [sources.process_frame(s, lambda img: (calls.append(img.shape), np.ascontiguousarray(img[::-1]))[1]) for s in descriptors]


@pytest.mark.parametrize("limit,stores_aligned", [(0, False), (cache.RETAINED_FRAME_LIMIT_BYTES, True)])
def test_matched_frames_store_aligned_sources_and_preserve_pixels(tmp_path, monkeypatch, limit, stores_aligned):
    default_limit = cache.RETAINED_FRAME_LIMIT_BYTES
    monkeypatch.setattr(cache, "RETAINED_FRAME_LIMIT_BYTES", limit)
    calls = []
    descriptors, aligned = _aligned_pair(tmp_path / "m", monkeypatch, calls)
    with cache.render_scope(descriptors) as scope:
        matched = sources.match_exposure_frames(aligned, reference_index=0)
        assert len(calls) == 1
        sources.resolve_frame(matched[0])
        second = np.array(sources.resolve_frame(matched[1]))
        assert len(calls) == 2 and scope.get(matched[0]) is not None and scope.get(matched[1]) is not None
        assert scope.get(aligned[0]) is not None and (scope.get(aligned[1]) is not None) == stores_aligned
        np.testing.assert_array_equal(sources.resolve_frame(matched[1]), second)
        assert len(calls) == 2
        retained = cache.retain_aligned_frames(aligned, limit_bytes=limit)
    assert [isinstance(f, sources.RetainedFrame) for f in retained] == ([True, True] if stores_aligned else [False, False])

    if not stores_aligned:
        results = []
        for lim in (0, default_limit):
            with monkeypatch.context() as patch:
                patch.setattr(cache, "RETAINED_FRAME_LIMIT_BYTES", lim)
                d = tmp_path / f"cmp_{lim}"
                descs, als = _aligned_pair(d, patch, [])
                with cache.render_scope(descs):
                    m = sources.match_exposure_frames(als, reference_index=0)
                    results.append([np.array(sources.resolve_frame(f)) for f in m])
        for skipped, stored in zip(*results):
            np.testing.assert_array_equal(skipped, stored)


def test_spawned_repeated_render_and_context_borrowing(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QCoreApplication, QEvent
    from core import render_process
    from ui.workers import RenderWorker
    from tests.test_render_process import _sources, _start, _wait

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(storage, "_storage_directory", str(scratch))
    frames = _sources(tmp_path)
    options = dict(algorithm="openfocus_b", alignment="openfocus", thread_count=1,
                   tile_enabled=False, use_gpu=False, sort_mode="off", exposure_match=False)
    first = _ui_rp.RenderProcessWorker(frames, **options)
    results, errors = _start(first)
    _wait(first, qapp)
    assert not errors and len(results) == 1
    aligned, fused = results[0][0], results[0][1]
    assert all(isinstance(f, sources.RetainedFrame) for f in aligned)
    paths = [Path(storage.describe_frame(f.pixels)["path"]) for f in aligned]
    assert all(p.exists() for p in paths)
    cache.publish_retained_frames(aligned)
    context = build_render_context(aligned, fused)
    assert all(cache.borrow_retained_frame(fr.image) is a for fr, a in zip(context.frames, aligned))

    options["algorithm"] = "openfocus_c"
    reference = RenderWorker(frames, **options)
    expected = []
    reference.finished_signal.connect(lambda *args, sink=expected: sink.append(args))
    reference._run_admitted()
    second = _ui_rp.RenderProcessWorker(
        frames, aligned_images=aligned, is_images_aligned=True,
        last_alignment_options=(first.alignment, first.registration_parameters, first._reverse_registration), **options)
    monkeypatch.setattr(render_process, "_render_child", _cached_only_child)
    newer, errors = _start(second)
    _wait(second, qapp)
    assert not errors and len(newer) == 1 and second.child_pid != first.child_pid and second.alignment_reused
    reused = newer[0][0]
    assert all(isinstance(f, sources.RetainedFrame) and not isinstance(f.source, sources.RetainedFrame) for f in reused)
    np.testing.assert_array_equal(newer[0][1], expected[0][1])

    later = build_render_context(reused, newer[0][1])
    assert all(cache.borrow_retained_frame(f.image) is f.image for f in later.frames)
    holders = cache.publish_retained_frames(reused, holders=aligned)
    assert all(h is a for h, a in zip(holders, aligned))
    for earlier, frame, holder in zip(context.frames, later.frames, holders):
        assert cache.borrow_retained_frame(earlier.image) is holder and cache.borrow_retained_frame(frame.image) is holder
        np.testing.assert_array_equal(sources.resolve_frame(frame.image), sources.resolve_frame(holder))
    del earlier, frame, holder

    first.deleteLater()
    second.deleteLater()
    reference.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    results.clear()
    newer.clear()
    expected.clear()
    del first, second, aligned, reused, holders, context, later, results, newer, reference, expected
    sources.SOURCE_CACHE.clear()
    gc.collect()
    assert all(not p.exists() for p in paths)
