"""Regression tests for the 12 export, annotation, project, and recovery fixes (#11)."""
from __future__ import annotations

import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from controllers.export_manager import ExportManager, LayeredPsdWorker, _write_lazy_multipage_tiff
from controllers.label_manager import LabelManager
from controllers.output_manager import (
    OutputManager,
    OutputRecord,
    _linear_dng_annotated_image,
)
from core import html_animation_export
from core.registration import RegistrationCancelled
from core.source_frames import scan_source
from utils import project_file, recovery, scalebar, watermark
from utils.linear_dng import LinearDNGMetadata, develop_linear


def _sample_linear_meta() -> LinearDNGMetadata:
    return LinearDNGMetadata(
        color_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        as_shot_neutral=(1.0, 1.0, 1.0),
    )


def _sample_jpeg_exif() -> bytes:
    exif = Image.Exif()
    exif[271] = "TestCam"
    exif[272] = "ModelX"
    return exif.tobytes()


# ---------------------------------------------------------------------------
# Bug 1: Secondary crash recovery preserves crashed sidecar until apply_project
# ---------------------------------------------------------------------------


def test_bug1_secondary_crash_recovery_preserves_sidecar_until_apply_finishes(tmp_path, monkeypatch):
    from ui import session_recovery

    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    recovery.reset_session_slot()
    try:
        # Create two dead secondary crash snapshots: an older stale one and the newer active crash
        sessions = recovery.sessions_dir()
        os.makedirs(sessions, exist_ok=True)
        old_snap = os.path.join(sessions, "old-slot.ofproj")
        old_lock = os.path.join(sessions, "old-slot.lock")
        with open(old_snap, "w", encoding="utf-8") as f:
            f.write("{}")
        with open(old_lock, "w", encoding="utf-8") as f:
            f.write("999999")
        os.utime(old_snap, (1000, 1000))

        new_snap = os.path.join(sessions, "new-slot.ofproj")
        new_lock = os.path.join(sessions, "new-slot.lock")
        new_sidecar = new_snap + ".sources"
        sidecar_sub = os.path.join(new_sidecar, "sub")
        os.makedirs(sidecar_sub, exist_ok=True)
        sidecar_frame = os.path.join(sidecar_sub, "frame_0000.png")
        with open(sidecar_frame, "wb") as f:
            f.write(b"png-bytes")
        with open(new_snap, "w", encoding="utf-8") as f:
            f.write('{"owned_sidecars": ["sub/frame_0000.png"]}')
        with open(new_lock, "w", encoding="utf-8") as f:
            f.write("999998")
        os.utime(new_snap, (2000, 2000))

        observed = {}

        def fake_apply_project(_window, _state, *, on_loaded=None, on_error=None, on_finished=None, **_kwargs):
            observed["sidecar_exists_during_apply"] = os.path.isfile(sidecar_frame)
            observed["new_snap_exists_during_apply"] = os.path.isfile(new_snap)
            observed["old_snap_exists_during_apply"] = os.path.isfile(old_snap)
            observed["on_finished"] = on_finished

        monkeypatch.setattr(session_recovery, "prompt_crash_recovery", lambda _w: {"sources": ["a.png"]})
        monkeypatch.setattr(project_file, "apply_project", fake_apply_project)

        window = SimpleNamespace(
            source_manager=SimpleNamespace(_load_generation=0, _load_worker=None),
            raw_images=[],
            _shutting_down=False,
        )
        assert session_recovery.restore_crash_session(window) is True
        # Crashed snapshot & sidecar are preserved while apply_project runs; unrelated old slot is cleaned
        assert observed["sidecar_exists_during_apply"] is True
        assert observed["new_snap_exists_during_apply"] is True
        assert observed["old_snap_exists_during_apply"] is False
        assert callable(observed["on_finished"])

        # Once apply_project finishes, the crashed snapshot/lock/sidecar file are cleaned up
        observed["on_finished"](None)
        assert not os.path.exists(new_snap)
        assert not os.path.exists(new_lock)
        assert not os.path.exists(sidecar_frame)
    finally:
        recovery.reset_session_slot()


# ---------------------------------------------------------------------------
# Bug 2: mark_pending_restore from secondary slot writes to primary snapshot
# ---------------------------------------------------------------------------


def test_bug2_mark_pending_restore_from_secondary_slot_survives_clean_exit(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    recovery.reset_session_slot()
    try:
        src = tmp_path / "img.png"
        cv2.imwrite(str(src), np.full((16, 16, 3), 120, dtype=np.uint8))

        def fake_save_project(_window, path, **_kwargs):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"version": 1}')
            return True, ""

        monkeypatch.setattr(project_file, "save_project", fake_save_project)

        slot = recovery.use_isolated_session_slot("secondary-99")
        assert slot == "secondary-99"
        recovery.init_lock()

        window = SimpleNamespace(raw_images=[str(src)], project_path=str(tmp_path / "work.ofproj"), _project_dirty=True)
        assert recovery.mark_pending_restore(window) is True
        # Active slot remains the isolated secondary slot
        assert os.path.basename(recovery.session_path()) == "secondary-99.ofproj"
        # Snapshot was written to the primary session file
        primary_snap = os.path.join(recovery.recovery_dir(), recovery.SESSION_FILE)
        assert os.path.isfile(primary_snap)

        # Secondary clean exit deletes only the secondary slot, not primary session.ofproj
        recovery.mark_clean_exit()
        assert os.path.isfile(primary_snap)

        # Next launch in primary slot sees the pending restore
        recovery.reset_session_slot()
        assert recovery.pending_restore() == str(tmp_path / "work.ofproj")
    finally:
        recovery.reset_session_slot()


# ---------------------------------------------------------------------------
# Bug 3: strip_exif_on_export=True strips EXIF even when baked=True & original ext
# ---------------------------------------------------------------------------


def test_bug3_aligned_dir_export_strips_exif_for_baked_original_format(tmp_path, monkeypatch):
    src_dir = tmp_path / "aligned_src"
    dst_dir = tmp_path / "aligned_dst"
    src_dir.mkdir()
    dst_dir.mkdir()
    src_jpg = src_dir / "frame_01.jpg"
    Image.fromarray(np.full((24, 24, 3), 128, dtype=np.uint8)).save(str(src_jpg), format="JPEG", exif=_sample_jpeg_exif())
    with Image.open(str(src_jpg)) as im:
        assert len(im.getexif()) > 0

    class _DummyLabelSnap:
        def prepare_bgr_image(self, _target, image, _idx):
            return image

    class _DummyWindow:
        strip_exif_on_export = True
        raw_images = ()
        excluded_frames = ()
        registration_results = ()
        label_manager = SimpleNamespace(snapshot=lambda: _DummyLabelSnap())
        output_list = None
        output_manager = None

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *_a, **_k: None)

    window = _DummyWindow()
    mgr = ExportManager(window)

    monkeypatch.setattr("controllers.export_manager.run_pixel_worker", lambda _w, _t, fn, **_k: fn())
    monkeypatch.setattr("controllers.export_manager._show_saved_box_with_open_folder", lambda *_a, **_k: None)

    baked_record = OutputRecord.create(None, "aligned", kind="aligned", exported=True)
    baked_record.annotations_baked = True
    baked_record.watermark_baked = True
    baked_record.export_path = str(src_dir)
    baked_record.aligned_names = ("frame_01.jpg",)

    saved_dir = mgr.save_aligned_stack_as(
        str(src_dir), "aligned",
        destination=str(dst_dir), extension=None, record=baked_record, show_status=False,
    )
    assert saved_dir is not None
    exported_jpg = os.path.join(saved_dir, "frame_01.jpg")
    assert os.path.isfile(exported_jpg)
    with Image.open(exported_jpg) as im:
        assert len(im.getexif()) == 0


# ---------------------------------------------------------------------------
# Bug 4: LayeredPsdWorker develops linear DNG without context & preserves baked ICC
# ---------------------------------------------------------------------------


def test_bug4_layered_psd_worker_develops_linear_without_context_and_preserves_baked_icc(tmp_path, monkeypatch):
    captured = {}

    def fake_export_layered_psd(path, fused, context, **kwargs):
        captured["fused"] = fused.copy()
        captured["icc_profile"] = kwargs.get("icc_profile", b"")

    monkeypatch.setattr("core.psd_export.export_layered_psd", fake_export_layered_psd)

    # Case A: context is None, linear_dng_metadata is present -> must develop linear pixels to sRGB
    linear_val = int(round(0.03 * 65535))
    linear_img = np.full((16, 16, 3), linear_val, dtype=np.uint16)
    meta = _sample_linear_meta()
    expected_mean = float(develop_linear(linear_img, meta).mean())

    worker = LayeredPsdWorker(
        str(tmp_path / "out_linear.psd"),
        linear_img,
        None,
        b"",
        linear_dng_metadata=meta,
    )
    done = []
    worker.completed.connect(lambda ok, msg: done.append((ok, msg)))
    worker.run()
    assert done and done[0][0] is True, done
    assert abs(float(captured["fused"].mean()) - expected_mean) < 1.0

    # Case B: baked output with empty icc_profile reads ICC from icc_source_path
    from utils.image_utils import srgb_icc_profile

    real_icc = srgb_icc_profile()
    assert real_icc
    baked_file = tmp_path / "baked.tif"
    Image.fromarray(np.full((16, 16, 3), 100, dtype=np.uint8)).save(str(baked_file), format="TIFF", icc_profile=real_icc)
    captured.clear()
    done.clear()

    worker2 = LayeredPsdWorker(
        str(tmp_path / "out_baked.psd"),
        np.full((16, 16, 3), 100, dtype=np.uint8),
        None,
        b"",
        icc_source_path=str(baked_file),
    )
    worker2.completed.connect(lambda ok, msg: done.append((ok, msg)))
    worker2.run()
    assert done and done[0][0] is True, done
    assert captured["icc_profile"] == real_icc


# ---------------------------------------------------------------------------
# Bug 5: Output save & multipage TIFF propagate cancellation cleanly
# ---------------------------------------------------------------------------


def test_bug5_save_output_image_as_cancellation_and_watermark_should_cancel(tmp_path, monkeypatch):
    # Part A: save_output_image_as catches RegistrationCancelled / WatermarkCancelled cleanly
    status_msgs = []
    error_boxes = []
    telemetry = []

    class _DummyWindow:
        output_list = SimpleNamespace(row=lambda _i: 0)
        fusion_results = []
        export_manager = SimpleNamespace(
            filename_from_label=lambda _lbl: "out",
            normalize_export_path=lambda p, **_k: p,
        )
        label_manager = SimpleNamespace(snapshot=lambda: SimpleNamespace(prepare_bgr_image=lambda _t, im, _i, **_k: im))
        strip_exif_on_export = False

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda msg, _ms=0: status_msgs.append(msg))

    om = OutputManager(_DummyWindow())
    record = OutputRecord.create(np.zeros((256, 256, 3), dtype=np.uint8), "Fused", kind="fusion")

    monkeypatch.setattr(om, "_share_record_for_item", lambda _item, **_k: record)
    monkeypatch.setattr(om, "_write_record", lambda *_a, **_k: (_ for _ in ()).throw(RegistrationCancelled()))
    monkeypatch.setattr("controllers.output_manager.FileDialog.getSaveFileName", lambda *_a, **_k: (str(tmp_path / "out.png"), "PNG (*.png)"))
    monkeypatch.setattr("controllers.output_manager.show_error_box", lambda *a, **k: error_boxes.append((a, k)))
    monkeypatch.setattr("controllers.output_manager.record_feature", lambda feat, status, **_k: telemetry.append((feat, status)))

    om.save_output_image_as(object())
    assert error_boxes == []
    assert status_msgs
    assert ("export_image", "cancelled") in telemetry

    # Part B: _write_record_pixels forwards should_cancel to watermark.burn and maps WatermarkCancelled -> RegistrationCancelled
    wm_cfg = watermark.normalize_config({"enabled": True, "text": "CancelMe", "size_percent": 8.0})
    state = {"labels": (), "scale": None, "watermark": wm_cfg}
    with pytest.raises(RegistrationCancelled):
        om._write_record_pixels(
            record,
            str(tmp_path / "cancelled.png"),
            SimpleNamespace(prepare_bgr_image=lambda _t, im, _i, **_k: im),
            None,
            None,
            state,
            should_cancel=lambda: True,
            wm_exif={},
        )

    # Part C: _write_lazy_multipage_tiff forwards should_cancel to watermark.burn
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    with pytest.raises(RegistrationCancelled):
        _write_lazy_multipage_tiff(
            str(tmp_path / "stack.tif"),
            [img],
            SimpleNamespace(prepare_bgr_image=lambda _t, im, _i: im),
            "registered",
            None,
            None,
            watermark_cfg=wm_cfg,
            should_cancel=lambda: True,
        )


# ---------------------------------------------------------------------------
# Bug 6: HTML animation fused_linear_dng_metadata independence + excluded_frames
# ---------------------------------------------------------------------------


def test_bug6_html_animation_fused_metadata_and_excluded_frames(monkeypatch):
    meta = _sample_linear_meta()
    raw_val = int(round(0.03 * 65535))
    linear_frame = np.full((16, 16, 3), raw_val, dtype=np.uint16)
    srgb16_frame = develop_linear(linear_frame, meta)  # uint16 sRGB (~12500)

    # Capture BGR uint8 values passed into _to_bgr_uint8 for stack vs fused frames
    seen = {}
    orig_to_bgr = html_animation_export._to_bgr_uint8

    def spy_to_bgr(frame, **kwargs):
        out = orig_to_bgr(frame, **kwargs)
        tag = "linear" if frame is linear_frame else "srgb16"
        seen[tag] = (float(out.mean()), kwargs.get("linear_dng_metadata"))
        return out

    monkeypatch.setattr(html_animation_export, "_to_bgr_uint8", spy_to_bgr)

    opts = html_animation_export.HtmlAnimationOptions(max_width=64, image_format="png", include_fused_frame=True)
    # Direction 1: RAW stack (linear_dng_metadata=meta) + sRGB16 fused (fused_linear_dng_metadata=None)
    html_animation_export.build_html_animation(
        [linear_frame],
        fused_image=srgb16_frame,
        options=opts,
        linear_dng_metadata=meta,
        fused_linear_dng_metadata=None,
    )
    assert set(seen.keys()) == {"linear", "srgb16"}
    assert seen["linear"][1] is meta
    assert seen["srgb16"][1] is None
    assert abs(seen["linear"][0] - seen["srgb16"][0]) < 2.0  # Neither under- nor double-developed

    # Direction 2: sRGB stack (linear_dng_metadata=None) + RAW fused (fused_linear_dng_metadata=meta)
    seen.clear()
    html_animation_export.build_html_animation(
        [srgb16_frame],
        fused_image=linear_frame,
        options=opts,
        linear_dng_metadata=None,
        fused_linear_dng_metadata=meta,
    )
    assert set(seen.keys()) == {"linear", "srgb16"}
    assert seen["srgb16"][1] is None
    assert seen["linear"][1] is meta
    assert abs(seen["linear"][0] - seen["srgb16"][0]) < 2.0

    # Part B: export_html_animation filters window.excluded_frames for input & registered sources
    f0 = np.full((12, 12, 3), 10, dtype=np.uint8)
    f1 = np.full((12, 12, 3), 20, dtype=np.uint8)
    f2 = np.full((12, 12, 3), 30, dtype=np.uint8)
    r0 = np.full((12, 12, 3), 11, dtype=np.uint8)
    r1 = np.full((12, 12, 3), 21, dtype=np.uint8)
    r2 = np.full((12, 12, 3), 31, dtype=np.uint8)

    dialog_args = {}

    class _FakeDialog:
        def __init__(self, _parent, **kwargs):
            dialog_args.update(kwargs)

        def exec(self):
            return 0  # Cancel after inspecting filtered frame counts

        def deleteLater(self):
            return None

    monkeypatch.setattr("dialogs.html_animation.HtmlAnimationDialog", _FakeDialog)
    window = SimpleNamespace(
        raw_images=[f0, f1, f2],
        registration_results=[r0, r1, r2],
        excluded_frames={1},
        fusion_result=None,
        linear_dng_metadata=None,
        output_list=None,
        output_manager=None,
        label_manager=SimpleNamespace(
            frame_ids=lambda _target: ("id0", "id1", "id2"),
            snapshot=lambda: SimpleNamespace(),
        ),
    )
    ExportManager(window).export_html_animation()
    reg_src = dialog_args["sources"]["registered"][0]
    inp_src = dialog_args["sources"]["input"][0]
    assert len(reg_src) == 2 and reg_src[0] is r0 and reg_src[1] is r2
    assert len(inp_src) == 2 and inp_src[0] is f0 and inp_src[1] is f2


# ---------------------------------------------------------------------------
# Bug 7: Linear DNG annotations expand watermark macros & respect extract_time_from_filename
# ---------------------------------------------------------------------------


def test_bug7_linear_dng_annotated_image_expands_watermark_and_respects_label_flag(monkeypatch):
    meta = _sample_linear_meta()
    img = np.full((256, 256, 3), int(round(0.2 * 65535)), dtype=np.uint16)
    record = OutputRecord.create(img, "Fused", kind="fusion")
    record.linear_dng_metadata = meta
    record.aligned_names = ("IMG_20250102_030405.tif",)

    wm_calls = []
    orig_burn = watermark.burn

    def spy_burn(image, cfg, **kwargs):
        wm_calls.append(kwargs)
        return orig_burn(image, cfg, **kwargs)

    monkeypatch.setattr(watermark, "burn", spy_burn)

    # Label with extract_time_from_filename=False must NOT extract date from filename
    seen_texts = []

    class _FakeLabelSnapshot:
        def __init__(self):
            self._entries = [
                SimpleNamespace(
                    target="output",
                    output_id=record.output_id,
                    text="T={date}",
                    extract_time_from_filename=False,
                    position="top-left",
                    font_size=12,
                    font_family="",
                    color=(255, 255, 255),
                    bg_color=None,
                    opacity=1.0,
                    margin=4,
                    custom_x=None,
                    custom_y=None,
                )
            ]
            self.window = SimpleNamespace(
                image_filenames=["IMG_20250102_030405.tif"],
                image_source_exifs=[b""],
                raw_images=[],
            )

        def labels_for(self, target, output_id=None):
            return list(self._entries)

        def _make_adder(self, lbl, exif_meta=None, y_offset=0):
            seen_texts.append((lbl.extract_time_from_filename, dict(exif_meta or {})))
            return SimpleNamespace(add_label_to_image=lambda im, _i: im, last_error=None)

        def prepare_bgr_image(self, _target, im, _idx, output_id=None):
            return im

    wm_cfg = watermark.normalize_config({"enabled": True, "text": "{camera}-{n}", "position": "bottom_right", "size_percent": 8.0})
    state = {"labels": (("T={date}",),), "scale": None, "watermark": wm_cfg}
    _linear_dng_annotated_image(
        record,
        _FakeLabelSnapshot(),
        state,
        watermark_exif={"camera": "Nikon Z8"},
    )
    assert wm_calls, "watermark.burn should be called"
    assert all(call.get("exif_meta") == {"camera": "Nikon Z8"} and call.get("value") == 1 for call in wm_calls)
    if seen_texts:
        # When banded path ran, date must NOT be pulled from filename because extract_time_from_filename=False
        assert seen_texts[0][0] is False
        assert seen_texts[0][1].get("date", "") == ""


# ---------------------------------------------------------------------------
# Bug 8: _registered_record & LabelManager._collect_frames resolve aligned record
# ---------------------------------------------------------------------------


def test_bug8_registered_record_lookup_ignores_selected_fusion_record(tmp_path):
    aligned_dir = tmp_path / "batch_aligned"
    aligned_dir.mkdir()
    p0 = aligned_dir / "a0.png"
    p1 = aligned_dir / "a1.png"
    cv2.imwrite(str(p0), np.zeros((8, 8, 3), dtype=np.uint8))
    cv2.imwrite(str(p1), np.zeros((8, 8, 3), dtype=np.uint8))

    # Case A: in-memory aligned_frames matched by identity
    f0 = np.zeros((8, 8, 3), dtype=np.uint8)
    f1 = np.ones((8, 8, 3), dtype=np.uint8)
    aligned_rec = OutputRecord.create(None, "Aligned", kind="aligned")
    aligned_rec.aligned_frames = (f0, f1)
    aligned_rec.aligned_names = ("a0.png", "a1.png")
    fusion_rec = OutputRecord.create(np.zeros((8, 8, 3), dtype=np.uint8), "Fused", kind="fusion")

    rows = [aligned_rec, fusion_rec]

    class _FakeList:
        def count(self):
            return len(rows)

        def currentItem(self):
            return "fusion_item"

    class _FakeOM:
        def record_for_item(self, item):
            return fusion_rec if item == "fusion_item" else None

        def record_for_row(self, row):
            return rows[row]

    window = SimpleNamespace(
        registration_results=[f0, f1],
        output_list=_FakeList(),
        output_manager=_FakeOM(),
    )
    assert ExportManager(window)._registered_record() is aligned_rec

    # Case B: disk-backed aligned record matched via export_path + aligned_names
    sf0 = scan_source(str(p0))[0]
    sf1 = scan_source(str(p1))[0]
    disk_aligned_rec = OutputRecord.create(None, "DiskAligned", kind="aligned", exported=True)
    disk_aligned_rec.export_path = str(aligned_dir)
    disk_aligned_rec.aligned_names = ("a0.png", "a1.png")
    rows[0] = disk_aligned_rec
    window.registration_results = [sf0, sf1]
    assert ExportManager(window)._registered_record() is disk_aligned_rec

    # Case C: LabelManager._collect_frames("registered") uses _selected_registered_record()
    window.registration_filenames = ["a0.png", "a1.png"]
    window.image_filenames = []
    window.raw_images = []
    lm = LabelManager(window)
    assert lm._selected_registered_record() is disk_aligned_rec
    collected = lm._collect_frames("registered")
    assert collected is not None and len(collected["images"]) == 2


# ---------------------------------------------------------------------------
# Bug 9: _share_preview_pixels passes exif_meta and value=1 to watermark.burn
# ---------------------------------------------------------------------------


def test_bug9_share_preview_pixels_passes_exif_meta_and_value(monkeypatch):
    captured = {}

    def fake_burn(image, cfg, **kwargs):
        captured.update(kwargs)
        return image

    wm_cfg = watermark.normalize_config({"enabled": True, "text": "{camera}-{n}"})
    monkeypatch.setattr(watermark, "export_cfg", lambda *_a, **_k: wm_cfg)
    monkeypatch.setattr(watermark, "burn", fake_burn)
    monkeypatch.setattr(scalebar, "export_cfg", lambda *_a, **_k: None)

    window = SimpleNamespace(output_list=None, raw_images=[], image_source_exifs=[])
    om = OutputManager(window)
    record = OutputRecord.create(np.full((16, 16, 3), 90, dtype=np.uint8), "Fused", kind="fusion")
    labels = SimpleNamespace(prepare_bgr_image=lambda _t, im, _i, output_id=None: im)

    out = om._share_preview_pixels(record, labels, wm_exif={"camera": "Canon R5"})
    assert out.shape == (16, 16, 3)
    assert captured.get("exif_meta") == {"camera": "Canon R5"}
    assert captured.get("value") == 1


# ---------------------------------------------------------------------------
# Bug 10: export_records & refresh_annotation_export_state survive missing aligned_frame_ids
# ---------------------------------------------------------------------------


def test_bug10_missing_aligned_frame_ids_does_not_abort_export_records_or_refresh(tmp_path, monkeypatch):
    bad_aligned = OutputRecord.create(None, "BadAligned", kind="aligned")
    bad_aligned.aligned_frames = (np.zeros((16, 16, 3), dtype=np.uint8),)
    bad_aligned.aligned_names = ("f0.png",)
    bad_aligned.aligned_frame_ids = ()  # Missing!

    good_fusion = OutputRecord.create(np.full((16, 16, 3), 120, dtype=np.uint8), "GoodFusion", kind="fusion")

    reported = {}

    class _DummyWindow:
        output_list = SimpleNamespace(count=lambda: 0)
        export_manager = SimpleNamespace(
            filename_from_label=lambda lbl: lbl,
            _safe_export_path=lambda *_a, **_k: None,
        )
        label_manager = SimpleNamespace(
            snapshot=lambda: SimpleNamespace(
                prepare_bgr_image=lambda _t, im, _i, output_id=None: im,
                labels=(),
                labels_for=lambda _t, output_id=None: (),
                export_state=lambda *_a, **_k: (),
            ),
            frame_ids=lambda _t: (),
        )
        strip_exif_on_export = False
        raw_images = []
        image_source_exifs = []

        def statusBar(self):
            return SimpleNamespace(showMessage=lambda *_a, **_k: None)

    om = OutputManager(_DummyWindow())

    def fake_ann_state(rec, labels=None):
        if rec.kind == "aligned" and not rec.aligned_frame_ids:
            raise ValueError("missing aligned_frame_ids")
        return {"labels": (), "scale": None, "watermark": None}

    monkeypatch.setattr(om, "_annotation_state", fake_ann_state)
    monkeypatch.setattr("controllers.output_manager.FileDialog.getExistingDirectory", lambda *_a, **_k: str(tmp_path))
    monkeypatch.setattr("controllers.output_manager.run_pixel_worker", lambda _w, _t, fn, **_k: fn())
    monkeypatch.setattr(om, "_report_export_result", lambda written, failed, folder, **_k: reported.update(written=written, failed=failed))

    # export_records must still export good_fusion and record failure for bad_aligned
    ok = om.export_records([bad_aligned, good_fusion], extension=".png")
    assert ok is False
    assert len(reported["written"]) == 1 and os.path.isfile(reported["written"][0]), reported
    assert len(reported["failed"]) == 1

    # refresh_annotation_export_state must not raise uncaught ValueError
    monkeypatch.setattr(om, "_iter_rows", lambda: [(0, SimpleNamespace(), bad_aligned)])
    monkeypatch.setattr(om, "_refresh_output_tooltip", lambda _row: None)
    om.refresh_annotation_export_state()


# ---------------------------------------------------------------------------
# Bug 11: Float32 [0.0, 1.0] watermark smooth blending & scalebar auto-contrast
# ---------------------------------------------------------------------------


def test_bug11_float32_unit_range_watermark_and_scalebar():
    # Watermark on [0.0, 1.0] float32: no integer rounding quantization
    img = np.full((240, 360, 3), 0.25, dtype=np.float32)
    cfg = watermark.normalize_config({
        "enabled": True,
        "text": "OpenFocus",
        "opacity": 0.45,
        "size_percent": 8.0,
        "position": "center",
        "color": "white",
    })
    burned = watermark.burn(img, cfg)
    assert burned.dtype == np.float32
    assert float(burned.min()) >= 0.0 and float(burned.max()) <= 1.0
    diff = np.abs(burned - 0.25)
    changed = burned[diff > 1e-4]
    assert changed.size > 0
    # Smooth fractional values strictly between 0.25 and 0.95 must exist (not quantized to 0.0 / 1.0)
    fractional = changed[(changed > 0.26) & (changed < 0.95)]
    assert fractional.size > 0

    # Scale bar on bright [0.0, 1.0] float32 (0.9 bg): auto picks dark/black bar and stays in [0.0, 1.0]
    bright = np.full((200, 300, 3), 0.9, dtype=np.float32)
    scaled = scalebar.draw_scale_bar(bright, px_um=1.0, position="bottom-right", color="auto")
    assert scaled.dtype == np.float32
    assert float(scaled.min()) >= 0.0 and float(scaled.max()) <= 1.0
    # Auto color on 0.9 bright background must draw dark pixels (< 0.2), NOT saturate to > 1.0 or draw white
    assert float(scaled.min()) < 0.2


# ---------------------------------------------------------------------------
# Bug 12: Project file save / validate / apply round-trips alignment_roi
# ---------------------------------------------------------------------------


def test_bug12_project_file_roundtrips_and_validates_alignment_roi(tmp_path):
    from core.algorithms import desktop_registration_parameters, resolve_fusion_parameters

    src = tmp_path / "frame0.png"
    cv2.imwrite(str(src), np.full((32, 32, 3), 100, dtype=np.uint8))

    class _Slider:
        def __init__(self, value=31):
            self._value = value

        def value(self):
            return self._value

        def setValue(self, value):
            self._value = value

    def _make_window():
        w = type("FakeWindow", (), {})()
        w._fusion, w._alignment = "guided_filter", "none"
        w.current_fusion_method = lambda: w._fusion
        w.current_alignment_method = lambda: w._alignment
        w.set_fusion_method = lambda code: setattr(w, "_fusion", code)
        w.set_alignment_method = lambda code: setattr(w, "_alignment", code)
        w._fusion_parameters_by_method, w._registration_parameters_by_method, w._brightness_by_method = {}, {}, {}
        w.fusion_parameters_for = lambda m, depth=False: resolve_fusion_parameters(m, w._fusion_parameters_by_method.get(m), depth=depth)
        w.registration_parameters_for = lambda m: desktop_registration_parameters(m, w._registration_parameters_by_method.get(m))
        w.set_fusion_parameters = lambda m, v: w._fusion_parameters_by_method.__setitem__(m, resolve_fusion_parameters(m, v))
        w.set_registration_parameters = lambda m, v: w._registration_parameters_by_method.__setitem__(m, desktop_registration_parameters(m, v))
        w.slider_smooth = _Slider()
        w.raw_images = [np.full((32, 32, 3), 100, dtype=np.uint8)]
        w.image_filenames = ["frame0.png"]
        w.image_source_paths = [str(src)]
        w.current_folder_path, w.current_scale_factor, w.current_display_index = str(tmp_path), 1.0, 0
        w.label_manager = SimpleNamespace(export_state=lambda: {}, import_state=lambda _s: None)
        w.alignment_roi = (10, 20, 100, 80)
        w.applied_alignment_roi = "UNSET"
        w.set_alignment_roi = lambda rect: (setattr(w, "applied_alignment_roi", rect), setattr(w, "alignment_roi", rect))
        w.clear_alignment_roi = lambda refresh=True: (setattr(w, "applied_alignment_roi", None), setattr(w, "alignment_roi", None))
        w.restore_roi_selection = lambda _roi: None
        w._apply_project_settings_only = True
        return w

    proj_path = str(tmp_path / "test_align_roi.ofproj")
    ok, err = project_file.save_project(_make_window(), proj_path)
    assert ok, err

    valid, verr, state = project_file.validate_project(proj_path)
    assert valid, verr
    assert state["alignment_roi"] == [10, 20, 100, 80]

    # Invalid alignment_roi is sanitized out during validation (matching roi_selection)
    import json
    bad_proj = tmp_path / "bad_align_roi.ofproj"
    with open(proj_path, "r", encoding="utf-8") as f:
        bad_payload = json.load(f)
    bad_payload["alignment_roi"] = [10, 20, 3, 80]
    bad_proj.write_text(json.dumps(bad_payload), encoding="utf-8")
    valid_bad, verr_bad, sanitized_state = project_file.validate_project(str(bad_proj))
    assert valid_bad, verr_bad
    assert "alignment_roi" not in sanitized_state

    # apply_project restores alignment_roi via set_alignment_roi when load succeeds
    target_win = _make_window()
    target_win.alignment_roi = None
    target_win.source_manager = SimpleNamespace(
        _start_load_worker=lambda **kw: kw["on_success"](),
    )
    target_win.label_manager = SimpleNamespace(
        export_state=lambda: {},
        import_state=lambda _s: None,
        clear_all=lambda: None,
        restore_state=lambda _s: None,
    )
    target_win.transform_manager = SimpleNamespace(reset_roi_selection=lambda: None)
    target_win.update_ui_for_settings = lambda: None
    project_file.apply_project(target_win, state)
    assert target_win.applied_alignment_roi == (10, 20, 100, 80)

    # Missing/None alignment_roi clears it
    cleared_state = dict(state)
    cleared_state.pop("alignment_roi", None)
    project_file.apply_project(target_win, cleared_state)
    assert target_win.applied_alignment_roi is None


def test_init_lock_failure_closes_handle_and_does_not_claim_ownership(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    recovery.reset_session_slot()
    closed = []

    class FakeHandle:
        def seek(self, *_args, **_kwargs):
            pass

        def read(self, _size):
            return b"999"

        def write(self, _data):
            pass

        def flush(self):
            pass

        def close(self):
            closed.append(True)

    handle = FakeHandle()
    monkeypatch.setattr(recovery, "lock_path", lambda: str(tmp_path / "session.lock"))
    monkeypatch.setattr(recovery, "_try_lock_handle", lambda _handle: False)
    monkeypatch.setattr("builtins.open", lambda *_args, **_kwargs: handle)
    try:
        recovery.init_lock()
        assert closed == [True]
        assert recovery._lock_handle is None
        assert recovery._owned_lock_path is None
    finally:
        recovery.reset_session_slot()


def test_mark_clean_exit_keeps_lock_file_when_this_process_did_not_own_it(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    recovery.reset_session_slot()
    lock = recovery.lock_path()
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    with open(lock, "w", encoding="utf-8") as f:
        f.write("1234")
    assert recovery._lock_handle is None
    assert recovery._owned_lock_path is None
    try:
        recovery.mark_clean_exit()
        assert os.path.isfile(lock)
    finally:
        recovery.reset_session_slot()


def test_export_manager_close_progress_deletes_non_pixel_dialog(monkeypatch):
    from controllers import export_manager as em_mod

    events = []

    class FakeDialog:
        def close(self):
            events.append("close")

        def deleteLater(self):
            events.append("deleteLater")

    mgr = ExportManager.__new__(ExportManager)
    mgr.layered_progress = FakeDialog()
    monkeypatch.setattr(em_mod, "is_qobject_alive", lambda obj: obj is not None)
    mgr._close_progress("layered_progress", pixel=False)
    assert mgr.layered_progress is None
    assert events == ["close", "deleteLater"]


def test_retouch_tile_transaction_preserves_reserved_bytes_when_begin_raises():
    from core.render_context import RenderContext
    from utils.retouch import RetouchDocument

    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ctx = RenderContext(context_id="t", algorithm="openfocus_b", width=32, height=32, dtype=np.uint8, frames=(), alignment_steps=())
    doc = RetouchDocument(img, ctx)
    doc.history._reserved_bytes = 1234
    doc.history.begin()
    try:
        with pytest.raises(RuntimeError):
            doc._run_tile_transaction(lambda _sl, t: t, operation={}, reserved_bytes=99999)
        assert doc.history._reserved_bytes == 1234
    finally:
        doc.history.abort()


def test_watch_folder_partial_aligned_cleanup_suppresses_oserror(tmp_path, monkeypatch):
    from core import watch_folder as wf

    calls = {"unlink": 0, "rmdir": 0}
    orig_unlink = os.unlink

    def flaky_unlink(path):
        if ".openfocus-staging-" not in str(path) and str(path).endswith(".png"):
            calls["unlink"] += 1
            if calls["unlink"] == 1:
                raise PermissionError("locked file")
        orig_unlink(path)

    orig_rmdir = os.rmdir

    def flaky_rmdir(path):
        if os.path.basename(str(path)) == "stack_aligned":
            calls["rmdir"] += 1
            raise OSError("directory not empty")
        orig_rmdir(path)

    monkeypatch.setattr(wf.os, "unlink", flaky_unlink)
    monkeypatch.setattr(wf.os, "rmdir", flaky_rmdir)

    frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
    written_count = {"n": 0}
    orig_publish = wf.publish_unique

    def publish_two_then_cancel(target, writer, **kwargs):
        if written_count["n"] >= 2:
            raise InterruptedError("Export cancelled")
        written_count["n"] += 1
        return orig_publish(target, writer, **kwargs)

    monkeypatch.setattr(wf, "publish_unique", publish_two_then_cancel)
    loader = SimpleNamespace(
        linear_dng_metadata=None,
        px_size_um=None,
        source_exifs=[],
        source_icc_profiles=[],
    )
    with pytest.raises(InterruptedError):
        wf._publish_aligned_stack(
            str(tmp_path),
            "stack",
            "png",
            frames,
            ["a.png", "b.png", "c.png"],
            loader,
            lambda: False,
        )
    # Original InterruptedError propagated (not masked by PermissionError / OSError)
    assert calls["unlink"] == 2
    assert calls["rmdir"] == 1
