"""Tests for Dynamic Filename Templates, Completion Sound, EXIF Exposure Split,
and Watch Folder Monitor.
"""
from __future__ import annotations

import datetime
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image as PILImage
import pytest

from core.exposure_split import (
    ExposureInfo,
    compute_ev100,
    quantize_ev,
    read_exposure_info,
    read_exposure_infos,
    split_by_exposure,
    split_by_exposure_with_labels,
)
from core.filename_template import (
    DEFAULT_FILENAME_TEMPLATE,
    TEMPLATE_TOKENS,
    apply_output_naming,
    build_default_output_filename,
    build_template_context,
    example_template_context,
    format_fusion_params_tag,
    format_output_filename,
)
from locales import trans
from utils import sound_notify


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_exif_jpeg(
    path: Path,
    *,
    exposure_time: float | None = None,
    f_number: float | None = None,
    iso: int | None = None,
    exposure_bias: float | None = None,
    color: tuple[int, int, int] = (120, 140, 160),
) -> Path:
    img = PILImage.fromarray(np.full((24, 32, 3), color, dtype=np.uint8), mode="RGB")
    exif = PILImage.Exif()
    if any(v is not None for v in (exposure_time, f_number, iso, exposure_bias)):
        sub = exif.get_ifd(0x8769)
        if exposure_time is not None:
            sub[33434] = exposure_time
        if f_number is not None:
            sub[33437] = f_number
        if iso is not None:
            sub[34855] = int(iso)
        if exposure_bias is not None:
            sub[37380] = exposure_bias
        img.save(path, format="JPEG", exif=exif.tobytes())
    else:
        img.save(path, format="JPEG")
    return path


# ---------------------------------------------------------------------------
# #19 Dynamic Filename Templates & Completion Sound
# ---------------------------------------------------------------------------

def test_filename_template_all_tokens():
    ctx = {
        "SOURCE_FILE_NAME": r"C:\captures\beetle\IMG_0001.CR2",
        "FIRST_FILE": "/tmp/stack/IMG_0001.JPG",
        "LAST_FILE": "/tmp/stack/IMG_0012.JPG",
        "FOLDER": "/tmp/captures/Beetle_Macro/",
        "METHOD": "OpenFocusB",
        "ALIGN": "ECC",
        "FRAMES": 12,
        "DATE": "20261127",
        "TIME": "091530",
        "WIDTH": 4000,
        "HEIGHT": 3000,
        "RADIUS": 8,
        "SMOOTHING": 4,
    }
    full_template = "_".join(TEMPLATE_TOKENS)
    rendered = format_output_filename(full_template, ctx)
    assert rendered == (
        "IMG_0001_IMG_0001_IMG_0012_Beetle_Macro_OpenFocusB_ECC_"
        "12_20261127_091530_4000_3000_8_4_R8_S4"
    )
    # Case-insensitive matching
    assert format_output_filename("[folder]-[method]-[frames]", ctx) == "Beetle_Macro-OpenFocusB-12"


def test_filename_template_sanitization_and_fallbacks():
    ctx = {
        "FOLDER": 'bad:name*with?"<>|chars',
        "METHOD": "OpenFocusA",
        "DATE": "20261127",
        "TIME": "101112",
    }
    rendered = format_output_filename("../[FOLDER]/[METHOD]_[UNKNOWN_TOKEN]_[RADIUS].png", ctx)
    assert "/" not in rendered
    assert "\\" not in rendered
    assert ".." not in rendered
    assert ":" not in rendered
    assert "*" not in rendered
    assert "[" not in rendered and "]" not in rendered
    assert not rendered.endswith(".png")
    assert "OpenFocusA" in rendered

    # Unknown-only or empty template falls back gracefully
    assert format_output_filename("[DOES_NOT_EXIST]", ctx, fallback="Fallback_Stack") == "Fallback_Stack"
    assert format_output_filename("", ctx) == "OpenFocus_20261127_101112"

    # Windows reserved device names guarded
    assert format_output_filename("CON", ctx) == "CON_file"
    assert format_output_filename("nul", ctx) == "nul_file"


def test_filename_template_backward_compat_with_prefix():
    ctx = build_template_context(
        filenames=["A_01.tif", "A_05.tif"],
        folder_path="/shots/Flower_01",
        method="OpenFocusB",
        align="NoAlign",
        frame_count=5,
        width=1920,
        height=1080,
        fusion_params={"radius": 6, "smoothing": 2},
        now=datetime.datetime(2026, 11, 27, 8, 30, 0),
    )
    # Empty template preserves exact legacy prefix behavior
    assert apply_output_naming("OpenFocus_default", template="", prefix="lab", context=ctx) == "lab_OpenFocus_default"
    assert apply_output_naming("OpenFocus_default", template="", prefix="", context=ctx) == "OpenFocus_default"
    assert apply_output_naming("OpenFocus_default", template="", prefix="../bad", context=ctx) == "OpenFocus_default"

    # Active template combines cleanly with valid prefix
    out = apply_output_naming(
        "OpenFocus_default",
        template="[FOLDER]_[FIRST_FILE]_to_[LAST_FILE]_[WIDTH]x[HEIGHT]_r[RADIUS]_s[SMOOTHING]",
        prefix="lab",
        context=ctx,
    )
    assert out == "lab_Flower_01_A_01_to_A_05_1920x1080_r6_s2"


def test_export_manager_uses_template_and_prefix():
    from controllers.export_manager import ExportManager

    window = SimpleNamespace(
        current_fusion_method=lambda: "openfocus_b",
        current_alignment_method=lambda: "ecc",
        fusion_parameters_for=lambda _m: {"radius": 5, "smoothing": 3},
        image_filenames=["frame_01.png", "frame_04.png"],
        raw_images=[np.zeros((64, 80, 3), dtype=np.uint8)] * 4,
        current_folder_path="/work/Mineral_A",
        output_name_prefix="exp1",
        output_filename_template="[FOLDER]_[METHOD]_[ALIGN]_[FRAMES]f_[WIDTH]x[HEIGHT]",
        fusion_result=np.zeros((64, 80, 3), dtype=np.uint8),
    )
    mgr = ExportManager(window)
    name = mgr.generate_default_filename()
    assert name == "exp1_Mineral_A_OpenFocusB_ECC_4f_80x64"

    # Empty template falls back to compact default format
    window.output_filename_template = ""
    legacy = mgr.generate_default_filename()
    assert re.fullmatch(r"exp1_\d{8}_\d{6}_OpenFocusB_R5_S3", legacy)


def test_format_fusion_params_tag_per_method():
    assert format_fusion_params_tag("openfocus_a", {"radius": 1, "smoothing": 1}) == "R1_S1"
    assert format_fusion_params_tag("openfocus_b", {"radius": 8, "smoothing": 4}) == "R8_S4"
    assert format_fusion_params_tag("openfocus_c", {"smoothing": 4}) == "S4"
    assert format_fusion_params_tag("guided_filter", {"kernel_size": 31}) == "K31"
    assert format_fusion_params_tag("gfgfgf", {"kernel_size": 7}) == "K7"
    assert format_fusion_params_tag("dct", {"kernel_size": 7}) == "K7"
    assert format_fusion_params_tag("dtcwt", {"N": 4}) == "N4"
    assert format_fusion_params_tag("stackmffv4", {"mode": "soft"}) == "soft"
    assert format_fusion_params_tag(
        "stackmffv3", {"mode": "soft", "inference_scale": "dual"}) == "soft_dual"
    # single-scale inference is the default and stays out of the tag
    assert format_fusion_params_tag(
        "stackmffv3", {"mode": "hard", "inference_scale": "single"}) == "hard"


def test_format_fusion_params_tag_omissions_and_formatting():
    # Methods without parameters (or disabled fusion) yield an empty tag
    assert format_fusion_params_tag("stackmff", {}) == ""
    assert format_fusion_params_tag("stackmffv2", {"placeholder": 1, "unused": ""}) == ""
    assert format_fusion_params_tag("none", {"radius": 8}) == ""
    assert format_fusion_params_tag(None, {"radius": 8}) == ""
    assert format_fusion_params_tag("", {"radius": 8}) == ""
    # Non-mapping or missing params yield an empty tag
    assert format_fusion_params_tag("openfocus_a", None) == ""
    assert format_fusion_params_tag("openfocus_a", "radius=8") == ""
    # Whole floats collapse to integers, fractional values keep precision
    assert format_fusion_params_tag("openfocus_a", {"radius": 8.0, "smoothing": 4.0}) == "R8_S4"
    assert format_fusion_params_tag("openfocus_a", {"radius": 8, "smoothing": 4.5}) == "R8_S4.5"
    # Smoothing takes precedence over kernel_size, radius is always kept
    assert format_fusion_params_tag("openfocus_b", {"radius": 6, "smoothing": 2, "kernel_size": 9}) == "R6_S2"
    assert format_fusion_params_tag("guided_filter", {"kernel_size": 31, "levels": 3}) == "K31_N3"


def test_default_output_filename_param_tags():
    now = datetime.datetime(2026, 12, 14, 17, 2, 21)
    stamp = "20261214_170221"
    assert build_default_output_filename(
        now, "OpenFocusA", "OpenFocusAlign",
        method_id="openfocus_a", fusion_params={"radius": 1, "smoothing": 1}) == \
        f"{stamp}_OpenFocusA_R1_S1"
    assert build_default_output_filename(
        now, "OpenFocusB", "OpenFocusAlign",
        method_id="openfocus_b", fusion_params={"radius": 8, "smoothing": 4}) == \
        f"{stamp}_OpenFocusB_R8_S4"
    assert build_default_output_filename(
        now, "OpenFocusC", "OpenFocusAlign",
        method_id="openfocus_c", fusion_params={"smoothing": 4}) == \
        f"{stamp}_OpenFocusC_S4"
    assert build_default_output_filename(
        now, "GuidedFilter", "OpenFocusAlign",
        method_id="guided_filter", fusion_params={"kernel_size": 31}) == \
        f"{stamp}_GuidedFilter_K31"
    assert build_default_output_filename(
        now, "GFGFGF", "NoAlign",
        method_id="gfgfgf", fusion_params={"kernel_size": 7}) == \
        f"{stamp}_GFGFGF_K7"
    assert build_default_output_filename(
        now, "DCT", "NoAlign",
        method_id="dct", fusion_params={"kernel_size": 7}) == \
        f"{stamp}_DCT_K7"
    assert build_default_output_filename(
        now, "DTCWT", "NoAlign",
        method_id="dtcwt", fusion_params={"N": 4}) == \
        f"{stamp}_DTCWT_N4"
    assert build_default_output_filename(
        now, "StackMFFV4", "OpenFocusAlign",
        method_id="stackmffv4", fusion_params={"mode": "soft"}) == \
        f"{stamp}_StackMFFV4_soft"
    assert build_default_output_filename(
        now, "StackMFFV3", "OpenFocusAlign",
        method_id="stackmffv3", fusion_params={"mode": "soft", "inference_scale": "dual"}) == \
        f"{stamp}_StackMFFV3_soft_dual"


def test_default_output_filename_omits_param_segment_cleanly():
    now = datetime.datetime(2026, 12, 14, 17, 2, 21)
    assert build_default_output_filename(now, "None", "NoAlign", method_id="none") == \
        "20261214_170221_None"
    assert build_default_output_filename(
        now, "StackMFF", "NoAlign", method_id="stackmff", fusion_params={}) == \
        "20261214_170221_StackMFF"
    assert build_default_output_filename(
        now, "StackMFFV2", "NoAlign", method_id="stackmffv2", fusion_params=None) == \
        "20261214_170221_StackMFFV2"
    # No double underscores anywhere in the parameterless default
    name = build_default_output_filename(now, "None", "NoAlign")
    assert "__" not in name


def test_params_token_resolution():
    ctx = {"METHOD": "openfocus_b", "ALIGN": "ECC",
           "fusion_params": {"radius": 8, "smoothing": 4}}
    assert format_output_filename("[METHOD]_[PARAMS]_[ALIGN]", ctx) == "openfocus_b_R8_S4_ECC"
    # Explicit PARAMS wins over derived tags
    ctx_explicit = {"METHOD": "dct", "PARAMS": "custom_tag", "fusion_params": {"kernel_size": 7}}
    assert format_output_filename("[METHOD]_[PARAMS]", ctx_explicit) == "dct_custom_tag"
    # Parameterless methods render the token empty without doubling underscores
    ctx_none = {"METHOD": "None", "fusion_params": {}}
    assert format_output_filename("OpenFocus_[METHOD]_[PARAMS]_NoAlign", ctx_none) == \
        "OpenFocus_None_NoAlign"
    # Legacy preview contexts only carry top-level RADIUS/SMOOTHING tokens
    assert format_output_filename("[PARAMS]", example_template_context()) == "R8_S4"
    # The default template resolves cleanly through the full context builder
    ctx_full = build_template_context(
        filenames=["A_01.tif"], method="OpenFocusB", align="OpenFocusAlign",
        fusion_params={"radius": 8, "smoothing": 4},
        now=datetime.datetime(2026, 12, 14, 17, 2, 21))
    assert format_output_filename(DEFAULT_FILENAME_TEMPLATE, ctx_full) == \
        "20261214_170221_OpenFocusB_R8_S4"


def test_export_manager_default_filename_includes_param_tags():
    from controllers.export_manager import ExportManager

    window = SimpleNamespace(
        current_fusion_method=lambda: "openfocus_b",
        current_alignment_method=lambda: "ecc",
        fusion_parameters_for=lambda _m: {"radius": 8, "smoothing": 4},
        output_name_prefix="",
        output_filename_template="",
    )
    mgr = ExportManager(window)
    assert re.fullmatch(r"\d{8}_\d{6}_OpenFocusB_R8_S4", mgr.generate_default_filename())

    # Windows without a parameter provider omit the segment cleanly
    del window.fusion_parameters_for
    assert re.fullmatch(r"\d{8}_\d{6}_OpenFocusB", mgr.generate_default_filename())

    # Alignment-only exports never carry parameter tags
    window.current_fusion_method = lambda: "none"
    window.current_alignment_method = lambda: "none"
    assert re.fullmatch(r"\d{8}_\d{6}_None", mgr.generate_default_filename())


def test_completion_sound_headless_and_force(monkeypatch):
    # Suppressed in test/offscreen environments by default
    assert sound_notify.is_headless_environment() is True
    assert sound_notify.play_completion_sound(True) is False
    assert sound_notify.play_completion_sound(False, force=True) is False

    # Force mode triggers platform chime cleanly
    calls = []
    monkeypatch.setattr(sound_notify, "_qt_beep", lambda: calls.append("qt") or True)
    if os.name == "nt":
        import winsound
        monkeypatch.setattr(winsound, "MessageBeep", lambda flag: calls.append(("win", flag)))
        assert sound_notify.play_completion_sound(True, force=True) is True
        assert calls and calls[0][0] == "win"
    else:
        assert sound_notify.play_completion_sound(True, force=True) is True
        assert calls == ["qt"]


def test_advanced_settings_template_chips_and_sound_persistence(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QDialog, QWidget
    from dialogs.advanced_settings import AdvancedSettingsDialog
    from utils import settings_store

    store = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "get_settings", lambda: store)

    fresh = SimpleNamespace()
    settings_store.load_window_settings(fresh)
    assert fresh.render_complete_sound is True

    window = QWidget()
    window.tile_enabled = True
    window.tile_block_size = 1024
    window.tile_overlap = 256
    window.tile_threshold = 2048
    window.reg_downscale_width = 1024
    window.resource_preference = "balanced"
    window.output_name_prefix = ""
    window.output_filename_template = ""
    window.render_complete_sound = True
    window.update_manager = SimpleNamespace(
        auto_download=True,
        include_beta=False,
        set_auto_download=lambda v: None,
        set_include_beta=lambda v: None,
    )
    window.persist_settings = lambda: settings_store.save_window_settings(window)

    dialog = AdvancedSettingsDialog(window)
    try:
        assert dialog.chk_render_complete_sound.isChecked() is True
        assert len(dialog.template_token_buttons) == len(TEMPLATE_TOKENS)

        # Click two token chips and verify live preview updates
        dialog.template_token_buttons["[FOLDER]"].click()
        dialog.template_token_buttons["[METHOD]"].click()
        assert dialog.output_template.text() == "[FOLDER]_[METHOD]"
        assert dialog.output_prefix_preview.text() == "Specimen_01_OpenFocusB.png"

        dialog.output_prefix.setText("run1")
        assert dialog.output_prefix_preview.text() == "run1_Specimen_01_OpenFocusB.png"

        dialog.chk_render_complete_sound.setChecked(False)
        dialog._apply()
        assert dialog.result() == QDialog.DialogCode.Accepted
        assert window.output_filename_template == "[FOLDER]_[METHOD]"
        assert window.render_complete_sound is False

        restored = SimpleNamespace()
        settings_store.load_window_settings(restored)
        assert restored.output_filename_template == "[FOLDER]_[METHOD]"
        assert restored.render_complete_sound is False
    finally:
        dialog.deleteLater()
        window.deleteLater()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# #18 EXIF Exposure Split
# ---------------------------------------------------------------------------

def test_exposure_split_mixed_focus_and_hdr_exif(tmp_path):
    # 3 focus slices x 3 EV brackets (-2 EV, 0 EV, +2 EV) interleaved in capture order
    # Base: f/5.6, ISO 100 -> 1/400s (-2 EV), 1/100s (0 EV), 1/25s (+2 EV)
    spec = [
        ("f1_dark.jpg", 1 / 400.0, 5.6, 100, -2.0),
        ("f1_mid.jpg", 1 / 100.0, 5.6, 100, 0.0),
        ("f1_bright.jpg", 1 / 25.0, 5.6, 100, 2.0),
        ("f2_dark.jpg", 1 / 400.0, 5.6, 100, -2.0),
        ("f2_mid.jpg", 1 / 100.0, 5.6, 100, 0.0),
        ("f2_bright.jpg", 1 / 25.0, 5.6, 100, 2.0),
        ("f3_dark.jpg", 1 / 400.0, 5.6, 100, -2.0),
        ("f3_mid.jpg", 1 / 100.0, 5.6, 100, 0.0),
        ("f3_bright.jpg", 1 / 25.0, 5.6, 100, 2.0),
    ]
    entries = []
    for name, exp, fnum, iso, bias in spec:
        p = _write_exif_jpeg(tmp_path / name, exposure_time=exp, f_number=fnum, iso=iso, exposure_bias=bias)
        entries.append((str(p), np.zeros((24, 32, 3), dtype=np.uint8), None, name))

    infos = read_exposure_infos([e[0] for e in entries], max_workers=4)
    assert len(infos) == 9
    assert all(info.has_exif for info in infos.values())

    labeled = split_by_exposure_with_labels(entries, ev_step=1.0 / 3.0)
    assert len(labeled) == 3
    # Sorted from dark (-2 EV) to mid (0 EV) to bright (+2 EV), capture order preserved within each group
    names_by_group = [[item[3] for item in grp] for _lbl, grp in labeled]
    assert names_by_group == [
        ["f1_dark.jpg", "f2_dark.jpg", "f3_dark.jpg"],
        ["f1_mid.jpg", "f2_mid.jpg", "f3_mid.jpg"],
        ["f1_bright.jpg", "f2_bright.jpg", "f3_bright.jpg"],
    ]


def test_exposure_split_missing_exif_and_bias_fallback(tmp_path):
    # All missing EXIF -> single fallback group preserving order
    no_exif_entries = []
    for idx in range(4):
        p = _write_exif_jpeg(tmp_path / f"plain_{idx}.jpg")
        no_exif_entries.append((str(p), np.zeros((16, 16, 3), dtype=np.uint8), None, f"plain_{idx}.jpg"))
    groups = split_by_exposure(no_exif_entries)
    assert len(groups) == 1
    assert [item[3] for item in groups[0]] == [f"plain_{i}.jpg" for i in range(4)]

    # ExposureBiasValue-only fallback
    bias_entries = []
    for name, bias in [("a1.jpg", -1.0), ("b1.jpg", 1.0), ("a2.jpg", -1.0), ("b2.jpg", 1.0)]:
        p = _write_exif_jpeg(tmp_path / name, exposure_bias=bias)
        bias_entries.append((str(p), np.zeros((16, 16, 3), dtype=np.uint8), None, name))
    bias_groups = split_by_exposure(bias_entries, ev_step=0.33)
    assert len(bias_groups) == 2
    assert [[item[3] for item in g] for g in bias_groups] == [
        ["a1.jpg", "a2.jpg"],
        ["b1.jpg", "b2.jpg"],
    ]

    # EV helpers sanity
    assert compute_ev100(None) is None
    assert compute_ev100(0.0) is None
    assert quantize_ev(-0.001, 0.33) == 0.0


def test_batch_dialog_and_worker_exposure_split_wiring(qapp, tmp_path):
    from dialogs.batch import BatchProcessingDialog
    from ui.workers import BatchWorker

    entries = []
    for name, exp in [
        ("s1_a.jpg", 1 / 200.0),
        ("s1_b.jpg", 1 / 50.0),
        ("s2_a.jpg", 1 / 200.0),
        ("s2_b.jpg", 1 / 50.0),
    ]:
        p = _write_exif_jpeg(tmp_path / name, exposure_time=exp, f_number=4.0, iso=100)
        entries.append((str(p), np.zeros((24, 32, 3), dtype=np.uint8), None, name))

    dlg = BatchProcessingDialog()
    try:
        dlg.rb_single_folder.setChecked(True)
        dlg.on_import_mode_changed()
        assert dlg.split_method_combo.count() == 4
        dlg.single_folder_images_with_times = entries
        dlg.single_folder_folder_path = str(tmp_path)
        exp_idx = dlg.split_method_combo.findData("exposure")
        assert exp_idx >= 0
        dlg.split_method_combo.setCurrentIndex(exp_idx)
        qapp.processEvents()
        method, param = dlg.get_split_settings()
        assert method == "exposure"
        assert pytest.approx(param, abs=0.02) == 0.33
        assert len(dlg.single_folder_stacks) == 2
        assert "2" in dlg.preview_label.text()
    finally:
        dlg.deleteLater()
        qapp.processEvents()

    worker = BatchWorker(
        folder_paths=[],
        output_type="custom",
        output_path=str(tmp_path / "out"),
        processing_settings={
            "fusion_method": "openfocus_b",
            "alignment": "none",
            "output_filename_template": "[FOLDER]_[METHOD]_[FRAMES]",
            "output_name_prefix": "b",
        },
        import_mode="single_folder",
        split_method="exposure",
        split_param=0.33,
        single_folder_images_with_times=entries,
    )
    stacks = worker._split_images_for_processing()
    assert len(stacks) == 2
    stem = worker._format_batch_output_stem(
        "fallback",
        filenames=["s1_a.jpg", "s2_a.jpg"],
        folder_path="HDR_Set_01",
        result=np.zeros((24, 32, 3), dtype=np.uint8),
        frame_count=2,
        fusion_method="openfocus_b",
        alignment="none",
    )
    assert stem == "b_HDR_Set_01_OpenFocusB_2"


# ---------------------------------------------------------------------------
# #17 Folder Monitor / Watch Folder Engine & Dialog
# ---------------------------------------------------------------------------

def test_watch_folder_engine_stabilization_detection_dedup_and_cleanup(qapp, tmp_path):
    from core.watch_folder import WatchFolderConfig
    from ui.watch_folder_engine import FolderMonitorEngine

    watch_dir = tmp_path / "incoming"
    watch_dir.mkdir()
    # Output dir nested INSIDE watch dir to verify recursive-watch guard
    output_dir = watch_dir / "OpenFocus_Output"
    ledger_path = tmp_path / "ledger.json"

    rendered_calls: list[tuple[str, int]] = []

    def fake_render(candidate, config, should_cancel):
        rendered_calls.append((candidate.name, len(candidate.file_paths)))
        out = Path(config.output_dir) / f"{candidate.name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"png-stub")
        return str(out)

    now_box = [100.0]
    engine = FolderMonitorEngine(render_fn=fake_render, clock=lambda: now_box[0])
    events = {"started": [], "stopped": [], "detected": [], "completed": [], "failed": []}
    engine.started.connect(lambda d: events["started"].append(d))
    engine.stopped.connect(lambda: events["stopped"].append(True))
    engine.stack_detected.connect(lambda n, c: events["detected"].append((n, c)))
    engine.stack_completed.connect(lambda n, p, t: events["completed"].append((n, p)))
    engine.stack_failed.connect(lambda n, e: events["failed"].append((n, e)))

    cfg = WatchFolderConfig(
        watch_dir=str(watch_dir),
        output_dir=str(output_dir),
        settle_seconds=2.0,
        poll_interval_ms=60000,
        ledger_path=str(ledger_path),
    )

    try:
        engine.start(cfg)
        assert engine.is_running is True
        assert len(events["started"]) == 1

        # Create a stack subfolder + active .tmp file: must NOT trigger while writing
        stack_a = watch_dir / "Stack_A"
        stack_a.mkdir()
        _write_exif_jpeg(stack_a / "01.jpg")
        _write_exif_jpeg(stack_a / "02.jpg")
        tmp_part = stack_a / "03.jpg.tmp"
        tmp_part.write_bytes(b"partial")

        now_box[0] = 100.0
        assert engine.scan_once() == []
        now_box[0] = 105.0
        assert engine.scan_once() == []

        # Finish writing: remove .tmp and write final frame
        tmp_part.unlink()
        _write_exif_jpeg(stack_a / "03.jpg")

        # First stable observation at t=110.0 -> still settling
        now_box[0] = 110.0
        assert engine.scan_once() == []
        now_box[0] = 111.5
        assert engine.scan_once() == []

        # After settle_seconds (t=112.5) -> stabilized and enqueued!
        now_box[0] = 112.5
        detected = engine.scan_once()
        assert len(detected) == 1
        assert detected[0].name == "Stack_A"

        # Wait for worker completion
        deadline = 0
        while not events["completed"] and deadline < 50:
            qapp.processEvents()
            qapp.thread().msleep(20)
            deadline += 1

        assert len(events["completed"]) == 1
        assert events["completed"][0][0] == "Stack_A"
        assert engine.processed_count == 1
        assert ledger_path.is_file()

        # Re-scanning the same unchanged Stack_A must NOT re-process
        now_box[0] = 120.0
        assert engine.scan_once() == []
        now_box[0] = 125.0
        assert engine.scan_once() == []
        assert len(rendered_calls) == 1

        # Pause suppresses scanning; Resume restores it
        engine.pause()
        assert engine.is_paused is True
        stack_b = watch_dir / "Stack_B"
        stack_b.mkdir()
        _write_exif_jpeg(stack_b / "a.jpg")
        _write_exif_jpeg(stack_b / "b.jpg")
        now_box[0] = 130.0
        assert engine.scan_once() == []
        now_box[0] = 135.0
        assert engine.scan_once() == []

        now_box[0] = 140.0
        engine.resume()  # records Stack_B first_seen at 140.0
        assert engine.is_paused is False
        now_box[0] = 143.0
        detected_b = engine.scan_once()
        assert [c.name for c in detected_b] == ["Stack_B"]

        deadline = 0
        while len(events["completed"]) < 2 and deadline < 50:
            qapp.processEvents()
            qapp.thread().msleep(20)
            deadline += 1
        assert len(events["completed"]) == 2

        # Root-level incoming images batch also detected after settling
        _write_exif_jpeg(watch_dir / "root_01.jpg")
        _write_exif_jpeg(watch_dir / "root_02.jpg")
        now_box[0] = 150.0
        assert engine.scan_once() == []
        now_box[0] = 153.0
        detected_root = engine.scan_once()
        assert len(detected_root) == 1
        assert detected_root[0].is_root_batch is True

        deadline = 0
        while len(events["completed"]) < 3 and deadline < 50:
            qapp.processEvents()
            qapp.thread().msleep(20)
            deadline += 1
        assert len(events["completed"]) == 3

        engine.stop()
        assert engine.is_running is False
        assert len(events["stopped"]) == 1

        # Persisted ledger prevents re-processing across engine restart
        engine2 = FolderMonitorEngine(render_fn=fake_render, clock=lambda: now_box[0])
        try:
            now_box[0] = 200.0
            engine2.start(cfg)
            now_box[0] = 210.0
            assert engine2.scan_once() == []
            assert len(rendered_calls) == 3
        finally:
            engine2.shutdown()
    finally:
        engine.shutdown()


@pytest.mark.parametrize('cancel_exception', ['registration', 'publish'])
def test_watch_cancelled_loose_files_are_retryable_after_reopening(qapp, tmp_path, cancel_exception):
    import json
    from threading import Event

    from core.registration import RegistrationCancelled
    from core.watch_folder import WatchFolderConfig
    from ui.watch_folder_engine import FolderMonitorEngine

    watch = tmp_path / 'incoming'
    first = watch / 'first'
    first.mkdir(parents=True)
    for index in range(2):
        _write_exif_jpeg(first / f'{index}.jpg')
        _write_exif_jpeg(watch / f'{index}.jpg')
    output = tmp_path / 'results'
    ledger = output / '.openfocus_watch_ledger.json'
    config = WatchFolderConfig(str(watch), str(output), settle_seconds=1,
                               poll_interval_ms=60_000, ledger_path=str(ledger))
    entered = Event()
    release = Event()

    def render(candidate, config, cancelled):
        if candidate.is_root_batch:
            entered.set()
            assert release.wait(2) and cancelled()
            if cancel_exception == 'registration':
                raise RegistrationCancelled()
            raise InterruptedError('Export cancelled')
        result = Path(config.output_dir) / 'first.png'
        result.write_bytes(b'finished')
        return str(result)

    engine = FolderMonitorEngine(render_fn=render, clock=lambda: 0.0)
    failed = []
    engine.stack_failed.connect(lambda *args: failed.append(args))
    try:
        engine.start(config)
        candidates = engine.scan_once(now=2.0)
        assert [candidate.is_root_batch for candidate in candidates] == [False, True]
        for _ in range(100):
            qapp.processEvents()
            if entered.wait(.01):
                break
        assert entered.is_set()
        engine.stop()
        release.set()
        engine.shutdown()
        qapp.processEvents()
        assert not failed
        saved = json.loads(ledger.read_text(encoding='utf-8'))
        assert set(saved['stacks']) == {'dir:first'}
        assert saved['root_files'] == []
    finally:
        release.set()
        engine.shutdown()

    reopened = FolderMonitorEngine(render_fn=lambda *_: str(output / 'retried.png'),
                                  clock=lambda: 0.0)
    try:
        reopened.start(config)
        retried = reopened.scan_once(now=2.0)
        assert len(retried) == 1 and retried[0].file_paths == candidates[1].file_paths
    finally:
        reopened.shutdown()


def test_watch_dialog_applies_a_frozen_desktop_render_snapshot(qapp, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QWidget

    from core import multi_focus_fusion, registration
    from core.watch_folder import StackCandidate, _default_render_stack
    from ui.watch_folder_engine import FolderMonitorEngine
    from dialogs.watch_folder import WatchFolderDialog
    from utils import output_sharpen, sensor_cleanup

    host = QWidget()
    parameters = {'kernel_size': 25}
    registration_parameters = {'interpolation': 'linear'}
    host.fusion_parameters_for = lambda method: parameters if method == 'dct' else {}
    host.registration_parameters_for = lambda method: registration_parameters if method == 'ecc' else {}
    host.brightness_option_for = lambda option, method: method == 'dct'
    host.exposure_reference_index = 1
    host.exposure_match_rgb = True
    host.stack_reverse_order = True
    host.reg_downscale_width = 512
    host.tile_block_size = 256
    host.tile_overlap = 16
    host.tile_threshold = 320
    host.ai_batch_size = 3
    host.sharpen_output = True
    host.sharpen_strength = 30
    host.defect_mask_path = str(tmp_path / 'mask.png')
    host.sensor_denoise = True
    host.auto_defect_repair = True
    host.use_gpu = False
    watch = tmp_path / 'watch'
    watch.mkdir()
    paths = tuple(str(_write_exif_jpeg(watch / f'{i}.jpg')) for i in range(2))
    engine = FolderMonitorEngine()
    dialog = WatchFolderDialog(host, engine=engine)
    dialog.watch_dir_edit.setText(str(watch))
    dialog.output_dir_edit.setText(str(tmp_path / 'results'))
    dialog.fusion_combo.setCurrentIndex(dialog.fusion_combo.findData('dct'))
    dialog.align_combo.setCurrentIndex(dialog.align_combo.findData('ecc'))
    dialog.format_combo.setCurrentText('PNG')
    config = dialog.build_config()
    engine.start(config)
    parameters['kernel_size'] = 17
    host.exposure_reference_index = 0
    registration_parameters['interpolation'] = 'cubic'
    config.fusion_parameters['kernel_size'] = 17

    seen = {}

    def repair(images, _cancel):
        seen['repair'] = True
        return images

    def validate(paths, **kwargs):
        seen['sources'] = tuple(paths)

    def clean(frame, *, defect_mask_path, sensor_denoise=False, **kwargs):
        seen['cleanup'] = defect_mask_path, sensor_denoise
        return frame

    def denoise(frame, **kwargs):
        seen['post_denoise'] = True
        return frame

    class Registration:
        def __init__(self, **kwargs):
            seen['registration'] = kwargs

        def process(self, images, **kwargs):
            return images

    class Fusion:
        def __init__(self, **kwargs):
            seen['fusion'] = kwargs

        def fuse(self, frames, **kwargs):
            from core.source_frames import resolve_frame

            return resolve_frame(frames[0])

    def sharpen(image, _cancel, *, strength, **kwargs):
        seen['strength'] = strength
        return image

    monkeypatch.setattr(sensor_cleanup, 'repair_persistent_defects', repair)
    monkeypatch.setattr(sensor_cleanup, 'validate_sensor_source_orientation', validate)
    monkeypatch.setattr(sensor_cleanup, 'load_sensor_defect_mask', lambda *a, **kw: 'loaded mask')
    monkeypatch.setattr(sensor_cleanup, 'require_sensor_cleanup_stack', lambda *a, **kw: None)
    monkeypatch.setattr(sensor_cleanup, 'cleanup_sensor_image', clean)
    monkeypatch.setattr(sensor_cleanup, 'denoise_fused_frame', denoise)
    monkeypatch.setattr(output_sharpen, 'sharpen_output', sharpen)
    monkeypatch.setattr(registration, 'ImageRegistration', Registration)
    monkeypatch.setattr(multi_focus_fusion, 'MultiFocusFusion', Fusion)
    try:
        candidate = StackCandidate('test', 'test', str(watch), paths, 'signature')
        result = _default_render_stack(candidate, engine.config, lambda: False)
        assert Path(result).is_file()
        assert seen['repair'] and seen['sources'] == paths
        assert seen['cleanup'] == ('loaded mask', False) and seen.get('post_denoise') is True
        assert seen['strength'] == 30
        assert seen['registration']['parameters'] == {'interpolation': 'linear'}
        assert seen['registration']['downscale_width'] == 512
        assert seen['registration']['brightness_reference'] == 'last'
        from constants import RESOURCE_PREFERENCE_DEFAULT
        assert seen['fusion'] == {
            'algorithm': 'dct', 'use_gpu': False, 'resource_preference': RESOURCE_PREFERENCE_DEFAULT,
            'fusion_parameters': {'kernel_size': 25}, 'base_frame': 'last', 'sort_mode': 'desc',
            'exposure_match': True, 'exposure_reference_index': None, 'exposure_match_rgb': True,
            'tile_enabled': True,
            'tile_block_size': 256, 'tile_overlap': 16, 'tile_threshold': 320, 'ai_batch_size': 3,
        }
    finally:
        engine.shutdown()
        dialog.close()
        host.close()


def test_watch_dialog_alignment_only_writes_the_full_stack(qapp, tmp_path):
    from PyQt6.QtTest import QSignalSpy
    from PyQt6.QtWidgets import QWidget

    from ui.watch_folder_engine import FolderMonitorEngine
    from dialogs.watch_folder import WatchFolderDialog

    stack = tmp_path / 'watch' / 'stack'
    stack.mkdir(parents=True)
    output = tmp_path / 'results'
    previous = output / 'stack_aligned' / 'previous.png'
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b'previous export')
    image = np.random.default_rng(13).integers(25, 58, size=(72, 96, 3), dtype=np.uint8)
    for index, gain in enumerate((1, 2, 3), 1):
        PILImage.fromarray(image * gain).save(stack / f'{index}.png')

    engine = FolderMonitorEngine(clock=lambda: 100.0)
    parent = QWidget()
    parent.legacy_features = True
    parent.exposure_match = False
    dialog = WatchFolderDialog(parent, engine=engine)
    completed = QSignalSpy(engine.stack_completed)
    try:
        dialog.watch_dir_edit.setText(str(stack.parent))
        dialog.output_dir_edit.setText(str(output))
        dialog.fusion_combo.setCurrentIndex(dialog.fusion_combo.findData('none'))
        dialog.align_combo.setCurrentIndex(dialog.align_combo.findData('openfocus'))
        dialog.format_combo.setCurrentText('PNG')
        assert dialog.start_monitoring()
        engine.scan_once(now=100.0 + engine.config.settle_seconds + 1)
        assert len(completed) or completed.wait(5000)
        name, directory, _, file_count = completed[0]

        assert name == 'stack' and file_count == 3
        assert previous.read_bytes() == b'previous export'
        assert sorted(path.name for path in Path(directory).iterdir()) == ['1.png', '2.png', '3.png']
        for index, gain in enumerate((1, 2, 3), 1):
            with PILImage.open(Path(directory) / f'{index}.png') as written:
                assert abs(float(np.asarray(written).mean()) - float((image * gain).mean())) < 2
        row = dialog.activity_table.rowCount() - 1
        details = dialog.activity_table.item(row, 3).text()
        assert Path(directory).name in details
        assert trans.t('watch_folder_files_written').format(count=3) in details
    finally:
        engine.shutdown()
        dialog.close()


def test_watch_exposure_reference_rejects_a_shifted_stack(tmp_path):
    from dataclasses import replace

    from core.watch_folder import StackCandidate, WatchFolderConfig, _default_render_stack

    watch = tmp_path / 'incoming'
    watch.mkdir()
    bad = watch / '0.png'
    bad.write_bytes(b'invalid PNG')
    image = np.random.default_rng(13).integers(24, 52, size=(64, 96, 3), dtype=np.uint8)
    for index, gain in enumerate((1, 2), 1):
        PILImage.fromarray(image * gain).save(watch / f'{index}.png')
    paths = tuple(str(path) for path in sorted(watch.iterdir()))
    candidate = StackCandidate('stack', 'stack', str(watch), paths, 'signature')
    config = WatchFolderConfig(str(watch), str(tmp_path / 'results'), fusion_method='guided_filter',
                               use_gpu=False, thread_count=1, exposure_reference_index=1)
    with pytest.raises(ValueError, match=trans.t('watch_folder_exposure_reference_incomplete')):
        _default_render_stack(candidate, config, lambda: False)
    assert not list(Path(config.output_dir).rglob('*.png'))

    auto_config = replace(config, exposure_reference_index=None)
    automatic = _default_render_stack(candidate, auto_config, lambda: False)
    complete = replace(candidate, file_paths=paths[1:])
    expected = _default_render_stack(complete, auto_config, lambda: False)
    assert automatic.skipped == 1
    with PILImage.open(automatic.path) as result, PILImage.open(expected) as reference:
        np.testing.assert_array_equal(np.asarray(result), np.asarray(reference))


@pytest.mark.parametrize('loose', [False, True])
def test_watch_expected_frames_waits_for_stable_overshoot(qapp, tmp_path, loose):
    from core.watch_folder import WatchFolderConfig
    from ui.watch_folder_engine import FolderMonitorEngine

    watch = tmp_path / 'watch'
    stack = watch if loose else watch / 'stack'
    stack.mkdir(parents=True)
    clock = [0.0]
    engine = FolderMonitorEngine(clock=lambda: clock[0], can_start_job=lambda: False)
    waits = []
    engine.waiting_frames_changed.connect(waits.append)
    config = WatchFolderConfig(str(watch), str(tmp_path / 'output'), expected_frames=3,
                               settle_seconds=2.0, poll_interval_ms=60_000)
    first = [stack / '01.jpg', stack / '02.jpg']
    extra = [stack / '03.jpg', stack / '04.jpg']
    try:
        engine.start(config)
        for path in first + [stack / '.hidden.jpg', stack / '~hidden.jpg']:
            _write_exif_jpeg(path)
        assert not engine.scan_once()
        clock[0] = 10.0
        assert not engine.scan_once() and waits == [2]
        clock[0] = 30.0
        assert not engine.scan_once() and waits == [2]

        engine.pause()
        assert engine.status == 'paused' and engine.waiting_frames == 0
        extra[0].touch()
        _write_exif_jpeg(extra[1])
        assert not engine.scan_once()
        engine.resume()
        clock[0] = 40.0
        assert not engine.scan_once() and engine.waiting_frames == 0

        _write_exif_jpeg(extra[0])
        temp = stack / 'writing.jpg.part'
        temp.write_bytes(b'pending')
        assert not engine.scan_once()
        clock[0] = 50.0
        temp.unlink()
        assert not engine.scan_once()
        clock[0] = 53.0
        candidate, = engine.scan_once()
        assert candidate.is_root_batch == loose
        assert candidate.file_paths == tuple(str(path) for path in first + extra)
        assert not engine.scan_once() and waits == [2, 0]
        engine.stop()
        assert engine.status == 'idle' and engine.queue_size == 0
    finally:
        engine.shutdown()


def test_watch_expected_frames_reloads_without_starting(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings

    from dialogs import watch_folder
    from locales._catalog import load_feature

    watch_templates_translations = load_feature('watch_templates')

    path = str(tmp_path / 'watch.ini')
    monkeypatch.setattr(watch_folder, 'get_settings', lambda: QSettings(path, QSettings.Format.IniFormat))
    source = tmp_path / 'source'
    source.mkdir()
    _write_exif_jpeg(source / '01.jpg')
    dialog = watch_folder.WatchFolderDialog()
    try:
        assert dialog.build_config().expected_frames == 0
        dialog.watch_dir_edit.setText(str(source))
        dialog.output_dir_edit.setText(str(tmp_path / 'output'))
        dialog.expected_frames_spin.setValue(4)
        assert dialog.start_monitoring()
        dialog.btn_pause.click()
    finally:
        dialog.close()
        dialog.engine.shutdown()

    reopened = watch_folder.WatchFolderDialog()
    original_language = trans.current_lang
    try:
        assert reopened.build_config().expected_frames == 4
        assert not reopened.engine.is_running
        assert reopened.start_monitoring()
        reopened.engine.scan_once(now=reopened.engine._clock() + 10)
        for language, strings in watch_templates_translations.items():
            trans.set_language(language)
            reopened.retranslate_ui()
            assert reopened.expected_frames_spin.specialValueText() == strings['watch_folder_expected_frames_off']
            assert reopened.lbl_expected_frames.text() == strings['watch_folder_expected_frames_label']
            assert reopened.expected_frames_spin.toolTip() == strings['watch_folder_expected_frames_hint']
            assert reopened.lbl_status_badge.text() == strings['watch_folder_wait_expected_frames'].format(
                count=1, expected=4,
            )
    finally:
        trans.set_language(original_language)
        reopened.close()
        reopened.engine.shutdown()


@pytest.mark.skipif(os.name != 'nt', reason='NTFS hidden attributes')
@pytest.mark.parametrize('initial_expected', [0, 3])
def test_watch_expected_frames_retry_keeps_hidden_file_policy(qapp, tmp_path, initial_expected):
    import ctypes
    import stat
    from dataclasses import replace

    from PyQt6.QtTest import QSignalSpy

    from core.watch_folder import WatchFolderConfig
    from ui.watch_folder_engine import FolderMonitorEngine

    watch = tmp_path / 'watch'
    stack = watch / 'capture'
    stack.mkdir(parents=True)
    visible = [stack / f'{index}.jpg' for index in range(3)]
    hidden = stack / 'hidden.jpg'
    for path in (*visible, hidden):
        _write_exif_jpeg(path)
    assert ctypes.windll.kernel32.SetFileAttributesW(str(hidden), stat.FILE_ATTRIBUTE_HIDDEN)
    expected = visible if initial_expected else [*visible, hidden]
    output = tmp_path / 'output'
    config = WatchFolderConfig(str(watch), str(output), expected_frames=initial_expected,
                               settle_seconds=1, poll_interval_ms=60_000)
    calls = []
    clock = [0.0]

    def render(candidate, _config, _cancelled):
        calls.append(candidate.file_paths)
        if len(calls) == 1:
            raise ValueError('Recoverable decode failure')
        return str(output / 'capture.png')

    engine = FolderMonitorEngine(clock=lambda: clock[0], render_fn=render)
    failed = QSignalSpy(engine.stack_failed)
    complete = QSignalSpy(engine.stack_completed)
    try:
        engine.start(config)
        clock[0] += 2
        engine.scan_once()
        assert len(failed) or failed.wait(3000)
        job = failed[0][2]
        engine.stop()
        engine.start(replace(config, expected_frames=0 if initial_expected else 3))
        assert engine.retry(job)
        clock[0] += 2
        engine.scan_once()
        assert len(complete) or complete.wait(3000)
        assert calls == [tuple(map(str, expected))] * 2
    finally:
        engine.shutdown()


@pytest.mark.parametrize('loose', [False, True])
@pytest.mark.parametrize('fully_unreadable', [False, True])
@pytest.mark.parametrize('expected_frames', [0, 3])
def test_watch_monitor_retries_repaired_inputs(qapp, tmp_path, monkeypatch, loose, fully_unreadable, expected_frames):
    import json

    from PyQt6.QtCore import QSettings, Qt
    from PyQt6.QtTest import QSignalSpy, QTest
    from PyQt6.QtWidgets import QWidget

    from ui.watch_folder_engine import FolderMonitorEngine
    from dialogs import watch_folder
    from utils.design_tokens import palette

    preferences = str(tmp_path / 'watch.ini')
    monkeypatch.setattr(watch_folder, 'get_settings', lambda: QSettings(preferences, QSettings.Format.IniFormat))

    watch = tmp_path / 'watch'
    stack = watch if loose else watch / 'stack'
    stack.mkdir(parents=True)
    output = tmp_path / 'output'
    output.mkdir()
    ledger = output / '.openfocus_watch_ledger.json'
    name = 'watch_batch_001' if loose else 'stack'
    previous = output / f'{name}.png'
    image = np.random.default_rng(21).integers(24, 85, size=(64, 96, 3), dtype=np.uint8)
    PILImage.fromarray(image).save(previous)
    previous_bytes = previous.read_bytes()
    paths = [stack / f'{index}.png' for index in range(3)]
    malformed = paths if fully_unreadable else paths[:1]
    for path in paths:
        if path in malformed:
            path.write_bytes(b'malformed PNG file')
        else:
            PILImage.fromarray(image).save(path)

    now = [100.0]
    engine = FolderMonitorEngine(clock=lambda: now[0])
    host = QWidget()
    host.use_gpu = False
    host.thread_count = 1
    dialog = watch_folder.WatchFolderDialog(host, engine=engine)
    partial = QSignalSpy(engine.stack_partial)
    failed = QSignalSpy(engine.stack_failed)
    completed = QSignalSpy(engine.stack_completed)
    outcomes = failed if fully_unreadable else partial
    status_key = 'watch_folder_event_failed' if fully_unreadable else 'watch_folder_event_partial'
    color_key = 'danger' if fully_unreadable else 'warning'

    def advance_settle():
        now[0] += engine.config.settle_seconds + 1
        return engine.scan_once()

    def click_retry():
        assert dialog.btn_retry.isEnabled()
        QTest.mouseClick(dialog.btn_retry, Qt.MouseButton.LeftButton)
        QTest.mouseClick(dialog.btn_retry, Qt.MouseButton.LeftButton)
        assert not dialog.btn_retry.isEnabled()
        row = dialog.activity_table.rowCount() - 1
        assert dialog.activity_table.item(row, 2).text() == trans.t('watch_folder_event_retry_queued')

    try:
        dialog.show()
        dialog.watch_dir_edit.setText(str(watch))
        dialog.output_dir_edit.setText(str(output))
        dialog.fusion_combo.setCurrentIndex(dialog.fusion_combo.findData('guided_filter'))
        dialog.align_combo.setCurrentIndex(dialog.align_combo.findData('none'))
        dialog.format_combo.setCurrentText('PNG')
        dialog.expected_frames_spin.setValue(expected_frames)
        assert dialog.start_monitoring()
        assert len(advance_settle()) == 1
        # The first CPU render may compile the guided-filter kernels.
        assert len(outcomes) or outcomes.wait(30_000)
        row = dialog.activity_table.rowCount() - 1
        status = dialog.activity_table.item(row, 2)
        assert status.text() == trans.t(status_key)
        for theme in ('light', 'dark', 'gray'):
            dialog.apply_theme(theme)
            assert status.foreground().color().name() == palette(theme)[color_key].lower()
        original_language = trans.current_lang
        try:
            for language in ('de', 'ja', 'zh'):
                trans.set_language(language)
                dialog.retranslate_ui()
                assert status.text() == trans.t(status_key)
                assert dialog.btn_retry.text() == trans.t('watch_folder_btn_retry')
        finally:
            trans.set_language(original_language)
            dialog.retranslate_ui()
        originals = {previous: previous_bytes}
        if not fully_unreadable:
            _, partial_path, _, skipped = partial[0]
            assert skipped == 1
            assert trans.t('watch_folder_skipped_inputs').format(count=1) in dialog.activity_table.item(row, 3).text()
            originals[Path(partial_path)] = Path(partial_path).read_bytes()
        assert set(output.glob('*.png')) == set(originals)
        assert not ledger.exists() and not completed and engine.processed_count == 0
        assert not (partial if fully_unreadable else failed)
        assert not advance_settle()

        # A queued retry waits while paused. Stop clears that request while the log stays actionable.
        dialog.btn_pause.click()
        click_retry()
        assert not advance_settle() and len(outcomes) == 1
        dialog.btn_stop.click()
        assert not dialog.btn_retry.isEnabled()
        if expected_frames:
            dialog.expected_frames_spin.setValue(4)
        assert dialog.start_monitoring()
        assert not advance_settle() and dialog.btn_retry.isEnabled()

        # Trying the same unreadable input again adds a new outcome without another partial export.
        click_retry()
        assert len(advance_settle()) == 1
        assert len(outcomes) == 2 or outcomes.wait(5000)
        assert len(outcomes) == 2
        assert {path: path.read_bytes() for path in output.glob('*.png')} == originals
        dialog.btn_clear_log.click()
        assert dialog.activity_table.rowCount() == 1
        dialog.activity_table.selectRow(0)

        # Repair the original names directly. A new loose file must stay out of this batch.
        for path in malformed:
            PILImage.fromarray(image * 2).save(path)
        if loose:
            PILImage.fromarray(image).save(stack / 'unrelated.png')
        assert not advance_settle() and not advance_settle()
        transfer = stack / 'repair.png.tmp'
        transfer.write_bytes(b'transfer in progress')
        click_retry()
        assert not advance_settle()
        transfer.unlink()
        assert len(advance_settle()) == 1
        assert len(completed) == 1 or completed.wait(5000)
        assert len(completed) == 1 and completed[0][0] == name and engine.processed_count == 1
        assert Path(completed[0][1]) not in originals
        with PILImage.open(completed[0][1]) as result:
            assert result.size == (96, 64)
        assert {path: path.read_bytes() for path in originals} == originals
        assert not dialog.btn_retry.isEnabled()
        saved = json.loads(ledger.read_text(encoding='utf-8'))
        assert len(saved['stacks']) == 1
        assert sorted(Path(path).name for path in saved['root_files']) == (
            sorted(path.name for path in paths) if loose else []
        )
        dialog.btn_stop.click()
        dialog.expected_frames_spin.setValue(expected_frames)
        assert dialog.start_monitoring()
        assert not advance_settle() and not advance_settle()
        assert len(list(output.glob('*.png'))) == len(originals) + 1
        if not loose and not fully_unreadable:
            # A repaired snapshot that matches a prior success needs no new export.
            frame = malformed[0]
            repaired_bytes = frame.read_bytes()
            original_stat = frame.stat()
            frame.write_bytes(b'corrupted again')
            engine.scan_once()
            assert len(advance_settle()) == 1
            assert len(partial) == 3 or partial.wait(5000)
            frame.write_bytes(repaired_bytes)
            os.utime(frame, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            paths_before_retry = set(output.glob('*.png'))
            click_retry()
            assert not advance_settle() and not dialog.btn_retry.isEnabled()
            assert len(completed) == 1 and set(output.glob('*.png')) == paths_before_retry
    finally:
        engine.shutdown()
        dialog.close()
        host.close()


@pytest.mark.parametrize('stop_before_publish', [True, False])
def test_watch_stop_at_repaired_retry_publish(qapp, tmp_path, monkeypatch, stop_before_publish):
    from threading import Event

    from PyQt6.QtTest import QSignalSpy

    from core import watch_folder
    from ui.watch_folder_engine import FolderMonitorEngine

    watch = tmp_path / 'watch'
    watch.mkdir()
    bad = watch / 'bad.jpg'
    bad.write_bytes(b'malformed JPEG')
    for index in range(2):
        _write_exif_jpeg(watch / f'{index}.jpg')
    output = tmp_path / 'results'
    ledger = output / 'ledger.json'
    config = watch_folder.WatchFolderConfig(
        str(watch), str(output), fusion_method='guided_filter', settle_seconds=0,
        poll_interval_ms=60_000, ledger_path=str(ledger), thread_count=1, use_gpu=False,
    )
    engine = FolderMonitorEngine()
    partial = QSignalSpy(engine.stack_partial)
    completed = QSignalSpy(engine.stack_completed)
    entered, release = Event(), Event()
    publish = watch_folder.publish_unique

    def rendezvous():
        entered.set()
        assert release.wait(5)

    def publish_at_stop(path, writer, **kwargs):
        if stop_before_publish:
            rendezvous()
        result = publish(path, writer, **kwargs)
        if not stop_before_publish:
            rendezvous()
        return result

    try:
        engine.start(config)
        # This case can also run alone, with a cold guided-filter cache.
        assert len(partial) == 1 or partial.wait(30_000)
        job, first_output, _, _ = partial[0]
        first_output = Path(first_output)
        first_bytes = first_output.read_bytes()
        _write_exif_jpeg(bad)
        monkeypatch.setattr(watch_folder, 'publish_unique', publish_at_stop)
        assert engine.retry(job) and not engine.retry(job)
        worker = engine._active_worker
        assert worker is not None and entered.wait(5)
        engine.stop()
        engine.start(config)
        assert not engine.scan_once() and not engine.can_retry(job)
        release.set()
        assert worker.wait(5000)
        qapp.processEvents()
        assert first_output.read_bytes() == first_bytes
        assert not engine.scan_once()
        if stop_before_publish:
            assert not ledger.exists() and set(output.glob('*.png')) == {first_output}
            assert engine.retry(job)
            assert len(completed) == 1 or completed.wait(5000)
        assert ledger.exists() and len(list(output.glob('*.png'))) == 2
        assert not engine.retry(job)
    finally:
        release.set()
        engine.shutdown()
        qapp.processEvents()


@pytest.mark.parametrize('stop_at', [
    'before_publish', 'after_publish', 'restart_same', 'restart_elsewhere', 'restart_shared_output',
])
def test_watch_stop_keeps_publication_and_ledger_consistent(qapp, tmp_path, monkeypatch, stop_at):
    from dataclasses import replace
    import json
    from shutil import copy2
    from threading import Event

    from PyQt6.QtTest import QSignalSpy

    from core import watch_folder
    from ui.watch_folder_engine import FolderMonitorEngine

    watch = tmp_path / 'watch'
    stack = watch / 'stack'
    stack.mkdir(parents=True)
    for index in range(3):
        _write_exif_jpeg(stack / f'{index}.jpg')
    output = tmp_path / 'results'
    previous = output / 'stack_aligned' / 'previous.png'
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b'an earlier result')
    ledger = output / 'ledger.json'
    config = watch_folder.WatchFolderConfig(str(watch), str(output), fusion_method='none',
                                            settle_seconds=0, poll_interval_ms=60_000,
                                            ledger_path=str(ledger), thread_count=1)
    engine = FolderMonitorEngine()
    completed = QSignalSpy(engine.stack_completed)
    entered, release = Event(), Event()
    publish = watch_folder.publish_unique

    def rendezvous():
        entered.set()
        if not release.wait(5):
            raise TimeoutError('Stop did not release the export')

    def wait_at_last_frame(path, writer, **kwargs):
        last = Path(path).name == '2.png'
        if last and stop_at == 'before_publish':
            rendezvous()
        result = publish(path, writer, **kwargs)
        if last and stop_at != 'before_publish':
            rendezvous()
        return result

    monkeypatch.setattr(watch_folder, 'publish_unique', wait_at_last_frame)
    try:
        engine.start(config)
        worker = engine._active_worker
        assert worker is not None and entered.wait(5)
        engine.stop()
        if stop_at == 'restart_same':
            engine.start(config)
        elif stop_at in ('restart_elsewhere', 'restart_shared_output'):
            other_watch = tmp_path / 'other-incoming'
            (other_watch / stack.name).mkdir(parents=True)
            if stop_at == 'restart_shared_output':
                for frame in stack.iterdir():
                    copy2(frame, other_watch / stack.name / frame.name)
                other_output, other_ledger = output, ledger
            else:
                other_output = tmp_path / 'other-results'
                other_ledger = other_output / 'ledger.json'
            other_config = replace(config, watch_dir=str(other_watch), output_dir=str(other_output),
                                   ledger_path=str(other_ledger))
            engine.start(other_config)
        if stop_at.startswith('restart'):
            assert engine.scan_once() == []
        release.set()
        assert worker.wait(5000)
        if stop_at == 'after_publish':
            engine.shutdown()
        else:
            qapp.processEvents()

        if stop_at == 'restart_shared_output':
            assert len(completed) == 1 or completed.wait(5000)
        assert previous.read_bytes() == b'an earlier result'
        files = sorted(path.name for path in output.glob('stack_aligned_*/*.png'))
        if stop_at == 'before_publish':
            assert files == [] and not ledger.exists()
        else:
            expected_frames = ['0.png', '1.png', '2.png']
            assert files == (sorted(expected_frames * 2) if stop_at == 'restart_shared_output' else expected_frames)
            assert set(json.loads(ledger.read_text(encoding='utf-8'))['stacks']) == {'dir:stack'}
            if stop_at == 'restart_elsewhere':
                assert not other_ledger.exists()
            elif stop_at == 'restart_shared_output':
                engine.start(config)
                assert not engine.scan_once() and engine._active_worker is None
                engine.start(other_config)
                assert not engine.scan_once() and engine._active_worker is None
            else:
                if stop_at == 'after_publish':
                    qapp.processEvents()
                    engine.start(config)
                assert engine.scan_once() == [] and engine._active_worker is None
    finally:
        release.set()
        engine.shutdown()
        qapp.processEvents()


@pytest.mark.parametrize('cancelled', [False, True])
def test_watch_alignment_export_rolls_back_incomplete_stack(tmp_path, monkeypatch, cancelled):
    from core.watch_folder import StackCandidate, WatchFolderConfig, _default_render_stack
    from utils import image_utils

    watch = tmp_path / 'watch'
    watch.mkdir()
    paths = tuple(str(_write_exif_jpeg(watch / f'{i}.jpg')) for i in range(3))
    output = tmp_path / 'results'
    config = WatchFolderConfig(str(watch), str(output), fusion_method='none')
    candidate = StackCandidate('test', 'test', str(watch), paths, 'signature')
    write_image = image_utils.imwrite_auto
    writes = 0

    def interrupted_save(*args, **kwargs):
        nonlocal writes
        writes += 1
        if writes == 2 and not cancelled:
            return False
        return write_image(*args, **kwargs)

    monkeypatch.setattr(image_utils, 'imwrite_auto', interrupted_save)
    with pytest.raises(InterruptedError if cancelled else OSError):
        _default_render_stack(candidate, config, lambda: cancelled and writes == 2)
    assert writes == 2
    assert not list(output.iterdir())


def test_watch_folder_dialog_themes_and_menu_wiring(qapp, tmp_path):
    from PyQt6.QtWidgets import QMainWindow
    from ui.watch_folder_engine import FolderMonitorEngine
    from dialogs.watch_folder import WatchFolderDialog
    from ui.menus import setup_menus

    # 1. Menu wiring check
    host = QMainWindow()
    host.ui_objs = {}
    stub = lambda *a, **k: None
    host.export_manager = SimpleNamespace(
        save_result=stub,
        save_result_stack=stub,
        save_as_gif=stub,
        save_stack_as_multipage_tiff=stub,
        save_as_video=stub,
        save_processed_input_stack=stub,
    )
    host.output_manager = SimpleNamespace(export_all_results=stub)
    host.source_manager = SimpleNamespace(
        clear_image_stack=stub, reset_current_stack=stub, prompt_and_load_frames=stub
    )
    host.label_manager = SimpleNamespace(
        show_add_label_dialog=stub,
        delete_registered_labels=stub,
        delete_input_labels=stub,
        delete_output_labels=stub,
        delete_all_labels=stub,
    )
    for name in (
        "open_folder_dialog", "open_video_dialog", "open_project_dialog",
        "save_project_dialog", "open_template_dialog", "save_template_dialog",
        "undo", "redo", "rotate_stack", "flip_stack", "resize_all_images",
        "show_retouch_dialog", "show_standalone_retouch", "show_batch_processing_dialog",
        "show_compare_dialog", "show_depth_map_dialog", "show_scale_bar_dialog",
        "show_watermark_dialog", "remove_watermark", "remove_scale_bar",
        "show_advanced_settings_dialog", "restore_default_settings", "set_use_gpu",
        "apply_theme", "set_language", "check_for_updates", "install_update_now",
        "show_quick_start", "show_feedback_dialog", "show_contact_info",
        "show_account_dialog",
    ):
        setattr(host, name, stub)
    opened = []
    host.show_watch_folder_dialog = lambda: opened.append(True)
    setup_menus(host)
    assert "action_watch_folder" in host.ui_objs
    host.ui_objs["action_watch_folder"].trigger()
    assert opened == [True]
    host.close()
    host.deleteLater()

    # 2. Dialog UI & themes (Light, Dark, Gray)
    watch_dir = tmp_path / "watch"
    out_dir = tmp_path / "output"
    watch_dir.mkdir()
    out_dir.mkdir()

    engine = FolderMonitorEngine(render_fn=lambda c, cfg, sc: str(out_dir / f"{c.name}.png"))
    dlg = WatchFolderDialog(engine=engine, theme="light")
    try:
        assert dlg.isModal() is False
        dlg.watch_dir_edit.setText(str(watch_dir))
        dlg.output_dir_edit.setText(str(out_dir))
        dlg.add_log_entry("Stack_01", "watch_folder_event_completed", "Stack_01.png (1.2s)", level="success")
        assert dlg.activity_table.rowCount() == 1

        for theme in ("light", "dark", "gray"):
            dlg.apply_theme(theme)
            assert dlg._theme == theme
            assert dlg.styleSheet()

        assert dlg.start_monitoring() is True
        assert dlg.btn_start.isEnabled() is False
        assert dlg.btn_pause.isEnabled() is True
        assert dlg.btn_stop.isEnabled() is True

        dlg.toggle_pause()
        assert dlg.engine.is_paused is True
        dlg.stop_monitoring()
        assert dlg.engine.is_running is False
        assert dlg.btn_start.isEnabled() is True
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.processEvents()


def test_watch_methods_restore_by_folder_pair(qapp, tmp_path, monkeypatch):
    import json

    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QWidget

    from dialogs import watch_folder
    from utils.settings_store import MAX_WATCH_FOLDER_PAIRS, WATCH_FOLDER_METHODS_KEY

    settings_path = str(tmp_path / 'watch.ini')
    store = QSettings(settings_path, QSettings.Format.IniFormat)
    monkeypatch.setattr(watch_folder, 'get_settings', lambda: store)
    source, destination = tmp_path / 'source', tmp_path / 'destination'
    source.mkdir()
    store.setValue(watch_folder.WATCH_INPUT_DIR_KEY, str(source))
    store.setValue(watch_folder.WATCH_OUTPUT_DIR_KEY, str(destination))
    parent = QWidget()
    parent.legacy_features = True
    parent.current_fusion_method = lambda: 'dct'
    parent.current_alignment_method = lambda: 'ecc'

    def selected(dialog):
        return dialog.fusion_combo.currentData(), dialog.align_combo.currentData()

    dialog = watch_folder.WatchFolderDialog(parent)
    try:
        assert selected(dialog) == ('dct', 'ecc')  # Legacy settings contained only paths.
        dialog.fusion_combo.setCurrentIndex(dialog.fusion_combo.findData('none'))
        dialog.align_combo.setCurrentIndex(dialog.align_combo.findData('homography'))
        assert dialog.start_monitoring()
    finally:
        dialog.close()

    store.sync()
    store = QSettings(settings_path, QSettings.Format.IniFormat)
    parent.legacy_features = False
    warnings = []
    monkeypatch.setattr(watch_folder._qt_widgets.QMessageBox, 'warning', lambda _parent, _title, message: warnings.append(message))
    reopened = watch_folder.WatchFolderDialog(parent)
    try:
        assert selected(reopened) == ('none', 'homography')
        assert not reopened.align_combo.model().item(reopened.align_combo.currentIndex()).isEnabled()
        assert not reopened.start_monitoring()
        assert warnings == [trans.t('legacy_alignment_locked_hint')]
        reopened.output_dir_edit.setText(str(tmp_path / 'other'))
        assert selected(reopened) == ('dct', 'ecc')
        assert [reopened.align_combo.itemData(i) for i in range(reopened.align_combo.count())] == ['none', 'ecc', 'openfocus']
        reopened.output_dir_edit.setText(str(destination / '..' / destination.name))
        assert selected(reopened) == ('none', 'homography')
        parent.legacy_features = True
        reopened.refresh_alignment_choices()
        assert reopened.start_monitoring()
        assert (reopened.engine.config.fusion_method, reopened.engine.config.alignment_method) == ('none', 'homography')
    finally:
        reopened.close()

    pair = watch_folder.watch_folder_pair(str(source), str(destination))
    preferences = json.loads(store.value(WATCH_FOLDER_METHODS_KEY))
    preferences[pair]['fusion'] = 'removed-fusion-id'
    store.setValue(WATCH_FOLDER_METHODS_KEY, json.dumps(preferences))
    fallback = watch_folder.WatchFolderDialog(parent)
    try:
        assert selected(fallback) == ('dct', 'homography')
        for index in range(MAX_WATCH_FOLDER_PAIRS):
            fallback.output_dir_edit.setText(str(tmp_path / f'destination-{index}'))
            assert fallback.start_monitoring()
            fallback.stop_monitoring()
        preferences = json.loads(store.value(WATCH_FOLDER_METHODS_KEY))
        assert len(preferences) == MAX_WATCH_FOLDER_PAIRS
        assert pair not in preferences
    finally:
        fallback.close()
        parent.close()


def test_watch_pause_finishes_active_job_and_holds_queue(qapp, tmp_path):
    from threading import Event

    from PyQt6.QtTest import QSignalSpy

    from ui.watch_folder_engine import FolderMonitorEngine
    from dialogs.watch_folder import WatchFolderDialog

    source, destination = tmp_path / 'source', tmp_path / 'destination'
    for name in ('First', 'Second'):
        stack = source / name
        stack.mkdir(parents=True)
        for index in range(2):
            _write_exif_jpeg(stack / f'{index}.jpg')

    entered, release = Event(), Event()
    rendered = []

    def render(candidate, config, should_cancel):
        rendered.append(candidate.name)
        if len(rendered) == 1:
            entered.set()
            if not release.wait(5):
                raise TimeoutError('First watch job did not receive its release')
        if should_cancel():
            raise RuntimeError('Pause cancelled the active watch job')
        output = Path(config.output_dir) / f'{candidate.name}.jpg'
        output.write_bytes(Path(candidate.file_paths[0]).read_bytes())
        return str(output)

    now = [100.0]
    engine = FolderMonitorEngine(render_fn=render, clock=lambda: now[0])
    dialog = WatchFolderDialog(engine=engine)
    completed = QSignalSpy(engine.stack_completed)
    try:
        dialog.show()
        dialog.watch_dir_edit.setText(str(source))
        dialog.output_dir_edit.setText(str(destination))
        dialog.btn_start.click()
        now[0] += engine.config.settle_seconds + 1
        assert {candidate.name for candidate in engine.scan_once()} == {'First', 'Second'}
        worker = engine._active_worker
        assert worker is not None and entered.wait(5)
        assert dialog.btn_pause.toolTip() == trans.t('watch_folder_pause_hint')
        dialog.btn_pause.click()
        assert dialog.btn_pause.text() == trans.t('watch_folder_btn_resume')
        release.set()
        assert worker.wait(5000)
        qapp.processEvents()
        assert [result[0] for result in completed] == rendered
        assert len(rendered) == 1

        dialog.btn_pause.click()
        assert len(completed) == 2 or completed.wait(5000)
        assert {result[0] for result in completed} == {'First', 'Second'}
    finally:
        release.set()
        engine.shutdown()
        dialog.close()


def test_watch_language_switch_preserves_running_selection_and_existing_rows(qapp, tmp_path):
    from unittest.mock import patch

    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QSignalSpy
    from core.algorithms import FUSION_DEFAULT, get_fusion, registration_algorithms
    from dialogs.watch_folder import WatchFolderDialog
    from ui.algorithm_combo import fusion_label, fusion_method_groups
    from ui.context_help import IllustratedHelpDialog, resolve_help_target

    old_lang = trans.current_lang
    trans.set_language('en')
    dialog = WatchFolderDialog()
    try:
        source = tmp_path / 'source'
        source.mkdir()
        dialog.watch_dir_edit.setText(str(source))
        dialog.output_dir_edit.setText(str(tmp_path / 'output'))
        for combo, default in ((dialog.fusion_combo, FUSION_DEFAULT), (dialog.align_combo, 'none')):
            combo.setCurrentIndex(next(
                index for index in range(combo.count())
                if combo.itemData(index) not in (None, 'none', default)
                and combo.model().item(index).isEnabled()
            ))
        methods = (dialog.fusion_combo.currentData(), dialog.align_combo.currentData())
        alignment = next(spec for spec in registration_algorithms() if spec.id == methods[1])
        changes = (QSignalSpy(dialog.fusion_combo.currentIndexChanged),
                   QSignalSpy(dialog.align_combo.currentIndexChanged))
        dialog.settle_spin.setValue(3.5)
        dialog.btn_start.click()
        snapshot = dialog.engine.config
        dialog.engine.stack_detected.emit('stack', 7)
        row = dialog.activity_table.rowCount() - 1
        item = dialog.activity_table.item(row, 3)
        for code, paused, count_label in [('es', False, '7 fotogramas'), ('ja', True, '7 フレーム')]:
            if paused:
                dialog.btn_pause.click()
            with patch.object(dialog.engine, 'scan_once', wraps=dialog.engine.scan_once) as scan:
                trans.set_language(code)
                dialog.retranslate_ui()
                scan.assert_not_called()
            assert dialog.engine.is_running and dialog.engine.is_paused == paused
            assert dialog.engine.config is snapshot
            assert dialog.settle_spin.value() == 3.5
            assert (dialog.fusion_combo.currentData(), dialog.align_combo.currentData()) == methods
            assert item.text() == item.toolTip() == count_label
            assert dialog.activity_table.item(row, 2).text() == trans.t('watch_folder_event_detected')
            assert dialog.lbl_settle.toolTip() == dialog.settle_spin.toolTip() == trans.t('watch_folder_settle_hint')
            _, topic = resolve_help_target(dialog.settle_spin)
            assert topic == 'watch_settle'
            help_dialog = IllustratedHelpDialog(topic, dialog)
            assert trans.t('ctx_help_watch_settle_title') in help_dialog.windowTitle()
            help_dialog.deleteLater()
            assert dialog.fusion_combo.currentText() == fusion_label(get_fusion(methods[0]))
            assert dialog.align_combo.currentText() == trans.t(alignment.label_key)
            assert dialog.fusion_combo.itemText(1) == next(fusion_method_groups())[0]
            for combo in (dialog.fusion_combo, dialog.align_combo):
                assert not combo.isEnabled()
                assert combo.itemData(combo.currentIndex(), Qt.ItemDataRole.ToolTipRole)
        assert not any(len(spy) for spy in changes)
    finally:
        dialog.close()
        dialog.deleteLater()
        trans.set_language(old_lang)


def test_new_i18n_keys_exist_in_all_12_languages():
    required_keys = (
        "output_template_label",
        "render_complete_sound_label",
        "batch_split_exposure",
        "batch_ev_step",
        "batch_preview_fmt_exposure",
        "action_watch_folder",
        "watch_folder_title",
        "watch_folder_btn_start",
        "watch_folder_btn_pause",
        "watch_folder_pause_hint",
        "watch_folder_btn_stop",
        "watch_folder_btn_open_output",
        "watch_folder_event_partial",
        "watch_folder_skipped_inputs",
        "watch_folder_btn_retry",
        "watch_folder_event_retry_queued",
    )
    assert len(trans.PACK_ORDER) == 12
    for code in trans.PACK_ORDER:
        table = trans.translations[code]
        for key in required_keys:
            assert table.get(key), f"{code}: missing translation for {key}"


def test_watch_and_mosaic_localization_placeholders_match_across_packs():
    from string import Formatter

    expected = {
        'render_queue_frames_count': {'count'},
        'watch_folder_files_written': {'count'},
        'watch_folder_skipped_inputs': {'count'},
        'watch_folder_settle_hint': set(),
        'ctx_help_watch_settle_title': set(),
        'ctx_help_watch_settle_body': set(),
        'ctx_help_watch_settle_tips': set(),
        'mosaic_source_decode_failed': {'path'},
        'mosaic_mask_single_image': set(),
        'mosaic_mask_native_dimensions': set(),
        'mosaic_preview_creation_failed': set(),
    }
    english = trans.translations['en']
    for code in trans.PACK_ORDER:
        for key, fields in expected.items():
            message = trans.translations[code][key]
            placeholders = {name for _, name, _, _ in Formatter().parse(message) if name is not None}
            assert message and placeholders == fields, (code, key)
            if code != 'en' and key.startswith(('mosaic_', 'ctx_help_')):
                assert message != english[key], (code, key)


def test_watch_partial_retry_rerenders_after_partial_frame_repair(tmp_path):
    """Repairing some (not all) corrupt frames must re-render instead of returning stale partial output."""
    from core import watch_folder
    from ui.watch_folder_engine import FolderMonitorEngine

    stack_dir = tmp_path / 'stack'
    stack_dir.mkdir()
    good0 = stack_dir / '0.jpg'
    good1 = stack_dir / '1.jpg'
    bad2 = stack_dir / '2.jpg'
    bad3 = stack_dir / '3.jpg'
    _write_exif_jpeg(good0, color=(20, 20, 20))
    _write_exif_jpeg(good1, color=(40, 40, 40))
    bad2.write_bytes(b'corrupt frame 2')
    bad3.write_bytes(b'corrupt frame 3')

    out_dir = tmp_path / 'out'
    cfg = watch_folder.WatchFolderConfig(
        str(stack_dir), str(out_dir), fusion_method='guided_filter', settle_seconds=0,
        thread_count=1, use_gpu=False,
    )
    paths = tuple(str(p) for p in (good0, good1, bad2, bad3))
    candidate = watch_folder.StackCandidate('dir:stack', 'stack', str(stack_dir), paths, 'sig1')

    first = watch_folder._default_render_stack(candidate, cfg, lambda: False)
    assert isinstance(first, watch_folder._PartialRender)
    assert first.skipped == 2
    assert first.readable_signature

    # Retrying with identical readable inputs short-circuits cleanly without creating a new file.
    unchanged = watch_folder._default_render_stack(
        candidate, cfg, lambda: False,
        partial_path=first.path, partial_signature=first.readable_signature,
    )
    assert isinstance(unchanged, watch_folder._PartialRender)
    assert unchanged.path == first.path
    assert unchanged.skipped == 2

    # Repair 1 of the 2 corrupt frames (now 3/4 readable, 1 still broken): MUST re-render!
    _write_exif_jpeg(bad2, color=(220, 220, 220))
    repaired_partial = watch_folder._default_render_stack(
        candidate, cfg, lambda: False,
        partial_path=first.path, partial_signature=first.readable_signature,
    )
    assert isinstance(repaired_partial, watch_folder._PartialRender)
    assert repaired_partial.skipped == 1
    assert repaired_partial.path != first.path
    assert repaired_partial.readable_signature != first.readable_signature


def test_watch_folder_dialog_drops_workspace_exposure_reference_index(qapp, tmp_path, monkeypatch):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QWidget
    from dialogs import watch_folder

    path = str(tmp_path / "watch_exp.ini")
    monkeypatch.setattr(watch_folder, "get_settings", lambda: QSettings(path, QSettings.Format.IniFormat))
    parent = QWidget()
    parent.exposure_reference_index = 2
    parent.exposure_match = True
    dialog = watch_folder.WatchFolderDialog(parent)
    try:
        assert dialog.build_config().exposure_reference_index is None
    finally:
        dialog.close()
        dialog.engine.shutdown()
        parent.deleteLater()


def test_watch_stream_eligible_disables_fast_path_for_exposure_match_rgb(monkeypatch):
    from core import stream_align_fuse, watch_folder

    seen: list[stream_align_fuse.StreamingEligibility] = []
    orig = stream_align_fuse.check_streaming_eligibility

    def spy(*args, **kwargs):
        res = orig(*args, **kwargs)
        seen.append(res)
        return res

    monkeypatch.setattr(stream_align_fuse, "check_streaming_eligibility", spy)
    frames = [np.full((64, 64, 3), 100, dtype=np.uint8) for _ in range(3)]
    base_cfg = watch_folder.WatchFolderConfig(
        watch_dir="/tmp/in", output_dir="/tmp/out",
        alignment_method="openfocus", fusion_method="openfocus_a",
        exposure_match=True, exposure_match_rgb=False,
    )
    rgb_cfg = watch_folder.WatchFolderConfig(
        watch_dir="/tmp/in", output_dir="/tmp/out",
        alignment_method="openfocus", fusion_method="openfocus_a",
        exposure_match=True, exposure_match_rgb=True,
    )
    watch_folder._watch_stream_eligible(base_cfg, frames, ("openfocus",))
    assert seen[-1].reason != "exposure_match_rgb"
    assert watch_folder._watch_stream_eligible(rgb_cfg, frames, ("openfocus",)) is False
    assert seen[-1].reason == "exposure_match_rgb"
