"""Tests for batch ETA estimation, progress formatting, locales, and BatchManager wiring."""
from __future__ import annotations

import json
import math
from pathlib import Path
import string
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication, QWidget

from controllers.batch_manager import BatchManager
from locales import trans
from ui.frame_pixels import _PixelProgress
from utils.batch_eta import BatchEtaEstimator, format_duration

_REPO_ROOT = Path(__file__).resolve().parents[1]
_LOCALE_DIR = _REPO_ROOT / "locales" / "catalog" / "base"
_EXPECTED_LOCALES = ("de", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "ru", "zh")
_KEY_PLACEHOLDERS = {
    "batch_eta_elapsed_remaining": {"elapsed", "remaining"},
    "batch_eta_elapsed_estimating": {"elapsed"},
    "batch_eta_elapsed_only": {"elapsed"},
}


def _placeholders(template: str) -> set[str]:
    return {
        field_name
        for _, field_name, _, _ in string.Formatter().parse(template)
        if field_name is not None
    }


def _fake_translate(key: str) -> str:
    return {
        "batch_eta_elapsed_remaining": "Elapsed {elapsed} · Est. remaining ~{remaining}",
        "batch_eta_elapsed_estimating": "Elapsed {elapsed} · Estimating remaining time...",
        "batch_eta_elapsed_only": "Elapsed {elapsed}",
    }[key]


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_format_duration_variants():
    assert format_duration(0) == "00:00"
    assert format_duration(45) == "00:45"
    assert format_duration(45.9) == "00:45"
    assert format_duration(725) == "12:05"
    assert format_duration(3600) == "1:00:00"
    assert format_duration(3920) == "1:05:20"
    assert format_duration(16930) == "4:42:10"
    assert format_duration(-1) == "00:00"
    assert format_duration(-999.5) == "00:00"
    assert format_duration(float("nan")) == "00:00"
    assert format_duration(float("inf")) == "00:00"
    assert format_duration(float("-inf")) == "00:00"
    assert format_duration(math.nan) == "00:00"


def test_estimator_estimating_before_first_completion():
    est = BatchEtaEstimator(total=10, now=100.0)
    assert est.elapsed_seconds(now=100.0) == 0.0
    assert est.elapsed_seconds(now=112.0) == 12.0
    assert est.remaining_seconds(now=112.0) is None
    assert est.format_status_line(_fake_translate, now=112.0) == (
        "Elapsed 00:12 · Estimating remaining time..."
    )


def test_estimator_steady_rate_and_countdown():
    est = BatchEtaEstimator(total=10, now=0.0)
    est.update(1, 10, now=10.0)
    assert est.remaining_seconds(now=10.0) == pytest.approx(90.0)
    assert est.remaining_seconds(now=14.0) == pytest.approx(86.0)
    assert est.format_status_line(_fake_translate, now=14.0) == (
        "Elapsed 00:14 · Est. remaining ~01:26"
    )
    # Clamp at zero if current item runs past the estimate.
    assert est.remaining_seconds(now=500.0) == 0.0


def test_estimator_adapts_to_recent_pace():
    est = BatchEtaEstimator(total=10, now=0.0, window=2)
    est.update(1, 10, now=10.0)
    est.update(2, 10, now=20.0)
    est.update(3, 10, now=50.0)  # sudden slowdown: recent=[10, 30], overall=50/3
    overall = 50.0 / 3.0
    recent = (10.0 + 30.0) / 2.0
    expected_rate = 0.5 * overall + 0.5 * recent
    assert est.remaining_seconds(now=50.0) == pytest.approx(7 * expected_rate)

    # Speedup replaces slow samples inside window=2.
    est.update(4, 10, now=54.0)
    est.update(5, 10, now=58.0)  # recent=[4, 4], overall=58/5
    overall2 = 58.0 / 5.0
    expected_rate2 = 0.5 * overall2 + 0.5 * 4.0
    assert est.remaining_seconds(now=58.0) == pytest.approx(5 * expected_rate2)


def test_estimator_dynamic_ome_tiff_total_and_completion():
    est = BatchEtaEstimator(total=0, now=0.0)
    assert est.remaining_seconds(now=5.0) is None
    est.update(10, 2019, now=100.0)
    assert est.total == 2019
    assert est.completed == 10
    assert len(est._recent) == 10
    assert est.remaining_seconds(now=100.0) == pytest.approx(2009 * 10.0)

    est.update(2019, 2019, now=2019.0)
    assert est.remaining_seconds(now=2025.0) == 0.0
    assert est.format_status_line(_fake_translate, now=2025.0) == "Elapsed 33:45"


def test_estimator_large_delta_capped_by_window():
    est = BatchEtaEstimator(total=100, now=0.0, window=5)
    est.update(20, 100, now=40.0)
    assert len(est._recent) == 5
    assert list(est._recent) == [2.0] * 5


def test_all_locales_define_batch_eta_keys_with_exact_placeholders():
    found = sorted(p.stem for p in _LOCALE_DIR.glob("*.json"))
    assert found == list(_EXPECTED_LOCALES)
    for code in _EXPECTED_LOCALES:
        data = json.loads((_LOCALE_DIR / f"{code}.json").read_text(encoding="utf-8"))
        for key, expected_fields in _KEY_PLACEHOLDERS.items():
            assert key in data, f"{code}.json missing {key}"
            assert isinstance(data[key], str) and data[key].strip()
            assert _placeholders(data[key]) == expected_fields, (
                f"{code}.json {key} has wrong placeholders: {data[key]!r}"
            )


def test_pixel_progress_sub_percent_format():
    _qapp()
    parent = QWidget()
    dialog = _PixelProgress(parent, "Batch")
    dialog.set_progress(10, 2019, "Processing")
    assert dialog._bar.format() == "0.5%"
    dialog.set_progress(1, 2019, "Processing")
    assert dialog._bar.format() == "0.0%"
    dialog.set_progress(21, 2019, "Processing")
    assert dialog._bar.format() == "%p%"
    dialog.set_progress(5, 50, "Processing")
    assert dialog._bar.format() == "%p%"
    dialog.finish()
    dialog.deleteLater()
    parent.deleteLater()


def test_batch_manager_eta_display_timer_and_cleanup(monkeypatch):
    _qapp()
    window = QWidget()
    manager = BatchManager(window)
    monkeypatch.setattr(trans, "t", lambda key: {
        "batch_title": "Batch Processing",
        "batch_eta_elapsed_remaining": "Elapsed {elapsed} · Est. remaining ~{remaining}",
        "batch_eta_elapsed_estimating": "Elapsed {elapsed} · Estimating remaining time...",
        "batch_eta_elapsed_only": "Elapsed {elapsed}",
    }.get(key, key))

    manager._batch_eta = BatchEtaEstimator(total=2019, now=0.0)
    manager._batch_progress_message = ""
    manager._initialise_progress_dialog(2019)
    manager._start_eta_timer()

    assert manager._eta_timer is not None
    assert manager._eta_timer.interval() == 1000
    assert manager._eta_timer.isActive()

    # Empty message falls back to batch_title on line 1 during timer refresh.
    manager._refresh_eta_display()
    lines = manager._progress_dialog.labelText().splitlines()
    assert lines[0] == "Batch Processing"
    assert len(lines) == 2

    # Progress update displays ETA line and sub-percent bar format.
    manager._handle_progress_update(10, 2019, "Stack 10/2019")
    assert manager._progress_dialog._bar.format() == "0.5%"
    lines = manager._progress_dialog.labelText().splitlines()
    assert lines[0] == "Stack 10/2019"
    assert len(lines) == 2

    # Cancel stops timer.
    manager._worker = SimpleNamespace(cancel=lambda: None)
    manager._cancel_running_batch()
    assert manager._eta_timer is None

    # Restart timer and verify close stops timer and clears ETA state.
    manager._start_eta_timer()
    assert manager._eta_timer is not None
    manager._close_progress_dialog()
    assert manager._eta_timer is None
    assert manager._batch_eta is None
    assert manager._batch_progress_message == ""
    window.deleteLater()
