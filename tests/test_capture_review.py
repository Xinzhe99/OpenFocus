"""Incremental, advisory watch-folder capture review through the desktop entry point."""
import os
from pathlib import Path
from threading import Event
from time import monotonic

import cv2
import numpy as np
import pytest

pytest.importorskip('PyQt6')
from PyQt6.QtCore import QSettings
from PyQt6.QtTest import QTest

from core import capture_review
from core.watch_folder import FolderMonitorEngine, WatchFolderConfig
from dialogs.watch_folder import WatchFolderDialog
from locales import trans


@pytest.fixture
def watch_preferences(tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / 'watch.ini'), QSettings.Format.IniFormat)
    monkeypatch.setattr('dialogs.watch_folder.get_settings', lambda: settings)
    return settings


def _write_image(path, image):
    ok, data = cv2.imencode('.png', image)
    assert ok
    path.write_bytes(data.tobytes())


def _wait_until(predicate):
    timeout = monotonic() + 5
    while not predicate() and monotonic() < timeout:
        QTest.qWait(5)
    assert predicate()


def _finding_rows(dialog):
    table = dialog.capture_table
    return {tuple(table.item(row, col).text() for col in range(3))
            for row in range(table.rowCount())}


def test_capture_review_precedes_render_and_updates_real_dialog(qapp, tmp_path, monkeypatch, watch_preferences):
    watch = tmp_path / 'watch'
    stack = watch / 'Capture A'
    stack.mkdir(parents=True)
    staging_file = stack / 'capture.png.part'
    staging_file.write_bytes(b'in progress')
    texture = np.random.default_rng(781).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    shifted = cv2.warpAffine(texture, np.float32([[1, 0, 48], [0, 1, 16]]), (256, 256))
    _write_image(stack / 'capture_001.png', texture)

    now = [0.0]
    decodes = []
    read_sample = capture_review._read_sample

    def record_decode(file, cancelled):
        decodes.append(file[0])
        return read_sample(file, cancelled)

    monkeypatch.setattr(capture_review, '_read_sample', record_decode)
    rendered = []

    def render(candidate, config, _cancelled):
        rendered.append(tuple(Path(path).name for path in candidate.file_paths))
        target = Path(config.output_dir) / (candidate.name + '.png')
        _write_image(target, texture)
        return str(target)

    engine = FolderMonitorEngine(render_fn=render, clock=lambda: now[0])
    dialog = WatchFolderDialog(engine=engine)
    dialog.show()
    dialog.watch_dir_edit.setText(str(watch))
    dialog.output_dir_edit.setText(str(tmp_path / 'output'))
    dialog.step_pattern_edit.setText('capture_{step}.png')
    dialog.settle_spin.setValue(2.0)

    def scan(at):
        now[0] = at
        return engine.scan_once()

    try:
        assert dialog.start_monitoring()
        assert dialog.capture_group.isVisible()
        assert not dialog.step_pattern_edit.isEnabled()
        assert not decodes
        _write_image(stack / 'capture_003.png', texture)
        assert scan(1) == []
        assert scan(2.1) == []
        _wait_until(lambda: engine.capture_review.report.checked == 1)
        assert decodes == ['capture_001.png']
        assert engine.processed_count == 0

        _write_image(stack / 'capture_004.png', shifted)
        assert scan(2.5) == []
        assert scan(3.1) == []
        _wait_until(lambda: engine.capture_review.report.checked == 2)
        assert ('Capture A', trans.t('watch_capture_duplicate'), 'capture_003.png  ↔  capture_001.png') in _finding_rows(dialog)
        assert ('Capture A', trans.t('watch_capture_gap'), '2') in _finding_rows(dialog)
        assert not rendered

        assert scan(4.6) == []
        _wait_until(lambda: engine.capture_review.report.checked == 3)
        assert ('Capture A', trans.t('watch_capture_shift'), 'capture_004.png  ↔  capture_003.png') in _finding_rows(dialog)
        dialog.apply_theme('gray')
        dialog.retranslate_ui()
        assert dialog.capture_table.rowCount() == 3

        # A numbered file already arriving fills the apparent gap. Its empty
        # write placeholder cannot participate in image comparisons.
        filling = stack / 'capture_002.png'
        filling.touch()
        assert scan(4.7) == []
        assert all(row[1] != trans.t('watch_capture_gap') for row in _finding_rows(dialog))
        assert 'capture_002.png' not in decodes

        dialog.toggle_pause()
        assert dialog.capture_status.text() == trans.t('watch_capture_paused')
        _write_image(filling, texture)
        staging_file.unlink()
        assert scan(10) == []
        assert 'capture_002.png' not in decodes
        dialog.toggle_pause()
        assert scan(11.9) == []
        assert len(scan(12.1)) == 1
        _wait_until(lambda: engine.processed_count == 1 and engine.capture_review.report.checked == 4)
        assert sorted(decodes) == [f'capture_{number:03d}.png' for number in range(1, 5)]
        assert rendered == [tuple(f'capture_{number:03d}.png' for number in range(1, 5))]
        assert list((tmp_path / 'output').glob('*.png')) == [tmp_path / 'output' / 'Capture A.png']
        assert scan(15) == []
        dialog.stop_monitoring()
        assert dialog.capture_status.text() == trans.t('watch_capture_idle')
        assert dialog.capture_table.rowCount() == 0
        assert dialog.step_pattern_edit.isEnabled()
        assert watch_preferences.value('watch_folder/capture_step_pattern') == 'capture_{step}.png'
    finally:
        dialog.close()
        engine.shutdown()


@pytest.mark.parametrize('pattern,names,unmatched', [
    ('', ('capture_001.png', 'capture_003.png'), 0),
    ('capture_{step}.png', ('capture_001.png', 'capture_003.png', 'other.png'), 1),
    ('capture_{step}.png', ('capture_1.png', 'capture_001.png', 'capture_003.png'), 1),
])
def test_missing_steps_require_matching_unique_explicit_numbers(qapp, tmp_path, pattern, names, unmatched):
    watch = tmp_path / 'watch'
    watch.mkdir()
    for name in names:
        _write_image(watch / name, np.zeros((24, 32, 3), np.uint8))
    now = [0.0]
    engine = FolderMonitorEngine(clock=lambda: now[0])
    cfg = WatchFolderConfig(str(watch), str(tmp_path / 'output'), settle_seconds=0.5,
                            min_frames=4, capture_step_pattern=pattern)
    try:
        engine.start(cfg)
        now[0] = 1.0
        assert engine.scan_once() == []
        _wait_until(lambda: engine.capture_review.report.checked == len(names))
        report = engine.capture_review.report
        assert report.unnumbered_groups == unmatched
        assert all(finding.kind != 'gap' for finding in report.findings)
    finally:
        engine.shutdown()


@pytest.mark.parametrize('restart', [False, True])
def test_inflight_results_are_discarded_after_group_change_or_restart(qapp, tmp_path, monkeypatch, restart):
    first_watch = tmp_path / 'first'
    stack = first_watch / 'Old capture'
    stack.mkdir(parents=True)
    image = np.zeros((48, 64, 3), np.uint8)
    for number in (1, 3):
        _write_image(stack / f'frame_{number}.png', image)

    entered = Event()
    release = Event()
    read_sample = capture_review._read_sample

    def retain_old_result(file, cancelled):
        sample = read_sample(file, cancelled)
        if 'Old capture' in file[1]:
            entered.set()
            release.wait(5)
        return sample

    monkeypatch.setattr(capture_review, '_read_sample', retain_old_result)
    now = [0.0]
    engine = FolderMonitorEngine(clock=lambda: now[0])
    reports = []
    engine.capture_review.changed.connect(reports.append)
    config = WatchFolderConfig(str(first_watch), str(tmp_path / 'output'),
                               settle_seconds=0.5, min_frames=4)
    try:
        engine.start(config)
        now[0] = 1.0
        engine.scan_once()
        assert entered.wait(5)
        if restart:
            second_watch = tmp_path / 'second'
            second_watch.mkdir()
            engine.stop()
            engine.start(WatchFolderConfig(str(second_watch), config.output_dir,
                                           settle_seconds=0.5, min_frames=4))
        else:
            second_watch = first_watch
            for file in stack.iterdir():
                file.unlink()
        current_stack = second_watch / 'New capture'
        current_stack.mkdir()
        _write_image(current_stack / 'frame_1.png', image)
        engine.scan_once()
        now[0] = 2.0
        engine.scan_once()
        release.set()
        _wait_until(lambda: engine.capture_review.report.checked == 1)
        assert engine.capture_review.report.selected_groups == 1
        assert engine.capture_review.report.findings == ()
        assert not any(report.findings for report in reports)
    finally:
        release.set()
        engine.shutdown()


def test_capture_limits_and_unavailable_previews_are_visible(qapp, tmp_path, monkeypatch, watch_preferences):
    monkeypatch.setattr(capture_review, '_MAX_GROUPS', 1)
    monkeypatch.setattr(capture_review, '_MAX_FRAMES', 5)
    monkeypatch.setattr(capture_review, '_MAX_FINDINGS', 1)
    watch = tmp_path / 'watch'
    first = watch / 'Older'
    first.mkdir(parents=True)
    image = np.ones((24, 32, 3), np.uint8)
    _write_image(first / 'one.png', image)
    second = watch / 'Latest'
    second.mkdir()
    now = [0.0]
    engine = FolderMonitorEngine(clock=lambda: now[0])
    dialog = WatchFolderDialog(engine=engine)
    try:
        engine.start(WatchFolderConfig(str(watch), str(tmp_path / 'output'),
                                       settle_seconds=0.5, min_frames=10))
        for number in range(6):
            _write_image(second / f'{number}.png', image)
        (second / '6.png').write_bytes(b'not an image')
        # The group ordering uses file timestamps, independent of scanner order.
        os.utime(first / 'one.png', (1, 1))
        os.utime(second / '6.png', (2_000_000_000, 2_000_000_000))
        engine.scan_once()
        now[0] = 1.0
        engine.scan_once()
        _wait_until(lambda: engine.capture_review.report.checked == 5)
        report = engine.capture_review.report
        assert report.unavailable == 1
        assert report.hidden_findings == 2
        assert dialog.capture_table.rowCount() == 1
        assert dialog.capture_table.item(0, 0).text() == 'Latest'
        assert trans.t('watch_capture_limit').format(frames=5, total=8, groups=1, all_groups=2) in dialog.capture_status.text()
        assert trans.t('watch_capture_unavailable').format(count=1) in dialog.capture_status.text()
        assert trans.t('watch_capture_more').format(count=2) in dialog.capture_status.text()
    finally:
        dialog.close()
        engine.shutdown()


def test_loose_batches_are_reviewed_separately_while_render_is_busy(qapp, tmp_path):
    watch = tmp_path / 'watch'
    watch.mkdir()
    image = np.zeros((24, 32, 3), np.uint8)
    for number in (1, 3):
        _write_image(watch / f'frame_{number}.png', image)
    entered = Event()
    release = Event()
    now = [0.0]

    def render(candidate, config, _cancelled):
        entered.set()
        release.wait(5)
        return str(Path(config.output_dir) / (candidate.name + '.png'))

    engine = FolderMonitorEngine(clock=lambda: now[0], render_fn=render)
    config = WatchFolderConfig(str(watch), str(tmp_path / 'output'), settle_seconds=0.5,
                               capture_step_pattern='frame_{step}.png')
    try:
        engine.start(config)
        now[0] = 1.0
        assert [item.name for item in engine.scan_once()] == ['watch_batch_001']
        assert entered.wait(5)
        _wait_until(lambda: engine.capture_review.report.checked == 2)
        assert engine.processed_count == 0
        assert capture_review.CaptureFinding('watch_batch_001', 'gap', 2, 2) in engine.capture_review.report.findings

        for number in (4, 6):
            _write_image(watch / f'frame_{number}.png', image)
        now[0] = 1.2
        assert engine.scan_once() == []
        now[0] = 2.0
        assert [item.name for item in engine.scan_once()] == ['watch_batch_002']
        _wait_until(lambda: engine.capture_review.report.checked == 2)
        assert engine.queue_size == 1
        assert set(engine.capture_review.report.findings) == {
            capture_review.CaptureFinding('watch_batch_002', 'gap', 5, 5),
            capture_review.CaptureFinding('watch_batch_002', 'duplicate', 'frame_6.png', 'frame_4.png'),
        }
        release.set()
        _wait_until(lambda: engine.processed_count == 2)
    finally:
        release.set()
        engine.shutdown()
