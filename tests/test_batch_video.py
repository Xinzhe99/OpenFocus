"""Batch video (MP4/etc.) support across video_import, dialog, workers, and CLI."""
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QEventLoop, QMimeData, QPointF, Qt, QTimer, QUrl
from PyQt6.QtGui import QDragEnterEvent, QDropEvent


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_video(path, *, frames=4, size=(96, 64), seed=0):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 10.0, size)
    assert writer.isOpened(), f'could not create {path}'
    try:
        w, h = size
        for idx in range(frames):
            img = np.full((h, w, 3), (30 + seed * 35) % 255, dtype=np.uint8)
            cv2.circle(img, (w // 2, h // 2), 8 + idx * 4, (220, 160, 60), -1)
            cv2.rectangle(img, (6, 6), (w - 6, h - 6), (40, 200, 120), 2)
            writer.write(img)
    finally:
        writer.release()
    return path


def _wait_import(dialog, qapp, timeout_ms=20000):
    loop = QEventLoop()

    def poll():
        if dialog._import_busy:
            QTimer.singleShot(20, poll)
        else:
            loop.quit()

    QTimer.singleShot(20, poll)
    QTimer.singleShot(timeout_ms, loop.quit)
    loop.exec()
    qapp.processEvents()


def test_video_decode_session_reuses_single_child_and_recovers(tmp_path):
    from core.video_import import VideoDecodeSession, extract_video_thumbnail, load_video

    v1 = _make_video(tmp_path / 'first.mp4', frames=3, seed=1)
    v2 = _make_video(tmp_path / 'second.mp4', frames=4, seed=2)

    with VideoDecodeSession() as session:
        thumb = extract_video_thumbnail(str(v1), 1.0, lambda: False, session=session, max_edge=60)
        assert thumb is not None and max(thumb.shape[:2]) == 60
        first_pid = session._process.pid

        ok1, msg1, frames1 = load_video(str(v1), 1.0, lambda: False, session=session)
        assert ok1, msg1
        assert len(frames1) == 3
        assert session._process.pid == first_pid

        ok2, msg2, frames2 = load_video(str(v2), 0.5, lambda: False, session=session)
        assert ok2, msg2
        assert len(frames2) == 4
        assert frames2[0].shape == (32, 48, 3)
        assert session._process.pid == first_pid

        # Simulate unexpected worker death and confirm clean respawn on next call.
        session._process.kill()
        session._process.join()
        thumb2 = extract_video_thumbnail(str(v2), 1.0, lambda: False, session=session, max_edge=60)
        assert thumb2 is not None
        assert session._process.pid != first_pid

        # Cancelled call terminates child and returns cancelled.
        frames1.clear()
        frames2.clear()
        ok3, msg3, frames3 = load_video(str(v1), 1.0, lambda: True, session=session)
        assert not ok3 and msg3 == 'CANCELLED' and frames3 == []


def test_batch_dialog_queues_videos_via_drop_and_path_input_and_rejects_images(qapp, tmp_path):
    from dialogs.batch import BatchProcessingDialog

    v1 = _make_video(tmp_path / 'alpha.mp4', frames=3, seed=1)
    v2 = _make_video(tmp_path / 'beta.mp4', frames=3, seed=2)
    loose_png = tmp_path / 'frame.png'
    assert cv2.imwrite(str(loose_png), np.zeros((32, 32, 3), np.uint8))

    dialog = BatchProcessingDialog(None)
    try:
        # Loose PNGs remain rejected.
        mime_png = QMimeData()
        mime_png.setUrls([QUrl.fromLocalFile(str(loose_png))])
        enter_png = QDragEnterEvent(
            QPointF(5, 5).toPoint(), Qt.DropAction.CopyAction, mime_png,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        qapp.sendEvent(dialog, enter_png)
        assert not enter_png.isAccepted()

        # Dropped MP4s are accepted and decoded into thumbnails.
        mime_vid = QMimeData()
        mime_vid.setUrls([QUrl.fromLocalFile(str(v1))])
        enter_vid = QDragEnterEvent(
            QPointF(5, 5).toPoint(), Qt.DropAction.CopyAction, mime_vid,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        qapp.sendEvent(dialog, enter_vid)
        assert enter_vid.isAccepted()
        drop_vid = QDropEvent(
            QPointF(5, 5), Qt.DropAction.CopyAction, mime_vid,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        qapp.sendEvent(dialog, drop_vid)

        # Path input also accepts video files.
        dialog.path_input.setText(str(v2))
        dialog.add_path_from_field()
        assert dialog.folder_paths == [os.path.normpath(str(v1)), os.path.normpath(str(v2))]
        _wait_import(dialog, qapp)
        assert not dialog.folder_list.item(0).icon().isNull()
        assert not dialog.folder_list.item(1).icon().isNull()
        assert dialog._source_output_folders() == [os.path.normpath(str(tmp_path))]
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.processEvents()


def test_batch_worker_processes_videos_and_mixed_folders(tmp_path, qapp):
    from core.workers import BatchWorker

    v1 = _make_video(tmp_path / 'clip_one.mp4', frames=4, seed=1)
    v2 = _make_video(tmp_path / 'clip_two.mp4', frames=4, seed=2)
    folder = tmp_path / 'folder_stack'
    folder.mkdir()
    yy, xx = np.indices((64, 96))
    textured = np.dstack((
        (xx * 9 + yy * 15) % 256,
        (xx * 5 + yy * 19) % 256,
        (xx * 13 + yy * 7) % 256,
    )).astype(np.uint8)
    for i in range(3):
        arr = textured if i == 0 else cv2.GaussianBlur(textured, (2 * i + 1, 2 * i + 1), 0)
        assert cv2.imwrite(str(folder / f'{i:03d}.png'), arr)

    out_dir = tmp_path / 'fused'
    out_dir.mkdir()
    worker = BatchWorker(
        [str(v1), str(folder), str(v2)],
        'custom',
        str(out_dir),
        {
            'reg_methods': ['ecc'],
            'fusion_method': 'openfocus_b',
            'format': 'png',
            'load_scale_factor': 1.0,
        },
        thread_count=1,
        use_gpu=False,
        exposure_match=False,
    )
    results = []
    errors = []
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    worker.run()

    assert not errors, errors
    assert len(results) == 1
    summary = results[0]
    assert summary['counts']['success'] == 3
    assert summary['counts']['failed'] == 0
    for stem in ('clip_one.png', 'folder_stack.png', 'clip_two.png'):
        out_file = out_dir / stem
        assert out_file.is_file(), f'missing {out_file}'
        img = cv2.imread(str(out_file), cv2.IMREAD_UNCHANGED)
        assert img is not None and img.ndim == 3 and img.shape[2] == 3
        assert 40 <= img.shape[0] <= 64 and 60 <= img.shape[1] <= 96


def test_batch_result_among_inputs_handles_video_files(tmp_path):
    from utils.export_paths import batch_result_among_inputs

    v1 = _make_video(tmp_path / 'coral.mp4', frames=3)
    out = tmp_path / 'out'
    out.mkdir()
    assert batch_result_among_inputs([str(v1)], None, 'custom', str(out), 'png') == ''


def test_cli_batch_supports_video_files(tmp_path):
    v1 = _make_video(tmp_path / 'coral_a.mp4', frames=3, seed=1)
    v2 = _make_video(tmp_path / 'coral_b.mp4', frames=3, seed=2)
    out_dir = tmp_path / 'cli_out'

    dry = subprocess.run(
        [sys.executable, os.path.join(ROOT, 'main.py'),
         '--input', str(v1), str(v2), '--output-dir', str(out_dir),
         '--method', 'openfocus_b', '--cpu', '--threads', '1', '--dry-run'],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    assert dry.returncode == 0, dry.stderr
    assert 'frames=3' in dry.stdout
    assert not out_dir.exists()

    run = subprocess.run(
        [sys.executable, os.path.join(ROOT, 'main.py'),
         '--input', str(v1), str(v2), '--output-dir', str(out_dir),
         '--method', 'openfocus_b', '--align', 'ecc', '--cpu', '--threads', '1'],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    assert run.returncode == 0, run.stderr
    assert (out_dir / 'coral_a.png').is_file()
    assert (out_dir / 'coral_b.png').is_file()


def test_batch_dialog_finishes_import_when_worker_thread_is_preempted(qapp, tmp_path, monkeypatch):
    """The dialog must see a worker finish even if cleanup runs first.

    ``finished`` is emitted on the worker thread, one queued delivery per
    receiver. A slow direct slot between the cleanup delivery and the dialog's
    stands in for that thread being preempted on a busy or single-core machine:
    the GUI thread then runs the cleanup before the dialog's handler is queued.
    """
    import time

    import dialogs.batch as batch
    from dialogs.batch import BatchProcessingDialog

    track = batch._track_import_worker

    def track_then_stall(worker):
        track(worker)
        worker.finished.connect(lambda: time.sleep(0.3), Qt.ConnectionType.DirectConnection)

    monkeypatch.setattr(batch, '_track_import_worker', track_then_stall)
    v1 = _make_video(tmp_path / 'alpha.mp4', frames=3, seed=1)
    v2 = _make_video(tmp_path / 'beta.mp4', frames=3, seed=2)

    dialog = BatchProcessingDialog(None)
    try:
        dialog.add_folders_to_list([os.path.normpath(str(v1))])
        dialog.add_folders_to_list([os.path.normpath(str(v2))])
        _wait_import(dialog, qapp, timeout_ms=10000)
        assert not dialog._import_busy
        assert not dialog.folder_list.item(0).icon().isNull()
        assert not dialog.folder_list.item(1).icon().isNull()
    finally:
        dialog.close()
