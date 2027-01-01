"""Versioned, source-verified retouch operation records."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
import struct
import tempfile
import zipfile

import numpy as np

from utils._retouch_detail import STRENGTH_RANGE
from utils.file_modes import apply_destination_mode

MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_POINTS = 250000
MAX_OPERATIONS = 100000
MAX_ARCHIVE_MEMBERS = 500000
FINGERPRINT_CHUNK_BYTES = 64 * 1024
PIXEL_BLOCK_BYTES = 8 * 1024 * 1024
PAYLOAD_CHUNK_BYTES = 1024 * 1024
_MAX_HISTORY_BYTES = 4 * 1024 * 1024 * 1024
_FILL_METADATA_KEYS = (
    'changed', 'background_frame', 'far_end', 'subject_fraction',
    'preset_used', 'recorded_share', 'stats',
)
_LAYER_NAMES = ('background', 'hidden', 'out_of_range', 'featureless')


def _ensure(cond, msg):
    if not cond:
        raise ValueError(msg)


def _require_session_ready(doc, action):
    _ensure(not doc.stroke_active, f'Finish the current stroke before {action}')
    _ensure(doc.checkpoint_ready, 'Checkpoint initialization is unavailable; start a new session')


def _cancel_checkpoint(cancelled, saving=False):
    if cancelled is not None and cancelled():
        raise ValueError('Retouch checkpoint saving cancelled' if saving else 'Retouch replay cancelled')


def _number(value, minimum, maximum):
    _ensure(not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and minimum <= value <= maximum, 'Invalid retouch operation parameter')
    return value


def _integer(value, minimum, maximum):
    _ensure(type(value) is int and minimum <= value <= maximum, 'Invalid retouch history index')
    return value


def _aligned_mask_bytes(doc):
    pixels = max((frame.image.shape[0] * frame.image.shape[1]
                  for frame in doc.frames if frame.image is not None and frame.aligned), default=0)
    return pixels * 14


def _require_replay_memory(doc, operations, max_bytes, diagnostic_bytes=0):
    from core.resource_policy import require_memory
    stroke_diameters = [op.get('diameter', 0) for op in operations
                        if isinstance(op, dict) and op.get('type') == 'stroke']
    diameter = max((v for v in stroke_diameters if type(v) is int and 1 <= v <= 2048), default=0)
    dab_pixels = min(doc.width, diameter) * min(doc.height, diameter)
    scratch = (doc.height * doc.width * 4 + dab_pixels * 48) if operations else 0
    require_memory(scratch + _aligned_mask_bytes(doc) + diagnostic_bytes)


def pixel_blocks(array, *, write=False):
    """Borrow bounded row blocks, releasing mapped pages after each use."""
    from core.frame_storage import frame_region
    if not array.nbytes:
        return
    rows = max(1, PIXEL_BLOCK_BYTES // (array.nbytes // len(array)))
    for start in range(0, len(array), rows):
        with frame_region(array, slice(start, start + rows), write=write) as block:
            yield block


def _fingerprint(array, cancelled=None):
    if array is None:
        return None
    digest = hashlib.sha256()
    for block in pixel_blocks(array):
        data = memoryview(np.ascontiguousarray(block)).cast('B')
        for start in range(0, len(data), FINGERPRINT_CHUNK_BYTES):
            _cancel_checkpoint(cancelled)
            digest.update(data[start:start + FINGERPRINT_CHUNK_BYTES])
    return {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": digest.hexdigest()}


def _same_pixels(left, right, cancelled):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    for first, second in zip(pixel_blocks(left), pixel_blocks(right)):
        _cancel_checkpoint(cancelled)
        if not np.array_equal(first, second):
            return False
    return True


def provenance(doc, cancelled=None):
    if mask_bytes := _aligned_mask_bytes(doc):
        from core.resource_policy import require_memory
        require_memory(mask_bytes)
    return _collect_provenance(doc, cancelled)


def _collect_provenance(doc, cancelled, pixel_digests=None):
    frames = []
    for index, frame in enumerate(doc.frames):
        _cancel_checkpoint(cancelled)
        image = doc.source_pixels(index) if frame.image is not None else None
        mask = doc.mask_for(index, cancelled=cancelled) if image is not None and frame.aligned else None
        fingerprint = _fingerprint(image, cancelled) if pixel_digests is None else pixel_digests['frames'][index]
        frames.append({"id": str(frame.frame_id), "image": fingerprint,
                       "offset_x": int(frame.offset_x), "offset_y": int(frame.offset_y),
                       "aligned": bool(frame.aligned), "mask": _fingerprint(mask, cancelled)})
        if frame.coverage is not None:
            frames[-1]['coverage'] = frame.coverage.to_record()
    base = _fingerprint(doc.base, cancelled) if pixel_digests is None else pixel_digests['base']
    return {"base": base, "frames": frames}


def _matches_saved_provenance(saved, current):
    if saved['base'] != current['base']:
        return False
    saved_frames, current_frames = saved['frames'], current['frames']
    if not isinstance(saved_frames, list) or len(saved_frames) != len(current_frames):
        return False
    for saved_frame, current_frame in zip(saved_frames, current_frames):
        if saved_frame == current_frame:
            continue
        if (not isinstance(saved_frame, dict) or 'coverage' in saved_frame or 'coverage' not in current_frame
                or saved_frame != {key: value for key, value in current_frame.items() if key != 'coverage'}):
            return False
    return True


def _check_provenance(doc, expected, cancelled=None):
    _validate_provenance(doc, expected, provenance(doc, cancelled))


def _validate_provenance(doc, expected, actual):
    _ensure(not any(frame['image'] is None for frame in actual['frames']), 'A processed source frame is missing')
    for frame in actual['frames']:
        shape, x, y = frame['image']['shape'], frame['offset_x'], frame['offset_y']
        _ensure(len(shape) >= 2 and x >= 0 and y >= 0 and x + shape[1] <= doc.width and y + shape[0] <= doc.height,
                'Invalid processed source geometry')
    _ensure(actual == expected, 'Base image, processed sources or source geometry do not match the checkpoint')


def _verified_project_provenance(doc, pixel_digests, cancelled):
    if mask_bytes := _aligned_mask_bytes(doc):
        from core.resource_policy import require_memory
        require_memory(mask_bytes)
    actual = _collect_provenance(doc, cancelled, pixel_digests)
    _validate_provenance(doc, doc._provenance if doc.checkpoint_ready else actual, actual)
    doc._provenance = actual


def save_checkpoint(doc, path, cancelled=None):
    return _save_checkpoint(doc, path, cancelled)


def _save_project_snapshot(doc, path, pixel_digests, cancelled):
    """Save using checksums just read from the project's verified pixel inputs."""
    _verified_project_provenance(doc, pixel_digests, cancelled)
    _save_checkpoint(doc, path, cancelled, project_snapshot=True)


def _save_checkpoint(doc, path, cancelled, *, project_snapshot=False):
    _require_session_ready(doc, 'saving')
    if not project_snapshot:
        _check_provenance(doc, doc._provenance, cancelled)
    destination = os.path.abspath(os.fspath(path))
    from utils.path_identity import same_path
    _ensure(not any(same_path(destination, src) for src in [f.name for f in doc.frames] + list(doc.context.source_paths)),
            'Cannot overwrite a source image')
    from core.resource_policy import require_memory
    record_bytes = (4096 + 96 * doc._point_count + 256 * len(doc._operations)
                    + 384 * len(doc._background_analyses)
                    + sum(512 + 6 * len(str(frame.frame_id)) for frame in doc.frames))
    snapshot = (project_snapshot or bool(doc._background_fills) or bool(doc._background_analyses)
                or any(op.get('type') in ('auto_background', 'recover_detail') or op.get('tool') == 'detail'
                       for op in doc._operations))       # their pixels depend on more than the saved photos
    if snapshot:
        payload_count = (1 + sum(len(entry) for entry in doc.history._undo + doc.history._redo)
                         + 4 * len(doc._background_fills))
        _ensure(payload_count + 1 <= MAX_ARCHIVE_MEMBERS, 'Retouch history has too many payloads')
        record_bytes += payload_count * 512
    require_memory(record_bytes * 2)
    record = {"version": 1, **doc._provenance, "operations": doc._operations,
              "cursor": doc._cursor, "undo_count": len(doc.history._undo),
              "redo_count": len(doc.history._redo), "max_strokes": doc.history.max_strokes,
              "max_bytes": doc.history.max_bytes, "budget_scope": "history_and_diagnostics",
              "background_analyses": [{"cursor": state, "operation": operation}
                                      for state, operation in sorted(doc._background_analyses.items())]}
    data = None
    if not snapshot:
        data = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        _ensure(len(data) <= MAX_FILE_BYTES, 'Retouch history is too large to save')
    _cancel_checkpoint(cancelled, saving=True)
    fd, temp = tempfile.mkstemp(prefix='.retouch-', suffix='.tmp', dir=os.path.dirname(destination))
    try:
        with os.fdopen(fd, 'wb') as stream:
            _write_snapshot(doc, stream, record, cancelled) if snapshot else stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _cancel_checkpoint(cancelled, saving=True)
        with open(temp, 'rb') as stream:
            verified = (_load_snapshot(doc, stream, cancelled, verified_pixels=True) if project_snapshot
                        else _replay_checkpoint(doc, stream, cancelled))
        _ensure(_same_pixels(verified.working, doc.working, cancelled),
                'Retouch replay does not match the current image; start a new session')
        for expected, actual in ((doc.history._undo, verified.history._undo),
                                 (doc.history._redo, verified.history._redo)):
            _ensure(len(expected) == len(actual), 'Retouch replay history does not match; start a new session')
            for left, right in zip(expected, actual):
                _cancel_checkpoint(cancelled, saving=True)
                _ensure(left.keys() == right.keys() and all(_same_pixels(left[k], right[k], cancelled) for k in left),
                        'Retouch replay history does not match; start a new session')
        _ensure(doc._background_fills.keys() == verified._background_fills.keys(),
                'Retouch replay diagnostics do not match; start a new session')
        for state, expected_fill in doc._background_fills.items():
            actual_fill = verified._background_fills[state]
            _ensure(_fill_metadata(expected_fill) == _fill_metadata(actual_fill) and all(
                _same_pixels(l_img, r_img, cancelled) for (_, l_img, _), (_, r_img, _) in zip(
                    expected_fill.missing.layers(), actual_fill.missing.layers())),
                'Retouch replay diagnostics do not match; start a new session')
        del verified
        if not project_snapshot:
            _check_provenance(doc, doc._provenance, cancelled)
        _cancel_checkpoint(cancelled, saving=True)
        apply_destination_mode(temp, destination)
        os.replace(temp, destination)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def read_checkpoint(path):
    """Read checkpoint metadata without exceeding the file or memory budget."""
    with open(path, 'rb') as stream:
        return _read_checkpoint(stream)


class CheckpointChangedError(ValueError):
    def __init__(self):
        super().__init__('The checkpoint changed. Select it again before restoring.')


def _checkpoint_stamp(stream):
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _open_selected_checkpoint(path, expected_stamp=None):
    try:
        stream = open(path, 'rb')
    except FileNotFoundError as exc:
        if expected_stamp is not None:
            raise CheckpointChangedError() from exc
        raise
    with stream:
        stamp = _checkpoint_stamp(stream)
        if expected_stamp is not None and stamp != expected_stamp:
            raise CheckpointChangedError()
        yield stream, stamp
        if _checkpoint_stamp(stream) != stamp:
            raise CheckpointChangedError()
    try:
        with open(path, 'rb') as selected:
            if _checkpoint_stamp(selected) != stamp:
                raise CheckpointChangedError()
    except FileNotFoundError as exc:
        raise CheckpointChangedError() from exc


def _is_checkpoint_archive(stream):
    archive = stream.read(4) == b'PK\x03\x04'
    stream.seek(0)
    return archive


def _read_bounded_json(stream, size, metadata_hash=None, *, err_label='Invalid retouch checkpoint', exact_size=False):
    from core.resource_policy import require_memory
    if size > MAX_FILE_BYTES or (exact_size and size < 1):
        raise ValueError('Retouch history is too large' if size > MAX_FILE_BYTES else err_label)
    require_memory(size * 12)
    data = stream.read(size + 1)
    if (len(data) != size) if exact_size else (len(data) > size):
        raise ValueError('Retouch history changed while reading')
    if metadata_hash is not None:
        metadata_hash.update(data)
    try:
        return json.loads(data)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(err_label) from exc


def _read_checkpoint(stream, cancelled=None, metadata_hash=None):
    if _is_checkpoint_archive(stream):
        with _open_archive(stream, cancelled) as archive:
            return _archive_metadata(archive, metadata_hash)
    return _read_bounded_json(stream, os.fstat(stream.fileno()).st_size, metadata_hash)


def _matches_image_metadata(saved, image):
    if saved is None:
        return False
    shape, dtype = saved['shape'], saved['dtype']
    if not isinstance(shape, list) or not isinstance(dtype, str):
        raise ValueError('Invalid checkpoint image metadata')
    return image is not None and tuple(shape) == image.shape and dtype == image.dtype.str


def checkpoint_summary(doc, path, cancelled=None):
    """Read counts and compare recorded source metadata without accessing pixels."""
    _cancel_checkpoint(cancelled)
    metadata_hash = hashlib.sha256()
    with _open_selected_checkpoint(path) as (stream, stamp):
        record = _read_checkpoint(stream, cancelled, metadata_hash)
    _cancel_checkpoint(cancelled)
    try:
        if not isinstance(record, dict) or type(record.get('version')) is not int or record['version'] not in (1, 2):
            raise ValueError('Unsupported retouch history version')
        operations = record['operations']
        if not isinstance(operations, list) or len(operations) > MAX_OPERATIONS:
            raise ValueError('Invalid retouch operation list')
        count = len(operations)
        cursor = _integer(record['cursor'], 0, count)
        undo = _integer(record['undo_count'], 0, cursor)
        redo = _integer(record['redo_count'], count - cursor, count - cursor)
        base, frames = record['base'], record['frames']
        if not isinstance(frames, list):
            raise ValueError('Invalid checkpoint source list')
        matches = _matches_image_metadata(base, doc.base) and len(frames) == len(doc.frames)
        for index, saved in enumerate(frames):
            _cancel_checkpoint(cancelled)
            frame = doc.frames[index] if index < len(doc.frames) else None
            same_image = _matches_image_metadata(saved['image'], frame.image if frame else None)
            geometry = saved['id'], saved['offset_x'], saved['offset_y'], saved['aligned']
            matches &= same_image and frame is not None and geometry == (
                str(frame.frame_id), frame.offset_x, frame.offset_y, frame.aligned)
        if matches and doc.checkpoint_ready:
            matches = _matches_saved_provenance({'base': base, 'frames': frames}, doc._provenance)
        return (count, undo, redo, matches), (stamp, metadata_hash.digest())
    except (KeyError, TypeError) as exc:
        raise ValueError('Invalid retouch checkpoint metadata') from exc


def _validate_pair(value, pair_types, err_msg):
    if not isinstance(value, pair_types) or len(value) != 2:
        raise ValueError(err_msg)
    return value


def _validate_and_apply_operation(doc, op, limit, points_count, *, replay=None, cancelled=None):
    if not isinstance(op, dict):
        raise ValueError('Invalid retouch operation')
    kind = op['type']
    if kind == 'stroke':
        frame = _integer(op['frame'], 0, len(doc.frames) - 1)
        tool = op['tool']
        if tool not in doc.TOOLS:
            raise ValueError('Invalid retouch tool')
        diameter = _integer(op['diameter'], 1, 2048)
        hardness, opacity, exposure = _number(op['hardness'], 0, 1), _number(op['opacity'], 0.01, 1), _number(op['exposure'], -2, 2)
        color_tol = _integer(op['color_tolerance'], 0, 100) if 'color_tolerance' in op else 0
        if 'tolerance_ref' in op:
            ref = op['tolerance_ref']
            if not isinstance(ref, list) or not 1 <= len(ref) <= 3:
                raise ValueError('Invalid color tolerance reference')
            for channel in ref:
                _number(channel, 0, 255)
        brightness = _integer(op['brightness'], -50, 50) if 'brightness' in op else 0
        has_auto_gain = 'auto_brightness_gain' in op
        if has_auto_gain:
            _number(op['auto_brightness_gain'], 0.5, 2.0)
        detail_strength = _integer(op['detail_strength'], *STRENGTH_RANGE) if tool == 'detail' else None
        detail_step = _integer(op.get('detail_step', 0), 0, 2)
        photo_gain = op.get('photo_gain', 1.0)
        _ensure(not isinstance(photo_gain, list) or len(photo_gain) == 3, 'Invalid photo brightness')
        _max_gain = float(np.finfo(np.float32).max)
        for channel in photo_gain if isinstance(photo_gain, list) else (photo_gain,):
            _ensure(_number(channel, 0, _max_gain) > 0, 'Invalid photo brightness')
        source_offset = None
        if 'source_offset' in op:
            so = _validate_pair(op['source_offset'], list, 'Invalid source offset')
            source_offset = (_integer(so[0], -doc.MAX_SOURCE_OFFSET, doc.MAX_SOURCE_OFFSET),
                             _integer(so[1], -doc.MAX_SOURCE_OFFSET, doc.MAX_SOURCE_OFFSET))
        pair_types, clone_info = ((list, tuple) if replay is not None else list), None
        if tool == 'clone':
            clone_mode = op.get('clone_mode', 'area')
            if clone_mode not in doc.CLONE_MODES:
                raise ValueError('Invalid clone mode')
            origin = _validate_pair(op['clone_origin'], pair_types, 'Invalid clone origin')
            clone_info = (clone_mode, _number(origin[0], 0, max(0, doc.width - 1e-6)),
                          _number(origin[1], 0, max(0, doc.height - 1e-6)))
        points = op['points']
        if not isinstance(points, list) or not points:
            raise ValueError('Invalid stroke points')
        points_count += len(points)
        if points_count > MAX_POINTS:
            raise ValueError('Too many stroke points')
        for point in points:
            _validate_pair(point, pair_types, 'Invalid stroke point')
            _number(point[0], -limit, limit)
            _number(point[1], -limit, limit)
        if replay is not None:
            replay.set_frame(frame)
            replay.set_tool(tool)
            replay.set_brush(diameter, hardness, opacity)
            replay.exposure = exposure
            replay.set_color_tolerance(color_tol)
            replay.set_brush_brightness(brightness)
            replay.set_brush_auto_brightness(has_auto_gain)
            if detail_strength is not None:
                replay.set_detail_strength(detail_strength)
                replay.detail_step = detail_step
            replay.photo_gains.replayed = {name: op[name] for name in ('photo_gain', 'auto_brightness_gain') if name in op}
            replay.set_source_offset(*source_offset) if source_offset is not None else replay.reset_source_offset()
            if clone_info is not None:
                replay.set_clone_mode(clone_info[0])
                replay.set_clone_origin(clone_info[1], clone_info[2])
            else:
                replay.clear_clone_origin()
            if not replay.begin_stroke(*points[0]):
                raise ValueError('Stroke starts outside its source')
            for point in points[1:]:
                _cancel_checkpoint(cancelled)
                replay.stroke_to(*point)
            if replay.end_stroke(_preserve_empty=True) != 'committed':
                raise ValueError('Stroke could not be replayed')
    elif kind == 'tones':
        exposure, contrast = _number(op['exposure'], -2, 2), _number(op['contrast'], -1, 1)
        adjustments = {name: _number(op.get(name, 0), -1, 1)
                       for name in ('highlights', 'shadows', 'saturation', 'temperature')}
        if replay is not None and replay.adjust_tones(exposure, contrast, cancelled, **adjustments) != 'committed':
            raise ValueError('Tone adjustment could not be replayed')
    elif kind == 'auto_background':
        if replay is not None:
            _replay_background(replay, op, cancelled, 'committed')
        else:
            _validate_background_operation(op, len(doc.frames))
    elif kind == 'recover_detail':
        strength = _integer(op['strength'], *STRENGTH_RANGE)
        if replay is not None:
            replay.set_detail_strength(strength)
            if replay.recover_everywhere(cancelled) != 'committed':
                raise ValueError('Detail recovery could not be replayed')
    elif kind == 'restore_all':
        if replay is not None and not replay.restore_all():
            raise ValueError('Restore could not be replayed')
    else:
        raise ValueError('Unknown retouch operation')
    return points_count


def _validate_history_counts(record):
    operations = record['operations']
    _ensure(isinstance(operations, list) and len(operations) <= MAX_OPERATIONS, 'Invalid retouch operation list')
    count = len(operations)
    cursor = _integer(record['cursor'], 0, count)
    undo_count = _integer(record['undo_count'], 0, cursor)
    redo_count = _integer(record['redo_count'], 0, count - cursor)
    _ensure(redo_count == count - cursor, 'Invalid redo history')
    return operations, cursor, undo_count, redo_count


def _parse_record_header(doc, record, max_strokes_limit, cancelled, *, verify_pixels=True):
    saved = {'base': record['base'], 'frames': record['frames']}
    expected = doc._provenance
    _ensure(_matches_saved_provenance(saved, expected),
            'Base image, processed sources or source geometry do not match the checkpoint')
    if verify_pixels:
        _check_provenance(doc, expected, cancelled)
    operations, cursor, undo_count, redo_count = _validate_history_counts(record)
    max_strokes = _integer(record['max_strokes'], 1, max_strokes_limit)
    max_bytes = _integer(record['max_bytes'], 1, _MAX_HISTORY_BYTES)
    analyses = record.get('background_analyses', [])
    _ensure(isinstance(analyses, list) and len(analyses) <= max_strokes + 2, 'Invalid background analyses')
    pending_analyses = {}
    for analysis in analyses:
        _ensure(isinstance(analysis, dict), 'Invalid background analysis')
        state, operation = _integer(analysis['cursor'], 0, len(operations)), analysis['operation']
        _ensure(state not in pending_analyses and isinstance(operation, dict) and operation.get('type') == 'auto_background',
                'Invalid background analysis')
        pending_analyses[state] = operation
    return expected, operations, cursor, undo_count, redo_count, max_strokes, max_bytes, pending_analyses


def _replay_checkpoint(doc, stream, cancelled=None, metadata_hash=None):
    _require_session_ready(doc, 'loading')
    if _is_checkpoint_archive(stream):
        return _load_snapshot(doc, stream, cancelled, metadata_hash=metadata_hash)
    record = _read_bounded_json(stream, os.fstat(stream.fileno()).st_size, metadata_hash)
    try:
        _ensure(isinstance(record, dict) and type(record.get('version')) is int and record['version'] == 1,
                'Unsupported retouch history version')
        _, operations, cursor, undo_count, redo_count, max_strokes, max_bytes, pending_analyses = (
            _parse_record_header(doc, record, 100000, cancelled))
        scope = record.get('budget_scope')
        _ensure(scope in (None, 'history_and_diagnostics'), 'Unsupported retouch history budget scope')
        legacy_states = _legacy_background_states(operations, pending_analyses, cursor - undo_count) if scope is None else None
        diagnostic_bytes = len(legacy_states) * doc.height * doc.width * 4 if legacy_states is not None else 0
        _ensure(diagnostic_bytes <= _MAX_HISTORY_BYTES, 'Checkpoint diagnostics exceed the history budget')
        _require_replay_memory(doc, operations, max_bytes, diagnostic_bytes)
        from utils.retouch import RetouchDocument
        replay = RetouchDocument._for_replay(doc, max_strokes=max_strokes, max_bytes=max_bytes)
        replay._provenance, replay.stacked_image, replay._checkpoint_background_states = (
            doc._provenance, doc.stacked_image, legacy_states)
        limit, points_count = max(doc.width, doc.height) * 8 + 2048, 0
        for state, op in enumerate(operations):
            if state in pending_analyses:
                _replay_background(replay, pending_analyses[state], cancelled, 'empty')
            _cancel_checkpoint(cancelled)
            points_count = _validate_and_apply_operation(doc, op, limit, points_count, replay=replay, cancelled=cancelled)
        if len(operations) in pending_analyses:
            _replay_background(replay, pending_analyses[len(operations)], cancelled, 'empty')
        for _ in range(len(operations) - cursor):
            _cancel_checkpoint(cancelled)
            _ensure(replay.undo(), 'Redo branch exceeds the history budget')
        _ensure(len(replay.history._undo) >= undo_count and len(replay.history._redo) == redo_count,
                'Checkpoint history exceeds the history budget')
        if undo_count == 0:
            replay.history._undo.clear()
        else:
            replay.history._undo[:] = replay.history._undo[-undo_count:]
        if legacy_states is not None:
            map_bytes = sum(replay._background_map_bytes(fill) for fill in replay._background_fills.values())
            replay.history.max_bytes = min(_MAX_HISTORY_BYTES, max_bytes + map_bytes)
            _ensure(replay.history._total_bytes() + map_bytes <= replay.history.max_bytes,
                    'Checkpoint diagnostics exceed the history budget')
            replay._checkpoint_background_states = None
        replay._enforce_background_budget()
        _cancel_checkpoint(cancelled)
    except (KeyError, TypeError, OverflowError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('Invalid retouch checkpoint') from exc
    return replay


def _legacy_background_states(operations, analyses, first):
    states = {index + 1 for index, op in enumerate(operations) if isinstance(op, dict) and op.get('type') == 'auto_background'}
    states.update(analyses)
    if not states:
        return None
    earlier = [state for state in states if state <= first]
    baseline = max(earlier) if earlier else None
    if baseline is not None and any(isinstance(op, dict) and op.get('type') == 'restore_all' for op in operations[baseline:first]):
        baseline = None
    return {state for state in states if state > first or state == baseline}


def _replay_background(replay, operation, cancelled, expected_status):
    _validate_background_operation(operation, len(replay.frames))
    stacked = replay.stacked_image
    if operation.get('from_stacked') and (stacked is None or stacked.shape != replay.working.shape):
        raise ValueError('Stacked image required by checkpoint is missing or has the wrong shape')
    if not operation.get('from_stacked'):
        replay.stacked_image = replay.base if operation.get('from_base') else replay.working
    try:
        status = replay.auto_background(
            operation['preset'], operation['clean'], cancelled,
            keep_soft_parts=operation.get('keep_soft_parts', False), near_end=operation.get('near_end'))
    finally:
        replay.stacked_image = stacked
    if status == 'cancelled':
        raise ValueError('Retouch replay cancelled')
    if status != expected_status:
        raise ValueError('Auto background could not be replayed')
    if status == 'committed':
        replay._operations[-1] = dict(operation)
    else:
        replay._background_analyses[replay._cursor] = dict(operation)


def _load_project_snapshot(doc, path, pixel_digests, cancelled):
    """Load a snapshot against pixels checked while populating the document."""
    _verified_project_provenance(doc, pixel_digests, cancelled)
    with open(path, 'rb') as stream:
        replay = _load_snapshot(doc, stream, cancelled, verified_pixels=True)
    _install_checkpoint(doc, replay)


def load_checkpoint(doc, path, cancelled=None, *, approved=None):
    stamp, digest = approved if approved is not None else (None, None)
    metadata_hash = hashlib.sha256() if digest is not None else None
    with _open_selected_checkpoint(path, stamp) as (stream, _):
        replay = _replay_checkpoint(doc, stream, cancelled, metadata_hash)
        if metadata_hash is not None and metadata_hash.digest() != digest:
            raise CheckpointChangedError()
    _cancel_checkpoint(cancelled)
    _install_checkpoint(doc, replay)


def _install_checkpoint(doc, replay):
    doc.working, doc.history, doc.history.base = replay.working, replay.history, doc.base
    doc._operations, doc._cursor = replay._operations, replay._cursor
    doc._background_fills, doc._background_analyses = replay._background_fills, replay._background_analyses
    doc._point_count = replay._point_count


def _fill_metadata(fill):
    return {name: getattr(fill, name) for name in _FILL_METADATA_KEYS}


class _DigestStream:
    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return self.stream.write(data)

    def read(self, count):
        data = self.stream.read(count)
        self.digest.update(data)
        return data


def _write_payload(archive, name, array, cancelled):
    with archive.open(name, 'w', force_zip64=True) as stream:
        output = _DigestStream(stream)
        np.lib.format.write_array_header_1_0(output, {
            'descr': np.lib.format.dtype_to_descr(array.dtype), 'fortran_order': False, 'shape': array.shape})
        for block in pixel_blocks(array):
            _cancel_checkpoint(cancelled, saving=True)
            output.write(memoryview(np.ascontiguousarray(block)).cast('B'))
        return output.digest.hexdigest()


def _write_snapshot(doc, stream, record, cancelled):
    record['version'] = 2
    snapshot, payloads = {'undo': [], 'redo': [], 'background_fills': []}, {}
    record['snapshot'], record['payloads'] = snapshot, payloads
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        payloads['working.npy'] = _write_payload(archive, 'working.npy', doc.working, cancelled)
        for direction, entries in (('undo', doc.history._undo), ('redo', doc.history._redo)):
            for index, entry in enumerate(entries):
                coordinates = []
                snapshot[direction].append(coordinates)
                for (tx, ty), tile in sorted(entry.items()):
                    coordinates.append([tx, ty])
                    name = f'{direction}/{index}/{tx}_{ty}.npy'
                    payloads[name] = _write_payload(archive, name, tile, cancelled)
        for state, fill in sorted(doc._background_fills.items()):
            snapshot['background_fills'].append({'cursor': state, 'result': _fill_metadata(fill)})
            for layer_name, layer, _ in fill.missing.layers():
                name = f'maps/{state}/{layer_name}.npy'
                payloads[name] = _write_payload(archive, name, layer, cancelled)
        _cancel_checkpoint(cancelled, saving=True)
        data = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(data) > MAX_FILE_BYTES:
            raise ValueError('Retouch history is too large to save')
        archive.writestr('metadata.json', data)


def _admit_archive_directory(stream, cancelled=None):
    from core.resource_policy import require_memory
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    length = min(size, 22)
    stream.seek(size - length)
    end, position = stream.read(length), 0
    if not (len(end) == 22 and end.startswith(b'PK\x05\x06') and end.endswith(b'\x00\x00')):
        length = min(size, 65557)
        stream.seek(size - length)
        end = stream.read(length)
        position = end.rfind(b'PK\x05\x06')
    if position < 0 or len(end) - position < 22:
        raise ValueError('Invalid retouch checkpoint archive')
    _, disk, dir_disk, disk_count, count, dir_size, offset, comment = struct.unpack('<4s4H2LH', end[position:position + 22])
    if disk or dir_disk or disk_count != count or position + 22 + comment != len(end):
        raise ValueError('Unsupported retouch checkpoint archive directory')
    directory_end = size - length + position
    locator = b''
    if directory_end >= 20:
        stream.seek(directory_end - 20)
        locator = stream.read(20)
    zip64 = locator.startswith(b'PK\x06\x07')
    if (dir_size == 0xffffffff or offset == 0xffffffff) and not zip64:
        raise ValueError('Missing ZIP64 checkpoint directory')
    if zip64:
        if len(locator) != 20:
            raise ValueError('Invalid ZIP64 checkpoint directory')
        signature, disk, zip64_offset, disks = struct.unpack('<4sLQL', locator)
        if signature != b'PK\x06\x07' or disk or disks != 1:
            raise ValueError('Unsupported ZIP64 checkpoint directory')
        stream.seek(zip64_offset)
        header = stream.read(56)
        if len(header) != 56:
            raise ValueError('Invalid ZIP64 checkpoint directory')
        fields = struct.unpack('<4sQ2H2L4Q', header)
        if (fields[0] != b'PK\x06\x06' or fields[1] != 44 or fields[4] or fields[5]
                or fields[6] != fields[7] or zip64_offset + 56 != directory_end - 20):
            raise ValueError('Unsupported ZIP64 checkpoint directory')
        count, dir_size, offset = fields[7], fields[8], fields[9]
        directory_end = zip64_offset
    if not 1 <= count <= MAX_ARCHIVE_MEMBERS or dir_size < count * 46 or offset < 0 or offset + dir_size != directory_end:
        raise ValueError('Retouch checkpoint archive directory exceeds its limits')
    require_memory(dir_size * 4 + count * 1024 + 131072)
    position = offset
    for _ in range(count):
        _cancel_checkpoint(cancelled)
        stream.seek(position)
        header = stream.read(46)
        if len(header) != 46 or header[:4] != b'PK\x01\x02':
            raise ValueError('Invalid checkpoint member directory')
        name_sz, extra_sz, comment_sz = struct.unpack_from('<3H', header, 28)
        position += 46 + name_sz + extra_sz + comment_sz
        if position > directory_end:
            raise ValueError('Checkpoint member directory exceeds its bounds')
    if position != directory_end:
        raise ValueError('Checkpoint archive member count does not match')
    stream.seek(0)


@contextmanager
def _open_archive(stream, cancelled=None):
    try:
        _admit_archive_directory(stream, cancelled)
        with zipfile.ZipFile(stream, 'r') as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(set(names)) != len(names) or any(
                    info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1
                    or info.file_size != info.compress_size for info in infos):
                raise ValueError('Duplicate or unsupported checkpoint archive members')
            yield archive
    except (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, struct.error, EOFError, OverflowError) as exc:
        raise ValueError('Invalid retouch checkpoint archive') from exc


def _archive_metadata(archive, metadata_hash=None):
    try:
        info = archive.getinfo('metadata.json')
    except KeyError as exc:
        raise ValueError('Retouch checkpoint metadata is missing') from exc
    with archive.open(info) as stream:
        record = _read_bounded_json(stream, info.file_size, metadata_hash,
                                    err_label='Invalid retouch checkpoint metadata', exact_size=True)
    if not isinstance(record, dict) or type(record.get('version')) is not int or record['version'] != 2:
        raise ValueError('Unsupported retouch history version')
    return record


def _snapshot_operations(doc, operations):
    if not isinstance(operations, list) or len(operations) > MAX_OPERATIONS:
        raise ValueError('Invalid retouch operation list')
    points_count, limit = 0, max(doc.width, doc.height) * 8 + 2048
    for operation in operations:
        points_count = _validate_and_apply_operation(doc, operation, limit, points_count)
    return points_count


def _validate_background_operation(operation, frame_count):
    if (not isinstance(operation, dict) or operation.get('type') != 'auto_background'
            or operation.get('preset') not in ('auto', 'soft', 'sharp')
            or type(operation.get('clean')) is not bool
            or type(operation.get('keep_soft_parts', False)) is not bool
            or not (operation.get('near_end') is None
                    or (type(operation.get('near_end')) is int and operation['near_end'] in (0, frame_count - 1)))
            or type(operation.get('from_base', False)) is not bool
            or type(operation.get('from_stacked', False)) is not bool
            or (operation.get('from_base') and operation.get('from_stacked'))):
        raise ValueError('Invalid auto background operation')


def _snapshot_fill_metadata(doc, metadata):
    if not isinstance(metadata, dict) or type(metadata.get('changed')) is not bool:
        raise ValueError('Invalid background diagnostic metadata')
    _integer(metadata['background_frame'], 0, len(doc.frames) - 1)
    _integer(metadata['far_end'], 0, len(doc.frames) - 1)
    _number(metadata['subject_fraction'], 0, 1)
    _number(metadata['recorded_share'], 0, 1)
    if metadata['preset_used'] not in ('soft', 'sharp', 'forced') or not isinstance(metadata['stats'], dict):
        raise ValueError('Invalid background diagnostic metadata')
    pending = [metadata['stats']]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError('Invalid background diagnostic statistics')
    return {key: metadata[key] for key in _FILL_METADATA_KEYS}


def _payload_header(stream, expected_shape, expected_dtype):
    version = np.lib.format.read_magic(stream)
    if version not in ((1, 0), (2, 0)):
        raise ValueError('Unsupported checkpoint NumPy payload version')
    length_size = 2 if version == (1, 0) else 4
    encoded_length = stream.read(length_size)
    if len(encoded_length) != length_size:
        raise ValueError('Truncated checkpoint NumPy header')
    header_size = int.from_bytes(encoded_length, 'little')
    if not 1 <= header_size <= 4096:
        raise ValueError('Checkpoint NumPy header exceeds its limit')
    header = stream.read(header_size)
    if len(header) != header_size:
        raise ValueError('Truncated checkpoint NumPy header')
    bounded = io.BytesIO(encoded_length + header)
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = reader(bounded, max_header_size=4096)
    if shape != expected_shape or any(type(v) is not int for v in shape) or fortran or dtype.hasobject or dtype != expected_dtype:
        raise ValueError('Checkpoint payload shape or dtype does not match')


def _read_payload(archive, name, target, digest, cancelled):
    with archive.open(name) as stream:
        source = _DigestStream(stream)
        _payload_header(source, target.shape, target.dtype)
        for target_block in pixel_blocks(target, write=True):
            view, position = memoryview(target_block).cast('B'), 0
            while position < len(view):
                _cancel_checkpoint(cancelled)
                if not (block := source.read(min(PAYLOAD_CHUNK_BYTES, len(view) - position))):
                    raise ValueError('Truncated checkpoint payload')
                view[position:position + len(block)] = block
                position += len(block)
        if source.read(1) or source.digest.hexdigest() != digest:
            raise ValueError('Checkpoint payload checksum does not match')


def _load_snapshot(doc, stream, cancelled, *, verified_pixels=False, metadata_hash=None):
    from core.background_fill import BackgroundFillResult, MissingData
    from core.frame_storage import frame_region
    from core.resource_policy import require_memory
    from utils.retouch import RetouchDocument, TILE
    try:
        with _open_archive(stream, cancelled) as archive:
            record = _archive_metadata(archive, metadata_hash)
            _ensure(record.get('budget_scope') == 'history_and_diagnostics', 'Unsupported retouch history budget scope')
            expected, operations, cursor, undo_count, redo_count, max_strokes, max_bytes, background_analyses = (
                _parse_record_header(doc, record, MAX_OPERATIONS, cancelled, verify_pixels=not verified_pixels))
            for op in background_analyses.values():
                _validate_background_operation(op, len(doc.frames))
            points_count = _snapshot_operations(doc, operations)
            _ensure(undo_count + redo_count <= max_strokes, 'Checkpoint history exceeds its stroke limit')
            snapshot, payloads = record['snapshot'], record['payloads']
            _ensure(isinstance(snapshot, dict) and isinstance(payloads, dict), 'Invalid retouch snapshot manifest')
            plan, history_plan, retained_bytes = [('working.npy', doc.base.shape, doc.base.dtype)], {}, 0
            for direction, count in (('undo', undo_count), ('redo', redo_count)):
                entries = snapshot[direction]
                _ensure(isinstance(entries, list) and len(entries) == count, 'Invalid snapshot history count')
                history_plan[direction] = []
                for index, coordinates in enumerate(entries):
                    _ensure(isinstance(coordinates, list) and coordinates, 'Invalid snapshot history tiles')
                    keys, entry_plan = set(), []
                    history_plan[direction].append(entry_plan)
                    for coordinate in coordinates:
                        _validate_pair(coordinate, list, 'Invalid snapshot tile coordinate')
                        tx = _integer(coordinate[0], 0, (doc.width - 1) // TILE)
                        ty = _integer(coordinate[1], 0, (doc.height - 1) // TILE)
                        _ensure((tx, ty) not in keys, 'Duplicate snapshot history tile')
                        keys.add((tx, ty))
                        shape = (min(TILE, doc.height - ty * TILE), min(TILE, doc.width - tx * TILE), *doc.base.shape[2:])
                        name = f'{direction}/{index}/{tx}_{ty}.npy'
                        entry_plan.append(((tx, ty), name, shape))
                        plan.append((name, shape, doc.base.dtype))
                        retained_bytes += math.prod(shape) * doc.base.dtype.itemsize
            fills = snapshot['background_fills']
            _ensure(isinstance(fills, list) and len(fills) <= max_strokes + 2, 'Invalid snapshot diagnostic states')
            fill_plan = {}
            for fill in fills:
                _ensure(isinstance(fill, dict), 'Invalid snapshot diagnostics')
                state = _integer(fill['cursor'], 0, len(operations))
                _ensure(state not in fill_plan and (state in background_analyses or (
                    state != 0 and operations[state - 1].get('type') == 'auto_background')),
                    'Invalid snapshot diagnostic state')
                fill_plan[state] = _snapshot_fill_metadata(doc, fill['result'])
                for layer in _LAYER_NAMES:
                    plan.append((f'maps/{state}/{layer}.npy', (doc.height, doc.width), np.dtype('uint8')))
                    retained_bytes += doc.height * doc.width
            _ensure(background_analyses.keys() <= fill_plan.keys(), 'Snapshot background analysis has no diagnostics')
            _ensure(retained_bytes <= max_bytes, 'Checkpoint history and diagnostics exceed the byte budget')
            names = {name for name, _shape, _dtype in plan}
            _ensure(set(payloads) == names and set(archive.namelist()) == names | {'metadata.json'},
                    'Unexpected or missing checkpoint archive payload')
            require_memory(retained_bytes + PAYLOAD_CHUNK_BYTES + len(plan) * 256)
            for name, shape, dtype in plan:
                _cancel_checkpoint(cancelled)
                digest = payloads[name]
                _ensure(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                        'Invalid checkpoint payload checksum')
                info = archive.getinfo(name)
                with archive.open(info) as stream:
                    _payload_header(stream, shape, dtype)
                    _ensure(info.file_size == stream.tell() + math.prod(shape) * dtype.itemsize,
                            'Checkpoint payload size does not match')
            replay = RetouchDocument._for_replay(doc, max_strokes=max_strokes, max_bytes=max_bytes, snapshot=True)
            replay._provenance, replay._operations, replay._cursor = doc._provenance, operations, cursor
            replay._point_count, replay._background_analyses = points_count, background_analyses
            _read_payload(archive, 'working.npy', replay.working, payloads['working.npy'], cancelled)
            for direction, entries in history_plan.items():
                destination = replay.history._undo if direction == 'undo' else replay.history._redo
                for entry_plan in entries:
                    entry = {}
                    destination.append(entry)
                    for key, name, shape in entry_plan:
                        tile = np.empty(shape, doc.base.dtype)
                        _read_payload(archive, name, tile, payloads[name], cancelled)
                        entry[key] = tile
            for state, metadata in fill_plan.items():
                layers = []
                for layer in _LAYER_NAMES:
                    name = f'maps/{state}/{layer}.npy'
                    data = np.empty((doc.height, doc.width), np.uint8)
                    _read_payload(archive, name, data, payloads[name], cancelled)
                    layers.append(data)
                replay._background_fills[state] = BackgroundFillResult(image=None, missing=MissingData(*layers), **metadata)
            for top in range(0, doc.height, TILE):
                _cancel_checkpoint(cancelled)
                rows = slice(top, top + TILE)
                with frame_region(doc.base, rows) as base, frame_region(replay.working, rows) as working:
                    for tx, left in enumerate(range(0, doc.width, TILE)):
                        columns = slice(left, left + TILE)
                        if not np.array_equal(base[:, columns], working[:, columns]):
                            replay.history._dirty.add((tx, top // TILE))
            replay._prune_background_fills()
            _ensure(replay._background_fills.keys() == fill_plan.keys(), 'Snapshot contains unreachable diagnostics')
            replay.history._reserved_bytes = replay._background_map_bytes(replay.background_fill)
            replay.history.evicted = cursor > undo_count
            if not verified_pixels:
                _check_provenance(doc, expected, cancelled)
            _cancel_checkpoint(cancelled)
            return replay
    except (KeyError, TypeError, OverflowError, UnicodeError, RecursionError) as exc:
        raise ValueError('Invalid retouch snapshot checkpoint') from exc
