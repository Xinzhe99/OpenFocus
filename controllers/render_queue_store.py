"""Persist pending render recipes and reopen their file-backed inputs on demand."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import stat
from threading import Thread

from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal

from core.algorithms import CROP_ONLY_ALIGNMENT, desktop_registration_parameters, resolve_fusion_parameters
from core.render_queue import RenderQueueItem, STATUS_QUEUED
from utils.logging_setup import get_logger

_VERSION = 1
_STORAGE_ERROR_ID = 'queue-storage-error'
_logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class FrameReference:
    path: str
    page: int
    name: str
    scale: float
    transforms: tuple
    fingerprint: tuple[int, int]
    generation: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class QueueSource:
    frames: tuple[FrameReference, ...]
    scale: float
    source_px_um: float | None
    pixel_size_um: float | None
    linear: bool
    project: str | None
    mask: FrameReference | None = None


@dataclass(slots=True)
class ResolvedQueueSource:
    frames: tuple
    names: tuple
    paths: tuple
    exifs: tuple
    profiles: tuple
    linear_metadata: object


class _SourceIssue(Exception):
    def __init__(self, code, path):
        self.issue = (code, path)


def capture_source(window, indices, options):
    """Capture descriptors only. The queue worker handles all disk access."""
    from core.source_frames import SourceFrame
    from utils.scalebar import effective_px_um

    if (not options.get('substack_plan') and getattr(window, 'roi_mode_active', False)
            and getattr(window, 'roi_aligned_images', None)):
        lbl = getattr(window, 'lbl_result_img', None)
        get_roi = getattr(lbl, 'get_roi_rect', None)
        rect = get_roi() if callable(get_roi) else None
        if rect is not None and 'roi_rect' not in options:
            options['roi_rect'] = (
                float(rect.x()),
                float(rect.y()),
                float(rect.width()),
                float(rect.height()),
            )
        return None
    try:
        json.dumps(options, allow_nan=False)
    except (TypeError, ValueError):
        return None
    names = window.image_filenames or ()
    frames = []
    for index in indices:
        frame = window.raw_images[index]
        if (not isinstance(frame, SourceFrame) or not os.path.isabs(frame.path)
                or any(op['operation'] not in ('rotate', 'flip', 'resize') for op in frame.transforms)):
            return None
        name = names[index] if index < len(names) else f'frame_{index + 1}'
        frames.append(FrameReference(frame.path, frame.page, name, frame.scale,
                                     frame.transforms, frame.fingerprint))
    mask_path = options.get('defect_mask_path')
    mask = (FrameReference(os.path.abspath(mask_path), 0, '', 1.0, (), ())
            if mask_path else None)
    return QueueSource(tuple(frames), window.current_scale_factor,
                       getattr(window, 'source_px_um', None), effective_px_um(window),
                       getattr(window, 'linear_dng_metadata', None) is not None,
                       getattr(window, 'project_path', None), mask)


def _file_identity(path):
    from core.source_frames import _file_generation_at

    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode):
        raise OSError(path)
    # FILE_ATTRIBUTE_OFFLINE, RECALL_ON_OPEN and RECALL_ON_DATA_ACCESS.
    if getattr(info, 'st_file_attributes', 0) & 0x00441000:
        return (info.st_size, info.st_mtime_ns), None
    return (info.st_size, info.st_mtime_ns), _file_generation_at(path)


def _identity_for(path, identities):
    if path not in identities:
        try:
            identities[path] = _file_identity(path)
        except OSError:
            identities[path] = None
    identity = identities[path]
    if identity is None:
        raise _SourceIssue('missing', path)
    return identity


def _verify_source(source, identities, *, accept_changes=False, stamps=None):
    if source is None:
        raise _SourceIssue('unavailable', '')
    changed = None
    for ref in _references(source):
        stamp, generation = _identity_for(ref.path, identities)
        expected_stamp, expected_generation = ref.fingerprint, ref.generation
        if stamps is not None and expected_generation is None:
            expected_stamp, expected_generation = stamps.get(
                (ref.path, expected_stamp), (expected_stamp or stamp, None))
        if (expected_stamp != stamp
                or (expected_generation is not None and expected_generation != generation)):
            if not accept_changes:
                changed = changed or ref.path
    if changed:
        raise _SourceIssue('changed', changed)


def _references(source):
    yield from source.frames
    if source.mask is not None:
        yield source.mask


def _verified_source(source, identities):
    def update(ref):
        stamp, generation = _identity_for(ref.path, identities)
        return replace(ref, fingerprint=stamp, generation=generation)

    return replace(source, frames=tuple(update(ref) for ref in source.frames),
                   mask=update(source.mask) if source.mask else None)


def _resolve_source(source, *, accept_changes, stamps=None):
    from collections import defaultdict

    from core.image_loader import linear_raw_metadata_matches
    from core.source_frames import scan_source, transform_frame

    identities = {}
    _verify_source(source, identities, accept_changes=accept_changes, stamps=stamps)
    accepted = _verified_source(source, identities) if accept_changes or stamps is not None else source
    containers = defaultdict(set)
    for ref in source.frames:
        containers[ref.path, ref.scale].add(ref.page)
    scanned = {}
    frames, names, paths, exifs, profiles = [], [], [], [], []
    for ref in source.frames:
        try:
            key = (ref.path, ref.scale)
            if key not in scanned:
                pages = containers[key]
                page = next(iter(pages)) if len(pages) == 1 else frozenset(pages)
                file_exifs, file_profiles = [], []
                descriptors = scan_source(ref.path, ref.scale, linear=source.linear,
                                          header_only=True, page_index=page,
                                          metadata_out=file_exifs, profiles_out=file_profiles)
                scanned[key] = {
                    frame.page: (frame, file_exifs[i][0] if i < len(file_exifs) else b'',
                                 file_profiles[i] if i < len(file_profiles) else b'')
                    for i, frame in enumerate(descriptors)
                }
            frame, exif, profile = scanned[key][ref.page]
            for operation in ref.transforms:
                frame = transform_frame(frame, operation['operation'], **{
                    name: value for name, value in operation.items() if name != 'operation'})
            if source.linear and (frame.linear_metadata is None or (
                    frames and not linear_raw_metadata_matches(frames[0].linear_metadata,
                                                               frame.linear_metadata))):
                raise ValueError('Incompatible linear RAW calibration')
        except (OSError, KeyError, RuntimeError, ValueError) as exc:
            _logger.info('Unable to reopen queued frame %s: %s', ref.path, exc)
            raise _SourceIssue('unreadable', ref.path) from exc
        frames.append(frame)
        names.append(ref.name)
        paths.append(ref.path)
        exifs.append(exif)
        profiles.append(profile)
    _verify_source(accepted, {})
    return accepted, ResolvedQueueSource(tuple(frames), tuple(names), tuple(paths),
                                         tuple(exifs), tuple(profiles), frames[0].linear_metadata)


def _record_source(source, reference_index):
    if source is None:
        return None

    return {
        'frames': [reference_index(ref) for ref in source.frames],
        'scale': source.scale, 'source_px_um': source.source_px_um,
        'pixel_size_um': source.pixel_size_um, 'linear': source.linear,
        'project': source.project, 'mask': reference_index(source.mask) if source.mask else None,
    }


def _read_reference(row):
    if not isinstance(row, list) or len(row) != 7:
        raise ValueError('Invalid queue frame reference')
    path, page, name, scale, transforms, stamp, generation = row
    if (not isinstance(path, str) or not os.path.isabs(path) or '\x00' in path
            or type(page) is not int or page < 0 or not isinstance(name, str)
            or type(scale) not in (float, int) or not 0 < scale <= 1
            or not isinstance(transforms, list) or not isinstance(stamp, list)
            or len(stamp) not in (0, 2) or any(type(value) is not int for value in stamp)
            or (generation is not None and (not isinstance(generation, list)
                or len(generation) != 5 or any(type(value) is not int for value in generation)))):
        raise ValueError('Invalid queue frame reference')
    for op in transforms:
        kind = op['operation']
        if kind in ('rotate', 'flip'):
            codes = (0, 1, 2) if kind == 'rotate' else (-1, 0, 1)
            if set(op) == {'operation', 'code'} and type(op['code']) is int and op['code'] in codes:
                continue
        if (kind == 'resize' and set(op) == {'operation', 'width', 'height'}
                and all(type(op[key]) is int and op[key] > 0 for key in ('width', 'height'))):
            continue
        raise ValueError('Unsupported queue frame transform')
    return FrameReference(path, page, name, scale, tuple(transforms), tuple(stamp),
                          tuple(generation) if generation is not None else None)


def _read_source(raw, count, references):
    if raw is None:
        return None

    def reference(index, *, is_mask=False):
        if type(index) is not int or not 0 <= index < len(references):
            raise ValueError('Invalid queue source index')
        ref = references[index]
        if ref is None or (not ref.fingerprint and not is_mask):
            raise ValueError('Invalid queue source reference')
        return ref

    if (not isinstance(raw, dict) or not isinstance(raw['frames'], list)
            or len(raw['frames']) != count or type(raw['linear']) is not bool
            or type(raw['scale']) not in (float, int) or not 0 < raw['scale'] <= 1
            or (raw['project'] is not None and not isinstance(raw['project'], str))):
        raise ValueError('Invalid queue source')
    for key in ('source_px_um', 'pixel_size_um'):
        value = raw[key]
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError('Invalid queue pixel size')
    return QueueSource(tuple(reference(ref) for ref in raw['frames']), raw['scale'],
                       raw['source_px_um'], raw['pixel_size_um'], raw['linear'], raw['project'],
                       reference(raw['mask'], is_mask=True) if raw['mask'] is not None else None)


def _job_record(item):
    return {
        'id': item.job_id, 'label': item.label, 'method': item.method, 'align_method': item.align_method,
        'method_params': item.method_params, 'align_params': item.align_params,
        'indices': item.frame_indices, 'options': item.options,
        'created_at': item.created_at, 'frame_count': item.frame_count,
    }


def _read_job(raw, references):
    if not isinstance(raw, dict):
        raise ValueError('Invalid queue job')
    indices = raw['indices']
    method, alignment = raw['method'], raw['align_method']
    count = raw['frame_count']
    if (not isinstance(indices, list) or type(count) is not int or count != len(indices)
            or count < (1 if alignment == CROP_ONLY_ALIGNMENT else 2)
            or any(type(index) is not int or index < 0 for index in indices)
            or any(not isinstance(raw[key], dict) for key in ('method_params', 'align_params', 'options'))
            or any(not isinstance(raw[key], str) for key in ('id', 'label', 'method', 'align_method'))
            or not raw['id'] or type(raw['created_at']) not in (int, float)
            or not math.isfinite(raw['created_at'])):
        raise ValueError('Invalid queue job')
    if method != 'none':
        resolve_fusion_parameters(method, raw['method_params'])
    if alignment != CROP_ONLY_ALIGNMENT:
        desktop_registration_parameters(alignment, raw['align_params'])
    options = dict(raw['options'])
    if 'substack_plan' in options:
        from core.substack_utils import read_substack_plan

        if method == 'none' or alignment == CROP_ONLY_ALIGNMENT:
            raise ValueError('Queued substacks require a fusion method')
        options['substack_plan'] = read_substack_plan(options['substack_plan'], count)
    if 'fusion_masks' in options:
        from core.fusion_masks import validate_mask_strokes

        options['fusion_masks'] = {int(row): validate_mask_strokes(strokes)
                                   for row, strokes in options['fusion_masks'].items()}
    if options.get('alignment_roi') is not None:
        options['alignment_roi'] = tuple(options['alignment_roi'])
        if (len(options['alignment_roi']) != 4
                or any(type(value) is not int for value in options['alignment_roi'])):
            raise ValueError('Invalid queue alignment area')
    strength = options.get('sharpen_strength', 100)
    if type(strength) not in (int, float) or not math.isfinite(strength):
        raise ValueError('Invalid queue sharpening strength')
    if 'raw_develop' in options:
        from core.raw_develop import RawDevelopSettings

        settings = RawDevelopSettings(**options['raw_develop'])
        if settings != settings.normalized():
            raise ValueError('Invalid queued RAW development settings')
    return RenderQueueItem(job_id=raw['id'], label=raw['label'], method=method, align_method=alignment,
                           method_params=raw['method_params'], align_params=raw['align_params'],
                           frame_indices=tuple(indices), frame_count=count, options=options,
                           created_at=raw['created_at'], source_reference=_read_source(raw['source'], count, references),
                           restored=True)


def _write_pending(path, items, stamps):
    if not items:
        path.unlink(missing_ok=True)
        return {}
    from utils.project_file import atomic_json_write

    live_stamps = {}
    references = []
    reference_indices = {}

    def reference_index(ref):
        key = (ref.path, ref.page, ref.name, ref.scale, tuple(tuple(op.items()) for op in ref.transforms),
               ref.fingerprint, ref.generation)
        index = reference_indices.get(key)
        if index is not None:
            return index
        fingerprint, generation = ref.fingerprint, ref.generation
        if generation is None:
            stamp_key = (ref.path, fingerprint)
            cached = live_stamps.get(stamp_key) or stamps.get(stamp_key)
            if cached is None:
                try:
                    current, identity = _file_identity(ref.path)
                    cached = (current, identity) if not fingerprint or fingerprint == current else (fingerprint, None)
                except OSError:
                    cached = (fingerprint, None)
            live_stamps[stamp_key] = cached
            fingerprint, generation = cached
        index = reference_indices[key] = len(references)
        references.append([ref.path, ref.page, ref.name, ref.scale, ref.transforms, fingerprint, generation])
        return index

    records = []
    for item in items:
        if item.incompatible_record is not None:
            records.append(item.incompatible_record)
            continue
        if item.session_only or item.source_reference is None:
            continue
        record = _job_record(item)
        # Never persist non-JSON-serializable payloads or corrupt 3-key stubs.
        try:
            json.dumps(record['options'], allow_nan=False)
            json.dumps(record['method_params'], allow_nan=False)
            json.dumps(record['align_params'], allow_nan=False)
        except (TypeError, ValueError):
            _logger.warning('Skipping non-serializable queued job %s (%s) from persistence',
                            item.job_id, item.label)
            continue
        record['source'] = _record_source(item.source_reference, reference_index)
        records.append(record)
    if not records:
        path.unlink(missing_ok=True)
        return {}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json_write(path, {'version': _VERSION, 'references': references, 'jobs': records}, indent=None)
    return live_stamps


def _incompatible_record(raw, references):
    if not isinstance(raw, dict):
        return {'unreadable': raw}
    if 'unreadable' in raw:
        return raw
    record = {key: raw[key] for key in ('id', 'label', 'frame_count') if key in raw}
    record['unreadable'] = raw
    source = raw.get('source')
    if isinstance(source, dict) and isinstance(source.get('frames'), list):
        indices = (*source['frames'], source.get('mask'))
        record['references'] = {str(index): references[index] for index in indices
                                if type(index) is int and 0 <= index < len(references)}
    return record


def _reject_constant(value):
    raise ValueError(f'Invalid JSON number: {value}')


def _load_pending(path):
    try:
        with path.open(encoding='utf-8') as stream:
            document = json.load(stream, parse_constant=_reject_constant)
    except FileNotFoundError:
        return []
    if (not isinstance(document, dict) or type(document.get('version')) is not int
            or document['version'] != _VERSION or not isinstance(document.get('references'), list)
            or not isinstance(document.get('jobs'), list)):
        raise ValueError('Unsupported queue snapshot')
    raw_references = document['references']
    references = []
    for entry in raw_references:
        try:
            references.append(_read_reference(entry))
        except (KeyError, TypeError, ValueError):
            references.append(None)
    items = []
    identities = {}
    ids = {_STORAGE_ERROR_ID}
    for raw in document['jobs']:
        try:
            item = _read_job(raw, references)
        except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
            record = _incompatible_record(raw, raw_references)
            label = record.get('label')
            item = RenderQueueItem(label=label if isinstance(label, str) else '', restored=True,
                                   source_issue=('incompatible', ''), incompatible_record=record)
            if isinstance(record.get('id'), str) and record['id']:
                item.job_id = record['id']
        if item.job_id in ids:
            raise ValueError('Duplicate queue job identity')
        ids.add(item.job_id)
        if not item.source_issue:
            try:
                _verify_source(item.source_reference, identities)
            except _SourceIssue as exc:
                item.source_issue = exc.issue
        items.append(item)
    return items


class RenderQueueStore(QObject):
    """Serialize storage operations and keep source checks off the GUI thread."""

    _storage_finished = pyqtSignal(object, object)
    _input_finished = pyqtSignal(str, bool, object, object)

    def __init__(self, queue, path: Path):
        super().__init__()
        self.queue = queue
        self.path = path
        self.restoring = True
        self.write_error = False
        self._dirty = False
        self._writing = False
        self._input_job = None
        self._stamps = {}
        self.closed = False
        self._save_timer = QTimer(self, singleShot=True)
        self._save_timer.timeout.connect(self.flush)
        queue.restoring = True
        queue.prepare_source = self.prepare
        queue.pending_changed.connect(self._pending_changed)
        self._storage_finished.connect(self._storage_done, Qt.ConnectionType.QueuedConnection)
        self._input_finished.connect(self._input_done, Qt.ConnectionType.QueuedConnection)
        self._start_storage(_load_pending, path)

    @property
    def blocked_storage(self):
        item = self.queue.get_job(_STORAGE_ERROR_ID)
        return item is not None and item.status == STATUS_QUEUED

    @property
    def has_unsaved_changes(self):
        return self._dirty

    def retry_save(self):
        self.write_error = False

    def _start_storage(self, operation, *args):
        def run():
            try:
                result, error = operation(*args), None
            except Exception as exc:
                result, error = None, exc
            if not self.closed and not sip.isdeleted(self):
                try:
                    self._storage_finished.emit(result, error)
                except RuntimeError:
                    pass

        Thread(target=run, name='render-queue-storage', daemon=True).start()

    def _pending_changed(self):
        self._dirty = True
        self.write_error = False
        self._save_timer.start(0)

    def flush(self):
        """Start an outstanding write and report whether closing must wait."""
        if self._writing:
            return True
        if not self._dirty or self.write_error:
            return False
        if self.restoring:
            return True
        if not self.blocked_storage:
            self._dirty = False
            self._writing = True
            pending = [replace(item, roi_snapshot=None) for item in self.queue.pending_items()]
            self._start_storage(_write_pending, self.path, pending, self._stamps)
        return self._writing

    def _storage_done(self, result, error):
        if self.closed:
            return
        if self.restoring:
            self.restoring = False
            if error is not None:
                _logger.warning('Unable to restore the render queue: %s', error)
                result = [RenderQueueItem(job_id=_STORAGE_ERROR_ID, restored=True,
                                          source_issue=('incompatible', str(self.path)))]
            self.queue.restore_pending(result)
        else:
            self._writing = False
            if error is not None:
                _logger.warning('Unable to save the render queue: %s', error)
                self._dirty = True
                self.write_error = True
                self.queue.queue_changed.emit()
            else:
                self._stamps = result
        self.flush()

    def prepare(self, item):
        if not item.restored and not (item.options.get('substack_plan') and item.source_reference):
            return True
        if item.resolved_source is not None:
            return True
        self._start_input(item, reconfirm=False)
        return False

    def reconfirm(self, job_id):
        item = self.queue.get_job(job_id)
        if (item is not None and item.status == STATUS_QUEUED and item.source_issue
                and item.source_issue[0] in ('missing', 'changed', 'unreadable')):
            self.queue.pause()
            self._start_input(item, reconfirm=True)

    def _start_input(self, item, *, reconfirm):
        if self._input_job is not None:
            return
        self._input_job = item.job_id
        item.checking_source = True
        self.queue.queue_changed.emit()
        job_id, source = item.job_id, item.source_reference
        stamps = None if item.restored else self._stamps

        def run():
            try:
                result, issue = _resolve_source(source, accept_changes=reconfirm, stamps=stamps), None
            except _SourceIssue as exc:
                result, issue = None, exc.issue
            except Exception:
                _logger.exception('Unable to prepare queued render inputs')
                result, issue = None, ('unreadable', '')
            if not self.closed and not sip.isdeleted(self):
                try:
                    self._input_finished.emit(job_id, reconfirm, result, issue)
                except RuntimeError:
                    pass

        Thread(target=run, name='render-queue-source', daemon=True).start()

    def _input_done(self, job_id, reconfirm, result, issue):
        if self.closed:
            return
        self._input_job = None
        item = self.queue.get_job(job_id)
        if item is not None:
            item.checking_source = False
        if item is None or item.status != STATUS_QUEUED:
            self.queue.queue_changed.emit()
            self.queue.notify_pipeline_idle()
            return
        item.source_issue = issue
        if issue is not None:
            self.queue.pause()
        elif reconfirm:
            item.source_reference = result[0]
            item.source_frame_ids = ()
            self.queue.pending_changed.emit()
        else:
            item.resolved_source = result[1]
            try:
                self.queue.notify_pipeline_idle()
            finally:
                item.resolved_source = None
        self.queue.queue_changed.emit()
