"""Bounded disk cache for complete registration results.

The manifest atomically selects an immutable generation; failed writes leave the previous generation readable.
"""
from contextlib import contextmanager
from dataclasses import asdict
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

from constants import OPENFOCUS_WIDE_ALIGNMENT_BACKEND, PERSPECTIVE_PLAN_BACKEND
from utils.image_utils import imwrite_auto

CACHE_FORMAT_VERSION = 6
PLAN_CACHE_VERSION = 3
_PERSPECTIVE_ESTIMATOR_VERSION = 2
_OPENFOCUS_PLAN_BACKEND = OPENFOCUS_WIDE_ALIGNMENT_BACKEND
_PERSPECTIVE_PLAN_BACKEND = PERSPECTIVE_PLAN_BACKEND
DEFAULT_CACHE_BYTES = 2 * 1024 ** 3
_cache_lock = threading.Lock()
_SIGNATURE_NAME = re.compile(r'[0-9a-f]{32}')
_GENERATION_NAME = re.compile(r'generation-[a-z0-9_]{8}')
_PENDING_NAME = re.compile(r'\.pending-[a-z0-9_]{8}')
_FRAME_NAME = re.compile(r'aligned_[0-9]{4,}\.png')
_ENCODER_TEMP_NAME = re.compile(r'tmp[a-z0-9_]{8}\.png')
_CHECKSUM = re.compile(r'[0-9a-f]{64}')
_PLAN_PARAM_CHECKS = (
    ('max_shift_ratio', float, 'max_shift_ratio'),
    ('max_shift_x_ratio', float, 'effective_max_shift_x_ratio'),
    ('max_shift_y_ratio', float, 'effective_max_shift_y_ratio'),
    ('auto_crop', bool, 'auto_crop'),
    ('interpolation', lambda v: v, 'interpolation'),
    ('reference_frame', lambda v: int(v) - 1, 'reference_index'),
    ('rotation', float, 'rotation'),
    ('magnification', float, 'magnification'),
    ('failure_policy', lambda v: v, 'failure_policy'),
)


class _CacheBusy(Exception):
    pass


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def cache_dir() -> str:
    """Shared alignment cache for this user, independent of the source stack."""
    if os.environ.get('OPENFOCUS_DATA_DIR'):
        from utils.app_paths import user_data_dir
        return os.fspath(user_data_dir() / 'alignment-cache')
    env_var, fallback = (
        ('LOCALAPPDATA', Path('AppData', 'Local')) if sys.platform == 'win32'
        else ('', Path('Library', 'Caches')) if sys.platform == 'darwin'
        else ('XDG_CACHE_HOME', Path('.cache'))
    )
    base = Path(os.environ.get(env_var) or '') if env_var else Path()
    if not base.is_absolute():
        base = Path.home() / fallback
    return os.fspath(base / 'OpenFocus' / 'alignment-cache')


def _plain_stat(info, kind):
    return kind(info.st_mode) and not (getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _plain_path(path, kind):
    return _plain_stat(os.lstat(path), kind)


def _cache_directory(path, *, create=False):
    if create:
        os.makedirs(path, mode=0o700, exist_ok=True)
    if not _plain_path(path, stat.S_ISDIR):
        raise OSError(f'Not an alignment cache directory: {path}')


@contextmanager
def _cache_access(root, should_cancel, *, create=False, blocking=True):
    """Serialize cache access across threads, render workers and application instances."""
    if blocking:
        while not _cache_lock.acquire(timeout=0.05):
            _check_cancel(should_cancel)
    elif not _cache_lock.acquire(blocking=False):
        raise _CacheBusy
    try:
        _check_cancel(should_cancel)
        _cache_directory(root, create=create)
        path = os.path.join(root, '.lock')
        if os.path.lexists(path) and not _plain_path(path, stat.S_ISREG):
            raise OSError('Invalid alignment cache lock file')
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
        try:
            while True:
                _check_cancel(should_cancel)
                try:
                    if os.name == 'nt':
                        import msvcrt
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if not blocking:
                        raise _CacheBusy from exc
                    time.sleep(0.05)
            _check_cancel(should_cancel)
            yield
        finally:
            os.close(fd)
    finally:
        _cache_lock.release()


def _read_frame(path: str) -> Optional[np.ndarray]:
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None


def _canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def _request_hash(request):
    return hashlib.sha256(_canonical_json_bytes(request)).hexdigest()[:32]


def _signature(folder: str, filenames: List[str], align_options: Tuple[str, ...],
               downscale_width: Optional[int], scale_factor: float = 1.0,
               frame_shape: Optional[Tuple[int, int]] = None, *, identity=None) -> str:
    from core.algorithms import alignment_steps
    sources = []
    for name in filenames:
        path = os.path.realpath(os.path.join(folder, name))
        try:
            info = os.stat(path)
            sources.append((path, info.st_size, info.st_mtime_ns))
        except OSError:
            sources.append((path,))
    steps = alignment_steps(align_options)
    request = (CACHE_FORMAT_VERSION, steps, downscale_width, scale_factor, frame_shape, identity or {}, sources)
    if 'homography' in steps or 'ecc' in steps:
        request += (_PERSPECTIVE_ESTIMATOR_VERSION,)
    return _request_hash(request)


def _registration_dispatch(manifest):
    from core.render_context import RegistrationDispatch
    data = manifest.get('registration_dispatch')
    if not isinstance(data, list):
        return ()
    result = []
    for entry in data:
        if not isinstance(entry, dict):
            return ()
        try:
            stage = RegistrationDispatch(**entry)
        except TypeError:
            return ()
        values = (stage.method, stage.estimation, stage.warp,
                  *((stage.resize_accelerator,) if stage.resize_accelerator is not None else ()))
        if (not all(isinstance(v, str) and v.strip() and len(v) <= 256 for v in values)
                or type(stage.resize_fallback) is not bool):
            return ()
        result.append(stage)
    return tuple(result)


def _generation_size(directory, *, pending=False):
    if not _plain_path(directory, stat.S_ISDIR):
        return None
    size = 0
    with os.scandir(directory) as frames:
        for frame in frames:
            info = frame.stat(follow_symlinks=False)
            known = _FRAME_NAME.fullmatch(frame.name) or (pending and _ENCODER_TEMP_NAME.fullmatch(frame.name))
            if not known or not _plain_stat(info, stat.S_ISREG):
                return None
            size += info.st_size
    return size


def _remove_pending(root):
    for name in os.listdir(root):
        if not _PENDING_NAME.fullmatch(name):
            continue
        directory = os.path.join(root, name)
        try:
            _cache_directory(directory)
            for child in os.listdir(directory):
                path = os.path.join(directory, child)
                if ((child == 'meta.json' and _plain_path(path, stat.S_ISREG))
                        or (_GENERATION_NAME.fullmatch(child) and _generation_size(path, pending=True) is not None)):
                    continue
                break
            else:
                shutil.rmtree(directory)
        except OSError:
            continue


def _owned_entries(root):
    for kind, parent in (('aligned', root), ('plan', os.path.join(root, 'plans'))):
        try:
            _cache_directory(parent)
            names = os.listdir(parent)
        except OSError:
            if kind == 'aligned':
                raise
            continue
        for name in names:
            if not _SIGNATURE_NAME.fullmatch(name):
                continue
            directory = os.path.join(parent, name)
            meta_path = os.path.join(directory, 'meta.json')
            try:
                _cache_directory(directory)
                info = os.lstat(meta_path)
                if not _plain_stat(info, stat.S_ISREG):
                    continue
                with open(meta_path, encoding='utf-8') as handle:
                    meta = json.load(handle)
                count = meta.get('count')
                if meta.get('signature') != name or type(count) is not int or count < 0:
                    continue
                children, size = set(os.listdir(directory)) - {'meta.json'}, info.st_size
                if kind == 'plan':
                    if (children or meta.get('version') != PLAN_CACHE_VERSION
                            or meta.get('backend') not in (_PERSPECTIVE_PLAN_BACKEND, _OPENFOCUS_PLAN_BACKEND)
                            or not isinstance(meta.get('plan'), dict)
                            or not _CHECKSUM.fullmatch(meta.get('sha256', ''))):
                        continue
                else:
                    if meta.get('version') not in (3, 4, 5, 6, CACHE_FORMAT_VERSION) or meta.get('generation') not in children:
                        continue
                    for child in children:
                        if not _GENERATION_NAME.fullmatch(child) or (gs := _generation_size(os.path.join(directory, child))) is None:
                            break
                        size += gs
                    else:
                        yield info.st_mtime_ns, (kind, name), directory, size
                    continue
                yield info.st_mtime_ns, (kind, name), directory, size
            except (OSError, ValueError, TypeError, AttributeError):
                continue


def _prune(root, keep, max_bytes):
    entries = list(_owned_entries(root))
    total = sum(size for _, _, _, size in entries)
    for _, key, directory, size in sorted(entries):
        if total <= max_bytes:
            break
        if key != keep:
            try:
                shutil.rmtree(directory)
            except OSError:
                continue
            total -= size


def clear_alignment_cache() -> Optional[int]:
    """Remove owned entries, returning their count or None if the cache is busy."""
    root = cache_dir()
    try:
        with _cache_access(root, None, blocking=False):
            _remove_pending(root)
            removed = 0
            for _, _, directory, _ in _owned_entries(root):
                shutil.rmtree(directory)
                removed += 1
            return removed
    except FileNotFoundError:
        return 0
    except _CacheBusy:
        return None


def _load_entry(folder, should_cancel, with_dispatch, compute_sig, expected_version,
                expected_count, load_payload, *, subdirs=(), max_meta_bytes=None):
    _check_cancel(should_cancel)
    if not folder or not os.path.isdir(folder):
        return None
    sig = compute_sig()
    root = cache_dir()
    parent = os.path.join(root, *subdirs)
    directory = os.path.join(parent, sig)
    meta_path = os.path.join(directory, 'meta.json')
    with _cache_access(root, should_cancel):
        for path in ((parent, directory) if subdirs else (directory,)):
            _cache_directory(path)
        if not _plain_path(meta_path, stat.S_ISREG):
            return None
        if max_meta_bytes is not None and os.stat(meta_path).st_size > max_meta_bytes:
            return None
        with open(meta_path, encoding='utf-8') as handle:
            meta = json.load(handle)
        if meta.get('version') != expected_version or meta.get('signature') != sig or meta.get('count') != expected_count:
            return None
        if (payload := load_payload(directory, meta)) is None or sig != compute_sig():
            return None
        _check_cancel(should_cancel)
        os.utime(meta_path, None)
        return (payload, _registration_dispatch(meta)) if with_dispatch else payload


def _save_entry(folder, should_cancel, max_cache_bytes, compute_sig, build_staged,
                keep_kind, *, subdirs=(), allow_nan=True, registration_dispatch=()):
    _check_cancel(should_cancel)
    if not folder or not os.path.isdir(folder) or max_cache_bytes <= 0:
        return
    sig, root = compute_sig(), cache_dir()
    parent = os.path.join(root, *subdirs)
    directory = os.path.join(parent, sig)
    with _cache_access(root, should_cancel, create=True):
        _remove_pending(root)
        with tempfile.TemporaryDirectory(prefix='.pending-', dir=root) as staging:
            if (built := build_staged(staging, sig)) is None:
                return
            meta, payload_bytes, generation, frames_dir, verify_fn = built
            if registration_dispatch:
                meta['registration_dispatch'] = [asdict(stage) for stage in registration_dispatch]
            manifest = os.path.join(staging, 'meta.json')
            with open(manifest, 'w', encoding='utf-8') as handle:
                json.dump(meta, handle, allow_nan=allow_nan)
            if payload_bytes + os.stat(manifest).st_size > max_cache_bytes:
                return
            if (verify_fn is not None and not verify_fn()) or sig != compute_sig():
                return
            _check_cancel(should_cancel)
            if subdirs:
                _cache_directory(parent, create=True)
            if not os.path.lexists(directory):
                os.replace(staging, directory)
            else:
                _cache_directory(directory)
                if generation is not None and frames_dir is not None:
                    generation_path = os.path.join(directory, generation)
                    os.replace(frames_dir, generation_path)
                    try:
                        os.replace(manifest, os.path.join(directory, 'meta.json'))
                    except OSError:
                        shutil.rmtree(generation_path, ignore_errors=True)
                        raise
                    for name in os.listdir(directory):
                        if name != generation and _GENERATION_NAME.fullmatch(name):
                            old = os.path.join(directory, name)
                            if _generation_size(old) is not None:
                                shutil.rmtree(old, ignore_errors=True)
                else:
                    os.replace(manifest, os.path.join(directory, 'meta.json'))
            _prune(root, (keep_kind, sig), max_cache_bytes)


def load_aligned(folder: str, filenames: List[str], align_options: Tuple[str, ...],
                 downscale_width: Optional[int], scale_factor: float = 1.0,
                 frame_shape: Optional[Tuple[int, int]] = None, *, identity=None, should_cancel=None,
                 with_dispatch=False) -> Optional[List[np.ndarray] | Tuple[List[np.ndarray], tuple]]:
    """Read a matching pixel generation, with original dispatch when requested."""
    def load_frames(cdir, meta):
        from core.frame_storage import store_frame
        from core.resource_policy import require_memory
        generation = meta.get("generation", "")
        if not _GENERATION_NAME.fullmatch(generation):
            return None
        generation_dir = os.path.join(cdir, generation)
        _cache_directory(generation_dir)
        descriptions = meta.get("frames", [])
        if len(descriptions) != len(filenames):
            return None
        sizes = [int(frame["nbytes"]) for frame in descriptions]
        if not sizes or min(sizes) <= 0:
            return None
        require_memory(3 * max(sizes))
        frames = []
        for index, description in enumerate(descriptions):
            _check_cancel(should_cancel)
            frame_path = os.path.join(generation_dir, f"aligned_{index:04d}.png")
            if not _plain_path(frame_path, stat.S_ISREG):
                return None
            image = _read_frame(frame_path)
            _check_cancel(should_cancel)
            if (image is None or list(image.shape) != description["shape"]
                    or image.dtype.str != description["dtype"] or image.nbytes != sizes[index]):
                return None
            frames.append(store_frame(image))
        return frames

    try:
        return _load_entry(
            folder, should_cancel, with_dispatch,
            lambda: _signature(folder, filenames, align_options, downscale_width, scale_factor, frame_shape, identity=identity),
            CACHE_FORMAT_VERSION, len(filenames), load_frames,
        )
    except (OSError, ValueError, TypeError, KeyError, MemoryError, cv2.error):
        return None


def save_aligned(folder: str, filenames: List[str], aligned_images: List[np.ndarray],
                 align_options: Tuple[str, ...], downscale_width: Optional[int], scale_factor: float = 1.0,
                 frame_shape: Optional[Tuple[int, int]] = None, *, identity=None, should_cancel=None,
                 max_cache_bytes=DEFAULT_CACHE_BYTES, registration_dispatch=()) -> None:
    """Best-effort encoding; only a complete, uncancelled manifest is committed."""
    if not aligned_images or len(filenames) != len(aligned_images):
        _check_cancel(should_cancel)
        return
    try:
        from core.resource_policy import require_memory
        require_memory(max(image.nbytes for image in aligned_images) * 3)

        def build(staging, sig):
            generation = 'generation-' + os.path.basename(staging)[len('.pending-'):]
            frames = os.path.join(staging, generation)
            os.mkdir(frames)
            encoded_bytes, descriptions = 0, []
            for index, image in enumerate(aligned_images):
                _check_cancel(should_cancel)
                path = os.path.join(frames, f'aligned_{index:04d}.png')
                if not imwrite_auto(path, image, exif=b''):
                    return None
                _check_cancel(should_cancel)
                encoded_bytes += os.stat(path).st_size
                if encoded_bytes > max_cache_bytes:
                    return None
                descriptions.append({'shape': list(image.shape), 'dtype': image.dtype.str, 'nbytes': image.nbytes})
            meta = {'version': CACHE_FORMAT_VERSION, 'signature': sig, 'count': len(aligned_images),
                    'generation': generation, 'frames': descriptions, 'encoded_bytes': encoded_bytes}
            return meta, encoded_bytes, generation, frames, None

        _save_entry(
            folder, should_cancel, max_cache_bytes,
            lambda: _signature(folder, filenames, align_options, downscale_width, scale_factor, frame_shape, identity=identity),
            build, 'aligned', registration_dispatch=registration_dispatch,
        )
    except (OSError, ValueError, TypeError, MemoryError, cv2.error):
        pass


def _plan_backend(identity):
    return (_PERSPECTIVE_PLAN_BACKEND
            if (identity or {}).get('registration_backend') == _PERSPECTIVE_PLAN_BACKEND
            else _OPENFOCUS_PLAN_BACKEND)


def _reduced_raw_decode(source):
    from core.image_loader import is_raw_source
    path, scale = getattr(source, 'path', ''), getattr(source, 'scale', 1.0)
    return bool(path and getattr(source, 'linear_metadata', None) is None and 0 < scale <= 0.5 and is_raw_source(path))


def _plan_signature(folder, filenames, sources, identity):
    from core.openfocus_alignment import _source_context
    from core.source_frames import SourceFrame
    if len(filenames) != len(sources):
        raise ValueError('Alignment cache source count mismatch')
    descriptions = []
    for name, source in zip(filenames, sources):
        if not isinstance(source, (np.ndarray, SourceFrame)):
            raise ValueError('Processed sources cannot use the disk alignment plan cache')
        path = os.path.realpath(os.path.join(folder, name))
        stamp = os.stat(path)
        entry = {'path': path, 'size': stamp.st_size, 'mtime': stamp.st_mtime_ns,
                 'shape': list(source.shape), 'dtype': np.dtype(source.dtype).str,
                 'context': _source_context(source), 'source_path': os.fspath(getattr(source, 'path', '')),
                 'page': int(getattr(source, 'page', 0))}
        if _reduced_raw_decode(source):
            entry['decode'] = 'raw-half-size'
        elif getattr(source, 'linear_metadata', None) is not None:
            entry['decode'] = 'linear-balanced'
        descriptions.append(entry)
    request = {'version': PLAN_CACHE_VERSION, 'backend': _plan_backend(identity),
               'sources': descriptions, 'identity': identity or {}}
    if request['backend'] == 'opencv-perspective-v1':
        request['estimator_version'] = _PERSPECTIVE_ESTIMATOR_VERSION
    return _request_hash(request)


def _plan_sha256(plan):
    return hashlib.sha256(_canonical_json_bytes(plan.to_dict())).hexdigest()


def _validate_plan_request(plan, identity):
    from core.registration import PerspectiveAlignmentPlan
    request = identity or {}
    if isinstance(plan, PerspectiveAlignmentPlan):
        from core.algorithms import alignment_steps, resolve_registration_parameters
        if _plan_backend(identity) != 'opencv-perspective-v1':
            raise ValueError('Perspective plan backend differs from cache request')
        steps = alignment_steps(request.get('alignment_steps', ()))
        parameters = resolve_registration_parameters(steps, request.get('registration_parameters'))
        if (steps != tuple(stage.method for stage in plan.stages)
                or parameters != json.loads(plan.parameters)
                or int(request.get('downscale_width') or 1024) != plan.downscale_width):
            raise ValueError('Perspective plan parameters differ from cache request')
        return
    if _plan_backend(identity) != _OPENFOCUS_PLAN_BACKEND:
        raise ValueError('OpenFocus plan backend differs from cache request')
    parameters, req_roi = request.get('effective_params', {}), request.get('alignment_roi')
    req_roi_tuple = tuple(int(v) for v in req_roi) if req_roi is not None else None
    if (any(k in parameters and cast(parameters[k]) != getattr(plan, attr)
            for k, cast, attr in _PLAN_PARAM_CHECKS)
            or req_roi_tuple != plan.alignment_roi):
        raise ValueError('Alignment plan parameters differ from the cache request')


def load_alignment_plan(folder, filenames, sources, *, identity=None, should_cancel=None, with_dispatch=False):
    """Read a matching transform plan, with original dispatch when requested."""
    from core.openfocus_alignment import AlignmentPlan

    def load_plan(_directory, manifest):
        if manifest['backend'] != _plan_backend(identity):
            return None
        if manifest['backend'] == 'opencv-perspective-v1':
            from core.registration import PerspectiveAlignmentPlan
            plan = PerspectiveAlignmentPlan.from_dict(manifest['plan'])
        else:
            plan = AlignmentPlan.from_dict(manifest['plan'])
        if _plan_sha256(plan) != manifest['sha256']:
            return None
        _validate_plan_request(plan, identity)
        plan.validate_sources(sources, should_cancel=should_cancel)
        return plan

    try:
        return _load_entry(
            folder, should_cancel, with_dispatch,
            lambda: _plan_signature(folder, filenames, sources, identity),
            PLAN_CACHE_VERSION, len(sources), load_plan,
            subdirs=('plans',), max_meta_bytes=max(65536, len(sources) * 32768),
        )
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None


def save_alignment_plan(folder, filenames, plan, sources, *, identity=None, should_cancel=None,
                        max_cache_bytes=DEFAULT_CACHE_BYTES, registration_dispatch=()):
    """Publish an atomic, checksummed metadata generation after source validation."""
    try:
        def build(_staging, sig):
            _validate_plan_request(plan, identity)
            plan.validate_sources(sources, should_cancel=should_cancel)
            manifest = {'version': PLAN_CACHE_VERSION, 'signature': sig,
                        'backend': _plan_backend(identity), 'count': len(sources),
                        'plan': plan.to_dict(), 'sha256': _plan_sha256(plan)}
            return manifest, 0, None, None, lambda: (plan.validate_sources(sources, should_cancel=should_cancel) or True)

        _save_entry(
            folder, should_cancel, max_cache_bytes,
            lambda: _plan_signature(folder, filenames, sources, identity),
            build, 'plan', subdirs=('plans',), allow_nan=False,
            registration_dispatch=registration_dispatch,
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError):
        pass
