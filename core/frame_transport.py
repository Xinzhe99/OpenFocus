"""Transfer lazy sources and mapped pixels without pickling image buffers."""
from dataclasses import fields, is_dataclass
from functools import partial
from importlib import import_module
from multiprocessing.shared_memory import SharedMemory
import os
import sys
from types import FunctionType

import numpy as np

from core import frame_storage as storage
from core.source_frames import PreviewPixels


# Use shared memory for larger arrays, with a cap across one transfer and
# room for the receiver's copy.
_SHM_MIN_BYTES = 256 * 1024
_SHM_MAX_BYTES = 512 * 1024 * 1024


def estimate_request_spill(frames):
    """Return unavoidable and potential scratch bytes for unmapped source arrays."""
    seen = set()
    total = shareable = 0
    for frame in frames:
        if not isinstance(frame, np.ndarray) or id(frame) in seen:
            continue
        seen.add(id(frame))
        if storage.describe_frame(frame) is not None:
            continue
        size = frame.nbytes
        total += size
        if _SHM_MIN_BYTES <= size <= _SHM_MAX_BYTES and not frame.dtype.hasobject:
            shareable += size
    # RAM or platform shared-memory availability can send every array to disk.
    return total - min(shareable, _SHM_MAX_BYTES), total


def _try_shm_encode(array: np.ndarray, *, existing_bytes: int = 0, on_shared_memory=None):
    """Copy an unmapped array into a POSIX/Windows SharedMemory block when RAM permits.

    Enforces cumulative SharedMemory bounds across all buffers held by one encoder
    so multi-array transfers spill cleanly to disk instead of exhausting RAM.
    Returns ``(SharedMemory, metadata)`` on success, or ``None`` to fall back to
    disk-backed ``store_frame(..., prefer_ram=False)``.
    """
    nbytes = int(array.nbytes)
    total_bytes = int(existing_bytes) + nbytes
    if nbytes < _SHM_MIN_BYTES or total_bytes > _SHM_MAX_BYTES or array.dtype.hasobject:
        return None
    try:
        from core import resource_policy as policy
        snapshot = policy.probe_memory()
        if not snapshot.ram_known:
            return None
        ceiling = policy.ram_ceiling(snapshot)
        if ceiling < total_bytes * 2:
            return None
    except Exception:
        return None
    shm = None
    try:
        shm = SharedMemory(create=True, size=nbytes)
        if on_shared_memory is not None and os.name != 'nt':
            on_shared_memory(shm.name)
        if sys.platform.startswith('linux'):
            # ftruncate alone leaves /dev/shm pages unallocated. Reserve them
            # before touching the mapping so a full tmpfs falls back to disk.
            os.posix_fallocate(shm._fd, 0, nbytes)
        dst = np.ndarray(array.shape, dtype=array.dtype, buffer=shm.buf)
        try:
            np.copyto(dst, array)
        finally:
            del dst
        return shm, (shm.name, array.shape, array.dtype)
    except Exception:
        if shm is not None:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        return None


def discard_shared_memory(name):
    """Remove a POSIX result segment if its child exited before releasing it."""
    try:
        shm = SharedMemory(name=name)
    except FileNotFoundError:
        return
    try:
        shm.unlink()
    finally:
        shm.close()


def _shm_decode(data) -> np.ndarray:
    """Attach to a SharedMemory segment, copy into an owned ndarray, and release immediately."""
    name, shape, dtype = data
    shm = SharedMemory(name=name)
    try:
        if os.name != 'nt':
            # Once attached, this transfer has no further readers.
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
        view = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        try:
            result = view.copy()
            result.flags.writeable = False
        finally:
            del view
        return result
    finally:
        try:
            shm.close()
        except Exception:
            pass


_SOURCE_REQUEST_KIND = 'render_source_request'
LEGACY_SOURCE_REQUEST_ERROR = f'Unknown render transfer type: {_SOURCE_REQUEST_KIND}'


def wrap_source_request(payload, revision):
    # An older worker sees an unknown kind and rejects it before visiting any frames.
    return ('value', 0, _SOURCE_REQUEST_KIND, (revision, payload))


def unwrap_source_request(request, revision):
    if (revision is not None and isinstance(request, tuple) and len(request) == 4
            and request[:3] == ('value', 0, _SOURCE_REQUEST_KIND)):
        sender_revision, payload = request[3]
        if sender_revision == revision:
            return payload
    return None


def _locate(module, name):
    value = import_module(module)
    for part in name.split('.'):
        value = getattr(value, part)
    return value


def _reference(value):
    if '<locals>' in value.__qualname__ or '<lambda>' in value.__qualname__:
        raise TypeError(f'Cannot transfer local render callable: {value.__qualname__}')
    return value.__module__, value.__qualname__


class FrameEncoder:
    """Keep transfer buffers alive until the receiver has opened them."""

    def __init__(self, should_cancel=None, *, allow_shared_memory=True, on_shared_memory=None):
        self.should_cancel = should_cancel
        self._allow_shared_memory = allow_shared_memory
        self._on_shared_memory = on_shared_memory
        self.paths = set()
        self._memo = {}
        self._keep = []
        self._shm_handles = []
        self._shm_bytes = 0

    def close(self, *, unlink=False):
        """Release any SharedMemory handles created by this encoder."""
        handles = self._shm_handles
        self._shm_handles = []
        self._shm_bytes = 0
        for shm in handles:
            try:
                shm.close()
            except Exception:
                pass
            if unlink and os.name != 'nt':
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
                except Exception:
                    pass

    def __del__(self):
        self.close(unlink=True)

    @property
    def owned_paths(self):
        return {path for path in self.paths if storage.owns_temp_file(path)}

    def _field(self, name, value):
        if callable(value):
            if name in ('should_cancel', 'cancel_callback'):
                return ('cancel',)
            if name == 'is_current':
                return ('current',)
        return self.encode(value)

    def encode(self, value):
        if self.should_cancel is not None and self.should_cancel():
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()
        if value is None or isinstance(value, (str, bytes, bool, int, float, complex)):
            return value
        if isinstance(value, np.generic):
            return value.item()
        identity = id(value)
        if identity in self._memo:
            return ('ref', self._memo[identity])
        index = len(self._memo)
        self._memo[identity] = index
        self._keep.append(value)
        if isinstance(value, np.ndarray) and value.size == 0:
            # A zero-byte file cannot be mapped; an empty array has no pixels to share.
            kind, data = 'empty', (value.dtype.str, value.shape)
        elif isinstance(value, np.ndarray):
            description = storage.describe_frame(value)
            if description is None:
                shm_encoded = None
                if self._allow_shared_memory:
                    shm_encoded = _try_shm_encode(
                        value, existing_bytes=self._shm_bytes,
                        on_shared_memory=self._on_shared_memory,
                    )
                if shm_encoded is not None:
                    shm, shm_data = shm_encoded
                    self._shm_handles.append(shm)
                    self._shm_bytes += int(value.nbytes)
                    kind, data = 'shm', shm_data
                    return ('value', index, kind, data)
                mapped = storage.store_frame(value, prefer_ram=False)
                self._keep.append(mapped)
                description = storage.describe_frame(mapped)
            self.paths.add(description['path'])
            kind, data = 'frame', description
        elif isinstance(value, PreviewPixels):
            self.paths.add(value.path)
            kind, data = 'preview', (value.path, value.shape, value.dtype.str)
        elif isinstance(value, np.dtype):
            kind, data = 'dtype', value.str
        elif isinstance(value, partial):
            kind, data = 'partial', (
                self.encode(value.func), self.encode(value.args),
                [(key, self._field(key, item)) for key, item in (value.keywords or {}).items()])
        elif isinstance(value, FunctionType):
            kind, data = 'function', _reference(value)
        elif is_dataclass(value) and not isinstance(value, type):
            kind, data = 'record', (
                _reference(type(value)),
                [(field.name, self._field(field.name, getattr(value, field.name)))
                 for field in fields(value) if field.init])
        elif isinstance(value, dict):
            kind, data = 'dict', [(self.encode(key), self._field(key, item))
                                  for key, item in value.items()]
        elif isinstance(value, (list, tuple)):
            kind, data = ('tuple' if isinstance(value, tuple) else 'list'), [
                self.encode(item) for item in value]
        else:
            from PyQt6.QtCore import QRect, QRectF
            if isinstance(value, (QRect, QRectF)):
                kind = 'rect' if isinstance(value, QRect) else 'rectf'
                data = (value.x(), value.y(), value.width(), value.height())
            else:
                raise TypeError(f'Cannot transfer render value: {type(value).__qualname__}')
        return ('value', index, kind, data)


class FrameDecoder:
    """Adopt only sender-owned files; borrow original source and cache mappings."""

    def __init__(self, *, owned_paths=(), owned_directories=(), should_cancel=None):
        self.owned_paths = set(owned_paths)
        self.owned_directories = set(owned_directories)
        self.adopted_paths = set()
        self.should_cancel = should_cancel
        self._memo = {}

    def _owns(self, path):
        if path in self.owned_paths:
            self.adopted_paths.add(path)
            return True
        return storage.owns_temp_file(path)

    def _directory(self, path):
        import os
        directory = os.path.dirname(path)
        return directory if directory in self.owned_directories else None

    def decode(self, value):
        if not isinstance(value, tuple):
            return value
        tag = value[0]
        if tag == 'cancel':
            return self.should_cancel
        if tag == 'current':
            return lambda: self.should_cancel is None or not self.should_cancel()
        if tag == 'ref':
            return self._memo[value[1]]
        _, index, kind, data = value
        if kind == 'frame':
            description = dict(data, cleanup_directory=self._directory(data['path']))
            result = storage.open_frame(description, owned=self._owns(data['path']))
        elif kind == 'shm':
            if self.should_cancel is not None and self.should_cancel():
                from core.registration import RegistrationCancelled
                raise RegistrationCancelled()
            result = _shm_decode(data)
        elif kind == 'preview':
            path, shape, dtype = data
            result = PreviewPixels.__new__(PreviewPixels)
            result.path, result.shape, result.dtype = path, tuple(shape), np.dtype(dtype)
            if self._owns(path):
                storage.track_temp_file(result, path, cleanup_directory=self._directory(path))
        elif kind == 'empty':
            dtype, shape = data
            result = np.empty(tuple(shape), np.dtype(dtype))
        elif kind == 'dtype':
            result = np.dtype(data)
        elif kind == 'partial':
            function, args, kwargs = data
            result = partial(self.decode(function), *self.decode(args),
                             **{key: self.decode(item) for key, item in kwargs})
        elif kind == 'function':
            result = _locate(*data)
        elif kind == 'record':
            reference, values = data
            result = _locate(*reference)(**{key: self.decode(item) for key, item in values})
        elif kind == 'dict':
            result = {}
            self._memo[index] = result
            result.update((self.decode(key), self.decode(item)) for key, item in data)
        elif kind in ('list', 'tuple'):
            result = []
            self._memo[index] = result
            result.extend(self.decode(item) for item in data)
            if kind == 'tuple':
                result = tuple(result)
        elif kind in ('rect', 'rectf'):
            from PyQt6.QtCore import QRect, QRectF
            result = (QRect if kind == 'rect' else QRectF)(*data)
        else:
            raise ValueError(f'Unknown render transfer type: {kind}')
        self._memo[index] = result
        return result
