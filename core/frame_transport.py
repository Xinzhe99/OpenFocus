"""Transfer lazy sources and mapped pixels without pickling image buffers."""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from importlib import import_module
from multiprocessing.shared_memory import SharedMemory
import os
import sys
from types import FunctionType

import numpy as np

from core import frame_storage as storage
from core.source_frames import PreviewPixels
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_SHM_MIN_BYTES = 256 * 1024
_SHM_MAX_BYTES = 512 * 1024 * 1024
_SOURCE_REQUEST_KIND = 'render_source_request'
LEGACY_SOURCE_REQUEST_ERROR = f'Unknown render transfer type: {_SOURCE_REQUEST_KIND}'


def _close_shm(shm, *, unlink=False):
    try:
        shm.close()
    except Exception:
        logger.debug('Shared memory close failed', exc_info=True)
    if unlink and os.name != 'nt':
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
        except Exception:
            logger.debug('Shared memory unlink failed', exc_info=True)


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
    return total - min(shareable, _SHM_MAX_BYTES), total


def _try_shm_encode(array: np.ndarray, *, existing_bytes: int = 0, on_shared_memory=None):
    """Copy an unmapped array into SharedMemory when RAM permits, else return None."""
    nbytes = int(array.nbytes)
    total_bytes = int(existing_bytes) + nbytes
    if nbytes < _SHM_MIN_BYTES or total_bytes > _SHM_MAX_BYTES or array.dtype.hasobject:
        return None
    try:
        from core import resource_policy as policy
        snapshot = policy.probe_memory()
        if not snapshot.ram_known or policy.ram_ceiling(snapshot) < total_bytes * 2:
            return None
    except Exception:
        logger.debug('Shared-memory spill probe failed', exc_info=True)
        return None
    shm = None
    try:
        shm = SharedMemory(create=True, size=nbytes)
        if on_shared_memory is not None and os.name != 'nt':
            on_shared_memory(shm.name)
        if sys.platform.startswith('linux'):
            # Reserve /dev/shm blocks before touching the mapping so a full tmpfs falls back to disk.
            os.posix_fallocate(getattr(shm, '_fd'), 0, nbytes)
        dst = np.ndarray(array.shape, dtype=array.dtype, buffer=shm.buf)
        try:
            np.copyto(dst, array)
        finally:
            del dst
        return shm, (shm.name, array.shape, array.dtype)
    except Exception:
        if shm is not None:
            _close_shm(shm, unlink=True)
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
        _close_shm(shm)


def wrap_source_request(payload, revision):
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
        """Release any SharedMemory handles and borrowed array references held by this encoder."""
        self._keep.clear()
        self._memo.clear()
        handles, self._shm_handles, self._shm_bytes = self._shm_handles, [], 0
        for shm in handles:
            _close_shm(shm, unlink=unlink)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close(unlink=True)
        return False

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
        if isinstance(value, np.ndarray):
            description = storage.describe_frame(value)
            if description is None:
                if value.size == 0:
                    return ('value', index, 'empty', (value.dtype, value.shape))
                shm_encoded = (
                    _try_shm_encode(value, existing_bytes=self._shm_bytes,
                                    on_shared_memory=self._on_shared_memory)
                    if self._allow_shared_memory else None
                )
                if shm_encoded is not None:
                    shm, shm_data = shm_encoded
                    self._shm_handles.append(shm)
                    self._shm_bytes += int(value.nbytes)
                    return ('value', index, 'shm', shm_data)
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
                [(f.name, self._field(f.name, getattr(value, f.name))) for f in fields(value) if f.init])
        elif isinstance(value, dict):
            kind, data = 'dict', [(self.encode(key), self._field(key, item)) for key, item in value.items()]
        elif isinstance(value, (list, tuple)):
            kind = 'tuple' if isinstance(value, tuple) else 'list'
            data = [self.encode(item) for item in value]
        elif isinstance(value, (Rect, RectF)):
            kind = 'rect' if isinstance(value, Rect) else 'rectf'
            data = (value.x(), value.y(), value.width(), value.height())
        elif (codec := _match_value_codec(value)) is not None:
            kind, encode_fn = codec
            data = encode_fn(value)
        else:
            raise TypeError(f'Cannot transfer render value: {type(value).__qualname__}')
        return ('value', index, kind, data)


@dataclass(frozen=True)
class Rect:
    """Headless integer rectangle matching Qt QRect's geometry accessors."""

    _x: int
    _y: int
    _width: int
    _height: int

    def x(self) -> int:
        return int(self._x)

    def y(self) -> int:
        return int(self._y)

    def width(self) -> int:
        return int(self._width)

    def height(self) -> int:
        return int(self._height)

    def left(self) -> int:
        return int(self._x)

    def top(self) -> int:
        return int(self._y)

    def right(self) -> int:
        return int(self._x + self._width - 1)

    def bottom(self) -> int:
        return int(self._y + self._height - 1)

    def isEmpty(self) -> bool:
        return self._width <= 0 or self._height <= 0

    def isNull(self) -> bool:
        return self._width == 0 and self._height == 0

    def toRect(self) -> "Rect":
        return self


@dataclass(frozen=True)
class RectF:
    """Headless floating-point rectangle matching Qt QRectF's geometry accessors."""

    _x: float
    _y: float
    _width: float
    _height: float

    def x(self) -> float:
        return float(self._x)

    def y(self) -> float:
        return float(self._y)

    def width(self) -> float:
        return float(self._width)

    def height(self) -> float:
        return float(self._height)

    def left(self) -> float:
        return float(self._x)

    def top(self) -> float:
        return float(self._y)

    def right(self) -> float:
        return float(self._x + self._width)

    def bottom(self) -> float:
        return float(self._y + self._height)

    def isEmpty(self) -> bool:
        return self._width <= 0.0 or self._height <= 0.0

    def isNull(self) -> bool:
        return self._width == 0.0 and self._height == 0.0

    def toRect(self) -> Rect:
        return Rect(round(self._x), round(self._y), round(self._width), round(self._height))


from core._runtime_hooks import (  # noqa: E402
    get_value_codecs as _get_value_codecs,
    match_value_codec as _match_value_codec,
    register_value_codec,  # noqa: F401
)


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
            result = np.empty(shape, dtype=dtype)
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
        elif kind in (codecs := _get_value_codecs()):
            result = codecs[kind][2](data)
        elif kind in ('rect', 'rectf'):
            result = (Rect if kind == 'rect' else RectF)(*data)
        else:
            raise ValueError(f'Unknown render transfer type: {kind}')
        self._memo[index] = result
        return result
