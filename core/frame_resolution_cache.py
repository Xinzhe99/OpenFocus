"""Job-scoped disk reuse for decoded and processed frames."""
from __future__ import annotations

import contextlib
import os
import threading
import time
import weakref
from collections import OrderedDict

import numpy as np

from utils.logging_setup import get_logger
from utils.performance_profile import current as _profile

logger = get_logger(__name__)
RETAINED_FRAME_LIMIT_BYTES = 2 * 1024 ** 3
NATIVE_PREPARED_FRAME_LIMIT_BYTES = 16 * 1024 ** 3
RESIDENT_FLOOR_BYTES = 512 * 1024 ** 2
CROP_RESIDENT_LIMIT = 256 * 1024 ** 2

def _retained_frame_limit() -> int:
    """R4: the 2 GiB retention ceiling adapted to the machine/job RAM budget."""
    from core.resource_policy import probe_memory, ram_budget
    return min(RETAINED_FRAME_LIMIT_BYTES, max(256 * 1024 ** 2, ram_budget(probe_memory()) // 4))

def _default_resident_bytes(budget, max_bytes):
    """Bounded working set for resolved entries.

    A stack that fits the retention ceiling keeps every entry resident. A larger
    lazy stack instead caps the live mapping count at half the RAM budget (never
    below 512 MiB), because thousands of open scratch mappings -- tile crops
    above all -- pin hundreds of megabytes of Windows working set that no later
    tile ever reads again.
    """
    if budget <= _retained_frame_limit():
        return max_bytes
    from core.resource_policy import probe_memory, ram_budget
    return min(max_bytes, max(RESIDENT_FLOOR_BYTES, ram_budget(probe_memory()) // 2))

_active = []
_active_lock = threading.RLock()
_published_retained = weakref.WeakKeyDictionary()
_published_lock = threading.Lock()

def current():
    """Return the innermost active scope object, or None outside a render."""
    with _active_lock:
        return _active[-1] if _active else None

def within_retention_limit(frames, limit_bytes=None):
    """Whether a stack is small enough for retain_aligned_frames to keep."""
    limit = _retained_frame_limit() if limit_bytes is None else limit_bytes
    return sum(frame.nbytes for frame in frames) <= limit

def retain_aligned_frames(frames, should_cancel=None, *, limit_bytes=None, as_fused=False):
    """Keep existing mapped alignment results for a bounded stack; ``as_fused`` also those of photos that the GPU developed."""
    from core.frame_storage import is_mapped_frame
    from core.source_frames import ProcessedFrame, RetainedFrame, without_retained_pixels

    if not within_retention_limit(frames, limit_bytes) or (scope := current()) is None or not getattr(scope, 'enabled', True):
        return frames
    retained, count = [], 0
    for frame in frames:
        if isinstance(frame, RetainedFrame) or not isinstance(frame, ProcessedFrame) or not _source_paths([frame]):
            retained.append(frame)
            continue
        try:
            pixels = scope.get(frame, should_cancel=should_cancel, as_fused=as_fused)
        except OSError as exc:
            logger.info('aligned frame not retained: %s', exc)
            pixels = None
        if pixels is None or not is_mapped_frame(pixels):
            retained.append(frame)
            continue
        retained.append(RetainedFrame(
            source=without_retained_pixels(frame), processor=None, shape=frame.shape,
            dtype=frame.dtype, should_cancel=should_cancel, scratch_bytes=0, pixels=pixels))
        count += 1
    logger.info('retained aligned frames=%d/%d', count, len(frames))
    return retained

def publish_retained_frames(frames, holders=None):
    """Publish the descriptors and return the frames the window should retain."""
    from core.frame_storage import describe_frame
    from core.source_frames import RetainedFrame, without_retained_pixels

    if holders is None or len(holders) != len(frames):
        holders = frames
    retained = frames
    with _published_lock:
        for index, (frame, holder) in enumerate(zip(frames, holders)):
            if not isinstance(frame, RetainedFrame):
                continue
            if holder is not frame:
                described = describe_frame(frame.pixels) if isinstance(holder, RetainedFrame) else None
                if described is not None and described == describe_frame(holder.pixels):
                    if retained is frames:
                        retained = list(frames)
                    retained[index] = holder
                else:
                    holder = frame
            _published_retained[without_retained_pixels(frame)] = weakref.ref(holder)
    return retained

def borrow_retained_frame(frame):
    """The live RetainedFrame published for ``frame``'s descriptor, else ``frame``."""
    try:
        with _published_lock:
            ref = _published_retained.get(frame)
    except TypeError:
        return frame
    retained = None if ref is None else ref()
    if retained is None or retained.shape != getattr(frame, 'shape', None) or retained.dtype != getattr(frame, 'dtype', None):
        return frame
    return retained

@contextlib.contextmanager
def capture_background_frames(frames, should_cancel=None):
    """Yield a list populated at exit with the pre-exposure samples fusion visited."""
    from core.source_frames import PreparedFrame, ProcessedFrame, RetainedFrame, observe_resolved_frames

    scope = current()
    if not isinstance(scope, ScopedCache) or not within_retention_limit(frames, NATIVE_PREPARED_FRAME_LIMIT_BYTES):
        yield frames
        return
    targets = {id(f) for f in frames if isinstance(f, ProcessedFrame)
               and not isinstance(f, (PreparedFrame, RetainedFrame)) and _source_paths([f])}
    if not targets:
        yield frames
        return
    result = list(frames)
    with observe_resolved_frames(lambda f, px: scope.put(f, px, should_cancel=should_cancel, retain=True) if id(f) in targets else None):
        yield result
    result[:] = retain_aligned_frames(frames, should_cancel, limit_bytes=NATIVE_PREPARED_FRAME_LIMIT_BYTES, as_fused=True)

@contextlib.contextmanager
def active(scope):
    with _active_lock:
        _active.append(scope)
    try:
        yield scope
    finally:
        with _active_lock:
            if _active and _active[-1] is scope:
                _active.pop()
            else:
                try:
                    _active.remove(scope)
                except ValueError:
                    pass

def _scope_dispatch(attr, fallback, *args):
    fn = getattr(current(), attr, None)
    return fallback() if fn is None else fn(*args)

def pixel_digest(image, compute):
    """Return ``compute()``, hashing a retained cached copy at most once per render."""
    return _scope_dispatch('pixel_digest', compute, image, compute)

def _validated_direct_tiff(frame):
    from core.source_frames import is_direct_rgb_tiff
    if not is_direct_rgb_tiff(frame):
        return None
    frame.validate_source()
    return frame

def source_digest(frame, compute):
    """Return ``compute()`` for a direct-mapped source, remembered once per render scope."""
    return _scope_dispatch('source_digest', compute, frame, compute)

def get_source_digest(frame):
    """Return a remembered direct-mapped source digest after validating source identity."""
    return _scope_dispatch('get_source_digest', lambda: None, frame)

def file_digest(frame, compute):
    """Return ``compute()``, a file source's content digest, remembered once per render scope."""
    return _scope_dispatch('file_digest', compute, frame, compute)

def _buffer_identity(image):
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    return (image.__array_interface__['data'][0], image.shape, image.strides, image.dtype.str)

def _source_paths(frames):
    paths, seen, stack = [], set(), list(frames)
    while stack:
        if (frame := stack.pop()) is None or id(frame) in seen:
            continue
        seen.add(id(frame))
        if (source := getattr(frame, 'source', None)) is not None and not isinstance(source, np.ndarray):
            stack.append(source)
        elif isinstance(path := getattr(frame, 'path', None), str) and path:
            paths.append(path)
    return paths

def _lazy_frame_stats(frames):
    total, biggest, seen, stack = 0, 0, set(), list(frames)
    while stack:
        frame = stack.pop()
        if frame is None or isinstance(frame, np.ndarray) or id(frame) in seen:
            continue
        seen.add(id(frame))
        nbytes = int(getattr(frame, 'nbytes', 0) or 0)
        total += nbytes
        biggest = max(biggest, nbytes)
        if (source := getattr(frame, 'source', None)) is not None:
            stack.append(source)
    return total, biggest

def mandatory_staging_bytes(frames, *, alignment_steps=0, exposure_match=False, deferred=False):
    """Conservative disk reserve the pipeline itself may need while caching."""
    from core.frame_storage import estimate_fusion_space, estimate_registration_space

    if not (frames := list(frames)):
        return 0
    envelope = max(4 * max((int(getattr(f, 'nbytes', 0) or 0) for f in frames), default=0), 64 * 1024 ** 2)
    if deferred:
        return envelope
    return (int(estimate_registration_space(frames, int(alignment_steps or 0)))
            + int(estimate_fusion_space(frames, exposure_match)) + envelope)

def _validate_source(frame):
    from core.source_frames import validate_frame_source
    validate_frame_source(frame)

def planned_cache_bytes(frames, *, reuse_only=False):
    """What a render's cache asks for when planned: ``(bytes, source paths)``."""
    if reuse_only:
        return 0, _source_paths(frames)
    frames = list(frames)
    need, biggest = _lazy_frame_stats(frames)
    return (need + max(64 * 1024 * 1024, biggest) if need else 0), _source_paths(frames)

def entry_kind(frame):
    """Classify a cache key for performance counters (never for admission)."""
    from functools import partial
    from core.source_frames import ProcessedFrame, SourceFrame, _crop_pixels
    if isinstance(frame, tuple) and frame[0] == 'gpu':
        frame = frame[1]
    if isinstance(frame, SourceFrame):
        return 'source'
    if isinstance(frame, ProcessedFrame):
        proc = frame.processor
        return 'crop' if isinstance(proc, partial) and proc.func is _crop_pixels else 'processed'
    return 'other'

def _check_cancel(owner_cancel, call_cancel=None):
    if (owner_cancel is not None and owner_cancel()) or (call_cancel is not None and call_cancel()):
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()

def _readonly_view(image):
    view = image.view()
    view.setflags(write=False)
    return view

class ResolutionCache:
    """Disk-backed resolution results for one job; never raises into callers."""

    def __init__(self, budget_bytes, *, max_bytes=None, mandatory_bytes=0,
                 floor_bytes=0, directory=None, should_cancel=None, resident_bytes=None):
        self.budget = max(0, int(budget_bytes))
        self.max_bytes = max(self.budget, int(max_bytes if max_bytes is not None else budget_bytes))
        self.mandatory, self.floor = max(0, int(mandatory_bytes or 0)), max(0, int(floor_bytes or 0))
        self.directory, self.should_cancel = directory, should_cancel
        self.max_resident_bytes = (max(0, int(resident_bytes)) if resident_bytes is not None
                                   else _default_resident_bytes(self.budget, self.max_bytes))
        self._entries, self._digests, self._used = OrderedDict(), {}, 0
        self._degraded = self._closed = False
        self._lock = threading.RLock()

    @property
    def closed(self): return self._closed
    @property
    def degraded(self): return self._degraded

    def pixel_digest(self, image, compute):
        """Digest of ``image``; computed once for a whole stored entry."""
        identity = _buffer_identity(image)
        with self._lock:
            stored = identity in self._digests
            digest = self._digests[identity] if stored else None
        if digest is not None:
            return digest
        digest = compute()
        if stored:
            with self._lock:
                if identity in self._digests:
                    self._digests[identity] = digest
        return digest

    def _check_cancel(self, should_cancel=None):
        _check_cancel(self.should_cancel, should_cancel)

    def get(self, frame, *, should_cancel=None, keys=None):
        """Return a read-only view of the pixels cached for ``frame``, under the first of ``keys`` found, or None."""
        self._check_cancel(should_cancel)
        if self._closed or (self._degraded and not self._entries) or isinstance(frame, np.ndarray):
            return None
        with self._lock:
            self._check_cancel(should_cancel)
            image = None
            for key in keys or (frame,):
                if key in self._entries:
                    self._entries.move_to_end(key)
                    image = self._entries[key]
                    break
        if (profile := _profile()).enabled:
            profile.cache_event(entry_kind(frame), 'miss' if image is None else 'hit')
        if image is None:
            return None
        _validate_source(frame)
        self._check_cancel(should_cancel)
        view = _readonly_view(image)
        self._check_cancel(should_cancel)
        return view

    def _admit(self, size):
        if self._used + size > self.max_bytes:
            return False
        if self.directory:
            from core.frame_storage import require_disk_space, storage_directory
            if os.path.normcase(os.path.abspath(storage_directory())) != os.path.normcase(os.path.abspath(self.directory)):
                return False
            require_disk_space(size + self.mandatory + self.floor, self.directory)
        return True

    def _evict_for(self, size, profile):
        """Drop least-recently-used entries until ``size`` fits the resident working set."""
        if self.max_resident_bytes >= self.max_bytes or self._used + size <= self.max_resident_bytes:
            return
        evicted = 0
        while self._entries and self._used + size > self.max_resident_bytes:
            key, stored = self._entries.popitem(last=False)
            self._used -= int(stored.nbytes)
            if (identity := _buffer_identity(stored)) is not None:
                self._digests.pop(identity, None)
            if profile.enabled:
                profile.cache_event(entry_kind(key), 'evict', int(stored.nbytes))
            evicted += 1
        # Dropping the last reference closes the mapping and releases its file,
        # so both scratch disk and the Windows working set shrink immediately.
        if profile.enabled:
            profile.cache_state(retained_bytes=self._used)
        logger.info('frame resolution cache evicted %d entries: used=%d resident=%d max=%d',
                    evicted, self._used, self.max_resident_bytes, self.max_bytes)

    def _degrade(self, profile, msg, *args):
        self._degraded = True
        profile.cache_state(degraded=True)
        logger.info('frame resolution cache degraded: ' + msg, *args)
        return None

    def put(self, frame, image, *, should_cancel=None, key=None):
        """Store one resolved frame, under ``key`` if given; returns a read-only view or None on failure."""
        key = frame if key is None else key
        self._check_cancel(should_cancel)
        if self._closed or self._degraded or image is None or isinstance(frame, np.ndarray):
            return None
        size, profile = int(image.nbytes), _profile()
        started = time.perf_counter_ns() if profile.enabled else 0
        with self._lock:
            self._check_cancel(should_cancel)
            if key in self._entries:
                stored = self._entries[key]
                self._entries.move_to_end(key)
            else:
                try:
                    if entry_kind(frame) == 'crop' and self._used > CROP_RESIDENT_LIMIT:
                        # A tile crop is visited during its own tile and never by
                        # a neighboring tile; retaining it would pile thousands of
                        # single-use mappings into the working set.
                        return None
                    self._evict_for(size, profile)
                    if not self._admit(size):
                        return self._degrade(profile, 'used=%d need=%d max=%d', self._used, size, self.max_bytes)
                    from core import frame_storage
                    stored = frame_storage.store_frame(image, prefer_ram=False)
                except OSError as exc:
                    return self._degrade(profile, '%s', exc)
                try:
                    self._check_cancel(should_cancel)
                except BaseException:
                    del stored
                    raise
                self._entries[key] = stored
                if (identity := _buffer_identity(stored)) is not None:
                    self._digests[identity] = None
                self._used += size
                if profile.enabled:
                    profile.cache_event(entry_kind(frame), 'put', size, time.perf_counter_ns() - started)
                    profile.cache_state(retained_bytes=self._used)
                if self._used > self.budget:
                    self.budget = self._used
                    logger.info('frame resolution cache grew: used=%d max=%d', self._used, self.max_bytes)
        self._check_cancel(should_cancel)
        view = _readonly_view(stored)
        self._check_cancel(should_cancel)
        return view

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            logger.debug('frame resolution cache closed entries=%d used=%d max=%d degraded=%s',
                         len(self._entries), self._used, self.max_bytes, self._degraded)
            self._entries.clear()
            self._digests.clear()
            self._used = 0

class ScopedCache:
    """Lazily planned cache owned by one render scope."""

    def __init__(self, frames, *, mandatory_bytes=0, should_cancel=None):
        self._frames, self._mandatory, self._should_cancel = list(frames), max(0, int(mandatory_bytes or 0)), should_cancel
        self._cache = None
        self._attempted = self.read_only = self._closed = False
        self._source_digests, self._file_digests, self._lock = {}, {}, threading.RLock()
        self._raw_sessions = None
        self.develop_on_gpu = False     # during a fusion that may (core/raw_gpu_develop.py)
        self.developed_photos = None    # what that fusion keeps of them

    @property
    def enabled(self): return self._cache is not None
    @property
    def closed(self): return self._closed
    @property
    def degraded(self):
        return bool((cache := self._cache) is not None and cache.degraded)

    def _plan(self):
        if self._attempted:
            return self._cache
        from core.frame_storage import _space, capture_scratch, require_disk_space
        if (state := capture_scratch()) is None or (directory := state.directory) is None:
            return None
        with self._lock:
            if self._attempted:
                return self._cache
            self._attempted = True
            if self._closed or (need := (stats := _lazy_frame_stats(self._frames))[0]) <= 0:
                return None
            try:
                floor = max(64 * 1024 * 1024, stats[1])
                require_disk_space(need + self._mandatory + floor, directory)
                max_budget = max(need, _space(directory)[2] - self._mandatory - floor)
                self._cache = ResolutionCache(need, max_bytes=max_budget, mandatory_bytes=self._mandatory,
                                              floor_bytes=floor, directory=directory, should_cancel=self._should_cancel)
                logger.info('frame resolution cache enabled bytes=%d max=%d mandatory=%d dir=%s',
                            need, max_budget, self._mandatory, directory)
            except OSError as exc:
                logger.info('frame resolution cache disabled: need=%d mandatory=%d reason=%s',
                            need, self._mandatory, exc)
                self._cache = None
            return self._cache

    @contextlib.contextmanager
    def reuse_only(self):
        """Borrow existing snapshots without retaining more frames."""
        previous, self.read_only = self.read_only, True
        try:
            yield
        finally:
            self.read_only = previous

    def _check_cancel(self, should_cancel=None):
        _check_cancel(self._should_cancel, should_cancel)

    def get(self, frame, *, should_cancel=None, as_fused=False):
        self._check_cancel(should_cancel)
        if isinstance(frame, np.ndarray):
            return None
        cache = self._cache if self.read_only else self._plan()
        self._check_cancel(should_cancel)
        if cache is None:
            return None
        gpu = self._gpu_key(frame, as_fused)        # exact pixels are as good for a fusion that takes either
        return cache.get(frame, should_cancel=should_cancel, keys=(gpu, frame) if gpu else None)

    def put(self, frame, image, *, should_cancel=None, retain=False):
        self._check_cancel(should_cancel)
        if isinstance(frame, np.ndarray) or (self.read_only and not retain):
            return None
        cache = self._plan()
        self._check_cancel(should_cancel)
        return None if cache is None else cache.put(frame, image, should_cancel=should_cancel, key=self._gpu_key(frame))

    def _gpu_key(self, frame, as_fused=False):
        """Key for pixels that come from a RAW photo while the GPU may develop it, which exact alignments must not meet."""
        if not (self.develop_on_gpu or as_fused):
            return None
        from core.image_loader import is_raw_source
        return ('gpu', frame) if any(map(is_raw_source, _source_paths([frame]))) else None

    def pixel_digest(self, image, compute):
        cache = self._cache
        return compute() if cache is None else cache.pixel_digest(image, compute)

    def source_digest(self, frame, compute):
        """Remember one immutable direct-RGB TIFF hash per render scope."""
        if (digest := self.get_source_digest(frame)) is not None:
            return digest
        if self._closed or (key := _validated_direct_tiff(frame)) is None:
            return compute()
        digest = compute()
        frame.validate_source()
        with self._lock:
            if not self._closed:
                self._source_digests[key] = digest
        return digest

    def get_source_digest(self, frame):
        """Return remembered direct-RGB TIFF hash if present after validating file stamp."""
        if self._closed or (key := _validated_direct_tiff(frame)) is None:
            return None
        with self._lock:
            return self._source_digests.get(key)

    def file_digest(self, frame, compute):
        """Remember one content digest of an unmodified file source per render scope."""
        from core.source_frames import _file_generation_at

        if self._closed:
            return compute()
        key, generation = (frame.path, frame.page, frame.fingerprint), _file_generation_at(frame.path)
        with self._lock:
            remembered = self._file_digests.get(key)
        if generation is not None and remembered is not None and remembered[0] == generation:
            return remembered[1]
        digest = compute()
        frame.validate_source()
        if generation is None or _file_generation_at(frame.path) != generation:
            return digest
        with self._lock:
            if not self._closed:
                self._file_digests[key] = (generation, digest)
        return digest

    def unpacked_raw_sessions(self, create: bool = True):
        """Unpacked RAW sessions this render may reuse, or ``None`` once closed."""
        with self._lock:
            if self._closed:
                return None
            if self._raw_sessions is None and create:
                from core.raw_sessions import UnpackedRawSessions
                self._raw_sessions = UnpackedRawSessions()
            return self._raw_sessions

    def close(self):
        with self._lock:
            self._closed = True
            self._source_digests.clear()
            self._file_digests.clear()
            cache = self._cache
            sessions, self._raw_sessions = self._raw_sessions, None
        if sessions is not None:
            sessions.close()
        if cache is not None:
            cache.close()

@contextlib.contextmanager
def render_scope(frames, *, mandatory_bytes=0, should_cancel=None, reuse_only=False):
    """Bind one lazy resolution scope around a render."""
    from core.frame_storage import scratch_directory

    scope = ScopedCache(() if reuse_only else frames, mandatory_bytes=mandatory_bytes, should_cancel=should_cancel)
    scope.read_only = reuse_only
    with scratch_directory(), active(scope):
        try:
            yield scope
        finally:
            scope.close()


def skip_store_if_unretained(frames, *, force: bool = False):
    """Suppress ResolutionCache writes when forced (GPU passthrough) or stack exceeds retention."""
    if force or not within_retention_limit(frames):
        from core.source_frames import without_storing_resolved_frames
        return without_storing_resolved_frames()
    return contextlib.nullcontext()
