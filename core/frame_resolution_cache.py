"""Job-scoped disk reuse for decoded and processed frames.

A render may resolve the same lazy frame several times (registration, depth pass,
blend pass).  This cache stores the already-resolved pixels once, on disk, and
returns a read-only view for every later consumer.  It is strictly best-effort:

* pixel identity is preserved (the stored copy is the exact `full_resolution()`
  output, never re-encoded);
* writes and lookups never raise into the render; failures degrade to the
  existing repeated-decode behaviour;
* the cache is only created once the job's scratch directory is bound, and only
  when that volume can hold the whole distinct frame working set **and** the
  caller's mandatory staging estimate; otherwise it stays disabled;
* planning happens lazily at the first lookup, so installing the scope never
  changes where the job's own scratch selection would place files.

The active scope is process-scoped (not context-local) so producer threads see
the same store without every call site copying a context.  Renders are
serialized per process (GUI child process / CLI / one batch task).
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
import weakref

import numpy as np

from utils.logging_setup import get_logger
from utils.performance_profile import current as _profile

logger = get_logger(__name__)

RETAINED_FRAME_LIMIT_BYTES = 2 * 1024 ** 3
# One explicitly prepared native stack may outlive the render on scratch disk.
NATIVE_PREPARED_FRAME_LIMIT_BYTES = 16 * 1024 ** 3

_active = []
_active_lock = threading.RLock()


def current():
    """Return the innermost active scope object, or None outside a render."""
    with _active_lock:
        return _active[-1] if _active else None


def within_retention_limit(frames, limit_bytes=None):
    """Whether a stack is small enough for retain_aligned_frames to keep.

    A render may skip storing aligned frames that nothing else reads again
    when this is false: they could never be retained.
    """
    limit = RETAINED_FRAME_LIMIT_BYTES if limit_bytes is None else limit_bytes
    return sum(frame.nbytes for frame in frames) <= limit


def retain_aligned_frames(frames, should_cancel=None, *, limit_bytes=None):
    """Keep existing mapped alignment results for a bounded stack.

    Never decode or copy to populate this optional cache. Large stacks, disabled
    caches and cache misses retain their normal lazy descriptors. Mappings are
    released when the consumer drops its aligned stack and any borrowed views.
    """
    from core.source_frames import ProcessedFrame, RetainedFrame, without_retained_pixels
    from core.frame_storage import is_mapped_frame

    if not within_retention_limit(frames, limit_bytes):
        return frames
    scope = current()
    # An unplanned scope stored nothing; do not plan it just to miss.
    if scope is None or not getattr(scope, 'enabled', True):
        return frames
    retained = []
    count = 0
    for frame in frames:
        if isinstance(frame, RetainedFrame):
            retained.append(frame)
            continue
        # File-backed descriptors can validate their original source on reuse.
        if not isinstance(frame, ProcessedFrame) or not _source_paths([frame]):
            retained.append(frame)
            continue
        try:
            pixels = scope.get(frame, should_cancel=should_cancel)
        except OSError as exc:
            # The fused result is complete; a source changed since fusion only
            # forfeits retention. Later access revalidates the lazy descriptor.
            logger.info('aligned frame not retained: %s', exc)
            pixels = None
        if pixels is None or not is_mapped_frame(pixels):
            retained.append(frame)
            continue
        # The wrapper's provenance keeps the processing chain and the original
        # descriptor, but never an older retained mapping: that would stay
        # alive beside this one without being counted against the limit.
        retained.append(RetainedFrame(source=without_retained_pixels(frame), processor=None,
            shape=frame.shape, dtype=frame.dtype, should_cancel=should_cancel,
            scratch_bytes=0, pixels=pixels))
        count += 1
    logger.info('retained aligned frames=%d/%d', count, len(frames))
    return retained


# Descriptor -> weak reference to the RetainedFrame that holds its pixels.
# Render contexts drop retained pixels so their history never pins a mapping;
# a later reader of the same descriptor (Retouch Auto background) can still
# borrow the pixels while the window keeps that aligned stack alive.
_published_retained = weakref.WeakKeyDictionary()
_published_lock = threading.Lock()


def publish_retained_frames(frames, holders=None):
    """Let later readers of these frames' descriptors borrow their retained pixels.

    ``holders`` (same order) are the RetainedFrames that stay alive for the
    same pixels, e.g. the window's stack when a render reused its alignment and
    returned fresh descriptors. A pair is published only when both read the
    same mapping. Only weak references are kept: publishing never extends a
    mapping's life.
    """
    from core.frame_storage import describe_frame
    from core.source_frames import RetainedFrame, without_retained_pixels

    frames = list(frames)
    holders = frames if holders is None else list(holders)
    if len(holders) != len(frames):
        return
    with _published_lock:
        for frame, holder in zip(frames, holders):
            if not (isinstance(frame, RetainedFrame) and isinstance(holder, RetainedFrame)):
                continue
            if holder is not frame:
                # The same file, offset, shape and strides: the same pixels.
                described = describe_frame(frame.pixels)
                if described is None or described != describe_frame(holder.pixels):
                    continue
            _published_retained[without_retained_pixels(frame)] = weakref.ref(holder)


def borrow_retained_frame(frame):
    """The live RetainedFrame published for ``frame``'s descriptor, else ``frame``.

    The borrowed frame resolves to the same pixels as the descriptor and still
    validates the original source on every access.
    """
    try:
        with _published_lock:
            ref = _published_retained.get(frame)
    except TypeError:          # arrays and other unhashable or non-weakref frames
        return frame
    retained = None if ref is None else ref()
    if (retained is None or retained.shape != getattr(frame, 'shape', None)
            or retained.dtype != getattr(frame, 'dtype', None)):
        return frame
    return retained


@contextlib.contextmanager
def capture_background_frames(frames, should_cancel=None):
    """Yield a list populated at exit with the pre-exposure samples fusion visited.

    Misses keep their lazy descriptors. Capture uses the render cache's disk
    admission and can retain a requested source during a read-only fusion pass.
    """
    from core.source_frames import PreparedFrame, ProcessedFrame, RetainedFrame, observe_resolved_frames

    scope = current()
    if not isinstance(scope, ScopedCache) or not within_retention_limit(
            frames, NATIVE_PREPARED_FRAME_LIMIT_BYTES):
        yield frames
        return
    targets = {id(frame) for frame in frames if isinstance(frame, ProcessedFrame)
               and not isinstance(frame, (PreparedFrame, RetainedFrame)) and _source_paths([frame])}
    if not targets:
        yield frames
        return

    def capture(frame, pixels):
        if id(frame) in targets:
            scope.put(frame, pixels, should_cancel=should_cancel, retain=True)

    result = list(frames)
    with observe_resolved_frames(capture):
        yield result
    result[:] = retain_aligned_frames(frames, should_cancel, limit_bytes=NATIVE_PREPARED_FRAME_LIMIT_BYTES)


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


def pixel_digest(image, compute):
    """Return ``compute()``, the digest of ``image``, hashing a cached copy once.

    Pixels the active scope stored and still retains are immutable for the
    render, so their digest is remembered. Any other array is hashed each time.
    """
    scope = current()
    remembered = getattr(scope, 'pixel_digest', None)
    return compute() if remembered is None else remembered(image, compute)


def _validated_direct_tiff(frame):
    from core.source_frames import is_direct_rgb_tiff

    if not is_direct_rgb_tiff(frame):
        return None
    frame.validate_source()
    return frame


def source_digest(frame, compute):
    """Return ``compute()`` for a direct-mapped source, remembered once per render scope."""
    scope = current()
    remembered = getattr(scope, 'source_digest', None)
    return compute() if remembered is None else remembered(frame, compute)


def get_source_digest(frame):
    """Return a remembered direct-mapped source digest after validating source identity."""
    scope = current()
    lookup = getattr(scope, 'get_source_digest', None)
    return None if lookup is None else lookup(frame)


def file_digest(frame, compute):
    """Return ``compute()``, a file source's content digest, remembered once per render scope.

    Outside a scope the file is hashed every time.
    """
    scope = current()
    remembered = getattr(scope, 'file_digest', None)
    return compute() if remembered is None else remembered(frame, compute)


def _buffer_identity(image):
    """The memory and layout an array reads, or None for a non-array or empty one."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None
    return (image.__array_interface__['data'][0], image.shape, image.strides,
            image.dtype.str)


def _source_paths(frames):
    paths = []
    seen = set()
    stack = list(frames)
    while stack:
        frame = stack.pop()
        if frame is None or id(frame) in seen:
            continue
        seen.add(id(frame))
        source = getattr(frame, 'source', None)
        if source is not None and not isinstance(source, np.ndarray):
            stack.append(source)
            continue
        path = getattr(frame, 'path', None)
        if isinstance(path, str) and path:
            paths.append(path)
    return paths


def _frame_need(frames):
    """Sum the bytes of every distinct lazy frame and its lazy sources."""
    total = 0
    seen = set()
    stack = list(frames)
    while stack:
        frame = stack.pop()
        if frame is None or isinstance(frame, np.ndarray):
            continue
        identity = id(frame)
        if identity in seen:
            continue
        seen.add(identity)
        total += int(getattr(frame, 'nbytes', 0) or 0)
        source = getattr(frame, 'source', None)
        if source is not None:
            stack.append(source)
    return total


def mandatory_staging_bytes(frames, *, alignment_steps=0, exposure_match=False, deferred=False):
    """Conservative disk reserve the pipeline itself may need while caching.

    Uses the pipeline's own estimators plus four per-frame resolution envelopes
    (the bound ``select_frame_scratch`` already asks for). Deferred warps and
    streaming fusion do not stage full registration or float32 stacks on disk;
    their per-frame envelope still covers bounded depth/output mappings.
    """
    from core.frame_storage import estimate_fusion_space, estimate_registration_space

    frames = list(frames)
    if not frames:
        return 0
    peak = 0
    for frame in frames:
        peak = max(peak, int(getattr(frame, 'nbytes', 0) or 0))
    if deferred:
        return max(4 * peak, 64 * 1024 ** 2)
    fusion = int(estimate_fusion_space(frames, exposure_match))
    registration = int(estimate_registration_space(frames, int(alignment_steps or 0)))
    # Phases can overlap (aligned frames stay live while fusion stages), so the
    # reserve sums the phase envelopes instead of taking a maximum.
    return registration + fusion + max(4 * peak, 64 * 1024 ** 2)


def _largest_frame_bytes(frames):
    biggest = 0
    stack = list(frames)
    seen = set()
    while stack:
        frame = stack.pop()
        if frame is None or isinstance(frame, np.ndarray):
            continue
        identity = id(frame)
        if identity in seen:
            continue
        seen.add(identity)
        biggest = max(biggest, int(getattr(frame, 'nbytes', 0) or 0))
        source = getattr(frame, 'source', None)
        if source is not None:
            stack.append(source)
    return biggest


def _validate_source(frame):
    """Re-check the source fingerprint before serving a cached copy."""
    from core.source_frames import validate_frame_source
    validate_frame_source(frame)


def planned_cache_bytes(frames):
    """What a render's cache asks for when planned: ``(bytes, source paths)``.

    The working set of every lazy frame plus one frame of staging floor, as
    ``ScopedCache`` admits it. Zero for in-memory arrays, which are never
    cached. For estimates made before a job binds its scratch directory.
    """
    frames = list(frames)
    need = _frame_need(frames)
    return (need + _staging_floor(frames) if need else 0), _source_paths(frames)


def _staging_floor(frames):
    return max(64 * 1024 * 1024, _largest_frame_bytes(frames))


def entry_kind(frame):
    """Classify a cache key for performance counters (never for admission)."""
    from functools import partial
    from core.source_frames import ProcessedFrame, SourceFrame, _crop_pixels
    if isinstance(frame, SourceFrame):
        return 'source'
    if isinstance(frame, ProcessedFrame):
        processor = frame.processor
        if isinstance(processor, partial) and processor.func is _crop_pixels:
            return 'crop'
        return 'processed'
    return 'other'


class ResolutionCache:
    """Disk-backed resolution results for one job; never raises into callers."""

    def __init__(self, budget_bytes, *, max_bytes=None, mandatory_bytes=0,
                 floor_bytes=0, directory=None, should_cancel=None):
        self.budget = max(0, int(budget_bytes))
        self.max_bytes = max(self.budget, int(max_bytes if max_bytes is not None
                                             else budget_bytes))
        self.mandatory = max(0, int(mandatory_bytes or 0))
        self.floor = max(0, int(floor_bytes or 0))
        self.directory = directory
        self.should_cancel = should_cancel
        self._entries = {}
        # Buffer identity of every stored entry -> its digest once computed.
        self._digests = {}
        self._used = 0
        self._degraded = False
        self._closed = False
        self._lock = threading.RLock()

    @property
    def closed(self):
        return self._closed

    @property
    def degraded(self):
        return self._degraded

    def pixel_digest(self, image, compute):
        """Digest of ``image``; computed once for a whole stored entry.

        Only an array reading exactly one retained entry's memory, in that
        entry's layout, is recognised: callers receive read-only views of it,
        and the mapping stays owned until the scope closes. A copy, a slice,
        a reordered view or a fresh decode is hashed by ``compute`` as before.
        """
        identity = _buffer_identity(image)
        with self._lock:
            stored = identity in self._digests
            digest = self._digests[identity] if stored else None
        if digest is not None:
            return digest
        digest = compute()
        if stored:
            with self._lock:
                if identity in self._digests:      # not closed in the meantime
                    self._digests[identity] = digest
        return digest

    def _check_cancel(self, should_cancel=None):
        if ((self.should_cancel is not None and self.should_cancel()) or
                (should_cancel is not None and should_cancel())):
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()

    def get(self, frame, *, should_cancel=None):
        """Return a read-only view of the cached pixels, or None on a miss."""
        self._check_cancel(should_cancel)
        if self._closed or (self._degraded and not self._entries) or isinstance(frame, np.ndarray):
            return None
        with self._lock:
            self._check_cancel(should_cancel)
            image = self._entries.get(frame)
        profile = _profile()
        if profile.enabled:
            profile.cache_event(entry_kind(frame), 'miss' if image is None else 'hit')
        if image is None:
            return None
        _validate_source(frame)
        self._check_cancel(should_cancel)
        view = image.view()
        view.setflags(write=False)
        self._check_cancel(should_cancel)
        return view

    def _admit(self, size):
        if self._used + size > self.max_bytes:
            return False
        if self.directory:
            import os
            from core.frame_storage import require_disk_space, storage_directory
            if (os.path.normcase(os.path.abspath(storage_directory()))
                    != os.path.normcase(os.path.abspath(self.directory))):
                # A nested scope rebound the job to another volume; writing a
                # mapped file there would contradict the admitted budget.
                return False
            require_disk_space(size + self.mandatory + self.floor, self.directory)
        return True

    def put(self, frame, image, *, should_cancel=None):
        """Store one resolved frame; returns a read-only view or None on failure."""
        self._check_cancel(should_cancel)
        if self._closed or self._degraded or image is None or isinstance(frame, np.ndarray):
            return None
        size = int(image.nbytes)
        profile = _profile()
        started = time.perf_counter_ns() if profile.enabled else 0
        with self._lock:
            self._check_cancel(should_cancel)
            if frame in self._entries:
                stored = self._entries[frame]
            else:
                try:
                    admitted = self._admit(size)
                except OSError as exc:
                    # Disk space can shrink between planning and the actual
                    # write. Admission failure is a cache failure, never a
                    # render failure.
                    self._degraded = True
                    profile.cache_state(degraded=True)
                    logger.info('frame resolution cache degraded: %s', exc)
                    return None
                if not admitted:
                    # Derived frames may appear after planning and grow the
                    # working set; the ceiling and the staging reserve decide
                    # whether another mapping is safe. Never exceed them.
                    self._degraded = True
                    profile.cache_state(degraded=True)
                    logger.info('frame resolution cache degraded: used=%d need=%d max=%d',
                                self._used, size, self.max_bytes)
                    return None
                try:
                    from core import frame_storage
                    stored = frame_storage.store_frame(image, prefer_ram=False)
                except OSError as exc:  # ScratchSpaceError and disk/permission failures
                    self._degraded = True
                    profile.cache_state(degraded=True)
                    logger.info('frame resolution cache degraded: %s', exc)
                    return None
                try:
                    self._check_cancel(should_cancel)
                except BaseException:
                    # The new mapping has not been published; dropping its
                    # owner lets frame_storage's finalizer reclaim it now.
                    del stored
                    raise
                self._entries[frame] = stored
                identity = _buffer_identity(stored)
                if identity is not None:
                    self._digests[identity] = None
                self._used += size
                if profile.enabled:
                    profile.cache_event(entry_kind(frame), 'put', size,
                                        time.perf_counter_ns() - started)
                    profile.cache_state(retained_bytes=self._used)
                if self._used > self.budget:
                    self.budget = self._used
                    logger.info('frame resolution cache grew: used=%d max=%d',
                                self._used, self.max_bytes)
        self._check_cancel(should_cancel)
        view = stored.view()
        view.setflags(write=False)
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
    """Lazily planned cache owned by one render scope.

    ``get``/``put`` are no-ops until the job's scratch directory is bound; the
    first lookup plans the cache against that directory.  Planning failures
    leave the scope permanently disabled.
    """

    def __init__(self, frames, *, mandatory_bytes=0, should_cancel=None):
        self._frames = list(frames)
        self._mandatory = max(0, int(mandatory_bytes or 0))
        self._should_cancel = should_cancel
        self._cache = None
        self._attempted = False
        self.read_only = False
        self._closed = False
        self._source_digests = {}
        self._file_digests = {}
        self._lock = threading.RLock()

    @property
    def enabled(self):
        return self._cache is not None

    @property
    def closed(self):
        return self._closed

    @property
    def degraded(self):
        cache = self._cache
        return bool(cache is not None and cache.degraded)

    def _plan(self):
        if self._attempted:
            return self._cache
        from core.frame_storage import capture_scratch, require_disk_space
        state = capture_scratch()
        if state is None or state.directory is None:
            # The job has not selected its scratch volume yet. Never guess a
            # volume: stay dormant and retry after the pipeline binds one, so
            # the cache cannot pre-empt or contradict the original selection.
            return None
        directory = state.directory
        with self._lock:
            if self._attempted:
                return self._cache
            self._attempted = True
            if self._closed:
                return None
            need = _frame_need(self._frames)
            if need <= 0:
                return None
            try:
                import shutil
                floor = _staging_floor(self._frames)
                # Admission reserves the whole initial set, the caller's staging
                # estimate and one frame of staging floor. Derived frames may
                # extend the cache later, but only inside the plan-time ceiling.
                require_disk_space(need + self._mandatory + floor, directory)
                usage = shutil.disk_usage(directory)
                reserve = max(1024 ** 3, min(usage.total // 20, 4 * 1024 ** 3))
                available = max(0, usage.free - reserve)
                max_budget = max(need, available - self._mandatory - floor)
                self._cache = ResolutionCache(
                    need, max_bytes=max_budget, mandatory_bytes=self._mandatory,
                    floor_bytes=floor, directory=directory,
                    should_cancel=self._should_cancel)
                logger.info('frame resolution cache enabled bytes=%d max=%d mandatory=%d dir=%s',
                            need, max_budget, self._mandatory, directory)
            except OSError as exc:
                logger.info('frame resolution cache disabled: need=%d mandatory=%d reason=%s',
                            need, self._mandatory, exc)
                self._cache = None
            return self._cache

    @contextlib.contextmanager
    def reuse_only(self):
        """Borrow existing snapshots during a known single-pass stage."""
        previous = self.read_only
        self.read_only = True
        try:
            yield
        finally:
            self.read_only = previous

    def _check_cancel(self, should_cancel=None):
        if ((self._should_cancel is not None and self._should_cancel()) or
                (should_cancel is not None and should_cancel())):
            from core.registration import RegistrationCancelled
            raise RegistrationCancelled()

    def get(self, frame, *, should_cancel=None):
        self._check_cancel(should_cancel)
        if isinstance(frame, np.ndarray):
            return None
        cache = self._cache if self.read_only else self._plan()
        self._check_cancel(should_cancel)
        return None if cache is None else cache.get(frame, should_cancel=should_cancel)

    def put(self, frame, image, *, should_cancel=None, retain=False):
        self._check_cancel(should_cancel)
        if isinstance(frame, np.ndarray) or (self.read_only and not retain):
            return None
        cache = self._plan()
        self._check_cancel(should_cancel)
        return None if cache is None else cache.put(frame, image, should_cancel=should_cancel)

    def pixel_digest(self, image, compute):
        # Never plans: hashing must not choose the job's scratch volume.
        cache = self._cache
        return compute() if cache is None else cache.pixel_digest(image, compute)

    def source_digest(self, frame, compute):
        """Remember one immutable direct-RGB TIFF hash per render scope.

        Never calls ``_plan()``, and always validates the backing file stamp on
        every lookup.
        """
        if self._closed:
            return compute()
        key = _validated_direct_tiff(frame)
        if key is None:
            return compute()
        with self._lock:
            digest = self._source_digests.get(key)
        if digest is not None:
            return digest
        digest = compute()
        frame.validate_source()
        with self._lock:
            if not self._closed:
                self._source_digests[key] = digest
        return digest

    def get_source_digest(self, frame):
        """Return remembered direct-RGB TIFF hash if present after validating file stamp."""
        if self._closed:
            return None
        key = _validated_direct_tiff(frame)
        if key is None:
            return None
        with self._lock:
            return self._source_digests.get(key)

    def file_digest(self, frame, compute):
        """Remember one content digest of an unmodified file source per render scope.

        The digest is reused only while the file keeps the size, write time,
        identity and change time recorded beside it. A rewrite, replacement or
        timestamp reset moves that generation and hashes the file again, so a
        change that preserves the stamp is still detected.
        """
        from core.source_frames import _file_generation_at

        if self._closed:
            return compute()
        key = (frame.path, frame.page, frame.fingerprint)
        generation = _file_generation_at(frame.path)
        with self._lock:
            remembered = self._file_digests.get(key)
        if (generation is not None and remembered is not None
                and remembered[0] == generation):
            return remembered[1]
        digest = compute()
        frame.validate_source()
        # Never trust a digest read while the file could have been changing.
        if generation is None or _file_generation_at(frame.path) != generation:
            return digest
        with self._lock:
            if not self._closed:
                self._file_digests[key] = (generation, digest)
        return digest

    def close(self):
        with self._lock:
            self._closed = True
            self._source_digests.clear()
            self._file_digests.clear()
            cache = self._cache
        if cache is not None:
            cache.close()


@contextlib.contextmanager
def render_scope(frames, *, mandatory_bytes=0, should_cancel=None):
    """Bind one lazy resolution scope around a render.

    The scope never selects a scratch directory or changes one the job already
    chose; planning is deferred to the first resolution, after the pipeline has
    bound its own scratch directory.
    """
    from core.frame_storage import scratch_directory

    scope = ScopedCache(frames, mandatory_bytes=mandatory_bytes,
                        should_cancel=should_cancel)
    try:
        frames = list(frames)
    except TypeError:
        frames = []
    scope._frames = frames
    with scratch_directory():
        with active(scope):
            try:
                yield scope
            finally:
                scope.close()
