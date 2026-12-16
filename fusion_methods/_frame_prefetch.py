"""Bounded, ordered frame prefetch for CPU fusion and GPU uploads."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
import contextvars
import os
from threading import Event

from fusion_methods._cpu_common import check_cancel
from utils.logging_setup import get_logger


# Hard RAM ceiling on in-flight decoded frames: the window may never push
# prefetch past this many bytes, and for tight headroom never past half of it.
_PREFETCH_RAM_CAP_BYTES = 1024 ** 3
_PREFETCH_HIGH_CORE_RAM_CAP_BYTES = 2 * 1024 ** 3
_PREFETCH_HIGH_CORE_HEADROOM_BYTES = 8 * 1024 ** 3


def prefetch_window(host_budget: int, host_staging: int, frame_bytes: int, count: int,
                    *, max_slots=None, thread_count=None) -> int:
    """Bounded prefetch window, computed once.

    The result is the minimum of the slot cap, half the CPU count, count-1,
    the frames the remaining budget affords under an in-flight ceiling
    (1 GiB by default, scaling up to 2 GiB on high-core systems with >= 8 GiB
    headroom, or half the remaining headroom for tight budgets), and
    thread_count-1 when thread_count is positive; invalid inputs or no
    headroom give zero.
    """
    if thread_count is None:
        from fusion_methods._openfocus_execution import _current
        thread_count = getattr(_current.get(), 'thread_count', None)
    if frame_bytes <= 0 or count < 2:
        return 0
    frame_bytes = int(frame_bytes)
    headroom = max(0, int(host_budget) - int(host_staging))
    cpus = os.cpu_count() or 2
    high_core = max_slots is None and headroom >= _PREFETCH_HIGH_CORE_HEADROOM_BYTES and cpus >= 20
    slot_cap = 10 if high_core else (6 if max_slots is None else int(max_slots))
    ram_cap = (min(_PREFETCH_HIGH_CORE_RAM_CAP_BYTES, headroom // 4)
               if high_core else _PREFETCH_RAM_CAP_BYTES)
    slots = min(slot_cap, max(1, cpus // 2), int(count) - 1, headroom // frame_bytes)
    if slots > 0:
        ceiling = min(ram_cap, max(frame_bytes, headroom // 2))
        slots = min(slots, ceiling // frame_bytes)
    if thread_count is not None and int(thread_count) > 0:
        slots = min(slots, int(thread_count) - 1)
    if slots > 0:
        from core.resource_policy import available_decode_budget, probe_memory
        slots = min(slots, max(1, available_decode_budget(probe_memory()) // frame_bytes))
    return slots if slots > 0 else 0


def _row_parallel_warp(frames):
    """Give the shared alignment pool to one frame at a time during CPU row passes."""
    from core.source_frames import ProcessedFrame, _match_alignment_processor
    from fusion_methods._openfocus_execution import uses_rows

    if uses_rows():
        for frame in frames:
            while type(frame) is ProcessedFrame:
                if _match_alignment_processor(frame.processor) is not None:
                    return True
                frame = frame.source
    return False


def _read_ahead_item(items, index):
    if index < len(items):
        from core.frame_storage import read_ahead
        from core.source_frames import mapped_pixels
        try:
            pixels = mapped_pixels(items[index])
            if pixels is not None:
                read_ahead(pixels)
        except Exception:
            get_logger(__name__).debug('frame read-ahead hint failed', exc_info=True)


def _iter_prefetched_pool(keys, prepare_item_fn, *, slots: int, max_workers: int,
                          should_cancel=None, timing_pipeline=None, on_yield=None, use_native_limit: bool = True,
                          item_bytes: int = 0):
    """Prepare up to ``slots`` items ahead in a bounded, cancellable thread pool.

    The consumer (the GPU frame loop) keeps running while workers decode the
    next items, so decode of frame k+1 overlaps compute of frame k. The window
    never exceeds the slot count, and closing the iterator cancels pending work.
    """
    total = len(keys)
    if total == 0:
        return
    if slots <= 0 or total < 2:
        for pos, key in enumerate(keys):
            check_cancel(should_cancel)
            result = prepare_item_fn(pos, key, should_cancel)
            check_cancel(should_cancel)
            if on_yield is not None:
                on_yield(pos, key)
            yield key, result
            del result
        return

    from core.resource_policy import reserve_decode_bytes
    from core.source_frames import source_tiff_workers
    from fusion_methods._openfocus_execution import _worker_native_limit
    stop = Event()
    cancelled = lambda: stop.is_set() or (should_cancel is not None and should_cancel())  # noqa: E731
    wrapped = timing_pipeline.wrap_producer(prepare_item_fn) if timing_pipeline is not None else prepare_item_fn
    workers = min(slots, max_workers)
    # Frames already decode in parallel across workers. Two strip-decode threads
    # per frame is where the codec pool engages without oversubscribing the
    # cores; one would disable the parallel strip reader entirely.
    inner_tiff = min(2, max(1, (os.cpu_count() or 2) // max(1, workers))) if workers > 1 else None

    def run_item(pos, key):
        with source_tiff_workers(inner_tiff), reserve_decode_bytes(item_bytes):
            return wrapped(pos, key, cancelled)

    submit_item = lambda pool, pos, key: pool.submit(contextvars.copy_context().run, run_item, pos, key)  # noqa: E731
    check_cancel(should_cancel)
    pool_kw = {'max_workers': workers, **({'initializer': _worker_native_limit} if use_native_limit else {})}
    with ThreadPoolExecutor(**pool_kw) as pool:
        pending, next_pos = deque(), 0
        try:
            while next_pos < min(slots, total):
                pending.append((next_pos, keys[next_pos], submit_item(pool, next_pos, keys[next_pos])))
                next_pos += 1
            while pending:
                pos, key, future = pending[0]
                while not future.done():
                    check_cancel(should_cancel)
                    if timing_pipeline is not None:
                        with timing_pipeline.wait_scope():
                            wait((future,), timeout=0.05)
                    else:
                        wait((future,), timeout=0.05)
                check_cancel(should_cancel)
                pending.popleft()
                result = future.result()
                if on_yield is not None:
                    on_yield(pos, key)
                while next_pos < total and len(pending) < slots:
                    pending.append((next_pos, keys[next_pos], submit_item(pool, next_pos, keys[next_pos])))
                    next_pos += 1
                yield key, result
                del result
        finally:
            stop.set()
            for _, _, future in pending:
                future.cancel()


def _iter_prefetched(items, prepare_fn, *, enabled: bool, should_cancel=None, max_in_flight: int = 1,
                     read_ahead_mask=None, item_bytes: int = 0):
    from core.registration import deferred_alignment_pipeline
    from fusion_methods._openfocus_execution import _current

    total = len(items)
    if total == 0:
        return
    next_hint = 0

    def hint_next(_pos, index):
        nonlocal next_hint
        if next_hint > index:
            return
        next_hint = index + 1
        if read_ahead_mask is not None:
            while next_hint < total and not read_ahead_mask[next_hint]:
                next_hint += 1
        _read_ahead_item(items, next_hint)

    job = _current.get() if enabled else None
    slots = max(0, min(int(max_in_flight), total - 1)) if (enabled and not (job is not None and job.thread_count == 1)) else 0
    prep = lambda _pos, index, cancel: prepare_fn(index, items[index], cancel)  # noqa: E731
    if slots <= 0 or total < 2:
        yield from _iter_prefetched_pool(range(total), prep, slots=0, max_workers=1, should_cancel=should_cancel, on_yield=hint_next)
        return
    with deferred_alignment_pipeline() as timing_pipeline:
        # Multiple decode workers keep big-frame decode off the critical path;
        # the slot window (already RAM-bounded) caps how many run at once.
        workers = min(slots, max(2, (os.cpu_count() or 4) // 2))
        yield from _iter_prefetched_pool(range(total), prep, slots=slots, max_workers=workers,
                                         should_cancel=should_cancel, timing_pipeline=timing_pipeline,
                                         on_yield=hint_next, item_bytes=item_bytes)


def _iter_prefetched_indices(indices, prepare_fn, *, slots: int, should_cancel=None, item_bytes: int = 0):
    workers = max(1, min(slots, max(2, (os.cpu_count() or 4) // 2)))
    yield from _iter_prefetched_pool(indices, lambda _pos, idx, cancel: prepare_fn(idx, cancel),
                                     slots=slots, max_workers=workers, should_cancel=should_cancel, item_bytes=item_bytes)
