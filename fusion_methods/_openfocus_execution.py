"""One bounded execution layer for an OpenFocus job and its ordered row passes."""
from constants import RESOURCE_PREFERENCE_DEFAULT
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import copy_context
from functools import wraps
from inspect import signature
from threading import Event

from core.frame_storage import capture_scratch, run_with_scratch, scratch_directory
from utils.memory import _ACTIVE_EXECUTION as _current

_ROW_PARALLEL_PIXELS = 512 * 512


def execution_job(function):
    """Share one executor through nested depth/merge calls, joining on all exits."""
    call_signature = signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        if _current.get() is not None:
            return function(*args, **kwargs)
        from core.registration import deferred_warp_threads
        from core.resource_policy import heavy_job

        job = _Execution()
        job.should_cancel = call_signature.bind_partial(*args, **kwargs).arguments.get('should_cancel')
        with heavy_job(job.should_cancel), scratch_directory(), native_execution_scope(), \
                deferred_warp_threads(lambda: job.workers if job.row_mode else 1):
            token = _current.set(job)
            try:
                return function(*args, **kwargs)
            finally:
                job.close()
                _current.reset(token)

    return wrapped


@contextmanager
def native_execution_scope():
    """Limit native pools on their owner thread, restoring after workers join."""
    from core.registration import exchange_opencv_threads
    previous = exchange_opencv_threads(0)
    try:
        from core import multi_focus_fusion  # noqa: F401 - preload native pools before snapshot
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            yield
    finally:
        exchange_opencv_threads(0 if previous == 1 else previous)


@contextmanager
def serial_execution_scope(should_cancel):
    """Run one tile under the parent's lease with a private, serial child job."""
    job = _Execution()
    job.configured, job.should_cancel = True, should_cancel
    token = _current.set(job)
    try:
        yield
    finally:
        job.close()
        _current.reset(token)


def _worker_native_limit():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1, user_api='openmp')


def configure_rows(frames, img_resize, algorithm, thread_count, should_cancel):
    """Choose spatial work for large images; producers then remain serial."""
    job = _current.get()
    if job is None or job.configured:
        return
    job.configured, job.should_cancel = True, should_cancel
    h, w = (int(img_resize[1]), int(img_resize[0])) if img_resize is not None else frames[0].shape[:2]
    job.height, job.width = h, w
    job.algorithm, job.thread_count = algorithm, thread_count
    if h * w < _ROW_PARALLEL_PIXELS or thread_count == 1:
        return
    from core import resource_policy as policy
    from core._native import native_available
    from core.source_frames import frame_resolution_bytes

    native = native_available()
    channels = frames[0].shape[2] if len(frames[0].shape) == 3 else 1
    plane_cap = policy.frame_ram_budget(policy.probe_memory())
    c_plane_factor = 28 if native else 48
    plane_bytes = min(h * w * (c_plane_factor if algorithm == 'openfocus_c' else 24), plane_cap)
    fixed = (4 * 1024 * 1024 + plane_bytes
             + max((frame_resolution_bytes(frame) for frame in frames), default=0))
    if img_resize is not None:
        fixed += max((frame.shape[0] * frame.shape[1] * channels * 8 for frame in frames), default=0) + h * w * channels * 8
    if algorithm == 'openfocus_c' and native:
        per_worker = max(max(h, w) * 32 * 8, w * max(64, channels * 24))
    else:
        per_worker = max(
            max(h, w) * 64 * 12,
            min(h, 128) * w * ((32 if native else 64) if algorithm == 'openfocus_a'
                               else max(12 if native else 16, channels * (6 if native else 8))),
        )
    try:
        plan = job.plan(max(1, (max(h, w) + 63) // 64), per_worker, fixed)
    except policy.ResourceLimitError:
        return
    job.workers = plan.workers
    job.row_mode = job.workers > 1


def uses_rows():
    job = _current.get()
    return job is not None and job.row_mode


def frame_parallelism_allowed():
    job = _current.get()
    return job is None or job.height * job.width >= 256 * 256


def cancellation_check(cancel):
    """Capture the owning job's stop flag for native loops in worker threads."""
    job = _current.get()
    if job is None:
        return cancel

    def check():
        job.check()
        cancel()

    return check


def run_bands(length, band, function, *, scratch_bytes=1, workspace=None, width=None):
    """Run disjoint bands serially or across the job's worker pool."""
    job = _current.get()
    if job is None:
        local = workspace() if workspace is not None else None
        for start in range(0, length, band):
            stop = min(length, start + band)
            function(start, stop) if workspace is None else function(start, stop, local)
        return
    job.run(length, band, function, scratch_bytes, workspace, width)


class _Execution:
    def __init__(self):
        self.configured = self.row_mode = False
        self.workers, self.pool, self.stop = 1, None, Event()
        self.should_cancel = self._resources = None
        self.height = self.width = 0
        self.algorithm, self.thread_count = '', 1

    def check(self):
        from fusion_methods.openfocus_ab import _check_cancel
        _check_cancel(lambda: self.stop.is_set() or (self.should_cancel is not None and self.should_cancel()))

    def plan(self, tasks, scratch_bytes, fixed=0):
        from core import multi_focus_fusion as mff, resource_policy as policy
        snapshot = self._snapshot()
        budget_fn = mff.memory_budget_bytes
        ram_override = (
            policy.ram_ceiling(snapshot)
            if (getattr(budget_fn, '__module__', None) == 'core.multi_focus_fusion'
                and getattr(budget_fn, '__qualname__', None) == 'memory_budget_bytes')
            else budget_fn()
        )
        return policy.plan_execution(
            policy.Workload(algorithm=self.algorithm, height=self.height, width=self.width,
                            fixed_bytes=fixed, per_worker_bytes=max(1, int(scratch_bytes)), outer_tasks=tasks),
            snapshot=snapshot,
            preference=RESOURCE_PREFERENCE_DEFAULT,
            user_threads=self.thread_count, ram_budget_override=ram_override,
        )

    def _snapshot(self):
        from dataclasses import replace
        from core import resource_policy as policy
        if self._resources is None:
            self._resources = policy.probe_resources()
            return self._resources
        memory = policy.probe_memory()
        return replace(self._resources, available_ram=memory.available_ram, total_ram=memory.total_ram,
                       process_rss=memory.process_rss, commit_headroom=memory.commit_headroom,
                       process_commit_headroom=memory.process_commit_headroom)

    def run(self, length, band, function, scratch_bytes, workspace, width=None):
        self.check()
        tasks = (length + band - 1) // band
        parallel = (length * self.width >= 256 * 256) if width is None else (length * width >= _ROW_PARALLEL_PIXELS)
        workers = min(self.workers, self.plan(tasks, scratch_bytes).workers) if (self.row_mode and tasks > 1 and parallel) else 1
        scratch = capture_scratch()

        def work(slot):
            self.check()
            local = workspace() if workspace is not None else None
            for start in range(slot * band, length, workers * band):
                self.check()
                stop = min(length, start + band)
                function(start, stop) if workspace is None else function(start, stop, local)
            self.check()

        if workers <= 1:
            work(0)
            return
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=self.workers, initializer=_worker_native_limit)
        futures = []
        try:
            for slot in range(workers):
                futures.append(self.pool.submit(copy_context().run, run_with_scratch, scratch, work, slot))
            pending = set(futures)
            while pending:
                self.check()
                done, pending = wait(pending, timeout=0.05, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
            self.check()
        except BaseException:
            self.stop.set()
            for future in futures:
                future.cancel()
            wait(futures)
            raise

    def close(self):
        self.stop.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
