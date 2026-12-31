"""Reuse of unpacked LibRaw sessions within one render.

Unpacking a compressed camera RAW decodes the whole sensor bitstream; on a
20 MP file that is a quarter to a half of a full develop. Alignment reads a small
luminance proxy straight from the unpacked sensor, and fusion later develops
the same file in full. Keeping the unpacked session open between the two lets
the full develop skip the second unpack.

Sessions are kept only inside an active render scope and only from spare RAM;
otherwise every decode opens the file as before. A kept session has only been
read, never developed, so a develop that takes it starts from the same LibRaw
state as a freshly unpacked file.

Kept sessions give their memory back before the render needs it: fusion plans
as if they were free memory and releases them, the ones it needs last first,
until its plan matches that one (``match_plan``), and a memory admission that
would fail releases them before it gives up.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import os
import sys
import threading
from typing import Any, Callable, Iterator, Optional, TypeVar

from utils.logging_setup import get_logger

logger = get_logger(__name__)

# Benchmark and test override of the byte limit; unset uses the memory policy.
_LIMIT_ENV = 'OPENFOCUS_RAW_SESSION_BYTES'

_T = TypeVar('_T')


def _session_bytes(raw) -> int:
    """Resident bytes an unpacked session keeps: its 16-bit sensor buffer."""
    try:
        sizes = raw.sizes
        return int(sizes.raw_width) * int(sizes.raw_height) * 2
    except (AttributeError, TypeError, ValueError):
        return 0


def _comfortable_ram(snapshot) -> Optional[int]:
    """The planner's comfortable share of RAM right now, or ``None`` if unknown."""
    from core import resource_policy as policy

    return policy.ram_budget(snapshot) if snapshot.ram_known else None


def _session_limit() -> int:
    """Most sessions kept at once: LibRaw holds each source file open."""
    if sys.platform == 'win32':
        # The C runtime allows 512 open streams per process by default.
        return 128
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ImportError, OSError, ValueError):
        return 64
    if soft == resource.RLIM_INFINITY:
        return 256
    # macOS starts processes at 256 descriptors, Linux usually at 1024.
    return max(0, min(256, int(soft) // 4))


def _file_stamp(path: str):
    from core.source_frames import _fingerprint

    try:
        return _fingerprint(path)
    except OSError:
        return None


class UnpackedRawSessions:
    """Unpacked LibRaw sessions of one render, keyed by path and file stamp."""

    def __init__(self) -> None:
        self._entries: OrderedDict[str, tuple[Any, ExitStack, Any, int]] = OrderedDict()
        self._bytes = 0
        self._cap: Optional[int] = None
        self._floor = 0
        self._limit = _session_limit()
        self._lock = threading.Lock()
        self._closed = False
        # Once fusion has planned around the kept sessions, only sessions it
        # took out may come back; nothing new is kept.
        self._frozen = False
        self._out: set[str] = set()
        self.retained = 0
        self.reused = 0
        self.declined = 0
        self.released = 0
        self.peak_bytes = 0

    @property
    def kept_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def _fits(self, nbytes: int, snapshot) -> bool:
        if len(self._entries) >= self._limit:
            return False
        override = os.environ.get(_LIMIT_ENV)
        if override is not None:
            try:
                return self._bytes + nbytes <= int(override)
            except ValueError:
                return False
        comfortable = _comfortable_ram(snapshot)
        if comfortable is None:
            return False
        if self._cap is None:
            # Spare RAM only: kept sessions may fill the comfortable share the
            # machine offered when the first one was kept. Kept sessions lower
            # every later reading, so the cap is fixed then. Fusion takes back
            # whatever it needs (``match_plan``).
            self._cap = comfortable
            # Kept sessions alone lower the comfortable share to about half of
            # that first reading; below half, something else is taking memory.
            self._floor = comfortable // 2
        return self._bytes + nbytes <= self._cap and comfortable >= self._floor

    def adopt(self, path: str, stamp, raw, closer: ExitStack) -> bool:
        """Keep an unpacked, undeveloped ``raw`` for a later decode of ``path``.

        On success the sessions own ``closer``, which closes ``raw``.
        """
        nbytes = _session_bytes(raw)
        if nbytes <= 0 or stamp is None or _file_stamp(path) != stamp:
            return False
        key = os.path.abspath(path)
        # Probe outside the lock so concurrent prefetch threads do not
        # serialize on the OS memory probe.
        from core import resource_policy as policy

        snapshot = policy.probe_memory()
        with self._lock:
            if (self._closed or key in self._entries
                    or (self._frozen and key not in self._out) or not self._fits(nbytes, snapshot)):
                self.declined += 1
                return False
            self._out.discard(key)
            self._entries[key] = (raw, closer, stamp, nbytes)
            self._bytes += nbytes
            self.peak_bytes = max(self.peak_bytes, self._bytes)
            self.retained += 1
        return True

    def take(self, path: str) -> Optional[tuple[Any, ExitStack, Any]]:
        """Remove the session kept for ``path``; return it with its stamp if the file is unchanged."""
        key = os.path.abspath(path)
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return None
            raw, closer, stamp, nbytes = entry
            self._bytes -= nbytes
        if _file_stamp(path) != stamp:
            closer.close()
            return None
        with self._lock:
            self.reused += 1
            self._out.add(key)
        return raw, closer, stamp

    def freeze(self) -> int:
        """Keep nothing new from now on; return the bytes still kept."""
        with self._lock:
            self._frozen = True
            return self._bytes

    def release_last(self) -> bool:
        """Close the session kept last, which fusion needs last; ``False`` if none."""
        with self._lock:
            if not self._entries:
                return False
            _key, (_raw, closer, _stamp, nbytes) = self._entries.popitem(last=True)
            self._bytes -= nbytes
            self._out.discard(_key)
            self.released += 1
        closer.close()
        return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            entries = list(self._entries.values())
            self._entries.clear()
            self._out.clear()
            self._bytes = 0
        for _raw, closer, _stamp, _nbytes in entries:
            closer.close()
        if self.retained or self.declined:
            logger.debug('unpacked RAW sessions retained=%d reused=%d declined=%d released=%d '
                         'peak_bytes=%d cap=%s limit=%d', self.retained, self.reused, self.declined,
                         self.released, self.peak_bytes, self._cap, self._limit)


def active_sessions(create: bool = True) -> Optional[UnpackedRawSessions]:
    """Sessions of the current render scope, or ``None`` outside a render."""
    from core import frame_resolution_cache

    sessions_for = getattr(frame_resolution_cache.current(), 'unpacked_raw_sessions', None)
    return sessions_for(create=create) if sessions_for is not None else None


def with_kept_memory(snapshot, extra: int):
    """``snapshot`` as it would read with ``extra`` more bytes free."""
    if extra <= 0:
        return snapshot
    commit = snapshot.commit_headroom
    process_commit = snapshot.process_commit_headroom
    return replace(
        snapshot,
        available_ram=snapshot.available_ram + extra,
        commit_headroom=None if commit is None else commit + extra,
        process_commit_headroom=None if process_commit is None else process_commit + extra,
    )


def match_plan(plan_for: Callable[[int], _T], key: Callable[[_T], Any] = lambda plan: plan) -> _T:
    """Plan as if this render kept no RAW sessions.

    ``plan_for(extra)`` plans from live memory with ``extra`` more bytes free.
    The plan made with every kept byte counted free is the plan without kept
    sessions; kept sessions are released, the ones needed last first, until
    the plan from live memory matches it by ``key``. From then on no new
    session is kept, so the plan stays valid.
    """
    from core.resource_policy import ResourceLimitError

    sessions = active_sessions()
    held = sessions.freeze() if sessions is not None else 0
    if not held:
        return plan_for(0)
    try:
        wanted = key(plan_for(held))
    except ResourceLimitError:
        # Not even all of it would help; plan exactly as without sessions.
        while sessions.release_last():
            pass
        return plan_for(0)
    released = sessions.released
    try:
        while True:
            try:
                plan = plan_for(0)
            except ResourceLimitError:
                if sessions.release_last():
                    continue
                raise
            if key(plan) == wanted or not sessions.release_last():
                return plan
    finally:
        if sessions.released != released:
            logger.debug('released %d kept RAW sessions to plan as without them; %d bytes still kept',
                         sessions.released - released, sessions.kept_bytes)


def release_all() -> None:
    """Keep nothing more in this render and close every kept session."""
    sessions = active_sessions()
    if sessions is None:
        return
    sessions.freeze()
    while sessions.release_last():
        pass


def yield_for_fusion(native_codes: bool) -> None:
    """Size fusion as if alignment had kept no unpacked RAW sessions.

    OpenFocus A/B/C develop each kept session instead of unpacking its file
    again, so they keep the sessions their frame RAM budget does not need;
    their main plan and RAW prefetch depth release more if they would differ.
    Other methods size themselves from memory in more places, so they release
    every kept session before planning.
    """
    from core import resource_policy as policy

    if not native_codes:
        release_all()
        return
    match_plan(lambda extra: policy.frame_ram_budget(with_kept_memory(policy.probe_memory(), extra)))


def matched_execution_plan(workload, *, preference, user_threads, default_budget: Callable[[], int]):
    """Fusion's execution plan, the same as if no RAW sessions were kept."""
    from core import resource_policy as policy

    def plan_for(extra):
        if not extra:
            return policy.plan_execution(workload, preference=preference, user_threads=user_threads,
                                         ram_budget_override=default_budget())
        return policy.plan_execution(
            workload, snapshot=with_kept_memory(policy.probe_resources(), extra),
            preference=preference, user_threads=user_threads,
            ram_budget_override=policy.ram_ceiling(with_kept_memory(policy.probe_memory(), extra)))

    return match_plan(plan_for, key=lambda plan: (plan.workers, plan.native_threads, plan.max_in_flight))


def admit_releasing_kept(admit: Callable[[], _T]) -> _T:
    """Run a memory admission, releasing kept sessions before it fails."""
    from core.resource_policy import ResourceLimitError

    while True:
        try:
            return admit()
        except ResourceLimitError:
            from core import frame_resolution_cache

            developed = getattr(frame_resolution_cache.current(), 'developed_photos', None)
            if developed is not None and developed.release_last():
                continue
            sessions = active_sessions(create=False)
            if sessions is None or not sessions.release_last():
                raise


@contextmanager
def open_unpacked_raw(path: str, cfg, *, rawpy_module, keep_stamp=None,
                      should_cancel=None) -> Iterator[tuple[Any, str, bool, Any]]:
    """Open ``path`` with LibRaw, reusing a session this render already unpacked.

    Yields ``(raw, opened_path, unpacked, retain)``. When ``unpacked`` is true
    the session is already unpacked and must not be unpacked again. Callers
    that only read the sensor pass the source's recorded ``keep_stamp`` and call
    ``retain()`` once done, offering the session to the render instead of
    closing it; a session must never be retained after ``postprocess``. A
    session taken from the render may always be given back that way.
    """
    from core.raw_develop import open_raw_with_dng_fallback

    sessions = active_sessions()
    taken = sessions.take(path) if sessions is not None else None
    if taken is None and (sessions is None or keep_stamp is None):
        with open_raw_with_dng_fallback(path, cfg, rawpy_module=rawpy_module,
                                        should_cancel=should_cancel) as (raw, opened_path):
            yield raw, opened_path, False, _no_retain
        return

    closer = ExitStack()
    with closer:
        if taken is not None:
            raw, taken_closer, keep_stamp = taken
            closer.push(taken_closer)
        else:
            from core.raw_develop import _check_develop_cancel
            _check_develop_cancel(should_cancel)
            raw = closer.enter_context(rawpy_module.RawPy())
            try:
                raw.open_file(path)
                _check_develop_cancel(should_cancel)
            except InterruptedError:
                raise
            except Exception:  # noqa: BLE001 - the shared opener reports or converts it
                raw = None
        if raw is not None:
            wanted = []
            yield raw, path, taken is not None, lambda: wanted.append(True)
            if wanted:
                owned = closer.pop_all()
                if not sessions.adopt(path, keep_stamp, raw, owned):
                    owned.close()
            return
    with open_raw_with_dng_fallback(path, cfg, rawpy_module=rawpy_module,
                                    should_cancel=should_cancel) as (raw, opened_path):
        yield raw, opened_path, False, _no_retain


def _no_retain():
    return None
