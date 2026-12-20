"""Admission and lease regressions using deterministic resource snapshots."""
import builtins
from dataclasses import replace
import io
import queue
import re
import struct
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from core import resource_policy as policy
from core.registration import RegistrationCancelled
from locales import trans
from utils import memory, platform_utils

GiB = 1024 ** 3
MiB = 1024 ** 2


def _snapshot(**changes):
    return replace(policy.ResourceSnapshot(available_ram=8 * GiB, total_ram=16 * GiB,
                                           physical_cores=8, logical_cpus=16), **changes)


def _workload(**changes):
    return replace(policy.Workload(algorithm="guided_filter", frames=10, height=200, width=300,
                                   fixed_bytes=200, per_worker_bytes=300, outer_tasks=10), **changes)


def _probe(monkeypatch, available_ram, total_ram=16 * GiB):
    monkeypatch.setattr(policy, "probe_memory", lambda: _snapshot(available_ram=available_ram, total_ram=total_ram))


def _files(monkeypatch, contents):
    def fake_open(path, *_args, **_kwargs):
        if str(path) not in contents:
            raise FileNotFoundError(path)
        return io.StringIO(contents[str(path)])

    monkeypatch.setattr("builtins.open", fake_open)


def _thread_call(function):
    result = queue.Queue()

    def run():
        try:
            result.put((True, function()))
        except BaseException as error:
            result.put((False, error))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, result


def _result(call):
    thread, result = call
    thread.join(2)
    assert not thread.is_alive(), "heavy-job waiter failed to finish"
    ok, value = result.get_nowait()
    if not ok:
        raise value
    return value


def _enter(event):
    with policy.heavy_job():
        event.set()


def test_rejected_admissions_and_single_probe_records(monkeypatch):
    monkeypatch.setattr(trans, "current_lang", "en")
    events = []
    monkeypatch.setattr(policy, "log_action", lambda name, **fields: events.append((name, fields)))
    snapshot = _snapshot()
    policy.require_memory(1, snapshot)
    assert events == []

    with pytest.raises(policy.ResourceLimitError, match="Insufficient memory") as caught:
        policy.require_memory(100 * GiB, snapshot)
    assert events == [("resource_admission", {"resource_status": "insufficient", "required_bytes": 100 * GiB,
                                              "available_ram_bytes": 8 * GiB, "total_ram_bytes": 16 * GiB,
                                              "ram_ceiling": policy.ram_ceiling(snapshot)})]
    assert caught.value.admission == events[0][1]

    events.clear()
    with pytest.raises(policy.ResourceLimitError, match="could not be determined") as caught:
        policy.require_memory(10 ** 16, _snapshot(available_ram=0))
    assert events == [("resource_admission", {"resource_status": "unknown", "required_bytes": 10 ** 15, "total_ram_bytes": 16 * GiB})]
    assert caught.value.admission == events[0][1]

    monkeypatch.setattr(policy, "log_action", lambda *_a, **_kw: 1 / 0)
    with pytest.raises(policy.ResourceLimitError, match="Insufficient memory") as caught:
        policy.require_memory(100 * GiB, snapshot)
    assert caught.value.admission["required_bytes"] == 100 * GiB

    probes = iter([_snapshot(commit_headroom=0, process_commit_headroom=GiB)])
    monkeypatch.setattr(policy, "probe_memory", lambda: next(probes))
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(123)
    assert caught.value.admission == {
        "resource_status": "insufficient", "required_bytes": 123, "ram_ceiling": 0,
        "available_ram_bytes": 8 * GiB, "total_ram_bytes": 16 * GiB,
        "available_commit_bytes": 0, "process_commit_headroom_bytes": GiB,
    }


@pytest.mark.parametrize("cores,expected", [(1, 1), (2, 1), (3, 2), (4, 3), (5, 4), (8, 6), (12, 9), (20, 16)])
def test_balanced_preserves_spare_core(cores, expected):
    assert policy.cpu_capacity(_snapshot(physical_cores=cores, logical_cpus=cores), policy.PREFERENCE_BALANCED) == expected


def test_cpu_affinity_ram_probe_and_no_topology_query(monkeypatch):
    from core.multi_focus_fusion import memory_budget_bytes

    limited = _snapshot(physical_cores=12, logical_cpus=4, cpu_limit=2.5)
    assert (policy.cpu_capacity(limited, policy.PREFERENCE_MAXIMUM),
            policy.cpu_capacity(limited, policy.PREFERENCE_BALANCED),
            policy.cpu_capacity(limited, policy.PREFERENCE_RESPONSIVE)) == (2, 1, 1)

    admissions = iter(((8 * GiB, None), (0, None), (512 * MiB, 0)))

    def _admission():
        available_ram, commit = next(admissions)
        return (available_ram, 16 * GiB, commit, None)

    with monkeypatch.context() as probe:
        probe.setattr(memory, "admission_memory_bytes", _admission)
        probe.setattr(memory, "process_rss_bytes", lambda: GiB)
        probe.setattr(policy, "cpu_limits", lambda: pytest.fail("CPU topology queried for RAM admission"))
        assert policy.require_memory(64 * MiB) >= 64 * MiB
        for _ in range(2):
            with pytest.raises(policy.ResourceLimitError):
                policy.require_memory(64 * MiB, policy.probe_memory())

    calls = []
    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory, "_posix_memory", lambda: calls.append(1) or (GiB, 4 * GiB))
    monkeypatch.setattr(memory, "process_rss_bytes", lambda: 0)
    snap = policy.probe_memory()
    assert (snap.available_ram, snap.total_ram, len(calls)) == (GiB, 4 * GiB, 1)

    monkeypatch.setattr(policy, "cpu_limits", lambda: pytest.fail("CPU topology queried for RAM admission"))
    _probe(monkeypatch, 8 * GiB)
    assert memory_budget_bytes() == policy.ram_ceiling(_snapshot())


def test_windows_commit_and_job_process_limits(monkeypatch):
    monkeypatch.setattr(trans, "current_lang", "en")
    status = SimpleNamespace(ullAvailPhys=8 * GiB, ullTotalPhys=16 * GiB, ullAvailPageFile=GiB)
    monkeypatch.setattr(memory.sys, "platform", "win32")
    monkeypatch.setattr(memory, "_windows_memory_status", lambda: status)
    monkeypatch.setattr(memory, "_windows_job_process_limit", lambda: None)
    monkeypatch.setattr(memory, "process_rss_bytes", lambda: 0)
    events = []
    monkeypatch.setattr(policy, "log_action", lambda name, **fields: events.append((name, fields)))

    snapshot = policy.probe_memory()
    assert memory.system_memory_bytes() == (8 * GiB, 16 * GiB) and snapshot.commit_headroom == GiB
    assert policy.ram_ceiling(snapshot) == GiB and policy.require_memory(GiB // 2, snapshot) >= GiB // 2
    with pytest.raises(policy.ResourceLimitError, match="Insufficient memory"):
        policy.require_memory(2 * GiB, snapshot)
    assert events[-1][1]["available_commit_bytes"] == GiB

    status.ullAvailPageFile = 0
    exhausted = policy.probe_memory()
    assert exhausted.commit_headroom == 0
    with pytest.raises(policy.ResourceLimitError, match="Insufficient memory"):
        policy.require_memory(1, exhausted)

    monkeypatch.setattr(memory, "_windows_job_process_limit", lambda: GiB)
    for private_usage, reported_commit, expected in (
        (GiB // 2, 8 * GiB, GiB // 2), (GiB // 2, GiB // 4, GiB // 4), (GiB, 8 * GiB, 0), (None, 8 * GiB, 0),
    ):
        status.ullAvailPageFile = reported_commit
        monkeypatch.setattr(memory, "_process_counters", lambda extended, usage=private_usage: (
            SimpleNamespace(PrivateUsage=usage) if usage is not None else None))
        snap = policy.probe_memory()
        assert snap.commit_headroom == reported_commit
        assert snap.process_commit_headroom == (max(0, GiB - private_usage) if private_usage is not None else 0)
        assert policy.ram_ceiling(snap) == expected
        with pytest.raises(policy.ResourceLimitError, match="Insufficient memory"):
            policy.require_memory(expected + 1, snap)


def test_plan_execution_reserves_overrides_and_working_sets():
    plan = policy.plan_execution(_workload(), _snapshot(), ram_budget_override=1100)
    assert (plan.workers, plan.native_threads, plan.max_in_flight) == (3, 1, 3)
    tighter = policy.plan_execution(_workload(), _snapshot(), ram_budget_override=500)
    assert (tighter.workers, tighter.max_in_flight) == (1, 1)
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(_workload(), _snapshot(), ram_budget_override=499)

    assert policy.plan_execution(_workload(), _snapshot(), user_threads=0).workers == 8
    assert policy.plan_execution(_workload(), _snapshot(), preference=policy.PREFERENCE_BALANCED, user_threads=0).workers == 6
    capped = policy.plan_execution(_workload(), _snapshot(), user_threads=3, user_batch=2)
    assert (capped.workers, capped.native_threads) == (2, 1)
    native = policy.plan_execution(_workload(parallel_layer="native"), _snapshot(), user_threads=3, user_batch=8)
    assert (native.workers, native.native_threads) == (1, 3)

    for snap in (policy.ResourceSnapshot(), _snapshot(available_ram=GiB, total_ram=4 * GiB, commit_headroom=0)):
        with pytest.raises(policy.ResourceLimitError):
            policy.plan_execution(_workload(), snap, ram_budget_override=100 * GiB)
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(1, snap, user_limit=100 * GiB)

    small_snap = _snapshot(available_ram=2 * GiB, total_ram=4 * GiB)
    assert policy.plan_execution(_workload(), small_snap, ram_budget_override=100 * GiB).ram_budget == int(0.9 * GiB)
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(_workload(fixed_bytes=GiB), small_snap, ram_budget_override=100 * GiB)

    res_snap = _snapshot(available_ram=GiB + GiB // 4, total_ram=2 * GiB)
    assert policy.ram_budget(res_snap) == int(0.45 * (GiB + GiB // 4))
    assert policy.ram_budget(replace(res_snap, process_rss=GiB)) == int(0.45 * (GiB + GiB // 4))
    big_snap = _snapshot(available_ram=11 * GiB, total_ram=64 * GiB)
    assert policy.ram_budget(big_snap) == int(0.45 * 11 * GiB)
    assert policy.ram_budget(replace(big_snap, available_ram=5 * GiB)) == int(0.45 * 5 * GiB)

    single_snap = _snapshot(available_ram=10 * GiB, total_ram=64 * GiB)
    assert policy.require_memory(GiB, single_snap) == policy.ram_budget(single_snap)
    assert policy.require_memory(5 * GiB, single_snap) == 5 * GiB
    splan = policy.plan_execution(policy.Workload(fixed_bytes=4 * GiB, per_worker_bytes=GiB), single_snap)
    assert (splan.workers, splan.ram_budget) == (1, 5 * GiB)
    with pytest.raises(policy.ResourceLimitError):
        policy.require_memory(9 * GiB, single_snap)
    with pytest.raises(policy.ResourceLimitError):
        policy.require_memory(5 * GiB, single_snap, user_limit=4 * GiB)

    for req, bud, exp in ((100, 0, False), (100, -1, False), (0, 0, True), (100, 100, True), (101, 100, False)):
        assert policy.fits_in_budget(req, bud) is exp

    reg_wl = policy.Workload(algorithm="registration", frames=4, height=10, width=20, channels=3, itemsize=2)
    assert policy.plan_execution(reg_wl, _snapshot(), ram_budget_override=33600).workers == 2
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(reg_wl, _snapshot(), ram_budget_override=19199)

    tile_wl = policy.Workload(frames=2, height=100, width=100, channels=3, block_size=10, itemsize=2)
    assert policy.estimate_working_set(tile_wl) == (160000, 21760)
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(tile_wl, _snapshot(), ram_budget_override=181759)
    assert tile_wl.block_size == 10


def test_process_budget_envelopes_and_nesting(monkeypatch):
    parent = _snapshot(commit_headroom=8 * GiB, process_commit_headroom=GiB // 4)
    monkeypatch.setattr(policy, "probe_memory", lambda: parent)
    assert policy.ram_ceiling(parent) == GiB // 4
    budget = policy.make_process_budget(snapshot=parent)
    assert budget == policy.make_process_budget()
    assert budget.maximum_ram == policy.ram_ceiling(replace(parent, process_commit_headroom=None))
    child = replace(parent, process_commit_headroom=GiB)
    with policy.process_budget(budget):
        assert policy.ram_ceiling(child) == GiB
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(GiB + 1, child)

    admitted = _snapshot(commit_headroom=4 * GiB)
    monkeypatch.setattr(policy, "probe_memory", lambda: _snapshot(commit_headroom=2 * GiB))
    reduced = policy.make_process_budget(snapshot=admitted)
    assert (reduced.maximum_ram, reduced.comfortable_ram) == (2 * GiB, int(policy.BUDGET_RATIO * 2 * GiB))
    for probe_snap, arg_snap, exp_max in (
        (_snapshot(commit_headroom=8 * GiB), admitted, 4 * GiB),
        (_snapshot(), admitted, 4 * GiB),
        (_snapshot(commit_headroom=GiB), _snapshot(), GiB),
    ):
        monkeypatch.setattr(policy, "probe_memory", lambda s=probe_snap: s)
        assert policy.make_process_budget(snapshot=arg_snap).maximum_ram == exp_max

    snapshot = _snapshot()
    _probe(monkeypatch, snapshot.available_ram)
    share, ceiling = policy.ram_budget(snapshot), policy.ram_ceiling(snapshot)
    full_cap = min(policy.FRAME_RAM_BUDGET_BYTES, share // 2)
    b_full = policy.make_process_budget(snapshot=snapshot)
    assert (b_full.comfortable_ram, b_full.maximum_ram, b_full.frame_ram) == (share, ceiling, full_cap)
    assert policy.make_process_budget() == b_full
    assert policy.make_process_budget(128 * MiB, snapshot).frame_ram == full_cap - 128 * MiB
    assert policy.make_process_budget(GiB, snapshot).frame_ram == 0
    with pytest.raises(ValueError):
        policy.make_process_budget(-1, snapshot)

    _probe(monkeypatch, 16 * GiB)
    looser = policy.make_process_budget(snapshot=snapshot)
    _probe(monkeypatch, 4 * GiB)
    consumed = policy.make_process_budget(snapshot=snapshot)
    smaller = replace(snapshot, available_ram=4 * GiB)
    assert (consumed.comfortable_ram, consumed.maximum_ram) == (policy.ram_budget(smaller), policy.ram_ceiling(smaller))
    assert consumed.comfortable_ram < looser.comfortable_ram
    assert consumed.frame_ram == min(policy.FRAME_RAM_BUDGET_BYTES, consumed.comfortable_ram // 2)
    _probe(monkeypatch, 512 * MiB)
    assert policy.make_process_budget(snapshot=snapshot) == policy.ProcessBudget(
        int(0.45 * 512 * MiB), 256 * MiB, int(0.45 * 512 * MiB) // 2)
    monkeypatch.setattr(policy, "probe_memory", policy.ResourceSnapshot)
    assert policy.make_process_budget(snapshot=snapshot) == looser

    _probe(monkeypatch, 8 * GiB)
    unknown = policy.ResourceSnapshot()
    unk_b = policy.make_process_budget(snapshot=unknown)
    assert (unk_b.comfortable_ram, unk_b.maximum_ram, unk_b.frame_ram) == (0, 0, 0)
    assert policy.frame_ram_budget(unknown) == 0
    with policy.process_budget(unk_b):
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(1, unknown)

    ordinary = (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot), policy.frame_ram_budget(snapshot))
    envelope = policy.ProcessBudget(comfortable_ram=1000, maximum_ram=1200, frame_ram=256)
    observed = {}
    with policy.process_budget(envelope) as active:
        assert active is envelope
        _result(_thread_call(lambda: observed.__setitem__("v", (
            policy.ram_budget(snapshot), policy.ram_ceiling(snapshot),
            policy.frame_ram_budget(snapshot), policy.require_memory(1000, snapshot)))))
        assert observed["v"] == (1000, 1200, 256, 1000)
        assert (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot),
                policy.frame_ram_budget(snapshot)) == (1000, 1200, 256)
        assert policy.require_memory(1100, snapshot) == 1100
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(1201, snapshot)
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(1201, snapshot, user_limit=100 * GiB)
        assert (policy.plan_execution(_workload(), snapshot, ram_budget_override=100 * GiB).ram_budget,
                policy.plan_execution(_workload(), snapshot, ram_budget_override=100 * GiB).workers) == (1000, 2)
    assert (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot), policy.frame_ram_budget(snapshot)) == ordinary

    with policy.process_budget(policy.ProcessBudget(comfortable_ram=100 * GiB, maximum_ram=200 * GiB, frame_ram=GiB)):
        assert (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot), policy.frame_ram_budget(snapshot)) == ordinary
        assert policy.require_memory(GiB, snapshot) == ordinary[0]

    outer = policy.ProcessBudget(comfortable_ram=1000, maximum_ram=2000, frame_ram=400)
    inner = policy.ProcessBudget(comfortable_ram=500, maximum_ram=600, frame_ram=0)
    with policy.process_budget(outer):
        with pytest.raises(RuntimeError, match="render failed"):
            with policy.process_budget(inner):
                assert policy.ram_budget(snapshot) == 500 and policy.frame_ram_budget(snapshot) == 0
                raise RuntimeError("render failed")
        assert policy.ram_budget(snapshot) == 1000
        with policy.process_budget(None):
            assert policy.ram_budget(snapshot) == 1000
    assert policy.ram_budget(snapshot) == ordinary[0]

    with policy.process_budget(policy.ProcessBudget(comfortable_ram=GiB, maximum_ram=2 * GiB, frame_ram=192 * MiB)):
        assert policy.frame_ram_budget(snapshot) == 192 * MiB
        assert policy.frame_ram_budget(replace(snapshot, available_ram=512 * MiB, total_ram=2 * GiB)) == int(0.45 * 512 * MiB) // 2

    for bad in ({"comfortable_ram": -1}, {"maximum_ram": -1}, {"frame_ram": -1}, {"comfortable_ram": 2, "maximum_ram": 1}):
        with pytest.raises(ValueError):
            policy.ProcessBudget(**{**dict(comfortable_ram=1, maximum_ram=2, frame_ram=0), **bad})


def test_heavy_job_contention_cancellation_and_errors(monkeypatch):
    waiting, entered = threading.Event(), threading.Event()

    def contender():
        with policy.heavy_job(lambda: waiting.set() or False):
            entered.set()

    with policy.heavy_job():
        with policy.heavy_job():
            call = _thread_call(contender)
            assert waiting.wait(2) and not entered.wait(0.1)
        assert not entered.wait(0.1)
    _result(call)
    assert entered.is_set()

    w2, cancelled, e2 = threading.Event(), threading.Event(), threading.Event()

    def waiter():
        with policy.heavy_job(lambda: (w2.set(), cancelled.is_set())[1]):
            e2.set()

    with policy.heavy_job():
        c2 = _thread_call(waiter)
        assert w2.wait(2)
        cancelled.set()
        with pytest.raises(RegistrationCancelled):
            _result(c2)
        assert not e2.is_set()
        next_call = _thread_call(lambda: _enter(e2))
        assert not e2.wait(0.1)
    _result(next_call)
    assert e2.is_set()

    with pytest.raises(RuntimeError, match="native failure"):
        with policy.heavy_job():
            with policy.heavy_job():
                raise RuntimeError("native failure")
    with pytest.raises(RegistrationCancelled):
        with policy.heavy_job(lambda: True):
            pytest.fail("cancelled work was admitted")
    e3 = threading.Event()
    _result(_thread_call(lambda: _enter(e3)))
    assert e3.is_set()

    checks = iter((False, True))
    with pytest.raises(RegistrationCancelled):
        with policy.heavy_job(lambda: next(checks)):
            pytest.fail("work started after cancellation at admission")
    e4 = threading.Event()
    _result(_thread_call(lambda: _enter(e4)))
    assert e4.is_set()

    lock = threading.RLock()
    waited = threading.Event()
    checks = 0
    monkeypatch.setattr(policy, "_HEAVY_JOB_LOCK", lock)

    def fail_diagnostic(*_args, **_kwargs):
        raise MemoryError("diagnostic allocation failed")

    monkeypatch.setattr(policy, "log_debug", fail_diagnostic)

    def should_cancel():
        nonlocal checks
        checks += 1
        if checks >= 2:
            waited.set()
        return False

    def rejected_job():
        with policy.heavy_job(should_cancel):
            pytest.fail("work started after the diagnostic failed")

    with lock:
        c3 = _thread_call(rejected_job)
        assert waited.wait(2), "waiter never encountered lock contention"
    with pytest.raises(MemoryError, match="diagnostic allocation failed"):
        _result(c3)
    acquired = lock.acquire(timeout=1)
    try:
        assert acquired, "later jobs could not acquire the heavy-job lock"
    finally:
        if acquired:
            lock.release()


def test_platform_cpu_memory_and_cgroup_probes(monkeypatch):
    _files(monkeypatch, {"/proc/cpuinfo": (
        "processor : 0\nphysical id : 0\ncore id : 0\n\nprocessor : 1\nphysical id : 0\ncore id : 0\n\n"
        "processor : 2\nphysical id : 0\ncore id : 1\n\nprocessor : 3\nphysical id : 1\ncore id : 0")})
    monkeypatch.setattr(platform_utils.os, "sched_getaffinity", lambda _pid: {0, 1}, raising=False)
    assert platform_utils._linux_physical_cores() == 1
    monkeypatch.setattr(platform_utils.os, "sched_getaffinity", lambda _pid: {1, 3}, raising=False)
    assert platform_utils._linux_physical_cores() == 2

    pointer = struct.calcsize("P")

    def record(mask):
        payload = bytes(22) + struct.pack("<H", 1) + mask.to_bytes(pointer, "little") + bytes(8)
        return struct.pack("<II", 0, len(payload) + 8) + payload

    raw = record(0b11) + record(0b1100) + record(0b10000)
    assert (platform_utils._windows_core_records(raw), platform_utils._windows_core_records(raw, 0b11, 0),
            platform_utils._windows_core_records(raw, 0b10010, 0), platform_utils._windows_core_records(raw[:-1])) == (3, 1, 2, 0)

    _files(monkeypatch, {"/proc/self/cgroup": "0::/tenant/job\n",
                         "/proc/self/mountinfo": "30 20 0:27 /tenant /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
                         "/sys/fs/cgroup/job/cpu.max": "350000 100000\n", "/sys/fs/cgroup/cpu.max": "150000 100000\n"})
    assert platform_utils._linux_cpu_quota() == 1.5

    _files(monkeypatch, {"/proc/self/cgroup": "4:cpu,cpuacct:/job\n",
                         "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu,cpuacct\n",
                         "/sys/fs/cgroup/cpu/job/cpu.cfs_quota_us": "250000",
                         "/sys/fs/cgroup/cpu/job/cpu.cfs_period_us": "100000",
                         "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1",
                         "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000"})
    assert platform_utils._linux_cpu_quota() == 2.5

    with monkeypatch.context() as m:
        m.setattr(platform_utils, "is_windows", lambda: False)
        m.setattr(platform_utils, "is_linux", lambda: True)
        m.setattr(platform_utils.os, "cpu_count", lambda: 20)
        m.setattr(platform_utils, "_affinity_cpu_count", lambda: 8)
        m.setattr(platform_utils, "_linux_physical_cores", lambda: 6)
        m.setattr(platform_utils, "_linux_cpu_quota", lambda: 2.5)
        assert platform_utils.cpu_limits() == (2, 8, 2.5, True)
        m.setattr(platform_utils, "_linux_cpu_quota", lambda: 0)
        assert platform_utils.cpu_limits() == (6, 8, 0, True)
        m.setattr(platform_utils, "_linux_physical_cores", lambda: 0)
        assert platform_utils.cpu_limits() == (1, 8, 0, False)

    monkeypatch.setattr(memory.sys, "platform", "linux")
    _files(monkeypatch, {"/proc/meminfo": "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n",
                         "/proc/self/cgroup": "0::/job\n", "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
                         "/sys/fs/cgroup/job/memory.max": str(4 * GiB), "/sys/fs/cgroup/job/memory.current": str(3 * GiB),
                         "/sys/fs/cgroup/memory.max": "max"})
    assert memory._posix_memory() == (GiB, 4 * GiB)

    _files(monkeypatch, {"/proc/meminfo": "MemTotal: 8388608 kB\n"})
    assert (memory.available_memory_bytes(), memory.total_memory_bytes()) == (0, 8 * GiB)

    cg_files = {"/proc/self/cgroup": "0::/job\n", "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n"}
    _files(monkeypatch, cg_files)
    platform_utils._parse_linux_cgroup_paths.cache_clear()
    assert list(platform_utils._linux_cgroup_paths("memory")) == [("/sys/fs/cgroup/job", "cgroup2"), ("/sys/fs/cgroup", "cgroup2")]
    assert list(platform_utils._linux_cgroup_paths("memory")) == list(platform_utils._linux_cgroup_paths("memory"))
    assert platform_utils._parse_linux_cgroup_paths.cache_info().hits == 2
    cg_files["/proc/self/cgroup"] = "0::/other\n"
    assert list(platform_utils._linux_cgroup_paths("memory"))[0] == ("/sys/fs/cgroup/other", "cgroup2")
    cg_files["/proc/self/mountinfo"] = "30 20 0:27 / /new/mount rw - cgroup2 cgroup rw\n"
    assert list(platform_utils._linux_cgroup_paths("memory"))[0] == ("/new/mount/other", "cgroup2")
    del cg_files["/proc/self/cgroup"]
    assert list(platform_utils._linux_cgroup_paths("memory")) == []

    _files(monkeypatch, {"/proc/self/cgroup": "0::/job\x0cone/part\u2028two\n",
                         "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n"})
    assert list(platform_utils._linux_cgroup_paths("memory")) == [
        ("/sys/fs/cgroup/job\x0cone/part\u2028two", "cgroup2"),
        ("/sys/fs/cgroup/job\x0cone", "cgroup2"), ("/sys/fs/cgroup", "cgroup2")]

    live = {"/proc/self/cgroup": "0::/\n", "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
            "/sys/fs/cgroup/memory.max": str(4 * GiB), "/sys/fs/cgroup/memory.current": str(GiB), "/sys/fs/cgroup/cpu.max": "200000 100000"}
    _files(monkeypatch, live)
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (3 * GiB, 4 * GiB) and platform_utils._linux_cpu_quota() == 2
    live["/sys/fs/cgroup/memory.current"] = str(3 * GiB)
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (GiB, 4 * GiB)
    live["/sys/fs/cgroup/memory.max"], live["/sys/fs/cgroup/cpu.max"] = str(2 * GiB), "100000 100000"
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (0, 2 * GiB) and platform_utils._linux_cpu_quota() == 1
    del live["/sys/fs/cgroup/memory.current"]
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (0, 2 * GiB)


def test_gpu_vram_probes_and_neural_tile_admission(monkeypatch):
    from fusion_methods.neural_runtime import estimate_linear_inference_bytes

    cuda_wl = _workload(algorithm="stackmffv3", parallel_layer="native", fixed_vram_bytes=GiB, per_worker_vram_bytes=GiB)
    cuda = _snapshot(device_kind="CUDA", free_vram=4 * GiB, total_vram=8 * GiB)
    cuda_plan = policy.plan_execution(cuda_wl, cuda, user_threads=3)
    assert (cuda_plan.workers, cuda_plan.native_threads) == (1, 3)
    for bad in (replace(cuda, free_vram=2 * GiB), replace(cuda, free_vram=0)):
        with pytest.raises(policy.ResourceLimitError):
            policy.plan_execution(cuda_wl, bad)
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(policy.Workload(algorithm="stackmffv3", frames=2, height=20, width=30), _snapshot())

    for kind in ("ROCM", "XPU"):
        wl = _workload(algorithm="stackmffv3", parallel_layer="native", fixed_vram_bytes=GiB, per_worker_vram_bytes=0)
        snap = _snapshot(device_kind=kind, free_vram=4 * GiB, total_vram=8 * GiB)
        plan = policy.plan_execution(wl, snap, user_threads=3)
        assert (plan.workers, plan.native_threads, plan.device_kind) == (1, 3, kind) and plan.vram_budget > 0
        with pytest.raises(policy.ResourceLimitError):
            policy.plan_execution(wl, replace(snap, free_vram=0, total_vram=0))

    fake_ok = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (2 * GiB, 8 * GiB)),
        xpu=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (3 * GiB, 12 * GiB)),
        version=SimpleNamespace(hip=None),
    )
    monkeypatch.setattr(policy.torch_backend, "loaded_torch", lambda: fake_ok)
    monkeypatch.setattr(policy.torch_backend, "_XPU_AVAILABLE", True)
    rocm = policy.probe_resources("ROCM")
    xpu = policy.probe_resources("XPU")
    mps = policy.probe_resources("MPS")
    assert (rocm.device_kind, rocm.free_vram, rocm.total_vram) == ("ROCM", 2 * GiB, 8 * GiB)
    assert (xpu.device_kind, xpu.free_vram, xpu.total_vram) == ("XPU", 3 * GiB, 12 * GiB)
    assert (mps.free_vram, mps.total_vram) == (0, 0)

    tile_snap = _snapshot(total_ram=4 * GiB, available_ram=GiB + 2 * MiB)
    args = (2, 64, 64, 3, 64, "CPU", lambda *_a: 0)
    assert policy.plan_neural_tiles(*args, snapshot=tile_snap)[0] == 64
    for decode, cache in ((600 * MiB, 0), (0, 600 * MiB), (MiB, 600 * MiB)):
        with pytest.raises(policy.ResourceLimitError):
            policy.plan_neural_tiles(*args, source_resolution_bytes=decode, source_cache_bytes=cache, snapshot=tile_snap)

    for total_vram, reason in ((0, "free GPU memory could not be read"), (2 * GiB, "VRAM needs")):
        dml = _snapshot(device_kind="DIRECTML", free_vram=0, total_vram=total_vram)
        block, plan = policy.plan_neural_tiles(3, 256, 192, 3, 128, "DIRECTML", estimate_linear_inference_bytes, snapshot=dml)
        assert (block, plan.device_kind) == (128, "CPU") and reason in plan.device_fallback

    assert policy.plan_neural_tiles(*args, snapshot=tile_snap, directory=True,
                                   source_resolution_bytes=MiB, source_cache_bytes=224 * 1024)[0] == 64
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_neural_tiles(*args, snapshot=tile_snap, directory=True,
                                 source_resolution_bytes=600 * MiB, source_cache_bytes=224 * 1024)


def test_unknown_device_memory_never_becomes_a_zero_budget_approval(monkeypatch):
    fake = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (_ for _ in ()).throw(RuntimeError("driver query failed"))),
        xpu=SimpleNamespace(is_available=lambda: True),
        version=SimpleNamespace(hip=None),
    )
    monkeypatch.setattr(policy.torch_backend, "loaded_torch", lambda: fake)
    monkeypatch.setattr(policy.torch_backend, "_XPU_AVAILABLE", True)
    snapshot = policy.probe_resources("XPU")
    assert snapshot.free_vram == 0 and not snapshot.vram_known
    with pytest.raises(policy.ResourceLimitError, match="Insufficient or unknown"):
        policy.plan_execution(_workload(algorithm="stackmffv3", parallel_layer="native", fixed_vram_bytes=1), snapshot)


def test_raw_sensor_and_render_memory_estimates(monkeypatch, tmp_path):
    from core.render_preflight import estimate_render_memory
    from core.source_frames import SourceFrame
    from fusion_methods import neural_runtime

    for aspect, expected in ((1, (4100, 6200)), (2, (4100, 12400)), (0.5, (4100, 12400))):
        h, w = policy.raw_sensor_shape(SimpleNamespace(width=6000, height=4000, raw_width=6200, raw_height=4100, pixel_aspect=aspect))
        assert (h, w) == expected and policy.raw_decode_bytes(w, h, 144_000_000, 100) == w * h * 16 + 144_000_100
    for aspect in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            policy.raw_sensor_shape(SimpleNamespace(width=2, height=2, raw_width=2, raw_height=2, pixel_aspect=aspect))

    encoded = 50 * MiB
    frame = SourceFrame(str(tmp_path / "frame.nef"), 0, (5504, 8256, 3), np.dtype("uint16"), None, (encoded, 0), raw_sensor_shape=(5520, 8288))
    v2_snap = _snapshot(available_ram=18 * GiB, total_ram=32 * GiB, free_vram=0, total_vram=8 * GiB,
                        device_kind="DIRECTML", commit_headroom=12 * GiB, process_commit_headroom=1)
    monkeypatch.setattr(policy, "probe_resources", lambda _kind: v2_snap)
    monkeypatch.setattr(neural_runtime, "cached_device", lambda: "DIRECTML")
    monkeypatch.setattr(neural_runtime, "_AVAILABLE_PROVIDERS", ("DmlExecutionProvider",))
    est = estimate_render_memory([frame] * 57, "stackmffv2", {}, register=True, tile_block=1024)
    assert (est.width, est.height, est.frames) == (8256, 5504, 57)
    assert est.source_ram == policy.raw_decode_bytes(8288, 5520, frame.nbytes, encoded) and est.registration_ram > est.source_ram
    assert est.gpu_fallback and est.accelerator == "DIRECTML" and est.vram_required > 0 and est.tile < 1024
    assert est.whole_ram > est.fusion_ram and not est.ram_short and policy.ram_ceiling(est.snapshot) == 12 * GiB

    for alg in ("stackmff", "stackmffv3"):
        for dev in ("CPU", "DIRECTML"):
            p = _snapshot(commit_headroom=100 * MiB if dev == "CPU" else None, free_vram=0, total_vram=8 * GiB, device_kind=dev)
            monkeypatch.setattr(policy, "probe_resources", lambda _k, s=p: s)
            monkeypatch.setattr(neural_runtime, "cached_device", lambda d=dev: d)
            frames = [np.zeros((512, 512), dtype=np.uint8)] * 3
            whole = estimate_render_memory(frames, alg, {}, tile_enabled=False, tile_block=128, tile_threshold=1024)
            tiled = estimate_render_memory(frames, alg, {}, tile_block=128, tile_threshold=1024)
            assert whole.tile == 0 and 0 < tiled.tile <= 128 and tiled.fusion_ram < tiled.whole_ram
            assert not tiled.ram_short and tiled.device == "CPU" and tiled.gpu_fallback == (dev == "DIRECTML")

    monkeypatch.setattr(policy, "probe_resources", lambda _k: _snapshot(commit_headroom=2 * MiB))
    c_frames = [np.zeros((768, 768, 3), dtype=np.uint8)] * 3
    for alg in ("guided_filter", "gfgfgf", "dct", "dtcwt"):
        w_est = estimate_render_memory(c_frames, alg, {}, tile_enabled=False, tile_block=384)
        t_est = estimate_render_memory(c_frames, alg, {}, tile_block=384)
        assert w_est.tile == 0 and w_est.ram_short and 64 <= t_est.tile < 384 and not t_est.ram_short and t_est.fusion_ram < t_est.whole_ram

    monkeypatch.setattr(policy, "probe_resources", lambda _k: _snapshot())
    r_frames = [np.zeros((600, 800, 3), dtype=np.uint8)] * 3
    prev = estimate_render_memory(r_frames, "guided_filter", {}, preview=True)
    roi = estimate_render_memory(r_frames, "guided_filter", {}, roi=(720, 550, 100, 100))
    assert (prev.width, prev.height) == (400, 300) and (roi.width, roi.height) == (80, 50) and 0 < roi.fusion_ram < prev.fusion_ram


def test_memory_limit_messages_explanations_and_localization(monkeypatch):
    monkeypatch.setattr(trans, "current_lang", "en")
    total_ram, avail_ram, commit = int(15.67 * GiB), int(1.2 * GiB), int(5.8 * GiB)
    zero_snap = _snapshot(available_ram=avail_ram, total_ram=total_ram, commit_headroom=commit)
    # The 1.17 GiB ratio reserve is clamped to half the free RAM (issue 808), so a 1.2 GB
    # machine keeps ~614 MB of ceiling instead of zero.
    assert policy.ram_ceiling(zero_snap) == avail_ram - avail_ram // 2
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(800 * MiB, zero_snap)
    txt = str(caught.value)
    assert all(tok in txt for tok in ("800 MB", "614 MB", "1.20 GB"))
    assert all(w in txt.lower() for w in ("reserve", "close other applications", "retry")) and "page file" not in txt.lower()
    assert caught.value.admission == {"resource_status": "insufficient", "required_bytes": 800 * MiB,
                                      "available_ram_bytes": avail_ram, "total_ram_bytes": total_ram,
                                      "available_commit_bytes": commit, "ram_ceiling": avail_ram - avail_ram // 2}

    tight = _snapshot(available_ram=int(1.65 * GiB), total_ram=total_ram, commit_headroom=commit)
    assert 0 < policy.ram_ceiling(tight) < 900 * MiB
    with pytest.raises(policy.ResourceLimitError) as tight_c:
        policy.require_memory(900 * MiB, tight)
    assert all(tok in str(tight_c.value) for tok in ("900 MB", "845 MB", "1.65 GB"))
    assert "allocate 0 MB" not in str(tight_c.value) and "close other applications" in str(tight_c.value).lower()

    for snap, req, limit, req_words, forbidden_words in (
        (_snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=0), 8 * MiB, None,
         ("8 MB", "0 MB", "8.00 GB", "commit", "page file"), ("reserves",)),
        (_snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=512 * MiB), GiB, None,
         ("1.00 GB", "512 MB", "8.00 GB", "commit", "page file"), ()),
        (_snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=8 * GiB, process_commit_headroom=0), 8 * MiB, None,
         ("8 MB", "0 MB", "8.00 GB", "process", "restart"), ()),
        (_snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=8 * GiB), 6 * MiB, 3 * MiB,
         ("insufficient memory: need 6 mb", "3 mb", "active memory limit"), ()),
    ):
        with pytest.raises(policy.ResourceLimitError) as c:
            policy.require_memory(req, snap, user_limit=limit)
        low = str(c.value).lower()
        assert all(w.lower() in low for w in req_words) and all(w.lower() not in low for w in forbidden_words)

    for unknown in (policy.ResourceSnapshot(available_ram=0, total_ram=16 * GiB), policy.ResourceSnapshot(available_ram=0, total_ram=0)):
        with pytest.raises(policy.ResourceLimitError) as c:
            policy.require_memory(8 * MiB, unknown)
        low = str(c.value).lower()
        assert "could not be determined" in low and "retry" in low and "0 mb" not in low
        assert c.value.admission["resource_status"] == "unknown"

    scenarios = [
        (800 * MiB, zero_snap, None, ("800 MB", "614 MB", "1.20 GB")),
        (900 * MiB, tight, None, ("900 MB", "845 MB", "1.65 GB")),
        (8 * MiB, _snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=0), None, ("8 MB", "0 MB", "8.00 GB")),
        (8 * MiB, _snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=8 * GiB, process_commit_headroom=0),
         None, ("8 MB", "0 MB", "8.00 GB")),
        (6 * MiB, _snapshot(available_ram=8 * GiB, total_ram=16 * GiB), 3 * MiB, ("6 MB", "3 MB")),
        (8 * MiB, policy.ResourceSnapshot(available_ram=0, total_ram=0), None, ()),
    ]
    english = []
    for req, snap, limit, tokens in scenarios:
        with pytest.raises(policy.ResourceLimitError) as c:
            policy.require_memory(req, snap, user_limit=limit)
        msg = str(c.value)
        assert not re.search(r"\{[A-Za-z_][A-Za-z0-9_]*\}", msg) and all(t in msg for t in tokens)
        english.append(msg)

    for code in trans.PACK_ORDER:
        if code == "en":
            continue
        monkeypatch.setattr(trans, "current_lang", code)
        for idx, (req, snap, limit, tokens) in enumerate(scenarios):
            with pytest.raises(policy.ResourceLimitError) as c:
                policy.require_memory(req, snap, user_limit=limit)
            msg = str(c.value)
            assert msg and msg != english[idx] and not re.search(r"\{[A-Za-z_][A-Za-z0-9_]*\}", msg)
            assert all(t in msg for t in tokens)

    original_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **kw: (
        (_ for _ in ()).throw(ImportError("locales unavailable"))
        if n == "locales" or n.startswith("locales.") else original_import(n, *a, **kw)))
    with pytest.raises(policy.ResourceLimitError) as c:
        policy.require_memory(scenarios[0][0], scenarios[0][1])
    assert str(c.value) == english[0]


@pytest.mark.parametrize("lang,expected_snippet", [("en", "reserves"), ("zh", "为系统保留")])
def test_stack_import_surfaces_localized_clamped_reserve_explanation(qapp, tmp_path, monkeypatch, lang, expected_snippet):
    from PIL import Image
    from core.image_loader import ImageStackLoader
    from core.workers import StackLoadWorker

    monkeypatch.setattr(trans, "current_lang", lang)
    img_path = tmp_path / "frame_001.png"
    Image.new("RGB", (512, 512), color=(40, 80, 120)).save(img_path)
    # 1 MiB free: the clamped reserve leaves a 512 KiB ceiling below the frame's preview
    # decode working set, so the localized physical-limit message surfaces through the load.
    monkeypatch.setattr(memory, "admission_memory_bytes", lambda: (1024 * 1024, int(15.67 * GiB), int(5.8 * GiB), None))
    monkeypatch.setattr(memory, "process_rss_bytes", lambda: 0)

    results = []
    worker = StackLoadWorker(ImageStackLoader(), filepaths=[str(img_path)], thread_count=1)
    worker.finished_load.connect(lambda ok, msg, imgs, names: results.append((ok, msg, imgs, names)))
    worker.run()
    assert len(results) == 1
    ok, msg, imgs, names = results[0]
    assert ok is False and imgs == [] and names == []
    assert all(tok in msg for tok in ("1 MB", "< 1 MB"))
    assert expected_snippet in (msg.lower() if lang == "en" else msg)


def test_issue679_case_replays_and_reserve_cap():
    # Production case 1 (report 08071f44): 17 GB machine, 3.18 GB free, 11.8 GB commit headroom.
    case1 = _snapshot(available_ram=3183878144, total_ram=16995635200, commit_headroom=11765768192)
    assert policy.ram_ceiling(case1) == 3183878144 - 3183878144 // 2  # reserve clamped to half the free RAM
    assert policy.require_memory(1061344264, case1) == int(0.45 * 3183878144)
    # Production case 2 (report 8fe4a96e): 15.7 GB machine, 3.77 GB free.
    case2 = _snapshot(available_ram=3774939136, total_ram=16844877820)
    assert policy.ram_ceiling(case2) == 3774939136 - 1536 * 1024 * 1024
    assert policy.require_memory(1298143890, case2) == int(0.45 * 3774939136)
    # A <=10 GiB machine keeps the old 1.2 GiB ratio reserve, clamped to half the free RAM.
    low = _snapshot(available_ram=2 * GiB, total_ram=8 * GiB)
    assert policy.ram_ceiling(low) == 2 * GiB - GiB
    # The 128 MiB cold-memory envelope still binds through the active process budget.
    big = _snapshot(available_ram=8 * GiB)
    with policy.process_budget(policy.ProcessBudget(comfortable_ram=128 * MiB, maximum_ram=128 * MiB,
                                                    frame_ram=64 * MiB)):
        assert policy.ram_ceiling(big) == 128 * MiB
        assert policy.require_memory(128 * MiB, big) == 128 * MiB
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(128 * MiB + 1, big)


def test_issue808_eight_gb_machine_with_1_2_gb_free_keeps_half_of_free_ram():
    # Production case (issue 808): 8 GB machine, 1.27 GB free, 6.5 GB commit headroom.
    # The old 1.17 GiB ratio reserve left a ~21 MB ceiling that rejected a 63 MiB stage;
    # the desktop reserve now never exceeds half the free RAM.
    snap = _snapshot(available_ram=1_273_741_312, total_ram=8_345_964_544, commit_headroom=6_491_709_440)
    assert max(policy.RESERVE_BYTES, int(policy.RESERVE_RATIO * snap.total_ram)) > snap.available_ram // 2
    assert policy.ram_ceiling(snap) == 1_273_741_312 - 1_273_741_312 // 2  # 636,870,656 ~ 636 MB
    assert policy.require_memory(66_107_776, snap) == int(0.45 * 1_273_741_312)


def test_issue679_admission_context_is_safe_and_additive():
    snap = _snapshot(available_ram=3183878144, total_ram=16995635200, commit_headroom=11765768192)
    with pytest.raises(policy.ResourceLimitError) as plain:
        policy.require_memory(2 * GiB, snap)
    assert "estimator" not in plain.value.admission and "[fusion_plan" not in str(plain.value)
    with pytest.raises(policy.ResourceLimitError) as ctx:
        policy.require_memory(2 * GiB, snap,
                              context={'estimator': 'fusion_plan', 'method': 'openfocus_b', 'frames': 4})
    admission = ctx.value.admission
    assert (admission['estimator'], admission['method'], admission['frames']) == ('fusion_plan', 'openfocus_b', 4)
    assert admission['required_bytes'] == plain.value.admission['required_bytes']
    assert str(ctx.value) == str(plain.value) + " [fusion_plan: openfocus_b, 4 frames]"
    # Unknown keys, bools and long strings are filtered; tuples of int survive.
    with pytest.raises(policy.ResourceLimitError) as mixed:
        policy.require_memory(2 * GiB, snap, context={'estimator': 'source_decode', 'path': '/tmp/frame.tif',
                                                      'frames': True, 'shape': (6000, 4000), 'mode': 'tile',
                                                      'note': 'x' * 100})
    filtered = mixed.value.admission
    assert (filtered['estimator'], filtered['shape'], filtered['mode']) == ('source_decode', (6000, 4000), 'tile')
    assert 'path' not in filtered and 'note' not in filtered and 'frames' not in filtered
    assert str(mixed.value).endswith(" [source_decode]")
    # plan_execution stamps the fusion estimate with its safe context.
    with pytest.raises(policy.ResourceLimitError) as plan_c:
        policy.plan_execution(policy.Workload(algorithm="openfocus_b", frames=4, height=100, width=100),
                              snap, ram_budget_override=100)
    assert (plan_c.value.admission['estimator'], plan_c.value.admission['method'],
            plan_c.value.admission['frames']) == ('fusion_plan', 'openfocus_b', 4)


def test_inflight_decode_ledger_accounts_and_never_goes_negative(monkeypatch):
    monkeypatch.setattr(policy, "frame_ram_budget", lambda snap: 100 * MiB)
    snap = _snapshot()
    assert policy.available_decode_budget(snap) == 100 * MiB
    with policy.reserve_decode_bytes(40 * MiB):
        assert policy._inflight_decode_bytes() == 40 * MiB
        assert policy.available_decode_budget(snap) == 60 * MiB
        with policy.reserve_decode_bytes(200 * MiB):
            assert policy.available_decode_budget(snap) == 0
        assert policy._inflight_decode_bytes() == 40 * MiB
    assert policy._inflight_decode_bytes() == 0
    with policy.reserve_decode_bytes(0):
        assert policy._inflight_decode_bytes() == 0
    assert policy.available_decode_budget(snap) == 100 * MiB


def test_inflight_decode_ledger_concurrent_reserve_release():
    hold, release = threading.Barrier(8), threading.Barrier(8)
    seen = []

    def worker():
        with policy.reserve_decode_bytes(100 * MiB):
            hold.wait()
            seen.append(policy._inflight_decode_bytes())
            release.wait()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert seen == [800 * MiB] * 8
    assert policy._inflight_decode_bytes() == 0


def test_opencl_vram_probe_uses_free_vram_hook(monkeypatch):
    from types import SimpleNamespace as NS
    from fusion_methods import _openfocus_gpu_base as gpu_base

    fake_cl = NS(device_type=NS(GPU=1), get_platforms=lambda: [NS(
        get_devices=lambda device_type: [object()])])
    monkeypatch.setitem(__import__('sys').modules, 'pyopencl', fake_cl)
    monkeypatch.setattr(gpu_base, '_hook',
                        lambda _name, _default: (lambda _device: (2 * GiB, 8 * GiB)))
    assert policy._opencl_memory() == (2 * GiB, 8 * GiB)
    snapshot = policy.probe_resources("OPENCL")
    assert (snapshot.device_kind, snapshot.free_vram, snapshot.total_vram) == ("OPENCL", 2 * GiB, 8 * GiB)

    monkeypatch.setattr(fake_cl, 'get_platforms',
                        lambda: (_ for _ in ()).throw(RuntimeError("no platform")))
    assert policy._opencl_memory() == (0, 0)

    monkeypatch.setitem(__import__('sys').modules, 'pyopencl', None)
    assert policy._opencl_memory() == (0, 0)
