"""Admission and lease regressions using deterministic resource snapshots."""
import io
import queue
import struct
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core import resource_policy as policy
from core.registration import RegistrationCancelled
from utils import memory, platform_utils

GiB = 1024 ** 3


def _snapshot(**changes):
    snapshot = policy.ResourceSnapshot(available_ram=8 * GiB, total_ram=16 * GiB,
                                       physical_cores=8, logical_cpus=16)
    return replace(snapshot, **changes)


def test_rejected_admissions_record_safe_snapshot_without_changing_decisions(monkeypatch):
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', 'en')
    events = []
    monkeypatch.setattr(policy, 'log_action', lambda name, **fields: events.append((name, fields)))
    snapshot = _snapshot()
    policy.require_memory(1, snapshot)
    assert events == []
    with pytest.raises(policy.ResourceLimitError, match='Insufficient memory') as caught:
        policy.require_memory(100 * GiB, snapshot)
    assert events == [('resource_admission', {'resource_status': 'insufficient',
        'required_bytes': 100 * GiB, 'available_ram_bytes': 8 * GiB,
        'total_ram_bytes': 16 * GiB, 'ram_ceiling': policy.ram_ceiling(snapshot)})]
    assert caught.value.admission == events[0][1]
    events.clear()
    with pytest.raises(policy.ResourceLimitError, match='could not be determined') as caught:
        policy.require_memory(10**16, _snapshot(available_ram=0))
    assert events == [('resource_admission', {'resource_status': 'unknown',
        'required_bytes': 10**15, 'total_ram_bytes': 16 * GiB})]
    assert caught.value.admission == events[0][1]
    monkeypatch.setattr(policy, 'log_action', lambda *args, **kwargs: 1 / 0)
    with pytest.raises(policy.ResourceLimitError, match='Insufficient memory') as caught:
        policy.require_memory(100 * GiB, snapshot)
    assert caught.value.admission['required_bytes'] == 100 * GiB


def test_rejection_reuses_single_probe_and_its_effective_limit(monkeypatch):
    probes = iter([_snapshot(commit_headroom=0, process_commit_headroom=GiB)])
    monkeypatch.setattr(policy, 'probe_resources', lambda: next(probes))
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(123)
    assert caught.value.admission == {
        'resource_status': 'insufficient', 'required_bytes': 123, 'ram_ceiling': 0,
        'available_ram_bytes': 8 * GiB, 'total_ram_bytes': 16 * GiB,
        'available_commit_bytes': 0, 'process_commit_headroom_bytes': GiB,
    }


def _workload(**changes):
    workload = policy.Workload(algorithm="guided_filter", frames=10,
                               height=200, width=300, fixed_bytes=200,
                               per_worker_bytes=300, outer_tasks=10)
    return replace(workload, **changes)


@pytest.mark.parametrize("cores,expected", [(1, 1), (2, 1), (3, 2), (4, 3),
                                            (5, 4), (8, 6), (12, 9), (20, 16)])
def test_balanced_preserves_spare_core(cores, expected):
    assert policy.cpu_capacity(_snapshot(physical_cores=cores, logical_cpus=cores),
                               policy.PREFERENCE_BALANCED) == expected


def test_affinity_and_fractional_quota_limit_all_preferences():
    limited = _snapshot(physical_cores=12, logical_cpus=4, cpu_limit=2.5)
    assert policy.cpu_capacity(limited, policy.PREFERENCE_MAXIMUM) == 2
    assert policy.cpu_capacity(limited, policy.PREFERENCE_BALANCED) == 1
    assert policy.cpu_capacity(limited, policy.PREFERENCE_RESPONSIVE) == 1


def test_ram_only_admission_tracks_lost_and_unknown_memory(monkeypatch):
    available = iter((8 * GiB, 0, policy.RESERVE_BYTES // 2))
    monkeypatch.setattr(memory, 'admission_memory_bytes',
                        lambda: (next(available), 16 * GiB, None, None))
    monkeypatch.setattr(memory, 'process_rss_bytes', lambda: GiB)
    required = 64 * 1024 ** 2
    assert policy.require_memory(required, policy.probe_memory()) >= required
    for _ in range(2):
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(required, policy.probe_memory())


def test_memory_probe_reads_the_os_once(monkeypatch):
    calls = []
    monkeypatch.setattr(memory.sys, "platform", "linux")
    monkeypatch.setattr(memory, "_posix_memory",
                        lambda: calls.append(1) or (GiB, 4 * GiB))
    monkeypatch.setattr(memory, "process_rss_bytes", lambda: 0)
    snapshot = policy.probe_memory()
    assert (snapshot.available_ram, snapshot.total_ram, len(calls)) == (GiB, 4 * GiB, 1)


def test_windows_commit_limit_caps_admission_without_changing_physical_reading(monkeypatch):
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', 'en')
    status = SimpleNamespace(ullAvailPhys=8 * GiB, ullTotalPhys=16 * GiB,
                             ullAvailPageFile=GiB)
    monkeypatch.setattr(memory.sys, 'platform', 'win32')
    monkeypatch.setattr(memory, '_windows_memory_status', lambda: status)
    monkeypatch.setattr(memory, '_windows_job_process_limit', lambda: None)
    monkeypatch.setattr(memory, 'process_rss_bytes', lambda: 0)
    events = []
    monkeypatch.setattr(policy, 'log_action', lambda name, **fields: events.append((name, fields)))

    snapshot = policy.probe_memory()
    assert memory.system_memory_bytes() == (8 * GiB, 16 * GiB)
    assert snapshot.commit_headroom == GiB
    assert policy.ram_ceiling(snapshot) == GiB
    assert policy.require_memory(GiB // 2, snapshot) >= GiB // 2
    with pytest.raises(policy.ResourceLimitError, match='Insufficient memory'):
        policy.require_memory(2 * GiB, snapshot)
    assert events[-1][1]['available_commit_bytes'] == GiB

    status.ullAvailPageFile = 0
    exhausted = policy.probe_memory()
    assert exhausted.commit_headroom == 0
    with pytest.raises(policy.ResourceLimitError, match='Insufficient memory'):
        policy.require_memory(1, exhausted)


@pytest.mark.parametrize('private_usage,reported_commit,expected', [
    (GiB // 2, 8 * GiB, GiB // 2),
    (GiB // 2, GiB // 4, GiB // 4),
    (GiB, 8 * GiB, 0),
    (None, 8 * GiB, 0),
])
def test_windows_job_process_limit_caps_admission(
        monkeypatch, private_usage, reported_commit, expected):
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', 'en')
    status = SimpleNamespace(ullAvailPhys=8 * GiB, ullTotalPhys=16 * GiB,
                             ullAvailPageFile=reported_commit)
    monkeypatch.setattr(memory.sys, 'platform', 'win32')
    monkeypatch.setattr(memory, '_windows_memory_status', lambda: status)
    monkeypatch.setattr(memory, '_windows_job_process_limit', lambda: GiB)
    monkeypatch.setattr(memory, '_process_counters', lambda extended: (
        SimpleNamespace(PrivateUsage=private_usage) if private_usage is not None else None))
    monkeypatch.setattr(memory, 'process_rss_bytes', lambda: 0)

    snapshot = policy.probe_memory()
    assert snapshot.commit_headroom == reported_commit
    assert snapshot.process_commit_headroom == (
        max(0, GiB - private_usage) if private_usage is not None else 0)
    assert policy.ram_ceiling(snapshot) == expected
    with pytest.raises(policy.ResourceLimitError, match='Insufficient memory'):
        policy.require_memory(expected + 1, snapshot)


def test_child_budget_does_not_inherit_parents_process_commit_usage(monkeypatch):
    parent = _snapshot(commit_headroom=8 * GiB, process_commit_headroom=GiB // 4)
    monkeypatch.setattr(policy, 'probe_memory', lambda: parent)
    assert policy.ram_ceiling(parent) == GiB // 4
    budget = policy.make_process_budget(snapshot=parent)
    assert budget == policy.make_process_budget()
    assert budget.maximum_ram == policy.ram_ceiling(
        replace(parent, process_commit_headroom=None))

    child = replace(parent, process_commit_headroom=GiB)
    with policy.process_budget(budget):
        assert policy.ram_ceiling(child) == GiB
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(GiB + 1, child)


def test_child_budget_tightens_for_commit_without_widening(monkeypatch):
    admitted = _snapshot(commit_headroom=4 * GiB)
    monkeypatch.setattr(policy, 'probe_memory', lambda: _snapshot(commit_headroom=2 * GiB))
    reduced = policy.make_process_budget(snapshot=admitted)
    assert reduced.maximum_ram == 2 * GiB
    assert reduced.comfortable_ram == int(policy.BUDGET_RATIO * 2 * GiB)

    monkeypatch.setattr(policy, 'probe_memory', lambda: _snapshot(commit_headroom=8 * GiB))
    assert policy.make_process_budget(snapshot=admitted).maximum_ram == 4 * GiB
    monkeypatch.setattr(policy, 'probe_memory', lambda: _snapshot())
    assert policy.make_process_budget(snapshot=admitted).maximum_ram == 4 * GiB
    monkeypatch.setattr(policy, 'probe_memory', lambda: _snapshot(commit_headroom=GiB))
    assert policy.make_process_budget(snapshot=_snapshot()).maximum_ram == GiB


def test_ram_only_admission_does_not_query_cpu_topology(monkeypatch):
    from core.multi_focus_fusion import memory_budget_bytes

    monkeypatch.setattr(policy, 'cpu_limits',
                        lambda: pytest.fail('CPU topology queried for RAM admission'))
    _probe(monkeypatch, 8 * GiB)
    assert memory_budget_bytes() == policy.ram_ceiling(_snapshot())


def test_fixed_allocations_reduce_concurrency_before_workers():
    plan = policy.plan_execution(_workload(), _snapshot(), ram_budget_override=1100)
    assert (plan.workers, plan.native_threads, plan.max_in_flight) == (3, 1, 3)
    tighter = policy.plan_execution(_workload(), _snapshot(), ram_budget_override=500)
    assert (tighter.workers, tighter.max_in_flight) == (1, 1)
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(_workload(), _snapshot(), ram_budget_override=499)


def test_threads_and_batch_are_caps_and_zero_means_auto():
    auto = policy.plan_execution(_workload(), _snapshot(), user_threads=0)
    assert auto.workers == 6
    capped = policy.plan_execution(_workload(), _snapshot(), user_threads=3,
                                    user_batch=2)
    assert (capped.workers, capped.native_threads) == (2, 1)
    native = policy.plan_execution(_workload(parallel_layer="native"), _snapshot(),
                                    user_threads=3, user_batch=8)
    assert (native.workers, native.native_threads) == (1, 3)


@pytest.mark.parametrize("snapshot", [policy.ResourceSnapshot(),
    _snapshot(available_ram=GiB, total_ram=4 * GiB)])
def test_unknown_or_no_headroom_refuses_even_with_large_override(snapshot):
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(_workload(), snapshot, ram_budget_override=100 * GiB)
    with pytest.raises(policy.ResourceLimitError):
        policy.require_memory(1, snapshot, user_limit=100 * GiB)


def test_override_cannot_raise_detected_headroom():
    snapshot = _snapshot(available_ram=2 * GiB, total_ram=4 * GiB)
    plan = policy.plan_execution(_workload(), snapshot, ram_budget_override=100 * GiB)
    assert plan.ram_budget == int(0.9 * GiB)
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(_workload(fixed_bytes=GiB), snapshot,
                              ram_budget_override=100 * GiB)


def test_one_gib_reserve_and_resident_buffers_not_recharged():
    snapshot = _snapshot(available_ram=GiB + GiB // 4, total_ram=2 * GiB)
    assert policy.ram_budget(snapshot) == GiB // 4
    assert policy.ram_budget(replace(snapshot, process_rss=GiB)) == GiB // 4


def test_proportional_reserve_is_capped_on_large_machines():
    # 64 GiB box with 11 GiB free: an uncapped 15% reserve (9.6 GiB) left
    # ~1.4 GiB; the 4 GiB cap leaves min(0.45 * 11, 7) GiB.
    snapshot = _snapshot(available_ram=11 * GiB, total_ram=64 * GiB)
    assert policy.ram_budget(snapshot) == int(0.45 * 11 * GiB)
    assert policy.ram_budget(replace(snapshot, available_ram=5 * GiB)) == GiB


def test_single_working_set_may_exceed_share_up_to_reserve_ceiling():
    snapshot = _snapshot(available_ram=10 * GiB, total_ram=64 * GiB)
    share = policy.ram_budget(snapshot)
    assert policy.require_memory(GiB, snapshot) == share
    # Beyond the share but within available - 4 GiB reserve: admitted alone.
    assert policy.require_memory(5 * GiB, snapshot) == 5 * GiB
    plan = policy.plan_execution(
        policy.Workload(fixed_bytes=4 * GiB, per_worker_bytes=GiB), snapshot)
    assert plan.workers == 1 and plan.ram_budget == 5 * GiB
    with pytest.raises(policy.ResourceLimitError):
        policy.require_memory(6 * GiB + 1, snapshot)
    with pytest.raises(policy.ResourceLimitError):
        policy.require_memory(5 * GiB, snapshot, user_limit=4 * GiB)


@pytest.mark.parametrize("required,budget,expected", [(100, 0, False),
    (100, -1, False), (0, 0, True), (100, 100, True), (101, 100, False)])
def test_budget_check_never_treats_zero_as_unlimited(required, budget, expected):
    assert policy.fits_in_budget(required, budget) is expected


def _probe(monkeypatch, available_ram, total_ram=16 * GiB):
    monkeypatch.setattr(policy, 'probe_memory',
                        lambda: _snapshot(available_ram=available_ram,
                                          total_ram=total_ram))


def test_child_budget_inherits_admission_share_and_shared_frame_cap(monkeypatch):
    mib = 1024 ** 2
    snapshot = _snapshot()
    _probe(monkeypatch, snapshot.available_ram)
    share, ceiling = policy.ram_budget(snapshot), policy.ram_ceiling(snapshot)
    full_cap = min(policy.FRAME_RAM_BUDGET_BYTES, share // 2)
    budget = policy.make_process_budget(snapshot=snapshot)
    assert (budget.comfortable_ram, budget.maximum_ram) == (share, ceiling)
    assert budget.frame_ram == full_cap
    # Without an admission snapshot the same reading produces the same envelope.
    assert policy.make_process_budget() == budget
    # The parent still holds part of the job-wide frame cap: the child gets
    # the remainder, never a fresh full allowance, and never less than zero.
    assert policy.make_process_budget(128 * mib, snapshot).frame_ram == full_cap - 128 * mib
    assert policy.make_process_budget(GiB, snapshot).frame_ram == 0
    with pytest.raises(ValueError):
        policy.make_process_budget(-1, snapshot)


def test_child_budget_only_tightens_with_consumed_headroom(monkeypatch):
    snapshot = _snapshot()
    _probe(monkeypatch, 16 * GiB)
    looser = policy.make_process_budget(snapshot=snapshot)
    assert looser.comfortable_ram == policy.ram_budget(snapshot)
    assert looser.maximum_ram == policy.ram_ceiling(snapshot)
    # Imports and decoders already took part of the admitted headroom: the
    # current reading lowers the envelope instead of being ignored.
    _probe(monkeypatch, 4 * GiB)
    consumed = policy.make_process_budget(snapshot=snapshot)
    smaller = replace(snapshot, available_ram=4 * GiB)
    assert consumed.comfortable_ram == policy.ram_budget(smaller)
    assert consumed.maximum_ram == policy.ram_ceiling(smaller)
    assert consumed.comfortable_ram < looser.comfortable_ram
    assert consumed.frame_ram == min(policy.FRAME_RAM_BUDGET_BYTES,
                                     consumed.comfortable_ram // 2)
    # Below the desktop reserve nothing is admitted: no invented budget.
    _probe(monkeypatch, GiB)
    exhausted = policy.make_process_budget(snapshot=snapshot)
    assert exhausted == policy.ProcessBudget(0, 0, 0)
    # An unreadable current reading never invents or widens anything.
    monkeypatch.setattr(policy, 'probe_memory', policy.ResourceSnapshot)
    assert policy.make_process_budget(snapshot=snapshot) == looser


def test_unknown_memory_child_budget_stays_unknown(monkeypatch):
    _probe(monkeypatch, 8 * GiB)
    unknown = policy.ResourceSnapshot()
    budget = policy.make_process_budget(snapshot=unknown)
    assert (budget.comfortable_ram, budget.maximum_ram, budget.frame_ram) == (0, 0, 0)
    assert policy.frame_ram_budget(unknown) == 0
    with policy.process_budget(budget):
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(1, unknown)


def test_process_budget_bounds_every_producer_thread_and_restores():
    snapshot = _snapshot()
    ordinary = (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot),
                policy.frame_ram_budget(snapshot))
    envelope = policy.ProcessBudget(comfortable_ram=1000, maximum_ram=1200,
                                    frame_ram=256)
    observed = {}

    def producer():
        observed['values'] = (policy.ram_budget(snapshot),
                              policy.ram_ceiling(snapshot),
                              policy.frame_ram_budget(snapshot),
                              policy.require_memory(1000, snapshot))

    with policy.process_budget(envelope) as active:
        assert active is envelope
        _result(_thread_call(producer))
        assert observed['values'] == (1000, 1200, 256, 1000)
        assert (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot),
                policy.frame_ram_budget(snapshot)) == (1000, 1200, 256)
        # Above the share but inside the child's hard limit: admitted alone.
        assert policy.require_memory(1100, snapshot) == 1100
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(1201, snapshot)
        # A generous user limit or override cannot widen the envelope.
        with pytest.raises(policy.ResourceLimitError):
            policy.require_memory(1201, snapshot, user_limit=100 * GiB)
        plan = policy.plan_execution(_workload(), snapshot,
                                     ram_budget_override=100 * GiB)
        assert (plan.ram_budget, plan.workers) == (1000, 2)
    assert (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot),
            policy.frame_ram_budget(snapshot)) == ordinary


def test_envelope_never_raises_detected_physical_limits():
    snapshot = _snapshot()
    ordinary = (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot),
                policy.frame_ram_budget(snapshot))
    generous = policy.ProcessBudget(comfortable_ram=100 * GiB,
                                    maximum_ram=200 * GiB, frame_ram=GiB)
    with policy.process_budget(generous):
        assert (policy.ram_budget(snapshot), policy.ram_ceiling(snapshot),
                policy.frame_ram_budget(snapshot)) == ordinary
        assert policy.require_memory(GiB, snapshot) == ordinary[0]


def test_process_budget_restores_previous_envelope_on_error():
    snapshot = _snapshot()
    ordinary = policy.ram_budget(snapshot)
    outer = policy.ProcessBudget(comfortable_ram=1000, maximum_ram=2000, frame_ram=400)
    inner = policy.ProcessBudget(comfortable_ram=500, maximum_ram=600, frame_ram=0)
    with policy.process_budget(outer):
        with pytest.raises(RuntimeError, match="render failed"):
            with policy.process_budget(inner):
                assert policy.ram_budget(snapshot) == 500
                assert policy.frame_ram_budget(snapshot) == 0
                raise RuntimeError("render failed")
        assert policy.ram_budget(snapshot) == 1000
        with policy.process_budget(None):
            assert policy.ram_budget(snapshot) == 1000
    assert policy.ram_budget(snapshot) == ordinary


def test_frame_cap_is_the_tighter_of_live_memory_and_child_slice():
    snapshot = _snapshot()
    envelope = policy.ProcessBudget(comfortable_ram=GiB, maximum_ram=2 * GiB,
                                    frame_ram=192 * 1024 ** 2)
    with policy.process_budget(envelope):
        assert policy.frame_ram_budget(snapshot) == 192 * 1024 ** 2
        # 1.25 GiB free on a 2 GiB box: half the comfortable share is 128 MiB.
        tighter = replace(snapshot, available_ram=GiB + GiB // 4, total_ram=2 * GiB)
        assert policy.frame_ram_budget(tighter) == GiB // 8


@pytest.mark.parametrize("changes", [dict(comfortable_ram=-1),
                                     dict(maximum_ram=-1), dict(frame_ram=-1),
                                     dict(comfortable_ram=2, maximum_ram=1)])
def test_process_budget_rejects_inconsistent_limits(changes):
    values = dict(dict(comfortable_ram=1, maximum_ram=2, frame_ram=0), **changes)
    with pytest.raises(ValueError):
        policy.ProcessBudget(**values)


def test_whole_frame_admission_accounts_for_worker_scratch():
    workload = policy.Workload(algorithm="registration", frames=4, height=10,
                               width=20, channels=3, itemsize=2)
    # Output stack: 4*10*20*3*2=4800; each worker's six float buffers: 14400.
    plan = policy.plan_execution(workload, _snapshot(), ram_budget_override=33600)
    assert plan.workers == 2
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(workload, _snapshot(), ram_budget_override=19199)


def test_tile_estimate_includes_fixed_accumulators_and_retained_result():
    workload = policy.Workload(frames=2, height=100, width=100, channels=3,
                               block_size=10, itemsize=2)
    fixed, worker = policy.estimate_working_set(workload)
    assert fixed == 160000
    assert worker == 21760
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(workload, _snapshot(), ram_budget_override=181759)
    assert workload.block_size == 10


def test_cuda_requires_known_vram_and_accounts_for_fixed_model():
    workload = _workload(algorithm='stackmffv3', parallel_layer='native',
                         fixed_vram_bytes=GiB, per_worker_vram_bytes=GiB)
    cuda = _snapshot(device_kind="CUDA", free_vram=4 * GiB, total_vram=8 * GiB)
    plan = policy.plan_execution(workload, cuda, user_threads=3)
    assert (plan.workers, plan.native_threads) == (1, 3)
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(workload, replace(cuda, free_vram=2 * GiB))
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(workload, replace(cuda, free_vram=0))


def test_ai_requires_explicit_estimate():
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(policy.Workload(algorithm='stackmffv3', frames=2,
                                               height=20, width=30), _snapshot())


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


def test_heavy_job_contention_holds_until_outermost_owner_exits():
    waiting, entered = threading.Event(), threading.Event()
    def contender():
        with policy.heavy_job(lambda: waiting.set() or False):
            entered.set()
    with policy.heavy_job():
        with policy.heavy_job():
            call = _thread_call(contender)
            assert waiting.wait(2)
            assert not entered.wait(0.1)
        assert not entered.wait(0.1)
    _result(call)
    assert entered.is_set()


def test_waiting_cancellation_does_not_enter_or_release_running_owner():
    waiting, cancelled, entered = threading.Event(), threading.Event(), threading.Event()
    def waiter():
        def should_cancel():
            waiting.set()
            return cancelled.is_set()
        with policy.heavy_job(should_cancel):
            entered.set()
    with policy.heavy_job():
        call = _thread_call(waiter)
        assert waiting.wait(2)
        cancelled.set()
        with pytest.raises(RegistrationCancelled):
            _result(call)
        assert not entered.is_set()
        next_call = _thread_call(lambda: _enter(entered))
        assert not entered.wait(0.1)
    _result(next_call)
    assert entered.is_set()


def _enter(event):
    with policy.heavy_job():
        event.set()


def test_heavy_job_releases_on_exception_and_preentry_cancellation():
    with pytest.raises(RuntimeError, match="native failure"):
        with policy.heavy_job():
            with policy.heavy_job():
                raise RuntimeError("native failure")
    with pytest.raises(RegistrationCancelled):
        with policy.heavy_job(lambda: True):
            pytest.fail("cancelled work was admitted")
    entered = threading.Event()
    _result(_thread_call(lambda: _enter(entered)))
    assert entered.is_set()


def test_wait_diagnostic_failure_does_not_block_later_jobs(monkeypatch):
    lock = threading.RLock()
    waited = threading.Event()
    checks = 0
    monkeypatch.setattr(policy, '_HEAVY_JOB_LOCK', lock)

    def should_cancel():
        nonlocal checks
        checks += 1
        if checks >= 2:
            waited.set()
        return False

    def fail_log(*args, **kwargs):
        raise MemoryError('diagnostic allocation failed')

    monkeypatch.setattr(policy, 'log_debug', fail_log)

    def waiter():
        with policy.heavy_job(should_cancel):
            pytest.fail('work should not start after the diagnostic fails')

    with lock:
        call = _thread_call(waiter)
        assert waited.wait(2), 'waiter never encountered lock contention'
    with pytest.raises(MemoryError, match='diagnostic allocation failed'):
        _result(call)

    acquired = lock.acquire(timeout=1)
    try:
        assert acquired, 'later jobs could not acquire the heavy-job lock'
    finally:
        if acquired:
            lock.release()


def test_cancellation_after_acquiring_lease_releases_it():
    checks = iter((False, True))
    with pytest.raises(RegistrationCancelled):
        with policy.heavy_job(lambda: next(checks)):
            pytest.fail("work started after cancellation at admission")
    entered = threading.Event()
    _result(_thread_call(lambda: _enter(entered)))
    assert entered.is_set()


def _files(monkeypatch, contents):
    def fake_open(path, *args, **kwargs):
        if str(path) not in contents:
            raise FileNotFoundError(path)
        return io.StringIO(contents[str(path)])
    monkeypatch.setattr("builtins.open", fake_open)


def test_linux_affinity_counts_smt_siblings_once(monkeypatch):
    _files(monkeypatch, {"/proc/cpuinfo":
        "processor : 0\nphysical id : 0\ncore id : 0\n\n"
        "processor : 1\nphysical id : 0\ncore id : 0\n\n"
        "processor : 2\nphysical id : 0\ncore id : 1\n\n"
        "processor : 3\nphysical id : 1\ncore id : 0"})
    monkeypatch.setattr(platform_utils.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    assert platform_utils._linux_physical_cores() == 1
    monkeypatch.setattr(platform_utils.os, "sched_getaffinity", lambda pid: {1, 3}, raising=False)
    assert platform_utils._linux_physical_cores() == 2


def test_windows_topology_respects_affinity_and_hybrid_cores():
    pointer = struct.calcsize("P")
    def record(mask):
        body = bytes(22) + struct.pack("<H", 1)
        body += mask.to_bytes(pointer, "little") + bytes(8)
        return struct.pack("<II", 0, len(body) + 8) + body
    raw = record(0b11) + record(0b1100) + record(0b10000)
    assert platform_utils._windows_core_records(raw) == 3
    assert platform_utils._windows_core_records(raw, 0b11, 0) == 1
    assert platform_utils._windows_core_records(raw, 0b10010, 0) == 2
    assert platform_utils._windows_core_records(raw[:-1]) == 0


def test_cgroup_v2_nested_quota_uses_tightest_parent(monkeypatch):
    _files(monkeypatch, {
        "/proc/self/cgroup": "0::/tenant/job\n",
        "/proc/self/mountinfo": "30 20 0:27 /tenant /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
        "/sys/fs/cgroup/job/cpu.max": "350000 100000\n",
        "/sys/fs/cgroup/cpu.max": "150000 100000\n",
    })
    assert platform_utils._linux_cpu_quota() == 1.5


def test_cgroup_v1_quota_and_unlimited_parent(monkeypatch):
    _files(monkeypatch, {
        "/proc/self/cgroup": "4:cpu,cpuacct:/job\n",
        "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup/cpu rw - cgroup cgroup rw,cpu,cpuacct\n",
        "/sys/fs/cgroup/cpu/job/cpu.cfs_quota_us": "250000",
        "/sys/fs/cgroup/cpu/job/cpu.cfs_period_us": "100000",
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1",
        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000",
    })
    assert platform_utils._linux_cpu_quota() == 2.5


def test_cpu_probe_rechecks_limits_and_marks_unknown_topology(monkeypatch):
    monkeypatch.setattr(platform_utils, "is_windows", lambda: False)
    monkeypatch.setattr(platform_utils, "is_linux", lambda: True)
    monkeypatch.setattr(platform_utils.os, "cpu_count", lambda: 20)
    monkeypatch.setattr(platform_utils, "_affinity_cpu_count", lambda: 8)
    monkeypatch.setattr(platform_utils, "_linux_physical_cores", lambda: 6)
    monkeypatch.setattr(platform_utils, "_linux_cpu_quota", lambda: 2.5)
    assert platform_utils.cpu_limits() == (2, 8, 2.5, True)
    monkeypatch.setattr(platform_utils, "_linux_cpu_quota", lambda: 0)
    assert platform_utils.cpu_limits() == (6, 8, 0, True)
    monkeypatch.setattr(platform_utils, "_linux_physical_cores", lambda: 0)
    assert platform_utils.cpu_limits() == (1, 8, 0, False)


def test_linux_available_memory_is_bounded_by_cgroup_occupancy(monkeypatch):
    monkeypatch.setattr(memory.sys, "platform", "linux")
    _files(monkeypatch, {
        "/proc/meminfo": "MemTotal: 16777216 kB\nMemAvailable: 8388608 kB\n",
        "/proc/self/cgroup": "0::/job\n",
        "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
        "/sys/fs/cgroup/job/memory.max": str(4 * GiB),
        "/sys/fs/cgroup/job/memory.current": str(3 * GiB),
        "/sys/fs/cgroup/memory.max": "max",
    })
    assert memory._posix_memory() == (GiB, 4 * GiB)


def test_missing_memory_availability_is_never_invented(monkeypatch):
    monkeypatch.setattr(memory.sys, "platform", "linux")
    _files(monkeypatch, {"/proc/meminfo": "MemTotal: 8388608 kB\n"})
    assert memory.available_memory_bytes() == 0
    assert memory.total_memory_bytes() == 8 * GiB


def test_cgroup_path_cache_observes_migration_mounts_and_read_failure(monkeypatch):
    files = {
        "/proc/self/cgroup": "0::/job\n",
        "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
    }
    _files(monkeypatch, files)
    paths = platform_utils._linux_cgroup_paths
    parser = platform_utils._parse_linux_cgroup_paths
    parser.cache_clear()
    assert list(paths("memory")) == [
        ("/sys/fs/cgroup/job", "cgroup2"), ("/sys/fs/cgroup", "cgroup2")]
    assert list(paths("memory")) == list(paths("memory"))
    assert parser.cache_info().hits == 2
    files["/proc/self/cgroup"] = "0::/other\n"
    assert list(paths("memory"))[0] == ("/sys/fs/cgroup/other", "cgroup2")
    files["/proc/self/mountinfo"] = (
        "30 20 0:27 / /new/mount rw - cgroup2 cgroup rw\n")
    assert list(paths("memory"))[0] == ("/new/mount/other", "cgroup2")
    del files["/proc/self/cgroup"]
    assert list(paths("memory")) == []


def test_cgroup_names_keep_non_newline_line_boundary_characters(monkeypatch):
    _files(monkeypatch, {
        "/proc/self/cgroup": "0::/job\x0cone/part\u2028two\n",
        "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
    })
    assert list(platform_utils._linux_cgroup_paths("memory")) == [
        ("/sys/fs/cgroup/job\x0cone/part\u2028two", "cgroup2"),
        ("/sys/fs/cgroup/job\x0cone", "cgroup2"),
        ("/sys/fs/cgroup", "cgroup2")]


def test_cached_cgroup_paths_keep_limits_and_occupancy_live(monkeypatch):
    files = {
        "/proc/self/cgroup": "0::/\n",
        "/proc/self/mountinfo": "30 20 0:27 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n",
        "/sys/fs/cgroup/memory.max": str(4 * GiB),
        "/sys/fs/cgroup/memory.current": str(GiB),
        "/sys/fs/cgroup/cpu.max": "200000 100000",
    }
    _files(monkeypatch, files)
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (3 * GiB, 4 * GiB)
    assert platform_utils._linux_cpu_quota() == 2
    files["/sys/fs/cgroup/memory.current"] = str(3 * GiB)
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (GiB, 4 * GiB)
    files["/sys/fs/cgroup/memory.max"] = str(2 * GiB)
    files["/sys/fs/cgroup/cpu.max"] = "100000 100000"
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (0, 2 * GiB)
    assert platform_utils._linux_cpu_quota() == 1
    del files["/sys/fs/cgroup/memory.current"]
    assert memory._linux_memory_limit(8 * GiB, 16 * GiB) == (0, 2 * GiB)


@pytest.mark.parametrize("kind", ["ROCM", "XPU"])
def test_rocm_and_xpu_require_known_vram_like_cuda(kind):
    workload = _workload(algorithm='stackmffv3', parallel_layer='native',
                         fixed_vram_bytes=GiB, per_worker_vram_bytes=0)
    snapshot = _snapshot(device_kind=kind, free_vram=4 * GiB, total_vram=8 * GiB)
    plan = policy.plan_execution(workload, snapshot, user_threads=3)
    assert (plan.workers, plan.native_threads) == (1, 3)
    assert plan.device_kind == kind
    assert plan.vram_budget > 0
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_execution(workload, replace(snapshot, free_vram=0,
                                                total_vram=0))


def test_probe_resources_reads_rocm_and_xpu_memory_but_not_mps(monkeypatch):
    class Cuda:
        def is_available(self):
            return True

        def mem_get_info(self):
            return (2 * GiB, 8 * GiB)

    class Xpu:
        def is_available(self):
            return True

        def mem_get_info(self):
            return (3 * GiB, 12 * GiB)

    fake = SimpleNamespace(cuda=Cuda(), xpu=Xpu(),
                           version=SimpleNamespace(hip=None))
    monkeypatch.setattr(policy.torch_backend, "loaded_torch", lambda: fake)
    monkeypatch.setattr(policy.torch_backend, "_XPU_AVAILABLE", True)
    rocm = policy.probe_resources("ROCM")
    assert (rocm.device_kind, rocm.free_vram, rocm.total_vram) == (
        "ROCM", 2 * GiB, 8 * GiB)
    xpu = policy.probe_resources("XPU")
    assert (xpu.device_kind, xpu.free_vram, xpu.total_vram) == (
        "XPU", 3 * GiB, 12 * GiB)
    mps = policy.probe_resources("MPS")
    assert (mps.free_vram, mps.total_vram) == (0, 0)


def test_unknown_device_memory_never_becomes_a_zero_budget_approval(monkeypatch):
    class UnreadableCuda:
        def is_available(self):
            return True

        def mem_get_info(self):
            raise RuntimeError("driver query failed")

    class XpuWithoutMemoryQuery:
        def is_available(self):
            return True

    fake = SimpleNamespace(cuda=UnreadableCuda(),
                           xpu=XpuWithoutMemoryQuery(),
                           version=SimpleNamespace(hip=None))
    monkeypatch.setattr(policy.torch_backend, "loaded_torch", lambda: fake)
    monkeypatch.setattr(policy.torch_backend, "_XPU_AVAILABLE", True)
    snapshot = policy.probe_resources("XPU")
    assert snapshot.free_vram == 0 and not snapshot.vram_known
    workload = _workload(algorithm='stackmffv3', parallel_layer='native',
                         fixed_vram_bytes=1)
    with pytest.raises(policy.ResourceLimitError,
                       match="Insufficient or unknown"):
        policy.plan_execution(workload, snapshot)


def test_neural_tiles_admit_decoder_and_future_cache_growth():
    mib = 1024 ** 2
    snapshot = _snapshot(total_ram=4 * GiB, available_ram=GiB + 2 * mib)
    options = dict(snapshot=snapshot)
    args = (2, 64, 64, 3, 64, 'CPU', lambda *args: 0)
    assert policy.plan_neural_tiles(*args, **options)[0] == 64
    for decode, cache in ((2 * mib, 0), (0, 2 * mib), (mib, mib)):
        with pytest.raises(policy.ResourceLimitError):
            policy.plan_neural_tiles(*args, source_resolution_bytes=decode,
                                      source_cache_bytes=cache, **options)


@pytest.mark.parametrize('total_vram, reason', [
    (0, 'free GPU memory could not be read'),
    (2 * GiB, 'VRAM needs'),
])
def test_tiled_cpu_fallback_explains_missing_or_exhausted_vram(total_vram, reason):
    from fusion_methods.neural_runtime import estimate_linear_inference_bytes

    snapshot = _snapshot(device_kind='DIRECTML', free_vram=0, total_vram=total_vram)
    block, plan = policy.plan_neural_tiles(
        3, 256, 192, 3, 128, 'DIRECTML', estimate_linear_inference_bytes, snapshot=snapshot)
    assert (block, plan.device_kind) == (128, 'CPU')
    assert reason in plan.device_fallback


def test_explicit_source_resolution_replaces_legacy_directory_estimate():
    mib = 1024 ** 2
    snapshot = _snapshot(total_ram=4 * GiB, available_ram=GiB + 2 * mib)
    args = (2, 64, 64, 3, 64, 'CPU', lambda *args: 0)
    block, _plan = policy.plan_neural_tiles(
        *args, snapshot=snapshot, directory=True,
        source_resolution_bytes=mib, source_cache_bytes=224 * 1024)
    assert block == 64
    with pytest.raises(policy.ResourceLimitError):
        policy.plan_neural_tiles(
            *args, snapshot=snapshot, directory=True,
            source_resolution_bytes=mib + 64 * 1024,
            source_cache_bytes=224 * 1024)


@pytest.mark.parametrize('aspect,expected', [(1, (4100, 6200)), (2, (4100, 12400)),
                                              (0.5, (4100, 12400))])
def test_raw_sensor_geometry_and_workspace(aspect, expected):
    sizes = SimpleNamespace(width=6000, height=4000, raw_width=6200,
                            raw_height=4100, pixel_aspect=aspect)
    height, width = policy.raw_sensor_shape(sizes)
    assert (height, width) == expected
    assert policy.raw_decode_bytes(width, height, 144_000_000, 100) == width * height * 16 + 144_000_100


@pytest.mark.parametrize('aspect', [0, -1, float('nan'), float('inf')])
def test_raw_sensor_rejects_invalid_aspect(aspect):
    sizes = SimpleNamespace(width=2, height=2, raw_width=2, raw_height=2, pixel_aspect=aspect)
    with pytest.raises(ValueError):
        policy.raw_sensor_shape(sizes)


def test_render_estimate_uses_raw_metadata_and_predicts_v2_cpu_fallback(monkeypatch, tmp_path):
    import numpy as np
    from core.render_preflight import estimate_render_memory
    from core.source_frames import SourceFrame
    from fusion_methods import neural_runtime

    # No file on disk: the descriptor retains the scale, sensor shape and encoded size.
    encoded = 50 * 1024 ** 2
    frame = SourceFrame(str(tmp_path / 'frame.nef'), 0, (5504, 8256, 3),
                        np.dtype('uint16'), None, (encoded, 0), raw_sensor_shape=(5520, 8288))
    snapshot = _snapshot(available_ram=18 * GiB, total_ram=32 * GiB,
                         free_vram=0, total_vram=8 * GiB, device_kind='DIRECTML',
                         commit_headroom=12 * GiB, process_commit_headroom=1)
    monkeypatch.setattr(policy, 'probe_resources', lambda kind: snapshot)
    monkeypatch.setattr(neural_runtime, 'cached_device', lambda: 'DIRECTML')
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('DmlExecutionProvider',))

    estimate = estimate_render_memory([frame] * 57, 'stackmffv2', {}, register=True,
                                      tile_block=1024)
    assert (estimate.width, estimate.height, estimate.frames) == (8256, 5504, 57)
    assert estimate.source_ram == policy.raw_decode_bytes(8288, 5520, frame.nbytes, encoded)
    assert estimate.registration_ram > estimate.source_ram
    assert estimate.gpu_fallback and estimate.accelerator == 'DIRECTML'
    assert estimate.vram_required > 0 and estimate.tile < 1024
    assert estimate.whole_ram > estimate.fusion_ram and not estimate.ram_short
    assert policy.ram_ceiling(estimate.snapshot) == 12 * GiB


@pytest.mark.parametrize('algorithm', ['stackmff', 'stackmffv3'])
@pytest.mark.parametrize('limited_device', ['CPU', 'DIRECTML'])
def test_render_estimate_tiles_v1_v3_under_memory_pressure(monkeypatch, algorithm, limited_device):
    import numpy as np
    from core.render_preflight import estimate_render_memory
    from fusion_methods import neural_runtime

    pressure = _snapshot(commit_headroom=100 * 1024 ** 2 if limited_device == 'CPU' else None,
                         free_vram=0, total_vram=8 * GiB, device_kind=limited_device)
    monkeypatch.setattr(policy, 'probe_resources', lambda _kind: pressure)
    monkeypatch.setattr(neural_runtime, 'cached_device', lambda: limited_device)
    monkeypatch.setattr(neural_runtime, '_AVAILABLE_PROVIDERS', ('DmlExecutionProvider',))
    frames = [np.zeros((512, 512), dtype=np.uint8)] * 3
    options = dict(tile_block=128, tile_threshold=1024)

    whole = estimate_render_memory(frames, algorithm, {}, tile_enabled=False, **options)
    tiled = estimate_render_memory(frames, algorithm, {}, **options)

    assert whole.tile == 0
    assert 0 < tiled.tile <= 128
    assert tiled.fusion_ram < tiled.whole_ram and not tiled.ram_short
    assert tiled.device == 'CPU'
    assert tiled.gpu_fallback == (limited_device == 'DIRECTML')


@pytest.mark.parametrize('algorithm', ['guided_filter', 'gfgfgf', 'dct', 'dtcwt'])
def test_render_estimate_fits_classical_tiles_under_memory_pressure(monkeypatch, algorithm):
    import numpy as np
    from core.render_preflight import estimate_render_memory

    snapshot = _snapshot(commit_headroom=2 * 1024 ** 2)
    monkeypatch.setattr(policy, 'probe_resources', lambda _kind: snapshot)
    frames = [np.zeros((768, 768, 3), dtype=np.uint8)] * 3
    whole = estimate_render_memory(frames, algorithm, {}, tile_enabled=False, tile_block=384)
    tiled = estimate_render_memory(frames, algorithm, {}, tile_block=384)

    assert whole.tile == 0 and whole.ram_short
    assert 64 <= tiled.tile < 384 and not tiled.ram_short
    assert tiled.fusion_ram < tiled.whole_ram


def test_render_estimate_tracks_preview_and_roi_working_geometry(monkeypatch):
    import numpy as np
    from core.render_preflight import estimate_render_memory

    frames = [np.zeros((600, 800, 3), dtype=np.uint8)] * 3
    monkeypatch.setattr(policy, 'probe_resources', lambda kind: _snapshot())
    preview = estimate_render_memory(frames, 'guided_filter', {}, preview=True)
    roi = estimate_render_memory(frames, 'guided_filter', {}, roi=(720, 550, 100, 100))
    assert (preview.width, preview.height) == (400, 300)
    assert (roi.width, roi.height) == (80, 50)
    assert 0 < roi.fusion_ram < preview.fusion_ram


def test_desktop_reserve_zero_ceiling_explains_os_ram_reserve_and_next_steps(monkeypatch):
    """Observed 2.1.2 scenario: ~8 MiB request, 1.65 GiB OS RAM, 2.35 GiB reserve, 5.8 GiB commit."""
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', 'en')
    mib = 1024 ** 2
    total_ram = int(15.67 * GiB)
    available_ram = int(1.65 * GiB)
    commit_headroom = int(5.8 * GiB)
    snapshot = _snapshot(
        available_ram=available_ram,
        total_ram=total_ram,
        commit_headroom=commit_headroom,
    )
    assert policy.ram_ceiling(snapshot) == 0

    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(8 * mib, snapshot)

    text = str(caught.value)
    assert '8 MB' in text
    assert '0 MB' in text
    assert '1.65 GB' in text
    assert '2.35 GB' in text
    assert 'reserve' in text.lower()
    assert 'close other applications' in text.lower()
    assert 'retry' in text.lower()
    assert 'page file' not in text.lower()
    assert caught.value.admission == {
        'resource_status': 'insufficient',
        'required_bytes': 8 * mib,
        'available_ram_bytes': available_ram,
        'total_ram_bytes': total_ram,
        'available_commit_bytes': commit_headroom,
        'ram_ceiling': 0,
    }

    # Positive but reserve-tightened physical ceiling also distinguishes OS RAM from usable headroom.
    tight_physical = _snapshot(
        available_ram=int(2.50 * GiB),
        total_ram=total_ram,
        commit_headroom=commit_headroom,
    )
    assert 0 < policy.ram_ceiling(tight_physical) < 200 * mib
    with pytest.raises(policy.ResourceLimitError) as tight_caught:
        policy.require_memory(200 * mib, tight_physical)
    tight_text = str(tight_caught.value)
    assert '200 MB' in tight_text
    assert '153 MB' in tight_text
    assert '2.50 GB' in tight_text
    assert '2.35 GB' in tight_text
    assert 'allocate 0 MB' not in tight_text
    assert 'close other applications' in tight_text.lower()


def test_commit_limited_admission_explains_commit_and_process_limits(monkeypatch):
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', 'en')
    mib = 1024 ** 2

    # Zero system commit headroom while plenty of physical RAM is reported available.
    zero_commit = _snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=0)
    assert policy.ram_ceiling(zero_commit) == 0
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(8 * mib, zero_commit)
    text = str(caught.value)
    assert '8 MB' in text
    assert '0 MB' in text
    assert '8.00 GB' in text
    assert 'commit' in text.lower()
    assert 'page file' in text.lower()
    assert 'reserves' not in text.lower()

    # Tight positive system commit headroom.
    tight_commit = _snapshot(available_ram=8 * GiB, total_ram=16 * GiB,
                             commit_headroom=512 * mib)
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(GiB, tight_commit)
    text = str(caught.value)
    assert '1.00 GB' in text
    assert '512 MB' in text
    assert '8.00 GB' in text
    assert 'commit' in text.lower()
    assert 'page file' in text.lower()

    # Process commit limit tighter than system commit and physical RAM.
    process_limited = _snapshot(available_ram=8 * GiB, total_ram=16 * GiB,
                                commit_headroom=8 * GiB, process_commit_headroom=0)
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(8 * mib, process_limited)
    text = str(caught.value)
    assert '8 MB' in text
    assert '0 MB' in text
    assert '8.00 GB' in text
    assert 'process' in text.lower()
    assert 'restart' in text.lower()

    # Explicit user_limit / active budget cap tighter than detected headroom.
    ample = _snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=8 * GiB)
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(6 * mib, ample, user_limit=3 * mib)
    text = str(caught.value)
    assert 'Insufficient memory: need 6 MB' in text
    assert '3 MB' in text
    assert 'active memory limit' in text.lower()


def test_unavailable_memory_measurement_explains_missing_reading(monkeypatch):
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', 'en')
    for unknown in (
        policy.ResourceSnapshot(available_ram=0, total_ram=16 * GiB),
        policy.ResourceSnapshot(available_ram=0, total_ram=0),
    ):
        with pytest.raises(policy.ResourceLimitError) as caught:
            policy.require_memory(8 * 1024 ** 2, unknown)
        text = str(caught.value)
        assert 'could not be determined' in text.lower()
        assert 'retry' in text.lower()
        assert '0 MB' not in text
        assert caught.value.admission['resource_status'] == 'unknown'


def test_memory_limit_messages_localize_across_all_supported_locales(monkeypatch):
    import builtins
    import re
    from locales import trans

    mib = 1024 ** 2
    scenarios = [
        (8 * mib, _snapshot(available_ram=int(1.65 * GiB), total_ram=int(15.67 * GiB),
                            commit_headroom=int(5.8 * GiB)), None, ('8 MB', '0 MB', '1.65 GB', '2.35 GB')),
        (200 * mib, _snapshot(available_ram=int(2.50 * GiB), total_ram=int(15.67 * GiB),
                              commit_headroom=int(5.8 * GiB)), None, ('200 MB', '2.50 GB', '2.35 GB')),
        (8 * mib, _snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=0),
         None, ('8 MB', '0 MB', '8.00 GB')),
        (8 * mib, _snapshot(available_ram=8 * GiB, total_ram=16 * GiB, commit_headroom=8 * GiB,
                            process_commit_headroom=0), None, ('8 MB', '0 MB', '8.00 GB')),
        (6 * mib, _snapshot(available_ram=8 * GiB, total_ram=16 * GiB), 3 * mib, ('6 MB', '3 MB')),
        (8 * mib, policy.ResourceSnapshot(available_ram=0, total_ram=0), None, ()),
    ]

    english_messages = []
    monkeypatch.setattr(trans, 'current_lang', 'en')
    for req, snap, limit, tokens in scenarios:
        with pytest.raises(policy.ResourceLimitError) as caught:
            policy.require_memory(req, snap, user_limit=limit)
        msg = str(caught.value)
        assert not re.search(r'\{[A-Za-z_][A-Za-z0-9_]*\}', msg)
        for token in tokens:
            assert token in msg
        english_messages.append(msg)

    for code in trans.PACK_ORDER:
        if code == 'en':
            continue
        monkeypatch.setattr(trans, 'current_lang', code)
        for idx, (req, snap, limit, tokens) in enumerate(scenarios):
            with pytest.raises(policy.ResourceLimitError) as caught:
                policy.require_memory(req, snap, user_limit=limit)
            msg = str(caught.value)
            assert msg and msg != english_messages[idx], f'{code} scenario {idx} fell back to English'
            assert not re.search(r'\{[A-Za-z_][A-Za-z0-9_]*\}', msg), f'{code} unformatted placeholder: {msg}'
            for token in tokens:
                assert token in msg, f'{code} missing {token!r} in {msg!r}'

    # Headless fallback when locales cannot be imported still yields actionable English.
    original_import = builtins.__import__

    def without_locales(name, *args, **kwargs):
        if name == 'locales' or name.startswith('locales.'):
            raise ImportError('locales unavailable')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', without_locales)
    with pytest.raises(policy.ResourceLimitError) as caught:
        policy.require_memory(scenarios[0][0], scenarios[0][1])
    fallback_msg = str(caught.value)
    assert fallback_msg == english_messages[0]


@pytest.mark.parametrize('lang,expected_snippet', [
    ('en', 'reserves'),
    ('zh', '桌面预留'),
])
def test_stack_import_surfaces_localized_zero_ceiling_explanation(
        qapp, tmp_path, monkeypatch, lang, expected_snippet):
    from PIL import Image
    from core.image_loader import ImageStackLoader
    from core.workers import StackLoadWorker
    from locales import trans

    monkeypatch.setattr(trans, 'current_lang', lang)
    img_path = tmp_path / 'frame_001.png'
    Image.new('RGB', (128, 128), color=(40, 80, 120)).save(img_path)

    # Controlled OS memory reading independent of the test machine's free RAM:
    # 1.65 GiB available physical RAM, 15.67 GiB total (~2.35 GiB reserve), 5.8 GiB commit headroom.
    monkeypatch.setattr(
        memory,
        'admission_memory_bytes',
        lambda: (int(1.65 * GiB), int(15.67 * GiB), int(5.8 * GiB), None),
    )
    monkeypatch.setattr(memory, 'process_rss_bytes', lambda: 0)

    results = []
    worker = StackLoadWorker(ImageStackLoader(), filepaths=[str(img_path)], thread_count=1)
    worker.finished_load.connect(lambda ok, msg, imgs, names: results.append((ok, msg, imgs, names)))
    worker.run()

    assert len(results) == 1
    ok, msg, imgs, names = results[0]
    assert ok is False
    assert imgs == [] and names == []
    assert '0 MB' in msg
    assert '1.65 GB' in msg
    assert '2.35 GB' in msg
    assert expected_snippet in msg.lower() if lang == 'en' else expected_snippet in msg
