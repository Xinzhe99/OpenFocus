"""High-spec workstation stability: thread caps, multi-group topology, budgets."""
import ctypes
import os
import struct
from types import SimpleNamespace

import pytest

from core import resource_policy as policy
from fusion_methods import _openfocus_gpu_base as gpu_base
from utils import diagnostics, platform_utils, runtime_limits

GiB = 1024 ** 3
MiB = 1024 ** 2


def _clear_native_env(monkeypatch):
    monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    for name in runtime_limits.NATIVE_THREAD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("cpu_count", [128, 256])
def test_configure_native_thread_env_caps_large_hosts(monkeypatch, cpu_count):
    _clear_native_env(monkeypatch)
    cap = runtime_limits.configure_native_thread_env(cpu_count=cpu_count)
    assert cap == runtime_limits.DEFAULT_NATIVE_THREAD_CAP == 32
    assert os.environ["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    for name in runtime_limits.NATIVE_THREAD_ENV_VARS:
        assert os.environ[name] == "32"


def test_configure_native_thread_env_preserves_overrides_and_scales_down(monkeypatch):
    _clear_native_env(monkeypatch)
    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "12")
    monkeypatch.setenv("KMP_DUPLICATE_LIB_OK", "FALSE")
    cap = runtime_limits.configure_native_thread_env(cpu_count=256)
    assert cap == 32
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "12"
    assert os.environ["KMP_DUPLICATE_LIB_OK"] == "FALSE"
    assert os.environ["MKL_NUM_THREADS"] == "32"

    _clear_native_env(monkeypatch)
    assert runtime_limits.configure_native_thread_env(cpu_count=8) == 8
    assert os.environ["OMP_THREAD_LIMIT"] == "8"
    _clear_native_env(monkeypatch)
    assert runtime_limits.configure_native_thread_env(max_threads=64, cpu_count=96) == 64
    assert os.environ["VECLIB_MAXIMUM_THREADS"] == "64"


def _windows_core_record(entries, pointer_size):
    payload = bytes(22) + struct.pack("<H", len(entries))
    for group, mask in entries:
        payload += int(mask).to_bytes(pointer_size, "little")
        payload += struct.pack("<H", group) + bytes(6)
    return struct.pack("<II", 0, len(payload) + 8) + payload


def _multi_group_core_buffer():
    pointer = struct.calcsize("P")
    # 32 physical cores in group 0 and 32 in group 1. Records carry both
    # GROUP_AFFINITY slots, with a zero mask for the absent group.
    records = [_windows_core_record([(0, 0b1), (1, 0)], pointer) for _ in range(32)]
    records += [_windows_core_record([(0, 0), (1, 0b1)], pointer) for _ in range(32)]
    return b"".join(records)


def test_windows_core_records_multi_group_and_single_group_regression():
    multi = _multi_group_core_buffer()
    assert platform_utils._windows_core_records(multi, allowed_groups={0, 1}) == 64
    assert platform_utils._windows_core_records(multi, allowed_groups={0}) == 32
    assert platform_utils._windows_core_records(multi, allowed_groups={1}) == 32
    assert platform_utils._windows_core_records(multi, allowed_groups=set()) == 0

    pointer = struct.calcsize("P")
    # One record present in both allowed groups is still one physical core.
    shared = _windows_core_record([(0, 0b1), (1, 0b1)], pointer)
    assert platform_utils._windows_core_records(shared, allowed_groups={0, 1}) == 1

    single = b"".join((
        _windows_core_record([(0, 0b11)], pointer),
        _windows_core_record([(0, 0b1100)], pointer),
        _windows_core_record([(0, 0b10000)], pointer),
    ))
    assert platform_utils._windows_core_records(single) == 3
    assert platform_utils._windows_core_records(single, 0b11, 0) == 1
    assert platform_utils._windows_core_records(single, 0b10010, 0) == 2
    assert platform_utils._windows_core_records(single[:-1]) == 0


def test_windows_multi_group_affinity_and_cpu_limits_never_collapse_to_one(monkeypatch):
    real_affinity_cpu_count = platform_utils._affinity_cpu_count
    multi = _multi_group_core_buffer()
    monkeypatch.setattr(platform_utils, "is_windows", lambda: True)
    monkeypatch.setattr(platform_utils, "is_linux", lambda: False)
    monkeypatch.setattr(platform_utils, "is_macos", lambda: False)
    monkeypatch.setattr(platform_utils, "_windows_process_group_affinities", lambda: None)
    monkeypatch.setattr(platform_utils, "_windows_active_processor_count", lambda: 128)
    monkeypatch.setattr(platform_utils.os, "sched_getaffinity", lambda *_: (_ for _ in ()).throw(AttributeError()),
                        raising=False)
    assert platform_utils._affinity_cpu_count() == 128

    monkeypatch.setattr(platform_utils.os, "cpu_count", lambda: 128)
    monkeypatch.setattr(platform_utils, "_affinity_cpu_count", lambda: 128)
    monkeypatch.setattr(platform_utils, "_windows_active_group_ids", lambda: {0, 1})
    monkeypatch.setattr(platform_utils, "_windows_physical_cores",
                        lambda: platform_utils._windows_core_records(multi, allowed_groups={0, 1}))
    assert platform_utils.cpu_limits() == (64, 128, 0, True)

    # Restricted single-group processes keep their process affinity mask.
    monkeypatch.setattr(platform_utils, "_affinity_cpu_count", real_affinity_cpu_count)
    monkeypatch.setattr(platform_utils, "_windows_process_group_affinities", lambda: {0})
    monkeypatch.setattr(platform_utils, "_windows_affinity", lambda: (0b1111, 0))
    assert platform_utils._affinity_cpu_count() == 4


def test_windows_process_group_affinity_helper_queries_kernel(monkeypatch):
    groups = [1]
    fail_first = [False]

    class _FakeKernel:
        def __init__(self):
            self.GetCurrentProcess = lambda: 123
            self.GetProcessGroupAffinity = lambda handle, count_ptr, array_ptr: self._affinity(
                handle, count_ptr, array_ptr)

        def _affinity(self, _handle, count_ptr, array_ptr):
            count = ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_ushort))
            if array_ptr is None:
                count[0] = len(groups)
                if len(groups) > 1:
                    fail_first[0] = True
                    return 0
                return 1
            arr = ctypes.cast(array_ptr, ctypes.POINTER(ctypes.c_ushort))
            for index, group in enumerate(groups):
                arr[index] = group
            count[0] = len(groups)
            return 1

    fake = _FakeKernel()
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: fake, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 122, raising=False)
    assert platform_utils._windows_process_group_affinities() == {1}
    groups[:] = [0, 1]
    assert platform_utils._windows_process_group_affinities() is None
    assert fail_first[0] is True


def _high_spec_snapshot(total_gib, logical_cpus):
    total = total_gib * GiB
    return policy.ResourceSnapshot(
        available_ram=total, total_ram=total,
        physical_cores=max(2, logical_cpus // 2), logical_cpus=logical_cpus,
    )


@pytest.mark.parametrize("total_gib, logical_cpus", [
    (256, 64), (256, 128), (256, 256), (512, 64), (512, 128), (512, 256),
])
def test_resource_policy_high_core_and_high_ram_bounds(monkeypatch, total_gib, logical_cpus):
    snapshot = _high_spec_snapshot(total_gib, logical_cpus)
    total = snapshot.total_ram

    assert policy.MAX_AUTO_CPU_CAPACITY == 32
    assert policy.cpu_capacity(snapshot, policy.PREFERENCE_MAXIMUM) == 32
    assert policy.cpu_capacity(snapshot, policy.PREFERENCE_BALANCED) == 25
    assert policy.cpu_capacity(snapshot, policy.PREFERENCE_RESPONSIVE) == 16

    reserve = min(max(policy.RESERVE_BYTES, int(policy.RESERVE_RATIO * total)), policy.RESERVE_CAP_BYTES)
    reserve = min(reserve, snapshot.available_ram // 2)
    ceiling = snapshot.available_ram - reserve
    budget = min(int(policy.BUDGET_RATIO * snapshot.available_ram), ceiling)
    assert policy.ram_ceiling(snapshot) == ceiling
    assert policy.ram_budget(snapshot) == budget
    assert policy.frame_ram_budget(snapshot) == 2 * GiB

    monkeypatch.setattr(policy, "probe_memory", lambda: snapshot)
    process = policy.make_process_budget(snapshot=snapshot)
    assert (process.comfortable_ram, process.maximum_ram, process.frame_ram) == (budget, ceiling, 2 * GiB)

    workload = policy.Workload(algorithm="guided_filter", frames=200,
                               height=64, width=64, fixed_bytes=256 * MiB,
                               per_worker_bytes=64 * MiB, outer_tasks=200)
    for preference in policy.PREFERENCES:
        plan = policy.plan_execution(workload, snapshot, preference=preference, user_threads=256)
        assert plan.workers == policy.cpu_capacity(snapshot, preference) <= policy.MAX_AUTO_CPU_CAPACITY
        assert plan.max_in_flight == plan.workers
    capped_plan = policy.plan_execution(workload, snapshot, user_threads=256)
    assert capped_plan.workers == policy.cpu_capacity(snapshot, policy.PREFERENCE_DEFAULT) == 32

    comfortable_request = min(100 * GiB, budget)
    assert policy.require_memory(comfortable_request, snapshot) == budget
    if ceiling > budget:
        over_budget = min(ceiling, budget + GiB)
        assert policy.require_memory(over_budget, snapshot) == over_budget
    with pytest.raises(policy.ResourceLimitError, match="Insufficient memory"):
        policy.require_memory(ceiling + 1, snapshot)


def test_opencl_max_mem_alloc_clamps_unified_high_ram_device(monkeypatch):
    device = SimpleNamespace(
        host_unified_memory=True,
        global_mem_size=256 * GiB,
        max_mem_alloc_size=4 * GiB,
        vendor="Test",
        name="Unified GPU",
    )
    assert gpu_base._device_max_alloc_bytes(device) == 4 * GiB
    assert gpu_base._device_max_alloc_bytes(SimpleNamespace(global_mem_size=256 * GiB)) == 0

    snapshot = policy.ResourceSnapshot(available_ram=256 * GiB, total_ram=256 * GiB)
    host_budget = policy.ram_ceiling(snapshot)
    limit, unified = gpu_base._admit_workspace(
        device, snapshot, host_budget, 0, need=2 * GiB, largest=2 * GiB, label="Unified GPU")
    assert unified is True and limit == 4 * GiB
    with pytest.raises(gpu_base.GpuError, match="device budget"):
        gpu_base._admit_workspace(
            device, snapshot, host_budget, 0, need=6 * GiB, largest=2 * GiB, label="Unified GPU")
    with pytest.raises(gpu_base.GpuError, match="device budget"):
        gpu_base._admit_workspace(
            device, snapshot, host_budget, 0, need=3 * GiB, largest=5 * GiB, label="Unified GPU")

    no_attr = SimpleNamespace(host_unified_memory=True, global_mem_size=8 * GiB)
    limit, _ = gpu_base._admit_workspace(
        no_attr, snapshot, host_budget, 0, need=2 * GiB, largest=2 * GiB, label="Unified GPU")
    assert limit >= 2 * GiB

    monkeypatch.setattr(gpu_base, "_POOL_MAX_BYTES", 64 * GiB)
    monkeypatch.setattr(gpu_base, "_hook", lambda _name, _default: (lambda _dev: (256 * GiB, 256 * GiB)))
    pool = gpu_base._OpenClBufferPool(object(), object(), device)
    assert pool.capacity() == 4 * GiB

    # Discrete GPUs keep full VRAM budget for multi-buffer workspaces while still rejecting single buffers > max_mem_alloc_size.
    discrete = SimpleNamespace(
        host_unified_memory=False, global_mem_size=8 * GiB,
        max_mem_alloc_size=2 * GiB, vendor="Test", name="Discrete GPU",
    )
    monkeypatch.setattr(gpu_base, "_hook", lambda _name, _default: (lambda _dev: (7 * GiB, 8 * GiB)))
    d_limit, d_unified = gpu_base._admit_workspace(
        discrete, snapshot, host_budget, 0, need=3 * GiB, largest=512 * MiB, label="Discrete GPU")
    assert d_unified is False and d_limit == 4 * GiB
    with pytest.raises(gpu_base.GpuError, match="device budget"):
        gpu_base._admit_workspace(
            discrete, snapshot, host_budget, 0, need=3 * GiB, largest=3 * GiB, label="Discrete GPU")


def test_diagnostics_system_facts_reports_cores_and_native_thread_env(monkeypatch):
    monkeypatch.delenv("KMP_DUPLICATE_LIB_OK", raising=False)
    for name in runtime_limits.NATIVE_THREAD_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "16")

    facts = diagnostics.system_facts()
    assert isinstance(facts["physical_cores"], int) and facts["physical_cores"] >= 1
    assert facts["physical_cores"] == platform_utils.physical_core_count()
    assert facts["native_thread_env"] == {"OPENBLAS_NUM_THREADS": "16", "OMP_NUM_THREADS": "8"}
