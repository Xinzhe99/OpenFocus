"""Frame prefetch window budgets and decode ledger reservations."""
from fusion_methods import _frame_prefetch as prefetch_mod


def test_prefetch_window_converges_under_inflight_budget(monkeypatch):
    from core import resource_policy as policy
    monkeypatch.setattr(prefetch_mod.os, 'cpu_count', lambda: 4)
    monkeypatch.setattr(policy, 'frame_ram_budget', lambda snap: 250 * 1024 * 1024)
    kwargs = dict(host_budget=64 * 1024 ** 3, host_staging=0,
                  frame_bytes=100 * 1024 * 1024, count=10)
    assert prefetch_mod.prefetch_window(**kwargs) == 2
    with policy.reserve_decode_bytes(150 * 1024 * 1024):
        assert prefetch_mod.prefetch_window(**kwargs) == 1
        with policy.reserve_decode_bytes(150 * 1024 * 1024):
            assert prefetch_mod.prefetch_window(**kwargs) == 1  # floor: never zero


def test_pool_reserves_item_bytes_in_ledger():
    from core import resource_policy as policy
    observed = []

    def prepare(idx, cancelled):
        observed.append(policy._inflight_decode_bytes())
        return idx

    items = list(prefetch_mod._iter_prefetched_indices(
        range(4), prepare, slots=2, item_bytes=50 * 1024 * 1024))
    assert [key for _, key in items] == [0, 1, 2, 3]
    assert max(observed) >= 50 * 1024 * 1024
    assert policy._inflight_decode_bytes() == 0
