"""Regression tests for verified deep-audit bug fixes across fusion, proxy, and control server."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest


def test_base_frame_image_handles_directory_path_with_deferred_exposure(tmp_path):
    from core.multi_focus_fusion import MultiFocusFusion

    img0 = np.full((16, 16, 3), 80, dtype=np.uint8)
    img1 = np.full((16, 16, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "01.png"), img0)
    cv2.imwrite(str(tmp_path / "02.png"), img1)

    fusion = MultiFocusFusion("openfocus_b", use_gpu=False, base_frame="first")
    out = fusion._base_frame_image(str(tmp_path), exposure_gains=[1.5, 1.0], deferred_exposure=True)
    assert out is not None
    assert out.shape == (16, 16, 3)
    assert out.dtype == np.float32
    assert float(out.mean()) == pytest.approx(120.0, abs=1.5)


def test_stage_borrowed_band_chunks_resumes_from_start_pos():
    from core.multi_focus_fusion import MultiFocusFusion

    fusion = MultiFocusFusion("stackmffv3", use_gpu=False)
    imgs = [np.zeros((16, 16, 3), dtype=np.uint8)] * 2
    tile_coords = [(0, 0, 8, 8), (8, 0, 16, 8), (0, 8, 8, 16), (8, 8, 16, 16)]
    consumed = []

    def consume_tile(idx, coords, crops=None):
        consumed.append(idx)

    def consume_chunk(start_idx, coords_list, crops_list):
        for offset in range(len(coords_list)):
            consumed.append(start_idx + offset)

    plan = SimpleNamespace(ram_budget=64 * 1024 * 1024)
    profile = SimpleNamespace(stage=lambda _name: __import__("contextlib").nullcontext())
    end_pos = fusion._stage_borrowed_band_chunks(
        imgs, tile_coords, len(tile_coords), len(imgs), plan, False,
        None, profile, None, consume_tile, consume_chunk, start_pos=2,
    )
    assert end_pos == 4
    assert consumed == [2, 3]


def test_raw_proxy_handle_exc_reraises_outside_except_block():
    from core.raw_proxy import _handle_proxy_exc
    from core.registration import RegistrationCancelled

    with pytest.raises(RegistrationCancelled):
        _handle_proxy_exc(RegistrationCancelled(), None)


def test_apply_proxy_geometry_ops_guards_tuple_exposure_on_2d_proxy():
    from core.raw_proxy import apply_proxy_geometry_ops

    proxy_2d = np.full((16, 24), 100, dtype=np.uint8)
    payload = SimpleNamespace(gain=(1.1, 1.0, 0.9), normalize=False, preview=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not run")))
    ops = (("exposure", payload, (16, 24)),)
    assert apply_proxy_geometry_ops(proxy_2d, (16, 24), ops) is None


def test_control_server_tracked_start_load_chains_caller_on_finished(qapp):
    from core.control.server import ControlServer

    called = []

    class DummySourceManager:
        _load_worker = None

        @staticmethod
        def _render_blocks_load():
            return False

        @staticmethod
        def _start_load_worker(*args, **kwargs):
            cb = kwargs.get("on_finished")
            if cb is not None:
                cb(None)

    import uuid
    mgr = DummySourceManager()
    orig_start = mgr._start_load_worker
    window = SimpleNamespace(source_manager=mgr)
    server = ControlServer(window, socket_name=f"of-test-chain-{uuid.uuid4().hex[:8]}")
    try:
        server._original_start_load = orig_start
        server._tracked_start_load(on_finished=lambda err: called.append(err))
        assert called == [None]
        assert server._load_finished is True
    finally:
        server.close()


@pytest.mark.parametrize("bad_scale", [0, 0.0, -1, False, True, float("nan"), float("inf")])
def test_control_server_stack_load_rejects_invalid_scale(qapp, bad_scale):
    import uuid
    from core.control.protocol import ControlError
    from core.control.server import ControlServer

    window = SimpleNamespace(source_manager=SimpleNamespace(_load_worker=None))
    server = ControlServer(window, socket_name=f"of-test-scale-{uuid.uuid4().hex[:8]}")
    try:
        with pytest.raises(ControlError, match="scale"):
            server._cmd_stack_load({"folder": "/tmp/dummy", "scale": bad_scale})
    finally:
        server.close()


def test_full_frame_skips_raw_prefetch_when_device_ingest_passthrough_active(monkeypatch):
    from core import multi_focus_fusion as mff

    prefetch_called = False

    def spy_prefetch(*args, **kwargs):
        nonlocal prefetch_called
        prefetch_called = True
        return args[0], None

    fusion = mff.MultiFocusFusion("openfocus_c", use_gpu=True)
    monkeypatch.setattr(mff, "_prepare_raw_prefetch_sources", spy_prefetch)
    monkeypatch.setattr(
        mff, "resolve_runner",
        lambda name: (lambda *_a, **_kw: np.zeros((16, 16, 3), np.uint8)) if name == fusion.descriptor.runner else (lambda *_a, **_kw: (0, 0)),
    )
    frames = [np.zeros((16, 16, 3), dtype=np.uint8), np.zeros((16, 16, 3), dtype=np.uint8)]
    out = fusion._run_full_frame_with_plan(
        fusion.descriptor, frames, None, frames[0], 16, 16, 2,
        None, False, True, None, None, None,
        {"device_ingest": SimpleNamespace(passthrough=True)},
    )
    assert out.shape == (16, 16, 3)
    assert prefetch_called is False
