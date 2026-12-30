"""Regression tests for PR-W5 cross-platform bug fixes."""
from __future__ import annotations

import os
import stat
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from core import _ecc_gpu, _native
from fusion_methods import _openfocus_gpu_gfg as gpu_gfg
from fusion_methods import _openfocus_gpu_gff as gpu_gff


# ---------------------------------------------------------------------------
# 1. AVX2 ECC tail maskload parity on widths with (x1 - x0) % 8 in (5, 6, 7)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("width", [13, 14, 15, 21, 22, 23, 61, 62, 63])
@pytest.mark.parametrize("kind", ["affine", "homography"])
def test_ecc_eval_rho_warped_tail_lanes_match_reference(width, kind):
    mod = _native.load_native()
    if mod is None or not hasattr(mod, "ecc_eval_rho_warped"):
        pytest.skip("native extension with ecc_eval_rho_warped is not built")

    rng = np.random.default_rng(1000 + width + (100 if kind == "homography" else 0))
    h = 20
    # Add extra columns so we can test ROI tails where (x1 - x0) % 8 in (5, 6, 7).
    tpl = rng.random((h, width + 4), dtype=np.float32)
    src = rng.random((h, width + 4), dtype=np.float32)
    if kind == "affine":
        W = np.array([
            [1.002, -0.003, 0.35],
            [0.004, 0.998, -0.25],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
    else:
        W = np.array([
            [1.002, -0.003, 0.35],
            [0.004, 0.998, -0.25],
            [1.5e-4, -1.2e-4, 1.0],
        ], dtype=np.float64)

    x0, x1, y0, y1 = 2, 2 + width, 2, h - 2
    assert (x1 - x0) % 8 in (5, 6, 7)

    try:
        mod.set_force_scalar(False)
        simd_cc, simd_cnt = mod.ecc_eval_rho_warped(tpl, src, W, y0, y1, x0, x1, False)
        mod.set_force_scalar(True)
        scalar_cc, scalar_cnt = mod.ecc_eval_rho_warped(tpl, src, W, y0, y1, x0, x1, False)
    finally:
        mod.set_force_scalar(False)

    assert simd_cnt == scalar_cnt
    assert simd_cnt > 0
    assert simd_cc == pytest.approx(scalar_cc, abs=1e-12)


# ---------------------------------------------------------------------------
# 2-4. GFG/GFF GPU macro-strip buffer sizing, sc_host dtype & acc_band init
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mod,per_row_other,halo", [
    (gpu_gff, 92, 90),
    (gpu_gfg, 28, 24),
])
@pytest.mark.parametrize("bpp", [4, 6, 8, 12, 16])
def test_plan_macro_strip_h_respects_src_row_bytes(mod, per_row_other, halo, bpp):
    width = 96
    src_rb = bpp * width
    expected_per_row = (per_row_other + bpp) * width
    huge = 1 << 40
    reserve = mod._WORKSPACE_RESERVE_BYTES

    limit = reserve + 400 * expected_per_row
    strip_h = mod._plan_macro_strip_h(1000, width, halo, limit, huge, src_row_bytes=src_rb)
    assert strip_h is not None
    assert (strip_h + 2 * halo) * expected_per_row + reserve <= limit
    # One row less than minimum strip must return None when src_rb widens the row.
    too_small = reserve + (63 + 2 * halo) * expected_per_row
    assert mod._plan_macro_strip_h(1000, width, halo, too_small, huge, src_row_bytes=src_rb) is None


class _FakeEvent:
    def wait(self):
        pass


class _FakeBuf:
    def __init__(self, size):
        self.size = int(size)

    def release(self):
        pass


class _FakeCl:
    class mem_flags:
        READ_ONLY = 1
        WRITE_ONLY = 2
        READ_WRITE = 4
        COPY_HOST_PTR = 8

    def __init__(self, writes, copies):
        self._writes = writes
        self._copies = copies

    def Buffer(self, _ctx, _flags, size=0, hostbuf=None):
        n = int(hostbuf.nbytes) if hostbuf is not None else int(size)
        return _FakeBuf(n)

    def enqueue_copy(self, _q, dst, src, is_blocking=True, src_offset=0, byte_count=None):
        if isinstance(dst, _FakeBuf):
            arr = np.asarray(src)
            assert arr.nbytes <= dst.size, f"upload overflow: {arr.nbytes} > {dst.size}"
            self._copies.append(("upload", dst.size, arr.dtype, arr.shape, arr.copy()))
        else:
            self._copies.append(("readback", getattr(src, "size", 0), dst.dtype, dst.shape, None))
            if dst.ndim == 1 and dst.dtype == np.float32:
                # Pass 2 rb readback: seed pixel (0, 0) as valid [0.2, 0.4, 0.6, 1.0]
                # and leave remaining pixels at zero weight so zero_bands triggers.
                if dst.size == 64 * 64 * 4 and self._writes.get("seed_acc_rb"):
                    dst[...] = 0.0
                    dst[:4] = [0.2, 0.4, 0.6, 1.0]
                elif dst.size == 64 * 64 * 4 and self._writes.get("zero_acc_rb"):
                    dst[...] = 0.0
                else:
                    dst[...] = 1.0
            elif dst.ndim == 3 and dst.dtype == np.float32 and self._writes.get("fill_acc"):
                dst[..., :3] = 0.25
                dst[..., 3] = 1.0
            elif dst.ndim == 2 and dst.dtype == np.float32:
                dst[...] = 1.0
            elif dst.dtype.kind in "iu":
                # Pixel counts and boxes: without values, the code would read uninitialized memory.
                dst[...] = 1
        return _FakeEvent()

    def enqueue_fill_buffer(self, _q, _buf, _val, _offset, _size):
        return _FakeEvent()


def test_gfg_macro_strip_sizes_src_buffers_sc_host_and_preserves_valid_acc(monkeypatch):
    height, width = 64, 64
    frames = [np.full((height, width, 3), 1000, dtype=np.uint16) for _ in range(2)]
    copies = []
    fake_cl = _FakeCl({"fill_acc": False, "seed_acc_rb": True}, copies)
    uploaded_acc_z = []

    orig_copy = fake_cl.enqueue_copy

    def tracked_copy(q, dst, src, **kw):
        # Record every upload into acc_z (16 * 128 * 64 = 131072 bytes).
        if isinstance(dst, _FakeBuf) and dst.size == 16 * gpu_gfg._READBACK_ROWS * width:
            uploaded_acc_z.append(np.array(src, copy=True))
        return orig_copy(q, dst, src, **kw)

    fake_cl.enqueue_copy = tracked_copy

    # Minimal GpuGfg stub executing _fuse_macro_strip without a physical GPU.
    gpu = object.__new__(gpu_gfg.GpuGfg)
    gpu.cl = fake_cl
    gpu.ctx = object()
    gpu.q = SimpleNamespace(finish=lambda: None)
    gpu.mf = fake_cl.mem_flags
    gpu.device = SimpleNamespace(max_mem_alloc_size=1 << 30, global_mem_size=1 << 32)
    gpu.k = {name: name for name in (
        "gfg_chan_sum_u16", "gfg_extract_u16", "gfg_scharr_sum_strip",
        "gfg_extract_ia_local_u16", "box1_h_scan", "box1_v_ia_combine",
        "gfg_area4_down_pair", "gfg_fgf_sub_ab_roi", "gfg_fgf_sub_mean_ab_roi",
        "gfg_up_sobel_value_strip", "gfg_active_bboxes", "gfg_area4_mask_roi_u16",
        "gfg_up_accum_roi_u16", "gfg_fill_zero_u16",
    )}
    gpu._run = lambda *_a, **_kw: _FakeEvent()
    gpu._drain_queue = lambda: None
    gpu._active_bboxes_from_host = lambda _idx, count, h, w, _c: (
        np.array([True, False]), np.array([0, 0]), np.array([h - 1, 0]),
        np.array([0, 0]), np.array([w - 1, 0]),
    )

    monkeypatch.setattr(gpu_gfg, "_rw_buf", lambda _self, size: _FakeBuf(size))
    monkeypatch.setattr(gpu_gfg, "_alloc_upload_ring", lambda _self, size, _pp: ((_FakeBuf(size),), None))
    monkeypatch.setattr(gpu_gfg, "_release_buffers", lambda *_a: None)
    monkeypatch.setattr(gpu_gfg, "_macro_strip_limit", lambda *_a: 1 << 30)
    monkeypatch.setattr(gpu_gfg, "_compute_ping_pong", lambda *_a: (0, 0, False))

    src_bytes = height * width * 3 * 2  # uint16 RGB = 6 B/px
    seed = ((height, width, 3), height * width, 2, 4, np.uint8, True, 1,
            height * width * 3, src_bytes, None, 1 << 30, 1 << 24, src_bytes)
    out = gpu._fuse_macro_strip(frames, height, width, None, 4, 0.5, seed, None, None)
    assert out.shape == (height, width, 3)

    # Focus-score readback must be float32, never float64.
    sc_reads = [c for c in copies if c[0] == "readback" and c[1] == 4096 and len(c[3]) == 1]
    assert sc_reads, "expected focus-score readback"
    assert all(c[2] == np.float32 for c in sc_reads)

    # All uint16 RGB uploads (6 B/px) must fit without overflow (asserted in enqueue_copy).
    # acc_z upload must preserve the valid seeded pixel [0.2, 0.4, 0.6, 1.0].
    assert uploaded_acc_z, "expected zero-weight fallback upload to acc_z"
    np.testing.assert_allclose(uploaded_acc_z[0][0, 0], [0.2, 0.4, 0.6, 1.0])


def test_gff_macro_strip_sizes_src_buf_for_float32_rgb(monkeypatch):
    height, width = 64, 64
    frames = [np.full((height, width, 3), 0.5, dtype=np.float32) for _ in range(2)]
    allocated_upload_sizes = []
    copies = []
    fake_cl = _FakeCl({}, copies)

    gpu = object.__new__(gpu_gff.GpuGff)
    gpu.cl = fake_cl
    gpu.ctx = object()
    gpu.q = SimpleNamespace(finish=lambda: None)
    gpu.mf = fake_cl.mem_flags
    gpu.device = SimpleNamespace(max_mem_alloc_size=1 << 30, global_mem_size=1 << 32)
    from collections import defaultdict
    gpu.k = defaultdict(lambda: "k")
    gpu._run = lambda *_a, **_kw: _FakeEvent()
    gpu._drain_queue = lambda: None

    monkeypatch.setattr(gpu_gff, "_rw_buf", lambda _self, size: _FakeBuf(size))
    monkeypatch.setattr(
        gpu_gff, "_alloc_upload_ring",
        lambda _self, size, _pp: (allocated_upload_sizes.append(size) or (_FakeBuf(size),), None),
    )
    monkeypatch.setattr(gpu_gff, "_release_buffers", lambda *_a: None)
    monkeypatch.setattr(gpu_gff, "_macro_strip_limit", lambda *_a: 1 << 30)
    monkeypatch.setattr(gpu_gff, "_compute_ping_pong", lambda *_a: (0, 0, False))
    monkeypatch.setattr(gpu_gff, "_alloc_fill_bboxes", lambda *_a: tuple(_FakeBuf(8) for _ in range(5)))

    src_bytes = height * width * 3 * 4  # float32 RGB = 12 B/px
    seed = ((height, width, 3), height * width, 2, 4, np.float32, False, 4,
            height * width * 12, src_bytes, None, 1 << 30, 1 << 24, src_bytes)
    gpu._fuse_macro_strip(frames, height, width, 0, None, seed, None, None)

    assert allocated_upload_sizes
    assert allocated_upload_sizes[0] >= 12 * width * height


# ---------------------------------------------------------------------------
# 5-6. core/_ecc_gpu.py power-of-two workgroups and cl_khr_fp64 check
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("endian_little,extensions,double_fp_config,ok", [
    (True, "cl_khr_fp64 cl_khr_global_int32_base_atomics", 0x04, True),
    (True, "cl_khr_global_int32_base_atomics", 0x04, False),
    (True, "cl_khr_fp64_fake", 0x04, False),
    (False, "cl_khr_fp64", 0x04, False),
    (True, "cl_khr_fp64", 0x00, False),
])
def test_ecc_gpu_opencl_device_requires_fp64_and_little_endian(
    monkeypatch, endian_little, extensions, double_fp_config, ok,
):
    fake_device = SimpleNamespace(
        endian_little=endian_little,
        extensions=extensions,
        double_fp_config=double_fp_config,
    )
    fake_cl = SimpleNamespace(device_fp_config=SimpleNamespace(ROUND_TO_NEAREST=0x04))
    monkeypatch.setitem(sys.modules, "pyopencl", fake_cl)
    import fusion_methods._openfocus_gpu as gpu_mod
    monkeypatch.setattr(gpu_mod, "_device", lambda _cl: fake_device)

    if ok:
        cl_out, dev_out = _ecc_gpu._opencl_device()
        assert cl_out is fake_cl and dev_out is fake_device
        assert _ecc_gpu.gpu_available() is True
    else:
        with pytest.raises(_ecc_gpu.GpuError):
            _ecc_gpu._opencl_device()
        assert _ecc_gpu.gpu_available() is False


def test_ecc_gpu_workgroup_sizes_are_powers_of_two(monkeypatch):
    def is_pow2(x):
        return x >= 1 and (x & (x - 1)) == 0

    recorded_local = []

    class _FakeKernel:
        def __call__(self, _q, _gsize, lsize, *_args):
            if lsize is not None:
                recorded_local.append(lsize)

    class _FakeCl:
        class mem_flags:
            READ_ONLY = 1
            READ_WRITE = 2
            COPY_HOST_PTR = 4

        class addressing_mode:
            CLAMP_TO_EDGE = 1

        class filter_mode:
            LINEAR = 1

        class device_fp_config:
            ROUND_TO_NEAREST = 0x04

        @staticmethod
        def Buffer(_ctx, _flags, size=0, hostbuf=None):
            return _FakeBuf(int(hostbuf.nbytes) if hostbuf is not None else int(size))

        @staticmethod
        def Sampler(*_a):
            return object()

        @staticmethod
        def enqueue_copy(_q, dst, _src, is_blocking=True):
            if isinstance(dst, np.ndarray):
                dst[...] = 0

    fake_cl = _FakeCl()
    kernels = {k: _FakeKernel() for k in (
        "stage1", "blur_down", "precompute", "reduce", "sum_roi", "ic_step", "eval_rho",
    )}
    ws = _ecc_gpu._Workspace(fake_cl, object(), SimpleNamespace(finish=lambda: None), kernels)

    # Non-power-of-two ROI dimensions: 7 * 9 = 63, 13 * 15 = 195.
    lvl = _ecc_gpu._Level(_FakeBuf(200 * 4), 20, 20)
    ws.mean_roi(lvl, 0, 7, 0, 9)
    ws._precompute_run(lvl.buf, 20, 20, 1, 8, 1, 10, 0.0, 1.0, 10.0, 10.0, 0.1, 6)
    prep = {"rh": 13, "rw": 15, "T0": lvl.buf, "gx": lvl.buf, "gy": lvl.buf}
    ws.ic_step(SimpleNamespace(shape=(20, 20)), prep, np.eye(3), 1, 1, 10.0, 10.0, 1.0, 1.0, 6, True)
    assert recorded_local
    for lsize in recorded_local:
        assert all(is_pow2(dim) for dim in lsize), f"non-pow2 lsize: {lsize}"

    # stage1_pyramid with odd width out_w=13.
    recorded_local.clear()
    monkeypatch.setattr(_ecc_gpu, "_opencl_device", lambda: (fake_cl, object()))
    monkeypatch.setattr(
        _ecc_gpu, "_get_or_build_program",
        lambda _cl, _dev: (SimpleNamespace(finish=lambda: None), object(), kernels),
    )
    img = np.zeros((17, 13, 3), dtype=np.uint8)
    _ecc_gpu.stage1_pyramid(img, out_w=13, out_h=17)
    assert recorded_local
    for lsize in recorded_local:
        assert all(is_pow2(dim) for dim in lsize), f"non-pow2 stage1 lsize: {lsize}"


# ---------------------------------------------------------------------------
# 8. core/control/server.py os.chmod fallback & cleanup on BaseException
# ---------------------------------------------------------------------------

def test_control_server_unix_chmod_fallback_and_cleanup(monkeypatch, tmp_path):
    pytest.importorskip("PyQt6.QtCore")
    from ui.control import server as srv_mod

    if not hasattr(srv_mod.socket, "AF_UNIX"):
        monkeypatch.setattr(srv_mod.socket, "AF_UNIX", 1, raising=False)
        monkeypatch.setattr(srv_mod.socket, "SOCK_STREAM", 1, raising=False)

    chmod_calls = []
    unlinked = []
    sock_path = "/of-test/s"
    sock_info = SimpleNamespace(st_mode=stat.S_IFSOCK | 0o700, st_dev=1, st_ino=42)
    parent_info = SimpleNamespace(st_uid=0, st_mode=stat.S_IFDIR | 0o700)

    class _FakeSocket:
        def bind(self, _p):
            pass

        def listen(self, _n):
            pass

        def fileno(self):
            return 7

        def detach(self):
            pass

        def close(self):
            pass

    parent = os.path.dirname(sock_path)
    orig_stat = os.stat
    orig_lstat = os.lstat
    orig_unlink = os.unlink
    orig_chmod = os.chmod
    orig_makedirs = os.makedirs

    def fake_stat(p, *a, **kw):
        return parent_info if str(p) == parent else orig_stat(p, *a, **kw)

    def fake_lstat(p, *a, **kw):
        return sock_info if str(p) == sock_path else orig_lstat(p, *a, **kw)

    def fake_unlink(p, *a, **kw):
        if str(p) == sock_path:
            unlinked.append(p)
        else:
            orig_unlink(p, *a, **kw)

    def fake_makedirs(p, *a, **kw):
        if str(p) != parent:
            orig_makedirs(p, *a, **kw)

    monkeypatch.setattr(srv_mod.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(srv_mod.os, "makedirs", fake_makedirs)
    monkeypatch.setattr(srv_mod.os, "stat", fake_stat)
    monkeypatch.setattr(srv_mod.os, "lstat", fake_lstat)
    monkeypatch.setattr(srv_mod.os, "unlink", fake_unlink)
    monkeypatch.setattr(srv_mod.socket, "socket", lambda *_a, **_kw: _FakeSocket())
    # Force direct-bind branch (staged path exceeds _UNIX_SOCKET_PATH_MAX).
    monkeypatch.setattr(srv_mod, "_UNIX_SOCKET_PATH_MAX", len(os.fsencode(sock_path)))
    monkeypatch.setattr(srv_mod.os, "supports_follow_symlinks", set())

    def fake_chmod(path, mode, **kw):
        if str(path) != sock_path:
            return orig_chmod(path, mode, **kw)
        if "follow_symlinks" in kw:
            raise NotImplementedError("follow_symlinks unsupported")
        chmod_calls.append((path, mode))

    monkeypatch.setattr(srv_mod.os, "chmod", fake_chmod)

    srv = SimpleNamespace(
        socket_name=sock_path,
        _unix_stage=None,
        _unix_endpoint=None,
        _server=SimpleNamespace(listen=lambda _fd: True, errorString=lambda: "ok"),
    )
    srv._cleanup_unix_endpoint = lambda: srv_mod.ControlServer._cleanup_unix_endpoint(srv)
    srv_mod.ControlServer._listen_unix(srv)
    assert chmod_calls == [(sock_path, 0o700)]

    # Non-OSError/RuntimeError BaseException must clean up endpoint and re-raise.
    srv._unix_endpoint = None

    def failing_chmod(path, mode, **kw):
        if str(path) == sock_path:
            raise NotImplementedError("boom")
        return orig_chmod(path, mode, **kw)

    monkeypatch.setattr(srv_mod.os, "chmod", failing_chmod)
    with pytest.raises(RuntimeError, match="boom") as exc_info:
        srv_mod.ControlServer._listen_unix(srv)
    assert isinstance(exc_info.value.__cause__, NotImplementedError)
    assert unlinked == [sock_path]

    def interrupted_chmod(path, mode, **kw):
        if str(path) == sock_path:
            raise KeyboardInterrupt("stop")
        return orig_chmod(path, mode, **kw)

    monkeypatch.setattr(srv_mod.os, "chmod", interrupted_chmod)
    with pytest.raises(KeyboardInterrupt, match="stop"):
        srv_mod.ControlServer._listen_unix(srv)
    assert unlinked == [sock_path, sock_path]


# ---------------------------------------------------------------------------
# 9. ExportManager.save_result cancellation handling
# ---------------------------------------------------------------------------

def test_save_result_cancellation_avoids_critical_dialog(monkeypatch):
    from controllers import export_manager as em
    from core.registration import RegistrationCancelled

    for mode in ("falsy", "exception"):
        dialogs = []
        telemetry = []
        status_msgs = []
        burn_cancel_seen = []

        monkeypatch.setattr(em, "show_message_box", lambda *a, **kw: dialogs.append((a, kw)))
        monkeypatch.setattr(em, "_record_telemetry", lambda *a, **kw: telemetry.append((a, kw)))
        monkeypatch.setattr(em, "_window_unavailable", lambda _w: False)
        monkeypatch.setattr(em.FileDialog, "getSaveFileName", lambda *_a, **_kw: ("out.png", "PNG 8/16-bit (*.png)"))

        import utils.settings_store as ss
        monkeypatch.setattr(ss, "remember_image_save", lambda *_a, **_kw: None)
        monkeypatch.setattr(ss, "image_save_default", lambda d, _f: d)
        monkeypatch.setattr(ss, "image_save_filter", lambda _f: "")

        import utils.watermark as wm
        monkeypatch.setattr(wm, "export_cfg", lambda *_a, **_kw: {"enabled": True})
        monkeypatch.setattr(wm, "context_exif_meta", lambda *_a, **_kw: {})
        monkeypatch.setattr(wm, "burn", lambda img, *_a, should_cancel=None, **_kw: (
            burn_cancel_seen.append(callable(should_cancel)) or img
        ))

        monkeypatch.setitem(em._LAZY_IMPORTS, "scalebar", ("utils", "scalebar"))
        sb = SimpleNamespace(export_cfg=lambda *_a, **_kw: None, burn=lambda img, *_a, **_kw: img)
        monkeypatch.setattr(em, "_resolve_lazy", lambda name: (
            sb if name == "scalebar"
            else (lambda img: img) if name == "resolve_frame"
            else SimpleNamespace(admit_export_pipeline=lambda *_a, **_kw: None)
        ))

        def fake_run_pixel_worker(_win, _title, fn, progress=None, cancellable=False):
            assert cancellable is True
            progress.cancel()
            if mode == "exception":
                fn()
                raise RegistrationCancelled()
            fn()
            return False

        monkeypatch.setattr(em, "run_pixel_worker", fake_run_pixel_worker)
        monkeypatch.setattr(em, "imwrite_auto", lambda *_a, **_kw: True)

        window = SimpleNamespace(
            fusion_result=np.zeros((4, 4, 3), dtype=np.uint8),
            last_render_context=None,
            strip_exif_on_export=False,
            output_manager=None,
            output_list=None,
            render_manager=None,
            label_manager=SimpleNamespace(snapshot=lambda: SimpleNamespace(
                prepare_bgr_image=lambda *_a, **_kw: _a[1],
            )),
            registration_results=(),
            _wipe_preview_record=None,
            statusBar=lambda: SimpleNamespace(showMessage=lambda msg, _ms=0: status_msgs.append(msg)),
        )
        mgr = object.__new__(em.ExportManager)
        mgr.window = window
        mgr._selected_aligned_dir = lambda: None
        mgr.selected_output = lambda: None
        mgr._safe_export_path = lambda *_a, **_kw: None
        mgr.normalize_export_path = lambda p, **_kw: p
        mgr.generate_default_filename = lambda: "out.png"

        mgr.save_result()

        assert burn_cancel_seen == [True]
        assert dialogs == []
        assert any(call[0][1] == "cancelled" for call in telemetry)
        assert status_msgs


# ---------------------------------------------------------------------------
# 10. NaN safety in of_lp_gather_continuous_band and of_develop_linear_u16
# ---------------------------------------------------------------------------

def test_nan_safety_in_live_preview_and_raw_kernels():
    mod = _native.load_native()
    if mod is None:
        pytest.skip("native extension is not built")

    if hasattr(mod, "of_lp_gather_continuous_band"):
        stack = np.stack([
            np.full((4, 4, 3), 11, dtype=np.uint8),
            np.full((4, 4, 3), 222, dtype=np.uint8),
        ], axis=0)
        depth = np.array([
            [np.nan, -1.0, 0.0, 1.0],
            [np.nan, np.inf, -np.inf, 0.5],
            [0.0, np.nan, 100.0, -5.0],
            [np.nan, np.nan, np.nan, np.nan],
        ], dtype=np.float32)
        out = np.full((4, 4, 3), 99, dtype=np.uint8)
        mod.of_lp_gather_continuous_band(stack, depth, out, 0, 4)
        np.testing.assert_array_equal(out[0, 0], [11, 11, 11])
        np.testing.assert_array_equal(out[3, :], np.full((4, 3), 11, dtype=np.uint8))
        np.testing.assert_array_equal(out[0, 3], [222, 222, 222])
        np.testing.assert_array_equal(out[1, 1], [222, 222, 222])

    if hasattr(mod, "of_develop_linear_u16"):
        src = np.full((2, 4, 3), 32768, dtype=np.uint16)
        dst = np.full((2, 4, 3), 555, dtype=np.uint16)
        scale = np.array([np.nan, 1.0, np.nan], dtype=np.float32)
        matrix = np.eye(3, dtype=np.float32)
        mod.of_develop_linear_u16(src, dst, scale, matrix, 0, 2, True, True, 1)
        np.testing.assert_array_equal(dst, np.zeros((2, 4, 3), dtype=np.uint16))
