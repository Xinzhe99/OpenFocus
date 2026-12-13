"""Whole-frame CUDA admission and sparse Top-K streaming tests for StackMFF V4."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
V4_PTH = ROOT / "weights" / "stackmff_v4_flash.pth"


def _frames(height, width, count):
    return [SimpleNamespace(shape=(height, width, 3), ndim=3, dtype=np.dtype(np.uint8),
                            nbytes=height * width * 3)] * count


def test_needs_tiles_passes_whole_frames_on_torch_cuda(monkeypatch):
    from core import resource_policy as policy
    from core.algorithm_adapters import attention_needs_tiles, stackmffv4_needs_tiles

    snap_cuda = policy.ResourceSnapshot(
        available_ram=32 * 1024**3, total_ram=64 * 1024**3,
        free_vram=64 * 1024**3, total_vram=64 * 1024**3, device_kind="TORCH_CUDA",
    )
    snap_dml = policy.ResourceSnapshot(
        available_ram=32 * 1024**3, total_ram=64 * 1024**3,
        free_vram=64 * 1024**3, total_vram=64 * 1024**3, device_kind="DIRECTML",
    )
    monkeypatch.setattr(policy, "probe_resources",
                        lambda dev="CPU": snap_cuda if dev == "TORCH_CUDA" else snap_dml)

    uhd = _frames(2160, 3840, 30)
    assert attention_needs_tiles(uhd, 2048, device="TORCH_CUDA", linear_layers=True) is False
    assert stackmffv4_needs_tiles(uhd, 2048, device="TORCH_CUDA") is False
    assert attention_needs_tiles(uhd, 2048, device="CPU", linear_layers=True) is True
    assert attention_needs_tiles(uhd, 2048, device="DIRECTML", linear_layers=True) is True
    assert attention_needs_tiles(uhd, 2048, device="TORCH_CUDA", linear_layers=False) is True

    eight_k = _frames(5464, 8192, 10)
    assert attention_needs_tiles(eight_k, 2048, device="TORCH_CUDA", linear_layers=True) is False
    assert attention_needs_tiles(eight_k, 2048, device="DIRECTML", linear_layers=True) is True


def _blob_stack(count=30, height=128, width=128):
    """Synthetic focus stack: frame i carries the sharp texture band at its own column."""
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:height, 0:width]
    frames = []
    for idx in range(count):
        cx = int(width * (idx + 0.5) / count)
        mask = np.exp(-((xx - cx) ** 2 + (yy - height // 2) ** 2) / (2 * (min(height, width) * 0.16) ** 2))
        texture = 0.5 + 0.5 * np.sin(xx * 0.55) * np.cos(yy * 0.55)
        signal = 60.0 + texture * 70.0 * mask
        noise = rng.normal(0.0, 2.0, size=(height, width, 3))
        frames.append(np.clip(30.0 * (1.0 - mask[:, :, None]) + signal[:, :, None] + noise, 0, 255)
                      .astype(np.uint8))
    return np.stack(frames)


def test_sparse_stream_matches_dense_on_trained_checkpoint(monkeypatch):
    torch = pytest.importorskip("torch")
    from core.models.stackmff_v4.network import load_checkpoint
    from core.models.stackmff_v4.streaming import sparse_stream_fuse_v4

    model = load_checkpoint(str(V4_PTH), torch.device("cpu")).eval()
    frames = torch.from_numpy(_blob_stack(30, 128, 128))

    seen = []
    original = model.stream_fuse

    def spy(read_luma, read_rgb, num_layers, **kwargs):
        seen.append(num_layers)
        return original(read_luma, read_rgb, num_layers, **kwargs)

    monkeypatch.setattr(model, "stream_fuse", spy)
    fused, focus = sparse_stream_fuse_v4(model, frames, mode="soft", sigma=0.0, bgr=True,
                                         want_focus=True, tile_size=64, tile_overlap=16, top_k=12)
    assert fused.shape == (128, 128, 3) and fused.dtype == torch.float32
    assert focus.shape == (128, 128) and focus.dtype == torch.float32
    assert len(seen) >= 9 and all(layers <= 12 for layers in seen)
    assert 0 <= int(focus.min()) and int(focus.max()) <= 29
    # Indices beyond the sparse per-tile subset prove the map targets original layers.
    assert int(focus.max()) >= 20

    dense_fused, _ = model.stream_fuse_v4(frames, mode="soft", sigma=0.0, bgr=True,
                                          want_focus=True, chunk_size=4)
    mse = float(((fused - dense_fused) ** 2).mean())
    psnr = 10.0 * math.log10(255.0 ** 2 / max(mse, 1e-12))
    assert psnr >= 38.0


def test_sparse_stream_cancels_midflight():
    torch = pytest.importorskip("torch")
    from core.models.stackmff_v4.network import load_checkpoint
    from core.models.stackmff_v4.streaming import sparse_stream_fuse_v4
    from core.registration import RegistrationCancelled

    model = load_checkpoint(str(V4_PTH), torch.device("cpu")).eval()
    frames = torch.from_numpy(_blob_stack(30, 128, 128))
    calls = {"n": 0}

    def should_cancel():
        calls["n"] += 1
        return calls["n"] > 6

    with pytest.raises(RegistrationCancelled):
        sparse_stream_fuse_v4(model, frames, mode="soft", sigma=0.0, bgr=True,
                              tile_size=64, tile_overlap=16, top_k=12, should_cancel=should_cancel)