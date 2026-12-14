"""Two-stage sparse Top-K streaming fusion for deep StackMFF V4 stacks.

Stage one ranks every layer over a quarter-resolution preview with one global
stream_logits pass, keeping the full cross-layer context at a fraction of the
pixels. Stage two walks the native image in large overlapping tiles and fuses
each tile from only its Top-K preview-ranked layers, so a deep stack touches K
frames per tile instead of all N, with O(1)-class working memory throughout.
"""
import math

import torch
import torch.nn.functional as F

from core.models.stackmff_v4.network import _gpu_luma_and_pixels

SPARSE_MIN_LAYERS = 24
SPARSE_MIN_EDGE = 1024
SPARSE_MAX_EDGE = 16384
SPARSE_TILE_SIZE = 1024
SPARSE_TILE_OVERLAP = 128
SPARSE_TOP_K = 16
SPARSE_PREVIEW_CAP = 1024


def _tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [(0, length)]
    step = max(1, tile_size - overlap)
    starts, pos = [], 0
    while True:
        if pos + tile_size >= length:
            starts.append((max(0, length - tile_size), length))
            break
        starts.append((pos, pos + tile_size))
        pos += step
    return starts


def _tile_layout(height, width, tile_size, overlap):
    """Tiles with exact partition-of-unity overlap margins (top, bottom, left, right)."""
    ys = _tile_starts(height, tile_size, overlap)
    xs = _tile_starts(width, tile_size, overlap)
    tiles = []
    for yi, (y0, y1) in enumerate(ys):
        top = (ys[yi - 1][1] - y0) if yi > 0 else 0
        bottom = (y1 - ys[yi + 1][0]) if yi + 1 < len(ys) else 0
        for xi, (x0, x1) in enumerate(xs):
            left = (xs[xi - 1][1] - x0) if xi > 0 else 0
            right = (x1 - xs[xi + 1][0]) if xi + 1 < len(xs) else 0
            tiles.append((y0, y1, x0, x1, top, bottom, left, right))
    return tiles


def _feather_2d(th, tw, top, bottom, left, right):
    """Separable raised-cosine window summing to 1.0 across overlapping tiles."""
    def ramp(n, head, tail):
        t = torch.ones(n)
        if head:
            t[:head] = 0.5 - 0.5 * torch.cos(math.pi * (torch.arange(head) + 0.5) / head)
        if tail:
            t[n - tail:] = 0.5 + 0.5 * torch.cos(math.pi * (torch.arange(tail) + 0.5) / tail)
        return t
    return ramp(th, top, bottom)[:, None] * ramp(tw, left, right)[None, :]


def _cancelled():
    from core.registration import RegistrationCancelled
    return RegistrationCancelled()


@torch.inference_mode()
def sparse_stream_fuse_v4(model, frames_cpu, *, mode='soft', sigma=0.5, bgr=True, want_focus=False,
                          tile_size=SPARSE_TILE_SIZE, tile_overlap=SPARSE_TILE_OVERLAP, top_k=SPARSE_TOP_K,
                          chunk_size=None, native_chunk_size=None, should_cancel=None):
    """Sparse Top-K streaming fusion of a ``[N, H, W, C]`` CPU stack.

    Returns ``(fused [H, W, C] float32 on CPU, focus [H, W] float32 on CPU or None)``.
    The focus map carries the per-pixel winning layer index mapped back into the
    original ``0..N-1`` range, never the sparse per-tile subset.
    """
    N, H, W, C = frames_cpu.shape
    param = model.enc1[0].weight
    device, dtype = param.device, param.dtype
    amp_dtype = torch.float16 if device.type == 'cuda' else None
    chunk_size = int(chunk_size) if chunk_size else 8
    native_chunk_size = int(native_chunk_size) if native_chunk_size else 4
    cancelled = should_cancel if should_cancel is not None else (lambda: False)

    # Stage one: quarter-resolution previews (long edge capped) and one global logits pass.
    ph, pw = max(1, H // 4), max(1, W // 4)
    if max(ph, pw) > SPARSE_PREVIEW_CAP:
        scale = SPARSE_PREVIEW_CAP / max(ph, pw)
        ph, pw = max(1, int(ph * scale)), max(1, int(pw * scale))
    preview = torch.empty((1, N, ph, pw), dtype=torch.float32)
    for s in range(0, N, chunk_size):
        cnt = min(chunk_size, N - s)
        luma_pad, _ = _gpu_luma_and_pixels(frames_cpu[s:s + cnt], device, dtype, H, W, bgr=bgr, need_pixels=False)
        preview[0, s:s + cnt] = F.interpolate(luma_pad[:, :, :H, :W], size=(ph, pw), mode='area')[0]
        if cancelled():
            raise _cancelled()
    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model.stream_logits(preview, chunk_size=chunk_size)
    probs = logits[0].softmax(dim=0)
    del logits

    # Stage two: per-tile Top-K layer selection from the global preview distribution.
    tiles = _tile_layout(H, W, tile_size, tile_overlap)
    k_eff = min(N, max(1, int(top_k)))
    tile_ids = []
    for y0, y1, x0, x1, *_ in tiles:
        py0 = min(ph - 1, int(y0 * ph / H))
        py1 = max(py0 + 1, min(ph, math.ceil(y1 * ph / H)))
        px0 = min(pw - 1, int(x0 * pw / W))
        px1 = max(px0 + 1, min(pw, math.ceil(x1 * pw / W)))
        mass = probs[:, py0:py1, px0:px1].sum(dim=(1, 2))
        tile_ids.append(torch.topk(mass, k_eff).indices.sort().values)
    del probs

    out_acc = torch.zeros((H, W, C), dtype=torch.float32)
    w_acc = torch.zeros((H, W), dtype=torch.float32)
    best_w = torch.full((H, W), -1.0)
    winner_out = torch.zeros((H, W), dtype=torch.int64)
    for t_idx, (y0, y1, x0, x1, top_ov, bot_ov, left_ov, right_ov) in enumerate(tiles):
        if cancelled():
            raise _cancelled()
        ids = tile_ids[t_idx]
        th, tw = y1 - y0, x1 - x0
        tile_frames = torch.stack([frames_cpu[int(i), y0:y1, x0:x1] for i in ids], dim=0)
        luma_pad, pix = _gpu_luma_and_pixels(tile_frames, device, dtype, th, tw,
                                             bgr=bgr, need_pixels=True)
        del tile_frames
        luma_tile, rgb_tile = luma_pad[0, :, :th, :tw], pix.permute(0, 3, 1, 2)
        tile_fused, tile_win, _ = model.stream_fuse(
            lambda s, cnt: luma_tile[s:s + cnt], lambda s, cnt: rgb_tile[s:s + cnt],
            num_layers=ids.numel(), hw=(th, tw), device=device,
            chunk_size=native_chunk_size, out_channels=C, amp_dtype=amp_dtype)
        if mode == 'hard':
            tile_fused = pix.gather(0, tile_win.view(1, th, tw, 1).expand(1, th, tw, C))[0].permute(2, 0, 1)
        w2d = _feather_2d(th, tw, top_ov, bot_ov, left_ov, right_ov)
        out_acc[y0:y1, x0:x1, :].add_(tile_fused.cpu().permute(1, 2, 0) * w2d.unsqueeze(-1))
        w_acc[y0:y1, x0:x1].add_(w2d)
        mask = w2d > best_w[y0:y1, x0:x1]
        best_w[y0:y1, x0:x1] = torch.where(mask, w2d, best_w[y0:y1, x0:x1])
        winner_out[y0:y1, x0:x1] = torch.where(mask, ids[tile_win.cpu()],
                                               winner_out[y0:y1, x0:x1])
        del luma_pad, pix, tile_fused, tile_win, w2d, mask
    out_acc /= w_acc.unsqueeze(-1).clamp_min(1e-12)
    return out_acc, (winner_out.float() if want_focus else None)