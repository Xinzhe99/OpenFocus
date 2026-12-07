"""Synthetic ground-truth benchmark for every fusion method.

Usage: python tools/synthetic_benchmark.py [-m METHOD ...] [--frames N] [--noise S] [--scene default|small]
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.algorithms import fusion_algorithms, get_fusion  # noqa: E402


def make_texture(h, w, seed=0):
    """Deterministic, detail-rich texture: multi-scale noise, edges, text."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128.0, np.float32)
    for scale, amp in ((64, 70), (16, 45), (4, 30), (1, 18)):
        n = rng.standard_normal((h // scale + 2, w // scale + 2, 3)).astype(np.float32)
        img += amp * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(40):
        cv2.line(img, (int(rng.integers(0, w)), int(rng.integers(0, h))),
                 (int(rng.integers(0, w)), int(rng.integers(0, h))),
                 tuple(int(v) for v in rng.integers(0, 255, 3)), int(rng.integers(1, 3)), cv2.LINE_AA)
    text_mask = np.zeros((h, w), np.uint8)
    for i in range(12):
        cv2.putText(text_mask, f"OpenFocus {i}", (int(rng.integers(0, w - 200)), int(rng.integers(20, h))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_8)
    img[text_mask != 0] = 20
    return np.clip(img, 0, 255).astype(np.float32)


def make_depth(h, w):
    """Depth in [0, 1]: diagonal ramp + gaussian bump + an occluding disc."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = 0.6 * (xx / w) + 0.2 * (yy / h)
    d += 0.25 * np.exp(-(((xx - 0.3 * w) ** 2 + (yy - 0.6 * h) ** 2) / (2 * (0.12 * w) ** 2)))
    d[((xx - 0.72 * w) ** 2 + (yy - 0.3 * h) ** 2) < (0.14 * w) ** 2] = 0.05
    return np.clip(d, 0, 1)


def make_depth_small(h, w):
    """Mostly-far scene with two small near objects."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.full((h, w), 0.9, np.float32)
    d[((xx - 0.25 * w) ** 2 + (yy - 0.3 * h) ** 2) < (0.07 * w) ** 2] = 0.0
    d[((xx - 0.75 * w) ** 2 + (yy - 0.65 * h) ** 2) < (0.05 * w) ** 2] = 0.45
    return d


SCENES = {"default": make_depth, "small": make_depth_small}


def make_stack(gt, depth, n_frames, max_sigma=6.0, noise=0.0, seed=1):
    """Frame i focuses at z_i; blur sigma grows linearly with |depth - z_i|."""
    rng = np.random.default_rng(seed)
    levels = np.linspace(0, max_sigma, 25)
    bank = np.stack([gt if s < 1e-3 else cv2.GaussianBlur(gt, (0, 0), s) for s in levels])
    yy, xx = np.indices(depth.shape)
    frames = []
    for z in np.linspace(0, 1, n_frames):
        pos = np.clip(np.abs(depth - z) * max_sigma * 2.0, 0, max_sigma) / max_sigma * (len(levels) - 1)
        lo = np.floor(pos).astype(np.int32)
        hi, t = np.minimum(lo + 1, len(levels) - 1), (pos - lo)[..., None]
        f = bank[lo, yy, xx] * (1 - t) + bank[hi, yy, xx] * t
        if noise > 0:
            f = f + rng.normal(0, noise, f.shape).astype(np.float32)
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return frames


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def ssim(a, b):
    a, b = (cv2.cvtColor(x.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float64) for x in (a, b))
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))).mean())


def score(fused, gt, border=16):
    fh, fw = min(fused.shape[0], gt.shape[0]), min(fused.shape[1], gt.shape[1])
    f = fused[border:fh - border, border:fw - border].astype(np.float32)
    g = gt[border:fh - border, border:fw - border].astype(np.float32)
    return psnr(f, g), ssim(f, g), float((np.abs(f - g).max(axis=2) > 12).mean() * 100)


def run(methods, n_frames=16, size=(768, 1024), noise=0.0, kernel=None, scene="default"):
    from core.multi_focus_fusion import MultiFocusFusion
    h, w = size
    gt, depth = make_texture(h, w), SCENES[scene](h, w)
    frames, gt8 = make_stack(gt, depth, n_frames, noise=noise), np.clip(gt, 0, 255).astype(np.uint8)
    pick = np.abs(depth[None] - np.linspace(0, 1, n_frames)[:, None, None]).argmin(0)
    yy, xx = np.indices(depth.shape)
    rows = [("(oracle pick)", *score(np.stack(frames)[pick, yy, xx], gt8), 0.0, "")]
    for m in methods:
        try:
            fuser = MultiFocusFusion(algorithm=m, use_gpu=False)
            kw = {"kernel_size": kernel} if kernel is not None and any(p.key == "kernel_size" for p in get_fusion(m).parameters) else {}
            t0 = time.time()
            out = fuser.fuse([f.copy() for f in frames], **kw)
            rows.append((m, *score(out, gt8), time.time() - t0, ""))
        except Exception as exc:
            rows.append((m, None, None, None, None, str(exc)[:60]))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    methods = [spec.id for spec in fusion_algorithms()]
    ap.add_argument("-m", "--methods", nargs="+", default=methods, choices=methods)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--kernel", type=int, default=None)
    ap.add_argument("--scene", choices=sorted(SCENES), default="default")
    args = ap.parse_args(argv)
    print(f"{'method':<14} {'PSNR':>8} {'SSIM':>7} {'ghost%':>8} {'time':>7}")
    for m, p, s, g, dt, err in run(args.methods, args.frames, noise=args.noise, kernel=args.kernel, scene=args.scene):
        print(f"{m:<14}  skipped: {err}" if p is None else f"{m:<14} {p:8.2f} {s:7.4f} {g:8.2f} {dt:6.1f}s")


if __name__ == "__main__":
    main()
