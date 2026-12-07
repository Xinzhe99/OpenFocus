"""Soft weight blending prototype for Issue #21 (halos at depth transitions)."""
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "tools")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fusion_methods._openfocus_pixels import frame_codes  # noqa: E402
from fusion_methods.openfocus_a import _response  # noqa: E402
from fusion_methods.openfocus_ab import _check_cancel  # noqa: E402
from synthetic_benchmark import SCENES, make_stack, make_texture, score  # noqa: E402


def responses(frames, kernel_size=11):
    radius = max(1, int(kernel_size) // 2)
    return np.stack([
        _response(frame_codes(f, None, None), radius, None, _check_cancel, u8=f.dtype == np.uint8)
        for f in frames
    ])


def fuse_hard(frames, resp):
    return np.take_along_axis(np.stack(frames, 0), resp.argmax(axis=0)[None, :, :, None], axis=0)[0]


def fuse_soft(frames, resp, gamma):
    r = np.log(np.maximum(resp.astype(np.float64), 1e-12))
    w = np.exp(gamma * (r - r.max(axis=0, keepdims=True)))
    w /= w.sum(axis=0, keepdims=True)
    return np.einsum("fhw,fhwc->hwc", w, np.stack(frames, 0).astype(np.float64))


def _run_case(scene, noise, n, gammas):
    h, w = 768, 1024
    gt = make_texture(h, w)
    frames = make_stack(gt, SCENES[scene](h, w), n, noise=noise)
    resp = responses(frames)
    res = {"hard": fuse_hard(frames, resp)}
    for g in gammas:
        res[f"soft{g:g}"] = fuse_soft(frames, resp, g)
    return res, gt.clip(0, 255).astype("uint8")


def bench(scene, noise, n, gamma):
    res, gt8 = _run_case(scene, noise, n, gamma)
    return {k: score(v, gt8) for k, v in res.items()}


def texture_edge_band_error(out, gt, band=6):
    """Mean max-channel error near strong GT texture Laplacian edges."""
    gray = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY) if gt.ndim == 3 else gt
    edges = np.abs(cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F))
    mask = cv2.dilate((edges > np.percentile(edges, 99)).astype(np.uint8), np.ones((2 * band + 1, 2 * band + 1), np.uint8))
    err = np.abs(out.astype(np.float32) - gt.astype(np.float32)).max(axis=2)
    return err[mask > 0].mean() if mask.any() else float("nan")


if __name__ == "__main__":
    gammas = (1.0, 2.0, 4.0, 8.0)
    keys = ["hard", *(f"soft{g:g}" for g in gammas)]
    print(f"{'scene':>7} {'noise':>5} {'frames':>6} " + " ".join(f"{k:>10}" for k in keys) + "   (texture-edge-band error)")
    psnr_rows = []
    for scene in ("default", "small"):
        for noise in (0.0, 3.0):
            for n in (16, 32):
                res, gt8 = _run_case(scene, noise, n, gammas)
                print(f"{scene:>7} {noise:>5.1f} {n:>6} " + " ".join(f"{texture_edge_band_error(res[k], gt8):>10.3f}" for k in keys))
                psnr_rows.append((scene, noise, n, {k: score(res[k], gt8)[0] for k in keys}))
    print(f"\n{'scene':>7} {'noise':>5} {'frames':>6} " + " ".join(f"{k:>8}" for k in keys) + "   (PSNR)")
    for scene, noise, n, row in psnr_rows:
        print(f"{scene:>7} {noise:>5.1f} {n:>6} " + " ".join(f"{row[k]:>8.2f}" for k in keys))
