"""Synthetic ground-truth benchmark for every fusion method.

Usage: python tools/synthetic_benchmark.py [-m METHOD ...] [--frames N] [--noise S] [--scene default|small|layered]
"""
import argparse
import json
import os
import platform
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.algorithms import fusion_algorithms, get_fusion, resolve_fusion_parameters  # noqa: E402
from tools.synthetic_layered_benchmark import (SCENE_VARIANTS, flat_standard_deviation, make_layered_scene,
    make_layered_stack)

LAYERED_METHODS = ('openfocus_a', 'openfocus_b', 'openfocus_c')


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


def psnr(a, b, peak=255.0):
    delta = np.subtract(a, b, dtype=np.float64)
    mse = np.square(delta, out=delta).mean()
    return 99.0 if mse == 0 else 10 * np.log10(peak ** 2 / mse)


def ssim(a, b, peak=255.0):
    def gray(x):
        if x.ndim != 3:
            return x.astype(np.float64)
        source = x if x.dtype in (np.uint8, np.uint16) else x.astype(np.float32)
        return cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float64)
    a, b = gray(a), gray(b)
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    mu_a, mu_b = blur(a), blur(b)
    s_aa, s_bb, s_ab = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    return float((((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))).mean())


def score(fused, gt, border=16):
    fh, fw = min(fused.shape[0], gt.shape[0]), min(fused.shape[1], gt.shape[1])
    f = fused[border:fh - border, border:fw - border].astype(np.float32)
    g = gt[border:fh - border, border:fw - border].astype(np.float32)
    return psnr(f, g), ssim(f, g), float((np.abs(f - g).max(axis=2) > 12).mean() * 100)


def layered_metrics(fused, scene, peak=255.0):
    """Measure the unchanged full frame, plus visible-layer boundary and filaments."""
    gt = scene['ground_truth']
    masks = scene['masks']
    error = cv2.absdiff(fused, gt)
    channels = error[masks.boundary].mean(axis=0).tolist()
    threshold = 12.0 * peak / 255.0
    return {
        'psnr': psnr(fused, gt, peak), 'ssim': ssim(fused, gt, peak),
        'mae_full': float(error.mean()),
        'mae_boundary': float(np.mean(channels)), 'mae_boundary_channels': channels,
        'mae_filament': float(error[masks.filament].mean()),
        'mae_flat': float(error[masks.flat].mean()),
        'flat_standard_deviation': flat_standard_deviation(fused, masks.flat),
        'error_gt12_percent': float((error.max(axis=2) > threshold).mean() * 100),
        'mask_counts': masks.counts(),
    }


def run_layered(methods=LAYERED_METHODS, *, n_frames=16, size=(768, 1024), noise=0.0, noise_seed=77,
                exposure_match=True, exposure_reference=None, sort='asc', bit_depth=8,
                variant='primary', json_output=None, seed=631):
    """Measure three static layers with registered CPU A/B/C defaults."""
    from core.multi_focus_fusion import MultiFocusFusion
    from core.frame_storage import configure_storage_directory
    from core._native import load_native
    from utils.image_utils import quantize_fuse_output
    import core, fusion_methods, utils
    from utils import memory

    height, width = size
    if len(methods) != len(set(methods)):
        raise ValueError('Layered benchmark methods must be distinct')
    origins = {m.__name__: os.path.abspath(m.__file__) for m in (core, fusion_methods, utils)}
    root = os.path.abspath(ROOT)
    if any(os.path.commonpath([path, root]) != root for path in origins.values()):
        raise RuntimeError(f'Layered benchmark imported foreign packages: {origins}')
    native = load_native()
    dtype = np.dtype(np.uint16 if bit_depth == 16 else np.uint8)
    peak = 65535.0 if bit_depth == 16 else 255.0
    scene = make_layered_scene(height, width, seed=seed, n_frames=n_frames, variant=variant, dtype=dtype)
    frames = make_layered_stack(scene, n_frames, noise=noise, noise_seed=noise_seed)
    del scene['layers'], scene['noiseless_composite'], scene['layer_ids']
    configure_storage_directory(None)
    memory.configure_opencv_memory()
    report = {
        'schema': 'openfocus.layered-benchmark/v1', 'scene': 'layered', 'variant': variant, 'seed': seed,
        'frame_count': n_frames, 'noise': noise, 'noise_seed': noise_seed, 'exposure_match': bool(exposure_match),
        'exposure_reference': exposure_reference, 'sort': sort,
        'size': [width, height], 'dtype': dtype.name, 'peak': peak, 'geometry': 'none', 'base_correction': 'none',
        'effective_fusion_parameters': {m: resolve_fusion_parameters(m) for m in methods},
        'scene_metadata': {**scene['metadata'], 'noise': noise},
        'masks': scene['masks'].counts(),
        'flat_standard_deviation': flat_standard_deviation(scene['ground_truth'], scene['masks'].flat),
        'environment': {'python': sys.version, 'platform': platform.platform(), 'numpy': np.__version__,
            'opencv': cv2.__version__, 'opencv_threads': cv2.getNumThreads(),
            'native': {'loaded': native is not None,
                'exported_functions': len([n for n in dir(native) if n.startswith('of_')]) if native is not None else 0}},
        'results': [],
    }
    for method in methods:
        parameters = report['effective_fusion_parameters'][method]
        row = {'method': method, 'status': 'ok', 'error': None, 'seconds': None}
        try:
            fuser = MultiFocusFusion(algorithm=method, use_gpu=False, exposure_match=bool(exposure_match),
                                     resource_preference='responsive', base_frame='none', sort_mode=sort,
                                     exposure_reference_index=exposure_reference)
            started = time.perf_counter()
            output = fuser.fuse(frames, thread_count=1,
                                **{key: value for key, value in parameters.items() if key in ('radius', 'smoothing', 'feather')})
            if output is None:
                raise RuntimeError('Fusion returned no result')
            output = quantize_fuse_output(output, bit_depth == 16)
            if output.shape != scene['ground_truth'].shape or output.dtype != dtype:
                raise RuntimeError(f'Expected {dtype.name} {scene["ground_truth"].shape}, got {output.dtype} {output.shape}')
            row['seconds'] = time.perf_counter() - started
            row['output_shape'] = list(output.shape)
            row['output_dtype'] = str(output.dtype)
            row.update(layered_metrics(np.asarray(output), scene, peak))
            row['fusion_details'] = dict(fuser.fusion_details.parameters)
        except Exception as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
        report['results'].append(row)
    if json_output is not None:
        with open(json_output, 'w', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
    return report['results']


def run(methods, n_frames=16, size=(768, 1024), noise=0.0, kernel=None, scene="default"):
    from core.multi_focus_fusion import MultiFocusFusion
    from core.frame_storage import configure_storage_directory
    from utils import memory
    h, w = size
    configure_storage_directory(None)
    memory.configure_opencv_memory()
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
    ap.add_argument("-m", "--methods", nargs="+", default=None, choices=methods)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--kernel", type=int, default=None)
    ap.add_argument("--scene", choices=[*sorted(SCENES), "layered"], default="default")
    ap.add_argument("--seed", type=int, default=631)
    ap.add_argument("--noise-seed", type=int, default=77)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--exposure-match", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--variant", choices=sorted(SCENE_VARIANTS), default="primary",
                    help="Layered scene geometry: primary or the independent holdout")
    ap.add_argument("--exposure-reference", type=int, default=None,
                    help="0-based input-frame index for exposure matching (None = first processed frame)")
    ap.add_argument("--sort", choices=("asc", "desc"), default="asc", help="Layered frame order")
    ap.add_argument("--bit-depth", type=int, choices=(8, 16), default=8, help="Layered frame depth")
    ap.add_argument("--json-output")
    args = ap.parse_args(argv)
    if args.methods is None:
        args.methods = list(LAYERED_METHODS) if args.scene == "layered" else methods
    if args.scene == "layered":
        if args.frames < 3:
            ap.error("--scene layered requires at least --frames 3")
        if args.kernel is not None:
            ap.error("--kernel is a legacy scene option; layered uses registered radius/smoothing/feather")
        if len(args.methods) != len(LAYERED_METHODS) or set(args.methods) != set(LAYERED_METHODS):
            ap.error("--scene layered accepts exactly OpenFocus A/B/C")
        if args.exposure_reference is not None and not 0 <= args.exposure_reference < args.frames:
            ap.error("--exposure-reference must be a 0-based index within the stack")
        results = run_layered(args.methods, n_frames=args.frames, size=(args.height, args.width),
            noise=args.noise, noise_seed=args.noise_seed, exposure_match=args.exposure_match,
            exposure_reference=args.exposure_reference, sort=args.sort, bit_depth=args.bit_depth,
            variant=args.variant, json_output=args.json_output, seed=args.seed)
        print(f"{'method':<14} {'PSNR':>8} {'SSIM':>7} {'boundary':>9} {'filament':>9} {'flat SD':>8} {'>12 %':>7} {'time':>7}")
        failures = 0
        for row in results:
            if row['status'] != 'ok':
                failures += 1
                print(f"{row['method']:<14}  ERROR: {row['error']}")
            else:
                print(f"{row['method']:<14} {row['psnr']:8.2f} {row['ssim']:7.4f} {row['mae_boundary']:9.4f} "
                      f"{row['mae_filament']:9.4f} {row['flat_standard_deviation']['mean']:8.3f} "
                      f"{row['error_gt12_percent']:7.2f} {row['seconds']:6.1f}s")
        return 1 if failures else 0
    if args.json_output is not None:
        ap.error("--json-output applies only to --scene layered")
    if ((args.width, args.height) != (1024, 768) or args.seed != 631 or args.noise_seed != 77
            or not args.exposure_match or args.variant != 'primary' or args.exposure_reference is not None
            or args.sort != 'asc' or args.bit_depth != 8):
        ap.error("--width, --height, --seed, --noise-seed, --exposure-match, --variant, --exposure-reference, "
                 "--sort and --bit-depth apply only to --scene layered")
    print(f"{'method':<14} {'PSNR':>8} {'SSIM':>7} {'ghost%':>8} {'time':>7}")
    for m, p, s, g, dt, err in run(args.methods, args.frames, noise=args.noise, kernel=args.kernel, scene=args.scene):
        print(f"{m:<14}  skipped: {err}" if p is None else f"{m:<14} {p:8.2f} {s:7.4f} {g:8.2f} {dt:6.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
