"""Visual A/B for the Issue #21 feather gate."""
import glob
import os
import sys
import tempfile

sys.path.insert(0, ".")
sys.path.insert(0, "tools")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fusion_methods.openfocus_a import openfocus_a_impl  # noqa: E402
from utils.sorting import natural_sort_key  # noqa: E402


def load_stack(path):
    files = [f for ext in ("png", "jpg", "tif", "tiff") for f in glob.glob(f"{path}/*.{ext}")]
    files.sort(key=lambda f: (natural_sort_key(os.path.basename(f)), os.path.basename(f)))
    if not files:
        raise ValueError("no images found in " + path)
    print("input order:", ", ".join(os.path.basename(f) for f in files))
    frames = [cv2.imread(f, cv2.IMREAD_UNCHANGED) for f in files]
    for filename, frame in zip(files, frames):
        if frame is None:
            raise ValueError("could not decode image: " + filename)
    return frames


def select_crop(plane, k=48):
    best, (h, w) = None, plane.shape
    for y in range(0, h - k, 8):
        for x in range(0, w - k, 8):
            score = plane[y:y + k, x:x + k].sum()
            if best is None or score > best[0]:
                best = (score, y, x)
    if best is None:
        raise ValueError("image must be larger than 48 pixels in both dimensions")
    return best


def render(source):
    if isinstance(source, list):
        frames = [
            (f if f.ndim == 3 else cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)).astype(np.float32)
            * (255.0 / 65535.0 if f.dtype == np.uint16 else 1.0)
            for f in source
        ]
        gt8 = None
    else:
        from synthetic_benchmark import SCENES, make_stack
        depth = SCENES["default"](*source.shape[:2])
        frames = [f.copy() for f in make_stack(source.astype(np.float64), depth, 32, noise=3.0)]
        gt8 = source.clip(0, 255).astype("uint8")

    out_hard = openfocus_a_impl([f.copy() for f in frames], thread_count=1)
    out_feather = openfocus_a_impl([f.copy() for f in frames], thread_count=1, blend_mode="feather")
    difference = np.abs(out_feather.astype(np.float32) - out_hard.astype(np.float32)).max(axis=2)
    if gt8 is None:
        plane, mode = difference, "absolute output difference (not a quality judgment)"
    else:
        plane = (np.abs(out_hard.astype(np.float32) - gt8.astype(np.float32)).max(axis=2)
                 - np.abs(out_feather.astype(np.float32) - gt8.astype(np.float32)).max(axis=2))
        mode = "ground-truth error improvement"
    score_value, cy, cx = select_crop(plane)
    if not np.any(difference):
        print("No output difference")
    k, pad, (h, w) = 48, 10, plane.shape
    y0, x0, y1, x1 = max(0, cy - pad), max(0, cx - pad), min(h, cy + k + pad), min(w, cx + k + pad)
    panels = [out_hard, out_feather] + ([gt8] if gt8 is not None else [])
    row = np.hstack([p[y0:y1, x0:x1] for p in panels])
    row = cv2.resize(row, (row.shape[1] * 4, row.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    fd, temporary = tempfile.mkstemp(suffix=".png", dir=".")
    os.close(fd)
    try:
        if not cv2.imwrite(temporary, row):
            raise OSError("failed to save feather audit image")
        os.replace(temporary, ".tmp_feather_gate.png")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if gt8 is not None:
        from synthetic_benchmark import score
        print("PSNR hard %.2f feather %.2f" % (score(out_hard, gt8)[0], score(out_feather, gt8)[0]))
    print("%s crop at (%d, %d), score %.3f, saved .tmp_feather_gate.png" % (mode, cy, cx, score_value))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        stack = load_stack(sys.argv[1])
        print("loaded %d frames" % len(stack))
        render(stack)
    else:
        if (gt := cv2.imread("tests/golden/demo_guided_filter.png")) is None:
            raise ValueError("could not decode synthetic ground truth")
        render(cv2.resize(gt, (gt.shape[1] // 2, gt.shape[0] // 2)))
