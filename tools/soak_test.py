"""OpenFocus large-stack soak test: python tools/soak_test.py [--quick] [--json out.json]."""
import argparse
import ctypes
import glob
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.algorithms import fusion_algorithms, get_fusion  # noqa: E402


class _PeakMemoryWindows:
    """Working-set tracker via GetProcessMemoryInfo (requires explicit Win64 argtypes)."""

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint), ("PageFaultCount", ctypes.c_uint),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    def __init__(self):
        psapi = ctypes.windll.psapi
        psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        self._fn, self.proc = psapi.GetProcessMemoryInfo, ctypes.windll.kernel32.GetCurrentProcess()
        self.pmc = self.PMC()
        self.pmc.cb = ctypes.sizeof(self.PMC)

    def _query(self):
        if not self._fn(self.proc, ctypes.byref(self.pmc), self.pmc.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return self.pmc

    def now_mb(self) -> float:
        return self._query().WorkingSetSize / (1024 * 1024)

    def peak_mb(self) -> float:
        return self._query().PeakWorkingSetSize / (1024 * 1024)


_TRACKER = None


def _mem_mb():
    global _TRACKER
    if os.name == "nt":
        if _TRACKER is None:
            _TRACKER = _PeakMemoryWindows()
        return _TRACKER.now_mb()
    try:
        import psutil
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except ImportError:
        return 0.0


def load_stack(folder):
    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")
    files = sorted(f for f in glob.glob(os.path.join(folder, "*")) if os.path.splitext(f)[1].lower() in exts)
    return [im for f in files if (im := cv2.imread(f, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)) is not None]


def synth_big_stack(base_stack, target_n):
    """Cycle+shift a real stack up to target_n frames (memory-realistic)."""
    rng, out = np.random.default_rng(7), []
    for i in range(target_n):
        img = base_stack[i % len(base_stack)]
        M = np.float32([[1, 0, int(rng.integers(-9, 10))], [0, 1, int(rng.integers(-9, 10))]])
        out.append(cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT))
    return out


def sanity(name, out, ref_shape, failures):
    if out is None:
        failures.append(f"{name}: returned None")
        return
    if out.shape[:2] != ref_shape[:2]:
        failures.append(f"{name}: shape {out.shape[:2]} != {ref_shape[:2]}")
    if float(np.asarray(out).mean()) < 1.0:
        failures.append(f"{name}: output near-black (mean<1)")
    if float(np.asarray(out).std()) < 0.5:
        failures.append(f"{name}: output flat (std<0.5)")


def fuse(imgs, algo, threads=4):
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.image_utils import normalize_fuse_input, quantize_fuse_output
    norm, is16 = normalize_fuse_input(list(imgs))
    kw = dict(input_source=norm, img_resize=None, thread_count=threads)
    if (weights_name := get_fusion(algo).weights):
        from utils.weights import weights_path
        kw["model_path"] = weights_path(os.path.basename(weights_name))
    return quantize_fuse_output(MultiFocusFusion(algorithm=algo, use_gpu=False).fuse(**kw), is16)


def run_case(label, imgs, algo, failures, results, reg=None):
    from core.registration import ImageRegistration
    t0, frames, reg_s = time.time(), imgs, 0.0
    if reg:
        tR = time.time()
        frames = ImageRegistration(method=reg).process(list(imgs), output_path=None, thread_count=4)
        reg_s = time.time() - tR
    out = fuse(frames, algo)
    dt, rss = time.time() - t0, _mem_mb()
    sanity(label, out, frames[0].shape, failures)
    results.append({"case": label, "frames": len(imgs), "algo": algo, "reg": reg or "-",
                    "fuse_s": round(dt - reg_s, 1), "reg_s": round(reg_s, 1),
                    "total_s": round(dt, 1), "rss_mb": round(rss, 0)})
    print(f"  {label:<38} {len(imgs):>4}f  fuse={dt - reg_s:7.1f}s  reg={reg_s:6.1f}s  rss={rss:7.0f}MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--only", default="", help="comma-separated substrings; run only matching case labels")
    args = ap.parse_args()
    wanted = [s.strip().lower() for s in args.only.split(",") if s.strip()]
    want = lambda label: not wanted or any(s in label.lower() for s in wanted)
    photo_root = os.environ.get("OPENFOCUS_SOAK_DIR", os.path.expanduser("~"))
    fixture_error = None
    try:
        hetao = load_stack(os.path.join(photo_root, "hetao_aligned_stabled"))
        samples = load_stack(os.path.join(photo_root, "Samples1"))
    except (Exception, KeyboardInterrupt) as exc:
        hetao, samples, fixture_error = [], [], f"fixture loading: {type(exc).__name__}: {exc}"
    print(f"hetao  : {len(hetao)} frames {hetao[0].shape}" if hetao
          else f"hetao  : not found under {photo_root} — sections A/B skipped (set OPENFOCUS_SOAK_DIR)")
    print(f"samples: {len(samples)} frames {samples.shape if hasattr(samples, 'shape') else samples[0].shape}"
          if samples else f"samples: not found under {photo_root} — section C skipped")

    results, failures = [], ([fixture_error] if fixture_error else [])
    algos = [spec.id for spec in fusion_algorithms()]
    candidates = [
        *((f"hetao40/{a}", bool(hetao), "hetao fixture missing") for a in algos),
        *((f"hetao40/ecc+{a}", bool(hetao), "hetao fixture missing") for a in algos),
        *((f"samples24/{a}", bool(samples), "samples fixture missing") for a in algos),
        *((f"synth120/{a}", bool(hetao) and not args.quick, "hetao fixture missing or --quick") for a in algos),
        *((f"u16-hetao40/{a}", bool(hetao) and not args.quick, "hetao fixture missing or --quick") for a in algos),
        ("io-roundtrip", bool(hetao), "hetao fixture missing"),
    ]
    selected = [label for label, _, _ in candidates if want(label)]
    skipped = [{"case": label, "reason": reason} for label, avail, reason in candidates if want(label) and not avail]
    current, interrupted, big, u16 = None, fixture_error is not None, None, None
    try:
        for label, available, _ in candidates:
            if not want(label) or not available:
                continue
            current = label
            if label == "io-roundtrip":
                from utils.image_utils import imwrite_multi_tiff
                from utils.scalebar import draw_scale_bar
                started = time.time()
                out = fuse(hetao, "guided_filter")
                assert draw_scale_bar(out, 0.35, "bottom-right", "auto").shape == out.shape
                with tempfile.TemporaryDirectory() as td:
                    p = os.path.join(td, "soak.tif")
                    assert imwrite_multi_tiff(p, hetao)
                    ok, pages = cv2.imdecodemulti(np.fromfile(p, dtype=np.uint8), flags=cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
                    assert ok and len(pages) == len(hetao)
                results.append({"case": label, "frames": len(hetao), "algo": "-", "reg": "-",
                                "total_s": round(time.time() - started, 1), "rss_mb": round(_mem_mb(), 0)})
            else:
                section, algo = label.split("/", 1)
                reg = "ecc" if algo.startswith("ecc+") else None
                algo = algo[4:] if reg else algo
                if section == "samples24":
                    frames = samples
                elif section == "synth120":
                    big = big if big is not None else synth_big_stack(hetao, 120)
                    frames = big
                elif section == "u16-hetao40":
                    u16 = u16 if u16 is not None else [im.astype(np.uint16) * 257 for im in hetao]
                    frames = u16
                else:
                    frames = hetao
                run_case(label, frames, algo, failures, results, reg=reg)
            current = None
    except (Exception, KeyboardInterrupt) as exc:
        interrupted = True
        failures.append(f"{current or 'setup'}: {type(exc).__name__}: {exc}")
    done = {r["case"] for r in results} | {s["case"] for s in skipped}
    unfinished = [label for label in selected if label not in done]

    print("\n===== SUMMARY =====")
    if failures:
        print("FAILURES:\n" + "\n".join(f"  - {f}" for f in failures))
    elif results:
        print(f"Passed {len(results)} executed soak cases (output sanity verified).")
    else:
        print("No soak cases executed" + (f" (filter: {args.only})" if args.only else ""))
    for item in skipped:
        print(f"  skipped {item['case']}: {item['reason']}")
    if _TRACKER is not None:
        print(f"process peak working set: {_TRACKER.peak_mb():.0f}MB")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"results": results, "failures": failures, "selected": selected, "skipped": skipped,
                       "unfinished": unfinished, "interrupted": interrupted, "executed_count": len(results),
                       "passed": bool(results) and not failures and not unfinished}, fh, indent=1)
        print(f"json -> {args.json}")
    return 0 if results and not failures else 1


if __name__ == "__main__":
    sys.exit(main())
