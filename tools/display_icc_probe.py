"""Measure ICC preview latency and process memory, or inspect native ICC bytes.

Benchmark both bit depths with --bits 8 and --bits 16. Separate processes
compare the previous sRGB preview route and the same source and destination
through the current array and pixmap routes.

Use --native on a desktop session with calibrated displays. Assign different
ICC files in the OS display settings and pass each file's SHA-256 with --expect.
The native probe moves one window through the available screens, reports the
profile bytes seen by the window, and checks them against the expected hashes.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_OPERATIONS = ('legacy-array', 'array', 'legacy-preview', 'preview')


def _benchmark(operation, width, height, bits, runs):
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    import numpy as np
    from imagecodecs import cms_profile
    from PyQt6.QtWidgets import QApplication

    from core.color_management import convert_bgr_for_display, convert_bgr_to_srgb_preview
    from utils.image_utils import cv2_to_pixmap, srgb_icc_profile, to_display_uint8
    from utils.memory import peak_rss_bytes, process_rss_bytes

    app = QApplication([])
    assert app.platformName() == 'offscreen'
    pixels = np.random.default_rng(42).integers(
        0, 1 << bits, (height, width, 3), dtype=np.uint8 if bits == 8 else np.uint16,
    )
    source = cms_profile('adobergb')
    target = srgb_icc_profile()

    def render():
        if operation == 'legacy-array':
            return convert_bgr_to_srgb_preview(pixels, source)
        if operation == 'array':
            return convert_bgr_for_display(pixels, source, target)
        if operation == 'legacy-preview':
            display = convert_bgr_to_srgb_preview(to_display_uint8(pixels), source)
            return cv2_to_pixmap(display, apply_icc=False)
        return cv2_to_pixmap(pixels, icc_profile=source, display_profile=target)

    start_rss = process_rss_bytes()
    start_peak = peak_rss_bytes()
    durations = []
    for _ in range(runs + 1):
        start = perf_counter()
        result = render()
        durations.append((perf_counter() - start) * 1000)
        if operation.endswith('preview'):
            if result.isNull():
                raise RuntimeError('ICC preview returned a null pixmap')
        elif result is pixels or result.dtype != np.uint8:
            raise RuntimeError('ICC conversion did not produce display pixels')
        del result
    peak_rss = peak_rss_bytes()
    return {
        'operation': operation,
        'cold_ms': round(durations[0], 2),
        'warm_median_ms': round(median(durations[1:]), 2),
        'warm_max_ms': round(max(durations[1:]), 2),
        'initial_rss_mib': round(start_rss / 2**20, 2),
        'peak_rss_mib': round(peak_rss / 2**20, 2),
        'peak_growth_mib': round((peak_rss - start_peak) / 2**20, 2),
    }


def _native(expected):
    from PyQt6.QtCore import QPoint
    from PyQt6.QtGui import QWindow
    from PyQt6.QtWidgets import QApplication

    from core.display_profiles import display_profile_for

    app = QApplication([])
    platform = app.platformName()
    if platform not in {'windows', 'cocoa', 'xcb'}:
        raise SystemExit(f'Run on a physical Windows, macOS, or X11 desktop. Qt platform is {platform}.')
    window = QWindow()
    window.resize(160, 120)
    found = set()
    try:
        for screen in app.screens():
            window.setScreen(screen)
            window.setPosition(screen.geometry().topLeft() + QPoint(30, 30))
            window.show()
            app.processEvents()
            if window.screen() is not screen:
                raise SystemExit(f'Window did not reach {screen.name()}')
            profile = display_profile_for(window)
            digest = sha256(profile).hexdigest() if profile else ''
            print(json.dumps({'screen': screen.name(), 'bytes': len(profile), 'sha256': digest}))
            if digest:
                found.add(digest)
            if display_profile_for(window) is not profile:
                raise SystemExit('Repeated native profile lookup missed the cache.')
    finally:
        window.close()
    if not found or expected - found:
        raise SystemExit(f'Missing expected monitor profiles: {sorted(expected - found) or "no native ICC data"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--expect', action='append', default=[], metavar='SHA256')
    parser.add_argument('--size', default='4000x3000')
    parser.add_argument('--bits', default=16, choices=(8, 16), type=int)
    parser.add_argument('--runs', default=7, type=int)
    parser.add_argument('--operation', choices=_OPERATIONS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.native:
        _native({digest.lower() for digest in args.expect})
        return
    width, height = map(int, args.size.lower().split('x'))
    if min(width, height, args.runs) < 1:
        parser.error('Size and runs must be positive.')
    if args.operation:
        print(json.dumps(_benchmark(args.operation, width, height, args.bits, args.runs)))
        return
    results = []
    for operation in _OPERATIONS:
        stdout = subprocess.check_output([
            sys.executable, __file__, '--size', args.size, '--bits', str(args.bits),
            '--runs', str(args.runs), '--operation', operation,
        ], text=True)
        results.append(json.loads(stdout))
    print(json.dumps({'size': [width, height], 'bits': args.bits, 'warm_runs': args.runs,
                      'results': results}, indent=2))


if __name__ == '__main__':
    main()
