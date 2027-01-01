"""`openfocus preview`: fast proxy fusion preview using the Live Preview engine."""
from __future__ import annotations

import argparse
import datetime
from dataclasses import replace
import os
import sys
from typing import Any, List, Optional, Tuple

from constants import ALIGN_DEFAULT
from core.algorithms import FUSION_DEFAULT, get_fusion
from core._cli.args import _parameter_assignments
from core._cli.inputs import _filter_companion_jpegs, _list_folder_images, _warn_focus_order
from core._cli.runtime import EXIT_ERROR, EXIT_OK, EXIT_USAGE, emit_json, emit_json_error, facade
from core._cli.spec import JsonAwareArgumentParser

PREVIEW_SCHEMA_ID = "openfocus/preview/1"


def _parse_substack(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    if not spec:
        return None
    parts = spec.replace("-", ":").split(":")
    if len(parts) != 2:
        raise ValueError("--substack expects 1-based START:END (e.g. 5:25)")
    start, end = int(parts[0]), int(parts[1])
    if start < 1 or end < start:
        raise ValueError("--substack requires 1 <= START <= END")
    return (start - 1, end - 1)


def build_preview_parser(*, json_errors: bool = False) -> argparse.ArgumentParser:
    from core._live_preview_constants import LIVE_PREVIEW_METHODS, PREVIEW_SIZES

    parser = JsonAwareArgumentParser(
        "en", command_name="preview", json_errors=json_errors,
        prog="openfocus preview",
        description="Render a fast downscaled proxy preview for rapid parameter tuning (human & agent friendly).",
        epilog=(
            "examples:\n"
            "  openfocus preview ./stack -m openfocus_a -r 1 -s 1 --json\n"
            "  openfocus preview ./stack -m openfocus_b -r 8 -s 4 --size large -o preview.jpg\n"
        ),
    )
    parser.add_argument("inputs", nargs="+", metavar="INPUT", help="Stack folder or image files")
    parser.add_argument("-o", "--output", default=None,
                        help="Output preview path (default: <date>_<time>_<method>[_<params>]_preview.jpg)")
    parser.add_argument("-m", "--method", default=FUSION_DEFAULT, choices=list(LIVE_PREVIEW_METHODS),
                        help=f"Fusion method (default: {FUSION_DEFAULT})")
    parser.add_argument("-a", "--align", default=ALIGN_DEFAULT, choices=["openfocus", "ecc", "none"],
                        help=f"Proxy alignment method (default: {ALIGN_DEFAULT})")
    parser.add_argument("--size", default="medium", choices=list(PREVIEW_SIZES),
                        help="Proxy resolution preset (default: medium)")
    parser.add_argument("--draft", action="store_true", help="Use half-resolution draft proxy for fastest turnaround")
    parser.add_argument("-r", "--radius", type=int, default=None, metavar="PX")
    parser.add_argument("-s", "--smoothing", type=float, default=None, metavar="LEVEL")
    parser.add_argument("--feather", type=int, default=None, metavar="PX")
    parser.add_argument("-k", "--kernel", type=int, default=None, metavar="K")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=JSON_VALUE")
    parser.add_argument("--substack", default=None, metavar="START:END",
                        help="1-based inclusive slice range (e.g. 10:40)")
    parser.add_argument("--sensor-denoise", action="store_true", help="Apply post-fusion sensor denoise")
    parser.add_argument("--frame-order", default="auto", choices=["auto", "name"])
    parser.add_argument("--prefer-raw", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Disable OpenCL GPU acceleration")
    parser.add_argument("--json", action="store_true", help="Write machine-readable JSON result to stdout")
    return parser


def _default_preview_output(method_id: str, params: dict[str, Any]) -> str:
    from core.filename_template import build_default_output_filename

    spec = get_fusion(method_id)
    stem = build_default_output_filename(
        datetime.datetime.now(), spec.file_tag, method_id=spec.id, fusion_params=params,
    )
    return os.path.abspath(f"{stem}_preview.jpg")


def _run_preview_command(argv: List[str]) -> int:
    want_json = "--json" in argv
    parser = build_preview_parser(json_errors=want_json)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE

    try:
        from core.focus_order import order_by_focus
        from core.image_loader import ImageStackLoader
        from core.live_preview import LivePreviewRequest, LivePreviewSession
        from core.source_frames import scan_source
        from utils.image_utils import get_imwrite_params, imwrite_auto

        substack = _parse_substack(args.substack)
        raw_inputs = [os.path.abspath(p) for p in args.inputs]
        for p in raw_inputs:
            if not os.path.exists(p):
                raise FileNotFoundError(f"Input path does not exist: {p}")

        loader = ImageStackLoader()
        if len(raw_inputs) == 1 and os.path.isdir(raw_inputs[0]):
            paths = _list_folder_images(raw_inputs[0], loader, skip_companion_jpeg=args.prefer_raw)
            if args.frame_order == "auto" and paths:
                paths, _how = order_by_focus(paths)
        else:
            paths = _filter_companion_jpegs(raw_inputs) if args.prefer_raw else raw_inputs
            _warn_focus_order(args, paths)
        if not paths:
            raise ValueError("No supported images found in input")

        frames = [frame for p in paths for frame in scan_source(p, header_only=True)]
        if len(frames) < 2:
            raise ValueError("Preview requires at least 2 frames")

        spec = get_fusion(args.method)
        declared = {p.key for p in spec.parameters}
        params: dict[str, Any] = {}
        for attr, key, flag in (
            ("radius", "radius", "--radius"),
            ("smoothing", "smoothing", "--smoothing"),
            ("feather", "feather", "--feather"),
            ("kernel", "kernel_size", "--kernel"),
        ):
            val = getattr(args, attr, None)
            if val is not None:
                if key not in declared:
                    raise ValueError(f"{flag} is not available for method '{args.method}'")
                params[key] = val
        params.update(_parameter_assignments(args.param))
        asked_to_recover = bool(params.get("recover_detail"))
        req = LivePreviewRequest(
            method=args.method,
            parameters=params,
            substack_range=substack,
            use_gpu=not args.cpu,
            draft=bool(args.draft),
            sensor_denoise=bool(args.sensor_denoise),
        )
        if "recover_detail" in declared:        # only now, so that a wrong value was refused
            if asked_to_recover:
                facade()._say("warning: recover_detail needs a full render; the preview does not show it", file=sys.stderr)
            req = replace(req, parameters={**req.parameters, "recover_detail": False})

        with LivePreviewSession(frames, size=args.size, align_method=args.align) as session:
            result = session.render(req)

        out_path = os.path.abspath(args.output) if args.output else _default_preview_output(req.method, dict(req.parameters or {}))
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        ext = os.path.splitext(out_path)[1].lower() or ".jpg"
        if not imwrite_auto(out_path, result.image_bgr, get_imwrite_params(ext)):
            raise RuntimeError(f"Failed to write preview image: {out_path}")

        h, w = int(result.image_bgr.shape[0]), int(result.image_bgr.shape[1])
        hist = [round(float(x), 4) for x in result.depth_histogram.tolist()]
        peak_slice = int(result.depth_histogram.argmax()) + 1 if result.depth_histogram.size else 1
        payload: dict[str, Any] = {
            "schema": PREVIEW_SCHEMA_ID,
            "ok": True,
            "output": out_path,
            "method": req.method,
            "align": args.align,
            "size": args.size,
            "draft": bool(result.is_draft),
            "width": w,
            "height": h,
            "frame_count": len(frames),
            "parameters": dict(req.parameters or {}),
            "elapsed_ms": round(float(result.elapsed_ms), 2),
            "peak_slice": peak_slice,
            "depth_histogram": hist,
        }
        if args.json:
            emit_json(payload)
        else:
            facade()._say(f"Preview saved: {out_path} ({w}x{h}, {payload['elapsed_ms']:.1f} ms, "
                          f"method={req.method}, align={args.align}, peak_slice={peak_slice}/{len(frames)})")
        return EXIT_OK
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
        code = EXIT_USAGE if isinstance(exc, ValueError) else EXIT_ERROR
        if args.json or want_json:
            emit_json_error(str(exc), exit_code=code, command="preview")
        else:
            facade()._say(f"error: {exc}", file=sys.stderr)
        return code
