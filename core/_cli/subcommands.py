"""`openfocus recipe` and `openfocus retouch` subcommand handlers."""
import argparse
import os
import sys
from typing import List

from core._cli.common import (EXIT_ERROR, EXIT_OK, EXIT_USAGE, _flush_telemetry,
                              _record_telemetry, facade)
from core._cli.save import _save


def _run_retouch_command(argv: List[str]) -> int:
    """Replay a checkpoint against its original base and processed frames."""
    from core.image_loader import _read_icc_profile
    from core.render_context import RenderContext, SourceFrame
    from core.source_coverage import SourceCoverage
    from utils.retouch import RetouchDocument
    from utils.retouch_checkpoint import read_checkpoint

    parser = argparse.ArgumentParser(prog="openfocus retouch")
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("replay", help="replay a retouch checkpoint")
    replay.add_argument("checkpoint", help="retouch checkpoint JSON or exact archive")
    replay.add_argument("--base", required=True, help="original fused base image")
    replay.add_argument("--sources", nargs="+", required=True, help="processed source images in checkpoint order")
    replay.add_argument("--output", "-o", required=True, help="output PNG or TIFF")
    args = parser.parse_args(argv)

    try:
        if os.path.splitext(args.output)[1].lower() not in (".png", ".tif", ".tiff"):
            raise ValueError("replay output must be PNG or TIFF to preserve bit depth")
        output_path = os.path.normcase(os.path.realpath(os.path.abspath(args.output)))
        for path in [args.checkpoint, args.base, *args.sources]:
            input_path = os.path.normcase(os.path.realpath(os.path.abspath(path)))
            if output_path == input_path or (os.path.exists(args.output)
                    and os.path.exists(path) and os.path.samefile(args.output, path)):
                raise ValueError("output must not overwrite the checkpoint or an input image")

        checkpoint = read_checkpoint(args.checkpoint)
        if not isinstance(checkpoint, dict) or type(checkpoint.get("version")) is not int or checkpoint["version"] not in (1, 2):
            raise ValueError("unsupported retouch checkpoint version")
        records = checkpoint.get("frames")
        if not isinstance(records, list) or len(records) != len(args.sources):
            raise ValueError("checkpoint frame count does not match --sources")

        def _recorded_ndim(fingerprint):
            shape = fingerprint.get("shape") if isinstance(fingerprint, dict) else None
            return len(shape) if isinstance(shape, list) else None

        recorded = [checkpoint.get("base"), *(r.get("image") if isinstance(r, dict) else None for r in records)]
        images = []
        for path, fingerprint in zip([args.base, *args.sources], recorded):
            if _recorded_ndim(fingerprint) == 2:
                from utils.standalone_retouch import _read_single_image
                images.append(_read_single_image(path))
                continue
            decoded = facade()._load_images([path])
            if len(decoded) != 1:
                raise ValueError(f"expected one image in {path}")
            images.append(decoded[0])
        base, sources = images[0], images[1:]
        frames = []
        for record, image, path in zip(records, sources, args.sources):
            if not isinstance(record, dict):
                raise ValueError("invalid checkpoint frame")
            frame_id = record.get("id")
            ox, oy, aligned = record.get("offset_x"), record.get("offset_y"), record.get("aligned")
            if (not isinstance(frame_id, str) or not frame_id
                    or type(ox) is not int or type(oy) is not int or type(aligned) is not bool
                    or ox < 0 or oy < 0 or ox + image.shape[1] > base.shape[1] or oy + image.shape[0] > base.shape[0]):
                raise ValueError("invalid checkpoint frame geometry or identity")
            coverage = SourceCoverage.from_record(record.get('coverage'))
            if coverage is not None and not aligned:
                raise ValueError('invalid checkpoint source coverage')
            frames.append(SourceFrame(frame_id, os.path.basename(path), image, offset_x=ox, offset_y=oy,
                                      aligned=aligned, coverage=coverage))
        del checkpoint, records, record
        context = RenderContext("replay", "replay", (), base.shape[1], base.shape[0], base.dtype, tuple(frames))
        from core.resource_policy import require_memory
        require_memory(2 * base.nbytes)
        document = RetouchDocument(base, context)
        document.initialize_checkpoint()
        document.load_checkpoint(args.checkpoint)
        _save(args.output, document.result(), icc_profile=_read_icc_profile(args.base))
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        if is_feature_telemetry_enabled():
            _record_telemetry("retouch", **profile_stack_inputs(frames=[base]))
            _flush_telemetry()
    except (ValueError, OSError, RuntimeError, TypeError, MemoryError) as exc:
        _record_telemetry("retouch", outcome="failed", error_code=exc)
        _flush_telemetry()
        facade()._say(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    return EXIT_OK


def _run_recipe_command(argv: List[str]) -> int:
    """Capture or execute a portable processing recipe."""
    from core.recipes import capture_project_recipe, capture_recipe, run_recipe
    parser = argparse.ArgumentParser(prog="openfocus recipe")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="capture processing options")
    create.add_argument("file", help="recipe JSON file")
    create.add_argument("--project", help="capture settings from a project")
    run = commands.add_parser("run", help="run a recipe")
    run.add_argument("file", help="recipe JSON file")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--experimental", action="store_true", help="Allow the experimental fusion method saved in the recipe")
    run.add_argument("--legacy", action="store_true", help="Allow the legacy fusion method saved in the recipe")
    try:
        if argv and argv[0] == "create":
            args, processing = parser.parse_known_args(argv)
            (capture_project_recipe(args.file, args.project, processing)
             if args.project else capture_recipe(args.file, processing))
            return EXIT_OK
        args = parser.parse_args(argv)
        return run_recipe(args.file, dry_run=args.dry_run, experimental=args.experimental, legacy=args.legacy)
    except (ValueError, OSError, TypeError) as exc:
        facade()._say(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
