"""--suggest-duplicates review of ordered single-frame files."""
import json
import os
import sys

from core.cli_i18n import Message
from core._cli.common import EXIT_ERROR, EXIT_OK, EXIT_USAGE, facade
from core._cli.inputs import _cli_raw_develop_settings


def _suggest_duplicates(args):
    """Review ordered, single-frame files without changing the source stack."""
    from core.image_loader import ImageStackLoader, iter_decoded_sources
    from core.raw_develop import override_raw_develop_settings
    from core.stack_review import analyze_frames
    from utils.path_identity import same_path

    if args.output or args.output_dir or args.json_progress or args.dry_run:
        facade().print_error(args, "--suggest-duplicates cannot be combined with --output, "
                    "--output-dir, --json-progress or --dry-run")
        return EXIT_USAGE
    if args.threads < 0:
        facade().print_error(args, Message("threads"))
        return EXIT_USAGE

    try:
        loader = ImageStackLoader()
        skip_companion = bool(getattr(args, "prefer_raw", False) or getattr(args, "native_raw", False))
        paths = []
        for source in args.input:
            source = os.path.abspath(source)
            if os.path.isdir(source):
                paths.extend(facade()._list_folder_images(source, loader, skip_companion_jpeg=skip_companion))
            elif os.path.isfile(source):
                if not source.lower().endswith(tuple(loader.SUPPORTED_FORMATS)):
                    raise ValueError(f"Expected an image file: {source}")
                paths.append(source)
            else:
                raise FileNotFoundError(Message("missing_input", path=source))
        if len(paths) < 2:
            raise ValueError(Message("review_frames"))
        if args.json and any(same_path(args.json, path) for path in paths):
            raise ValueError("--json must not overwrite an input image")

        def identity(path):
            stat = os.stat(path)
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        snapshots = [identity(path) for path in paths]

        def frames():
            decoded = iter_decoded_sources(
                paths, 1.0, thread_count=args.threads,
                resource_preference=args.resource_preference,
                allow_transparent_png=True)
            try:
                for item in decoded:
                    if item.error is not None:
                        raise RuntimeError(Message("decode_failed", path=item.path, detail=item.error))
                    if len(item.pages) != 1:
                        raise ValueError(f"Review requires single-frame image files: {item.path}")
                    yield item.pages[0]
            finally:
                decoded.close()

        with override_raw_develop_settings(_cli_raw_develop_settings(args)):
            source_frames = frames()
            try:
                suggestions = analyze_frames(source_frames)
            finally:
                source_frames.close()
        if any(identity(path) != snapshot for path, snapshot in zip(paths, snapshots)):
            raise RuntimeError("Input files changed during review; run it again")
        payload = {"mode": "suggest-duplicates", "files": paths,
                   "suggestions": suggestions}
        result = json.dumps(payload, ensure_ascii=False)
        if args.json:
            destination = os.path.abspath(args.json)

            def check_dest():
                if any(same_path(destination, path) for path in paths):
                    raise ValueError("--json must not overwrite an input image")

            facade()._replace_text_file(destination, result + "\n", ".openfocus-review-", before_replace=check_dest)
        facade()._say(result, file=facade()._machine_stream or sys.stdout)
        return EXIT_OK
    except Exception as exc:
        facade().print_error(args, exc)
        return EXIT_ERROR
