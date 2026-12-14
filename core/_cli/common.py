"""Shared CLI constants, telemetry helpers, machine events and the facade accessor."""
import json
import sys
import time
from contextlib import contextmanager
from typing import Optional

from constants import TILE_THRESHOLD
from core.algorithms import fusion_algorithms, registration_algorithms
from utils.logging_setup import get_logger

_log = get_logger(__name__)

VALID_METHODS = [spec.id for spec in fusion_algorithms()]
VALID_ALIGN = [spec.id for spec in registration_algorithms()]
VALID_FORMATS = [".png", ".jpg", ".webp", ".bmp", ".tif", ".tiff"]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2


def facade():
    """The public ``core.cli`` facade module, resolved late.

    The facade owns the console helpers (``_say``, ``print_error``), the
    machine stream and every re-exported symbol, so an override applied to
    ``core.cli`` reaches all internal callers. Resolution is lazy because the
    facade imports these modules.
    """
    import core.cli
    return core.cli


def _record_telemetry(feature, *, outcome="success", **kwargs):
    from utils.feature_telemetry import is_feature_telemetry_enabled, record_feature_event
    if outcome == "success" and not is_feature_telemetry_enabled():
        return
    if outcome == "cancelled" and not is_feature_telemetry_enabled():
        return
    record_feature_event(feature=feature, outcome=outcome, source="cli", **kwargs)


def _flush_telemetry():
    from utils.feature_telemetry import get_feature_telemetry
    telemetry = get_feature_telemetry()
    if telemetry.is_enabled():
        telemetry.flush_sync(timeout=2.0)


def _normalize_kernel(kernel: Optional[int], default: int) -> int:
    size = int(kernel) if kernel else default
    if size % 2 == 0:
        size = max(1, size - 1)
    return max(1, size)


@contextmanager
def _export_telemetry(feature):
    from utils.feature_telemetry import is_feature_telemetry_enabled, record_feature_event

    if not is_feature_telemetry_enabled():
        yield
        return
    try:
        yield
    except KeyboardInterrupt:
        record_feature_event(feature=feature, outcome="cancelled", source="cli")
        raise
    except Exception as exc:
        record_feature_event(feature=feature, outcome="failed", source="cli", error_code=exc)
        raise
    else:
        record_feature_event(feature=feature, outcome="success", source="cli")


def _machine_event(state, **fields):
    if state['broken']:
        return
    if fields.get('event') == 'start':
        state['start_emitted'] = True
        state['started_at'] = time.time()
    elif fields.get('event') == 'done':
        if not state['start_emitted'] or state['terminal_emitted']:
            return
        state['terminal_emitted'] = True
    try:
        facade()._say(json.dumps(fields, ensure_ascii=False), file=facade()._machine_stream or sys.stdout, flush=True)
    except BrokenPipeError:
        state['broken'] = True


def _storage_tile_threshold(args):
    if not getattr(args, 'tile_enabled', True):
        return None
    threshold = getattr(args, 'tile_threshold', None)
    return TILE_THRESHOLD if threshold is None else threshold


def _warn_low_storage(args, paths, *, folder=None, frames=None):
    """Print a stderr warning when temporary storage looks low; never blocks."""
    try:
        from core.frame_storage import assess_scratch, readable_bytes
        from core.storage_preflight import render_storage_estimate
        if frames is None:
            from core.source_frames import scan_source
            frames = [frame for path in paths for frame in scan_source(path, header_only=True)]
        minimum, expected, optional, sources = render_storage_estimate(
            frames, algorithm=args.method, alignment=args.align, tile_threshold=_storage_tile_threshold(args),
            exposure_match=bool(getattr(args, "exposure_match", False)),
            cleanup=bool(args.defect_mask_path or args.sensor_denoise or args.auto_defect_repair))
        assessment = assess_scratch(minimum, expected, optional, sources)
    except Exception:
        _log.info("storage preflight unavailable", exc_info=True)
        return None
    if assessment["status"] in ("advisory", "critical"):
        location = f" for {folder}" if folder is not None else ""
        directory = assessment['directory']
        where = f" in {directory}" if directory is not None else " across available volumes"
        bound = '' if directory is not None else 'at most '
        facade()._say(f"warning: low temporary storage{where}{location}: "
              f"{bound}{readable_bytes(assessment['available_bytes'])} available after the safety "
              f"reserve, an estimated {readable_bytes(assessment['required_bytes'])} needed "
              f"(an estimate; caches may be disabled or the render may fail). "
              f"Use --temp-dir DIR to choose another directory.", file=sys.stderr)
    return assessment
