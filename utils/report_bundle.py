"""Privacy-preserving diagnostics for optional error reports.

Only explicitly permitted facts and numeric event fields enter the archive; raw logs and exception messages are excluded.
"""
import builtins
from dataclasses import dataclass
import datetime
import hashlib
import io
import json
import math
import os
import platform as system_platform
import re
import traceback
import zipfile

from utils import diagnostics, logging_setup
from utils.account_client import safe_sign_in_evidence
from utils.output_sharpen import MAX_SHARPEN_STRENGTH

MAX_BUNDLE_BYTES = _MAX_LOG_BYTES = 2 * 1024 * 1024
_LIVE_LOG_BYTES = 256 * 1024
_MAX_EVENTS = 2000
_MAX_FRAMES = 12
_EVENTS = frozenset('''session.started startup shutdown.started shutdown.completed ui.action ui.gesture
batch_finished render_start render_finished render.fusion_region load_stack export_image export_image_write
converter.page converter.item converter.batch converter.output converter.resources
converter.admission_failed converter.admitted cli cli.fusion cli.exit render.performance
comparison_alignment comparison_preview comparison_method scratch_selected linear_source_manifest
source_manifest fusion fusion.effective fusion_result fusion_tiling fusion_tile registration_warp
registration_plan registration_stage render_resources execution_plan neural_tile_plan heavy_job.waited
source_decode source_previews stack_load stack_load.decoded roi_alignment render batch_import
batch_image_write batch batch_folder batch_stack gif_save settings.applied depth_map
neural_provider_probe neural_provider_selected neural_session ort_operator_trace render_child_error
resource_admission diagnostic_failure render.state render_dispatch render_dispatch.worker_started
render_dispatch.admitted render_dispatch.ipc_ready render_dispatch.request_encoded
render_dispatch.spawn_started render_dispatch.spawn_completed'''.split())
_NUMBERS = frozenset('''elapsed_ms seconds frame_count frames loaded_frames file_count failed_count partial_count
matched_frames total_frames
folder_count count workers preview_threads thread_count native_threads page pages files success total
index file_index column stack_index scale scale_factor reg_downscale_width duration_sec block_requested
block_after_image_clamp block_after_memory_plan block block_size overlap_requested overlap tiles
required_bytes goal_bytes available_bytes budget need_ram free_ram need_disk free_disk in_flight
ram_budget vram_budget rss_bytes peak_rss_bytes available_ram_bytes total_ram_bytes fixed_bytes
per_worker_bytes inference_bytes ram_ceiling waited_ms exit_code os_errno total_bytes radius sigma threshold
levels iterations kernel_size strength quality compression downscale width height smoothing feather N
max_shift_ratio max_shift_x_ratio max_shift_y_ratio max_rotation_deg max_scale_change rotation
magnification reference_frame exposure_reference_index tile_block_size tile_overlap tile_threshold
ai_batch_size registration_downscale_width group_number group_size group_overlap load_scale_factor
roi_base_index button angle_dx angle_dy pixel_dx pixel_dy'''.split())
_SHAPES = frozenset(('shape', 'first_shape'))
_RECT_FIELDS = frozenset(('roi_rect', 'requested_region', 'input_region', 'output_region'))
_DTYPES = frozenset('uint8 uint16 uint32 int8 int16 int32 float16 float32 float64 bool'.split())
_LINEAR_RAW_FIELDS = frozenset(('camera_make', 'camera_model', 'profile_tags', 'color_matrix', 'as_shot_neutral'))
_FILE_EXT = re.compile(r'^\.[a-z0-9]{1,6}$')
_NESTED = frozenset('settings parameters fusion_parameters registration_parameters'.split())
_METHODS = frozenset('''stackmffv4 stackmffv3 stackmffv2 stackmff openfocus_a openfocus_b openfocus_c
guided_filter gfgfgf dct dtcwt none homography ecc openfocus both'''.split())
_METHOD_FIELDS = frozenset('method algorithm registration align alignment'.split())
_BOOL_FIELDS = frozenset('''preview use_gpu gpu_requested cancelled tile_enabled roi_only reverse_order
fallback fallback_cpu exposure_match exposure_match_rgb sharpen_output reverse_registration
source_order_reversed sensor_denoise defect_mask auto_defect_repair flat_field grouped need_fusion
full_frame_roi alignment_reused alignment_computed auto_crop smooth_background'''.split())
_CONTROLS = frozenset('''fusion_method alignment_method render compare_all quick_preview exposure_match
base_correct reverse_order sharpen_output wipe source_frame result_frame roi'''.split())
_CONTROL_ID = re.compile(r'^[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*){0,20}$')
LOAD_OUTCOMES = frozenset('''partial_decode invalid_directory no_supported_files no_file_paths
unsupported_transparency no_images_loaded preview_failed linear_raw_invalid linear_raw_unknown_camera
linear_raw_mismatch video_not_found unsupported_video_format video_open_failed no_video_frames
video_decoder_exited video_decode_failed load_failed'''.split())
# Batch folder picks that found no supported files: a user selection mistake the batch
# dialog already shows, so it must not auto-report (Issue #812).
_SELECTION_MISTAKE_EVENTS = frozenset(('batch_import.failed', 'batch_folder.failed'))
_SELECTION_MISTAKE_OUTCOMES = frozenset(('no_supported_files', 'no_file_paths'))
_ENUMS = {
    'origin': frozenset(('render', 'batch', 'batch_group', 'cli', 'comparison')),
    'source': frozenset(('folder', 'video', 'files')),
    'load_outcome': LOAD_OUTCOMES,
    'base_frame': frozenset(('none', 'first', 'last')),
    'sort_mode': frozenset(('asc', 'desc', 'off')),
    'registration_brightness_reference': frozenset(('first', 'last')),
    'resource_preference': frozenset(('balanced', 'responsive', 'maximum')),
    'mode': frozenset(('soft', 'hard')),
    'inference_scale': frozenset(('single', 'dual')),
    'failure_policy': frozenset(('continue', 'fail')),
    'roi_mode': frozenset(('crop', 'paste')),
    'action': frozenset(('press', 'move', 'release', 'scroll')),
    'error_category': frozenset(('resource_limit', 'memory', 'os', 'value', 'runtime', 'other')),
    'error_origin': frozenset(('child_worker', 'child_setup_or_transfer', 'child_exit')),
    'interpolation': frozenset(('lanczos', 'cubic', 'linear')),
    'render_stage': frozenset(('prepare', 'align', 'fuse', 'finish', 'finalize', 'publish', 'unknown')),
    'resource_status': frozenset(('unknown', 'insufficient')),
}
_ADMISSION_BYTES = ('required_bytes', 'available_ram_bytes', 'total_ram_bytes', 'ram_ceiling',
                    'available_commit_bytes', 'process_commit_headroom_bytes')
_GPU_MODEL = re.compile(
    r'^(?:NVIDIA (?:GeForce (?:RTX|GTX) [1-9][0-9]{2,3}(?: Ti| SUPER| Laptop GPU)?'
    r'|RTX [1-9][0-9]{3}(?: Ada Generation)?)|AMD Radeon (?:RX [1-9][0-9]{3}(?: XT| XTX)?|Graphics)'
    r'|Intel (?:Arc A[0-9]{3}M?|Iris Xe Graphics|UHD Graphics [0-9]{3,4}))$'
)
_STACK_FUNCTIONS = {
    'workers.py': frozenset(('run', '_run_admitted', '_run_admitted_body', '_prepare_render_sources',
                             '_execute_alignment_with_report', '_run_registration', '_align_ordered',
                             '_registration_process', 'process_single_folder')),
    '_render_runner.py': frozenset(('run', '_run_admitted', '_run_admitted_body', '_prepare_render_sources',
                                    '_execute_alignment_with_report', '_run_registration')),
    '_batch_workers.py': frozenset(('run', 'process_single_folder')),
    'registration.py': frozenset(('process', '_process_ecc', '_align_ecc_impl', '_compute_pair_transform',
                                 '_align_homography_impl', 'align', 'register', 'register_images')),
    'algorithm_adapters.py': frozenset(('registration_ecc',)),
    'openfocus_alignment.py': frozenset(('estimate_alignment_plan', 'align_pair_wide')),
    'compare_worker.py': frozenset(('align_frames',)),
    'multi_focus_fusion.py': frozenset(('fuse', '_fuse_tiled_ai_batched', '_fuse_tiled_stackmffv4',
                                        '_fuse_stackmffv4', '_fuse_stackmffv3', '_fuse_openfocus_a',
                                        '_fuse_openfocus_b', '_fuse_openfocus_c')),
    'image_loader.py': frozenset(('load_from_filepaths', 'load_from_folder', 'load_from_video', 'load_linear_raw_stack')),
    'render_process.py': frozenset(('run', '_run_process', '_render_child', '_run_decoded_render_job')),
    'resource_policy.py': frozenset(('require_memory', 'plan_execution')),
    'source_frames.py': frozenset(('resolve', 'decode', 'full_resolution', '_decode', 'resolve_frame')),
    'batch_converter.py': frozenset(('convert_one', 'convert_batch', '_decode', '_decode_tiff')),
    'stackmffv3.py': frozenset(('fuse', '_blend_tile')),
    'stackmffv4.py': frozenset(('fuse', '_blend_tile')),
    'depth_map.py': frozenset(('compute_focus_index',)),
    'cli.py': frozenset(('_run_with_logging', 'main')),
}
_EVENT_LINE = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})\s+\w+\s+.*?\bevent=([^\s]+)\s+(\{.*\})\s*$')
_ERROR_HEADER = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})\s+(?:ERROR|CRITICAL)\s+pid=\d+\s+thread=\S+\s+session=\S+\s+operation=\S+\s+\S+.*$')
_OPERATION_ID = re.compile(r'^[0-9a-f]{12}$')
_EVENT_OPERATION = re.compile(r'\bsession=\S+ operation=([0-9a-f]{12}) ')
_FRAME = re.compile(r'^\s*File "([^"\n]+)", line (\d+), in ([^\s]+)\s*$')
_NATIVE_FRAME = re.compile(r'^\s*File "([^"\n]+)", line (\d+) in ([^\s]+)\s*$')
_EXCEPTION = re.compile(r'^((?:core\.resource_policy\.)?[A-Za-z_][A-Za-z_0-9]*)(?::.*)?$')
_QUALIFIED_EXCEPTION = re.compile(r'^(?:[A-Za-z_][\w]*\.)+([A-Za-z_][A-Za-z_0-9]*):.*$', re.ASCII)
_VERSION = re.compile(r'^\d{1,6}(?:\.\d{1,6}){0,3}(?:(?:a|b|rc|\.post|\.dev)\d{1,6})?$')


@dataclass(frozen=True)
class ReportBundle:
    data: bytes
    fingerprint: str
    has_error: bool
    subject: str
    summary: str
    log_excerpt: str
    platform: str
    occurred_at: int
    app_version: str | None = None
    build_channel: str | None = None


def _native_error(text):
    kind, current, frames = None, False, []
    titles = {'segmentation fault': 'segmentation_fault', 'aborted': 'aborted',
              'bus error': 'bus_error', 'access violation': 'access_violation'}
    for line in text.splitlines():
        if line.startswith(('Fatal Python error:', 'Windows fatal exception:')):
            kind = titles.get(line.partition(':')[2].strip().lower(), 'unknown')
            current, frames = False, []
        elif kind is not None:
            if line.startswith('Current thread '):
                current = True
            elif line.startswith(('Thread ', 'Extension modules:')):
                current = False
            elif current and len(frames) < _MAX_FRAMES and (match := _NATIVE_FRAME.match(line)):
                filename, number, function = match.groups()
                basename = re.split(r'[/\\]', filename)[-1]
                if len(number) <= 9 and 0 < int(number) < 10**9 and function in _STACK_FUNCTIONS.get(basename, ()):
                    frames.append((basename, int(number), function))
    return kind, list(reversed(frames))


def _platform():
    return {'windows': 'windows', 'darwin': 'macos', 'linux': 'linux'}.get(
        system_platform.system().lower(), 'unknown')


_SAFE_EXTERNAL_EXCEPTIONS = frozenset(('cv2.error', 'core.registration_errors.RejectedAlignmentFrame'))


def _exception_name(name):
    if name in ('ResourceLimitError', 'core.resource_policy.ResourceLimitError'):
        return 'ResourceLimitError'
    if name in _SAFE_EXTERNAL_EXCEPTIONS:
        return name
    if not isinstance(name, str) or len(name) > 64:
        return None
    value = getattr(builtins, name, None)
    return name if isinstance(value, type) and issubclass(value, BaseException) else None


def _int_seq(value, min_len, max_len, *, list_only=False):
    return (isinstance(value, list if list_only else (list, tuple)) and min_len <= len(value) <= max_len
            and all(type(x) is int and 0 <= x <= 10**9 for x in value))


def _finite_num(value):
    return type(value) in (int, float) and abs(value) <= 10**15 and math.isfinite(value)


def _safe_mismatch_fields(value):
    tokens = value.split(',') if isinstance(value, str) else value
    if isinstance(tokens, (list, tuple)) and 0 < len(tokens) <= len(_LINEAR_RAW_FIELDS) \
            and all(isinstance(token, str) and token in _LINEAR_RAW_FIELDS for token in tokens):
        return ','.join(dict.fromkeys(tokens))
    return None


def _numeric_fields(fields, depth=0):
    result = {}
    if not isinstance(fields, dict):
        return result
    for key, value in fields.items():
        if ((key in _NUMBERS or key == 'value') and _finite_num(value)
                or (key == 'sharpen_strength' and type(value) is int and 0 <= value <= MAX_SHARPEN_STRENGTH)):
            result[key] = value
        elif ((key in _SHAPES and _int_seq(value, 1, 4))
                or (key in _RECT_FIELDS and _int_seq(value, 4, 4))
                or (key == 'fusion_order' and _int_seq(value, 0, 4096, list_only=True))):
            result[key] = list(value)
        elif key == 'points' and isinstance(value, list) and len(value) <= 128 and all(
                isinstance(p, list) and len(p) == 2 and all(type(x) is int and abs(x) <= 10**7 for x in p)
                for p in value):
            result[key] = value
        elif key == 'sources' and isinstance(value, list) and len(value) <= 4096:
            result[key] = [_numeric_fields(item, depth + 1) for item in value if isinstance(item, dict)]
        elif key == 'dtype' and isinstance(value, str) and value in _DTYPES:
            result[key] = value
        elif key == 'frame_shapes' and isinstance(value, list):
            if len(value) > 32:
                result['frame_shapes_overflow'] = len(value) - 32
            if shapes := [
                {'shape': list(item['shape']), 'count': item['count'], 'dtype': item['dtype']}
                for item in value[:32]
                if isinstance(item, dict) and _int_seq(item.get('shape'), 1, 4)
                and type(item.get('count')) is int and 0 <= item['count'] <= 10**9
                and isinstance(item.get('dtype'), str) and item['dtype'] in _DTYPES
            ]:
                result[key] = shapes
        elif (((key in _BOOL_FIELDS or key == 'value') and type(value) is bool)
                or (key in _METHOD_FIELDS and isinstance(value, str) and value in _METHODS)
                or (key in ('registration', 'align', 'alignment') and isinstance(value, list)
                    and len(value) <= 8 and all(isinstance(i, str) and i in _METHODS for i in value))):
            result[key] = value
        elif key == 'adapter' and isinstance(value, str) and _GPU_MODEL.fullmatch(value):
            result['gpu_model'] = value
        elif ((key == 'control' and isinstance(value, str) and len(value) <= 200
                and (value in _CONTROLS or _CONTROL_ID.fullmatch(value)))
                or (key in _ENUMS and isinstance(value, str) and value in _ENUMS[key])):
            result[key] = value
        elif key == 'mismatch_fields' and (safe_fields := _safe_mismatch_fields(value)) is not None:
            result[key] = safe_fields
        elif key == 'file_ext' and isinstance(value, str) and _FILE_EXT.fullmatch(value):
            result['file_ext'] = value
        elif key in _NESTED and depth < 2 and (nested := _numeric_fields(value, depth + 1)):
            result[key] = nested
    return result


_MESSAGE_LIMIT = 200
_PATHISH = re.compile(r'\b[A-Za-z]:[\\/]\S*|\\\\\S+|(?<!\S)/\S+|\S*[\\/]\S*\.[A-Za-z0-9]{1,6}(?![A-Za-z0-9])')
_GUID = re.compile(r'\b[0-9a-f]{8}-[0-9a-f-]{27,}\b', re.IGNORECASE)
_LONG_HEX = re.compile(r'\b(?:0x)?[0-9a-f]{8,}\b', re.IGNORECASE)


def _safe_error_message(message):
    """Bound and de-identify one exception message; short numbers carry frame indices."""
    if type(message) is not str:
        return ''
    text = _LONG_HEX.sub(' ', _GUID.sub(' ', _PATHISH.sub('<path>', message)))
    return ' '.join(text.split())[:_MESSAGE_LIMIT]


def _safe_cause(cause):
    if type(cause) is not dict:
        return None
    kind = _exception_name(cause.get('kind'))
    if kind is None:
        return None
    safe = {'kind': kind}
    if type(code := cause.get('code')) is int and -(2**31) <= code < 2**31:
        safe['code'] = code
    return safe


def safe_exception(kind, frames, message='', cause=None):
    """Keep bounded line numbers, allowlisted application locations, and structured cause."""
    del message  # Never emit free-text exception messages into public report bundles.
    frames = list(frames)[-_MAX_FRAMES:]
    error = {'kind': _exception_name(kind) or 'Error',
             'stack_lines': [line for _, line, _ in frames if type(line) is int and 0 < line < 10**9]}
    stack = []
    for filename, line, function in frames:
        if isinstance(filename, str) and isinstance(function, str) and type(line) is int and 0 < line < 10**9:
            basename = re.split(r'[/\\]', filename)[-1]
            if function in _STACK_FUNCTIONS.get(basename, ()):
                stack.append({'file': basename, 'line': line, 'function': function})
    if stack:
        error['stack'] = stack
    if safe_cause := _safe_cause(cause):
        error['cause'] = safe_cause
    return error


def _safe_admission(fields):
    if not isinstance(fields, dict):
        return {}
    values = {k: fields[k] for k in _ADMISSION_BYTES if type(fields.get(k)) is int and 0 <= fields[k] <= 10**15}
    if fields.get('resource_status') in ('unknown', 'insufficient'):
        values['resource_status'] = fields['resource_status']
    return values


def _safe_child_failure(fields):
    if not isinstance(fields, dict):
        return {}
    evidence = {k: v for k in ('error_category', 'error_origin', 'render_stage')
                if isinstance(v := fields.get(k), str) and v in _ENUMS[k]}
    if type(code := fields.get('exit_code')) is int and -(2**31) <= code < 2**32:
        evidence['exit_code'] = code
    raw_error = fields.get('error')
    if isinstance(raw_error, dict) and isinstance(raw_error.get('kind'), str):
        stack = raw_error.get('stack')
        frames = ((f.get('file'), f.get('line'), f.get('function'))
                  for f in stack[-_MAX_FRAMES:] if isinstance(f, dict)) if isinstance(stack, list) else ()
        error = safe_exception(raw_error['kind'], frames,
                               message=raw_error.get('message', ''), cause=raw_error.get('cause'))
        if isinstance(lines := raw_error.get('stack_lines'), list):
            error['stack_lines'] = [x for x in lines[-_MAX_FRAMES:] if type(x) is int and 0 < x < 10**9]
        evidence['error'] = error
    if admission := _safe_admission(fields.get('admission')):
        evidence['admission'] = admission
    return evidence


def _known_event(name):
    base, separator, outcome = name.rpartition('.')
    return name in _EVENTS or (separator and base in _EVENTS and outcome in ('started', 'completed', 'cancelled', 'failed'))


def _timestamp(stamp):
    return datetime.datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f').isoformat(timespec='milliseconds')


def _events_and_error(text):
    events, omitted, has_error = [], 0, False
    frames, error_name, error_message = [], None, ''
    in_traceback, error_timestamp, traceback_timestamp, previous_line = False, None, None, ''
    for line in text.splitlines():
        preceding_line, previous_line = previous_line, line
        if match := _EVENT_LINE.match(line):
            timestamp, name, payload = match.groups()
            if name == 'account_sign_in.failed':
                continue
            has_error |= name.endswith('.failed')
            if not _known_event(name):
                continue
            try:
                parsed, stamp = json.loads(payload), _timestamp(timestamp)
            except (ValueError, TypeError):
                continue
            if not isinstance(parsed, dict):
                continue
            params = (_safe_child_failure(parsed) if name == 'render_child_error'
                      else _safe_admission(parsed) if name == 'resource_admission'
                      else _numeric_fields(parsed))
            event = {'timestamp': stamp, 'event': name, 'parameters': params}
            if op := _EVENT_OPERATION.search(line, 0, match.start(2)):
                event['operation_id'] = op.group(1)
            if isinstance(parent := parsed.get('parent_operation_id'), str) and _OPERATION_ID.fullmatch(parent):
                event['parent_operation_id'] = parent
            events.append(event)
            if len(events) > _MAX_EVENTS:
                del events[0]
                omitted += 1
        elif line.strip() == 'Traceback (most recent call last):':
            in_traceback, frames, traceback_timestamp = True, [], None
            if header := _ERROR_HEADER.match(preceding_line):
                try:
                    traceback_timestamp = _timestamp(header.group(1))
                except ValueError:
                    pass
        elif in_traceback:
            if frame := _FRAME.match(line):
                frames = (frames + [(frame.group(1), int(frame.group(2)), frame.group(3))])[-_MAX_FRAMES:]
            elif match := _EXCEPTION.fullmatch(line) or _QUALIFIED_EXCEPTION.fullmatch(line):
                error_name, error_message = match.group(1), line.partition(':')[2].strip()
                has_error, error_timestamp, in_traceback = True, traceback_timestamp, False
    return events, has_error, error_name, error_message, frames, omitted, error_timestamp


def _normalize_message(message):
    message = message.lower()
    for pattern in (r'\b[0-9a-f]{8}-[0-9a-f-]{27,}\b', r'(?:[a-z]:)?[\\/][^\s\'\"]+',
                    r'\b[0-9a-f]{8,}\b', r'\b(?:0x)?[0-9a-f]*\d[0-9a-f]*\b', r'\d+'):
        message = re.sub(pattern, ' ', message)
    return ' '.join(message.split())[:200]


def _fingerprint(kind, platform, frames, message):
    frame_text = '|'.join('{}:{}:{}'.format(re.split(r'[/\\]', fn)[-1], line, func) for fn, line, func in frames[-3:][::-1])
    return hashlib.sha256(f'{kind}|{platform}|{frame_text}|{_normalize_message(message)}'.encode('utf-8', 'replace')).hexdigest()


def _safe_facts(facts, platform):
    result = {'platform': platform}
    for key in ('OpenFocus', 'python', 'numpy', 'opencv-python', 'opencv-python-headless',
                'scipy', 'torch', 'PyQt6', 'dtcwt', 'Pillow'):
        val = facts.get(key)
        if isinstance(val, str) and len(val) <= 32 and _VERSION.fullmatch(val):
            result[key] = val
    if type(cpu := facts.get('cpu_count')) is int and 0 <= cpu <= 65536:
        result['cpu_count'] = cpu
    if type(frozen := facts.get('frozen')) is bool:
        result['frozen'] = frozen
    if (machine := facts.get('machine')) in ('AMD64', 'x86_64', 'arm64', 'aarch64', 'x86', 'i386', 'i686'):
        result['machine'] = machine
    if isinstance(ram := facts.get('ram'), str) and (
            match := re.fullmatch(r'(\d{1,6}\.\d) GB total, (\d{1,6}\.\d) GB free', ram)):
        result['ram_total_gib'], result['ram_free_gib'] = float(match.group(1)), float(match.group(2))
    if type(gpu_acc := facts.get('gpu (neural acceleration)')) is bool:
        result['gpu_accelerated'] = gpu_acc
    for key in ('gpu', 'gpu_model', 'adapter'):
        if isinstance(gpu := facts.get(key), str) and _GPU_MODEL.fullmatch(gpu):
            result['gpu_model'] = gpu
            break
    return result


def _resolve_logs(log_text, crash_text):
    live_error = log_text is None and logging_setup.session_had_error()
    resolved_log = logging_setup.session_log_excerpt(_MAX_LOG_BYTES) if log_text is None else log_text
    if crash_text is None:
        path = diagnostics.crash_log_path()
        crash_text = ''
        if path is not None:
            try:
                with open(path, 'rb') as stream:
                    stream.seek(0, os.SEEK_END)
                    stream.seek(max(0, stream.tell() - _MAX_LOG_BYTES))
                    crash_text = stream.read(_MAX_LOG_BYTES).decode('utf-8', 'replace')
            except OSError:
                crash_text = ''
    return live_error, resolved_log, crash_text


def session_has_error(log_text=None, crash_text=None):
    live_error, log_text, crash_text = _resolve_logs(log_text, crash_text)
    return bool(live_error or crash_text.strip() or _events_and_error(log_text)[1])


def _json_text(value):
    return json.dumps(value, ensure_ascii=True, separators=(',', ':'), allow_nan=False)


def _pack_report(events, error, capture, facts, platform, signature, has_error, occurred_at,
                 app_version=None, build_channel=None):
    kind = error['kind']
    qualifier = error.get('native_kind') or error.get('outcome')
    display_kind = f"{kind} ({qualifier})" if qualifier else kind
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in (('system.json', facts), ('events.json', events),
                            ('error.json', error), ('capture.json', capture)):
            archive.writestr(name, _json_text(value))
    data = output.getvalue()
    if len(data) > MAX_BUNDLE_BYTES:
        raise ValueError('report bundle exceeds 2 MiB')
    entries, remaining = [], 7998
    for event in reversed(events[-25:]):
        encoded = _json_text(event)
        cost = len(encoded) + bool(entries)
        if cost <= remaining:
            entries.append(encoded)
            remaining -= cost
    excerpt = '[' + ','.join(reversed(entries)) + ']'
    return ReportBundle(data, signature, has_error, f'{kind}: diagnostic report',
                        f"{display_kind}; {len(error['stack_lines'])} stack frames",
                        excerpt, platform, occurred_at, app_version, build_channel)


def _capture_meta(log_text, omitted):
    return {'events_omitted': omitted, 'log_tail_trimmed': log_text.startswith('...(older lines trimmed;')}


def snapshot_sign_in_failure(record):
    """Capture only sign-in evidence, including before the reporting choice is set."""
    evidence = safe_sign_in_evidence(record.report_sign_in)
    if not all(key in evidence for key in ('method', 'stage', 'category')):
        return None
    timestamp = datetime.datetime.fromtimestamp(record.created).isoformat(timespec='milliseconds')
    event = {'timestamp': timestamp, 'event': 'account_sign_in.failed', 'parameters': evidence}
    error = {'kind': 'AccountError', 'stack_lines': [], 'timestamp': timestamp}
    platform = _platform()
    signature = _fingerprint('AccountError', platform, (), _json_text({
        key: evidence[key] for key in ('method', 'stage', 'category', 'status') if key in evidence
    }))
    return _pack_report([event], error, {}, {'platform': platform}, platform, signature, True, int(record.created))


def snapshot_failure(record, facts):
    """Capture this error with its bounded lead-up, while it is still in the log."""
    stamp = datetime.datetime.fromtimestamp(record.created).isoformat(timespec='milliseconds')
    frames, kind, message = [], 'Error', ''
    has_exc = bool(record.exc_info and record.exc_info[0] is not None)
    if has_exc:
        exc_type, exc, tb = record.exc_info
        kind, message = exc_type.__name__, str(exc) if exc is not None else ''
        frames = [(f.f_code.co_filename, line, f.f_code.co_name) for f, line in traceback.walk_tb(tb)]
    event_details = _numeric_fields(getattr(record, 'report_event_details', None))
    outcome, platform = event_details.get('load_outcome'), _platform()
    child = _safe_child_failure(getattr(record, 'report_child_evidence', None))
    operation = getattr(record, 'event', None)
    failed_event = (operation if isinstance(operation, str) and operation.endswith('.failed')
                    and _known_event(operation) else None)
    if failed_event in _SELECTION_MISTAKE_EVENTS and outcome in _SELECTION_MISTAKE_OUTCOMES:
        return None
    if not frames and not (not has_exc and not child and outcome):
        frames = [(record.pathname, record.lineno, record.funcName)]
    if child:
        error = child.get('error', safe_exception(kind, frames, message))
        child_frames = [(f['file'], f['line'], f['function']) for f in error.get('stack', ())]
        category = ':'.join(str(child[k]) for k in ('error_origin', 'error_category', 'exit_code') if k in child)
        signature = _fingerprint(f"{error['kind']}:{category}", platform, child_frames or frames,
                                 '' if child_frames else message)
    elif not has_exc and outcome:
        error = {'kind': 'StackLoadError', 'outcome': outcome, 'stack_lines': []}
        fp_fields = {'load_outcome': outcome}
        if failed_event:
            fp_fields['failed_event'] = failed_event
        if 'source' in event_details:
            fp_fields['source'] = event_details['source']
        signature = _fingerprint(f"{error['kind']}:{outcome}", platform, (), _json_text(fp_fields))
    else:
        error = safe_exception(kind, frames, message)
        signature = _fingerprint(kind, platform, frames, message)
    parameters = {**event_details, **child}
    if admission := _safe_admission(getattr(record.exc_info[1], 'admission', None) if has_exc else None):
        parameters.setdefault('admission', admission)
    if failed_event:
        parameters['failed_event'] = failed_event
    error['timestamp'] = stamp
    parameters.update(_numeric_fields(getattr(record, 'report_workload', None)))
    parameters['error'] = error
    log_text = logging_setup.session_log_excerpt(_LIVE_LOG_BYTES)
    events, _, _, _, _, omitted, _ = _events_and_error(log_text)
    events = [event for event in events if event['timestamp'] <= stamp]
    failure = {'timestamp': stamp, 'event': 'diagnostic_failure', 'parameters': parameters}
    if isinstance(op_id := getattr(record, 'operation_id', None), str) and _OPERATION_ID.fullmatch(op_id):
        failure['operation_id'] = op_id
    if len(events) >= _MAX_EVENTS:
        del events[0]
        omitted += 1
    events.append(failure)
    return _pack_report(events, error, _capture_meta(log_text, omitted), _safe_facts(facts, platform),
                        platform, signature, True, int(record.created))


def build_report_bundle(*, log_text=None, crash_text=None, facts=None, exc=None,
                        app_version=None, build_channel=None):
    """Build a bounded zip and safe metadata; raises ValueError if too large."""
    live_error, log_text, crash_text = _resolve_logs(log_text, crash_text)
    if app_version is not None:
        facts = {'frozen': build_channel == 'release'} if build_channel in ('release', 'development') else {}
    elif facts is None:
        facts = diagnostics.system_facts()
    platform = _platform()
    events, event_error, kind, message, frames, omitted, error_timestamp = _events_and_error(log_text)
    _, crash_error, crash_kind, crash_message, crash_frames, _, crash_timestamp = _events_and_error(crash_text)
    native_kind, native_frames = _native_error(crash_text)
    if exc is not None:
        kind, message = type(exc).__name__, str(exc)
        frames = [(f.filename, f.lineno, f.name) for f in traceback.extract_tb(exc.__traceback__)]
        native_kind, error_timestamp = None, None
    elif native_kind is not None:
        kind, message, frames, error_timestamp = None, '', native_frames, None
    elif crash_kind:
        kind, message, frames, error_timestamp = crash_kind, crash_message, crash_frames, crash_timestamp
    fingerprint_kind = f'native:{native_kind}' if native_kind is not None else kind or 'crash'
    fingerprint = _fingerprint(fingerprint_kind, platform, frames, message)
    error = safe_exception(kind or '', frames, message)
    if native_kind is not None:
        error.update(kind='Crash', native_kind=native_kind)
    elif kind is None and not (live_error and not crash_text.strip()):
        error['kind'] = 'Crash'
    if error_timestamp is not None:
        error['timestamp'] = error_timestamp
    occurred_at = (datetime.datetime.fromisoformat(error_timestamp).timestamp()
                   if error_timestamp else datetime.datetime.now().timestamp())
    return _pack_report(events, error, _capture_meta(log_text, omitted), _safe_facts(facts, platform),
                        platform, fingerprint,
                        bool(live_error or event_error or crash_error or crash_text.strip() or exc is not None),
                        int(occurred_at), app_version, build_channel)
