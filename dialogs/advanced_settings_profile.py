"""The version 1 Advanced Settings profile format and its background file IO."""
import json
from pathlib import Path

from PyQt6.QtCore import QIODevice, QObject, QRunnable, QSaveFile, pyqtSignal

from constants import (
    RETOUCH_UNDO_MAX_MIB, RETOUCH_UNDO_MAX_STROKES,
    TILE_BLOCK_MAX, TILE_BLOCK_MIN, TILE_OVERLAP_MAX, TILE_THRESHOLD_MAX, TILE_THRESHOLD_MIN,
)
from utils.export_paths import valid_output_prefix


PROFILE_VERSION = 1
MAX_PROFILE_BYTES = 256 * 1024
REG_WIDTH_MIN = 64
REG_WIDTH_MAX = 8192


def _int_in(minimum, maximum):
    return lambda value: type(value) is int and minimum <= value <= maximum


def _float_in(minimum, maximum):
    return lambda value: (
        isinstance(value, (int, float))
        and type(value) is not bool
        and minimum <= float(value) <= maximum
    )


def _bool(value):
    return type(value) is bool


def _portable_text(value, limit):
    return (isinstance(value, str) and len(value) <= limit
            and len(value.encode('utf-16-le')) <= 2 * limit
            and all(char.isprintable() and char not in '/\\:' for char in value))


# Add options individually. These fields use the ordinary main-window settings
# commit. Paths, permissions, identities, and feature-specific files are excluded.
PORTABLE_FIELDS = {
    'experimental_features': _bool,
    'legacy_features': _bool,
    'resource_preference': lambda value: value in ('balanced', 'responsive', 'maximum'),
    'tile_enabled': _bool,
    'tile_block_size': _int_in(TILE_BLOCK_MIN, TILE_BLOCK_MAX),
    'tile_overlap': _int_in(0, TILE_OVERLAP_MAX),
    'tile_threshold': _int_in(TILE_THRESHOLD_MIN, TILE_THRESHOLD_MAX),
    'reg_downscale_width': _int_in(REG_WIDTH_MIN, REG_WIDTH_MAX),
    'output_name_prefix': lambda value: valid_output_prefix(value) and _portable_text(value, 40),
    'output_filename_template': lambda value: _portable_text(value, 160) and value == value.strip(),
    'render_complete_sound': _bool,
    'strip_exif_on_export': _bool,
    'export_copy_path': lambda value: value in ('default', 'always', 'never'),
    'enable_ui_icc_preview': _bool,
    'restore_last_stack': _bool,
    'ask_load_scale': _bool,
    'retouch_undo_strokes': _int_in(1, RETOUCH_UNDO_MAX_STROKES),
    'retouch_undo_mib': _int_in(1, RETOUCH_UNDO_MAX_MIB),
    'ecc_iterations': _int_in(1, 1000),
    'ecc_epsilon': _float_in(1e-8, 1e-2),
}


class ProfileError(ValueError):
    def __init__(self, key, **details):
        super().__init__(key)
        self.key = key
        self.details = details


def _validated_fields(fields):
    validated = {}
    for key, check in PORTABLE_FIELDS.items():
        if key in fields:
            value = fields[key]
            try:
                valid = check(value)
            except UnicodeError:
                valid = False
            if not valid:
                raise ProfileError('settings_profile_invalid_field', field=key)
            validated[key] = value
    if {'tile_block_size', 'tile_overlap'} <= validated.keys():
        validate_tile_values(validated['tile_block_size'], validated['tile_overlap'])
    return validated


def validate_tile_values(block, overlap):
    if overlap > min(TILE_OVERLAP_MAX, block // 2):
        raise ProfileError('settings_profile_invalid_field', field='tile_overlap')


def _reject_constant(_value):
    raise ProfileError('settings_profile_invalid')


def _read_profile(path):
    path = Path(path)
    if not path.is_file():
        raise ProfileError('settings_profile_read_error')
    with path.open('rb') as source:
        data = source.read(MAX_PROFILE_BYTES + 1)
    if len(data) > MAX_PROFILE_BYTES:
        raise ProfileError('settings_profile_too_large', kib=MAX_PROFILE_BYTES // 1024)
    try:
        document = json.loads(data.decode('utf-8-sig'), parse_constant=_reject_constant)
    except ProfileError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ProfileError('settings_profile_invalid') from exc
    if not isinstance(document, dict):
        raise ProfileError('settings_profile_invalid')
    version = document.get('version')
    if type(version) is not int or version != PROFILE_VERSION:
        raise ProfileError('settings_profile_version')
    fields = document.get('settings')
    if not isinstance(fields, dict):
        raise ProfileError('settings_profile_invalid')
    return _validated_fields(fields)


def _write_profile(path, snapshot):
    fields = _validated_fields(snapshot)
    payload = (json.dumps({'version': PROFILE_VERSION, 'settings': fields},
                          ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    output = QSaveFile(path)
    if not output.open(QIODevice.OpenModeFlag.WriteOnly):
        raise ProfileError('settings_profile_write_error')
    if output.write(payload) != len(payload):
        output.cancelWriting()
        raise ProfileError('settings_profile_write_error')
    if not output.commit():
        raise ProfileError('settings_profile_write_error')


class ProfileSignals(QObject):
    finished = pyqtSignal(object, object, object)


class ProfileIO(QRunnable):
    def __init__(self, signals, request, path, snapshot):
        super().__init__()
        self.signals = signals
        self.request = request
        self.path = path
        self.snapshot = snapshot

    def run(self):
        result = error = None
        try:
            if self.snapshot is None:
                result = _read_profile(self.path)
            else:
                _write_profile(self.path, self.snapshot)
        except ProfileError as exc:
            error = ProfileError(exc.key, **exc.details)
        except OSError:
            key = ('settings_profile_read_error' if self.snapshot is None
                   else 'settings_profile_write_error')
            error = ProfileError(key)
        self.signals.finished.emit(self.request, result, error)
