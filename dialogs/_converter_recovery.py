"""Store converter workspace state independently of startup preferences."""
import json

from PyQt6.QtCore import QIODevice, QSaveFile

from utils.app_paths import user_data_dir
from utils.logging_setup import get_logger

_MAX_ATTEMPTS_PER_FILE = 3
_MAX_HISTORY_SOURCES = 2000


def _trim_history(history):
    """Bound per-file retry history and total tracked sources."""
    if not isinstance(history, dict):
        return {}
    items = list(history.items())[-_MAX_HISTORY_SOURCES:]
    return {src: (rec[-_MAX_ATTEMPTS_PER_FILE:] if isinstance(rec, list) else rec) for src, rec in items}


def load_workspace():
    try:
        with (user_data_dir() / 'converter-workspace.json').open(encoding='utf-8') as stream:
            state = json.load(stream)
        if isinstance(state, dict) and state.get('version') == 1:
            if 'history' in state:
                state['history'] = _trim_history(state['history'])
            return state
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        get_logger(__name__).warning('Could not read converter workspace: %s', exc)
    return {}


def save_workspace(choices, sources, history):
    path = user_data_dir() / 'converter-workspace.json'
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(
            dict(version=1, choices=choices, sources=sources, history=_trim_history(history)),
            ensure_ascii=False, separators=(',', ':'),
        ).encode('utf-8')
        stream = QSaveFile(str(path))
        if not stream.open(QIODevice.OpenModeFlag.WriteOnly) or stream.write(payload) != len(payload) or not stream.commit():
            raise OSError(stream.errorString())
    except (OSError, ValueError) as exc:
        get_logger(__name__).warning('Could not save converter workspace: %s', exc)
        return False
    return True
