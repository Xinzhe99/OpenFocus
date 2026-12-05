"""Local desktop trial state. Account sessions remain in the account store."""
import os
import time
from enum import Enum
from pathlib import Path

from PyQt6.QtCore import QIODevice, QLockFile, QSaveFile

from utils.app_paths import shared_account_device_dir, user_data_dir
from utils.logging_setup import get_logger

_DURATION_MS = 72 * 60 * 60 * 1000
_logger = get_logger(__name__)


class TrialStatus(Enum):
    AVAILABLE = 'available'
    ACTIVE = 'active'
    EXPIRED = 'expired'
    ACCOUNT = 'account'
    UNAVAILABLE = 'unavailable'


def _trial_path() -> Path:
    # Installed and portable Windows builds use the same trial for the OS user.
    shared = None if os.environ.get('OPENFOCUS_DATA_DIR') else shared_account_device_dir()
    return (shared or user_data_dir()) / 'desktop-trial'


def _wall_ms() -> int:
    return time.time_ns() // 1_000_000


def _steady_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class DesktopTrial:
    def __init__(self):
        self._path = _trial_path()
        self._record = self._read()
        self._steady_deadline = self._deadline(self._record)

    def _read(self) -> int | TrialStatus:
        try:
            with self._path.open('rb') as stream:
                record = stream.read(16)
        except FileNotFoundError:
            return TrialStatus.AVAILABLE
        except OSError:
            return TrialStatus.UNAVAILABLE
        if record == b'account':
            return TrialStatus.ACCOUNT
        if record == b'expired':
            return TrialStatus.EXPIRED
        if len(record) < 16 and record.isdigit() and (started := int(record)) > 0:
            return started
        return TrialStatus.UNAVAILABLE

    @staticmethod
    def _deadline(record: int | TrialStatus) -> int:
        if isinstance(record, int):
            return _steady_ms() + (record + _DURATION_MS - _wall_ms())
        return 0

    def _replace(self, replacement: int | TrialStatus, *, expected=None) -> int | TrialStatus:
        self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = QLockFile(str(self._path.with_suffix('.lock')))
        if not lock.tryLock(0):
            raise OSError('Could not lock the desktop trial record')
        try:
            current = self._read()
            if current == replacement or (expected is not None and current != expected):
                return current
            raw = str(replacement if isinstance(replacement, int) else replacement.value).encode('ascii')
            output = QSaveFile(str(self._path))
            if not output.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError('Could not open the desktop trial record')
            if output.write(raw) != len(raw):
                output.cancelWriting()
                raise OSError('Could not write the desktop trial record')
            if not output.commit():
                raise OSError('Could not save the desktop trial record')
            return replacement
        finally:
            lock.unlock()

    def status(self) -> TrialStatus:
        if self.remaining_ms():
            return TrialStatus.ACTIVE
        assert isinstance(self._record, TrialStatus)
        return self._record

    def remaining_ms(self) -> int:
        started = self._record
        if not isinstance(started, int):
            return 0
        elapsed = _wall_ms() - started
        if elapsed >= 0:
            remaining = min(_DURATION_MS - elapsed, self._steady_deadline - _steady_ms())
            if remaining > 0:
                return remaining
        self._record = TrialStatus.EXPIRED
        try:
            if self._replace(TrialStatus.EXPIRED, expected=started) is TrialStatus.ACCOUNT:
                self._record = TrialStatus.ACCOUNT
        except OSError as exc:
            _logger.warning('Could not persist desktop trial expiry: %s', exc)
        return 0

    def start(self) -> bool:
        if self._record is TrialStatus.AVAILABLE:
            try:
                self._record = self._replace(_wall_ms(), expected=TrialStatus.AVAILABLE)
                self._steady_deadline = self._deadline(self._record)
            except OSError as exc:
                _logger.warning('Could not start the desktop trial: %s', exc)
        return self.remaining_ms() > 0

    def remember_account(self) -> None:
        if self._record is TrialStatus.ACCOUNT:
            return
        self._record = TrialStatus.ACCOUNT
        try:
            self._replace(TrialStatus.ACCOUNT)
        except OSError as exc:
            _logger.warning('Could not record previous desktop sign-in: %s', exc)
