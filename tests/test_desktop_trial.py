"""The desktop trial follows a durable 72-hour window."""
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QLockFile

from ui import desktop_trial
from ui.desktop_trial import DesktopTrial, TrialStatus

_DAY_MS = 24 * 60 * 60 * 1000


@pytest.fixture
def clock(monkeypatch, tmp_path):
    monkeypatch.setenv('OPENFOCUS_DATA_DIR', str(tmp_path))
    clock = SimpleNamespace(wall=1_800_000_000_000, steady=20_000)
    monkeypatch.setattr(desktop_trial, '_wall_ms', lambda: clock.wall)
    monkeypatch.setattr(desktop_trial, '_steady_ms', lambda: clock.steady)
    return clock


def test_trial_starts_on_selection_and_expires_exactly_at_72_hours(clock):
    trial = DesktopTrial()
    assert trial.status() is TrialStatus.AVAILABLE
    clock.wall += 5 * _DAY_MS  # Time spent before opting in does not count.
    assert trial.start()
    clock.wall += 3 * _DAY_MS - 1
    rested = DesktopTrial()
    assert rested.remaining_ms() == 1
    assert rested.start()
    clock.wall += 1
    assert rested.status() is TrialStatus.EXPIRED
    clock.wall -= _DAY_MS
    assert not DesktopTrial().start()
    assert DesktopTrial().status() is TrialStatus.EXPIRED


def test_wall_clock_rollback_does_not_extend_a_running_trial(clock):
    trial = DesktopTrial()
    assert trial.start()
    clock.wall += 2 * _DAY_MS
    clock.steady += 3 * _DAY_MS
    assert trial.status() is TrialStatus.EXPIRED
    assert DesktopTrial().status() is TrialStatus.EXPIRED


def test_wall_clock_before_original_start_does_not_give_another_trial(clock):
    assert DesktopTrial().start()
    clock.wall -= _DAY_MS
    assert DesktopTrial().status() is TrialStatus.EXPIRED


def test_two_clients_share_the_first_successful_start(clock):
    first, second = DesktopTrial(), DesktopTrial()
    assert first.start()
    clock.wall += _DAY_MS
    assert second.start()
    assert second.remaining_ms() == 2 * _DAY_MS
    assert DesktopTrial().remaining_ms() == 2 * _DAY_MS


def test_busy_storage_cannot_admit_a_trial_and_can_be_retried(clock, tmp_path):
    trial = DesktopTrial()
    lock = QLockFile(str(tmp_path / 'desktop-trial.lock'))
    assert lock.tryLock(0)
    try:
        assert not trial.start()
        assert trial.status() is TrialStatus.AVAILABLE
    finally:
        lock.unlock()
    assert trial.start()
    assert DesktopTrial().status() is TrialStatus.ACTIVE


@pytest.mark.parametrize('record', [b'', b'broken', b'1' * 64])
def test_corrupt_record_cannot_grant_a_new_trial(clock, tmp_path, record):
    path = tmp_path / 'desktop-trial'
    path.write_bytes(record)
    trial = DesktopTrial()
    assert trial.status() is TrialStatus.UNAVAILABLE
    assert not trial.start()
    trial.remember_account()
    assert DesktopTrial().status() is TrialStatus.ACCOUNT


def test_account_disables_trial_offers_for_another_launch(clock):
    previously_available = DesktopTrial()
    assert DesktopTrial().start()
    active = DesktopTrial()
    active.remember_account()
    assert active.remaining_ms() == 0
    assert not previously_available.start()
    assert DesktopTrial().status() is TrialStatus.ACCOUNT


def test_windows_builds_share_a_trial_while_test_profiles_stay_isolated(clock, tmp_path, monkeypatch):
    shared = tmp_path / 'local' / 'OpenFocus'
    portable, installed = tmp_path / 'portable', tmp_path / 'installed'
    monkeypatch.setattr(desktop_trial, 'shared_account_device_dir', lambda: shared)
    monkeypatch.delenv('OPENFOCUS_DATA_DIR')
    monkeypatch.setattr(desktop_trial, 'user_data_dir', lambda: portable)
    assert DesktopTrial().start()
    monkeypatch.setattr(desktop_trial, 'user_data_dir', lambda: installed)
    assert DesktopTrial().status() is TrialStatus.ACTIVE
    monkeypatch.setenv('OPENFOCUS_DATA_DIR', str(installed))
    assert DesktopTrial().status() is TrialStatus.AVAILABLE
