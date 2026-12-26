"""Regression tests for GUI startup lazy imports and monkeypatch seams."""
import os
import subprocess
import sys


def test_lazy_usage_analytics_defers_import_and_forwards(tmp_path):
    code = r'''
import os
import sys
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QObject
app = QApplication([])
from ui.lazy_usage_analytics import LazyUsageAnalytics
assert "ui.usage_analytics" not in sys.modules
window = QObject()
proxy = LazyUsageAnalytics(window)
assert "ui.usage_analytics" not in sys.modules
import ui.usage_analytics as real
calls = []
original_init = real.UsageAnalytics.__init__
def recording_init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    calls.append(self)
real.UsageAnalytics.__init__ = recording_init
assert proxy.enabled() is True
assert proxy.enabled() is True
assert len(calls) == 1
assert proxy._impl is calls[0]
'''
    env = dict(os.environ)
    env.update({
        "QT_QPA_PLATFORM": "offscreen",
        "OPENFOCUS_DISABLE_TELEMETRY": "1",
        "OPENFOCUS_DATA_DIR": str(tmp_path / "data"),
        "OPENFOCUS_LOG_DIR": str(tmp_path / "logs"),
    })
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_startup_availability_probe_waits_for_first_paint(tmp_path):
    """The accelerator probe must be armed by the first paint, not at construction."""
    code = r'''
import os
from PyQt6.QtWidgets import QApplication
import main

pollers = []
main._start_daemon_poller = lambda host, timer_attr, interval, target, poll_fn, **kwargs: pollers.append(timer_attr)
app = QApplication.instance() or QApplication([])
window = main.OpenFocus()
assert not pollers, pollers
assert not getattr(window, "_startup_probe_armed", False)
window.show()
assert not pollers, pollers
for _ in range(20):
    app.processEvents()
    if pollers:
        break
assert window._startup_probe_armed is True
assert any(name in ('_stackmff_probe_timer', '_device_probe_timer') for name in pollers), pollers
window._force_quit = True
window.close()
'''
    env = dict(os.environ)
    env.update({
        "QT_QPA_PLATFORM": "offscreen",
        "OPENFOCUS_DISABLE_TELEMETRY": "1",
        "OPENFOCUS_DATA_DIR": str(tmp_path / "data"),
        "OPENFOCUS_LOG_DIR": str(tmp_path / "logs"),
    })
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr or result.stdout
