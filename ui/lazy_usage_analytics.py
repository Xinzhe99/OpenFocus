"""Lazy QObject facade that imports desktop usage analytics on first use."""
from PyQt6.QtCore import QObject


class LazyUsageAnalytics(QObject):
    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._impl = None
        self._closed = False

    def _reporter(self):
        if self._impl is None:
            from ui.usage_analytics import UsageAnalytics
            self._impl = UsageAnalytics(self._window)
        return self._impl

    def __getattr__(self, name):
        return getattr(self._reporter(), name)

    def enabled(self):
        return self._reporter().enabled()

    def set_enabled(self, enabled):
        if (impl := self._impl) is not None:
            return impl.set_enabled(enabled)

    def start(self):
        if self._closed:  # The delayed start may come due after the window closed.
            return
        return self._reporter().start()

    def start_heartbeat(self, **kwargs):
        if self._closed:
            return
        return self._reporter().start_heartbeat(**kwargs)

    def shutdown(self, **kwargs):
        self._closed = True
        if (impl := self._impl) is not None:
            return impl.shutdown(**kwargs)
