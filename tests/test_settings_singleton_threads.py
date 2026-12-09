"""The settings store is created once when threads first read it together."""
import threading
import time

from utils import settings_store


def test_concurrent_first_reads_create_one_settings_store(monkeypatch, tmp_path):
    created = []

    class SlowSettings:
        Format = settings_store.QSettings.Format
        Scope = settings_store.QSettings.Scope

        def __init__(self, *args):
            created.append(threading.current_thread().name)
            # Hold the constructor open so racing threads overlap in it.
            time.sleep(0.05)

    monkeypatch.setenv("OPENFOCUS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(settings_store, "QSettings", SlowSettings)
    monkeypatch.setattr(settings_store, "_settings_singleton", None)

    threads_count = 8
    barrier = threading.Barrier(threads_count)
    results = [None] * threads_count

    def read(index):
        barrier.wait()
        results[index] = settings_store.get_settings()

    threads = [threading.Thread(target=read, args=(i,), name=f"decode-{i}")
               for i in range(threads_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert len(created) == 1
    assert all(result is results[0] for result in results)
    assert isinstance(results[0], SlowSettings)
