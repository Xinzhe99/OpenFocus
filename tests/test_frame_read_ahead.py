"""Passes over mapped frames ask the disk for the next frame ahead of use."""
import os
import time

import numpy as np
import pytest

from core import frame_storage, resource_policy
from core.source_frames import PreparedFrame, RetainedFrame, mapped_pixels
from fusion_methods import _openfocus_gpu


@pytest.fixture
def mapped(tmp_path):
    path = tmp_path / "frame.bin"
    array = np.memmap(path, dtype=np.uint16, mode="w+", shape=(40, 30, 3), offset=4096)
    array[:] = 7
    array.flush()
    yield path, array
    del array


def test_mapped_extent_covers_the_bytes_a_view_spans(mapped):
    path, array = mapped
    assert frame_storage._mapped_extent(array) == (str(path), 4096, array.nbytes)
    rows = array[10:20]
    assert frame_storage._mapped_extent(rows) == (str(path), 4096 + 10 * 30 * 3 * 2, rows.nbytes)
    # A reversed-channel view spans the same bytes as its frame.
    assert frame_storage._mapped_extent(array[..., ::-1]) == (str(path), 4096, array.nbytes)
    columns = array[:, 5:9, 1]
    assert frame_storage._mapped_extent(columns) == (
        str(path), 4096 + (5 * 3 + 1) * 2, (39 * 30 * 3 + 3 * 3) * 2 + 2)
    flipped = array[::-1, ::-2]
    assert frame_storage._mapped_extent(flipped) == (str(path), 4096 + 3 * 2, array.nbytes - 3 * 2)
    assert frame_storage._mapped_extent(np.zeros((4, 4), np.uint16)) is None
    assert frame_storage._mapped_extent(array[:0]) is None


def test_mapped_extent_needs_no_numpy_byte_bounds(mapped, monkeypatch):
    """NumPy 2 removed numpy.byte_bounds from the top-level namespace."""
    path, array = mapped
    monkeypatch.delattr(np, "byte_bounds", raising=False)
    assert frame_storage._mapped_extent(array[2:4]) == (str(path), 4096 + 2 * 180, 2 * 180)


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="no posix_fadvise")
def test_read_ahead_hints_only_within_the_comfortable_memory_share(mapped, monkeypatch):
    path, array = mapped
    hinted = []
    real_fadvise = os.posix_fadvise

    def record(fd, offset, length, advice):
        hinted.append((offset, length, advice))
        return real_fadvise(fd, offset, length, advice)

    monkeypatch.setattr(frame_storage, "_READ_AHEAD_PIECE", 4096)
    monkeypatch.setattr(frame_storage.os, "posix_fadvise", record)
    monkeypatch.setattr(resource_policy, "ram_budget", lambda _snapshot: array.nbytes)
    assert not frame_storage.read_ahead(array)  # the frame does not fit twice

    monkeypatch.setattr(resource_policy, "ram_budget", lambda _snapshot: 2 * array.nbytes)
    assert frame_storage.read_ahead(array)
    deadline = time.monotonic() + 10
    while sum(length for _, length, _ in hinted) < array.nbytes and time.monotonic() < deadline:
        time.sleep(0.01)
    assert hinted[0] == (4096, 4096, os.POSIX_FADV_WILLNEED)
    assert sum(length for _, length, _ in hinted) == array.nbytes
    assert hinted[-1][0] + hinted[-1][1] == 4096 + array.nbytes

    assert not frame_storage.read_ahead(np.zeros((40, 30, 3), np.uint16))


def test_mapped_pixels_never_resolves_a_frame(mapped):
    _path, array = mapped
    assert mapped_pixels(array) is array
    assert mapped_pixels(np.zeros(3)) is None
    assert mapped_pixels(PreparedFrame(source=array, processor=None, shape=array.shape,
                                       dtype=array.dtype)) is array
    retained = RetainedFrame(source=None, processor=None, shape=array.shape,
                             dtype=array.dtype, pixels=array)
    assert mapped_pixels(retained) is array


@pytest.mark.parametrize("prefetch", [False, True])
def test_frame_passes_hint_the_next_mapped_frame(tmp_path, monkeypatch, prefetch):
    frames = [np.memmap(tmp_path / f"{index}.bin", dtype=np.uint8, mode="w+", shape=(8, 8))
              for index in range(4)]
    items = [frames[0], np.zeros((8, 8), np.uint8), frames[2], frames[3]]
    hinted = []
    monkeypatch.setattr(frame_storage, "read_ahead",
                        lambda image: hinted.append(image) or True)

    def prepare(index, _item, _cancelled):
        return index

    if prefetch:
        passes = _openfocus_gpu._iter_prefetched(items, prepare, enabled=True, max_in_flight=1)
    else:
        passes = _openfocus_gpu._iter_prefetched(items, prepare, enabled=False)
    seen = []
    for index, _ in passes:
        seen.append((index, len(hinted)))
    # Handing out frame 1 hints frame 2, handing out frame 2 hints frame 3;
    # frame 0 is in use at once and frame 1 is not mapped.
    assert seen == [(0, 0), (1, 1), (2, 2), (3, 2)]
    assert hinted[0] is frames[2] and hinted[1] is frames[3]


def test_a_failed_hint_never_stops_a_pass(tmp_path, monkeypatch):
    frames = [np.memmap(tmp_path / f"{index}.bin", dtype=np.uint8, mode="w+", shape=(8, 8))
              for index in range(3)]

    def broken(_image):
        raise AttributeError("hint failed")
    monkeypatch.setattr(frame_storage, "read_ahead", broken)
    got = list(_openfocus_gpu._iter_prefetched(frames, lambda index, _item, _c: index, enabled=False))
    assert got == [(0, 0), (1, 1), (2, 2)]
