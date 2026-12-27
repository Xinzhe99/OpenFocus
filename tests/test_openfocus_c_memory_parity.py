"""Bit-exact parity for OpenFocus C session band buffers and uint16 input reuse."""
import numpy as np
import pytest

from core._native import load_native


def _native():
    native = load_native()
    if native is None or not hasattr(native, 'OpenFocusCGammaSession'):
        pytest.skip('native extension is not built')
    return native


def _run_c_session(native, frames, *, threads, padded=False):
    height, width, channels = frames[0].shape
    session = native.OpenFocusCGammaSession(
        height, width, channels, 4.0, False, threads, frames[0].dtype == np.uint8)
    try:
        for index, frame in enumerate(frames):
            if padded and frame.dtype == np.uint16:
                storage = np.empty((height, width + 7, channels), dtype=frame.dtype)
                storage[:, :width] = frame
                session.process_frame(storage[:, :width], index, threads)
            else:
                session.process_frame(frame, index, threads)
        out = np.empty((height, width, channels), np.uint8 if frames[0].dtype == np.uint8 else np.float32)
        session.finalize(out, frames[0].dtype == np.uint8, threads)
        return out
    finally:
        session.release()


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16], ids=['8bit', '16bit'])
def test_c_gamma_session_matches_across_thread_bands(dtype):
    native = _native()
    rng = np.random.default_rng(29)
    high = np.iinfo(dtype).max + 1
    frames = [rng.integers(0, high, (260, 300, 3), dtype=dtype) for _ in range(3)]

    single = _run_c_session(native, frames, threads=1)
    parallel = _run_c_session(native, frames, threads=4)

    assert parallel.shape == single.shape
    assert parallel.dtype == single.dtype
    np.testing.assert_array_equal(parallel, single)


def test_c_contiguous_u16_input_matches_strided_input():
    native = _native()
    rng = np.random.default_rng(31)
    frames = [rng.integers(0, 65536, (260, 300, 3), dtype=np.uint16) for _ in range(3)]

    contiguous = _run_c_session(native, frames, threads=2)
    padded = _run_c_session(native, frames, threads=2, padded=True)

    np.testing.assert_array_equal(contiguous, padded)
