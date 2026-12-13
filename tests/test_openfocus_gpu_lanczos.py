"""OpenCL Lanczos4 ingest accuracy in source units and normalized HWC layout."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core._lanczos_warp import weight_table
from core._perspective_gpu import _CHECK_MATRICES
from core.openfocus_alignment import AlignmentTransform, SourceFingerprint
from fusion_methods._openfocus_gpu import _device
from fusion_methods._openfocus_gpu_lanczos import (
    _rounding_edges, lanczos_program, lanczos_weight_buffers, run_lanczos_ingest, supports_exact_lanczos,
)
from fusion_methods._openfocus_gpu_post import GpuPostChain


def test_lanczos_phase_tables():
    q15, fp32 = weight_table(np.uint8), weight_table(np.uint16)
    assert q15.shape == fp32.shape == (1024, 64)
    assert q15.dtype == np.int16 and fp32.dtype == np.float32
    np.testing.assert_array_equal(q15.sum(axis=1), 32768)


def test_requires_fp64_and_round_to_nearest():
    cl = pytest.importorskip('pyopencl')
    device = SimpleNamespace(endian_little=True, extensions='cl_khr_fp64',
                             double_fp_config=cl.device_fp_config.ROUND_TO_NEAREST)
    assert supports_exact_lanczos(device)
    device.extensions = 'cl_khr_fp16'
    assert not supports_exact_lanczos(device)
    device.extensions, device.double_fp_config = 'cl_khr_fp64', 0
    assert not supports_exact_lanczos(device)


@pytest.fixture(scope='module')
def chain():
    cl = pytest.importorskip('pyopencl')
    device = _device(cl)
    if device is None or not supports_exact_lanczos(device):
        pytest.skip('OpenCL GPU with fp64 and round-to-nearest unavailable')
    gpu = GpuPostChain()
    print(f'\nLanczos4 GPU: {gpu.device_name}')
    lanczos_weight_buffers(gpu.cl, gpu.ctx, gpu.device)
    lanczos_program(gpu.cl, gpu.device, gpu.ctx)
    return gpu


def _image(dtype, channels, height, width):
    peak = np.iinfo(dtype).max
    shape = (height, width) if channels == 1 else (height, width, channels)
    image = np.random.default_rng(4916).integers(0, peak + 1, shape, dtype)
    ramp = np.linspace(0, peak, width, dtype=dtype)
    image[:height // 3] = ramp if channels == 1 else ramp[:, None]
    image[height // 3:2 * height // 3] = 0
    image[height // 2, width // 2] = peak
    return image


def _rotation(image):
    height, width = image.shape[:2]
    f8 = (width / 2 + 0.75, height / 2 - 0.4, width / 2, height / 2, 3.5, 1.04, 0.98, 1.)
    source = SourceFingerprint(image.shape, image.dtype.str, '')
    return AlignmentTransform(1, f8, f8, source, 0).inverse_matrix


def _ingest(chain, image, matrix, *, gain=None, hi=None, dst_shape=None, post=False):
    import pyopencl as cl

    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]
    dst_shape = dst_shape or (height, width)
    result = np.empty(dst_shape + image.shape[2:], np.float32)
    src = cl.Buffer(chain.ctx, cl.mem_flags.READ_ONLY, image.nbytes)
    dst = cl.Buffer(chain.ctx, cl.mem_flags.WRITE_ONLY, result.nbytes)
    transfer = chain.tq if chain.tq is not None else chain.q
    upload = cl.enqueue_copy(transfer, src, image, is_blocking=False)
    transfer.flush()
    args = dict(src_shape=(height, width, channels), dst_shape=dst_shape, src_dtype=image.dtype,
                matrix=matrix, gain=gain, wait_for=[upload])
    if post:
        event = chain.ingest_to_device_buffer(chain.q, src, dst, **args)
    else:
        event = run_lanczos_ingest(chain, chain.q, src, dst, hi=hi, **args)
    chain.q.flush()
    cl.enqueue_copy(transfer, result, dst, wait_for=[event], is_blocking=True)
    return result


def _reference(image, matrix, shape):
    return cv2.warpPerspective(image, matrix, shape[::-1], flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [1, 3])
@pytest.mark.parametrize('shape', [(96, 128), (256, 256)])
def test_lanczos_matches_inverse_warp(chain, dtype, channels, shape):
    image = _image(dtype, channels, *shape)
    ties = np.diag([65 / 64, 1., 1.])
    np.testing.assert_array_equal(_rounding_edges(ties, *shape), np.indices(shape)[1] % 2 == 1)
    worst = 0.0
    for matrix in (*_CHECK_MATRICES, _rotation(image), ties):
        actual = _ingest(chain, image, matrix)
        expected = _reference(image, matrix, shape)
        diff = np.abs(actual - expected)
        assert diff.max() <= 1, matrix
        assert diff.mean() <= 0.01, matrix
        np.testing.assert_array_equal(diff[~_rounding_edges(matrix, *shape)], 0, err_msg=str(matrix))
        worst = max(worst, float(diff.max()))
    print(f'{dtype.__name__} {shape} C{channels} max error {worst:g}')


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_gain_and_clipping_after_rounding(chain, dtype):
    image = _image(dtype, 3, 96, 128)
    matrix, shape = _CHECK_MATRICES[1], (79, 113)
    gain = np.array([1.25, 0.9, 1.1], np.float32)
    hi = np.float32(np.iinfo(dtype).max * 0.8)
    expected = np.clip(_reference(image, matrix, shape) * gain, 0, hi)
    actual = _ingest(chain, image, matrix, gain=gain, hi=hi, dst_shape=shape)
    error = np.abs(actual - expected).max()
    print(f'{dtype.__name__} exposure max error {error:g}')
    assert actual.min() == 0 and actual.max() == hi
    assert error <= 1.25


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [1, 3])
def test_identity_matches_post_ingest_layout(chain, dtype, channels):
    image = _image(dtype, channels, 67, 91)
    gain = np.array([1.25, 0.9, 1.1], np.float32)
    expected = _ingest(chain, image, None, gain=gain, post=True)
    actual = _ingest(chain, image, np.eye(3), gain=gain / np.float32(np.iinfo(dtype).max), hi=1.)
    np.testing.assert_array_equal(actual, expected)


def test_fourth_channel_has_unity_gain(chain):
    image = _image(np.uint8, 4, 33, 51)
    actual = _ingest(chain, image, None, gain=(0.5, 1.5, 0.25))
    np.testing.assert_array_equal(actual[..., 3], image[..., 3])
