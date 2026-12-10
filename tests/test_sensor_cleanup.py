"""Focused contracts for opt-in sensor-coordinate cleanup."""
import cv2
import numpy as np
import pytest
from PIL import Image

from utils.sensor_cleanup import (
    SensorCleanupCancelled,
    cleanup_sensor_image,
    load_sensor_defect_mask,
    repair_persistent_defects,
    validate_sensor_source_orientation,
)


def _save_mask(tmp_path, mask):
    path = tmp_path / "mask.png"
    assert cv2.imwrite(str(path), mask)
    return path


@pytest.mark.parametrize('dtype,scale', [(np.uint8, 1), (np.uint16, 257)])
def test_repairs_persistent_sites_without_touching_transient_ones(dtype, scale):
    from core.source_frames import resolve_frame

    frames = [np.full((260, 18, 4), (90 * scale, 100 * scale, 110 * scale, 200 * scale), dtype)
              for _ in range(3)]
    for index, frame in enumerate(frames):
        frame[256, 7, 2] = (250 + index) * scale
        frame[0, 5, 1] = 0
        frame[30, index * 3, 0] = 240 * scale
    originals = [frame.copy() for frame in frames]
    repaired = repair_persistent_defects(frames)
    for frame, original, output in zip(frames, originals, repaired):
        expected = original.copy()
        expected[256, 7, 2] = 110 * scale
        expected[0, 5, 1] = 100 * scale
        np.testing.assert_array_equal(resolve_frame(output), expected)
        np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize('limit', [0, 32768])
@pytest.mark.parametrize('shape', [(1, 21), (17, 21)])
def test_repairs_matching_polarity_at_edges_and_excludes_clusters(monkeypatch, limit, shape):
    from core.source_frames import resolve_frame
    from utils import sensor_cleanup

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', limit)
    gray = np.full(shape, 101, np.uint8)
    color = np.full(shape + (4,), (20002, 21002, 20003, 12345), np.uint16)
    # An isolated corner defect has fewer than eight valid neighbors.
    gray[0, 0], color[0, 0, 1] = 251, 65535
    gray[0, 3], color[0, 3, 1] = 251, 0  # Changed polarity.
    gray[0, 7:9] = [251, 0]
    color[0, 7:9, 1] = [65535, 0]  # Adjacent opposite-polarity sites.
    color[0, 1, :3] = (20001, 21001, 20004)
    color[0, 16, 3] = 65535  # Alpha cannot create a repair site.
    frames = [gray, color]
    corrected, report = repair_persistent_defects(frames, return_report=True)
    assert (report.width, report.height, report.count) == (shape[1], shape[0], 1)
    image = sensor_cleanup.visualize_defect_map(report)
    assert image.shape == shape and image.dtype == np.uint8
    np.testing.assert_array_equal(np.argwhere(image == 255), [[0, 0]])

    for frame, descriptor in zip(frames, corrected):
        expected = frame.copy()
        neighboring = frame[:2, :2].reshape(-1, *frame.shape[2:])[1:]
        expected[0, 0] = np.rint(np.median(neighboring, axis=0))
        np.testing.assert_array_equal(resolve_frame(descriptor), expected)


def test_disabled_cleanup_leaves_input_untouched():
    image = np.arange(48, dtype=np.uint16).reshape(4, 4, 3)
    assert cleanup_sensor_image(image) is image


def test_mask_repairs_from_original_unmasked_neighbors_and_preserves_alpha(tmp_path):
    image = np.full((10, 10, 4), (1001, 2002, 3003, 4004), dtype=np.uint16)
    image[4, 4, :3] = 65535
    image[4, 5, :3] = 0
    image[4, 4, 3] = 777
    original = image.copy()
    mask = np.zeros((10, 10), np.uint8)
    mask[4, 4:6] = 255
    result = cleanup_sensor_image(image, _save_mask(tmp_path, mask))
    np.testing.assert_array_equal(result[4, 4, :3], [1001, 2002, 3003])
    np.testing.assert_array_equal(result[4, 5, :3], [1001, 2002, 3003])
    np.testing.assert_array_equal(result[..., 3], image[..., 3])
    np.testing.assert_array_equal(image, original)
    assert result.dtype == np.uint16


def test_mask_is_loaded_once_and_reports_extent_and_coverage(tmp_path):
    mask = np.zeros((10, 20), np.uint16)
    mask[3, 4] = 1
    path = _save_mask(tmp_path, mask)
    loaded = load_sensor_defect_mask(path)
    assert (loaded.width, loaded.height, loaded.coverage) == (20, 10, 0.005)
    path.unlink()
    image = np.full((10, 20), 31, np.uint8)
    image[3, 4] = 250
    assert cleanup_sensor_image(image, loaded)[3, 4] == 31
    with pytest.raises(ValueError, match="dimensions"):
        cleanup_sensor_image(image[:9], loaded)


@pytest.mark.parametrize("mask", [
    np.full((10, 10), 127, np.uint8),
    np.full((10, 10, 3), 255, np.uint8),
    np.pad(np.full((2, 6), 255, np.uint8), ((0, 8), (0, 4))),
])
def test_reject_invalid_mask(tmp_path, mask):
    with pytest.raises(ValueError):
        load_sensor_defect_mask(_save_mask(tmp_path, mask))


def test_reject_mixed_nonzero_mask_values(tmp_path):
    mask = np.zeros((10, 10), np.uint8)
    mask[0, :2] = [1, 255]
    with pytest.raises(ValueError, match="one nonzero"):
        load_sensor_defect_mask(_save_mask(tmp_path, mask))


def test_reject_defect_without_clean_neighbors(tmp_path):
    mask = np.zeros((20, 20), np.uint8)
    mask[4:7, 4:7] = 255
    with pytest.raises(ValueError, match="no unmasked neighbor"):
        cleanup_sensor_image(np.zeros((20, 20), np.uint8), _save_mask(tmp_path, mask))


@pytest.mark.parametrize("dtype,base,noise", [(np.uint8, 90, 3), (np.uint16, 30001, 700)])
def test_denoise_is_mild_preserves_edges_precision_and_alpha(dtype, base, noise):
    image = np.full((20, 20, 4), base, dtype)
    image[:, 10:, :3] = base * 2
    image[5, 5, :3] = base + noise
    image[..., 3] = np.arange(20, dtype=dtype)
    result = cleanup_sensor_image(image, sensor_denoise=True)
    assert base < result[5, 5, 0] < base + noise
    assert result[8, 9, 0] == base
    assert result[8, 10, 0] == base * 2
    np.testing.assert_array_equal(result[..., 3], image[..., 3])
    assert result.dtype == dtype
    if dtype == np.uint16:
        assert result[5, 5, 0] % 257 != 0


def test_cancel_before_and_during_processing(tmp_path):
    image = np.zeros((600, 600), np.uint8)
    with pytest.raises(SensorCleanupCancelled):
        cleanup_sensor_image(image, sensor_denoise=True, cancel_callback=lambda: True)
    calls = iter([False, False, False, True])
    with pytest.raises(SensorCleanupCancelled):
        cleanup_sensor_image(image, sensor_denoise=True, cancel_callback=lambda: next(calls))
    with pytest.raises(SensorCleanupCancelled):
        load_sensor_defect_mask(_save_mask(tmp_path, image), lambda: True)


def test_mask_memory_rejected_before_encoded_read_and_decode(tmp_path, monkeypatch):
    from core import resource_policy
    from utils import sensor_cleanup

    mask = np.zeros((300, 400), np.uint16)
    path = _save_mask(tmp_path, mask)
    requests = []

    def reject(amount):
        requests.append(amount)
        raise resource_policy.ResourceLimitError("full")

    monkeypatch.setattr(resource_policy, "require_memory", reject)
    monkeypatch.setattr(sensor_cleanup.np, "fromfile", lambda *a, **k: pytest.fail("read before admission"))
    monkeypatch.setattr(sensor_cleanup.cv2, "imdecode", lambda *a, **k: pytest.fail("decode before admission"))
    with pytest.raises(resource_policy.ResourceLimitError):
        load_sensor_defect_mask(path)
    assert requests == [path.stat().st_size + mask.size * 16]


def test_cleanup_admits_copy_and_denoise_buffers_before_copy(monkeypatch):
    from core import resource_policy

    image = np.zeros((300, 400, 4), np.uint16)
    requests = []

    def reject(amount):
        requests.append(amount)
        raise resource_policy.ResourceLimitError("full")

    monkeypatch.setattr(resource_policy, "require_memory", reject)
    with pytest.raises(resource_policy.ResourceLimitError):
        cleanup_sensor_image(image, sensor_denoise=True)
    assert requests[0] >= image.nbytes + min(300, 258) * 400 * 32
    assert requests[0] < 2 * image.nbytes + min(300, 258) * 400 * 32


def test_stack_admission_accounts_for_all_copies_and_mask(tmp_path, monkeypatch):
    from core import resource_policy
    from utils.sensor_cleanup import require_sensor_cleanup_stack

    images = [np.zeros((300, 400, 3), np.uint8) for _ in range(3)]
    path = _save_mask(tmp_path, np.zeros((300, 400), np.uint8))
    requests = []
    monkeypatch.setattr(resource_policy, "require_memory", requests.append)
    require_sensor_cleanup_stack(images, path, True)
    assert requests[0] >= (sum(image.nbytes for image in images)
                           + min(300, 258) * 400 * 32 + path.stat().st_size + 300 * 400 * 16)


@pytest.mark.parametrize('orientation', [None, 1])
def test_sensor_orientation_accepts_neutral_jpeg(tmp_path, orientation):
    path = tmp_path / 'neutral.jpg'
    image = Image.fromarray(np.zeros((16, 16, 3), np.uint8))
    exif = image.getexif()
    if orientation is not None:
        exif[274] = orientation
    image.save(path, exif=exif)
    validate_sensor_source_orientation([path])


def test_sensor_orientation_rejects_rotated_square_jpeg(tmp_path):
    path = tmp_path / 'rotated.jpg'
    image = Image.fromarray(np.zeros((16, 16, 3), np.uint8))
    exif = image.getexif()
    exif[274] = 6
    image.save(path, exif=exif)
    with pytest.raises(ValueError, match='orientation.*6'):
        validate_sensor_source_orientation([path])


def test_sensor_orientation_checks_each_tiff_page(tmp_path):
    import struct

    # Two uncompressed 1x1 TIFF pages, with a rotation on the second page.
    def ifd(offset, next_offset, orientation):
        entries = [(256, 4, 1, 1), (257, 4, 1, 1), (258, 3, 1, 8),
                   (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, offset),
                   (274, 3, 1, orientation), (278, 4, 1, 1), (279, 4, 1, 1)]
        return (struct.pack('<H', len(entries))
                + b''.join(struct.pack('<HHII', *entry) for entry in entries)
                + struct.pack('<I', next_offset))

    ifd_size = 2 + 9 * 12 + 4
    second = 8 + ifd_size
    pixels = second + ifd_size
    path = tmp_path / 'pages.tif'
    path.write_bytes(b'II' + struct.pack('<HI', 42, 8)
                     + ifd(pixels, second, 1) + ifd(pixels + 1, 0, 6) + b'\0\0')
    with pytest.raises(ValueError, match='page 2'):
        validate_sensor_source_orientation([path])


def test_sensor_orientation_rejects_raw_unknown_and_cancellation(tmp_path):
    raw = tmp_path / 'source.dng'
    raw.write_bytes(b'raw')
    unknown = tmp_path / 'broken.jpg'
    unknown.write_bytes(b'not an image')
    with pytest.raises(ValueError, match='RAW'):
        validate_sensor_source_orientation([raw])
    with pytest.raises(ValueError, match='cannot be inspected'):
        validate_sensor_source_orientation([unknown])
    with pytest.raises(SensorCleanupCancelled):
        validate_sensor_source_orientation([unknown], lambda: True)


@pytest.mark.parametrize('orientation', [None, 1, 6])
@pytest.mark.parametrize('animated', [False, True])
def test_sensor_png_orientation_preflight_never_decodes_pixels(
        tmp_path, monkeypatch, orientation, animated):
    from PIL import PngImagePlugin

    path = tmp_path / 'sensor.png'
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    options = ({'save_all': True, 'append_images': [Image.new('RGB', (5, 3), 'blue')],
                'duration': 100} if animated else {})
    Image.new('RGB', (5, 3), 'red').save(path, exif=exif, **options)
    attempts = []

    def forbidden(*_args, **_kwargs):
        attempts.append(True)
        raise AssertionError('Sensor orientation preflight decoded PNG pixels')

    monkeypatch.setattr(PngImagePlugin.PngImageFile, 'load', forbidden)
    if orientation == 6:
        with pytest.raises(ValueError):
            validate_sensor_source_orientation([path])
    else:
        validate_sensor_source_orientation([path])
    assert attempts == []


@pytest.mark.parametrize('dtype,scale', [(np.uint8, 1), (np.uint16, 257)])
@pytest.mark.parametrize('limit', [32768, 0])
def test_repairs_bayer_clusters_preserves_alpha_and_matches_sparse_dense(
        monkeypatch, dtype, scale, limit):
    from core.source_frames import resolve_frame
    from utils import sensor_cleanup

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', limit)
    frames = []
    for i in range(9):
        bg_r = 45 * scale + (13 if dtype == np.uint16 else 0)
        bg_g = 75 * scale + (29 if dtype == np.uint16 else 0)
        bg_b = 30 * scale + (7 if dtype == np.uint16 else 0)
        img = np.empty((40, 48, 4), dtype=dtype)
        img[..., 0] = bg_b
        img[..., 1] = bg_g
        img[..., 2] = bg_r
        img[..., 3] = (120 + i) * scale
        # 2x2 blue Bayer hot core from frame 1 onward (8/9 frames), plus opposite-channel cold G halo.
        if i >= 1:
            img[10:12, 12:14, 0] = 225 * scale
            img[10:12, 12:14, 1] = 25 * scale
        # 4x4 red Bayer cluster present in all 9 frames (16 px <= 20, 4x4 <= 5x5).
        if i >= 0:
            img[24:28, 30:34, 2] = 160 * scale
        # Transient 2x2 cluster in only 2 frames (2/9 < 7/9) must be ignored.
        if i in (3, 6):
            img[5:7, 36:38, 0] = 240 * scale
        frames.append(img)

    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == 20  # 4 (2x2) + 16 (4x4)
    vis = sensor_cleanup.visualize_defect_map(report)
    assert int(np.count_nonzero(vis == 255)) == 20
    assert (report.packed_mask is not None) == (limit == 0)

    out0 = resolve_frame(repaired[0])
    out4 = resolve_frame(repaired[4])
    # 2x2 blue cluster and its cold green undershoot are repaired cleanly across all frames.
    np.testing.assert_array_equal(out4[10:12, 12:14, :3], frames[4][8:10, 10:12, :3])
    np.testing.assert_array_equal(out0[10:12, 12:14, :3], frames[0][8:10, 10:12, :3])
    # 4x4 red cluster is repaired cleanly using unmasked 7x7 neighbors, keeping uint16 low bits & alpha.
    np.testing.assert_array_equal(out4[24:28, 30:34, 2], frames[4][20:24, 26:30, 2])
    np.testing.assert_array_equal(out4[..., 3], frames[4][..., 3])
    if dtype == np.uint16:
        assert int(out4[25, 31, 2]) % 257 != 0
    # Transient cluster stays untouched.
    np.testing.assert_array_equal(resolve_frame(repaired[3])[5:7, 36:38], frames[3][5:7, 36:38])


def test_sharp_step_edge_and_oversized_block_are_untouched():
    frames = []
    for _ in range(9):
        img = np.full((32, 32, 3), 40, dtype=np.uint8)
        # Sharp high-contrast vertical edge across entire frame height.
        img[:, 16:] = 220
        # 6x6 bright static feature (exceeds 5x5 / 20-px defect cluster cap).
        img[10:16, 4:10] = 230
        frames.append(img)

    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == 0
    for src, out in zip(frames, repaired):
        np.testing.assert_array_equal(out, src)


@pytest.mark.parametrize('dtype,scale', [(np.uint8, 1), (np.uint16, 257)])
@pytest.mark.parametrize('limit', [32768, 0])
def test_colored_rectangle_corners_remain_untouched(monkeypatch, dtype, scale, limit):
    from utils import sensor_cleanup

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', limit)
    for bg, fg in ((40 * scale, 220 * scale), (220 * scale, 40 * scale)):
        frames = []
        for _ in range(9):
            img = np.full((32, 32, 3), bg, dtype=dtype)
            img[8:24, 8:24, 2] = fg  # Normal 16x16 colored rectangle with 90-degree corners.
            frames.append(img)

        repaired, report = repair_persistent_defects(frames, return_report=True)
        assert report.count == 0
        for src, out in zip(frames, repaired):
            np.testing.assert_array_equal(out, src)


@pytest.mark.parametrize('dtype,scale', [(np.uint8, 1), (np.uint16, 257)])
@pytest.mark.parametrize('limit', [32768, 0])
def test_border_corner_clusters_are_repaired_completely(monkeypatch, dtype, scale, limit):
    from core.source_frames import resolve_frame
    from utils import sensor_cleanup

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', limit)
    frames = []
    for _ in range(9):
        img = np.full((16, 16, 3), 40 * scale, dtype=dtype)
        img[:2, :2, 0] = 220 * scale  # Top-left 2x2 blue Bayer cluster at image corner.
        img[-2:, -2:, 2] = 220 * scale  # Bottom-right 2x2 red Bayer cluster at image corner.
        frames.append(img)

    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == 8
    expected = np.full((16, 16, 3), 40 * scale, dtype=dtype)
    for descriptor in repaired:
        np.testing.assert_array_equal(resolve_frame(descriptor), expected)


def test_scan_seed_candidates_aborts_early_past_sparse_limit(monkeypatch):
    from core.source_frames import resolve_frame
    from utils import sensor_cleanup

    # This test pins the CPU tile loop's early abort, so keep the GPU seed
    # scan out of the way; the GPU path has its own over-limit test.
    monkeypatch.setattr(sensor_cleanup, '_gpu_scan_candidates',
                        lambda *args, **kwargs: sensor_cleanup._GPU_SCAN_UNAVAILABLE)

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', 1024)
    tile_calls = 0
    orig_tile_flags = sensor_cleanup._tile_outlier_flags

    def _counting_tile_flags(*args, **kwargs):
        nonlocal tile_calls
        tile_calls += 1
        return orig_tile_flags(*args, **kwargs)

    monkeypatch.setattr(sensor_cleanup, '_tile_outlier_flags', _counting_tile_flags)

    img = np.full((520, 520, 3), 40, dtype=np.uint8)
    img[::4, ::4, 2] = 220

    scanned = sensor_cleanup._scan_seed_candidates(img, 520, 520, 3, 3, True, None)
    assert scanned is None
    assert tile_calls == 1

    # Full pipeline falls back to the dense detector after the first seed frame's first tile.
    tile_calls = 0
    dense_entry_calls = []
    orig_find_dense = sensor_cleanup._find_dense_defects

    def _spy_find_dense(*args, **kwargs):
        dense_entry_calls.append(tile_calls)
        return orig_find_dense(*args, **kwargs)

    monkeypatch.setattr(sensor_cleanup, '_find_dense_defects', _spy_find_dense)

    frames = [img.copy() for _ in range(9)]
    repaired, report = repair_persistent_defects(frames, return_report=True)
    expected_count = ((520 + 3) // 4) ** 2
    assert report.count == expected_count
    assert 1 <= dense_entry_calls[0] <= 3
    expected = np.full((520, 520, 3), 40, dtype=np.uint8)
    for descriptor in repaired:
        np.testing.assert_array_equal(resolve_frame(descriptor), expected)


@pytest.mark.parametrize('dtype,scale', [(np.uint8, 1), (np.uint16, 257)])
@pytest.mark.parametrize('limit', [32768, 0])
@pytest.mark.parametrize(
    'row_slice,col_slice,channel,expected_count',
    [
        (slice(0, 3), slice(0, 3), 0, 9),
        (slice(0, 4), slice(0, 4), 0, 16),
        (slice(0, 4), slice(6, 10), 0, 16),
        (slice(-4, None), slice(-5, None), 2, 20),
    ],
)
def test_border_compact_clusters_within_contract_are_repaired(
    monkeypatch, dtype, scale, limit, row_slice, col_slice, channel, expected_count
):
    from core.source_frames import resolve_frame
    from utils import sensor_cleanup

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', limit)
    frames = []
    for _ in range(9):
        img = np.full((16, 16, 3), 40 * scale, dtype=dtype)
        img[row_slice, col_slice, channel] = 220 * scale
        frames.append(img)

    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == expected_count
    expected = np.full((16, 16, 3), 40 * scale, dtype=dtype)
    for descriptor in repaired:
        np.testing.assert_array_equal(resolve_frame(descriptor), expected)


@pytest.mark.parametrize('limit', [32768, 0])
def test_border_cluster_across_tile_seam_is_repaired(monkeypatch, limit):
    from core.source_frames import resolve_frame
    from utils import sensor_cleanup

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', limit)
    frames = []
    for _ in range(9):
        img = np.full((258, 258, 3), 40, dtype=np.uint8)
        img[-4:, -4:, 0] = 220  # 4x4 corner cluster spanning the 256px tile seam.
        frames.append(img)

    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == 16
    expected = np.full((258, 258, 3), 40, dtype=np.uint8)
    for descriptor in repaired:
        np.testing.assert_array_equal(resolve_frame(descriptor), expected)


@pytest.mark.parametrize('limit', [32768, 0])
@pytest.mark.parametrize(
    'row_slice,col_slice',
    [
        (slice(0, 10), slice(0, 10)),
        (slice(0, 12), slice(8, 24)),
    ],
)
def test_border_touching_large_colored_rectangles_remain_untouched(
    monkeypatch, limit, row_slice, col_slice
):
    from utils import sensor_cleanup

    monkeypatch.setattr(sensor_cleanup, '_SPARSE_DEFECT_LIMIT', limit)
    frames = []
    for _ in range(9):
        img = np.full((32, 32, 3), 40, dtype=np.uint8)
        img[row_slice, col_slice, 2] = 220
        frames.append(img)

    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == 0
    for src, out in zip(frames, repaired):
        np.testing.assert_array_equal(out, src)


def test_dense_many_isolated_defects_bounded_memory_and_exact_repair(monkeypatch):
    from core import resource_policy
    from core.source_frames import resolve_frame

    requests = []
    monkeypatch.setattr(resource_policy, 'require_memory', lambda n, *_a, **_k: requests.append(n))
    from utils import sensor_cleanup
    monkeypatch.setattr(sensor_cleanup, '_NATIVE_SPARSE_DEFECT_FACTOR', 1)

    frames = []
    for _ in range(4):
        img = np.full((1024, 1024, 3), 40, dtype=np.uint8)
        img[::4, ::4, 0] = 220  # 65,536 candidates (> _SPARSE_DEFECT_LIMIT=32768) triggers dense path.
        frames.append(img)

    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == (1024 // 4) ** 2
    assert max(requests) >= 1024 * 1024 * 12 + (report.count + 1) * 80
    expected = np.full((1024, 1024, 3), 40, dtype=np.uint8)
    for descriptor in repaired:
        np.testing.assert_array_equal(resolve_frame(descriptor), expected)


def test_dense_ccl_rejects_before_labeling_when_budget_too_small(monkeypatch):
    import cv2
    from core import resource_policy
    from core.resource_policy import ResourceLimitError

    def _reject_over_10mib(required, *_a, **_k):
        if required > 10 * 1024 * 1024:
            raise ResourceLimitError('over 10 MiB')

    ccl_calls = []
    orig_cc = cv2.connectedComponents
    orig_ccs = cv2.connectedComponentsWithStats
    monkeypatch.setattr(resource_policy, 'require_memory', _reject_over_10mib)
    monkeypatch.setattr(cv2, 'connectedComponents', lambda *a, **k: (ccl_calls.append('cc'), orig_cc(*a, **k))[1])
    monkeypatch.setattr(cv2, 'connectedComponentsWithStats', lambda *a, **k: (ccl_calls.append('ccs'), orig_ccs(*a, **k))[1])

    frames = []
    for _ in range(4):
        img = np.full((1024, 1024, 3), 40, dtype=np.uint8)
        img[::2, ::2, 0] = 220
        frames.append(img)

    with pytest.raises(ResourceLimitError, match='10 MiB'):
        repair_persistent_defects(frames, return_report=True)
    assert ccl_calls == []


def test_sensor_denoise_respects_process_budget_and_bit_parity(monkeypatch):
    import tracemalloc
    import cv2
    from core import resource_policy

    image = np.full((1024, 4096, 3), 4000, dtype=np.uint16)
    image[1::3, 1::3, :] += np.array((3, 17, 38), dtype=np.uint16)
    budget_bytes = 64 << 20
    envelope = resource_policy.ProcessBudget(comfortable_ram=budget_bytes, maximum_ram=budget_bytes)
    admissions = []
    orig_req = resource_policy.require_memory

    def record(required, *args, **kwargs):
        admissions.append(required)
        return orig_req(required, *args, **kwargs)

    monkeypatch.setattr(resource_policy, 'require_memory', record)
    with resource_policy.process_budget(envelope):
        tracemalloc.start()
        try:
            out = cleanup_sensor_image(image, sensor_denoise=True)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

    assert len(admissions) == 1
    assert peak <= admissions[0] <= budget_bytes
    blurred = cv2.GaussianBlur(image.astype(np.float32), (3, 3), 0)
    src_f = image.astype(np.float32)
    ref = np.rint(np.where(np.abs(src_f - blurred) <= 1028.0, (src_f + blurred) * 0.5, src_f)).astype(np.uint16)
    assert np.array_equal(out, ref)


def _require_sensor_repair_native():
    from core._native import load_native

    native = load_native()
    if native is None or not hasattr(native, 'sensor_repair_frame_cpp'):
        pytest.skip("native extension not built")
    return native


@pytest.mark.parametrize('which', ['cluster', 'isolated'])
def test_native_sensor_repair_rejects_mismatched_mask_shape(which):
    native = _require_sensor_repair_native()
    src = np.full((6, 8, 3), 90, dtype=np.uint8)
    dst = np.empty_like(src)
    mismatched = np.zeros((2, 3), dtype=np.uint8)
    kwargs = dict(cluster_mask=mismatched, isolated_mask=None) if which == 'cluster' \
        else dict(cluster_mask=None, isolated_mask=mismatched)
    with pytest.raises(ValueError, match='shape must match'):
        native.sensor_repair_frame_cpp(
            src, dst, None, None, kwargs['cluster_mask'], 3, 1, kwargs['isolated_mask'])
    # Matching mask shapes take the native path without raising.
    dst = src.copy()
    native.sensor_repair_frame_cpp(
        src, dst, None, None, np.zeros(src.shape[:2], dtype=np.uint8), 3, 1,
        np.zeros(src.shape[:2], dtype=np.uint8))
    np.testing.assert_array_equal(dst, src)


def test_native_admission_failure_falls_back_to_per_frame_path(monkeypatch):
    from core import resource_policy
    from utils import sensor_cleanup

    base = np.full((6, 8, 3), 1000, dtype=np.uint16)
    budgets = []
    allowed = None

    def require_memory(amount, *_args, **_kwargs):
        budgets.append(amount)
        if allowed is not None and amount > allowed:
            raise resource_policy.ResourceLimitError('native sample working set does not fit')
        return amount

    monkeypatch.setattr(resource_policy, 'require_memory', require_memory)
    monkeypatch.setattr(sensor_cleanup, '_native_verify_ready', lambda samples: True)
    accumulate_calls = []

    def accumulate(*args, **kwargs):
        accumulate_calls.append(kwargs)
        return (np.empty(0, dtype=np.intp), np.empty((0, 6), dtype=np.uint8), [])

    monkeypatch.setattr(sensor_cleanup, '_accumulate_seed_votes', accumulate)
    continuous = [base.copy() for _ in range(3)]
    repaired, report = repair_persistent_defects(continuous, return_report=True)
    assert report.count == 0
    assert len(budgets) == 1
    allowed = budgets[0]
    budgets.clear()
    accumulate_calls.clear()

    frames = [base[:, ::-1] for _ in range(3)]
    assert not any(frame.flags.c_contiguous for frame in frames)
    repaired, report = repair_persistent_defects(frames, return_report=True)
    assert report.count == 0
    assert repaired is frames
    assert len(budgets) == 2
    assert budgets[0] == allowed + sum(frame.nbytes for frame in frames)
    assert budgets[1] <= allowed
    assert len(accumulate_calls) == 1
    assert accumulate_calls[0].get('collect_votes') is True
    assert accumulate_calls[0].get('return_nbr3') is True
