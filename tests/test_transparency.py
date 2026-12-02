"""Transparent PNG CLI processing and explicit rejection of unsupported data."""
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from core.image_loader import ImageStackLoader

pytestmark = pytest.mark.usefixtures("isolated_process_env")


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "main.py"), *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)


def _stack(folder, dtype, hidden):
    folder.mkdir()
    maximum = np.iinfo(dtype).max
    yy, xx = np.indices((64, 80))
    pattern = (((xx * 11 + yy * 17) % 256) * (maximum // 255)).astype(dtype)
    for index, values in enumerate((pattern, cv2.GaussianBlur(pattern, (7, 7), 0))):
        image = np.full((80, 104, 4), hidden, dtype=dtype)
        image[:, :, 3] = 0
        image[8:72, 12:92, :3] = values[:, :, None]
        image[8:72, 12:92, 3] = maximum // 2
        assert cv2.imwrite(str(folder / f"{index}.png"), image)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_cli_transparent_png_excludes_hidden_pixels_and_preserves_alpha(tmp_path, dtype):
    first, second = tmp_path / "first", tmp_path / "second"
    _stack(first, dtype, 0)
    _stack(second, dtype, np.iinfo(dtype).max)
    results = []
    for index, folder in enumerate((first, second)):
        out = tmp_path / f"out{index}.png"
        result = _run("--input", folder, "--output", out, "--experimental", "--method", "guided_filter",
                      "--cpu", "--threads", "1")
        assert result.returncode == 0, result.stderr
        results.append(cv2.imread(str(out), cv2.IMREAD_UNCHANGED))
    actual, other = results
    assert actual.dtype == dtype and actual.shape == (80, 104, 4)
    expected_alpha = np.zeros((80, 104), dtype)
    expected_alpha[8:72, 12:92] = np.iinfo(dtype).max // 2
    np.testing.assert_array_equal(actual[:, :, 3], expected_alpha)
    np.testing.assert_array_equal(actual, other)
    assert np.any(actual[8:72, 12:92, :3])
    assert not np.any(actual[expected_alpha == 0, :3])
    cropped = tmp_path / "cropped"
    cropped.mkdir()
    for index in range(2):
        source = cv2.imread(str(first / f"{index}.png"), cv2.IMREAD_UNCHANGED)
        assert cv2.imwrite(str(cropped / f"{index}.png"), source[8:72, 12:92, :3])
    opaque_out = tmp_path / "opaque-result.png"
    result = _run("--input", cropped, "--output", opaque_out, "--experimental", "--method", "guided_filter",
                  "--cpu", "--threads", "1")
    assert result.returncode == 0, result.stderr
    expected = cv2.imread(str(opaque_out), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(actual[8:72, 12:92, :3], expected)


def test_cli_batch_preserves_transparent_png(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    _stack(first, np.uint8, 0)
    _stack(second, np.uint8, 255)
    output = tmp_path / "results"
    result = _run("--input", first, second, "--output-dir", output,
                  "--experimental", "--method", "guided_filter", "--cpu", "--threads", "1")
    assert result.returncode == 0, result.stderr
    a = cv2.imread(str(output / "first.png"), cv2.IMREAD_UNCHANGED)
    b = cv2.imread(str(output / "second.png"), cv2.IMREAD_UNCHANGED)
    assert a is not None and b is not None
    assert a.shape == (80, 104, 4)
    np.testing.assert_array_equal(a, b)


def test_desktop_loader_preserves_transparent_frames(tmp_path):
    folder = tmp_path / "frames"
    _stack(folder, np.uint8, 99)
    ok, message, frames, _ = ImageStackLoader().load_from_folder(str(folder))
    assert ok, message
    assert len(frames) == 2 and all(frame.shape == (80, 104, 4) for frame in frames)
    assert np.all(frames[0][8:72, 12:92, 3] == 127)
    assert not np.any(frames[0][:8, :, 3])


@pytest.mark.parametrize("option,value", [("--align", "ecc"), ("--depth-map", "depth.png")])
def test_cli_rejects_incompatible_processing(tmp_path, option, value):
    folder = tmp_path / "frames"
    _stack(folder, np.uint8, 1)
    out = tmp_path / "out.png"
    method = "openfocus_b" if option == "--depth-map" else "guided_filter"
    result = _run("--input", folder, "--output", out, "--experimental", "--method", method, option, value)
    assert result.returncode != 0
    assert "transparent" in result.stderr.lower()
    assert not out.exists()


def test_cli_rejects_different_masks_and_non_png_output(tmp_path):
    folder = tmp_path / "frames"
    _stack(folder, np.uint8, 1)
    path = folder / "1.png"
    frame = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    frame[8, 12, 3] = 0
    assert cv2.imwrite(str(path), frame)
    out = tmp_path / "out.png"
    result = _run("--input", folder, "--output", out, "--experimental", "--method", "guided_filter")
    assert result.returncode != 0 and not out.exists()
    assert "alpha" in result.stderr.lower()
    _stack(tmp_path / "good", np.uint8, 1)
    out = tmp_path / "out.jpg"
    result = _run("--input", tmp_path / "good", "--output", out, "--experimental", "--method", "guided_filter")
    assert result.returncode != 0 and not out.exists()
    assert "png" in result.stderr.lower()


def test_transparent_tiff_is_rejected(tmp_path):
    path = tmp_path / "source.tif"
    pixels = np.zeros((16, 16, 4), np.uint8)
    pixels[4:12, 4:12, :] = 255
    assert cv2.imwrite(str(path), pixels)
    ok, message, frames, _ = ImageStackLoader().load_from_filepaths([str(path)])
    assert not ok and not frames
    assert "PNG" in message


def test_transparent_later_tiff_page_rejects_entire_container(tmp_path):
    path = tmp_path / "pages.tif"
    opaque = np.full((16, 16, 4), 255, np.uint8)
    transparent = opaque.copy()
    transparent[:4, :, 3] = 0
    assert cv2.imwritemulti(str(path), [opaque, transparent])
    ok, message, frames, _ = ImageStackLoader().load_from_filepaths([str(path)])
    assert not ok and not frames
    assert "PNG" in message


def test_later_tiff_alpha_failure_preserves_existing_workspace(tmp_path):
    import tifffile
    previous = np.full((8, 9, 3), 73, np.uint16)
    loader = ImageStackLoader()
    loader.images, loader.image_paths = [previous], ['previous.tif']
    loader.source_exif = b'previous metadata'
    path = tmp_path / 'alpha-pages.tif'
    opaque = np.full((900, 1100, 4), 65535, np.uint16)
    transparent = opaque.copy()
    transparent[601, 643, 3] = 0  # A single pixel a reduced preview can miss.
    with tifffile.TiffWriter(path) as writer:
        writer.write(opaque, photometric='rgb', extrasamples='unassalpha')
        writer.write(transparent, photometric='rgb', extrasamples='unassalpha')
    ok, message, frames, _ = loader.load_from_filepaths([str(path)])
    assert not ok and not frames and 'PNG' in message
    assert loader.images == [previous] and loader.images[0] is previous
    assert loader.image_paths == ['previous.tif']
    assert loader.source_exif == b'previous metadata' and path.is_file()


def test_fully_opaque_rgba_tiff_still_loads_original_color(tmp_path):
    import tifffile
    from core.source_frames import resolve_frame
    path = tmp_path / 'opaque.tif'
    rgba = np.full((32, 48, 4), 65535, np.uint16)
    rgba[:, :, :3] = (1000, 20000, 60000)
    tifffile.imwrite(path, rgba, photometric='rgb', extrasamples='unassalpha')
    ok, message, frames, _ = ImageStackLoader().load_from_filepaths([str(path)])
    assert ok, message
    assert frames[0].shape == (32, 48, 3)
    np.testing.assert_array_equal(resolve_frame(frames[0]), rgba[:, :, 2::-1])


def test_hidden_pixels_cannot_enter_tiled_fusion(tmp_path):
    from types import SimpleNamespace
    from core.cli import _transparent_region
    from core.multi_focus_fusion import MultiFocusFusion

    outputs = []
    for index, hidden in enumerate((0, 255)):
        folder = tmp_path / str(index)
        _stack(folder, np.uint8, hidden)
        frames = [cv2.imread(str(folder / f"{i}.png"), cv2.IMREAD_UNCHANGED)
                  for i in range(2)]
        crops, region = _transparent_region(frames, SimpleNamespace(align="none"))
        assert region is not None
        fusion = MultiFocusFusion(algorithm="guided_filter", tile_enabled=True,
                                  tile_threshold=16, tile_block_size=32,
                                  tile_overlap=8)
        outputs.append(fusion.fuse(crops, thread_count=1))
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_registration_rejects_transparent_arrays():
    from core.registration import ImageRegistration
    frame = np.zeros((16, 16, 4), np.uint8)
    frame[4:12, 4:12, 3] = 255
    with pytest.raises(ValueError, match="transparent"):
        ImageRegistration(method="ecc").process([frame, frame])


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_desktop_render_and_folder_batch_preserve_alpha(tmp_path, qapp, dtype):
    from core.workers import RenderWorker, BatchWorker

    folder = tmp_path / 'frames'
    _stack(folder, dtype, np.iinfo(dtype).max)
    ok, message, frames, _ = ImageStackLoader().load_from_folder(str(folder))
    assert ok, message
    worker = RenderWorker(frames, algorithm='guided_filter', alignment='none',
                          fusion_parameters={'kernel_size': 9}, use_gpu=False,
                          tile_enabled=False, thread_count=1, exposure_match=False)
    observed = {}
    worker.finished_signal.connect(lambda *args: observed.update(result=args[1]))
    worker.error_signal.connect(lambda message: observed.update(error=message))
    worker.run()
    assert 'error' not in observed, observed.get('error')
    fused = observed['result']
    assert fused.shape == frames[0].shape and fused.dtype == dtype
    np.testing.assert_array_equal(fused[:, :, 3], frames[0][:, :, 3])
    assert not np.any(fused[fused[:, :, 3] == 0, :3])

    output = tmp_path / 'out'
    output.mkdir()
    batch = BatchWorker([str(folder)], 'custom', str(output), {
        'reg_methods': [], 'fusion_method': 'guided_filter',
        'fusion_params': {'kernel_size': 9}, 'format': 'png'},
        thread_count=1, use_gpu=False, exposure_match=False)
    batch.process_single_folder(str(folder))
    saved = cv2.imread(str(output / 'frames.png'), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(saved, fused)


@pytest.mark.parametrize('options', [dict(alignment='ecc'), dict(preview=True),
                                     dict(roi_rect=(0, 0, 8, 8))])
def test_desktop_render_rejects_unsupported_modes(tmp_path, qapp, options):
    from core.workers import RenderWorker
    folder = tmp_path / 'frames'
    _stack(folder, np.uint8, 0)
    ok, _, frames, _ = ImageStackLoader().load_from_folder(str(folder))
    assert ok
    worker = RenderWorker(frames, algorithm='guided_filter', use_gpu=False, **options)
    errors, results = [], []
    worker.error_signal.connect(errors.append)
    worker.finished_signal.connect(lambda *args: results.append(args))
    worker.run()
    assert errors and not results


def test_desktop_rejects_distinct_masks_in_render_and_batch(tmp_path, qapp):
    from core.workers import RenderWorker, BatchWorker
    folder = tmp_path / 'frames'
    _stack(folder, np.uint8, 0)
    path = folder / '1.png'
    changed = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    changed[8, 12, 3] = 0
    assert cv2.imwrite(str(path), changed)
    ok, _, frames, _ = ImageStackLoader().load_from_folder(str(folder))
    assert ok
    worker = RenderWorker(frames, algorithm='guided_filter', alignment='none',
                          use_gpu=False, thread_count=1)
    errors, results = [], []
    worker.error_signal.connect(errors.append)
    worker.finished_signal.connect(lambda *args: results.append(args))
    worker.run()
    assert errors and not results
    output = tmp_path / 'out'
    output.mkdir()
    batch = BatchWorker([str(folder)], 'custom', str(output), {
        'reg_methods': [], 'fusion_method': 'guided_filter', 'format': 'png'},
        thread_count=1, use_gpu=False)
    with pytest.raises(ValueError, match='alpha'):
        batch.process_single_folder(str(folder))
    assert not (output / 'frames.png').exists()


def test_desktop_batch_rejects_non_png_before_writing(tmp_path, qapp):
    from core.workers import BatchWorker
    folder = tmp_path / 'frames'
    _stack(folder, np.uint8, 0)
    output = tmp_path / 'out'
    output.mkdir()
    batch = BatchWorker([str(folder)], 'custom', str(output), {
        'reg_methods': [], 'fusion_method': 'guided_filter', 'format': 'jpg'},
        thread_count=1, use_gpu=False)
    with pytest.raises(ValueError):
        batch.process_single_folder(str(folder))
    assert not (output / 'frames.jpg').exists()


def test_display_composites_alpha_without_using_hidden_color():
    from utils.image_utils import composite_transparent_for_display
    first = np.zeros((24, 24, 4), np.uint8)
    second = first.copy()
    second[:, :, :3] = 255
    np.testing.assert_array_equal(composite_transparent_for_display(first),
                                  composite_transparent_for_display(second))
    displayed = composite_transparent_for_display(first)
    assert displayed[0, 0, 0] != displayed[0, 12, 0]


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('separate_alpha', [False, True])
def test_display_composites_scaled_strided_alpha_in_canvas_coordinates(dtype, separate_alpha):
    from utils.image_utils import composite_transparent_for_display

    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, size=(521, 62, 4), dtype=np.uint8)
    pixels[::4, :, 3] = 0
    pixels[2::4, ::4, 3] = 255
    image = pixels.astype(dtype) * (np.iinfo(dtype).max // 255)
    image = image[::2, ::-2]
    source = pixels[::2, ::-2].astype(np.uint32)
    y, x = np.indices(source.shape[:2])
    phase = (np.floor((0.75 * x - 3) / 12) + np.floor((1.25 * y + 31) / 12)) % 2
    checker = (160 + 48 * phase).astype(np.uint32)[..., None]
    coverage = source[..., 3:]
    expected = ((source[..., :3] * coverage + checker * (255 - coverage) + 127) // 255)
    kwargs = {'origin': (-3, 31), 'scale': (.75, 1.25)}
    actual = (composite_transparent_for_display(image[..., :3], alpha=image[..., 3], **kwargs)
              if separate_alpha else composite_transparent_for_display(image, **kwargs))
    assert actual.dtype == np.uint8
    np.testing.assert_array_equal(actual, expected)


def test_transparent_export_rejects_other_formats(tmp_path):
    from utils.image_utils import imwrite_auto
    image = np.zeros((8, 8, 4), np.uint8)
    image[2:6, 2:6, 3] = 127
    assert not imwrite_auto(str(tmp_path / 'lost.jpg'), image)
    assert not imwrite_auto(str(tmp_path / 'lost.tif'), image)
    assert imwrite_auto(str(tmp_path / 'kept.png'), image)
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / 'kept.png'), cv2.IMREAD_UNCHANGED), image)


@pytest.mark.parametrize('extension,dtype,channels', [
    ('.png', np.uint8, 1), ('.png', np.uint16, 1),
    ('.png', np.uint8, 3), ('.png', np.uint16, 3),
    ('.png', np.uint8, 4), ('.png', np.uint16, 4),
    ('.jpg', np.uint8, 3), ('.tif', np.uint16, 3)])
def test_opaque_decode_matches_original_color_read(tmp_path, extension, dtype, channels):
    from core.image_loader import decode_image
    rng = np.random.default_rng(42)
    maximum = np.iinfo(dtype).max
    shape = (20, 24) if channels == 1 else (20, 24, channels)
    pixels = rng.integers(0, maximum + 1, size=shape, dtype=dtype)
    if channels == 4:
        pixels[:, :, 3] = maximum
    path = tmp_path / ('source' + extension)
    assert cv2.imwrite(str(path), pixels)
    expected = cv2.imdecode(np.fromfile(str(path), np.uint8),
                            cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    np.testing.assert_array_equal(decode_image(str(path)), expected)


def _gray_png(samples, bits, key=None):
    """Write a grayscale PNG at any bit depth, with an optional tRNS key."""
    import struct
    import zlib

    def chunk(kind, data):
        return (struct.pack('>I', len(data)) + kind + data
                + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff))

    height, width = samples.shape
    rows = []
    for row in samples:
        if bits == 16:
            data = row.astype('>u2').tobytes()
        elif bits == 8:
            data = row.astype(np.uint8).tobytes()
        else:
            bits_per_sample = np.unpackbits(row.astype(np.uint8)[:, None], axis=1)[:, 8 - bits:]
            data = np.packbits(bits_per_sample.ravel()).tobytes()
        rows.append(b'\x00' + data)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, bits, 0, 0, 0, 0))
    if key is not None:
        png += chunk(b'tRNS', struct.pack('>H', key))
    return png + chunk(b'IDAT', zlib.compress(b''.join(rows))) + chunk(b'IEND', b'')


@pytest.mark.parametrize("bits", [1, 2, 4, 8, 16])
def test_grayscale_png_transparency_key_is_honoured(tmp_path, bits):
    from core.image_loader import UnsupportedTransparency, decode_image
    from core.source_frames import SOURCE_CACHE, ensure_preview, resolve_frame, scan_source

    top = (1 << bits) - 1
    samples = np.tile(np.array([0, top, 1, top], np.uint16), (6, 2))
    samples[3:] = top
    path = tmp_path / f'gray{bits}.png'
    path.write_bytes(_gray_png(samples, bits, key=1))
    hidden = samples == 1
    maximum = 65535 if bits == 16 else 255
    image = decode_image(str(path), allow_transparent_png=True)
    assert image.shape == (6, 8, 4)
    np.testing.assert_array_equal(image[:, :, 3], np.where(hidden, 0, maximum))
    scale = 1 if bits == 16 else 255 // top
    np.testing.assert_array_equal(image[:, :, 0], samples * scale)
    with pytest.raises(UnsupportedTransparency):
        decode_image(str(path))
    SOURCE_CACHE.clear()
    frame = scan_source(str(path), header_only=True)[0]
    resolved = resolve_frame(frame)
    np.testing.assert_array_equal(resolved, image)
    preview = ensure_preview(frame)
    np.testing.assert_array_equal(preview[:, :, 3] == 0, hidden)


@pytest.mark.parametrize("key", [None, 7])
def test_grayscale_png_without_keyed_samples_decodes_as_before(tmp_path, key):
    from core.image_loader import decode_image

    samples = np.arange(48, dtype=np.uint16).reshape(6, 8) * 5 + 10
    path = tmp_path / 'gray.png'
    path.write_bytes(_gray_png(samples, 8, key=key))
    gray = samples.astype(np.uint8)
    np.testing.assert_array_equal(decode_image(str(path), preserve_grayscale=True), gray)
    np.testing.assert_array_equal(decode_image(str(path)), cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))


@pytest.mark.parametrize("mode", ["LA", "RGB", "P"])
def test_other_transparent_png_layouts_decode_unchanged(tmp_path, mode):
    from PIL import Image
    from core.image_loader import decode_image

    gray = np.full((8, 8), 100, np.uint8)
    gray[:4] = 0
    path = tmp_path / f'{mode}.png'
    if mode == "LA":
        Image.fromarray(np.dstack((gray, np.where(gray, 255, 0).astype(np.uint8))), 'LA').save(path)
    elif mode == "RGB":
        Image.fromarray(np.dstack((gray,) * 3), 'RGB').save(path, transparency=(0, 0, 0))
    else:
        Image.fromarray(gray, 'L').convert('P').save(path, transparency=0)
    expected = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    assert expected.shape == (8, 8, 4)
    np.testing.assert_array_equal(decode_image(str(path), allow_transparent_png=True), expected)


def _gray_alpha_tiff(path, dtype, alpha, compression=None, photometric='minisblack',
                     *, separate=False, tile=None):
    import tifffile
    maximum = np.iinfo(dtype).max
    pixels = np.zeros((24, 20, 2), dtype)
    pixels[..., 0] = np.arange(20, dtype=dtype) * (maximum // 40)
    pixels[..., 1] = maximum
    pixels[:6, :, 1] = alpha
    data = pixels.transpose(2, 0, 1) if separate else pixels
    tifffile.imwrite(path, data, photometric=photometric, extrasamples=['unassalpha'],
                     compression=compression, planarconfig='separate' if separate else 'contig', tile=tile)
    return pixels


@pytest.mark.parametrize("compression", [None, "lzw"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("first", [True, False])
def test_transparent_gray_alpha_tiff_is_rejected(tmp_path, compression, dtype, first):
    from core.image_loader import UnsupportedTransparency, decode_image
    path = tmp_path / 'gray-alpha.tif'
    _gray_alpha_tiff(path, dtype, 0, compression)
    opaque = tmp_path / 'opaque.tif'
    assert cv2.imwrite(str(opaque), np.full((24, 20, 3), 7, dtype))
    paths = [str(path), str(opaque)] if first else [str(opaque), str(path)]
    ok, message, frames, _ = ImageStackLoader().load_from_filepaths(paths)
    assert not ok and not frames and 'PNG' in message
    with pytest.raises(UnsupportedTransparency):
        decode_image(str(path))


@pytest.mark.parametrize("compression", [None, "lzw"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("photometric", ["minisblack", "miniswhite"])
def test_opaque_gray_alpha_tiff_loads_as_gray(tmp_path, compression, dtype, photometric):
    from core.image_loader import decode_image
    from core.source_frames import SOURCE_CACHE, resolve_frame, scan_source
    path = tmp_path / 'gray-alpha.tif'
    pixels = _gray_alpha_tiff(path, dtype, np.iinfo(dtype).max, compression, photometric)
    gray = pixels[..., 0] if photometric == 'minisblack' else np.iinfo(dtype).max - pixels[..., 0]
    expected = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    np.testing.assert_array_equal(decode_image(str(path)), expected)
    SOURCE_CACHE.clear()
    frame = scan_source(str(path))[0]
    assert frame.preview is not None
    np.testing.assert_array_equal(resolve_frame(frame), expected)
    ok, message, frames, _ = ImageStackLoader().load_from_filepaths([str(path), str(path)])
    assert ok, message


@pytest.mark.parametrize('separate,compression,tile', [
    (True, None, None),
    (True, 'deflate', None),
    (False, 'deflate', (16, 16)),
    (True, 'deflate', (16, 16)),
])
@pytest.mark.parametrize('opaque', [False, True])
def test_gray_alpha_tiff_ignores_planes_and_tile_padding_outside_alpha(
        tmp_path, separate, compression, tile, opaque):
    from core.image_loader import UnsupportedTransparency, decode_tiff_page
    from core.source_frames import ensure_preview, resolve_frame, scan_source

    path = tmp_path / 'gray-alpha.tif'
    pixels = _gray_alpha_tiff(path, np.uint16, 65535 if opaque else 0, compression,
                              separate=separate, tile=tile)
    if not opaque:
        with pytest.raises(UnsupportedTransparency):
            scan_source(path, header_only=True)
        with pytest.raises(UnsupportedTransparency):
            decode_tiff_page(path, maxworkers=1)
        return

    expected = cv2.cvtColor(pixels[..., 0], cv2.COLOR_GRAY2BGR)
    frame = scan_source(path)[0]
    np.testing.assert_array_equal(ensure_preview(frame), expected)
    np.testing.assert_array_equal(resolve_frame(frame), expected)
    np.testing.assert_array_equal(decode_tiff_page(path, maxworkers=1), expected)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('header_only', [True, False])
def test_opaque_rgba_png_scans_as_rgb_and_supports_ecc_batch(tmp_path, qapp, dtype, header_only):
    from core.source_frames import SOURCE_CACHE, resolve_frame, scan_source
    from core.workers import BatchWorker, RenderWorker

    folder = tmp_path / 'mixed_rgba'
    folder.mkdir()
    maximum = np.iinfo(dtype).max
    yy, xx = np.indices((64, 80))
    base = np.dstack((
        ((xx * 7 + yy * 13) % 256) * (maximum // 255),
        ((xx * 11 + yy * 5) % 256) * (maximum // 255),
        ((xx * 3 + yy * 17) % 256) * (maximum // 255),
    )).astype(dtype)
    assert cv2.imwrite(str(folder / '000001.png'), base)
    assert cv2.imwrite(str(folder / '000002.png'), cv2.GaussianBlur(base, (5, 5), 0))
    opaque_rgba = np.dstack((base, np.full((64, 80), maximum, dtype=dtype)))
    opaque_path = folder / '12-01-26-153849.png'
    assert cv2.imwrite(str(opaque_path), opaque_rgba)

    SOURCE_CACHE.clear()
    scanned = scan_source(str(opaque_path), header_only=header_only)[0]
    assert scanned.shape == (64, 80, 3)
    assert scanned.native_shape == (64, 80, 3)
    np.testing.assert_array_equal(resolve_frame(scanned), base)

    ok, message, frames, _ = ImageStackLoader().load_from_folder(str(folder))
    assert ok, message
    assert [f.shape for f in frames] == [(64, 80, 3)] * 3

    worker = RenderWorker(frames, algorithm='openfocus_b', alignment='ecc',
                          use_gpu=False, tile_enabled=False, thread_count=1,
                          exposure_match=False)
    observed = {}
    worker.finished_signal.connect(lambda *args: observed.update(result=args[1]))
    worker.error_signal.connect(lambda msg: observed.update(error=msg))
    worker.run()
    assert 'error' not in observed, observed.get('error')
    res = observed['result']
    assert res.ndim == 3 and res.shape[2] == 3 and res.dtype == dtype
    assert res.shape[0] <= 64 and res.shape[1] <= 80

    out = tmp_path / 'out'
    out.mkdir()
    batch = BatchWorker([str(folder)], 'custom', str(out), {
        'reg_methods': ['ecc'], 'fusion_method': 'openfocus_b', 'format': 'png'},
        thread_count=1, use_gpu=False, exposure_match=False)
    batch.process_single_folder(str(folder))
    saved = cv2.imread(str(out / 'mixed_rgba.png'), cv2.IMREAD_UNCHANGED)
    assert saved is not None and saved.shape == res.shape and saved.dtype == dtype


def test_single_transparent_pixel_in_rgba_png_still_rejected_under_ecc(tmp_path, qapp):
    from core.source_frames import scan_source
    from core.workers import BatchWorker

    folder = tmp_path / 'one_transparent_px'
    folder.mkdir()
    rgb = np.full((64, 80, 3), 120, np.uint8)
    assert cv2.imwrite(str(folder / '0.png'), rgb)
    rgba = np.full((64, 80, 4), 255, np.uint8)
    rgba[10, 10, 3] = 254
    assert cv2.imwrite(str(folder / '1.png'), rgba)

    assert scan_source(str(folder / '1.png'), header_only=True)[0].shape == (64, 80, 4)
    out = tmp_path / 'out'
    out.mkdir()
    batch = BatchWorker([str(folder)], 'custom', str(out), {
        'reg_methods': ['ecc'], 'fusion_method': 'openfocus_b', 'format': 'png'},
        thread_count=1, use_gpu=False)
    with pytest.raises(ValueError):
        batch.process_single_folder(str(folder))
    assert not (out / 'one_transparent_px.png').exists()


@pytest.mark.parametrize('header_only', [True, False])
def test_large_4k_opaque_and_transparent_rgba_png(tmp_path, header_only):
    """Large RGBA PNGs exceeding PREVIEW_DECODE_BUDGET stream alpha in O(width) RAM."""
    from PIL import Image

    from core.source_frames import scan_source

    opaque_path = tmp_path / 'uhd_opaque.png'
    opaque_arr = np.empty((2304, 4096, 4), dtype=np.uint8)
    opaque_arr[..., :3] = 180
    opaque_arr[..., 3] = 255
    Image.fromarray(opaque_arr, mode='RGBA').save(opaque_path, compress_level=1)

    opaque_frame = scan_source(str(opaque_path), header_only=header_only)[0]
    assert opaque_frame.shape == (2304, 4096, 3)
    assert opaque_frame.native_shape == (2304, 4096, 3)

    trans_path = tmp_path / 'uhd_transparent_last_px.png'
    opaque_arr[2303, 4095, 3] = 254
    Image.fromarray(opaque_arr, mode='RGBA').save(trans_path, compress_level=1)

    trans_frame = scan_source(str(trans_path), header_only=header_only)[0]
    assert trans_frame.shape == (2304, 4096, 4)
    assert trans_frame.native_shape == (2304, 4096, 4)


def test_large_16bit_opaque_rgba_png_exceeding_preview_budget(tmp_path):
    """Large 16-bit opaque RGBA PNG (>32 MiB) still strips alpha via streaming scan."""
    import imagecodecs

    from core.source_frames import scan_source

    path = tmp_path / 'large_16bit_opaque.png'
    arr = np.full((2000, 3000, 4), 65535, dtype=np.uint16)
    arr[..., 0] = 1000
    arr[..., 1] = 2000
    arr[..., 2] = 3000
    path.write_bytes(imagecodecs.png_encode(arr, level=1))

    frame = scan_source(str(path), header_only=True)[0]
    assert frame.shape == (2000, 3000, 3)
    assert frame.native_shape == (2000, 3000, 3)
    assert frame.dtype == np.uint16


def _encode_png_with_filter(pixels: np.ndarray, color_type: int, filter_type: int) -> bytes:
    """Encode an 8-bit or 16-bit PNG forcing every scanline to use ``filter_type``."""
    import struct
    import zlib

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack('>I', len(payload))
            + tag
            + payload
            + struct.pack('>I', zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    h, w, _ = pixels.shape
    bit_depth = 16 if pixels.dtype == np.uint16 else 8
    raw = pixels.astype('>u2' if bit_depth == 16 else 'u1').tobytes()
    row_len = len(raw) // h
    bpp = row_len // w
    rows = [np.frombuffer(raw[y * row_len:(y + 1) * row_len], dtype=np.uint8) for y in range(h)]

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        return b if pb <= pc else c

    idat_raw = bytearray()
    for y, row in enumerate(rows):
        idat_raw.append(filter_type)
        prev = rows[y - 1] if y > 0 else None
        for i, val in enumerate(row):
            a = int(row[i - bpp]) if i >= bpp else 0
            b = int(prev[i]) if prev is not None else 0
            c = int(prev[i - bpp]) if (prev is not None and i >= bpp) else 0
            if filter_type == 0:
                pred = 0
            elif filter_type == 1:
                pred = a
            elif filter_type == 2:
                pred = b
            elif filter_type == 3:
                pred = (a + b) // 2
            else:
                pred = paeth(a, b, c)
            idat_raw.append((int(val) - pred) & 0xFF)

    ihdr = struct.pack('>IIBBBBB', w, h, bit_depth, color_type, 0, 0, 0)
    return b''.join((
        b'\x89PNG\r\n\x1a\n',
        chunk(b'IHDR', ihdr),
        chunk(b'IDAT', zlib.compress(bytes(idat_raw), level=1)),
        chunk(b'IEND', b''),
    ))


@pytest.mark.parametrize('filter_type', [0, 1, 2, 3, 4])
@pytest.mark.parametrize('dtype,color_type,channels', [
    (np.uint8, 6, 4),
    (np.uint8, 4, 2),
    (np.uint16, 6, 4),
])
@pytest.mark.parametrize('spot', [None, (0, 0), (0, 7), (4, 0), (4, 7)])
def test_png_stream_alpha_handles_all_filters_and_corners(
        tmp_path, filter_type, dtype, color_type, channels, spot):
    from core.source_frames import _png_stream_has_transparency

    h, w = 5, 8
    top = np.iinfo(dtype).max
    arr = np.empty((h, w, channels), dtype=dtype)
    for c in range(channels - 1):
        arr[..., c] = (c * 37 + np.arange(w)[None, :] * 11 + np.arange(h)[:, None] * 17) % (top + 1)
    arr[..., -1] = top
    if spot is not None:
        arr[spot[0], spot[1], -1] = top - 1

    path = tmp_path / f'f{filter_type}_{np.dtype(dtype).name}_{color_type}.png'
    path.write_bytes(_encode_png_with_filter(arr, color_type, filter_type))
    verdict = _png_stream_has_transparency(str(path), (w, h), dtype)
    assert verdict is (spot is not None)


@pytest.mark.parametrize('has_transparent_pixel', [True, False])
@pytest.mark.parametrize('header_only', [True, False])
def test_16bit_rgb_png_trns_key_does_not_overflow(tmp_path, has_transparent_pixel, header_only):
    """16-bit RGB PNG with 16-bit tRNS key (e.g. >255) never raises OverflowError."""
    import struct
    import zlib
    import imagecodecs

    from core.source_frames import scan_source

    arr = np.full((8, 10, 3), [100, 200, 300], dtype=np.uint16)
    if has_transparent_pixel:
        arr[2, 3] = [1000, 2000, 3000]
    raw = imagecodecs.png_encode(arr)
    idat_pos = raw.find(b'IDAT') - 4
    trns_payload = struct.pack('>HHH', 1000, 2000, 3000)
    trns_chunk = (
        struct.pack('>I', len(trns_payload))
        + b'tRNS'
        + trns_payload
        + struct.pack('>I', zlib.crc32(b'tRNS' + trns_payload) & 0xFFFFFFFF)
    )
    path = tmp_path / f'rgb16_trns_{has_transparent_pixel}.png'
    path.write_bytes(raw[:idat_pos] + trns_chunk + raw[idat_pos:])

    frame = scan_source(str(path), header_only=header_only)[0]
    expected_ch = 4 if has_transparent_pixel else 3
    assert frame.dtype == np.uint16
    assert frame.shape == (8, 10, expected_ch)
    assert frame.native_shape == (8, 10, expected_ch)
