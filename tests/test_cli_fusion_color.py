"""Headless 16-bit ICC preparation through real input and output files."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import tifffile

from core import cli, image_loader, source_frames
from core.fusion_color import fusion_working_profile
from core.grouped_fusion import grouped_fuse, prepare_grouped_colors
from utils.image_utils import imwrite_auto, srgb_icc_profile


ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.usefixtures('isolated_process_env')


def _run(*options):
    code = '''
import sys
from core.cli import run_cli
status = run_cli(sys.argv[1:])
assert not any(name.startswith(('PyQt', 'PySide')) for name in sys.modules)
raise SystemExit(status)
'''
    result = subprocess.run(
        [sys.executable, '-c', code, '--method', 'openfocus_a', '--cpu', '--threads', '1',
         *map(str, options)], cwd=ROOT, capture_output=True, encoding='utf-8', timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _pattern(height=64, width=80):
    y, x = np.indices((height, width), dtype=np.int32)
    return np.stack((3500 + (x * 353 + y * 521) % 50001,
                     7800 + (x * 401 + y * 227) % 45001,
                     2500 + (x * 139 + y * 709) % 55001), axis=-1).astype(np.uint16)


def _working_rgb(rgb):
    from imagecodecs import cms_transform
    return cms_transform(rgb, srgb_icc_profile(), fusion_working_profile(),
                         colorspace='rgb', outcolorspace='rgb')


def _write_pages(path, *pages):
    with tifffile.TiffWriter(path) as writer:
        for pixels, profile, reduced in pages:
            writer.write(pixels, photometric='rgb', iccprofile=profile or None,
                         subfiletype=1 if reduced else 0, metadata=None)


def _read_tiff(path):
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        tag = page.tags.get('InterColorProfile')
        return page.asarray(), tag.value if tag is not None else b''


def test_mixed_multipage_uint16_cli_matches_preconverted_working_stack(tmp_path):
    srgb = _pattern()
    working = _working_rgb(srgb)
    source, reference = tmp_path / 'mixed.tif', tmp_path / 'working.tif'
    _write_pages(source, (srgb, srgb_icc_profile(), False), (srgb[::2, ::2], b'', True),
                 (working, fusion_working_profile(), False), (srgb, srgb_icc_profile(), False))
    _write_pages(reference, *((working, fusion_working_profile(), False),) * 3)
    output, expected_output = tmp_path / 'mixed-out.tif', tmp_path / 'working-out.tif'
    _run('--input', source, '--output', output, '--sort', 'desc')
    _run('--input', reference, '--output', expected_output, '--sort', 'desc')

    actual, profile = _read_tiff(output)
    expected, common_profile = _read_tiff(expected_output)
    assert profile == common_profile == fusion_working_profile()
    assert actual.dtype == np.uint16
    assert np.unique(actual[..., 0]).size > 256
    np.testing.assert_allclose(actual, expected, atol=2, rtol=0)
    assert np.mean(np.abs(actual.astype(np.int32) - srgb)) > 500


def test_profile_only_header_scan_keeps_page_order_and_reuses_validation(tmp_path, monkeypatch):
    srgb, working = srgb_icc_profile(), fusion_working_profile()
    pixels = _pattern()
    source = tmp_path / 'profiles.tif'
    _write_pages(source, (pixels, srgb, False), (pixels[::2, ::2], b'', True),
                 (pixels, working, False), (pixels, srgb, False))
    validate = image_loader._display_profile
    opened, validated = [], []
    tiff_file = tifffile.TiffFile

    def open_tiff(path):
        opened.append(path)
        return tiff_file(path)

    def validate_once(path, profile, cmyk):
        validated.append(profile)
        return validate(path, profile, cmyk)

    monkeypatch.setattr(tifffile, 'TiffFile', open_tiff)
    monkeypatch.setattr(image_loader, '_display_profile', validate_once)
    monkeypatch.setattr(image_loader, '_tiff_page_exif',
                        lambda *_: pytest.fail('profile-only scan read page EXIF'))
    profiles = []
    frames = source_frames.scan_source(source, header_only=True, profiles_out=profiles)
    assert len(opened) == 1
    assert [frame.page for frame in frames] == [0, 2, 3]
    assert profiles == [srgb, working, srgb]
    assert validated == [srgb, working]
    assert profiles[0] is profiles[2]


@pytest.mark.parametrize('tagged', [False, True])
def test_common_profile_keeps_cli_source_identity(tmp_path, tagged):
    tag = srgb_icc_profile() if tagged else b''
    source = tmp_path / 'common.tif'
    pixels = _pattern()
    _write_pages(source, (pixels, tag, False), (pixels, tag, False))
    args = cli.build_parser().parse_args(['-i', str(source), '-o', str(tmp_path / 'out.tif'),
                                          '--method', 'openfocus_a', '--cpu', '--threads', '1'])
    frames = cli._load_images([str(source)], lazy=True, stack_args=args)
    assert args._fusion_color_plan is None
    assert args._output_icc_profile == tag
    cli._fuse_stack(frames, args)
    assert all(used is original for used, original in zip(args._depth_frames, frames, strict=True))


def test_grouped_colors_normalize_original_tail_in_final_round(tmp_path):
    from imagecodecs import cms_profile, cms_transform

    srgb = _pattern()
    working = _working_rgb(srgb)
    linear = cms_profile('rgb', whitepoint=(.3127, .3290),
                         primaries=(.64, .33, .30, .60, .15, .06),
                         transferfunction=np.linspace(0, 1, 4096, dtype=np.float32))
    encoded_tail = cms_transform(srgb, srgb_icc_profile(), linear, colorspace='rgb')
    expected_tail = cms_transform(encoded_tail, linear, fusion_working_profile(), colorspace='rgb')
    folder = tmp_path / 'sources'
    folder.mkdir()
    paths = [folder / f'{index}.tif' for index in range(5)]
    for path in paths[:-1]:
        _write_pages(path, (srgb, srgb_icc_profile(), False))
    # The first two groups have only one profile. The differently encoded
    # singleton does not get decoded until it joins the final round.
    _write_pages(paths[-1], (encoded_tail, linear, False))
    preparation = prepare_grouped_colors(paths)
    assert preparation.output_profile == fusion_working_profile()
    expected_bgr = working[..., ::-1]
    expected_tail_bgr = expected_tail[..., ::-1]
    calls = []

    def fuse(frames):
        calls.append(len(frames))
        for index, frame in enumerate(frames):
            assert frame.dtype == np.uint16
            expected = expected_tail_bgr if len(calls) == 4 and index == 1 else expected_bgr
            np.testing.assert_allclose(frame, expected, atol=2, rtol=0)
        return frames[-1]

    result = grouped_fuse(paths, 2, 0, fuse, color_preparation=preparation)
    assert calls == [2, 2, 2, 2]
    np.testing.assert_allclose(result, expected_tail_bgr, atol=2, rtol=0)

    output = tmp_path / 'grouped.tif'
    _run('--input', folder, '--output', output, '--group-size', '2')
    actual, tag = _read_tiff(output)
    assert tag == fusion_working_profile()
    assert actual.dtype == np.uint16 and np.unique(actual[..., 0]).size > 256
    # The independently encoded linear-light source is quantized before its
    # conversion back to the working space.
    np.testing.assert_allclose(actual, working, atol=32, rtol=0)


def test_reverse_registration_background_sources_are_in_working_profile(tmp_path, monkeypatch):
    srgb = _pattern()
    working = _working_rgb(srgb)
    first, second = tmp_path / 'first.tif', tmp_path / 'second.tif'
    _write_pages(first, (srgb, srgb_icc_profile(), False))
    _write_pages(second, (working, fusion_working_profile(), False))
    args = cli.build_parser().parse_args(['-i', str(first), str(second), '-o', str(tmp_path / 'out.tif'),
                                          '--align', 'openfocus', '--sort', 'desc', '--auto-background',
                                          '--cpu', '--threads', '1'])
    args._stack_paths = []
    frames = cli._load_images([str(first), str(second)], lazy=True,
                              loaded_paths=args._stack_paths, stack_args=args)

    from core import background_fill, registration

    def register_ordered(_registration, ordered, **_options):
        assert ordered == list(reversed(frames))
        return ordered

    def replace_background(normalized, fused, **_options):
        for frame in normalized:
            np.testing.assert_allclose(source_frames.resolve_frame(frame), working[..., ::-1], atol=2, rtol=0)
        return SimpleNamespace(image=fused, changed=False, subject_fraction=1.0)

    monkeypatch.setattr(registration.ImageRegistration, 'process', register_ordered)
    monkeypatch.setattr(background_fill, 'replace_background', replace_background)
    fused = cli._fuse_stack(frames, args)
    assert args._depth_frames[0] is frames[1]
    assert args._depth_paths == [str(second), str(first)]
    assert args._output_icc_profile == fusion_working_profile()
    assert cli._auto_background(args, fused).image is fused


def test_mixed_transparent_png_keeps_original_alpha_and_working_tag(tmp_path):
    srgb = _pattern()
    working = _working_rgb(srgb)
    alpha = np.zeros(srgb.shape[:2], dtype=np.uint16)
    alpha[4:-4, 8:-8] = 26123
    paths = [tmp_path / 'srgb.png', tmp_path / 'working.png']
    for path, pixels, tag in zip(paths, (srgb, working), (srgb_icc_profile(), fusion_working_profile())):
        bgra = np.dstack((pixels[..., ::-1], alpha))
        bgra[alpha == 0, :3] = 12345 if path == paths[0] else 60001
        assert imwrite_auto(str(path), bgra, icc_profile=tag, exif=b'')
    out = tmp_path / 'result.png'
    _run('--input', *paths, '--output', out)
    actual = cv2.imread(str(out), cv2.IMREAD_UNCHANGED)
    assert actual.dtype == np.uint16
    np.testing.assert_array_equal(actual[..., 3], alpha)
    np.testing.assert_array_equal(actual[alpha == 0, :3], 0)
    np.testing.assert_allclose(actual[alpha != 0, :3], working[..., ::-1][alpha != 0], atol=8, rtol=0)
    assert image_loader._read_icc_profile(str(out)) == fusion_working_profile()
