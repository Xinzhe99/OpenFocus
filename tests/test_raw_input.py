"""Camera RAW input, container previews, and 16-bit RAW memory admission tests."""
from dataclasses import replace
from io import BytesIO
import os
import struct
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from PIL import Image
import pytest

from core import batch_converter, image_loader as il, raw_container_previews as containers, registration, resource_policy as policy, source_frames
from core.render_preflight import estimate_render_memory
from utils import linear_dng

GiB, MiB = 1024 ** 3, 1024 ** 2


def _write_bayer_dng(path, rgb):
    """A minimal uncompressed RGGB mosaic that LibRaw decodes as a Bayer sensor."""
    import tifffile

    h, w = rgb.shape[:2]
    mosaic = np.empty((h, w), np.uint16)
    mosaic[0::2, 0::2], mosaic[0::2, 1::2] = rgb[0::2, 0::2, 0], rgb[0::2, 1::2, 1]
    mosaic[1::2, 0::2], mosaic[1::2, 1::2] = rgb[1::2, 0::2, 1], rgb[1::2, 1::2, 2]
    rat = lambda vals, d=10000: tuple(int(p) for v in vals for p in (round(v * d), d))  # noqa: E731
    mat = (0.8293, -0.1611, -0.1132, -0.4759, 1.2711, 0.2275, -0.1013, 0.2415, 0.5509)
    tifffile.imwrite(path, mosaic, photometric=32803, compression=None, subfiletype=0, metadata=None, extratags=[
        (271, 's', 0, 'Example', False), (272, 's', 0, 'Example Camera', False),
        (33421, 'H', 2, (2, 2), False), (33422, 'B', 4, (0, 1, 1, 2), False),
        (50706, 'B', 4, (1, 4, 0, 0), False), (50707, 'B', 4, (1, 1, 0, 0), False),
        (50708, 's', 0, 'Example Camera', False), (50714, 'H', 1, 0, False), (50717, 'H', 1, 65535, False),
        (50721, '2i', 9, rat(mat), False), (50728, '2I', 3, rat((0.6, 1.0, 0.7)), False), (50778, 'H', 1, 21, False),
    ])


def _gradient(height, width):
    y, x = np.indices((height, width))
    return np.stack((3000 + x * 40, 5000 + y * 40, 4000 + (x + y) * 20), axis=2).astype(np.uint16)


def _fake_raw(width=104, height=98, flip=0, aspect=1.0, raw_type='flat', pattern=(2, 2), colors=3,
              post_fn=None, calls=None, rgb_xyz=None, wb=None, black=None, white=16383):
    oriented = (width, height) if flip not in (4, 5, 6, 7) else (height, width)

    class Raw:
        sizes = SimpleNamespace(width=width, height=height, raw_width=width + 8, raw_height=height + 8, pixel_aspect=aspect, flip=flip)
        raw_pattern = np.zeros(pattern, np.uint8)
        num_colors = colors

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            pass

        def open_file(self, _path):
            pass

        def unpack(self):
            pass

        def postprocess(self, **kw):
            if post_fn is not None:
                return post_fn(oriented, kw)
            if calls is not None:
                calls.append(kw.get('half_size'))
            w, h = oriented
            if kw.get('half_size'):
                w, h = (w + 1) // 2, (h + 1) // 2
            y, x = np.indices((h, w))
            return np.stack((x * 300, y * 300, (x + y) * 150), axis=2).astype(np.uint16)

    Raw.raw_type = raw_type
    if rgb_xyz is not None:
        Raw.rgb_xyz_matrix = rgb_xyz
    if wb is not None:
        Raw.camera_whitebalance = wb
    if black is not None:
        Raw.black_level_per_channel = black
    Raw.white_level = white
    return Raw


def _bayer_sensor(tmp_path, monkeypatch, **kw):
    calls = []
    Raw = _fake_raw(calls=calls, **kw)
    monkeypatch.setattr(il, 'RAWPY_AVAILABLE', True)
    monkeypatch.setattr(il, 'rawpy', SimpleNamespace(RawPy=Raw, RawType=SimpleNamespace(Flat='flat', Stack='stack')), raising=False)
    path = tmp_path / 'frame.orf'
    path.touch()
    return str(path), calls, ((kw.get('width', 104), kw.get('height', 98)) if kw.get('flip', 0) not in (4, 5, 6, 7)
                              else (kw.get('height', 98), kw.get('width', 104)))


def test_raw_support_unicode_and_raf_metadata_probe(monkeypatch, tmp_path):
    assert (il.RAW_FORMATS <= il.ImageStackLoader.SUPPORTED_FORMATS) == il.RAWPY_AVAILABLE
    img = np.arange(12 * 10 * 3, dtype=np.uint16).reshape(12, 10, 3) * 100
    path = os.path.join(str(tmp_path), "帧_01.png")
    ok, buf = cv2.imencode(".png", img)
    assert ok
    buf.tofile(path)
    out = il.decode_image(path)
    assert out.dtype == np.uint16 and (out == img).all()

    monkeypatch.setattr(il, "RAWPY_AVAILABLE", False)
    p = tmp_path / "frame.cr2"
    p.write_bytes(b"not really raw")
    assert il.decode_image(str(p)) is None

    reads = []

    class RawStream(BytesIO):
        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    monkeypatch.setattr(il, "open", lambda *_: RawStream(b"FUJIFILMCCD-RAW " + b"x" * 4096), raising=False)
    assert il._read_raw_exif_bytes("frame.RAF") == b"" and reads == [4]


def test_scaled_raw_and_rgb_to_bgr_conversions(monkeypatch, tmp_path):
    rgb = np.random.default_rng(7).integers(0, 65536, (73, 95, 3), dtype=np.uint16)

    def post(_oriented, kw):
        assert not kw['half_size']
        return rgb.copy()

    Raw = _fake_raw(width=rgb.shape[1], height=rgb.shape[0], pattern=(6, 6), post_fn=post)
    monkeypatch.setattr(il, 'RAWPY_AVAILABLE', True)
    monkeypatch.setattr(il, 'rawpy', SimpleNamespace(RawPy=Raw, RawType=SimpleNamespace(Flat='flat', Stack='stack')), raising=False)
    path = tmp_path / 'frame.raf'
    path.touch()
    original = np.ascontiguousarray(rgb[:, :, ::-1])
    for scale in (0.16, 0.5, 1.0):
        res = il._decode_one_source(str(path), scale)
        exp = il._downscale_page(original, scale)
        assert res.error is None and res.pages[0].dtype == np.uint16 and res.pages[0].flags.c_contiguous
        np.testing.assert_array_equal(res.pages[0], exp)
        frame = source_frames.SourceFrame(str(path), 0, exp.shape, exp.dtype, None, source_frames._fingerprint(str(path)),
                                          scale=scale, native_shape=rgb.shape, raw_sensor_shape=rgb.shape[:2])
        source_frames.SOURCE_CACHE.clear()
        np.testing.assert_array_equal(frame.full_resolution(), exp)

    # rgb_to_bgr checks
    rng = np.random.default_rng(11)
    for dt in (np.uint8, np.uint16):
        arr = rng.integers(0, np.iinfo(dt).max + 1, (37, 53, 3), dtype=dt)
        for src in (arr, arr[::2, 3:], arr[:, ::-1], np.asfortranarray(arr)):
            before = src.copy()
            bgr = il.rgb_to_bgr(src)
            assert bgr.dtype == dt and bgr.shape == src.shape and bgr.flags.c_contiguous and bgr.flags.writeable
            assert not np.shares_memory(bgr, src)
            np.testing.assert_array_equal(bgr, np.ascontiguousarray(src[:, :, ::-1]))
            np.testing.assert_array_equal(src, before)
    extremes = np.array([[[0, 1, 65535], [65534, 32768, 255]]], np.uint16)
    np.testing.assert_array_equal(il.rgb_to_bgr(extremes), np.ascontiguousarray(extremes[:, :, ::-1]))

    calls, real = [], cv2.cvtColor
    monkeypatch.setattr(il.cv2, 'cvtColor', lambda img, code, *a, **k: (calls.append(code), real(img, code, *a, **k))[1])
    il.rgb_to_bgr(rng.integers(0, 65536, (5, 7, 3), dtype=np.uint16))
    il.rgb_to_bgr(rng.integers(0, 256, (5, 7, 3), dtype=np.uint8))
    assert calls == [cv2.COLOR_RGB2BGR] * 2
    for other in (rng.integers(0, 65536, (5, 7, 1), np.uint16), rng.integers(0, 65536, (5, 7, 4), np.uint16),
                  rng.integers(-99, 99, (5, 7, 3)).astype(np.int16), rng.random((5, 7, 3)), rng.random((5, 7, 3), np.float32)):
        r = il.rgb_to_bgr(other)
        assert r.flags.c_contiguous and r.dtype == other.dtype
        np.testing.assert_array_equal(r, np.ascontiguousarray(other[:, :, ::-1]))
    assert len(calls) == 2


def test_raw_budget_rejection_precedes_native_unpack(tmp_path, monkeypatch):
    path = tmp_path / 'sensor.raf'
    path.write_bytes(b'raw')
    calls = []

    class Raw:
        sizes = SimpleNamespace(width=6000, height=4000, raw_width=6200, raw_height=4100, pixel_aspect=1, flip=0)
        def __enter__(self): return self
        def __exit__(self, *_a): pass
        def open_file(self, _p): pass
        def unpack(self): calls.append('unpack')
        def postprocess(self, **_kw): calls.append('postprocess')

    monkeypatch.setattr(il, 'RAWPY_AVAILABLE', True)
    monkeypatch.setattr(il, 'rawpy', SimpleNamespace(RawPy=Raw), raising=False)
    monkeypatch.setattr(policy, 'require_memory', lambda req, **_: (_ for _ in ()).throw(
        policy.ResourceLimitError('budget')) if req == policy.raw_decode_bytes(6200, 4100, 6000 * 4000 * 6, 3) else None)
    with pytest.raises(policy.ResourceLimitError):
        il._read_raw(str(path))
    assert calls == []


@pytest.mark.parametrize('flip', [0, 3, 5, 6])
@pytest.mark.parametrize('scale, half', [(1.0, False), (0.75, False), (0.51, False),
                                         (0.5, True), (0.22, True), (0.11, True), (0.004, True)])
def test_bayer_raw_decodes_at_half_size_only_at_half_scale_or_less(tmp_path, monkeypatch, flip, scale, half):
    path, calls, (width, height) = _bayer_sensor(tmp_path, monkeypatch, flip=flip)
    image = il.decode_image(path, scale_factor=scale)
    assert calls == [half]
    expected = (height, width) if scale == 1.0 else (max(1, int(height * scale)), max(1, int(width * scale)))
    assert image.shape == (*expected, 3) and image.dtype == np.uint16 and image.flags.c_contiguous
    if min(expected) > 4:
        assert image[1, -1, 2] > image[1, 0, 2] and image[-1, 1, 1] > image[0, 1, 1]


def test_half_size_header_aspect_and_non_bayer_sensors(tmp_path, monkeypatch):
    path, calls, (width, height) = _bayer_sensor(tmp_path, monkeypatch, flip=6)
    for scale in (0.5, 0.37, 0.11):
        shape = (max(1, int(height * scale)), max(1, int(width * scale)), 3)
        frame = source_frames.SourceFrame(path, 0, shape, np.dtype(np.uint16), None, source_frames._fingerprint(path),
                                          scale=scale, native_shape=(height, width, 3))
        source_frames.SOURCE_CACHE.clear()
        assert frame.full_resolution().shape == shape
    assert calls == [True, True, True]

    p_asp, c_asp, _ = _bayer_sensor(tmp_path, monkeypatch, width=100, height=80, aspect=0.5)
    assert il.decode_image(p_asp, scale_factor=0.25).shape == (40, 25, 3) and c_asp == [True]

    for sensor in (dict(pattern=(6, 6)), dict(raw_type='stack'), dict(colors=4), dict(width=103), dict(height=99)):
        p_s, c_s, (w, h) = _bayer_sensor(tmp_path, monkeypatch, **sensor)
        assert il.decode_image(p_s, scale_factor=0.25).shape == (int(h * 0.25), int(w * 0.25), 3) and c_s == [False]


@pytest.mark.parametrize('scale', [0.5, 0.3, 0.11])
def test_half_size_real_mosaic_odd_edges_and_align_cache_invalidation(tmp_path, monkeypatch, scale):
    pytest.importorskip('rawpy')
    pytest.importorskip('tifffile')
    from utils import align_cache

    path = str(tmp_path / 'sensor.dng')
    _write_bayer_dng(path, _gradient(100, 104))
    full = il.decode_image(path)
    expected = il._downscale_page(full, scale)
    image = il.decode_image(path, scale_factor=scale)
    assert full.shape == (100, 104, 3) and image.shape == expected.shape and image.dtype == np.uint16
    assert not np.array_equal(image, expected) and np.abs(image.astype(np.int32) - expected).max() < 400
    source_frames.SOURCE_CACHE.clear()
    np.testing.assert_array_equal(source_frames.resolve_frame(source_frames.scan_source(path, scale, header_only=True)[0]), image)

    if scale == 0.5:
        for shape in ((99, 104), (100, 103)):
            odd = str(tmp_path / f'odd_{shape[0]}.dng')
            _write_bayer_dng(odd, _gradient(*shape))
            scaled = il.decode_image(odd, scale_factor=0.5)
            np.testing.assert_array_equal(scaled, il._downscale_page(il.decode_image(odd), 0.5))
            assert scaled[:, -1].min() > 1000 and scaled[-1].min() > 1000

        # Align cache signature & stale plan invalidation
        dngs = [str(tmp_path / f's-{i}.dng') for i in range(2)]
        for i, p in enumerate(dngs):
            _write_bayer_dng(p, _gradient(100, 104) + i)
        pic = str(tmp_path / 'picture.png')
        assert cv2.imwrite(pic, np.zeros((100, 104, 3), np.uint16))

        def sigs():
            res = {}
            for sc in (1.0, 0.75, 0.5, 0.25):
                srcs = [source_frames.scan_source(p, sc, header_only=True)[0] for p in dngs]
                lin = [source_frames.scan_source(p, sc, linear=True, header_only=True)[0] for p in dngs]
                res['raw', sc] = align_cache._plan_signature(str(tmp_path), [os.path.basename(p) for p in dngs], srcs, None)
                res['linear', sc] = align_cache._plan_signature(str(tmp_path), [os.path.basename(p) for p in dngs], lin, None)
                res['still', sc] = align_cache._plan_signature(str(tmp_path), ['picture.png'], source_frames.scan_source(pic, sc, header_only=True), None)
            return res

        cur = sigs()
        with monkeypatch.context() as mp:
            mp.setattr(align_cache, '_reduced_raw_decode', lambda _: False)
            old = sigs()
        assert {k for k in cur if cur[k] != old[k]} == {('raw', 0.5), ('raw', 0.25)}

        tex = cv2.GaussianBlur(np.random.default_rng(3).integers(2000, 30000, (210, 220, 3)).astype(np.float32), (0, 0), 3)
        dpaths = [str(tmp_path / f'p-{i}.dng') for i in range(2)]
        for i, p in enumerate(dpaths):
            _write_bayer_dng(p, tex[i * 2:i * 2 + 200, i * 2:i * 2 + 208].astype(np.uint16))
        names = [os.path.basename(p) for p in dpaths]
        scan = lambda: (source_frames.SOURCE_CACHE.clear(), [source_frames.scan_source(p, 0.5, header_only=True)[0] for p in dpaths])[1]  # noqa: E731
        with monkeypatch.context() as mp:
            mp.setattr(il, '_raw_half_size', lambda *_: False)
            mp.setattr(align_cache, '_reduced_raw_decode', lambda _: False)
            srcs = scan()
            eng = registration.ImageRegistration('ecc', downscale_width=80, defer_warps=True)
            eng.process(srcs, thread_count=1)
            ident = {'registration_backend': 'opencv-perspective-v1', 'alignment_steps': ['ecc'],
                     'downscale_width': 80, 'registration_parameters': dict(eng.parameters)}
            align_cache.save_alignment_plan(str(tmp_path), names, eng.alignment_plan, srcs, identity=ident)
            assert align_cache.load_alignment_plan(str(tmp_path), names, scan(), identity=ident) == eng.alignment_plan
        assert align_cache.load_alignment_plan(str(tmp_path), names, scan(), identity=ident) is None
        monkeypatch.setattr(align_cache, '_reduced_raw_decode', lambda _: False)
        srcs = scan()
        stale = align_cache.load_alignment_plan(str(tmp_path), names, srcs, identity=ident)
        assert stale == eng.alignment_plan
        with pytest.raises(ValueError, match='pixels changed'):
            for fr in registration.apply_alignment_plan(srcs, stale, defer_warps=True):
                source_frames.resolve_frame(fr)


# ---------------------------------------------------------------------------
# Bounded container previews (NEF, ORF, CR3)
# ---------------------------------------------------------------------------

def _jpeg(color=(200, 40, 30), size=(32, 24)):
    out = BytesIO()
    Image.new('RGB', size, color).save(out, 'JPEG', quality=95)
    return out.getvalue()


def _ifd(bo, entries, next_offset=0):
    data = struct.pack(bo + 'H', len(entries))
    for tag, kind, count, value in sorted(entries):
        field = struct.pack(bo + 'HH', value, 0) if (kind == 3 and count == 1) else struct.pack(bo + 'I', value)
        data += struct.pack(bo + 'HHI', tag, kind, count) + field
    return data + struct.pack(bo + 'I', next_offset)


def _orf(preview, thumbnail=None, *, bo='<', header='om', valid=1, start_delta=0, length_delta=0, cs_type=13, cs_offset_delta=0):
    magic = (b'IIRO' if bo == '<' else b'MMOR') + struct.pack(bo + 'I', 8)
    mn_hdr = (b'OM SYSTEM\x00\x00\x00' + (b'II' if bo == '<' else b'MM') + struct.pack(bo + 'H', 4) if header == 'om'
              else (b'OLYMPUS\x00' + (b'II' if bo == '<' else b'MM') + struct.pack(bo + 'H', 3) if header == 'olympus' else header))
    cs_rel = len(mn_hdr) + 2 + 12 * 2 + 4 + 8
    thumb_rel = cs_rel + 2 + 12 * 3 + 4 + 8
    prev_rel = thumb_rel + len(thumbnail or b'') + 8
    mn_entries = [(0x2020, cs_type, 1, cs_rel + cs_offset_delta), (0x0100, 7, len(thumbnail), thumb_rel) if thumbnail is not None else (0x0200, 4, 1, 0)]
    mn = bytearray(mn_hdr + _ifd(bo, mn_entries))
    mn += bytes(cs_rel - len(mn)) + _ifd(bo, [(0x0100, 4, 1, valid), (0x0101, 4, 1, prev_rel + start_delta), (0x0102, 4, 1, len(preview) + length_delta)])
    mn += bytes(thumb_rel - len(mn)) + (thumbnail or b'')
    mn += bytes(prev_rel - len(mn)) + preview
    ifd0 = _ifd(bo, [(0x0100, 4, 1, 5220), (0x0101, 4, 1, 3912), (0x8769, 4, 1, 64)])
    exif = _ifd(bo, [(0x927C, 7, len(mn), 128)])
    return magic + ifd0 + bytes(64 - 8 - len(ifd0)) + exif + bytes(128 - 64 - len(exif)) + bytes(mn)


def _box(kind, payload, *, extended=False):
    return (struct.pack('>I4sQ', 1, kind, 16 + len(payload)) if extended else struct.pack('>I', 8 + len(payload)) + kind) + payload


def _cr3(preview, thumbnail=None, *, prvw_uuid=containers.CR3_PREVIEW_UUID, jpeg_size_delta=0,
         prvw_gap=b'\x00\x00\x00\x00\x00\x00\x00\x01', extended_prvw=False):
    moov_c = b''
    if thumbnail is not None:
        thmb = _box(b'THMB', b'\x00\x00\x00\x00' + struct.pack('>HHIHH', 160, 120, len(thumbnail), 1, 0) + thumbnail)
        moov_c += _box(b'uuid', containers.CR3_METADATA_UUID + _box(b'CNCV', b'CanonCR3_001/00.09.00/00.00.00') + thmb)
    prvw = _box(b'PRVW', struct.pack('>IHHHHI', 0, 1, 1620, 1080, 1, len(preview) + jpeg_size_delta) + preview, extended=extended_prvw)
    return _box(b'ftyp', b'crx \x00\x00\x00\x01crx isom') + _box(b'moov', moov_c + _box(b'trak', b'')) + _box(b'uuid', prvw_uuid + prvw_gap + prvw) + _box(b'mdat', b'\x00' * 64)


def _nef_subifd(preview):
    ifd0_len, sub_len = 2 + 12 * 7 + 4, 2 + 12 * 4 + 4
    sub_at, jpeg_at = 8 + ifd0_len, 8 + ifd0_len + sub_len
    ifd0 = _ifd('<', [(254, 4, 1, 1), (256, 4, 1, 4), (257, 4, 1, 4), (259, 3, 1, 1), (262, 3, 1, 2), (273, 4, 1, jpeg_at + len(preview)), (330, 4, 1, sub_at)])
    sub = _ifd('<', [(254, 4, 1, 1), (259, 3, 1, 6), (513, 4, 1, jpeg_at), (514, 4, 1, len(preview))])
    return b'II*\x00' + struct.pack('<I', 8) + ifd0 + sub + preview + bytes(48)


class _NoSensorRaw:
    sizes = SimpleNamespace(width=5220, height=3912, raw_width=5240, raw_height=3912, pixel_aspect=1.0, flip=0)
    def __enter__(self): return self
    def __exit__(self, *_a): pass
    def open_file(self, _p): pass
    def extract_thumb(self):
        import rawpy
        raise rawpy.LibRawNoThumbnailError('no embedded thumbnail')
    def __getattr__(self, name): raise AssertionError(f'sensor access through rawpy: {name}')


def _bgr(encoded):
    with Image.open(BytesIO(encoded)) as img:
        return np.asarray(img.convert('RGB'))[:, :, ::-1]


def test_nef_orf_cr3_container_previews_and_guards(tmp_path, monkeypatch):
    rawpy = pytest.importorskip('rawpy')
    w = lambda name, data: ((p := tmp_path / name).write_bytes(data), str(p))[1]  # noqa: E731
    prev, thumb = _jpeg((20, 160, 90), (48, 36)), _jpeg((10, 10, 220), (16, 12))

    nef = w('frame.nef', _nef_subifd(prev))
    assert list(batch_converter._embedded_raw_jpegs(nef)) == [prev]
    np.testing.assert_array_equal(source_frames._raw_preview(_NoSensorRaw(), 1, nef), _bgr(prev))

    for endian, byte_order in (('little', '<'), ('big', '>')):
        for header in ('om', 'olympus'):
            path = w(f'{endian}_{header}.orf', _orf(prev, thumb, bo=byte_order, header=header))
            assert list(batch_converter._embedded_raw_jpegs(path)) == [prev, thumb]
    assert list(batch_converter._embedded_raw_jpegs(w('cs4.orf', _orf(prev, cs_type=4)))) == [prev]

    # Quadrant orientation check
    qimg = Image.new('RGB', (64, 48))
    for (x, y), col in {(0, 0): (255, 0, 0), (32, 0): (0, 255, 0), (0, 24): (0, 0, 255), (32, 24): (255, 255, 0)}.items():
        qimg.paste(col, (x, y, x + 32, y + 24))
    qbuf = BytesIO()
    qimg.save(qbuf, 'JPEG', quality=100)
    qpath = w('q.orf', _orf(qbuf.getvalue()))
    for ori, top_left in ((1, (0, 0, 255)), (3, (0, 255, 255)), (6, (255, 0, 0)), (8, (0, 255, 0))):
        res = source_frames._raw_preview(_NoSensorRaw(), ori, qpath)
        assert res.shape[:2] == ((48, 64) if ori in (1, 3) else (64, 48))
        np.testing.assert_allclose(res[2, 2], top_left, atol=12)

    # ORF bad previews, truncation, bounded IFD count
    for v in (dict(length_delta=10**6), dict(start_delta=10**7), dict(start_delta=1), dict(valid=0),
              dict(header=b'OLYMP\x00\x01\x00II\x03\x00\x00\x00\x00\x00'), dict(header=b'SOMETHING ELSE..'), dict(cs_type=7)):
        p = w('bad.orf', _orf(_jpeg(), thumb, **v))
        found = list(batch_converter._embedded_raw_jpegs(p))
        assert found in ([thumb], [])
        if 'header' in v:
            assert found == [] and isinstance(source_frames._raw_preview(_NoSensorRaw(), 1, p), source_frames._UnavailablePreview)

    full_orf = _orf(_jpeg(), thumb)
    for cut in (6, 12, 40, 70, 140, 200):
        p = w('trunc.orf', full_orf[:cut])
        assert list(batch_converter._embedded_raw_jpegs(p)) == []
        assert isinstance(source_frames._raw_preview(_NoSensorRaw(), 1, p), source_frames._UnavailablePreview)
    assert list(batch_converter._embedded_raw_jpegs(w('tp.orf', _orf(prev)[:-len(prev) // 2]))) == []
    bad_ifd = bytearray(_orf(_jpeg()))
    bad_ifd[8:10] = struct.pack('<H', 60000)
    assert list(batch_converter._embedded_raw_jpegs(w('bigifd.orf', bytes(bad_ifd)))) == []

    # CR3 layouts, truncation, oversized box, largesize header
    for ext in (False, True):
        assert list(batch_converter._embedded_raw_jpegs(w('a.cr3', _cr3(prev, thumb, extended_prvw=ext)))) == [prev, thumb]
        assert list(batch_converter._embedded_raw_jpegs(w('b.cr3', _cr3(prev, prvw_gap=b'', extended_prvw=ext)))) == [prev]
    for v in (dict(prvw_uuid=bytes(16)), dict(jpeg_size_delta=10**6), dict(prvw_gap=b'\x00' * 4)):
        assert list(batch_converter._embedded_raw_jpegs(w('bad.cr3', _cr3(_jpeg(), thumb, **v)))) == [thumb]
    for cut in (10, 20, 60, 120, 300):
        p = w('t.cr3', _cr3(_jpeg(), thumb)[:cut])
        list(batch_converter._embedded_raw_jpegs(p))
        source_frames._raw_preview(_NoSensorRaw(), 1, p)
    oversized = bytearray(_cr3(_jpeg()))
    ftyp_sz = struct.unpack('>I', oversized[:4])[0]
    oversized[ftyp_sz:ftyp_sz + 4] = struct.pack('>I', 0xFFFFFFF0)
    assert list(batch_converter._embedded_raw_jpegs(w('bigbox.cr3', bytes(oversized)))) == []
    cr3_b = _cr3(prev)
    f_sz = struct.unpack('>I', cr3_b[:4])[0]
    m_sz = struct.unpack('>I', cr3_b[f_sz:f_sz + 4])[0]
    assert list(batch_converter._embedded_raw_jpegs(w('ls.cr3', cr3_b[:f_sz] + struct.pack('>I4sQ', 1, b'moov', m_sz + 8) + cr3_b[f_sz + 8:]))) == [prev]

    # scan_source preview without sensor
    monkeypatch.setattr(rawpy, 'RawPy', _NoSensorRaw)
    for delta in (0, 10**6):
        fr = source_frames.scan_source(w(f's_{delta}.orf', _orf(prev, thumb, cs_offset_delta=delta)), 1.0)[0]
        assert fr.preview_is_available and fr.preview_is_display
        np.testing.assert_array_equal(source_frames.ensure_preview(fr), _bgr(thumb if delta else prev))
    for over in (False, True):
        with monkeypatch.context() as mp:
            if over:
                mp.setattr(Image, 'MAX_IMAGE_PIXELS', 256)
            fr = source_frames.scan_source(w(f's_{over}.cr3', _cr3(prev, thumb)), 1.0)[0]
            assert fr.preview_is_available and fr.preview_is_display
            np.testing.assert_array_equal(source_frames.ensure_preview(fr), _bgr(thumb if over else prev))

    # Shared cancellation, memory admission, size cap, TIFF magic, vanished file
    for name, bld in (('c.orf', lambda: _orf(prev, thumb)), ('c.cr3', lambda: _cr3(prev, thumb))):
        cp = w(name, bld())
        with pytest.raises(InterruptedError):
            list(batch_converter._embedded_raw_jpegs(cp, should_cancel=lambda: True))
        calls = []
        with pytest.raises(InterruptedError):
            source_frames._raw_preview(_NoSensorRaw(), 1, cp, should_cancel=lambda: (calls.append(1), len(calls) > 3)[1])
        with monkeypatch.context() as mp:
            mp.setattr(policy, 'require_memory', lambda _: (_ for _ in ()).throw(MemoryError('refused')))
            assert list(batch_converter._embedded_raw_jpegs(cp)) == []

    ranges, orig_orf = [], containers.orf_jpeg_ranges
    with monkeypatch.context() as mp:
        mp.setattr(containers, 'orf_jpeg_ranges', lambda *a: (f := orig_orf(*a), ranges.extend(f), [(o, 32 * 1024 * 1024 + 1) for o, _ in f])[2])
        assert list(batch_converter._embedded_raw_jpegs(w('cap.orf', _orf(prev)))) == [] and ranges
    with monkeypatch.context() as mp:
        mp.setattr(containers, 'orf_jpeg_ranges', lambda *_: pytest.fail('ORF parser on TIFF'))
        mp.setattr(containers, 'cr3_jpeg_ranges', lambda *_: pytest.fail('CR3 parser on TIFF'))
        assert list(batch_converter._embedded_raw_jpegs(w('tiff.orf', _nef_subifd(prev)))) == [prev]
    vp = w('van.orf', _orf(prev))
    real_gs = batch_converter.os.path.getsize
    monkeypatch.setattr(batch_converter.os.path, 'getsize', lambda n: (_ for _ in ()).throw(FileNotFoundError(n)) if str(n) == vp else real_gs(n))
    assert list(batch_converter._embedded_raw_jpegs(vp)) == []
    assert isinstance(source_frames._raw_preview(_NoSensorRaw(), 1, vp), source_frames._UnavailablePreview)


# ---------------------------------------------------------------------------
# 16-bit RAW memory admission, in-place decode, and staging
# ---------------------------------------------------------------------------

def _laptop_16gb():
    return policy.ResourceSnapshot(available_ram=9_025_671_168, total_ram=16_844_877_824,
                                   physical_cores=8, logical_cpus=16, commit_headroom=42_031_034_368)


def _raw_102mp_frames(tmp_path, count=29):
    return [source_frames.SourceFrame(str(tmp_path / f'_DSF{i:04d}.RAF'), 0, (8746, 11662, 3), np.dtype(np.uint16),
                                      None, (86_810_000, 0), native_shape=(8746, 11662, 3), raw_sensor_shape=(8754, 11808))
            for i in range(count)]


@pytest.mark.parametrize('alignment', ['openfocus', 'ecc', 'homography'])
@pytest.mark.parametrize('algorithm', ['openfocus_a', 'openfocus_b', 'openfocus_c'])
def test_102mp_raw_stack_admits_cleanly_on_16gb_machine(monkeypatch, tmp_path, alignment, algorithm):
    snap = _laptop_16gb()
    monkeypatch.setattr(policy, 'probe_resources', lambda *a, **k: snap)
    monkeypatch.setattr(policy, 'probe_memory', lambda: snap)
    frames = _raw_102mp_frames(tmp_path, count=29)
    est = estimate_render_memory(frames, algorithm, {}, register=True, alignment=alignment)
    assert policy.ram_ceiling(snap) == 9_025_671_168 - min(int(policy.RESERVE_RATIO * snap.total_ram), policy.RESERVE_CAP_BYTES)
    assert est.source_ram == policy.raw_decode_bytes(11808, 8754, frames[0].nbytes, 86_810_000)
    assert 1.5 * GiB < est.source_ram < 2.5 * GiB and est.registration_ram < 3.0 * GiB and est.fusion_ram < 3.2 * GiB and not est.ram_short


def test_raw_inplace_swap_linear_scratch_and_102mp_deferred_admission(tmp_path, monkeypatch):
    import rawpy
    from core import _native
    from core.openfocus_alignment import SourceFingerprint
    from fusion_methods._openfocus_gpu_a import _source_staging_bytes

    tight = policy.ResourceSnapshot(available_ram=2 * GiB, total_ram=8 * GiB, physical_cores=4, logical_cpus=8)
    with pytest.raises(policy.ResourceLimitError):
        policy.require_memory(source_frames.frame_resolution_bytes(_raw_102mp_frames(tmp_path, 1)[0], metadata_only=True), tight)

    for use_native in (False, True):
        with monkeypatch.context() as mp:
            if use_native and not hasattr(_native.load_native(), "of_align_swap_bgr_inplace_rows"):
                continue
            if not use_native:
                mp.setattr(_native, "load_native", lambda: None)
            px = np.random.default_rng(1).integers(0, 65536, (31, 37, 3), np.uint16)
            exp = px[..., ::-1].copy()
            il._exchange_red_blue(px)
            np.testing.assert_array_equal(px, exp)

    # _read_raw in-place RGB->BGR
    src_rgb = np.random.default_rng(42).integers(0, 65536, (48, 64, 3), dtype=np.uint16)
    post_buf = src_rgb.copy()
    Raw = _fake_raw(width=64, height=48, post_fn=lambda *_: post_buf)
    p = tmp_path / 'sample.raf'
    p.write_bytes(b'raw')
    with monkeypatch.context() as mp:
        mp.setattr(il, 'RAWPY_AVAILABLE', True)
        mp.setattr(il, 'rawpy', SimpleNamespace(RawPy=Raw, RawType=SimpleNamespace(Flat='flat', Stack='stack')), raising=False)
        res = il._read_raw(str(p), scale_factor=1.0)
        assert res is not None and res.ctypes.data == post_buf.ctypes.data
        np.testing.assert_array_equal(res, np.ascontiguousarray(src_rgb[:, :, ::-1]))

    # load_linear_raw bounded scratch
    raw_rgb = np.random.default_rng(7).integers(0, 16384, (1024, 1024, 3), dtype=np.uint16)
    lin_buf = raw_rgb.copy()
    lut = np.minimum(np.rint(np.arange(65536, dtype=np.float64) * (65535.0 / 16383.0)), 65535).astype(np.uint16)
    LinRaw = _fake_raw(width=1024, height=1024, raw_type=rawpy.RawType.Flat, post_fn=lambda *_: lin_buf,
                       rgb_xyz=np.array([[0.8293, -0.1611, -0.1132], [-0.4759, 1.2711, 0.2275], [-0.1013, 0.2415, 0.5509]]),
                       wb=[2.0, 1.0, 2.0, 1.0], black=[0.0] * 4, white=16383)
    lp = tmp_path / 'linear.raf'
    lp.write_bytes(b'raw')
    reservations = []
    with monkeypatch.context() as mp:
        mp.setattr(rawpy, 'RawPy', LinRaw)
        mp.setattr(linear_dng, '_camera_identity', lambda *_: ('Example', 'Camera'))
        mp.setattr(linear_dng, 'require_memory', reservations.append)
        img, meta = linear_dng.load_linear_raw(lp, scale_factor=1.0)
    assert meta.camera_model == 'Camera' and img.ctypes.data == lin_buf.ctypes.data
    np.testing.assert_array_equal(img, np.ascontiguousarray(lut[raw_rgb][:, :, ::-1]))
    sizes = LinRaw.sizes
    assert len(reservations) == 3
    assert reservations[1] == policy.raw_decode_bytes(sizes.raw_width, sizes.raw_height, raw_rgb.nbytes, 3)
    assert reservations[2] <= 4 * MiB + 65536 * 10 and reservations[2] < raw_rgb.nbytes

    # 102MP deferred ECC / Homography / PerspectiveWarp / GPU staging admission
    snap = _laptop_16gb()
    monkeypatch.setattr(policy, 'probe_resources', lambda *a, **k: snap)
    monkeypatch.setattr(policy, 'probe_memory', lambda: snap)
    frames = _raw_102mp_frames(tmp_path, count=29)
    for fr in frames:
        open(fr.path, 'wb').write(b'\x00')
    frames = [replace(fr, fingerprint=source_frames._fingerprint(fr.path)) for fr in frames]
    ecc_b = registration._plan_deferred_ecc(frames, 1024, True, policy.PREFERENCE_BALANCED, 0, None)
    assert ecc_b.prepare_bytes == source_frames.frame_resolution_bytes(frames[0]) and ecc_b.workers >= 1

    plans, real_plan = [], policy.plan_execution
    monkeypatch.setattr(policy, 'plan_execution', lambda wl, **kw: (pl := real_plan(wl, **kw), plans.append((wl, pl)), pl)[2])
    monkeypatch.setattr(registration.ImageRegistration, '_process_homography', lambda s, imgs, **kw: imgs)
    assert len(registration.ImageRegistration('homography', defer_warps=True).process(frames, thread_count=0, resource_preference='balanced')) == 29
    assert len(plans) == 1 and plans[0][0].fixed_bytes == 0 and plans[0][0].per_worker_bytes < 2.5 * GiB and plans[0][1].workers >= 1

    fr0 = frames[0]
    sfp = SourceFingerprint(fr0.shape, fr0.dtype.str, '0' * 64, fr0.path, 0, fr0.fingerprint, '', 'pixel')
    warp = registration.PerspectiveWarp(sfp, (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), '<f4', (11662, 8746), None, method='ecc')
    scratch = registration._perspective_scratch_bytes(fr0, warp, fr0.shape)
    assert scratch is not None and fr0.nbytes < scratch < fr0.nbytes + 128 * MiB
    assert _source_staging_bytes(fr0, fr0.shape, None, native_upload=True) == source_frames.frame_resolution_bytes(fr0) + fr0.nbytes


def test_is_raw_source_covers_gpr_and_ori_extensions():
    assert il.is_raw_source('clip.gpr') and il.is_raw_source('shot.ori')
    assert il.is_raw_source('CLIP.GPR') and il.is_raw_source('SHOT.ORI')
    assert not il.is_raw_source('photo.jpg')


def _tiff_raw_bytes(bo, *, small_len=2048, large_len=4096):
    """Minimal classic TIFF RAW container: IFD0 thumbnail plus a SubIFD preview."""
    u16 = lambda value: struct.pack(bo + 'H', value)
    u32 = lambda value: struct.pack(bo + 'I', value)
    small_off, subifd_off = 80, 50
    large_off = small_off + small_len
    ifd0 = (u16(3) + u16(513) + u16(4) + u32(1) + u32(small_off)
            + u16(514) + u16(4) + u32(1) + u32(small_len)
            + u16(330) + u16(4) + u32(1) + u32(subifd_off) + u32(0))
    subifd = (u16(2) + u16(513) + u16(4) + u32(1) + u32(large_off)
              + u16(514) + u16(4) + u32(1) + u32(large_len) + u32(0))
    header = (b'II*\x00' if bo == '<' else b'MM\x00*') + u32(8)
    jpeg = lambda length: b'\xff\xd8' + bytes(length - 4) + b'\xff\xd9'
    return header + ifd0 + subifd + jpeg(small_len) + jpeg(large_len)


def test_tiff_raw_jpeg_ranges_extracts_subifd_previews(tmp_path):
    for bo, name in (('<', 'le'), ('>', 'be')):
        path = tmp_path / f'raw_{name}.bin'
        path.write_bytes(_tiff_raw_bytes(bo))
        assert containers.tiff_raw_jpeg_ranges(str(path)) == ((80 + 2048, 4096), (80, 2048))


def test_tiff_raw_jpeg_ranges_rejects_malformed_containers(tmp_path):
    u16 = lambda value: struct.pack('<H', value)
    u32 = lambda value: struct.pack('<I', value)
    no_soi = (b'II*\x00' + u32(8) + (u16(2) + u16(513) + u16(4) + u32(1) + u32(22)
                                     + u16(514) + u16(4) + u32(1) + u32(2048) + u32(0)) + bytes(2048))
    for payload in (b'', b'II*\x00', b'XXXX' + u32(8) + bytes(64), no_soi):
        path = tmp_path / 'bad.bin'
        path.write_bytes(payload)
        assert containers.tiff_raw_jpeg_ranges(str(path)) == ()


def test_tiff_raw_jpeg_ranges_survives_subifd_cycles(tmp_path):
    u16 = lambda value: struct.pack('<H', value)
    u32 = lambda value: struct.pack('<I', value)
    ifd0 = (u16(3) + u16(513) + u16(4) + u32(1) + u32(50)
            + u16(514) + u16(4) + u32(1) + u32(2048)
            + u16(330) + u16(4) + u32(1) + u32(8) + u32(0))
    path = tmp_path / 'cycle.bin'
    path.write_bytes(b'II*\x00' + u32(8) + ifd0 + b'\xff\xd8' + bytes(2046))
    assert containers.tiff_raw_jpeg_ranges(str(path)) == ((50, 2048),)


def test_tiff_raw_jpeg_ranges_walks_next_ifd_and_multi_subifd(tmp_path):
    u16 = lambda value: struct.pack('<H', value)
    u32 = lambda value: struct.pack('<I', value)
    # Layout: header(8) + ifd0(2+12+4=18 @8) + sub_arr(8 @26) + sub1(2+24+4=30 @34)
    #         + sub2(30 @64) + ifd1(30 @94) + jpeg1(2048 @128) + jpeg2(6144 @2176) + jpeg3(4096 @8320)
    sub_arr_off, sub1_off, sub2_off, ifd1_off = 26, 34, 64, 94
    j1_off, j2_off, j3_off = 128, 128 + 2048, 128 + 2048 + 6144
    ifd0 = u16(1) + u16(330) + u16(4) + u32(2) + u32(sub_arr_off) + u32(ifd1_off)
    sub_arr = u32(sub1_off) + u32(sub2_off)
    mk_ifd = lambda off, ln: (u16(2) + u16(513) + u16(4) + u32(1) + u32(off)
                              + u16(514) + u16(4) + u32(1) + u32(ln) + u32(0))
    jpeg = lambda ln: b'\xff\xd8' + bytes(ln - 4) + b'\xff\xd9'
    blob = (b'II*\x00' + u32(8) + ifd0 + sub_arr
            + mk_ifd(j1_off, 2048) + mk_ifd(j2_off, 6144) + mk_ifd(j3_off, 4096)
            + bytes(4) + jpeg(2048) + jpeg(6144) + jpeg(4096))
    path = tmp_path / 'multi.nef'
    path.write_bytes(blob)
    assert containers.tiff_raw_jpeg_ranges(str(path)) == (
        (j2_off, 6144), (j3_off, 4096), (j1_off, 2048),
    )


def test_raw_proxy_xtrans_luma_site_skips_postprocess(tmp_path):
    import rawpy
    from core import raw_proxy
    from tests.test_raw_pipeline_perf import _XTRANS, _make_textured_rgb_u16, _spy_rawpy_factory, _write_cfa_dng

    rgb_x = _make_textured_rgb_u16(192, 240, seed=13)
    cfa_x = np.empty((192, 240), dtype=np.uint16)
    for r in range(6):
        for c in range(6):
            ch = int(_XTRANS[r, c])
            cfa_x[r::6, c::6] = np.clip(rgb_x[r::6, c::6, ch].astype(np.int32) + 64, 0, 16383).astype(np.uint16)
    frame = source_frames.scan_source(
        str(_write_cfa_dng(tmp_path / "xtrans.dng", cfa_x, pattern=_XTRANS)), linear=False)[0]
    seen: list = []
    with mock.patch.object(rawpy, "RawPy", _spy_rawpy_factory(seen)):
        luma = raw_proxy.decode_raw_luma_proxy(frame, 120, dtype=np.uint8)
    assert luma is not None and luma.shape == (96, 120) and luma.dtype == np.uint8
    assert seen == []


def test_raw_proxy_bayer_rgb_site_skips_postprocess(tmp_path):
    import rawpy
    from core import raw_proxy
    from tests.test_raw_pipeline_perf import _make_textured_rgb_u16, _mosaic_rggb, _spy_rawpy_factory, _write_cfa_dng

    frame = source_frames.scan_source(
        str(_write_cfa_dng(tmp_path / "bayer.dng", _mosaic_rggb(_make_textured_rgb_u16(256, 384, seed=7)))),
        linear=False)[0]
    seen: list = []
    with mock.patch.object(rawpy, "RawPy", _spy_rawpy_factory(seen)):
        proxy = raw_proxy.decode_raw_rgb_proxy(frame, 192, dtype=np.uint8)
    assert proxy is not None and proxy.shape[:2] == (128, 192) and proxy.shape[2] == 3 and proxy.dtype == np.uint8
    assert seen == []


def test_raw_proxy_honors_per_frame_develop_override(tmp_path, monkeypatch):
    from core import raw_proxy
    from core.raw_develop import RawDevelopSettings

    rgb = np.random.default_rng(5).integers(200, 15000, size=(128, 160, 3)).astype(np.uint16)
    _write_bayer_dng(tmp_path / "override.dng", rgb)
    frame = source_frames.scan_source(str(tmp_path / "override.dng"), linear=False)[0]
    monkeypatch.setattr("core.raw_develop.load_raw_develop_settings", lambda: RawDevelopSettings())
    baseline = raw_proxy.decode_raw_luma_proxy(frame, 64, dtype=np.uint8)
    monkeypatch.setattr("core.raw_develop.load_raw_develop_settings", lambda: pytest.fail("frame override must win"))
    developed = raw_proxy.decode_raw_luma_proxy(
        replace(frame, _raw_develop_override=RawDevelopSettings(exposure_ev=2.0)), 64, dtype=np.uint8)
    assert baseline is not None and developed is not None
    assert not np.array_equal(baseline, developed)
