"""OpenFocus B settles out-of-focus areas on the photo that shows them best."""
import threading

import cv2
import numpy as np
import pytest

from fusion_methods import _openfocus_background as background
from fusion_methods.openfocus_depth import depth_map

COUNT, HEIGHT, WIDTH = 6, 480, 640
STEP = 65535 // (COUNT - 1)
SUBJECT = np.s_[150:330, 60:240]
LINE = np.s_[60:420, 498:502]
BACKDROP = np.s_[60:420, 320:400]     # clear of the margin kept around focused detail


@pytest.fixture(scope='module')
def stack():
    """Sharp subject in photo 1, a thin line in photo 2, and a backdrop clearest in the last photo."""
    rng = np.random.default_rng(7)
    blobs = rng.normal(size=(HEIGHT, WIDTH)).astype(np.float32)
    texture = rng.uniform(-45, 45, (HEIGHT, WIDTH)).astype(np.float32)
    frames = []
    for index in range(COUNT):
        backdrop = cv2.GaussianBlur(blobs, (0, 0), 7 + 2.5 * (COUNT - 1 - index))
        image = 90 + backdrop * 160
        subject = np.zeros((HEIGHT, WIDTH), np.float32)
        subject[SUBJECT] = 60 + texture[SUBJECT]
        line = np.zeros((HEIGHT, WIDTH), np.float32)
        line[LINE] = 90
        for layer, focus in ((subject, 1), (line, 2)):
            image += cv2.GaussianBlur(layer, (0, 0), 2.5 * abs(index - focus)) if index != focus else layer
        image += rng.normal(0, 1.5, image.shape)
        frames.append(np.repeat(np.clip(np.rint(image), 0, 255).astype(np.uint8)[..., None], 3, axis=2))
    return frames


def _codes(frames, **kwargs):
    options = dict(thread_count=2, return_codes=True, half_resolution=True, preserve_detail=True, feather=3, use_gpu=False)
    return np.asarray(depth_map(frames, None, 17, 6, None, **{**options, **kwargs}))


def test_backdrop_moves_to_its_clearest_photo_and_focused_detail_stays(stack):
    before, after = _codes(stack), _codes(stack, _background=True)
    clearest = COUNT - 1
    off = lambda codes: np.abs(codes[BACKDROP] / STEP - clearest)  # noqa: E731
    assert np.mean(off(before) > .5) > .3, 'the scene must show the scattered picks being fixed'
    assert np.mean(off(after) > .5) < .05
    inner = np.s_[170:310, 80:220]
    np.testing.assert_array_equal(after[inner], before[inner])
    core = np.s_[90:390, 499:501]
    np.testing.assert_allclose(after[core] / STEP, before[core] / STEP, atol=.05)
    assert after.max() <= STEP * (COUNT - 1)


def test_result_does_not_depend_on_threads_or_the_native_module(stack, monkeypatch):
    expected = _codes(stack, _background=True)
    np.testing.assert_array_equal(_codes(stack, _background=True, thread_count=1), expected)
    from core import _native
    monkeypatch.setattr(_native, 'load_native', lambda: None)
    # Streaming C++17 float32 Gaussian blur vs OpenCV IPP can round by at most 1/65535 code.
    np.testing.assert_allclose(_codes(stack, _background=True), expected, rtol=0, atol=1)


@pytest.mark.parametrize('half', [True, False])
def test_gpu_matches_cpu(stack, half):
    from fusion_methods._openfocus_gpu import GpuError, Merge
    try:
        gpu = Merge(WIDTH, 1)
    except GpuError:
        pytest.skip('no OpenCL GPU')
    seen = []
    size = dict(half_resolution=half, preserve_detail=half)
    codes = _codes(stack, _background=True, use_gpu=True, _gpu=gpu, device_callback=seen.append, **size)
    if seen == ['CPU']:
        pytest.skip('GPU depth did not fit')
    np.testing.assert_array_equal(codes, _codes(stack, _background=True, **size))
    assert gpu.background is None


def test_gpu_failure_starts_over_on_the_cpu(stack):
    from fusion_methods._openfocus_gpu import GpuError

    class Broken:
        failed = used = False
        background = None

        def full_depth(self, *_args, **_kwargs):
            self.background.begin()
            self.background.measure(0, np.full((HEIGHT // 2, WIDTH // 2), 9000, np.uint16))
            raise GpuError('lost')

    gpu = Broken()
    np.testing.assert_array_equal(_codes(stack, _background=True, use_gpu=True, _gpu=gpu), _codes(stack, _background=True))
    assert gpu.failed and gpu.background is None


def _linear_metadata():
    from utils.linear_dng import LinearDNGMetadata
    return LinearDNGMetadata(color_matrix=((0.9, -0.2, -0.1), (-0.4, 1.2, 0.2), (0., 0.2, 0.6)),
                             as_shot_neutral=(0.5, 1., 0.7))


@pytest.fixture(scope='module')
def linear_photos():
    """A dark subject that is sharp in photo 1, in front of a blurry backdrop that is clearest in the last photo."""
    rng = np.random.default_rng(3)
    blobs = rng.normal(size=(HEIGHT, WIDTH)).astype(np.float32)
    texture = cv2.GaussianBlur(rng.normal(size=(HEIGHT, WIDTH)).astype(np.float32), (0, 0), 1.2)
    detail = np.zeros((HEIGHT, WIDTH), np.float32)
    detail[SUBJECT] = 2.5 * texture[SUBJECT] / texture.std()
    photos = []
    for index in range(COUNT):
        backdrop = 160 * cv2.GaussianBlur(blobs, (0, 0), 7 + 2.5 * (COUNT - 1 - index))
        shown = 18 + backdrop + cv2.GaussianBlur(detail, (0, 0), .1 + 2.5 * abs(index - 1)) + rng.normal(0, .3, detail.shape)
        share = np.clip(shown, 0, 255) / 255
        light = np.where(share <= .04045, share / 12.92, ((share + .055) / 1.055) ** 2.4)
        photos.append(np.rint(light[..., None] * np.array([.7, .5, 1.]) * 65535).astype(np.uint16))
    return photos


def _from_files(photos, metadata):
    """The photos as a render hands them over, with their calibration in the file they come from."""
    from types import SimpleNamespace
    from core.source_frames import PreparedFrame
    return [PreparedFrame(photo, None, photo.shape, photo.dtype, original=SimpleNamespace(linear_metadata=metadata))
            for photo in photos]


def test_dark_detail_in_camera_linear_photos_is_kept(linear_photos):
    """Dark places have small values there, so sharp detail once passed for noise and gave way to the background's photo."""
    from utils._linear_tones import linear_stack
    inner = np.s_[170:310, 80:220]
    plain = _codes(linear_photos)[inner] / STEP
    assert np.abs(plain - 1).mean() < .3, 'the scene must show the subject in its own photo'

    def moved(photos):
        return (np.abs(_codes(photos, _background=True)[inner] / STEP - plain) > .5).mean()

    assert moved(linear_photos) > .2, 'the scene must lose detail when the linear values are judged'
    assert moved(_from_files(linear_photos, _linear_metadata())) < .02
    with linear_stack(_linear_metadata()):      # previews, depth maps and stacked outputs have no files
        assert moved(linear_photos) < .02
    assert moved(linear_photos) > .2, 'the calibration must not outlast its render'


def test_bright_colored_detail_in_camera_linear_photos_is_kept():
    """White balance once made every bright gray value white, so detail in a bright petal passed for a blurry area."""
    photos = [np.full((HEIGHT, WIDTH, 3), (52000, 52000, 55000), np.uint16) for _ in range(COUNT)]
    photos[4][..., 1] = np.rint(52000 + 5500 * np.sin(np.arange(WIDTH) * 2 * np.pi / 12))
    codes = _codes(_from_files(photos, _linear_metadata()), _background=True)
    assert np.abs(codes[100:-100, 100:-100] / STEP - 4).max() < .1


def test_small_photos_of_a_camera_linear_stack_are_already_developed(stack):
    from utils._linear_tones import linear_stack
    expected = _codes(stack, _background=True)
    with linear_stack(_linear_metadata()):
        np.testing.assert_array_equal(_codes(stack, _background=True), expected)


@pytest.mark.parametrize('count, shape', [(2, (480, 640)), (6, (160, 128))])
def test_stacks_too_small_to_judge_are_unchanged(stack, count, shape):
    frames = [frame[:shape[0], :shape[1]] for frame in stack[:count]]
    np.testing.assert_array_equal(_codes(frames, _background=True), _codes(frames))


def test_openfocus_b_uses_it_for_render_depth_map_and_tiles(stack, monkeypatch):
    from core.algorithm_adapters import depth_openfocus_b, depth_openfocus_c
    from core.algorithms import resolve_fusion_parameters
    from core.multi_focus_fusion import MultiFocusFusion
    applied = []
    original = background.BackgroundPick.apply
    monkeypatch.setattr(background.BackgroundPick, 'apply',
                        lambda self, *args, **kwargs: applied.append(self.count) or original(self, *args, **kwargs))
    depth_openfocus_b(stack, **resolve_fusion_parameters('openfocus_b', {}), thread_count=2, use_gpu=False)
    assert applied == [COUNT]
    MultiFocusFusion('openfocus_b', use_gpu=False, tile_enabled=False).fuse(stack)
    assert applied == [COUNT] * 2
    MultiFocusFusion('openfocus_b', use_gpu=False)._compute_tiled_b_depth(
        stack, None, HEIGHT, WIDTH, 3, False, None, False, None, 2, None, {})
    assert applied == [COUNT] * 3
    MultiFocusFusion('openfocus_c', use_gpu=False, tile_enabled=False).fuse(stack)
    depth_openfocus_c(stack, **resolve_fusion_parameters('openfocus_c', {}), thread_count=2, use_gpu=False)
    assert applied == [COUNT] * 3


class _Queue:
    """Stands in for OpenCL: a copy that finishes when released."""

    def __init__(self, plane, gate=None):
        self.plane, self.gate = plane, gate

    def enqueue_copy(self, _queue, host, _buffer, is_blocking):
        assert is_blocking is False
        plane, gate = self.plane, self.gate

        class Event:
            def wait(self):
                if gate is not None:
                    gate.wait(5)
                host[...] = plane
        return Event()

    def flush(self):
        pass


def test_read_back_planes_are_measured_and_failures_surface():
    plane = np.random.default_rng(1).integers(0, 65535, (240, 320), dtype=np.uint16)
    direct, copied = (background.BackgroundPick.for_stack(3, plane.shape) for _ in range(2))
    direct.begin()
    direct.measure(0, plane)
    copied.read(_Queue(plane), _Queue(plane), None, 0)
    copied.settle()
    np.testing.assert_array_equal(copied._fine[0], direct._fine[0])
    np.testing.assert_array_equal(copied._medium[0], direct._medium[0])

    copied.read(_Queue(plane), _Queue(plane), None, 9)
    with pytest.raises(IndexError):
        copied.settle()
    assert copied._pool is None and not copied._pending


def test_close_waits_for_planes_in_flight():
    plane, gate = np.zeros((240, 320), np.uint16), threading.Event()
    pick = background.BackgroundPick.for_stack(3, plane.shape)
    pick.read(_Queue(plane, gate), _Queue(plane, gate), None, 0)
    threading.Timer(.05, gate.set).start()
    pick.close()
    assert gate.is_set() and pick._pool is None
    pick.close()


def test_close_waits_for_copies_whose_measuring_never_started(monkeypatch):
    """The GPU writes into those planes until their copy has finished."""
    monkeypatch.setattr(background.BackgroundPick, '_reader_count', staticmethod(lambda: 1))
    plane, gate = np.full((240, 320), 7, np.uint16), threading.Event()
    pick = background.BackgroundPick.for_stack(3, plane.shape)
    for index in range(3):
        pick.read(_Queue(plane, gate), _Queue(plane, gate), None, index)
    planes = [host for _future, _event, host in pick._pending]
    threading.Timer(.05, gate.set).start()
    pick.close()
    assert len(planes) == 3 and all((host == 7).all() for host in planes)


def test_cancel_stops_waiting_for_planes():
    class Stop(Exception):
        pass

    def cancel():
        raise Stop
    plane = np.zeros((240, 320), np.uint16)
    pick = background.BackgroundPick.for_stack(3, plane.shape)
    pick.read(_Queue(plane), _Queue(plane), None, 0)
    with pytest.raises(Stop):
        pick.settle(cancel)
    assert pick._pool is None and not pick._pending


@pytest.mark.parametrize('shape, measured', [((96, 34000), False), ((96, 1296), True), ((400, 5184), True)])
def test_long_strips_need_enough_of_the_short_side(shape, measured):
    pick = background.BackgroundPick.for_stack(3, shape)
    assert (pick is not None) == measured
    if measured:
        pick.begin()
        pick.measure(0, np.zeros(shape, np.uint16))


def test_float_photos_with_nan_do_not_stop_a_render(stack):
    frames = [frame.astype(np.float32) for frame in stack]
    frames[2][100:110, 100:110] = np.nan
    codes = _codes(frames, _background=True, half_resolution=False, preserve_detail=False)
    assert codes.max() <= STEP * (COUNT - 1)


def test_cancel_stops_the_correction(stack):
    from core.registration import RegistrationCancelled
    pick = background.BackgroundPick.for_stack(COUNT, (HEIGHT // 2, WIDTH // 2))
    pick.begin()
    for index, frame in enumerate(stack):
        pick.measure(index, cv2.resize(frame[..., 0], (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA) * np.uint16(257))

    def cancel():
        raise RegistrationCancelled()
    with pytest.raises(RegistrationCancelled):
        pick.apply(np.zeros((HEIGHT, WIDTH), np.uint16), STEP, cancel)


def test_live_preview_settles_the_backdrop_too(stack):
    from core.live_preview import LivePreviewRequest, LivePreviewSession
    with LivePreviewSession(stack, size='medium', align_method='none') as session:
        height, width = session.proxy_shape[:2]
        rows, columns = (slice(part.start * size // full, part.stop * size // full)
                         for part, size, full in zip(BACKDROP, (height, width), (HEIGHT, WIDTH)))
        clearest = cv2.resize(stack[-1], (width, height), interpolation=cv2.INTER_AREA)[rows, columns].astype(np.float32)

        def gap(**options):
            request = LivePreviewRequest(method='openfocus_b', radius=8, smoothing=4., feather=3, **options)
            image = session.render(request).image_bgr.astype(np.float32)
            if image.shape[0] != height:
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            return float(np.abs(cv2.GaussianBlur(image[rows, columns] - clearest, (0, 0), 2)).mean())

        settled, draft = gap(), gap(draft=True)
        assert session._b_background.arrays
        session._b_background = None
        assert settled < .5 * gap() and draft < .75 * gap(draft=True)


def test_preview_lengths_follow_the_full_size_render():
    small = background.BackgroundPick.for_preview(COUNT, (270, 360), (3888, 5184))
    assert small._scale == pytest.approx(360 / 1296, rel=.01)
    assert background.BackgroundPick.for_preview(COUNT, (240, 320), (480, 640))._scale == 1.


def test_memory_is_bounded_and_counted():
    from core.algorithm_adapters import openfocus_b_resources
    pick = background.BackgroundPick.for_stack(131, (1944, 2592))
    assert pick.nbytes < 60 * 1024 ** 2
    # Past the shared RAM cap the grids spill to disk.
    from constants import FRAME_RAM_BUDGET_BYTES
    fixed = [openfocus_b_resources(3888, 5184, {}, count)[0] for count in (2, 131, 100_000)]
    assert fixed[1] - fixed[0] == pick.nbytes and fixed[2] - fixed[0] == FRAME_RAM_BUDGET_BYTES


def _island(radius, fine_there, *, dip_to=4., sharp_at=4, sharp_radius=None, others=1., beyond=1., grids=None):
    """A grid scene whose current depth holds one enclosed dip from photo 14.

    Photo ``sharp_at`` holds the finest detail inside it, photo 14 holds ``beyond`` there and
    all the rest hold ``others``.
    """
    pick = background.BackgroundPick.for_stack(20, (972, 1296))
    pick.begin()
    rows, columns = np.ogrid[:pick.grid_shape[0], :pick.grid_shape[1]]
    dip = np.hypot(rows - 120, columns - 160) < radius
    pick._fine[:], pick._medium[:] = 257., 257.
    pick._medium[14] = 5 * 257.
    pick._fine[:, dip] = others * 257.
    pick._fine[14][dip] = beyond * 257.
    pick._fine[sharp_at][np.hypot(rows - 120, columns - 160) < (sharp_radius or radius)] = fine_there * 257.
    current = np.where(dip, dip_to, 14.).astype(np.float32)
    if grids is not None:
        grids.append(pick)
    weight, target = pick.decide(current)
    pick.close()
    return dip, current + weight * (target - current)


def test_noisy_island_beside_detail_is_filled_whole(monkeypatch):
    dip, settled = _island(6, 1.6)
    assert np.abs(settled - 14).max() < .5
    monkeypatch.setattr(background, '_ISLAND_AREA', 0.)
    dip, untouched = _island(6, 1.6)
    assert np.abs(untouched[dip] - 14).max() > 5, 'the scene must need the island rule'


@pytest.mark.parametrize('radius, fine_there', [(6, 5.), (40, 1.6)], ids=['focused', 'large'])
def test_real_surfaces_are_not_taken_for_islands(radius, fine_there):
    dip, settled = _island(radius, fine_there)
    core = cv2.erode(dip.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert np.abs(settled[core] - 4).max() < .5


def test_grain_does_not_keep_a_large_blurry_shape_from_its_photo(monkeypatch):
    """Photo 14 shows the shape best by far; another one only has a little more grain."""
    scene, grids = dict(radius=40, fine_there=1.3, beyond=.88), []
    dip, settled = _island(**scene, grids=grids)
    core = cv2.erode(dip.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    assert np.abs(settled[core] - 14).max() < .5
    region = grids[0]._gather(0, 20, lambda: None)[0]
    assert region[core].min() > .98, 'the grain must not count as focus anywhere'
    monkeypatch.setattr(background, '_SURFACE_NOISE', (.1, .2))
    dip, untouched = _island(**scene)
    assert np.abs(untouched[core] - 14).max() > 5, 'the scene must need the rule'


@pytest.mark.parametrize('scene', [
    dict(radius=4, fine_there=5., dip_to=9., sharp_radius=1.5),      # a droplet: its cells average the depth around it
    dict(radius=8, fine_there=5., dip_to=12., sharp_at=13),          # sharp only next to the depth of the rim
    dict(radius=4, fine_there=3.2, others=2., beyond=1.2, sharp_radius=1.5),  # a thin hair over a busy surface
], ids=['droplet', 'close-to-rim', 'hair'])
def test_small_sharp_details_keep_their_photo(scene, monkeypatch):
    dip, settled = _island(**scene)
    monkeypatch.setattr(background, '_ISLAND_AREA', 0.)
    np.testing.assert_array_equal(settled, _island(**scene)[1])
    monkeypatch.undo()
    noise = 1.6 if scene.get('others', 1.) == 1 else 2.4
    noisy = _island(**scene | dict(fine_there=noise, sharp_radius=None))[1]
    assert np.abs(noisy[dip] - 14).max() < .5, 'with noise in place of detail the same dip is filled'


def test_areas_that_share_a_rim_are_both_filled_to_it():
    """The ridge between them is the lowest point of both rims, and only one of them once saw it."""
    pick = background.BackgroundPick.for_stack(20, (972, 1296))
    pick.begin()
    pick._fine[:], pick._medium[:] = 257., 257.
    pick._medium[13:16] = 5 * 257.
    current = np.full(pick.grid_shape, 15., np.float32)
    first, second = np.s_[100:106, 100:106], np.s_[100:106, 107:113]
    current[first] = current[second] = 4.
    current[100:106, 106] = 13.6
    region = np.zeros(pick.grid_shape, np.float32)
    top = np.full(pick.grid_shape, 257. ** 2, np.float32)
    weight, target = pick._fill_islands(current, region, current.copy(), top, np.ones_like(top), 0, 20, lambda: None)
    shown = current + weight * (target - current)
    left, right = shown[102:104, 102:104].mean(), shown[102:104, 109:111].mean()
    assert min(left, right) > 13, 'the scene must fill both'
    assert abs(left - right) < .05


def test_close_dips_fills_small_dips_to_their_rim_only():
    depth = np.full((40, 60), 9., np.float32)
    depth[10:14, 10:14], depth[20:38, 20:58], depth[24:27, 30:33] = 2., 5., 1.
    closed = background._close_dips(depth, 12, 50)
    expected = np.full_like(depth, 9.)
    expected[20:38, 20:58] = 5.
    assert np.abs(closed - expected).max() <= 1


def _background_native_or_skip():
    import pytest
    try:
        import core._native as native_module
        native = native_module.load_native()
    except Exception:
        pytest.skip('native extension unavailable')
    if (native is None
            or not hasattr(native, 'of_b_bg_measure_plane')
            or not hasattr(native, 'of_b_bg_apply_codes_u16')):
        pytest.skip('background native kernels unavailable')
    return native_module, native


def test_background_native_measure_matches_fallback(monkeypatch):
    native_module, native = _background_native_or_skip()
    rng = np.random.default_rng(17)
    for mode in ('uint16', 'float32', 'look'):
        native_pick = background.BackgroundPick.for_stack(20, (972, 1296))
        fallback_pick = background.BackgroundPick.for_stack(20, (972, 1296))
        native_pick.begin()
        fallback_pick.begin()
        if mode == 'look':
            lut = rng.uniform(0, 65535, 65536).astype(np.float32)
            native_pick.look = lut
            fallback_pick.look = lut
            plane = rng.integers(0, 65536, native_pick.plane_shape, dtype=np.uint32).astype(np.uint16)
        elif mode == 'uint16':
            plane = rng.integers(0, 65536, native_pick.plane_shape, dtype=np.uint32).astype(np.uint16)
        else:
            plane = rng.uniform(-500, 66000, native_pick.plane_shape).astype(np.float32)
        monkeypatch.setattr(native_module, 'load_native', lambda: native)
        native_pick.measure(0, plane)
        monkeypatch.setattr(native_module, 'load_native', lambda: None)
        fallback_pick.measure(0, plane)
        np.testing.assert_allclose(native_pick._fine[0], fallback_pick._fine[0], rtol=1e-3, atol=0.5)
        np.testing.assert_allclose(native_pick._medium[0], fallback_pick._medium[0], rtol=1e-3, atol=0.5)
        delta = np.abs(native_pick._gray[0].astype(np.int32) - fallback_pick._gray[0].astype(np.int32))
        assert delta.max() <= 1


def test_background_native_apply_matches_fallback(monkeypatch):
    native_module, native = _background_native_or_skip()
    rng = np.random.default_rng(23)
    count = 20
    step = 1.0
    native_pick = background.BackgroundPick.for_stack(count, (972, 1296))
    fallback_pick = background.BackgroundPick.for_stack(count, (972, 1296))
    native_pick.begin()
    fallback_pick.begin()
    weight = rng.uniform(0, 1, native_pick.grid_shape).astype(np.float32)
    target = rng.uniform(0, count - 1, native_pick.grid_shape).astype(np.float32)
    for pick in (native_pick, fallback_pick):
        pick.decide = lambda current, cancel=None: (weight, target)
    codes = rng.integers(0, count, native_pick.plane_shape, dtype=np.uint32).astype(np.uint16)
    monkeypatch.setattr(native_module, 'load_native', lambda: native)
    native_out = native_pick.apply(codes.copy(), step, lambda: None)
    monkeypatch.setattr(native_module, 'load_native', lambda: None)
    fallback_out = fallback_pick.apply(codes.copy(), step, lambda: None)
    assert native_out.dtype == np.uint16
    delta = np.abs(native_out.astype(np.int32) - fallback_out.astype(np.int32))
    assert delta.max() <= 1


def test_background_native_close_dips_and_median_match_fallback(monkeypatch):
    native_module, native = _background_native_or_skip()
    rng = np.random.default_rng(31)
    depth = rng.uniform(0.0, 29.0, (120, 160)).astype(np.float32)
    depth[20:26, 20:26] = 1.2
    depth[50:70, 50:90] = 3.7
    monkeypatch.setattr(native_module, 'load_native', lambda: native)
    nat_dips = background._close_dips(depth, 30, 80)
    monkeypatch.setattr(native_module, 'load_native', lambda: None)
    py_dips = background._close_dips(depth, 30, 80)
    np.testing.assert_array_equal(nat_dips, py_dips)

    pick = background.BackgroundPick.for_stack(25, (240, 320))
    pick.begin()
    pick._fine[...] = rng.uniform(0.0, 500.0, (25, *pick.grid_shape)).astype(np.float16)
    monkeypatch.setattr(native_module, 'load_native', lambda: native)
    nat_med = pick._median(pick._fine, 2, 23, lambda: None)
    monkeypatch.setattr(native_module, 'load_native', lambda: None)
    py_med = pick._median(pick._fine, 2, 23, lambda: None)
    np.testing.assert_array_equal(nat_med, py_med)
