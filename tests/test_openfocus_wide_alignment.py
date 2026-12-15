"""Wide detector, plan reuse, cache integrity and deferred regressions."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from core import openfocus_alignment as alignment
from core.registration import ImageRegistration, RegistrationCancelled, alignment_report, apply_alignment_plan
from utils import align_cache


def _image(size=96, dtype=np.uint16):
    rng = np.random.default_rng(4182)
    return rng.integers(0, 65536, (size, size), dtype=np.uint16).astype(dtype)


def _common_crop(plan):
    bounds = [t.valid_bounds for t in plan.transforms]
    return (max(b[0] for b in bounds), max(b[1] for b in bounds),
            min(b[2] for b in bounds), min(b[3] for b in bounds))


def _transform(image, f8):
    source = alignment.SourceFingerprint(image.shape, image.dtype.str,
        hashlib.sha256(image.tobytes()).hexdigest())
    return alignment.AlignmentTransform(0, tuple(f8), tuple(f8), source, 0)


def _scalar_sample(image, u, v):
    h, w = image.shape
    u, v = np.float32(u), np.float32(v)
    invalid = u < 0 or u >= w or v < 0 or v >= h
    if u >= np.float32(w - 1):
        u = np.float32(w) - np.float32(1.0010000467300415)
    if v >= np.float32(h - 1):
        v = np.float32(h) - np.float32(1.0010000467300415)
    u, v = max(u, np.float32(0)), max(v, np.float32(0))
    x, y = int(u), int(v)
    fx = int(np.float32(u - np.float32(x)) * np.float32(256))
    fy = int(np.float32(v - np.float32(y)) * np.float32(256))
    a, b = int(image[y, x]), int(image[y, min(x + 1, w - 1)])
    c, d = int(image[min(y + 1, h - 1), x]), int(image[min(y + 1, h - 1), min(x + 1, w - 1)])
    value = (((a * (256 - fx) + b * fx) * (256 - fy)
              + (c * (256 - fx) + d * fx) * fy) >> 16)
    return 0 if invalid else value


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [None, 1, 3, 4])
def test_wide_identity_is_borrowed_and_serializable(dtype, channels):
    image = _image(17, dtype)
    if channels:
        image = np.repeat(image[:, :, None], channels, axis=2)
        if channels == 4:
            image[:, :, 3] = np.iinfo(dtype).max
    plan = alignment.estimate_alignment_plan([image, image.copy()])
    restored = alignment.AlignmentPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert restored == plan
    assert restored.processing_order == (0, 1)
    for transform in restored.transforms:
        assert transform.is_identity
        assert alignment.apply_alignment(image, transform) is image
        assert alignment.alignment_valid_mask(transform).all()
    with pytest.raises(FrozenInstanceError):
        restored.transforms[1].f8 = (0,) * 8


def test_old_double_accumulation_plan_is_rejected():
    image = _image(17)
    payload = alignment.estimate_alignment_plan([image, image.copy()]).to_dict()
    payload['version'] = 1
    with pytest.raises(ValueError, match='version'):
        alignment.AlignmentPlan.from_dict(payload)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('f8', [
    (0, 0, 6, 4, 0, 1, 1, 1),
    (0, 0, -6, -4, 0, 1, 1, 1),
    (0, 0, 1.25, -.5, -6, 1, 1, 1),
    (0, 0, 2.75, 1.5, 0, 1 / 1.06, 1 / 1.06, 1),
])
def test_similarity_warp_and_mask_match_independent_scalar_sampler(dtype, f8):
    plane = _image(19, dtype)
    image = np.stack([plane, np.flipud(plane), np.fliplr(plane)], axis=2)
    transform = _transform(image, f8)
    expected = np.zeros_like(image)
    valid = np.zeros(image.shape[:2], bool)
    # Scalar float32 arithmetic, independently spelling out ctor/map order.
    tx, ty, cx, cy, rot, mx, my, _ = (np.float32(v) for v in f8)
    angle = np.float32(-rot) * np.float32(np.pi) / np.float32(180)
    sine, cosine = np.float32(np.sin(angle)), np.float32(np.cos(angle))
    for y in range(19):
        for x in range(19):
            dx, dy = np.float32(x) - cx, np.float32(y) - cy
            u = np.float32(np.float32(dx * (cosine / mx)) + np.float32(dy * (sine / my))) + tx
            v = np.float32(np.float32(dy * (cosine / my)) - np.float32(dx * (sine / mx))) + ty
            valid[y, x] = 0 <= u < 19 and 0 <= v < 19
            for channel in range(3):
                expected[y, x, channel] = _scalar_sample(image[:, :, channel], u, v)
    before = image.copy()
    np.testing.assert_array_equal(alignment.apply_alignment(image, transform), expected)
    np.testing.assert_array_equal(alignment.alignment_valid_mask(transform), valid)
    np.testing.assert_array_equal(image, before)
    left, top, right, bottom = transform.valid_bounds
    assert valid[top:bottom, left:right].all()


def test_wide_fast_reduction_replicates_odd_edges():
    image = np.arange(35, dtype=np.uint16).reshape(5, 7) * 1817
    padded = np.pad(image.astype(np.uint32), ((0, 1), (0, 1)), mode='edge')
    expected = (padded[::2, ::2] + padded[1::2, ::2]
                + padded[::2, 1::2] + padded[1::2, 1::2] + 2) >> 2
    np.testing.assert_array_equal(alignment.fast_downsize(image), expected)


def test_default_chain_preserves_aligned_reference_and_cumulative_slots():
    base = _image(160)
    shifts = (0, 6, 12)
    images = [np.roll(base, shift, axis=1) for shift in shifts]
    plan = alignment.estimate_alignment_plan(images, max_shift_ratio=.2,
                                             magnification=0)
    offsets = [transform.f8[0] - transform.f8[2] for transform in plan.transforms]
    np.testing.assert_allclose(offsets, shifts, atol=.6, rtol=0)


@pytest.mark.parametrize('angle,scale,rotation,magnification', [
    (0., 1.025, 0., 5.),
    (2., 1., 4., 0.),
])
def test_zero_shift_allows_centered_rotation_and_magnification(angle, scale, rotation, magnification):
    rng = np.random.default_rng(442)
    base = cv2.GaussianBlur(rng.integers(0, 256, (256, 256), dtype=np.uint8), (0, 0), 1.2)
    center = (127.5, 127.5)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    moved = cv2.warpAffine(base, matrix, (256, 256), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    plan = alignment.estimate_alignment_plan([base, moved], max_shift_ratio=0,
                                              rotation=rotation, magnification=magnification)
    transform = plan.transforms[1]
    np.testing.assert_allclose(transform.inverse_matrix @ [*center, 1], [*center, 1], atol=1e-4)
    aligned = alignment.apply_alignment(moved, transform)
    target = base[16:-16, 16:-16].astype(np.float32)
    before = np.abs(target - moved[16:-16, 16:-16]).mean()
    after = np.abs(target - aligned[16:-16, 16:-16]).mean()
    assert after < before * .3


def test_zero_shift_rotation_and_magnification_disable_alignment():
    base = _image(160)
    moved = np.roll(base, 6, axis=1)
    plan = alignment.estimate_alignment_plan([base, moved], max_shift_ratio=0,
                                              rotation=0, magnification=0)
    assert plan.transforms[1].is_identity
    assert alignment.apply_alignment(moved, plan.transforms[1]) is moved


@pytest.mark.parametrize('dtype,value', [(np.uint16, 1000), (np.uint8, 200)])
@pytest.mark.parametrize('kind', ['uniform', 'cross-row', 'block', 'gray-texture', 'rgb'])
def test_alignment_gray16_preserves_conversion_and_detects_nonuniform_band(monkeypatch, dtype, value, kind):
    planes = []
    original_alloc = alignment._alloc_alignment_plane

    def track_planes(shape, dt, *, spillable=False):
        out = original_alloc(shape, dt, spillable=spillable)
        planes.append(out.nbytes)
        return out

    monkeypatch.setattr(alignment, '_alloc_alignment_plane', track_planes)
    image = np.full((300, 384), value, dtype)
    if kind == 'cross-row':
        image[128, 7] = value + 1
    elif kind == 'block':
        image[200:202, 11:13] = value + 1
    elif kind == 'gray-texture':
        image[::3, ::5] = value + 1
    elif kind == 'rgb':
        image = np.repeat(image[:, :, None], 3, axis=2)
        image[128, 7] = value + 1
    expected = alignment._gray16(image, None)
    planes.clear()
    gray, uniform = alignment._gray16_uniform(image, None)
    assert gray.dtype == np.uint16 and gray.flags.c_contiguous
    assert np.array_equal(gray, expected)
    assert uniform == (int(expected.min()) == int(expected.max()))
    assert planes == [expected.nbytes]


@pytest.mark.parametrize('reference', [1, 3])
@pytest.mark.parametrize('policy', ['fail', 'continue'])
def test_uniform_frame_between_textured_frames_never_supplies_motion(reference, policy):
    """A flat frame keeps its identity slot; the textured frames chain across it."""
    from core.registration import apply_alignment_plan
    base = _image(96)
    texture_a = cv2.GaussianBlur(base, (0, 0), .7)
    texture_b = np.roll(texture_a, (5, 3), axis=(0, 1))
    plain = np.full_like(texture_a, 1000, np.uint16)
    images = [texture_a, plain, texture_b]
    plan = alignment.estimate_alignment_plan(
        images, max_shift_ratio=.08, magnification=0, reference_frame=reference,
        failure_policy=policy)
    aligned = apply_alignment_plan(images, plan, defer_warps=False)
    ref, far = reference - 1, 2 if reference == 1 else 0
    assert [t.reference_index for t in plan.transforms] == [ref, ref, ref]
    assert plan.transforms[ref].is_identity and plan.transforms[1].is_identity
    assert plan.transforms[1].rounds == 0 and not any(t.failure for t in plan.transforms)
    assert plan.transforms[far].rounds > 0 and not plan.transforms[far].is_identity
    left, top, right, bottom = _common_crop(plan)
    assert np.array_equal(aligned[ref], images[ref][top:bottom, left:right])
    assert np.array_equal(aligned[1], images[1][top:bottom, left:right])
    assert aligned[far].shape == (bottom - top, right - left)


@pytest.mark.parametrize('reference', [1, 3])
def test_uniform_first_textured_reference_keeps_later_chain(reference):
    """The first textured frame after a flat origin reseeds the chain."""
    from core.registration import apply_alignment_plan
    texture_a = cv2.GaussianBlur(_image(96), (0, 0), .7)
    texture_b = np.roll(texture_a, 4, axis=1)
    plain = np.full_like(texture_a, 1000, np.uint16)
    images = [plain, texture_a, texture_b] if reference == 1 else [texture_a, plain, texture_b]
    plan = alignment.estimate_alignment_plan(
        images, max_shift_ratio=.08, magnification=0, reference_frame=reference,
        failure_policy='fail')
    aligned = apply_alignment_plan(images, plan, defer_warps=False)
    if reference == 1:
        references, identities, estimated = [0, 0, 1], (0, 1), 2
    else:
        references, identities, estimated = [2, 2, 2], (1, 2), 0
    assert [t.reference_index for t in plan.transforms] == references
    for i in identities:
        assert plan.transforms[i].is_identity and plan.transforms[i].rounds == 0
    assert plan.transforms[estimated].rounds > 0 and not plan.transforms[estimated].is_identity
    left, top, right, bottom = _common_crop(plan)
    for i in identities:
        assert np.array_equal(aligned[i], images[i][top:bottom, left:right])
    assert aligned[estimated].shape == (bottom - top, right - left)


def test_uniform_reference_does_not_erase_adjacent_texture_anchor():
    """The right chain links through the left origin instead of the flat reference."""
    from core.registration import apply_alignment_plan
    texture = cv2.GaussianBlur(_image(96), (0, 0), .7)
    left_frame = np.roll(texture, 3, axis=1)
    right_frame = np.roll(left_frame, 4, axis=1)
    plain = np.full_like(texture, 1000, np.uint16)
    images = [left_frame, plain, right_frame]
    plan = alignment.estimate_alignment_plan(
        images, max_shift_ratio=.08, magnification=0, reference_frame=2,
        failure_policy='fail')
    aligned = apply_alignment_plan(images, plan, defer_warps=False)
    assert [t.reference_index for t in plan.transforms] == [1, 1, 0]
    assert plan.transforms[0].is_identity and plan.transforms[1].is_identity
    assert plan.transforms[0].rounds == 0 and plan.transforms[1].rounds == 0
    assert plan.transforms[2].rounds > 0 and not plan.transforms[2].is_identity
    left, top, right, bottom = _common_crop(plan)
    assert np.array_equal(aligned[0], images[0][top:bottom, left:right])
    assert np.array_equal(aligned[1], images[1][top:bottom, left:right])
    assert aligned[2].shape == (bottom - top, right - left)


def test_uniform_frame_does_not_crop_or_warp_a_neighbor():
    """A flat frame's neighbor chains past it instead of aligning against it."""
    from core.registration import apply_alignment_plan
    texture = cv2.GaussianBlur(_image(64), (0, 0), .7)
    plain = np.full_like(texture, 1000, np.uint16)
    moved = np.roll(texture, 3, axis=1)
    # Flat reference: the far frame links through the left origin. Textured
    # reference: the flat frame passes through to the last textured frame.
    for images, identities, estimated, references in (
            ([texture, plain, moved], (0, 1), 2, [1, 1, 0]),
            ([moved, plain, texture], (0, 1), 2, [1, 1, 0]),
            ([plain, texture, moved], (0, 1), 2, [1, 1, 1]),
            ([texture, moved, plain], (1, 2), 0, [1, 1, 1])):
        plan = alignment.estimate_alignment_plan(
            images, max_shift_ratio=.12, magnification=0, reference_frame=2,
            failure_policy='fail')
        aligned = apply_alignment_plan(images, plan, defer_warps=False)
        assert [t.reference_index for t in plan.transforms] == references
        for i in identities:
            assert plan.transforms[i].is_identity and plan.transforms[i].rounds == 0
        assert plan.transforms[estimated].rounds > 0 and not plan.transforms[estimated].is_identity
        left, top, right, bottom = _common_crop(plan)
        for i in identities:
            assert np.array_equal(aligned[i], images[i][top:bottom, left:right])
        assert aligned[estimated].shape == (bottom - top, right - left)


@pytest.mark.parametrize('count,reference,ends', [(21, 0, (20,)), (41, 20, (0, 40))])
def test_alignment_tracks_cumulative_magnification_across_stack(count, reference, ends):
    rng = np.random.default_rng(101)
    noise = rng.integers(0, 256, (56, 64), dtype=np.uint8)
    base = cv2.resize(noise, (256, 224), interpolation=cv2.INTER_CUBIC)
    base = cv2.GaussianBlur(base, (0, 0), .6)
    frames = []
    for index in range(count):
        matrix = cv2.getRotationMatrix2D((127.5, 111.5), 0, 1.0 + index * .004)
        frames.append(cv2.warpAffine(base, matrix, (256, 224),
                                     flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    engine = ImageRegistration('openfocus', parameters={
        'max_shift_ratio': .03, 'magnification': 5., 'rotation': 0.,
        'reference_frame': reference + 1, 'failure_policy': 'fail'})
    aligned = engine.process(frames, thread_count=1)
    for index in ends:
        original_error = np.abs(frames[reference].astype(np.int16) - frames[index].astype(np.int16)).mean()
        aligned_error = np.abs(aligned[reference].astype(np.int16) - aligned[index].astype(np.int16)).mean()
        assert aligned_error < original_error * .65


@pytest.mark.parametrize('policy', ['continue', 'fail'])
def test_real_estimation_failure_respects_policy_and_reports(policy, tmp_path):
    images = [np.full((1, 8), value, np.uint16) for value in (1000, 2000)]
    report = []
    token = alignment_report.set(report)
    destination = tmp_path / 'aligned'
    try:
        engine = ImageRegistration('openfocus', parameters={'failure_policy': policy})
        if policy == 'fail':
            with pytest.raises(alignment.AlignmentEstimationError, match='frame 2'):
                engine.process(images, output_path=str(destination))
            assert report[-1]['status'] == 'failed'
            assert report[-1]['frame_index'] == 1
            assert not destination.exists()
        else:
            result = engine.process(images)
            assert report[-1]['status'] == 'fallback'
            assert 'at least two pixels' in report[-1]['reason']
            np.testing.assert_array_equal(result[1], images[1])
    finally:
        alignment_report.reset(token)


def test_public_deferred_plan_never_materializes_the_stack(monkeypatch):
    from core import source_frames
    image = _image(32)
    sources = [image, image.copy()]
    monkeypatch.setattr(source_frames, 'materialize_frames',
                        lambda *a, **k: pytest.fail('Unexpected eager materialization'))
    engine = ImageRegistration('openfocus', defer_warps=True)
    result = engine.process(sources)
    assert engine.alignment_plan is not None
    for source, frame in zip(sources, result):
        assert isinstance(frame, source_frames.ProcessedFrame)
        assert frame.source is source
        assert frame.full_resolution() is source
        assert source_frames.frame_resolution_bytes(frame) >= alignment.alignment_resolution_bytes(source)
    eager = ImageRegistration('openfocus').process(sources)
    assert all(isinstance(frame, np.ndarray) for frame in eager)


@pytest.mark.parametrize('deferred', [False, True])
@pytest.mark.parametrize('grouped', [False, True])
@pytest.mark.parametrize('f8', [
    (0, 0, 6, 4, 0, 1, 1, 1),
    (0, 0, -2.25, 1.5, 5, 1.02, 1.02, 1),
])
def test_common_crop_is_applied_for_fresh_and_cached_plans(deferred, grouped, f8):
    from core.registration import grouped_crop_offsets
    from core.source_frames import resolve_frame

    image = np.full((32, 32), 12000, np.uint16)
    image[13:19, 13:19] = 0  # Real black pixels must survive the crop.
    sources = [image, image.copy()]
    identity = alignment.estimate_alignment_plan(sources)
    shifted = replace(_transform(image, f8), source_index=1)
    plan = replace(identity, transforms=(identity.transforms[0], shifted))
    cached = alignment.AlignmentPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    left, top, right, bottom = shifted.valid_bounds
    if f8[4] == 0:
        assert (left, top, right, bottom) == (6, 4, 32, 32)
    assert alignment.alignment_valid_mask(shifted)[top:bottom, left:right].all()
    assert not alignment.alignment_valid_mask(shifted).all()
    expected = [image[top:bottom, left:right],
                alignment.apply_alignment(image, shifted)[top:bottom, left:right]]
    assert all(np.any(frame == 0) for frame in expected)
    for candidate in (plan, cached):
        crops = []
        token = grouped_crop_offsets.set(crops if grouped else None)
        try:
            result = apply_alignment_plan(sources, candidate, defer_warps=deferred)
        finally:
            grouped_crop_offsets.reset(token)
        assert crops == ([(left, top, right, bottom)] if grouped else [])
        for actual, pixels in zip(result, expected):
            np.testing.assert_array_equal(resolve_frame(actual), pixels)


def test_axis_aligned_common_crop_can_exclude_the_image_center():
    image = np.full((32, 32), 1000, np.uint16)
    identity = alignment.estimate_alignment_plan([image, image.copy()])
    shifted = replace(_transform(image, (0, 0, 20, 0, 0, 1, 1, 1)), source_index=1)
    plan = replace(identity, transforms=(identity.transforms[0], shifted))
    assert shifted.valid_bounds == (20, 0, 32, 32)
    result = apply_alignment_plan([image, image.copy()], plan)
    assert all(frame.shape == (32, 12) for frame in result)
    assert all(np.all(frame) for frame in result)


def test_openfocus_c_fuses_the_cropped_aligned_images():
    from core.multi_focus_fusion import MultiFocusFusion

    image = np.full((64, 64, 3), 18000, np.uint16)
    image[24:40, 24:40] = 0
    sources = [image, image.copy()]
    identity = alignment.estimate_alignment_plan(sources)
    shifted = replace(_transform(image, (0, 0, 6, 4, 0, 1, 1, 1)), source_index=1)
    plan = replace(identity, transforms=(identity.transforms[0], shifted))
    aligned = apply_alignment_plan(sources, plan, defer_warps=True)
    fusion = MultiFocusFusion(algorithm='openfocus_c', tile_enabled=False)
    result = fusion.fuse(aligned, thread_count=1)
    expected_inputs = [image[4:, 6:], alignment.apply_alignment(image, shifted)[4:, 6:]]
    expected = fusion.fuse(expected_inputs, thread_count=1)
    assert result.shape == (60, 58, 3)
    np.testing.assert_array_equal(result, expected)
    assert all(np.any(frame == 0) for frame in expected_inputs)

def test_cancel_during_wide_candidate_chunk_and_warp(monkeypatch):
    image = _image()
    stopped = [False]
    original = alignment._score_chunk

    def score(*args):
        result = original(*args)
        stopped[0] = True
        return result

    monkeypatch.setattr(alignment, '_score_chunk', score)
    with pytest.raises(RegistrationCancelled):
        alignment.align_pair_wide(image, np.roll(image, 4, axis=0),
                                 should_cancel=lambda: stopped[0])
    stopped[0] = False
    original_sample = alignment._bilinear_points

    def sample(*args):
        result = original_sample(*args)
        stopped[0] = True
        return result

    monkeypatch.setattr(alignment, '_bilinear_points', sample)
    transform = _transform(image, (0, 0, 2, 1, 0, 1, 1, 1))
    with pytest.raises(RegistrationCancelled):
        alignment.apply_alignment(image, transform, should_cancel=lambda: stopped[0])


def test_alignment_memory_is_stack_independent_and_admitted_before_decode(monkeypatch):
    image = _image(32)
    assert alignment.estimate_alignment_bytes([image]) == alignment.estimate_alignment_bytes([image] * 100)
    admitted = []
    original = alignment.resolve_frame

    def resolve(frame, *, should_cancel=None):
        assert admitted
        return original(frame, should_cancel=should_cancel)

    monkeypatch.setattr(alignment.resource_policy, 'plan_execution', lambda workload, **kw: admitted.append(workload.fixed_bytes))
    monkeypatch.setattr(alignment, 'resolve_frame', resolve)
    plan = alignment.estimate_alignment_plan([image, image], max_shift_ratio=0)
    assert admitted == [plan.estimation_bytes]


@pytest.fixture
def cached_plan(tmp_path):
    from core.source_frames import scratch_source_headers
    filenames = ['one.tif', 'two.tif']
    image = _image(32)
    for name in filenames:
        assert cv2.imwrite(str(tmp_path / name), image)
    sources = scratch_source_headers([str(tmp_path / name) for name in filenames])
    plan = alignment.estimate_alignment_plan(sources, max_shift_ratio=0)
    identity = {'effective_params': {'max_shift_ratio': 0, 'rotation': 0,
        'magnification': 3, 'failure_policy': 'fail', 'reference_frame': 1}, 'source_revision': 1}
    align_cache.save_alignment_plan(str(tmp_path), filenames, plan, sources, identity=identity)
    return str(tmp_path), filenames, sources, plan, identity


def test_plan_cache_warm_reuse_never_decodes_sources(cached_plan, monkeypatch):
    folder, names, sources, plan, identity = cached_plan
    monkeypatch.setattr(type(sources[0]), 'full_resolution', lambda self: pytest.fail('Cache validation decoded a source'))
    loaded = align_cache.load_alignment_plan(folder, names, sources, identity=identity)
    assert loaded == plan
    result = apply_alignment_plan(sources, loaded, defer_warps=True)
    assert len(result) == len(sources)
    with pytest.raises(RegistrationCancelled):
        align_cache.load_alignment_plan(folder, names, sources, identity=identity, should_cancel=lambda: True)


def test_alignment_cache_separates_estimator_versions(cached_plan, monkeypatch):
    folder, names, sources, plan, identity = cached_plan
    with monkeypatch.context() as old:
        old.setattr(align_cache, '_plan_backend', lambda _identity: 'openfocus-wide4d-v3')
        assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) is None
    assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) == plan


@pytest.mark.parametrize('change', ['corruption', 'checksum', 'shape', 'order', 'parameters', 'file', 'calibration'])
def test_plan_cache_rejects_corrupt_or_changed_request(cached_plan, change):
    folder, names, sources, plan, identity = cached_plan
    manifests = list((Path(align_cache.cache_dir()) / 'plans').glob('*/meta.json'))
    assert len(manifests) == 1
    if change == 'corruption':
        manifests[0].write_text('{broken', encoding='utf-8')
    elif change == 'checksum':
        manifest = json.loads(manifests[0].read_text(encoding='utf-8'))
        manifest['plan']['transforms'][1]['f8'][2] = 12
        manifests[0].write_text(json.dumps(manifest), encoding='utf-8')
    elif change == 'shape':
        sources = [replace(sources[0], shape=(31, 32)), sources[1]]
    elif change == 'order':
        names, sources = names[::-1], sources[::-1]
    elif change == 'parameters':
        identity = {**identity, 'effective_params': {**identity['effective_params'], 'rotation': 8}}
    elif change == 'file':
        with open(Path(folder) / names[0], 'ab') as handle:
            handle.write(b'changed')
    else:
        sources = [replace(sources[0], orientation=3), sources[1]]
    assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) is None


def test_arbitrary_processors_are_in_memory_only(cached_plan):
    from core.source_frames import process_frame
    folder, names, sources, _, identity = cached_plan
    processed = [process_frame(source, lambda image: image) for source in sources]
    plan = alignment.estimate_alignment_plan(processed, max_shift_ratio=0)
    plan.validate_sources(processed)
    align_cache.save_alignment_plan(folder, names, plan, processed, identity=identity)
    assert align_cache.load_alignment_plan(folder, names, processed, identity=identity) is None


@pytest.mark.parametrize('dx,dy', [(0, 0), (6, 4), (-6, -4)])
def test_public_wide_plan_recovers_tiny_motion(dx, dy):
    yy, xx = np.mgrid[0:256, 0:320]
    rng = np.random.default_rng(41)
    fine = rng.integers(-3000, 3001, size=xx.shape)
    scene = (22000 + fine + 4000 * np.sin(xx / 6.31 + 1.7) * np.sin(yy / 7.13 + .4)
             + 6000 * np.sin(xx / 23.7 + .6) * np.cos(yy / 19.3 + 1.1)
             + 4000 * np.sin(xx / 53.) * np.cos(yy / 41.))
    base = np.clip(scene, 0, 65535).astype(np.uint16)
    moved = cv2.warpAffine(base, np.float32([[1, 0, dx], [0, 1, dy]]),
                           (320, 256), borderMode=cv2.BORDER_REPLICATE)
    plan = alignment.estimate_alignment_plan([base, moved], magnification=0)
    f8 = plan.transforms[1].f8
    assert f8[0] - f8[2] == pytest.approx(dx, abs=.6)
    assert f8[1] - f8[3] == pytest.approx(dy, abs=.6)
    if dx == dy == 0:
        assert alignment.apply_alignment(moved, plan.transforms[1]) is moved


def test_mask_does_not_infer_validity_from_black_pixels():
    image = np.zeros((32, 32), np.uint16)
    transform = _transform(image, (0, 0, -6, 4, 0, 1, 1, 1))
    output = alignment.apply_alignment(image, transform)
    mask = alignment.alignment_valid_mask(transform)
    assert not output.any()
    assert mask.any() and not mask.all()
    assert mask[4, 0] and not mask[3, 0] and not mask[4, 26]


def test_wide_reuse_rejects_changed_pixels_and_calibration(cached_plan):
    folder, names, sources, plan, identity = cached_plan
    pixels = sources[0].full_resolution().copy()
    pixels[1, 1] ^= 1
    with pytest.raises(ValueError, match='pixels changed'):
        alignment.apply_alignment(pixels, plan.transforms[0])
    with pytest.raises(ValueError, match='calibration or transforms changed'):
        plan.validate_sources([replace(sources[0], orientation=3), sources[1]])


def test_cancelled_plan_publication_keeps_previous_generation(cached_plan, monkeypatch):
    folder, names, sources, plan, identity = cached_plan
    original = align_cache.json.dump
    cancelled = [False]

    def encode(*args, **kwargs):
        original(*args, **kwargs)
        cancelled[0] = True

    monkeypatch.setattr(align_cache.json, 'dump', encode)
    with pytest.raises(RegistrationCancelled):
        align_cache.save_alignment_plan(folder, names, plan, sources, identity=identity,
                                       should_cancel=lambda: cancelled[0])
    assert align_cache.load_alignment_plan(folder, names, sources, identity=identity) == plan


def test_mixed_color_gray_and_depth_metadata_remain_per_source():
    gray8 = _image(24, np.uint8)
    color16 = np.repeat((gray8.astype(np.uint16) << 8)[:, :, None], 3, axis=2)
    sources = [gray8, color16]
    plan = alignment.estimate_alignment_plan(sources, max_shift_ratio=0)
    assert plan.transforms[0].source.shape == gray8.shape
    assert plan.transforms[1].source.shape == color16.shape
    assert alignment.apply_alignment(gray8, plan.transforms[0]) is gray8
    assert alignment.apply_alignment(color16, plan.transforms[1]) is color16


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_normalized_internal_float_identity_preserves_fractional_pixels(dtype):
    native = np.stack([_image(24), np.flipud(_image(24)), np.fliplr(_image(24))], axis=2)
    image = native.astype(dtype) * (255. / 65535.)
    plan = alignment.estimate_alignment_plan([image, image.copy()])
    restored = alignment.AlignmentPlan.from_dict(json.loads(json.dumps(plan.to_dict())))
    restored.validate_sources([image, image.copy()])
    assert alignment.apply_alignment(image, restored.transforms[0]) is image
    assert alignment.apply_alignment(image, restored.transforms[1]) is image
    np.testing.assert_array_equal(alignment._alignment_gray16(image, None),
                                  alignment._gray16(native, None))
    result = ImageRegistration('openfocus').process([image, image.copy()])
    for frame in result:
        assert frame.dtype == dtype
        np.testing.assert_array_equal(frame, image)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_normalized_internal_float_nonidentity_keeps_fractional_q88_values(dtype):
    image = (np.arange(63).reshape(7, 9) * .375 + .125).astype(dtype)
    transform = _transform(image, (0, 0, .5, .25, 0, 1, 1, 1))
    result = alignment.apply_alignment(image, transform)
    expected = np.zeros_like(image)
    for y in range(7):
        for x in range(9):
            u, v = np.float32(x) - np.float32(.5), np.float32(y) - np.float32(.25)
            if not (0 <= u < 9 and 0 <= v < 7):
                continue
            if u >= 8:
                u = np.float32(9) - np.float32(1.0010000467300415)
            if v >= 6:
                v = np.float32(7) - np.float32(1.0010000467300415)
            ix, iy = int(u), int(v)
            fx, fy = int(np.float32(u - ix) * 256), int(np.float32(v - iy) * 256)
            top = float(image[iy, ix]) * (256 - fx) + float(image[iy, min(ix + 1, 8)]) * fx
            bottom = float(image[min(iy + 1, 6), ix]) * (256 - fx) + float(image[min(iy + 1, 6), min(ix + 1, 8)]) * fx
            expected[y, x] = (top * (256 - fy) + bottom * fy) / 65536.
    assert result.dtype == dtype
    assert np.any(result != np.floor(result))
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize('invalid', [-.1, 255.1, np.nan, np.inf])
def test_internal_float_domain_is_explicit(invalid):
    image = np.full((8, 8), 120., np.float32)
    image[3, 4] = invalid
    with pytest.raises(ValueError, match=r'finite and in \[0, 255\]'):
        alignment.estimate_alignment_plan([image])


def test_native_float_descriptor_is_rejected_before_decode(monkeypatch):
    from types import SimpleNamespace
    descriptor = SimpleNamespace(path='native-float.tif', shape=(8, 8), dtype=np.dtype('float32'))
    monkeypatch.setattr(alignment, 'resolve_frame', lambda frame: pytest.fail('Decoded unsupported native float descriptor'))
    with pytest.raises(ValueError, match='uint8 or uint16'):
        alignment.estimate_alignment_plan([descriptor])


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize('channels', [None, 1, 3, 4])
@pytest.mark.parametrize('f8', [
    (5.3, -3.7, 18.0, 14.0, 3.7, 1.031, 1.031, 1.0),
    (-1.25, 2.5, 12.0, 9.0, -5.25, 0.94, 0.94, 1.0),
])
def test_native_warp_alignment_matches_numpy_fallback(monkeypatch, dtype, channels, f8):
    if not alignment._native_kernels.available():
        pytest.skip('Numba native kernels unavailable')
    rng = np.random.default_rng(701)
    if np.issubdtype(dtype, np.floating):
        base = (rng.random((39, 43)) * 255.0).astype(dtype)
    else:
        base = rng.integers(0, np.iinfo(dtype).max + 1, (39, 43), dtype=np.uint16).astype(dtype)
    if channels is not None:
        base = np.stack([np.roll(base, c + 1, axis=1) for c in range(channels)], axis=2)
    sliced = base[1:-1, 1:-1]
    actual = alignment._warp_alignment(sliced, f8, None)
    actual_mask = alignment.alignment_valid_mask(_transform(sliced, f8))
    monkeypatch.setattr(alignment._native_kernels, 'available', lambda: False)
    expected = alignment._warp_alignment(sliced, f8, None)
    expected_mask = alignment.alignment_valid_mask(_transform(sliced, f8))
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_mask, expected_mask)


@pytest.mark.parametrize('shape', [(1, 1), (1, 7), (7, 1), (17, 19), (64, 64), (73, 101)])
def test_native_fast_downsize_matches_numpy_fallback(monkeypatch, shape):
    if not alignment._native_kernels.available():
        pytest.skip('Numba native kernels unavailable')
    rng = np.random.default_rng(702)
    image = rng.integers(0, 65536, (shape[0] + 1, shape[1] + 1), dtype=np.uint16)[:shape[0], :shape[1]]
    actual = alignment.fast_downsize(image)
    monkeypatch.setattr(alignment._native_kernels, 'available', lambda: False)
    expected = alignment.fast_downsize(image)
    np.testing.assert_array_equal(actual, expected)


def test_native_score_chunk_and_wide_search_match_numpy_fallback(monkeypatch):
    if not alignment._native_kernels.available():
        pytest.skip('Numba native kernels unavailable')
    yy, xx = np.mgrid[0:192, 0:256].astype(np.float32)
    ref = (
        np.sin(xx * 0.08) * np.cos(yy * 0.07) * 20000
        + np.sin((xx + yy) * 0.17) * 9000
        + 32768
    ).clip(0, 65535).astype(np.uint16)
    test = alignment._warp_alignment(ref, (4.25, -2.5, 128.0, 96.0, 2.1, 1.02, 1.02, 1.0), None)

    xs = np.arange(0, 256, 16, dtype=np.float32)
    ys = np.arange(0, 192, 12, dtype=np.float32)
    cand = np.array([
        [0.0, 0.0, 4.0, -2.0, 2.0, 1.02, 1.02, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 2000.0, 2000.0, 0.0, 1.0, 1.0, 1.0],  # wholly OOB
    ], dtype=np.float32)
    nat_chunk = alignment._score_chunk(ref, test, xs, ys, cand)
    nat_mag = alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=0.0, mag_pct=5.0)
    nat_rot = alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=3.0, mag_pct=5.0)

    monkeypatch.setattr(alignment._native_kernels, 'available', lambda: False)
    py_chunk = alignment._score_chunk(ref, test, xs, ys, cand)
    py_mag = alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=0.0, mag_pct=5.0)
    py_rot = alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=3.0, mag_pct=5.0)

    for actual, expected in zip(nat_chunk, py_chunk):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(nat_mag[0], py_mag[0])
    assert nat_mag[1] == py_mag[1]
    np.testing.assert_array_equal(nat_rot[0], py_rot[0])
    assert nat_rot[1] == py_rot[1]


def test_wide_kernels_cancel_promptly_between_row_bands():
    calls = 0

    def cancelled():
        nonlocal calls
        calls += 1
        return calls >= 3

    image = np.zeros((513, 32, 3), np.uint8)
    with pytest.raises(RegistrationCancelled):
        alignment._warp_alignment(image, (0.0, 0.0, 1.5, -0.5, 0.0, 1.0, 1.0, 1.0), cancelled)
    assert calls == 3

    calls = 0
    fimage = np.zeros((513, 32, 3), np.float32)
    with pytest.raises(RegistrationCancelled):
        alignment._alignment_gray16(fimage, cancelled)
    assert calls == 3

    calls = 0
    gray = np.zeros((513, 32), np.uint16)
    with pytest.raises(RegistrationCancelled):
        alignment.fast_downsize(gray, cancelled)
    assert calls == 3

    calls = 0
    transform = _transform(image, (0.0, 0.0, 1.5, -0.5, 1.0, 1.01, 1.01, 1.0))
    with pytest.raises(RegistrationCancelled):
        alignment.alignment_valid_mask(transform, should_cancel=cancelled)
    assert calls == 3

def _refine_texture(h=160, w=192, seed=7):
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 65536, (h // 8 + 1, w // 8 + 1), dtype=np.uint16)
    up = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.int32)
    fine = rng.integers(0, 2048, (h, w), dtype=np.int32) - 1024
    return np.clip(up + fine, 0, 65535).astype(np.uint16)


def _shift_pair(dx, dy, h=160, w=192, seed=7):
    """test[p] = ref[p + (dx, dy)]: the GT map has tx - cx = -dx, ty - cy = -dy."""
    full = _refine_texture(h + 8, w + 8, seed)
    ref = full[4:4 + h, 4:4 + w]
    test = full[4 + dy:4 + dy + h, 4 + dx:4 + dx + w]
    return ref, test


def _refine_range(h_pct=12.0, v_pct=12.0, rot_deg=6.0, mag_pct=6.0):
    rot_cov = float(np.sin(np.radians(rot_deg))) * .5
    return (max(h_pct / 100., rot_cov), max(v_pct / 100., rot_cov), rot_deg, mag_pct / 100.)


def test_refine_gated_corrects_perturbed_shift():
    dx, dy = 3, 2
    ref, test = _shift_pair(dx, dy)
    seed = np.array([0., 0., dx - .7, dy - .6, 0., 1., 1., 1.], np.float32)
    out, diag = alignment._refine_gated(
        alignment._blur5(ref), alignment._blur5(test), seed,
        True, True, False, False, 1., seed, 192., _refine_range())
    assert out is not None and diag['accept']
    assert diag['r_eval'] >= alignment._REFINE_CORR_GATE
    assert abs((out[0] - out[2]) + dx) < .3
    assert abs((out[1] - out[3]) + dy) < .3


def test_refine_gated_rejects_single_direction_texture():
    dx, dy = 2, 1
    h, w = 160, 192
    cols = np.random.default_rng(3).integers(0, 65536, w + 8).astype(np.uint16)
    full = np.repeat(cols[None, :], h + 8, axis=0)
    ref = full[4:4 + h, 4:4 + w]
    test = full[4 + dy:4 + dy + h, 4 + dx:4 + dx + w]
    seed = np.array([0., 0., dx - .7, dy - .7, 0., 1., 1., 1.], np.float32)
    out, diag = alignment._refine_gated(
        alignment._blur5(ref), alignment._blur5(test), seed,
        True, True, False, False, 1., seed, float(w), _refine_range())
    assert out is None
    assert diag['reason'] == 'texture'


def test_refine_gated_range_gate_against_init():
    dx, dy = 30, 2
    ref, test = _shift_pair(dx, dy)
    seed = np.array([0., 0., dx - .7, dy - .6, 0., 1., 1., 1.], np.float32)
    identity = np.array(alignment._IDENTITY_F8, np.float32)
    out, diag = alignment._refine_gated(
        alignment._blur5(ref), alignment._blur5(test), seed,
        True, True, False, False, 1., identity, 192., _refine_range(h_pct=5.0, v_pct=5.0))
    assert out is None
    assert diag['reason'] == 'range'


def test_refine_gated_disabled_axis_keeps_center():
    dx, dy = 3, 2
    ref, test = _shift_pair(dx, dy)
    seed = np.array([0., 0., dx - .4, dy - .7, 0., 1., 1., 1.], np.float32)
    out, diag = alignment._refine_gated(
        alignment._blur5(ref), alignment._blur5(test), seed,
        False, True, False, False, 1., seed, 192., _refine_range())
    assert out is not None and diag['accept']
    assert out[2] == seed[2]
    assert abs((out[0] - out[2]) + dx) < .6
    assert abs((out[1] - out[3]) + dy) < .3


def test_refine_gated_small_image_skips():
    ref, test = _shift_pair(1, 1, h=28, w=40)
    seed = np.array(alignment._IDENTITY_F8, np.float32)
    out, diag = alignment._refine_gated(
        alignment._blur5(ref), alignment._blur5(test), seed,
        True, True, False, False, 1., seed, 40., _refine_range())
    assert out is None
    assert diag['reason'] == 'small'


def test_refine_gated_levels_selects_bounded_levels(monkeypatch):
    img = _refine_texture(768, 1024, seed=11)
    pyr = alignment.build_pyramid(img, 64)
    n = len(pyr)
    while n > 1 and min(pyr[n - 1].shape) < 64:
        n -= 1
    calls = []

    def fake(a, b, f, hx, hy, rot, mag, scale, init, long_side, range_box,
             should_cancel=None):
        calls.append(scale)
        return f, {'accept': True}

    monkeypatch.setattr(alignment, '_refine_gated', fake)
    identity = np.array(alignment._IDENTITY_F8, np.float32)
    alignment._refine_gated_levels(pyr[:n], pyr[:n], identity,
                                   12., 12., 6., 6., identity)
    lvl = 0
    while lvl + 1 < n and max(pyr[lvl].shape) > alignment._REFINE_LEVEL_CAP:
        lvl += 1
    top = lvl + 1 if (lvl + 1 < n and min(pyr[lvl].shape) >= 192) else lvl
    assert calls == [2. ** i for i in range(top, lvl - 1, -1)]


def test_refine_gated_levels_cancels():
    pyr = [_refine_texture(160, 192)]
    identity = np.array(alignment._IDENTITY_F8, np.float32)
    with pytest.raises(RegistrationCancelled):
        alignment._refine_gated_levels(pyr, pyr, identity,
                                       12., 12., 6., 6., identity,
                                       should_cancel=lambda: True)


def test_refine_gated_levels_extreme_aspect_returns_base():
    pyr = [_refine_texture(128, 2048), _refine_texture(64, 2048)]
    identity = np.array(alignment._IDENTITY_F8, np.float32)
    assert alignment._refine_gated_levels(pyr, pyr, identity,
                                          12., 12., 6., 6., identity) is identity


def test_reversing_rotation_with_breathing_and_defocus_keeps_the_reference_origin():
    h, w = 321, 517
    base = _refine_texture(h, w, seed=81)
    corners = np.array([[0, w - 1, w - 1, 0], [0, 0, h - 1, h - 1], [1, 1, 1, 1]])
    frames, expected = [base], []
    for angle, zoom, dx, dy, blur in ((1.2, 1.004, -2.1, 1.55, 0.),
                                      (-1., .997, 1.1, -1.2, 1.25),
                                      (.9, 1.003, 2.7, -1.8, 0.)):
        motion = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, zoom)
        motion[:, 2] += (dx, dy)
        image = cv2.warpAffine(base, motion, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        frames.append(cv2.GaussianBlur(image, (0, 0), blur) if blur else image)
        expected.append(motion @ corners)
    plan = alignment.estimate_alignment_plan(frames, max_shift_ratio=.03, rotation=3., magnification=5.)
    for transform, target in zip(plan.transforms[1:], expected):
        error = np.linalg.norm(transform.inverse_matrix[:2] @ corners - target, axis=0)
        assert error.max() < .5


def test_align_pair_wide_gated_refine_improves_shift():
    dx, dy = 3, 2
    ref, test = _shift_pair(dx, dy)
    kwargs = dict(h_pct=6., v_pct=6., rot_deg=3., mag_pct=3.)
    refined, _ = alignment.align_pair_wide(ref, test, **kwargs)
    plain, _ = alignment.align_pair_wide(ref, test, _gated_refine=False, **kwargs)
    err_plain = abs((plain[0] - plain[2]) + dx) + abs((plain[1] - plain[3]) + dy)
    err_refined = abs((refined[0] - refined[2]) + dx) + abs((refined[1] - refined[3]) + dy)
    assert err_refined <= err_plain + 1e-3
    assert err_refined < 1.0


def _refine_level_calls(monkeypatch, first):
    pyr = alignment.build_pyramid(_refine_texture(1536, 2048), 64)
    n = len(pyr)
    while n > 1 and min(pyr[n - 1].shape) < 64:
        n -= 1
    lvl = 0
    while lvl + 1 < n and max(pyr[lvl].shape) > alignment._REFINE_LEVEL_CAP:
        lvl += 1
    top = lvl + 1 if (lvl + 1 < n and min(pyr[lvl].shape) >= 192) else lvl
    scales = [2.0 ** i for i in range(top, lvl - 1, -1)]
    assert len(scales) == 2
    calls = []

    def fake(a, b, f, hx, hy, rot, mag, scale, init, long_side, range_box,
             should_cancel=None):
        calls.append(scale)
        return None, first

    monkeypatch.setattr(alignment, '_refine_gated', fake)
    identity = np.array(alignment._IDENTITY_F8, np.float32)
    alignment._refine_gated_levels(pyr[:n], pyr[:n], identity,
                                   12., 12., 6., 6., identity)
    return calls


@pytest.mark.parametrize('first,expected', [
    ({'reason': 'range'}, 1),
    ({'reason': 'texture'}, 1),
    ({'reason': 'correlation', 'r_wide': 0.5}, 1),
    ({'reason': 'correlation', 'r_wide': 0.999}, 2),
])
def test_refine_gated_levels_retry_rule(monkeypatch, first, expected):
    assert len(_refine_level_calls(monkeypatch, first)) == expected


def test_align_pair_wide_refines_large_frames_within_half_a_pixel():
    ref, test = _shift_pair(3, 2, h=768, w=1024)
    kwargs = dict(h_pct=6., v_pct=6., rot_deg=3., mag_pct=3.)
    refined, _ = alignment.align_pair_wide(ref, test, **kwargs)
    plain, _ = alignment.align_pair_wide(ref, test, _gated_refine=False, **kwargs)
    err_plain = abs((plain[0] - plain[2]) + 3) + abs((plain[1] - plain[3]) + 2)
    err_refined = abs((refined[0] - refined[2]) + 3) + abs((refined[1] - refined[3]) + 2)
    assert err_refined <= err_plain + 1e-3
    assert err_refined < 0.5


def _write_jpeg(path, image, orientation=1):
    from PIL import Image
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if orientation == 1:
        pil.save(path, format='JPEG', quality=92)
    else:
        exif = Image.Exif()
        exif[274] = orientation
        pil.save(path, format='JPEG', quality=92, exif=exif)


def _jpeg_frames(tmp_path, count, w=2560, h=1920, seed=31, orientation=1):
    from core.source_frames import scan_source
    gray = _refine_texture(h + 96, w + 96, seed)
    full = np.repeat((gray >> 8).astype(np.uint8)[:, :, None], 3, axis=2)
    frames = []
    for i in range(count):
        dx, dy = 2.5 * i, 3.4 * i
        crop = full[48 + int(dy):48 + int(dy) + h, 48 + int(dx):48 + int(dx) + w]
        path = tmp_path / f'frame_{i:02d}.jpg'
        _write_jpeg(path, crop, orientation)
        frames.extend(scan_source(path, scale=1.0))
    return frames, [(2.5 * i, 3.4 * i) for i in range(count)]


_JPEG_CORNERS = np.array([[0., 0.], [2559., 0.], [0., 1919.], [2559., 1919.]], dtype=np.float64)


def _jpeg_corner_errors(frames, monkeypatch, scale):
    monkeypatch.setattr(alignment, '_jpeg_alignment_dct_scale', lambda *args: scale)
    plan = alignment.estimate_alignment_plan(frames, reference_frame=1)
    errors = []
    for transform in plan.transforms:
        f8 = np.asarray(transform.f8, dtype=np.float64)
        u, v = alignment.map_coords(alignment.gpu_params(f8), _JPEG_CORNERS[:, 0], _JPEG_CORNERS[:, 1])
        errors.append((np.column_stack([np.asarray(u).ravel(), np.asarray(v).ravel()]), f8))
    return errors


def test_large_jpeg_stack_uses_dct_scaled_alignment(tmp_path, monkeypatch):
    frames, _ = _jpeg_frames(tmp_path, 4)
    assert alignment._jpeg_alignment_dct_scale(frames, 2560, 1920) == 0.5
    dct = _jpeg_corner_errors(frames, monkeypatch, 0.5)
    full = _jpeg_corner_errors(frames, monkeypatch, 1.0)
    assert all(float(np.abs(d - f).max()) < 0.5 for (d, _), (f, _) in zip(dct, full))


def test_exif_oriented_jpeg_stack_stays_aligned(tmp_path, monkeypatch):
    frames, _ = _jpeg_frames(tmp_path, 3, orientation=6)
    dct = _jpeg_corner_errors(frames, monkeypatch, 0.5)
    full = _jpeg_corner_errors(frames, monkeypatch, 1.0)
    assert all(float(np.abs(d - f).max()) < 0.5 for (d, _), (f, _) in zip(dct, full))


def _portrait_stack(h=384, w=256, seed=23):
    """Three portrait frames: frame 0 identity, then a large shift and a pullback."""
    full = _refine_texture(h + 48, w + 48, seed)
    f0 = full[16:16 + h, 16:16 + w]
    f1 = full[16 + int(.034 * h):16 + int(.034 * h) + h,
              16 + int(.025 * w):16 + int(.025 * w) + w]
    f2 = full[16 + int(.045 * h):16 + int(.045 * h) + h,
              16 + int(.010 * w):16 + int(.010 * w) + w]
    return [f0, f1, f2]


def test_chain_registration_avoids_zero_border_scale():
    frames = _portrait_stack()
    plan = alignment.estimate_alignment_plan(frames, reference_frame=1)
    corners = np.array([[0., 0.], [255., 0.], [0., 383.], [255., 383.]], dtype=np.float64)
    for i in (1, 2):
        f8 = np.asarray(plan.transforms[i].f8, dtype=np.float64)
        u, v = alignment.map_coords(alignment.gpu_params(f8), corners[:, 0], corners[:, 1])
        est = np.column_stack([np.asarray(u).ravel(), np.asarray(v).ravel()])
        gt = corners - (f8[2:4] - f8[0:2])
        assert float(np.abs(est - gt).max()) < 0.5
    assert align_cache._OPENFOCUS_PLAN_BACKEND == alignment.OPENFOCUS_WIDE_ALIGNMENT_BACKEND


def test_align_pair_wide_centered_pivot_tracks_combined_scale_and_shift():
    """Combined shift + magnification across a multi-level pyramid stays sub-pixel accurate."""
    h, w = 512, 768
    src = _refine_texture(h + 96, w + 96, seed=71).astype(np.uint16) * 257
    ref = src[48:48 + h, 48:48 + w]
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    # Generate a test frame whose true inverse map (ref -> test) has scale 1.015 and center shift (+6.5, -5.0).
    true_f8 = np.array([cx + 6.5, cy - 5.0, cx, cy, 0.0, 1.015, 1.015, 1.0], dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Forward map test pixel (x, y) back into src (+48 pad) so ref(x', y') == test(u, v) at (u, v) = map_coords(true_f8, x', y').
    inv_u = (xx - (cx + 6.5)) * 1.015 + cx + 48.0
    inv_v = (yy - (cy - 5.0)) * 1.015 + cy + 48.0
    test = cv2.remap(src, inv_u, inv_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    est_f8, _ = alignment.align_pair_wide(ref, test, h_pct=3.0, v_pct=3.0, rot_deg=0.0, mag_pct=5.0)
    corners = np.array([[32., 32.], [w - 33., 32.], [32., h - 33.], [w - 33., h - 33.]], dtype=np.float32)
    u_true, v_true = alignment.map_coords(alignment.gpu_params(true_f8), corners[:, 0], corners[:, 1])
    u_est, v_est = alignment.map_coords(alignment.gpu_params(est_f8), corners[:, 0], corners[:, 1])
    err = np.hypot(u_est - u_true, v_est - v_true)
    assert float(err.max()) < 0.5
    assert abs(float(est_f8[5]) - 1.015) < 0.001
