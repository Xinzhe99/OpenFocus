"""Numeric behavior checks for mosaic_control."""
from dataclasses import FrozenInstanceError, replace
import math

import numpy as np
import pytest

from core.mosaic_control import MosaicControlPoint, measure_control_points, optimize_control_points


def similarity(scale=1.0, angle=0.0, x=0.0, y=0.0):
    a, b = scale * math.cos(angle), scale * math.sin(angle)
    return np.array(((a, -b, x), (b, a, y), (0.0, 0.0, 1.0)))


def source_points(matrix, canvas_points):
    a, b = matrix[0, 0], matrix[1, 0]
    shifted = np.asarray(canvas_points) - matrix[:2, 2]
    denom = a * a + b * b
    return np.column_stack(((a * shifted[:, 0] + b * shifted[:, 1]) / denom,
                            (-b * shifted[:, 0] + a * shifted[:, 1]) / denom))


def correspondences(a, b, transforms, canvas_points):
    return [MosaicControlPoint(a, b, tuple(x), tuple(y))
            for x, y in zip(source_points(transforms[a], canvas_points), source_points(transforms[b], canvas_points))]


SQUARE = np.array(((10.0, 10.0), (90.0, 10.0), (90.0, 80.0), (10.0, 80.0)))


def test_known_similarity_and_disconnected_component_anchors():
    truth = (similarity(0.93, -0.17, -23, 41), similarity(1.17, 0.26, 130, -75),
             similarity(1.2, 0.3, -40, 100), similarity(0.8, -0.1, 90, 60))
    start = (similarity(1.6, 0.6, 400, -200), truth[1].copy(),
             similarity(1.4, -0.4, 600, -300), similarity(x=-500))
    controls = correspondences(0, 1, truth, SQUARE)
    fit = optimize_control_points(start[:2], controls, anchor=1)
    np.testing.assert_array_equal(fit.transforms[1], start[1])
    np.testing.assert_allclose(fit.transforms[0], truth[0], atol=1e-8, rtol=0)
    assert fit.qa.connected == (True, True) and fit.qa.component_anchors == (1,) and fit.qa.disconnected_indices == ()
    assert max(fit.qa.residuals) < 1e-8 and fit.qa.pairs[0].inlier_indices == (0, 1, 2, 3) and not fit.qa.pairs[0].weak

    fit4 = optimize_control_points(start, controls + correspondences(2, 3, truth, SQUARE), anchor=1)
    assert fit4.qa.connected == (True, True, False, False) and fit4.qa.disconnected_indices == (2, 3)
    assert fit4.qa.component_anchors == (1, 2) and max(fit4.qa.residuals) < 1e-8
    np.testing.assert_array_equal(fit4.transforms[1], start[1])
    np.testing.assert_array_equal(fit4.transforms[2], start[2])
    np.testing.assert_allclose(fit4.transforms[0], truth[0], atol=1e-8)
    np.testing.assert_allclose(fit4.transforms[3], start[2] @ np.linalg.inv(truth[2]) @ truth[3], atol=1e-8)


@pytest.mark.parametrize("remove", ["delete", "disable"])
def test_four_manual_points_connect_and_removing_one_disconnects(remove):
    truth = (similarity(), similarity(x=70, y=-5))
    start = (truth[0].copy(), similarity(1.2, 0.12, 400, 300))
    controls = correspondences(0, 1, truth, SQUARE)
    fit = optimize_control_points(start, controls)
    assert fit.qa.connected == (True, True)
    np.testing.assert_allclose(fit.transforms[1], truth[1], atol=1e-8)
    edited = controls[:-1] if remove == "delete" else controls[:-1] + [replace(controls[-1], enabled=False)]
    disc = optimize_control_points(start, edited)
    assert disc.qa.connected == (True, False) and disc.qa.disconnected_indices == (1,) and disc.qa.component_anchors == (0, 1)
    assert disc.qa.pairs[0].count == 3 and disc.qa.pairs[0].weak and "insufficient_points" in disc.qa.pairs[0].reasons
    for act, exp in zip(disc.transforms, start):
        np.testing.assert_array_equal(act, exp)
    assert measure_control_points(start, edited).connected == (True, False)


def test_joint_loop_outliers_weights_and_canonical_edges():
    rng = np.random.default_rng(731)
    truth = (similarity(1.07, 0.18, 38, -29), similarity(0.97, -0.07, -80, 23),
             similarity(1.12, 0.09, 66, 48), similarity(0.91, -0.16, 120, -55))
    edges = ((0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3))
    controls, good_idx, bad_idx = [], [], []
    for a, b in edges:
        canvas = rng.uniform((0, 0), (400, 300), size=(24, 2))
        pa = source_points(truth[a], canvas) + rng.normal(0, 0.035, (24, 2))
        pb = source_points(truth[b], canvas) + rng.normal(0, 0.035, (24, 2))
        for x, y in zip(pa, pb):
            good_idx.append(len(controls))
            controls.append(MosaicControlPoint(a, b, tuple(x), tuple(y), source="sift", weight=1.0))
    for k, (a, b) in enumerate(edges[:5]):
        bad_idx.append(len(controls))
        controls.append(MosaicControlPoint(a, b, (17.0 + k * 13, 83.0 - k * 9), (900.0 + k * 100, -700.0 - k * 80)))
    start = (truth[0].copy(), similarity(1.4, 0.5, 600, -400), similarity(0.7, -0.5, -250, 350), similarity(1.3, 0.7, 280, 410))
    fit = optimize_control_points(start, controls)
    assert fit.qa.connected == (True, True, True, True)
    np.testing.assert_array_equal(fit.transforms[0], start[0])
    res = np.asarray(fit.qa.residuals)
    assert np.max(res[good_idx]) < 0.5 and min(res[bad_idx]) > 100
    assert set(good_idx) <= set(fit.qa.inlier_indices) and not (set(bad_idx) & set(fit.qa.inlier_indices))
    assert all(len(p.inlier_indices) == 24 for p in fit.qa.pairs)
    for f, s in zip(fit.transforms, optimize_control_points(start, controls).transforms):
        np.testing.assert_array_equal(f, s)

    sq = np.array(((-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)))
    base = [MosaicControlPoint(0, 1, tuple(p), tuple(p), weight=1) for p in sq]
    shifted = [MosaicControlPoint(0, 1, tuple(p), tuple(p + (0.2, 0)), weight=9) for p in sq]
    high = optimize_control_points((similarity(), similarity()), base + shifted)
    low = optimize_control_points((similarity(), similarity()), [replace(cp, weight=9) for cp in base] + [replace(cp, weight=1) for cp in shifted])
    assert -0.21 < high.transforms[1][0, 2] < -0.15 and -0.05 < low.transforms[1][0, 2] < 0.01
    assert abs(high.transforms[1][0, 2] - low.transforms[1][0, 2]) > 0.10

    rev_truth = (similarity(1.04, 0.1, -11, 32), similarity(0.96, -0.12, 75, -41))
    rev_cps = correspondences(0, 1, rev_truth, SQUARE)
    for i in (1, 3):
        rev_cps[i] = MosaicControlPoint(1, 0, rev_cps[i].point_b, rev_cps[i].point_a)
    rfit = optimize_control_points((rev_truth[0], similarity(x=500)), rev_cps)
    assert rfit.qa.connected == (True, True) and len(rfit.qa.pairs) == 1
    assert (rfit.qa.pairs[0].frame_a, rfit.qa.pairs[0].frame_b, rfit.qa.pairs[0].count) == (0, 1, 4)
    assert rfit.qa.pairs[0].inlier_indices == (0, 1, 2, 3) and not rfit.qa.pairs[0].weak
    np.testing.assert_allclose(rfit.transforms[1], rev_truth[1], atol=1e-8)


@pytest.mark.parametrize("points", [
    np.array(((0.0, 0.0), (10.0, 10.0), (20.0, 20.0), (30.0, 30.0))),
    np.array(((7.0, 9.0),) * 6),
    np.array(((0.0, 0.0), (10.0, 1e-7), (20.0, -1e-7), (30.0, 0.0))),
])
def test_degenerate_or_collinear_support_preserves_starting_placements(points):
    start = (similarity(1.1, 0.2, 11, 22), similarity(0.8, -0.3, 100, -70))
    fit = optimize_control_points(start, [MosaicControlPoint(0, 1, tuple(p), tuple(p + (5, -9))) for p in points])
    assert fit.qa.connected == (True, False) and fit.qa.pairs[0].weak and "degenerate_support" in fit.qa.pairs[0].reasons
    for act, orig in zip(fit.transforms, start):
        np.testing.assert_array_equal(act, orig)
    assert all(math.isfinite(v) for v in fit.qa.residuals)


def test_qa_statistics_and_polygon_overlap():
    controls = [MosaicControlPoint(0, 1, (6, 2), (1, 2)), MosaicControlPoint(1, 0, (0, 0), (2, 0)),
                MosaicControlPoint(0, 1, (0, 0), (0, 0), enabled=False)]
    qa = measure_control_points((similarity(), similarity(x=5)), controls, dimensions=((10, 10), (10, 10)))
    pair = qa.pairs[0]
    assert qa.residuals == (0.0, 3.0, 5.0) and pair.count == 2 and pair.inlier_indices == (0,) and pair.weak
    assert pair.median == pytest.approx(1.5) and pair.p95 == pytest.approx(2.85) and pair.overlap_fraction == pytest.approx(0.5)
    assert qa.cp_count == 2 and qa.residual_median == pytest.approx(1.5) and qa.residual_p95 == pytest.approx(2.85)
    assert qa.inlier_indices == (0,) and qa.connected == (True, False)
    with pytest.raises(FrozenInstanceError):
        pair.count = 10
    with pytest.raises(TypeError):
        qa.residuals[0] = 100

    center, rotated = np.array((4.5, 4.5)), similarity(angle=math.pi / 4)
    rotated[:2, 2] = center - rotated[:2, :2] @ center
    cp0 = [MosaicControlPoint(0, 1, (1, 1), (1, 1), enabled=False)]
    rot_qa = measure_control_points((similarity(), rotated), cp0, dimensions=((10, 10), (10, 10)))
    assert rot_qa.pairs[0].overlap_fraction == pytest.approx(2 * math.sqrt(2) - 2, abs=2e-6)
    assert math.isnan(rot_qa.pairs[0].median) and rot_qa.pairs[0].count == 0
    assert measure_control_points((similarity(), rotated), cp0).pairs[0].overlap_fraction is None
    assert measure_control_points((similarity(), similarity(x=100)), cp0, dimensions=((10, 10), (10, 10))).pairs[0].overlap_fraction == 0.0
    assert measure_control_points((similarity(), similarity(x=2, y=2)), cp0, dimensions=((10, 10), (4, 4))).pairs[0].overlap_fraction == pytest.approx(1.0)


def test_control_inputs_unchanged_and_results_are_immutable():
    truth = (similarity(1.13, 0.16, 30, 40), similarity(0.97, -0.11, -80, 60))
    storage = np.zeros((2, 3, 6))
    storage[0, :, ::2], storage[1, :, ::2] = truth[0], similarity(x=500)
    strided = storage[:, :, ::2]
    original = storage.copy()
    controls = correspondences(0, 1, truth, SQUARE)
    before = tuple(controls)
    strided.flags.writeable = False
    ma, mb = [1.0, 2.0], np.array((3.0, 4.0))
    owned = MosaicControlPoint(0, 1, ma, mb)
    ma[0], mb[0] = 999, 999
    assert owned.point_a == (1.0, 2.0) and owned.point_b == (3.0, 4.0)
    fit = optimize_control_points(strided, controls)
    np.testing.assert_array_equal(storage, original)
    assert tuple(controls) == before
    assert not np.shares_memory(fit.transforms[0], storage)
    for mat in fit.transforms:
        with pytest.raises(ValueError):
            mat[0, 0] = 10
        with pytest.raises(ValueError):
            mat.flags.writeable = True
    with pytest.raises(FrozenInstanceError):
        controls[0].weight = 5
    with pytest.raises(FrozenInstanceError):
        fit.qa.connected = ()


def test_control_fitting_cancellation_preserves_inputs():
    for op in (measure_control_points, optimize_control_points):
        with pytest.raises(InterruptedError):
            op((similarity(),), (), should_cancel=lambda: True)
    t_can = (similarity(1.1, 0.1, 5, 8), similarity(0.9, -0.2, 80, 60))
    c_can = correspondences(0, 1, t_can, np.random.default_rng(13).uniform(0, 100, size=(40, 2)))
    start = (t_can[0].copy(), similarity(x=500))
    original = tuple(matrix.copy() for matrix in start)
    polls = []
    with pytest.raises(InterruptedError):
        optimize_control_points(start, c_can, should_cancel=lambda: polls.append(None) or len(polls) >= 100)
    assert len(polls) == 100
    np.testing.assert_array_equal(start, original)


def test_control_invalid_and_empty_inputs():
    for exc_match, fn in (
        ("positive", lambda: MosaicControlPoint(0, 1, (0, 0), (0, 0), weight=0)),
        ("finite", lambda: MosaicControlPoint(0, 1, (math.nan, 0), (0, 0))),
        ("similarit", lambda: measure_control_points((np.array(((1, 0.3, 0), (0, 1, 0), (0, 0, 1))),), ())),
        ("absent", lambda: measure_control_points((similarity(),), [MosaicControlPoint(0, 1, (0, 0), (0, 0))])),
        ("Anchor", lambda: optimize_control_points((similarity(),), (), anchor=2)),
        ("dimension", lambda: measure_control_points((similarity(),), (), dimensions=())),
    ):
        with pytest.raises(ValueError, match=exc_match):
            fn()
    empty_fit = optimize_control_points((), ())
    assert empty_fit.transforms == () and empty_fit.qa.residuals == () and math.isnan(empty_fit.qa.residual_p95)
    assert empty_fit.qa.connected == () and empty_fit.qa.component_anchors == ()
