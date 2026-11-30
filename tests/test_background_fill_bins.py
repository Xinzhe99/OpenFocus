"""Exact right-closed distance profiles for background spill and occlusion."""

import os

import cv2
import numpy as np
import pytest

from core import background_fill as bf


def _original_means(image, selection, distance, edges):
    profile = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = selection & (distance > lower) & (distance <= upper)
        profile.append(float(image[mask].mean()) if mask.sum() > bf._area(200) else np.nan)
    return np.array(profile)


@pytest.mark.parametrize("edges", [(0, 8, 16, 24, 32, 48, 64, 96, 128, 160, 320),
                                   (0, 16, 32, 48, 64, 96, 128, 192, 256, 384)])
def test_distance_bin_means_match_raster_order(edges):
    rng = np.random.default_rng(453)
    distance = rng.choice(np.array([*edges, -1, 999, np.nan], np.float32), size=(191, 253))
    image = rng.normal(size=distance.shape).astype(np.float32)[:, ::-1]
    bins = bf._DistanceBins(distance, edges)
    for fraction in (0, .05, .8, 1):
        selection = rng.random(distance.shape) < fraction
        expected = _original_means(image, selection, distance, edges)
        actual = bf._bin_means(image, bins.select(selection))
        assert actual.tobytes() == expected.tobytes()


def test_distance_bin_means_on_captured_frames():
    capture = os.environ.get("OPENFOCUS_BACKGROUND_OUTLINE_CAPTURE")
    if not capture:
        pytest.skip("requires a captured fine-outline input")
    with np.load(capture) as data:
        subject = data["sub_half"].astype(bool)
        frames = data["G"]
    selection = ~subject
    distance = cv2.distanceTransform(selection.astype(np.uint8), cv2.DIST_L2, 5) * 2
    for edges in [(0, 8, 16, 24, 32, 48, 64, 96, 128, 160, 320),
                  (0, 16, 32, 48, 64, 96, 128, 192, 256, 384)]:
        groups = bf._DistanceBins(distance, edges).select(selection)
        for frame in frames:
            expected = _original_means(frame, selection, distance, edges)
            assert bf._bin_means(frame, groups).tobytes() == expected.tobytes()
