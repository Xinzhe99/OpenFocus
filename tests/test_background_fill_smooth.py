"""Automatic background: smooth subjects stay whole, and dark background beside a subject keeps its level."""
import importlib

import cv2
import numpy as np
import pytest

bf = importlib.import_module("core.background_fill")
smooth = importlib.import_module("core._background_smooth")

H, W, N, FAR = 320, 420, 12, 11
STEM = np.s_[:, 170:250]


def _stack(seed=3):
    """Gray photos of a stem with a sharp outline but only broad, faint marks, before a blurred background."""
    rng = np.random.default_rng(seed)
    inside = np.zeros((H, W), np.float32)
    inside[STEM] = 1
    marks = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 2.5)
    behind = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 14)
    photos = []
    for k in range(N):
        off = 0.5 + 1.5 * abs(k - 3)
        m = cv2.GaussianBlur(inside, (0, 0), off)
        stem = 0.6 + 0.25 * cv2.GaussianBlur(marks, (0, 0), off)
        photos.append(stem * m + (0.25 + behind) * (1 - m) + rng.normal(0, 0.002, (H, W)))
    return np.asarray(photos, np.float32), inside > 0


def _found(G, start):
    _measures, idx = bf.focus_measures(G, sigma=6.0, use_gpu=False)
    return smooth.smooth_subject(start, G, idx, FAR, 6.0, 20)


def test_holes_in_a_smooth_stem_are_filled_without_taking_background():
    G, stem = _stack()
    outline = stem & ~(cv2.erode(stem.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)
    found = _found(G, outline)
    assert found[stem].mean() > 0.97
    beyond = cv2.dilate(stem.astype(np.uint8), np.ones((13, 13), np.uint8)) == 0
    assert found[beyond].mean() < 0.01


def test_an_outline_that_is_already_right_gains_no_rim():
    G, stem = _stack()
    found = _found(G, stem.copy())
    assert (found & ~stem).sum() < 0.03 * stem.sum()


def test_background_without_a_sharper_photo_is_never_subject():
    rng = np.random.default_rng(5)
    G = (0.3 + rng.normal(0, 0.01, (N, H, W))).astype(np.float32)
    start = np.zeros((H, W), bool)
    start[100:140, 100:140] = True
    idx = np.zeros((H, W), np.uint8)          # steady and near, but no photo shows more there
    assert np.array_equal(smooth.smooth_subject(start, G, idx, FAR, 6.0, 20), start)


def test_a_picture_that_stays_as_stacked_is_not_searched():
    start = np.ones((8, 8), bool)
    assert smooth.smooth_subject(start, None, None, 0, 6.0, 1, limit=0.9) is start


def test_dark_background_beside_the_subject_keeps_its_level():
    """The rebuilt zone's far-off color is too bright here; making up for it must not darken the real background."""
    h, w, width = 256, 400, 60.0
    dist = np.broadcast_to(np.arange(w, dtype=np.float32), (h, w)).copy()     # the subject ends at the left border
    stack = np.full((h, w, 3), 4000, np.float32)
    keep = smooth._smoothstep((dist - 0.6 * width) / (0.4 * width))[..., None]
    fill = np.full_like(stack, 16000)
    mixed = stack * keep + fill * (1 - keep)
    low = lambda image: cv2.resize(image, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    result = smooth.add_offsets(mixed, fill, low(stack - fill) * 0.8, low(stack) * 0, low(stack), dist,
                                np.full((h, w), width, np.float32), np.full((h, w), 150, np.float32))
    np.testing.assert_allclose(result[:, 60:], 4000, atol=1)                  # untouched real background
    assert np.abs(result[:, :60] - 4000).max() < 1000                         # was 12000 too bright
    assert np.abs(np.diff(result[..., 0], axis=1)).max() < 60                 # and no line where they meet


def _ridge(near_blur, far_blur, seed=11):
    """Subject ridge with blurred shapes below it (in front or behind) and a far background above it."""
    rng = np.random.default_rng(seed)
    h, w = 400, 600
    yy, xx = np.mgrid[:h, :w]
    line = 200 + 0.1 * xx
    subject = np.abs(yy - line) < 12
    shapes = rng.standard_normal((h, w)).astype(np.float32)
    layer = lambda sigma: cv2.GaussianBlur(shapes, (0, 0), sigma) * sigma
    photos = []
    for below, above in ((near_blur, 16), (far_blur, 11)):
        photo = np.where(yy > line, 0.3 + 0.1 * layer(below), 0.3 + 0.1 * layer(above))
        photos.append(np.where(subject, 0.8, photo).astype(np.float32) + rng.normal(0, 0.001, (h, w)).astype(np.float32))
    return subject, *photos, yy > line + 12, yy < line - 12


def test_an_area_blurred_even_in_the_nearest_photo_is_foreground():
    subject, near, far, below, above = _ridge(4, 16)
    subject[:, 300:308] = False                          # a gap in the outline must not join the two sides
    found = smooth.near_areas(subject, near, far, 8.0)
    assert found[below].mean() > 0.97
    assert found[above].mean() < 0.02
    assert not (found & subject).any()


def test_a_hole_in_the_subject_beside_the_foreground_stays_open():
    subject, near, far, below, _above = _ridge(4, 16)
    subject |= np.abs(np.mgrid[:400, :600][0] - (200 + 0.1 * np.arange(600))) < 24
    hole = np.zeros_like(subject)
    hole[225:233, 290:300] = True
    subject &= ~hole
    found = smooth.near_areas(subject, near, far, 8.0)
    assert found[below & ~subject & ~hole].mean() > 0.97
    assert not found[hole].any()


def test_areas_behind_the_subject_are_not_foreground():
    subject, near, far, _below, _above = _ridge(16, 4)
    assert not smooth.near_areas(subject, near, far, 8.0).any()


def test_areas_that_no_photo_shows_sharper_are_not_foreground():
    subject, near, _far, _below, _above = _ridge(12, 12)
    assert not smooth.near_areas(subject, near, near.copy(), 8.0).any()


def test_near_areas_reach_the_foreground_mask():
    subject, near, far, below, _above = _ridge(4, 16)
    token = bf._SCALE.set(0.25)
    try:
        front = bf.near_foreground(subject, np.stack([near, far]), 0, 1)
    finally:
        bf._SCALE.reset(token)
    assert front[below].mean() > 0.97


def test_open_background_sharing_an_area_with_the_foreground_is_not_taken():
    subject, near, far, below, _above = _ridge(4, 16)
    flat = np.mgrid[:400, :600][1] < 260                  # nothing to see on this side, in either photo
    near[flat & ~subject] = far[flat & ~subject] = 0.3
    assert not smooth.near_areas(subject, near, far, 8.0)[below & flat].any()


def _receding_stack():
    """Ground that recedes, one photo's focus every 20 rows, and goes on past the last photo's focus."""
    rng = np.random.default_rng(5)
    h, w, count = 360, 480, 8
    noise = rng.standard_normal((h, w)).astype(np.float32)
    ground = 0.45 + 0.12 * cv2.GaussianBlur(noise, (0, 0), 1.0) + 0.36 * cv2.GaussianBlur(noise, (0, 0), 5.0)
    ground[:120] = 0.35
    photos = []
    for k in range(count):
        photo = np.empty_like(ground)
        for row in range(0, h, 4):
            sigma = max(0.05, 1.6 * abs((h - row) / 20.0 - k))
            photo[row:row + 4] = cv2.GaussianBlur(ground, (0, 0), sigma)[row:row + 4]
        photos.append(photo)
    rows = np.mgrid[:h, :w][0]
    return photos, rows, np.clip(np.round((h - rows) / 20.0), 0, count - 1).astype(np.int32)


def test_a_soft_background_that_would_cut_the_subject_off_is_measured():
    photos, rows, idx = _receding_stack()
    drop = lambda subject, soft: smooth.outline_drop(subject, idx, soft, photos[-1], 7, 8, 0.3)
    assert drop(rows > 215, photos[2]) > 2 * smooth.MAX_DROP      # the subject ends where the stack does
    assert drop(rows > 215, photos[-1]) == 0                      # nothing is lost with the far photo itself
    assert drop(rows > 280, photos[2]) == 0                       # this subject ends well before the far end


def test_outline_drop_without_a_subject_or_background_is_zero():
    photo = np.zeros((40, 60), np.float32)
    for subject in (np.zeros((40, 60), bool), np.ones((40, 60), bool)):
        assert smooth.outline_drop(subject, np.zeros((40, 60), np.int32), photo, photo, 7, 8) == 0.0


@pytest.mark.parametrize("drop, used", [(smooth.MAX_DROP + 0.01, "sharp"), (smooth.MAX_DROP - 0.01, "soft")])
def test_automatic_uses_the_far_photo_when_a_soft_one_would_cut_the_subject_off(monkeypatch, drop, used):
    monkeypatch.setattr(bf, "AUTO_SHARP_SHARE", 1.0)
    monkeypatch.setattr(smooth, "outline_drop", lambda *args: drop)
    rng = np.random.default_rng(2)
    disc = (np.hypot(*(np.mgrid[:300, :400] - np.array([150, 200])[:, None, None])) < 60).astype(np.float32)
    marks, behind = rng.standard_normal((2, 300, 400)).astype(np.float32)
    photos = []
    for k in range(6):
        near, far = 0.3 + 1.4 * abs(k - 2), 4 + 1.2 * (5 - k)
        cover = cv2.GaussianBlur(disc, (0, 0), near)
        photo = (150 + 60 * cv2.GaussianBlur(marks, (0, 0), near)) * cover
        photo += (90 + 300 * cv2.GaussianBlur(behind, (0, 0), far)) * (1 - cover) + rng.normal(0, 1, disc.shape)
        photos.append(np.repeat(np.clip(photo, 0, 255).astype(np.uint8)[..., None], 3, 2))
    fused = np.where(disc[..., None] > 0, photos[2], photos[5])
    run = lambda preset: bf.replace_background(photos, fused, preset=preset, near_end=0, use_gpu=False)
    assert run("auto").preset_used == used
    assert run("soft").preset_used == "soft"                      # an explicit choice is kept


def test_places_that_alignment_left_empty_are_not_foreground():
    subject, near, far, below, _above = _ridge(4, 16)
    valid = np.broadcast_to(np.arange(600) > 60, subject.shape)
    token = bf._SCALE.set(0.25)
    try:
        front = bf.near_foreground(subject, np.stack([near, far]) * valid, 0, 1, valid=valid)
    finally:
        bf._SCALE.reset(token)
    assert front[below & valid].mean() > 0.9 and not front[~valid].any()


def test_small_background_at_the_border_is_not_a_hole():
    mask = np.ones((64, 64), bool)
    mask[:16, :16] = mask[40:44, 60:] = mask[30:36, 30:36] = False
    filled = smooth._fill_small_holes(mask, 400)
    assert filled[30:36, 30:36].all()
    assert not filled[:16, :16].any() and not filled[40:44, 60:].any()


@pytest.mark.parametrize("empty_near, empty_far", [(100, 0), (0, 100), (100, 60)])
@pytest.mark.parametrize("in_front", [False, True])
def test_a_border_left_empty_in_one_photo_does_not_decide_what_lies_in_front(empty_near, empty_far, in_front):
    rng = np.random.default_rng(3)
    size, edge = (1000, 1100), 260
    wide = lambda sigma: (lambda n: n / n.std())(cv2.GaussianBlur(rng.standard_normal(size).astype(np.float32), (0, 0), sigma))
    grain = lambda: 0.002 * wide(0.7)
    subject = np.zeros(size, bool)
    subject[:, edge:edge + 200] = True
    scene = 0.4 + 0.03 * wide(25) + (0.1 * wide(18) if in_front else 0)
    near, far = scene + grain(), (cv2.GaussianBlur(scene, (0, 0), 40) if in_front else scene) + grain()
    near[:, :empty_near] = 0
    far[:, :empty_far] = 0
    valid = np.zeros(size, bool)
    valid[:, max(empty_near, empty_far) + 32:] = True
    strip = smooth.near_areas(subject, near, far, 32.0, valid)[:, :edge]
    assert strip.mean() == (1 if in_front else 0)


@pytest.mark.parametrize("near_level, far_level", [(0.2, 0.6), (0.6, 0.2), (0.2, 0.2)])
def test_black_backgrounds_are_not_scaled_by_their_rounded_level(near_level, far_level):
    """In 8 bits the median of a black background is 0 in one photo and 1 in the next."""
    rng = np.random.default_rng(4)
    subject = np.zeros((1000, 1100), bool)
    subject[:, 450:600] = True
    glow = cv2.GaussianBlur(rng.standard_normal(subject.shape).astype(np.float32), (0, 0), 12)
    glow = 10 * np.maximum(glow / glow.std() - 1.2, 0)      # faint, and the same in both photos
    photo = lambda level: np.clip(np.rint(glow + level + 0.6 * rng.standard_normal(subject.shape)), 0, 255).astype(np.float32) / 255
    G = np.stack([photo(near_level), photo(far_level)])
    assert smooth.brightness_levels(G, 1) == pytest.approx([1, 1], abs=0.1)
    assert not bf.near_foreground(subject, G, 0, 1).any()


def _scene(share=0.0):
    """A photo with a dark subject on the left ``share`` of it, and one of it out of focus."""
    rng = np.random.default_rng(5)
    scene = np.full((640, 900), 0.6, np.float32) + 0.2 * cv2.GaussianBlur(rng.standard_normal((640, 900)).astype(np.float32), (0, 0), 8)
    scene[:, :int(share * 900)] -= 0.45
    return scene, cv2.GaussianBlur(scene, (0, 0), 30)


@pytest.mark.parametrize("share, empty", [(0, 0), (0.5, 0), (0.52, 0), (0, 200), (0.4, 200)])
def test_levels_do_not_change_with_focus_or_empty_borders(share, empty):
    sharp, blurred = _scene(share)
    sharp[:, 900 - empty:] = 0
    for brighter in (1, 1.5):
        assert smooth.brightness_levels(np.stack([sharp * brighter, blurred]), 1)[0] == pytest.approx(brighter, rel=0.03)


def test_dark_levels_count_in_16_bits_only():
    linear = np.full((640, 900), 0.017, np.float32)
    G = np.stack([linear * 1.6, linear])
    assert smooth.brightness_levels(G, 1, smooth.DARK)[0] == pytest.approx(1.6)
    assert smooth.brightness_levels(G, 1)[0] == 1
    assert bf._dark_level([np.zeros(1, np.uint16)] * 2) == smooth.DARK
    assert bf._dark_level([np.zeros(1, np.uint16), np.zeros(1, np.uint8)]) == smooth.DARK_8_BIT


def test_an_empty_border_does_not_make_background_subject():
    """The border moves the median of its photo from the bright side of the picture to the dark one."""
    x = np.arange(1000)
    row = np.where(x < 520, 160, 50) + 4 * np.sin(2 * np.pi * x / 18)
    frames = [np.repeat(np.rint(row)[None, :, None], 700, axis=0).repeat(3, axis=2).astype(np.uint8) for _ in range(4)]
    frames[0][:, :24] = 0
    result = bf.replace_background(frames, frames[1], aligned=True, near_end=0, use_gpu=False)
    assert result.subject_fraction < 0.2


@pytest.mark.parametrize("brighter", [1.0, 1.7])
def test_a_photo_that_is_only_brighter_shows_no_subject(brighter):
    rng = np.random.default_rng(5)
    scene = 0.3 + cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 8) * 0.3
    G = np.stack([(scene + rng.normal(0, 0.002, (H, W))) * (brighter if k == 3 else 1) for k in range(N)]).astype(np.float32)
    start = np.zeros((H, W), bool)
    start[STEM] = True
    idx = np.full((H, W), 3, np.uint8)
    levels = smooth.brightness_levels(G, FAR)
    assert np.array_equal(smooth.smooth_subject(start, G, idx, FAR, 6.0, 20, levels=levels), start)


@pytest.mark.parametrize("other_color, grows", [((0.25, 0.5, 0.2), True), ((0.62, 0.6, 0.55), False)])
def test_a_featureless_part_is_followed_as_far_as_its_color_goes(other_color, grows):
    """The upper half of a stem shows some detail and is found; the lower half shows none."""
    stem = np.zeros((H, W), bool)
    stem[:, 130:290] = True
    color = np.empty((H, W, 3), np.float32)
    color[:], color[stem] = other_color, (0.6, 0.6, 0.6)
    upper = stem.copy()
    upper[160:] = False
    found = smooth._continue_by_color(upper, upper, color, 6.0)
    lower = stem.copy()
    lower[:190] = False
    assert found[upper].all() and found[~stem].mean() < 0.02
    assert (found[lower].mean() > 0.5) == grows
