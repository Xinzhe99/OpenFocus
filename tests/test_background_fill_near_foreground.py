"""Auto background with a known focus direction: the near foreground stays
as stacked (core/background_fill.py, core/focus_order.py)."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import core.background_fill as bf
import core.focus_order as focus_order
from core.background_fill import BackgroundFillError, replace_background
from core.focus_order import FocusPosition, focus_near_end
from utils.retouch import RetouchDocument

H, W = 480, 640
N = 7
K_SUBJECT = 3          # the disc is sharp in the middle of the stack
BAND_TOP = int(H * 0.72)


def _band(img, mask):
    g = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_BGR2GRAY)
    band = cv2.GaussianBlur(g, (0, 0), 1.5) - cv2.GaussianBlur(g, (0, 0), 4)
    return float((band[mask] ** 2).mean())


def _scene():
    """Frame 0 is focused nearest.  A textured disc (subject) is sharp in
    frame 3; the far background is bokeh in every frame, least blurred at
    the far end; a textured band across the bottom lies in front of the
    focus range, least blurred at the near end, and covers the background.
    The band carries far more detail than the bokeh, so the frame order
    guessed from the pixels alone comes out backwards."""
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[:H, :W]
    disc = ((xx - W * 0.5) ** 2 + (yy - H * 0.38) ** 2 < 100 ** 2).astype(np.float32)
    near = (yy >= BAND_TOP).astype(np.float32)
    sub_tex = np.clip(150 + 60 * rng.standard_normal((H, W, 3)), 0, 255).astype(np.float32)
    near_tex = cv2.GaussianBlur(rng.standard_normal((H, W, 3)).astype(np.float32), (0, 0), 1.5)
    near_tex = np.clip(110 + 150 * near_tex, 0, 255)
    near_tex[..., 1] *= 1.2
    bg_tex = cv2.GaussianBlur(rng.standard_normal((H, W, 3)).astype(np.float32), (0, 0), 1.2)
    bg_tex = np.clip(80 + 120 * bg_tex, 0, 255)
    frames, sharp = [], []
    for k in range(N):
        ss = 0.3 + 1.4 * abs(k - K_SUBJECT)
        sn = 6.0 + 1.6 * k                       # in front: least blurred at the near end
        sb = 6.0 + 0.6 * (N - 1 - k)             # behind: bokeh, least blurred at the far end
        b = cv2.GaussianBlur(bg_tex, (0, 0), sb)
        mn = cv2.GaussianBlur(near, (0, 0), sn)[..., None]
        b = cv2.GaussianBlur(near_tex, (0, 0), sn) * mn + b * (1 - mn)
        m = cv2.GaussianBlur(disc, (0, 0), ss)[..., None]
        f = cv2.GaussianBlur(sub_tex, (0, 0), ss) * m + b * (1 - m) + rng.normal(0, 2.0, (H, W, 3))
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
        g = cv2.cvtColor(f.astype(np.float32), cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(g, cv2.CV_32F)
        sharp.append(cv2.GaussianBlur(lap * lap, (0, 0), 4))
    best = np.argmax(np.stack(sharp), axis=0)
    fused = np.take_along_axis(np.stack(frames), best[None, ..., None], axis=0)[0]
    return frames, fused, disc > 0


@pytest.fixture(scope="module")
def scene():
    return _scene()


@pytest.fixture(scope="module")
def known(scene):
    frames, fused, _ = scene
    return replace_background(frames, fused, preset="soft", near_end=0)


def _near_rows():
    mask = np.zeros((H, W), bool)
    mask[BAND_TOP + 30:] = True
    return mask


def test_known_direction_overrides_the_guessed_far_end(scene, known):
    frames, fused, _ = scene
    guessed = replace_background(frames, fused, preset="soft")
    assert guessed.far_end == 0              # the near band fools the pixel guess
    assert known.far_end == N - 1
    reversed_known = replace_background(frames[::-1], fused, preset="soft", near_end=N - 1)
    assert reversed_known.far_end == 0


def test_near_foreground_stays_as_stacked(scene, known):
    frames, fused, _ = scene
    rows = _near_rows()
    assert _band(known.image, rows) > 0.9 * _band(fused, rows)
    np.testing.assert_allclose(known.image[rows].astype(np.float32).mean(),
                               fused[rows].astype(np.float32).mean(), atol=1.0)


def test_background_behind_is_still_replaced(scene, known):
    frames, fused, disc = scene
    behind = np.zeros((H, W), bool)
    behind[:int(H * 0.12)] = True
    behind &= cv2.dilate(disc.astype(np.uint8), np.ones((121, 121), np.uint8)) == 0
    assert not np.array_equal(known.image[behind], fused[behind])


def test_without_a_direction_the_near_foreground_is_replaced(scene):
    frames, fused, _ = scene
    guessed = replace_background(frames, fused, preset="soft")
    rows = _near_rows()
    assert not np.array_equal(guessed.image[rows], fused[rows])


def test_soft_frame_is_judged_on_the_background_behind(scene, known):
    # The near band is a large share of what is not subject, so the
    # blurriest frame is judged on the bokeh behind alone: near the near end.
    assert known.background_frame < K_SUBJECT


def test_small_near_foreground_patches_do_not_move_the_soft_frame(scene, monkeypatch):
    frames, fused, _ = scene
    monkeypatch.setattr(bf, "NEAR_FOREGROUND_CURVE_SHARE", 1.0)
    unaffected = replace_background(frames, fused, preset="soft", near_end=0)
    guessed = replace_background(frames, fused, preset="soft")
    assert unaffected.background_frame == guessed.background_frame


def test_near_end_must_be_an_end(scene):
    frames, fused, _ = scene
    with pytest.raises(BackgroundFillError):
        replace_background(frames, fused, near_end=2)


def _om(steps):
    positions = {f"f{i}.ORF": FocusPosition(f"f{i}.ORF", step, near_step=20000, infinity_step=0)
                 for i, step in enumerate(steps)}
    return positions


def test_focus_near_end_from_om_focus_steps(monkeypatch):
    # Larger steps are nearer (near_step > infinity_step).
    steps = [18216, 17997, 17778, 17559, 17121, 16902]
    positions = _om(steps)
    monkeypatch.setattr(focus_order, "read_om_system_focus", positions.get)
    paths = list(positions)
    assert focus_near_end(paths) == 0
    assert focus_near_end(paths[::-1]) == len(paths) - 1


def test_focus_near_end_tolerates_a_mid_depth_shot_inside_the_stack(monkeypatch):
    # OM SYSTEM shot 1 is taken mid-depth; ordered by step it sits mid-stack.
    steps = [18216, 17997, 17778, 17400, 17559, 17121, 16902]
    positions = _om(steps)
    monkeypatch.setattr(focus_order, "read_om_system_focus", positions.get)
    assert focus_near_end(list(positions)) == 0


def test_focus_near_end_refuses_a_mid_depth_end_frame(monkeypatch):
    # Name order: the mid-depth shot 1 comes first, so frame 0 is not nearest.
    steps = [17400, 18216, 17997, 17778, 17559, 17121, 16902]
    positions = _om(steps)
    monkeypatch.setattr(focus_order, "read_om_system_focus", positions.get)
    assert focus_near_end(list(positions)) is None


def test_focus_near_end_needs_known_direction_and_steps(monkeypatch):
    unknown = {f"f{i}.ORF": FocusPosition(f"f{i}.ORF", s) for i, s in enumerate([3, 2, 1])}
    monkeypatch.setattr(focus_order, "read_om_system_focus", unknown.get)
    monkeypatch.setattr(focus_order, "_read_with_exiftool", lambda paths: [])
    assert focus_near_end(list(unknown)) is None
    missing = {"a.ORF": FocusPosition("a.ORF", None, 20000, 0), "b.ORF": FocusPosition("b.ORF", 5, 20000, 0)}
    monkeypatch.setattr(focus_order, "read_om_system_focus", missing.get)
    assert focus_near_end(list(missing)) is None
    assert focus_near_end(["only.ORF"]) is None


def test_retouch_reads_the_direction_only_for_matching_sources(monkeypatch):
    monkeypatch.setattr(focus_order, "focus_near_end", lambda paths: 0)
    frames = [SimpleNamespace(name="a.ORF"), SimpleNamespace(name="b.ORF")]
    doc = SimpleNamespace(frames=frames,
                          context=SimpleNamespace(source_paths=("/x/a.ORF", "/x/b.ORF")))
    assert RetouchDocument._focus_near_end(doc) == 0
    doc.context.source_paths = ("/x/b.ORF", "/x/a.ORF")          # not these frames
    assert RetouchDocument._focus_near_end(doc) is None
    doc.context.source_paths = ("/x/a.ORF",)                     # frame count differs
    assert RetouchDocument._focus_near_end(doc) is None
    doc.context.source_paths = ()
    assert RetouchDocument._focus_near_end(doc) is None


def _retouch(scene):
    from core.render_context import build_render_context
    frames, fused, _ = scene
    names = [f"f{i}.ORF" for i in range(len(frames))]
    context = build_render_context(frames, fused, filenames=names, algorithm="test",
                                   source_paths=[f"/stack/{name}" for name in names])
    return RetouchDocument(fused, context)


def test_retouch_records_the_direction_and_replays_it(scene, tmp_path, monkeypatch):
    monkeypatch.setattr(focus_order, "focus_near_end", lambda paths: 0)
    doc = _retouch(scene)
    doc.initialize_checkpoint()
    assert doc.auto_background("soft", True) == "committed"
    assert doc.background_fill.far_end == N - 1
    assert doc._operations[-1]["near_end"] == 0
    path = tmp_path / "history.json"
    doc.save_checkpoint(str(path))
    # The sources are gone by replay time: the recorded direction is used.
    monkeypatch.setattr(focus_order, "focus_near_end", lambda paths: None)
    fresh = _retouch(scene)
    fresh.initialize_checkpoint()
    fresh.load_checkpoint(str(path))
    assert np.array_equal(fresh.working, doc.working)


def test_cli_depth_paths_follow_every_frame_reversal():
    from core.cli import _depth_order_paths
    paths = ["a.ORF", "b.ORF", "c.ORF"]
    args = SimpleNamespace(_stack_paths=paths, _alignment_reversed=False)
    assert _depth_order_paths(args, 3, False) == paths
    assert _depth_order_paths(args, 3, True) == paths[::-1]          # --sort desc in fusion
    args._alignment_reversed = True                                   # --align openfocus --sort desc
    assert _depth_order_paths(args, 3, False) == paths[::-1]
    assert _depth_order_paths(args, 3, True) == paths
    assert _depth_order_paths(args, 2, False) is None                 # frame count differs
    assert _depth_order_paths(SimpleNamespace(), 3, False) is None



def _edge_gap_stack():
    """Half-size gray frames: frame 0 (nearest) shows a textured band across
    the bottom in front of the focus range, with smooth notches (a blurred
    leaf) open to the bottom edge and to the subject; frame 1 (far) is
    smooth everywhere.  Each notch is well under 1 % of the image and too
    wide for the mask's closing to bridge."""
    rng = np.random.default_rng(5)
    h, w = 480, 640
    tex = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 2.0)
    near = np.full((h, w), 0.4, np.float32)
    band = np.zeros((h, w), bool)
    band[300:] = True
    near[band] += 0.3 * tex[band]
    near[440:, 100:160] = 0.4                   # notch open to the bottom edge
    near[300:340, 500:550] = 0.4                # notch open to the subject
    sub_half = np.zeros((h, w), bool)
    sub_half[80:300, 480:600] = True            # subject standing on the band
    sub_half[150:200, 500:540] = False          # background the subject alone encloses
    far = np.full((h, w), 0.4, np.float32)
    G = np.stack([near, far]) + rng.normal(0, 0.003, (2, h, w)).astype(np.float32)
    return G, sub_half


def test_near_foreground_fills_small_gaps_at_the_border_and_subject():
    G, sub_half = _edge_gap_stack()
    open_gaps = bf.near_foreground(sub_half, G, 0, 1, max_gap=0)
    assert not open_gaps[460:, 120:140].any()   # left open without the gap fill
    assert not open_gaps[308:318, 515:532].any()
    front = bf.near_foreground(sub_half, G, 0, 1)
    assert front[440:, 100:160].all()           # bottom-edge notch kept as stacked
    assert front[300:340, 500:550].all()        # notch beside the subject too
    assert not front[:240, :400].any()          # open background is not
    assert not front[150:200, 500:540].any()    # nor a hole in the subject
    assert not (front & sub_half).any()
