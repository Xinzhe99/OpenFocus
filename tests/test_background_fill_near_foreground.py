"""Auto background with a known focus direction: the near foreground stays
as stacked (core/background_fill.py, core/focus_order.py)."""
import json
import subprocess
from contextlib import nullcontext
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


def test_small_result_keeps_near_foreground_at_the_production_scale(scene, monkeypatch):
    monkeypatch.setattr(bf, "SCALE_OVERRIDE", None)
    frames, fused, _ = scene
    options = dict(preset="sharp", near_end=0, clean=False, use_gpu=False)
    protected = replace_background(frames, fused, **options)
    monkeypatch.setattr(bf, "near_foreground", lambda sub, *args, **kwargs: np.zeros_like(sub))
    without_foreground = replace_background(frames, fused, **options)
    rows = _near_rows()
    retained = np.all(protected.image[rows] == fused[rows], axis=1).mean()
    unprotected = np.all(without_foreground.image[rows] == fused[rows], axis=1).mean()
    assert retained > 0.9
    assert retained > unprotected + 0.15


@pytest.mark.parametrize("explicit", [False, True])
def test_aligned_padding_is_excluded_from_the_end_comparison(scene, monkeypatch, explicit):
    frames, fused, _ = scene
    frames = list(frames)
    frames[0] = frames[0].copy()
    frames[-1] = frames[-1].copy()
    frames[0][:, :53] = 0
    frames[-1][:, -53:] = 0
    original = bf.near_foreground
    captured = {}

    def detect(*args, valid, **kwargs):
        captured["valid"] = valid
        captured["front"] = original(*args, valid=valid, **kwargs)
        return captured["front"].copy()

    monkeypatch.setattr(bf, "near_foreground", detect)
    masks = None
    if explicit:
        masks = [None] * N
        masks[0] = np.any(frames[0], axis=2)
        masks[-1] = np.any(frames[-1], axis=2)
    replace_background(frames, fused, preset="sharp", near_end=0, aligned=not explicit,
                       valid_masks=masks, clean=False, use_gpu=False)
    valid, front = captured["valid"], captured["front"]
    assert not valid[:, :27].any()
    assert not valid[:, -27:].any()
    assert not front[:, :59].any()            # padding and its blur support
    assert not front[:, -59:].any()
    assert front[BAND_TOP // 2 + 20:, 59:-59].any()


def test_clean_correction_follows_the_foreground_feather(scene, monkeypatch):
    frames, fused, _ = scene
    measured = {}

    def front_mask(sub, *args, **kwargs):
        front = np.zeros_like(sub)
        front[:, :W // 4] = True
        measured["front"] = front
        return front

    def correction(fz, est, sub, *args):
        measured["sub"] = sub
        return np.full_like(fz, 30 * 257)

    monkeypatch.setattr(bf, "near_foreground", front_mask)
    monkeypatch.setattr(bf, "clean_edges", correction)
    options = dict(preset="sharp", near_end=0, use_gpu=False)
    faithful = replace_background(frames, fused, clean=False, **options)
    clean = replace_background(frames, fused, clean=True, **options)
    feather = 1 - cv2.resize(cv2.GaussianBlur(measured["front"].astype(np.float32),
                                              (0, 0), 3.0), (W, H))
    transition = (feather > 0.15) & (feather < 0.85) & ~measured["sub"]
    assert transition.any()
    delta = clean.image.astype(np.float32) - faithful.image
    expected = np.repeat((30 * feather[transition])[:, None], 3, axis=1)
    np.testing.assert_allclose(delta[transition], expected, atol=1.05)
    assert not delta[feather == 0].any()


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


@pytest.mark.parametrize("endpoint", [True, 2, 0.0])
def test_near_end_must_be_an_end(scene, endpoint):
    frames, fused, _ = scene
    with pytest.raises(BackgroundFillError):
        replace_background(frames, fused, near_end=endpoint)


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


def test_focus_near_end_requires_a_true_far_endpoint(monkeypatch):
    positions = _om([9, 8, 7, 6, 5, 4, 3, 2, 1, 4])
    monkeypatch.setattr(focus_order, "read_om_system_focus", positions.get)
    paths = list(positions)
    assert focus_near_end(paths) is None
    assert focus_near_end(paths[::-1]) is None


def test_focus_near_end_accepts_tied_focus_extrema(monkeypatch):
    positions = _om([5, 5, 5, 5, 5, 2, 2])
    monkeypatch.setattr(focus_order, "read_om_system_focus", positions.get)
    paths = list(positions)
    assert focus_near_end(paths) == 0
    assert focus_near_end(paths[::-1]) == len(paths) - 1
    # True extrema with no strong trend are still ambiguous.
    positions = _om([5, 2, 2, 5, 2, 5, 5, 2])
    monkeypatch.setattr(focus_order, "read_om_system_focus", positions.get)
    assert focus_near_end(list(positions)) is None


def test_focus_near_end_needs_known_direction_and_steps(monkeypatch):
    unknown = {f"f{i}.ORF": FocusPosition(f"f{i}.ORF", s) for i, s in enumerate([3, 2, 1])}
    monkeypatch.setattr(focus_order, "read_om_system_focus", unknown.get)
    monkeypatch.setattr(focus_order, "_read_with_exiftool", lambda paths, **kwargs: [])
    assert focus_near_end(list(unknown)) is None
    missing = {"a.ORF": FocusPosition("a.ORF", None, 20000, 0), "b.ORF": FocusPosition("b.ORF", 5, 20000, 0)}
    monkeypatch.setattr(focus_order, "read_om_system_focus", missing.get)
    assert focus_near_end(list(missing)) is None
    assert focus_near_end(["only.ORF"]) is None


def _exiftool_output(monkeypatch, payload):
    def start(*args, **kwargs):
        if isinstance(payload, Exception):
            raise payload
        return nullcontext(SimpleNamespace(communicate=lambda **kw: (payload, None),
                                           poll=lambda: 0, returncode=0))

    monkeypatch.setattr(focus_order.shutil, "which", lambda name: name)
    monkeypatch.setattr(focus_order.subprocess, "Popen", start)


def test_exiftool_supplies_direction_when_native_steps_have_no_direction(monkeypatch):
    paths = ["a.ORF", "b.ORF", "c.ORF"]
    native = {path: FocusPosition(path, step) for path, step in zip(paths, (8, 4, 2))}
    monkeypatch.setattr(focus_order, "read_om_system_focus", native.get)
    records = [{"SourceFile": path, "FocusDistance": distance}
               for path, distance in reversed(list(zip(paths, (0.4, 0.45, 0.5))))]
    _exiftool_output(monkeypatch, json.dumps(records).encode("utf-8"))
    assert focus_near_end(paths) == 0
    assert focus_near_end(paths[::-1]) == 2
    assert focus_order.order_by_focus(paths[::-1])[0] == paths


@pytest.mark.parametrize("payload", [b"\xff", b"null", OSError("missing executable")])
def test_metadata_probe_gracefully_falls_back_on_process_or_decoding_failure(monkeypatch, payload):
    paths = ["a.ORF", "b.ORF"]
    monkeypatch.setattr(focus_order, "read_om_system_focus", lambda path: None)
    _exiftool_output(monkeypatch, payload)
    assert focus_near_end(paths) is None
    assert focus_order.order_by_focus(paths) == (paths, None)


def test_retouch_reads_the_direction_only_for_matching_sources(monkeypatch):
    monkeypatch.setattr(focus_order, "focus_near_end", lambda paths, **kwargs: 0)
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


@pytest.mark.parametrize("version, near_end", [(2, 0), (1, 0), (1, None)])
def test_retouch_replays_background_without_live_focus_metadata(scene, tmp_path, monkeypatch,
                                                               version, near_end):
    monkeypatch.setattr(focus_order, "focus_near_end", lambda paths, **kwargs: near_end)
    doc = _retouch(scene)
    doc.initialize_checkpoint()
    assert doc.auto_background("soft", True) == "committed"
    if near_end is not None:
        assert doc.background_fill.far_end == N - 1
    assert doc._operations[-1].get("near_end") == near_end
    path = tmp_path / "history.json"
    if version == 1:
        from utils.retouch_checkpoint import provenance
        record = {"version": 1, **provenance(doc), "operations": doc._operations,
                  "cursor": 1, "undo_count": 1, "redo_count": 0,
                  "max_strokes": 100, "max_bytes": doc.history.max_bytes}
        path.write_text(json.dumps(record), encoding="utf-8")
    else:
        doc.save_checkpoint(str(path))

    def unexpected_probe(*args, **kwargs):
        pytest.fail("checkpoint replay read live focus metadata")

    monkeypatch.setattr(focus_order, "focus_near_end", unexpected_probe)
    fresh = _retouch(scene)
    fresh.initialize_checkpoint()
    fresh.load_checkpoint(str(path))
    assert np.array_equal(fresh.working, doc.working)


def test_retouch_cancels_a_pending_exiftool_probe(scene, monkeypatch):
    cancelled = False
    waits = []

    class Process:
        returncode = None

        def communicate(self, timeout=None):
            nonlocal cancelled
            waits.append(timeout)
            if self.returncode is None:
                cancelled = True
                raise subprocess.TimeoutExpired("exiftool", timeout)
            return b"", None

        def poll(self):
            return self.returncode

        def kill(self):
            self.returncode = -1

    process = Process()
    monkeypatch.setattr(focus_order.shutil, "which", lambda name: name)
    monkeypatch.setattr(focus_order.subprocess, "Popen", lambda *a, **kw: nullcontext(process))
    doc = _retouch(scene)
    assert doc.auto_background(cancelled=lambda: cancelled) == "cancelled"
    assert len(waits) == 2 and 0 < waits[0] <= 0.1 and waits[1] is None
    assert process.returncode == -1
    assert not doc.can_undo
    np.testing.assert_array_equal(doc.working, doc.base)


@pytest.mark.parametrize("method, alignment, sort", [
    ("openfocus_b", "none", "asc"), ("openfocus_b", "none", "desc"),
    ("openfocus_b", "openfocus", "desc"), ("dct", "none", "asc"),
])
def test_cli_auto_background_uses_loaded_order(tmp_path, monkeypatch, method, alignment, sort):
    from core import cli, multi_focus_fusion, registration
    from core.source_frames import resolve_frame
    from utils.image_utils import imwrite_auto

    paths = [str(tmp_path / name) for name in ("z.png", "a.png", "m.png")]
    values = [90, 60, 30]
    for path, value in zip(paths, values):
        assert imwrite_auto(path, np.full((64, 64, 3), value, np.uint8))
    positions = {path: FocusPosition(path, value, near_step=100, infinity_step=0)
                 for path, value in zip(paths, values)}
    monkeypatch.setattr(focus_order, "read_om_system_focus", positions.get)
    monkeypatch.setattr(multi_focus_fusion.MultiFocusFusion, "fuse",
                        lambda self, *, input_source, **kwargs: resolve_frame(input_source[0]))
    monkeypatch.setattr(registration.ImageRegistration, "process",
                        lambda self, images, **kwargs: images)
    observed = []

    def replace(frames, fused, *, near_end, **kwargs):
        order = [int(resolve_frame(frame)[0, 0, 0]) for frame in frames]
        observed.append((order, near_end))
        return SimpleNamespace(image=fused, changed=True, background_frame=0,
                               preset_used="sharp", subject_fraction=0.2)

    monkeypatch.setattr(bf, "replace_background", replace)
    assert cli.run_cli(["-i", *paths, "-o", str(tmp_path / "result.png"), "--cpu",
                        "-m", method, "--align", alignment, "--sort", sort,
                        "--auto-background", "sharp"]) == cli.EXIT_OK
    expected = (values[::-1], 2) if sort == "desc" else (values, 0)
    assert observed == [expected]


@pytest.mark.parametrize("lazy", [False, True])
def test_cli_multipage_inputs_keep_a_path_per_loaded_frame(tmp_path, lazy):
    import tifffile
    from core.cli import _load_images

    stack = str(tmp_path / "stack.tif")
    with tifffile.TiffWriter(stack) as writer:
        for value in (64, 128):
            writer.write(np.full((64, 64, 3), value, np.uint8), photometric="rgb")
    still = str(tmp_path / "still.png")
    assert cv2.imwrite(still, np.full((64, 64, 3), 192, np.uint8))
    loaded_paths = []
    frames = _load_images([stack, still], lazy=lazy, loaded_paths=loaded_paths)
    assert len(frames) == len(loaded_paths) == 3
    assert loaded_paths == [stack, stack, still]
    assert focus_near_end(loaded_paths) is None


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
    sub_half[350:425, 275:385] = True          # subject surrounded by the band
    sub_half[375:400, 305:355] = False
    near[350:425, 275:385] = 0.4
    far = np.full((h, w), 0.4, np.float32)
    G = np.stack([near, far]) + rng.normal(0, 0.003, (2, h, w)).astype(np.float32)
    return G, sub_half


@pytest.mark.parametrize("scale", [1.0, 2 * 640 / bf.REFERENCE_LONG_SIDE])
def test_near_foreground_fills_small_gaps_at_the_border_and_subject(scale):
    G, sub_half = _edge_gap_stack()
    token = bf._SCALE.set(scale)
    try:
        open_gaps = bf.near_foreground(sub_half, G, 0, 1, max_gap=0)
        front = bf.near_foreground(sub_half, G, 0, 1)
    finally:
        bf._SCALE.reset(token)
    assert not open_gaps[460:, 120:140].any()   # left open without the gap fill
    assert not open_gaps[308:318, 515:532].any()
    assert front[440:, 100:160].all()           # bottom-edge notch kept as stacked
    assert front[300:340, 500:550].all()        # notch beside the subject too
    assert not front[:240, :400].any()          # open background is not
    assert not front[150:200, 500:540].any()    # nor a hole in the subject
    assert not front[375:400, 305:355].any()    # even when foreground surrounds the subject
    assert not (front & sub_half).any()
