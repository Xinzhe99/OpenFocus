"""The RAW look reaches exactly the RAW photos on every route that loads, resets, queues or inspects a stack."""
import cv2
import numpy as np
import pytest

from core.raw_develop import RawDevelopSettings, icc_profile_for_output_color
from core.raw_look import finish_raw_look, frame_look, is_raw_look, raw_look_profile
from core.watch_folder import StackCandidate, WatchFolderConfig, _default_render_stack
from utils.image_utils import srgb_icc_profile
from utils.linear_dng import LinearDNGMetadata, write_linear_dng

LOOK, SRGB = raw_look_profile(), srgb_icc_profile()
SIDE = 128


def _texture(seed=3, low=6000, high=52000):
    noise = np.random.default_rng(seed).integers(low, high, (SIDE, SIDE, 3))
    return cv2.GaussianBlur(noise.astype(np.uint16), (3, 3), 0)


def _dng(path, pixels):
    meta = LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132), (-0.4759, 1.2711, 0.2275), (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667), "Example", "Example Camera")
    write_linear_dng(path, pixels, meta)
    return str(path)


def _png(path, pixels):
    assert cv2.imwrite(str(path), pixels)
    return str(path)


def _watch(tmp_path, paths, *, develop=RawDevelopSettings(), **options):
    from PIL import Image
    candidate = StackCandidate("s", "s", str(tmp_path), tuple(paths), "sig")
    options = {"fusion_method": "openfocus_b", "alignment_method": "none", "use_gpu": False, "tile_enabled": False, **options}
    product = _default_render_stack(
        candidate, WatchFolderConfig(str(tmp_path), str(tmp_path / "out"), raw_develop=develop.to_dict(), **options), lambda: False)
    path = getattr(product, "path", product)
    with Image.open(path) as saved:
        profile = saved.info.get("icc_profile", b"")
    return cv2.imread(path, cv2.IMREAD_UNCHANGED), profile


@pytest.mark.parametrize("method", ["openfocus_b", "guided_filter"])
def test_watch_folder_leaves_photos_alone_beside_an_unreadable_raw(tmp_path, method):
    pytest.importorskip("rawpy")
    photos = [_png(tmp_path / f"{i}.png", _texture()) for i in range(2)]
    plain, plain_profile = _watch(tmp_path, photos, fusion_method=method)
    broken = tmp_path / "broken.cr2"
    broken.write_bytes(b"not a raw file")
    beside, profile = _watch(tmp_path, [*photos, str(broken)], fusion_method=method)
    assert np.array_equal(beside, plain) and profile == plain_profile


@pytest.mark.parametrize("develop", [RawDevelopSettings(), RawDevelopSettings(auto_bright=True), RawDevelopSettings(output_color="prophoto")])
def test_watch_folder_develops_only_the_raw_photos_of_a_mixed_stack(tmp_path, develop):
    pytest.importorskip("rawpy")
    from core.fusion_color import plan_fusion_colors
    from core.image_loader import ImageStackLoader
    from core.multi_focus_fusion import MultiFocusFusion
    from core.raw_develop import override_raw_develop_settings
    from utils.image_utils import prepare_fusion_input, quantize_fuse_output
    paths = [_png(tmp_path / "a.png", _texture()), _dng(tmp_path / "b.dng", np.full((SIDE, SIDE, 3), 9000, np.uint16))]
    with override_raw_develop_settings(develop):
        loader = ImageStackLoader()
        assert loader.load_from_filepaths(paths)[0]
        plan = plan_fusion_colors(loader.images, loader.source_icc_profiles)
        frames, deep = prepare_fusion_input(plan.apply(loader.images))
        expected = quantize_fuse_output(
            MultiFocusFusion(algorithm="openfocus_b", use_gpu=False, tile_enabled=False).fuse(frames), deep)
    mixed, profile = _watch(tmp_path, paths, develop=develop)
    assert np.array_equal(mixed, expected) and profile == plan.output_profile
    if develop.output_color == "srgb":
        assert np.abs(mixed.astype(int) - _texture()).mean() < 400


def test_watch_folder_streams_no_mixed_stack():
    from core.watch_folder import _watch_stream_eligible
    config = WatchFolderConfig("in", "out", fusion_method="openfocus_b")
    frames = [np.zeros((1200, 1200, 3), np.uint16)] * 2
    assert not _watch_stream_eligible(config, frames, ("openfocus",), object())


def test_watch_folder_gives_a_raw_stack_the_look_once(tmp_path):
    pytest.importorskip("rawpy")
    from core.image_loader import _read_raw
    pixels = _texture(high=30000)
    paths = [_dng(tmp_path / f"{i}.dng", pixels) for i in range(2)]
    wide = icc_profile_for_output_color("prophoto")
    for changes, look, stored in (({}, LOOK, SRGB), ({"auto_bright": True}, SRGB, SRGB), ({"output_color": "prophoto"}, wide, wide)):
        develop = RawDevelopSettings(**changes)
        result, profile = _watch(tmp_path, paths, develop=develop)
        expected = finish_raw_look(_read_raw(paths[0], settings=develop), look)
        assert np.abs(result.astype(int) - expected).mean() < 250 and profile == stored


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    pytest.importorskip("rawpy")
    from core.raw_develop import save_raw_develop_settings
    from tests.test_control_channel import _destroy_main_window, _new_main_window
    main = _new_main_window(qapp, tmp_path, monkeypatch)
    monkeypatch.setattr("controllers.source_manager._confirm_dialog", lambda *_a, **_k: True)
    save_raw_develop_settings(RawDevelopSettings())
    try:
        yield main
    finally:
        _destroy_main_window(qapp, main)


def _load(window, paths):
    from PyQt6.QtWidgets import QApplication
    from tests._support import wait_until
    window.source_manager._start_load_worker(filepaths=list(paths))
    assert wait_until(lambda: window.source_manager._load_worker is None and len(window.raw_images) == len(paths),
                      timeout=20, qapp=QApplication.instance())


def _develop(window, **changes):
    """Accept the real dialog with other settings."""
    from dialogs.raw_develop import RawDevelopDialog
    dialog = RawDevelopDialog(window, initial_settings=RawDevelopSettings(**changes))
    dialog._apply()
    assert dialog.result()


def _assert_profiles_fit(window):
    for frame, profile in zip(window.raw_images, window.image_icc_profiles, strict=True):
        if frame.path.endswith(".dng"):
            assert profile == (frame_look(frame) or SRGB)
        else:
            assert not is_raw_look(profile)


@pytest.mark.parametrize("before, after", [(False, True), (True, False)])
def test_reset_stack_keeps_the_present_raw_settings(window, tmp_path, before, after):
    paths = [_dng(tmp_path / "a.dng", _texture()), _png(tmp_path / "b.png", _texture()), _dng(tmp_path / "c.dng", _texture(4))]
    _develop(window, auto_bright=before)
    _load(window, paths)
    window.file_list.setCurrentRow(2)
    window.source_manager.delete_selected_source_images()
    assert len(window.raw_images) == 2
    removed = window.source_manager._stack_baseline["images"][2]
    _develop(window, auto_bright=after)
    assert removed.preview is None, "a preview of the old settings would come back with the photo"
    window.source_manager.reset_current_stack()
    assert [frame.path for frame in window.raw_images] == paths
    _assert_profiles_fit(window)
    assert is_raw_look(window.image_icc_profiles[0]) is before


@pytest.mark.parametrize("after", [True, False])
def test_undo_and_redo_keep_the_present_raw_settings(window, tmp_path, after):
    paths = [_dng(tmp_path / f"{i}.dng", _texture(i)) for i in range(3)]
    _develop(window, auto_bright=not after)
    _load(window, paths)
    window.file_list.setCurrentRow(2)
    window.source_manager.delete_selected_source_images()
    _develop(window, auto_bright=after)
    window.undo()
    assert len(window.raw_images) == 3
    _assert_profiles_fit(window)
    _develop(window, auto_bright=not after)
    window.redo()
    assert len(window.raw_images) == 2
    _assert_profiles_fit(window)


def _run_queued(window, change, **job):
    """Queue a job, change something, and then let the queue run."""
    from PyQt6.QtWidgets import QApplication
    from tests._support import wait_until
    window.render_queue.pause()
    job_id = window.enqueue_render_job(interactive=False, **job)
    change()
    window.render_queue.resume()
    item = window.render_queue.get_job(job_id)
    wait_until(lambda: item.status in ("completed", "failed", "cancelled"), timeout=60, qapp=QApplication.instance())
    assert item.status == "completed", (item.status, item.error_message)
    return next(record for _, _, record in window.output_manager._iter_rows() if record.output_id == item.result_output_id)


def _assert_crop_fits(record):
    for frame, profile in zip(record.aligned_frames, record.frame_icc_profiles, strict=True):
        assert profile == (frame_look(frame) or SRGB)
    assert record.icc_profile == record.frame_icc_profiles[0]


def test_queued_render_keeps_the_look_of_its_own_settings(window, tmp_path):
    _load(window, [_dng(tmp_path / f"{i}.dng", _texture(i)) for i in range(2)])
    job = {"method": "guided_filter", "align_method": "none"}
    record = _run_queued(window, lambda: _develop(window, auto_bright=True), **job)
    assert is_raw_look(record.icc_profile) and not any(map(is_raw_look, window.image_icc_profiles))
    record = _run_queued(window, lambda: _develop(window), **job)
    assert record.icc_profile == SRGB


def test_cropped_stacks_keep_profiles_that_fit_their_pixels(window, tmp_path):
    from core.algorithms import CROP_ONLY_ALIGNMENT
    _load(window, [_dng(tmp_path / f"{i}.dng", _texture(i)) for i in range(2)])
    record = window.output_manager.center_crop_stack()
    queued = _run_queued(window, lambda: _develop(window, auto_bright=True), align_method=CROP_ONLY_ALIGNMENT)
    for auto in (True, False):
        _develop(window, auto_bright=auto)
        _assert_crop_fits(record)
        _assert_crop_fits(queued)
        assert is_raw_look(record.icc_profile) is not auto and is_raw_look(queued.icc_profile)


@pytest.mark.parametrize("before", [False, True])
def test_aligned_photos_that_were_kept_keep_their_look(window, tmp_path, before):
    """An alignment after a fusion takes over its aligned photos; their pixels do not follow the RAW settings."""
    from PyQt6.QtWidgets import QApplication
    from core.raw_look import pixel_look
    from core.source_frames import RetainedFrame, resolve_frame
    from tests._support import wait_until

    def render(method):
        manager, count = window.render_manager, window.output_list.count()
        window.set_fusion_method(method)
        assert manager.start_render(interactive=False, confirmed=True)
        assert wait_until(lambda: window.output_list.count() > count and not (manager.worker and manager.worker.isRunning()),
                          timeout=60, qapp=QApplication.instance())
        return window.output_manager.record_for_item(window.output_list.currentItem())

    _develop(window, auto_bright=before)
    scene = cv2.resize(_texture(), (512, 512), interpolation=cv2.INTER_CUBIC)
    _load(window, [_dng(tmp_path / f"{i}.dng", np.roll(scene, (2 * i, 3 * i), (0, 1))) for i in range(2)])
    window.set_alignment_method("openfocus")
    render("openfocus_b")
    record = render("none")
    assert any(isinstance(getattr(frame, "source", frame), RetainedFrame) or isinstance(frame, RetainedFrame) for frame in record.aligned_frames)
    pixels = [np.array(resolve_frame(frame)) for frame in record.aligned_frames]
    looks = [pixel_look(frame, profile) for frame, profile in zip(record.aligned_frames, record.frame_icc_profiles, strict=True)]
    assert [is_raw_look(look) for look in looks] == [not before] * 2
    _develop(window, auto_bright=not before)
    for frame, profile, was, look in zip(record.aligned_frames, record.frame_icc_profiles, pixels, looks, strict=True):
        np.testing.assert_array_equal(resolve_frame(frame), was)
        assert pixel_look(frame, profile) == look and is_raw_look(profile) is not before
    assert is_raw_look(record.icc_profile) is not before


def test_settings_changed_while_a_stack_loads_reach_its_profiles(window, tmp_path):
    from PyQt6.QtWidgets import QApplication
    from tests._support import wait_until
    path = _dng(tmp_path / "a.dng", _texture())
    window.source_manager._start_load_worker(filepaths=[path])
    window.source_manager._load_worker.wait(20000)
    _develop(window, auto_bright=True)
    wait_until(lambda: window.raw_images, timeout=20, qapp=QApplication.instance())
    _assert_profiles_fit(window)


def _show_result(window, image, profile):
    from controllers.output_manager import OUTPUT_RECORD_ROLE, OutputRecord
    record = OutputRecord.create(image, "result")
    record.icc_profile = profile
    window.fusion_results, window.fusion_result = [image], image
    window.output_list.clear()
    window.output_list.addItem("result")
    window.output_list.item(0).setData(OUTPUT_RECORD_ROLE, record)
    window.output_list.setCurrentRow(0)
    return record


def _region(window, rect):
    """The pixels that the real region worker hands to the result view at 100 %."""
    from PyQt6.QtWidgets import QApplication
    from tests._support import wait_until
    from ui.qt_image_utils import pixmap_to_cv2
    view, manager, shown = window.lbl_result_img, window.output_manager, []
    place, view.set_source_region = view.set_source_region, lambda pixmap, *_a, **_k: shown.append(pixmap_to_cv2(pixmap))
    try:
        manager._request_registration_region(manager._registration_region_key, ("view", 1, rect, rect[2:]))
        wait_until(lambda: shown, timeout=20, qapp=QApplication.instance())
    finally:
        view.set_source_region = place
    return shown[0][..., :3]


@pytest.mark.parametrize("managed", [True, False])
@pytest.mark.parametrize("profile", [LOOK, SRGB])
@pytest.mark.parametrize("decoration", ["none", "scale_bar", "watermark", "label"])
def test_result_looks_the_same_fitted_zoomed_and_saved(window, tmp_path, decoration, profile, managed):
    from utils import watermark
    window.enable_ui_icc_preview = managed
    image = np.full((300, 1100, 3), 33000, np.uint16)
    image[:, 550:] = (14000, 20000, 30000)
    record = _show_result(window, image, profile)
    if decoration == "scale_bar":
        record.scale_bar_initialized, record.scale_bar_config = True, {"px_um": 1.0, "position": "bottom-right", "color": "#40a0c0"}
    elif decoration == "watermark":
        config = {"text": "MARK", "opacity": 0.5, "size_percent": 10.0}
        record.watermark_initialized, record.watermark_config = True, watermark.normalize_config(config)
    elif decoration == "label":
        from utils.label_model import Label
        from utils.validators import LabelConfig
        config = LabelConfig()
        config.target, config.enabled, config.format, config.font_size = "output", True, "LBL", 60
        config.font_color, config.x_location, config.y_location = (208, 57, 96), 200, 150
        window.label_manager._labels.add(Label(config=config))
    manager = window.output_manager
    assert manager.display_specific_fusion_result(image)
    from ui.qt_image_utils import pixmap_to_cv2
    fitted = pixmap_to_cv2(window.lbl_result_img._base_pixmap)[..., :3]
    path = str(tmp_path / "saved.png")
    manager._write_record(record, path, window.label_manager.snapshot())
    saved = np.rint(cv2.imread(path, cv2.IMREAD_UNCHANGED) / 257).astype(int)
    zoomed = np.hstack([_region(window, (x, 0, 275, 300)) for x in range(0, 1100, 275)]).astype(int)
    assert np.abs(zoomed - saved).max() <= 1
    small = cv2.resize(saved.astype(np.float32), fitted.shape[1::-1], interpolation=cv2.INTER_AREA)
    assert abs(float(fitted.mean()) - float(small.mean())) < 1
    plain = np.rint(finish_raw_look(image, profile) / 257).astype(int)
    assert bool(np.abs(saved - plain).max() > 20) is (decoration != "none")
