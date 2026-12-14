"""Watermark geometry, validation, bit-depth and scope contracts."""
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("PIL")

from utils import watermark as wm  # noqa: E402


def _config(**overrides):
    values = {
        "text": "© OpenFocus 测试",
        "font_family": "",
        "size_percent": 6.0,
        "opacity": 0.5,
        "color": "white",
        "angle": -25.0,
        "density": "standard",
    }
    values.update(overrides)
    return wm.WatermarkConfig(**values)


class _Record:
    def __init__(self, output_id="r1", *, config=None, initialized=True,
                 baked=False, kind="fusion", image=None, context=None):
        self.output_id = output_id
        self.watermark_config = config
        self.watermark_initialized = initialized
        self.watermark_baked = baked
        self.kind = kind
        self.image = image
        self.context = context


class _Window:
    def __init__(self):
        self.raw_images = []
        self.source_revision = 0
        self.image_source_paths = []
        self.output_list = _List()
        self.output_manager = _Manager(self)
        self.watermark_text = ""
        self.watermark_font_family = ""
        self.watermark_size_percent = wm.DEFAULT_SIZE_PERCENT
        self.watermark_opacity = wm.DEFAULT_OPACITY
        self.watermark_color = wm.DEFAULT_COLOR
        self.watermark_angle = wm.DEFAULT_ANGLE
        self.watermark_density = wm.DEFAULT_DENSITY
        self.watermark_source_enabled = True
        self.watermark_registered_enabled = False
        self.watermark_output_enabled = True


class _List:
    def __init__(self):
        self.records = []

    def count(self):
        return len(self.records)


class _Manager:
    def __init__(self, window):
        self.window = window

    def record_for_row(self, row):
        return self.window.output_list.records[row]


@pytest.mark.parametrize("text", ["", "   ", "\n", "\t", "x" * 81])
def test_invalid_text_is_rejected(text):
    with pytest.raises(wm.WatermarkError):
        wm.normalize_config({"text": text})


@pytest.mark.parametrize("text", ["© 创作者", "Café — 2026", "😀 watermark"])
def test_unicode_text_is_preserved(text):
    cfg = wm.normalize_config({"text": text})
    assert cfg.text == text


@pytest.mark.parametrize("field,value", [
    ("size_percent", 0.5), ("size_percent", 13),
    ("opacity", 0.01), ("opacity", 1.0),
    ("angle", -61), ("angle", 61),
    ("color", "gray"), ("density", "wide"),
])
def test_invalid_style_is_rejected(field, value):
    values = {"text": "mark"}
    values[field] = value
    with pytest.raises(wm.WatermarkError):
        wm.normalize_config(values)


def test_safe_config_clamps_corrupt_style_but_keeps_text():
    cfg = wm.safe_config({"text": "keep", "opacity": float("nan"),
                          "size_percent": 99, "angle": "bad"})
    assert cfg is not None and cfg.text == "keep"
    assert cfg.opacity == wm.DEFAULT_OPACITY
    assert cfg.size_percent == wm.DEFAULT_SIZE_PERCENT
    assert cfg.angle == wm.DEFAULT_ANGLE
    assert wm.safe_config({"text": ""}) is None

@pytest.mark.parametrize("field,value", [("density", []), ("density", {}),
    ("opacity", 10**400), ("angle", 10**400), ("size_percent", 10**400)])
def test_corrupt_style_restores_independently_but_strict_burn_rejects(field, value):
    data = {"text": "Creator", field: value}
    restored = wm.safe_config(data)
    assert restored.text == "Creator"
    assert getattr(restored, field) == getattr(wm, "DEFAULT_" + field.upper())
    image = np.zeros((240, 400, 3), dtype=np.uint8)
    original = image.copy()
    with pytest.raises(wm.WatermarkError):
        wm.normalize_config(data)
    with pytest.raises(wm.WatermarkError):
        wm.burn(image, data)
    np.testing.assert_array_equal(image, original)

def test_restore_validates_flat_targets_and_output_identities():
    window = _Window()
    first, second = _Record('first'), _Record('second', config={'text': 'untouched'})
    window.output_list.records = [first, second]
    wm.apply_settings(window, {
        'text': 'flat', 'density': [],
        'source': {'text': 'source', 'opacity': 10**400},
        'registered': {'text': 'registered', 'angle': 10**400},
        'output': {'text': 'output', 'size_percent': 10**400},
        'outputs': {'first': {'config': {'text': 'record', 'density': {}}}},
    })
    assert window.watermark_text == 'flat'
    assert window.watermark_density == wm.DEFAULT_DENSITY
    assert wm.target_config(window, 'source').opacity == wm.DEFAULT_OPACITY
    assert wm.target_config(window, 'registered').angle == wm.DEFAULT_ANGLE
    assert wm.target_config(window, 'output').size_percent == wm.DEFAULT_SIZE_PERCENT
    assert first.watermark_config['text'] == 'record'
    assert first.watermark_config['density'] == wm.DEFAULT_DENSITY
    assert second.watermark_config == {'text': 'untouched'}


def test_restore_does_not_partially_write_when_validation_fails(monkeypatch):
    window = _Window()
    window.watermark_text = 'previous'
    original = wm.safe_config

    def fail_output(value):
        if isinstance(value, dict) and value.get('text') == 'fail':
            raise RuntimeError('injected failure')
        return original(value)

    monkeypatch.setattr(wm, 'safe_config', fail_output)
    with pytest.raises(RuntimeError):
        wm.apply_settings(window, {'text': 'new', 'source': {'text': 'fail'}})
    assert window.watermark_text == 'previous'


@pytest.mark.parametrize("position,rendered", [("prefix", "© Creator"),
                                                ("suffix", "Creator ©")])
@pytest.mark.parametrize("channels", [3, 4])
def test_copyright_pixels_match_literal_text(position, rendered, channels):
    image = np.full((300, 400, channels), 127, np.uint8)
    if channels == 4:
        image[:, :100, 3] = 0
    config = _config(text="Creator", copyright_enabled=True,
                     copyright_position=position)
    expected = _config(text=rendered)
    np.testing.assert_array_equal(wm.burn(image, config), wm.burn(image, expected))
    assert config.text == "Creator"
    assert wm.plan(config, 400, 300).stamp_width == wm.plan(expected, 400, 300).stamp_width


def test_legacy_copyright_text_and_disabled_style_are_unchanged():
    image = np.full((300, 400, 3), 127, np.uint8)
    legacy = {"text": "© Creator", "size_percent": 6.0}
    disabled = {**legacy, "copyright_enabled": False, "copyright_position": "suffix"}
    old_constructor = wm.WatermarkConfig(text="© Creator", size_percent=6.0)
    np.testing.assert_array_equal(wm.burn(image, legacy), wm.burn(image, disabled))
    np.testing.assert_array_equal(wm.burn(image, legacy), wm.burn(image, old_constructor))
    assert not wm.safe_config(legacy).copyright_enabled


@pytest.mark.parametrize("field,value", [("copyright_enabled", 1),
                                         ("copyright_enabled", "true"),
                                         ("copyright_position", "middle"),
                                         ("copyright_position", None)])
def test_copyright_strict_validation_and_safe_restore(field, value):
    data = {"text": "Creator", field: value}
    with pytest.raises(wm.WatermarkError):
        wm.normalize_config(data)
    with pytest.raises(wm.WatermarkError):
        wm.normalize_config(wm.WatermarkConfig(**data))
    restored = wm.safe_config(data)
    assert restored.copyright_enabled is False
    assert restored.copyright_position == "prefix"


def test_copyright_keeps_original_text_limits():
    assert wm.normalize_config({"text": "x" * 80, "copyright_enabled": True}).text == "x" * 80
    for text in ("", " ", "x" * 81):
        with pytest.raises(wm.WatermarkError):
            wm.normalize_config({"text": text, "copyright_enabled": True})


def test_copyright_round_trips_state_records_and_legacy_restore():
    window = _Window()
    window.watermark_text = "Creator"
    window.watermark_copyright_enabled = True
    window.watermark_copyright_position = "suffix"
    cfg = wm.draft_config(window)
    wm.set_target_config(window, "source", cfg)
    record = _Record("r")
    window.output_list.records = [record]
    wm.set_record_config(record, cfg)
    snapshot = wm.capture_state(window)
    window.watermark_copyright_enabled = False
    wm.set_record_config(record, None)
    wm.restore_state(window, snapshot)
    assert wm.export_cfg(window, "source")["copyright_position"] == "suffix"
    assert wm.record_export_cfg(record)["copyright_enabled"] is True
    assert window.watermark_copyright_enabled is True
    wm.apply_settings(window, {"text": "© Legacy", "targets": ["source"]})
    assert wm.export_cfg(window, "source")["copyright_enabled"] is False


def test_empty_draft_retains_copyright_style_in_project_settings():
    window = _Window()
    window.watermark_copyright_enabled = True
    window.watermark_copyright_position = "suffix"
    settings = wm.settings_from_window(window)
    restored = _Window()
    wm.apply_settings(restored, settings)
    assert restored.watermark_text == ""
    assert restored.watermark_copyright_enabled is True
    assert restored.watermark_copyright_position == "suffix"

def test_global_preferences_restore_copyright_without_text(tmp_path, monkeypatch):
    pytest.importorskip("PyQt6")
    from PyQt6.QtCore import QSettings
    from utils import settings_store

    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(settings_store, "get_settings", lambda: settings)
    window = _Window()
    window.watermark_text = "private creator"
    window.watermark_copyright_enabled = True
    window.watermark_copyright_position = "suffix"
    settings_store.save_window_settings(window)
    assert not settings.contains("export/watermark_text")
    restored = _Window()
    settings_store.load_window_settings(restored)
    assert restored.watermark_text == ""
    assert restored.watermark_copyright_enabled is True
    assert restored.watermark_copyright_position == "suffix"


def test_burn_changes_whole_canvas_and_is_a_copy():
    image = np.full((480, 640, 3), 180, np.uint8)
    result = wm.burn(image, _config())
    assert result is not image
    assert np.any(result != image)
    # Pattern reaches all four quadrants, including the edges.
    for ys, xs in ((slice(0, 240), slice(0, 320)),
                   (slice(0, 240), slice(320, None)),
                   (slice(240, None), slice(0, 320)),
                   (slice(240, None), slice(320, None))):
        assert np.any(result[ys, xs] != image[ys, xs])


def test_density_changes_visible_watermark_coverage():
    image = np.full((600, 800, 3), 127, np.uint8)
    coverage = {}
    for density in ("sparse", "standard", "dense"):
        result = wm.burn(image, _config(density=density))
        coverage[density] = np.count_nonzero(np.any(result != image, axis=2))
    assert coverage["sparse"] < coverage["standard"] < coverage["dense"]


def test_burn_can_be_cancelled_in_the_stamp_loop():
    with pytest.raises(wm.WatermarkCancelled):
        wm.burn(np.full((200, 260, 3), 100, np.uint8), _config(),
                should_cancel=lambda: True)


def test_region_is_exactly_the_same_pattern_as_the_full_image():
    image = np.full((900, 1200, 3), 120, np.uint8)
    config = _config()
    full = wm.burn(image, config)
    region = wm.burn(image[200:520, 300:700].copy(), config,
                     canvas_size=(1200, 900), origin=(300, 200), scale=1.0)
    assert np.array_equal(region, full[200:520, 300:700])


def test_scaled_preview_uses_the_full_canvas_geometry():
    config = _config()
    small = np.full((300, 400, 3), 100, np.uint8)
    preview = wm.burn(small, config, canvas_size=(1200, 900))
    assert np.any(preview != small)
    layout = wm.plan(config, 1200, 900)
    assert layout.font_px == round(900 * config.size_percent / 100)


def test_sixteen_bit_keeps_depth_and_outside_pixels():
    image = np.full((300, 400, 3), 40000, np.uint16)
    result = wm.burn(image, _config())
    assert result.dtype == np.uint16
    changed = result != image
    assert changed.any()
    assert np.array_equal(result[~changed], image[~changed])
    assert result.max() > image.max()
    # Blending used the original 16-bit base, so anti-aliased pixels are not
    # the 8-bit * 257 palette the old scale-bar path produced.
    assert np.any(result[changed] % 257 != 0)


def test_sixteen_bit_blend_depends_on_original_values():
    a = np.full((200, 260), 10000, np.uint16)
    b = np.full((200, 260), 50000, np.uint16)
    out_a = wm.burn(a, _config(opacity=0.5))
    out_b = wm.burn(b, _config(opacity=0.5))
    changed = out_a != a
    assert changed.any()
    # Where both masks are fully opaque, the delta to white is proportional.
    both = changed & (out_b != b)
    delta_a = out_a[both].astype(np.int64) - a[both].astype(np.int64)
    delta_b = out_b[both].astype(np.int64) - b[both].astype(np.int64)
    assert np.any(delta_a != 0) and np.any(delta_b != 0)
    assert not np.array_equal(delta_a, delta_b)


def test_rgba_keeps_alpha_and_transparent_pixels():
    image = np.zeros((200, 300, 4), np.uint8)
    image[..., :3] = 40
    image[50:150, 80:220, 3] = 255
    result = wm.burn(image, _config(size_percent=10.0, opacity=0.8))
    assert np.array_equal(result[..., 3], image[..., 3])
    transparent = image[..., 3] == 0
    assert np.array_equal(result[transparent], image[transparent])


def test_bgra_stroke_then_fill_preserves_rounding_on_strided_patch():
    backing = np.full((2, 6, 4), 17, np.uint16)
    patch = backing[:, ::2]
    patch[:] = [
        [[4626, 4883, 5397, 100], [3084, 4112, 5140, 101], [18247, 35466, 58853, 255]],
        [[42662, 53456, 64250, 77], [4626, 12593, 20817, 0], [65535, 514, 23387, 128]],
    ]
    ring = np.array([[255, 255, 173], [88, 255, 0]], np.uint8)
    fill = np.array([[0, 255, 87], [230, 255, 0]], np.uint8)

    wm._blend_patch(patch, ring, fill, _config(opacity=0.5))

    # The first two pixels exercise half-to-even rounding for stroke and fill.
    np.testing.assert_array_equal(patch, [
        [[2313, 2442, 2698, 100], [33538, 33796, 34052, 101], [21180, 30617, 43435, 255]],
        [[48936, 53839, 58743, 77], [4626, 12593, 20817, 0], [65535, 514, 23387, 128]],
    ])
    np.testing.assert_array_equal(backing[:, 1::2], 17)


@pytest.mark.parametrize("width,height", [
    (640, 480), (2560, 1920), (1920, 2560), (800, 200), (200, 800),
])
def test_layouts_cover_common_and_extreme_aspects(width, height):
    config = _config(size_percent=3.5)
    layout = wm.plan(config, width, height)
    assert layout.font_px == round(min(width, height) * 0.035)
    assert layout.cells
    assert layout.row_pitch >= layout.stamp_height
    assert layout.col_pitch >= layout.stamp_width
    xs = [x for x, _ in layout.cells]
    ys = [y for _, y in layout.cells]
    assert min(xs) <= 0 and max(xs) >= width
    assert min(ys) <= 0 and max(ys) >= height
    assert len(layout.cells) > 4


def test_angle_controls_the_visual_slope():
    rising = wm.plan(_config(angle=-25.0), 800, 600)
    falling = wm.plan(_config(angle=25.0), 800, 600)
    assert rising.u[1] < 0 < falling.u[1]


def test_tiny_image_and_long_text_report_a_reason():
    with pytest.raises(wm.WatermarkError) as excinfo:
        wm.burn(np.zeros((20, 20, 3), np.uint8), _config())
    assert excinfo.value.reason == "too_small"
    long_text = _config(text="M" * 80, size_percent=12.0)
    with pytest.raises(wm.WatermarkError) as excinfo:
        wm.plan(long_text, 320, 240)
    assert excinfo.value.reason == "text_too_long_for_image"


def test_analyze_returns_a_stable_reason():
    info = wm.analyze(_config(), 20, 20)
    assert not info["ok"] and info["reason"] == "too_small"
    assert info["message_key"] == "watermark_too_small"
    ok = wm.analyze(_config(), 640, 480)
    assert ok["ok"] and ok["font_px"] > 0 and ok["cells"] > 0


def test_apply_to_records_updates_current_and_selected_only():
    window = _Window()
    current = _Record("current", context=_Context([object()]))
    other = _Record("other", context=_Context([object()]))
    window.output_list.records = [current, other]
    window.raw_images = current.context.frames[0].image
    window.raw_images = [window.raw_images]
    window.source_revision = 0
    changed = wm.apply_to_records(window, _config(), ("output",))
    assert changed >= 1
    assert wm.record_export_cfg(current) is not None
    assert wm.record_export_cfg(other) is None
    # Selecting a historical output explicitly edits only that record.
    selected = _Record("selected")
    window.output_list.records.append(selected)
    wm.apply_to_records(window, _config(text="explicit"), ("output",), selected)
    assert wm.record_export_cfg(selected)["text"] == "explicit"


def test_target_configs_are_independent():
    window = _Window()
    source = wm.WatermarkConfig(text="SOURCE")
    output = wm.WatermarkConfig(text="OUTPUT")
    window.watermark_source_config = source.to_dict()
    window.watermark_output_config = output.to_dict()
    window.watermark_source_enabled = True
    window.watermark_output_enabled = True
    window.watermark_text = "SOURCE"
    assert wm.config_for_target(window, "source").text == "SOURCE"
    assert wm.config_for_target(window, "output").text == "OUTPUT"
    assert wm.export_cfg(window, "source")["text"] == "SOURCE"
    assert wm.export_cfg(window, "output")["text"] == "OUTPUT"
    state = wm.capture_state(window)
    window.watermark_output_config = source.to_dict()
    wm.restore_state(window, state)
    assert wm.config_for_target(window, "output").text == "OUTPUT"


def test_project_round_trip_keeps_independent_target_texts(tmp_path):
    from utils import project_file
    from tests.test_project_file import _make_stack, _window as project_window

    stack_dir = str(tmp_path / "stack")
    paths = _make_stack(stack_dir)
    window = project_window(paths, stack_dir)
    window.watermark_source_config = wm.WatermarkConfig(
        text="SOURCE", copyright_enabled=True, copyright_position="suffix").to_dict()
    window.watermark_output_config = wm.WatermarkConfig(text="OUTPUT").to_dict()
    window.watermark_source_enabled = True
    window.watermark_output_enabled = True
    window.watermark_text = "OUTPUT"
    project = str(tmp_path / "targets.ofproj")
    ok, message = project_file.save_project(window, project)
    assert ok, message
    ok, message, state = project_file.validate_project(project)
    assert ok, message
    restored = project_window(paths, stack_dir)
    project_file._apply_settings(restored, state)
    assert wm.config_for_target(restored, "source").text == "SOURCE"
    assert wm.config_for_target(restored, "source").copyright_enabled is True
    assert wm.config_for_target(restored, "source").copyright_position == "suffix"
    assert wm.config_for_target(restored, "output").text == "OUTPUT"
    assert wm.config_for_target(restored, "registered") is None


def test_editing_one_scope_keeps_a_separately_configured_record():
    window = _Window()
    window.watermark_source_enabled = True
    window.watermark_output_enabled = False
    record = _Record("r", config={"text": "output-only"}, initialized=True)
    window.output_list.records = [record]
    wm.apply_to_records(window, _config(text="source style"), ("source",),
                        clear_targets=())
    assert wm.record_export_cfg(record)["text"] == "output-only"
    # Explicitly turning the output scope off does clear its records.
    wm.apply_to_records(window, _config(text="source style"), ("source",),
                        selected_record=record, clear_targets=("output",))
    assert wm.record_export_cfg(record) is None


def test_batch_freezes_each_target_config_independently():
    from core.workers import BatchWorker

    worker = BatchWorker([], "custom", "", {
        "watermark": {
            "source": wm.WatermarkConfig(text="SOURCE", copyright_enabled=True,
                                         copyright_position="suffix").to_dict(),
            "registered": wm.WatermarkConfig(text="REGISTERED").to_dict(),
            "output": None,
            "targets": ["source", "registered"],
        }}, use_gpu=False)
    assert worker._stack_watermark("source")["text"] == "SOURCE"
    assert worker._stack_watermark("source")["copyright_enabled"] is True
    assert worker._stack_watermark("source")["copyright_position"] == "suffix"
    assert worker._stack_watermark("registered")["text"] == "REGISTERED"
    assert worker._stack_watermark("output") is None


def test_current_stack_detection_accepts_excluded_frame_subsets():
    window = _Window()
    window.raw_images = [object(), object(), object()]
    window.image_source_paths = ["/a.tif", "/b.tif", "/c.tif"]
    inside = _Record("inside", context=_Context([object()], paths=["/a.tif", "/c.tif"]))
    outside = _Record("outside", context=_Context([object()], paths=["/z.tif"]))
    reloaded = _Record("reloaded", context=_Context(
        [object()], paths=["/a.tif", "/c.tif"], revision=1))
    assert wm.record_belongs_to_current_stack(window, inside)
    assert not wm.record_belongs_to_current_stack(window, outside)
    # Same paths but a previous load/revision must not be treated as current.
    assert not wm.record_belongs_to_current_stack(window, reloaded)


class _Frame:
    def __init__(self, image):
        self.image = image


class _Context:
    def __init__(self, frames, *, paths=(), revision=0):
        self.frames = [_Frame(image) for image in frames]
        self.source_paths = tuple(paths)
        self.source_revision = revision


def test_new_stack_does_not_inherit_the_previous_text():
    window = _Window()
    window.watermark_text = "old creator"
    window.watermark_registered_enabled = True
    wm.reset_for_new_stack(window)
    assert window.watermark_text == ""
    assert wm.config_from_window(window) is None
    assert not window.watermark_registered_enabled


def test_capture_and_restore_round_trip_including_records():
    window = _Window()
    window.watermark_text = "first"
    window.watermark_output_enabled = True
    record = _Record("r", initialized=True)
    window.output_list.records = [record]
    before = wm.capture_state(window)
    window.watermark_text = "second"
    wm.set_record_config(record, wm.normalize_config({"text": "second"}))
    wm.restore_state(window, before)
    assert window.watermark_text == "first"
    assert wm.record_export_cfg(record) is None


def test_project_round_trip_keeps_watermark_settings(tmp_path):
    from utils import project_file
    from tests.test_project_file import _make_stack, _window as project_window

    stack_dir = str(tmp_path / "stack")
    paths = _make_stack(stack_dir)
    window = project_window(paths, stack_dir)
    window.watermark_text = "© Project"
    window.watermark_font_family = "Arial"
    window.watermark_size_percent = 4.5
    window.watermark_opacity = 0.33
    window.watermark_color = "black"
    window.watermark_angle = 12.0
    window.watermark_density = "dense"
    window.watermark_source_enabled = False
    window.watermark_registered_enabled = True
    window.watermark_output_enabled = True
    project = str(tmp_path / "watermark.ofproj")
    ok, message = project_file.save_project(window, project)
    assert ok, message
    ok, message, state = project_file.validate_project(project)
    assert ok, message
    saved = state["settings"]["watermark"]
    assert saved["text"] == "© Project"
    assert saved["targets"] == ["registered", "output"]

    restored = project_window(paths, stack_dir)
    restored.watermark_text = "stale"
    project_file._apply_settings(restored, state)
    assert restored.watermark_text == "© Project"
    assert restored.watermark_font_family == "Arial"
    assert restored.watermark_opacity == pytest.approx(0.33)
    assert restored.watermark_color == "black"
    assert restored.watermark_registered_enabled is True
    assert restored.watermark_source_enabled is False


def test_corrupt_project_watermark_is_disabled_without_crashing():
    window = _Window()
    window.watermark_text = "old"
    wm.apply_settings(window, {"text": "", "opacity": float("nan"),
                               "targets": ["not-a-target"]})
    assert window.watermark_text == ""
    assert window.watermark_opacity == wm.DEFAULT_OPACITY
    assert not wm.active_targets(window)


@pytest.mark.parametrize('text', ['\u3164', '\u2800', '\u200d'])
def test_invisible_glyphs_cannot_export_an_unmarked_image(text):
    source = np.full((300, 400, 3), 1001, np.uint16)
    with pytest.raises(wm.WatermarkError):
        wm.burn(source, _config(text=text))


def test_spilled_watermark_export_succeeds_when_ram_snapshot_is_unavailable(monkeypatch, tmp_path):
    from core import frame_storage
    from utils.image_utils import imwrite_auto

    source = np.full((256, 384, 3), 1001, np.uint16)
    before = source.copy()
    config = _config(text='Creator')
    expected = wm.burn(source, config)
    monkeypatch.setattr(wm, 'MAX_IN_MEMORY_BURN_BYTES', 0)
    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))

    def refuse_ram(*args, **kwargs):
        raise MemoryError('RAM snapshot unavailable')

    monkeypatch.setattr(frame_storage, '_try_ram_frame', refuse_ram)
    with frame_storage.scratch_directory():
        result = wm.burn(source, config)
        path = tmp_path / 'watermarked.png'
        assert imwrite_auto(str(path), result)
        exported = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(exported, expected)
    np.testing.assert_array_equal(source, before)


def test_single_mode_constants_and_defaults():
    assert wm.MODES == ("tiled", "single")
    assert wm.POSITIONS == ("bottom_right", "bottom_left", "top_right", "top_left", "center", "custom")
    assert wm.DEFAULT_MODE == "tiled"
    assert wm.DEFAULT_POSITION == "bottom_right"
    assert (wm.DEFAULT_CUSTOM_X, wm.DEFAULT_CUSTOM_Y) == (0.95, 0.95)
    cfg = wm.WatermarkConfig(text="Mark")
    assert (cfg.mode, cfg.position) == ("tiled", "bottom_right")
    assert (cfg.custom_x, cfg.custom_y) == (0.95, 0.95)
    data = cfg.to_dict()
    assert isinstance(data["custom_x"], float) and isinstance(data["custom_y"], float)
    assert set(data) == set(wm.WatermarkConfig.__dataclass_fields__) == set(wm.ATTRS)
    assert wm.ATTRS["mode"] == ("watermark_mode", wm.DEFAULT_MODE)
    assert wm.ATTRS["position"] == ("watermark_position", wm.DEFAULT_POSITION)
    assert wm.ATTRS["custom_x"] == ("watermark_custom_x", 0.95)
    assert wm.ATTRS["custom_y"] == ("watermark_custom_y", 0.95)


@pytest.mark.parametrize("field,value", [
    ("mode", "diagonal"), ("mode", 5), ("mode", None),
    ("position", "middle"), ("position", None), ("position", ["custom"]),
    ("custom_x", -0.1), ("custom_x", 1.5), ("custom_x", "abc"), ("custom_x", None),
    ("custom_y", 2.0), ("custom_y", float("nan")),
])
def test_single_mode_style_fields_reject_invalid_values(field, value):
    values = {"text": "mark", field: value}
    with pytest.raises(wm.WatermarkError) as excinfo:
        wm.normalize_config(values)
    assert excinfo.value.reason == "bad_config"
    restored = wm.safe_config(values)
    assert restored is not None and restored.text == "mark"
    defaults = {"mode": wm.DEFAULT_MODE, "position": wm.DEFAULT_POSITION,
                "custom_x": wm.DEFAULT_CUSTOM_X, "custom_y": wm.DEFAULT_CUSTOM_Y}
    assert getattr(restored, field) == defaults[field]
    assert restored.mode in wm.MODES and restored.position in wm.POSITIONS


def test_single_mode_custom_bounds_are_inclusive():
    cfg = wm.normalize_config({"text": "m", "mode": "single", "position": "custom",
                               "custom_x": 0.0, "custom_y": 1.0})
    assert (cfg.custom_x, cfg.custom_y) == (0.0, 1.0)


@pytest.mark.parametrize("position,fx,fy", [
    ("top_left", 0.0, 0.0), ("top_right", 1.0, 0.0),
    ("bottom_left", 0.0, 1.0), ("bottom_right", 1.0, 1.0),
])
def test_single_mode_corners_honour_the_margin(position, fx, fy):
    width, height = 800, 600
    layout = wm.plan(_config(mode="single", position=position), width, height)
    (cx, cy), = layout.cells
    sw, sh = float(layout.stamp_width), float(layout.stamp_height)
    margin = max(8, int(round(min(width, height) * 0.03)))  # 18 for an 800x600 canvas
    assert sw + margin < width and sh + margin < height  # no clamping involved
    left = fx * (width - margin - sw) + (1.0 - fx) * margin
    top = fy * (height - margin - sh) + (1.0 - fy) * margin
    assert cx == pytest.approx(left + sw / 2.0)
    assert cy == pytest.approx(top + sh / 2.0)


def test_single_mode_center_is_the_exact_canvas_center():
    layout = wm.plan(_config(mode="single", position="center"), 800, 600)
    (cx, cy), = layout.cells
    assert (cx, cy) == pytest.approx((400.0, 300.0))


def test_single_mode_custom_scales_within_the_free_space():
    layout = wm.plan(_config(mode="single", position="custom", custom_x=0.25, custom_y=0.75), 800, 600)
    (cx, cy), = layout.cells
    sw, sh = float(layout.stamp_width), float(layout.stamp_height)
    assert cx == pytest.approx(0.25 * (800.0 - sw) + sw / 2.0)
    assert cy == pytest.approx(0.75 * (600.0 - sh) + sh / 2.0)


def test_single_mode_ignores_density_and_reports_one_cell():
    sparse = wm.plan(_config(mode="single", density="sparse"), 800, 600)
    dense = wm.plan(_config(mode="single", density="dense"), 800, 600)
    assert sparse.cells == dense.cells and len(sparse.cells) == 1
    assert sparse.row_pitch == pytest.approx(float(sparse.stamp_height))
    assert sparse.col_pitch == pytest.approx(float(sparse.stamp_width))
    info = wm.analyze(_config(mode="single"), 640, 480)
    assert info["ok"] and info["cells"] == 1


def test_single_mode_angle_vectors_follow_the_stamp():
    rising = wm.plan(_config(mode="single", angle=25.0), 800, 600)
    falling = wm.plan(_config(mode="single", angle=-25.0), 800, 600)
    assert rising.u[1] > 0 > falling.u[1]
    assert len(rising.cells) == len(falling.cells) == 1


def test_single_mode_clamps_an_oversized_stamp_to_the_origin():
    layout = wm.plan(_config(text="W" * 20, size_percent=12.0, mode="single"), 60, 60)
    (cx, cy), = layout.cells
    sw = float(layout.stamp_width)
    assert sw > 60  # wider than the canvas, so the left edge clamps to zero
    assert cx == pytest.approx(sw / 2.0)
    assert cy >= float(layout.stamp_height) / 2.0 - 1e-9  # the top edge never goes negative


def test_single_mode_burn_touches_only_the_signature_region():
    image = np.full((600, 800, 3), 127, np.uint8)
    before = image.copy()
    cfg = _config(mode="single", position="bottom_right")
    result = wm.burn(image, cfg)
    assert result is not image
    np.testing.assert_array_equal(image, before)
    layout = wm.plan(cfg, 800, 600)
    (cx, cy), = layout.cells
    assert cx > 400.0 and cy > 300.0  # the cell sits in the bottom-right quadrant
    changed = np.any(result != image, axis=2)
    assert changed.any()
    assert not changed[:200, :].any()  # the top of the canvas stays clean
    ys, xs = np.nonzero(changed)
    slack = 1.0
    assert xs.min() >= cx - layout.stamp_width / 2.0 - slack
    assert xs.max() <= cx + layout.stamp_width / 2.0 + slack
    assert ys.min() >= cy - layout.stamp_height / 2.0 - slack
    assert ys.max() <= cy + layout.stamp_height / 2.0 + slack


def test_single_mode_burn_differs_from_tiled_and_follows_position():
    image = np.full((600, 800, 3), 127, np.uint8)
    tiled = wm.burn(image, _config())
    single = wm.burn(image, _config(mode="single"))
    assert not np.array_equal(tiled, single)
    top_left = wm.burn(image, _config(mode="single", position="top_left"))
    bottom_right = wm.burn(image, _config(mode="single", position="bottom_right"))
    assert not np.array_equal(top_left, bottom_right)


def test_legacy_styles_and_positional_construction_stay_tiled():
    legacy = {"text": "Sig", "size_percent": 6.0}
    cfg = wm.safe_config(legacy)
    assert (cfg.mode, cfg.position) == ("tiled", "bottom_right")
    assert (cfg.custom_x, cfg.custom_y) == (wm.DEFAULT_CUSTOM_X, wm.DEFAULT_CUSTOM_Y)
    old = wm.WatermarkConfig("Sig", "", 6.0, 0.28, "white", -25.0, "standard")
    assert (old.mode, old.position) == ("tiled", "bottom_right")
    image = np.full((300, 400, 3), 127, np.uint8)
    np.testing.assert_array_equal(wm.burn(image, legacy), wm.burn(image, cfg))
    np.testing.assert_array_equal(wm.burn(image, old), wm.burn(image, cfg))
    np.testing.assert_array_equal(wm.burn(image, cfg), wm.burn(image, wm.replace_config(cfg)))


def test_single_mode_round_trips_window_state_and_settings():
    window = _Window()
    window.watermark_text = "Sign"
    window.watermark_mode = "single"
    window.watermark_position = "center"
    window.watermark_custom_x = 0.25
    window.watermark_custom_y = 0.75
    cfg = wm.draft_config(window)
    assert (cfg.mode, cfg.position, cfg.custom_x, cfg.custom_y) == ("single", "center", 0.25, 0.75)
    wm.set_target_config(window, "source", cfg)
    snapshot = wm.capture_state(window)
    window.watermark_mode = "tiled"
    wm.restore_state(window, snapshot)
    assert window.watermark_mode == "single"
    assert window.watermark_position == "center"
    assert wm.export_cfg(window, "source")["position"] == "center"
    settings = wm.settings_from_window(window)
    assert settings["mode"] == "single"
    restored = _Window()
    wm.apply_settings(restored, settings)
    assert restored.watermark_mode == "single"
    assert restored.watermark_custom_x == pytest.approx(0.25)
    wm.reset_for_new_stack(window)
    assert window.watermark_mode == "tiled"
    assert window.watermark_custom_y == wm.DEFAULT_CUSTOM_Y
