"""Every retranslatable menu entry must resolve to real text."""
from contextlib import contextmanager
import importlib
import re
import types

import numpy as np
import pytest

pytest.importorskip("PyQt6")

from locales import trans  # noqa: E402


def _menu_window(qapp):
    """A window good enough for ui.menus.setup_menus to build every menu."""
    from PyQt6.QtWidgets import QMainWindow

    class Window(QMainWindow):
        pass

    window = Window()
    window.ui_objs = {}
    stub = lambda *a, **k: None  # noqa: E731
    window.export_manager = types.SimpleNamespace(
        save_result=stub, save_result_stack=stub, save_as_gif=stub,
        save_stack_as_multipage_tiff=stub, save_as_video=stub,
        save_processed_input_stack=stub, export_html_animation=stub,
    )
    window.output_manager = types.SimpleNamespace(export_all_results=stub)
    window.source_manager = types.SimpleNamespace(
        clear_image_stack=stub, reset_current_stack=stub, prompt_and_load_frames=stub,
    )
    window.label_manager = types.SimpleNamespace(
        show_add_label_dialog=stub, delete_registered_labels=stub,
        delete_input_labels=stub, delete_output_labels=stub, delete_all_labels=stub,
    )
    for name in (
        "open_folder_dialog", "open_video_dialog", "open_project_dialog",
        "save_project_dialog", "open_template_dialog", "save_template_dialog",
        "rebuild_recent_menu", "undo", "redo",
        "rotate_stack", "flip_stack", "resize_all_images",
        "show_retouch_dialog", "show_standalone_retouch", "show_batch_processing_dialog",
        "show_compare_dialog", "show_depth_map_dialog", "show_scale_bar_dialog",
        "show_watermark_dialog", "remove_watermark", "remove_scale_bar",
        "show_advanced_settings_dialog",
        "restore_default_settings", "set_use_gpu", "apply_theme", "set_language",
        "check_for_updates", "install_update_now",
        "show_quick_start", "show_feedback_dialog", "show_contact_info", "show_account_dialog",
    ):
        setattr(window, name, stub)
    return window


@contextmanager
def _built_menu_window(qapp, configure=None):
    from ui.menus import setup_menus

    window = _menu_window(qapp)
    if configure is not None:
        configure(window)
    setup_menus(window)
    try:
        yield window
    finally:
        window.close()
        window.deleteLater()
        qapp.processEvents()


def _label_looks_like_a_key(text: str) -> bool:
    return bool(re.fullmatch(r"[a-z][a-z0-9_]*_[a-z0-9_]+", text.strip()))


def test_file_and_settings_menu_entries(qapp):
    calls = []
    def cfg(win):
        win.open_folder_dialog = lambda: calls.append("open")
        win.output_manager.export_all_results = lambda: calls.append("export")
        win.source_manager.reset_current_stack = lambda: calls.append("reset")

    with _built_menu_window(qapp, cfg) as window:
        assert "linear_raw_open" not in window.ui_objs
        assert "usage_opt_in" not in window.ui_objs
        assert window.ui_objs["action_advanced_settings"] in window.ui_objs["menu_settings"].actions()
        file_actions = window.ui_objs["menu_file"].actions()
        for obj_key in ("action_open_folder", "menu_export_all"):
            assert window.ui_objs[obj_key] in file_actions
            window.ui_objs[obj_key].trigger()
        window.ui_objs["action_reset_stack"].trigger()
        assert calls == ["open", "export", "reset"]


def test_find_command_respects_menu_path_shortcuts_and_availability(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QKeySequence
    from PyQt6.QtTest import QTest
    from dialogs.command_finder import CommandFinder

    calls = []
    with _built_menu_window(qapp, lambda w: setattr(w, 'show_batch_processing_dialog', lambda: calls.append('batch'))) as window:
        window.show()
        window.ui_objs['action_find_command'].trigger()
        qapp.processEvents()
        finder = window.findChild(CommandFinder)
        assert finder.isVisible()
        finder.search.setText(window.ui_objs['action_save_folder_reg'].shortcut().toString(QKeySequence.SequenceFormat.NativeText))
        assert finder.results.currentItem().text(1).endswith(window.ui_objs['menu_registered_stack'].menuAction().iconText())
        finder.search.setText('xxxx-no-match')
        assert not finder.run.isEnabled() and finder.hint.text() == trans.t('search_empty')
        finder.search.setText(window.ui_objs['action_watermark_add'].iconText())
        assert not finder.run.isEnabled()
        finder.search.setText(trans.t('menu_tools') + ' ' + trans.t('action_batch_process'))
        QTest.keyClick(finder.search, Qt.Key.Key_Return)
        assert calls == ['batch']


def test_command_finder_prefers_first_enabled_match(qapp):
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import QMainWindow
    from dialogs.command_finder import CommandFinder

    window = QMainWindow()
    menu = window.menuBar().addMenu("Test")
    disabled_first = QAction("Alpha Disabled", window)
    disabled_first.setEnabled(False)
    enabled_second = QAction("Alpha Enabled", window)
    enabled_second.setEnabled(True)
    menu.addAction(disabled_first)
    menu.addAction(enabled_second)
    window.ui_objs = {
        "action_find_command": QAction("Find", window),
        "a1": disabled_first,
        "a2": enabled_second,
    }
    finder = CommandFinder(window)
    try:
        finder.search.setText("alpha")
        assert finder.results.currentItem().text(0) == "Alpha Enabled"
        assert finder.run.isEnabled() is True
        finder.search.setText("disabled")
        assert finder.results.currentItem().text(0) == "Alpha Disabled"
        assert finder.run.isEnabled() is False
    finally:
        finder.close()
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_required_translations_exist_in_every_language():
    required = (
        "menu_export_all", "usage_enabled", "usage_disclosure",
        "action_edit_roi_coordinates", "roi_coordinates_dialog_title",
        "menu_reset_stack", "reset_stack_title", "reset_stack_warning",
        "reset_stack_busy", "reset_stack_empty", "reset_stack_done",
        "mosaic_experimental", "experimental_locked_hint",
    )
    assert set(trans.PACK_ORDER) <= set(trans.translations)
    for code in trans.PACK_ORDER:
        table = trans.translations[code]
        for key in required:
            assert table.get(key), f"{code}: missing {key}"
        assert "usage_opt_in" not in table, code


def test_reset_stack_menu_retranslates_in_main_window(qapp, tmp_path, monkeypatch):
    from tests.test_control_channel import _destroy_main_window, _new_main_window

    previous = trans.current_lang
    window = _new_main_window(qapp, tmp_path, monkeypatch)
    try:
        action = window.ui_objs["action_reset_stack"]
        for language in ("en", "zh"):
            trans.set_language(language)
            qapp.processEvents()
            assert action.isVisible() and action.text() == trans.t("menu_reset_stack")
    finally:
        trans.set_language(previous)
        _destroy_main_window(qapp, window)


@pytest.mark.parametrize("action_key, expected", [
    ("action_rotate_90_cw", [[4, 1], [5, 2], [6, 3]]),
    ("action_rotate_90_ccw", [[3, 6], [2, 5], [1, 4]]),
    ("action_rotate_180", [[6, 5, 4], [3, 2, 1]]),
    ("action_flip_h", [[3, 2, 1], [6, 5, 4]]),
    ("action_flip_v", [[4, 5, 6], [1, 2, 3]]),
])
def test_orientation_menu_transforms_frames_in_the_named_direction(qapp, action_key, expected):
    from controllers.transform_manager import TransformManager

    original = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint16)
    reloaded = []

    def cfg(window):
        window.raw_images = [original.copy(), original + 1000]
        window.base_images = [image.copy() for image in window.raw_images]
        window.source_transforms = []
        window.current_img_index, window.current_display_index = 0, 1
        window.push_undo = lambda: None
        manager = TransformManager(window)
        manager._invalidate_processing_results = lambda **kwargs: None
        manager.reload_image_stack = lambda **kwargs: reloaded.append(kwargs["initial_index"])
        window.rotate_stack, window.flip_stack = manager.rotate_stack, manager.flip_stack

    with _built_menu_window(qapp, cfg) as window:
        menu = window.ui_objs["menu_rotate_flip"]
        assert menu.menuAction() in window.ui_objs["menu_edit"].actions()
        action = window.ui_objs[action_key]
        assert action in menu.actions()
        action.trigger()
        expected_arr = np.array(expected, dtype=np.uint16)
        for images in (window.raw_images, window.base_images):
            np.testing.assert_array_equal(images[0], expected_arr)
            np.testing.assert_array_equal(images[1], expected_arr + 1000)
        assert reloaded == [1]


def test_every_menu_entry_and_advanced_settings_resolve_to_translations(qapp):
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import QMenu

    with _built_menu_window(qapp) as window:
        window.update_ui_text = lambda: None
        for key, obj in window.ui_objs.items():
            if key.startswith(("action_lang_", "theme_")):
                continue
            t_key = obj.property("trans_key") or key
            if isinstance(obj, QMenu):
                text = obj.title()
            elif isinstance(obj, QAction):
                text = obj.text()
            else:
                continue
            assert not _label_looks_like_a_key(text), f"{key}: raw key {text!r}"
            assert trans.get(t_key) != t_key or t_key in trans.translations["en"], (
                f"{key}: trans_key {t_key!r} missing from English table"
            )
        adv_key = window.ui_objs["action_advanced_settings"].property("trans_key")
        assert adv_key == "advanced_settings_title"
        for code, table in trans.translations.items():
            label = table.get(adv_key)
            assert label and not _label_looks_like_a_key(label), f"{code}: bad {label!r}"


def test_language_menu_recovers_when_a_pack_fails_to_import(qapp, monkeypatch):
    from locales import TranslationManager
    from ui import menus

    monkeypatch.setattr(TranslationManager, "_match_locale", staticmethod(lambda _: "en"))
    manager = TranslationManager()
    monkeypatch.setattr(menus, "trans", manager)
    original_import = importlib.import_module

    def import_pack(name, package=None):
        if name == ".de" and package == "locales":
            raise ImportError("Failed to import the installed German pack")
        return original_import(name, package)

    monkeypatch.setattr(importlib, "import_module", import_pack)
    with _built_menu_window(qapp, lambda w: setattr(w, "set_language", manager.set_language)) as window:
        window.ui_objs["action_lang_de"].trigger()
        assert manager.current_lang == "en" and window.ui_objs["action_lang_en"].isChecked()
        assert "action_lang_de" not in window.ui_objs
        assert "de" not in [a.data() for a in window.ui_objs["menu_language"].actions()]


def test_staged_update_and_check_updates_keep_versions(qapp):
    from PyQt6.QtGui import QAction
    from PyQt6.QtWidgets import QLabel, QProgressBar, QPushButton, QStatusBar, QWidget
    import main
    from constants import app_display_version
    from controllers.update_manager import STATE_READY
    from ui.menus import format_check_updates_label, setup_menus, update_development_actions

    host = types.SimpleNamespace(
        update_manager=types.SimpleNamespace(state=STATE_READY, tag="v9.8", percent=100, staged_tag=lambda: "v9.9"),
        ui_objs={"action_install_update": QAction(trans.t("menu_install_update"))},
        btn_update_action=QPushButton(), lbl_update_status=QLabel(),
        update_progress=QProgressBar(), _update_indicator=QWidget(), _bar=QStatusBar(),
    )
    host.statusBar = lambda: host._bar
    action = host.ui_objs["action_install_update"]
    action.setText(trans.t("menu_install_update"))
    types.MethodType(main.OpenFocus._refresh_update_indicator, host)()
    assert action.text() == trans.t("menu_install_update").format(version="v9.9") and "{version}" not in action.text()

    previous = trans.current_lang
    window = _menu_window(qapp)
    try:
        trans.set_language("zh")
        setup_menus(window)
        update_act = window.ui_objs["menu_check_updates"]
        assert update_act.text() == f"{trans.t('menu_check_updates')} (v{app_display_version()})"
        trans.set_language("en")
        update_act.setText(trans.t("menu_check_updates"))
        update_development_actions(window)
        assert update_act.text() == format_check_updates_label() and f"(v{app_display_version()})" in update_act.text()
    finally:
        trans.set_language(previous)
        window.close()
        window.deleteLater()
        qapp.processEvents()


def test_ai_pack_and_community_menu_states(qapp, monkeypatch):
    from core import inference_pack
    from ui.menus import apply_community_menu_visibility

    installed, opened = {"value": False}, []
    monkeypatch.setattr(inference_pack, "worker_command", lambda: ["python", "worker.py"] if installed["value"] else None)

    def cfg(window):
        window.accelerator_banner = types.SimpleNamespace(open_settings=lambda: opened.append(True))

    with _built_menu_window(qapp, cfg) as window:
        act = window.ui_objs["action_ai_pack"]
        assert act.isCheckable() is True and act.isChecked() is False
        act.trigger()
        assert opened == [True] and act.isChecked() is False
        installed["value"] = True
        window.ui_objs["menu_settings"].popup(window.mapToGlobal(window.rect().topLeft()))
        qapp.processEvents()
        assert act.isChecked() is True

        apply_community_menu_visibility(window, False)
        dev_menu = window.ui_objs["menu_community_dev"]
        assert dev_menu.menuAction().isVisible() is True
        assert dev_menu.isEnabled() is False and dev_menu.menuAction().isEnabled() is False
        apply_community_menu_visibility(window, True)
        assert dev_menu.menuAction().isVisible() is False


def test_menu_triggered_checked_arg_does_not_overwrite_target_defaults(qapp):
    """QAction.triggered(bool) must not clobber default-arg lambdas with False."""
    calls: list[tuple[str, object]] = []

    def cfg(win):
        win.export_manager.save_as_gif = lambda target_type="registered": calls.append(("gif", target_type))
        win.export_manager.save_stack_as_multipage_tiff = lambda target_type="registered": calls.append(("mtiff", target_type))
        win.export_manager.save_as_video = lambda target_type="registered": calls.append(("video", target_type))
        win.remove_scale_bar = lambda where: calls.append(("scale", where))
        win.remove_watermark = lambda where: calls.append(("watermark", where))

    with _built_menu_window(qapp, cfg) as window:
        expected = [
            ("action_save_gif_reg", ("gif", "registered")),
            ("action_save_mtiff_reg", ("mtiff", "registered")),
            ("action_save_video_reg", ("video", "registered")),
            ("action_save_gif_input", ("gif", "input")),
            ("action_save_mtiff_input", ("mtiff", "input")),
            ("action_save_video_input", ("video", "input")),
            ("action_scale_remove_source", ("scale", "source")),
            ("action_scale_remove_output", ("scale", "output")),
            ("action_scale_remove_all", ("scale", "all")),
            ("action_watermark_remove_source", ("watermark", "source")),
            ("action_watermark_remove_registered", ("watermark", "registered")),
            ("action_watermark_remove_output", ("watermark", "output")),
            ("action_watermark_remove_all", ("watermark", "all")),
        ]
        for ui_key, want in expected:
            calls.clear()
            window.ui_objs[ui_key].trigger()
            assert calls == [want], f"{ui_key} passed {calls!r} instead of {[want]!r}"
