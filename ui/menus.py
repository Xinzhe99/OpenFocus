import sys

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QAction, QActionGroup, QDesktopServices
from PyQt6.QtWidgets import QMainWindow, QMenu

from core.experimental import experimental_enabled
from locales import trans
from ui._qt_builders import add_actions
from utils.design_tokens import PALETTES

_COMMUNITY_MENU_KEYS = ("menu_account", "menu_gallery")
_COMMUNITY_ACTION_KEYS = (
    "action_my_account", "action_message_box", "action_open_gallery",
    "action_gallery_showcase", "action_gallery_screensaver", "action_my_downloads",
)


def apply_community_menu_visibility(window: QMainWindow, enabled: bool) -> None:
    """Show/hide live Community menus while displaying disabled placeholder when locked."""
    visible = bool(enabled)
    ui_objs = getattr(window, "ui_objs", None) or {}
    for key in _COMMUNITY_MENU_KEYS:
        if (menu := ui_objs.get(key)) is not None:
            menu.setEnabled(visible)
            if (menu_action := menu.menuAction()) is not None:
                menu_action.setVisible(visible)
                menu_action.setEnabled(visible)
    for key in _COMMUNITY_ACTION_KEYS:
        if (action := ui_objs.get(key)) is not None:
            action.setVisible(visible)
            action.setEnabled(visible)
    if (community_dev := ui_objs.get("menu_community_dev")) is not None:
        community_dev.setEnabled(False)
        if (dev_action := community_dev.menuAction()) is not None:
            dev_action.setVisible(not visible)
            dev_action.setEnabled(False)
    if (help_account := ui_objs.get("action_account")) is not None:
        help_account.setVisible(True)


def format_check_updates_label() -> str:
    """Return localized Check for Updates label suffixed with the current version."""
    from constants import app_display_version
    return f"{trans.t('menu_check_updates')} (v{app_display_version()})"


def is_ai_accelerator_pack_installed(window=None) -> bool:
    """Return True when the optional AI inference accelerator pack is installed."""
    status = getattr(getattr(window, "accelerator_banner", None), "status", None) if window is not None else None
    if status is not None and hasattr(status, "installed"):
        return bool(status.installed)
    try:
        from core import inference_pack
        return inference_pack.worker_command() is not None
    except (ImportError, OSError, AttributeError, RuntimeError):
        return False


def refresh_ai_pack_action(window: QMainWindow) -> None:
    """Sync the AI Accelerator Pack menu checkmark with actual installation state."""
    if (action := (getattr(window, "ui_objs", None) or {}).get("action_ai_pack")) is not None:
        if not action.isCheckable():
            action.setCheckable(True)
        action.setChecked(is_ai_accelerator_pack_installed(window))


def refresh_mosaic_action(window: QMainWindow) -> None:
    if (action := getattr(window, "ui_objs", {}).get("mosaic_title")) is not None:
        enabled = experimental_enabled(window)
        action.setEnabled(enabled)
        action.setToolTip("" if enabled else trans.t("experimental_locked_hint"))


def update_development_actions(window: QMainWindow) -> None:
    """Retranslate formatted labels after the standard sweep."""
    ui_objs = getattr(window, "ui_objs", None) or {}
    if (update_action := ui_objs.get("menu_check_updates")) is not None:
        update_action.setText(format_check_updates_label())
    if (icc_preview_action := ui_objs.get("action_ui_icc_preview")) is not None:
        icc_preview_action.setToolTip(trans.t("action_ui_icc_preview_hint"))


def _show_community_dialog(window, module_name: str, class_name: str) -> None:
    import importlib
    from dialogs._community_layout import show_community_dialog
    show_community_dialog(window, getattr(importlib.import_module(module_name), class_name))


def _show_support_dialog(window) -> None:
    _show_community_dialog(window, "dialogs.support", "SupportUsDialog")


def _show_about_dialog(window) -> None:
    _show_community_dialog(window, "dialogs.about", "AboutDialog")


def _open_github_manual() -> None:
    language = trans.current_lang if trans.current_lang in trans.PACK_ORDER else "en"
    QDesktopServices.openUrl(QUrl(f"https://github.com/Xinzhe99/OpenFocus/blob/main/docs/USER_MANUAL_{language.upper()}.md"))


def _rotate_stack(window: QMainWindow, rotation_attr: str) -> None:
    import cv2
    window.rotate_stack(getattr(cv2, rotation_attr))


def _add_submenu(parent, window: QMainWindow, ui_key: str, title_key: str | None = None, *,
                 set_trans_key: bool = False, object_name: str | None = None,
                 control_id: str | None = None, tooltips_visible: bool = False) -> QMenu:
    menu = parent.addMenu(trans.t(title_key or ui_key))
    if set_trans_key:
        menu.setProperty("trans_key", title_key or ui_key)
    if object_name:
        menu.setObjectName(object_name)
    if control_id:
        menu.setProperty("controlId", control_id)
    if tooltips_visible:
        menu.setToolTipsVisible(True)
    window.ui_objs[ui_key] = menu
    return menu


def _populate(menu: QMenu, window: QMainWindow, entries: tuple) -> None:
    """Populate *menu* from declarative ``None`` / ``("menu", ...)`` / ``(ui_key, slot[, opts])`` specs."""
    action_specs: list[tuple | None] = []
    action_meta: list[tuple[str, dict]] = []

    def _flush() -> None:
        if not action_specs:
            return
        for act, (ui_key, opts) in zip(add_actions(menu, window, action_specs), action_meta):
            if "trans_key" in opts:
                act.setProperty("trans_key", opts["trans_key"])
            if opts.get("object_name"):
                act.setObjectName(opts["object_name"])
            if opts.get("visible") is not None:
                act.setVisible(bool(opts["visible"]))
            if opts.get("attr"):
                setattr(window, opts["attr"], act)
            window.ui_objs[ui_key] = act
        action_specs.clear()
        action_meta.clear()

    for entry in entries:
        if entry is None:
            action_specs.append(None)
        elif entry[0] == "menu":
            _flush()
            _, sub_key, sub_entries = entry[:3]
            sub_opts = dict(entry[3]) if len(entry) > 3 and entry[3] else {}
            sub_menu = _add_submenu(menu, window, sub_key, sub_opts.get("title_key"), set_trans_key=sub_opts.get("set_trans_key", False))
            _populate(sub_menu, window, sub_entries)
        else:
            ui_key, slot = entry[0], entry[1]
            opts = dict(entry[2]) if len(entry) > 2 and entry[2] else {}
            label = opts["text"] if "text" in opts else trans.t(opts.get("text_key", ui_key))
            bopts = {k: opts[k] for k in ("shortcut", "checkable", "checked", "enabled") if k in opts}
            if "tooltip" in opts:
                bopts["tooltip"] = opts["tooltip"]
            elif opts.get("tooltip_key"):
                bopts["tooltip"] = trans.t(opts["tooltip_key"])
            action_specs.append((label, slot, bopts))
            action_meta.append((ui_key, opts))
    _flush()


def _build_radio_group(menu: QMenu, window: QMainWindow, items, *, key_prefix: str, active_value, on_select) -> None:
    group = QActionGroup(window)
    group.setExclusive(True)
    for code, label, trans_key in items:
        act = QAction(label, window)
        act.setCheckable(True)
        act.setChecked(active_value == code)
        act.setData(code)
        if trans_key:
            act.setProperty("trans_key", trans_key)
        act.triggered.connect(lambda _checked, choice=code: on_select(choice))
        group.addAction(act)
        menu.addAction(act)
        window.ui_objs[f"{key_prefix}{code}"] = act


def _stack_export_entries(window: QMainWindow, suffix: str, target_type: str, folder_slot, folder_shortcut: str | None = None) -> tuple:
    folder_opts = {"text_key": "action_save_folder", "trans_key": "action_save_folder"}
    if folder_shortcut:
        folder_opts["shortcut"] = folder_shortcut
    return (
        (f"action_save_folder_{suffix}", folder_slot, folder_opts),
        (f"action_save_gif_{suffix}", lambda _checked=False, t=target_type: window.export_manager.save_as_gif(target_type=t), {"text_key": "action_save_gif", "trans_key": "action_save_gif"}),
        (f"action_save_mtiff_{suffix}", lambda _checked=False, t=target_type: window.export_manager.save_stack_as_multipage_tiff(t), {"text_key": "action_save_multipage_tiff", "trans_key": "action_save_multipage_tiff"}),
        (f"action_save_video_{suffix}", lambda _checked=False, t=target_type: window.export_manager.save_as_video(target_type=t), {"text_key": "action_save_video", "trans_key": "action_save_video"}),
    )


def _target_remove_entries(action_prefix: str, text_prefix: str, remover, targets: tuple[str, ...]) -> tuple:
    entries: list = [
        (f"{action_prefix}{where}", lambda _checked=False, w=where: remover(w), {"text_key": f"{text_prefix}{where}", "trans_key": f"{text_prefix}{where}"})
        for where in targets
    ]
    entries.append(None)
    entries.append((f"{action_prefix}all", lambda: remover("all"), {"text_key": f"{text_prefix}all", "trans_key": f"{text_prefix}all"}))
    return tuple(entries)


def setup_menus(window: QMainWindow) -> None:
    """Configure the main menu bar and attach actions to the window."""
    menubar = window.menuBar()
    if not hasattr(window, "ui_objs"):
        window.ui_objs = {}

    def _safe_call(target, method: str, *args):
        return lambda *_a, **_k: getattr(target, method, lambda *_args, **_kw: None)(*args)

    def _find_command() -> None:
        from dialogs.command_finder import CommandFinder
        if hasattr(window, "_sync_substack_actions"):
            window._sync_substack_actions()
        CommandFinder(window).open()

    def _open_converter() -> None:
        from dialogs.batch_converter import BatchConverterDialog
        dialog = BatchConverterDialog(window)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    def _open_timeseries_compare() -> None:
        from dialogs.timeseries_compare import TimeseriesCompareDialog
        dialog = TimeseriesCompareDialog(window)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.show()

    def _open_mosaic() -> None:
        if not experimental_enabled(window):
            return
        from dialogs.mosaic import MosaicDialog
        dialog = MosaicDialog(window)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def _open_ai_pack_settings(_checked: bool = False) -> None:
        refresh_ai_pack_action(window)
        if (banner := getattr(window, "accelerator_banner", None)) is not None:
            banner.open_settings()

    file_menu = _add_submenu(menubar, window, "menu_file")
    _populate(file_menu, window, (
        ("action_new_window", _safe_call(window, "open_new_window"), {"shortcut": "Ctrl+Shift+N", "trans_key": "action_new_window"}),
        None,
        ("action_open_folder", window.open_folder_dialog, {"shortcut": "Ctrl+O"}),
        ("action_open_frames", window.source_manager.prompt_and_load_frames),
        ("action_open_video", window.open_video_dialog, {"shortcut": "Ctrl+Shift+O"}),
        ("menu", "menu_recent", ()),
        None,
        ("menu_open_project", window.open_project_dialog, {"shortcut": "Ctrl+Alt+O"}),
        ("menu", "menu_recent_projects", (), {"set_trans_key": True}),
        ("menu_save_project", lambda: window.save_project_dialog(save_as=False), {"shortcut": "Ctrl+Alt+S"}),
        ("menu_save_project_as", lambda: window.save_project_dialog(save_as=True)),
        None,
        ("menu_open_template", window.open_template_dialog),
        ("menu_save_template", window.save_template_dialog),
        None,
        ("action_save", window.export_manager.save_result, {"shortcut": "Ctrl+S"}),
        ("menu_export_all", window.output_manager.export_all_results),
        ("action_export_layered_psd", _safe_call(window.export_manager, "export_layered_psd_dialog"), {"trans_key": "action_export_layered_psd"}),
        ("action_export_contrast_map", _safe_call(window.export_manager, "export_contrast_map_dialog"), {"trans_key": "action_export_contrast_map"}),
        None,
        ("menu", "menu_save_stack", (
            ("menu", "menu_registered_stack", _stack_export_entries(window, "reg", "registered", window.export_manager.save_result_stack, "Ctrl+Shift+S")),
            ("menu", "menu_input_stack", _stack_export_entries(window, "input", "input", window.export_manager.save_processed_input_stack)),
        )),
        ("action_export_html_animation", lambda: window.export_manager.export_html_animation(), {"trans_key": "action_export_html_animation"}),
        None,
        ("action_clear_stack", window.source_manager.clear_image_stack, {"shortcut": "Ctrl+W"}),
        None,
        ("action_exit", window.close, {"shortcut": "Ctrl+Q"}),
    ))

    edit_menu = _add_submenu(menubar, window, "menu_edit")
    _populate(edit_menu, window, (
        ("action_undo", window.undo, {"text_key": "menu_undo", "trans_key": "menu_undo", "shortcut": "Ctrl+Z", "enabled": False}),
        ("action_redo", window.redo, {"text_key": "menu_redo", "trans_key": "menu_redo", "shortcut": "Ctrl+Y", "enabled": False}),
        None,
        ("menu", "menu_rotate_flip", (
            ("action_rotate_90_cw", lambda: _rotate_stack(window, "ROTATE_90_CLOCKWISE")),
            ("action_rotate_90_ccw", lambda: _rotate_stack(window, "ROTATE_90_COUNTERCLOCKWISE")),
            ("action_rotate_180", lambda: _rotate_stack(window, "ROTATE_180")),
            None,
            ("action_flip_h", lambda: window.flip_stack(1)),
            ("action_flip_v", lambda: window.flip_stack(0)),
        )),
        ("action_resize", window.resize_all_images, {"enabled": False, "attr": "resize_action"}),
        None,
        ("menu", "menu_retouch", (
            ("action_retouch", window.show_retouch_dialog, {"text_key": "retouch_from_workspace", "trans_key": "retouch_from_workspace", "shortcut": "Ctrl+T", "tooltip_key": "action_retouch_hint"}),
            ("standalone_retouch_action", window.show_standalone_retouch, {"text_key": "retouch_from_file", "trans_key": "retouch_from_file"}),
        )),
        None,
        ("action_reset_stack", window.source_manager.reset_current_stack, {"text_key": "menu_reset_stack", "trans_key": "menu_reset_stack"}),
    ))

    batch_menu = _add_submenu(menubar, window, "menu_tools", tooltips_visible=True)
    _populate(batch_menu, window, (
        ("action_find_command", _find_command, {"shortcut": "Ctrl+K", "tooltip_key": "find_command_hint"}),
        None,
        ("action_batch_process", window.show_batch_processing_dialog),
        ("action_watch_folder", _safe_call(window, "show_watch_folder_dialog"), {"trans_key": "action_watch_folder", "tooltip_key": "action_watch_folder_hint"}),
        ("action_render_queue", _safe_call(window, "show_render_queue_dialog"), {"trans_key": "action_render_queue", "tooltip_key": "action_render_queue_hint"}),
        ("action_render_substacks", _safe_call(window, "show_render_substacks_dialog"), {"trans_key": "action_render_substacks", "tooltip_key": "action_render_substacks_hint"}),
        None,
        ("action_method_compare", window.show_compare_dialog, {"tooltip_key": "action_method_compare_hint"}),
        ("action_timeseries_compare", _open_timeseries_compare, {"trans_key": "action_timeseries_compare", "tooltip_key": "action_timeseries_compare_hint"}),
        ("action_live_preview", _safe_call(window, "open_live_preview"), {"trans_key": "action_live_preview", "tooltip_key": "btn_live_preview_hint"}),
        ("menu_depth_map", window.show_depth_map_dialog, {"trans_key": "menu_depth_map"}),
        None,
        ("action_center_crop_stack", lambda: window.output_manager.center_crop_stack(), {"trans_key": "action_center_crop_stack", "tooltip_key": "action_center_crop_stack_hint"}),
        ("action_align_crop_stack", lambda: window.render_manager.start_align_crop_stack(), {"trans_key": "action_align_crop_stack", "tooltip_key": "action_align_crop_stack_hint"}),
        ("converter_title", _open_converter, {"trans_key": "converter_title"}),
        ("mosaic_title", _open_mosaic, {"text_key": "mosaic_experimental", "trans_key": "mosaic_experimental"}),
        None,
        ("menu", "menu_scale_bar", (
            ("action_scale_add", window.show_scale_bar_dialog),
            ("menu", "menu_scale_remove", _target_remove_entries("action_scale_remove_", "scalebar_remove_", window.remove_scale_bar, ("source", "output")), {"set_trans_key": True}),
        ), {"set_trans_key": True}),
        ("menu", "menu_labels", (
            ("action_add_label", window.label_manager.show_add_label_dialog, {"enabled": False, "attr": "add_label_action"}),
            ("menu", "menu_remove_labels", (
                ("action_del_reg_label", window.label_manager.delete_registered_labels, {"text_key": "label_target_registered", "trans_key": "label_target_registered", "enabled": False, "attr": "del_reg_label_action"}),
                ("action_del_output_label", window.label_manager.delete_output_labels, {"text_key": "label_target_output", "trans_key": "label_target_output", "enabled": False, "attr": "del_output_label_action"}),
                ("action_del_input_label", window.label_manager.delete_input_labels, {"text_key": "label_target_input", "trans_key": "label_target_input", "enabled": False, "attr": "del_input_label_action"}),
                None,
                ("action_del_all_labels", window.label_manager.delete_all_labels, {"text_key": "action_del_all_labels", "trans_key": "action_del_all_labels", "enabled": False, "attr": "del_all_labels_action"}),
            ), {"set_trans_key": True}),
        ), {"set_trans_key": True}),
        ("menu", "menu_watermark", (
            ("action_watermark_add", window.show_watermark_dialog, {"enabled": False, "trans_key": "action_watermark_add"}),
            ("menu", "menu_watermark_remove", _target_remove_entries("action_watermark_remove_", "watermark_remove_", window.remove_watermark, ("source", "registered", "output")), {"set_trans_key": True}),
        ), {"set_trans_key": True}),
    ))
    refresh_mosaic_action(window)
    if (sync_substacks := getattr(window, "_sync_substack_actions", None)) is not None:
        sync_substacks()
        batch_menu.aboutToShow.connect(sync_substacks)
    update_development_actions(window)

    if "core.multi_focus_fusion" in sys.modules:
        # Already imported (e.g. tests monkeypatching the fusion stack): keep the
        # exact synchronous evaluation.
        from fusion_methods import neural_runtime
        from core.multi_focus_fusion import is_ai_fusion_available, neural_device_kind, openfocus_gpu_available
        gpu_kind, opencl = neural_device_kind(), openfocus_gpu_available()
        runtime_installed = is_ai_fusion_available() if gpu_kind is None else False
        gpu_enabled = neural_runtime.is_accelerator(gpu_kind) or opencl is True or opencl is None or (gpu_kind is None and runtime_installed)
    else:
        # Cold startup: never pull numpy/cv2/PIL/rawpy in just to decide the
        # initial GPU action state. Unprobed, openfocus_gpu_available() is
        # None, which always enables the action; the aboutToShow refresh below
        # re-evaluates the real state when the user opens Settings.
        gpu_kind = opencl = runtime_installed = None
        gpu_enabled = True

    settings_menu = _add_submenu(menubar, window, "menu_settings", tooltips_visible=True)
    _populate(settings_menu, window, (
        ("action_advanced_settings", window.show_advanced_settings_dialog, {"text_key": "advanced_settings_title", "trans_key": "advanced_settings_title", "tooltip_key": "advanced_settings_hint"}),
        None,
        ("action_raw_develop", _safe_call(window, "show_raw_develop_dialog"), {"text_key": "raw_develop_title", "trans_key": "raw_develop_title", "tooltip_key": "raw_develop_menu_hint"}),
        ("action_ui_icc_preview", lambda checked: getattr(window, "set_ui_icc_preview", lambda *_a: None)(checked), {"checkable": True, "checked": bool(getattr(window, "enable_ui_icc_preview", True)), "tooltip_key": "action_ui_icc_preview_hint", "trans_key": "action_ui_icc_preview"}),
        None,
        ("action_gpu_accel", window.set_use_gpu, {"checkable": True, "checked": bool(gpu_enabled and getattr(window, "use_gpu", True)), "enabled": gpu_enabled, "tooltip_key": "msg_gpu_accel_hint" if gpu_enabled else "msg_gpu_accel_unavailable"}),
        ("action_ai_pack", _open_ai_pack_settings, {"text_key": "ai_pack_title", "trans_key": "ai_pack_title", "checkable": True}),
        None,
    ))
    settings_menu.aboutToShow.connect(lambda: refresh_ai_pack_action(window))
    if (refresh_gpu := getattr(window, "_refresh_gpu_action", None)) is not None:
        settings_menu.aboutToShow.connect(refresh_gpu)
    if (opencl is None or (gpu_kind is None and runtime_installed)) and hasattr(window, "_probe_device_kind_async"):
        settings_menu.aboutToShow.connect(window._probe_device_kind_async)

    theme_menu = _add_submenu(settings_menu, window, "menu_theme", set_trans_key=True)
    _build_radio_group(theme_menu, window, [(c, trans.t(f"theme_{c}"), f"theme_{c}") for c in (*PALETTES, "system")], key_prefix="theme_", active_value=getattr(window, "theme_mode", "light"), on_select=lambda c: window.apply_theme(c))

    font_menu = _add_submenu(settings_menu, window, "menu_ui_font")
    _build_radio_group(font_menu, window, [(m, trans.t(f"ui_font_{m}"), f"ui_font_{m}") for m in ("large", "medium", "small", "custom")], key_prefix="ui_font_", active_value=getattr(window, "font_size_mode", "medium"), on_select=lambda m: window.set_ui_font_size(m))

    lang_menu = _add_submenu(settings_menu, window, "menu_language")
    lang_group = QActionGroup(window)
    lang_group.setExclusive(True)

    def select_language(action: QAction) -> None:
        code = action.data()
        window.set_language(code)
        if trans.current_lang != code:
            lang_group.removeAction(action)
            lang_menu.removeAction(action)
            window.ui_objs.pop(f"action_lang_{code}", None)
            action.deleteLater()
            if (active := window.ui_objs.get(f"action_lang_{trans.current_lang}")) is not None:
                active.setChecked(True)

    lang_group.triggered.connect(select_language)
    for code, label in trans.menu_languages():
        act = QAction(label, window)
        act.setCheckable(True)
        act.setChecked(trans.current_lang == code)
        act.setData(code)
        lang_group.addAction(act)
        lang_menu.addAction(act)
        window.ui_objs[f"action_lang_{code}"] = act

    _populate(settings_menu, window, (None, ("action_restore_defaults", window.restore_default_settings, {"trans_key": "action_restore_defaults"})))

    account_menu = _add_submenu(menubar, window, "menu_account", set_trans_key=True, object_name="menu_account", control_id="menu_account")
    _populate(account_menu, window, (
        ("action_my_account", _safe_call(window, "open_account_center", 0), {"text_key": "menu_account_center", "trans_key": "menu_account_center", "object_name": "action_my_account"}),
        ("action_message_box", _safe_call(window, "open_account_center", 1), {"text_key": "menu_message_box", "trans_key": "menu_message_box", "object_name": "action_message_box"}),
    ))

    gallery_menu = _add_submenu(menubar, window, "menu_gallery", set_trans_key=True, object_name="menu_gallery", control_id="menu_gallery")
    _populate(gallery_menu, window, (
        ("action_open_gallery", _safe_call(window, "open_gallery_hub", 0), {"text_key": "menu_gallery_hub", "trans_key": "menu_gallery_hub", "object_name": "action_open_gallery"}),
        ("action_gallery_showcase", _safe_call(window, "open_gallery_showcase"), {"text_key": "menu_gallery_showcase", "trans_key": "menu_gallery_showcase", "object_name": "action_gallery_showcase"}),
        ("action_gallery_screensaver", _safe_call(window, "open_gallery_screensaver"), {"text_key": "menu_gallery_screensaver", "trans_key": "menu_gallery_screensaver", "object_name": "action_gallery_screensaver"}),
        None,
        ("action_my_downloads", _safe_call(window, "open_gallery_downloads"), {"text_key": "menu_my_downloads", "trans_key": "menu_my_downloads", "object_name": "action_my_downloads"}),
    ))

    help_menu = _add_submenu(menubar, window, "menu_help")
    _populate(help_menu, window, (
        ("action_account", window.show_account_dialog, {"text_key": "account_heading", "trans_key": "account_heading"}),
        None,
        ("menu_guided_tour", lambda: getattr(window, "start_guided_tour", lambda **_k: None)(load_demo_if_empty=True), {"trans_key": "menu_guided_tour"}),
        ("menu_github_manual", _open_github_manual),
        None,
        ("action_send_feedback", window.show_feedback_dialog, {"tooltip_key": "action_send_feedback_hint"}),
        ("action_contact", window.show_contact_info),
        ("support_title", lambda: _show_support_dialog(window), {"trans_key": "support_title"}),
        None,
        ("menu_check_updates", window.check_for_updates, {"text": format_check_updates_label()}),
        ("action_install_update", window.install_update_now, {"text": trans.t("menu_install_update").format(version=""), "trans_key": "menu_install_update", "visible": False}),
        ("menu_about", lambda: _show_about_dialog(window), {"trans_key": "menu_about"}),
    ))
    help_menu.aboutToShow.connect(lambda: getattr(window, "_refresh_account_action", lambda: None)())

    for menu_key, hint_key, set_trans in (
        ("menu_community_dev", "community_development_unavailable_hint", True),
        ("menu_extensions", "development_unavailable_hint", False),
    ):
        placeholder = QMenu(trans.t(menu_key), menubar)
        placeholder.setEnabled(False)
        if set_trans:
            placeholder.setProperty("trans_key", menu_key)
        unavail = placeholder.addAction(trans.t("development_unavailable_hint"))
        unavail.setEnabled(False)
        if set_trans:
            unavail.setProperty("trans_key", "development_unavailable_hint")
        menubar.addMenu(placeholder)
        window.ui_objs[menu_key] = placeholder
        window.ui_objs[hint_key] = unavail

    from core.developer_options import is_community_enabled
    apply_community_menu_visibility(window, is_community_enabled())
