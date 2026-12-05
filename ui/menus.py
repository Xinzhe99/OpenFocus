from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QAction, QActionGroup, QDesktopServices
from PyQt6.QtWidgets import QMainWindow, QMenu
from locales import trans
from utils.design_tokens import PALETTES


_COMMUNITY_MENU_KEYS = ('menu_account', 'menu_gallery')
_COMMUNITY_ACTION_KEYS = (
    'action_my_account',
    'action_message_box',
    'action_open_gallery',
    'action_gallery_showcase',
    'action_gallery_screensaver',
    'action_my_downloads',
)


def apply_community_menu_visibility(window: QMainWindow, enabled: bool) -> None:
    """Show/hide live Community menus while displaying disabled placeholder when locked."""
    visible = bool(enabled)
    ui_objs = getattr(window, 'ui_objs', None) or {}
    for key in _COMMUNITY_MENU_KEYS:
        menu = ui_objs.get(key)
        if menu is not None:
            menu.setEnabled(visible)
            menu_action = menu.menuAction()
            if menu_action is not None:
                menu_action.setVisible(visible)
                menu_action.setEnabled(visible)
    for key in _COMMUNITY_ACTION_KEYS:
        action = ui_objs.get(key)
        if action is not None:
            action.setVisible(visible)
            action.setEnabled(visible)
    community_dev = ui_objs.get('menu_community_dev')
    if community_dev is not None:
        community_dev.setEnabled(False)
        dev_action = community_dev.menuAction()
        if dev_action is not None:
            dev_action.setVisible(not visible)
            dev_action.setEnabled(False)
    help_account = ui_objs.get('action_account')
    if help_account is not None:
        help_account.setVisible(True)


def format_check_updates_label() -> str:
    """Return localized Check for Updates label suffixed with the current version."""
    from constants import app_display_version
    return f"{trans.t('menu_check_updates')} (v{app_display_version()})"


def is_ai_accelerator_pack_installed(window=None) -> bool:
    """Return True when the optional AI inference accelerator pack is installed."""
    banner = getattr(window, 'accelerator_banner', None) if window is not None else None
    status = getattr(banner, 'status', None)
    if status is not None and hasattr(status, 'installed'):
        return bool(status.installed)
    try:
        from core import inference_pack
        return inference_pack.worker_command() is not None
    except Exception:
        return False


def refresh_ai_pack_action(window: QMainWindow) -> None:
    """Sync the AI Accelerator Pack menu checkmark with actual installation state."""
    action = (getattr(window, 'ui_objs', None) or {}).get('action_ai_pack')
    if action is not None:
        if not action.isCheckable():
            action.setCheckable(True)
        action.setChecked(is_ai_accelerator_pack_installed(window))


def update_development_actions(window: QMainWindow) -> None:
    """Retranslate formatted labels after the standard sweep."""
    ui_objs = getattr(window, 'ui_objs', None) or {}
    update_action = ui_objs.get('menu_check_updates')
    if update_action is not None:
        update_action.setText(format_check_updates_label())
    icc_preview_action = ui_objs.get('action_ui_icc_preview')
    if icc_preview_action is not None:
        icc_preview_action.setToolTip(trans.t('action_ui_icc_preview_hint'))


def _show_support_dialog(window):
    from dialogs._community_layout import show_community_dialog
    from dialogs.support import SupportUsDialog
    show_community_dialog(window, SupportUsDialog)


def _show_about_dialog(window):
    from dialogs._community_layout import show_community_dialog
    from dialogs.about import AboutDialog
    show_community_dialog(window, AboutDialog)


def _open_github_manual() -> None:
    # Community language packs may have no published manual.
    language = trans.current_lang if trans.current_lang in trans.PACK_ORDER else 'en'
    QDesktopServices.openUrl(QUrl(
        f'https://github.com/Xinzhe99/OpenFocus/blob/main/docs/USER_MANUAL_{language.upper()}.md'))


def _rotate_stack(window: QMainWindow, rotation_attr: str) -> None:
    import cv2
    window.rotate_stack(getattr(cv2, rotation_attr))


def setup_menus(window: QMainWindow) -> None:
    """Configure the main menu bar and attach actions to the window."""
    menubar = window.menuBar()
    
    # Initialize the ui_objs container if not present
    if not hasattr(window, 'ui_objs'):
        window.ui_objs = {}

    # --- File Menu ---
    file_menu = menubar.addMenu(trans.t('menu_file'))
    window.ui_objs['menu_file'] = file_menu

    open_action = QAction(trans.t('action_open_folder'), window)
    open_action.setShortcut("Ctrl+O")
    open_action.triggered.connect(window.open_folder_dialog)
    file_menu.addAction(open_action)
    window.ui_objs['action_open_folder'] = open_action

    open_frames_action = QAction(trans.t('action_open_frames'), window)
    open_frames_action.triggered.connect(window.source_manager.prompt_and_load_frames)
    file_menu.addAction(open_frames_action)
    window.ui_objs['action_open_frames'] = open_frames_action

    open_video_action = QAction(trans.t('action_open_video'), window)
    open_video_action.setShortcut("Ctrl+Shift+O")
    open_video_action.triggered.connect(window.open_video_dialog)
    file_menu.addAction(open_video_action)
    window.ui_objs['action_open_video'] = open_video_action

    # Recent files submenu (items filled in by window.rebuild_recent_menu())
    recent_menu = file_menu.addMenu(trans.t('menu_recent'))
    window.ui_objs['menu_recent'] = recent_menu

    file_menu.addSeparator()

    open_project_action = QAction(trans.t('menu_open_project'), window)
    open_project_action.setShortcut("Ctrl+Alt+O")
    open_project_action.triggered.connect(window.open_project_dialog)
    file_menu.addAction(open_project_action)
    window.ui_objs['menu_open_project'] = open_project_action

    # Recent projects submenu (items filled in by rebuild_recent_projects_menu())
    recent_proj_menu = file_menu.addMenu(trans.t('menu_recent_projects'))
    recent_proj_menu.setProperty("trans_key", 'menu_recent_projects')
    window.ui_objs['menu_recent_projects'] = recent_proj_menu

    save_project_action = QAction(trans.t('menu_save_project'), window)
    save_project_action.setShortcut("Ctrl+Alt+S")
    save_project_action.triggered.connect(lambda: window.save_project_dialog(save_as=False))
    file_menu.addAction(save_project_action)
    window.ui_objs['menu_save_project'] = save_project_action

    save_project_as_action = QAction(trans.t('menu_save_project_as'), window)
    save_project_as_action.triggered.connect(lambda: window.save_project_dialog(save_as=True))
    file_menu.addAction(save_project_as_action)
    window.ui_objs['menu_save_project_as'] = save_project_as_action

    file_menu.addSeparator()

    open_template_action = QAction(trans.t('menu_open_template'), window)
    open_template_action.triggered.connect(window.open_template_dialog)
    file_menu.addAction(open_template_action)
    window.ui_objs['menu_open_template'] = open_template_action

    save_template_action = QAction(trans.t('menu_save_template'), window)
    save_template_action.triggered.connect(window.save_template_dialog)
    file_menu.addAction(save_template_action)
    window.ui_objs['menu_save_template'] = save_template_action

    file_menu.addSeparator()

    save_action = QAction(trans.t('action_save'), window)
    save_action.setShortcut("Ctrl+S")
    save_action.triggered.connect(window.export_manager.save_result)
    file_menu.addAction(save_action)
    window.ui_objs['action_save'] = save_action

    export_all_action = QAction(trans.t('menu_export_all'), window)
    export_all_action.triggered.connect(window.output_manager.export_all_results)
    file_menu.addAction(export_all_action)
    window.ui_objs['menu_export_all'] = export_all_action

    export_psd_action = QAction(trans.t('action_export_layered_psd'), window)
    export_psd_action.setProperty('trans_key', 'action_export_layered_psd')
    export_psd_action.triggered.connect(
        lambda: getattr(window.export_manager, 'export_layered_psd_dialog', lambda: None)()
    )
    file_menu.addAction(export_psd_action)
    window.ui_objs['action_export_layered_psd'] = export_psd_action

    export_contrast_action = QAction(trans.t('action_export_contrast_map'), window)
    export_contrast_action.setProperty('trans_key', 'action_export_contrast_map')
    export_contrast_action.triggered.connect(
        lambda: getattr(window.export_manager, 'export_contrast_map_dialog', lambda: None)()
    )
    file_menu.addAction(export_contrast_action)
    window.ui_objs['action_export_contrast_map'] = export_contrast_action

    file_menu.addSeparator()

    save_stack_menu = file_menu.addMenu(trans.t('menu_save_stack'))
    window.ui_objs['menu_save_stack'] = save_stack_menu

    registered_stack_menu = save_stack_menu.addMenu(trans.t('menu_registered_stack'))
    window.ui_objs['menu_registered_stack'] = registered_stack_menu

    save_reg_folder_action = QAction(trans.t('action_save_folder'), window)
    save_reg_folder_action.setShortcut("Ctrl+Shift+S")
    save_reg_folder_action.triggered.connect(window.export_manager.save_result_stack)
    save_reg_folder_action.setProperty("trans_key", 'action_save_folder')
    registered_stack_menu.addAction(save_reg_folder_action)
    window.ui_objs['action_save_folder_reg'] = save_reg_folder_action

    save_reg_gif_action = QAction(trans.t('action_save_gif'), window)
    save_reg_gif_action.triggered.connect(lambda: window.export_manager.save_as_gif(target_type="registered"))
    save_reg_gif_action.setProperty("trans_key", 'action_save_gif')
    registered_stack_menu.addAction(save_reg_gif_action)
    window.ui_objs['action_save_gif_reg'] = save_reg_gif_action

    save_reg_mtiff_action = QAction(trans.t('action_save_multipage_tiff'), window)
    save_reg_mtiff_action.triggered.connect(
        lambda: window.export_manager.save_stack_as_multipage_tiff("registered"))
    save_reg_mtiff_action.setProperty("trans_key", 'action_save_multipage_tiff')
    registered_stack_menu.addAction(save_reg_mtiff_action)
    window.ui_objs['action_save_mtiff_reg'] = save_reg_mtiff_action

    save_reg_video_action = QAction(trans.t('action_save_video'), window)
    save_reg_video_action.triggered.connect(
        lambda: window.export_manager.save_as_video(target_type="registered"))
    save_reg_video_action.setProperty("trans_key", 'action_save_video')
    registered_stack_menu.addAction(save_reg_video_action)
    window.ui_objs['action_save_video_reg'] = save_reg_video_action

    input_stack_menu = save_stack_menu.addMenu(trans.t('menu_input_stack'))
    window.ui_objs['menu_input_stack'] = input_stack_menu

    save_input_folder_action = QAction(trans.t('action_save_folder'), window)
    save_input_folder_action.triggered.connect(window.export_manager.save_processed_input_stack)
    save_input_folder_action.setProperty("trans_key", 'action_save_folder')
    input_stack_menu.addAction(save_input_folder_action)
    window.ui_objs['action_save_folder_input'] = save_input_folder_action

    save_input_gif_action = QAction(trans.t('action_save_gif'), window)
    save_input_gif_action.triggered.connect(lambda: window.export_manager.save_as_gif(target_type="input"))
    save_input_gif_action.setProperty("trans_key", 'action_save_gif')
    input_stack_menu.addAction(save_input_gif_action)
    window.ui_objs['action_save_gif_input'] = save_input_gif_action

    save_input_mtiff_action = QAction(trans.t('action_save_multipage_tiff'), window)
    save_input_mtiff_action.triggered.connect(
        lambda: window.export_manager.save_stack_as_multipage_tiff("input"))
    save_input_mtiff_action.setProperty("trans_key", 'action_save_multipage_tiff')
    input_stack_menu.addAction(save_input_mtiff_action)
    window.ui_objs['action_save_mtiff_input'] = save_input_mtiff_action

    save_input_video_action = QAction(trans.t('action_save_video'), window)
    save_input_video_action.triggered.connect(
        lambda: window.export_manager.save_as_video(target_type="input"))
    save_input_video_action.setProperty("trans_key", 'action_save_video')
    input_stack_menu.addAction(save_input_video_action)
    window.ui_objs['action_save_video_input'] = save_input_video_action

    export_html_action = QAction(trans.t('action_export_html_animation'), window)
    export_html_action.setProperty("trans_key", 'action_export_html_animation')
    export_html_action.triggered.connect(
        lambda: window.export_manager.export_html_animation())
    file_menu.addAction(export_html_action)
    window.ui_objs['action_export_html_animation'] = export_html_action

    file_menu.addSeparator()

    clear_action = QAction(trans.t('action_clear_stack'), window)
    clear_action.setShortcut("Ctrl+W")
    clear_action.triggered.connect(window.source_manager.clear_image_stack)
    file_menu.addAction(clear_action)
    window.ui_objs['action_clear_stack'] = clear_action

    file_menu.addSeparator()

    exit_action = QAction(trans.t('action_exit'), window)
    exit_action.setShortcut("Ctrl+Q")
    exit_action.triggered.connect(window.close)
    file_menu.addAction(exit_action)
    window.ui_objs['action_exit'] = exit_action

    # --- Edit Menu ---
    edit_menu = menubar.addMenu(trans.t('menu_edit'))
    window.ui_objs['menu_edit'] = edit_menu

    undo_action = QAction(trans.t('menu_undo'), window)
    undo_action.setShortcut("Ctrl+Z")
    undo_action.setProperty("trans_key", 'menu_undo')
    undo_action.triggered.connect(window.undo)
    undo_action.setEnabled(False)
    edit_menu.addAction(undo_action)
    window.ui_objs['action_undo'] = undo_action

    redo_action = QAction(trans.t('menu_redo'), window)
    redo_action.setShortcut("Ctrl+Y")
    redo_action.setProperty("trans_key", 'menu_redo')
    redo_action.triggered.connect(window.redo)
    redo_action.setEnabled(False)
    edit_menu.addAction(redo_action)
    window.ui_objs['action_redo'] = redo_action

    edit_menu.addSeparator()

    orientation_menu = edit_menu.addMenu(trans.t('menu_rotate_flip'))
    window.ui_objs['menu_rotate_flip'] = orientation_menu

    rotate_90_cw_action = QAction(trans.t('action_rotate_90_cw'), window)
    rotate_90_cw_action.triggered.connect(lambda: _rotate_stack(window, 'ROTATE_90_CLOCKWISE'))
    orientation_menu.addAction(rotate_90_cw_action)
    window.ui_objs['action_rotate_90_cw'] = rotate_90_cw_action

    rotate_90_ccw_action = QAction(trans.t('action_rotate_90_ccw'), window)
    rotate_90_ccw_action.triggered.connect(lambda: _rotate_stack(window, 'ROTATE_90_COUNTERCLOCKWISE'))
    orientation_menu.addAction(rotate_90_ccw_action)
    window.ui_objs['action_rotate_90_ccw'] = rotate_90_ccw_action

    rotate_180_action = QAction(trans.t('action_rotate_180'), window)
    rotate_180_action.triggered.connect(lambda: _rotate_stack(window, 'ROTATE_180'))
    orientation_menu.addAction(rotate_180_action)
    window.ui_objs['action_rotate_180'] = rotate_180_action

    orientation_menu.addSeparator()

    flip_horizontal_action = QAction(trans.t('action_flip_h'), window)
    flip_horizontal_action.triggered.connect(lambda: window.flip_stack(1))
    orientation_menu.addAction(flip_horizontal_action)
    window.ui_objs['action_flip_h'] = flip_horizontal_action

    flip_vertical_action = QAction(trans.t('action_flip_v'), window)
    flip_vertical_action.triggered.connect(lambda: window.flip_stack(0))
    orientation_menu.addAction(flip_vertical_action)
    window.ui_objs['action_flip_v'] = flip_vertical_action

    window.resize_action = QAction(trans.t('action_resize'), window)
    window.resize_action.triggered.connect(window.resize_all_images)
    window.resize_action.setEnabled(False)
    edit_menu.addAction(window.resize_action)
    window.ui_objs['action_resize'] = window.resize_action

    edit_menu.addSeparator()

    retouch_menu = edit_menu.addMenu(trans.t('menu_retouch'))
    window.ui_objs['menu_retouch'] = retouch_menu

    retouch_action = QAction(trans.t('retouch_from_workspace'), window)
    retouch_action.setShortcut("Ctrl+T")
    retouch_action.setToolTip(trans.t('action_retouch_hint'))
    retouch_action.triggered.connect(window.show_retouch_dialog)
    retouch_menu.addAction(retouch_action)
    window.ui_objs['action_retouch'] = retouch_action
    retouch_action.setProperty('trans_key', 'retouch_from_workspace')

    standalone_retouch = QAction(trans.t('retouch_from_file'), window)
    standalone_retouch.setProperty('trans_key', 'retouch_from_file')
    standalone_retouch.triggered.connect(window.show_standalone_retouch)
    retouch_menu.addAction(standalone_retouch)
    window.ui_objs['standalone_retouch_action'] = standalone_retouch

    edit_menu.addSeparator()

    reset_stack_action = QAction(trans.t('menu_reset_stack'), window)
    reset_stack_action.setProperty('trans_key', 'menu_reset_stack')
    reset_stack_action.triggered.connect(window.source_manager.reset_current_stack)
    edit_menu.addAction(reset_stack_action)
    window.ui_objs['action_reset_stack'] = reset_stack_action

    # --- Tools Menu ---
    batch_menu = menubar.addMenu(trans.t('menu_tools'))
    batch_menu.setToolTipsVisible(True)
    window.ui_objs['menu_tools'] = batch_menu

    batch_action = QAction(trans.t('action_batch_process'), window)
    batch_action.triggered.connect(window.show_batch_processing_dialog)
    batch_menu.addAction(batch_action)
    window.ui_objs['action_batch_process'] = batch_action

    watch_folder_action = QAction(trans.t('action_watch_folder'), window)
    watch_folder_action.setProperty('trans_key', 'action_watch_folder')
    watch_folder_action.setToolTip(trans.t('action_watch_folder_hint'))
    watch_folder_action.triggered.connect(
        lambda: getattr(window, 'show_watch_folder_dialog', lambda: None)()
    )
    batch_menu.addAction(watch_folder_action)
    window.ui_objs['action_watch_folder'] = watch_folder_action

    render_queue_action = QAction(trans.t('action_render_queue'), window)
    render_queue_action.setToolTip(trans.t('action_render_queue_hint'))
    render_queue_action.setProperty('trans_key', 'action_render_queue')
    render_queue_action.triggered.connect(
        lambda: getattr(window, 'show_render_queue_dialog', lambda: None)()
    )
    batch_menu.addAction(render_queue_action)
    window.ui_objs['action_render_queue'] = render_queue_action

    render_substacks_action = QAction(trans.t('action_render_substacks'), window)
    render_substacks_action.setProperty('trans_key', 'action_render_substacks')
    render_substacks_action.setToolTip(trans.t('action_render_substacks_hint'))
    render_substacks_action.triggered.connect(
        lambda: getattr(window, 'show_render_substacks_dialog', lambda *_a, **_k: None)()
    )
    batch_menu.addAction(render_substacks_action)
    window.ui_objs['action_render_substacks'] = render_substacks_action
    sync_substacks = getattr(window, '_sync_substack_actions', None)
    if sync_substacks is not None:
        sync_substacks()
        batch_menu.aboutToShow.connect(sync_substacks)

    crop_stack_action = QAction(trans.t('action_center_crop_stack'), window)
    crop_stack_action.setProperty('trans_key', 'action_center_crop_stack')
    crop_stack_action.setToolTip(trans.t('action_center_crop_stack_hint'))
    crop_stack_action.triggered.connect(lambda: window.output_manager.center_crop_stack())
    batch_menu.addAction(crop_stack_action)
    window.ui_objs['action_center_crop_stack'] = crop_stack_action

    batch_menu.addSeparator()

    compare_action = QAction(trans.t('action_method_compare'), window)
    compare_action.setToolTip(trans.t('action_method_compare_hint'))
    compare_action.triggered.connect(window.show_compare_dialog)
    batch_menu.addAction(compare_action)
    window.ui_objs['action_method_compare'] = compare_action

    live_preview_action = QAction(trans.t('action_live_preview'), window)
    live_preview_action.setProperty('trans_key', 'action_live_preview')
    live_preview_action.setToolTip(trans.t('btn_live_preview_hint'))
    live_preview_action.triggered.connect(
        lambda: getattr(window, 'open_live_preview', lambda *_a, **_k: None)()
    )
    batch_menu.addAction(live_preview_action)
    window.ui_objs['action_live_preview'] = live_preview_action

    depth_action = QAction(trans.t('menu_depth_map'), window)
    depth_action.triggered.connect(window.show_depth_map_dialog)
    depth_action.setProperty("trans_key", 'menu_depth_map')
    batch_menu.addAction(depth_action)
    window.ui_objs['menu_depth_map'] = depth_action

    batch_menu.addSeparator()

    def open_converter():
        from dialogs.batch_converter import BatchConverterDialog
        dialog = BatchConverterDialog(window)
        dialog.finished.connect(dialog.deleteLater)
        dialog.exec()

    converter_action = QAction(trans.t('converter_title'), window)
    converter_action.setProperty('trans_key', 'converter_title')
    converter_action.triggered.connect(open_converter)
    batch_menu.addAction(converter_action)
    window.ui_objs['converter_title'] = converter_action

    def open_mosaic():
        from dialogs.mosaic import open_mosaic_dialog
        open_mosaic_dialog(window)

    mosaic_action = QAction(trans.t('mosaic_title'), window)
    mosaic_action.setProperty('trans_key', 'mosaic_title')
    mosaic_action.triggered.connect(open_mosaic)
    batch_menu.addAction(mosaic_action)
    window.ui_objs['mosaic_title'] = mosaic_action

    update_development_actions(window)

    batch_menu.addSeparator()

    # Scale bar mirrors Labels: one submenu with "Add/Edit" and a "Remove"
    # section, instead of a loose dialog entry.
    scale_menu = batch_menu.addMenu(trans.t('menu_scale_bar'))
    scale_menu.setProperty("trans_key", 'menu_scale_bar')
    window.ui_objs['menu_scale_bar'] = scale_menu

    scale_add_action = QAction(trans.t('action_scale_add'), window)
    scale_add_action.triggered.connect(window.show_scale_bar_dialog)
    scale_menu.addAction(scale_add_action)
    window.ui_objs['action_scale_add'] = scale_add_action

    scale_remove_menu = scale_menu.addMenu(trans.t('menu_scale_remove'))
    scale_remove_menu.setProperty("trans_key", 'menu_scale_remove')
    window.ui_objs['menu_scale_remove'] = scale_remove_menu

    def _scale_target_action(text_key, where):
        act = QAction(trans.t(text_key), window)
        act.setProperty("trans_key", text_key)
        act.triggered.connect(
            lambda: window.remove_scale_bar(where))
        scale_remove_menu.addAction(act)
        window.ui_objs[f'action_scale_remove_{where}'] = act
        return act

    _scale_target_action('scalebar_remove_source', 'source')
    _scale_target_action('scalebar_remove_output', 'output')
    scale_remove_menu.addSeparator()
    _scale_target_action('scalebar_remove_all', 'all')

    label_menu = batch_menu.addMenu(trans.t('menu_labels'))
    label_menu.setProperty("trans_key", 'menu_labels')
    window.ui_objs['menu_labels'] = label_menu

    window.add_label_action = QAction(trans.t('action_add_label'), window)
    window.add_label_action.triggered.connect(
        window.label_manager.show_add_label_dialog)
    window.add_label_action.setEnabled(False)
    label_menu.addAction(window.add_label_action)
    window.ui_objs['action_add_label'] = window.add_label_action

    # Each target can be cleared independently, including disabled labels.
    remove_menu = label_menu.addMenu(trans.t('menu_remove_labels'))
    remove_menu.setProperty("trans_key", 'menu_remove_labels')
    window.ui_objs['menu_remove_labels'] = remove_menu

    window.del_reg_label_action = QAction(trans.t('label_target_registered'), window)
    window.del_reg_label_action.setProperty("trans_key", 'label_target_registered')
    window.del_reg_label_action.triggered.connect(
        window.label_manager.delete_registered_labels)
    window.del_reg_label_action.setEnabled(False)
    remove_menu.addAction(window.del_reg_label_action)
    window.ui_objs['action_del_reg_label'] = window.del_reg_label_action

    window.del_output_label_action = QAction(trans.t('label_target_output'), window)
    window.del_output_label_action.setProperty("trans_key", 'label_target_output')
    window.del_output_label_action.triggered.connect(
        window.label_manager.delete_output_labels)
    window.del_output_label_action.setEnabled(False)
    remove_menu.addAction(window.del_output_label_action)
    window.ui_objs['action_del_output_label'] = window.del_output_label_action

    window.del_input_label_action = QAction(trans.t('label_target_input'), window)
    window.del_input_label_action.setProperty("trans_key", 'label_target_input')
    window.del_input_label_action.triggered.connect(
        window.label_manager.delete_input_labels)
    window.del_input_label_action.setEnabled(False)
    remove_menu.addAction(window.del_input_label_action)
    window.ui_objs['action_del_input_label'] = window.del_input_label_action

    remove_menu.addSeparator()

    window.del_all_labels_action = QAction(trans.t('action_del_all_labels'), window)
    window.del_all_labels_action.setProperty("trans_key", 'action_del_all_labels')
    window.del_all_labels_action.triggered.connect(
        window.label_manager.delete_all_labels)
    window.del_all_labels_action.setEnabled(False)
    remove_menu.addAction(window.del_all_labels_action)
    window.ui_objs['action_del_all_labels'] = window.del_all_labels_action

    # Watermark mirrors the scale bar: one submenu with "Add/Edit" and a
    # "Remove" section, each target independent.
    watermark_menu = batch_menu.addMenu(trans.t('menu_watermark'))
    watermark_menu.setProperty("trans_key", 'menu_watermark')
    window.ui_objs['menu_watermark'] = watermark_menu

    watermark_add_action = QAction(trans.t('action_watermark_add'), window)
    watermark_add_action.triggered.connect(window.show_watermark_dialog)
    watermark_add_action.setEnabled(False)
    watermark_menu.addAction(watermark_add_action)
    watermark_add_action.setProperty("trans_key", 'action_watermark_add')
    window.ui_objs['action_watermark_add'] = watermark_add_action

    watermark_remove_menu = watermark_menu.addMenu(trans.t('menu_watermark_remove'))
    watermark_remove_menu.setProperty("trans_key", 'menu_watermark_remove')
    window.ui_objs['menu_watermark_remove'] = watermark_remove_menu

    def _watermark_target_action(text_key, where):
        act = QAction(trans.t(text_key), window)
        act.setProperty("trans_key", text_key)
        act.triggered.connect(lambda: window.remove_watermark(where))
        watermark_remove_menu.addAction(act)
        window.ui_objs[f'action_watermark_remove_{where}'] = act
        return act

    _watermark_target_action('watermark_remove_source', 'source')
    _watermark_target_action('watermark_remove_registered', 'registered')
    _watermark_target_action('watermark_remove_output', 'output')
    watermark_remove_menu.addSeparator()
    _watermark_target_action('watermark_remove_all', 'all')


    # --- Settings Menu ---
    settings_menu = menubar.addMenu(trans.t('menu_settings'))
    window.ui_objs['menu_settings'] = settings_menu

    advanced_action = QAction(trans.t("advanced_settings_title"), window)
    advanced_action.setToolTip(trans.t("advanced_settings_hint"))
    advanced_action.triggered.connect(window.show_advanced_settings_dialog)
    settings_menu.addAction(advanced_action)
    # update_ui_text() falls back to the ui_objs key when no trans_key is set,
    # so without this the menu item rendered as "action_advanced_settings"
    # after any language switch.
    advanced_action.setProperty("trans_key", 'advanced_settings_title')
    window.ui_objs['action_advanced_settings'] = advanced_action

    for action_key, show_dialog in (
        ('action_thread_settings', window.show_thread_settings),
        ('action_ai_batch_settings', window.show_ai_batch_settings),
    ):
        action = QAction(trans.t(action_key), window)
        action.setObjectName(action_key)
        action.setProperty('trans_key', action_key)
        action.triggered.connect(show_dialog)
        settings_menu.addAction(action)
        window.ui_objs[action_key] = action

    raw_develop_action = QAction(trans.t("raw_develop_title"), window)
    raw_develop_action.setToolTip(trans.t("raw_develop_menu_hint"))
    raw_develop_action.triggered.connect(
        lambda: getattr(window, "show_raw_develop_dialog", lambda *_a, **_k: None)()
    )
    raw_develop_action.setProperty("trans_key", "raw_develop_title")
    settings_menu.addAction(raw_develop_action)
    window.ui_objs["action_raw_develop"] = raw_develop_action

    icc_preview_action = QAction(trans.t('action_ui_icc_preview'), window)
    icc_preview_action.setCheckable(True)
    icc_preview_action.setChecked(bool(getattr(window, 'enable_ui_icc_preview', True)))
    icc_preview_action.setToolTip(trans.t('action_ui_icc_preview_hint'))
    icc_preview_action.setProperty('trans_key', 'action_ui_icc_preview')
    icc_preview_action.triggered.connect(
        lambda checked: getattr(window, 'set_ui_icc_preview', lambda *_a: None)(checked)
    )
    settings_menu.addAction(icc_preview_action)
    window.ui_objs['action_ui_icc_preview'] = icc_preview_action

    settings_menu.addSeparator()

    # GPU stays reachable here as a quick toggle; it is the one switch users
    # flip often enough to deserve a click instead of two.
    gpu_action = QAction(trans.t('action_gpu_accel'), window)
    gpu_action.setCheckable(True)
    from fusion_methods import neural_runtime
    from core.multi_focus_fusion import (is_ai_fusion_available, neural_device_kind,
                                         openfocus_gpu_available)
    _gpu_kind = neural_device_kind()
    _opencl = openfocus_gpu_available()
    _runtime_installed = is_ai_fusion_available() if _gpu_kind is None else False
    _gpu_enabled = (neural_runtime.is_accelerator(_gpu_kind) or _opencl is True
                    or _opencl is None or (_gpu_kind is None and _runtime_installed))
    _gpu_checked = bool(_gpu_enabled and getattr(window, 'use_gpu', True))
    gpu_action.setChecked(_gpu_checked)
    gpu_action.setEnabled(_gpu_enabled)
    gpu_action.setToolTip(trans.t('msg_gpu_accel_hint') if _gpu_enabled
                          else trans.t('msg_gpu_accel_unavailable'))
    gpu_action.triggered.connect(window.set_use_gpu)
    settings_menu.addAction(gpu_action)
    window.ui_objs['action_gpu_accel'] = gpu_action

    pack_action = QAction(trans.t('ai_pack_title'), window)
    pack_action.setCheckable(True)
    pack_action.setProperty('trans_key', 'ai_pack_title')

    def _open_ai_pack_settings(_checked=False):
        refresh_ai_pack_action(window)
        banner = getattr(window, 'accelerator_banner', None)
        if banner is not None:
            banner.open_settings()

    pack_action.triggered.connect(_open_ai_pack_settings)
    settings_menu.addAction(pack_action)
    window.ui_objs['action_ai_pack'] = pack_action
    settings_menu.aboutToShow.connect(lambda: refresh_ai_pack_action(window))
    # Resolve the backend in the background when the user opens Settings.
    # Device probing must never delay menu construction.
    if (_opencl is None or (_gpu_kind is None and _runtime_installed)) and hasattr(
            window, '_probe_device_kind_async'):
        settings_menu.aboutToShow.connect(window._probe_device_kind_async)

    settings_menu.addSeparator()

    # Theme: light first, it is the fresh-install default. This used to be
    # further down and lost when the Advanced page absorbed the other items.
    theme_menu = settings_menu.addMenu(trans.t('menu_theme'))
    theme_group_theme = QActionGroup(window)
    theme_group_theme.setExclusive(True)
    for theme_code in (*PALETTES, 'system'):
        trans_key = f'theme_{theme_code}'
        act = QAction(trans.t(trans_key), window)
        act.setCheckable(True)
        act.setChecked(getattr(window, 'theme_mode', 'light') == theme_code)
        act.setData(theme_code)
        act.setProperty("trans_key", trans_key)
        act.triggered.connect(
            lambda _checked, code=theme_code: window.apply_theme(code))
        theme_group_theme.addAction(act)
        theme_menu.addAction(act)
        window.ui_objs[trans_key] = act
    window.ui_objs['menu_theme'] = theme_menu
    window.ui_objs['menu_theme'].setProperty("trans_key", 'menu_theme')

    font_menu = settings_menu.addMenu(trans.t('menu_ui_font'))
    font_group = QActionGroup(window)
    font_group.setExclusive(True)
    for mode in ('large', 'medium', 'small', 'custom'):
        key = f'ui_font_{mode}'
        action = font_menu.addAction(trans.t(key))
        action.setCheckable(True)
        action.setChecked(getattr(window, 'font_size_mode', 'medium') == mode)
        action.setData(mode)
        action.setProperty("trans_key", key)
        action.triggered.connect(lambda _checked, choice=mode: window.set_ui_font_size(choice))
        font_group.addAction(action)
        window.ui_objs[key] = action
    window.ui_objs['menu_ui_font'] = font_menu


    # Language Submenu
    lang_menu = settings_menu.addMenu(trans.t('menu_language'))
    window.ui_objs['menu_language'] = lang_menu
    
    lang_group = QActionGroup(window)
    lang_group.setExclusive(True)

    def select_language(action):
        code = action.data()
        window.set_language(code)
        if trans.current_lang != code:
            # An installed pack can still fail when imported on first use.
            lang_group.removeAction(action)
            lang_menu.removeAction(action)
            window.ui_objs.pop(f'action_lang_{code}')
            action.deleteLater()
            active_action = window.ui_objs.get(f'action_lang_{trans.current_lang}')
            if active_action is not None:
                active_action.setChecked(True)

    lang_group.triggered.connect(select_language)
    for code, label in trans.menu_languages():
        act = QAction(label, window)
        act.setCheckable(True)
        act.setChecked(trans.current_lang == code)
        act.setData(code)
        lang_group.addAction(act)
        lang_menu.addAction(act)
        window.ui_objs[f'action_lang_{code}'] = act
    settings_menu.addSeparator()
    restore_action = QAction(trans.t('action_restore_defaults'), window)
    restore_action.setProperty('trans_key', 'action_restore_defaults')
    restore_action.triggered.connect(window.restore_default_settings)
    settings_menu.addAction(restore_action)
    window.ui_objs['action_restore_defaults'] = restore_action

    # --- Account Menu (top-level alongside Edit/Tools/Settings/Help) ---
    account_menu = menubar.addMenu(trans.t('menu_account'))
    account_menu.setObjectName('menu_account')
    account_menu.setProperty('controlId', 'menu_account')
    account_menu.setProperty('trans_key', 'menu_account')
    window.ui_objs['menu_account'] = account_menu

    my_account_action = QAction(trans.t('menu_account_center'), window)
    my_account_action.setObjectName('action_my_account')
    my_account_action.setProperty('trans_key', 'menu_account_center')
    my_account_action.triggered.connect(
        lambda: getattr(window, 'open_account_center', lambda *_a, **_k: None)(0)
    )
    account_menu.addAction(my_account_action)
    window.ui_objs['action_my_account'] = my_account_action

    message_box_action = QAction(trans.t('menu_message_box'), window)
    message_box_action.setObjectName('action_message_box')
    message_box_action.setProperty('trans_key', 'menu_message_box')
    message_box_action.triggered.connect(
        lambda: getattr(window, 'open_account_center', lambda *_a, **_k: None)(1)
    )
    account_menu.addAction(message_box_action)
    window.ui_objs['action_message_box'] = message_box_action

    # --- Gallery Menu (top-level alongside Account/Help; NEVER red dot) ---
    gallery_menu = menubar.addMenu(trans.t('menu_gallery'))
    gallery_menu.setObjectName('menu_gallery')
    gallery_menu.setProperty('controlId', 'menu_gallery')
    gallery_menu.setProperty('trans_key', 'menu_gallery')
    window.ui_objs['menu_gallery'] = gallery_menu

    open_gallery_action = QAction(trans.t('menu_gallery_hub'), window)
    open_gallery_action.setObjectName('action_open_gallery')
    open_gallery_action.setProperty('trans_key', 'menu_gallery_hub')
    open_gallery_action.triggered.connect(
        lambda: getattr(window, 'open_gallery_hub', lambda *_a, **_k: None)(0)
    )
    gallery_menu.addAction(open_gallery_action)
    window.ui_objs['action_open_gallery'] = open_gallery_action

    showcase_action = QAction(trans.t('menu_gallery_showcase'), window)
    showcase_action.setObjectName('action_gallery_showcase')
    showcase_action.setProperty('trans_key', 'menu_gallery_showcase')
    showcase_action.triggered.connect(
        lambda: getattr(window, 'open_gallery_showcase', lambda *_a, **_k: None)()
    )
    gallery_menu.addAction(showcase_action)
    window.ui_objs['action_gallery_showcase'] = showcase_action

    screensaver_action = QAction(trans.t('menu_gallery_screensaver'), window)
    screensaver_action.setObjectName('action_gallery_screensaver')
    screensaver_action.setProperty('trans_key', 'menu_gallery_screensaver')
    screensaver_action.triggered.connect(
        lambda: getattr(window, 'open_gallery_screensaver', lambda *_a, **_k: None)()
    )
    gallery_menu.addAction(screensaver_action)
    window.ui_objs['action_gallery_screensaver'] = screensaver_action

    gallery_menu.addSeparator()
    my_downloads_action = QAction(trans.t('menu_my_downloads'), window)
    my_downloads_action.setObjectName('action_my_downloads')
    my_downloads_action.setProperty('trans_key', 'menu_my_downloads')
    my_downloads_action.triggered.connect(
        lambda: getattr(window, 'open_gallery_downloads', lambda *_a, **_k: None)()
    )
    gallery_menu.addAction(my_downloads_action)
    window.ui_objs['action_my_downloads'] = my_downloads_action

    # --- Help Menu ---
    help_menu = menubar.addMenu(trans.t('menu_help'))
    window.ui_objs['menu_help'] = help_menu
    account_action = QAction(trans.t('account_heading'), window)
    account_action.setProperty('trans_key', 'account_heading')
    account_action.triggered.connect(window.show_account_dialog)
    help_menu.addAction(account_action)
    window.ui_objs['action_account'] = account_action
    help_menu.aboutToShow.connect(
        lambda: getattr(window, '_refresh_account_action', lambda: None)())

    help_menu.addSeparator()

    guided_tour_action = QAction(trans.t('menu_guided_tour'), window)
    guided_tour_action.setProperty('trans_key', 'menu_guided_tour')
    guided_tour_action.triggered.connect(
        lambda: getattr(window, 'start_guided_tour', lambda **_k: None)(load_demo_if_empty=True)
    )
    help_menu.addAction(guided_tour_action)
    window.ui_objs['menu_guided_tour'] = guided_tour_action

    manual_action = QAction(trans.t('menu_github_manual'), window)
    manual_action.triggered.connect(_open_github_manual)
    help_menu.addAction(manual_action)
    window.ui_objs['menu_github_manual'] = manual_action

    help_menu.addSeparator()

    feedback_action = QAction(trans.t('action_send_feedback'), window)
    feedback_action.setToolTip(trans.t('action_send_feedback_hint'))
    feedback_action.triggered.connect(window.show_feedback_dialog)
    help_menu.addAction(feedback_action)
    window.ui_objs['action_send_feedback'] = feedback_action

    contact_action = QAction(trans.t('action_contact'), window)
    contact_action.triggered.connect(window.show_contact_info)
    help_menu.addAction(contact_action)
    window.ui_objs['action_contact'] = contact_action

    support_action = QAction(trans.t('support_title'), window)
    support_action.setProperty('trans_key', 'support_title')
    support_action.triggered.connect(lambda: _show_support_dialog(window))
    help_menu.addAction(support_action)
    window.ui_objs['support_title'] = support_action

    help_menu.addSeparator()

    update_action = QAction(format_check_updates_label(), window)
    update_action.triggered.connect(window.check_for_updates)
    help_menu.addAction(update_action)
    window.ui_objs['menu_check_updates'] = update_action

    # Only visible once a build is downloaded and verified: "update now"
    # applies it instantly and restarts into the restored session.
    install_action = QAction(trans.t('menu_install_update').format(version=""), window)
    install_action.setProperty("trans_key", 'menu_install_update')
    install_action.triggered.connect(window.install_update_now)
    install_action.setVisible(False)
    help_menu.addAction(install_action)
    window.ui_objs['action_install_update'] = install_action

    about_action = QAction(trans.t('menu_about'), window)
    about_action.setProperty('trans_key', 'menu_about')
    about_action.triggered.connect(lambda: _show_about_dialog(window))
    help_menu.addAction(about_action)
    window.ui_objs['menu_about'] = about_action

    community_dev_menu = QMenu(trans.t('menu_community_dev'), menubar)
    community_dev_menu.setEnabled(False)
    community_dev_menu.setProperty('trans_key', 'menu_community_dev')
    community_unavailable = community_dev_menu.addAction(trans.t('development_unavailable_hint'))
    community_unavailable.setEnabled(False)
    community_unavailable.setProperty('trans_key', 'development_unavailable_hint')
    menubar.addMenu(community_dev_menu)
    window.ui_objs['menu_community_dev'] = community_dev_menu
    window.ui_objs['community_development_unavailable_hint'] = community_unavailable

    extensions_menu = QMenu(trans.t('menu_extensions'), menubar)
    extensions_menu.setEnabled(False)
    # Qt's native macOS menu bar hides empty menus.
    unavailable_action = extensions_menu.addAction(trans.t('development_unavailable_hint'))
    unavailable_action.setEnabled(False)
    menubar.addMenu(extensions_menu)
    window.ui_objs['menu_extensions'] = extensions_menu
    window.ui_objs['development_unavailable_hint'] = unavailable_action

    from core.developer_options import is_community_enabled
    apply_community_menu_visibility(window, is_community_enabled())
