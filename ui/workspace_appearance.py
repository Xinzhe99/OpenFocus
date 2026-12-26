"""Theme/font appearance, color preview settings, and full-window retranslation mixin."""
import sys

from PyQt6 import sip
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import QApplication, QDialog, QMenu, QPushButton

from core.algorithms import FUSION_DEFAULT
from core.experimental import fusion_is_legacy
from locales import trans
from ui._main_hooks import log_suppressed, peek_lazy_attr
from ui.algorithm_combo import retranslate_fusion_combo
from utils import get_monospace_font_family, get_ui_font_family
from utils.platform_utils import get_ui_font_families


def apply_font_family(qss: str, ui_font: str, mono_font: str) -> str:
    for stack in ('"Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", sans-serif', '"Segoe UI", "Microsoft YaHei"'):
        qss = qss.replace(stack, ui_font)
    return qss.replace('Consolas, "Segoe UI", monospace', mono_font)


def apply_application_appearance(theme, points) -> None:
    from ui.styles import get_theme_style, set_current_theme
    set_current_theme(theme, font_size=points)
    if (app := QApplication.instance()) is not None:
        app.setPalette(app.style().standardPalette())
        if sys.platform == "win32" and get_ui_font_families() == ("Segoe UI", "Microsoft YaHei", "Arial"):
            # QSS sets the fallback stack; setFamilies() triggers a DirectWrite DB stall on Windows Qt6.
            font = QFont(app.font())
        else:
            font = QFont()
            font.setFamilies(list(get_ui_font_families()))
        font.setPointSize(points)
        app.setFont(font)
        app.setStyleSheet(apply_font_family(
            get_theme_style(theme, font_size=points), get_ui_font_family(), get_monospace_font_family()))


class WorkspaceAppearanceMixin:
    """Theme/font management, GPU/ICC preferences, and live UI retranslation."""

    def _arm_startup_probe(self):
        """Start optional accelerator probes after the first window paint."""
        if getattr(self, "_startup_probe_armed", False):
            return
        self._startup_probe_armed = True
        # Let the paint event finish before the worker imports the heavy fusion stack.
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(self._probe_stackmff_availability_async)
        timer.start(0)
        self._startup_probe_timer = timer

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        self._arm_startup_probe()

    def _system_theme_changed(self, scheme):
        if self.theme_mode == "system" and not getattr(self, "_shutting_down", False):
            system_theme = "dark" if scheme == Qt.ColorScheme.Dark else "light"
            if system_theme != self.ui_theme:
                self._apply_appearance(system_theme)

    def _resolved_theme(self):
        if self.theme_mode != "system":
            return self.theme_mode
        return "dark" if QApplication.instance().styleHints().colorScheme() == Qt.ColorScheme.Dark else "light"

    def apply_theme(self, mode: str) -> None:
        self.theme_mode = mode
        self._apply_appearance(self._resolved_theme())
        self.persist_settings()

    def set_ui_font_size(self, mode):
        if mode == "custom":
            from dialogs.font_size import FontSizeDialog
            dialog = FontSizeDialog(self.custom_font_size, self)
            try:
                if dialog.exec() != QDialog.DialogCode.Accepted:
                    self._sync_appearance_actions()
                    return
                dialog.size_spin.interpretText()
                self.custom_font_size = int(dialog.size_spin.value())
            finally:
                dialog.deleteLater()
        self.font_size_mode = mode
        self._apply_appearance(self.ui_theme)
        self.persist_settings()

    def _apply_appearance(self, theme, *, application_ready=False):
        if not application_ready:
            from utils.design_tokens import UI_FONT_PRESETS
            self.ui_theme = theme
            apply_application_appearance(theme, UI_FONT_PRESETS.get(self.font_size_mode, self.custom_font_size))
        if (banner := getattr(self, "update_banner", None)) is not None:
            banner.apply_theme(theme)
        from ui.image_panels import apply_panel_theme
        from ui.styles import help_button_style
        from widgets.stepper import StepperSpinBox
        for panel in getattr(self, "_panel_widgets", []):
            try:
                apply_panel_theme(panel, theme)
            except RuntimeError:
                pass
        self._refresh_status_sponsor()
        if community_dialogs := self.findChildren(QDialog, "communityDialog"):
            from dialogs._community_layout import apply_community_theme
            for dialog in community_dialogs:
                apply_community_theme(dialog)
        for dialog in self.findChildren(QDialog, "renderSubstacksDialog"):
            if hasattr(dialog, "apply_theme"):
                dialog.apply_theme(theme)
        for widget in self.findChildren(QPushButton):
            try:
                if widget.objectName() == "helpButton" and widget.styleSheet():
                    widget.setStyleSheet(help_button_style(theme))
            except RuntimeError:
                pass
        for widget in self.findChildren(StepperSpinBox):
            try:
                widget.reapply_theme()
            except RuntimeError:
                pass
        if (tour := getattr(self, "_onboarding_tour", None)) is not None and tour.is_active:
            tour.reapply_theme()
        if (gallery := peek_lazy_attr(self, "gallery_controller", "_gallery_controller")) is not None:
            gallery.apply_theme(theme)
        for attr in ("_watch_folder_dialog", "_live_preview_dialog"):
            if (dlg := getattr(self, attr, None)) is not None:
                try:
                    dlg.apply_theme(theme)
                except RuntimeError:
                    setattr(self, attr, None)
        queue_dialog = getattr(self, "_render_queue_dialog", None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.apply_theme(theme)
        self._enable_dark_title_bar(dark=(theme != "light"))
        self._sync_appearance_actions()

    def _sync_appearance_actions(self):
        for key, mode in (("menu_theme", self.theme_mode), ("menu_ui_font", self.font_size_mode)):
            if (menu := self.ui_objs.get(key)) is not None:
                for action in menu.actions():
                    action.setChecked(action.data() == mode)

    def _enable_dark_title_bar(self, dark: bool = True):
        from ui.native_titlebar import apply_native_titlebar_theme, sync_app_native_titlebars
        sync_app_native_titlebars(dark=dark)
        apply_native_titlebar_theme(self, dark=dark)

    def set_language(self, lang_code: str) -> None:
        trans.set_language(lang_code)
        if trans.current_lang == lang_code:
            self.persist_settings()

    def set_use_gpu(self, enabled: bool) -> None:
        enabled, pending = bool(enabled), False
        if enabled:
            from fusion_methods import neural_runtime
            from core.multi_focus_fusion import is_ai_fusion_available, neural_device_kind, openfocus_gpu_available
            kind, opencl = neural_device_kind(), openfocus_gpu_available()
            if opencl is None or (kind is None and is_ai_fusion_available()):
                pending = True
                self._probe_device_kind_async()
            elif not opencl and not neural_runtime.is_accelerator(kind):
                enabled = False
        self._gpu_pending_enable, self.use_gpu = pending, enabled
        self._update_dynamic_status()
        self._refresh_gpu_action()
        self.persist_settings()
        if self.use_gpu and hasattr(self, "source_manager"):
            self.source_manager.schedule_v4_prewarm()

    def set_ui_icc_preview(self, enabled: bool) -> None:
        self.enable_ui_icc_preview = bool(enabled)
        action = getattr(self, "ui_objs", {}).get("action_ui_icc_preview")
        if action is not None and action.isChecked() != self.enable_ui_icc_preview:
            action.setChecked(self.enable_ui_icc_preview)
        self._refresh_color_previews()
        self.persist_settings()

    def _screen_profile_changed(self):
        if self.enable_ui_icc_preview and not getattr(self, "_shutting_down", False):
            self._refresh_color_previews()

    def _refresh_color_previews(self):
        if getattr(self, "stack_images", None):
            self.stack_images = [None] * len(self.stack_images)
        if (cache := getattr(self, "_wipe_pix_cache", None)) is not None:
            cache.clear()
        self._wipe_source_cache = None
        self._aligned_preview_pixmaps = {}
        if hasattr(self, "refresh_annotation_views"):
            try:
                self.refresh_annotation_views()
            except Exception:
                log_suppressed("refresh annotation views after language switch")

    def set_restore_last_stack(self, enabled: bool) -> None:
        self.restore_last_stack = bool(enabled)
        self.persist_settings()

    def set_ask_load_scale(self, enabled: bool) -> None:
        self.ask_load_scale = bool(enabled)
        self.persist_settings()

    def update_ui_text(self) -> None:
        """Update all UI strings based on current language."""
        for key, obj in getattr(self, "ui_objs", {}).items():
            if ((key.startswith("action_lang_") and isinstance(obj, QAction))
                    or key == "action_install_update" or obj.property("trans_key") == "menu_install_update"):
                continue
            text = trans.t(obj.property("trans_key") or key)
            if isinstance(obj, QMenu):
                obj.setTitle(text)
            elif isinstance(obj, QAction):
                obj.setText(text)
        from ui.menus import apply_community_menu_visibility, update_development_actions
        update_development_actions(self)
        self._refresh_account_action()
        if (watch_dlg := getattr(self, "_watch_folder_dialog", None)) is not None:
            try:
                watch_dlg.retranslate_ui()
            except RuntimeError:
                self._watch_folder_dialog = None

        c = self.right_panel_components
        c.method_group.setTitle(trans.t("group_fusion"))
        from ui.right_panel import label_recommended, set_panel_label
        current_fusion = c.combo_fusion.currentData()
        include_legacy = current_fusion if (current_fusion not in (None, "none") and fusion_is_legacy(current_fusion)) else None
        retranslate_fusion_combo(c.combo_fusion, none_label="radio_no_fusion", none_hint="radio_no_fusion_hint",
                                 window=self, include_current=include_legacy)
        label_recommended(c.combo_fusion, FUSION_DEFAULT)
        for attr, key, hint_key in (
            ("chk_base_correct", "chk_base_correct", "chk_base_correct_hint"),
            ("chk_exposure_match", "chk_exposure_match", "chk_exposure_match_hint"),
            ("chk_exposure_match_rgb", "chk_exposure_match_rgb", "chk_exposure_match_rgb_hint"),
            ("chk_auto_defect_repair", "chk_auto_defect_repair", "chk_auto_defect_repair_hint"),
            ("chk_sharpen_output", "chk_sharpen_output", "chk_sharpen_output_hint"),
            ("chk_reverse_order", "chk_reverse_order", "chk_reverse_order_hint"),
        ):
            if (chk := getattr(c, attr, None)) is not None:
                set_panel_label(chk, trans.t(key), trans.t(hint_key))

        c.registration_group.setTitle(trans.t("group_registration"))

        self.refresh_algorithm_parameters()
        for attr, key, hint_key in (
            ("btn_reset", "btn_reset", "ctx_help_btn_reset_hint"),
            ("btn_render_settings", "render_settings_title", "ctx_help_btn_render_settings_hint"),
            ("btn_render_more", "ctx_help_btn_menu_more", "ctx_help_btn_menu_more_hint"),
            ("btn_enqueue", "btn_enqueue", "btn_enqueue_hint"),
        ):
            if (btn := getattr(c, attr, None)) is not None:
                btn.setText(trans.t(key))
                btn.setToolTip(f"{trans.t(key)}\n{trans.t(hint_key)}")

        if getattr(c, "btn_find_command", None) is not None:
            c.btn_find_command.retranslate()
        if getattr(c, "btn_context_help", None) is not None:
            c.btn_context_help.retranslate()
            corner = getattr(self, "_menubar_help_corner", None)
            if corner is not None and not sip.isdeleted(corner):
                if getattr(c, "btn_find_command", None) is not None:
                    c.btn_find_command.adjustSize()
                c.btn_context_help.adjustSize()
                corner.adjustSize()
                if hasattr(self, "menuBar") and (menubar := self.menuBar()) is not None:
                    menubar.setCornerWidget(corner, Qt.Corner.TopRightCorner)
                    menubar.updateGeometry()
        if (live_preview := getattr(self, "_live_preview_dialog", None)) is not None:
            try:
                live_preview.retranslate()
            except RuntimeError:
                self._live_preview_dialog = None
        self._refresh_render_queue_badge()
        queue_dialog = getattr(self, "_render_queue_dialog", None)
        if queue_dialog is not None and not sip.isdeleted(queue_dialog):
            queue_dialog.retranslate()
        self.source_manager.decorate_source_items()
        self.source_manager.refresh_exposure_reference_badge()
        if callable(refresh_actions := getattr(self.render_manager, "refresh_action_labels", None)):
            refresh_actions()
        elif not (getattr(self.render_manager, "worker", None) is not None and self.render_manager.worker.isRunning()):
            c.btn_render.setText(trans.t("btn_render"))
            c.btn_compare.setText(trans.t("btn_compare_all"))
            c.btn_compare.setToolTip(f"{trans.t('btn_compare_all')}\n{trans.t('btn_compare_all_hint')}")

        if hasattr(self, "lbl_source_title"):
            self._update_source_title_text()
        if hasattr(self, "lbl_result_title"):
            self.lbl_result_title.setText(trans.t("panel_output"))
        if (dialog := getattr(self, "_render_settings_dialog", None)) is not None:
            dialog.retranslate()
        for owner, attr, text_key, tip_key in (
            (self, "btn_preview_roi", "btn_roi", "btn_roi_hint"),
            (self, "btn_align_area", "btn_align_area", "btn_align_area_hint"),
            (self, "btn_clear_align_area", None, "btn_clear_align_area_hint"),
            (self, "btn_wipe", "btn_wipe", None),
            (self, "chk_wipe_follow_left", "wipe_follow_source", None),
            (c, "lbl_reg_align_area", "label_align_area", "btn_align_area_hint"),
            (c, "btn_reg_align_area", "btn_align_area", "btn_align_area_hint"),
            (c, "btn_reg_clear_align_area", "btn_clear_align_area", "btn_clear_align_area_hint"),
        ):
            if (widget := getattr(owner, attr, None)) is not None:
                if text_key:
                    widget.setText(trans.t(text_key))
                if tip_key:
                    widget.setToolTip(trans.t(tip_key))
        if hasattr(self, "btn_show_aligned"):
            worker = getattr(self, "_aligned_preview_worker", None)
            computing = worker is not None and worker.isRunning()
            self.btn_show_aligned.setText(trans.t("btn_show_aligned_computing" if computing else "btn_show_aligned"))
            self.btn_show_aligned.setToolTip(trans.t("btn_show_aligned_hint"))
        if hasattr(self, "btn_fusion_mask"):
            self.btn_fusion_mask.setText(trans.t("fusion_mask_tool"))
            self.btn_fusion_mask.setAccessibleName(trans.t("fusion_mask_tool"))
            self.btn_fusion_mask.setToolTip(trans.t("fusion_mask_tool_hint"))
            self.fusion_mask_editor.retranslate()
        if hasattr(self, "lbl_source_img"):
            self.lbl_source_img.update()

        count = self.file_list.count()
        try:
            c.source_images_label.setText(self.source_manager._source_count_text(count))
        except Exception:
            c.source_images_label.setText(trans.t("label_source_images").format(count))
        if hasattr(self, "source_manager") and getattr(self.source_manager, "_review_action", None) is not None:
            self.source_manager._refresh_source_actions()
        else:
            source_hint = trans.t("source_list_interaction_hint")
            c.source_images_label.setToolTip(source_hint)
            c.file_list.setToolTip(source_hint)
        c.output_label.setText(trans.t("label_output").format(self.output_list.count()))
        c.output_list.setToolTip(trans.t("output_list_interaction_hint"))
        self.update_loaded_status()
        self._update_dynamic_status()
        if not self.stack_images and hasattr(self, "lbl_source_img"):
            self.lbl_source_img.setText(trans.t("drag_hint"))
        if getattr(self, "fusion_result", None) is None and not getattr(self, "registration_results", None) and hasattr(self, "lbl_result_img"):
            self.lbl_result_img.setText(trans.t("result_hint"))
        elif getattr(self, "fusion_result", None) is not None:
            self.output_manager.refresh_result_info()
        for key, action in list(getattr(self, "ui_objs", {}).items()):
            if key.startswith("action_lang_") and hasattr(action, "setChecked"):
                action.setChecked(trans.current_lang == key[len("action_lang_"):])
        self.sharpness_curve.set_tooltip_base(trans.t("sharpness_curve_tooltip"))
        if getattr(self, "lbl_depth_smooth", None) is not None:
            self.lbl_depth_smooth.setText(trans.t("label_depth_smoothing"))
            self.lbl_depth_smooth.setToolTip(trans.t("label_depth_smoothing_hint"))
            self.spin_depth_smooth.setToolTip(trans.t("label_depth_smoothing_hint"))
        self._refresh_update_indicator()
        self._refresh_status_sponsor()
        for target in (getattr(self, "update_banner", None),
                       peek_lazy_attr(self, "gallery_controller", "_gallery_controller")):
            if target is not None:
                target.retranslate()
        self.rebuild_recent_menu()
        self.rebuild_recent_projects_menu()
        self.apply_experimental_features()
        self.apply_legacy_features()
        if (tour := getattr(self, "_onboarding_tour", None)) is not None and tour.is_active:
            tour.retranslate()
        from core.developer_options import is_community_enabled
        apply_community_menu_visibility(self, is_community_enabled())
