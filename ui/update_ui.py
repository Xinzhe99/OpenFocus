"""Update banner, status indicator, release notes, and self-update UI mixin."""
import os
import sys

from PyQt6.QtCore import Qt, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QLabel, QMessageBox,
    QProgressBar, QProgressDialog, QTextBrowser, QWidget,
)

from constants import app_display_version
from locales import trans
from ui._main_hooks import (
    ask_choice_box,
    ask_confirmation,
    log_suppressed,
    peek_lazy_attr,
    show_message_box,
    show_warning_box,
    update_manager_for,
)
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.window_shutdown import _WORKER_DICT_ATTRS
from utils import recovery
from utils.logging_setup import get_logger
from utils.settings_store import get_settings


class UpdateUIMixin:
    """Update notification banner, status bar indicator, and installer/restart flows."""

    def check_for_updates(self, quiet: bool = False) -> None:
        if not quiet:
            self._show_status_message(trans.t("update_checking"), 3000)
            self._set_banner_dismissed_tag("")
        self.update_manager.check(quiet=quiet)

    def _update_manager(self):
        return update_manager_for(self)

    def _build_update_banner(self) -> None:
        from widgets.update_banner import UpdateBanner
        self.update_banner = UpdateBanner(self)
        self.update_banner.update_requested.connect(self._on_banner_update_clicked)
        self.update_banner.whats_new_requested.connect(self._show_whats_new)
        self.update_banner.dismissed.connect(self._on_banner_dismissed)

    def _banner_dismissed_tag(self) -> str:
        try:
            from utils.settings_store import UPDATE_BANNER_DISMISSED_KEY
            return str(get_settings().value(UPDATE_BANNER_DISMISSED_KEY, "") or "")
        except Exception:
            log_suppressed("read dismissed update banner setting")
            return ""

    def _set_banner_dismissed_tag(self, tag: str) -> None:
        try:
            from utils.settings_store import UPDATE_BANNER_DISMISSED_KEY
            settings = get_settings()
            settings.setValue(UPDATE_BANNER_DISMISSED_KEY, tag) if tag else settings.remove(UPDATE_BANNER_DISMISSED_KEY)
        except Exception:
            log_suppressed("persist dismissed update banner setting")

    def _on_banner_dismissed(self, tag: str) -> None:
        self._set_banner_dismissed_tag(tag or self.update_manager.tag)

    def _show_update_banner(self, tag: str, ready: bool = False) -> None:
        banner = getattr(self, "update_banner", None)
        if banner is not None and tag and tag != self._banner_dismissed_tag():
            banner.show_for(tag, app_display_version(), ready=ready)

    def _on_banner_update_clicked(self) -> None:
        manager = self._update_manager()
        tag = getattr(self.update_banner, "tag", "") or manager.tag
        if manager.staged_tag():
            self.install_update_now()
        elif manager.zip_url and manager.can_self_update():
            self._apply_update_and_restart(manager.zip_url, tag)
        elif manager.setup_url:
            self._download_and_launch_update(manager.setup_url, tag)
        else:
            self._open_releases_page()

    def _show_whats_new(self) -> None:
        manager = self._update_manager()
        if not (notes := getattr(manager, "notes", "") or ""):
            self._open_releases_page()
            return
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.resize(620, 460)
        layout = make_vbox(dialog)
        view = QTextBrowser(dialog)
        view.setPlainText(notes)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dialog)
        buttons.rejected.connect(dialog.reject)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(view)
        layout.addWidget(buttons)

        def refresh_labels():
            dialog.setWindowTitle(trans.t("update_available_title"))
            buttons.button(QDialogButtonBox.StandardButton.Close).setText(trans.t("btn_close"))

        refresh_labels()
        manager.notes_changed.connect(view.setPlainText)
        trans.languageChanged.connect(refresh_labels)
        try:
            dialog.exec()
        finally:
            trans.languageChanged.disconnect(refresh_labels)

    def _build_update_indicator(self) -> None:
        from ui.status_bar import SponsorLink
        bar = self.statusBar()
        container = QWidget(bar)
        layout = make_hbox(container, margins=(6, 0, 6, 0), spacing=6)
        self.lbl_update_status = QLabel("", container)
        self.update_progress = QProgressBar(container)
        self.update_progress.setFixedWidth(140)
        self.update_progress.setTextVisible(False)
        self.update_progress.setRange(0, 100)
        self.btn_update_action = make_button("", self._on_update_action_clicked, parent=container)
        self.btn_update_action.setFlat(True)
        for widget in (self.lbl_update_status, self.update_progress, self.btn_update_action):
            layout.addWidget(widget)
        bar.add_activity(container)
        container.hide()
        self.lbl_status_sponsor = SponsorLink(bar)
        self._refresh_status_sponsor()
        bar.add_sponsor(self.lbl_status_sponsor)
        bar.setVisible(True)
        self._update_indicator = container
        self.source_manager.refresh_review_text()

    def _refresh_status_sponsor(self) -> None:
        if (label := getattr(self, "lbl_status_sponsor", None)) is not None:
            label.refresh(self.ui_theme)

    def _set_review_status(self, text: str) -> None:
        self.statusBar().set_review_status(text)

    def _show_status_message(self, text: str, timeout_ms: int = 5000) -> None:
        bar = self.statusBar()
        bar.setVisible(True)
        bar.showMessage(text, timeout_ms)

    def _refresh_update_indicator(self) -> None:
        if not hasattr(self, "_update_indicator"):
            return
        manager = peek_lazy_attr(self, "update_manager", "_update_manager_instance")
        action = getattr(self, "ui_objs", {}).get("action_install_update")
        if manager is None:
            self._update_indicator.setVisible(False)
            self.statusBar().setVisible(True)
            if action is not None:
                action.setVisible(False)
            return
        from controllers.update_manager import (
            STATE_CANCELLED, STATE_CANCELLING, STATE_DOWNLOADING, STATE_FAILED, STATE_READY, STATE_STAGING,
        )
        state, tag, percent = manager.state, manager.tag, manager.percent
        self.btn_update_action.setEnabled(state != STATE_CANCELLING)
        specs = {
            STATE_STAGING: (trans.t("update_status_preparing"), True, "btn_cancel_download"),
            STATE_CANCELLING: (trans.t("msg_update_cancel_stopping"), True, "btn_cancel_download"),
            STATE_READY: (trans.t("update_status_ready").format(version=tag), False, "btn_restart_now"),
            STATE_FAILED: (trans.t("update_status_failed"), False, "btn_retry"),
            STATE_CANCELLED: (trans.t("msg_render_cancelled"), False, "btn_retry"),
        }
        if state == STATE_DOWNLOADING:
            msg = (trans.t("update_bg_downloading").format(version=tag, percent=percent)
                   if percent >= 0 else trans.t("update_downloading"))
            self.lbl_update_status.setText(msg)
            if percent >= 0:
                self.update_progress.setRange(0, 100)
                self.update_progress.setValue(percent)
            else:
                from ui.progress import show_waiting
                show_waiting(self.update_progress)
            self.update_progress.show()
            btn_key, show = "btn_cancel_download", True
        elif state in specs:
            msg, waiting, btn_key = specs[state]
            self.lbl_update_status.setText(msg)
            if waiting:
                from ui.progress import show_waiting
                show_waiting(self.update_progress)
                self.update_progress.show()
            else:
                self.update_progress.hide()
            show = True
        else:
            show, btn_key = False, None
        if state == STATE_CANCELLED and not manager.zip_url:
            show, btn_key = False, None
        if btn_key == "btn_retry" and not manager.zip_url:
            self.btn_update_action.hide()
        elif btn_key:
            self.btn_update_action.setText(trans.t(btn_key))
            self.btn_update_action.show()
        self._update_indicator.setVisible(show)
        self.statusBar().setVisible(True)
        if action is not None:
            staged = manager.staged_tag()
            action.setVisible(bool(staged))
            if staged:
                action.setText(trans.t("menu_install_update").format(version=staged))

    def startup_update_check(self) -> None:
        if not getattr(self, "_shutting_down", False):
            self.update_manager.start_idle()

    def _on_update_state(self, state: str, tag: str, percent: int) -> None:
        from controllers.update_manager import STATE_READY
        if state == STATE_READY and tag:
            self._show_update_banner(tag, ready=True)
        elif not tag and getattr(self, "update_banner", None) is not None:
            self.update_banner.hide_banner()
        self._refresh_update_indicator()

    def _on_update_action_clicked(self) -> None:
        from controllers.update_manager import (
            STATE_CANCELLED, STATE_DOWNLOADING, STATE_FAILED, STATE_STAGING,
        )
        manager = self.update_manager
        if manager.state in (STATE_DOWNLOADING, STATE_STAGING):
            manager.cancel_download()
        elif manager.state in (STATE_FAILED, STATE_CANCELLED) and manager.zip_url:
            manager.download(manager.tag, manager.zip_url, manual=True)
        else:
            self.install_update_now()

    def install_update_now(self) -> None:
        manager = self._update_manager()
        if not manager.staged_tag():
            if manager.zip_url:
                manager.download(manager.tag, manager.zip_url, manual=True)
            return
        manager.apply_and_restart()

    def _confirm_update_quit(self) -> bool:
        clicked, (cancel_tasks, _keep) = ask_choice_box(
            self, trans.t("msg_warning"), trans.t("msg_update_discards_work"),
            ((trans.t("btn_cancel_tasks_and_update"), QMessageBox.ButtonRole.DestructiveRole),
             (trans.t("btn_continue"), QMessageBox.ButtonRole.RejectRole)),
            default_idx=1,
        )
        if clicked is not cancel_tasks:
            return False
        self._show_status_message(trans.t("msg_update_cancel_stopping"), 5000)
        self._cancel_running_work()
        return True

    def prepare_for_update_restart(self) -> bool:
        """Protect every kind of work before the update swap script starts."""
        editor = QApplication.activeModalWidget()
        if editor is not None and editor is not self:
            editor.raise_()
            editor.activateWindow()
            return False
        if self._has_work_in_flight() and not self._confirm_update_quit():
            return False
        if self._has_work_in_flight():
            self._show_status_message(trans.t("msg_update_cancel_stopping"), 5000)
            return False
        if hasattr(self, "output_manager") and not self.output_manager.confirm_unexported_on_exit():
            return False
        if getattr(self, "_project_dirty", False) and not self._confirm_discard_project_changes(
                "msg_discard_unsaved_project_quit"):
            return False
        try:
            self.persist_settings()
            ok = recovery.write_snapshot(self)
        except OSError:
            ok = False
        if not ok:
            show_warning_box(self, trans.t("update_check_failed_title"), trans.t("msg_update_snapshot_failed"))
            return False
        return True

    def _cancel_running_work(self) -> None:
        """Cooperative stop of every long-running job (no terminate())."""
        logger = get_logger(__name__)

        def cancel(action):
            try:
                action()
            except Exception:
                logger.exception("Unable to cancel running work")

        if (loader := getattr(self, "_standalone_retouch_load_dialog", None)) is not None:
            cancel(loader.reject)
        if (render := getattr(self, "render_manager", None)) is not None:
            cancel(render.cancel_pending_start)
            if (cw := getattr(render, "context_worker", None)) is not None:
                cancel(cw.cancel)
            if (worker := getattr(render, "worker", None)) is not None and worker.isRunning():
                cancel(lambda w=worker: setattr(w, "is_cancelled", True))
        if (source := getattr(self, "source_manager", None)) is not None:
            if getattr(source, "_load_worker", None) is not None:
                cancel(source.cancel_load)
            for worker in (getattr(source, "_review_worker", None), *tuple(getattr(source, "_retiring_review_workers", ()))):
                if worker is not None and worker.isRunning():
                    cancel(worker.cancel)
        if (exports := getattr(self, "export_manager", None)) is not None:
            cancel(exports.cancel_active_exports)
        output = getattr(self, "output_manager", None)
        if (dng := getattr(output, "linear_dng_worker", None)) is not None and dng.isRunning():
            cancel(dng.cancel)
            if (progress := getattr(output, "linear_dng_progress", None)) is not None:
                progress.setLabelText(trans.t("depth_cancelling"))
        if (batch := peek_lazy_attr(self, "batch_manager", "_batch_manager_instance")) is not None:
            cancel(batch._cancel_running_batch)
        if (roi := getattr(self, "roi_alignment_worker", None)) is not None and roi.isRunning():
            cancel(roi.cancel)
        cancel(self._cancel_aligned_preview_worker)
        for name in _WORKER_DICT_ATTRS:
            for worker in tuple(getattr(self, name, {}).values()):
                if name == "_roi_preview_workers":
                    worker.next_request = None
                cancel(worker.request_cancel)
        if (accel := getattr(self, "accelerator_banner", None)) is not None and accel.installing():
            cancel(accel.shutdown_running)
        try:
            from dialogs.depthmap import _ORPHAN_WORKERS
            for worker in tuple(_ORPHAN_WORKERS):
                if worker.isRunning():
                    cancel(worker.cancel)
        except Exception:
            logger.exception("Unable to cancel depth workers")

    def _open_releases_page(self) -> None:
        from utils.updater import RELEASES_PAGE_URL
        QDesktopServices.openUrl(QUrl(RELEASES_PAGE_URL))

    def _quit_for_update(self) -> None:
        # Use close() rather than QApplication.quit() so closeEvent drains workers/files.
        self._restart_for_update = True
        self.close()

    def set_auto_download(self, enabled: bool) -> None:
        self.update_manager.set_auto_download(enabled)
        self.persist_settings()

    def _show_update_result(self, state: str, tag: str, page_url: str,
                            zip_url: str = "", setup_url: str = "") -> None:
        if state == "update":
            manager = self._update_manager()
            staged = bool(manager.staged_tag())
            self._show_update_banner(tag, ready=staged)
            if not manager.manual_check:
                return
            can_one_click = manager.can_self_update() and (bool(zip_url) or staged)
            notes = getattr(self.update_manager, "notes", "") or ""
            notes_hint = ("\n" + trans.t("update_notes_hint")) if notes else ""
            if staged:
                msg_key, primary_key = "update_ready_text", "btn_restart_now"
            elif can_one_click:
                msg_key, primary_key = "update_available_oneclick_text", "btn_update_restart"
            else:
                msg_key = "update_available_text"
                primary_key = "btn_download_install" if setup_url else None
            specs = []
            if primary_key:
                specs.append((trans.t(primary_key), QMessageBox.ButtonRole.AcceptRole))
            specs.extend([
                (trans.t("btn_open_downloads"), QMessageBox.ButtonRole.ActionRole),
                (trans.t("btn_later"), QMessageBox.ButtonRole.RejectRole),
            ])
            clicked, btns = ask_choice_box(
                self, trans.t("update_available_title"),
                trans.t(msg_key).format(version=tag) + notes_hint, tuple(specs),
                icon=QMessageBox.Icon.Information, detailed_text=notes,
            )
            if manager.tag != tag:
                return
            primary_btn = btns[0] if primary_key else None
            open_btn = btns[1 if primary_key else 0]
            if primary_btn is not None and clicked is primary_btn:
                if staged:
                    self.install_update_now()
                elif can_one_click:
                    self._apply_update_and_restart(zip_url, tag)
                else:
                    self._download_and_launch_update(setup_url, tag)
            elif clicked is open_btn:
                QDesktopServices.openUrl(QUrl(page_url))
        elif not self._update_manager().manual_check:
            return
        elif state == "latest":
            show_message_box(
                self, trans.t("update_up_to_date_title"),
                f"{trans.t('update_up_to_date_text')}\n{trans.t('update_banner_hint').format(current=app_display_version())}",
                icon=QMessageBox.Icon.Information,
            )
        else:
            show_message_box(self, trans.t("update_check_failed_title"),
                             trans.t("update_check_failed_text"), icon=QMessageBox.Icon.Warning)

    def _apply_update_and_restart(self, zip_url: str, tag: str) -> None:
        from utils import self_update
        from utils.updater import RELEASES_PAGE_URL
        if not self_update.is_frozen():
            QDesktopServices.openUrl(QUrl(RELEASES_PAGE_URL))
            return
        update_manager_for(self).download_and_apply(tag, zip_url)

    def _stage_and_restart(self, zip_path: str, staging_root: str, tag: str) -> None:
        update_manager_for(self).stage_and_handoff(zip_path, staging_root, tag)

    def _download_and_launch_update(self, url: str, tag: str) -> None:
        """Download the installer on a worker thread, then offer to run it."""
        running = getattr(self, "_update_download_worker", None)
        if running is not None and running.isRunning():
            show_warning_box(self, trans.t("update_check_failed_title"), trans.t("msg_update_in_progress"))
            return
        from pathlib import Path
        from core.frame_storage import storage_directory
        import shutil
        import tempfile
        from utils import updater
        from utils.self_update import sanitize_tag

        if not url or (asset := update_manager_for(self).installer_for(tag, url)) is None:
            QDesktopServices.openUrl(QUrl(updater.RELEASES_PAGE_URL))
            return
        try:
            staging_dir = tempfile.mkdtemp(prefix="OpenFocus-update-", dir=storage_directory())
        except OSError as exc:
            show_warning_box(self, trans.t("update_check_failed_title"), str(exc))
            return
        suffix = "setup.exe" if sys.platform == "win32" else "macos.dmg"
        dest = os.path.join(staging_dir, f"OpenFocus-{sanitize_tag(tag)}-{suffix}")

        class _DownloadWorker(QThread):
            progress = pyqtSignal(int, int)
            done = pyqtSignal(bool, str)

            def __init__(self):
                super().__init__()
                self._cancelled = False

            def cancel(self) -> None:
                self._cancelled = True

            def run(self) -> None:
                try:
                    updater.download_verified_installer(
                        url, dest, digest=asset.digest, size=asset.size,
                        on_progress=lambda d, tt: self.progress.emit(d, tt),
                        should_cancel=lambda: self._cancelled)
                    self.done.emit(True, dest)
                except Exception as exc:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                    self.done.emit(False, str(exc))

        self._update_progress = QProgressDialog(
            trans.t("update_downloading"), trans.t("btn_cancel_download"), 0, 100, self)
        self._update_progress.setWindowModality(Qt.WindowModality.WindowModal)
        self._update_progress.setMinimumDuration(0)
        self._update_progress.setWindowTitle(trans.t("update_downloading"))

        def _on_download_done(ok: bool, message: str) -> None:
            self._update_progress.close()
            if getattr(self, "_shutting_down", False):
                if ok:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                return
            if not ok:
                if message != "download cancelled":
                    show_warning_box(self, trans.t("update_check_failed_title"), message)
                return
            confirmed = ask_confirmation(
                self, trans.t("update_downloaded_title"), trans.t("update_run_installer"),
                cancel=QMessageBox.StandardButton.No, default_cancel=False)
            if not confirmed or getattr(self, "_shutting_down", False):
                shutil.rmtree(staging_dir, ignore_errors=True)
                return
            try:
                staging_root = Path(staging_dir).resolve(strict=True)
                installer = Path(message).resolve(strict=True)
                if installer != staging_root / Path(dest).name or not installer.is_file():
                    raise ValueError(trans.t("msg_update_stage_failed"))
                if sys.platform == "win32":
                    os.startfile(str(installer))
                else:
                    import subprocess
                    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(installer)])
            except (OSError, RuntimeError, ValueError) as exc:
                shutil.rmtree(staging_dir, ignore_errors=True)
                show_warning_box(self, trans.t("update_check_failed_title"), str(exc))

        worker = self._update_download_worker = _DownloadWorker()
        worker.progress.connect(lambda d, t: self._update_progress.setValue(int(d * 100 / max(1, t))))
        worker.done.connect(_on_download_done)
        self._update_progress.canceled.connect(worker.cancel)
        worker.start()
