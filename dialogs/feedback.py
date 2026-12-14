"""Review local logs and optionally send a sanitized diagnostic report."""
import os
import webbrowser

from PyQt6.QtCore import Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices, QFontDatabase
from PyQt6.QtWidgets import (
    QDialog, QFrame, QLabel, QPlainTextEdit, QRadioButton, QScrollArea,
    QStackedWidget, QTabWidget, QWidget,
)

from locales import trans
from ui._qt_builders import button_bar, make_button, make_group, make_hbox, make_vbox
from utils import logging_setup
from utils.file_dialogs import FileDialog

ISSUES_URL = "https://github.com/Xinzhe99/OpenFocus/issues"
MAX_INLINE_LOG = 40_000


def _note(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setObjectName("mutedLabel")
    return label


class FeedbackDialog(QDialog):
    """Review local diagnostics before choosing what to submit."""

    def __init__(self, window_main, parent=None):
        super().__init__(parent or window_main)
        self.window_main = window_main
        self.setWindowTitle(trans.t("feedback_title"))
        self.resize(660, 420)
        self._facts_probe = self._account_job = None
        self._facts_timer = QTimer(self, interval=100)
        self._facts_timer.timeout.connect(self._poll_facts)
        self._export_path = ""

        root = make_vbox(self, margins=(14, 12, 14, 12), spacing=12)
        self.tabs = tabs = QTabWidget()
        tabs.addTab(self._channels_page(), trans.t('feedback_tab_channels'))
        tabs.addTab(self._diagnostics_page(), trans.t('feedback_tab_diagnostics'))
        root.addWidget(tabs, 1)

        footer, _ = button_bar(((trans.t('btn_close'), self.reject),))
        root.addLayout(footer)

    def _channels_page(self):
        page = QWidget()
        layout = make_vbox(page, spacing=12)
        channels, channel_layout = make_group(trans.t('feedback_channels_title'))
        channels.setToolTip(trans.t('feedback_channels_hint'))
        actions = make_hbox()
        issues = make_button(trans.t('feedback_open_issues'), self._open_issues, tooltip=trans.t('feedback_channels_hint'))
        client = getattr(self.window_main, '_account_client', None)
        if client is not None and client.is_signed_in():
            self.account_button = make_button(
                trans.t('feedback_account_center'), self._open_account_center, object_name='primaryButton',
            )
            actions.addWidget(self.account_button)
        else:
            issues.setObjectName('primaryButton')
        actions.addWidget(issues)
        actions.addStretch()
        channel_layout.addLayout(actions)
        self.account_status = _note()
        self.account_status.hide()
        channel_layout.addWidget(self.account_status)
        layout.addWidget(channels)

        report, report_layout = make_group(trans.t('feedback_error_title'))
        report.setToolTip(trans.t('feedback_error_hint'))
        review_tip = trans.t('feedback_error_hint')
        review = make_button(trans.t('report_review'), self._review_report, tooltip=review_tip)
        report_layout.addWidget(review, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(report)
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(page)
        return scroll

    def _diagnostics_page(self):
        page = QWidget()
        layout = make_vbox(page)
        view_controls = make_hbox()
        log, facts = QRadioButton(trans.t('feedback_log_name')), QRadioButton(trans.t('action_env_info'))
        log.setChecked(True)
        self.copy_button = make_button(trans.t('feedback_copy_log'), self._copy_log)
        view_controls.addWidget(log)
        view_controls.addWidget(facts)
        view_controls.addStretch()
        view_controls.addWidget(self.copy_button)
        layout.addLayout(view_controls)

        self.views = QStackedWidget()
        self.log_view, self.facts_view = QPlainTextEdit(), QPlainTextEdit()
        fixed_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        for view, label in ((self.log_view, log), (self.facts_view, facts)):
            view.setFont(fixed_font)
            view.setReadOnly(True)
            view.setAccessibleName(label.text())
            self.views.addWidget(view)
        self.log_view.setPlainText(logging_setup.session_log_excerpt(MAX_INLINE_LOG))
        layout.addWidget(self.views, 1)
        self.log_path = _note(trans.t('feedback_log_hint').format(path=logging_setup.session_log_path()))
        self.log_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        log_row = make_hbox()
        log_row.addWidget(self.log_path, 1)
        self.open_logs_button = make_button(trans.t('menu_open_logs'), self._open_logs_folder)
        log_row.addWidget(self.open_logs_button)
        layout.addLayout(log_row)
        facts.toggled.connect(self._show_facts)

        export_actions, (export_button, self.open_folder_button) = button_bar((
            (trans.t('feedback_export'), self._export_package),
            (trans.t('feedback_open_export_folder'), self._open_export_folder),
        ), stretch_before=False, stretch_after=True)
        export_button.setToolTip(trans.t('feedback_package_scope'))
        export_button.setAccessibleName(f"{export_button.text()}. {export_button.toolTip()}")
        self.open_folder_button.hide()
        layout.addLayout(export_actions)
        self.diagnostic_status = _note()
        self.diagnostic_status.hide()
        layout.addWidget(self.diagnostic_status)
        return page

    def _show_facts(self, visible):
        self.views.setCurrentWidget(self.facts_view if visible else self.log_view)
        self.copy_button.setVisible(not visible)
        self.log_path.setVisible(not visible)
        self.open_logs_button.setVisible(not visible)
        if visible and self._facts_probe is None:
            from dialogs.about import _EnvironmentProbe
            self.facts_view.setPlainText(trans.t('msg_gif_processing_title'))
            self._facts_probe = _EnvironmentProbe()
            self._facts_probe.start()
            self._facts_timer.start()

    def _poll_facts(self):
        if self._facts_probe.finished.is_set():
            self._facts_timer.stop()
            self.facts_view.setPlainText(self._facts_probe.text)

    def _open_account_center(self):
        client = getattr(self.window_main, '_account_client', None)
        if self._account_job is not None or client is None or not client.is_signed_in():
            return
        from dialogs.account import _AccountJob
        job = _AccountJob(lambda _started: client.open_web_handoff(timeout=30), self.window_main)
        self._account_job = job
        self.account_button.setEnabled(False)
        self.account_status.setText(trans.t('account_wait_browser'))
        self.account_status.show()
        job.finished.connect(self._account_center_finished)
        job.finished.connect(job._release)
        job.start()

    def _account_center_finished(self, result, error):
        from dialogs.account import AccountDialog
        self._account_job = None
        self.account_button.setEnabled(True)
        if error is not None and error.category != 'timeout':
            self.account_status.setText(AccountDialog._error_text(error))
        elif error is None and not result:
            self.account_status.setText(trans.t('account_generic_error'))
        else:
            self.account_status.hide()

    def _copy_log(self):
        from PyQt6.QtWidgets import QApplication
        QApplication.clipboard().setText(self.log_view.toPlainText())
        self.diagnostic_status.setText(trans.t('feedback_copied'))
        self.diagnostic_status.show()

    def _open_logs_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(logging_setup.logs_dir().absolute())))

    def _open_export_folder(self):
        if self._export_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(self._export_path)))

    def _open_issues(self):
        webbrowser.open(ISSUES_URL)

    def _review_report(self):
        from dialogs.report_review import ReportReviewDialog
        ReportReviewDialog(self.window_main, self).exec()

    def _export_package(self):
        default_name = f"OpenFocus_feedback_{logging_setup.session_id()}.zip"
        dest, _ = FileDialog.getSaveFileName(
            self, trans.t("feedback_export"), os.path.join(os.path.expanduser("~"), default_name), "Zip (*.zip)",
        )
        if not dest:
            return
        self.open_folder_button.hide()
        self._export_path = ""
        try:
            path = logging_setup.export_feedback_package(dest)
        except Exception as exc:
            self.diagnostic_status.setText(trans.t('feedback_export_failed').format(error=f"{dest}: {exc}"))
            self.diagnostic_status.show()
            return
        self._export_path = os.path.abspath(str(path))
        self.diagnostic_status.setText(trans.t('feedback_exported').format(path=self._export_path))
        self.diagnostic_status.show()
        self.open_folder_button.setVisible(True)
