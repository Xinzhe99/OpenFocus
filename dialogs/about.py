"""About and contact information dialogs."""

import importlib
import json
import re
import threading
from html import escape
from unicodedata import category
from urllib.parse import urlencode, urlsplit

from PyQt6.QtCore import QEvent, QTimer, Qt, QUrl
from PyQt6.QtGui import QFont, QFontDatabase, QFontInfo
from PyQt6.QtWidgets import QDialog, QFrame, QGridLayout, QLabel, QSizePolicy, QTextEdit, QWidget

from dialogs._community_download import CommunityDownloads
from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.styles import environment_report_qss
from utils.account_client import BASE_URL
from utils.license_info import format_oss_license_document, get_license_summary


class _EnvironmentProbe(threading.Thread):
    def __init__(self):
        super().__init__(name="environment-probe", daemon=True)
        self.finished = threading.Event()

    def run(self):
        try:
            self.text = EnvironmentInfoDialog.environment_report()
        except Exception as exc:
            self.text = trans.t("msg_error") + "\n" + str(exc)
        finally:
            self.finished.set()


def _probe_module(lines, available, title, module_name, *, version_attr="__version__",
                  avail_key=None, missing_key="env_not_installed"):
    lines.extend(("-" * 60, title))
    try:
        mod = importlib.import_module(module_name)
        if avail_key:
            available[avail_key] = True
        lines.append(f"  ✓ {trans.t('env_installed').format(getattr(mod, version_attr))}")
    except Exception as exc:
        lines.append(f"  {trans.t(missing_key)}: {exc}")
    lines.append("")


class EnvironmentInfoDialog(QDialog):
    """环境信息对话框（从 main.py 抽离）"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("dialog_env_title"))
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(600, max(420, avail.width() - 48)), min(500, max(320, avail.height() - 64)))
        else:
            self.resize(600, 500)

        layout = make_vbox(self)
        self.text_edit = QTextEdit(readOnly=True, objectName="environmentReport")
        self.text_edit.setToolTip(trans.t("env_subtitle"))
        fixed_font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        family = fixed_font.family()
        if not QFontInfo(fixed_font).fixedPitch():
            family = next((n for n in QFontDatabase.families() if QFontDatabase.isFixedPitch(n)), family)
        self.text_edit.setStyleSheet(environment_report_qss(family))
        self.text_edit.setPlainText(trans.t("msg_gif_processing_title"))
        layout.addWidget(self.text_edit)

        self._probe = _EnvironmentProbe()
        self._probe_timer = QTimer(self, interval=100)
        self._probe_timer.timeout.connect(self._poll_probe)
        self._probe.start()
        self._probe_timer.start()

    def _poll_probe(self):
        if self._probe.finished.is_set():
            self._probe_timer.stop()
            self._probe_finished()

    def _probe_finished(self):
        self.text_edit.setPlainText(self._probe.text)

    def done(self, result):
        self._probe_timer.stop()
        super().done(result)
        self.deleteLater()

    @staticmethod
    def environment_report():
        """Collect optional dependencies without touching GUI objects."""
        from constants import app_display_version
        from core.multi_focus_fusion import ensure_neural_device_kind, ensure_openfocus_gpu_available
        from utils.diagnostics import system_facts

        available = {}
        info_lines = ["=" * 60, f"OpenFocus v{app_display_version()}", "=" * 60, ""]
        info_lines.extend(f"{k}: {v}" for k, v in system_facts().items())
        info_lines.append("")

        _probe_module(info_lines, available, "OpenCV (cv2)", "cv2", avail_key="cv2")
        _probe_module(info_lines, available, "NumPy", "numpy", avail_key="numpy")
        _probe_module(info_lines, available, "PyQt6", "PyQt6.QtCore", version_attr="PYQT_VERSION_STR")

        info_lines.extend(("-" * 60, "StackMFF / AI inference"))
        try:
            import importlib.util
            from fusion_methods import neural_runtime

            has_native = importlib.util.find_spec("core._openfocus_native") is not None
            ort_version = None
            try:
                import onnxruntime
                ort_version = getattr(onnxruntime, "__version__", None)
            except (ImportError, OSError):
                ort_version = None

            if not has_native and ort_version is None:
                raise ImportError("Built-in native StackMFF engine and ONNX Runtime are unavailable")

            available["stackmff"] = True
            kind = neural_runtime.admitted_kind(ensure_neural_device_kind())
            unadmitted = neural_runtime.unadmitted_accelerator()
            available["device"] = neural_runtime.display_name(kind) if neural_runtime.is_accelerator(kind) else "CPU"
            if has_native:
                info_lines.append("  ✓ Built-in native engine (C++17 / OpenCL 1.2)")
            if ort_version is not None:
                info_lines.append(f"  ✓ ONNX Runtime: {trans.t('env_installed').format(ort_version)}")
            diagnostics = neural_runtime.device_diagnostics()
            if diagnostics["providers"]:
                info_lines.append("  Registered runtime providers: " + ", ".join(diagnostics["providers"]))
            if native := diagnostics.get("eligible_native", ()):
                info_lines.append("  Managed engines: " + ", ".join(neural_runtime.display_name(k) for k in native))
            for index, name, _vendor, _memory in diagnostics["hardware"]:
                info_lines.append(f"  Hardware DXGI {index}: {name}")
            if diagnostics["actual"] is not None:
                info_lines.append(
                    f"  Last successful neural inference: {neural_runtime.display_name(diagnostics['actual'])} "
                    f"({diagnostics['checkpoint']})"
                )
            info_lines.extend("  Engine fallback: " + r for r in diagnostics.get("fallback_reasons", ()))
            info_lines.extend("  Provider probe: " + err for err in diagnostics["probe_errors"])
            if neural_runtime.is_accelerator(kind):
                msg = (
                    trans.t("neural_provider_ready").format(available["device"])
                    if kind in native else f"✓ {trans.t('env_gpu_accel')} ({available['device']})"
                )
                info_lines.append("  " + msg)
            else:
                if unadmitted:
                    info_lines.append("  ⚠ " + trans.t("env_gpu_memory_unknown").format(
                        device=neural_runtime.display_name(unadmitted)))
                else:
                    info_lines.append(f"  ⚠ {trans.t('env_no_gpu')}")
                info_lines.append(f"  ✓ {trans.t('env_cpu_mode')}")
            info_lines.append("  " + trans.t("msg_gpu_accel_hint"))
        except Exception as exc:
            available["stackmff"] = False
            info_lines.extend((
                f"  {trans.t('env_not_installed')}: {exc}",
                f"  ✗ {trans.t('env_stackmff_unavailable')}",
            ))
        info_lines.append("")

        openfocus_gpu = ensure_openfocus_gpu_available()
        gpu_desc = "OpenCL GPU available; CPU fallback" if openfocus_gpu else "CPU"
        info_lines.extend((
            "-" * 60,
            "OpenFocus A/B/C / Guided Filter / GFG-FGF / DCT / DTCWT / OpenCL",
            f"  {gpu_desc}",
            "",
        ))

        info_lines.extend((
            "=" * 60, trans.t("env_summary"), "=" * 60,
            trans.t("env_core_dep"), f"  {trans.t('env_core_desc')}", "",
            trans.t("env_gpu_opt"), f"  {trans.t('env_gpu_desc')}", "",
            trans.t("env_fusion_alg"), f"  {trans.t('env_fusion_desc')}", "",
        ))

        core = available.get("cv2", False) and available.get("numpy", False)
        methods = (
            ("OpenFocus A/B/C / Guided Filter / GFG-FGF", core, gpu_desc),
            ("DCT", core, gpu_desc),
            ("DTCWT", core, gpu_desc),
            ("StackMFF V1/V2/V3/V4", core and available.get("stackmff", False), available.get("device", "CPU")),
        )
        summary = [trans.t("env_fusion_alg")]
        summary.extend(f"{name}: {device if ready else trans.t('env_not_installed')}" for name, ready, device in methods)
        return "\n".join(summary + [""] + info_lines)


_EMAIL_LOCAL = re.compile(r"[A-Za-z0-9_+-]+(?:\.[A-Za-z0-9_+-]+)*")
_DOMAIN_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_EMAIL_DOMAIN = re.compile(rf"{_DOMAIN_LABEL}(?:\.{_DOMAIN_LABEL})+")
_CONTROL_CATEGORIES = {"Cc", "Cf", "Cs"}


def _published_emails(value):
    if not isinstance(value, list) or len(value) > 8:
        return
    seen = set()
    for address in value:
        if not isinstance(address, str) or len(address) > 254:
            continue
        local, _, domain = address.partition("@")
        if len(local) > 64 or not _EMAIL_LOCAL.fullmatch(local) or not _EMAIL_DOMAIN.fullmatch(domain):
            continue
        key = address.lower()
        if key not in seen:
            seen.add(key)
            yield address


def _published_link(value, *hosts):
    if not isinstance(value, str) or not value:
        return ""
    if any(ch.isspace() or ch in '\\<>"`{}|^' or category(ch) in _CONTROL_CATEGORIES for ch in value):
        return ""
    try:
        parsed = urlsplit(value)
    except ValueError:
        return ""
    authority = parsed.netloc.lower().removesuffix(":443")
    if parsed.scheme != "https" or not parsed.netloc.isascii() or authority not in hosts:
        return ""
    url = QUrl(value, QUrl.ParsingMode.StrictMode)
    if not url.isValid():
        return ""
    path = url.adjusted(QUrl.UrlFormattingOption.NormalizePathSegments).path(
        QUrl.ComponentFormattingOption.FullyEncoded
    )
    if not path or path == "/" or (authority == "discord.com" and not re.fullmatch(r"/invite/[^/]+", path)):
        return ""
    return value


class _LicenseDialogMixin:
    """Shared license and EULA viewer launchers for About and Contact dialogs."""

    def _make_license_buttons(self, parent_widget):
        lic_btn = make_button(
            trans.t("about_license"), self._show_license_dialog,
            object_name="aboutLicenseButton", auto_default=False, parent=parent_widget,
        )
        eula_btn = make_button(
            trans.t("about_eula"), self._show_eula_dialog,
            object_name="aboutEulaButton", auto_default=False, parent=parent_widget,
        )
        return lic_btn, eula_btn

    def _show_license_dialog(self):
        LicenseTextDialog(
            self._license_info.oss_license_name,
            format_oss_license_document(self._license_info),
            self,
        ).exec()

    def _show_eula_dialog(self):
        if self._license_info.has_eula:
            LicenseTextDialog("OpenFocus EULA", self._license_info.eula_text or "", self).exec()


class ContactInfoDialog(_LicenseDialogMixin, QDialog):
    """Show the current contact links and community codes from the account service."""

    _CONTACT_INFO_URL = f"{BASE_URL}/v1/contact-info"
    _MAX_CONTACT_INFO_BYTES = 32 * 1024
    _QR_SIZE = 152

    def __init__(self, parent=None, *, license_search_dirs=None):
        from ._community_layout import add_published_qr, community_body, community_card, community_label

        super().__init__(parent)
        self._contact_cards = QGridLayout()
        self._contact_columns = 0
        self._license_info = get_license_summary(search_dirs=license_search_dirs)
        title = trans.t("dialog_contact_title")
        self.setWindowTitle(title)
        self._contact_scroll, body = community_body(self, title, trans.t("contact_welcome"), width=880, height=470)

        self._contact_cards.setSpacing(body.spacing())
        body.addLayout(self._contact_cards)
        self._license_bar = self._build_license_bar()
        body.addWidget(self._license_bar)
        body.addStretch()

        contact_card, contact = community_card()
        self._cards = [contact_card]
        contact.addWidget(community_label(trans.t("contact_info_title"), "section"))
        self._contact_status = community_label(trans.t("contact_details_loading"), "muted")
        contact.addWidget(self._contact_status)
        self._contact_details = make_vbox(spacing=contact.spacing())
        contact.addLayout(self._contact_details)
        contact.addStretch()

        self._requests = CommunityDownloads(self)
        self._contact_request = 0
        self._discord_link = None
        discord_card, self._discord = community_card()
        self._cards.append(discord_card)
        self._qr_loaders = [add_published_qr(
            self, self._discord, self._requests, trans.t("contact_discord_title"), "discord", self._QR_SIZE,
        )]
        self._discord.addStretch()
        for slot, label in (("wechat-group", "contact_wechat_title"), ("wechat-official-account", "contact_wechat_official")):
            card, column = community_card()
            self._cards.append(card)
            self._qr_loaders.append(add_published_qr(self, column, self._requests, trans.t(label), slot, self._QR_SIZE))
            column.addStretch()
        self._contact_reflow = QTimer(self, singleShot=True)
        self._contact_reflow.timeout.connect(self._arrange_contact_cards)
        self._contact_scroll.viewport().installEventFilter(self)
        self._contact_scroll.widget().installEventFilter(self)
        self._arrange_contact_cards()

        if parent:
            self.move(
                parent.x() + parent.width() // 2 - self.width() // 2,
                parent.y() + parent.height() // 2 - self.height() // 2,
            )

    def showEvent(self, event):
        super().showEvent(event)
        if event.spontaneous():
            return
        while self._contact_details.count():
            widget = self._contact_details.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self._contact_status.setText(trans.t("contact_details_loading"))
        self._contact_status.show()
        if self._discord_link is not None:
            self._discord.removeWidget(self._discord_link)
            self._discord_link.hide()
            self._discord_link.deleteLater()
            self._discord_link = None
        for load_qr in self._qr_loaders:
            load_qr()
        self._contact_request += 1
        request = self._contact_request
        query = urlencode({"lang": trans.current_lang})
        self._requests.get(
            f"{self._CONTACT_INFO_URL}?{query}", "application/json", self._MAX_CONTACT_INFO_BYTES,
            lambda status, data: self._contact_finished(request, status, data),
        )

    def _build_license_bar(self):
        bar = QWidget(self, objectName="aboutLicenseBar")
        row = make_hbox(bar, margins=(0, 4, 0, 0), spacing=8)
        self._license_label = QLabel(bar, objectName="aboutLicenseLabel", wordWrap=True)
        self._license_label.setTextFormat(Qt.TextFormat.PlainText)
        policy = self._license_label.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        self._license_label.setSizePolicy(policy)
        row.addWidget(self._license_label, 1)

        self._license_button, self._eula_button = self._make_license_buttons(bar)
        row.addWidget(self._license_button)
        row.addWidget(self._eula_button)
        self._apply_license_info()
        return bar

    def _apply_license_info(self):
        title = self._license_info.oss_license_name
        if self._license_info.has_eula:
            title = f"{title} · {trans.t('about_eula')}"
        self._license_label.setText(title)
        self._eula_button.setVisible(self._license_info.has_eula)

    def _contact_finished(self, request, status, data):
        from ._community_layout import community_label, community_link

        if request != self._contact_request:
            return
        payload = None
        if status == 200 and data is not None:
            try:
                payload = json.loads(data.decode("utf-8"))
            except (ValueError, RecursionError):
                payload = None
        if not isinstance(payload, dict):
            self._contact_status.setText(trans.t("contact_details_unavailable"))
            return

        if emails := list(_published_emails(payload.get("emails"))):
            self._contact_details.addWidget(community_label(trans.t("contact_email"), "muted"))
            for address in emails:
                self._add_detail(community_link(self, address, f"mailto:{address}"), address)

        institution = payload.get("institution")
        if (
            isinstance(institution, str) and 1 <= len(institution) <= 120 and institution.strip()
            and not any(category(ch) in _CONTROL_CATEGORIES or ch in "\u2028\u2029" for ch in institution)
        ):
            self._contact_details.addWidget(community_label(trans.t("contact_institution"), "muted"))
            label = community_label(institution)
            label.setObjectName("contactInstitution")
            self._add_detail(label, institution)

        github = _published_link(payload.get("github_url"), "github.com")
        discord = _published_link(payload.get("discord_url"), "discord.gg", "discord.com")
        if github or discord:
            self._contact_details.addWidget(community_label(trans.t("contact_community_links"), "section"))
        if github:
            self._contact_details.addWidget(community_link(self, trans.t("contact_github"), github))
        if discord:
            self._contact_details.addWidget(community_link(self, "Discord", discord))
            self._discord_link = community_link(self, trans.t("contact_discord_join"), discord)
            self._discord_link.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._discord.insertWidget(self._discord.count() - 1, self._discord_link)
            self._discord_link.show()

        if self._contact_details.count():
            self._contact_status.hide()
        else:
            self._contact_status.setText(trans.t("contact_details_empty"))

    def _add_detail(self, label, value):
        policy = label.sizePolicy()
        policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
        label.setSizePolicy(policy)
        label.setToolTip(f"<qt>{escape(value)}</qt>")
        self._contact_details.addWidget(label)

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            self._contact_reflow.start()
        return super().eventFilter(watched, event)

    def _arrange_contact_cards(self):
        scroll = self._contact_scroll
        available = scroll.maximumViewportSize().width() - scroll.verticalScrollBar().sizeHint().width()
        minimum_widths = []
        for index, card in enumerate(self._cards):
            minimum = card.minimumSizeHint().width()
            if index:
                margins = card.layout().contentsMargins()
                minimum = max(minimum, self._QR_SIZE + margins.left() + margins.right() + 2 * card.frameWidth())
            minimum_widths.append(minimum)
        columns = 1
        for count in (4, 2):
            width = sum(max(minimum_widths[c::count]) for c in range(count)) + (count - 1) * self._contact_cards.horizontalSpacing()
            if width <= available:
                columns = count
                break
        if self._contact_columns == columns:
            return
        self._contact_columns = columns
        for card in self._cards:
            self._contact_cards.removeWidget(card)
        for index, card in enumerate(self._cards):
            row, column = divmod(index, columns)
            self._contact_cards.addWidget(card, row, column)
        for column in range(len(self._cards)):
            self._contact_cards.setColumnStretch(column, int(column < columns))


class LicenseTextDialog(QDialog):
    """Scrollable plain-text viewer for license, notice, or optional EULA text."""

    def __init__(self, title: str, text: str, parent=None):
        super().__init__(parent)
        self.setObjectName("licenseDocumentDialog")
        self.setWindowTitle(title)
        self.resize(640, 480)

        layout = make_vbox(self)
        self.text_edit = QTextEdit(self, objectName="licenseDocumentText", readOnly=True)
        self.text_edit.setPlainText(text)
        self.text_edit.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        layout.addWidget(self.text_edit)

        footer = make_hbox()
        footer.addStretch()
        footer.addWidget(make_button(
            trans.t("btn_close"), self.accept, object_name="licenseDocumentCloseButton", auto_default=False, parent=self,
        ))
        layout.addLayout(footer)


class AboutDialog(_LicenseDialogMixin, QDialog):
    """About OpenFocus dialog displaying Apache 2.0 license and optional EULA."""

    def __init__(self, parent=None, *, license_search_dirs=None):
        from constants import app_display_version

        super().__init__(parent)
        self.setObjectName("aboutDialog")
        self.setWindowTitle(trans.t("menu_about"))
        self.resize(520, 320)
        self._license_info = get_license_summary(search_dirs=license_search_dirs)

        layout = make_vbox(self, spacing=10)
        self.title_label = QLabel(f"OpenFocus v{app_display_version()}", self, objectName="aboutTitleLabel")
        title_font = QFont(self.title_label.font())
        title_font.setBold(True)
        title_font.setPointSize(title_font.pointSize() + 3)
        self.title_label.setFont(title_font)
        layout.addWidget(self.title_label)

        notice_summary = (
            self._license_info.notice_text.strip()
            if self._license_info.notice_text else "Copyright 2025-2026 Xinzhe Xie / OpenFocus"
        )
        self.notice_label = self._plain_label(notice_summary, "aboutNoticeLabel", layout)
        self.license_label = self._plain_label(self._license_info.oss_license_name, "aboutLicenseLabel", layout)

        self.eula_section = QFrame(self, objectName="aboutEulaSection")
        eula_layout = make_vbox(self.eula_section, margins=(0, 4, 0, 0), spacing=4)
        self.eula_label = self._plain_label(trans.t("about_eula"), "aboutEulaLabel", eula_layout, parent=self.eula_section)
        self.eula_section.setVisible(self._license_info.has_eula)
        layout.addWidget(self.eula_section)
        layout.addStretch()

        buttons = make_hbox()
        self.license_button, self.eula_button = self._make_license_buttons(self)
        self.eula_button.setVisible(self._license_info.has_eula)
        buttons.addWidget(self.license_button)
        buttons.addWidget(self.eula_button)
        buttons.addStretch()
        buttons.addWidget(make_button(
            trans.t("btn_close"), self.accept, object_name="aboutCloseButton", auto_default=False, parent=self,
        ))
        layout.addLayout(buttons)

    @staticmethod
    def _plain_label(text, obj_name, layout, *, parent=None):
        label = QLabel(text, parent, objectName=obj_name, wordWrap=True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(label)
        return label

    @property
    def license_info(self):
        return self._license_info
