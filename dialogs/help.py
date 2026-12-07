"""Help and information dialogs."""
from html import escape
from html.parser import HTMLParser

from PyQt6 import sip
from PyQt6.QtGui import QTextOption
from PyQt6.QtWidgets import QApplication, QDialog, QPushButton, QTextBrowser, QVBoxLayout

from core.algorithms import registration_algorithms
from locales import trans
from utils.design_tokens import palette


class _FirstParagraph(HTMLParser):
    """Extract introductory prose from translated help HTML."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.in_paragraph = self.done = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == 'p' and not self.done:
            self.in_paragraph = True

    def handle_endtag(self, tag):
        if tag == 'p' and self.in_paragraph:
            self.in_paragraph = False
            self.done = True

    def handle_data(self, data):
        if self.in_paragraph:
            self.parts.append(data)


def _method_help(title, sections, parent, intro=''):
    """Build a themed, wrapping document from translated registry metadata."""
    from ui import styles

    c = palette(styles.widget_theme(parent))
    parts = [f'<h1 style="color:{c["text"]}; margin-bottom:12px;">{escape(title)}</h1>']
    if intro:
        parts.append(f'<p style="color:{c["textMuted"]}; margin-bottom:20px;">{escape(intro)}</p>')
    for heading, methods in sections:
        if heading:
            parts.append(f'<h2 style="color:{c["accentSoftText"]}; margin-top:20px; margin-bottom:10px;">{escape(heading)}</h2>')
        for label, hint in methods:
            hint_html = f'<br/><span style="color:{c["textMuted"]};">{escape(hint)}</span>' if hint else ''
            parts.append(f'<p style="margin-top:12px; margin-bottom:16px; color:{c["text"]};"><b>{escape(label)}</b>{hint_html}</p>')
    return ''.join(parts)


class HelpDialog(QDialog):
    """Help information dialog."""

    def __init__(self, title, content, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(500, 400)
        layout = QVBoxLayout(self)

        self.text_browser = QTextBrowser()
        self.text_browser.setHtml(content)
        self.text_browser.setOpenExternalLinks(True)
        self.text_browser.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        layout.addWidget(self.text_browser)

        close_btn = QPushButton(trans.t('btn_close'))
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn)
        self._center_on_host(parent)

    def _center_on_host(self, host=None):
        """Center inside the host top-level window and available screen bounds."""
        if host is not None and not sip.isdeleted(host):
            anchor = host.window()
        elif self.parentWidget() is not None and not sip.isdeleted(self.parentWidget()):
            anchor = self.parentWidget().window()
        else:
            anchor = QApplication.activeWindow()

        valid_anchor = anchor is not None and not sip.isdeleted(anchor)
        screen = (anchor.screen() if valid_anchor else None) or self.screen() or QApplication.primaryScreen()
        w, h = self.width(), self.height()
        if screen is not None:
            avail = screen.availableGeometry()
            w, h = min(w, max(240, avail.width() - 24)), min(h, max(200, avail.height() - 24))
            if (w, h) != (self.width(), self.height()):
                self.resize(w, h)
            center = anchor.frameGeometry().center() if valid_anchor and anchor.isVisible() else avail.center()
            self.move(
                max(avail.left(), min(avail.right() - w + 1, center.x() - w // 2)),
                max(avail.top(), min(avail.bottom() - h + 1, center.y() - h // 2)),
            )
        elif valid_anchor:
            center = anchor.frameGeometry().center()
            self.move(center.x() - w // 2, center.y() - h // 2)


class RenderMethodHelpDialog(HelpDialog):
    """Fusion methods, grouped in the same order as the method selector."""

    def __init__(self, parent=None):
        from ui.algorithm_combo import fusion_label, fusion_method_groups, visible_fusion_algorithms

        sections = [(None, [(trans.t('radio_no_fusion'), trans.t('radio_no_fusion_hint'))])]
        for label, members in fusion_method_groups(visible_fusion_algorithms(parent)):
            sections.append((label, [(fusion_label(s), trans.t(s.hint_key) if s.hint_key else '') for s in members]))
        title = trans.t('help_render_title')
        super().__init__(title, _method_help(title, sections, parent), parent)
        self.resize(620, 560)


class RegistrationHelpDialog(HelpDialog):
    """Registration choices, including composite registry methods."""

    def __init__(self, parent=None):
        from core.experimental import alignment_is_experimental

        intro = _FirstParagraph()
        intro.feed(trans.t('help_registration_body'))
        methods = [
            (
                f"{trans.t(s.label_key)} ({trans.t('experimental_label')})"
                if alignment_is_experimental(s.id) else trans.t(s.label_key),
                trans.t(s.hint_key) if s.hint_key else '',
            )
            for s in registration_algorithms()
        ]
        methods.append((trans.t('action_center_crop_stack'), trans.t('action_center_crop_stack_hint')))
        title = trans.t('help_registration_title')
        super().__init__(title, _method_help(title, [(None, methods)], parent, ''.join(intro.parts)), parent)
        self.resize(620, 520)


class TileHelpDialog(HelpDialog):
    """Tile parameter help dialog."""

    def __init__(self, parent=None):
        super().__init__(trans.t("help_tile_title"), trans.t("help_tile_body"), parent)
