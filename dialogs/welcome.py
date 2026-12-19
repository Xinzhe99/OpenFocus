"""First-run welcome entry points with modern studio hero, icon step cards and interactive tour launch."""
from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtCore import QSize, Qt, QTimer
from PyQt6.QtWidgets import (
    QBoxLayout, QCheckBox, QComboBox, QDialog, QFormLayout, QFrame, QLabel,
    QScrollArea, QStyle, QToolButton, QWidget,
)

from locales import trans
from ui import styles
from ui._qt_builders import make_button, make_card, make_hbox, make_vbox
from ui.studio_widgets import apply_native_titlebar_theme, make_brand_badge_pixmap, make_studio_icon
from utils.design_tokens import PALETTES, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes
from utils.settings_store import DEFAULT_THEME

_STEP_ICONS = ("folder", "layers", "compare")


def _plain_label(text: str, *, object_name: str | None = None) -> QLabel:
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setTextFormat(Qt.TextFormat.PlainText)
    if object_name:
        lbl.setObjectName(object_name)
    return lbl


class WelcomeDialog(QDialog):
    def __init__(self, parent=None, main_window=None):
        super().__init__(parent)
        self._main_window = main_window
        self._step_frames: list[QFrame] = []
        self._step_icons: list[QLabel] = []
        self._step_titles: list[QLabel] = []
        self._step_descs: list[QLabel] = []
        self.setWindowTitle(trans.t('welcome_title'))
        self.setObjectName("welcomeDialog")

        root = make_vbox(self, margins=(24, 22, 24, 20), spacing=16)
        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        content = QWidget()
        layout = make_vbox(content, margins=0, spacing=16)
        self._scroll.setWidget(content)
        root.addWidget(self._scroll, 1)

        hero, hero_layout = make_card("welcomeHero", margins=(20, 18, 20, 18), spacing=12)
        hero_row = make_hbox(margins=0, spacing=16)
        self._brand_badge = QLabel(hero)
        self._brand_badge.setFixedSize(48, 48)
        self._brand_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hero_row.addWidget(self._brand_badge, 0, Qt.AlignmentFlag.AlignTop)

        hero_text = make_vbox(margins=0, spacing=6)
        title_row = make_hbox(margins=0, spacing=8)
        self._heading = _plain_label(trans.t('welcome_heading'), object_name="welcomeHeading")
        title_row.addWidget(self._heading, 1)
        pill = QLabel("OpenFocus Studio", hero)
        pill.setObjectName("welcomeVersionPill")
        pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_row.addWidget(pill, 0, Qt.AlignmentFlag.AlignVCenter)
        hero_text.addLayout(title_row)

        self._body_label = _plain_label(trans.t('welcome_body'), object_name="welcomeBody")
        hero_text.addWidget(self._body_label)
        hero_row.addLayout(hero_text, 1)
        hero_layout.addLayout(hero_row)
        layout.addWidget(hero)

        self._steps_row = make_hbox(spacing=12)
        for idx, icon_kind in enumerate(_STEP_ICONS, start=1):
            card, cl = make_card("welcomeStepCard", margins=(16, 16, 16, 16), spacing=8)
            badge = QLabel(card)
            badge.setObjectName("welcomeStepIcon")
            badge.setFixedSize(34, 34)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cl.addWidget(badge, 0, Qt.AlignmentFlag.AlignLeft)
            stitle = _plain_label(trans.t(f'welcome_step{idx}_title'), object_name='welcomeStepTitle')
            sdesc = _plain_label(trans.t(f'welcome_step{idx}_desc'), object_name='welcomeStepDesc')
            cl.addWidget(stitle)
            cl.addWidget(sdesc)
            cl.addStretch()
            self._step_frames.append(card)
            self._step_icons.append(badge)
            self._step_titles.append(stitle)
            self._step_descs.append(sdesc)
            self._steps_row.addWidget(card, 1)
        layout.addLayout(self._steps_row)

        self._settings_button = QToolButton()
        self._settings_button.setObjectName("welcomeSettingsToggle")
        self._settings_button.setText(trans.t('menu_settings'))
        self._settings_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._settings_button.setIconSize(QSize(14, 14))
        self._settings_button.setCheckable(True)
        self._settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._settings_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout.addWidget(self._settings_button, alignment=Qt.AlignmentFlag.AlignLeft)

        self._preferences, preferences = make_card("welcomePrefsCard", margins=(16, 12, 16, 12), spacing=SPACE['sm'])
        theme_row = QFormLayout()
        theme_row.setContentsMargins(0, 0, 0, 0)
        theme_row.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        theme_row.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        theme_label = QLabel(trans.t('welcome_choose_theme'))
        theme = QComboBox()
        for code in (*PALETTES, 'system'):
            theme.addItem(trans.t(f'theme_{code}'), code)
        theme.setCurrentIndex(theme.findData(getattr(main_window, 'theme_mode', DEFAULT_THEME)))
        theme.setEnabled(main_window is not None)
        if main_window is not None:
            theme.currentIndexChanged.connect(self._on_theme_selected)
        self._theme_combo = theme
        theme_label.setBuddy(theme)
        theme_row.addRow(theme_label, theme)
        preferences.addLayout(theme_row)

        manager = getattr(self._main_window, 'update_manager', None)
        self.chk_include_beta = QCheckBox(trans.t('action_include_beta'))
        self.chk_include_beta.setProperty('controlId', 'chk_include_beta')
        self.chk_include_beta.setChecked(bool(getattr(manager, 'include_beta', False)))
        self.chk_include_beta.setToolTip(trans.t('action_include_beta_with_hint'))
        self.chk_include_beta.setEnabled(manager is not None)
        if manager is not None:
            self.chk_include_beta.toggled.connect(manager.set_include_beta)
        preferences.addWidget(self.chk_include_beta)
        hint = QLabel(trans.t('welcome_experimental_hint'))
        hint.setObjectName('mutedLabel')
        hint.setWordWrap(True)
        preferences.addWidget(hint)
        layout.addWidget(self._preferences)

        self._action_row = make_hbox(spacing=10)
        self.btn_load_demo = make_button(
            trans.t('btn_load_demo'), self._load_demo, object_name='welcomeGhostButton',
            tooltip=trans.t('btn_load_demo_hint'),
            enabled=callable(getattr(main_window, 'load_demo_stack', None)),
        )
        self.btn_get_started = make_button(trans.t('btn_get_started'), self.accept, object_name='welcomeGhostButton')
        self.btn_start_tour = make_button(
            trans.t('btn_start_guided_tour'), self._start_guided_tour, object_name='primaryButton',
            enabled=callable(getattr(main_window, 'start_guided_tour', None)),
        )
        for btn in (self.btn_load_demo, self.btn_get_started, self.btn_start_tour):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(36)
            btn.setIconSize(QSize(15, 15))
        self._action_row.addWidget(self.btn_load_demo)
        self._action_row.addStretch()
        self._action_row.addWidget(self.btn_get_started)
        self._action_row.addWidget(self.btn_start_tour)
        root.addLayout(self._action_row)

        self._apply_card_theme()
        self._settings_button.toggled.connect(self._show_preferences)
        self._preferences.hide()
        self._fit(640)
        default_button = self.btn_start_tour if self.btn_start_tour.isEnabled() else self.btn_get_started
        default_button.setDefault(True)
        default_button.setFocus()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        theme = getattr(self._main_window, 'ui_theme', styles.CURRENT_THEME)
        apply_native_titlebar_theme(self, dark=(theme != "light"))

    def _on_theme_selected(self, index: int) -> None:
        if self._main_window is not None:
            self._main_window.apply_theme(self._theme_combo.itemData(index))
            self._apply_card_theme()
            self._fit(self.width())

    def _sync_settings_chevron(self, expanded: bool) -> None:
        theme = getattr(self._main_window, 'ui_theme', styles.CURRENT_THEME)
        t = palette(theme)
        self._settings_button.setIcon(make_studio_icon("chevron_down" if expanded else "chevron_right", t["textMuted"], 14))

    def _apply_card_theme(self) -> None:
        theme = getattr(self._main_window, 'ui_theme', styles.CURRENT_THEME)
        t = palette(theme)
        f = ui_font_sizes(styles.CURRENT_FONT_SIZE)
        apply_native_titlebar_theme(self, dark=(theme != "light"))

        self._brand_badge.setPixmap(make_brand_badge_pixmap(theme, 48))
        for badge, kind in zip(self._step_icons, _STEP_ICONS):
            badge.setPixmap(make_studio_icon(kind, t["accent"], 17).pixmap(17, 17))
        self.btn_load_demo.setIcon(make_studio_icon("sparkles", t["accent"], 15))
        self.btn_start_tour.setIcon(make_studio_icon("compass", t["textOnAccent"], 15))
        self._sync_settings_chevron(self._settings_button.isChecked())

        self.setStyleSheet(styles._rules([
            ("QDialog#welcomeDialog", f"background-color: {t['bg']};"),
            ("QFrame#welcomeHero", f"background-color: {t['surface']}; border: none; border-radius: {RADIUS['lg']}px;"),
            ("QLabel#welcomeHeading", f"color: {t['text']}; font-size: {f['title'] + 3}pt; font-weight: {WEIGHT['bold']}; background: transparent;"),
            ("QLabel#welcomeBody", f"color: {t['textMuted']}; font-size: {f['body'] - 1}pt; background: transparent;"),
            ("QLabel#welcomeVersionPill", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border: none; border-radius: {RADIUS['pill']}px; padding: 3px 10px; font-size: {f['caption']}pt; font-weight: {WEIGHT['semibold']};"),
            ("QFrame#welcomeStepCard", f"background-color: {t['surface']}; border: none; border-radius: {RADIUS['md']}px;"),
            ("QLabel#welcomeStepIcon", f"background-color: {t['accentSoft']}; border: none; border-radius: 10px;"),
            ("QLabel#welcomeStepTitle", f"color: {t['text']}; font-size: {f['body']}pt; font-weight: {WEIGHT['semibold']}; background: transparent;"),
            ("QLabel#welcomeStepDesc", f"color: {t['textMuted']}; font-size: {f['caption'] + 1}pt; background: transparent;"),
            ("QToolButton#welcomeSettingsToggle", f"background-color: transparent; color: {t['textMuted']}; border: none; border-radius: {RADIUS['sm']}px; padding: 4px 10px 4px 6px; font-size: {f['caption'] + 1}pt; font-weight: {WEIGHT['medium']};"),
            ("QToolButton#welcomeSettingsToggle:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
            ("QToolButton#welcomeSettingsToggle:checked", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
            ("QFrame#welcomePrefsCard", f"background-color: {t['surface']}; border: none; border-radius: {RADIUS['md']}px;"),
            ("QPushButton#welcomeGhostButton", f"background-color: {t['surface']}; color: {t['text']}; border: none; border-radius: {RADIUS['sm']}px; padding: 0px 14px; font-weight: {WEIGHT['medium']};"),
            ("QPushButton#welcomeGhostButton:hover", f"background-color: {t['surfaceHover']};"),
            ("QPushButton#welcomeGhostButton:pressed", f"background-color: {t['surfaceActive']};"),
            ("QPushButton#welcomeGhostButton:disabled", f"background-color: {t['controlDisabled']}; color: {t['textFaint']};"),
        ]))

    def _load_demo(self) -> None:
        self._finish_and_run(getattr(self._main_window, 'load_demo_stack', None))

    def _start_guided_tour(self) -> None:
        self._finish_and_run(getattr(self._main_window, 'start_guided_tour', None), load_demo_if_empty=True)

    def _finish_and_run(self, action, **kwargs) -> None:
        window = self._main_window
        self.accept()
        if not callable(action):
            return

        def run():
            if (not sip.isdeleted(window) and not getattr(window, '_shutting_down', False)
                    and not getattr(window, '_close_confirmation_active', False)):
                action(**kwargs)

        QTimer.singleShot(0, run)

    def _show_preferences(self, visible: bool) -> None:
        self._sync_settings_chevron(visible)
        self._preferences.setVisible(visible)
        self._fit(self.width())
        if visible:
            self._scroll.ensureWidgetVisible(self._theme_combo)

    def _fit(self, width: int) -> None:
        self.ensurePolished()
        parent = self.parentWidget()
        screen = parent.screen() if parent is not None and not self.isVisible() else self.screen()
        available = screen.availableGeometry()
        style = self.style()
        frame = style.pixelMetric(QStyle.PixelMetric.PM_DefaultFrameWidth, None, self)
        title = style.pixelMetric(QStyle.PixelMetric.PM_TitleBarHeight, None, self)
        width = min(width, max(1, available.width() - 2 * frame))
        max_height = max(1, available.height() - title - 2 * frame)
        root = self.layout()
        margins = root.contentsMargins()
        content_width = max(1, width - margins.left() - margins.right())

        buttons = (self.btn_load_demo, self.btn_get_started, self.btn_start_tour)
        actions_width = sum(b.sizeHint().width() for b in buttons) + 2 * 10
        card_width = max(164, *(c.minimumSizeHint().width() for c in self._step_frames))
        steps_width = len(self._step_frames) * card_width + 2 * 12
        direction = QBoxLayout.Direction
        self._action_row.setDirection(direction.LeftToRight if actions_width <= content_width else direction.TopToBottom)
        self._steps_row.setDirection(direction.LeftToRight if steps_width <= content_width else direction.TopToBottom)

        content_height = self._scroll.widget().layout().totalHeightForWidth(content_width)
        fixed_height = margins.top() + margins.bottom() + root.spacing() + self._action_row.sizeHint().height()
        self.resize(width, min(max_height, content_height + fixed_height + 6))
        root.activate()
