"""First-run welcome entry points with step overview and interactive tour launch."""
from PyQt6 import sip
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QBoxLayout, QCheckBox, QComboBox, QDialog, QFormLayout, QFrame, QLabel,
    QScrollArea, QStyle, QToolButton, QWidget,
)

from locales import trans
from ui import styles
from ui._qt_builders import make_button, make_card, make_hbox, make_vbox
from utils.design_tokens import PALETTES, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes
from utils.settings_store import DEFAULT_THEME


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
        self._step_titles: list[QLabel] = []
        self._step_descs: list[QLabel] = []
        self.setWindowTitle(trans.t('welcome_title'))

        root = make_vbox(self, margins=SPACE['xl'], spacing=SPACE['md'])
        self._scroll = QScrollArea()
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setWidgetResizable(True)
        content = QWidget()
        layout = make_vbox(content, margins=0, spacing=SPACE['md'])
        self._scroll.setWidget(content)
        root.addWidget(self._scroll, 1)

        heading = _plain_label(trans.t('welcome_heading'))
        heading.setStyleSheet(
            f"font-size: {ui_font_sizes(styles.CURRENT_FONT_SIZE)['title']}pt; font-weight: {WEIGHT['bold']};"
        )
        layout.addWidget(heading)
        layout.addWidget(_plain_label(trans.t('welcome_body')))

        self._steps_row = make_hbox(spacing=SPACE['sm'])
        for idx in range(1, 4):
            card, cl = make_card("welcomeStepCard", margins=(SPACE['md'], SPACE['sm'] + 2, SPACE['md'], SPACE['sm'] + 2), spacing=SPACE['xs'])
            stitle = _plain_label(trans.t(f'welcome_step{idx}_title'), object_name='welcomeStepTitle')
            sdesc = _plain_label(trans.t(f'welcome_step{idx}_desc'), object_name='welcomeStepDesc')
            cl.addWidget(stitle)
            cl.addWidget(sdesc)
            cl.addStretch()
            self._step_frames.append(card)
            self._step_titles.append(stitle)
            self._step_descs.append(sdesc)
            self._steps_row.addWidget(card, 1)
        layout.addLayout(self._steps_row)

        self._settings_button = QToolButton()
        self._settings_button.setText(trans.t('menu_settings'))
        self._settings_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._settings_button.setCheckable(True)
        self._settings_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._settings_button.setArrowType(Qt.ArrowType.RightArrow)
        layout.addWidget(self._settings_button, alignment=Qt.AlignmentFlag.AlignLeft)

        self._preferences = QWidget()
        preferences = make_vbox(self._preferences, margins=0, spacing=SPACE['sm'])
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

        self._action_row = make_hbox(spacing=SPACE['sm'])
        self.btn_load_demo = make_button(
            trans.t('btn_load_demo'), self._load_demo, object_name='secondaryButton',
            tooltip=trans.t('btn_load_demo_hint'),
            enabled=callable(getattr(main_window, 'load_demo_stack', None)),
        )
        self.btn_get_started = make_button(trans.t('btn_get_started'), self.accept, object_name='secondaryButton')
        self.btn_start_tour = make_button(
            trans.t('btn_start_guided_tour'), self._start_guided_tour, object_name='primaryButton',
            enabled=callable(getattr(main_window, 'start_guided_tour', None)),
        )
        for btn in (self.btn_load_demo, self.btn_get_started, self.btn_start_tour):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._action_row.addWidget(self.btn_load_demo)
        self._action_row.addStretch()
        self._action_row.addWidget(self.btn_get_started)
        self._action_row.addWidget(self.btn_start_tour)
        root.addLayout(self._action_row)

        self._apply_card_theme()
        self._settings_button.toggled.connect(self._show_preferences)
        self._preferences.hide()
        self._fit(560)
        default_button = self.btn_start_tour if self.btn_start_tour.isEnabled() else self.btn_get_started
        default_button.setDefault(True)
        default_button.setFocus()

    def _on_theme_selected(self, index: int) -> None:
        if self._main_window is not None:
            self._main_window.apply_theme(self._theme_combo.itemData(index))
            self._apply_card_theme()
            self._fit(self.width())

    def _apply_card_theme(self) -> None:
        t = palette(getattr(self._main_window, 'ui_theme', styles.CURRENT_THEME))
        self._scroll.widget().setStyleSheet(
            f"QFrame#welcomeStepCard {{ background-color: {t['surfaceSunken']}; "
            f"border: 1px solid {t['border']}; border-radius: {RADIUS['md']}px; }}"
            f"QLabel#welcomeStepTitle {{ color: {t['text']}; font-weight: {WEIGHT['semibold']}; background: transparent; }}"
            f"QLabel#welcomeStepDesc {{ color: {t['textMuted']}; background: transparent; }}"
        )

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

    def _show_preferences(self, visible):
        self._settings_button.setArrowType(Qt.ArrowType.DownArrow if visible else Qt.ArrowType.RightArrow)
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
        actions_width = sum(b.sizeHint().width() for b in buttons) + 2 * SPACE['sm']
        card_width = max(144, *(c.minimumSizeHint().width() for c in self._step_frames))
        steps_width = len(self._step_frames) * card_width + 2 * SPACE['sm']
        direction = QBoxLayout.Direction
        self._action_row.setDirection(direction.LeftToRight if actions_width <= content_width else direction.TopToBottom)
        self._steps_row.setDirection(direction.LeftToRight if steps_width <= content_width else direction.TopToBottom)

        content_height = self._scroll.widget().layout().totalHeightForWidth(content_width)
        fixed_height = margins.top() + margins.bottom() + root.spacing() + self._action_row.sizeHint().height()
        self.resize(width, min(max_height, content_height + fixed_height))
        root.activate()
