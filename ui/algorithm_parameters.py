"""Editors for the numeric and choice parameters declared by algorithms."""
from PyQt6.QtCore import QLocale, QSignalBlocker, Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QLabel, QSizePolicy, QSlider, QWidget

from core.algorithms import validate_parameter
from locales import trans
from ui._qt_builders import configure_layout, make_hbox
from ui.context_help import register_help_target
from ui.parameter_help import create_help_button, set_help_caption
from widgets.stepper import StepperSpinBox

_ILLUSTRATED_HELP = {
    'label_ai_mode': ('ai_mode', 'parameter_help_ai_mode'),
    'label_kernel_guided': ('kernel', 'parameter_help_kernel'),
    'label_kernel_dct': ('kernel', 'parameter_help_kernel'),
    'label_kernel_gfg': ('kernel', 'parameter_help_kernel'),
    'label_of_radius': ('radius', 'parameter_help_radius'),
    'label_of_smoothing': ('blend', 'parameter_help_smoothing'),
    'label_of_feather': ('blend', 'parameter_help_feather'),
    'compare_levels': ('levels', 'parameter_help_levels'),
    'label_align_reference_frame': ('reference', 'parameter_help_reference', 'align_reference_frame_hint'),
}
_KEY_HELP_TOPICS = {
    'radius': 'radius', 'smoothing': 'smoothing', 'feather': 'feather', 'kernel_size': 'kernel',
    'N': 'levels', 'mode': 'ai_mode', 'reference_frame': 'reference',
    'max_shift_x_ratio': 'align_limits', 'max_shift_y_ratio': 'align_limits',
    'max_rotation_deg': 'align_limits', 'max_scale_change': 'align_limits',
    'auto_crop': 'align_auto_crop', 'interpolation': 'align_interpolation',
}


def _topic_for_spec(spec) -> str:
    if spec.key in _KEY_HELP_TOPICS:
        return _KEY_HELP_TOPICS[spec.key]
    if spec.label_key in _ILLUSTRATED_HELP:
        return _ILLUSTRATED_HELP[spec.label_key][0]
    return f"param:{spec.label_key}|{spec.hint_key or ''}"


class _WholeLevelEditor(StepperSpinBox):
    levelChanged = pyqtSignal()

    def __init__(self, parent, spec, value):
        super().__init__(parent, minimum=spec.minimum if spec.minimum is not None else -1e100,
                         maximum=spec.maximum if spec.maximum is not None else 1e100)
        self._hint_key = spec.hint_key
        self.load_value(value)
        self.valueChanged.connect(self._commit_level)
        self.lineEdit().textEdited.connect(self._text_edited)
        self.editingFinished.connect(self._finish_typing)

    def load_value(self, value):
        with QSignalBlocker(self):
            self.setValue(value)
        self._typed = False
        self.parameter_value = value
        hint = trans.t(self._hint_key) if self._hint_key else ''
        if value != self.value():
            exact = self.locale().toString(value, 'g', QLocale.FloatingPointPrecisionOption.FloatingPointShortest)
            hint = '\n'.join(filter(None, (hint, trans.t('whole_level_saved_value').format(value=exact))))
        self.setToolTip(hint)
        self.setAccessibleDescription(hint)
        self.lineEdit().setAccessibleDescription(hint)

    def _text_edited(self):
        self._typed = self.hasAcceptableInput()

    def _finish_typing(self):
        if self._typed:
            self._commit_level()

    def _commit_level(self):
        if self.value() != self.parameter_value:
            self.load_value(self.value())
            self.levelChanged.emit()
        self._typed = False


def _compact_label_text(text):
    return (text or '').rstrip(':： ').strip()


def _is_bool_spec(spec):
    return len(spec.choices) == 2 and all(isinstance(v, bool) for v in spec.choices) and set(spec.choices) == {True, False}


def _clear_layout(layout):
    while layout.count():
        if (item := layout.takeAt(0)) is None:
            continue
        if widget := item.widget():
            widget.setParent(None)
            widget.deleteLater()
        elif child_layout := item.layout():
            _clear_layout(child_layout)
            child_layout.deleteLater()


def _compact_spin_width(editor, spec) -> int:
    if spec.decimals > 0 and not spec.whole_level_editor:
        sample = '180.00' if (spec.maximum is not None and spec.maximum >= 100) else '0.00'
        lo, hi = 76, 92
    else:
        sample = '100' if (spec.maximum is not None and spec.maximum >= 100) else '50'
        lo, hi = 76, 86
    need = editor.fontMetrics().horizontalAdvance(sample) + 34
    return max(max(lo, min(hi, need)), editor.minimumSizeHint().width())


def _with_help_button(widget, button, *, stretch_widget=0, stretch_after=False):
    row = make_hbox(margins=0, spacing=6)
    row.addWidget(widget, stretch_widget)
    if button is not None:
        row.addWidget(button)
    if stretch_after:
        row.addStretch(1)
    return row


def _slider_spec_bounds(spec):
    if spec.choices or spec.minimum is None or spec.maximum is None:
        return None
    lo, hi = float(spec.minimum), float(spec.maximum)
    if hi <= lo:
        return None
    step = float(spec.step or 1)
    if spec.whole_level_editor or spec.decimals == 0:
        step = max(1.0, step)
    count = max(1, int(round((hi - lo) / step)))
    if count > 10_000:
        return None
    return lo, step, count


def _value_to_slider_tick(spec, value) -> int:
    lo, step, count = _slider_spec_bounds(spec)
    return max(0, min(count, int(round((float(value) - lo) / step))))


def _slider_tick_to_value(spec, tick: int):
    lo, step, _count = _slider_spec_bounds(spec)
    raw = lo + tick * step
    if spec.whole_level_editor or spec.decimals == 0:
        val = int(round(raw))
        if spec.odd and val % 2 == 0:
            val = val - 1 if spec.minimum is None or val - 1 >= spec.minimum else val + 1
        return val
    return round(raw, spec.decimals)


class AlgorithmParameterPanel(QWidget):
    """Build accessible editors in a compact inline grid without coupling to parameter names."""

    valuesChanged = pyqtSignal(dict)

    def __init__(self, parent=None, *, show_inline_help: bool = False, show_sliders: bool = False):
        super().__init__(parent)
        self.editors, self._labels, self._help_buttons, self._sliders = {}, {}, {}, {}
        self._specs, self._hidden_values = (), {}
        self._show_inline_help = bool(show_inline_help)
        self._show_sliders = bool(show_sliders)
        self._form = configure_layout(QGridLayout(self), margins=(0, 2, 0, 2))
        self._form.setHorizontalSpacing(6)
        self._form.setVerticalSpacing(5)
        self._form.setColumnStretch(4, 1)

    def set_parameters(self, specs, values=None, *, visible_parameters=None):
        """Replace the form silently; filling a form is not a user edit."""
        specs, supplied = tuple(specs), dict(values or {})
        if unknown := supplied.keys() - {s.key for s in specs}:
            raise ValueError(f"Unknown parameters: {', '.join(sorted(unknown))}")
        resolved = {s.key: validate_parameter(s, supplied.get(s.key, s.default)) for s in specs}
        hidden = {s.key for s in specs
                  if (visible_parameters is not None and s.key not in visible_parameters)
                  or (visible_parameters is None and s.key == 'feather')}
        self._hidden_values = {key: resolved[key] for key in hidden}
        specs = tuple(s for s in specs if s.key not in hidden)
        if specs == self._specs:
            for spec in specs:
                self._sync_field(spec, resolved[spec.key], update_value=True)
            return
        _clear_layout(self._form)
        self.editors.clear()
        self._labels.clear()
        self._help_buttons.clear()
        self._sliders.clear()
        self._specs = specs

        grid_row, idx = 0, 0
        align_v = Qt.AlignmentFlag.AlignVCenter
        while idx < len(specs):
            spec = specs[idx]
            if _is_bool_spec(spec) or spec.choices:
                label, editor, button = self._build_field(spec, resolved[spec.key], compact=True)
                if label is not None:
                    self._form.addWidget(label, grid_row, 0, align_v)
                col, span = (1, 4) if label is not None else (0, 5)
                if button is not None:
                    self._form.addLayout(_with_help_button(editor, button, stretch_widget=1), grid_row, col, 1, span)
                else:
                    self._form.addWidget(editor, grid_row, col, 1, span, align_v)
                grid_row += 1
                idx += 1
                continue
            if self._show_sliders and _slider_spec_bounds(spec) is not None:
                label, editor, button = self._build_field(spec, resolved[spec.key], compact=True)
                slider = self._build_slider(spec, resolved[spec.key], editor)
                header = _with_help_button(label, button, stretch_after=True) if button is not None else None
                if header is not None:
                    self._form.addLayout(header, grid_row, 0, 1, 5)
                else:
                    self._form.addWidget(label, grid_row, 0, 1, 5, align_v)
                ctrl_row = make_hbox(margins=0, spacing=8)
                ctrl_row.addWidget(slider, 1)
                ctrl_row.addWidget(editor)
                self._form.addLayout(ctrl_row, grid_row + 1, 0, 1, 5)
                grid_row += 2
                idx += 1
                continue
            run_end = idx
            while run_end < len(specs) and not specs[run_end].choices and not (self._show_sliders and _slider_spec_bounds(specs[run_end]) is not None):
                run_end += 1
            built = [self._build_field(s, resolved[s.key], compact=True) for s in specs[idx:run_end]]
            widths = [lbl.sizeHint().width() + 6 + ed.width() + (24 if btn is not None else 0)
                      for lbl, ed, btn in built]
            j = 0
            while j < len(built):
                lbl0, ed0, btn0 = built[j]
                self._form.addWidget(lbl0, grid_row, 0, align_v)
                if (j + 1 < len(built) and btn0 is None and built[j + 1][2] is None
                        and widths[j] + widths[j + 1] + 14 <= 300):
                    lbl1, ed1, _ = built[j + 1]
                    self._form.addWidget(ed0, grid_row, 1, align_v)
                    self._form.addWidget(lbl1, grid_row, 2, align_v)
                    self._form.addWidget(ed1, grid_row, 3, align_v)
                    j += 2
                else:
                    if btn0 is not None:
                        self._form.addLayout(_with_help_button(ed0, btn0, stretch_after=True), grid_row, 1, 1, 4)
                    else:
                        self._form.addWidget(ed0, grid_row, 1, align_v | Qt.AlignmentFlag.AlignLeft)
                    j += 1
                grid_row += 1
            idx = run_end

    def _sync_field(self, spec, value, *, update_value):
        editor, label = self.editors[spec.key], self._labels.get(spec.key)
        raw_label = trans.t(spec.label_key)
        if _is_bool_spec(spec):
            editor.setText(_compact_label_text(raw_label))
        elif label is not None and update_value:
            text = _compact_label_text(raw_label)
            label.setText(f"{text}:" if spec.key in self._sliders else text)
        if not spec.choices:
            editor.setFixedWidth(_compact_spin_width(editor, spec))
            editor.lineEdit().setAccessibleName(raw_label)
        slider = self._sliders.get(spec.key)
        if slider is not None:
            slider.setAccessibleName(raw_label)
        if button := self._help_buttons.get(spec.key):
            set_help_caption(button, raw_label)
        editor.setAccessibleName(raw_label)
        if spec.hint_key:
            hint = trans.t(spec.hint_key)
            if label is not None:
                label.setToolTip(hint)
            if slider is not None:
                slider.setToolTip(hint)
            if update_value or not spec.whole_level_editor:
                editor.setToolTip(hint)
        if not update_value:
            return
        with QSignalBlocker(editor):
            if _is_bool_spec(spec):
                editor.setChecked(bool(value))
            elif spec.choices:
                for index, choice in enumerate(spec.choices):
                    editor.setItemText(index, trans.t(spec.choice_labels[index]) if spec.choice_labels else str(choice))
                editor.setCurrentIndex(self._choice_index(spec, value))
            elif spec.whole_level_editor:
                editor.load_value(value)
            else:
                editor.setValue(value)
        if slider is not None:
            with QSignalBlocker(slider):
                slider.setValue(_value_to_slider_tick(spec, value))

    def _build_slider(self, spec, value, editor):
        _lo, _step, count = _slider_spec_bounds(spec)
        raw_label, topic = trans.t(spec.label_key), _topic_for_spec(spec)
        slider = QSlider(Qt.Orientation.Horizontal, self)
        slider.setObjectName(f"algorithm_parameter_slider_{spec.key}")
        slider.setRange(0, count)
        slider.setSingleStep(1)
        slider.setPageStep(max(1, count // 10))
        slider.setValue(_value_to_slider_tick(spec, value))
        slider.setAccessibleName(raw_label)
        if spec.hint_key:
            slider.setToolTip(trans.t(spec.hint_key))
        register_help_target(slider, topic)
        if (label := self._labels.get(spec.key)) is not None:
            label.setText(f"{_compact_label_text(raw_label)}:")

        def _on_slider_moved(tick, _spec=spec, _editor=editor):
            new_val = _slider_tick_to_value(_spec, tick)
            with QSignalBlocker(_editor):
                if _spec.whole_level_editor:
                    _editor.load_value(new_val)
                else:
                    _editor.setValue(new_val)
            self._edited()

        slider.valueChanged.connect(_on_slider_moved)
        self._sliders[spec.key] = slider
        return slider

    def _build_field(self, spec, value, *, compact):
        raw_label, topic = trans.t(spec.label_key), _topic_for_spec(spec)
        if _is_bool_spec(spec):
            label, editor = None, QCheckBox(_compact_label_text(raw_label), self)
            editor.setChecked(bool(value))
            editor.toggled.connect(self._edited)
        else:
            label = QLabel(_compact_label_text(raw_label) if compact else raw_label, self)
            register_help_target(label, topic)
            if spec.choices:
                editor = QComboBox(self)
                editor.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                editor.setMinimumContentsLength(8)
                editor.setMinimumWidth(92)
                editor.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                for index, choice in enumerate(spec.choices):
                    editor.addItem(trans.t(spec.choice_labels[index]) if spec.choice_labels else str(choice), choice)
                editor.setCurrentIndex(self._choice_index(spec, value))
                editor.currentIndexChanged.connect(self._edited)
                label.setBuddy(editor)
            else:
                if spec.whole_level_editor:
                    editor = _WholeLevelEditor(self, spec, value)
                    editor.levelChanged.connect(self._edited)
                else:
                    editor = StepperSpinBox(
                        self, minimum=spec.minimum if spec.minimum is not None else -1e100,
                        maximum=spec.maximum if spec.maximum is not None else 1e100,
                        step=spec.step, decimals=spec.decimals, value=value)
                    editor.valueChanged.connect(self._edited)
                editor.setProperty("compactSpin", True)
                editor.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                label.setBuddy(editor.lineEdit())
                register_help_target(editor.lineEdit(), topic)
        editor.setObjectName(f"algorithm_parameter_{spec.key}")
        register_help_target(editor, topic)
        self.editors[spec.key] = editor
        if label is not None:
            self._labels[spec.key] = label
        button = None
        if self._show_inline_help and (help_spec := _ILLUSTRATED_HELP.get(spec.label_key)) and label is not None:
            button = create_help_button(self, label, *help_spec, size=20 if compact else 24)
            self._help_buttons[spec.key] = button
        self._sync_field(spec, value, update_value=False)
        return label, editor, button

    @staticmethod
    def _choice_index(spec, value):
        return next(i for i, c in enumerate(spec.choices) if type(value) is type(c) and value == c)

    def values(self):
        result = dict(self._hidden_values)
        for spec in self._specs:
            ed = self.editors[spec.key]
            val = (bool(ed.isChecked()) if _is_bool_spec(spec)
                   else ed.currentData() if spec.choices
                   else ed.parameter_value if spec.whole_level_editor
                   else ed.value())
            result[spec.key] = validate_parameter(spec, val)
        return result

    def _edited(self, *_args):
        for spec in self._specs:
            ed = self.editors[spec.key]
            if spec.odd and not spec.choices:
                val = int(ed.value())
                if val % 2 == 0:
                    val = val - 1 if spec.minimum is None or val - 1 >= spec.minimum else val + 1
                    with QSignalBlocker(ed):
                        ed.setValue(val)
            if (slider := self._sliders.get(spec.key)) is not None:
                cur = ed.parameter_value if spec.whole_level_editor else ed.value()
                tick = _value_to_slider_tick(spec, cur)
                if slider.value() != tick:
                    with QSignalBlocker(slider):
                        slider.setValue(tick)
        self.valuesChanged.emit(self.values())
