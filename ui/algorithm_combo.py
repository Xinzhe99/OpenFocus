"""Shared fusion method families and dropdown presentation."""
import importlib.util

from PyQt6.QtCore import QEvent, QObject, QSignalBlocker, Qt
from PyQt6.QtGui import QBrush, QFont, QPalette
from PyQt6.QtWidgets import QToolTip

from core.algorithms import FUSION_DEFAULT, FUSION_FAMILY_ORDER, fusion_algorithms, get_fusion
from core.experimental import (
    alignment_is_experimental, alignment_is_locked, experimental_enabled, legacy_enabled,
)
from locales import trans

_FAMILY_LABEL_KEYS = {
    'openfocus': 'group_openfocus_methods',
    'stackmff': 'group_stackmff_methods',
    'other': 'group_other_methods',
}
_LOCKED_HINT_ROLE = Qt.ItemDataRole.UserRole + 101


class _LockedItemHint(QObject):
    def __init__(self, combo):
        super().__init__(combo)
        self.combo = combo

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.ToolTip):
            pos = event.position().toPoint() if hasattr(event, 'position') else event.pos()
            index = self.combo.view().indexAt(pos)
            hint = index.data(_LOCKED_HINT_ROLE) if index.isValid() else None
            if hint:
                gpos = event.globalPosition().toPoint() if hasattr(event, 'globalPosition') else event.globalPos()
                QToolTip.showText(gpos, hint, watched)
                return True
        return super().eventFilter(watched, event)


def _install_locked_item_hint(combo):
    if not hasattr(combo, '_experimental_hint_filter'):
        combo._experimental_hint_filter = _LockedItemHint(combo)
        combo.view().viewport().installEventFilter(combo._experimental_hint_filter)


def _package_available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def fusion_unavailable_reason(spec, ai_available):
    """Return a localized explanation for a missing optional backend."""
    if spec.neural and ai_available is False:
        return trans.t("msg_stackmff_unavailable_text")
    if spec.id == 'dtcwt' and not all(map(_package_available, ('dtcwt', 'scipy', 'six'))):
        return trans.t("env_dtcwt_unavailable")
    return ""


def fusion_lock_reason(spec, window, ai_available=None):
    """Explain every condition preventing a desktop user from running this method."""
    dependency = fusion_unavailable_reason(spec, ai_available)
    opt_in = (trans.t('legacy_locked_hint') if spec.legacy and not legacy_enabled(window)
              else trans.t('experimental_locked_hint') if not spec.legacy and spec.experimental and not experimental_enabled(window)
              else '')
    return '\n\n'.join(filter(None, (opt_in, dependency)))


def fusion_label(spec):
    label = trans.t(spec.label_key)
    if spec.legacy:
        return f"{label} ({trans.t('legacy_label')})"
    return f"{label} ({trans.t('experimental_label')})" if spec.experimental else label


def visible_fusion_algorithms(window=None, *, specs=None, include_current=None):
    """Return registered fusion algorithms visible in the Desktop UI."""
    all_specs = fusion_algorithms() if specs is None else specs
    show_legacy = legacy_enabled(window)
    return tuple(s for s in all_specs
                 if not s.legacy or show_legacy or (include_current is not None and s.id == include_current))


def desktop_fusion_lock_reason(window, method):
    if method is None or method == 'none':
        return ''
    return fusion_lock_reason(get_fusion(method), window, getattr(window, '_stackmff_available', None))


def apply_method_availability(combo, specs, window, *, alignment=False,
                              ai_available=None, recommended=None):
    """Update labels and disabled explanations without changing the selection."""
    _install_locked_item_hint(combo)
    model = combo.model()
    for spec in specs:
        if (index := combo.findData(spec.id)) < 0:
            continue
        if alignment:
            label = trans.t(spec.label_key)
            if alignment_is_experimental(spec.id):
                label += f" ({trans.t('experimental_label')})"
            reason = trans.t('experimental_locked_hint') if alignment_is_locked(window, spec.id) else ''
        else:
            label = fusion_label(spec)
            reason = fusion_lock_reason(spec, window, ai_available)
        if spec.id == recommended:
            label += f" ({trans.t('recommended')})"
        combo.setItemText(index, label)
        combo.setItemData(index, reason or None, _LOCKED_HINT_ROLE)
        if (item := model.item(index)) is not None:
            item.setEnabled(not reason)
        hint = trans.t(spec.hint_key) if spec.hint_key else ''
        combo.setItemData(index, '\n\n'.join(t for t in (hint, reason) if t), Qt.ItemDataRole.ToolTipRole)


def selected_item_enabled(combo):
    index = combo.currentIndex()
    item = combo.model().item(index) if index >= 0 else None
    return item is not None and item.isEnabled()


def fusion_method_groups(specs=None):
    """Yield localized family headers and methods in registry order."""
    groups = {family: [] for family in FUSION_FAMILY_ORDER}
    for spec in (fusion_algorithms() if specs is None else specs):
        groups[spec.family].append(spec)
    for family, members in groups.items():
        if members:
            yield trans.t(_FAMILY_LABEL_KEYS[family]), members


def _add_header(combo, label):
    combo.addItem(label, None)
    item = combo.model().item(combo.count() - 1)
    item.setEnabled(False)
    font = QFont(combo.font())
    if font.pointSizeF() > 0:
        font.setPointSizeF(max(6.0, font.pointSizeF() - 1.0))
    elif font.pixelSize() > 0:
        font.setPixelSize(max(6, font.pixelSize() - 1))
    font.setBold(False)
    item.setFont(font)
    item.setForeground(QBrush(combo.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)))


def fill_fusion_combo(combo, specs=None, *, none_label=None, none_hint=None,
                      window=None, include_current=None):
    """Rebuild a method combo with family headers; preserves the selection."""
    current = combo.currentData()
    filtered = visible_fusion_algorithms(
        window, specs=specs, include_current=include_current if include_current is not None else current)
    with QSignalBlocker(combo):
        combo.clear()
        if none_label:
            combo.addItem(trans.t(none_label), 'none')
            if none_hint:
                combo.setItemData(combo.count() - 1, trans.t(none_hint), Qt.ItemDataRole.ToolTipRole)
        for label, members in fusion_method_groups(filtered):
            _add_header(combo, label)
            for spec in members:
                combo.addItem(fusion_label(spec), spec.id)
                if spec.hint_key:
                    combo.setItemData(combo.count() - 1, trans.t(spec.hint_key), Qt.ItemDataRole.ToolTipRole)
        index = combo.findData(current if current is not None else ('none' if none_label else FUSION_DEFAULT))
        if index >= 0:
            combo.setCurrentIndex(index)


def retranslate_fusion_combo(combo, specs=None, *, none_label=None,
                             none_hint=None, window=None, include_current=None):
    """Same list in the active language, keeping the selected method."""
    fill_fusion_combo(combo, specs, none_label=none_label, none_hint=none_hint,
                      window=window, include_current=include_current)
