"""Preview calibrated XY groups before starting microscope fusion."""
from PyQt6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PyQt6.QtWidgets import (QDialog, QDialogButtonBox, QHeaderView, QLabel,
                             QPushButton, QTableView, QVBoxLayout)

from locales import trans
from ui.context_help import register_help_target, show_context_help


class _ScanViewModel(QAbstractTableModel):
    HEADERS = ('microscope_x', 'microscope_y', 'microscope_plane_count', 'microscope_view_status')

    def __init__(self, scan, parent):
        super().__init__(parent)
        self.scan = scan
        self.expected = scan.expected_planes
        self.counts = tuple(view.available_count for view in scan.views)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.scan.views)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return trans.t(self.HEADERS[section])
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row, column = index.row(), index.column()
        view, count = self.scan.views[row], self.counts[row]
        if role == Qt.ItemDataRole.DisplayRole:
            if column == 0:
                return f'{view.x_um:.12g}'
            if column == 1:
                return f'{view.y_um:.12g}'
            if column == 2:
                return f'{count} / {self.expected}'
            return trans.t('microscope_missing_view' if not count else
                           'microscope_incomplete_view' if count < self.expected else
                           'microscope_complete_view')
        if role == Qt.ItemDataRole.ToolTipRole:
            if not count and not view.planes:
                return trans.t('microscope_declared_missing')
            found = ', '.join(f'{plane.z_um:.12g}' for plane in view.planes if plane.available)
            missing = ', '.join(f'{plane.z_um:.12g}' for plane in view.planes if not plane.available)
            lines = []
            if found:
                lines.append(trans.t('microscope_sorted_z').format(z=found))
            if missing:
                lines.append(trans.t('microscope_missing_z').format(z=missing))
            if len(view.planes) < self.expected:
                lines.append(trans.t('microscope_undeclared_planes').format(
                    count=self.expected - len(view.planes)))
            return '\n'.join(lines)
        return None

    def retranslate(self):
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, len(self.HEADERS) - 1)
        self.dataChanged.emit(self.index(0, 0), self.index(self.rowCount() - 1, len(self.HEADERS) - 1))


class MosaicScanPreview(QDialog):
    def __init__(self, scan, parent):
        super().__init__(parent)
        self.setObjectName('mosaicScanPreview')
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(700, 470)
        self.model = _ScanViewModel(scan, self)
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setAlternatingRowColors(True)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.start = QPushButton()
        self.start.setObjectName('mosaicScanStart')
        self.start.setEnabled(any(self.model.counts))
        self.buttons.addButton(self.start, QDialogButtonBox.ButtonRole.AcceptRole)
        self.help = self.buttons.addButton(QDialogButtonBox.StandardButton.Help)
        self.help.clicked.connect(lambda: show_context_help('mosaic_scan', self))
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        register_help_target(self, 'mosaic_scan')
        trans.languageChanged.connect(self._retranslate)
        self._retranslate()

    def _retranslate(self):
        self.setWindowTitle(trans.t('microscope_preview_title'))
        self.setToolTip(trans.t('ctx_help_mosaic_scan_body'))
        self.table.setToolTip(self.toolTip())
        self.start.setText(trans.t('microscope_start'))
        self.help.setText(trans.t('microscope_format_help'))
        self.buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(trans.t('btn_cancel'))
        counts = self.model.counts
        missing = counts.count(0)
        incomplete = sum(0 < count < self.model.expected for count in counts)
        px_x, px_y = self.model.scan.pixel_size_um
        summary = trans.t('microscope_summary').format(
            views=len(counts), planes=sum(counts), missing=missing, incomplete=incomplete,
            x=f'{px_x:.12g}', y=f'{px_y:.12g}')
        if missing == len(counts):
            summary += '\n' + trans.t('microscope_no_planes')
        self.summary.setText(summary)
        self.model.retranslate()
