"""ROI-related dialogs."""
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QRadioButton

from locales import trans
from ui._qt_builders import labeled_row, make_group, make_vbox, set_confirmation_button_order
from ui.context_help import register_help_target

_ROI_PREVIEW_WORKERS = set()


class ROIRenderOptionsDialog(QDialog):
    """Dialog to ask user how to handle ROI fusion result."""

    def __init__(self, num_frames: int, parent=None, *,
                 frame_names=None, roi_size=None, output_size=None,
                 frames=None, frame_indices=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("dialog_roi_title"))
        self._frame_names = list(frame_names or [])
        self._roi_size = tuple(roi_size) if roi_size else None
        self._output_size = tuple(output_size) if output_size else None
        self._frames = list(frames or [])
        self._frame_indices = list(frame_indices) if frame_indices is not None else list(range(num_frames))
        self._preview_key = self._pending_preview = None
        self._preview_workers = set()
        self.finished.connect(self._cancel_previews)
        self.mode, self.base_frame_index = "crop", 0

        layout = make_vbox(self)
        group, vbox = make_group(trans.t("dialog_roi_group_output"))
        group.setToolTip(trans.t("dialog_roi_msg"))
        self.rb_crop = QRadioButton(trans.t("dialog_roi_opt_crop"))
        self.rb_crop.setToolTip(trans.t("dialog_roi_opt_crop_tooltip"))
        self.rb_crop.setChecked(True)
        self.rb_paste = QRadioButton(trans.t("dialog_roi_opt_paste"))
        self.rb_paste.setToolTip(trans.t("dialog_roi_opt_paste_tooltip"))
        vbox.addWidget(self.rb_crop)
        vbox.addWidget(self.rb_paste)
        self.lbl_choice_hint = QLabel(wordWrap=True, objectName="mutedLabel", textFormat=Qt.TextFormat.PlainText)
        vbox.addWidget(self.lbl_choice_hint)
        layout.addWidget(group)
        register_help_target(self, "roi_options")

        self.combo_frames = QComboBox()
        self.combo_frames.setAccessibleName(trans.t("dialog_roi_lbl_base"))
        self.combo_frames.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_frames.setMinimumContentsLength(16)
        for i in range(num_frames):
            name = self._frame_names[i] if i < len(self._frame_names) else ""
            number = self._frame_indices[i] + 1
            label = (trans.t("dialog_roi_frame_named").format(i=number, name=name) if name
                     else trans.t("dialog_roi_frame_plain").format(i=number))
            self.combo_frames.addItem(label, i)
        self.combo_frames.setCurrentIndex(0)

        self.frame_container, _ = make_group(trans.t("dialog_roi_group_base"), QHBoxLayout)
        row, lbl_base = labeled_row(trans.t("dialog_roi_lbl_base"), self.combo_frames, stretch=0)
        lbl_base.setBuddy(self.combo_frames)
        self.frame_container.layout().addLayout(row)
        self.frame_container.hide()
        layout.addWidget(self.frame_container)

        self.lbl_preview = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumHeight(100)
        layout.addWidget(self.lbl_preview)

        self.lbl_output = QLabel("", wordWrap=True)
        self.lbl_output.setObjectName("mutedLabel")
        layout.addWidget(self.lbl_output)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        set_confirmation_button_order(btns)
        if (btn_ok := btns.button(QDialogButtonBox.StandardButton.Ok)):
            btn_ok.setText(trans.t('btn_ok'))
            btn_ok.setObjectName("primaryButton")
        if (btn_cancel := btns.button(QDialogButtonBox.StandardButton.Cancel)):
            btn_cancel.setText(trans.t('btn_cancel'))
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        layout.addWidget(btns)

        self.rb_paste.toggled.connect(self._sync_choice)
        self.combo_frames.currentIndexChanged.connect(self._sync_choice)
        self._sync_choice()

    def _sync_choice(self, *_args):
        crop = self.rb_crop.isChecked()
        self.lbl_choice_hint.setText(self.rb_crop.toolTip() if crop else self.rb_paste.toolTip())
        self.frame_container.setVisible(not crop)
        index = self.combo_frames.currentIndex()
        has_frame = 0 <= index < len(self._frames)
        if has_frame:
            frame = self._frames[index]
            self._output_size = (frame.shape[1], frame.shape[0])
            if not crop:
                self._show_base_preview(index, frame)
        if crop:
            self._cancel_previews()
        self.lbl_preview.setVisible(not crop and has_frame)
        size = self._roi_size if crop else self._output_size
        text = trans.t("dialog_roi_size_crop" if crop else "dialog_roi_size_paste")
        if size:
            text += " " + trans.t("dialog_roi_size_px").format(w=size[0], h=size[1])
        self.lbl_output.setText(text)
        self.layout().activate()
        if crop:
            # The base row hides in crop mode: refit the narrower crop width so
            # the wrapped hint label keeps the same height across mode switches.
            width = self.sizeHint().width()
        else:
            width = self.width() if self.isVisible() else self.sizeHint().width()
        self.resize(width, self.layout().totalHeightForWidth(width))

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_choice()

    def _cancel_previews(self, *_args):
        self._preview_key = self._pending_preview = None
        for worker in tuple(self._preview_workers):
            worker.request_cancel()

    def _show_base_preview(self, index, frame):
        key = (index, id(frame))
        if self._preview_key == key:
            return
        self._cancel_previews()
        self._preview_key = key
        self.lbl_preview.clear()
        metadata = getattr(frame, 'linear_metadata', None) or getattr(self.parent(), 'linear_dng_metadata', None)
        from ui.frame_pixels import window_look
        look = window_look(self.parent(), frame, index=index) if metadata is None else b""
        if isinstance(frame, np.ndarray):
            from core.source_previews import render_source_region
            from ui.qt_image_utils import cv2_to_pixmap
            image, _ = render_source_region(frame, (0, 0, frame.shape[1], frame.shape[0]), (238, 118), metadata, icc_profile=look)
            self.lbl_preview.setPixmap(cv2_to_pixmap(image))
            return
        if self._preview_workers:
            self._pending_preview = (index, frame)
            return
        from ui.workers import ROIFramePreviewWorker
        from ui.qt_image_utils import cv2_to_pixmap
        worker = ROIFramePreviewWorker(frame, key, ('preview', 0, (0, 0, frame.shape[1], frame.shape[0]), (238, 118)), metadata=metadata, icc_profile=look)
        self._preview_workers.add(worker)
        _ROI_PREVIEW_WORKERS.add(worker)

        def ready(decoded_key, _request, image, _rect):
            worker.request_cancel()
            if decoded_key == self._preview_key and image is not None:
                self.lbl_preview.setPixmap(cv2_to_pixmap(image))

        def failed(decoded_key, message):
            if decoded_key == self._preview_key:
                self.lbl_preview.setText(message)

        def finished():
            self._preview_workers.discard(worker)
            _ROI_PREVIEW_WORKERS.discard(worker)
            worker.deleteLater()
            pending, self._pending_preview = self._pending_preview, None
            if pending is not None and self._preview_key == (pending[0], id(pending[1])):
                self._preview_key = None
                self._show_base_preview(*pending)

        worker.ready.connect(ready)
        worker.failed.connect(failed)
        worker.finished.connect(finished)
        worker.start()

    def accept(self):
        if self.rb_paste.isChecked():
            self.mode = "paste"
            data = self.combo_frames.currentData()
            self.base_frame_index = int(data) if data is not None else self.combo_frames.currentIndex()
        else:
            self.mode = "crop"
        super().accept()
