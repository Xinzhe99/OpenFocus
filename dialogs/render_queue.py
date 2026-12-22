"""Standalone non-modal Background Render Queue window for OpenFocus."""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QDialog, QFrame, QLabel, QMessageBox, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QWidget,
)

from core.algorithms import ALIGN_CROP_ALIGNMENT, CROP_ONLY_ALIGNMENT, get_registration
from core.render_queue import FINISHED_STATUSES, RenderQueueItem, STATUS_CANCELLED, STATUS_COMPLETED, STATUS_FAILED, STATUS_QUEUED, STATUS_RUNNING
from ui.render_queue_manager import RenderQueueManager
from locales import trans
from ui import styles
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.context_help import register_help_target
from ui.ui_utils import style_message_box
from utils.design_tokens import FONT, RADIUS, SPACE, WEIGHT, palette, ui_font_sizes

_OPTION_FLAGS = (
    ("exposure_match", "chk_exposure_match"),
    ("base_correct", "chk_base_correct"),
    ("reverse_order", "chk_reverse_order"),
)


def _status_pill_spec(item: RenderQueueItem) -> tuple[str, str]:
    """Return (text, semantic_role) for a job's status pill."""
    if item.status == STATUS_RUNNING:
        text = (
            trans.t("render_queue_status_running_pct").format(pct=item.progress)
            if item.progress > 0 else trans.t("render_queue_status_running")
        )
        return text, "running"
    if item.status == STATUS_COMPLETED:
        return trans.t("render_queue_status_done").format(seconds=item.elapsed_seconds), "completed"
    if item.status == STATUS_FAILED:
        return trans.t("render_queue_status_failed"), "failed"
    if item.status == STATUS_CANCELLED:
        return trans.t("render_queue_status_cancelled"), "cancelled"
    if item.checking_source:
        return trans.t("render_queue_checking_sources"), "queued"
    if item.source_issue:
        return trans.t("render_queue_blocked"), "failed"
    return trans.t("render_queue_status_queued"), "queued"


def _item_subtitle(item: RenderQueueItem) -> str:
    """Secondary summary line showing alignment, options, result name, or error."""
    if item.status == STATUS_FAILED and item.error_message:
        return item.error_message
    if item.status == STATUS_QUEUED and item.source_issue:
        code, path = item.source_issue
        message = trans.t(f"render_queue_source_{code}")
        return f"{message}\n{path}" if path else message

    parts = []
    if item.status == STATUS_QUEUED and item.session_only:
        parts.append(trans.t("render_queue_session_only"))
    if item.align_method == CROP_ONLY_ALIGNMENT:
        align_label = trans.t("action_center_crop_stack")
    elif item.align_method == ALIGN_CROP_ALIGNMENT:
        align_label = trans.t("action_align_crop_stack")
    elif item.align_method and item.align_method != "none":
        try:
            align_label = trans.t(get_registration(item.align_method).label_key)
        except ValueError:
            align_label = str(item.align_method)
    else:
        align_label = trans.t("check_align_none")
    parts.append(trans.t("render_queue_align_prefix").format(align=align_label))

    opts = item.options or {}
    parts.extend(trans.t(key) for flag, key in _OPTION_FLAGS if opts.get(flag))
    if opts.get("sharpen_output"):
        strength = opts.get("sharpen_strength")
        label = trans.t("chk_sharpen_output")
        parts.append(f"{label} ({int(strength)}%)" if strength is not None else label)

    if item.status == STATUS_COMPLETED and item.result_name:
        parts.insert(0, item.result_name)
    return " · ".join(parts)


class _QueueItemCard(QFrame):
    """Single calm card row inside RenderQueueDialog."""

    def __init__(
        self,
        item: RenderQueueItem,
        *,
        can_move_up: bool,
        can_move_down: bool,
        on_move_up,
        on_move_down,
        on_cancel,
        on_remove,
        on_view_result,
        on_reconfirm,
        on_discard,
        source_check_active: bool,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.job_id = item.job_id
        self.setObjectName("queueCardRunning" if item.status == STATUS_RUNNING else "card")
        self.setProperty("controlId", f"queue_card_{item.job_id}")
        self.setFrameShape(QFrame.Shape.NoFrame)

        root = make_vbox(self, margins=(SPACE["lg"], SPACE["md"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])
        top_row = make_hbox(spacing=SPACE["sm"])

        self.title_label = QLabel(item.label or trans.t("render_queue_saved_job"), objectName="queueCardTitle", wordWrap=True)
        self.title_label.setTextFormat(Qt.TextFormat.PlainText)
        self.title_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        top_row.addWidget(self.title_label, 1)

        pill_text, pill_role = _status_pill_spec(item)
        self.status_pill = QLabel(pill_text, objectName=f"statusPill_{pill_role}")
        self.status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_pill.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        top_row.addWidget(self.status_pill, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(top_row)

        self.subtitle_label = QLabel(
            _item_subtitle(item),
            objectName="queueCardError" if item.status == STATUS_FAILED or item.source_issue else "queueCardSubtitle",
            wordWrap=True,
        )
        self.subtitle_label.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.subtitle_label)

        self.progress_bar: Optional[QProgressBar] = None
        self.stage_label: Optional[QLabel] = None
        if item.status == STATUS_RUNNING:
            progress_box = make_vbox(spacing=SPACE["xs"])
            self.progress_bar = QProgressBar(objectName="queueProgressBar", textVisible=False)
            self.progress_bar.setFixedHeight(6)
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(max(0, min(100, int(item.progress))))
            progress_box.addWidget(self.progress_bar)

            self.stage_label = QLabel(item.progress_text or "", objectName="queueStageCaption")
            if not item.progress_text:
                self.stage_label.hide()
            progress_box.addWidget(self.stage_label)
            root.addLayout(progress_box)

        actions_row = make_hbox(spacing=SPACE["xs"])
        actions_row.addStretch(1)

        def add_action(text, obj_name, callback, *, tip_key=None, enabled=True):
            tip = trans.t(tip_key) if tip_key else None
            btn = make_button(
                text, lambda _checked=False, cb=callback, jid=item.job_id: cb(jid),
                object_name=obj_name, tooltip=tip, enabled=enabled,
            )
            if tip:
                btn.setAccessibleName(tip)
            actions_row.addWidget(btn)
            return btn

        self.btn_up: Optional[QPushButton] = None
        self.btn_down: Optional[QPushButton] = None
        self.btn_cancel: Optional[QPushButton] = None
        self.btn_remove: Optional[QPushButton] = None
        self.btn_view: Optional[QPushButton] = None
        self.btn_reconfirm: Optional[QPushButton] = None

        if item.status == STATUS_QUEUED:
            self.btn_up = add_action("↑", "queueRowIconButton", on_move_up, tip_key="render_queue_move_up", enabled=can_move_up)
            self.btn_down = add_action("↓", "queueRowIconButton", on_move_down, tip_key="render_queue_move_down", enabled=can_move_down)
            if item.source_issue and item.source_issue[0] in ("missing", "changed", "unreadable"):
                self.btn_reconfirm = add_action(
                    trans.t("render_queue_reconfirm"), "secondaryButton", on_reconfirm, enabled=not source_check_active,
                )
            if item.source_issue:
                self.btn_remove = add_action(trans.t("render_queue_discard"), "queueRowDangerButton", on_discard)
            else:
                self.btn_cancel = add_action(trans.t("render_queue_cancel"), "secondaryButton", on_cancel)
        elif item.status == STATUS_RUNNING:
            self.btn_cancel = add_action(trans.t("render_queue_cancel"), "queueRowDangerButton", on_cancel)
        else:
            if item.status == STATUS_COMPLETED:
                self.btn_view = add_action(trans.t("render_queue_view_result"), "primaryButton", on_view_result)
            self.btn_remove = add_action(trans.t("render_queue_remove"), "secondaryButton", on_remove)

        root.addLayout(actions_row)

    def update_progress(self, percent: int, stage_text: str = "") -> None:
        pct = max(0, min(100, int(percent)))
        if self.progress_bar is not None:
            self.progress_bar.setValue(pct)
        self.status_pill.setText(
            trans.t("render_queue_status_running_pct").format(pct=pct)
            if pct > 0 else trans.t("render_queue_status_running")
        )
        if self.stage_label is not None:
            self.stage_label.setText(stage_text)
            self.stage_label.setVisible(bool(stage_text))


def _build_dialog_stylesheet(theme: str) -> str:
    p = palette(theme)
    f = ui_font_sizes(styles.CURRENT_FONT_SIZE)
    pill_specs = (
        ("queued", p["surfaceHover"], p["textMuted"], p["border"], WEIGHT["medium"]),
        ("running", p["accentSoft"], p["accentSoftText"], p["accent"], WEIGHT["semibold"]),
        ("completed", p["successSoft"], p["success"], p["success"], WEIGHT["semibold"]),
        ("failed", p["dangerSoft"], p["danger"], p["danger"], WEIGHT["semibold"]),
        ("cancelled", p["surfaceActive"], p["textMuted"], p["border"], WEIGHT["medium"]),
    )
    pill_rules = "\n".join(
        f"QLabel#statusPill_{role} {{ background-color: {bg}; color: {fg}; border: 1px solid {bd}; "
        f"border-radius: {RADIUS['md']}px; padding: 2px 10px; font-size: {f['caption'] + 1}pt; font-weight: {wt}; }}"
        for role, bg, fg, bd, wt in pill_specs
    )
    return f"""
    QDialog#renderQueueDialog {{ background-color: {p['bg']}; color: {p['text']}; }}
    QFrame#queueHeaderBar {{ background-color: {p['surface']}; border-bottom: 1px solid {p['border']}; }}
    QLabel#queueTitle {{ color: {p['text']}; font-size: {f['title']}pt; font-weight: {WEIGHT['semibold']}; background: transparent; }}
    QLabel#queueSummary, QLabel#queueCardSubtitle {{ color: {p['textMuted']}; font-size: {f['caption'] + 1}pt; background: transparent; }}
    QScrollArea#queueScroll {{ background-color: {p['bg']}; border: none; }}
    QWidget#queueListContainer {{ background-color: {p['bg']}; }}
    QFrame#queueCardRunning {{ background-color: {p['surface']}; border: 1.5px solid {p['accent']}; border-radius: {RADIUS['md']}px; }}
    QLabel#queueCardTitle {{ color: {p['text']}; font-size: {f['label']}pt; font-weight: {WEIGHT['semibold']}; background: transparent; }}
    QLabel#queueCardError {{ color: {p['danger']}; font-size: {f['caption'] + 1}pt; background: transparent; }}
    QLabel#queueStageCaption {{ color: {p['textMuted']}; font-size: {f['caption']}pt; background: transparent; }}
    {pill_rules}
    QProgressBar#queueProgressBar {{ background-color: {p['surfaceActive']}; border: none; border-radius: 3px; }}
    QProgressBar#queueProgressBar::chunk {{ background-color: {p['accent']}; border-radius: 3px; }}
    QPushButton#queueRowIconButton {{
        background-color: {p['surface']}; color: {p['text']}; border: 1px solid {p['controlBorder']};
        border-radius: {RADIUS['sm']}px; min-width: 28px; padding: 4px 6px; font-size: {f['caption'] + 1}pt;
    }}
    QPushButton#queueRowIconButton:hover {{ background-color: {p['surfaceHover']}; }}
    QPushButton#queueRowIconButton:disabled {{
        background-color: {p['controlDisabled']}; color: {p['textFaint']}; border-color: {p['border']};
    }}
    QPushButton#queueRowDangerButton {{
        background-color: {p['dangerSoft']}; color: {p['danger']}; border: 1px solid {p['danger']};
        border-radius: {RADIUS['sm']}px; padding: 4px 10px; font-size: {f['caption'] + 1}pt; font-weight: {WEIGHT['medium']};
    }}
    QPushButton#queueRowDangerButton:hover {{ background-color: {p['danger']}; color: {p['textOnAccent']}; }}
    QFrame#queueEmptyCard {{ background-color: {p['surface']}; border: 1px dashed {p['borderStrong']}; border-radius: {RADIUS['md']}px; }}
    QLabel#queueEmptyTitle {{ color: {p['text']}; font-size: {f['subtitle']}pt; font-weight: {WEIGHT['semibold']}; background: transparent; }}
    QLabel#queueEmptyHint {{ color: {p['textMuted']}; font-size: {f['body'] - 1}pt; background: transparent; }}
    """


class RenderQueueDialog(QDialog):
    """Non-modal dialog listing queued, running, completed, and failed jobs."""

    enqueue_current_requested = pyqtSignal()
    view_result_requested = pyqtSignal(str)

    def __init__(
        self,
        queue: RenderQueueManager,
        parent: Optional[QWidget] = None,
        *,
        theme: Optional[str] = None,
        store=None,
    ):
        super().__init__(parent)
        self.setModal(False)
        self.setObjectName("renderQueueDialog")
        self.setProperty("controlId", "render_queue_dialog")
        self.setMinimumSize(520, 260)
        self.resize(540, 270)

        self._queue = queue
        self._store = store
        self._cards: dict[str, _QueueItemCard] = {}
        self._theme = self._resolve_theme(theme)

        root = make_vbox(self, margins=0, spacing=0)
        header = QFrame(objectName="queueHeaderBar")
        header_layout = make_vbox(header, margins=(SPACE["lg"], SPACE["md"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])

        title_row = make_hbox(spacing=SPACE["sm"])
        self.lbl_title = QLabel(objectName="queueTitle", wordWrap=True)
        self.lbl_summary = QLabel(objectName="queueSummary", wordWrap=True)
        title_row.addWidget(self.lbl_title)
        title_row.addStretch(1)
        title_row.addWidget(self.lbl_summary)
        header_layout.addLayout(title_row)

        toolbar = make_hbox(spacing=SPACE["sm"])
        self.btn_enqueue_current = make_button(
            "", self._on_enqueue_current, object_name="primaryButton", control_id="btn_queue_enqueue_current",
        )
        self.btn_pause_resume = make_button(
            "", self._on_toggle_pause, object_name="secondaryButton", control_id="btn_queue_pause_resume",
        )
        self.btn_clear_finished = make_button(
            "", self._on_clear_finished, object_name="secondaryButton", control_id="btn_queue_clear_finished",
        )
        toolbar.addWidget(self.btn_enqueue_current)
        toolbar.addWidget(self.btn_pause_resume)
        toolbar.addStretch(1)
        toolbar.addWidget(self.btn_clear_finished)
        header_layout.addLayout(toolbar)
        root.addWidget(header)

        self.scroll_area = QScrollArea(objectName="queueScroll", widgetResizable=True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._list_container = QWidget(objectName="queueListContainer")
        self._list_layout = make_vbox(self._list_container, margins=SPACE["lg"], spacing=SPACE["sm"])
        self._list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll_area.setWidget(self._list_container)
        root.addWidget(self.scroll_area, 1)

        self._queue.queue_changed.connect(self.refresh)
        self._queue.job_progress.connect(self._on_job_progress)

        self.apply_theme(self._theme)
        self.retranslate()
        register_help_target(self, "render_queue")

    def _resolve_theme(self, explicit: Optional[str]) -> str:
        return explicit if explicit else styles.widget_theme(self)

    def apply_theme(self, theme: Optional[str] = None) -> None:
        self._theme = self._resolve_theme(theme)
        self.setStyleSheet(_build_dialog_stylesheet(self._theme))
        title_height = self.lbl_title.fontMetrics().height() if styles.CURRENT_FONT_SIZE > FONT["body"] else 0
        self.lbl_title.setMinimumHeight(title_height)

    def retranslate(self) -> None:
        self.setWindowTitle(trans.t("render_queue_title"))
        self.lbl_title.setText(trans.t("render_queue_title"))
        self.btn_enqueue_current.setText(trans.t("render_queue_enqueue_current"))
        self.btn_clear_finished.setText(trans.t("render_queue_clear_finished"))
        self.refresh()

    def refresh(self) -> None:
        """Rebuild job cards and toolbar state from the queue model."""
        items = self._queue.items()
        paused = self._queue.is_paused()
        self.btn_pause_resume.setText(trans.t("render_queue_resume" if paused else "render_queue_pause"))
        self.btn_pause_resume.setEnabled(not self._queue.restoring and (not paused or self._queue.can_resume()))
        self.btn_pause_resume.setToolTip(
            trans.t("render_queue_blocked_resume") if paused and not self._queue.can_resume() else ""
        )
        self.btn_enqueue_current.setEnabled(not (self._store and self._store.blocked_storage))
        self.btn_clear_finished.setEnabled(any(it.status in FINISHED_STATUSES for it in items))

        if self._queue.restoring:
            summary = trans.t("render_queue_restoring")
        elif self._store is not None and self._store.write_error:
            summary = trans.t("render_queue_save_error")
        elif not items:
            summary = trans.t("render_queue_summary_idle")
        else:
            summary = trans.t("render_queue_summary_counts").format(
                running=sum(it.status == STATUS_RUNNING for it in items),
                queued=sum(it.status == STATUS_QUEUED for it in items),
                done=sum(it.status == STATUS_COMPLETED for it in items),
            )
            if paused:
                summary = f"{trans.t('render_queue_summary_paused')} · {summary}"
        self.lbl_summary.setText(summary)

        self._cards.clear()
        while self._list_layout.count():
            widget = self._list_layout.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        if not items:
            empty = QFrame(objectName="queueEmptyCard")
            empty_layout = make_vbox(empty, margins=SPACE["xl"], spacing=SPACE["xs"])
            title = QLabel(trans.t("render_queue_empty_title"), objectName="queueEmptyTitle")
            title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hint = QLabel(trans.t("render_queue_empty_hint"), objectName="queueEmptyHint", wordWrap=True)
            hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_layout.addWidget(title)
            empty_layout.addWidget(hint)
            self._list_layout.addStretch(1)
            self._list_layout.addWidget(empty)
            self._list_layout.addStretch(1)
            self._fit_window_to_items(0)
            return

        queued_ids = [it.job_id for it in items if it.status == STATUS_QUEUED]
        first_queued, last_queued = (queued_ids[0], queued_ids[-1]) if queued_ids else (None, None)
        source_check_active = any(item.checking_source for item in items)

        for item in items:
            card = _QueueItemCard(
                item,
                can_move_up=item.status == STATUS_QUEUED and item.job_id != first_queued,
                can_move_down=item.status == STATUS_QUEUED and item.job_id != last_queued,
                on_move_up=lambda jid: self._queue.move_job(jid, -1),
                on_move_down=lambda jid: self._queue.move_job(jid, 1),
                on_cancel=self._queue.cancel_job,
                on_remove=self._queue.remove_job,
                on_view_result=self._on_view_result,
                on_reconfirm=self._on_reconfirm,
                on_discard=self._on_discard,
                source_check_active=source_check_active,
                parent=self._list_container,
            )
            self._cards[item.job_id] = card
            self._list_layout.addWidget(card)

        self._list_layout.addStretch(1)
        self._fit_window_to_items(len(items))

    def _fit_window_to_items(self, count: int) -> None:
        """Keep empty queue compact and grow smoothly when jobs are present."""
        if count <= 0:
            self._list_container.ensurePolished()
            if self._list_container.layout() is not None:
                self._list_container.layout().activate()
            if self.layout() is not None:
                self.layout().activate()
            hint = self.sizeHint()
            if not self.isVisible():
                self.resize(
                    max(self.minimumWidth(), min(560, hint.width())),
                    max(self.minimumHeight(), min(300, hint.height() + 12)),
                )
            return
        target_w = max(self.width(), 640)
        target_h = min(520, max(360, 150 + count * 125))
        if self.height() < target_h or self.width() < target_w:
            self.resize(target_w, max(self.height(), target_h))

    def _on_job_progress(self, job_id: str, percent: int, stage_text: str) -> None:
        card = self._cards.get(job_id)
        if card is not None:
            card.update_progress(percent, stage_text)

    def _on_enqueue_current(self) -> None:
        parent = self.parentWidget()
        enqueue_fn = getattr(parent, "enqueue_render_job", None)
        if callable(enqueue_fn):
            enqueue_fn()
        self.enqueue_current_requested.emit()

    def _on_toggle_pause(self) -> None:
        if self._queue.is_paused():
            self._queue.resume()
        else:
            self._queue.pause()

    def _confirm_job_action(self, job_id, key, button_key, role):
        item = self._queue.get_job(job_id)
        if item is None:
            return False
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(trans.t("render_queue_title"))
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(trans.t(key))
        box.setInformativeText(item.label)
        proceed = box.addButton(trans.t(button_key), role)
        cancel = box.addButton(trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        style_message_box(box)
        box.exec()
        return box.clickedButton() is proceed

    def _on_reconfirm(self, job_id):
        if self._store is not None and self._confirm_job_action(
            job_id, "render_queue_confirm_sources", "render_queue_reconfirm", QMessageBox.ButtonRole.AcceptRole
        ):
            self._store.reconfirm(job_id)

    def _on_discard(self, job_id):
        if self._confirm_job_action(
            job_id, "render_queue_confirm_discard", "render_queue_discard", QMessageBox.ButtonRole.DestructiveRole
        ):
            self._queue.remove_job(job_id)

    def _on_clear_finished(self) -> None:
        self._queue.clear_finished()

    def _on_view_result(self, job_id: str) -> None:
        self.view_result_requested.emit(job_id)

    def card_for(self, job_id: str) -> Optional[_QueueItemCard]:
        """Return the card widget for a job id (used by tests & callers)."""
        return self._cards.get(job_id)
