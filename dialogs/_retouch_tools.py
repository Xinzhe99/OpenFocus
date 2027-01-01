"""Tool selection, brush/offset/clone controls, F9 frame locator, strokes, and undo/redo mixin for RetouchDialog."""
from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QEasingCurve, QPropertyAnimation, Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import QAbstractItemView, QMessageBox

from dialogs._retouch_widgets import _set_blocked_value
from locales import trans
from ui.styles import tokens


class _RetouchToolsMixin:
    """Brush/tool state, local offset & clone origin, F9 locator, stroke lifecycle, and undo/redo."""

    @staticmethod
    def _bgr_to_rgb_tuple(bgr) -> tuple[int, int, int]:
        if len(bgr) >= 3:
            return (int(round(bgr[2])), int(round(bgr[1])), int(round(bgr[0])))
        v = int(round(bgr[0])) if bgr else 0
        return (v, v, v)

    def _update_tolerance_swatch(self) -> None:
        swatch = getattr(self, "color_tolerance_swatch", None)
        if swatch is None or self.doc is None:
            return
        if not (self.doc.tool == "source" and self.doc.color_tolerance > 0):
            swatch.set_swatch(None, locked=False, active=False)
            swatch.setToolTip(trans.t("retouch_color_swatch_empty"))
            return
        if self.doc.stroke_active and self.doc._stroke is not None and "tolerance_ref" in self.doc._stroke:
            rgb = self._bgr_to_rgb_tuple(self.doc._stroke["tolerance_ref"])
            self._last_tolerance_rgb = rgb
            swatch.set_swatch(rgb, locked=True, active=True)
            swatch.setToolTip(trans.t("retouch_color_swatch_active").format(r=rgb[0], g=rgb[1], b=rgb[2]))
            return
        if self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()):
            rgb = self._bgr_to_rgb_tuple(self.doc._sample_color_255(self.cursor_pos.x(), self.cursor_pos.y()))
            self._last_tolerance_rgb = rgb
        else:
            rgb = self._last_tolerance_rgb
        swatch.set_swatch(rgb, locked=False, active=True)
        swatch.setToolTip(
            trans.t("retouch_color_swatch_preview").format(r=rgb[0], g=rgb[1], b=rgb[2])
            if rgb is not None else trans.t("retouch_color_swatch_empty"))

    def image_contains(self, x: float, y: float) -> bool:
        return 0 <= x < self.doc.width and 0 <= y < self.doc.height

    def source_frame_contains(self, x: float, y: float) -> bool:
        return self.doc.active_frame.contains(x, y)

    def _has_current_source(self):
        published = self._source_published
        return (self._source_ready and not self._source_loading and published is not None
                and published[0] == self.doc.frame_index and published[1] == self._source_request
                and published[2] == self.doc.active_frame.frame_id)

    def live_clone_source_point(self):
        if self.doc is None or self.doc.tool != "clone" or self.doc.clone_origin is None:
            return None
        if (self.doc.stroke_active and self.doc._stroke is not None
                and self.doc._stroke.get("clone_mode") == "area"
                and self.cursor_pos is not None):
            origin, start = self.doc._stroke["clone_origin"], self.doc._stroke["points"][0]
            return (self.cursor_pos.x() + (origin[0] - start[0]),
                    self.cursor_pos.y() + (origin[1] - start[1]))
        return self.doc.clone_origin

    def cursor_source_valid(self) -> bool:
        if self.cursor_pos is None:
            return True
        x, y = self.cursor_pos.x(), self.cursor_pos.y()
        if not self.image_contains(x, y):
            return False
        if self.doc.tool == "clone":
            return self.doc.clone_origin is not None
        if self.doc.tool != 'source':
            return True
        if not self._has_current_source():
            return False
        frame, mask = self.doc.active_frame, self._source_published[3]
        sx, sy = x - self.doc.source_offset_x, y - self.doc.source_offset_y
        if not frame.contains(sx, sy):
            return False
        lx, ly = frame.local_point(sx, sy)
        if frame.coverage is not None:
            return frame.coverage.valid_at(int(lx), int(ly))
        if mask is None:
            return True
        mh, mw = mask.shape[:2]
        if (mh, mw) != (frame.height, frame.width):
            return bool(mask[min(mh - 1, max(0, int(ly * mh / max(1, frame.height)))),
                             min(mw - 1, max(0, int(lx * mw / max(1, frame.width))))])
        return bool(mask[int(ly), int(lx)])

    def _set_tool(self, tool: str) -> None:
        self._cancel_waiting_stroke()
        before = self.doc.tool
        if self.doc.stroke_active or not self.doc.set_tool(tool):
            self._sync_tool_buttons()
            return
        self._swap_hardness(before, tool)
        if tool != "clone" and self._picking_clone_origin:
            self._picking_clone_origin = False
            self.btn_pick_clone.blockSignals(True)
            self.btn_pick_clone.setChecked(False)
            self.btn_pick_clone.blockSignals(False)
        self._sync_tool_buttons()
        self._update_tolerance_swatch()
        self._update_status()
        self._update_canvases()
        self._update_controls()

    def _sync_tool_buttons(self) -> None:
        self._syncing_tools = True
        for btn, name in ((self.rb_source, "source"), (self.rb_detail, "detail"),
                          (self.rb_restore, "restore"), (self.rb_exposure, "exposure"), (self.rb_clone, "clone")):
            btn.setChecked(self.doc.tool == name)
        self.rb_clone_area.setChecked(self.doc.clone_mode == "area")
        self.rb_clone_pattern.setChecked(self.doc.clone_mode == "pattern")
        if hasattr(self, "lbl_active_tool"):
            self.lbl_active_tool.setText(trans.t(f"retouch_tool_{self.doc.tool}"))
        self._syncing_tools = False

    def _on_color_tolerance_changed(self, value: int) -> None:
        if not self.doc.stroke_active:
            self.doc.set_color_tolerance(value)
            self._update_brush_labels()
            self._update_tolerance_swatch()

    def _on_brightness_changed(self, value: int) -> None:
        if not self.doc.stroke_active:
            self.doc.set_brush_brightness(value)
            self._update_brush_labels()

    def _sync_offset_spins(self, dx: int, dy: int) -> None:
        _set_blocked_value(self.spin_offset_x, dx)
        _set_blocked_value(self.spin_offset_y, dy)

    def _on_source_offset_changed(self, _value: int = 0) -> None:
        if not self.doc.stroke_active:
            self.doc.set_source_offset(self.spin_offset_x.value(), self.spin_offset_y.value())
            self._update_views()
            self._update_controls()

    def _nudge_source_offset(self, dx: int, dy: int) -> None:
        if self.doc.stroke_active or self.doc.tool != "source":
            return
        lim = self.doc.MAX_SOURCE_OFFSET
        nx = max(-lim, min(lim, self.doc.source_offset_x + dx))
        ny = max(-lim, min(lim, self.doc.source_offset_y + dy))
        self._sync_offset_spins(nx, ny)
        self.doc.set_source_offset(nx, ny)
        self._set_notice(trans.t("retouch_offset_status").format(x=nx, y=ny))
        self._update_canvases()
        self._update_controls()

    def _reset_source_offset(self) -> None:
        if not self.doc.stroke_active:
            self._sync_offset_spins(0, 0)
            self.doc.reset_source_offset()
            self._update_views()
            self._update_controls()

    def _auto_align_patch(self) -> None:
        if self._action_blocked() or self.doc.tool != "source" or not self._has_current_source():
            return
        cx, cy = ((self.cursor_pos.x(), self.cursor_pos.y())
                  if (self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()))
                  else (self.view.center.x(), self.view.center.y()))
        dx, dy, _resp = self.doc.auto_align_patch(
            min(self.doc.width - 1, max(0.0, cx)), min(self.doc.height - 1, max(0.0, cy)),
            window_size=max(64, min(256, self.doc.diameter * 2)))
        self._sync_offset_spins(dx, dy)
        self._set_notice(trans.t("retouch_offset_aligned").format(x=dx, y=dy))
        self._update_canvases()
        self._update_controls()

    def _set_clone_mode(self, mode: str) -> None:
        if self.doc.stroke_active or not self.doc.set_clone_mode(mode):
            self._sync_tool_buttons()
        else:
            self.result_canvas.update()

    def _toggle_pick_clone(self, checked: bool) -> None:
        self._picking_clone_origin = bool(checked)
        if checked:
            self._set_notice(trans.t("retouch_clone_pick_hint"))

    def _pick_clone_origin(self, x: float, y: float) -> bool:
        if self.doc.stroke_active or not self.doc.set_clone_origin(x, y):
            return False
        self._picking_clone_origin = False
        self.btn_pick_clone.blockSignals(True)
        self.btn_pick_clone.setChecked(False)
        self.btn_pick_clone.blockSignals(False)
        msg = trans.t("retouch_clone_origin_set").format(x=int(round(x)), y=int(round(y)))
        self.lbl_clone_origin.setText(msg)
        self._set_notice(msg)
        self.result_canvas.update()
        self._update_status()
        return True

    def _smooth_scroll_frame_list(self, idx: int) -> None:
        item = self.frame_list.item(idx)
        if item is None:
            return
        hbar = self.frame_list.horizontalScrollBar()
        if hbar is None or hbar.maximum() <= hbar.minimum():
            self.frame_list.scrollToItem(item, QAbstractItemView.ScrollHint.PositionAtCenter)
            return
        target = max(hbar.minimum(), min(hbar.maximum(), int(
            hbar.value() + self.frame_list.visualItemRect(item).center().x()
            - max(1, self.frame_list.viewport().width()) // 2)))
        if target == hbar.value():
            return
        if self._f9_scroll_anim is not None:
            self._f9_scroll_anim.stop()
        anim = QPropertyAnimation(hbar, b"value", self, duration=180,
                                  startValue=hbar.value(), endValue=target,
                                  easingCurve=QEasingCurve.Type.OutCubic)
        self._f9_scroll_anim = anim
        anim.start()

    def _flash_f9_frame_highlight(self, idx: int) -> None:
        self._clear_f9_frame_highlight()
        item = self.frame_list.item(idx)
        if item is None:
            return
        accent = QColor(tokens()["accent"])
        accent.setAlpha(68)
        item.setBackground(QBrush(accent))
        self._f9_flash_row = idx
        if self._f9_flash_timer is not None:
            self._f9_flash_timer.start(1350)

    def _clear_f9_frame_highlight(self) -> None:
        if self._f9_flash_row is not None:
            item = self.frame_list.item(self._f9_flash_row)
            if item is not None:
                item.setBackground(QBrush())
            self._f9_flash_row = None

    def _locate_contributing_frame(self) -> Optional[int]:
        if self._action_blocked() or self.doc.frame_count <= 0:
            return None
        prev_focus = self.focusWidget()
        if self.cursor_pos is not None and self.image_contains(self.cursor_pos.x(), self.cursor_pos.y()):
            x, y = self.cursor_pos.x(), self.cursor_pos.y()
        else:
            x = min(self.doc.width - 1, max(0.0, self.view.center.x()))
            y = min(self.doc.height - 1, max(0.0, self.view.center.y()))
        idx = self.doc.locate_contributing_frame(x, y)
        if idx is None:
            self._set_notice(trans.t("retouch_locate_frame_unavailable"))
            return None
        self._select_frame(idx)
        self._smooth_scroll_frame_list(idx)
        self._flash_f9_frame_highlight(idx)
        if prev_focus in (self.result_canvas, self.source_canvas) and self.focusWidget() is not prev_focus:
            prev_focus.setFocus(Qt.FocusReason.OtherFocusReason)
        self.result_canvas.flash_hud(trans.t("retouch_f9_hud_pill").format(i=idx + 1, n=self.doc.frame_count))
        self._set_notice(trans.t("retouch_located_frame").format(i=idx + 1, n=self.doc.frame_count))
        return idx

    @property
    def _stroke_busy(self) -> bool:
        """Whether a stroke is painted, or waits for its detail and is painted then."""
        return self.doc.stroke_active or self._waiting_stroke is not None

    def _on_brush_changed(self, _value=None) -> None:
        if not self._stroke_busy:
            self.doc.set_brush(self.num_diameter.value(),
                               self.num_hardness.value() / 100.0,
                               self.num_opacity.value() / 100.0)
            self._update_brush_labels()
            self._update_canvases()

    def _update_brush_labels(self) -> None:
        self.num_hardness.set_label(trans.t("retouch_hardness").format(self.num_hardness.value()))
        self.num_opacity.set_label(trans.t("retouch_opacity").format(self.num_opacity.value()))
        tol = self.num_color_tolerance.value()
        self.num_color_tolerance.set_label(
            trans.t("retouch_color_tolerance_off") if tol == 0
            else trans.t("retouch_color_tolerance_val").format(tol))
        br = self.num_brightness.value()
        self.num_detail_strength.set_label(
            trans.t("retouch_detail_strength").format(self.num_detail_strength.value()))
        self.num_brightness.set_label(trans.t("retouch_brightness_val").format(f"{'+' if br > 0 else ''}{br}"))

    def _bump_diameter(self, factor: float) -> None:
        """Resize the brush from a shortcut (`_NumberRow.setValue` is silent)."""
        if self._stroke_busy:
            return
        value = self.num_diameter.value()
        new = int(round(value * factor))
        if factor > 1.0 and new <= value:
            new = value + 1
        elif factor < 1.0 and new >= value:
            new = value - 1
        new = max(1, min(2048, new))
        if new != value:
            self.num_diameter.setValue(new)
            self._on_brush_changed()

    def _action_blocked(self, *, allow_stroke: bool = False) -> bool:
        """True while a modal child, preview hold, or active stroke blocks edits."""
        return (self.preview_mode is not None or self._edit_dialog is not None
                or self._checkpoint_dialog is not None or (not allow_stroke and self._stroke_busy))

    def _painting_blocked(self) -> bool:
        return self._applying or self._confirm_box is not None or self._action_blocked()

    def begin_stroke(self, x: float, y: float) -> bool:
        if self._painting_blocked() or (self.doc.tool == 'source' and not self._has_current_source()):
            return False
        if self.doc.tool == 'source' and not self.doc.photo_gains.known(self.doc.frame_index):
            # The window would wait for the measurement, so the stroke has to. A failed one starts again here.
            if self._gain_worker is None:
                self._measure_photo_gain(self.doc.frame_index)
                self._update_status()
            return False
        return self._wait_for_detail(x, y) if self.doc.tool == "detail" else self._start_stroke(x, y)

    def _start_stroke(self, x: float, y: float) -> bool:
        if not self.doc.source_valid_at(x, y):
            self._set_notice(trans.t("retouch_clone_pick_required" if (
                self.doc.tool == "clone" and self.doc.clone_origin is None) else "retouch_source_unavailable"))
            return False
        try:
            started = self.doc.begin_stroke(x, y)
        except (MemoryError, OSError, RuntimeError, ValueError) as exc:     # a photo that cannot be read
            self._stroke_failed(exc)
            return False
        if not started:
            if self.doc.last_status == "record_limit":
                self._show_record_limit()
            return False
        self._set_stroke_ui(True)
        self._update_tolerance_swatch()
        if self.doc.stroke_start_rect is not None:
            self._patch_result(self.doc.stroke_start_rect)
        self._update_dirty_ui()
        return True

    def stroke_to(self, x: float, y: float) -> None:
        if (waiting := self._waiting_stroke) is not None:
            if not waiting.released:
                waiting.points.append((x, y))
            return
        if not self.doc.stroke_active or self._wait_for_next_part(x, y):
            return
        failed_before = self.doc._stroke_failure is not None
        try:
            dirty = self.doc.stroke_to(x, y)
        except (MemoryError, OSError) as exc:
            self._stroke_failed(exc)
            return
        if not failed_before and self.doc._stroke_failure is not None:
            self._refresh_result_display()
        elif dirty is not None:
            self._patch_result(dirty)

    def _reset_after_stroke(self, *, refresh: bool = True) -> None:
        self._set_stroke_ui(False)
        self._update_tolerance_swatch()
        if refresh:
            self._refresh_result_display()
        self._update_dirty_ui()
        self._update_controls()

    def end_stroke(self) -> None:
        if self._waiting_stroke is not None:
            self._waiting_stroke.released = True
            return
        if not self.doc.stroke_active:
            return
        try:
            status = self.doc.end_stroke()
        except (MemoryError, OSError) as exc:
            self._stroke_failed(exc)
            return
        self._reset_after_stroke(refresh=status in ("oversize", "record_limit"))
        if status == "oversize":
            self._set_notice(trans.t("retouch_stroke_too_large"))
            QMessageBox.warning(self, trans.t("msg_warning"), trans.t("retouch_stroke_too_large"))
        elif status == "record_limit":
            self._show_record_limit()
        elif status == "empty" and self.doc.tool == "detail":
            if self.doc.detail_step:
                self._say_no_detail()
            else:
                self._set_notice(trans.t("retouch_detail_empty"))

    def _stroke_failed(self, error):
        try:
            if self.doc.stroke_active:
                self.doc.cancel_stroke()
        finally:
            self.source_canvas._drawing = self.result_canvas._drawing = False
            self._reset_after_stroke(refresh=True)
        QMessageBox.critical(self, trans.t('msg_error'), str(error))

    def _cancel_stroke(self) -> None:
        if not self._cancel_waiting_stroke(keep_painted=False) and self.doc.stroke_active:
            self.doc.cancel_stroke()
            self._reset_after_stroke(refresh=True)

    def _set_stroke_ui(self, active: bool) -> None:
        for widget in self._stroke_lock_widgets:
            widget.setEnabled(not active)
        if not active:
            self._update_controls()

    def _patch_dirty(self, rect, *, force_full: bool = False) -> None:
        """Refresh only the tiles a history step changed."""
        if not force_full and isinstance(rect, tuple) and rect != (0, 0, self.doc.width, self.doc.height):
            self._patch_result(rect)
            self._update_status()
        else:
            self._refresh_result_display()

    def _undo(self) -> None:
        self._step_history(self.doc.undo)

    def _redo(self) -> None:
        self._step_history(self.doc.redo)

    def _step_history(self, step) -> None:
        if self._action_blocked(allow_stroke=True) or self._cancel_waiting_stroke(keep_painted=False):
            return
        was_stroke, before_fill = self.doc.stroke_active, self.doc.background_fill
        rect = step(return_rect=True)
        if was_stroke or rect:
            fill_changed = self.chk_missing.isChecked() and self.doc.background_fill is not before_fill
            self._patch_dirty(rect, force_full=was_stroke or fill_changed)
        if was_stroke:
            self.result_canvas._drawing = False
            self._set_stroke_ui(False)
        self._update_dirty_ui()
        self._update_controls()
