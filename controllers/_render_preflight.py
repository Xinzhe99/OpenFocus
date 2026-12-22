"""Storage, memory, and CPU-AI preflight mixin for RenderManager."""
from __future__ import annotations

from copy import deepcopy
from typing import Optional

from PyQt6.QtWidgets import QMessageBox

from controllers._manager_common import exec_message_box
from controllers._render_helpers import (
    _StorageCancellation,
    _StorageProbe,
    _brightness_option,
    _rm_attr,
)
from core.algorithms import get_fusion
from locales import trans
from ui.ui_utils import show_warning_box
from utils.logging_setup import get_logger

logger = get_logger(__name__)


class _RenderPreflightMixin:
    """Async scratch-storage probing, memory admission estimates, and CPU-AI confirmations."""

    def _storage_request_identity(self):
        window = self.window
        frames, names, included = window.effective_stack()
        method = window.current_fusion_method()
        from core import frame_storage

        return (
            id(window.raw_images), getattr(window, "source_revision", 0),
            tuple(id(f) for f in frames), tuple(names), tuple(included),
            tuple(getattr(window, "image_source_paths", ()) or ()), method, window.current_alignment_method(),
            (getattr(window, "is_stack_crop_selected", None) or getattr(window, "is_crop_only_selected", lambda: False))(), deepcopy(self._processing_parameters(method)),
            tuple(getattr(window, n, None) for n in (
                "thread_count", "resource_preference", "current_scale_factor", "align_cache_enabled",
                "collect_alignment_report", "roi_mode_active", "alignment_roi", "current_folder_path",
                "tile_enabled", "profile_performance",
            )),
            frame_storage._storage_directory, self._compare_token,
        )

    def _begin_storage_preflight(self, frames, force_algorithm, interactive, confirmed, roi_choice, cpu_confirmed):
        request = {
            "identity": self._storage_request_identity(), "completion": None,
            "force_algorithm": force_algorithm, "interactive": interactive, "confirmed": confirmed,
            "cpu_confirmed": cpu_confirmed, "roi_choice": deepcopy(roi_choice),
            "previous_state": self.last_state, "previous_error": self.last_error,
        }
        estimate = self._storage_estimate(frames)
        probe_cls = _rm_attr("_StorageProbe", _StorageProbe)
        probe = probe_cls(self.window, lambda result: self._finish_storage_preflight(request, result))
        self._pending_storage = request
        self.last_storage_assessment = None
        self.last_state = "running"
        self.last_error = None
        self.refresh_action_labels()
        try:
            probe.start(estimate)
        except Exception:
            self._pending_storage = None
            probe.deleteLater()
            self._hide_progress_bar()
            self.refresh_action_labels()
            raise

    def set_storage_completion(self, completion):
        request = self._pending_storage
        if request is None:
            raise RuntimeError("Storage preflight is no longer pending")
        request["completion"] = completion
        return _StorageCancellation(self, request)

    def cancel_storage_preflight(self, request=None):
        pending = self._pending_storage
        if pending is None or (request is not None and request is not pending):
            return False
        self._pending_storage = None
        self._finish_prelaunch("cancelled")
        if pending["completion"] is not None:
            pending["completion"]("cancelled")
        self._notify_queue_idle()
        return True

    def cancel_pending_start(self):
        queued = self._render_after_load is not None
        self._clear_compare_state()
        if getattr(self, "_substack_mode", False):
            self.cancel_substack_render()
        self._render_after_load = None
        self.cancel_storage_preflight()
        if queued:
            self._finish_prelaunch("cancelled")
        self._notify_queue_idle()

    def _finish_storage_preflight(self, request, assessment):
        if self._pending_storage is not request:
            return
        self._pending_storage = None
        try:
            stale = (
                getattr(self.window, "_shutting_down", False)
                or self._storage_request_identity() != request["identity"]
                or getattr(getattr(self.window, "source_manager", None), "_load_worker", None) is not None
            )
            if stale:
                self._finish_prelaunch("discarded")
                self.window.statusBar().showMessage(trans.t("msg_render_stack_changed"), 8000)
                status = "stack_changed"
            else:
                status = self.start_render(
                    request["force_algorithm"], interactive=request["interactive"], confirmed=request["confirmed"],
                    roi_choice=request["roi_choice"], _storage_assessment=assessment, _cpu_confirmed=request["cpu_confirmed"],
                )
                if status != "started":
                    if status in ("confirm_storage", "insufficient_storage"):
                        self.last_state, self.last_error = request["previous_state"], request["previous_error"]
                        self._hide_progress_bar()
                        self.refresh_action_labels()
                    else:
                        self._finish_prelaunch("cancelled" if status == "cancelled" else None)
        except Exception as exc:
            self._finish_prelaunch("error", error=str(exc))
            status = "error"
        if request["completion"] is not None:
            request["completion"](status)
        if status != "started":
            self._notify_queue_idle()

    def _ai_confirmation_needed(self, force_algorithm: str | None = None) -> bool:
        if force_algorithm is not None:
            return False
        window = self.window
        try:
            algorithm = window.current_fusion_method()
        except Exception:
            logger.debug("fusion method unavailable for AI confirmation", exc_info=True)
            return False
        if algorithm == "none" or not get_fusion(algorithm).neural or not getattr(window, "use_gpu", True):
            return False
        from core.multi_focus_fusion import neural_device_kind
        from utils.settings_store import AI_CPU_WARNING_DISMISSED_KEY, get_settings

        ai_available = _rm_attr("is_ai_fusion_available")
        return not get_settings().value(AI_CPU_WARNING_DISMISSED_KEY, False, type=bool) and ai_available() and neural_device_kind() in (None, "N/A")

    def _confirm_cpu_ai_render(self, force_algorithm: str | None = None) -> bool:
        if not self._ai_confirmation_needed(force_algorithm):
            return True
        from utils.settings_store import AI_CPU_WARNING_DISMISSED_KEY, get_settings

        choice, checked = _rm_attr("exec_message_box", exec_message_box)(
            self.window, QMessageBox.Icon.Information, trans.t("ai_cpu_warning_title"),
            trans.t("ai_cpu_warning_text").format(method=get_fusion(self.window.current_fusion_method()).display_name),
            (("start", trans.t("btn_render"), QMessageBox.ButtonRole.AcceptRole, None),
             ("cancel", trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole, None)),
            default_key="start", checkbox_text=trans.t("ai_cpu_warning_dont_show"),
        )
        if checked:
            settings = get_settings()
            settings.setValue(AI_CPU_WARNING_DISMISSED_KEY, True)
            settings.sync()
        return choice == "start"

    def _storage_preflight(self, force_algorithm: str | None, frames) -> Optional[dict]:
        if force_algorithm is not None or getattr(self.window, "roi_mode_active", False):
            return None
        try:
            from core.frame_storage import assess_scratch

            return assess_scratch(*self._storage_estimate(frames))
        except Exception:
            logger.info("storage preflight unavailable", exc_info=True)
            return None

    def _storage_estimate(self, frames):
        from core.storage_preflight import render_storage_estimate

        window, fusion = self.window, self.window.current_fusion_method()
        return render_storage_estimate(
            frames, algorithm=None if fusion == "none" else fusion, alignment=window.current_alignment_method(),
            need_fusion=fusion != "none", exposure_match=_brightness_option(window, "exposure_match", fusion),
            transfer_request=True,
            cleanup=bool(getattr(window, "defect_mask_path", "") or getattr(window, "sensor_denoise", False) or getattr(window, "auto_defect_repair", False)),
        )

    def _storage_message(self, assessment: dict) -> str:
        from core.frame_storage import readable_bytes

        neutral = assessment["directory"] is None
        text = trans.t("storage_low_text").format(
            path=assessment["directory"] or "—",
            free="—" if neutral else readable_bytes(assessment["free_bytes"]),
            available=trans.t("storage_available_upper_bound").format(size=readable_bytes(assessment["available_bytes"])) if neutral else readable_bytes(assessment["available_bytes"]),
            required=readable_bytes(assessment["required_bytes"]),
        )
        if assessment["status"] == "critical":
            text += "\n\n" + trans.t("storage_low_critical").format(minimum=readable_bytes(assessment["minimum_bytes"]))
        return text

    def _confirm_storage(self, assessment: dict, frames) -> Optional[dict]:
        from core.frame_storage import assess_scratch, validate_storage_directory
        from ui.file_dialogs import FileDialog

        window, chosen = self.window, None
        while True:
            buttons = [("choose", trans.t("storage_choose"), QMessageBox.ButtonRole.ActionRole, "btn_storage_choose")]
            if assessment["status"] != "critical":
                buttons.append(("proceed", trans.t("storage_continue"), QMessageBox.ButtonRole.AcceptRole, "btn_storage_continue"))
            buttons.append(("cancel", trans.t("storage_cancel"), QMessageBox.ButtonRole.RejectRole, "btn_storage_cancel"))
            clicked, _ = _rm_attr("exec_message_box", exec_message_box)(
                window, QMessageBox.Icon.Warning, trans.t("storage_low_title"),
                self._storage_message(assessment), tuple(buttons), default_key="choose",
            )
            if clicked == "proceed":
                return {"directory": chosen, "keep": chosen is not None and self._keep_storage(chosen)}
            if clicked != "choose":
                return None
            path = FileDialog.getExistingDirectory(window, trans.t("storage_choose"), assessment["directory"] or "")
            if not path:
                continue
            try:
                path = validate_storage_directory(path)
            except OSError as exc:
                _rm_attr("show_warning_box", show_warning_box)(
                    window, trans.t("storage_low_title"), trans.t("advanced_storage_invalid").format(error=str(exc)),
                )
                continue
            chosen, assessment = path, assess_scratch(*self._storage_estimate(frames), directory=path)
            self.last_storage_assessment = assessment
            if assessment["status"] in ("ok", "unknown"):
                return {"directory": chosen, "keep": self._keep_storage(chosen)}

    def _keep_storage(self, path: str) -> bool:
        clicked, _ = _rm_attr("exec_message_box", exec_message_box)(
            self.window, QMessageBox.Icon.Question, trans.t("storage_keep_title"), trans.t("storage_keep_text").format(path=path),
            (("keep", trans.t("storage_keep_yes"), QMessageBox.ButtonRole.YesRole, "btn_storage_keep"),
             ("once", trans.t("storage_keep_no"), QMessageBox.ButtonRole.NoRole, "btn_storage_once")),
            default_key="once",
        )
        return clicked == "keep"

    def _apply_storage_choice(self, choice: dict) -> Optional[str]:
        directory = choice.get("directory")
        if directory is None or not choice.get("keep"):
            return directory
        from core.frame_storage import configure_storage_directory

        configure_storage_directory(directory)
        self.window.storage_directory = directory
        persist = getattr(self.window, "persist_settings", None)
        if callable(persist):
            persist()
        return None

    def _memory_summary(self, estimate):
        return trans.t("render_memory_summary").format(
            method=self.algo_display_name(estimate.algorithm), frames=estimate.frames, width=estimate.width, height=estimate.height,
        )

    def _memory_details(self, estimate):
        from core.frame_storage import readable_bytes
        from core.resource_policy import ram_ceiling, vram_budget
        from fusion_methods.neural_runtime import display_name

        snap, unknown = estimate.snapshot, trans.t("render_memory_unknown")
        lines = [
            self._memory_summary(estimate),
            trans.t("render_memory_ram").format(
                available=readable_bytes(snap.available_ram) if snap.ram_known else unknown,
                budget=readable_bytes(ram_ceiling(snap)) if snap.ram_known else unknown,
            ),
        ]
        if snap.commit_headroom is not None:
            lines.append(trans.t("render_memory_commit").format(size=readable_bytes(snap.commit_headroom)))
        for key, amount in (("source", estimate.source_ram), ("registration", estimate.registration_ram), ("fusion", estimate.fusion_ram)):
            if amount:
                lines.append(trans.t("render_memory_" + key).format(size=readable_bytes(amount)))
        if estimate.tile:
            lines.append(trans.t("render_memory_tile").format(tile=estimate.tile, whole=readable_bytes(estimate.whole_ram)))
        if estimate.vram_required:
            lines.append(trans.t("render_memory_vram").format(
                device=display_name(estimate.accelerator),
                available=readable_bytes(snap.free_vram) if snap.total_vram else unknown,
                budget=readable_bytes(vram_budget(snap)) if snap.total_vram else unknown,
                required=readable_bytes(estimate.vram_required),
            ))
        if estimate.gpu_fallback:
            lines.append(trans.t("render_memory_fallback_plan").format(device=display_name(estimate.accelerator)))
        elif estimate.device is not None:
            lines.append(trans.t("render_memory_device").format(device=display_name(estimate.device)))
        lines.append(trans.t("render_memory_snapshot"))
        return "\n".join(lines)

    def _memory_guidance(self, estimate):
        text = trans.t("render_memory_guidance")
        if estimate and estimate.tiling_supported:
            text += "\n" + trans.t("render_memory_tiling_guidance")
        if estimate and estimate.gpu_fallback:
            text += "\n" + trans.t("render_memory_gpu_guidance")
        return text

    def _confirm_memory(self, estimate):
        clicked, _ = _rm_attr("exec_message_box", exec_message_box)(
            self.window, QMessageBox.Icon.Warning, trans.t("render_memory_title"),
            trans.t("render_memory_warning" if estimate.ram_short else "render_memory_fallback_warning"),
            (("proceed", trans.t("btn_render"), QMessageBox.ButtonRole.AcceptRole, None),
             ("cancel", trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole, None)),
            default_key="cancel", informative_text=self._memory_details(estimate) + "\n\n" + self._memory_guidance(estimate),
        )
        return clicked == "proceed"

    def _estimate_memory(self, frames, method, parameters, roi_rect, register, alignment=None, *, options=None):
        from core.render_preflight import estimate_render_memory

        roi = tuple(int(v) for v in (roi_rect.x(), roi_rect.y(), roi_rect.width(), roi_rect.height())) if roi_rect is not None else None
        window, options = self.window, options or {}
        try:
            return estimate_render_memory(
                frames, method, parameters, preview=self._preview_mode, roi=roi, register=register, alignment=alignment,
                downscale_width=options.get("reg_downscale_width", getattr(window, "reg_downscale_width", None)),
                use_gpu=options.get("use_gpu", getattr(window, "use_gpu", True)),
                tile_enabled=options.get("tile_enabled", getattr(window, "tile_enabled", None)),
                tile_block=options.get("tile_block_size", getattr(window, "tile_block_size", None)),
                tile_threshold=options.get("tile_threshold", getattr(window, "tile_threshold", None)),
            )
        except Exception:
            logger.info("render memory estimate unavailable", exc_info=True)
            return None
