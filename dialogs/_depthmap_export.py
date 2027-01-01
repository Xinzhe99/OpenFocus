"""Export workers and export-action mixin for DepthMapDialog (2D maps, products, 3D mesh, stereo, turntable, HTML 3D)."""
from __future__ import annotations

from functools import partial
import json
import os
import sys

import numpy as np
from PyQt6.QtCore import QLocale, pyqtSignal
from PyQt6.QtGui import QColor

from dialogs._depthmap_workers import (
    _BaseWorker, _depth_color_pixels, _paste_roi_canvas, _stereo_color_texture,
)
from locales import trans
from ui.file_dialogs import FileDialog
from ui.ui_utils import ask_confirmation
from utils.file_modes import apply_destination_mode
from utils.image_utils import imwrite_auto
from utils.layered_tiff import protect_sources, source_paths
from utils.settings_store import get_settings, image_save_dir, remember_image_save


def _dm_attr(name: str, default):
    mod = sys.modules.get("dialogs.depthmap")
    return getattr(mod, name, default) if mod is not None else default


class _Surface3DExportWorker(_BaseWorker):
    progress = pyqtSignal(int, int)

    def __init__(self, path, height_field, texture, extent, colormap_lut, options, source_paths=(), parent=None):
        super().__init__(parent)
        self.path, self.height_field, self.texture = path, height_field, texture
        self.extent, self.colormap_lut, self.options = extent, colormap_lut, options
        self.source_paths = tuple(source_paths)


class MeshExportWorker(_BaseWorker):
    telemetry_feature = "export_mesh_3d"

    def __init__(self, path, index, texture, options, parent=None, *, stl=False):
        super().__init__(parent, native_stack=False)
        self.path, self.index, self.texture, self.options, self.stl = path, index, texture, options, stl
        self.source_paths = ()

    def run(self):
        from utils.mesh_export import (
            MeshExportCancelled, export_obj, export_stl, inspect_obj_targets, inspect_stl_target,
        )

        def _work():
            auth = self.options.get("authorization") or (
                inspect_stl_target if self.stl else inspect_obj_targets)(self.path)
            protect_sources(auth[0], self.source_paths)
            opts = {**self.options, "authorization": auth, "should_cancel": self.isInterruptionRequested}
            self.ok.emit(export_stl(self.path, self.index, **opts) if self.stl
                         else export_obj(self.path, self.index, self.texture, **opts))

        self._run_guarded(_work, MeshExportCancelled)


class Stereo3DExportWorker(_BaseWorker):
    telemetry_feature = "export_stereo_3d"

    def __init__(self, path, texture, depth_index, kind, options, source_paths=(), parent=None):
        super().__init__(parent)
        self.path, self.texture, self.depth_index = path, texture, depth_index
        self.kind, self.options, self.source_paths = kind, dict(options), tuple(source_paths)

    def run(self):
        from core.stereo_3d_export import render_anaglyph, render_stereo_pair

        def _work():
            protect_sources((self.path,), self.source_paths)
            if self.isInterruptionRequested():
                return self.failed.emit("cancelled")
            texture = self.texture() if callable(self.texture) else self.texture
            if self.isInterruptionRequested():
                return self.failed.emit("cancelled")
            pixels = (render_anaglyph if self.kind == "anaglyph" else render_stereo_pair)(
                texture, self.depth_index, **self.options)
            if self.isInterruptionRequested():
                return self.failed.emit("cancelled")
            protect_sources((self.path,), self.source_paths)
            if not _dm_attr("imwrite_auto", imwrite_auto)(self.path, pixels, should_cancel=self.isInterruptionRequested):
                raise OSError(trans.t("msg_save_failed_text"))
            self.ok.emit({"files": [self.path]})

        self._run_guarded(_work)


class TurntableExportWorker(_Surface3DExportWorker):
    def run(self):
        from core.stereo_3d_export import Stereo3DExportCancelled, export_turntable_video

        self._run_guarded(lambda: self.ok.emit({"files": [export_turntable_video(
            self.path, self.height_field, self.texture, extent=self.extent, colormap_lut=self.colormap_lut,
            options=self.options, protected_sources=self.source_paths, strict_container=True,
            progress_callback=lambda i, n: self.progress.emit(i, n), should_cancel=self.isInterruptionRequested,
        )]}), Stereo3DExportCancelled)


class Html3DExportWorker(_Surface3DExportWorker):
    telemetry_feature = "export_html_3d"

    def run(self):
        from core.html_3d_export import Html3DExportCancelled, export_html_3d

        def _work():
            protect_sources((self.path,), self.source_paths)
            self.ok.emit(export_html_3d(
                self.path, self.height_field, self.texture, extent=self.extent, depth_lut_bgr=self.colormap_lut,
                options=self.options, overwrite=True, source_paths=self.source_paths,
                progress_callback=lambda i, n: self.progress.emit(i, n), should_cancel=self.isInterruptionRequested,
            ))

        self._run_guarded(_work, Html3DExportCancelled)


class DepthProductExportWorker(_BaseWorker):
    def __init__(self, path, index, frames, valid_mask, context, metadata, profile, render,
                 linear_dng_metadata=None, parent=None):
        super().__init__(parent)
        self.path, self.index, self.frames = path, index, frames
        self.valid_mask, self.context, self.metadata = valid_mask, context, metadata
        self.profile, self.render, self.linear_dng_metadata = profile, render, linear_dng_metadata
        self.source_paths = ()

    def run(self):
        import tempfile
        from core.depth_products import estimate_indices, render_indices
        from core.resource_policy import heavy_job, require_memory

        part = None
        try:
            protect_sources((self.path,), self.source_paths)
            with heavy_job(self.isInterruptionRequested):
                height, width = self.index.shape
                ctx = self.context
                full_h, full_w = (ctx.height, ctx.width) if ctx is not None and ctx.roi_mode == "paste" else (height, width)
                channels = int(np.prod(self.frames[0].shape[2:])) if self.render else 1
                itemsize = 2 if not self.render or any(f.dtype == np.uint16 for f in self.frames) else 1
                dev_bytes = min(height, 128) * width * 86 if self.render and self.linear_dng_metadata is not None else 0
                require_memory(
                    height * width * (2 + channels * itemsize) + 6 * full_h * full_w * channels * itemsize
                    + min(height, 128) * width * (24 + 4 * channels) + dev_bytes
                )
                indices = estimate_indices(self.index, len(self.frames), self.valid_mask, self.isInterruptionRequested)
                if self.render:
                    frames = self.frames
                    if any(not isinstance(f, np.ndarray) for f in frames):
                        from core.source_frames import materialize_frames
                        frames = materialize_frames(frames, self.isInterruptionRequested)
                    pixels = render_indices(indices, frames, self.isInterruptionRequested)
                    if self.linear_dng_metadata is not None:
                        from utils.linear_dng import develop_linear
                        for y in range(0, height, 128):
                            if self.isInterruptionRequested():
                                return self.failed.emit("cancelled")
                            pixels[y:y + 128] = develop_linear(pixels[y:y + 128], self.linear_dng_metadata)
                else:
                    pixels = indices
                pixels = _paste_roi_canvas(pixels, ctx, fill_value=0)
                if self.isInterruptionRequested():
                    return self.failed.emit("cancelled")
                fd, part = tempfile.mkstemp(suffix=".tif", dir=os.path.dirname(os.path.abspath(self.path)))
                os.close(fd)
                exif = b""
                if not self.render:
                    from PIL import Image
                    desc = Image.Exif()
                    desc[270] = json.dumps(self.metadata, ensure_ascii=True, allow_nan=False)
                    exif = desc.tobytes()
                if not _dm_attr("imwrite_auto", imwrite_auto)(part, pixels, exif=exif, icc_profile=self.profile if self.render else b"",
                                                              should_cancel=self.isInterruptionRequested):
                    raise OSError(trans.t("msg_save_failed_text"))
                if self.isInterruptionRequested():
                    return self.failed.emit("cancelled")
                protect_sources((self.path,), self.source_paths)
                apply_destination_mode(part, self.path)
                os.replace(part, self.path)
                part = None
                self.ok.emit({"files": [self.path]})
        except Exception as exc:
            self.failed.emit("cancelled" if self.isInterruptionRequested() else str(exc))
        finally:
            if part and os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass


class DepthImageExportWorker(_BaseWorker):
    def __init__(self, path, index, mask, kind, options, sources, parent=None):
        super().__init__(parent)
        self.path, self.index, self.mask = path, index, mask
        self.kind, self.options, self.source_paths = kind, options, sources

    def run(self):
        from core.resource_policy import heavy_job, require_memory

        def _work():
            with heavy_job(self.isInterruptionRequested):
                protect_sources((self.path,), self.source_paths)
                ctx = self.options.get("context") if self.kind == "physical" else None
                canvas_bytes = ctx.width * ctx.height * 16 if ctx is not None and ctx.roi_mode == "paste" else 0
                require_memory(self.index.size * (64 if self.kind == "color" else 16) + canvas_bytes)
                if self.isInterruptionRequested():
                    return self.failed.emit("cancelled")
                if self.kind == "color":
                    pixels = _depth_color_pixels(self.index, self.mask, self.options)
                elif self.kind == "raw":
                    pixels = np.clip(self.index * 65535.0, 0, 65535).round().astype(np.uint16)
                    if self.mask is not None:
                        for row in range(0, pixels.shape[0], 128):
                            np.copyto(pixels[row:row + 128], 0, where=~self.mask[row:row + 128])
                else:
                    from utils.mesh_export import physical_depth

                    values = np.where(self.mask, self.index, np.nan) if self.mask is not None else self.index
                    pixels, positions = physical_depth(
                        values, self.options["indices"], self.options["z0"],
                        self.options["step"], self.options["direction"],
                    )
                    pixels = _paste_roi_canvas(pixels, ctx, fill_value=np.nan)
                if self.isInterruptionRequested():
                    return self.failed.emit("cancelled")
                protect_sources((self.path,), self.source_paths)
                if self.kind == "physical":
                    from utils.image_utils import imwrite_float_tiff

                    info = dict(self.options["metadata"], z_positions_um=positions)
                    ok = imwrite_float_tiff(self.path, pixels, info, should_cancel=self.isInterruptionRequested)
                else:
                    ok = _dm_attr("imwrite_auto", imwrite_auto)(self.path, pixels, should_cancel=self.isInterruptionRequested)
                if not ok:
                    raise OSError(trans.t("msg_save_failed_text"))
                self.ok.emit({"files": [self.path]})

        self._run_guarded(_work)


class _DepthMapExportMixin:
    """Export actions and worker lifecycle for DepthMapDialog."""

    def _save_contrast_map(self):
        if self._require_source_revision():
            exporter = getattr(self.window_main, "export_manager", None)
            if exporter is not None and hasattr(exporter, "export_contrast_map_dialog"):
                exporter.export_contrast_map_dialog()

    def _save_physical(self):
        if not self._require_current_map():
            return
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        path = self._pick_export_path(trans.t("depth_save_physical"), self._default_path(save_dir, raw=True),
                                      "TIFF (*.tif *.tiff)", tiff_only=True)
        if not path:
            return
        if not self.z_mapping.isChecked() or len(self._map_indices) != len(self._map_frames) or self.z_step.value() <= 0:
            return self.status_lbl.setText(trans.t("depth_physical_missing"))
        z0, step, direction = self._z_axis_params()
        self._start_image_export(path, "physical", {
            "indices": tuple(self._map_indices), "z0": z0, "step": step, "direction": direction,
            "context": self._map_context, "metadata": {**self._map_provenance(), "unit": "um", "missing": "NaN"},
        })

    def _require_current_map(self) -> bool:
        if not self._require_source_revision():
            return False
        if self._index01 is None:
            self.status_lbl.setText(trans.t("depth_no_map_yet"))
        elif self._stale or self._map_request != self._request:
            self.status_lbl.setText(trans.t("depth_stale"))
        return self._has_current_map()

    def _export_source_paths(self):
        return source_paths(getattr(self, "_map_source_paths", ()), getattr(getattr(self, "_map_context", None), "source_paths", ()))

    def _safe_export_paths(self, paths):
        from controllers.export_manager import ExportManager

        guard, sources = ExportManager(self.window_main), self._export_source_paths()
        for path in paths:
            guard._safe_export_path(path, sources)

    def _pick_export_path(self, title: str, default_path: str, file_filter: str, *, tiff_only: bool = False):
        path, _ = _dm_attr("FileDialog", FileDialog).getSaveFileName(self, title, default_path, file_filter)
        if not path or not self._require_current_map():
            return None
        if tiff_only and os.path.splitext(path)[1].lower() not in (".tif", ".tiff"):
            self.status_lbl.setText(trans.t("depth_raw_needs_tiff"))
            return None
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            self.status_lbl.setText(str(exc))
            return None
        return path

    def _launch_export_worker(self, worker, save_path, *, status_text=None, tooltip=None, progress_slot=None):
        self._export_worker, self._export_outcome, self._cancelling = worker, None, False
        bindings = [
            (worker.ok, lambda info, w=worker: self._set_export_outcome((True, info), w)),
            (worker.failed, lambda error, w=worker: self._set_export_outcome((False, error), w)),
            (worker.finished, lambda w=worker: self._export_finished(w)),
        ]
        if progress_slot is not None:
            bindings.insert(0, (worker.progress, progress_slot))
        self._bind_worker(worker, tuple(bindings))
        if status_text is not None:
            self.status_lbl.setText(status_text)
        self.status_lbl.setToolTip(tooltip if tooltip is not None else save_path)
        self._reconcile_controls()
        _dm_attr("remember_image_save", remember_image_save)(save_path)
        try:
            worker.start()
        except Exception as exc:
            self._export_worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _export_product(self, render):
        if not self._require_current_map():
            return
        title = trans.t("depth_save_render" if render else "depth_save_indices")
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        default = os.path.join(save_dir, "depth_render.tif" if render else "depth_indices.tif")
        if not (path := self._pick_export_path(title, default, "TIFF (*.tif *.tiff)", tiff_only=True)):
            return
        metadata = {**self._map_provenance(),
                    "description": "Estimated frame indices (not pixel provenance): 0 is invalid; 1..N identify ordered input frames"}
        worker = DepthProductExportWorker(
            path, self._index01, tuple(self._map_frames), self._map_valid_mask, self._map_context,
            metadata, self._map_icc_profile, render, linear_dng_metadata=self._map_linear_dng_metadata, parent=self,
        )
        worker.source_paths = self._export_source_paths()
        self._launch_export_worker(worker, path, status_text=title)

    def _save(self, colorized=True):
        if not self._require_current_map():
            return
        title = trans.t("depth_save_color" if colorized else "depth_save_raw")
        flt = ("PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif *.tiff);;BMP (*.bmp)" if colorized
               else "TIFF 16-bit (*.tif *.tiff)")
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        path = self._pick_export_path(title, self._default_path(save_dir, raw=not colorized), flt, tiff_only=not colorized)
        if path:
            self._start_image_export(path, "color" if colorized else "raw", self._color_options() if colorized else {})

    def _color_options(self):
        from copy import deepcopy

        cid, stops = self._selected_colormap()
        return {
            "smooth": self.smooth_spin.value(), "colormap": cid, "stops": deepcopy(stops),
            "invert": self.invert_chk.isChecked(), "gamma": self.gamma_spin.value(),
            "opacity": float(self.opacity_spin.value()),
            "overlay": self._matching_texture() if self.overlay_chk.isChecked() else None,
            "overlay_metadata": self._matching_texture_metadata(),
            "overlay_profile": self._matching_texture_profile(),
        }

    def _start_image_export(self, path, kind, options):
        self._launch_export_worker(DepthImageExportWorker(
            path, self._index01, self._map_valid_mask, kind, options, self._export_source_paths(), self), path)

    def _export_3d(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        if self._map_only_view():
            self._export_after_surface = True
            return self.tabs.setCurrentIndex(1)
        if self._visual_ready_revision != self._visual_revision or self._mesh_height is None:
            return self.status_lbl.setText(self.lbl_surface_state.text())
        from utils.mesh_export import inspect_obj_targets, inspect_stl_target

        settings = _dm_attr("get_settings", get_settings)()
        obj_filter, stl_filter = "Wavefront OBJ (*.obj)", "STL (*.stl)"
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        path, selected_filter = _dm_attr("FileDialog", FileDialog).getSaveFileName(
            self, trans.t("depth_export_3d"), os.path.join(save_dir, "depth_model"),
            f"{obj_filter};;{stl_filter}",
            initialFilter=stl_filter if settings.value("depthmap/mesh_export_format") == "stl" else obj_filter,
        )
        if not path or not self._require_current_map() or self._visual_ready_revision != self._visual_revision:
            return
        stl = selected_filter == stl_filter
        try:
            authorization = (inspect_stl_target if stl else inspect_obj_targets)(path)
            files, entries, _parent = authorization
            self._safe_export_paths(files)
        except (ValueError, OSError) as exc:
            return self.status_lbl.setText(str(exc))
        conflicts = [name for name, entry in zip(files, entries) if entry is not None]
        if conflicts and (not _dm_attr("ask_confirmation", ask_confirmation)(
            self, trans.t("depth_export_3d"), trans.t("depth_replace_group").format(files="\n".join(conflicts)),
        ) or not self._require_current_map()):
            return
        options = {
            "height_field": self._mesh_height, "relief": self.relief_spin.value() / 100.0,
            "pixel_size_um": self._pixel_size() if self.physical_chk.isChecked() else None,
            "overwrite": bool(conflicts), "authorization": authorization,
        }
        if not stl:
            options["metadata"] = {
                **self._map_provenance(), "smooth": self.smooth_spin.value(),
                "invert": self.invert_chk.isChecked(), "texture": self._texture_description,
                "texture_source": dict(self._texture_identity or {}), "request": self._map_request,
                **({"z_positions_um": self._z_positions_um()} if self.physical_chk.isChecked() else {}),
            }
        settings.setValue("depthmap/mesh_export_format", "stl" if stl else "obj")
        worker = MeshExportWorker(path, self._index01, self._mesh_texture if not stl else None, options, self, stl=stl)
        worker.source_paths = self._export_source_paths()
        self._launch_export_worker(worker, path, status_text=trans.t("depth_export_3d"), tooltip="\n".join(files))

    def _stereo_source_texture(self):
        if self._mesh_texture is not None:
            return self._mesh_texture
        return partial(_stereo_color_texture, self._index01, self._map_valid_mask, self._color_options())

    def _start_stereo_export(self, kind: str, title_key: str, default_stem: str, options: dict, source):
        if not self._require_current_map() or self._export_worker is not None:
            return
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        path, _ = _dm_attr("FileDialog", FileDialog).getSaveFileName(
            self, trans.t(title_key), os.path.join(save_dir, f"{default_stem}.png"),
            "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif *.tiff);;BMP (*.bmp)",
        )
        texture, depth = source
        if not path or not self._require_current_map() or depth is not self._index01:
            return
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            return self.status_lbl.setText(str(exc))
        self._launch_export_worker(
            Stereo3DExportWorker(path, texture, depth, kind, options, source_paths=self._export_source_paths(), parent=self),
            path, status_text=trans.t(title_key),
        )

    def _export_stereo_kind(self, kind: str, title_key: str, default_stem: str):
        if not self._require_current_map() or self._export_worker is not None:
            return
        from dialogs.stereo_3d_export import AnaglyphExportDialog, StereoPairExportDialog

        dialog_cls = AnaglyphExportDialog if kind == "anaglyph" else StereoPairExportDialog
        source = self._stereo_source_texture(), self._index01
        dlg = dialog_cls(self, default_invert=self.invert_chk.isChecked(), preview_source=source)
        accepted, options = dlg.exec(), dlg.options()
        dlg.deleteLater()
        if accepted:
            self._start_stereo_export(kind, title_key, default_stem, options, source)

    def _export_progress(self, key: str, i: int, n: int, worker):
        if not self._closing and worker is self._export_worker and not self._cancelling:
            self.status_lbl.setText(trans.t(key).format(i=i, n=n))

    def _export_turntable(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        if self._surface_height is None:
            self.tabs.setCurrentIndex(1)
            return self.status_lbl.setText(self.lbl_surface_state.text() or trans.t("depth_no_map_yet"))
        from dialogs.stereo_3d_export import TurntableExportDialog
        from ui.styles import tokens

        dlg = TurntableExportDialog(self)
        if not dlg.exec() or not self._require_current_map():
            return dlg.deleteLater()
        theme = tokens()
        bg_c = QColor(self.surface.bg_color() or theme["inspectionCanvas"])
        ac_c = QColor(theme["accent"])
        wf_c = QColor(theme.get("curveLine", theme["accent"]))
        yaw, pitch, zoom = self.surface.camera_state()
        options = dlg.build_options(
            start_yaw=yaw, base_pitch=pitch, zoom=zoom, pan=self.surface.pan_offset(),
            relief=1.0 if self.physical_chk.isChecked() else self.relief_spin.value() / 100.0,
            invert=False, mesh_step=self.detail_slider.value(),
            render_mode=self.surface.render_mode(), lighting=self.surface.lighting(),
            background_rgb=(bg_c.red(), bg_c.green(), bg_c.blue()),
            accent_rgb=(ac_c.red(), ac_c.green(), ac_c.blue()),
            wireframe_rgb=(wf_c.red(), wf_c.green(), wf_c.blue()) if self.surface.render_mode() == "wireframe" else None,
        )
        suffix = f".{options.output_format}"
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        path, _ = _dm_attr("FileDialog", FileDialog).getSaveFileName(
            self, trans.t("depth_3d_turntable_title"), os.path.join(save_dir, f"depth_turntable{suffix}"),
            f"{trans.t(f'depth_3d_video_format_{options.output_format}')} (*{suffix})",
        )
        if not path or not self._require_current_map():
            return dlg.deleteLater()
        if not (path_suffix := os.path.splitext(path)[1]):
            path += suffix
        elif path_suffix.lower() != suffix:
            self.status_lbl.setText(trans.t("depth_3d_video_suffix").format(suffix=suffix))
            return dlg.deleteLater()
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            dlg.deleteLater()
            return self.status_lbl.setText(str(exc))
        dlg.remember_options(options)
        dlg.deleteLater()
        worker = TurntableExportWorker(
            path, self._surface_height, self._surface_texture, self._surface_extent,
            self._surface_lut, options, source_paths=self._export_source_paths(), parent=self,
        )
        worker.telemetry_feature = "export_gif" if options.output_format == "gif" else "export_turntable"
        self._launch_export_worker(
            worker, path, status_text=trans.t("depth_3d_turntable_progress").format(i=0, n=options.frame_count),
            progress_slot=lambda i, n, w=worker: self._export_progress("depth_3d_turntable_progress", i, n, w),
        )

    def _export_html_3d(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        if self._map_only_view():
            self._export_after_surface = "html3d"
            return self.tabs.setCurrentIndex(1)
        if self._surface_height is None:
            self.tabs.setCurrentIndex(1)
            return self.status_lbl.setText(self.lbl_surface_state.text() or trans.t("depth_no_map_yet"))
        from dialogs.html_3d_export import Html3DExportDialog

        ui_theme = getattr(self.window_main, "ui_theme", None) or getattr(self.window_main, "theme_mode", None) or "dark"
        dlg = Html3DExportDialog(
            self, height=self._surface_height, texture=self._surface_texture,
            extent=self._surface_extent, default_render_mode=self.surface.render_mode(),
            default_smoothing=self.surface.smoothing(),
            default_surface_quality=self.surface.surface_quality(),
            default_show_bbox=self.surface.show_bbox(),
            default_bg_color=self.surface.bg_color(),
        )
        if (theme_idx := dlg.theme_combo.findData("light" if ui_theme == "light" else "dark")) >= 0:
            dlg.theme_combo.setCurrentIndex(theme_idx)
        if not dlg.exec() or not self._require_current_map():
            return
        yaw, pitch, zoom = self.surface.camera_state()
        z_range_um = pixel_size_um = None
        if self.physical_chk.isChecked():
            if (z_vals := self._z_positions_um()):
                z_range_um = (min(z_vals), max(z_vals))
            pixel_size_um = self._pixel_size()
        options = dlg.build_options(
            initial_yaw=yaw, initial_pitch=pitch, initial_zoom=zoom, pan=self.surface.pan_offset(),
            relief=1.0 if self.physical_chk.isChecked() else self.relief_spin.value() / 100.0,
            invert_depth=False, lighting=self.surface.lighting(), physical_z_range_um=z_range_um,
            pixel_size_um=pixel_size_um, colormap_name=str(self._selected_colormap()[0] or ""),
            smoothing=self.surface.smoothing(), surface_quality=self.surface.surface_quality(),
            show_bbox=self.surface.show_bbox(), bg_color=self.surface.bg_color(),
        )
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        path = self._pick_export_path(
            trans.t("html_3d_dialog_title"), os.path.join(save_dir, "depth_3d_viewer.html"),
            "Interactive HTML 3D (*.html *.htm)",
        )
        if not path:
            return
        worker = Html3DExportWorker(
            path, self._surface_height, self._surface_texture, self._surface_extent,
            self._surface_lut, options, source_paths=self._export_source_paths(), parent=self,
        )
        self._launch_export_worker(
            worker, path, status_text=trans.t("html_3d_export_progress").format(i=0, n=4),
            progress_slot=lambda i, n, w=worker: self._export_progress("html_3d_export_progress", i, n, w),
        )

    def _set_export_outcome(self, outcome, worker):
        if not self._closing and worker is self._export_worker:
            self._export_outcome = outcome

    def _export_finished(self, worker):
        if worker is not self._export_worker:
            return
        self._export_worker = None
        worker.deleteLater()
        if self._closing:
            return
        outcome, self._export_outcome = self._export_outcome, None
        from utils.feature_telemetry import record_feature_event

        feature, extra = getattr(worker, "telemetry_feature", "export_image"), {}
        if outcome is not None and outcome[0]:
            info = outcome[1]
            message = trans.t("depth_saved").format(path="\n".join(info["files"]))
            if isinstance(worker, Html3DExportWorker):
                message += f" · {QLocale().toString(info['html_bytes'])} B"
            self.status_lbl.setText(message)
            outcome_name = "success"
        elif outcome is not None and outcome[1] == "cancelled":
            self.status_lbl.setText(trans.t("depth_cancelled"))
            outcome_name = "cancelled"
        else:
            err = outcome[1] if outcome else None
            self.status_lbl.setText(err if err is not None else trans.t("depth_no_outcome"))
            outcome_name, extra["error_code"] = "failed", (err or "other")
        record_feature_event(feature=feature, outcome=outcome_name, source="gui", **extra)
        self._cancelling = False
        self._reconcile_controls()

    def _default_path(self, start_dir, raw=False):
        name = "depth_map" + ("_raw16.tif" if raw else ".png")
        return start_dir.rstrip("/\\") + "/" + name if start_dir else name
