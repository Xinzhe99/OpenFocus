"""Depth-map computation and visual-preview workers plus shared pixel helpers."""
from __future__ import annotations

import os

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from constants import RESOURCE_PREFERENCE_DEFAULT
from core.algorithms import get_fusion, resolve_fusion_parameters
from locales import trans
from utils import colormap as cmap
from utils.logging_setup import frame_details, log_operation
from utils.platform_utils import configure_native_worker_stack


def _downsample_depth_inputs(index, mask, overlay, target_w: int, target_h: int):
    h, w = index.shape[:2]
    if (target_h, target_w) == (h, w):
        return index, mask, overlay
    grid = np.ix_(np.arange(target_h) * h // target_h, np.arange(target_w) * w // target_w)
    work_index = np.asarray(index[grid], dtype=np.float32)
    work_mask = mask[grid] if mask is not None else None
    work_overlay = overlay[grid] if (overlay is not None and overlay.shape[:2] == (h, w)) else None
    return work_index, work_mask, work_overlay


def _paste_roi_canvas(pixels, context, *, fill_value=0):
    if context is None or context.roi_mode != "paste":
        return pixels
    frame = context.frames[0]
    full = np.full((context.height, context.width) + pixels.shape[2:], fill_value, dtype=pixels.dtype)
    full[frame.offset_y:frame.offset_y + pixels.shape[0],
         frame.offset_x:frame.offset_x + pixels.shape[1]] = pixels
    return full


# Keep running workers alive across dialog close so QThread teardown does not abort.
_ORPHAN_WORKERS = set()


def _orphan_worker(worker):
    if worker is None:
        return
    worker.setParent(None)
    _ORPHAN_WORKERS.add(worker)

    def release():
        if worker in _ORPHAN_WORKERS:
            _ORPHAN_WORKERS.discard(worker)
            worker.deleteLater()

    worker.finished.connect(release)
    worker.cancel()
    if not worker.isRunning():
        release()


class _BaseWorker(QThread):
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, parent=None, *, native_stack: bool = True):
        super().__init__(parent)
        if native_stack:
            configure_native_worker_stack(self)

    def cancel(self):
        self.requestInterruption()

    def _run_guarded(self, fn, *cancel_types):
        try:
            fn()
        except cancel_types:
            self.failed.emit("cancelled")
        except Exception as exc:
            self.failed.emit("cancelled" if self.isInterruptionRequested() else str(exc))


class DepthWorker(QThread):
    progress = pyqtSignal(int, int)
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, images, method, use_gpu, parameters=None, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self._images, self._method, self._use_gpu = images, method, use_gpu
        self.parameters = resolve_fusion_parameters(method, parameters, depth=True)
        self._cancelled = self.reverse_order = False
        self.source_frames, self.alignment, self.registration_settings = (), "none", {}
        self.valid_mask = self.rendered_depth = self.linear_dng_metadata = None

    def cancel(self):
        self._cancelled = True

    def run(self):
        from core.depth_map import DepthMapCancelled
        from core.registration import RegistrationCancelled
        from core.resource_policy import heavy_job

        if self.rendered_depth is not None:
            depth = self.rendered_depth
            with log_operation(
                "depth_map.reuse", method=self._method, parameters=self.parameters,
                context=self.context.context_id, shape=list(depth.index.shape),
                source_indices=self.source_indices, roi=self.context.roi_rect,
                alignment=self.context.alignment, reverse_order=self.reverse_order,
            ) as operation:
                try:
                    if depth.reverse_order:
                        self._images = list(reversed(self._images))
                    self.valid_mask = depth.valid_mask
                    self._emit_map(depth.index, depth.valid_rect, ())
                except DepthMapCancelled:
                    operation.cancel()
                    self.failed.emit("cancelled")
                except Exception as exc:
                    operation.fail()
                    self.failed.emit(str(exc))
            return
        with log_operation(
            "depth_map", method=self._method, parameters=self.parameters, use_gpu=self._use_gpu,
            registration=self.alignment, registration_parameters=self.registration_settings,
            reverse_order=self.reverse_order, **frame_details(self._images),
        ) as operation:
            try:
                with heavy_job(lambda: self._cancelled):
                    self._run_admitted()
            except (DepthMapCancelled, RegistrationCancelled):
                operation.cancel()
                self.failed.emit("cancelled")
            except Exception as exc:
                operation.fail()
                self.failed.emit(str(exc))

    def _build_proxy_frames(self, frames, shape, edge=1536):
        """Build bounded display/depth proxy frames from true sensor/image pixels."""
        from core.aligned_previews import can_preview, registered_preview
        from core.depth_map import DepthMapCancelled
        from core.image_loader import is_raw_source
        from core.render_context import _SourceRegion, _sample_source_region
        from core.resource_policy import ResourceLimitError, raw_decode_bytes, raw_sensor_shape, require_memory
        from core.source_frames import (
            ProcessedFrame, SourceFrame as LazySourceFrame, _small,
            resolve_frame, validate_frame_source, without_source_cache_growth,
        )

        proxies = []
        h, w = shape
        scale = min(1.0, float(edge) / float(max(h, w, 1)))
        target_size = (max(2, int(round(w * scale))), max(2, int(round(h * scale))))

        def _decode_sensor_proxy(root, regions):
            root_path = getattr(root, "path", None)
            if (root_path is not None and is_raw_source(root_path)
                    and getattr(root, "linear_metadata", None) is None
                    and not getattr(root, "page", 0) and not getattr(root, "transforms", ()) and scale <= 0.5):
                import rawpy
                from core.raw_develop import (
                    build_rawpy_postprocess_kwargs, load_raw_develop_settings, open_raw_with_dng_fallback,
                )

                cfg = load_raw_develop_settings()
                try:
                    with open_raw_with_dng_fallback(str(root_path), cfg, rawpy_module=rawpy) as (raw, opened):
                        sizes = raw.sizes
                        sensor_h, sensor_w = raw_sensor_shape(sizes)
                        rw, rh = sizes.width, sizes.height
                        aspect = float(getattr(sizes, "pixel_aspect", 1.0) or 1.0)
                        rh, rw = (round(rh / aspect), rw) if aspect < 1.0 else (rh, round(rw * aspect))
                        if sizes.flip in (4, 5, 6, 7):
                            rw, rh = rh, rw
                        out_bytes = max(1, int(rw * scale)) * max(1, int(rh * scale)) * 3
                        require_memory(raw_decode_bytes(sensor_w, sensor_h, out_bytes, os.path.getsize(opened)))
                        if self._cancelled:
                            raise DepthMapCancelled()
                        raw.unpack()
                        cam_wb = getattr(raw, "camera_whitebalance", None) if cfg.wb_mode == "custom" else None
                        kwargs = build_rawpy_postprocess_kwargs(
                            cfg, bps=8, half_size=True, camera_wb=cam_wb, rawpy_module=rawpy)
                        try:
                            rgb = raw.postprocess(**kwargs)
                        except Exception:
                            kwargs["half_size"] = False
                            rgb = raw.postprocess(**kwargs)
                    pixels = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    del rgb
                    is_display = True
                except (ResourceLimitError, DepthMapCancelled, InterruptedError):
                    raise
                except Exception:
                    pixels = resolve_frame(root, should_cancel=lambda: self._cancelled)
                    is_display = getattr(root, "linear_metadata", None) is None
            else:
                pixels = resolve_frame(root, should_cancel=lambda: self._cancelled)
                is_display = getattr(root, "linear_metadata", None) is None
            for region in reversed(regions):
                pixels = _sample_source_region(pixels, region.source.shape, *region.region)
            small = _small(pixels, edge)
            del pixels
            return small, is_display

        with without_source_cache_growth():
            for item in frames:
                if self._cancelled:
                    raise DepthMapCancelled()
                img, root, regions = None, item, []
                while isinstance(root, ProcessedFrame):
                    root = root.source
                while isinstance(root, _SourceRegion):
                    regions.append(root)
                    root = root.source
                if isinstance(root, LazySourceFrame) and (not isinstance(item, ProcessedFrame) or can_preview(item)):
                    validate_frame_source(item)
                    source_capture = _decode_sensor_proxy(root, regions)
                    if isinstance(item, ProcessedFrame):
                        if (preview := registered_preview(
                            item, should_cancel=lambda: self._cancelled,
                            captured_only=True, edge=edge, source_capture=source_capture,
                        )) is not None:
                            img, _ = preview
                    else:
                        img, _ = source_capture
                if img is None:
                    resolved = resolve_frame(item, should_cancel=lambda: self._cancelled)
                    img = _small(resolved, edge)
                    del resolved
                if img.shape[1] != target_size[0] or img.shape[0] != target_size[1]:
                    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
                proxies.append(np.ascontiguousarray(img))
        return proxies

    def _validate_metadata_lengths(self, count: int, source_frames) -> None:
        if source_frames and len(source_frames) != count:
            raise ValueError("Depth input frame metadata is incomplete")
        for attr in ("source_indices", "source_names"):
            if (values := getattr(self, attr, None)) is not None and len(values) != count:
                raise ValueError("Depth input frame metadata is incomplete")

    def _default_aligned_source_frames(self, images):
        from core.render_context import SourceFrame as CtxSourceFrame

        n = len(images)
        return tuple(CtxSourceFrame(str(n - 1 - i if self.reverse_order else i), "", img, aligned=True)
                     for i, img in enumerate(images))

    def _compute_focus(self, images):
        from core.depth_map import compute_focus_index
        from utils._linear_tones import linear_stack

        with linear_stack(self.linear_dng_metadata):
            return compute_focus_index(
                images, self._method, parameters=self.parameters, use_gpu=self._use_gpu,
                progress_callback=lambda i, n: self.progress.emit(i, n),
                should_cancel=lambda: self._cancelled,
                thread_count=self.registration_settings.get("thread_count", 0),
                resource_preference=self.registration_settings.get("resource_preference", RESOURCE_PREFERENCE_DEFAULT),
            )

    def _run_admitted(self):
        from core.depth_map import DepthMapCancelled
        from core.render_context import _alignment_valid_mask
        from core.source_frames import materialize_frames

        frames, source_frames = self._images, self.source_frames
        if self.alignment != "none":
            from ui.compare_worker import align_frames
            from core.workers import _ordered_openfocus_registration

            rev_reg = _ordered_openfocus_registration(
                self.alignment, self._method, "desc" if self.reverse_order else "asc")
            frames = align_frames(frames, self.alignment, self.registration_settings,
                                  lambda: self._cancelled, reverse_registration=rev_reg)
            if frames is None:
                raise DepthMapCancelled()
            source_frames = ()
        if self.reverse_order:
            frames, source_frames = list(reversed(frames)), tuple(reversed(source_frames))
        if not frames:
            raise ValueError("Depth input frames are incomplete")
        shape, dtype0 = frames[0].shape[:2], frames[0].dtype
        if any(f.shape[:2] != shape or f.dtype != dtype0 for f in frames):
            raise ValueError("Depth input frame shape or bit depth changed")
        has_alpha = any(len(getattr(f, "shape", ())) == 3 and f.shape[2] == 4 for f in frames)
        has_lazy = any(not isinstance(f, np.ndarray) for f in frames)
        total_bytes = sum(int(getattr(f, "nbytes", 0)) for f in frames)
        if has_lazy and not has_alpha and (max(shape) > 1536 or total_bytes > 256 * 1024 * 1024):
            proxy_images = self._build_proxy_frames(frames, shape, edge=1536)
            self._validate_metadata_lengths(len(proxy_images), source_frames)
            flags = ([bool(getattr(sf, "aligned", False)) for sf in source_frames]
                     if source_frames else [self.alignment != "none"] * len(proxy_images))
            for need_mask, proxy in zip(flags, proxy_images):
                if need_mask and (vm := _alignment_valid_mask(proxy, should_cancel=lambda: self._cancelled)) is not None:
                    full_vm = cv2.resize(vm.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                    if self.valid_mask is None:
                        self.valid_mask = full_vm
                    else:
                        np.logical_and(self.valid_mask, full_vm, out=self.valid_mask)
            if not source_frames and self.alignment != "none":
                source_frames = self._default_aligned_source_frames(proxy_images)
            m_proxy = self._compute_focus(proxy_images)
            m = (cv2.resize(np.asarray(m_proxy, dtype=np.float32), (shape[1], shape[0]),
                            interpolation=cv2.INTER_LINEAR) if m_proxy.shape[:2] != shape else m_proxy)
            self._images, self.source_frames = frames, source_frames
            self._emit_map(m, (0, 0, shape[1], shape[0]), ())
            return

        spec = get_fusion(self._method)
        if spec.depth is not None and spec.depth.streaming_sources and not has_alpha and self.alignment == "none":
            images, transparent = list(frames), None
        else:
            snapshots = materialize_frames(
                frames, should_cancel=lambda: self._cancelled,
                thread_count=self.registration_settings.get("thread_count", 0),
                resource_preference=self.registration_settings.get("resource_preference", RESOURCE_PREFERENCE_DEFAULT),
            )
            if len(snapshots) != len(frames) or not snapshots:
                raise ValueError("Depth input frames are incomplete")
            if any(not isinstance(img, np.ndarray) or img.shape != orig.shape or img.dtype != orig.dtype
                   or img.shape[:2] != shape for orig, img in zip(frames, snapshots)):
                raise ValueError("Depth input frame shape or bit depth changed")
            if source_frames:
                from dataclasses import replace

                self._validate_metadata_lengths(len(snapshots), source_frames)
                source_frames = tuple(replace(frame, image=image) for frame, image in zip(source_frames, snapshots))
            elif self.alignment != "none":
                source_frames = self._default_aligned_source_frames(snapshots)
            self._validate_metadata_lengths(len(snapshots), source_frames)
            self._images, self.source_frames = snapshots, source_frames
            from core.transparency import crop_transparent_stack

            images, transparent = crop_transparent_stack(snapshots, lambda: self._cancelled)
        m = self._compute_focus(images)
        rect = (0, 0, shape[1], shape[0])
        if transparent is not None:
            from core.render_context import store_rendered_focus

            m, rect = store_rendered_focus(m, 1, shape, transparent=transparent, should_cancel=lambda: self._cancelled)
        if not isinstance(m, np.ndarray) or m.shape != shape:
            raise ValueError("Depth result does not match the input frame domain")
        self._emit_map(m, rect, source_frames)

    def _emit_map(self, index, valid_rect, source_frames):
        from core.depth_map import DepthMapCancelled

        x, y, width, height = valid_rect
        if valid_rect != (0, 0, index.shape[1], index.shape[0]):
            from core.frame_storage import create_frame

            mask = create_frame(index.shape, np.bool_)
            mask[...] = False
            region = np.s_[y:y + height, x:x + width]
            mask[region] = True if self.valid_mask is None else self.valid_mask[region]
            self.valid_mask = mask
        for frame in source_frames:
            if self._cancelled:
                raise DepthMapCancelled()
            if (valid := frame.valid_mask(should_cancel=lambda: self._cancelled)) is not None:
                if self.valid_mask is None:
                    self.valid_mask = valid
                else:
                    np.logical_and(self.valid_mask, valid, out=self.valid_mask)
        if self._cancelled:
            raise DepthMapCancelled()
        self.ok.emit(index)


def _depth_color_pixels(index, mask, options, values=None):
    from core.depth_map import smooth_index_map
    from utils.image_utils import to_display_uint8

    if values is None:
        values = smooth_index_map(index, options["smooth"])
        if mask is not None:
            values = np.where(mask, values, np.nan)
    colored = cmap.colorize(values, options["colormap"], invert=options["invert"],
                            gamma=options["gamma"], custom_stops=options["stops"])
    base = options.get("overlay")
    if base is None or base.shape[:2] != colored.shape[:2]:
        return colored
    if (metadata := options.get("overlay_metadata")) is not None and base.dtype == np.uint16 and base.ndim == 3 and base.shape[2] == 3:
        from utils.linear_dng import develop_linear
        base = develop_linear(base, metadata)
    elif metadata is None:
        from core.raw_look import finish_raw_look
        base = finish_raw_look(base, options.get("overlay_profile", b""))
    base_u8 = to_display_uint8(base[:, :, :3] if base.ndim == 3 and base.shape[2] == 4 else base)
    base_u8 = cv2.cvtColor(base_u8, cv2.COLOR_GRAY2BGR) if base_u8.ndim == 2 else base_u8
    op, out = float(options["opacity"]), np.empty_like(base_u8)
    for y0 in range(0, base_u8.shape[0], 256):
        s = slice(y0, y0 + 256)
        blended = np.clip(base_u8[s].astype(np.float32) * (1.0 - op) + colored[s].astype(np.float32) * op, 0, 255).astype(np.uint8)
        out[s] = np.where(mask[s, :, None], blended, base_u8[s]) if mask is not None else blended
    return out


def _stereo_color_texture(index, mask, options, size=None):
    if size is not None and size != (index.shape[1], index.shape[0]):
        index, mask, overlay = _downsample_depth_inputs(index, mask, options["overlay"], size[0], size[1])
        if options["overlay"] is not None:
            options = {**options, "overlay": overlay}
    return _depth_color_pixels(index, mask, options)


class DepthVisualWorker(_BaseWorker):
    def __init__(self, snapshot, cache, parent=None):
        super().__init__(parent)
        self.snapshot, self.cache = snapshot, dict(cache)

    def _checkpoint(self):
        if self.isInterruptionRequested():
            raise InterruptedError("cancelled")

    def _cached(self, name, key, compute):
        if self.cache.get(name + "_key") != key:
            self.cache[name] = compute()
            self.cache[name + "_key"] = key
        self._checkpoint()
        return self.cache[name]

    def _smoothed(self, cache_name, key, index, mask, strength):
        from core.depth_map import smooth_index_map

        def _compute():
            smoothed = smooth_index_map(index, strength)
            return np.where(mask, smoothed, np.nan) if mask is not None else smoothed

        return self._cached(cache_name, key, _compute)

    def _map_preview(self):
        from core.resource_policy import require_memory

        s = self.snapshot
        index, mask, opts = s["index"], s["mask"], dict(s["color"])
        height, width = index.shape
        scale = min(s["preview_size"][0] / width, s["preview_size"][1] / height, 1.0)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        retained = sum(v.nbytes for v in self.cache.values() if isinstance(v, np.ndarray))
        require_memory(retained + w * h * 96)
        self._checkpoint()
        work_index, work_mask, work_overlay = _downsample_depth_inputs(index, mask, opts["overlay"], w, h)
        if work_overlay is not None or (h, w) != (height, width):
            opts["overlay"] = work_overlay
        strength = max(1, int(opts["smooth"] * scale)) if opts["smooth"] > 0 and scale < 1.0 else int(opts["smooth"])
        values = self._smoothed("map_smooth", (s.get("map_key"), id(mask), w, h, strength),
                                work_index, work_mask, strength)
        return _depth_color_pixels(values, work_mask, opts, values)

    def run(self):
        from core.resource_policy import heavy_job, require_memory
        from utils.image_utils import to_display_uint8
        from utils.mesh_export import build_height_field, physical_depth

        try:
            if self.snapshot["map_only"]:
                if self.snapshot["color"]["smooth"]:
                    with heavy_job(self.isInterruptionRequested):
                        preview = self._map_preview()
                else:
                    preview = self._map_preview()
                if preview is not None and not self.isInterruptionRequested():
                    self.ok.emit({"preview": preview, "cache": self.cache})
                return
            with heavy_job(self.isInterruptionRequested):
                s = self.snapshot
                index, mask, opts = s["index"], s["mask"], dict(s["color"])
                height, width = index.shape[:2]
                tw, th = s["preview_size"]
                work_scale = min(1.0, max(int(s["mesh_size"]), int(tw), int(th), 1024) / float(max(height, width, 1)))
                ww, wh = ((max(2, int(round(width * work_scale))), max(2, int(round(height * work_scale))))
                          if work_scale < 1.0 else (width, height))
                work_index, work_mask, opts["overlay"] = _downsample_depth_inputs(index, mask, opts["overlay"], ww, wh)
                retained = sum(v.nbytes for v in self.cache.values() if isinstance(v, np.ndarray))
                tex_src = s["texture"]
                ts = getattr(tex_src, "shape", (wh, ww)) if (not s["texture_color"] and tex_src is not None) else (0, 0)
                require_memory(retained + ww * wh * 72 + min(int(ts[0]) * int(ts[1]), 4096 * 4096) * 9)

                smooth_key = (s["map_key"], id(mask), ww, wh, opts["smooth"])
                values = self._smoothed("smooth", smooth_key, work_index, work_mask, opts["smooth"])

                def develop(image, metadata, key):
                    if image is None or metadata is None:
                        return image
                    from utils.linear_dng import develop_linear
                    return self._cached(key, (s[key + "_identity"], id(metadata), getattr(image, "shape", ())),
                                        lambda: develop_linear(image, metadata))

                overlay = opts["overlay"]
                if (overlay is not None and opts["overlay_metadata"] is not None
                        and overlay.dtype == np.uint16 and overlay.ndim == 3 and overlay.shape[2] == 3):
                    opts["overlay"] = develop(overlay, opts["overlay_metadata"], "overlay")
                    opts["overlay_metadata"], opts["overlay_profile"] = None, b""
                color_key = (smooth_key, opts["colormap"], repr(opts["stops"]), opts["invert"], opts["gamma"],
                             s["overlay_identity"], id(s["color"]["overlay_metadata"]), opts["opacity"])
                color = self._cached("color", color_key, lambda: _depth_color_pixels(work_index, work_mask, opts, values))
                mesh_error = ""
                try:
                    mesh_key = (smooth_key, s["physical"], s["z_enabled"], s["indices"], s["z0"], s["step"],
                                s["direction"], s["pixel_size"], opts["invert"], s["mesh_size"])

                    def mesh():
                        if s["physical"]:
                            if (not s["z_enabled"] or s["pixel_size"] is None
                                    or not np.isfinite(s["pixel_size"]) or s["pixel_size"] <= 0):
                                raise ValueError(trans.t("depth_physical_missing"))
                            height_m, _ = physical_depth(values, s["indices"], s["z0"], s["step"], s["direction"])
                            height_m = -height_m if opts["invert"] else height_m
                        else:
                            height_m = 1.0 - values if opts["invert"] else values
                        return build_height_field(height_m, s["mesh_size"])

                    mesh_height = self._cached("mesh", mesh_key, mesh)
                    if s["texture_color"]:
                        texture = cmap.colorize(values, opts["colormap"], invert=opts["invert"],
                                                gamma=opts["gamma"], custom_stops=opts["stops"])
                    else:
                        from core.source_frames import resolve_frame

                        texture = resolve_frame(s["texture"], should_cancel=self.isInterruptionRequested) if s["texture"] is not None else None
                        if texture is None or texture.shape[:2] != (height, width):
                            raise ValueError(trans.t("depth_texture_unavailable"))
                        tex_cap = max(512, int(s["mesh_size"]))
                        if max(texture.shape[:2]) > tex_cap:
                            tex_scale = float(tex_cap) / float(max(texture.shape[:2]))
                            texture = cv2.resize(
                                texture, (max(2, int(round(texture.shape[1] * tex_scale))),
                                          max(2, int(round(texture.shape[0] * tex_scale)))),
                                interpolation=cv2.INTER_AREA,
                            )
                        texture = develop(texture, s["texture_metadata"], "texture")
                        if s["texture_metadata"] is None:
                            from core.raw_look import finish_raw_look
                            texture = finish_raw_look(texture, s.get("texture_profile", b""))
                    if texture is None or texture.size == 0:
                        raise ValueError(trans.t("depth_texture_unavailable"))
                    texture = to_display_uint8(texture)
                    if texture.ndim == 2:
                        texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
                    elif texture.shape[2] == 4:
                        texture = texture[:, :, :3]
                    preview_height = (mesh_height / (max(height - 1, width - 1) * s["pixel_size"])
                                      if s["physical"] else mesh_height)
                    tex = cv2.resize(texture, (preview_height.shape[1], preview_height.shape[0]),
                                     interpolation=cv2.INTER_AREA)
                except InterruptedError:
                    raise
                except Exception as exc:
                    mesh_error = str(exc)
                    mesh_height = texture = preview_height = tex = None
                self._checkpoint()
                ch, cw = color.shape[:2]
                scale = min(tw / cw, th / ch, 1.0)
                preview = (cv2.resize(color, (max(1, int(cw * scale)), max(1, int(ch * scale))),
                                      interpolation=cv2.INTER_AREA) if scale < 1.0 else color)
                self._checkpoint()
                self.ok.emit({
                    "cache": self.cache, "preview": preview, "mesh": mesh_height, "texture": texture,
                    "surface": preview_height, "surface_texture": tex, "error": mesh_error,
                    "extent": (height - 1, width - 1), "relief": 1.0 if s["physical"] else s["relief"],
                })
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))
