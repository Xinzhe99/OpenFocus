"""Depth-map viewer/exporter with pseudo-color customization.

Computes a focus-position map with the selected algorithm's own activity
measure (core.depth_map), previews it colorized, and exports visualizations,
frame indices, or an image assembled from the selected source frames. Custom
color schemes are interpolated from user color stops and persisted in QSettings.
"""
import hashlib
import json
import os
from functools import partial

import cv2
import numpy as np
from PyQt6.QtCore import QLocale, QPointF, QRectF, QSignalBlocker, QSize, QThread, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap, QPolygonF
from utils.design_tokens import SPACE, palette
from utils.file_dialogs import FileDialog
from utils.file_modes import apply_destination_mode
from PyQt6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QFrame,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QMessageBox,
    QTabWidget,
    QSlider,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from controllers.output_manager import workspace_fusions
from core.algorithms import (FUSION_DEFAULT, alignment_steps, depth_algorithms, get_fusion, registration_parameter_specs,
    registration_algorithms, resolve_fusion_parameters, desktop_registration_parameters)
from core.depth_measurement import DepthCalibration, DepthProfile, measure_step, sample_profile
from core.experimental import alignment_is_experimental, experimental_enabled
from dialogs.depth_measurement import (DepthMeasurementCanvas, DepthMeasurementCoordinates,
    DepthMeasurementWorker, DepthProfilePlot, write_measurement_csv)
from locales import trans
from locales.depth_measurement_i18n import measurement_text
from ui.algorithm_combo import apply_method_availability, selected_item_enabled
from ui.algorithm_parameters import AlgorithmParameterPanel
from ui.context_help import register_help_target
from widgets.flow_layout import FlowPanel
from widgets.stepper import StepperSpinBox
from widgets.workspace import WorkspaceSplitter, bind_fullscreen_button
from utils import colormap as cmap
from utils.image_utils import imwrite_auto
from utils.settings_store import get_settings, image_save_dir, remember_image_save
from utils.logging_setup import frame_details, log_action, log_operation
from utils.platform_utils import configure_native_worker_stack
from utils.layered_tiff import protect_sources, source_paths

_DEFAULT_METHOD_COLORMAP = "turbo"


def _draw_depth_export_pixmap(kind: str, color_hex: str) -> QPixmap:
    """Render a crisp 16x16 (@2x) monochrome vector icon for depth export buttons."""
    pm = QPixmap(32, 32)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    col = QColor(color_hex)
    pen = QPen(col, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    if kind == "color":
        for x, y in ((2.5, 2.5), (9.0, 2.5), (2.5, 9.0), (9.0, 9.0)):
            painter.drawRoundedRect(QRectF(x, y, 4.5, 4.5), 1.0, 1.0)
        painter.setBrush(col)
        painter.drawRoundedRect(QRectF(9.0, 2.5, 4.5, 4.5), 1.0, 1.0)
    elif kind == "raw":
        for x, top in ((3.0, 9.0), (6.3, 5.5), (9.6, 3.0), (12.9, 7.0)):
            painter.drawLine(QPointF(x, 13.0), QPointF(x, top))
    elif kind == "indices":
        for dy in (0.0, 3.3, 6.6):
            painter.drawLine(QPointF(3.0, 5.2 + dy), QPointF(8.0, 2.7 + dy))
            painter.drawLine(QPointF(8.0, 2.7 + dy), QPointF(13.0, 5.2 + dy))
            if dy == 0.0:
                painter.drawLine(QPointF(13.0, 5.2), QPointF(8.0, 7.7))
                painter.drawLine(QPointF(8.0, 7.7), QPointF(3.0, 5.2))
    elif kind == "render":
        painter.drawRoundedRect(QRectF(2.2, 2.8, 11.6, 10.4), 1.5, 1.5)
        painter.drawLine(QPointF(3.8, 11.4), QPointF(6.8, 7.8))
        painter.drawLine(QPointF(6.8, 7.8), QPointF(9.2, 10.0))
        painter.drawLine(QPointF(9.2, 10.0), QPointF(11.0, 8.2))
        painter.drawLine(QPointF(11.0, 8.2), QPointF(12.6, 11.4))
    elif kind == "contrast":
        painter.drawEllipse(QRectF(2.5, 2.5, 11.0, 11.0))
        painter.setBrush(col)
        painter.drawPie(QRectF(2.5, 2.5, 11.0, 11.0), 90 * 16, 180 * 16)
    elif kind == "physical":
        painter.drawLine(QPointF(5.5, 2.5), QPointF(5.5, 13.5))
        for y, w in ((3.5, 4.0), (6.5, 2.5), (9.5, 4.0), (12.5, 2.5)):
            painter.drawLine(QPointF(5.5, y), QPointF(5.5 + w, y))
        painter.drawLine(QPointF(12.2, 3.0), QPointF(12.2, 13.0))
        painter.drawLine(QPointF(10.5, 4.7), QPointF(12.2, 3.0))
        painter.drawLine(QPointF(13.9, 4.7), QPointF(12.2, 3.0))
    elif kind == "mesh3d":
        painter.drawPolygon(QPolygonF([
            QPointF(8.0, 2.0), QPointF(13.4, 5.0), QPointF(13.4, 11.0),
            QPointF(8.0, 14.0), QPointF(2.6, 11.0), QPointF(2.6, 5.0),
        ]))
        painter.drawLine(QPointF(8.0, 8.0), QPointF(8.0, 14.0))
        painter.drawLine(QPointF(8.0, 8.0), QPointF(2.6, 5.0))
        painter.drawLine(QPointF(8.0, 8.0), QPointF(13.4, 5.0))
    elif kind == "html3d":
        painter.drawEllipse(QRectF(2.4, 2.4, 11.2, 11.2))
        painter.drawEllipse(QRectF(5.2, 2.4, 5.6, 11.2))
        painter.drawLine(QPointF(2.6, 8.0), QPointF(13.4, 8.0))

    painter.end()
    return pm


def _make_depth_export_icon(kind: str, theme: str = "light") -> QIcon:
    """Build Normal/Disabled monochrome QIcon consistent with active theme tokens."""
    t = palette(theme if theme in ("light", "dark", "gray") else "light")
    icon = QIcon()
    icon.addPixmap(_draw_depth_export_pixmap(kind, t["text"]), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_draw_depth_export_pixmap(kind, t["textFaint"]), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


# 对话框关闭时仍在跑的 worker 放这里保活：QThread 对象被销毁而线程仍在
# 运行会直接 abort 整个进程（AI 推理可达数分钟，用户关窗很正常）。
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

    # Connect before observing completion: the thread may finish at any point
    # during detach. Both paths may fire, so release must be idempotent.
    worker.finished.connect(release)
    worker.cancel()
    if not worker.isRunning():
        release()


class DepthWorker(QThread):
    progress = pyqtSignal(int, int)
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, images, method, use_gpu, parameters=None, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self._images = images
        self._method = method
        self._use_gpu = use_gpu
        self.parameters = resolve_fusion_parameters(method, parameters, depth=True)
        self._cancelled = False
        self.source_frames = ()
        self.valid_mask = None
        self.rendered_depth = None
        self.alignment = "none"
        self.registration_settings = {}
        self.reverse_order = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        from core.resource_policy import heavy_job
        from core.registration import RegistrationCancelled
        from core.depth_map import DepthMapCancelled
        if self.rendered_depth is not None:
            depth = self.rendered_depth
            with log_operation('depth_map.reuse', method=self._method, parameters=self.parameters,
                               context=self.context.context_id, shape=list(depth.index.shape),
                               source_indices=self.source_indices, roi=self.context.roi_rect,
                               alignment=self.context.alignment, reverse_order=self.reverse_order) as operation:
                try:
                    if depth.reverse_order:
                        self._images = list(reversed(self._images))
                    self.valid_mask = depth.valid_mask
                    self._emit_map(depth.index, depth.valid_rect, ())
                except DepthMapCancelled:
                    operation.cancel()
                    self.failed.emit('cancelled')
                except Exception as exc:
                    operation.fail()
                    self.failed.emit(str(exc))
            return
        with log_operation("depth_map", method=self._method, parameters=self.parameters,
                           use_gpu=self._use_gpu, registration=self.alignment,
                           registration_parameters=self.registration_settings,
                           reverse_order=self.reverse_order,
                           **frame_details(self._images)) as operation:
            try:
                with heavy_job(lambda: self._cancelled):
                    try:
                        self._run_admitted()
                    except (DepthMapCancelled, RegistrationCancelled):
                        operation.cancel()
                        self.failed.emit("cancelled")
                    except Exception as exc:
                        operation.fail()
                        self.failed.emit(str(exc))
            except (DepthMapCancelled, RegistrationCancelled):
                operation.cancel()
                self.failed.emit("cancelled")
            except Exception as exc:
                operation.fail()
                self.failed.emit(str(exc))

    def _build_proxy_frames(self, frames, shape, edge=1536):
        """Build bounded display/depth proxy frames from true sensor/image pixels."""
        from core.aligned_previews import can_preview, registered_preview
        from core.render_context import _SourceRegion, _sample_source_region
        from core.source_frames import (
            ProcessedFrame,
            SourceFrame as LazySourceFrame,
            _small,
            resolve_frame,
            validate_frame_source,
            without_source_cache_growth,
        )

        proxies = []
        h, w = shape
        scale = min(1.0, float(edge) / float(max(h, w, 1)))
        target_size = (max(2, int(round(w * scale))), max(2, int(round(h * scale))))

        def _decode_sensor_proxy(root, regions):
            # Never read embedded JPEG previews for depth estimation: embedded
            # thumbs can diverge in sharpness/content from the real image data.
            from core.depth_map import DepthMapCancelled
            from core.image_loader import is_raw_source
            from core.resource_policy import ResourceLimitError, raw_decode_bytes, raw_sensor_shape, require_memory

            root_path = getattr(root, "path", None)
            if (
                root_path is not None
                and is_raw_source(root_path)
                and getattr(root, "linear_metadata", None) is None
                and not getattr(root, "page", 0)
                and not getattr(root, "transforms", ())
                and scale <= 0.5
            ):
                import rawpy
                from core.raw_develop import (
                    build_rawpy_postprocess_kwargs,
                    load_raw_develop_settings,
                    open_raw_with_dng_fallback,
                )

                cfg = load_raw_develop_settings()
                try:
                    with open_raw_with_dng_fallback(str(root_path), cfg, rawpy_module=rawpy) as (raw, opened):
                        sizes = raw.sizes
                        sensor_height, sensor_width = raw_sensor_shape(sizes)
                        rw, rh = sizes.width, sizes.height
                        aspect = float(getattr(sizes, "pixel_aspect", 1.0) or 1.0)
                        if aspect < 1.0:
                            rh = round(rh / aspect)
                        elif aspect > 1.0:
                            rw = round(rw * aspect)
                        if sizes.flip in (4, 5, 6, 7):
                            rw, rh = rh, rw
                        out_bytes = max(1, int(rw * scale)) * max(1, int(rh * scale)) * 3
                        require_memory(raw_decode_bytes(sensor_width, sensor_height, out_bytes, os.path.getsize(opened)))
                        if self._cancelled:
                            raise DepthMapCancelled()
                        raw.unpack()
                        cam_wb = getattr(raw, "camera_whitebalance", None) if cfg.wb_mode == "custom" else None
                        kwargs = build_rawpy_postprocess_kwargs(
                            cfg, bps=8, half_size=True, camera_wb=cam_wb, rawpy_module=rawpy
                        )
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
                pixels = _sample_source_region(
                    pixels, region.source.shape, *region.region
                )
            small = _small(pixels, edge)
            del pixels
            return small, is_display

        with without_source_cache_growth():
            for item in frames:
                if self._cancelled:
                    from core.depth_map import DepthMapCancelled
                    raise DepthMapCancelled()
                img = None
                root = item
                while isinstance(root, ProcessedFrame):
                    root = root.source
                regions = []
                while isinstance(root, _SourceRegion):
                    regions.append(root)
                    root = root.source
                if isinstance(root, LazySourceFrame) and (
                    not isinstance(item, ProcessedFrame) or can_preview(item)
                ):
                    validate_frame_source(item)
                    source_capture = _decode_sensor_proxy(root, regions)
                    if isinstance(item, ProcessedFrame):
                        preview = registered_preview(
                            item,
                            should_cancel=lambda: self._cancelled,
                            captured_only=True,
                            edge=edge,
                            source_capture=source_capture,
                        )
                        if preview is not None:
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

    def _run_admitted(self):
        from core.algorithms import get_fusion
        from core.depth_map import DepthMapCancelled, compute_focus_index
        from core.render_context import _alignment_valid_mask
        from core.source_frames import materialize_frames
        frames = self._images
        source_frames = self.source_frames
        if self.alignment != "none":
            from core.compare_worker import align_frames
            from core.workers import _ordered_openfocus_registration
            reverse_registration = _ordered_openfocus_registration(
                self.alignment, self._method, 'desc' if self.reverse_order else 'asc')
            frames = align_frames(frames, self.alignment,
                self.registration_settings, lambda: self._cancelled,
                reverse_registration=reverse_registration)
            if frames is None:
                raise DepthMapCancelled()
            source_frames = ()
        if self.reverse_order:
            frames = list(reversed(frames))
            source_frames = tuple(reversed(source_frames))
        if not frames:
            raise ValueError('Depth input frames are incomplete')
        shape = frames[0].shape[:2]
        dtype0 = frames[0].dtype
        for frame in frames:
            if frame.shape[:2] != shape or frame.dtype != dtype0:
                raise ValueError('Depth input frame shape or bit depth changed')

        has_alpha = any(len(getattr(f, 'shape', ())) == 3 and f.shape[2] == 4 for f in frames)
        has_lazy = any(not isinstance(f, np.ndarray) for f in frames)
        total_bytes = sum(int(getattr(f, 'nbytes', 0)) for f in frames)
        use_proxy = has_lazy and not has_alpha and (max(shape) > 1536 or total_bytes > 256 * 1024 * 1024)
        if use_proxy:
            proxy_images = self._build_proxy_frames(frames, shape, edge=1536)
            if source_frames and len(source_frames) != len(proxy_images):
                raise ValueError('Depth input frame metadata is incomplete')
            for attribute in ('source_indices', 'source_names'):
                values = getattr(self, attribute, None)
                if values is not None and len(values) != len(proxy_images):
                    raise ValueError('Depth input frame metadata is incomplete')
            mask_flags = (
                [bool(getattr(sf, 'aligned', False)) for sf in source_frames]
                if source_frames
                else [self.alignment != 'none'] * len(proxy_images)
            )
            for need_mask, proxy in zip(mask_flags, proxy_images):
                if need_mask:
                    vm = _alignment_valid_mask(proxy, should_cancel=lambda: self._cancelled)
                    if vm is not None:
                        full_vm = cv2.resize(
                            vm.astype(np.uint8), (shape[1], shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        ) > 0
                        if self.valid_mask is None:
                            self.valid_mask = full_vm
                        else:
                            np.logical_and(self.valid_mask, full_vm, out=self.valid_mask)
            if not source_frames and self.alignment != 'none':
                from core.render_context import SourceFrame as CtxSourceFrame
                source_frames = tuple(
                    CtxSourceFrame(
                        str(len(proxy_images) - 1 - i if self.reverse_order else i),
                        '', proxy, aligned=True,
                    )
                    for i, proxy in enumerate(proxy_images)
                )
            m_proxy = compute_focus_index(
                proxy_images, self._method,
                parameters=self.parameters, use_gpu=self._use_gpu,
                progress_callback=lambda i, n: self.progress.emit(i, n),
                should_cancel=lambda: self._cancelled,
                thread_count=self.registration_settings.get("thread_count", 0),
                resource_preference=self.registration_settings.get("resource_preference", "balanced"),
            )
            if m_proxy.shape[:2] != shape:
                m = cv2.resize(
                    np.asarray(m_proxy, dtype=np.float32),
                    (shape[1], shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                m = m_proxy
            rect = (0, 0, shape[1], shape[0])
            self._images = frames
            self.source_frames = source_frames
            self._emit_map(m, rect, ())
            return

        spec = get_fusion(self._method)
        if spec.depth is not None and spec.depth.streaming_sources and not has_alpha and self.alignment == 'none':
            images = list(frames)
            transparent = None
        else:
            snapshots = materialize_frames(frames, should_cancel=lambda: self._cancelled,
                thread_count=self.registration_settings.get('thread_count', 0),
                resource_preference=self.registration_settings.get('resource_preference', 'balanced'))
            if len(snapshots) != len(frames) or not snapshots:
                raise ValueError('Depth input frames are incomplete')
            for original, image in zip(frames, snapshots):
                if (not isinstance(image, np.ndarray) or image.shape != original.shape
                        or image.dtype != original.dtype or image.shape[:2] != shape):
                    raise ValueError('Depth input frame shape or bit depth changed')
            if source_frames:
                if len(source_frames) != len(snapshots):
                    raise ValueError('Depth input frame metadata is incomplete')
                from dataclasses import replace
                source_frames = tuple(replace(frame, image=image)
                                      for frame, image in zip(source_frames, snapshots))
            elif self.alignment != 'none':
                from core.render_context import SourceFrame
                source_frames = tuple(SourceFrame(str(len(snapshots) - 1 - i if self.reverse_order else i),
                                                  '', image, aligned=True)
                                      for i, image in enumerate(snapshots))
            for attribute in ('source_indices', 'source_names'):
                values = getattr(self, attribute, None)
                if values is not None and len(values) != len(snapshots):
                    raise ValueError('Depth input frame metadata is incomplete')
            self._images = snapshots
            self.source_frames = source_frames
            from core.transparency import crop_transparent_stack
            images, transparent = crop_transparent_stack(snapshots, lambda: self._cancelled)
        m = compute_focus_index(
            images, self._method,
            parameters=self.parameters, use_gpu=self._use_gpu,
            progress_callback=lambda i, n: self.progress.emit(i, n),
            should_cancel=lambda: self._cancelled,
            thread_count=self.registration_settings.get("thread_count", 0),
            resource_preference=self.registration_settings.get("resource_preference", "balanced"),
        )
        rect = (0, 0, shape[1], shape[0])
        if transparent is not None:
            from core.render_context import store_rendered_focus
            m, rect = store_rendered_focus(m, 1, shape, transparent=transparent,
                                            should_cancel=lambda: self._cancelled)
        if not isinstance(m, np.ndarray) or m.shape != shape:
            raise ValueError('Depth result does not match the input frame domain')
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
            valid = frame.valid_mask(should_cancel=lambda: self._cancelled)
            if valid is not None:
                if self.valid_mask is None:
                    self.valid_mask = valid
                else:
                    np.logical_and(self.valid_mask, valid, out=self.valid_mask)
        if self._cancelled:
            raise DepthMapCancelled()
        self.ok.emit(index)


class MeshExportWorker(QThread):
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path, index, texture, options, parent=None, *, stl=False):
        super().__init__(parent)
        self.path, self.index, self.texture, self.options = path, index, texture, options
        self.stl = stl
        self.source_paths = ()

    def cancel(self):
        self.requestInterruption()

    def run(self):
        from utils.mesh_export import (MeshExportCancelled, export_obj, export_stl,
                                       inspect_obj_targets, inspect_stl_target)
        try:
            authorization = self.options.get('authorization')
            if authorization is None:
                inspect_targets = inspect_stl_target if self.stl else inspect_obj_targets
                authorization = inspect_targets(self.path)
            protect_sources(authorization[0], self.source_paths)
            options = {**self.options, 'authorization': authorization,
                       'should_cancel': self.isInterruptionRequested}
            if self.stl:
                self.ok.emit(export_stl(self.path, self.index, **options))
            else:
                self.ok.emit(export_obj(self.path, self.index, self.texture, **options))
        except MeshExportCancelled:
            self.failed.emit("cancelled")
        except Exception as exc:
            self.failed.emit(str(exc))


class Stereo3DExportWorker(QThread):
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path, texture, depth_index, kind, options, source_paths=(), parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.path = path
        self.texture = texture
        self.depth_index = depth_index
        self.kind = kind  # "anaglyph" or "stereo_pair"
        self.options = dict(options)
        self.source_paths = tuple(source_paths)

    def cancel(self):
        self.requestInterruption()

    def run(self):
        from core.stereo_3d_export import render_anaglyph, render_stereo_pair
        try:
            protect_sources((self.path,), self.source_paths)
            if self.isInterruptionRequested():
                self.failed.emit("cancelled")
                return
            texture = self.texture() if callable(self.texture) else self.texture
            if self.isInterruptionRequested():
                self.failed.emit("cancelled")
                return
            if self.kind == "anaglyph":
                pixels = render_anaglyph(texture, self.depth_index, **self.options)
            else:
                pixels = render_stereo_pair(texture, self.depth_index, **self.options)
            if self.isInterruptionRequested():
                self.failed.emit("cancelled")
                return
            protect_sources((self.path,), self.source_paths)
            if not imwrite_auto(self.path, pixels, should_cancel=self.isInterruptionRequested):
                raise OSError(trans.t("msg_save_failed_text"))
            self.ok.emit({"files": [self.path]})
        except Exception as exc:
            self.failed.emit("cancelled" if self.isInterruptionRequested() else str(exc))


class TurntableExportWorker(QThread):
    progress = pyqtSignal(int, int)
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path, height_field, texture, extent, colormap_lut, options, source_paths=(), parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.path = path
        self.height_field = height_field
        self.texture = texture
        self.extent = extent
        self.colormap_lut = colormap_lut
        self.options = options
        self.source_paths = tuple(source_paths)

    def cancel(self):
        self.requestInterruption()

    def run(self):
        from core.stereo_3d_export import Stereo3DExportCancelled, export_turntable_video
        try:
            written = export_turntable_video(
                self.path,
                self.height_field,
                self.texture,
                extent=self.extent,
                colormap_lut=self.colormap_lut,
                options=self.options,
                protected_sources=self.source_paths,
                strict_container=True,
                progress_callback=lambda i, n: self.progress.emit(i, n),
                should_cancel=self.isInterruptionRequested,
            )
            self.ok.emit({"files": [written]})
        except Stereo3DExportCancelled:
            self.failed.emit("cancelled")
        except Exception as exc:
            self.failed.emit("cancelled" if self.isInterruptionRequested() else str(exc))


class Html3DExportWorker(QThread):
    progress = pyqtSignal(int, int)
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path, height_field, texture, extent, colormap_lut, options, source_paths=(), parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.path = path
        self.height_field = height_field
        self.texture = texture
        self.extent = extent
        self.colormap_lut = colormap_lut
        self.options = options
        self.source_paths = tuple(source_paths)

    def cancel(self):
        self.requestInterruption()

    def run(self):
        from core.html_3d_export import Html3DExportCancelled, export_html_3d
        try:
            protect_sources((self.path,), self.source_paths)
            result = export_html_3d(
                self.path,
                self.height_field,
                self.texture,
                extent=self.extent,
                depth_lut_bgr=self.colormap_lut,
                options=self.options,
                overwrite=True,
                source_paths=self.source_paths,
                progress_callback=lambda i, n: self.progress.emit(i, n),
                should_cancel=self.isInterruptionRequested,
            )
            self.ok.emit(result)
        except Html3DExportCancelled:
            self.failed.emit("cancelled")
        except Exception as exc:
            self.failed.emit("cancelled" if self.isInterruptionRequested() else str(exc))


class DepthProductExportWorker(QThread):
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path, index, frames, valid_mask, context, metadata, profile, render,
                 linear_dng_metadata=None, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.path, self.index, self.frames = path, index, frames
        self.valid_mask, self.context, self.metadata = valid_mask, context, metadata
        self.profile, self.render = profile, render
        self.linear_dng_metadata = linear_dng_metadata
        self.source_paths = ()

    def cancel(self):
        self.requestInterruption()

    def run(self):
        import tempfile
        from core.depth_products import estimate_indices, render_indices
        from core.resource_policy import heavy_job, require_memory
        part = None
        try:
            protect_sources((self.path,), self.source_paths)
            with heavy_job(self.isInterruptionRequested):
                height, width = self.index.shape
                context = self.context
                full_height, full_width = ((context.height, context.width)
                                           if context is not None and context.roi_mode == "paste"
                                           else (height, width))
                channels = int(np.prod(self.frames[0].shape[2:])) if self.render else 1
                itemsize = (2 if not self.render or any(frame.dtype == np.uint16
                            for frame in self.frames) else 1)
                full_bytes = full_height * full_width * channels * itemsize
                # Include the index, ROI output, full canvas and the writer's
                # contiguous pixels, encoded TIFF and intermediate byte strings.
                development_bytes = (min(height, 128) * width * 86
                                     if self.render and self.linear_dng_metadata is not None else 0)
                require_memory(height * width * (2 + channels * itemsize)
                               + 6 * full_bytes + min(height, 128) * width * (24 + 4 * channels)
                               + development_bytes)
                indices = estimate_indices(self.index, len(self.frames), self.valid_mask,
                                           self.isInterruptionRequested)
                if self.render:
                    frames = self.frames
                    if any(not isinstance(frame, np.ndarray) for frame in frames):
                        from core.source_frames import materialize_frames
                        frames = materialize_frames(frames, self.isInterruptionRequested)
                    pixels = render_indices(indices, frames, self.isInterruptionRequested)
                else:
                    pixels = indices
                if self.render and self.linear_dng_metadata is not None:
                    from utils.linear_dng import develop_linear
                    for y in range(0, height, 128):
                        if self.isInterruptionRequested():
                            self.failed.emit("cancelled")
                            return
                        pixels[y:y + 128] = develop_linear(pixels[y:y + 128], self.linear_dng_metadata)
                context = self.context
                if context is not None and context.roi_mode == "paste":
                    frame = context.frames[0]
                    full = np.zeros((context.height, context.width) + pixels.shape[2:], dtype=pixels.dtype)
                    full[frame.offset_y:frame.offset_y + pixels.shape[0],
                         frame.offset_x:frame.offset_x + pixels.shape[1]] = pixels
                    pixels = full
                if self.isInterruptionRequested():
                    self.failed.emit("cancelled")
                    return
                fd, part = tempfile.mkstemp(suffix=".tif", dir=os.path.dirname(os.path.abspath(self.path)))
                os.close(fd)
                exif = b""
                if not self.render:
                    from PIL import Image
                    description = Image.Exif()
                    description[270] = json.dumps(self.metadata, ensure_ascii=True, allow_nan=False)
                    exif = description.tobytes()
                if not imwrite_auto(part, pixels, exif=exif,
                                    icc_profile=self.profile if self.render else b'',
                                    should_cancel=self.isInterruptionRequested):
                    raise OSError(trans.t("msg_save_failed_text"))
                if self.isInterruptionRequested():
                    self.failed.emit("cancelled")
                    return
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



def _depth_color_pixels(index, mask, options, values=None):
    from core.depth_map import smooth_index_map
    from utils.image_utils import to_display_uint8
    if values is None:
        values = smooth_index_map(index, options['smooth'])
        if mask is not None:
            values = np.where(mask, values, np.nan)
    colored = cmap.colorize(values, options['colormap'], invert=options['invert'],
                            gamma=options['gamma'], custom_stops=options['stops'])
    base = options.get('overlay')
    if base is None or base.shape[:2] != colored.shape[:2]:
        return colored
    metadata = options.get('overlay_metadata')
    if metadata is not None and base.dtype == np.uint16 and base.ndim == 3 and base.shape[2] == 3:
        from utils.linear_dng import develop_linear
        base = develop_linear(base, metadata)
    if base.ndim == 3 and base.shape[2] == 4:
        base = base[:, :, :3]
    base_f = to_display_uint8(base).astype(np.float32)
    if base_f.ndim == 2:
        base_f = cv2.cvtColor(base_f, cv2.COLOR_GRAY2BGR)
    out = base_f * (1.0 - options['opacity']) + colored.astype(np.float32) * options['opacity']
    if mask is not None:
        out[~mask] = base_f[~mask]
    return np.clip(out, 0, 255).astype(np.uint8)


def _stereo_color_texture(index, mask, options, size=None):
    if size is not None and size != (index.shape[1], index.shape[0]):
        width, height = size
        h, w = index.shape
        grid = np.ix_(np.arange(height) * h // height, np.arange(width) * w // width)
        index = index[grid]
        if mask is not None:
            mask = mask[grid]
        overlay = options['overlay']
        if overlay is not None:
            options = {**options, 'overlay': overlay[grid] if overlay.shape[:2] == (h, w) else None}
    return _depth_color_pixels(index, mask, options)


class DepthImageExportWorker(QThread):
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, path, index, mask, kind, options, sources, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.path, self.index, self.mask = path, index, mask
        self.kind, self.options, self.source_paths = kind, options, sources

    def cancel(self):
        self.requestInterruption()

    def run(self):
        from core.resource_policy import heavy_job, require_memory
        try:
            with heavy_job(self.isInterruptionRequested):
                protect_sources((self.path,), self.source_paths)
                context = self.options.get('context') if self.kind == 'physical' else None
                canvas_bytes = (context.width * context.height * 16
                                if context is not None and context.roi_mode == 'paste' else 0)
                require_memory(self.index.size * (64 if self.kind == 'color' else 16) + canvas_bytes)
                if self.isInterruptionRequested():
                    self.failed.emit('cancelled')
                    return
                if self.kind == 'color':
                    pixels = _depth_color_pixels(self.index, self.mask, self.options)
                elif self.kind == 'raw':
                    pixels = np.clip(self.index * 65535.0, 0, 65535).round().astype(np.uint16)
                    if self.mask is not None:
                        for row in range(0, pixels.shape[0], 128):
                            np.copyto(pixels[row:row + 128], 0, where=~self.mask[row:row + 128])
                else:
                    from utils.mesh_export import physical_depth
                    values = np.where(self.mask, self.index, np.nan) if self.mask is not None else self.index
                    pixels, positions = physical_depth(values, self.options['indices'],
                        self.options['z0'], self.options['step'], self.options['direction'])
                    context = self.options['context']
                    if context is not None and context.roi_mode == 'paste':
                        frame = context.frames[0]
                        full = np.full((context.height, context.width), np.nan, np.float32)
                        full[frame.offset_y:frame.offset_y + pixels.shape[0],
                             frame.offset_x:frame.offset_x + pixels.shape[1]] = pixels
                        pixels = full
                if self.isInterruptionRequested():
                    self.failed.emit('cancelled')
                    return
                protect_sources((self.path,), self.source_paths)
                if self.kind == 'physical':
                    from utils.image_utils import imwrite_float_tiff
                    info = dict(self.options['metadata'], z_positions_um=positions)
                    ok = imwrite_float_tiff(self.path, pixels, info, should_cancel=self.isInterruptionRequested)
                else:
                    ok = imwrite_auto(self.path, pixels, should_cancel=self.isInterruptionRequested)
                if not ok:
                    raise OSError(trans.t('msg_save_failed_text'))
                self.ok.emit({'files': [self.path]})
        except Exception as exc:
            self.failed.emit('cancelled' if self.isInterruptionRequested() else str(exc))


class DepthVisualWorker(QThread):
    ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, snapshot, cache, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.snapshot, self.cache = snapshot, dict(cache)

    def cancel(self):
        self.requestInterruption()

    def _map_preview(self):
        from core.depth_map import smooth_index_map
        from core.resource_policy import require_memory
        s = self.snapshot
        index, mask, opts = s['index'], s['mask'], dict(s['color'])
        height, width = index.shape
        target_w, target_h = s['preview_size']
        scale = min(target_w / width, target_h / height, 1.)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        retained = sum(value.nbytes for value in self.cache.values() if isinstance(value, np.ndarray))
        require_memory(retained + w * h * 96)
        if self.isInterruptionRequested():
            return None
        # Downsample nearest samples before smoothing so interactive 2D previews
        # stay bounded to viewport pixels while exports keep full resolution.
        if (h, w) != (height, width):
            grid = np.ix_(np.arange(h) * height // h, np.arange(w) * width // w)
            work_index = np.asarray(index[grid], dtype=np.float32)
            work_mask = mask[grid] if mask is not None else None
            if opts['overlay'] is not None:
                opts['overlay'] = opts['overlay'][grid]
        else:
            work_index = index
            work_mask = mask
        # Scale smoothing radius proportionally to preview resolution so thin
        # structures visible in full-res smoothing are preserved at preview scale.
        smooth_strength = int(opts['smooth'])
        if smooth_strength > 0 and scale < 1.0:
            smooth_strength = max(1, int(smooth_strength * scale))
        smooth_key = (s.get('map_key'), id(mask), w, h, smooth_strength)
        if self.cache.get('map_smooth_key') == smooth_key:
            values = self.cache['map_smooth']
        else:
            if self.isInterruptionRequested():
                return None
            smoothed = smooth_index_map(work_index, smooth_strength)
            values = np.where(work_mask, smoothed, np.nan) if work_mask is not None else smoothed
            self.cache['map_smooth'] = values
            self.cache['map_smooth_key'] = smooth_key
        if self.isInterruptionRequested():
            return None
        return _depth_color_pixels(values, work_mask, opts, values)

    def run(self):
        from core.resource_policy import heavy_job, require_memory
        from core.depth_map import smooth_index_map
        from utils.mesh_export import build_height_field, physical_depth
        from utils.image_utils import to_display_uint8
        try:
            if self.snapshot['map_only']:
                if self.snapshot['color']['smooth']:
                    with heavy_job(self.isInterruptionRequested):
                        preview = self._map_preview()
                else:
                    preview = self._map_preview()
                if preview is not None and not self.isInterruptionRequested():
                    self.ok.emit({'preview': preview, 'cache': self.cache})
                return
            with heavy_job(self.isInterruptionRequested):
                s, cache = self.snapshot, self.cache
                index, mask, opts = s['index'], s['mask'], dict(s['color'])
                height, width = index.shape[:2]
                tw, th = s['preview_size']
                work_edge = max(int(s['mesh_size']), int(tw), int(th), 1024)
                work_scale = min(1.0, work_edge / float(max(height, width, 1)))
                if work_scale < 1.0:
                    ww = max(2, int(round(width * work_scale)))
                    wh = max(2, int(round(height * work_scale)))
                    grid = np.ix_(np.arange(wh) * height // wh, np.arange(ww) * width // ww)
                    work_index = np.asarray(index[grid], dtype=np.float32)
                    work_mask = mask[grid] if mask is not None else None
                    if opts['overlay'] is not None:
                        opts['overlay'] = opts['overlay'][grid]
                else:
                    ww, wh = width, height
                    work_index = index
                    work_mask = mask
                retained = sum(value.nbytes for value in cache.values() if isinstance(value, np.ndarray))
                tex_src = s['texture']
                tex_bytes = 0
                if not s['texture_color'] and tex_src is not None:
                    ts = getattr(tex_src, 'shape', (wh, ww))
                    tex_bytes = min(int(ts[0]) * int(ts[1]), 4096 * 4096) * 9
                require_memory(retained + ww * wh * 72 + tex_bytes)
                def checkpoint():
                    if self.isInterruptionRequested():
                        raise InterruptedError('cancelled')
                def cached(name, key, compute):
                    if cache.get(name + '_key') != key:
                        cache[name] = compute()
                        cache[name + '_key'] = key
                    checkpoint()
                    return cache[name]
                smooth_key = (s['map_key'], id(mask), ww, wh, opts['smooth'])
                def smooth():
                    values = smooth_index_map(work_index, opts['smooth'])
                    return np.where(work_mask, values, np.nan) if work_mask is not None else values
                values = cached('smooth', smooth_key, smooth)
                def develop(image, metadata, key):
                    if image is None or metadata is None:
                        return image
                    from utils.linear_dng import develop_linear
                    return cached(key, (s[key + '_identity'], id(metadata), getattr(image, 'shape', ())),
                                  lambda: develop_linear(image, metadata))
                overlay = opts['overlay']
                if (overlay is not None and opts['overlay_metadata'] is not None and
                        overlay.dtype == np.uint16 and overlay.ndim == 3 and overlay.shape[2] == 3):
                    opts['overlay'] = develop(overlay, opts['overlay_metadata'], 'overlay')
                    opts['overlay_metadata'] = None
                color_key = (smooth_key, opts['colormap'], repr(opts['stops']), opts['invert'],
                             opts['gamma'], s['overlay_identity'], id(s['color']['overlay_metadata']), opts['opacity'])
                color = cached('color', color_key, lambda: _depth_color_pixels(work_index, work_mask, opts, values))
                mesh_error = ''
                try:
                    mesh_key = (smooth_key, s['physical'], s['z_enabled'], s['indices'], s['z0'], s['step'],
                                s['direction'], s['pixel_size'], opts['invert'], s['mesh_size'])
                    def mesh():
                        if s['physical']:
                            if (not s['z_enabled'] or s['pixel_size'] is None or
                                    not np.isfinite(s['pixel_size']) or s['pixel_size'] <= 0):
                                raise ValueError(trans.t('depth_physical_missing'))
                            height_m, _ = physical_depth(values, s['indices'], s['z0'], s['step'], s['direction'])
                            if opts['invert']:
                                height_m = -height_m
                        else:
                            height_m = 1.0 - values if opts['invert'] else values
                        return build_height_field(height_m, s['mesh_size'])
                    mesh_height = cached('mesh', mesh_key, mesh)
                    if s['texture_color']:
                        texture = cmap.colorize(values, opts['colormap'], invert=opts['invert'],
                                                gamma=opts['gamma'], custom_stops=opts['stops'])
                    else:
                        from core.source_frames import resolve_frame
                        texture = s['texture']
                        if texture is not None:
                            texture = resolve_frame(texture, should_cancel=self.isInterruptionRequested)
                        if texture is None or texture.shape[:2] != (height, width):
                            raise ValueError(trans.t('depth_texture_unavailable'))
                        tex_cap = max(512, int(s['mesh_size']))
                        if max(texture.shape[:2]) > tex_cap:
                            tex_scale = float(tex_cap) / float(max(texture.shape[:2]))
                            texture = cv2.resize(
                                texture,
                                (max(2, int(round(texture.shape[1] * tex_scale))),
                                 max(2, int(round(texture.shape[0] * tex_scale)))),
                                interpolation=cv2.INTER_AREA,
                            )
                        texture = develop(texture, s['texture_metadata'], 'texture')
                    if texture is None or texture.size == 0:
                        raise ValueError(trans.t('depth_texture_unavailable'))
                    texture = to_display_uint8(texture)
                    if texture.ndim == 2:
                        texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
                    elif texture.shape[2] == 4:
                        texture = texture[:, :, :3]
                    preview_height = (mesh_height / (max(height - 1, width - 1) * s['pixel_size'])
                                      if s['physical'] else mesh_height)
                    tex = cv2.resize(texture, (preview_height.shape[1], preview_height.shape[0]),
                                     interpolation=cv2.INTER_AREA)
                except InterruptedError:
                    raise
                except Exception as exc:
                    mesh_error = str(exc)
                    mesh_height = texture = preview_height = tex = None
                checkpoint()
                ch, cw = color.shape[:2]
                scale = min(tw / cw, th / ch, 1.0)
                preview = (cv2.resize(color, (max(1, int(cw * scale)), max(1, int(ch * scale))),
                                      interpolation=cv2.INTER_AREA) if scale < 1.0 else color)
                checkpoint()
                self.ok.emit({'cache': cache, 'preview': preview, 'mesh': mesh_height,
                              'texture': texture, 'surface': preview_height, 'surface_texture': tex,
                              'error': mesh_error, 'extent': (height - 1, width - 1),
                              'relief': 1.0 if s['physical'] else s['relief']})
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(str(exc))


class _GradientBar(QLabel):
    """Thin color legend: LUT gradient with endpoint labels."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lut = None
        self._right = "N-1"
        self._left = "1"
        self._middle = ""
        self.setMinimumHeight(36)
        self.setText("")

    def set_lut(self, lut, right_label="N", left_label="1", middle_label=""):
        self._lut = lut
        self._right = right_label
        self._left, self._middle = str(left_label), str(middle_label)
        self.setToolTip("")
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        # Follow the active theme: a hard-coded near-black strip looked like a
        # hole in the light dialog.
        from ui.styles import CURRENT_THEME
        from utils.design_tokens import palette
        p.fillRect(self.rect(), QColor(palette(CURRENT_THEME)["surfaceSunken"]))
        if self._lut is None:
            return
        m = 12  # side margin for labels
        bar = max(1, self.height() - 18)
        y = 0
        n = max(1, self.width() - 2 * m)
        for i in range(n):
            c = self._lut[int(i / n * 255)]
            p.setPen(QColor(c[2], c[1], c[0]))
            p.drawLine(m + i, y, m + i, y + bar)
        p.setPen(QColor(palette(CURRENT_THEME)["textMuted"]))
        f = p.font()
        f.setPointSize(8)
        p.setFont(f)
        label_y = self.height() - 3
        p.drawText(2, label_y, self._left)
        middle_width = p.fontMetrics().horizontalAdvance(self._middle)
        p.drawText((self.width() - middle_width) // 2, label_y, self._middle)
        w_label = p.fontMetrics().horizontalAdvance(self._right)
        p.drawText(self.width() - 8 - w_label, label_y, self._right)


def _contrasting_text_color(color: QColor) -> str:
    """Return dark or light foreground hex color with readable contrast."""
    if not color.isValid():
        return "#FFFFFF"
    luminance = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
    return "#111111" if luminance >= 140 else "#FFFFFF"


class _CustomSchemeDialog(QDialog):
    """Edit one custom scheme: named list of (position, color) stops."""

    def __init__(self, name, stops, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("depth_custom_scheme_title"))
        self.setMinimumWidth(460)
        self.stops = [list(s) for s in (stops or cmap.default_stops())]

        v = QVBoxLayout(self)
        self.name_edit = QLineEdit(name)
        row = QHBoxLayout()
        row.addWidget(QLabel(trans.t("depth_scheme_name")))
        row.addWidget(self.name_edit, 1)
        v.addLayout(row)

        self.listw = QListWidget()
        self.listw.setMaximumHeight(150)
        v.addWidget(self.listw)

        btns = QHBoxLayout()
        add_btn = QPushButton(trans.t("depth_add_stop"))
        del_btn = QPushButton(trans.t("depth_del_stop"))
        add_btn.clicked.connect(lambda: self._add_stop())
        del_btn.clicked.connect(self._del_stop)
        btns.addWidget(add_btn)
        btns.addWidget(del_btn)
        btns.addStretch()
        v.addLayout(btns)

        self.preview = QLabel()
        self.preview.setMinimumHeight(18)
        v.addWidget(self.preview)

        close_row = QHBoxLayout()
        close_row.addStretch()
        ok_btn = QPushButton(trans.t("btn_ok"))
        ok_btn.setObjectName("primaryButton")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        cancel_btn = QPushButton(trans.t("btn_cancel"))
        cancel_btn.clicked.connect(self.reject)
        close_row.addWidget(ok_btn)
        close_row.addWidget(cancel_btn)
        v.addLayout(close_row)
        self._refresh()

    def _add_stop(self):
        pos = 1.0 if not self.stops else round(min(1.0, self.stops[-1][0] + 0.25), 3)
        self.stops.append([pos, "#FFFFFF"])
        self._refresh()

    def _del_stop(self):
        if len(self.stops) > 1 and self.listw.currentRow() >= 0:
            del self.stops[self.listw.currentRow()]
            self._refresh()

    def _refresh(self):
        self.listw.clear()
        for pos, color in self.stops:
            item = QListWidgetItem(f"{pos:.2f}   {color}")
            bg = QColor(color)
            item.setBackground(bg)
            item.setForeground(QColor(_contrasting_text_color(bg)))
            self.listw.addItem(item)
        try:
            lut = cmap.build_lut_from_stops(self.stops)
            strip = cmap.lut_preview_bgr(lut, width=256, height=16)
            rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                          3 * rgb.shape[1], QImage.Format.Format_RGB888)
            self.preview.setPixmap(QPixmap.fromImage(qimg).scaled(
                256, 16, Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.FastTransformation))
        except Exception:
            self.preview.clear()

    def _edit_stop(self, item):
        """Double-click: edit this stop's position and color in one mini form."""
        row = self.listw.row(item)
        pos, color = self.stops[row]
        d = QDialog(self)
        d.setWindowTitle(trans.t("depth_edit_stop"))
        lay = QFormLayout(d)
        lay.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        spin = QDoubleSpinBox(d)
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.05)
        spin.setValue(pos)
        color_btn = QPushButton(color)
        holder = {"color": color}

        def apply_swatch(hex_color):
            fg = _contrasting_text_color(QColor(hex_color))
            color_btn.setText(hex_color)
            color_btn.setStyleSheet(f"background: {hex_color}; color: {fg};")

        apply_swatch(holder["color"])

        def pick():
            c = QColorDialog.getColor(QColor(holder["color"]), d,
                                      trans.t("depth_pick_color"))
            if c.isValid():
                holder["color"] = c.name().upper()
                apply_swatch(holder["color"])

        color_btn.clicked.connect(pick)
        lay.addRow(trans.t("depth_stop_position"), spin)
        lay.addRow(trans.t("depth_stop_color"), color_btn)
        ok = QPushButton(trans.t("btn_ok"))
        ok.clicked.connect(d.accept)
        lay.addRow(ok)
        if d.exec():
            self.stops[row] = [round(float(spin.value()), 3), holder["color"]]
            self._refresh()


class DepthMapDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("depth_dialog_title"))
        self._apply_style()

        self.window_main = parent
        self._index01 = None
        self._map_method = None   # 生成当前预览图的方法（与方法下拉失步时提示）
        self._map_rendered = False
        self._map_request = 0     # revision of the request that produced the map
        self._request = 0         # latest requested revision
        self._stale = False       # map belongs to older parameters
        self._cancelling = False
        self._worker = None
        self._closing = False
        self._worker_outcome = None
        self._export_worker = None
        self._visual_worker = None
        self._measurement_worker = None
        self._measurement_result = None
        self._measurement_message = ''
        self._calibration_dirty = False
        self._calibration_keys = {}
        self._visual_revision = 0
        self._export_after_surface = False
        self._visual_ready_revision = -1
        self._visual_cache = {}
        self._visual_outcome = None
        self._mesh_height = None
        self._mesh_texture = None
        self._surface_height = None
        self._surface_texture = None
        self._surface_extent = None
        self._surface_lut = None
        self._map_valid_mask = None
        self._map_frames = []
        self._map_indices = []
        self._map_names = []
        self._map_context = None
        self._map_source_paths = ()
        self._map_output_texture = None
        self._map_output_label = ""
        self._map_source_mode = None
        self._map_source_id = None
        self._overlay_available = False
        self._texture_description = ""
        self._texture_identity = None
        self._method_drafts = {}
        self._edited_method_parameters = set()
        self._registration_drafts = {}
        self._capture_sources()
        self._custom = self._load_custom_schemes()
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(120)
        self._resize_timer.timeout.connect(self._start_visual)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)

        splitter = WorkspaceSplitter()
        self._splitter = splitter
        splitter.splitterMoved.connect(lambda _pos, _idx: self._refresh_preview())

        # ---- preview side ----
        pv = QWidget()
        pvlay = QVBoxLayout(pv)
        pvlay.setContentsMargins(0, 0, 0, 0)
        self.preview_lbl = DepthMeasurementCanvas(trans.t("depth_no_map_yet"))
        self.preview_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_lbl.setMinimumSize(180, 130)
        self.preview_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview_lbl.setObjectName("depthPreview")
        # The 3D surface lives on its own tab: it answers a different question
        # ("what does this relief look like?") than the colourised map, and it
        # used to require exporting an OBJ and opening another program.
        from widgets.depth_surface import DepthSurface
        self.tabs = QTabWidget()
        map_page = QWidget()
        map_lay = QVBoxLayout(map_page)
        map_lay.setContentsMargins(0, 0, 0, 0)
        measurement_bar = FlowPanel(h_spacing=6, v_spacing=4)
        self.btn_measure_profile = QPushButton(measurement_text('profile'))
        self.btn_measure_step = QPushButton(measurement_text('step'))
        self.btn_measure_clear = QPushButton(measurement_text('clear'))
        self.btn_measure_csv = QPushButton(measurement_text('export'))
        for button, tip in (
            (self.btn_measure_profile, 'profile_tip'), (self.btn_measure_step, 'step_tip'),
            (self.btn_measure_clear, 'clear_tip'), (self.btn_measure_csv, 'export_tip'),
        ):
            button.setObjectName('secondaryButton')
            button.setAutoDefault(False)
            button.setToolTip(measurement_text(tip))
            measurement_bar.add(button)
        self.btn_measure_profile.clicked.connect(lambda: self._begin_measurement('profile'))
        self.btn_measure_step.clicked.connect(lambda: self._begin_measurement('step'))
        self.btn_measure_clear.clicked.connect(self._clear_measurement)
        self.btn_measure_csv.clicked.connect(self._save_measurement_csv)
        self.preview_lbl.selection_changed.connect(self._measure_selection)
        map_lay.addWidget(measurement_bar)
        self.measurement_coordinates = tuple(DepthMeasurementCoordinates(i) for i in range(2))
        for row in self.measurement_coordinates:
            row.applied.connect(self.preview_lbl.set_selection)
            map_lay.addWidget(row)
        self.preview_lbl.coordinates_changed.connect(
            lambda index, points: self.measurement_coordinates[index].set_points(points))
        map_lay.addWidget(self.preview_lbl, 1)
        self.measurement_plot = DepthProfilePlot()
        map_lay.addWidget(self.measurement_plot)
        self.measurement_status = QLabel()
        self.measurement_status.setObjectName('mutedLabel')
        self.measurement_status.setTextFormat(Qt.TextFormat.PlainText)
        self.measurement_status.setWordWrap(True)
        self.measurement_status.hide()
        map_lay.addWidget(self.measurement_status)
        self.tabs.addTab(map_page, trans.t("depth_tab_map"))

        surf_page = QWidget()
        surf_lay = QVBoxLayout(surf_page)
        surf_lay.setContentsMargins(0, 4, 0, 0)
        surf_lay.setSpacing(6)

        # Compact 3D toolbar: render mode + direct stereo & video exports + reset view
        toolbar_3d = FlowPanel(h_spacing=6, v_spacing=4)
        mode_wrap = QWidget()
        mode_lay = QHBoxLayout(mode_wrap)
        mode_lay.setContentsMargins(0, 0, 0, 0)
        mode_lay.setSpacing(4)
        mode_lay.addWidget(QLabel(trans.t("depth_3d_render_mode")))
        self.render_mode_combo = QComboBox()
        for mode_id, mode_key in (
            ("textured", "depth_3d_mode_textured"),
            ("shaded_clay", "depth_3d_mode_clay"),
            ("depth_color", "depth_3d_mode_depth_color"),
            ("wireframe", "depth_3d_mode_wireframe"),
            ("textured_wireframe", "depth_3d_mode_textured_wireframe"),
        ):
            self.render_mode_combo.addItem(trans.t(mode_key), mode_id)
        self.render_mode_combo.currentIndexChanged.connect(self._on_render_mode_changed)
        mode_lay.addWidget(self.render_mode_combo)
        toolbar_3d.add(mode_wrap)

        self.btn_export_anaglyph = QPushButton(trans.t("depth_3d_export_anaglyph"))
        self.btn_export_anaglyph.setObjectName("secondaryButton")
        self.btn_export_anaglyph.setAutoDefault(False)
        self.btn_export_anaglyph.clicked.connect(self._export_anaglyph)
        toolbar_3d.add(self.btn_export_anaglyph)

        self.btn_export_stereo_pair = QPushButton(trans.t("depth_3d_export_stereo_pair"))
        self.btn_export_stereo_pair.setObjectName("secondaryButton")
        self.btn_export_stereo_pair.setAutoDefault(False)
        self.btn_export_stereo_pair.clicked.connect(self._export_stereo_pair)
        toolbar_3d.add(self.btn_export_stereo_pair)

        self.btn_export_turntable = QPushButton(trans.t("depth_3d_export_turntable"))
        self.btn_export_turntable.setObjectName("secondaryButton")
        self.btn_export_turntable.setAutoDefault(False)
        self.btn_export_turntable.clicked.connect(self._export_turntable)
        toolbar_3d.add(self.btn_export_turntable)

        self.btn_export_html_3d = QPushButton(trans.t("depth_3d_export_html"))
        self.btn_export_html_3d.setObjectName("secondaryButton")
        self.btn_export_html_3d.setAutoDefault(False)
        self.btn_export_html_3d.setToolTip(trans.t("depth_3d_export_html_hint"))
        self.btn_export_html_3d.clicked.connect(self._export_html_3d)
        toolbar_3d.add(self.btn_export_html_3d)

        self.btn_surface_reset = QPushButton(trans.t("depth_3d_reset"))
        self.btn_surface_reset.setObjectName("secondaryButton")
        self.btn_surface_reset.setAutoDefault(False)
        self.btn_surface_reset.clicked.connect(self._reset_3d_view)
        toolbar_3d.add(self.btn_surface_reset)
        surf_lay.addWidget(toolbar_3d)

        self.surface = DepthSurface()
        self.surface.setMinimumSize(180, 160)
        self.surface.setToolTip(trans.t("depth_3d_surface_gestures"))
        surf_lay.addWidget(self.surface, 1)

        self.lbl_surface_state = QLabel("")
        self.lbl_surface_state.setObjectName("mutedLabel")
        self.lbl_surface_state.setWordWrap(True)
        surf_lay.addWidget(self.lbl_surface_state)

        # Relief + Detail + collapsible multi-light toggle row
        geom_row = QHBoxLayout()
        geom_row.setContentsMargins(0, 0, 0, 0)
        geom_row.setSpacing(10)
        self.relief_row = QWidget()
        relief_row = QHBoxLayout(self.relief_row)
        relief_row.setContentsMargins(0, 0, 0, 0)
        relief_label = QLabel(trans.t("depth_relief"))
        self.relief_spin = StepperSpinBox(minimum=1, maximum=100, decimals=0, step=1, value=15)
        self.relief_spin.setRange(1, 100)
        self.relief_spin.setSuffix(" %")
        self.relief_spin.setValue(15)
        self.relief_spin.setMaximumWidth(116)
        self.relief_spin.setToolTip(trans.t("depth_relief_hint"))
        relief_label.setBuddy(self.relief_spin)
        self.relief_spin.valueChanged.connect(
            lambda v: self.surface.set_relief(v / 100.0))
        relief_row.addWidget(relief_label)
        relief_row.addWidget(self.relief_spin)
        geom_row.addWidget(self.relief_row)

        detail_row = QHBoxLayout()
        detail_row.setContentsMargins(0, 0, 0, 0)
        detail_row.setSpacing(6)
        self.detail_slider = QSlider(Qt.Orientation.Horizontal)
        self.detail_slider.setRange(20, 100)
        self.detail_slider.setSingleStep(5)
        self.detail_slider.setPageStep(10)
        self.detail_slider.setValue(60)
        self.detail_slider.setToolTip(trans.t("depth_3d_detail_hint"))
        self.detail_value = QLabel("0.60x")
        self.detail_value.setMinimumWidth(
            max(48, self.detail_value.fontMetrics().horizontalAdvance("1.00x") + 10)
        )
        self.detail_value.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.detail_slider.sliderPressed.connect(lambda: self.surface.set_interactive(True))
        self.detail_slider.sliderReleased.connect(lambda: self.surface.set_interactive(False))
        self.detail_slider.valueChanged.connect(
            lambda v: (self.detail_value.setText(f"{v / 100.0:.2f}x"),
                       self.surface.set_detail(v)))
        detail_row.addWidget(QLabel(trans.t("depth_3d_detail")))
        detail_row.addWidget(self.detail_slider, 1)
        detail_row.addWidget(self.detail_value)
        geom_row.addLayout(detail_row, 1)

        self.btn_lighting_toggle = QToolButton()
        self.btn_lighting_toggle.setObjectName("paramDisclosureButton")
        self.btn_lighting_toggle.setCheckable(True)
        self.btn_lighting_toggle.setChecked(False)
        self.btn_lighting_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.btn_lighting_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.btn_lighting_toggle.setText(trans.t("depth_3d_lighting_group"))
        self.btn_lighting_toggle.toggled.connect(self._set_lighting_expanded)
        geom_row.addWidget(self.btn_lighting_toggle)
        surf_lay.addLayout(geom_row)

        # Multi-light studio controls (collapsed by default so the 3D canvas leads)
        self.lighting_group = QGroupBox(trans.t("depth_3d_lighting_group"))
        light_grid = QGridLayout(self.lighting_group)
        light_grid.setContentsMargins(8, 6, 8, 6)
        light_grid.setHorizontalSpacing(8)
        light_grid.setVerticalSpacing(4)

        def _make_light_slider(low, high, initial, fmt_fn, setter):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(low, high)
            slider.setValue(initial)
            slider.setMinimumWidth(56)
            val_lbl = QLabel(fmt_fn(initial))
            val_lbl.setMinimumWidth(
                max(42, val_lbl.fontMetrics().horizontalAdvance("360°") + 8)
            )
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            slider.sliderPressed.connect(lambda: self.surface.set_interactive(True))
            slider.sliderReleased.connect(lambda: self.surface.set_interactive(False))
            slider.valueChanged.connect(lambda v: (val_lbl.setText(fmt_fn(v)), setter(v)))
            return slider, val_lbl

        self.light_azimuth_slider, self.light_azimuth_val = _make_light_slider(
            0, 360, 315, lambda v: f"{v}°", lambda v: self.surface.set_key_azimuth(float(v)))
        self.light_elevation_slider, self.light_elevation_val = _make_light_slider(
            5, 90, 50, lambda v: f"{v}°", lambda v: self.surface.set_key_elevation(float(v)))
        self.light_key_slider, self.light_key_val = _make_light_slider(
            0, 150, 75, lambda v: f"{v}%", lambda v: self.surface.set_key_intensity(v / 100.0))
        self.light_fill_slider, self.light_fill_val = _make_light_slider(
            0, 100, 25, lambda v: f"{v}%", lambda v: self.surface.set_fill_intensity(v / 100.0))
        self.light_ambient_slider, self.light_ambient_val = _make_light_slider(
            0, 100, 35, lambda v: f"{v}%", lambda v: self.surface.set_ambient(v / 100.0))

        def _add_light_cell(row, col_base, title_key, slider, val_lbl):
            light_grid.addWidget(QLabel(trans.t(title_key)), row, col_base)
            light_grid.addWidget(slider, row, col_base + 1)
            light_grid.addWidget(val_lbl, row, col_base + 2)

        _add_light_cell(0, 0, "depth_3d_light_azimuth", self.light_azimuth_slider, self.light_azimuth_val)
        _add_light_cell(0, 3, "depth_3d_light_elevation", self.light_elevation_slider, self.light_elevation_val)
        _add_light_cell(1, 0, "depth_3d_light_key", self.light_key_slider, self.light_key_val)
        _add_light_cell(1, 3, "depth_3d_light_fill", self.light_fill_slider, self.light_fill_val)
        _add_light_cell(2, 0, "depth_3d_light_ambient", self.light_ambient_slider, self.light_ambient_val)

        self.btn_light_reset = QPushButton(trans.t("depth_3d_light_reset"))
        self.btn_light_reset.setObjectName("secondaryButton")
        self.btn_light_reset.setAutoDefault(False)
        self.btn_light_reset.clicked.connect(self._reset_lighting)
        light_grid.addWidget(self.btn_light_reset, 2, 3, 1, 3)
        for c in (1, 4):
            light_grid.setColumnStretch(c, 1)
        self.lighting_group.setVisible(False)
        surf_lay.addWidget(self.lighting_group)

        self.tabs.addTab(surf_page, trans.t("depth_tab_3d"))
        pvlay.addWidget(self.tabs, 1)
        self.lbl_map_state = QLabel(trans.t("depth_previous_map"))
        self.lbl_map_state.setWordWrap(True)
        self.lbl_map_state.setObjectName("mutedLabel")
        self.lbl_map_state.hide()
        pvlay.addWidget(self.lbl_map_state)

        self.legend = _GradientBar()
        pvlay.addWidget(self.legend)
        preview_scroll = QScrollArea()
        preview_scroll.setFrameShape(QFrame.Shape.NoFrame)
        preview_scroll.setWidgetResizable(True)
        preview_scroll.setWidget(pv)
        splitter.addWidget(preview_scroll)

        # ---- controls side ----
        self._side_controls = QTabWidget()
        source_page, form = self._settings_form()
        appearance_page, appearance = self._settings_form()
        export_page = QScrollArea()
        export_page.setFrameShape(QFrame.Shape.NoFrame)
        export_page.setWidgetResizable(True)
        export_content = QWidget()
        export_lay = QVBoxLayout(export_content)
        export_lay.setContentsMargins(10, 10, 10, 10)
        export_lay.setSpacing(10)
        export_page.setWidget(export_content)
        self._source_form = form
        self.source_combo = QComboBox()
        self.source_combo.addItem(trans.t("depth_source_current"), "current")
        self.source_combo.addItem(trans.t("depth_source_from_output"), "output")
        prefer_output = self._output_selected and (
            self._output_context is not None or len(self._current_images) < 2)
        self.source_combo.setCurrentIndex(1 if prefer_output else 0)
        self._source_mode = self.source_combo.currentData()
        form.addRow(trans.t("depth_source_label"), self.source_combo)
        self.align_combo = QComboBox()
        for spec in registration_algorithms():
            self.align_combo.addItem(trans.t(spec.label_key), spec.id)
        apply_method_availability(self.align_combo, registration_algorithms(),
                                  self.window_main, alignment=True)
        self.align_combo.setEnabled(self._source_mode == "current")
        form.addRow(trans.t("group_registration"), self.align_combo)
        current_alignment = getattr(self.window_main, 'current_alignment_method', lambda: 'none')()
        alignment_steps(current_alignment)
        self.align_combo.setCurrentIndex(self.align_combo.findData(current_alignment))
        self.registration_parameter_panel = AlgorithmParameterPanel(self)
        self.registration_parameter_panel.valuesChanged.connect(self._on_registration_parameter_changed)
        form.addRow(self.registration_parameter_panel)
        self._sync_registration_controls()

        self.method_combo = QComboBox()
        from ui.algorithm_combo import fill_fusion_combo
        fill_fusion_combo(self.method_combo, depth_algorithms(), window=self.window_main)
        self._apply_method_availability()
        default = self._current_window_method()
        index = self.method_combo.findData(default)
        self.method_combo.setCurrentIndex(max(0, index))
        form.addRow(trans.t("depth_method"), self.method_combo)

        self.fusion_parameter_panel = AlgorithmParameterPanel(self)
        form.addRow(self.fusion_parameter_panel)
        self._sync_method_controls()

        self.map_combo = QComboBox()
        self._fill_colormaps()
        appearance.addRow(trans.t("depth_colormap"), self.map_combo)

        edit_btn = QPushButton(trans.t("depth_edit_custom"))
        edit_btn.clicked.connect(self._edit_custom_scheme)
        row = QHBoxLayout()
        row.addWidget(edit_btn)
        self.invert_chk = QCheckBox(trans.t("depth_invert"))
        row.addWidget(self.invert_chk)
        appearance.addRow(row)

        self.gamma_spin = StepperSpinBox(minimum=0.4, maximum=2.5, decimals=2, step=0.05, value=1.0)
        self.gamma_spin.setDecimals(2)
        self.gamma_spin.setRange(0.4, 2.5)
        self.gamma_spin.setSingleStep(0.05)
        self.gamma_spin.setValue(1.0)
        appearance.addRow(trans.t("depth_gamma"), self.gamma_spin)

        self.smooth_spin = StepperSpinBox(minimum=0, maximum=5, decimals=0, step=1)
        self.smooth_spin.setRange(0, 5)
        self.smooth_spin.setToolTip(trans.t("depth_smooth_hint"))
        appearance.addRow(trans.t("depth_smooth"), self.smooth_spin)

        self.physical_chk = QCheckBox(trans.t("depth_physical"))
        self.physical_chk.setAccessibleName(trans.t("depth_physical"))
        appearance.addRow(self.physical_chk)
        # Calibration only affects the calibrated-depth mode above, so its
        # rows live in their own panel and appear with it. Hiding (rather than
        # disabling) keeps the side panel short on small windows; every value
        # and checkbox is left untouched, so toggling back restores the setup.
        self.physical_panel = QWidget()
        phys_form = QFormLayout(self.physical_panel)
        phys_form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        phys_form.setContentsMargins(18, 0, 0, 0)
        phys_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        phys_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.z_start = StepperSpinBox(minimum=-1e9, maximum=1e9, decimals=9, step=1)
        self.z_step = StepperSpinBox(minimum=0, maximum=1e9, decimals=9, step=1)
        # The nine-decimal range has a wide Qt size hint; allow the fields to
        # shrink with the side panel instead of clipping every control there.
        for spin in (self.z_start, self.z_step):
            spin.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.z_unit = QComboBox()
        for unit, factor in (("µm", 1.0), ("nm", 0.001), ("mm", 1000.0)):
            self.z_unit.addItem(unit, factor)
        self.z_direction = QComboBox()
        self.z_direction.addItem("+Z", 1)
        self.z_direction.addItem("−Z", -1)
        self.z_start.setAccessibleName(trans.t("depth_z_start"))
        self.z_step.setAccessibleName(trans.t("depth_z_step"))
        self.z_unit.setAccessibleName(trans.t("depth_z_unit"))
        self.z_direction.setAccessibleName(trans.t("depth_z_direction"))
        self.z_mapping = QCheckBox(trans.t("depth_z_mapping"))
        self.z_mapping.setToolTip(trans.t("depth_axis_hint"))
        self.z_mapping.setAccessibleName(trans.t("depth_z_mapping"))
        phys_form.addRow(trans.t("depth_z_start"), self.z_start)
        phys_form.addRow(trans.t("depth_z_step"), self.z_step)
        # The unit and the +Z/-Z direction sat in one unlabelled row; nothing
        # told the user which combo was which.
        phys_form.addRow(trans.t("depth_z_unit"), self.z_unit)
        phys_form.addRow(trans.t("depth_z_direction"), self.z_direction)
        phys_form.addRow(self.z_mapping)
        self.measurement_x_spacing = StepperSpinBox(maximum=1e9, decimals=9, step=0.1)
        self.measurement_y_spacing = StepperSpinBox(maximum=1e9, decimals=9, step=0.1)
        for key, control in (('x_spacing', self.measurement_x_spacing),
                             ('y_spacing', self.measurement_y_spacing)):
            control.setSpecialValueText(measurement_text('source_spacing'))
            control.setAccessibleName(measurement_text(key))
            control.setToolTip(measurement_text('spacing_tip'))
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            phys_form.addRow(measurement_text(key), control)
            control.valueChanged.connect(self._on_calibration_changed)
        self.btn_save_physical = QPushButton(trans.t("depth_save_physical"))
        self.btn_save_physical.setAccessibleName(trans.t("depth_save_physical"))
        self.btn_save_physical.clicked.connect(self._save_physical)
        appearance.addRow(self.physical_panel)
        self.mesh_size = StepperSpinBox(minimum=2, maximum=4096, decimals=0,
                                        step=20, value=600)
        self.mesh_size.setMaximumWidth(120)
        self.texture_combo = QComboBox()
        self.texture_combo.setToolTip(trans.t("depth_texture_hint"))
        self.texture_combo.setAccessibleName(trans.t("depth_texture"))
        self._fill_textures()
        appearance.addRow(trans.t("depth_texture"), self.texture_combo)
        self.lbl_texture_source = QLabel(trans.t("depth_no_map_yet"))
        self.lbl_texture_source.setWordWrap(True)
        self.lbl_texture_source.setObjectName("mutedLabel")
        appearance.addRow(self.lbl_texture_source)
        self.physical_chk.toggled.connect(self._on_physical_toggled)
        for control in (self.z_start, self.z_step, self.z_unit,
                        self.z_direction, self.z_mapping, self.mesh_size, self.texture_combo):
            signal = (getattr(control, "currentIndexChanged", None)
                      or getattr(control, "valueChanged", None) or control.toggled)
            signal.connect(self._refresh_preview)
        for signal in (self.physical_chk.toggled, self.z_start.valueChanged,
                       self.z_step.valueChanged, self.z_unit.currentIndexChanged,
                       self.z_direction.currentIndexChanged, self.z_mapping.toggled):
            signal.connect(self._on_calibration_changed)
        self.overlay_chk = QCheckBox(trans.t("depth_overlay"))
        self.overlay_chk.setToolTip(trans.t("depth_overlay_hint"))
        self.opacity_spin = StepperSpinBox(minimum=0.05, maximum=1.0, decimals=2, step=0.05, value=0.55)
        self.opacity_spin.setDecimals(2)
        self.opacity_spin.setRange(0.05, 1.0)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(0.55)
        self.opacity_spin.setAccessibleName(trans.t("depth_overlay"))
        self.opacity_spin.setAccessibleDescription(trans.t("depth_overlay_hint"))
        self.opacity_spin.setToolTip(trans.t("depth_overlay_hint"))
        self.opacity_spin.setVisible(False)
        self.overlay_chk.toggled.connect(self._on_overlay_toggled)
        row2 = QHBoxLayout()
        row2.addWidget(self.overlay_chk)
        row2.addWidget(self.opacity_spin)
        row2.addStretch(1)
        appearance.insertRow(4, row2)

        self.lbl_source = QLabel("")
        self.lbl_source.setObjectName("mutedLabel")
        self.lbl_source.setWordWrap(True)
        form.insertRow(1, self.lbl_source)
        self._side_controls.addTab(source_page, trans.t('depth_source_label'))
        self._side_controls.addTab(appearance_page, trans.t('watermark_section_appearance'))
        self._side_controls.addTab(export_page, trans.t('depth_export_tab'))

        for combo in self._side_controls.findChildren(QComboBox):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(
                3 if combo in (self.z_unit, self.z_direction) else 12)


        splitter.addWidget(self._side_controls)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        layout.addWidget(splitter, 1)
        self.status_lbl = QLabel(trans.t("depth_no_map_yet"))
        self.status_lbl.setWordWrap(True)
        layout.addWidget(self.status_lbl)

        # ---- actions ----
        # Export choices live beside the preview. Compute stays within reach.
        footer_bar = QHBoxLayout()
        footer_bar.setContentsMargins(0, 0, 0, 0)
        footer_bar.setSpacing(6)
        self.compute_btn = QPushButton(trans.t("depth_compute"))
        self.compute_btn.setObjectName('primaryButton')
        self.compute_btn.setToolTip(trans.t("depth_manual_compute_hint"))
        self.compute_btn.clicked.connect(self._compute)
        self.cancel_btn = QPushButton(trans.t("btn_cancel_compute"))
        self.cancel_btn.setObjectName("secondaryButton")
        self.cancel_btn.setAutoDefault(False)
        self.cancel_btn.clicked.connect(self._cancel)
        self.btn_save_color = QPushButton(trans.t("depth_save_color"))
        self.btn_save_color.clicked.connect(lambda: self._save(colorized=True))
        self.btn_save_raw = QPushButton(trans.t("depth_save_raw"))
        self.btn_save_raw.clicked.connect(lambda: self._save(colorized=False))
        self.btn_save_3d = QPushButton(trans.t("depth_export_3d"))
        self.btn_save_3d.setToolTip(trans.t("depth_export_3d_hint"))
        self.btn_save_3d.clicked.connect(self._export_3d)
        self.btn_save_html_3d = QPushButton(trans.t("depth_3d_export_html"))
        self.btn_save_html_3d.setToolTip(trans.t("depth_3d_export_html_hint"))
        self.btn_save_html_3d.clicked.connect(self._export_html_3d)
        self.btn_fullscreen = QPushButton()
        bind_fullscreen_button(self, self.btn_fullscreen, on_state_changed=self._on_window_state_changed)
        close_btn = QPushButton(trans.t("btn_close"))
        close_btn.setObjectName("secondaryButton")
        close_btn.setAutoDefault(False)
        close_btn.clicked.connect(self.reject)
        self.btn_save_indices = QPushButton(trans.t("depth_save_indices"))
        self.btn_save_render = QPushButton(trans.t("depth_save_render"))
        self.btn_save_contrast = QPushButton(trans.t("action_export_contrast_map"))
        self.btn_save_contrast.clicked.connect(self._save_contrast_map)
        for button in (self.btn_save_indices, self.btn_save_render):
            button.setToolTip(trans.t("depth_products_hint"))
        self.btn_save_indices.clicked.connect(lambda: self._export_product(False))
        self.btn_save_render.clicked.connect(lambda: self._export_product(True))

        theme_name = (getattr(self.window_main, "ui_theme", None)
                      or getattr(self.window_main, "theme_mode", None) or "light")
        export_buttons = (
            (self.btn_save_color, "color"),
            (self.btn_save_raw, "raw"),
            (self.btn_save_indices, "indices"),
            (self.btn_save_render, "render"),
            (self.btn_save_contrast, "contrast"),
            (self.btn_save_physical, "physical"),
            (self.btn_save_3d, "mesh3d"),
            (self.btn_save_html_3d, "html3d"),
        )
        for btn, icon_kind in export_buttons:
            btn.setObjectName("secondaryButton")
            btn.setIcon(_make_depth_export_icon(icon_kind, theme_name))
            btn.setIconSize(QSize(16, 16))
            btn.setMinimumHeight(34)

        self._export_maps_card = QFrame(export_content)
        self._export_maps_card.setObjectName("card")
        maps_card_lay = QVBoxLayout(self._export_maps_card)
        maps_card_lay.setContentsMargins(12, 10, 12, 12)
        maps_card_lay.setSpacing(6)
        maps_title = QLabel(trans.t("depth_export_maps_group"), self._export_maps_card)
        maps_title.setObjectName("sectionLabel")
        maps_card_lay.addWidget(maps_title)
        for btn in (
            self.btn_save_color,
            self.btn_save_raw,
            self.btn_save_indices,
            self.btn_save_render,
            self.btn_save_contrast,
            self.btn_save_physical,
        ):
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            maps_card_lay.addWidget(btn)
        export_lay.addWidget(self._export_maps_card)

        self._export_mesh_card = QFrame(export_content)
        self._export_mesh_card.setObjectName("card")
        mesh_card_lay = QVBoxLayout(self._export_mesh_card)
        mesh_card_lay.setContentsMargins(12, 10, 12, 12)
        mesh_card_lay.setSpacing(6)
        mesh_title = QLabel(trans.t("depth_export_mesh_group"), self._export_mesh_card)
        mesh_title.setObjectName("sectionLabel")
        mesh_card_lay.addWidget(mesh_title)
        mesh_row = QHBoxLayout()
        mesh_row.setContentsMargins(0, 0, 0, 0)
        mesh_row.setSpacing(8)
        mesh_lbl = QLabel(trans.t("depth_mesh_size"), self._export_mesh_card)
        mesh_lbl.setBuddy(self.mesh_size)
        mesh_row.addWidget(mesh_lbl)
        mesh_row.addWidget(self.mesh_size)
        mesh_row.addStretch(1)
        mesh_card_lay.addLayout(mesh_row)
        self.btn_save_3d.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_save_html_3d.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        mesh_card_lay.addWidget(self.btn_save_3d)
        mesh_card_lay.addWidget(self.btn_save_html_3d)
        export_lay.addWidget(self._export_mesh_card)
        export_lay.addStretch(1)

        footer_bar.addWidget(self.compute_btn)
        footer_bar.addWidget(self.cancel_btn)
        footer_bar.addStretch(1)
        footer_bar.addWidget(self.btn_fullscreen)
        footer_bar.addWidget(close_btn)
        layout.addLayout(footer_bar)

        for w in (self.map_combo, self.invert_chk, self.gamma_spin,
                  self.smooth_spin, self.opacity_spin, self.relief_spin):
            sig = getattr(w, "currentIndexChanged", None) or getattr(w, "valueChanged", None) or getattr(w, "toggled", None)
            if sig:
                sig.connect(self._refresh_preview)
        self.tabs.currentChanged.connect(self._refresh_preview)
        self.method_combo.currentIndexChanged.connect(self._on_method_changed)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        self.align_combo.currentIndexChanged.connect(self._on_alignment_changed)
        self.fusion_parameter_panel.valuesChanged.connect(self._on_parameter_changed)

        self._restore_calibration()
        self._load_prefs()
        self._update_overlay_availability()
        self._update_source_summary()
        self._reconcile_controls()
        for _control in ("method_combo", "align_combo", "compute_btn",
                         "cancel_btn", "btn_fullscreen", "btn_lighting_toggle",
                         "btn_save_color", "btn_save_raw",
                         "btn_save_3d", "btn_save_html_3d", "btn_export_html_3d",
                         "btn_save_indices", "btn_save_render", "fusion_parameter_panel",
                         "registration_parameter_panel", "measurement_x_spacing",
                         "measurement_y_spacing", "btn_measure_profile", "btn_measure_step",
                         "btn_measure_clear", "btn_measure_csv"):
            _widget = getattr(self, _control, None)
            if _widget is not None:
                _widget.setProperty("controlId", _control)
        self._load_rendered_depth()
        self._register_context_help()
        splitter.fit_dialog(1120, 740)
        revision_changed = getattr(parent, 'source_revision_changed', None)
        if revision_changed is not None:
            revision_changed.connect(self._reconcile_controls)

    def _register_context_help(self):
        for name in (
            "source_combo", "align_combo", "registration_parameter_panel",
            "method_combo", "fusion_parameter_panel", "compute_btn",
        ):
            register_help_target(getattr(self, name, None), "depth_source_method")
        for name in (
            "map_combo", "invert_chk", "gamma_spin", "smooth_spin",
            "physical_chk", "physical_panel", "texture_combo",
            "overlay_chk", "opacity_spin",
        ):
            register_help_target(getattr(self, name, None), "depth_postprocess")
        for name in (
            "surface", "render_mode_combo", "relief_spin", "detail_slider",
            "btn_surface_reset",
        ):
            register_help_target(getattr(self, name, None), "depth_3d_surface")
        for name in ("lighting_group", "btn_light_reset"):
            register_help_target(getattr(self, name, None), "depth_3d_lighting")
        for name in (
            "_export_maps_card", "_export_mesh_card", "mesh_size", "btn_save_3d",
            "btn_save_color", "btn_save_raw", "btn_save_indices", "btn_save_render",
            "btn_save_contrast", "btn_save_physical",
            "btn_export_anaglyph", "btn_export_stereo_pair", "btn_export_turntable",
            "btn_export_html_3d", "btn_save_html_3d",
        ):
            register_help_target(getattr(self, name, None), "depth_export")
        for name in ('btn_measure_profile', 'btn_measure_step', 'btn_measure_clear',
                     'btn_measure_csv', 'measurement_x_spacing', 'measurement_y_spacing'):
            register_help_target(getattr(self, name), 'widget_tip')

    @staticmethod
    def _settings_form():
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(10, 10, 10, 10)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        scroll.setWidget(content)
        return scroll, form


    # ------------------------------------------------------------------
    def _apply_style(self):
        """Styling comes from the generated application stylesheet."""
        self.setStyleSheet("")

    def _capture_sources(self):
        win = self.window_main
        effective = getattr(win, "effective_stack", None)
        if callable(effective):
            images, names, indices = effective()
        else:
            images = getattr(win, "raw_images", None) or []
            names = getattr(win, "image_filenames", None) or []
            indices = range(len(images))
        self._current_images = list(images)
        self._current_names = list(names)
        self._current_indices = list(indices)
        self._current_source_revision = getattr(win, 'source_revision', 0)
        self._workspace_outputs = tuple(workspace_fusions(win))
        self._current_source_paths = source_paths(getattr(win, 'image_source_paths', ()),
            getattr(getattr(win, 'image_loader', None), 'image_paths', ()))
        from core.image_loader import stack_icc_profile
        self._current_icc_profile = stack_icc_profile(win, self._current_indices)
        self._current_linear_dng_metadata = getattr(win, "linear_dng_metadata", None)
        self._total_frames = len(getattr(win, "raw_images", None) or [])
        self._reverse_order = bool(getattr(win, "stack_reverse_order", False))
        self._use_gpu = bool(getattr(win, "use_gpu", False))
        self._registration_settings = {"thread_count": int(getattr(win, "thread_count", 4)),
            "resource_preference": getattr(win, "resource_preference", "balanced"),
            "use_gpu": self._use_gpu,
            "reg_downscale_width": int(getattr(win, "reg_downscale_width", 1024)),
            "exposure_match": bool(getattr(win, "exposure_match", False))}
        from utils.scalebar import effective_px_um
        self._current_pixel_size = effective_px_um(win)
        output_list = getattr(win, "output_list", None)
        selected = output_list.selectedItems() if output_list is not None else []
        self._output_selected = bool(selected)
        manager = getattr(win, "output_manager", None)
        self._source_record = (manager.record_for_item(selected[0])
                               if manager is not None and len(selected) == 1 else None)
        self._output_context = getattr(self._source_record, "context", None)
        self._output_texture = getattr(self._source_record, "image", None)
        self._source_mode = "output" if selected else "current"

    def _source_context(self):
        return self._output_context if self._source_mode == "output" else None


    def _on_source_changed(self):
        confirmed = self.z_mapping.isChecked()
        self._save_calibration()
        self._source_mode = self.source_combo.currentData()
        self._restore_calibration()
        self._sync_registration_controls()
        self._sync_method_controls()
        self._invalidate_computation()
        self._fill_textures()
        self._update_source_summary()
        self._update_overlay_availability()
        if confirmed and not self.z_mapping.isChecked():
            self.status_lbl.setText(trans.t("depth_z_mapping_source_changed"))
        self._load_rendered_depth()

    _CALIBRATIONS_SETTINGS_KEY = "depthmap/calibrations"
    _MAX_SAVED_CALIBRATIONS = 32

    def _calibration_source_key(self, *, legacy=False):
        context = self._source_context()
        if self._source_mode == 'current':
            win = self.window_main
            all_paths = getattr(win, 'image_source_paths', ()) or ()
            indices = self._current_indices
            paths = [all_paths[i] for i in indices] if len(all_paths) == self._total_frames else ()
            names = self._current_names
            originals = getattr(win, 'base_images', ()) or ()
            images = [originals[i] for i in indices] if len(originals) == self._total_frames else self._current_images
            scale = getattr(win, 'current_scale_factor', 1.0)
            session_key = ('current', self._current_source_revision, tuple(map(id, self._current_images)))
        elif context is not None:
            indices, paths = context.source_indices, context.source_paths
            names = [frame.name for frame in context.frames]
            images = [frame.image for frame in context.frames]
            scale = context.source_scale_factor
            session_key = ('output', context.context_id)
        else:
            return None
        if len(paths) < 2 or len(paths) != len(indices) or len(paths) != len(names) or not all(paths):
            return session_key
        stamps = {}
        references = []
        try:
            for index, path, name, image in zip(indices, paths, names, images):
                path = os.path.normcase(os.path.abspath(path))
                loaded = getattr(image, 'fingerprint', ())
                fingerprint = (int(loaded[0]), int(loaded[1])) if loaded and len(loaded) == 2 else ()
                if path not in stamps:
                    if fingerprint and not legacy:
                        stamp = fingerprint
                    else:
                        stat = os.stat(path)
                        stamp = (stat.st_size, stat.st_mtime_ns)
                        if legacy:
                            stamp += (stat.st_ino,)
                    if context is not None and stamp[1] > context.created_at * 1e9:
                        return session_key
                    stamps[path] = stamp
                if fingerprint and fingerprint != stamps[path][:2]:
                    return session_key
                references.append((index, path, name))
        except OSError:
            return session_key
        # Multi-page and video frames can share a source path. Keep the ordered
        # frame references and original indices used by the Z mapping.
        reference = json.dumps((float(scale), sorted(references), stamps), sort_keys=True)
        return hashlib.sha256(reference.encode()).hexdigest()

    @classmethod
    def _load_calibration_lru(cls, settings) -> list[tuple[str, dict]]:
        raw = settings.value(cls._CALIBRATIONS_SETTINGS_KEY, "")
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, list):
                entries: list[tuple[str, dict]] = []
                for item in parsed:
                    if (isinstance(item, list) and len(item) == 2
                            and isinstance(item[0], str) and isinstance(item[1], dict)):
                        entries.append((item[0], item[1]))
                return entries[-cls._MAX_SAVED_CALIBRATIONS:]
        return []

    @classmethod
    def _write_calibration_lru(cls, settings, entries: list[tuple[str, dict]]) -> None:
        trimmed = entries[-cls._MAX_SAVED_CALIBRATIONS:]
        settings.setValue(
            cls._CALIBRATIONS_SETTINGS_KEY,
            json.dumps([[k, v] for k, v in trimmed], ensure_ascii=False, separators=(',', ':')),
        )

    def _migrate_legacy_calibration(self, settings, key, lru):
        settings.beginGroup('depthmap/calibration')
        try:
            if not settings.childKeys():
                return {}
            legacy_key = self._calibration_source_key(legacy=True)
            if not isinstance(legacy_key, str):
                return {}
            values = settings.value(legacy_key)
        finally:
            settings.endGroup()
        if isinstance(values, dict):
            self._write_calibration_lru(settings, [*lru, (key, values)])
            settings.remove(f'depthmap/calibration/{legacy_key}')
            return values
        return {}

    def _calibration_controls(self):
        return (
            ('physical', self.physical_chk), ('z_start', self.z_start), ('z_step', self.z_step),
            ('z_unit', self.z_unit), ('z_direction', self.z_direction), ('z_mapping', self.z_mapping),
            ('x_spacing', self.measurement_x_spacing), ('y_spacing', self.measurement_y_spacing),
        )

    def _restore_calibration(self):
        if self._source_mode not in self._calibration_keys:
            self._calibration_keys[self._source_mode] = self._calibration_source_key()
        key = self._calibration_keys[self._source_mode]
        if isinstance(key, str):
            settings = get_settings()
            lru = self._load_calibration_lru(settings)
            values = next((val for entry_key, val in reversed(lru) if entry_key == key), None)
            if values is None:
                values = self._migrate_legacy_calibration(settings, key, lru)
        else:
            values = getattr(self.window_main, '_depth_calibrations', {}).get(key, {})
        if not isinstance(values, dict):
            values = {}
        for name, control in self._calibration_controls():
            value = values.get(name)
            with QSignalBlocker(control):
                if isinstance(control, QCheckBox):
                    control.setChecked(value is True)
                elif isinstance(control, QComboBox):
                    control.setCurrentIndex(max(0, control.findData(value)) if value is not None else 0)
                else:
                    control.setValue(value if isinstance(value, (float, int)) and np.isfinite(value) else 0)
        self._calibration_dirty = False
        self._sync_progressive_controls()

    def _on_calibration_changed(self):
        self._calibration_dirty = True
        self._clear_measurement()

    def _save_calibration(self):
        key = self._calibration_keys.get(self._source_mode)
        if key is None or not self._calibration_dirty:
            return
        values = {}
        for name, control in self._calibration_controls():
            if isinstance(control, QCheckBox):
                values[name] = control.isChecked()
            elif isinstance(control, QComboBox):
                values[name] = control.currentData()
            else:
                values[name] = control.value()
        if isinstance(key, str):
            settings = get_settings()
            lru = [(k, v) for k, v in self._load_calibration_lru(settings) if k != key]
            lru.append((key, values))
            self._write_calibration_lru(settings, lru)
        elif self.window_main is not None:
            if not hasattr(self.window_main, '_depth_calibrations'):
                self.window_main._depth_calibrations = {}
            self.window_main._depth_calibrations[key] = values

    def _fill_textures(self):
        choice = self.texture_combo.currentData()
        with QSignalBlocker(self.texture_combo):
            self.texture_combo.clear()
            self.texture_combo.addItem(trans.t("depth_texture_auto"), "auto")
            if self._has_current_map():
                if self._matching_texture() is not None:
                    self.texture_combo.addItem(trans.t("depth_source_from_output"), "output")
                for index, capture_index in enumerate(self._map_indices):
                    name = self._map_names[index] if index < len(self._map_names) else ""
                    self.texture_combo.addItem(trans.t("compare_frame_of").format(
                        i=index + 1, n=len(self._map_frames), name=name),
                        ("frame", self._map_source_id, capture_index))
            self.texture_combo.addItem(trans.t("depth_texture_colormap"), "color")
            selected = self.texture_combo.findData(choice)
            self.texture_combo.setCurrentIndex(max(0, selected))
        if hasattr(self, "lbl_texture_source") and not self._has_current_map():
            self.lbl_texture_source.setText(trans.t("depth_no_map_yet"))


    def _physical_values(self, index):
        from utils.mesh_export import physical_depth
        if (not self.z_mapping.isChecked() or len(self._map_indices) != len(self._map_frames)
                or self.z_step.value() <= 0):
            raise ValueError(trans.t("depth_physical_missing"))
        unit = self.z_unit.currentData()
        if self._map_valid_mask is not None:
            index = np.where(self._map_valid_mask, index, np.nan)
        return physical_depth(index, self._map_indices, self.z_start.value() * unit,
                              self.z_step.value() * unit, self.z_direction.currentData())

    def _pixel_size(self):
        context = self._map_context if self._index01 is not None else self._source_context()
        return context.pixel_size_um if context is not None else self._current_pixel_size


    def _measurement_calibration(self):
        if (not self.physical_chk.isChecked() or not self.z_mapping.isChecked()
                or self.z_step.value() <= 0 or len(self._map_indices) < 2
                or len(self._map_indices) != len(self._map_frames)):
            return None, 'needs_z'
        source = self._pixel_size()
        spacing = (self.measurement_x_spacing.value() or source,
                   self.measurement_y_spacing.value() or source)
        if any(value is None or not np.isfinite(value) or value <= 0 for value in spacing):
            return None, 'needs_xy'
        unit = self.z_unit.currentData()
        try:
            return DepthCalibration.from_capture_order(spacing, self._map_indices,
                self.z_start.value() * unit, self.z_step.value() * unit,
                self.z_direction.currentData()), ''
        except ValueError:
            return None, 'needs_z'

    def _measurement_summary(self):
        result = self._measurement_result
        if result is None:
            return ''
        if isinstance(result, DepthProfile):
            return measurement_text('profile_result').format(distance=result.distance_um[-1],
                valid=result.valid_count, total=result.sample_count,
                coverage=result.valid_count / result.sample_count)
        step = (measurement_text('step_missing') if result.difference_um is None else
                measurement_text('step_result').format(height=result.difference_um))
        summaries = [step]
        for name, region in (('A', result.a), ('B', result.b)):
            mean = (measurement_text('region_missing') if region.mean_um is None else
                    f'{region.mean_um:.6g} µm')
            summaries.append(measurement_text('region_result').format(region=name, mean=mean,
                valid=region.valid_count, total=region.sample_count,
                coverage=region.valid_count / region.sample_count))
        return '\n'.join(summaries)

    def _update_measurement_controls(self):
        ready = self._has_current_map() and not self.preview_lbl.image_rect().isEmpty()
        calibration, unmet = self._measurement_calibration() if ready else (None, '')
        idle = self._measurement_worker is None
        self.measurement_coordinates[0].setEnabled(ready and idle and calibration is not None)
        self.measurement_coordinates[1].setEnabled(
            ready and idle and calibration is not None and self.preview_lbl.has_reference_region())
        for button in (self.btn_measure_profile, self.btn_measure_step):
            button.setEnabled(calibration is not None and idle)
        self.btn_measure_csv.setEnabled(ready and idle and self._measurement_result is not None)
        self.btn_measure_clear.setEnabled(not self._closing and
            (not idle or self.preview_lbl.has_selection() or self._measurement_result is not None))
        message = self._measurement_message
        if not message and unmet:
            message = measurement_text(unmet).format(appearance=trans.t('watermark_section_appearance'),
                physical=trans.t('depth_physical'))
        status = '\n'.join(filter(None, (self._measurement_summary(), message)))
        self.measurement_status.setText(status)
        self.measurement_status.setVisible(bool(status) and not self._closing)

    def _clear_measurement(self):
        worker, self._measurement_worker = self._measurement_worker, None
        self._disconnect_worker(worker)
        _orphan_worker(worker)
        self._measurement_result = None
        self._measurement_message = ''
        self.preview_lbl.clear_selection()
        layout_changed = any(not row.isHidden() for row in self.measurement_coordinates)
        for row in self.measurement_coordinates:
            row.hide()
        if not self.measurement_plot.isHidden():
            self.measurement_plot.set_profile(None)
            layout_changed = True
        if layout_changed:
            self._refresh_preview()
        self._update_measurement_controls()

    def _begin_measurement(self, mode):
        if not self.btn_measure_profile.isEnabled():
            return
        self._clear_measurement()
        self.preview_lbl.begin_selection(mode)
        for index, row in enumerate(self.measurement_coordinates):
            row.begin(mode, self._index01.shape)
            row.setVisible(index == 0 or mode == 'step')
        self._measurement_message = measurement_text('select_line' if mode == 'profile' else 'select_a')
        self._refresh_preview()

    def _measure_selection(self, mode, selection):
        calibration, _ = self._measurement_calibration()
        if not self._has_current_map() or calibration is None:
            self._clear_measurement()
            return
        if mode == 'step' and len(selection) == 1:
            self._measurement_message = measurement_text('select_b')
            self._update_measurement_controls()
            return
        self._measurement_result = None
        if not self.measurement_plot.isHidden():
            self.measurement_plot.set_profile(None)
            self._refresh_preview()
        context = self._map_context
        offset = self._domain_metadata()['offset']
        if context is not None and context.roi_rect and context.roi_mode != 'paste':
            offset = context.roi_rect[:2]
        measure = sample_profile if mode == 'profile' else measure_step
        self._start_measurement_job(partial(measure, self._index01, self._map_valid_mask,
            calibration, *selection, offset=tuple(offset)))

    def _start_measurement_job(self, job, *, exporting=False):
        worker = DepthMeasurementWorker(job, self)
        self._measurement_worker = worker
        self._bind_worker(worker, ((worker.finished,
            lambda: self._measurement_finished(worker, exporting)),))
        self._measurement_message = measurement_text('saving' if exporting else 'processing')
        self._update_measurement_controls()
        try:
            worker.start()
        except Exception as exc:
            worker.error = str(exc)
            self._measurement_finished(worker, exporting)

    def _measurement_finished(self, worker, exporting):
        if worker is not self._measurement_worker:
            return
        self._measurement_worker = None
        self._disconnect_worker(worker)
        worker.deleteLater()
        self._measurement_message = ''
        if worker.error is not None:
            self._measurement_message = measurement_text('csv_failed' if exporting else 'failed').format(
                error=worker.error)
        elif exporting and worker.result is not None:
            remember_image_save(worker.result)
            self._measurement_message = measurement_text('saved').format(path=worker.result)
        elif not exporting and worker.result is not None:
            self._measurement_result = worker.result
            if isinstance(worker.result, DepthProfile):
                self.measurement_plot.set_profile(worker.result)
                self._refresh_preview()
        self._update_measurement_controls()

    def _save_measurement_csv(self):
        if not self._require_source_revision():
            return
        result = self._measurement_result
        if result is None or not self.btn_measure_csv.isEnabled():
            return
        name = 'depth_profile.csv' if isinstance(result, DepthProfile) else 'depth_step.csv'
        path, _ = FileDialog.getSaveFileName(self, measurement_text('export'),
            os.path.join(image_save_dir(), name), 'CSV (*.csv)')
        if (not path or not self._require_source_revision()
                or self._measurement_result is not result or not self.btn_measure_csv.isEnabled()):
            return
        if not path.lower().endswith('.csv'):
            self._measurement_message = measurement_text('csv_extension')
            self._update_measurement_controls()
            return
        try:
            self._safe_export_paths((path,))
        except (ValueError, OSError) as exc:
            self._measurement_message = measurement_text('csv_failed').format(error=exc)
            self._update_measurement_controls()
            return
        self._start_measurement_job(partial(write_measurement_csv, path, result,
            self._export_source_paths()), exporting=True)

    def _save_contrast_map(self):
        if not self._require_source_revision():
            return
        exporter = getattr(self.window_main, "export_manager", None)
        if exporter is not None and hasattr(exporter, "export_contrast_map_dialog"):
            exporter.export_contrast_map_dialog()

    def _save_physical(self):
        if not self._require_current_map():
            return
        path, _ = FileDialog.getSaveFileName(self, trans.t("depth_save_physical"),
            self._default_path(image_save_dir(), raw=True), "TIFF (*.tif *.tiff)")
        if not path or not self._require_current_map():
            return
        try:
            if os.path.splitext(path)[1].lower() not in ('.tif', '.tiff'):
                raise ValueError(trans.t('depth_raw_needs_tiff'))
            self._safe_export_paths([path])
            if (not self.z_mapping.isChecked() or len(self._map_indices) != len(self._map_frames)
                    or self.z_step.value() <= 0):
                raise ValueError(trans.t('depth_physical_missing'))
            unit = self.z_unit.currentData()
            options = {'indices': tuple(self._map_indices), 'z0': self.z_start.value() * unit,
                       'step': self.z_step.value() * unit, 'direction': self.z_direction.currentData(),
                       'context': self._map_context,
                       'metadata': {**self._map_provenance(), 'unit': 'um', 'missing': 'NaN'}}
            self._start_image_export(path, 'physical', options)
        except Exception as exc:
            self.status_lbl.setText(str(exc))

    def _domain_metadata(self):
        context = self._map_context
        frame = context.frames[0] if context is not None and context.frames else None
        return {"offset": [frame.offset_x, frame.offset_y] if frame else [0, 0],
                "shape": list(self._index01.shape) if self._index01 is not None else None}

    def _map_provenance(self):
        context = self._map_context
        return {'method': self._map_method, 'parameters': dict(self._map_parameters),
                'focus_source': 'render' if self._map_rendered else 'compute',
                'source_indices': list(self._map_indices), 'source_names': list(self._map_names),
                'alignment': self._map_alignment, 'alignment_steps': list(self._map_alignment_steps),
                'registration_parameters': self._map_registration_parameters,
                'domain': self._domain_metadata(), 'roi_rect': context.roi_rect if context else None,
                'roi_mode': context.roi_mode if context and context.roi_rect else 'full'}

    def _apply_method_availability(self):
        """Keep unavailable methods visible with their explanations."""
        from core.multi_focus_fusion import is_ai_fusion_available

        apply_method_availability(self.method_combo, depth_algorithms(), self.window_main,
                                  ai_available=bool(is_ai_fusion_available()))

    def _current_window_method(self):
        w = self.window_main
        keys = {spec.id for spec in depth_algorithms()}
        context = self._source_context()
        if context is not None and context.algorithm in keys:
            return context.algorithm
        # Prefer the active fusion method when it has a depth runner.
        helper = getattr(w, "current_fusion_method", None)
        if callable(helper):
            code = helper()
            if code in keys:
                return code
        return FUSION_DEFAULT

    def _load_custom_schemes(self):
        try:
            raw = get_settings().value("depthmap/custom_schemes", "")
            data = json.loads(raw) if raw else []
            return {s["name"]: [(float(p), c) for p, c in s["stops"]] for s in data}
        except Exception:
            return {}

    def _save_custom_schemes(self):
        data = [{"name": k, "stops": v} for k, v in self._custom.items()]
        get_settings().setValue("depthmap/custom_schemes", json.dumps(data))

    def _fill_colormaps(self):
        self.map_combo.blockSignals(True)
        self.map_combo.clear()
        # 灰度是论文图的常见需求，但不在 cv2 伪彩表里，手动补上
        entries = [("gray", False), ("gray_r", False)] + cmap.builtin_choices()
        for cid, _rev in entries:
            lut = cmap.get_lut(cid)
            strip = cmap.lut_preview_bgr(lut)
            rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                          3 * rgb.shape[1], QImage.Format.Format_RGB888)
            self.map_combo.addItem(QIcon(QPixmap.fromImage(qimg)), cid, cid)
        for name in sorted(self._custom):
            cid = f"custom:{name}"
            lut = cmap.build_lut_from_stops(self._custom[name])
            strip = cmap.lut_preview_bgr(lut)
            rgb = cv2.cvtColor(strip, cv2.COLOR_BGR2RGB)
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                          3 * rgb.shape[1], QImage.Format.Format_RGB888)
            self.map_combo.addItem(QIcon(QPixmap.fromImage(qimg)), name, cid)
        self.map_combo.blockSignals(False)

    def _selected_colormap(self):
        cid = self.map_combo.currentData()
        stops = None
        if cid and cid.startswith("custom:"):
            stops = self._custom.get(cid.split(":", 1)[1])
        return cid or _DEFAULT_METHOD_COLORMAP, stops

    def _edit_custom_scheme(self):
        dlg = _CustomSchemeDialog(trans.t("depth_new_scheme_default"),
                                  cmap.default_stops(), self)
        dlg.listw.itemDoubleClicked.connect(dlg._edit_stop)
        if dlg.exec():
            name = dlg.name_edit.text().strip() or trans.t("depth_new_scheme_default")
            self._custom[name] = [(float(p), c) for p, c in dlg.stops]
            self._save_custom_schemes()
            self._fill_colormaps()
            i = self.map_combo.findData(f"custom:{name}")
            if i >= 0:
                self.map_combo.setCurrentIndex(i)
            self._refresh_preview()

    # ------------------------------------------------------------------
    def _update_source_summary(self) -> None:
        """Show the frames and output the current map is based on."""
        label = getattr(self, "lbl_source", None)
        if label is None:
            return
        record = self._saved_output(self.method_combo.currentData(), self._parameters_for(self.method_combo.currentData()))
        context = self._source_context()
        images = ([frame.image for frame in context.frames] if context is not None
                  else self._current_images if self._source_mode == "current" else [])
        source = (trans.t("depth_source_from_output") if self._source_mode == "output"
                  else trans.t("depth_source_current"))
        total = self._total_frames if self._source_mode == "current" else len(images)
        parts = [source, f"{len(images)}/{total}"]
        if self._source_mode == "current":
            parts.append(self.align_combo.currentText())
        if context is not None:
            parts.extend((self._source_record.label, context.alignment))
            if record is None and self._source_record.kind == 'fusion':
                parts.append(trans.t('depth_estimate_only'))
            label.setToolTip("\n".join(frame.name for frame in context.frames))
        else:
            label.setToolTip("\n".join(self._current_names))
        if record is not None:
            saved = trans.t(get_fusion(record.context.algorithm).label_key)
            parts.append(trans.t('depth_saved_measure').format(method=saved))
            if record is not self._source_record:
                parts.append(record.label)
        label.setText(" · ".join(parts) if len(images) >= 2 else
                      trans.t("depth_need_two_frames").format(n=len(images)))
        if self._source_mode == "output" and context is None:
            label.setText(trans.t("retouch_source_not_recorded"))

    def _mark_stale(self):
        self._export_after_surface = False
        self._visual_revision += 1
        self._visual_ready_revision = -1
        if self._visual_worker is not None:
            self._visual_worker.cancel()
        if self._index01 is not None:
            self._stale = True
            self.status_lbl.setText(trans.t("depth_stale"))
        self.preview_lbl.set_domain_shape(None)
        self._clear_measurement()
        self._mesh_height = None
        self._mesh_texture = None
        self._surface_height = None
        self._surface_texture = None
        self._surface_extent = None
        self._surface_lut = None
        self.surface.set_surface(None, None)

    def _on_method_changed(self):
        self._sync_method_controls()
        self._update_source_summary()
        self._invalidate_computation()
        self._load_rendered_depth()

    def _invalidate_computation(self):
        self._request += 1
        self._mark_stale()
        if self._worker is not None:
            self._cancelling = True
            self._worker.cancel()
            self.status_lbl.setText(trans.t("depth_cancelling"))
        elif self._index01 is None:
            self.status_lbl.setText(trans.t("depth_no_map_yet"))
        self._reconcile_controls()

    def _parameters_for(self, method):
        key = (self._source_mode, method)
        if key not in self._method_drafts:
            getter = getattr(self.window_main, 'fusion_parameters_for', None)
            parameters = (getter(method, depth=True) if callable(getter)
                          else resolve_fusion_parameters(method, depth=True))
            record = self._saved_output(method)
            context = record.context if record is not None else self._source_context()
            if context is not None and context.algorithm == method:
                saved = (context.rendered_depth.parameters if record is not None
                         else context.parameters.get('fusion_parameters', context.parameters))
                allowed = {spec.key for spec in get_fusion(method).depth.parameters}
                parameters.update({k: v for k, v in saved.items() if k in allowed})
            self._method_drafts[key] = resolve_fusion_parameters(method, parameters, depth=True)
        return self._method_drafts[key]

    def _sync_method_controls(self):
        method = self.method_combo.currentData()
        self.fusion_parameter_panel.set_parameters(
            get_fusion(method).depth.parameters, self._parameters_for(method))

    def _on_parameter_changed(self, values):
        key = (self._source_mode, self.method_combo.currentData())
        if self._method_drafts[key] != values:
            self._edited_method_parameters.add(key)
            self._method_drafts[key] = dict(values)
            self._invalidate_computation()
            self._update_source_summary()
            self._load_rendered_depth()

    def _sync_registration_controls(self):
        method = self.align_combo.currentData()
        if method not in self._registration_drafts:
            getter = getattr(self.window_main, 'registration_parameters_for', None)
            self._registration_drafts[method] = (getter(method) if callable(getter)
                else desktop_registration_parameters(method))
        specs = registration_parameter_specs(method)
        self.registration_parameter_panel.set_parameters(
            specs, self._registration_drafts[method],
            visible_parameters=('failure_policy',) if method == 'openfocus' else None)
        self.registration_parameter_panel.setVisible(bool(self.registration_parameter_panel.editors))

    def _on_alignment_changed(self):
        self._sync_registration_controls()
        self._reset_saved_parameters()
        self._invalidate_computation()
        self._load_rendered_depth()

    def _on_registration_parameter_changed(self, values):
        self._registration_drafts[self.align_combo.currentData()] = dict(values)
        self._reset_saved_parameters()
        self._invalidate_computation()
        self._load_rendered_depth()

    def _update_overlay_availability(self):
        base = self._matching_texture()
        self._overlay_available = base is not None
        if not self._overlay_available and self.overlay_chk.isChecked():
            with QSignalBlocker(self.overlay_chk):
                self.overlay_chk.setChecked(False)
        self.overlay_chk.setEnabled(self._overlay_available)
        hint = (trans.t("depth_overlay_hint") if self._overlay_available
                else trans.t("depth_overlay_missing"))
        self.overlay_chk.setToolTip(hint)
        self._sync_progressive_controls()

    def _sync_progressive_controls(self) -> None:
        """Show dependent rows only while the mode that uses them is active.

        Widgets keep their values while hidden, so switching a mode off and
        back restores the previous calibration/opacity instead of resetting it.
        """
        physical = self.physical_chk.isChecked()
        self.physical_panel.setVisible(physical)
        self.btn_save_physical.setVisible(physical)
        self.relief_row.setVisible(not physical)
        self.relief_spin.setEnabled(not physical)
        show_opacity = self._overlay_available and self.overlay_chk.isChecked()
        self.opacity_spin.setVisible(show_opacity)
        self.opacity_spin.setEnabled(show_opacity)

    def _on_physical_toggled(self, _checked: bool) -> None:
        self._sync_progressive_controls()
        self._refresh_preview()

    def _on_overlay_toggled(self, _checked: bool) -> None:
        self._sync_progressive_controls()
        self._refresh_preview()

    def _set_lighting_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        if hasattr(self, "btn_lighting_toggle"):
            self.btn_lighting_toggle.setArrowType(
                Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
            )
        if hasattr(self, "lighting_group"):
            self.lighting_group.setVisible(expanded)
        if hasattr(self, "surface"):
            self.surface.update()

    def set_fullscreen(self, enabled: bool) -> None:
        """Toggle fullscreen mode on the depth-map workspace."""
        ctl = getattr(self, "_workspace_window_ctl", None)
        if ctl is not None:
            ctl.set_fullscreen(enabled)

    def toggle_fullscreen(self) -> None:
        """Flip between windowed/maximized and fullscreen mode."""
        self.set_fullscreen(not self.isFullScreen())

    def _on_window_state_changed(self) -> None:
        if hasattr(self, "_resize_timer") and hasattr(self, "btn_save_3d"):
            self._refresh_preview()
        if hasattr(self, "surface"):
            self.surface.update()

    def resizeEvent(self, event):
        """拖大/最大化窗口后预览要跟着重排（防抖 120ms）。"""
        super().resizeEvent(event)
        if hasattr(self, '_resize_timer') and hasattr(self, 'btn_save_3d'):
            self._refresh_preview()

    def _images(self):
        if self._source_mode == "output":
            context = self._source_context()
            frames = [frame.image for frame in context.frames] if context else []
        else:
            frames = self._current_images
        return frames if len(frames) >= 2 else None

    def _source_revision_matches(self):
        return self._current_source_revision == getattr(self.window_main, 'source_revision', 0)

    def _require_source_revision(self):
        if self._source_revision_matches():
            return not self._closing
        self._reconcile_controls()
        return False

    def _has_current_map(self):
        return (self._source_revision_matches() and self._index01 is not None and not self._stale
                and self._map_request == self._request and not self._closing
                and self._worker is None and self._export_worker is None)

    def _reconcile_controls(self):
        busy = self._worker is not None or self._export_worker is not None
        self.compute_btn.setVisible(True)
        index = self.method_combo.currentIndex()
        item = self.method_combo.model().item(index)
        available = ((item is not None and item.isEnabled()) or
                     (self._map_rendered and self._has_current_map()))
        reason = (self.method_combo.itemData(index, Qt.ItemDataRole.ToolTipRole)
                  if not available else "")
        self.compute_btn.setEnabled(
            self._source_revision_matches() and not self._closing and not busy
            and bool(self._images()) and available)
        self.compute_btn.setToolTip("\n\n".join(
            text for text in (trans.t("depth_manual_compute_hint"), reason) if text))
        if reason and not busy and not self._closing and not self._has_current_map():
            self.status_lbl.setText(reason)
        self.cancel_btn.setVisible(busy and not self._closing)
        self.cancel_btn.setEnabled(not self._closing and busy and not self._cancelling)
        self._side_controls.setEnabled(not self._closing and self._export_worker is None)
        uses_alignment = self._source_mode == 'current'
        self.align_combo.setEnabled(uses_alignment)
        self._source_form.setRowVisible(self.align_combo, uses_alignment)
        self.registration_parameter_panel.setEnabled(uses_alignment)
        if not uses_alignment:
            self.registration_parameter_panel.hide()
        self.texture_combo.setEnabled(self._has_current_map())
        self.lbl_map_state.setVisible(self._index01 is not None and
            (self._stale or self._map_request != self._request))
        self._update_overlay_availability()
        self._update_export_state()
        self._update_measurement_controls()
        self.btn_save_contrast.setEnabled(self._source_revision_matches() and not self._closing)
        if not self._source_revision_matches():
            self.status_lbl.setText(trans.t('msg_dialog_stack_changed'))

    def _compute(self):
        if not self._require_source_revision() or self._worker is not None or self._export_worker is not None:
            return
        for editor in self.fusion_parameter_panel.editors.values():
            if isinstance(editor, StepperSpinBox):
                editor.interpretText()
        if self._load_rendered_depth():
            return
        self._apply_method_availability()
        uses_alignment = self._source_context() is None
        combos = (self.method_combo, self.align_combo) if uses_alignment else (self.method_combo,)
        for combo in combos:
            if not selected_item_enabled(combo):
                self.status_lbl.setText(combo.currentData(Qt.ItemDataRole.ToolTipRole) or '')
                return
        if (uses_alignment and not experimental_enabled(self.window_main)
                and alignment_is_experimental(self.align_combo.currentData())):
            self.status_lbl.setText(trans.t('experimental_locked_hint'))
            return
        for editor in self.registration_parameter_panel.editors.values():
            if isinstance(editor, StepperSpinBox):
                editor.interpretText()
        self._start_depth()

    def _reset_saved_parameters(self):
        for key in tuple(self._method_drafts):
            if key[0] == 'current' and key not in self._edited_method_parameters:
                del self._method_drafts[key]
        self._sync_method_controls()
        self._update_source_summary()

    def _saved_output(self, method, parameters=None):
        """Prefer the selected output, then use the newest matching history entry."""
        from core.workers import _ordered_openfocus_registration
        context = self._source_context()
        if self._source_mode == 'output' and context is None:
            return None
        selected = (self._source_record,) if context is not None else ()
        for record in (*selected, *self._workspace_outputs):
            candidate = record.context
            depth = (candidate.rendered_depth if parameters is None
                     else candidate.matching_depth(method, parameters))
            if depth is None or candidate.algorithm != method:
                continue
            if record is self._source_record and context is not None:
                if record.kind == 'fusion':
                    return record
                continue
            if context is not None:
                if candidate.same_depth_domain(context):
                    return record
                continue
            if (not self._current_images or candidate.roi_rect is not None
                    or depth.index.shape != self._current_images[0].shape[:2]
                    or not candidate.matches_stack(self._current_source_revision, self._current_indices)
                    or candidate.parameters.get('defect_mask_path')
                    or candidate.parameters.get('sensor_denoise')
                    or candidate.parameters.get('auto_defect_repair')):
                continue
            reverse = get_fusion(method).sort_frames and self._reverse_order
            if depth.reverse_order != reverse:
                continue
            alignment = self.align_combo.currentData()
            if candidate.matches_registration(alignment, self._registration_drafts[alignment],
                    self._registration_settings['reg_downscale_width'],
                    _ordered_openfocus_registration(alignment, method, 'desc' if reverse else 'asc')):
                return record
        return None

    def _load_rendered_depth(self):
        method = self.method_combo.currentData()
        record = self._saved_output(method, self._parameters_for(method))
        if record is None:
            return False
        if not (self._has_current_map() and self._map_rendered):
            self._start_depth(saved_output=record)
        return True

    def _start_depth(self, saved_output=None):
        if not self._require_source_revision() or self._worker is not None or self._export_worker is not None:
            return
        method = self.method_combo.currentData()
        imgs = self._images()
        if not imgs:
            self.status_lbl.setText(trans.t("depth_need_stack"))
            self._reconcile_controls()
            return
        record = saved_output or (self._source_record if self._source_mode == 'output' else None)
        context = record.context if record is not None else None
        rendered_depth = context.rendered_depth if saved_output is not None else None
        if saved_output is not None:
            imgs = [frame.image for frame in context.frames]
        parameters = dict(self._parameters_for(method))
        reverse = (context.parameters.get("sort_mode") == "desc" if context is not None
                   else self._reverse_order)
        self._request += 1
        self._mark_stale()
        self._cancelling = False
        self._worker_outcome = None
        worker = DepthWorker(imgs, method, self._use_gpu, parameters, self)
        worker.reverse_order = get_fusion(method).sort_frames and reverse
        worker.rendered_depth = rendered_depth
        if rendered_depth is not None:
            worker.reverse_order = rendered_depth.reverse_order
        worker.source_frames = context.frames if context is not None else ()
        worker.alignment = self.align_combo.currentData() if context is None else "none"
        worker.registration_settings = dict(self._registration_settings)
        worker.registration_settings['registration_parameters'] = self.registration_parameter_panel.values()
        worker.request = self._request
        worker.parameters = parameters
        worker.context = context
        worker.source_paths = (source_paths(getattr(record, 'source_paths', ()),
                                            getattr(context, 'source_paths', ()))
                               if record is not None else self._current_source_paths
                               if self._source_mode == 'current' else ())
        worker.output_texture = record.image if context is not None else None
        worker.output_label = record.label if context is not None else ''
        worker.source_mode = self._source_mode
        worker.source_id = context.context_id if context is not None else 'current'
        worker.source_indices = list(context.source_indices if context is not None else self._current_indices)
        worker.icc_profile = (getattr(context, "icc_profile", b"") if context is not None
                              else self._current_icc_profile)
        if context is not None:
            worker.linear_dng_metadata = getattr(context, "linear_dng_metadata", None)
        elif self._source_mode == "current":
            worker.linear_dng_metadata = self._current_linear_dng_metadata
        else:
            # Historical output with no context: do not borrow the current stack.
            worker.linear_dng_metadata = None
        names = [frame.name for frame in context.frames] if context else self._current_names
        worker.source_names = [names[i] if i < len(names) else "" for i in range(len(imgs))]
        if worker.reverse_order:
            worker.source_indices.reverse()
            worker.source_names.reverse()
        self._worker = worker
        self._bind_worker(worker, ((worker.progress, lambda i, n, w=worker: self._progress(i, n, w)),
            (worker.ok, lambda index, w=worker: self._computed(index, w)),
            (worker.failed, lambda message, w=worker: self._failed(message, w)),
            (worker.finished, lambda w=worker: self._worker_finished(w))))
        if rendered_depth is not None:
            self.status_lbl.setText(trans.t('depth_rendered_preparing'))
            self.preview_lbl.setText(trans.t('depth_rendered_preparing'))
        else:
            self.status_lbl.setText(trans.t('depth_computing_ai') if get_fusion(method).neural
                else trans.t('depth_computing').format(i=0, n=len(imgs)))
        self._reconcile_controls()
        try:
            worker.start()
        except Exception as exc:
            self._worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _cancel(self):
        worker = self._export_worker or self._worker
        if worker is None or self._closing:
            return
        self._cancelling = True
        worker.cancel()
        self.status_lbl.setText(trans.t("depth_cancelling"))
        self._reconcile_controls()

    def _accepts_worker(self, worker):
        return (not self._closing and not self._cancelling and worker is not None
                and worker is self._worker and worker.request == self._request)

    def _progress(self, i, n, worker):
        if not self._accepts_worker(worker):
            return
        self.status_lbl.setText(trans.t("depth_computing_ai")
            if get_fusion(worker._method).neural else
            trans.t("depth_computing").format(i=i, n=n))

    def _computed(self, index01, worker):
        if self._accepts_worker(worker):
            self._worker_outcome = ("ok", np.asarray(index01, np.float32))

    def _failed(self, msg, worker):
        if self._accepts_worker(worker):
            self._worker_outcome = ("failed", msg)

    def _worker_finished(self, worker):
        if worker is not self._worker:
            return
        self._worker = None
        worker.deleteLater()
        if self._closing:
            return
        outcome, self._worker_outcome = self._worker_outcome, None
        cancelled = self._cancelling or worker._cancelled or worker.request != self._request
        self._cancelling = False
        try:
            from utils.feature_telemetry import (
                is_feature_telemetry_enabled,
                profile_stack_inputs,
                record_feature_event,
            )
            dm_profile = (
                profile_stack_inputs(
                    frames=getattr(worker, "_images", None),
                    paths=getattr(worker, "source_paths", ()),
                )
                if is_feature_telemetry_enabled()
                else {}
            )
            if not cancelled and outcome is not None and outcome[0] == "ok":
                self._index01 = outcome[1]
                self._map_valid_mask = worker.valid_mask
                self._map_frames = list(worker._images)
                self._map_indices = worker.source_indices
                self._map_names = worker.source_names
                self._map_parameters = {**worker.parameters, "reverse_order": worker.reverse_order}
                self._map_rendered = worker.rendered_depth is not None
                self._map_context = worker.context
                self._map_source_paths = getattr(worker, 'source_paths', ())
                self._map_linear_dng_metadata = getattr(worker, "linear_dng_metadata", None)
                self._map_icc_profile = worker.icc_profile
                self._map_output_texture = worker.output_texture
                self._map_output_label = worker.output_label
                self._map_source_mode = worker.source_mode
                self._map_source_id = worker.source_id
                self._map_alignment = worker.context.alignment if worker.context else worker.alignment
                self._map_alignment_steps = (worker.context.alignment_steps if worker.context
                    else alignment_steps(worker.alignment))
                self._map_registration_parameters = (worker.context.parameters.get('registration_parameters', {})
                    if worker.context else worker.registration_settings.get('registration_parameters', {}))
                self.z_mapping.setToolTip(trans.t("depth_axis_hint") + "\n" +
                    ", ".join(str(i + 1) for i in self._map_indices))
                self._map_method = worker._method
                self._map_request = worker.request
                self._stale = False
                self.status_lbl.setText(trans.t(
                    'depth_rendered_preparing' if self._map_rendered else 'depth_ready'))
                self._fill_textures()
                self._refresh_preview()
                record_feature_event(
                    feature="depth_map",
                    outcome="success",
                    source="gui",
                    fusion_method=getattr(worker, "_method", None),
                    align_method=self._map_alignment,
                    **dm_profile,
                )
            elif cancelled or outcome is not None and outcome == ("failed", "cancelled"):
                self.status_lbl.setText(trans.t("depth_cancelled"))
                record_feature_event(
                    feature="depth_map",
                    outcome="cancelled",
                    source="gui",
                    fusion_method=getattr(worker, "_method", None),
                    align_method=getattr(worker, "alignment", None),
                    **dm_profile,
                )
            elif outcome is not None and outcome[0] == "failed":
                self.status_lbl.setText(outcome[1])
                record_feature_event(
                    feature="depth_map",
                    outcome="failed",
                    source="gui",
                    fusion_method=getattr(worker, "_method", None),
                    align_method=getattr(worker, "alignment", None),
                    error_code=outcome[1],
                    **dm_profile,
                )
            else:
                self.status_lbl.setText(trans.t("depth_no_outcome"))
                record_feature_event(
                    feature="depth_map",
                    outcome="failed",
                    source="gui",
                    fusion_method=getattr(worker, "_method", None),
                    align_method=getattr(worker, "alignment", None),
                    error_code="other",
                    **dm_profile,
                )
        finally:
            self._reconcile_controls()
        if worker.request != self._request:
            self._load_rendered_depth()

    def _update_export_state(self):
        current = self._has_current_map()
        for name in ("btn_save_color", "btn_save_raw", "btn_save_3d",
                     "btn_save_indices", "btn_save_render"):
            getattr(self, name).setEnabled(current)
        surface_ready = (current and self._visual_ready_revision == self._visual_revision
                         and (self._mesh_height is not None or self._map_only_view()))
        self.btn_save_3d.setEnabled(surface_ready)
        for name in ("btn_save_html_3d", "btn_export_anaglyph", "btn_export_stereo_pair",
                     "btn_export_turntable", "btn_export_html_3d"):
            btn = getattr(self, name, None)
            if btn is not None:
                btn.setEnabled(surface_ready)
        self.btn_save_physical.setEnabled(current and self.physical_chk.isChecked())

    def _matching_texture_metadata(self):
        """Linear metadata for the texture _matching_texture() selected.

        A completed map uses the metadata captured with that map. A historical
        output source uses its render context, and only the current stack
        source falls back to the window value. This keeps another stack's
        calibration from being applied to an older output or baked pixels.
        """
        if self._index01 is not None:
            metadata = getattr(self, "_map_linear_dng_metadata", None)
            if metadata is None:
                metadata = getattr(self._map_context, "linear_dng_metadata", None)
            return metadata
        context = self._source_context()
        if context is not None:
            return getattr(context, "linear_dng_metadata", None)
        if self._source_mode == "output":
            # A historical output without its own render context must not
            # inherit the currently loaded stack's calibration.
            return None
        return getattr(self, "_current_linear_dng_metadata", None)

    # ------------------------------------------------------------------
    def _refresh_preview(self):
        if self._closing:
            return
        self._visual_revision += 1
        self._visual_ready_revision = -1
        if self._visual_worker is not None:
            self._visual_worker.cancel()
        self._refresh_visuals()
        self._resize_timer.start()
        self._reconcile_controls()

    def _refresh_visuals(self):
        if self._stale:
            return
        try:
            cid, stops = self._selected_colormap()
            lut = cmap.colorize(np.linspace(0, 1, 256, dtype=np.float32)[None, :],
                                cid, invert=self.invert_chk.isChecked(),
                                gamma=self.gamma_spin.value(), custom_stops=stops)[0]
        except Exception:
            lut = cmap.get_lut(_DEFAULT_METHOD_COLORMAP)
        # Both the classical measures and the neural one report a frame
        # index, so the legend keeps the frame count at its right end.
        frames = self._map_frames if self._index01 is not None else (self._images() or [])
        labels = ["1", f"{(len(frames) + 1) / 2:g}", str(len(frames))]
        if (self.physical_chk.isChecked() and self.z_mapping.isChecked()
                and self.z_step.value() > 0 and len(self._map_indices) >= 2):
            unit = self.z_unit.currentData()
            positions = (self.z_start.value() + np.asarray(self._map_indices) *
                         self.z_step.value() * self.z_direction.currentData()) * unit
            values = np.interp([0, (len(positions) - 1) / 2, len(positions) - 1],
                               np.arange(len(positions)), positions)
            labels = [f"{value:g} µm" for value in values]
        self.legend.set_lut(lut, labels[2], labels[0], labels[1])
        self._surface_lut = lut
        self.surface.set_colormap_lut(lut)
        if self._index01 is None:
            self.legend.update()

    def _map_only_view(self):
        return self._map_rendered and self.tabs.currentIndex() == 0

    def _visual_snapshot(self):
        options = self._color_options()
        choice = self.texture_combo.currentData()
        texture = None
        texture_color = choice == 'color'
        if texture_color:
            self._texture_description = trans.t('depth_texture_colormap')
            self._texture_identity = {'kind': 'colormap', 'colormap': options['colormap']}
        else:
            texture = self._matching_texture() if choice in ('auto', 'output') else None
            if texture is not None:
                self._texture_description = trans.t('depth_texture_output_resolved').format(name=self._map_output_label)
                self._texture_identity = {'kind': 'output', 'context_id': self._map_source_id,
                                          'name': self._map_output_label}
            else:
                frame_index = 0 if choice == 'auto' and self._map_frames else None
                if isinstance(choice, tuple) and choice[:2] == ('frame', self._map_source_id):
                    try:
                        frame_index = self._map_indices.index(choice[2])
                    except ValueError:
                        frame_index = None
                if frame_index is not None:
                    texture = self._map_frames[frame_index]
                    name = self._map_names[frame_index] if frame_index < len(self._map_names) else ''
                    self._texture_description = trans.t('depth_texture_frame_resolved').format(
                        i=frame_index + 1, n=len(self._map_frames), name=name)
                    self._texture_identity = {'kind': 'frame', 'source_id': self._map_source_id,
                        'capture_index': self._map_indices[frame_index], 'name': name}
        unit = self.z_unit.currentData()
        target = self.preview_lbl.size()
        return {'index': self._index01, 'mask': self._map_valid_mask, 'color': options,
                'map_only': self._map_only_view(),
                'map_key': (self._map_request, id(self._index01)),
                'overlay_identity': (id(self._map_output_texture), bool(options['overlay'] is not None)),
                'texture': texture, 'texture_color': texture_color,
                'texture_identity': (repr(self._texture_identity), id(self._map_output_texture),
                                     tuple(id(f) for f in self._map_frames)),
                'texture_metadata': getattr(self, '_map_linear_dng_metadata', None),
                'physical': self.physical_chk.isChecked(), 'z_enabled': self.z_mapping.isChecked(),
                'indices': tuple(self._map_indices), 'z0': self.z_start.value() * unit,
                'step': self.z_step.value() * unit, 'direction': self.z_direction.currentData(),
                'pixel_size': self._pixel_size(), 'mesh_size': self.mesh_size.value(),
                'relief': self.relief_spin.value() / 100.0,
                'preview_dpr': self.preview_lbl.devicePixelRatioF(),
                'preview_size': (max(1, target.width()), max(1, target.height()))}

    def _start_visual(self):
        if self._closing or self._index01 is None or self._stale or self._map_request != self._request:
            return
        if self._visual_worker is not None:
            return
        worker = None
        try:
            snapshot = self._visual_snapshot()
            worker = DepthVisualWorker(snapshot, self._visual_cache, self)
            worker.revision = self._visual_revision
            worker.map_request = self._map_request
            self._visual_outcome = None
            self._visual_worker = worker
            self._bind_worker(worker, ((worker.ok, lambda result, w=worker: self._visual_result(w, result, None)),
                (worker.failed, lambda error, w=worker: self._visual_result(w, None, error)),
                (worker.finished, lambda w=worker: self._visual_finished(w))))
            worker.start()
        except Exception as exc:
            if worker is not None:
                self._disconnect_worker(worker)
                worker.deleteLater()
            self._visual_worker = None
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _visual_result(self, worker, result, error):
        if (not self._closing and worker is self._visual_worker and
                worker.revision == self._visual_revision and worker.map_request == self._map_request):
            self._visual_outcome = (result, error)

    def _visual_finished(self, worker):
        if worker is not self._visual_worker:
            return
        self._visual_worker = None
        worker.deleteLater()
        if self._closing:
            return
        outcome, self._visual_outcome = self._visual_outcome, None
        if worker.revision != self._visual_revision or worker.map_request != self._map_request:
            self._resize_timer.start(0)
            return
        if outcome is None or outcome[1]:
            err = outcome[1] if outcome else trans.t('depth_no_outcome')
            self._export_after_surface = False
            self.status_lbl.setText(err)
            if not self._map_only_view() and hasattr(self, 'lbl_surface_state'):
                self.lbl_surface_state.setText(trans.t('depth_3d_failed').format(error=err))
            self._reconcile_controls()
            return
        result = outcome[0]
        self._visual_cache = result['cache']
        if self._map_rendered and self._export_worker is None:
            self.status_lbl.setText(trans.t('depth_rendered_c_ready' if self._map_method == 'openfocus_c'
                                            else 'depth_rendered_ready'))
        self._mesh_height, self._mesh_texture = result.get('mesh'), result.get('texture')
        self._visual_ready_revision = worker.revision
        rgb = cv2.cvtColor(result['preview'], cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format.Format_RGB888)
        self.preview_lbl.setPixmap(QPixmap.fromImage(qimg))
        self.preview_lbl.set_domain_shape(self._index01.shape)
        if self._map_only_view():
            log_action('depth_map.preview_ready', method=self._map_method,
                       context=self._map_source_id, shape=list(result['preview'].shape[:2]))
            self.lbl_texture_source.setText(self._texture_description)
            self._export_after_surface = False
            self._reconcile_controls()
            return
        if result['error']:
            self.lbl_texture_source.setText(trans.t('depth_texture_unavailable'))
            self.lbl_surface_state.setText(trans.t('depth_3d_failed').format(error=result['error']))
            self._surface_height = self._surface_texture = self._surface_extent = None
            self.surface.set_surface(None, None)
        else:
            self.lbl_texture_source.setText(self._texture_description)
            self._surface_height = result['surface']
            self._surface_texture = result['surface_texture']
            self._surface_extent = result['extent']
            self.surface.set_relief(result['relief'])
            self.surface.set_surface(result['surface'], result['surface_texture'], extent=result['extent'])
            valid = np.isfinite(self._mesh_height)
            cells = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
            self.lbl_surface_state.setText(f"{valid.shape[1]}×{valid.shape[0]} · V {int(valid.sum())} · △ {int(cells.sum()) * 2}")
        self._reconcile_controls()
        pending = self._export_after_surface
        if pending:
            self._export_after_surface = False
            if pending == "html3d" and self._surface_height is not None:
                self._export_html_3d()
            elif self._mesh_height is not None:
                self._export_3d()

    def _require_current_map(self) -> bool:
        if not self._require_source_revision():
            return False
        if self._index01 is None:
            self.status_lbl.setText(trans.t("depth_no_map_yet"))
        elif self._stale or self._map_request != self._request:
            self.status_lbl.setText(trans.t("depth_stale"))
        return self._has_current_map()

    def _export_source_paths(self):
        return source_paths(getattr(self, '_map_source_paths', ()),
                            getattr(getattr(self, '_map_context', None), 'source_paths', ()))

    def _safe_export_paths(self, paths):
        from controllers.export_manager import ExportManager
        guard = ExportManager(self.window_main)
        sources = self._export_source_paths()
        for path in paths:
            guard._safe_export_path(path, sources)

    def _export_product(self, render):
        if not self._require_current_map():
            return
        title = trans.t("depth_save_render" if render else "depth_save_indices")
        start_dir = image_save_dir()
        default = os.path.join(start_dir, "depth_render.tif" if render else "depth_indices.tif")
        path, _ = FileDialog.getSaveFileName(self, title, default, "TIFF (*.tif *.tiff)")
        if not path or not self._require_current_map():
            return
        if os.path.splitext(path)[1].lower() not in (".tif", ".tiff"):
            self.status_lbl.setText(trans.t("depth_raw_needs_tiff"))
            return
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            self.status_lbl.setText(str(exc))
            return
        context = self._map_context
        metadata = self._map_provenance()
        metadata['description'] = ('Estimated frame indices (not pixel provenance): '
                                   '0 is invalid; 1..N identify ordered input frames')
        worker = DepthProductExportWorker(path, self._index01, tuple(self._map_frames),
            self._map_valid_mask, context, metadata, self._map_icc_profile, render,
            linear_dng_metadata=self._map_linear_dng_metadata, parent=self)
        worker.source_paths = self._export_source_paths()
        self._export_worker = worker
        self._export_outcome = None
        self._cancelling = False
        self._bind_worker(worker, ((worker.ok, lambda info, w=worker: self._set_export_outcome((True, info), w)),
            (worker.failed, lambda error, w=worker: self._set_export_outcome((False, error), w)),
            (worker.finished, lambda w=worker: self._export_finished(w))))
        self.status_lbl.setText(title)
        self.status_lbl.setToolTip(path)
        self._reconcile_controls()
        remember_image_save(path)
        try:
            worker.start()
        except Exception as exc:
            self._export_worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _save(self, colorized=True):
        if not self._require_current_map():
            return
        start_dir = image_save_dir()
        if colorized:
            path, _ = FileDialog.getSaveFileName(
                self, trans.t("depth_save_color"),
                self._default_path(start_dir), "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif *.tiff);;BMP (*.bmp)")
        else:
            path, _ = FileDialog.getSaveFileName(
                self, trans.t("depth_save_raw"),
                self._default_path(start_dir, raw=True), "TIFF 16-bit (*.tif *.tiff)")
        if not path or not self._require_current_map():
            return
        if not colorized and os.path.splitext(path)[1].lower() not in (
                ".tif", ".tiff"):
            # imwrite_auto legally converts uint16 to 8-bit for JPG/BMP; that
            # is right for ordinary images, wrong for the "raw 16-bit" exit.
            self.status_lbl.setText(trans.t("depth_raw_needs_tiff"))
            return
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            self.status_lbl.setText(str(exc))
            return
        options = self._color_options() if colorized else {}
        self._start_image_export(path, 'color' if colorized else 'raw', options)

    def _color_options(self):
        from copy import deepcopy
        cid, stops = self._selected_colormap()
        return {'smooth': self.smooth_spin.value(), 'colormap': cid,
                'stops': deepcopy(stops), 'invert': self.invert_chk.isChecked(),
                'gamma': self.gamma_spin.value(), 'opacity': float(self.opacity_spin.value()),
                'overlay': self._matching_texture() if self.overlay_chk.isChecked() else None,
                'overlay_metadata': self._matching_texture_metadata()}

    def _start_image_export(self, path, kind, options):
        worker = DepthImageExportWorker(path, self._index01, self._map_valid_mask,
                                        kind, options, self._export_source_paths(), self)
        self._export_worker = worker
        self._export_outcome = None
        self._cancelling = False
        self._bind_worker(worker, ((worker.ok, lambda info, w=worker: self._set_export_outcome((True, info), w)),
            (worker.failed, lambda error, w=worker: self._set_export_outcome((False, error), w)),
            (worker.finished, lambda w=worker: self._export_finished(w))))
        self.status_lbl.setToolTip(path)
        self._reconcile_controls()
        remember_image_save(path)
        try:
            worker.start()
        except Exception as exc:
            self._export_worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _export_3d(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        if self._map_only_view():
            self._export_after_surface = True
            self.tabs.setCurrentIndex(1)
            return
        if self._visual_ready_revision != self._visual_revision or self._mesh_height is None:
            self.status_lbl.setText(self.lbl_surface_state.text())
            return
        from utils.mesh_export import inspect_obj_targets, inspect_stl_target
        settings = get_settings()
        obj_filter = "Wavefront OBJ (*.obj)"
        stl_filter = "STL (*.stl)"
        initial_filter = stl_filter if settings.value("depthmap/mesh_export_format") == "stl" else obj_filter
        default = os.path.join(image_save_dir(), "depth_model")
        path, selected_filter = FileDialog.getSaveFileName(
            self, trans.t("depth_export_3d"), default, f"{obj_filter};;{stl_filter}",
            initialFilter=initial_filter)
        if (not path or not self._require_current_map() or
                self._visual_ready_revision != self._visual_revision):
            return
        stl = selected_filter == stl_filter
        inspect_targets = inspect_stl_target if stl else inspect_obj_targets
        try:
            authorization = inspect_targets(path)
            files, entries, _parent = authorization
            self._safe_export_paths(files)
        except (ValueError, OSError) as exc:
            self.status_lbl.setText(str(exc))
            return
        conflicts = [name for name, entry in zip(files, entries) if entry is not None]
        if conflicts:
            answer = QMessageBox.question(self, trans.t("depth_export_3d"),
                trans.t("depth_replace_group").format(files="\n".join(conflicts)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes or not self._require_current_map():
                return
        options = {"height_field": self._mesh_height,
                   "pixel_size_um": self._pixel_size() if self.physical_chk.isChecked() else None,
                   "relief": self.relief_spin.value() / 100.0,
                   "overwrite": bool(conflicts), "authorization": authorization}
        if not stl:
            metadata = {**self._map_provenance(), 'smooth': self.smooth_spin.value(),
                        'invert': self.invert_chk.isChecked(), 'texture': self._texture_description,
                        'texture_source': dict(self._texture_identity or {}), 'request': self._map_request}
            if self.physical_chk.isChecked():
                unit = self.z_unit.currentData()
                metadata['z_positions_um'] = [float((self.z_start.value() + i * self.z_step.value()
                    * self.z_direction.currentData()) * unit) for i in self._map_indices]
            options['metadata'] = metadata
        settings.setValue("depthmap/mesh_export_format", "stl" if stl else "obj")
        worker = MeshExportWorker(path, self._index01, self._mesh_texture if not stl else None,
                                  options, self, stl=stl)
        worker.source_paths = self._export_source_paths()
        self._export_worker = worker
        self._export_outcome = None
        self._cancelling = False
        self._bind_worker(worker, ((worker.ok, lambda info, w=worker: self._set_export_outcome((True, info), w)),
            (worker.failed, lambda error, w=worker: self._set_export_outcome((False, error), w)),
            (worker.finished, lambda w=worker: self._export_finished(w))))
        self.status_lbl.setText(trans.t("depth_export_3d"))
        self.status_lbl.setToolTip("\n".join(files))
        self._reconcile_controls()
        remember_image_save(path)
        try:
            worker.start()
        except Exception as exc:
            self._export_worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _on_render_mode_changed(self):
        mode = str(self.render_mode_combo.currentData() or "textured")
        self.surface.set_render_mode(mode)
        if hasattr(self, "lighting_group"):
            self.lighting_group.setEnabled(mode != "wireframe")

    def _reset_lighting(self):
        from core.stereo_3d_export import LightingSettings
        defaults = LightingSettings()
        for slider, val in (
            (self.light_azimuth_slider, int(round(defaults.key_azimuth))),
            (self.light_elevation_slider, int(round(defaults.key_elevation))),
            (self.light_key_slider, int(round(defaults.key_intensity * 100))),
            (self.light_fill_slider, int(round(defaults.fill_intensity * 100))),
            (self.light_ambient_slider, int(round(defaults.ambient * 100))),
        ):
            slider.setValue(val)
        self.surface.set_lighting(defaults)

    def _reset_3d_view(self):
        self.surface.reset_view()

    def _stereo_source_texture(self):
        if self._mesh_texture is not None:
            return self._mesh_texture
        return partial(_stereo_color_texture, self._index01, self._map_valid_mask, self._color_options())

    def _start_stereo_export(self, kind: str, title_key: str, default_stem: str, options: dict, source):
        if not self._require_current_map() or self._export_worker is not None:
            return
        start_dir = image_save_dir()
        default = os.path.join(start_dir, f"{default_stem}.png")
        path, _ = FileDialog.getSaveFileName(
            self, trans.t(title_key), default,
            "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif *.tiff);;BMP (*.bmp)",
        )
        texture, depth = source
        if not path or not self._require_current_map() or depth is not self._index01:
            return
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            self.status_lbl.setText(str(exc))
            return
        worker = Stereo3DExportWorker(
            path, texture, depth, kind, options,
            source_paths=self._export_source_paths(), parent=self,
        )
        self._export_worker = worker
        self._export_outcome = None
        self._cancelling = False
        self._bind_worker(worker, (
            (worker.ok, lambda info, w=worker: self._set_export_outcome((True, info), w)),
            (worker.failed, lambda error, w=worker: self._set_export_outcome((False, error), w)),
            (worker.finished, lambda w=worker: self._export_finished(w)),
        ))
        self.status_lbl.setText(trans.t(title_key))
        self.status_lbl.setToolTip(path)
        self._reconcile_controls()
        remember_image_save(path)
        try:
            worker.start()
        except Exception as exc:
            self._export_worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _export_anaglyph(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        from dialogs.stereo_3d_export import AnaglyphExportDialog
        source = self._stereo_source_texture(), self._index01
        dlg = AnaglyphExportDialog(self, default_invert=self.invert_chk.isChecked(), preview_source=source)
        accepted = dlg.exec()
        options = dlg.options()
        dlg.deleteLater()
        if accepted:
            self._start_stereo_export("anaglyph", "depth_3d_anaglyph_title", "depth_anaglyph_3d", options, source)

    def _export_stereo_pair(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        from dialogs.stereo_3d_export import StereoPairExportDialog
        source = self._stereo_source_texture(), self._index01
        dlg = StereoPairExportDialog(self, default_invert=self.invert_chk.isChecked(), preview_source=source)
        accepted = dlg.exec()
        options = dlg.options()
        dlg.deleteLater()
        if accepted:
            self._start_stereo_export("stereo_pair", "depth_3d_stereo_pair_title", "depth_stereo_pair", options, source)

    def _turntable_progress(self, i: int, n: int, worker):
        if not self._closing and worker is self._export_worker and not self._cancelling:
            self.status_lbl.setText(trans.t("depth_3d_turntable_progress").format(i=i, n=n))

    def _export_turntable(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        if self._surface_height is None:
            self.tabs.setCurrentIndex(1)
            self.status_lbl.setText(self.lbl_surface_state.text() or trans.t("depth_no_map_yet"))
            return
        from dialogs.stereo_3d_export import TurntableExportDialog
        from ui.styles import tokens
        dlg = TurntableExportDialog(self)
        if not dlg.exec() or not self._require_current_map():
            dlg.deleteLater()
            return
        theme = tokens()
        bg_c = QColor(theme["inspectionCanvas"])
        ac_c = QColor(theme["accent"])
        wf_c = QColor(theme.get("curveLine", theme["accent"]))
        yaw, pitch, zoom = self.surface.camera_state()
        options = dlg.build_options(
            start_yaw=yaw,
            base_pitch=pitch,
            zoom=zoom,
            pan=self.surface.pan_offset(),
            relief=1.0 if self.physical_chk.isChecked() else self.relief_spin.value() / 100.0,
            invert=False,
            mesh_step=self.detail_slider.value(),
            render_mode=self.surface.render_mode(),
            lighting=self.surface.lighting(),
            background_rgb=(bg_c.red(), bg_c.green(), bg_c.blue()),
            accent_rgb=(ac_c.red(), ac_c.green(), ac_c.blue()),
            wireframe_rgb=(wf_c.red(), wf_c.green(), wf_c.blue()) if self.surface.render_mode() == "wireframe" else None,
        )
        container = options.output_format
        suffix = f".{container}"
        default = os.path.join(image_save_dir(), f"depth_turntable{suffix}")
        format_name = trans.t(f"depth_3d_video_format_{container}")
        file_filter = f"{format_name} (*{suffix})"
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("depth_3d_turntable_title"), default, file_filter)
        if not path or not self._require_current_map():
            dlg.deleteLater()
            return
        path_suffix = os.path.splitext(path)[1]
        if not path_suffix:
            path += suffix
        elif path_suffix.lower() != suffix:
            self.status_lbl.setText(trans.t("depth_3d_video_suffix").format(suffix=suffix))
            dlg.deleteLater()
            return
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            dlg.deleteLater()
            self.status_lbl.setText(str(exc))
            return
        dlg.remember_options(options)
        dlg.deleteLater()
        worker = TurntableExportWorker(
            path,
            self._surface_height,
            self._surface_texture,
            self._surface_extent,
            self._surface_lut,
            options,
            source_paths=self._export_source_paths(),
            parent=self,
        )
        self._export_worker = worker
        self._export_outcome = None
        self._cancelling = False
        self._bind_worker(worker, (
            (worker.progress, lambda i, n, w=worker: self._turntable_progress(i, n, w)),
            (worker.ok, lambda info, w=worker: self._set_export_outcome((True, info), w)),
            (worker.failed, lambda error, w=worker: self._set_export_outcome((False, error), w)),
            (worker.finished, lambda w=worker: self._export_finished(w)),
        ))
        self.status_lbl.setText(trans.t("depth_3d_turntable_progress").format(i=0, n=options.frame_count))
        self.status_lbl.setToolTip(path)
        self._reconcile_controls()
        remember_image_save(path)
        try:
            worker.start()
        except Exception as exc:
            self._export_worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

    def _html3d_progress(self, i: int, n: int, worker):
        if not self._closing and worker is self._export_worker and not self._cancelling:
            self.status_lbl.setText(trans.t("html_3d_export_progress").format(i=i, n=n))

    def _export_html_3d(self):
        if not self._require_current_map() or self._export_worker is not None:
            return
        if self._map_only_view():
            self._export_after_surface = "html3d"
            self.tabs.setCurrentIndex(1)
            return
        if self._surface_height is None:
            self.tabs.setCurrentIndex(1)
            self.status_lbl.setText(self.lbl_surface_state.text() or trans.t("depth_no_map_yet"))
            return
        from dialogs.html_3d_export import Html3DExportDialog
        ui_theme = (getattr(self.window_main, "ui_theme", None)
                    or getattr(self.window_main, "theme_mode", None) or "dark")
        default_theme = "light" if ui_theme == "light" else "dark"
        dlg = Html3DExportDialog(
            self,
            height=self._surface_height,
            texture=self._surface_texture,
            extent=self._surface_extent,
            default_render_mode=self.surface.render_mode(),
        )
        theme_idx = dlg.theme_combo.findData(default_theme)
        if theme_idx >= 0:
            dlg.theme_combo.setCurrentIndex(theme_idx)
        if not dlg.exec() or not self._require_current_map():
            return
        yaw, pitch, zoom = self.surface.camera_state()
        z_range_um = None
        pixel_size_um = None
        if self.physical_chk.isChecked():
            unit = self.z_unit.currentData()
            z_vals = [float((self.z_start.value() + i * self.z_step.value()
                             * self.z_direction.currentData()) * unit)
                      for i in self._map_indices]
            if z_vals:
                z_range_um = (min(z_vals), max(z_vals))
            pixel_size_um = self._pixel_size()
        options = dlg.build_options(
            initial_yaw=yaw,
            initial_pitch=pitch,
            initial_zoom=zoom,
            pan=self.surface.pan_offset(),
            relief=1.0 if self.physical_chk.isChecked() else self.relief_spin.value() / 100.0,
            invert_depth=False,
            lighting=self.surface.lighting(),
            physical_z_range_um=z_range_um,
            pixel_size_um=pixel_size_um,
            colormap_name=str(self._selected_colormap()[0] or ""),
        )
        start_dir = image_save_dir()
        default = os.path.join(start_dir, "depth_3d_viewer.html")
        path, _ = FileDialog.getSaveFileName(
            self, trans.t("html_3d_dialog_title"), default, "Interactive HTML 3D (*.html *.htm)")
        if not path or not self._require_current_map():
            return
        try:
            self._safe_export_paths([path])
        except (ValueError, OSError) as exc:
            self.status_lbl.setText(str(exc))
            return
        worker = Html3DExportWorker(
            path,
            self._surface_height,
            self._surface_texture,
            self._surface_extent,
            self._surface_lut,
            options,
            source_paths=self._export_source_paths(),
            parent=self,
        )
        self._export_worker = worker
        self._export_outcome = None
        self._cancelling = False
        self._bind_worker(worker, (
            (worker.progress, lambda i, n, w=worker: self._html3d_progress(i, n, w)),
            (worker.ok, lambda info, w=worker: self._set_export_outcome((True, info), w)),
            (worker.failed, lambda error, w=worker: self._set_export_outcome((False, error), w)),
            (worker.finished, lambda w=worker: self._export_finished(w)),
        ))
        self.status_lbl.setText(trans.t("html_3d_export_progress").format(i=0, n=4))
        self.status_lbl.setToolTip(path)
        self._reconcile_controls()
        remember_image_save(path)
        try:
            worker.start()
        except Exception as exc:
            self._export_worker = None
            worker.deleteLater()
            self.status_lbl.setText(str(exc))
            self._reconcile_controls()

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
        if outcome is not None and outcome[0]:
            info = outcome[1]
            message = trans.t("depth_saved").format(path="\n".join(info["files"]))
            if isinstance(worker, Html3DExportWorker):
                message += f" · {QLocale().toString(info['html_bytes'])} B"
            self.status_lbl.setText(message)
            record_feature_event(feature="export", outcome="success", source="gui")
        elif outcome is not None and outcome[1] == "cancelled":
            self.status_lbl.setText(trans.t("depth_cancelled"))
            record_feature_event(feature="export", outcome="cancelled", source="gui")
        else:
            self.status_lbl.setText(outcome[1] if outcome else trans.t("depth_no_outcome"))
            record_feature_event(
                feature="export", outcome="failed", source="gui",
                error_code=(outcome[1] if outcome else "other"),
            )
        self._cancelling = False
        self._reconcile_controls()

    def _detach_export(self):
        worker, self._export_worker = self._export_worker, None
        self._disconnect_worker(worker)
        _orphan_worker(worker)

    def _matching_texture(self):
        if self._index01 is not None:
            if self._stale or self._map_request != self._request:
                return None
            context, result = self._map_context, self._map_output_texture
        else:
            context, result = self._source_context(), self._output_texture
        if context is None or not context.frames or result is None:
            return None
        frame = context.frames[0]
        if any((f.offset_x, f.offset_y, f.width, f.height) !=
               (frame.offset_x, frame.offset_y, frame.width, frame.height)
               for f in context.frames):
            return None
        x, y, width, height = frame.offset_x, frame.offset_y, frame.width, frame.height
        if x < 0 or y < 0 or x + width > result.shape[1] or y + height > result.shape[0]:
            return None
        texture = result[y:y + height, x:x + width]
        if self._index01 is not None and texture.shape[:2] != self._index01.shape:
            return None
        return texture

    def _default_path(self, start_dir, raw=False):
        base = "depth_map" + ("_raw16" if raw else "")
        ext = ".tif" if raw else ".png"
        return start_dir.rstrip("/\\") + "/" + base + ext if start_dir else base + ext

    # ------------------------------------------------------------------
    def _surface_preference_sliders(self):
        return (
            ("detail", self.detail_slider),
            ("azimuth", self.light_azimuth_slider),
            ("elevation", self.light_elevation_slider),
            ("key", self.light_key_slider),
            ("fill", self.light_fill_slider),
            ("ambient", self.light_ambient_slider),
        )

    def _load_prefs(self):
        s = get_settings()
        cid = s.value("depthmap/colormap", _DEFAULT_METHOD_COLORMAP)
        i = self.map_combo.findData(cid)
        if i >= 0:
            self.map_combo.setCurrentIndex(i)
        self.gamma_spin.setValue(float(s.value("depthmap/gamma", 1.0)))
        self.smooth_spin.setValue(int(s.value("depthmap/smooth", 0)))
        self.invert_chk.setChecked(s.value("depthmap/invert", False, type=bool))
        self.relief_spin.setValue(int(s.value("depthmap/relief", 15)))
        view = s.value("depthmap/surface_view", {})
        if isinstance(view, dict) and view:
            try:
                yaw, pitch, zoom = map(float, view.get("camera", self.surface.camera_state()))
                x, y = map(float, view.get("pan", self.surface.pan_offset()))
            except (TypeError, ValueError, OverflowError):
                pass
            else:
                self.surface.set_camera_state(yaw, pitch, zoom, (x, y))
            for name, slider in self._surface_preference_sliders():
                try:
                    value = int(view.get(name, slider.value()))
                except (TypeError, ValueError, OverflowError):
                    continue
                slider.setValue(max(slider.minimum(), min(slider.maximum(), value)))
        self._refresh_preview()

    def _save_prefs(self):
        s = get_settings()
        s.setValue("depthmap/colormap", self.map_combo.currentData())
        s.setValue("depthmap/gamma", self.gamma_spin.value())
        s.setValue("depthmap/smooth", self.smooth_spin.value())
        s.setValue("depthmap/invert", self.invert_chk.isChecked())
        s.setValue("depthmap/relief", self.relief_spin.value())
        view = {name: slider.value() for name, slider in self._surface_preference_sliders()}
        view["camera"] = list(self.surface.camera_state())
        view["pan"] = list(self.surface.pan_offset())
        s.setValue("depthmap/surface_view", view)

    @staticmethod
    def _bind_worker(worker, bindings):
        worker._dialog_bindings = bindings
        for signal, slot in bindings:
            signal.connect(slot)

    @staticmethod
    def _disconnect_worker(worker):
        if worker is None:
            return
        for signal, slot in getattr(worker, '_dialog_bindings', ()):
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        worker._dialog_bindings = ()

    def _detach_worker(self):
        worker, self._worker = self._worker, None
        self._disconnect_worker(worker)
        _orphan_worker(worker)

    def done(self, result):
        if self._closing:
            return
        self._closing = True
        self._request += 1
        self._resize_timer.stop()
        visual, self._visual_worker = self._visual_worker, None
        self._disconnect_worker(visual)
        _orphan_worker(visual)
        self._visual_cache = {}
        self._visual_outcome = None
        self._clear_measurement()
        self._detach_export()
        self._detach_worker()
        self._save_calibration()
        self._save_prefs()
        self._index01 = self._map_valid_mask = None
        self._map_frames = []
        self._map_indices = []
        self._map_names = []
        self._map_source_paths = ()
        self._map_linear_dng_metadata = self._current_linear_dng_metadata = None
        self._map_icc_profile = self._current_icc_profile = b''
        self._map_context = self._map_output_texture = None
        self._mesh_height = self._mesh_texture = None
        self._surface_height = self._surface_texture = self._surface_extent = self._surface_lut = None
        self._current_images = []
        self._output_context = self._output_texture = self._source_record = None
        self._workspace_outputs = ()
        self._worker_outcome = self._export_outcome = None
        self.preview_lbl.clear()
        self.surface.set_surface(None, None)
        super().done(result)
        self.deleteLater()

    def reject(self):
        self.done(QDialog.DialogCode.Rejected)

    def closeEvent(self, event):
        self.done(QDialog.DialogCode.Rejected)
        event.accept()
