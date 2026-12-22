"""Physical Z-axis calibration persistence and profile/step measurement mixin for DepthMapDialog."""
from __future__ import annotations

from functools import partial
import hashlib
import json
import os
import sys

import numpy as np
from PyQt6.QtCore import QSignalBlocker
from PyQt6.QtWidgets import QCheckBox, QComboBox

from core.depth_measurement import DepthCalibration, DepthProfile, measure_step, sample_profile
from dialogs.depth_measurement import DepthMeasurementWorker, write_measurement_csv
from locales import trans
from locales.depth_measurement_i18n import measurement_text
from ui.file_dialogs import FileDialog
from utils.settings_store import get_settings, image_save_dir, remember_image_save


def _dm_attr(name: str, default):
    mod = sys.modules.get("dialogs.depthmap")
    return getattr(mod, name, default) if mod is not None else default


class _DepthMapCalibrationMixin:
    """Calibration LRU storage, physical Z-axis transforms, and depth measurement workflow."""

    _CALIBRATIONS_SETTINGS_KEY = "depthmap/calibrations"
    _MAX_SAVED_CALIBRATIONS = 32

    def _calibration_source_key(self, *, legacy=False):
        context = self._source_context()
        if self._source_mode == "current":
            win, indices = self.window_main, self._current_indices
            all_paths = getattr(win, "image_source_paths", ()) or ()
            paths = [all_paths[i] for i in indices] if len(all_paths) == self._total_frames else ()
            names = self._current_names
            originals = getattr(win, "base_images", ()) or ()
            images = [originals[i] for i in indices] if len(originals) == self._total_frames else self._current_images
            scale = getattr(win, "current_scale_factor", 1.0)
            session_key = ("current", self._current_source_revision, tuple(map(id, self._current_images)))
        elif context is not None:
            indices, paths = context.source_indices, context.source_paths
            names, images = [f.name for f in context.frames], [f.image for f in context.frames]
            scale, session_key = context.source_scale_factor, ("output", context.context_id)
        else:
            return None
        if len(paths) < 2 or len(paths) != len(indices) or len(paths) != len(names) or not all(paths):
            return session_key
        stamps, references = {}, []
        try:
            for index, path, name, image in zip(indices, paths, names, images):
                path = os.path.normcase(os.path.abspath(path))
                loaded = getattr(image, "fingerprint", ())
                fp = (int(loaded[0]), int(loaded[1])) if loaded and len(loaded) == 2 else ()
                if path not in stamps:
                    if fp and not legacy:
                        stamp = fp
                    else:
                        stat = os.stat(path)
                        stamp = (stat.st_size, stat.st_mtime_ns) + ((stat.st_ino,) if legacy else ())
                    if context is not None and stamp[1] > context.created_at * 1e9:
                        return session_key
                    stamps[path] = stamp
                if fp and fp != stamps[path][:2]:
                    return session_key
                references.append((index, path, name))
        except OSError:
            return session_key
        return hashlib.sha256(json.dumps((float(scale), sorted(references), stamps), sort_keys=True).encode()).hexdigest()

    @classmethod
    def _load_calibration_lru(cls, settings) -> list[tuple[str, dict]]:
        raw = settings.value(cls._CALIBRATIONS_SETTINGS_KEY, "")
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, list):
                return [(x[0], x[1]) for x in parsed if isinstance(x, list) and len(x) == 2
                        and isinstance(x[0], str) and isinstance(x[1], dict)][-cls._MAX_SAVED_CALIBRATIONS:]
        return []

    @classmethod
    def _write_calibration_lru(cls, settings, entries: list[tuple[str, dict]]) -> None:
        settings.setValue(
            cls._CALIBRATIONS_SETTINGS_KEY,
            json.dumps([[k, v] for k, v in entries[-cls._MAX_SAVED_CALIBRATIONS:]], ensure_ascii=False, separators=(",", ":")),
        )

    def _migrate_legacy_calibration(self, settings, key, lru):
        settings.beginGroup("depthmap/calibration")
        try:
            if not settings.childKeys():
                return {}
            legacy_key = self._calibration_source_key(legacy=True)
            values = settings.value(legacy_key) if isinstance(legacy_key, str) else None
        finally:
            settings.endGroup()
        if isinstance(values, dict):
            self._write_calibration_lru(settings, [*lru, (key, values)])
            settings.remove(f"depthmap/calibration/{legacy_key}")
            return values
        return {}

    def _calibration_controls(self):
        return (
            ("physical", self.physical_chk), ("z_start", self.z_start), ("z_step", self.z_step),
            ("z_unit", self.z_unit), ("z_direction", self.z_direction), ("z_mapping", self.z_mapping),
            ("x_spacing", self.measurement_x_spacing), ("y_spacing", self.measurement_y_spacing),
        )

    def _restore_calibration(self):
        if self._source_mode not in self._calibration_keys:
            self._calibration_keys[self._source_mode] = self._calibration_source_key()
        key = self._calibration_keys[self._source_mode]
        if isinstance(key, str):
            settings = _dm_attr("get_settings", get_settings)()
            lru = self._load_calibration_lru(settings)
            values = next((val for entry_key, val in reversed(lru) if entry_key == key), None)
            if values is None:
                values = self._migrate_legacy_calibration(settings, key, lru)
        else:
            values = getattr(self.window_main, "_depth_calibrations", {}).get(key, {})
        values = values if isinstance(values, dict) else {}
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
        values = {
            name: (ctrl.isChecked() if isinstance(ctrl, QCheckBox)
                   else ctrl.currentData() if isinstance(ctrl, QComboBox) else ctrl.value())
            for name, ctrl in self._calibration_controls()
        }
        if isinstance(key, str):
            settings = _dm_attr("get_settings", get_settings)()
            lru = [item for item in self._load_calibration_lru(settings) if item[0] != key]
            lru.append((key, values))
            self._write_calibration_lru(settings, lru)
        elif self.window_main is not None:
            self.window_main.__dict__.setdefault("_depth_calibrations", {})[key] = values
        else:
            return
        self._calibration_dirty = False
        from utils.feature_telemetry import record_feature_event
        record_feature_event(feature="depth_measurement", outcome="success", source="gui")

    def _z_axis_params(self) -> tuple[float, float, int]:
        unit = self.z_unit.currentData()
        return self.z_start.value() * unit, self.z_step.value() * unit, self.z_direction.currentData()

    def _z_positions_um(self) -> list[float]:
        z0, step, direction = self._z_axis_params()
        return [float(z0 + i * step * direction) for i in self._map_indices]

    def _physical_values(self, index):
        from utils.mesh_export import physical_depth

        if not self.z_mapping.isChecked() or len(self._map_indices) != len(self._map_frames) or self.z_step.value() <= 0:
            raise ValueError(trans.t("depth_physical_missing"))
        return physical_depth(
            np.where(self._map_valid_mask, index, np.nan) if self._map_valid_mask is not None else index,
            self._map_indices, *self._z_axis_params(),
        )

    def _pixel_size(self):
        context = self._map_context if self._index01 is not None else self._source_context()
        return context.pixel_size_um if context is not None else self._current_pixel_size

    def _measurement_calibration(self):
        if (not self.physical_chk.isChecked() or not self.z_mapping.isChecked()
                or self.z_step.value() <= 0 or len(self._map_indices) < 2
                or len(self._map_indices) != len(self._map_frames)):
            return None, "needs_z"
        source = self._pixel_size()
        spacing = (self.measurement_x_spacing.value() or source, self.measurement_y_spacing.value() or source)
        if any(v is None or not np.isfinite(v) or v <= 0 for v in spacing):
            return None, "needs_xy"
        try:
            return DepthCalibration.from_capture_order(spacing, self._map_indices, *self._z_axis_params()), ""
        except ValueError:
            return None, "needs_z"

    def _measurement_summary(self):
        if (result := self._measurement_result) is None:
            return ""
        if isinstance(result, DepthProfile):
            return measurement_text("profile_result").format(
                distance=result.distance_um[-1], valid=result.valid_count,
                total=result.sample_count, coverage=result.valid_count / result.sample_count,
            )
        step = (measurement_text("step_missing") if result.difference_um is None
                else measurement_text("step_result").format(height=result.difference_um))
        return "\n".join([
            step,
            *(measurement_text("region_result").format(
                region=name,
                mean=measurement_text("region_missing") if region.mean_um is None else f"{region.mean_um:.6g} µm",
                valid=region.valid_count, total=region.sample_count, coverage=region.valid_count / region.sample_count,
            ) for name, region in (("A", result.a), ("B", result.b))),
        ])

    def _update_measurement_controls(self):
        ready = self._has_current_map() and not self.preview_lbl.image_rect().isEmpty()
        calibration, unmet = self._measurement_calibration() if ready else (None, "")
        idle = self._measurement_worker is None
        self.measurement_coordinates[0].setEnabled(ready and idle and calibration is not None)
        self.measurement_coordinates[1].setEnabled(
            ready and idle and calibration is not None and self.preview_lbl.has_reference_region())
        for button in (self.btn_measure_profile, self.btn_measure_step):
            button.setEnabled(calibration is not None and idle)
        self.btn_measure_csv.setEnabled(ready and idle and self._measurement_result is not None)
        self.btn_measure_clear.setEnabled(
            not self._closing and (not idle or self.preview_lbl.has_selection() or self._measurement_result is not None))
        message = self._measurement_message or (
            measurement_text(unmet).format(
                appearance=trans.t("watermark_section_appearance"), physical=trans.t("depth_physical"))
            if unmet else ""
        )
        status = "\n".join(filter(None, (self._measurement_summary(), message)))
        self.measurement_status.setText(status)
        self.measurement_status.setVisible(bool(status) and not self._closing)

    def _clear_measurement(self):
        self._orphan_worker_attr("_measurement_worker")
        self._measurement_result, self._measurement_message = None, ""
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
            row.setVisible(index == 0 or mode == "step")
        self._measurement_message = measurement_text("select_line" if mode == "profile" else "select_a")
        self._refresh_preview()

    def _measure_selection(self, mode, selection):
        calibration, _ = self._measurement_calibration()
        if not self._has_current_map() or calibration is None:
            return self._clear_measurement()
        if mode == "step" and len(selection) == 1:
            self._measurement_message = measurement_text("select_b")
            return self._update_measurement_controls()
        self._measurement_result = None
        if not self.measurement_plot.isHidden():
            self.measurement_plot.set_profile(None)
            self._refresh_preview()
        context = self._map_context
        offset = context.roi_rect[:2] if (context is not None and context.roi_rect and context.roi_mode != "paste") else self._domain_metadata()["offset"]
        measure = _dm_attr("sample_profile", sample_profile) if mode == "profile" else _dm_attr("measure_step", measure_step)
        self._start_measurement_job(partial(measure, self._index01, self._map_valid_mask, calibration, *selection, offset=tuple(offset)))

    def _start_measurement_job(self, job, *, exporting=False):
        worker = DepthMeasurementWorker(job, self)
        self._measurement_worker = worker
        self._bind_worker(worker, ((worker.finished, lambda: self._measurement_finished(worker, exporting)),))
        self._measurement_message = measurement_text("saving" if exporting else "processing")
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
        self._measurement_message = ""
        if worker.error is not None:
            self._measurement_message = measurement_text("csv_failed" if exporting else "failed").format(error=worker.error)
        elif exporting and worker.result is not None:
            _dm_attr("remember_image_save", remember_image_save)(worker.result)
            self._measurement_message = measurement_text("saved").format(path=worker.result)
        elif not exporting and worker.result is not None:
            from utils.feature_telemetry import record_feature_event
            record_feature_event(feature="depth_measurement", outcome="success", source="gui")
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
        name = "depth_profile.csv" if isinstance(result, DepthProfile) else "depth_step.csv"
        file_dialog = _dm_attr("FileDialog", FileDialog)
        save_dir = _dm_attr("image_save_dir", image_save_dir)()
        path, _ = file_dialog.getSaveFileName(self, measurement_text("export"), os.path.join(save_dir, name), "CSV (*.csv)")
        if not path or not self._require_source_revision() or self._measurement_result is not result or not self.btn_measure_csv.isEnabled():
            return
        if not path.lower().endswith(".csv"):
            self._measurement_message = measurement_text("csv_extension")
            return self._update_measurement_controls()
        try:
            self._safe_export_paths((path,))
        except (ValueError, OSError) as exc:
            self._measurement_message = measurement_text("csv_failed").format(error=exc)
            return self._update_measurement_controls()
        self._start_measurement_job(partial(write_measurement_csv, path, result, self._export_source_paths()), exporting=True)
