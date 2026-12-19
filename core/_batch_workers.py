"""Batch import, adaptive split and per-folder batch render workers."""

import os, cv2, numpy as np
from copy import deepcopy
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Optional
from core import _stream_batch_bridge, frame_storage as _fs, image_loader, source_frames
from core.algorithms import alignment_steps, desktop_registration_parameters, get_fusion, resolve_fusion_parameters
from core.frame_storage import scratch_directory
from core.fusion_diagnostics import log_effective_fusion
from core.registration import RegistrationCancelled
from core.registration_errors import RejectedAlignmentFrame
from core.resource_policy import heavy_job, require_memory, PREFERENCE_DEFAULT
from core.storage_preflight import open_render_scope
from core.transparency import restore_transparent_canvas
from locales import trans
from utils import dust_map, export_paths, scalebar, sensor_cleanup, watermark
from utils.export_paths import create_stack_directory, frame_export_name
from utils.image_utils import prepare_fusion_input, quantize_fuse_output
from utils.logging_setup import frame_details, get_logger, log_operation
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.path_identity import PathIdentitySet, same_path
from utils.sorting import natural_sort_key

from core.workers import (
    _BaseWorker, _align_ordered, _apply_manual_sensor_cleanup, _apply_optional_sharpen, _burn_frame_annotations,
    _crop_transparent_for_gui, _downscale_max_edge, _map_stack_frames, _materialize_pipeline_stack,
    _ordered_openfocus_registration, _preflight_defect_mask, _raise_if_alpha_disallowed, _stack_load_failure_info, pyqtSignal)

logger = get_logger(__name__)


def _image_write_failure_text(exc):
    try:
        from utils.image_utils import ImageWriteError
        code = getattr(exc, "code", "") or "" if isinstance(exc, ImageWriteError) else ""
        if code and (text := trans.t("image_write_" + code)) != "image_write_" + code:
            return text
    except Exception:
        logger.debug('Image write failure code lookup failed', exc_info=True)
    return str(exc)


def _finalize_fused_output(result, *, denoise=False, sharpen, strength, thread_count, is_16bit, transparent, should_cancel):
    result = sensor_cleanup.denoise_fused_frame(result, is_16bit=is_16bit, should_cancel=should_cancel) if denoise and result is not None else result
    result = _apply_optional_sharpen(result, sharpen, strength, thread_count, should_cancel)
    return restore_transparent_canvas(quantize_fuse_output(result, is_16bit), transparent)


def _apply_flat_field_stack(images, reference_path, scale, should_cancel, *, lazy=False):
    white, _ = dust_map.load_flat_field_reference(reference_path, scale=scale)
    if should_cancel():
        raise RegistrationCancelled()
    gain = dust_map.compute_flat_field(white)
    return _map_stack_frames(images, should_cancel, lambda _img: lambda px: dust_map.apply_flat_field(px, gain), lazy=lazy)


class BatchImportWorker(_BaseWorker):
    """Decode folders for the batch dialog without touching the GUI thread."""

    folder_loaded = pyqtSignal(str, object)
    folders_loaded = pyqtSignal(object)
    stack_loaded = pyqtSignal(str, object, str)

    def __init__(self, mode: str, folder_paths=None, folder_path=None, scale_factor: float = 1.0,
                 sort_by: str = 'filename', thread_count: int = 0, resource_preference: str = PREFERENCE_DEFAULT,
                 parent=None, exclude_paths=()):
        super().__init__(parent)
        self.mode, self.folder_paths, self.folder_path = mode, list(folder_paths or []), folder_path
        self.scale_factor, self.sort_by = scale_factor, sort_by
        self.thread_count, self.resource_preference = thread_count, resource_preference
        self.exclude_paths = tuple(p for p in exclude_paths if p)
        self._load_failure_details = {}

    def _loader(self):
        loader = image_loader.ImageStackLoader()
        loader.should_cancel = lambda: self.is_cancelled
        return loader

    def run(self):
        self._load_failure_details = {}
        def _exec(operation):
            with heavy_job(lambda: self.is_cancelled):
                ok, error = (self._load_stack(), None) if self.mode == 'stack' else self._load_thumbnails()
            if self.is_cancelled:
                operation.cancel()
            elif ok is False:
                operation.fail(error, **self._load_failure_details)
        self._run_logged_job(
            "batch_import",
            dict(mode=self.mode, folder=self.folder_path, scale_factor=self.scale_factor, sort_by=self.sort_by,
                 folder_count=len(self.folder_paths), thread_count=self.thread_count, resource_preference=self.resource_preference),
            _exec, on_error=lambda exc: self.stack_loaded.emit(
                self.folder_path or "", [], str(exc)) if self.mode == 'stack' else self.folders_loaded.emit([]))

    def _decode_bounded_thumbnail(self, path: str):
        cancelled, first, full_edge, error = (lambda: self.is_cancelled), None, None, None
        try:
            if frames := source_frames.scan_source(path, page_index=0, should_cancel=cancelled):
                full_edge = max(frames[0].shape[:2])
                if getattr(frames[0], 'preview_is_available', True):
                    first = source_frames.ensure_preview(frames[0], should_cancel=cancelled)
        except InterruptedError:
            return None, None
        except Exception as exc:
            error = exc
        if first is None and not self.is_cancelled and (first := _stream_batch_bridge.decode_jpeg_thumbnail(path)) is None:
            from PIL import Image
            try:
                with Image.open(path) as header:
                    require_memory(header.size[0] * header.size[1] * 16 + os.path.getsize(path))
            except (OSError, ValueError):
                pass
            try:
                first = image_loader.decode_image(path)
            except Exception as exc:
                logger.warning('batch thumbnail decode failed: %s', path, exc_info=True)
                return None, exc
        if first is None:
            return None, error
        edge = min(60, max(1, round((full_edge or max(first.shape[:2])) * (self.scale_factor if 0 < self.scale_factor < 1.0 else 1.0))))
        return _downscale_max_edge(first, edge), None

    def _load_thumbnails(self):
        from core.video_import import VideoDecodeSession, extract_video_thumbnail, is_video_file
        loader, excluded, results, failed_count = self._loader(), PathIdentitySet(self.exclude_paths), [], 0
        failure = video_session = None
        with ExitStack() as stack:
            for folder in self.folder_paths:
                if self.is_cancelled:
                    break
                source, first, error, candidates = 'folder', None, None, None
                try:
                    if os.path.isfile(folder) and is_video_file(folder):
                        video_session = video_session or stack.enter_context(VideoDecodeSession())
                        source, first = 'video', extract_video_thumbnail(folder, self.scale_factor, lambda: self.is_cancelled, session=video_session, max_edge=60)
                    else:
                        listing = sorted(loader.folder_image_files(folder, excluded), key=lambda item: natural_sort_key(item[0]))
                        candidates = len(listing)
                        for _, path in listing:
                            if self.is_cancelled: break
                            first, decode_error = self._decode_bounded_thumbnail(path)
                            if first is not None: break
                            error = error or decode_error
                except Exception as exc:
                    logger.warning('batch folder thumbnail failed: %s', folder, exc_info=True)
                    first, error = None, exc
                if first is None:
                    if failed_count == 0 or (failure is None and error is not None):
                        details = {'load_outcome': 'no_supported_files' if candidates == 0 else 'preview_failed', 'source': source, **({'file_count': candidates} if candidates is not None else {})}
                        failure, self._load_failure_details = error, details
                    failed_count += 1
                results.append((folder, first))
                if not self.is_cancelled:
                    self.folder_loaded.emit(folder, first)
        if not self.is_cancelled:
            self.folders_loaded.emit(results)
        if failed_count:
            self._load_failure_details['failed_count'] = failed_count
        return failed_count == 0, failure

    def _load_stack(self):
        loader = self._loader()
        ok, message, entries, _names = loader.load_images_with_timestamps(
            self.folder_path, sort_by=self.sort_by, scale_factor=self.scale_factor,
            thread_count=self.thread_count, resource_preference=self.resource_preference, exclude_paths=self.exclude_paths)
        logger.info("batch import decoded frame_count=%s first_shape=%s first_dtype=%s",
                    len(entries), entries[0][1].shape if entries else None, str(entries[0][1].dtype) if entries else None)
        if self.is_cancelled:
            return
        failed_count = loader.failed_count
        if not ok or failed_count:
            self._load_failure_details = _stack_load_failure_info(
                loader, ok, message, image_load=True, source='folder', warn_label="batch stack import failed",
                failed_count=failed_count)
            self.stack_loaded.emit(self.folder_path or "", [], message or "load failed")
            return False
        self.stack_loaded.emit(self.folder_path or "", entries, "")
        return True


class AdaptiveSplitWorker(_BaseWorker):
    """Analyze a single folder's frames off the GUI thread to detect stack boundaries."""

    progress = pyqtSignal(int, int)
    split_ready = pyqtSignal(object, object)
    failed = pyqtSignal(str)

    def __init__(self, entries, *, descriptors=None, thread_count: int = 0, parent=None):
        super().__init__(parent)
        self.entries, self.descriptors, self.thread_count = list(entries or []), descriptors, thread_count

    def run(self):
        from core.adaptive_split import split_entries_adaptive
        def _exec(operation):
            stacks, descriptors, _ = split_entries_adaptive(
                self.entries, descriptors=self.descriptors, thread_count=self.thread_count,
                should_cancel=lambda: self.is_cancelled,
                progress_callback=lambda d, t: None if self.is_cancelled else self.progress.emit(d, t))
            if self.is_cancelled:
                operation.cancel()
            else:
                self.split_ready.emit(stacks, descriptors)
        self._run_logged_job(
            "batch_adaptive_split", dict(frame_count=len(self.entries), thread_count=self.thread_count),
            _exec, cancel_excs=(InterruptedError, RegistrationCancelled),
            on_error=lambda exc: None if self.is_cancelled else self.failed.emit(str(exc)))


@dataclass(frozen=True)
class _BatchRetryTask:
    name: str
    data: object
    paths: tuple[str, ...]
    directory: bool = False
    split_source: str = ''

    def is_available(self) -> bool:
        exists = os.path.isdir if self.directory else os.path.isfile
        return bool(self.paths) and all(exists(path) for path in self.paths)


class BatchWorker(_BaseWorker):
    """批处理工作线程"""

    progress_updated = pyqtSignal(int, int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, folder_paths, output_type, output_path, processing_settings, reg_downscale_width=None,
                 tile_enabled=None, tile_block_size=None, tile_overlap=None, tile_threshold=None, thread_count: int = 0,
                 ai_batch_size: int = 2, import_mode="multiple_folders", split_method=None, split_param=None,
                 single_folder_images_with_times=None, use_gpu: bool = True, exposure_match: bool = True,
                 resource_preference=PREFERENCE_DEFAULT, runtime_settings=None, registration_parameters=None, *,
                 retry_tasks=None, previous_artifacts=()):
        super().__init__()
        self.resource_preference, self.output_type, self.output_path = resource_preference, output_type, output_path
        self._retry_tasks = retry_tasks
        self.folder_paths = [t.data for t in retry_tasks] if retry_tasks is not None and import_mode == 'multiple_folders' else list(folder_paths)
        settings = processing_settings or {}
        self.processing_settings = deepcopy({k: v for k, v in settings.items() if k != 'frozen_stacks'})
        self._frozen_stacks = [list(s) for s in (settings['frozen_stacks'] or ())] if 'frozen_stacks' in settings else None
        self._excluded_frame_paths = PathIdentitySet((
            self.processing_settings.get('flat_field_path', ''),
            self.processing_settings.get('defect_mask_path', ''), *previous_artifacts))
        self._strip_exif = bool(self.processing_settings.get('strip_exif', False))
        self.written_paths, self.aligned_stacks, self.task_results, self._task_artifacts, self._task_failures, self._folder_load_outcome = [], [], [], [], [], None
        self._source_icc_profile, self._linear_dng_metadata = b"", None
        self.import_mode, self.split_method, self.split_param = import_mode, split_method, split_param
        self.single_folder_images_with_times, self.use_gpu = single_folder_images_with_times or [], bool(use_gpu)
        self.runtime_settings = {**(self.processing_settings.get('runtime_settings') or {}), **(runtime_settings or {})}
        self.registration_parameters = desktop_registration_parameters(
            self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ())),
            registration_parameters if registration_parameters is not None else self.processing_settings.get('registration_parameters'))
        self.sharpen_strength = validate_sharpen_strength(self.runtime_settings.get('sharpen_strength', DEFAULT_SHARPEN_STRENGTH))
        self.image_loader = image_loader.ImageStackLoader()
        self.image_loader.should_cancel = lambda: self.is_cancelled
        self._init_pipeline_options(
            reg_downscale_width=reg_downscale_width, tile_enabled=tile_enabled, tile_block_size=tile_block_size,
            tile_overlap=tile_overlap, tile_threshold=tile_threshold, ai_batch_size=ai_batch_size, use_gpu=use_gpu,
            exposure_match=self.runtime_settings.get('exposure_match', exposure_match),
            exposure_reference_index=self.runtime_settings.get('exposure_reference_index'),
            exposure_match_rgb=self.runtime_settings.get('exposure_match_rgb', False),
            resource_preference=resource_preference, thread_count=thread_count, min_batch=2)

    def _registration_width(self, images) -> int | None:
        if (ratio := self.processing_settings.get('reg_scale_percent', 100)) is None or int(ratio) >= 100:
            return self.reg_downscale_width
        try:
            widest = max(int(img.shape[1]) for img in images)
        except Exception:
            logger.debug('Registration downscale width fell back to cached value', exc_info=True)
            return self.reg_downscale_width
        return max(64, int(round(widest * int(ratio) / 100.0)))

    def _frame_exif(self, path, cached=None):
        if self._strip_exif:
            return b''
        return cached if cached is not None else (image_loader._read_exif_bytes(path) if path else b'')

    def _sync_loader_metadata(self, paths):
        self._source_icc_profile = image_loader.common_icc_profile(paths)
        self.image_loader.px_size_um = image_loader._consistent_px_size_um([scalebar.detect_px_size_um(p) for p in paths])

    def _save_image(self, path: str, image, extension: str, scale_cfg=None,
                    watermark_cfg=None, exif=b'', ome_metadata=None, icc_profile=None) -> bool:
        from core.workers import resolve_frame
        self._raise_if_cancelled()
        ext = extension.lower().lstrip('.')
        params = ([cv2.IMWRITE_JPEG_QUALITY, max(0, min(100, int(self.processing_settings.get('jpg_quality', 100))))]
                  if ext in ('jpg', 'jpeg', 'jpe', 'jfif') else [])
        with log_operation("batch_image_write", path=path, extension=extension,
                           parameters=params, shape=image.shape, dtype=str(image.dtype)) as operation:
            try:
                from utils.image_utils import imwrite_auto
                should_cancel = lambda: self.is_cancelled
                image = _burn_frame_annotations(resolve_frame(image), scale_cfg=scale_cfg, watermark_cfg=watermark_cfg, should_cancel=should_cancel)
                is_dng = ext == 'dng'
                profile = b'' if is_dng else (self._source_icc_profile if icc_profile is None else icc_profile)
                def write_image(staging):
                    return imwrite_auto(
                        staging, image, params, exif=exif, icc_profile=profile, strip_exif=self._strip_exif, should_cancel=should_cancel,
                        linear_dng_metadata=self._linear_dng_metadata if is_dng else None,
                        linear_dng_px_size_um=getattr(self.image_loader, 'px_size_um', None) if is_dng else None)
                if ome_metadata is not None and ext not in ('tif', 'tiff'):
                    from core.ome_tiff import publish_ome_image_with_sidecar
                    path, sidecar = publish_ome_image_with_sidecar(path, write_image, ome_metadata, should_cancel)
                    self._task_artifacts.append(sidecar)
                else:
                    if ome_metadata is not None:
                        from core.ome_tiff import write_ome_image
                        writer = lambda staging: write_ome_image(staging, image, ome_metadata, profile)
                    else:
                        writer = write_image
                    path = export_paths.publish_unique(path, writer, should_cancel=should_cancel)
            except RegistrationCancelled:
                operation.cancel()
                raise
            except InterruptedError as exc:
                operation.cancel()
                raise RegistrationCancelled() from exc
            except Exception as exc:
                operation.fail()
                self._task_failures.append({'path': path, 'error': _image_write_failure_text(exc)})
                return False
            self._task_artifacts.append(path)
            self._excluded_frame_paths.add(path)
            return True

    def _build_ome_tasks(self, listing_errors, missing_groups):
        from core.ome_tiff import OmeGroup, inspect_ome_tiff
        if self.processing_settings.get('format', 'png').lstrip('.').lower() not in ('png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'):
            raise ValueError(trans.t('batch_ome_format_error'))
        retry_by_source = None
        if self._retry_tasks is not None:
            retry_by_source = {}
            for retry in self._retry_tasks:
                groups = retry_by_source.setdefault(retry.paths[0], [])
                if isinstance(retry.data, OmeGroup):
                    groups.append(retry.data)
        tasks = []
        for path in (self.folder_paths if retry_by_source is None else retry_by_source):
            requested = retry_by_source[path] if retry_by_source is not None else ()
            try:
                groups = (g for item in inspect_ome_tiff(path, lambda: self.is_cancelled) for g in item.groups())
                if requested:
                    by_name = {g.name: g for g in groups if g.name in {r.name for r in requested}}
                    for g in requested:
                        if (refreshed := by_name.get(g.name)) is None:
                            missing_groups[path, g.name] = KeyError(g.name)
                        tasks.append((g.name, refreshed or g))
                else:
                    tasks.extend((g.name, g) for g in groups)
            except RegistrationCancelled:
                break
            except Exception as exc:
                listing_errors[path] = exc
                tasks.extend((g.name, g) for g in requested) if requested else tasks.append((os.path.basename(path), path))
        return tasks

    def run(self):
        """Run all input modes with identical terminal-state accounting."""
        from core.ome_tiff import OmeGroup
        from core.video_import import VideoDecodeSession, is_video_file
        from tifffile import TiffFile
        ome, ome_reader_path, video_session, listing_errors, missing_groups = self.import_mode == 'ome_tiff', None, None, {}, {}
        settings = dict(
            method=self.processing_settings.get('fusion_method'), parameters=self.processing_settings.get('fusion_params'),
            registration=self.processing_settings.get('alignment', self.processing_settings.get('reg_methods', ())),
            registration_parameters=self.registration_parameters, output_type=self.output_type, output_path=self.output_path,
            runtime_settings=self.runtime_settings, folder_count=len(self.folder_paths), import_mode=self.import_mode,
            split_method=self.split_method, split_param=self.split_param, **self._pipeline_log_fields())
        with log_operation("batch", **settings) as operation, ExitStack() as ome_readers, ExitStack() as video_stack:
            try:
                if self.processing_settings.get('group_size', 0) and self.import_mode != 'multiple_folders':
                    raise ValueError('Grouped fusion supports multiple folder mode only; split mode preloads frames')
                split, stacks, source = self.import_mode == 'single_folder', None, None
                if ome:
                    tasks = self._build_ome_tasks(listing_errors, missing_groups)
                elif self._retry_tasks is not None:
                    tasks = [(t.name, t.data) for t in self._retry_tasks]
                    source = self._retry_tasks[0].split_source if (split and self._retry_tasks) else None
                elif split:
                    stacks = self._split_images_for_processing()
                    source = os.path.dirname(stacks[0][0][0]) if stacks and stacks[0] else ''
                    tasks = [(f'{os.path.basename(source)}_{i + 1:03d}', stack) for i, stack in enumerate(stacks)]
                else:
                    tasks = [(os.path.splitext(os.path.basename(p))[0] if os.path.isfile(p) and is_video_file(p)
                              else os.path.basename(os.path.normpath(p)), p) for p in self.folder_paths]
                if not ome and not (split and self._retry_tasks is not None):
                    self._refuse_earlier_result_as_input(stacks if split else None, listing_errors)
                total, retry_tasks = len(tasks), []
                for index, (name, data) in enumerate(tasks):
                    task = {'name': name, 'status': 'not_started', 'artifacts': [], 'failures': []}
                    self.task_results.append(task)
                    if self.is_cancelled:
                        continue
                    self._task_artifacts, self._task_failures, self._linear_dng_metadata, self._folder_load_outcome, self._task_progress = task['artifacts'], task['failures'], None, None, (index, total)
                    self.progress_updated.emit(index, total, trans_batch_progress(index + 1, total, name))
                    group = data if ome and isinstance(data, OmeGroup) else None
                    task_source = self._retry_tasks[index].split_source if split and self._retry_tasks and index < len(self._retry_tasks) else source
                    source_path = group.series.source if group else (task_source if split else data)
                    with log_operation("batch_folder", task_name=name, folder=source_path, index=index, total=total) as folder_op:
                        try:
                            if not split and source_path in listing_errors:
                                raise listing_errors[source_path]
                            if group is not None and (source_path, name) in missing_groups:
                                raise missing_groups[source_path, name]
                            with heavy_job(lambda: self.is_cancelled), scratch_directory(separate=True):
                                if split:
                                    if self.processing_settings.get('format', 'png').lstrip('.').lower() == 'dng':
                                        self._source_icc_profile = b''
                                    else:
                                        self._sync_loader_metadata(list(dict.fromkeys(item[0] for item in data)))
                                    self._process_single_stack(data, self._get_output_path_for_single_folder(task_source), name, index)
                                elif group is not None:
                                    if source_path != ome_reader_path:
                                        ome_readers.close()
                                        ome_reader_path = None
                                        ome_reader = ome_readers.enter_context(TiffFile(source_path))
                                        ome_reader_path = source_path
                                    self._process_ome_group(ome_reader, group, name, index)
                                elif os.path.isfile(data) and is_video_file(data):
                                    video_session = video_session or video_stack.enter_context(VideoDecodeSession())
                                    self.process_single_video(data, video_session=video_session)
                                else:
                                    self.process_single_folder(data)
                                self._raise_if_cancelled()
                            task['status'] = 'success'
                        except RegistrationCancelled:
                            folder_op.cancel()
                            self.is_cancelled, task['status'] = True, 'cancelled'
                        except Exception as exc:
                            from utils.report_bundle import LOAD_OUTCOMES
                            details = {'load_outcome': self._folder_load_outcome, **({'failed_count': failed} if (failed := getattr(self.image_loader, 'failed_count', 0)) > 0 else {})} if self._folder_load_outcome in LOAD_OUTCOMES else {}
                            folder_op.fail(exc, **details)
                            task['status'] = 'partial' if task['artifacts'] else 'failed'
                            task['error'] = str(exc) + (f'\n{exc.source_name}' if isinstance(exc, RejectedAlignmentFrame) and exc.source_name else '')
                            if split:
                                if data and all(item[0] for item in data):
                                    retry_tasks.append(_BatchRetryTask(name, data, tuple(dict.fromkeys(item[0] for item in data)), split_source=task_source))
                            else:
                                retry_tasks.append(_BatchRetryTask(name, data, (source_path,), not ome and (not is_video_file(source_path) or os.path.isdir(source_path))))
                    self.progress_updated.emit(index + 1, total, trans_batch_progress(index + 1, total, name))
                counts = _count_task_states(self.task_results, total)
                if counts['failed'] or counts['partial']:
                    operation.fail()
                if self.is_cancelled:
                    operation.cancel()
                self.finished.emit({
                    'success': counts['success'], 'total': total,
                    'failed': [f"{t['name']}: {t['error']}" for t in self.task_results if 'error' in t],
                    'cancelled': self.is_cancelled, 'outputs': list(self.written_paths),
                    'aligned_stacks': [item for item in self.aligned_stacks if item['files']],
                    'watermark_outputs': bool(self._stack_watermark('output')),
                    'retry_tasks': retry_tasks if not self.is_cancelled else [],
                    'tasks': list(self.task_results), 'counts': counts,
                })
            except Exception as exc:
                operation.fail()
                self.error.emit(str(exc))

    def _process_ome_group(self, tif, group, name, index):
        from core.ome_tiff import load_ome_group
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        entries, self._source_icc_profile, x_scale, y_scale, transposed = load_ome_group(tif, group, scale, lambda: self.is_cancelled)
        physical_x = group.series.physical_sizes.get('Y' if transposed else 'X')
        micrometres = physical_x.as_micrometres() if physical_x else None
        self.image_loader.px_size_um = micrometres * scale / x_scale if micrometres else None
        self._process_single_stack(entries, self._get_output_path_for_single_folder(os.path.dirname(group.series.source)),
                                   name, index, ome_group=group, ome_transform=(x_scale, y_scale, transposed))

    def _refuse_earlier_result_as_input(self, stacks, listing_errors):
        method = self.processing_settings.get('fusion_method')
        if not method or method == 'none':
            return
        if existing := export_paths.batch_result_among_inputs(
                () if stacks is not None else self.folder_paths,
                [[item[0] for item in stack] for stack in stacks] if stacks is not None else None,
                self.output_type, self.output_path, self.processing_settings.get('format', 'png'),
                exclude_paths=self._excluded_frame_paths, prefix=self.processing_settings.get('output_name_prefix') or '',
                template=self.processing_settings.get('output_filename_template') or '', listing_errors=listing_errors):
            raise ValueError(trans.t('batch_result_is_input').format(path=existing))

    def _is_correction_reference(self, path) -> bool:
        return any(same_path(path, ref) for ref in (
            self.processing_settings.get('flat_field_path', ''), self.processing_settings.get('defect_mask_path', '')) if ref)

    def _resolve_tile_kwargs(self, method: str) -> dict:
        return self._tile_kwargs(method, runtime=self.runtime_settings)

    def _split_images_for_processing(self):
        keep = lambda item: not self._is_correction_reference(item[0])
        if self._frozen_stacks is not None:
            if not self._frozen_stacks or any(not stack for stack in self._frozen_stacks):
                raise ValueError('Frozen batch plan contains no frames')
            if any(not keep(item) for stack in self._frozen_stacks for item in stack):
                raise ValueError('Frozen batch plan contains a correction reference')
            return self._frozen_stacks
        entries = [item for item in self.single_folder_images_with_times if keep(item)]
        if not entries:
            return [[]] if self.single_folder_images_with_times else []
        if self.split_method in ("count", "time_threshold"):
            fn = self.image_loader.split_by_count if self.split_method == "count" else self.image_loader.split_by_time_threshold
            return fn(entries, self.split_param or (5 if self.split_method == "count" else 5.0))
        if self.split_method == "adaptive":
            return self.image_loader.split_adaptive(entries, thread_count=self.thread_count)
        if self.split_method == "exposure":
            from core.exposure_split import split_by_exposure
            return split_by_exposure(entries, ev_step=float(self.split_param or (1.0 / 3.0)))
        return [entries]

    def _stack_scale_cfg(self, target='output') -> Optional[dict]:
        cfg = dict(self.processing_settings.get('scale_bar') or {})
        if not cfg or not scalebar.applies_to(cfg.pop('target', 'all'), target):
            return None
        manual, detected = float(cfg.pop('manual_px_um', 0) or 0), getattr(self.image_loader, 'px_size_um', None)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        if not (px_um := manual / scale if manual > 0 else (detected / scale if detected else None)):
            return None
        cfg['px_um'] = px_um
        return cfg

    def _stack_watermark(self, target='output') -> Optional[dict]:
        raw = self.processing_settings.get('watermark')
        if not isinstance(raw, dict):
            return None
        if any(item in raw for item in watermark.TARGETS):
            cfg = watermark.safe_config(raw.get(target))
        elif target in (raw.get('targets') or ()):
            cfg = watermark.safe_config({k: raw.get(k, d) for k, (_a, d) in watermark.ATTRS.items()})
        else:
            return None
        return cfg.to_dict() if cfg is not None else None

    def _load_linear_raw_checked(self, raw_paths, scale):
        self.image_loader.should_cancel = lambda: self.is_cancelled
        ok, msg, images, names = self.image_loader.load_linear_raw_stack(raw_paths, scale_factor=scale, thread_count=self.thread_count, resource_preference=getattr(self, 'resource_preference', PREFERENCE_DEFAULT))
        self._folder_load_outcome = getattr(self.image_loader, 'last_load_outcome', None)
        self._raise_if_cancelled()
        if not ok or not images or getattr(self.image_loader, 'linear_dng_metadata', None) is None:
            raise ValueError(msg or 'Linear DNG export requires matching camera RAW frames')
        self._linear_dng_metadata, self._source_icc_profile = self.image_loader.linear_dng_metadata, b''
        return images, names

    def _log_batch_fusion(self, fusion, frames, *, origin, steps, registration_width, **extra):
        runtime, settings = self.runtime_settings, self.processing_settings
        log_effective_fusion(
            fusion, frames, origin=origin, thread_count=self.thread_count,
            registration=steps, registration_parameters=self.registration_parameters,
            registration_downscale_width=registration_width,
            registration_brightness_reference='last' if self.exposure_match else 'first',
            sharpen_output=bool(runtime.get('sharpen_output', False)), sharpen_strength=self.sharpen_strength,
            sensor_denoise=bool(settings.get('sensor_denoise', False)),
            defect_mask=bool(settings.get('defect_mask_path', '')), flat_field=bool(settings.get('flat_field_path', '')),
            load_scale_factor=float(settings.get('load_scale_factor', 1.0)), **extra)

    def _batch_scope(self, images, steps, method, need_fusion):
        tk = self._resolve_tile_kwargs(method)
        return open_render_scope(images, steps=steps, method=method, need_fusion=need_fusion,
                                 tile_threshold=tk['tile_threshold'] if tk['tile_enabled'] else None,
                                 exposure_match=self.exposure_match, should_cancel=lambda: self.is_cancelled)

    def _align_batch_frames(self, images, alignment, *, defer_warps, need_fusion=False, reverse=False):
        reg_width = self._registration_width(images)
        ordered = list(reversed(images)) if reverse else images
        aligned, _ = _align_ordered(
            ordered, method=alignment, parameters=self.registration_parameters, downscale_width=reg_width,
            exposure_match=self.exposure_match, use_gpu=self.use_gpu, defer_warps=defer_warps, reversed_inputs=reverse,
            recover_ecc=need_fusion and 'ecc' in alignment_steps(alignment),
            thread_count=self.thread_count, resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled)
        return (list(reversed(aligned)) if reverse else aligned), reg_width

    def _run_batch_fusion(self, fusion, method, params, frames, *, origin, steps, registration_width,
                          prepare_cancel=None, log_extra=None):
        self._log_batch_fusion(fusion, frames, origin=origin, steps=steps,
                               registration_width=registration_width, **(log_extra or {}))
        fusion_input, is_16bit = prepare_fusion_input(frames, prepare_cancel)
        return self._fuse_one_stack(fusion, method, fusion_input, params), is_16bit

    def _process_single_stack(self, stack_images_with_times, output_dir, stack_name, stack_index, *, ome_group=None, ome_transform=None):
        from core.workers import resolve_frame
        """Process one stack produced by splitting a folder."""
        stack_images_with_times = [item for item in stack_images_with_times if not self._is_correction_reference(item[0])]
        settings, runtime = self.processing_settings, self.runtime_settings
        output_format = settings.get('format', 'png').lstrip('.').lower()
        needs_linear_reload = (output_format == 'dng' and self._linear_dng_metadata is None)
        images = [] if needs_linear_reload else [item[1] for item in stack_images_with_times]
        alignment = settings.get('alignment', settings.get('reg_methods', ()))
        with log_operation("batch_stack", stack_name=stack_name, stack_index=stack_index,
                           method=settings.get('fusion_method'), parameters=settings.get('fusion_params'),
                           registration=alignment, registration_parameters=self.registration_parameters,
                           **(frame_details(images) if not needs_linear_reload else {"frame_count": len(stack_images_with_times)})) as operation:
            try:
                original_paths = [item[0] for item in stack_images_with_times]
                export_names = [item[3] if len(item) > 3 else item[0] for item in stack_images_with_times]
                frame_exifs = [item[4] if len(item) > 4 else None for item in stack_images_with_times]
                frame_profiles = [item[5] if len(item) > 5 else None for item in stack_images_with_times]
                result_profile = self._source_icc_profile
                self._raise_if_cancelled()
                if not stack_images_with_times:
                    raise ValueError('No frames to process')
                method = settings.get('fusion_method')
                single_ome_plane = ome_group is not None and len(stack_images_with_times) == 1
                if method and method != 'none' and len(stack_images_with_times) < 2 and not single_ome_plane:
                    raise ValueError('Fusion requires at least two frames')
                scale = float(settings.get('load_scale_factor', 1.0))
                if needs_linear_reload:
                    if not original_paths or any(not p for p in original_paths):
                        raise ValueError('Linear DNG export requires matching camera RAW source files')
                    images, linear_names = self._load_linear_raw_checked(original_paths, scale)
                    if linear_names and len(linear_names) == len(export_names):
                        export_names = linear_names
                    if len(loader_exifs := tuple(getattr(self.image_loader, 'source_exifs', ()) or ())) == len(images):
                        frame_exifs = [ex if ex is not None else lex for ex, lex in zip(frame_exifs, loader_exifs)]
                    frame_profiles, result_profile = [b''] * len(images), b''
                steps = () if single_ome_plane else alignment_steps(alignment)
                mask_path, denoise = settings.get('defect_mask_path', ''), bool(settings.get('sensor_denoise', False))
                reference, has_method = settings.get('flat_field_path', ''), bool(method and method != 'none')
                lazy_fusion = ((not has_method or get_fusion(method).streaming_sources) and all(s in ('openfocus', 'homography', 'ecc') for s in steps))
                aligned_images = (list(images) if lazy_fusion else _materialize_pipeline_stack(
                    images, images, lambda: self.is_cancelled, need_fusion=has_method, exposure_match=self.exposure_match, steps_count=len(steps), manual_cleanup=bool(mask_path or reference)))
                _preflight_defect_mask(mask_path, scale, original_paths, lambda: self.is_cancelled)
                if mask_path: aligned_images = _apply_manual_sensor_cleanup(aligned_images, mask_path, lambda: self.is_cancelled, lazy=lazy_fusion)
                if reference and any(img.ndim == 3 and img.shape[2] == 4 for img in images):
                    raise ValueError('Flat-field correction is not supported for transparent input')
                if reference:
                    aligned_images = _apply_flat_field_stack(aligned_images, reference, scale, lambda: self.is_cancelled, lazy=lazy_fusion)
                _raise_if_alpha_disallowed(images, bool(
                    steps or not has_method or output_format != 'png' or settings.get('scale_bar') or settings.get('save_aligned', False)))
                registration_width, reverse_reg = None, _ordered_openfocus_registration(alignment, method, runtime.get('sort_mode', 'asc'))
                defer, scope = self._batch_scope(images, steps, method, has_method)
                with scope:
                    if (stream := _stream_batch_bridge.try_stream_batch_align_fuse(self, aligned_images, method, settings, runtime, steps=steps)) is None and steps:
                        aligned_images, registration_width = self._align_batch_frames(
                            aligned_images, alignment, defer_warps=defer, need_fusion=has_method, reverse=reverse_reg)
                    fusion_method, result, aligned_for_export = (None if method == "none" else method), None, list(aligned_images)
                    save_aligned, sharpen = bool(settings.get('save_aligned', False)), bool(runtime.get('sharpen_output', False))
                    if stream is not None: result = _finalize_fused_output(stream[0], denoise=denoise, sharpen=sharpen, strength=self.sharpen_strength, thread_count=self.thread_count, is_16bit=stream[1], transparent=None, should_cancel=lambda: self.is_cancelled)
                    elif fusion_method and single_ome_plane:
                        result = _apply_optional_sharpen(resolve_frame(aligned_images[0]), sharpen, self.sharpen_strength, self.thread_count, lambda: self.is_cancelled)
                    elif fusion_method:
                        fusion_params = resolve_fusion_parameters(fusion_method, settings.get('fusion_params'))
                        if not save_aligned:
                            aligned_for_export = None
                        color_frames, transparent = _crop_transparent_for_gui(aligned_images, lambda: self.is_cancelled)
                        if any(f.dtype == np.uint16 for f in color_frames) and ome_group is None:
                            from core.fusion_color import plan_fusion_colors
                            read_profiles = {}
                            for idx, (path, source) in enumerate(zip(original_paths, images)):
                                if frame_profiles[idx] is None and path:
                                    self._raise_if_cancelled()
                                    key = path, getattr(source, 'page', None)
                                    frame_profiles[idx] = read_profiles.setdefault(key, image_loader._read_icc_profile(*key))
                            if (color := plan_fusion_colors(color_frames, frame_profiles)) is not None:
                                color_frames, result_profile = color.apply(color_frames), color.output_profile
                        fusion = self._build_fusion(fusion_method, fusion_params, base_frame=runtime.get('base_frame', 'none'),
                                                    sort_mode=runtime.get('sort_mode', 'asc'), **self._resolve_tile_kwargs(fusion_method))
                        if aligned_for_export is None:
                            del aligned_images
                        fused, is_16bit = self._run_batch_fusion(
                            fusion, fusion_method, fusion_params, color_frames, origin='batch', steps=steps,
                            registration_width=registration_width if steps else None, prepare_cancel=lambda: self.is_cancelled,
                            log_extra={'reverse_registration': reverse_reg if steps else False})
                        result = _finalize_fused_output(
                            fused, denoise=denoise, sharpen=sharpen, strength=self.sharpen_strength, thread_count=self.thread_count,
                            is_16bit=is_16bit, transparent=transparent, should_cancel=lambda: self.is_cancelled)
                    else:
                        save_aligned = True
                saved = self._export_stack_outputs(
                    output_dir, stack_name, output_format, result, aligned_for_export, save_aligned,
                    images, export_names, original_paths, frame_exifs, frame_profiles, result_profile,
                    fusion_method, alignment, ome_group, ome_transform)
                if not (written := sum(saved)):
                    raise OSError(f'No files were written for {stack_name}')
                if written != len(saved):
                    raise PartialWriteError(f'{written}/{len(saved)} files were written for {stack_name}')
            except RejectedAlignmentFrame as error:
                name = export_names[error.frame_index]
                error.source_name = os.path.basename(name) if name else None
                raise
            except RegistrationCancelled:
                operation.cancel()
                raise

    def _export_stack_outputs(self, output_dir, stack_name, output_format, result, aligned_for_export,
                              save_aligned, images, export_names, original_paths, frame_exifs,
                              frame_profiles, result_profile, fusion_method, alignment, ome_group, ome_transform):
        saved = []
        def _save_and_record(dest, img, scale_cfg, wm_cfg, exif, profile, z=None, bucket=self.written_paths):
            meta = {'ome_metadata': ome_group.metadata(*ome_transform, **({'z': z} if z is not None else {}))} if ome_group is not None else {}
            ok = self._save_image(dest, img, output_format, scale_cfg=scale_cfg, watermark_cfg=wm_cfg, exif=exif, icc_profile=profile, **meta)
            saved.append(ok)
            if ok:
                bucket.append(self._task_artifacts[-1])
        if result is not None:
            if ome_group is not None and ome_group.series.samples == 1 and result.ndim == 3:
                monochrome = _fs.create_transient_frame(result.shape[:2], result.dtype)
                cv2.cvtColor(result, cv2.COLOR_BGR2GRAY, dst=monochrome)
                result = monochrome
            stem = self._format_batch_output_stem(stack_name, filenames=export_names, folder_path=stack_name,
                                                  result=result, frame_count=len(images), fusion_method=fusion_method, alignment=alignment)
            _save_and_record(os.path.join(output_dir, f'{stem}.{output_format}'), result, self._stack_scale_cfg(),
                             self._stack_watermark('output'), self._frame_exif(original_paths[0], frame_exifs[0]), result_profile)
        if save_aligned and aligned_for_export is not None:
            stack_cfg, stack_wm = self._stack_scale_cfg('registered'), self._stack_watermark('registered')
            directory = create_stack_directory(output_dir, f'{stack_name}_aligned')
            artifact = {'path': directory, 'name': stack_name, 'files': [], 'annotations_baked': bool(stack_cfg), 'watermark_baked': bool(stack_wm)}
            self.aligned_stacks.append(artifact)
            for idx, image in enumerate(aligned_for_export):
                _save_and_record(os.path.join(directory, frame_export_name(export_names[idx], idx, output_format)),
                                 image, stack_cfg, stack_wm, self._frame_exif(original_paths[idx], frame_exifs[idx]),
                                 frame_profiles[idx], z=idx, bucket=artifact['files'])
        return saved

    def _fuse_one_stack(self, fusion, fusion_method, fusion_input, fusion_params):
        return fusion.fuse(fusion_input, parameters=resolve_fusion_parameters(fusion_method, fusion_params),
                           thread_count=self.thread_count, should_cancel=lambda: self.is_cancelled)

    def _collect_folder_image_paths(self, folder_path):
        if not os.path.isdir(folder_path):
            raise ValueError("Selected path is not a valid directory")
        if not (image_files := self.image_loader.folder_image_files(folder_path, self._excluded_frame_paths)):
            raise ValueError("No supported image files found in the folder")
        image_files.sort(key=lambda x: natural_sort_key(x[0]))
        return [path for _, path in image_files]

    def process_single_folder(self, folder_path):
        if self.processing_settings.get('group_size', 0):
            return self._process_grouped_folder(folder_path)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        self.image_loader.should_cancel = lambda: self.is_cancelled
        if self.processing_settings.get('format', 'png').lstrip('.').lower() == 'dng':
            source_paths = self._collect_folder_image_paths(folder_path)
            images, filenames = self._load_linear_raw_checked(source_paths, scale)
        else:
            self._linear_dng_metadata = None
            success, message, images, filenames = self.image_loader.load_from_folder(folder_path, scale_factor=scale, thread_count=self.thread_count, resource_preference=getattr(self, 'resource_preference', PREFERENCE_DEFAULT), exclude_paths=self._excluded_frame_paths)
            self._raise_if_cancelled()
            self._folder_load_outcome = getattr(self.image_loader, 'last_load_outcome', None)
            if getattr(self.image_loader, 'failed_count', 0) or not success or not images:
                raise ValueError(message)
            self._source_icc_profile = getattr(self.image_loader, 'source_icc_profile', b'')
            source_paths = getattr(self.image_loader, 'image_paths', None) or []
        if len(source_paths) != len(images):
            source_paths = ([None] * len(images) if self.processing_settings.get('defect_mask_path')
                            else [os.path.join(folder_path, name) for name in filenames])
        pad = lambda attr: (vals if len(vals := tuple(getattr(self.image_loader, attr, ()) or ())) == len(images) else (None,) * len(images))
        entries = [(sp, img, None, name, ex, icc)
                   for name, img, sp, ex, icc in zip(filenames, images, source_paths, pad('source_exifs'), pad('source_icc_profiles'))]
        self._process_single_stack(entries, self._get_output_path_for_single_folder(folder_path),
                                   os.path.basename(os.path.normpath(folder_path)), 0)

    def process_single_video(self, video_path, video_session=None):
        from core.video_import import load_video
        for cond, msg in (
            (self.processing_settings.get('group_size', 0), 'Grouped fusion does not support video inputs; disable grouping to process video files'),
            (self.processing_settings.get('format', 'png').lstrip('.').lower() == 'dng', 'Linear DNG export requires matching camera RAW frames'),
            (self.processing_settings.get('defect_mask_path', ''), 'Cannot use a sensor defect mask with video frames'),
        ):
            if cond:
                raise ValueError(msg)
        scale = float(self.processing_settings.get('load_scale_factor', 1.0))
        success, message, images = load_video(video_path, scale, lambda: self.is_cancelled, session=video_session)
        if self.is_cancelled or message == 'CANCELLED':
            raise RegistrationCancelled()
        if not success or not images:
            raise ValueError(message or 'No frames could be extracted from the video')
        self._linear_dng_metadata, self._source_icc_profile, self.image_loader.px_size_um = None, b'', None
        abs_video = os.path.abspath(video_path)
        stem = os.path.splitext(os.path.basename(abs_video))[0]
        entries = [(abs_video, img, None, f'{stem}_frame_{idx:04d}.png', b'', b'') for idx, img in enumerate(images)]
        try:
            self._process_single_stack(entries, self._get_output_path_for_single_folder(os.path.dirname(abs_video)), stem, 0)
        finally:
            entries.clear()
            images.clear()

    def _process_grouped_folder(self, folder_path):
        from core.grouped_fusion import grouped_fuse, prepare_grouped_colors
        from utils.image_utils import normalize_fuse_input
        settings, runtime = self.processing_settings, self.runtime_settings
        size, overlap, method = settings.get('group_size', 0), settings.get('group_overlap', 0), settings.get('fusion_method')
        checks = (
            (settings.get('format', 'png').lstrip('.').lower() == 'dng', 'Grouped fusion does not support Linear DNG export'),
            (not isinstance(size, int) or isinstance(size, bool) or size < 2, 'Grouped fusion requires group size at least 2'),
            (not isinstance(overlap, int) or isinstance(overlap, bool) or not 0 <= overlap <= size - 2, 'Grouped fusion overlap must be between 0 and group size minus 2'),
            (not method or method == 'none', 'Grouped fusion requires a fusion method'),
            (settings.get('save_aligned'), 'Grouped fusion cannot export aligned frames'),
            (any(settings.get(k) for k in ('depth_map', 'provenance', 'save_depth', 'save_provenance')), 'Grouped fusion cannot export original-frame depth or provenance'),
            (self.exposure_match and self.exposure_reference_index is not None,
             'Grouped fusion uses a reference within each group. Set the exposure reference to Auto or disable grouping.'),
            (not os.path.isdir(folder_path), 'Selected path is not a valid directory'),
        )
        for cond, msg in checks:
            if cond:
                raise ValueError(msg)
        files = sorted(self.image_loader.folder_image_files(folder_path, self._excluded_frame_paths), key=lambda item: natural_sort_key(item[0]))
        if len(paths := [p for _, p in files]) < 2:
            raise ValueError('Fusion requires at least two frames')
        scale, mask_path, denoise = float(settings.get('load_scale_factor', 1.0)), settings.get('defect_mask_path', ''), bool(settings.get('sensor_denoise', False))
        _preflight_defect_mask(mask_path, scale, paths, lambda: self.is_cancelled)
        source_exif = self._frame_exif(paths[0])
        self._sync_loader_metadata(paths)
        sort_mode = runtime.get('sort_mode', 'asc')
        if sort_mode == 'desc' and get_fusion(method).sort_frames:
            paths.reverse()
            sort_mode = 'asc'
        params, alignment = resolve_fusion_parameters(method, settings.get('fusion_params')), settings.get('alignment', settings.get('reg_methods', ()))
        steps = alignment_steps(alignment)
        if 'openfocus' in steps and self.registration_parameters.get('reference_frame', 1) != 1:
            raise ValueError('Grouped fusion cannot use a stack-wide alignment reference; use frame 1 or disable grouping')
        fusion = self._build_fusion(method, params, base_frame=runtime.get('base_frame', 'none'),
                                    sort_mode=sort_mode, exposure_reference_index=None, **self._resolve_tile_kwargs(method))
        mask = sensor_cleanup.load_sensor_defect_mask(mask_path, cancel_callback=lambda: self.is_cancelled) if mask_path else None
        reference = settings.get('flat_field_path', '')
        gain = dust_map.grouped_flat_field_gain(reference, scale=scale, should_cancel=lambda: self.is_cancelled) if reference else None
        def preprocess(image):
            if mask_path:
                image = sensor_cleanup.cleanup_sensor_image(image, defect_mask_path=mask, cancel_callback=lambda: self.is_cancelled)
            return dust_map.apply_flat_field(image, gain) if reference else image
        group_number = 0
        def fuse_group(images):
            nonlocal group_number
            group_number += 1
            defer, scope = self._batch_scope(images, steps, method, True)
            with scope:
                reg_width = None
                if steps:
                    images, reg_width = self._align_batch_frames(images, alignment, defer_warps=defer, need_fusion=True)
                fused, is_16bit = self._run_batch_fusion(
                    fusion, method, params, images, origin='batch_group', steps=steps, registration_width=reg_width,
                    log_extra={'group_number': group_number, 'group_size': size, 'group_overlap': overlap,
                               'source_order_reversed': runtime.get('sort_mode', 'asc') == 'desc' and get_fusion(method).sort_frames})
            return quantize_fuse_output(fused, is_16bit)
        def progress(stage, completed, total):
            task_index, task_total = getattr(self, '_task_progress', (0, 1))
            self.progress_updated.emit(task_index, task_total, trans.t('batch_group_progress').format(stage=stage, completed=completed, total=total))
        color_preparation = prepare_grouped_colors(paths, should_cancel=lambda: self.is_cancelled)
        result = grouped_fuse(paths, size, overlap, fuse_group, scale_factor=scale, thread_count=self.thread_count,
                              resource_preference=self.resource_preference, should_cancel=lambda: self.is_cancelled,
                              progress=progress, preprocess=preprocess if (mask_path or reference) else None,
                              color_preparation=color_preparation)
        result = sensor_cleanup.denoise_fused_frame(result, is_16bit=True, should_cancel=lambda: self.is_cancelled) if denoise and result is not None else result
        if runtime.get('sharpen_output', False) and self.sharpen_strength:
            frames, is_16bit = normalize_fuse_input([result])
            result = quantize_fuse_output(_apply_optional_sharpen(
                frames[0], True, self.sharpen_strength, self.thread_count, lambda: self.is_cancelled), is_16bit)
        output_format, name = settings.get('format', 'png').lstrip('.').lower(), os.path.basename(os.path.normpath(folder_path))
        stem = self._format_batch_output_stem(name, filenames=[fn for fn, _ in files], folder_path=folder_path,
                                              result=result, frame_count=len(paths), fusion_method=method, alignment=alignment)
        output = os.path.join(self._get_output_path_for_single_folder(folder_path), f'{stem}.{output_format}')
        if not self._save_image(output, result, output_format, scale_cfg=self._stack_scale_cfg(),
                                watermark_cfg=self._stack_watermark('output'), exif=source_exif, icc_profile=color_preparation.output_profile):
            raise OSError(f'No files were written for {name}')
        self.written_paths.append(self._task_artifacts[-1])

    def _format_batch_output_stem(self, default_stem: str, *, filenames, folder_path: str,
                                  result, frame_count: int, fusion_method, alignment) -> str:
        template = (self.processing_settings.get('output_filename_template') or '').strip()
        prefix = self.processing_settings.get('output_name_prefix') or ''
        if not template and not prefix:
            return default_stem
        from core.algorithms import get_registration
        from core.filename_template import apply_output_naming, build_template_context
        f_tag = 'None' if not fusion_method or fusion_method == 'none' else get_fusion(fusion_method).file_tag
        align_id = alignment if isinstance(alignment, str) else (alignment[0] if isinstance(alignment, (list, tuple)) and alignment else 'none')
        try:
            a_tag = 'NoAlign' if not align_id or align_id == 'none' else get_registration(align_id).file_tag
        except Exception:
            a_tag = str(align_id or 'NoAlign')
        height, width = (int(result.shape[0]), int(result.shape[1])) if result is not None and getattr(result, 'ndim', 0) >= 2 else (None, None)
        ctx = build_template_context(
            filenames=filenames, folder_path=folder_path, method=f_tag, align=a_tag, frame_count=frame_count,
            width=width, height=height, fusion_params=self.processing_settings.get('fusion_params'))
        return apply_output_naming(default_stem, template=template, prefix=prefix, context=ctx)

    def _get_output_path_for_single_folder(self, source_folder_path):
        output_dir = export_paths.batch_output_dir(source_folder_path, self.output_type, self.output_path)
        os.makedirs(output_dir, exist_ok=True)
        return output_dir


class PartialWriteError(Exception):
    """Some, but not all, required artifacts of one task were written."""


def trans_batch_progress(done: int, total: int, name: str) -> str:
    """Localized progress text; the UI never parses this string."""
    return trans.t("batch_progress_task").format(i=done, n=total, name=name) if name else ""


def _count_task_states(tasks, total: int) -> dict:
    """Success/partial/failed/cancelled/not-started counts for one batch."""
    counts = {"success": 0, "partial": 0, "failed": 0, "cancelled": 0, "not_started": 0}
    for task in tasks:
        status = task.get("status", "failed")
        if status in counts:
            counts[status] += 1
    if (accounted := sum(counts.values())) < total:
        counts["not_started"] += total - accounted
    return counts
