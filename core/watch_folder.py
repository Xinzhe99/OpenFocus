"""Non-blocking Watch Folder / Folder Monitor engine for OpenFocus.

Continuously watches an input directory (hybrid ``QFileSystemWatcher`` +
``QTimer`` polling for reliability across local, USB, and network volumes),
enforces a write-stabilization settle delay so tethered camera transfers never
trigger partial stacks, deduplicates completed stacks via an in-memory and
optional persisted JSON ledger, and renders complete stacks sequentially in a
background worker thread.
"""
from __future__ import annotations

from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field, replace
import hashlib
import json
import os
import stat
import tempfile
import time
from types import MappingProxyType
from typing import AbstractSet, Callable, Mapping, Optional, Sequence

from PyQt6.QtCore import QFileSystemWatcher, QObject, QThread, QTimer, pyqtSignal, pyqtSlot

from constants import AI_BATCH_SIZE, REG_DOWNSCALE_WIDTH, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from core.algorithms import FUSION_DEFAULT, alignment_steps, get_fusion, get_registration
from core.capture_review import CaptureFile, CaptureGroup, CaptureMonitor, compile_step_pattern
from core.filename_template import apply_output_naming, build_template_context
from core.image_loader import ImageStackLoader
from utils.export_paths import create_stack_directory, derived_aligned_source, frame_export_name, publish_unique
from utils.logging_setup import get_logger
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH
from utils.platform_utils import configure_native_worker_stack
from utils.settings_store import watch_folder_pair
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

_TEMP_SUFFIXES = frozenset({
    ".tmp", ".temp", ".part", ".partial", ".crdownload", ".download", ".bak",
})


@dataclass(frozen=True)
class WatchFolderConfig:
    """Configuration snapshot for a FolderMonitorEngine session."""

    watch_dir: str
    output_dir: str
    fusion_method: str = FUSION_DEFAULT
    alignment_method: str = "none"
    output_format: str = "png"
    settle_seconds: float = 2.0
    poll_interval_ms: int = 1000
    min_frames: int = 2
    filename_template: str = ""
    output_name_prefix: str = ""
    play_sound: bool = False
    ledger_path: Optional[str] = None
    thread_count: int = 0
    resource_preference: str = "balanced"
    use_gpu: bool = True
    capture_step_pattern: str = ""
    fusion_parameters: Mapping[str, object] = field(default_factory=dict)
    registration_parameters: Mapping[str, object] = field(default_factory=dict)
    reg_downscale_width: Optional[int] = REG_DOWNSCALE_WIDTH
    base_frame: str = "none"
    sort_mode: str = "asc"
    exposure_match: bool = True
    exposure_match_rgb: bool = False
    tile_enabled: bool = True
    tile_block_size: int = TILE_BLOCK_SIZE
    tile_overlap: int = TILE_OVERLAP
    tile_threshold: int = TILE_THRESHOLD
    ai_batch_size: int = AI_BATCH_SIZE
    sharpen_output: bool = False
    sharpen_strength: int = DEFAULT_SHARPEN_STRENGTH
    defect_mask_path: str = ""
    sensor_denoise: bool = False
    auto_defect_repair: bool = False
    exposure_reference_index: Optional[int] = None
    expected_frames: int = 0


@dataclass(frozen=True)
class StackCandidate:
    """A stabilized stack ready for background rendering."""

    stack_id: str
    name: str
    source_dir: str
    file_paths: tuple[str, ...]
    signature: str
    is_root_batch: bool = False


@dataclass(frozen=True)
class _PartialRender:
    path: str
    skipped: int
    readable_signature: str = ""


@dataclass(eq=False)
class _WatchJob:
    candidate: StackCandidate
    config: WatchFolderConfig
    folder_pair: str
    root_batch_index: int = 0
    partial_path: str = ""
    partial_signature: str = ""


_RenderProduct = str | tuple[str, int] | _PartialRender
_RenderStack = Callable[[StackCandidate, WatchFolderConfig, Callable[[], bool]], _RenderProduct]


def _is_ignored_filename(name: str) -> bool:
    if not name or name.startswith(".") or name.startswith("~"):
        return True
    lower = name.lower()
    _, ext = os.path.splitext(lower)
    if ext in _TEMP_SUFFIXES:
        return True
    if derived_aligned_source(name):
        return True
    return False


def _supported_extensions() -> frozenset[str]:
    return frozenset(ext.lower() for ext in ImageStackLoader.SUPPORTED_FORMATS)


def _list_stack_files(
    directory: str,
    *,
    excluded_paths: AbstractSet[str] = frozenset(),
    retained_paths: frozenset[str] = frozenset(),
    ignore_hidden: bool = False,
) -> tuple[list[CaptureFile], bool, list[CaptureFile], list[CaptureFile]]:
    """Return incoming and claimed entries, plus the names of unfinished files.

    If any candidate file is zero-byte or temporarily unreadable (locked while
    being written), ``writing`` is set to ``True`` so the caller waits for
    stabilization before accepting the folder.
    """
    exts = _supported_extensions()
    entries: list[CaptureFile] = []
    retained: list[CaptureFile] = []
    pending: list[CaptureFile] = []
    writing = False
    try:
        names = os.listdir(directory)
    except OSError:
        return entries, True, retained, pending

    for name in sorted(names, key=natural_sort_key):
        if name.startswith(".") or name.startswith("~"):
            continue
        full = os.path.join(directory, name)
        if not os.path.isfile(full):
            continue
        _, ext = os.path.splitext(name)
        if ext.lower() in _TEMP_SUFFIXES:
            # Active temporary transfer file in directory: hold off stabilization.
            writing = True
            continue
        if ext.lower() not in exts or derived_aligned_source(name):
            continue
        norm_full = os.path.normcase(os.path.realpath(full))
        excluded = norm_full in excluded_paths
        if excluded and norm_full not in retained_paths:
            continue
        try:
            st = os.stat(full)
        except OSError:
            if not excluded:
                writing = True
                pending.append((name, full, 0, 0))
            continue
        if (ignore_hidden and not excluded
                and getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_HIDDEN):
            continue
        entry = (name, full, int(st.st_size), int(st.st_mtime_ns))
        if excluded:
            retained.append(entry)
        elif st.st_size <= 0:
            writing = True
            pending.append(entry)
        else:
            entries.append(entry)

    return entries, writing, retained, pending


def _capture_files(entries: list[CaptureFile], pending: list[CaptureFile]) -> list[CaptureFile]:
    return sorted(entries + pending, key=lambda item: natural_sort_key(item[0])) if pending else entries


def _snapshot_digest(entries: Sequence[tuple[str, str, int, int]]) -> str:
    digest = hashlib.sha256()
    for name, _full, size, mtime_ns in entries:
        digest.update(f"{name}|{size}|{mtime_ns}\n".encode("utf-8", errors="replace"))
    return digest.hexdigest()


def _publish_aligned_stack(output_dir, stem, extension, frames, filenames, loader, should_cancel):
    from core.source_frames import resolve_frame
    from utils.image_utils import get_imwrite_params, imwrite_auto

    params = get_imwrite_params(f'.{extension}')
    linear_meta = loader.linear_dng_metadata if extension == 'dng' else None
    linear_px = loader.px_size_um if linear_meta is not None else None
    exifs = loader.source_exifs
    profiles = loader.source_icc_profiles
    directory = create_stack_directory(output_dir, f'{stem}_aligned')
    written = []
    try:
        for index, frame in enumerate(frames):
            if should_cancel():
                raise InterruptedError('Export cancelled')
            filename = frame_export_name(filenames[index], index, extension)
            exif = exifs[index] if index < len(exifs) else b''
            icc = profiles[index] if extension != 'dng' and index < len(profiles) else b''
            written.append(publish_unique(
                os.path.join(directory, filename),
                lambda staging: imwrite_auto(staging, resolve_frame(frame), params,
                                            exif=exif, icc_profile=icc,
                                            linear_dng_metadata=linear_meta,
                                            linear_dng_px_size_um=linear_px),
                should_cancel=should_cancel,
            ))
    finally:
        if len(written) != len(frames):
            for path in written:
                with suppress(FileNotFoundError):
                    os.unlink(path)
            with suppress(FileNotFoundError):
                os.rmdir(directory)
    return directory, len(written)


def _readable_frame_signature(images, filenames, loader) -> str:
    """Hash the exact readable frames loaded so partial retries only reuse identical inputs."""
    paths = getattr(loader, "image_paths", None) or ()
    digest = hashlib.sha256()
    for index, frame in enumerate(images):
        path = getattr(frame, "path", None) or (paths[index] if index < len(paths) else "")
        page = getattr(frame, "page", 0)
        name = filenames[index] if index < len(filenames) else ""
        fingerprint = getattr(frame, "fingerprint", None)
        if not fingerprint and path:
            try:
                st = os.stat(path)
                fingerprint = (st.st_size, st.st_mtime_ns)
            except OSError:
                fingerprint = (-1, -1)
        norm_path = os.path.normcase(os.path.abspath(path)) if path else ""
        digest.update(f"{norm_path}|{page}|{name}|{fingerprint}\n".encode("utf-8"))
    return digest.hexdigest()


def _default_render_stack(
    candidate: StackCandidate,
    config: WatchFolderConfig,
    should_cancel: Callable[[], bool],
    *,
    partial_path: str = "",
    partial_signature: str = "",
) -> _RenderProduct:
    """Run a detected stack through the standard OpenFocus alignment + fusion pipeline."""
    from core.frame_storage import scratch_directory
    from core.multi_focus_fusion import MultiFocusFusion
    from core.registration import ImageRegistration, RegistrationCancelled
    from core.source_frames import process_frame, resolve_frame
    from core.storage_preflight import defers_warps
    from core.workers import _ordered_openfocus_registration, _registration_process
    from utils.image_utils import get_imwrite_params, imwrite_auto, prepare_fusion_input, quantize_fuse_output
    from utils.sensor_cleanup import (cleanup_sensor_image, load_sensor_defect_mask,
                                      repair_persistent_defects, require_sensor_cleanup_stack,
                                      validate_sensor_source_orientation)

    if should_cancel():
        raise RegistrationCancelled()

    os.makedirs(config.output_dir, exist_ok=True)
    loader = ImageStackLoader()
    loader.should_cancel = should_cancel

    ext = (config.output_format or "png").lstrip(".").lower()
    with scratch_directory(separate=True):
        if ext == "dng":
            ok, message, images, filenames = loader.load_linear_raw_stack(
                list(candidate.file_paths),
                thread_count=config.thread_count,
                resource_preference=config.resource_preference,
            )
        else:
            ok, message, images, filenames = loader.load_from_filepaths(
                list(candidate.file_paths),
                thread_count=config.thread_count,
                resource_preference=config.resource_preference,
            )
        if should_cancel():
            raise RegistrationCancelled()
        if not ok or not images:
            if loader.last_load_outcome == "no_images_loaded":
                from locales import trans

                message = trans.t("msg_load_stack_failed_text")
            raise ValueError(message or f"Failed to load stack: {candidate.name}")
        need_fusion = bool(config.fusion_method and config.fusion_method != "none")
        if loader.failed_count:
            if not need_fusion:
                raise ValueError(message)
            if config.exposure_match and config.exposure_reference_index is not None:
                from locales import trans

                raise ValueError(trans.t("watch_folder_exposure_reference_incomplete"))
        if ext == "dng" and getattr(loader, "linear_dng_metadata", None) is None:
            raise ValueError(message or f"Linear DNG export requires matching camera RAW frames ({candidate.name})")
        if len(images) < 2 and need_fusion:
            raise ValueError(f"Fusion requires at least 2 frames ({candidate.name})")
        readable_sig = _readable_frame_signature(images, filenames, loader) if loader.failed_count else ""
        if (loader.failed_count and partial_path and partial_signature
                and readable_sig == partial_signature and os.path.isfile(partial_path)):
            return _PartialRender(partial_path, loader.failed_count, readable_sig)

        if config.defect_mask_path:
            validate_sensor_source_orientation(candidate.file_paths, cancel_callback=should_cancel)
        if config.auto_defect_repair:
            images = repair_persistent_defects(images, should_cancel)

        processed = list(images)
        if config.defect_mask_path or config.sensor_denoise:
            require_sensor_cleanup_stack(processed, config.defect_mask_path, config.sensor_denoise,
                                         disk_backed=True)
            mask = (load_sensor_defect_mask(config.defect_mask_path, cancel_callback=should_cancel)
                    if config.defect_mask_path else None)

            def cleanup(image):
                return cleanup_sensor_image(image, defect_mask_path=mask,
                                            sensor_denoise=config.sensor_denoise,
                                            cancel_callback=should_cancel)

            processed = [process_frame(frame, cleanup, should_cancel=should_cancel)
                         for frame in processed]

        steps = alignment_steps(config.alignment_method)
        if steps:
            reverse_registration = _ordered_openfocus_registration(
                steps, config.fusion_method, config.sort_mode)
            reg = ImageRegistration(
                method=config.alignment_method,
                parameters=config.registration_parameters,
                downscale_width=config.reg_downscale_width,
                brightness_reference="last" if config.exposure_match else "first",
                accelerate_ecc=config.use_gpu,
                defer_warps=defers_warps(steps, False, need_fusion, config.fusion_method),
                recover_ecc=need_fusion and "ecc" in steps,
            )
            if reverse_registration:
                processed.reverse()
            processed = _registration_process(
                reg, processed, reverse_registration, thread_count=config.thread_count,
                resource_preference=config.resource_preference, should_cancel=should_cancel,
            )
            if reverse_registration:
                processed = list(reversed(processed))

        if should_cancel():
            raise RegistrationCancelled()

        if need_fusion:
            fusion = MultiFocusFusion(
                algorithm=config.fusion_method,
                use_gpu=config.use_gpu,
                resource_preference=config.resource_preference,
                fusion_parameters=config.fusion_parameters,
                base_frame=config.base_frame,
                sort_mode=config.sort_mode,
                exposure_match=config.exposure_match,
                exposure_reference_index=config.exposure_reference_index,
                exposure_match_rgb=config.exposure_match_rgb,
                tile_enabled=config.tile_enabled,
                tile_block_size=config.tile_block_size,
                tile_overlap=config.tile_overlap,
                tile_threshold=config.tile_threshold,
                ai_batch_size=config.ai_batch_size,
            )
            fusion_input, is_16bit = prepare_fusion_input(processed, should_cancel)
            fused = fusion.fuse(
                fusion_input,
                thread_count=config.thread_count,
                should_cancel=should_cancel,
            )
            if config.sharpen_output:
                from utils.output_sharpen import sharpen_output
                fused = sharpen_output(fused, should_cancel, strength=config.sharpen_strength,
                                       thread_count=config.thread_count)
            result_img = resolve_frame(quantize_fuse_output(fused, is_16bit))

        if should_cancel():
            raise RegistrationCancelled()

        h, w = (result_img if need_fusion else processed[0]).shape[:2]
        method_tag = (
            "None"
            if not config.fusion_method or config.fusion_method == "none"
            else get_fusion(config.fusion_method).file_tag
        )
        align_tag = (
            "NoAlign"
            if not config.alignment_method or config.alignment_method == "none"
            else get_registration(config.alignment_method).file_tag
        )
        ctx = build_template_context(
            filenames=filenames or [os.path.basename(p) for p in candidate.file_paths],
            folder_path=candidate.name,
            method=method_tag,
            align=align_tag,
            frame_count=len(processed),
            width=w,
            height=h,
        )
        stem = apply_output_naming(
            candidate.name,
            template=config.filename_template,
            prefix=config.output_name_prefix,
            context=ctx,
        )
        if not need_fusion:
            return _publish_aligned_stack(config.output_dir, stem, ext, processed, filenames,
                                          loader, should_cancel)

        target = os.path.join(config.output_dir, f"{stem}.{ext}")
        exif = getattr(loader, "source_exif", b"") or b""
        icc = b"" if ext == "dng" else (getattr(loader, "source_icc_profile", b"") or b"")
        linear_meta = getattr(loader, "linear_dng_metadata", None) if ext == "dng" else None
        linear_px = getattr(loader, "px_size_um", None) if ext == "dng" else None
        params = get_imwrite_params(f".{ext}")
        written_path = publish_unique(
            target,
            lambda staging: imwrite_auto(
                staging,
                result_img,
                params,
                exif=exif,
                icc_profile=icc,
                linear_dng_metadata=linear_meta,
                linear_dng_px_size_um=linear_px,
            ),
            should_cancel=should_cancel,
        )
    return (
        _PartialRender(written_path, loader.failed_count, readable_sig)
        if loader.failed_count
        else written_path
    )


class _WatchRenderWorker(QThread):
    """Background worker executing one watched stack render."""

    def __init__(
        self,
        job: _WatchJob,
        render_fn: _RenderStack,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.job = job
        self._render_fn = render_fn
        self._cancelled = False
        self.product: _RenderProduct | None = None
        self.elapsed = 0.0
        self.error = ""

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        from core.registration import RegistrationCancelled

        started = time.monotonic()
        try:
            args = (self.job.candidate, self.job.config, lambda: self._cancelled)
            if self._render_fn is _default_render_stack and self.job.partial_path:
                self.product = _default_render_stack(
                    *args,
                    partial_path=self.job.partial_path,
                    partial_signature=self.job.partial_signature,
                )
            else:
                self.product = self._render_fn(*args)
        except (RegistrationCancelled, InterruptedError):
            self.error = "CANCELLED"
        except Exception as exc:  # noqa: BLE001
            self.error = "CANCELLED" if self._cancelled else str(exc) or type(exc).__name__
        finally:
            self.elapsed = time.monotonic() - started


class FolderMonitorEngine(QObject):
    """Watches a folder for completed focus stacks and renders them automatically."""

    started = pyqtSignal(str)
    stopped = pyqtSignal()
    paused_changed = pyqtSignal(bool)
    stack_detected = pyqtSignal(str, int)
    stack_completed = pyqtSignal(str, str, float, int)
    stack_failed = pyqtSignal(str, str, object)
    stack_partial = pyqtSignal(object, str, float, int)
    stack_retry_resolved = pyqtSignal(str)
    retry_changed = pyqtSignal()
    log_message = pyqtSignal(str, str)
    status_changed = pyqtSignal(str)
    waiting_frames_changed = pyqtSignal(int)

    def __init__(
        self,
        parent: Optional[QObject] = None,
        *,
        render_fn: Optional[_RenderStack] = None,
        clock: Callable[[], float] = time.monotonic,
        can_start_job: Optional[Callable[[], bool]] = None,
    ) -> None:
        super().__init__(parent)
        self._render_fn = render_fn or _default_render_stack
        self._clock = clock
        self._can_start_job = can_start_job
        self._config: Optional[WatchFolderConfig] = None
        self._folder_pair = ""
        self._running = False
        self._paused = False
        self._status = "idle"
        self._waiting_frames = 0
        self._processed_count = 0

        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(self._on_fs_event)
        self._watcher.fileChanged.connect(self._on_fs_event)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_poll_tick)

        # stack_id -> (signature, first_stable_monotonic)
        self._pending_stability: dict[str, tuple[str, float]] = {}
        # Dedup ledgers
        self._processed_stacks: dict[str, str] = {}
        self._processed_root_files: set[str] = set()
        self._ledger_key: tuple[Optional[str], str] | None = None
        self._session_ready = False
        self._ledger_data: dict = {}
        self._ledger_scope: dict = {}
        self._claimed_root_files: set[str] = set()
        self._in_flight_ids: set[str] = set()
        self._queue: deque[_WatchJob] = deque()
        self._retry_jobs_by_pair: dict[str, dict[str, _WatchJob]] = {}
        self._retry_jobs: dict[str, _WatchJob] = {}
        self._retry_requests: set[_WatchJob] = set()
        self._active_worker: Optional[_WatchRenderWorker] = None
        self._retiring_workers: set[_WatchRenderWorker] = set()
        self._root_batch_index = 0
        self._capture = CaptureMonitor(self)
        self._capture_root_paths: frozenset[str] = frozenset()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def status(self) -> str:
        return self._status

    @property
    def waiting_frames(self) -> int:
        """Stable frame count of the closest underfilled incoming stack, or zero."""
        return self._waiting_frames

    @property
    def processed_count(self) -> int:
        return self._processed_count

    @property
    def queue_size(self) -> int:
        return len(self._queue)

    @property
    def config(self) -> Optional[WatchFolderConfig]:
        return self._config

    @property
    def capture_review(self) -> CaptureMonitor:
        return self._capture

    @property
    def has_running_workers(self) -> bool:
        return (self._capture.busy or self._active_worker is not None
                or bool(self._retiring_workers))

    def _set_status(self, state: str) -> None:
        if state != self._status:
            self._status = state
            self.status_changed.emit(state)

    def _set_waiting_frames(self, count: int) -> None:
        if count != self._waiting_frames:
            self._waiting_frames = count
            self.waiting_frames_changed.emit(count)

    def _load_session(self) -> None:
        config = self._config
        ledger_path = config.ledger_path
        key = (ledger_path, self._folder_pair)
        if ledger_path or self._ledger_key != key:
            self._load_ledger(ledger_path)
        self._ledger_key = key
        self._session_ready = True
        for job in self._retry_jobs.values():
            if job.candidate.is_root_batch:
                self._root_batch_index = max(self._root_batch_index, job.root_batch_index)
                self._claimed_root_files.update(self._root_paths(job.candidate))

    def _load_ledger(self, ledger_path: Optional[str]) -> None:
        self._processed_stacks.clear()
        self._processed_root_files.clear()
        self._root_batch_index = 0
        self._ledger_data = {"folder_pair": self._folder_pair}
        self._ledger_scope = self._ledger_data
        if not ledger_path or not os.path.isfile(ledger_path):
            return
        try:
            with open(ledger_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if not isinstance(payload, dict):
                return
            # The first pair to open an existing unscoped ledger adopts it.
            legacy = "folder_pair" not in payload
            if payload.setdefault("folder_pair", self._folder_pair) == self._folder_pair:
                scope = payload
            else:
                scope = payload.setdefault("folder_pairs", {}).setdefault(self._folder_pair, {})
            stacks = scope.get("stacks")
            if isinstance(stacks, dict):
                self._processed_stacks.update({str(k): str(v) for k, v in stacks.items()})
            root_files = scope.get("root_files")
            if isinstance(root_files, list):
                self._processed_root_files.update(str(p) for p in root_files)
            self._root_batch_index = int(scope.get("root_batch_index", 0) or 0)
            self._ledger_data = payload
            self._ledger_scope = scope
            if legacy:
                self._save_ledger(ledger_path)
        except Exception:
            logger.warning("Could not load watch-folder ledger %s", ledger_path, exc_info=True)

    def _save_ledger(self, ledger_path: Optional[str]) -> None:
        if not ledger_path:
            return
        ledger_dir = os.path.dirname(os.path.abspath(ledger_path))
        try:
            os.makedirs(ledger_dir, exist_ok=True)
            self._ledger_scope.update(
                stacks=self._processed_stacks,
                root_files=sorted(self._processed_root_files),
                root_batch_index=self._root_batch_index,
            )
            fd, tmp_path = tempfile.mkstemp(prefix=".openfocus-ledger-", suffix=".tmp", dir=ledger_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self._ledger_data, fh, indent=2, sort_keys=True)
                os.replace(tmp_path, ledger_path)
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
        except Exception:
            logger.warning("Could not persist watch-folder ledger", exc_info=True)

    def _reset_watcher(self) -> None:
        dirs = self._watcher.directories()
        if dirs:
            self._watcher.removePaths(dirs)
        files = self._watcher.files()
        if files:
            self._watcher.removePaths(files)

    def _sync_watcher_dirs(self, subdirs: Sequence[str]) -> None:
        cfg = self._config
        if cfg is None or not self._running:
            return
        wanted = {os.path.normpath(cfg.watch_dir)}
        for path in subdirs:
            wanted.add(os.path.normpath(path))
        current = {os.path.normpath(p) for p in self._watcher.directories()}
        to_remove = sorted(current - wanted)
        if to_remove:
            self._watcher.removePaths(to_remove)
        to_add = [p for p in sorted(wanted - current) if os.path.isdir(p)]
        if to_add:
            self._watcher.addPaths(to_add)

    def start(self, config: WatchFolderConfig) -> None:
        """Start monitoring ``config.watch_dir``."""
        watch_dir = os.path.abspath(config.watch_dir or "")
        output_dir = os.path.abspath(config.output_dir or "")
        if not watch_dir or not os.path.isdir(watch_dir):
            raise ValueError(f"Watch folder does not exist: {config.watch_dir}")
        if not output_dir:
            raise ValueError("Output folder must be specified")
        step_pattern = compile_step_pattern(config.capture_step_pattern)
        os.makedirs(output_dir, exist_ok=True)

        if self._running:
            self.stop()

        self._config = replace(
            config,
            watch_dir=watch_dir,
            output_dir=output_dir,
            settle_seconds=max(0.0, float(config.settle_seconds)),
            poll_interval_ms=max(100, int(config.poll_interval_ms)),
            min_frames=max(1, int(config.min_frames)),
            expected_frames=max(0, int(config.expected_frames)),
            filename_template=config.filename_template or "",
            output_name_prefix=config.output_name_prefix or "",
            play_sound=bool(config.play_sound),
            thread_count=int(config.thread_count),
            use_gpu=bool(config.use_gpu),
            fusion_parameters=MappingProxyType(dict(config.fusion_parameters)),
            registration_parameters=MappingProxyType(dict(config.registration_parameters)),
        )
        self._folder_pair = watch_folder_pair(os.path.realpath(watch_dir), os.path.realpath(output_dir))
        self._retry_jobs = self._retry_jobs_by_pair.setdefault(self._folder_pair, {})
        self._session_ready = False
        self._pending_stability.clear()
        self._in_flight_ids.clear()
        self._claimed_root_files.clear()
        self._queue.clear()
        self._processed_count = 0
        self._capture.reset(step_pattern)
        self._capture_root_paths = frozenset()
        # A retiring worker still owns the loaded ledger until its outcome is handled.
        if not self._retiring_workers:
            self._load_session()

        self._running = True
        self._paused = False
        self._reset_watcher()
        self._watcher.addPath(watch_dir)
        self._timer.start(self._config.poll_interval_ms)

        self._set_status("watching")
        self.started.emit(watch_dir)
        self.log_message.emit("info", f"Monitoring started: {watch_dir}")
        # Perform an initial scan immediately to baseline existing entries.
        self.scan_once()

    def pause(self) -> None:
        if not self._running or self._paused:
            return
        self._paused = True
        self._capture.pause()
        self._set_status("paused")
        self._set_waiting_frames(0)
        self.paused_changed.emit(True)
        self.log_message.emit("warning", "Monitoring paused")

    def resume(self) -> None:
        if not self._running or not self._paused:
            return
        self._paused = False
        self._capture.resume()
        self._set_status("processing" if self._active_worker is not None else "watching")
        self.paused_changed.emit(False)
        self.log_message.emit("info", "Monitoring resumed")
        self.scan_once()
        self._drain_queue()

    def stop(self) -> None:
        if not self._running and self._active_worker is None:
            return
        self._running = False
        self._paused = False
        self._timer.stop()
        self._reset_watcher()
        self._pending_stability.clear()
        self._queue.clear()
        self._retry_requests.clear()
        self._in_flight_ids.clear()
        self._claimed_root_files.clear()
        self._capture.reset()
        self._capture_root_paths = frozenset()

        worker = self._active_worker
        self._active_worker = None
        if worker is not None:
            worker.cancel()
            self._retiring_workers.add(worker)

        self._set_status("idle")
        self._set_waiting_frames(0)
        self.stopped.emit()
        self.log_message.emit("info", "Monitoring stopped")

    def shutdown(self, timeout_ms: int = 3000) -> None:
        """Stop monitoring and wait briefly for any active worker before exit."""
        self.stop()
        self._capture.wait(timeout_ms)
        for worker in tuple(self._retiring_workers):
            if not worker.isRunning() or worker.wait(timeout_ms):
                self._finish_worker(worker)

    def has_retry_job(self, job: _WatchJob) -> bool:
        return self._retry_jobs_by_pair.get(job.folder_pair, {}).get(job.candidate.stack_id) is job

    def can_retry(self, job: _WatchJob) -> bool:
        return (self._running and not self._retiring_workers and job.folder_pair == self._folder_pair
                and self.has_retry_job(job) and job not in self._retry_requests
                and job.candidate.stack_id not in self._in_flight_ids)

    def retry(self, job: _WatchJob) -> bool:
        """Request one retry of the original job after its inputs settle."""
        if not self.can_retry(job):
            return False
        self._retry_requests.add(job)
        self.retry_changed.emit()
        self.scan_once()
        return True

    @staticmethod
    def _root_paths(candidate: StackCandidate) -> frozenset[str]:
        return frozenset(os.path.normcase(os.path.realpath(path)) for path in candidate.file_paths)


    def _on_fs_event(self, _path: str) -> None:
        if self._running and not self._paused:
            self.scan_once()

    def _on_poll_tick(self) -> None:
        if self._running and not self._paused:
            self.scan_once()

    def scan_once(self, now: Optional[float] = None) -> list[StackCandidate]:
        """Scan the watch directory once and enqueue newly stabilized stacks.

        Accepts an explicit monotonic timestamp *now* for deterministic testing.
        """
        cfg = self._config
        if cfg is None or not self._running or self._paused or self._retiring_workers:
            return []
        if not os.path.isdir(cfg.watch_dir):
            self._capture.update([], self._clock(), 0.0)
            self._set_waiting_frames(0)
            return []

        clock = self._clock() if now is None else float(now)
        output_real = os.path.normcase(os.path.realpath(cfg.output_dir))
        expect_frames = cfg.expected_frames > 0
        admission_frames = max(cfg.min_frames, cfg.expected_frames)
        observed_frames = 1 if expect_frames else cfg.min_frames
        waiting_frames = 0

        active_ids: set[str] = set()
        subdirs_to_watch: list[str] = []
        enqueued: list[StackCandidate] = []
        capture_groups: list[CaptureGroup] = []

        try:
            root_names = sorted(os.listdir(cfg.watch_dir), key=natural_sort_key)
        except OSError:
            self._capture.update([], clock, 0.0)
            self._set_waiting_frames(0)
            return []

        # 1. Inspect child subdirectories as individual stacks.
        for name in root_names:
            if name.startswith(".") or name.startswith("~"):
                continue
            sub_path = os.path.join(cfg.watch_dir, name)
            if not os.path.isdir(sub_path):
                continue
            sub_real = os.path.normcase(os.path.realpath(sub_path))
            if sub_real == output_real or output_real.startswith(sub_real + os.sep):
                continue
            subdirs_to_watch.append(sub_path)
            stack_id = f"dir:{name}"
            retry_job = self._retry_jobs.get(stack_id)
            source_config = retry_job.config if retry_job is not None else cfg
            entries, writing, _, pending = _list_stack_files(
                sub_path, ignore_hidden=source_config.expected_frames > 0,
            )
            sig = _snapshot_digest(entries) if entries else ""
            already_submitted = self._processed_stacks.get(stack_id) == sig
            if (entries or pending) and (pending or not already_submitted or self._capture.tracks(stack_id)):
                capture_groups.append(CaptureGroup(stack_id, name, _capture_files(entries, pending),
                                                   already_submitted and not pending))
            if retry_job is not None:
                if retry_job in self._retry_requests and len(entries) >= cfg.min_frames:
                    active_ids.add(stack_id)
                    self._scan_retry(retry_job, entries, writing, clock, enqueued)
                continue
            count = len(entries)
            if count < observed_frames:
                self._pending_stability.pop(stack_id, None)
                continue
            active_ids.add(stack_id)
            if already_submitted or stack_id in self._in_flight_ids:
                self._pending_stability.pop(stack_id, None)
                continue
            if not self._is_admission_stable(stack_id, sig, writing, clock):
                continue
            if count < admission_frames:
                waiting_frames = max(waiting_frames, count)
                continue
            candidate = StackCandidate(
                stack_id=stack_id,
                name=name,
                source_dir=sub_path,
                file_paths=tuple(item[1] for item in entries),
                signature=sig,
                is_root_batch=False,
            )
            self._enqueue_candidate(candidate)
            enqueued.append(candidate)

        # 2. Inspect loose incoming images directly inside watch_dir.
        root_retries = [job for job in self._retry_requests if job.candidate.is_root_batch]
        retained_paths = self._capture_root_paths.union(
            *(self._root_paths(job.candidate) for job in root_retries)
        ) if root_retries else self._capture_root_paths
        root_entries, root_writing, previous_root, pending_root = _list_stack_files(
            cfg.watch_dir,
            excluded_paths=self._processed_root_files | self._claimed_root_files,
            retained_paths=retained_paths,
            ignore_hidden=expect_frames,
        )
        if root_retries:
            by_name = {os.path.normcase(entry[0]): entry for entry in previous_root}
            for job in sorted(root_retries, key=lambda job: job.root_batch_index):
                candidate = job.candidate
                active_ids.add(candidate.stack_id)
                snapshot = []
                writing = root_writing
                for path in candidate.file_paths:
                    name = os.path.basename(path)
                    entry = by_name.get(os.path.normcase(name))
                    size, modified = entry[2:] if entry else (0, 0)
                    writing |= entry is not None and size == 0
                    snapshot.append((name, path, size, modified))
                self._scan_retry(job, snapshot, writing, clock, enqueued)
            if retained_paths != self._capture_root_paths:
                previous_root = [entry for entry in previous_root
                                 if os.path.normcase(os.path.realpath(entry[1])) in self._capture_root_paths]
        root_id = "root:incoming"
        current_root = _capture_files(root_entries, pending_root)
        capture_index = self._root_batch_index + bool(current_root)
        if current_root or previous_root:
            root_base = os.path.basename(cfg.watch_dir) or "WatchStack"
            batch_name = f"{root_base}_batch_{capture_index:03d}"
            capture_groups.append(CaptureGroup(f"capture:{capture_index}", batch_name,
                                               current_root or previous_root, not current_root))
        root_count = len(root_entries)
        if root_count >= observed_frames:
            active_ids.add(root_id)
            sig = _snapshot_digest(root_entries)
            if self._is_admission_stable(root_id, sig, root_writing, clock):
                if root_count < admission_frames:
                    waiting_frames = max(waiting_frames, root_count)
                else:
                    self._root_batch_index = capture_index
                    candidate = StackCandidate(
                        stack_id=f"root:{sig[:12]}",
                        name=batch_name,
                        source_dir=cfg.watch_dir,
                        file_paths=tuple(item[1] for item in root_entries),
                        signature=sig,
                        is_root_batch=True,
                    )
                    # Record root files as claimed immediately so the next tick
                    # does not double-queue the exact same loose files.
                    self._capture_root_paths = self._root_paths(candidate)
                    self._claimed_root_files.update(self._capture_root_paths)
                    self._pending_stability.pop(root_id, None)
                    self._enqueue_candidate(candidate)
                    enqueued.append(candidate)
        else:
            self._pending_stability.pop(root_id, None)

        # Prune vanished folders from stability map.
        for stale_id in list(self._pending_stability):
            if stale_id not in active_ids:
                self._pending_stability.pop(stale_id, None)

        self._sync_watcher_dirs(subdirs_to_watch)
        # Capture checks settle per file. Whole-stack rendering above retains
        # its normal delay, minimum frame count and temporary-file handling.
        self._capture.update(capture_groups, clock, max(0.25, cfg.settle_seconds))
        if self._queue:
            self._drain_queue()
        self._set_waiting_frames(waiting_frames)
        return enqueued

    def _scan_retry(self, job: _WatchJob, entries: list[CaptureFile], writing: bool,
                    clock: float, enqueued: list[StackCandidate]) -> None:
        stack_id = job.candidate.stack_id
        signature = _snapshot_digest(entries)
        if writing:
            self._pending_stability[stack_id] = (signature, clock)
        elif self._is_stabilized(stack_id, signature, clock, self._config.settle_seconds):
            self._retry_requests.remove(job)
            self._pending_stability.pop(stack_id, None)
            if self._processed_stacks.get(stack_id) == signature:
                self._retry_jobs.pop(stack_id)
                self.stack_retry_resolved.emit(job.candidate.name)
                return
            job.candidate = replace(job.candidate, signature=signature,
                                    file_paths=tuple(entry[1] for entry in entries))
            self._in_flight_ids.add(stack_id)
            self._queue.append(job)
            enqueued.append(job.candidate)

    def _is_admission_stable(self, stack_id: str, signature: str, writing: bool,
                             clock: float) -> bool:
        cfg = self._config
        if not writing:
            return self._is_stabilized(stack_id, signature, clock, cfg.settle_seconds)
        if cfg.expected_frames:
            self._pending_stability.pop(stack_id, None)
        else:
            self._pending_stability[stack_id] = (signature, clock)
        return False

    def _is_stabilized(
        self, stack_id: str, signature: str, now: float, settle_seconds: float
    ) -> bool:
        prev = self._pending_stability.get(stack_id)
        if prev is None or prev[0] != signature:
            self._pending_stability[stack_id] = (signature, now)
            return settle_seconds <= 0.0
        first_seen = prev[1]
        return (now - first_seen) >= settle_seconds

    def _enqueue_candidate(self, candidate: StackCandidate) -> None:
        self._pending_stability.pop(candidate.stack_id, None)
        self._in_flight_ids.add(candidate.stack_id)
        self._queue.append(_WatchJob(candidate, self._config, self._folder_pair,
                                     self._root_batch_index if candidate.is_root_batch else 0))
        self.stack_detected.emit(candidate.name, len(candidate.file_paths))
        self.log_message.emit(
            "info",
            f"Detected stack '{candidate.name}' ({len(candidate.file_paths)} frames)",
        )

    def _drain_queue(self) -> None:
        if (not self._running or self._paused or self._active_worker is not None
                or self._retiring_workers):
            return
        if not self._queue or self._config is None:
            if self._running and not self._paused:
                self._set_status("watching")
            return
        if self._can_start_job is not None and not self._can_start_job():
            return
        job = self._queue.popleft()
        self._set_status("processing")
        worker = _WatchRenderWorker(job, self._render_fn, parent=self)
        worker.finished.connect(self._on_worker_finished)
        self._active_worker = worker
        worker.start()

    def _record_worker_completion(self, worker: _WatchRenderWorker) -> None:
        if worker is not self._active_worker and worker not in self._retiring_workers:
            return
        job = worker.job
        candidate, cfg = job.candidate, job.config
        product = worker.product
        current_run = worker is self._active_worker or self._config is cfg
        if product is None and not current_run and worker.error == "CANCELLED":
            return

        self._in_flight_ids.discard(candidate.stack_id)
        if isinstance(product, _PartialRender):
            job.partial_path = product.path
            job.partial_signature = product.readable_signature
            self._retry_jobs_by_pair[job.folder_pair][candidate.stack_id] = job
            outcome = "partial"
        elif product is not None:
            self._retry_jobs_by_pair[job.folder_pair].pop(candidate.stack_id, None)
            self._processed_stacks[candidate.stack_id] = candidate.signature
            if candidate.is_root_batch:
                paths = self._root_paths(candidate)
                self._claimed_root_files.difference_update(paths)
                self._processed_root_files.update(paths)
            self._save_ledger(self._ledger_key[0])
            outcome = "success"
            if not current_run:
                return
        elif worker.error == "CANCELLED":
            if candidate.is_root_batch and not self.has_retry_job(job):
                self._claimed_root_files.difference_update(self._root_paths(candidate))
            outcome = "cancelled"
        else:
            self._retry_jobs_by_pair[job.folder_pair][candidate.stack_id] = job
            outcome = "failed"

        from utils.feature_telemetry import (
            is_feature_telemetry_enabled,
            profile_stack_inputs,
            record_feature_event,
        )
        elapsed = worker.elapsed
        if is_feature_telemetry_enabled():
            record_feature_event(
                feature="watch_folder",
                outcome="failed" if outcome == "partial" else outcome,
                source="watch",
                fusion_method=cfg.fusion_method,
                align_method=cfg.alignment_method,
                duration_ms=int(round(elapsed * 1000)),
                error_code="decode_failed" if outcome == "partial" else worker.error or None,
                **profile_stack_inputs(paths=candidate.file_paths),
            )
        if isinstance(product, _PartialRender):
            self.stack_partial.emit(job, product.path, elapsed, product.skipped)
            self.log_message.emit("warning", f"Partial '{candidate.name}': {product.skipped} input(s) skipped")
        elif product is not None:
            output_path, file_count = product if isinstance(product, tuple) else (product, 1)
            self._processed_count += 1
            self.stack_completed.emit(candidate.name, output_path, elapsed, file_count)
            self.log_message.emit(
                "success",
                f"Completed '{candidate.name}' -> {output_path} ({file_count} file(s), {elapsed:.1f}s)",
            )
            if self._running and cfg.play_sound:
                from utils.sound_notify import play_completion_sound
                play_completion_sound(True)
        elif outcome == "failed":
            self.stack_failed.emit(candidate.name, worker.error, job)
            self.log_message.emit("error", f"Failed '{candidate.name}': {worker.error}")

    @pyqtSlot()
    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if isinstance(worker, _WatchRenderWorker):
            self._finish_worker(worker)

    def _finish_worker(self, worker: _WatchRenderWorker) -> None:
        if worker is not self._active_worker and worker not in self._retiring_workers:
            return
        self._record_worker_completion(worker)
        reload_ledger = not self._session_ready
        self._retiring_workers.discard(worker)
        if self._active_worker is worker:
            self._active_worker = None
        worker.deleteLater()
        if reload_ledger:
            self._load_session()
        if self._running and not self._paused:
            if reload_ledger:
                self.scan_once()
            self._drain_queue()
        elif not self._running:
            self._set_status("idle")
        self.retry_changed.emit()
