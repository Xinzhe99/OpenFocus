"""Non-blocking FIFO background render queue for OpenFocus."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import time
from typing import Any, Optional
import uuid


from core.algorithms import ALIGN_CROP_ALIGNMENT, CROP_ONLY_ALIGNMENT, STACK_CROP_ALIGNMENTS, get_fusion, get_registration
from locales import trans
from utils.logging_setup import get_logger

logger = get_logger(__name__)

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
FINISHED_STATUSES = (STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELLED)
_SHORT_PARAM_NAMES = {
    "radius": "r", "smoothing": "s", "feather": "f",
    "kernel_size": "k", "levels": "L", "mode": "mode", "reference": "ref",
    "edge_detail": "edges",
}


def format_queue_job_label(
    method: str, method_params: Optional[dict] = None, *,
    align_method: str = "none", frame_count: Optional[int] = None, options: Optional[dict] = None,
) -> str:
    """Build a concise human-readable label for a queued OpenFocus job."""
    stack_crop = align_method in STACK_CROP_ALIGNMENTS
    if align_method == CROP_ONLY_ALIGNMENT:
        base = trans.t("action_center_crop_stack")
    elif align_method == ALIGN_CROP_ALIGNMENT:
        base = trans.t("action_align_crop_stack")
    elif method == "none":
        base = trans.t("radio_no_fusion")
    else:
        try:
            base = trans.t(get_fusion(method).label_key)
        except Exception:
            base = str(method)
    params, parts = method_params or {}, []
    if method != "none" and not stack_crop:
        try:
            ordered = [p.key for p in get_fusion(method).parameters]
        except Exception:
            ordered = list(params.keys())
        keys = [*[k for k in ordered if k in params], *[k for k in params if k not in ordered]]
        parts = [f"{_SHORT_PARAM_NAMES.get(k, k)}={f'{v:g}' if isinstance(v, float) else v}"
                 for k in keys if (v := params[k]) is not None and not (k == "edge_detail" and v)]
    title = f"{base} ({', '.join(parts)})" if parts else base
    suffixes = []
    if frame_count is not None and frame_count > 0:
        suffixes.append(trans.t("render_queue_frames_count").format(count=int(frame_count)))
    if options and options.get("preview"):
        suffixes.append(trans.t("render_queue_preview_tag"))
    if method == "none" and align_method and align_method != "none" and not stack_crop:
        try:
            align_name = trans.t(get_registration(align_method).label_key)
        except Exception:
            align_name = str(align_method)
        suffixes.insert(0, align_name)
    return f"{title} · {' · '.join(suffixes)}" if suffixes else title


@dataclass(frozen=True, slots=True)
class QueuedROISnapshot:
    frames: tuple
    defect_repair: Any = None
    registration_dispatch: tuple = ()


@dataclass
class RenderQueueItem:
    """Immutable-input snapshot plus mutable execution state for one queued job."""

    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    label: str = ""
    method: str = "openfocus_b"
    align_method: str = "ecc"
    method_params: dict = field(default_factory=dict)
    align_params: dict = field(default_factory=dict)
    frame_indices: Optional[tuple[int, ...]] = None
    options: dict = field(default_factory=dict)
    status: str = STATUS_QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    elapsed_seconds: float = 0.0
    result_name: str = ""
    error_message: str = ""
    result_output_id: str = ""
    progress: int = 0
    progress_text: str = ""
    frame_count: int = 0
    source_content_revision: Optional[int] = None
    source_frame_ids: tuple[int, ...] = ()
    source_reference: Any = None
    resolved_source: Any = None
    roi_snapshot: QueuedROISnapshot | None = None
    source_issue: tuple[str, str] | None = None
    restored: bool = False
    checking_source: bool = False
    session_only: bool = False
    incompatible_record: dict | None = None
    result_output_ids: list[str] = field(default_factory=list)

    def snapshot_copy(self) -> "RenderQueueItem":
        """Normalize mutable fields so later UI edits cannot mutate this job."""
        indices = tuple(int(i) for i in self.frame_indices) if self.frame_indices is not None else None
        frame_count = self.frame_count or (len(indices) if indices is not None else 0)
        method_params = deepcopy(dict(self.method_params or {}))
        align_params = deepcopy(dict(self.align_params or {}))
        options = deepcopy(dict(self.options or {}))
        label = self.label or format_queue_job_label(
            self.method, method_params, align_method=self.align_method,
            frame_count=frame_count or None, options=options)
        return RenderQueueItem(
            job_id=self.job_id or uuid.uuid4().hex[:12], label=label, method=self.method,
            align_method=self.align_method, method_params=method_params, align_params=align_params,
            frame_indices=indices, options=options, status=STATUS_QUEUED,
            created_at=self.created_at or time.time(), frame_count=frame_count,
            source_content_revision=self.source_content_revision,
            source_frame_ids=tuple(self.source_frame_ids), source_reference=self.source_reference,
            session_only=self.session_only, roi_snapshot=self.roi_snapshot)
