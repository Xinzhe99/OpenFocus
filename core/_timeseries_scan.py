"""Time-series comparison of raw single focus layers against batch-fused results.

Headless engine behind the Time-Series Comparison tool: header-only scanning of
per-timepoint stacks (image subfolders and/or video files) and fused results,
smart name matching, single-layer selection, 1:1 pixel alignment, synchronized
native scale bar / label / badge rendering, and a bounded-memory streaming video
export that processes strictly one timepoint at a time.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import datetime as _dt
from functools import lru_cache
import math
import os
import re
import struct
import threading
from typing import Any, Callable, Iterable, Optional, Sequence

import cv2
import numpy as np

from utils.logging_setup import get_logger
from utils.sorting import natural_sort_key

logger = get_logger(__name__)

LAYOUTS = ("side_by_side", "top_bottom", "wipe", "raw_only", "fused_only", "dual_streams")
LAYER_MODES = ("index", "percent")
ALIGN_MODES = ("center_crop", "scale_fill")
TIMESTAMP_SOURCES = ("auto", "fused", "raw")
WIPE_MOTIONS = ("ping_pong", "left_to_right", "right_to_left", "fixed")
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
BADGE_POSITIONS = ("auto", *CORNERS)
DUAL_STREAM_SUFFIXES = ("_single_layer", "_fused")
KIND_FOLDER, KIND_VIDEO = "folder", "video"
DEFAULT_LABEL_TEXT = "{datetime} \u00b7 {value}/{frames}"
PREVIEW_EDGE = 1280
HOLD_FRAMES_MAX = 120
WIPE_PERIOD_MIN, WIPE_PERIOD_MAX = 0.5, 120.0
OUTLIER_MIN_SCALE = 0.80
OUTLIER_MAX_ASPECT_DEVIATION = 0.15

_HIDDEN_NAMES = frozenset({"thumbs.db", "desktop.ini", "icon\r"})
_FUSED_EXTRA_EXTS = frozenset({".dng"})
_EXT_PRIORITY = (".tif", ".tiff", ".png", ".dng", ".webp", ".bmp", ".jpg", ".jpeg", ".jpe", ".jfif", ".heic", ".heif")
_SEP_RE = re.compile(r"[_\-. ]+")
_DIGITS_RE = re.compile(r"\d+")
_STAMP_TOKEN_RE = re.compile(r"\d{6}|\d{8}|\d{8}t\d{6}")
_BASE_OUTPUT_TAGS = frozenset({
    "fused", "fusion", "result", "results", "output", "out", "stacked", "stack", "dof", "edf",
    "allinfocus", "aif", "final", "merged", "openfocus", "dmap", "depth", "pyramid", "laplacian",
    "wavelet", "guided", "pca", "hybrid", "noalign", "none", "aligned", "crop", "cropped",
})
_VIDEO_COUNT_LIMIT = 10_000_000


class TimeseriesCompareCancelled(Exception):
    """Raised when scanning or rendering is cancelled cooperatively."""


def _check(should_cancel: Optional[Callable[[], bool]]) -> None:
    if should_cancel is not None and should_cancel():
        raise TimeseriesCompareCancelled()


# ---------------------------------------------------------------------------
# Scanning (header-only, never decodes pixels)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RawStack:
    """One timepoint's raw multi-focus stack: an image subfolder or a video file."""

    name: str
    path: str
    kind: str
    frames: tuple[str, ...] = ()
    frame_count: int = 0
    width: int = 0
    height: int = 0
    error: str = ""

    @property
    def key(self) -> str:
        return os.path.splitext(self.name)[0] if self.kind == KIND_VIDEO else self.name

    @property
    def valid(self) -> bool:
        return not self.error and self.frame_count > 0


@dataclass(frozen=True)
class FusedImage:
    """One fused full depth-of-field result image."""

    name: str
    path: str
    width: int = 0
    height: int = 0

    @property
    def key(self) -> str:
        return os.path.splitext(self.name)[0]


def _is_hidden(name: str) -> bool: return name.startswith((".", "~", "$")) or name.casefold() in _HIDDEN_NAMES
def _norm_path(path: str) -> str: return os.path.normcase(os.path.abspath(path))
def _entry_is_dir(entry) -> bool:
    try: return entry.is_dir()
    except OSError: return False


@lru_cache(maxsize=1)
def still_image_extensions() -> frozenset[str]:
    """Image extensions OpenFocus can decode as stack frames or fused results."""
    from core.image_loader import ImageStackLoader
    return frozenset(ImageStackLoader.SUPPORTED_FORMATS) | _FUSED_EXTRA_EXTS


def _probe_video(path: str) -> tuple[int, int, int]:
    """Read ``(frame_count, width, height)`` from container headers without decoding."""
    from core._mkv_mjpg_fast import probe_mkv_mjpg
    fast = probe_mkv_mjpg(path)
    if fast is not None and 0 < fast[0] < _VIDEO_COUNT_LIMIT and fast[1] > 0 and fast[2] > 0:
        return fast
    from core.video_import import _open_video_capture, probe_video_metadata
    cap, _ = _open_video_capture(path)
    try:
        if not cap.isOpened():
            raise ValueError("unreadable")
        count, width, height = (int(cap.get(p) or 0) for p in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    if 0 < count < _VIDEO_COUNT_LIMIT and width > 0 and height > 0:
        return count, width, height
    meta = probe_video_metadata(path)
    return int(meta["frame_count"]), int(meta["width"]), int(meta["height"])


def _probe_video_stack(name: str, path: str) -> RawStack:
    try:
        return RawStack(name, path, KIND_VIDEO, (), *_probe_video(path))
    except (OSError, ValueError, cv2.error) as exc:
        logger.debug("Video stack unreadable %s: %s", path, exc)
        return RawStack(name, path, KIND_VIDEO, error="unreadable")


def _probe_videos_parallel(items: Sequence[tuple[str, str]],
                           should_cancel: Optional[Callable[[], bool]] = None,
                           progress_callback: Optional[Callable[[int, int], None]] = None) -> dict[str, RawStack]:
    if not items:
        return {}
    total = len(items)
    step = max(1, total // 40)
    workers = min(12, max(4, os.cpu_count() or 4), total)
    if workers <= 1:
        out = {}
        for idx, (n, p) in enumerate(items, 1):
            _check(should_cancel)
            out[p] = _probe_video_stack(n, p)
            if progress_callback is not None and (idx % step == 0 or idx == total):
                progress_callback(idx, total)
        return out
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfocus-ts-probe") as pool:
        futures = [(path, pool.submit(_probe_video_stack, name, path)) for name, path in items]
        try:
            out = {}
            for idx, (path, fut) in enumerate(futures, 1):
                _check(should_cancel)
                out[path] = fut.result()
                if progress_callback is not None and (idx % step == 0 or idx == total):
                    progress_callback(idx, total)
            return out
        finally:
            for _, fut in futures:
                fut.cancel()


def _scan_folder_stack(name: str, path: str, loader) -> RawStack:
    try:
        files = [(n, p) for n, p in loader.folder_image_files(path) if not _is_hidden(n)]
    except OSError as exc:
        logger.debug("Stack folder unreadable %s: %s", path, exc)
        return RawStack(name, path, KIND_FOLDER, error="unreadable")
    files.sort(key=lambda item: natural_sort_key(item[0]))
    frames = tuple(p for _, p in files)
    return RawStack(name, path, KIND_FOLDER, frames, len(frames), error="" if frames else "empty")


def _normalize_folders(folders: str | os.PathLike | Sequence[str | os.PathLike]) -> tuple[str, ...]:
    items = (folders,) if isinstance(folders, (str, os.PathLike)) else tuple(folders or ())
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        text = os.fspath(raw).strip() if raw else ""
        if not text:
            continue
        norm = os.path.normpath(text)
        key = _norm_path(norm)
        if key not in seen:
            seen.add(key)
            result.append(norm)
    return tuple(result)


def _has_child_raw_candidates(folder: str, excluded: set[str]) -> bool:
    from core.video_import import is_video_file
    try:
        with os.scandir(folder) as it:
            for entry in it:
                if _is_hidden(entry.name):
                    continue
                if _entry_is_dir(entry):
                    if _norm_path(entry.path) not in excluded and not entry.name.casefold().endswith("_aligned"):
                        return True
                elif is_video_file(entry.name):
                    return True
    except OSError:
        return False
    return False


def _list_raw_entries(folder: str, *, exclude: Iterable[str] = (), probe_videos: bool = True,
                      should_cancel: Optional[Callable[[], bool]] = None,
                      _depth: int = 0, _max_depth: int = 3) -> tuple[RawStack, ...]:
    if not folder or not os.path.isdir(folder):
        raise FileNotFoundError(folder)
    from core.image_loader import ImageStackLoader
    from core.video_import import is_video_file
    excluded = {_norm_path(p) for p in exclude if p}
    with os.scandir(folder) as it:
        entries = sorted((e for e in it if not _is_hidden(e.name)), key=lambda e: natural_sort_key(e.name))
    dir_names = {e.name.casefold() for e in entries if _entry_is_dir(e)}
    loader, raw_items, videos = ImageStackLoader(), [], []
    dir_entries = [
        entry for entry in entries
        if _entry_is_dir(entry)
        and _norm_path(entry.path) not in excluded
        and not (entry.name.casefold().endswith("_aligned") and entry.name.casefold()[:-8] in dir_names)
    ]
    scanned_dirs: dict[str, RawStack] = {}
    if len(dir_entries) >= 16 and _depth == 0:
        workers = min(8, max(4, os.cpu_count() or 4), len(dir_entries))
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfocus-ts-dir") as pool:
            futures = [(e.path, pool.submit(_scan_folder_stack, e.name, e.path, ImageStackLoader())) for e in dir_entries]
            try:
                for path, fut in futures:
                    _check(should_cancel)
                    scanned_dirs[path] = fut.result()
            finally:
                for _, fut in futures:
                    fut.cancel()
    for entry in entries:
        _check(should_cancel)
        if _entry_is_dir(entry):
            low = entry.name.casefold()
            if _norm_path(entry.path) in excluded or (low.endswith("_aligned") and low[:-8] in dir_names):
                continue
            stack = scanned_dirs.get(entry.path) or _scan_folder_stack(entry.name, entry.path, loader)
            if stack.error == "empty" and _depth < _max_depth and _has_child_raw_candidates(entry.path, excluded):
                nested = _list_raw_entries(
                    entry.path, exclude=excluded, probe_videos=probe_videos,
                    should_cancel=should_cancel, _depth=_depth + 1, _max_depth=_max_depth,
                )
                if nested:
                    raw_items.extend(nested)
                    continue
            raw_items.append(stack)
        elif is_video_file(entry.name):
            if probe_videos:
                videos.append((entry.name, entry.path))
            raw_items.append(None if probe_videos else RawStack(entry.name, entry.path, KIND_VIDEO, (), 1))
    if not videos:
        return tuple(raw_items)
    probed, it_v = _probe_videos_parallel(videos, should_cancel), iter(videos)
    return tuple(probed[next(it_v)[1]] if item is None else item for item in raw_items)


def _list_raw_entries_multi(folders: str | os.PathLike | Sequence[str | os.PathLike], *,
                            exclude: Iterable[str] = (), probe_videos: bool = True,
                            should_cancel: Optional[Callable[[], bool]] = None) -> tuple[RawStack, ...]:
    folder_list = _normalize_folders(folders)
    if not folder_list:
        raise FileNotFoundError("")
    folder_norms = {_norm_path(p) for p in folder_list}
    base_exclude = {_norm_path(p) for p in exclude if p} - folder_norms
    merged: list[RawStack] = []
    seen_paths: set[str] = set()
    for folder in folder_list:
        _check(should_cancel)
        for item in _list_raw_entries(folder, exclude=base_exclude, probe_videos=probe_videos, should_cancel=should_cancel):
            key = _norm_path(item.path)
            if key not in seen_paths:
                seen_paths.add(key)
                merged.append(item)
    merged.sort(key=lambda r: natural_sort_key(r.name))
    return tuple(merged)


def scan_raw_folder(folder: str | os.PathLike | Sequence[str | os.PathLike], *, exclude: Iterable[str] = (),
                    should_cancel: Optional[Callable[[], bool]] = None) -> tuple[RawStack, ...]:
    """List per-timepoint stacks across one or more folders, naturally sorted."""
    return _list_raw_entries_multi(folder, exclude=exclude, probe_videos=True, should_cancel=should_cancel)


def _scan_single_fused_folder(folder: str, exts: frozenset[str], excluded: set[str], *,
                              should_cancel: Optional[Callable[[], bool]] = None,
                              _depth: int = 0, _max_depth: int = 2) -> list[FusedImage]:
    if not folder or not os.path.isdir(folder):
        raise FileNotFoundError(folder)
    fused: list[FusedImage] = []
    subdirs: list[str] = []
    with os.scandir(folder) as it:
        entries = sorted((e for e in it if not _is_hidden(e.name)), key=lambda e: natural_sort_key(e.name))
    for entry in entries:
        _check(should_cancel)
        if _entry_is_dir(entry):
            if _norm_path(entry.path) not in excluded and not entry.name.casefold().endswith("_aligned"):
                subdirs.append(entry.path)
        elif os.path.splitext(entry.name)[1].lower() in exts:
            try:
                if entry.is_file():
                    fused.append(FusedImage(entry.name, entry.path))
            except OSError:
                continue
    if not fused and _depth < _max_depth:
        for sub in subdirs:
            fused.extend(_scan_single_fused_folder(
                sub, exts, excluded, should_cancel=should_cancel, _depth=_depth + 1, _max_depth=_max_depth,
            ))
    return fused


def scan_fused_folder(folder: str | os.PathLike | Sequence[str | os.PathLike], *,
                      exclude: Iterable[str] = (),
                      should_cancel: Optional[Callable[[], bool]] = None) -> tuple[FusedImage, ...]:
    """List fused result images across one or more folders (no pixels decoded), naturally sorted."""
    folder_list = _normalize_folders(folder)
    if not folder_list:
        raise FileNotFoundError("")
    exts = still_image_extensions()
    folder_norms = {_norm_path(p) for p in folder_list}
    excluded = {_norm_path(p) for p in exclude if p} - folder_norms
    fused: list[FusedImage] = []
    seen_paths: set[str] = set()
    for path in folder_list:
        _check(should_cancel)
        for item in _scan_single_fused_folder(path, exts, excluded, should_cancel=should_cancel):
            key = _norm_path(item.path)
            if key not in seen_paths:
                seen_paths.add(key)
                fused.append(item)
    fused.sort(key=lambda f: natural_sort_key(f.name))
    return tuple(fused)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchedPair:
    raw: RawStack
    fused: FusedImage
    rule: str = "exact"

    @property
    def name(self) -> str:
        return self.raw.key


@dataclass(frozen=True)
class MatchReport:
    pairs: tuple[MatchedPair, ...] = ()
    unmatched_raw: tuple[RawStack, ...] = ()
    unmatched_fused: tuple[FusedImage, ...] = ()
    invalid_raw: tuple[RawStack, ...] = ()
    duplicate_raw: tuple[RawStack, ...] = ()
    duplicate_fused: tuple[FusedImage, ...] = ()
    size_outliers: tuple[MatchedPair, ...] = ()

    @property
    def skipped_raw(self) -> tuple[RawStack, ...]:
        return self.unmatched_raw + self.invalid_raw + self.duplicate_raw

    @property
    def ignored_fused(self) -> tuple[FusedImage, ...]:
        return self.unmatched_fused + self.duplicate_fused

    @property
    def has_mismatches(self) -> bool:
        return bool(self.skipped_raw or self.ignored_fused or self.size_outliers)

    @property
    def single_layer_pairs(self) -> tuple[MatchedPair, ...]:
        return tuple(p for p in self.pairs if p.raw.frame_count == 1)

    @property
    def max_layers(self) -> int:
        return max((p.raw.frame_count for p in self.pairs), default=0)

    def with_size_outliers_excluded(self, exclude: bool = True, *,
                                    min_scale: float = OUTLIER_MIN_SCALE,
                                    max_aspect_deviation: float = OUTLIER_MAX_ASPECT_DEVIATION) -> "MatchReport":
        """Return a report with abnormally cropped/mis-proportioned fused frames filtered out (or restored)."""
        if not self.size_outliers and not exclude:
            return self
        all_pairs = self.pairs if not self.size_outliers else tuple(
            sorted((*self.pairs, *self.size_outliers), key=lambda p: natural_sort_key(p.raw.name))
        )
        if not exclude:
            return MatchReport(
                all_pairs, self.unmatched_raw, self.unmatched_fused,
                self.invalid_raw, self.duplicate_raw, self.duplicate_fused, (),
            )
        kept, outliers = filter_size_outliers(
            all_pairs, min_scale=min_scale, max_aspect_deviation=max_aspect_deviation,
        )
        return MatchReport(
            kept, self.unmatched_raw, self.unmatched_fused,
            self.invalid_raw, self.duplicate_raw, self.duplicate_fused, outliers,
        )

    def signature(self) -> tuple:
        """Stable identity of the scan result used to remember a skip confirmation."""
        return (tuple((p.raw.path, p.fused.path) for p in self.pairs),
                tuple(r.path for r in self.skipped_raw), tuple(f.path for f in self.ignored_fused),
                tuple(p.fused.path for p in self.size_outliers))


def _norm_key(key: str) -> str:
    return key.casefold().strip()


def _numeric_key(key: str) -> str:
    return _DIGITS_RE.sub(lambda m: str(int(m.group())), _norm_key(key))


@lru_cache(maxsize=1)
def _output_tags() -> frozenset[str]:
    tags = set(_BASE_OUTPUT_TAGS)
    try:
        from core.algorithms import fusion_algorithms, registration_algorithms
        for spec in (*fusion_algorithms(), *registration_algorithms()):
            tag = str(getattr(spec, "file_tag", "") or "").casefold()
            if tag:
                tags.add(tag)
                tags.update(t for t in _SEP_RE.split(tag) if t)
    except Exception as exc:  # registry import can fail in stripped builds
        logger.debug("Algorithm file tags unavailable: %s", exc)
    return frozenset(tags)


def _is_output_tail(tail: str) -> bool:
    tokens = [t for t in _SEP_RE.split(tail.casefold()) if t]
    tags = _output_tags()
    return bool(tokens) and all(t in tags or _STAMP_TOKEN_RE.fullmatch(t) for t in tokens)


def _split_points(key: str) -> Iterable[tuple[str, str]]:
    for match in _SEP_RE.finditer(key):
        head, tail = key[:match.start()], key[match.end():]
        if head and tail:
            yield head, tail


def _lookup(index: dict[str, list[str]], numeric: dict[str, list[str]], key: str) -> list[str]:
    return index.get(_norm_key(key)) or numeric.get(_numeric_key(key)) or []


def _unique_pairs(candidates: dict[str, set[str]]) -> list[tuple[str, str]]:
    reverse: dict[str, set[str]] = {}
    for fused_key, raws in candidates.items():
        for raw_key in raws:
            reverse.setdefault(raw_key, set()).add(fused_key)
    return [(next(iter(raws)), fused_key) for fused_key, raws in candidates.items()
            if len(raws) == 1 and len(reverse[next(iter(raws))]) == 1]


def match_stacks(raws: Sequence[RawStack], fuseds: Sequence[FusedImage]) -> MatchReport:
    """Pair raw stacks with fused results by name: exact, numeric, batch suffix, then prefix."""
    invalid = tuple(r for r in raws if not r.valid)
    raw_by_key: dict[str, RawStack] = {}
    dup_raw: list[RawStack] = []
    for raw in sorted((r for r in raws if r.valid), key=lambda r: (r.kind != KIND_FOLDER, natural_sort_key(r.name))):
        if _norm_key(raw.key) in raw_by_key:
            dup_raw.append(raw)
        else:
            raw_by_key[_norm_key(raw.key)] = raw
    fused_by_key: dict[str, FusedImage] = {}
    dup_fused: list[FusedImage] = []
    rank = {ext: i for i, ext in enumerate(_EXT_PRIORITY)}
    for item in sorted(fuseds, key=lambda f: (rank.get(os.path.splitext(f.name)[1].lower(), 99), natural_sort_key(f.name))):
        if _norm_key(item.key) in fused_by_key:
            dup_fused.append(item)
        else:
            fused_by_key[_norm_key(item.key)] = item

    pairs: list[MatchedPair] = []
    for key in [k for k in raw_by_key if k in fused_by_key]:
        pairs.append(MatchedPair(raw_by_key.pop(key), fused_by_key.pop(key), "exact"))

    def run_tier(rule: str, candidate_keys: Callable[[str], Iterable[str]]) -> None:
        index: dict[str, list[str]] = {}
        numeric: dict[str, list[str]] = {}
        for key in raw_by_key:
            index.setdefault(key, []).append(key)
            numeric.setdefault(_numeric_key(key), []).append(key)
        candidates: dict[str, set[str]] = {}
        for fused_key in fused_by_key:
            # Candidates are tried in priority order; the first name that exists wins.
            hit = next((found for cand in candidate_keys(fused_key) if (found := _lookup(index, numeric, cand))), [])
            if hit:
                candidates[fused_key] = set(hit)
        for raw_key, fused_key in _unique_pairs(candidates):
            pairs.append(MatchedPair(raw_by_key.pop(raw_key), fused_by_key.pop(fused_key), rule))

    def suffix_heads(fused_key: str) -> list[str]:
        # Longest stack name first, so "stack_final_fused" prefers "stack_final" over "stack".
        return [head for head, tail in _split_points(fused_key) if _is_output_tail(tail)][::-1]

    def prefix_tails(fused_key: str) -> Iterable[str]:
        tails = [tail for _head, tail in _split_points(fused_key)]
        yield from tails
        for tail in tails:
            yield from suffix_heads(tail)

    run_tier("numeric", lambda fk: (fk,))
    run_tier("suffix", suffix_heads)
    run_tier("prefix", prefix_tails)
    pairs.sort(key=lambda p: natural_sort_key(p.raw.name))
    order = lambda items: tuple(sorted(items, key=lambda x: natural_sort_key(x.name)))
    return MatchReport(tuple(pairs), order(raw_by_key.values()), order(fused_by_key.values()),
                       order(invalid), order(dup_raw), order(dup_fused))


def _fast_image_size(path: str) -> Optional[tuple[int, int]]:
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".png":
            with open(path, "rb", buffering=0) as f:
                hdr = f.read(24)
            if len(hdr) == 24 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
                w, h = struct.unpack(">II", hdr[16:24])
                return (w, h) if w > 0 and h > 0 else None
        elif ext == ".bmp":
            with open(path, "rb", buffering=0) as f:
                hdr = f.read(26)
            if len(hdr) == 26 and hdr[:2] == b"BM":
                w, h = struct.unpack("<ii", hdr[18:26])
                return (abs(w), abs(h)) if w != 0 and h != 0 else None
        elif ext in (".jpg", ".jpeg", ".jpe", ".jfif"):
            with open(path, "rb", buffering=0) as f:
                head = f.read(65536)
            if len(head) >= 4 and head[:2] == b"\xff\xd8":
                pos, limit = 2, len(head)
                while pos + 4 <= limit and head[pos] == 0xFF:
                    while pos + 1 < limit and head[pos + 1] == 0xFF:
                        pos += 1
                    if pos + 1 >= limit or head[pos + 1] in (0xDA, 0xD9):
                        break
                    marker = head[pos + 1]
                    if marker == 0x01 or (0xD0 <= marker <= 0xD7):
                        pos += 2
                        continue
                    if pos + 4 > limit:
                        break
                    seg_len = struct.unpack_from(">H", head, pos + 2)[0]
                    if seg_len < 2:
                        break
                    if marker in (0xC0, 0xC1, 0xC2, 0xC3) and pos + 9 <= limit:
                        h, w = struct.unpack_from(">HH", head, pos + 5)
                        return (w, h) if w > 0 and h > 0 else None
                    pos += 2 + seg_len
    except OSError:
        return None
    return None


def _probe_one_pair(pair: MatchedPair, source_dimensions) -> MatchedPair:
    raw, fused = pair.raw, pair.fused
    try:
        if not fused.width:
            dims = _fast_image_size(fused.path) or tuple(map(int, source_dimensions(fused.path)))
            fused = FusedImage(fused.name, fused.path, *dims)
    except Exception as exc:
        logger.debug("Fused header unreadable %s: %s", fused.path, exc)
    try:
        if raw.kind == KIND_FOLDER and not raw.width and raw.frames:
            dims = _fast_image_size(raw.frames[0]) or tuple(map(int, source_dimensions(raw.frames[0])))
            raw = RawStack(raw.name, raw.path, raw.kind, raw.frames, raw.frame_count, *dims)
    except Exception as exc:
        logger.debug("Stack header unreadable %s: %s", raw.path, exc)
    return MatchedPair(raw, fused, pair.rule)


def probe_pair_dimensions(pairs: Sequence[MatchedPair], *,
                          should_cancel: Optional[Callable[[], bool]] = None,
                          progress_callback: Optional[Callable[[int, int], None]] = None) -> tuple[MatchedPair, ...]:
    """Fill raw/fused ``(width, height)`` from image headers (no pixel decode)."""
    if not pairs:
        return ()
    from core.image_loader import source_dimensions
    total = len(pairs)
    step = max(1, total // 40)
    if total < 16:
        out = []
        for idx, pair in enumerate(pairs, 1):
            _check(should_cancel)
            out.append(_probe_one_pair(pair, source_dimensions))
            if progress_callback is not None and (idx % step == 0 or idx == total):
                progress_callback(idx, total)
        return tuple(out)
    workers = min(12, max(4, os.cpu_count() or 4), total)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfocus-ts-dim") as pool:
        futures = [pool.submit(_probe_one_pair, pair, source_dimensions) for pair in pairs]
        try:
            out = []
            for idx, fut in enumerate(futures, 1):
                _check(should_cancel)
                out.append(fut.result())
                if progress_callback is not None and (idx % step == 0 or idx == total):
                    progress_callback(idx, total)
            return tuple(out)
        finally:
            for fut in futures:
                fut.cancel()


def scan_and_match(raw_folder: str | os.PathLike | Sequence[str | os.PathLike],
                   fused_folder: str | os.PathLike | Sequence[str | os.PathLike], *,
                   exclude_size_outliers: bool = False,
                   should_cancel: Optional[Callable[[], bool]] = None,
                   progress_callback: Optional[Callable[[int, int], None]] = None) -> MatchReport:
    """Scan one or more raw/fused folders, match by name and probe headers of matched pairs only."""
    raw_folders = _normalize_folders(raw_folder)
    fused_folders = _normalize_folders(fused_folder)
    raw_norms = {_norm_path(p) for p in raw_folders}
    fused_norms = {_norm_path(p) for p in fused_folders}
    raw_exclude = tuple(p for p in fused_folders if _norm_path(p) not in raw_norms)
    fused_exclude = tuple(p for p in raw_folders if _norm_path(p) not in fused_norms)
    raws = _list_raw_entries_multi(raw_folders, exclude=raw_exclude, probe_videos=False, should_cancel=should_cancel)
    fuseds = scan_fused_folder(fused_folders, exclude=fused_exclude, should_cancel=should_cancel)
    report = match_stacks(raws, fuseds)
    video_pairs = [(p.raw.name, p.raw.path) for p in report.pairs if p.raw.kind == KIND_VIDEO]
    total_units = len(video_pairs) + len(report.pairs)
    vid_cb = (lambda d, _t: progress_callback(d, total_units)) if progress_callback is not None and total_units else None
    if video_pairs:
        probed = _probe_videos_parallel(video_pairs, should_cancel, progress_callback=vid_cb)
        if any(not probed[path].valid for _, path in video_pairs):
            report = match_stacks(tuple(probed.get(r.path, r) for r in raws), fuseds)
        else:
            report = MatchReport(
                tuple(MatchedPair(probed.get(p.raw.path, p.raw), p.fused, p.rule) for p in report.pairs),
                report.unmatched_raw, report.unmatched_fused, report.invalid_raw,
                report.duplicate_raw, report.duplicate_fused,
            )
    done_vid = len(video_pairs)
    dim_cb = (lambda d, _t: progress_callback(done_vid + d, max(1, done_vid + len(report.pairs)))) if progress_callback is not None else None
    probed_report = MatchReport(
        probe_pair_dimensions(report.pairs, should_cancel=should_cancel, progress_callback=dim_cb),
        report.unmatched_raw, report.unmatched_fused, report.invalid_raw,
        report.duplicate_raw, report.duplicate_fused,
    )
    return probed_report.with_size_outliers_excluded(True) if exclude_size_outliers else probed_report


# ---------------------------------------------------------------------------
# Layer selection, decoding and alignment
# ---------------------------------------------------------------------------

def resolve_layer(frame_count: int, mode: str, value: float) -> int:
    """Return the 0-based layer for a fixed 1-based index or a relative percentage."""
    count = max(1, int(frame_count or 1))
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 1.0 if mode != "percent" else 50.0
    if not math.isfinite(number):
        number = 0.0
    if mode == "percent":
        return int(math.floor((count - 1) * min(100.0, max(0.0, number)) / 100.0 + 0.5))
    return min(count, max(1, int(round(number)))) - 1


def _native_timeseries_to_bgr8():
    try:
        from core._native import load_native
        mod = load_native()
        return None if mod is None else getattr(mod, "of_timeseries_to_bgr8", None)
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        return None


def _is_row_packed_image(arr: np.ndarray) -> bool:
    if not arr.flags.aligned:
        return False
    if arr.flags.c_contiguous:
        return True
    item = arr.itemsize
    if arr.ndim == 2:
        h, w = arr.shape
        return (w <= 1 or arr.strides[1] == item) and (h <= 1 or (arr.strides[0] >= w * item and arr.strides[0] % item == 0))
    if arr.ndim == 3:
        h, w, c = arr.shape
        return (
            (c <= 1 or arr.strides[2] == item)
            and (w <= 1 or arr.strides[1] == c * item)
            and (h <= 1 or (arr.strides[0] >= w * c * item and arr.strides[0] % item == 0))
        )
    return False


def to_bgr8(image: Any) -> np.ndarray:
    """Normalize any decoded frame (8/16-bit, float, gray, BGRA) to contiguous 8-bit BGR."""
    arr = np.asarray(image)
    if arr.ndim < 2 or arr.size == 0:
        raise ValueError(f"invalid image shape {arr.shape}")
    if type(arr) is np.ndarray and arr.dtype == np.uint8 and arr.ndim == 3 and arr.shape[2] == 3 and arr.flags.c_contiguous:
        return arr
    if (
        arr.dtype in (np.uint8, np.uint16)
        and (arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in (1, 3, 4)))
        and _is_row_packed_image(arr)
    ):
        fn = _native_timeseries_to_bgr8()
        if fn is not None:
            out = np.empty((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
            try:
                if fn(arr, out, 0) == 0:
                    return out
            except (RuntimeError, ValueError, TypeError) as exc:
                logger.debug("Native timeseries to_bgr8 fallback: %s", exc)
    if arr.dtype != np.uint8:
        if arr.dtype.kind in "iu" and arr.dtype != np.uint16:
            peak = float(arr.max()) or 1.0
            arr = np.clip(arr.astype(np.float32) / peak, 0.0, 1.0)
        from utils.image_utils import to_display_uint8
        arr = to_display_uint8(arr)
    if arr.ndim == 2 or arr.shape[2] == 1:
        return cv2.cvtColor(arr.reshape(arr.shape[:2]), cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        alpha = arr[:, :, 3:4].astype(np.uint16)
        return np.ascontiguousarray(((arr[:, :, :3].astype(np.uint16) * alpha + 127) // 255).astype(np.uint8))
    return np.ascontiguousarray(arr[:, :, :3])


_CV2_DIRECT_EXTS = frozenset({".png", ".bmp"})
_CV2_EXIF_EXTS = frozenset({".jpg", ".jpeg", ".jpe", ".jfif", ".tif", ".tiff", ".webp"})


def _decode_still_cv2(path: str, ext: str) -> Optional[np.ndarray]:
    if ext not in _CV2_DIRECT_EXTS:
        if ext not in _CV2_EXIF_EXTS:
            return None
        try:
            from PIL import Image
            with Image.open(path) as im:
                if im.mode in ("CMYK", "F", "I") or (ext in (".tif", ".tiff") and im.mode == "P") or im.getexif().get(274, 1) not in (None, 1):
                    return None
        except (OSError, ValueError):
            return None
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) if buf.size else None
        return to_bgr8(img) if img is not None and img.size > 0 and img.dtype in (np.uint8, np.uint16) else None
    except Exception as exc:
        logger.debug("Fast cv2 decode fallback for %s: %s", path, exc)
        return None


def decode_still(path: str) -> np.ndarray:
    """Decode one still image (EXIF-oriented) to 8-bit BGR with fast OpenCV path."""
    fast = _decode_still_cv2(path, os.path.splitext(path)[1].lower())
    if fast is not None:
        return fast
    from core.image_loader import decode_image
    image = decode_image(path, allow_transparent_png=True)
    if image is None:
        raise ValueError(f"could not decode {os.path.basename(path)}")
    return to_bgr8(image)


class VideoReaderPool:
    """At most ``max_open`` cached ``VideoCapture`` handles with safe seek fallback."""

    def __init__(self, max_open: int = 2) -> None:
        self._max_open = max(0, int(max_open))
        self._open: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def _capture(self, path: str):
        from core.video_import import _open_video_capture
        cap = self._open.pop(path, None)
        if cap is None:
            cap, _ = _open_video_capture(path)
        return cap

    def _keep(self, path: str, cap) -> None:
        if self._max_open <= 0:
            cap.release()
            return
        self._open[path] = cap
        while len(self._open) > self._max_open:
            self._open.popitem(last=False)[1].release()

    def read(self, path: str, index: int) -> np.ndarray:
        with self._lock:
            cap = self._capture(path)
            try:
                frame = self._seek_read(cap, path, max(0, int(index)))
            except BaseException:
                cap.release()
                raise
            self._keep(path, cap)
            return frame

    @staticmethod
    def _seek_read(cap, path: str, index: int) -> np.ndarray:
        if not cap.isOpened():
            raise ValueError(f"could not open {os.path.basename(path)}")
        for candidate in (index, *range(index - 1, max(-1, index - 4), -1)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(candidate))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                return frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
        last = None
        for _ in range(index + 1):
            ok, candidate = cap.read()
            if not ok or candidate is None or not candidate.size:
                break
            last = candidate
        if last is None:
            raise ValueError(f"no decodable frames in {os.path.basename(path)}")
        return last

    def close(self) -> None:
        with self._lock:
            while self._open:
                self._open.popitem()[1].release()


def read_raw_layer(stack: RawStack, layer: int, pool: Optional[VideoReaderPool] = None) -> np.ndarray:
    """Decode only the selected single layer of one raw stack as 8-bit BGR."""
    if stack.kind == KIND_FOLDER:
        return decode_still(stack.frames[min(max(0, layer), len(stack.frames) - 1)])
    from core._mkv_mjpg_fast import read_mkv_mjpg_frame
    fast = read_mkv_mjpg_frame(stack.path, max(0, int(layer)))
    if fast is not None:
        return to_bgr8(fast)
    reader = pool if pool is not None else VideoReaderPool(0)
    return to_bgr8(reader.read(stack.path, layer))


def filter_size_outliers(
    pairs: Sequence[MatchedPair], *,
    min_scale: float = OUTLIER_MIN_SCALE,
    max_aspect_deviation: float = OUTLIER_MAX_ASPECT_DEVIATION,
) -> tuple[tuple[MatchedPair, ...], tuple[MatchedPair, ...]]:
    """Split ``pairs`` into ``(inliers, outliers)`` by fused frame size and aspect ratio.

    Detects isolated alignment-crop failures whose fused width/height falls far below
    the series median or whose aspect ratio deviates sharply from the series median.
    Small series (< 5 probed frames) are never filtered.
    """
    probed = [(p.fused.width, p.fused.height) for p in pairs if p.fused.width > 0 and p.fused.height > 0]
    if len(probed) < 5:
        return tuple(pairs), ()
    med_w = sorted(w for w, _ in probed)[len(probed) // 2]
    med_h = sorted(h for _, h in probed)[len(probed) // 2]
    med_ar = med_w / float(med_h)
    min_w = med_w * float(min_scale)
    min_h = med_h * float(min_scale)
    max_dev = float(max_aspect_deviation)
    kept: list[MatchedPair] = []
    outliers: list[MatchedPair] = []
    for pair in pairs:
        fw, fh = pair.fused.width, pair.fused.height
        if fw > 0 and fh > 0:
            ar_dev = abs((fw / float(fh)) / med_ar - 1.0)
            if fw < min_w or fh < min_h or ar_dev > max_dev:
                outliers.append(pair)
                continue
        kept.append(pair)
    if not kept:
        return tuple(pairs), ()
    return tuple(kept), tuple(outliers)


def _robust_min_dim(values: Sequence[int]) -> int:
    """Lower bound resistant to isolated alignment-crop outliers."""
    ordered = sorted(values)
    n = len(ordered)
    if n < 5:
        return ordered[0]
    floor = int(ordered[n // 2] * OUTLIER_MIN_SCALE)
    inlier_min = next((v for v in ordered if v >= floor), ordered[0])
    if n >= 20:
        return max(ordered[max(1, n // 100)], inlier_min)
    return inlier_min


def common_panel_size(pairs: Sequence[MatchedPair], align_mode: str = "center_crop") -> Optional[tuple[int, int]]:
    """Fixed panel ``(w, h)`` shared by every timepoint without aspect-ratio distortion.

    * ``scale_fill`` uses the median fused dimensions (for series of 5+ frames) so
      frames keep full native resolution, full field of view, and natural aspect ratio.
    * ``center_crop`` uses an outlier-resistant lower bound over jointly valid frames
      and locks the panel aspect ratio to the series median when asymmetric crops would
      otherwise skew width vs. height.
    """
    dims: list[tuple[int, int]] = []
    for pair in pairs:
        raw, fused = pair.raw, pair.fused
        if align_mode == "scale_fill":
            if fused.width and fused.height:
                dims.append((fused.width, fused.height))
        elif raw.width and raw.height and fused.width and fused.height:
            dims.append((min(raw.width, fused.width), min(raw.height, fused.height)))
        elif (fused.width and fused.height) or (raw.width and raw.height):
            item = fused if (fused.width and fused.height) else raw
            dims.append((item.width, item.height))
    if not dims:
        return None
    n = len(dims)
    ws = [w for w, _ in dims]
    hs = [h for _, h in dims]
    if n < 5:
        return max(2, min(ws)), max(2, min(hs))
    med_w = sorted(ws)[n // 2]
    med_h = sorted(hs)[n // 2]
    if align_mode == "scale_fill":
        return max(2, med_w), max(2, med_h)
    med_ar = med_w / float(med_h)
    inliers = [
        (w, h) for w, h in dims
        if w >= med_w * OUTLIER_MIN_SCALE
        and h >= med_h * OUTLIER_MIN_SCALE
        and abs((w / float(h)) / med_ar - 1.0) <= OUTLIER_MAX_ASPECT_DEVIATION
    ]
    if inliers:
        iws = sorted(w for w, _ in inliers)
        ihs = sorted(h for _, h in inliers)
        m = len(inliers)
        idx = max(1, m // 100) if m >= 20 else 0
        rw, rh = iws[idx], ihs[idx]
    else:
        rw, rh = _robust_min_dim(ws), _robust_min_dim(hs)
    if rw > 0 and rh > 0 and abs((rw / float(rh)) / med_ar - 1.0) > 0.02:
        if (rw / float(rh)) > med_ar:
            rw = int(round(rh * med_ar))
        else:
            rh = int(round(rw / med_ar))
    return max(2, rw), max(2, rh)


def fit_panel(image: np.ndarray, width: int, height: int, *, scale: bool = False) -> np.ndarray:
    """Center-crop (1:1 pixels) or cover-scale then crop ``image`` to ``width x height``."""
    ih, iw = image.shape[:2]
    if scale and (iw != width or ih != height):
        factor = max(width / iw, height / ih)
        size = (max(width, int(math.ceil(iw * factor - 1e-6))), max(height, int(math.ceil(ih * factor - 1e-6))))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
        ih, iw = image.shape[:2]
    if iw >= width and ih >= height:
        x, y = (iw - width) // 2, (ih - height) // 2
        return image[y:y + height, x:x + width]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    cw, ch = min(iw, width), min(ih, height)
    sx, sy, dx, dy = (iw - cw) // 2, (ih - ch) // 2, (width - cw) // 2, (height - ch) // 2
    canvas[dy:dy + ch, dx:dx + cw] = image[sy:sy + ch, sx:sx + cw]
    return canvas


def scaled_size(width: int, height: int, factor: float) -> tuple[int, int]:
    return max(2, int(round(width * factor))), max(2, int(round(height * factor)))


# ---------------------------------------------------------------------------
# Synchronized metadata (resolved once per timepoint)
# ---------------------------------------------------------------------------

def _mtime_meta(path: str) -> dict[str, str]:
    try:
        stamp = _dt.datetime.fromtimestamp(os.path.getmtime(path))
    except (OSError, OverflowError, ValueError):
        return {}
    date, clock = stamp.strftime("%Y-%m-%d"), stamp.strftime("%H:%M:%S")
    return {"date": date, "time": clock, "time_ms": f"{clock}.{stamp.microsecond // 1000:03d}", "datetime": f"{date} {clock}"}


def _has_time(meta: dict) -> bool:
    return bool(meta.get("datetime") or meta.get("time"))


def _source_meta(path: str, names: Sequence[str], read_exif: bool) -> dict[str, str]:
    from core.exif_macros import extract_exif_metadata, parse_filename_timestamp
    if read_exif and names and os.path.splitext(path)[1].lower() in _CV2_DIRECT_EXTS:
        fn_meta = parse_filename_timestamp(names[0])
        if _has_time(fn_meta):
            return fn_meta
    exif = b""
    if read_exif:
        try:
            from core.image_loader import _read_safe_exif
            exif = _read_safe_exif(path)
        except Exception as exc:
            logger.debug("EXIF unreadable for %s: %s", path, exc)
    meta = extract_exif_metadata(exif, filename=names[0] if names else "")
    for name in names[1:]:
        if _has_time(meta):
            break
        meta.update(parse_filename_timestamp(name))
    return meta


def resolve_timepoint_meta(pair: MatchedPair, layer: int, *, source: str = "auto",
                           number: int = 1, total: int = 1) -> dict[str, str]:
    """Resolve label macros once for a timepoint so both panels share identical text."""
    raw = pair.raw
    if raw.kind == KIND_FOLDER and raw.frames:
        raw_path = raw.frames[min(max(0, layer), len(raw.frames) - 1)]
        raw_meta = lambda: _source_meta(raw_path, (os.path.basename(raw_path), raw.name), True)
    else:
        raw_path = raw.path
        raw_meta = lambda: _source_meta(raw_path, (raw.name,), False)
    fused_meta = lambda: _source_meta(pair.fused.path, (pair.fused.name,), True)
    if source == "raw":
        meta = raw_meta()
        meta = meta if _has_time(meta) else {**meta, **_mtime_meta(raw_path)}
    elif source == "fused":
        meta = fused_meta()
        meta = meta if _has_time(meta) else {**meta, **_mtime_meta(pair.fused.path)}
    else:
        meta = fused_meta()
        if not _has_time(meta):
            alt = raw_meta()
            meta = {**meta, **(alt if _has_time(alt) else _mtime_meta(raw_path))}
    meta["frames"] = str(max(1, int(total)))
    meta["value"] = str(int(number))
    meta["source_basename"] = pair.name
    return meta


# ---------------------------------------------------------------------------
