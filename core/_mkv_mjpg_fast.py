"""Fast EBML/Matroska single-frame reader and header probe for MJPG ``.mkv`` stacks.

Avoids sequential decoding of megabytes when seeking to a single focus layer by
walking EBML ``Cluster`` -> ``SimpleBlock`` / ``BlockGroup`` headers and skipping
unwanted frame payloads with ``f.seek(size, os.SEEK_CUR)``. Any non-MKV file,
non-MJPEG codec, laced block, content encoding, or unexpected EBML structure
returns ``None`` so callers transparently fall back to ``cv2.VideoCapture``.
"""
from __future__ import annotations

import io
import math
import os
import struct
from typing import BinaryIO, Optional

import cv2
import numpy as np

_EBML_MAGIC = b"\x1a\x45\xdf\xa3"
_ID_EBML = 0x1A45DFA3
_ID_SEGMENT = 0x18538067
_ID_INFO = 0x1549A966
_ID_TIMESTAMP_SCALE = 0x2AD7B1
_ID_DURATION = 0x4489
_ID_TRACKS = 0x1654AE6B
_ID_TRACK_ENTRY = 0xAE
_ID_TRACK_NUMBER = 0xD7
_ID_TRACK_TYPE = 0x83
_ID_DEFAULT_DURATION = 0x23E383
_ID_CODEC_ID = 0x86
_ID_CODEC_PRIVATE = 0x63A2
_ID_VIDEO = 0xE0
_ID_PIXEL_WIDTH = 0xB0
_ID_PIXEL_HEIGHT = 0xBA
_ID_CONTENT_ENCODINGS = 0x6D80
_ID_CLUSTER = 0x1F43B675
_ID_SIMPLE_BLOCK = 0xA3
_ID_BLOCK_GROUP = 0xA0
_ID_BLOCK = 0xA1
_ID_VOID = 0xEC

_SEGMENT_CHILD_IDS = frozenset({
    0x1F43B675, 0x1C53BB6B, 0x1254C367, 0x1941A469, 0x1043A770,
    0x114D9B74, 0x1549A966, 0x1654AE6B, 0x18538067, 0x1A45DFA3,
})
_MAX_TRACKS_BYTES = 256 * 1024
_READ_BUFFER_BYTES = 512


def _read_vint(stream: BinaryIO, *, mask_first: bool) -> Optional[int]:
    first = stream.read(1)
    if not first:
        return None
    b0 = first[0]
    if b0 == 0:
        return None
    length = 1
    mask = 0x80
    while (b0 & mask) == 0:
        mask >>= 1
        length += 1
    if length > (8 if mask_first else 4):
        return None
    val = (b0 & (mask - 1)) if mask_first else b0
    if length > 1:
        rest = stream.read(length - 1)
        if len(rest) != length - 1:
            return None
        for byte in rest:
            val = (val << 8) | byte
    if mask_first and val == (1 << (7 * length)) - 1:
        return -1
    return val


def _read_uint(stream: BinaryIO, size: int) -> int:
    data = stream.read(size)
    return int.from_bytes(data, "big") if len(data) == size else 0


def _parse_video_element(data: bytes) -> tuple[int, int]:
    buf = io.BytesIO(data)
    end = len(data)
    width = height = 0
    while buf.tell() < end:
        eid = _read_vint(buf, mask_first=False)
        esize = _read_vint(buf, mask_first=True)
        if eid is None or esize is None or esize < 0 or buf.tell() + esize > end:
            break
        if eid == _ID_PIXEL_WIDTH:
            width = _read_uint(buf, esize)
        elif eid == _ID_PIXEL_HEIGHT:
            height = _read_uint(buf, esize)
        else:
            buf.seek(esize, os.SEEK_CUR)
    return width, height


def _parse_info(data: bytes) -> tuple[int, float]:
    buf = io.BytesIO(data)
    end = len(data)
    ts_scale, duration = 1_000_000, 0.0
    while buf.tell() < end:
        eid = _read_vint(buf, mask_first=False)
        esize = _read_vint(buf, mask_first=True)
        if eid is None or esize is None or esize < 0 or buf.tell() + esize > end:
            break
        if eid == _ID_TIMESTAMP_SCALE:
            val = _read_uint(buf, esize)
            if val > 0:
                ts_scale = val
        elif eid == _ID_DURATION and esize in (4, 8):
            raw = buf.read(esize)
            if len(raw) == esize:
                duration = float(struct.unpack(">f" if esize == 4 else ">d", raw)[0])
        else:
            buf.seek(esize, os.SEEK_CUR)
    return ts_scale, duration


def _parse_tracks(data: bytes) -> Optional[tuple[int, int, int, int]]:
    """Return ``(track_num, width, height, default_duration_ns)`` for the first MJPEG video track."""
    buf = io.BytesIO(data)
    end = len(data)
    while buf.tell() < end:
        eid = _read_vint(buf, mask_first=False)
        esize = _read_vint(buf, mask_first=True)
        if eid is None or esize is None or esize < 0 or buf.tell() + esize > end:
            return None
        if eid != _ID_TRACK_ENTRY:
            buf.seek(esize, os.SEEK_CUR)
            continue
        entry_end = buf.tell() + esize
        track_num = track_type = width = height = default_dur = 0
        codec_id = ""
        codec_private = b""
        has_encodings = False
        while buf.tell() < entry_end:
            cid = _read_vint(buf, mask_first=False)
            csize = _read_vint(buf, mask_first=True)
            if cid is None or csize is None or csize < 0 or buf.tell() + csize > entry_end:
                return None
            if cid == _ID_TRACK_NUMBER:
                track_num = _read_uint(buf, csize)
            elif cid == _ID_TRACK_TYPE:
                track_type = _read_uint(buf, csize)
            elif cid == _ID_DEFAULT_DURATION:
                default_dur = _read_uint(buf, csize)
            elif cid == _ID_CODEC_ID:
                codec_id = buf.read(csize).decode("ascii", errors="ignore").strip("\x00")
            elif cid == _ID_CODEC_PRIVATE:
                codec_private = buf.read(csize)
            elif cid == _ID_VIDEO:
                width, height = _parse_video_element(buf.read(csize))
            elif cid == _ID_CONTENT_ENCODINGS:
                has_encodings = True
                buf.seek(csize, os.SEEK_CUR)
            else:
                buf.seek(csize, os.SEEK_CUR)
        if track_type == 1:
            if has_encodings or track_num <= 0 or width <= 0 or height <= 0:
                return None
            is_mjpeg = codec_id == "V_MJPEG" or (
                codec_id == "V_MS/VFW/FOURCC"
                and len(codec_private) >= 20
                and codec_private[16:20].upper() == b"MJPG"
            )
            return (track_num, width, height, default_dur) if is_mjpeg else None
    return None


def _decode_jpeg_at(stream: BinaryIO, offset: int, size: int) -> Optional[np.ndarray]:
    stream.seek(offset)
    payload = stream.read(size)
    if len(payload) != size:
        return None
    img = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img if img is not None and img.size > 0 else None


def _scan_mkv_mjpg(path: str, target_index: Optional[int]):
    """Walk an MJPG MKV: return ``(count, w, h)`` if ``target_index is None`` else BGR frame."""
    if os.path.splitext(path)[1].lower() != ".mkv":
        return None
    try:
        file_size = os.path.getsize(path)
    except OSError:
        return None
    if file_size < 32:
        return None
    try:
        with open(path, "rb", buffering=_READ_BUFFER_BYTES) as f:
            if f.read(4) != _EBML_MAGIC:
                return None
            ebml_size = _read_vint(f, mask_first=True)
            if ebml_size is None or ebml_size < 0:
                return None
            f.seek(ebml_size, os.SEEK_CUR)

            # Find Segment element (skipping optional Void padding).
            seg_end = file_size
            while f.tell() < file_size:
                eid = _read_vint(f, mask_first=False)
                esize = _read_vint(f, mask_first=True)
                if eid is None or esize is None:
                    return None
                if eid == _ID_SEGMENT:
                    seg_end = file_size if esize < 0 else min(file_size, f.tell() + esize)
                    break
                if eid == _ID_VOID and esize >= 0:
                    f.seek(esize, os.SEEK_CUR)
                    continue
                return None
            else:
                return None

            video_track: Optional[tuple[int, int, int, int]] = None
            ts_scale, seg_duration = 1_000_000, 0.0
            frame_idx = 0
            last_payload: Optional[tuple[int, int]] = None

            def handle_block(block_size: int):
                nonlocal frame_idx, last_payload
                block_start = f.tell()
                block_end = block_start + block_size
                tnum = _read_vint(f, mask_first=True)
                hdr = f.read(3)
                if tnum is None or len(hdr) != 3:
                    return False, None
                payload_offset = f.tell()
                payload_size = block_end - payload_offset
                if payload_size <= 0 or tnum != video_track[0]:
                    f.seek(block_end)
                    return True, None
                if (hdr[2] >> 1) & 0x03:
                    return False, None  # laced block -> fallback to VideoCapture
                if target_index is not None and frame_idx == target_index:
                    frame = _decode_jpeg_at(f, payload_offset, payload_size)
                    return (frame is not None), frame
                last_payload = (payload_offset, payload_size)
                frame_idx += 1
                f.seek(block_end)
                return True, None

            while f.tell() < seg_end:
                eid = _read_vint(f, mask_first=False)
                esize = _read_vint(f, mask_first=True)
                if eid is None or esize is None:
                    break
                if eid == _ID_INFO:
                    if esize <= 0 or esize > _MAX_TRACKS_BYTES:
                        return None
                    ts_scale, seg_duration = _parse_info(f.read(esize))
                    if target_index is None and video_track is not None and seg_duration > 0 and video_track[3] > 0:
                        est = int(round(seg_duration * ts_scale / video_track[3]))
                        if est > 0:
                            return est, video_track[1], video_track[2]
                elif eid == _ID_TRACKS:
                    if esize <= 0 or esize > _MAX_TRACKS_BYTES:
                        return None
                    video_track = _parse_tracks(f.read(esize))
                    if video_track is None:
                        return None
                    if target_index is None and seg_duration > 0 and video_track[3] > 0:
                        est = int(round(seg_duration * ts_scale / video_track[3]))
                        if est > 0:
                            return est, video_track[1], video_track[2]
                elif eid == _ID_CLUSTER:
                    if video_track is None:
                        return None
                    unknown_cluster = esize < 0
                    cluster_end = seg_end if unknown_cluster else min(seg_end, f.tell() + esize)
                    while f.tell() < cluster_end:
                        cpos = f.tell()
                        cid = _read_vint(f, mask_first=False)
                        if cid is None:
                            break
                        if unknown_cluster and cid in _SEGMENT_CHILD_IDS:
                            f.seek(cpos)
                            break
                        csize = _read_vint(f, mask_first=True)
                        if csize is None or csize < 0 or f.tell() + csize > cluster_end:
                            return None
                        if cid == _ID_SIMPLE_BLOCK:
                            ok, frame = handle_block(csize)
                            if not ok:
                                return None
                            if frame is not None:
                                return frame
                        elif cid == _ID_BLOCK_GROUP:
                            bg_end = f.tell() + csize
                            while f.tell() < bg_end:
                                gid = _read_vint(f, mask_first=False)
                                gsize = _read_vint(f, mask_first=True)
                                if gid is None or gsize is None or gsize < 0 or f.tell() + gsize > bg_end:
                                    return None
                                if gid == _ID_BLOCK:
                                    ok, frame = handle_block(gsize)
                                    if not ok:
                                        return None
                                    if frame is not None:
                                        return frame
                                else:
                                    f.seek(gsize, os.SEEK_CUR)
                        else:
                            f.seek(csize, os.SEEK_CUR)
                else:
                    if esize < 0:
                        return None
                    f.seek(esize, os.SEEK_CUR)

            if video_track is None or frame_idx <= 0:
                return None
            if target_index is None:
                return frame_idx, video_track[1], video_track[2]
            if last_payload is not None:
                return _decode_jpeg_at(f, last_payload[0], last_payload[1])
            return None
    except (OSError, ValueError, cv2.error):
        return None


def _probe_mkv_header_fast(path: str) -> Optional[tuple[int, int, int]]:
    """Parse EBML + Segment + Info + Tracks from one 4 KB read when duration is in the header."""
    if os.path.splitext(path)[1].lower() != ".mkv":
        return None
    try:
        with open(path, "rb", buffering=0) as f:
            head = f.read(4096)
    except OSError:
        return None
    if len(head) < 32 or head[:4] != _EBML_MAGIC:
        return None
    buf, end = io.BytesIO(head), len(head)
    buf.seek(4)
    ebml_size = _read_vint(buf, mask_first=True)
    if ebml_size is None or ebml_size < 0 or buf.tell() + ebml_size >= end:
        return None
    buf.seek(ebml_size, os.SEEK_CUR)
    while buf.tell() < end:
        eid = _read_vint(buf, mask_first=False)
        esize = _read_vint(buf, mask_first=True)
        if eid is None or esize is None:
            return None
        if eid == _ID_SEGMENT:
            break
        if eid == _ID_VOID and esize >= 0 and buf.tell() + esize < end:
            buf.seek(esize, os.SEEK_CUR)
            continue
        return None
    else:
        return None
    video_track: Optional[tuple[int, int, int, int]] = None
    ts_scale, seg_duration = 1_000_000, 0.0
    while buf.tell() < end:
        eid = _read_vint(buf, mask_first=False)
        esize = _read_vint(buf, mask_first=True)
        if eid is None or esize is None or esize < 0 or buf.tell() + esize > end:
            return None
        if eid == _ID_INFO:
            ts_scale, seg_duration = _parse_info(buf.read(esize))
        elif eid == _ID_TRACKS:
            video_track = _parse_tracks(buf.read(esize))
            if video_track is None:
                return None
        elif eid == _ID_CLUSTER:
            return None
        else:
            buf.seek(esize, os.SEEK_CUR)
        if video_track is not None and seg_duration > 0 and video_track[3] > 0:
            raw = seg_duration * ts_scale / video_track[3]
            if not math.isfinite(raw):
                return None
            est = int(round(raw))
            return (est, video_track[1], video_track[2]) if est > 0 else None
    return None


def probe_mkv_mjpg(path: str) -> Optional[tuple[int, int, int]]:
    """Fast header-only ``(frame_count, width, height)`` for MJPG ``.mkv`` files, or ``None``."""
    fast = _probe_mkv_header_fast(path)
    return fast if fast is not None else _scan_mkv_mjpg(path, None)


def read_mkv_mjpg_frame(path: str, index: int) -> Optional[np.ndarray]:
    """Read and decode a single MJPG frame from ``.mkv`` by seeking over skipped blocks, or ``None``."""
    return _scan_mkv_mjpg(path, max(0, int(index)))
