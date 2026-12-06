"""EXIF dynamic macro extraction and expansion for text labels and watermarks.

Supported tokens:
  ``{value}``, ``{filename}``, ``{date}``, ``{date_compact}``, ``{time}``,
  ``{time_short}``, ``{time_ms}``, ``{datetime}``, ``{camera}``, ``{lens}``,
  ``{aperture}``, ``{shutter}``, ``{iso}``, ``{focal_length}``, ``{method}``, ``{frames}``
"""
from __future__ import annotations

import datetime
import functools
import math
import numbers
import os
import re
from fractions import Fraction
from typing import Any, Mapping, Optional

EXIF_MACRO_TOKENS: tuple[str, ...] = (
    "{value}",
    "{filename}",
    "{date}",
    "{date_compact}",
    "{time}",
    "{time_short}",
    "{time_ms}",
    "{datetime}",
    "{camera}",
    "{lens}",
    "{aperture}",
    "{shutter}",
    "{iso}",
    "{focal_length}",
    "{method}",
    "{frames}",
)

EXIF_MACRO_NAMES: frozenset[str] = frozenset(tok[1:-1] for tok in EXIF_MACRO_TOKENS)

_TOKEN_PATTERN = re.compile(
    r"\{(" + "|".join(re.escape(tok[1:-1]) for tok in EXIF_MACRO_TOKENS) + r")\}"
)

_EXIF_SUB_IFD = 0x8769

# Strip common alphabetic file extensions without touching numeric suffixes
# such as ".343" (subseconds) or ".34" (dot-separated seconds).
_EXT_SUFFIX_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,5}$")

# Fast C-level prefilter: every supported date/time pattern contains at least
# an 8-digit block (YYYYMMDD), a T-prefixed 6-digit clock (THHMMSS), or a
# separated XX-XX-XX triplet (YY-MM-DD / HH-MM-SS). Rejecting untimestamped
# stems in one pass keeps 4,000+ frame stack scans to a few milliseconds.
_MAYBE_TIMESTAMP_RE = re.compile(r"\d{8}|[Tt]\d{6}|\d{2}[-_.:]\d{2}[-_.:]\d{2}")

_SUBSEC_PART = r"(?:\.(?P<sub_dot>\d{1,6})|_(?P<sub_us>\d{3}|\d{6}))?"

# Full date+time patterns (strictly bounded against hex hashes and numeric IDs).
# Year captures 1000-2999 and is strictly validated against 1900-2199 so
# out-of-range full timestamps (e.g. 1899-12-31_12-00-00) taint their span
# without mistaking zero-padded numeric counters (e.g. 00001234_13-36-34) for dates.
_FULL_TS_PATTERNS: tuple[re.Pattern[str], ...] = (
    # ISO compact with T: 20261203T133634, 20261203T133634_343487, 20261203T133634.343, 20261203T133634Z
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})"
        r"[Tt]"
        r"(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"[Zz]?(?![0-9A-Za-z])"
    ),
    # ISO separated date + separated time:
    # 2026-12-03_13-36-34, 2026-12-03 13.36.34, 2026-12-03T13-36-34,
    # 2026_12_03_13_36_34, 2026.12.03_13.36.34 (+ optional .fff/_fff/_ffffff)
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>[12]\d{3})(?P<dsep>[-_.])(?P<M>\d{2})(?P=dsep)(?P<D>\d{2})"
        r"[Tt _-]+"
        r"(?P<h>\d{2})(?P<tsep>[-_.:])(?P<m>\d{2})(?P=tsep)(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"[Zz]?(?![0-9A-Za-z])"
    ),
    # Separated date + compact time: 2026-12-03_133634, 2026-12-03T133634
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>[12]\d{3})(?P<dsep>[-_.])(?P<M>\d{2})(?P=dsep)(?P<D>\d{2})"
        r"[Tt _-]"
        r"(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"[Zz]?(?![0-9A-Za-z])"
    ),
    # Compact date + separated time: 20261203_13-36-34, 20261203T13-36-34
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})"
        r"[Tt _-]"
        r"(?P<h>\d{2})(?P<tsep>[-_.:])(?P<m>\d{2})(?P=tsep)(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"[Zz]?(?![0-9A-Za-z])"
    ),
    # Camera/phone compact with separator: IMG_20261203_133634, DSC_20261203-133634, 20261203_133634
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})"
        r"[_ -]"
        r"(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"(?![0-9A-Za-z])"
    ),
    # Compact 14-digit YYYYMMDDHHMMSS: 20261203133634
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})"
        r"(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"(?![0-9A-Za-z])"
    ),
    # Camera prefix without separator: IMG20261203133634, IMG20261203_133634
    re.compile(
        r"(?<![0-9A-Za-z])(?:IMG|DSC|VID|PXL|MOV)"
        r"(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})"
        r"[_ -]?"
        r"(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"(?![0-9A-Za-z])"
    ),
)

_DATE_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Separated date: 2026-12-03, 2026_12_03, 2026.12.03
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>19\d\d|2[01]\d\d)(?P<dsep>[-_.])(?P<M>\d{2})(?P=dsep)(?P<D>\d{2})"
        r"(?![0-9A-Za-z])"
    ),
    # Compact 8-digit date: 20261203
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<Y>19\d\d|2[01]\d\d)(?P<M>\d{2})(?P<D>\d{2})"
        r"(?![0-9A-Za-z])"
    ),
)

_TIME_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # T-prefixed compact time: T133634, T133634_343487, T133634.343Z
    re.compile(
        r"(?<![0-9A-Za-z])[Tt]"
        r"(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"[Zz]?(?![0-9A-Za-z])"
    ),
    # Separated time: 13-36-34, 13_36_34, 13.36.34, 13:36:34
    re.compile(
        r"(?<![0-9A-Za-z])"
        r"(?P<h>\d{2})(?P<tsep>[-_.:])(?P<m>\d{2})(?P=tsep)(?P<s>\d{2})"
        + _SUBSEC_PART
        + r"[Zz]?(?![0-9A-Za-z])"
    ),
)

_EXIF_DATETIME_RE = re.compile(
    r"^(\d{4})[-:](\d{2})[-:](\d{2})(?:[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?)?"
)


def _valid_calendar_date(year: int, month: int, day: int) -> bool:
    if not (1900 <= year <= 2199 and 1 <= month <= 12 and 1 <= day <= 31):
        return False
    try:
        datetime.date(year, month, day)
        return True
    except ValueError:
        return False


def _valid_clock_time(hour: int, minute: int, second: int) -> bool:
    return 0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59


def _format_subsec_ms(sub: Optional[str]) -> str:
    if not sub:
        return ""
    digits = "".join(ch for ch in sub if ch.isdigit())
    if not digits:
        return ""
    return (digits + "000")[:3]


def _overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < s_end and end > s_start for s_start, s_end in spans)


def _basename(filename_or_path: str) -> str:
    return filename_or_path.replace("\\", "/").rsplit("/", 1)[-1].strip()


def _basename_stem(filename_or_path: str) -> str:
    name = _basename(filename_or_path)
    if not name:
        return ""
    return _EXT_SUFFIX_RE.sub("", name)


@functools.lru_cache(maxsize=4096)
def _parse_filename_timestamp_cached(filename_or_path: str) -> tuple[tuple[str, str], ...]:
    stem = _basename_stem(filename_or_path)
    if not stem or _MAYBE_TIMESTAMP_RE.search(stem) is None:
        return ()

    valid_full: list[tuple[int, int, int, int, int, int, int, int, int, str]] = []
    invalid_spans: list[tuple[int, int]] = []

    for pattern in _FULL_TS_PATTERNS:
        for match in pattern.finditer(stem):
            year = int(match.group("Y"))
            month = int(match.group("M"))
            day = int(match.group("D"))
            hour = int(match.group("h"))
            minute = int(match.group("m"))
            second = int(match.group("s"))
            if _valid_calendar_date(year, month, day) and _valid_clock_time(hour, minute, second):
                sub = match.group("sub_dot") or match.group("sub_us") or ""
                valid_full.append((
                    match.start("Y"),
                    0 if sub else 1,
                    -(match.end() - match.start()),
                    year, month, day, hour, minute, second, sub,
                ))
            else:
                invalid_spans.append((match.start(), match.end()))

    if valid_full:
        valid_full.sort()
        _, _, _, year, month, day, hour, minute, second, sub = valid_full[0]
        date_s = f"{year:04d}-{month:02d}-{day:02d}"
        time_s = f"{hour:02d}:{minute:02d}:{second:02d}"
        ms = _format_subsec_ms(sub)
        time_ms_s = f"{time_s}.{ms}" if ms else time_s
        return (
            ("date", date_s),
            ("time", time_s),
            ("time_ms", time_ms_s),
            ("datetime", f"{date_s} {time_s}"),
        )

    # Fallback: date-only and/or time-only tokens outside rejected full spans.
    valid_dates: list[tuple[int, int, int, int, int, int, int]] = []
    for pattern in _DATE_ONLY_PATTERNS:
        for match in pattern.finditer(stem):
            s_start, s_end = match.start(), match.end()
            if _overlaps_any(s_start, s_end, invalid_spans):
                continue
            year = int(match.group("Y"))
            month = int(match.group("M"))
            day = int(match.group("D"))
            if _valid_calendar_date(year, month, day):
                valid_dates.append((match.start("Y"), -(s_end - s_start), s_start, s_end, year, month, day))
            else:
                invalid_spans.append((s_start, s_end))

    chosen_date: Optional[tuple[str, int, int]] = None
    if valid_dates:
        valid_dates.sort()
        _, _, d_start, d_end, year, month, day = valid_dates[0]
        chosen_date = (f"{year:04d}-{month:02d}-{day:02d}", d_start, d_end)

    excluded_for_time = list(invalid_spans)
    if chosen_date is not None:
        excluded_for_time.append((chosen_date[1], chosen_date[2]))

    valid_times: list[tuple[int, int, int, int, int, int, str]] = []
    for pattern in _TIME_ONLY_PATTERNS:
        for match in pattern.finditer(stem):
            s_start, s_end = match.start(), match.end()
            if _overlaps_any(s_start, s_end, excluded_for_time):
                continue
            hour = int(match.group("h"))
            minute = int(match.group("m"))
            second = int(match.group("s"))
            if _valid_clock_time(hour, minute, second):
                sub = match.group("sub_dot") or match.group("sub_us") or ""
                valid_times.append((
                    match.start("h"),
                    0 if sub else 1,
                    -(s_end - s_start),
                    hour, minute, second, sub,
                ))

    chosen_time: Optional[tuple[str, str]] = None
    if valid_times:
        valid_times.sort()
        _, _, _, hour, minute, second, sub = valid_times[0]
        time_s = f"{hour:02d}:{minute:02d}:{second:02d}"
        ms = _format_subsec_ms(sub)
        chosen_time = (time_s, f"{time_s}.{ms}" if ms else time_s)

    result: list[tuple[str, str]] = []
    if chosen_date is not None:
        result.append(("date", chosen_date[0]))
    if chosen_time is not None:
        result.append(("time", chosen_time[0]))
        result.append(("time_ms", chosen_time[1]))
    if chosen_date is not None and chosen_time is not None:
        result.append(("datetime", f"{chosen_date[0]} {chosen_time[0]}"))
    return tuple(result)


def parse_filename_timestamp(filename_or_path: Any) -> dict[str, str]:
    """Extract strictly validated date/time fields from a filename or path.

    Returns a dictionary containing any detected subset of ``date``, ``time``,
    ``time_ms``, and ``datetime``. Results are LRU-cached by input string.
    """
    if not filename_or_path:
        return {}
    try:
        text = os.fspath(filename_or_path)
    except TypeError:
        text = str(filename_or_path)
    if not isinstance(text, str) or not text.strip():
        return {}
    return dict(_parse_filename_timestamp_cached(text))


def _split_exif_date_time(date_text: str, subsec_raw: Any = None) -> tuple[str, str, str]:
    """Derive ``(time, time_ms, datetime)`` from a normalized EXIF date string."""
    match = _EXIF_DATETIME_RE.match(_clean_text(date_text))
    if not match:
        return "", "", ""
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not _valid_calendar_date(year, month, day):
        return "", "", ""
    if match.group(4) is None:
        return "", "", ""
    hour, minute, second = int(match.group(4)), int(match.group(5)), int(match.group(6))
    if not _valid_clock_time(hour, minute, second):
        return "", "", ""
    date_part = f"{year:04d}-{month:02d}-{day:02d}"
    time_part = f"{hour:02d}:{minute:02d}:{second:02d}"
    sub_str = _clean_text(subsec_raw) or (match.group(7) or "")
    ms = _format_subsec_ms(sub_str)
    time_ms_part = f"{time_part}.{ms}" if ms else time_part
    return time_part, time_ms_part, f"{date_part} {time_part}"


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8", errors="ignore")
        except Exception:
            return ""
    text = str(value).replace("\x00", "").strip()
    return text


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        try:
            f = float(value)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return None
        return f if math.isfinite(f) else None
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            num, den = float(value[0]), float(value[1])
            if den == 0:
                return None
            f = num / den
            return f if math.isfinite(f) else None
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if "/" in text:
            parts = text.split("/", 1)
            try:
                num, den = float(parts[0]), float(parts[1])
                if den != 0:
                    f = num / den
                    return f if math.isfinite(f) else None
            except (TypeError, ValueError, ZeroDivisionError):
                return None
        try:
            f = float(text)
            return f if math.isfinite(f) else None
        except (TypeError, ValueError):
            return None
    return None


def _format_date(raw: Any) -> str:
    text = _clean_text(raw)
    if not text:
        return ""
    # EXIF uses "YYYY:MM:DD HH:MM:SS" -> format cleanly as "YYYY-MM-DD HH:MM:SS"
    match = re.match(r"^(\d{4}):(\d{2}):(\d{2})(.*)$", text)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}{match.group(4)}"
    return text


def _format_camera(make: Any, model: Any) -> str:
    make_s = _clean_text(make)
    model_s = _clean_text(model)
    if make_s and model_s:
        if model_s.casefold().startswith(make_s.casefold()):
            return model_s
        return f"{make_s} {model_s}"
    return model_s or make_s


def _format_aperture(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        text = _clean_text(raw)
        if not text:
            return ""
        if text.lower().startswith("f/"):
            return text
        num = _to_float(text)
        return f"f/{num:g}" if num is not None and num > 0 else text
    num = _to_float(raw)
    if num is None or num <= 0:
        return ""
    return f"f/{round(num, 2):g}"


def _format_shutter(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        text = _clean_text(raw)
        if not text:
            return ""
        if text.endswith("s") or text.endswith("S"):
            return text
        num = _to_float(text)
        if num is None:
            return text
        raw = num
    num = _to_float(raw)
    if num is None or num <= 0:
        return ""
    if num >= 1.0:
        return f"{round(num, 2):g}s"
    inv = 1.0 / num
    if abs(inv - round(inv)) < 0.02 * inv and round(inv) >= 2:
        return f"1/{int(round(inv))}s"
    frac = Fraction(num).limit_denominator(10000)
    return f"{frac.numerator}/{frac.denominator}s"


def _format_iso(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, (tuple, list)):
        raw = raw[0] if raw else None
    if isinstance(raw, str):
        text = _clean_text(raw)
        if not text:
            return ""
        if text.upper().startswith("ISO"):
            return text
        if text.isdigit():
            return f"ISO {text}"
        return text
    num = _to_float(raw)
    if num is None or num <= 0:
        return ""
    return f"ISO {int(round(num))}"


def _format_focal_length(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        text = _clean_text(raw)
        if not text:
            return ""
        if text.lower().endswith("mm"):
            return text
        num = _to_float(text)
        return f"{round(num, 1):g}mm" if num is not None and num > 0 else text
    num = _to_float(raw)
    if num is None or num <= 0:
        return ""
    return f"{round(num, 1):g}mm"


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, numbers.Real):
        try:
            f = float(value)
            if math.isfinite(f) and abs(f - round(f)) < 1e-9:
                return str(int(round(f)))
        except (TypeError, ValueError, OverflowError):
            pass
    return str(value)


def _format_frames(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, numbers.Real) and not isinstance(raw, bool):
        try:
            return str(int(round(float(raw))))
        except (TypeError, ValueError, OverflowError):
            return ""
    return _clean_text(raw)


def _compact_date(value: str) -> str:
    try:
        return datetime.date.fromisoformat(value[:10]).isoformat().replace("-", "")
    except ValueError:
        return ""


def _short_time(value: str) -> str:
    try:
        clock = datetime.time.fromisoformat(value)
    except ValueError:
        return ""
    return f"{clock.hour:02d}:{clock.minute:02d}"


_TIMESTAMP_DISPLAYS = {
    "date_compact": ("date", _compact_date),
    "time_short": ("time", _short_time),
}


def _apply_filename_metadata(meta: dict[str, str], filename: str, extract_time: bool) -> None:
    if not filename:
        return
    meta["source_basename"] = _basename(_clean_text(filename))
    if extract_time:
        for key, value in parse_filename_timestamp(filename).items():
            if key != "date" or key not in meta:
                meta[key] = value


def extract_exif_metadata(
    exif_bytes: bytes = b"",
    *,
    method: str = "",
    frames: Optional[int] = None,
    filename: str = "",
    extract_time_from_filename: bool = True,
) -> dict[str, str]:
    """Parse raw EXIF bytes (and optional filename timestamp) into macro metadata."""
    meta: dict[str, str] = {}
    if exif_bytes:
        try:
            from PIL import Image

            exif = Image.Exif()
            exif.load(bytes(exif_bytes))
            nested = exif.get(_EXIF_SUB_IFD)
            if isinstance(nested, dict):
                sub = dict(nested)
            else:
                try:
                    sub = dict(exif.get_ifd(_EXIF_SUB_IFD))
                except Exception:
                    sub = {}

            date_s = ""
            subsec_raw = None
            for candidate_date, candidate_subsec in (
                (sub.get(36867), sub.get(37521)),
                (sub.get(36868), sub.get(37522)),
                (exif.get(306), sub.get(37520)),
            ):
                formatted_date = _format_date(candidate_date)
                if formatted_date:
                    date_s = formatted_date
                    subsec_raw = candidate_subsec
                    break
            if date_s:
                meta["date"] = date_s
                exif_time, exif_time_ms, exif_dt = _split_exif_date_time(date_s, subsec_raw)
                if exif_time:
                    meta["time"] = exif_time
                if exif_time_ms:
                    meta["time_ms"] = exif_time_ms
                if exif_dt:
                    meta["datetime"] = exif_dt

            camera_s = _format_camera(exif.get(271), exif.get(272))
            if camera_s:
                meta["camera"] = camera_s

            lens_s = _clean_text(sub.get(42036) or sub.get(42035))
            if lens_s:
                meta["lens"] = lens_s

            fnumber = sub.get(33437)
            if fnumber is None and sub.get(37378) is not None:
                av = _to_float(sub.get(37378))
                if av is not None:
                    fnumber = 2.0 ** (av / 2.0)
            aperture_s = _format_aperture(fnumber)
            if aperture_s:
                meta["aperture"] = aperture_s

            shutter_s = _format_shutter(sub.get(33434))
            if shutter_s:
                meta["shutter"] = shutter_s

            iso_raw = sub.get(34855)
            if iso_raw is None:
                iso_raw = sub.get(34867)
            if iso_raw is None:
                iso_raw = sub.get(34866)
            iso_s = _format_iso(iso_raw)
            if iso_s:
                meta["iso"] = iso_s

            focal_s = _format_focal_length(sub.get(37386))
            if focal_s:
                meta["focal_length"] = focal_s
        except Exception:
            pass

    _apply_filename_metadata(meta, filename, extract_time_from_filename)

    method_s = _clean_text(method)
    if method_s:
        meta["method"] = method_s
    if frames is not None:
        frames_s = _format_frames(frames)
        if frames_s:
            meta["frames"] = frames_s
    return meta


def has_exif_macros(template: str) -> bool:
    """Return True when ``template`` contains at least one supported EXIF macro."""
    return bool(template and _TOKEN_PATTERN.search(template))


def expand_exif_macros(
    template: str,
    exif_meta: Optional[Mapping[str, Any] | bytes] = None,
    *,
    value: Any = None,
    filename: str = "",
    extract_time_from_filename: bool = True,
) -> str:
    """Expand dynamic EXIF, filename-timestamp, and render macros in ``template``.

    See ``EXIF_MACRO_TOKENS`` for available tokens. Missing tags expand to an
    empty string. The filename token is independent of timestamp extraction.
    """
    if not template:
        return ""
    if not _TOKEN_PATTERN.search(template):
        return template

    if isinstance(exif_meta, (bytes, bytearray)):
        source: Mapping[str, Any] = extract_exif_metadata(
            bytes(exif_meta),
            filename=filename,
            extract_time_from_filename=extract_time_from_filename,
        )
        fn_applied = True
    elif isinstance(exif_meta, Mapping):
        source = exif_meta
        fn_applied = False
    else:
        source = {}
        fn_applied = False

    camera_val = source.get("camera")
    if not camera_val and (source.get("make") or source.get("model")):
        camera_val = _format_camera(source.get("make"), source.get("model"))

    raw_date = _format_date(source.get("date"))
    exif_time, exif_time_ms, exif_dt = _split_exif_date_time(raw_date)
    explicit_time = _clean_text(source.get("time"))
    time_val = explicit_time or exif_time
    time_ms_val = _clean_text(source.get("time_ms")) or explicit_time or exif_time_ms or exif_time
    datetime_val = _clean_text(source.get("datetime")) or exif_dt
    date_val = raw_date or datetime_val

    if extract_time_from_filename and not fn_applied:
        fn_candidate = _clean_text(filename) or _clean_text(source.get("filename"))
        if fn_candidate:
            fn_ts = parse_filename_timestamp(fn_candidate)
            if fn_ts:
                if "time" in fn_ts:
                    time_val = fn_ts["time"]
                if "time_ms" in fn_ts:
                    time_ms_val = fn_ts["time_ms"]
                if "datetime" in fn_ts:
                    datetime_val = fn_ts["datetime"]
                if "date" in fn_ts and not raw_date:
                    date_val = fn_ts["date"]

    resolved = {
        "value": _format_value(value if value is not None else source.get("value")),
        "date": date_val,
        "time": time_val,
        "time_ms": time_ms_val,
        "datetime": datetime_val,
        "camera": _clean_text(camera_val),
        "lens": _clean_text(source.get("lens") or source.get("lens_model")),
        "aperture": _format_aperture(source.get("aperture") if "aperture" in source else source.get("fnumber")),
        "shutter": _format_shutter(source.get("shutter") if "shutter" in source else source.get("exposure")),
        "iso": _format_iso(source.get("iso")),
        "focal_length": _format_focal_length(
            source.get("focal_length") if "focal_length" in source else source.get("focal")
        ),
        "method": _clean_text(source.get("method")),
        "frames": _format_frames(source.get("frames")),
    }

    def replace_token(match: re.Match) -> str:
        name = match.group(1)
        text = resolved.get(name)
        if text is not None:
            return text
        if name == "filename":
            if filename:
                text = _basename(_clean_text(filename))
            else:
                text = (_clean_text(source.get("source_basename"))
                        or _basename(_clean_text(source.get("filename"))))
        else:
            base, formatter = _TIMESTAMP_DISPLAYS[name]
            text = formatter(resolved[base])
        resolved[name] = text
        return text

    return _TOKEN_PATTERN.sub(replace_token, template)
