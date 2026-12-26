"""EXIF dynamic macro extraction and expansion for text labels and watermarks."""
from __future__ import annotations

import datetime
import functools
import math
import numbers
import os
import re
from typing import Any, Mapping, Optional

from utils.logging_setup import get_logger

logger = get_logger(__name__)

EXIF_MACRO_TOKENS: tuple[str, ...] = (
    "{value}", "{filename}", "{date}", "{date_compact}", "{time}", "{time_short}", "{time_ms}",
    "{datetime}", "{camera}", "{lens}", "{aperture}", "{shutter}", "{iso}", "{focal_length}",
    "{method}", "{frames}",
)
EXIF_MACRO_NAMES: frozenset[str] = frozenset(tok[1:-1] for tok in EXIF_MACRO_TOKENS)
_TOKEN_PATTERN = re.compile(r"\{(" + "|".join(re.escape(tok[1:-1]) for tok in EXIF_MACRO_TOKENS) + r")\}")
_EXIF_SUB_IFD = 0x8769
_EXT_SUFFIX_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,5}$")
_MAYBE_TIMESTAMP_RE = re.compile(r"\d{8}|[Tt]\d{6}|\d{2}[-_.:]\d{2}[-_.:]\d{2}")
_SUBSEC_PART = r"(?:\.(?P<sub_dot>\d{1,6})|_(?P<sub_us>\d{3}|\d{6}))?"
_FULL_TS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})[Tt](?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})" + _SUBSEC_PART + r"[Zz]?(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>[12]\d{3})(?P<dsep>[-_.])(?P<M>\d{2})(?P=dsep)(?P<D>\d{2})[Tt _-]+(?P<h>\d{2})(?P<tsep>[-_.:])(?P<m>\d{2})(?P=tsep)(?P<s>\d{2})" + _SUBSEC_PART + r"[Zz]?(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>[12]\d{3})(?P<dsep>[-_.])(?P<M>\d{2})(?P=dsep)(?P<D>\d{2})[Tt _-](?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})" + _SUBSEC_PART + r"[Zz]?(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})[Tt _-](?P<h>\d{2})(?P<tsep>[-_.:])(?P<m>\d{2})(?P=tsep)(?P<s>\d{2})" + _SUBSEC_PART + r"[Zz]?(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})[_ -](?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})" + _SUBSEC_PART + r"(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})" + _SUBSEC_PART + r"(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?:IMG|DSC|VID|PXL|MOV)(?P<Y>[12]\d{3})(?P<M>\d{2})(?P<D>\d{2})[_ -]?(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})" + _SUBSEC_PART + r"(?![0-9A-Za-z])"),
)
_DATE_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>19\d\d|2[01]\d\d)(?P<dsep>[-_.])(?P<M>\d{2})(?P=dsep)(?P<D>\d{2})(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?P<Y>19\d\d|2[01]\d\d)(?P<M>\d{2})(?P<D>\d{2})(?![0-9A-Za-z])"),
)
_TIME_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![0-9A-Za-z])[Tt](?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})" + _SUBSEC_PART + r"[Zz]?(?![0-9A-Za-z])"),
    re.compile(r"(?<![0-9A-Za-z])(?P<h>\d{2})(?P<tsep>[-_.:])(?P<m>\d{2})(?P=tsep)(?P<s>\d{2})" + _SUBSEC_PART + r"[Zz]?(?![0-9A-Za-z])"),
)
_EXIF_DATETIME_RE = re.compile(r"^(\d{4})[-:](\d{2})[-:](\d{2})(?:[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,6}))?)?")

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

def _format_clock(hour: int, minute: int, second: int, sub: str) -> tuple[str, str]:
    time_s = f"{hour:02d}:{minute:02d}:{second:02d}"
    digits = "".join(ch for ch in sub if ch.isdigit()) if sub else ""
    return time_s, f"{time_s}.{(digits + '000')[:3]}" if digits else time_s

def _overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < s_end and end > s_start for s_start, s_end in spans)

def _basename(filename_or_path: str) -> str:
    return filename_or_path.replace("\\", "/").rsplit("/", 1)[-1].strip()

@functools.lru_cache(maxsize=4096)
def _parse_filename_timestamp_cached(filename_or_path: str) -> tuple[tuple[str, str], ...]:
    name = _basename(filename_or_path)
    stem = _EXT_SUFFIX_RE.sub("", name) if name else ""
    if not stem or _MAYBE_TIMESTAMP_RE.search(stem) is None:
        return ()
    valid_full: list[tuple[int, int, int, int, int, int, int, int, int, str]] = []
    invalid_spans: list[tuple[int, int]] = []
    for pattern in _FULL_TS_PATTERNS:
        for m in pattern.finditer(stem):
            y, mo, d, h, mi, s = (int(m.group(k)) for k in ("Y", "M", "D", "h", "m", "s"))
            if _valid_calendar_date(y, mo, d) and _valid_clock_time(h, mi, s):
                sub = m.group("sub_dot") or m.group("sub_us") or ""
                valid_full.append((m.start("Y"), 0 if sub else 1, -(m.end() - m.start()), y, mo, d, h, mi, s, sub))
            else:
                invalid_spans.append((m.start(), m.end()))
    if valid_full:
        _, _, _, y, mo, d, h, mi, s, sub = min(valid_full)
        date_s = f"{y:04d}-{mo:02d}-{d:02d}"
        time_s, time_ms_s = _format_clock(h, mi, s, sub)
        return (("date", date_s), ("time", time_s), ("time_ms", time_ms_s), ("datetime", f"{date_s} {time_s}"))
    valid_dates: list[tuple[int, int, int, int, int, int, int]] = []
    for pattern in _DATE_ONLY_PATTERNS:
        for m in pattern.finditer(stem):
            if _overlaps_any(m.start(), m.end(), invalid_spans):
                continue
            y, mo, d = int(m.group("Y")), int(m.group("M")), int(m.group("D"))
            if _valid_calendar_date(y, mo, d):
                valid_dates.append((m.start("Y"), -(m.end() - m.start()), m.start(), m.end(), y, mo, d))
            else:
                invalid_spans.append((m.start(), m.end()))
    chosen_date = (f"{min(valid_dates)[4]:04d}-{min(valid_dates)[5]:02d}-{min(valid_dates)[6]:02d}",
                   min(valid_dates)[2], min(valid_dates)[3]) if valid_dates else None
    excluded = invalid_spans + ([(chosen_date[1], chosen_date[2])] if chosen_date else [])
    valid_times: list[tuple[int, int, int, int, int, int, str]] = []
    for pattern in _TIME_ONLY_PATTERNS:
        for m in pattern.finditer(stem):
            if _overlaps_any(m.start(), m.end(), excluded):
                continue
            h, mi, s = int(m.group("h")), int(m.group("m")), int(m.group("s"))
            if _valid_clock_time(h, mi, s):
                sub = m.group("sub_dot") or m.group("sub_us") or ""
                valid_times.append((m.start("h"), 0 if sub else 1, -(m.end() - m.start()), h, mi, s, sub))
    chosen_time = _format_clock(*min(valid_times)[3:]) if valid_times else None
    result: list[tuple[str, str]] = []
    if chosen_date is not None:
        result.append(("date", chosen_date[0]))
    if chosen_time is not None:
        result.extend((("time", chosen_time[0]), ("time_ms", chosen_time[1])))
    if chosen_date is not None and chosen_time is not None:
        result.append(("datetime", f"{chosen_date[0]} {chosen_time[0]}"))
    return tuple(result)

def parse_filename_timestamp(filename_or_path: Any) -> dict[str, str]:
    """Extract strictly validated date/time fields from a filename or path."""
    if not filename_or_path:
        return {}
    try:
        text = os.fspath(filename_or_path)
    except TypeError:
        text = str(filename_or_path)
    return dict(_parse_filename_timestamp_cached(text)) if isinstance(text, str) and text.strip() else {}

def _split_exif_date_time(date_text: str, subsec_raw: Any = None) -> tuple[str, str, str]:
    match = _EXIF_DATETIME_RE.match(_clean_text(date_text))
    if not match or match.group(4) is None:
        return "", "", ""
    y, mo, d, h, mi, s = (int(match.group(i)) for i in range(1, 7))
    if not (_valid_calendar_date(y, mo, d) and _valid_clock_time(h, mi, s)):
        return "", "", ""
    time_part, time_ms_part = _format_clock(h, mi, s, _clean_text(subsec_raw) or (match.group(7) or ""))
    return time_part, time_ms_part, f"{y:04d}-{mo:02d}-{d:02d} {time_part}"

def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8", errors="ignore")
        except Exception:
            logger.debug("EXIF text field decode failed", exc_info=True)
            return ""
    return str(value).replace("\x00", "").strip()

def _divide_pair(num_raw: Any, den_raw: Any) -> Optional[float]:
    try:
        num, den = float(num_raw), float(den_raw)
        if den == 0:
            return None
        val = num / den
        return val if math.isfinite(val) else None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None

def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, numbers.Real):
        return _divide_pair(value, 1.0)
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return _divide_pair(value[0], value[1])
    if isinstance(value, str):
        text = value.strip()
        return _divide_pair(*text.split("/", 1)) if "/" in text else _divide_pair(text, 1.0)
    return None

def _format_date(raw: Any) -> str:
    text = _clean_text(raw)
    if not text:
        return ""
    m = re.match(r"^(\d{4}):(\d{2}):(\d{2})(.*)$", text)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}{m.group(4)}" if m else text

def _format_camera(make: Any, model: Any) -> str:
    make_s, model_s = _clean_text(make), _clean_text(model)
    if make_s and model_s:
        return model_s if model_s.casefold().startswith(make_s.casefold()) else f"{make_s} {model_s}"
    return model_s or make_s

def _format_tagged_num(raw: Any, already_tagged, fmt_str, fmt_num) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        text = _clean_text(raw)
        if not text or already_tagged(text):
            return text
        return fmt_str(text)
    num = _to_float(raw)
    return fmt_num(num) if num is not None and num > 0 else ""

def _format_aperture(raw: Any) -> str:
    return _format_tagged_num(
        raw, lambda t: t.lower().startswith("f/"),
        lambda t: f"f/{n:g}" if (n := _to_float(t)) is not None and n > 0 else t,
        lambda n: f"f/{round(n, 2):g}")

def _format_shutter(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        text = _clean_text(raw)
        if not text or text.endswith(("s", "S")):
            return text
        if (num := _to_float(text)) is None:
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
    from fractions import Fraction
    frac = Fraction(num).limit_denominator(10000)
    return f"{frac.numerator}/{frac.denominator}s"

def _format_iso(raw: Any) -> str:
    if isinstance(raw, (tuple, list)):
        raw = raw[0] if raw else None
    return _format_tagged_num(
        raw, lambda t: t.upper().startswith("ISO"),
        lambda t: f"ISO {t}" if t.isdigit() else t,
        lambda n: f"ISO {int(round(n))}")

def _format_focal_length(raw: Any) -> str:
    return _format_tagged_num(
        raw, lambda t: t.lower().endswith("mm"),
        lambda t: f"{round(n, 1):g}mm" if (n := _to_float(t)) is not None and n > 0 else t,
        lambda n: f"{round(n, 1):g}mm")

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
        return f"{clock.hour:02d}:{clock.minute:02d}"
    except ValueError:
        return ""

_TIMESTAMP_DISPLAYS = {"date_compact": ("date", _compact_date), "time_short": ("time", _short_time)}

def _apply_filename_metadata(meta: dict[str, str], filename: str, extract_time: bool) -> None:
    if not filename:
        return
    meta["source_basename"] = _basename(_clean_text(filename))
    if extract_time:
        for key, value in parse_filename_timestamp(filename).items():
            if key != "date" or key not in meta:
                meta[key] = value

def extract_exif_metadata(
    exif_bytes: bytes = b"", *, method: str = "", frames: Optional[int] = None,
    filename: str = "", extract_time_from_filename: bool = True,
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
            date_s, subsec_raw = "", None
            for cand_date, cand_subsec in ((sub.get(36867), sub.get(37521)),
                                           (sub.get(36868), sub.get(37522)),
                                           (exif.get(306), sub.get(37520))):
                if (formatted_date := _format_date(cand_date)):
                    date_s, subsec_raw = formatted_date, cand_subsec
                    break
            if date_s:
                meta["date"] = date_s
                exif_time, exif_time_ms, exif_dt = _split_exif_date_time(date_s, subsec_raw)
                for k, v in (("time", exif_time), ("time_ms", exif_time_ms), ("datetime", exif_dt)):
                    if v:
                        meta[k] = v
            fnumber = sub.get(33437)
            if fnumber is None and sub.get(37378) is not None and (av := _to_float(sub.get(37378))) is not None:
                fnumber = 2.0 ** (av / 2.0)
            iso_raw = next((sub.get(tag) for tag in (34855, 34867, 34866) if sub.get(tag) is not None), None)
            for k, v in (
                ("camera", _format_camera(exif.get(271), exif.get(272))),
                ("lens", _clean_text(sub.get(42036) or sub.get(42035))),
                ("aperture", _format_aperture(fnumber)), ("shutter", _format_shutter(sub.get(33434))),
                ("iso", _format_iso(iso_raw)), ("focal_length", _format_focal_length(sub.get(37386))),
            ):
                if v:
                    meta[k] = v
        except Exception:
            logger.debug("EXIF sub-IFD metadata extraction failed", exc_info=True)
    _apply_filename_metadata(meta, filename, extract_time_from_filename)
    for k, v in (("method", _clean_text(method)),
                 ("frames", _format_frames(frames) if frames is not None else "")):
        if v:
            meta[k] = v
    return meta

def has_exif_macros(template: str) -> bool:
    """Return True when ``template`` contains at least one supported EXIF macro."""
    return bool(template and _TOKEN_PATTERN.search(template))

def expand_exif_macros(
    template: str, exif_meta: Optional[Mapping[str, Any] | bytes] = None, *,
    value: Any = None, filename: str = "", extract_time_from_filename: bool = True,
) -> str:
    """Expand dynamic EXIF, filename-timestamp, and render macros in ``template``."""
    if not template:
        return ""
    if not _TOKEN_PATTERN.search(template):
        return template
    if isinstance(exif_meta, (bytes, bytearray)):
        source: Mapping[str, Any] = extract_exif_metadata(
            bytes(exif_meta), filename=filename, extract_time_from_filename=extract_time_from_filename)
        fn_applied = True
    elif isinstance(exif_meta, Mapping):
        source, fn_applied = exif_meta, False
    else:
        source, fn_applied = {}, False
    camera_val = source.get("camera") or (
        _format_camera(source.get("make"), source.get("model"))
        if (source.get("make") or source.get("model")) else "")
    raw_date = _format_date(source.get("date"))
    exif_time, exif_time_ms, exif_dt = _split_exif_date_time(raw_date)
    explicit_time = _clean_text(source.get("time"))
    time_val = explicit_time or exif_time
    time_ms_val = _clean_text(source.get("time_ms")) or explicit_time or exif_time_ms or exif_time
    datetime_val = _clean_text(source.get("datetime")) or exif_dt
    date_val = raw_date or datetime_val
    if extract_time_from_filename and not fn_applied:
        if (fn_candidate := _clean_text(filename) or _clean_text(source.get("filename"))):
            fn_ts = parse_filename_timestamp(fn_candidate)
            time_val = fn_ts.get("time", time_val)
            time_ms_val = fn_ts.get("time_ms", time_ms_val)
            datetime_val = fn_ts.get("datetime", datetime_val)
            if "date" in fn_ts and not raw_date:
                date_val = fn_ts["date"]
    resolved = {
        "value": _format_value(value if value is not None else source.get("value")),
        "date": date_val, "time": time_val, "time_ms": time_ms_val, "datetime": datetime_val,
        "camera": _clean_text(camera_val),
        "lens": _clean_text(source.get("lens") or source.get("lens_model")),
        "aperture": _format_aperture(source["aperture"] if "aperture" in source else source.get("fnumber")),
        "shutter": _format_shutter(source["shutter"] if "shutter" in source else source.get("exposure")),
        "iso": _format_iso(source.get("iso")),
        "focal_length": _format_focal_length(
            source["focal_length"] if "focal_length" in source else source.get("focal")),
        "method": _clean_text(source.get("method")), "frames": _format_frames(source.get("frames")),
    }

    def replace_token(match: re.Match) -> str:
        name = match.group(1)
        if (text := resolved.get(name)) is not None:
            return text
        if name == "filename":
            text = (_basename(_clean_text(filename)) if filename
                    else _clean_text(source.get("source_basename")) or _basename(_clean_text(source.get("filename"))))
        else:
            base, formatter = _TIMESTAMP_DISPLAYS[name]
            text = formatter(resolved[base])
        resolved[name] = text
        return text

    return _TOKEN_PATTERN.sub(replace_token, template)
