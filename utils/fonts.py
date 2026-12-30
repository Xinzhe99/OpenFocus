"""System-font resolution shared by labels and scale bars."""
from __future__ import annotations

from functools import lru_cache
from itertools import chain
import os
import sys
from typing import Dict, List, Optional, Tuple

from utils.logging_setup import get_logger

_logger = get_logger(__name__)

_FALLBACK_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
)
# Looked up by name when no fixed path matches: Linux distributions install the
# same fonts into different folders.
_CJK_FAMILIES = (
    "Noto Sans CJK SC", "Noto Sans SC", "Source Han Sans SC", "Source Han Sans CN",
    "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Droid Sans Fallback",
    "Noto Sans CJK JP", "Noto Sans JP", "Noto Sans CJK KR", "Noto Sans KR",
)
_FONT_SUFFIXES = (".ttf", ".ttc", ".otf")
_MAX_SCANNED_FONTS = 5000
_font_cache: Dict[tuple, Tuple[Optional[object], str]] = {}
_family_index: Optional[Dict[str, dict]] = None


def default_annotation_font_size(width: int, height: int) -> int:
    """Pick a readable annotation size in working image pixels."""
    return max(10, round(min(width, height) / 30))


def _font_dirs() -> List[str]:
    if sys.platform.startswith("win"):
        windir = os.environ.get("WINDIR", r"C:\Windows")
        dirs = [os.path.join(windir, "Fonts")]
        if local := os.environ.get("LOCALAPPDATA"):
            dirs.append(os.path.join(local, "Microsoft", "Windows", "Fonts"))
    elif sys.platform == "darwin":
        dirs = ["/System/Library/Fonts", "/Library/Fonts", os.path.expanduser("~/Library/Fonts")]
    else:
        dirs = ["/usr/share/fonts", "/usr/local/share/fonts",
                os.path.expanduser("~/.fonts"), os.path.expanduser("~/.local/share/fonts")]
    return [d for d in dirs if os.path.isdir(d)]


def _pil_font():
    try:
        from PIL import ImageFont
        return ImageFont
    except Exception:
        _logger.debug("PIL ImageFont import failed", exc_info=True)
        return None


def _iter_font_files():
    seen = set()
    for root in _font_dirs():
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not os.path.islink(os.path.join(directory, d)))
            for name in sorted(files):
                if not name.lower().endswith(_FONT_SUFFIXES):
                    continue
                path = os.path.join(directory, name)
                canonical = os.path.realpath(path)
                if canonical not in seen and os.path.isfile(path):
                    seen.add(canonical)
                    yield path, name


def _open_face(image_font, path, size, bold, index=0):
    """Open a face; a variable font may default to its thinnest weight, so pick the style."""
    face = image_font.truetype(path, size, index=index)
    try:
        face.set_variation_by_name("Bold" if bold else "Regular")
    except (NotImplementedError, OSError, ValueError):
        pass  # not a variable font, or one without a style of that name
    return face


def _scan_family_index() -> Dict[str, dict]:
    """Index installed faces recursively without following directory symlinks."""
    global _family_index
    if _family_index is not None:
        return _family_index
    index: Dict[str, dict] = {}
    image_font = _pil_font()
    if image_font is not None:
        for scanned, (path, name) in enumerate(_iter_font_files()):
            if scanned >= _MAX_SCANNED_FONTS:
                break
            for face_index in range(64 if name.lower().endswith('.ttc') else 1):
                try:
                    face = image_font.truetype(path, 12, index=face_index)
                    family, style = face.getname()
                except Exception:
                    break
                if not (key := (family or '').strip().lower()):
                    continue
                style = (style or '').lower()
                preferred = style in ('regular', 'normal', 'roman', 'book', 'bold')
                rank = ('italic' in style or 'oblique' in style, not preferred, path, face_index)
                index.setdefault(key, {}).setdefault('bold' in style, []).append((rank, path, face_index))
    for styles in index.values():
        for faces in styles.values():
            faces.sort()
    _family_index = index
    return index


def _indexed_face(image_font, family, size, bold):
    styles = _scan_family_index().get((family or '').strip().lower(), {})
    for style in (bool(bold), not bool(bold)):
        for _rank, path, face_index in styles.get(style, ()):
            try:
                return _open_face(image_font, path, size, bold, face_index)
            except Exception:
                continue
    return None


def _styled_candidate(image_font, path, size, bold):
    try:
        face = _open_face(image_font, path, size, bold)
        family = face.getname()[0]
    except Exception:
        _logger.debug("TrueType face load failed", exc_info=True)
        return None, ''
    return _indexed_face(image_font, family, size, bold) or face, family


def load_font(size: int, family: str = None, bold: bool = False) -> Tuple[Optional[object], str]:
    """Return ``(PIL font, actual family name)`` for the requested style."""
    wanted = (family or "").strip()
    key = (int(size), wanted.lower(), bool(bold))
    if (cached := _font_cache.get(key)) is not None:
        return cached
    ImageFont = _pil_font()
    face, actual = None, ""
    if ImageFont is not None and wanted:
        if (face := _indexed_face(ImageFont, wanted, size, bold)) is not None:
            actual = face.getname()[0]
        else:
            try:
                face = _open_face(ImageFont, wanted, size, bold)
                actual = face.getname()[0]
            except Exception:
                face = None
    if face is None and ImageFont is not None:
        for path in _FALLBACK_CANDIDATES:
            face, actual = _styled_candidate(ImageFont, path, size, bold)
            if face is not None:
                break
    if face is None and ImageFont is not None:
        try:
            face, actual = ImageFont.load_default(), "default"
        except Exception:
            face, actual = None, ""
    result = (face, actual)
    _font_cache[key] = result
    return result


def _glyph_signature(font, char: str):
    try:
        mask = font.getmask(char)
        return (mask.size, bytes(mask))
    except Exception:
        _logger.debug("glyph mask render failed", exc_info=True)
        return None


@lru_cache(maxsize=128)
def covers_text(font, text: str) -> bool:
    """True when `font` covers and can lay out the complete text (no .notdef boxes)."""
    if font is None or not text:
        return True
    sentinel = _glyph_signature(font, "\ue000")
    for char in set(text):
        if char.isspace():
            continue
        signature = _glyph_signature(font, char)
        if signature is None or (sentinel is not None and signature == sentinel):
            return False
    try:
        font.getbbox(text)
    except OSError:
        return False
    return True


def _cjk_capable_candidates():
    return (
        "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simsun.ttf",
        "C:/Windows/Fonts/msgothic.ttc", "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/Supplemental/Songti.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )


def load_font_for_text(size: int, family: str, text: str, bold: bool = False):
    """Resolve a font covering `text`, returning ``(font, actual_family, substituted)``."""
    font, actual = load_font(size, family, bold)
    if font is None or covers_text(font, text):
        return font, actual, ""
    ImageFont = _pil_font()
    if ImageFont is not None:
        by_path = (_styled_candidate(ImageFont, path, size, bold)[0] for path in _cjk_capable_candidates())
        by_family = (_indexed_face(ImageFont, name, size, bold) for name in _CJK_FAMILIES)
        for candidate in chain(by_path, by_family):
            if candidate is not None and covers_text(candidate, text):
                return candidate, candidate.getname()[0], (family or "").strip()
    return font, actual, ""


def clear_font_cache() -> None:
    """Drop cached faces (used by tests and after a font install)."""
    covers_text.cache_clear()
    global _family_index
    _font_cache.clear()
    _family_index = None
