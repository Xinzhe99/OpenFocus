"""Source fingerprint identity for the OpenFocus alignment chain.

Extracted from core.openfocus_alignment; that module re-exports every symbol
defined here because its tests and monkeypatch targets bind on the importer.
References back into the importer stay lazy so either module can load first.
"""
import math
import os
from dataclasses import dataclass

import numpy as np

from core import resource_policy


def _build_file_source_fingerprint(frame, should_cancel, *, include_context=True, pre_digest=None):
    """Build a file-backed SourceFingerprint without requiring decoded pixels."""
    from core import frame_resolution_cache
    from core.openfocus_alignment import _file_digest, _source_context, _source_file_identity
    path, page, file_stamp = _source_file_identity(frame)
    context = _source_context(frame) if include_context else ''
    digest = frame_resolution_cache.file_digest(
        frame, (lambda: pre_digest) if pre_digest is not None else (lambda: _file_digest(path, should_cancel)))
    identity = SourceFingerprint(tuple(frame.shape), np.dtype(frame.dtype).str,
                                 digest, path, page, file_stamp, context, digest_kind='file')
    identity.validate_file()
    return identity


def _build_source_fingerprint(frame, image, should_cancel, *, include_context=True):
    """Build a pixel identity or use encoded bytes for an unmodified file source."""
    from core.openfocus_alignment import (_can_use_file_digest, _pixel_digest,
                                          _source_context, _source_file_identity)
    if _can_use_file_digest(frame):
        return _build_file_source_fingerprint(frame, should_cancel, include_context=True)
    path, page, file_stamp = _source_file_identity(frame)
    context = _source_context(frame) if include_context else ''
    identity = SourceFingerprint(tuple(image.shape), image.dtype.str,
                                 _pixel_digest(image, should_cancel, source=frame),
                                 path, page, file_stamp, context)
    identity.validate_file()
    return identity


@dataclass(frozen=True)
class SourceFingerprint:
    """Decoded pixel identity plus the descriptor's file identity, if present."""

    shape: tuple
    dtype: str
    sha256: str
    path: str = ''
    page: int = 0
    file_stamp: tuple = ()
    context: str = ''
    digest_kind: str = 'pixel'

    @classmethod
    def from_dict(cls, source, *, geometry_validator=None):
        shape, dtype = tuple(source['shape']), np.dtype(source['dtype'])
        if geometry_validator is not None:
            from types import SimpleNamespace
            geometry_validator(SimpleNamespace(shape=shape, dtype=dtype, path=source['path']))
        digest = source['sha256']
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid source digest')
        return cls(
            shape, dtype.str, digest, source['path'], int(source['page']),
            tuple(source['file_stamp']), source.get('context', ''),
            source.get('digest_kind', 'pixel'),
        )

    def validate_file(self):
        if self.path and self.file_stamp:
            stat = os.stat(self.path)
            if (stat.st_size, stat.st_mtime_ns) != self.file_stamp:
                raise OSError(f'Source changed since alignment: {self.path}')

    def _matches_descriptor(self, source):
        from core.openfocus_alignment import _source_context, _source_file_identity
        return (tuple(source.shape) == self.shape
                and np.dtype(source.dtype).str == self.dtype
                and _source_file_identity(source) == (self.path, self.page, self.file_stamp)
                and (not self.context or _source_context(source) == self.context))

    def _validate_file_digest(self, should_cancel, source=None):
        from core import frame_resolution_cache
        from core.openfocus_alignment import _file_digest
        compute = lambda: _file_digest(self.path, should_cancel)
        digest = compute() if source is None else frame_resolution_cache.file_digest(source, compute)
        if digest != self.sha256:
            raise ValueError('Alignment source pixels changed')
        self.validate_file()

    def _validate_file_descriptor(self, source, should_cancel):
        from core.openfocus_alignment import _can_use_file_digest
        if not _can_use_file_digest(source, allow_mapped_tiff=True) or not self._matches_descriptor(source):
            raise ValueError('Alignment source identity changed')
        source.validate_source()
        self._validate_file_digest(should_cancel, source)

    def validate_direct_source(self, source_frame, should_cancel=None):
        """Validate a direct-mapped RGB TIFF source via render-scope digest if cached."""
        from core import frame_resolution_cache
        from core.openfocus_alignment import _check_cancel
        from core.source_frames import is_direct_rgb_tiff
        _check_cancel(should_cancel)
        if not is_direct_rgb_tiff(source_frame):
            return False
        if not self._matches_descriptor(source_frame):
            raise ValueError('Alignment source identity changed')
        if self.digest_kind == 'file':
            self._validate_file_descriptor(source_frame, should_cancel)
            return True
        digest = frame_resolution_cache.get_source_digest(source_frame)
        if digest is None:
            return False
        if digest != self.sha256:
            raise ValueError('Alignment source pixels changed')
        return True

    def validate_pixels(self, image, should_cancel=None, *, source=None):
        from core.openfocus_alignment import _alignment_pixels_equal, _check_cancel, _pixel_digest
        _check_cancel(should_cancel)
        self.validate_file()
        if tuple(image.shape) != self.shape or np.dtype(image.dtype).str != self.dtype:
            raise ValueError('Alignment source shape or dtype changed')
        if self.digest_kind == 'file' and self.path:
            if source is not None:
                self._validate_file_descriptor(source, should_cancel)
                return
            from core.image_loader import decode_image, decode_tiff_page
            self._validate_file_digest(should_cancel)
            resource_policy.require_memory(math.prod(self.shape[:2]) * 32 + self.file_stamp[0] * 2)
            gray = len(self.shape) == 2
            has_linear = False
            if self.context:
                import json
                try:
                    has_linear = bool(json.loads(self.context).get('linear_metadata'))
                except (ValueError, TypeError, AttributeError):
                    has_linear = False
            if has_linear:
                from utils.linear_dng import load_linear_raw
                disk_pixels, _ = load_linear_raw(self.path)
            elif os.path.splitext(self.path)[1].lower() in ('.tif', '.tiff'):
                disk_pixels = decode_tiff_page(self.path, self.page, preserve_grayscale=gray)
            else:
                disk_pixels = decode_image(self.path, allow_transparent_png=True, preserve_grayscale=gray)
            _check_cancel(should_cancel)
            if disk_pixels is not None and self.shape[2:] == (4,) and disk_pixels.shape[2:] == (3,):
                import cv2
                disk_pixels = cv2.cvtColor(disk_pixels, cv2.COLOR_BGR2BGRA)
            if (disk_pixels is None or disk_pixels.shape != self.shape
                    or disk_pixels.dtype.str != self.dtype
                    or not _alignment_pixels_equal(image, disk_pixels, should_cancel)):
                raise ValueError('Alignment source pixels changed')
            self.validate_file()
            return
        if _pixel_digest(image, should_cancel, source=source) != self.sha256:
            raise ValueError('Alignment source pixels changed')
        self.validate_file()
