"""Dimension guards and memory admission for single-image export write chains."""

import os

JPEG_MAX_DIMENSION = 65500
WEBP_MAX_DIMENSION = 16383

_SMALL_EXPORT_BYTES = 16 * 1024 ** 2
_ADMISSION_SAFETY_BYTES = 64 * 1024 ** 2
_JPEG_EXTENSIONS = ('.jpg', '.jpeg', '.jpe', '.jfif')


def validate_export_dimensions(path, shape):
    """Reject JPEG/WebP exports beyond their encoder dimension limits before writing."""
    if shape is None:
        return
    ext = os.path.splitext(os.fspath(path))[1].lower()
    jpeg = ext in _JPEG_EXTENSIONS
    limit = JPEG_MAX_DIMENSION if jpeg else WEBP_MAX_DIMENSION if ext == '.webp' else 0
    if limit and max(shape[0], shape[1]) > limit:
        format_name = 'JPEG' if jpeg else 'WebP'
        raise ValueError(f'{format_name} export limit: {shape[1]}x{shape[0]} px exceeds {limit} px on the longest side')


def resave_webp_metadata(part, image, encoded_exif, profile):
    """Re-embed EXIF/ICC into a written WebP, admitting the full-frame reencode first."""
    from PIL import Image
    from core.resource_policy import require_memory
    require_memory(image.nbytes * 2)
    with Image.open(part) as source:
        source.load()
        metadata = {'lossless': True}
        if encoded_exif:
            metadata['exif'] = encoded_exif
        if profile:
            metadata['icc_profile'] = profile
        source.save(part, **metadata)


def admit_export_pipeline(image, *, has_scalebar=False, has_labels=False, has_linear_meta=False):
    """Admit the upstream copy peak a write closure is about to allocate."""
    nbytes = int(image.nbytes)
    if nbytes < _SMALL_EXPORT_BYTES:
        return
    copies = 1 + int(has_scalebar) + int(has_labels) + int(has_linear_meta)
    from core.resource_policy import require_memory
    require_memory(nbytes * copies + _ADMISSION_SAFETY_BYTES)