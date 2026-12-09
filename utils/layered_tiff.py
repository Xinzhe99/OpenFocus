"""Bounded, atomic layered TIFF export for a retained render context."""
from __future__ import annotations

import os

import numpy as np

from core.resource_policy import probe_resources, ram_budget
from utils.file_modes import atomic_temp_write
from utils.path_identity import same_path

MAX_WORKING_BYTES = 512 * 1024 * 1024
MAX_FRAMES = 128
MAX_PROFILE_BYTES = 16 * 1024 * 1024


class LayeredExportTooLarge(ValueError):
    """The layered export's working set exceeds its memory limit."""

    def __init__(self, needed, limit):
        super().__init__('Layered export exceeds the available memory budget')
        self.needed, self.limit = int(needed), int(limit)


def source_paths(*groups):
    """Freeze path collections without splitting a single path into characters."""
    result = []
    for group in groups:
        if isinstance(group, (str, bytes, os.PathLike)):
            group = (group,)
        result.extend(os.fspath(path) for path in (group or ()) if path)
    return tuple(result)


def protect_sources(paths, sources):
    for path in paths:
        for source in sources:
            if same_path(path, source):
                raise ValueError(f'Cannot overwrite a source image: {source}')


def _cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise ValueError('Layered export cancelled')


def _image_shape(image, dtype=None, *, descriptors=False):
    from core.source_frames import ProcessedFrame, SourceFrame
    allowed = (np.ndarray, SourceFrame, ProcessedFrame) if descriptors else (np.ndarray,)
    if not isinstance(image, allowed) or image.dtype not in (np.uint8, np.uint16):
        raise ValueError('Layered export requires 8-bit or 16-bit image data')
    if dtype is not None and image.dtype != dtype:
        raise ValueError('Layered export requires the same bit depth for all frames')
    if image.ndim != 2 and not (image.ndim == 3 and image.shape[2] in (3, 4)):
        raise ValueError('Layered export requires grayscale or RGB images')
    if not image.shape[0] or not image.shape[1]:
        raise ValueError('Layered export requires nonempty images')
    return image.shape[:2]


def _name(frame, index):
    name = os.path.basename(str(frame.name or '')) or f'Frame {index}'
    if frame.page is not None:
        name += f' ({frame.page + 1})'
    if (len(name) > 255 or '\x00' in name
            or any(ord(ch) > 0xffff or 0xd800 <= ord(ch) <= 0xdfff for ch in name)):
        raise ValueError('A source name cannot be represented in the layer format')
    return name


def _channels(image):
    return (image, image, image) if image.ndim == 2 else (image[..., 2], image[..., 1], image[..., 0])


def _preflight_structure(image, context, icc_profile, cancelled):
    height, width = _image_shape(image, descriptors=True)
    if context is None or not getattr(context, 'frames', None):
        raise ValueError('This result has no retained processed source frames')
    if context.width != width or context.height != height:
        raise ValueError('The result does not match its source geometry')
    if len(context.frames) > MAX_FRAMES:
        raise ValueError('Too many source frames for layered export')
    if (not isinstance(icc_profile, bytes) or len(icc_profile) > MAX_PROFILE_BYTES
            or (icc_profile and (len(icc_profile) < 128 or icc_profile[16:20] != b'RGB '
                                 or icc_profile[36:40] != b'acsp'))):
        raise ValueError('Unsupported color profile')
    pixels = height * width
    largest, layer_bytes = pixels, pixels * 6 * image.dtype.itemsize
    for index, frame in enumerate(context.frames, 1):
        _cancelled(cancelled)
        fh, fw = _image_shape(frame.image, image.dtype, descriptors=True)
        ox, oy = frame.offset_x, frame.offset_y
        if (type(ox) is not int or type(oy) is not int or ox < 0 or oy < 0
                or ox + fw > width or oy + fh > height):
            raise ValueError('A processed source has unsupported geometry')
        _name(frame, index)
        count = fh * fw
        largest = max(largest, count)
        layer_bytes += count * 4 * image.dtype.itemsize
    estimate = layer_bytes * 8 + largest * 24 + len(icc_profile) * 2 + 16 * 1024 * 1024
    snapshot = probe_resources()
    if not snapshot.ram_known:
        raise ValueError('Layered export requires a known memory budget')
    limit = min(MAX_WORKING_BYTES, ram_budget(snapshot))
    if estimate > limit:
        raise LayeredExportTooLarge(estimate, limit)
    return estimate


def _preflight(image, context, icc_profile, cancelled):
    _preflight_structure(image, context, icc_profile, cancelled)
    _image_shape(image)
    for frame in context.frames:
        _image_shape(frame.image, image.dtype)
    for pixels in (image, *(frame.image for frame in context.frames)):
        _cancelled(cancelled)
        if pixels.ndim == 3 and pixels.shape[2] == 4:
            for row in pixels:
                _cancelled(cancelled)
                if np.any(row[:, 3] != np.iinfo(pixels.dtype).max):
                    raise ValueError('Layered export does not support transparent inputs')


# tifffile writes defaults for these; source copies would duplicate them.
_LAYERED_TIFF_EXIF_DROP = frozenset((282, 283, 296, 305))


def export_layered_tiff(
    path, image, context, *, icc_profile=b'', cancelled=None, protected_sources=(), exif=b'',
):
    """Export the result and hidden source layers to a bounded, atomic layered TIFF."""
    destination = os.path.abspath(os.fspath(path))
    frames = getattr(context, 'frames', ()) or ()
    sources = source_paths(
        protected_sources, getattr(context, 'source_paths', ()),
        (name for frame in frames if (name := getattr(frame, 'name', None)) and os.path.isabs(name)),
    )
    protect_sources((destination,), sources)
    _cancelled(cancelled)
    _preflight(image, context, icc_profile, cancelled)
    if os.path.splitext(destination)[1].lower() not in ('.tif', '.tiff'):
        raise ValueError('Layered export requires a TIFF filename')
    _cancelled(cancelled)
    from psdtags import (
        PsdChannel, PsdChannelId, PsdCompressionType, PsdFormat, PsdKey,
        PsdLayer, PsdLayerFlag, PsdLayers, PsdRectangle, PsdString, PsdUserMask,
        TiffImageSourceData,
    )
    import tifffile

    def make_layer(pixels, name, fallback, x, y, hidden, mask=None):
        h, w = pixels.shape[:2]
        ch_ids = (PsdChannelId.CHANNEL0, PsdChannelId.CHANNEL1, PsdChannelId.CHANNEL2)
        channels = [PsdChannel(channelid=c, compression=PsdCompressionType.RAW, data=d)
                    for c, d in zip(ch_ids, _channels(pixels))]
        if mask is not None:
            alpha = mask.astype(pixels.dtype) * np.iinfo(pixels.dtype).max
            channels.insert(0, PsdChannel(channelid=PsdChannelId.TRANSPARENCY_MASK,
                                          compression=PsdCompressionType.RAW, data=alpha))
        return PsdLayer(
            name=fallback, rectangle=PsdRectangle(y, x, y + h, x + w), channels=channels,
            flags=PsdLayerFlag(8 | (2 if hidden else 0)),
            info=[PsdString(PsdKey.UNICODE_LAYER_NAME, name)],
        )

    layers = [make_layer(image, 'Result', 'Result', 0, 0, False)]
    for index, frame in enumerate(context.frames, 1):
        _cancelled(cancelled)
        mask = frame.valid_mask(should_cancel=cancelled) if frame.aligned else None
        if mask is not None and (mask.dtype != np.bool_ or mask.shape != frame.image.shape[:2]):
            raise ValueError('A processed source has an invalid registration mask')
        layers.append(make_layer(frame.image, _name(frame, index), f'Frame {index}',
                                 frame.offset_x, frame.offset_y, True, mask))
    key = PsdKey.LAYER if image.dtype == np.uint8 else PsdKey.LAYER_16
    source_data = TiffImageSourceData(
        psdformat=PsdFormat.LE32BIT, layers=PsdLayers(key=key, layers=layers), usermask=PsdUserMask())
    _cancelled(cancelled)
    from utils.image_utils import _append_tiff_exif_ifds, _tiff_exif_parts

    flat_exif_tags, nested_exif = _tiff_exif_parts(exif)
    tags = [source_data.tifftag(maxworkers=1)]
    _cancelled(cancelled)
    if icc_profile:
        tags.append((34675, 7, len(icc_profile), icc_profile, True))
    tags.extend(tag for tag in flat_exif_tags if tag[0] not in _LAYERED_TIFF_EXIF_DROP)
    composite = np.ascontiguousarray(np.stack(_channels(image), axis=-1))
    _cancelled(cancelled)

    def write_layered(temporary):
        with open(temporary, 'w+b') as stream:
            tifffile.imwrite(stream, composite, byteorder='<', photometric='rgb', metadata=None,
                             compression=None, extratags=tags)
            stream.flush()
            os.fsync(stream.fileno())
        _cancelled(cancelled)
        # Appends only pointer IFDs; the large PSD source-data tag payload
        # keeps its offset, so this stays bounded regardless of layer size.
        _append_tiff_exif_ifds(temporary, nested_exif)
        protect_sources((destination,), sources)

    atomic_temp_write(
        destination, write_layered, prefix='.layered-', suffix='.tif',
        should_cancel=cancelled, cancel_error=lambda: ValueError('Layered export cancelled'),
    )
