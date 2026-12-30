"""Plan and decode full-resolution planes of single-file OME-TIFF images."""
from dataclasses import dataclass
from itertools import product
import json
import math
import os
from xml.etree import ElementTree

import cv2
import numpy as np
import tifffile

from core.filename_template import sanitize_filename_component

OME_SIDECAR_SUFFIX = '.ome.json'
OME_TIFF_SUFFIXES = frozenset({'.tif', '.tiff', '.tf2', '.tf8', '.btf', '.lsm'})
_OME_ANNOTATION_NAMESPACE = 'https://openfocus.app/ome-tiff/group/v1'
_TIFF_SEGMENT_BUFFER = 4 << 20
_CM_PER_UNIT = {'m': 100.0, 'cm': 1.0, 'mm': 0.1, 'µm': 1e-4, 'μm': 1e-4,
                'um': 1e-4, 'nm': 1e-7, 'pm': 1e-10, 'Å': 1e-8, 'in': 2.54}


@dataclass(frozen=True)
class Quantity:
    value: float
    unit: str

    def scaled(self, factor):
        return Quantity(self.value * factor, self.unit)

    def as_micrometres(self):
        factor = _CM_PER_UNIT.get(self.unit)
        return self.value * factor * 10_000 if factor is not None else None

    def as_dict(self):
        return {'value': self.value, 'unit': self.unit}


@dataclass(frozen=True)
class OmeSeries:
    source: str
    index: int
    name: str
    width: int
    height: int
    times: int
    channels: tuple[str, ...]
    depth: int
    samples: int
    dtype: np.dtype
    page_indices: range | tuple[int, ...]
    plane_strides: dict[str, int]
    physical_sizes: dict[str, Quantity]
    acquisition_date: str
    time_increment: Quantity | None
    plane_times: dict[tuple[int, int], dict[int, Quantity]]
    regular_stack: bool

    @property
    def group_count(self):
        return self.times * len(self.channels)

    def groups(self):
        for time, channel in product(range(self.times), range(len(self.channels))):
            yield OmeGroup(self, time, channel)


@dataclass(frozen=True)
class OmeGroup:
    series: OmeSeries
    time_index: int
    channel_index: int

    @property
    def channel_name(self):
        return self.series.channels[self.channel_index]

    @property
    def name(self):
        source = os.path.splitext(os.path.basename(self.series.source))[0]
        if source.lower().endswith('.ome'):
            source = source[:-4]
        source = sanitize_filename_component(source, max_length=32) or 'OME'
        series = sanitize_filename_component(self.series.name, max_length=24)
        channel = sanitize_filename_component(self.channel_name, max_length=24)
        series_label = f'_{series}' if series and series != source else ''
        channel_label = f'_{channel}' if channel else ''
        return (f'{source}_S{self.series.index + 1:02d}{series_label}'
                f'_T{self.time_index + 1:03d}_C{self.channel_index + 1:02d}{channel_label}')

    def indices(self):
        strides = self.series.plane_strides
        first = self.time_index * strides['T'] + self.channel_index * strides['C']
        for z in range(self.series.depth):
            yield self.series.page_indices[first + z * strides['Z']]

    def delta_times(self):
        return self.series.plane_times.get((self.time_index, self.channel_index), {})

    def delta_time(self, z=None):
        values = self.delta_times()
        if z is not None and z in values:
            return values[z]
        if z is None and values:
            return values[min(values)]
        if self.series.time_increment is not None:
            return self.series.time_increment.scaled(self.time_index)
        return None

    def metadata(self, x_scale, y_scale, transposed, z=None):
        """Record output spacing separately from acquisition spacing and Z positions."""
        size = self.series.physical_sizes
        output_size = {}
        for axis, scale, original in (('X', x_scale, 'Y' if transposed else 'X'),
                                      ('Y', y_scale, 'X' if transposed else 'Y')):
            if original in size:
                output_size[axis] = size[original].scaled(1.0 / scale).as_dict()
        elapsed, increment = self.delta_time(z), self.series.time_increment
        return {
            'version': 1, 'source_file': os.path.basename(self.series.source),
            'series_index': self.series.index, 'series_name': self.series.name,
            'time_index': self.time_index, 'channel_index': self.channel_index,
            'channel_name': self.channel_name, 'z_count': self.series.depth, 'z_index': z,
            'acquisition_date': self.series.acquisition_date or None,
            'delta_time': elapsed.as_dict() if elapsed is not None else None,
            'time_increment': increment.as_dict() if increment is not None else None,
            'source_plane_times': [{'z_index': index, **delta.as_dict()}
                                   for index, delta in sorted(self.delta_times().items())],
            'source_physical_sizes': {axis: value.as_dict() for axis, value in size.items()},
            'output_physical_sizes': output_size,
        }


def is_ome_tiff(path):
    """Recognize OME XML in a TIFF header without traversing its pages."""
    if os.path.splitext(os.fspath(path))[1].lower() not in OME_TIFF_SUFFIXES:
        return False
    try:
        with tifffile.TiffFile(path) as tif:
            if tif.ome_metadata:
                return True
            from core._microscope_tiff import is_multidim_microscope_tiff
            return is_multidim_microscope_tiff(tif, path)
    except (OSError, ValueError):
        return False


def _quantity(element, key, default_unit, *, positive=False):
    raw = element.get(key)
    if raw is None:
        return None
    value = float(raw)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f'Invalid OME {key}: {raw}')
    return Quantity(value, element.get(f'{key}Unit', default_unit))


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _plane_mapping(pixels, ns, strides, sizes, page_count, root_uuid, filename, should_cancel):
    expected = sizes['T'] * sizes['C'] * sizes['Z']
    if expected > page_count:
        raise ValueError(f'OME series requires {expected} TIFF pages, but the file contains {page_count}')
    blocks = pixels.findall(f'{ns}TiffData')
    mapped, used = None, set()
    for block in blocks:
        _check_cancel(should_cancel)
        uuid = block.find(f'{ns}UUID')
        if uuid is not None and uuid.text != root_uuid:
            if root_uuid is not None or uuid.get('FileName', '').casefold() != filename.casefold():
                raise ValueError('This OME series references planes in other TIFF files')
        first = {axis: int(block.get(f'First{axis}', 0)) for axis in 'TCZ'}
        if any(not 0 <= index < sizes[axis] for axis, index in first.items()):
            raise ValueError('OME TiffData points to a plane outside the series')
        start = sum(strides[axis] * index for axis, index in first.items())
        first_ifd = int(block.get('IFD', 0))
        count = block.get('PlaneCount', block.get('NumPlanes'))
        count = int(count) if count is not None else (
            1 if 'IFD' in block.attrib else min(page_count, expected - start))
        if first_ifd < 0 or count < 1 or count + first_ifd > page_count or count + start > expected:
            raise ValueError('OME TiffData points outside the TIFF page range')
        if len(blocks) == 1 and start == 0 and count == expected:
            return range(first_ifd, first_ifd + count)
        if mapped is None:
            mapped = [-1] * expected
        for logical in range(start, start + count):
            physical = first_ifd + logical - start
            if mapped[logical] != -1 or physical in used:
                raise ValueError('OME TiffData contains overlapping plane assignments')
            mapped[logical] = physical
            used.add(physical)
    if mapped is None or -1 in mapped:
        raise ValueError('OME series is missing one or more TIFF planes')
    return tuple(mapped)


def inspect_ome_tiff(path, should_cancel=None):
    """Return named series and logical-to-physical page mappings, without pixels."""
    path = os.path.abspath(os.fspath(path))
    with tifffile.TiffFile(path) as tif:
        _check_cancel(should_cancel)
        if not tif.ome_metadata:
            from core._microscope_tiff import inspect_microscope_tiff
            detected = inspect_microscope_tiff(tif, path, should_cancel)
            if detected:
                return detected
            raise ValueError('The TIFF file does not contain OME metadata')
        root = ElementTree.fromstring(tif.ome_metadata)
        ns = root.tag[:root.tag.rfind('}') + 1]
        annotations = root.find(f'{ns}StructuredAnnotations')
        if annotations is not None and any(item.get('Namespace', '').endswith('modulo') for item in annotations):
            raise ValueError('OME modulo dimensions are unsupported')
        page_count, series = len(tif.pages), []
        for index, image in enumerate(root.findall(f'{ns}Image')):
            _check_cancel(should_cancel)
            pixels = image.find(f'{ns}Pixels')
            if pixels is None:
                raise ValueError('OME Image is missing its Pixels element')
            order = pixels.get('DimensionOrder', '')
            if len(order) != 5 or not order.startswith('XY') or set(order) != set('XYZCT'):
                raise ValueError(f'Unsupported OME dimension order: {order}')
            sizes = {axis: int(pixels.attrib[f'Size{axis}']) for axis in order}
            if min(sizes.values()) < 1:
                raise ValueError('OME dimensions must be positive')
            channel_elements = pixels.findall(f'{ns}Channel')
            if not channel_elements:
                samples = 1
                channel_names = ('',) * sizes['C']
            else:
                samples = int(channel_elements[0].get('SamplesPerPixel', 1))
                if (samples not in (1, 3) or sizes['C'] % samples or
                        any(int(ch.get('SamplesPerPixel', 1)) != samples for ch in channel_elements)):
                    raise ValueError('OME planes must contain either one grayscale or three RGB samples')
                sizes['C'] //= samples
                if len(channel_elements) != sizes['C']:
                    raise ValueError('OME channel metadata does not match the channel count')
                channel_names = tuple(ch.get('Name', '') for ch in channel_elements)
            dtype = {'uint8': np.dtype('uint8'), 'uint16': np.dtype('uint16')}.get(pixels.get('Type'))
            if dtype is None:
                raise ValueError(f"Unsupported OME pixel type: {pixels.get('Type')}")
            strides, step = {}, 1
            for axis in order[2:]:
                strides[axis] = step
                step *= sizes[axis]
            mapping = _plane_mapping(pixels, ns, strides, sizes, page_count, root.get('UUID'),
                                     os.path.basename(path), should_cancel)
            physical = {axis: value for axis in 'XYZ' if (value := _quantity(
                pixels, f'PhysicalSize{axis}', 'µm', positive=True)) is not None}
            plane_times = {}
            for plane in pixels.findall(f'{ns}Plane'):
                _check_cancel(should_cancel)
                delta = _quantity(plane, 'DeltaT', 's')
                if delta is not None:
                    t, c, z = (int(plane.attrib[f'The{axis}']) for axis in 'TCZ')
                    if not (0 <= t < sizes['T'] and 0 <= c < sizes['C'] and 0 <= z < sizes['Z']):
                        raise ValueError('OME Plane timing points outside the series')
                    plane_times.setdefault((t, c), {})[z] = delta
            regular_stack = (sizes['T'] == sizes['C'] == 1 and len(mapping) == page_count
                             and os.path.splitext(path)[1].lower() in ('.tif', '.tiff')
                             and (mapping == range(page_count) or (isinstance(mapping, tuple)
                                  and all(idx == page for idx, page in enumerate(mapping)))))
            series.append(OmeSeries(
                path, index, image.get('Name', ''), sizes['X'], sizes['Y'], sizes['T'],
                channel_names, sizes['Z'],
                samples, dtype, mapping, strides, physical, image.findtext(f'{ns}AcquisitionDate', ''),
                _quantity(pixels, 'TimeIncrement', 's'), plane_times, regular_stack))
        if not series:
            raise ValueError('The OME file does not contain image series with local TIFF planes')
        return tuple(series)


def load_ome_group(tif, group, scale_factor, should_cancel=None, *, z_slice=None):
    """Decode only one Z group (or optional ``(lo, hi)`` Z slice), one admitted page at a time."""
    from core._source_frame_tiff import is_tiff_auxiliary_page
    from core.frame_storage import store_frame
    from core.image_loader import (_downscale_page, _orient_tiff_pixels, _read_stored_tiff_page,
                                   _stored_tiff_layout, _tiff_page_profile)
    from core.resource_policy import require_memory

    series, frames = group.series, []
    profile = None if series.samples == 3 else b''
    orientation, group_name = None, group.name
    all_indices = list(group.indices())
    primary = tif.pages[all_indices[0]] if all_indices else None
    if z_slice is not None:
        z_lo, z_hi = max(0, int(z_slice[0])), min(len(all_indices), int(z_slice[1]))
        z_pairs = [(z, all_indices[z]) for z in range(z_lo, z_hi)]
    else:
        z_pairs = list(enumerate(all_indices))
    for z, index in z_pairs:
        _check_cancel(should_cancel)
        page = tif.pages[index]
        multi_channel = (series.samples == 1 and page.samplesperpixel > 1 and
                         page.samplesperpixel == len(series.channels))
        allowed_photo = (0, 1) if series.samples == 1 else (2,)
        if (is_tiff_auxiliary_page(page, primary, page_index=index) or page.imagedepth != 1 or page.dtype != series.dtype or
                (page.samplesperpixel != series.samples and not multi_channel) or
                (page.imagewidth, page.imagelength) != (series.width, series.height) or
                (int(page.photometric) not in allowed_photo and
                 not (multi_channel and int(page.photometric) in (0, 1, 2)))):
            raise ValueError(f'TIFF page {index + 1} does not match its OME plane metadata')
        if any(o + s > tif.filehandle.size for o, s in zip(page.dataoffsets, page.databytecounts)):
            raise ValueError(f'TIFF page {index + 1} is truncated')
        tag = page.tags.get('Orientation')
        current_orientation = int(tag.value) if tag is not None else 1
        if current_orientation not in range(1, 9) or (orientation is not None and current_orientation != orientation):
            raise ValueError('TIFF plane orientations differ within the OME Z group')
        orientation = current_orientation
        bits = page.bitspersample if isinstance(page.bitspersample, (int, np.integer)) else 0
        invert_max = ((1 << int(bits)) - 1 if series.dtype == np.uint16 and int(bits) in (10, 12, 14)
                      else np.iinfo(series.dtype).max)
        layout = None if multi_channel else _stored_tiff_layout(page)
        if layout is not None:
            require_memory(page.nbytes * 2)
        else:
            largest_seg = max(page.databytecounts, default=0)
            encoded_buf = min(sum(page.databytecounts), _TIFF_SEGMENT_BUFFER + largest_seg)
            decoded_seg = (page.tilewidth * page.tilelength * series.samples * series.dtype.itemsize
                           if page.is_tiled else page.nbytes)
            require_memory(page.nbytes * 2 + decoded_seg + encoded_buf * 2)
        image = _read_stored_tiff_page(tif.filehandle, layout) if layout is not None else None
        if image is None:
            try:
                image = page.asarray(maxworkers=1, buffersize=_TIFF_SEGMENT_BUFFER)
            except (KeyError, ImportError) as exc:
                raise ValueError(f'TIFF page {index + 1} requires an unavailable TIFF codec: {exc}') from exc
            if multi_channel:
                channel = group.channel_index
                if int(page.planarconfig) == 2:
                    if image.ndim == 3 and image.shape[0] == page.samplesperpixel:
                        image = np.ascontiguousarray(image[channel])
                    else:
                        raise ValueError(f'TIFF page {index + 1} has an unexpected multi-channel layout')
                elif (image.ndim == 3 and image.shape[:2] == (series.height, series.width) and
                      image.shape[2] == page.samplesperpixel):
                    image = np.ascontiguousarray(image[:, :, channel])
                elif (image.ndim == 3 and image.shape[0] == page.samplesperpixel and
                      image.shape[1:] == (series.height, series.width)):
                    image = np.ascontiguousarray(image[channel])
                else:
                    raise ValueError(f'TIFF page {index + 1} has an unexpected multi-channel layout')
                if int(page.photometric) == 0:
                    np.subtract(invert_max, image, out=image)
            elif series.samples == 3:
                if int(page.planarconfig) == 2:
                    image = np.moveaxis(image, 0, -1)
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif int(page.photometric) == 0:
                np.subtract(invert_max, image, out=image)
            image = _orient_tiff_pixels(page, image)
        if series.dtype == np.uint16 and page.dtype == np.uint16 and int(bits) in (10, 12, 14):
            scaled = image.astype(np.float32) * (65535.0 / ((1 << int(bits)) - 1))
            image = np.rint(scaled).clip(0, 65535).astype(np.uint16)
        _check_cancel(should_cancel)
        image = _downscale_page(image, scale_factor)
        frames.append((series.source, store_frame(image), None, f'{group_name}_Z{z + 1:03d}.tif', b''))
        if profile != b'':
            current_profile = _tiff_page_profile(series.source, page)
            profile = current_profile if profile is None or profile == current_profile else b''
        del image
    transposed = orientation in (5, 6, 7, 8)
    width, height = (series.height, series.width) if transposed else (series.width, series.height)
    output_height, output_width = frames[0][1].shape[:2]
    return frames, profile or b'', output_width / width, output_height / height, transposed


def _ome_image_description(image, metadata):
    root = ElementTree.Element('OME', xmlns='http://www.openmicroscopy.org/Schemas/OME/2016-06')
    series_name = metadata['series_name'] or sanitize_filename_component(metadata['source_file'])
    series = ElementTree.SubElement(root, 'Image', ID='Image:0', Name=series_name)
    if metadata['acquisition_date']:
        ElementTree.SubElement(series, 'AcquisitionDate').text = metadata['acquisition_date']
    height, width = image.shape[:2]
    rgb = image.ndim == 3
    pixels = ElementTree.SubElement(
        series, 'Pixels', ID='Pixels:0', DimensionOrder='XYZCT', Type=image.dtype.name,
        SizeX=str(width), SizeY=str(height), SizeZ='1', SizeC='3' if rgb else '1', SizeT='1')
    if rgb:
        pixels.set('Interleaved', 'true')
    for axis, size in metadata['output_physical_sizes'].items():
        pixels.set(f'PhysicalSize{axis}', str(size['value']))
        pixels.set(f'PhysicalSize{axis}Unit', size['unit'])
    channel = ElementTree.SubElement(pixels, 'Channel', ID='Channel:0:0', SamplesPerPixel='3' if rgb else '1')
    if metadata['channel_name']:
        channel.set('Name', metadata['channel_name'])
    ElementTree.SubElement(pixels, 'TiffData', IFD='0', PlaneCount='1')
    if metadata['delta_time'] is not None:
        delta = metadata['delta_time']
        ElementTree.SubElement(pixels, 'Plane', TheZ='0', TheC='0', TheT='0',
                               DeltaT=str(delta['value']), DeltaTUnit=delta['unit'])
    ElementTree.SubElement(series, 'AnnotationRef', ID='Annotation:0')
    annotations = ElementTree.SubElement(root, 'StructuredAnnotations')
    annotation = ElementTree.SubElement(annotations, 'MapAnnotation', ID='Annotation:0',
                                        Namespace=_OME_ANNOTATION_NAMESPACE)
    ElementTree.SubElement(ElementTree.SubElement(annotation, 'Value'), 'M', K='group').text = (
        json.dumps(metadata, ensure_ascii=True))
    return b'<?xml version="1.0" encoding="UTF-8"?>' + ElementTree.tostring(
        root, encoding='ascii', xml_declaration=False)


def write_ome_image(path, image, metadata, icc_profile=b''):
    """Write a single image with OME calibration and a group provenance annotation."""
    from core.raw_look import finish_raw_look, finished_profile
    image, icc_profile = finish_raw_look(image, icc_profile), finished_profile(icc_profile)
    resolution = {}
    sizes = metadata['output_physical_sizes']
    if {'X', 'Y'} <= sizes.keys():
        spacing = [sizes[axis]['value'] * _CM_PER_UNIT.get(sizes[axis]['unit'], 0) for axis in 'XY']
        if min(spacing) > 0:
            resolution = {'resolution': tuple(1.0 / value for value in spacing), 'resolutionunit': 'CENTIMETER'}
    rgb = image.ndim == 3
    tifffile.imwrite(path, image[..., ::-1] if rgb else image, ome=False, metadata=None,
                     photometric='rgb' if rgb else 'minisblack',
                     description=_ome_image_description(image, metadata),
                     iccprofile=icc_profile or None, **resolution)


def publish_ome_image_with_sidecar(path, writer, metadata, should_cancel):
    """Publish non-TIFF pixels with a matching sidecar, reserving metadata first."""
    from utils.export_paths import publish_unique

    def write_metadata(staging):
        with open(staging, 'w', encoding='utf-8', newline='\n') as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())

    stem, suffix = os.path.splitext(path)
    number = 1
    while True:
        _check_cancel(should_cancel)
        candidate = path if number == 1 else f'{stem}_{number}{suffix}'
        number += 1
        sidecar = candidate + OME_SIDECAR_SUFFIX
        if os.path.lexists(candidate) or os.path.lexists(sidecar):
            continue
        saved_sidecar = publish_unique(sidecar, write_metadata, should_cancel=should_cancel)
        if saved_sidecar != sidecar:
            os.unlink(saved_sidecar)
            continue
        committed = False
        try:
            saved_path = publish_unique(candidate, writer, should_cancel=should_cancel)
            if saved_path == candidate:
                committed = True
                return saved_path, sidecar
            os.unlink(saved_path)
        finally:
            if not committed:
                os.unlink(sidecar)
