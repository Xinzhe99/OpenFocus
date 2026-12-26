"""Multi-layer microscope TIFF metadata parsing for ImageJ, Zeiss, Leica, Nikon, and Olympus."""
import os
import re

import tifffile

from core.ome_tiff import Quantity
from core._microscope_meta import (
    _as_float, _as_int, _channel_names, _check_cancel, _full_page_indices, _has_tag,
    _make_series, _page_description, _parse_xml, _plausible_um, _resolution_xy,
    _resolution_unit, _resolve_dims, _strides_fastest, _unit_factor,
)
from core._microscope_vendors import (
    _fluoview_info, _fluoview_metadata_for, _leica_calibration_from_root, _leica_regex_calibration,
    _leica_series, _looks_leica, _looks_nikon, _looks_olympus, _looks_zeiss_xml,
    _nikon_calibration_from_desc, _nikon_series, _olympus_calibration_from_desc, _olympus_series,
    _sis_info, _sis_metadata_for, _zeiss_calibration_from_root, _zeiss_regex_scaling,
    _zeiss_xml_series,
)

_LSM_SCANTYPE = {
    0: 'ZC', 1: 'CZ', 2: 'CT', 3: 'TC', 4: 'TCZ', 5: 'CT',
    6: 'TZC', 7: 'TZC', 8: 'CZ', 9: 'TCZ', 10: 'CT',
}


# --- ImageJ / Fiji hyperstacks -------------------------------------------------

def _imagej_metadata_for(tif):
    try:
        meta = tif.imagej_metadata
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        meta = None
    if isinstance(meta, dict):
        return meta
    if tif.pages and 'ImageJ=' in _page_description(tif.pages[0]):
        try:
            return tifffile.imagej_description_metadata(_page_description(tif.pages[0]))
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
    return None


def _imagej_order_fastest(order):
    text = str(order or 'XYCZT').strip().upper()
    if len(text) == 5 and text.startswith('XY'):
        tail = text[2:]
    elif len(text) == 3 and set(text) <= set('TCZ'):
        tail = text
    else:
        tail = 'CZT'
    fastest = [axis for axis in tail if axis in 'TCZ']
    for axis in ('Z', 'C', 'T'):
        if axis not in fastest:
            fastest.append(axis)
    return fastest


def _imagej_channel_names(meta, count, strides):
    labels = meta.get('Labels', meta.get('labels'))
    if isinstance(labels, str):
        labels = [line.strip() for line in labels.splitlines() if line.strip()]
    names = [''] * count
    if isinstance(labels, (list, tuple)):
        labels = [str(item) for item in labels]
        if len(labels) == count:
            names = labels
        elif len(labels) > 0:
            for channel in range(count):
                index = channel * max(0, strides.get('C', 0))
                if index < len(labels):
                    names[channel] = labels[index]
    info = meta.get('Info')
    if isinstance(info, str) and not any(names):
        found = re.findall(r'(?im)^\s*Channel\s*(?:Name)?\s*[:=]\s*(.+)$', info)
        if len(found) == count:
            names = [item.strip() for item in found]
    return _channel_names(names, count)


def _imagej_series(tif, source, should_cancel):
    meta = _imagej_metadata_for(tif)
    if meta is None:
        return None
    indices = _full_page_indices(tif, should_cancel=should_cancel)
    primary = tif.pages[indices[0]]
    channels_raw = _as_int(meta.get('channels')) if 'channels' in meta else None
    depth_raw = _as_int(meta.get('slices')) if 'slices' in meta else None
    times_raw = _as_int(meta.get('frames')) if 'frames' in meta else None
    dims = _resolve_dims(times_raw, channels_raw, depth_raw, len(indices))
    times, channels, depth = dims['T'], dims['C'], dims['Z']
    samples_raw = int(getattr(primary, 'samplesperpixel', 1) or 1)
    samples = 3 if samples_raw == 3 else 1
    embedded = samples_raw > 1 and samples_raw == channels and samples_raw != 3
    strides = _strides_fastest(
        _imagej_order_fastest(meta.get('order')),
        {'T': times, 'C': channels, 'Z': depth},
    )
    if embedded:
        fastest = [axis for axis in _imagej_order_fastest(meta.get('order')) if axis != 'C']
        if not fastest:
            fastest = ['Z', 'T']
        strides = _strides_fastest(fastest, {'T': times, 'C': channels, 'Z': depth})
        strides['C'] = 0
    expected = times * depth * (1 if embedded else channels)
    if len(indices) < expected:
        raise ValueError('ImageJ hyperstack metadata does not match its TIFF pages')
    page_indices = tuple(indices[:expected])
    physical = {}
    xres, yres = _resolution_xy(primary)
    unit = meta.get('unit')
    factor = _unit_factor(unit)
    resunit = _resolution_unit(primary)
    if xres is not None:
        value = (factor / xres) if factor is not None else (1e4 / xres if resunit == 3 else None)
        if value is not None and value > 0:
            physical['X'] = Quantity(value, '\u00b5m')
    if yres is not None:
        value = (factor / yres) if factor is not None else (1e4 / yres if resunit == 3 else None)
        if value is not None and value > 0:
            physical['Y'] = Quantity(value, '\u00b5m')
    spacing = _as_float(meta.get('spacing'))
    if factor is not None and spacing is not None and spacing > 0:
        physical['Z'] = Quantity(spacing * factor, '\u00b5m')
    finterval = _as_float(meta.get('finterval'))
    if not (finterval is not None and finterval > 0):
        fps = _as_float(meta.get('fps'))
        finterval = 1.0 / fps if fps is not None and fps > 0 else None
    time_increment = Quantity(finterval, 's') if finterval is not None and finterval > 0 else None
    names = _imagej_channel_names(meta, channels, strides)
    return [_make_series(
        source, 0, '', primary, times, names, depth, samples,
        page_indices, strides, physical, time_increment,
    )]




def _dict_get_ci(mapping, key, default=None):
    if not isinstance(mapping, dict):
        return default
    if key in mapping:
        return mapping[key]
    low = key.lower()
    for name, value in mapping.items():
        if str(name).lower() == low:
            return value
    return default


def _get_lsm_metadata(tif):
    try:
        meta = tif.lsm_metadata
    except (AttributeError, KeyError, TypeError, ValueError, OSError, tifffile.TiffFileError):
        meta = None
    if isinstance(meta, dict):
        return meta
    if tif.pages:
        for page in tif.pages:
            if _has_tag(page, 34412):
                try:
                    value = page.tags.valueof(34412)
                except (AttributeError, KeyError, TypeError, ValueError, tifffile.TiffFileError):
                    value = None
                if isinstance(value, dict):
                    return value
                break
    return None


def _lsm_full_page_indices(tif, should_cancel=None):
    indices = []
    for index, page in enumerate(tif.pages):
        _check_cancel(should_cancel)
        if getattr(page, 'is_reduced', False) or getattr(page, 'is_mask', False):
            continue
        try:
            if int(getattr(page, 'subfiletype', 0) or 0) & 1:
                continue
        except (TypeError, ValueError):
            pass
        indices.append(index)
    return indices


def _lsm_channel_names(lsmi, count):
    colors = _dict_get_ci(lsmi, 'ChannelColors')
    names = []
    if isinstance(colors, dict):
        raw = _dict_get_ci(colors, 'ColorNames') or _dict_get_ci(colors, 'Names')
        if isinstance(raw, (list, tuple)):
            names = [str(item) for item in raw if item is not None]
    elif isinstance(colors, (list, tuple)):
        names = [str(item) for item in colors if item is not None]
    if not names:
        raw = _dict_get_ci(lsmi, 'ChannelNames')
        if isinstance(raw, (list, tuple)):
            names = [str(item) for item in raw if item is not None]
    return _channel_names(names, count)


def _lsm_strides(lsmi, times, channels, depth, embedded):
    scan_type = _as_int(_dict_get_ci(lsmi, 'ScanType'))
    axes = _LSM_SCANTYPE.get(scan_type) if scan_type is not None else None
    if scan_type is not None and axes is None:
        axes = 'TZC'
    if axes is None:
        fast = ['Z', 'C', 'T']
    else:
        fast = [axis for axis in reversed(axes) if axis in 'TCZ']
        for axis in ('Z', 'C', 'T'):
            if axis not in fast and {'Z': depth, 'C': channels, 'T': times}[axis] > 1:
                fast.append(axis)
        if not fast:
            fast = ['Z', 'C', 'T']
    if embedded:
        fast = [axis for axis in fast if axis != 'C']
        if not fast:
            fast = ['Z', 'T']
    strides = _strides_fastest(fast, {'T': times, 'C': channels, 'Z': depth})
    if embedded:
        strides['C'] = 0
    return strides


def _lsm_series(tif, source, should_cancel):
    lsmi = _get_lsm_metadata(tif)
    if lsmi is None:
        return None
    indices = _lsm_full_page_indices(tif, should_cancel)
    if not indices:
        raise ValueError('LSM TIFF does not contain full-resolution image pages')
    primary = tif.pages[indices[0]]
    samples_raw = int(getattr(primary, 'samplesperpixel', 1) or 1)
    times = _as_int(_dict_get_ci(lsmi, 'DimensionTime')) or None
    channels = _as_int(_dict_get_ci(lsmi, 'DimensionChannels')) or None
    depth = _as_int(_dict_get_ci(lsmi, 'DimensionZ')) or None
    if times is not None:
        times = max(1, times)
    embedded = (samples_raw > 1 and samples_raw != 3 and
                (channels is None or channels == samples_raw) and depth is not None and
                len(indices) == max(1, times or 1) * depth)
    if embedded:
        channels = samples_raw
        dims = _resolve_dims(times, 1, depth, len(indices))
        times, depth = dims['T'], dims['Z']
    else:
        dims = _resolve_dims(times, channels, depth, len(indices))
        times, channels, depth = dims['T'], dims['C'], dims['Z']
    expected = times * depth * (1 if embedded else channels)
    if len(indices) < expected:
        raise ValueError('LSM TIFF metadata does not match its TIFF pages')
    samples = 1 if embedded else (3 if samples_raw == 3 else 1)
    strides = _lsm_strides(lsmi, times, channels, depth, embedded)
    physical = {}
    for axis, key in (('X', 'VoxelSizeX'), ('Y', 'VoxelSizeY'), ('Z', 'VoxelSizeZ')):
        value = _as_float(_dict_get_ci(lsmi, key))
        if value is not None and value > 0:
            physical[axis] = Quantity(value * 1e6, '\u00b5m')
    interval = _as_float(_dict_get_ci(lsmi, 'TimeIntervall'))
    if interval is None:
        interval = _as_float(_dict_get_ci(lsmi, 'TimeInterval'))
    time_increment = Quantity(interval, 's') if interval is not None and interval > 0 else None
    name = str(_dict_get_ci(lsmi, 'Name', '') or '')
    return [_make_series(
        source, 0, name, primary, times, _lsm_channel_names(lsmi, channels), depth, samples,
        indices[:expected], strides, physical, time_increment,
    )]




# --- Public inspection and calibration extractors -----------------------------

def inspect_microscope_tiff(tif, path, should_cancel=None):
    """Return OME-series plans for a supported multi-layer microscope TIFF, or ()."""
    if not tif.pages:
        return ()
    source = os.path.abspath(os.fspath(path)) if path else os.path.abspath(str(getattr(tif, 'filename', '') or ''))
    desc = _page_description(tif.pages[0])
    if _imagej_metadata_for(tif) is not None:
        return _imagej_series(tif, source, should_cancel)
    if _get_lsm_metadata(tif) is not None:
        return _lsm_series(tif, source, should_cancel)
    if _looks_leica(tif, desc):
        return _leica_series(tif, source, should_cancel)
    if _looks_zeiss_xml(desc):
        return _zeiss_xml_series(tif, source, should_cancel)
    if _looks_nikon(tif, desc):
        return _nikon_series(tif, source, should_cancel)
    if _looks_olympus(tif, desc):
        return _olympus_series(tif, source, should_cancel)
    return ()


def is_multidim_microscope_tiff(tif, path=None, should_cancel=None):
    """Whether the TIFF carries multi-channel or multi-timepoint microscope metadata."""
    try:
        series = inspect_microscope_tiff(tif, path, should_cancel)
    except (ValueError, KeyError, TypeError, IndexError, OSError):
        return False
    if not series:
        return False
    return len(series) > 1 or any(item.times > 1 or len(item.channels) > 1 for item in series)





def extract_microscope_calibration_um_from_desc(desc):
    """Extract a plausible micrometres-per-pixel value from vendor XML/text metadata."""
    text = str(desc or '')
    if not text.strip():
        return None
    root = _parse_xml(text)
    if root is not None:
        if (hit := _leica_calibration_from_root(root)) is not None:
            return hit
        if (hit := _zeiss_calibration_from_root(root)) is not None:
            return hit
        if (hit := _nikon_calibration_from_desc(text, root)) is not None:
            return hit
        if (hit := _olympus_calibration_from_desc(text, root)) is not None:
            return hit
    if (hit := _nikon_calibration_from_desc(text, None)) is not None:
        return hit
    if (hit := _leica_regex_calibration(text)) is not None:
        return hit
    zeiss = _zeiss_regex_scaling(text)
    if (hit := _plausible_um(zeiss.get('X')) or _plausible_um(zeiss.get('Y'))) is not None:
        return hit
    return _olympus_calibration_from_desc(text, None)

def _tag_calibration_um(desc, xres, resunit):
    if 'PhysicalSizeX=' in desc:
        match = re.search(r'PhysicalSizeX="([\d.eE+-]+)"', desc)
        if match:
            unit_match = re.search(r'PhysicalSizeXUnit="([^"]+)"', desc)
            factor = _unit_factor(unit_match.group(1) if unit_match else '\u00b5m')
            if factor is not None:
                try:
                    if (hit := _plausible_um(float(match.group(1)) * factor)) is not None:
                        return hit
                except ValueError:
                    pass
    if 'ImageJ=' in desc and xres and xres > 0:
        match = re.search(r'unit=([^\r\n;]+)', desc)
        factor = _unit_factor(match.group(1).strip() if match else '')
        if factor is not None and (hit := _plausible_um(factor / xres)) is not None:
            return hit
    return _plausible_um(1e4 / xres) if xres and xres > 0 and resunit == 3 else None


def extract_microscope_calibration_um_from_tiff(tif):
    """Extract a plausible micrometres-per-pixel value from TIFF vendor metadata."""
    lsmi = _get_lsm_metadata(tif)
    if lsmi is not None:
        for key in ('VoxelSizeX', 'VoxelSizeY'):
            value = _as_float(_dict_get_ci(lsmi, key))
            if value is not None and value > 0:
                if (hit := _plausible_um(value * 1e6)) is not None:
                    return hit
    fluoview = _fluoview_metadata_for(tif)
    if fluoview is not None:
        physical = _fluoview_info(fluoview)['physical']
        for axis in ('X', 'Y'):
            if (hit := _plausible_um(physical.get(axis))) is not None:
                return hit
    sis = _sis_metadata_for(tif)
    if sis is not None:
        physical = _sis_info(sis)['physical']
        for axis in ('X', 'Y'):
            if (hit := _plausible_um(physical.get(axis))) is not None:
                return hit
    imagej = _imagej_metadata_for(tif)
    if imagej is not None and tif.pages:
        factor = _unit_factor(imagej.get('unit'))
        xres, _ = _resolution_xy(tif.pages[0])
        if factor is not None and xres:
            if (hit := _plausible_um(factor / xres)) is not None:
                return hit
    try:
        ome = tif.ome_metadata
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        ome = None
    if ome:
        match = re.search(r'PhysicalSizeX="([\d.eE+-]+)"', ome)
        if match:
            unit_match = re.search(r'PhysicalSizeXUnit="([^"]+)"', ome)
            factor = _unit_factor(unit_match.group(1) if unit_match else '\u00b5m')
            if factor is not None:
                try:
                    if (hit := _plausible_um(float(match.group(1)) * factor)) is not None:
                        return hit
                except ValueError:
                    pass
    if not tif.pages:
        return None
    page = tif.pages[0]
    desc = _page_description(page)
    if (hit := extract_microscope_calibration_um_from_desc(desc)) is not None:
        return hit
    xres, _ = _resolution_xy(page)
    resunit = _resolution_unit(page)
    return _plausible_um(_tag_calibration_um(desc, xres, resunit))
