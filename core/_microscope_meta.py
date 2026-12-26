"""Shared unit, XML, dimension, and page-planning helpers for microscope TIFFs."""
import math
import re
from xml.etree import ElementTree

import numpy as np

from core.ome_tiff import OmeSeries

_UNIT_TO_UM = {
    'nm': 1e-3, 'nanometer': 1e-3, 'nanometers': 1e-3, 'nanometre': 1e-3,
    'um': 1.0, '\u00b5m': 1.0, '\u03bcm': 1.0, '\u00c2\u00b5m': 1.0,
    'micron': 1.0, 'microns': 1.0, 'micrometer': 1.0, 'micrometers': 1.0,
    'mm': 1e3, 'millimeter': 1e3, 'millimeters': 1e3,
    'cm': 1e4, 'centimeter': 1e4, 'centimeters': 1e4,
    'm': 1e6, 'meter': 1e6, 'meters': 1e6,
    'in': 25400.0, 'inch': 25400.0, 'inches': 25400.0,
    'pm': 1e-6, 'angstrom': 1e-4, '\u00c5': 1e-4,
}
_NUM_RE = re.compile(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?')
_ATTR_RE = re.compile(r'([\w:.-]+)\s*=\s*("([^"]*)"|\'([^\']*)\'|([^\s>]+))', re.S)
_COUNT_TAGS = {
    'sizez': 'Z', 'dimensionz': 'Z', 'zcount': 'Z', 'zslices': 'Z', 'zslicescount': 'Z',
    'slices': 'Z', 'slicecount': 'Z', 'zsize': 'Z', 'depth': 'Z', 'numberofslices': 'Z',
    'sizec': 'C', 'dimensionc': 'C', 'dimensionchannels': 'C', 'channels': 'C',
    'channelcount': 'C', 'channelscount': 'C', 'numberofchannels': 'C', 'channelcounts': 'C',
    'sizet': 'T', 'dimensiont': 'T', 'dimensiontime': 'T', 'times': 'T',
    'timepoints': 'T', 'timepointcount': 'T', 'numberoftimepoints': 'T',
    'frames': 'T', 'framecount': 'T', 'tcount': 'T',
}


def _local(tag):
    tag = getattr(tag, 'tag', tag)
    return str(tag).rsplit('}', 1)[-1]


def _unit_factor(unit):
    if unit is None:
        return None
    text = str(unit).strip().lower().replace('\u03bc', '\u00b5').split('/', 1)[0].strip()
    if not text:
        return None
    return _UNIT_TO_UM.get(text)


def _as_float(value):
    if isinstance(value, (int, float, np.number)):
        value = float(value)
        return value if math.isfinite(value) else None
    if value is None:
        return None
    match = _NUM_RE.search(str(value))
    if not match:
        return None
    try:
        value = float(match.group())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _as_int(value):
    number = _as_float(value)
    return int(number) if number is not None else None


def _plausible_um(value):
    return value if value is not None and math.isfinite(value) and 1e-4 <= value <= 1e3 else None


def _length_um(value, unit=None, default='\u00b5m'):
    number = _as_float(value)
    if number is None:
        return None
    factor = _unit_factor(unit)
    if factor is None and isinstance(value, str):
        match = _NUM_RE.search(value)
        trailing = value[match.end():].strip() if match else ''
        factor = _unit_factor(trailing)
    if factor is not None:
        return number * factor
    if unit is not None and str(unit).strip():
        if str(unit).strip().lower() in ('px', 'pixel', 'pixels', 'pix'):
            return None
        return None
    if default == 'auto':
        return number * 1e6 if abs(number) < 1e-5 else number
    factor = _unit_factor(default) if default else None
    return number * factor if factor is not None else number


def _parse_attrs(text):
    attrs = {}
    for match in _ATTR_RE.finditer(text):
        value = next((group for group in match.groups()[2:] if group is not None), '')
        attrs[match.group(1).lower()] = value
    return attrs


def _parse_xml(text):
    if not text or '<' not in text:
        return None
    start, end = text.find('<'), text.rfind('>')
    if end <= start:
        return None
    try:
        return ElementTree.fromstring(text[start:end + 1])
    except ElementTree.ParseError:
        return None


def _tag_value(page, key):
    try:
        tag = page.tags.get(key)
        return tag.value if tag is not None else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _has_tag(page, code):
    try:
        return code in page.tags
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def _rational(value):
    if value is None:
        return None
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        try:
            denominator = float(value[1])
            return float(value[0]) / denominator if denominator else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None
    if hasattr(value, 'value') and not isinstance(value, (int, float, np.number)):
        return _rational(value.value)
    try:
        return float(value)
    except (TypeError, ValueError):
        numerator = getattr(value, 'numerator', None)
        denominator = getattr(value, 'denominator', None)
        try:
            return float(numerator) / float(denominator) if denominator else None
        except (TypeError, ValueError, ZeroDivisionError):
            return None


def _resolution_xy(page):
    xres = _rational(_tag_value(page, 282))
    yres = _rational(_tag_value(page, 283))
    if xres is None and yres is None:
        return None, None
    if yres is None:
        yres = xres
    if xres is None:
        xres = yres
    return (xres if xres and xres > 0 else None, yres if yres and yres > 0 else None)


def _resolution_unit(page):
    value = _as_int(_tag_value(page, 296))
    return value if value is not None else 2


def _page_description(page):
    try:
        if getattr(page, 'description', None):
            return str(page.description)
    except (AttributeError, TypeError, ValueError):
        pass
    value = _tag_value(page, 270)
    return str(value or '')


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _axis_from_identifier(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ('1', 'x', 'xaxis', 'dimx'):
        return 'X'
    if text in ('2', 'y', 'yaxis', 'dimy'):
        return 'Y'
    if text in ('3', 'z', 'zaxis', 'dimz', 'zslices', 'z-slices'):
        return 'Z'
    if text in ('4', 't', 'time', 'taxis', 'dimt', 'timepoint'):
        return 'T'
    if text in ('5', 'c', 'ch', 'channel', 'channels', 'dimc', 'dimchannel'):
        return 'C'
    if 'channel' in text:
        return 'C'
    if text.startswith('z') or 'slice' in text:
        return 'Z'
    if text.startswith('t') or 'time' in text:
        return 'T'
    if text.startswith('x'):
        return 'X'
    if text.startswith('y'):
        return 'Y'
    return None


def _axis_from_element(local, attrs):
    for key in ('name', 'axisname', 'axisid', 'dimid', 'dim', 'id', 'axis'):
        if attrs.get(key):
            axis = _axis_from_identifier(attrs[key])
            if axis:
                return axis
    return _axis_from_identifier(local)


def _strides_fastest(fastest, sizes):
    strides = {'T': 0, 'C': 0, 'Z': 0}
    step = 1
    for axis in fastest:
        if axis not in strides:
            continue
        strides[axis] = step
        step *= max(1, int(sizes.get(axis, 1) or 1))
    return strides


def _default_strides(times, channels, depth):
    return _strides_fastest(('Z', 'C', 'T'), {'T': times, 'C': channels, 'Z': depth})


def _resolve_dims(times, channels, depth, total):
    dims = {'T': times, 'C': channels, 'Z': depth}
    for axis in 'TCZ':
        if dims[axis] is not None:
            dims[axis] = max(1, int(dims[axis]))
    missing = [axis for axis in 'TCZ' if dims[axis] is None]
    known = 1
    for axis in 'TCZ':
        if dims[axis] is not None:
            known *= dims[axis]
    total = max(0, int(total or 0))
    if len(missing) == 3:
        dims['T'], dims['C'], dims['Z'] = 1, 1, max(1, total)
    elif missing:
        remaining = max(1, total // max(1, known)) if total else 1
        if len(missing) > 1 and total and total % max(1, known):
            remaining = 1
        for axis in ('Z', 'C', 'T'):
            if axis in missing:
                dims[axis] = max(1, remaining)
                remaining = 1
    return {axis: max(1, int(dims[axis])) for axis in 'TCZ'}


def _full_page_indices(tif, primary=None, should_cancel=None):
    from core._source_frame_tiff import is_tiff_auxiliary_page
    pages = tif.pages
    if not pages:
        return []
    if primary is None:
        primary = next((page for page in pages if not is_tiff_auxiliary_page(page, None, page_index=0)), pages[0])
    indices = []
    for index, page in enumerate(pages):
        _check_cancel(should_cancel)
        if is_tiff_auxiliary_page(page, primary, page_index=index):
            continue
        if index and (page.imagewidth, page.imagelength) != (primary.imagewidth, primary.imagelength):
            continue
        indices.append(index)
    return indices or [0]


def _make_series(source, index, name, primary, times, channels, depth, samples,
                 page_indices, strides, physical, time_increment=None):
    channel_tuple = tuple(str(name or '') for name in channels) or ('',)
    if len(channel_tuple) < 1:
        channel_tuple = ('',)
    regular = (times == 1 and len(channel_tuple) == 1)
    return OmeSeries(
        source, index, str(name or ''), int(primary.imagewidth), int(primary.imagelength),
        int(times), channel_tuple, int(depth), int(samples), np.dtype(primary.dtype),
        tuple(page_indices), strides, physical, '', time_increment, {}, regular,
    )


def _channel_names(names, count):
    result = [str(name or '').strip() for name in (names or ())]
    if len(result) < count:
        result.extend([''] * (count - len(result)))
    return tuple(result[:count])




# --- Shared XML metadata helpers ----------------------------------------------

def _parse_int(value):
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return int(value) if math.isfinite(float(value)) else None
    match = re.search(r'[-+]?\d+', str(value or ''))
    return int(match.group()) if match else None


def _xml_counts_and_names(root):
    counts = {'T': None, 'C': None, 'Z': None}
    raw_names = []
    for order, elem in enumerate(root.iter()):
        local = _local(elem).lower().strip()
        attrs = {str(key).lower(): ('' if value is None else str(value).strip())
                 for key, value in elem.attrib.items()}
        text = (elem.text or '').strip()
        if local in _COUNT_TAGS:
            number = _parse_int(text) if text else None
            axis = _COUNT_TAGS[local]
            if number and number > 0 and counts[axis] is None:
                counts[axis] = number
        for key, value in attrs.items():
            axis = _COUNT_TAGS.get(key)
            if axis and value:
                number = _parse_int(value)
                if number and number > 0 and counts[axis] is None:
                    counts[axis] = number
            elif key in ('count', 'size', 'numberofelements', 'n') and value:
                axis = _axis_from_element(local, attrs)
                if axis in ('T', 'C', 'Z'):
                    number = _parse_int(value)
                    if number and number > 0 and counts[axis] is None:
                        counts[axis] = number
        if local in ('axis', 'dimension', 'dimensiondescription'):
            axis = _axis_from_element(local, attrs)
            if axis in ('T', 'C', 'Z') and counts[axis] is None:
                value = text or attrs.get('numberofelements') or attrs.get('size') or attrs.get('count')
                number = _parse_int(value) if value else None
                if number and number > 0:
                    counts[axis] = number
        if local in ('channel', 'channeldescription', 'channelinfo', 'channelname'):
            name = (attrs.get('name') or attrs.get('channelname') or attrs.get('lutname') or '').strip()
            if not name:
                for child in elem:
                    if _local(child).lower() in ('name', 'lutname', 'channelname'):
                        name = (child.text or '').strip()
                        if name:
                            break
            if not name and text and (len(elem) == 0 or local == 'channelname'):
                name = text
            if not name:
                tag = (attrs.get('channeltag') or attrs.get('tag') or '').strip()
                name = tag if tag and not tag.replace('-', '').isdigit() else ''
            if name:
                sort_key = _parse_int(attrs.get('channeltag') or attrs.get('index') or attrs.get('id'))
                raw_names.append((sort_key if sort_key is not None else 10 ** 9, order, name))
    raw_names.sort(key=lambda item: (item[0], item[1]))
    names = [name for _, _, name in raw_names]
    if counts['C'] is None and names:
        counts['C'] = len(names)
    return counts, names


def _xml_physical_um(root, default_unit='\u00b5m'):
    physical = {}
    axis_tags = {
        'pixelsizex': 'X', 'pixelsize_x': 'X', 'voxelsizex': 'X', 'voxelsize_x': 'X',
        'pixelsizey': 'Y', 'pixelsize_y': 'Y', 'voxelsizey': 'Y', 'voxelsize_y': 'Y',
        'pixelsizez': 'Z', 'pixelsize_z': 'Z', 'voxelsizez': 'Z', 'voxelsize_z': 'Z',
        'zstep': 'Z', 'zstepsize': 'Z', 'zspacing': 'Z', 'zcalibration': 'Z',
        'dzstep': 'Z', 'pixelsizexum': 'X', 'pixelsizeyum': 'Y', 'pixelsizezum': 'Z',
    }
    for elem in root.iter():
        local = _local(elem).lower().strip()
        attrs = {str(key).lower(): str(value) for key, value in elem.attrib.items()}
        unit = attrs.get('unit') or attrs.get('units') or attrs.get('unitname')
        axis = axis_tags.get(local)
        if axis:
            value = (elem.text or '').strip() or attrs.get('value') or attrs.get('val')
            if not value:
                for child in elem:
                    if _local(child).lower() in ('value', 'val'):
                        value = (child.text or '').strip()
                        if value:
                            break
            um = _length_um(value, unit, default_unit)
            if um is not None and um > 0 and axis not in physical:
                physical[axis] = um
        for key, value in attrs.items():
            key_axis = axis_tags.get(key)
            if key_axis and value and key_axis not in physical:
                um = _length_um(value, unit, default_unit)
                if um is not None and um > 0:
                    physical[key_axis] = um
        if local in ('pixelsize', 'voxelsize'):
            for key, value in attrs.items():
                child_axis = {'x': 'X', 'y': 'Y', 'z': 'Z'}.get(key)
                if child_axis and child_axis not in physical:
                    um = _length_um(value, unit, default_unit)
                    if um is not None and um > 0:
                        physical[child_axis] = um
            for child in elem:
                child_axis = {'x': 'X', 'y': 'Y', 'z': 'Z'}.get(_local(child).lower())
                if child_axis and child_axis not in physical:
                    child_unit = child.attrib.get('Unit') or child.attrib.get('unit') or unit
                    um = _length_um((child.text or '').strip(), child_unit, default_unit)
                    if um is not None and um > 0:
                        physical[child_axis] = um
        if local == 'axis':
            raw_axis = next((attrs[key] for key in ('name', 'axisname', 'axisid', 'dimid', 'id', 'dim', 'axis')
                             if attrs.get(key)), None)
            axis = _axis_from_identifier(raw_axis)
            if axis in ('X', 'Y', 'Z') and axis not in physical:
                value = next((attrs[key] for key in ('calibration', 'resolution', 'scale', 'pixelsize',
                                                      'voxelsize', 'value', 'spacing') if attrs.get(key)), None)
                child_unit = unit
                if value is None and (elem.text or '').strip():
                    value = elem.text.strip()
                if value is None:
                    for child in elem:
                        if _local(child).lower() in ('calibration', 'resolution', 'scale', 'pixelsize',
                                                     'voxelsize', 'value', 'spacing', 'pixelsizex'):
                            value = (child.text or '').strip()
                            child_unit = (child.attrib.get('Unit') or child.attrib.get('unit') or unit)
                            if value:
                                break
                um = _length_um(value, child_unit, default_unit)
                if um is not None and um > 0:
                    physical[axis] = um
    return physical


def _text_counts(text):
    counts = {'T': None, 'C': None, 'Z': None}
    patterns = {
        'C': (r'(?:channels?|number\s*of\s*channels|channel\s*count|channelcount|size\s*c)\s*[:=]\s*["\']?(\d+)',),
        'T': (r'(?:time\s*points?|timepoints?|time\s*series|timeseries|frames|frame\s*count|framecount|size\s*t)\s*[:=]\s*["\']?(\d+)',),
        'Z': (
            r'(?:z[\s\-_]*slices?|z[\s\-_]*slice\s*count|zcount|z[\s\-_]*stack\s*count|'
            r'slices|slice\s*count|depth|size\s*z)\s*[:=]\s*["\']?(\d+)',
            r'z[\s\-_]*series[^\r\n]{0,120}?(?:slices|count|numberofelements|size)\s*[:=]\s*["\']?(\d+)',
        ),
    }
    for axis, axis_patterns in patterns.items():
        for pattern in axis_patterns:
            match = re.search(pattern, text, re.I)
            if match:
                number = _parse_int(match.group(1))
                if number and number > 0:
                    counts[axis] = number
                    break
    return counts


def _text_channel_names(text):
    found = re.findall(r'(?im)^\s*Channel\s*(?:#?\s*\d+\s*)?(?:Name)?\s*[:=]\s*([^\r\n;=]+?)\s*$', text)
    if not found:
        found = re.findall(r'(?im)^\s*Channel(?:\s+Name)?\s*#?\s*\d+\s*[:=]\s*([^\r\n;=]+?)\s*$', text)
    if not found:
        found = re.findall(r'(?i)ChannelName\s*[:=]\s*["\']([^"\'\r\n]+)["\']', text)
    return [item.strip() for item in found if item.strip()]
