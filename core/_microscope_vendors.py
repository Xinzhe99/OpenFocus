"""Vendor parsers for Leica LAS X, Zeiss XML, Nikon NIS, and Olympus/Evident TIFFs."""
import re

import tifffile

from core.ome_tiff import Quantity
from core._microscope_meta import (
    _as_float, _axis_from_identifier, _channel_names, _default_strides, _full_page_indices, _has_tag,
    _length_um, _local, _make_series, _page_description, _parse_attrs, _parse_int, _parse_xml,
    _plausible_um, _resolve_dims, _strides_fastest, _text_channel_names, _text_counts, _unit_factor,
    _xml_counts_and_names, _xml_physical_um,
)

_AXIS_MAP = {'X': 'X', 'Y': 'Y', 'Z': 'Z', 'T': 'T', 'TIME': 'T',
             'CH': 'C', 'CHANNEL': 'C', 'WAVELENGTH': 'C'}


# --- Leica LAS X / LIF ---------------------------------------------------------

def _looks_leica(tif, desc):
    try:
        if bool(getattr(tif, 'is_scn', False)) or bool(tif.scn_metadata):
            return True
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        pass
    low = desc.lower()
    return ('lmsdatacontainerheader' in low or 'dimensiondescription' in low or
            ('channeldescription' in low and '<dimensions' in low) or
            ('leica' in low and ('<dimensions' in low or 'las x' in low)))


def _leica_length_um(length, unit):
    number = _as_float(length)
    if number is None:
        return None
    factor = _unit_factor(unit)
    if factor is not None:
        return number * factor
    if number and abs(number) < 1e-3:
        return number * 1e6
    return number


def _leica_parse_element(attrs, info):
    dim = next((attrs[key] for key in ('dimid', 'id', 'name', 'axis', 'dimension') if attrs.get(key)), '')
    axis = _axis_from_identifier(dim)
    count = _parse_int(attrs.get('numberofelements') or attrs.get('size') or attrs.get('count'))
    length = attrs.get('length')
    unit = attrs.get('unit') or attrs.get('unitname')
    if axis in ('X', 'Y', 'Z'):
        total = _leica_length_um(length, unit)
        if total is not None and total > 0:
            value = total / count if count and count > 0 else total
            if value > 0 and axis not in info['physical']:
                info['physical'][axis] = value
    if axis == 'Z' and count and count > 0:
        info['Z'] = count
    elif axis == 'T' and count and count > 0:
        info['T'] = count
    elif axis == 'C' and count and count > 0:
        info['C'] = count
    name = (attrs.get('name') if axis not in ('X', 'Y') else None) or ''
    if axis == 'C' and name:
        info['names'].append(name)


def _leica_info(desc):
    info = {'physical': {}, 'T': None, 'C': None, 'Z': None, 'names': []}
    root = _parse_xml(desc)
    if root is not None:
        counts, names = _xml_counts_and_names(root)
        info['T'], info['C'], info['Z'] = counts['T'], counts['C'], counts['Z']
        info['names'].extend(names)
        for elem in root.iter():
            local = _local(elem).lower()
            attrs = {str(key).lower(): ('' if value is None else str(value).strip())
                     for key, value in elem.attrib.items()}
            if local == 'dimensiondescription':
                _leica_parse_element(attrs, info)
        if not info['names']:
            for tag in re.finditer(r'<ChannelDescription\b([^>]*)/?>', desc, re.I | re.S):
                attrs = _parse_attrs(tag.group(1))
                name = attrs.get('name') or attrs.get('lutname') or ''
                if name:
                    info['names'].append(name)
    else:
        for tag in re.finditer(r'<DimensionDescription\b([^>]*)/?>', desc, re.I | re.S):
            _leica_parse_element(_parse_attrs(tag.group(1)), info)
        for tag in re.finditer(r'<ChannelDescription\b([^>]*)/?>', desc, re.I | re.S):
            attrs = _parse_attrs(tag.group(1))
            name = attrs.get('name') or attrs.get('lutname') or ''
            if name:
                info['names'].append(name)
    # Channel names in document order should follow ChannelTag ordering.
    return info


def _leica_series(tif, source, should_cancel):
    indices = _full_page_indices(tif, should_cancel=should_cancel)
    primary = tif.pages[indices[0]]
    desc = _page_description(primary)
    if not desc:
        try:
            desc = str(tif.scn_metadata or '')
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            desc = ''
    info = _leica_info(desc)
    names = info['names']
    channels = info['C']
    if channels is None and names:
        channels = len(names)
    dims = _resolve_dims(info['T'], channels, info['Z'], len(indices))
    times, channels, depth = dims['T'], dims['C'], dims['Z']
    expected = times * channels * depth
    if len(indices) < expected:
        raise ValueError('Leica TIFF metadata does not match its TIFF pages')
    physical = {axis: Quantity(value, '\u00b5m')
                for axis, value in info['physical'].items() if value and value > 0}
    strides = _default_strides(times, channels, depth)
    return [_make_series(
        source, 0, '', primary, times, _channel_names(names, channels), depth, 1,
        indices[:expected], strides, physical,
    )]


# --- Zeiss XML and LSM ---------------------------------------------------------

def _looks_zeiss_xml(desc):
    low = desc.lower()
    if '<imagedocument' in low or 'zeiss' in low:
        return True
    if '<scaling' in low and ('<distance' in low or 'distance' in low):
        return True
    if '<metadata' in low and '<distance' in low:
        return True
    return False


def _zeiss_length_um(value, unit):
    number = _as_float(value)
    if number is None:
        return None
    factor = _unit_factor(unit)
    if factor is not None:
        return number * factor
    if abs(number) < 1e-3:
        return number * 1e6
    return number


def _zeiss_scaling_um(root):
    physical = {}
    for elem in root.iter():
        local = _local(elem).lower()
        attrs = {str(key).lower(): str(value) for key, value in elem.attrib.items()}
        if local == 'distance':
            ident = attrs.get('id') or attrs.get('axis') or ''
            if not ident:
                for child in elem:
                    if _local(child).lower() == 'id':
                        ident = (child.text or '').strip()
                        break
            axis = {'X': 'X', 'Y': 'Y', 'Z': 'Z'}.get(str(ident).strip().upper())
            if not axis:
                continue
            value = attrs.get('value')
            unit = attrs.get('unit')
            if value is None or unit is None:
                for child in elem:
                    clocal = _local(child).lower()
                    if value is None and clocal == 'value':
                        value = (child.text or '').strip()
                    if unit is None and clocal == 'unit':
                        unit = (child.text or '').strip()
            if value is None:
                value = (elem.text or '').strip()
            um = _zeiss_length_um(value, unit)
            if um is not None and um > 0 and _plausible_um(um) is not None and axis not in physical:
                physical[axis] = um
    return physical


def _zeiss_regex_scaling(desc):
    physical = {}
    for tag in re.finditer(r'<Distance\b([^>]*)>(.*?)</Distance>', desc, re.I | re.S):
        attrs = _parse_attrs(tag.group(1))
        body = tag.group(2)
        ident = attrs.get('id') or attrs.get('axis') or ''
        if not ident:
            ident_match = re.search(r'<Id>\s*([^<]+)\s*</Id>', body, re.I)
            ident = ident_match.group(1) if ident_match else ''
        axis = {'X': 'X', 'Y': 'Y', 'Z': 'Z'}.get(str(ident).strip().upper())
        if not axis:
            continue
        value = attrs.get('value')
        unit = attrs.get('unit')
        if value is None:
            value_match = re.search(r'<Value>\s*([^<]+)\s*</Value>', body, re.I)
            value = value_match.group(1) if value_match else ''
        if unit is None:
            unit_match = re.search(r'<Unit>\s*([^<]+)\s*</Unit>', body, re.I)
            unit = unit_match.group(1) if unit_match else None
        um = _zeiss_length_um(value, unit)
        if um is not None and um > 0 and _plausible_um(um) is not None and axis not in physical:
            physical[axis] = um
    return physical


def _zeiss_xml_series(tif, source, should_cancel):
    indices = _full_page_indices(tif, should_cancel=should_cancel)
    primary = tif.pages[indices[0]]
    desc = _page_description(primary)
    root = _parse_xml(desc)
    counts = {'T': None, 'C': None, 'Z': None}
    names = []
    physical = {}
    if root is not None:
        counts, names = _xml_counts_and_names(root)
        physical = _zeiss_scaling_um(root)
    if not physical:
        physical = _zeiss_regex_scaling(desc)
    if counts['C'] is None and names:
        counts['C'] = len(names)
    dims = _resolve_dims(counts['T'], counts['C'], counts['Z'], len(indices))
    times, channels, depth = dims['T'], dims['C'], dims['Z']
    expected = times * channels * depth
    if len(indices) < expected:
        raise ValueError('Zeiss TIFF metadata does not match its TIFF pages')
    sizes = {axis: Quantity(value, '\u00b5m')
             for axis, value in physical.items() if value and value > 0}
    strides = _default_strides(times, channels, depth)
    return [_make_series(
        source, 0, '', primary, times, _channel_names(names, channels), depth, 1,
        indices[:expected], strides, sizes,
    )]




# --- Nikon NIS-Elements --------------------------------------------------------

def _looks_nikon(tif, desc):
    try:
        if bool(getattr(tif, 'is_nis', False)):
            return True
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        pass
    if any(_has_tag(page, code) for page in tif.pages[:1] for code in (65332, 65333)):
        return True
    low = desc.lower()
    if 'nis-elements' in low or 'nis elements' in low or 'dcalibration' in low or 'z-series' in low:
        return True
    if 'olympus' in low or 'evident' in low or 'cellsens' in low or 'fluoview' in low:
        return False
    if '<metadata' in low or '<calibration' in low:
        return any(token in low for token in
                   ('dcalibration', 'pixelsize', 'voxelsize', 'step', 'nikon', 'z-series', 'zseries'))
    return False


def _nikon_calibration_um(desc, root):
    if root is not None:
        for elem in root.iter():
            local = _local(elem).lower()
            attrs = {str(key).lower(): str(value) for key, value in elem.attrib.items()}
            if local in ('dcalibration', 'pixelsizex', 'pixelsize_x'):
                value = (elem.text or '').strip() or attrs.get('value') or attrs.get('val')
                um = _length_um(value, attrs.get('unit'), '\u00b5m')
                if _plausible_um(um) is not None:
                    return um
            for key in ('dcalibration', 'pixelsizex', 'pixelsize_x'):
                if key in attrs:
                    um = _length_um(attrs[key], attrs.get('unit'), '\u00b5m')
                    if _plausible_um(um) is not None:
                        return um
    match = re.search(r'dCalibration\s*(?:[:=]|\s)\s*["\']?([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)',
                      desc, re.I)
    if match:
        return _plausible_um(_length_um(match.group(1), None, '\u00b5m'))
    return None


def _nikon_zstep_um(desc, root):
    if root is not None:
        for elem in root.iter():
            local = _local(elem).lower()
            attrs = {str(key).lower(): str(value) for key, value in elem.attrib.items()}
            if local in ('zstep', 'zstepsize', 'zspacing', 'dzstep', 'step') or (
                    local == 'z-series' and attrs.get('step')):
                value = (elem.text or '').strip() or attrs.get('step') or attrs.get('value') or ''
                um = _length_um(value, attrs.get('unit'), '\u00b5m')
                if um is not None and um > 0:
                    return um
            for key in ('zstep', 'zstepsize', 'zspacing', 'dzstep'):
                if attrs.get(key):
                    um = _length_um(attrs[key], attrs.get('unit'), '\u00b5m')
                    if um is not None and um > 0:
                        return um
            if attrs.get('step') and ('z' in local or 'series' in local):
                um = _length_um(attrs['step'], attrs.get('unit'), '\u00b5m')
                if um is not None and um > 0:
                    return um
    patterns = (
        r'(?:Z[\s\-_]*Step(?:Size)?|ZStep|dZStep|Step\s*Size|Z[\s\-_]*Spacing)\s*[:=]\s*([-+]?[\d.eE+-]+)',
        r'Z[\s\-_]*Series[^\r\n]{0,120}?\bStep\s*[:=]\s*([-+]?[\d.eE+-]+)',
        r'\bStep\s*[:=]\s*([-+]?[\d.eE+-]+)',
    )
    for pattern in patterns:
        match = re.search(pattern, desc, re.I)
        if match:
            um = _length_um(match.group(1), None, '\u00b5m')
            if um is not None and um > 0:
                return um
    return None


def _nikon_info(desc):
    info = {'physical': {}, 'T': None, 'C': None, 'Z': None, 'names': [], 'time_increment': None}
    root = _parse_xml(desc)
    if root is not None:
        counts, names = _xml_counts_and_names(root)
        info.update(counts)
        info['names'] = names
        physical = _xml_physical_um(root, '\u00b5m')
        if physical:
            info['physical'].update(physical)
    calibration = _nikon_calibration_um(desc, root)
    if calibration is not None:
        info['physical']['X'] = calibration
        info['physical'].setdefault('Y', calibration)
    zstep = _nikon_zstep_um(desc, root)
    if zstep is None:
        root_phys = _xml_physical_um(root, '\u00b5m') if root is not None else {}
        zstep = root_phys.get('Z')
    if zstep is not None and zstep > 0:
        info['physical']['Z'] = zstep
    text_counts = _text_counts(desc)
    for axis in 'TCZ':
        if info.get(axis) is None and text_counts.get(axis) is not None:
            info[axis] = text_counts[axis]
    if not info['names']:
        info['names'] = _text_channel_names(desc)
    match = re.search(r'(?:TimeInterval|TimeIncrement)\s*[:=]\s*([-+]?[\d.eE+-]+)', desc, re.I)
    if match:
        value = _as_float(match.group(1))
        if value is not None and value > 0:
            info['time_increment'] = Quantity(value, 's')
    return info


def _nikon_series(tif, source, should_cancel):
    indices = _full_page_indices(tif, should_cancel=should_cancel)
    primary = tif.pages[indices[0]]
    info = _nikon_info(_page_description(primary))
    if info['C'] is None and info['names']:
        info['C'] = len(info['names'])
    dims = _resolve_dims(info['T'], info['C'], info['Z'], len(indices))
    times, channels, depth = dims['T'], dims['C'], dims['Z']
    expected = times * channels * depth
    if len(indices) < expected:
        raise ValueError('Nikon TIFF metadata does not match its TIFF pages')
    physical = {axis: Quantity(value, '\u00b5m')
                for axis, value in info['physical'].items() if value and value > 0}
    strides = _default_strides(times, channels, depth)
    return [_make_series(
        source, 0, '', primary, times, _channel_names(info['names'], channels), depth, 1,
        indices[:expected], strides, physical, info.get('time_increment'),
    )]


# --- Olympus / Evident FluoView and cellSens -----------------------------------

def _fluoview_metadata_for(tif):
    try:
        meta = tif.fluoview_metadata
    except (AttributeError, KeyError, TypeError, ValueError, OSError, tifffile.TiffFileError):
        meta = None
    if isinstance(meta, dict) and meta:
        return meta
    if not tif.pages:
        return None
    page = tif.pages[0]
    tags = page.tags
    if not (_has_tag(page, 34361) or _has_tag(page, 34362)):
        return None
    result = {}
    try:
        if 34361 in tags:
            value = tags.valueof(34361)
            if isinstance(value, dict):
                result.update(value)
        if 34362 in tags:
            value = tags.valueof(34362)
            if value is not None:
                result['Stamp'] = value
    except (AttributeError, KeyError, TypeError, ValueError, tifffile.TiffFileError):
        return None
    return result or None


def _sis_metadata_for(tif):
    try:
        meta = tif.sis_metadata
    except (AttributeError, KeyError, TypeError, ValueError, OSError, tifffile.TiffFileError):
        meta = None
    return meta if isinstance(meta, dict) and meta else None


def _fluoview_info(meta):
    info = {'physical': {}, 'T': None, 'C': None, 'Z': None, 'names': [], 'name': '', 'fastest': []}
    if not isinstance(meta, dict):
        return info
    info['name'] = str(meta.get('ImageName') or '').strip()
    dimensions = meta.get('Dimensions')
    if isinstance(dimensions, (list, tuple)):
        for item in dimensions:
            if isinstance(item, dict):
                dim_name = item.get('Name')
                size = item.get('Size')
                resolution = item.get('Resolution')
                unit = item.get('Unit')
            elif isinstance(item, (list, tuple)) and len(item) >= 5:
                dim_name, size, _origin, resolution, unit = item[:5]
            else:
                continue
            axis = _AXIS_MAP.get(str(dim_name or '').strip().upper())
            count = _parse_int(size)
            if axis in 'TCZ' and axis not in info['fastest']:
                info['fastest'].append(axis)
            if axis == 'T' and count and count > 0:
                info['T'] = max(info['T'] or 0, count)
            elif axis == 'C' and count and count > 0:
                info['C'] = max(info['C'] or 0, count)
            elif axis == 'Z':
                if count and count > 0:
                    info['Z'] = max(info['Z'] or 0, count)
                if 'Z' not in info['physical']:
                    um = _length_um(resolution, unit, '\u00b5m')
                    if um is not None and um > 0:
                        info['physical']['Z'] = um
            elif axis in ('X', 'Y'):
                if axis not in info['physical']:
                    um = _length_um(resolution, unit, '\u00b5m')
                    if um is not None and um > 0:
                        info['physical'][axis] = um
    names = meta.get('ChannelNames') or meta.get('Colors') or []
    if isinstance(names, (list, tuple)):
        info['names'] = [str(item) for item in names if item]
    return info


def _sis_info(meta):
    info = {'physical': {}, 'T': None, 'C': None, 'Z': None, 'names': []}
    if not isinstance(meta, dict):
        return info
    for key, axis in (('pixelsizex', 'X'), ('pixelsizey', 'Y')):
        value = _as_float(meta.get(key))
        if value is not None and value > 0:
            um = _length_um(value, None, 'auto')
            if um is not None and um > 0:
                info['physical'][axis] = um
    axes = str(meta.get('axes') or '')
    shape = meta.get('shape')
    if axes and isinstance(shape, (list, tuple)) and len(axes) == len(shape):
        for axis, size in zip(axes.upper(), shape):
            count = _parse_int(size)
            if not (count and count > 0):
                continue
            if axis == 'T':
                info['T'] = count
            elif axis == 'C':
                info['C'] = count
            elif axis == 'Z':
                info['Z'] = count
    return info


def _looks_olympus_xml(desc):
    low = desc.lower()
    return any(token in low for token in
               ('fluoview', 'olympus', 'evident', 'cellsens', '<pixelsize', 'pixelsizex',
                'voxelsizex', '<voxelsize', '<zstep', 'zstep=', '<axis'))


def _looks_olympus(tif, desc):
    if _fluoview_metadata_for(tif) is not None or _sis_metadata_for(tif) is not None:
        return True
    try:
        if bool(getattr(tif, 'is_fluoview', False)) or bool(getattr(tif, 'is_sis', False)):
            return True
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        pass
    if tif.pages and any(_has_tag(tif.pages[0], code) for code in (34361, 34362, 33560)):
        return True
    return _looks_olympus_xml(desc)


def _olympus_regex_physical(desc):
    physical = {}
    patterns = {
        'X': (r'<PixelSizeX\b[^>]*>([^<]+)</PixelSizeX>', r'<VoxelSizeX\b[^>]*>([^<]+)</VoxelSizeX>',
              r'\bPixelSizeX\s*[:=]\s*["\']?([^"\'\r\n<;]+)', r'\bVoxelSizeX\s*[:=]\s*["\']?([^"\'\r\n<;]+)'),
        'Y': (r'<PixelSizeY\b[^>]*>([^<]+)</PixelSizeY>', r'<VoxelSizeY\b[^>]*>([^<]+)</VoxelSizeY>',
              r'\bPixelSizeY\s*[:=]\s*["\']?([^"\'\r\n<;]+)', r'\bVoxelSizeY\s*[:=]\s*["\']?([^"\'\r\n<;]+)'),
        'Z': (r'<ZStep\b[^>]*>([^<]+)</ZStep>', r'<ZStepSize\b[^>]*>([^<]+)</ZStepSize>',
              r'<VoxelSizeZ\b[^>]*>([^<]+)</VoxelSizeZ>',
              r'\b(?:ZStep|ZStepSize|ZSpacing)\s*[:=]\s*["\']?([^"\'\r\n<;]+)'),
    }
    for axis, axis_patterns in patterns.items():
        for pattern in axis_patterns:
            match = re.search(pattern, desc, re.I)
            if match:
                um = _length_um(match.group(1), None, '\u00b5m')
                if um is not None and um > 0:
                    physical[axis] = um
                    break
    for tag in re.finditer(r'<Axis\b([^>]*)/?>', desc, re.I | re.S):
        attrs = _parse_attrs(tag.group(1))
        raw_axis = next((attrs[key] for key in ('name', 'axisname', 'axisid', 'dimid', 'id', 'dim', 'axis')
                         if attrs.get(key)), None)
        axis = _axis_from_identifier(raw_axis)
        if axis in ('X', 'Y', 'Z') and axis not in physical:
            value = next((attrs[key] for key in ('calibration', 'resolution', 'scale', 'pixelsize',
                                                  'voxelsize', 'value', 'spacing') if attrs.get(key)), None)
            um = _length_um(value, attrs.get('unit') or attrs.get('units'), '\u00b5m')
            if um is not None and um > 0:
                physical[axis] = um
    return physical


def _olympus_info(desc, fluoview=None, sis=None):
    info = {'physical': {}, 'T': None, 'C': None, 'Z': None, 'names': [], 'name': ''}
    for source in (_fluoview_info(fluoview), _sis_info(sis)):
        for axis, value in source['physical'].items():
            info['physical'].setdefault(axis, value)
        for key in ('T', 'C', 'Z'):
            if info[key] is None and source.get(key) is not None:
                info[key] = source[key]
        info['names'].extend(source.get('names', []))
        if source.get('name'):
            info['name'] = source['name']
    root = _parse_xml(desc)
    if root is not None:
        counts, names = _xml_counts_and_names(root)
        for key in ('T', 'C', 'Z'):
            if info[key] is None and counts.get(key) is not None:
                info[key] = counts[key]
        info['names'].extend(names)
        for axis, value in _xml_physical_um(root, '\u00b5m').items():
            info['physical'].setdefault(axis, value)
    for axis, value in _olympus_regex_physical(desc).items():
        info['physical'].setdefault(axis, value)
    text_counts = _text_counts(desc)
    for key in ('T', 'C', 'Z'):
        if info[key] is None and text_counts.get(key) is not None:
            info[key] = text_counts[key]
    if not info['names']:
        info['names'] = _text_channel_names(desc)
    return info


def _olympus_series(tif, source, should_cancel):
    indices = _full_page_indices(tif, should_cancel=should_cancel)
    primary = tif.pages[indices[0]]
    info = _olympus_info(
        _page_description(primary),
        _fluoview_metadata_for(tif),
        _sis_metadata_for(tif),
    )
    if info['C'] is None and info['names']:
        info['C'] = len(info['names'])
    dims = _resolve_dims(info['T'], info['C'], info['Z'], len(indices))
    times, channels, depth = dims['T'], dims['C'], dims['Z']
    expected = times * channels * depth
    if len(indices) < expected:
        raise ValueError('Olympus TIFF metadata does not match its TIFF pages')
    physical = {axis: Quantity(value, '\u00b5m')
                for axis, value in info['physical'].items() if value and value > 0}
    fastest = list(info.get('fastest') or [])
    for axis in ('Z', 'C', 'T'):
        if axis not in fastest and {'Z': depth, 'C': channels, 'T': times}[axis] > 1:
            fastest.append(axis)
    strides = _strides_fastest(fastest or ('Z', 'C', 'T'),
                               {'T': times, 'C': channels, 'Z': depth})
    return [_make_series(
        source, 0, info.get('name', ''), primary, times, _channel_names(info['names'], channels),
        depth, 1, indices[:expected], strides, physical,
    )]




def _leica_calibration_from_root(root):
    for elem in root.iter():
        if _local(elem).lower() != 'dimensiondescription':
            continue
        attrs = {str(key).lower(): str(value) for key, value in elem.attrib.items()}
        axis = _axis_from_identifier(attrs.get('dimid') or attrs.get('id') or attrs.get('name') or '')
        if axis != 'X':
            continue
        count = _parse_int(attrs.get('numberofelements') or attrs.get('size') or attrs.get('count')) or 1
        total = _leica_length_um(attrs.get('length'), attrs.get('unit') or attrs.get('unitname'))
        if total is not None and count > 0:
            hit = _plausible_um(total / count)
            if hit is not None:
                return hit
    return None


def _leica_regex_calibration(desc):
    for tag in re.finditer(r'<DimensionDescription\b([^>]*)/?>', desc, re.I | re.S):
        attrs = _parse_attrs(tag.group(1))
        axis = _axis_from_identifier(attrs.get('dimid') or attrs.get('id') or attrs.get('name') or '')
        if axis != 'X':
            continue
        count = _parse_int(attrs.get('numberofelements') or attrs.get('size') or attrs.get('count')) or 1
        total = _leica_length_um(attrs.get('length'), attrs.get('unit') or attrs.get('unitname'))
        if total is not None and count > 0:
            hit = _plausible_um(total / count)
            if hit is not None:
                return hit
    return None


def _zeiss_calibration_from_root(root):
    scaling = _zeiss_scaling_um(root)
    return _plausible_um(scaling.get('X')) or _plausible_um(scaling.get('Y'))


def _nikon_calibration_from_desc(desc, root):
    return _plausible_um(_nikon_calibration_um(desc, root))


def _olympus_calibration_from_desc(desc, root):
    if root is not None:
        physical = _xml_physical_um(root, '\u00b5m')
        for axis in ('X', 'Y'):
            hit = _plausible_um(physical.get(axis))
            if hit is not None:
                return hit
    for axis in ('X', 'Y'):
        hit = _plausible_um(_olympus_regex_physical(desc).get(axis))
        if hit is not None:
            return hit
    return None
