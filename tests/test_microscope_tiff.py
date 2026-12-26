"""Multi-layer microscope TIFF metadata, calibration, and group decoding contracts."""
import numpy as np
import pytest
import tifffile

from core import ome_tiff
from core._microscope_tiff import (
    extract_microscope_calibration_um_from_desc,
    extract_microscope_calibration_um_from_tiff,
)
from utils.scalebar import detect_px_size_um


def _channel_volume(channels=2, depth=3, height=6, width=8, dtype=np.uint16):
    volume = np.empty((channels, depth, height, width), dtype=dtype)
    for channel, z in np.ndindex(volume.shape[:2]):
        volume[channel, z] = 1000 + channel * 1000 + z * 100
    return volume


def _assert_group_values(tif, series, volume):
    for group in series.groups():
        entries, _icc, x_scale, y_scale, transposed = ome_tiff.load_ome_group(tif, group, 1.0)
        assert (x_scale, y_scale, transposed) == (1.0, 1.0, False)
        assert len(entries) == series.depth
        for z, entry in enumerate(entries):
            np.testing.assert_array_equal(entry[1], volume[group.channel_index, z])


def test_imagej_hyperstack_groups_metadata_and_planes(tmp_path):
    # ImageJ default XYCZT order: C fastest, then Z, then T.
    volume = np.empty((2, 3, 2, 6, 8), np.uint16)
    for t, z, c in np.ndindex(volume.shape[:3]):
        volume[t, z, c] = 1000 + t * 3000 + c * 700 + z * 100
    path = tmp_path / 'hyper.tif'
    tifffile.imwrite(
        path, volume, imagej=True, photometric='minisblack', resolution=(2.0, 2.0),
        metadata={
            'axes': 'TZCYX', 'spacing': 1.5, 'unit': 'micron', 'finterval': 2.0,
            'order': 'XYCZT',
        },
    )
    assert ome_tiff.is_ome_tiff(path)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert (series.times, len(series.channels), series.depth, series.samples) == (2, 2, 3, 1)
    assert series.regular_stack is False
    assert series.physical_sizes['X'].as_micrometres() == pytest.approx(0.5)
    assert series.physical_sizes['Y'].as_micrometres() == pytest.approx(0.5)
    assert series.physical_sizes['Z'].as_micrometres() == pytest.approx(1.5)
    assert series.time_increment.value == pytest.approx(2.0)
    assert series.time_increment.unit == 's'
    assert series.page_indices == tuple(range(12))
    group = next(series.groups())
    assert tuple(group.indices()) == (0, 2, 4)
    group = list(series.groups())[3]
    assert (group.time_index, group.channel_index) == (1, 1)
    assert tuple(group.indices()) == (7, 9, 11)
    with tifffile.TiffFile(path) as tif:
        for group in series.groups():
            entries, *_ = ome_tiff.load_ome_group(tif, group, 1.0)
            for z, entry in enumerate(entries):
                np.testing.assert_array_equal(entry[1], volume[group.time_index, z, group.channel_index])


def test_imagej_single_channel_z_stack_opens_as_regular_and_calibrates(tmp_path):
    volume = np.stack([np.full((6, 8), 1000 + z, np.uint16) for z in range(4)])
    path = tmp_path / 'zstack.tif'
    tifffile.imwrite(
        path, volume, imagej=True, photometric='minisblack', resolution=(2.0, 2.0),
        metadata={'axes': 'ZYX', 'unit': 'micron'},
    )
    assert ome_tiff.is_ome_tiff(path) is False
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.regular_stack is True
    assert (series.times, len(series.channels), series.depth) == (1, 1, 4)
    assert series.physical_sizes['X'].as_micrometres() == pytest.approx(0.5)
    assert detect_px_size_um(str(path)) == pytest.approx(0.5)
    with tifffile.TiffFile(path) as tif:
        entries, *_ = ome_tiff.load_ome_group(tif, next(series.groups()), 1.0)
    for z, entry in enumerate(entries):
        np.testing.assert_array_equal(entry[1], volume[z])


def test_imagej_rgb_samples_take_color_plane_path(tmp_path):
    volume = np.stack([
        np.stack([np.full((6, 8, 3), value, np.uint8) for value in (10, 20, 30)], axis=0)[z]
        for z in range(2)
    ])
    path = tmp_path / 'rgb.tif'
    tifffile.imwrite(
        path, volume, imagej=True, photometric='rgb', resolution=(2.0, 2.0),
        metadata={'axes': 'ZYXS', 'unit': 'micron'},
    )
    assert ome_tiff.is_ome_tiff(path) is False
    series, = ome_tiff.inspect_ome_tiff(path)
    assert (series.depth, series.samples, len(series.channels)) == (2, 3, 1)
    with tifffile.TiffFile(path) as tif:
        entries, *_ = ome_tiff.load_ome_group(tif, next(series.groups()), 1.0)
    for z, entry in enumerate(entries):
        np.testing.assert_array_equal(entry[1], volume[z][:, :, ::-1])


def test_zeiss_xml_scaling_and_multichannel_z_stack(tmp_path):
    volume = _channel_volume()
    description = """<ImageDocument><Metadata><Scaling>
<Distance Id="X"><Value>2.5e-7</Value></Distance>
<Distance Id="Y"><Value>2.5e-7</Value></Distance>
<Distance Id="Z"><Value>5e-7</Value></Distance>
</Scaling><Image SizeX="8" SizeY="6" SizeZ="3" SizeC="2" SizeT="1">
<Channel Name="DAPI"/><Channel Name="GFP"/></Image></Metadata></ImageDocument>"""
    path = tmp_path / 'zeiss-xml.tif'
    tifffile.imwrite(path, volume, photometric='minisblack', description=description)
    assert ome_tiff.is_ome_tiff(path)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.channels == ('DAPI', 'GFP')
    assert (series.times, series.depth, series.samples) == (1, 3, 1)
    assert series.physical_sizes['X'].as_micrometres() == pytest.approx(0.25)
    assert series.physical_sizes['Y'].as_micrometres() == pytest.approx(0.25)
    assert series.physical_sizes['Z'].as_micrometres() == pytest.approx(0.5)
    assert detect_px_size_um(str(path)) == pytest.approx(0.25)
    assert extract_microscope_calibration_um_from_desc(description) == pytest.approx(0.25)
    with tifffile.TiffFile(path) as tif:
        assert extract_microscope_calibration_um_from_tiff(tif) == pytest.approx(0.25)
        _assert_group_values(tif, series, volume)


def test_zeiss_lsm_metadata_filters_thumbnails_and_extracts_channels(tmp_path, monkeypatch):
    volume = _channel_volume()
    path = tmp_path / 'stack.lsm'
    with tifffile.TiffWriter(path) as writer:
        for channel in range(2):
            for z in range(3):
                writer.write(volume[channel, z], photometric='minisblack')
                writer.write(np.zeros((2, 2), np.uint16), photometric='minisblack', subfiletype=1)
    metadata = {
        'DimensionX': 8, 'DimensionY': 6, 'DimensionZ': 3, 'DimensionTime': 1,
        'DimensionChannels': 2, 'VoxelSizeX': 2.5e-7, 'VoxelSizeY': 2.5e-7,
        'VoxelSizeZ': 5e-7, 'TimeIntervall': 1.5,
        'ChannelColors': {'ColorNames': ['DAPI', 'GFP']},
    }
    monkeypatch.setattr(tifffile.TiffFile, 'lsm_metadata', property(lambda _self: metadata))
    assert ome_tiff.OME_TIFF_SUFFIXES >= {'.lsm'}
    assert ome_tiff.is_ome_tiff(path)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.channels == ('DAPI', 'GFP')
    assert (series.times, series.depth, series.samples) == (1, 3, 1)
    assert series.page_indices == (0, 2, 4, 6, 8, 10)
    assert series.physical_sizes['X'].as_micrometres() == pytest.approx(0.25)
    assert series.physical_sizes['Y'].as_micrometres() == pytest.approx(0.25)
    assert series.physical_sizes['Z'].as_micrometres() == pytest.approx(0.5)
    assert series.time_increment.value == pytest.approx(1.5)
    assert detect_px_size_um(str(path)) == pytest.approx(0.25)
    with tifffile.TiffFile(path) as tif:
        _assert_group_values(tif, series, volume)


def test_zeiss_lsm_single_ifd_multichannel_planar_extracts_one_channel(tmp_path, monkeypatch):
    volume = _channel_volume().transpose(1, 2, 3, 0)  # Z, Y, X, C contig
    path = tmp_path / 'planar.lsm'
    with tifffile.TiffWriter(path) as writer:
        for z in range(3):
            writer.write(volume[z], photometric='minisblack', planarconfig='contig')
            writer.write(np.zeros((2, 2), np.uint16), photometric='minisblack', subfiletype=1)
    metadata = {
        'DimensionX': 8, 'DimensionY': 6, 'DimensionZ': 3, 'DimensionTime': 1,
        'DimensionChannels': 2, 'VoxelSizeX': 2.5e-7, 'VoxelSizeY': 2.5e-7,
        'VoxelSizeZ': 5e-7, 'TimeIntervall': 1.0,
    }
    monkeypatch.setattr(tifffile.TiffFile, 'lsm_metadata', property(lambda _self: metadata))
    series, = ome_tiff.inspect_ome_tiff(path)
    assert (series.channels, series.depth, series.samples) == (('', ''), 3, 1)
    assert series.page_indices == (0, 2, 4)
    with tifffile.TiffFile(path) as tif:
        for channel, group in enumerate(series.groups()):
            entries, *_ = ome_tiff.load_ome_group(tif, group, 1.0)
            for z, entry in enumerate(entries):
                np.testing.assert_array_equal(entry[1], volume[z, :, :, channel])


def test_leica_xml_dimensions_channels_and_calibration(tmp_path):
    volume = _channel_volume()
    description = """<LMSDataContainerHeader Version="2">
<Element><ImageDescription><Dimensions>
<DimensionDescription DimID="1" NumberOfElements="8" Length="4.0" Unit="um"/>
<DimensionDescription DimID="2" NumberOfElements="6" Length="3.0" Unit="um"/>
<DimensionDescription DimID="3" NumberOfElements="3" Length="1.8" Unit="um"/>
<DimensionDescription DimID="4" NumberOfElements="1" Length="1" Unit="s"/>
<DimensionDescription DimID="5" NumberOfElements="2" Length="2" Unit="1"/>
</Dimensions><Channels>
<ChannelDescription ChannelTag="0" Name="DAPI" LUTName="Blue"/>
<ChannelDescription ChannelTag="1" Name="GFP" LUTName="Green"/>
</Channels></ImageDescription></Element></LMSDataContainerHeader>"""
    path = tmp_path / 'leica.tif'
    tifffile.imwrite(path, volume, photometric='minisblack', description=description)
    assert ome_tiff.is_ome_tiff(path)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.channels == ('DAPI', 'GFP')
    assert (series.times, series.depth, series.samples) == (1, 3, 1)
    assert series.physical_sizes['X'].as_micrometres() == pytest.approx(0.5)
    assert series.physical_sizes['Y'].as_micrometres() == pytest.approx(0.5)
    assert series.physical_sizes['Z'].as_micrometres() == pytest.approx(0.6)
    assert detect_px_size_um(str(path)) == pytest.approx(0.5)
    assert extract_microscope_calibration_um_from_desc(description) == pytest.approx(0.5)
    with tifffile.TiffFile(path) as tif:
        assert extract_microscope_calibration_um_from_tiff(tif) == pytest.approx(0.5)
        _assert_group_values(tif, series, volume)


def test_nikon_parameter_description_counts_channels_and_calibration(tmp_path):
    volume = _channel_volume()
    description = """NIS-Elements
dCalibration=0.325
Z-Series, Step=0.75
Channels=2
ChannelName=CH1
ChannelName=CH2
ZSlices=3
TimePoints=1"""
    path = tmp_path / 'nikon.tif'
    tifffile.imwrite(path, volume, photometric='minisblack', description=description)
    assert ome_tiff.is_ome_tiff(path)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.channels == ('CH1', 'CH2')
    assert (series.times, series.depth, series.samples) == (1, 3, 1)
    assert series.physical_sizes['X'].as_micrometres() == pytest.approx(0.325)
    assert series.physical_sizes['Y'].as_micrometres() == pytest.approx(0.325)
    assert series.physical_sizes['Z'].as_micrometres() == pytest.approx(0.75)
    assert detect_px_size_um(str(path)) == pytest.approx(0.325)
    assert extract_microscope_calibration_um_from_desc(description) == pytest.approx(0.325)
    with tifffile.TiffFile(path) as tif:
        _assert_group_values(tif, series, volume)


def test_olympus_evident_xml_counts_channels_and_calibration(tmp_path):
    volume = _channel_volume()
    description = """<Olympus><ImageDescription>
<PixelSizeX>0.325</PixelSizeX>
<PixelSizeY>0.325</PixelSizeY>
<ZStep>1.25</ZStep>
<ZSlices>3</ZSlices>
<TimePoints>1</TimePoints>
<Channels>2</Channels>
<ChannelDescriptions>
<ChannelDescription Name="DAPI"/><ChannelDescription Name="GFP"/>
</ChannelDescriptions>
</ImageDescription></Olympus>"""
    path = tmp_path / 'olympus.tif'
    tifffile.imwrite(path, volume, photometric='minisblack', description=description)
    assert ome_tiff.is_ome_tiff(path)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.channels == ('DAPI', 'GFP')
    assert (series.times, series.depth, series.samples) == (1, 3, 1)
    assert series.physical_sizes['X'].as_micrometres() == pytest.approx(0.325)
    assert series.physical_sizes['Y'].as_micrometres() == pytest.approx(0.325)
    assert series.physical_sizes['Z'].as_micrometres() == pytest.approx(1.25)
    assert detect_px_size_um(str(path)) == pytest.approx(0.325)
    assert extract_microscope_calibration_um_from_desc(description) == pytest.approx(0.325)
    with tifffile.TiffFile(path) as tif:
        _assert_group_values(tif, series, volume)


@pytest.mark.parametrize('description, expected', [
    ('<Axis Name="X" Resolution="0.42" Unit="um"/>', 0.42),
    ('<Evident><PixelSize><X>0.55</X><Y>0.55</Y></PixelSize></Evident>', 0.55),
    ('<ImageDocument><Scaling><Distance Id="X"><Value>2.5e-7</Value></Distance></Scaling></ImageDocument>', 0.25),
    ('<LMSDataContainerHeader><DimensionDescription DimID="1" NumberOfElements="20" Length="7.0" Unit="um"/></LMSDataContainerHeader>', 0.35),
    ('dCalibration=0.29\n', 0.29),
])
def test_shared_calibration_extractor_description_formats(description, expected):
    assert extract_microscope_calibration_um_from_desc(description) == pytest.approx(expected)


def test_vendor_ome_without_channel_elements_synthesizes_channels(tmp_path):
    volume = _channel_volume(2, 3, 6, 8)
    xml = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0" Name="Vendor"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" '
        'Type="uint16" SizeX="8" SizeY="6" SizeZ="3" SizeC="2" SizeT="1">'
        '<TiffData IFD="0" PlaneCount="6"/></Pixels></Image></OME>'
    )
    path = tmp_path / 'vendor-no-channel.ome.tif'
    tifffile.imwrite(path, volume, ome=False, metadata=None, photometric='minisblack', description=xml)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.channels == ('', '')
    assert (series.times, series.depth, series.samples) == (1, 3, 1)
    with tifffile.TiffFile(path) as tif:
        _assert_group_values(tif, series, volume)


def _write_packed_ome(path, array, bits):
    import imagecodecs
    original = imagecodecs.packints_encode

    def compat(data, bitspersample, axis=0, **kwargs):
        try:
            return original(data, bitspersample, axis=axis, **kwargs)
        except TypeError:
            return original(np.ascontiguousarray(data).reshape(-1), bitspersample, **kwargs)

    xml = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" '
        f'Type="uint16" SizeX="{array.shape[1]}" SizeY="{array.shape[0]}" '
        'SizeZ="1" SizeC="1" SizeT="1">'
        '<Channel ID="Channel:0:0"/><TiffData IFD="0" PlaneCount="1"/></Pixels></Image></OME>'
    )
    imagecodecs.packints_encode = compat
    try:
        tifffile.imwrite(path, array, ome=False, metadata=None, photometric='minisblack',
                         bitspersample=bits, description=xml)
    finally:
        imagecodecs.packints_encode = original


@pytest.mark.parametrize('bits', [10, 12, 14])
def test_packed_unsigned_uint16_ome_planes_scale_to_full_range(tmp_path, bits):
    maximum = (1 << bits) - 1
    array = np.array([[0, 1, maximum // 2, maximum], [maximum // 4, maximum // 2, maximum, 1]],
                     dtype=np.uint16)
    path = tmp_path / f'packed-{bits}.ome.tif'
    _write_packed_ome(path, array, bits)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.dtype == np.uint16
    with tifffile.TiffFile(path) as tif:
        entries, *_ = ome_tiff.load_ome_group(tif, next(series.groups()), 1.0)
    expected = np.rint(array.astype(np.float32) * (65535.0 / maximum)).astype(np.uint16)
    np.testing.assert_array_equal(entries[0][1], expected)
    assert entries[0][1].max() == 65535


def test_planar_config_two_rgb_ome_plane_decodes_to_bgr(tmp_path):
    xml = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        '<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" '
        'SizeX="5" SizeY="4" SizeZ="2" SizeC="3" SizeT="1">'
        '<Channel ID="Channel:0:0" SamplesPerPixel="3" Name="RGB"/>'
        '<TiffData IFD="0" PlaneCount="2"/></Pixels></Image></OME>'
    )
    path = tmp_path / 'planar-rgb.tif'
    planes = [np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5) + z * 10 for z in range(2)]
    with tifffile.TiffWriter(path) as writer:
        for index, plane in enumerate(planes):
            writer.write(plane, photometric='rgb', planarconfig='separate',
                         description=xml if index == 0 else None)
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.samples == 3
    with tifffile.TiffFile(path) as tif:
        entries, *_ = ome_tiff.load_ome_group(tif, next(series.groups()), 1.0)
    for z, entry in enumerate(entries):
        np.testing.assert_array_equal(entry[1], planes[z][::-1, :, :].transpose(1, 2, 0))


def test_single_channel_single_time_zeiss_xml_is_not_auto_grouped(tmp_path):
    path = tmp_path / 'single-zeiss.tif'
    description = '<ImageDocument><Metadata><Scaling><Distance Id="X"><Value>2.5e-7</Value></Distance></Scaling></Metadata></ImageDocument>'
    tifffile.imwrite(path, np.zeros((3, 6, 8), np.uint16), photometric='minisblack', description=description)
    assert ome_tiff.is_ome_tiff(path) is False
    series, = ome_tiff.inspect_ome_tiff(path)
    assert series.regular_stack is True
    assert detect_px_size_um(str(path)) == pytest.approx(0.25)
