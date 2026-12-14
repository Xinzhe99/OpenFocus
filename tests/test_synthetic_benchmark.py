"""Physical and CLI contracts for the layered synthetic benchmark."""
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools.synthetic_benchmark import layered_metrics, make_layered_stack, main, run_layered
from tools.synthetic_layered_benchmark import (FLAT_CLEARANCE, FLAT_SIZE, HOLDOUT_SCENE, PRIMARY_SCENE,
 SCENE_VARIANTS, composite_layers, make_layered_scene, blur_layer, flat_standard_deviation, over)


def scene():
    return make_layered_scene(192, 256)


def frames(data, count=5, noise=0.0):
    return make_layered_stack(data, count, noise=noise)


def test_layer_planes_blur_each_layer_not_the_composite():
    data = scene()
    stack = frames(data)
    assert len(stack) == 5
    assert all(frame.shape == (192, 256, 3) and frame.dtype == np.uint8 for frame in stack)
    truth, layers = data['ground_truth'], data['layers']
    indices = data['metadata']['focus_indices']
    assert indices == [0, 2, 4]
    near, mid, far = (stack[index].astype(np.float64) for index in indices)
    # A filament inside the opaque foreground is sharp in the near frame and
    # smeared by the far frame's blur.
    filament_region = (slice(93, 107), slice(138, 153))
    assert np.abs(near[filament_region] - truth[filament_region]).mean() < 0.5
    assert np.abs(far[filament_region] - truth[filament_region]).mean() > 2
    # The reserved flat background patch is constant with or without noise.
    flat = (slice(0, FLAT_SIZE), slice(0, FLAT_SIZE))
    assert flat_standard_deviation(stack[0], data['masks'].flat)['mean'] < 0.5
    assert flat_standard_deviation(truth, data['masks'].flat)['mean'] == 0.0


def test_layers_have_distinct_colors_slanted_edges_and_one_pixel_filaments():
    data = scene()
    masks, gt = data['masks'], data['ground_truth']
    assert masks.visible.sum() == gt.shape[0] * gt.shape[1]
    assert masks.filament.sum() > 0 and masks.boundary.sum() > 0 and masks.flat.sum() > 0
    assert not (masks.flat & masks.filament).any()
    assert not (masks.flat & masks.boundary).any()
    assert len({tuple(gt[y, x]) for y, x in zip(*np.where(masks.visible))}) > 100
    assert np.ptp(gt[masks.filament].astype(float)) > 30
    # Filaments must cross a visible-layer contour, not merely decorate one layer.
    visible = data['layer_ids'] == 0
    assert (masks.filament & visible).any()
    flat = masks.flat
    for channel in range(3):
        dx = np.abs(np.diff(gt[:, :, channel].astype(int), axis=1))
        dy = np.abs(np.diff(gt[:, :, channel].astype(int), axis=0))
        assert dx[(flat[:, :-1] & flat[:, 1:])].max() <= 1
        assert dy[(flat[:-1, :] & flat[1:, :])].max() <= 1
    # The flat region sits at least 18 pixels inside the reserved block and
    # away from every foreground pixel, so Gaussian support cannot reach it.
    flat_yx = np.argwhere(flat)
    fg = data['layer_ids'] == 0
    fg_yx = np.argwhere(fg)
    distance = np.sqrt((flat_yx[:, None, 0] - fg_yx[None, :, 0]) ** 2
        + (flat_yx[:, None, 1] - fg_yx[None, :, 1]) ** 2)
    assert distance.min() > FLAT_CLEARANCE
    assert flat.sum() == (FLAT_SIZE - 2 * FLAT_CLEARANCE) ** 2


def test_blur_layer_preserves_coverage_and_zero_sigma_is_identity():
    data = scene()
    rng = np.random.default_rng(9)
    layer = np.dstack([rng.uniform(0, 255, (192, 256)), rng.uniform(0, 255, (192, 256)),
                       rng.uniform(0, 1, (192, 256))])
    assert np.array_equal(blur_layer(layer, 0), layer)
    blurred = blur_layer(layer, 3.0)
    assert blurred.shape == layer.shape and blurred.dtype == layer.dtype
    assert np.allclose(blurred[..., 2], cv2.GaussianBlur(layer[..., 2], (0, 0), 3.0))


def test_composite_order_and_over_reference():
    front = np.full((4, 5, 4), 1.0)
    front[..., 2] = np.linspace(0, 1, 20).reshape(4, 5)
    front[..., :3] *= front[..., 3:4]
    back = np.full((4, 5, 4), 2.0)
    back[..., 3] = 1.0
    reference = front[..., :3] + (1 - front[..., 3:4]) * back[..., :3]
    assert np.allclose(over(front, back), reference)
    assert np.allclose(composite_layers([front, back]), over(front, back))


def test_focus_indices_track_frame_count():
    data = scene()
    for count in (3, 4, 5, 6, 17):
        stack = frames(data, count)
        assert len(stack) == count
        assert all(frame.shape == (192, 256, 3) for frame in stack)


def test_legacy_scene_helpers_keep_depth_only_semantics(monkeypatch):
    import tools.synthetic_benchmark as tool
    data = scene()
    captured = {}
    monkeypatch.setattr(tool, 'make_texture',
        lambda h, w: np.repeat(np.linspace(0, 255, h * w).reshape(h, w)[..., None], 3, axis=2))
    monkeypatch.setattr(tool, 'make_stack',
        lambda gt, depth, count, **kwargs: [np.full(gt.shape, 80, np.uint8)] * count)
    monkeypatch.setattr('core.multi_focus_fusion.MultiFocusFusion', lambda algorithm, **kwargs: SimpleNamespace(
        algorithm=algorithm,
        fuse=lambda input_frames, **kwargs: captured.update(
            frames=len(input_frames), shapes=[frame.shape for frame in input_frames], **kwargs)
            or data['ground_truth'].copy()))
    assert main(['--scene', 'default', '--methods', 'openfocus_a', '--frames', '5']) == 0
    assert captured == {'frames': 5, 'shapes': [(768, 1024, 3)] * 5}


def test_layered_cli_defaults_to_registered_methods(tmp_path, monkeypatch):
    import tools.synthetic_benchmark as tool
    captured = {}
    monkeypatch.setattr(tool, 'run_layered', lambda methods, **kwargs: captured.update(
        methods=methods, **kwargs) or [{'method': method, 'status': 'ok', 'psnr': 40.0, 'ssim': 0.99,
            'mae_boundary': 0.5, 'mae_filament': 0.5, 'flat_standard_deviation': {'mean': 0.0},
            'error_gt12_percent': 0.0, 'seconds': 0.1} for method in methods])
    assert main(['--scene', 'layered', '--frames', '5']) == 0
    assert captured['methods'] == list(tool.LAYERED_METHODS)
    assert captured['n_frames'] == 5 and captured['size'] == (768, 1024)
    assert captured['noise'] == 0.0 and captured['noise_seed'] == 77
    assert captured['exposure_match'] is True and captured['seed'] == 631
    assert captured['variant'] == 'primary' and captured['sort'] == 'asc'
    assert captured['exposure_reference'] is None and captured['bit_depth'] == 8
    assert captured['json_output'] is None


def test_layered_cli_rejects_inapplicable_options(monkeypatch):
    import tools.synthetic_benchmark as tool
    monkeypatch.setattr(tool, 'run_layered', lambda methods, **kwargs: [
        {'method': method, 'psnr': 40.0, 'ssim': 0.99, 'mae_boundary': 0.5, 'mae_filament': 0.5,
         'flat_standard_deviation': {'mean': 0.0}, 'error_gt12_percent': 0.0, 'seconds': 0.1}
        for method in methods])
    with pytest.raises(SystemExit):
        main(['--scene', 'layered', '--frames', '2'])
    with pytest.raises(SystemExit):
        main(['--scene', 'layered', '--methods', 'openfocus_a'])
    with pytest.raises(SystemExit):
        main(['--scene', 'layered', '--methods', *tool.LAYERED_METHODS, 'openfocus_a'])
    with pytest.raises(SystemExit):
        main(['--scene', 'default', '--json-output', 'unused.json'])
    with pytest.raises(SystemExit):
        main(['--scene', 'layered', '--methods', 'openfocus_a', '--json-output', 'unused.json', '--kernel', '17'])
    with pytest.raises(SystemExit):
        main(['--scene', 'default', '--methods', 'openfocus_a', '--width', '256'])
    with pytest.raises(SystemExit):
        main(['--scene', 'default', '--methods', 'openfocus_a', '--no-exposure-match'])
    for layered_only in (['--variant', 'holdout'], ['--exposure-reference', '1'], ['--sort', 'desc'],
                         ['--bit-depth', '16']):
        with pytest.raises(SystemExit):
            main(['--scene', 'default', '--methods', 'openfocus_a', *layered_only])
    with pytest.raises(SystemExit):
        main(['--scene', 'layered', '--frames', '5', '--exposure-reference', '5'])


def test_layered_metrics_use_percentage_and_report_masks():
    data = scene()
    gt = data['ground_truth']
    row = layered_metrics(gt.copy(), data)
    assert row['error_gt12_percent'] == 0.0
    assert row['mae_boundary'] == 0.0 and row['flat_standard_deviation']['mean'] == 0.0
    assert row['mask_counts'] == data['masks'].counts()
    noisy = np.clip(gt.astype(np.float64) + 20, 0, 255).astype(np.uint8)
    assert layered_metrics(noisy, data)['error_gt12_percent'] == 100.0


def test_layered_production_fusion_shape_parameters_and_failures(monkeypatch):
    import tools.synthetic_benchmark as tool
    data = scene()
    captured = {}

    class Fuser:
        def __init__(self, algorithm, **kwargs):
            self.algorithm = algorithm
            captured.setdefault('calls', []).append((algorithm, kwargs))

        def fuse(self, input_frames, **kwargs):
            captured['frames'] = input_frames
            captured['kwargs'] = kwargs
            captured['algorithm'] = self.algorithm
            return np.zeros((192, 257, 3), np.uint8)

    monkeypatch.setattr('core.multi_focus_fusion.MultiFocusFusion', Fuser)
    results = run_layered(('openfocus_a',), n_frames=5, size=(192, 256))
    assert results[0]['status'] == 'error' and 'Expected uint8' in results[0]['error']
    assert captured['frames'] is not None and len(captured['frames']) == 5
    expected = {'thread_count': 1}
    expected.update({key: value for key, value in tool.resolve_fusion_parameters('openfocus_a').items()
                     if key in ('radius', 'smoothing', 'feather')})
    assert captured['kwargs'] == expected


def test_layered_scene_rejects_undersized_non_square_input():
    for variant, spec in SCENE_VARIANTS.items():
        for shape in ((58, 100), (58, 58)):
            data = make_layered_scene(*shape, variant=variant)
            assert data['ground_truth'].shape == (*shape, 3)
            assert data['masks'].flat.sum() == (FLAT_SIZE - 2 * FLAT_CLEARANCE) ** 2
            assert np.all(data['ground_truth'][data['masks'].flat] == spec.flat_color)
            assert data['masks'].filament.any() and data['masks'].boundary.any()
    with pytest.raises(ValueError, match='at least'):
        make_layered_scene(57, 100)


def test_layered_cli_writes_report_and_reads_it_back(tmp_path, monkeypatch):
    import tools.synthetic_benchmark as tool
    reference = make_layered_scene(768, 1024)['ground_truth']
    monkeypatch.setattr('core.multi_focus_fusion.MultiFocusFusion', lambda algorithm, **kwargs: SimpleNamespace(
        algorithm=algorithm, fusion_details=SimpleNamespace(parameters={}),
        fuse=lambda input_frames, **kwargs: np.clip(
            np.asarray(input_frames[2], np.float64) * 0.5 + np.asarray(reference, np.float64) * 0.5,
            0, 255).astype(np.uint8)))
    json_output = tmp_path / 'report.json'
    assert main(['--scene', 'layered', '--frames', '3', '--json-output', str(json_output)]) == 0
    text = json_output.read_text(encoding='utf-8')
    report = json.loads(text)
    assert report['schema'] == 'openfocus.layered-benchmark/v1'
    assert report['frame_count'] == 3 and report['size'] == [1024, 768]
    assert report['variant'] == 'primary' and report['dtype'] == 'uint8' and report['peak'] == 255.0
    assert report['sort'] == 'asc' and report['exposure_reference'] is None
    assert len(report['results']) == len(tool.LAYERED_METHODS)
    assert all(np.isfinite(value) for value in report['results'][0]['mask_counts'].values())
    assert report['scene_metadata']['focus_indices'] == [0, 1, 2]
    assert report['scene_metadata']['frame_count'] == 3
    for row in report['results']:
        assert row['status'] == 'ok'
        assert json.dumps(row, allow_nan=False)
    assert 'NaN' not in text and 'Infinity' not in text


def test_holdout_scene_is_independent_geometry_with_shared_rules():
    primary = make_layered_scene(192, 256, variant='primary')
    holdout = make_layered_scene(192, 256, variant='holdout')
    assert set(SCENE_VARIANTS) == {'primary', 'holdout'}
    assert PRIMARY_SCENE is not HOLDOUT_SCENE
    assert not np.array_equal(primary['ground_truth'], holdout['ground_truth'])
    for data in (primary, holdout):
        gt, mask = data['ground_truth'], data['masks']
        assert gt.shape == (192, 256, 3) and gt.dtype == np.uint8
        assert mask.visible.sum() == gt.shape[0] * gt.shape[1]
        assert mask.filament.sum() > 0 and mask.boundary.sum() > 0
        assert mask.flat.sum() == (FLAT_SIZE - 2 * FLAT_CLEARANCE) ** 2
        assert flat_standard_deviation(gt, mask.flat)['mean'] == 0.0
        assert np.array_equal(gt, np.rint(np.clip(data['noiseless_composite'], 0, 255)).astype(np.uint8))
        assert (mask.filament & (data['layer_ids'] == 0)).any()
        flat_yx, fg_yx = np.argwhere(mask.flat), np.argwhere(data['layer_ids'] == 0)
        distance = np.sqrt(((flat_yx[:, None] - fg_yx[None, :]) ** 2).sum(-1))
        assert distance.min() > FLAT_CLEARANCE
    # The reserved patch keeps each scene's own flat colour.
    assert tuple(primary['ground_truth'][20, 20]) == PRIMARY_SCENE.flat_color
    assert tuple(holdout['ground_truth'][20, 20]) == HOLDOUT_SCENE.flat_color
    # The solid occluder moved: primary right-of-centre, holdout left-of-centre.
    assert tuple(primary['ground_truth'][122, 174]) == PRIMARY_SCENE.solid_color
    assert tuple(holdout['ground_truth'][126, 87]) == HOLDOUT_SCENE.solid_color
    # Reversed foreground slope: the fg polygon top edge rises with x in the
    # primary and falls with x in the holdout.  Filaments are excluded so the
    # thin crossing strands cannot set the topmost row.
    def top_edge(data):
        polygon = (data['layer_ids'] == 0) & ~data['masks'].filament
        columns = np.arange(int(0.10 * 256), int(0.42 * 256))
        tops = np.array([np.argmax(polygon[:, x]) for x in columns])
        return np.corrcoef(columns, tops)[0, 1]
    assert top_edge(primary) < 0 < top_edge(holdout)
    # Wider filaments on the opposite slant.
    assert HOLDOUT_SCENE.filament_band[1] - HOLDOUT_SCENE.filament_band[0] > \
        PRIMARY_SCENE.filament_band[1] - PRIMARY_SCENE.filament_band[0]
    assert not np.array_equal(primary['masks'].filament, holdout['masks'].filament)


def test_sixteen_bit_scene_keeps_genuine_low_bits():
    data = make_layered_scene(192, 256, dtype=np.uint16)
    gt, eight = data['ground_truth'], make_layered_scene(192, 256, dtype=np.uint8)['ground_truth']
    assert gt.dtype == np.uint16 and data['metadata']['dtype'] == 'uint16'
    assert data['metadata']['peak'] == 65535.0
    assert np.array_equal(gt, np.rint(np.clip(data['noiseless_composite'] * 257.0, 0, 65535)).astype(np.uint16))
    assert flat_standard_deviation(gt, data['masks'].flat)['mean'] == 0.0
    # The 16-bit values leave the 8-bit x 257 grid: low bits carry real content.
    residual = gt.astype(np.int64) - eight.astype(np.int64) * 257
    assert np.abs(residual).max() >= 1 and (residual != 0).mean() > 0.1
    stack = make_layered_stack(data, 5)
    assert all(frame.dtype == np.uint16 and frame.shape == (192, 256, 3) for frame in stack)
    assert np.array_equal(stack[0], make_layered_stack(data, 5)[0])


def test_run_layered_passes_variant_reference_sort_and_depth(monkeypatch):
    import tools.synthetic_benchmark as tool
    captured = {}

    class Fuser:
        def __init__(self, algorithm, **kwargs):
            captured['init'] = kwargs
            self.algorithm = algorithm
            self.fusion_details = SimpleNamespace(parameters={})

        def fuse(self, input_frames, **kwargs):
            captured['frames'] = input_frames
            # Production returns the 0..255 float32 domain for 16-bit sources;
            # run_layered must quantize it back to uint16 like the CLI does.
            return np.full((192, 256, 3), 128.0, np.float32)

    monkeypatch.setattr('core.multi_focus_fusion.MultiFocusFusion', Fuser)
    results = run_layered(('openfocus_a',), n_frames=5, size=(192, 256), variant='holdout',
                          exposure_reference=2, sort='desc', bit_depth=16)
    assert results[0]['status'] == 'ok'
    assert results[0]['output_dtype'] == 'uint16'
    assert captured['init']['sort_mode'] == 'desc' and captured['init']['exposure_reference_index'] == 2
    assert captured['init']['exposure_match'] is True and captured['init']['use_gpu'] is False
    assert captured['frames'][0].dtype == np.uint16


def test_layered_cli_error_row_exits_nonzero(monkeypatch, capsys):
    import tools.synthetic_benchmark as tool
    ok = {'method': 'openfocus_a', 'status': 'ok', 'psnr': 40.0, 'ssim': 0.99, 'mae_boundary': 0.5,
          'mae_filament': 0.5, 'flat_standard_deviation': {'mean': 0.0}, 'error_gt12_percent': 0.0, 'seconds': 0.1}
    monkeypatch.setattr(tool, 'run_layered', lambda methods, **kwargs: [
        dict(ok), {'method': 'openfocus_b', 'status': 'error', 'error': 'RuntimeError: Fusion returned no result',
                   'seconds': None}, dict(ok, method='openfocus_c')])
    assert main(['--scene', 'layered', '--frames', '5']) == 1
    output = capsys.readouterr().out
    assert 'ERROR' in output and 'Fusion returned no result' in output


def test_layered_report_rejects_nan_metrics(tmp_path, monkeypatch):
    import tools.synthetic_benchmark as tool
    data = make_layered_scene(192, 256)
    monkeypatch.setattr('core.multi_focus_fusion.MultiFocusFusion', lambda algorithm, **kwargs: SimpleNamespace(
        algorithm=algorithm, fusion_details=SimpleNamespace(parameters={}),
        fuse=lambda input_frames, **kwargs: data['ground_truth'].copy()))
    monkeypatch.setattr(tool, 'layered_metrics', lambda fused, scene, peak=255.0: {
        'psnr': float('nan'), 'ssim': 1.0, 'mae_full': 0.0, 'mae_boundary': 0.0,
        'mae_boundary_channels': [0.0, 0.0, 0.0], 'mae_filament': 0.0, 'mae_flat': 0.0,
        'flat_standard_deviation': {'per_channel': [0.0], 'mean': 0.0},
        'error_gt12_percent': 0.0, 'mask_counts': scene['masks'].counts()})
    with pytest.raises(ValueError):
        run_layered(('openfocus_a',), n_frames=3, size=(192, 256), json_output=tmp_path / 'nan.json')