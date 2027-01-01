import json
import os
import shutil

import cv2
import numpy as np
import pytest

from core.cli import build_parser, run_cli
from core.recipes import capture_project_recipe, capture_recipe, load_recipe, run_recipe, save_recipe, validate_recipe
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH


def _stack(folder, count=2, edge=64):
    folder.mkdir()
    for index in range(count):
        image = np.zeros((edge, edge, 3), dtype=np.uint8)
        image[8 + index * 8:40 + index * 8, 8:40] = 100 + index * 50
        assert cv2.imwrite(str(folder / f"{index}.png"), image)


def _write_project(path, settings, sources=None, version=3, **extra):
    payload = {"openfocus_project": version, "sources": sources or [str(path.parent / "gone.png")], "settings": settings}
    payload.update(extra)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _patch_fuse(monkeypatch, cli, grouped):
    seen = []
    if grouped:
        monkeypatch.setattr(cli, "_fuse_grouped", lambda paths, *_: (seen.append([os.path.basename(p) for p in paths]), np.zeros((64, 64, 3), np.uint8))[1])
    else:
        monkeypatch.setattr(cli, "_fuse_stack", lambda imgs, *_: (seen.append(len(imgs)), np.zeros((64, 64, 3), np.uint8))[1])
    return seen


def test_legacy_openfocus_recipe_restores_old_explicit_parameters(tmp_path):
    path = tmp_path / 'old.json'
    path.write_text(json.dumps({'version': 1, 'input': ['stack'], 'output': 'result.png',
        'options': {'method': 'openfocus_b', 'fusion_parameters': {'kernel_size': 13, 'depth_smoothing': 1.2}}}), encoding='utf-8')
    recipe = load_recipe(path)
    assert recipe['options']['fusion_parameters'] == {'radius': 6, 'smoothing': 5., 'feather': 0}
    target = tmp_path / 'updated.json'
    save_recipe(target, recipe)
    saved = json.loads(target.read_text(encoding='utf-8'))
    assert saved['version'] == 2 and saved['options']['fusion_parameters'] == recipe['options']['fusion_parameters']


def test_capture_relocate_execute_and_watermark(tmp_path):
    original = tmp_path / "original"
    original.mkdir()
    _stack(original / "stack")
    path = original / "recipe.json"
    saved = capture_recipe(path, ["-i", str(original / "stack"), "-o", str(original / "result.png"),
                                  "-m", "dct", "--param", "kernel_size=9", "--cpu"])
    assert saved == load_recipe(path) and saved["options"]["fusion_parameters"]["kernel_size"] == 9
    moved = tmp_path / "moved"
    shutil.move(str(original), str(moved))
    moved_path = moved / "recipe.json"
    assert run_recipe(moved_path, dry_run=True, experimental=True) == 0 and not (moved / "result.png").exists()
    assert run_recipe(moved_path, experimental=True) == 0 and cv2.imread(str(moved / "result.png")) is not None

    stack = tmp_path / 'wm_stack'
    _stack(stack, edge=256)
    plain, marked, wm_recipe = tmp_path / 'plain.png', tmp_path / 'marked.png', tmp_path / 'watermark.json'
    base = ['-i', str(stack), '--align', 'none', '--cpu']
    assert run_cli([*base, '-o', str(plain)]) == 0
    capture_recipe(wm_recipe, [*base, '-o', str(marked), '--watermark=-OpenFocus', '--watermark-opacity', '0.75', '--watermark-density', 'dense'])
    assert run_recipe(wm_recipe) == 0
    plain_px, marked_px = cv2.imread(str(plain)), cv2.imread(str(marked))
    assert marked_px is not None and marked_px.shape == plain_px.shape and not np.array_equal(plain_px, marked_px)


def test_command_create_experimental_and_legacy_opt_in(tmp_path, capsys):
    stack = tmp_path / "stack"
    _stack(stack)
    recipe = tmp_path / "recipe.json"
    assert run_cli(["recipe", "create", str(recipe), "-i", str(stack), "-d", str(tmp_path / "results"), "-m", "stackmffv4", "--experimental"]) == 0
    opts = load_recipe(recipe)['options']
    assert opts['method'] == 'stackmffv4' and 'experimental' not in opts
    assert run_cli(["recipe", "run", str(recipe), "--dry-run"]) == 2
    assert run_cli(["recipe", "run", str(recipe), "--dry-run", "--experimental"]) == 0 and not (tmp_path / "results").exists()

    leg_recipe, output = tmp_path / 'leg.json', tmp_path / 'result.png'
    assert run_cli(['recipe', 'create', str(leg_recipe), '-i', str(stack), '-o', str(output), '-m', 'stackmffv3', '--legacy']) == 0
    assert 'legacy' not in load_recipe(leg_recipe)['options']
    assert run_cli(['recipe', 'run', str(leg_recipe), '--dry-run']) == 2 and '--legacy' in capsys.readouterr().err
    assert run_cli(['recipe', 'run', str(leg_recipe), '--dry-run', '--legacy']) == 0
    assert run_recipe(leg_recipe, dry_run=True, experimental=True) == 0 and not output.exists()


@pytest.mark.parametrize("change", [
    {"version": 3}, {"version": True}, {"extra": 1}, {"input": []}, {"input": ["/absolute"]}, {"output": "out.unknown"},
    {"options": {"threads": -1}}, {"options": {"cpu": 1}}, {"options": {"method": "unknown"}}, {"options": {"unknown": 1}},
    {"options": {"method": "dct", "fusion_parameters": {"kernel_size": 2}}}, {"options": {"scale_um": float("nan")}},
    {"project_settings": {"sources": ["secret"]}},
])
def test_invalid_recipes_rejected(tmp_path, change):
    recipe = {"version": 1, "input": ["stack"], "output": "out.png", **change}
    with pytest.raises(ValueError):
        validate_recipe(recipe, tmp_path / "recipe.json")


@pytest.mark.parametrize('options', [
    {'method': 'dct', 'group_size': 2, 'auto_background': 'auto'},
    {'method': 'dct', 'native_raw': True, 'auto_background': 'auto'},
    {'method': 'dct', 'keep_soft_parts': True},
])
def test_recipe_rejects_incompatible_execution_options(tmp_path, options):
    recipe = {'version': 2, 'input': ['stack'], 'output': 'out.png', 'options': options}
    with pytest.raises(ValueError):
        validate_recipe(recipe, tmp_path / 'recipe.json')
    with pytest.raises(ValueError):
        save_recipe(tmp_path / 'recipe.json', recipe)
    assert not (tmp_path / 'recipe.json').exists()


def test_recipe_io_guards_and_cli_rejection(tmp_path, monkeypatch):
    from utils import project_file

    _stack(tmp_path / 'stack')
    rpath = tmp_path / 'recipe.json'
    assert run_cli(['recipe', 'create', str(rpath), '-i', str(tmp_path / 'stack'),
                    '-o', str(tmp_path / 'out.png'), '-m', 'dct', '--group-size', '2', '--auto-background']) == 2
    assert not rpath.exists()

    dup = tmp_path / "dup.json"
    dup.write_text('{"version":1,"version":1,"input":["a"],"output":"out.png"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_recipe(dup)
    with pytest.raises(ValueError):
        save_recipe(rpath, {"version": 1, "input": [], "output": "out.png"})
    assert not rpath.exists()

    rpath.write_text('original', encoding='utf-8')
    monkeypatch.setattr(project_file.os, 'replace', lambda *_: (_ for _ in ()).throw(OSError('replace failed')))
    with pytest.raises(OSError, match='replace failed'):
        save_recipe(rpath, {'version': 1, 'input': ['stack'], 'output': 'out.png'})
    assert rpath.read_text(encoding='utf-8') == 'original'


def test_legacy_project_capture_and_grouping_sharpen(tmp_path, monkeypatch):
    from utils import output_sharpen

    _stack(tmp_path / "old")
    _stack(tmp_path / "replacement")
    project = tmp_path / "old.ofproj"
    _write_project(project, {"fusion_method": "dct", "kernel_size": 9, "tile_enabled": False,
                             "tile_block_size": 512, "tile_overlap": 128, "tile_threshold": 1024},
                   sources=[str(tmp_path / "old" / "0.png")], version=1)
    recipe = tmp_path / "recipe.json"
    assert run_cli(["recipe", "create", str(recipe), "--project", str(project), "-i", str(tmp_path / "replacement"), "-o", str(tmp_path / "out.png")]) == 0
    data = load_recipe(recipe)
    assert data["input"] == ["replacement"] and data["options"]["fusion_parameters"]["kernel_size"] == 9
    assert data["options"]["tile_enabled"] is False and data["project_settings"]["tile_overlap"] == 128
    assert str(tmp_path / "old") not in recipe.read_text(encoding="utf-8") and run_recipe(recipe, dry_run=True, experimental=True) == 0

    strengths, threads, orig_sharpen = [], [], output_sharpen.sharpen_output
    monkeypatch.setattr(output_sharpen, 'sharpen_output', lambda img, sc=None, *, strength, thread_count: (
        strengths.append(strength), threads.append(thread_count), orig_sharpen(img, sc, strength=strength, thread_count=thread_count))[2])
    _stack(tmp_path / "stack4", count=4)
    sh_recipe = tmp_path / "sh.json"
    capture_recipe(sh_recipe, ["-i", str(tmp_path / "stack4"), "-o", str(tmp_path / "sh_out.png"), "-m", "guided_filter",
                               "--cpu", "--threads", "1", "--group-size", "2", "--sharpen-output", "--sharpen-strength", "175"])
    sh_data = load_recipe(sh_recipe)
    assert sh_data["options"]["group_size"] == 2 and sh_data["options"]["sharpen_output"] is True and sh_data["options"]["sharpen_strength"] == 175
    assert run_recipe(sh_recipe, experimental=True) == 0 and cv2.imread(str(tmp_path / "sh_out.png")) is not None
    assert strengths == [175] and threads == [1]


@pytest.mark.parametrize('version', [1, 2])
def test_recipes_without_sharpen_strength_use_legacy_default(tmp_path, version):
    args = build_parser().parse_args(validate_recipe({'version': version, 'input': ['stack'], 'output': 'out.png', 'options': {'sharpen_output': True}}, tmp_path / 'recipe.json'))
    assert args.sharpen_output is True and args.sharpen_strength == DEFAULT_SHARPEN_STRENGTH


@pytest.mark.parametrize('strength', [True, -1, 201, 10.0, '10', None])
def test_recipe_rejects_invalid_sharpen_strength(tmp_path, strength):
    with pytest.raises(ValueError, match='sharpen_strength'):
        validate_recipe({'version': 2, 'input': ['stack'], 'output': 'out.png', 'options': {'sharpen_strength': strength}}, tmp_path / 'recipe.json')


def test_project_recipe_protects_project_and_rejects_crop_only(tmp_path):
    project = tmp_path / 'source.ofproj'
    _write_project(project, {'fusion_method': 'dct'})
    original, argv = project.read_bytes(), ['-i', str(tmp_path / 'new'), '-o', str(tmp_path / 'out.png')]
    with pytest.raises(ValueError, match='destination'):
        capture_project_recipe(project, project, argv)
    alias = tmp_path / 'alias.ofproj'
    try:
        alias.hardlink_to(project)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match='destination'):
            capture_project_recipe(alias, project, argv)
    assert project.read_bytes() == original
    recipe = tmp_path / 'recipe.json'
    capture_project_recipe(recipe, project, argv)
    assert load_recipe(recipe)['project_settings']['fusion_method'] == 'dct'

    crop_proj, crop_rec = tmp_path / 'crop.ofproj', tmp_path / 'crop.json'
    _write_project(crop_proj, {'fusion_method': 'dct', 'alignment_method': 'center_crop'})
    with pytest.raises(ValueError, match='Crop-only stacks'):
        capture_project_recipe(crop_rec, crop_proj, argv)
    assert not crop_rec.exists()


@pytest.mark.parametrize('grouped', [False, True])
def test_recipe_rerun_and_sensor_mask_contract(tmp_path, monkeypatch, grouped):
    import core.cli as cli

    folder = tmp_path / 'stack'
    _stack(folder)
    mask = folder / 'mask.png'
    assert cv2.imwrite(str(mask), np.zeros((64, 64), np.uint8))
    recipe = tmp_path / 'recipe.json'
    args = ['-i', str(folder), '-o', str(tmp_path / 'out.png'), '-m', 'dct', '--defect-mask-path', str(mask), '--sensor-denoise']
    if grouped:
        args += ['--group-size', '2']
    saved = capture_recipe(recipe, args)
    assert saved['options']['defect_mask_path'] == 'stack/mask.png' and saved['options']['sensor_denoise'] is True
    assert len(saved['options']['defect_mask_sha256']) == 64
    seen = _patch_fuse(monkeypatch, cli, grouped)
    assert run_recipe(recipe, experimental=True) == 0 and run_recipe(recipe, experimental=True) == 0
    assert seen == ([['0.png', '1.png']] * 2 if grouped else [2, 2])
    original_mask = mask.read_bytes()
    assert cv2.imwrite(str(mask), np.ones((64, 64), np.uint8))
    with pytest.raises(ValueError, match='fingerprint'):
        run_recipe(recipe, dry_run=True, experimental=True)
    mask.write_bytes(original_mask)
    (folder / '1.png').unlink()
    assert run_recipe(recipe, dry_run=True, experimental=True) != 0

    _stack(tmp_path / 'plain_stack')
    plain = capture_recipe(tmp_path / 'plain.json', ['-i', str(tmp_path / 'plain_stack'), '-o', str(tmp_path / 'p.png'), '-m', 'dct'])
    assert plain['options']['defect_mask_path'] is None and plain['options']['sensor_denoise'] is False and 'defect_mask_sha256' not in plain['options']


def test_frame_order_and_exposure_reference_resolution(tmp_path, recwarn):
    import tifffile

    assert build_parser().parse_args(validate_recipe({"version": 1, "input": ["stack"], "output": "out.png"}, tmp_path / "r.json")).frame_order == "name"
    _stack(tmp_path / "stack")
    path = tmp_path / "recipe.json"
    base = ["-i", str(tmp_path / "stack"), "-o", str(tmp_path / "out.png"), "-m", "dct"]
    assert capture_recipe(path, base + ["--frame-order", "auto"])["options"]["frame_order"] == "auto"
    assert capture_recipe(path, base + ["--frame-order", "name"])["options"]["frame_order"] == "name"

    proj = tmp_path / "source.ofproj"
    _write_project(proj, {"fusion_method": "dct"})
    capture_project_recipe(path, proj, ["-i", str(tmp_path / "new"), "-o", str(tmp_path / "out.png")])
    assert load_recipe(path)["options"]["frame_order"] == "name"

    tiff = tmp_path / 'pages.tiff'
    with tifffile.TiffWriter(tiff) as writer:
        for gain in (1, 2, 3):
            writer.write(np.full((64, 64), gain * 32, np.uint8))
    source = tmp_path / "stack" / '0.png'
    exp_proj = tmp_path / 'exp.ofproj'
    _write_project(exp_proj, {'fusion_method': 'openfocus_a', 'exposure_match': True, 'exposure_reference_index': 0},
                   sources=[str(tiff), str(source)],
                   frame_order=[{'source': 0, 'page': 2, 'name': 'page 3'}, {'source': 1, 'name': '0.png'}])
    exp_path, output = tmp_path / 'exp.json', str(tmp_path / 'out.png')
    capture_project_recipe(exp_path, exp_proj, ['-i', str(source), str(tiff), '-o', output])
    assert load_recipe(exp_path)['options']['exposure_reference_frame'] == 4 and not recwarn
    with pytest.warns(UserWarning, match='Project exposure reference was omitted'):
        capture_project_recipe(exp_path, exp_proj, ['-i', str(tmp_path / "stack"), '-o', output])
    assert 'exposure_reference_frame' not in load_recipe(exp_path)['options']


@pytest.mark.parametrize('enabled', [False, True])
def test_project_recipe_preserves_independent_sharpen_strength(tmp_path, enabled):
    project, path = tmp_path / 'source.ofproj', tmp_path / 'recipe.json'
    _write_project(project, {'fusion_method': 'dct', 'sharpen_output': enabled, 'sharpen_strength': 175})
    capture_project_recipe(path, project, ['-i', str(tmp_path / 'new'), '-o', str(tmp_path / 'out.png')])
    recipe = load_recipe(path)
    assert recipe['project_settings']['sharpen_strength'] == 175
    args = build_parser().parse_args(validate_recipe(recipe, path))
    assert args.sharpen_output is enabled and args.sharpen_strength == 175


@pytest.mark.parametrize('method,expected', [('openfocus_a', 'first'), ('openfocus_b', 'first'), ('openfocus_c', 'first'), ('dct', 'last')])
@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('reverse', [False, True])
def test_project_recipe_keeps_method_base_and_processing_order(tmp_path, method, expected, enabled, reverse):
    project, recipe = tmp_path / 'source.ofproj', tmp_path / 'recipe.json'
    _write_project(project, {'fusion_method': method, 'base_frame_correct': not enabled,
                             'brightness_by_method': {'base_correct': {method: enabled}}, 'stack_reverse_order': reverse})
    capture_project_recipe(recipe, project, ['-i', str(tmp_path / 'new'), '-o', str(tmp_path / 'out.png')])
    options = load_recipe(recipe)['options']
    assert options['base_frame'] == (expected if enabled else 'none') and options['sort'] == ('desc' if reverse else 'asc')


@pytest.mark.parametrize('base_frame', ['first', 'last', 'none'])
def test_cli_recipe_preserves_explicit_base_frame(tmp_path, base_frame):
    recipe = tmp_path / 'recipe.json'
    capture_recipe(recipe, ['-i', str(tmp_path / 'stack'), '-o', str(tmp_path / 'out.png'), '-m', 'openfocus_a', '--base-frame', base_frame])
    assert load_recipe(recipe)['options']['base_frame'] == base_frame


@pytest.mark.parametrize("ext", ["dng", "tiff", "png"])
def test_native_recipe_and_batch_format(tmp_path, ext):
    p1, p2 = tmp_path / "r1.json", tmp_path / "r2.json"
    capture_recipe(p1, ["-i", str(tmp_path / "frame.dng"), "-o", str(tmp_path / f"result.{ext}"), "--native-raw"])
    r1 = build_parser().parse_args(validate_recipe(load_recipe(p1), p1))
    assert r1.native_raw is True and r1.output == str(tmp_path / f"result.{ext}")
    capture_recipe(p2, ["-i", str(tmp_path / "stack"), "-d", str(tmp_path / "results"), "--native-raw", "--native-batch-format", ext])
    r2 = build_parser().parse_args(validate_recipe(load_recipe(p2), p2))
    assert r2.native_raw is True and r2.native_batch_format == ext


@pytest.mark.parametrize("extra", [["--suggest-duplicates"], ["--alignment-report", "report.json"]])
def test_recipe_rejects_unsaved_execution_controls(tmp_path, extra):
    path = tmp_path / "recipe.json"
    with pytest.raises(ValueError, match="transient"):
        capture_recipe(path, ["-i", "stack", "-o", "result.png", *extra])
    assert not path.exists()


@pytest.mark.parametrize("selection", ["file", "folder", "mask"])
@pytest.mark.parametrize("alias", [False, True])
def test_recipe_creation_and_output_never_overwrite_sources(tmp_path, selection, alias):
    folder = tmp_path / "stack"
    _stack(folder)
    source, destination = folder / "0.png", folder / "0.png"
    if alias:
        destination = tmp_path / "recipe.json"
        try:
            destination.hardlink_to(source)
        except OSError:
            pytest.skip("hard links unavailable")
    original = source.read_bytes()
    inputs = [str(folder)] if selection == "folder" else [str(folder / "1.png") if selection == "mask" else str(source)]
    flags = ["--defect-mask-path", str(source)] if selection == "mask" else []
    with pytest.raises(ValueError, match="destination"):
        capture_recipe(destination, ["-i", *inputs, "-o", str(tmp_path / "out.png"), "-m", "dct", *flags])
    assert source.read_bytes() == original

    if not alias and selection == "folder":
        for out in (source, folder / "new.png"):
            with pytest.raises(ValueError, match="outside input folders"):
                capture_recipe(tmp_path / "bad.json", ["-i", str(folder), "-o", str(out), "-m", "dct"])
        with pytest.raises(ValueError, match="outside input folders"):
            save_recipe(tmp_path / "bad.json", {"version": 1, "input": ["stack"], "output": "stack/0.png"})
        with pytest.raises(ValueError, match="overwrite"):
            capture_recipe(tmp_path / "bad.json", ["-i", str(source), "-o", str(source), "-m", "dct"])
        img_recipe = folder / "recipe.png"
        with pytest.raises(ValueError, match="input image"):
            capture_recipe(img_recipe, ["-i", str(folder), "-o", str(tmp_path / "out.png"), "-m", "dct"])
        assert not img_recipe.exists() and source.read_bytes() == original


@pytest.mark.parametrize("sidecar", ["result", "depth", "stacked", "missing", "mask", "batch"])
def test_recipe_execution_never_overwrites_itself(tmp_path, sidecar):
    folder = tmp_path / "stack"
    _stack(folder)
    options = {"method": "openfocus_b"}
    recipe = {"version": 1, "input": ["stack"], "output": "out.png", "options": options}
    if sidecar == "batch":
        del recipe["output"]
        recipe["input"], recipe["output_dir"] = ["../stack"], "."
        path = tmp_path / "results" / "stack.png"
    elif sidecar == "depth":
        path, options["depth_map"] = tmp_path / "out_depth.png", True
    elif sidecar in ("stacked", "missing", "mask"):
        options["auto_background"] = "auto"
        options["save_stacked" if sidecar == "stacked" else "missing_data_map"] = True
        path = tmp_path / {"stacked": "out_stacked.png", "missing": "out_missing.png", "mask": "out_missing-hidden.png"}[sidecar]
    else:
        path = tmp_path / "out.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recipe), encoding="utf-8")
    original = path.read_bytes()
    with pytest.raises(ValueError, match="recipe file"):
        run_recipe(path)
    assert path.read_bytes() == original
    if sidecar != "result":
        assert not (tmp_path / "out.png").exists()


@pytest.mark.parametrize('options, expected', [
    ({'fusion_parameters': {'radius': 8}}, False), ({'fusion_parameters': {'edge_detail': False}}, False),
    ({'fusion_parameters': {'edge_detail': True}}, True), ({}, False)])
@pytest.mark.parametrize('method', [{'method': 'openfocus_b'}, {}])
def test_recipes_from_before_detail_at_edges_render_as_they_did(tmp_path, monkeypatch, method, options, expected):
    import core.cli
    _stack(tmp_path / 'stack')
    path, asked = tmp_path / 'recipe.json', []
    path.write_text(json.dumps({'version': 2, 'input': ['stack'], 'output': 'out.png', 'options': {
        'align': 'none', **method, **options}}), encoding='utf-8')
    monkeypatch.setattr(core.cli, 'run_cli', lambda argv: asked.extend(argv) or 0)
    assert run_recipe(path) == 0
    assert f'edge_detail={json.dumps(expected)}' in asked
