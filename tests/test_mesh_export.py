"""Depth map to textured OBJ and binary STL export."""
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from utils import mesh_export as mesh
from utils.mesh_export import MeshExportCancelled, export_obj, export_stl, obj_paths, physical_depth


def _zero_obj(path, n=2, **kwargs):
    return mesh.export_obj(path, np.zeros((n, n), np.float32), np.zeros((n, n, 3), np.uint8), **kwargs)


def test_obj_export_writes_consistent_mesh_and_invert(tmp_path):
    h, w = 120, 200
    index01 = (np.mgrid[0:h, 0:w][1] / (w - 1)).astype(np.float32)
    out = export_obj(tmp_path / "模型.obj", index01, np.full((h, w, 3), 40000, np.uint16), relief=0.1, max_side=50)
    obj, mtl, _png, _meta = out["files"]
    assert all(os.path.exists(p) for p in out["files"])
    lines = Path(obj).read_text(encoding="utf-8").splitlines()
    v = [line for line in lines if line.startswith("v ")]
    vt = [line for line in lines if line.startswith("vt ")]
    f = [line for line in lines if line.startswith("f ")]
    assert len(v) == len(vt) == out["vertices"] == 50 * 30 and len(f) == out["faces"] == 2 * 49 * 29
    ids = np.array([int(t.split("/")[0]) for line in f for t in line.split()[1:]])
    assert ids.min() == 1 and ids.max() == len(v)
    z = np.array([float(line.split()[3]) for line in v])
    assert z.min() < 0.05 * 0.1 * w and z.max() > 0.95 * 0.1 * w
    assert "map_Kd 模型_texture.png" in Path(mtl).read_text(encoding="utf-8")

    inv = _zero_obj(tmp_path / "m.obj", 20, relief=0.5, invert=True)
    inv_lines = Path(inv["files"][0]).read_text(encoding="utf-8").splitlines()
    assert min(float(line.split()[3]) for line in inv_lines if line.startswith("v ")) == pytest.approx(9.5)


def test_physical_positions_and_physical_mesh_omit_holes(tmp_path):
    depth, positions = physical_depth(np.array([[0, 0.5, 1, np.nan]], np.float32), [5, 2, 0], 0, 2)
    assert positions == [10, 4, 0] and np.isnan(depth[0, 3])
    np.testing.assert_array_equal(depth[:, :3], [[10, 4, 0]])

    height = np.array([[0, 1e-7, 2e-7], [0, 1e-7, np.nan], [0, 1e-7, 2e-7]], np.float32)
    info = export_obj(tmp_path / "µm.obj", np.zeros_like(height), np.full((3, 3, 3), 40000, np.uint16),
                      height_field=height, pixel_size_um=1.0)
    obj_lines = Path(info["files"][0]).read_text(encoding="utf-8").splitlines()
    vertices = [list(map(float, line.split()[1:])) for line in obj_lines if line.startswith("v ")]
    assert info["faces"] == 4 and len(vertices) == 8
    assert vertices[1][2] == pytest.approx(1e-7) and vertices[2][0] - vertices[0][0] == pytest.approx(2.0)


def test_sidecar_collision_commit_restore_and_cancel_atomicity(tmp_path, monkeypatch):
    old = tmp_path / "model_texture.png"
    old.write_bytes(b"existing texture")
    with pytest.raises(FileExistsError):
        _zero_obj(tmp_path / "model.obj", 8)
    assert old.read_bytes() == b"existing texture" and not (tmp_path / "model.obj").exists()
    old.unlink()

    cancelled = False
    def progress(stage):
        nonlocal cancelled
        if stage == "texture":
            cancelled = True
    with pytest.raises(MeshExportCancelled):
        _zero_obj(tmp_path / "model.obj", 8, progress=progress, should_cancel=lambda: cancelled)
    assert list(tmp_path.iterdir()) == []

    files = obj_paths(tmp_path / "model.obj")
    for file in files:
        Path(file).write_bytes(file.encode())
    original = os.replace
    def fail_once(source, target):
        if str(target).endswith("model.mtl") and "backup-" not in str(source):
            raise OSError("commit failed")
        original(source, target)
    monkeypatch.setattr(mesh.os, "replace", fail_once)
    with pytest.raises(OSError, match="commit failed"):
        _zero_obj(files[0], 8, overwrite=True)
    assert all(Path(file).read_bytes() == file.encode() for file in files)


def test_directory_target_is_never_moved(tmp_path):
    for index in range(4):
        for overwrite in (False, True):
            sub = tmp_path / f"d_{index}_{int(overwrite)}"
            sub.mkdir()
            files = [Path(p) for p in obj_paths(sub / "model.obj")]
            for i, target in enumerate(files):
                if i == index:
                    (target / "nested").mkdir(parents=True)
                    (target / "nested" / "sentinel").write_bytes(b"keep")
                else:
                    target.write_bytes(b"old")
            with pytest.raises(ValueError):
                _zero_obj(files[0], overwrite=overwrite)
            assert (files[index] / "nested" / "sentinel").read_bytes() == b"keep"
            assert all(p.read_bytes() == b"old" for i, p in enumerate(files) if i != index)


def test_symlink_target_is_never_replaced(tmp_path):
    source = tmp_path / "original"
    source.write_bytes(b"keep")
    for index in range(4):
        sub = tmp_path / f"s_{index}"
        sub.mkdir()
        files = [Path(p) for p in obj_paths(sub / "model.obj")]
        try:
            files[index].symlink_to(source)
        except OSError:
            pytest.skip("symbolic links unavailable")
        with pytest.raises(ValueError):
            _zero_obj(files[0], overwrite=True)
        assert files[index].is_symlink() and source.read_bytes() == b"keep"


def test_failed_restore_and_backup_swap_preserve_originals(tmp_path, monkeypatch):
    sub1, sub2 = tmp_path / "case1", tmp_path / "case2"
    sub1.mkdir()
    sub2.mkdir()
    files1 = obj_paths(sub1 / "model.obj")
    for name in files1:
        Path(name).write_bytes(os.path.basename(name).encode())
    replace = os.replace
    def fail_commit_and_one_restore(src, dst):
        if os.path.basename(src) == "model_texture.png" and ".openfocus-mesh-" in src:
            raise OSError("commit failed")
        if os.path.basename(src) == "backup-model.mtl":
            raise OSError("restore failed")
        return replace(src, dst)
    with monkeypatch.context() as m:
        m.setattr(mesh.os, "replace", fail_commit_and_one_restore)
        with pytest.raises(OSError, match="restore failed") as error:
            _zero_obj(files1[0], overwrite=True)
    backups = list(sub1.glob(".openfocus-mesh-*/backup-model.mtl"))
    assert len(backups) == 1 and backups[0].read_bytes() == b"model.mtl" and str(backups[0]) in str(error.value)
    assert all(Path(files1[i]).read_bytes() == os.path.basename(files1[i]).encode() for i in (0, 2, 3))

    files2 = [Path(p) for p in obj_paths(sub2 / "model.obj")]
    for target in files2:
        target.write_bytes(b"old")
    swapped = False
    def swap_before_backup(src, dst):
        nonlocal swapped
        if src == str(files2[1]) and not swapped:
            swapped = True
            files2[1].unlink()
            files2[1].mkdir()
            (files2[1] / "sentinel").write_bytes(b"keep")
        return replace(src, dst)
    monkeypatch.setattr(mesh.os, "replace", swap_before_backup)
    with pytest.raises(ValueError):
        _zero_obj(files2[0], overwrite=True)
    assert (files2[1] / "sentinel").read_bytes() == b"keep" and not list(sub2.glob(".openfocus-mesh-*"))
    assert all(p.read_bytes() == b"old" for i, p in enumerate(files2) if i != 1)


@pytest.mark.parametrize("pixel_size,xy_scale,z_scale,unit", [(None, 1, 3, b"image_pixel"), (2.5, 2.5, 1, b"um")])
def test_binary_stl_bounds_hole_and_normals(tmp_path, pixel_size, xy_scale, z_scale, unit):
    height = (3 * np.arange(3)[:, None] + 2 * np.arange(4)).astype(np.float32)
    height[0, 3] = np.nan
    target = tmp_path / "模型.stl"
    export_stl(target, np.empty((9, 13), np.float32), height_field=height, relief=0.25, pixel_size_um=pixel_size)
    assert list(tmp_path.iterdir()) == [target]
    content = target.read_bytes()
    header, count = struct.unpack_from("<80sI", content)
    assert header.rstrip(b"\0") == b"OpenFocus; 1 unit = " + unit and count == 10 and len(content) == 84 + 50 * count
    records = list(struct.iter_unpack("<12fH", content[84:]))
    vertices = np.asarray([r[3:12] for r in records]).reshape(count, 3, 3)
    normals = np.asarray([r[:3] for r in records])
    np.testing.assert_allclose(vertices.min(axis=(0, 1)), [-6 * xy_scale, -4 * xy_scale, 0])
    np.testing.assert_allclose(vertices.max(axis=(0, 1)), [6 * xy_scale, 4 * xy_scale, 12 * z_scale])
    assert not np.any((vertices[:, :, 0].max(axis=1) > 2 * xy_scale) & (vertices[:, :, 1].max(axis=1) > 0))
    winding = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    assert np.all(winding[:, 2] > 0) and all(record[-1] == 0 for record in records)
    np.testing.assert_allclose(normals, winding / np.linalg.norm(winding, axis=1, keepdims=True))


@pytest.mark.parametrize("pixel_size,relief", [(None, 0.25), (2.5, 0.25)])
def test_native_stl_facets_match_fallback(tmp_path, monkeypatch, pixel_size, relief):
    if mesh._native_stl_facets() is None:
        pytest.skip("native STL kernel is not built")
    gh, gw = 12, 17
    height = (np.sin(np.arange(gw)[None, :] * 0.3) + np.arange(gh)[:, None] * 0.4).astype(np.float32)
    height[2:4, 4:7] = np.nan
    height[7, :] = np.nan
    height[10, 12:] = np.nan
    index01 = np.empty((gh, gw), np.float32)
    native_path, fallback_path = tmp_path / "native.stl", tmp_path / "fallback.stl"
    export_stl(native_path, index01, relief=relief, height_field=height, pixel_size_um=pixel_size)
    with monkeypatch.context() as patch:
        patch.setattr(mesh, "_native_stl_facets", lambda: None)
        export_stl(fallback_path, index01, relief=relief, height_field=height, pixel_size_um=pixel_size)
    assert native_path.read_bytes() == fallback_path.read_bytes()


def test_native_stl_facets_chunk_boundaries_match_fallback(tmp_path, monkeypatch):
    if mesh._native_stl_facets() is None:
        pytest.skip("native STL kernel is not built")
    gh, gw = 5, 4100
    height = (np.arange(gw, dtype=np.float32)[None, :] * 0.01
              + np.arange(gh, dtype=np.float32)[:, None]).astype(np.float32)
    height[0, 10:13] = np.nan
    height[2, 200:205] = np.nan
    height[4, 4000:] = np.nan
    index01 = np.empty((gh, gw), np.float32)
    native_path, fallback_path = tmp_path / "native.stl", tmp_path / "fallback.stl"
    export_stl(native_path, index01, relief=0.15, height_field=height)
    with monkeypatch.context() as patch:
        patch.setattr(mesh, "_native_stl_facets", lambda: None)
        export_stl(fallback_path, index01, relief=0.15, height_field=height)
    assert native_path.read_bytes() == fallback_path.read_bytes()


def test_stl_fallback_when_native_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(mesh, "_native_stl_facets", lambda: None)
    height = np.array([[0, 1, 2, 3], [1, 2, np.nan, 4], [2, 3, 4, 5]], np.float32)
    target = tmp_path / "fallback.stl"
    info = export_stl(target, np.empty((3, 4), np.float32), relief=0.5, height_field=height)
    content = target.read_bytes()
    header, count = struct.unpack_from("<80sI", content)
    assert b"1 unit = image_pixel" in header and count == info["faces"] == 4
    assert len(content) == 84 + 50 * count


def test_smooth_height_field_despikes_isolated_and_clustered_outliers():
    yy, xx = np.mgrid[0:80, 0:100].astype(np.float32)
    dome = np.exp(-(((xx - 50.0) / 30.0) ** 2 + ((yy - 40.0) / 25.0) ** 2)).astype(np.float32)
    noisy = dome.copy()
    noisy[20, 20] = 1.0
    noisy[40, 50] = 0.0
    noisy[55:58, 65:68] = 0.0  # 3x3 outlier cluster

    cleaned = mesh.smooth_height_field(noisy, smoothing=0.0, despike=True)
    assert cleaned.dtype == np.float32
    assert abs(float(cleaned[20, 20] - dome[20, 20])) < 0.05
    assert abs(float(cleaned[40, 50] - dome[40, 50])) < 0.05
    assert float(np.max(np.abs(cleaned[55:58, 65:68] - dome[55:58, 65:68]))) < 0.1


def test_smooth_height_field_preserves_step_edge_when_despike_only():
    step = np.full((64, 64), 0.2, dtype=np.float32)
    step[:, 32:] = 0.8
    spiked = step.copy()
    spiked[16, 16] = 0.95
    spiked[48, 48] = 0.05

    cleaned = mesh.smooth_height_field(spiked, smoothing=0.0, despike=True)
    assert abs(float(cleaned[16, 16]) - 0.2) < 0.02
    assert abs(float(cleaned[48, 48]) - 0.8) < 0.02
    # Step edge itself stays sharp (no blurring across x=31 -> x=32).
    assert float(cleaned[32, 31]) == pytest.approx(0.2, abs=1e-4)
    assert float(cleaned[32, 32]) == pytest.approx(0.8, abs=1e-4)


def test_smooth_height_field_preserves_nan_mask_without_edge_bleed():
    base = np.full((64, 80), 0.75, dtype=np.float32)
    base[:4, :] = np.nan
    base[28:36, 36:44] = np.nan
    nan_mask = np.isnan(base)

    out = mesh.smooth_height_field(base, smoothing=50.0, despike=True)
    np.testing.assert_array_equal(np.isnan(out), nan_mask)
    np.testing.assert_allclose(out[~nan_mask], 0.75, atol=1e-4)


def test_smooth_height_field_monotonic_smoothness():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:120, 0:160].astype(np.float32)
    dome = 0.7 * np.exp(-(((xx - 80.0) / 45.0) ** 2 + ((yy - 60.0) / 35.0) ** 2))
    noisy = (dome + rng.normal(0.0, 0.08, dome.shape)).astype(np.float32)

    energies = []
    for level in (0.0, 20.0, 50.0, 80.0, 100.0):
        out = mesh.smooth_height_field(noisy, smoothing=level, despike=True)
        gx, gy = np.diff(out, axis=1), np.diff(out, axis=0)
        energies.append(float(np.mean(gx * gx) + np.mean(gy * gy)))
    assert all(a > b for a, b in zip(energies, energies[1:])), f"Expected strictly decreasing energy: {energies}"


def test_smooth_height_field_confidence_regularization():
    height = np.full((64, 64), 0.7, dtype=np.float32)
    confidence = np.ones((64, 64), dtype=np.float32)
    height[24:40, 24:40] = 0.0
    confidence[24:40, 24:40] = 0.0

    reg = mesh.smooth_height_field(height, smoothing=20.0, despike=False, confidence=confidence)
    assert float(reg[32, 32]) > 0.55
    assert float(reg[5, 5]) == pytest.approx(0.7, abs=1e-3)


def test_build_height_field_backward_compat_and_smoothing_options():
    arr = np.full((32, 32), 0.5, dtype=np.float32)
    arr[16, 16] = 1.0
    arr[0, 0] = np.nan

    # Default call preserves exact legacy behavior (single-pixel spike untouched).
    legacy = mesh.build_height_field(arr, max_side=64, smooth=0)
    assert float(legacy[16, 16]) == pytest.approx(1.0)
    assert np.isnan(legacy[0, 0])

    # New options despike & smooth while preserving NaNs.
    modern = mesh.build_height_field(arr, max_side=64, smoothing_level=50.0, despike=True)
    assert abs(float(modern[16, 16]) - 0.5) < 0.05
    assert np.isnan(modern[0, 0])


def test_smooth_height_field_performance_budget():
    import time

    rng = np.random.default_rng(11)
    hf = rng.uniform(0.0, 1.0, (400, 600)).astype(np.float32)
    # Warm up OpenCV threadpool/kernels once before timing.
    mesh.smooth_height_field(hf, smoothing=50.0, despike=True)
    t0 = time.perf_counter()
    out = mesh.smooth_height_field(hf, smoothing=50.0, despike=True)
    elapsed = time.perf_counter() - t0
    assert out.shape == hf.shape
    assert elapsed < 0.5, f"Expected fast smoothing on 600x400 grid, took {elapsed:.3f}s"
