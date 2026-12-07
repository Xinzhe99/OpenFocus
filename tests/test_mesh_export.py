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
