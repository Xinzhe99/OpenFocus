"""Shared relative/physical height fields and transactional mesh exports."""
import json
import os
import stat
import struct
import tempfile

from typing import Optional

import cv2
import numpy as np

from core._surface_smooth import smooth_height_field
from utils.file_modes import apply_destination_mode
from utils.image_utils import imwrite_auto, to_display_uint8


class MeshExportCancelled(Exception):
    """The file group was cancelled before committing."""


def physical_depth(index01, capture_indices, z0_um, step_um, direction=1):
    """Map participating-frame indices through their original capture positions."""
    captures = np.asarray(capture_indices, np.float64)
    if (captures.ndim != 1 or len(captures) < 2 or not np.isfinite(captures).all()
            or not np.isfinite(z0_um) or not np.isfinite(step_um) or step_um <= 0
            or direction not in (-1, 1)):
        raise ValueError("Valid capture indices and a positive finite Z step are required")
    positions = float(z0_um) + captures * float(step_um) * direction
    indices = np.asarray(index01, np.float32)
    depth = np.interp(indices * (len(captures) - 1), np.arange(len(captures)), positions)
    depth[~np.isfinite(indices)] = np.nan
    return depth.astype(np.float32), positions.tolist()


def build_height_field(
    index01: np.ndarray,
    max_side: int = 600,
    smooth: int = 0,
    *,
    smoothing_level: Optional[float] = None,
    despike: bool = False,
    confidence: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Sample the shared height field without quantizing or filling missing data.

    When ``smoothing_level`` is ``None``, ``despike`` is ``False``, and
    ``confidence`` is ``None``, preserves the exact legacy sampling and optional
    repeated 5x5 median behavior. Otherwise applies confidence-aware despiking
    and macro surface smoothing via :func:`smooth_height_field`.
    """
    h, w = index01.shape[:2]
    if min(h, w) < 2 or max_side < 2:
        raise ValueError("A surface needs at least a 2 by 2 domain")
    s = min(1.0, float(max_side) / max(h, w))
    hf = np.asarray(index01, np.float32)
    conf_ds = None
    if confidence is not None:
        conf_ds = np.asarray(confidence, np.float32)
        if conf_ds.ndim != 2:
            raise ValueError("Confidence map must be 2D")
    if s < 1.0:
        shape = (max(2, int(round(w * s))), max(2, int(round(h * s))))
        valid = np.isfinite(hf)
        weights = cv2.resize(valid.astype(np.float32), shape, interpolation=cv2.INTER_AREA)
        hf = cv2.resize(np.where(valid, hf, 0), shape, interpolation=cv2.INTER_AREA)
        hf = np.divide(hf, weights, out=np.full_like(hf, np.nan), where=weights > 0)
        hf[weights < 1.0 - 1e-6] = np.nan
        if conf_ds is not None:
            conf_ds = cv2.resize(conf_ds, shape, interpolation=cv2.INTER_AREA)
    elif conf_ds is not None and conf_ds.shape != hf.shape:
        conf_ds = cv2.resize(conf_ds, (hf.shape[1], hf.shape[0]), interpolation=cv2.INTER_AREA)
    if smoothing_level is not None or despike or conf_ds is not None:
        return smooth_height_field(
            hf,
            smoothing=0.0 if smoothing_level is None else float(smoothing_level),
            despike=bool(despike),
            confidence=conf_ds,
        )
    if smooth:
        from utils.ndimage import median_filter_nearest
        mask = np.isfinite(hf)
        for _ in range(max(0, int(smooth))):
            hf = median_filter_nearest(hf, 5)
        hf[~mask] = np.nan
    return hf


def obj_paths(path):
    base, _ = os.path.splitext(os.fspath(path))
    return [base + ".obj", base + ".mtl", base + "_texture.png", base + ".json"]


def _stl_paths(path):
    return [os.path.splitext(os.fspath(path))[0] + ".stl"]


def _identity(path):
    info = os.lstat(path)
    return (info.st_dev, info.st_ino, info.st_mode)


def _entry(path):
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0)
            & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)):
        raise ValueError(f'Cannot replace non-regular object: {path} (mode {stat.filemode(info.st_mode)})')
    return (info.st_dev, info.st_ino, info.st_mode)


def inspect_obj_targets(path):
    """Resolve the parent once and record the four authorized directory entries."""
    return _inspect_targets(path, obj_paths)


def inspect_stl_target(path):
    """Record the single authorized STL directory entry."""
    return _inspect_targets(path, _stl_paths)


def _inspect_targets(path, output_paths):
    original_parent = os.path.abspath(os.path.dirname(os.fspath(path)) or '.')
    parent_info = os.stat(original_parent)
    files = output_paths(os.path.join(os.path.realpath(original_parent), os.path.basename(os.fspath(path))))
    return files, tuple(_entry(name) for name in files), (original_parent, parent_info.st_dev, parent_info.st_ino)


def _check_authorization(files, entries, parent):
    for target in (parent[0], os.path.dirname(files[0])):
        info = os.stat(target)
        if (info.st_dev, info.st_ino) != parent[1:]:
            raise ValueError(f'Output directory changed: {target}')
    for name, expected in zip(files, entries):
        if _entry(name) != expected:
            raise ValueError(f'Output changed; confirm again: {name}')


def export_obj(
    path: str, index01: np.ndarray, texture: np.ndarray, relief: float = 0.15, invert: bool = False,
    max_side: int = 600, max_texture: int = 4096, *, height_field=None, pixel_size_um=None,
    metadata=None, overwrite=False, should_cancel=None, progress=None, authorization=None,
) -> dict:
    """Stage a complete file group, then commit it with rollback on failure."""
    return _export_mesh(
        path, index01, texture, relief, invert, max_side, max_texture, height_field,
        pixel_size_um, metadata, overwrite, should_cancel, progress, authorization, obj_paths)


def export_stl(
    path: str, index01: np.ndarray, relief: float = 0.15, invert: bool = False, max_side: int = 600,
    *, height_field=None, pixel_size_um=None, overwrite=False, should_cancel=None,
    progress=None, authorization=None,
) -> dict:
    """Write the same surface as OBJ to a single binary STL in the same units."""
    return _export_mesh(
        path, index01, None, relief, invert, max_side, None, height_field, pixel_size_um, None,
        overwrite, should_cancel, progress, authorization, _stl_paths)


def _native_stl_facets():
    """Return the compiled STL facet builder if the native extension is present."""
    try:
        import importlib
        import sys
    except (ImportError, OSError, RuntimeError, AttributeError):
        return None
    for module in tuple(sys.modules.values()):
        fn = getattr(module, "of_mesh_build_stl_facets", None)
        if callable(fn):
            return fn
    for name in (
        "openfocus_native", "_openfocus_native", "openfocus_cpp", "_openfocus_cpp",
        "openfocus_kernels", "_openfocus_kernels", "_openfocus",
        "utils._openfocus_native", "utils._native", "utils._kernels",
        "_stereo_3d_kernels", "stereo_3d_kernels",
    ):
        try:
            module = importlib.import_module(name)
        except (ImportError, OSError, RuntimeError, AttributeError):
            continue
        fn = getattr(module, "of_mesh_build_stl_facets", None)
        if callable(fn):
            return fn
    return None


def _write_stl(stream, xs, ys, height, cells, face_count, unit, relief, span, checkpoint):
    stream.write(struct.pack('<80sI', f'OpenFocus; 1 unit = {unit}'.encode('ascii'), face_count))
    record = np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attribute', '<u2')])
    row_offsets, col_offsets = np.array([0, 1, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 0, 1])
    rows_per_chunk = max(1, 8192 // cells.shape[1])
    native = _native_stl_facets()
    if native is not None:
        xs_native = np.ascontiguousarray(xs, dtype=np.float64)
        ys_native = np.ascontiguousarray(ys, dtype=np.float64)
        height_native = np.ascontiguousarray(height, dtype=np.float32)
        cells_native = np.ascontiguousarray(cells, dtype=np.uint8)
        z_scale = 1.0 if relief is None else float(relief * span)
    for start in range(0, cells.shape[0], rows_per_chunk):
        checkpoint('model')
        chunk_cells = cells[start:start + rows_per_chunk]
        if native is not None:
            row_counts = np.count_nonzero(chunk_cells, axis=1)
            total_cells = int(row_counts.sum())
            if not total_cells:
                continue
            offsets = np.cumsum(row_counts, dtype=np.int32) - row_counts.astype(np.int32)
            out = np.empty(total_cells * 100, dtype=np.uint8)
            native(xs_native, ys_native, height_native, cells_native, start,
                   start + chunk_cells.shape[0], offsets, z_scale, out)
            stream.write(memoryview(out))
            continue
        rows, cols = np.nonzero(chunk_cells)
        if not rows.size:
            continue
        ri, ci = (rows[:, None] + start + row_offsets).reshape(-1, 3), (cols[:, None] + col_offsets).reshape(-1, 3)
        facets = np.zeros(2 * rows.size, dtype=record)
        vertices = facets['vertices']
        vertices[:, :, 0], vertices[:, :, 1] = xs[ci], ys[ri]
        z = height[ri, ci]
        if relief is not None:
            z *= relief * span
        vertices[:, :, 2] = z
        points = vertices.astype(np.float64)
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        np.divide(normals, lengths, out=normals, where=lengths > 0)
        facets['normal'] = normals
        stream.write(memoryview(facets).cast('B'))


def _export_mesh(
    path, index01, texture, relief, invert, max_side, max_texture, height_field, pixel_size_um,
    metadata, overwrite, should_cancel, progress, authorization, output_paths,
):
    is_obj = output_paths is obj_paths
    files, entries, parent = authorization or _inspect_targets(path, output_paths)
    expected_files = output_paths(os.path.join(os.path.realpath(parent[0]), os.path.basename(os.fspath(path))))
    if files != expected_files or len(entries) != len(files):
        raise ValueError('Mesh output authorization does not match the selected path')
    _check_authorization(files, entries, parent)
    conflicts = [name for name, entry in zip(files, entries) if entry is not None]
    if conflicts and not overwrite:
        raise FileExistsError("\n".join(conflicts))

    def checkpoint(stage):
        if should_cancel is not None and should_cancel():
            raise MeshExportCancelled()
        if progress is not None:
            progress(stage)

    checkpoint("prepare")
    hf = (build_height_field(index01, max_side=max_side) if height_field is None
          else np.asarray(height_field, np.float32))
    if height_field is None and invert:
        hf = 1.0 - hf
    gh, gw = hf.shape
    if min(gh, gw) < 2:
        raise ValueError("A surface needs at least a 2 by 2 grid")
    H, W = index01.shape[:2]
    physical = pixel_size_um is not None
    if physical and (not np.isfinite(pixel_size_um) or pixel_size_um <= 0):
        raise ValueError(f"Physical {'OBJ' if is_obj else 'STL'} needs a positive XY calibration")
    unit = float(pixel_size_um) if physical else 1.0
    xs = np.linspace(0, W - 1, gw, dtype=np.float64) * unit
    ys = np.linspace(0, H - 1, gh, dtype=np.float64) * unit
    xs -= xs[-1] / 2
    ys = ys[-1] / 2 - ys
    span = max(W - 1, H - 1)
    valid = np.isfinite(hf)
    cells = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    face_count = 2 * int(np.count_nonzero(cells))
    if not face_count:
        raise ValueError("No valid surface cells")
    vertex_count = int(np.count_nonzero(valid))
    staging = tempfile.mkdtemp(prefix=".openfocus-mesh-", dir=os.path.dirname(os.path.abspath(files[0])))
    staged = [os.path.join(staging, os.path.basename(name)) for name in files]
    backups, committed, owned, errors, failure = {}, [], {}, [], None

    def unlink_checked(target, expected_id, err_msg, prefix=''):
        try:
            if _entry(target) != expected_id:
                raise ValueError(err_msg)
            os.unlink(target)
        except Exception as err:
            errors.append(f'{prefix}{target}: {err}')

    try:
        if is_obj:
            _write_obj_group(
                staged, owned, files, texture, max_texture, xs, ys,
                hf if physical else hf * relief * span, valid, cells, vertex_count,
                face_count, metadata, pixel_size_um, relief, checkpoint)
        else:
            with open(staged[0], 'xb') as stream:
                owned[staged[0]] = _entry(staged[0])
                _write_stl(stream, xs, ys, hf, cells, face_count,
                           'um' if physical else 'image_pixel', None if physical else relief, span, checkpoint)
        checkpoint("commit")
        _check_authorization(files, entries, parent)
        for source, target in zip(staged, files):
            if _entry(source) != owned[source]:
                raise ValueError(f'Staged file changed: {source}')
            apply_destination_mode(source, target)
            owned[source] = _entry(source)
        for target, expected in zip(files, entries):
            if expected is not None:
                backup = os.path.join(staging, "backup-" + os.path.basename(target))
                os.replace(target, backup)
                backups[target] = (backup, expected, _identity(backup))
                if _entry(backup) != expected:
                    raise ValueError(f'Output changed during backup: {target}')
        for source, target in zip(staged, files):
            if _entry(target) is not None:
                raise ValueError(f'Output appeared during commit: {target}')
            identity = owned[source]
            if _entry(source) != identity:
                raise ValueError(f'Staged file changed: {source}')
            os.replace(source, target)
            committed.append((target, identity))
            del owned[source]
    except Exception as exc:
        failure = exc
        for target, identity in reversed(committed):
            unlink_checked(target, identity, 'committed file changed')
        for target, (backup, _identity_old, moved_identity) in backups.items():
            try:
                if moved_identity is None or _identity(backup) != moved_identity:
                    raise ValueError('backup identity changed')
                if os.path.lexists(target):
                    raise ValueError('restore destination occupied')
                os.replace(backup, target)
            except Exception as rollback_error:
                errors.append(f'{target} -> {backup}: {rollback_error}')
    else:
        for target, (backup, identity, _moved) in backups.items():
            unlink_checked(backup, identity, 'backup changed', prefix=f'{target} -> ')
    finally:
        for name, identity in owned.items():
            unlink_checked(name, identity, 'staged file changed')
        try:
            os.rmdir(staging)
        except OSError as cleanup_error:
            errors.append(f'Staging retained at {staging}: {cleanup_error}')
    if errors:
        raise OSError('\n'.join(([str(failure)] if failure else []) + errors)) from failure
    if failure is not None:
        raise failure
    return {"vertices": vertex_count, "faces": face_count, "files": files}


def _write_obj_group(
    staged, owned, files, texture, max_texture, xs, ys, z, valid, cells,
    vertex_count, face_count, metadata, pixel_size_um, relief, checkpoint,
):
    gh, gw = valid.shape
    physical = pixel_size_um is not None
    gx, gy = np.meshgrid(xs, ys)
    verts = np.stack([gx, gy, z], axis=-1)[valid]
    idx = np.zeros((gh, gw), np.int64)
    idx[valid] = np.arange(vertex_count) + 1
    a, b, c, d = idx[:-1, :-1][cells], idx[:-1, 1:][cells], idx[1:, :-1][cells], idx[1:, 1:][cells]
    tris = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    uu, vv = np.meshgrid(np.linspace(0, 1, gw), np.linspace(1, 0, gh))
    uvs = np.stack([uu, vv], axis=-1)[valid]
    tex = to_display_uint8(texture)
    if tex.ndim == 2:
        tex = cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR)
    th, tw = tex.shape[:2]
    if max(th, tw) > max_texture:
        scale = max_texture / float(max(th, tw))
        tex = cv2.resize(tex, (max(1, int(tw * scale)), max(1, int(th * scale))),
                         interpolation=cv2.INTER_AREA)
    meta = dict(
        metadata or {}, unit="um" if physical else "image_pixel", pixel_size_um=pixel_size_um,
        grid=[gw, gh], vertices=vertex_count, faces=face_count,
        relative_relief=None if physical else relief,
        origin="image centre; X right; Y up", missing="NaN; cells omitted",
    )

    def write_staged(index, mode, fn, encoding=None):
        path = staged[index]
        with open(path, mode, encoding=encoding) as stream:
            owned[path] = _entry(path)
            fn(stream)
        owned[path] = _entry(path)

    write_staged(2, 'xb', lambda _s: None)
    checkpoint("texture")
    if not imwrite_auto(staged[2], tex):
        raise IOError(f"Could not write {files[2]}")
    owned[staged[2]] = _entry(staged[2])
    write_staged(1, "x", lambda s: s.write(
        "newmtl surface\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nd 1\nillum 1\n"
        f"map_Kd {os.path.basename(files[2])}\n"), encoding="utf-8")
    checkpoint("model")

    def write_obj(stream):
        stream.write(f"# OpenFocus {gw}x{gh}; 1 unit = {meta['unit']}\n"
                     f"mtllib {os.path.basename(files[1])}\no surface\n")
        for start in range(0, len(verts), 16384):
            checkpoint("model")
            np.savetxt(stream, verts[start:start + 16384], fmt="v %.12g %.12g %.12g")
        np.savetxt(stream, uvs, fmt="vt %.9g %.9g")
        stream.write("usemtl surface\n")
        for start in range(0, len(tris), 16384):
            checkpoint("model")
            np.savetxt(stream, np.repeat(tris[start:start + 16384], 2, axis=1), fmt="f %d/%d %d/%d %d/%d")

    write_staged(0, "x", write_obj, encoding="utf-8")
    write_staged(3, "x", lambda s: json.dump(meta, s, ensure_ascii=False, indent=2, allow_nan=False),
                 encoding="utf-8")
