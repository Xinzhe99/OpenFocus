"""Persist a verified retouch workspace as a project and lossless sidecars."""
from __future__ import annotations

import base64
from dataclasses import asdict, replace
import hashlib
import math
import os
import re
import tempfile

import numpy as np

from core.frame_storage import (create_transient_frame, require_disk_space, scratch_directory,
                                storage_directory)
from core.fusion_masks import SourceExclusions
from core.render_context import RenderContext, RenderedDepth, SourceFrame, new_context_id
from core.source_coverage import SourceCoverage
from core.source_frames import (ProcessedFrame, SourceFrame as LazySourceFrame, _admit_source_decode,
                                _original_source, frame_resolution_bytes, map_native_rgb_tiffs,
                                scan_source, transform_frame, without_source_cache_growth)
from core.scratch_registry import forget, register
from utils.file_modes import apply_default_directory_mode, apply_destination_mode
from utils.path_identity import same_path
from utils.project_file import (FORMAT_VERSION, PROJECT_SUFFIX, _owned_sidecars, _remove_owned_files,
                                _retire_owned_files, atomic_json_write)
from utils._retouch_exposure import merge_matching, valid_saved_matching
from utils.retouch_checkpoint import _fingerprint, _load_project_snapshot, _save_project_snapshot, pixel_blocks

_ASSET = re.compile(r"generation-[a-z0-9_]{8}/(?:base\.bin|stacked\.bin|frame-\d+\.bin|history\.ofretouch"
                    r"|depth\.bin|depth-mask\.bin|exclusions\.bin)")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FILE_CHUNK = 1024 * 1024
_SPEC_KEYS = ("shape", "dtype", "sha256")


def _check_cancel(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError("Retouch project operation cancelled")


def _digest_file(path, cancelled):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while True:
            _check_cancel(cancelled)
            if not (block := stream.read(_FILE_CHUNK)):
                break
            digest.update(block)
    return digest.hexdigest()


def _write_pixels(path, image, cancelled):
    require_disk_space(image.nbytes, os.path.dirname(path))
    digest = hashlib.sha256()
    with open(path, "xb") as stream:
        for block in pixel_blocks(image):
            _check_cancel(cancelled)
            data = memoryview(np.ascontiguousarray(block)).cast("B")
            stream.write(data)
            digest.update(data)
        stream.flush()
        os.fsync(stream.fileno())
    return {"shape": list(image.shape), "dtype": image.dtype.str, "sha256": digest.hexdigest()}


def _asset_path(project, relative, *, check_links=True):
    if not isinstance(relative, str) or not _ASSET.fullmatch(relative):
        raise ValueError("Invalid retouch project asset reference")
    root = project + ".sources"
    directory, filename = relative.split("/")
    folder = os.path.join(root, directory)
    absolute = os.path.join(folder, filename)
    if check_links and any(os.path.islink(p) or getattr(os.path, "isjunction", lambda _: False)(p)
                           for p in (root, folder, absolute)):
        raise ValueError("Invalid linked retouch project asset: " + relative)
    return absolute


def _validate_checksum(record):
    value = record.get("sha256") if isinstance(record, dict) else None
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError("Invalid retouch project checksum")


def _pixel_spec(record):
    if not isinstance(record, dict):
        raise ValueError("Invalid retouch project pixel format")
    _validate_checksum(record)
    shape, dtype = record.get("shape"), record.get("dtype")
    if (not isinstance(shape, list) or len(shape) not in (2, 3)
            or any(type(v) is not int or not 0 < v <= 2**31 - 1 for v in shape)
            or (len(shape) == 3 and shape[2] != 3) or not isinstance(dtype, str)):
        raise ValueError("Invalid retouch project image geometry")
    dtype = np.dtype(dtype)
    if dtype.kind not in "uif" or dtype.itemsize > 8:
        raise ValueError("Invalid retouch project pixel format")
    return tuple(shape), dtype


def _asset_mapping(path, shape, dtype):
    """Keep an independent name for an immutable asset on the scratch volume."""
    import weakref

    fd, link = tempfile.mkstemp(prefix="openfocus-retouch-", suffix=".bin", dir=storage_directory())
    os.close(fd)
    os.unlink(link)
    try:
        os.link(path, link)
    except OSError:
        return None
    try:
        register(link)
        image = np.memmap(link, dtype=dtype, mode="r", shape=shape)
    except BaseException:
        os.unlink(link)
        forget((link,))
        raise

    def release(mapping):
        mapping.close()
        try:
            os.unlink(link)
        finally:
            forget((link,))

    weakref.finalize(image, release, image._mmap)
    return image


def _read_pixels(project, record, cancelled):
    shape, dtype = _pixel_spec(record)
    path = _asset_path(project, record["asset"])
    size = math.prod(shape) * dtype.itemsize
    if os.path.getsize(path) != size:
        raise ValueError("Retouch project asset size does not match: " + record["asset"])
    _check_cancel(cancelled)
    if (mapped := _asset_mapping(path, shape, dtype)) is not None:
        if _fingerprint(mapped, cancelled)["sha256"] != record["sha256"]:
            raise ValueError("Retouch project asset checksum does not match: " + record["asset"])
        return mapped
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        if os.fstat(stream.fileno()).st_size != size:
            raise ValueError("Retouch project asset size does not match: " + record["asset"])
        _check_cancel(cancelled)
        image = create_transient_frame(shape, dtype)
        for block in pixel_blocks(image, write=True):
            _check_cancel(cancelled)
            data = memoryview(block).cast("B")
            if stream.readinto(data) != len(data):
                raise ValueError("Truncated retouch project asset: " + record["asset"])
            digest.update(data)
        if stream.read(1) or digest.hexdigest() != record["sha256"]:
            raise ValueError("Retouch project asset checksum does not match: " + record["asset"])
    image.flags.writeable = False
    return image


def _freeze_reference_pixels(pixels, cancelled):
    """Get a stable frame and its digest with one bounded source scan."""
    owned = create_transient_frame(pixels.shape, pixels.dtype)
    digest = hashlib.sha256()
    for src, dst in zip(pixel_blocks(pixels), pixel_blocks(owned, write=True)):
        _check_cancel(cancelled)
        np.copyto(dst, src)
        digest.update(memoryview(dst).cast("B"))
    owned.flags.writeable = False
    return owned, {"shape": list(pixels.shape), "dtype": pixels.dtype.str, "sha256": digest.hexdigest()}


def _is_project_sidecar(path):
    parts = os.path.normpath(os.path.realpath(path)).replace("\\", "/").split("/")
    return any(part.casefold().endswith(PROJECT_SUFFIX + ".sources") for part in parts)


def _open_reference(path, reference, expected_shape, cancelled):
    image, = scan_source(path, scale=reference["scale"], header_only=True,
                         page_index=reference["page"], should_cancel=cancelled)
    if len(expected_shape) == 2 and image.grayscale:
        image = replace(image, shape=image.shape[:2], native_shape=image.native_shape[:2])
    for op in reference["transforms"]:
        image = transform_frame(image, op["operation"], **{k: v for k, v in op.items() if k != "operation"})
    return image


def _reference_pixels(image, cancelled):
    mapped, = map_native_rgb_tiffs((image,), cancelled)
    if mapped._rgb_tiff_offset is not None:
        return mapped.full_resolution(should_cancel=cancelled)
    with _admit_source_decode(frame_resolution_bytes(image), cancelled):
        return image._decode(None, None, cancelled)


def _reusable_source(original, standalone_path, expected, destination, cancelled):
    if type(original) is LazySourceFrame and original.linear_metadata is None:
        path, page, scale, transforms = original.path, original.page, original.scale, original.transforms
    elif standalone_path:
        path, page, scale, transforms = standalone_path, 0, 1.0, ()
    else:
        return None
    path = os.path.abspath(path)
    if _is_project_sidecar(path) or same_path(path, destination):
        return None
    reference = {"page": page, "scale": scale, "transforms": list(transforms)}
    try:
        image = _open_reference(path, reference, expected["shape"], cancelled)
        if list(image.shape) != expected["shape"] or image.dtype.str != expected["dtype"]:
            return None
        if _fingerprint(_reference_pixels(image, cancelled), cancelled) == expected:
            return path, reference
    except (OSError, ValueError, MemoryError):
        _check_cancel(cancelled)
    return None


def _encode_blob(data):
    return base64.b64encode(bytes(data)).decode("ascii")


def _json_value(value):
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_value(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_json_value(v) for v in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (str, int, bool))


def _validate_context_provenance(context, frame_count):
    parameters = context.get("parameters", {})
    if (not isinstance(parameters, dict) or not _json_value(parameters)
            or type(parameters.get("selected_retouch_sources", False)) is not bool):
        raise ValueError("Invalid retouch project context parameters")
    indices = context.get("source_indices", ())
    if (not isinstance(indices, (list, tuple)) or (indices and len(indices) != frame_count)
            or any(type(i) is not int or i < 0 for i in indices)):
        raise ValueError("Invalid retouch project context source indices")
    rev, content_rev = context.get("source_revision", 0), context.get("source_content_revision")
    if (type(rev) is not int or rev < 0
            or (content_rev is not None and (type(content_rev) is not int or content_rev < 0))):
        raise ValueError("Invalid retouch project context source revision")
    parent, timestamp = context.get("parent_output_id"), context.get("created_at", 0)
    if ((parent is not None and not isinstance(parent, str))
            or type(timestamp) not in (int, float) or not math.isfinite(timestamp)):
        raise ValueError("Invalid retouch project context output provenance")


def _context_metadata(context):
    linear = context.linear_dng_metadata
    parameters = {k: v for k, v in context.parameters.items() if isinstance(k, str) and _json_value(v)}
    return {
        "algorithm": context.algorithm, "alignment_steps": context.alignment_steps,
        "roi_rect": context.roi_rect, "roi_mode": context.roi_mode,
        "pixel_size_um": context.pixel_size_um, "source_px_um": context.source_px_um,
        "source_scale_factor": context.source_scale_factor, "parameters": parameters,
        "source_indices": context.source_indices, "source_revision": context.source_revision,
        "source_content_revision": context.source_content_revision,
        "parent_output_id": context.parent_output_id, "created_at": context.created_at,
        "source_paths": context.source_paths, "icc_profile": _encode_blob(context.icc_profile),
        "source_exif": _encode_blob(context.source_exif),
        "frame_exif": [_encode_blob(b) for b in context.frame_exif],
        "frame_icc_profiles": [_encode_blob(b) for b in context.frame_icc_profiles],
        "linear_dng_metadata": asdict(linear) if linear is not None else None,
    }


def _decode_context(metadata, frame_count):
    _validate_context_provenance(metadata, frame_count)
    def tuple_tree(value):
        return tuple(map(tuple_tree, value)) if isinstance(value, list) else value

    context = dict(metadata)
    for key in ("alignment_steps", "source_paths", "roi_rect", "source_indices"):
        if context.get(key) is not None:
            context[key] = tuple(context[key])
    for key in ("icc_profile", "source_exif"):
        context[key] = base64.b64decode(context[key], validate=True)
    for key in ("frame_exif", "frame_icc_profiles"):
        context[key] = tuple(base64.b64decode(b, validate=True) for b in context[key])
    if (calibration := context["linear_dng_metadata"]) is not None:
        from utils.linear_dng import LinearDNGMetadata, _validate_metadata
        calibration = LinearDNGMetadata(**{k: tuple_tree(v) for k, v in calibration.items()})
        _validate_metadata(calibration)
        context["linear_dng_metadata"] = calibration
    return context


def _save_depth(doc, write_pixels, cancelled):
    """What the result was merged by. Recovering hidden detail needs it, and the source map shows it."""
    if (depth := doc.context.rendered_depth) is None:
        return None
    return {
        "index": write_pixels("depth.bin", depth.index),
        "mask": None if depth.valid_mask is None else write_pixels("depth-mask.bin", np.asarray(depth.valid_mask).astype(np.uint8)),
        "valid_rect": [int(side) for side in depth.valid_rect], "reverse_order": bool(depth.reverse_order),
        "parameters": {k: v for k, v in depth.parameters.items() if isinstance(k, str) and _json_value(v)},
        "near_last": doc.hidden_detail.near_last(doc, cancelled) if doc.hidden_detail.has_recovery(doc) else None,
    }


def _validate_depth(session, photo_shape, register_asset):
    if (depth := session.get("depth")) is None:
        return
    if not isinstance(depth, dict):
        raise ValueError("Invalid retouch project depth")
    height, width = photo_shape[:2]
    for key, name, dtype in (("index", "depth.bin", np.float32), ("mask", "depth-mask.bin", np.uint8)):
        if key == "index" or depth.get(key) is not None:
            if _pixel_spec(depth.get(key)) != ((height, width), np.dtype(dtype)):
                raise ValueError("Invalid retouch project depth geometry")
            register_asset(depth[key], name)
    rect = depth.get("valid_rect")
    if (not isinstance(rect, list) or len(rect) != 4 or any(type(side) is not int or side < 0 for side in rect)
            or not rect[2] or not rect[3] or rect[0] + rect[2] > width or rect[1] + rect[3] > height
            or type(depth.get("reverse_order")) is not bool or not isinstance(depth.get("parameters"), dict)
            or type(depth.get("near_last")) not in (bool, type(None))):
        raise ValueError("Invalid retouch project depth")


def _load_depth(project, depth, cancelled):
    if depth is None:
        return None
    mask = None if depth["mask"] is None else np.asarray(_read_pixels(project, depth["mask"], cancelled)) != 0
    return RenderedDepth(_read_pixels(project, depth["index"], cancelled), tuple(depth["valid_rect"]), depth["reverse_order"],
                         depth["parameters"], mask)


def _save_exclusions(doc, write_pixels):
    """Where masks kept photos out of the result, so that the Detail Brush does not bring them back."""
    if (excluded := doc.context.source_exclusions) is None:
        return None
    return {"labels": write_pixels("exclusions.bin", excluded.labels), "sets": [list(photos) for photos in excluded.sets]}


def _validate_exclusions(session, photo_shape, count, register_asset):
    if (excluded := session.get("exclusions")) is None:
        return
    shape, dtype = _pixel_spec(excluded["labels"])
    sets = excluded["sets"]
    if (shape != photo_shape[:2] or dtype.kind != "u" or not isinstance(sets, list) or not sets
            or any(not isinstance(photos, list) or not photos or any(type(index) is not int for index in photos)
                   or photos != sorted(set(photos)) or photos[0] < 0 or photos[-1] >= count for photos in sets)):
        raise ValueError("Invalid retouch project exclusions")
    register_asset(excluded["labels"], "exclusions.bin")


def _load_exclusions(project, excluded, cancelled):
    if excluded is None:
        return None
    labels = _read_pixels(project, excluded["labels"], cancelled)
    if labels.max() > len(excluded["sets"]):
        raise ValueError("Invalid retouch project exclusions")
    return SourceExclusions(labels, tuple(map(tuple, excluded["sets"])))


def save_retouch_project(doc, record, path, *, protected_paths=(), cancelled=None):
    """Publish an entire sidecar generation by replacing the project manifest last."""
    if doc.stroke_active:
        raise ValueError("Finish the current stroke before saving")
    destination = os.path.abspath(os.fspath(path))
    if any(same_path(destination, src) for paths in (protected_paths, doc.context.source_paths) for src in paths):
        raise ValueError("Cannot overwrite a source image")
    _check_cancel(cancelled)
    previous = _owned_sidecars(destination)
    root = destination + ".sources"
    try:
        os.mkdir(root, mode=0o700)
        made_root = True
    except FileExistsError:
        made_root = False
    created, directory, committed = set(), None, False
    try:
        if (os.path.islink(root) or getattr(os.path, "isjunction", lambda _: False)(root)
                or not os.path.isdir(root)):
            raise ValueError("Invalid retouch project sidecar directory")
        directory = tempfile.mkdtemp(prefix="generation-", dir=root)
        generation = os.path.basename(directory)

        def asset(name):
            target = os.path.join(directory, name)
            created.add(target)
            return target, f"{generation}/{name}"

        def write_pixels(name, pixels):
            target, relative = asset(name)
            return {"asset": relative, **_write_pixels(target, pixels, cancelled)}

        with scratch_directory(explicit_directory=storage_directory()), without_source_cache_growth():
            def freeze(index, frame):
                captured = frame.image
                if type(captured) is LazySourceFrame and captured.linear_metadata is None:
                    captured.validate_source()
                    pixels, fingerprint = _freeze_reference_pixels(_reference_pixels(captured, cancelled), cancelled)
                    captured.validate_source()
                    doc.frames[index] = replace(frame, image=pixels)
                    return fingerprint
                if isinstance(captured, (LazySourceFrame, ProcessedFrame)):
                    doc.frames[index] = doc.resolve_source(index, cancelled)
                return None

            base = write_pixels("base.bin", doc.base)
            stacked = write_pixels("stacked.bin", doc.stacked_image) if doc.stacked_image is not None else None
            required = set(created)
            extra = {"depth": _save_depth(doc, write_pixels, cancelled), "exclusions": _save_exclusions(doc, write_pixels)}
            optional = created - required
            sources, frame_order, source_indices, digests = [], [], {}, []
            original = record.context
            selected = original.source_paths[1:] if original.parameters.get("selected_retouch_sources") else ()
            for index, frame in enumerate(doc.frames):
                _check_cancel(cancelled)
                fingerprint = freeze(index, frame)
                if (pixels := doc.frames[index].image) is None:
                    raise ValueError("A processed source frame is missing")
                origin = _original_source(original.frames[index].image)
                selected_path = selected[index] if index < len(selected) else None
                if origin is frame.image and fingerprint is not None and not _is_project_sidecar(origin.path):
                    expected = fingerprint
                    candidate = (origin.path, {"page": origin.page, "scale": origin.scale,
                                               "transforms": list(origin.transforms)})
                else:
                    candidate = None
                    if type(origin) is LazySourceFrame or selected_path is not None:
                        expected = fingerprint or _fingerprint(pixels, cancelled)
                        candidate = _reusable_source(origin, selected_path, expected, destination, cancelled)
                if candidate is None:
                    payload = write_pixels(f"frame-{index + 1:06d}.bin", pixels)
                    expected = {k: payload[k] for k in _SPEC_KEYS}
                else:
                    source, reference = candidate
                    if source not in source_indices:
                        source_indices[source] = len(sources)
                        dest_dir = os.path.dirname(destination)
                        try:
                            rel_src = os.path.relpath(source, dest_dir) if os.path.commonpath((source, dest_dir)) == dest_dir else source
                        except ValueError:
                            rel_src = source
                        sources.append(rel_src)
                    payload = {**expected, **reference, "source": source_indices[source]}
                digests.append(expected)
                frame_order.append({
                    **payload, "id": str(frame.frame_id), "name": frame.name, "frame_page": frame.page,
                    "offset_x": int(frame.offset_x), "offset_y": int(frame.offset_y), "aligned": bool(frame.aligned),
                })
                if frame.coverage is not None:
                    frame_order[-1]['coverage'] = frame.coverage.to_record()
            doc.context = replace(doc.context, frames=tuple(doc.frames))
            frozen = {"base": {k: base[k] for k in _SPEC_KEYS}, "frames": digests}
            history_path, history_relative = asset("history.ofretouch")
            _save_project_snapshot(doc, history_path, frozen, cancelled)
            history = {"asset": history_relative, "sha256": _digest_file(history_path, cancelled)}
            context = _context_metadata(doc.context)

        state = {
            "openfocus_project": FORMAT_VERSION, "sources": sources, "frame_order": frame_order,
            "owned_sidecars": sorted(os.path.relpath(p, root).replace(os.sep, "/") for p in created - optional),
            "retouch_session": {
                "version": 1, "label": record.label, "base": base, "stacked": stacked,
                "checkpoint": history, "context": context, "frame_index": doc.frame_index,
                "brightness_match": doc.photo_gains.saved_matching(),
            },
        }
        if optional:            # listed apart, so that versions that know none of them still open the project
            state["retouch_session"].update({key: value for key, value in extra.items() if value is not None})
            state["optional_sidecars"] = sorted(os.path.relpath(p, root).replace(os.sep, "/") for p in optional)
        if record.display_name:
            state['retouch_session']['display_name'] = record.display_name
        validate_retouch_project_state(destination, state)
        for sidecar in created:
            apply_destination_mode(sidecar, destination)
        apply_default_directory_mode(directory)
        if made_root:
            apply_default_directory_mode(root)
        atomic_json_write(destination, state, should_cancel=cancelled)
        committed = True
    finally:
        if not committed:
            _remove_owned_files(created)
            for folder in (directory, root if made_root else None):
                if folder is not None:
                    try:
                        os.rmdir(folder)
                    except OSError:
                        pass
    try:
        _retire_owned_files(previous)
    except OSError:
        from utils.logging_setup import get_logger
        get_logger(__name__).warning("Could not retire old project sidecars", exc_info=True)


def _validate_reference(frame, sources):
    source, scale, page, transforms = frame.get("source"), frame.get("scale"), frame.get("page"), frame.get("transforms")
    if (type(source) is not int or not 0 <= source < len(sources)
            or type(scale) not in (int, float) or not 0 < scale <= 1
            or type(page) is not int or page < 0 or not isinstance(transforms, list)):
        raise ValueError("Invalid retouch project source reference")
    codes = {"rotate": (0, 1, 2), "flip": (-1, 0, 1)}
    for op in transforms:
        if isinstance(op, dict):
            kind = op.get("operation")
            if (kind == "resize" and set(op) == {"operation", "width", "height"}
                    and all(type(op[k]) is int and op[k] > 0 for k in ("width", "height"))):
                continue
            if kind in codes and set(op) == {"operation", "code"} and type(op["code"]) is int and op["code"] in codes[kind]:
                continue
        raise ValueError("Invalid retouch project source transform")


def validate_retouch_project_state(path, state):
    """Validate the manifest without opening any pixel assets on the GUI thread."""
    path = os.path.abspath(os.fspath(path))
    try:
        session = state["retouch_session"]
        if (not isinstance(session, dict) or type(session.get("version")) is not int
                or session["version"] != 1 or not isinstance(session.get("label"), str)):
            raise ValueError("Unsupported retouch project version")
        if not isinstance(session.get('display_name', ''), str):
            raise ValueError('Invalid retouch project output name')
        sources, frames, owned = state["sources"], state["frame_order"], state["owned_sidecars"]
        if (not isinstance(sources, list) or not all(isinstance(item, str) and item for item in sources)
                or not isinstance(frames, list) or not frames or not isinstance(owned, list)
                or type(session.get("frame_index")) is not int or not 0 <= session["frame_index"] < len(frames)
                or not isinstance(session.get("context"), dict)):
            raise ValueError("Invalid retouch project manifest")
        _validate_context_provenance(session["context"], len(frames))
        assets = set()

        def register_asset(payload, name=None):
            asset = payload["asset"]
            _asset_path(path, asset, check_links=False)
            if asset in assets or (name is not None and asset.rsplit("/", 1)[1] != name):
                raise ValueError("Invalid retouch project asset assignment")
            assets.add(asset)

        base_shape, _ = _pixel_spec(session["base"])
        register_asset(session["base"], "base.bin")
        _validate_checksum(session["checkpoint"])
        register_asset(session["checkpoint"], "history.ofretouch")
        if session["stacked"] is not None:
            shape, _ = _pixel_spec(session["stacked"])
            if shape != base_shape:
                raise ValueError("Invalid original stacked image geometry")
            register_asset(session["stacked"], "stacked.bin")
        for index, frame in enumerate(frames):
            shape, _ = _pixel_spec(frame)
            x, y, page = frame.get("offset_x"), frame.get("offset_y"), frame.get("frame_page")
            if (not isinstance(frame.get("id"), str) or not isinstance(frame.get("name"), str)
                    or type(x) is not int or type(y) is not int or x < 0 or y < 0
                    or x + shape[1] > base_shape[1] or y + shape[0] > base_shape[0]
                    or type(frame.get("aligned")) is not bool
                    or (page is not None and (type(page) is not int or page < 0))):
                raise ValueError("Invalid retouch project source geometry")
            if 'coverage' in frame:
                if not frame['aligned'] or SourceCoverage.from_record(frame['coverage']) is None:
                    raise ValueError('Invalid retouch source coverage')
            if "asset" in frame:
                if "source" in frame:
                    raise ValueError("Invalid retouch project source assignment")
                register_asset(frame, f"frame-{index + 1:06d}.bin")
            else:
                _validate_reference(frame, sources)
        if not valid_saved_matching(session.get("brightness_match"), len(frames)):
            raise ValueError("Invalid retouch project brightness matching")
        required, optional = set(assets), state.get("optional_sidecars", [])
        _validate_depth(session, _pixel_spec(frames[0])[0], register_asset)
        _validate_exclusions(session, _pixel_spec(frames[0])[0], len(frames), register_asset)
        if (len(required) != len(owned) or required != set(owned) or not isinstance(optional, list)
                or len(optional) != len(assets - required) or set(optional) != assets - required
                or len({a.split("/", 1)[0] for a in assets}) != 1):
            raise ValueError("Invalid retouch project asset generation")
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid retouch project manifest") from exc


def load_retouch_project(path, state, *, cancelled=None):
    """Rebuild the retouch document and validate its checkpoint before opening it."""
    from utils.retouch import prepare_retouch_document

    project = os.path.abspath(os.fspath(path))
    session, sources = state["retouch_session"], state["sources"]
    checkpoint = session["checkpoint"]
    checkpoint_path = _asset_path(project, checkpoint["asset"])
    if _digest_file(checkpoint_path, cancelled) != checkpoint["sha256"]:
        raise ValueError("Retouch project history checksum does not match")
    try:
        metadata = _decode_context(session["context"], len(state["frame_order"]))
        with scratch_directory(explicit_directory=storage_directory()), without_source_cache_growth():
            frames, reference_frames = [], []
            base = _read_pixels(project, session["base"], cancelled)
            for item in state["frame_order"]:
                _check_cancel(cancelled)
                reference = None
                if "asset" in item:
                    image = _read_pixels(project, item, cancelled)
                else:
                    source = os.path.join(os.path.dirname(project), sources[item["source"]])
                    reference = _open_reference(source, item, item["shape"], cancelled)
                    if list(reference.shape) != item["shape"] or reference.dtype.str != item["dtype"]:
                        raise ValueError("Retouch project source geometry has changed: " + source)
                    image, fingerprint = _freeze_reference_pixels(_reference_pixels(reference, cancelled), cancelled)
                    if fingerprint != {k: item[k] for k in _SPEC_KEYS}:
                        raise ValueError("Retouch project source pixels do not match: " + item["name"])
                frame = SourceFrame(frame_id=item["id"], name=item["name"], image=image, offset_x=item["offset_x"],
                                    offset_y=item["offset_y"], aligned=item["aligned"], page=item.get("frame_page"),
                                    coverage=SourceCoverage.from_record(item.get('coverage')))
                frames.append(frame)
                reference_frames.append(replace(frame, image=reference) if reference is not None else frame)
            context = RenderContext(context_id=new_context_id(), width=base.shape[1], height=base.shape[0],
                                    dtype=base.dtype, frames=tuple(frames), **metadata,
                                    rendered_depth=_load_depth(project, session.get("depth"), cancelled),
                                    source_exclusions=_load_exclusions(project, session.get("exclusions"), cancelled))
            doc = prepare_retouch_document(base, context, cancelled=cancelled, restoring=True)
            if session.get("depth") is not None:
                doc.hidden_detail.restore_near_last(session["depth"]["near_last"])
            doc.photo_gains.restore_matching(session.get("brightness_match"))
            if session["stacked"] is not None:
                doc.stacked_image = _read_pixels(project, session["stacked"], cancelled)
            frozen = {"base": {k: session["base"][k] for k in _SPEC_KEYS},
                      "frames": [{k: item[k] for k in _SPEC_KEYS} for item in state["frame_order"]]}
            _load_project_snapshot(doc, checkpoint_path, frozen, cancelled)
            doc.frame_index = session["frame_index"]
            _check_cancel(cancelled)
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("Invalid retouch project metadata") from exc
    parameters, gains = context.parameters, doc.photo_gains
    if gains.rendered is not None or gains.matching != merge_matching(context):
        # A result that is edited further from this context keeps the matching.
        parameters = {**parameters, **gains.as_parameters()}
    return doc, replace(context, frames=tuple(reference_frames), parameters=parameters), session["label"]
