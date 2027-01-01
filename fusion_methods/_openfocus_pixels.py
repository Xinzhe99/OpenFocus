"""Integer pixel-domain boundary shared by OpenFocus fusion methods."""
import cv2
import numpy as np

from core.frame_storage import create_transient_frame as create_frame


def frame_codes(source, img_resize, should_cancel):
    """Map u8 to v<<8, retain u16, and restore normalized internal floats."""
    from core.source_frames import resolve_frame
    from fusion_methods.openfocus_ab import _check_cancel

    _check_cancel(should_cancel)
    frame = resolve_frame(source)
    _check_cancel(should_cancel)
    if frame.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        raise ValueError(f"Unsupported fusion pixel type: {frame.dtype}")
    if img_resize is not None and frame.dtype.kind == 'f':
        frame = cv2.resize(np.asarray(frame, dtype=np.float32), tuple(map(int, img_resize)),
                           interpolation=cv2.INTER_AREA)
        _check_cancel(should_cancel)
        img_resize = None
    code = create_frame(frame.shape, np.int32)
    for start in range(0, frame.shape[0], 128):
        _check_cancel(should_cancel)
        rows = slice(start, min(frame.shape[0], start + 128))
        if frame.dtype == np.uint8:
            code[rows] = frame[rows].astype(np.int32) << 8
        elif frame.dtype == np.uint16:
            code[rows] = frame[rows]
        else:
            code[rows] = np.rint(np.clip(frame[rows], 0, 255) * 257.0)
    if img_resize is not None:
        _check_cancel(should_cancel)
        resized = cv2.resize(np.asarray(code, dtype=np.float32), tuple(map(int, img_resize)),
                             interpolation=cv2.INTER_AREA)
        output = create_frame(resized.shape, np.int32)
        for start in range(0, output.shape[0], 128):
            _check_cancel(should_cancel)
            output[start:start + 128] = np.rint(resized[start:start + 128])
        return output
    return code


def gray_codes(code, should_cancel, *, u8=False, depth_color=False):
    """Convert channel codes to grayscale for the selected fusion measure."""
    from fusion_methods.openfocus_ab import _check_cancel

    gray = create_frame(code.shape[:2], np.int32)
    for start in range(0, gray.shape[0], 128):
        _check_cancel(should_cancel)
        rows = slice(start, min(gray.shape[0], start + 128))
        pixels = code[rows]
        if code.ndim == 2:
            gray[rows] = pixels
        elif code.shape[2] == 1:
            gray[rows] = pixels[:, :, 0]
        else:
            total = pixels[:, :, :3].sum(axis=2, dtype=np.int32)
            if depth_color:
                gray[rows] = (total * 85) >> 8
            else:
                gray[rows] = ((total >> 8) // 3) << 8 if u8 else total // 3
    return gray


def frame_gray_codes(source, img_resize, should_cancel, *, depth_color=False):
    """Prepare gray without a full-size three-channel code copy."""
    from core.source_frames import resolve_frame
    from fusion_methods.openfocus_ab import _check_cancel

    _check_cancel(should_cancel)
    frame = resolve_frame(source)
    _check_cancel(should_cancel)
    if img_resize is None and frame.dtype in (np.uint8, np.uint16):
        from fusion_methods._openfocus_execution import run_bands
        from fusion_methods._openfocus_kernels import gray_rows

        gray = create_frame(frame.shape[:2], np.uint16)
        scale = 256 if frame.dtype == np.uint8 else 1

        def rows(start, stop):
            _check_cancel(should_cancel)
            gray_rows(frame, gray, start, stop, scale, depth_color)

        run_bands(gray.shape[0], 128, rows)
        return gray
    return gray_codes(frame_codes(frame, img_resize, should_cancel), should_cancel,
                      u8=frame.dtype == np.uint8, depth_color=depth_color)


def bounded_codes(gray):
    """Gray codes within 0 to 65535, changed in place: resizing can round past white, and NaN can give large negative codes."""
    return gray if gray.dtype == np.uint16 else np.clip(gray, 0, 65535, out=gray)


def seen_codes(gray, look, should_cancel):
    """The gray codes of a camera-linear photo in the brightness in which they are seen, changed in place.

    Without ``look`` the photo is developed already and nothing changes.
    """
    if look is not None:
        from fusion_methods._openfocus_execution import run_bands
        from fusion_methods.openfocus_ab import _check_cancel

        def rows(start, stop):
            _check_cancel(should_cancel)
            gray[start:stop] = look[bounded_codes(gray[start:stop])]

        run_bands(gray.shape[0], 128, rows)
    return gray


def output_codes(code, frames, should_cancel, *, e37=False):
    """Return u8 or the common float32 domain consumed by quantize_fuse_output."""
    import sys
    from fusion_methods.openfocus_ab import _check_cancel

    is_u8 = all(source.dtype == np.uint8 for source in frames)
    output = create_frame(code.shape, np.uint8 if is_u8 else np.float32)
    if code.dtype == np.uint16:
        km = sys.modules.get('fusion_methods._openfocus_kernels')
        hooks_default = km is None or (
            km.output_u16_to_u8_rows is getattr(km, '_DEFAULT_OUTPUT_U16_TO_U8_ROWS', None)
            and km.output_u16_to_f32_rows is getattr(km, '_DEFAULT_OUTPUT_U16_TO_F32_ROWS', None))
        if hooks_default and (code.ndim != 2 or (code.strides[1] == 2 and output.strides[1] == output.itemsize)):
            from core._native import load_native
            native = load_native()
            if native is not None and hasattr(native, 'of_output_codes_parallel'):
                from fusion_methods._openfocus_execution import _current
                job = _current.get()
                n_threads = job.workers if (job is not None and job.row_mode) else 1
                code_nd = code if type(code) is np.ndarray else code.view(np.ndarray)
                out_nd = output if type(output) is np.ndarray else output.view(np.ndarray)
                _check_cancel(should_cancel)
                native.of_output_codes_parallel(code_nd, out_nd, bool(is_u8), bool(e37),
                                                float(np.float32(1.0 / 257.0)), max(1, int(n_threads)))
                _check_cancel(should_cancel)
                return output

        from fusion_methods._openfocus_execution import run_bands
        from fusion_methods._openfocus_kernels import output_u16_to_f32_rows, output_u16_to_u8_rows

        factor = np.float32(1.0 / 257.0)

        def convert(start, stop):
            _check_cancel(should_cancel)
            if is_u8:
                output_u16_to_u8_rows(code, output, start, stop, e37)
            else:
                output_u16_to_f32_rows(code, output, start, stop, factor)

        run_bands(code.shape[0], 128, convert)
        return output

    for start in range(0, code.shape[0], 128):
        _check_cancel(should_cancel)
        rows = slice(start, min(code.shape[0], start + 128))
        block = np.clip(code[rows], 0, 65535)
        if is_u8:
            values = block.astype(np.int32) >> 8
            if e37:
                if values.ndim == 3 and values.shape[2] == 4:
                    values[:, :, :3] = np.maximum(values[:, :, :3] - 1, 0)
                else:
                    values = np.maximum(values - 1, 0)
            output[rows] = values
        else:
            output[rows] = block.astype(np.float32) * (1.0 / 257.0)
    return output
