"""Conservative, advisory comparison of neighbouring source frames."""
import numpy as np

_MAX_DIFFERENCE = 2.0 / 255.0
_MEAN_DIFFERENCE = 1.0 / 255.0
_BLOCK = 256


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Stack review cancelled")


def _difference(first, second, cancel):
    if (first.shape != second.shape or first.ndim not in (2, 3) or not first.size
            or first.dtype not in (np.uint8, np.uint16) or second.dtype not in (np.uint8, np.uint16)):
        return None
    first_scale, second_scale = float(np.iinfo(first.dtype).max), float(np.iinfo(second.dtype).max)
    total = 0.0
    native = None
    try:
        from core._native import load_native
        native = load_native()
    except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
        pass
    if native is not None and hasattr(native, "of_stack_review_diff") and first.flags.c_contiguous and second.flags.c_contiguous:
        tol = _MAX_DIFFERENCE + 1e-7
        for y in range(0, first.shape[0], _BLOCK):
            _check_cancel(cancel)
            a, b = first[y:y + _BLOCK], second[y:y + _BLOCK]
            result = native.of_stack_review_diff(a, b, tol)
            if result is None:
                return None
            total += float(result)
    else:
        for y in range(0, first.shape[0], _BLOCK):
            for x in range(0, first.shape[1], _BLOCK):
                _check_cancel(cancel)
                region = np.s_[y:y + _BLOCK, x:x + _BLOCK]
                delta = np.abs(first[region].astype(np.float32) / first_scale
                               - second[region].astype(np.float32) / second_scale)
                if float(delta.max()) > _MAX_DIFFERENCE + 1e-7:
                    return None
                total += float(delta.sum(dtype=np.float64))
    mean = total / first.size
    return mean if mean <= _MEAN_DIFFERENCE + 1e-7 else None


def analyze_frames(frames, cancel=None):
    """Return suggestions for nearly identical adjacent frames, never exclusions."""
    from core.registration import RegistrationCancelled
    from core.source_frames import resolve_frame

    previous = None
    results = []
    for index, frame in enumerate(frames):
        _check_cancel(cancel)
        try:
            frame = resolve_frame(frame, should_cancel=cancel)
        except RegistrationCancelled as exc:
            raise InterruptedError("Stack review cancelled") from exc
        _check_cancel(cancel)
        if previous is not None:
            difference = _difference(previous, frame, cancel)
            if difference is not None:
                results.append({"index": index, "reference_index": index - 1, "difference": difference})
        previous = frame
    _check_cancel(cancel)
    return results
