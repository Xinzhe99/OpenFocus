"""Optional processing applied to a fused image in the 0–255 working domain."""

DEFAULT_SHARPEN_STRENGTH = 100
MAX_SHARPEN_STRENGTH = 200


def validate_sharpen_strength(value) -> int:
    """Return a valid integer sharpening percentage."""
    if type(value) is not int or not 0 <= value <= MAX_SHARPEN_STRENGTH:
        raise ValueError(f"sharpen_strength must be an integer from 0 to {MAX_SHARPEN_STRENGTH}")
    return value


def sharpen_output(image, should_cancel=None, *, strength=DEFAULT_SHARPEN_STRENGTH, thread_count=None):
    """Apply an unsharp mask to color channels at the requested strength percent."""
    import cv2
    from contextlib import nullcontext
    from core.registration import _check_cancel
    from core.resource_policy import require_memory
    from utils.memory import scoped_opencv_threads

    strength = validate_sharpen_strength(strength)
    _check_cancel(should_cancel)
    if strength == 0:
        return image
    require_memory(image.size * 12)
    color = image[..., :3] if image.ndim == 3 and image.shape[2] == 4 else image
    ctx = scoped_opencv_threads(thread_count or None) if color.size >= 262_144 else nullcontext()
    with ctx:
        try:
            from core._native import load_native
            native = load_native()
        except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
            native = None
        native_fn = getattr(native, "of_unsharp_mask_sigma1", None) if native is not None else None
        use_native = native_fn is not None and (image.dtype != "float32" or image.size >= 262_144)
        if use_native:
            _check_cancel(should_cancel)
            try:
                import numpy as np
                result = np.empty(image.shape if color is not image else color.shape, dtype=image.dtype)
                rc = native_fn(image if color is not image else color, result, strength / 200.0,
                               int(thread_count or 0))
            except (ImportError, OSError, RuntimeError, AttributeError, ValueError, TypeError):
                native_fn = None
            else:
                _check_cancel(should_cancel)
                if rc == 0:
                    return result
        blurred = cv2.GaussianBlur(color, (0, 0), 1.0)
        _check_cancel(should_cancel)
        amount = strength / 200
        sharpened = cv2.addWeighted(color, 1.0 + amount, blurred, -amount, 0, dst=blurred)
    _check_cancel(should_cancel)
    if sharpened.shape != color.shape:
        sharpened = sharpened.reshape(color.shape)
    if color is image:
        return sharpened
    result = image.copy()
    result[..., :3] = sharpened
    _check_cancel(should_cancel)
    return result
