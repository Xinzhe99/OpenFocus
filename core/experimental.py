"""Desktop access rules for features still under development."""


def alignment_is_experimental(method):
    from core.algorithms import CROP_ONLY_ALIGNMENT, get_registration
    if method in (None, CROP_ONLY_ALIGNMENT):
        return False
    try:
        return get_registration(method).experimental
    except ValueError:
        return True


def experimental_enabled(window):
    return bool(getattr(window, 'experimental_features', False))


def alignment_is_locked(window, method):
    return not experimental_enabled(window) and alignment_is_experimental(method)


def legacy_enabled(window):
    """Return True when the user explicitly opted into superseded legacy models."""
    return bool(getattr(window, 'legacy_features', False))


def fusion_is_legacy(method):
    """Return True when the given fusion method id is marked legacy."""
    if not method or method == 'none':
        return False
    from core.algorithms import get_fusion
    try:
        return bool(get_fusion(method).legacy)
    except (KeyError, ValueError):
        return False
