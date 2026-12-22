"""Desktop access rules for experimental and archived features."""


def alignment_is_experimental(method):
    from core.algorithms import STACK_CROP_ALIGNMENTS, get_registration
    if method is None or method in STACK_CROP_ALIGNMENTS:
        return False
    try:
        spec = get_registration(method)
        return spec.experimental and not spec.legacy
    except ValueError:
        return True


def alignment_is_legacy(method):
    from core.algorithms import STACK_CROP_ALIGNMENTS, get_registration
    if method is None or method in STACK_CROP_ALIGNMENTS:
        return False
    try:
        return get_registration(method).legacy
    except ValueError:
        return False


def experimental_enabled(window):
    return bool(getattr(window, 'experimental_features', False))


def alignment_is_locked(window, method):
    return bool(alignment_lock_hint_key(window, method))


def alignment_lock_hint_key(window, method):
    from core.algorithms import STACK_CROP_ALIGNMENTS, get_registration
    if method is None or method in STACK_CROP_ALIGNMENTS:
        return ''
    try:
        spec = get_registration(method)
    except ValueError:
        return '' if experimental_enabled(window) else 'experimental_locked_hint'
    if spec.legacy:
        return '' if legacy_enabled(window) else 'legacy_alignment_locked_hint'
    return 'experimental_locked_hint' if spec.experimental and not experimental_enabled(window) else ''


def legacy_enabled(window):
    return bool(getattr(window, 'legacy_features', False))


def fusion_is_legacy(method):
    if not method or method == 'none':
        return False
    from core.algorithms import get_fusion
    try:
        return bool(get_fusion(method).legacy)
    except (KeyError, ValueError):
        return False
