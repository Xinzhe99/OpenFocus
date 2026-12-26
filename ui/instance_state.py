"""Process-wide primary/secondary desktop instance flag."""

_SECONDARY_INSTANCE = False


def is_secondary_instance() -> bool:
    """Return True when the current desktop process was launched as an independent secondary window."""
    return bool(_SECONDARY_INSTANCE)


def set_secondary_instance(value: bool) -> None:
    global _SECONDARY_INSTANCE
    _SECONDARY_INSTANCE = bool(value)
