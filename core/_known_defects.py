"""Photos remember that a search of their stack found no hot pixels, so that the same search is not made twice."""
from core.source_frames import SourceFrame, _active_raw_develop_settings

_SAMPLES = 9        # photos that a search looks at, in utils/sensor_cleanup.py and utils/fixed_marks.py


def _searched_stack(frames):
    """What a search for hot pixels depends on, or ``None`` unless the photos come straight from their files."""
    if not all(isinstance(frame, SourceFrame) for frame in frames):
        return None
    return (*vars(_active_raw_develop_settings()).items(), *(frame._source_cache_key() for frame in frames))


def note_no_defects(frames):
    """The same photos, which remember, also in other processes, that a search of this very stack found nothing."""
    if (stack := _searched_stack(frames)) is not None:
        for frame in frames:
            object.__setattr__(frame, '_without_defects', stack)
    return frames


def _same_photos_reversed(count):
    """Whether a search of ``count`` photos looks at the same ones when their order is reversed."""
    return count <= _SAMPLES or (count - 1) % (_SAMPLES - 1) == 0


def known_without_defects(frames):
    """Whether a search of these photos, in this order or one that gives the same samples, found nothing."""
    found = getattr(frames[0], '_without_defects', None) if frames else None
    if found is None or not all(getattr(frame, '_without_defects', None) is found for frame in frames):
        return False
    return found == _searched_stack(frames) or _same_photos_reversed(len(frames)) and found == _searched_stack(frames[::-1])
