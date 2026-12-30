"""The brightness that a merge gave each of its photos, for tools that copy from the unmatched photos."""
from __future__ import annotations

import math
from threading import Lock


def _settings(context):
    # Projects restored from disk keep the parameters but not the fusion details.
    return {**(context.parameters or {}), **dict(getattr(context.fusion_details, "options", ()))}


def merge_matching(context):
    """``(reference index, by color)`` when the merge matched the brightness of its photos, else ``None``."""
    count, settings = len(context.frames), _settings(context)
    if count < 2 or not settings.get("exposure_match"):
        return None
    reference = settings.get("exposure_reference_index")
    if reference is None:
        reference = 0
        if settings.get("sort_mode") == "desc":
            from core.algorithms import get_fusion
            try:
                reference = count - 1 if get_fusion(context.algorithm).sort_frames else 0
            except (KeyError, ValueError):
                return None
    if type(reference) is not int or not 0 <= reference < count:
        return None
    return reference, bool(settings.get("exposure_match_rgb"))


def stroke_gains(stroke):
    """What a Source Brush stroke multiplies its photo by.

    First the factor of the merge, which is one per color channel or one for all. The merge clipped its result,
    so the brightness set for the brush is a second step.
    """
    photo = stroke.get("photo_gain", 1.0)
    return (tuple(photo) if isinstance(photo, list) else photo,
            (1.0 + float(stroke.get("brightness", 0)) / 100.0) * float(stroke.get("auto_brightness_gain", 1.0)))


def _is_gain(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _are_gains(value, count):
    return isinstance(value, (list, tuple)) and len(value) == count and all(
        (len(gain) == 3 and all(map(_is_gain, gain))) if isinstance(gain, (list, tuple)) else _is_gain(gain) for gain in value)


def valid_saved_matching(value, count):
    """Whether a project with ``count`` photos can hold this ``PhotoGains.saved_matching``."""
    if value is None or value == []:
        return True
    if not (isinstance(value, list) and len(value) in (2, 3) and type(value[0]) is bool
            and type(value[1]) is int and value[1] >= 0):
        return False
    return len(value) == 2 or _are_gains(value[2], count)


class PhotoGains:
    """Measures photos the way the merge did, when a tool needs them, and remembers the results."""

    def __init__(self, context, frames=None):
        # The document's own list: it replaces photos by copies, which stay readable when the files are gone.
        self._frames = context.frames if frames is None else frames
        self.matching = merge_matching(context)
        #: Factors that the render reported. It may have measured the photos before they were aligned or cropped.
        self.rendered = None
        details = context.fusion_details
        self._take_rendered(_settings(context).get("exposure_gains") if details is None else details.exposure_gains)
        self._measured, self._all_measured, self._lock, self._all_lock = {}, False, Lock(), Lock()
        #: Replay paints with the gains saved in the stroke, by name, instead of new measurements.
        self.replayed = None

    def _take_rendered(self, gains):
        if self.matching is not None and _are_gains(gains, len(self._frames)):
            self.rendered = tuple(tuple(map(float, gain)) if isinstance(gain, (tuple, list)) else float(gain) for gain in gains)

    def _rendered_lists(self):
        return [] if self.rendered is None else [[list(g) if isinstance(g, tuple) else g for g in self.rendered]]

    def saved_matching(self):
        """What a project stores: by color, the reference photo and the render's own factors if known, or nothing."""
        return [] if self.matching is None else [self.matching[1], self.matching[0], *self._rendered_lists()]

    def as_parameters(self):
        """The same as render parameters, which ``PhotoGains`` reads where a context has no fusion details."""
        if self.matching is None:
            return {"exposure_match": False}
        return {"exposure_match": True, "exposure_reference_index": self.matching[0], "exposure_match_rgb": self.matching[1],
                "exposure_gains": next(iter(self._rendered_lists()), None)}

    def restore_matching(self, value):
        """Take over what ``saved_matching`` gave; ``None`` comes from projects that did not store it."""
        if value is not None:
            self.matching = (int(value[1]), bool(value[0])) if value and value[1] < len(self._frames) else None
            self.rendered = None
            self._take_rendered(value[2] if len(value) > 2 else None)

    def known(self, index):
        return (self.matching is None or self.rendered is not None or index == self.matching[0]
                or index in self._measured)

    def stroke_entry(self, index):
        """What a stroke records about its photo; nothing when the merge left the photo as it was."""
        if self.replayed is not None:
            return dict(self.replayed)
        gain = self.gain(index)
        if gain == 1.0:
            return {}
        return {"photo_gain": list(gain) if isinstance(gain, (tuple, list)) else float(gain)}

    def _measure(self, index, cancelled):
        """Always together with the reference: a thumbnail and a whole photo give brightness on different scales."""
        return self._gains_of([self._frames[i] for i in (self.matching[0], index)], 0, cancelled)[1]

    def _gains_of(self, frames, reference, cancelled):
        from core.multi_focus_fusion import MultiFocusFusion
        fusion = MultiFocusFusion("openfocus_b", use_gpu=False, exposure_match_rgb=self.matching[1])
        return fusion._exposure_gains_for_source([frame.image for frame in frames], cancelled, normalize_uint16=True, reference_index=reference)

    def measure_all(self, cancelled=None):
        """Measure every photo together, as the merge did. A single one does not have to wait for this."""
        if self.matching is not None and self.rendered is None:
            with self._all_lock:
                if not self._all_measured:
                    self._measured.update(enumerate(self._gains_of(self._frames, self.matching[0], cancelled)))
                    self._all_measured = True

    def gain(self, index, cancelled=None):
        """Brightness factor of a photo: a number, or one per color channel (B, G, R)."""
        if self.matching is None or index == self.matching[0]:
            return 1.0
        if self.rendered is not None:
            return self.rendered[index]
        if index in self._measured:         # without waiting for another photo that is being measured
            return self._measured[index]
        with self._lock:
            if index not in self._measured:
                self._measured[index] = self._measure(index, cancelled)
            return self._measured[index]
