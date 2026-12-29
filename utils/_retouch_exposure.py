"""The brightness that a merge gave each of its photos, for tools that copy from the unmatched photos."""
from __future__ import annotations

from threading import Lock


def merge_matching(context):
    """``(reference index, by color)`` when the merge matched the brightness of its photos, else ``None``."""
    count = len(context.frames)
    # Projects restored from disk keep the parameters but not the fusion details.
    settings = {**(context.parameters or {}), **dict(getattr(context.fusion_details, "options", ()))}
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


def stroke_gain(stroke):
    """Everything that a Source Brush stroke multiplies its photo by: a number, or one per color channel."""
    gain = (1.0 + float(stroke.get("brightness", 0)) / 100.0) * float(stroke.get("auto_brightness_gain", 1.0))
    photo = stroke.get("photo_gain", 1.0)
    return tuple(gain * channel for channel in photo) if isinstance(photo, list) else gain * photo


class PhotoGains:
    """Measures photos the way the merge did, when a tool needs them, and remembers the results."""

    def __init__(self, context):
        self._images = [frame.image for frame in context.frames]
        self.matching = merge_matching(context)
        self._means, self._lock = {}, Lock()
        #: Replay paints with the gain saved in the stroke instead of a new measurement.
        self.replayed = None

    def saved_matching(self):
        """``matching`` as a project stores it: by color and the reference photo, or nothing."""
        return [] if self.matching is None else [self.matching[1], self.matching[0]]

    def restore_matching(self, value):
        """Take over what ``saved_matching`` gave; ``None`` comes from projects that did not store it."""
        if value is not None:
            self.matching = (int(value[1]), bool(value[0])) if value and value[1] < len(self._images) else None

    def known(self, index):
        return self.matching is None or index == self.matching[0] or {index, self.matching[0]} <= self._means.keys()

    def stroke_entry(self, index):
        """What a stroke records about its photo; nothing when the merge left the photo as it was."""
        gain = self.gain(index) if self.replayed is None else self.replayed
        if gain == 1.0:
            return {}
        return {"photo_gain": list(gain) if isinstance(gain, (tuple, list)) else float(gain)}

    def _measure(self, indices, cancelled):
        """Brightness of photos that are not known yet."""
        missing = [index for index in dict.fromkeys(indices) if index not in self._means]
        if missing:
            from core.multi_focus_fusion import MultiFocusFusion
            fusion = MultiFocusFusion("openfocus_b", use_gpu=False, exposure_match_rgb=self.matching[1])
            means = fusion._exposure_gains_for_source(
                [self._images[index] for index in missing], cancelled, normalize_uint16=True, reference_index=None)
            self._means.update(zip(missing, means))

    def gain(self, index, cancelled=None):
        """Brightness factor of a photo: a number, or one per color channel (B, G, R)."""
        if self.matching is None or index == self.matching[0]:
            return 1.0
        if not self.known(index):
            with self._lock:
                self._measure((self.matching[0], index), cancelled)
        from utils.image_utils import _exposure_gain_for_means
        return _exposure_gain_for_means(self._means[index], self._means[self.matching[0]])
