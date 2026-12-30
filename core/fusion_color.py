"""Color preparation for mixed-profile 16-bit RGB fusion inputs."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from utils.image_utils import srgb_icc_profile

_TRANSFORM_BAND_BYTES = 8 << 20


@lru_cache(maxsize=1)
def fusion_working_profile():
    """ROMM RGB primaries and transfer curve, with a portable, stable ICC tag."""
    from imagecodecs import cms_profile

    encoded = np.linspace(0, 1, 4096, dtype=np.float32)
    linear = np.where(encoded <= .03125, encoded / 16, encoded ** 1.8)
    profile = cms_profile(
        'rgb', whitepoint=(.3457, .3585),
        primaries=(.7347, .2653, .1596, .8404, .0366, .0001), transferfunction=linear,
    )
    return profile[:24] + b'\x07\xd0\x00\x01\x00\x01\x00\x00\x00\x00\x00\x00' + profile[36:]


@dataclass(frozen=True)
class FusionColorTransform:
    source: bytes
    destination: bytes

    def __call__(self, pixels, *, should_cancel=None):
        from core.frame_storage import create_transient_frame, frame_region
        from core.registration import RegistrationCancelled
        from imagecodecs import CMS, cms_transform

        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled()
        from core.raw_look import finish_raw_look, is_raw_look
        source, look = self.source, is_raw_look(self.source)
        if look:
            source = srgb_icc_profile()
        destination = create_transient_frame(pixels.shape, np.uint16)
        alpha = pixels.shape[-1] == 4
        layout = 'bgra' if alpha else 'bgr'
        flags = CMS.FLAGS.COPY_ALPHA if alpha else 0
        row_bytes = pixels.shape[1] * pixels.shape[2] * np.dtype(np.uint16).itemsize
        rows_per_band = max(1, _TRANSFORM_BAND_BYTES // max(1, row_bytes))
        for start in range(0, pixels.shape[0], rows_per_band):
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled()
            band = slice(start, start + rows_per_band)
            with frame_region(pixels, band) as src, frame_region(destination, band, write=True) as dst:
                if look:
                    src = finish_raw_look(src if src.dtype == np.uint16 else src.astype(np.uint16) * 257, self.source)
                    if self.destination == source:
                        dst[...] = src
                        continue
                cms_transform(
                    np.ascontiguousarray(src), source, self.destination,
                    colorspace=layout, outcolorspace=layout, flags=flags, outdtype=np.uint16, out=dst,
                )
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled()
        return destination


@dataclass(frozen=True)
class FusionColorPlan:
    source_profiles: tuple[bytes, ...]
    output_profile: bytes

    def frame(self, frame, index):
        from core.source_frames import process_frame

        profile = self.source_profiles[index]
        if profile == self.output_profile and frame.dtype == np.uint16:
            return frame
        processor = FusionColorTransform(profile, self.output_profile)
        itemsize = np.dtype(np.uint16).itemsize
        return process_frame(
            frame, processor, dtype=np.uint16, store_source=False,
            scratch_bytes=min(frame.size * itemsize, _TRANSFORM_BAND_BYTES),
        )

    def apply(self, frames):
        if len(frames) != len(self.source_profiles):
            raise ValueError('Fusion color profiles do not match the source frames')
        return [self.frame(frame, index) for index, frame in enumerate(frames)]


def plan_fusion_colors(frames, profiles):
    """Keep a common profile and untagged stacks on the original fast path."""
    if not frames or len(profiles) != len(frames) or not any(profiles):
        return None
    if all(profile == profiles[0] for profile in profiles[1:]):
        return None
    if not any(frame.dtype == np.uint16 for frame in frames):
        return None
    if not all(
        frame.ndim == 3 and frame.shape[-1] in (3, 4) and not getattr(frame, 'grayscale', False)
        and frame.dtype in (np.uint8, np.uint16) and getattr(frame, 'linear_metadata', None) is None
        for frame in frames
    ):
        return None
    from core.raw_look import is_raw_look
    srgb = srgb_icc_profile()
    profiles = tuple(profile or srgb for profile in profiles)
    # RAW photos beside ordinary photos only need the RAW look, not a wider color space.
    ordinary = all(profile == srgb or is_raw_look(profile) for profile in profiles)
    return FusionColorPlan(profiles, srgb if ordinary else fusion_working_profile())
