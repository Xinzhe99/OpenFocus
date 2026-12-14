"""Static three-layer RGB scene with sampled focus planes and region masks.

Two independent geometric scenes (``primary`` and ``holdout``) share the same
premultiplied-alpha physical rules: each layer stores premultiplied BGR plus a
coverage plane, ``over`` composites front over back, ``composite_layers``
stacks from the background toward the foreground, and ``blur_layer`` blurs the
colour and coverage planes together.  The holdout differs only in the scene
description: reversed foreground slope, different object colours, texture
frequencies, filament widths and positions.  Scenes render as uint8 or uint16;
the 16-bit path keeps genuine low-bit content because the float composite is
fractional before quantization.
"""
from dataclasses import dataclass

import cv2
import numpy as np


LAYER_SIGMA = 6.0
FLAT_SIZE = 40
FLAT_CLEARANCE = 18


@dataclass(frozen=True)
class LayerMasks:
    visible: np.ndarray
    boundary: np.ndarray
    filament: np.ndarray
    flat: np.ndarray

    def counts(self):
        return {name: int(mask.sum()) for name, mask in (
            ('visible', self.visible), ('boundary', self.boundary), ('filament', self.filament), ('flat', self.flat))}


@dataclass(frozen=True)
class LayeredSpec:
    """Scene description; every geometric/colour/frequency knob lives here."""
    name: str
    bg_base: float
    bg_periods: tuple            # (fx, fy, fxy)
    bg_checker: tuple            # (cx, cy)
    bg_channels: tuple           # (r, g, b) multipliers
    bg_noise: float
    flat_color: tuple
    accent_color: tuple
    accent_offsets: tuple        # (top, bottom, left, right) px from bottom-right
    mid_anchors: tuple           # four (x, y) fractions
    mid_base: tuple              # (r, g, b) bases
    mid_periods: tuple
    mid_accent_anchors: tuple
    mid_accent_color: tuple
    mid_cut: float
    mid_cut_color: tuple
    fg_anchors: tuple            # five (x, y) fractions
    fg_base: tuple
    fg_periods: tuple
    solid_center: tuple          # (x, y) fractions
    solid_radius: float
    solid_color: tuple
    filament_band: tuple         # (lo, hi) distance band in px
    filament_offsets: tuple
    filament_angle: float
    filament_anchor_x: float
    filament_y: tuple            # (lo, hi) fractions
    filament_h_offsets: tuple
    filament_h_angle: float
    filament_h_x: tuple          # (lo, hi) fractions
    filament_color: tuple


PRIMARY_SCENE = LayeredSpec(
    name='primary', bg_base=110.0, bg_periods=(19.0, 27.0, 5.0), bg_checker=(13, 17),
    bg_channels=(0.88, 1.0, 1.08), bg_noise=7.0, flat_color=(38, 53, 68), accent_color=(203, 192, 161),
    accent_offsets=(95, 43, 125, 35),
    mid_anchors=((0.12, 0.22), (0.64, 0.12), (0.79, 0.56), (0.28, 0.73)),
    mid_base=(202.0, 78.0, 47.0), mid_periods=(8.0, 11.0, 14.0),
    mid_accent_anchors=((0.51, 0.17), (0.88, 0.31), (0.80, 0.65), (0.57, 0.58)), mid_accent_color=(52, 157, 174),
    mid_cut=0.55, mid_cut_color=(26, 39, 53),
    fg_anchors=((0.06, 0.58), (0.48, 0.34), (0.93, 0.70), (0.85, 0.94), (0.14, 0.94)),
    fg_base=(192.0, 166.0, 93.0), fg_periods=(7.0, 9.0, 12.0),
    solid_center=(0.68, 0.64), solid_radius=0.115, solid_color=(183, 69, 56),
    filament_band=(0.65, 1.65), filament_offsets=(-0.09, -0.025, 0.055, 0.13), filament_angle=0.6,
    filament_anchor_x=0.47, filament_y=(0.19, 0.84),
    filament_h_offsets=(-0.06, 0.045), filament_h_angle=0.18, filament_h_x=(0.13, 0.90),
    filament_color=(235, 230, 201))

# Independent geometric holdout: reversed foreground slope, cool/warm palette
# swap, higher texture frequencies, wider filaments on the opposite slant and
# a relocated solid occluder.  Same premultiplied-alpha rules as above.
HOLDOUT_SCENE = LayeredSpec(
    name='holdout', bg_base=124.0, bg_periods=(13.0, 19.0, 3.5), bg_checker=(11, 21),
    bg_channels=(1.06, 1.0, 0.9), bg_noise=6.0, flat_color=(84, 40, 44), accent_color=(150, 170, 120),
    accent_offsets=(80, 38, 110, 30),
    mid_anchors=((0.14, 0.24), (0.66, 0.14), (0.82, 0.52), (0.30, 0.70)),
    mid_base=(60.0, 138.0, 158.0), mid_periods=(5.5, 7.0, 9.0),
    mid_accent_anchors=((0.55, 0.20), (0.90, 0.34), (0.78, 0.68), (0.52, 0.60)), mid_accent_color=(196, 132, 54),
    mid_cut=-0.48, mid_cut_color=(48, 36, 30),
    fg_anchors=((0.06, 0.34), (0.48, 0.58), (0.93, 0.30), (0.85, 0.94), (0.14, 0.94)),
    fg_base=(96.0, 158.0, 128.0), fg_periods=(4.5, 6.0, 8.0),
    solid_center=(0.34, 0.66), solid_radius=0.10, solid_color=(46, 84, 168),
    filament_band=(0.9, 2.7), filament_offsets=(-0.12, -0.02, 0.07, 0.16), filament_angle=-0.45,
    filament_anchor_x=0.5, filament_y=(0.22, 0.86),
    filament_h_offsets=(-0.05, 0.06), filament_h_angle=-0.3, filament_h_x=(0.12, 0.88),
    filament_color=(242, 214, 168))

SCENE_VARIANTS = {'primary': PRIMARY_SCENE, 'holdout': HOLDOUT_SCENE}


def _polygon(points, shape):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(points, dtype=np.float64)).astype(np.int32)], 1, cv2.LINE_8)
    return mask.astype(bool)


def _disk(center, radius, shape):
    yy, xx = np.indices(shape[:2], dtype=np.float64)
    return (xx - center[0]) ** 2 + (yy - center[1]) ** 2 <= radius ** 2


def _quantize(floating, peak, dtype):
    return np.rint(np.clip(floating, 0.0, peak)).astype(dtype)


def make_layered_scene(height, width, *, seed=631, n_frames=None, variant='primary', dtype=np.uint8):
    """Store foreground, midground and background in that order.

    The foreground has a slanted boundary, a solid occluder and fine crossing
    filaments. A reserved upper-left background patch stays outside every
    foreground mask and supplies a noise-free flat measurement region.  ``dtype``
    selects uint8 (peak 255) or uint16 (peak 65535); the float composite is
    fractional, so the 16-bit path keeps genuine low-bit content.
    """
    if height < FLAT_SIZE + FLAT_CLEARANCE or width < FLAT_SIZE + FLAT_CLEARANCE:
        raise ValueError('The layered scene requires at least 58x58 pixels')
    if variant not in SCENE_VARIANTS:
        raise ValueError(f'Unknown layered scene variant {variant!r}')
    spec = SCENE_VARIANTS[variant]
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError('The layered scene supports uint8 or uint16')
    peak = 65535.0 if dtype == np.uint16 else 255.0
    shape = (height, width)
    yy, xx = np.indices(shape, dtype=np.float64)
    rng = np.random.default_rng(seed)

    bg_fx, bg_fy, bg_fxy = spec.bg_periods
    cx, cy = spec.bg_checker
    background = spec.bg_base + 28 * np.sin(xx / bg_fx) + 19 * np.cos(yy / bg_fy)
    background += 24 * np.sin((xx + 0.4 * yy) / bg_fxy)
    background += rng.uniform(-spec.bg_noise, spec.bg_noise, shape)
    background += 35 * ((xx // cx + yy // cy) % 2)
    background_rgb = np.stack([background * spec.bg_channels[0], background * spec.bg_channels[1],
                               background * spec.bg_channels[2]], axis=2)
    top, bottom, left, right = spec.accent_offsets
    background_rgb[max(0, height - top):height - bottom, max(0, width - left):width - right] = spec.accent_color
    background_rgb[:FLAT_SIZE, :FLAT_SIZE] = spec.flat_color
    background_coverage = np.ones(shape, np.float64)

    midground_coverage = _polygon([(x * width, y * height) for x, y in spec.mid_anchors], shape)
    mid_fx, mid_fy, mid_fxy = spec.mid_periods
    r0, g0, b0 = spec.mid_base
    midground_rgb = np.stack([r0 + 24 * np.sin(xx / mid_fx), g0 + 20 * np.cos(yy / mid_fy),
                              b0 + 16 * np.sin((xx - yy) / mid_fxy)], axis=2)
    right_region = _polygon([(x * width, y * height) for x, y in spec.mid_accent_anchors], shape)
    midground_rgb[right_region] = spec.mid_accent_color
    diagonal = np.abs(xx - 0.5 * width - spec.mid_cut * (yy - 0.2 * height)) < 1.2
    midground_coverage &= ~diagonal
    midground_rgb[diagonal] = spec.mid_cut_color

    foreground_coverage = _polygon([(x * width, y * height) for x, y in spec.fg_anchors], shape)
    solid = _disk((spec.solid_center[0] * width, spec.solid_center[1] * height), spec.solid_radius * width, shape)
    fg_fx, fg_fy, fg_fxy = spec.fg_periods
    fr, fg_g, fb = spec.fg_base
    foreground_rgb = np.stack([fr + 27 * np.cos(yy / fg_fx), fg_g + 23 * np.sin(xx / fg_fy),
                               fb + 18 * np.cos((xx + yy) / fg_fxy)], axis=2)
    foreground_rgb[solid] = spec.solid_color
    filament = np.zeros(shape, bool)
    lo, hi = spec.filament_band
    y_lo, y_hi = spec.filament_y
    for offset in spec.filament_offsets:
        distance = np.abs(xx - (spec.filament_anchor_x + offset) * width - spec.filament_angle * (yy - 0.25 * height))
        filament |= (distance >= lo) & (distance <= hi) & (yy > y_lo * height) & (yy < y_hi * height)
    h_lo, h_hi = spec.filament_h_x
    for offset in spec.filament_h_offsets:
        distance = np.abs(yy - (0.40 + offset) * height - spec.filament_h_angle * (xx - 0.5 * width))
        filament |= (distance >= lo) & (distance <= hi) & (xx > h_lo * width) & (xx < h_hi * width)
    # At small dimensions the scaled shapes can cross the fixed noise patch.
    for mask in (foreground_coverage, midground_coverage, filament):
        mask[:FLAT_SIZE, :FLAT_SIZE] = False
    foreground_coverage |= filament
    foreground_rgb[filament & ~solid] = spec.filament_color

    def premultiplied(color, coverage):
        return np.dstack([np.clip(color, 0, 255) * coverage[..., None], coverage])

    layers = [premultiplied(foreground_rgb, foreground_coverage),
              premultiplied(midground_rgb, midground_coverage),
              premultiplied(background_rgb, background_coverage)]
    noiseless = composite_layers(layers)
    near = layers[0][..., 3] > 0
    mid = layers[1][..., 3] > 0
    ids = np.full(shape, 2, np.uint8)
    ids[mid] = 1
    ids[near] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    boundary = cv2.morphologyEx(ids, cv2.MORPH_GRADIENT, kernel) != 0
    flat = np.zeros(shape, bool)
    flat[FLAT_CLEARANCE:FLAT_SIZE - FLAT_CLEARANCE, FLAT_CLEARANCE:FLAT_SIZE - FLAT_CLEARANCE] = True
    flat &= (ids == 2) & ~boundary & ~filament
    ground_truth = _quantize(noiseless * (peak / 255.0), peak, dtype)
    metadata = {'height': height, 'width': width, 'seed': seed, 'variant': spec.name, 'sigma_pixels': LAYER_SIGMA,
                'flat_size': FLAT_SIZE, 'flat_clearance_pixels': FLAT_CLEARANCE, 'dtype': dtype.name, 'peak': peak,
                'blur_border': 'BORDER_REFLECT_101', 'composite_order_far_to_near': [2, 1, 0],
                'noise_domain': f'float RGB 0..255 scaled to peak {peak:g}, after compositing before quantization'}
    if n_frames is not None:
        if n_frames < 3:
            raise ValueError('The layered benchmark requires at least three frames')
        metadata['frame_count'] = n_frames
        metadata['focus_indices'] = [0, (n_frames - 1) // 2, n_frames - 1]
    return {'ground_truth': ground_truth, 'noiseless_composite': noiseless, 'layers': layers,
            'layer_ids': ids, 'masks': LayerMasks(near | mid | (ids == 2), boundary, filament, flat),
            'metadata': metadata}


def blur_layer(layer, sigma):
    """Blur premultiplied BGR and coverage together, preserving the alpha plane."""
    if sigma == 0:
        return layer
    return cv2.GaussianBlur(layer, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def over(front, back):
    alpha = front[..., 3:4]
    return front[..., :3] + (1 - alpha) * back[..., :3]


def composite_layers(layers):
    """Composite from the background (last entry) toward the foreground."""
    result = np.zeros(layers[-1].shape[:2] + (3,), np.float64)
    for layer in layers[::-1]:
        result = over(layer, result)
    return result


def make_layered_stack(scene, n_frames, *, noise=0.0, noise_seed=None):
    if n_frames < 3:
        raise ValueError('The layered benchmark requires at least three frames')
    metadata = scene['metadata']
    peak = metadata['peak']
    dtype = np.dtype(metadata['dtype'])
    focus_indices = [0, (n_frames - 1) // 2, n_frames - 1]
    metadata['frame_count'] = n_frames
    metadata['focus_indices'] = focus_indices
    rng = np.random.default_rng(metadata['seed'] if noise_seed is None else noise_seed)
    frames = []
    for index in range(n_frames):
        layers = [blur_layer(layer, LAYER_SIGMA * abs(index - z) / (n_frames - 1))
                  for layer, z in zip(scene['layers'], focus_indices)]
        floating = np.clip(composite_layers(layers), 0, 255) * (peak / 255.0)
        if noise:
            floating = np.clip(floating + rng.normal(0.0, noise * peak / 255.0, floating.shape), 0, peak)
        frames.append(_quantize(floating, peak, dtype))
    return frames


def flat_standard_deviation(image, flat_mask):
    """Mean of per-channel standard deviations in an unobstructed flat region."""
    channels = [float(image[..., c][flat_mask].astype(np.float64).std()) for c in range(image.shape[2])]
    return {'per_channel': channels, 'mean': float(np.mean(channels))}