"""GFG-FGF and GFF borrow disk-mapped frames through ``frame_region``.

Both fusion methods read resolved frames pixel by pixel. Wrapping each read in
``frame_region`` re-opens a private mapping over the frame and closes it on
exit, so a 30-300 frame 8K disk stack no longer keeps every memmap page
resident in VmRSS. The fused output must stay bit-identical to the same stack
held in RAM.
"""
import numpy as np
import pytest

import fusion_methods.gfg_fgf as gfg_fgf
import fusion_methods.gff as gff
from core.frame_storage import store_frame


def _color_stack(size=(96, 128), num=5, seed=7):
    """Five uint8 BGR frames with alternating sharp/blurred focus."""
    import cv2
    rng = np.random.default_rng(seed)
    stack = []
    for i in range(num):
        frame = rng.integers(40, 200, (size[0], size[1], 3), dtype=np.uint8)
        if i % 2:
            k = 3 + 2 * i
            frame = cv2.GaussianBlur(frame, (k, k), 0)
        stack.append(frame)
    return stack


def _count_frame_regions(monkeypatch, module):
    calls = [0]
    real = module.frame_region

    def counting(image, *args, **kwargs):
        calls[0] += 1
        return real(image, *args, **kwargs)

    monkeypatch.setattr(module, 'frame_region', counting)
    return calls


def _fuse(module, stack):
    if module is gfg_fgf:
        return gfg_fgf.gfgfgf_impl(stack, kernel_size=7)
    return gff.gff_impl(stack, None, kernel_size=31)


@pytest.mark.parametrize('module', [gfg_fgf, gff], ids=['gfg_fgf', 'gff'])
def test_disk_mapped_stack_borrows_frames_and_matches_ram(monkeypatch, module):
    stack = _color_stack()
    ram_out = _fuse(module, stack)

    disk = [store_frame(frame, prefer_ram=False) for frame in stack]
    calls = _count_frame_regions(monkeypatch, module)
    disk_out = _fuse(module, disk)

    assert calls[0] > 0
    np.testing.assert_array_equal(disk_out, ram_out)