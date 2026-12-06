"""Regression tests for the OpenFocus application icon PNG and ICO assets."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PNG_PATH = ROOT / "assets" / "OpenFocus.png"
ICO_PATH = ROOT / "assets" / "OpenFocus.ico"
EXPECTED_ICO_SIZES = {
    (16, 16),
    (24, 24),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
}


def test_app_icon_png_alpha_is_clean_and_contiguous():
    assert PNG_PATH.is_file()
    with Image.open(PNG_PATH) as img:
        assert img.size == (1024, 1024)
        assert img.mode == "RGBA"
        rgba = np.array(img)

    alpha = rgba[..., 3]
    # Transparent corners
    assert int(alpha[0, 0]) == 0
    assert int(alpha[0, -1]) == 0
    assert int(alpha[-1, 0]) == 0
    assert int(alpha[-1, -1]) == 0

    # Smooth anti-aliased edge (not quantized to 0/120/255)
    assert len(np.unique(alpha)) > 16

    # Single connected non-zero silhouette without stray islands
    nonzero = (alpha > 0).astype(np.uint8)
    num_components, _ = cv2.connectedComponents(nonzero, connectivity=8)
    assert num_components == 2

    # Zero interior holes or semi-transparent pockets inside the eroded silhouette
    eroded = cv2.erode(nonzero, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    assert int((alpha[eroded > 0] < 255).sum()) == 0

    # Previously smudged exterior shadow areas beneath the cards must be fully transparent
    assert int(alpha[775:825, 290:390].max()) == 0
    assert int(alpha[622:655, 200:225].max()) == 0
    assert int(alpha[910:930, 470:740].max()) == 0

    # Fully transparent pixels must have zeroed RGB channels
    assert int((rgba[alpha == 0, :3] != 0).sum()) == 0


def test_app_icon_ico_has_all_expected_rgba_sizes():
    assert ICO_PATH.is_file()
    with Image.open(ICO_PATH) as ico:
        sizes = set(ico.info.get("sizes", ()))
    assert sizes == EXPECTED_ICO_SIZES

    for size in sorted(EXPECTED_ICO_SIZES):
        with Image.open(ICO_PATH) as frame:
            frame.size = size
            frame.load()
            rgba = np.array(frame.convert("RGBA"))
        w, h = size
        assert rgba.shape == (h, w, 4)
        assert int(rgba[0, 0, 3]) == 0
        assert int(rgba[h // 2, w // 2, 3]) == 255


def test_app_icon_loads_in_qt(qapp):
    from PyQt6.QtGui import QIcon, QPixmap

    pixmap = QPixmap(str(PNG_PATH))
    assert not pixmap.isNull()
    assert pixmap.size().width() == 1024
    assert pixmap.size().height() == 1024

    icon = QIcon(str(ICO_PATH))
    assert not icon.isNull()
    for w, h in EXPECTED_ICO_SIZES:
        assert not icon.pixmap(w, h).isNull()
