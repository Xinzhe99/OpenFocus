"""Read back an OpenCV video before publishing its staged file."""
from __future__ import annotations

from typing import Callable

import cv2


def validate_opencv_video(
    path: str,
    size: tuple[int, int],
    frame_count: int,
    *,
    check_cancel: Callable[[], None] | None = None,
) -> None:
    """Verify decoded dimensions and frame count, independent of container metadata."""
    if check_cancel is not None:
        check_cancel()
    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise OSError("OpenCV produced an unreadable video file")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise OSError("OpenCV produced an unreadable video file")
        height, width = frame.shape[:2]
        if (width, height) != size:
            raise OSError(f"OpenCV exported {width}×{height} video instead of {size[0]}×{size[1]}")
        del frame

        # Count actual frames. grab() advances the decoder without copying
        # another image out, and the final grab detects surplus frames.
        for decoded in range(1, frame_count + 1):
            if check_cancel is not None:
                check_cancel()
            if not capture.grab():
                if decoded == frame_count:
                    return
                raise OSError(f"OpenCV exported {decoded} of {frame_count} frames")
        raise OSError(f"OpenCV exported more than {frame_count} frames")
    finally:
        capture.release()
