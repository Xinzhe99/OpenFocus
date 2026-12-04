"""Smoke-test the pinned FFmpeg download on a native desktop release runner."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from utils.video_ffmpeg import find_ffmpeg_exe, install_ffmpeg


def main() -> None:
    scratch = Path('.tmp')
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='video-ffmpeg-', dir=scratch.resolve()) as temporary:
        root = Path(temporary)
        with patch.dict(os.environ, {'OPENFOCUS_DATA_DIR': str(root), 'PATH': '', 'IMAGEIO_FFMPEG_EXE': ''}):
            executable = install_ffmpeg()
            if find_ffmpeg_exe() != str(executable):
                raise RuntimeError('OpenFocus did not discover the verified FFmpeg executable.')
            for encoder, pixel_format, suffix in (
                ('libx264', 'yuv420p', 'mp4'),
                ('libx265', 'yuv420p10le', 'mp4'),
                ('libvpx-vp9', 'yuv420p', 'webm'),
                ('prores_ks', 'yuv422p10le', 'mov'),
            ):
                output = root / f'{encoder}.{suffix}'
                completed = subprocess.run([
                    str(executable), '-hide_banner', '-loglevel', 'error', '-nostdin',
                    '-f', 'lavfi', '-i', 'testsrc2=size=64x64:rate=2', '-frames:v', '2',
                    '-c:v', encoder, '-pix_fmt', pixel_format, '-threads', '2', str(output),
                ], stdin=subprocess.DEVNULL, capture_output=True, timeout=20, check=False)
                if completed.returncode or not output.is_file() or output.stat().st_size == 0:
                    raise RuntimeError(f'{encoder} failed: {completed.stderr.decode(errors="replace")}')
                print(f'Encoded {output.name} with {executable.name}.')


if __name__ == '__main__':
    main()
