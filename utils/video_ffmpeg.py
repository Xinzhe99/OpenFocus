"""Find and install the standalone FFmpeg executable used by video export."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable
import urllib.request
import zipfile

from utils.app_paths import user_data_dir
from utils.tls import open_url

_ENCODERS = frozenset({'libx264', 'libx265', 'libvpx-vp9', 'prores_ks'})
_WHEEL_VERSION = '0.8.2'
_CHUNK = 1024 * 1024


@dataclass(frozen=True)
class FFmpegWheel:
    platform_tag: str
    pypi_path: str
    wheel_hash: str
    download_size: int
    executable: str
    executable_hash: str

    @property
    def url(self) -> str:
        name = f'imageio_ffmpeg-{_WHEEL_VERSION}-py3-none-{self.platform_tag}.whl'
        return f'https://files.pythonhosted.org/packages/{self.pypi_path}/{name}'


_WHEELS = {
    ('win32', 'x86_64'): FFmpegWheel(
        'win_amd64', 'd9/07/73b19acba7237928a8199c5526d9370b842bf51db457c4cbe835d7d2b9cd',
        'c5d528e1daa9c17c71d7a600c31e1a0983ca739a20dd014159b2b7431b0b1ea7', 38893844,
        'ffmpeg-win-x86_64-v9.0.2.exe', '3256173f3f8bffd7df12227c68adf68025edb1832273a9530688a7bb1ed8edec'),
    ('darwin', 'arm64'): FFmpegWheel(
        'macosx_12_0_arm64', 'dc/4d/6dd3d55215c69761ffcdd5042ac761cc8b70f2777f363e0e7850336523d0',
        '113f7c0b6ea4bbc67005ddb0d8b63ed27a35b01c13c79ea9c459442f627aa4f3', 22625837,
        'ffmpeg-macos-aarch64-v9.0', '591260c945d0eef150e3bf82b0ef988bd36a9cecc18ff05d6679617159f0a95e'),
    ('darwin', 'x86_64'): FFmpegWheel(
        'macosx_10_13_x86_64', '9a/ba/3fec33193ac1ac28eb1a096d753955fa1db6cb09affc9eb935f3f6abbb2f',
        'f9cbd6416cf0238f0e94167d91b3326b22d4588eeae1fd788c2e7cac9fc0c7c5', 26974745,
        'ffmpeg-macos-x86_64-v9.0.2', 'a45b462cf91ed89148ae218c4577e30896485d7a6792c3673bcf5f823fa01b63'),
    ('linux', 'x86_64'): FFmpegWheel(
        'manylinux_2_28_x86_64', '5d/14/3b70aad546d18016d41ab45f41046ea0ab857a9b353fdf12f3f07a7a6f15',
        '4749aa8d7c46c0c194373e97d0dba0b8cee66cd1c4fcea84a91ac37d46f79dc1', 67998765,
        'ffmpeg-linux-x86_64-v9.0.2', '0d709a0bed1a43f24cd2c420878c63afea4580671b6949ad19ed124572f3bc3d'),
}


class FFmpegInstallCancelled(Exception):
    """The user cancelled the operation before publication."""


def available_wheel() -> FFmpegWheel | None:
    machine = {'amd64': 'x86_64', 'aarch64': 'arm64'}.get(platform.machine().lower(), platform.machine().lower())
    return _WHEELS.get((sys.platform, machine))


def _storage() -> Path:
    return user_data_dir().absolute() / 'ffmpeg'


def _is_executable(path: Path) -> bool:
    return path.is_absolute() and path.is_file() and os.access(path, os.X_OK)


def find_ffmpeg_exe() -> str | None:
    """Resolve a configured, managed, imageio or system executable."""
    storage = _storage()
    try:
        configured = Path((storage / 'executable.txt').read_text(encoding='utf-8'))
        if _is_executable(configured):
            return str(configured)
    except (OSError, ValueError):
        pass
    wheel = available_wheel()
    if wheel and _is_executable(storage / wheel.executable):
        return str(storage / wheel.executable)
    if (override := os.environ.get('IMAGEIO_FFMPEG_EXE')) and (executable := shutil.which(override)):
        return os.path.abspath(executable)
    try:
        import imageio_ffmpeg
        if executable := shutil.which(imageio_ffmpeg.get_ffmpeg_exe()):
            return os.path.abspath(executable)
    except (ImportError, OSError, RuntimeError):
        pass
    return shutil.which('ffmpeg')


def ffmpeg_subprocess_env() -> dict[str, str] | None:
    """Keep PyInstaller's Linux libraries out of external FFmpeg processes."""
    if sys.platform != 'linux' or not getattr(sys, 'frozen', False):
        return None
    env = os.environ.copy()
    if 'LD_LIBRARY_PATH_ORIG' in env:
        env['LD_LIBRARY_PATH'] = env['LD_LIBRARY_PATH_ORIG']
    else:
        env.pop('LD_LIBRARY_PATH', None)
    return env


def _check_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise FFmpegInstallCancelled


def _validate_encoders(path: Path, cancelled: Callable[[], bool], *, require_all: bool) -> None:
    _check_cancelled(cancelled)
    if not _is_executable(path):
        raise ValueError('Select an executable FFmpeg file.')
    result = subprocess.run(
        [str(path), '-nostdin', '-hide_banner', '-encoders'],
        stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=8,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), env=ffmpeg_subprocess_env(),
    )
    _check_cancelled(cancelled)
    encoders = set(re.findall(rb'^ V\S{5}\s+(\S+)', result.stdout, re.MULTILINE))
    supported = {enc for enc in _ENCODERS if enc.encode('ascii') in encoders}
    if not supported or (require_all and supported != _ENCODERS):
        raise ValueError(f'FFmpeg is missing video encoders: {", ".join(sorted(_ENCODERS - supported))}.')


def configure_ffmpeg(path: str, cancelled: Callable[[], bool] = lambda: False) -> Path:
    """Validate and remember an executable selected by the user."""
    executable = Path(path).expanduser().absolute()
    _validate_encoders(executable, cancelled, require_all=False)
    storage = _storage()
    storage.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.config-', dir=storage) as staging:
        config = Path(staging) / 'executable.txt'
        config.write_text(str(executable), encoding='utf-8')
        _check_cancelled(cancelled)
        config.replace(storage / config.name)
    return executable


def install_ffmpeg(*, cancelled: Callable[[], bool] = lambda: False,
                   progress: Callable[[int], None] = lambda _percent: None) -> Path:
    """Download a pinned wheel, validate its executable and publish it atomically."""
    if (wheel := available_wheel()) is None:
        raise ValueError('FFmpeg download is unavailable for this platform.')
    storage = _storage()
    storage.mkdir(parents=True, exist_ok=True)
    _check_cancelled(cancelled)
    with tempfile.TemporaryDirectory(prefix='.install-', dir=storage) as directory:
        staging = Path(directory)
        archive, digest, total, last_percent = staging / 'ffmpeg.whl', hashlib.sha256(), 0, 0
        deadline = time.monotonic() + 300
        with open_url(urllib.request.urlopen, urllib.request.Request(wheel.url), timeout=8) as resp, archive.open('wb') as out:
            while block := resp.read1(_CHUNK):
                _check_cancelled(cancelled)
                if time.monotonic() > deadline:
                    raise TimeoutError('FFmpeg download timed out.')
                total += len(block)
                if total > wheel.download_size:
                    raise ValueError('FFmpeg wheel exceeded its published size.')
                out.write(block)
                digest.update(block)
                if (percent := total * 100 // wheel.download_size) > last_percent:
                    progress(percent)
                    last_percent = percent
        _check_cancelled(cancelled)
        if total != wheel.download_size or digest.hexdigest() != wheel.wheel_hash:
            raise ValueError('FFmpeg wheel did not match its published checksum.')
        executable, digest = staging / wheel.executable, hashlib.sha256()
        with zipfile.ZipFile(archive) as whl, whl.open(f'imageio_ffmpeg/binaries/{wheel.executable}') as src, executable.open('wb') as out:
            while block := src.read(_CHUNK):
                _check_cancelled(cancelled)
                out.write(block)
                digest.update(block)
        if digest.hexdigest() != wheel.executable_hash:
            raise ValueError('FFmpeg executable did not match its published checksum.')
        executable.chmod(0o700)
        _validate_encoders(executable, cancelled, require_all=True)
        target = storage / wheel.executable
        executable.replace(target)
        (storage / 'executable.txt').unlink(missing_ok=True)
    return target
