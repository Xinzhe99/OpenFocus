"""Download and retain the versioned demo frames in the application profile."""
from contextlib import suppress
from filecmp import cmp
from hashlib import sha256
from http.client import HTTPException
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from utils.app_paths import user_data_dir
from utils.updater import DownloadCancelled, download_to_file

_VERSION = "v1"
_URL = f"https://openfocus.top/download/demo-stack/{_VERSION}.zip"
_ARCHIVE_BYTES = 13_542_999
_ARCHIVE_DIGEST = "sha256:87b37632f8636ec503d5b6e1b23baa42c00bdf6f12c65f2690ab4b5fea84ec30"
_FRAME_NAMES = tuple(f"_DSF{number:04d}.jpg" for number in range(663, 692))
_FRAME_BYTES = 13_540_077
# Hash each JPEG in order, prefixed with its unsigned big-endian 64-bit size.
_FRAMES_DIGEST = "6d52c19dbec32299faf901264d0df9beb7ab60814be061dd1f97d60057f32b04"
_CHUNK_SIZE = 256 * 1024


class DemoStackUnavailable(OSError):
    pass


def _check_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        raise DownloadCancelled("Demo stack load cancelled")


def _cache_matches(paths, should_cancel):
    digest = sha256()
    remaining = _FRAME_BYTES
    try:
        for path in paths:
            _check_cancel(should_cancel)
            with path.open("rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                if not 0 < size <= remaining:
                    return False
                remaining -= size
                digest.update(size.to_bytes(8, "big"))
                while size:
                    _check_cancel(should_cancel)
                    chunk = stream.read(min(size, _CHUNK_SIZE))
                    if not chunk:
                        return False
                    digest.update(chunk)
                    size -= len(chunk)
                if stream.read(1):
                    return False
    except OSError:
        return False
    return remaining == 0 and digest.hexdigest() == _FRAMES_DIGEST


def _extract_frames(archive_path, directory, should_cancel):
    with ZipFile(archive_path) as archive:
        members = archive.infolist()
        if (tuple(member.filename for member in members) != _FRAME_NAMES
                or sum(member.file_size for member in members) != _FRAME_BYTES
                or any(member.file_size <= 0 for member in members)):
            raise DemoStackUnavailable("The demo archive has an unexpected frame list or size")
        directory.mkdir()
        for name, member in zip(_FRAME_NAMES, members):
            with archive.open(member) as stream, (directory / name).open("xb") as output:
                while True:
                    _check_cancel(should_cancel)
                    chunk = stream.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    output.write(chunk)


def prepare_demo_stack(*, on_progress=None, should_cancel=None) -> tuple[str, ...]:
    """Return the whole stack in capture order, downloading only on a cache miss."""
    cache = user_data_dir() / "demo-stacks" / _VERSION
    paths = tuple(cache / name for name in _FRAME_NAMES)
    if _cache_matches(paths, should_cancel):
        return tuple(map(str, paths))
    try:
        _check_cancel(should_cancel)
        cache.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(cache.parent).free < _ARCHIVE_BYTES + _FRAME_BYTES:
            raise DemoStackUnavailable("There is insufficient space for the demo stack")
        with TemporaryDirectory(prefix=".download-", dir=cache.parent) as staging:
            archive_path = Path(staging) / "demo.zip"
            if on_progress is not None:
                on_progress(0, _ARCHIVE_BYTES)
            download_to_file(_URL, str(archive_path), on_progress=on_progress,
                             should_cancel=should_cancel, expected_size=_ARCHIVE_BYTES,
                             expected_digest=_ARCHIVE_DIGEST)
            frames = Path(staging) / "frames"
            _extract_frames(archive_path, frames, should_cancel)
            _check_cancel(should_cancel)
            try:
                frames.rename(cache)
            except OSError:
                if not cache.is_dir() or cache.is_symlink():
                    raise
                if not _cache_matches(paths, should_cancel):
                    # Existing projects keep their paths when a damaged cache is repaired.
                    for path in paths:
                        staged_frame = frames / path.name
                        with suppress(FileNotFoundError):
                            if not path.is_symlink() and cmp(staged_frame, path, shallow=False):
                                continue
                        os.replace(staged_frame, path)
    except DemoStackUnavailable:
        raise
    except (OSError, HTTPException, ValueError, RuntimeError, BadZipFile) as exc:
        raise DemoStackUnavailable(str(exc)) from exc
    return tuple(map(str, paths))
