"""Collect the lazily loaded TIFF and ICC codecs and their distribution license."""
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, copy_metadata


_ALLOWED_STEMS = frozenset({
    '_jpeg', '_jpeg8', '_spng', '_png', '_cms', '_imcd',
    '_shared', '_shared_cython', '_ccitt', '_deflate',
    '_jpeg2k', '_lzma', '_webp', '_zlib', '_zstd',
})


def _keep_binary(entry) -> bool:
    source, destination = entry
    name = Path(source).name
    if Path(destination).name != 'imagecodecs' or not name.startswith('_'):
        return True
    return name.split('.', 1)[0].lower() in _ALLOWED_STEMS


hiddenimports = ['imagecodecs._cms', 'imagecodecs._imcd',
                 'imagecodecs._shared', 'imagecodecs._shared_cython']
binaries = [entry for entry in collect_dynamic_libs('imagecodecs') if _keep_binary(entry)]
datas = copy_metadata('imagecodecs')
