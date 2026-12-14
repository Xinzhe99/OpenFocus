"""Retain the CPU compiler and LLVM redistribution notices in frozen builds."""
from importlib.util import find_spec

from PyInstaller.utils.hooks import copy_metadata


def _notices(package):
    """Collect one compiler package's notices, skipping builds without it."""
    try:
        if find_spec(package) is None:
            return []
        return copy_metadata(package)
    except Exception:
        return []


datas = _notices('numba') + _notices('llvmlite')