"""Identity comparisons for user-selected filesystem paths."""
import os


def path_key(path):
    """Canonical comparison key for a path (absolute, resolved, case-normalized)."""
    return os.path.normcase(os.path.realpath(os.path.abspath(path))) if path else ""


def file_identity(path):
    """(device, inode) of an existing file, or None when unavailable or inode is 0."""
    if not path:
        return None
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_dev, info.st_ino) if info.st_ino else None


def same_path(first, second):
    """True when both names reach the same file, whether or not it exists."""
    if not first or not second:
        return False
    if path_key(first) == path_key(second):
        return True
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


class PathIdentitySet:
    """Index canonical paths and existing file identities for membership checks."""

    def __init__(self, paths=()):
        self._keys = set()
        self._files = set()
        for path in paths:
            self.add(path)

    def add(self, path):
        if path:
            self._keys.add(path_key(path))
            if (identity := file_identity(path)) is not None:
                self._files.add(identity)

    def __contains__(self, path):
        return bool(path and self._keys and (
            path_key(path) in self._keys or (self._files and file_identity(path) in self._files)))
