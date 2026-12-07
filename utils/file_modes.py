"""Apply publication permissions to privately staged user files."""
import errno
import os
import stat
import tempfile
import uuid

_ACCESS_ACL = "system.posix_acl_access"
_NO_ACL = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}
if hasattr(errno, "ENODATA"):
    _NO_ACL.add(errno.ENODATA)


def _xattr_ignore_missing(fn, *args):
    try:
        return fn(*args)
    except OSError as exc:
        if exc.errno not in _NO_ACL:
            raise
        return None


def _apply_permissions(path, reference, mode):
    if hasattr(os, "getxattr"):
        acl = _xattr_ignore_missing(os.getxattr, reference, _ACCESS_ACL)
        if acl is not None:
            os.setxattr(path, _ACCESS_ACL, acl)
        else:
            _xattr_ignore_missing(os.removexattr, path, _ACCESS_ACL)
    os.chmod(path, mode & 0o777)


def apply_default_mode(path, destination):
    """Use the permissions the kernel gives a new file beside destination."""
    if os.name == "nt":
        return
    probe = os.path.join(os.path.dirname(os.path.abspath(destination)), f".openfocus-mode-{uuid.uuid4().hex}")
    fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        _apply_permissions(path, fd, os.fstat(fd).st_mode)
    finally:
        os.close(fd)
        os.unlink(probe)


def apply_destination_mode(path, destination):
    """Keep an overwritten file's permissions, or use ordinary creation."""
    if os.name == "nt":
        return
    try:
        mode = os.stat(destination).st_mode
    except FileNotFoundError:
        mode = 0
    if stat.S_ISREG(mode):
        _apply_permissions(path, destination, mode)
    else:
        apply_default_mode(path, destination)


def apply_default_directory_mode(path, *, limit=0o777):
    """Publish a private directory with ordinary sibling directory permissions."""
    if os.name == "nt":
        return
    probe = os.path.join(os.path.dirname(os.path.abspath(path)), f".openfocus-mode-{uuid.uuid4().hex}")
    os.mkdir(probe)
    try:
        os.chmod(path, os.stat(probe).st_mode & (limit | stat.S_ISGID))
    finally:
        os.rmdir(probe)


def atomic_temp_write(
    path, writer, *, prefix: str = ".openfocus-", suffix: str = ".tmp", mode: str | None = None,
    encoding: str | None = None, apply_mode: bool = True, should_cancel=None, cancel_error=InterruptedError,
):
    """Stage content in a sibling temp file, apply destination mode, and replace atomically."""
    dest = os.path.abspath(os.fspath(path))
    if should_cancel is not None and should_cancel():
        raise cancel_error()
    fd, temporary = tempfile.mkstemp(prefix=prefix, suffix=suffix, dir=os.path.dirname(dest) or ".")
    try:
        if mode is None:
            os.close(fd)
            result = writer(temporary)
        else:
            with os.fdopen(fd, mode, encoding=encoding) as stream:
                result = writer(stream, temporary)
        if result is False:
            return False
        if should_cancel is not None and should_cancel():
            raise cancel_error()
        if apply_mode:
            apply_destination_mode(temporary, dest)
        if should_cancel is not None and should_cancel():
            raise cancel_error()
        os.replace(temporary, dest)
        return result
    finally:
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
