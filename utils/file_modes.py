"""Apply publication permissions to privately staged user files."""
import errno
import os
import stat
import uuid


_ACCESS_ACL = "system.posix_acl_access"
_NO_ACL = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}
if hasattr(errno, "ENODATA"):
    _NO_ACL.add(errno.ENODATA)


def _apply_permissions(path, reference, mode, *, limit=0o777):
    # chmod restores the effective mask on an inherited ACL. Copy the ACL
    # itself where available, since overwrite targets can have different entries.
    if hasattr(os, "getxattr"):
        try:
            acl = os.getxattr(reference, _ACCESS_ACL)
        except OSError as exc:
            if exc.errno not in _NO_ACL:
                raise
            acl = None
        if acl is not None:
            os.setxattr(path, _ACCESS_ACL, acl)
        else:
            try:
                os.removexattr(path, _ACCESS_ACL)
            except OSError as exc:
                if exc.errno not in _NO_ACL:
                    raise
    os.chmod(path, mode & limit)


def apply_default_mode(path, destination, *, limit=0o777):
    """Use the permissions the kernel gives a new file beside destination."""
    if os.name == "nt":
        return
    directory = os.path.dirname(os.path.abspath(destination))
    probe = os.path.join(directory, f".openfocus-mode-{uuid.uuid4().hex}")
    # Keep the probe empty. The staged data is private until publication.
    fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        _apply_permissions(path, fd, os.fstat(fd).st_mode, limit=limit)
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
    parent = os.path.dirname(os.path.abspath(path))
    probe = os.path.join(parent, f".openfocus-mode-{uuid.uuid4().hex}")
    os.mkdir(probe)
    try:
        # Both directories inherit the same ACL. Restore its effective mask.
        os.chmod(path, os.stat(probe).st_mode & (limit | stat.S_ISGID))
    finally:
        os.rmdir(probe)
