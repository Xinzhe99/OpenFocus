"""No-replace publishing: ctypes errno mapping and the link-less volume fallback."""
import ctypes
import errno
import os
import sys

import pytest

from utils import export_paths


def _write(staging):
    with open(staging, 'wb') as handle:
        handle.write(b'published')
    return None


def _fail_link(source, destination):
    raise OSError(errno.EPERM, 'Filesystem has no hardlinks')


def _force_rename_path(monkeypatch):
    """Send publish_noreplace through the no-replace rename path on any host."""
    monkeypatch.setattr(os, 'name', 'posix')
    monkeypatch.setattr(os, 'link', _fail_link)


class _FakeLibc:
    def __init__(self, result):
        self.renameat2 = lambda *args: result


def _fake_ctypes(monkeypatch, code):
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.setattr(ctypes, 'CDLL', lambda *args, **kwargs: _FakeLibc(-1))
    monkeypatch.setattr(ctypes, 'get_errno', lambda: code)


def test_rename_noreplace_reports_eexist_as_file_exists(monkeypatch, tmp_path):
    _fake_ctypes(monkeypatch, errno.EEXIST)
    destination = str(tmp_path / 'stack.png')
    with pytest.raises(FileExistsError) as raised:
        export_paths._rename_noreplace(str(tmp_path / 'stage.png'), destination)
    assert raised.value.errno == errno.EEXIST
    assert raised.value.filename == destination


@pytest.mark.parametrize('code', [errno.ENOTSUP, errno.EINVAL, errno.ENOSYS])
def test_rename_noreplace_reports_other_codes_as_os_error(monkeypatch, tmp_path, code):
    _fake_ctypes(monkeypatch, code)
    destination = str(tmp_path / 'stack.png')
    with pytest.raises(OSError) as raised:
        export_paths._rename_noreplace(str(tmp_path / 'stage.png'), destination)
    assert raised.value.errno == code
    assert raised.value.filename == destination
    assert not isinstance(raised.value, FileExistsError)


def test_publish_unique_advances_when_noreplace_rename_reports_eexist(monkeypatch, tmp_path):
    _force_rename_path(monkeypatch)

    def rename(source, destination):
        if os.path.lexists(destination):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), destination)
        os.rename(source, destination)

    monkeypatch.setattr(export_paths, '_rename_noreplace', rename)
    destination = tmp_path / 'stack.png'
    destination.write_bytes(b'original')
    published = export_paths.publish_unique(str(destination), _write, preserve_writer_permissions=True)
    assert published == str(tmp_path / 'stack_2.png')
    assert destination.read_bytes() == b'original'
    assert (tmp_path / 'stack_2.png').read_bytes() == b'published'
    assert not list(tmp_path.glob('.openfocus-staging-*'))


@pytest.mark.parametrize('code', [errno.ENOTSUP, errno.EINVAL])
def test_publish_unique_fallback_keeps_existing_destination(monkeypatch, tmp_path, code):
    _force_rename_path(monkeypatch)

    def rename(source, destination):
        raise OSError(code, os.strerror(code), destination)

    monkeypatch.setattr(export_paths, '_rename_noreplace', rename)
    destination = tmp_path / 'stack.png'
    destination.write_bytes(b'original')
    published = export_paths.publish_unique(str(destination), _write, preserve_writer_permissions=True)
    assert published == str(tmp_path / 'stack_2.png')
    assert destination.read_bytes() == b'original'
    assert (tmp_path / 'stack_2.png').read_bytes() == b'published'
    assert not list(tmp_path.glob('.openfocus-staging-*'))


@pytest.mark.parametrize('code', [errno.ENOTSUP, errno.EINVAL])
def test_publish_unique_fallback_publishes_when_destination_free(monkeypatch, tmp_path, code):
    _force_rename_path(monkeypatch)

    def rename(source, destination):
        raise OSError(code, os.strerror(code), destination)

    monkeypatch.setattr(export_paths, '_rename_noreplace', rename)
    destination = tmp_path / 'stack.png'
    published = export_paths.publish_unique(str(destination), _write, preserve_writer_permissions=True)
    assert published == str(destination)
    assert destination.read_bytes() == b'published'
    assert not list(tmp_path.glob('.openfocus-staging-*'))