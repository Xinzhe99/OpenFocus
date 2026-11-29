"""Files written through a temporary file get the mode a plain open() gives.

Exports, projects and templates are staged in a ``mkstemp`` file, which is
owner-only. Publishing that file must not leave the user's result unreadable
to the rest of the system; private files must keep the owner-only mode.
"""
import errno
import json
import os
import stat
import struct

import numpy as np
import pytest

pytest.importorskip("PyQt6")
cv2 = pytest.importorskip("cv2")

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


@pytest.fixture
def umask_022():
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


def _image():
    return np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)


@pytest.mark.parametrize("ext", [".png", ".jpg", ".tif"])
def test_published_export_is_readable_by_others(tmp_path, umask_022, ext):
    from utils.export_paths import publish_unique
    from utils.image_utils import imwrite_auto
    image = _image()
    first = publish_unique(str(tmp_path / f"result{ext}"),
                           lambda staging: imwrite_auto(staging, image))
    second = publish_unique(str(tmp_path / f"result{ext}"),
                            lambda staging: imwrite_auto(staging, image))
    assert os.path.basename(second) == f"result_2{ext}"
    assert _mode(first) == 0o644
    assert _mode(second) == 0o644


@pytest.mark.parametrize("ext", [".png", ".jpg", ".tif"])
def test_direct_image_write_uses_default_mode(tmp_path, umask_022, ext):
    from utils.image_utils import imwrite_auto
    path = tmp_path / f"direct{ext}"
    assert imwrite_auto(str(path), _image())
    assert _mode(path) == 0o644


def test_streamed_tiff_write_uses_default_mode(tmp_path, umask_022):
    from utils.image_utils import imwrite_auto
    path = tmp_path / "streamed.tif"
    assert imwrite_auto(str(path), _image(), stream_tiff=True)
    assert _mode(path) == 0o644


def test_overwritten_image_keeps_its_mode(tmp_path, umask_022):
    from utils.image_utils import imwrite_auto
    path = tmp_path / "shared.png"
    assert cv2.imwrite(str(path), _image())
    os.chmod(path, 0o640)
    assert imwrite_auto(str(path), _image())
    assert _mode(path) == 0o640


def test_default_mode_follows_the_current_umask(tmp_path, umask_022):
    from utils.image_utils import imwrite_auto
    path = tmp_path / "private.png"
    previous = os.umask(0o077)
    try:
        assert imwrite_auto(str(path), _image())
    finally:
        os.umask(previous)
    assert _mode(path) == 0o600


def _access_acl(uid):
    # Linux POSIX ACL xattr format. Keep a named reader and exclude everyone else.
    undefined = 0xffffffff
    entries = ((0x01, 7, undefined), (0x02, 5, uid), (0x04, 0, undefined),
               (0x10, 5, undefined), (0x20, 0, undefined))
    return struct.pack("<I", 2) + b"".join(struct.pack("<HHI", *entry) for entry in entries)


@pytest.fixture
def default_acl(tmp_path):
    if not hasattr(os, "setxattr"):
        pytest.skip("POSIX ACL xattrs unavailable")
    try:
        os.setxattr(tmp_path, "system.posix_acl_default", _access_acl(os.getuid() + 1))
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.ENOSYS, errno.EPERM):
            pytest.skip(f"Temporary filesystem does not support POSIX ACLs: {exc}")
        raise


@pytest.mark.parametrize(("ext", "stream"), [("png", False), ("tif", True)])
def test_image_exports_keep_posix_acls(tmp_path, umask_022, default_acl, ext, stream):
    from utils.export_paths import publish_unique
    from utils.image_utils import imwrite_auto

    reference = tmp_path / "reference"
    reference.touch()
    path = tmp_path / f"output.{ext}"
    acl = "system.posix_acl_access"
    assert _mode(reference) == 0o640

    def write(target):
        return imwrite_auto(target, _image(), stream_tiff=stream, raise_on_error=True)

    assert write(path)
    published = publish_unique(path, write)
    assert published == str(tmp_path / f"output_2.{ext}")
    for result in (path, published):
        assert _mode(result) == _mode(reference)
        assert os.getxattr(result, acl) == os.getxattr(reference, acl)

    os.setxattr(path, acl, _access_acl(os.getuid() + 2))
    path.chmod(0o640)
    previous_acl = os.getxattr(path, acl)
    assert write(path)
    assert _mode(path) == 0o640
    assert os.getxattr(path, acl) == previous_acl


def test_replaced_obj_texture_keeps_private_mode(tmp_path, umask_022):
    from utils.mesh_export import export_obj

    texture = tmp_path / "model_texture.png"
    texture.write_bytes(b"previous texture")
    texture.chmod(0o600)
    result = export_obj(tmp_path / "model.obj", np.zeros((2, 2), np.float32), _image(), overwrite=True)
    assert [_mode(path) for path in result["files"]] == [0o644, 0o644, 0o600, 0o644]
    np.testing.assert_array_equal(cv2.imread(str(texture)), _image())


def test_template_and_json_writes_keep_or_default_the_mode(tmp_path, umask_022):
    from utils.project_file import atomic_json_write
    fresh = tmp_path / "new.oftemplate"
    atomic_json_write(str(fresh), {"x": 1})
    assert _mode(fresh) == 0o644
    shared = tmp_path / "shared.oftemplate"
    shared.write_text("{}")
    os.chmod(shared, 0o664)
    atomic_json_write(str(shared), {"x": 2})
    assert _mode(shared) == 0o664
    assert json.loads(shared.read_text()) == {"x": 2}


def _project_window(tmp_path):
    from tests.test_project_file import _window
    paths = []
    for index in range(2):
        path = tmp_path / f"frame{index}.png"
        assert cv2.imwrite(str(path), np.full((8, 8, 3), 40 * index, np.uint8))
        paths.append(str(path))
    return _window(paths, str(tmp_path))


def test_saved_project_uses_default_mode_and_keeps_an_existing_mode(tmp_path, umask_022):
    from utils.project_file import save_project
    window = _project_window(tmp_path)
    path = str(tmp_path / "stack.ofproj")
    ok, error = save_project(window, path)
    assert ok, error
    assert _mode(path) == 0o644
    ok, error = save_project(window, path)
    assert ok, error
    assert _mode(path) == 0o644
    os.chmod(path, 0o660)
    ok, error = save_project(window, path)
    assert ok, error
    assert _mode(path) == 0o660


def _pathless_window(tmp_path, monkeypatch):
    from tests.test_project_file import _window
    from utils import frame_pixels
    monkeypatch.setattr(frame_pixels, "run_pixel_worker",
                        lambda parent, title, operation: operation())
    window = _window([], str(tmp_path))
    window.raw_images = [np.full((12, 18, 3), 93, np.uint8)]
    window.image_filenames = ["memory"]
    return window


def test_saved_project_sidecars_use_default_mode(tmp_path, monkeypatch, umask_022):
    from utils.project_file import save_project
    window = _pathless_window(tmp_path, monkeypatch)
    path = str(tmp_path / "memory.ofproj")
    ok, error = save_project(window, path)
    assert ok, error
    sidecars = [os.path.join(root, name)
                for root, _dirs, names in os.walk(path + ".sources") for name in names]
    assert sidecars
    assert _mode(path) == 0o644
    assert all(_mode(sidecar) == 0o644 for sidecar in sidecars)
    assert all(_mode(os.path.dirname(sidecar)) == 0o755 for sidecar in sidecars)
    assert _mode(path + ".sources") == 0o755


def test_new_project_sidecars_follow_default_acl(tmp_path, monkeypatch, umask_022, default_acl):
    from utils.project_file import save_project

    path = tmp_path / "memory.ofproj"
    ok, error = save_project(_pathless_window(tmp_path, monkeypatch), str(path))
    assert ok, error
    root = tmp_path / "memory.ofproj.sources"
    generation, = root.iterdir()
    sidecar, = generation.iterdir()
    assert _mode(path) == _mode(sidecar) == 0o640
    assert _mode(root) == _mode(generation) == 0o750
    acl = "system.posix_acl_access"
    assert os.getxattr(path, acl) == os.getxattr(sidecar, acl)
    assert os.getxattr(root, acl) == os.getxattr(generation, acl)


def test_overwritten_project_sidecars_keep_the_projects_acl(tmp_path, monkeypatch, umask_022, default_acl):
    from utils.project_file import save_project

    path = tmp_path / 'memory.ofproj'
    ok, error = save_project(_project_window(tmp_path), str(path))
    assert ok, error
    # Give the saved file a different named reader from the directory default.
    acl = 'system.posix_acl_access'
    os.setxattr(path, acl, _access_acl(os.getuid() + 2))
    path.chmod(0o640)
    access = os.getxattr(path, acl)

    ok, error = save_project(_pathless_window(tmp_path, monkeypatch), str(path))
    assert ok, error
    sidecar, = (tmp_path / 'memory.ofproj.sources').glob('generation-*/*.tif')
    assert os.getxattr(path, acl) == os.getxattr(sidecar, acl) == access


@pytest.mark.parametrize("existing_root_mode", [None, 0o750])
def test_restricted_project_sidecars_stay_private_on_save(tmp_path, monkeypatch, umask_022,
                                                        existing_root_mode):
    from utils.project_file import save_project

    path = tmp_path / "memory.ofproj"
    ok, error = save_project(_project_window(tmp_path), str(path))
    assert ok, error
    path.chmod(0o600)
    root = tmp_path / "memory.ofproj.sources"
    if existing_root_mode is not None:
        root.mkdir(mode=existing_root_mode)
    ok, error = save_project(_pathless_window(tmp_path, monkeypatch), str(path))
    assert ok, error
    generation, = root.iterdir()
    sidecar, = generation.iterdir()
    assert _mode(path) == _mode(sidecar) == 0o600
    assert _mode(root) == (existing_root_mode or 0o700)
    assert _mode(generation) == 0o700


def test_recovery_snapshot_and_sidecars_stay_private(tmp_path, monkeypatch, umask_022):
    from utils import recovery
    window = _pathless_window(tmp_path, monkeypatch)
    monkeypatch.setattr(recovery, "recovery_dir", lambda: str(tmp_path / "recovery"))
    assert recovery.write_snapshot(window)
    session = recovery.session_path()
    sidecars = [os.path.join(root, name)
                for root, _dirs, names in os.walk(session + ".sources") for name in names]
    assert sidecars
    assert _mode(session) == 0o600
    assert all(_mode(sidecar) == 0o600 for sidecar in sidecars)
    assert _mode(recovery.recovery_dir()) == 0o700
    assert _mode(session + ".sources") == 0o700
    assert all(_mode(os.path.dirname(sidecar)) == 0o700 for sidecar in sidecars)
    # Rewriting an existing snapshot keeps it private as well.
    assert recovery.write_snapshot(window)
    assert _mode(session) == 0o600


def test_account_session_file_stays_private(tmp_path, umask_022):
    from tests.test_account_client import session
    from utils import account_client
    store = account_client.TokenStore(tmp_path / "private" / "session")
    store.save(session())
    assert _mode(store.path) == 0o600
    assert _mode(store.path.parent) == 0o700


def test_aligned_frames_use_default_mode(tmp_path, umask_022):
    from core.registration import _save_registration
    out = tmp_path / "aligned"
    _save_registration([_image(), _image()], str(out), ["a.png", "b.tif"], None)
    assert sorted(os.listdir(out)) == ["a.png", "b.tif"]
    assert all(_mode(out / name) == 0o644 for name in ("a.png", "b.tif"))


def test_cli_text_reports_use_default_mode(tmp_path, umask_022):
    from core.cli import _replace_text_file
    path = tmp_path / "summary.json"
    _replace_text_file(str(path), "{}\n", ".openfocus_summary_")
    assert _mode(path) == 0o644


def test_html_animation_uses_default_mode(tmp_path, umask_022):
    from core.html_animation_export import HtmlAnimationOptions, export_html_animation
    path = tmp_path / "viewer.html"
    options = HtmlAnimationOptions(max_width=24, include_fused_frame=False)
    written = export_html_animation(str(path), [_image(), _image()], options=options)
    assert _mode(written) == 0o644


@pytest.mark.parametrize("output_format", ["gif", "mp4"])
def test_turntable_export_uses_default_mode(tmp_path, umask_022, output_format):
    from core.stereo_3d_export import TurntableOptions, export_turntable_video
    height = np.tile(np.linspace(0, 1, 24, dtype=np.float32), (16, 1))
    options = TurntableOptions(output_format=output_format, width=64, height=48,
                               frame_count=4, fps=10)
    written = export_turntable_video(str(tmp_path / f"turntable.{output_format}"), height,
                                     _image(), options=options)
    assert _mode(written) == 0o644


def test_feedback_package_stays_private(tmp_path, umask_022):
    from utils.logging_setup import export_feedback_package
    destination = tmp_path / "feedback.zip"
    path = export_feedback_package(destination, "note", include_all_logs=False)
    assert _mode(path) == 0o600
    path.chmod(0o644)
    assert _mode(export_feedback_package(destination, "new note", include_all_logs=False)) == 0o600


def test_animated_gif_uses_default_mode(tmp_path, umask_022):
    from core.workers import GifSaverWorker
    path = tmp_path / "stack.gif"
    outcomes = []
    worker = GifSaverWorker([_image(), _image()], str(path), 0.1, None, "raw")
    worker.finished_signal.connect(lambda *args: outcomes.append(args))
    worker.run()
    assert outcomes == [(True, str(path))]
    assert _mode(path) == 0o644
