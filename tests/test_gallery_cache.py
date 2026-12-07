"""Unit tests for core.gallery_cache (QStandardPaths, 100 MB disk LRU, static blur cache)."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from core import gallery_cache
from core.gallery_cache import (
    DEFAULT_CACHE_MAX_BYTES,
    GALLERY_CACHE_DIR_KEY,
    GALLERY_DOWNLOAD_DIR_KEY,
    GalleryDiskCache,
    StaticBlurCache,
    default_gallery_cache_dir,
    default_gallery_download_dir,
    resolve_gallery_cache_dir,
    resolve_gallery_download_dir,
    set_gallery_cache_dir,
    set_gallery_download_dir,
)


def test_default_dirs_and_qstandardpaths_fallback(monkeypatch, tmp_path):
    cache_dir, download_dir = default_gallery_cache_dir(), default_gallery_download_dir()
    assert isinstance(cache_dir, Path) and isinstance(download_dir, Path)
    assert not gallery_cache._is_within_install_dir(cache_dir)
    assert not gallery_cache._is_within_install_dir(download_dir)
    assert cache_dir != download_dir

    install_root = Path(gallery_cache.__file__).resolve().parent.parent
    for loc in (lambda _n: None, lambda _n: install_root / "sub"):
        monkeypatch.setattr(gallery_cache, "_qt_standard_location", loc)
        assert not gallery_cache._is_within_install_dir(default_gallery_cache_dir())
        assert not gallery_cache._is_within_install_dir(default_gallery_download_dir())

    user_cache, user_pics = tmp_path / "qt_cache", tmp_path / "qt_pictures"
    monkeypatch.setattr(
        gallery_cache, "_qt_standard_location",
        lambda name: user_cache if name == "CacheLocation" else user_pics if name == "PicturesLocation" else None,
    )
    assert default_gallery_cache_dir() == user_cache / "OpenFocus" / "gallery_cache"
    assert default_gallery_download_dir() == user_pics / "OpenFocus Gallery"


def test_settings_overrides_and_install_dir_rejection(monkeypatch, tmp_path):
    from PyQt6.QtCore import QSettings

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    custom_cache, custom_dl = tmp_path / "my_cache", tmp_path / "my_downloads"
    set_gallery_cache_dir(custom_cache, settings=settings)
    set_gallery_download_dir(custom_dl, settings=settings)
    assert settings.value(GALLERY_CACHE_DIR_KEY) == str(custom_cache)
    assert settings.value(GALLERY_DOWNLOAD_DIR_KEY) == str(custom_dl)
    assert resolve_gallery_cache_dir(settings=settings, create=True) == custom_cache
    assert resolve_gallery_download_dir(settings=settings, create=True) == custom_dl
    assert custom_cache.is_dir() and custom_dl.is_dir()
    set_gallery_cache_dir(None, settings=settings)
    assert resolve_gallery_cache_dir(settings=settings, create=False) == default_gallery_cache_dir()

    install, home = tmp_path.resolve() / "install", tmp_path.resolve() / "profile"
    monkeypatch.setattr(gallery_cache, "_install_root_paths", lambda: (install,))
    monkeypatch.setattr(gallery_cache, "_qt_standard_location", lambda _n: install)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("LOCALAPPDATA", str(install))
    monkeypatch.setenv("XDG_CACHE_HOME", str(install))
    unsafe = install / "gallery"
    bad_settings = {GALLERY_CACHE_DIR_KEY: str(unsafe), GALLERY_DOWNLOAD_DIR_KEY: str(unsafe)}
    assert resolve_gallery_cache_dir(bad_settings).is_relative_to(home)
    assert resolve_gallery_download_dir(bad_settings).is_relative_to(home)
    with pytest.raises(PermissionError):
        GalleryDiskCache(cache_dir=unsafe)
    assert not install.exists()
    monkeypatch.setattr(Path, "home", lambda: install)
    for fn in (resolve_gallery_cache_dir, resolve_gallery_download_dir):
        with pytest.raises(PermissionError):
            fn(bad_settings)
    assert not install.exists()


def test_gallery_directory_symlink_to_install_is_rejected(monkeypatch, tmp_path):
    install = tmp_path.resolve() / "install"
    install.mkdir()
    link = tmp_path / "redirect"
    if sys.platform == "win32":
        if subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(install)],
                          capture_output=True, check=False).returncode:
            pytest.skip("Could not create a directory junction on this test volume")
    else:
        link.symlink_to(install, target_is_directory=True)
    monkeypatch.setattr(gallery_cache, "_install_root_paths", lambda: (install,))
    monkeypatch.setattr(gallery_cache, "_qt_standard_location", lambda _n: tmp_path / "safe")
    unsafe = link / "gallery"
    settings = {GALLERY_CACHE_DIR_KEY: str(unsafe), GALLERY_DOWNLOAD_DIR_KEY: str(unsafe)}
    assert resolve_gallery_cache_dir(settings) == default_gallery_cache_dir()
    assert resolve_gallery_download_dir(settings) == default_gallery_download_dir()
    with pytest.raises(PermissionError):
        GalleryDiskCache(cache_dir=unsafe)
    assert not (install / "gallery").exists()


def test_disk_cache_lru_clear_delete_and_replace_safety(tmp_path, monkeypatch):
    default_cache = GalleryDiskCache(cache_dir=tmp_path / "default")
    assert default_cache.max_bytes == DEFAULT_CACHE_MAX_BYTES == 100 * 1024 * 1024

    cache = GalleryDiskCache(cache_dir=tmp_path / "lru", max_bytes=3000)
    for key, byte in (("work:a", b"A"), ("work:b", b"B"), ("work:c", b"C")):
        cache.put(key, byte * 1000)
    assert cache.usage_bytes() == 3000
    assert cache.get("work:a") == b"A" * 1000
    cache.put("work:d", b"D" * 1000)
    assert cache.usage_bytes() <= 3000 and not cache.contains("work:b")
    assert all(cache.contains(k) for k in ("work:a", "work:c", "work:d"))
    assert cache.get("work:d") == b"D" * 1000

    ops = GalleryDiskCache(cache_dir=tmp_path / "ops", max_bytes=2048)
    ops.put("https://cdn.openfocus.top/works/1/thumb.webp?v=1", b"x" * 600)
    ops.put("../../escape/attempt", b"y" * 400)
    assert ops.usage_bytes() == 1000
    assert all(p.parent == ops.cache_dir for p in ops.cache_dir.iterdir())
    assert ops.put("huge", b"z" * 4096) is None and not ops.contains("huge") and ops.usage_bytes() == 1000
    assert ops.delete("../../escape/attempt") is True and ops.delete("../../escape/attempt") is False
    assert ops.usage_bytes() == 600
    assert ops.clear() == (1, 600) and ops.usage_bytes() == 0
    assert not list(ops.cache_dir.glob("*.tmp"))

    safe_dir = tmp_path / "preserve"
    safe_dir.mkdir()
    unrelated = [safe_dir / "archive.bin", safe_dir / ("a" * 64 + ".bin"),
                 safe_dir / "openfocus-gallery-invalid.bin"]
    for path in unrelated:
        path.write_bytes(b"unrelated")
    small = GalleryDiskCache(cache_dir=safe_dir, max_bytes=4)
    small.put("old", b"old")
    small.put("new", b"new")
    assert small.get("old") is None and small.usage_bytes() == 3 and small.clear() == (1, 3)
    assert [path.read_bytes() for path in unrelated] == [b"unrelated"] * len(unrelated)

    rep_cache = GalleryDiskCache(cache_dir=tmp_path / "rep")
    rep_cache.put("work", b"old")
    monkeypatch.setattr(gallery_cache.os, "replace",
                        lambda _s, _t: (_ for _ in ()).throw(OSError("replace failed")))
    with pytest.raises(OSError, match="replace failed"):
        rep_cache.put("work", b"new")
    assert rep_cache.get("work") == b"old" and not list((tmp_path / "rep").glob("*.tmp"))


def test_disk_cache_lazy_mkdir_peek_and_in_memory_index(tmp_path, monkeypatch):
    cache_dir = tmp_path / "lazy_cache"
    cache = GalleryDiskCache(cache_dir=cache_dir, max_bytes=2000)
    assert not cache_dir.exists() and cache.peek_path("missing") is None and not cache_dir.exists()
    p1, p2 = cache.put("k1", b"1" * 900), cache.put("k2", b"2" * 900)
    assert cache_dir.is_dir() and p1 is not None and p2 is not None

    utime_calls = []
    orig_utime = gallery_cache.os.utime
    monkeypatch.setattr(gallery_cache.os, "utime",
                        lambda path, *a, **kw: utime_calls.append(Path(path).name) or orig_utime(path, *a, **kw))
    assert cache.peek_path("k1") == p1 and utime_calls == []
    assert cache.get_path("k1") == p1 and utime_calls == [p1.name]

    monkeypatch.setattr(gallery_cache.os, "scandir",
                        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("os.scandir ran on put()")))
    cache.put("k3", b"3" * 900)
    assert cache.usage_bytes() <= 2000
    assert cache.contains("k1") and not cache.contains("k2") and cache.contains("k3")


def test_static_blur_cache_reuse_lru_and_invalidate():
    cache = StaticBlurCache(max_entries=8)
    portrait = np.zeros((400, 200, 3), dtype=np.uint8)
    portrait[:200, :, 2] = 220
    portrait[200:, :, 0] = 200
    calls = []

    def counting_blur(img, w, h):
        calls.append((w, h))
        return gallery_cache.compute_static_blur_backdrop(img, w, h)

    first = cache.get_or_compute("work-1", portrait, 320, 180, compute_fn=counting_blur)
    second = cache.get_or_compute("work-1", portrait, 320, 180, compute_fn=counting_blur)
    assert len(calls) == 1 and first is second and first.shape == (180, 320, 3) and first.dtype == np.uint8
    assert cache.hits == 1 and cache.misses == 1
    resized = cache.get_or_compute("work-1", portrait, 160, 90, compute_fn=counting_blur)
    assert len(calls) == 2 and resized.shape == (90, 160, 3) and len(cache) == 2

    lru = StaticBlurCache(max_entries=2)
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    lru.get_or_compute("w1", img, 80, 60)
    lru.get_or_compute("w2", img, 80, 60)
    assert lru.get("w1", 80, 60) is not None
    lru.get_or_compute("w3", img, 80, 60)
    assert len(lru) == 2 and lru.contains("w1", 80, 60) and not lru.contains("w2", 80, 60) and lru.contains("w3", 80, 60)
    assert lru.invalidate("w1") == 1 and not lru.contains("w1", 80, 60)
    assert lru.clear() == 1 and len(lru) == 0
