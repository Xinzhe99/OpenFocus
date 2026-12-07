"""GPU preview isolation from the stable release and updater."""
import json
import os
import sys
from types import ModuleType, SimpleNamespace
import zipfile

import pytest

from controllers import update_manager as um
from tests._support import write_tree
from tools import gpu_variants as gpu
from utils import self_update, updater


def test_preview_assets_never_satisfy_and_size_limit():
    for item in gpu.variants(gpu.load_manifest()):
        if item["channel"] != "gpu-preview":
            continue
        release = {
            "tag": "v1.75.3",
            "assets": {"windows-zip": {"name": gpu.asset_name(item, "1.75.3"), "size": 1, "digest": "sha256:" + "a" * 64}},
        }
        assert updater._mirror_asset(release, "windows-zip") is None
    stable = {
        "tag": "v1.75.3",
        "assets": {"windows-zip": {"name": "OpenFocus-v1.75.3-windows-x64.zip", "size": 1, "digest": "sha256:" + "a" * 64}},
    }
    assert updater._mirror_asset(stable, "windows-zip") is not None
    assert gpu.asset_size_error(99, 100) == ""
    assert "100-byte" in gpu.asset_size_error(100, 100)
    assert "100-byte" in gpu.asset_size_error(101, 100)


@pytest.fixture
def manager(qapp, monkeypatch):
    from utils import settings_store

    class _Settings:
        def value(self, key, default=None):
            return default

        def setValue(self, key, value):
            pass

        def sync(self):
            pass

    monkeypatch.setattr(settings_store, "get_settings", lambda: _Settings())
    host = SimpleNamespace(_shutting_down=False, prepare_for_update_restart=lambda: True)
    result = um.UpdateManager(host)
    yield result
    result._idle_timer.stop()
    result.deleteLater()
    qapp.processEvents()


def _frozen_app(tmp_path, monkeypatch):
    monkeypatch.setattr(self_update, "is_frozen", lambda: True)
    monkeypatch.setattr(self_update, "app_install_dir", lambda: str(tmp_path))
    monkeypatch.setattr(sys, "platform", "win32")


@pytest.mark.parametrize("payload", ['{"variant": "rocm"}', "{not json", "x" * 5000])
def test_any_existing_gpu_marker_disables_stable_self_update(manager, tmp_path, monkeypatch, payload):
    from locales import trans
    from utils import updater as updater_module

    _frozen_app(tmp_path, monkeypatch)
    (tmp_path / self_update.GPU_VARIANT_MARKER).write_text(payload, encoding="utf-8")
    assert manager.can_self_update() is False
    assert manager.download("v999", "https://invalid.test/a.zip") is False

    calls, errors = [], []
    monkeypatch.setattr(updater_module, "check_async", lambda *a, **kw: calls.append(a))
    manager.error.connect(lambda _title, message: errors.append(message))
    manager.check(quiet=False)
    assert calls == [] and errors and errors[-1] == trans.t("msg_update_gpu_preview_manual")


def test_marker_presence_and_startup_update_rules(manager, tmp_path, monkeypatch):
    _frozen_app(tmp_path, monkeypatch)
    assert manager.can_self_update() is True

    marker = str(tmp_path / self_update.GPU_VARIANT_MARKER)
    original_lstat = os.lstat

    def inaccessible(path, *args, **kwargs):
        if os.fspath(path) == marker:
            raise PermissionError("marker cannot be inspected")
        return original_lstat(path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(self_update.os, "lstat", inaccessible)
        assert manager.can_self_update() is False

    (tmp_path / self_update.GPU_VARIANT_MARKER).write_text('{"variant": "rocm"}', encoding="utf-8")
    with monkeypatch.context() as guard:
        guard.setattr(self_update, "is_frozen", lambda: False)
        guard.setattr(self_update, "app_install_dir", lambda: str(tmp_path))
        assert self_update.gpu_variant() == {}

    monkeypatch.setattr(self_update, "gpu_variant", lambda: {"variant": "rocm"})
    calls = []
    monkeypatch.setattr(manager, "check", lambda **kwargs: calls.append(kwargs))
    manager.start_idle()
    assert calls == []


def _write(path, payload=b"payload"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _bundle_with_runtimes(tmp_path, monkeypatch):
    item = gpu.variant_by_name(gpu.load_manifest(), "rocm")
    site, bundle = tmp_path / "site", tmp_path / "bundle"
    _write(bundle / "OpenFocus.exe", b"MZ")
    write_tree(bundle, {
        "OpenFocus.gpu-variant": json.dumps({
            "variant": "rocm", "torch": item["torch"], "device_api": item["device_api"],
            "status": item["status"], "channel": item["channel"],
        }),
    })

    for name in ("torch", "_rocm_sdk_core", "_rocm_sdk_libraries_custom", "rocm_sdk", "rocm_sdk_devel"):
        init = site / name / "__init__.py"
        _write(init, b"")
        module = ModuleType(name)
        module.__file__ = str(init)
        monkeypatch.setitem(sys.modules, name, module)
    devel_module = ModuleType("rocm_sdk._devel")
    devel_module.get_devel_root = lambda: site / "_rocm_sdk_devel"
    monkeypatch.setitem(sys.modules, "rocm_sdk._devel", devel_module)

    files = {
        "torch": {"lib/torch.dll": b"torch", "lib/torch_cpu.dll": b"cpu!!", "lib/c10.dll": b"c10!!", "lib/c10_hip.dll": b"hip!!"},
        "_rocm_sdk_core": {"bin/amdhip64_7.dll": b"hip-runtime", "bin/amd_comgr0702.dll": b"comgr"},
        "_rocm_sdk_libraries_custom": {"bin/hipblas.dll": b"hipblas", "bin/miopen.dll": b"miopen"},
        "rocm_sdk_devel": {"__init__.py": b"from ._dist_info import __version__\n", "_dist_info.py": b"__version__ = '7.2.1'\n"},
        "_rocm_sdk_devel": {
            "__init__.py": b"",
            "include/hip/hip_runtime.h": b"hip header",
            "include/hip/amd_detail/amd_hip_runtime.h": b"nested header",
            "lib/llvm/amdgcn/bitcode/ocml.bc": b"device bitcode",
            "lib/llvm/lib/clang/22/include/__clang_hip_runtime_wrapper.h": b"wrapper",
        },
    }
    for package, entries in files.items():
        for relative, payload in entries.items():
            _write(site / package / relative, payload)
            _write(bundle / "_internal" / package / relative, payload)
    _write(bundle / "_internal" / "rocm_sdk" / "__init__.py")
    return bundle


@pytest.mark.parametrize("relative", [
    "rocm_sdk_devel/__init__.py",
    "rocm_sdk_devel/_dist_info.py",
    "_rocm_sdk_devel/__init__.py",
])
def test_verify_bundle_requires_amd_discovery_files(tmp_path, monkeypatch, capsys, relative):
    bundle = _bundle_with_runtimes(tmp_path, monkeypatch)
    (bundle / "_internal" / relative).unlink()
    with pytest.raises(gpu.VariantError):
        gpu.verify_bundle("rocm", str(bundle))
    assert relative.replace("/", os.sep) in capsys.readouterr().err


@pytest.mark.parametrize("relative,change", [
    ("include/hip/amd_detail/amd_hip_runtime.h", "missing"),
    ("lib/llvm/amdgcn/bitcode/ocml.bc", "size"),
    ("lib/llvm/lib/clang/22/include/__clang_hip_runtime_wrapper.h", "content"),
])
def test_verify_bundle_rejects_missing_or_modified_jit_resources(tmp_path, monkeypatch, capsys, relative, change):
    bundle = _bundle_with_runtimes(tmp_path, monkeypatch)
    target = bundle / "_internal" / "_rocm_sdk_devel" / relative
    if change == "missing":
        target.unlink()
    elif change == "size":
        target.write_bytes(b"short")
    else:
        target.write_bytes(b"x" * target.stat().st_size)
    with pytest.raises(gpu.VariantError):
        gpu.verify_bundle("rocm", str(bundle))
    assert relative.split("/")[-1] in capsys.readouterr().err


def test_verify_bundle_rejects_archive_incomplete_source_missing_dll_and_wrong_marker(tmp_path, monkeypatch, capsys):
    bundle = _bundle_with_runtimes(tmp_path / "a", monkeypatch)
    _write(bundle / "_internal/rocm_sdk_devel/_devel.tar")
    with pytest.raises(gpu.VariantError):
        gpu.verify_bundle("rocm", str(bundle))
    assert "unexpected bundled ROCm development archive" in capsys.readouterr().err

    bundle = _bundle_with_runtimes(tmp_path / "b", monkeypatch)
    (tmp_path / "b" / "site" / "_rocm_sdk_devel" / "include/hip/hip_runtime.h").unlink()
    with pytest.raises(gpu.VariantError):
        gpu.verify_bundle("rocm", str(bundle))
    assert "missing source include/hip/hip_runtime.h" in capsys.readouterr().err

    bundle = _bundle_with_runtimes(tmp_path / "c", monkeypatch)
    (bundle / "_internal" / "_rocm_sdk_libraries_custom" / "bin" / "hipblas.dll").unlink()
    with pytest.raises(gpu.VariantError):
        gpu.verify_bundle("rocm", str(bundle))
    assert "missing bin/hipblas.dll" in capsys.readouterr().err

    bundle = _bundle_with_runtimes(tmp_path / "d", monkeypatch)
    (bundle / "OpenFocus.gpu-variant").write_text('{"variant": "xpu"}', encoding="utf-8")
    with pytest.raises(gpu.VariantError):
        gpu.verify_bundle("rocm", str(bundle))
    assert "bundle marker is 'xpu', expected 'rocm'" in capsys.readouterr().err


def test_package_requires_matching_marker_and_manifest_validates(tmp_path):
    bundle = tmp_path / "bundle"
    _write(bundle / "OpenFocus.exe", b"MZ")
    out = tmp_path / "out"
    with pytest.raises(gpu.VariantError, match="gpu-variant"):
        gpu.package("xpu", str(bundle), str(out))
    assert not list(out.glob("*.zip"))

    (bundle / "OpenFocus.gpu-variant").write_text('{"variant": "rocm"}', encoding="utf-8")
    with pytest.raises(gpu.VariantError, match="marker"):
        gpu.package("xpu", str(bundle), str(out))
    assert not list(out.glob("*.zip"))

    gpu.mark("xpu", str(bundle))
    gpu.package("xpu", str(bundle), str(out))
    archives = list(out.glob("*.zip"))
    assert len(archives) == 1
    with zipfile.ZipFile(archives[0]) as archive:
        names = set(archive.namelist())
    assert {"OpenFocus/OpenFocus.gpu-variant", "OpenFocus/OpenFocus.portable"} <= names

    with pytest.raises(gpu.VariantError, match="preview"):
        gpu.mark("cuda", str(bundle))

    manifest = gpu.load_manifest()
    assert gpu.validate(manifest) == []
    items = gpu.variants(manifest)
    assert items
    for item in items:
        assert item["python"] == "3.12" and item["wheel_cp"] == "cp312" and "cp312" in item["torch_wheel"], item["name"]
        for wheel in item.get("support_wheels") or ():
            if "-cp3" in wheel:
                assert "cp312" in wheel and "cp310" not in wheel, (item["name"], wheel)
