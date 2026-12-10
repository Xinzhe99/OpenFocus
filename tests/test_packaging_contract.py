"""Packaging contract: one install, no capability tiers.

`pip install openfocus` supplies the runtime and model files for the default
neural fusion method, along with the supported input decoders. These tests pin
the dependency and package-data contract without requiring a GPU.
"""
import ast
import importlib
import importlib.util
import json
import re
import runpy
import shutil
import subprocess
import sys
import types

from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"

# tomllib is 3.11+; keep the tomli fallback for Python 3.10 environments.
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - only on Python 3.10
    try:
        import tomli as tomllib
    except ModuleNotFoundError:
        tomllib = None

pytestmark = pytest.mark.skipif(
    tomllib is None, reason="no TOML parser available (pip install tomli)")


def _project():
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]


def test_there_are_no_optional_dependency_groups():
    extras = _project().get("optional-dependencies") or {}
    assert not extras, (
        f"extras reappeared ({sorted(extras)}); every capability must be in "
        "the base dependencies so `pip install openfocus` is complete")


def test_the_ai_stack_is_a_base_dependency():
    deps = _project()["dependencies"]
    names = {d.split(";")[0].split("=")[0].split(">")[0].split("<")[0].strip().lower()
             for d in deps}
    for required in ("onnxruntime", "onnxruntime-directml", "numpy", "opencv-python-headless", "scipy"):
        assert required in names, f"{required} must be declared for the supported platforms"
    runtime = [Requirement(d) for d in deps if d.startswith("onnxruntime")]
    for python in ("3.10", "3.11", "3.12", "3.13"):
        intel_mac_floor = "1.23" if python == "3.12" else "1.22"
        for platform, machine, expected, floor in (
            ("win32", "AMD64", "onnxruntime-directml", "1.23.0"),
            ("win32", "ARM64", "onnxruntime", "1.23"),
            ("darwin", "arm64", "onnxruntime", "1.23"),
            ("darwin", "x86_64", "onnxruntime", intel_mac_floor),
            ("linux", "x86_64", "onnxruntime", "1.23"),
        ):
            environment = {"sys_platform": platform, "platform_machine": machine,
                           "python_version": python}
            # Exactly one requirement per environment: two with disjoint
            # version ranges cannot be resolved by pip.
            selected = [req for req in runtime if req.marker.evaluate(environment)]
            assert [req.name for req in selected] == [expected], (environment, selected)
            assert selected[0].specifier.contains(floor), (environment, selected)


def test_dynamic_onnx_checkpoints_are_packaged():
    import hashlib
    from core.inference_worker import _SHIPPED_TORCH_EXPORTS, _TORCH_EXPORTS

    scikit_build = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["scikit-build"]
    assert "weights" in scikit_build["wheel"]["packages"]
    assert "core" in scikit_build["wheel"]["packages"]
    shipped = {}
    for name in ("stackmff_final.onnx", "stackmff_v2_final.onnx", "stackmff_v3_final.onnx", "stackmff_v4_flash.onnx"):
        graph = ROOT / "weights" / name
        checkpoint = graph.with_suffix(".pth")
        shipped[hashlib.sha256(graph.read_bytes()).hexdigest()] = (
            checkpoint.name, hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    assert _SHIPPED_TORCH_EXPORTS == shipped
    assert all(_TORCH_EXPORTS[digest] == release for digest, release in shipped.items())
    previous_v3 = '7b92bf31c984eac2b93d6000158b4802b7d62c23140d52e28a47676f58d5c4f7'
    current_v3 = next(release for release in shipped.values() if release[0] == 'stackmff_v3_final.pth')
    assert _TORCH_EXPORTS[previous_v3] == current_v3


def test_optional_input_decoders_ship_by_default():
    names = {d.split("=")[0].split(">")[0].split("<")[0].strip().lower()
             for d in _project()["dependencies"]}
    assert "pillow-heif" in names, "HEIC input would be unavailable"
    assert "rawpy" in names, "camera RAW input would be unavailable"


def test_pytorch_is_not_a_production_dependency():
    names = {d.split(";")[0].split("=")[0].split(">")[0].split("<")[0].strip().lower()
             for d in _project()["dependencies"]}
    assert not {"torch", "torchvision"} & names


def test_python_floor_matches_the_ci_matrix():
    floor = _project()["requires-python"]
    assert "3.10" in floor, (
        "OpenFocus requires Python 3.10+; advertising anything lower "
        "installs on interpreters the app cannot import on")


def test_console_script_is_exposed():
    assert "openfocus" in _project()["scripts"]



def test_docs_do_not_advertise_extras():
    """A stale `pip install openfocus[ai]` line sends users to a package
    that has no such extra."""
    stale = []
    for path in [ROOT / "README.md", *ROOT.glob("docs/*.md")]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for extra in ("openfocus[ai]", "openfocus[raw]", "openfocus[heic]"):
            if extra in text:
                stale.append(f"{path.name}: {extra}")
    assert not stale, f"docs still advertise removed extras: {stale}"


def test_frozen_resource_manifest_covers_runtime_files(monkeypatch):
    manifest_path = ROOT / 'packaging/runtime_resources.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['version'] == 1
    included = set()
    for pattern in manifest['include']:
        paths = {path.relative_to(ROOT).as_posix() for path in ROOT.glob(pattern)
                 if path.is_file()}
        assert paths, pattern
        included.update(paths)
    languages = ('de', 'en', 'es', 'fr', 'it', 'ja', 'ko', 'nl', 'pl', 'pt', 'ru', 'zh')
    catalogs = {
        *(f'locales/catalog/{pack}/{lang}.json' for pack in ('base', 'gallery') for lang in languages),
        *(f'locales/catalog/{name}.json' for name in ('cli_messages', 'context_help', 'features',
                                                    'html_viewer')),
    }
    expected = {
        'LICENSE', 'packaging/runtime_resources.json', 'docs/THIRD_PARTY_NOTICES.md',
        'assets/OpenFocus.ico', 'assets/OpenFocus.png',
        *(f'docs/USER_MANUAL_{lang.upper()}.md' for lang in languages),
        *(f'weights/{model}.onnx' for model in
          ('stackmff_final', 'stackmff_v2_final', 'stackmff_v3_final')),
        *(f'weights/{model}.pth' for model in
          ('stackmff_final', 'stackmff_v2_final', 'stackmff_v3_final')),
        'core/inference_worker.py', 'core/inference_tensorrt.py',
        *(f'core/accelerator_{tag}.json' for tag in ('win64', 'linux_x86_64', 'macos_arm64')),
        'core/__init__.py', 'core/models/__init__.py', 'core/models/stackmff_v3/model_io.py',
        *(f'core/models/stackmff_v{version}/network.py' for version in (1, 2, 3)),
    }
    assert expected | catalogs <= included
    _stub_pyinstaller(monkeypatch)
    data_files = runpy.run_path(str(HOOKS / 'hook-utils.py'))['datas']
    bundled_paths = {(Path(destination) / Path(source).name).as_posix() for source, destination in data_files}
    assert catalogs <= bundled_paths
    assert not any(path.startswith('assets/demo_stack/') for path in included)
    assert {path.relative_to(ROOT).as_posix() for path in (ROOT / 'assets').glob('*.svg')} <= included
    assert {'assets/launch.mp4', 'assets/readme/**', 'assets/Examples/**',
            'docs/ux-specs/**', 'ui/*.py', 'imageio_ffmpeg/**',
            'imageio_ffmpeg-*.dist-info/**'} <= set(manifest['exclude'])


def test_frozen_resource_verifier_checks_hashes_and_exclusions(tmp_path):
    from tools.verify_frozen_resources import verify_resources

    source, bundle = tmp_path / 'source', tmp_path / 'bundle'
    (source / 'packaging').mkdir(parents=True)
    (source / 'assets').mkdir()
    manifest = {'include': ['packaging/runtime_resources.json', 'assets/icon.svg'],
                'exclude': ['assets/readme/**', 'ui/*.py']}
    (source / 'packaging/runtime_resources.json').write_text(json.dumps(manifest), encoding='utf-8')
    (source / 'assets/icon.svg').write_text('icon', encoding='utf-8')
    shutil.copytree(source, bundle)
    assert verify_resources(bundle, source) == []
    (bundle / 'assets/icon.svg').write_text('modified', encoding='utf-8')
    (bundle / 'ui').mkdir()
    (bundle / 'ui/source.py').write_text('', encoding='utf-8')
    errors = verify_resources(bundle, source)
    assert 'hash mismatch assets/icon.svg' in errors
    assert 'excluded path present: ui/source.py' in errors
    (bundle / 'packaging/runtime_resources.json').unlink()
    assert 'missing packaging/runtime_resources.json' in verify_resources(bundle, source)


# --- Frozen-build coverage for lazily imported modules ----------------------

HOOKS = ROOT / "hooks"
LAZY_TABLES = ("_LAZY_IMPORTS", "_LAZY_EXPORTS", "_EXPORTS")
QT_FREE_HOOKS = ("dialogs", "controllers", "core")


def _stub_pyinstaller(monkeypatch):
    hooks_mod = types.ModuleType("PyInstaller.utils.hooks")
    for name in ("collect_data_files", "collect_dynamic_libs", "copy_metadata"):
        setattr(hooks_mod, name, lambda *args, **kwargs: [])
    pyinstaller_pkg = types.ModuleType("PyInstaller")
    utils_pkg = types.ModuleType("PyInstaller.utils")
    pyinstaller_pkg.utils = utils_pkg
    utils_pkg.hooks = hooks_mod
    monkeypatch.setitem(sys.modules, "PyInstaller", pyinstaller_pkg)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks_mod)


def _hook_imports(name):
    return set(runpy.run_path(str(HOOKS / f"hook-{name}.py"))["hiddenimports"])


def _all_hook_imports(monkeypatch):
    _stub_pyinstaller(monkeypatch)
    imported = set()
    for hook in sorted(HOOKS.glob("hook-*.py")):
        imported |= set(runpy.run_path(str(hook)).get("hiddenimports", ()))
    return imported


def _release_build_commands():
    text = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    commands = re.findall(r"^\s*pyinstaller\s.*?\bmain\.py\b", text, re.M | re.S)
    assert len(commands) == 3, "expected Windows, macOS and Linux PyInstaller builds"
    return commands


def _command_coverage():
    """Modules the release builds request explicitly, and packages they collect."""
    hidden, collected = set(), set()
    for command in _release_build_commands():
        hidden.update(re.findall(r"--hidden-import\s+([\w.]+)", command))
        collected.update(re.findall(r"--collect-submodules\s+([\w.]+)", command))
    return hidden, collected


def _lazy_table_modules(path, package):
    """Modules named by module-level lazy import tables in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = {target.id for target in node.targets if isinstance(target, ast.Name)}
        table = names & set(LAZY_TABLES)
        if not table:
            continue
        for value in ast.literal_eval(node.value).values():
            module = value[0] if isinstance(value, tuple) else value
            if table == {"_LAZY_EXPORTS"}:
                module = f"{package}.{module}"
            modules.add(module)
    return modules


def _project_lazy_modules():
    sources = [(ROOT / "main.py", "")]
    for package in sorted(ROOT.iterdir()):
        if (package / "__init__.py").is_file() and package.name not in {"tests", "tools", "hooks"}:
            sources.extend((path, package.name) for path in package.rglob("*.py")
                           if "__pycache__" not in path.parts)
    found = {}
    for path, package in sources:
        for module in _lazy_table_modules(path, package):
            found.setdefault(module, path.relative_to(ROOT).as_posix())
    return found


def test_lazy_dialog_hooks_cover_every_dialog_and_controller():
    dialogs = _hook_imports("dialogs")
    controllers = _hook_imports("controllers")
    core = _hook_imports("core")

    from dialogs import _LAZY_EXPORTS
    from core import _EXPORTS

    for path in (ROOT / "dialogs").glob("*.py"):
        if path.stem != "__init__":
            assert f"dialogs.{path.stem}" in dialogs, path.name
    for path in (ROOT / "controllers").glob("*.py"):
        if path.stem != "__init__":
            assert f"controllers.{path.stem}" in controllers, path.name
    assert {f"dialogs.{module}" for module in _LAZY_EXPORTS.values()} <= dialogs
    assert {module for module, _attribute in _EXPORTS.values()} <= core
    for relative in ("main.py", "controllers/export_manager.py", "controllers/source_manager.py"):
        tables = _lazy_table_modules(ROOT / relative, "")
        assert tables, f"{relative} lost its lazy import table"
        assert tables <= controllers, (relative, sorted(tables - controllers))
    # The menu action that failed in frozen builds resolves this dialog lazily.
    assert {"dialogs.stack_video_export", "dialogs.html_animation"} <= dialogs & controllers


NAMED_LAZY_MODULES = (
    "dialogs.stack_video_export", "dialogs.html_animation", "dialogs.roi",
    "core.stack_video_export", "core.workers", "controllers.render_manager",
    "controllers.batch_manager", "controllers.update_manager",
)


def test_named_lazy_modules_are_hooked(monkeypatch):
    imported = _all_hook_imports(monkeypatch)
    for module in NAMED_LAZY_MODULES:
        assert module in imported, module
        # A source check: find_spec would import the Qt-backed parent package.
        assert (ROOT / f"{module.replace('.', '/')}.py").is_file(), module


@pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("PyQt6", "cv2", "numpy")),
    reason="importing application modules needs the GUI runtime")
def test_named_lazy_modules_import_cleanly():
    for module in NAMED_LAZY_MODULES:
        importlib.import_module(module)


def test_every_lazy_import_table_entry_reaches_frozen_builds(monkeypatch):
    covered = _all_hook_imports(monkeypatch)
    hidden, collected = _command_coverage()
    covered |= hidden
    lazy = _project_lazy_modules()
    assert "dialogs.stack_video_export" in lazy
    missing = sorted(
        f"{module} ({source})" for module, source in lazy.items()
        if module not in covered and not any(
            module == package or module.startswith(f"{package}.") for package in collected))
    assert not missing, f"lazy modules missing from PyInstaller hooks: {missing}"


def test_lazy_package_hooks_run_without_importing_the_application():
    script = (
        "import runpy, sys\n"
        f"for name in {QT_FREE_HOOKS!r}:\n"
        f"    runpy.run_path(r'{HOOKS}' + '/hook-' + name + '.py')\n"
        "loaded = sorted(m for m in sys.modules\n"
        "                if m.split('.')[0] in {'PyQt6', 'dialogs', 'controllers', 'core', 'main'})\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=60)


def test_every_pyinstaller_build_loads_project_hooks():
    for command in _release_build_commands():
        assert re.search(r"--additional-hooks-dir\s+hooks\b", command), command
    from tools.gpu_variants import pyinstaller_args

    args = pyinstaller_args("cuda")
    index = args.index("--additional-hooks-dir")
    assert args[index + 1] == "hooks"
    for name in QT_FREE_HOOKS:
        assert (HOOKS / f"hook-{name}.py").is_file(), name
