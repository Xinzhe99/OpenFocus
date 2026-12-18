"""Anti-bug guardrail tests: OF-ARCH-005/006/007 in tools/check_arch.py."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from tools import check_arch

REPO_ROOT = Path(__file__).resolve().parent.parent

_BAD_IO = (
    "import cv2\n"
    "from cv2 import imread as read_alias\n"
    "def load(path):\n"
    "    raw = cv2.imread(path)\n"
    "    aliased = read_alias(path)\n"
    "    cv2.imwrite('out.tif', raw)\n"
    "    return raw, aliased\n"
)

_BAD_LOCK = (
    "import cv2\n"
    "import threading\n"
    "_cache_lock = threading.Lock()\n"
    "def decode_locked(data, frames):\n"
    "    with _cache_lock:\n"
    "        raw = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)\n"
    "        for frame in frames:\n"
    "            resolve_frame(frame)\n"
    "    with self._decode_lock:\n"
    "        ensure_display_preview(frames[0])\n"
    "    return raw\n"
    "async def preview_locked(frame):\n"
    "    async with _cache_lock:\n"
    "        return ensure_display_preview(frame)\n"
)

_GOOD_LOCK = (
    "import cv2\n"
    "import contextlib\n"
    "import threading\n"
    "_cache_lock = threading.Lock()\n"
    "def outside(frame):\n"
    "    resolve_frame(frame)\n"
    "def nested_def(value):\n"
    "    with _cache_lock:\n"
    "        def deferred():\n"
    "            resolve_frame(value)\n"
    "        return deferred\n"
    "def suppressed():\n"
    "    with contextlib.suppress(OSError):\n"
    "        resolve_frame(None)\n"
    "def bookkeeping(cache):\n"
    "    with _cache_lock:\n"
    "        cache.update({'frames': 1})\n"
    "def imread_under_lock(path):\n"
    "    with _cache_lock:\n"
    "        return cv2.imread(path)\n"
)


def _write(root: Path, rel: str, text: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.lstrip("\n"), encoding="utf-8")


def _rules(tmp_path: Path, rule_id: str) -> list:
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    return [v for v in violations if v.rule_id == rule_id]


def _bucket(tmp_path: Path, bucket: str) -> dict[str, int]:
    _, current, _, _, _ = check_arch._scan_repo(tmp_path)
    return current[bucket]


# ---------------------------------------------------------------------------
# OF-ARCH-005: Windows Unicode-safe image I/O
# ---------------------------------------------------------------------------


def test_of_arch_005_flags_direct_cv2_io_in_product_code(tmp_path):
    _write(tmp_path, "core/bad_io.py", _BAD_IO)
    _write(tmp_path, "main.py", "import cv2\nimg = cv2.imread('stack.png')\n")
    _write(tmp_path, "widgets/out_of_scope.py",
           "import cv2\ndef save(path, img):\n    return cv2.imwrite(path, img)\n")

    assert _bucket(tmp_path, "unicode_safe_io") == {"core/bad_io.py": 3, "main.py": 1}
    violations = _rules(tmp_path, "OF-ARCH-005")
    assert [(v.path, v.line) for v in violations] == [("core/bad_io.py", 4)]
    assert "WHY:" in violations[0].format_text() and "FIX:" in violations[0].format_text()


def test_of_arch_005_allows_unicode_safe_wrappers_and_imdecode(tmp_path):
    _write(tmp_path, "utils/image_utils.py",
           "import cv2\nimport numpy as np\n"
           "def imread_unicode(path, flags=-1):\n"
           "    return cv2.imread(path, flags)\n")
    _write(tmp_path, "core/image_loader.py",
           "import cv2\nimport numpy as np\n"
           "def decode(data):\n"
           "    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)\n")
    _write(tmp_path, "core/good_io.py",
           "import cv2\nimport numpy as np\n"
           "def load(path):\n"
           "    data = np.fromfile(path, dtype=np.uint8)\n"
           "    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED)\n")

    assert _bucket(tmp_path, "unicode_safe_io") == {}
    assert not _rules(tmp_path, "OF-ARCH-005")


def test_of_arch_005_ratchets_legacy_cv2_io(tmp_path):
    _write(tmp_path, "core/legacy_io.py",
           "import cv2\n"
           "def load(path):\n"
           "    return cv2.imread(path)\n")
    bpath = tmp_path / "baseline.json"
    bpath.write_text(json.dumps({"unicode_safe_io": {"core/legacy_io.py": 1}}), encoding="utf-8")
    _, violations = check_arch.run_check(tmp_path, baseline_path=bpath)
    assert not [v for v in violations if v.rule_id == "OF-ARCH-005"]

    _write(tmp_path, "core/legacy_io.py",
           "import cv2\n"
           "def load(path):\n"
           "    cv2.imwrite('out.tif', None)\n"
           "    return cv2.imread(path)\n")
    _, over = check_arch.run_check(tmp_path, baseline_path=bpath)
    assert any(v.rule_id == "OF-ARCH-005" and "baseline 1" in v.summary for v in over)


# ---------------------------------------------------------------------------
# OF-ARCH-006: No global lock serializing decode/resize inside parallel helpers
# ---------------------------------------------------------------------------


def test_of_arch_006_flags_lock_wrapped_hot_calls(tmp_path):
    _write(tmp_path, "core/bad_lock.py", _BAD_LOCK)
    _write(tmp_path, "core/good_lock.py", _GOOD_LOCK)

    assert _bucket(tmp_path, "lock_serialized_decode") == {"core/bad_lock.py": 4}
    violations = _rules(tmp_path, "OF-ARCH-006")
    assert [(v.path, v.line) for v in violations] == [("core/bad_lock.py", 6)]


def test_of_arch_006_ratchets_legacy_lock_sites(tmp_path):
    _write(tmp_path, "core/legacy_lock.py",
           "import threading\n"
           "_source_lock = threading.Lock()\n"
           "def pixels(image):\n"
           "    with _source_lock:\n"
           "        return resolve_frame(image)\n")
    bpath = tmp_path / "baseline.json"
    bpath.write_text(json.dumps({"lock_serialized_decode": {"core/legacy_lock.py": 1}}), encoding="utf-8")
    _, violations = check_arch.run_check(tmp_path, baseline_path=bpath)
    assert not [v for v in violations if v.rule_id == "OF-ARCH-006"]

    _write(tmp_path, "core/legacy_lock.py",
           "import threading\n"
           "_source_lock = threading.Lock()\n"
           "def pixels(image, frame):\n"
           "    with _source_lock:\n"
           "        resolve_frame(image)\n"
           "        return ensure_display_preview(frame)\n")
    _, over = check_arch.run_check(tmp_path, baseline_path=bpath)
    assert any(v.rule_id == "OF-ARCH-006" and "baseline 1" in v.summary for v in over)


def test_new_rule_bucket_seeds_from_working_baseline(tmp_path):
    """A comparison baseline predating a new rule seeds the bucket from the working tree baseline."""
    _write(tmp_path, "core/legacy_lock.py",
           "import threading\n"
           "_source_lock = threading.Lock()\n"
           "def pixels(image):\n"
           "    with _source_lock:\n"
           "        return resolve_frame(image)\n")
    working = tmp_path / "tools" / "arch_baseline.json"
    _write(tmp_path, "tools/arch_baseline.json",
           json.dumps({"lock_serialized_decode": {"core/legacy_lock.py": 1}}, indent=2) + "\n")
    base = tmp_path / "base_baseline.json"
    base.write_text("{}", encoding="utf-8")

    _, violations = check_arch.run_check(tmp_path, baseline_path=base)
    assert not [v for v in violations if v.rule_id == "OF-ARCH-006"]
    assert check_arch.check_baseline_ratchet(base, working) == []


# ---------------------------------------------------------------------------
# OF-ARCH-007: New module size cap
# ---------------------------------------------------------------------------


def test_of_arch_007_caps_new_modules_and_exempts_tests_and_locales(tmp_path):
    _write(tmp_path, "core/huge.py", "X = 1\n" + "Y = 2\n" * 700)
    _write(tmp_path, "core/fits.py", "X = 1\n" + "Y = 2\n" * 699)
    _write(tmp_path, "tools/huge_tool.py", "X = 1\n" + "Y = 2\n" * 700)
    _write(tmp_path, "tests/big_test.py", "X = 1\n" + "Y = 2\n" * 799)
    _write(tmp_path, "locales/big_i18n.py", "X = 1\n" + "Y = 2\n" * 799)

    _, violations = check_arch.run_check(
        tmp_path, baseline_path=tmp_path / "missing.json",
        new_files={"core/huge.py", "core/fits.py", "tools/huge_tool.py",
                   "tests/big_test.py", "locales/big_i18n.py", "core/ghost.py"})
    size = [(v.path, v.summary) for v in violations if v.rule_id == "OF-ARCH-007"]
    assert size == [
        ("core/huge.py", "brand-new module is 701 lines, above the 700-line cap for new files."),
        ("tools/huge_tool.py", "brand-new module is 701 lines, above the 700-line cap for new files."),
    ]


def test_of_arch_007_detects_added_and_untracked_modules_via_git(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is unavailable")
    for args in (["init", "-q"], ["config", "user.name", "OpenFocus Test"],
                 ["config", "user.email", "test@openfocus.invalid"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)
    _write(tmp_path, "core/seed.py", "X = 1\n")
    subprocess.run(["git", "add", "core/seed.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "seed"], cwd=tmp_path, check=True, capture_output=True)

    _write(tmp_path, "core/staged_big.py", "X = 1\n" + "Y = 2\n" * 700)
    _write(tmp_path, "core/untracked_big.py", "X = 1\n" + "Y = 2\n" * 700)
    _write(tmp_path, "tests/big_test.py", "X = 1\n" + "Y = 2\n" * 799)
    subprocess.run(["git", "add", "core/staged_big.py"], cwd=tmp_path, check=True, capture_output=True)

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    size = sorted(v.path for v in violations if v.rule_id == "OF-ARCH-007")
    assert size == ["core/staged_big.py", "core/untracked_big.py"]


# ---------------------------------------------------------------------------
# OF-DOCS-001: every agent doc map is path-verified, not just FEATURE_MAP
# ---------------------------------------------------------------------------


def test_of_docs_001_scans_architecture_map_and_execution_backends(tmp_path):
    repo = tmp_path / "repo"
    (repo / "core").mkdir(parents=True)
    (repo / "core" / "ok.py").write_text("X = 1\n", encoding="utf-8")
    _write(repo, "docs/FEATURE_MAP.md", "# Feature Map\n- Valid: `core/ok.py`\n")
    _write(repo, "docs/ARCHITECTURE_MAP.md", "# Architecture Map\n- Missing owner: `core/gone.py`\n")
    _write(repo, "docs/EXECUTION_BACKENDS.md", "# Backends\n- `core/ok.py`\n- `fusion_methods/nope.py`\n")

    _, violations = check_arch.run_check(repo)
    docs = [(v.path, v.summary) for v in violations if v.rule_id == "OF-DOCS-001"]
    assert docs == [
        ("docs/ARCHITECTURE_MAP.md", "references missing repository path 'core/gone.py'."),
        ("docs/EXECUTION_BACKENDS.md", "references missing repository path 'fusion_methods/nope.py'."),
    ]


# ---------------------------------------------------------------------------
# docs/ARCHITECTURE_MAP.md contract
# ---------------------------------------------------------------------------


def test_architecture_map_is_concise_and_documents_all_guardrails():
    text = (REPO_ROOT / "docs" / "ARCHITECTURE_MAP.md").read_text(encoding="utf-8")
    assert len(text.splitlines()) <= 150
    for rule_id in ("OF-ARCH-001", "OF-ARCH-002", "OF-ARCH-003", "OF-ARCH-004",
                    "OF-ARCH-005", "OF-ARCH-006", "OF-ARCH-007"):
        assert rule_id in text
    for owner in ("core/algorithms.py", "core/image_loader.py", "core/resource_policy.py",
                  "core/frame_storage.py", "core/filename_template.py", "cpp/module.cpp",
                  "core/_native.py"):
        assert owner in text
    assert "tools/verify.py arch" in text