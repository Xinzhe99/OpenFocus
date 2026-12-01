"""Architecture and guardrail enforcement tests (Phase 1B)."""
from pathlib import Path
import json

from tools import check_arch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write(root: Path, rel: str, text: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.lstrip("\n"), encoding="utf-8")


def test_repository_architecture_passes():
    checked_files, violations = check_arch.run_check(REPO_ROOT)
    assert checked_files > 100
    assert not violations, "\n\n".join(v.format_text() for v in violations)


def test_of_arch_001_detects_fusion_qt_and_cycles(tmp_path):
    _write(tmp_path, "fusion_methods/bad.py", "from PyQt6.QtCore import QObject\n")
    _write(tmp_path, "ui/__init__.py", "from ui.a import foo\n")
    _write(tmp_path, "ui/a.py", "from ui.b import bar\nfoo = 1\n")
    _write(tmp_path, "ui/b.py", "from ui import styles\nbar = 2\n")
    _write(tmp_path, "ui/styles.py", "")

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    rules = [(v.rule_id, v.path, v.summary, v.format_text()) for v in violations]
    assert any(r == "OF-ARCH-001" and p == "fusion_methods/bad.py" and "WHY:" in txt and "FIX:" in txt
               for r, p, _, txt in rules)
    assert any(r == "OF-ARCH-001" and "circular import" in msg
               for r, _, msg, _ in rules)


def test_of_arch_002_detects_hardcoded_algorithm_ids(tmp_path):
    _write(tmp_path, "core/algorithms.py", "FusionAlgorithm('openfocus_b')\n")
    _write(
        tmp_path,
        "controllers/consumer.py",
        "def pick(method):\n    return method == 'openfocus_b'\n",
    )

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert any(
        v.rule_id == "OF-ARCH-002"
        and v.path == "controllers/consumer.py"
        and "WHY:" in v.format_text()
        and "FIX:" in v.format_text()
        for v in violations
    )


def test_of_ui_001_blocks_warm_colors_and_allows_ratchet_shrink(tmp_path):
    _write(
        tmp_path,
        "dialogs/panel.py",
        "c1 = '#ff8800'\n"
        "def style(w):\n"
        "    w.setStyleSheet('color: #112233;')\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    ids = [v.rule_id for v in violations]
    assert ids.count("OF-UI-001") >= 2
    assert any("#ff8800" in v.summary for v in violations)

    # Ratchet test: baseline allowing 1 inline stylesheet fails when count rises to 2, passes at <= 1.
    _write(tmp_path, "dialogs/panel.py", "def s1(w):\n    w.setStyleSheet('a')\n")
    bpath = tmp_path / "baseline.json"
    bpath.write_text(json.dumps({"inline_stylesheets": {"dialogs/panel.py": 1}}), encoding="utf-8")
    assert check_arch.run_check(tmp_path, baseline_path=bpath)[1] == []

    _write(tmp_path, "dialogs/panel.py", "def s1(w):\n    w.setStyleSheet('a')\ndef s2(w):\n    w.setStyleSheet('b')\n")
    _, over = check_arch.run_check(tmp_path, baseline_path=bpath)
    assert any(v.rule_id == "OF-UI-001" and "baseline 1" in v.summary for v in over)


def test_of_io_001_blocks_raw_cv2_io_and_qfiledialog(tmp_path):
    _write(
        tmp_path,
        "dialogs/picker.py",
        "import cv2\nfrom PyQt6.QtWidgets import QFileDialog\n"
        "def f(p):\n    cv2.imread(p)\n    return QFileDialog()\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    io_msgs = [v.summary for v in violations if v.rule_id == "OF-IO-001"]
    assert any("cv2.imread()" in m for m in io_msgs)
    assert any("QFileDialog" in m for m in io_msgs)


def test_of_conc_001_blocks_process_events_ui_sleep_print_and_silent_except(tmp_path):
    _write(
        tmp_path,
        "ui/bad_ui.py",
        "import time\n"
        "def wait(app):\n"
        "    app.processEvents()\n"
        "    time.sleep(0.1)\n"
        "    print('debug')\n"
        "    try:\n"
        "        pass\n"
        "    except Exception:\n"
        "        pass\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    conc = [v for v in violations if v.rule_id == "OF-CONC-001"]
    summaries = "\n".join(v.summary for v in conc)
    assert "processEvents()" in summaries
    assert "time.sleep()" in summaries
    assert "print()" in summaries
    assert "silent 'except Exception" in summaries


def test_of_arch_001_detects_relative_import_cycle_with_empty_init(tmp_path):
    _write(tmp_path, "ui/__init__.py", "")
    _write(tmp_path, "ui/a.py", "from .b import value\nexport = value\n")
    _write(tmp_path, "ui/b.py", "from .a import export\nvalue = export\n")

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert any(v.rule_id == "OF-ARCH-001" and "circular import" in v.summary for v in violations)


def test_aliases_attributes_and_shared_stylesheet_calls(tmp_path):
    _write(
        tmp_path,
        "dialogs/edge.py",
        "from cv2 import imread\n"
        "from time import sleep\n"
        "from PyQt6 import QtWidgets\n"
        "def bad(p, w, theme):\n"
        "    sleep(0.1)\n"
        "    imread(p)\n"
        "    w.setStyleSheet(get_theme_style(theme))\n"
        "    w.setStyleSheet('')\n"
        "    return QtWidgets.QFileDialog.getOpenFileName()\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    summaries = [(v.rule_id, v.summary) for v in violations]
    assert any(r == "OF-IO-001" and "imread" in s for r, s in summaries)
    assert any(r == "OF-IO-001" and "QFileDialog" in s for r, s in summaries)
    assert any(r == "OF-CONC-001" and "sleep()" in s for r, s in summaries)
    assert not any(r == "OF-UI-001" for r, _ in summaries)


def test_baseline_ratchet_blocks_inflation_and_allows_shrinking(tmp_path):
    old_b = tmp_path / "old.json"
    new_b = tmp_path / "new.json"
    old_b.write_text(json.dumps({"prod_prints": {"core/a.py": 2}}), encoding="utf-8")

    new_b.write_text(json.dumps({"prod_prints": {"core/a.py": 1}}), encoding="utf-8")
    assert check_arch.check_baseline_ratchet(old_b, new_b) == []

    new_b.write_text(json.dumps({"prod_prints": {"core/a.py": 2, "core/probe.py": 1}}), encoding="utf-8")
    inflated = check_arch.check_baseline_ratchet(old_b, new_b)
    assert any(v.rule_id == "OF-BASELINE-RATCHET" and v.path == "core/probe.py" for v in inflated)


def test_of_docs_001_validates_feature_map_paths_and_ignores_commands_and_fences(tmp_path):
    repo = tmp_path / "repo"
    (repo / "core").mkdir(parents=True)
    (repo / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "core" / "ok.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "docs").mkdir()

    outside = tmp_path / "outside.py"
    outside.write_text("X = 1\n", encoding="utf-8")
    outside_abs = outside.as_posix()

    fmap = repo / "docs" / "FEATURE_MAP.md"
    fmap.write_text(
        "# OpenFocus Feature Map\n"
        "- Valid: `core/ok.py`, `core/`\n"
        "- Commands: `render.start`, `stack.load`, `version`, `recipe create`, `python tools/verify.py arch`\n"
        "````markdown\n"
        "```\n"
        "`tools/not_checked_in_fence.py`\n"
        "````\n"
        "- Missing after fence: `core/missing_after_fence.py`\n"
        f"- Outside abs: `{outside_abs}`\n"
        "- Spaced missing path: `core/missing entry.py`\n"
        "- Bad module: `dialogs/does_not_exist.py`\n"
        "- Bad root file: `missing_root.py`\n"
        "- Traversal: `../outside.py`\n",
        encoding="utf-8",
    )

    _, violations = check_arch.run_check(repo)
    doc_violations = [v for v in violations if v.rule_id == "OF-DOCS-001"]
    assert [(v.line, v.summary) for v in doc_violations] == [
        (8, "references missing repository path 'core/missing_after_fence.py'."),
        (9, f"references missing repository path '{outside_abs}'."),
        (10, "references missing repository path 'core/missing entry.py'."),
        (11, "references missing repository path 'dialogs/does_not_exist.py'."),
        (12, "references missing repository path 'missing_root.py'."),
        (13, "references missing repository path '../outside.py'."),
    ]

    fmap.write_text("# OpenFocus Feature Map\n- Valid: `core/ok.py`, `core/`, `render.start`\n", encoding="utf-8")
    _, clean_violations = check_arch.run_check(repo)
    assert not [v for v in clean_violations if v.rule_id == "OF-DOCS-001"]
