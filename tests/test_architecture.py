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
