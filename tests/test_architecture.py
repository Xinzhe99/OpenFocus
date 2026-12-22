"""Architecture and guardrail enforcement tests (Phase 1B & Phase 2)."""
import ast
import json
from pathlib import Path
import sys

import pytest

from core.algorithms import (
    DepthSpec,
    FusionAlgorithm,
    ParameterSpec,
    RegistrationAlgorithm,
    fusion_algorithms,
    registration_algorithms,
)
import locales
from tools import check_arch

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write(root: Path, rel: str, text: str) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.lstrip("\n"), encoding="utf-8")


def _check_worker(tmp_path: Path, code: str) -> list:
    _write(tmp_path, "controllers/worker.py", code)
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    return [v for v in violations if v.rule_id == "OF-CONC-002"]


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


def test_baseline_ratchet_line_budgets_seed_tightening_only(tmp_path):
    old_b = tmp_path / "old.json"
    new_b = tmp_path / "new.json"
    old_b.write_text(json.dumps({"file_line_budgets": {"core/a.py": 1600}}), encoding="utf-8")

    new_b.write_text(json.dumps({"file_line_budgets": {"core/a.py": 1500, "core/b.py": 1484}}), encoding="utf-8")
    assert check_arch.check_baseline_ratchet(old_b, new_b) == []

    new_b.write_text(json.dumps({"file_line_budgets": {"core/a.py": 1500, "core/b.py": 1800}}), encoding="utf-8")
    seeded = check_arch.check_baseline_ratchet(old_b, new_b)
    assert any(v.rule_id == "OF-BASELINE-RATCHET" and v.path == "core/b.py" for v in seeded)

    new_b.write_text(json.dumps({"file_line_budgets": {"core/a.py": 1700}}), encoding="utf-8")
    grown = check_arch.check_baseline_ratchet(old_b, new_b)
    assert any(v.rule_id == "OF-BASELINE-RATCHET" and v.path == "core/a.py" for v in grown)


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


def test_of_arch_003_enforces_stdlib_only_modules(tmp_path):
    _write(tmp_path, "utils/app_paths.py", "import os\nfrom pathlib import Path\n")
    _write(
        tmp_path,
        "core/control/protocol.py",
        "import json\n"
        "def discovery():\n"
        "    from utils.app_paths import user_data_dir\n"
        "    return user_data_dir\n",
    )
    _write(tmp_path, "core/algorithms.py", "from dataclasses import dataclass\nimport math\n")

    _, clean = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert not [v for v in clean if v.rule_id == "OF-ARCH-003"]

    _write(tmp_path, "core/algorithms.py", "import numpy as np\n")
    _write(
        tmp_path,
        "core/control/protocol.py",
        "from PyQt6.QtCore import QObject\n"
        "from .server import ControlServer\n",
    )
    _write(tmp_path, "core/control/server.py", "class ControlServer:\n    pass\n")
    _write(
        tmp_path,
        "utils/app_paths.py",
        "def bad():\n"
        "    import cv2\n"
        "    return cv2\n",
    )

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    arch003 = [(v.path, v.summary) for v in violations if v.rule_id == "OF-ARCH-003"]
    assert any(p == "core/algorithms.py" and "numpy" in s for p, s in arch003)
    assert any(p == "core/control/protocol.py" and "PyQt6" in s for p, s in arch003)
    assert any(p == "core/control/protocol.py" and "core.control.server" in s for p, s in arch003)
    assert any(p == "utils/app_paths.py" and "cv2" in s for p, s in arch003)


def test_of_ctrl_001_validates_control_protocol_handlers_exec_and_spec(tmp_path):
    _write(
        tmp_path,
        "core/control/protocol.py",
        "COMMANDS = ('ping', 'render.start')\n",
    )
    _write(
        tmp_path,
        "core/control/server.py",
        "class ControlServer:\n"
        "    def _cmd_ping(self, args):\n"
        "        return {'pong': True}\n"
        "    def _cmd_render_start(self, args):\n"
        "        return {'started': True}\n",
    )
    _write(
        tmp_path,
        "docs/AGENT_CONTROL_SPEC.md",
        "# Spec\n- `ping`\n- `render.start`\n",
    )

    _, clean = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert not [v for v in clean if v.rule_id == "OF-CTRL-001"]

    # Introduce missing handler, blocking .exec(), and undocumented command.
    _write(
        tmp_path,
        "core/control/server.py",
        "class ControlServer:\n"
        "    def _cmd_ping(self, args):\n"
        "        dlg.exec()\n"
        "        return {'pong': True}\n",
    )
    _write(
        tmp_path,
        "docs/AGENT_CONTROL_SPEC.md",
        "# Spec\n- `ping`\n- `render.state`\n",
    )

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    ctrl = [(v.path, v.summary) for v in violations if v.rule_id == "OF-CTRL-001"]
    assert any(p == "core/control/server.py" and "_cmd_render_start" in s for p, s in ctrl)
    assert any(p == "core/control/server.py" and "'.exec()'" in s for p, s in ctrl)
    assert any(p == "docs/AGENT_CONTROL_SPEC.md" and "render.start" in s for p, s in ctrl)

    # Spec check is skipped cleanly when docs/AGENT_CONTROL_SPEC.md is absent.
    (tmp_path / "docs" / "AGENT_CONTROL_SPEC.md").unlink()
    _, without_spec = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    ctrl_no_spec = [v for v in without_spec if v.rule_id == "OF-CTRL-001"]
    assert not any(v.path == "docs/AGENT_CONTROL_SPEC.md" for v in ctrl_no_spec)
    assert len(ctrl_no_spec) == 2


def test_of_conc_002_bans_qthread_terminate_and_allows_process_handles(tmp_path):
    _write(
        tmp_path,
        "core/good_proc.py",
        "import subprocess\n"
        "import multiprocessing\n"
        "class Runner:\n"
        "    def __init__(self):\n"
        "        self._proc = subprocess.Popen(['true'])\n"
        "        self._child = multiprocessing.Process()\n"
        "    def stop(self, proc, process, ffmpeg, worker_proc):\n"
        "        p = subprocess.Popen(['true'])\n"
        "        p.terminate()\n"
        "        self._proc.terminate()\n"
        "        self._child.terminate()\n"
        "        proc.terminate()\n"
        "        process.terminate()\n"
        "        ffmpeg.terminate()\n"
        "        worker_proc.terminate()\n"
        "class SubProc(QProcess):\n"
        "    def abort(self):\n"
        "        self.terminate()\n",
    )
    _, clean = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert not [v for v in clean if v.rule_id == "OF-CONC-002"]

    _write(
        tmp_path,
        "core/bad_thread.py",
        "class RenderWorker(QThread):\n"
        "    def force_stop(self):\n"
        "        self.terminate()\n"
        "def kill_workers(self, worker, thread):\n"
        "    self.render_worker.terminate()\n"
        "    worker.terminate()\n"
        "    thread.terminate()\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    conc2 = [v.summary for v in violations if v.rule_id == "OF-CONC-002"]
    assert len(conc2) == 4
    assert any("self.terminate" in s for s in conc2)
    assert any("self.render_worker.terminate" in s for s in conc2)
    assert any("worker.terminate" in s for s in conc2)
    assert any("thread.terminate" in s for s in conc2)


def test_of_log_001_requires_logger_exception_inside_except_handler(tmp_path):
    _write(
        tmp_path,
        "core/good_log.py",
        "import logging\n"
        "logger = logging.getLogger(__name__)\n"
        "def ok(future, pending, exc):\n"
        "    future.exception()\n"
        "    pending[0].exception()\n"
        "    logger.error('failed', exc_info=exc)\n"
        "    try:\n"
        "        1 / 0\n"
        "    except ZeroDivisionError:\n"
        "        logger.exception('caught')\n"
        "        get_logger(__name__).exception('also caught')\n",
    )
    _, clean = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert not [v for v in clean if v.rule_id == "OF-LOG-001"]

    _write(
        tmp_path,
        "core/bad_log.py",
        "custom_l = get_logger(__name__)\n"
        "def outside():\n"
        "    logger.exception('outside')\n"
        "    get_logger(__name__).exception('factory outside')\n"
        "    custom_l.exception('custom outside')\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError:\n"
        "        def deferred():\n"
        "            logger.exception('nested def outside except')\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    log_v = [v for v in violations if v.rule_id == "OF-LOG-001"]
    assert len(log_v) == 4
    assert all(v.path == "core/bad_log.py" for v in log_v)


def test_of_ui_002_validates_register_help_target_topics(tmp_path):
    _write(
        tmp_path,
        "locales/context_help_i18n.py",
        "_EN_TOPICS = {\n"
        "    'fusion': ('Fusion', 'Body', 'Tips'),\n"
        "    'en_only': ('EN Only', 'Body', 'Tips'),\n"
        "}\n"
        "_ZH_TOPICS = {\n"
        "    'fusion': ('融合', '说明', '提示'),\n"
        "    'zh_only': ('仅中文', '说明', '提示'),\n"
        "}\n",
    )
    _write(
        tmp_path,
        "locales/overlay_i18n.py",
        "OVERLAY = {\n"
        "    'en': {'ctx_help_custom_pack_title': 'T', 'ctx_help_custom_pack_body': 'B'},\n"
        "    'zh': {'ctx_help_custom_pack_title': '标', 'ctx_help_custom_pack_body': '文'},\n"
        "}\n",
    )
    _write(
        tmp_path,
        "ui/good_help.py",
        "def wire(btn, topic_var):\n"
        "    register_help_target(btn, 'fusion')\n"
        "    register_help_target(btn, 'custom_pack')\n"
        "    register_help_target(btn, 'widget_tip')\n"
        "    register_help_target(btn, topic_var)\n",
    )
    _, clean = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert not [v for v in clean if v.rule_id == "OF-UI-002"]

    _write(
        tmp_path,
        "dialogs/bad_help.py",
        "def wire(btn):\n"
        "    register_help_target(btn, 'missing_both')\n"
        "    register_help_target(btn, 'en_only')\n"
        "    register_help_target(btn, topic_id='zh_only')\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    ui2 = [v.summary for v in violations if v.rule_id == "OF-UI-002"]
    assert len(ui2) == 3
    assert any("'missing_both'" in s and "_EN_TOPICS" in s and "_ZH_TOPICS" in s for s in ui2)
    assert any("'en_only'" in s and "_ZH_TOPICS" in s and "_EN_TOPICS" not in s for s in ui2)
    assert any("'zh_only'" in s and "_EN_TOPICS" in s and "_ZH_TOPICS" not in s for s in ui2)


# ---------------------------------------------------------------------------
# OF-I18N-001: Algorithm & parameter i18n completeness across all 12 locales
# ---------------------------------------------------------------------------


def _collect_algorithm_i18n_keys(fusion_specs, reg_specs) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []

    def add_params(prefix: str, params) -> None:
        for param in params:
            keys.append((f"{prefix}.{param.key}.label_key", param.label_key))
            if param.hint_key:
                keys.append((f"{prefix}.{param.key}.hint_key", param.hint_key))
            for idx, choice_label in enumerate(param.choice_labels):
                keys.append((f"{prefix}.{param.key}.choice_labels[{idx}]", choice_label))

    for algo in fusion_specs:
        keys.append((f"fusion:{algo.id}.label_key", algo.label_key))
        if algo.hint_key:
            keys.append((f"fusion:{algo.id}.hint_key", algo.hint_key))
        add_params(f"fusion:{algo.id}", algo.parameters)
        if algo.depth is not None:
            add_params(f"fusion:{algo.id}.depth", algo.depth.parameters)

    for reg in reg_specs:
        keys.append((f"registration:{reg.id}.label_key", reg.label_key))
        if reg.hint_key:
            keys.append((f"registration:{reg.id}.hint_key", reg.hint_key))
        add_params(f"registration:{reg.id}", reg.parameters)

    return keys


def _check_algorithm_i18n(fusion_specs, reg_specs, tables: dict[str, dict[str, str]]) -> list[str]:
    errors: list[str] = []
    keys = _collect_algorithm_i18n_keys(fusion_specs, reg_specs)
    for lang, table in sorted(tables.items()):
        for ctx, key in keys:
            val = table.get(key)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"[OF-I18N-001] locale '{lang}' missing/empty key '{key}' (from {ctx})")
    return errors


def test_of_i18n_001_algorithm_translation_keys_complete():
    tables = locales.trans.translations
    expected_langs = set(locales.trans.PACK_ORDER)
    assert len(expected_langs) == 12
    assert expected_langs.issubset(tables.keys()), f"Missing locale tables: {expected_langs - set(tables)}"

    errors = _check_algorithm_i18n(fusion_algorithms(), registration_algorithms(), tables)
    assert not errors, "\n".join(errors)


def test_of_i18n_001_catches_missing_and_empty_translation_keys():
    fusion = FusionAlgorithm(
        id="demo_fusion",
        label_key="k_fusion_label",
        display_name="Demo",
        file_tag="Demo",
        runner="core.demo:run",
        hint_key="k_fusion_hint",
        parameters=(
            ParameterSpec(
                key="mode",
                label_key="k_param_label",
                default="a",
                choices=("a", "b"),
                hint_key="k_param_hint",
                choice_labels=("k_choice_a", "k_choice_b"),
            ),
        ),
    )
    reg = RegistrationAlgorithm(
        id="demo_reg",
        label_key="k_reg_label",
        file_tag="Reg",
        hint_key="k_reg_hint",
    )
    valid_table = {
        "k_fusion_label": "Demo",
        "k_fusion_hint": "Hint",
        "k_param_label": "Mode",
        "k_param_hint": "Mode hint",
        "k_choice_a": "A",
        "k_choice_b": "B",
        "k_reg_label": "Reg",
        "k_reg_hint": "Reg hint",
    }
    assert _check_algorithm_i18n((fusion,), (reg,), {"en": valid_table, "zh": dict(valid_table)}) == []

    broken_zh = dict(valid_table)
    del broken_zh["k_fusion_label"]
    broken_zh["k_param_hint"] = "   "
    broken_zh["k_choice_b"] = ""
    broken_zh["k_reg_hint"] = ""
    errors = _check_algorithm_i18n((fusion,), (reg,), {"en": valid_table, "zh": broken_zh})
    assert len(errors) == 4
    assert any("k_fusion_label" in e for e in errors)
    assert any("k_param_hint" in e for e in errors)
    assert any("k_choice_b" in e for e in errors)
    assert any("k_reg_hint" in e for e in errors)


# ---------------------------------------------------------------------------
# OF-ALGO-001: AST-only module:callable entrypoint validation (no torch import)
# ---------------------------------------------------------------------------


def _iter_assigned_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[str] = []
        for elt in target.elts:
            out.extend(_iter_assigned_names(elt))
        return out
    return []


def _find_ast_symbol(body: list[ast.stmt], name: str) -> ast.AST | None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
            return node
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if name in _iter_assigned_names(tgt):
                    return node
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    return node
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if (alias.asname or alias.name.split(".", 1)[0]) == name:
                    return node
    return None


_NON_CALLABLE_BUILTIN_CTORS = frozenset({
    "bool",
    "bytes",
    "bytearray",
    "complex",
    "dict",
    "float",
    "frozenset",
    "int",
    "list",
    "set",
    "str",
    "tuple",
})


def _is_ast_callable_expr(expr: ast.AST | None, scope: list[ast.stmt], seen: set[str]) -> bool:
    if expr is None:
        return False
    if isinstance(expr, ast.Lambda):
        return True
    if isinstance(expr, ast.Name):
        if expr.id in seen:
            return False
        target = _find_ast_symbol(scope, expr.id)
        if target is None:
            return False
        return _is_ast_symbol_callable(target, scope, seen | {expr.id})
    if isinstance(expr, ast.Attribute):
        return True
    if isinstance(expr, ast.Call):
        if isinstance(expr.func, ast.Name) and expr.func.id in _NON_CALLABLE_BUILTIN_CTORS:
            return False
        return True
    return False


def _is_ast_symbol_callable(node: ast.AST, scope: list[ast.stmt], seen: set[str]) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return True
    if isinstance(node, ast.ImportFrom):
        return True
    if isinstance(node, ast.Import):
        return False
    if isinstance(node, ast.Assign):
        return _is_ast_callable_expr(node.value, scope, seen)
    if isinstance(node, ast.AnnAssign):
        return _is_ast_callable_expr(node.value, scope, seen)
    return False


def _resolve_entrypoint_ast(root: Path, entrypoint: str) -> str | None:
    if not isinstance(entrypoint, str) or entrypoint.count(":") != 1:
        return f"invalid entrypoint syntax '{entrypoint}'"
    module, attrs = entrypoint.split(":")
    if not module or not attrs or any(not part.isidentifier() for part in (module + "." + attrs).split(".")):
        return f"invalid entrypoint identifiers '{entrypoint}'"

    mod_parts = module.split(".")
    mod_file = root.joinpath(*mod_parts).with_suffix(".py")
    if not mod_file.is_file():
        mod_file = root.joinpath(*mod_parts, "__init__.py")
    if not mod_file.is_file():
        return f"module '{module}' does not resolve to a .py file"

    try:
        tree = ast.parse(mod_file.read_text(encoding="utf-8", errors="replace"), filename=str(mod_file))
    except SyntaxError as exc:
        return f"syntax error in '{mod_file.as_posix()}': {exc.msg}"

    attr_parts = attrs.split(".")
    scope: list[ast.stmt] = tree.body
    for idx, symbol in enumerate(attr_parts):
        found = _find_ast_symbol(scope, symbol)
        if found is None:
            return f"symbol '{attrs}' (missing '{symbol}') not defined in '{mod_file.relative_to(root).as_posix()}'"
        if idx < len(attr_parts) - 1:
            if isinstance(found, ast.ClassDef):
                scope = found.body
            else:
                return f"intermediate symbol '{symbol}' in '{attrs}' is not a class in '{mod_file.relative_to(root).as_posix()}'"
        elif not _is_ast_symbol_callable(found, scope, {symbol}):
            return f"symbol '{attrs}' is not callable in '{mod_file.relative_to(root).as_posix()}'"
    return None


def _check_algorithm_entrypoints(root: Path, fusion_specs, reg_specs) -> list[str]:
    errors: list[str] = []
    fusion_fields = (
        "runner",
        "environment",
        "resource_estimator",
        "roi",
        "tile_decider",
        "tile_runner",
        "depth_planner",
    )
    for algo in fusion_specs:
        for field in fusion_fields:
            ep = getattr(algo, field)
            if ep is not None:
                err = _resolve_entrypoint_ast(root, ep)
                if err:
                    errors.append(f"[OF-ALGO-001] fusion:{algo.id}.{field} -> {err}")
        if algo.depth is not None and algo.depth.runner:
            err = _resolve_entrypoint_ast(root, algo.depth.runner)
            if err:
                errors.append(f"[OF-ALGO-001] fusion:{algo.id}.depth.runner -> {err}")

    for reg in reg_specs:
        if reg.runner is not None:
            err = _resolve_entrypoint_ast(root, reg.runner)
            if err:
                errors.append(f"[OF-ALGO-001] registration:{reg.id}.runner -> {err}")
    return errors


def test_of_algo_001_registered_entrypoints_resolve_via_ast():
    before_modules = set(sys.modules)
    errors = _check_algorithm_entrypoints(REPO_ROOT, fusion_algorithms(), registration_algorithms())
    after_modules = set(sys.modules)

    assert not errors, "\n".join(errors)
    # Pure AST resolution must not import heavy runtime backends such as torch.
    newly_imported = after_modules - before_modules
    assert "torch" not in newly_imported
    assert not any(m.startswith("fusion_methods") for m in newly_imported)


def test_of_algo_001_catches_missing_module_and_symbol(tmp_path):
    _write(
        tmp_path,
        "pkg/mod.py",
        "def run():\n"
        "    pass\n"
        "class Engine:\n"
        "    def tile(self):\n"
        "        pass\n"
        "ESTIMATOR = lambda *a: None\n",
    )
    _write(
        tmp_path,
        "pkg/heavy_torch.py",
        "import torch\n"
        "raise RuntimeError('must never execute during AST check')\n"
        "def fuse_ai():\n"
        "    pass\n",
    )

    good_fusion = FusionAlgorithm(
        id="good",
        label_key="k",
        display_name="Good",
        file_tag="G",
        runner="pkg.heavy_torch:fuse_ai",
        depth=DepthSpec(runner="pkg.mod:run"),
        resource_estimator="pkg.mod:ESTIMATOR",
        tile_runner="pkg.mod:Engine.tile",
    )
    assert _check_algorithm_entrypoints(tmp_path, (good_fusion,), ()) == []

    bad_fusion = FusionAlgorithm(
        id="bad",
        label_key="k",
        display_name="Bad",
        file_tag="B",
        runner="pkg.missing:run",
        depth=DepthSpec(runner="pkg.mod:no_such_depth"),
        tile_runner="pkg.mod:Engine.no_such_method",
        depth_planner="pkg.mod.not_colon",
    )
    bad_reg = RegistrationAlgorithm(
        id="bad_reg",
        label_key="k",
        file_tag="BR",
        runner="pkg.mod:missing_reg",
    )
    errors = _check_algorithm_entrypoints(tmp_path, (bad_fusion,), (bad_reg,))
    assert len(errors) == 5
    assert any("bad.runner" in e and "does not resolve to a .py file" in e for e in errors)
    assert any("bad.depth.runner" in e and "no_such_depth" in e for e in errors)
    assert any("bad.tile_runner" in e and "no_such_method" in e for e in errors)
    assert any("bad.depth_planner" in e and "invalid entrypoint syntax" in e for e in errors)
    assert any("bad_reg.runner" in e and "missing_reg" in e for e in errors)


def test_of_ctrl_001_rejects_module_level_handler_with_empty_control_server(tmp_path):
    _write(tmp_path, "core/control/protocol.py", 'COMMANDS = ("ping",)\n')
    _write(
        tmp_path,
        "core/control/server.py",
        "class ControlServer:\n"
        "    pass\n\n"
        "def _cmd_ping(self, args):\n"
        "    return {'pong': True}\n",
    )
    _write(tmp_path, "docs/AGENT_CONTROL_SPEC.md", "# Commands\n- `ping`\n")

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    ctrl_violations = [v for v in violations if v.rule_id == "OF-CTRL-001"]
    assert any("_cmd_ping" in v.summary for v in ctrl_violations)


def test_of_conc_002_rejects_qthread_named_process(tmp_path):
    _write(
        tmp_path,
        "controllers/worker.py",
        "from PyQt6.QtCore import QThread\n\n"
        "def stop():\n"
        "    process = QThread()\n"
        "    process.terminate()\n",
    )

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert any(v.rule_id == "OF-CONC-002" and "process.terminate" in v.summary for v in violations)


def test_of_log_001_rejects_aliased_logging_module_outside_except(tmp_path):
    _write(
        tmp_path,
        "core/demo.py",
        "import logging as application_logging\n\n"
        "def report():\n"
        "    application_logging.exception('outside except')\n",
    )

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert any(v.rule_id == "OF-LOG-001" and "application_logging.exception" in v.summary for v in violations)


def test_of_algo_001_rejects_non_callable_runner_symbols(tmp_path):
    _write(
        tmp_path,
        "example.py",
        "import os\n"
        "RUNNER = 42\n"
        "ALIAS_INT = RUNNER\n"
        "DICT_VAL = {'a': 1}\n"
        "def real_runner():\n"
        "    pass\n"
        "GOOD_ALIAS = real_runner\n",
    )

    good = FusionAlgorithm(
        id="good_alias",
        label_key="k",
        display_name="Good",
        file_tag="G",
        runner="example:GOOD_ALIAS",
    )
    assert _check_algorithm_entrypoints(tmp_path, (good,), ()) == []

    bad = FusionAlgorithm(
        id="bad_const",
        label_key="k",
        display_name="Bad",
        file_tag="B",
        runner="example:RUNNER",
        environment="example:ALIAS_INT",
        resource_estimator="example:DICT_VAL",
        roi="example:os",
    )
    errors = _check_algorithm_entrypoints(tmp_path, (bad,), ())
    assert len(errors) == 4
    assert all("not callable" in e for e in errors)


def test_of_log_001_catches_aliased_openfocus_get_logger_factory(tmp_path):
    _write(
        tmp_path,
        "core/demo.py",
        "from utils.logging_setup import get_logger as make_logger\n\n"
        "application_logger = make_logger(__name__)\n\n"
        "def report():\n"
        "    application_logger.exception('outside except')\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert any(v.rule_id == "OF-LOG-001" and "application_logger.exception" in v.summary for v in violations)

    _write(
        tmp_path,
        "core/demo.py",
        "from utils.logging_setup import get_logger as make_logger\n\n"
        "application_logger = make_logger(__name__)\n\n"
        "def report():\n"
        "    try:\n"
        "        raise ValueError('x')\n"
        "    except ValueError:\n"
        "        application_logger.exception('inside except')\n",
    )
    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert not any(v.rule_id == "OF-LOG-001" for v in violations)


@pytest.mark.parametrize(
    ("code", "expect_violation", "expected_symbol"),
    [
        (
            "from PyQt6.QtCore import QThread\n\n"
            "class Controller:\n"
            "    process: QThread\n\n"
            "    def __init__(self, task: QThread):\n"
            "        self.process = task\n\n"
            "    def stop(self):\n"
            "        self.process.terminate()\n",
            True,
            "self.process.terminate",
        ),
        (
            "from PyQt6.QtCore import QProcess\n\n"
            "class Controller:\n"
            "    process: QProcess\n\n"
            "    def __init__(self, task: QProcess):\n"
            "        self.process = task\n\n"
            "    def stop(self):\n"
            "        self.process.terminate()\n",
            False,
            "",
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop():\n"
            "    process = QThread()\n"
            "    process.terminate()\n"
            "    process = QProcess()\n",
            True,
            "process.terminate",
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop():\n"
            "    process = QProcess()\n"
            "    process.terminate()\n"
            "    process = QProcess()\n",
            False,
            "",
        ),
    ],
)
def test_of_conc_002_catches_class_annotated_thread_attr_and_reassigned_local(
    tmp_path, code, expect_violation, expected_symbol
):
    conc2 = _check_worker(tmp_path, code)
    if expect_violation:
        assert any(expected_symbol in v.summary for v in conc2)
    else:
        assert not conc2


@pytest.mark.parametrize(
    ("code", "expect_violation", "expected_symbol"),
    [
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop():\n"
            "    try:\n"
            "        process = QThread()\n"
            "        raise ValueError('failed')\n"
            "    except ValueError:\n"
            "        process.terminate()\n",
            True,
            "process.terminate",
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop():\n"
            "    try:\n"
            "        process = QProcess()\n"
            "        raise ValueError('failed')\n"
            "    except ValueError:\n"
            "        process.terminate()\n",
            False,
            "",
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "class Controller:\n"
            "    def __init__(self):\n"
            "        self.process = QThread()\n\n"
            "    def switch_backend(self):\n"
            "        self.process.terminate()\n"
            "        self.process = QProcess()\n",
            True,
            "self.process.terminate",
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "class Controller:\n"
            "    def __init__(self):\n"
            "        self.process = QProcess()\n\n"
            "    def switch_backend(self):\n"
            "        self.process.terminate()\n"
            "        self.process = QProcess()\n",
            False,
            "",
        ),
    ],
)
def test_of_conc_002_tracks_try_except_bindings_and_cross_method_rebind(
    tmp_path, code, expect_violation, expected_symbol
):
    conc2 = _check_worker(tmp_path, code)
    if expect_violation:
        assert any(expected_symbol in v.summary for v in conc2)
    else:
        assert not conc2


@pytest.mark.parametrize(
    "code",
    [
        "from PyQt6.QtCore import QProcess, QThread\n\n"
        "def stop(process: QThread, prepare):\n"
        "    try:\n"
        "        prepare()\n"
        "        process = QProcess()\n"
        "    except RuntimeError:\n"
        "        process = QProcess()\n"
        "    process.terminate()\n",
        "from PyQt6.QtCore import QProcess, QThread\n\n"
        "class Controller:\n"
        "    def __init__(self, thread: QThread):\n"
        "        self.process = thread\n"
        "        self.process.wait()\n"
        "        self.process = QProcess()\n\n"
        "    def stop(self):\n"
        "        self.process.terminate()\n",
    ],
)
def test_of_conc_002_allows_rebind_to_qprocess_on_all_exit_paths(tmp_path, code):
    assert not _check_worker(tmp_path, code)


@pytest.mark.parametrize(
    ("code", "expect_violation"),
    [
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop(prepare):\n"
            "    process = QProcess()\n"
            "    try:\n"
            "        prepare()\n"
            "    except RuntimeError:\n"
            "        process = QThread()\n"
            "        return\n"
            "    finally:\n"
            "        process.terminate()\n",
            True,
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop(prepare):\n"
            "    process = QProcess()\n"
            "    try:\n"
            "        prepare()\n"
            "    except RuntimeError:\n"
            "        process = QProcess()\n"
            "        return\n"
            "    finally:\n"
            "        process.terminate()\n",
            False,
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "class Controller:\n"
            "    def __init__(self, thread: QThread):\n"
            "        try:\n"
            "            self.process = thread\n"
            "            return\n"
            "        finally:\n"
            "            self.process.wait()\n"
            "            self.process = QProcess()\n\n"
            "    def stop(self):\n"
            "        self.process.terminate()\n",
            False,
        ),
    ],
)
def test_of_conc_002_models_finally_after_early_returns(tmp_path, code, expect_violation):
    conc2 = _check_worker(tmp_path, code)
    if expect_violation:
        assert any("process.terminate" in v.summary for v in conc2)
    else:
        assert not conc2


@pytest.mark.parametrize(
    ("code", "expect_violation"),
    [
        (
            "from contextlib import suppress\n"
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop(use_replacement):\n"
            "    process = QProcess()\n"
            "    try:\n"
            "        if use_replacement:\n"
            "            with suppress(RuntimeError):\n"
            "                process = QThread()\n"
            "                raise RuntimeError('startup failed')\n"
            "    finally:\n"
            "        process.terminate()\n",
            True,
        ),
        (
            "from contextlib import suppress\n"
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop(use_replacement):\n"
            "    process = QProcess()\n"
            "    try:\n"
            "        if use_replacement:\n"
            "            with suppress(RuntimeError):\n"
            "                process = QProcess()\n"
            "                raise RuntimeError('startup failed')\n"
            "    finally:\n"
            "        process.terminate()\n",
            False,
        ),
        (
            "from PyQt6.QtCore import QProcess, QThread\n\n"
            "def stop(use_replacement):\n"
            "    process = QProcess()\n"
            "    try:\n"
            "        if use_replacement:\n"
            "            process = QThread()\n"
            "            raise RuntimeError('startup failed')\n"
            "    finally:\n"
            "        process.terminate()\n",
            True,
        ),
    ],
)
def test_of_conc_002_preserves_bindings_across_suppressed_with_raise_and_nested_raise(tmp_path, code, expect_violation):
    conc2 = _check_worker(tmp_path, code)
    if expect_violation:
        assert any("process.terminate" in v.summary for v in conc2)
    else:
        assert not conc2


def test_of_conc_002_routes_nested_raise_through_inner_finally(tmp_path):
    template = (
        "from PyQt6.QtCore import QProcess, QThread\n\n"
        "def stop(startup_failed):\n"
        "    process = QProcess()\n"
        "    failed_worker = {before}()\n"
        "    cleanup_worker = {after}()\n"
        "    try:\n"
        "        try:\n"
        "            if startup_failed:\n"
        "                process = failed_worker\n"
        "                raise RuntimeError('startup failed')\n"
        "            return\n"
        "        finally:\n"
        "            process = cleanup_worker\n"
        "    except RuntimeError:\n"
        "        process.terminate()\n"
    )

    assert not _check_worker(tmp_path, template.format(before="QThread", after="QProcess"))
    assert any("process.terminate" in v.summary for v in _check_worker(tmp_path, template.format(before="QProcess", after="QThread")))


@pytest.mark.parametrize(
    ("worker", "handled", "expect_violation"),
    [
        ("QThread", "ValueError", True),
        ("QProcess", "ValueError", False),
        ("QThread", "RuntimeError", False),
    ],
)
def test_of_conc_002_propagates_unmatched_exception_past_inner_handler(tmp_path, worker, handled, expect_violation):
    template = (
        "from PyQt6.QtCore import QProcess, QThread\n\n"
        "def stop():\n"
        "    process = QProcess()\n"
        "    try:\n"
        "        try:\n"
        "            process = {worker}()\n"
        "            raise RuntimeError('startup failed')\n"
        "        except {handled}:\n"
        "            return\n"
        "        finally:\n"
        "            pass\n"
        "    except RuntimeError:\n"
        "        process.terminate()\n"
    )

    conc2 = _check_worker(tmp_path, template.format(worker=worker, handled=handled))
    if expect_violation:
        assert any("process.terminate" in v.summary for v in conc2)
    else:
        assert not conc2


def test_of_conc_002_matches_builtin_exception_hierarchy_and_oserror_errno(tmp_path):
    template = (
        "import errno\n"
        "from PyQt6.QtCore import QProcess, QThread\n\n"
        "def stop():\n"
        "    process = QProcess()\n"
        "    try:\n"
        "        try:\n"
        "            process = QThread()\n"
        "            raise {exception}\n"
        "        except {caught}:\n"
        "            return\n"
        "        finally:\n"
        "            pass\n"
        "    except BaseException:\n"
        "        process.terminate()\n"
    )

    assert any("process.terminate" in v.summary for v in _check_worker(
        tmp_path, template.format(exception="BaseExceptionGroup('cancel', [KeyboardInterrupt()])", caught="Exception")
    ))

    for exc_expr, caught in (
        ("ExceptionGroup('failure', [RuntimeError()])", "Exception"),
        ("BaseExceptionGroup('failure', [RuntimeError()])", "Exception"),
        ("OSError(errno.ENOENT, 'missing')", "FileNotFoundError"),
        ("FileNotFoundError('missing')", "OSError"),
    ):
        assert not _check_worker(tmp_path, template.format(exception=exc_expr, caught=caught)), (
            f"unexpected violation for {exc_expr} / {caught}"
        )

    if sys.platform == "win32":
        for exc_expr, caught, expect_violation in (
            ("OSError(errno.EACCES, 'missing', 'image.dng', 2)", "FileNotFoundError", False),
            ("OSError(errno.EACCES, 'missing', 'image.dng', 2)", "PermissionError", True),
            ("OSError(errno.EACCES, 'denied')", "PermissionError", False),
        ):
            conc2 = _check_worker(tmp_path, template.format(exception=exc_expr, caught=caught))
            if expect_violation:
                assert any("process.terminate" in v.summary for v in conc2)
            else:
                assert not conc2


def test_of_cpp_001_enforces_pure_openfocus_core_without_python_or_nanobind(tmp_path):
    _write(
        tmp_path,
        "CMakeLists.txt",
        "add_library(\n"
        "  openfocus_core\n"
        "  STATIC\n"
        "  cpp/pure_ok.cpp\n"
        "  cpp/bad_src.cpp\n"
        "  cpp/bad_hdr.cpp\n"
        "  # cpp/commented_out.cpp\n"
        ")\n"
        "nanobind_add_module(\n"
        "  _openfocus_native\n"
        "  cpp/pure_ok_py.cpp\n"
        ")\n",
    )
    _write(tmp_path, "cpp/pure_ok.hpp", "#pragma once\nnamespace openfocus { void run(); }\n")
    _write(
        tmp_path,
        "cpp/pure_ok.cpp",
        '#include "pure_ok.hpp"\n'
        "// comments mentioning nb::module_ or <nanobind/nanobind.h> are ignored\n"
        "/* block comment with <Python.h> and nb::arg */\n"
        "namespace openfocus { void run() {} }\n",
    )
    _write(
        tmp_path,
        "cpp/pure_ok_py.cpp",
        "#include <nanobind/nanobind.h>\n"
        "void bind(nanobind::module_& m) { (void)m; }\n",
    )
    _write(
        tmp_path,
        "cpp/commented_out.cpp",
        "#include <Python.h>\n",
    )
    _write(
        tmp_path,
        "cpp/bad_src.cpp",
        "#include <nanobind/ndarray.h>\n"
        "#include <Python.h>\n"
        "void f() { nb::gil_scoped_release r; }\n",
    )
    _write(
        tmp_path,
        "cpp/bad_hdr.hpp",
        '#include "nanobind/nanobind.h"\n'
        "void bind_it(nb::module_& m);\n",
    )
    _write(
        tmp_path,
        "cpp/bad_hdr.cpp",
        '#include "bad_hdr.hpp"\n',
    )

    _, violations = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    cpp_v = [v for v in violations if v.rule_id == "OF-CPP-001"]
    found = [(v.path, v.line) for v in cpp_v]
    assert found == [
        ("cpp/bad_hdr.hpp", 1),
        ("cpp/bad_hdr.hpp", 2),
        ("cpp/bad_src.cpp", 1),
        ("cpp/bad_src.cpp", 2),
        ("cpp/bad_src.cpp", 3),
    ]
    assert all("WHY:" in v.format_text() and "FIX:" in v.format_text() for v in cpp_v)

    # Removing offending sources leaves a clean openfocus_core with 0 OF-CPP-001 violations.
    _write(tmp_path, "cpp/bad_src.cpp", "void f() {}\n")
    _write(tmp_path, "cpp/bad_hdr.hpp", "#pragma once\nvoid bind_it();\n")
    _, clean = check_arch.run_check(tmp_path, baseline_path=tmp_path / "missing.json")
    assert not [v for v in clean if v.rule_id == "OF-CPP-001"]


def test_of_cpp_002_enforces_cpp_file_line_budgets_and_ratchet(tmp_path):
    ceiling = check_arch._CPP_FILE_LINE_BUDGET
    _write(tmp_path, "cpp/small.cpp", "int a = 1;\n" * 50)
    _write(tmp_path, "cpp/over_default.cpp", "int b = 2;\n" * (ceiling + 5))
    _write(tmp_path, "cpp/over_header.hpp", "using T = int;\n" * (ceiling + 1))
    _write(tmp_path, "cpp/legacy.cpp", "int c = 3;\n" * (ceiling + 500))
    _write(
        tmp_path,
        "tools/arch_baseline.json",
        json.dumps({"cpp_file_line_budgets": {"cpp/legacy.cpp": ceiling + 500}}),
    )

    _, violations = check_arch.run_check(tmp_path)
    cpp2 = [v for v in violations if v.rule_id == "OF-CPP-002"]
    assert [v.path for v in cpp2] == ["cpp/over_default.cpp", "cpp/over_header.hpp"]
    assert all("WHY:" in v.format_text() and "FIX:" in v.format_text() for v in cpp2)

    # Growing a baselined legacy file past its anchored budget triggers OF-CPP-002.
    _write(tmp_path, "cpp/legacy.cpp", "int c = 3;\n" * (ceiling + 501))
    _, grown = check_arch.run_check(tmp_path)
    assert any(v.rule_id == "OF-CPP-002" and v.path == "cpp/legacy.cpp" for v in grown)

    # Ratchet checks: shrinking or tightening <= default ceiling passes; growing or seeding > ceiling fails.
    old_b = tmp_path / "old_baseline.json"
    new_b = tmp_path / "new_baseline.json"
    old_b.write_text(json.dumps({"cpp_file_line_budgets": {"cpp/legacy.cpp": ceiling + 500}}), encoding="utf-8")

    new_b.write_text(
        json.dumps({"cpp_file_line_budgets": {"cpp/legacy.cpp": ceiling + 400, "cpp/tight.cpp": ceiling - 100}}),
        encoding="utf-8",
    )
    assert check_arch.check_baseline_ratchet(old_b, new_b) == []

    new_b.write_text(
        json.dumps({"cpp_file_line_budgets": {"cpp/legacy.cpp": ceiling + 400, "cpp/loose.cpp": ceiling + 10}}),
        encoding="utf-8",
    )
    seeded = check_arch.check_baseline_ratchet(old_b, new_b)
    assert any(v.rule_id == "OF-BASELINE-RATCHET" and v.path == "cpp/loose.cpp" for v in seeded)

    new_b.write_text(
        json.dumps({"cpp_file_line_budgets": {"cpp/legacy.cpp": ceiling + 501}}),
        encoding="utf-8",
    )
    inflated = check_arch.check_baseline_ratchet(old_b, new_b)
    assert any(v.rule_id == "OF-BASELINE-RATCHET" and v.path == "cpp/legacy.cpp" for v in inflated)
