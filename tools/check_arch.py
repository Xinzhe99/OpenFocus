"""Static architecture, boundary, and anti-pattern guardrails for OpenFocus.

Usage: python tools/check_arch.py [--root PATH] [--baseline PATH] [--write-baseline] [--check-baseline-ratchet PATH] [--json]
"""
from __future__ import annotations

import argparse
import ast
import builtins
import collections
from collections.abc import Iterator
from dataclasses import dataclass
import errno as _errno_mod
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PROD_DIRS = ("core", "fusion_methods", "utils", "ui", "controllers", "dialogs", "widgets", "locales")
ROOT_PROD_FILES = ("main.py", "constants.py", "build_identity.py")
DESKTOP_DIRS = frozenset({"ui", "dialogs", "widgets", "controllers"})
HEADLESS_DIRS = frozenset({"core", "utils", "locales"})
QT_MODULES = frozenset({"PyQt6", "PySide6", "PyQt5"})
QFILEDIALOG_ALLOWLIST = frozenset({
    "ui/file_dialogs.py", "ui/ui_utils.py",
    "ui/control/server.py", "ui/control/_ui_handlers.py", "ui/control/_helpers.py",
})
ALGO_CONSUMER_DIRS = frozenset({"controllers", "dialogs", "ui", "widgets"})
ALGO_CONSUMER_FILES = frozenset({"main.py", "core/cli.py"})
STDLIB_ONLY_FILES = frozenset({"core/algorithms.py", "core/control/protocol.py", "utils/app_paths.py"})
STDLIB_ONLY_MODULES = frozenset({"core.algorithms", "core.control.protocol", "utils.app_paths"})
_PROCESS_TERMINATE_NAMES = frozenset({
    "proc", "process", "_proc", "_process", "subproc", "subprocess",
    "ffmpeg", "worker_proc", "child_proc", "child_process", "popen", "_popen",
})
_PROCESS_CTORS = frozenset({"Popen", "Process", "QProcess"})
_THREAD_CTORS = frozenset({"QThread", "Thread"})
_LOGGER_NAMES = frozenset({"logger", "_logger", "log", "_log", "logging"})
_LOGGER_FACTORY_NAMES = frozenset({"get_logger", "getLogger"})
_CONTEXT_HELP_DIRS = frozenset({"ui", "dialogs", "widgets", "controllers"})
_CONTEXT_HELP_ROOT_FILES = frozenset({"main.py"})
_BUILTIN_HELP_TOPICS = frozenset({"widget_tip"})
UNICODE_IO_DIRS = frozenset({"core", "fusion_methods", "controllers", "dialogs", "ui", "utils"})
UNICODE_IO_WRAPPERS = frozenset({"utils/image_utils.py", "core/image_loader.py"})
LOCK_SERIALIZE_CALLS = frozenset({"imdecode", "resolve_frame", "ensure_display_preview"})
DEFAULT_FUSION_IDS = frozenset({
    "openfocus_a", "openfocus_b", "openfocus_c", "stackmff", "stackmffv2",
    "stackmffv3", "stackmffv4", "guided_filter", "gfgfgf", "dct", "dtcwt",
})
_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_INLINE_CODE_RE = re.compile(r"`([^`\r\n]+)`")
_FEATURE_MAP_FILE_EXTS = (".py", ".md", ".json", ".yml", ".yaml", ".toml", ".ini")
_AGENT_DOC_MAPS = ("docs/FEATURE_MAP.md", "docs/ARCHITECTURE_MAP.md", "docs/EXECUTION_BACKENDS.md")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_CLI_PREFIXES = frozenset({"python", "python3", "pytest", "ruff", "git", "gh", "pip", "uv", "openfocus"})
_NON_EXCEPTION_BASE_EXCEPTIONS = frozenset({
    "BaseException", "BaseExceptionGroup", "KeyboardInterrupt", "SystemExit", "GeneratorExit",
})

_RULE_META: dict[str, tuple[str, str, str]] = {
    "syntax": ("OF-SYNTAX", "Unparseable Python breaks static verification and runtime imports.",
               "Fix the Python syntax error before continuing."),
    "docs": ("OF-DOCS-001", "docs/FEATURE_MAP.md is the authoritative repository map; broken paths mislead contributors and AI agents.",
             "Update or remove the stale path in docs/FEATURE_MAP.md so every mapped file or directory exists inside the repository root."),
    "ctrl_exec": ("OF-CTRL-001", "Control commands execute on the GUI thread; calling modal '.exec()' blocks the control socket and deadlocks callers.",
                  "Schedule modal dialogs asynchronously (e.g. QTimer.singleShot / non-blocking show()) and return immediately."),
    "ctrl_handler": ("OF-CTRL-001", "Every command listed in core/control/protocol.py COMMANDS must have a matching ControlServer handler.",
                     "Implement the missing handler on ControlServer in core/control/server.py or remove the command from COMMANDS."),
    "ctrl_spec": ("OF-CTRL-001", "docs/AGENT_CONTROL_SPEC.md defines the public agent control contract and must cover every COMMANDS entry.",
                  "Document the command (arguments and result) in docs/AGENT_CONTROL_SPEC.md."),
    "qthread_term": ("OF-CONC-002", "QThread.terminate() abruptly kills a thread without releasing C++/Qt locks, causing deadlocks and crashes.",
                     "Use cooperative cancellation (cancel flags / requestInterruption() + wait()) or explicitly name subprocess handles (e.g. proc/process/_proc)."),
    "log_exc": ("OF-LOG-001", "logger.exception() inspects sys.exc_info(); calling it outside an active except block logs 'NoneType: None' instead of a traceback.",
                "Move logger.exception(...) directly inside an except handler, or call logger.error(..., exc_info=exc) with the exception object."),
    "ctx_help": ("OF-UI-002", "Every registered context-help topic must exist in both English and Chinese help tables so '?' and Hold-H help never display missing keys.",
                 "Add the topic to both _EN_TOPICS and _ZH_TOPICS in locales/context_help_i18n.py (or provide en/zh ctx_help_<topic>_title and _body entries)."),
    "stdlib": ("OF-ARCH-003", "core/algorithms.py, core/control/protocol.py, and utils/app_paths.py must remain stdlib-only so CLI and headless consumers import them without Qt/NumPy/OpenCV/torch.",
               "Restrict imports to Python standard library modules or allowed stdlib-only internal modules."),
    "fusion_qt": ("OF-ARCH-001", "fusion_methods belongs to the headless PyPI wheel and must stay decoupled from PyQt6 and desktop UI packages.",
                  "Move Qt/UI logic into controllers/ or dialogs/ and keep fusion_methods purely numerical."),
    "qfiledialog": ("OF-IO-001", "OpenFocus requires its portable FileDialog wrapper so the live control channel and cross-platform pickers behave consistently.",
                    "Import and use utils.file_dialogs.FileDialog instead of QFileDialog."),
    "warm_hex": ("OF-UI-001", "OpenFocus desktop UI enforces visual restraint across Light/Dark/Neutral Gray themes without ad-hoc orange/amber/yellow fills or accents.",
                 "Replace with semantic palette tokens from utils.design_tokens.palette(...) and shared styles in ui/styles.py."),
    "cv2_io": ("OF-IO-001", "OpenCV imread/imwrite fails silently on non-ASCII (e.g. CJK) Windows paths.",
               "Use utils.image_utils.imread_unicode() or utils.image_utils.imwrite_auto() instead."),
    "ui_sleep": ("OF-CONC-001", "Blocking sleep on GUI/controller paths stalls rendering or papers over worker race conditions.",
                 "Use Qt signals/slots or QTimer owned by the widget/controller instead of sleeping."),
    "process_events": ("OF-CONC-001", "Pumping the Qt event loop mid-call introduces re-entrancy crashes on modal or window teardown.",
                       "Use QueuedConnection signals or keep QEventLoop wait helpers strictly inside tests/."),
    "cycle": ("OF-ARCH-001", "Top-level import cycles make module import order fragile and break standalone submodule imports.",
              "Break the cycle with direct leaf submodule imports (e.g. 'import ui.styles as styles') or extract shared primitives."),
    "ratchet": ("OF-BASELINE-RATCHET", "tools/arch_baseline.json is ratchet-only: legacy counts may only shrink toward zero, never grow; line budgets only seed at or below the default ceiling and shrink.",
                "Remove the new violation in code and keep arch_baseline.json <= base commit counts."),
    "new_module_size": ("OF-ARCH-007", "Brand-new modules past 700 lines restart the god-file problem that the line budgets ratchet down.",
                        "Split the new module along a cohesive seam before committing it; only pre-existing files may grow into budgets."),
    "cpp_core_no_python": ("OF-CPP-001", "openfocus_core is a pure C++17 static library built with -DOPENFOCUS_BUILD_PYTHON=OFF and must stay decoupled from Python and nanobind.",
                           "Keep pure C++17 algorithms in openfocus_core sources/headers and place nanobind bindings in a separate *_py.cpp / *_py.hpp file linked into _openfocus_native."),
}

_CPP_CORE_ADD_LIB_RE = re.compile(r"add_library\s*\(\s*openfocus_core\s+STATIC\s+(.*?)\)", re.DOTALL)
_CPP_CORE_SRC_RE = re.compile(r'["\']?([A-Za-z0-9_./-]+\.(?:cpp|cc|cxx|c))["\']?')
_CPP_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CPP_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_CPP_PYTHON_INCLUDE_RE = re.compile(r'#\s*include\s*[<"](?:nanobind(?:/[^>"]*)?|Python\.h)[>"]')
_CPP_NANOBIND_TOKEN_RE = re.compile(r"\b(?:nb::|nanobind::|NB_MODULE\b)")


@dataclass(frozen=True)
class Violation:
    rule_id: str
    path: str
    line: int
    summary: str
    why: str
    fix: str

    def format_text(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line else self.path
        return f"[{self.rule_id}] {loc} {self.summary}\n  WHY: {self.why}\n  FIX: {self.fix}"

    def to_dict(self) -> dict[str, object]:
        return {"rule_id": self.rule_id, "path": self.path, "line": self.line,
                "summary": self.summary, "why": self.why, "fix": self.fix}


def _err(key: str, path: str, line: int, summary: str) -> Violation:
    rule_id, why, fix = _RULE_META[key]
    return Violation(rule_id, path, line, summary, why, fix)


def _load_json_dict(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _is_warm_saturated_hex(hex_code: str) -> bool:
    r, g, b = int(hex_code[1:3], 16), int(hex_code[3:5], 16), int(hex_code[5:7], 16)
    mx, mn = max(r, g, b), min(r, g, b)
    return mx > 0 and (mx - mn) / mx >= 0.45 and r >= 180 and g >= 90 and b <= 110 and r >= b + 80


def _parse_ast(root: Path, rel: str, parsed_trees: dict[str, tuple[str, ast.Module]] | None = None) -> ast.Module | None:
    if parsed_trees is not None and rel in parsed_trees:
        return parsed_trees[rel][1]
    if not (path := root / rel).is_file():
        return None
    try:
        return ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=rel)
    except SyntaxError:
        return None


def _call_target_name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else (node.attr if isinstance(node, ast.Attribute) else "")


def _binding_key(target: ast.AST) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return f"{target.value.id}.{target.attr}"
    return None


def _load_fusion_ids(root: Path) -> frozenset[str]:
    if (tree := _parse_ast(root, "core/algorithms.py")) is None:
        return DEFAULT_FUSION_IDS
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "FusionAlgorithm":
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                found.add(node.args[0].value)
            for kw in node.keywords:
                if kw.arg == "id" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    found.add(kw.value.value)
    return frozenset(found) if found else DEFAULT_FUSION_IDS


def _extract_string_constants(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return []


def _is_inline_qss_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(node.value.strip())
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return _is_inline_qss_expr(node.left) or _is_inline_qss_expr(node.right)
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "format" and _is_inline_qss_expr(node.func.value))


def _find_top_level_sccs(module_graph: dict[str, set[str]]) -> list[list[str]]:
    index_map: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        index_map[node] = lowlink[node] = len(index_map)
        stack.append(node)
        on_stack.add(node)
        for nbr in sorted(module_graph.get(node, ())):
            if nbr not in module_graph:
                continue
            if nbr not in index_map:
                strongconnect(nbr)
                lowlink[node] = min(lowlink[node], lowlink[nbr])
            elif nbr in on_stack:
                lowlink[node] = min(lowlink[node], index_map[nbr])
        if lowlink[node] == index_map[node]:
            comp: list[str] = []
            while True:
                on_stack.remove(w := stack.pop())
                comp.append(w)
                if w == node:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for mod in sorted(module_graph):
        if mod not in index_map:
            strongconnect(mod)
    return sorted(sccs)


def _walk_imports(node: ast.AST, pkg_parts: list[str], depth: int = 0) -> Iterator[tuple[int, str, list[str], bool, ast.Import | ast.ImportFrom]]:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import):
            for alias in child.names:
                yield child.lineno, alias.name, [alias.name], depth > 0, child
        elif isinstance(child, ast.ImportFrom):
            if child.level > 0:
                up = child.level - 1
                base_parts = list(pkg_parts[:-up]) if up > 0 else list(pkg_parts)
                if child.module:
                    base_parts.extend(child.module.split("."))
                base = ".".join(base_parts)
            else:
                base = child.module or ""
            targets = ([base] if base else []) + [
                f"{base}.{a.name}" if base else a.name for a in child.names if a.name != "*"
            ]
            yield child.lineno, base, targets, depth > 0, child
        yield from _walk_imports(child, pkg_parts, depth + isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)))


def _check_feature_map_paths(root: Path) -> list[Violation]:
    """OF-DOCS-001: every backticked repo path in the agent doc maps must exist."""
    root_resolved = root.resolve()
    violations: list[Violation] = []
    for doc_rel in _AGENT_DOC_MAPS:
        doc = root / doc_rel
        if not doc.is_file():
            continue
        fence: tuple[str, int] | None = None
        for lineno, line in enumerate(doc.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if fence is None:
                if (m := _FENCE_OPEN_RE.match(line)) and (m.group(1)[0] != "`" or "`" not in m.group(2)):
                    fence = (m.group(1)[0], len(m.group(1)))
                    continue
            else:
                if re.match(rf"^[ ]{{0,3}}{re.escape(fence[0])}{{{fence[1]},}}[ \t]*$", line):
                    fence = None
                continue
            for match in _INLINE_CODE_RE.finditer(line):
                tok = match.group(1).strip()
                if (not tok or "://" in tok or "*" in tok or "?" in tok or tok.startswith("-")
                        or (any(c.isspace() for c in tok) and (tok.split()[0] in _CLI_PREFIXES or " --" in tok))
                        or not ("/" in tok or "\\" in tok or tok.endswith(_FEATURE_MAP_FILE_EXTS))):
                    continue
                missing = tok.startswith(("/", "\\")) or bool(_WINDOWS_DRIVE_RE.match(tok)) or Path(tok).is_absolute()
                if not missing:
                    rel_path = Path(tok.rstrip("/\\"))
                    if ".." in rel_path.parts or not rel_path.parts:
                        missing = True
                    else:
                        try:
                            cand = (root_resolved / rel_path).resolve()
                            missing = (not cand.is_relative_to(root_resolved)) or (not cand.exists())
                        except OSError:
                            missing = True
                if missing:
                    violations.append(_err("docs", doc_rel, lineno, f"references missing repository path '{tok}'."))
    return violations


def _strip_cpp_comments(text: str) -> str:
    """Strip C++ // and /* */ comments while preserving newline counts."""
    no_block = _CPP_BLOCK_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return _CPP_LINE_COMMENT_RE.sub("", no_block)


def _check_cpp_core_no_python(root: Path) -> list[Violation]:
    """OF-CPP-001: openfocus_core sources and paired headers must not use Python/nanobind."""
    cmake_path = root / "CMakeLists.txt"
    if not cmake_path.is_file():
        return []
    cmake_text = cmake_path.read_text(encoding="utf-8", errors="replace")
    match = _CPP_CORE_ADD_LIB_RE.search(cmake_text)
    if match is None:
        return []
    block_no_comments = re.sub(r"#[^\n]*", "", match.group(1))
    core_sources = _CPP_CORE_SRC_RE.findall(block_no_comments)
    seen: set[str] = set()
    targets: list[str] = []
    for rel_src in core_sources:
        norm = Path(rel_src).as_posix()
        for cand in (
            norm,
            Path(norm).with_suffix(".hpp").as_posix(),
            Path(norm).with_suffix(".h").as_posix(),
        ):
            if cand not in seen and (root / cand).is_file():
                seen.add(cand)
                targets.append(cand)
    violations: list[Violation] = []
    for rel in targets:
        raw = (root / rel).read_text(encoding="utf-8", errors="replace")
        cleaned = _strip_cpp_comments(raw)
        for lineno, line in enumerate(cleaned.splitlines(), 1):
            if inc := _CPP_PYTHON_INCLUDE_RE.search(line):
                violations.append(
                    _err(
                        "cpp_core_no_python",
                        rel,
                        lineno,
                        f"openfocus_core file includes Python/nanobind header '{inc.group(0).strip()}'.",
                    )
                )
            elif tok := _CPP_NANOBIND_TOKEN_RE.search(line):
                violations.append(
                    _err(
                        "cpp_core_no_python",
                        rel,
                        lineno,
                        f"openfocus_core file references nanobind symbol '{tok.group(0)}'.",
                    )
                )
    return violations


def _non_stdlib_imports(imp_node: ast.Import | ast.ImportFrom, base: str) -> list[str]:
    top = base.split(".", 1)[0]
    if isinstance(imp_node, ast.Import) or imp_node.level == 0:
        if top in sys.stdlib_module_names or base in STDLIB_ONLY_MODULES:
            return []
        if isinstance(imp_node, ast.Import):
            return [base]
    elif base in STDLIB_ONLY_MODULES:
        return []
    imported = [f"{base}.{a.name}" if base else a.name for a in imp_node.names]
    return [m for m in imported if m not in STDLIB_ONLY_MODULES] if imported else [base or ("." * imp_node.level)]


def _check_control_protocol(root: Path, parsed_trees: dict[str, tuple[str, ast.Module]] | None = None) -> list[Violation]:
    violations: list[Violation] = []
    commands: list[str] = []
    if (proto_tree := _parse_ast(root, "core/control/protocol.py", parsed_trees)) is not None:
        for stmt in proto_tree.body:
            if (isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "COMMANDS" for t in stmt.targets)) or (
                isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "COMMANDS" and stmt.value is not None
            ):
                val = stmt.value.args[0] if isinstance(stmt.value, ast.Call) and len(stmt.value.args) == 1 else stmt.value
                assert val is not None
                commands = _extract_string_constants(val)
                break

    server_rel = "ui/control/server.py" if (root / "ui/control/server.py").is_file() else "core/control/server.py"
    if (server_tree := _parse_ast(root, server_rel, parsed_trees)) is not None:
        handlers: dict[str, tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {}

        def _module_classes(rel: str, tree: ast.Module) -> tuple[dict[str, ast.ClassDef], dict[str, str]]:
            cdefs = {s.name: s for s in tree.body if isinstance(s, ast.ClassDef)}
            imported: dict[str, str] = {}
            for s in tree.body:
                if isinstance(s, ast.ImportFrom) and s.module and s.level == 0:
                    mod_rel = s.module.replace(".", "/") + ".py"
                    for alias in s.names:
                        imported[alias.asname or alias.name] = f"{mod_rel}:{alias.name}"
            return cdefs, imported

        def collect_handlers(rel: str, tree: ast.Module, cls_name: str, seen: set[tuple[str, str]]) -> None:
            key = (rel, cls_name)
            if key in seen:
                return
            seen.add(key)
            cdefs, imported = _module_classes(rel, tree)
            if cls_name not in cdefs:
                if cls_name in imported:
                    target_rel, target_cls = imported[cls_name].split(":", 1)
                    if (target_tree := _parse_ast(root, target_rel, parsed_trees)) is not None:
                        collect_handlers(target_rel, target_tree, target_cls, seen)
                return
            cls_node = cdefs[cls_name]
            for stmt in cls_node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("_cmd_"):
                    handlers.setdefault(stmt.name, (rel, stmt))
            for base in cls_node.bases:
                if (bname := _call_target_name(base)):
                    collect_handlers(rel, tree, bname, seen)

        collect_handlers(server_rel, server_tree, "ControlServer", set())
        for handler_name, (h_rel, node) in handlers.items():
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in ("exec", "exec_"):
                    violations.append(_err("ctrl_exec", h_rel, sub.lineno,
                                           f"control command handler '{handler_name}' calls blocking '.{sub.func.attr}()'."))
        for cmd in commands:
            expected = "_cmd_" + cmd.replace(".", "_")
            if expected not in handlers:
                violations.append(_err("ctrl_handler", server_rel, 1,
                                       f"missing handler '{expected}' for protocol command '{cmd}'."))

    if commands and (spec_path := root / "docs" / "AGENT_CONTROL_SPEC.md").is_file():
        spec_text = spec_path.read_text(encoding="utf-8", errors="replace")
        for cmd in commands:
            if not re.search(rf"(?<![A-Za-z0-9_.]){re.escape(cmd)}(?![A-Za-z0-9_.])", spec_text):
                violations.append(_err("ctrl_spec", "docs/AGENT_CONTROL_SPEC.md", 1,
                                       f"protocol command '{cmd}' is not documented in docs/AGENT_CONTROL_SPEC.md."))
    return violations


def _collect_ctor_bindings(node: ast.AST, ctor_names: frozenset[str]) -> set[str]:
    bound: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child, ast.Assign) and isinstance(child.value, ast.Call) and _call_target_name(child.value.func) in ctor_names:
            bound.update(k for tgt in child.targets if (k := _binding_key(tgt)))
        elif isinstance(child, ast.AnnAssign) and isinstance(child.value, ast.Call) and _call_target_name(child.value.func) in ctor_names:
            if (k := _binding_key(child.target)):
                bound.add(k)
        bound.update(_collect_ctor_bindings(child, ctor_names))
    return bound


def _collect_thread_ctor_names(tree: ast.AST) -> frozenset[str]:
    names: set[str] = set(_THREAD_CTORS)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names.update(a.asname or a.name for a in node.names if a.name in _THREAD_CTORS)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name not in names and {_call_target_name(b) for b in node.bases} & names:
                names.add(node.name)
                changed = True
    return frozenset(names)


def _annotation_matches(ann: ast.AST | None, names: frozenset[str]) -> bool:
    if isinstance(ann, ast.Name):
        return ann.id in names
    if isinstance(ann, ast.Attribute):
        return ann.attr in names
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        return ann.value.rsplit(".", 1)[-1] in names
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return _annotation_matches(ann.left, names) or _annotation_matches(ann.right, names)
    if isinstance(ann, ast.Subscript):
        return _annotation_matches(ann.slice, names)
    return isinstance(ann, ast.Tuple) and any(_annotation_matches(elt, names) for elt in ann.elts)


def _classify_expr_kind(expr: ast.AST | None, thread_ctors: frozenset[str], pv: set[str], tv: set[str]) -> str | None:
    if isinstance(expr, ast.Call):
        ctor = _call_target_name(expr.func)
        return "thread" if ctor in thread_ctors else ("proc" if ctor in _PROCESS_CTORS else None)
    if expr is not None and (key := _binding_key(expr)):
        return "thread" if key in tv else ("proc" if key in pv else None)
    return None


def _resolve_int_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -inner if (inner := _resolve_int_literal(node.operand)) is not None else None
    return None


def _is_builtin_exception_subclass(exc_name: str | None, base_cls: type[BaseException]) -> bool:
    if not exc_name:
        return False
    if exc_name in ("ExceptionGroup", "BaseExceptionGroup"):
        return base_cls is BaseException or (exc_name == "ExceptionGroup" and base_cls is Exception)
    exc_cls = getattr(builtins, exc_name, None)
    return isinstance(exc_cls, type) and issubclass(exc_cls, base_cls)


def _raised_exception_name(exc: ast.AST | None) -> str | None:
    if isinstance(exc, ast.Call):
        name = _call_target_name(exc.func) or None
        if name in ("OSError", "IOError", "EnvironmentError", "WindowsError") and len(exc.args) >= 2:
            lit = _resolve_int_literal(exc.args[0])
            attr = _call_target_name(exc.args[0])
            val = getattr(_errno_mod, attr, None) if attr else None
            code = lit if lit is not None else (val if isinstance(val, int) else None)
            if sys.platform == "win32" and len(exc.args) >= 4:
                winerr_arg = exc.args[3]
                if not (isinstance(winerr_arg, ast.Constant) and winerr_arg.value is None):
                    if (winerr := _resolve_int_literal(winerr_arg)) is None:
                        return None
                    try:
                        return type(OSError(code if code is not None else 0, "", None, winerr)).__name__
                    except TypeError:
                        return name
            if code is not None:
                return type(OSError(code, "")).__name__
        if name == "BaseExceptionGroup" and len(exc.args) >= 2 and isinstance(exc.args[1], (ast.List, ast.Tuple)) and exc.args[1].elts:
            if all(_is_builtin_exception_subclass(_raised_exception_name(e), Exception) for e in exc.args[1].elts):
                return "ExceptionGroup"
        return name
    return (_call_target_name(exc) or None) if isinstance(exc, (ast.Name, ast.Attribute)) else None


def _handlers_catch_exception(handlers: list[ast.ExceptHandler], exc_name: str | None) -> bool:
    exc_cls = getattr(builtins, exc_name, None) if exc_name else None
    is_builtin = isinstance(exc_cls, type) and issubclass(exc_cls, BaseException)
    for handler in handlers:
        if handler.type is None:
            return True
        elts = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
        caught = {n for e in elts if (n := _call_target_name(e))}
        if "BaseException" in caught:
            return True
        if exc_name is None:
            continue
        if exc_name in caught or (exc_name == "ExceptionGroup" and ({"Exception", "BaseExceptionGroup"} & caught)):
            return True
        if exc_name in _NON_EXCEPTION_BASE_EXCEPTIONS:
            continue
        if is_builtin and isinstance(exc_cls, type):
            if any(isinstance(c := getattr(builtins, cn, None), type) and issubclass(c, BaseException) and issubclass(exc_cls, c) for cn in caught):
                return True
        elif "Exception" in caught:
            return True
    return False


def _block_always_returns(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ast.Return):
            return True
        if isinstance(st, ast.Raise):
            return False
        if isinstance(st, ast.If) and st.orelse and _block_always_returns(st.body) and _block_always_returns(st.orelse):
            return True
        if isinstance(st, (ast.With, ast.AsyncWith)) and _block_always_returns(st.body):
            return True
        if isinstance(st, ast.Try):
            if st.finalbody and _block_always_returns(st.finalbody):
                return True
            if (_block_always_returns(st.body) or (bool(st.orelse) and _block_always_returns(st.orelse))) and all(_block_always_returns(h.body) for h in st.handlers):
                return True
    return False


def _block_falls_through(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise)):
            return False
        if isinstance(st, ast.If) and st.orelse and not _block_falls_through(st.body) and not _block_falls_through(st.orelse):
            return False
        if isinstance(st, (ast.With, ast.AsyncWith)) and _block_always_returns(st.body):
            return False
        if isinstance(st, ast.Try):
            if st.finalbody and not _block_falls_through(st.finalbody):
                return False
            if not (_block_falls_through(st.body) and (not st.orelse or _block_falls_through(st.orelse))) and not any(_block_falls_through(h.body) for h in st.handlers):
                return False
    return True


def _apply_binding(key: str | None, kind: str | None, pv: set[str], tv: set[str]) -> None:
    if key and kind:
        (tv if kind == "thread" else pv).add(key)
        (pv if kind == "thread" else tv).discard(key)


_ReturnExits = list[tuple[set[str], set[str]]]
_RaiseExits = list[tuple[set[str], set[str], str | None]]


class _TerminateAnalyzer:
    def __init__(self, rel: str, thread_ctors: frozenset[str]) -> None:
        self.rel, self.thread_ctors = rel, thread_ctors
        self.in_qp = self.in_th = False
        self.violations: list[Violation] = []

    def inspect_expr(self, expr: ast.AST | None, pv: set[str], tv: set[str], emit: bool) -> None:
        if expr is None or not emit:
            return
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "terminate":
            recv = expr.func.value
            key, leaf = _binding_key(recv) or "", _call_target_name(recv)
            is_known_thread = (bool(key) and key in tv) or (leaf == "self" and self.in_th)
            allowed = not is_known_thread and (
                (leaf == "self" and self.in_qp) or (leaf in _PROCESS_TERMINATE_NAMES) or (bool(key) and key in pv)
            )
            if not allowed:
                self.violations.append(_err("qthread_term", self.rel, expr.lineno,
                                            f"calls '{ast.unparse(expr.func)}()' which may forcefully terminate a QThread or worker."))
        for child in ast.iter_child_nodes(expr):
            self.inspect_expr(child, pv, tv, emit)

    def walk_block(
        self, stmts: list[ast.stmt], pv: set[str], tv: set[str], emit: bool = True,
        ret: _ReturnExits | None = None, exc: _RaiseExits | None = None,
        ever: tuple[set[str], set[str]] | None = None,
    ) -> tuple[set[str], set[str]]:
        cur_p, cur_t = set(pv), set(tv)
        for st in stmts:
            cur_p, cur_t = self.walk_stmt(st, cur_p, cur_t, emit, ret, exc)
            if ever is not None and _block_falls_through([st]):
                ever[0].update(cur_p)
                ever[1].update(cur_t)
        return cur_p, cur_t

    def _fn_vars(self, fn: ast.FunctionDef | ast.AsyncFunctionDef, pv: set[str], tv: set[str]) -> tuple[set[str], set[str]]:
        args = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs,
                *(a for a in (fn.args.vararg, fn.args.kwarg) if a is not None)]
        p_t = {a.arg for a in args if _annotation_matches(a.annotation, self.thread_ctors)}
        p_p = {a.arg for a in args if _annotation_matches(a.annotation, _PROCESS_CTORS)} - p_t
        return (set(pv) | p_p) - p_t, (set(tv) | p_t) - p_p

    def _ann_kind(self, ann: ast.AST, val: ast.AST | None, pv: set[str], tv: set[str]) -> str | None:
        if (kind := _classify_expr_kind(val, self.thread_ctors, pv, tv)) is not None:
            return kind
        return "thread" if _annotation_matches(ann, self.thread_ctors) else ("proc" if _annotation_matches(ann, _PROCESS_CTORS) else None)

    def walk_stmt(
        self, stmt: ast.stmt, pv: set[str], tv: set[str], emit: bool = True,
        ret: _ReturnExits | None = None, exc: _RaiseExits | None = None,
    ) -> tuple[set[str], set[str]]:
        if isinstance(stmt, ast.ClassDef):
            if not emit:
                return pv, tv
            bases = {_call_target_name(b) for b in stmt.bases}
            saved = (self.in_qp, self.in_th)
            self.in_qp, self.in_th = "QProcess" in bases, bool(bases & self.thread_ctors)
            try:
                cls_p, cls_t = set(pv), set(tv)
                for item in stmt.body:
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        _apply_binding(f"self.{item.target.id}", self._ann_kind(item.annotation, item.value, cls_p, cls_t), cls_p, cls_t)
                    elif isinstance(item, ast.Assign) and (kind := _classify_expr_kind(item.value, self.thread_ctors, cls_p, cls_t)):
                        for tgt in item.targets:
                            if isinstance(tgt, ast.Name):
                                _apply_binding(f"self.{tgt.id}", kind, cls_p, cls_t)
                m_th: set[str] = set()
                m_pr: set[str] = set()
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        early: _ReturnExits = []
                        end_p, end_t = self.walk_block(item.body, *self._fn_vars(item, cls_p, cls_t), False, early)
                        for ex_p, ex_t in [*early, *(([(end_p, end_t)]) if _block_falls_through(item.body) else [])]:
                            m_th.update(k for k in ex_t if k.startswith("self."))
                            m_pr.update(k for k in ex_p if k.startswith("self."))
                cls_t |= m_th
                self.walk_block(stmt.body, (cls_p | m_pr) - cls_t, cls_t)
            finally:
                self.in_qp, self.in_th = saved
            return pv, tv

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if emit:
                self.walk_block(stmt.body, *self._fn_vars(stmt, pv, tv))
            return pv, tv

        if isinstance(stmt, ast.Return):
            self.inspect_expr(stmt.value, pv, tv, emit)
            if ret is not None:
                ret.append((set(pv), set(tv)))
            return pv, tv

        if isinstance(stmt, ast.Raise):
            self.inspect_expr(stmt.exc, pv, tv, emit)
            self.inspect_expr(stmt.cause, pv, tv, emit)
            if exc is not None:
                exc.append((set(pv), set(tv), _raised_exception_name(stmt.exc)))
            return pv, tv

        if isinstance(stmt, ast.Assign):
            self.inspect_expr(stmt.value, pv, tv, emit)
            kind = _classify_expr_kind(stmt.value, self.thread_ctors, pv, tv)
            for tgt in stmt.targets:
                self.inspect_expr(tgt, pv, tv, emit)
                if (key := _binding_key(tgt)):
                    if kind:
                        _apply_binding(key, kind, pv, tv)
                    else:
                        pv.discard(key)
                        tv.discard(key)
            return pv, tv

        if isinstance(stmt, ast.AnnAssign):
            self.inspect_expr(stmt.value, pv, tv, emit)
            self.inspect_expr(stmt.target, pv, tv, emit)
            if (key := _binding_key(stmt.target)):
                if (kind := self._ann_kind(stmt.annotation, stmt.value, pv, tv)):
                    _apply_binding(key, kind, pv, tv)
                elif stmt.value is not None:
                    pv.discard(key)
                    tv.discard(key)
            return pv, tv

        if isinstance(stmt, ast.If):
            self.inspect_expr(stmt.test, pv, tv, emit)
            b_p, b_t = self.walk_block(stmt.body, pv, tv, emit, ret, exc)
            e_p, e_t = self.walk_block(stmt.orelse, pv, tv, emit, ret, exc)
            bf, ef = _block_falls_through(stmt.body), _block_falls_through(stmt.orelse)
            if bf and ef:
                return (b_p | e_p) - (b_t | e_t), b_t | e_t
            return (b_p, b_t) if bf else ((e_p, e_t) if ef else (pv, tv))

        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            for expr in ((stmt.iter, stmt.target) if isinstance(stmt, (ast.For, ast.AsyncFor)) else (stmt.test,)):
                self.inspect_expr(expr, pv, tv, emit)
            b_p, b_t = self.walk_block(stmt.body, pv, tv, emit, ret, exc)
            e_p, e_t = self.walk_block(stmt.orelse, b_p, b_t, emit, ret, exc)
            mt = tv | b_t | e_t
            return (pv | b_p | e_p) - mt, mt

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            cur_p, cur_t = set(pv), set(tv)
            for with_item in stmt.items:
                self.inspect_expr(with_item.context_expr, cur_p, cur_t, emit)
                if with_item.optional_vars is not None:
                    kind = _classify_expr_kind(with_item.context_expr, self.thread_ctors, cur_p, cur_t)
                    _apply_binding(_binding_key(with_item.optional_vars), kind, cur_p, cur_t)
            return self.walk_block(stmt.body, cur_p, cur_t, emit, ret, exc)

        if isinstance(stmt, ast.Try):
            inner_ret: _ReturnExits | None = [] if stmt.finalbody else ret
            try_raises: _RaiseExits = []
            try_ever_p, try_ever_t = set(pv), set(tv)
            b_p, b_t = self.walk_block(stmt.body, pv, tv, emit, inner_ret, try_raises, (try_ever_p, try_ever_t))
            for rz_p, rz_t, _ in try_raises:
                try_ever_p |= rz_p
                try_ever_t |= rz_t
            h_in_t = set(try_ever_t)
            h_in_p = try_ever_p - h_in_t
            any_p, any_t = set(try_ever_p), set(try_ever_t)
            after_p: set[str] = set()
            after_t: set[str] = set()
            after_raises: _RaiseExits = []
            reachable: list[tuple[set[str], set[str]]] = []
            if stmt.orelse:
                o_p, o_t = self.walk_block(stmt.orelse, b_p, b_t, emit, inner_ret, after_raises, (after_p, after_t))
                any_p |= after_p
                any_t |= after_t
                if _block_falls_through(stmt.body) and _block_falls_through(stmt.orelse):
                    reachable.append((o_p, o_t))
            elif _block_falls_through(stmt.body):
                reachable.append((b_p, b_t))
            for handler in stmt.handlers:
                hp_ever, ht_ever = set(after_p), set(after_t)
                hp, ht = self.walk_block(handler.body, h_in_p, h_in_t, emit, inner_ret, after_raises, (hp_ever, ht_ever))
                after_p |= hp_ever
                after_t |= ht_ever
                any_p |= hp_ever
                any_t |= ht_ever
                if _block_falls_through(handler.body):
                    reachable.append((hp, ht))
            for rz_p, rz_t, _ in after_raises:
                any_p |= rz_p
                any_t |= rz_t
                after_p |= rz_p
                after_t |= rz_t
            escaping = [(p, t, e) for p, t, e in try_raises if not _handlers_catch_exception(stmt.handlers, e)]
            post_t = set().union(*(t for _, t in reachable)) if reachable else set(b_t)
            post_p = (set().union(*(p for p, _ in reachable)) - post_t) if reachable else set(b_p)
            if stmt.finalbody:
                fin_t = post_t | any_t | (set().union(*(rt for _, rt in inner_ret)) if inner_ret else set())
                fin_p = (set(post_p) | any_p | (set().union(*(rp for rp, _ in inner_ret)) if inner_ret else set())) - fin_t
                if emit:
                    self.walk_block(stmt.finalbody, fin_p, fin_t, True, None, exc)
                fin_falls = _block_falls_through(stmt.finalbody)
                if ret is not None and inner_ret is not None:
                    for rp, rt in inner_ret:
                        rpp, rpt = self.walk_block(stmt.finalbody, rp, rt, False, ret, None)
                        if fin_falls:
                            ret.append((rpp, rpt))
                if exc is not None:
                    props: _RaiseExits = [*escaping]
                    if not stmt.handlers:
                        props.append((try_ever_p - try_ever_t, set(try_ever_t), None))
                    props.extend(after_raises)
                    if after_p or after_t:
                        props.append((after_p - after_t, set(after_t), None))
                    seen_prop: set[tuple[frozenset[str], frozenset[str], str | None]] = set()
                    for rzp, rzt, rze in props:
                        sig = (frozenset(rzp), frozenset(rzt), rze)
                        if sig not in seen_prop:
                            seen_prop.add(sig)
                            rpp, rpt = self.walk_block(stmt.finalbody, rzp, rzt, False, ret, exc)
                            if fin_falls:
                                exc.append((rpp, rpt, rze))
                if reachable:
                    return self.walk_block(stmt.finalbody, post_p, post_t, False, ret, None)
                if ret is not None and not inner_ret:
                    self.walk_block(stmt.finalbody, fin_p, fin_t, False, ret, None)
                return post_p, post_t
            if exc is not None:
                exc.extend(escaping)
                exc.extend(after_raises)
            return post_p, post_t

        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                pv, tv = self.walk_stmt(child, pv, tv, emit, ret, exc)
            else:
                self.inspect_expr(child, pv, tv, emit)
        return pv, tv


def _collect_logging_import_bindings(node: ast.AST) -> tuple[set[str], set[str]]:
    mods: set[str] = set()
    factories: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child, ast.Import):
            mods.update(a.asname or a.name for a in child.names if a.name == "logging")
        elif isinstance(child, ast.ImportFrom):
            factories.update(a.asname or a.name for a in child.names if a.name in _LOGGER_FACTORY_NAMES)
        sub_m, sub_f = _collect_logging_import_bindings(child)
        mods.update(sub_m)
        factories.update(sub_f)
    return mods, factories


def _check_logger_exception_scope(rel: str, tree: ast.AST) -> list[Violation]:
    violations: list[Violation] = []

    def is_logger(node: ast.AST, lvars: set[str], fnames: frozenset[str]) -> bool:
        if isinstance(node, ast.Name):
            return node.id in _LOGGER_NAMES or node.id in lvars
        if isinstance(node, ast.Attribute):
            return (bool(k := _binding_key(node)) and k in lvars) or node.attr in _LOGGER_NAMES
        return isinstance(node, ast.Call) and _call_target_name(node.func) in fnames

    def walk(node: ast.AST, lvars: set[str], fnames: frozenset[str], in_except: bool) -> None:
        if isinstance(node, ast.ExceptHandler):
            for child in node.body:
                walk(child, lvars, fnames, True)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            mod_aliases, extra_f = _collect_logging_import_bindings(node)
            factories = fnames | extra_f
            vars_ = set(lvars) | mod_aliases | _collect_ctor_bindings(node, factories)
            if isinstance(node, ast.ClassDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call) and _call_target_name(sub.value.func) in factories:
                        vars_.update(k for t in sub.targets if (k := _binding_key(t)) and k.startswith("self."))
            for child in node.body:
                walk(child, vars_, factories, False)
            return
        if isinstance(node, ast.Lambda):
            walk(node.body, lvars, fnames, False)
            return
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "exception" and not in_except and is_logger(node.func.value, lvars, fnames)):
            violations.append(_err("log_exc", rel, node.lineno,
                                   f"calls '{ast.unparse(node.func)}(...)' outside an except handler."))
        for child_node in ast.iter_child_nodes(node):
            walk(child_node, lvars, fnames, in_except)

    top_m, top_f = _collect_logging_import_bindings(tree)
    factories = _LOGGER_FACTORY_NAMES | top_f
    walk(tree, top_m | _collect_ctor_bindings(tree, factories), factories, False)
    return violations


def _extract_dict_string_keys(node: ast.AST) -> set[str]:
    return {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)} if isinstance(node, ast.Dict) else set()


def _add_overlay_topics(keys: set[str] | dict[str, object], target: set[str]) -> None:
    for k in keys:
        if k.startswith("ctx_help_") and k.endswith("_title"):
            topic = k[len("ctx_help_"):-len("_title")]
            if topic and f"ctx_help_{topic}_body" in keys:
                target.add(topic)


def _check_context_help_topics(root: Path, parsed_trees: dict[str, tuple[str, ast.Module]]) -> list[Violation]:
    if (tree := _parse_ast(root, "locales/context_help_i18n.py", parsed_trees)) is None:
        return []
    en_topics: set[str] = set()
    zh_topics: set[str] = set()
    for stmt in tree.body:
        name = stmt.target.id if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) else (
            stmt.targets[0].id if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) else None
        )
        val = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
        if name in ("_EN_TOPICS", "_ZH_TOPICS") and val is not None:
            (en_topics if name == "_EN_TOPICS" else zh_topics).update(_extract_dict_string_keys(val))

    if (not en_topics or not zh_topics) and (ctx_json := root / "locales" / "catalog" / "context_help.json").is_file():
        try:
            data = _load_json_dict(ctx_json)
            en_topics.update(data.get("en_topics", ()))
            zh_topics.update(data.get("zh_topics", ()))
        except (OSError, ValueError, TypeError):
            pass
    if (feat_json := root / "locales" / "catalog" / "features.json").is_file():
        try:
            for section in _load_json_dict(feat_json).values():
                if isinstance(section, dict):
                    for lang, target in (("en", en_topics), ("zh", zh_topics)):
                        if isinstance(tbl := section.get(lang), dict):
                            _add_overlay_topics(tbl, target)
        except (OSError, ValueError, TypeError):
            pass
    if (locales_dir := root / "locales").is_dir():
        for overlay in sorted(locales_dir.glob("*_i18n.py")):
            if overlay.name == "context_help_i18n.py":
                continue
            ov_rel = f"locales/{overlay.name}"
            if ov_rel not in parsed_trees or "ctx_help_" not in parsed_trees[ov_rel][0]:
                continue
            for stmt in parsed_trees[ov_rel][1].body:
                val = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
                if isinstance(val, ast.Dict):
                    for lang_node, inner in zip(val.keys, val.values):
                        if isinstance(lang_node, ast.Constant) and lang_node.value in ("en", "zh"):
                            _add_overlay_topics(_extract_dict_string_keys(inner), en_topics if lang_node.value == "en" else zh_topics)

    violations: list[Violation] = []
    for rel, (src, mod_tree) in parsed_trees.items():
        top_pkg = "" if "/" not in rel else rel.split("/", 1)[0]
        if not ((rel in _CONTEXT_HELP_ROOT_FILES or top_pkg in _CONTEXT_HELP_DIRS) and "register_help_target" in src):
            continue
        for node in ast.walk(mod_tree):
            if not (isinstance(node, ast.Call) and _call_target_name(node.func) == "register_help_target"):
                continue
            topic_node = node.args[1] if len(node.args) >= 2 else next((kw.value for kw in node.keywords if kw.arg in ("topic_id", "topic")), None)
            if not (isinstance(topic_node, ast.Constant) and isinstance(topic_node.value, str)):
                continue
            topic = topic_node.value
            if not topic or topic in _BUILTIN_HELP_TOPICS or topic.startswith("param:"):
                continue
            if (missing := [t for t, s in (("_EN_TOPICS", en_topics), ("_ZH_TOPICS", zh_topics)) if topic not in s]):
                violations.append(_err("ctx_help", rel, node.lineno,
                                       f"register_help_target topic '{topic}' is missing from {', '.join(missing)} in locales/context_help_i18n.py."))
    return violations


_FILE_LINE_BUDGET = 1500  # default per-file ceiling; baselined files ratchet down only
_CPP_FILE_LINE_BUDGET = 2000  # default per-file ceiling for cpp/*.cpp & cpp/*.hpp; baselined files ratchet down only
_CPP_BUDGET_SUFFIXES = frozenset({".cpp", ".hpp", ".h", ".cc", ".cxx"})
_LINE_BUDGET_CEILINGS = {
    "file_line_budgets": _FILE_LINE_BUDGET,
    "cpp_file_line_budgets": _CPP_FILE_LINE_BUDGET,
}
_NEW_MODULE_LINE_CAP = 700  # hard ceiling for brand-new Python modules outside tests/ and locales/
_NEW_MODULE_EXEMPT_DIRS = frozenset({"tests", "locales"})
_BASE_REF_CANDIDATES = ("origin/main", "origin/master", "main", "master", "HEAD")


def _collect_cpp_line_counts(root: Path) -> dict[str, int]:
    """Return line counts for C++ source and header files under cpp/."""
    cpp_dir = root / "cpp"
    if not cpp_dir.is_dir():
        return {}
    counts: dict[str, int] = {}
    for path in sorted(cpp_dir.rglob("*")):
        if path.is_file() and path.suffix in _CPP_BUDGET_SUFFIXES:
            rel = path.relative_to(root).as_posix()
            counts[rel] = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
    return counts


def _is_lock_context_expr(expr: ast.AST) -> bool:
    """True when a with-item context expression names or constructs a lock."""
    if isinstance(expr, ast.Call):
        expr = expr.func
    if isinstance(expr, ast.Attribute):
        return "lock" in expr.attr.lower()
    return isinstance(expr, ast.Name) and "lock" in expr.id.lower()


def _is_serialized_decode_call(node: ast.AST, cv2_mods: set[str]) -> bool:
    fn = node.func if isinstance(node, ast.Call) else None
    if fn is None:
        return False
    if isinstance(fn, ast.Attribute):
        if fn.attr == "imdecode":
            return isinstance(fn.value, ast.Name) and fn.value.id in cv2_mods
        return fn.attr in LOCK_SERIALIZE_CALLS
    return isinstance(fn, ast.Name) and fn.id in LOCK_SERIALIZE_CALLS


def _lock_body_call_lines(stmts: list[ast.stmt], cv2_mods: set[str]) -> set[int]:
    """Lines of hot decode/resolve calls executed directly inside a with-lock body.

    Nested function, class, and lambda bodies are skipped: the lock only
    serializes whatever runs under it directly, not code merely defined there.
    """
    lines: set[int] = set()

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.Call) and _is_serialized_decode_call(node, cv2_mods):
            lines.add(node.lineno)
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                visit(child)

    for stmt in stmts:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            visit(stmt)
    return lines


def _lock_serialized_decode_lines(tree: ast.Module, cv2_mods: set[str]) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)) and any(_is_lock_context_expr(item.context_expr) for item in node.items):
            lines.update(_lock_body_call_lines(node.body, cv2_mods))
    return lines


def _git_nul_names(root: Path, *args: str) -> list[str] | None:
    """Run git in *root*, returning NUL-separated output names, or None when git fails."""
    try:
        proc = subprocess.run(("git", *args), cwd=root, capture_output=True)
    except OSError:
        return None
    if proc.returncode != 0:
        return None
    return [name for name in proc.stdout.decode("utf-8", errors="surrogateescape").split("\x00") if name]


def _added_python_files(root: Path) -> set[str] | None:
    """Repo-relative .py paths added versus the base ref, plus untracked files.

    Returns None when *root* is not inside a Git work tree, letting callers skip
    the new-module size rule instead of guessing which files are new.
    """
    if _git_nul_names(root, "rev-parse", "--is-inside-work-tree") is None:
        return None
    added: set[str] = set()
    for ref in _BASE_REF_CANDIDATES:
        if _git_nul_names(root, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}") is not None:
            added.update(_git_nul_names(root, "diff", "--name-only", "-z", "--diff-filter=A", ref, "--") or ())
            break
    added.update(_git_nul_names(root, "ls-files", "--others", "--exclude-standard", "-z") or ())
    return {name for name in added if name.endswith(".py")}


def _new_module_size_violations(root: Path, new_files: set[str] | None) -> list[Violation]:
    """OF-ARCH-007: brand-new Python modules outside tests/ and locales/ stay small."""
    added = _added_python_files(root) if new_files is None else new_files
    violations: list[Violation] = []
    for rel in sorted(added or ()):
        if any(part in _NEW_MODULE_EXEMPT_DIRS for part in Path(rel).parts[:-1]):
            continue
        path = root / rel
        if not path.is_file():
            continue
        lines = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        if lines > _NEW_MODULE_LINE_CAP:
            violations.append(_err("new_module_size", rel, 1,
                                   f"brand-new module is {lines} lines, above the {_NEW_MODULE_LINE_CAP}-line cap for new files."))
    return violations


def _scan_repo(root: Path):
    prod_files = [(name, root / name) for name in ROOT_PROD_FILES if (root / name).is_file()]
    for pkg in PROD_DIRS:
        if (pkg_dir := root / pkg).is_dir():
            prod_files.extend((py.relative_to(root).as_posix(), py) for py in sorted(pkg_dir.rglob("*.py")))
    fusion_ids = _load_fusion_ids(root)
    module_graph: dict[str, set[str]] = {}
    parsed_trees: dict[str, tuple[str, ast.Module]] = {}
    violations: list[Violation] = []
    counts: dict[str, dict[str, int]] = {
        k: collections.Counter() for k in (
            "headless_qt_desktop_imports", "hardcoded_algorithm_ids",
            "inline_stylesheets", "hardcoded_ui_hex", "prod_prints", "silent_excepts",
            "unicode_safe_io", "lock_serialized_decode",
        )
    }
    first_lines: dict[tuple[str, str], int] = {}
    line_counts: dict[str, int] = {}

    def record(bucket: str, key: str, line: int) -> None:
        counts[bucket][key] += 1
        first_lines.setdefault((bucket, key), line)

    for rel, path in prod_files:
        src = path.read_text(encoding="utf-8", errors="replace")
        line_counts[rel] = len(src.splitlines())
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            violations.append(_err("syntax", rel, exc.lineno or 1, f"syntax error: {exc.msg}"))
            continue

        top_pkg = "" if "/" not in rel else rel.split("/", 1)[0]
        is_pkg = rel.endswith("/__init__.py")
        mod_name = rel[:-12 if is_pkg else -3].replace("/", ".")
        pkg_parts = mod_name.split(".") if is_pkg else mod_name.split(".")[:-1]
        mod_deps: set[str] = set()
        cv2_mods: set[str] = set()
        cv2_io_funcs: set[str] = set()
        time_mods: set[str] = set()
        sleep_funcs: set[str] = set()

        for lineno, base, targets, is_lazy, imp_node in _walk_imports(tree, pkg_parts):
            if not is_lazy:
                mod_deps.update(targets)
            if rel in STDLIB_ONLY_FILES and (bad := _non_stdlib_imports(imp_node, base)):
                violations.append(_err("stdlib", rel, lineno, f"stdlib-only module imports non-stdlib dependency '{', '.join(bad)}'."))
            if any(t.split(".", 1)[0] in QT_MODULES or t.split(".", 1)[0] in DESKTOP_DIRS for t in ([base] if base else targets) if t):
                if top_pkg == "fusion_methods":
                    violations.append(_err("fusion_qt", rel, lineno, f"fusion_methods module imports '{base or ', '.join(targets)}'."))
                elif top_pkg in HEADLESS_DIRS:
                    record("headless_qt_desktop_imports", rel, lineno)
            if isinstance(imp_node, ast.Import):
                for alias in imp_node.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    if alias.name == "cv2":
                        cv2_mods.add(bound)
                    elif alias.name == "time":
                        time_mods.add(bound)
            elif isinstance(imp_node, ast.ImportFrom):
                if base == "cv2":
                    cv2_io_funcs.update(a.asname or a.name for a in imp_node.names if a.name in ("imread", "imwrite"))
                elif base == "time":
                    sleep_funcs.update(a.asname or a.name for a in imp_node.names if a.name == "sleep")
                if rel not in QFILEDIALOG_ALLOWLIST and any(a.name == "QFileDialog" for a in imp_node.names):
                    violations.append(_err("qfiledialog", rel, lineno, "imports QFileDialog directly outside utils/file_dialogs.py."))

        parsed_trees[rel] = (src, tree)
        module_graph[mod_name] = mod_deps
        if "terminate" in src:
            analyzer = _TerminateAnalyzer(rel, _collect_thread_ctor_names(tree))
            analyzer.walk_block(tree.body, set(), set())
            violations.extend(analyzer.violations)
        if "exception" in src:
            violations.extend(_check_logger_exception_scope(rel, tree))
        if top_pkg in DESKTOP_DIRS and rel != "ui/styles.py":
            for lineno, line_text in enumerate(src.splitlines(), 1):
                for hx in _HEX_RE.findall(line_text):
                    violations.append(_err("warm_hex", rel, lineno, f"uses hardcoded high-saturation warm color '{hx}'.")) if _is_warm_saturated_hex(hx) else record("hardcoded_ui_hex", rel, lineno)

        check_algo = top_pkg in ALGO_CONSUMER_DIRS or rel in ALGO_CONSUMER_FILES
        in_desktop = top_pkg in DESKTOP_DIRS or rel == "main.py"
        in_unicode_io = (top_pkg in UNICODE_IO_DIRS or rel == "main.py") and rel not in UNICODE_IO_WRAPPERS
        for node in ast.walk(tree):
            if check_algo and isinstance(node, ast.Compare):
                if any(s in fusion_ids for c in (node.left, *node.comparators) for s in _extract_string_constants(c)):
                    record("hardcoded_algorithm_ids", rel, node.lineno)
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    if fn.value.id in cv2_mods and fn.attr in ("imread", "imwrite"):
                        if rel != "utils/image_utils.py":
                            violations.append(_err("cv2_io", rel, node.lineno, f"calls {fn.value.id}.{fn.attr}() directly outside utils/image_utils.py."))
                        if in_unicode_io:
                            record("unicode_safe_io", rel, node.lineno)
                    if in_desktop and fn.value.id in time_mods and fn.attr == "sleep":
                        violations.append(_err("ui_sleep", rel, node.lineno, "calls time.sleep() inside desktop UI/controller code."))
                elif isinstance(fn, ast.Name):
                    if fn.id in cv2_io_funcs:
                        if rel != "utils/image_utils.py":
                            violations.append(_err("cv2_io", rel, node.lineno, f"calls direct cv2.{fn.id}() alias outside utils/image_utils.py."))
                        if in_unicode_io:
                            record("unicode_safe_io", rel, node.lineno)
                    if in_desktop and fn.id in sleep_funcs:
                        violations.append(_err("ui_sleep", rel, node.lineno, "calls sleep() inside desktop UI/controller code."))
                    if fn.id == "print" and rel != "core/cli.py":
                        record("prod_prints", rel, node.lineno)
                if isinstance(fn, ast.Attribute) and fn.attr == "processEvents":
                    violations.append(_err("process_events", rel, node.lineno, "calls processEvents() in production code."))
                if isinstance(fn, ast.Attribute) and fn.attr == "setStyleSheet" and rel != "ui/styles.py" and node.args and _is_inline_qss_expr(node.args[0]):
                    record("inline_stylesheets", rel, node.lineno)
            if rel not in QFILEDIALOG_ALLOWLIST and (
                (isinstance(node, ast.Name) and node.id == "QFileDialog")
                or (isinstance(node, ast.Attribute) and node.attr == "QFileDialog")
            ):
                violations.append(_err("qfiledialog", rel, node.lineno, "references QFileDialog directly outside utils/file_dialogs.py."))
            if (isinstance(node, ast.ExceptHandler) and node.type is not None and "Exception" in ast.unparse(node.type)
                    and len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Return))):
                record("silent_excepts", rel, node.lineno)

        if "lock" in src.lower():
            for lineno in sorted(_lock_serialized_decode_lines(tree, cv2_mods)):
                record("lock_serialized_decode", rel, lineno)

    for scc in _find_top_level_sccs(module_graph):
        violations.append(_err("cycle", scc[0].replace(".", "/") + ".py", 1,
                               f"top-level circular import cycle detected: {' -> '.join(scc)}"))
    violations.extend(_check_feature_map_paths(root))
    violations.extend(_check_cpp_core_no_python(root))
    violations.extend(_check_control_protocol(root, parsed_trees))
    violations.extend(_check_context_help_topics(root, parsed_trees))
    return (prod_files, {b: dict(sorted(c.items())) for b, c in sorted(counts.items())},
            first_lines, line_counts, violations)


_BUCKET_GUIDANCE = {
    "headless_qt_desktop_imports": ("OF-ARCH-001", "adds new Qt or desktop UI import in headless package",
                                    "core/, utils/, and locales/ support the headless PyPI distribution where PyQt6/ui are absent.",
                                    "Keep Qt/UI imports out of headless modules or inject UI callbacks from controllers/."),
    "hardcoded_algorithm_ids": ("OF-ARCH-002", "adds new hardcoded algorithm-ID comparison",
                                "Algorithm behavior flags must live on descriptors in core/algorithms.py, not consumer branches.",
                                "Add a capability field on FusionAlgorithm/RegistrationAlgorithm in core/algorithms.py and query it."),
    "inline_stylesheets": ("OF-UI-001", "adds new inline setStyleSheet() literal outside ui/styles.py",
                           "Inline stylesheets diverge across Light, Dark, and Neutral Gray themes.",
                           "Reuse shared styles from ui/styles.py (e.g. panelToggle, secondaryButton) and utils/design_tokens.py."),
    "hardcoded_ui_hex": ("OF-UI-001", "adds new hardcoded hex color outside ui/styles.py & utils/design_tokens.py",
                         "Raw hex literals bypass OpenFocus theme switching and palette contrast guarantees.",
                         "Read colors via utils.design_tokens.palette(styles.CURRENT_THEME) instead."),
    "prod_prints": ("OF-CONC-001", "adds new print() call outside core/cli.py",
                    "Windows GUI builds have no console stdout and bypass structured diagnostic logging.",
                    "Use get_logger(__name__) from utils.logging_setup instead of print()."),
    "silent_excepts": ("OF-CONC-001", "adds new silent 'except Exception: pass/return' block",
                       "Silently swallowing broad exceptions hides real I/O, image corruption, and worker failures.",
                       "Catch specific exception types or log explicitly via logger.debug(..., exc_info=True)."),
    "unicode_safe_io": ("OF-ARCH-005", "adds new direct cv2.imread()/cv2.imwrite() call in product code",
                        "OpenCV imread/imwrite fail silently on non-ASCII (CJK) Windows paths, dropping frames without an error.",
                        "Read and write through the Unicode-safe wrappers: utils.image_utils.imread_unicode()/imwrite_auto() or np.fromfile + cv2.imdecode/cv2.imencode."),
    "lock_serialized_decode": ("OF-ARCH-006", "adds new lock-wrapped cv2.imdecode/resolve_frame/ensure_display_preview block",
                               "A lock held across decode/resize serializes every parallel worker onto a single thread.",
                               "Shrink the critical section to cache/metadata bookkeeping and run decode/resize outside the lock."),
    "file_line_budgets": ("OF-ARCH-004", "grows a file past its line budget",
                          "Oversized single files hide cohesive seams from agents and reviewers; each budget ratchets down as monoliths split.",
                          "Split the file along a cohesive seam, then ratchet the budget down to the new size."),
    "cpp_file_line_budgets": ("OF-CPP-002", "grows a C++ file past its line budget",
                              "Oversized C++ translation units slow incremental builds and obscure cohesive kernel seams; each budget ratchets down as monoliths split.",
                              "Split the C++ file along a cohesive domain boundary (e.g. separate *_py.cpp bindings or domain SIMD/kernel TU), then ratchet the budget down."),
}


def run_check(root: Path, baseline_path: Path | None = None, *, new_files: set[str] | None = None) -> tuple[int, list[Violation]]:
    prod_files, current, first_lines, line_counts, violations = _scan_repo(root)
    working = _load_json_dict(root / "tools" / "arch_baseline.json")
    baseline = _load_json_dict(baseline_path if baseline_path is not None else (root / "tools" / "arch_baseline.json"))
    for bucket, cur_map in current.items():
        # A bucket the comparison baseline predates entirely (first introduction of a rule)
        # seeds from the working tree baseline; the ratchet check then locks it going forward.
        base_map = baseline[bucket] if bucket in baseline else working.get(bucket, {})
        rule_id, summary_prefix, why, fix = _BUCKET_GUIDANCE[bucket]
        for rel, cur_count in cur_map.items():
            if (base_count := base_map.get(rel)) is not None and cur_count > int(base_count):
                violations.append(Violation(rule_id, rel, first_lines.get((bucket, rel), 1),
                                            f"{summary_prefix} ({cur_count} found > baseline {base_count}).", why, fix))
        # Files new to the baseline are migration-neutral: they may appear as long as
        # the bucket total does not grow (counts moving between files during a split).
        fresh = sorted(rel for rel in cur_map if rel not in base_map)
        if fresh and sum(cur_map.values()) > sum(int(c) for c in base_map.values()):
            violations.append(Violation(rule_id, fresh[0], first_lines.get((bucket, fresh[0]), 1),
                                        f"{summary_prefix} ({len(fresh)} new file entries grow the bucket beyond the baseline total).",
                                        why, fix))
    # Line budgets live in the working tree's own baseline (they seed once and ratchet
    # down); the comparison baseline may predate the bucket entirely.
    budget_map = working.get("file_line_budgets", {})
    budget_rule, budget_prefix, budget_why, budget_fix = _BUCKET_GUIDANCE["file_line_budgets"]
    for rel, lines in line_counts.items():
        if lines > (allowed := int(budget_map.get(rel, _FILE_LINE_BUDGET))):
            violations.append(Violation(budget_rule, rel, 1,
                                        f"{budget_prefix} ({lines} lines > budget {allowed}).", budget_why, budget_fix))
    cpp_budget_map = working.get("cpp_file_line_budgets", {})
    cpp_rule, cpp_prefix, cpp_why, cpp_fix = _BUCKET_GUIDANCE["cpp_file_line_budgets"]
    for rel, lines in _collect_cpp_line_counts(root).items():
        if lines > (allowed := int(cpp_budget_map.get(rel, _CPP_FILE_LINE_BUDGET))):
            violations.append(Violation(cpp_rule, rel, 1,
                                        f"{cpp_prefix} ({lines} lines > budget {allowed}).", cpp_why, cpp_fix))
    violations.extend(_new_module_size_violations(root, new_files))
    violations.sort(key=lambda v: (v.rule_id, v.path, v.line))
    return len(prod_files), violations


def check_baseline_ratchet(old_baseline_path: Path, new_baseline_path: Path) -> list[Violation]:
    """Ensure tools/arch_baseline.json never increases counts or adds new exempt files.

    A file absent from the old baseline may appear when the bucket total stays
    put, so counts can migrate between files during a split. A bucket absent
    from the old baseline seeds once (first introduction of a rule) and is
    ratcheted from then on. The line-budget buckets seed per file instead:
    existing budgets only ratchet down, and a fresh anchor may only sit at or
    below the default ceiling (tightening only).
    """
    old_data, new_data = _load_json_dict(old_baseline_path), _load_json_dict(new_baseline_path)
    violations: list[Violation] = []
    for bucket, new_map in new_data.items():
        old_map = old_data.get(bucket, {})
        if bucket not in old_data:
            continue  # a brand-new bucket seeds once (rule introduction), then ratchets
        for rel, new_count in new_map.items():
            if (old_count := old_map.get(rel)) is not None and int(new_count) > int(old_count):
                violations.append(_err("ratchet", rel, 0, f"baseline '{bucket}' inflated from {old_count} to {new_count}."))
        fresh = sorted(rel for rel in new_map if rel not in old_map)
        if bucket in _LINE_BUDGET_CEILINGS:
            ceiling = _LINE_BUDGET_CEILINGS[bucket]
            loose = [rel for rel in fresh if int(new_map[rel]) > ceiling]
            if loose:
                violations.append(_err("ratchet", loose[0], 0,
                                       f"baseline '{bucket}' anchored {len(loose)} new files above the {ceiling}-line default ceiling."))
        elif fresh and sum(int(c) for c in new_map.values()) > sum(int(c) for c in old_map.values()):
            violations.append(_err("ratchet", fresh[0], 0,
                                   f"baseline '{bucket}' grew through {len(fresh)} new file entries beyond the old total."))
    violations.sort(key=lambda v: (v.rule_id, v.path, v.summary))
    return violations


def _emit_report(violations: list[Violation], as_json: bool, ok_msg: str, fail_msg: str, extra: dict[str, object]) -> int:
    if as_json:
        print(json.dumps({"status": "pass" if not violations else "fail", **extra,
                          "violation_count": len(violations), "violations": [v.to_dict() for v in violations]}, indent=2))
    elif not violations:
        print(ok_msg)
    else:
        print("\n\n".join(v.format_text() for v in violations) + f"\n\n{fail_msg}")
    return 0 if not violations else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OpenFocus architecture and guardrail checks.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root to inspect.")
    parser.add_argument("--baseline", type=Path, default=None, help="Path to baseline JSON file.")
    parser.add_argument("--write-baseline", action="store_true", help="Write current ratchet baseline JSON and exit.")
    parser.add_argument("--check-baseline-ratchet", type=Path, default=None,
                        help="Verify root's tools/arch_baseline.json did not inflate relative to this base baseline JSON.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)
    t0, root = time.perf_counter(), args.root.resolve()
    bpath = args.baseline.resolve() if args.baseline else (root / "tools" / "arch_baseline.json")
    if args.write_baseline:
        prod_files, current, _, line_counts, violations = _scan_repo(root)
        existing_all = _load_json_dict(bpath)
        existing = existing_all.get("file_line_budgets", {})
        budgets = {rel: lines for rel, lines in sorted(line_counts.items())
                   if lines > _FILE_LINE_BUDGET or rel in existing}
        if budgets:
            current = {**current, "file_line_budgets": budgets}
        existing_cpp = existing_all.get("cpp_file_line_budgets", {})
        cpp_counts = _collect_cpp_line_counts(root)
        cpp_budgets = {rel: lines for rel, lines in sorted(cpp_counts.items())
                       if lines > _CPP_FILE_LINE_BUDGET or rel in existing_cpp}
        if cpp_budgets:
            current = {**current, "cpp_file_line_budgets": cpp_budgets}
        bpath.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote baseline to {bpath} ({len(prod_files)} prod files scanned; {len(violations)} zero-tolerance violations).")
        return 1 if violations else 0
    if args.check_baseline_ratchet is not None:
        rv = check_baseline_ratchet(args.check_baseline_ratchet.resolve(), root / "tools" / "arch_baseline.json")
        return _emit_report(rv, args.as_json, "Baseline ratchet check passed: 0 baseline inflations.", "", {})
    checked_files, violations = run_check(root, bpath)
    elapsed_s = round(time.perf_counter() - t0, 3)
    return _emit_report(
        violations, args.as_json,
        f"Architecture check passed: {checked_files} production files checked in {elapsed_s:.2f}s (0 violations).",
        f"Architecture check failed: {len(violations)} violation(s) across {checked_files} files.",
        {"checked_files": checked_files, "elapsed_s": elapsed_s},
    )


if __name__ == "__main__":
    sys.exit(main())
