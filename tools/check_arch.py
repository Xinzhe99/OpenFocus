"""Static architecture, boundary, and anti-pattern guardrails for OpenFocus.

Enforces layer boundaries, single-source-of-truth rules, UI visual token discipline,
Unicode-safe disk I/O, and UI-thread responsiveness using pure Python stdlib AST analysis.
Legacy technical debt is frozen in ``tools/arch_baseline.json`` (ratchet-only: counts may
shrink to zero, never grow) while critical invariants carry zero tolerance.

Usage:
    python tools/check_arch.py
    python tools/check_arch.py --json
    python tools/check_arch.py --write-baseline
    python tools/check_arch.py --check-baseline-ratchet path/to/base_baseline.json
    python tools/check_arch.py --root path/to/repo
"""
from __future__ import annotations

import argparse
import ast
import builtins
import collections
from dataclasses import dataclass
import errno as _errno_mod
import json
from pathlib import Path
import re
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent

PROD_DIRS = (
    "core",
    "fusion_methods",
    "utils",
    "ui",
    "controllers",
    "dialogs",
    "widgets",
    "locales",
)
ROOT_PROD_FILES = ("main.py", "constants.py", "build_identity.py")
DESKTOP_DIRS = frozenset({"ui", "dialogs", "widgets", "controllers"})
HEADLESS_DIRS = frozenset({"core", "utils", "locales"})
QT_MODULES = frozenset({"PyQt6", "PySide6", "PyQt5"})
QFILEDIALOG_ALLOWLIST = frozenset({
    "utils/file_dialogs.py",
    "core/control/server.py",
    "utils/ui_utils.py",
})
ALGO_CONSUMER_DIRS = frozenset({"controllers", "dialogs", "ui", "widgets"})
ALGO_CONSUMER_FILES = frozenset({"main.py", "core/cli.py"})
STDLIB_ONLY_FILES = frozenset({
    "core/algorithms.py",
    "core/control/protocol.py",
    "utils/app_paths.py",
})
STDLIB_ONLY_MODULES = frozenset({
    "core.algorithms",
    "core.control.protocol",
    "utils.app_paths",
})
_PROCESS_TERMINATE_NAMES = frozenset({
    "proc",
    "process",
    "_proc",
    "_process",
    "subproc",
    "subprocess",
    "ffmpeg",
    "worker_proc",
    "child_proc",
    "child_process",
    "popen",
    "_popen",
})
_PROCESS_CTORS = frozenset({"Popen", "Process", "QProcess"})
_THREAD_CTORS = frozenset({"QThread", "Thread"})
_LOGGER_NAMES = frozenset({"logger", "_logger", "log", "_log", "logging"})
_LOGGER_FACTORY_NAMES = frozenset({"get_logger", "getLogger"})
_CONTEXT_HELP_DIRS = frozenset({"ui", "dialogs", "widgets", "controllers"})
_CONTEXT_HELP_ROOT_FILES = frozenset({"main.py"})
_BUILTIN_HELP_TOPICS = frozenset({"widget_tip"})
DEFAULT_FUSION_IDS = frozenset({
    "openfocus_a",
    "openfocus_b",
    "openfocus_c",
    "stackmff",
    "stackmffv2",
    "stackmffv3",
    "stackmffv4",
    "guided_filter",
    "gfgfgf",
    "dct",
    "dtcwt",
})
_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}\b")
_INLINE_CODE_RE = re.compile(r"`([^`\r\n]+)`")
_FEATURE_MAP_FILE_EXTS = (".py", ".md", ".json", ".yml", ".yaml", ".toml", ".ini")
_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_CLI_PREFIXES = frozenset({"python", "python3", "pytest", "ruff", "git", "gh", "pip", "uv", "openfocus"})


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
        return {
            "rule_id": self.rule_id,
            "path": self.path,
            "line": self.line,
            "summary": self.summary,
            "why": self.why,
            "fix": self.fix,
        }


def _is_warm_saturated_hex(hex_code: str) -> bool:
    r = int(hex_code[1:3], 16)
    g = int(hex_code[3:5], 16)
    b = int(hex_code[5:7], 16)
    mx = max(r, g, b)
    mn = min(r, g, b)
    if mx == 0:
        return False
    sat = (mx - mn) / mx
    return sat >= 0.45 and r >= 180 and g >= 90 and b <= 110 and r >= b + 80


def _collect_prod_files(root: Path) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for name in ROOT_PROD_FILES:
        path = root / name
        if path.is_file():
            items.append((name, path))
    for pkg in PROD_DIRS:
        pkg_dir = root / pkg
        if not pkg_dir.is_dir():
            continue
        for py in sorted(pkg_dir.rglob("*.py")):
            items.append((py.relative_to(root).as_posix(), py))
    return items


def _load_fusion_ids(root: Path) -> frozenset[str]:
    algo_path = root / "core" / "algorithms.py"
    if not algo_path.is_file():
        return DEFAULT_FUSION_IDS
    try:
        tree = ast.parse(algo_path.read_text(encoding="utf-8", errors="replace"), filename=str(algo_path))
    except SyntaxError:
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
        vals: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                vals.append(elt.value)
        return vals
    return []


def _is_inline_qss_expr(node: ast.AST) -> bool:
    """Return True only when *node* constructs inline QSS rather than reading a shared helper/variable."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(node.value.strip())
    if isinstance(node, ast.JoinedStr):
        return True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        return _is_inline_qss_expr(node.left) or _is_inline_qss_expr(node.right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "format"
        and _is_inline_qss_expr(node.func.value)
    ):
        return True
    return False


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
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            if len(comp) > 1:
                sccs.append(sorted(comp))

    for mod in sorted(module_graph):
        if mod not in index_map:
            strongconnect(mod)
    return sorted(sccs)


def _resolve_import_from(node: ast.ImportFrom, pkg_parts: list[str]) -> tuple[str, list[str]]:
    if node.level > 0:
        up = node.level - 1
        base_parts = list(pkg_parts[:-up]) if up > 0 else list(pkg_parts)
        if node.module:
            base_parts.extend(node.module.split("."))
        resolved_base = ".".join(base_parts)
    else:
        resolved_base = node.module or ""

    targets: list[str] = []
    if resolved_base:
        targets.append(resolved_base)
    for alias in node.names:
        if alias.name != "*":
            targets.append(f"{resolved_base}.{alias.name}" if resolved_base else alias.name)
    return resolved_base, targets


def _walk_imports(node: ast.AST, pkg_parts: list[str], depth: int = 0):
    for child in ast.iter_child_nodes(node):
        in_fn = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        if isinstance(child, ast.Import):
            for alias in child.names:
                yield child.lineno, alias.name, [alias.name], depth > 0, child
        elif isinstance(child, ast.ImportFrom):
            base, targets = _resolve_import_from(child, pkg_parts)
            yield child.lineno, base, targets, depth > 0, child
        yield from _walk_imports(child, pkg_parts, depth + (1 if in_fn else 0))


def _is_repo_path_token(token: str) -> bool:
    if not token:
        return False
    if "://" in token or "*" in token or "?" in token or token.startswith("-"):
        return False
    if any(ch.isspace() for ch in token):
        first = token.split()[0]
        if first in _CLI_PREFIXES or " --" in token:
            return False
    return "/" in token or "\\" in token or token.endswith(_FEATURE_MAP_FILE_EXTS)


def _check_feature_map_paths(root: Path) -> list[Violation]:
    fmap = root / "docs" / "FEATURE_MAP.md"
    if not fmap.is_file():
        return []
    root_resolved = root.resolve()
    violations: list[Violation] = []
    fence_char: str | None = None
    fence_len = 0
    for lineno, line in enumerate(fmap.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if fence_char is None:
            open_match = _FENCE_OPEN_RE.match(line)
            if open_match:
                marker, info = open_match.group(1), open_match.group(2)
                if marker[0] != "`" or "`" not in info:
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue
        else:
            if re.match(rf"^[ ]{{0,3}}{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                fence_char = None
                fence_len = 0
            continue

        for match in _INLINE_CODE_RE.finditer(line):
            tok = match.group(1).strip()
            if not _is_repo_path_token(tok):
                continue
            is_abs = tok.startswith(("/", "\\")) or bool(_WINDOWS_DRIVE_RE.match(tok)) or Path(tok).is_absolute()
            missing = is_abs
            if not missing:
                rel = tok.rstrip("/\\")
                rel_path = Path(rel)
                if ".." in rel_path.parts or not rel:
                    missing = True
                else:
                    try:
                        candidate = (root_resolved / rel_path).resolve()
                        missing = (not candidate.is_relative_to(root_resolved)) or (not candidate.exists())
                    except OSError:
                        missing = True
            if missing:
                violations.append(Violation(
                    "OF-DOCS-001",
                    "docs/FEATURE_MAP.md",
                    lineno,
                    f"references missing repository path '{tok}'.",
                    "docs/FEATURE_MAP.md is the authoritative repository map; broken paths mislead contributors and AI agents.",
                    "Update or remove the stale path in docs/FEATURE_MAP.md so every mapped file or directory exists inside the repository root.",
                ))
    return violations


def _non_stdlib_imports(imp_node: ast.Import | ast.ImportFrom, base: str) -> list[str]:
    """Return disallowed non-stdlib module names imported by *imp_node*."""
    if isinstance(imp_node, ast.Import):
        top = base.split(".", 1)[0]
        if top in sys.stdlib_module_names or base in STDLIB_ONLY_MODULES:
            return []
        return [base]

    if imp_node.level == 0:
        top = base.split(".", 1)[0]
        if top in sys.stdlib_module_names or base in STDLIB_ONLY_MODULES:
            return []
    elif base in STDLIB_ONLY_MODULES:
        return []

    imported_mods = [f"{base}.{alias.name}" if base else alias.name for alias in imp_node.names]
    bad = [m for m in imported_mods if m not in STDLIB_ONLY_MODULES]
    if not imported_mods:
        return [base or ("." * imp_node.level)]
    return bad


def _extract_command_sequence(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Call) and len(node.args) == 1:
        return _extract_command_sequence(node.args[0])
    return _extract_string_constants(node)


def _check_control_protocol(
    root: Path,
    parsed_trees: dict[str, tuple[str, ast.Module]] | None = None,
) -> list[Violation]:
    proto_path = root / "core" / "control" / "protocol.py"
    server_path = root / "core" / "control" / "server.py"
    spec_path = root / "docs" / "AGENT_CONTROL_SPEC.md"

    violations: list[Violation] = []
    commands: list[str] = []
    proto_tree: ast.Module | None = None
    if parsed_trees is not None and "core/control/protocol.py" in parsed_trees:
        proto_tree = parsed_trees["core/control/protocol.py"][1]
    elif proto_path.is_file():
        try:
            proto_tree = ast.parse(proto_path.read_text(encoding="utf-8", errors="replace"), filename="core/control/protocol.py")
        except SyntaxError:
            proto_tree = None
    if proto_tree is not None:
        for stmt in proto_tree.body:
            if isinstance(stmt, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "COMMANDS" for t in stmt.targets):
                    commands = _extract_command_sequence(stmt.value)
                    break
            elif isinstance(stmt, ast.AnnAssign):
                if isinstance(stmt.target, ast.Name) and stmt.target.id == "COMMANDS" and stmt.value is not None:
                    commands = _extract_command_sequence(stmt.value)
                    break

    server_tree: ast.Module | None = None
    if parsed_trees is not None and "core/control/server.py" in parsed_trees:
        server_tree = parsed_trees["core/control/server.py"][1]
    elif server_path.is_file():
        try:
            server_tree = ast.parse(server_path.read_text(encoding="utf-8", errors="replace"), filename="core/control/server.py")
        except SyntaxError:
            server_tree = None
    if server_tree is not None:
        handlers: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
        class_defs: dict[str, ast.ClassDef] = {
            stmt.name: stmt for stmt in server_tree.body if isinstance(stmt, ast.ClassDef)
        }

        def _collect_server_handlers(cls_name: str, seen: set[str]) -> None:
            if cls_name in seen or cls_name not in class_defs:
                return
            seen.add(cls_name)
            cls_node = class_defs[cls_name]
            for stmt in cls_node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("_cmd_"):
                    handlers.setdefault(stmt.name, stmt)
            for base in cls_node.bases:
                base_name = _call_target_name(base)
                if base_name:
                    _collect_server_handlers(base_name, seen)

        _collect_server_handlers("ControlServer", set())

        for handler_name, node in handlers.items():
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr in ("exec", "exec_")
                ):
                    violations.append(Violation(
                        "OF-CTRL-001",
                        "core/control/server.py",
                        sub.lineno,
                        f"control command handler '{handler_name}' calls blocking '.{sub.func.attr}()'.",
                        "Control commands execute on the GUI thread; calling modal '.exec()' blocks the control socket and deadlocks callers.",
                        "Schedule modal dialogs asynchronously (e.g. QTimer.singleShot / non-blocking show()) and return immediately.",
                    ))
        for cmd in commands:
            expected = "_cmd_" + cmd.replace(".", "_")
            if expected not in handlers:
                violations.append(Violation(
                    "OF-CTRL-001",
                    "core/control/server.py",
                    1,
                    f"missing handler '{expected}' for protocol command '{cmd}'.",
                    "Every command listed in core/control/protocol.py COMMANDS must have a matching ControlServer handler.",
                    f"Implement '{expected}' on ControlServer in core/control/server.py or remove '{cmd}' from COMMANDS.",
                ))

    if commands and spec_path.is_file():
        spec_text = spec_path.read_text(encoding="utf-8", errors="replace")
        for cmd in commands:
            if not re.search(rf"(?<![A-Za-z0-9_.]){re.escape(cmd)}(?![A-Za-z0-9_.])", spec_text):
                violations.append(Violation(
                    "OF-CTRL-001",
                    "docs/AGENT_CONTROL_SPEC.md",
                    1,
                    f"protocol command '{cmd}' is not documented in docs/AGENT_CONTROL_SPEC.md.",
                    "docs/AGENT_CONTROL_SPEC.md defines the public agent control contract and must cover every COMMANDS entry.",
                    f"Document '{cmd}' (arguments and result) in docs/AGENT_CONTROL_SPEC.md.",
                ))

    return violations


def _call_target_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _binding_key(target: ast.AST) -> str | None:
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return f"{target.value.id}.{target.attr}"
    return None


def _collect_ctor_bindings(node: ast.AST, ctor_names: frozenset[str], *, descend_classes: bool = False) -> set[str]:
    bound: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef) and not descend_classes:
            continue
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and not descend_classes:
            continue
        if isinstance(child, ast.Assign) and isinstance(child.value, ast.Call):
            if _call_target_name(child.value.func) in ctor_names:
                for tgt in child.targets:
                    key = _binding_key(tgt)
                    if key:
                        bound.add(key)
        elif isinstance(child, ast.AnnAssign) and isinstance(child.value, ast.Call):
            if _call_target_name(child.value.func) in ctor_names:
                key = _binding_key(child.target)
                if key:
                    bound.add(key)
        bound.update(_collect_ctor_bindings(child, ctor_names, descend_classes=descend_classes))
    return bound


def _collect_thread_ctor_names(tree: ast.AST) -> frozenset[str]:
    names: set[str] = set(_THREAD_CTORS)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _THREAD_CTORS:
                    names.add(alias.asname or alias.name)
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name not in names:
                base_names = {_call_target_name(b) for b in node.bases}
                if base_names & names:
                    names.add(node.name)
                    changed = True
    return frozenset(names)


def _annotation_matches(ann: ast.AST | None, names: frozenset[str]) -> bool:
    if ann is None:
        return False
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
    if isinstance(ann, ast.Tuple):
        return any(_annotation_matches(elt, names) for elt in ann.elts)
    return False


def _collect_annotated_bindings(node: ast.AST, type_names: frozenset[str]) -> set[str]:
    bound: set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        if node.args.vararg is not None:
            args.append(node.args.vararg)
        if node.args.kwarg is not None:
            args.append(node.args.kwarg)
        for arg in args:
            if _annotation_matches(arg.annotation, type_names):
                bound.add(arg.arg)
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child, ast.AnnAssign) and _annotation_matches(child.annotation, type_names):
            key = _binding_key(child.target)
            if key:
                bound.add(key)
        bound.update(_collect_annotated_bindings(child, type_names))
    return bound


def _collect_param_annotated_bindings(node: ast.AST, type_names: frozenset[str]) -> set[str]:
    bound: set[str] = set()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        if node.args.vararg is not None:
            args.append(node.args.vararg)
        if node.args.kwarg is not None:
            args.append(node.args.kwarg)
        for arg in args:
            if _annotation_matches(arg.annotation, type_names):
                bound.add(arg.arg)
    return bound


def _classify_expr_kind(
    expr: ast.AST | None,
    proc_ctors: frozenset[str],
    thread_ctors: frozenset[str],
    proc_vars: set[str],
    thread_vars: set[str],
) -> str | None:
    if expr is None:
        return None
    if isinstance(expr, ast.Call):
        ctor = _call_target_name(expr.func)
        if ctor in thread_ctors:
            return "thread"
        if ctor in proc_ctors:
            return "proc"
        return None
    key = _binding_key(expr)
    if key:
        if key in thread_vars:
            return "thread"
        if key in proc_vars:
            return "proc"
    return None


_NON_EXCEPTION_BASE_EXCEPTIONS = frozenset({
    "BaseException",
    "BaseExceptionGroup",
    "KeyboardInterrupt",
    "SystemExit",
    "GeneratorExit",
})


def _resolve_int_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _resolve_int_literal(node.operand)
        return -inner if inner is not None else None
    return None


def _resolve_errno_code(node: ast.AST) -> int | None:
    lit = _resolve_int_literal(node)
    if lit is not None:
        return lit
    if isinstance(node, ast.Attribute):
        val = getattr(_errno_mod, node.attr, None)
        return val if isinstance(val, int) else None
    if isinstance(node, ast.Name):
        val = getattr(_errno_mod, node.id, None)
        return val if isinstance(val, int) else None
    return None


def _is_builtin_exception_subclass(exc_name: str | None, base_cls: type[BaseException]) -> bool:
    if not exc_name:
        return False
    if exc_name == "ExceptionGroup":
        return base_cls in (Exception, BaseException)
    if exc_name == "BaseExceptionGroup":
        return base_cls is BaseException
    exc_cls = getattr(builtins, exc_name, None)
    return isinstance(exc_cls, type) and issubclass(exc_cls, base_cls)


def _raised_exception_name(exc: ast.AST | None) -> str | None:
    if exc is None:
        return None
    if isinstance(exc, ast.Call):
        name = _call_target_name(exc.func) or None
        if name in ("OSError", "IOError", "EnvironmentError", "WindowsError") and len(exc.args) >= 2:
            code = _resolve_errno_code(exc.args[0])
            if sys.platform == "win32" and len(exc.args) >= 4:
                winerr_arg = exc.args[3]
                if not (isinstance(winerr_arg, ast.Constant) and winerr_arg.value is None):
                    winerr = _resolve_int_literal(winerr_arg)
                    if winerr is None:
                        return None
                    try:
                        return type(OSError(code if code is not None else 0, "", None, winerr)).__name__
                    except TypeError:
                        return name
            if code is not None:
                return type(OSError(code, "")).__name__
        if name == "BaseExceptionGroup" and len(exc.args) >= 2:
            members = exc.args[1]
            if isinstance(members, (ast.List, ast.Tuple)) and members.elts:
                member_names = [_raised_exception_name(elt) for elt in members.elts]
                if all(_is_builtin_exception_subclass(m, Exception) for m in member_names):
                    return "ExceptionGroup"
        return name
    if isinstance(exc, (ast.Name, ast.Attribute)):
        return _call_target_name(exc) or None
    return None


def _handler_caught_names(handler: ast.ExceptHandler) -> frozenset[str] | None:
    if handler.type is None:
        return None
    if isinstance(handler.type, ast.Tuple):
        names = {_call_target_name(elt) for elt in handler.type.elts}
        return frozenset(n for n in names if n)
    name = _call_target_name(handler.type)
    return frozenset({name}) if name else frozenset()


def _handlers_catch_exception(handlers: list[ast.ExceptHandler], exc_name: str | None) -> bool:
    exc_cls = getattr(builtins, exc_name, None) if exc_name else None
    is_builtin_exc = isinstance(exc_cls, type) and issubclass(exc_cls, BaseException)
    for handler in handlers:
        caught = _handler_caught_names(handler)
        if caught is None or "BaseException" in caught:
            return True
        if exc_name is None:
            continue
        if exc_name in caught:
            return True
        if exc_name == "ExceptionGroup" and ({"Exception", "BaseExceptionGroup"} & caught):
            return True
        if exc_name in _NON_EXCEPTION_BASE_EXCEPTIONS:
            continue
        if is_builtin_exc and isinstance(exc_cls, type):
            for c_name in caught:
                c_cls = getattr(builtins, c_name, None)
                if isinstance(c_cls, type) and issubclass(c_cls, BaseException) and issubclass(exc_cls, c_cls):
                    return True
            continue
        if "Exception" in caught:
            return True
    return False


def _check_qthread_terminate(rel: str, tree: ast.AST) -> list[Violation]:
    violations: list[Violation] = []
    thread_ctors = _collect_thread_ctor_names(tree)
    proc_ctors = _PROCESS_CTORS

    def _apply_binding(
        key: str | None,
        kind: str | None,
        proc_vars: set[str],
        thread_vars: set[str],
    ) -> None:
        if not key or not kind:
            return
        if kind == "thread":
            thread_vars.add(key)
            proc_vars.discard(key)
        elif kind == "proc":
            proc_vars.add(key)
            thread_vars.discard(key)

    def _block_always_returns(stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            if isinstance(st, ast.Return):
                return True
            if isinstance(st, ast.Raise):
                return False
            if isinstance(st, ast.If):
                if st.orelse and _block_always_returns(st.body) and _block_always_returns(st.orelse):
                    return True
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                if _block_always_returns(st.body):
                    return True
            elif isinstance(st, ast.Try):
                if st.finalbody and _block_always_returns(st.finalbody):
                    return True
                normal_returns = _block_always_returns(st.body) or (
                    bool(st.orelse) and _block_always_returns(st.orelse)
                )
                handlers_return = all(_block_always_returns(h.body) for h in st.handlers)
                if normal_returns and handlers_return:
                    return True
        return False

    def _block_falls_through(stmts: list[ast.stmt]) -> bool:
        for st in stmts:
            if isinstance(st, (ast.Return, ast.Raise)):
                return False
            if isinstance(st, ast.If):
                if st.orelse and not _block_falls_through(st.body) and not _block_falls_through(st.orelse):
                    return False
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                # Context manager __exit__ may suppress exceptions (e.g. contextlib.suppress),
                # so only an unconditional return prevents falling through a with statement.
                if _block_always_returns(st.body):
                    return False
            elif isinstance(st, ast.Try):
                if st.finalbody and not _block_falls_through(st.finalbody):
                    return False
                normal_falls = _block_falls_through(st.body) and (
                    not st.orelse or _block_falls_through(st.orelse)
                )
                handler_falls = any(_block_falls_through(h.body) for h in st.handlers)
                if not normal_falls and not handler_falls:
                    return False
        return True

    def _inspect_expr(
        expr: ast.AST | None,
        proc_vars: set[str],
        thread_vars: set[str],
        in_qprocess: bool,
        in_thread: bool,
        *,
        emit_violations: bool = True,
    ) -> None:
        if expr is None or not emit_violations:
            return
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute) and expr.func.attr == "terminate":
            recv = expr.func.value
            key = _binding_key(recv) or ""
            leaf = recv.id if isinstance(recv, ast.Name) else (recv.attr if isinstance(recv, ast.Attribute) else "")
            is_known_thread = (bool(key) and key in thread_vars) or (leaf == "self" and in_thread)
            allowed = (
                not is_known_thread
                and (
                    (leaf == "self" and in_qprocess)
                    or (leaf in _PROCESS_TERMINATE_NAMES)
                    or (bool(key) and key in proc_vars)
                )
            )
            if not allowed:
                violations.append(Violation(
                    "OF-CONC-002",
                    rel,
                    expr.lineno,
                    f"calls '{ast.unparse(expr.func)}()' which may forcefully terminate a QThread or worker.",
                    "QThread.terminate() abruptly kills a thread without releasing C++/Qt locks, causing deadlocks and crashes.",
                    "Use cooperative cancellation (cancel flags / requestInterruption() + wait()) or explicitly name subprocess handles (e.g. proc/process/_proc).",
                ))
        for child in ast.iter_child_nodes(expr):
            _inspect_expr(
                child,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )

    def _walk_block(
        stmts: list[ast.stmt],
        proc_vars: set[str],
        thread_vars: set[str],
        in_qprocess: bool,
        in_thread: bool,
        *,
        emit_violations: bool = True,
        return_exits: list[tuple[set[str], set[str]]] | None = None,
        raise_exits: list[tuple[set[str], set[str], str | None]] | None = None,
    ) -> tuple[set[str], set[str]]:
        cur_proc = set(proc_vars)
        cur_thread = set(thread_vars)
        for stmt in stmts:
            cur_proc, cur_thread = _walk_stmt(
                stmt,
                cur_proc,
                cur_thread,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )
        return cur_proc, cur_thread

    def _walk_stmt(
        stmt: ast.stmt,
        proc_vars: set[str],
        thread_vars: set[str],
        in_qprocess: bool,
        in_thread: bool,
        *,
        emit_violations: bool = True,
        return_exits: list[tuple[set[str], set[str]]] | None = None,
        raise_exits: list[tuple[set[str], set[str], str | None]] | None = None,
    ) -> tuple[set[str], set[str]]:
        if isinstance(stmt, ast.ClassDef):
            if not emit_violations:
                return proc_vars, thread_vars
            base_names = {_call_target_name(b) for b in stmt.bases}
            cls_in_qprocess = "QProcess" in base_names
            cls_in_thread = bool(base_names & thread_ctors)
            cls_proc_vars = set(proc_vars)
            cls_thread_vars = set(thread_vars)

            # 1. Direct class-body attribute annotations/assignments (e.g. `process: QThread`).
            for item in stmt.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    attr_key = f"self.{item.target.id}"
                    kind = _classify_expr_kind(item.value, proc_ctors, thread_ctors, cls_proc_vars, cls_thread_vars)
                    if kind is None:
                        if _annotation_matches(item.annotation, thread_ctors):
                            kind = "thread"
                        elif _annotation_matches(item.annotation, proc_ctors):
                            kind = "proc"
                    _apply_binding(attr_key, kind, cls_proc_vars, cls_thread_vars)
                elif isinstance(item, ast.Assign):
                    kind = _classify_expr_kind(item.value, proc_ctors, thread_ctors, cls_proc_vars, cls_thread_vars)
                    if kind:
                        for tgt in item.targets:
                            if isinstance(tgt, ast.Name):
                                _apply_binding(f"self.{tgt.id}", kind, cls_proc_vars, cls_thread_vars)

            # 2. Collect `self.<attr>` exit states across methods using sequential flow analysis.
            # Using method exit states (including early returns) ensures an overwritten temporary
            # QThread binding inside __init__ does not leak to other methods, while any method
            # that exits with a QThread field still preserves that thread binding cross-method.
            method_thread_attrs: set[str] = set()
            method_proc_attrs: set[str] = set()
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    param_thread = _collect_param_annotated_bindings(item, thread_ctors)
                    param_proc = _collect_param_annotated_bindings(item, proc_ctors) - param_thread
                    m_thread = (set(cls_thread_vars) | param_thread) - param_proc
                    m_proc = (set(cls_proc_vars) | param_proc) - param_thread
                    early_returns: list[tuple[set[str], set[str]]] = []
                    end_proc, end_thread = _walk_block(
                        item.body,
                        m_proc,
                        m_thread,
                        cls_in_qprocess,
                        cls_in_thread,
                        emit_violations=False,
                        return_exits=early_returns,
                    )
                    exit_states = list(early_returns)
                    if _block_falls_through(item.body):
                        exit_states.append((end_proc, end_thread))
                    for ex_proc, ex_thread in exit_states:
                        for ex_key in ex_thread:
                            if ex_key.startswith("self."):
                                method_thread_attrs.add(ex_key)
                        for ex_key in ex_proc:
                            if ex_key.startswith("self."):
                                method_proc_attrs.add(ex_key)

            cls_thread_vars |= method_thread_attrs
            cls_proc_vars = (cls_proc_vars | method_proc_attrs) - cls_thread_vars
            _walk_block(stmt.body, cls_proc_vars, cls_thread_vars, cls_in_qprocess, cls_in_thread)
            return proc_vars, thread_vars

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not emit_violations:
                return proc_vars, thread_vars
            param_thread = _collect_param_annotated_bindings(stmt, thread_ctors)
            param_proc = _collect_param_annotated_bindings(stmt, proc_ctors) - param_thread
            fn_thread_vars = (set(thread_vars) | param_thread) - param_proc
            fn_proc_vars = (set(proc_vars) | param_proc) - param_thread
            _walk_block(stmt.body, fn_proc_vars, fn_thread_vars, in_qprocess, in_thread)
            return proc_vars, thread_vars

        if isinstance(stmt, ast.Return):
            _inspect_expr(
                stmt.value,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            if return_exits is not None:
                return_exits.append((set(proc_vars), set(thread_vars)))
            return proc_vars, thread_vars

        if isinstance(stmt, ast.Raise):
            _inspect_expr(
                stmt.exc,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            _inspect_expr(
                stmt.cause,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            if raise_exits is not None:
                raise_exits.append((set(proc_vars), set(thread_vars), _raised_exception_name(stmt.exc)))
            return proc_vars, thread_vars

        if isinstance(stmt, ast.Assign):
            _inspect_expr(
                stmt.value,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            kind = _classify_expr_kind(stmt.value, proc_ctors, thread_ctors, proc_vars, thread_vars)
            for tgt in stmt.targets:
                _inspect_expr(
                    tgt,
                    proc_vars,
                    thread_vars,
                    in_qprocess,
                    in_thread,
                    emit_violations=emit_violations,
                )
                key = _binding_key(tgt)
                if key:
                    if kind:
                        _apply_binding(key, kind, proc_vars, thread_vars)
                    else:
                        proc_vars.discard(key)
                        thread_vars.discard(key)
            return proc_vars, thread_vars

        if isinstance(stmt, ast.AnnAssign):
            _inspect_expr(
                stmt.value,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            _inspect_expr(
                stmt.target,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            key = _binding_key(stmt.target)
            if key:
                kind = _classify_expr_kind(stmt.value, proc_ctors, thread_ctors, proc_vars, thread_vars)
                if kind is None:
                    if _annotation_matches(stmt.annotation, thread_ctors):
                        kind = "thread"
                    elif _annotation_matches(stmt.annotation, proc_ctors):
                        kind = "proc"
                if kind:
                    _apply_binding(key, kind, proc_vars, thread_vars)
                elif stmt.value is not None:
                    proc_vars.discard(key)
                    thread_vars.discard(key)
            return proc_vars, thread_vars

        if isinstance(stmt, ast.If):
            _inspect_expr(
                stmt.test,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            b_proc, b_thread = _walk_block(
                stmt.body,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )
            e_proc, e_thread = _walk_block(
                stmt.orelse,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )
            b_falls = _block_falls_through(stmt.body)
            e_falls = _block_falls_through(stmt.orelse)
            if b_falls and e_falls:
                merged_thread = b_thread | e_thread
                merged_proc = (b_proc | e_proc) - merged_thread
                return merged_proc, merged_thread
            if b_falls:
                return b_proc, b_thread
            if e_falls:
                return e_proc, e_thread
            return proc_vars, thread_vars

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            _inspect_expr(
                stmt.iter,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            _inspect_expr(
                stmt.target,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            b_proc, b_thread = _walk_block(
                stmt.body,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )
            e_proc, e_thread = _walk_block(
                stmt.orelse,
                b_proc,
                b_thread,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )
            merged_thread = thread_vars | b_thread | e_thread
            merged_proc = (proc_vars | b_proc | e_proc) - merged_thread
            return merged_proc, merged_thread

        if isinstance(stmt, ast.While):
            _inspect_expr(
                stmt.test,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
            )
            b_proc, b_thread = _walk_block(
                stmt.body,
                proc_vars,
                thread_vars,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )
            e_proc, e_thread = _walk_block(
                stmt.orelse,
                b_proc,
                b_thread,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )
            merged_thread = thread_vars | b_thread | e_thread
            merged_proc = (proc_vars | b_proc | e_proc) - merged_thread
            return merged_proc, merged_thread

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            cur_proc = set(proc_vars)
            cur_thread = set(thread_vars)
            for with_item in stmt.items:
                _inspect_expr(
                    with_item.context_expr,
                    cur_proc,
                    cur_thread,
                    in_qprocess,
                    in_thread,
                    emit_violations=emit_violations,
                )
                if with_item.optional_vars is not None:
                    kind = _classify_expr_kind(with_item.context_expr, proc_ctors, thread_ctors, cur_proc, cur_thread)
                    _apply_binding(_binding_key(with_item.optional_vars), kind, cur_proc, cur_thread)
            return _walk_block(
                stmt.body,
                cur_proc,
                cur_thread,
                in_qprocess,
                in_thread,
                emit_violations=emit_violations,
                return_exits=return_exits,
                raise_exits=raise_exits,
            )

        if isinstance(stmt, ast.Try):
            inner_returns: list[tuple[set[str], set[str]]] | None = (
                [] if stmt.finalbody else return_exits
            )
            try_raise_exits: list[tuple[set[str], set[str], str | None]] = []
            b_proc = set(proc_vars)
            b_thread = set(thread_vars)
            try_ever_proc = set(proc_vars)
            try_ever_thread = set(thread_vars)
            for body_stmt in stmt.body:
                b_proc, b_thread = _walk_stmt(
                    body_stmt,
                    b_proc,
                    b_thread,
                    in_qprocess,
                    in_thread,
                    emit_violations=emit_violations,
                    return_exits=inner_returns,
                    raise_exits=try_raise_exits,
                )
                if _block_falls_through([body_stmt]):
                    try_ever_proc |= b_proc
                    try_ever_thread |= b_thread
            for rz_proc, rz_thread, _rz_exc in try_raise_exits:
                try_ever_proc |= rz_proc
                try_ever_thread |= rz_thread

            handler_in_thread = set(try_ever_thread)
            handler_in_proc = try_ever_proc - handler_in_thread
            any_ever_proc = set(try_ever_proc)
            any_ever_thread = set(try_ever_thread)
            after_ever_proc: set[str] = set()
            after_ever_thread: set[str] = set()
            after_raise_exits: list[tuple[set[str], set[str], str | None]] = []
            reachable_exits: list[tuple[set[str], set[str]]] = []

            if stmt.orelse:
                o_proc = set(b_proc)
                o_thread = set(b_thread)
                for o_stmt in stmt.orelse:
                    o_proc, o_thread = _walk_stmt(
                        o_stmt,
                        o_proc,
                        o_thread,
                        in_qprocess,
                        in_thread,
                        emit_violations=emit_violations,
                        return_exits=inner_returns,
                        raise_exits=after_raise_exits,
                    )
                    if _block_falls_through([o_stmt]):
                        any_ever_proc |= o_proc
                        any_ever_thread |= o_thread
                        after_ever_proc |= o_proc
                        after_ever_thread |= o_thread
                if _block_falls_through(stmt.body) and _block_falls_through(stmt.orelse):
                    reachable_exits.append((o_proc, o_thread))
            elif _block_falls_through(stmt.body):
                reachable_exits.append((b_proc, b_thread))

            for handler in stmt.handlers:
                h_proc = set(handler_in_proc)
                h_thread = set(handler_in_thread)
                for h_stmt in handler.body:
                    h_proc, h_thread = _walk_stmt(
                        h_stmt,
                        h_proc,
                        h_thread,
                        in_qprocess,
                        in_thread,
                        emit_violations=emit_violations,
                        return_exits=inner_returns,
                        raise_exits=after_raise_exits,
                    )
                    if _block_falls_through([h_stmt]):
                        any_ever_proc |= h_proc
                        any_ever_thread |= h_thread
                        after_ever_proc |= h_proc
                        after_ever_thread |= h_thread
                if _block_falls_through(handler.body):
                    reachable_exits.append((h_proc, h_thread))

            for rz_proc, rz_thread, _rz_exc in after_raise_exits:
                any_ever_proc |= rz_proc
                any_ever_thread |= rz_thread
                after_ever_proc |= rz_proc
                after_ever_thread |= rz_thread

            escaping_try_raises = [
                (rz_proc, rz_thread, rz_exc)
                for rz_proc, rz_thread, rz_exc in try_raise_exits
                if not _handlers_catch_exception(stmt.handlers, rz_exc)
            ]

            if reachable_exits:
                post_thread: set[str] = set()
                post_proc: set[str] = set()
                for ex_proc, ex_thread in reachable_exits:
                    post_thread |= ex_thread
                    post_proc |= ex_proc
                post_proc -= post_thread
            else:
                post_proc = set(b_proc)
                post_thread = set(b_thread)

            if stmt.finalbody:
                # Inside finally, any fallthrough, uncaught exception, or intercepted return
                # from try/else/except may be active.
                fin_in_thread = post_thread | any_ever_thread
                fin_in_proc = set(post_proc) | any_ever_proc
                if inner_returns is not None:
                    for ret_proc, ret_thread in inner_returns:
                        fin_in_thread |= ret_thread
                        fin_in_proc |= ret_proc
                fin_in_proc -= fin_in_thread

                if emit_violations:
                    _walk_block(
                        stmt.finalbody,
                        fin_in_proc,
                        fin_in_thread,
                        in_qprocess,
                        in_thread,
                        emit_violations=True,
                        return_exits=None,
                        raise_exits=raise_exits,
                    )

                fin_falls_through = _block_falls_through(stmt.finalbody)

                if return_exits is not None and inner_returns is not None:
                    for ret_proc, ret_thread in inner_returns:
                        ret_post_proc, ret_post_thread = _walk_block(
                            stmt.finalbody,
                            ret_proc,
                            ret_thread,
                            in_qprocess,
                            in_thread,
                            emit_violations=False,
                            return_exits=return_exits,
                            raise_exits=None,
                        )
                        if fin_falls_through:
                            return_exits.append((ret_post_proc, ret_post_thread))

                if raise_exits is not None:
                    prop_raises: list[tuple[set[str], set[str], str | None]] = []
                    prop_raises.extend(escaping_try_raises)
                    if not stmt.handlers:
                        prop_raises.append((try_ever_proc - try_ever_thread, set(try_ever_thread), None))
                    prop_raises.extend(after_raise_exits)
                    if after_ever_proc or after_ever_thread:
                        prop_raises.append((after_ever_proc - after_ever_thread, set(after_ever_thread), None))
                    seen_prop: set[tuple[frozenset[str], frozenset[str], str | None]] = set()
                    for rz_proc, rz_thread, rz_exc in prop_raises:
                        sig = (frozenset(rz_proc), frozenset(rz_thread), rz_exc)
                        if sig in seen_prop:
                            continue
                        seen_prop.add(sig)
                        rz_post_proc, rz_post_thread = _walk_block(
                            stmt.finalbody,
                            rz_proc,
                            rz_thread,
                            in_qprocess,
                            in_thread,
                            emit_violations=False,
                            return_exits=return_exits,
                            raise_exits=raise_exits,
                        )
                        if fin_falls_through:
                            raise_exits.append((rz_post_proc, rz_post_thread, rz_exc))

                if reachable_exits:
                    return _walk_block(
                        stmt.finalbody,
                        post_proc,
                        post_thread,
                        in_qprocess,
                        in_thread,
                        emit_violations=False,
                        return_exits=return_exits,
                        raise_exits=None,
                    )
                if return_exits is not None and (inner_returns is None or not inner_returns):
                    _walk_block(
                        stmt.finalbody,
                        fin_in_proc,
                        fin_in_thread,
                        in_qprocess,
                        in_thread,
                        emit_violations=False,
                        return_exits=return_exits,
                        raise_exits=None,
                    )
                return post_proc, post_thread

            if raise_exits is not None:
                raise_exits.extend(escaping_try_raises)
                raise_exits.extend(after_raise_exits)
            return post_proc, post_thread

        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                proc_vars, thread_vars = _walk_stmt(
                    child,
                    proc_vars,
                    thread_vars,
                    in_qprocess,
                    in_thread,
                    emit_violations=emit_violations,
                    return_exits=return_exits,
                    raise_exits=raise_exits,
                )
            else:
                _inspect_expr(
                    child,
                    proc_vars,
                    thread_vars,
                    in_qprocess,
                    in_thread,
                    emit_violations=emit_violations,
                )
        return proc_vars, thread_vars

    if isinstance(tree, ast.Module):
        _walk_block(tree.body, set(), set(), False, False)
    return violations


def _collect_logging_import_bindings(node: ast.AST) -> tuple[set[str], set[str]]:
    mod_aliases: set[str] = set()
    factory_aliases: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(child, ast.Import):
            for alias in child.names:
                if alias.name == "logging":
                    mod_aliases.add(alias.asname or alias.name)
        elif isinstance(child, ast.ImportFrom):
            for alias in child.names:
                if alias.name in _LOGGER_FACTORY_NAMES:
                    factory_aliases.add(alias.asname or alias.name)
        sub_mods, sub_factories = _collect_logging_import_bindings(child)
        mod_aliases.update(sub_mods)
        factory_aliases.update(sub_factories)
    return mod_aliases, factory_aliases


def _is_logger_receiver(node: ast.AST, logger_vars: set[str], factory_names: frozenset[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in _LOGGER_NAMES or node.id in logger_vars
    if isinstance(node, ast.Attribute):
        key = _binding_key(node)
        if key and key in logger_vars:
            return True
        return node.attr in _LOGGER_NAMES
    if isinstance(node, ast.Call):
        return _call_target_name(node.func) in factory_names
    return False


def _check_logger_exception_scope(rel: str, tree: ast.AST) -> list[Violation]:
    violations: list[Violation] = []

    def walk(
        node: ast.AST,
        logger_vars: set[str],
        factory_names: frozenset[str],
        in_except: bool,
    ) -> None:
        if isinstance(node, ast.ExceptHandler):
            for child in node.body:
                walk(child, logger_vars, factory_names, True)
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mod_aliases, extra_factories = _collect_logging_import_bindings(node)
            fn_factories = factory_names | extra_factories
            fn_vars = set(logger_vars) | mod_aliases | _collect_ctor_bindings(node, fn_factories)
            for child in node.body:
                walk(child, fn_vars, fn_factories, False)
            return

        if isinstance(node, ast.ClassDef):
            mod_aliases, extra_factories = _collect_logging_import_bindings(node)
            cls_factories = factory_names | extra_factories
            cls_vars = set(logger_vars) | mod_aliases | _collect_ctor_bindings(node, cls_factories)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                    if _call_target_name(sub.value.func) in cls_factories:
                        for tgt in sub.targets:
                            key = _binding_key(tgt)
                            if key and key.startswith("self."):
                                cls_vars.add(key)
            for child in node.body:
                walk(child, cls_vars, cls_factories, False)
            return

        if isinstance(node, ast.Lambda):
            walk(node.body, logger_vars, factory_names, False)
            return

        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "exception"
            and not in_except
            and _is_logger_receiver(node.func.value, logger_vars, factory_names)
        ):
            violations.append(Violation(
                "OF-LOG-001",
                rel,
                node.lineno,
                f"calls '{ast.unparse(node.func)}(...)' outside an except handler.",
                "logger.exception() inspects sys.exc_info(); calling it outside an active except block logs 'NoneType: None' instead of a traceback.",
                "Move logger.exception(...) directly inside an except handler, or call logger.error(..., exc_info=exc) with the exception object.",
            ))

        for child_node in ast.iter_child_nodes(node):
            walk(child_node, logger_vars, factory_names, in_except)

    top_mod_aliases, top_extra_factories = _collect_logging_import_bindings(tree)
    top_factories = _LOGGER_FACTORY_NAMES | top_extra_factories
    top_vars = top_mod_aliases | _collect_ctor_bindings(tree, top_factories)
    walk(tree, top_vars, top_factories, False)
    return violations


def _extract_dict_string_keys(node: ast.AST) -> set[str]:
    if not isinstance(node, ast.Dict):
        return set()
    return {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}


def _collect_context_help_topics(
    root: Path,
    parsed_trees: dict[str, tuple[str, ast.Module]] | None = None,
) -> tuple[set[str], set[str]] | None:
    i18n_rel = "locales/context_help_i18n.py"
    i18n_path = root / "locales" / "context_help_i18n.py"
    tree: ast.Module | None = None
    if parsed_trees is not None and i18n_rel in parsed_trees:
        tree = parsed_trees[i18n_rel][1]
    elif i18n_path.is_file():
        try:
            tree = ast.parse(i18n_path.read_text(encoding="utf-8", errors="replace"), filename=i18n_rel)
        except SyntaxError:
            return None
    if tree is None:
        return None

    en_topics: set[str] = set()
    zh_topics: set[str] = set()
    for stmt in tree.body:
        name: str | None = None
        val: ast.AST | None = None
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            name, val = stmt.target.id, stmt.value
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name, val = stmt.targets[0].id, stmt.value
        if name == "_EN_TOPICS" and val is not None:
            en_topics.update(_extract_dict_string_keys(val))
        elif name == "_ZH_TOPICS" and val is not None:
            zh_topics.update(_extract_dict_string_keys(val))

    locales_dir = root / "locales"
    if locales_dir.is_dir():
        for overlay in sorted(locales_dir.glob("*_i18n.py")):
            if overlay.name == "context_help_i18n.py":
                continue
            ov_rel = f"locales/{overlay.name}"
            if parsed_trees is not None and ov_rel in parsed_trees:
                ov_src, ov_tree = parsed_trees[ov_rel]
                if "ctx_help_" not in ov_src:
                    continue
            else:
                ov_src = overlay.read_text(encoding="utf-8", errors="replace")
                if "ctx_help_" not in ov_src:
                    continue
                try:
                    ov_tree = ast.parse(ov_src, filename=overlay.name)
                except SyntaxError:
                    continue
            for stmt in ov_tree.body:
                val = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
                if not isinstance(val, ast.Dict):
                    continue
                for lang_node, inner in zip(val.keys, val.values):
                    if not (isinstance(lang_node, ast.Constant) and lang_node.value in ("en", "zh")):
                        continue
                    keys = _extract_dict_string_keys(inner)
                    target_set = en_topics if lang_node.value == "en" else zh_topics
                    for k in keys:
                        if k.startswith("ctx_help_") and k.endswith("_title"):
                            topic = k[len("ctx_help_"):-len("_title")]
                            if topic and f"ctx_help_{topic}_body" in keys:
                                target_set.add(topic)

    return en_topics, zh_topics


def _check_context_help_topics(
    root: Path,
    parsed_trees: dict[str, tuple[str, ast.Module]] | None = None,
) -> list[Violation]:
    loaded = _collect_context_help_topics(root, parsed_trees)
    if loaded is None:
        return []
    en_topics, zh_topics = loaded

    files_to_scan: list[tuple[str, str, ast.Module]] = []
    if parsed_trees is not None:
        for rel, (src, tree) in parsed_trees.items():
            top_pkg = "" if "/" not in rel else rel.split("/", 1)[0]
            if (rel in _CONTEXT_HELP_ROOT_FILES or top_pkg in _CONTEXT_HELP_DIRS) and "register_help_target" in src:
                files_to_scan.append((rel, src, tree))
    else:
        raw_files: list[tuple[str, Path]] = []
        for root_name in sorted(_CONTEXT_HELP_ROOT_FILES):
            p = root / root_name
            if p.is_file():
                raw_files.append((root_name, p))
        for pkg in sorted(_CONTEXT_HELP_DIRS):
            pkg_dir = root / pkg
            if pkg_dir.is_dir():
                for py in sorted(pkg_dir.rglob("*.py")):
                    raw_files.append((py.relative_to(root).as_posix(), py))
        for rel, path in raw_files:
            src = path.read_text(encoding="utf-8", errors="replace")
            if "register_help_target" not in src:
                continue
            try:
                files_to_scan.append((rel, src, ast.parse(src, filename=rel)))
            except SyntaxError:
                continue

    violations: list[Violation] = []
    for rel, _src, tree in files_to_scan:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if _call_target_name(node.func) != "register_help_target":
                continue
            topic_node: ast.AST | None = None
            if len(node.args) >= 2:
                topic_node = node.args[1]
            else:
                for kw in node.keywords:
                    if kw.arg in ("topic_id", "topic"):
                        topic_node = kw.value
                        break
            if not (isinstance(topic_node, ast.Constant) and isinstance(topic_node.value, str)):
                continue
            topic = topic_node.value
            if not topic or topic in _BUILTIN_HELP_TOPICS or topic.startswith("param:"):
                continue
            missing_tables: list[str] = []
            if topic not in en_topics:
                missing_tables.append("_EN_TOPICS")
            if topic not in zh_topics:
                missing_tables.append("_ZH_TOPICS")
            if missing_tables:
                violations.append(Violation(
                    "OF-UI-002",
                    rel,
                    node.lineno,
                    f"register_help_target topic '{topic}' is missing from {', '.join(missing_tables)} in locales/context_help_i18n.py.",
                    "Every registered context-help topic must exist in both English and Chinese help tables so '?' and Hold-H help never display missing keys.",
                    f"Add '{topic}' to both _EN_TOPICS and _ZH_TOPICS in locales/context_help_i18n.py (or provide en/zh ctx_help_{topic}_title and _body entries).",
                ))
    return violations


def _scan_repo(root: Path):
    prod_files = _collect_prod_files(root)
    fusion_ids = _load_fusion_ids(root)
    module_graph: dict[str, set[str]] = {}
    parsed_trees: dict[str, tuple[str, ast.Module]] = {}
    violations: list[Violation] = []

    counts: dict[str, dict[str, int]] = {
        "headless_qt_desktop_imports": collections.Counter(),
        "hardcoded_algorithm_ids": collections.Counter(),
        "inline_stylesheets": collections.Counter(),
        "hardcoded_ui_hex": collections.Counter(),
        "prod_prints": collections.Counter(),
        "silent_excepts": collections.Counter(),
    }
    first_lines: dict[tuple[str, str], int] = {}

    def record(bucket: str, key: str, line: int) -> None:
        counts[bucket][key] += 1
        first_lines.setdefault((bucket, key), line)

    for rel, path in prod_files:
        src = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            violations.append(Violation(
                "OF-SYNTAX", rel, exc.lineno or 1,
                f"syntax error: {exc.msg}",
                "Unparseable Python breaks static verification and runtime imports.",
                "Fix the Python syntax error before continuing.",
            ))
            continue

        top_pkg = "" if "/" not in rel else rel.split("/", 1)[0]
        is_pkg = rel.endswith("/__init__.py")
        mod_name = rel[:-3].replace("/", ".")
        if is_pkg:
            mod_name = mod_name[:-9]
        pkg_parts = mod_name.split(".") if is_pkg else mod_name.split(".")[:-1]
        mod_deps: set[str] = set()

        cv2_mods: set[str] = set()
        cv2_io_funcs: set[str] = set()
        time_mods: set[str] = set()
        sleep_funcs: set[str] = set()

        for lineno, base, targets, is_lazy, imp_node in _walk_imports(tree, pkg_parts):
            if not is_lazy:
                mod_deps.update(targets)

            if rel in STDLIB_ONLY_FILES:
                bad_imports = _non_stdlib_imports(imp_node, base)
                if bad_imports:
                    violations.append(Violation(
                        "OF-ARCH-003", rel, lineno,
                        f"stdlib-only module imports non-stdlib dependency '{', '.join(bad_imports)}'.",
                        "core/algorithms.py, core/control/protocol.py, and utils/app_paths.py must remain stdlib-only so CLI and headless consumers import them without Qt/NumPy/OpenCV/torch.",
                        "Restrict imports to Python standard library modules or allowed stdlib-only internal modules.",
                    ))

            check_tops = {t.split(".", 1)[0] for t in ([base] if base else targets) if t}
            if top_pkg == "fusion_methods" and any(t in QT_MODULES or t in DESKTOP_DIRS for t in check_tops):
                violations.append(Violation(
                    "OF-ARCH-001", rel, lineno,
                    f"fusion_methods module imports '{base or ', '.join(targets)}'.",
                    "fusion_methods belongs to the headless PyPI wheel and must stay decoupled from PyQt6 and desktop UI packages.",
                    "Move Qt/UI logic into controllers/ or dialogs/ and keep fusion_methods purely numerical.",
                ))
            elif top_pkg in HEADLESS_DIRS and any(t in QT_MODULES or t in DESKTOP_DIRS for t in check_tops):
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
                    for alias in imp_node.names:
                        if alias.name in ("imread", "imwrite"):
                            cv2_io_funcs.add(alias.asname or alias.name)
                elif base == "time":
                    for alias in imp_node.names:
                        if alias.name == "sleep":
                            sleep_funcs.add(alias.asname or alias.name)
                if rel not in QFILEDIALOG_ALLOWLIST and any(a.name == "QFileDialog" for a in imp_node.names):
                    violations.append(Violation(
                        "OF-IO-001", rel, lineno,
                        "imports QFileDialog directly outside utils/file_dialogs.py.",
                        "OpenFocus requires its portable FileDialog wrapper so the live control channel and cross-platform pickers behave consistently.",
                        "Import and use utils.file_dialogs.FileDialog instead of QFileDialog.",
                    ))

        parsed_trees[rel] = (src, tree)
        module_graph[mod_name] = mod_deps
        if "terminate" in src:
            violations.extend(_check_qthread_terminate(rel, tree))
        if "exception" in src:
            violations.extend(_check_logger_exception_scope(rel, tree))

        if top_pkg in DESKTOP_DIRS and rel != "ui/styles.py":
            for lineno, line_text in enumerate(src.splitlines(), 1):
                for hx in _HEX_RE.findall(line_text):
                    if _is_warm_saturated_hex(hx):
                        violations.append(Violation(
                            "OF-UI-001", rel, lineno,
                            f"uses hardcoded high-saturation warm color '{hx}'.",
                            "OpenFocus desktop UI enforces visual restraint across Light/Dark/Neutral Gray themes without ad-hoc orange/amber/yellow fills or accents.",
                            "Replace with semantic palette tokens from utils.design_tokens.palette(...) and shared styles in ui/styles.py.",
                        ))
                    else:
                        record("hardcoded_ui_hex", rel, lineno)

        if top_pkg in ALGO_CONSUMER_DIRS or rel in ALGO_CONSUMER_FILES:
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    matched = [
                        s for cmp_node in (node.left, *node.comparators)
                        for s in _extract_string_constants(cmp_node)
                        if s in fusion_ids
                    ]
                    if matched:
                        record("hardcoded_algorithm_ids", rel, node.lineno)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                    if fn.value.id in cv2_mods and fn.attr in ("imread", "imwrite") and rel != "utils/image_utils.py":
                        violations.append(Violation(
                            "OF-IO-001", rel, node.lineno,
                            f"calls {fn.value.id}.{fn.attr}() directly outside utils/image_utils.py.",
                            "OpenCV imread/imwrite fails silently on non-ASCII (e.g. CJK) Windows paths.",
                            "Use utils.image_utils.imread_unicode() or utils.image_utils.imwrite_auto() instead.",
                        ))
                    if fn.value.id in time_mods and fn.attr == "sleep" and (top_pkg in DESKTOP_DIRS or rel == "main.py"):
                        violations.append(Violation(
                            "OF-CONC-001", rel, node.lineno,
                            "calls time.sleep() inside desktop UI/controller code.",
                            "Blocking sleep on GUI/controller paths stalls rendering or papers over worker race conditions.",
                            "Use Qt signals/slots or QTimer owned by the widget/controller instead of sleeping.",
                        ))
                elif isinstance(fn, ast.Name):
                    if fn.id in cv2_io_funcs and rel != "utils/image_utils.py":
                        violations.append(Violation(
                            "OF-IO-001", rel, node.lineno,
                            f"calls direct cv2.{fn.id}() alias outside utils/image_utils.py.",
                            "OpenCV imread/imwrite fails silently on non-ASCII (e.g. CJK) Windows paths.",
                            "Use utils.image_utils.imread_unicode() or utils.image_utils.imwrite_auto() instead.",
                        ))
                    if fn.id in sleep_funcs and (top_pkg in DESKTOP_DIRS or rel == "main.py"):
                        violations.append(Violation(
                            "OF-CONC-001", rel, node.lineno,
                            "calls sleep() inside desktop UI/controller code.",
                            "Blocking sleep on GUI/controller paths stalls rendering or papers over worker race conditions.",
                            "Use Qt signals/slots or QTimer owned by the widget/controller instead of sleeping.",
                        ))
                    if fn.id == "print" and rel != "core/cli.py":
                        record("prod_prints", rel, node.lineno)

                if isinstance(fn, ast.Attribute) and fn.attr == "processEvents":
                    violations.append(Violation(
                        "OF-CONC-001", rel, node.lineno,
                        "calls processEvents() in production code.",
                        "Pumping the Qt event loop mid-call introduces re-entrancy crashes on modal or window teardown.",
                        "Use QueuedConnection signals or keep QEventLoop wait helpers strictly inside tests/.",
                    ))
                if (
                    isinstance(fn, ast.Attribute)
                    and fn.attr == "setStyleSheet"
                    and rel != "ui/styles.py"
                    and node.args
                    and _is_inline_qss_expr(node.args[0])
                ):
                    record("inline_stylesheets", rel, node.lineno)

            if rel not in QFILEDIALOG_ALLOWLIST and (
                (isinstance(node, ast.Name) and node.id == "QFileDialog")
                or (isinstance(node, ast.Attribute) and node.attr == "QFileDialog")
            ):
                violations.append(Violation(
                    "OF-IO-001", rel, node.lineno,
                    "references QFileDialog directly outside utils/file_dialogs.py.",
                    "OpenFocus requires its portable FileDialog wrapper so the live control channel and cross-platform pickers behave consistently.",
                    "Import and use utils.file_dialogs.FileDialog instead of QFileDialog.",
                ))

            if isinstance(node, ast.ExceptHandler) and node.type is not None:
                if "Exception" in ast.unparse(node.type):
                    if len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Return)):
                        record("silent_excepts", rel, node.lineno)

    for scc in _find_top_level_sccs(module_graph):
        violations.append(Violation(
            "OF-ARCH-001", scc[0].replace(".", "/") + ".py", 1,
            f"top-level circular import cycle detected: {' -> '.join(scc)}",
            "Top-level import cycles make module import order fragile and break standalone submodule imports.",
            "Break the cycle with direct leaf submodule imports (e.g. 'import ui.styles as styles') or extract shared primitives.",
        ))

    violations.extend(_check_feature_map_paths(root))
    violations.extend(_check_control_protocol(root, parsed_trees))
    violations.extend(_check_context_help_topics(root, parsed_trees))

    baseline_data = {
        bucket: dict(sorted(counter.items()))
        for bucket, counter in sorted(counts.items())
    }
    return prod_files, baseline_data, first_lines, violations


_BUCKET_GUIDANCE = {
    "headless_qt_desktop_imports": (
        "OF-ARCH-001",
        "adds new Qt or desktop UI import in headless package",
        "core/, utils/, and locales/ support the headless PyPI distribution where PyQt6/ui are absent.",
        "Keep Qt/UI imports out of headless modules or inject UI callbacks from controllers/.",
    ),
    "hardcoded_algorithm_ids": (
        "OF-ARCH-002",
        "adds new hardcoded algorithm-ID comparison",
        "Algorithm behavior flags must live on descriptors in core/algorithms.py, not consumer branches.",
        "Add a capability field on FusionAlgorithm/RegistrationAlgorithm in core/algorithms.py and query it.",
    ),
    "inline_stylesheets": (
        "OF-UI-001",
        "adds new inline setStyleSheet() literal outside ui/styles.py",
        "Inline stylesheets diverge across Light, Dark, and Neutral Gray themes.",
        "Reuse shared styles from ui/styles.py (e.g. panelToggle, secondaryButton) and utils/design_tokens.py.",
    ),
    "hardcoded_ui_hex": (
        "OF-UI-001",
        "adds new hardcoded hex color outside ui/styles.py & utils/design_tokens.py",
        "Raw hex literals bypass OpenFocus theme switching and palette contrast guarantees.",
        "Read colors via utils.design_tokens.palette(styles.CURRENT_THEME) instead.",
    ),
    "prod_prints": (
        "OF-CONC-001",
        "adds new print() call outside core/cli.py",
        "Windows GUI builds have no console stdout and bypass structured diagnostic logging.",
        "Use get_logger(__name__) from utils.logging_setup instead of print().",
    ),
    "silent_excepts": (
        "OF-CONC-001",
        "adds new silent 'except Exception: pass/return' block",
        "Silently swallowing broad exceptions hides real I/O, image corruption, and worker failures.",
        "Catch specific exception types or log explicitly via logger.debug(..., exc_info=True).",
    ),
}


def run_check(root: Path, baseline_path: Path | None = None) -> tuple[int, list[Violation]]:
    prod_files, current, first_lines, violations = _scan_repo(root)
    bpath = baseline_path if baseline_path is not None else (root / "tools" / "arch_baseline.json")
    baseline = json.loads(bpath.read_text(encoding="utf-8")) if bpath.is_file() else {}

    for bucket, cur_map in current.items():
        base_map = baseline.get(bucket, {})
        rule_id, summary_prefix, why, fix = _BUCKET_GUIDANCE[bucket]
        for rel, cur_count in cur_map.items():
            allowed = int(base_map.get(rel, 0))
            if cur_count > allowed:
                violations.append(Violation(
                    rule_id, rel, first_lines.get((bucket, rel), 1),
                    f"{summary_prefix} ({cur_count} found > baseline {allowed}).",
                    why, fix,
                ))

    violations.sort(key=lambda v: (v.rule_id, v.path, v.line))
    return len(prod_files), violations


def check_baseline_ratchet(old_baseline_path: Path, new_baseline_path: Path) -> list[Violation]:
    """Ensure tools/arch_baseline.json never increases counts or adds new exempt files."""
    old_data = json.loads(old_baseline_path.read_text(encoding="utf-8")) if old_baseline_path.is_file() else {}
    new_data = json.loads(new_baseline_path.read_text(encoding="utf-8")) if new_baseline_path.is_file() else {}
    violations: list[Violation] = []
    for bucket, new_map in new_data.items():
        old_map = old_data.get(bucket, {})
        for rel, new_count in new_map.items():
            old_count = int(old_map.get(rel, 0))
            if int(new_count) > old_count:
                violations.append(Violation(
                    "OF-BASELINE-RATCHET",
                    rel,
                    0,
                    f"baseline '{bucket}' inflated from {old_count} to {new_count}.",
                    "tools/arch_baseline.json is ratchet-only: legacy counts may only shrink toward zero, never grow.",
                    "Remove the new violation in code and keep arch_baseline.json <= base commit counts.",
                ))
    violations.sort(key=lambda v: (v.rule_id, v.path, v.summary))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OpenFocus architecture and guardrail checks.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root to inspect.")
    parser.add_argument("--baseline", type=Path, default=None, help="Path to baseline JSON file.")
    parser.add_argument("--write-baseline", action="store_true", help="Write current ratchet baseline JSON and exit.")
    parser.add_argument(
        "--check-baseline-ratchet",
        type=Path,
        default=None,
        help="Verify root's tools/arch_baseline.json did not inflate any count relative to this base baseline JSON.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    root = args.root.resolve()
    bpath = args.baseline.resolve() if args.baseline else (root / "tools" / "arch_baseline.json")

    if args.write_baseline:
        prod_files, current, _, violations = _scan_repo(root)
        bpath.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote baseline to {bpath} ({len(prod_files)} prod files scanned; {len(violations)} zero-tolerance violations).")
        return 1 if violations else 0

    if args.check_baseline_ratchet is not None:
        ratchet_violations = check_baseline_ratchet(args.check_baseline_ratchet.resolve(), root / "tools" / "arch_baseline.json")
        if args.as_json:
            print(json.dumps({
                "status": "pass" if not ratchet_violations else "fail",
                "violation_count": len(ratchet_violations),
                "violations": [v.to_dict() for v in ratchet_violations],
            }, indent=2))
        else:
            if not ratchet_violations:
                print("Baseline ratchet check passed: 0 baseline inflations.")
            else:
                for v in ratchet_violations:
                    print(v.format_text())
                    print()
        return 0 if not ratchet_violations else 1

    checked_files, violations = run_check(root, bpath)
    elapsed_s = round(time.perf_counter() - t0, 3)

    if args.as_json:
        payload = {
            "status": "pass" if not violations else "fail",
            "checked_files": checked_files,
            "violation_count": len(violations),
            "elapsed_s": elapsed_s,
            "violations": [v.to_dict() for v in violations],
        }
        print(json.dumps(payload, indent=2))
    else:
        if not violations:
            print(f"Architecture check passed: {checked_files} production files checked in {elapsed_s:.2f}s (0 violations).")
        else:
            for v in violations:
                print(v.format_text())
                print()
            print(f"Architecture check failed: {len(violations)} violation(s) across {checked_files} files.")

    return 0 if not violations else 1


if __name__ == "__main__":
    sys.exit(main())
