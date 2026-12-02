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
import collections
from dataclasses import dataclass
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


def _scan_repo(root: Path):
    prod_files = _collect_prod_files(root)
    fusion_ids = _load_fusion_ids(root)
    module_graph: dict[str, set[str]] = {}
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

        module_graph[mod_name] = mod_deps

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
