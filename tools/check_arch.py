"""Static architecture, boundary, and anti-pattern guardrails for OpenFocus.

Enforces layer boundaries, single-source-of-truth rules, UI visual token discipline,
Unicode-safe disk I/O, and UI-thread responsiveness using pure Python stdlib AST analysis.
Legacy technical debt is frozen in ``tools/arch_baseline.json`` (ratchet-only: counts may
shrink to zero, never grow) while critical invariants carry zero tolerance.

Usage:
    python tools/check_arch.py
    python tools/check_arch.py --json
    python tools/check_arch.py --write-baseline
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


def _walk_imports(node: ast.AST, depth: int = 0):
    for child in ast.iter_child_nodes(node):
        in_fn = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        if isinstance(child, ast.Import):
            for alias in child.names:
                yield child.lineno, alias.name, depth > 0
        elif isinstance(child, ast.ImportFrom) and child.module:
            yield child.lineno, child.module, depth > 0
        yield from _walk_imports(child, depth + (1 if in_fn else 0))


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
        mod_name = rel[:-3].replace("/", ".")
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[:-9]
        mod_deps: set[str] = set()

        for lineno, target, is_lazy in _walk_imports(tree):
            target_top = target.split(".", 1)[0]
            if not is_lazy:
                mod_deps.add(target)

            if top_pkg == "fusion_methods" and (target_top in QT_MODULES or target_top in DESKTOP_DIRS):
                violations.append(Violation(
                    "OF-ARCH-001", rel, lineno,
                    f"fusion_methods module imports '{target}'.",
                    "fusion_methods belongs to the headless PyPI wheel and must stay decoupled from PyQt6 and desktop UI packages.",
                    "Move Qt/UI logic into controllers/ or dialogs/ and keep fusion_methods purely numerical.",
                ))
            elif top_pkg in HEADLESS_DIRS and (target_top in QT_MODULES or target_top in DESKTOP_DIRS):
                record("headless_qt_desktop_imports", rel, lineno)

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
                    if fn.value.id == "cv2" and fn.attr in ("imread", "imwrite") and rel != "utils/image_utils.py":
                        violations.append(Violation(
                            "OF-IO-001", rel, node.lineno,
                            f"calls cv2.{fn.attr}() directly outside utils/image_utils.py.",
                            "OpenCV imread/imwrite fails silently on non-ASCII (e.g. CJK) Windows paths.",
                            "Use utils.image_utils.imread_unicode() or utils.image_utils.imwrite_auto() instead.",
                        ))
                    if fn.value.id == "time" and fn.attr == "sleep" and (top_pkg in DESKTOP_DIRS or rel == "main.py"):
                        violations.append(Violation(
                            "OF-CONC-001", rel, node.lineno,
                            "calls time.sleep() inside desktop UI/controller code.",
                            "Blocking sleep on GUI/controller paths stalls rendering or papers over worker race conditions.",
                            "Use Qt signals/slots or QTimer owned by the widget/controller instead of sleeping.",
                        ))
                if isinstance(fn, ast.Attribute) and fn.attr == "processEvents":
                    violations.append(Violation(
                        "OF-CONC-001", rel, node.lineno,
                        "calls processEvents() in production code.",
                        "Pumping the Qt event loop mid-call introduces re-entrancy crashes on modal or window teardown.",
                        "Use QueuedConnection signals or keep QEventLoop wait helpers strictly inside tests/.",
                    ))
                if isinstance(fn, ast.Attribute) and fn.attr == "setStyleSheet" and rel != "ui/styles.py":
                    record("inline_stylesheets", rel, node.lineno)
                if isinstance(fn, ast.Name) and fn.id == "print" and rel != "core/cli.py":
                    record("prod_prints", rel, node.lineno)

            if isinstance(node, ast.Name) and node.id == "QFileDialog" and rel not in QFILEDIALOG_ALLOWLIST:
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
        "adds new inline setStyleSheet() call outside ui/styles.py",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OpenFocus architecture and guardrail checks.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root to inspect.")
    parser.add_argument("--baseline", type=Path, default=None, help="Path to baseline JSON file.")
    parser.add_argument("--write-baseline", action="store_true", help="Write current ratchet baseline JSON and exit.")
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
