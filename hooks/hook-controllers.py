"""Collect controllers and the modules they import through lazy string tables.

The main window and several controllers defer imports with ``_LAZY_IMPORTS``
tables resolved by ``__import__``. Static analysis cannot follow those names,
so this hook reads the tables with ``ast`` and never imports Qt, ``main.py``,
or any controller module.
"""
import ast
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
_package = _root / 'controllers'
_LAZY_TABLE_SOURCES = (
    'main.py',
    'controllers/export_manager.py',
    'controllers/source_manager.py',
)


def _lazy_modules(relative):
    tree = ast.parse((_root / relative).read_text(encoding='utf-8'))
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == '_LAZY_IMPORTS'
                        for target in node.targets)):
            return {module for module, _attribute in ast.literal_eval(node.value).values()}
    raise RuntimeError(f'{relative} no longer defines _LAZY_IMPORTS')


def _source_modules():
    for path in sorted(_package.rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        parts = path.relative_to(_package).with_suffix('').parts
        if parts[-1] == '__init__':
            parts = parts[:-1]
        if parts:
            yield '.'.join(('controllers', *parts))


hiddenimports = sorted(set(_source_modules()).union(
    *(_lazy_modules(relative) for relative in _LAZY_TABLE_SOURCES)))
