"""Collect dialogs that OpenFocus opens through lazy package exports.

``dialogs/__init__.py`` resolves ``_LAZY_EXPORTS`` with ``importlib`` and some
controllers resolve dialog modules from string tables, so static analysis
cannot see modules such as ``dialogs.stack_video_export``. The hook reads the
package source with ``ast`` and never imports Qt or any dialog module.
"""
import ast
from pathlib import Path

_package = Path(__file__).resolve().parents[1] / 'dialogs'


def _lazy_exports():
    tree = ast.parse((_package / '__init__.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == '_LAZY_EXPORTS'
                        for target in node.targets)):
            return ast.literal_eval(node.value)
    raise RuntimeError('dialogs/__init__.py no longer defines _LAZY_EXPORTS')


def _source_modules():
    for path in sorted(_package.rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        parts = path.relative_to(_package).with_suffix('').parts
        if parts[-1] == '__init__':
            parts = parts[:-1]
        if parts:
            yield '.'.join(('dialogs', *parts))


hiddenimports = sorted(set(_source_modules())
                       | {f'dialogs.{module}' for module in _lazy_exports().values()})
