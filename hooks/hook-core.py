"""Collect core modules that OpenFocus resolves through lazy package exports.

``core/__init__.py`` resolves ``_EXPORTS`` with ``importlib`` on first use, so
static analysis cannot see those modules. The hook reads the table with
``ast`` and never imports ``core`` or any of its backends.
"""
import ast
from pathlib import Path

_package = Path(__file__).resolve().parents[1] / 'core'


def _exports():
    tree = ast.parse((_package / '__init__.py').read_text(encoding='utf-8'))
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == '_EXPORTS'
                        for target in node.targets)):
            return {module for module, _attribute in ast.literal_eval(node.value).values()}
    raise RuntimeError('core/__init__.py no longer defines _EXPORTS')


hiddenimports = _exports() | {
    # Exporters reached only through dialogs that are themselves lazy.
    'core.stack_video_export',
    'core.html_animation_export',
}
# The optional native extension is loaded with importlib when it was built.
if any(_package.glob('_openfocus_native*.pyd')) or any(_package.glob('_openfocus_native*.so')):
    hiddenimports.add('core._openfocus_native')
hiddenimports = sorted(hiddenimports)
