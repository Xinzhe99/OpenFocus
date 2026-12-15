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


def _cli_modules():
    cli_dir = _package / '_cli'
    return {f'core._cli.{p.stem}' for p in cli_dir.glob('*.py') if p.stem != '__init__'} | {'core._cli'}


hiddenimports = _exports() | _cli_modules() | {
    'core.stack_video_export',
    'core.html_animation_export',
    # Resolved through lazy string loaders / facades; static analysis cannot see them.
    'core._batch_workers',
    'core._export_workers',
    'core._preview_workers',
    'core.source_frames',
    'core.raw_develop',
    'core.fusion_color',
    'core.fusion_live_preview',
    'core.render_context',
    'core.frame_resolution_cache',
    'core.image_loader',
    'core.multi_focus_fusion',
    'utils.logging_setup',
}
if any(_package.glob('_openfocus_native*.pyd')) or any(_package.glob('_openfocus_native*.so')):
    hiddenimports.add('core._openfocus_native')
hiddenimports = sorted(hiddenimports)
