"""Lazy utility exports, following the same convention as :mod:`core`.

Importing paths or diagnostics must work before numerical/GUI dependencies load;
otherwise an import-time failure would prevent the crash reporter starting.
"""
from importlib import import_module

_EXPORTS = {
    'resource_path': 'utils.app_paths',
    'get_os_type': 'utils.platform_utils',
    'get_ui_font_family': 'utils.platform_utils',
    'get_monospace_font_family': 'utils.platform_utils',
    'get_default_font': 'utils.platform_utils',
    'is_windows': 'utils.platform_utils',
    'is_macos': 'utils.platform_utils',
    'is_linux': 'utils.platform_utils',
    'normalize_kernel_size': 'utils.validators',
    'LabelAdder': 'utils.validators',
    'build_label_text': 'utils.validators',
    'LabelConfig': 'utils.validators',
}


def __getattr__(name):
    try:
        module = _EXPORTS[name]
    except KeyError:
        raise AttributeError(name) from None
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value


__all__ = list(_EXPORTS)
