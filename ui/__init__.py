"""UI facade: panel and menu builders resolve on first attribute use to keep startup light."""
from importlib import import_module

# Deliberately not a frozen-build lazy table: every target is statically
# imported by main.py or a ui submodule, so PyInstaller already collects it.
_FACADE_TARGETS = {
    'create_source_panel': ('ui.image_panels', 'create_source_panel'),
    'create_result_panel': ('ui.image_panels', 'create_result_panel'),
    'setup_menus': ('ui.menus', 'setup_menus'),
    'create_right_panel': ('ui.right_panel', 'create_right_panel'),
    'bind_right_panel': ('ui.right_panel', 'bind_right_panel'),
}

__all__ = [
    'create_source_panel',
    'create_result_panel',
    'setup_menus',
    'create_right_panel',
    'bind_right_panel',
]


def __getattr__(name):
    try:
        module, attribute = _FACADE_TARGETS[name]
    except KeyError:
        raise AttributeError(name) from None
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)