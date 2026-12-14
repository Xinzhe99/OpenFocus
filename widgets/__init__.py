"""Widgets facade: widget classes resolve on first attribute use to keep startup light."""
from importlib import import_module

# Deliberately not a frozen-build lazy table: every target is statically
# imported by main.py or a ui submodule, so PyInstaller already collects it.
_FACADE_TARGETS = {
    'MagnifierLabel': ('widgets.magnifier_label', 'MagnifierLabel'),
    'OutputListWidget': ('widgets.output_list', 'OutputListWidget'),
    'UpdateBanner': ('widgets.update_banner', 'UpdateBanner'),
}

__all__ = [
    'MagnifierLabel',
    'OutputListWidget',
    'UpdateBanner',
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