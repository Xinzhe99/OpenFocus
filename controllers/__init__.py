"""Controller facade: manager classes resolve on first attribute use to keep startup light."""
from importlib import import_module

_EXPORTS = {
    'SourceManager': ('controllers.source_manager', 'SourceManager'),
    'RenderManager': ('controllers.render_manager', 'RenderManager'),
    'ExportManager': ('controllers.export_manager', 'ExportManager'),
    'LabelManager': ('controllers.label_manager', 'LabelManager'),
    'OutputManager': ('controllers.output_manager', 'OutputManager'),
    'TransformManager': ('controllers.transform_manager', 'TransformManager'),
    'BatchManager': ('controllers.batch_manager', 'BatchManager'),
}

__all__ = [
    'SourceManager',
    'RenderManager',
    'ExportManager',
    'LabelManager',
    'OutputManager',
    'TransformManager',
    'BatchManager',
]


def __getattr__(name):
    try:
        module, attribute = _EXPORTS[name]
    except KeyError:
        raise AttributeError(name) from None
    value = getattr(import_module(module), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(__all__)