"""Desktop Qt QThread workers facade (lazy PEP 562 exports)."""
import importlib

from core.workers import PREVIEW_MIN_SIDE, PREVIEW_SCALE

_EXPORTS = {
    '_BaseWorker': 'ui.workers._base',
    'StackLoadWorker': 'ui.workers.render',
    'RenderWorker': 'ui.workers.render',
    'RenderProcessWorker': 'ui.workers.render_process',
    'AlignedPreviewWorker': 'ui.workers._preview_workers',
    'RenderContextWorker': 'ui.workers._preview_workers',
    'ROIFramePreviewWorker': 'ui.workers._preview_workers',
    'ROIAlignmentWorker': 'ui.workers._preview_workers',
    '_BatchRetryTask': 'ui.workers._batch_import',
    'AdaptiveSplitWorker': 'ui.workers._batch_import',
    'BatchImportWorker': 'ui.workers._batch_import',
    'PartialWriteError': 'ui.workers._batch_import',
    '_count_task_states': 'ui.workers._batch_import',
    'trans_batch_progress': 'ui.workers._batch_import',
    'BatchWorker': 'ui.workers._batch_workers',
    '_ExportMediaWorker': 'ui.workers._export_workers',
    'GifSaverWorker': 'ui.workers._export_workers',
    'VideoSaverWorker': 'ui.workers._export_workers',
}


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


__all__ = ['PREVIEW_MIN_SIDE', 'PREVIEW_SCALE', 'RenderWorker', 'StackLoadWorker', 'RenderProcessWorker']
