"""
Neural network models for OpenFocus.

Modules:
- stackmff_v4: StreamFocusNet O(1)-VRAM streaming multi-focus network
- stackmff_v3: StackMFF-V3 multi-focus fusion network
- stackmff_v1: retrained StackMFF V1 attention-backbone wrapper
- stackmff_v2: retrained StackMFF V2 attention-backbone wrapper

The OpenFocus application, OpenFocus A/B/C, and the bundled StackMFF series
models and weights are licensed under the Apache License, Version 2.0; see
``LICENSE`` and ``docs/THIRD_PARTY_NOTICES.md``.
"""

__all__ = [
    'FINAL_ARGS',
    'build',
    'load_checkpoint',
]


def __getattr__(name):
    if name in __all__:
        from core.models.stackmff_v3 import model_io
        return getattr(model_io, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
