"""Typed render-device record: one producer-side home for the display-name grammar
shared by warp labels, GPU status and fusion reports ('CPU', 'OpenCL: X', 'CPU / X', 'CPU + X')."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RenderDevice:
    kind: str = 'CPU'
    model: str = ''
    cpu_shared: bool = False
    separator: str = ' / '

    @property
    def is_gpu(self) -> bool:
        return self.kind != 'CPU'

    @property
    def display_name(self) -> str:
        if not self.is_gpu:
            return 'CPU'
        gpu = f'{self.kind}: {self.model}' if self.model else self.kind
        return f'CPU{self.separator}{gpu}' if self.cpu_shared else gpu

    @classmethod
    def from_opencl(cls, name: str = '', *, cpu_shared: bool = False, separator: str = ' / ') -> RenderDevice:
        model = name.removeprefix('OpenCL: ').strip()
        return cls('OpenCL', '' if model in ('', 'OpenCL') else model, cpu_shared, separator)
