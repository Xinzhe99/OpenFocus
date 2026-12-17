"""OpenCL live-preview sampling and device-side layer tracking helpers."""
import numpy as np

_PREVIEW_KERNEL = r'''
__kernel void sample_focus_plane(__global const {type}* plane, __global {type}* sample,
                                 const int height, const int width,
                                 const int rows, const int cols)
{{
    int col = get_global_id(0), row = get_global_id(1);
    size_t y = ((2 * row + 1) * (size_t)height) / (2 * rows);
    size_t x = ((2 * col + 1) * (size_t)width) / (2 * cols);
    sample[row * cols + col] = plane[y * width + x];
}}
'''

_TRACK_KERNEL = r'''
__kernel void track_focus_layers(__global const {type}* plane, __global float* best, __global uchar* layers,
                                 const int height, const int width,
                                 const int rows, const int cols,
                                 const int first, const int shade)
{{
    int col = get_global_id(0), row = get_global_id(1);
    size_t y = ((2 * row + 1) * (size_t)height) / (2 * rows);
    size_t x = ((2 * col + 1) * (size_t)width) / (2 * cols);
    float val = (float)plane[y * width + x];
    size_t p = (size_t)row * cols + col;
    if (first) {{
        best[p] = val;
        layers[p] = 0;
    }} else if (val > best[p]) {{
        best[p] = val;
        layers[p] = (uchar)shade;
    }}
}}
'''

_TRACK_KERNEL_TYPES = {np.dtype(np.float32): 'float', np.dtype(np.uint16): 'ushort'}


class _PreviewPlaneReader:
    def __init__(self, cl, context, queue, kernel, shape, dtype):
        self._cl, self._context, self._queue = cl, context, queue
        self._kernel, self._shape, self._dtype = kernel, shape, dtype
        self._buffer = self._pixels = None
        self._track_kernel = self._best_dev = self._layers_dev = self._layers_host = None
        self._track_first = False

    def read(self, source, preview):
        from core.fusion_live_preview import preview_shape
        try:
            if self._pixels is None:
                self._pixels = np.empty(preview_shape(*self._shape), self._dtype)
                self._buffer = self._cl.Buffer(self._context, self._cl.mem_flags.WRITE_ONLY, self._pixels.nbytes)
            rows, cols = self._pixels.shape
            self._kernel(self._queue, (cols, rows), None, source, self._buffer, *map(np.int32, (*self._shape, rows, cols)))
            self._cl.enqueue_copy(self._queue, self._pixels, self._buffer, is_blocking=True)
        except (self._cl.Error, MemoryError):
            preview.unavailable()
            return None
        return self._pixels

    def track_best(self, source, index, total, preview):
        """Track the running per-pixel maximum on the device without per-frame host sync."""
        from core.fusion_live_preview import preview_shape
        from fusion_methods._openfocus_gpu_base import _build_cached_program
        try:
            if self._track_kernel is None:
                rows, cols = preview_shape(*self._shape)
                layers = np.empty((rows, cols), np.uint8)
                self._layers_host = layers
                self._best_dev = self._cl.Buffer(self._context, self._cl.mem_flags.READ_WRITE, layers.nbytes * 4)
                self._layers_dev = self._cl.Buffer(self._context, self._cl.mem_flags.READ_WRITE, layers.nbytes)
                program = _build_cached_program(self._cl, self._queue.device, self._context,
                                                _TRACK_KERNEL.format(type=_TRACK_KERNEL_TYPES[np.dtype(self._dtype)]))
                self._track_kernel = self._cl.Kernel(program, 'track_focus_layers')
                self._track_first = True
            rows, cols = self._layers_host.shape
            first = int(self._track_first or index == 0)
            self._track_first = False
            self._track_kernel(self._queue, (cols, rows), None, source, self._best_dev, self._layers_dev,
                               *map(np.int32, (*self._shape, rows, cols)),
                               np.int32(first), np.int32(round(255 * index / max(1, total - 1))))
            if preview.ready():
                self._cl.enqueue_copy(self._queue, self._layers_host, self._layers_dev, is_blocking=True)
                preview.show_layers(self._layers_host.copy(), index, total)
        except (self._cl.Error, MemoryError):
            preview.unavailable()

    def close(self):
        from fusion_methods._openfocus_gpu_base import _release_buffers
        _release_buffers(self._buffer, self._best_dev, self._layers_dev)
        self._buffer = self._best_dev = self._layers_dev = self._layers_host = None
        self._track_kernel = None
        self._track_first = False
