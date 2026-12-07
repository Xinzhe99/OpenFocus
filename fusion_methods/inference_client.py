"""Cancellable transport for the optional accelerator interpreter."""
import json, mmap, os, queue, subprocess, threading, time, uuid
import numpy as np
from core.inference_process import spawn
from fusion_methods.neural_common import cancel
from utils.logging_setup import get_logger

_LOG, _SHUTDOWN_TIMEOUT = get_logger(__name__), 3

class WorkerError(RuntimeError):
    """A native engine rejected the current request."""

class WorkerLost(WorkerError):
    """The process or its protocol can no longer be used."""

class Worker:
    start_timeout, run_timeout = 60, 300

    def __init__(self, command, should_cancel):
        self.process = spawn(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.replies, self.requests, self._closed = queue.Queue(), queue.Queue(), False
        self.reader = threading.Thread(target=self._read, daemon=True, name='neural-worker-replies')
        try:
            self.reader.start()
            reply = self._receive(self.start_timeout, should_cancel)
            engines = reply.get('backends')
            if reply.get('ready') is not True or not isinstance(engines, list):
                raise WorkerLost(str(reply.get('error', 'Invalid worker startup response')))
            self.backends = tuple(k for k in engines if k in ('TORCH_CUDA', 'TENSORRT', 'TORCH_MPS'))
            self.device, self.ops = str(reply.get('device') or ''), frozenset(reply.get('ops') or ('run',))
        except BaseException:
            self.close(force=True)
            raise

    def _read(self):
        try:
            for line in iter(lambda: self.process.stdout.readline(65537), b''):
                if len(line) > 65536 or not isinstance(reply := json.loads(line), dict):
                    break
                self.replies.put(reply)
                if (request := self.requests.get()) is None:
                    break
                self.process.stdin.write(json.dumps(request).encode('ascii') + b'\n')
                self.process.stdin.flush()
        except (ValueError, OSError):
            pass
        finally:
            self.process.stdin.close()
            self.process.stdout.close()
            self.replies.put(None)

    def _receive(self, timeout, should_cancel):
        deadline = time.monotonic() + timeout
        while True:
            cancel(should_cancel)
            if (remaining := deadline - time.monotonic()) <= 0:
                raise WorkerLost('Accelerator worker timed out')
            try:
                reply = self.replies.get(timeout=min(remaining, 0.05))
            except queue.Empty:
                continue
            if reply is None:
                raise WorkerLost('Accelerator worker exited or sent an invalid response')
            return reply

    @staticmethod
    def _allocate_region(shape, dtype, *, mapping_key='mapping', tensor_key='tensor'):
        dtype = np.dtype(dtype)
        if os.name == 'nt':
            from core.resource_policy import probe_memory, require_memory
            size = int(np.prod(shape)) * dtype.itemsize
            require_memory(size, probe_memory())
            name = 'Local\\OpenFocus-' + uuid.uuid4().hex
            region = mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_WRITE)
            return np.ndarray(shape, dtype, buffer=region), {mapping_key: name}
        from core.frame_storage import create_frame
        mapped = create_frame(shape, dtype)
        return mapped, {tensor_key: os.path.abspath(mapped.filename)}

    def _call_backend(self, backend, request, should_cancel):
        try:
            self.requests.put(request)
            reply = self._receive(self.run_timeout, should_cancel)
            if reply.get('ok') is True and reply.get('backend') == backend:
                return reply
            if reply.get('error'):
                raise WorkerError(str(reply['error'])[:512])
            raise WorkerLost('Invalid accelerator inference response')
        except (OSError, WorkerLost) as exc:
            self.close(force=True)
            raise WorkerLost(str(exc)) from None
        except WorkerError:
            raise
        except BaseException:
            self.close(force=True)
            raise

    def run(self, backend, model, planes, cache, should_cancel):
        mapped, storage = self._allocate_region(planes.shape, np.float32)
        np.copyto(mapped, planes)
        cancel(should_cancel)
        self._call_backend(backend, {'op': 'run', 'backend': backend, 'model': model, **storage,
                                     'shape': list(planes.shape), 'cache': os.path.abspath(cache)}, should_cancel)
        return mapped

    def fuse_v4(self, backend, model, frames_array=None, cache=None, *, mode='soft', sigma=0.5,
                bgr=True, want_focus=False, should_cancel=None, shape=None, dtype=None, fill_fn=None):
        if frames_array is not None:
            shape, dtype = frames_array.shape, frames_array.dtype
        np_dtype = np.dtype(dtype)
        n, h, w, c = (int(v) for v in shape)
        mapped_in, in_storage = self._allocate_region((n, h, w, c), np_dtype)
        if fill_fn is not None:
            fill_fn(mapped_in)
        else:
            np.copyto(mapped_in, frames_array)
        mapped_out, out_storage = self._allocate_region(
            (h * w * (c + int(bool(want_focus))),), np.float32, mapping_key='out_mapping', tensor_key='out_tensor')
        cancel(should_cancel)
        self._call_backend(backend, {
            'op': 'fuse_v4', 'backend': backend, 'model': model, 'dtype': np_dtype.name, 'shape': [n, h, w, c],
            'mode': str(mode), 'sigma': float(sigma), 'bgr': bool(bgr), 'want_focus': bool(want_focus),
            **in_storage, **out_storage, 'cache': os.path.abspath(cache),
        }, should_cancel)
        fused_count = h * w * c
        fused = mapped_out[:fused_count].reshape((h, w, c)).copy()
        focus = mapped_out[fused_count:].reshape((h, w)).copy() if want_focus else None
        del mapped_in, mapped_out
        return fused, focus

    def trim_cuda_cache(self, should_cancel):
        try:
            self.requests.put({'op': 'trim_cuda_cache'})
            if self._receive(_SHUTDOWN_TIMEOUT, should_cancel) != {'ok': True}:
                raise WorkerLost('Accelerator worker could not release its CUDA cache')
        except BaseException:
            self.close(force=True)
            raise

    def close(self, *, force=False):
        if self._closed:
            return
        self._closed, process = True, self.process
        self.requests.put(None)
        try:
            if not force:
                try:
                    process.wait(timeout=_SHUTDOWN_TIMEOUT)
                    return
                except subprocess.TimeoutExpired:
                    _LOG.warning('Accelerator worker %s did not exit on EOF', process.pid)
            if process.poll() is None:
                process.kill()
            process.wait(timeout=_SHUTDOWN_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            _LOG.warning('Accelerator worker %s is still terminating', process.pid, exc_info=True)
            threading.Thread(target=process.wait, daemon=True, name='neural-worker-reaper').start()
        finally:
            if self.reader.ident is None:
                process.stdin.close()
                process.stdout.close()
