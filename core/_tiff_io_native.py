"""Native C++17 TIFF strip decoding and fused post-processing helpers."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import threading

import numpy as np


def native_tiff_postprocess(image: np.ndarray, *, byteswap: bool = False,
                            unpredict: bool = False, swap_rb: bool = False,
                            num_threads: int = 0) -> bool:
    """Run fused C++17 byteswap/predictor=2/RGB<->BGR in place; return True if handled."""
    if (image.dtype not in (np.uint8, np.uint16) or image.ndim not in (2, 3)
            or not image.flags.c_contiguous or not image.flags.aligned or not image.flags.writeable):
        return False
    if image.ndim == 3 and not (1 <= image.shape[2] <= 4):
        return False
    from core._native import load_native
    post = getattr(load_native(), "of_io_tiff_postprocess_inplace", None)
    if post is None:
        return False
    post(image, bool(byteswap), bool(unpredict), bool(swap_rb), int(num_threads))
    return True


def contiguous_strip_runs(handle, offsets, counts, limit):
    if hasattr(offsets, "tolist"):
        offsets, counts = offsets.tolist(), counts.tolist()
    size, runs, first, start, end = handle.size, [], 0, 0, 0
    for index, (offset, count) in enumerate(zip(offsets, counts)):
        if offset <= 0 or count <= 0 or offset + count > size or (index and offset != end):
            return None
        if not index:
            start = offset
        end = offset + count
        if end - start >= limit:
            runs.append((first, index + 1, start, end - start))
            first, start = index + 1, end
    if first < len(offsets):
        runs.append((first, len(offsets), start, end - start))
    return runs


def decode_strip_runs(page, maxworkers, *, swap_rb: bool = False, fallback_swap=None):
    import tifffile
    from core._native import load_native

    predictor, dtype, compression = int(page.predictor), page.dtype, int(page.compression)
    if predictor not in (1, 2) or dtype not in (np.uint8, np.uint16):
        return None
    mod = load_native()
    native_post = getattr(mod, "of_io_tiff_postprocess_inplace", None)
    native_pb = getattr(mod, "of_io_packbits_decode", None) if compression == 32773 else None
    try:
        decompress = None if native_pb is not None else tifffile.TIFF.DECOMPRESSORS[compression]
        unpredict = None if (predictor == 1 or native_post is not None) else tifffile.TIFF.UNPREDICTORS[predictor]
    except (KeyError, ImportError, NotImplementedError):
        return None
    rows, width, samples = int(page.imagelength), int(page.imagewidth), int(page.samplesperpixel)
    per_strip, strips = int(page.rowsperstrip), len(page.dataoffsets)
    if (workers := max(1, min(int(maxworkers or 1), strips, os.cpu_count() or 1))) < 2:
        return None
    handle, counts, image = page.parent.filehandle, page.databytecounts, np.empty((rows, width, samples), dtype)
    stored, itemsize = dtype.newbyteorder(page.parent.byteorder), dtype.itemsize
    direct, need_bswap = stored == dtype, stored != dtype

    def decode(block, first, last, segments):
        flat = block.reshape(-1)
        target, position = (flat.view(np.uint8) if (direct or native_post is not None) else None), 0
        for index in range(first, last):
            count, seg = min(per_strip, rows - index * per_strip) * width * samples, segments[index - first]
            nbytes = count * itemsize
            if target is not None:
                dst_slice = target[position * itemsize:(position + count) * itemsize]
                if native_pb is not None:
                    got = int(native_pb(np.frombuffer(seg, dtype=np.uint8), dst_slice))
                else:
                    got = decompress(seg, out=dst_slice).size
                if got < nbytes:
                    raise ValueError(f"strip {index} is shorter than its rows")
                position += count
            else:
                decoded = np.frombuffer(decompress(seg, out=nbytes), stored)
                if decoded.size < count:
                    raise ValueError(f"strip {index} is shorter than its rows")
                flat[:count] = decoded[:count]
                flat = flat[count:]
        if native_post is not None:
            native_post(block, need_bswap, predictor == 2, bool(swap_rb and samples >= 3), 1)
        else:
            if unpredict is not None:
                unpredict(block, axis=-2, out=block)
            if swap_rb and samples >= 3 and fallback_swap is not None:
                fallback_swap(block)

    runs = contiguous_strip_runs(handle, page.dataoffsets, counts, max(1 << 18, -(-int(sum(counts)) // (workers * 4))))
    read_lock = threading.Lock()
    with ThreadPoolExecutor(workers) as pool:
        if runs:
            def decode_run(run):
                first, last, offset, bytecount = run
                with read_lock:
                    handle.seek(offset)
                    data = handle.read(bytecount)
                if len(data) != bytecount:
                    raise ValueError(f"{bytecount - len(data)} bytes of TIFF strips are missing")
                view, segments, pos = memoryview(data), [], 0
                for index in range(first, last):
                    start, pos = pos, pos + int(counts[index])
                    segments.append(view[start:pos])
                decode(image[first * per_strip:min(rows, last * per_strip)], first, last, segments)
            list(pool.map(decode_run, runs))
        else:
            stored_segments = [None] * strips
            for data, index in handle.read_segments(page.dataoffsets, counts, lock=handle.lock, flat=True):
                stored_segments[index] = data
            step = -(-strips // workers)
            list(pool.map(
                lambda s: decode(image[s * per_strip:min(rows, (s + step) * per_strip)],
                                 s, min(s + step, strips), stored_segments[s:s + step]),
                range(0, strips, step),
            ))
    return image.reshape(rows, width) if samples == 1 else image
