# OpenFocus Performance & Large-Stack Reference

Tables marked historical describe earlier PyTorch-based revisions.

Current neural inference chooses a spatial tile size using available resources
and keeps all focal frames in each tile. V2 tiled results approximate whole-image
inference. Imported frames and alignment scratch can be disk-backed, but decoding,
model workspaces and full-size outputs still require available RAM and temporary
data requires free disk space. A stack can be rejected if its working set cannot
fit. See [GPU support](GPU_SUPPORT.md) for provider and validation limitations.

## CPU renders from 52 ORF files

A 52-frame, 20.4 MP stack was rendered with OpenFocus B, ECC registration,
exposure matching, Auto Background cleaning and two threads on a Linux
i7-10875H. The baseline was `bf1ed16c` with the native extension. Times
include output writing. Scratch usage was sampled once a second.

| Measurement | Baseline | With aligned-frame reuse and bounded outline blurs |
| --- | ---: | ---: |
| Complete CLI render | 236.6 s | 157.1 s |
| Background source preparation | 87.6 s | 5.1 s |
| RAW decodes / full-frame warps across the render | 104 / 104 | 52 / 52 |
| Peak sampled scratch-file size | 11.9 GiB | 17.7 GiB |

All 16-bit TIFF samples and all nine captured background result fields matched
their respective references. On the saved outline inputs alone, two runs went
from 18.0–18.5 s to 14.6–14.8 s with identical masks. CLI cleaning can keep
pre-exposure frames in the render's scratch cache for stacks up to 16 GiB.
Cache misses continue through the normal lazy source path.

### RAW development

With six full-size ORFs, two concurrent single-thread LibRaw decodes took
6.4–6.6 s including pixel hashes. Decoding one frame at a time with two
LibRaw threads took 9.3–9.4 s and produced the same hashes. A three-frame
registration profile averaged 0.38 s for unpacking and 1.47 s for
postprocessing per frame on the worker threads. The render profile records
these as `raw.unpack` and `raw.postprocess`.

On a single 20.4 MP RGB16 buffer the native in-place channel swap took
12.9 ms, down from 15.5 ms, and avoided a temporary band of up to 4 MiB.
Whole-batch decode times overlapped in the before/after runs (5.69–5.80 s
and 5.71–5.78 s respectively, excluding hashing).

### StackMFF V4 tile overlap

Two CPU renders per setting used the first three ORFs, 1024-pixel tiles,
two threads, ECC and ONNX Runtime 1.23.2. Each setting reproduced its own
16-bit output on the second run. The last column compares each smaller
overlap to the preceding row, using the largest absolute channel difference
per pixel. Seam samples cover 32-pixel bands centered on either grid's
overlap midpoints.

| Overlap | Tiles | Render wall time | 99th percentile difference near seams, out of 65535 |
| ---: | ---: | ---: | ---: |
| 256 px | 35 | 141.1–142.1 s | — |
| 128 px | 30 | 125.4–126.0 s | 178 |
| 64 px | 30 | 120.8–121.5 s | 429 |

The 128-pixel application default avoids five inference calls compared with
256 pixels on this image. Reducing overlap to 64 kept the same tile count
and increased the measured differences near seams. The CLI accepts an
explicit overlap with `--tile-overlap`.

## 8K deep stacks

The CPU measurements compare one run at `b7ad5345` with one optimized run
for each method. The input stack repeats 12 distinct synthetic images across
100 uncompressed 7680 × 4320 RGB16 TIFFs. Each run used four requested threads
on a Ryzen 9 7945HX with 16 GiB RAM on Windows. Fusion time includes source
preparation and ends before export. Both versions ran with registration and
exposure matching off. Working pixels and 16-bit TIFF read-backs matched
for each method.

| Method | Fusion time (s) | Peak process-tree RSS (GiB) | Peak temporary mappings (GiB) |
| --- | ---: | ---: | ---: |
| OpenFocus A | 109.59 → 31.96 | 2.09 → 0.81 | 19.28 → 0.74 |
| OpenFocus B | 99.42 → 31.49 | 1.68 → 0.70 | 18.91 → 0.37 |
| OpenFocus C | 310.16 → 115.47 | 2.00 → 1.23 | 20.04 → 0.73 |

All three methods also completed 500-layer 8K renders on the optimized
revision. Reading each RGB16 TIFF back from disk matched the quantized pixels.

| Method | Fusion time (s) | Peak process-tree RSS (GiB) | Peak temporary mappings (GiB) |
| --- | ---: | ---: | ---: |
| OpenFocus A | 153.51 | 0.74 | 0.88 |
| OpenFocus B | 178.71 | 0.60 | 0.37 |
| OpenFocus C | 758.35 | 1.18 | 0.73 |

Large renders can read eligible contiguous RGB TIFFs directly. Compression,
applied registration and resizing can still incur decode or staging costs.

On an RTX 4060 Laptop GPU with PyTorch 2.5.1 CUDA, all three StackMFF checkpoints
produced identical logits and focus indices before and after bounding attention
workspace. The 15 comparisons covered 100, 200, 300, 400 and 500 layers at
128 × 128. At 500 layers, PyTorch peak allocated memory fell from 1,546 MiB to
886 MiB and peak reserved memory from 1,680 MiB to 1,022 MiB. These measurements
cover one inference tile including the model and inputs on the device.

The following pairs fused 100 RGB16 TIFFs at 2048 × 1152 on the same CUDA
backend, with 40 tiles of 256 × 256 and zero overlap. V3 used soft fusion.
Both working and exported pixels matched within each pair.

| Checkpoint | Fusion time (s) | Peak process-tree RSS (GiB) | Peak temporary mappings (GiB) |
| --- | ---: | ---: | ---: |
| StackMFF V1 | 120.57 → 80.48 | 0.89 → 0.51 | 6.63 → 0.04 |
| StackMFF V2 | 87.86 → 35.89 | 1.30 → 2.00 | 6.64 → 0.05 |
| StackMFF V3 | 94.84 → 43.77 | 1.68 → 3.20 | 6.63 → 0.04 |

Peak process-tree commit was 6.18 → 6.13 GiB for V2 and 6.26 → 6.23 GiB for V3.
The render process itself peaked at 1.25 → 0.23 GiB RSS for V2 and
1.86 → 0.33 GiB for V3. The process-tree measurements also count the separate
PyTorch worker.

With 8.12 GiB available RAM and 6.93 GiB free VRAM in the same resource
snapshot, TIFF-header preflight admitted the six methods at 2K, 4K and 8K
in 100-layer steps through 500. At 8K, preflight selected 256-pixel StackMFF
tiles at 100 and 200 layers and 128-pixel tiles at 300 through 500.

A separate StackMFF V2 run fused 500 RGB16 TIFFs at 7680 × 4320 on the
RTX 4060 Laptop GPU with PyTorch CUDA. Registration and exposure matching
were off. The run used 2,040 tiles of 128 × 128 with zero overlap and took
2,296.87 s in the fusion stage. Peak process-tree RSS was 2.49 GiB, peak
process-tree commit was 6.12 GiB, and temporary mappings peaked at 0.62 GiB.
The exported TIFF matched the quantized pixels on read-back. The inference
session calls accounted for 752.80 s of the fusion stage.

## Switching fusion methods on the same stack

The Windows desktop rendered six compressed 512 × 320 RGB16 TIFFs using ECC
and CPU fusion. One run started with StackMFF V3 and switched through
OpenFocus B, StackMFF V1, OpenFocus C, StackMFF V2 and OpenFocus A. A second
run started with V2 and continued through A, V3, B, C and V1. Both orders
produced identical TIFF pixel hashes for each method.

Only the first render of each order ran ECC. The first StackMFF render computed
the shared exposure gains and prepared tiled source frames. Later StackMFF
renders reused them across intervening OpenFocus renders. Disabling exposure
matching for V2 produced the same pixels as a fresh render with matching off.
Prepared and retained aligned pixels share a 2 GiB retention limit.

## StackMFF on an RTX 4060 Laptop GPU

The Windows desktop render worker fused 29 registered 4096 × 3072 photographs
with identical input pixels for each backend. The common crop was 4055 × 3043.
Each render used the Balanced resource mode and 88 tiles. V1 and V3 ran both
512 × 512 and 384 × 384 inference on every tile. V2 ran 512 × 512 once per tile.

| Model | DirectML | PyTorch CUDA | TensorRT | Channels equal to DirectML with TensorRT | Largest difference (8-bit codes) |
|---|---:|---:|---:|---:|---:|
| V1 | 149.2 s | 132.5 s | 134.9 s | 99.9977% | 18 |
| V2 | 96.1 s | 78.3 s | 67.0 s | 99.9990% | 5 |
| V3 | 199.1 s | 115.1 s | 111.8 s | 99.9993% | 1 |

Each time is one complete fusion stage with a reused alignment and previously
compiled TensorRT plans. The job reports confirmed GPU execution throughout.
The engines were ONNX Runtime DirectML 1.23.0, PyTorch 2.5.1+cu124 and TensorRT
10.4.0. A first TensorRT inference with compilation and validation took 33–41 s
per new model and input shape on this machine, after worker startup. Once warm,
the median TensorRT time for one 29-frame 512 × 512 tile was 234–240 ms across
the three models, including the round trip to the worker. FP32 engines can
produce different final channel values, as the image comparison above shows.

## OpenFocusAlign warps, source digests and TIFF strips (unreleased)

OpenFocusAlign's deferred warps now use the exact OpenCL Lanczos4 warp that
ECC and Homography share. The accelerator takes the transform's inverse map as
OpenCV's `WARP_INVERSE_MAP` consumes it; the entry is proved against OpenCV on
its first use in a process, as forward matrices are, and a declined warp keeps
the OpenCV path. On the OpenCV path a row-mode fusion job lends its idle
workers to the warp, as it does for ECC. Inside a render scope a source file is
hashed once: the digest is reused only while the file keeps its size, write
time, file identity and change time, and anything else hashes the file again.
On Windows this relies on the NTFS change time; other volumes hash every time,
as before. TIFF pages with four or more LZW, Adobe Deflate, ZSTD or PackBits
strips decode runs of strips in parallel instead of one pool task per strip.

Measured on 2026-11-29 on a Ryzen 9 7945HX with 16 GiB RAM and an RTX 4060
Laptop GPU, Windows, from a source checkout without
`core._openfocus_native` (Numba kernels). Each input is ten 3000 × 2000 frames.
The table gives the median whole-process wall time of the CLI, including
interpreter start, for main at `d299350a` and for this change, and the median
of the per-pair quotient (this change ÷ main) of three pairs. The first run of
each pair alternated, and other work shared the machine.

| CLI run | Input | main (s) | This change (s) | Per-pair quotient |
| --- | --- | ---: | ---: | ---: |
| OpenFocus B, OpenFocusAlign | RGB16 LZW TIFF | 8.36 | 6.30 | 0.77 |
| OpenFocus A, OpenFocusAlign | RGB16 LZW TIFF | 8.02 | 6.00 | 0.75 |
| OpenFocus C, OpenFocusAlign | RGB16 LZW TIFF | 8.28 | 6.87 | 0.78 |
| OpenFocus B, ECC | RGB16 LZW TIFF | 8.11 | 6.74 | 0.73 |
| OpenFocus B, Homography + ECC | RGB16 LZW TIFF | 10.53 | 8.56 | 0.82 |
| OpenFocus B, OpenFocusAlign, `--cpu` | RGB16 LZW TIFF | 7.89 | 6.74 | 0.88 |
| OpenFocus A, OpenFocusAlign, `--cpu` | RGB16 LZW TIFF | 12.86 | 6.55 | 0.54 |
| OpenFocus B, OpenFocusAlign | RGB8 JPEG | 4.96 | 5.26 | 0.96 |
| OpenFocus B, ECC | RGB8 JPEG | 5.28 | 4.65 | 0.94 |

Repetitions of the same run differed by up to 2.7 s, and the JPEG quotients
ranged from 0.88 to 1.10, so JPEG renders are unchanged within that noise. One
3000 × 2000 RGB16 frame takes 15.9 ms in an OpenCL warp dispatch against 332 ms
in the single-threaded OpenCV warp it replaces, and a 43 MB LZW page of 2000
one-row strips decodes in 76 ms instead of 131 ms through tifffile. Nineteen
CLI renders of these inputs, whole-frame, tiled, with a depth map and on the
CPU, were identical byte for byte to main. Peak memory and the frozen
application's native kernels were not measured for this change.

## Release-build accelerators and TIFF source preparation (unreleased)

The exact OpenCL accelerators admitted only the OpenCV 5.0.0 Windows build.
Desktop releases install with NumPy 1.x on Python 3.12 and resolve OpenCV
4.11.0, so a released application proved neither the Lanczos4 warp nor ECC's
`INTER_AREA` reduction and used the CPU for every warp and reduction. Both
builds now pass the admission: the same compiler flags and generic CPU paths.
On a real device each kernel reproduced its OpenCV result pixel for pixel on
both builds, over the hardware checks of the test suite and 128 random frames
per kernel.

TIFF pages whose strips are stored back to back, as libtiff and tifffile write
them, read one run of strips at a time inside the decoding tasks, and in the
host byte order each strip decodes straight into its rows. Such a page resolves
within twice its decoded size plus its compressed bytes, a bound the source
descriptor carries from its header, so OpenFocusAlign prepares up to four
sources at a time where one fitted before. The idle render child builds the
OpenCL programs of OpenFocus B and of the deferred warp during its warmup.

Measured on 2026-11-30 on the same machine in a release-like environment:
CPython 3.12.16, NumPy 1.26.4, OpenCV 4.11.0.86, Numba 0.68.1 and the
`core._openfocus_native` module of the 2.1.0 desktop build. The table gives
the median whole-process wall time of the CLI, including interpreter start,
for main at `fbb2aef9` and for this change, and the median of the per-pair
quotient (this change ÷ main) of three pairs. The first run of each pair
alternated, and other work shared the machine.

| CLI run | Input | main (s) | This change (s) | Per-pair quotient |
| --- | --- | ---: | ---: | ---: |
| OpenFocus B, OpenFocusAlign | 10 × 3000 × 2000 RGB16 LZW TIFF | 6.04 | 5.11 | 0.83 |
| OpenFocus B, OpenFocusAlign | 8 × 6000 × 4000 RGB8 JPEG | 6.59 | 5.60 | 0.78 |
| OpenFocus B, OpenFocusAlign | 8 × 6000 × 4000 RGB16 LZW TIFF | 19.01 | 9.05 | 0.48 |
| OpenFocus A, OpenFocusAlign | 8 × 6000 × 4000 RGB8 JPEG | 7.62 | 4.44 | 0.60 |
| OpenFocus C, OpenFocusAlign | 8 × 6000 × 4000 RGB8 JPEG | 7.68 | 4.58 | 0.58 |
| OpenFocus B, ECC | 8 × 6000 × 4000 RGB8 JPEG | 7.09 | 6.11 | 0.84 |
| OpenFocus B, Homography + ECC | 8 × 6000 × 4000 RGB8 JPEG | 11.09 | 9.51 | 0.84 |

On the 6000 × 4000 RGB16 TIFF stack, registration fell from 5.7 s to 2.5 s and
the deferred warps from 9.1 s to 2.2 s. One such frame decodes in about 170 ms
against 300 ms before. Building the OpenCL programs takes 0.7–0.8 s, which the
warmup moves off the first render of a process. Two earlier three-pair runs of
the same renders, against main at `509164fa`, gave quotients within 0.1 of
these for every render. Twenty-seven CLI renders of these inputs,
whole-frame, tiled, with a depth map and on the CPU, were identical byte for
byte to main. Peak memory was not measured for this change.

## ECC after Homography (unreleased)

With Homography followed by ECC, the second step downsamples the frames the
first step warped. Those frames were deferred, so ECC resolved each one with
a CPU Lanczos4 warp on a pool thread: the exact OpenCL warp was out of scope
there, and a pool thread would not have seen it. Estimation now lends the
accelerator to the workers that prepare frames, and only when an input
carries a deferred perspective warp. ECC alone builds no accelerator, and
each stage still defers its own warps to the render. The accelerator's first
use, which builds and proves the program, thereby falls in registration
instead of at the render's first deferred warp. Other registration methods
run the same code as before.

Measured as in the previous section, with seven pairs and against main at
`97fa138a`. A second run of seven pairs was taken against the previous main,
`41abb358`; each cell shows the second run after the first.

| CLI run | Input | main (s) | This change (s) | Per-pair quotient |
| --- | --- | ---: | ---: | ---: |
| OpenFocus B, Homography + ECC | 8 × 6000 × 4000 RGB8 JPEG | 10.66 / 10.14 | 8.09 / 8.30 | 0.75 / 0.82 |
| OpenFocus B, ECC, unchanged code | 8 × 6000 × 4000 RGB8 JPEG | 7.34 / 7.37 | 7.67 / 7.80 | 1.07 / 1.11 |

Every pair of the Homography + ECC stack was faster with the change, by
1.3 s to 3.8 s in the first run. Its registration fell from a median of
5.2 s to 4.2 s and its deferred warps from 1.3 s to 0.6 s, while fusion
stayed at 1.1 s. The ECC row executes the same code on both sides, and its
two quotients show how far the machine's load moves a whole render.
Twenty-seven CLI renders of these inputs, whole-frame, tiled, with a depth
map and on the CPU, were identical byte for byte to main. Peak memory was
not measured for this change.

Launching the warp kernel in one-column work-groups was measured as well and
left out. It shortened ECC's full-crop warps but made the region warps of
OpenFocusAlign, which the default flow uses, up to 78 % slower.

## Diagnosing a slow render

Local logs record the plan used by each render. Optional profiling measures
time and memory use per stage.

| | Render profile | Detailed logging |
|---|---|---|
| Answers | How long each stage took, and what it cost in memory | Which plan, tile size, directory and thread count were chosen, and why |
| GUI | Available through the local control channel | **Help → Report a Problem → Open Logs Folder** |
| CLI | `--profile-performance [FILE]` | `--log-level debug` |
| Agent control | `option.set name=profile_performance` enables profiling for `render.result` | `option.set name=debug_logging` overrides the detail for this session |
| Result | A report: text summary and JSON | `DEBUG` lines in the session log |

### Render profile

The next render collects a report in the process that renders (the isolated
render process for the desktop application). The report returns with the result,
including a partial report when the render is cancelled or fails. The local
control channel exposes the report in `render.result` for the current session.
Each profiled render also logs one compact `render.performance`
event (without tile coordinates), so a feedback export contains it.

On the command line, `--profile-performance [FILE]` applies to a single,
non-grouped run. The summary goes to stderr; with `--json` the report is added
under a `performance` key; with FILE it is also written there. stdout stays
machine-readable with `--json-progress`, and exit codes are unchanged.

When profiling is off, every stage call returns one shared no-op context manager:
no clock is read and nothing is allocated. Output is identical with profiling
on or off (tested for whole-image and tiled renders). On one machine a stage
cost about 0.3 µs when off, 1.2 µs when on and 4 µs for a major stage; the
25-second example below made 128 stage calls and 198 cache updates, well under
a millisecond in total.

#### Reading the summary

This is an abridged summary of an 8-frame 1200×900 synthetic stack: ECC
alignment, StackMFF V3 on the CPU with 4 threads, tile size 512, overlap 128.
It illustrates the format; it is not a benchmark.

```text
Outcome: completed   wall time: 25.09 s   peak memory: 1.46 GiB
Threads (0 = automatic): plan_attention_inference=[4], plan_neural_tiles=[4], requested=4, session_intra_op=[4]
Tiling: block_requested=512, block_after_memory_plan=512, block_effective=512, count=6, overlap_effective=128, redundancy=0.4525, ...
Sessions: created=2, hits=10, evictions=0, construct_ms=558.232, ...

Where the time went (self time, share of wall time):
   46.1%       11.57 s  render/registration/step.ecc  x1
   26.3%        6.59 s  render/fusion/tiled/tile/runner/probabilities/logits.full/session.run  x6
   14.5%        3.64 s  render/fusion/tiled/tile/runner/probabilities/logits.reduced/session.run  x6
    3.3%      829.7 ms  render/fusion/tiled/tile/resolve_region  x5
    3.1%      778.6 ms  render/fusion/exposure_gains  x1

Stages in execution order (total / self):
render: x1 24.62 s / 2.9 ms  cpu 1 min 24 s  peak memory +1.35 GiB
  registration: x1 11.57 s / 3.2 ms  47.0% of parent  cpu 40.45 s  peak memory +423.89 MiB
    step.ecc: x1 11.57 s / 11.57 s  100.0% of parent
  fusion: x1 13.05 s / 10.2 ms  53.0% of parent  cpu 43.80 s  peak memory +953.81 MiB
    exposure_gains: x1 778.6 ms / 778.6 ms  6.0% of parent
    tiled: x1 12.26 s / 11.6 ms  94.0% of parent
      tile: x6 12.02 s / 0.3 ms  98.1% of parent
        ...

On other threads (summed across threads, may exceed wall time):
  registration.estimate: x7 40.48 s, longest 6.36 s
  registration.prepare: x8 778.4 ms, longest 133.5 ms
  source_decode: x8 427.9 ms, longest 87.8 ms
```

- **Where the time went** ranks stages by *self* time: time spent in the stage
  itself, excluding its child stages. Self times of the whole tree add up to
  the wall time of the measured stages. Start here.
- **Stages in execution order** is the full tree. `total` is inclusive wall
  time. Sibling stages never overlap, so they add up within their parent.
- Major stages also show process CPU time (all threads; more than wall time
  means parallel work) and how far the stage raised the process's **peak
  memory**. A stage that shows no growth stayed under the earlier peak.
- **On other threads** lists work done in pools, such as registration's pair
  estimation or classical tiles. Those totals are summed across threads, can
  exceed wall time and are never added to the tree.

What usually bounds a render:

- **Inference:** `session.run` dominates. Compare thread counts; more threads
  are not always faster.
- **Sessions:** `sessions.created` is much larger than the number of distinct
  shapes, `miss_reasons` show `evicted`, and `construct_ms` is a noticeable
  share.
- **Tiling:** `redundancy` is the share of pixels computed more than once
  because tiles overlap; `block_requested` → `block_after_memory_plan` shows a
  tile size reduced to fit memory. StackMFF V1/V3 then reduce the overlap in the
  same proportion (`overlap_requested` -> `overlap_effective`), so a halved
  tile keeps the requested share of overlap instead of doubling it. The
  overlap is not scaled below 128 pixels: a default tile reduced to 256 keeps
  overlap 128.
- **Frame access:** `resolve_region`, `materialize`, `exposure_gains` or the
  resolution cache's `put_ms` are significant, or `degraded_events` > 0 (the
  cache stopped and frames are decoded again).
- **Registration:** `registration.estimate` or `registration.features` under
  *On other threads*, against the `registration` stage's wall time.

#### Report schema (version 1)

`dumps()` writes sorted keys and a fixed schema, so two reports compare with any
JSON diff.

- `outcome` (`completed`, `cancelled` or `failed`), `wall_ms`, `finished_at`
  (local time), `operation_id` (the `render` log scope; GUI renders).
- `stages`: one entry per stage path. `count`, `total_ms` (inclusive), `self_ms`,
  `mean_ms`, `min_ms`, `max_ms`, `order` (first-entered position), `parent`,
  `pct_of_parent`; major stages add `process_cpu_ms`, `peak_rss_bytes` and
  `peak_rss_growth_bytes`.
- `concurrent`: stages timed on other threads, with `count`, `total_ms`,
  `mean_ms` and `max_ms`.
- `threads`: `requested` (0 means automatic) and every value later derived from
  it: `plan_neural_tiles`, `plan_attention_inference`, `session_intra_op` (the
  values given to ONNX Runtime) and `tile_workers` (classical tiles).
  `runtime.automatic_threads` shows what 0 resolves to per resource mode.
- `tiling`: `block_requested` → `block_after_image_clamp` →
  `block_after_memory_plan` → `block_effective`; `overlap_requested` and
  `overlap_effective`; `count`; `coords` (the first 256; omitted from the log
  event); `clipped_area_ratio`, `redundancy`, and for methods that pad tiles
  `pad_alignment` and `padded_inference_area_ratio`.
- `sessions`: `created`, `hits`, `evictions`, `clears`, `construct_ms`,
  `hash_ms`, and `keys` listing each model file name, shape, device and thread
  count with `runs`, `hits` and `miss_reasons` (`first_use`, `new_shape`,
  `new_key_same_shape`, `evicted`, `cleared`).
- `cache.by_kind`: resolution-cache counters (`lookups`, `hits`, `misses`,
  `puts`, `bytes_written`, `put_ms`) for `source`, `processed` and `crop`
  entries, plus `degraded_events` and `peak_retained_bytes`.
- `slowest_tiles`: the ten slowest tiles of a neural render with coordinates,
  frame count, sessions created during the tile and self time per stage.
- `render` (method, frames, output shape, device, peak RSS), `runtime` (version,
  commit and dirty flag when run from a checkout, dependency versions, OS, CPU
  topology), `unmeasured` (known gaps) and `profiler_errors`.

Reports contain no pixels, EXIF data or source paths; the model is identified
by its file name.

#### Limits

- Stages are timed at meaningful boundaries, not inside per-frame or per-row
  loops. Neural tiles are timed individually; classical tiles run in a pool and
  appear under `concurrent`.
- A stack decoded by the loader before the render is not timed; lazily decoded
  sources appear as `source_decode`. Saving is timed by the CLI only.
- Peak memory is the process high-water mark (`getrusage` /
  `PeakWorkingSetSize`). Growth is attributed to the stage during which the
  mark rose; a stage below the earlier peak shows none.
- Preview, ROI and compare renders are profiled like any render; batch jobs,
  depth maps and mosaics are not.

### Detailed logging

Each desktop session and its isolated render process write detailed (`DEBUG`)
local logs by default. Open them from **Help → Report a Problem → Open Logs Folder**.
`--log-level` overrides the level for one CLI run and prints the log path to
stderr. `OPENFOCUS_LOG_LEVEL` selects a level before launch.

| Event | Records |
|---|---|
| `render_resources` | Process and available memory at the start and end of a render; CPU topology and what automatic threads resolve to |
| `execution_plan` | Each plan: workload shape, fixed and per-worker bytes, available RAM, budget, workers, native threads, reasons |
| `neural_tile_plan` | Requested tile, the tile that fits, its working set and the RAM ceiling |
| `fusion_tiling` | Requested and effective tile size and overlap, tile count, workers |
| `fusion_tile` | One line per tile: coordinates and elapsed time |
| `scratch_selected` | The temporary directory bound to the job, bytes required and available |
| `heavy_job.waited` | Time spent waiting for another heavy job to release the lease |

Other `DEBUG` lines come from the source cache, the frame resolution cache and
neural inference. Logs can contain file paths and stay on the machine until a
person shares them. A log rotates at 1 MB with three backups per process, so a
very long detailed render keeps only its most recent part.

### ONNX Runtime operator traces

Set `OPENFOCUS_ORT_OPERATOR_PROFILE=1` to enable ONNX Runtime's own profiling
for CPU sessions, and optionally `OPENFOCUS_ORT_PROFILE_DIR` (default:
`ort-traces` in the logs folder). Each session writes a Chrome-trace JSON file,
named after its shape and thread count, when it is evicted or cleared and at
process exit. Without the variable, `SessionOptions` are unchanged; no setting
in the application enables it. Accelerated sessions keep their existing one-run
placement profile. A trace records every node of every run: expect a large
slowdown and large files, so trace short renders only. Open a trace in
`chrome://tracing` or [Perfetto](https://ui.perfetto.dev).

### Native profiling on Linux

Desktop renders run in a spawned process named `OpenFocus render`
(`pgrep -f 'OpenFocus render'`); CLI renders run in the CLI process.

```bash
perf stat -e task-clock,context-switches,cpu-migrations,page-faults -p PID -- sleep 30
perf record -g -p PID -- sleep 30 && perf report --no-children
```

With the common `kernel.perf_event_paranoid` = 2, only user-space samples of
your own processes are available. Many virtual machines expose no hardware
counters; `task-clock` and `perf record -e cpu-clock` still work.

### StackMFF V3 CPU benchmarks

`tools/stackmff_cpu_benchmark.py` measures the StackMFF V3 CPU path with the
render profile above. Each configuration runs in its own subprocess with an
isolated data, log and scratch directory, so user settings and photographs are
never touched. Input is a deterministic synthetic stack, recorded with its seed
and SHA-256 hashes. A result records the commit and dirty flag, the tool's own
SHA-256, dependency versions, CPU topology, and both requested and effective
settings. All runs are CPU-only.

```bash
python tools/stackmff_cpu_benchmark.py sweep    --smoke   # thread sweep, one tile
python tools/stackmff_cpu_benchmark.py sessions --smoke   # recorded + synthetic eviction replay
python tools/stackmff_cpu_benchmark.py tiling   --smoke   # overlap / tile size + image differences
python tools/stackmff_cpu_benchmark.py cache    --smoke   # resolution cache by entry kind
python tools/stackmff_cpu_benchmark.py overhead --smoke   # profiling off vs on, alternating
```

`--smoke` finishes in seconds and checks that the counters work; its timings
are not performance figures. `--full` uses the geometry of a recorded 82-frame
render, which the tool calls historical: a 1040×778 output, tile 389, overlap
256. On its own it only prints the plan with a time and RAM estimate; add
`--confirm` to run it. `--json-output FILE` writes a result that compares with another run
using any JSON diff. `--threads`, `--frames`, `--height`, `--width`, `--block`
and `--overlap` change the workload; `overhead --baseline-root DIR` also times
another checkout; `tiling --diff-images DIR` writes per-configuration
difference images. Sweeps use the Maximum resource mode, and thread counts
above its capacity are listed as skipped.

Each run writes completed configurations to a JSON Lines checkpoint and prints
its path to stderr. With `--json-output FILE`, the checkpoint starts at
`FILE.partial.jsonl`; otherwise it starts at `BENCHMARK.partial.jsonl` in the
current directory. If that path already exists, a numbered suffix selects a new
file, preserving earlier runs. Planning alone creates no checkpoint. A successful
JSON-output run removes its own checkpoint after writing the result; stdout runs
keep theirs. Interrupted runs and runs with worker failures retain their
checkpoints. Worker failures produce a nonzero exit status while other
configurations continue and their results remain available.
Overhead results list failures by arm and repetition; checkpoints identify the
arm for each measurement, including baseline runs. Output identity is reported
as indeterminate when any requested arm has no successful measurement.

#### Measurements (2026-11-09)

One machine: i7-10875H (8 cores, 16 threads, no CPU quota), Linux, Python
3.13.18, ONNX Runtime 1.23.2, NumPy 2.5.4, OpenCV 5.0.0. Synthetic 82-frame
1040×778 stack, seed 20261108, soft mode, 2 threads unless stated, clean
checkouts of the revisions that introduced the tool. They are single-machine
observations, not a specification.

- **Threads** (`sweep`, one 82×448² tile, warm median of 3): 1 thread 20.43 s,
  2 16.88 s, **4 12.74 s**, 6 13.25 s, 8 14.79 s; output identical at every
  count. More threads than four were slower on this CPU.
- **Sessions** (`sessions`): replaying 40 logged lookups that build 20 sessions
  takes 4.2 s (0.21 s per session, model hash 0.05 s). Session churn is cheap
  next to roughly 10 s of inference per tile.
- **One render** (`cache`, tile 389, 20 tiles, 314 s): `session.run` 283 s
  (90 %); region resolution 20.4 s (6.5 %), of which 1,640 one-use crop puts
  (697 MB, never read again) cost 14.3 s (4.6 %); session acquisition 4.6 s;
  per-tile `plan_attention_inference` 1.6 ms. Tile regions are no longer
  written to the resolution cache; `crop` counters now cover retained crops
  such as a region of interest.
- **Tile size and overlap** (`tiling`, reference 448 / 224):

| Tile / overlap (requested→effective) | Tiles | Sessions | Padded area | Fusion | Mean / max difference |
|---|---:|---:|---:|---:|---|
| 389 / 256→194 | 20 | 20 | 4.65× | 339 s | 0.060 / 13 |
| 448 / 224 | 15 | 2 | 3.72× | 289 s | reference |
| 448 / 128 | 9 | 2 | 2.23× | 148 s | 0.051 / 6 |
| 448 / 64 | 6 | 2 | 1.49× | 99 s | 0.055 / 9 |
| 256 / 224→128 | 48 | 2 | 3.89× | 287 s | 0.076 / 13 |

  Fusion time follows the padded inference area. The same 389 render took 314 s
  in `cache` and 339 s here, so differences under about 8 % are within
  run-to-run spread. The differences are on synthetic data and say nothing
  about visible seams on real photographs; do not choose a default from speed
  alone.
- **Memory:** measured peak RSS was 1.6–1.7× the planner's working-set
  estimate (8.0 GB for one 448 tile, 9.41 GB for the 389 render), and a
  640-pixel tile exceeded a 14 GiB limit.
- **Profiling overhead** (`overhead`, 5 off / 5 on alternating, the 389 render):
  off median 303.56 s (302.29–329.36), on 303.49 s (302.22–355.52), −0.02 %;
  all ten outputs identical. A 12-frame workload measured +0.59 % for
  profiling off against the code before profiling and −0.98 % for on against
  off, both inside the spread. These used the profiler's first revision, on
  an idle machine; a later 12-frame run on a busy machine spread from 25 to
  38 s within each arm and was discarded. Run `overhead` on an idle machine.

A 1040×778 output is narrower than the default 1024 tile, so the tile is
clamped to 778 and then halved for memory to 389. Edge tiles then pad to 384
instead of 448, which gives seven session shapes for a two-entry CPU session
cache: the reason for 20 sessions in the first row of the table. A 448 tile
needs two.

#### Thread recheck (2026-11-13)

Same machine and software, `sweep --full`, 3 warm repetitions, after the
deferred-warp thread changes. Seconds are warm medians of the whole tile.

| Tile | Mode | 1 | 2 | 4 | 6 |
|---|---|---:|---:|---:|---:|
| 24×256² | soft | 1.719 | 1.214 | 1.115 | 1.099 |
| 24×256² | hard | 1.788 | 1.447 | 1.266 | 1.265 |
| 82×448² | soft | — | 15.215 | 12.695 | 12.335 |
| 82×448² | hard | — | 15.031 | 12.772 | 12.529 |

Output hashes were identical across thread counts within each mode. Two to
four threads saved 15–17 % on the 448 tile; four to six saved 2–3 %, and on
2026-11-09 six was 4 % slower than four. The four-versus-six difference is
inside run-to-run spread, so the thread policy is unchanged: StackMFF uses
the render's planned thread count. Peak process RSS was 8.57–8.61 GB for the
448 tile against a 5.41 GB planner estimate (1.59×, consistent with the ratio
above). For the 24×256 tile it was 0.95 GB against 0.45 GB; at that size the
process baseline (runtime, model, libraries) dominates, so the ratio does not
describe the per-tile working set.

## Consecutive desktop renders

A full tiled StackMFF render can retain its disk-backed prepared pixels for
the next render on the same stack. V1, V2 and V3 can reuse that snapshot in any
order. A compatible render with another fusion method can run between them.
The cache key includes the selected sources in order, registration and exposure
matching. Each source is revalidated on use. The retained preparation and
aligned pixels share a 2 GiB budget. Renders above the limit still use per-job
scratch and can reuse matching registration transforms.

On Windows 11, a CPU render of six 512 × 384 RGB16 frames with exposure
matching took 2.97 s in the render process. After running OpenFocus A, StackMFF
V1 and V2 in between, the same V3 render took 2.47 s with identical exported
pixels. The three intervening and repeated StackMFF cache hits performed zero
source decodes and skipped exposure statistics. Turning exposure matching off
and back on triggered fresh preparation.

Desktop startup can precompile the shared B/C CPU depth recurrence in a
low-priority subprocess after a quiet interval. The process requires spare RAM
and exits when foreground work needs it. On the test machine the recurrence
took 5.63 s to compile fresh and 1.20 s to load from the compiled cache. An
actual B render request reaped the idle compiler within 139 ms and completed.

## Current bounded execution (unreleased)

OpenFocus A/B/C bound concurrency to one admitted parallel layer at a time.
A can produce responses in a frame window or select winners as each response
row is computed. B finishes global depth before visiting contributing source
regions. C builds the weighted detail pyramid in source order using two
rolling Gaussian buffers. Activity and detail selection keep the first frame
when scores tie. A worker budget includes results waiting for reduction and
original-size conversion before resizing. Explicit spatial tiles borrow the
parent's lease and keep their private OpenFocus child execution serial.

Repeated source consumption retains each immutable source's exposure gain as
a scalar and validates sources when resolving pixels. B's activity pass shares
one gray-resampling axis plan across its workers and writes integer depth codes
directly. C's depth export remains a separate calculation from C fusion.

The decoded source cache evicts old entries before admitting an incoming decode.
An existing consumer keeps its array views valid after eviction; the cache no
longer pins an entire old cache while the decoder allocates its next frame.
A stores selected codes as uint16 and accumulates focus-weighted source codes
for low-detail background blending. Accumulators above 32 MiB use temporary
row-windowed mappings. Bands that have enough response to skip background
blending can bypass those mappings. A releases its accumulators before the
common float32 output conversion.

OpenFocus B fusion and B/C depth exports use half-resolution gray processing.
Their 64-node gray kernel stores normalized float32 coefficients and evaluates
vertical then horizontal taps with explicit LLVM float32 FMA. Intermediate
float storage is limited to 128 rows per worker. B/C confidence uses the
absolute difference between maximum activity and the sum of per-frame
activity divided by frame count, followed by a 4096-node percentile/square-root
guide. Q12 smoothing runs horizontally then vertically with an even minimum
weight of two; a zero smoothing radius skips filtering. Both snap the half-size
depth with correction truncated toward zero, then expand it to the canvas.
B also measures full-resolution fine detail and corrects the depth when a
strong, unambiguous signal was lost during downsampling. The corrected depth
is shared by B's depth export and whole-frame or tiled fusion.
JPEG stacks are decoded and warped at full size before the gray planes are
halved. A half-size JPEG decode is cheaper but noisier in smooth areas, and
aligning it softens every photo except the reference, which then wins in soft
areas.
For color sources, both methods form depth gray codes before resizing using an
equal-channel sum scaled by 85/256. Eight-bit samples enter that calculation
at 256 codes per value; 16-bit samples retain their input code precision.

B/C's Q12 recurrence runs in the native C++ kernel, with plain NumPy as the
last fallback. Parallel producers use private RAM scratch only after their full
resident envelopes fit; serial low-RAM work and global maps retain temporary
mappings.

Native pool limits belong to the owner thread. Workers and late initializers
join before BLAS/OpenMP limits and the caller's OpenCV thread count are restored,
including cancellation. Cold direct calls capture OpenCV state before loading
the planning modules, whose import configures OpenCV's own parallelism.
OpenCV parallel regions are explicitly disabled with `setNumThreads(0)` during
these scopes. On macOS GCD, a positive setting of one still reports the host's
pool capacity from `getNumThreads()`; zero reports the disabled state correctly.

Default A hard selection also uses its Q4 integer response for normalized float
inputs and resizing. A warm three-frame smoke compared the former floating
response with the integer response at 513×515 and after resizing to 257×259.
All five tested input paths produced identical pixels and preserved sources.
Normalized float sources are area-resized in their documented 0-255 sample domain
before native code quantization; registered extensions retain the same order.
The affected full-resolution paths had these traced temporary-allocation peaks:

| A input | Floating response | Q4 response |
|---|---:|---:|
| RGB float32, 513×515 | 17.19 MiB | 10.66 MiB |
| Grayscale float32, 513×515 | 13.17 MiB | 6.63 MiB |

These are warm `tracemalloc` peaks for small inputs, not process RSS or large-stack
acceptance. The native unsigned-input hard path already used Q4 before this change.

Guided Filter, DCT, GFG-FGF, DTCWT and neural preparation use frame/strip passes
and mapped intermediates where applicable. Full outputs, decision maps,
reconstruction buffers and native decoder work still need admission; temporary
mappings need disk space. BGRA tile conversion writes into mappings, and a
resize-capable tiled method stages one full resized source at a time before
building its target-coordinate tile grid. DCT still requires a fixed grid.

The shared final bit-depth conversion uses chunks of at most 131072 samples.
Its output shares RAM admission or falls back to a retained temporary mapping;
clipping, scaling and rounding do not allocate whole-image float copies. The
same helper serves CLI, GUI, comparison and batch consumers, preserving native
uint16 low bits and round-to-even behavior for strided, read-only inputs.
Output preparation avoids an unconditional full-image copy when no label
applies. Drawing an applicable label can still allocate a new image.

OpenFocus alignment reuses reference preparation and writes full-resolution
Gaussian, gain and warp scratch to mappings. Gaussian strips preserve the
original float32 reductions. Progress covers transform estimation and output
creation; cancellation waits for any current native call to return. Weak
matching can remain expensive on low-detail or repeated textures.
Deferred registration/fusion bind a local scratch volume from source metadata
before resolving pixels. Optional whole-stack staging and bounded live-workspace
hints guide placement separately; they do not reserve disk for RAM-only work.
Retained processing frames open the same scoped admission when resolved later,
so temporary mappings survive until their final views are released. Explicit
temporary-directory choices stay saved; an unavailable directory falls back
with a warning, while a full selected disk remains binding.
ECC's stage CPU budget includes frame preprocessing and transform estimation
together. Both use one worker pool, allowing several sources to decode while
adjacent prepared frames are estimated. The admitted worker count bounds native
calls. At most that count plus one distinct prepared frames are retained,
counting both frames of every unfinished estimate, since estimates can finish
out of order; tasks drop their frames before reporting completion. RAW
decoder OpenMP work stays serial inside each worker.
The owner also scopes the limit for process-wide OpenMP runtimes and restores
the previous setting after all workers have stopped, including on failure.
Completed frames remain available for their adjacent pairs without polling
them repeatedly while other work runs. Cancellation and failures drain native
calls before releasing the stage's resources. A one-thread request keeps
preparation and estimation on the calling thread.
Registration materialization follows the request's thread
limit and resource mode. A serial deferred warp can borrow idle threads only
when the active OpenCV backend can be shown to enforce the limit; unknown or
unbounded backends keep native parallelism disabled.

ECC can reuse the result of a successful ordered pair of identical prepared
gray planes. The cache is local to a render and holds up to 32 transforms.
When a deferred integer-image warp is an exact in-bounds translation, it
copies the matching crop directly. General transforms use OpenCV Lanczos4.

#### ECC preparation measurements (2026-11-13)

The first 12 frames of a real 5220×3912 Olympus ORF stack were registered
with `ImageRegistration('ecc', defer_warps=True)` inside `render_scope`,
comparing the revision before this change with this change. Each run used a
fresh process, with the RAW files already in the page cache and no cgroup
memory limit. After one discarded warm-up pair, seven repetitions alternated
the arm order. The timings cover registration only, not deferred output
warping or fusion. Same machine and software as the StackMFF measurements.

| Source scale, threads | Before median / p95 | After median / p95 | Peak RSS before → after |
|---|---:|---:|---:|
| 0.11, 2 | 6.673 / 6.767 s | 4.114 / 4.401 s (−38 %) | 319 → 409 MB |
| 1.0, 4 | 17.673 / 23.585 s | 9.718 / 10.234 s (−45 %) | 1.92 → 2.31 GB |

p95 is the nearest rank of seven samples. The 23.6 s full-resolution sample
before the change is a shared-machine outlier; an earlier set of runs saw
before-change samples up to 28.8 s. Every run produced the same alignment
plan hash per scale (source identities and digests, matrices, crop and
order). One end-to-end OpenFocus B render (ECC, CPU, 4 threads) of the same
12 full-resolution frames wrote identical uint16 pixels before and after the
change, and so did one render of the six demo JPEGs.

The added RSS is the concurrent RAW decodes, which the stage's per-worker
admission already charges. Decodes are still admitted against the memory
available at the time. Under a 12 GiB cgroup memory limit, that admission
drained concurrent decodes to nearly one at a time, and both arms took
16.5–17 s at full resolution. The gain therefore depends on memory headroom,
not only on the thread count.

Alignment plan manifests and encoded aligned images share the alignment cache
budget. Accounting covers manifest file bytes and encoded image bytes, not all
filesystem allocation. Evicted plans are estimated again; source files are not
cache entries. Eviction is best effort if deletion fails.

Tiled StackMFF V2 writes expected layer positions directly when a regular grid
covers every pixel of the padded image exactly once. This saves 48 MiB of
weight storage on a 4096 × 3072 canvas. The depth normalization uses the full
padded image. Shifted edge tiles and feathered overlaps still accumulate weights.

Grouped fusion checks temporary disk capacity with the shared safety reserve
before writing intermediate results. This check does not reserve disk space;
other activity can consume space afterwards and cause a write to fail. Direct
classic-backend directory input uses the shared image scan and natural order;
it can include images omitted by older directory handling. Existing ordered
list input retains its supplied order.

HDR mosaic planning stages bracket colors and coverage in the captured scratch
directory. It reuses the first bracket's mappings for the merged low sample and
closes all region leases before retaining the plan. Merge workspaces remain
admitted per bracket group; retaining multiple groups does not retain their
decoded low canvases in RAM.
Mosaic scratch disk planning accounts for peak coexistence of low-resolution
images, labels and output. Label scanning uses bounded blocks; the seam solver
still admits workspace for the largest overlap. These bounds do not imply a
measured speed or memory improvement.

### GUI render isolation

`RenderManager` starts `RenderProcessWorker`, which runs the existing
`RenderWorker` pipeline in a fresh `spawn` process for each render, preview or
comparison-queue entry. A native fault or OOM kill becomes an error with the
exit code, POSIX signal or Windows NTSTATUS; the GUI and its open project stay
alive. The user can change settings and retry. No automatic retry or fallback
to in-process rendering is performed.

Path-backed sources retain their fingerprints and deferred processing steps.
Existing arrays cross as read-only mapped descriptors with their dtype,
offset and strides; heap arrays are staged to files without pickling pixels.
The child retains result maps and previews until the parent opens them and
acknowledges ownership. Parent-side owners keep transferred files until their
last views are released. Only explicitly owned files may be deleted; a
temporary-looking filename does not establish ownership. The parent records
new child scratch files and removes unaccepted leftovers after child exit.

Registered fusion/registration schemas travel as metadata; their runners retain
the existing lazy `module:callable` imports, including composite registrations.

The parent holds the heavy-job lease for the child's lifetime. Child admission
uses the tighter of its current physical headroom and the parent-approved RAM
budget, and its managed-frame allowance excludes live parent frame snapshots.
Cancellation first sets the shared event. After three seconds without exit,
only the isolated process is terminated; the GUI thread is never terminated.

Fresh processes still re-import libraries and create new inference sessions.

Within a render, decoded and deferred processed frames may be reused from the
job's selected temporary volume. The cache checks source fingerprints, leaves
space for the pipeline's mandatory staging and falls back to normal decoding
if storage is insufficient or unavailable. Its temporary files remain owned
until the last view releases them. Registration records a SHA-256 of each
source when it estimates a transform and compares it again before resampling;
when both steps read the same stored copy, that copy is hashed once. Arrays,
sources decoded again and alignment plans saved by an earlier render are
hashed every time.

Completed full-frame GUI fusion renders can also return already-cached aligned
pixels for reuse by the next render process. Aligned mappings and the neural
prepared-frame cache share a 2 GiB retention limit. If aligned mappings already
exist, a prepared cache that does not fit the remaining space is discarded.
Otherwise the prepared cache is kept, and aligned pixels are retained only if
the entire aligned stack fits in the remaining space. Retention never decodes
or copies pixels to fill a miss or calculate the budget. Each read-only mapping
travels through the normal ownership handoff and keeps its original lazy source
descriptor for fingerprint checks and metadata.
Changing the source, registration request or processing settings still uses the
existing validation and alignment-invalidation rules. Preview, ROI, sensor
cleanup and alignment-report jobs do not populate this cache. Dropping the
aligned stack and its last borrowed views releases the mappings; there is no
persistent cache across application sessions. Historical render contexts keep
the original lazy descriptors rather than owning this cache, and bounded
geometric previews also use those original descriptors.

Depth maps, batch jobs, background fill and viewport pixels retain their
existing worker paths. Standalone callers may still use `RenderWorker`
directly; the desktop render manager always uses the process boundary.


GUI previews resolve these retained frames through the background pixel worker.
Warm alignment plans validate the active stack while loading; their published
frames retain job cancellation, not the active stack's later revision predicate.

Exposure means use at most 128 contiguous float32 rows, including deferred
uint16 normalization; gain application also uses row buffers. Admission covers
the simultaneously live conversion and integer gain result before allocation.
The logical 20000×20000 RGB exposure diagnostic peaked at 30.72 MB of traced
allocation for uint8, normalized uint16 and float32 sources. This measures
temporary allocations, not process RSS or the residency of mapped source pages.

The 2026-11-07 same-source registration-preparation probe used 92 JPEGs at
8192×5464. It timed low-pass brightness and estimation-image preparation,
separately from decoding; it did not run transform search or output warping.

| Registration-preparation probe | Before | After |
|---|---:|---:|
| Preparation | 129.54 s | 61.41 s |
| Sampled process peak RSS | 872.06 MiB | 352.11 MiB |

These single-run measurements were taken on a shared machine; decoder cache
and competing activity affect timing. They establish the measured stage and
resident-memory reduction, not an end-to-end alignment speed ratio.

Source inspection retains one selected original on a worker and delivers
coalesced viewport/loupe crops capped at 4096×4096. Each request has an explicit
memory check and shares the processing lease. Source previews and aligned-stack
thumbnails also cancel cooperatively; the main window defers final close on the
Qt event loop until their native work finishes. A native 10000×10000 grayscale
smoke exercised loupe zoom, view zoom, sizing, pan and clear with a 125-MiB RSS
increase on the measured machine, below its 384-MiB probe limit. This is a
single-run observation, not a universal decoder or Qt allocation bound.

Use `tools/fusion_streaming_benchmark.py` in fresh processes for stage timings,
input order, implementation hashes, working/export pixel hashes, producer
concurrency and RSS. Compare identical sources and options; the direct adapter
entry excludes pipeline normalization/exposure/sorting/base preparation.

### Remote large-stack acceptance (2026-11-08)

GitHub Actions `Tests` run `42442414086`, commit `5833edc`, passed the remote
engineering gates on Ubuntu with Python 3.10.22, OpenCV 5.0.0 and NumPy 2.2.6.
Fusion used four allowed CPUs; native library pools remained serial. The same
sixteen 4000×4000 grayscale uint16 TIFFs entered the production BGR SourceFrame
pipeline without materializing an input stack. Fusion time includes cold
preparation/compilation. Quantization, TIFF writing and metadata readback ran
afterward; reported RSS covers those stages as well.

| Case | Allowed CPUs | Fusion / ready-open time | Peak process RSS |
|---|---:|---:|---:|
| OpenFocus A, 4000×4000×16 | 4 | 9.758 s | 984.2 MiB |
| OpenFocus B, 4000×4000×16 | 4 | 19.768 s | 875.9 MiB |
| OpenFocus C, 4000×4000×16 | 4 | 16.881 s | 819.1 MiB |
| Open 92 JPEGs, 8192×5464 | 2 | 0.211 s | 137.0 MiB |

Peak RSS is the larger of the sampled peak and the OS high-water value. Fusion
passed <=20 s and <=1024 MiB; source opening passed <2 s with a ready 768×512 BGR
display preview. All three fusion input manifests, float working hashes and
uint16 export hashes match the earlier two-CPU `6283bd9` reports exactly. These
are single runs on shared hosts; they do not establish an algorithm speed ratio
across different CPU allocations or a memory bound for every image resolution.
The user workstation retained its one-CPU/512-MiB local validation limits.

In-process fusion, comparison, depth-map and GUI batch workers reserve at least
8 MiB of native thread stack before starting. A captured ARM64 crash showed
LLVM code generation exhausting Qt's approximately 544-KiB default stack;
larger caller-configured stacks are preserved. The cold-process Qt regression
compiles and runs the native depth path and verifies exact uint16 output.

### Small-stack engineering measurements (2026-11-08)

These Windows measurements run `ImageStackLoader.load_from_filepaths` followed
by the OpenFocus C fusion pipeline. The process and its children have a
512-MiB commit limit and one-CPU affinity. A 64-pixel warm-up precedes the
ladder. Throughput divides original uint16 input MiB by fusion time; loading
is reported separately. Each ladder case ran once.
These runs use C's corrected completed-depth two-pass merge and the restored
normalized uint16 exposure path.

| Input | Load | Fusion | Input throughput | Peak process commit |
|---|---:|---:|---:|---:|
| 128×128, 2 frames | 0.010 s | 0.021 s | 3.01 MiB/s | 101 MiB |
| 512×512, 4 frames | 0.019 s | 0.094 s | 21.28 MiB/s | 111 MiB |
| 1024×1024, 8 frames | 0.031 s | 0.718 s | 22.29 MiB/s | 174 MiB |

These small local cases complement the remote acceptance above; they do not
independently establish large-stack timings or resident-memory peaks.

C expansion reuses immutable four-tap axis tables, bounded to 8 MiB and
256 geometries; eviction leaves live band readers valid. A retains direct
quarter-phase interpolation. An independent full-FIR comparison covers odd
and singleton axes, channel layouts, saturation and rounding.

A serial microbenchmark processed three 513×515 uint16 RGB pyramids, taking
the median of five warm repetitions after compilation. Pixels matched the
uncached implementation exactly. Five tables retained 107,008 bytes, took
1.835 ms to construct, and required no additional construction during warm
repetitions.

| C operation | Direct geometry | Cached geometry |
|---|---:|---:|
| Three pyramid reconstructions | 18.228 ms | 17.887 ms |
| One 13-row vertical pass | 0.0140 ms | 0.0171 ms |
| One 13-row horizontal pass | 0.0743 ms | 0.0633 ms |

These are warm microbenchmarks on a shared machine; cold table construction
and other fusion stages remain separate costs.


### Earlier same-input OpenFocus B measurement

The following runs predate the current bounded RAM and row-execution changes.

Fresh Windows processes measured the same sixteen 4000×4000 uint16 TIFFs,
in lexical filename order, with no alignment and thread limits of one or eight.
The loader expands each grayscale frame to three channels (1.536 GB of decoded
pixels). OpenCV native threads stayed at one. The baseline is `78942fb`; the
final adapter measurement is `27e3c4a`, whose fusion implementation hashes are
identical to the integrated `e6ca3aa` used for both pipeline measurements.
The compiled runs used Python 3.10.19, NumPy 2.2.6, OpenCV 5.0.0, Numba 0.68.1
and llvmlite 0.50.0. Each compiled run includes its first-use compilation.

| Entry | Thread limit / active producers | First pass | Fusion | Measured stages total | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Baseline adapter | 1 / 1 | not instrumented | 70.71 s | 75.93 s | 2.07 GiB |
| Final adapter | 8 / 6 | 13.39 s | 33.04 s | 40.09 s | 3.59 GiB |
| Final pipeline | 1 / 1 | 36.89 s | 98.98 s | 137.42 s | 4.02 GiB |
| Final pipeline | 8 / 6 | 12.07 s | 75.00 s | 114.34 s | 6.01 GiB |

The adapter's fusion stage is 2.14× faster than the baseline. In the final
pipeline, admitting six producers instead of one makes the first pass 3.06×
faster and the measured end-to-end stages 1.20× faster, at the higher resident
memory shown above. Normalization and global reconstruction still contribute
most of the pipeline time. These are single-run observations on one machine;
available RAM can admit fewer producers.

Both float32 working-pixel and uint16 exported-pixel SHA-256 hashes match
exactly within each comparison pair. Adapter and pipeline outputs differ
because only the latter applies pipeline exposure, sorting and base preparation.
Totals cover the instrumented stages, including image writing, and exclude
Python startup and the subsequent pixel-hash calculation.
RSS is the harness's sampled peak.

For a serial/parallel pipeline comparison, run the benchmark in separate
processes against one unchanged source folder:

```bash
python tools/fusion_streaming_benchmark.py --source-dir STACK --method openfocus_b --entry pipeline --load-mode loader --threads 1 --output serial.tif --json-output serial.json
python tools/fusion_streaming_benchmark.py --source-dir STACK --method openfocus_b --entry pipeline --load-mode loader --threads 8 --output parallel.tif --json-output parallel.json
```

Fusion parameters follow the current registry: A and B accept `--radius`,
and A, B, and C accept `--smoothing`. Unspecified values use registry defaults;
the report records the effective parameters. Comparisons require matching
effective parameters and pipeline settings.

## Historical throughput (PyTorch CPU)

| Case | Frames | Resolution | Path | Time | Notes |
|------|--------|-----------|------|------|-------|
| Real macro stack | 40 | 1783×1637 | guided_filter | 16 s | tiled 1024/256 |
| | 40 | 1783×1637 | dct | 2 s | tiled |
| | 40 | 1783×1637 | dtcwt | 141 s | tiled |
| | 40 | 1783×1637 | gfgfgf | 8 s | tiled |
| | 40 | 1783×1637 | AI (StackMFF-V3) | 16.4 min | tiled, batch 2 |
| + ECC registration | 40 | → 1775×1626 | ECC → guided / dtcwt / AI | +4–8 s reg | ECC crops to the common valid region by design |
| High-resolution stack | 24 | 4756×3636 | guided_filter | 54 s | 35 tiles |
| | 24 | 4756×3636 | dtcwt | 270 s | |
| | 24 | 4756×3636 | AI | 16.7 min | |
| Synthetic deep stack | 120 | 1783×1637 | guided_filter | 405 s | 2 workers (auto) |
| | 120 | 1783×1637 | dtcwt | 614 s | |
| | 120 | 1783×1637 | AI | 58 min | tiles auto-shrunk to 768 px, batch 1 — the case that OOM-crashed before the fix |
| 16-bit variants | 40 | 1783×1637 | guided_filter / dtcwt | 33 s / 160 s | depth preserved end-to-end |

Wall times vary with machine load; treat them as stable orders of magnitude.
Per-run values land in a JSON file via `--json`.

## Bounded parallel stages (unreleased)

Two stages now overlap independent work without changing what they compute.

### DTCWT colour reconstruction

The activity pass already ran its luminance transforms in a small pool. The
per-channel reconstruction used to transform one frame at a time; it now uses
the same ordered, bounded mechanism for the colour forwards.

- Channels stay in R→G→B order and each channel's frames are consumed in frame
  order, so every float32 low-pass addition happens in the same sequence as
  before. Only the independent forward transforms overlap.
- The window never exceeds the admitted plan; a later failure stops
  replenishment while the earlier native call finishes, and the whole channel
  is inverted before the next one starts.
- `fusion_methods/dtcwt.estimate_working_set()` supplies the explicit
  fixed/per-worker footprint (pyramid envelope, activity/winner maps, the
  low-pass weight block, prepared RGB and the inverse overlap). The whole-image
  path plans from it; a tiled render passes a serial child plan, so the outer
  tile pool and the inner forward pool never stack.

Measured on the six-frame 999×750 demo stack, whole-image path, one warm-up
and seven interleaved pairs:

| Workers | Median | p95 | Output |
|---|---:|---:|---|
| 1 (serial) | 4.56 s | 4.78 s | reference |
| 4 | 3.13 s | 3.41 s | SHA-256 identical |

That is a 1.46× wall-time reduction on this stack. It is a single-machine
measurement, not a promise for other sizes or CPU counts.

### Frame decoding

`core/image_loader.iter_decoded_sources()` decodes plain single-frame
JPEG/PNG/BMP/WebP files in a pool of at most four workers (further capped by
the resource plan), while TIFF containers, RAW and HEIF stay serial. It is the
single path used by the folder loader, the explicit-file loader, the CLI and
the batch worker.

Order is part of the contract: results are consumed in input order, so names,
real paths, TIFF page identities, the first usable EXIF block and the first
µm/px calibration all follow the input sequence. A failed file is reported in
place and counted, so it cannot shift later frames. Cancelling stops
replenishment and joins the workers before the loader reports a result.

The batch dialog's folder thumbnails, split preview and drag-and-drop preloads
now run on `BatchImportWorker`; the GUI thread only builds QPixmap/QIcon from
the returned NumPy data.

Measured on twelve 2000×1400 JPEG frames (quality 92), one warm-up and seven
interleaved folder loads: serial median 73 ms, four workers 32 ms (2.27×), with
identical frame order and pixel values. Small stacks are dominated by
per-file overhead, so the gain grows with the number of frames.

## Execution planning (v1.69)

Every heavy stage now reads one immutable plan from `core/resource_policy.py`:
outer workers, native threads, in-flight results, RAM budget and (on a GPU)
VRAM budget. The plan is derived from a resource snapshot (available RAM,
physical cores, free VRAM) and a workload (algorithm, frames, tile size,
channels).

Rules the planner enforces:

- **One parallel layer.** Either many outer workers with single-threaded
  native calls, or one worker that may use the whole thread budget. The old
  tile loop passed `thread_count=1` per tile by hand; the planner makes that
  a property of the plan instead of a convention.
- **`thread_count` is an upper bound.** Zero selects automatic; saved positive
  limits are preserved. Memory and available CPU capacity may lower concurrency.
  Unknown or insufficient RAM rejects admission instead of assuming spare memory.
- **Available CPU capacity.** Physical-core discovery uses platform topology;
  affinity and cgroup quotas constrain the usable budget. Unknown topology is
  handled conservatively rather than reported as a measured core count.
- **Resource mode** (Maximum [default] / Balanced / Responsive) scales the core share
  (100% / 80% / 50%) and never touches the numeric path.

## Streaming back-ends (v1.69)

These measurements describe v1.69. OpenFocus A/B/C have since been replaced;
their arithmetic, output and timings below do not describe the current
implementations. See `FUSION_METHODS.md` for the newer observations.
At the time, the A/B/C, GFF and DTCWT streaming revisions preserved the
previous outputs while removing whole-stack temporaries.

| Back-end | What used to be live | What was live in v1.69 |
|---|---|---|
| OpenFocus A | `(N,H,W)` variance stack + `(N,H,W)` weight stack + float copy of the stack | accumulator + `(H,W)` weights for one frame |
| OpenFocus B | `(N,H,W)` variance stack + `(N,H,W,C)` float stack for the gather | running max/argmax + one frame's mask gather |
| OpenFocus C | every frame's pyramid + band stack + weight stack | one pyramid + best band/energy per level |
| GFF | `(N,H,W)` saliency stack + all base/detail layers | running argmax + layers released per frame |
| DTCWT | one activity map per frame and level + all N vote maps | running max/winner per level, votes consumed one at a time |

A temporary streaming prototype of OpenFocus A measured ~8.4% shorter wall
time on the small demo stack (0.312 s → 0.286 s median of five alternating
pairs); that figure is a feasibility signal, not a benchmark of the shipped
code, which also changes B, C, GFF and DTCWT.

### Measured result of the branch

These are historical, pre-review branch measurements: fresh subprocess per
condition, base commit vs branch, alternating, four runs each, median of warm
runs. Input: six 999×750 8-bit demo frames, `thread_count=4`, exposure matching
on, whole-frame path. The review below did not remeasure these timings.

| Algorithm | Before | After | Ratio | Output |
|---|---:|---:|---:|---|
| guided_filter | 0.515 s | 0.512 s | 1.01× | identical |
| dct | 0.154 s | 0.131 s | 1.18× | identical |
| dtcwt | 5.86 s | 5.90 s | 0.99× | identical |
| gfgfgf | 0.573 s | 0.498 s | 1.15× | identical |
| openfocus_a | 0.271 s | 0.251 s | 1.08× | identical |
| openfocus_b | 0.245 s | 0.256 s | 0.96× | identical |
| openfocus_c | 0.838 s | 0.572 s | 1.47× | identical |
| stackmffv3 | 13.82 s | 10.37 s | 1.33× | identical |

Every recorded digest matched. These small-stack timings do not establish
large-stack or GPU performance. The measured DTCWT revision retained stacked
activity maps; the reviewed revision streams the activity winners as well as
the vote maps. CUDA/MPS hardware was unavailable; true GPU tile batching is
disabled, with one tile per inference call on every device.

### Review corrections (2026-10-25)

- A shared cancellable lease covers preparation, normalization, registration,
  fusion and publication for render, ROI, compare, depth, CLI and batch workers.
  Cancellation waits for native work before another heavy job can proceed.
- Admission checks fixed and in-flight allocations, including raw16 conversion,
  exposure copies, registration outputs, fusion accumulators and neural model
  loading/activations. CPU/GPU estimates are conservative admission models,
  not measured upper bounds for every runtime or checkpoint.
- Registration and tile work use bounded ordered submission. Consumed futures
  release results; cancellation and errors stop replenishment and publication.
- Alignment cache identity includes decoded pixels and effective processing
  parameters. Immutable generations and atomic manifests preserve the old
  cache on failure/cancellation; byte-based eviction defaults to 2 GiB. Cache
  hits are not re-encoded, cache write errors do not discard valid results,
  and cache I/O plus preview resizing run outside the GUI thread.
- Neural fusion/depth share single-padding preparation and admission. uint16
  and normalized float inputs remain float32 in the 0–255 work domain until
  the caller restores source depth. General GPU preferences no longer select
  the numerically different CuPy registration backend.
- New settings and CLI use automatic threads (`0`); saved positive limits are
  preserved. CLI accepts `--resource-preference maximum|balanced|responsive` (default: `maximum`).

At that review (Windows/Python 3.12): **1021 passed, 12 skipped**. The eight
fusion algorithms registered at that time matched baseline `4659b7b`
byte-for-byte on both the real
six-frame 999×750 uint8 stack and 97×130 uint16 crops with independent low bits
(16 comparisons). Real CLI PNG/TIFF export preserved source depth; cancellation
after the final tile raised cancellation instead of returning a result.
The visible GUI loaded the six demo frames and displayed a DCT result.
Automatic threads and Responsive mode persisted and appeared in the reopened
settings dialog. Native widget screenshots were inspected; desktop capture
returned black pixels, so it was not used as visual evidence.

No new speedup, peak-RSS, CUDA/MPS quality or cross-platform runtime claim is
made by this review. The full stress/latency matrix in the specification remains
a release acceptance requirement, not a result implied by the unit suite.

## Memory

- Tiled fusion holds a bounded window of in-flight results and reduces them
  in grid order. Source stacks, full-image accumulators, per-tile workspaces
  and neural stage state still grow with image dimensions or frame count.
- Physical RAM headroom is checked before known allocations. The pagefile is
  not treated as available RAM; if even one work unit does not fit, the job
  reports a resource error without silently reducing image quality.
- CUDA budgets include model and padded inference workspace against free VRAM.
  Current ONNX Runtime providers and their hardware validation boundaries are
  described in [GPU support](GPU_SUPPORT.md); CPU results do not establish GPU behavior.

## Practical guidance

- Use *Quick preview* to tune settings, then compare methods on the same input
  region or full image. See [fusion methods](FUSION_METHODS.md) for method details.
- Earlier PyTorch CPU timings are historical and do not establish current ONNX
  Runtime performance. The [2026-11-09 CPU measurements](#measurements-2026-11-09)
  describe their own inputs and environment; they do not establish a general GPU ranking.
- Leave thread selection automatic or choose a resource mode for the workload;
  allow enough RAM and temporary disk space for the input and output.
- **High-resolution input** uses the configured tiling policy (default block
  limit 1024 px, requested overlap 128 px). The active algorithm and available
  memory can reduce the tile size. Changing the grid can change output pixels.
- For new comparisons, use the same version, input, parameters and backend,
  and compare completed outputs. Treat unavailable hardware, failures and
  cancelled runs as unmeasured rather than as throughput results.

## Rerun the soak any time

```bash
python tools/soak_test.py --quick                    # sections A–C + IO
python tools/soak_test.py --json out.json            # full matrix incl. 120-frame + 16-bit
python tools/soak_test.py --only synth120,io-roundtrip   # just the deep-stack and IO cases
```

Sections A–C need real photo stacks. Point `OPENFOCUS_SOAK_DIR` at a folder
containing `hetao_aligned_stabled/` and `Samples1/`. The synthetic and IO
sections also require the hetao stack. Missing fixtures are reported as skips;
zero executed cases fail. JSON reports `passed`, `executed_count`, and `skipped`
alongside the measured results and failures.

The algorithm benchmark compares complete successful reports using full SHA-256
digests, shapes and dtypes. Failed, incomplete and older short-hash reports
cannot prove identical output; reports are published atomically.

The UI audit tools use private settings and publish synthetic results with
source context. The wipe probe verifies that the selected source changes while
the result stays fixed. Its measurements are not directly comparable with the
historical missing-source wipe measurement below.

## Historical interactive latency

The soak above measures fusion throughput. Interaction lag is a different
budget, measured by `tools/ui_perf_probe.py` (offscreen, synthetic stack, no
window shown):

```bash
python tools/ui_perf_probe.py --size 4000x3000 --frames 40
```

Measured on the reference machine, 40 × 12 MP frames + a result on screen
(medians of 5 interleaved runs against the previous build):

| Gesture | Before | After |
|---------|--------|-------|
| Scrub the frame slider (per step) | 39.7 ms | 15.4 ms |
| Drag the window edge (per event) | 63.7 ms | 10.8 ms |
| Zoom one notch at 4× | 9.2 ms | 1.0 ms |
| Re-composite at 4× | 7.3 ms | 1.1 ms |
| Toggle a wipe A/B frame | 37.9 ms | 2.3 ms |

The four fixes behind those numbers:

1. **`to_display_uint8` no longer copies 8-bit frames** and converts 16-bit
   through `cv2.convertScaleAbs` (identical output for all 65536 values,
   232 ms → 16 ms on 24 MP).
2. **`cv2_to_pixmap` feeds OpenCV's BGR buffer to `QImage.Format_BGR888`**
   instead of converting to RGB first (11 ms instead of 23 ms per 12 MP frame).
3. **`MagnifierLabel` resamples only the visible region when zoomed in**,
   instead of smooth-scaling the whole image and downscaling it again to fit
   the label (31 ms → 2 ms at 5× on 24 MP), and skips a re-composite when
   nothing changed.
4. **Resizing repaints the pixmaps already held** instead of rebuilding them
   from the numpy stack, and the A/B wipe caches one pixmap per side.

`tests/test_display_paths.py` pins the invariants those changes rely on.

## Native kernel microbenchmarks

These are same-process, warm microbenchmarks on the Windows x64 workstation,
not full-render timings. Each pair produced byte- or pixel-identical output;
unsupported dtypes/layouts keep the Python fallback.

| Kernel / path | Workload | Fallback | Native | Speedup |
| --- | --- | ---: | ---: | ---: |
| Background composite | 1024 × 1536 uint8 RGB | 95.5 ms | 22.7 ms | 4.2× |
| Fusion input normalize | 3 × 1024 × 1536 uint16 | 32.2 ms | 9.6 ms | 3.4× |
| Exposure matched-strip LUT | 128 × 3072 × 3 uint16 | 4.42 ms | 1.18 ms | 3.7× |
| PSD winner score / merge | 6-frame 1600 × 1200 | 248.7 ms | 118.4 ms | 2.1× |
| PSD dense depth winner | 1200 × 1600 × 6 | 21.85 ms | 7.61 ms | 2.9× |
| Full-resolution Bayer luma | 2000 × 3000 uint16 RGGB | 103.5 ms | 8.86 ms | 11.7× |
| Masked mosaic sample | 512 × 512 uint8 RGB + mask | 63.25 ms | 1.53 ms | 41× |
| Masked mosaic render | 2 × 1024 × 1024 tile 512 | 1968 ms | 415 ms | 4.75× |
| Oriented 24 MP JPEG decode | orientation 3 | 267.4 ms | 199.1 ms | 1.34× |
| RAW preview gamma | 720 × 1080 float32 RGB | 50.96 ms | 14.73 ms | 3.46× |
| Monochrome RAW proxy luma | 3000 × 4000 uint16 → uint8 | 101.8 ms | 3.5 ms | 29.1× |
| Surface smooth, sparse NaN fill | 1500 × 2000, 1% NaN | 87.8 ms | 57.4 ms | 1.53× |
| PSD RLE plane pipeline | 3 layers × 1200 × 1600, 19 planes | 57.0 ms | 38.2 ms | 1.49× |
| StackMFF cached soft blend | 1500 × 2000, 4-frame RGB uint8 | 781.6 ms | 497.8 ms | 1.57× |
| StackMFF cached soft reconstruct | 1500 × 2000, 4-frame RGB uint8 | 706.2 ms | 482.9 ms | 1.46× |
| Native fast header parsing (JPEG/TIFF/PNG/DNG) | header metadata scan | Python parser | C++ scanner | 1.2–3.8× |
| PSD layered winner map (RGBA 4K) | 8-layer, resident frames | 0.798 s | 0.536 s | 1.49× |
| PSD winner-map stage only | 3840 × 2160 × 8 | 519 ms | 195 ms | 2.66× |
| PSD gray-layer RGB view reuse | 3840 × 2160 × 8 uint16 gray | 0.783 s | 0.687 s | 1.14× |
| SourceFrame header-only preview | 1024 × 768 JPEG | 0.841 ms | 0.300 ms | 2.80× |
| SourceFrame construction | lazy lifetime key | 0.578 ms | 0.014 ms | 41× |

The PSD winner-map path avoids full-resolution contiguous BGR/alpha copies
for uint8 RGBA/gray/strided inputs and resizes directly at work resolution;
the 4K 8-layer export measured 0.798 → 0.536 s (1.49×) and 392.7 → 369.1 MiB
peak RSS (+66.4 → +42.9 MiB over resident frames), with identical 243,704,019-byte
output (SHA-256 `40531085…a15c1`). PSD PackBits word-level encoding measured
1.24× on 4K planes and 3.2× on a flat mask with byte-identical streams.
Grayscale PSD layers expand to RGB as a broadcast view over one shared
contiguous plane instead of a full-resolution BGR copy: 3840 × 2160 × 8 gray
uint16 measured 0.783 → 0.687 s (1.14×) and 303.8 → 256.3 MiB peak RSS
(−47.5 MiB), byte-identical SHA-256 `b543c3a9…fe993`.
`SourceFrame` lifetime keys now register a normalized abspath and resolve
`realpath` only when retirement needs canonical alias matching; full
decode-inclusive preview open stays ~26 ms because decoding dominates.
JPEG/TIFF fast-header scanning measured 1.2–3.8× over the Python parser and
many-strip TIFF end-to-end 1.35–1.57×; PNG/DNG scanning extends the same
native dispatch with Python fallback and fail-closed unsupported layouts.

### Peak-memory reductions

OpenFocus B CPU process peak RSS reported by `tools/bench_default_pipeline.py`,
8 frames, medians of interleaved runs before
(commit `f7d81fdb`) and after row-band pyramid buffers (exact output parity:
`np.array_equal` on 4K uint8/uint16, max diff 0.0):

| Workload | Peak RSS before | Peak RSS after | Peak Δ | Time before → after |
| --- | ---: | ---: | ---: | ---: |
| 1600 × 1200 uint8 | 177.7 MiB | 149.2 MiB | −28.5 MiB (−16.0%) | 0.329 → 0.331 s |
| 1600 × 1200 uint16 | 237.7 MiB | 208.4 MiB | −29.3 MiB (−12.3%) | 0.341 → 0.342 s |
| 3840 × 2160 uint8 | 665.9 MiB | 438.8 MiB | −227.1 MiB (−34.1%) | 1.173 → 1.140 s |
| 3840 × 2160 uint16 | 859.0 MiB | 648.7 MiB | −210.3 MiB (−24.5%) | 1.511 → 1.536 s |
| OpenFocus C 1600 × 1200 uint8 | 183.7 MiB | 159.9 MiB | −23.8 MiB (−13.0%) | 0.404 → 0.344 s |
| OpenFocus C 1600 × 1200 uint16 | 227.1 MiB | 196.7 MiB | −30.4 MiB (−13.4%) | 0.458 → 0.432 s (noisy) |
| OpenFocus C 3840 × 2160 uint8 | 599.8 MiB | 429.0 MiB | −170.8 MiB (−28.5%) | 1.032 → 0.990 s |
| OpenFocus C 3840 × 2160 uint16 | 659.9 MiB | 489.1 MiB | −170.8 MiB (−25.9%) | 1.366 → 1.287 s |

A repeated 4K uint16 check measured 920.3 → 693.4 MiB (−226.9 MiB, −24.7%)
and 1.454 → 1.381 s; timing remains within shared-machine variance and shows
no consistent regression. OpenFocus C rows use the same row-band/fused
upsample-finalize scheme with contiguous uint16 input/output reuse; small-stack
baseline output comparison was bit-exact (max diff 0) for A/C uint8/uint16.

Kernel-level gains do not establish whole-pipeline speedups. Current local
end-to-end baselines (not before/after comparisons) from
`tools/bench_default_pipeline.py`, OpenFocus B CPU, one run, no alignment or
exposure matching, output encoded in memory:

| Workload | Time | Peak RSS | Scratch |
| --- | ---: | ---: | ---: |
| 1600 × 1200 × 8 uint8 | 0.327 s | 174.0 MiB | none reported |
| 1600 × 1200 × 8 uint16 | 0.352 s | 223.8 MiB | none reported |
| 3840 × 2160 × 8 uint16 | 1.300 s | 845.0 MiB | none reported |

## Python CLI startup

Warm-cache Windows x64 subprocess medians before/after lazy-import changes
(interleaved runs; help output byte-identical):

| Command | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| `main.py retouch --help` | 902.9 ms | 484.9 ms | 1.86× |
| `main.py preview --help` | 595.8 ms | 416.4 ms | 1.43× |
| `main.py recipe --help` | 395.5 ms | 292.2 ms | 1.35× |
| `main.py doctor --help` | 319.3 ms | 287.1 ms | 1.11× |
| `main.py --help` | 361.5 ms | 328.2 ms | 1.10× |
| `main.py inspect --help` | 315.3 ms | 295.8 ms | 1.07× |
| `main.py gui --native-gui` | 302.0 ms | 288.4 ms | 1.05× |
| Normal GUI start → window ready | 1022.2 ms | 948.5 ms | 1.08× |
| Normal GUI start → event loop | 1119.0 ms | 1030.9 ms | 1.09× |
| Normal GUI start → window ready (paint-deferred probe) | 673.2 ms | 589.2 ms | 1.14× |
| Normal GUI start → window ready (lazy managers) | 619.7 ms | 562.6 ms | 1.10× |
| GUI constructor (lazy managers) | 289.6 ms | 245.6 ms | 1.18× |
| Normal GUI start → window ready (lazy render queue) | 584.5 ms | 522.6 ms | 1.12× |
| Offscreen window_init work (resource-root cache + deferred imports) | 796.2 ms | 751.5 ms | 1.06× |
| Show → first paint (paint-deferred probe) | 134.7 ms | 52.6 ms | 2.56× |
`resource_path()` ×14 measured 24.93 → 1.47 ms after caching the frozen/
MEIPASS/`__file__` resource root; `utils.recovery` and `utils.file_modes`
are no longer imported during startup.

Startup gains are measured under shared-machine load; `--version` and full GUI
startup are dominated by interpreter/Qt import costs and remain noisy.

## Remote lab large-stack and native CLI measurements

Measurements on `lab-zs1` (Linux x86_64, AMD EPYC 7V12, AVX2 only, 251 GiB
RAM, Python 3.12, GCC 13.3), current tree `74c7a65e`, synthetic textured
3840 × 2160 RGB focus stacks with uncompressed TIFF frames. The host GPUs
(2 × RTX 4090) were heavily occupied by another user process during the run,
so GPU rows are not clean benchmarks.

Native CLI vs Python startup (fresh subprocesses, medians):

| Command | Native ms | Python ms | Native/Python |
| --- | ---: | ---: | ---: |
| `--version` | 1.64 (30 runs) | 40.70 (5 runs) | 24.8× |
| `--help` | 1.52 (30 runs) | 82.05 (5 runs) | 54.0× |
| `devices --json` | 30.42 (10 runs) | — | — |
| `doctor --json` | — | 623.21 (3 runs) | — |

Native CLI `fuse` (CPU/AVX2, explicit `-t 128`, `/usr/bin/time -v`; two full
passes, warm page cache, one atomic temp sibling written):

| Workload | Method | Wall s (pass 1 → 2) | Internal fuse ms | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: |
| 3840 × 2160 u8 × 8 | B | 0.351 → 0.338 | 314.7 / 304.2 | 138.8 |
| 3840 × 2160 u8 × 16 | B | 0.439 → 0.438 | 400.3 / 399.4 | 139.6 |
| 3840 × 2160 u16 × 8 | B | 0.436 → 0.451 | 388.4 / 406.5 | 186.6 |
| 3840 × 2160 u16 × 16 | B | 0.549 → 0.565 | 501.1 / 514.0 | 189.3 |
| 3840 × 2160 u8 × 8 | C | 1.305 → 1.187 | 1263.2 / 1145.0 | 508.2 |
| 3840 × 2160 u8 × 16 | C | 2.265 → 2.022 | 2234.2 / 1979.8 | 509.6 |
| 3840 × 2160 u16 × 8 | C | 1.212 → 1.176 | 1168.4 / 1120.7 | 583.0 |
| 3840 × 2160 u16 × 16 | C | 1.679 → 1.931 | 1623.2 / 1875.6 | 593.7 |
| 3840 × 2160 u8 × 16 | A | 0.527 → 0.505 | 499.7 / 478.8 | 268.4 |
| 3840 × 2160 u16 × 16 | A | 0.693 → 0.657 | 655.1 / 619.4 | 390.2 |

Python CLI `fuse --cpu --align none --no-exposure-match` on the same stacks
measured 3.12–3.78 s wall for B (8/16 frames) and 3.72–3.77 s for C, with
~2 s interpreter/import overhead beyond logged fusion time; native `fuse` is
CPU-only and takes 0.34–2.27 s wall end-to-end including startup/IO. Thread
cap `-t 16` improved B (0.286–0.556 s) but slowed C (1.36–2.38 s) under the
128-thread host.

Automatic thread selection (`--threads 0`, the default) now caps A at 32
threads and B at 16 threads instead of using every host thread; C keeps the
32-thread cap only for frames up to 12 megapixels (4K-class). Comparing the old
uncapped default on the baseline binary with the new automatic default on the
same stacks (median wall seconds and peak RSS MiB, two passes each):

| Workload | Method | Wall s old → new | Peak RSS MiB old → new |
| --- | --- | ---: | ---: |
| 3840 × 2160 u8 × 8 | A | 0.371 → 0.356 | 264.1 → 262.1 |
| 3840 × 2160 u8 × 16 | A | 0.528 → 0.486 | 263.0 → 262.0 |
| 3840 × 2160 u16 × 8 | A | 0.510 → 0.482 | 382.1 → 379.2 |
| 3840 × 2160 u16 × 16 | A | 0.656 → 0.595 | 382.1 → 380.0 |
| 3840 × 2160 u8 × 8 | B | 0.381 → 0.325 | 138.2 → 126.7 |
| 3840 × 2160 u8 × 16 | B | 0.443 → 0.411 | 136.8 → 126.7 |
| 3840 × 2160 u16 × 8 | B | 0.471 → 0.426 | 186.2 → 175.2 |
| 3840 × 2160 u16 × 16 | B | 0.622 → 0.561 | 186.2 → 173.3 |
| 3840 × 2160 u8 × 8 | C | 1.381 → 1.093 | 510.7 → 430.8 |
| 3840 × 2160 u8 × 16 | C | 2.178 → 1.762 | 496.0 → 432.1 |
| 3840 × 2160 u16 × 8 | C | 1.248 → 1.084 | 572.3 → 508.8 |
| 3840 × 2160 u16 × 16 | C | 2.047 → 1.785 | 568.6 → 506.6 |

Output SHA-256 matched across explicit `-t 16/32/64/128` and automatic runs
for every stack and method. On `lab-zs2` (32 logical CPUs, AVX-512, shared
host), A/C automatic defaults stay at 32 and B's 16-thread cap measured 0–15%
faster than 32 across the four workloads. These figures use warm page cache
and synthetic textures on shared hosts; explicit `-t N` still requests exactly
N threads.

An 8K (7680 × 4320) synthetic RGB16 check on the remote lab found method C at
32 threads slower than `-t 128`: 8 frames 4.009 vs 3.062 s (+31%) and 64 frames
18.313 vs 12.734 s (+44%), while A and B still favored their caps (A 64 frames
5.499 vs 5.913 s; B 8 frames 1.111 vs 1.214 s and 64 frames 3.487 vs 3.914 s).
Above 12 megapixels C therefore keeps hardware concurrency instead of the
32-thread cap; the 4K figures above remain subject to that smaller-frame rule.

Clean 8K (7680 × 4320 RGB16, 199,065,824 B/frame) automatic-thread recheck on
`lab-zs1` (128 logical CPUs, AVX2), two passes, `--align none --no-exposure`,
with warm page cache and no GPU fusion (native `fuse` is CPU-only; host GPUs
were occupied by another process):

| Workload | Method | Threads | Wall s (pass 1 → 2) | Internal fuse ms | Peak RSS MiB (CLI/sampled) |
| --- | --- | ---: | ---: | ---: | ---: |
| 8 frames | A | 32 | 1.919 → 1.911 | 1804 → 1796 | 1474 / 1481 |
| 8 frames | B | 16 | 1.459 → 1.489 | 1341 → 1370 | 676 / 689 |
| 8 frames | C | 128 | 3.126 → 3.149 | 2943 → 2972 | 2291 / 2310 |
| 64 frames | A | 32 | 6.474 → 5.840 | 6358 → 5725 | 1475 / 1481 |
| 64 frames | B | 16 | 3.408 → 3.603 | 3292 → 3484 | 674 / 689 |
| 64 frames | C | 128 | 13.209 → 13.023 | 13044 → 12843 | 2281 / 2310 |

A later current-main (16/64-frame RGB16) run on the same host confirmed the
thread rules with 4K uint16 A 32 / B 16 / C 32 and 8K uint16 A 32 / B 16 /
C 128: 4K ×8 A 0.514→0.493 s, B 0.431→0.451 s, C 1.124→1.027 s; 8K ×8 A
2.186→1.923 s, B 1.563→1.540 s, C 3.117→3.115 s; 8K ×64 A 5.628→5.606 s,
B 5.564→5.470 s, C 13.396→12.900 s, with identical output SHA-256 across
passes. Python CLI startup on that host measured `--version` 41.1 ms and
`--help` 84.7 ms (native equivalents 1.6 / 1.5 ms). Python CPU fuse on 4K
uint16 was 3.9–5.0 s for B ×8/×16 and 3.3–4.3 s for C (CPU fallback; OpenCL
unavailable, host GPUs occupied by another process), with ~520–549 MiB peak
RSS and no scratch data. Layered PSD 4K uint8 ×8 measured 0.394 s / 93.9 MiB
output; uint16 ×16 without a depth index measured 4.906 s / 169.4 MiB.

Compared with explicit `-t 128`, automatic selection improved wall time by
A 2–23%, B 6–13%, and C 22–34% on 8K (C auto uses all 128 threads above 12 MP),
with identical output SHA-256. 4K rechecks confirmed B 16 / C 32: on zs1 B auto
0.528–0.557 s and C auto 1.785–1.795 s; on shared zs2 B auto 0.340–0.371 s and
C auto 1.008–1.047 s (one-pass `-t128` 0.938 s) with ~66–69 MiB lower peak RSS
for the cap. Every run wrote one atomic sibling temp and left no scratch after
exit; sampled peak temp reached 189.4 MiB for 8K and 38–42 MiB for 4K.

Python default-pipeline 4K measurements on the same host (16 frames, bounded-focus
disk-streamed stack) gave B CPU 2.33 s (warm repeat), C CPU 2.10–2.73 s,
B/C uint16 2.67–2.92 s warm; process `VmHWM` peaks were 1.26–1.39 GiB and the
streamed stack temp peaked at 284.3 MiB (uint8) / 369.6 MiB (uint16), with
scratch/log output ~0.54 MiB. C GPU uint8 executed on OpenCL in one run
(0.947 s) but fell back to CPU in others (2.13–8.04 s); uint16 C GPU fell
back to CPU in every run; B GPU uint8/u16 ran 4.17–4.94 s due to shared-GPU
contention. Layered PSD export on 4K synthetic stacks took 0.305 s (8 × u8,
230.7 MiB output) and 0.654 s (16 × u16, 417.0 MiB output), with peak process
RSS 980.4 / 1454.9 MiB including resident frames and no persistent scratch
besides the atomic output file. Absolute figures reflect synthetic textures,
warm page cache, and a loaded shared host, not camera RAW or cold-disk reads.

## Package artifacts

Local Windows x64 measurements from the current tree:

| Artifact | Bytes | Size |
| --- | ---: | ---: |
| Python wheel (cp313 win_amd64) | 10,935,232 | 10.4 MiB |
| Source distribution (tar.gz) | 11,976,054 | 11.4 MiB |
| Standalone pruned native GUI stage | 36,807,359 | 35.1 MiB |
| Native GUI executable (staged) | 4,836,864 | 4.6 MiB |

The standalone native stage duplicates Qt6 Core/Gui/Widgets/Network and plugins
already shipped with PyQt6. The latest stage (multi-output history, control
workflow commands, flat PSD export, TIFF calibration metadata, single-instance
forwarding, processing templates, tiled/rotated watermarks, raster stack
input/projects/watch, output/batch control, Explorer shell-import, output-label
overlays, TIFF calibration metadata export, batch output filename templates,
custom watermark position/font family, native Windows OLE Explorer drop server,
tiled watermark macros, input-target labels, label EXIF/file macros, scheduled
`ui.click`, bounded synchronous `ui.set` widget writes, multi-language
catalog-backed i18n (JA/KO/FR/DE/ES) with translated top-level menu mnemonics,
read-only native UI tree/context controls, Linux portal file-picker fallback,
PNG/DNG fast headers, native CLI inspect/doctor diagnostics and PNG output,
MinGW GUI strip/gc, and smoke race fixes) passes
the full 3-frame smoke marker set including
`outputs=ok psd=ok scalebar_meta=ok tiff_cal=ok template=ok
batch_name=ok annotation_tile=ok annotation_custom=ok annotation_macro=ok
annotation_tile_macro=ok labels=ok labels_input=ok labels_macro=ok raster=ok
settings=ok`, with 15 required files present and 6 pruned. Stripping COFF
symbols and unused sections from the MinGW GUI cut `openfocus-gui.exe` from
6,791,933 to 4,650,496 bytes (−31.5%) with the full smoke pass; the staged
executable is 4,839,424 bytes. The project-guard test target now builds the
bounded label parser subset (Qt Gui/Widgets), and release workflow contract
tests pin prune ordering, shared native GUI protection, and baseline mapping. Safe payload pruning estimates for the published v2.2.3
artifacts (standalone ONNX Runtime, Pillow `libavif`, dependency-preserving
imagecodecs dylib pruning, rawpy duplicate libraw, duplicate Windows
`ucrtbase`, dangling symlinks, host-runner OpenSSL x64 DLLs, generic Qt
input/egldevice plugins, NumPy test extension, pyopencl stubs) total about
9.3 MiB raw for Windows, 30.7 MiB for Linux, and 58.1 / 65.4 MiB raw for
macOS arm64 / x86_64 (zip members ~20–22 MiB). The imagecodecs rule resolves
Mach-O load commands of surviving codec extensions so real v2.2.3 macOS
savings remain 47 dylibs (27.65 MB arm64 / 32.55 MB x86_64) while needed
codec dependencies would be retained.
The local PyInstaller
6.22.3 + PyQt6 6.12 probe `_internal` tree measures 85,414,478 → 57,468,349
bytes (81.46 → 54.81 MiB, 184 → 79 files) after pruning unused Qt modules and
all Qt `*.qm` translation catalogs (7,022,569 bytes, 99 files); the translation
rule adds 2,202,336 bytes over the prior locale filter. Release staging now
places the native executable
inside the bundled PyQt6/Qt6 runtime instead; the removed duplicate Qt payload
is 29,564,336 bytes (28.19 MiB), with an expected local-equivalent net saving
of ~30.5 MiB (the real MSVC PyQt6 runtime already contains the compiler
runtime DLLs). The frozen PyQt6 desktop bundle is still dominated by the PyQt6
Qt runtime, OpenCV, FFmpeg, and inference model payloads. A release container
budget gate now compares each Windows/macOS/Linux packaging report against the
published v2.2.3 baseline (portable zips 110.97–202.74 MB, installers/DMGs
85.71–118.38 MB) with allowed growth `max(2 MiB, 2%)`; all v2.2.3 reports
validate at `+0` bytes. A real MSVC release build with this gate executed in
CI remains pending.

Representative and large-stack before/after time, peak RAM, scratch, GPU, and
package-size evidence still needs a dedicated benchmark pass.
