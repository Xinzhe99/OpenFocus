# Changelog

All notable changes to OpenFocus are documented in this file.
Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- **Keep detail at edges in OpenFocus B**, on by default: fine detail now reaches
  right up to the edge of near objects, where B alone left a blurry band. The
  detail comes from an OpenFocus C merge of the same photos, without its halos and
  with the camera's hot pixels repaired first.
  Renders with OpenFocus B take longer; the setting can be turned off in the
  method's parameters or with `--param edge_detail=false`. Projects, templates and
  queued jobs from earlier versions keep it off. The live preview and the
  standalone C++ renderer do not have it.
- **Focus-ordered stacks everywhere**: the desktop app, batch processing and the
  watch folder now sort newly opened stacks from near to far when every file
  records its focus position and the near end is known, as folder input on the
  command line already did.
  Saved projects and file selections keep their order; a restored folder is
  sorted like a new one. The command line warns when explicitly listed files do
  not follow the focus steps.

### Changed
- **Faster renders of RAW stacks on a GPU**: OpenFocus A, B and C develop Bayer
  RAW photos on the OpenCL device instead of the processor and keep the unpacked
  photos between the passes of a render. The first photo of each camera is
  developed by LibRaw as well, and LibRaw stays in charge unless both pictures
  agree. Single pixels can differ by a trace from earlier versions.
  With plenty of free memory, developed photos stay there for the next pass too.
  `OPENFOCUS_GPU_RAW=0` turns it off. Aligning photos on the GPU is faster too,
  and RAW stacks open faster on processors with many cores.
- **Faster OpenFocus B renders with "Keep detail at edges"**: the merge with
  OpenFocus C for the edges now runs in the same pass over the photos as the merge
  with B, and the search for hot pixels runs while the depth is worked out. RAW
  photos are aligned on more processor cores and checked against LibRaw once per
  camera even if their black levels vary a little. The pictures are the same.
  Renders need more memory; when it is short, the steps run one after the other as
  before. The GPU also does most of the work of blending blurry areas, where the
  last digits of 16-bit pixels can differ from earlier versions.
- **Faster renders with automatic defect repair, and of RAW stacks on a GPU**: ECC
  alignment measures repaired photos on the same reduced copies as unrepaired ones,
  so the repair no longer changes the alignment or decodes every photo in full for
  it. The two searches for bad pixels read their sample photos once, on more
  processor cores. RAW photos whose exposure is matched are aligned on the GPU on
  their way into the merge; the gain is measured on a reduced copy, and single
  pixels in blurry areas can differ from earlier versions. "Keep detail at edges"
  works on several rows of tiles at once. The render details now name the GPU when
  it aligned the photos this way.
- **Quitting after an export no longer warns about unsaved work.** Exporting a
  result now counts as saving that stack, unless you changed its frames, masks or
  labels afterwards. Without a named project, OpenFocus now also asks about a stack
  you never exported when no setting was changed; before, it was lost silently.
  The questions say what would be lost, and the buttons say what they do, such as
  **Quit without exporting** and **Don't quit** instead of **Continue**.
- **Faster renders with automatic defect repair**: ECC alignment measures repaired
  photos on the same reduced copies as unrepaired ones, so the repair no longer
  changes the alignment or decodes every photo in full for it. The two searches for
  bad pixels read their sample photos once, on more processor cores.
- **"A job is still running" appears only for work that quitting would lose.** The
  decoder of the photo on screen stays ready while idle and counted as a job, so
  quitting and restarting for an update could warn although nothing was running.
- **Smoother blurry areas in OpenFocus B.** Where distant photos meet in an
  out-of-focus area, they now blend over a wider distance, and coarse structure
  changes photo over a longer distance than fine structure, so contour lines and
  rings become weaker or go away. Near surfaces that a farther photo shows through
  return to their near photo when the files record their focus positions. Rendering
  takes longer and needs more memory. The live preview does not show these steps.
- **Automatic defect repair also finds soft marks** in stacks of five or more
  frames. A camera's JPEG processing spreads a hot pixel into a small soft mark,
  and alignment turned these marks into rows of dots. The option remains off by
  default.
- **RAW stacks align faster on processors with more than eight cores.** Alignment
  prepared at most four RAW photos at once; now it uses half of the cores if there
  is enough memory. The result is the same.

### Fixed
- **OpenFocus B judges large JPEG stacks from the full-size photos.** It used
  half-size decodes, which are noisier in smooth areas, so blurry backgrounds
  could show halos, dark lines and muddy patches. When alignment ran as its own
  step, it also softened every half-size photo except the reference photo, which
  then showed in soft areas where another photo was sharper. PNG, TIFF and
  repaired stacks already used full-size photos. Depth maps exported with
  OpenFocus C change in the same way. Rendering can take a few seconds more CPU
  time and slightly more memory.
- **OpenFocus B judges RAW stacks from the full-size photos once they are aligned.**
  When alignment ran as its own step, as it does with **Keep detail at edges**, B
  used half-size copies. Aligning them softens every photo except the reference
  photo, which then showed in blurry backgrounds and left patches and hard edges.
  Such renders take longer, because every photo is decoded in full twice.
- **Folder choosers work again on Linux desktops with a strict portal.** Current
  versions of xdg-desktop-portal refused the request ("Expected type 'b' for
  option 'modal', got 'v'"). The reply was also misread, so choosing a folder
  this way could not succeed.
- **Source Brush paints at the brightness of the merged picture** when the render
  matched the brightness of its photos. Painting the photo that the picture
  already shows left a darker or brighter area.
- **OpenFocus B keeps out-of-focus areas steadier.** Where nothing is in focus,
  its picks jumped from photo to photo and left patches, rings and outlined edges,
  most of all when the camera moved during the stack. Such an area now stays on
  the photo that shows it best. Focused detail keeps its photo. Live previews and
  depth maps show the change too; the standalone C++ renderer does not have it.
  Comparing a region or rendering with masks takes longer with OpenFocus B,
  because it now reads the whole picture.
- **Brightness matching measures all photos of a stack in the same way.** Photos
  that had been decoded before the render, or that were in another format than
  the JPEG files among them, were measured in full color and the others from a
  gray thumbnail, so in strongly colored scenes some were merged much too dark
  or too bright.
- **Auto background keeps smooth subjects and blurry near foreground** as they
  were stacked, instead of painting the background photo over them.
- **Automatic in Auto background uses the far-focus frame when the subject
  continues into the background** past the last sharp frame. The softest frame
  ended such subjects in an abrupt step from sharp to blurry.
- **Downsampled JPEG stacks render with OpenFocus alignment.** Loading JPEG
  photos below 100% could stop the render with "Alignment source identity
  changed", although the files had not changed. Below 50%, alignment could also
  read a larger picture than the one that was loaded.
- **Aligned GPU renders on ARM computers**: the OpenCL Lanczos4 warp inside GPU
  fusion can now round like OpenCV's ARM builds, so it passes its check against
  OpenCV instead of sending aligned renders to the slower fallback. The OpenCL
  warp for photos that are aligned one at a time does the same, which saves
  CPU time with Homography → ECC alignment, defect repair and Auto background.
- **Installed Chinese, Japanese and Korean fonts are found on more Linux
  distributions**: watermarks and labels with such text failed with a missing
  font message when the distribution keeps its fonts in another folder. Fonts
  beyond the first 600 installed files can be chosen by name, and variable fonts
  are drawn in regular or bold weight instead of their thinnest one.
- **TIFF checks of the native engine**: files with reversed bit order are refused
  instead of read with wrong values, a fourth RGB channel is dropped only when
  the file marks it as unused, and running out of memory while inspecting a file
  is reported instead of ending the program.
- **Automatic defect repair no longer changes OpenFocus and homography alignment**:
  large repaired photos were measured at full size and the originals on a reduced
  copy, so switching the repair on could shift photos and leave repeated edges.
- **RAW stacks are aligned the same way whether or not the photos are in memory.**
  Photos that were already loaded were measured at full size instead of on the
  reduced copy, which could move the corners by several pixels.

## [2.2.4] - 2026-12-29

### Added
- **Zero-dependency native C++17 + OpenCL StackMFF V1–V4 AI engine & focus-surface smoothing**:
  built-in native inference replaces standalone ONNX Runtime bundling and the
  obsolete accelerator pack setup (#923, #939), shrinking release installers
  while adding 2D focus-surface smoothing (`0–50`) with instant cached
  re-smoothing for StackMFF V2–V4 (#922, #937, #1012).
- **Batch processing elapsed time, ETA, and sub-1% progress**: shows live
  elapsed time and adaptive estimated remaining time (`MM:SS` / `H:MM:SS`) in
  both the desktop Batch Processing progress dialog and native Qt6 GUI batch
  status bar, and displays 1-decimal progress (`0.5%`) on large batches
  (`>= 100` stacks) instead of sticking at `0%` (#1131).
- **Broader DNG 1.5–1.7 and multi-layer microscope TIFF compatibility**:
  expanded multi-brand DNG 1.5–1.7 / LinearRaw and GainMap opcode support with
  auxiliary SubIFD filtering (#1050, #1052, #1054, #1106), plus multi-layer
  microscope TIFF vendor metadata, broad TIFF codec/color-space layouts,
  embedded thumbnail/mask IFD skipping, and row-seek strided previews for
  non-memmappable uncompressed TIFFs (#981, #990, #992, #1001, #1004).
- **Native Qt6 GUI progress toward PyQt retirement**: in-memory raster
  stacks and raster project/watch-folder support, output history with
  select/rename/remove/export and stored-output compare, processing templates
  (`.oftemplate` v2), tiled/rotated/custom-position watermarks with EXIF/file
  macros, output and input label overlays with macros and input preview,
  TIFF calibration metadata detection/export, batch output filename templates,
  Explorer OLE drop target server (`--shell-server`), scheduled native control
  commands (`ui.actions`, `ui.trigger`, `ui.tree`, `ui.find`, `ui.context`,
  `ui.click`, bounded synchronous `ui.set` widget writes, `dialog.*`, output,
  batch and project controls), and catalog-backed Japanese/Korean/French/
  German/Spanish localization with translated top-level menu mnemonics.
- **Native C++ file/CLI coverage**: JPEG/TIFF/PNG/DNG fast header scanning,
  streamable RGB and grayscale TIFF frames with orientations 1–8, native CLI
  PNG output (`--format` override), and native CLI inspect/doctor diagnostics.
- **Multi-page TIFF stacks (C ABI 1.10.0)**: `of_tiff_source_pages` /
  `of_session_set_stack_tiff_pages` plus native GUI frame expansion, project
  `frame_order[].page` mapping/persistence, exclusions and batch propagation.
- **Packaging controls**: safe payload pruning rules (standalone ONNX Runtime,
  redundant Pillow/rawpy/Windows runtime payloads, dangling symlinks,
  host-runner OpenSSL x64 DLLs, generic Qt input/egldevice plugins, NumPy
  test extension and pyopencl stubs) and a release packaging budget gate with
  a published v2.2.3 baseline; native GUI shares the PyQt6/Qt6 runtime to
  remove the duplicate Qt payload.
- **Linux desktop file picker fallback** (#1084): uses Qt's bundled
  `xdgdesktopportal` theme when the desktop-requested platform theme plugin is
  unavailable and restores `QT_QPA_PLATFORMTHEME` after startup.

### Changed
- **Fusion memory and throughput**: per-row-band OpenFocus B/C fusion and
  row-level Gaussian/OpenFocus C scratch with exact output parity; OpenFocus C
  4K uint8 peak RSS −28.5% and uint16 −25.9% (and 4K −84–90 MiB / 8K −647 MiB
  for the later per-row scratch); restored OpenFocus C disk-TIFF ring priority
  and OpenFocus B inactive-frame skipping in native merge; automatic native CLI
  thread caps (A 32, B 16, C 32 up to 12 MP, uncapped for larger frames) with
  identical output hashes.
- **Export and startup paths**: word-level PSD PackBits encoding, gray-plane
  reuse, and bounded PSD plane prefetch; SourceFrame lazy lifetime keys; lazy
  render-queue/managers and deferred standard-library imports in GUI startup;
  high-core and high-RAM workstation stability hardening (#998).
- Incremental in-app updates cover the five most recent published stable
  releases: eligible OpenFocus 2.1.9–2.2.3 installations on Windows x64,
  macOS Apple silicon, macOS Intel, and Linux x86-64 can update to 2.2.4 with a
  smaller download.
- **Fallback cleanup**: removed redundant Python-only fallback loops, unused
  helper aliases, dead C++ native helpers/locals, and unused migration
  leftovers; retained controlled NumPy/cv2 fallbacks for native-absent
  environments with native-vs-fallback parity tests.

### Fixed
- **Color fringes in camera-linear RAW stacks**: photos opened as
  "Camera-linear RAW (Linear DNG)" no longer get green and magenta fringes
  along edges. They were demosaiced without white balance, which made red and
  blue detail too strong; the mosaic is now balanced for demosaicing and the
  balance divided out again, so pixels and exported Linear DNG files stay
  camera-linear. Stacks already rendered in this mode need a new render.
- **Fullscreen dialog close abort**: OpenFocus no longer aborts when Python
  garbage collection deletes a closed dialog with fullscreen controls (F11),
  such as Batch Processing, RAW Develop, depth map, scale bar, watermark or
  labels. The dialog and its fullscreen controller refer to each other, and
  collecting them could clear the controller first; the dialog's last events
  then raised an error inside a Qt event filter, which ends the process
  (0xC0000409 on Windows).
- **Native GUI and I/O safety**: PSD export accepts neutral RGB content but
  rejects grayscale formats/overflowing dimensions; raster frames check
  advertised size and decode allocation bounds before reading; TIFF/PNG
  parser/writer arithmetic, missing PhotometricInterpretation, and offset-stored
  ResolutionUnit tags fail closed; project open commits settings atomically;
  `method.set` clamps retained parameters; label/watermark validation and
  filename timestamp patterns match Python.
- **OpenFocus B/C parity**: restored the released weighted-pyramid OpenFocus C
  CPU/OpenCL/disk-ring path and the released OpenFocus B guide/activity tie
  behavior; removed the experimental gamma/B-pyramid sessions and stale GPU
  kernels; C ABI, native CLI, TIFF guidance, and cross-platform test contracts
  now match the Python references.
- **Release and runtime regressions**: imagecodecs dylib pruning now preserves
  Mach-O dependencies required by surviving codec extensions; neural device
  selection falls back to the built-in CPU StackMFF engine when ONNX Runtime is
  absent; Explorer import/native shortcuts use stable root launcher paths that
  survive in-app updates; `build_native_gui.py --clean` refuses unsafe targets;
  native GUI `--help`/`--version` exit before QApplication; the shared C API
  library version matches 1.10.0.
- **Lifecycle and DNG correctness**: lazy render/export/output/analytics
  managers stay unmaterialized during status, close, and shutdown checks;
  locked legacy/experimental project and template selections refresh Render
  availability before the lazy render manager is created; watermark EXIF macro
  helpers remain exported through `utils.watermark` for lazy callers; rotating
  logs count encoded bytes; DNG LinearRaw gain maps honor crop origins,
  replicate monochrome gain across BGR, and map CMY/White CFA codes.
- **Linux btrfs scratch disk detection & wipe output comparison**: recognizes
  btrfs volumes and subvolumes as local scratch disks via `/proc/self/mountinfo`
  and backing device resolution (#1122), and preserves valid output choices in
  wipe comparison (#1120).
- **Windows Unicode paths, exit stability & pre-release hardening**: fixed
  Windows non-ASCII/Unicode path loading in native StackMFF V1–V4 ONNX loaders
  and `openfocus-native` CLI arguments, fixed intermittent `0xC0000005`
  process-exit crashes by stopping startup background account jobs and flushing
  closed main windows before `QApplication` teardown (#1129, #1130), checked
  native kernel return codes before returning outputs or skipping fallbacks,
  hardened native OpenCL workspace resizing, TIFF IFD cycle detection, and
  native Qt6 GUI control/batch/canvas/OLE drop paths, and removed the obsolete
  Windows installer NVIDIA runtime task (#1124).

## [2.2.3] - 2026-12-24

### Added
- **Multi-instance desktop windows**: launching OpenFocus without arguments,
  passing `--new-window`, or choosing **File → New Window (`Ctrl+Shift+N`)**
  opens an independent secondary desktop window so multiple projects can be
  opened or edited while another window runs rendering or batch processing.
  Secondary windows use isolated OS-locked crash-recovery slots, session-only
  render queues, and cross-process heavy-job resource leases (`1 / k` CPU, RAM,
  and VRAM budget scaling across concurrent active jobs), while preserving
  Windows Explorer multi-file shell import and `OPENFOCUS_SINGLE_INSTANCE=1`
  opt-out (#897).
- **Batch per-stack frame range and head/tail trim with interactive preview**:
  added optional **Fixed frame range (`start`–`end`)** and **Head/tail trim
  (`trim_start` / `trim_end`)** controls in Batch Processing, paired with a
  resizable **Batch Frame Range Preview** dialog featuring a sharpness curve,
  dual-handle range slider, sample-stack switcher, and pre-decode worker
  slicing across multi-folder, Linear DNG, grouped fusion, OME-TIFF Z-stack,
  and video stacks (#896).
- **Ctrl+Wheel source thumbnail zoom and live swipe preview**: scroll with
  `Ctrl+Wheel` (`⌘+Wheel` on macOS) over the source list to resize thumbnails
  between `24 px` and `160 px` with crisp viewport-only high-DPI icon refreshes
  and persistent settings; drag-sweeping across source rows updates the left
  source canvas live while deferring full-resolution zoomed region decoding
  until pointer release (#902).
- **Time-Series Fused vs. Unfused Comparison Video tool**: added a dedicated
  comparison video workflow for building side-by-side and split-view videos
  comparing fused focus-stacked outputs against unfused source frames across
  time-series sequences (#910).
- **3D depth surface reconstruction & interactive 3D viewer overhaul**: added
  confidence-aware 3D depth despiking and multi-scale macro surface smoothing
  (#914), and overhauled the interactive HTML5 WebGL and desktop 3D viewers
  with live 60 fps surface smoothing, surface approximation LOD, View/File
  tabs, toggleable bounding box, dark studio background, and multi-format 3D
  export (#915).

### Changed
- **Instant, flicker-free registered stack scrubbing**: enabled fast
  bounded-preview warping and direct viewport region resolution for
  `apply_alignment_region` (`Align & Crop`) stacks, added synchronous in-RAM
  preview rendering (~2.2 ms/frame, 34.6× faster with 37% lower peak RAM on
  137-frame stacks), kept the previous frame visible instead of flashing a
  blank loading canvas during scrubbing, and deferred background prefetch and
  zoomed region workers until slider release (#899).
- **Keep all batch outputs in the Output list**: exempted disk-backed batch
  outputs and batch-aligned stacks from the 20-item interactive history cap,
  lifted the aligned-stack thumbnail queue limit, and blocked intermediate
  selection signals during bulk insertion so large batch runs stay complete
  without repeated transient preview decodes (#900).
- **Honor exposure matching for alignment-only outputs**: applied Render
  Settings **Match exposure** and **Inter-frame RGB balancing** across standard
  align-only, `Align & Crop`, Batch Processing, Watch Folder, and Render Queue
  snapshots by matching displayed and exported frames lazily while keeping
  canonical unmatched aligned frames cached for reuse (#895).
- **Faster Time-Series Comparison Video pipeline**: accelerated MKV/PNG
  streaming scan and decoding, polished synchronized scale-bar and badge
  overlays, and sped up video export in the Time-Series Comparison Video tool
  (#913).
- Incremental in-app updates cover the five most recent published stable
  releases: eligible OpenFocus 2.1.8–2.2.2 installations on Windows x64,
  macOS Apple silicon, macOS Intel, and Linux x86-64 can update to 2.2.3 with a
  smaller download.

### Fixed
- **Dual-stack HTTPS IPv6-to-IPv4 fallback and updater diagnostics**: added
  automatic IPv6-to-IPv4 fallback (capped 3 s IPv6 probe, bounded 5-minute IPv4
  preference cache, never bypassing certificate verification) across updater,
  account, config, gallery, and telemetry clients, and logged classified update
  check network errors instead of silently discarding them (#893).
- **Menu actions, stack exports, scale bars, and annotations**: prevented
  `QAction.triggered(bool)` from overwriting default target arguments in stack
  export and annotation-removal menu actions (with a structural guard for
  non-checkable actions), restored missing scale bars, watermarks, and
  per-frame labels across registered/input stack video, GIF, multi-page TIFF,
  folder, and HTML5 animation exports, fixed Linear DNG macro expansion,
  unit-range float32 `[0.0, 1.0]` watermark/scale-bar rendering, EXIF stripping
  on baked aligned exports, layered PSD Linear DNG/ICC preservation, clean
  export/watermark cancellation, and `.ofproj` `alignment_roi` persistence
  (#898, #901, #904).
- **Core streaming align+fuse, resource leases, and CLI**: prevented
  single-instance GUI renders from double-counting cross-process heavy-job
  leases alongside child render workers, preserved cropped render-attached
  depth maps during single-pass streaming align+fuse in GUI, Render Queue, and
  CLI, fixed batch streaming manual tiling flags, guarded `Align & Crop` starts
  when the pipeline is busy, and fixed CLI rendered-video EXIF-macro watermark
  lookup and mixed-size `openfocus inspect` guidance (#903).
- **UI, dialogs, control channel, retouch, depth map, recovery, and settings**:
  fixed Alignment Area clear buttons, Live Preview brightness/order resolution,
  Method Comparison brightness checkbox synchronization, control-channel
  `dialog.accept` / `dialog.open` gates, Watch Folder feature-gate refresh,
  Batch adaptive-split frame-range sync and clean cancellation handling, Render
  Settings sensor-cleanup dirty tracking, RAW Develop initial sample selection,
  Mosaic drag list labels, secondary crash-recovery sidecar and update-restore
  lifetimes, corrupt `depthmap/*` preference guards, Linear DNG development in
  Retouch missing-data overlay exports, non-empty Retouch tone error messages,
  headless `IniSettings` status contract compatibility, beta-cancel update
  indicator cleanup, Gallery Hub empty-search placeholder clearing on page
  append, and non-finite thumbnail-size guards (#904, #905, #906, #907).
- **OpenFocus B/A 4-edge border sharpness under focus breathing**: eliminated
  border blur along all four edges in OpenFocus B/A streaming GPU align+fuse
  when source frames shift or scale due to focus breathing (#911).

## [2.2.2] - 2026-12-22

### Added
- **Match Frame Sizes (`Align & Crop`)**: added an `align_crop` mode for
  mixed-size image stacks that aligns frames and crops to a common intersection
  across GUI, Render Queue, Batch Processing, Watch Folder, CLI, Recipes,
  Project Files, and Control Channel (#879).
- **Wipe Compare output pickers**: Wipe side A can show an output picked by name
  instead of a source frame, so two renders can be compared directly (including
  Space-hold peek). Side B is picked by name too: its "Latest result" checkbox
  and slider become one list whose first entry, "Selected output", follows the
  Output list as before, and a picked output stays on B when new renders arrive
  or rows are reordered. Both sides name the output they show (#866, #889).
- **Expanded video stack support (`.mkv` and 18 formats)**: unified
  `constants.VIDEO_EXTS` (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`,
  `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`,
  `.mxf`, `.vob`, `.asf`) across GUI pickers, drag-and-drop, Batch Processing
  (folder-of-videos discovery), Watch Folder, and CLI (`fuse`, `batch`,
  `inspect`, `video`), with automatic `cv2.CAP_FFMPEG` fallback and hardened
  container metadata probing (#881).
- **Pure C++17 native engine, standalone CLI, C11 ABI v1.3.0 & OpenCL runtime**:
  decoupled all native kernels into zero-Python `openfocus_core` (`OF-CPP-001`
  and `OF-CPP-002` guardrails), added the standalone `openfocus-native` CLI
  (OpenFocus A/B/C, ECC, OpenFocusAlign, Exposure Matching, and `devices`),
  versioned C11 ABI v1.3.0 (`libopenfocus_c` with 39 pure `of_*` symbols
  including async `NativeSession`, `of_canvas_*`, and `of_gpu_*`), a zero-SDK
  dynamic OpenCL 1.2 runtime with bounded `DeviceBufferPool`, and a C++17
  tile/mipmap `DisplayPyramid` canvas, wipe, and brush engine (#868, #869, #871,
  #872, #873, #875, #876, #882, #884, #887).

### Changed
- Wired the C++17 8K `DisplayPyramid` canvas engine into Wipe Compare, Retouch,
  Main Preview, and Method Compare hot paths for smoother zoom, pan, wipe, and
  brush interaction (#877, #880, #889).
- Completed PyQt6 and desktop UI decoupling from headless `core/`, `utils/`, and
  `locales/` (`headless_qt_desktop_imports: {}`), and decomposed `main.py`,
  `core/source_frames.py`, `core/registration.py`, `controllers/render_manager.py`,
  `dialogs/gallery_hub.py`, `dialogs/depthmap.py`, and `dialogs/retouch.py` into
  cohesive submodules (#870, #874, #878, #883, #886).
- Accelerated 1,000-frame source list batch toggles by 6× (#885).
- Incremental in-app updates cover the five most recent published stable
  releases: eligible OpenFocus 2.1.7–2.2.1 installations on Windows x64,
  macOS Apple silicon, macOS Intel, and Linux x86-64 can update to 2.2.2 with a
  smaller download.

### Fixed
- Guarded `RenderQueueStore` against late render results arriving after widget
  destruction, flushed deferred Qt deletions cleanly, and released mouse
  double-click state cleanly (#867, #890).
- Prevented `GalleryController.start()`'s delayed startup timer from overwriting
  an already populated showcase or closing an open danmaku composer (#891).
- Fixed single-instance `QLocalSocket` garbage-collection races, batch preflight
  directory rescanning, macOS test/lifecycle races, and cross-platform MinGW /
  4-OS CI build and test stability (#885, #888, #891).

## [2.2.1] - 2026-12-20

### Added
- Anonymous-first launch: the full desktop workspace opens without requiring an
  account; sign-in is optional and only unlocks account and community features,
  paired with a privacy-preserving anonymous `install_seed` startup heartbeat.
- Holding Space over the Wipe view, Retouch Global Tones wipe, and Live Preview
  split compare shows the side the pointer is not over across the whole view,
  so A and B flip in place at the same zoom and pan; releasing returns to the
  split.
- Zero-GIL C++17 disk-streaming TIFF ring for uncompressed, multi-strip, and
  PackBits RGB TIFFs with mid-stack cancellation, live per-frame progress,
  memory admission, AVX2 Weber kernels for OpenFocus A, and native
  `of_b_active_row_spans` for OpenFocus B (56 × 6.8K 16-bit RGB TIFF stacks
  finish in ~12.8 s / 2.07 GiB for OpenFocus C and ~14.0 s / 2.25 GiB for
  OpenFocus A).
- Added cross-platform native title-bar dark/light synchronization across all
  windows and dialogs on Windows (DWM) and macOS (`NSWindow` appearance).
- Added a quick Command Finder (`Ctrl+K` / `⌘K`) pill to the left of a compact
  circle-question Help pill in the desktop menu bar.
- Added self-contained native C++17 `ndimage` (`of_median_filter_2d_nearest`,
  `of_maximum_filter_3x3_reflect`), I/O & decode kernels (`cpp/io_kernels.cpp`:
  fused TIFF byte-swap + predictor=2 + RGB↔BGR, PackBits RLE decode, and
  zero-temporary-plane Bayer/X-Trans RAW proxies — 8×–146× faster with up to
  50× lower peak RAM), built-in 2D DTCWT (`fusion_methods/_dtcwt_transform.py`,
  native Python 3.13+ support), and self-contained sparse/nonlinear solvers
  (`utils/sparse_solvers.py`).
- Unified execution backend routing (`core/execution_backends.py`) and expanded
  permanent static guardrails (`ruff` `F401`/`F811`/`F841`/`B007`/`B008`,
  29-module cross-platform `mypy`, zero `prod_prints` / `silent_excepts` /
  `hardcoded_algorithm_ids` / `hardcoded_ui_hex` / `lock_serialized_decode`).

### Changed
- Camera RAW renders aligned with ECC reuse unpacked sensor data across
  alignment and fusion (including Bayer RGB proxies) while memory allows,
  handing memory back whenever the fusion plan needs it. On a 110-frame
  20-megapixel ORF stack, method C took 182 s instead of 286 s and method B
  247 s instead of 278 s, with identical output.
- Leaner installers and faster startup/exit: reduced the raw Windows bundle by
  ~30 MB by dropping unused `onnxruntime.dll`, unused `imagecodecs` extensions,
  and `imageio` and stripping native binaries; cut idle exit latency 7.8×
  (`425 ms → 54 ms`) and CLI `--help` 3.2× (`956 ms → 300 ms`).
- Removed `scipy` (~108 MiB unpacked in desktop bundles), `dtcwt==0.14.0`, and
  `six` from runtime dependencies and installers, retired all residual Numba /
  `llvmlite` runtime imports and dead JIT paths (-1,100+ lines), and excluded
  additional unused dev/stdlib/NumPy/Qt6 modules from desktop bundles so the
  entire runtime uses precompiled C++17 kernels plus clean NumPy fallbacks.
- Unified default execution precision (`fast`) across GUI, CLI, batch,
  watch-folder, and Python API workflows and removed the user-facing
  `--precision` split so full-speed streaming alignment and GPU acceleration
  run automatically without extra flags.
- Preserved deferred warps and reused solved alignment plans when single-pass
  streaming falls back on GPU exhaustion, and pipelined half-resolution
  OpenFocus B depth estimation (`3.4×–24×` faster with `12×–16×` lower peak
  RAM on 8K × 100-frame stacks).
- Deferred eager CLI, GUI panel, and locale catalog imports (`core/cli.py`,
  `main.py`, `locales/__init__.py`) for ~14% faster `main` cold-start.
- Centralized `RESOURCE_PREFERENCE_DEFAULT = "maximum"` so desktop, CLI, batch,
  and watch-folder workflows run at full speed out of the box, and synced all 12
  locale catalogs (account copy, missing timing/depth measurement keys, obsolete
  glass keys removed), context help, and all 12 user manuals (built-in 2D DTCWT
  note and Space-hold Wipe peek).
- Accelerated default pipeline and I/O across the stack: reused OpenFocus B tile
  activity, switched OpenFocus A soft blending to single-pass float64 online
  log-sum-exp (~38% lower 8K peak RAM), avoided full-size copies of cropped
  Linear DNG previews, streamlined PSD/PSB compressed strips, PackBits TIFF
  export, Linear DNG RGB16 strip conversion, combined RAW proxy calibration +
  channel exchange, bounded ORF focus metadata scanning, smarter companion JPEG
  and Watch Folder directory metadata reuse, faster CLI RAW/JPEG pairing,
  partial-hit Method Compare ROI caching, bounded Retouch large brush masks,
  reduced Mosaic blending temporaries, and direct Render Queue progress access.
- Migrated remaining static inline stylesheets into the central theme
  stylesheet, decomposed four oversized fusion/UI orchestration functions,
  unified `JPEG_EXTS`/`FUSION_IMAGE_EXTS` and `repolish()`, and ratcheted
  architecture line budgets down across the codebase.
- Incremental in-app updates cover the five most recent published stable
  releases: eligible OpenFocus 2.1.6–2.2.0 installations on Windows x64,
  macOS Apple silicon, and Linux x86-64 (and 2.1.7–2.2.0 on macOS Intel) can
  update to 2.2.1 with a smaller download.

### Fixed
- Cross-platform reliability and UX fixes: AVX2 ECC tail `maskload`, GFG/GFF GPU
  macro-strip buffer sizing and readback/zero-weight fallback, OpenCL ECC
  power-of-two reduction and `cl_khr_fp64` guard, MinGW TLS heap-corruption
  elimination (including `cpp/fused_saliency_simd.cpp`), MSVC/Clang-CL
  floating-point contraction parity across scalar and NEON kernels, Retouch
  depth-map and source worker shutdown draining, Linux control socket `chmod`,
  export cancellation UX, Watch Folder reference index isolation, Live Preview
  Space-hold peek focus, Command Finder enabled-first selection, and consistent
  theme tokens.
- Closing the window from a dialog shown while OpenFocus is still starting now
  quits cleanly instead of leaving a windowless process running.
- With automatic threads, the default, methods A and C decode upcoming camera
  RAW frames ahead again instead of one frame at a time.
- OpenFocus B depth from RAW proxies decodes the exposure reference frame the
  same way as the exposure-matched frames. On a 110-frame ORF stack the
  reference proxy read 22 % brighter and twice as noisy, so it won a third of
  the depth map, mostly plain background.
- Fixed OpenFocus C (`openfocus_c`) bright halos along high-contrast dark edges
  and shadow/bokeh color shifts by guiding coarse pyramid levels (`1..L-1`) and
  the coarsest level from Level 0's IIR-smoothed focus weights via 2×2 max
  pooling, restoring frame-order invariance, bit-exact CPU/GPU parity, and
  faster CPU/OpenCL pyramid fusion.
- Fixed seven reliability and diagnostic issues across startup, low-memory
  systems, macOS exports, batch/alignment, and linear RAW stacks: startup probe
  initialization races, desktop RAM reserve capping on 8 GB machines, sparse AI
  preview `ResourceLimitError` fallback, macOS exFAT/SMB `rename_noreplace`
  export fallback, mismatched-size alignment frame identity reporting, empty
  batch folder auto-report suppression, and actionable non-PII mismatch
  diagnostics for linear RAW stacks.
- Fixed duplicate "update ready" status bar messages after background update
  downloads completed.
- Fixed Onboarding Tour step 4 failing to spotlight the Compare toggle button
  before a rendered output exists.
- Fixed Live Preview zoom-fit button toolbar jitter by pinning minimum width
  after stylesheet polish across Windows, macOS, and Linux.
- Fixed missing Cancel button translation (`cancel` -> `btn_cancel`) in the RAW
  Develop dialog.
- Fixed 11 deep-audit stability edge cases including RAW passthrough
  double-warp/exposure on OpenFocus A/C, OpenFocus B CPU fallback passthrough,
  borrowed band chunk staging offsets, control-server load callback chaining
  and invalid `scale` validation, directory-symlink self-updates, worker-pool
  `ContextVar` propagation, `ImageRegistration` explicit `downscale_width=None`
  FAST-mode handling, `DevicePyramid.host_levels()` fallback, and 8K
  GPU/streaming edge cases.

## [2.2.0] - 2026-12-17

### Added
- Rebuilt the unified, human- and agent-friendly CLI (`openfocus` and
  `python -m core.cli`) with subcommands (`fuse`, `batch`, `preview`, `inspect`,
  `video`, `doctor`, `describe`, `ctl`, `gui`, `recipe`, `retouch`), zero login
  required for headless execution, and full pipeline parity with the desktop UI.
- Extended single-pass zero-wait streaming alignment + exposure + fusion to all
  seven fusion algorithms across GUI, Render Queue, Batch Processing, Watch
  Folder, and CLI with automatic two-pass fallback when required.
- Added native C++17 kernels for OpenFocus A (reusable workspace, Weber-Burt,
  in-place IIR, power-16), Guided Filter, DCT, Real-Time Color Live Preview
  (13.7× faster gather), and StackMFF-V2, plus 11 Apple silicon ARM64 NEON SIMD
  hot kernels.
- Added slider + spinbox controls for fusion parameters in the right panel and
  moved detailed registration parameters to Advanced Settings.

### Changed
- Dropped `numba`/`llvmlite` from production runtime dependencies in favor of
  pure C++17 native kernels and pruned ~16+ MB of unused bundle payloads across
  Windows, macOS, and Linux installers.
- Accelerated GUI cold startup ~2× by deferring heavy scientific, network, TLS,
  and logging imports off `import main` and `OpenFocus.__init__()` and caching
  `ElidingButton.sizeHint()`, and cut application exit latency to ~60 ms
  (window hides in <5 ms).
- Upgraded OpenFocus A/B/C fusion quality and OpenFocusAlign coarse-to-fine
  stability, started smoothing at 1, shortened default output filenames to
  timestamp + method + parameter tags, and reset fusion parameters per new stack.
- Accelerated full-pipeline I/O and GPU execution: GPU zero-copy `device_ingest`
  across GFF/GFG-FGF/DCT/DTCWT, on-device OpenFocus A/C live preview tracking,
  reduced-DCT grayscale JPEG decoding for alignment and scalar exposure matching,
  single-open reduced-DCT JPEG thumbnails/previews, Homography SIFT feature cap
  (4,000), faster PNG export (zero-copy streamed `level=0` + native `libspng`
  `level=1..9` up to 256 MiB), and bounded 8K Live Preview RAM (in-place proxy
  warp, bounded IO decode slots, lazy index allocation).
- Incremental in-app updates cover the five most recent published stable
  releases: eligible OpenFocus 2.1.5–2.1.9 installations on Windows x64,
  macOS Apple silicon, and Linux x86-64 (and 2.1.7–2.1.9 on macOS Intel) can
  update to 2.2.0 with a smaller download. Older versions automatically fall
  back to the full package.

### Fixed
- Fixed a frozen-build fallback crash in StackMFF-V2 when optional JIT kernels
  are absent.
- Fixed background source preview jobs delaying foreground render starts by
  preempting previews as soon as rendering begins.
- Fixed OpenFocus alignment progress forwarding, OpenFocus C coarsest color
  cast, Apple silicon GPU fallback handling, and doctor JSON stdout hygiene.

## [2.1.9] - 2026-12-15

### Added
- Find a command from the Tools menu or press Ctrl+K to search by name, menu
  path or shortcut and run an available command.
- Native C++17 kernels accelerate Guided Filter, GFG-FGF, DTCWT, and OpenFocus B
  fusion across Windows, macOS, and Linux.
- Default output filenames now include compact fusion parameter tags (such as
  `R`, `S`, `K`, and `N`) so rendered outputs can be distinguished at a glance.

### Changed
- Bounded peak memory across Guided Filter, GFG-FGF, DTCWT, DCT, and neural
  alignment so 8K and 300-frame stacks complete reliably without out-of-memory
  failures, and sped up OpenFocus A CPU fusion and parallel JPEG stack loading.
- Aligned OpenFocus A/B/C desktop parameter controls: OpenFocus A and B expose
  Radius and Smoothing while OpenFocus C exposes Smoothing (legacy feather
  settings remain compatible in recipes and CLI).
- Normalized the bottom-left render progress denominator to the total frame
  count (`0/N` to `N/N`) across every fusion algorithm.
- Advanced Settings finds matching pages and choices as you type. Press Esc in
  the search field to clear the filter without discarding edits.
- Labels, watermarks and scale bars keep the preview visible while you switch
  between content, placement and appearance controls.
- Method comparison, batch processing, export and diagnostic dialogs group
  related choices and show their status closer to the actions they affect.
- Incremental in-app updates now cover the five most recent published stable
  releases: eligible OpenFocus 2.1.4–2.1.8 installations on Windows x64,
  macOS Apple silicon, and Linux x86-64 (and 2.1.7–2.1.8 on macOS Intel) can
  update to 2.1.9 with a smaller download. Older versions automatically fall
  back to the full package.

### Fixed
- Eliminated milky dark-background blotches and 8-bit darkening in OpenFocus A,
  and wired real smoothing across CPU, OpenCL GPU, and Live Preview.
- Fixed the Live Preview "Large" mode resolution cap on 8K stacks and removed
  serialized decode locking during preview image preparation.
- Fixed batch exposure-reference leakage between jobs, made multi-page TIFF and
  DNG exports cleanly cancellable, fixed HTML animation export progress,
  reported gallery cache errors clearly, preserved EXIF metadata on padded
  sequences, fixed depth-map legend updates, and hardened dialog shutdown
  lifecycle guards.

## [2.1.8] - 2026-12-14

### Added
- Progressive real-time render previews stream directly to the main canvas while
  fusion is running.
- Live Preview now supports Guided Filter, GFG-FGF, DCT, and DTCWT alongside
  OpenFocus A, B, and C, with adaptive proxy sizing for deep stacks and a
  sensor denoise toggle.
- Native ARM64 NEON SIMD kernels accelerate OpenFocus C fusion on Apple
  Silicon and Linux aarch64.
- Zero-dependency binary TIFF-RAW (NEF, ARW, CR2, PEF, SRW, DNG) embedded JPEG
  preview extraction speeds up RAW folder browsing and fallback conversion,
  alongside Fuji X-Trans and Bayer RGB proxy support and broader `.gpr`/`.ori`
  format recognition.
- StackMFF V4 adds two-stage sparse Top-K streaming on PyTorch CUDA and
  coarse-preview sparse Top-K tiling across ONNX Runtime, DirectML, and CPU,
  removing the 2048 px forced tiling ceiling on CUDA.

### Changed
- OpenFocus alignment is the new desktop default. It stays available in
  projects, recipes and saved preferences that selected it before, and an
  older project keeps whichever alignment method it saved. ECC, Homography
  and Homography → ECC remain available; the two Homography combinations
  keep the legacy opt-in.
- Sensor Cleanup moved from Advanced Settings into Render Settings; enabling
  sensor denoise now runs once on the fused result instead of every source
  frame.
- OpenFocus A now adjusts focus weights between powers of two as you change
  the radius. The default radius of 8 keeps its previous weights.
- OpenFocus alignment refines motion on textured areas, samples large levels
  away from their blurred rim, and checks each fit on a separate set of image
  points before applying it.
- Major speed and peak-RAM reductions across the entire pipeline for 8K and
  multi-hundred-frame stacks: JPEG DCT registration and OpenFocus B depth
  proxies, zero-copy GPU Lanczos4 ingest and GPU epilogues, persistently mapped
  pinned host staging for discrete OpenCL GPUs, single-pass DCT winning-block
  writes, disk-mapped `frame_region` borrowing across DTCWT/GFF/GFG-FGF/DCT,
  tighter band-local Guided Filter ROIs, and unified O(1) decode-budget
  accounting.
- OpenFocus 2.1.7 installations on Windows x64, macOS (Apple silicon and
  Intel), and Linux x86-64 can update to this release in the app with a
  smaller incremental download. The full package is downloaded when the
  incremental update cannot be used.

### Fixed
- Prevent large-image export freezes by streaming float32 TIFFs and making
  exports cleanly cancellable, and bound RAM-resident output history across
  repeated renders.
- Cap memory admission reserve at 1.5 GiB so 16 GB+ machines with moderate free
  RAM are not falsely rejected, and improve structured diagnostics for
  alignment and batch import failures.
- Offload heavy DNG develop work from the GUI thread, wait cleanly for
  background workers on exit, write user profiles atomically, and eliminate a
  cross-platform set of Windows/macOS/Linux file-handling and VRAM-probing edge
  cases.
- Avoid reserving compiler memory for native depth processing, so small
  renders can still run when memory is tight.
- Prevent slight exposure corrections from darkening every nonzero 8-bit
  sample in OpenFocus A, B and C.
- Keep linear and cubic OpenFocus alignment samples consistent between the
  full image and cropped regions.
- Retain valid matches on tall or wide images when aligning large vertical
  movements or rotated frames.
- Distinguish matching NVIDIA GPUs by PCI address when available and try
  another discrete GPU when the preferred card has no usable memory budget.
- Keep chain registration from fitting spurious scale on tall frames whose
  previous warp leaves zero-filled borders.
- RAW files the bundled LibRaw cannot open now convert to JPEG from the
  camera's embedded preview instead of failing, and folder imports show
  their previews again. Linear RAW and DNG output still require sensor
  data LibRaw can read.

## [2.1.7] - 2026-12-10

### Added
- Ship native macOS Intel (x86-64) desktop builds alongside Apple Silicon
  for the first time. Full DMG and portable ZIP downloads are available
  with matching website downloads and `install.sh` support. Intel Macs
  use the full package to update to this release.

### Changed
- Rendering and registration are faster, including ECC alignment, TIFF
  loading, sensor repair and render post-processing. Precision defaults
  to bit-exact. Pass `--precision fast` or set
  `OPENFOCUS_PRECISION=fast` to enable approximate computing.
- Method Compare opens with the preview taking most of the window. Drag
  the splitter to give the settings more or less height. The settings
  scroll independently with the common toolbar fixed above them. The
  original image and A/B/C results sit side by side when they fit.
- OpenFocus 2.1.6 installations on Windows x64, macOS with Apple silicon
  and Linux x86-64 can update to this release with a smaller in-app
  download. The full package is downloaded when the smaller update
  cannot be used.

### Fixed
- Zooming out on the main canvas preserves the point under the cursor
  after panning.
- Require a valid SHA-256 before downloading an in-place update package.
- Fix conflicting onnxruntime requirements for `pip install openfocus` on
  Intel macOS with Python 3.10, 3.11 or 3.13.
- Prevent an occasional crash at the start of a RAW render. The render
  process's decode threads could each create the settings store at the same
  moment the first time they read RAW develop settings, which could corrupt
  memory on Linux.
- Preserve the sanitized source EXIF (capture date/time, exposure, lens and
  GPS) in Linear DNG and CFA DNG exports, matching PNG/TIFF/JPEG exports.
  The strip-EXIF-on-export setting now applies to DNG output as well.
- Preserve the sanitized source EXIF in layered TIFF exports, and sanitize
  WebP export EXIF like PNG/TIFF/JPEG (no MakerNotes or stale source
  pixel-layout tags from JPEG-sourced stacks).
- Preserve the sanitized source EXIF in JPEG 2000 exports (JP2 EXIF UUID
  box) and in layered PSD exports (EXIF and XMP image resources).
- Consume the update-restore marker when an in-place update starts session
  recovery. Failed and cancelled restores leave later launches on the normal
  startup path, including files passed on the command line.

## [2.1.6] - 2026-12-08

### Added
- Frame sliders in the label, scale bar, and watermark preview dialogs let
  you inspect a different source frame without leaving the dialog.

### Changed
- Drag the source or result image to pan. Hold still to open the magnifier.
  On supported touchpads, two-finger scrolling pans the main canvases, Wipe,
  and Method Compare. Hold Ctrl while scrolling to zoom.
- The downsampling preview draws the resized image inside the original frame
  and shows how many pixels will be retained.
- Confirmation dialogs use a consistent button order and highlight the
  affirmative action.
- Wipe opens with more room for the comparison and keeps image dragging
  available away from the divider.
- Secondary registration methods are available under **Archived features**.
  The default selector keeps No Alignment, ECC, and Crop Only.
- Enable **Tools → Stitch Images (Experimental)** and `dialog.open mosaic`
  through **Enable experimental features** in Advanced Settings.
- Processing thread limits and AI batch size are under Advanced Settings.
  The Tools menu and fusion and registration help use simpler wording.
- Eligible OpenFocus 2.1.5 installations can update in the app with a smaller
  download on Windows x64, macOS with Apple silicon, and Linux x86-64.
  OpenFocus downloads the full package when the incremental update is unavailable
  or incompatible.

### Fixed
- Preserve genuine black pixels in registered Retouch source frames and keep
  the Retouch workspace layout stable as the pointer moves.
- Show source previews while progressive JPEG stacks load.
- Keep Wipe's native detail loading status off the image.

## [2.1.5] - 2026-12-08

### Added
- The desktop app shows service announcements and release recommendations.
  Signed-in users can review and accept updated terms when the service requires it.

### Changed
- Eligible OpenFocus 2.1.4 installations can use an incremental in-app update
  on Windows x64, macOS Apple Silicon, and Linux x86-64. OpenFocus downloads
  the full package when the incremental update is unavailable or incompatible.

### Fixed
- Show a crash report prompt once per incident and stop prompting about older
  crashes after a normal exit.

## [2.1.4] - 2026-12-07

### Added
- First-time desktop users can start a three-day trial and work offline. When
  the trial ends, create an account or sign in to continue in the workspace.
- **File → Open Image Frames** offers one filter per file type (JPEG, TIFF,
  PNG and others, all raw formats, and each raw format such as ORF or CR2)
  and remembers the last one chosen, so a folder of camera JPEGs and their raw
  files can show just one kind for range selection.
- Reopen the last source stack or a saved selection of frames in its original
  order, with the confirmed RAW import mode and scale.
- **File → Open Video** remembers the last accepted file type filter across
  restarts and language changes.
- **Ctrl+I** inverts the selected rows in the source list. The list tooltip
  shows the shortcuts for inverting and removing selected frames.
- **Match Frame Sizes (Crop Only)** in the Registration selector center-crops
  the checked frames to a shared size for export as an image stack or video.
- Stack video export can skip unchecked frames, take every Nth frame, fit a
  target duration, hold the first and last frames, and repeat playback. It also
  offers a progress bar and filename timestamps.
- Input stack video and multi-page TIFF exports use the configured filename
  template and the selected source frames.
- The video exporter can install or select FFmpeg from its options dialog and
  offers HEVC, lossless H.264, ProRes 422, and custom CRF or bitrate when the
  installed encoder supports them.
- Set a custom long-edge limit when exporting the input or registered stack
  as a video. The dialog previews the encoded dimensions.
- Export stack videos from the CLI. GIF, HTML animation and 3D turntable
  exports offer frame, size or timing controls suited to their formats.
- Export depth meshes as binary STL and review stereo images before saving.
  Depth measurement restores calibration for the same stack and supports
  editing measurement coordinates.
- Preserve queued renders and substack plans across restarts. Batch processing,
  the Batch Image Converter and Watch Folder can retry failed work. Watch
  Folder can also wait for an expected number of stable frames.
- The Windows notification area icon opens a menu for showing or hiding the
  workspace, opening image frames or a folder, and exiting OpenFocus.
- Open fusion and alignment help beside their workspace selectors.
- Text labels and watermarks can insert the image filename, a compact capture
  date, and the capture time in hours and minutes.
- Set desktop processing thread count and StackMFF V3 batch size from Settings.
- Search Advanced Settings and export or import a portable settings profile.
  Usage reporting stays configurable in Advanced Settings. CLI help documents
  the `OPENFOCUS_DISABLE_TELEMETRY` switch for a single process.

### Changed
- **Load Demo Stack** downloads 29 photographs at 2048 × 1536 on first use
  and keeps them for offline use. The example photographs are credited to
  ©悦悦GAKU.
- When only part of an image drop is imported, the status bar reports how many
  dropped items were skipped.
- Frame review findings appear with image and camera details when hovering
  over a source row.
- **Export All** honors the output format explicitly selected in the output menu.
- Method Comparison restores its window size and the reference/result divider
  when reopened.
- The source and result magnifiers remember their size and magnification across
  desktop sessions.
- The workspace remembers the Wipe comparison divider position. Focus the
  divider and press Left or Right to move it one pixel at a time.
- Zoom the source canvas using the same controls as the result view. Inspect
  per-frame sharpness scores and export them to CSV. Result details show the
  selected output's method, dimensions and elapsed time when available.
- Retouch Auto background can reuse aligned frames that are still available
  from a render. Faithful mode decodes upcoming frames in parallel when memory
  allows.
- Hold Ctrl and scroll over the Retouch filmstrip to resize its thumbnails.
  Retouch remembers the selected size.
- Configure the Retouch undo memory budget, inspect checkpoints before
  restoring them, and choose the depth overlay palette and opacity.
- Auto background reports disk storage, on-demand decoding, and a switch from
  GPU to CPU when they occur. Memory errors include recovery guidance.
- Linear RAW decoding demosaics Bayer frames with a native AHD kernel that
  produces exactly the samples LibRaw's AHD develop produces, in about a third
  of the time on one thread (0.28 s instead of 0.91 s for a 20-megapixel
  frame) and without LibRaw's four-channel working image. The first frame of
  each camera and sensor size is developed both ways and compared; any
  difference keeps that camera on LibRaw. DNG files, frames with zero samples,
  other demosaic choices, untested LibRaw versions, machines other than x86-64
  and `OPENFOCUS_NATIVE_AHD=0` also use LibRaw.
- Inspect developed RAW pixels at 1:1 scale with background loading.
- Rotate the desktop 3D depth surface through every angle. Pan with the middle
  mouse button or Shift+drag. The dialog remembers the view, detail, and lights.
  Turntable and interactive HTML exports open with the same orientation.
- Stack video export shows why compatible codecs are unavailable and refreshes
  the list when you change FFmpeg settings.
- Resume interrupted application update downloads and verify the completed
  file. Supported v2.1.3 desktop builds can update using a smaller download
  on Windows x64, macOS Apple Silicon and Linux x86-64.
- Refresh the README and website demos and document the Apache-2.0 terms for
  OpenFocus and the StackMFF models distributed by the project.

### Fixed
- The result zoom button, tooltip, and screen reader label all report the same
  image-pixel percentage, including on high-DPI displays.
- Batch processing and Watch Folder use the selected exposure reference position
  in each stack. The CLI accepts `--exposure-reference-frame`.
- GIF, multi-page TIFF, processed input export, and live preview respect the
  checked source frames.
- Choose an alignment failure policy in desktop registration options. Existing
  desktop settings stop on failure unless you choose to continue.
- Watch Folder writes every frame when running alignment only and reports how
  many files it saved.
- Cancel Render Settings to discard changes, or apply them together.
- Loading JPEG frames no longer fails with "jpeg8_decode() got an unexpected
  keyword argument 'scale'" when the installed imagecodecs cannot decode JPEG
  at reduced scale; previews fall back to Pillow.
- Include lazily imported dialogs in frozen desktop packages, including
  stack video and HTML animation export.
- The source canvas, frame slider and sharpness curve update when source
  frames are unchecked or checked again.
- Report which RAW or DNG source file changed on disk when a stack can no
  longer be processed.
- Keep the destination video intact if the OpenCV fallback produces an
  unreadable file or reports fewer frames than were exported.
- Match RAW Develop preview scaling to the final decode on Bayer sensors
  whose fourth channel has the lowest black level.

### Removed
- The unavailable private-link action in the output Share menu.

## [2.1.3] - 2026-12-03

### Added
- Export the input stack or registered stack as video from **File → Save Stack**.
- In the source list, drag to select a range, use a selected checkbox or Space
  to toggle whether those frames participate in rendering, and use Ctrl+Drag
  to reorder frames.
- Insert capture dates and times from filenames into labels. Copy selected
  source paths or reveal the files from the source list.

### Changed
- Speed up RAW loading, previews, export, and batch processing while limiting
  the number of full-size frames held in memory.
- Improve how the desktop Gallery displays community content and handles links.
- Reuse source columns when warping RGB frames with Lanczos4 on AVX2 CPUs,
  with identical pixels. On one 110-frame 20-megapixel stack, OpenFocus C
  fusion took 78 s instead of 100 s and the OpenFocus B snapshot took 108 s
  instead of 129 s.
- Run OpenFocus C's pyramid passes as fused native passes on the shared
  worker pool, with AVX2 kernels and smaller per-row scratch. On a 6-frame
  24-megapixel 16-bit stack at 2 threads, fusion took 0.73 s instead of
  1.04 s and peaked about 70 MiB lower, with identical output.
- Fuse OpenFocus A, B and depth-map row passes into native passes that build
  the gray and half-size planes in cache-sized strips instead of full-size
  planes. At 2 threads on a 6-frame 24-megapixel 16-bit stack, OpenFocus B
  took 0.40 s instead of 0.65 s and the depth map 0.27 s instead of 0.40 s,
  with identical output. A 52-frame 20-megapixel ORF render with OpenFocus B
  spent 2.9 s instead of 3.9 s in full-frame fusion, same output.
- Use direct 2D OpenCL kernels for OpenFocus C's pyramid and drop its full-size
  horizontal buffer and one of two filter planes, about 180 MiB less GPU
  memory for a 24-megapixel stack, with output identical to the CPU path.

### Fixed
- Keep account refresh off the desktop UI thread and open the matching browser
  sign-in or email verification flow.
- Prevent duplicate automatic reports when an import or render fails.
- Explain when a memory allowance is zero and handle array-backed frames in
  the render cache and exposure lookup.
- Scale Bayer RAW files from the lowest of all four channel black levels again.
  Files whose second-green black level was the lowest, such as some OM-1 frames,
  decoded with a one-level-smaller sensor range, shifting every output code
  slightly.
- Keep Batch Processing responsive when a folder or video is added while an
  earlier thumbnail is still loading. On a busy machine the finished import
  worker could be released before the dialog saw it finish, leaving the dialog
  busy and the later thumbnails never loaded.
- Harden the native Lanczos4 warp: the scalar path no longer steps a pointer
  past the end of the source image, and the native call rejects arrays that
  are misaligned for their element size.
- Prevent MinGW builds from crashing when OpenFocus native workers exit after
  CPU fusion or depth map processing.
- Align RAW stacks with ECC from a 16-bit proxy instead of an 8-bit one. A dark
  linear stack left only a few dozen gray levels in the 8-bit proxy, so frame
  magnification estimates drifted. On a 110-frame stack the alignment
  corrected 1.2 % less focus breathing by the last frame, leaving a faint halo
  of the blurred subject outline around in-focus edges.
- Use the sensor mosaic budget when preflighting native Fujifilm RAF to DNG
  conversion, so large RAF files can convert under the available memory limit.
- Keep enough memory for the next source decode during OpenFocus A fusion.
  Use disk-backed working buffers when the full native pass would exceed the limit.
- Include RAW Develop preview refresh diagnostics in the OpenFocus session log.

## [2.1.2] - 2026-12-02

### Added
- Support video files (MP4, AVI, MOV, MKV, WMV, FLV, WebM) alongside stack folders in Batch Processing (desktop file picker, path input, drag-and-drop, progressive thumbnails, and CLI `--input ... --output-dir`), using a reusable out-of-process `VideoDecodeSession` with reduced startup overhead and batched scratch space checks.
- Maximize workspace dialogs or press F11 for fullscreen. The Depth Map
  workspace gives the preview more room and expands lighting controls on demand.

### Changed
- Reuse pre-exposure aligned pixels from CLI fusion for Auto Background cleaning
  when scratch space permits. Limit outline color estimation to candidate edges.
- Reduce temporary memory for packed 16-bit RGB channel exchange with the native
  extension. Render profiles report RAW unpacking and postprocessing separately.
- Optimize StackMFF V4 (`StreamFocusNet` Flash) CUDA inference and fusion: run the FP16 checkpoint directly in pure FP16 with FP32 summary states (`bmm` streaming cross-plane accumulation), add end-to-end GPU luma conversion / fusion (`stream_fuse_v4`) avoiding CPU logits round-trips, enable single-encode feature caching (`all` / `e2_f4`) bounded by WDDM-safe effective free VRAM, expand auto CUDA tile blocks up to `1408` for `>2K` images, allow sub-`2048` whole-frame admission for deep linear-layer CUDA stacks, and avoid redundant crop copies on resident contiguous/strided tiles.
- Scale camera RAW sensor values and store them as BGR in one compiled pass
  while decoding, about 0.2 s less CPU per 20-megapixel frame with identical
  pixels.
- When memory allows, start reading the next mapped frame while fusion uses
  the current one. OpenFocus B skips frames that cannot contribute to the merge.
- Load smaller previews for large outputs and fetch original pixels on demand
  at 1:1. Prepare source thumbnails and sharpness scores off the UI thread.
- Make depth-map smoothing, comparison, retouching, and Live Preview more
  responsive. Preserve native TIFF sample depth where fusion supports it and
  defer JIT initialization while native image kernels are available.
- Offer smaller in-app updates from OpenFocus 2.1.1 on Windows x64, macOS with
  Apple Silicon, and Linux x86-64.

### Fixed
- Stop logging "RAW format 0x4F52 not supported" at error level for every ORF
  in a camera-linear stack. Checking whether a RAW is a DNG now reads its TIFF
  signature first, so ORF, CR3 and RAF files no longer reach the TIFF parser.
  A truncated TIFF header is now reported as not a DNG instead of raising.
- Finish renders with automatic defect repair when the stack has isolated
  defects but no clusters (or clusters only). The render process failed with
  "cannot mmap an empty file" while returning the empty site list; empty arrays
  now travel between processes without a scratch file.
- Upgrade the opt-in `auto_defect_repair` pre-alignment filter (`utils/sensor_cleanup.py`, default OFF in Render Settings) to detect and repair both `1x1` isolated defects (`3x3` median) and compact Bayer-demosaiced hot/dead pixel clusters up to `5x5` / `20` pixels (`7x7` spatial median with same-channel polarity purity and unmasked `7x7` neighborhood repair) that persist across `>= 75%` of up to 9 sampled frames (`>= 4` frames; strict intersection for `2-3` frames) via pigeonhole sparse evaluation.
- Prevent Windows `faulthandler` from walking other running Python threads on handled COM/Shell SEH exceptions (such as `0x80010108` `RPC_E_DISCONNECTED`) and suspend OpenFocus-owned `faulthandler` during native Windows file/folder dialogs and OLE drag-and-drop so shell extensions cannot trigger an access violation inside `python312.dll` or pollute `.crash.txt`.
- Inspect alpha pixels within the bounded preview budget (and stream large 8/16-bit RGBA/LA PNG `IDAT` rows via `zlib` when larger than the preview decode budget) so fully opaque PNGs of any resolution are treated as ordinary 3-channel RGB frames instead of failing alignment, preview, or batch processing.
- Allow recognized non-surrogate Windows cloud placeholder reparse tags (`IO_REPARSE_TAG_CLOUD*` and `IO_REPARSE_TAG_ONEDRIVE`) in `utils/project_file.py` while keeping symlinks, junctions, name-surrogate links (`IO_REPARSE_TAG_LX_SYMLINK`, `IO_REPARSE_TAG_WCI_LINK`), and unknown reparse points blocked; normalize relative local reference paths before drive checks.
- Default `tile_block_size` before checking warm StackMFF V4 CUDA reuse, track child-reported V4 CUDA idle status with 120s expiry across warmup and renders, prevent redundant V4 CUDA prewarm threads when already warm, preempt background prewarm on real jobs so user actions never stall behind it, warm OpenCL programs alongside V4 CUDA warmup, and trigger V4 prewarm when enabling GPU while `stackmffv4` is selected.
- Pause background monitor ICC polling when the application is inactive, use `nullcontext()` instead of `torch.autocast('cuda', enabled=False)` for FP32/non-CUDA inference, accept `ai.onnx` as a standard ONNX domain in TensorRT attention stabilization, and remove an unused local variable in registration.
- On Linux, reclaim loose render frame scratch after ten minutes when the
  filesystem can confirm that no process still has it open or mapped.
- Use only the part of an alignment area that lies on the image when the
  selection starts left of or above it. The origin was clamped but the width
  and height kept, so alignment looked at pixels outside the selection, and an
  area entirely off the image became one on it. Such an area is now cleared.
- Open the output actions menu when right-clicking the result canvas.
- Keep the Scale Bar font and output selectors readable when the preview uses
  more of the dialog width.
- Prevent a crash when a window's menus are destroyed during activity logging
  cleanup.

## [2.1.1] - 2026-11-30

### Added
- Browse the OpenFocus website in all 12 desktop languages, with localized
  home and contributor pages, matching user manuals, and a language menu that
  works without JavaScript.
- Choose the exposure matching reference from the input preview or source list.
  All fusion methods default to the first processed frame. The preview marks
  the active reference, and projects save an explicit selection.
- Render Settings offers optional per-channel RGB balancing and automatic
  repair of persistent isolated hot and dead pixels before alignment.
- Fusion results show the automatic defect repair state and repaired site count.
  Export a defect map for an individual result from its context menu. The PNG
  uses the source stack's pixel coordinates before alignment.
- Export stored depth from a fusion result as a color PNG or a 32-bit float TIFF
  that preserves normalized focus positions and marks invalid pixels with NaN.
- Paint per-frame fusion exclusion masks from the source header. Brush, erase,
  undo and redo work in the source view. Projects restore masks, and full,
  regional, comparison and queued renders apply them to eligible frames.
- Open microscopy OME-TIFF files from the image picker or by dropping them into
  the workspace. Preview series, channel and time groups, then fuse each group's
  Z planes. TIFF outputs retain channel, timing and calibration metadata.
- Review stable arrivals in Watch Folder Monitor for possible duplicate frames,
  large shifts and gaps in explicitly numbered focus steps.
- Save a resumable retouch project and reopen its exact fused result, sources,
  and brush undo/redo history.
- Measure calibrated physical line profiles and step heights in the depth
  viewer. Show valid sample coverage and export measurements to CSV.
- Color-manage desktop previews with the active monitor profile and fuse
  mixed-profile 16-bit RGB stacks in a shared wide-gamut working space with a
  matching export ICC tag.
- Export developed images from darktable through the OpenFocus CLI and import
  the finished 16-bit TIFF back into the library.
- Import a calibrated microscope scan in Stitch Images, fuse each XY view's Z
  stack, and stream a TIFF or BigTIFF with physical spacing and origin.

### Changed
- Show a short privacy summary on the website homepage and link to the full
  policy in each language. The footer links directly to the Apache 2.0
  application license and the README's StackMFF license terms.
- The website community section displays three equally sized QR images. The
  Discord image updates automatically when an administrator publishes a replacement.
- Nest RGB balancing under exposure matching and disable it when matching is
  off. Both modes use the reference selected in the source stack. The source
  preview marks the reference with a rounded, translucent label and regular-weight text.
- Use the standalone Live Preview action from the render toolbar. Start Render
  and the desktop render queue use full resolution by default.
- Reduce preprocessing time and memory for RGB exposure balancing. Accumulate
  channel means without converting full row strips to float32, and normalize
  directly into the destination frame.
- Prepare aligned source frames for Auto Background in parallel when the RAM
  budget covers the extra decodes. CLI and Retouch apply the rendering resource
  mode and thread limit to preparation, TIFF strip decoding and native edge cleaning.
- Measure background spill and edge occlusion with one set of distance labels
  per analysis, preserving the original pixel order within each band.
- Reduce 16-bit aligned frames directly to quarter size during Auto Background
  edge cleaning with the native area-reduction kernel when available.
- Check only surviving candidate neighborhoods once automatic defect detection
  finds sparse sites. Share those coordinates across frames and repair them in
  batches before alignment.
- Open the desktop workspace with its configured theme in one pass and reuse
  the restored local account session without a sign-in dialog. Probe OpenCL
  for the selected fusion method and defer neural accelerator initialization
  until a neural method or the GPU settings need it.
- Group the desktop menus by task and place result exports in an Export submenu.
  Remove the unavailable flat-field entry from Tools.
- Default fusion overlap to 128 pixels and retain the 1024-pixel requested tile.
  Under memory pressure neural fusion searches the model's aligned tile sizes
  for the largest tile that fits.
- Warp the frames that OpenFocusAlign defers to fusion with the exact OpenCL
  Lanczos4 path that ECC and Homography already share, instead of one CPU core
  per frame. Outputs are unchanged pixel for pixel, and the render report names
  the device that ran OpenFocusAlign's warps. Without an admitted OpenCL device,
  a row-mode fusion job lends its idle workers to the warp, as it does for ECC.
- Warp 16-bit RGB frames with Lanczos4 about twice as fast on x86-64 CPUs
  with AVX2, as in OpenFocus B frame preparation. The native warp produces the
  same bytes as OpenCV, checks that against OpenCV once per run, and leaves
  every other case to OpenCV.
- Decode TIFF pages stored as many LZW, Deflate, ZSTD or PackBits strips in
  parallel runs of strips instead of one pool task per strip. Strips stored
  back to back are read one run at a time inside those tasks, and in the host
  byte order each strip decodes straight into its rows. The decoded samples
  are the same. A source descriptor carries the memory such a page needs from
  its header, so OpenFocusAlign prepares up to four sources at a time where
  one fitted before.
- Hash each source file once per render when it validates aligned frames. The
  digest is reused only while the file keeps its size, write time, identity and
  change time, so a rewrite or replacement that preserves the timestamp is
  still detected.
- Build the OpenCL programs of OpenFocus B and the deferred Lanczos4 warp
  while the idle render child warms up, so the first render does not wait
  for them.
- Resolve the frames Homography defers through the exact OpenCL Lanczos4 warp
  while ECC estimates its transforms on them, instead of warping every frame
  on the CPU between the two steps. Outputs are unchanged pixel for pixel.

### Fixed
- Honor the selected registration downscale width on large stacks. ECC fusion
  stops when a frame is rejected under the strict policy.
- Keep queued renders bound to their original sources and show the exact
  result for each completed job. Resume dispatch when earlier work releases
  the renderer.
- Apply the desktop processing settings to Watch Folder Monitor and leave
  cancelled captures eligible to retry. Reject CLI batch destinations that
  would be scanned back into the input stack.
- Preserve annotations in layered PSD/PSB composites and per-page metadata in
  multi-page TIFF. Protect existing files during turntable format fallback.
- Verify the installer download against the published size and SHA-256 before
  launching it. Bound reads of file references supplied by projects.
- Use render-attached focus positions for eligible CLI depth exports. Keep
  HTML animation export memory bounded as more frames are added.
- Show the backend-managed Discord QR code in Contact Us and the GitHub READMEs. Opening the dialog fetches the current image from the same source as the website.
- Replace the application style sheet in place when a window applies its
  appearance. Clearing it first rebuilt Qt's style sheet machinery for every new
  window, and a later style sheet change (switching theme, for example) could
  then crash on an object that was already gone.
- Use the exact OpenCL Lanczos4 warp and the ECC `INTER_AREA` accelerator in
  desktop releases. Both admitted only the OpenCV 5.0.0 build, while releases
  resolve OpenCV 4.11.0 on Python 3.12 and ran every warp and reduction on
  the CPU. Both audited builds now pass; outputs are unchanged pixel for
  pixel.
- Decode a TIFF page whose compressed strips are stored out of strip order
  with every row in place. The parallel strip decoder placed them in file
  order.
- Reuse ECC registration when changing fusion methods with compatible alignment
  settings and automatic defect repair. Render details report preparation,
  registration, deferred warps, fusion, finalization and dispatch/display time.
- Match illustrated help text and diagrams to the owning window's theme.
- Close the workspace without importing unopened tools or waiting on the UI
  thread for an idle render child to exit.
- Release temporary StackMFF accelerator buffers when a render ends. Retry with
  smaller tiles if a GPU allocation fails, and show the actual fusion device and
  any CPU fallback reason in render and comparison results.
- Size StackMFF V4 tiles using separate CPU inference RAM and Windows DirectML
  device memory estimates. Tile even below the size threshold when the current
  budget requires it, and replan smaller tiles if CPU memory drops during a run.
- Prefer streamed PyTorch CUDA for StackMFF V4 with the managed Windows pack.
  Keep luma and logits on the host, reuse the full-stack summary across two-layer
  chunks, and use the same device budget in planning and inference. Preserve
  V4's exported Softmax axes in TensorRT engines and show the actual inference
  backends in neural fusion result details.
- Warm up the StackMFF V4 CUDA worker after loading a stack or selecting V4.
  Reuse it across nearby desktop renders so a new stack can start inference
  without reloading the CUDA runtime.
- Show the configured block limit and overlap alongside the grid actually used
  when the fusion planner adjusts the tile dimensions.
- Stop a render from failing with `partially initialized module
  'fusion_methods._openfocus_execution' has no attribute '_current'`. A worker
  could size a band job while another thread was still importing that module
  for the first time; it now proceeds as it does outside an execution job.
- Show files with upper-case extensions, such as `IMG_0001.JPG` and
  `P1010001.ORF`, in the Linux system file picker. GTK matched the picker's
  extension patterns case-sensitively, so Open frames and the other open
  pickers hid them. Folder loading and drag and drop were not affected.

## [2.1.0] - 2026-11-29

### Added
- Integrate StackMFF V4 Flash neural focus stacking and depth estimation (`stackmffv4`, marked experimental while legacy V1-V3 remain selectable via Settings -> Advanced Settings -> Enable legacy features), with bundled V4 weights in desktop and release packages.
- Add standalone interactive HTML5 WebGL 3D depth viewer export and upgrade the HTML5 focus-stack animation viewer with a desktop-parity magnifier loupe and offline 12-language UI switcher.
- Add Linear DNG export support in Batch Processing and Watch Folders, and add PSB v2 (64-bit) alongside bounded-memory per-frame progress for large layered PSD exports.
- Upgrade the Result panel zoom bar with 1:1 actual-pixels toggle, Fit-to-Window button, continuous logarithmic zoom slider, and clickable actual-pixel readout across themes and locales.
- Introduce a compact right-hand control panel, refreshed Retouch layout with faster sharpness map estimation, FolderImportDialog image/subfolder counts, and full interactive context help (`H` / help beacon) across desktop dialogs.
- Graduate DCT, DTCWT, Guided Filter, and GFG-FGF out of experimental gating, add OpenFocusAlign parameter parity with optimized region warping, and enable render completion sound by default.
- Avoid blocking modals on mixed-size stack loads in headless/control-channel mode and enable Adopt Output in Method Comparison when reusing compatible workspace full-frame outputs.
- Add an interactive desktop tour from the welcome dialog and Help menu.
  Follow the highlighted controls to browse source frames, choose methods,
  render, and compare the result.
- Add Gallery Hub, Account Center, and Honor Card dialogs in all supported
  languages. Preserve public camera and exposure metadata in Gallery uploads.
- Display Gallery comment and danmaku translations when the Gallery service
  supplies them. Choose automatic, original, or same-language danmaku.
- Open Gallery and Account Center from the main window. Browse bundled
  showcase images when the Gallery service is unavailable, and finish active
  Gallery publishing before the application closes.
- Open the Gallery showcase in a standalone window during fusion, with
  progress and a return button that preserves the workspace's live preview.
- Download smaller desktop updates for matching installations on Windows,
  Apple Silicon macOS, and Linux x86-64. Publish a patch helper for the
  official 2.0.0 desktop builds when the patch is smaller than the full package.
- Offer PyTorch CUDA on supported NVIDIA Linux systems and PyTorch MPS on
  Apple Silicon. The optional packs use the same installer and verify all
  three StackMFF models before activation.
- Use single-scale inference by default in StackMFF V3. Select dual-scale
  inference in fusion, batch, method comparison, and depth settings, or
  with the command-line inference scale option.
- Add tiled text watermarks to command-line exports and recipes. Open the
  Watermark and Batch Image Converter dialogs through desktop control.
- Show live grayscale focus layers while OpenFocus A, B, and C render. The
  selected source row follows the frame in processing order, and OpenFocus B
  keeps the focus map readable during layer blending.
- Report registration and fusion devices separately in result details. Show
  ECC resize acceleration and where reused registration came from.
- Sign in from the desktop app through your browser, including when the
  browser is signed out of OpenFocus. The app also offers direct email sign-in
  while the browser is open.
- Verify desktop email sign-in in your browser, then confirm the email link on
  your phone or computer to sign in automatically on the desktop.
- Show the embedded camera preview for Olympus/OM System ORF and Canon CR3
  files in thumbnails, Retouch navigation, compare and other preview views.
  The preview is located by reading a few bounds-checked header fields, so
  the sensor is not decoded. Before, every ORF showed a placeholder until a
  reduced sensor decode (about 0.6 s per 20 MP frame) ran.

### Changed
- Fuse each tile of a CPU tiled render once. When the image size made the
  last tile origin repeat (for example 1600, 2400 or 4000 pixels at the
  default 1024-pixel tile and 256-pixel overlap), that row or column of
  tiles was fused twice and counted twice in the blend. Those renders now
  fuse fewer tiles, and pixels in the overlap band can differ by about one
  level. Neural renders and other image sizes are unchanged.
- Apply a tile overlap of 1 pixel as no overlap. Adjacent tiles shared one
  row or column where both feather weights were zero, which rendered black
  seams on the CPU and neural tiled paths and shifted the depth range of
  tiled StackMFF V2. Overlap 0 and every overlap of 2 or more are unchanged.
- Finish tiled StackMFF V1 renders whose width or height is one pixel past
  a multiple of a 64-pixel tile at overlap 0. The last tile was one pixel
  wide and the second inference scale failed after all other tiles had run;
  it now ends at the image edge with the full tile size.
- Reuse verified camera-linear RAW calibration when reopening unchanged
  source files during the same session. A new or changed file is calibrated
  from its own sensor data.
- Choose a desktop render's automatic temporary directory from everything the
  render may store (source frames, its frame cache and staging) before any
  stage starts. Before, the first small request (registration asks for a few
  frames) chose the directory, and the frame cache, which uses the same
  directory, was disabled when it did not fit there: a 110-frame Olympus ORF
  render on Linux chose a 16 GB RAM-backed `/tmp` and decoded every frame four
  times. On Linux, a RAM-backed temporary directory (tmpfs) is now used for a
  job larger than a quarter of the computer's memory only after the disk
  volumes. Automatic scratch on a disk goes to an `OpenFocus-scratch` folder at
  the drive root, or to the per-user cache folder (`~/.cache/OpenFocus/scratch`
  on Linux) when the root folder is unwritable or leads to another filesystem,
  provided the cache folder is on the selected disk. If no volume fits the full
  estimate, later stages can select a directory for their own needs.
  The setting's empty choice is now labelled **Automatic**, and each render logs the
  directory it chose (`render.scratch`).
- Retouch prioritizes the selected source over queued thumbnails. When it
  can replay the render's adjustments on reduced pixels, it shows a bounded
  preview while loading full detail. Reduced linear RAW pixels receive the
  render's exposure adjustment before display development. Retouch keeps
  these displays within its navigation budget for quick revisits.
- Retouch resolves full-resolution alignment with OpenCV's current thread
  setting. Camera-linear RAW development uses less temporary memory, and
  full-resolution Retouch development can process strips in parallel within
  the available memory budget.
- Start renders and tiles sooner on macOS: OpenFocus remembers which volumes
  are internal until a volume is mounted or unmounted, and no longer asks
  the system before every scratch choice.
- Match exposure on the threads lent to each full-frame warp when OpenFocus B
  prepares a large stack one frame at a time. Prepared frames are unchanged.
- Run the full CI suite in parallel slices. Preserve pytest selection and
  collection errors, isolate temporary directories, and replay a crashing
  slice for native diagnostics.
- Distribute OpenFocus source under Apache 2.0 and retain prior attribution
  and model terms. View bundled licenses and any release EULA in Help.
- Build desktop packages and platform wheels with C++17 CPU kernels for
  homography ECC and OpenFocus A, B, and C. Reuse per-frame ECC pyramids and
  estimate eligible JPEG stacks from reduced grayscale decodes. Preserve
  OpenFocus depth codes and pyramid rounding across platform builds.
- Read stack previews and metadata in a single scan and reuse compatible
  isolated render workers between renders.
- Sum exposure means with integer vector sums on AVX2 processors, with
  identical values. On the laptop used for testing, the exposure mean of a
  5-megapixel frame took about a quarter of the time for 8-bit frames and a
  sixth for normalized 16-bit frames.
- Load dialogs and language packs on demand. Generate eligible 4K PNG previews
  and prepare alignment frames in parallel within CPU and memory budgets.
  Read TIFF calibration during the stack metadata scan.
- Accelerate eligible mapped alignment warps, TIFF decoding, and 16-bit display
  conversion. Use shared memory for eligible render process transfers.
- Speed up the OpenFocus alignment search, refinement, and warps on AVX2
  processors with identical output. On the laptop used for testing, aligning
  four 5-megapixel frames ran about 1.5 times as fast, and warps that read
  consecutive source columns, as most do, took about half the cycles.
- Use OpenCL for eligible large integer ECC reductions, including 8×8 area
  downsizing. Apply exact Lanczos4 warps for large 8-bit and 16-bit frames
  during ECC and homography registration and whenever a GPU render resolves
  deferred frames, in whole images or tiles. Report the device for each step
  of a combined registration.
- Share the OpenCL context across fusion, registration, and background focus
  while retaining separate command queues. Cache the remaining GPU kernels
  across launches.
- Use the optional correctly rounded FP32 build flag on OpenCL devices that
  advertise it. Budget eligible unified-memory registration against shared RAM.
  Preserve OpenFocus C's pyramid rounding on devices that lack the flag.
- Read OpenCL device budgets through DXGI on Windows and use Linux DRM VRAM
  counters when the driver exposes them and the adapter can be identified.
- Scan retained logs and crash reports using directory entry metadata.
- Prefetch OpenFocus frames within CPU and memory budgets, and reuse compiled
  OpenCL binaries across launches. Keep exact pixel checks on alignment plans,
  estimate registration memory from imported metadata, and retain enough
  working memory for ECC's OpenCV fallback.
- Speed up OpenFocus A and B on the CPU on AVX2 processors with identical
  output. Activity and detail rows no longer use gather instructions, which
  are slow on processors that mitigate gather data sampling, and packed RGB
  rows convert to gray with byte shuffles. On the laptop used for testing,
  CPU fusion of six 5-megapixel frames ran 1.1 to 1.2 times as fast with
  OpenFocus B and up to 1.1 times as fast with OpenFocus A.
- Adapt decoded-frame caches and transient RAM to available memory. Spill
  OpenFocus alignment planes to scratch under pressure while reserving RAM
  for source decoding. Keep OpenFocus B staging optional when streaming fits.
- Copy the first frame into the OpenFocus B result as whole rows on the CPU,
  with identical output. On the laptop used for testing, CPU fusion of six
  5-megapixel frames with OpenFocus B ran 1.1 to 1.2 times as fast.
- Write disk-backed frames, preview pixels and imported video frames to scratch
  in chunks up to 8 MiB, with bounded packing of strided images and exact pixel
  bytes in C order.
- Speed up eligible 8-bit and 16-bit PNG reads and banded PNG writes. Read
  orientation from the validated PNG or JPEG header and preserve lossless WebP
  metadata in one pass. Encode eligible baseline JPEGs in memory when RAM fits.
- Read eligible uncompressed 8-bit and 16-bit gray and RGB TIFF pages directly
  from the file, preserving pixel values. Keep decoder validation for incomplete
  strip tables, configured limits, and other TIFF layouts.
- Stream large LZW TIFF previews within the decode budget. Overlap source
  preparation with OpenFocus B and C CPU fusion when memory permits.
- Reuse the open stack's import mode when appending a folder, skipping the
  mode-selection scan before the loader starts.
- Compute deferred perspective, OpenFocus alignment, and OpenFocus translation
  crops directly over the requested ROI or tile, reuse direct-mapped RGB TIFF
  digests within a render scope, reuse adjacent-pair pyramids, and fuse
  OpenFocus alignment's 4D candidate search into native CPU slices while
  preserving exact source hashes, transforms, and warped pixels.
  Region warps use the full transform at ambiguous Lanczos rounding boundaries.
  Direct TIFF reads verify the file generation, cached regions stay borrowable,
  and dense search checks for cancellation between bounded batches.
- Accelerate ECC preprocessing, deferred perspective warping, and OpenFocus
  alignment on single-strip RGB TIFFs and deep stacks while preserving exact
  source hashes, transforms, and warped pixels. Account for hash buffers in
  ECC's memory check, check for cancellation between GPU resize stripes, and
  respect the thread budget during alignment and deferred warps.
- Vectorize OpenFocus C pyramid normalization, downsampling, synthesis, merge,
  and output kernels and optimize shared OpenFocus B/C depth axis blocks and
  `uint16` transpose packing with single-threaded native CPU kernels while
  preserving bit-exact `float32` and `uint16` results.
- Accelerate OpenFocus A Burt selection and shared A/B integer row kernels.
  Use scalar selection on small images to limit first-render compilation
  and include the expanded-row workspace in the large-image memory budget.
- Select OpenFocus A background pixels eight at a time on AVX2 processors,
  with identical output. On the laptop used for testing, the row selection
  took 1.3 to 1.5 times less time, and CPU fusion with OpenFocus A took 1.15
  to 1.3 times fewer processor cycles.
- Plan StackMFF V1 and V3 tiles before building the grid. Put the manual
  tile controls in a collapsible section.
- Reuse OpenCL contexts and compiled kernels across OpenFocus A/B/C and ECC
  resize jobs. Reuse upload buffers within a job and drain pending work
  before releasing buffers after cancellation or error.
- Reuse the NVML session for VRAM queries and repeat device enumeration after
  a query fails to avoid using memory information from the wrong adapter.
- Repaint the region-of-interest overlay only when pointer movement changes
  its delete highlight. Keep move and resize previews responsive.
- Accelerate OpenFocus alignment candidate scoring, similarity warping,
  uint8 translation warping, pyramid downsizing, and validity mask generation
  with single-threaded native CPU kernels while preserving bit-exact results
  and row-band cancellation.
- Accelerate ECC with a coarse-to-fine CPU solver and retain the OpenCV
  fallback when the native solver cannot accept a pair.
- Reduce CPU DTCWT processing time and peak memory with native transform
  kernels and sparse coefficient selection.
- Group desktop fusion choices under OpenFocus, StackMFF, and Other.
- Update the remaining frames' exclusion markers more quickly after removing
  large selections from the source list.
- Preselect NVIDIA acceleration review on Windows PCs with an NVIDIA driver,
  including when upgrading from 2.0.0.
- Stream background replacement focus protection and CPU focus measures in
  bounded memory stripes, replace per-pixel `3x3` linear solves in color
  guided filtering with closed-form banded computation, band initial frame
  grayscale loading, and cache the OpenCL background-focus program. Drain
  the queue on cancellation and fall back to the CPU if synchronization fails.
- Reduce pixel conversion and copying when drawing scale bars on large color
  images, preserving their geometry and 16-bit output.
- Reuse existing decoded frames during whole-image CPU OpenFocus A and C
  without adding single-use frames to disk or memory caches.
- Blend watermark stamps only over covered pixels, reusing the blend weights
  across color channels.
- Choose the PyTorch download order from the network region, with a manual
  override and a server-maintained list of mirrors. Resume interrupted
  transfers on the next source and log why the source changed.
- Resolve caption membership directly for the frame being displayed, keeping
  captioned source and registered-image browsing responsive on large stacks.
- Stream DCT, GFG-FGF, DTCWT, and OpenFocus C depth map estimation without
  materializing the stack or pre-converting all 16-bit frames to float32.
  Bound concurrent frame workers by the memory budget and preserve the
  existing focus decisions for low-contrast and mixed-bit-depth inputs.
- Paint the final preview position once per wheel zoom and request native
  detail for that viewport.
- Reuse prepared tiled StackMFF frames when switching methods on the same stack
  with matching registration and exposure settings. Check source identities
  before reuse and share the existing 2 GiB limit with retained aligned frames.
- Precompile shared OpenFocus B/C depth and transpose kernels in a low-priority
  process when the desktop is idle and enough memory is available. Stop
  precompilation when a render starts and let the render compile as needed.
- Continue compilation without the disk cache when another process holds its
  lock on Windows, avoiding repeated waits during a cold render.
- Read each source project's ownership manifest once when saving a copy with
  linked project-owned images.
- Composite transparent previews and clipboard images in bounded row bands
  while preserving checkerboard phase and display pixels.
- Reduce OpenFocus A/B/C CPU and OpenCL working sets with bounded row processing,
  reusable pyramid storage, and fewer full-image operations. Expand exact
  OpenCL ECC resize coverage and reuse successful repeated pair solves.
- Upload packed reversed-channel TIFF data without a host copy in OpenFocus
  A/B/C. Prefetch one frame when the job budget allows, and cap GPU OpenFocus
  C color readback buffers at 8 MiB. Use tiled OpenCL transposes when the
  device and compiled kernel support the work-group size.
- Refresh Batch Image Converter's queue controls once per removal and share
  the pending thumbnail icon across rows.
- Keep wipe divider repaints on the canvas with desktop stylesheets applied.
- Stream whole-image OpenFocus B when optional stack snapshots do not fit
  on disk and the streamed job fits the available RAM.
- Reuse undecorated opaque source pixmaps when switching frames in the desktop
  reader.
- Reuse sharpness scores for unchanged disk-backed previews when source
  frames are reordered or deleted.
- Hash contiguous retouch checkpoint pixels in bounded chunks while preserving
  checkpoint bytes and cancellation.
- Load fusion implementations when first used, reducing desktop startup work.
- Write neural input grayscale directly into model planes. Reduce V1 color
  reconstruction allocations, size V2 tiles from frame metadata, skip V2 weight
  maps when tiles cover each pixel once, and bound V3 hard-choice scratch by
  the stack depth.
- Accelerate StackMFF V1, V2, and V3 staging, probability post-processing,
  and frame reconstruction on CPU and DirectML workflows while preserving
  bit-exact outputs and existing resource admission budgets. Reuse a persistent
  bounded neural thread pool across upsampling, resizing, smoothing, softmax,
  and direct RGB TIFF chunk staging, add L2-blocked softmax and native row
  normalization/weighted-luma/YCbCr/argmax/scatter kernels supporting both
  contiguous BGR and direct RGB TIFF views, keep StackMFF V3 hard-mode
  selection indices in transient scratch storage, and skip redundant small-tile
  pool synchronization. Validate source dimensions and isolate row staging
  buffers. Release source views and rejected native buffers promptly, resume
  V3 fallback at unfinished rows, and check cancellation between source frames.
- On large stacks, read plain RGB TIFF pixels from the source file and retain
  native bit depth in StackMFF tile snapshots. Prepare a warped or compressed
  frame once when temporary storage can hold the prepared stack.
- Resolve prepared StackMFF V1 and V3 tile colors one source at a time.
  Bound direct TIFF staging by the available RAM and the admitted tile grid.
- Limit the lifetime of ONNX Runtime CPU work buffers and release unused
  arena memory after each StackMFF inference.
- Avoid repeated CPU topology queries while admitting each file in Batch Image
  Converter. Continue checking current memory and destination disk space.
- Fit Wipe controls in narrow result panels and keep status text available on
  hover. Refine dialog layouts, keyboard actions, and translated captions.
- Reuse OpenFocus A response rows and limit GPU output readback size. Skip
  inactive OpenFocus B merge tiles and reuse OpenFocus C pyramid buffers.
- Reduce the OpenFocus C OpenCL working set by processing the finest layer
  from packed source pixels. Log the device and admission limit on CPU fallback.
- Run half-resolution OpenFocus C depth on supported OpenCL devices. Reduce
  CPU pyramid memory and reuse OpenFocus A responses during soft and feather
  blending. Decode eligible compressed TIFF strips in parallel and read JPEG
  and PNG headers and pixels from the same file handle.
- Count prepared frames and reuse OpenFocus B scratch data for matching renders
  in the same session, including the aligned depth validity mask.
- Screen unsupported extensions before resolving paths in Batch Image
  Converter, speeding up imports from folders with sidecar files.
- Bound PyTorch CUDA and MPS attention workspace while retaining all focus
  layers. Reuse CUDA worker admission on completed tile sizes and reuse logits
  storage for probabilities. StackMFF V2 reads only contributing color strips.
- Accelerate integer exposure matching, fusion output conversion, and 16-bit
  previews with native row kernels. Preserve per-pixel 16-bit exposure
  normalization and OpenCV's reduction for normalized grayscale. Check for
  cancellation between exposure strips. Encode compressed TIFF strips in a
  bounded queue and preserve their output order.
- Prewarm the first render process after loading a stack when memory permits,
  and prepare the first display preview while remaining headers are scanned.
  Reuse display buffers when panning or zooming and accelerate eligible 8-bit
  PNG exports with the existing color and metadata handling.
- Coalesce canvas, Wipe, and method comparison updates during interaction.
  Refresh only affected retouch tiles during undo and redo.
- Speed up packed OpenFocus A, B, and C fusion, exposure adjustment, tile
  reduction, and alignment with AVX2 on supported CPUs. Preserve scalar pixel
  arithmetic for strided views, wide integer sums, and float rounding.
- Bound packed RGB alignment loads to the supplied input row width.
- Use AVX2 for OpenFocus A/B depth selection, RGB tile accumulation, and ECC
  affine and homography refinement. Use fused multiply-add for depth
  resampling on supported CPUs. Retain scalar update order for overlapping
  image views and scalar variance decisions for nearly flat ECC samples.
- Speed up OpenFocus A, B, and C with reusable OpenCL upload buffers,
  persistent native workers, and SIMD depth and pyramid kernels.
- Check repeated original paths once when validating a desktop export
  destination, including exports from large image stacks.
- Count physical CPU cores from Linux sysfs when processor records omit
  topology. Preserve caller-relative files when launching the desktop app.
  Finish conversion work safely during shutdown and support private Unix
  control sockets up to the platform path limit.

### Fixed
- Relax the ECC scale limit during desktop fusion when a larger transform has
  strong correlation and enough overlap. If ECC cannot use a transform, keep
  the frame and finish fusion with the previous transform. The output details
  identify the fallback.
- Keep a finished progress dialog from reappearing four seconds later during
  an output drag, where it blocked all input and could not be closed.
- Ignore results dragged from the output list and dropped back on the main
  window instead of starting an import while the drag is still running.
- Show work whose size is not known yet as a still, empty progress bar. Qt's
  busy animation, used before by Auto background, stack loading, the render
  status bar, exports and other waits, drew a block that scrolled and wrapped
  around the bar and jumped about while a worker kept the window busy.
- The Save dialog no longer keeps Layered TIFF as its default format after a
  layered save fails or is cancelled: Layered TIFF becomes the default only when
  a layered export succeeds, and plain TIFF is remembered otherwise.
- When a stack is too large for layered TIFF export, the error now explains what
  a layered TIFF holds, why it needs several times the image's size in memory,
  the estimated and allowed amounts, and suggests plain TIFF or Layered PSD / PSB
  instead of only reporting that the memory budget was exceeded.
- Auto background no longer flickers when the mouse moves over its dialog in
  the first seconds of a run. **Replace background** shrank the dialog to the
  progress card while the worker was starting and keeping the window busy; a
  window manager that keeps a floating window's size (Hyprland) then showed
  stale frames of both layouts until the window caught up. The dialog now keeps
  its size, with the progress card at the top.
- Write the messages of twelve processing modules to the session log. They
  used loggers outside the `openfocus` namespace, whose file handler does not
  pass records on, so OpenFocus B's GPU fallback warnings and full-GPU-depth
  decisions, the ECC GPU resize device, OpenCL Lanczos4 warp diagnostics,
  source preview and temporary-directory warnings, background fill and RAW
  develop diagnostics never reached the log or a report bundle. Closing the
  session log now also restores the logger's propagation, so embedding and
  test handlers receive these records again.
- Show the current Japanese and Spanish translation of the comparison
  "Stopping…" status. Their locale tables listed the key twice, and the older
  wording won. Other keys listed twice in one locale table were removed as
  well, and a test now rejects a key listed twice.
- Render only the part of an ROI that lies on the image when the selection
  starts left of or above it. The origin was clamped but the width and height
  kept, so the render, the pasted region and the provenance covered pixels
  outside the selection. A selection entirely outside the image now starts
  no render and says so in the status bar.
- Stop a leftover update-restore marker from restoring a later session. An
  update with an empty workspace no longer leaves a marker, and a marker
  whose snapshot is gone is removed at startup instead of waiting for the
  next session's snapshot.
- Restore the stack folder when undo crosses a stack load, so exports and
  folder-based names use the restored stack's folder.
- Keep the displayed frame after applying a flat field instead of jumping
  to the first frame (or to the frame last restored by undo).
- Reopen the load-scale dialog at a remembered 29%, 57% or 58% instead of
  one percent lower.
- Decode camera-linear RAW files with an odd sensor width or height at full
  resolution when they are loaded at half scale or less. The incomplete
  colour block on the odd edge tinted the last row or column. Even-sized
  sensors decode as before.
- Honor grayscale PNG transparency keys at every supported bit depth in
  previews and renders.
- Reject non-opaque grayscale TIFF alpha and retain 16-bit grayscale samples
  when the page is opaque, including separate planes and partial edge tiles.
- Use the default tile size when a project, or a value saved in the
  preferences, sets a tile smaller than the 64-pixel minimum, and reject such
  a template. A 0- or 1-pixel tile split each frame into millions of tiles,
  and opening the project saved the value for later sessions.
- Report a project file that is not valid UTF-8 as unreadable instead of
  raising an unhandled error from File > Open.
- Resolve portable project source folders from the project directory. Save new
  video references as absolute paths and preserve the working-directory path
  used by older OpenFocus video projects.
- Refuse to save a project over one of the stack's source images.
- Give saved images, projects, templates, recipes and other files OpenFocus
  writes through a temporary file the permissions a direct write would give
  them. An overwritten file keeps its permissions, and a new file follows
  the destination directory's default access policy and the system umask.
  Crash-recovery snapshots, account data, feedback packages and caches stay
  readable by the owner only.
- Flush saved projects, templates and recipes to disk before they replace the
  previous file, so a power loss cannot leave an empty or partial file in its
  place. The crash-recovery snapshot is not synced, to keep the window
  responsive after loads and renders.
- Refuse a batch whose fused result already exists among its input frames,
  for example after an earlier run with "Same folder" output, instead of
  fusing the earlier result into the new one as an extra frame. A result one
  folder of a run writes into another source folder is no longer loaded as a
  frame of that folder.
- Preserve each aligned frame's own EXIF, including pages of a split TIFF
  stack. The desktop Strip EXIF setting applies to fused and aligned exports.
- Keep the first frame's EXIF in CLI batch results (`--output-dir`), as
  single-stack output already does.
- Auto background no longer blurs out-of-focus foreground in front of the
  subject (moss or leaves between the lens and the subject). When the source
  files' EXIF focus steps identify both focus endpoints, that direction
  replaces the one guessed from the pixels, which a large foreground could turn
  around: the soft preset then took the far-focus frame and hazed the
  foreground, and the sharp preset took the nearest frame. Regions in front of
  the focus range now stay as stacked and, once they are a sizeable share of
  the background, no longer count toward choosing the soft frame. Retouch
  checkpoints record the direction used so a replay does not depend on the
  source files. Foreground protection works on small results and ignores
  alignment padding. Clean mode feathers its correction at the same edge
  where the replacement blends into the preserved foreground.
- Auto background keeps small smooth patches in that near foreground as
  stacked when they reach the frame edge or the subject, such as a blurred
  leaf at the bottom of the frame. Only fully enclosed patches were kept
  before, so the background frame showed in the others as smoothed blotches.
  Patches under 1 % of the image that border the near foreground are kept;
  the open background behind the subject is replaced as before.
- Match scalar and AVX2 rounding in OpenFocus A background accumulation.
- Initialize OpenFocus A's first selection band safely when no background
  accumulator is present.
- Reduce Windows memory pressure during large OpenFocus A renders by flushing
  mapped writes and reclaiming cached sources before retrying JPEG warp admission.
- Verify all encoded file bytes when reusing file-backed alignment plans and
  preserve decoded BGR fingerprints for directly mapped RGB TIFF frames.
- Release Retouch pixel buffers as soon as the dialog closes while background
  workers finish cooperatively.
- Preserve available camera, exposure, and other export-safe EXIF when
  exporting camera RAW sources, including supported RAF and RW2 previews.
- Preserve saved result metadata and protect original stack files during
  desktop exports. Release ROI previews and finish export and batch cleanup
  safely when closing the window. Resolve Qt UI font fallback families and
  find uppercase multi-page TIFF containers when reopening projects.
- Preserve spaces in batch output subfolder names and retain the failing
  decode or transfer location in isolated-render diagnostic reports.
- Discard superseded render results before opening them, release batch workers
  that finish during teardown, and refresh Wipe after removing an output.
- Allow desktop control to start an eligible batch while folder thumbnails load.
- Keep the guided tour usable through render completion and cancellation.
  Improve video and batch progress and prepare drag-out files off the UI thread.
- Bundle trusted CA roots with the desktop app so sign-in and other HTTPS
  requests can verify server certificates on macOS.
- Report a memory limit in the batch converter, mosaic and flat-field
  previews, and the TensorRT backend without risking a crash while the error
  is being handled.
- Keep desktop sign-in responsive when the browser opens an idle connection,
  handle unsupported system proxy schemes, and recover stale macOS Keychain
  sessions after a confirmed write mismatch.
- Restore embedded TIFF thumbnail previews in Batch Image Converter.
- Reject Linux control socket paths that are too long for Qt clients and
  preserve fixed-width text in the Environment Info dialog under application themes.
- Keep desktop updates recoverable across channel changes, failed delta
  downloads and interrupted installation. Verify the Windows website
  installer against the release's published size and SHA-256 digest.
- Use the Darwin C ABI for system memory and CPU topology probes, including
  64-bit page sizes and validated system counter lengths.
- Choose a discrete GPU whose free memory can be read when more than one is
  installed. A larger GPU without that reading, such as an Intel discrete GPU
  on Linux, was chosen before, and most GPU work then fell back to the CPU.
- Admit large JPEG stacks for ECC using reduced grayscale decodes, including
  with GPU acceleration enabled. Keep registration warps at full resolution.
- Budget sequential decode and processing peaks separately. Decode RGB JPEGs
  directly into BGR and stage large deferred stacks one processed frame at a
  time before OpenFocus fusion.
- Use scratch-backed decode, perspective warps, and exposure matching for
  eligible full-size JPEGs that exceed the staging RAM budget. Map compressed
  input read-only and release temporary views after each source pass.
- Keep OpenFocus B from reading ahead more frames than memory allows when it
  blends on an integrated GPU with little free RAM.
- Plan OpenFocus B's mapped integer-frame fusion using its bounded RAM
  working set and release source mappings after their depth and merge passes.
- Upload frames in OpenFocus-owned scratch files to the GPU from a read-only
  view. A non-blocking upload from the writable mapping could stall on
  Linux with an Intel GPU while the system rewrote the file to disk over and
  over: a 40-frame OpenFocus B render with its frame cache on disk wrote about
  6 TB and took 100 minutes in power-saver mode.
- Bound OpenFocus alignment memory for deep stacks by reusing cached source
  pixels during estimation and staging the resolved frames during fusion.
- Stop retrying resized OpenFocus A, B and C renders requested through the
  Python API with the low-memory plan. That plan did not count the RAM that
  resizing needs, so a render rejected for memory could still start.
- Release the isolated render worker after a memory error so the next render
  starts with fresh native memory and device contexts.
- Free cached source frames and retry at reduced memory before refusing
  OpenFocus alignment or OpenFocus A, B, or C fusion when free memory has
  fallen to the amount kept for the rest of the system.
- Default new watermarks to fusion results. Apply removes unchecked watermark
  scopes, scale bars on the selected target, and unchecked labels.
- Retain OpenFocus B's prepared images when switching fusion methods with
  compatible source and registration settings.
- Keep the desktop control connection responsive while Retouch asks whether
  to apply or discard edits.
- Process large Auto Background stacks at full resolution by moving focus
  tables to scratch storage when RAM is limited and reading aligned frames and
  validity masks one at a time.
- Plan Auto Background memory for CPU focus analysis when GPU acceleration is
  enabled but no compatible OpenCL GPU is available. Large stacks that fit in
  RAM no longer move focus tables to scratch storage or fail when temporary
  storage is short.
- Show live focus layers on new full renders started from an earlier output,
  including when output history is browsed during alignment or preparation.
- Keep the source loupe visible during a render, then replace its preview
  with native detail when the active frame is ready.
- Reject new stack imports during a render so they cannot replace the original
  stack after the result appears.
- Show finalization and publication after the counted fusion work. Collect
  depth validity while reading the aligned frames for fusion.
- Show progress while restoring a startup recovery snapshot, and keep the
  snapshot when restoration is cancelled.
- Allow a new folder or video stack to load after applying a watermark.
  Preserve the watermark on historical outputs.
- Explain why Image Stitching and Dust Map are unavailable in this release,
  even when experimental features are enabled.
- Choose a fallback font for watermarks when the selected face cannot lay out
  the complete text at the requested size.
- Keep DTCWT focus scores independent of where NumPy allocates its work buffers.
- Close the desktop process when its CLI launcher times out waiting for the
  control channel, and explain how to complete first-run sign-in.
- Give comparison alignment workers on macOS enough stack for the first
  native alignment kernel compilation.
- Reflow contact cards to fit the available width so the QR codes can remain
  at their scannable size without being clipped at the right edge.
- Recover a desktop email sign-in after a lost connection to the approval
  endpoint without sending a second email. Record the failed request stage
  without logging sign-in credentials.
- Keep Start Fresh available while recovery checks saved source paths. If
  the user starts fresh, keep the previous snapshot until there is a new
  session to save.
- Carry over a Windows portable build's existing device registration when
  restoring its saved sign-in after an in-place update.
- Show the fusion method once in output names after rendering all methods.
- Open dropped or externally supplied `.ofproj` files through the same project
  workflow as the File menu. Accept macOS file-open events from the packaged
  app and forward selected paths from the installed Linux launcher.
- Keep the startup reply available until the second process reads it, so
  Windows file forwarding is acknowledged reliably.
- Reuse one account registration for the same Windows installation and
  consolidate older registrations identified by locally retained device IDs.
- Restore the isolated agent smoke and menu sweep after the desktop sign-in
  requirement. Return a nonzero exit status for failed smoke checks.
- Admit StackMFF tiles against live render-process memory, including the host
  memory needed if GPU inference falls back to CPU.
- Use consistent visible QR code sizes in the Contact Us and Support Us
  dialogs while preserving the artwork and a scannable white border.
- Let users cancel a stuck video import or close its scale dialog. Video
  decoding runs in a separate process so another import can start in the
  same session.

## [2.0.0]

This stable release includes the features introduced in the 1.77.0 beta series.

If you are upgrading from 1.77, Image Stitching and Dust Map are temporarily
disabled while development continues. Flat-field correction is also
unavailable in batch processing and on the command line in this release.

### Added
- Show the actual whole-input or tiled processing mode, tile geometry, and
  fusion settings for each result in the output list.
- Add Follow System to the theme menu and offer small, medium, large and custom interface font sizes. The custom editor previews the proposed size beside the default.
- Add a Neutral Gray desktop theme with a mid-gray canvas for the workspace, image comparisons, retouching, depth previews, and the label, watermark and scale bar editors.
- Offer a hardware-matched TensorRT and PyTorch CUDA pack for StackMFF on supported Windows NVIDIA systems. Install it from Setup or Settings, including after a desktop upgrade. Neural renders try supported engines within the memory budget and report the actual execution device and fallback reasons.
- Offer a PyTorch download mirror and installation from verified local archives. Show byte counts during download and unpacking, then show GPU verification separately.
- Show the Windows taskbar and notification area icons while the initial sign-in window is open. Clicking the notification area icon brings the current dialog or workspace forward.
- Batch Image Converter now defaults to a sibling `_converted` folder and previews the destination for the selected file. Choose a source-relative or custom folder, cap the long edge at 2K/4K/8K, or shrink by percentage. DNG keeps sensor dimensions. Unchanged same-format images are counted as skipped. Right-click queue rows to remove the selection.
- Add an opt-in OpenCL GPU path for OpenFocus A fusion (`use_gpu=True`),
  porting the Burt-pyramid focus response, winner-take-all selection with
  low-response background accumulation, low-response blending and output
  conversion to device kernels. Verified bit-exact against the CPU path
  (`ndiff=0`, ~2.0x faster end-to-end on a 60-frame 2048x1366 stack on RTX 4060
  Laptop); falls back to CPU when the device budget or build fails.
- Prepare Linux x86-64 desktop release archives and website downloads, alongside
  the separate headless CLI distributed through PyPI.
- Add an opt-in OpenCL GPU path and compiled CPU kernels for Guided Filter fusion
  (`use_gpu=True`), porting saliency (channel sum, Laplacian, Gaussian, online
  argmax), base/detail decomposition, two-scale guided-filter weight refinement
  (`r=45` base and local-memory mean-shifted `r=7` detail), and weighted
  reconstruction to pure OpenCL 1.2 FP32 kernels with single-frame streaming
  and automatic CPU fallback. CPU optimization is bit-exact (`ndiff=0`,
  3.2x–5.3x faster on single thread); GPU achieves `max_diff=1` (`>=99.96%` exact
  on real/synthetic scenes, identical PSNR 39.54 / SSIM 0.9968 on
  `tools/synthetic_benchmark.py`) and up to 18.8x–35.6x warm speedup vs
  baseline CPU (t=1) / 4.4x–11.1x vs optimized CPU (t=1) on RTX 4060 Laptop.
- Add an opt-in OpenCL GPU path and compiled CPU kernels for DCT fusion
  (`use_gpu=True`), streaming single frames through OpenCL 1.2 fixed-point `uint8`
  / FP32 block-variance computation, online block argmax, and selected-block
  reconstruction with automatic CPU fallback, achieving 100.0000% bit-exact
  output (`ndiff=0`, `max_diff=0`, identical PSNR 40.13 / SSIM 0.9965 on
  `tools/synthetic_benchmark.py`), 1.6x–2.6x CPU speedups across thread counts,
  and 10.3x–22.1x warm GPU speedup vs baseline CPU (t=1) on RTX 4060 Laptop.
- Add an opt-in OpenCL GPU path and compiled CPU Numba kernels for GFG-FGF
  fusion (`use_gpu=True`), porting dominant channel selection, Scharr frame
  focus scoring, Gaussian-like four-neighbourhood gradient with mean-difference
  focus mapping, fast guided-filter refinement (`s=4, r=5, eps=0.3`),
  Sobel-tie-broken streaming selection, and weighted reconstruction to pure
  OpenCL 1.2 FP32 kernels with single-frame streaming and automatic CPU
  fallback. CPU optimization is bit-exact (`ndiff=0`, 3.7x–8.4x faster on
  single thread for 640x360 / 1024x768 stacks); GPU preserves `PSNR=40.85,
  SSIM=0.9970, ghost%=1.31` on `tools/synthetic_benchmark.py` (`99.23%`–`99.91%`
  exact, `max_diff=1` on real/synthetic scenes) with up to 19.1x–61.3x warm
  speedup vs baseline CPU (t=1) / 5.7x–36.6x vs optimized CPU (t=1) on
  RTX 4060 Laptop.
- Add opt-in OpenCL acceleration for DTCWT fusion (`use_gpu=True`), with
  single-frame uploads, host and device memory checks, and automatic CPU
  fallback. The CPU path uses compiled 3×3 majority voting while retaining
  the upstream wavelet transform and its established output.
- Add an opt-in OpenCL GPU path for OpenFocus C pyramid fusion
  (`use_gpu=True`), porting the full weighted-pyramid chain — normalize,
  Gaussian down/up, detail+weight, IIR weight filter, merge, collapse and
  output — to device kernels. Verified bit-exact against the CPU path
  (92-frame 2048x1366 stack: ndiff=0, ~3.8x faster on RTX 4060 Laptop);
  falls back to CPU when the device budget or build fails.
- Accelerate large fractional image reductions during ECC registration on supported Windows OpenCL GPUs. The CPU solver and Lanczos warp produce the same alignment, and the job log records completed GPU resizes.
- Show estimated RAM and GPU memory in Render Settings, including expected CPU
  fallback when the selected neural render does not fit the device budget.
- Reuse saved OpenFocus B/C and StackMFF V2/V3 depth across compatible workspace results. Switching measures updates the map and the saved parameters automatically. Show the 2D preview before building a requested 3D surface.
- Open Method Comparison in whole-image view, with compatible workspace fusion
  results automatically selected and shown using their original settings and
  aligned coordinates.
- Add the Discord invite and the WeChat Official Account QR code to both website languages.
- Group GitHub and Discord under Community links in Contact Us. Scan the branded
  Discord QR code to open the current invitation published by OpenFocus.
- Keep progress, cancel controls, and timed notices on the left of the desktop
  status bar and a sponsor invitation that opens Contact Us on the right.
- Open the user manual on GitHub in the current interface language from Help.
- Show the current public sponsor acknowledgments in Support Us, with equal-size Alipay and PayPal payment codes.

### Changed
- Display a disabled Extensions (In development) entry after Help.
- Load the current WeChat group and Official Account codes in Contact Us and
  the Alipay and PayPal codes in Support Us from the OpenFocus service.
- Show the GPU and available engines in AI Acceleration Components. Keep
  installation controls reachable when the window is narrow.
- Default to the SJTU PyTorch mirror when the Windows region is China mainland. Use the official source directly in other regions.
- Collapse workspace algorithm parameters by default. Open them as needed and reclaim space for the source and output lists on collapse.
- Keep the stable-release note on the beta updates checkbox in Advanced Settings.
- Enable OpenFocus A, B and C by default. The other fusion methods require
  **Enable experimental features** in Advanced Settings or `--experimental`
  in the headless CLI. Saved projects and recipes retain their chosen method.
- Group render settings by workflow, brightness and color, and output. Adjust fusion sharpening from 0% to 200% in desktop renders, batch jobs, and the CLI. The 100% default preserves the previous sharpening amount.
- Keep the batch queue visible beside Method, Output and Options tabs. Group depth-map source, appearance and export controls beside the preview.
- Reorganize Labels, Watermark and Scale Bar around live previews and fixed Apply and Cancel controls. Drag a label in Fit view to set its position.
- Choose the default font size for new labels and automatic scale bar captions from the target image resolution.
- Open workspaces at their intended size when the screen has room. Use scrollable panes on smaller displays and restore the side-by-side divider position when space returns.
- Load the published email addresses, institution name and website links each time Contact Us opens.
- Move frame review and cancellation to the source frame context menu. With the list focused, Ctrl+Shift+I includes all frames, Ctrl+Shift+X excludes all frames and Ctrl+Shift+F starts or cancels review. On macOS use Command. The cancellation notice clears after five seconds.
- Edit OpenFocus A/B/C smoothing in whole levels, one per click. Fractional values
  from existing projects and recipes keep their original precision until edited.
- Retouch’s Auto background dialog explains when to replace the background and when to use the Source Brush. It groups source and edge options, reports progress through preparation and replacement, and supports cancellation and retry.
- Speed up Auto background’s registration mask checks and edge cleaning. Large stacks can use an OpenCL GPU for focus statistics with an exact CPU fallback.
- Publish unsigned Windows builds with SHA-256 hashes for the installer and portable archive.
- Save consented error reports as failures occur so the next launch can retry
  pending uploads. Preserve the original render error, stage and memory
  measurements when available. Offer uncaught Python exits for review on the
  next launch alongside native crashes.
- Use each indexed TIFF page's color map for previews, full-resolution fusion and conversion.
  Preserve 16-bit palette colors, orientation and embedded RGB profiles.
- Read original working-image pixels in the loupe, Method Compare, Wipe, watermark and scalebar previews.
  Method Compare's 100% view maps one image pixel to one physical display pixel, including on high-DPI screens.
- Apply exposure matching in OpenFocus fusion through a per-frame lookup table
  of every 8- or 16-bit code, computed by the existing per-sample arithmetic
  and applied in parallel row bands, instead of float strips on one thread.
  Output pixels are unchanged.
- Group rotation and flip in one Edit submenu. Retouch Result offers workspace outputs and existing image files.
- Open feedback channels or local diagnostics from Help → Report a Problem. The log folder is accessible beside Close on both tabs.
- The browser now shows a localized receipt when a desktop sign-in request arrives,
  when the browser has no active session, or when the user needs to try again.
- Require an account to enter the desktop application; a saved sign-in can be
  used offline. Signing out returns to the sign-in screen.
- Reuse one account device slot across installed, portable, and source builds
  for the same Windows user, even with different settings directories.
- Group advanced desktop settings into General, Fusion, Registration, and Startup and Updates.
  Keep the tile size and overlap visible and write detailed session logs by default.
  Automatic error reports and usage statistics start checked and preserve saved opt-outs.
- Smooth OpenFocus B detail scores with per-row column sums, reflecting rows
  once per row and columns only at the edges. Output pixels are unchanged.
- Resample OpenFocus gray reductions and depth expansion one vertical tap at a
  time across a whole row, so the column loop vectorises; each pixel keeps its
  order of float32 operations. Output pixels are unchanged.
- Resample the columns that an OpenFocus gray reduction repeats two horizontal
  taps at a time across a whole row, so that loop vectorises as well; each
  pixel keeps its order of float32 operations. Output pixels are unchanged.
- Expose the active render stage through the local control channel.
- Stop writing aligned frames to the render's frame cache when only their
  exposure-matched frames are read again and the stack is too large for the
  desktop to retain aligned pixels, halving that scratch traffic for large
  OpenFocus stacks. Output pixels are unchanged.
- Record render dispatch and stack-load admission milestones in local logs to
  help diagnose stalled work.
- Advance OpenFocus depth IIR filters in 2048-row native calls instead of
  128-row calls, so row workers no longer wait on each other to start the
  next call. Output pixels are unchanged.
- Record Windows memory commitment and process usage when neural sessions fail.
- Blend StackMFF V3 soft-mode colors in smaller row bands on wide images to
  reduce temporary host memory during color reconstruction.
- Convert OpenFocus source frames to gray codes in parallel row bands instead
  of on one thread. Output pixels are unchanged.
- Mark Dust Map and batch flat-field correction as experimental desktop tools.
- Find the sources an OpenFocus B depth map uses in one compiled pass instead
  of NumPy slices. Output pixels are unchanged.
- Default desktop updates and public downloads to stable releases. Users can
  opt in to beta updates through Advanced Settings or the welcome dialog.
- Download and verify supported desktop updates while the app is idle. Keep
  release notes with the staged version and apply it from Restart and Update.
- Place Japanese last in the desktop language menu.
- Store registration results in the user cache with a shared 2 GiB budget and
  a Clear Registration Cache action in Advanced Settings.
- Prepare ECC source frames concurrently within the alignment stage's CPU and
  memory budgets. Preparation and pair estimation share one bounded worker
  pool; RAW decoder OpenMP work stays serial inside each worker. Alignment
  transforms, cropping and output pixels are unchanged.

### Fixed
- Open Linux desktop menu entries from bundle paths that contain percent signs.
- Show embedded TIFF thumbnails stored after the main image in the batch converter, including their display orientation.
- Keep existing Method Comparison previews visible and update their crop or
  size during another method's fusion.
- Match exposure, base correction, and effective sharpening when reusing
  workspace results in Method Comparison.
- Keep queued batch rows fully visible when long folder paths add a horizontal scrollbar.
- Name each Render All result and its suggested export file after the fusion method that produced it.
- Keep the workspace responsive when opening or closing Support Us while its
  network requests are pending.
- Keep Labels, Scale Bar and Watermark previews editable during fusion. At
  100%, use available original pixels and keep the Fit image visible while
  any required decode waits.
- Reuse matching registered frames in Alignment only without starting a
  render worker. Carry the current exposure matching choice into the mode
  unless it already has an explicit choice.
- Show the matching download icon on the Linux desktop button on the website.
- Let StackMFF accelerator workers exit normally after inference. A slow GPU shutdown no longer discards completed output.
- Keep TIFFs with tiny embedded thumbnails visible in Scale Bar. Draw the bar on the thumbnail and show its caption at readable zoom levels.
- Reuse the last alignment across fusion methods when the original frame selection and registration settings are restored.
- Report project restore completion after the desktop has applied the frames and settings, including after an update restart.
- Stop desktop renders and affected batch stacks when registration rejects a frame.
  The error identifies the frame and the reason. Older projects use the same behavior.
- Include the Qt XCB shape dependency in Linux desktop builds and use the
  OpenCV wheel without its own Qt libraries.
- Release the heavy-job lock if a wait diagnostic fails, so later renders and
  stack loads can continue.
- Bound Windows memory admission by reported commit headroom as well as
  available physical RAM, avoiding plans above the reported commit limit.
- Stream baseline 4:4:4 JPEGs in Batch Image Converter, including 16-bit
  sources. Failed source rows now retain the codec or filesystem error.
- Include the immediate Windows job object's per-process commit limit in
  admission when that limit is present.
- Budget native Fujifilm RAF-to-DNG conversion for the full sensor mosaic,
  strip writer and embedded preview. Large GFX files can now convert under
  memory limits that still protect the desktop.
- Keep OpenFocus A on the GPU when a streamed source and the fusion workspace fit
  in memory. Long stacks can reuse cached frames without filling the decoded RAM cache.
- Close the isolated language audit without project confirmation, including
  when an audit error interrupts the run.
- Remove temporary launch-film frames when full video generation fails or is
  interrupted with Ctrl-C; preview frames remain available for inspection.
- Keep sign-in methods available while a browser or email sign-in is pending;
  choosing another method or retrying cancels the previous attempt and ignores
  its late callbacks.
- Restore the saved desktop workspace after an update without showing a failure
  dialog while its source images are still loading.
- Wait for asynchronous image progress dialogs in the menu action sweep.
- Keep private control sockets within Unix path length limits.
- Honor cancellation after the final linear RAW header is read, before memory
  admission, and ignore native crash headers embedded in exception text.
- Apply watermark changes and keep source and output scale-bar calibration
  separate when both targets are selected.
- Close finished batch progress dialogs before showing their summaries, and
  report retouch source loading as busy to the local control channel.
- Show the selected captured source immediately in Retouch Result when its preview
  is available. Scrubbing coalesces full-resolution loads and keeps brush settings
  available while the selected source pixels and validity mask are prepared.
- Report a stack load as finished only after the desktop releases its loader,
  so control clients can render as soon as their load completes.
- Handle Windows lock contention when opening the report queue and depth cache.
- Run deferred ECC and homography resampling on the render's planned threads
  with the published OpenCV packages. Their Python bindings do not expose the
  active parallel backend, so every warp ran on one core; the backend is now
  read from OpenCV's build summary. Output pixels are unchanged.
- Release an older retained aligned mapping when a frame derived from it is
  retained again. The new mapping's provenance kept the older one alive
  beside it, outside the 2 GiB retention limit.
- Size the right panel on first launch so Render, Render Settings and Compare
  stay visible when the window has room for the configuration and lists.
- Show the selected fusion method's GPU model or CPU in the right panel. The
  tooltip identifies the backend and whether a device ran the last render.
- Guard against render process mismatches after a Windows source checkout changes
  while OpenFocus is running.
- Keep the sharpness curve and navigation in source order after a drag reorder,
  and prevent an unmodified scroll wheel from changing settings controls.


## [1.77.0] - 2026-11-11

At the time of the [v1.77.0-beta.3 prerelease](https://github.com/Xinzhe99/OpenFocus/releases/tag/v1.77.0-beta.3), v1.76.0 is the latest stable release.

### Added
- Accelerate OpenFocus B depth processing and source merging on compatible
  OpenCL GPUs, with bounded GPU stages and CPU fallback when full GPU depth is
  not admitted; OpenFocus A/C and alignment use the CPU. Package PyOpenCL for
  supported desktop and CLI builds; an OpenCL GPU driver and compiler remain
  required.
- Add the Discord community to Contact Us and a Support Us dialog with Alipay and PayPal codes.
- Reuse a private device identity for account sign-in and display the device limit.
- Send app run, platform and report build channel metadata to the account service.
- Skip automatic error reports from development runs.
- Offer optional account sign-in with a skippable first-launch and update prompt.
- Show the signed-in account in Help and provide browser account management and sign-out.
- Restore saved local account sessions and open the account center using a short-lived handoff.
- Explain where to enable experimental methods in the first-run welcome dialog.
- Allow users to review and send sanitized error reports, and choose whether to
  send reports automatically after an error. Previous native crashes require
  separate confirmation; queued reports respect account and consent choices.
- Record effective fusion settings, frame order and supported interface actions
  for troubleshooting; sanitized error reports retain these details.
- Add File → Export All Results to Folder for the output history.
- Add an off-by-default Advanced Settings opt-in for experimental desktop fusion
  and registration methods and image stitching. These features are under
  development and may have performance, quality or availability limitations;
  availability can also depend on installed dependencies.
- Use system-native dialogs for opening and saving files and selecting folders.
- Show source and resulting pixel dimensions as the loading scale changes.
- Show output pixel dimensions and aligned stack frame counts in result details.
- Arrange comparison parameters under each method name and place output actions
  at the lower right of the comparison window.
- Move OpenFocus fast registration search controls into Advanced Settings.
- Show source image dimensions, paths and available camera metadata on hover.
- Add aspect-preserving 2K, 4K and 8K presets for import and resizing,
  calculated from the available source dimensions.
- Add an optional copyright symbol before or after watermark text.
- Copy the saved image path to the clipboard after a successful Save As; copy
  existing paths without prompting to create files for unsaved outputs.
- Hide unnecessary trailing zeros in numeric controls while retaining their
  full precision for saved values and calculations.
- Add an optional Windows Explorer context-menu command to import selected
  images or folders as a stack, including large multi-selections.
- Default desktop render options off while preserving explicitly saved choices.
- Add **File → Open Image Frames…** to import selected images as one stack,
  with an editable folder address in the file picker.
- Add opt-in render profiling: **Advanced Settings → Diagnostics → Profile
  rendering performance** and CLI `--profile-performance [FILE]`. A report
  ranks where the time went, then lists every stage in execution order with
  inclusive and self time; major stages add process CPU time and how far they
  raised peak memory. It also records tile geometry with the reason a tile was
  resized, every thread count from the request to ONNX Runtime, neural session
  creation with miss reasons, resolution-cache activity by entry kind and the
  ten slowest tiles. All fusion methods and registration are covered. Reports
  are shown and saved as JSON from **Performance report**, embedded in CLI
  `--json`, returned by the control channel's `render.result`, and logged once
  as a compact `render.performance` event. Off by default; output is identical
  with profiling on or off.
- Add **Advanced Settings → Diagnostics → Detailed logging** and CLI
  `--log-level`. Detailed logging takes effect immediately, including in the
  isolated render process, and records resource plans, neural tile planning,
  tile geometry, the temporary directory chosen, memory around a render and
  the time of each tile. `OPENFOCUS_LOG_LEVEL` keeps working. The control
  channel gains `option.set` names `profile_performance` and `debug_logging`.
- Add `OPENFOCUS_ORT_OPERATOR_PROFILE` / `OPENFOCUS_ORT_PROFILE_DIR` for ONNX
  Runtime operator traces of CPU sessions.
- Add `tools/stackmff_cpu_benchmark.py`: reproducible StackMFF V3 CPU thread
  sweeps, session replay, overlap and tile-size comparisons with image
  differences, cache activity and profiling overhead, in subprocesses with
  isolated settings and scratch, with smoke and opt-in full modes. Each run
  preserves earlier checkpoints and retains recoverable measurements after
  interruption or worker failure; failures produce a nonzero exit status.
- Expose OpenFocus radius, smoothing and B feather in method-specific units, with
  R8/S4/F3 defaults and 3% shift/5% magnification alignment defaults.
  Saved projects, templates, recipes and preferences migrate earlier units;
  OpenFocus A smoothing remains inactive.
- Add keyboard-accessible zoom controls to the result view, synchronized with
  wheel zoom and available in all twelve interface languages.
- Warn before a full render when temporary storage looks low. The dialog shows
  the directory, the available space after OpenFocus's safety reserve and the
  estimated need, and offers **Choose another directory** (validated and
  re-checked, kept for future renders or used for this render only). It offers
  **Continue anyway** only when the render can still run. Previews, ROI and
  Compare-all renders do not ask. The control channel returns the assessment as
  `confirm_required` or the new `insufficient_storage` error with
  `details.storage`, and includes it in successful `render.start` replies. A new
  `storage_directory` option sets the directory. The CLI warns per batch folder
  on stderr (except for grouped fusion), and `--temp-dir DIR` applies only to
  the current invocation. Automatic volume selection and backend-dependent
  storage needs are advisory when the actual required space cannot be
  established in advance; macOS volume discovery runs in the background.
- Add a panorama workspace with native-coordinate control-point editing,
  connected-pair quality reports, per-source paint/import masks and preview
  overlays for seams, image numbers and excluded pixels.
- Plan stitching once for tiled full-resolution rendering, content seams,
  feathering, hard selection and multiband pyramids; reuse the captured plan
  between preview and export while its source and settings remain unchanged.
- Add exposure/color compensation, local gain fields, linear-light blending,
  explicit ICC policies and sanitized source EXIF for TIFF/PNG mosaics.
- Add rectilinear, cylindrical and equirectangular camera projections, lens
  and vignetting parameters, bracket exposure fusion and Debevec/Reinhard HDR.
- Add an opt-in remote mosaic engineering gate with real uncompressed TIFF
  decoding, native bit-depth and alpha checks, streamed export readback and
  measured process memory. Alpha-sidecar reconstruction is reported explicitly
  and does not claim transparent TIFF import support.
- Add an output-list **Share** submenu. Copy the current result at full
  resolution as a real JPEG plus a decoded bitmap, copy the last saved file
  paths for one or many selected results, and reveal a result in Explorer,
  Finder or the desktop file manager. Copying paths requires existing saved
  files; revealing an unsaved or outdated result creates a temporary PNG with
  current annotations. The private-link entry stays disabled until hosted
  sharing exists. Clipboard ownership is verified after writing, so a locked
  clipboard reports an error instead of a false success. Menu and feedback
  strings are translated in all twelve language packs.
- Add a visible tiled text watermark under Tools → Watermark for source
  frames, registered frames and fusion results. Source, registered and output
  scopes keep independent text/style; editing one never rewrites the others.
  Text, font, relative size, opacity, ink colour, angle and density are
  editable with a live preview of the real target; Apply commits one undoable
  edit and Cancel leaves the committed configuration untouched. A newly
  loaded stack does not inherit the previous stack's text, and the text is
  never written to global preferences.
- Burn the frozen watermark into every GUI export path: single save/Save As,
  output batch and drag-out, source/registered frame folders, multi-page
  TIFF, GIF, GUI batch output and aligned stacks, and representable Linear
  DNG. 8-bit and 16-bit depth, PNG alpha and pixels outside the anti-aliased
  mask are preserved; layered TIFF is blocked while a watermark is active,
  and results whose pixels already contain one cannot receive another.
- Persist watermark scope and style in projects and crash recovery; global
  preferences store style defaults without the watermark text. Per-output
  bindings survive reordering and renaming, and corrupt project fields are
  handled safely.
- Reject watermark text whose font produces no visible ink, and spill large
  watermark copies directly to admitted disk storage when RAM is unavailable.
- Keep result watermarks attached to their loaded stack through transforms
  and undo, isolate reloaded stacks and historical results, apply registered
  scope to the selected aligned result, and refresh recovery after removal,
  undo and redo.
- Include the frozen watermark in shared JPEG previews and preserve transparent
  source coverage before compositing the display background.

### Changed
- Offer newer beta desktop releases through website downloads, installation
  scripts and automatic updates while keeping PyPI releases stable.
- Support GitHub beta prereleases without publishing them as PyPI releases.
- Identify packaged beta builds in the application and diagnostics, and offer the matching stable release when it becomes available.
- Redesign the account dialog with inline agreement links and a
  low-key skip action. After sign-in under the updated terms, sanitized
  automatic error reports default on unless a previous choice is preserved;
  Advanced Settings can turn them off.
- Allow email sign-in to be confirmed on a phone while the desktop completes
  sign-in automatically, when the account service supports cross-device login.
- Reduce the tile overlap of StackMFF V1/V3 tiled fusion in proportion when the
  tile is made smaller to fit memory, instead of keeping the overlap requested
  for the larger tile, but never below 128 pixels. A default 1024-pixel tile halved to
  512 computes about half as many tiles; its blend bands are narrower, so
  pixels can differ slightly from earlier versions.
- Stop writing one-use tile regions of neural tiled fusion to the temporary
  frame cache. Renders use less temporary disk space; output pixels are unchanged.
- Recommend OpenFocus B as the default desktop fusion method. ECC remains the
  default registration method even with experimental features enabled; OpenFocus
  registration requires an explicit choice and the experimental opt-in. Saved
  explicit choices are preserved subject to that setting.
- Keep exposure matching off by default in the desktop interface. When enabled,
  OpenFocus A/B/C match the first processed frame and other methods match the
  last. Saved per-method choices remain in effect; CLI defaults are unchanged.
- Keep optional base correction off by default; when enabled, OpenFocus A/B/C
  use the first processed frame and other methods use the last. Reversing the
  stack changes processing order and the reference frame.
- Default Batch Image Converter to lossless PNG, restore the last explicitly
  selected output format, and show the actual result extension below the
  selector. Its individual-file conversion, including RAW-to-DNG, remains
  separate from fusion Batch output. RAW import now names the two intents
  **Standard color image** and **Camera-linear RAW (Linear DNG)** with a
  plain-language explanation in every language pack.
- Simplify the Retouch workspace and move explanatory text throughout the UI
  into control tooltips, keeping relevant risks and status visible. Result
  adjustments include highlights, shadows, saturation and color temperature,
  with a larger side-by-side preview and draggable before/after comparison.
- Align ROI selection with the next render: it uses the current registration
  method and parameters plus the current fusion method's exposure-matching
  reference; **No alignment** uses the original frames directly. Stack or
  setting changes discard the old ROI stack instead of reusing it.
- Open the Retouch workspace before decoding the source stack: thumbnails use
  existing source previews and the selected frame updates to its processed
  pixels, while only the selected frame resolves in the background and at most
  two resolved frames stay cached. Whole-stack reads remain on demand, for
  example Auto background, checkpoint save/load and the sharpness reference.
- Import camera RAW and ordinary image folders through the same entry; a RAW-only
  stack can still use camera-linear import and Linear DNG export.
- Prepare source frames with bounded parallel decoding and publish thumbnails
  incrementally, while respecting the configured thread and memory budgets.
- Decode Bayer camera RAW at half size when the loading scale is 50% or less,
  as camera-linear import already does. Loading and rendering such stacks is
  faster; pixels can differ slightly from a full-size decode followed by
  downsampling, and frame dimensions are unchanged.
- Reorder decoded camera RAW samples into the working channel order with a
  faster native copy. Decoded pixels are unchanged.
- Move frame-review messages to the bottom status bar, leaving more room for
  the source list while preserving temporary render and update messages.
- Apply explicit descending frame order before OpenFocus registration, and
  include that order in alignment reuse and cache identities.
- Seed each OpenFocus registration search from the previous absolute transform
  so long stacks can accumulate magnification beyond a single search window.
- Compute OpenFocus A's Burt-pyramid response in the integer code domain and
  use quantized eight-bit output. A smoothing is inert; sixteen-bit selected
  codes remain unchanged.
- Show the localized OpenFocus smoothing hints in the registered parameter panels
  and update all twelve language packs and manuals for A and C's actual behavior.
- Reuse A's exact Q4 hard-selection response for normalized float and resized
  sources, removing full-size double-precision response and expansion buffers.
- Compute OpenFocus C using a streaming multilevel focus-weighted pyramid.
  Its exported depth map remains an independent estimate.
- Store independent frame snapshots in a shared, bounded RAM pool before
  spilling to admitted temporary mappings. OpenFocus producers retain at most
  two in-flight frames and use the same resource planner and memory ceiling.
- Resolve only sources contributing to OpenFocus B's final depth bands in its
  second pass, while retaining source identity and processor validation.
- Process native OpenFocus depth, selection and reconstruction in bounded row
  bands, borrowing native source pixels instead of full RGB code-plane copies.
- Reuse each source's exposure gain and immutable gray-resampling axes across
  passes. Write winner depth codes during selection, avoiding a separate
  full-image conversion while preserving the code domain.
- Share one admitted OpenFocus executor across row passes, keeping frame, row
  and explicit-tile parallelism within one budget and joining on cancellation.
- Automatically stream large TIFF, PNG and baseline JPEG exports in bounded
  bands, including multipage and physical-depth TIFF. Preserve native 16-bit
  samples and supported EXIF/GPS/ICC metadata without duplicating the full output.
- Preserve advanced JPEG parameters with explicit whole-codec memory admission,
  choose classic TIFF for known small page layouts, and retain uncompressed
  desktop multipage exports and the public helper's historical LZW default.
- A two-finger touchpad scroll pans the image instead of zooming it (Ctrl still
  zooms); mouse wheels keep zooming. Touchpads are recognised by device type or
  scroll phase, including X11, where only angle deltas are reliable.
- Image save dialogs preselect the format chosen last time, including the
  choice between Layered TIFF and TIFF. A name typed without an extension gets
  the selected format's extension before the replace-file confirmation.
- Hash each registration source once per render when the transform is applied
  to the same decoded pixels kept in the temporary frame cache. In-memory
  arrays, sources decoded again and saved alignment plans are still verified by
  content. Output pixels are unchanged.

### Fixed
- Keep Windows release runtimes separate from older bundled libraries during
  upgrades, and remove obsolete application runtimes when using the installer.
- Allow existing desktop releases to receive beta updates through version-pinned
  compatibility aliases, and keep installed beta builds from repeatedly
  offering the same update.
- Show the same complete environment report in feedback and Environment Info, and let signed-in users open their account center from feedback.
- Enable exposure matching by default for every fusion method in the desktop
  interface and batch processing; saved per-method choices remain in effect.
- Restore saved account sessions locally without opening an unrequested browser tab at startup.
- Provide enough native thread stack for flat-field previews on macOS.
- Keep the default Unix control socket usable when the temporary directory path is long.
- Decode 16-bit planar LZW TIFF pages without corrupting their pixel values.
- Include all supported interface languages in frozen desktop builds.
- Preserve a label's saved font when its editor opens on a system that lacks it.
- Allow single-instance startup when the temporary directory has a long path.
- Preserve existing Unix control endpoints when a second server uses the same name.
- Report oversized TIFF EXIF snapshots as load errors instead of silently
  treating the metadata as absent.
- Identify the rejected sidecar option in batch CLI validation errors.
- Restore the caller's OpenCV thread count after direct OpenFocus execution,
  including cancellation and a failed planning import.
- Protect historical source files when exporting layered TIFFs, depth products
  and meshes, even after loading a different stack.
- Keep batch conversion progress and cancellation accurate, validate TIFF
  layouts before decoding and preserve per-page metadata during conversion.
- Keep scale-bar previews bounded while retaining native image geometry, and
  preserve label settings when the editor is accepted without changes.
- Release failed accelerator sessions before CPU fallback, and keep cancelled
  preview, comparison and depth workers alive until their work has stopped.
- Restore project registration defaults and preserve source identity through
  stack edits, cached alignment and output history.
- Validate per-folder CLI configuration before processing, and retain
  responsive navigation and language links when website scripts are unavailable.
- Dispose closed windows before Qt application teardown during normal exit.
- Avoid reverse DNS while binding account sign-in callbacks to loopback.
- Let each window close independently of account tasks owned by other windows.
- Remember JPEG as the last image format when a JPEG alias is typed, and save
  to the selected filename without changing its extension or letter case.
- Keep the GPU acceleration preference available when a verified provider's
  memory is unreadable, allowing later AI jobs to retry while reporting CPU.
- Identify account and diagnostic report requests as OpenFocus so supported
  services can distinguish them from generic automated traffic.
- Cancel and finish account background work before quitting, including when the
  first-run account prompt is open.
- Deliver account operation results before releasing their background workers.
- Avoid accessing a deleted main window when Qt delivers late shutdown events.
- Prevent an in-flight usage report from signalling Qt after shutdown.
- Connect dynamically created controls when interacted with to avoid Qt
  teardown crashes while retaining action logging.
- Refresh the source sharpness curve after lazy frame previews finish loading.
- Make file and folder pickers opened through the control channel addressable,
  while retaining native pickers for ordinary desktop interactions.
- Isolate sharing tests from the desktop clipboard and report unexpected
  clipboard failures without blocking on a modal dialog.
- Hide redundant button and option tooltips when their full labels are visible;
  keep explanatory hints and the full text of elided labels.
- Shorten isolated Unix instance socket names when the temporary path is long.
- Safely ignore unhandled application events when their target has already closed.
- Give automatic-background, image-loading, preview, pixel-processing and export
  workers sufficient native thread stack on macOS.
- Keep new projects clean at startup and restore a saved alignment choice.
- Keep loading-scale resolution details readable when source metadata arrives.
- Show the installed version when a manual update check finds no update.
- Open retouch promptly by loading only the selected source frame in the
  background; load remaining sources when whole-stack operations need them.
- Keep mouse-wheel scrolling from changing dropdown and numeric control values.
- Keep desktop OpenFocus A/B/C in the whole-image domain when global tile
  settings change; prepare large aligned B sources on disk before fusion.
- Reuse eligible prepared StackMFF frames for repeated renders, releasing their
  temporary snapshots when source geometry or selection changes.
- Coalesce rapid source-preview requests so an obsolete thumbnail does not
  restart or delay the current frame's sharper viewport.
- Browse align-only results using cached registered previews and refine the
  selected frame asynchronously, without blocking on full-resolution decoding.
- Reclaim source-frame caches and let concurrent decodes finish before
  rejecting a render under temporary memory pressure; preserve cancellation and
  the existing limit for genuinely insufficient memory.
- Decode downsampled Bayer RAW images at half size before the final resize,
  with memory admission before sensor unpacking. Camera-linear metadata and
  requested output dimensions are retained.
- Exclude embedded reduced-resolution TIFF pages from image stacks and use
  suitable embedded previews for their original pages, preserving full-size
  decoding and genuine multi-page stacks.
- Prepare deferred StackMFF source frames once for tiled fusion instead of
  decoding and processing every frame for every tile; show persistent frame
  preparation and tile progress during rendering.
- Restore DTCWT fusion and depth maps with NumPy 2 in source environments;
  document the separate installation needed for Python 3.13 and newer.
- Reuse the two compiled StackMFF inference scales when GPU memory permits,
  avoiding repeated accelerator graph compilation for each tile. Release cached
  sessions and retry GPU memory admission before falling back to CPU.
- Draw bounded source previews in their original image coordinates in the wipe
  comparison, keeping them aligned with full-resolution fusion results.
- Correct the experimental soft-blend benchmark to use response power weights,
  including equal weights for zero-response pixels.
- Allow other Advanced Settings to be saved while the saved temporary folder
  is unavailable, and report a full selected disk without claiming a fallback.
- Preserve focus selection in OpenFocus C for small or narrow images.
- Finalize partial CLI performance reports when a render is interrupted, and
  release evicted neural sessions before constructing their replacements.
- Keep rotation and magnification alignment active when maximum shift is zero,
  while fixing the image center and invalidating older alignment caches.
- Use the fusion registration order for descending OpenFocus comparisons;
  mixed methods share that coordinate system and refresh when it changes.
- Allow adopting complete comparison results after registration crops the stack.
- Match reversed OpenFocus B/C depth maps to the same registration direction
  and source-frame geometry used by fusion.
- Reduce block-shaped focus boundaries in OpenFocus A by bilinearly expanding
  each pyramid response before selecting source pixels.
- Choose an available local temporary volume for source previews when the system
  temp volume lacks space, while respecting explicitly configured directories.
  Release automatically created preview directories when their last frame closes.
- Keep the selected source preview responsive while a background thumbnail
  batch waits for a render; selected previews still observe the memory budget.
- Lock render settings until a render or comparison completes. A quick-preview
  draft clears the output selection and cannot be saved as a finished result;
  manually selected history entries can still be exported.
- Mark project processing settings as unsaved when changed, including resets,
  while project restoration keeps the saved state clean.
- Attach each result and aligned frame to its own source EXIF snapshot, so
  saving a historical result after loading another stack keeps the original
  metadata. Oversized JPEG metadata and excessive source EXIF now report
  specific errors.
- Reuse compiled fusion kernels between isolated render processes when a
  writable cache is available. Concurrent cache access is serialized without
  blocking renders; unavailable or damaged caches fall back to compilation.
- Reuse decoded and processed source frames within a render when its selected
  temporary volume has sufficient space; otherwise retain the normal bounded
  decoding path.
- Use consistent half-resolution depth for OpenFocus B fusion, depth export
  and tiled rendering, preserving high-frequency details. Correct B/C color
  conversion before focus evaluation for 8-bit and 16-bit sources.
- Crop fast OpenFocus alignment to the common geometrically valid area in
  normal and grouped renders, including cached and deferred plans, so warp
  borders do not contaminate fusion while real dark pixels remain valid.
- Serve cached deferred OpenFocus plans without decoding aligned full frames;
  a miss estimates once on the render worker and publishes the plan after
  fusion. A cache-write failure is logged and never fails a completed render.
- Keep the render status in its actual stage and use a generic finalization
  label after fusion, including while the alignment cache is written.
- Read camera-linear RAW dimensions before parallel calibration so admission
  covers the real per-worker cost: 64 MiB plus four times the largest sensor
  frame, with at most four workers. Reading `rgb_xyz_matrix` and
  `camera_whitebalance` still unpacks every sensor, while display previews no
  longer repeat that calibration read (first-frame preview 7.7 s → 0.27 s on the
  test machine). Ordered workers preserve calibration checks, progress and
  cancellation.
- Allow the cross-platform test suite more time on slower hosted runners while
  retaining the per-test timeout.
- Preview watermarks on transparent outputs using the original alpha before
  compositing the display background, matching the saved PNG.
- Reject legacy Auto Background checkpoint replay when its recorded stacked
  image is unavailable or has a different shape; leave the current edits intact.
- Stabilize the experimental A soft blend per pixel and repair its prototype
  tool's response call.
- Recognize reopened strided mappings during source materialization, fusion
  return and ROI provenance capture, avoiding duplicate stacks and untracked
  heap crops while preserving mapped-file ownership.
- Resolve A/B registered-frame watermarks, baked annotations and linear-RAW
  development from the displayed history record instead of the selected row.
- Fit mosaic previews to the visible output geometry, restore placement framing
  after edits, protect imported mask files from export overwrite, and report
  invalid camera/control-point settings with actionable translated errors.
- Clarify all twelve manuals: alpha masks require PNG; TIFF masks are grayscale
  or BGR without alpha, and panorama placement uses camera orientation/FOV
  instead of the planar X/Y/scale/rotation controls.
- Keep HDR bracket planning samples and merged coverage in temporary mappings,
  reuse bracket scratch for retained samples, and release borrowed pages between
  groups so preview plans do not accumulate unadmitted resident canvases.
- Report the completed seam-planning stage and remove unused pair-transform
  fields from automatic control-point detection.
- Isolate desktop renders in a spawned process so a native fault or killed
  render preserves the open project and reports the worker's exit reason.
  Preserve lazy source/alignment descriptors and the shared frame-memory cap;
  acknowledge mapped results before transferring their file ownership and
  remove unaccepted scratch after a failed or cancelled render.
- Give macOS fusion, comparison, depth-map and batch threads enough native
  stack for cold LLVM compilation, preventing a crash at the stack guard page.
- Explicitly disable OpenCV parallel regions inside native fusion jobs and
  preserve an existing serial setting when restoring macOS GCD thread state.
- Compute OpenFocus C's depth chain with fixed half-scale gray FMA resampling,
  vote-based confidence, square-root guide, horizontal-first Q12 smoothing,
  and truncating feather correction before expanding depth to the canvas. Preserve
  float32 coordinate order when expanding to odd canvas dimensions.
- Preserve normalized float32 exposure and nearest-code rounding for native
  sixteen-bit OpenFocus sources, with admitted row-band quantization scratch.
- Include a bounded RGB display preview when converting camera RAW to DNG and
  a safe embedded preview is available, preserving sensor samples and calibration.
  Recover missing RAW/DNG previews for the first or selected source in admitted
  background work; other sources retain lazy sensor decoding.
- Let Batch Image Converter create a typed output directory and avoid rejecting
  RAW-to-JPEG work based on an inflated working-memory estimate or duplicate
  reservations. Resource errors are shown in the selected language.
- Restore source-list thumbnails that were decoded just before a preview request
  was cancelled. Show complete option indicators and numeric values in themed
  Retouch controls and other spin boxes.
- Select a writable local temporary volume for large jobs when the default
  lacks space, using known stack and staging estimates. User-selected paths
  remain binding; unavailable paths and insufficient space produce actionable
  errors. Workers share the job's selection and release temporary files when
  their final views are freed.
- Avoid a frame-allocation deadlock when memory probing collects an older RAM
  snapshot. Preserve direct file writing for snapshots that exceed the shared
  RAM budget, and retain reservations until their final array views are freed.
- Restore the caller's OpenCV thread count after cold direct OpenFocus calls,
  and join all workers and late initializers before restoring native pool limits.
- Keep ROI previews off the GUI thread after deferred alignment, bound rapid
  frame changes to the latest request, and preserve ROI edits while previews
  load. Match eager registration for singleton channels and opaque-alpha folders.
- Preserve the converter's cancellation exception and remove reserved and
  temporary outputs when cancellation occurs inside the shared image writer.
- Drop opaque alpha through lazy tile crops before native color conversion,
  preserving bounded memory and BGR-equivalent tiled output.
- Apply each OpenFocus alignment estimate directly in the anchor coordinate
  system, preventing motion from being counted twice from the third frame.
  Invalidate alignment plans and cached results produced by the former chain.
- Keep the initial OpenFocus translation-only grid at one-pixel spacing or
  finer, preventing broad search ranges from skipping the true alignment.
- Resize normalized OpenFocus samples before native code quantization, preserving
  area interpolation for registered extensions and resized float sources.
- Preserve native grayscale directory registration while keeping its decoded
  source cache independent from BGR display consumers.
- Resolve deferred alignment previews off the GUI thread and keep cached
  alignment results usable after later edits to the active source stack.
- Restore local scratch-volume selection before deferred registration, fusion
  and retained-frame resolution, without reserving disk for RAM-only work.
  Explicit temporary-directory choices remain binding.
- Evict old source-cache owners before the next full decode, avoiding a full
  old cache overlapping the incoming image while preserving live consumer views.
- Reduce OpenFocus A background noise by blending similarly focused frames
  where response is weak; retain clear low-contrast detail, first-frame ties and
  16-bit precision. Large blend accumulators use bounded mapped row windows.
- Resolve macOS temporary subdirectories to their actual disk device before
  checking whether the volume is internal and fixed.
- Quantize fusion results in bounded sample chunks instead of allocating
  whole-image float copies, preserving 8/16-bit rounding and strided inputs.
- Show CPU in the status bar and the About dialog when a verified GPU provider
  cannot report its free memory, because AI jobs then run on the CPU. The
  GPU Acceleration action follows the same rule, and a failing memory probe no
  longer fails the job.


### Added
- Add Auto background to Retouch: replace the stacked background with one real
  frame while the subject stays as stacked. Automatic (the default) picks the
  blurriest background unless the stack recorded much of it in focus, then the
  far-focus frame; Soft and Sharp choose directly. Edge halos are cleaned by
  default, never beyond what the frames recorded; turn that off to keep the
  stack's own edges. An option keeps soft parts attached to the subject, such
  as knobs just past the depth of field. A missing-data map shows, and can save,
  where no frame saw the scene cleanly. Scenes that are nearly all subject are
  left as stacked.
- Put Retouch in the output header and Review frames immediately left of Select
  all in the source header. Add grouped, scrollable shortcut help to Retouch.
- Add Settings → Restore default settings with a second confirmation. Cancel
  changes nothing; restoring retains loaded sources, outputs and user data.
- Add Auto background to the command line: `--auto-background [auto|soft|sharp]`
  replaces the background after fusion with the Retouch defaults, so a stack
  can be finished unattended. `--background-mode faithful` keeps the stack's
  edges, `--keep-soft-parts` keeps soft parts attached to the subject, and
  `--save-stacked` / `--missing-data-map` also write the stacked result and the
  missing-data map. Batch runs and recipes accept the same options; it is
  unavailable with grouped fusion and `--native-raw`.

### Changed
- Local development and CI use the same test dependency file, including the
  timeout plugin and the Python 3.10 TOML parser used by packaging checks.
- Algorithms declare source resize interpolation once; tiled preparation and
  base correction consume the descriptor instead of branching on method names.
- CI also installs the built wheel without Qt or PyTorch and exercises real
  16-bit CLI fusion and recipe replay, including non-ASCII paths.
- Rendering queued during loading shows a waiting-for-loading state, followed
  by resource wait, preparation, alignment, fusion and finishing as applicable.
  Cancelling removes the deferred start, including after its timer was queued.
- The status bar reads "RAM used" so it is clear which number is in use.
- Reword the retouch brush-size hint.
- OpenFocus A/B/C use whole-image processing at the default tile threshold.
  Explicit non-default thresholds still select the external tile path; internal
  row/frame streaming retains global depth and reconstruction semantics.
- OpenFocus A selects original pixels by local high-frequency energy. The
  kernel controls high-pass scale and smoothing controls energy spread;
  mapped row processing and bounded frame concurrency preserve source-order
  selection and 16-bit precision.
- Stream TIFF conversion in bounded strips without an encoded full-image copy,
  preserving integer depth and supported EXIF/GPS/ICC metadata. Admit camera
  TIFFs by their actual classic-header capacity near the 4-GiB boundary.
- Bound exposure statistics, normalization and gain scratch by rows, including
  deferred uint16 tiles and mixed-depth neural inputs; release strips before
  allocating the next and check cancellation between them.
- Save Auto background sessions, including successful analyses without pixel
  changes, as lossless v2 `.ofretouch` ZIP snapshots with JSON metadata and NumPy
  payloads. GUI and CLI restore exact working pixels, reachable undo/redo tiles
  and diagnostics without rerunning the background algorithm, while still
  verifying the original base and ordered processed sources. Ordinary edits can
  retain JSON v1; legacy background JSON v1 checkpoints remain replayable.
- Render All Methods skips a method that cannot run (for example, when the
  memory check refuses it), renders the rest and lists the skipped methods
  at the end. Cancelling still stops the whole run.
- Show a subtle, translated drop invitation in an empty mosaic input list, and
  use compact aligned-stack folder icons with an asynchronously loaded real frame.
- Keep selected original pixels on a worker for native magnifier and viewport
  regions. Large sources start at native 100%, the view reaches 800%, and
  bounded region delivery preserves original coordinates, annotations and alpha.
- Retain language-neutral update notes and select all twelve translations at
  display time, including offline cache reads and an already-open notes dialog.
- Distinguish verified accelerator capability from actual model execution.
  Preserve usable integrated GPUs, explicit CPU preference and provider fallback.
  Hardware names alone no longer imply that inference can use an accelerator.
- Run independent OpenFocus A responses and B/C activity passes in a bounded,
  RAM-admitted frame window with source-order reduction. Preserve global depth,
  reconstruction and first-frame ties; keep tile and frame pools separate.
  Extend mapped/strip preparation and explicit working-set estimates across
  classical backends without changing fusion pixels.
  Compile B/C's Q12 recurrence as a GIL-free CPU kernel so independent frame
  work can overlap without Python row-loop contention. Preserve uint32 wrap,
  rounding and cooperative cancellation; include the compiler in all installs.
- Image save dialogs start in the folder where you last saved an image.
- A full render releases the region (ROI) preview's aligned frames, a second
  full-resolution copy of the stack that was kept after ROI mode ended, and the
  ROI preview no longer holds on to a replaced stack's frames. An ROI output's
  provenance keeps its own crops instead of views that pinned the full frames:
  in-memory crops are copied and mapped crops are stored as their own temporary
  mapping. Opening ROI mode again re-aligns.
- The command line orders a folder's frames near to far by their EXIF focus
  steps when every frame has them (`--frame-order auto`, the default; `name`
  keeps filename order). OM SYSTEM focus bracketing takes its first shot at
  mid-depth, so filename order put a mid-depth frame first. The selected dust
  map and defect mask are not frames, so they never hide the other frames'
  focus steps, and recipes captured before this option keep their recorded
  filename order.
- Auto background on an output that was already retouched analyses the
  stacked result it came from and lays the new background onto the retouched
  image: brushing on the subject is kept, and an earlier replacement is not
  analysed again, so running it twice no longer builds up halos. Retouch says
  so when it opens on such an output.

### Fixed
- Ignore delayed startup dialogs, restores, file opens and backend probes once
  shutdown begins, so an overdue first-run guide cannot reopen after closing.
- Reject leading-slash absolute paths in portable recipes on Windows Python
  3.13 and later, using the same check for inputs, outputs and mask paths.
- Preserve the loupe's selected zoom across release/reopen and retain useful
  image content while a new native region is pending.
- Frame-number, thumbnail and slider navigation in Retouch no longer creates a
  stray top-level window. Auto-background option indicators align with the first
  text line, and clearing sources removes stale frame-review status.
  Source-header buttons retain their full preferred caption width after a
  temporary squeeze, so an idle action does not collapse to a lone ellipsis.
- Correct microscope mosaic scale and rotation with similarity geometry and
  original-resolution refinement instead of blending misregistered detail.
- Use the reference canvas for mapped OpenFocus affine destinations when source
  sizes differ, preventing successful alignment from returning black pixels.
- Keep C's ROI planning consistent with its actual pyramid reconstruction depth.
- Move macOS packaging to the current hosted runner after the macOS 14
  configuration became unavailable; branch builds remain preview artifacts.
- Checkpoint and recipe saves cannot replace their original images or correction
  references; recipe execution protects the recipe itself. Reject output paths
  that require the same name to be both a file and a directory before processing.
- Unchanged brush strokes retain redo edits. Repeated background replacement
  analyzes the original session base while preserving current edits and exact
  untouched floating-point pixels. Loading a checkpoint releases its redundant
  base buffer, and DCT-trimmed retouch sources own their cropped storage.
- Correct base-frame brightness after resizing and grayscale/BGRA promotion.
  Homography accepts both normalized and 0-255 floating-point inputs without
  changing integer preprocessing; ECC accepts grayscale and singleton channels.
- Detect source files replaced during decoding and reject late-cancelled
  materialization. Failed or cancelled video imports preserve the previous stack
  and metadata; thin-image previews keep their one-pixel short edge.
- Batch exports retain each stack's EXIF and physical calibration. Grouped
  outputs draw a scale bar only when their contributing calibrations agree.
- Source changes discard stale preview drafts and invalidate ROI work safely.
  Clearing sources releases idle loaders and removes obsolete recovery data;
  saved projects become dirty when source membership changes. Aligned history
  remains navigable after replacing the active stack.
- Recipes retain native RAW mode and batch format, and reject transient report
  flags during capture. Fractional control indices cannot mutate another output.
- macOS update retries discard an interrupted temporary bundle before copying,
  preventing obsolete files from surviving into the next installed build.
- Oversized numeric parameters and extension metadata now produce regular
  validation errors instead of an uncaught numeric-conversion overflow.
- Message-box buttons such as "Discard changes" are no longer cut off.
- Replaying a checkpoint from a grayscale standalone retouch session keeps
  the grayscale layout, so its fingerprints match.
- Keep successful background diagnostics even when the image is unchanged,
  without adding a fake edit. Undo, redo and Restore all track the appropriate
  diagnostics; unreachable maps are discarded and retained maps share the
  history byte limit. Check peak analysis memory before allocating its buffers.
- Stream and validate checkpoint payloads within geometry and memory limits.
  Saving checks exact image, reachable undo/redo and diagnostic equality before
  atomic replacement; failed validation, cancellation or insufficient memory
  preserve current edits and any existing checkpoint.
- When PYTHONFAULTHANDLER or -X faulthandler is set, the GUI and CLI send
  native crash dumps to the session crash file instead of stderr.
- Read bounded JPEG/RAW display previews without unpacking the sensor. Try other
  embedded JPEG or bitmap candidates after a corrupt or inadmissible preview;
  preserve cancellation and keep unavailable display pixels out of processing.
- Admit each original-region request and serialize region/thumbnail work with
  processing. Closing waits cooperatively for source and thumbnail workers while
  the GUI event loop remains responsive.
- Report OpenFocus alignment estimation and output progress, bound Gaussian/gain
  scratch, and avoid interpolating candidates with insufficient overlap without
  changing alignment decisions or exposure arithmetic.
- Bound per-tile BGRA conversion storage with disk mappings and stage complete
  resized inputs before constructing a target-size tile grid. Requested resize
  geometry, source preparation order and neural exposure handling are preserved.
- Auto background no longer mistakes a dark background for a microscope's
  field stop. Ignoring it filled the area beside the subject from lit ground
  and the subject itself: a pale or orange smear, a lumpy outline, rings
  around small specks and a dark band along the edge.
- Auto background works at any image size. Its distances (blur sizes, the
  zone rebuilt beside the subject, glow measurement, margins) were fixed pixel
  counts tuned on 20 MP images, so a stack loaded at reduced size got a large
  pale halo and rings, and larger sensors got zones too narrow. They now scale
  with the image's long side; 20 MP results are unchanged.
- Auto background no longer stops with an OpenCV error on a long stack from a
  large sensor. The per-pixel frame index is 16-bit above 256 frames and
  OpenCV filters that only with a 3x3 or 5x5 window, while the tuned window is
  wider on large sensors; the wider window is now applied band by band with
  the same edge replication and a bounded scratch buffer, and is never
  clamped, so the smoothing extent is unchanged.
- The command line refuses a run whose outputs would overwrite each other
  before it writes anything. The result, `--depth-map`, `--save-stacked`,
  `--missing-data-map` (the map and one mask per class), `--json` and
  `--alignment-report` are checked against one another in a single run, and
  across every batch folder (including per-folder configs) in a batch run; a
  different name for the same file is caught too. An output may also no
  longer replace an input the run reads -- a frame, the dust or defect
  reference, or the config -- in a single run and in every batch folder, so a
  result, sidecar, class mask or JSON summary is never lost to a colliding
  path. Batch folders are listed with each folder's own config and filters
  and nothing is created before either check passes.

## [1.76.0] - 2026-11-06

### Added
- Add a scannable, clickable PayPal support QR code to the English and Chinese READMEs.
- Allow selecting a temporary data directory for new frames and processing scratch.
- Add default-on usage statistics with pseudonymous per-installation daily reporting
  in Settings → Advanced Settings; preserve explicit opt-outs and apply/cancel drafts
  without onboarding choices or consent popups. Reports contain only random ID,
  app version and OS. Update all 12 UI languages and local/website privacy guidance.
- Bound feedback archives to recent log tails and include a readable diagnostic
  index for tracing stages, failures and cancellation through operation IDs.
- Add Tools → Batch Image Converter with active-sample Bayer/X-Trans CFA DNG,
  explicit camera-linear LinearRaw for non-CFA sensors, unchanged DNG copying,
  budgeted parallel jobs, fixed background thumbnails, multi-select Delete,
  numbered TIFF pages, atomic collision-safe names and cooperative cancellation.
- Add a separate microscope mosaic workspace with feature-based alignment,
  manual pixel coordinates, overlap preview and 8/16-bit TIFF/PNG export.
  Large TIFF mosaics use disk-backed tiled composition and streamed writing.
- Accept local image/folder drops in the converter and experimental mosaic
  list/canvas, with natural order, duplicate handling and visible import counts.
- Add applied mosaic grid placement for row/column capture, zigzag direction,
  start corner and overlap; preserve manual positions until Apply is chosen.

### Changed
- Label the microscope stitching workspace as experimental and unfinished.
- Keep Delete/Backspace scoped to converter, batch and mosaic queues; validate
  converter readiness before enabling Convert and retain busy state until finish.
- Preserve mosaic preview opacity through imports/layout changes, synchronize
  canvas/list selection and keep import error messages tied to their operation.
- Use a shared portable picker for every open/save/folder flow, with an editable
  address bar and Ctrl+L (also Cmd+L on macOS). Pasted quoted paths, environment
  variables and Unicode names navigate on Enter without accepting or overwriting;
  invalid addresses remain available for correction.
- Open still-image stacks as source manifests with original dimensions, page identity,
  orientation and bounded previews. The first frame is available before the remaining
  list thumbnails; full pixels decode only when a worker needs them. Preview and
  original-pixel caches have separate byte limits, and large previews live on disk.
- Preserve lazy source transforms, append/reset baselines, project reopening and
  legacy pathless result data. Export and retouch resolve original-size pixels on
  workers; full render and registration intermediates use disk-backed frames.
- Bound classical 16-bit preparation, guided exposure matching, ECC grayscale,
  depth and output scratch; stream GIF and multipage TIFF exports frame by frame.
- Sample directly mappable TIFF previews without decoding their full pages. Admit
  other preview decoders before pixel allocation and show an unavailable-preview
  canvas when a native decode would exceed the bounded preview budget; rendering
  and export continue to use original pixels.
- Keep native RAW CLI inputs and quick renders in their correct pixel domain:
  camera-linear previews come from real linear samples, while unavailable-preview
  canvases are display-only. Share bounded fusion preparation across CLI and GUI.
- Preserve the bundled OpenCV path for small LZW TIFF previews without adding an
  imagecodecs dependency; apply TIFF Orientation once. Include original-size DCT
  coefficients when admitting progressive JPEG previews.
- Generate missing comparison previews asynchronously with frame identity checks,
  and restore project reset baselines with matching pixel scale and calibration.
- Record one local shape/dtype/SHA-256 fingerprint for the final quantized fusion
  pixels from ordinary and comparison renders without copying the full image;
  alignment-only stacks are not traversed for result fingerprints.
- Preserve complete Pillow GIF palette/header blocks during streamed export,
  including repeated frames, timing and atomic cancellation behavior.
- Use one stack-wide bit-depth promotion rule for B/C depth estimation in both
  displayed depth maps and tiled fusion, retaining streamed disk-backed processing.
- Validate every alpha-bearing TIFF page before publishing its container and keep
  rejected or cancelled imports from replacing the existing workspace. TIFF alpha
  that cannot be checked within the safe decoder budget is rejected explicitly.
- Apply tiled Guided Filter exposure matching per tile after whole-stack gain
  estimation, avoiding an additional full-size matched copy of the stack.
- Reduce GFG-FGF working memory by converting frames per pass instead of
  retaining a second float32 color stack; this can increase conversion time.
- Resize the source and output magnifiers with Ctrl+wheel while holding the
  left mouse button; the wheel alone still changes magnification.
- Run StackMFF V1/V2/V3 using dynamic ONNX checkpoints and ONNX Runtime;
  production inference no longer bundles PyTorch. DirectML and CoreML are
  available where supported; CUDA and ROCm providers are recognized when a
  compatible runtime and readable GPU-memory budget are present. Hardware
  behavior across vendors still requires validation.
- Adapt neural spatial tile sizes to available resources while retaining the
  complete focal stack in each inference. V2 spatial tiling approximates
  whole-image inference. Source frames and alignment scratch can be disk-backed;
  available memory and temporary disk space still limit feasible stack sizes.
- Replace StackMFF V1 and V2 with retrained attention-backbone models. V1
  blends source luma using the released two-scale inference settings; V2 keeps
  sampled-layer depth output and preserves focus order. The retrained models have
  separate license terms documented in `docs/THIRD_PARTY_NOTICES.md`.
- Ship only the three ONNX inference checkpoints in desktop bundles; retain
  original PyTorch checkpoints and export tooling as development artifacts.

### Fixed
- Queue original-pixel magnifier decodes through the shared processing lease,
  preventing them from competing with an admitted render's memory budget while
  keeping queued requests cancellable.
- Keep the press-and-hold magnifier centred on the mouse at image edges,
  across zoom/pan, preview replacement and high-DPI displays. Sample original
  pixels through the same transform as the displayed frame; load lazy source
  pixels asynchronously and ignore stale frame completions.
- Separate detected GPU hardware, verified ONNX provider capability, and the
  device actually used by a neural job. Unknown current VRAM no longer erases
  a verified provider; each inference still falls back to CPU when its memory
  budget cannot be admitted. Include the DirectML adapter in session identity.
- Keep completed fusion device reports local to their fusion instance, and
  record method/checkpoint/provider, model and result hashes, shapes, resource
  plans and CPU fallback reasons in local diagnostics. Add a small real-model
  diagnostic and consumer regressions for independent V1/V3 models and caches.
- Write the required main-image NewSubFileType=0 and orientation tags for DNG,
  fixing strict DNG SDK readers rejecting otherwise LibRaw-readable LinearRaw.
- Admit progressive JPEG thumbnail scratch using original image dimensions,
  and make TIFF admission a single cancellable page-header traversal.
- Translate converter item progress and unavailable-preview messages in all
  twelve interface languages, with consistent progress placeholders.
- Check temporary disk space for mapped frames and known stack operations, and
  release rejected imports without replacing the current stack.
- Develop ordinary RAW inputs with the sRGB transfer curve and preserve the
  correct color profile for RAW conversions and individual TIFF pages.
- Continue activity reporting while the application stays open, retry
  unsuccessful requests, and identify the client so Cloudflare accepts reports.
- Stop future usage reports as soon as application shutdown is accepted.
- Prevent a Conda ICU DLL from shadowing Windows ICU in packaged builds, and
  verify layered TIFF through the current Save As workflow during release smoke tests.
- Admit each directory fusion input before decoding, including StackMFF's
  direct and tiled paths, so oversized frames are rejected safely.
- Preserve non-ASCII paths when classical methods read a source directory, and
  include all color channels in DTCWT's directory memory estimate.
- Keep the existing GPU hardware hint while an ONNX accelerator probe is running;
  report the verified result after the probe finishes and identify neural GPU
  acceleration accurately in feedback diagnostics.
- Preserve grayscale shape in OpenFocus directory alignment while retaining
  16-bit samples in both OpenFocus and ECC input paths.
- Check memory before decoding directory-based registration inputs and include
  retained ECC thumbnails when planning combined alignment.
- Preserve coverage at fractional mosaic edges and bound streamed TIFF strip
  buffers by output row size and a target strip size.
- Read TIFF-based RAW EXIF through a bounded metadata stream instead of copying
  the entire camera file into memory.
- Read PNG orientation and EXIF through bounded chunk seeks, including metadata
  after IDAT, without decoding image pixels during manifest or grouped preflight.
  Keep ICC inspection on the imported frame and RAW size admission header-only.
- Inspect sensor-mask orientation without decoding PNG pixels, and admit
  standalone retouch inputs before either native decoder allocates pixels.
- Pad the neural image grid before luma conversion so whole-frame and one-tile
  V2 inference share native conversion boundaries on every CPU backend.
- Accept TIFF-named DNG files in native RAW selection and append, while rejecting
  ordinary TIFF in camera-linear stacks.
- Develop camera-linear RAW pixels before exporting a depth-rendered TIFF, and
  use each aligned history entry's own calibration in the label preview.
- Preserve the original startup failure when the packaged desktop smoke check
  must terminate a process holding diagnostic files open.
- Align the website navigation download button and show Windows and macOS
  installers together on the homepage.
- Show Linear DNG in Save As with a clear RAW requirement, and place layered
  TIFF alongside ordinary TIFF in the same format list.

## [1.75.4] - 2026-11-05

### Added
- Add an optional camera-linear RAW workflow with developed previews and
  16-bit Linear DNG output for compatible RAW editors.
- Add a confirmed reset for restoring the imported stack and clearing its
  outputs and annotations without deleting files on disk.
- Recognize additional LibRaw camera formats including Leica RWL, Hasselblad
  FFF, Mamiya MEF and Kodak DCR.
- Add experimental ROCm and Intel XPU inference backends with separate Windows
  preview builds; NVIDIA, AMD and Intel GPU runs still require hardware validation.

### Fixed
- Isolate Windows Intel GPU detection so a failing driver cannot crash startup.
- Fall back to CPU if the isolated Intel GPU capability probe hangs, including
  PyTorch builds without XPU version metadata, and probe the app's environment.
- Keep GPU menus, control commands and feedback diagnostics responsive; disable
  acceleration when no backend is usable and keep probe results consistent.
- Let the environment window close while device detection is still running.
- Cancel delayed splitter setup when the window closes immediately.
- Reject release files at GitHub's size limit before upload.
- Use a newer Intel XPU runtime to avoid a packaged CPU inference exit crash.
- Avoid intermittent crashes after picking a source or batch folder while
  retaining typed and pasted directory navigation.
- Preserve physical µm/px calibration from native Linear DNG microscopy
  metadata when every frame agrees, and carry it through DNG export/re-import.
- Allow a single large operation to use available RAM above a capped desktop
  reserve, while retaining conservative GPU workspace estimates.
- Prevent concurrent stack loading and rendering from overcommitting memory;
  a load waiting for another job remains cancellable.
- Account for full-resolution guidance buffers when sizing custom StackMFF V3
  models, preventing oversized inference from passing the memory check.
- Bundle CUDA-enabled PyTorch in Windows release builds, with CPU fallback.
- Reduce ECC memory overestimation and avoid whole-stack V3 preprocessing copies
  for tiled JPEG and 16-bit RAW inputs.
- Preserve single-frame pixel selection in overlapping V3 hard-mode tiles.
- Show per-file image loading progress and avoid a full-size RAW color-channel
  copy when loading at reduced resolution.
- Avoid reading an entire RAF file merely to check for TIFF-style EXIF metadata.
- Apply the correct clockwise and 180-degree rotations and retain the selected
  source frame after rotation.
- Keep Wipe comparisons tied to each output's source images and preserve image
  proportions when comparing differently sized results.
- Show downsampling percentages in both themes and select the current value
  on focus so it can be replaced by typing; match the empty result hint color
  to the source panel.
- Clear old labels and scale bars when clearing a stack, and let users type or
  paste a folder path into the stack picker.
- Keep frame numbers visible in label and scale-bar previews with styled Qt
  controls, and preserve existing files when recovery from split downloads fails.

### Changed
- Publish oversized Windows archives in verified GitHub parts and reconstruct
  the complete downloads on the website mirror.
- Move the code signing policy to a dedicated document and keep links from the
  README, website and release notes.
- Shorten the README feature and installation sections, with details in the
  user manuals.
- Move third-party notices into `docs/` and retain them in desktop and wheel
  distributions.
- Remove unused private helpers and mark historical design specifications as
  snapshots.

## [1.75.3] - 2026-11-04

### Fixed
- Keep release notes available on slower networks by using the same mirror
  response as the update check instead of making a second request.

## [1.75.2] - 2026-11-04

### Fixed
- Keep automatic update checks quiet when the network is unavailable or the
  installed version is current. Manual checks continue to show their result.

### Changed
- Check for updates and download verified, version-specific builds through the
  OpenFocus website mirror instead of requiring a direct GitHub connection.

## [1.75.1] - 2026-11-04

### Fixed
- Fix a Windows installed or portable build failing to start with
  `I/O operation on closed file` when launched without a console.
- Verify the installed Windows application opens its first-run welcome dialog
  and main window without inherited console handles before publishing.

## [1.75.0] - 2026-11-03

### Added
- **Grouped fusion** processes long stacks in overlapping groups using
  disk-backed intermediates. The result approximates whole-stack fusion;
  grouped input and export limitations are described in the user manual.
- **Reusable workflows** include desktop processing templates and CLI recipes
  for applying saved settings to another stack.
- **Transparent PNG stacks** can be fused and saved with their matching
  rectangular, constant-opacity masks when the documented constraints are met.
- **Output sharpening** can be enabled for the final fused result, including
  grouped processing.
- **Alignment diagnostics** expose per-frame outcomes, including localized
  fallback reasons, reference frames, method-specific scores, match counts and
  transforms when available.
  Single-stack CLI renders can write an atomic JSON report; reporting uses fresh
  alignment rather than guessing outcomes from an older cache. Homography and
  ECC also offer an opt-in policy to stop when alignment failure is detected.
- **Sensor cleanup** optionally corrects pixels marked in a reviewed sensor
  defect mask before registration and offers conservative denoising while
  retaining 8-bit or 16-bit precision. Both options default to off.
  Cleanup is memory-admitted and rejects previously transformed source frames
  or pre-aligned ROI frames. Defect masks also reject oriented or ambiguous
  source files where their sensor coordinates cannot be established.
  The desktop reports these source restrictions in the selected language.
- **Depth products** export an estimated frame-index TIFF or an alternative image
  assembled from the selected depth input frames. The index records estimated
  focus positions, not the true provenance of pixels in a fused result.
- **Similar-frame review** suggests nearly identical adjacent sources for
  inspection in the source list or CLI. It never changes selections or files;
  small localized differences are protected from whole-frame averaging.
- **Export layered TIFF** saves the current retouch result and source frames
  with their geometry and validity masks. Export checks context and memory use;
  8-bit and 16-bit layer import was verified with GIMP 3.2.6 on Windows.
- **Retouch checkpoint replay** runs headlessly with an explicit base and ordered
  processed source images. Replay verifies the recorded context and preserves
  8- or 16-bit output in PNG or TIFF without overwriting its inputs.
  Replay checks its memory budget before allocating image and history buffers;
  a refused operation leaves the current edits and existing checkpoint intact.
- **RGB color profiles** are retained in single-image PNG, TIFF, JPEG and WebP
  when all source frames have the same ICC profile. Historical outputs and
  batch folders retain their own profiles; mixed or untagged stacks are not
  assigned a potentially incorrect profile. PNG/TIFF keep their 16-bit pixels.

### Changed
- **Render settings** collect preview, frame order, brightness and sharpening
  options in a compact dialog with explanations; rejected-frame handling is in
  Advanced Settings. Fusion and alignment help describe all registered methods.
- **Method comparison** defaults to full-image fusion and keeps the source
  inspection square interactive without repeating full-image calculations.
  Method hints and parameter cards reflect each algorithm's settings.
- **Scale-bar calibration** defaults to manual input when the selected target
  has no usable metadata. Existing explicit manual calibration is preserved.
- Scale-bar, label, batch, comparison and flat-field dialogs adapt to the
  available screen. Comparison results can be selected with the keyboard.
- **Retouch** shows the current zoom beside the result canvas and adjusts brush
  diameter with Ctrl+wheel while the wheel alone continues to zoom.
- **Guided filter** skips frames that cannot contribute, while preserving the
  original behavior for nonfinite or out-of-range floating-point inputs.
  Based on a contribution by @AlanRockefeller (PR #11).
- **Desktop controls** show grouped-batch, tile, ROI base-frame and
  depth-calibration settings only when their parent option is enabled.
  Alignment diagnostic collection is configured in Advanced Settings, and
  numeric controls share a compact style.
- **Label and retouch controls** keep the editor usable in narrower windows;
  long retouch toolbar captions wrap rather than being clipped, and full label
  summaries remain available as tooltips.
- **Method selectors** explain when the optional DTCWT backend or neural
  dependency is unavailable across the main, batch, comparison and depth views.
- **Agent tooling** can isolate application data and discovery files for GUI
  automation. `openfocus describe` lists current CLI options and subcommands,
  and the control guide explains how the headless wheel connects to the GUI.
- **Website and installers** include a maintained deployment runbook, safer
  installation rollback, range-aware mirrored downloads, and latest-release
  links that work without JavaScript. Mobile command blocks stay within the
  screen width, and built shell installers use Unix line endings on every OS.
- **Manual checks** validate numbered chapters, code-fence balance and local
  file links without requiring translated examples to have identical layouts.
- **License notices** distinguish the bundled MIT-licensed StackMFF V3 snapshot
  and older upstream releases from the upstream project's current license.
- **Continuous integration** runs the regression suite on macOS as well as
  Windows and Linux.

### Fixed
- **Exposure matching** estimates matched copies using their actual pixel
  types and frame sizes, avoiding unnecessary memory refusals. Based on a
  contribution by @AlanRockefeller (PR #12).
- Agent dialog acceptance now validates batch settings and waits for sensor
  mask inspection; a superseded render cannot report another render's result
  as its own success.
- Import-scale preferences retain the last confirmed value, and Advanced
  Settings no longer clamps an existing thread limit when opened.
- **Memory status** now uses the same cross-platform physical-memory probe as
  the resource planner, so it can report available readings on macOS and Linux.
- **OpenFocus alignment** samples translation more densely at the coarsest
  search level to reduce false matches on repeated textures, while retaining
  the configured motion limits.
- **StackMFF V1 on macOS 26 MPS** uses equivalent depth-sliced spatial
  operations to avoid a PyTorch 3D convolution compiler error. Its memory
  admission accounts for the additional MPS convolution workspace.
- Layered export records the exact saved output while keeping omitted live
  labels and scale bars marked as unsaved.

## [1.74.0] - 2026-11-02

### Changed
- **Local agent control starts with the desktop app.** Agents can use
  `openfocus ctl` immediately against the running window through the
  authenticated per-user local channel.
- **Agent skill location.** The control skill now lives at
  `skills/openfocus-control/SKILL.md`, with documentation links updated.
- **OpenFocus A/B/C and fast alignment use updated focus-stack models.** A
  selects pixels using a multiscale focus response; B blends neighboring
  frames using a smoothed depth map; C reconstructs a depth-guided pyramid.
  The depth-map dialog uses the same B/C depth estimation and smoothing as
  fusion. Fast alignment uses a bounded similarity search and sampled
  difference score for translation, rotation and scale. B/C can take
  substantially longer than the previous implementations on large frames.
  See `docs/FUSION_METHODS.md` for method descriptions and observations.
- **One locale package instead of eleven root modules.** `locales.py`,
  `locales_extra.py` and the eight `locales_<code>.py` packs became the
  `locales/` package (`__init__.py`, `en.py`, `zh.py`, `_extra.py`, one
  `<code>.py` per community language). `from locales import trans` and the
  drop-in discovery contract are unchanged; a new language is still one file.
- **Translated READMEs moved to `docs/readme/`**, so the repository root only
  carries `README.md`. Every language switcher, image and manual link was
  rewritten to the new relative paths.

### Removed
- `locales_help_texts.py` (never imported; its ja/es help bodies were exact
  duplicates of entries already present in the translation tables) and the
  dead `_JA_HELP`/`_ES_HELP` copies at the end of `locales_extra.py`.
- `_chk.py`, a leftover window-luminance probe script.

### Fixed
- **OpenFocus B/C depth and tiled fusion.** Depth estimation now preserves
  frame indices across long stacks, and all tiles share the same full-image
  depth map. Method C reconstructs its blended pyramid from coarse to fine.
  Resized B/C renders use the whole-frame path so depth coordinates match.
- **OpenFocus A pixel fidelity and extreme image shapes.** Identical 8-bit
  frames retain their original pixel values, and pyramid expansion stays
  bounded for very long, narrow images.
- **Fast alignment input handling.** Underdetermined one-dimensional gradients
  no longer produce arbitrary shifts; EXIF orientation is respected for
  folder inputs and brightness adjustment preserves alpha channels.
- **Packaged CLI output.** Windows and macOS desktop builds recover inherited
  output streams for CLI commands. Release builds exercise CLI-driven 16-bit
  loading, rendering and export before publication.
- **Fast alignment geometry and input depth.** Residual translation is now
  applied after rotation/scale, and the common crop uses the same forward
  transforms as the warp. Grayscale and 16-bit folder inputs retain their
  channels and depth. Cached alignment results are invalidated so older
  geometry is not reused; previous cache entries still count toward the disk
  quota and can be evicted.
- The synthetic benchmark draws text through an 8-bit mask, restoring
  compatibility with OpenCV 5.
- **Control-channel follow-ups from the PR review (issue #8).** Loads and
  renders now carry a generation (`load_id`/`render_id`) that every entry
  point advances, so `--wait` can no longer accept a previous stack or a
  cancelled render; load errors are reported, and `render.state` distinguishes
  `cancelled` and `discarded` from `done`. `render.start` reports the CPU-AI
  and ROI decisions as `confirm_required` instead of blocking on a modal.
  Frame inclusion, option changes, dialog reuse, output deletion and
  alignment-only export follow the GUI paths; item views scroll, and
  right-clicks deliver a real context menu event. The transport bounds request
  and reply buffers, matches response ids, resets after a timeout, resolves
  relative paths in the caller, creates the token file with owner-only access
  from the start, and rejects remote Windows pipe clients. The smoke/sweep
  tools require the requested operation to finish.
- **Discovery-token permission report.** The control discovery file is created
  with owner-only access from the start. Reported by
  [@ranas-mukminov](https://github.com/ranas-mukminov) in
  [PR #9](https://github.com/Xinzhe99/OpenFocus/pull/9).
- Packaged builds and the PyPI wheel now explicitly include every language
  pack: the release workflows pass `--collect-submodules locales`, the wheel
  lists the `locales` package, and `OpenFocus.spec` collects the submodules.
  Previously the dynamic pack imports were invisible to both builders, so a
  frozen build could ship fewer languages than the source tree.

## [1.73.0] - 2026-10-28

### Fixed
- **Control-channel hardening from the PR review.** `ui.type` no longer
  aborts the GUI on non-Latin-1 text (CJK and emoji are delivered as real
  key events); `project.open` refuses to discard unsaved changes without
  `force:true` and both project commands now track `project_path` and the
  dirty marker exactly like the GUI flow; `dialog.accept` applies pending
  edits and routes through the dialog's own OK/Apply action instead of raw
  `accept()` (refusing while busy or the commit action is disabled);
  `render.start preview:false` actually clears the quick-preview flag;
  a scheduled `ui.click --async` is cancelled when its target closes;
  a custom `--control-socket` can no longer make the server delete a
  non-socket file; the smoke/sweep tools run against isolated instances by
  default (`--allow-existing` required to touch a live session); and the
  headless wheel reports a clear error instead of a traceback when PyQt6
  or the desktop app is missing.
- **Acceptance tools survive any UI language.** The smoke and sweep match
  dialog titles and buttons against every loaded translation instead of
  English literals, honor the new `project.open force` semantics, and
  `agent_action_sweep.py` gained `--quit` so isolated runs leave no window
  behind.

### Added
- **Local GUI control channel for agents.** `openfocus gui --control` opens a
  token-authenticated local socket; `openfocus ctl` drives the live window:
  stacks, methods, options, render/cancel, outputs and export, projects,
  dialogs, batch state, and a generic UI layer that lists menu actions and
  every widget, clicks, sets values, triggers actions and captures screenshots.
- **Agent-oriented CLI contract.** `openfocus version` and `openfocus describe`
  report the build, capabilities, registry and control commands as JSON. With
  `--json-progress`, stdout carries only NDJSON: engine and progress prose is
  redirected to stderr, batch folder events are JSON-encoded, and start/done
  events delimit a run.
- **Human-input layer for the control channel.** Agents can now send real Qt
  mouse clicks, drags and wheel events, key presses and text; list and trigger
  context menus; answer file and color pickers; and inspect every visible
  top-level window (message boxes, input dialogs, popups) rather than only the
  dialogs opened through the typed API. `ui.context` reports the current level,
  active window, focused widget and view state, and duplicate widget paths are
  disambiguated (`panelRoot[0]` / `panelRoot[1]`). `ui.click --async` prevents
  a modal-opening button from blocking the command response.
- **Agent skill and closed-loop smoke test.** `skills/openfocus-control/SKILL.md`
  documents the level model, command recipes, dialog/file-picker
  handling, gestures and safety rules. `tools/agent_gui_smoke.py` drives a live
  window through load, render, export, depth, comparison, retouch apply, wipe,
  labels/color, project round-trip, batch and a menu action with a file picker.
- **Dialog and import hardening found by the sweep.** Batch folder pickers and
  file/color dialogs are completed by path/index; the control catalog now
  includes the Add Label action; recovery/startup prompts are visible to the
  agent; and control mode opts into non-native Qt file/color dialogs so their
  widgets are scriptable. An opt-in watchdog
  (`OPENFOCUS_CONTROL_WATCHDOG=1`) dumps the GUI stack if the thread stalls.

## [v1.72.0] — 2026-10-27

### Added
- **StackMFF and StackMFF V2 as first-class fusion methods.** The original
  3D stack network runs the whole stack in one pass (order-independent, no
  parameters); V2 adds a recurrent cross-layer model, keeps the stack in its
  original focus order, and provides depth maps. Both appear in the main
  window, comparison, batch, depth (V2), settings, projects and the CLI
  without new flags. (Weights and network code are MIT, see
  `docs/THIRD_PARTY_NOTICES.md`.)
- **A selection hint and a family grouping for every method.** The right
  panel, batch and depth dropdowns now show non-selectable AI / spatial-domain
  / transform-domain headers, and every fusion and registration method
  explains itself in the hint tooltip. An order-sensitive method disables the
  reverse control with an explanation instead of ignoring it silently.

### Changed
- **Neural methods declare their checkpoint, family and stack-order contract.**
  The registry gained `weights`, `category` and `order_sensitive`; the CLI,
  tiled inference and depth planner no longer hard-code the V3 checkpoint, and
  the tiled neural loop is shared by V1/V2/V3.
- **The StackMFF family is named consistently.** `AI (StackMFF-V3)` became
  `StackMFF V3`, next to `StackMFF V2` and `StackMFF`.
- **The AI-on-CPU warning names the selected model** instead of always saying
  StackMFF V3.

### Verification
- Complete Windows CPU suite: **1200 passed, 12 skipped**, two Pillow TIFF
  metadata warnings. Both CI platforms (Linux, Windows) pass on the release
  commit.
- V2's hard output, layer index and depth map match the upstream reference
  network exactly; V1's fused luma is within one level of its reference.
  uint16 survives both backends, V1 tiling deviates by less than one level on
  average, and V2 refuses to tile so its global depth normalisation stays
  consistent.
- A native session exercised the grouped main/batch/depth dropdowns, both new
  methods, the depth dialog, comparison, batch export and a settings restart
  with no unhandled Qt exceptions.
- Verified limits: V2 runs whole-frame only (admission rejects oversized
  requests); CUDA/MPS and the macOS installer were not exercised here.

## [v1.71.1] — 2026-10-27

### Added
- **Source EXIF survives 16-bit exports, and camera RAWs provide it.** 16-bit
  PNG and TIFF exports keep camera, lens, exposure, date and GPS tags; the file
  is assembled so pixels stay byte-identical to the previous writer instead of
  round-tripping through an 8-bit Pillow save. TIFF-based RAWs (ORF, NEF, CR2,
  ARW, DNG, RW2) are read for EXIF, and MakerNotes plus source pixel-layout tags
  are dropped so the export cannot inherit stale dimensions or offsets.
  (Contributed by @AlanRockefeller in #6.)
- **Stacked TIFF frames contribute their EXIF too.** Pillow exposes TIFF EXIF
  through `getexif()` rather than `info`, so a TIFF stack previously exported
  with no metadata even though every frame carried it. The loader now returns
  the same export-safe subset used for RAWs.

## [v1.71.0] — 2026-10-27

### Added
- **One explicit registry for fusion and registration algorithms.** Immutable
  descriptors declare lazy runners, typed numeric/enum parameters, optional depth
  measures and execution capabilities. New methods appear in rendering, batch,
  comparison, depth selection and the CLI from their descriptor. Generic
  `--param KEY=JSON_VALUE` and `--align-param KEY=JSON_VALUE` options execute new
  parameters without adding dedicated command-line flags.
- **An algorithm contributor guide and implementation spec.** `CONTRIBUTING.md`
  includes a working fusion/depth example and the registration, resource,
  cancellation, translation and verification contracts. PyInstaller discovers
  registered lazy modules through `hooks/hook-core.algorithms.py`.
- **Shared GUI/CLI diagnostics.** Per-process rotating logs prevent competing
  launches from renaming the same file. Task IDs connect parameters, frame
  metadata, elapsed time and completion/cancellation/failure, including partial
  batch/comparison failures. Full main-thread, Python-thread and unraisable
  tracebacks plus native crash reports and dependency versions enter feedback
  exports. `OPENFOCUS_LOG_LEVEL` and `OPENFOCUS_LOG_DIR` support local debugging.
- **Headless application paths and lazy utility exports.** Diagnostics can start
  before Qt/numerical imports; `python main.py` dispatches CLI arguments before
  loading the GUI. Portable/profile settings and recovery locations are preserved.

### Fixed
- **DCT depth maps accept their block size again.** `compute_focus_index`'s
  public `block_size` argument was rejected as an unknown depth parameter after
  the registry migration; it is now translated at the entry point and forwarded
  to the DCT measure, and still rejected for measures that do not use it.
- **`ImageRegistration` keeps its historical shift-limit argument.** Passing
  `max_shift_ratio` with a method that does not declare it (ECC, homography)
  raised "unknown parameter"; it is ignored there again, exactly as before,
  while an explicit registry value still wins for the OpenFocus aligner.
- **AI depth maps offer the same soft/hard output choice as AI fusion.** The
  measure dialog shows Soft blend (the default) or Hard pick beside the AI
  explanation. Soft reports the probability-weighted continuous frame position;
  Hard reports the most probable frame per pixel. The choice is local to the
  depth dialog and does not change the main window's AI output mode. On the
  six-frame demo stack the soft map had 727,729 distinct values against 6 for
  the hard pick (one per frame), confirming both modes reach the measurement.
- **DTCWT depth maps initialize from the source's decomposition depth.** The
  shared parameter editor exposes levels as a local draft; editing the depth
  calculation leaves the main window and recorded output parameters unchanged.
- **Keyboard navigation in the output list updates the result view.** Moving
  with Up/Down changes the current output row and now displays that output, as
  a mouse click already did, including its recorded source and annotations.
- **3D preview detail applies while stationary as well as during rotation.**
  Settled frames use the selected sampling percentage instead of forcing
  100%. Camera motion temporarily uses a coarser sample and restores the
  selected quality on release; the cache distinguishes those states.
  The depth map, exported mesh dimensions and texture are unchanged by this
  display control. Image-based regressions cover the visible detail change,
  drag/release restoration and export-data invariants.
- **Depth maps require Compute for every measure.** Opening the dialog, changing
  sources or registration, switching measures and editing parameters no longer
  starts or queues a calculation. Per-source, per-method parameter drafts sit
  directly below the measure selector, use the declared kernel, window, levels or
  output mode, and leave the main window's persisted parameters unchanged.
  Changes cancel active work cooperatively, label the previous 2D map as stale,
  clear its 3D surface and block every export until a current computation succeeds.
  Compute remains visible, with calculation, cancellation and export sharing
  consistent busy states and protection against late worker signals.
  Closing now connects idempotent worker retirement before checking for exit,
  so a thread finishing during detach cannot leave an orphan reference behind.
- **3D depth textures default to true image colors.** Automatic selection uses
  the associated output only when its identity and image domain/ROI match the
  completed map, otherwise the first participating frame in the completed
  calculation's actual order and registration domain. The resolved image is named in the UI
  and shared by the 3D preview and OBJ texture PNG. Depth pseudocolor remains an
  explicit choice; the independent 2D palette and Gamma do not recolor photos.
  The depth controls and workflow documentation are updated in all twelve languages.
- **Per-method parameters survive a restart.** The brightness options
  (exposure match / base correction), the OpenFocus A/B/C smoothing sigma and
  the per-mode kernel size are remembered in QSettings
  (`fusion/brightness_by_method`, `fusion/smoothing_by_method`,
  `fusion/kernel_by_mode`). Before, only the global scalars were saved, so a
  deliberately disabled exposure match or a tuned sigma silently reverted on
  the next launch. Values are validated on load (JSON booleans only, finite
  sigma in 0–8, odd kernel inside its mode's range); a malformed entry is
  dropped without discarding its neighbours, and a stored empty object means
  "reset" rather than "fall back to the old scalar".
- **Projects layer over the user's own preferences.** A project only sets the
  methods it records; other methods keep the saved values. A structured
  `method_parameters` kernel beats the legacy top-level scalar, an old
  project's two brightness flags apply to its own method only, and
  contradictory kernels for the A/B/C family are rejected instead of being
  resolved by JSON key order.
- **Compare adoption, parameter undo and Reset are one persisted step.**
  Restores run inside a scope that suspends QSettings writes, so a failure
  cannot leave half a state on disk. Reset now clears all three memories
  (it used to keep the smoothing and brightness overrides).

### Changed
- **Every algorithm-selecting surface exposes declared parameters.** The main
  window, batch, comparison and depth dialogs use `core.algorithms` and the same
  integer, float and enum editor. Depth schemas are declared independently from
  fusion schemas; OpenFocus C's unused fusion kernel is absent. Settings and
  format-3 projects persist parameter dictionaries and migrate old values only
  while reading. Render workers receive explicit method ids; registration steps
  and parameters remain intact in cache and provenance identities. Unknown or
  unavailable selections fail explicitly, and local comparison falls back to a
  full-frame computation when an algorithm declares no proven halo/grid.
- **DTCWT colour reconstruction runs in a bounded, ordered pool.** The three
  channels still run in order and each channel's frames are consumed in frame
  order, so every float32 addition happens in the same sequence as before;
  only the independent forward transforms overlap. The window never exceeds
  the admitted plan, a later failure stops replenishment, and one channel is
  inverted before the next starts. The whole-image path plans from an explicit
  DTCWT working-set estimate; a tiled render hands each tile a serial child
  plan so the two parallel layers never stack.
- **Loading decodes plain frames in a bounded pool.** JPEG/PNG/BMP/WebP decode
  concurrently (at most four, capped by the resource plan); TIFF containers,
  RAW and HEIF stay serial. Results are consumed in input order, so names,
  real paths, TIFF page identities, the first usable EXIF block and the first
  µm/px calibration still follow the input sequence. A failed file is reported
  in place, so it cannot shift later frames.
- **The batch dialog no longer decodes folders on the GUI thread.** Folder
  thumbnails, the split preview and drag-and-drop preloads run on a new
  `BatchImportWorker`; QPixmap/QIcon are created in the dialog's slot. A late
  result from a superseded request is discarded, and closing or cancelling
  stops the import.
- **Batch stack folders can be dragged straight into the dialog.** Dropping
  one or more folders queues each as a stack, switches the dialog to
  multi-folder mode, and fills thumbnails as they decode. Loose image files
  are not accepted there: the list stays a queue of stacks. Registration is
  synchronous (26 folders in ~8 ms) and the first drop no longer pays a
  0.6 s module import, which is warmed when the dialog opens.

### Verification
- After the algorithm-registry migration and the diagnostics work, the complete
  Windows CPU suite passed: **1179 passed, 12 skipped**, with two Pillow TIFF
  metadata warnings. A native Windows session exercised loading, OpenFocus
  registration and rendering, uint16 TIFF export through the real file dialog,
  comparison adoption with undo/redo, manual depth, batch, settings reopen,
  project reload and a recovery snapshot; a deliberately raised Qt-slot
  exception produced a full traceback in both the log and the crash report.
  No unexpected Qt errors were recorded.
- A minimal Windows program built with PyInstaller 6.22.3 loaded an additional
  registered backend from inside its bundle and produced the requested results
  for two parameter values. This verifies lazy-module collection with the actual
  hook; the full Windows/macOS installers were not rebuilt.
- Diagnostics were verified end to end: per-process logs stayed separate under
  concurrent writers, retained rotations were read in order, an unwritable log
  folder never replaced a processing error, and main-thread, thread and
  unraisable failures all reached both the log and the crash report with full
  tracebacks. The feedback ZIP exported the current session log, the crash
  report, RAM/GPU facts and bundled dependency versions.
- The eight algorithms produced byte-identical output before and after the
  treatment of the worker and CLI wiring: 24 cases (each method through the
  render worker and through the CLI) matched the previous commit exactly at
  uint16, and a launcher-level smoke proved the CLI runs with Qt, `ui`,
  `controllers` and `dialogs` blocked from import.
- The same frozen program exercised the new lazy utility boundary: `resource`
  helpers, QPixmap conversion and the feedback export loaded from inside the
  bundle, with numpy/Qt versions resolved without importing optional packages.
- The contributor guide's backend and descriptor were executed verbatim:
  temperature changed pixels, hard selection kept source pixels, soft depth
  matched fusion weights, uint16 low bits survived the shared boundaries, and
  both fusion and depth responded to cancellation.
- New `tests/test_parameter_memory.py` (14 cases), `tests/test_dtcwt_parallel.py`
  (9), `tests/test_loader_parallel.py` (13) and `tests/test_batch_drag_drop.py`
  (5) cover the codecs, restart and project precedence, bit-identical DTCWT
  output at 1/2/4 workers, the tiled serial child plan, cancellation and
  worker joins, input order with a slow first file, TIFF page identity, 16-bit
  depth, the strict/lenient error split, and multi-folder drops into the batch
  dialog (order, mode switch, duplicate suppression, files rejected).
- Diagnostic coverage is new in `tests/test_logging_setup.py` (10 cases),
  `tests/test_diagnostics.py` (7), `tests/test_worker_diagnostics.py` (7) and
  `tests/test_app_paths.py` (7): session isolation across processes, rotation
  order and retention, unwritable folders, caught/escaped/cancelled outcomes,
  cancellation and `SystemExit` classification, executable hook chaining and
  restoration, GUI-free startup, all three unhandled-exception kinds, worker
  failure/cancellation/partial-batch outcomes, stale loader counters and the
  portable/user path matrix.
- Measured on the six-frame 999×750 demo stack, whole-image DTCWT, seven
  interleaved pairs after one warm-up: serial median 4.56 s, four workers
  3.13 s (1.46×), identical SHA-256 output.
- Measured on twelve 2000×1400 JPEG frames: folder load serial median 73 ms,
  four workers 32 ms (2.27×), identical order and pixels.

## [v1.70.0] — 2026-10-25

### Fixed
- **Resource admission covers the complete job.** Render, ROI, compare, depth,
  CLI and each batch stack share a cancellable lease from preparation through
  publication. Cancellation retains ownership until native work finishes.
  RAM checks include normalization, exposure, registration and output buffers;
  unknown or insufficient physical memory rejects the minimum working set.
- **Scheduling preserves image geometry.** Resource pressure limits concurrency
  or reports insufficient memory; it no longer silently selects smaller tiles.
  Registration uses bounded ordered work and releases consumed futures.
- **Alignment caches commit atomically.** OpenFocus cache reads and writes use
  the same identity, including decoded pixels and processing parameters. Hits
  are not rewritten, failed/cancelled commits retain the previous generation,
  and cache-write failure leaves a valid fusion result available. Preview
  resizing and cache I/O run on workers.
- **Neural fusion preserves 16-bit low-order information.** Raw uint16 and
  normalized float input stay in the float32 0–255 work domain until the caller
  restores source depth. Fusion and depth share single-padding preparation,
  cancellation checks and architecture-based RAM/VRAM admission.

### Changed
- **Automatic threads for new settings and CLI.** `0` selects automatic;
  saved positive values remain upper bounds. CLI adds
  `--resource-preference balanced|responsive|maximum`. All twelve languages
  explain the automatic value.
- **Registration keeps the CPU baseline across application entrypoints.** The
  general GPU preference applies to neural fusion. Explicit low-level CuPy
  registration is separately identified and fails if that backend is unavailable.
- **Neural inference uses one tile per call on every device.** True GPU batching
  is not enabled without target-hardware numerical and performance evidence.

### Verification
- Full Windows CPU suite: 1021 passed, 12 skipped. Eight fusion algorithms
  matched baseline `4659b7b` exactly on the six-frame 999×750 demo stack and
  97×130 uint16 crops with nonzero low bits (16 comparisons). CLI 8/16-bit
  export and cancellation after the final tile also passed.
- Real GUI load/render and persisted automatic-thread/resource-mode settings
  passed, with native widget screenshots inspected.
- Earlier timing tables describe the pre-review branch; they are not new
  measurements of these corrections. CUDA/MPS hardware remains unverified.

## [v1.69.0] — 2026-10-25

### Added
- **`tools/launch_film.py` — a launch film generated entirely in code.** No
  editor, no stock footage: typography, easing, glow, vignette and film grain
  are drawn with PIL/NumPy, the soundtrack is synthesised from oscillators and
  filtered noise, and ffmpeg muxes the result. Real product imagery is
  composited in — the nine source frames of a macro stack, a genuine
  detail-selection fusion of that stack computed by the script itself, and the
  feature captures. `--preview N` renders stills for inspection.

### Performance
- **One execution plan for every heavy stage.** `core/resource_policy.py` turns
  a resource snapshot and a workload into one immutable plan: outer workers,
  native threads, in-flight results and RAM/VRAM budget. The fusion
  orchestrator, the tile loop and the alignment passes all read it, so they
  can no longer disagree about how much of the machine a render may use.
  Exactly one parallel layer runs (many single-threaded tile workers, or one
  worker with the whole thread budget), which is what the old
  `thread_count=1` per-tile call was approximating by hand.
- **Physical cores are detected, not guessed.** `physical_core_count()` read
  `logical // 2`, which reports 10 cores for this 12-core i7-12700 (mixed P/E
  laptops have no SMT on their efficiency cores). It now walks
  `GetLogicalProcessorInformationEx` on Windows, `/proc/cpuinfo` on Linux and
  `hw.physicalcpu` on macOS, falling back to the halved count only when the
  platform cannot answer.
- **OpenFocus A/B/C stream their intermediate buffers.** A held an
  `(N, H, W)` variance stack plus an equally large weight stack and converted
  the whole stack to float32 before using it; B held the variance stack and
  then built an `(N, H, W, C)` float stack just to gather one pixel per
  position; C held every frame's pyramid, band stack and weight stack. All
  three now keep only the running accumulator (or winner) and one frame's
  temporaries. Verified bit-identical on 8-bit, derived-16-bit, greyscale and
  flat-tie inputs.
- **GFF computes its saliency decision online.** The per-frame saliency maps
  were stacked into an `(N, H, W)` float32 array only to call `np.argmax`
  once; the base/detail layers are now released as each frame is accumulated.
  Verified bit-identical at every thread count.
- **DCT reuses one float frame buffer** instead of allocating `gray ** 2` and
  the padding copy twice per frame.
- **DTCWT streams its activity decision and honours `thread_count`.** The
  activity pass kept one map per frame and level; it now keeps the running
  maximum and its frame index per level, and the majority vote is consumed one
  frame at a time. `thread_count` used to be accepted and ignored, so every
  tile opened two activity workers inside an already-parallel tile loop. The
  pass now also polls `should_cancel`.
- **Tiled fusion runs a bounded window.** Every tile used to be submitted at
  once and reduced in completion order: memory held up to `total_tiles`
  finished results, and float32 addition made the output depend on thread
  scheduling. At most `workers` tiles are in flight and results are reduced in
  tile order, so the output is reproducible across worker counts.
- **The neural tile path no longer allocates two unused full-image
  accumulators**, builds its padded staging tensor once (instead of allocating
  at frame size and padding into a second tensor), and uses
  `torch.inference_mode()`. A CPU batched forward measured slower
  (19.3 s vs 16.9 s for two 1024x1021 tiles). There was no target-GPU
  measurement; the review above disables true batching on every device.
  Progress advances after the call producing each tile returns.
- **The depth-map estimator no longer pads twice.** It allocated at
  `(h+ph, w+pw)` and then called `F.pad` again, adding a second border — the
  padded pixels the network saw differed from the fusion path's.
- **OpenFocus alignment prepares frames in parallel** while keeping the
  acceptance state machine strictly serial and in frame order, so the
  confidence gate, the chained fallback, the shift/rotation/scale limits and
  the dead zone all behave exactly as before.
- **The registration disk cache is read and written by the worker.** A cache
  hit used to decode every cached PNG on the GUI thread before the render
  started, and a finished render re-encoded the whole stack there. The GUI now
  only describes the request; preview and ROI runs are excluded by
  construction and the cache signature carries a format version.

### Changed
- **`--cpu` and the GPU toggle now really disable GPU alignment.** The ECC
  path imported CuPy and switched to a GPU warp whenever the package was
  installed, regardless of the flag — and that warp used bilinear
  interpolation where the CPU path uses Lanczos4, so it was never an
  equivalent backend. `ImageRegistration(use_gpu=...)` is explicit and
  defaults to off; the CLI, the render worker, the batch worker and the
  compare worker pass it through.
- **New Resource mode setting** (Settings → Advanced Settings → Performance):
  Balanced, Responsive or Maximum. It scales the core budget and the
  in-flight window and never changes the fused image. `thread_count` is now an
  upper bound rather than a fixed count.
- **README feature wall** in all twelve languages: each capability is a
  two-column row with copy on the left and a real screenshot on the right,
  followed by an "also in the box" list. Screenshots are captured from the
  light theme on a 9-frame macro stack, and `assets/ui.png` — the hero image
  used by every README — is now that same light-theme window.
- **StackMFF V3 leads the feature wall.** The standalone "AI fusion" section
  is gone; the neural method is now the first row, illustrated with the
  Guided-Filter comparison, and the eight-method inventory moved to the
  algorithms section where it belongs. Scale bars and labels gained their own
  rows with light-theme captures of the real dialogs.
- **Every feature row now plays a real clip.** AI fusion sweeps the source
  stack beside the fixed StackMFF V3 result; method comparison (recorded by
  the maintainer) pans a shared crop across all eight methods; the 3D surface
  rotates; the retouch workspace walks its source frames; batch cycles its
  fusion method; the label preview advances frames at 1:1; the scale-bar
  preview re-renders as the calibration changes. Each row is a `<picture>`
  with an animated GIF, a JPEG poster and the MP4 one click away, so the
  fallback stays a real screenshot.

## [v1.68.1] — 2026-10-24

### Changed
- **README hero is centred and scannable** in all twelve languages: logo,
  name, one-line promise, a short summary, badges, a download/docs/CLI row and
  the language switcher, then one screenshot. The download table, feature
  list and quick start follow unchanged.
- **macOS DMG creation retries from a staged copy.** `hdiutil create` failed
  with "Resource busy" on the tag build because the freshly signed bundle was
  still held; the release job then skipped every platform's assets.

## [v1.68.0] — 2026-10-24

### Changed (UI/UX specification pass, docs/ux-specs)
- **Labels are a managed list, not two overwritten slots.** Add/select/edit/
  delete a caption by identity; explicit source / registered / output targets;
  strict frame ranges (`3-5,x` is refused instead of silently meaning "all");
  a real-font renderer that falls back visibly when the chosen family cannot
  draw the text; preview and every export share one target and frame number,
  so a result is `{value}` 1 in Save, Save As, drag-out and Export All.
  Labels can be undone, mark the project dirty, and are written with the full
  scale-bar style.
- **Scale bar calibration is explicit and draft-only.** Metadata or manual
  mode (manual wins), manual values are per original pixel and converted by
  the working scale, Cancel no longer leaks a preview value into the main
  window, and the drawn bar length always matches its printed length (an
  image that cannot fit a legible bar now says so instead of drawing a
  shorter bar with the old label). 16-bit drawing keeps every style argument.
- **Export paths follow the chosen file-type filter**, never overwrite an
  existing file in a directory export, report per-file failures, and mark a
  result "changed since export" when its pixels were replaced afterwards.
  Project saves now state their real scope (configuration, not result pixels)
  and include excluded frames plus the complete scale-bar state.
- **Method comparison uses the participating frames**, separates "compute
  range" from "view" (detail crop vs whole result), shows queued/running/
  stopping/done states, and can adopt parameters or a verified full-frame
  result as a new protected output. The real render now passes DTCWT levels.
- **Depth map and 3D** keep a request revision (a late result cannot become
  current), block export of a stale map, record the source summary, convert
  16-bit textures with the display rule, use the requested sampling for drag
  frames, and fill surface gaps by nearest sample inside the silhouette
  instead of a dot cloud.
- **Updates** protect running tasks, unexported pixels, unsaved project state
  and a fresh snapshot before any hand-off; the newest snapshot is restored
  first and success is only reported after the frames load; staged builds
  must be newer than the running version; hiding a version survives READY.
- **Retouch** `[` / `]` now update the document brush, the restore tool has
  correct help text, preview refuses publication, publication evicts history
  only after success, and closing no longer blocks on the detail-map worker.
- **Batch** split mode exports aligned frames when no fusion method is
  selected, keeps OpenFocus alignment, no longer mutates the shared parameter
  dict, reports success/partial/failed/cancelled/not-started per task,
  preserves natural order and accepts the stepper's float count.
- **Main workflow** shows "participating N of M" in the source header, names
  the ROI base frame with its output size, and distinguishes "Render All
  Methods…" from "Method Comparison…".
- **Settings / tools**: the auto-download checkbox calls the real setter,
  the advanced-settings description states that AI mode and registration
  width affect results, flat-field correction commits atomically, and
  standard dialog buttons are localized.

### Fixed (workflow verification)
- **Align-only exports are stack folders.** Standard rendering keeps the stack
  in memory until saved; batch produces one collision-safe folder per task,
  retains original filename stems, and uses the selected encoding extension.
  Save, Export All and drag-out handle each stack once, without duplicate
  registration caches or per-frame history entries.
- **Batch output layout follows the chosen mode.** Align-only writes one
  `<stack>_aligned` folder under the selected destination and lists that folder
  in the output panel; fusion writes `<stack>.<ext>` there and lists only the
  fused result (its aligned folder stays on disk); fusion without alignment
  writes the fused image alone. Panel entries carry the real directory name.
- **Leftover aligned copies are not stack frames.** Older builds wrote
  `*_registered*` files beside the sources; reloading such a folder treated
  each copy as a frame (9 frames became 36 and every later batch fused
  duplicates). Files whose original stem is present in the same folder are
  skipped, and the load message reports how many.
- **Label drafts commit before closing** and retain independent edits, disabled
  labels, stable source ranges and explicit output bindings. Native 16-bit and
  grayscale drawing preserves unaffected pixels; fallback-font messages show
  the requested and actual families. Navigation has one editable frame index.
- **Scale-bar preview uses the original image geometry**, with Fit/100% and
  panning. Empty or too-small targets cannot be applied; per-output calibration,
  style and zero-valued custom positions survive undo and project restoration.
  Historical output bars can be removed after the source bar is disabled;
  removal is undoable and an unchanged scope creates no undo entry.
- **Export state includes annotations.** Changing an applicable label or scale
  bar marks the output changed; undoing to the exported state clears that mark.
  Saving freezes the selected output, pixels and annotations. Atomic image,
  TIFF and GIF writes preserve an existing destination on failure or cancel.
- **Source and project identity survive edits.** Exclusions, TIFF page order,
  rotations/flips and per-method settings round-trip. Missing sources require
  confirmation of a complete path mapping. Failed loads keep the previous stack;
  update recovery never substitutes an older saved project for a failed snapshot.
- **Depth and mesh export retain their source snapshot.** Physical Z uses the
  confirmed capture indices, including excluded-frame gaps; float32 TIFF stores
  micrometres and NaN. Physical OBJ requires XY calibration; its OBJ/MTL/PNG/JSON
  group is staged together with cancellation and replacement rollback.
- **Comparison and retouch reject stale or incomplete work.** Comparison supports
  per-method retry and full validation before adopting a result, and parameter
  adoption is undoable. Retouch shows unavailable source regions and retains
  worker ownership while cancellation completes.

## [v1.67.0] — 2026-10-23

### Added (retouch workspace)
- **Retouching is now a source-locked workspace, not a generic brush.** The
  selected output opens with its name and bit depth in the header, a
  read-only source frame on the left and the result on the right, one shared
  zoom/position state, a thumbnail strip with editable frame number, numeric
  diameter/hardness/opacity controls, hold-Tab "before" and hold-Alt source
  previews, fullscreen, and a responsive side panel. Frame switches and
  slider changes preserve the inspected position and magnification.
- **Provenance is captured when a result is rendered.** `RenderContext`
  records the actual aligned frames, ROI crop/paste offsets, DCT edge
  trimming and bit depth; output entries carry a stable `output_id`, parent
  id and that context. Retouching no longer searches the live window for a
  stack of similar size, so later renders, exclusions or stack changes cannot
  swap the pixels under an open session.
- **A stroke is a transaction.** The source frame, tool and brush settings
  are locked at pointer-down; overlapping dabs use maximum coverage instead
  of compounding; undo/redo stores only touched 128 px tiles at full 8/16-bit
  precision, with a 100-stroke / 512 MiB budget. An oversized stroke rolls
  back entirely instead of committing a half-undoable edit.
- **Unexported retouched outputs are protected.** The new output is named
  `<name> · Retouched N`, keeps its parent link, and is marked *Not
  exported* until saved. History eviction skips it, deletion/quit ask for an
  export/discard decision, and `Save As`/`Ctrl+S`/Export All clear the mark.
- **Batch files, legacy results and align-only folder entries are explicitly
  non-retouchable** instead of being published with guessed frames. The
  chooser shows which entries have recorded provenance and why the others
  cannot be edited.

### Fixed (retouch workspace)
- **Numeric fields no longer clip their values.** The theme reserves 22 px
  for the spin-box steppers; the 78 px fields left three-digit diameter and
  opacity values running underneath them. They are now 108 px, and the frame
  number field is 126 px so `9 / 13` and its stepper fit.
- **The source-frame strip has a horizontal slider again**, synchronized
  with the thumbnails, previous/next buttons and editable frame number.
  Dragging it is equivalent to choosing a frame and preserves the shared
  zoom/center.
- **The close-confirmation dialog no longer truncates its primary action.**
  It uses the short `Apply & Close` label and gives all three buttons a
  120 px minimum width.

### Fixed (method comparison)
- Method names and their labelled parameter controls now wrap as a complete
  group. Settings remain independent when methods are toggled. DTCWT exposes
  decomposition levels; OpenFocus C exposes only its blend smoothing.
- The right-hand preview panes now have a shared size slider and numeric
  control (160–960 logical pixels), remembered between openings. They reflow
  at the chosen size while the inspection square changes extent at the same
  magnification; full-image results remain cached during size changes.
- The comparison window supports fullscreen: the **Fullscreen (F11)** button
  or F11 toggles it, the title bar can maximise, and Esc leaves fullscreen
  first (a second Esc closes the dialog). The windowed size is restored
  exactly, and the result grid reflows to the extra width.
- The inspection square follows left-drag immediately and stays at the release
  position. Source and detail panes share aligned-image coordinates; resizing,
  panning and switching source frames preserve the selected region.
- Parameter and region changes automatically refresh ROI previews. Full-image
  fusion is also available; moving its inspection region reuses the rendered
  pixels. ROI previews include surrounding context and can differ from a full
  render because some algorithms use global image statistics.
- Comparison runs one worker at a time, rejects superseded results, reports
  method failures and waits for cooperative cancellation before closing. The
  result panes are reused during layout changes, avoiding temporary windows.


### Fixed (labels and scale bar)
- **Adding a label now enables "Remove all labels".** The entry was only
  enabled when a project with labels was loaded, so after adding a label the
  one-click removal stayed greyed out. All three Remove entries now follow
  the label state after every add, delete, reset and project import.
- **"Remove scale bar → From everywhere" now actually removes it.** The
  handler rewrote the "Apply to" scope back to both canvases, so the bar
  stayed visible; scoped removal now narrows the scope and turns the bar off
  when the last canvas is cleared. The status line names the result, and the
  old placeholder message (which printed the kept scope) is gone.
- **The A/B wipe redraws when the scale bar changes.** Its pixmap cache
  ignored the bar configuration, so a removed (or added) bar stayed in the
  cached image until the frame changed; the bar also appears there when
  labels are off, matching the other canvases.
- **Retouching no longer raises `NameError` after a successful edit.** The
  multi-result retouch refactor left a reference to the removed `selected`
  variable when naming the new output entry.

### Added (documentation)
- **The README now has a twelve-language switcher** at the top of every
  translation (`README.md`, `README.zh-CN.md`, `README.ja.md`, and so on), so
  readers can jump between languages without leaving GitHub. The English
  README keeps the full project reference; the other files are concise
  language-matched introductions with the same download, quick-start,
  documentation, citation and license links.
- **The user manual now ships in all twelve UI languages.** It existed only in
  English and Chinese, so most of the newly supported readers had no
  documentation at all. `tools/verify_manuals.py` compares each translation
  against the English source (heading count and nesting, code fences, table
  rows) so a translated manual cannot silently lose a section.
- Corrected two long-standing manual errors: the menu is **Tools**, not
  "Batch" (batch processing is one entry inside it), and the language list
  still claimed four languages.

### Added (languages)
- **Eight new UI languages: German, French, Russian, Korean, Portuguese,
  Italian, Dutch and Polish.** With English, Chinese, Japanese and Spanish
  that makes twelve, each a complete 594-key table — no partial packs, so no
  dialog falls back mid-sentence.
- **Language packs are discovered, not hardcoded.** A pack is a
  `locales_<code>.py` module with a `PACK` dict; dropping one in adds the
  language to the menu, to auto-detection and to the saved-settings whitelist.
  The menu was a literal block of four `QAction`s, and the settings whitelist
  a literal tuple, so a pack could ship and still be unreachable.
- `tests/test_i18n_packs.py` pins this contract: every pack on disk must load,
  every pack must carry every key, every `{placeholder}` and `%` specifier must
  survive, and no pack may be mostly untranslated.

### Fixed (i18n)
- **Switching language left the AI output block in Chinese.** "AI 输出方式",
  "软融合" and "硬融合" were only set once, at construction; no language switch
  ever revisited them. Every other panel control was retranslated.
- **The image panel titles never retranslated.** "Source Stack" and "Output"
  stayed English in every language.
- **Long translations were clipped mid-glyph.** The right panel gives each of
  three buttons ~113 px; Polish needs 343 px for the render label. The three
  action buttons now use an `ElidingButton` that paints an ellipsis, keeps the
  full string in the tooltip, and re-elides on resize and on every `setText`.
  The render button also moved to its own row.
- **Four `?` tooltips were hardcoded English** in the settings dialogs.
- **A malformed CSS rule shipped in the stylesheet** —
  `QWidget::item:hover { … };` followed by an orphan `color:` declaration and a
  stray `}`. It confused the parser enough to leave a lighter rectangle painted
  inside every combo box's arrow area.

### Fixed (crash)
- **A compressed 16-bit TIFF killed the whole application.** Pillow's TIFF
  decoder aborts the process natively (`0xC0000409`) on LZW and PackBits
  TIFFs — no exception, no traceback, nothing a `try/except` can catch. Since
  `cv2.imwrite` writes LZW by default, this is what most microscopy exports
  and any in-app TIFF save look like. TIFF is now decoded exclusively through
  OpenCV, which handles every affected file correctly; the Pillow fallback is
  reserved for the formats OpenCV genuinely cannot read (HEIC/HEIF).
  This also stopped a test module from aborting the suite mid-run, which is
  why the full suite could never complete.

### Performance (DTCWT)
- **DTCWT fusion is ~1.7x faster on the transform stage.** Profiling put 71%
  of its time inside dtcwt's own forward transform, whose column convolution
  is a Python loop over NumPy ufuncs — work that releases the GIL. The
  per-frame luma transforms are independent, so they now run on two threads.
  On a 5-frame 960x720 stack the stage drops from 4.64 s to 2.72 s for +7 MB
  of peak RSS; end to end (including loading and the inverse transform) the
  method goes from 3.42 s to 2.97 s (**1.15x**).
- **Output is bit-identical.** Every fusion method's result is hashed by
  `tools/algorithm_bench.py`; all eight digests match the pre-change run, and
  `tests/test_dtcwt_determinism.py` compares the serial and threaded paths
  byte for byte so a future refactor cannot quietly change the picture.
- Parallelising the three colour channels was measured and rejected (3.06 s
  vs 2.78 s, +68 MB), as was substituting `scipy.ndimage.correlate1d` for
  dtcwt's convolution (slower *and* numerically different).

### Performance (memory, startup, download size)
- **Torch is no longer imported at startup.** The availability probe only
  needed to know whether the package exists, but it imported it — costing
  ~2.1 s and pinning ~193 MB of RSS on every launch, including for users who
  only run the classical methods. Availability now comes from `find_spec`,
  and the accelerator is resolved on a background thread the first time the
  neural method is actually selected. Measured on Windows:
  **263 MB → 109 MB** idle with a classical method (**−58 %**), and
  **263 MB → 201 MB** with the neural default.
- **The status bar stopped showing a spinner that never settled.** It now
  reports the real toolchain state (`N/A`, `CPU*` for classical methods) and
  resolves CUDA/MPS in the background instead of importing torch on a 2 s UI
  timer.
- **Windows and macOS bundles pruned.** Build-only artifacts (`.lib` import
  libraries, `.pdb`, torch's `include/` and `share/` trees — ~80 MB) are
  removed after PyInstaller runs, and unused Qt modules (WebEngine, 3D,
  Multimedia, Bluetooth, Designer, Quick, tkinter, matplotlib) are excluded.
  `torchvision` was bundled whole (14 MB) despite never being imported.

### Fixed (i18n layout)
- **Long translations overflowed the right panel.** Check and radio labels
  could not wrap, and the option rows were forced to their full sizeHint —
  German "Stack-Reihenfolge umkehren (Fern-nach-Nah)" needs 546 px against
  ~335 px of usable width, so the row grew past the panel and pushed the
  following controls off-screen. Those labels now elide to the panel width
  with the full sentence in the tooltip.
- **The status block cut off the RAM figure in every language.** A 2x2 grid
  gave each column ~212 px while "RAM: 15.0 GB / 32 GB" needs 260 px; the
  block is now one full-width row per statistic.
- **Dialog labels had hardcoded minimum widths** (120/140 px) that clipped
  "Dauer (ms)", "Thread-Anzahl", "Nombre de threads" and similar. The width
  now derives from the rendered text.
- **The scale bar and welcome dialogs clipped their longer translations**;
  both wrap or elide now.
- `tools/lang_ui_audit.py` checks every shipped language for clipped labels
  and reports **0 across all twelve**.

### Changed (packaging)
- **`pip install openfocus` now installs everything.** `torch`,
  `pillow-heif` and `rawpy` moved into the base dependencies; previously the
  AI method — the default one — reported "StackMFF-V3 unavailable" on a plain
  install. The `[ai]`, `[heic]` and `[raw]` extras still resolve.
- The wheel now ships the locale packs explicitly; they are top-level modules
  and were absent from the package list.
- **`torchvision` is gone from the dependency list.** Nothing imports it —
  StackMFF V3 is pure torch — but `requirements.txt` pulled it in and the
  "AI unavailable" message told users to install it.

### Fixed
- **ECC + AI renders aborted the whole app.** With an ECC registration and
  the StackMFF V3 method in one run, the process died with
  `OMP: Error #15: Initializing libiomp5md.dll, but found libiomp5md.dll
  already initialized` — two OpenMP runtimes (Intel MKL through numpy/scipy,
  and torch's own copy) reach the process, and the second one to initialise
  aborts it. ECC alone and AI alone were both fine, which is why it only
  showed up on stacks that used both. `KMP_DUPLICATE_LIB_OK=TRUE` is now set
  before numpy/torch are imported, in both `main.py` and the CLI entry point,
  so a user install no longer needs an environment variable.
- **A finished render manager could destroy a live QThread.** Every
  completion and error path dropped the worker with a bare
  `self.worker = None`; because the worker emits its result from inside
  `run()`, the C++ object could be destroyed while the thread was still
  returning, aborting the process in Qt6Core.dll (0xc0000409). The worker is
  now released through `deleteLater()`.

### Fixed (UI consistency, both themes)
- **The "?" help chip rendered as a sharp rectangle.** `RADIUS['pill']` was
  999 px; Qt drops a `border-radius` larger than half the box, so the 28 px
  chip lost its rounding on every dialog and on the right panel. Now 14 px,
  the exact half-box value Qt honours.
- **Controls in one row had four different heights.** `#secondaryButton`
  used `padding: 8px 12px` while the base button used `6px 12px`, and
  `QLineEdit` had no `min-height` at all, so a dropdown, a text field and a
  button next to each other measured 30/32/34 px. All interactive controls
  now share one 34 px metric; the `?` chip is a 26 px square.
- **The stepper's `-`/`+` boxes collapsed to bare glyphs.** `QToolButton`
  resolves its box through `QStyle`, so the `QToolButton#stepper*` rules were
  ignored (buttons came out 47x20 beside a 34 px field), and once the full
  sheet was installed the id rules stopped painting the background at all.
  `widgets/stepper.py` now sizes and themes its buttons inline, per theme.
- **Dark-mode control borders were invisible.** `controlBorder` sat at
  1.44:1 against the field fill (`#333B46` on `#1B2028`); light was 1.47:1.
  Raised to 2.84:1 dark and 2.27:1 light, which is what made every dropdown
  and text input look like it had no frame at all.
- **The frame slider was a 2 px sliver.** The panel control bar was pinned to
  42 px, leaving the 4 px groove and 14 px handle no room; it is 52 px now.
- **`GPU:` stayed on its placeholder.** The background torch probe updated the
  method list but never refreshed the status bar, so a finished probe looked
  stuck on "…" until an unrelated timer tick.

## [v1.65.4] — 2026-10-21

### Fixed
- **Menus and their items were transparent.** The base rule
  `QWidget { background: transparent; }` also applied to `QMenu`, and
  `QMenu::item` set `background: transparent` explicitly, so a popup painted
  its labels directly over whatever was behind it. On the dark theme a
  right-click menu showed the desktop through it - reported as "some areas
  are transparent" - and the text was barely readable. Both the frame and
  every item now have an explicit fill. The menu's `border-radius` is gone
  as well: Qt turns a rounded popup into a translucent window, which left a
  pale fringe around it where no compositor is present.

## [v1.65.3] — 2026-10-21

### Changed
- **Interactive display paths are 2.5–16× faster.** Frame scrubbing, window
  and splitter resizing, zooming and the A/B wipe all rebuilt the full image
  from numpy on every event. Measured on 40 × 12 MP frames with a result on
  screen (medians, `tools/ui_perf_probe.py`): scrub 39.7 → 15.4 ms per step,
  resize 63.7 → 10.8 ms per event, zoom one notch 9.2 → 1.0 ms, wipe frame
  toggle 37.9 → 2.3 ms.

### Fixed
- **16-bit display conversion was 14× slower than needed.** `to_display_uint8`
  went through float32 for uint16 input (232 ms on a 24 MP frame); it now uses
  `cv2.convertScaleAbs` with byte-identical output (verified for all 65536
  input values). 8-bit frames are passed through without a copy.
- **Zoomed-in panning was soft.** The magnifier smooth-scaled the whole image
  (19 MP at 4× on a 24 MP frame) and then downscaled it again to fit the
  label. Only the visible region is resampled now, so zoomed-in views are
  both cheaper and sharper.
- **Enabling labels did not refresh the A/B wipe.** The two sides are cached
  per frame; the label state is now part of the cache key.

## [v1.65.2] — 2026-10-21

### Fixed
- **The PyPI package was 10 releases behind (1.55) and its wheel was
  incomplete.** `packages` never listed `core.models.stackmff_v3`, so an
  installed wheel had no network code; `pip wheel` also picked up the deleted
  `core/models/stackmffv4_network.py` from a stale `build/` directory; the
  `[ai]` extra still asked for torchvision, which the V3 back-end does not
  use (it needs torch only).
- **Tiled stacks ignored the AI output mode.** The mode default was applied
  after the tiled dispatch had already returned, so any stack large enough to
  tile fused in `soft` mode no matter what the user picked — a 999x750 demo
  stack produced byte-identical soft and hard output. The default now applies
  before the tiling decision, so both paths honour the setting (the small
  whole-frame path was already correct, which is why the earlier tests passed).

## [v1.65.1] — 2026-10-21

The v1.65 installers were built without the AI model.

### Fixed
- **The AI method was missing from the v1.65 builds.** The repository ignores
  `*.pth`, so `weights/stackmff_v3_final.pth` never reached the remote: CI
  checked out a tree holding only `weights/__init__.py`, and
  `--add-data "weights;weights"` packaged a directory with no model. The
  builds then carried the stale `stackmffv4.pth` while the code reads the V3
  checkpoint, so choosing AI failed at load time. The checkpoint is now
  tracked explicitly, and both build jobs fail early when it is missing or
  truncated.

### Changed
- The Zenodo description now lists the eight current methods and names
  StackMFF V3 as the default.
- Publishing to PyPI is now automated. `.github/workflows/pypi.yml` builds the
  sdist and wheel on every `v*` tag, checks that the version matches the tag
  and that the wheel contains the model and the V3 modules, then uploads via
  PyPI Trusted Publishing (no API token in the repository).

## [v1.65] — 2026-10-21

The neural back-end is StackMFF V3, and it can now emit two different kinds of
output.

### Added
- **AI output mode: soft or hard.** With the AI method selected, the right
  panel shows two options:
  - *Soft blend (weighted)* — default; every pixel is a probability-weighted
    mix of the input frames (the paper's configuration: probabilities averaged
    over the 1.0 and 0.75 inference scales, Gaussian-smoothed at sigma 0.5).
  - *Hard pick (single frame)* — every pixel is copied from the most probable
    frame, with no interpolation between frames.
  The choice persists in settings and project files, reaches the tiled path,
  the batch worker and the depth-map estimator, and is available on the CLI as
  `--ai-mode {soft,hard}`.
- `docs/THIRD_PARTY_NOTICES.md` records the vendored StackMFF V3 code and weights
  (MIT, Copyright (c) 2026 Xinzhe Xie) and the modifications made here.
- The release workflow now fails early when `weights/stackmff_v3_final.pth` is
  missing or truncated. The checkpoint is force-added past the repository's
  `*.pth` ignore rule; without it the packaged builds would have had no AI
  model at all.

### Changed
- **AI is the default fusion method, and the dropdown order changed.** The
  list now reads: alignment only, AI, OpenFocus A/B/C, then the classical
  back-ends (guided filter, DCT, DTCWT, GFG-FGF). Alignment-only stays first
  because it is the "no fusion" mode, but the default selection is AI. The AI
  entry is labelled `AI (StackMFF-V3)` in every language so the method is
  identifiable at a glance. The same order
  applies to compare-all, the depth-map method list and the CLI default, so a
  fresh launch, `--method` and a project that never saved a choice all agree.
  On a machine without PyTorch the UI falls back to the first selectable
  entry and the CLI prints a note before using guided filter instead of
  failing on the model load.
- **The AI method is StackMFF V3 instead of V4.** The network classifies each
  pixel by its most probable source frame instead of regressing a focus index;
  it is order-invariant, handles any stack length, and needs only `torch`
  (torchvision is no longer required).
- The shipped checkpoint drops from 3.97 MB to 0.66 MB
  (`weights/stackmff_v3_final.pth`).
- The algorithm id is `stackmffv3` (`-m stackmffv3` on the CLI); the settings
  and project keys are now version-neutral (`ai_batch_size`, `ai_mode`).
- The depth map for the AI method is the expectation of the frame
  probabilities, a graded focus position rather than a hard argmax.

### Fixed
- **The depth-map dialog described the AI map as something it is not.** It
  said "computing… frame 0/13" for a method that classifies the whole stack in
  one pass, and the right end of the legend read "N-1" with no indication of
  what the AI measure reports. The dialog now shows a plain "classifying
  frames…" status for the neural method, and states that the AI map is the
  per-pixel source frame chosen by the model - measured to be a frame index
  like the other measures, not a continuous focus position (a 5-frame stack
  yields exactly 5 levels).
- **The AI progress bar froze at 100% for the whole inference.** The tiled
  path reported `done == total` *before* starting each batch, so a 13-frame
  1344x1021 stack (2 tiles, one batch) jumped to 100% after 1.6 s and then sat
  still for 20 s. Progress is now emitted after each tile, tiles run one per
  model call (measured faster than batching: 16.9 s vs 19.3 s for two
  1024x1021 tiles, because a batch pads every tile to the largest), and the
  whole-frame path no longer reports 1/1 up front.
- **Two spin boxes were narrower than their own content.** The load-scale
  field had a fixed 60 px width while "100%" needs 77 px (it rendered as
  "10("), and the dust-map sigma had 80 px against 112 px ("4.0" → "4."). Both
  now size themselves; a new test walks every dialog's spin boxes so a fixed
  width cannot reintroduce the clipping.
- **The "?" help chips stayed dark after switching to the light theme.** They
  carry an inline style computed from the active theme, and `apply_theme`
  refreshed them before recording the new theme in `CURRENT_THEME`, so
  `help_button_style()` re-read the old one. The dialogs' chips had the same
  problem, since they are built from the same global.
- **A checked radio button was visibly larger than an unchecked one.** The
  `:checked` rule used a 5 px border, growing the 18 px indicator to 26 px and
  drawing an oversized ring. Both states now share one 18 px box, and the
  unchecked state is a hollow ring rather than a filled disc (which read as a
  solid dot on the dark theme).

## [v1.64] — 2026-10-21

Layout and localization fixes found by looking at the running app.

### Fixed
- **The smoothing value was clipped** ("2.0" rendered as "2.("): the spin box
  had a fixed 80 px width while it needs 105 px with its arrows. It now sizes
  itself, with a floor.
- **Help dialogs showed English body text in every language.** Only their
  titles were translated; the three bodies (fusion, registration, tile) were
  hard-coded HTML. They are translated now, in all four languages.
- **Option checkboxes elided long translations.** Two per row left ~170 px
  each while Spanish needs 292 px for "Invertir orden de la pila
  (barrido lejos→cerca)"; they are one per row now, so every language fits.
- **An unusable saved window geometry made the app look like it never
  started.** Qt restores whatever size the window had at close; a 79×1050
  sliver came back as a strip with no visible UI. Any restored size below
  640×480, or a position fully off-screen, is now rejected.

### Added
- `locales_help_texts.py` holds the ja/es help bodies, so multi-line HTML
  never has to survive an edit inside the large locale tables.

## [v1.63] — 2026-10-21

Finishes the design-system migration: no widget paints its own palette any
more.

### Changed
- **Every remaining per-dialog stylesheet is gone** — about, contact, help,
  welcome, dust-map, retouch and the update-notes dialog now inherit the
  generated application sheet.
- **Hand-painted widgets read the palette**: the depth-map gradient strip,
  its preview placeholder, the sharpness curve and the update banner no
  longer carry literal colours, so they follow the theme like everything
  else.
- Hard-coded colour literals in UI code dropped from 80 to 7 (all inside the
  token file itself).

## [v1.62] — 2026-10-21

A ground-up rewrite of the visual layer: one design system, one stylesheet
generator, no per-widget palettes.

### Added
- `utils/design_tokens.py` — the single source of truth for colour, spacing,
  radius, type scale and icon glyphs. Light and dark expose the same semantic
  keys (`surface`, `border`, `textMuted`, `accent`…), so widgets are written
  once. 80 ad-hoc hex values collapsed to 30 semantic tokens.
- `ui/styles.py` is now a generator: `build_stylesheet(theme)` renders every
  rule from the tokens. The hand-written dark sheet, the `_to_light()` regex
  that rewrote it, and the separate light sheet are gone.

### Changed
- **Every dialog is styled by the application sheet.** The seven dialogs that
  carried their own dark QSS (settings, batch, ROI, depth-map, dust-map,
  retouch, scale-bar) no longer do; `apply_dialog_theme` is retired.
- **Light and dark are one code path.** `apply_theme` installs the generated
  sheet on the application and then refreshes the widgets that paint by hand;
  the old implementation stripped every inline stylesheet in light mode,
  which is why light mode kept losing the panels' own styling.
- **Image panels** have token-driven title bars, canvases and control bars;
  the empty state is a muted hint instead of oversized text.
- **Right panel** is card-based: `primaryButton` for Render, `secondaryButton`
  for the rest, lists inside bordered cards, status block in the sunken
  surface colour.
- **Type and geometry** come from a 4 px grid and a five-step type scale
  instead of ten different radii and seven paddings.

### Fixed
- `QListWidget` borders never rendered (Qt paints the border under the
  viewport); lists are now wrapped in a bordered card.
- Spin-box arrows were clipped by the text padding.
- The depth-map gradient strip and the contact link no longer hard-code
  colours that vanish in one theme.
- Primary buttons were indistinguishable from secondary ones in dialogs.

## [v1.61] — 2026-10-20

A full UI pass: every window, dialog and menu was captured in both themes and
inspected, then the defects were fixed.

### Fixed
- **Settings, batch, ROI and folder-import dialogs ignored the light theme.**
  They applied the dark palette unconditionally, so light mode showed dark
  slabs in the middle of a white window. All of them now go through one
  `apply_dialog_theme` helper.
- **The contact dialog's GitHub link was invisible in light mode** — a
  hard-coded white link on a white background. The link colour follows the
  theme now.
- **The "?" help buttons kept a dark chip in light mode** and lost their glyph
  in dark mode. The inline style is theme-aware, uses a `#helpButton`
  selector that out-specifies the dialog's plain `QPushButton` rule, and is
  re-applied when the theme changes.
- **Dust-map preview cards were black blocks** in the light dialog; they
  follow the theme now.
- **Spin-box text ran under the up/down arrows** in the depth-map dialog
  (the arrow column is 20 px and no right padding was reserved).
- **The depth-map method note was #999 on white** (~2.8:1); it uses the
  palette's secondary colour.
- **The batch folder list had no empty state** — an unexplained blank area
  until a folder was added. It now says what to do.
- **Thread/batch/tile numeric fields were narrower than their own value**;
  they have a usable minimum width.

### Changed
- The batch dialog's empty list hides the list widget and shows the hint,
  so the hint cannot be scrolled out of view.

## [v1.60] — 2026-10-20

Zoom, batch-dialog theming, brightness options and dust-map correctness.

### Fixed
- **Zoom no longer jumps away from the cursor after panning.** The wheel
  handler scaled the pan offset alone, but the drawn image is also centred
  by (view − scaled)/2, which changes with the zoom; the pan clamp then
  moved the anchor further. Measured drift before the fix: up to 378 px on a
  4000×3000 image in a 400×300 view. The same correction was applied to the
  wipe-compare view (up to 13% of the image width when zooming out). With the
  cursor over empty canvas the zoom anchors on the image centre, and zooming
  out until the image fits re-centres predictably.
- **File dialogs were unreadable in dark mode.** The batch dialog's
  multi-folder picker is a non-native `QFileDialog`, whose `QTreeView` had no
  background rule while the global `QWidget` colour applied — light text on a
  light list. `QAbstractItemView`/`QHeaderView` are now themed in both modes.
- **Dust-map correction barely removed dust.** The gain field was extracted
  with a 32 px low-pass (borrowed from the base-correction scale), which
  blurred the specks away: measured against a synthetic dust disc it removed
  only ~9% of the dust contrast. The default is now 4 px (~98%), and the
  scale is exposed as *Dust size (σ)* so large soft blobs or heavy vignetting
  can be handled.
- **Scale-bar label could touch the bar** in the left corners (measured 1 px
  apart on a 200 px-tall frame). The label now always sits above the bar in
  all four corners with a gap that includes the glyph stroke, and the font
  shrinks on very short frames instead of overflowing.
- **Scale-bar pixel size had a fixed 4-decimal/0–1000 spinner**: it rounded a
  0.00005 µm/px calibration to 0.00 on entry and showed three pointless
  decimals for "50". Precision now follows the value's magnitude.
- **Dust-map and retouch dialogs read a non-existent `current_theme`**, so in
  light mode they applied the dark stylesheet; environment/contact/help
  dialogs hard-coded a dark palette. All follow the window theme.
- **Dust-map source radios overlapped**, and the scale-bar preview fell back
  to random noise when no image was loaded.

### Changed
- **The two brightness options are per fusion method.** *Match exposure
  before fusion* and *Remove brightness drift* now have their own value for
  each method, shown when that method is selected. Both default to on for
  OpenFocus A/B/C (they have no built-in exposure calibration — the previous
  hint claimed they did); the other methods keep the historical defaults.
- **The option row is two columns** instead of a 2+1+1 stack that left the
  right half empty.
- **Project files behave like a document**: the title bar marks unsaved
  changes with `*`, and closing the app or opening another project asks
  before discarding them.

## [v1.59] — 2026-10-20

Startup visibility, OpenFocus parameter controls and a UI pass.

### Added
- **A startup update banner.** The daily check was deliberately silent, so a
  new release went unnoticed unless you watched the status bar or opened Help.
  When a release is found, a strip appears above the image panels with the
  version, **Update now** (downloads and restarts in one step), **What's new**
  (release notes) and a dismiss button. Dismissing hides it for that version
  only; a newer release brings it back, and Help → Check for Updates re-arms
  it. Four languages.
- **Smoothing for OpenFocus A and C** (`Blend smoothing (σ)`, CLI
  `--blend-smoothing`). Both methods had a hard-coded sigma — A at 2.0, C at
  3.0 — with no way to change it. Each method now remembers its own value.
- **Rotation and magnification tolerance** for OpenFocus alignment
  (`_OF_MAX_ROTATION_DEG`, `_OF_MAX_SCALE_DELTA`). Shift had a limit but
  rotation and scale did not, so a mis-estimated 5° rotation (the coarse
  search bound) was applied instead of refused.
- `docs/FUSION_METHODS.md` — descriptions of the fusion methods and alignment.

### Fixed
- **OpenFocus C showed a radius slider that did nothing.** C has no spatial
  window, and the wrapper passed the value to an implementation that ignored it.
- **The AI method showed "Kernel: 11"** and a slider whose value had no
  effect. The kernel row now appears only for methods that use it.
- **Fusion and registration dropdowns were truncated** to "OpenFocus -" at the
  default panel width: two side-by-side groups left each dropdown ~114 px
  while "Alignment only (no fusion)" needs ~190 px. They now stack and show
  the full method name.
- **The radius value was clipped** to "3" at panel width — the number sat
  flush against the container edge.
- **Dust-map and retouch dialogs read a non-existent `current_theme`
  attribute**, so with the light theme selected they applied the *dark*
  stylesheet (light text on the app's white background). They now read
  `ui_theme` like every other dialog.
- **Environment, contact and help dialogs hard-coded a dark palette**, which
  showed as a dark slab in light mode. They follow the window theme now.
- **Dust-map source radios overlapped**: two radio buttons plus a checkbox in
  one row ran over each other at dialog width.
- **The scale-bar preview fell back to random noise** when no image was
  loaded, which looked like a broken preview; it is a neutral grey card now.

## [v1.58] — 2026-10-20

Alignment correctness. The OpenFocus aligner could not measure translation on
frames with different focus — the defining case for focus stacking.

### Fixed
- **OpenFocus alignment measured translation with a phase-correlation peak
  that does not survive defocus.** On a synthetic pair with a true 16 px
  shift it reported 145 px, so differently focused frames were rejected as
  "over the shift limit" or pulled to the wrong offset — the visible symptom
  was a stack that "would not align". Translation now comes from normalized
  cross-correlation of a central patch, which found 15.93 px on the same
  pair and stays within ~0.3 px from σ3 to σ11 of defocus.
- **The estimator compared high-pass images**, which throws away exactly the
  low frequencies that survive a change of focus. At σ11 of blur the
  high-pass input put a 16 px shift 22 px off; plain grayscale put it
  within 0.27 px, and on a stack whose two frames are sharp in different
  halves the correlation went from 0.05 to 0.25.
- **The alignment anchor frame was never exposure-calibrated.** With the
  last-frame brightness reference the first frame was copied verbatim at
  gain 1.0, so one frame stayed at the old exposure while the rest moved to
  the last frame's level.
- **`--align-shift-limit` above ~15% could not be honoured**: the fixed
  0.7 patch leaves only ~15% of the frame as search margin, so a larger
  accepted shift landed outside the window. The patch now shrinks with the
  configured limit.
- Flat frames (a black border, an empty plate) reported a 1.0 correlation
  peak in a corner and could translate the stack; they now report "no
  correspondence" and stay put.
- The `--align` help text still described phase correlation.

## [v1.57] — 2026-10-20

An exposure-handling release for the OpenFocus fusion family.

### Added
- **Exposure matching before fusion** (`Match exposure before fusion`,
  `--exposure-match` / `--no-exposure-match`, on by default). Every frame's
  mean is scaled to the last frame's mean before the focus measure, for
  every fusion method. Gains are computed on the whole stack before tiling,
  so tiled output stays seamless, and the OpenFocus aligner now uses the
  same last-frame brightness reference when this option is on.
- **A/B/C improvements**: per-frame exposure calibration, `base_frame` as an
  independent optional post-step, method-specific depth-map kernel defaults,
  and natural frame ordering for directory input.

### Changed
- **One OpenFocus kernel default (11)** across the fusion wrappers, the
  depth-map estimator's OpenFocus path and the batch worker — they used 7
  while the GUI/CLI already used 11. DCT/GFG-FGF keep their own default 7.
- **OpenFocus A/B/C no longer apply an implicit post-fusion base step**;
  `base_frame="last"/"first"` is the explicit opt-in, and `none` means no
  post-step for any method.

## [v1.56] — 2026-10-18

A correctness pass over image import, tiling and long sessions.

### Fixed
- **EXIF orientation was applied twice** (OpenCV already honours the tag), so
  portrait phone photos loaded sideways/upside-down. Exports now also reset
  the embedded Orientation tag — the pixels are upright, and keeping "rotate
  90°" made every viewer rotate the finished picture again.
- **Mixed bit-depth stacks** (8-bit + 16-bit frames in one folder) left the
  16-bit frame in the 0–65535 domain, saturating the result to white; the
  reverse order crushed the 8-bit frame to black. Normalisation is per frame.
- **A 16-bit frame no longer changes the folder's frame order**: folder
  loading, CLI input, tiled directory reads and base-frame selection share a
  natural sort (`img2` before `img10`, numbered frames before names).
- **DCT output keeps the input size**: the block grid used to crop up to
  7 rows/columns while the tiled path returned full size.
- **DTCWT is no longer tiled just because a frame is large** — tiling a
  globally-defined transform left a seam at the block grid. It now tiles only
  when the whole-image activity maps would exceed the memory budget.
- **Depth maps follow the fusion input**: frame order (`--sort desc`),
  per-frame exclusions, alignment and the OpenFocus kernel default now match
  what the fused result actually used.
- **`--depth-map` saving reports a failed write** instead of claiming success.
- **Registration cache works under non-ASCII paths** (e.g. 中文目录); it used
  raw `cv2.imread/imwrite`, which silently failed on Windows.
- **Compare-all no longer locks the UI** if the stack changes mid-render: the
  queue is aborted instead of leaving the Render button disabled.
- **Small images with the scale bar enabled crashed on export** (PIL rejects
  an inverted rectangle); geometry is clamped.
- **Japanese/Spanish language choices survive a restart** (only en/zh were
  accepted when restoring).
- **WebP drag-export option works** (the setter rejected it) and **WebP/JFIF
  files can be opened** as input.
- **Output history is capped at 20 results**; undo snapshots keep references
  instead of copying every frame twice (large stacks could exhaust memory),
  and Resize undo restores the scale factor and per-frame exclusions.
- **Project files remember "Remove brightness drift"** (`base_frame_correct`).
- Dragging a WebP option, unknown export extensions: `imwrite_auto` now
  returns `False` instead of raising out of a Qt slot.
- **Threads are never `terminate()`d** at shutdown / after batch or update
  work — they are asked to cancel and parked if they cannot stop in time
  (`QThread.terminate()` inside native code is undefined behaviour).
- Mixed-size folders warn at load time (previously the failure appeared only
  when rendering); several input folders with a single `--output` are a usage
  error instead of being silently concatenated into one stack.

## [v1.55] — 2026-10-15

### Added
- **3D model export** (depth-map dialog → *Export 3D (OBJ)…*): a textured
  surface built from the depth map and the fused image — OBJ + MTL + PNG,
  adjustable relief, *Invert depth axis* flips near/far. Opens in Blender,
  MeshLab or 3D Viewer.

## [v1.54] — 2026-10-15

### Added
- **OpenFocus B depth smoothing**: a "Depth smoothing (σ)" control (0–8,
  default 1.2) sets the Gaussian sigma of the frame-to-frame
  depth transition. Remembered across sessions, used by batch processing, and
  exposed on the CLI as `--depth-smoothing SIGMA`.
- **Camera RAW input**: RAW files (DNG, CR2/CR3, NEF, ARW, RAF and others) load
  when the optional `rawpy` (LibRaw) package is present; pip users install it
  with `pip install "openfocus[raw]"`. RAW is developed to 16-bit with
  auto-brightening off, so every frame of a stack shares one exposure mapping
  (per-frame auto exposure would flicker).

### Fixed
- The command line decoded images with a bare `cv2.imdecode`: no EXIF
  orientation (CLI results could be rotated differently from the GUI), no HEIC.
  It now shares the GUI's decoder.

## [v1.53] — 2026-10-15

Follow-up polish to v1.52, found while verifying it on CI and in the light
theme.

### Fixed
- **GFG-FGF quality for installer and pip users**: neither ships
  opencv-contrib, so everyone runs the built-in fast guided filter, which
  subsampled with nearest-neighbour and aliased fine texture (39.7 dB vs
  40.8 dB on the ground-truth benchmark). Area averaging now matches
  opencv-contrib's filter.
- **Dropping image files froze the window while they decoded**; file drops
  (and files opened on the app icon) now load on the background worker like
  folders.
- **After a second render every previous output stayed selected**, which
  disabled Save As and Retouch in the context menu; only the new output is
  selected now. The output tooltip leads with the full (often truncated)
  name.
- **Light theme**: the "?" help buttons were squeezed to a 1-pixel line; they
  now sit beside their dropdowns (also tightening the dark layout). The
  loading-scale dialog follows the theme instead of forcing dark.
- README screenshot refreshed.

## [v1.52] — 2026-10-15

A review-driven quality round: one new tool (retouch), two algorithm
corrections measured on a new ground-truth benchmark, and the rough edges
of the everyday render loop.

### Added
- **Retouch brush** (Edit → Retouch Result…, `Ctrl+T`; also in the output
  list's context menu). Paint pixels from a source frame onto the result to
  fix halos or wrongly picked details. *Auto-pick* selects, per stroke, the
  frame that is sharpest under the brush. Soft round brush (radius,
  hardness, opacity), idempotent strokes, tile-based undo/redo, zoom/pan,
  source-frame preview (`Tab`); 16-bit results stay 16-bit. The edit is
  added as a new output (`_Retouched`).
- **`tools/synthetic_benchmark.py`** — ground-truth benchmark: a texture is
  defocused along a known depth map into a focus stack and every method is
  scored by PSNR/SSIM against the true all-in-focus image (clean, sensor
  noise, small-object scenes; an oracle row shows the ceiling).
- **"Don't ask again"** in the loading-scale dialog;
  Settings → *Ask for Loading Scale on Import* turns the prompt back on.
- Render progress in the status bar: stage (Aligning / Fusing) with a
  progress bar.

### Fixed — algorithms
- **GFG-FGF now implements its paper** (issue #5): the Gaussian-like
  four-neighbourhood gradient operator (eqs 3–8) is merged into the
  blur-difference focus map (eq 9) before the fast guided filter, and equal
  focus values are decided by the 3×3 Sobel small-region measure
  (eqs 11–13). Previously only |I − mean(I)| was used.
- **GFG-FGF dropped small in-focus objects**: a pre-filter skipped every
  frame whose whole-frame sharpness was under 15% of the sharpest frame —
  a frame whose only sharp content is a small object was thrown away
  (error on that object 30 → 0.7 levels). Removed (it is not in the paper).
  Decisions and weights are now streamed, so memory no longer grows with
  N × H × W.
- **DTCWT rebuilt**: the low-pass band averaged *all* frames (defocused
  low frequencies washed into every region) and decisions were made
  pairwise, separately per orientation and colour channel. Now one N-way,
  majority-checked decision per pixel and level shared by all bands and
  channels, and a decision-driven low-pass. Benchmark: 34.2 → 39.4 dB
  (clean), 33.0 → 36.1 (noise), 30.8 → 33.9 (small objects); faster.
  Odd-sized frames no longer come back one pixel larger.
- Depth maps for GFG-FGF use the same focus measure and decision as fusion.

### Fixed — workflow and UI
- No modal "Completed" box after every render (and quick preview): the
  timing summary goes to the status bar and the output item's tooltip.
- The status bar was hidden unless one helper was used, so tile progress,
  "render cancelled" and "compare done" messages were never visible; it is
  now always shown (no layout jump per render).
- **Ctrl+S saved the newest render even when an older output was selected
  and displayed**; it now saves the selected output. Save As proposes that
  output's own name instead of one built from the current method dropdown.
  "Image saved" is a status message instead of a modal box.
- The kernel slider remembers its value per fusion method. The depth-map
  dialog used the guided-filter radius (31) as DCT's median window.
- Checked checkboxes looked identical to radio buttons (white dot): now a
  blue box with a check mark.
- Combo-box and spin-box arrows rendered as solid black blocks (Qt does
  not support the CSS border-triangle trick); replaced by SVG arrows.
- The empty result panel says what to do ("Press Start Render (Ctrl+R)").
- The torch availability probe raced the status bar, which imported torch
  on the UI thread (window freeze; "operator prims::amin does not exist");
  the probe is serialized and the status bar reads its cached result.

### Docs
- User manual (EN): 59 mojibake sequences repaired (UTF-8 read as GBK since
  v1.41), duplicated Themes section removed; retouching, the load-scale
  prompt, GFG-FGF/DTCWT details and all panel shortcuts documented (EN + ZH).
- README: benchmark table, complete method lists and refreshed notes.

### Alignment shift limit and regression coverage
- **The `openfocus` alignment shift limit dropped from 25% to 8% of the
  frame size, and over-limit frames are now left unaligned instead of
  clamped.** Clamping to a 25% limit produced a half-corrected frame
  *and* shrank the valid-region crop by up to a quarter of the frame. The
  measured center-net translation is now what is checked, so a pure
  rotation — whose matrix translation term is large — is never mistaken
  for an over-limit shift. Escape hatch: `--align-shift-limit 0.25`
  restores the old acceptance range per run.
- **`is_stackmffv4_available()` now probes `torchvision`, not just
  `torch`.** Found while running the suite: the network module imports
  `from torchvision import models`, so a torch-without-torchvision
  environment passed the availability guard and crashed at fusion time —
  and through the tests' "torch installed" skipif. The probe now imports
  what the code path actually needs.

### Tests
- Five new alignment cases: default limit parsimony, over-limit drop
  (identity preserved), within-limit recovery, `max_shift_ratio=`
  override, and rotation-alone not dropped.
- Help dialog / manuals document `--align-shift-limit`, `--base-frame`,
  `--sort`, `--dust-map` and the openfocus family in the CLI tables.

## [v1.51] — 2026-10-14

### Fixed
- **Dust-map dialog: "From a frame of this stack" never worked** — the
  preview computed from `self._white`, which is only set by the file-picker
  path, so the stack-frame path raised `ValueError` and the localized error
  leaked the library's English message. The chosen frame is now passed
  through, and every rejection (dark/empty/mismatched white field) shows a
  localized message
- **Flat-field apply survived a mismatched frame** — a stack frame whose
  size disagrees with the white field raised inside a Qt slot (silent
  crash-file-only failure); it now warns and leaves the stack untouched
- **Depth-map dialog's dead fallback**: the legacy radio-attribute probe
  (`rb_gfg`, …) could never fire since the dropdown redesign — removed

### Improved
- **README News compacted**: fourteen per-release entries (~2.5 kB)
  collapsed to the current release plus one paragraph for the OpenFocus
  A/B/C series plus a one-line earlier history — the full history stays in
  [CHANGELOG.md](./CHANGELOG.md)

### Tests
- `TestDustMapDialog`: stack-frame preview, size-mismatch and dark-white
  rejection with localized messages (5 new cases; suite at 314, all
  passing on Windows and Linux)

## [v1.50] — 2026-10-14

### Fixed — the in-place update could swallow the app
Symptom: check for update → download finishes → the window disappears, and
the app has to be reopened (and the update clicked again) to reach the new
version. Four compounding causes, all fixed:
- **The updater quit via `QApplication.quit()`, which skips the window's
  closeEvent teardown** — the swap script's robocopy then raced still-locked
  binaries, the elevated retry surfaced as a surprise UAC prompt, and the
  old build came back. The quit path is now a clean `close()`
- **Retry budget lost the race**: robocopy `/R:2 /W:1` gave up in ~3s while
  the interpreter can still be exiting. Now `/R:10 /W:5` (bounded at ~50s)
- **Process-exit detection was single-shot**: one transient `tasklist`
  failure started the swap against a live process. The script now requires
  two consecutive "PID gone" observations
- **The failure branch relaunched without `--restore-session`**, so even a
  detected failure dumped the user into an empty window; both relaunch
  branches now restore the session the updater snapshotted

The staged build is kept on every failure, and the post-restart report now
says so: reopen Help → Check for Updates and the staged version installs
immediately, no re-download.

### Added — release notes shown in the updater
The update dialog carries the release notes of **every version between the
installed one and the latest** (GitHub release bodies, newest-first
listing, rendered to plain text, shown under "Show Details..."), and the
"ready to install" prompt states the no-re-download-on-reopen behaviour.
`utils/updater.py` gains `fetch_release_notes()`; `check_async` passes the
notes through.

## [v1.49] — 2026-10-14

### Fixed
- **Similarity estimator parsimony rule**: on defocus frames, blur mimics
  slight scale in NCC — the bounded search could return spurious rotation
  (up to ±4°) and 1.03× scale for pure-translation frames. Non-trivial
  (θ, s) candidates must now beat the translation-only baseline by ≥0.05
  NCC to be adopted; known-perturbation verification still recovers all
  true rotation/scale/translation cases

### Improved
- **Depth-map dialog recomputes automatically when switching between
  second-scale methods** (matches the auto-compute on open); slow methods
  keep the explicit Compute button
- **Environment dialog**: SciPy detection added; dependency summary now
  complete (SciPy for DCT; Guided Filter and OpenFocus A/B/C need nothing
  extra)
- **Help dialog**: descriptions for the OpenFocus A/B/C methods (were missing from the render-methods help)
- README/PyPI metadata and manuals updated for the eight-algorithm,
  dropdown-based present

## [v1.48] — 2026-10-14

### Fixed
- Test-only: the depth-dialog "switch recomputes" test raced the first
  worker's teardown and went red on both CI platforms (v1.47's shipped
  binaries are unaffected — the feature itself works). The test now waits
  for the worker to finish before switching

## [v1.47] — 2026-10-14

### Improved
- **Depth-map dialog: switching between second-scale methods now recomputes
  automatically**, matching the auto-compute-on-open behaviour. Slow
  methods (DTCWT, StackMFF-V4) still wait for an explicit Compute, and a
  running computation is never interrupted by a switch

## [v1.46] — 2026-10-14

### Changed — variance window default for the OpenFocus family
- OpenFocus A/B/C now default to a variance window of radius 5 (kernel 11,
  previously 3/7), and the family's slider range is capped at radius 10
  (kernel 21); other algorithms keep 1–51. Fused output is insensitive to
  the window, so this mainly sharpens depth-map labels.
- The depth-map dialog's kernel line and the main-window slider label
  follow the new default automatically.

### Docs
- User manuals (EN/ZH): the fusion-methods chapter covers all eight
  algorithms plus alignment-only, the dropdown-based selection flow, and
  an updated method list; the depth-map chapter reflects the
  index-deciding-only method list

## [v1.45] — 2026-10-14

### Fixed
- **Batch jobs with "Alignment only (no fusion)" crashed**: the fusion
  string `'none'` was handed straight to the fusion constructor. Batch now
  skips the fusion step and always saves the aligned frames for that mode
  (otherwise the job would produce no output at all), and the batch
  options panel shows the localized method name

## [v1.44] — 2026-10-14

### Changed — consistency sweep: depth maps, ordering, parameter semantics
- **Depth maps now list only index-deciding methods** (DCT, DTCWT,
  GFG-FGF, StackMFF-V4, OpenFocus B/C). Weighted-average fusions
  (Guided Filter, OpenFocus A) have no per-pixel decision, so offering a
  depth map for them was misleading — removed from the dialog and the
  CLI (`--depth-map` with those methods now explains why it is
  unavailable). The dialog order matches the fusion dropdown, and the
  dialog opens on the current fusion method when it has a depth map
- **The kernel slider states what it means per algorithm**: the label now
  reads Guided-filter radius / DCT median kernel / GFG initial kernel /
  Variance window (px) and switches with the method — same slider, but
  no more guessing what the number does. The depth-map dialog shows the
  same per-method kernel line
- **Compare-All follows the fusion-dropdown order** (StackMFF-V4 before
  the OpenFocus family, was appended last), and the compare progress /
  output-list tags / info lines use the localized method names instead
  of hardcoded English

### Fixed
- **Real-window construction depended on an unwired attribute**: the new
  per-algorithm kernel label referenced `window.lbl_kernel`, which main
  never assigned — the app failed to start (tests passed because their
  stub windows define the attribute). The label is now wired like every
  other control

## [v1.43] — 2026-10-13

### Fixed — the OpenFocus alignment actually failed on real stacks (root cause)
- **`cv2.phaseCorrelate` mutates its input arrays** in the bundled OpenCV
  build: the reference frame silently degraded frame over frame, so every
  estimate after the first few was computed against a corrupted reference —
  alignment "did not align". All call sites now pass copies; a regression
  test pins input immutability
- The alignment model was translation-only. Rewritten as a bounded
  **similarity transform** via a bounded grid search (rotation
  ±8°, scale 0.95–1.05) scored by overlap NCC (the phase-correlation
  response does not discriminate rotation), with Hann-windowed phase
  correlation for the sub-pixel residual translation; defocused /
  weak-texture frames fall back to chaining against the previous frame
  (adjacent frames blur alike); a motion dead zone keeps fixed-rig stacks
  untouched (no more sub-pixel noise warps). Verified on known
  perturbations of a real frame: shift 40→6.3 MAE, rotation 2.5° 23→2.3,
  scale 1.06 21→5.4, defocus+shift 33→14.2; the fixed-rig kitchen stack
  estimates ≤0.09px per frame and stays identity. Cost: ~0.1–0.3s/frame
  (was milliseconds, but wrong)

### Restored — alignment-only output
- The fusion dropdown gains **"Alignment only (no fusion)"**: registers
  the stack and shows the aligned frames in the output list. This is the
  capability the old radio group had (all radios unchecked) that the
  v1.41 dropdown accidentally removed

### Changed
- *Quick preview* and *Remove brightness drift* now share one row
- **Depth maps for OpenFocus A/B/C are three different maps**, each
  mirroring its pipeline: A = variance-weighted frame centroid
  (continuous, with the +1 last-frame prior), B = window-variance argmax
  (the hard pick), C = finest Laplacian-band energy
  argmax. Previously all three showed B's map — a real defect, not a
  display quirk

## [v1.42] — 2026-10-13

### Added — dust map (flat-field correction) and stack-order control
- **Dust map / flat-field correction** (Tools → Dust Map, CLI `--dust-map`):
  one defocused shot of a blank/white area records the static gain field
  of the optics; the field is divided out of every frame **before
  registration** (dust lives in sensor coordinates — correcting after the
  warp would smear it). Removes dust specks and vignetting together,
  16-bit safe, gain clipped to [0.5, 2] so dead pixels cannot amplify
  noise. The dialog previews the gain heatmap plus a before/after of the
  first frame, takes the white shot from a file or from a stack frame,
  and applying is undoable with alignment caches invalidated
- **Stack order for the OpenFocus family** (CLI `--sort asc|desc|off`,
  GUI "Reverse stack order" checkbox): a far-to-near sweep can be
  reversed so the base-reference end, A's last-frame prior and the
  depth-map labels anchor to the intended end. Default `asc` keeps the
  file order

## [v1.41] — 2026-10-13

### Changed — algorithm selection is now dropdown, single-choice
UI feedback round on the v1.39 panel layout:
- **Fusion method is a dropdown** (was 8 radio buttons): exactly one method
  is always selected — same single-choice semantics as the CLI's `-m`
- **Alignment is a dropdown too** (was three combinable checkboxes):
  `No alignment / Homography / ECC / OpenFocus (fast)` — one registration
  method per render. The old chain (OpenFocus → ECC/Homography refinement)
  is gone; pick ECC or Homography when you need sub-pixel work
- **"Remove brightness drift" moved out of the fusion group** — it is a
  post-processing switch shared by every method, so it now lives next to
  *Quick preview* (still off by default)
- Render/batch/export/batch-dialog/project files all read the selection
  through `window.current_fusion_method()` / `current_alignment_method()`;
  `.ofproj` files saved by v1.39/v1.40 migrate (old checkbox pair → the
  single closest alignment method)

### Fixed
- **Default export filenames said "None" for OpenFocus A/B/C** results
  (the filename mapper predated the new methods); now tagged
  OpenFocusA/OpenFocusB/OpenFocusC, and alignment shows the single choice
- Registration help dialog still described the removed
  "enable both to chain" behaviour and omitted the OpenFocus method

### Added — depth maps cover the OpenFocus methods
- The depth-map feature now offers **openfocus_a/b/c** (dialog + core):
  their measure is the window local variance, with the kernel
  slider as the variance window — the map now mirrors what those fusion
  methods actually decide per pixel. Fast (auto-computed on open like
  the other second-scale measures)

## [v1.40] — 2026-10-13

### Fixed — three defects in the OpenFocus ports
- **OpenFocus - A crashed (or silently garbled) grayscale stacks**: the
  weighted-average loop broadcast a 2-D (h,w) frame against (h,w,1)
  weights — non-square stacks raised ValueError, square stacks produced a
  wrong (h,w,w) array. B/C already supported 2-D; A now does too
- **OpenFocus - B corrupted stacks deeper than 256 frames**: the depth map
  was cast to uint8 before the median filter, clipping index 259 (say) to
  255 — microscopy stacks of hundreds of frames silently picked the wrong
  source pixels. Depth smoothing now stays float32 (bit-identical output
  for ≤256-frame stacks)
- **OpenFocus - C decision rule was corrected**: the shipped soft-normalized
  blend (σ=1 weights, nearest-neighbour expand) was replaced by a per-band
  max-pick (σ=3 weights, bicubic ×2 + σ0.6 expand, coarsest band = last
  frame), which gives the intended local-contrast behaviour

### Tests
- Added a >256-frame depth-index regression in `tests/test_openfocus_ab.py`

## [v1.39] — 2026-10-13

### Added — the OpenFocus A/B/C algorithm family
Three additional fusion methods:
- **OpenFocus - A** (variance-weighted average): window-variance weights
  smoothed for a stable result, with a +1 last-frame prior so flat regions
  degrade to the last frame
- **OpenFocus - B** (variance depth-map pick): two-pass
  argmax(variance) → median+Gaussian depth smoothing → hard pixel pick;
  tie-break takes the first frame — no halos on smooth surfaces
- **OpenFocus - C** (Laplacian pyramid): per-band energy blend with the
  coarsest band taken from the last frame; boosts local contrast
- **Remove brightness drift** (off by default): unified post-fusion base
  correction `out += LP(I_base) − LP(out)` (σ=32) matching the last or
  first frame — removes exposure/brightness drift across the stack
  (essential for time-lapse); exposed as a checkbox, CLI `--base-frame`,
  and honoured by tiled fusion and batch jobs
- **OpenFocus alignment** (fast, checkable alongside ECC/Homography):
  bounded phase correlation with a Hann window and a 0.05 confidence gate
  (weak-texture frames report no shift instead of a spurious peak),
  low-frequency brightness equalization per frame, and automatic crop to
  the valid intersection; milliseconds per frame, also in the CLI
  (`-a openfocus`) and batch (chains before ECC/Homography when combined)
- The three methods join Compare-All, the kernel slider (as the variance
  window; output is insensitive to it), batch jobs and the four-language UI

## [v1.38] — 2026-10-08

### Fixed
- **Loading any stack crashed with "Error: name 'Qt' is not defined"** (the
  v1.37 per-frame checkboxes referenced Qt without importing it in
  `source_manager`). Regression caught by a user one click into v1.37 —
  "Load Demo Stack" was enough. A regression test now drives the real
  `update_file_list` path (checkbox states, position tags, drag-reorder
  mapping).

## [v1.37] — 2026-10-08

### Added
- **Undo / Redo (Ctrl+Z / Ctrl+Y)** for every stack mutation — rotate, flip,
  resize, frame deletion and drag-reorder are all reversible now (20-step
  history; the per-frame exclusion set travels with it).
- **Per-frame enable/disable**: untick a frame in the source list and it is
  excluded from registration and fusion (checkbox + strike-through in the
  list; at least two frames must stay included). The perfect way to drop one
  misaligned/wrong-exposure frame without deleting it.
- **Drag to reorder the stack** in the source list — the new order is the
  fusion order.
- **Recent Projects** (File → Open Recent Project) with the same dedupe/cap/
  clear behaviour as recent stacks.
- **Keyboard shortcuts** for the panel actions that had no menu entry:
  Ctrl+R render, Ctrl+Shift+R compare all, Ctrl+Shift+B batch, Ctrl+M depth
  map, Ctrl+E wipe compare.
- **Update integrity**: the one-click update now verifies the downloaded
  portable zip against the SHA-256 digest GitHub publishes for the release
  asset; a mismatched/truncated file is deleted and the update fails loudly
  instead of swapping in unverified bytes. (Releases without a published
  digest skip the check, never fake it.)
- **CLI engineering** (scripted pipelines): `--dry-run` (validate + print the
  plan, fuse nothing), `--resume` (batch: skip folders whose output already
  exists, so a failed batch continues where it stopped), `--json FILE`
  (machine-readable result summary), `--json-progress` (one NDJSON progress
  object per step) and `--config FILE` (per-folder parameter overrides, e.g.
  `{"stackB": {"method": "dct", "kernel": 9}}`).
- **Golden-image regression tests**: fusing the committed demo stack is
  compared against a committed baseline (tolerant float thresholds), so the
  DCT-seam/black-output class of regression cannot return unnoticed, plus a
  determinism test (same input → byte-identical output).

### Fixed
- **Linux CI**: the one-click-update end-to-end test now pins the platform it
  simulates (the v1.36 self-update guards refused the hand-off on
  non-Windows runners), the AI tiling test skips cleanly without torch, and
  the update-HTTP test server is threaded so a client that hangs up cannot
  stall `shutdown()` into the 90 s CI timeout.
- `core/registration.py` no longer rebinds `sys.stdout` at import time — the
  module-level wrapper broke pytest's terminal output on redirected runs
  (the reason the ubuntu failure printed no details).

## [v1.36] — 2026-10-07

### Changed — background updates, one-click restart
- **Updates now download in the background while you work** — no modal
  window, cancellable from the status bar, and the staged build stays ready
  so "update" is instant and works offline. Settings → *Download Updates
  Automatically* turns it off.
- **Update and restart reopens your work**: the app snapshots the session
  (or the project file you had open) before quitting, and the relaunched
  build restores it silently — no crash-recovery prompt, no re-importing
  the stack. The Help menu gains *Update to vX and Restart* as soon as a
  build is staged.
- **The update no longer flashes console windows or hangs.** The swap script
  ran under `DETACHED_PROCESS`, so every `timeout`/`tasklist` it spawned
  allocated its own console window (the burst of black boxes), while
  robocopy used its defaults — `/R:1000000 /W:30` — which turned one locked
  binary into a silent multi-hour stall that never restarted the app. It now
  runs under `CREATE_NO_WINDOW`, waits on the *process id* (a stray second
  instance no longer confuses it), bounds retries (`/R:2 /W:1`), hides the
  elevation prompt's console, and writes an outcome file so a failed swap is
  reported on the next start instead of looking like a normal close.
- The download dialog's cancel button was an empty grey rectangle (Qt turns
  `cancelButtonText=""` into a blank button that cancelled nothing); it is a
  real, localized Cancel that stops the download and removes the `.part`.

### Fixed — review round on the v1.30–v1.35 features
- **Batch processing never started at all**: `batch_manager` used `trans`
  without importing it, so clicking Start raised a `NameError` after the dialog
  had already closed — no batch, no message. Its completion/error texts are
  localized now too.
- **"Save aligned stack" could overwrite the source frames** when the output
  folder was the source folder and the format matched (the registered copies
  replaced the originals, irreversibly); those writes now get a `_registered`
  suffix.
- **Two stacks with the same folder name silently overwrote each other** in
  batch mode's custom output folder; the second output is suffixed instead, and
  a folder that produced no file is reported as a failure rather than counted
  as "successfully processed".
- **A render finishing after the stack changed is discarded** instead of being
  published and exported as frames of the previous stack under the new stack's
  filenames.
- **DCT tiled fusion punched black seams** into the output whenever the tile
  size was not a multiple of 8 (tiles were trimmed and the uncovered strips
  stayed zero); tile results are now resized back to the tile footprint.
- **A BGRA (alpha) stack crashed tiled fusion** with a broadcast error; alpha
  is dropped before fusion, as the non-tiled path already did.
- **Cancel is honoured**: a non-tiled fusion that finishes after "Cancel render"
  no longer reports success, and per-tile calls no longer spawn a nested thread
  pool per tile (thread oversubscription on high-core machines).
- The scale-bar dialog's preview now uses the same calibration rule as the
  export (a manual µm/px wins), honours the "Enable scale bar" checkbox, and
  scales the bar with the thumbnail — a 4000 px image used to be previewed with
  a 10×-too-short bar.
- Batch output now uses that same calibration rule, so a stack whose metadata
  is wrong gets the same bar in batch mode as in a normal save.
- The StackMFF-V4 option stays greyed out after a render/batch on machines
  without torch (it was blanket re-enabled by the control-restore paths).
- Opening a project re-syncs the kernel control with the restored method.
- The magnifier no longer keeps a stuck "panning" state when the user
  right-clicks inside an ROI, and the zoom indicator connects its handler once.
- Depth maps: the dialog refuses a second compute while one runs (a second
  worker could abort the process at close), and a malformed stored colour scheme
  no longer makes the dialog impossible to open.
- A crash/cancel in a background stack load no longer leaves the ROI toggle
  visually pressed, and the status bar reports what actually happened.
- Message boxes opened from a controller now follow the dark/light theme like
  every other dialog.
- Character-designating cleanup: `utils.validators.crop_roi`'s error path
  referenced an undefined name, and the StackMFF-V4 model no longer downloads
  22 MB of ImageNet weights that its checkpoint immediately overwrites.

### Fixed — update flow hardening (second pass)
- **A partially extracted staging folder is no longer accepted as a build**:
  staging is only usable once extraction finished (a marker file), and an
  interrupted/failed extraction is deleted instead of being offered as
  "restart to update".
- A refused "update now" click no longer arms auto-apply, so a running
  background download cannot silently restart the app later.
- Clicking the one-click button when a build is *already* staged applies it
  immediately (it used to just flip the state and do nothing).
- A `%` in the temp or install path no longer mangles the generated update
  script (cmd expands `%` inside quotes — it is escaped now).
- macOS swaps record their outcome like Windows ones, so a failed update is
  reported on the next start instead of looking like a normal restart.
- A stale sentinel from an interrupted attempt can no longer turn a failed copy
  into a reported success.
- Source runs (not frozen) never offer to self-update — the apply path used to
  be reachable there, where the "install dir" is the repository.
- A quiet update check no longer leaves the manager stuck in "checking" (which
  hid an already-staged build for the session).
- The session restore after an update only restores what validates, keeps the
  command-line arguments when there is nothing to restore, and no longer claims
  a restore that did not happen or points the project path at a stale file.
- Declining the quit confirmation re-arms background update checks.
- The failed-update message no longer promises that the old version is intact
  (a failed robocopy can leave a mixed install).
- **Multi-page TIFF stacks no longer explode on restore**: projects and crash
  recovery recorded one entry per *page* pointing at the same container, and
  every entry was expanded into all pages again — a 40-page Z-stack came
  back as 1600 frames. Duplicate containers collapse to a single source.
- **16-bit results no longer white out in the depth-map overlay** (uint16
  data blended as if it were 0-255 and clipped).
- **Scale-bar calibration no longer leaks between stacks**, a manual µm/px now
  takes precedence over detected metadata, and printer resolution tags
  (72/300 dpi) are no longer mistaken for physical calibration.
- Depth maps: DTCWT now uses the fusion's own decomposition depth (4, was 3)
  and the dialog forwards the kernel size you set instead of always using 7.
- The stack-footprint tiling rule is neural-only again — classical algorithms
  were being tiled on deep stacks at ~3× the time for byte-identical output.
- CLI batch mode accepts a folder holding one multi-page TIFF Z-stack, and
  frame counting no longer decodes every page just to count it.
- The soak harness runs on any machine (`OPENFOCUS_SOAK_DIR`), and no longer
  crashes on a host without the author's photo folders.
- The test suite could serve stale values from a previous run (or, before the
  sandbox existed, the real user settings): the QSettings singleton caches in
  memory, so wiping the sandbox directory was not enough. It is now reset
  around every wipe.

### Removed
- `config.py` — dead since the fusion layer moved to keyword arguments; no
  module imported it (`FusionMethod`/`FusionOptions` and friends).

## [v1.35] — 2026-10-04

### Changed — smoother startup & import flow
- **Opening a folder from the command line / app icon no longer asks
  "how to import this folder?"** — one folder is one stack; the batch
  dialog is still one menu away for multi-stack jobs. Only the
  (meaningful) downsample prompt remains.
- **Re-opening the same folder reloads it** instead of appending a
  second copy (loading the same stack twice used to double the frame
  count).
- **Crash recovery and command-line files are now mutually exclusive**:
  accepting the recovery prompt restores your last workspace and any
  command-line folder is skipped (previously both ran, appending the
  same stack onto the recovered one).

## [v1.34] — 2026-10-03

### Fixed (GUI visual audit round)
- **Every string/float preference silently reverted on startup** (since
  v1.18): the settings loader passed the type *name* ("str"/"float")
  where a callable was expected, the resulting TypeError was swallowed
  and the default returned — the dark/light theme choice, scale-bar
  position/color and the manual µm/px calibration never survived a
  restart. Fixed plus regression tests.
- **Light theme was unreadable when started in light mode** (also since
  v1.18): the theme was applied before the UI was built, so stripping
  the controls' inline dark styles was a no-op and every widget created
  afterwards re-applied its dark inline style over the app-level light
  stylesheet — white text on white panels. Theme application now runs
  after the UI is constructed (runtime switching was unaffected).
  Verified with real-app screenshots in both themes.


Second multi-domain review round (concurrency / memory / file-IO /
robustness / UI-i18n), all findings fixed:

### Fixed — crashes & data loss
- **Japanese and Spanish language packs were completely dead** since
  v1.33 (a misplaced patch left `locales_extra.py` with a syntax error;
  the silent `except: pass` in the merge hid it and the i18n tests —
  which iterate the merged dict — stayed green). File reconstructed,
  merge failures now log loudly, and a regression test imports the pack
  directly and asserts ja/es made it into the translations.
- Double-clicking Render could re-enter `start_render` through its
  `processEvents` calls, drop the first running worker and abort the
  process (QThread destroyed while running). Re-entry is now blocked
  while the method is executing; the cancel affordance is preserved.
- A second update flow overwrote `_update_download_worker` while its
  download was still running (same QThread abort); both entry points
  now refuse with a notice.
- Depth-map workers orphaned by closing the dialog were invisible to
  the shutdown prompt — quitting mid-computation aborted at exit. They
  now count as in-flight work and are drained on close.
- **Burning a scale bar into 16-bit output crashed** (`TypeError` from
  PIL): the bar is now drawn on an 8-bit rendition and lifted back at
  full depth (exact ×257 mapping), preserving the bit depth.
- **Multi-page TIFF sessions could not reopen their projects** (synthetic
  `X_page_NNN.tif` names never resolve to files) — which also silently
  disabled crash recovery for those sessions. Frame names now map back
  to the container TIFF.
- Projects and recovery snapshots are written atomically
  (temp + `os.replace`); a crash mid-snapshot used to destroy the file
  recovery depends on.

### Fixed — correctness
- EXIF-preserving WebP export silently re-encoded losslessly-encoded
  pixels (Pillow's WebP default is lossy); the embed now forces
  `lossless=True` for WebP.
- Multi-page TIFF export failed whenever %TEMP% sits on another drive
  (os.replace cannot cross volumes) or is non-ASCII: the temp file now
  lives in the destination directory with an imencode+tofile fallback.
- The CLI read images with raw `cv2.imread`, failing every non-ASCII
  path on Windows; it now uses the same imdecode/np.fromfile path as
  the GUI (end-to-end verified on a Chinese-path stack).
- Depth maps fed a raw uint16 stack into the AI model with values up to
  257; inputs are normalized at entry like the fusion pipeline. Batch
  mode rejects an explicit `--depth-map` path (it would overwrite the
  same file per stack), `--depth-map` now follows `--kernel`, and its
  parent directory is created.
- Malformed OME `PhysicalSizeX` (e.g. "1.2.3") no longer aborts stack
  loading with a ValueError.
- Truncated downloads are no longer promoted: the received size must
  match Content-Length, and failed `.part` files are removed instead of
  piling up in %TEMP%.
- The one-click updater now also writes the success sentinel after an
  unelevated copy (a writable install used to leak the ~1 GB staging
  folder and the zip on every update), cleans the sentinel itself, and
  falls back to an ANSI-codepage script when 8.3 short paths cannot
  make CJK directories ASCII (previously: silent death after the 350 MB
  download); script-generation failures now surface as a dialog.
- `crop_roi` rejected out-of-bounds ROIs with zero-sized arrays instead
  of a clear error; the model cache now keys on the weights path.

### Improved — memory & performance
- The three classical depth-map measures no longer materialize an
  n×H×W float32 activity stack (3.8 GB on a 40×6K×4K stack); they keep
  a streaming per-pixel best.
- Tiling no longer generates duplicate clamped tiles (up to 4× wasted
  AI inference on exact-fit stacks); the AI budget now counts padded
  (128-aligned) tile area, and directory-input fusion honors the stack
  footprint rule like list input.
- Full-resolution frame pixmaps are evicted beyond current±1 (browsing
  a 40×6K×4K stack used to retain ~2.9 GB); the AI path drops redundant
  whole-stack gray/color copies; 16-bit batch jobs free the original
  stack during fusion when aligned frames aren't exported.
- Batch cancellation now reaches inside registration and fusion
  (previously only checked between stacks, so a "cancelled" job kept
  both thread pools busy for minutes); ROI alignment got a cooperative
  cancel so app shutdown no longer `terminate()`s into ECC's native
  code.

### Improved — UI
- The depth-map and scale-bar dialogs now style their controls in dark
  mode (buttons/combos/spins were rendering as native light widgets);
  the Wipe canvas follows the light theme; the custom-scheme dialog has
  a default button; the default scheme name is localized.

Suite: 189 tests (9 new regressions from this round).


### Fixed
- **Closing the depth-map dialog during an AI computation could abort the
  whole process**: the dialog (and with it the running QThread) was
  destroyed when the user closed it mid-inference. The worker is now
  detached on close, cancelled, and self-cleans when it finishes.
- DCT depth maps came back cropped to a multiple of the 8 px block grid
  (unlike every other method) — silently failing the overlay shape guard
  and exporting a smaller-than-stack image. All depth maps are now full
  stack size.
- A typo in `--depth-colormap` only surfaced after the entire fusion had
  run; the value is now validated up front with a clear usage error.
- The AI depth-map memory budget was duplicated as a literal (drift risk
  against the fusion-side constant); it now imports the single source.
- `ui.right_panel` imported the help dialogs at module level, making
  `import dialogs.*` from any other entry order fail with a circular
  import; those imports are now made at click time.
- The test suite could read the developer's real user settings: the
  shared QApplication fixture now sandboxes QSettings *before* the
  singleton can be created, and keeps the app alive for the session.

## [v1.33] — 2026-10-02

### Added
- **Depth maps (focus-position maps) with customizable pseudo-color**
  — Tools → Depth Map… computes, per pixel, which frame of the stack is
  in focus, using the selected fusion method's own activity measure
  (guided filter saliency, DCT block variance, GFG-FGF's guided AFM,
  DTCWT high-pass energy, or the AI model's own focus indices — all five
  methods supported). Shown pseudo-colored with a frame legend and
  customizable live: 15 built-in scientific palettes (Turbo, Viridis,
  Magma, …) plus user-defined schemes built from any number of color
  stops (persisted between sessions); invert, gamma and edge-aware
  smoothing; and an overlay-on-fused-result mode with adjustable opacity
  for checking where each frame won. Exports a colorized image
  (PNG/JPEG/TIFF/BMP) or the raw 16-bit index map at full precision.
  Background computation with progress and cancellation; the AI path
  reuses the memory-safe tiling budget from v1.32. CLI: `--depth-map
  [path]` and `--depth-colormap`. Localized in EN/ZH/JA/ES.
- New modules `core/depth_map.py` (measures) and `utils/colormap.py`
  (LUTs); 23 new tests (suite at 176).

### Fixed
- The ubuntu CI suite hung forever in the one-click-update end-to-end
  test: staging verification only accepted the platform-specific entry
  (`OpenFocus.exe` on Windows, bare `OpenFocus` elsewhere), so a Windows
  zip unpacked on Linux failed and the failure path popped a modal
  warning box that nothing can dismiss under the offscreen Qt platform.
  Verification now accepts `OpenFocus.exe` on every platform, the test
  records warnings instead of popping modals, and CI runs with
  pytest-timeout (90 s) so any future stall dumps its stack instead of
  hanging silently.
- Tiled fusion degenerated to one tile per pixel when the tile size was
  set below twice the overlap (step → 1 px, effectively an infinite
  loop); the overlap is now clamped to half the tile size, and the AI
  depth-map path skips tiling entirely when the whole stack fits the
  memory budget in one model call.

## [v1.32] — 2026-09-30

### Fixed
- **Deep-stack OOM in the AI fusion path** (found by the final soak test
  on a real 120-frame stack, two distinct bugs):
  1. The tiling decision compared only the per-frame size against the
     threshold, so a deep stack of sub-threshold frames (40 × 1783 × 1637)
     skipped tiling entirely and the network requested a ~7.6 GB
     convolution allocation. Tiling now also engages on the **total stack
     footprint** (`frames × H × W × bytes`).
  2. Even tiled, StackMFF-V4 packed every frame of every tile in the batch
     into one model call — 2 tiles × 120 frames = 240 images → a single
     16 GB allocation. Tiles and batch size now shrink automatically with
     stack depth so each model call stays within a measured memory budget
     (`_stackmffv4_effective_tiling`), and tiles are 128-aligned because
     the network downsamples ÷128 in total (an 832 px tile returned a
     768 px focus map and crashed the pixel gather). Non-128 inputs are
     additionally resized back defensively.

### Added
- `tools/soak_test.py`: rerunnable soak harness — wall time and memory
  across real 40-frame / 36 MP 24-frame / synthetic 120-frame stacks,
  every algorithm, ECC registration, 16-bit variants and a scale-bar +
  multi-page-TIFF round-trip, with per-case output sanity checks and
  `--only` filtering. 11 regression tests guard both fixes.
- `docs/PERFORMANCE.md`: measured throughput/memory reference and
  practical guidance for deep stacks; linked from the README and both
  user manuals.

## [v1.31] — 2026-09-30

### Added
- **Scale bar for publication figures** (microscopy-ready): pixel size
  (µm/px) is auto-detected from TIFF metadata — ImageJ's `unit=micron`
  convention, OME-TIFF's `PhysicalSizeX` XML and standard cm/inch
  resolution tags — with a manual fallback remembered between sessions.
  Settings → Scale Bar… configures the bar with a live preview
  (position, color, enable). When enabled, every export burns a
  publication-grade bar into the pixels: a 1-2-5 nice length spanning
  ~12% of the image width, stroked text readable on any background,
  auto inverse color. Applied to single saves, folder-stack saves,
  multi-page TIFF, GIF export, export-all, batch processing (each stack
  uses its own detected calibration) and the CLI (`--scale-bar`,
  `--scale-um`). Project files and crash recovery carry the calibration

## [v1.30] — 2026-09-30

### Added
- **Multi-page TIFF end to end**: Z-stacks exported by microscopy
  software (ZEN, NIS-Elements, ImageJ) as a single multi-page TIFF now
  load with every page becoming a frame (previously only page 0 was
  read and the rest silently dropped). File → Save Stack → Save as
  Multi-page TIFF writes a whole stack back into one file; 16-bit depth
  and non-ASCII paths preserved on both sides (unicode-safe via
  imdecodemulti/imwritemulti temp-file dance)
- **Crash auto-recovery**: a session snapshot (.ofproj) is rewritten
  after every stack load and finished render into a recovery slot next
  to the user settings; a live-lock file distinguishes clean exits from
  crashes. On the next start after a crash OpenFocus offers one-click
  "Restore Session" (snapshot validation skips entries whose source
  files have moved). Portable installs keep recovery data beside the exe

## [v1.29] — 2026-09-30

### Added
- **Citable releases**: CITATION.cff in the repo root gives every visitor
  a one-click "Cite this repository" button (APA/BibTeX/RIS export);
  releases are archived on Zenodo with versioned DOIs (metadata curated
  via .zenodo.json); README gained a Citing OpenFocus section with a
  software BibTeX entry

## [v1.28] — 2026-09-30

### Added
- **PyPI package `openfocus`** (https://pypi.org/project/openfocus/):
  the full registration + fusion pipeline as a multi-platform CLI
  (`pip install openfocus`; `openfocus[ai]` adds StackMFF-V4 with the
  shipped weights, `openfocus[heic]` iPhone input). No GUI stack needed —
  core/utils import chains are now PyQt6-optional with guarded fallbacks

### Fixed (seven-domain code review, 35 confirmed findings)
- **ECC registration composed pair transforms in reversed order** — frame
  3+ of every rotation/scale stack stayed misaligned; verified decisively
  on a synthetic chain (residual 2.86 fixed vs 7.09 broken)
- CuPy warp branch applied the inverse of the CPU matrix; SIFT wrapped
  CLI 16-bit floats mod 256; ECC uint16 normalization off by 256x; DCT
  non-multiple-of-8 tiles left black edges; GFF/GFG-FGF float
  accumulation was thread-completion-order dependent (nondeterministic)
- Stack-load/update workers never shut down on window close (process
  abort); ROI alignment ran over the live frame list with no stale guard;
  update check wrote QSettings from its daemon thread; slow loads could
  replace a drag-drop-swapped stack
- clicked(bool) fed False into start_render forcing fusion on
  registration-only renders; compare-all chain timer untracked; two early
  returns left compare mode armed with the UI locked; quick-preview and
  batch restores broke in-flight comparisons; language switch reset the
  cancel button mid-render
- cv2.imwrite mojibaked non-ASCII (CJK) output filenames; the Windows
  update script died on non-ASCII %TEMP% paths; a declined UAC destroyed
  the update rollback; the macOS swap could delete the only good bundle;
  downloads now use .part + atomic promote; install-dir writability is
  probed before the 350 MB download; .ofproj numerics sanitized
- Dark theme never cleared the app-level light stylesheet; theme menu not
  retranslated with data-driven check state; batch progress dialog, panel
  titles, DurationDialog buttons and ROI tooltip localized (4 languages)
- CI fails when APP_VERSION mismatches the tag; concurrency group stops
  two runs racing one release; contents:write scoped to the release job

## [v1.27] — 2026-09-29

### Fixed
- **16-bit stacks rendered as a black or blown-out image**: the fusion
  back-ends were handed raw 0-65535 data and clipped it to white or black.
  The bit depth is now carried end to end - loader, registration, all five
  fusion algorithms and the PNG/TIFF export - so a 16-bit stack fuses into
  a 16-bit result instead of an 8-bit collapse. 8-bit stacks are unchanged
- **Help -> Check for Updates -> "Update and Restart" did nothing**: the
  click raised `NameError` before the download even started, and the global
  exception hook swallowed it. The whole path is now functional: the staged
  build lives in the user-writable temp folder (an install under Program
  Files used to fail before the swap could be offered), the Windows swap
  script waits for the app to actually exit instead of a fixed two seconds,
  and the elevation retry no longer loops through repeated UAC prompts
- **Update dialog was unusable without a packaged build**: the fallback
  "Download and Install" path crashed on a missing `QProgressDialog`
  import, and the installer URL was never passed to it. Apple Silicon now
  picks only its own architecture's build instead of a possibly
  unlaunchable one
- **Tall or wide stacks crashed tiled fusion** (e.g. 5000x1000): a tile
  could start at a negative offset whenever one image axis was shorter
  than the tile size, producing empty crops and a broadcast error
- **Tiled fusion kept every tile result in memory** until the whole stack
  finished; tiles are now accumulated and released as they complete, and
  cancelling stops the tile loop instead of waiting for it to drain
- **Silent partial renders**: a per-tile failure was printed and ignored,
  so the app happily exported an incomplete image; it now fails loudly
- **Closing the window during a render threw the result away without a
  word**; it now asks first
- **Two controls kept their old language**: switching language relabels
  most of the interface, but the Compare All button and the Quick Preview
  checkbox (together with their tooltips) were never retranslated
- **Japanese and Spanish were missing the self-update strings**, showing
  raw English button names; the four language packs are now kept in sync by
  a test
- **DCT fusion crashed on stacks of 256 or more frames**, and could pick a
  truncated frame index (the 300th frame became the 44th) on the frames it
  did survive; both are fixed and a long stack now reproduces its sharp
  frame exactly
- **Grayscale and BGRA stacks crashed or came out black**: guided filter
  raised on a single-channel stack, GFG-FGF raised on grayscale and turned
  BGRA into an all-black image by filtering the alpha channel. Both now
  return the same result as the equivalent BGR stack
- **HEIC/HEIF photos were silently dropped** instead of loading: the Pillow
  fallback the loader called for did not exist, and the failure was
  swallowed per file. Every entry point now falls back to Pillow, keeping
  16-bit depth, and reports a file it truly cannot read
- **Batch processing ignored 16-bit depth**: the multi-folder branch of the
  batch worker bypassed the bit-depth contract fixed above, so batch runs
  of a 16-bit stack still came out as 8-bit (or over-exposed)
- **Exported GIFs played at the wrong speed**: the frame duration was
  passed in seconds to a millisecond argument, so each frame lasted about
  zero milliseconds
- **Opening a folder whose images were not all named with numbers failed**
  with `TypeError: '<' not supported between instances of 'int' and 'str'`
  while sorting the file list for alignment
- **Quick preview and ROI renders poisoned the alignment**: they run on
  downscaled or cropped copies, yet published those copies as the
  full-resolution aligned stack and wrote them into the on-disk registration
  cache. The next render then fused frames that never came from the images
  the window was showing. An alignment is published only when it still
  belongs to the stack on screen
- **A failed or cancelled render left the draft flag set**, so the following
  successful render was treated as a throwaway preview and its result never
  appeared; every exit path now clears it
- **Compare All could not be stopped**: clicking it again while it ran did
  nothing. It now cancels the run and re-enables the controls even when the
  click lands between two queued renders
- **Deleting a frame removed the wrong ones**: the filename list was aliased
  into the frame list, so one deletion dropped two frames and left the
  remaining names pointing at the wrong images
- **A stack loaded at reduced size was remembered as full size**: loading a
  folder at 50% decoded every frame at 50% but recorded the scale as 100%,
  so any reload silently decoded the whole folder at full resolution (the
  memory spike the down-sample was meant to avoid) and keyed the
  registration cache on the wrong scale
- **Repeated downsampling shrank far below the chosen percentage**: the
  Resize dialog sized its output from the untouched base images but resized
  the *already reduced* ones, so 50% then 25% produced 12.5%, and asking for
  100% returned the degraded frames while reporting full resolution. Resizing
  now always starts from the best frames held and the slider cannot be set
  above the scale that was actually decoded
- **Batch jobs failed deep inside the run** when the output target was
  missing or unwritable - one opaque error per folder, after every frame had
  been fused. The target is probed with a real temporary file before the
  dialog closes (`os.access` reports success on read-only directories on
  Windows)
- **Clearing the stack left the ROI behind**: the rectangle and its tool
  button kept their state, so the next stack could be rendered against a
  crop region from the previous one
- **Project files could not reopen a moved stack**: they stored bare
  filenames, so a stack loaded from another directory - a moved folder, a
  network share, frames appended from a second folder - failed validation.
  Each frame's folder is now recorded and the resolver falls back to the
  project's own directory, which keeps older files readable
- **Opening a file from the command line or the macOS file-open event could
  miss it entirely**: `file:///C:/stack/f0.png` was reduced to `/C:/stack/…`
  by hand-stripping the scheme, and a folder name containing a literal `%`
  (e.g. `C:\stacks\100%`) was corrupted by percent-decoding
- **The sharpness curve was unreadable in the dark theme**: it picked its
  colours from the widget palette, which the QSS dark skin never updates, so
  dark grey text was drawn on the dark background

## [v1.26] — 2026-09-29

### Fixed
- **Windowed (no-console) builds crashed on any log line**: with no console
  attached `sys.stdout`/`sys.stderr` are `None` (or closed), so a single
  `print()` inside a render raised `AttributeError`/`ValueError` and killed
  the job. They are now routed to the null device at start-up and to a
  no-op writer when the packaged build reopens them
- **Version constant lagged the release**: `APP_VERSION` was still `1.25`
  when `v1.26` shipped, so the update check kept offering an update the
  user had just installed

## [v1.25] — 2026-09-29

### Fixed
- **Portable mode detection**: the portable marker is now resolved
  consistently, so a portable folder no longer falls back to registry
  storage (settings and recent files stayed put after the folder moved)
- **Render failures were silent**: failures inside the render worker are
  logged with a traceback instead of surfacing as a bare error box

## [v1.24] — 2026-09-28

### Added
- **One-click self-update**: Help → Check for Updates offers "Update and
  Restart" for packaged builds. It downloads the new portable build with
  progress, stages it, verifies the new executable, then quits the app -
  a detached script mirrors the staged files over the installation
  (automatic UAC elevation when Program Files is not writable), cleans up
  and relaunches OpenFocus. No manual reinstall needed
- **Download and Install** button in the update dialog (downloads the
  platform installer with a progress bar and launches it)
- **Theme menu fixes**: Settings -> Theme showed raw key names
  (menu_theme / theme_dark / theme_light) - translations restored
- Windows title bar now follows the theme when switching at runtime
- App icon edges cleaned up further

### Fixed
- **Check for Updates -> Download froze the app**: the download ran on a
  worker but its progress/completion callbacks touched the UI directly
  from that thread. Downloading now runs in a proper worker thread and
  updates the UI through queued signals
- **Update prompt offered an update users already had**: caused by the
  version constant lagging releases (fixed in v1.23); the Environment
  Info dialog now also shows the running version (OpenFocus vX.Y) so
  this is visible at a glance
- **Light theme readability**: the color mapping used chained string
  replaces that double-replaced already converted colors (menu text white
  on white); replaced with a single-pass regex mapping
- Downloading updates no longer touches UI widgets from the download
  thread (was a freeze/crash risk)

## [v1.23] — 2026-09-28

### Fixed
- **Version constant lagged releases**: APP_VERSION stayed one release
  behind (1.21 while v1.22 shipped), which made the daily update check
  offer an "update" users effectively already had. Release process now
  bumps the constant; this release moves it to 1.23

### Diagnostics
- Unhandled exceptions in any slot are now captured into the crash file
  instead of aborting silently (PyQt6 default), and render failures log
  the full traceback through the file logger

## [v1.22] — 2026-09-28

### Added
- **Portable mode**: when `OpenFocus.portable` sits next to the executable
  (the portable zip ships it), settings and logs are stored beside the app
  instead of the user profile — the installation travels on a USB stick
- **EXIF preservation**: source metadata is embedded into lossless exports
  (PNG/TIFF/WebP) automatically
- **HEIC/HEIF input**: iPhone photos load directly (via pillow-heif), with
  EXIF orientation applied
- **In-app update download**: Check for Updates can download the new
  installer directly (with progress) and launch it, in addition to the
  Releases-page link

### Changed
- requirements.txt now lists pillow-heif; HEIC support activates
  automatically when it is installed

## [v1.21] — 2026-09-28

### Added
- **Project files (.ofproj)**: File → Save Project / Save Project As /
  Open Project. Stores the exact source file list, load scale, all
  rendering settings and label configurations; opening one rebuilds the
  whole working session. Window title shows the open project
- **Built-in demo stack**: "Load Demo Stack" in the welcome dialog loads
  six bundled sample photos (from a real ring-shot stack) so new users can
  see their first fusion in seconds
- **Sharpness curve**: a per-frame focus-quality curve above the source
  navigation slider. Out-of-focus frames appear as dips with red markers;
  click anywhere on the curve to jump to that frame
- **Japanese and Spanish interfaces** with full translations
- **System language auto-detection** via QLocale (zh/ja/es/en), replacing
  the timezone heuristic (kept as fallback); the persisted choice still
  wins

## [v1.20] — 2026-09-23

### Changed
- **Light theme redesigned**: pure white background, light rounded cards,
  blue accents and dark-gray text — matching a modern clean look instead
  of the flat system-gray palette. The render button is a blue primary
  button in light mode

### Added
- **Theme choice in the welcome dialog**: first-launch users can pick
  dark or light right away (applies immediately, persists); theme buttons
  also appear in the welcome dialog when reopened

### Fixed
- Welcome dialog text was near-invisible (white text on white dialog) in
  both themes; dialogs now follow the active theme properly

## [v1.19] — 2026-09-23

### Fixed
- **Light theme readability**: the first light-theme attempt derived its
  colors with chained string replaces, which re-replaced already converted
  colors (menu text turned white on white) and never touched the dozens of
  inline dark stylesheets. Light mode now uses the native light palette
  with inline dark styles stripped while active (originals restored when
  switching back to dark), so every control is guaranteed readable
- **Settings -> Theme showed raw key names** (menu_theme / theme_dark /
  theme_light): the translation keys were lost in a failed edit and are
  now present in both languages
- The Windows title bar now follows the active theme when switching

## [v1.18] — 2026-09-23

### Added
- **Themes**: dark (default) and light, switchable from Settings → Theme
  and persisted; the native Windows title bar follows the theme; first-run
  users choose a theme inside the welcome dialog

### Fixed
- **Crash on Help → Check for Updates**: the icon enum was passed as the
  informative-text positional argument of the message-box helper;
  PyQt6 aborts the process on the resulting type error inside a slot
- **Welcome dialog was white-on-white**: dialogs now inherit the theme
  background (QDialog rule added to both themes)
- **App icon background is now transparent**: the off-white backdrop is
  flood-fill removed from the artwork and the multi-size ICO regenerated

## [v1.17] — 2026-09-22

### Added
- **Compare All Methods**: one click renders the stack once per available
  fusion method; every result lands in the output history tagged with its
  method name, ready to compare via Wipe (side B). The render button shows
  queue progress and doubles as a stop button; a failed method aborts the
  run
- **Windows dark title bar**: the native title bar now follows the dark
  theme (DWM immersive dark mode)
- **Export all results to a folder** in one action (output list context
  menu), 16-bit preserved for PNG/TIFF
- **First-run quick start guide** (Help → Quick Start Guide to reopen):
  a one-screen walkthrough of the core workflow
- **Remember last dialog directory** for open/save dialogs
- **WebP lossless export** (from v1.16 additions, listed here for release
  notes completeness)

## [v1.16] — 2026-09-22

### Added
- **WebP lossless export**: available in save dialogs, the output context
  menu's drag-out format and the CLI (OpenCV WebP encoder, quality 101 =
  lossless)
- **Render progress + completion alert**: tiled fusion now reports
  per-tile progress to the status bar with a rough ETA, and the taskbar
  icon flashes when a render finishes
- **Single-instance guard**: launching a second copy forwards its file
  arguments to the running instance (which raises its window and loads
  them) instead of opening a competing instance that would clobber shared
  settings
- **Restore last stack on startup** (Settings menu, default off)

### Fixed
- Tiled-fusion cancellation and progress callbacks were never forwarded
  from `fuse()` to the tiled back-end — mid-render cancel and progress
  reporting now actually work

## [v1.15] — 2026-09-22

### Changed
- **"StackMFF V4" is now branded "AI"** across the interface and help
  pages: the fusion method radio, availability messages, environment
  status, batch-size settings and their help texts (the underlying model
  is still StackMFF-V4; internal names unchanged)
- User manual updated to match the new naming

### Added
- Windows **installer** (Inno Setup wizard: install dir, shortcuts,
  uninstaller) and **macOS DMG** image are now built alongside the
  portable packages for every release
- New application icon (focus-stacking artwork) across the app, exe,
  installer and README

## [v1.14] — 2026-09-22

### Added
- **Cancellable renders**: clicking the render button while processing
  cancels cleanly at registration/fusion checkpoints — no result, no
  error dialog, UI restored with a status note
- **Asynchronous stack loading**: folder/video loading decodes on a
  background thread, keeping the window responsive on large stacks
- **Lazy display pixmaps**: full-resolution pixmaps render on first view
  instead of up-front for every frame (large stacks load faster and use
  hundreds of MB less)
- **Faster startup**: torch is now imported lazily on first StackMFF-V4
  use; measured `import main` drops from 1.9 s to 0.8 s on machines with
  torch installed

### Changed
- EXIF orientation is read from the in-memory file buffer instead of a
  second disk open

## [v1.13] — 2026-09-22

### Fixed
Review round on the v1.12 features — 15 issues found and fixed:
- **16-bit corruption in the wipe compare view**: raw uint16 frames were
  reinterpreted as RGB888; both sides now render through the display
  conversion (also fixes the registration-only preview render and the
  output-list thumbnails/icons)
- **Silent 16-bit data loss**: ECC registration on machines with CuPy
  truncated aligned 16-bit frames to uint8 (mod-256 wrap); the GPU path
  now preserves the source bit depth — and registration cache entries
  written from corrupted frames are invalidated by the new signature
- **Stale registration cache after rotate/flip/resize**: the cache
  signature now includes the frame shape, so orientation changes no
  longer serve pre-transform results; superseded cache folders are
  pruned automatically
- **Cache signature missed the load-time downsample**: loading the same
  folder at different downsample scales can no longer reuse the wrong
  cached alignment
- **Label colours near-invisible on 16-bit frames**: annotation colours
  are scaled into the 16-bit domain when drawing
- **Drag-out export silently produced nothing for 16-bit results into
  JPG**: now converts to 8-bit like the other non-16-bit formats
- **Update check rate limit never engaged**: the daily timestamp is now
  written when the silent check starts
- **EXIF orientation was skipped on the drag-drop and batch preload
  paths**: applied consistently on all three loaders
- **CLI batch overwrote stacks with duplicate folder names**: duplicate
  basenames are now rejected with a clear error; non-folder inputs are
  reported as skipped; `--output` together with `--output-dir` warns
- Removed a shadowed duplicate `load_from_folder` definition and a
  per-context-menu QActionGroup leak

## [v1.12] — 2026-09-22

### Added
- **16-bit end-to-end pipeline**: 16-bit PNG/TIFF inputs are detected
  automatically; fusion runs at full depth (input normalized to 0-1 float,
  output quantized back to uint16) and results can be saved as 16-bit
  PNG/TIFF. JPG/BMP exports convert to 8-bit automatically; on-screen
  display scales 16-bit correctly
- **Registration disk cache**: aligned frames are stored next to the source
  stack (`.openfocus_cache/`, keyed by file signatures + alignment options)
  so re-opening the same stack skips alignment; toggle via Settings →
  Registration Cache
- **Batch CLI**: `--output-dir` fuses every input folder, writing
  `<folder>.<ext>` per stack, with per-folder failure reporting
- **Window layout memory**: window geometry and splitter positions are
  restored on the next launch
- **Drag-out export format**: choose JPG/PNG/TIFF for results dragged out
  of the app (output list context menu)
- **Automatic update check**: once per day after launch, silent unless a
  newer release exists (rate-limited via QSettings)
- **EXIF orientation**: camera JPEG/TIFF files are rotated/flip-corrected
  on import

### Fixed
- Settings singleton: QSettings writes from short-lived instances could be
  lost before reaching disk

## [v1.11] — 2026-09-21

### Added
- **Quick preview**: optional draft render (longest side downscaled to
  1200 px) for fast parameter tuning; preview results are marked in the
  completion dialog and kept out of the output history and the
  full-resolution alignment cache
- **Update check** (Help → Check for Updates): compares the installed
  version against GitHub releases and offers a direct link to the
  download page
- **File logging**: rotating log files under the user's application-data
  directory (`Help → Open Logs Folder`); startup, renders and errors are
  recorded — attach the newest `openfocus.log` when reporting issues
- **Delete confirmation**: deleting source frames or output results now
  asks for confirmation (previously unrecoverable without any prompt)
- **Test suite** (`tests/`, pytest): golden-behaviour tests for all five
  fusion algorithms, registration recovery, label ranges, the update
  checker, settings persistence, the wipe widget and the CLI; runs on
  every push via a new GitHub Actions workflow (Ubuntu + Windows)
- `APP_VERSION` constant and ECC preprocessing now normalizes grayscale
  inputs to float32, which makes `findTransformECC` far more reliable on
  small-shift stacks (verified by the new registration tests)

## [v1.10] — 2026-09-21

### Added
- **Wipe compare view**: A/B comparison in one frame with a draggable divider, shared zoom/pan, and live updates. Side A follows the source slider or locks to any frame; side B shows the latest render or scrubs the output history (sliders scale to large stacks)
- **Settings persistence**: thread count, tile parameters, registration downscale width, StackMFF-V4 batch size, GPU toggle, interface language and recently opened stacks now survive restarts (File → Open Recent with `Alt+1..8` shortcuts)
- **GPU acceleration toggle** (Settings menu): force CPU when GPU drivers misbehave; status panel reflects the state
- **Headless command-line interface**: `python main.py --input <folder|video|files> --output <file> [--method ...] [--align ...] [--kernel] [--threads] [--batch-size] [--cpu] [--downscale] [--tile-size]`, with usage errors and machine-readable exit codes
- **User manual**: English (`docs/USER_MANUAL_EN.md`) and Chinese (`docs/USER_MANUAL_ZH.md`)
- This changelog

### Changed
- ECC registration computes pairwise frame transforms in a thread pool — about 1.5× faster on a 6-frame stack, scaling with frame count, with pixel-identical output (verified against the sequential implementation)
- Faster startup: the PyTorch availability probe moved to a background thread with result caching, and release builds no longer use UPX (slower to scan, AV false-positive prone)

### Fixed
- Batch processing crashed (`NameError`) when saving the aligned stack without a fusion method
- Batch JPG quality slider had no effect on written files
- Fusion UI controls (method radios, kernel slider, alignment checkboxes, Reset) stayed disabled forever after a render error or cancelled ROI dialog
- Application could abort with "QThread: Destroyed while thread is still running" when closing during processing; the GIF saver worker is now shut down properly
- StackMFF-V4 crashed with `NoneType has no attribute "write"` in packaged (`--noconsole`) builds (issue #2)
- `MultiFocusFusion.get_info()` imported torch unconditionally, breaking classical algorithms in torch-free builds; GFG-FGF no longer misreports CUDA
- Label Range field (e.g. `1-5`) was silently ignored; ranges now honored and drawing errors logged
- Drag-out export no longer leaks temporary JPGs
- Missing Chinese translations (GIF duration dialog, help dialog titles) and hardcoded English in counters/context menus
- Wayland menu popup parenting (merged PR #3)

## [v1.9] — 2026-09-21

### Added
- Ready-to-run release builds for **Windows x64** and **macOS (Apple Silicon)** published automatically from tags (GitHub Actions)

### Fixed
- ROI-mode processing optimized; stability fixes
- Label Range field handling
- Completed Chinese UI translations

## [v1.8] — 2026-01-13

### Changed
- Optimized ROI mode processing
- Bug fixes for performance and stability

## [v1.7] — 2026-01-12

### Changed
- Drag-and-drop image import improvements on macOS
- Core module refactor for maintainability
- Batch processing optimization for StackMFF-V4
- Batch processing bug fixes

## [v1.6] — 2026-01-10

### Added
- Bilingual interface (English / Chinese)
- Status dashboard
- ROI fusion options

## [v1.5] — 2026-01-09

### Changed
- UI and navigation improvements
- Faster parallel processing
- Multi-folder batch support
- Bug fixes

## [v1.4] — 2026-01-08

### Changed
- Smaller release package size

## [v1.3] — 2025-12-22

### Changed
- Bug fixes and stability improvements

## [v1.2] — 2025-12-11

### Added
- Video input: read image stacks from video files

### Changed
- Thanks to Rangj for the C++ implementation of the GFG-FGF fusion algorithm, now available in the software
- Block-wise (tiled) fusion configuration to avoid out-of-memory issues

## [v1.1] — 2025-12-11

### Changed
- Bug fixes and refinements

## [v1.0] — 2025-12-05

### Added
- Initial public release: five fusion algorithms (Guided Filter, DCT, DTCWT, GFG-FGF, StackMFF-V4), Homography/ECC registration, ROI mode, labels, batch processing, bilingual UI
