# OpenFocus fusion methods

OpenFocus A, B and C, Guided Filter, GFG-FGF, DCT and DTCWT are the stable
focus-stacking methods. StackMFF V4 requires **Enable experimental features**
in Advanced Settings or `--experimental` in the CLI. StackMFF V1/V2/V3 require
**Enable legacy features** or `--legacy`. A, B and C use these approaches.

| Method | Approach | Main controls |
|---|---|---|
| A | Uses the Burt-pyramid focus response and blends low-detail backgrounds. | Radius and smoothing |
| B | Blends neighboring frames according to a smoothed depth map. | Radius, smoothing and detail at edges (`feather` defaults to 3 in CLI and recipes) |
| C | Combines focus information across image pyramid levels. | Smoothing; no radius control |

The defaults are R8/S4 for A, R8/S4/F3 for B and S4 for C. Set these on the
command line with, for example, `--method openfocus_b --param radius=8
--param smoothing=4 --param feather=3`. The radius maps to the internal
`kernel_size = 2*radius+1`; B and C map smoothing to their internal units by
multiplying it by 0.24 and 0.6 respectively. Saved explicit settings migrate
to the new units; older B settings retain F0.

Desktop smoothing controls show whole levels from 1–8 for A, 1–34 for B and
1–14 for C. Each plus or minus click moves one level from the displayed value.
When a project, recipe or saved setting contains a fractional level, the field
shows the nearest whole level. Its tooltip gives the exact saved value, which
OpenFocus keeps for rendering and saving until you edit smoothing itself.
The CLI and Python API still accept fractional levels in these ranges.

Exposure matching scales frame means to the first processed frame by default.
The desktop source preview lets you choose a reference. The optional
**Inter-frame RGB balancing** mode computes a gain for each color channel
against that same reference. Both modes compute gains before tiling.
OpenFocus A, B and C round matched 8-bit samples to the nearest level,
with halfway values rounded to the even level. Alpha is preserved.
OpenFocus A/B/C input can be sorted with `--sort asc|desc|off`. StackMFF V2
keeps its original focus order. The pipeline
supports 8-bit and 16-bit output. The depth-map dialog uses the shared B/C
depth estimator. B's external tiles share a full-image depth map; resizing uses
whole frames.

StackMFF automatically chooses a tile size within the device and host memory
budgets. The default upper limit is 1024 px. The debug log records the RAM and
VRAM checks when that size or a smaller candidate is rejected. **Advanced
Settings → Fusion → Manual tile settings** exposes the limit and overlap.

Direct Python directory inputs to the DCT, DTCWT, guided filter and GFG-FGF
backends collect regular image files with supported extensions, ignoring case
and excluding other files and directories. Files are naturally sorted by each
numeric segment, and multipage TIFF frames retain their page order. A damaged
image raises an error instead of being skipped. This directory input ordering
and selection may differ from older releases; an explicitly ordered frame list
keeps its existing behavior.
The stable Python fusion backends require at least two source frames. A valid
DCT frame smaller than the transform block is padded before processing and
cropped back to its original dimensions.

Optional base correction is off by default. When enabled, it adjusts the fused
result toward the first processed frame for OpenFocus A/B/C and the last for
other methods. Reversing the stack changes processing order and the reference.
The C pyramid uses four-tap binomial downsampling and first-frame initialization.
The desktop application processes OpenFocus A/B/C as whole images, regardless
of the general tile settings used by other methods. Explicit non-default tile
thresholds in the command-line and Python interfaces can opt A/B into external
tiling. C keeps a single depth and source-merge domain at every threshold.
Bounded rows and frame windows control memory within that domain.

A computes an equal-channel integer mean, excluding alpha. Eight-bit source
values enter the code domain as `v << 8`; sixteen-bit values retain their
original code. Radius `R = max(1, kernel_size // 2)` chooses
`floor(log2(R)) + 3` full Burt-pyramid levels. Between powers of two, the
fractional part of `log2(R)` weights the next coarser Laplacian before
expansion, if that level exists. Each level uses a truncated 2×2 mean
with replicated odd edges and bilinear expansion at phase −0.5. Absolute
Laplacians are bilinearly expanded to the source canvas, rounded in Q4 and
summed with saturation at 65535. Smoothing does not change A's response.
Clear focus selects the highest-response frame; low-response regions blend
similarly focused frames to reduce background noise while retaining clear
low-contrast detail. When all responses tie, A retains the first frame.
Eight-bit output uses the
E-37 exit (`max(v-1, 0)`); sixteen-bit output keeps its code precision.
Mixed stacks map each input according to its own source depth.

B uses the integer activity/depth chain and ordered Q10 code-band merge.
Signed division truncates toward zero; frames outside the current depth band do
not write to the accumulated image. B computes smoothed depth first, then decodes
only sources contributing to that depth band. Unused sources still undergo
identity and processor validation. The separate B/C depth-map exporter computes
activity on floor-sized half-resolution gray planes using a fixed-half-scale LUT
and ordered float32 FMA resampling. Votes and a square-root guide feed
horizontal-then-vertical depth smoothing. B applies the selected feather value
before bilinear expansion to the exact source canvas; C depth export uses F0. B additionally
retains strong full-resolution detail that downsampling would erase. Expansion
keeps the float32 scale and half-pixel offset operations separate, including
when the requested width or height is odd.

After expansion, B settles areas where no photo is in focus
(`fusion_methods/_openfocus_background.py`). Fine detail there is mostly sensor
noise, so the sharpest photo changes from spot to spot. B keeps a small grid of
fine and medium-size contrast and brightness per photo. Where the photo with the
most medium-size contrast has no less fine detail than any other, the depth moves
gradually to that photo; focused detail and a margin around it keep their depth.
Small enclosed areas that still differ from everything around them by more than a
photo are then raised or lowered to their rim as a whole, because the depth would
otherwise cross every photo between and leave a ring for each. An area stays as it
is when any photo on its side holds detail that the surrounding photo would blur.

When the camera moved during the stack, each photo shows a different part of the
background, and every change of photo in a blurry area leaves an edge or a blob
(`fusion_methods/_openfocus_settle.py`). B measures how much brightness changes
only because the photo changes. Where such changes show in a large blurry area, it
moves the area to the photo that most of it can share and gives up contrast that is
hard to see. Parts that are clearly better in another photo keep it, and an area
stays as it was unless at least a quarter of the visible changes go away. A
brighter photo also has more noise, so spots with no more fine contrast than the
noise at their brightness count as blurry here.

Camera-linear photos are judged in the brightness in which they are seen
(`utils/_linear_tones.py`), because dark detail has very little contrast in linear
values; the merge itself stays linear. CPU, GPU and tiled renders, masked renders,
compared regions and the exported depth map share the step and judge the whole
picture; a render cropped to a region judges only that region. The live preview uses it at its own scale and
finds fewer blurry areas, so it can still show blobs that the finished render does
not. The step needs at least three photos of 192 pixels on the short side. The
standalone C++ renderer does not have it.

B then corrects near surfaces that a farther photo shows through
(`fusion_methods/_openfocus_surfaces.py`). The blurred edge of a near surface can
have less contrast than a bright edge far behind it, which leaves a notch or a
ghost in the near surface. B looks for the nearest photo with a clear contrast
peak at each spot and compares every photo's contrast inside the shapes of that
near picture. An area moves to its near photo only when the evidence is strong and
at least half of its fine detail stays. An area that would lose more than a fifth of
its fine detail, and every area in a small picture, needs stronger evidence.
This step has to know which end of the stack is near, so it runs only when every
file records its focus position. The exported depth map includes it.

Last, B blends out-of-focus areas over a wider distance
(`fusion_methods/_openfocus_blend.py`). Merging changes from photo to photo within
a few pixels, and where nothing is in focus the photos differ in brightness and
blur, so each change can show as a line, a ring or a halo. B finds the blurry
areas where photos far apart in the stack meet, averages the smooth part of those
photos over a wider distance there, and adds the difference to the merged picture.
Everywhere else, coarse structure changes from photo to photo over a longer distance
than fine structure (`fusion_methods/_openfocus_scales.py`), which hides thin lines
across the subject. The result stays within what the photos show at each place, so
dark surroundings get no darker rim. Beside a strong edge that hides the change, such
as the rim of an object in front, the quick change stays and the rim keeps its
sharpness, unless that change draws a line that no photo shows. Then the longer
distance is used there too. Grain and fine detail stay as merged. This step
does not need focus positions and does not change the depth map. Pictures without
blurry areas, small pictures and stacks of two photos skip the step.

CPU, GPU and tiled renders share both steps. They keep about 9.5 MB of
measurements per 20-megapixel photo under the shared frame-memory limit. Blending a
20-megapixel color stack needs about 110 MB more for each photo it works on at once. When
memory is short, B blends fewer photos at once, reads fewer ahead and keeps the sums of
the blend in scratch storage, which takes longer and gives the same picture. The live
preview and the standalone C++ renderer have neither step, so a preview can show a
notch or a ring that the finished render does not.

With GPU acceleration enabled, B can run depth resampling, filtering, activity
and selection, guided smoothing and ordered merging on an OpenCL GPU. Full GPU
depth processing requires sufficient host and verified device memory; otherwise
bounded GPU activity and merging can still run. A compatible GPU driver and
compiler are required. Unavailable devices and device failures fall back to CPU.
See [GPU support](GPU_SUPPORT.md).

**Keep detail at edges** (`--param edge_detail=false` turns it off) is on by default. B
shows one photo at each place. Beside a near object that is the near photo, so the
background there is blurry, and tips and hairs that fall between two photos are lost. C
chooses the photos separately for fine and coarse structure and keeps that detail, but it
can add gray halos and lose contrast. With the setting on, B also merges the photos as C
does and takes from that picture only the detail finer than about 6 pixels, and only where
it is clearly stronger than B's (`fusion_methods/_openfocus_edges.py`). Two rules keep C's
faults out: C has to show more at two neighboring scales, which a halo (coarse) and grain
(fine) do not, and detail is weakened where C is much brighter than B. Color, brightness
and smooth backgrounds stay as B merged them.

C would also show a hot pixel of the camera once for every photo, as a row of dots, because
alignment moves it. The photos for this second merge therefore get the automatic defect
repair, even when that option is off (`utils/_repaired_photos.py`). Hot pixels that B itself
shows stay unless the option is on.

It does not remove the soft color of a halo, and beside very bright objects on a dark
background it can add faint streaks. It merges the photos a second time, so a render takes
longer and cannot use the single-pass GPU pipeline that aligns and merges together. The
two pipelines match the brightness of the photos differently, so the whole picture can be
slightly brighter or darker than with the setting off. The
exported depth map does not change. The live preview and the standalone C++ renderer do
not have this step. Projects, templates and queued jobs saved before the setting existed
keep it off.

With GPU acceleration enabled, OpenFocus A, OpenFocus C, Guided Filter,
GFG-FGF, DCT and DTCWT can run full-image fusion on a compatible OpenCL GPU.
Insufficient memory, an unavailable device or a device failure can cause CPU
fallback. OpenFocus C can also use OpenCL for half-resolution depth processing.
GFG-FGF, DCT and DTCWT export depth maps on the CPU.


StackMFF V1 and V2 use retrained single-scale attention networks, each with
about 156,172 parameters. V1 combines luminance with softmax weights and takes
chroma from the source frame closest to the resulting luminance. Its fused
luminance is independent of stack order. If source frames tie for closest
luminance, the first is chosen, so their order can affect chroma. V2 normalizes
the expected focus depth and samples the nearest source frame; its depth indices
depend on stack order.
Both methods have no user-adjustable settings.

StackMFF V1–V4 use dynamic ONNX models. Neural spatial tiling adapts to
available resources and passes every focal frame to each tile; it does not
reduce the stack to fit memory. V2 combines tiled expected layer positions
before global normalization and source selection. Because model predictions
can change at spatial tile boundaries, this is an approximation of whole-image
inference, not a guarantee of identical results.

StackMFF V4 Flash scores source frames in a single inference scale. It supports
probability-weighted blending and hard source selection. See [GPU support](GPU_SUPPORT.md)
for the available runtimes.

Imported frames and alignment scratch can be disk-backed, reducing resident
stack storage. Decoding, inference workspaces and full-size outputs still need
available RAM, while temporary frame and alignment data need free disk space.
Very large inputs can exceed either limit and fail with a resource error.
When no temporary directory is configured, OpenFocus chooses a writable local
temporary location using the known input and staging estimates; if the system
temporary disk is too small, it considers fixed local volumes. A manually
selected directory remains saved; if unavailable, OpenFocus warns and uses the
system temporary directory until a new job can use the saved choice again.
A full selected disk is not automatically replaced. Checks use point-in-time
free space with a system reserve, not a reservation; later processing or other
processes may still require additional space. Changing the setting does not
move existing mappings.


<a id="gfg-fgf-memory"></a>
GFG-FGF converts source frames to its float32 working range as each pass
needs them, instead of retaining a second float32 color copy of every frame.
This trades repeated conversion work for lower working memory. The source
stack, output, decision maps and a bounded number of worker buffers still occupy
memory, so this does not make the complete workflow constant-memory.

## Depth maps

Focus-position maps are available for DCT, DTCWT, GFG-FGF, OpenFocus B,
OpenFocus C, StackMFF V2, StackMFF V3 and StackMFF V4. OpenFocus A, Guided Filter
and StackMFF V1 do not expose a depth estimate. Focus position estimates where
the stack is sharpest within its frame order. StackMFF V2 reports the sampled
focal layer. StackMFF V3 and V4 report a probability-weighted position in soft
mode or the most probable frame in hard mode.

GFG-FGF depth export uses the same focus scoring and dominant-frame selection
as its CPU fusion path. It reports focus positions before the fusion weights
are refined. Depth export uses the whole-image CPU domain.

StackMFF V3 runs one inference at the working size by default. Choose
**Dual scale** to average the predictions from the working size and 75% of
that size. Dual scale takes longer and can change which frames contribute
to the result. It works with both output modes and with depth maps. On the
CLI, pass `--legacy --method stackmffv3 --param 'inference_scale="dual"'`.

Depth maps are unavailable for transparent PNG stacks and for grouped fusion.
The GUI requires an explicit **Compute** click and can export raw depth, index
TIFFs, alternative images, physical depth and 3D models; the CLI
`--depth-map` writes only the colorized map.

## Alignment

The OpenFocus aligner searches bounded translation, rotation and scale using a
sampled difference score, then warps with Lanczos4. The shift limit applies to
both axes. A denser initial translation grid reduces false matches on repeated
textures, though it can increase alignment time. Aligned edges are cropped to
the intersection of valid regions. Luminance-weighted grayscale is used for
registration so motion in color textures is not lost when channel sums remain
constant.

## Performance and quality observations

Historical measurements from earlier A implementations do not establish the
quality or speed of the current high-frequency energy selector. Use
`tools/synthetic_benchmark.py` to compare methods against synthetic ground truth
for the scene and parameters of interest. Scene content, stack length,
parameters and hardware affect the results; no universal quality or speed
ranking is implied.

To compare A, B and C on the same registered inputs, run
`python tools/synthetic_benchmark.py --scene layered --frames 5`.
The scene blurs three layers independently before combining them, so a
foreground edge can obscure a sharp background. The report separates errors
along those boundaries and fine filaments from noise in a flat area.
Try `--variant holdout --bit-depth 16 --noise 2 --json-output results.json`
for different geometry and texture. Noise is expressed on a 0–255 scale.
Mean absolute errors use the output bit depth. The percentage column counts
pixels with any channel off by more than 12 on the 0–255 scale. The benchmark
uses one CPU thread with exposure matching enabled. Use `--no-exposure-match`
to isolate fusion from brightness correction.

See [Performance](PERFORMANCE.md) for resource management and historical
measurements. See the [user manual](USER_MANUAL_EN.md) for controls, workflow,
and output options.
