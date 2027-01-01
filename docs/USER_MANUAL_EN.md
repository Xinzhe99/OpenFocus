# OpenFocus User Manual

## Table of Contents

1. [Introduction](#1-introduction)
2. [Getting Started](#2-getting-started)
3. [Main Interface Overview](#3-main-interface-overview)
4. [Importing Images and Video](#4-importing-images-and-video)
5. [Viewing and Navigating Images](#5-viewing-and-navigating-images)
6. [Wipe Compare View](#6-wipe-compare-view)
7. [Image Registration](#7-image-registration)
8. [Image Fusion Methods](#8-image-fusion-methods)
9. [Image Transformations](#9-image-transformations)
10. [Retouching, Labels and Annotations](#10-retouching-labels-and-annotations)
11. [Settings and Configuration](#11-settings-and-configuration)
12. [Batch Processing](#12-batch-processing)
   - [Batch image conversion](#batch-image-conversion)
13. [Exporting Results](#13-exporting-results)
14. [Command Line Interface](#14-command-line-interface)
15. [Keyboard Shortcuts](#15-keyboard-shortcuts)
16. [Troubleshooting](#16-troubleshooting)

---

## Start here: your first photo in 3 minutes

You do not need to read this whole manual first. Start with this section; look up the rest only when you need it.

**What does OpenFocus do?** You take many photos of the same subject, and each photo is sharp in only one small part. OpenFocus finds the sharp part of every photo and combines them into one photo that is sharp everywhere.

Put at least two photos of the same subject in one folder, each focused at a different distance. Open OpenFocus. On the welcome screen, choose **Open workspace**.

**Making your first result takes 5 steps:**

1. Drag the folder into the workspace, select **Single Image Stack (load as one stack)**, and click **OK**. In **Downsample Settings**, keep the default loading scale and click **OK**.
2. Pick a fusion method in the right panel. For your first try, keep the default, **OpenFocus B**.
3. Leave alignment (lining the photos up) on the default, **OpenFocus alignment**. Choose **No alignment** only if the photos already line up perfectly.
4. Click **Start Render** and wait for it to finish.
5. Select the result in the output list on the right and choose **File → Save**.

**You can skip for now:** the advanced alignment settings in Chapter 7, how each method works in Chapter 8, Advanced Settings in Chapter 11, the command line in Chapter 14, and the appendix.

**A few words used in this manual:** one photo you took is called a **frame**, a set of photos is a **stack**, lining photos up is called **alignment** (registration), and computing the result is called **rendering**. The appendix has a plain-English glossary.

## 1. Introduction

OpenFocus combines many photos of the same subject into one photo that is sharp everywhere: each photo is sharp in only one part, and the software stitches the sharp parts together. Microscopy, macro photos of insects, and industrial inspection all use this technique, called focus stacking. You do not need to understand how it works to start: follow the 5 steps above, and look up the chapters below only when you need them.

### What it can do

- **Combines photos into one sharp photo**: each photo is sharp in one part; the app stitches the sharp parts together.
- **Lines photos up automatically**: handheld shots always move a little. The app nudges photos into place to avoid double images. This step is called alignment (registration) in the manual, and it is on by default.
- **Before/after compare**: a divider line splits the original photo and the result, so you can see whether they line up (Chapter 6).
- **Fix-ups on the result**: take pixels from the original photos to repair halos and wrong details (Chapter 10).
- **Cleaner backgrounds**: if the background came out messy, swap in one real photo as the background (Chapter 10).
- **Pick up where you left off** by reopening a saved project to reload its photo order and settings. After a crash, OpenFocus may offer to [restore a saved session snapshot](#crash-recovery).
- **Reusable settings**: save a finished set of settings as a template and apply it to the next stack.
- **Depth map**: a color picture showing which photo each spot came from; exportable as a color image or a 3D model (Chapter 4).
- **Scale bars and watermarks**: add a length mark (for example "1 mm") or your name in text, on the exported copy only — never on your originals.
- **Batch processing**: run many folders automatically instead of one at a time (Chapter 12).
- **Flexible saving**: single image, a folder, a multi-page TIFF, or a GIF animation.
- **Remembers your choices**: language, theme, and recently opened photos survive a restart. There are 12 interface languages, chosen automatically from your system language.
- Plus rotating, flipping, and resizing a whole set of photos, and text labels (Chapters 9 and 10).

There are eleven ways to combine photos (fusion methods), plus an align-only mode. You do not need to memorize their names: use the default, OpenFocus B, first. Chapter 8 starts with a table telling you which to try when the default is not good enough.

There is also a command line (Chapter 14) that processes photos without clicks, for scripts and unattended runs. First-time users can skip it.

### Supported Input Formats

- Image files: JPG/JPEG, PNG, BMP, TIFF, WebP, and other common formats
- Video files: MP4, AVI, MOV, MKV, WMV, FLV and WEBM (decoded into image sequences)
- Folders containing numbered image sequences
- Camera RAW files (DNG, CR2/CR3, NEF, ARW, RAF, ORF, RW2, RWL, FFF, MEF, DCR and other common
  RAW formats): open them directly, no conversion needed first. Which camera models work depends on the decoder, LibRaw, and the bundled installers and `pip install openfocus` already include it.
  RAW is usually decoded at full size before resizing. At a loading scale of 50% or less, eligible Bayer RAW files are decoded at half size before any final resize. This can be faster and use less memory, although decoding still needs workspace based on the sensor size. The pixels can differ slightly from those produced by full-size decoding followed by resizing. Grouped fusion (Chapter 12) does not support RAW.

**Advanced: multi-channel microscope photos (OME-TIFF).** Skip this for ordinary photos; read on only if your microscopy software exported files like this.
Open microscopy OME-TIFF files from **Open Image Frames** or drag them into the
workspace. The grouping preview shows the channel names, time points, Z plane
count and available calibration for each series. **Process Groups** fuses only
the Z planes for each channel and time point. A 2-channel, 3-time-point file
with 20 Z planes per group produces six images. Use TIFF to retain standard OME
metadata in the result. PNG, JPG and BMP save the same provenance next to the
image in an `.ome.json` file. For a single Z stack, **Open as Regular Stack**
opens eligible planes in the source list for editing.

To exclude a region of an individual source, choose **Fusion Mask** in the
source header and paint over the area. Use **Erase** to let the source contribute
there again. Scroll to size the brush, hold Ctrl while scrolling to zoom, and
hold Space while dragging to pan. Each source frame keeps its own mask in the
project. If masks overlap on every contributing frame, erase part of a mask to
leave a source for those pixels.

**Advanced: PNG photos with a transparent background.** Skip this for ordinary photos. The rules below are checked exactly; anything that does not match is reported, never guessed:

Transparent PNG stacks can be fused in the desktop application, desktop batch
processing, or the command-line interface, without grouped fusion. Every frame
must be an 8-bit or 16-bit PNG of the same dimensions and bit depth, with the same alpha mask.
The mask must be zero outside one nonempty rectangle and have one constant,
nonzero opacity throughout the rectangle. Partially transparent constant
opacity is allowed. The visible rectangle is fused independently, so hidden
colors cannot influence focus measurement or tile boundaries. PNG output
retains the original canvas size and opacity; hidden output colors are zero.
Desktop source and result views show transparency against a checkerboard.

Load at full size, choose no alignment, turn off ROI, then
render and save as PNG. Batch requires a fusion method and PNG output without
saving an aligned stack. Alignment, resizing or downsampling, flat-field
correction, depth maps, method comparison, retouching and scale bars are
unavailable for transparent data. Export rejects a label that actually applies
to a transparent image; labels for other outputs or frames do not block it.
A fusion method that changes the rectangle's dimensions is
rejected. Varying or feathered masks, different frame masks, transparent TIFF
input and non-PNG output, including GIF and multi-page TIFF, are unsupported.
The CLI rejects sensor cleanup and depth maps for transparent input as well.

For example, the CLI equivalent is `python main.py --input ./png-stack
--output ./result.png --method guided_filter --align none`.

### Supported Output Formats

In **Save As**, ordinary TIFF saves the result as a single image; layered TIFF includes the source frames as layers. Linear DNG is always listed, but saving it requires an unbaked camera-linear result with camera calibration.

- Individual images: JPG, PNG, BMP, TIFF, WebP
- Image sequences: Saved as folders
- Animations: GIF format

---

## 2. Getting Started

> **What this chapter does:** installs and opens the app. For a first try, the 5 steps at the top and at the end of this chapter are enough; the account and install details are for when you need them.

### Downloading and Starting the Application

The [project website](https://openfocus.top/#download) offers Windows x64,
macOS (Apple Silicon and Intel) and Linux x86-64 desktop builds. Previous versions are
available on [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).
Desktop updates use the stable channel unless beta updates are enabled. On
Linux, download and extract a new desktop build to update it manually.
`pip install openfocus` installs only the headless command-line interface (the
wheel deliberately does not depend on PyQt6); use a desktop build or a source
checkout for the GUI.

Current Windows builds are unsigned. Before running the download, compare its SHA-256 hash with the value in the release manifest.

After installation, launch OpenFocus by:

1. **Windows**: Double-click the OpenFocus shortcut or executable file
2. **macOS**: Open `OpenFocus.app` from Applications
3. **Linux (x86-64)**: Download and extract the desktop archive, then run
   `OpenFocus/OpenFocus` from the extracted directory
4. **Python Source**: Run `pip install -r requirements.txt`, then
   `python main.py` in your activated environment

The desktop workspace opens for everyone on the first launch, without an
account or a trial. Signing in is optional and only unlocks account and
community features. Open **Help → Sign in to OpenFocus** at any time to sign
in or manage the session.

You can sign in online using email, GitHub or Google. Review and accept the
service terms and privacy policy to sign in. A saved local session permits
offline use until you sign out or remove it. The **Help** menu shows **Sign in
to OpenFocus** or your signed-in account. Open it to sign out or securely open
your account center in the browser.
After sign-in, automatic error reports are enabled by default unless you
previously disabled them. Change this under
**Settings → Advanced Settings → General → Privacy**.

OpenFocus restores a saved desktop session locally at startup without opening a
browser, including while offline. After sign-out or session removal, sign in
online again. To use an existing browser account, choose the browser sign-in
button on the account screen. Browser and desktop sessions are separate, so
signing out here does not sign out the browser.

On the welcome screen, choose **Load Demo Stack** to download sample photos, or
**Open workspace** to start with your own. Expand **Settings** to change the
theme or opt in to beta updates. A fresh profile uses the light theme.

Current Windows builds reuse one account device slot for the same Windows
installation. The account service can consolidate older registrations when
OpenFocus still has their device IDs. Before switching from an older portable
copy to the installer, update the portable copy in its original folder, keep
`OpenFocusData`, and open it once with its saved session. If a device limit
message still appears, choose **Manage devices** to remove a registration
you no longer use and try again. Removing a registration signs out any session
using it.

For email sign-in, open the link on your phone or computer and confirm it;
the waiting desktop app signs in automatically. If the account service has
not yet been updated for cross-device sign-in, the app instead asks you to
open the link on the same computer.

While a sign-in is pending, choose another method or select the same method
again to retry. The previous desktop sign-in attempt is canceled.

### Five steps to your first photo

This is the same set of steps as "Start here" at the top, repeated here so you can follow it in place:

Put at least two photos of the same subject in one folder, each focused at a different distance. Open OpenFocus. On the welcome screen, choose **Open workspace**.

1. **Add your photos.** Drag the folder into the workspace, select **Single Image Stack (load as one stack)**, and click **OK**. In **Downsample Settings**, keep the default loading scale and click **OK**.
2. **Pick a method**: choose a fusion method on the right. For a first try, keep the default, OpenFocus B.
3. **Line up**: leave alignment on the default, OpenFocus alignment. Choose **No alignment** only if the photos already line up.
4. **Start**: click **Start Render** and wait. To preview roughly first, use **Live Preview** in the action bar to try OpenFocus A/B/C on a small color preview.
5. **Save**: select the result in the output list on the right and choose **File → Save**.

If a setting looks off, do not tweak things at random: Chapter 16 tells you, problem by problem (blurry, doubled, slow), what to try in order.

---

## 3. Main Interface Overview

The OpenFocus interface consists of three main areas:

### Left Panel: Image Display Area

The left portion of the window displays your images in a split view:

- **Source Image Panel (Top)**: Shows the input image sequence
- **Result Image Panel (Bottom)**: Shows the fusion or registration results
- **Navigation Slider**: Use the slider below each panel to scroll through image frames
- **Image Info Labels**: Display current frame position and image dimensions

You can resize the panels by dragging the splitter handle between them.

### Right Panel: Control Panel

The right panel contains all configuration options organized vertically:

1. **Fusion Settings**: Choose a fusion method and open **Parameters** to adjust its settings.
2. **Registration Settings**: Choose an alignment method and open **Parameters** when available. Parameter editors start collapsed, leaving more space for the source and output lists.
3. **Action Buttons**: Start Render, plus reset, **Render settings**, and render all methods. The render settings dialog contains frame order, exposure matching, brightness drift removal, output sharpening, and sensor cleanup
   These options are unchecked for new desktop settings and after reset. Saved choices are preserved.
4. **Source Images List**: Shows all loaded images with filenames
5. **Output List**: Shows generated results

### Menu Bar

The top menu bar provides access to all functions:

- **File** groups import, projects, processing templates, result exports, stack exports, and closing commands.
- **Edit** groups undo and redo, stack transforms, retouching, and reset.
- **Tools** groups batch processing and queues, preview and analysis, image tools, and overlays.
  Choose **Tools → Find a command…** or press **Ctrl+K**, then type a command name, menu name or shortcut. Use the arrow keys and press Enter to run it. Dimmed commands are unavailable.
  In **Advanced Settings**, press **Ctrl+F** to search across pages and option names. Press **Esc** in the search field to clear the filter and keep your edits.
- **Settings** groups processing and color, acceleration, appearance and language, and restoring defaults.
- **Help** groups account access, learning, feedback and contact, and version information.
  Contact Us shows the published contact details and community links. Support Us loads the current payment codes.
- **Extensions (In development)** is visible and disabled.

Right-click a result and open **Export** to save a copy, export a layered PSD, or export a contrast map.
Results with automatic repair data can export a defect map in source coordinates. Results with stored depth
can export a color PNG or a 32-bit floating-point TIFF of the original normalized focus positions.
The TIFF stores positions from 0 to 1 in processing order and uses NaN for invalid pixels.

### Advanced: stitching many photos into one big photo (experimental)

This has nothing to do with combining one set of photos, and first-time users can skip it. It places photos taken at different positions side by side into one large picture, for example a whole microscope slide.

**Tools → Stitch Images (Experimental)** is disabled by default. First go to **Settings → Advanced Settings… → General**, check **Enable experimental features**, and click **OK**. Then open the stitching workspace to arrange and blend images, or import a calibrated microscope scan. Details:

The **Project assistant** tab gathers import, alignment and control points;
**Source images** holds the list, grid and manual placement; **Panorama editor**
holds seam, blend, exposure/color, output, projection, camera and HDR settings
plus preview overlays. Use **Add files**, **Open folder**, or **Add results** to
copy chosen outputs from the current session, or drag files or folders onto the
list or canvas. Folder import includes supported files directly inside the
folder, not subfolders. Imports use natural filename order, ignore duplicate
paths, and add multi-page TIFF pages as separate images. Select an image and
press Delete or Backspace to remove it from the workspace without deleting the
file.

#### Microscope scans

In an empty stitching workspace, choose **Import Microscope Scan…** and open a
UTF-8 CSV with the columns `file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um`.
Use micrometres throughout and enter both positive pixel sizes on at least one
row. XY is the specimen position at the centre of the oriented image's top-left
pixel, with X increasing right and Y increasing down. Relative image paths start
at the CSV folder.

The preview shows each view's available Z planes and missing captures. Leave
`file` blank with a numeric `z_um` to declare a missing plane. Leave both blank
to declare a missing view. **Fuse and Place Views** fuses the available planes
in ascending Z order for each XY position and places each result at its calibrated
coordinates. Refine overlaps on the placement canvas or with control points.
Saving as TIFF streams the mosaic with its X/Y spacing and physical origin.
Automatic transparency shows uncovered areas. Outputs beyond the classic TIFF
size limit use BigTIFF.

**Auto-align** finds shared features on bounded thumbnails, ignoring masked and
transparent pixels, and fits each connected overlap. Planar mode estimates
rotation, scale and translation; panorama mode also fits the camera and lens
model. Images without enough common features remain marked unmatched. In planar
mode, drag them or enter X/Y in pixels, scale as a percentage and rotation in degrees,
including coordinates derived from a known stage. Image content cannot infer
the position of a featureless, non-overlapping region, and automatic matching
is not a physical calibration. For a declared stage grid, set rows, columns,
capture order, direction, start corner and estimated overlap, then press
**Apply grid positions**. The cell count must equal the image count, and grid
placement applies only to planar mode. Editing the controls leaves current
positions untouched until Apply, which replaces them and clears match
connections. In planar mode, inspect every overlap and adjust X/Y, scale and rotation before
saving.

**Control points** opens a two-preview editor. Choose image A and B, click the
same feature in each preview, and press **Add point pair**; stored coordinates
are native source pixels even though previews and markers are scaled. The table
lists each pair's enabled state, images, A/B coordinates, manual or automatic
source, and residual in pixels. Correct coordinates, clear **Enabled** on
suspect points, or use **Delete selected**, **Delete worst 10%**, and **Delete
non-adjacent pairs**. **Optimize** fits all enabled pairs and reports alignment
quality: active points, weak pairs, disconnected images and p95 residual in
pixels. A pair needs at least four enabled points to constrain a fit. Automatic
points survive manual edits; verify repeated texture, parallax and specimen
motion. Control-point edits do not create a new full preview: press **Preview
blend** after editing or optimizing to inspect the result.

**Source mask** edits one image's native-resolution mask. Paint with a radius
expressed in source pixels; **Exclude** marks pixels red and **Include**
restores them; **Clear mask** removes the base; **Import mask…** accepts one
PNG (alpha, grayscale or BGR) or TIFF without alpha (grayscale or BGR), whose
dimensions exactly match the source. **Apply** commits the strokes, while
**Cancel** keeps the previous mask.
Excluded pixels do not contribute to seams, feature matching or output pixels,
and a mask or RGBA source makes transparency available in the output.

The **Panorama editor** controls the actual blend. Under **Find optimum
seams**, **Content seam (DP)** searches content seams; **Graph cut** is offered
only when the OpenCV build provides it; **Feather** skips content-seam search.
Seam precision 1/2/4/8, transition half-width, color or color-and-gradient cost
and overlap-loop refinement tune that search; precision, cost and loop
refinement are disabled for Feather. **Blending** is a true multiband pyramid
(1–7 levels, default 5), feather, or zero-overlap hard selection. **Exposure
and color** offers off, exposure compensation, color balance, or a local gain
field, with optional **Blend in linear light**. Per-image lens fields are
enabled in panorama mode: yaw, pitch, roll, horizontal field of view, radial
a/b/c distortion and lens-center shifts. Vignetting k1–k3 and exposure time in
seconds (0 keeps the frame's metadata when available) apply to any selected
image. These are user-supplied or fitted estimates, not inferred physical
calibration.

**Projection** chooses **Planar microscope mosaic**, which uses affine
X/Y/scale/rotation and supports the grid, or a **Rectilinear**, **Cylindrical**
or **Equirectangular** panorama that maps every source through its camera yaw,
pitch, roll, field of view and lens model; panorama scale is pixels per radian,
and **Optimize field of view** may adjust the camera FOV. Rectilinear errors if
the panorama crosses its horizon, and cylindrical errors at a pole; choose
equirectangular for those scenes. Under **HDR / exposure fusion**, **Exposure
fusion** blends each complete bracket of consecutive different exposures, while
**HDR (Debevec + Reinhard)** calibrates a response and tone-maps it. Set the
number of consecutive exposures per bracket, exposure times (0 uses each file's
metadata when available) and the fusion width/target or HDR exposure
scale/white point. Debevec requires a positive exposure time for every source
and exposure compensation Off; HDR cannot be combined with linear-light
blending, and incomplete brackets or incompatible photometric combinations
report an error.

**Preview blend** captures the current global plan and renders a bounded
preview (up to 1024 pixels on the long edge). **Show seams**, **Show image
numbers** and **Show excluded areas** overlay the chosen labels and mask, and
selected control points appear as markers. Source opacity affects only the
workspace preview and never enters the exported blend. X/Y, scale and rotation
define the actual placement in planar mode. For an unmatched panorama image,
adjust its camera yaw, pitch, roll and field of view instead.
The preview opacity value is retained across
imports and layout changes. Any source, placement, mask, control-point or
editor change invalidates the plan, so press **Preview blend** again after edits
or optimization. Save reuses the current captured plan only when sources and
settings are unchanged; otherwise it plans and renders again. Output controls
choose Automatic, 8-bit or 16-bit depth (Automatic is 16-bit for any 16-bit
source or HDR, otherwise 8-bit), a 0.01–10 output size, normalized crop,
Automatic/On/Off transparency (Automatic enables it for panorama projection,
masked or RGBA sources, and an uncovered canvas), and a color-profile policy:
Automatic preserves a common profile and converts mixed profiles to sRGB, sRGB
converts, keep first copies the first tag without converting pixels, and no
profile omits the tag. Mixed 16-bit profiles cannot be converted by this
backend, so select keep first or no profile — there is no silent 8-bit
reduction. **Keep source EXIF** embeds sanitized
camera/lens/exposure/date/GPS EXIF from the first source, dropping pixel-layout
tags and resetting orientation. Save as TIFF or PNG. TIFF uses disk-backed
tiled composition, strip-based writing (4 MiB target strip, one full output row
minimum) and BigTIFF when needed; large PNGs are encoded in row bands. Allow
adequate temporary and output disk space and RAM: the full-size output is
streamed to disk, but planning and previews still use memory. Enough shared
features or manual points are required, and no image-only method infers
physical scale. Source images and settings are frozen while an operation runs;
use **Cancel** and wait for it to finish.

**Edit → Reset Current Stack…** restores the imported images, their original
order and import scale, including frames later removed or excluded. It clears
all outputs (including unsaved work), labels, scale bars and the watermark on
every target, ROI and registration state, and the undo/redo history. The confirmation defaults
to Cancel. Files on disk are not deleted. Wait for active operations to finish
before resetting; an empty stack cannot be reset.
After reopening a project, reset uses the frames and loading scale saved in
that project. Frames deleted before the project was saved are not in the
project and cannot be recovered by resetting.

---

## 4. Importing Images and Video

> **What this chapter does:** puts your photos or video into the app. **Read it when:** before making any result, or when you want to add more photos.

### Opening an Image Folder

1. Go to **File → Open Folder** or press `Ctrl+O`
2. Select a folder containing your image sequence, or type or paste its path
   in the address bar and press Enter to navigate before choosing it
3. Choose a loading percentage or a 2K, 4K or 8K preset based on the first
   frame's longest side (100% = full resolution)
4. Click OK to load the images

File and folder selection uses the system dialog and its navigation controls.

The status bar shows processed file counts while loading. The count may stay
unchanged while one RAW file is being decoded; cancellation takes effect after
the current file finishes decoding.

Tick **Don't ask again** to reuse the chosen percentage for later imports;
presets are not recalculated for later images. **Settings → Advanced Settings → Startup & updates → Ask for
Loading Scale on Import** turns the prompt back on. A loaded stack can still be
downscaled later with **Edit → Resize**.

The software will automatically:
- Detect and sort image files by filename
- Display the first image in the source panel
- Populate the source images list with all frames

Hover over a source frame to see its working dimensions, file path, original
dimensions and available camera metadata. File details load in the background.

### Opening Selected Image Frames

Choose **File → Open Image Frames…** and select the image files to include.
You can type or paste a folder path into the address bar. After choosing the
loading scale, the selected files form a new stack, sorted from near to far when
every file records its focus position and it is clear which end is near, and in
natural filename order otherwise.

The Windows installer can add **Import into OpenFocus** to File Explorer. Select
a folder or multiple image files and choose the command; on Windows 11 it may
appear under **Show more options**. Imports append to an existing stack. The
installed native GUI executable registers the Explorer OLE drop server
(`--shell-server`) before loading any Qt GUI platform plugin: it serves the
COM drop activation for up to 60 seconds, writes the selected paths to a
unique `openfocus-shell-*.json` request in the user temp directory, and launches
the same executable with `--shell-import <request.json>`. The native GUI accepts
that handoff through a bounded request file, forwards decoded paths to the
running primary, removes the consumed request, and rejects malformed, empty,
oversized, symlinked, or non-temp request files with a nonzero exit. The Python
shell server remains available as a fallback.

### Opening Video Files

1. Go to **File → Open Video** or press `Ctrl+Shift+O`
2. Select a video file (MP4, AVI, MOV, MKV, WMV, FLV, WEBM)
3. The video will be automatically decoded into individual frames
4. Each frame becomes part of the image stack

### Project Files

File → Save Project stores input references and reproducible settings in an
`.ofproj`: exact frame order (including TIFF pages and duplicate frames),
exclusions, rotations/flips, load scale, per-method rendering parameters,
labels, scale-bar style and current frame. Export result images separately.
Operations that cannot be reconstructed from the source files require saving a
new input stack first.

File → Open Project rebuilds the recorded frames before replacing the current
stack. If sources moved, choose the new source root and confirm the complete
old/new path mapping. Save the project again to retain the relocated references.
You can also drop one `.ofproj` file into the desktop window or pass its path
to `openfocus gui`. On macOS, OpenFocus also handles files sent to its Dock icon.

To continue editing a result later, choose **Save Resumable Project…** from the
retouch workspace. The `.ofproj` stores the selected fused result, its ordered
retouch sources, the undo/redo history and the depth map of the stack, so
**Recover Whole Picture** still works after reopening. Keep its adjacent `.sources`
folder with the project and keep referenced originals accessible. **File → Open Project**
or opening the `.ofproj` directly restores the retouch workspace at the saved
edit state.

The title bar shows a named project's file name with a `*` while it has unsaved
changes. An unnamed workspace displays **OpenFocus**. Source images are referenced, not copied.

Exporting a result saves your work: without a named project, OpenFocus then quits
without asking about that stack. It asks if a stacked image was never exported, if
you changed frames, masks or labels after the export, or if the exported render
was made before those changes. Method and parameter choices are kept as preferences
and do not cause a question on their own. A named project instead asks when its file
does not include your latest changes, even if you exported the image.

### Processing Templates

A processing template carries settings, never source paths. **File → Save
Processing Template…** writes an `.oftemplate` containing the current fusion
method and parameters, registration method and parameters, per-method
brightness options, thread count, tile settings, registration downscale width,
StackMFF AI batch size, sharpening, reverse order and the sensor-denoise flag.
A defect-mask path is deliberately not stored.

**File → Apply Processing Template…** applies such settings to the stack that is
already loaded; it does not replace the current sources. The picker also accepts
a `.ofproj` project (settings are extracted without requiring its sources) and a
recipe `.json` that contains project settings. Applying a template marks the
project dirty and can change algorithm parameters and resource settings, so
review the right panel before rendering. Recipes remain the headless format and
do include a defect-mask path plus a fingerprint.

### Demo Stack

**Load Demo Stack** in the welcome dialog downloads 29 focus-stack photographs
at 2048 × 1536 on first use. The downloaded frames are available offline.

### Sharpness Curve

A small curve above the source navigation slider shows relative sharpness for
included frames. Hover for the source row, filename and sharpness score, or
click to jump to the frame. In stacks with at least four included frames, red
dots mark scores below the threshold, which defaults to 35% of the peak.
Right-click the curve to adjust the threshold for the current session or export
the plotted scores and source-frame identities to CSV.

### Multi-page TIFF Stacks

Microscopy software (ZEN, NIS-Elements, ImageJ/Fiji) often exports a whole
Z-stack as ONE multi-page TIFF file. OpenFocus reads every page of such a
file as an individual frame of the image stack — drop or open the file and
the stack appears complete (frames are named `<file>_page_001` and so on).
Single-page TIFFs behave exactly as before. The reverse works too:
**File → Save Stack → (Registered / Input) → Save as Multi-page TIFF**
writes the entire stack back into a single `.tif`, preserving 16-bit depth.

### Scale Bar (Publication Figures)

Scale bar labels use true bold glyphs when the chosen font family provides them; otherwise a readable font from the same family is used.

Tools → Scale Bar configures a scale bar burned into exported images.
Choose the target and pixel size under **Calibration**. Use **Appearance** to
adjust the position, colour and text style while watching the preview.
The pixel size (µm/px) is auto-detected from TIFF or Linear DNG metadata —
ImageJ's `unit=micron` convention, OME-TIFF's `PhysicalSizeX`, or an explicit
centimetre resolution unit — so microscopy stacks (including multi-page
TIFFs) calibrate themselves. DNG export writes the result's calibration back
into the file, so re-importing the Linear DNG keeps the same physical scale.
Printer resolution (72/300 dpi and friends)
is deliberately *not* treated as calibration, and a manual value you type
always wins over detected metadata: a plausible-looking wrong bar in a
figure is worse than none. Choose the corner
and color (Auto inverts against the background); the dialog shows a live
preview. With the bar enabled, every export (single image, folder stacks,
multi-page TIFF, GIF, export-all, batch) carries a publication-style bar:
a rounded 1-2-5 length (~12% of the image width) with stroked, readable
text. The CLI supports it via `--scale-bar` (auto calibration) and
`--scale-um <um/px>`.

When the selected target has no usable metadata, the dialog starts in manual
calibration mode and waits for a valid pixel size.

The automatic caption size follows the target image resolution. The dialog
shows the calculated size in image pixels. Enter a size to set it manually.

The preview draws at the target's native pixel geometry before fitting it to
the viewport. Fit, 100%, pan and frame navigation change only the view. Apply
commits one undoable edit; Cancel preserves the previous calibration. Historical
outputs retain their own calibration and style when another source stack loads.
Choose a target, uncheck **Show scale bar on this target**, and apply to remove
its editable scale bar.

Remove it again from **Tools → Scale Bar → Remove scale bar**: *From the
source stack* and *From the result* narrow the dialog's "Apply to" scope to
the remaining canvas, while *From everywhere* turns the bar off. Both
canvases and the A/B wipe redraw immediately; removing a canvas that never
showed the bar leaves the setting unchanged.

### Watermark (Visible Attribution)

**Tools → Watermark → Add or edit…** burns a visible, tiled text mark into
exported copies. Choose the text (up to 80 characters), font, size (1–12% of
the image short side, default 3.5%), opacity (5–90%, default 28%), white or
black ink with an automatic opposite-colour outline, angle (−60° to 60°,
default −25°) and density (sparse / standard / dense). The pattern is laid
out in the rotated text coordinate system, anchored at the image centre and
scaled from each output's own pixel rectangle, so equal-ratio resizes keep
the same relative size, spacing and phase. Source files and in-memory arrays
are never modified.

Enter your text under **Content**. **Apply to** chooses the images it covers;
the checked targets are also listed beside the preview. Use **Appearance**
to change the style. Switching the preview does not change the checked targets.

For a new watermark, **Add ©** is selected and places the symbol before the
text. Turn it off or choose the position after the text. Existing watermarks
retain their original text and appearance.

On first use, only **Fusion result** is checked. The source, registered and
fusion scopes each store their own style. Apply saves the draft style for
the checked scopes and removes watermarks from scopes you unchecked. You can
uncheck every scope to remove the editable watermarks. The text is stored
only in an explicitly saved project or the local recovery snapshot.
The editor previews the real
selected frame or output and shows its pixel size and bit depth; switching
the preview does not change the scope. Apply commits one undoable edit;
Cancel, Esc and closing the window leave the committed configuration
untouched. A newly loaded source stack does not inherit the previous stack's
watermark text.

Every GUI export path burns the frozen configuration at export start: single
save/Save As, output-batch and drag-out, source/registered frame folders,
multi-page TIFF, GIF, GUI batch output and aligned stacks, and representable
Linear DNG. 8-bit and 16-bit images keep their depth; blending uses the
original 16-bit values and leaves every pixel outside the anti-aliased mask
bit-identical. PNG alpha is preserved and transparent pixels stay
transparent. Set the angle to 0 for horizontal rows.

Already-exported batch results whose pixels contain a watermark are marked
in the output tooltip and cannot receive another one. Layered TIFF cannot
include the live watermark and is blocked while one is active. If the text
cannot be drawn legibly (tiny image, no installed glyph coverage, text too
long for the chosen size), the dialog and the affected export report the
reason instead of writing a file without the mark.

### Depth Map (Focus Position)

**Tools → Depth Map** estimates focus positions using the selected method's
activity measure. This is not a measured surface or an exact pixel-source map:
pyramid/wavelet methods estimate activity and the StackMFF variants report an
estimated frame position. Choose either the current checked frames or the selected output's
recorded source. Missing historical provenance is never replaced with the
current stack. The source and texture stay bound to that snapshot.
Depth maps are unavailable for transparent PNG stacks, in the GUI and the CLI.

Selected outputs from OpenFocus B/C and StackMFF V2/V3 can retain their focus
positions. The source summary names the saved measure. Opening the dialog,
pressing **Compute** with the recorded settings, or returning to those settings
shows the saved positions in their original frame order and ROI. The 2D preview
uses the saved plane and alignment validity. Opening the 3D tab or exporting a
model builds the surface and texture on demand. OpenFocus C records the winning
frame in its finest detail layer. For an output without saved positions, the
current stack, or another measure or parameter value, press **Compute** for a
separate estimate. StackMFF V1 has no depth map. The parameter editor
appears directly below the measure selector: DCT median kernel and GFG initial kernel
use odd values 1–51 (default 7). OpenFocus B uses Radius, Smoothing and Feather;
OpenFocus C's depth export uses Smoothing without a radius. DTCWT decomposition levels
are editable here as a local draft, initialized from the source parameters. StackMFF V3
shows its own AI output mode (Soft blend by default, or Hard pick) and an explanation
instead of a numeric kernel: the map reports a continuous frame position, not a
physical distance. Soft uses the probability-weighted position; Hard uses the most
probable frame per pixel. StackMFF V2 has no parameters and reports the focal
layer its network samples.
Drafts start from the matching output's parameters or the main window's remembered
method settings. They are remembered per source and method while this dialog is
open; editing them does not change the main window, project or recorded output.

Changing calculation settings marks the previous 2D map as **not current**, clears
the 3D surface and blocks every export, including colorized, raw, physical and OBJ,
until a new computation succeeds. An active calculation is cancelled cooperatively;
after cancellation finishes, press **Compute** again. No next calculation is queued.
Compute stays visible and is disabled while computing, cancelling or exporting.

- **Color map**: grayscale (publication standard) plus 15 scientific
  palettes (Turbo, Viridis, Magma, …) and
  your own — *New Custom Scheme…* builds a gradient from any number of
  color stops (double-click a stop to edit position and color); custom
  schemes are saved and offered in the dropdown.
- **Invert / Gamma / Smoothing**: flip the depth axis, re-balance tone
  (gamma < 1 brightens low indices), and remove speckle with an
  edge-aware pass.
- **Overlay**: available only for the associated output with matching coordinates.
- **Raw export**: 16-bit TIFF stores a normalized index encoded from 0–65535;
  it is not lossless float data or a physical distance. JPEG/BMP are refused.
- **Index TIFF and alternative image TIFF**: export the current depth estimate as
  unsigned 16-bit frame indices or as an image assembled from source pixels. Index
  values 1–N refer to the exact frame order used as input to the depth calculation,
  after any registration and reordering; 0 marks invalid pixels. At most 65,535
  frames are supported. Fractional estimated positions are rounded to the nearest
  frame, with halfway values rounded upward. These indices estimate focus position;
  they are not the true pixel provenance of a fused result. The alternative image
  selects the pixel from the corresponding depth input frame at each valid
  location, with invalid pixels set to zero. When any input is 16-bit, 8-bit
  values are promoted to 16-bit by multiplying by 257. Exports use the depth
  map's ROI and preserve invalid areas as zero.
- **Physical depth**: enter Z start, positive step, unit and acquisition direction,
  then confirm the original capture mapping. Switching source clears this
  confirmation; confirm the capture order again. Excluded frames keep their gaps.
  Float32 TIFF stores micrometres, NaN for missing data, and source metadata.
  A physical OBJ also needs XY calibration; it uses a 1:1 physical Z scale.
- **Line Profile** and **Step Height** require confirmed Z calibration and positive
  X/Y pixel spacing in **Appearance**. Drag a line over the depth map to plot
  height against distance. For step height, drag reference region A and comparison
  region B. The result is the mean height of B minus A. Both tools show the valid
  sample fraction. **Export CSV…** saves the profile samples or region statistics
  in micrometres. Invalid profile samples appear as gaps.
- **3D model / 3D texture**: choose the grid's longest side (600 vertices by default).
  Each newly opened dialog defaults to **Automatic (true color)**: use the associated
  output only when its identity and coordinates/ROI match the completed map;
  otherwise use the first participating frame from that completed calculation,
  after registration and any frame reordering. The resolved output or frame name
  is shown. You can explicitly choose the matching output, a participating frame,
  or **Depth pseudocolor**; unavailable images are reported, never replaced with
  unrelated outputs. This texture is shared by the 3D preview and the OBJ texture
  PNG. The 2D map keeps its own color map and overlay: changing its palette or Gamma
  does not recolor a true-color texture. Explicit pseudocolor follows the palette,
  Gamma and inversion. The settled preview and export share the sampled height
  field without hidden extra smoothing. Relative relief is in image units.
- **Model export**: OBJ, MTL, texture PNG and JSON metadata are a file group;
  keep them together. Export runs in the background. Conflicts are checked for
  every member, preparation is staged, cancellation keeps existing files, and
  commit failures roll back replacements. Saving a model does not export its
  parent fusion image or remove that image's unsaved protection.

Computation runs in the background with progress and cancellation; the AI
methods reuse the same memory-safe tiling as AI fusion, so deep stacks
work. The CLI equivalent is `--depth-map [path]` with `--depth-colormap`; it
writes only the colorized map (default `<output>_depth.png`), works only for
the depth-capable methods above, and is rejected for transparent or grouped
input. The GUI additionally exports raw depth, frame indices, alternative
images, physical depth and 3D models.

### Crash Recovery

OpenFocus saves a snapshot of your working session (stack, settings, labels and current frame). If the app closes unexpectedly and the snapshot can be loaded, the next launch offers **Restore Session**. Select it to return to the state recorded in the snapshot. Recovery data lives next to your settings (portable installs keep it beside the executable).

### Recent Files

Every stack you open is remembered under **File → Open Recent** (up to 8 entries, numbered in the submenu). Click an entry to reopen it; there is no global keyboard shortcut for recent files. Reopening the same stack moves it to the top; entries whose files no longer exist can be removed with a prompt, and **Clear Recent List** empties the menu.

### Drag and Drop

You can also drag a folder directly onto the application window to import images. Dropping more files onto an existing stack appends them (after a size check).

### EXIF Orientation

Camera JPEG/TIFF files with an EXIF Orientation tag are rotated/flip-corrected
automatically during import, so portrait shots load upright.

### 16-bit Sources

16-bit PNG/TIFF inputs are detected automatically and preserved end-to-end:
fusion runs at full depth and results can be saved back as 16-bit PNG/TIFF
(JPG/BMP exports are converted to 8-bit, as those formats cannot store 16 bits).

Camera RAW files are developed to 16-bit (camera white balance and the sRGB color space and transfer curve)
with auto-brightening disabled, so every frame of a stack gets the same
exposure mapping; per-frame auto exposure would make brightness flicker
between frames. When prompted, choose **Standard color image** for normal
fusion and JPEG/PNG/TIFF export. Save as TIFF or PNG to keep the 16-bit data.

For a camera-linear workflow, open a folder or files containing only camera
RAW frames and choose **Camera-linear RAW (Linear DNG)** when prompted. DNG files are also
accepted, including DNG files named `.tif` or `.tiff`; ordinary TIFF images are not camera RAW.
Support for a particular camera depends on the installed LibRaw decoder. All
frames must share camera calibration and white balance; unsupported or
incompatible files are rejected. There is no need to convert vendor RAW files
to DNG before importing them.

Align and fuse the stack as usual, then select the result and choose **Save As →
Linear DNG** to continue editing its color and white balance in a compatible RAW
editor. The fused Linear DNG contains demosaiced camera-linear RGB pixels, not
the original sensor mosaic. OpenFocus retains 16-bit camera-linear pixels during
alignment, fusion and retouching and displays developed previews. To save the
developed appearance at 16 bits, choose ordinary **TIFF** in Save As. PNG and
other ordinary exports also use the developed appearance. When the camera profile
allows it, DNG annotations are burned into the exported pixels. If an annotation color cannot be represented
in the camera color space, DNG export fails; choose a different color or export
a developed TIFF or PNG. Regular RAW import continues to produce developed sRGB.
For camera-linear Bayer RAW at a loading scale of 50% or less, OpenFocus uses
half-size decoding before the final resize to reduce memory use. Its pixels can
differ slightly from full-size decoding followed by downsampling; decoding still
requires workspace based on the native sensor dimensions.
For DNG inputs with complex camera profiles, the saved Linear DNG retains the
supported color profile metadata for a DNG-aware editor. OpenFocus uses a simplified D65 matrix
for its preview and developed TIFF/PNG; it does not apply DNG profile transforms
or baseline exposure. Their appearance may therefore differ from that editor.
For a complex profile, annotations and scale bars cannot be baked into Linear
DNG because their colors could be incorrect in a RAW editor. Remove them to
save the image as DNG, or export TIFF/PNG with the annotations instead.

RAW decoding still requires full-resolution working memory even when the stack
is loaded at a reduced scale.
If the camera model cannot be identified, only a single RAW can be opened;
its DNG uses a generic camera identity and does not preserve the manufacturer's
model or proprietary profile.

### Color Profiles

**Settings → Color-Managed Preview** uses the active monitor's ICC profile when
available and uses sRGB otherwise. It applies to the source and result canvases,
registered previews, and comparisons, including native zoom.

When a mixed RGB stack contains 16-bit sources, OpenFocus transforms the pixels
used for fusion into a shared wide-gamut, 16-bit working space. Untagged frames
in that stack are interpreted as sRGB. The result carries the working ICC profile
in PNG, TIFF, JPEG and WebP exports that support it. Stacks with a common profile
use their original pixel codes and retain that profile. Mixed 8-bit-only stacks
use their existing pixel values and export untagged. Regular RAW import develops
to sRGB. Native RAW uses camera calibration for preview and Linear DNG export.

TIFF pages are evaluated individually for RGB ICC profiles. Video frames are
treated as untagged. Profile selection uses the frames participating in that
render, and the resulting profile travels with the saved result.

### Focus stacking from darktable

Install the OpenFocus CLI and enable Lua in darktable. Copy `openfocus_stack.lua`
and `stack_worker.ps1` from `integrations/darktable` into `lua/openfocus/` under
darktable's configuration folder. Add `require("openfocus/openfocus_stack")` to
`luarc` and restart darktable. Windows uses Windows PowerShell. Linux and macOS
require `pwsh` 7 on the path. [Integration files](../integrations/darktable/) · [darktable Lua setup](https://docs.darktable.org/usermanual/5.6/en/lua/basic-principles/)

In darktable's Lua preferences, set **OpenFocus CLI executable** and optionally
**OpenFocus result folder**. Select at least two images. In **Export**, pick
**OpenFocus Focus Stack** and **16-bit unsigned TIFF** with a common output
profile. Turn off grayscale and mask export. Use `0 × 0` dimensions for full
developed resolution. Darktable renders the current edits in its export order
and imports the finished stack once. If you leave the result folder empty, the
TIFF is saved beside the first photo in the export order.

### Clearing the Stack

To remove all loaded images, go to **File → Clear Stack** or press `Ctrl+W`.

---

## 5. Viewing and Navigating Images

> **What this chapter does:** looks through every original photo and zooms in on details. **Read it when:** you want to check which photo is sharpest, or suspect a wrong frame was used.

### Navigating the Image Stack

- **Slider**: Drag the slider below the source panel to scroll through frames
- **File List**: Click any filename in the right panel's source images list;
  while the list has focus, Up/Down move the selection and the source panel
  follows
- **Keyboard**: There is no global previous/next-frame shortcut; focus the
  source list first
- Each frame’s checkbox controls its participation in the render. Right-click a frame to include or exclude the highlighted rows. With the list focused, `Ctrl+Shift+I` checks every frame and `Ctrl+Shift+X` unchecks every frame. `Ctrl+A` highlights all rows. On macOS, use `Command` in place of `Ctrl`. Hover over the source count to see the shortcuts.

### Reviewing similar frames

Right-click any source frame and choose **Review frames** to find nearly identical adjacent frames throughout the stack.
While analysis runs, the same menu offers **Cancel review**. With the list focused, `Ctrl+Shift+F` (`Command+Shift+F` on macOS) also starts or cancels review.
Each suggested row names its reference frame and difference. Inspect both frames
before using the source checkbox to exclude a frame from fusion.
Suggestions never change checkboxes or delete files. This conservative
comparison can miss similar frames; changes confined to a small focused region
are not averaged away. Results are discarded if the stack changes.
Suggestions are shown only when both the suggested frame and its reference
are included; changing a checkbox updates the displayed suggestions.

Clearing the stack removes review status. Load at least two frames to start another review.

### Zooming and Panning

- **Zoom In/Out**: Mouse wheel over the source or result image, including with `Ctrl` held
- **Result zoom controls**: In the single-result view, use **−** and **+** below
  the image (or focus a button with Tab and press Space). At 100%, one image
  pixel corresponds to one physical screen pixel, even when the view uses a
  reduced preview. Click the percentage to switch between 1:1 and Fit to
  Window. The zoom buttons are disabled when no result is displayed or the
  corresponding limit is reached. Zooming keeps the view centre in place
  where pan bounds allow.
- **Magnifier.** Press and hold the left mouse button or touchpad without moving. Once the magnifier appears, drag to inspect another spot. Use the wheel to change magnification or `Ctrl` + wheel to resize the square. Each canvas remembers its own size.
- **Fit to Window**: Middle-click the image
- **Pan.** Drag either image with the primary button or scroll with two fingers. Holding Space while the pointer is over the canvas readies it for immediate dragging. Right-drag also pans the source image. The result supports dragging with both mouse buttons, and a single right-click opens its menu.

For large source images, the magnifier starts at native 100%; its percentage
describes device pixels per original pixel. The main view can reach 800%.
JPEG and RAW stacks open with bounded previews when available. Original pixels
load on a worker when closer inspection needs them, and the view receives only
the visible region. The selected original is retained for repeated inspection;
changing or clearing the source releases it. The first original decode still
requires enough RAM and can take longer than opening its preview.

### Synchronized Navigation

When you navigate in the source panel, the result panel shows the corresponding result frame if available.

---

## 6. Wipe Compare View

> **What this chapter does:** compares an original photo and a result side by side, split down the middle. **Read it when:** the result looks misaligned or ghosted, or you are choosing between two results.

The Wipe view overlays two images in a single frame with a draggable vertical divider, making misalignments and quality differences directly visible across the split.

### Opening the Wipe View

1. Render at least one result (fusion or registration)
2. Press the **Wipe** toggle in the top-right corner of the result panel title bar
3. The result area switches to the compare view; press **Wipe** again to return

### Reading the View

- **Side A (left of the divider)**: a source frame — by default it follows the source panel slider — or any output
- **Side B (right of the divider)**: the output selected in the Output list — a new render selects itself — or any output
- **White divider + round handle**: drag horizontally to move the split
- Dragging edges that jump across the divider reveals registration errors that are hard to see in side-by-side panels

### Choosing What to Compare

The bar at the bottom of the compare view has one row per side, each starting with a list:

- **Side A** — **Source frame** (default) shows a source frame of B's output: check **Follow source** to track the source panel slider, or uncheck it to lock side A to any frame with its own slider. Or pick any output by name, for example to compare two fusion methods.
- **Side B** — **Selected output** (default) shows the output selected in the Output list. Or pick any output by name; it stays on B when new renders arrive.

When both sides show outputs of the same size, they share one geometry. Outputs of different sizes are fitted separately, and Wipe says so.

Both sides update live: new renders, source-slider moves, and frame deletions are reflected immediately.

Historical outputs use their own source frames; they cannot follow a current
source stack that does not match the output.

If the selected output has no available source image, Wipe reports that the
source is unavailable. When the position of a registration crop is unknown,
the source and aligned images are fitted separately while preserving their
proportions, and Wipe reports that the crop position is unknown.

### Zooming and Panning

The compare view shares one transform for both images:

- **Zoom** with the mouse wheel or `Ctrl` + touchpad scroll, around the cursor.
- **Pan** with a two-finger scroll or by dragging anywhere outside the divider.
- **Reset**: double-click
- **Flip**: hold **Space** with the pointer over the view. The side the pointer is not over fills the whole view at the same zoom and pan; release to return to the split. Flipping the same pixels in place makes small shifts, halos and noise changes easy to see.

Wipe mode and ROI mode share the result panel, so entering one exits the other. Clearing the stack also exits wipe mode.

---

## 7. Image Registration

> **What "alignment" means:** moving the photos so they line up on top of each other. **Read it when:** results look ghosted or shifted. For a first result, keep the default and skip ahead.

Alignment (registration) lines your photos up: handheld shots shift and tilt a little each time, and the app nudges them into the same position before combining. Without it, the result shows double images (ghosting). For a first result, keep the default and come back here only if the result looks doubled.

Hover over an output to see the registration device and the fusion device.
The details also identify GPU-assisted ECC resizing and registration reused
from the session or cache.

### Registration Methods

The workspace shows **No alignment**, **ECC**, **OpenFocus (fast)**, and **Match Frame Sizes (Crop Only)** by default.
For **Homography** or **Homography → ECC**, go to
**Settings → Advanced Settings → General**, check **Enable legacy features**, and click **OK**.
An older project or template keeps its saved alignment choice and parameters. Its archived method stays locked until you enable legacy features. Turning legacy features off while the workspace uses an archived method switches that workspace to OpenFocus alignment.

#### ECC (accurate, a bit slower)

Nudges one frame at a time until it lines up with the reference frame. Good for the small movements of handheld shots; more accurate, a bit slower.

During desktop fusion, ECC can relax a positive scale-change limit when a transform gives a strong match with enough overlap. If ECC finds no usable transform, the desktop default is to stop. With **Continue with unaligned frame** selected under **Rejected frame handling**, fusion keeps the frame and applies the previous frame’s accumulated transform. The result details show the fallback and its reason.

#### Homography (advanced)

Finds matching features in the photos first, then straightens each photo. Faster than ECC at first alignment when there is a clear perspective change (for example, shooting a tabletop at an angle). If there are few clear features, use ECC instead.

#### OpenFocus alignment (default — try this first)

This fast method shifts photos horizontally and vertically, rotates them and adjusts their size to correct modest misalignment. It crops the edges by default.
The search range defaults to 3% of the frame width horizontally and 3% of its height vertically. Use `--align-shift-limit` to change the range in the CLI. Successive shifts can add up beyond that range. For larger changes in perspective, try Homography.

The details below are only needed for error messages or command-line use:

- By default, desktop registration stops the stack if alignment rejects a frame. Read the frame number and reason in the error message, check that source photo, and retry. Frames are numbered from 1 in processing order. Geometry defaults to frame 1; later frames are compared with the previous aligned frame. Low texture, repeated patterns, blocked views, large moves, or focus changes can still cause a wrong match with no error, so inspect the result.
- The CLI defaults to `continue`. Use `--align openfocus --align-param 'failure_policy="fail"'` to stop the stack on a rejected frame.
- Set **Reference frame** to a 1-based number in processing order to anchor alignment to that frame. Frame order is preserved; brightness equalization uses its own reference. Every batch stack must contain that number or the item fails. CLI example: `--align openfocus --align-param reference_frame=3`. A reference frame cannot fix parallax or a bad match; inspect the result.

For a single, non-grouped CLI render with registration, `--alignment-report FILE` saves the per-frame results.

### Enabling Registration

1. In the right panel, locate the **Registration** group
2. Choose **OpenFocus (fast)**, **ECC**, **No alignment**, or **Match Frame Sizes (Crop Only)**. With legacy features enabled, you can also choose **Homography (Legacy)** or **Homography → ECC (Legacy)**.
3. Adjust the OpenFocus reference frame and search limits in **Settings → Advanced Settings → Registration**.

### When to Use Registration

- Your images have visible misalignment
- Images were captured handheld
- The framing or perspective changes slightly between shots
- Results show ghosting or doubling artifacts

### ROI (Region) Rendering

**Preview ROI** prepares the included frames with the current registration
method and its parameters, and uses the current fusion method's exposure-matching setting
to choose the brightness reference. With **No alignment**, ROI selection uses the original
frames directly. Changing the stack, included frames, registration method or
parameters, downscale width, frame order, sensor cleanup, or exposure-matching
setting discards the old ROI stack. Entering ROI again prepares a new one. The
selection limits the fusion area. Registration, when enabled, prepares the full frames first.

### Registration Settings

Access additional settings via **Settings → Advanced Settings → Registration**:
- **Downscale Width**: Control preprocessing resolution (default: 1024px)
- Lower values = faster processing, potentially lower accuracy
- Higher values = slower processing, potentially higher accuracy

---

## 8. Image Fusion Methods

> **What this chapter does:** picks a way to combine your photos into one. **Read it when:** the default result is not good enough, or you want to know what a method does. How each method works internally is in the appendix; you do not need it for a first try.

OpenFocus A, B and C, Guided Filter, GFG-FGF, DCT and DTCWT are the stable
fusion methods. In **Settings → Advanced Settings → General**, select
**Enable experimental features** for StackMFF V4 or **Enable legacy features**
for StackMFF V1/V2/V3. Use `--experimental` for V4 and `--legacy` for V1–V3 in
the CLI. A fresh desktop profile uses **OpenFocus B** with **OpenFocus alignment** registration.

### Which method should I pick? (plain-English version)

You do not need to know what the methods are called or how they work. Pick from this table, render once, and only switch if the result is not good enough:

| Your situation | Try first | Settings |
|---|---|---|
| First time, no idea which to pick | OpenFocus B (default) | Leave everything; just render |
| Many photos, want it fast | Guided Filter or GFG-FGF | Start with the default base window (Guided Filter) or kernel size (GFG-FGF) |
| Fine textures, hairs, small details matter | DCT | Leave the kernel size |
| A scene with many layers of detail | DTCWT | Leave the levels (4) |
| Want AI to choose one source frame per pixel | StackMFF V3 (Legacy) | Enable legacy features in Advanced Settings → General, then select **Hard pick (single frame)** |
| Want to try the newer experimental AI method | StackMFF V4 (Experimental) | Enable experimental features in Advanced Settings → General and start with the defaults |
| None of the above looks right | OpenFocus A or C | Leave smoothing; A's smoothing currently has no effect |

Start with **OpenFocus B** and try a different method before tuning its settings. If you adjust a setting, render once and check the result before changing it again.

The details under each method name are for when you are curious or tuning parameters. You do not need to memorize what DCT or DTCWT stand for.

### Guided Filter

- **Algorithm**: Uses guided filtering for edge-preserving fusion
- **Best for**: General purpose, balanced speed and quality
- **Advantages**: Good edge preservation, fast processing
- **Base window** sets the size of the box filter that separates base and detail (odd values from 1 to 51).
  - Smaller kernel: More local detail, potentially more noise
  - Larger kernel: Smoother results, better noise suppression

### DCT (Discrete Cosine Transform)

- **In one sentence**: combines the fine textures of your photos separately, for detail-rich images.
- **Best for**: texture-rich images and scientific imaging, where fine texture must survive.
- **Parameter**: kernel size controls the processing window; leave it at the default first.

### DTCWT (Dual-Tree Complex Wavelet Transform)

- **In one sentence**: splits photos into coarse and fine layers and combines each layer, for complex scenes.
- **Best for**: scenes with many levels of detail.
- **Parameter**: wavelet levels (1–6, default 4) in the right panel. Start at 4. See the [DTCWT fusion rule in Appendix B](#dtcwt-fusion-rule).

### GFG-FGF

- **In one sentence**: guesses roughly where each photo is sharp, then builds the result from the sharpest photos; boundaries stay crisp and it is fast.
- **Best for**: microscopy and images with clearly separate focus regions.
- **How it works (advanced)**: implementation of Fu et al. (*Laser & Optoelectronics Progress*, 2024); the formulas are in the appendix. Focus and weight maps are processed in bounded windows, but source data, output, decoding, and working buffers still need RAM and temporary disk space that grows with the job. See [GFG-FGF](FUSION_METHODS.md#gfg-fgf-memory) and [Memory](PERFORMANCE.md#memory).
- **Parameter**: kernel = how much area the rough focus guess looks at; leave at the default first.

### StackMFF (V1, deep learning, advanced)

- **In one sentence**: the model scores how sharp each photo is and uses those scores to blend the photos’ brightness.
- **Good to know**: there are no parameters to tune. The model takes color from the frame whose brightness is closest to the blended brightness. Shuffling frames leaves the blended brightness unchanged. When two frames tie for closest brightness, the first of them supplies the color. The model has about 156,172 parameters, and large stacks benefit from GPU acceleration.

### StackMFF V2 (deep learning, advanced)

- **In one sentence**: the AI guesses which layer each spot should be in focus at, then takes the nearest photo.
- **Important**: **keep the original focus order** — this method does not allow reversing, and frame order affects the result.
- **Depth maps**: supported; reports the sampled focal layer.
- **Best for**: continuous focus sweeps where a very small, fast model matters.
- **Requirements**: ONNX Runtime and the bundled ONNX model.

### StackMFF V3 (Legacy)

- The model estimates how likely each frame is to be in focus at each pixel. Choose **Enable legacy features** in **Settings → Advanced Settings → General** to use this method.
- **AI output mode** (right panel, also available for V4)
  - **Soft blend (weighted)** is the default. It mixes pixels from the source
    frames using their probabilities as weights, which can smooth transitions.
  - **Hard pick (single frame)** — each pixel comes from one source frame.
    In tile overlaps, the more interior tile wins instead of blending pixels.
    This can reduce mixed-color halos on fine edges but can also create jagged
    edges or tile seams; it does not guarantee correct occlusion. Compare a
    region and use retouching to repair local defects.
- **Best for**: Per-pixel selection or blending of focus frames
- **Inference scale** defaults to single-scale inference. You can also choose dual-scale inference.
- **Requirements**: ONNX Runtime and the bundled ONNX model.

### StackMFF V4 Flash (experimental)

V4 uses streaming neural inference at a single scale. Choose **Soft blend**
for probability-weighted pixels or **Hard pick** to use one source frame per
pixel. V4 supports focus-position depth maps. On the CLI, use
`--method stackmffv4 --experimental`.


For large stacks, leave space in the temporary directory for source frames and
any additional aligned or corrected frames. With the directory left on
**Automatic**, a render looks for a temporary directory with room for its
estimated frame cache and staging before any stage starts. It considers the
system temporary directory and writable fixed local disks, with the source disk
first among those disks. If no directory fits the full estimate, later stages
can choose a directory based on their own needs. On a disk, OpenFocus uses an
`OpenFocus-scratch` folder at the drive root. If that folder is unwritable or
leads to another filesystem, OpenFocus tries the per-user cache folder
(`~/.cache/OpenFocus/scratch` on Linux) on the same disk. On Linux, a RAM-backed
temporary directory (tmpfs) is used for a render larger than a quarter of the
computer's memory only when no disk has room
because its files occupy memory. The log records the chosen folder. An
explicitly selected directory stays in the settings. If it becomes unavailable,
OpenFocus warns and temporarily uses the system temporary directory; each new
job retries the saved choice. A full selected disk is not replaced automatically.
Choose an existing writable folder under **Settings → Advanced Settings →
General → Working storage → Temporary directory** if a storage error occurs. Free-space
checks are estimates, not reservations; space may run out later. Existing
frames remain in their original directory until released.

Before a full render starts, OpenFocus estimates the temporary space it will
need and compares it with the space left after its safety reserve. When space
looks low, **Low temporary storage space** shows the directory, the space
available and the estimate. **Choose another directory** opens a folder picker;
the folder must exist and be writable, and its space is checked again before
the render starts. You can keep the new folder for future renders or use it for
this render only. **Continue anyway** is available when the estimate does not
establish that the required storage is insufficient. When automatic selection
could use more than one volume, OpenFocus warns if all available volumes look
short of space. If their capacity differs, the result may remain unknown until
the run starts. On macOS, automatic volume discovery runs in the background
before rendering, keeping the interface responsive. A chosen directory is
also checked before rendering. Caches may be disabled and processing can still fail if storage
fills. Automated preview drafts, ROI renders and **Compare all** do not ask. On the command line, warnings go to
standard error and do not stop the run; batch warnings identify each folder.
Grouped fusion skips this advisory estimate but separately checks its estimated
temporary TIFF space against free space after the system reserve. Insufficient
space fails before writing and cleans intermediate work; this is not a disk
reservation, so later disk use can still cause failure. Use `--temp-dir DIR` to choose a directory
for that invocation. The command line
does not use the GUI's Temporary directory setting.

Each neural tile uses every frame. Source frames and alignment scratch can be disk-backed, but free disk space and available memory still limit stack size. V2 spatial tiling approximates whole-image inference.

### OpenFocus A / B / C

- **OpenFocus A**: uses a multiscale focus response and blends low-detail backgrounds; ties keep the first frame, and 16-bit precision is preserved.
- **OpenFocus B**: blends neighboring frames guided by a smoothed depth map. It keeps a large blurry area on one frame where switching between frames would show; the live preview shows this only in part.
- **OpenFocus C**: combines source detail across a multilevel weighted pyramid.
- **Recover hidden detail** (OpenFocus B, off by default): a near object's blur hides the background beside it. This setting adds back the background's fine detail from the photos that still show it through the blur. Try it when stems, needles or hairs stand in front of a detailed background and have a blurry band around them. It can help a lot with such blurry areas, but not in every stack. The render takes roughly two to five times as long, and small pieces of detail can show up where they look out of place, so compare the result with and without the setting. To add detail only where you want it, leave the setting off and use the **Detail Brush** in the retouch window. The color of the band stays, and detail that no photo shows cannot come back. If the files do not record the focus distance, load the stack with the nearest photo first. The live preview does not show the effect. CLI: `--param recover_detail=true`.
- **Parameters**: A and B expose Radius and Smoothing; B also exposes Feather.
  The defaults are R8/S4 for A, R8/S4/F3 for B and S4 for C. A currently ignores
  Smoothing. B smooths its depth map and C smooths its multilevel fusion weights.
  C has no Radius control.
- **Smoothing levels**: The desktop controls move one whole level per click. If
  a saved level is fractional, the field shows the nearest integer and its tooltip
  gives the exact value. Rendering and saving use that value until you edit Smoothing.

OpenFocus alignment is the default registration method for A/B/C. ECC is always available; Homography and Homography → ECC require legacy features.

Each method remembers its own settings. For example, use `--method openfocus_b
--param radius=8 --param smoothing=4 --param feather=3` in the CLI. Existing
saved values are converted to the new units when read.

**Match exposure** remembers its on/off setting for each method and applies
before fusion as well as before align-only output. All methods use the first
included frame in processing order by default. Move the input slider to a
different frame and right-click the preview or its source list entry to set
the reference. The preview shows an **Exposure matching reference** badge on
the active frame. Projects save an explicit selection. If the selected frame
is outside the current render, the first processed frame is used. Use the same
menu to return to automatic selection.

**Inter-frame RGB balancing** in Render Settings is off by default. When
exposure matching is on, this option matches each color channel's mean to the
same reference, for fusion and align-only output alike. The default uses one
gain per frame and maintains the channel ratios. The optional **Remove
brightness drift** option adjusts the result's low frequencies after fusion.
OpenFocus A/B/C use the first processed frame for that correction. Other
methods use the last.

**Automatic defect repair** in Render Settings is off by default. It looks
for isolated bright or dark pixels that recur at fixed coordinates and replaces
them with each input frame's neighborhood median before alignment. In stacks of
five or more frames it also finds the small soft marks that a camera's JPEG
processing makes of such pixels, which otherwise show as rows of dots. Faint
marks, marks within 8 pixels of the frame edge, and most marks beside other
detail that keeps its place stay as they are. It uses the loaded frames and
needs no calibration image. A small real spot that keeps its place on a smooth area, such
as a highlight on a still subject, can be taken for a mark while other parts of
the picture move, so inspect the result.

**Render settings → Output → Sharpen fused output** applies an unsharp mask
after fusion and before conversion to the output bit depth. Sharpening is off
by default. When enabled, a slider and percentage field adjust the strength
from 0% to 200%. At 0% the result is unchanged. At 100% the strength matches
earlier releases. Higher values may amplify noise and halos. The project and
desktop preferences remember the strength independently of the on/off switch.
Batch processing also offers both controls. The CLI equivalents are
`--sharpen-output` and `--sharpen-strength PERCENT`.

### Alignment only (no fusion)

Select **Alignment only (no fusion)** to add a registered stack to the output
list. OpenFocus reuses the stack from a completed render if the frames and
registration settings match. When **Match exposure** is on, the aligned
frames are brightness-matched to the exposure reference before they are shown
or exported; the cached alignment keeps the unmatched geometric frames. The
mode initially carries over the current exposure matching option. If you
change it here, the mode remembers that choice. Frames are available for
review and are written on export. Matching also applies when Image
Registration is set to **Align and crop**.
Save the entry to create one folder inside your chosen destination. Original
filename stems are retained, with the extension of the format you select.

### Selecting a Fusion Method

1. In the right panel, locate the **Fusion** group
2. Pick a method from the **dropdown** (exactly one is always selected;
   the first entry registers without fusing)
3. Adjust the parameters shown for the selected method as needed.
4. Click **Start Render** to process

### Algorithm Comparison Guide

| Algorithm | Speed | Quality | Best For |
|-----------|-------|---------|----------|
| Guided Filter | Fast | Good | General use |
| DCT | Medium | Good | Textures |
| DTCWT | Medium | Very Good | Complex scenes |
| GFG-FGF | Fast | Good | Focus regions |
| StackMFF (V1) | Slow (GPU) | Not benchmarked here | Luma is order-invariant; chroma may differ on luma-distance ties |
| StackMFF V2 | Fast (GPU) | Not benchmarked here | Continuous sweeps with a tiny model |
| StackMFF V3 (Legacy) | Slow (GPU) | Excellent | Per-pixel selection or blending |
| StackMFF V4 | Depends on stack and device | Depends on stack | Streaming neural fusion, soft blend or hard pick |
| OpenFocus A | Depends on stack | Depends on stack | Multiscale focus response and low-detail blending |
| OpenFocus B | Depends on stack | Depends on stack | Depth-guided blending of neighboring frames |
| OpenFocus C | Depends on stack | Depends on stack | Source blending using the final depth map |

Open **Tools → Compare methods** to adjust several methods independently.
The toolbar controls alignment and the area to process. The controls above the results change the view. Select a result to inspect it or adopt its settings.
Each method's name, parameter labels and controls stay together when the window
narrows. Changes update the preview automatically. **ROI preview (fast)** fuses
the selected area with surrounding context; **Full-image fusion** checks the
whole-image result and lets you inspect another area without rendering again.
ROI results can differ from full-image results because exposure statistics and
some algorithms depend on the image extent.
The comparison opens in full-image mode and shows the whole result. It selects
methods with compatible workspace results and uses their saved settings and
aligned image coordinates. Switch to detail view to inspect a crop. Moving the
inspection square or changing the preview size updates existing results while
other methods fuse.

Use **Preview size (px)** above the right panes to choose a square size from
160 to 960 pixels, by dragging the slider or entering a number. All methods
use the same size and wrap to fit the available width. The size is remembered
for the next opening. Changing it keeps the current magnification and adjusts
the inspection square around its centre, clamped to the image boundaries.

Press **F11** or the **Fullscreen (F11)** button to use the whole screen; the
button text switches to **Exit fullscreen (F11)**. The title bar can also
maximise the window. **Esc** leaves fullscreen first and only closes the dialog
on a second press. Returning from fullscreen restores the previous window size,
and the result grid reflows to the available width either way.

The workspace displays a selection hint: click a result, or focus it with `Tab`
and press `Enter` or `Space`, to select or deselect it.

Left-drag the source image to move the white inspection square; releasing the
button keeps it in place. The right panes show exactly that region from the
same aligned stack. Use the wheel to change the region's magnification,
right-drag to pan the source, **Ctrl+wheel** to zoom the source, and **F** to fit.
Switching source frames or resizing the window preserves the selection.
Cancel stops further work; closing waits for the current native operation to
return safely.

### Live Fusion Preview

During a full OpenFocus A, B, or C render, the result pane shows a sampled
grayscale focus map and the source list follows the current participating
frame. The source pane holds its frame during a drag or loupe gesture.
OpenFocus B reveals the focus layers as it blends them. Selecting an earlier
output while the live map is visible returns to that output for the rest of
the render. The completed image appears in output history and can be exported.


### Live Preview

Load at least two images, then choose **Live Preview** in the action bar. In the preview window, choose OpenFocus A, B, or C and adjust its parameters or the range of frames in the substack. Select **Apply Parameters** to transfer those choices to the workspace, then use **Start Render** to create a full-resolution result you can save.

---

## 9. Image Transformations

> **What this chapter does:** rotates, flips, or shrinks the whole set of photos together. **Read it when:** photos are the wrong way up or too large and slow.

### Rotation

1. Go to **Edit → Rotate and Flip**
2. Choose rotation type:
   - **90° Clockwise**: Rotate all images 90 degrees right
   - **90° Counter-Clockwise**: Rotate all images 90 degrees left
   - **180°**: Flip images upside down

### Flipping

1. Go to **Edit → Rotate and Flip**
2. Choose flip type:
   - **Horizontal Flip**: Mirror left-to-right
   - **Vertical Flip**: Mirror top-to-bottom

### Resizing

1. Go to **Edit → Resize**.
2. Choose a 2K, 4K or 8K preset, or enter a scale percentage. Presets specify
   the longest side in pixels and preserve the aspect ratio.
3. Presets larger than the available base images are disabled; the available
   resolution option restores those base images without upscaling.

### Transformation Order

Transformations are applied to the entire image stack, maintaining alignment between frames.

---

## 10. Retouching, Labels and Annotations

> **What this chapter does:** fixes small flaws on a result and adds text labels, scale bars, and watermarks. **Read it when:** the result exists and you want to finish it.

### Retouching the Result (Edit → Retouch Result → Output in This Workspace…, `Ctrl+T`)

Fusion can still leave a local defect — a halo around a high-contrast edge,
a bristle taken from the wrong frame, noise in a flat area. The workspace
copies pixels from the exact frames that produced the selected result:

The workspace opens as soon as the result and any available thumbnails are
ready. Thumbnails use existing source previews where present, and the selected
frame's thumbnail is replaced with its processed pixels once the frame resolves.
Only the source frame you select is resolved, in the background; at most two
resolved frames stay cached. Some actions still read every frame on demand, for
example **Auto background**, checkpoint save/load, or turning on the sharpness
reference.

1. Select one output and click **Retouch Result…** in the output header, or press
   `Ctrl+T`. You can also right-click an output and choose the same action. The
   menu and shortcut require one selected output.
2. The source frame is on the left, the result on the right. Both share zoom
   and position: wheel zooms, right/middle-drag (or Space+drag) pans, `F`
   fits, `1` shows 100 %.
3. Pick a numbered frame, drag the frame slider, or press `,` / `.`. The
   selected source loads in the background; its thumbnail appears when it is
   ready. A large photo first appears as a blurry preview and becomes sharp when it
   stays selected for a moment. You can navigate or close the workspace while it loads. Painting is
   available once the selected frame is ready. A stroke is locked to that
   frame and the current brush settings until the stroke ends.
4. Choose **Source Brush** (`B`) or **Restore Brush** (`E`). Diameter,
   hardness and opacity have both sliders and numeric fields; `[` / `]`
   adjusts the diameter. Hold `Ctrl` and scroll up to increase the diameter or
   down to decrease it; the wheel alone zooms. The restore brush returns pixels
   to the image you opened, not to an older output.
   For a place that is only blurry, try the **Detail Brush** (`D`), described
   below.
5. Hold `Tab` to see the result before this session and `Alt` to peek at the
   source frame. The sharpness reference is optional, covers only the source
   canvas and uses one shared scale for every frame.
6. `Ctrl+Z` / `Ctrl+Y` undo and redo whole strokes. **Restore All…** is one
   undoable step. **Apply as New Output** adds an entry named
   `<name> · Retouched N` and selects it; the original stays untouched. The
   new entry is marked *Not exported* until you export it from the main
   window, and OpenFocus protects it from automatic history eviction and
   from quitting without a decision.

**Open shortcut help**, next to **Before** in the toolbar, lists navigation,
frame selection, brush and editing shortcuts. Hover over a control for its help.

Apply the retouch as a new output, then select it and choose **Save As**. Select layered TIFF in the format list to save the result with its source frames.
Live labels and scale bars are not included; unsaved annotation changes remain
protected. An active watermark blocks this export; remove it or export a normal
image/image stack instead. Source geometry and validity masks are retained. The result and
sources must be opaque RGB or grayscale images with matching 8-bit or 16-bit
depth, and each source rectangle must fit within the result. Export supports
up to 128 sources; source names are limited to 255 characters and
cannot contain NUL or characters outside the Basic Multilingual Plane, such as
many emoji. It refuses unsafe contexts and jobs estimated to exceed 512 MiB
of working memory or the available RAM budget, reporting the failure instead
of writing an incomplete export.
Structure and the conservative working-memory estimate are checked from
metadata before full-resolution pixels are loaded. The 512 MiB limit is an
estimate, not a measured peak or a cap on all decoding memory; pixel validation
still follows. Cancellation may wait for an active decode or encoder call.
GIMP 3.2.6 on Windows imports the 8-bit and 16-bit layers, including their
offsets and transparent registration fill. The result is visible and source
layers are hidden; GIMP also adds a visible Background layer. Other editors
have not been tested.

The **Detail Brush** (`D`) helps where the result is blurry beside a near object.
Copying a photo there with the Source Brush would also copy the blur of the near
object. The Detail Brush adds only the photo's fine detail and keeps the color and
brightness of the result, so a pale or dark haze stays. Places that were sharp
before you started retouching do not change.

- **Recover Whole Picture** adds the detail everywhere at once, the same as stacking with
  **Recover hidden detail** on, as one step that can be undone. Then paint with the
  Restore Brush where something looks out of place. This is quicker than painting when
  most of the picture gains from it. It needs a result of OpenFocus B. A message then
  says how much of the picture changed; `Ctrl+Z` and `Ctrl+Y` take the detail out and
  put it back.
- **Show changes** tints every place where retouching changed the result, with any tool.
  Hold `Tab` to see the result as it was before.
- Start the stroke on the blurry place or right beside it. With **Choose the photos
  automatically** on, every place takes its detail from the photos that show it best.
  In a result of OpenFocus B the first stroke adds what **Recover hidden detail** would
  add there. A blurry place that this has nothing for gets the softer detail of a second
  stroke right away. The first stroke in an area can take a few seconds to appear, longest with
  large RAW stacks, because many photos have to be read. You can keep painting
  meanwhile, and later strokes nearby appear sooner. `Esc` drops a stroke that is still
  waiting.
- Paint the same place again to add more. This finds detail that the first stroke
  leaves out, but also more small pieces that look out of place. Beside near objects it
  brings back softer and fainter detail, such as in dark places. Right at the edge of the
  object little comes back, because its blur hides most of the background there. A message says when
  no photo has fine detail to add.
- If a photo on the left shows the place clearly, without the blur of the near
  object, copy it with the Source Brush instead. That also brings back larger
  shapes, which the Detail Brush does not add.
- The Detail Brush keeps its own **Hardness**. It starts at 85%, because a soft edge
  would leave a blurry seam.
- Where a fusion mask left photos out of the stack, **Recover Whole Picture** and the
  automatic choice use only the other photos.
- Turn the automatic choice off to add only the detail of the photo selected in the
  filmstrip.
- Raise **Detail strength** for faint detail. High values also show more noise.

Some of the added detail can look out of place, for example a short piece of a hair
whose other parts are hidden in every photo. Undo that stroke, or paint over the
piece with the Restore Brush. Detail that no photo shows cannot come back.

For a local tonal correction, select **Exposure brush**, set its amount in
hundredths of a stop (100 doubles the pixel values, -100 halves them), and
paint on the result. The preview updates as you paint. Each stroke adjusts the
current result once, even where its dabs overlap; another stroke builds on it.
Use the brush opacity and hardness to control the blend. Highlights can clip
when brightening. Hold **Before** to compare with the result as opened, press
Escape during a stroke to cancel it, or use undo and redo after the stroke.
These are pixel edits, not adjustable layers. Apply as New Output and export
the new entry to save the edited pixels; a project does not store those pixels.

**Result adjustments…** changes the entire current retouch result. Controls are
on the left and the sampled preview is on the right. Adjust exposure, contrast,
highlights, shadows, saturation and color temperature; enable **Wipe comparison**
and drag the divider to compare before and after. The wheel zooms, dragging the
image pans and double-clicking resets the view. **Reset Default** clears the
adjustments. Extreme values can clip highlights or shadows.
**OK** applies the adjustment as one undoable edit; **Cancel** leaves the
result unchanged. During processing, Cancel requests a rollback. The full
image must fit within the retouch history's memory limit for this undoable
operation. Publish and export the result as described above.

Provenance travels with the output: the aligned frames, ROI crop/paste
offsets, DCT edge trimming and bit depth are recorded when the result is
rendered. Batch files, legacy results and align-only folder entries have no
recorded source, so they are listed as unavailable instead of being guessed
from the current stack. Unapplied strokes and undo history are session-only;
saving a project does not store them.

For an existing image file, choose **Edit → Retouch Result → Fused Result from File…**, then select
the result and one or more source images. The sources must already be aligned
to the result on the same pixel grid; matching dimensions alone cannot prove
alignment. Single-page PNG, TIFF, JPEG and BMP images with matching upright
dimensions, channels and 8-bit or 16-bit depth are accepted; EXIF orientation
is applied when loading. Alpha and multipage images are not supported. The
selected frames are user supplied, not recorded render provenance. Apply
creates a separate unexported output; save it from the output list. The chosen
files are protected against overwriting during this session, including depth-map
and 3D mesh exports.
As with other results, project files do not store these pixels or brush history.

### Replacing the Background (Auto background)

Stacking sharpens the background along with the subject. The background of a
stacked image is often a patchwork of different blurs, with a halo around the
subject. **Auto background…** in the retouch workspace replaces it with one real
frame from the same stack. The subject stays exactly as stacked. The background
is derived from a frame and the stacked result; processing may reconstruct,
adjust, and blend its pixels.

Background replacement works best for isolated macro or microscope subjects against broad bokeh or a clean, solid color. Examples include insects, fungi, flower stamens, and specimens on slides. If detail fills the frame continuously from near to far, keep the original stack and touch up local background flaws with the **Source Brush**.

1. Open the result in the retouch workspace and click **Auto background…**.
2. Under **Background source**, choose a frame selection mode:
   - **Automatic** (recommended) uses the soft background. It uses the sharp one
     if the stack recorded much of the background in focus, or if the subject
     continues into the background past the last sharp frame.
   - **Soft background** uses the frame where the background is blurriest.
   - **Sharp background** uses the frame focused farthest away.
3. Under **Subject edges**, leave **Clean edge halos** on to remove halos along the subject's edges. It
   never goes beyond what the frames recorded. Turn it off to keep the stack's
   own edge look.
4. Tick **Keep soft parts attached to the subject** when parts of the subject
   sit just outside the depth of field, such as the knob at the end of a spine.
   It can also keep background objects next to the subject as stacked, so check
   the result.
5. Click **Replace background** to see the current processing stage. Large stacks
   can use the configured scratch directory for focus analysis tables and aligned
   frames while processing at the result's full resolution. **Cancel** stops the
   operation and keeps your current edits.

The change is one undoable step, and strokes you painted on the subject before
are kept. Use the **Restore Brush** to bring back stacked pixels wherever you
prefer them, for example an out-of-focus grass blade in front of the subject.
When the subject fills nearly the whole frame, as in a ground-level forest
scene, the image is left as stacked and a note says so.

If you open Retouch on an output that was already retouched, Auto background
analyzes the stacked result it came from and lays the new background onto your
retouched image. Brushing on the subject is kept, and an earlier background
replacement is never analyzed again, so running it twice does not build up
halos.

After a run, **Show missing data** tints the places no frame saw cleanly. These
are the places to check or retouch by hand:

- magenta: background no frame recorded without the subject in the way
- cyan: subject hidden from the camera
- yellow: subject beyond the focus range of the stack
- slate: areas too smooth to judge

**Save missing-data map…** writes the tinted preview and one black-and-white
mask per colour. Auto background needs the frames that made the result and is
not available for region (ROI) results. New background checkpoints restore the
exact image, reachable history and diagnostics without recomputing the background.

The command line does the same without the GUI: add `--auto-background` to a
fusion run (see [Command Line Interface](#14-command-line-interface)). It uses
the same defaults (Automatic, edge halos cleaned, soft parts not kept), and
`--save-stacked` and `--missing-data-map` also write the stacked result and the
missing-data map.

### Managing Labels

Open **Tools → Labels** after loading images or producing a result. Each label
has its own target: the source stack, the registered stack, or output results.
Output labels can apply to all results or to the selected result by its name;
renaming or reordering that result does not change the association.

Use **Content** for the label list and text, **Apply to** for the target,
frame range and numbering, and **Appearance** for the style and position.

Use **Add** to create another label, select an entry to edit it, and use its
checkbox to enable or disable it. Enter fixed text or insert `{value}` for a
frame number. The number is the starting value plus the zero-based frame index
times the interval; a single output always uses the starting value.

Choose all frames, the current frame, or a custom range such as `3-5,8`.
Invalid or unavailable frame numbers prevent applying the draft. Current and
custom ranges follow the selected source identities when the stack is reordered;
all-frame labels also apply to appended frames. Missing targets stay associated
with their original identities until you explicitly choose a new target.
Each historical registered stack uses its own recorded frame identities when
exported, even when another stack is selected. If identities needed by a
frame-bound label are missing, that export reports an error instead of placing
the label on the wrong frame. An inapplicable or disabled label does not block
transparent PNG export; an applicable label still does.

The preview uses the actual target. Navigate with Previous/Next or type its frame
number. **Fit** uses a bounded thumbnail; **100%** displays the original region
at one source pixel per device pixel, and can show loading or an error. Drag to
pan. Position and font size use image pixels. Existing large coordinates and
sizes are preserved when editing; an invalid position is reported for correction.
New labels start with a size based on the previewed target image. The chosen
size is saved with the label when you apply it.
A fallback font or an unsuccessful draw is reported. Labels preserve the
original bit depth when exported as PNG or TIFF.

**Apply and Close** commits the complete draft as one undoable change. Cancel,
Esc and closing the dialog discard it. Selecting another label keeps your draft
edits. **Delete** removes only the selected entry, including the last entry.
The menu removal actions clear source labels, registered-stack labels, output
labels, or all labels independently and can also be undone. Applying labels changes the session display;
export an image to write the annotations to a file.

Labels, Scale Bar and Watermark can update their Fit previews during fusion.
At 100%, available original pixels appear immediately. If the original still
needs to be decoded, the Fit image stays visible while the decode waits.

---

## 11. Settings and Configuration

> **What this chapter does:** changes theme, language, speed-ups, and advanced options. **Read it when:** the app is slow, runs out of memory, or you want a different look. First-time users can leave the defaults alone.

In **Settings → Advanced Settings → General**, **Enable experimental features**
unlocks experimental fusion methods. **Enable legacy features** unlocks StackMFF V1–V3 and archived alignment methods. OpenFocus remembers both preferences and checks the method's dependencies when it starts a job.

**Settings → Theme → Follow system** updates the interface when the operating system changes between light and dark. **Settings → Font size** offers Small (9 pt), Medium (10 pt), and Large (13 pt). **Custom…** previews 8–18 pt alongside the default before applying the size.

**Settings → Advanced Settings**

- **General** — Experimental features, working storage and the output filename prefix. Under **Privacy**, automatic error reports and usage statistics have separate checkboxes. Both start checked. An explicit opt-out stays saved for each. Release builds send an automatic report after a session records an error if you accepted the reporting terms at sign-in or explicitly enabled reporting. A previous native crash requires confirmation.
- **Fusion** — Choose the resource mode and tile settings.
- **Registration** — Set the downscale width. Select **OpenFocus (fast)** to expand the reference frame and search limits.
- **Startup & updates** — Restore the previous stack, choose the import scale prompt and manage updates.

Choose **OK** to save changes. Cancel, Esc or closing the dialog discards them.

**Settings → Advanced Settings → General → Privacy → Share usage statistics** is enabled by
default when no preference exists; an explicit previous opt-out is preserved.
OpenFocus sends only a random installation ID, application version and operating
system to openfocus.top, at most once per day after a successful send. No images,
paths, hardware details or logs are sent. The ID is pseudonymous: reports with
the same ID can be linked. Turn the switch off and choose **OK** to stop future
reports and delete the local ID and send timestamp; enabling it again creates
a new ID. Cancel, Esc and closing discard the draft without changing reporting.
There is no onboarding choice or extra consent dialog. Closing the application
cancels future reports; an already dispatched request may still complete.

An active installation count for approximately 30 days means distinct IDs
that reported during that period, optionally grouped by version. It is an
estimate, not a count of people or all users: offline installations and users
who disable reporting are missing. Failed sends retry while the application stays
open or on a future startup. Updates retain the ID with your settings. Copying
portable settings copies the ID, so
copies may count as one installation; reinstalling retains it only if the
existing settings are kept.

Automatic update downloads run while idle and never install automatically. A completed download remains ready until you explicitly choose **Restart and Update**. Restart protects active edits and unsaved work, then writes recovery data before launching replacement. Cancelling a download or preparation waits for the current safe boundary. An existing complete, newer staged build can be installed offline.

On Windows, the updater builds a separate candidate and moves the portable marker and `OpenFocusData` during the switch. If the switch fails it restores the old installation; if rollback cannot finish, the backup is kept and the app does not restart automatically. A permission prompt may appear once. Cancelling extraction discards incomplete staging and is checked between 256 KiB reads and writes; a blocked disk or network operation can delay it.

Flat-field correction requires a white reference image and is currently unavailable for new corrections. Older projects can replay their recorded correction when the original reference is available.

Sensor cleanup is optional. The defect mask repairs the original sensor-coordinate
frames before registration, while denoising runs once on the fused output frame.
In the desktop application both live in the **Render settings** dialog; the batch
dialog has the same controls.
Select an explicit defect mask to correct known hot or
dead pixels; OpenFocus does not infer a mask from specimen images. The mask must
be a single-channel 8-bit or 16-bit image with the same dimensions as the source:
zero means unaffected and either 1 or the maximum channel value marks defects.
Review its extent before processing. Masks covering more than 10% of the frame,
or defects without an unmasked neighbor, are rejected. Keep the mask at the
original resolution and do not select it as a source image.
For GUI processing, load source frames at full scale when using a defect mask;
the mask is never resized. A defect mask cannot be applied to a GUI stack after
a rotation, flip, flat-field correction, or other source change: reload the
original frames or remove the mask. This also applies to restored projects with
such source histories. Pre-aligned ROI processing cannot be combined with a
defect mask; leave ROI mode and render the full stack. Denoising runs on the
fused output and is unaffected by source history or ROI mode. Cleanup settings
belong to the current session and saved project, not global application
preferences. Batch and CLI process their original inputs separately, with mask
repair before registration and denoising on the fused output.
Defect masks require source files with neutral EXIF orientation. Oriented files,
camera RAW files, and sources whose orientation cannot be established are
rejected because their decoded pixels may no longer match sensor coordinates.
Use source images and a mask in the same known pixel orientation, with neutral
orientation metadata. Denoising alone does not require a defect mask.

The optional sensor denoise is independent of the defect mask, is disabled by
default, and runs once on the final fused frame after quantization and before
output sharpening. Inspect the result at full size to decide whether its
smoothing is appropriate for the specimen. Sensor cleanup preserves the source
files and
8-bit or 16-bit image depth; it is separate from flat-field correction.
The CLI accepts `--defect-mask-path MASK` and `--sensor-denoise`; recipes and
the Python recipe API capture these options. Recipes record a mask fingerprint
and reject a missing or changed mask. CLI cleanup cannot be combined with
transparent input. Grouped processing repairs masks on original frames and
denoises the combined output, not intermediate group results.

Recipes require their output location to be outside every input folder, and
reject an explicitly selected input as output. Choose a separate output location
to protect the source images and avoid including an earlier result on a rerun.
A project's processing settings can be reused as a template or recipe even if
its original sources have moved: **File → Save Processing Template…** stores
the settings without source paths and **File → Apply Processing Template…**
applies them to a loaded stack, while `openfocus recipe create --project`
writes a headless recipe that still needs explicit `--input` paths. Templates
carry the sensor-denoise flag but not a defect-mask path; recipes store the mask
path and its fingerprint. Opening the project itself still
requires its sources and any recorded flat-field reference.

Projects saved with a base-scale file-based flat-field reference still replay that correction on open. Keep the reference file unchanged and in place for project restoration.

**Help → Report a Problem** opens on **Feedback Channels**, with links to the account center and GitHub.
Under **Diagnostics**, **Session log** shows the local log and **Environment Info** shows the system and dependency report.
**Open Logs Folder** is at the bottom next to Close. Copy copies the visible session log;
the local feedback ZIP can contain file paths, so review it before sharing.
Signed-in users can open their account center in the browser to submit feedback.
**Review error report** shows the sanitized diagnostics that will be sent;
nothing is uploaded until you choose **Send to OpenFocus**. Automatic reports
are sent only after a session with an error when enabled. A previous native
crash requires confirmation on the next launch. Reports contain no images,
user file names or paths. See [Privacy Policy](PRIVACY.md) for details.

Each launch writes its own rotating log, so concurrent GUI/CLI jobs keep separate
records. Task IDs link parameters, elapsed time and completed/cancelled/failed
outcomes; unexpected errors include a full traceback. The feedback ZIP also
includes the current crash report and dependency versions. Use **Help → Report a Problem → Open Logs
Folder** or the path shown on the feedback page to find the files. Logs rotate at
1 MB with three backups per process; inactive session logs older than 14 days are
removed. For detailed support logs, set `OPENFOCUS_LOG_LEVEL=DEBUG` before
launch. `OPENFOCUS_LOG_DIR` optionally selects
a different log folder.

### Tile Settings (Memory Optimization)

Tiled fusion is on by default. The status below the controls describes how the selected method processes the image. OpenFocus A, B and C process the whole image on the desktop. Alignment only skips fusion. With any of these selected, you can still set tile size, overlap and threshold for the next compatible method. DTCWT uses estimated memory to decide when to tile, so you can set its tile size and overlap. Its threshold field is disabled. Deep neural stacks can tile below the size threshold. Turning tiling off disables all three numeric fields and preserves their values.

Access via **Settings → Advanced Settings → Fusion**:

- **Tile Block Size**: Size of each processing tile (default: 1024px)
- **Tile Overlap**: Requested overlap between tiles for seamless blending (default: 128 px)
- **Tile Threshold**: Image size above which tiles are used (default: 2048px)

Limits in pixels

- Tile Block Size — 64–16384
- Tile Overlap — 0–min(4096, half the tile size)
- Tile Threshold — 256–131072

**Recommendations**:
- Smaller block size: Lower memory usage, slower processing
- Larger block size: Higher memory usage, faster processing
- Increase overlap if you see visible seams in results

### Registration Settings

Access via **Settings → Advanced Settings → Registration**:

- **Downscale Width**: Preprocessing resolution for registration
  - Default: 1024px
  - Lower for speed, higher for accuracy

### Performance Reference

See [PERFORMANCE.md](./PERFORMANCE.md) for measured throughput and memory
numbers on large real stacks, and practical guidance for deep stacks and
high-resolution input.

The status panel shows used and total physical memory when the operating
system can provide both readings; otherwise it shows `N/A`.

### Diagnosing a slow render

For a single, non-grouped CLI render, add `--profile-performance FILE` to save the stage timings. Use `--log-level debug` for detailed logging during that run. Find the desktop logs under **Help → Report a Problem → Open Logs Folder**. [Performance guide](./PERFORMANCE.md#diagnosing-a-slow-render)

### Resource Mode

**Settings → Advanced Settings → Fusion → Resource mode** decides how
much of the machine a render may use. It never changes the fused image.

| Mode | Behaviour |
|---|---|
| Maximum (default) | Uses every physical core the memory budget allows |
| Balanced | Keeps roughly 20% of the physical cores and a memory reserve free for the desktop |
| Responsive | Uses about half the cores and a smaller in-flight window; slower renders, most responsive machine |

The planner considers physical cores, CPU affinity and quotas, and runs one
parallel layer at a time. Heavy jobs share admission through preparation and
publication; cancelling waits for the active native call to finish. Unknown or
insufficient memory produces a resource error. The selected tile grid stays
unchanged; choosing smaller tiles yourself can change output pixels.

### GPU Acceleration Toggle

OpenFocus B can use an OpenCL GPU for depth resampling, filtering, activity and selection, guided smoothing and source merging when a compatible GPU driver and compiler are available. Full GPU depth processing requires sufficient host and verified device memory. Bounded GPU activity and merging can still run when full depth processing is unavailable. Device failures fall back to CPU.

For StackMFF V1–V4, open **Settings → AI acceleration components** to check the GPU and install the optional pack for this computer. Supported Windows NVIDIA systems can use TensorRT or PyTorch CUDA, Linux NVIDIA systems can use PyTorch CUDA, and Apple Silicon Macs can use PyTorch MPS. Feedback diagnostics record the engine that ran and any fallback. See [GPU support](GPU_SUPPORT.md).

With GPU acceleration enabled, OpenFocus A, OpenFocus C, Guided Filter, GFG-FGF, DCT and DTCWT can use a compatible OpenCL GPU for full-image fusion. OpenFocus C can also use OpenCL for half-resolution depth processing. Insufficient memory, an unavailable device or a device failure can cause CPU fallback. ECC alignment can use a supported GPU to shrink large images before the CPU estimates the transforms.


- Toggle via **Settings → GPU Acceleration**
- Unchecking forces supported fusion methods onto the CPU — useful when GPU drivers misbehave
- The status panel shows `N/A` when no accelerator is used or available, and
  `CPU*` when an accelerator exists but the selected method is CPU-only
- The choice takes effect on the next render and is remembered

### Themes

Choose **Light (default)**, **Dark**, or **Neutral Gray**. Neutral Gray uses a
mid-gray canvas for viewing, comparing and retouching images and for previewing
depth maps, labels, watermarks and scale bars. Switch via
**Settings → Theme**; the choice is applied immediately (the Windows title
bar follows) and remembered. First-launch users choose a theme in the
welcome dialog; a saved choice always wins.

### Portable Mode

Create an empty file named `OpenFocus.portable` next to `OpenFocus.exe`
(the portable zip ships with one) and all user data — settings, logs,
recent files — is stored in an `OpenFocusData` folder beside the app
instead of your user profile, so the installation can travel on a USB
stick. Delete the marker to switch back to the normal profile.

### EXIF Metadata

PNG/TIFF/JPEG/WebP exports keep sanitized camera, lens, exposure, date and
GPS metadata and set Orientation to 1. BMP output embeds no EXIF. If a JPEG's
EXIF or ICC payload exceeds the format limit, OpenFocus reports a clear error;
choose PNG or TIFF instead. If a source's sanitized EXIF exceeds 16 MiB,
OpenFocus refuses to load it; remove or reduce that file's EXIF first.

### HEIC/HEIF Input

iPhone photos load directly. Requires `pillow-heif`, which
`pip install openfocus` installs and the packaged builds bundle.

### Updates

**Help → Check for Updates** compares your version with the release information
at `openfocus.top`. Supported desktop builds download the newest release for
the selected channel while the app is idle. Choose **Restart and Update** when
the verified package is ready. The update can then be applied offline. Use
**View What's New** to see the changes by version. In Advanced Settings you can
opt in to beta releases or disable automatic downloads. Automatic checks still
run quietly at most once a day. Builds without self-update open the website.

Windows x64, Apple Silicon macOS, and Linux x86-64 desktop builds prefer a
smaller patch for the installed version. OpenFocus checks the patch and the
reconstructed application before replacing it. It downloads the full package
if a matching smaller patch is unavailable or the installed files differ.

To upgrade an official 2.0.0 build with a patch, use the matching
`patch-from-v2.0.0.zip` on the GitHub release page when available. Quit
OpenFocus, extract the archive to a separate folder, and follow `README.txt`.
The helper asks for the existing OpenFocus folder or `.app` bundle.

### Registration Cache

OpenFocus stores registration results in your user cache. Reopening an
unchanged stack with the same registration settings reuses the saved result.

- Windows — `%LOCALAPPDATA%\OpenFocus\alignment-cache`
- macOS — `~/Library/Caches/OpenFocus/alignment-cache`
- Linux — `$XDG_CACHE_HOME/OpenFocus/alignment-cache`, or
  `~/.cache/OpenFocus/alignment-cache` by default

Encoded aligned frames and registration plans share a 2 GiB budget across
all stacks. Cache entries persist across launches. When a new entry needs
space, OpenFocus evicts the least recently used entries. Evicted entries are
recomputed when needed. OpenFocus leaves legacy
`.openfocus_cache` folders beside source stacks in place.

### Persisted Settings

All of the following survive an application restart automatically:
resource mode, tile parameters, registration downscale width, GPU acceleration,
interface language, window size/panel
layout, the drag-out export format, the per-method brightness options,
smoothing and Radius values, and your recently opened stacks. Settings dialogs
save when you confirm them; everything is also saved when the application
closes. Preferences are stored per user in `OpenFocus/OpenFocus.ini`
(QSettings INI format).

### Interface Language

Switch anytime via **Settings → Language**, which lists all twelve packs
(English, 中文, 日本語, Español, Deutsch, Français, Русский, 한국어, Português,
Italiano, Nederlands, Polski). The change applies immediately and is remembered
for future sessions.

### Restore default settings

Choose **Settings → Restore default settings…** and confirm the change. The
confirmation defaults to **Cancel**; cancelling preserves every preference.
Restoring resets processing and interface preferences while retaining loaded
sources, outputs, the current project, recent files, language and export folders.
Finish running jobs and close dialogs before restoring.

### Automatic Update Check

Once per day, a few seconds after launch, OpenFocus quietly checks `openfocus.top`
for a newer release. When one exists, a banner appears above the image
panels: the version, **Update now** (applies a staged build, or starts the
download), **What's new** (release notes from `openfocus.top`) and a dismiss button. Dismissing
hides the banner for that version only — the next release brings it back, and
**Help → Check for Updates** re-arms it immediately.

While the download runs in the background the status bar shows progress.
You can also check manually anytime via **Help → Check for Updates**.

---

## 12. Batch Processing

> **What this chapter does:** processes many folders automatically in one go. **Read it when:** you can already make a single result and want to do batches.

Process multiple folders automatically:

1. Go to **Tools → Batch Processing**
2. In the batch dialog:
   - **Add Folders**: Select folders containing image sequences
   - **Drag folders in**: Drop one or more stack folders anywhere on the
     dialog (or on the folder list) to queue them all at once; dropping
     switches to multi-folder mode and the thumbnails appear as they decode
   - **Remove Folders**: Remove selected folders from the list
3. Review the fusion and registration choices in **Method**. Grouping and sensor cleanup are in **Options**.
   Select the format and destination shown beside **Start** to open **Output**. Your queued sources stay in view.
4. Set the file format and destination in **Output**:
   - **Save to Subfolder**: Creates results in each input folder
   - **Save to Same Folder**: Saves alongside input while preserving existing files
   - **Custom Folder**: Specify output location
5. Click **Start Batch** to begin

The batch dialog shows real-time progress. You can cancel processing at any time.

**Watch Folder Monitor** captures the desktop processing settings when you
start monitoring and uses the fusion and registration methods selected in
the monitor. Edits to the desktop settings apply the next time you start
monitoring. Stable arrivals are reviewed during capture.
Possible duplicates and large shifts are advisory. To show missing focus steps,
set a filename pattern such as `capture_{step}.jpg`; the monitor reports gaps
only when the filenames provide unique matching integers.

### Batch Processing Notes

- Starts from a snapshot of the main window settings; batch controls override it.
- Each folder or split group is processed independently through the same pipeline.
- **Grouped fusion** is an optional way to process long stacks in multiple-folder
  mode. In **Options**, tick **Process large stacks in groups**. The **Group size** and
  **Overlap** controls appear only while it is on. Group size must be at least 2
  and overlap between 0 and the group size minus 2. The desktop overlap starts
  at 1 and is limited to the allowed range when the size changes. Groups
  are fused in rounds using temporary disk space; the progress display identifies
  each round. Fusion, exposure matching, base correction and registration use
  each group's own frames and references, including intermediate rounds, so the
  result approximates processing the complete stack at once. Grouping requires a
  fusion method; original-frame depth, provenance and aligned-frame exports are
  unavailable. Split-folder mode is not supported, so the checkbox is rejected
  there.
  Registered groups use their first frame as the coordinate reference. Each
  registration removes a conservative border for interpolation, and later
  rounds intersect the surviving rectangles, including any single-frame tail.
  The final image is therefore cropped. Each group being registered must be
  larger than 8 pixels in both dimensions; difficult rotations or projective
  transforms may have no safely usable rectangle and produce an error. Use
  pre-aligned inputs without registration, or disable grouping, if this occurs.
- Grouped input must have matching oriented dimensions and consist of single-frame
  files with headers readable by Pillow. Camera RAW, multipage files, and files
  with alpha channels or transparency are unsupported, including transparent
  PNG stacks. Remove alpha or disable grouping to process those stacks. CLI
  dry runs check these restrictions. For the command
  line, an example is `python main.py --input stack --output fused.png --group-size 8 --group-overlap 1`.
  Grouped CLI input must be a folder and cannot be combined with `--depth-map`.
  A different stack-wide OpenFocus alignment reference cannot be combined with
  grouping. Output sharpening is applied once after the final group.
- **What lands where, by mode.** With **align only**, the selected destination
  receives one `<stack>_aligned` folder per stack and the output panel lists
  that folder. With **fusion + save aligned**, the fused image is written as
  `<stack>.<ext>` in the destination and its aligned frames go to
  `<stack>_aligned` beside it; the output panel lists only the fused result.
  With **fusion and no alignment export**, only the fused image is written.
  The output panel names folders exactly as they are on disk.
- Aligned frames keep the original filename stems. Duplicate names and existing
  folders receive numeric suffixes. Source files are never replaced.
- Leftover `*_registered*` copies from older builds are not loaded as frames
  when their original file is present in the same folder; the load message
  reports how many were skipped.
- PNG/TIFF preserve 16-bit data; explicitly choosing JPG/BMP converts to 8-bit.
- Cancellation waits for the worker to stop. Committed files remain available;
  partial, failed, cancelled and unstarted tasks are counted separately.

### Batch image conversion

Open **Tools → Batch Image Converter** and add images. By default, files in `Photos` are written to a sibling folder named `Photos_converted`. Edit the suffix, choose a named subfolder of each source folder, use the source folder itself, or browse to a single destination. The example shows the path for a selected file or the first queued file. Existing files keep their names and new outputs receive a number when necessary.

Choose a format and output size, then select **Convert**. The initial format is lossless PNG. The dialog remembers your last format. Keep the original size, cap the long edge at 2048, 4096 or 8192 pixels, or enter a percentage. Each image keeps its aspect ratio and smaller images stay at their native resolution. DNG keeps the sensor dimensions. Switching back to a raster format restores your size choice.

An image already in the target format is skipped unless it actually needs shrinking. For example, JPEG → JPEG at original size leaves the file untouched. If every file already matches at original size, choose another format or reduce the size to enable **Convert**. Skipped rows have their own count in the summary. Double-click a completed row for output paths or errors. Cancel or close to stop after the current operation. Completed files remain available.

Drag local image files or folders onto the queue or dialog to add them. Folder
imports include direct children only. Files are naturally sorted and deduplicated;
the import summary reports added and skipped entries. Custom paths support
quotes and environment variables. Missing output folders are created when
needed. The selected format’s limits appear below the controls.

The fixed 96×72 thumbnail sits to the left of each row. Right-click a selected
row and choose **Remove from queue** to remove the selection. Right-click an
unselected row to act on it alone. **Delete** and **Backspace** remove selected
rows while the list has focus. Queue edits are available again once conversion
or cancellation finishes. Thumbnails run in a separate, bounded queue and
use JPEG decoder scaling or small raster pages. Large RAW files use bounded
embedded JPEG ranges from TIFF-based RAW or RAF containers; a format without a
safe preview, including some CR3 files, shows a placeholder instead of unpacking
the sensor. Missing thumbnails do not prevent conversion.
Thumbnail memory admission includes the original JPEG geometry: progressive
JPEG still needs full-image DCT coefficient storage even when decoder scaling
reduces the displayed pixels. A preview exceeding the resource budget shows
the same placeholder before pixel decoding.

Choose **DNG** for RAW-to-DNG conversion without installing Adobe DNG Converter.
Supported three-color Bayer and X-Trans sensors retain the exact active CFA
samples, their black levels, white level, as-shot white balance, D65 camera
matrix, crop and orientation. Masked optical borders are omitted; active pixels
are neither resized nor developed. Samples use a 16-bit TIFF container while
retaining the original 12/14/16-bit white level. Existing DNG inputs are skipped.
Non-CFA three-color sensors use **LinearRaw**, containing camera-linear
RGB rather than a sensor mosaic. Ordinary JPEG/PNG/TIFF inputs cannot become
camera RAW by choosing DNG and are reported as errors.

LibRaw supplies the camera calibration for vendor RAW. Its Python API does not
expose every proprietary correction, spatial black table or manufacturer profile;
conversion does not promise identical rendering to the manufacturer's software.
Unknown CFA layouts, four-color sensors, non-square/diagonal layouts, missing
calibration, unequal channel saturation levels and CFA payloads exceeding standard
TIFF's 4 GiB limit fail explicitly. No Adobe SDK or converter is required at runtime.
Synthetic Bayer, X-Trans and LinearRaw samples are covered by independent LibRaw
decoding tests; support for individual real cameras depends on LibRaw.

The seven small synthetic files (Bayer and X-Trans at 12/14/16-bit sensor ranges,
plus one 16-bit LinearRaw) also completed **Adobe DNG SDK 1.6 dng_validate**
with exit code 0. That validator build disabled XMP and external lossy-JPEG
support; the generated files contain neither. The six CFA samples emit the SDK's
"Too little padding (possible interpolation artifacts)" warnings at their four
edges because masked borders were removed and ActiveArea covers the stored
pixels. Border interpolation may therefore differ between consumers. Pixels
are not fabricated or padded to hide this warning. This is validation of these
synthetic files, not certification of every camera or Adobe product.

Parallel conversion shares the application's resource budget, reserves memory
for each job's largest TIFF page, and bounds pending jobs to the worker count.
TIFF admission walks page headers once with one open file and checks cancellation
before reading or estimating each page; cancellation also interrupts this preflight.
Each job runs native codecs with one thread. Cancellation stops new admissions
and checks between pages, decode/write stages and DNG strips; native codec calls
finish cooperatively. Completed files remain available and incomplete temporary
files are removed. Output-name reservation is atomic across concurrent jobs.
The converter writes color JPEGs at quality 95 with full chroma resolution
using a temporary disk buffer. If a file fails, its row shows the codec or
filesystem error. After freeing the indicated memory or disk space, you can
convert just the affected files.

For ordinary image output, camera RAW is developed with LibRaw using camera white balance and without automatic brightening. Available RAW support depends on the installed LibRaw version. Multipage TIFF is exported as separately numbered images. JPEG is lossy, and JPEG, BMP and WebP reduce 16-bit pixels to 8-bit; PNG and TIFF retain 16-bit pixels. Transparent images require PNG. LZW TIFF pages with alpha, unsupported TIFF color layouts and sample types are reported as errors. Existing files and inputs are never replaced: name conflicts receive numbered suffixes. Every image still requires enough free memory and disk space for its decoder and encoder. Safe camera EXIF and compatible RGB profiles are retained where supported; some formats or pages cannot carry all metadata.

RAW conversions to ordinary image formats use the sRGB transfer curve and embed an sRGB profile where
the output format supports it. For a multi-page TIFF, the converter preserves
each page's own valid RGB profile independently.

---

## 13. Exporting Results

> **What this chapter does:** saves a result as an image file. **Read it when:** saving a finished result.

Hover over an output to see whether fusion processed the whole image or used
tiles. For tiled fusion, the details show the block size, the overlap used to
plan the grid and the number of tiles. Aligned tile starts and image edges can
change how many pixels two adjacent tiles share. If the planner adjusts the
block size or overlap, the details also show both original settings.

### Saving a Single Result

1. Select the result you want to save in the output list
2. Go to **File → Save** or press `Ctrl+S`
3. Choose format and location
4. Click Save

Choose **File → Export All Results to Folder** and select a destination to
export every output-list entry. Export All uses the **Drag-out format** from the
output list's context menu and saves aligned stacks as folders. Existing files
and folders are preserved.
Automatically named exports publish complete files without replacing an existing
name, including names created concurrently. If safe publication is unavailable,
the export reports failure and keeps existing files. Explicit **Save As** still
allows replacement when you choose and confirm the target.

In **Settings → Advanced Settings → General → Output naming**, an optional filename
prefix helps identify newly rendered results. The example updates as you type;
use up to 40 letters, numbers, underscores or hyphens. Leave it empty for the
original naming. Confirm with **OK** to remember it, or cancel to discard the
change. The prefix becomes part of new output-list names and their suggested
export names; existing results keep their names. You can still edit a name in
the save dialog. This preference does not rename source files or change batch
output names.

### Exporting All Results

Choose **File → Export All Results to Folder** and select a destination to
export every entry in the output list. Choose JPG, PNG, WebP or TIFF under
**Drag-out format** in the output list's context menu. Image results include
their current annotations, and aligned stacks are exported as folders of images
in the selected format. Until you choose a format, image results and in-memory
aligned frames export as PNG, and saved aligned folders retain their file formats.
Existing files and folders are preserved by giving new exports unique names.
OpenFocus reports export failures and warns if the list is empty.


### Sharing a Result

Right-click an output and use the **Share** submenu. **Copy preview image
(JPEG)** writes the current result at full resolution, including its labels and
scale bar, to the clipboard as a real JPEG and also provides a decoded bitmap
for desktop applications. **Copy file paths** copies the last saved path for
each selected result as both text and file URLs. Unsaved or missing files must
be saved first; this command never creates a file. If a result has changed
since saving, the copied path still points to the last saved version.
**Show in folder** opens Explorer, Finder or the desktop file manager with a
matching saved file selected. If the result is unsaved, changed or its file is
missing, it creates a temporary PNG without marking the result saved. Temporary
files may be removed by the operating system; use **Save As** to keep one.
Saving a result also copies its actual file path to the clipboard.

### Drag-out Export Format

Dragging results from the output list writes image files using the format
chosen under the output list's context menu (**Drag-out format**: JPG,
PNG, WebP or TIFF). The choice is remembered.

### Saving the Registered Stack

1. Go to **File → Save Stack → Registered Stack**
2. Choose save format:
   - **Save as Folder**: Choose a destination and encoding; each stack gets one new subfolder containing its original frame names
   - **Save as GIF**: Creates an animated GIF of the aligned sequence

### Saving the Input Stack

1. Go to **File → Save Stack → Input Stack**
2. Choose save format:
   - **Save as Folder**: Saves original frames as separate images
   - **Save as GIF**: Creates animated GIF of input sequence

### Export Formats

- **JPG**: Compressed, good quality-to-size ratio
- **PNG**: Lossless, preserves 8-bit and 16-bit image data
- **BMP**: Uncompressed, converts 16-bit image data to 8-bit
- **TIFF**: Preserves 8-bit and 16-bit data; multi-page export keeps the whole stack in one file
- **GIF**: Animation with an 8-bit palette; cancellation leaves an existing destination intact

Large ordinary TIFF, PNG and baseline JPEG saves automatically use row bands;
no special save mode is required. TIFF and PNG retain native 16-bit samples,
including their low bits. JPEG converts 16-bit samples to 8 bits and stages
grayscale or RGBX pixels in temporary disk storage before encoding. Allow up to
four bytes per pixel of JPEG scratch space in addition to the destination file.
Its mapped pages remain subject to the operating system's memory management.
Advanced progressive or optimized JPEG requests require additional image-sized
codec memory and are admitted only when the resource budget can cover it.
Baseline JPEG supports 4:4:4, 4:2:2 and 4:2:0 chroma sampling in row bands.
Other sampling modes, restart intervals and separate luminance/chrominance
quality settings use OpenCV after admission for its whole-image working set.
Cancellation of that native codec call takes effect at its boundaries; an existing
destination remains intact. BMP, WebP and other legacy encoders also require
image-sized memory buffers.

Ordinary TIFF automatically switches to BigTIFF when its pixel data and metadata
cannot safely fit classic TIFF offsets. Camera, exposure, lens, valid GPS and RGB
ICC metadata stay attached to the output, including BigTIFF; source layout tags
and MakerNotes are removed and Orientation is reset to 1. Multi-page exports with
known page geometry stay classic TIFF when the complete conservative bound,
including every page's metadata and strip tables, fits its offsets. Large stacks
and streams with unknown geometry use BigTIFF from the outset, requiring a
BigTIFF-capable receiving application. Page conversion and encoding use the same
strip writer. Desktop multi-page stack exports retain their uncompressed TIFF
default. Supported bounded TIFF compression modes are
uncompressed, LZW, Deflate and PackBits, subject to the installed OpenCV codec.
PNG retains transparency; ordinary non-PNG exports require opaque pixels.
Cancellation or a failed write leaves an existing destination file intact.

---

## 14. Command Line Interface

> **What this chapter does:** lets the computer process photos from typed commands instead of clicks. **Read it when:** you write scripts or want unattended batches. First-time users can skip this chapter.

Installing with `pip install openfocus` includes the AI model and weights, HEIC and camera-RAW decoding, and the built-in 2D DTCWT transform with native Python 3.13+ support — no extra `dtcwt`, SciPy, or `six` packages are required.

OpenFocus can run without the GUI — useful for scripted pipelines and CI. The
`openfocus` console script (installed by `pip install openfocus`) and
`python main.py` from a checkout expose the same commands. Fusion options work
with either form; the subcommands below are:

```bash
openfocus version                       # print the version
openfocus describe                      # JSON: methods, parameters, capabilities, control commands
openfocus gui [--control] [--socket NAME] [--native-gui] [paths…]   # start the desktop app
openfocus ctl <command> [flags]          # drive a running window (see AGENT_CONTROL_SPEC.md)
openfocus recipe create FILE --input … --output … [processing flags]
openfocus recipe run FILE [--dry-run] [--experimental] [--legacy]
openfocus retouch replay CHECKPOINT --base BASE --sources … --output RESULT
```

`openfocus gui` launches detached; `--control` waits for the control channel and
prints its connection JSON. `--native-gui` launches the optional native Qt6 C++
frontend when available; with `--control` or `--socket NAME` it starts the
native `openfocus/control/1` server and supports the documented status/handshake
commands plus the workflow subset (`stack.load`/`clear`/`include`,
`method.set`/`parameters`, `align.set`, `option.set`, `render.start`/`cancel`/`result`,
`output.list`/`display`/`delete`/`export`, `batch.cancel`, `project.save`/`open`,
`ui.actions`/`trigger`/`tree`/`find`/`context`/`click`/`set`, and
`dialog.list`/`close`); see [AGENT_CONTROL_SPEC.md](AGENT_CONTROL_SPEC.md) for
the full contract and error behavior.
Native project save/load writes Python v4 defaults and rejects non-default
project fields it cannot preserve (including retouch/recovery data) instead of
silently dropping them; `native_gui_tone`/`native_gui_brush` settings are
native-only and are ignored by the PyQt desktop.
Native GUI export also offers **PSD** (Ctrl+E, Outputs export, export-all, and
batch snapshots): a flat 8-bit RGB Adobe PSD v1 with one visible merged layer
and PackBits/RLE layer and merged composite data. Active brush, label, watermark,
and scale-bar overlays are composed before writing; invalid/grayscale outputs are
rejected. This native subset intentionally omits the Python exporter's
multi-layer winner masks, per-layer feathered masks, ICC/EXIF/XMP resources,
and PSB output.
The native scale-bar dialog's **From metadata** button reads OME `PhysicalSizeX`,
ImageJ `unit=`/XResolution, or ResolutionUnit=3 calibration from the first stack
frame's TIFF metadata, fills the manual µm/px field, and enables the scale bar;
it does not persist a metadata mode, and project/QSettings formats remain
manual-only.
Normal native GUI launches are single-instance by default: launching the app
again with files or folders forwards them to the running window (which raises
itself and opens the stack) and exits 0 without opening a second window.
Smoke/shot/help/version runs bypass instance handling; `--control` launches
skip forwarding so they stay independent, and `--no-single-instance` or
`OPENFOCUS_NATIVE_GUI_NO_SINGLE_INSTANCE=1` fully opts out for testing.
The native File menu also provides **Save Processing Template...** and **Apply
Processing Template...** (Ctrl+Alt+S / Ctrl+Alt+O) using Python-compatible
`.oftemplate` v2 JSON. Templates store only the supported native subset of
processing settings and never source paths, tone, scale bar, brush, or
watermark state. Applying a template updates the current controls, marks the
project dirty, and preserves the loaded sources; the picker also accepts a
project `.ofproj` or recipe `.json` with project settings. Unknown fields,
unsupported algorithms/options, malformed JSON, and non-default unsupported
values are rejected with a clear localized error without changing current
settings.
Native text watermarks keep the legacy single-position mode by default and
add an incremental **Tiled** mode with rotation angle −60..60° and
sparse/standard/dense density, modeled on the Python watermark layout. Single
mode also supports **Custom** position with normalized X/Y coordinates
(0–1, default 0.95) that place the stamp at `custom_x * (width - stamp_w)`
and `custom_y * (height - stamp_h)`, plus an optional **Font family** field
(empty uses the Qt default font; missing families fall back through Qt).
Single mode with default angle 0 and empty font family keeps existing bytes
and legacy QSettings defaults, and non-macro tiled mode keeps the existing
tiled layout and bytes. Single and Tiled modes both support a bounded EXIF/file
macro subset (`{value}`, `{filename}`, `{date}`, `{date_compact}`, `{time}`,
`{time_short}`, `{time_ms}`, `{datetime}`, `{camera}`, `{lens}`, `{aperture}`,
`{shutter}`, `{iso}`, `{focal_length}`, `{method}`, `{frames}`) expanded from
the first included stack frame's TIFF/EXIF tags, a filename timestamp subset,
the included frame count, and the fusion method, with empty values falling back
to the literal token. Wrong-case token spellings, copyright prefix/suffix, and
source/registered scopes remain unsupported and are rejected fail-closed,
including out-of-range custom coordinates and unknown project fields.
Native TIFF exports carry output microscopy calibration when a positive plausible
value (1e-4..1e3 µm/px) is known: an enabled or disabled scale-bar calibration
(manual or filled by **From metadata**) takes precedence, otherwise the first
frame's TIFF calibration metadata is detected, otherwise no tags are written.
Tags use IFD0 `ResolutionUnit=3` (cm) with `XResolution`/`YResolution =
1e4 / µm_per_px`, so Python and the native detector recover the same pixel size.
Tags apply to selected/all TIFF exports, cropped/region exports, overlay-annotated
TIFF and batch TIFF jobs; PNG and other formats are unchanged, and a disabled/0
calibration preserves exact baseline TIFF bytes and tags.
Batch output names can optionally use a template in the **Batch / Watch Queue**
dialog: enter tokens such as `[FIRST_FILE]_[METHOD]_[PARAMS]` in **Output
filename template**; the field previews an example and **Reset template**
returns to default naming. Supported tokens are `[SOURCE_FILE_NAME]`,
`[FIRST_FILE]`, `[LAST_FILE]`, `[FOLDER]`, `[METHOD]`, `[ALIGN]`, `[FRAMES]`,
`[DATE]`, `[TIME]`, `[WIDTH]`, `[HEIGHT]`, `[RADIUS]`, `[SMOOTHING]`, and
`[PARAMS]`; unknown tokens expand to empty. Resulting stems replace illegal or
control characters, collapse separator runs, trim leading/trailing separators,
are limited to 180 characters, and rename Windows reserved device names with a
`_file` suffix. An empty template keeps the exact existing `<stem>_fused`
naming, and duplicate output names receive `_2`, `_3`, and so on; the template
applies to newly queued stack, folder, and watch-folder jobs and persists in
settings.
Native output labels are available from **Render → Labels...** and support the
bounded output-target subset of Python `labels_v2`: ordered labels with enable,
literal text, `{value}` (the output value is `starting_value`), and the bounded
EXIF/file macro subset shared with the native watermark (`{filename}`, date/time,
TIFF/EXIF camera tags, `{method}`, `{frames}`), output-pixel X/Y and font size,
font family, font color, transparent or solid background color, starting value,
and interval. Input-target labels use the same macro subset on the source
preview/canvas; macros resolve from the first included stack frame's TIFF/EXIF
tags and filename timestamp, and `{value}` keeps per-frame label range semantics.
The dialog edits labels in a list with Add/Remove, previews them live on the
canvas, and applies or cancels as a group. Labels are drawn before watermark and
scale-bar overlays in previews, selected and all exports, output history, and
batch jobs; disabled labels or labels with empty text leave exact baseline
export bytes unchanged, and non-macro labels take an early unchanged path.
Preferences persist raw label templates under QSettings `native-gui/labels`, and
projects save/load Python-compatible root `labels`
`{"version":2,"labels_v2":[...]}`. Labels targeting registered stacks, non-All
frame ranges, per-output `output_id`, non-empty `frame_ids`, unsupported or
wrong-case macro tokens, unknown fields, and malformed numbers or colors are
rejected fail-closed instead of being silently changed.
The native **Open...** / drag-drop / control `stack.load` paths accept TIFF,
PNG, JPEG, BMP, and (when the Qt runtime provides its WebP image plugin) WebP
stacks with 8-bit RGB or grayscale input, plus exact 16-bit RGB/grayscale
images when Qt decodes them cleanly; all frames must share dimensions and bit
depth, alpha/transparent images and unsupported/corrupt formats are rejected
with clear errors, and folder scans include TIFF and these raster formats in
natural order. Mixed TIFF+raster stacks are decoded via Qt only when its TIFF
plugin is available and are rejected clearly otherwise (the bundled Qt
runtime supplies PNG/JPEG/BMP; WebP and TIFF plugins may be absent). Raster
stacks use the in-memory `of_session_set_stack_rgb` path without temp TIFF
files and work with render/export/exclusions/batch jobs. Native projects save
and reload raster stacks as well as TIFF stacks, preserving exclusions, render
options, ROI crop, watermark, scale-bar, brush, output-label, and tone settings; absolute and
relative source paths resolve from `sources`/`source_folders`, and invalid,
missing, corrupt, or unsupported projects fail closed. The watch folder accepts
TIFF and raster stacks (flat files or child stack folders) in natural order,
ignores derived `*_fused` outputs and unsettled/temp files, and queues raster
jobs for batch rendering.
`openfocus describe` and `version` need no input.
The agent-facing workflow is documented in
[AGENT_CONTROL_SPEC.md](./AGENT_CONTROL_SPEC.md) and
`skills/openfocus-control/SKILL.md`.

From a Python environment (or next to the packaged executable):

```bash
# Fuse a folder with the default method (OpenFocus B)
python main.py --input ./stack_folder --output ./result/fused.png

# DTCWT with ECC registration, 8 threads
python main.py -i ./stack_folder -o ./result/fused.png -m dtcwt -a ecc -t 8

# StackMFF V4 forced to CPU with a custom tile size
python main.py -i ./stack_folder -o ./result/fused.png -m stackmffv4 --cpu --tile-size 512 --experimental

# Explicit file list; video files are also accepted as input
python main.py -i img1.jpg img2.jpg img3.jpg -o fused.png -m gfgfgf

# Single multi-page TIFF Z-stack with a metadata-calibrated scale bar
python main.py -i ./zstack.tif -o fused.png -m dtcwt --scale-bar

# Unattended: align, stack, replace the background, and keep the stacked
# result and the missing-data map for review
python main.py -i ./burst -o result.tif -a ecc --auto-background --save-stacked --missing-data-map

# Inspect adjacent similar frames without fusing or changing the input
python main.py -i ./stack_folder --suggest-duplicates
```

`--suggest-duplicates` accepts a folder or an ordered list of single-frame
image files. It prints one JSON object with `files` and `suggestions` arrays;
each suggestion's `index` and `reference_index` are zero-based positions in
`files`, and `difference` is the mean normalized sample difference. Add
`--json report.json` to save the same object. This review mode does not combine
with `--output`, `--output-dir`, `--json-progress`, `--dry-run`, or sensor
cleanup options.
The report compares adjacent files in the supplied input order, without knowing
which frames you may later exclude. If you exclude a reference, reconsider its
successor or review the remaining files again in their intended order.

For example, add `--align openfocus --alignment-report alignment.json` to a
single render. The JSON object contains `method`, `input`, `frame_count`, and
`entries`. Each entry's `frame_index` is zero-based in decoded input order,
before fusion sorting; multipage images expand in page order and video frames
in decode order. Composite methods include separate entries for each stage.
The report is written atomically after successful processing and cannot replace
an input or another output. Batch, grouped and dry-run modes reject this option.

| Option | Description |
|--------|-------------|
| `--suggest-duplicates` | Report nearly identical adjacent frames for manual review; does not fuse or exclude them |
| `--input, -i` | Image folder(s), video file, one or more image files, or multi-page TIFF |
| `--output, -o` | Output image path (extension sets the format) |
| `--output-dir, -d` | Batch mode. Writes `<folder>.png` per stack. Choose a destination apart from the directly scanned input folders. |
| `--resume` | Batch mode: skip a folder only when every currently requested output is a nonempty regular file |
| `--config FILE` | Batch mode: JSON per-folder overrides, e.g. `{"stackA": {"method": "dct"}}` |
| `--native-raw` | Fuse compatible RAW files in camera-linear space and export DNG, 16-bit TIFF or PNG |
| `--native-batch-format` | Native RAW batch output format (`dng` by default, `tiff` or `png`). Requires `--native-raw` and `--output-dir` |
| `--method, -m` | Stable `openfocus_a`, `openfocus_b` (default), `openfocus_c`, `guided_filter`, `dct`, `dtcwt`, `gfgfgf`. Experimental `stackmffv4`. Legacy `stackmff`, `stackmffv2`, `stackmffv3`. |
| `--experimental` | Enable experimental fusion methods for this invocation. Also accepts legacy methods for compatibility with older commands. |
| `--legacy` | Enable legacy fusion methods for this invocation |
| `--param KEY=JSON_VALUE` | Set any fusion parameter; repeatable and overrides legacy flags |
| `--align, -a` | `none` (default), `homography`, `ecc`, `both`, `openfocus` |
| `--align-param KEY=JSON_VALUE` | Set any registration parameter; repeatable |
| `--align-shift-limit` | `openfocus` alignment search range as a fraction of the frame size (default 0.03) |
| `--alignment-report PATH` | Save per-frame alignment outcomes as JSON for a single, non-grouped render with alignment enabled; batch and grouped renders are not supported |
| `--exposure-match` | Match mean brightness to the first processed frame before tiling. On by default. Use `--no-exposure-match` to disable. |
| `--exposure-reference-frame N` | Match exposure to frame `N` of the input stack, numbered from 1 before `--sort`. Requires exposure matching and an ungrouped stack. |
| `--exposure-match-rgb` | Match each RGB channel independently when exposure matching is on. Off by default. |
| `--auto-defect-repair` | Repair persistent isolated hot and dead pixels before alignment in ungrouped stacks. Off by default. |
| `--base-frame` | Optional post-fusion step: match the output's low frequencies to the `last`/`first` frame (`none` default) |
| `--sort` | Frame order for `openfocus_a/b/c`: `asc` (default, file order), `desc` (reverse a far-to-near sweep), `off` |
| `--frame-order` | Folder input: `auto` (default) orders frames near to far by EXIF focus steps when every frame has them and they show which end is near (OM SYSTEM focus bracketing starts mid-depth), otherwise by name; `name` always sorts by filename. Explicit file lists keep their order, with a warning when it does not follow the focus steps (`name` turns the warning off). The desktop app, batch processing and the watch folder sort newly opened stacks the same way as `auto` |
| `--sharpen-output` | Enable sharpening of the fused output (off by default) |
| `--sharpen-strength PERCENT` | Set integer strength from 0 to 200 (default 100). Applies with `--sharpen-output`; 0 leaves the result unchanged. |
| `--defect-mask-path MASK` | Sensor-coordinate defect mask repaired before registration |
| `--sensor-denoise` | Conservative sensor denoising on the fused output frame |
| `--kernel, -k` | Odd kernel size for methods that declare `kernel_size`; OpenFocus A/B use `--param radius=...` |
| `--ai-mode {soft,hard}` | StackMFF V3/V4 output. Probability-weighted blend (default) or most probable frame per pixel. |
| `--threads, -t` | Worker thread upper limit; `0` = automatic (default), positive values cap concurrency |
| `--resource-preference` | `maximum` (default), `balanced`, or `responsive`; controls resource scheduling |
| `--batch-size` | AI tile batch upper limit (default 2); actual inference currently uses one tile per call |
| `--cpu` | Force CPU even if a GPU is available |
| `--downscale` | Registration feature-detection downscale width |
| `--tile-enabled` / `--no-tile-enabled` | Enable tiled fusion when needed (default: on) |
| `--tile-size` | Requested tile edge in pixels (default 1024). Neural fusion can use a smaller tile under memory pressure. |
| `--tile-overlap` | Requested tile overlap in pixels (default 128) |
| `--tile-threshold` | Minimum image size that triggers tiling (default: automatic) |
| `--group-size` | Fuse a folder in groups of this many frames; `0` disables grouping (default). Folders only; no `--depth-map`, RAW/alpha/multipage input, or non-default OpenFocus reference frame |
| `--group-overlap` | Frames shared by consecutive groups; default `0`, at most group size minus 2 |
| `--scale-bar` | Draw a scale bar (calibration auto-detected from TIFF/DNG microscopy metadata) |
| `--scale-um` | Pixel size in µm/px, overriding metadata (implies `--scale-bar`) |
| `--watermark TEXT` | Add a visible tiled text watermark to exported pixels. Native DNG does not support it. |
| `--watermark-opacity`, `--watermark-size`, `--watermark-color`, `--watermark-angle`, `--watermark-density`, `--watermark-copyright`, `--watermark-font` | Customize the watermark. Use `openfocus --help` for accepted values and defaults. |
| `--depth-map [path]` | Also save a colorized focus-position map (default `<output>_depth.png`); depth-capable methods only, not grouped or transparent. In batch mode only the default path is allowed |
| `--depth-colormap` | Colormap for `--depth-map`: turbo, viridis, jet, gray, … (default turbo) |
| `--auto-background [preset]` | Replace the stacked background with an aligned frame's, as Retouch's Auto background does: `auto` (default), `soft` (blurriest background) or `sharp` (far-focus frame). Needs the aligned frames, so not with grouped fusion |
| `--background-mode` | Auto background: `clean` (default) also removes the stack's edge halos, within what the frames recorded; `faithful` keeps them |
| `--keep-soft-parts` | Auto background: keep soft parts attached to the subject that some frame focused on |
| `--save-stacked [path]` | With `--auto-background`, also save the result before the replacement (default `<output>_stacked<ext>`). In batch mode only the default path is allowed |
| `--missing-data-map [path]` | With `--auto-background`, also save the missing-data map and one 8-bit mask per class (default `<output>_missing.png`). In batch mode only the default path is allowed |
| `--json FILE` | Write a machine-readable result summary to FILE when done |
| `--json-progress` | Print one JSON progress object per step to stdout (NDJSON); prose goes to stderr |
| `--temp-dir DIR` | Store temporary data in an existing writable directory |
| `--profile-performance [FILE]` | Time the render's stages for a single, non-grouped run. Prints a summary to stderr, adds the report to `--json` under `performance`, and writes it to FILE when given. See [PERFORMANCE.md](./PERFORMANCE.md#diagnosing-a-slow-render) |
| `--log-level LEVEL` | Detail of this run's log file: `debug`, `info` (default), `warning` or `error`. Overrides `OPENFOCUS_LOG_LEVEL` and prints the log file path to stderr |
| `--dry-run` | Validate inputs and print the plan without fusing |

`--resume` checks the main image and every requested depth, stacked,
missing-data overlay and category-mask file. A missing, empty or non-file
output reruns the whole folder; an inaccessible output reports that folder as
failed and processing continues. Existing files can be replaced individually,
so a later failure does not roll back earlier replacements. Resume checks only
existence and size, not parameter fingerprints or content correctness.

Each `--config` override is validated before processing, including overrides
for folders not present in the input. Types, ranges and option combinations
match the CLI; duplicate JSON keys and NaN/Infinity are rejected. `threads`
must be an integer at least 0, `batch_size` at least 1, `downscale` null or an
integer at least 1, and `tile_size` null or an integer at least 64. Booleans
must be JSON booleans, not strings or integers. Folder-specific `threads` and
`resource_preference` apply to both loading and fusion. Invalid configuration
exits with code 2 before output creation or pixel processing.

There is no `--method none` value: the CLI always fuses. Use the desktop
application for alignment-only output.

### Processing recipes

A recipe is a portable JSON file of CLI processing options with paths relative
to the recipe. Create one from the options you would pass to a normal run, then
replay it:

```bash
openfocus recipe create line.json --input ./stack --output ./out/fused.tif \
  --method openfocus_b --align ecc --threads 8
openfocus recipe run line.json
openfocus recipe run line.json --dry-run
```

Pass `--experimental` for recipes using StackMFF V4 and `--legacy` for recipes
using StackMFF V1/V2/V3. The recipe stores the chosen method, and dry runs use
the same flags.

`recipe create --project project.ofproj --input ./stack --output ./out/fused.tif`
captures a project's processing settings against explicitly chosen inputs; the
project's sources may have moved. Recipes reject transient controls such as
`--dry-run`, `--resume`, `--json` and `--config`, and require the output to sit
outside every input folder (and differ from an explicitly selected input). A
defect mask is stored by relative path with a SHA-256 fingerprint, so a missing
or changed mask fails the run. Project source edits (rotation, flip, flat
field) cannot be captured; export the corrected stack first.

Project capture transfers fusion, registration, brightness, order, sharpening
and tile settings into the CLI recipe and embeds GUI processing settings. Frame
exclusions, load scaling, labels and edits are not transferred; prepare the new
input stack accordingly. Grouping options can be captured from CLI arguments.

The version 1 JSON format contains `version`, an `input` array, either `output`
or `output_dir`, and an `options` object. Paths are relative to the recipe file;
move the recipe together with its input files to preserve those relationships.
Creation captures the CLI settings and resolved algorithm parameters. Unknown
fields, invalid values and unsupported versions are rejected. A dry run checks
the input without writing result files. Existing project files remain unchanged.

In the GUI, File → Save
Processing Template saves settings without source paths. File → Apply Processing
Template applies a template, project, or project-backed recipe to the current
stack without replacing its inputs, transforms, exclusions or labels. A template
is not itself an executable recipe. The GUI settings embedded in a recipe are
independent of its CLI options; if editing the JSON, keep both consistent.

The same headless API is available without importing PyQt:

```python
from core.recipes import capture_project_recipe, capture_recipe, load_recipe, save_recipe, run_recipe

capture_recipe("workflow.json", ["-i", "stack_folder", "-o", "result/fused.png", "-m", "dct"])
capture_project_recipe("from-project.json", "session.ofproj",
                       ["-i", "new_stack", "-o", "result/fused.png"])
recipe = load_recipe("workflow.json")  # validated dictionary with relative paths
save_recipe("workflow.json", recipe)
exit_code = run_recipe("workflow.json", dry_run=True)  # use False to process
```

`capture_recipe` interprets its arguments as ordinary CLI paths relative to the
current directory; `save_recipe` interprets stored paths relative to the recipe.
The recipe records settings and references, including a content fingerprint for
an explicitly selected sensor defect mask. It does not record the input pixels,
software versions, hardware, or checksums of the source stack; keep those
separately when provenance matters. Identical settings do not guarantee
identical pixels across software versions,
drivers or devices; GPU neural operations may be nondeterministic. Use `--cpu`
when a CPU execution is required, and retain the installed software and inputs.

### Replay a retouch checkpoint

Use the retouch workspace's checkpoint save/load controls with the original base
and processed sources. Auto-background sessions, including successful analyses
that change no pixels, save lossless v2 `.ofretouch` ZIP snapshots with JSON
metadata and NumPy payloads: the exact working image, reachable undo/redo tiles,
diagnostic states and source provenance. Loading v2 does not recompute the
background. Ordinary brush/tone sessions may use compact JSON v1; older JSON v1
background checkpoints remain replayable.
Legacy v1 operations recorded as using the original stacked image require that
image to be available in the retouch session with the same shape; otherwise
loading fails without changing the current edits. The legacy record does not
fingerprint that image, so a different image of the same shape cannot be
detected. The headless replay command does not supply a separate stacked image.

Source verification runs in a cancellable background operation. Before replacing
the destination, saving reloads the candidate file and checks exact equality of
the current image, reachable undo/redo tiles and diagnostic states. A source
mismatch, failed verification, cancellation or insufficient memory leaves your
current edits and any existing checkpoint unchanged.

If the checkpoint recording limit prevents another edit, apply the current
edits and start a new retouch session to continue.

Save a retouch checkpoint from the retouch workspace, then supply the original
base image and every processed source frame in the same order as the session:

```bash
openfocus retouch replay edits.ofretouch --base fused.png --sources frame1.png frame2.png --output retouched.tif
```

Both formats still require the original base and every actual source frame used
for retouching, in session order, after alignment and any ROI crop or other
processing, with their original pixel values and bit depth. Loading reconstructs
the recorded frame offsets and alignment behavior and verifies the base, ordered
frames and validity masks; incompatible pixels, geometry or masks are rejected.
Each path must contain one image. Output must be PNG or TIFF and preserves the
base bit depth. The checkpoint and input images cannot be used as the output.

Exit codes: `0` success, `1` processing error, `2` usage error. Running
`python main.py --help` prints all options; launching with a plain path
(`python main.py C:\stack`) still opens the GUI with that folder loaded.

---

## 15. Keyboard Shortcuts

> **What this chapter does:** lists keyboard shortcuts. **Read it when:** a button is hard to find or you want faster keyboard control.

### File Operations

| Shortcut | Action |
|----------|--------|
| `Ctrl+O` | Open Folder |
| `Ctrl+Shift+O` | Open Video |
| `Ctrl+Alt+O` | Open Project |
| `Ctrl+Alt+S` | Save Project |
| `Ctrl+S` | Save Result |
| `Ctrl+Shift+S` | Save Registered Stack |
| `Ctrl+W` | Clear Stack |
| `Ctrl+Q` | Exit |
| `Ctrl+R` | Start Render |
| `Ctrl+Shift+R` | Compare All methods |
| `Ctrl+T` | Retouch Result |
| `Ctrl+M` | Depth Map |
| `Ctrl+E` | Toggle Wipe compare |
| `Ctrl+K` | Find a command |
| `Ctrl+Shift+B` | Batch Processing |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo (stack edits) |

### Navigation

| Shortcut | Action |
|----------|--------|
| `Up` / `Down` (source list focused) | Previous / next frame |
| `Ctrl+A` (source list focused) | Highlight all rows |
| `Ctrl+Shift+I` / `Ctrl+Shift+X` (source list focused) | Check / uncheck every frame for rendering |
| `Ctrl+Shift+F` (source list focused) | Start / cancel review of the entire stack |
| `Mouse Wheel` | Zoom the view; while holding the left button, change magnifier zoom |
| `Ctrl + Wheel` while holding the left button | Resize the magnifier |
| `Middle-click` | Fit the image to the window |

On macOS, use `Command` in place of `Ctrl` for these source list shortcuts.

### General

| Shortcut | Action |
|----------|--------|
| `Space` (hold, pointer over an image) | Temporary pan mode |
| `Delete` | Delete the focused list item; also clears the ROI when the pointer is over the source image |

---

## 16. Troubleshooting

> **What this chapter does:** fixes problems step by step. **Read it when:** the app will not open, results are blurry or ghosted, or everything is slow — check here first, then the related chapter.

### Common Issues

#### "No Images Loaded"

- Make sure you've imported an image folder or video first
- Check that the folder contains supported image formats

#### Fusion Results Look Blurry or Ghosted

- Enable image registration (pick one from the dropdown: Homography / ECC / OpenFocus fast)
- Ensure images are properly aligned before fusion
- Try a different fusion algorithm
- Increase kernel size for smoother results

#### AI Unavailable

- Check that ONNX Runtime and the bundled model are installed.
- Check via **Help → Report a Problem → Diagnostics → Environment Info**

#### Out of Memory Errors

- Enable tile processing in **Settings → Advanced Settings → Fusion**
- Reduce tile block size
- Large stacks retain source and aligned images in system RAM; GPU memory does
  not replace those allocations
- Use smaller kernel sizes
- Resize images to smaller dimensions

#### Registration Fails

- Desktop registration stops the affected stack if a frame is rejected. Read the frame and reason in the error message and inspect that source image before retrying.
- Reduce the downscale width in **Settings → Advanced Settings → Registration**
- Ensure images have sufficient contrast and features

#### Slow Processing

- Use Maximum resource mode for an unattended batch, or Guided Filter /
  GFG-FGF instead of an AI method
- Reduce image resolution or use **Live Preview** while tuning OpenFocus A/B/C
- For a single, non-grouped CLI render, add `--profile-performance FILE` to see which stage takes the most time.

#### Windows SmartScreen Warning on First Launch

Windows builds are unsigned, so SmartScreen may show a warning. Download from
**https://openfocus.top** or the project’s GitHub Releases page. You can verify
the download against the SHA-256 hash in the release manifest. The first launch
after unzipping may take 30–60 seconds.

#### macOS Says the App "Cannot Be Opened" or "Is Damaged"

macOS builds are not notarized. Download the Apple Silicon build from
**https://openfocus.top**. If you installed from the DMG by moving
`OpenFocus.app` to Applications, run:

```bash
xattr -cr /Applications/OpenFocus.app
```

If you installed from a terminal with `install.sh`, the app is in
`~/Applications`; run `xattr -cr ~/Applications/OpenFocus.app` instead.

On macOS 15 Sequoia and later, right-clicking the app and choosing **Open** no
longer bypasses Gatekeeper. If you prefer the UI, try to open the app once,
then go to **System Settings → Privacy & Security** and click **Open Anyway**.
Released macOS builds are for Apple Silicon (M1/M2/M3/M4); Intel Macs can run
from source.

### Getting Help

1. **Environment Info**: Go to **Help → Report a Problem → Diagnostics → Environment Info** to check your installation
2. **Contact Support**: Go to **Help → Contact Us** for support information

---

## Appendix A: What the words mean (plain-English glossary)

Look up words here when the main text is unclear. For everyday use you only need the first rows; method names below do not need memorizing.

| Word in this manual | Plain meaning |
|---|---|
| frame | one photo you took |
| stack | a set of photos (for example 20 shots of the same insect) |
| fusion | stitching the sharp part of each photo into one picture |
| alignment / registration | nudging photos into the same position, like stacking prints; without it you get double images |
| rendering | the actual calculation after you click "Start Render" |
| ROI (region) | an area you select to fuse. The app can still align the full frames before fusion |
| kernel size | how large an area the app looks at when judging sharpness; larger is smoother and less noisy, too large erases detail |
| tile | a chunk cut from a big picture so it can be processed step by step within memory |
| depth map | a map of which photo each spot came from; before calibration it is not a measured distance |
| bit depth / 16-bit | how finely brightness steps are recorded; 16-bit keeps more shading than 8-bit, but JPG saves 8-bit |
| EXIF | information your camera writes into the photo file, such as orientation, date, and shutter |
| RAW | the camera's original file; most information, but it must be decoded before use |
| Z-stack | a pile of photos taken along the near-to-far direction, common in microscopy and macro |
| ECC, Homography | ways to align photos. See [Chapter 7](#7-image-registration) |
| DCT, DTCWT | ways to fuse photos. See [Chapter 8](#8-image-fusion-methods) |
| experimental / legacy features | features still being tried, or rarely used now; hidden by default, and everyday users do not need to enable them |

## Appendix B: How the fusion methods work (advanced — skip on a first try)

This part is for readers who want the background. You do not need these formulas to use the app; to choose a method, go back to the plain-English table at the start of Chapter 8. Full formulas live in [FUSION_METHODS.md](FUSION_METHODS.md).

### Guided Filter

The guided filter performs edge-preserving smoothing using a guidance image. It computes local linear transformations between the guidance and input images, then applies these to produce the output. This method excels at preserving edges while reducing noise.

### DCT (Discrete Cosine Transform)

DCT transforms images to the frequency domain where fusion decisions are made based on coefficient magnitudes. High-frequency components (details) are preserved while low-frequency components (smooth regions) are merged based on local energy.

### DTCWT fusion rule

DTCWT separates each frame into detail bands at several scales and in six orientations, plus a lowpass band for the smoothest structures. At each position and level, the method scores detail in each frame’s luminance and chooses one winner across the stack. A 3×3 neighborhood vote favors the frame with the most local wins. The resulting winner map supplies the coefficients for all six orientations and all color channels at that level. For the lowpass band, the method resizes, smooths and normalizes the per-frame masks from the coarsest winner map and uses them as blending weights.

### GFG-FGF

Implements Fu et al. (2024): the coarse focus map |I − mean(I)| is enriched with the Gaussian-like four-neighbourhood gradient — the 3×3 template T = [1 2 1; 2 4 2; 1 2 1]/16 gives P = I⊗T, and G = (|I(x±1,y) − P|)/2 + (|I(x,y±1) − P|)/2 with values below T0 = 0.005 dropped — then refined by a fast guided filter. Pixels pick the frame with the largest focus value (ties: 3×3 Sobel small-region measure), and the binary decision maps are smoothed by the fast guided filter before the weighted blend.

### Neural fusion (StackMFF V3 and V4)

The neural models estimate the probability that a pixel is in focus in each
source frame. OpenFocus uses those probabilities to blend pixels or to select
the frame with the strongest response. V4 Flash uses single-scale streaming
inference.

---

*OpenFocus is an open-source project. For updates, bug reports, and feature requests, please visit the project repository.*
