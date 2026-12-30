#ifndef OPENFOCUS_C_API_H
#define OPENFOCUS_C_API_H

/*
 * OpenFocus C11 Application Binary Interface (ABI)
 *
 * Pure C11 / C++17 interface over openfocus_core with zero Python, Qt, OpenCV,
 * or libtiff dependencies. All C++ exceptions are caught at the ABI boundary
 * and translated into of_status_t codes plus thread-local diagnostic messages.
 */

#include <stddef.h>
#include <stdint.h>

#define OF_C_API_VERSION_MAJOR 1
#define OF_C_API_VERSION_MINOR 10
#define OF_C_API_VERSION_PATCH 0

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(OPENFOCUS_C_API_BUILDING_SHARED)
#    define OF_API __declspec(dllexport)
#  elif defined(OPENFOCUS_C_API_USING_SHARED)
#    define OF_API __declspec(dllimport)
#  else
#    define OF_API
#  endif
#else
#  if defined(OPENFOCUS_C_API_BUILDING_SHARED) && (defined(__GNUC__) || defined(__clang__))
#    define OF_API __attribute__((visibility("default")))
#  else
#    define OF_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Versioning & runtime capability queries                                    */
/* -------------------------------------------------------------------------- */

/* Returns the C ABI semantic version string (e.g. "1.0.0"). Static lifetime. */
OF_API const char* of_c_api_version(void);

/* Returns the OpenFocus engine version string (e.g. "2.2.1"). Static lifetime. */
OF_API const char* of_engine_version(void);

/* Returns the active CPU SIMD backend name ("AVX-512", "AVX2", "NEON", or "Scalar"). */
OF_API const char* of_simd_isa_name(void);

/* -------------------------------------------------------------------------- */
/* Error reporting & status codes                                             */
/* -------------------------------------------------------------------------- */

typedef enum of_status_t {
    OF_STATUS_OK = 0,
    OF_STATUS_INVALID_ARG = 1,
    OF_STATUS_IO_ERROR = 2,
    OF_STATUS_CANCELLED = 3,
    OF_STATUS_OUT_OF_MEMORY = 4,
    OF_STATUS_UNSUPPORTED = 5,
    OF_STATUS_INTERNAL = 6,
    OF_STATUS_NOT_FOUND = 7
} of_status_t;

/*
 * Returns the most recent error diagnostic on the calling thread as a
 * null-terminated UTF-8 string, or "" when the last call succeeded.
 * The returned pointer remains valid until the next OpenFocus C API call
 * on the same thread. Never returns NULL.
 */
OF_API const char* of_last_error_message(void);

/* -------------------------------------------------------------------------- */
/* Cooperative cancellation token                                             */
/* -------------------------------------------------------------------------- */

typedef struct of_cancel_token_t of_cancel_token_t;

/* Allocates a new non-cancelled token, or NULL on allocation failure. */
OF_API of_cancel_token_t* of_cancel_token_create(void);

/* Marks the token cancelled. Thread-safe; safe to call from any thread or callback. */
OF_API void of_cancel_token_cancel(of_cancel_token_t* token);

/* Returns 1 if token is non-NULL and cancelled, otherwise 0. Thread-safe. */
OF_API int of_cancel_token_is_cancelled(const of_cancel_token_t* token);

/* Destroys a token created by of_cancel_token_create. NULL is a no-op. */
OF_API void of_cancel_token_destroy(of_cancel_token_t* token);

/* -------------------------------------------------------------------------- */
/* Progress callback                                                          */
/* -------------------------------------------------------------------------- */

/*
 * Invoked synchronously on the calling thread during streaming operations.
 * current_frame is 1-based (1..total_frames). stage is a short ASCII label
 * such as "inspect", "align", "fuse", "depth", "depth_post", or "merge".
 */
typedef void (*of_progress_fn)(
    int current_frame,
    int total_frames,
    const char* stage,
    void* user_data
);

/* -------------------------------------------------------------------------- */
/* Fast TIFF header inspection                                                */
/* -------------------------------------------------------------------------- */

typedef struct of_tiff_info_t {
    uint32_t struct_size;
    uint32_t width;
    uint32_t height;
    uint32_t rows_per_strip;
    uint32_t strip_count;
    uint16_t bits_per_sample;
    uint16_t channels;
    uint16_t photometric;
    uint16_t compression;
    uint16_t planar_config;
    uint16_t predictor;
    uint16_t sample_format;
    uint16_t orientation;
    uint8_t big_endian;
    uint8_t is_bigtiff;
    uint8_t is_tiled;
    uint8_t multi_page;
    uint64_t file_size;
    uint64_t total_strip_bytes;
    uint8_t is_streamable;
    uint8_t reserved[7];
} of_tiff_info_t;

/*
 * Parses IFD0 of a Classic TIFF or BigTIFF file. Pixel data is read only for
 * RGB with samples=4 and no ExtraSamples tag, to check the fourth channel.
 * Populates *out_info (including out_info->struct_size = sizeof(of_tiff_info_t)).
 * is_streamable is set for strip-based chunky RGB (photometric=2, samples=3) or
 * grayscale (photometric=0 or 1, samples=1) 8/16-bit unsigned TIFFs using
 * uncompressed or PackBits strips without a predictor or reversed bit order,
 * and Orientation 1..8.
 * Without a PhotometricInterpretation tag, photometric is 0 (white is zero).
 * RGB with samples=4 is accepted, and its fourth channel dropped, when that
 * channel is not alpha: ExtraSamples=0, or no ExtraSamples tag and either every
 * fourth sample at its maximum, or every fourth sample 0 and some R, G or B
 * sample above 0. Tiled, planar and other layouts report is_streamable=0.
 */
OF_API of_status_t of_inspect_tiff(const char* path, of_tiff_info_t* out_info);

/*
 * Lists the physical TIFF page indices that are source frames (skipping
 * thumbnail/mask/reduced-overview pages, matching Python's loader) for a
 * multi-page classic TIFF/BigTIFF (additive since C ABI 1.10.0).
 * *out_count receives the total page count on success. Pass out_pages == NULL
 * (or capacity == 0) to query the count; otherwise capacity must be at least
 * the count, and the indices are written to out_pages. Single-page TIFFs yield
 * one index (0). Returns OF_STATUS_INVALID_ARG for null/empty path or null
 * out_count, OF_STATUS_IO_ERROR for unreadable/non-TIFF files, and
 * OF_STATUS_UNSUPPORTED if the file has no source pages.
 */
OF_API of_status_t of_tiff_source_pages(
    const char* path,
    int32_t* out_pages,
    int32_t capacity,
    int32_t* out_count
);

/*
 * Detects TIFF IFD0 microscopy calibration in micrometres per pixel using the
 * native subset of utils/scalebar.py rules: OME PhysicalSizeX/PhysicalSizeXUnit,
 * ImageJ "ImageJ=" + "unit=" with XResolution, and ResolutionUnit=3 (cm)
 * 1e4/XResolution, with finite plausible bounds [1e-4, 1e3]. Reads classic TIFF
 * and BigTIFF tags without decoding pixels. Returns OF_STATUS_OK and writes
 * *out_um_per_px on success, OF_STATUS_NOT_FOUND (out=0) when tags are absent,
 * malformed, or implausible, OF_STATUS_INVALID_ARG for null/empty inputs, and
 * OF_STATUS_IO_ERROR for unreadable/non-TIFF files. Malformed metadata tags do
 * not throw or break normal TIFF opening.
 */
OF_API of_status_t of_detect_tiff_calibration_um(const char* path, double* out_um_per_px);

/* -------------------------------------------------------------------------- */
/* Output image buffer handle                                                 */
/* -------------------------------------------------------------------------- */

/*
 * Contiguous chunky RGB image buffer owned by the OpenFocus runtime.
 * For 8-bit buffers, data holds uint8_t RGB triplets.
 * For 16-bit buffers, data holds host-endian uint16_t RGB triplets.
 * Always release returned buffers with of_image_buffer_destroy().
 */
typedef struct of_image_buffer_t {
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t bits_per_sample;
    size_t row_stride_bytes;
    uint8_t* data;
} of_image_buffer_t;

/* Releases an image buffer returned by of_fuse_tiff_stack. NULL is a no-op. */
OF_API void of_image_buffer_destroy(of_image_buffer_t* image);

/*
 * Atomically writes an 8-bit or 16-bit 3-channel RGB image buffer as an
 * uncompressed chunky RGB TIFF (Classic TIFF below 4 GiB, BigTIFF above).
 */
OF_API of_status_t of_image_buffer_write_tiff(
    const of_image_buffer_t* image,
    const char* output_path
);

/* -------------------------------------------------------------------------- */
/* Streaming TIFF stack fusion                                                */
/* -------------------------------------------------------------------------- */

typedef enum of_fuse_method_t {
    OF_METHOD_A = 0,
    OF_METHOD_B = 1,
    OF_METHOD_C = 2
} of_fuse_method_t;

typedef enum of_align_mode_t {
    OF_ALIGN_NONE = 0,
    OF_ALIGN_ECC = 1,
    OF_ALIGN_OPENFOCUS = 2
} of_align_mode_t;

/* Bitmask flags for of_fuse_options_t.flags (added in C ABI 1.2.0): */
#define OF_FUSE_FLAG_NONE               0u
#define OF_FUSE_FLAG_MATCH_EXPOSURE     (1u << 0)
#define OF_FUSE_FLAG_MATCH_EXPOSURE_RGB (1u << 1)

typedef struct of_fuse_options_t {
    uint32_t struct_size;
    int32_t method;       /* of_fuse_method_t (default: OF_METHOD_B) */
    int32_t radius;       /* Focus radius for A/B: 1..50 (default: 8) */
    int32_t feather;      /* Transition feather for B: 0..10 (default: 3) */
    double smoothing;     /* Smoothing level for A/B/C: 0.0..34.0 (default: 4.0) */
    int32_t num_threads;  /* Worker thread cap: 0 = automatic (default: 0) */
    uint32_t flags;       /* Bitmask of OF_FUSE_FLAG_* (default: OF_FUSE_FLAG_NONE) */
    /* Added in C ABI 1.1.0 (guarded by struct_size for 1.0.0 binary compatibility): */
    int32_t align_mode;   /* of_align_mode_t (default: OF_ALIGN_NONE) */
    uint32_t reserved_v11;/* Reserved padding for 8-byte alignment (must be 0) */
    /* Added in C ABI 1.6.0 (guarded by struct_size; zero/false defaults for older callers): */
    int32_t reverse_order;      /* 0 = asc (default), 1 = reverse frame order before stacking */
    int32_t base_frame_correct; /* 0 = off (default), 1 = first-frame low-frequency correction */
    int32_t sharpen_output;     /* 0 = off (default), 1 = apply output unsharp mask */
    int32_t sharpen_strength;   /* 0..200 percent, default 100 (matches output_sharpen) */
} of_fuse_options_t;

/* Initializes *opts with ABI struct_size and default fusion parameters. */
OF_API of_status_t of_fuse_options_init_defaults(of_fuse_options_t* opts);

/*
 * Fuses a stack of 2..65536 streamable RGB or grayscale 8-bit or 16-bit TIFF
 * frames using openfocus_core's bounded-memory streaming pipeline. Frames with
 * photometric=0 or samples=4 are the exception: all of them are decoded into
 * memory first. Grayscale input frames are expanded to R=G=B so the output
 * buffer is always 3-channel RGB. Optionally preceded by:
 * - Pure-C++17 alignment (OF_ALIGN_ECC or OF_ALIGN_OPENFOCUS), anchored to
 *   the middle reference frame (num_frames / 2).
 * - Pure-C++17 exposure matching (OF_FUSE_FLAG_MATCH_EXPOSURE for scalar
 *   intensity or OF_FUSE_FLAG_MATCH_EXPOSURE_RGB for per-channel RGB gains),
 *   anchored to the middle reference frame and applied in-place/fused in the
 *   streaming ring with zero extra frame copies.
 *
 * - opts may be NULL to use default options.
 * - cancel may be NULL if cooperative cancellation is not needed.
 * - progress may be NULL if progress notifications are not needed.
 * - On success, *out_image receives a newly allocated of_image_buffer_t* that
 *   the caller must free via of_image_buffer_destroy().
 * - On any error or cancellation, *out_image is set to NULL.
 */
OF_API of_status_t of_fuse_tiff_stack(
    const char* const* paths,
    int num_frames,
    const of_fuse_options_t* opts,
    of_cancel_token_t* cancel,
    of_progress_fn progress,
    void* user_data,
    of_image_buffer_t** out_image
);

/* -------------------------------------------------------------------------- */
/* Interactive Canvas Engine (DisplayPyramid, Viewport/Wipe, Dirty Rect, Dab) */
/* -------------------------------------------------------------------------- */

typedef enum of_pixel_format_t {
    OF_PIXEL_FORMAT_RGB = 0,
    OF_PIXEL_FORMAT_BGR = 1,
    OF_PIXEL_FORMAT_RGBA = 2,
    OF_PIXEL_FORMAT_BGRA = 3,
    OF_PIXEL_FORMAT_GRAY = 4
} of_pixel_format_t;

typedef enum of_interp_mode_t {
    OF_INTERP_AUTO = 0,
    OF_INTERP_NEAREST = 1,
    OF_INTERP_BILINEAR = 2
} of_interp_mode_t;

typedef enum of_wipe_orientation_t {
    OF_WIPE_VERTICAL = 0,
    OF_WIPE_HORIZONTAL = 1
} of_wipe_orientation_t;

typedef enum of_wipe_peek_side_t {
    OF_WIPE_PEEK_NONE = 0,
    OF_WIPE_PEEK_SHOW_A = 1,
    OF_WIPE_PEEK_SHOW_B = 2
} of_wipe_peek_side_t;

typedef enum of_mask_kind_t {
    OF_MASK_NONE = 0,
    OF_MASK_FLOAT32 = 1,
    OF_MASK_UINT8 = 2,
    OF_MASK_BOOL8 = 3
} of_mask_kind_t;

typedef struct of_dirty_rect_t {
    int32_t x0;
    int32_t y0;
    int32_t x1;
    int32_t y1;
} of_dirty_rect_t;

typedef struct of_bgra_color_t {
    uint8_t b;
    uint8_t g;
    uint8_t r;
    uint8_t a;
} of_bgra_color_t;

typedef struct of_viewport_spec_t {
    uint32_t struct_size;    /* Must equal sizeof(of_viewport_spec_t) */
    int32_t interp;          /* of_interp_mode_t (default: OF_INTERP_AUTO) */
    double src_x;
    double src_y;
    double zoom;
    of_bgra_color_t bg_color;
    uint32_t reserved;       /* Must be 0 */
} of_viewport_spec_t;

typedef struct of_wipe_spec_t {
    uint32_t struct_size;    /* Must equal sizeof(of_wipe_spec_t) */
    int32_t orientation;     /* of_wipe_orientation_t (default: OF_WIPE_VERTICAL) */
    int32_t peek;            /* of_wipe_peek_side_t (default: OF_WIPE_PEEK_NONE) */
    int32_t divider_thickness;
    double split_pos;
    of_bgra_color_t divider_color;
    uint32_t reserved;       /* Must be 0 */
} of_wipe_spec_t;

typedef struct of_brush_dab_spec_t {
    uint32_t struct_size;    /* Must equal sizeof(of_brush_dab_spec_t) */
    int32_t mask_kind;       /* of_mask_kind_t (default: OF_MASK_NONE) */
    double cx;
    double cy;
    double radius;
    double hardness;         /* 0.0..1.0 */
    double opacity;          /* 0.0..1.0 */
    const void* mask_data;   /* Optional mask buffer, or NULL when mask_kind == OF_MASK_NONE */
    int64_t mask_row_stride_elems; /* 0 uses tightly packed width */
    int32_t offset_x;
    int32_t offset_y;
    int32_t num_threads;     /* 0 = automatic */
    uint32_t reserved;       /* Must be 0 */
} of_brush_dab_spec_t;

typedef struct of_display_pyramid_t of_display_pyramid_t;

/*
 * Builds an in-memory BGRA32 mipmap pyramid from an 8-bit image buffer.
 * - row_stride_bytes == 0 uses tightly packed (width * channels).
 * - min_dim == 0 uses the default minimum mip dimension (256 px).
 * - On success, *out_pyramid receives a handle to free via of_canvas_pyramid_destroy().
 */
OF_API of_status_t of_canvas_pyramid_create_u8(
    const uint8_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    int32_t format,
    int32_t min_dim,
    int32_t num_threads,
    of_display_pyramid_t** out_pyramid
);

/*
 * Builds an in-memory BGRA32 mipmap pyramid from a 16-bit image buffer.
 * - row_stride_elems == 0 uses tightly packed (width * channels) uint16 elements.
 * - min_dim == 0 uses the default minimum mip dimension (256 px).
 * - On success, *out_pyramid receives a handle to free via of_canvas_pyramid_destroy().
 */
OF_API of_status_t of_canvas_pyramid_create_u16(
    const uint16_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_elems,
    int32_t format,
    int32_t min_dim,
    int32_t num_threads,
    of_display_pyramid_t** out_pyramid
);

/* Destroys a display pyramid created by of_canvas_pyramid_create_*. NULL is a no-op. */
OF_API void of_canvas_pyramid_destroy(of_display_pyramid_t* pyramid);

/* Returns total mipmap buffer bytes owned by pyramid, or 0 if pyramid is NULL. */
OF_API size_t of_canvas_pyramid_memory_bytes(const of_display_pyramid_t* pyramid);

/*
 * Queries level-0 width, level-0 height, and mipmap level count of a pyramid.
 * Any of out_width, out_height, or out_num_levels may be NULL.
 */
OF_API of_status_t of_canvas_pyramid_dimensions(
    const of_display_pyramid_t* pyramid,
    int32_t* out_width,
    int32_t* out_height,
    int32_t* out_num_levels
);

/*
 * Renders only visible viewport pixels from pyramid into caller-owned out_bgra
 * (BGRA32, 4 bytes/pixel). out_stride_bytes == 0 uses tightly packed (vw * 4).
 */
OF_API of_status_t of_canvas_render_viewport_bgra(
    const of_display_pyramid_t* pyramid,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    int32_t num_threads
);

/*
 * Single-pass wipe comparison renderer compositing pyr_a and pyr_b directly
 * into caller-owned out_bgra. out_stride_bytes == 0 uses tightly packed (vw * 4).
 */
OF_API of_status_t of_canvas_render_wipe_viewport_bgra(
    const of_display_pyramid_t* pyr_a,
    const of_display_pyramid_t* pyr_b,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    const of_wipe_spec_t* wipe,
    int32_t num_threads
);

/*
 * Incrementally updates a dirty rectangle of pyramid from a full-resolution
 * uint8 source buffer and propagates changes upward through all mip levels.
 * out_updated_rect may be NULL.
 */
OF_API of_status_t of_canvas_update_dirty_rect_u8(
    of_display_pyramid_t* pyramid,
    const uint8_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    int32_t format,
    of_dirty_rect_t rect,
    int32_t num_threads,
    of_dirty_rect_t* out_updated_rect
);

/*
 * Incrementally updates a dirty rectangle of pyramid from a full-resolution
 * uint16 source buffer and propagates changes upward through all mip levels.
 * out_updated_rect may be NULL.
 */
OF_API of_status_t of_canvas_update_dirty_rect_u16(
    of_display_pyramid_t* pyramid,
    const uint16_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_elems,
    int32_t format,
    of_dirty_rect_t rect,
    int32_t num_threads,
    of_dirty_rect_t* out_updated_rect
);

/*
 * Composites a circular soft/hard brush dab from source onto canvas in place (uint8).
 * - canvas_row_stride_elems / source_row_stride_elems == 0 use tightly packed (width * channels).
 * - out_dirty_rect (optional, may be NULL) receives the tight modified rectangle.
 */
OF_API of_status_t of_canvas_composite_brush_dab_u8(
    uint8_t* canvas,
    const uint8_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    const of_brush_dab_spec_t* dab,
    of_dirty_rect_t* out_dirty_rect
);

/*
 * Composites a circular soft/hard brush dab from source onto canvas in place (uint16).
 * - canvas_row_stride_elems / source_row_stride_elems == 0 use tightly packed (width * channels).
 * - out_dirty_rect (optional, may be NULL) receives the tight modified rectangle.
 */
OF_API of_status_t of_canvas_composite_brush_dab_u16(
    uint16_t* canvas,
    const uint16_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    const of_brush_dab_spec_t* dab,
    of_dirty_rect_t* out_dirty_rect
);

/* -------------------------------------------------------------------------- */
/* Stateful Native Session Engine (added in C ABI 1.3.0)                      */
/* -------------------------------------------------------------------------- */

typedef struct of_session_t of_session_t;

typedef enum of_session_state_t {
    OF_SESSION_STATE_IDLE = 0,
    OF_SESSION_STATE_RUNNING = 1,
    OF_SESSION_STATE_COMPLETED = 2,
    OF_SESSION_STATE_CANCELLED = 3,
    OF_SESSION_STATE_FAILED = 4
} of_session_state_t;

typedef struct of_session_render_state_t {
    uint32_t struct_size;    /* Populated with sizeof(of_session_render_state_t) */
    int32_t state;           /* of_session_state_t */
    int32_t current_frame;   /* 0 when idle; 1..total_frames while active/completed */
    int32_t total_frames;    /* Total frames in current stage or loaded stack */
    char stage[32];          /* Null-terminated ASCII stage label */
    char last_error[256];    /* Null-terminated UTF-8 diagnostic on failure/cancel, or "" */
    double elapsed_ms;       /* Live elapsed time while RUNNING, final time once terminal */
} of_session_render_state_t;

/* Allocates a new stateful native session, or NULL on allocation failure. */
OF_API of_session_t* of_session_create(void);

/*
 * Destroys a session created by of_session_create(). Deterministically cancels
 * and joins any in-flight background render thread before freeing resources.
 * NULL is a no-op.
 */
OF_API void of_session_destroy(of_session_t* session);

/*
 * Replaces the session's loaded TIFF stack with `count` file and/or directory
 * paths (directories are expanded to naturally sorted .tif/.tiff regular files).
 * Accepts the layouts for which of_inspect_tiff() reports is_streamable; all
 * frames must share oriented dimensions and bits per sample. Grayscale frames
 * are expanded to R=G=B for rendering and export, and photometric=0 is
 * inverted. Frames with photometric=0 or samples=4 are decoded here and kept in
 * memory; others are read when needed. Validates and inspects TIFF headers,
 * caches metadata, cancels/joins any active render, and resets stale
 * outputs and DisplayPyramid caches. Passing count == 0 clears the stack
 * cleanly (paths may be NULL when count == 0).
 */
OF_API of_status_t of_session_set_stack_paths(
    of_session_t* session,
    const char* const* paths,
    int32_t count
);

/*
 * Replaces the session's loaded TIFF stack with `count` explicit
 * (path, page) frames (additive since C ABI 1.10.0). `pages[i]` selects the
 * 0-based physical TIFF page (IFD chain index) of `paths[i]`; paths must be
 * regular TIFF files (no directory expansion) and pages must be >= 0. Layouts
 * and memory use are as for of_session_set_stack_paths(). All frames must share
 * oriented dimensions and bits per sample. Passing count == 0 clears the stack
 * cleanly (paths/pages may be NULL).
 */
OF_API of_status_t of_session_set_stack_tiff_pages(
    of_session_t* session,
    const char* const* paths,
    const int32_t* pages,
    int32_t count
);

/*
 * Replaces the session's loaded stack with `count` pre-decoded packed RGB
 * frames held in caller memory (additive since C ABI 1.8.0). Every frame is
 * a tightly packed chunky RGB buffer of `frame_bytes[i]` bytes with
 * width * height * 3 * (bits_per_sample / 8) bytes, in native host byte order
 * (8-bit RGB or native-endian uint16 RGB; no alpha, no row padding). All frames
 * must share width, height and bits_per_sample (8 or 16; dimensions 1..65536).
 * The ABI validates arguments, copies each payload into session-owned memory
 * before returning (the caller may free/reuse buffers immediately), cancels and
 * joins any active render, and resets stale outputs/pyramids.
 * `source_paths` is optional: NULL/omitted uses synthetic frame_N labels, or a
 * `count`-entry array of non-empty UTF-8 original labels (e.g. source files).
 * Passing count == 0 clears the stack cleanly (all other arguments ignored).
 * Returns OF_STATUS_INVALID_ARG for invalid arguments/unsupported dimensions or
 * bit depth, and OF_STATUS_UNSUPPORTED/IO_ERROR/INTERNAL as translated.
 */
OF_API of_status_t of_session_set_stack_rgb(
    of_session_t* session,
    int32_t count,
    const uint8_t* const* frames,
    const uint64_t* frame_bytes,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    const char* const* source_paths
);

/* Returns the number of loaded frames in session, or 0 if session is NULL. */
OF_API int32_t of_session_frame_count(const of_session_t* session);

/*
 * Populates *out_info with cached TIFF header metadata for 0-based `frame_index`.
 * width/height are the logical oriented dimensions (5..8 swap the stored
 * header width/height); channels reports the stored samples per pixel.
 * is_streamable is determined again as in of_inspect_tiff().
 * Returns OF_STATUS_INVALID_ARG if session/out_info is NULL or frame_index is out of range.
 */
OF_API of_status_t of_session_frame_info(
    const of_session_t* session,
    int32_t frame_index,
    of_tiff_info_t* out_info
);

/*
 * Launches background async alignment + exposure matching + OpenFocus A/B/C fusion
 * on a worker thread owned by the session.
 * - opts may be NULL to use default options (v1.0/v1.1/v1.2+ struct_size compatible).
 * - Returns OF_STATUS_INVALID_ARG if another non-cancelled render is already running
 *   or fewer than 2 frames are loaded.
 */
OF_API of_status_t of_session_start_render(
    of_session_t* session,
    const of_fuse_options_t* opts
);

/*
 * Populates *out_state with a thread-safe non-blocking snapshot of the session's
 * render state, frame progress, stage label, error string, and elapsed_ms.
 */
OF_API of_status_t of_session_get_render_state(
    const of_session_t* session,
    of_session_render_state_t* out_state
);

/*
 * Requests cooperative cancellation of the session's active render.
 * Lock-free and safe to call from any thread at any time. NULL is a no-op.
 */
OF_API void of_session_cancel_render(of_session_t* session);

/*
 * Waits for an active render to reach a terminal state and deterministically joins
 * the worker thread.
 * - timeout_ms < 0: wait indefinitely until finished.
 * - timeout_ms == 0: poll without blocking.
 * - timeout_ms > 0: wait up to timeout_ms milliseconds.
 * - out_state (optional, may be NULL) receives the resulting render state snapshot.
 */
OF_API of_status_t of_session_wait_render(
    of_session_t* session,
    int32_t timeout_ms,
    of_session_render_state_t* out_state
);

/*
 * Renders the session's completed output viewport directly into caller-owned
 * out_bgra (BGRA32, 4 bytes/pixel) using the session's lazily built, bounded
 * DisplayPyramid cache (<= 256 MiB, zero heap allocations per frame once cached).
 * out_stride_bytes == 0 uses tightly packed (vw * 4).
 */
OF_API of_status_t of_session_render_output_viewport_bgra(
    of_session_t* session,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    int32_t num_threads
);

/*
 * Renders one loaded source frame viewport directly into caller-owned out_bgra
 * (BGRA32, 4 bytes/pixel), using the session's bounded DisplayPyramid cache.
 * Usable before any render completes; after a completed render, alignment and
 * exposure transforms are applied when available. frame_index must be in range.
 */
OF_API of_status_t of_session_render_source_viewport_bgra(
    of_session_t* session,
    int32_t frame_index,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    int32_t num_threads
);

/*
 * Single-pass wipe comparison rendering reference source frame `frame_index`
 * (side A: left/top) against the completed output (side B: right/bottom)
 * directly into caller-owned out_bgra using the session's bounded DisplayPyramid cache.
 * out_stride_bytes == 0 uses tightly packed (vw * 4).
 */
OF_API of_status_t of_session_render_wipe_viewport_bgra(
    of_session_t* session,
    int32_t frame_index,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const of_viewport_spec_t* vp,
    const of_wipe_spec_t* wipe,
    int32_t num_threads
);

/*
 * Atomically exports the session's completed output as an uncompressed chunky RGB
 * TIFF (8-bit or 16-bit, Classic TIFF below 4 GiB, BigTIFF above).
 */
OF_API of_status_t of_session_export_output_tiff(
    const of_session_t* session,
    const char* output_path
);

/*
 * Atomically exports the session's completed output as an RGB PNG
 * (8-bit or 16-bit, no filter).
 */
OF_API of_status_t of_session_export_output_png(
    const of_session_t* session,
    const char* output_path
);

/*
 * Atomically exports a sub-rectangle (x, y, width, height) of the completed output
 * as an uncompressed chunky RGB TIFF or RGB PNG, preserving 8/16-bit depth.
 * Invalid or out-of-bounds regions leave session state and destination untouched.
 */
OF_API of_status_t of_session_export_output_region_tiff(
    const of_session_t* session,
    int32_t x,
    int32_t y,
    int32_t width,
    int32_t height,
    const char* output_path
);

OF_API of_status_t of_session_export_output_region_png(
    const of_session_t* session,
    int32_t x,
    int32_t y,
    int32_t width,
    int32_t height,
    const char* output_path
);

/*
 * Sets/gets the microscopy output calibration (µm/px) attached to subsequent
 * native TIFF exports (full and region; additive since C ABI 1.9.0).
 * 0.0 (the default) disables calibration tags and preserves exact existing
 * TIFF bytes; positive values must be within 1e-4..1e3 µm/px and are written
 * as IFD0 ResolutionUnit=3 (cm) with XResolution/YResolution = 1e4 / um_per_px.
 * PNG and non-TIFF exports are unaffected.
 */
OF_API of_status_t of_session_set_output_calibration_um(
    of_session_t* session,
    double um_per_px
);

OF_API of_status_t of_session_get_output_calibration_um(
    const of_session_t* session,
    double* out_um_per_px
);

/*
 * Atomically saves the session's loaded stack paths and current render options
 * (defaults before first render, or last started render options) to a project file.
 */
OF_API of_status_t of_session_save_project(
    const of_session_t* session,
    const char* output_path
);

/*
 * Loads stack paths and render options from a project file, replacing the session's
 * loaded stack and options. Invalid or missing project files leave session state intact.
 */
OF_API of_status_t of_session_load_project(
    of_session_t* session,
    const char* input_path
);

/*
 * Populates *out_opts with the session's current render options.
 * The returned struct_size is always sizeof(of_fuse_options_t).
 */
OF_API of_status_t of_session_get_options(
    const of_session_t* session,
    of_fuse_options_t* out_opts
);

/* -------------------------------------------------------------------------- */
/* Depth Map Capture, Preview, and Export (added in C ABI 1.4.0)              */
/* -------------------------------------------------------------------------- */

typedef struct of_depth_info_t {
    uint32_t struct_size;       /* Populated with sizeof(of_depth_info_t) */
    int32_t available;          /* 1 when a completed depth map is retained, else 0 */
    int32_t width;              /* Depth map width in pixels (0 when unavailable) */
    int32_t height;             /* Depth map height in pixels (0 when unavailable) */
    int32_t frame_count;        /* Source frame count; value * (frame_count - 1) = frame index */
    uint32_t reserved;          /* Reserved padding (always 0) */
} of_depth_info_t;

/*
 * Enables or disables OpenFocus B depth-map retention for subsequent renders.
 * Disabled by default; normal renders retain no depth memory. Disabling releases
 * any retained depth map immediately. OpenFocus A/C do not produce depth maps.
 */
OF_API of_status_t of_session_set_depth_capture(
    of_session_t* session,
    int32_t enabled
);

/*
 * Populates *out_enabled with 1 when depth capture is enabled, else 0.
 */
OF_API of_status_t of_session_get_depth_capture(
    const of_session_t* session,
    int32_t* out_enabled
);

/*
 * Populates *out_info with retained depth-map availability and dimensions.
 * Always succeeds for a valid session/out_info, with available == 0 when no
 * depth map is currently retained.
 */
OF_API of_status_t of_session_get_depth_info(
    const of_session_t* session,
    of_depth_info_t* out_info
);

/*
 * Copies row-major float32 normalized focus positions in [0, 1] (width * height
 * values) into caller-owned out_values. `count` must be at least width * height.
 * Returns OF_STATUS_UNSUPPORTED when no depth map is available.
 */
OF_API of_status_t of_session_copy_depth_normalized(
    const of_session_t* session,
    float* out_values,
    int64_t count
);

/*
 * Renders the full-resolution turbo-colorized depth map (matching
 * utils/colormap.py Turbo) into caller-owned BGRA32 (4 bytes/pixel).
 * out_stride_bytes == 0 uses tightly packed (width * 4).
 * Returns OF_STATUS_UNSUPPORTED when no depth map is available.
 */
OF_API of_status_t of_session_render_depth_bgra(
    const of_session_t* session,
    uint8_t* out_bgra,
    int64_t out_stride_bytes,
    int32_t num_threads
);

/*
 * Atomically exports the full-resolution turbo-colorized depth map as an 8-bit
 * RGB PNG. Returns OF_STATUS_UNSUPPORTED when no depth map is available.
 */
OF_API of_status_t of_session_export_depth_png(
    const of_session_t* session,
    const char* output_path
);

/* -------------------------------------------------------------------------- */
/* Global Retouch Tone Controls (added in C ABI 1.5.0)                        */
/* -------------------------------------------------------------------------- */

typedef struct of_tone_settings_t {
    uint32_t struct_size;       /* Populated with sizeof(of_tone_settings_t) */
    float exposure;             /* Exposure in EV (2^x); 0 is identity */
    float contrast;             /* Contrast in EV (2^x); 0 is identity */
    float highlights;           /* [-1, 1], 0 is identity */
    float shadows;              /* [-1, 1], 0 is identity */
    float saturation;           /* [-1, 1], 0 is identity */
    float temperature;          /* [-1, 1], 0 is identity */
    float sharpen;              /* Unsharp strength percent [0, 200]; kernel amount = sharpen / 200 */
} of_tone_settings_t;

/*
 * Populates out_settings with sizeof(of_tone_settings_t) and all identity values.
 */
OF_API of_status_t of_tone_settings_init_defaults(
    of_tone_settings_t* out_settings
);

/*
 * Applies global non-destructive retouch tone settings to the completed output.
 * The originally fused output is retained; identity settings restore it exactly.
 * Settings persist across subsequent renders and are applied to existing output,
 * previews, and all output exports (TIFF/PNG/regions/viewport). Returns
 * OF_STATUS_INVALID_ARG for malformed settings or out-of-range values.
 */
OF_API of_status_t of_session_set_tone_settings(
    of_session_t* session,
    const of_tone_settings_t* settings
);

/*
 * Populates out_settings with the session's current tone settings.
 */
OF_API of_status_t of_session_get_tone_settings(
    const of_session_t* session,
    of_tone_settings_t* out_settings
);

/* -------------------------------------------------------------------------- */
/* Zero-SDK OpenCL GPU Discovery (added in C ABI 1.3.0)                       */
/* -------------------------------------------------------------------------- */

typedef struct of_gpu_device_info_t {
    uint32_t struct_size;       /* Populated with sizeof(of_gpu_device_info_t) */
    uint32_t compute_units;     /* CL_DEVICE_MAX_COMPUTE_UNITS */
    uint64_t global_mem_bytes;  /* CL_DEVICE_GLOBAL_MEM_SIZE */
    uint64_t max_alloc_bytes;   /* CL_DEVICE_MAX_MEM_ALLOC_SIZE */
    char platform[128];         /* Null-terminated OpenCL platform name */
    char name[128];             /* Null-terminated OpenCL device name */
    char vendor[128];           /* Null-terminated OpenCL device vendor */
    uint8_t has_fp64;           /* 1 if cl_khr_fp64 is supported, else 0 */
    uint8_t is_gpu;             /* 1 if CL_DEVICE_TYPE_GPU, else 0 */
    uint8_t unified_memory;     /* 1 if CL_DEVICE_HOST_UNIFIED_MEMORY, else 0 */
    uint8_t reserved[5];        /* Reserved padding (always 0) */
} of_gpu_device_info_t;

/* Returns 1 if an OpenCL ICD runtime and at least one device are available, else 0. */
OF_API int of_gpu_opencl_available(void);

/* Returns the number of discovered available OpenCL devices (0 when unavailable). */
OF_API uint32_t of_gpu_device_count(void);

/*
 * Populates *out_info with metadata for discovered OpenCL device `index` (0-based).
 * Returns OF_STATUS_INVALID_ARG if out_info is NULL or index >= of_gpu_device_count().
 */
OF_API of_status_t of_gpu_get_device_info(
    uint32_t index,
    of_gpu_device_info_t* out_info
);

#ifdef __cplusplus
}
#endif

#endif /* OPENFOCUS_C_API_H */
