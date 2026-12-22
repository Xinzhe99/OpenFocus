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
#define OF_C_API_VERSION_MINOR 2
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
    OF_STATUS_INTERNAL = 6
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
/* Fast TIFF header inspection (zero pixel decoding)                          */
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
 * Parses IFD0 of a Classic TIFF or BigTIFF file without reading pixel data.
 * Populates *out_info (including out_info->struct_size = sizeof(of_tiff_info_t)).
 */
OF_API of_status_t of_inspect_tiff(const char* path, of_tiff_info_t* out_info);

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
} of_fuse_options_t;

/* Initializes *opts with ABI struct_size and default fusion parameters. */
OF_API of_status_t of_fuse_options_init_defaults(of_fuse_options_t* opts);

/*
 * Fuses a stack of 2..65536 streamable RGB 8-bit or 16-bit TIFF frames using
 * openfocus_core's bounded-memory streaming pipeline, optionally preceded by:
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

#ifdef __cplusplus
}
#endif

#endif /* OPENFOCUS_C_API_H */
