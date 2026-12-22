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
#define OF_C_API_VERSION_MINOR 0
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
 * such as "inspect", "fuse", "depth", "depth_post", or "merge".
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

typedef struct of_fuse_options_t {
    uint32_t struct_size;
    int32_t method;       /* of_fuse_method_t (default: OF_METHOD_B) */
    int32_t radius;       /* Focus radius for A/B: 1..50 (default: 8) */
    int32_t feather;      /* Transition feather for B: 0..10 (default: 3) */
    double smoothing;     /* Smoothing level for A/B/C: 0.0..34.0 (default: 4.0) */
    int32_t num_threads;  /* Worker thread cap: 0 = automatic (default: 0) */
    uint32_t flags;       /* Reserved for future ABI extensions (must be 0) */
} of_fuse_options_t;

/* Initializes *opts with ABI struct_size and default fusion parameters. */
OF_API of_status_t of_fuse_options_init_defaults(of_fuse_options_t* opts);

/*
 * Fuses a stack of 2..65536 streamable RGB 8-bit or 16-bit TIFF frames using
 * openfocus_core's bounded-memory streaming pipeline.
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

#ifdef __cplusplus
}
#endif

#endif /* OPENFOCUS_C_API_H */
