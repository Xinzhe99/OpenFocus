#pragma once

#include "async_pipeline.hpp"
#include "canvas_engine.hpp"
#include "native_tiff_io.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace openfocus {
namespace session {

struct CancelledError : std::runtime_error {
    explicit CancelledError(const char* msg = "operation cancelled")
        : std::runtime_error(msg) {}
};

struct UnsupportedError : std::runtime_error {
    explicit UnsupportedError(const std::string& msg)
        : std::runtime_error(msg) {}
};

struct IoError : std::runtime_error {
    explicit IoError(const std::string& msg)
        : std::runtime_error(msg) {}
};

enum class FuseMethod : int32_t {
    OpenFocusA = 0,
    OpenFocusB = 1,
    OpenFocusC = 2,
};

enum class AlignMode : int32_t {
    None = 0,
    Ecc = 1,
    OpenFocus = 2,
};

constexpr uint32_t kFuseFlagNone = 0u;
constexpr uint32_t kFuseFlagMatchExposure = (1u << 0);
constexpr uint32_t kFuseFlagMatchExposureRgb = (1u << 1);
constexpr uint32_t kSupportedFuseFlags = kFuseFlagMatchExposure | kFuseFlagMatchExposureRgb;

struct FuseOptions {
    int32_t method = static_cast<int32_t>(FuseMethod::OpenFocusB);
    int32_t radius = 8;
    int32_t feather = 3;
    double smoothing = 4.0;
    int32_t num_threads = 0;
    uint32_t flags = kFuseFlagNone;
    int32_t align_mode = static_cast<int32_t>(AlignMode::None);
    int32_t reverse_order = 0;
    int32_t base_frame_correct = 0;
    int32_t sharpen_output = 0;
    int32_t sharpen_strength = 100;
};

// Global non-destructive retouch tone controls applied to completed output.
// All-zero settings are the identity; sharpen is a strength percentage 0..200
// matching utils/output_sharpen.py (kernel amount = sharpen / 200).
struct ToneSettings {
    float exposure = 0.0f;
    float contrast = 0.0f;
    float highlights = 0.0f;
    float shadows = 0.0f;
    float saturation = 0.0f;
    float temperature = 0.0f;
    float sharpen = 0.0f;
};

bool tone_settings_identity(const ToneSettings& settings) noexcept;

// Validates finite values and the ranges used by utils/retouch.py and the
// native sharpen kernel. Throws std::invalid_argument on invalid settings.
void validate_tone_settings(const ToneSettings& settings);

// Validates FuseOptions bounds and enum values. Throws std::invalid_argument
// or UnsupportedError on invalid/unsupported fields.
void validate_fuse_options(const FuseOptions& opts);

// Natural-order filename comparator (numeric runs compared numerically, ASCII case-insensitive).
bool natural_less(const std::string& a, const std::string& b) noexcept;

// Expands any directory paths in `raw_inputs` to naturally sorted .tif/.tiff regular files
// (skipping hidden dot-files) while preserving explicit file paths in order.
std::vector<std::string> expand_tiff_paths(const std::vector<std::string>& raw_inputs,
                                           size_t max_files = 0);

struct OutputBuffer {
    uint32_t width = 0;
    uint32_t height = 0;
    uint16_t bits_per_sample = 0;
    size_t row_stride_bytes = 0;
    std::unique_ptr<uint8_t[]> data;
    std::vector<double> minv;
    std::vector<float> gains;
    bool any_non_identity_warp = false;
    bool any_non_unit_gain = false;
};

// Runs pure-C++17 alignment (none/ecc/openfocus) + exposure matching + OpenFocus A/B/C
// streaming ring fusion over already-inspected TIFF specs.
// When all three depth output pointers are non-null, OpenFocus B additionally returns
// its full-resolution focus codes, code scale, and frame count; A/C leave them empty.
OutputBuffer fuse_tiff_stack_specs(
    const std::vector<openfocus::TiffFrameSpec>& specs,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    const FuseOptions& opts,
    const std::function<bool()>& is_cancelled = {},
    const std::function<void(int, int, const char*)>& on_progress = {},
    std::vector<uint16_t>* depth_codes = nullptr,
    uint16_t* depth_scale = nullptr,
    uint32_t* depth_frame_count = nullptr
);

enum class RenderState : int32_t {
    Idle = 0,
    Running = 1,
    Completed = 2,
    Cancelled = 3,
    Failed = 4,
};

struct RenderSnapshot {
    RenderState state = RenderState::Idle;
    int32_t current_frame = 0;
    int32_t total_frames = 0;
    std::string stage;
    std::string last_error;
    double elapsed_ms = 0.0;
};

struct DepthInfo {
    bool available = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t frame_count = 0;
};

// Thread-safe stateful native session engine managing:
// - loaded TIFF stack metadata (with natural-sorted directory expansion),
// - background async alignment/exposure/fusion worker thread with cooperative cancel,
// - bounded lazy DisplayPyramid cache (<= 256 MiB) for zero-alloc viewport/wipe rendering,
// - atomic RGB TIFF output export.
class NativeSession {
public:
    static constexpr size_t kDefaultMaxPyramidCacheBytes = 256ULL * 1024ULL * 1024ULL;

    NativeSession() noexcept = default;
    explicit NativeSession(size_t max_pyramid_cache_bytes) noexcept;
    ~NativeSession() noexcept;

    NativeSession(const NativeSession&) = delete;
    NativeSession& operator=(const NativeSession&) = delete;
    NativeSession(NativeSession&&) = delete;
    NativeSession& operator=(NativeSession&&) = delete;

    // Validates and loads TIFF stack paths (expanding directories in natural order).
    // Cancels and joins any in-flight render before replacing stack state and clearing
    // stale outputs / pyramids. Empty input clears the session cleanly.
    void set_stack_paths(const std::vector<std::string>& raw_paths);

    // Loads one frame per (path, physical TIFF page index) entry. Paths must be
    // regular TIFF files (no directory expansion); pages[i] selects the 0-based
    // IFD chain page for frame i. Empty input clears the stack.
    void set_stack_pages(
        const std::vector<std::string>& paths,
        const std::vector<int32_t>& pages);

    // Installs pre-decoded packed RGB frames held in memory (native-endian
    // uint8/uint16 chunky RGB). `source_paths` are optional original source
    // labels (empty, or one non-empty entry per frame). All frames must share
    // width/height/bits; empty frames clear the stack like set_stack_paths({}).
    // Cancels/joins any in-flight render and resets stale outputs/pyramids.
    void set_stack_rgb_frames(
        const std::vector<std::shared_ptr<const std::vector<uint8_t>>>& frames,
        uint32_t width,
        uint32_t height,
        uint16_t bits_per_sample,
        const std::vector<std::string>& source_paths = {});

    size_t frame_count() const noexcept;
    openfocus::native_cli::TiffImageInfo frame_info(size_t index) const;

    // Launches async render on background worker thread.
    // Throws std::invalid_argument if a non-cancelled render is already running,
    // options are invalid, or loaded frame count is outside 2..65536.
    void start_render_async(const FuseOptions& opts);

    // Non-blocking snapshot of current render state, progress, stage, error, and elapsed_ms.
    RenderSnapshot get_render_state() const;

    // Cooperative lock-free cancellation request; safe to call from any thread at any time.
    void cancel_render() noexcept;

    // Waits for any active render to finish and deterministically joins the worker thread.
    // timeout_ms < 0 waits indefinitely; 0 checks without blocking; > 0 waits up to timeout_ms.
    RenderSnapshot wait_render(int32_t timeout_ms = -1);

    // Renders completed output viewport into caller-owned BGRA32 buffer (zero allocs once cached).
    void render_output_viewport_bgra(
        uint8_t* out_bgra,
        int32_t vw,
        int32_t vh,
        int64_t out_stride_bytes,
        const openfocus::canvas::ViewportSpec& vp,
        int32_t num_threads = 0
    );

    // Renders one loaded source frame into caller-owned BGRA32 buffer; usable before
    // any render completes and reuses the bounded DisplayPyramid cache.
    void render_source_viewport_bgra(
        size_t frame_index,
        uint8_t* out_bgra,
        int32_t vw,
        int32_t vh,
        int64_t out_stride_bytes,
        const openfocus::canvas::ViewportSpec& vp,
        int32_t num_threads = 0
    );

    // Renders single-pass wipe comparison of reference source frame `frame_index`
    // (side A: left/top) against completed output (side B: right/bottom).
    void render_wipe_viewport_bgra(
        size_t frame_index,
        uint8_t* out_bgra,
        int32_t vw,
        int32_t vh,
        int64_t out_stride_bytes,
        const openfocus::canvas::ViewportSpec& vp,
        const openfocus::canvas::WipeSpec& wipe,
        int32_t num_threads = 0
    );

    // Atomically exports the completed output image as an uncompressed chunky RGB TIFF.
    void export_output_tiff(const std::string& output_path) const;
    void export_output_png(const std::string& output_path) const;

    // Microscopy calibration (um/px) attached to subsequent TIFF exports.
    // 0 (default) disables calibration tags; positive values must be within
    // 1e-4..1e3 um/px. Does not change pixels or PNG/non-TIFF exports.
    void set_output_calibration_um(double um_per_px);
    double output_calibration_um() const;

    // Atomically exports a sub-rectangle of the completed output, preserving bit depth.
    void export_output_region_tiff(
        const std::string& output_path, int32_t x, int32_t y, int32_t width, int32_t height) const;
    void export_output_region_png(
        const std::string& output_path, int32_t x, int32_t y, int32_t width, int32_t height) const;

    // Depth map capture is disabled by default and applies to subsequent renders.
    // Only OpenFocus B produces depth; disabling capture releases any retained depth.
    void set_depth_capture(bool enabled);
    bool depth_capture() const;

    // Returns availability and dimensions of the completed OpenFocus B depth map.
    DepthInfo depth_info() const;

    // Copies row-major normalized focus positions in [0, 1] as float32 (width * height values).
    void copy_depth_normalized(float* out_values, int64_t count) const;

    // Renders the full-resolution turbo-colorized depth map into caller-owned BGRA32.
    // out_stride_bytes == 0 uses tightly packed (width * 4).
    void render_depth_bgra(
        uint8_t* out_bgra, int64_t out_stride_bytes, int32_t num_threads = 0) const;

    // Atomically exports the full-resolution turbo-colorized depth map as 8-bit RGB PNG.
    void export_depth_png(const std::string& output_path) const;

    // Global retouch tone settings for the completed output. The original fused
    // output is retained; applying tones rebuilds the presentable output/pyramid,
    // and resetting to identity restores the original output exactly. Settings
    // persist across subsequent renders and are identity by default.
    void set_tone_settings(const ToneSettings& settings);
    ToneSettings tone_settings() const;

    // Atomically saves the loaded stack paths and current render options to a project file.
    void save_project(const std::string& output_path) const;

    // Loads stack paths and render options from a project file, replacing session state.
    void load_project(const std::string& input_path);

    // Returns the current render options (defaults before first render; restored by load_project).
    FuseOptions project_options() const;

    // Diagnostic helper returning current persistent DisplayPyramid cache memory in bytes.
    size_t pyramid_cache_bytes() const noexcept;

private:
    using Clock = std::chrono::steady_clock;

    void install_stack(
        std::vector<std::string> paths,
        std::vector<openfocus::native_cli::TiffImageInfo> infos,
        std::vector<openfocus::TiffFrameSpec> specs,
        uint32_t width,
        uint32_t height,
        uint16_t bits_per_sample);

    struct RefPyramidEntry {
        size_t frame_index = 0;
        std::shared_ptr<const openfocus::canvas::DisplayPyramid> pyramid;
        size_t bytes = 0;
    };

    struct DepthMap {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t frame_count = 0;
        uint16_t scale = 0;
        std::vector<uint16_t> codes;
    };

    std::shared_ptr<const DepthMap> require_depth_map() const;

    void run_render_worker(
        std::vector<openfocus::TiffFrameSpec> specs,
        uint32_t width,
        uint32_t height,
        uint16_t bps,
        FuseOptions opts,
        bool capture_depth
    ) noexcept;

    void export_output_region(
        const std::string& output_path, int32_t x, int32_t y, int32_t width, int32_t height,
        bool as_png) const;
    std::shared_ptr<const OutputBuffer> present_toned_output_locked(
        std::shared_ptr<const OutputBuffer> original) const;
    void clear_pyramids_locked(uint64_t new_generation) noexcept;
    void evict_ref_pyramids_to_budget_locked(size_t reserve_bytes) noexcept;

    std::shared_ptr<const openfocus::canvas::DisplayPyramid> get_or_build_output_pyramid(
        int32_t num_threads);
    std::shared_ptr<const openfocus::canvas::DisplayPyramid> get_or_build_ref_pyramid(
        size_t frame_index, int32_t num_threads);

    RenderSnapshot snapshot_locked() const;
    void join_finished_worker_locked() noexcept;

    size_t max_pyramid_cache_bytes_ = kDefaultMaxPyramidCacheBytes;

    // Strict lock ordering: thread_mutex_ -> mutex_ -> pyramid_mutex_.
    mutable std::mutex thread_mutex_;
    std::thread worker_thread_;

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::atomic<bool> cancel_requested_{false};
    bool render_active_ = false;

    std::vector<std::string> stack_paths_;
    std::vector<openfocus::native_cli::TiffImageInfo> stack_infos_;
    std::vector<openfocus::TiffFrameSpec> stack_specs_;
    uint32_t stack_width_ = 0;
    uint32_t stack_height_ = 0;
    uint16_t stack_bps_ = 0;
    FuseOptions project_options_{};

    RenderState state_ = RenderState::Idle;
    int32_t current_frame_ = 0;
    int32_t total_frames_ = 0;
    std::string stage_;
    std::string last_error_;
    Clock::time_point render_start_{};
    double final_elapsed_ms_ = 0.0;

    uint64_t output_generation_ = 0;
    std::shared_ptr<const OutputBuffer> output_buffer_;
    std::shared_ptr<const OutputBuffer> original_output_;
    ToneSettings tone_settings_{};
    double output_calibration_um_per_pixel_ = 0.0;
    std::shared_ptr<const DepthMap> depth_map_;
    bool depth_capture_ = false;

    mutable std::mutex pyramid_mutex_;
    uint64_t pyramid_generation_ = 0;
    std::shared_ptr<const openfocus::canvas::DisplayPyramid> output_pyramid_;
    size_t output_pyramid_bytes_ = 0;
    std::list<RefPyramidEntry> ref_lru_;
    std::unordered_map<size_t, std::list<RefPyramidEntry>::iterator> ref_index_;
    size_t ref_cache_bytes_ = 0;
};

}  // namespace session
}  // namespace openfocus
