#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace openfocus {
namespace canvas {

// Lightweight contiguous byte buffer with uninitialized resize so multi-threaded
// pyramid builders avoid redundant single-threaded zero-fill before writing.
class ByteBuffer {
public:
    ByteBuffer() = default;
    ByteBuffer(const ByteBuffer& other) : size_(other.size_) {
        if (size_ > 0) {
            data_ = std::make_unique<uint8_t[]>(size_);
            std::memcpy(data_.get(), other.data_.get(), size_);
        }
    }
    ByteBuffer& operator=(const ByteBuffer& other) {
        if (this != &other) {
            size_ = other.size_;
            if (size_ > 0) {
                data_ = std::make_unique<uint8_t[]>(size_);
                std::memcpy(data_.get(), other.data_.get(), size_);
            } else {
                data_.reset();
            }
        }
        return *this;
    }
    ByteBuffer(ByteBuffer&&) noexcept = default;
    ByteBuffer& operator=(ByteBuffer&&) noexcept = default;

    void allocate(size_t nbytes) {
        if (nbytes != size_) {
            data_ = nbytes > 0 ? std::make_unique<uint8_t[]>(nbytes) : nullptr;
            size_ = nbytes;
        }
    }

    uint8_t* data() noexcept { return data_.get(); }
    const uint8_t* data() const noexcept { return data_.get(); }
    size_t size() const noexcept { return size_; }

private:
    std::unique_ptr<uint8_t[]> data_;
    size_t size_ = 0;
};

// Input source pixel format for DisplayPyramid construction and dirty-rect updates.
enum class PixelFormat : uint8_t {
    RGB = 0,
    BGR = 1,
    RGBA = 2,
    BGRA = 3,
    GRAY = 4,
};

// Viewport sampling interpolation mode.
// Auto selects Nearest when zoom >= 2.0 (crisp pixel inspection) and Bilinear otherwise.
enum class InterpMode : uint8_t {
    Auto = 0,
    Nearest = 1,
    Bilinear = 2,
};

enum class WipeOrientation : uint8_t {
    Vertical = 0,
    Horizontal = 1,
};

enum class WipePeekSide : uint8_t {
    None = 0,
    ShowA = 1,
    ShowB = 2,
};

enum class MaskKind : uint8_t {
    None = 0,
    Float32 = 1,
    UInt8 = 2,
    Bool8 = 3,
};

struct DirtyRect {
    int32_t x0 = 0;
    int32_t y0 = 0;
    int32_t x1 = 0;
    int32_t y1 = 0;

    bool empty() const noexcept { return x0 >= x1 || y0 >= y1; }
    int32_t width() const noexcept { return empty() ? 0 : (x1 - x0); }
    int32_t height() const noexcept { return empty() ? 0 : (y1 - y0); }
};

struct BgraColor {
    uint8_t b = 30;
    uint8_t g = 30;
    uint8_t r = 30;
    uint8_t a = 255;

    uint32_t pack() const noexcept {
        return static_cast<uint32_t>(b) |
               (static_cast<uint32_t>(g) << 8) |
               (static_cast<uint32_t>(r) << 16) |
               (static_cast<uint32_t>(a) << 24);
    }
};

struct ViewportSpec {
    double src_x = 0.0;
    double src_y = 0.0;
    double zoom = 1.0;
    InterpMode interp = InterpMode::Auto;
    BgraColor bg_color{};
};

struct WipeSpec {
    double split_pos = 0.5;
    WipeOrientation orientation = WipeOrientation::Vertical;
    WipePeekSide peek = WipePeekSide::None;
    int32_t divider_thickness = 0;
    BgraColor divider_color{255, 255, 255, 255};
};

struct PyramidLevel {
    int32_t width = 0;
    int32_t height = 0;
    // Tightly packed BGRA32 (4 bytes/pixel: B, G, R, A).
    ByteBuffer bgra;
};

// In-memory mipmap pyramid of contiguous BGRA32 display levels.
// Built from uint8 or uint16 RGB/BGR/RGBA/BGRA/GRAY images with 2x2 area
// downsampling until min(width, height) <= min_dim (default 256 px).
class DisplayPyramid {
public:
    DisplayPyramid() = default;

    static DisplayPyramid build_u8(
        const uint8_t* src,
        int32_t width,
        int32_t height,
        int64_t row_stride_bytes,
        PixelFormat format,
        int32_t min_dim = 256,
        int num_threads = 0
    );

    static DisplayPyramid build_u16(
        const uint16_t* src,
        int32_t width,
        int32_t height,
        int64_t row_stride_elems,
        PixelFormat format,
        int32_t min_dim = 256,
        int num_threads = 0
    );

    bool empty() const noexcept { return levels_.empty(); }
    int32_t width() const noexcept { return levels_.empty() ? 0 : levels_[0].width; }
    int32_t height() const noexcept { return levels_.empty() ? 0 : levels_[0].height; }
    int32_t num_levels() const noexcept { return static_cast<int32_t>(levels_.size()); }
    int32_t min_dim() const noexcept { return min_dim_; }

    size_t memory_bytes() const noexcept;

    const PyramidLevel& level(int32_t index) const;
    PyramidLevel& level_mut(int32_t index);

    // Selects the optimal mipmap level for the requested zoom factor (screen px / image px).
    int32_t select_level(double zoom) const noexcept;

private:
    std::vector<PyramidLevel> levels_;
    int32_t min_dim_ = 256;

    void allocate_levels(int32_t width, int32_t height, int32_t min_dim);
    void downsample_region(int32_t src_level, DirtyRect src_rect, int num_threads);

    friend DirtyRect update_dirty_rect_u8(
        DisplayPyramid& pyr,
        const uint8_t* src,
        int32_t width,
        int32_t height,
        int64_t row_stride_bytes,
        PixelFormat format,
        DirtyRect rect,
        int num_threads
    );

    friend DirtyRect update_dirty_rect_u16(
        DisplayPyramid& pyr,
        const uint16_t* src,
        int32_t width,
        int32_t height,
        int64_t row_stride_elems,
        PixelFormat format,
        DirtyRect rect,
        int num_threads
    );
};

// Returns the expected channel count for a PixelFormat.
int32_t pixel_format_channels(PixelFormat format) noexcept;

// Renders only the visible viewport pixels from `pyr` into caller-provided `out_bgra`
// (zero heap allocations per frame, multi-threaded row bands).
// `out_stride_bytes == 0` uses tightly packed `vw * 4`.
void render_viewport_bgra(
    const DisplayPyramid& pyr,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const ViewportSpec& vp,
    int num_threads = 0
);

// Single-pass wipe comparison renderer: composites `pyr_a` and `pyr_b` across a
// vertical or horizontal split line directly into `out_bgra` with zero intermediate
// full-frame buffers.
void render_wipe_viewport_bgra(
    const DisplayPyramid& pyr_a,
    const DisplayPyramid& pyr_b,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const ViewportSpec& vp,
    const WipeSpec& wipe,
    int num_threads = 0
);

// Incremental dirty-rect update of a DisplayPyramid from a full-resolution uint8 source.
// Updates ONLY the affected pixels at level 0 and propagates upward through all mipmap
// levels in O(dirty_area) time, matching a full pyramid rebuild bit-for-bit.
DirtyRect update_dirty_rect_u8(
    DisplayPyramid& pyr,
    const uint8_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_bytes,
    PixelFormat format,
    DirtyRect rect,
    int num_threads = 0
);

// Incremental dirty-rect update of a DisplayPyramid from a full-resolution uint16 source.
DirtyRect update_dirty_rect_u16(
    DisplayPyramid& pyr,
    const uint16_t* src,
    int32_t width,
    int32_t height,
    int64_t row_stride_elems,
    PixelFormat format,
    DirtyRect rect,
    int num_threads = 0
);

// Circular soft/hard brush dab compositing from `source` onto `canvas` in place (uint8).
// Returns the tight modified DirtyRect (x0, y0, x1, y1) ready for update_dirty_rect_u8().
DirtyRect composite_brush_dab_u8(
    uint8_t* canvas,
    const uint8_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    double cx,
    double cy,
    double radius,
    double hardness = 0.5,
    double opacity = 1.0,
    const void* mask_data = nullptr,
    MaskKind mask_kind = MaskKind::None,
    int64_t mask_row_stride_elems = 0,
    int32_t offset_x = 0,
    int32_t offset_y = 0,
    int num_threads = 0
);

// Circular soft/hard brush dab compositing from `source` onto `canvas` in place (uint16).
// Returns the tight modified DirtyRect (x0, y0, x1, y1) ready for update_dirty_rect_u16().
DirtyRect composite_brush_dab_u16(
    uint16_t* canvas,
    const uint16_t* source,
    int32_t width,
    int32_t height,
    int32_t channels,
    int64_t canvas_row_stride_elems,
    int64_t source_row_stride_elems,
    double cx,
    double cy,
    double radius,
    double hardness = 0.5,
    double opacity = 1.0,
    const void* mask_data = nullptr,
    MaskKind mask_kind = MaskKind::None,
    int64_t mask_row_stride_elems = 0,
    int32_t offset_x = 0,
    int32_t offset_y = 0,
    int num_threads = 0
);

}  // namespace canvas
}  // namespace openfocus
