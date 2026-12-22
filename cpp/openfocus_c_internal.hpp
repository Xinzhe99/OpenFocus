#pragma once

#include "openfocus_ab.hpp"

#include <algorithm>
#include <cstdint>

namespace openfocus {
namespace pyr_detail {

inline constexpr float kD0 = 0.125f;
inline constexpr float kD1 = 0.375f;
inline constexpr float kE0 = 0.019027505f;
inline constexpr float kE1 = 0.318410337f;
inline constexpr float kE2 = 0.559359729f;
inline constexpr float kE3 = 0.103202470f;
inline constexpr float kPointOne = 0.1f;
inline constexpr float kWScale = 21845.0f;
inline constexpr float kF65535 = 65535.0f;
inline constexpr float kInv257 = static_cast<float>(1.0 / 257.0);
inline constexpr float kInv65535 = static_cast<float>(1.0 / 65535.0);
inline constexpr float kSoftEps = 1e-4f;

inline constexpr float kEvenWeights[5] = {kE0, kE1, kE2, kE3, 0.0f};
inline constexpr float kOddWeights[5] = {0.0f, kE3, kE2, kE1, kE0};

inline int64_t clamp_idx(int64_t v, int64_t hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

inline bool pyr_soft_tie(uint16_t score, uint16_t prev, int noise_floor) noexcept {
    if (noise_floor <= 0) {
        return false;
    }
    const uint32_t nf = static_cast<uint32_t>(noise_floor);
    const uint32_t s = static_cast<uint32_t>(score);
    const uint32_t p = static_cast<uint32_t>(prev);
    return p <= nf && s <= nf && s * 3u >= p * 2u && p * 3u >= s * 2u;
}

inline float read_raw_scaled(const ArrayView& v, int64_t y, int64_t x, int64_t c, float factor) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + (v.ndim == 3 ? c * v.stride[2] : 0);
    if (v.itemsize == 1) {
        return static_cast<float>(static_cast<const uint8_t*>(v.data)[off]) * factor;
    }
    if (v.itemsize == 2) {
        return static_cast<float>(static_cast<const uint16_t*>(v.data)[off]) * factor;
    }
    if (v.itemsize == 4) {
        if (v.is_float) {
            return static_cast<const float*>(v.data)[off] * factor;
        }
        if (v.is_signed) {
            return static_cast<float>(static_cast<const int32_t*>(v.data)[off]) * factor;
        }
        return static_cast<float>(static_cast<const uint32_t*>(v.data)[off]) * factor;
    }
    return static_cast<float>(static_cast<const double*>(v.data)[off]) * factor;
}

inline float read_f32(const ArrayView& v, int64_t y, int64_t x, int64_t c) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + c * v.stride[2];
    return static_cast<const float*>(v.data)[off];
}

inline void write_f32(const ArrayView& v, int64_t y, int64_t x, int64_t c, float val) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + c * v.stride[2];
    static_cast<float*>(v.data)[off] = val;
}

inline uint16_t encode_weight(float strength, int64_t channels, bool is_border) {
    if (is_border) {
        return 0;
    }
    if (channels == 1) {
        strength *= 3.0f;
    } else if (channels == 2) {
        strength *= 1.5f;
    }
    const float scaled = strength * kWScale;
    if (scaled >= 65535.0f) {
        return 65535;
    }
    if (scaled <= 0.0f) {
        return 0;
    }
    return static_cast<uint16_t>(static_cast<int32_t>(scaled));
}

inline constexpr int64_t kRingDownBand = 32;
inline constexpr int64_t kRingUpBand = 64;

inline int pyr_threads(int64_t pixels, int num_threads) {
    if (num_threads <= 1 || pixels < 196608) {
        return 1;
    }
    const int64_t wanted = pixels / 131072;
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(num_threads, wanted)));
}

inline int64_t down_ring_band(int64_t , int ) {
    return kRingDownBand;
}

inline int64_t up_ring_band(int64_t , int ) {
    return kRingUpBand;
}

inline int iir_axis_threads(int64_t pixels, int axis, int num_threads) {
    if (num_threads <= 1) {
        return 1;
    }
    int64_t wanted = 1;
    if (axis != 0) {
        wanted = pixels / (128 * 1024);
    } else if (pixels >= 256 * 1024) {
        wanted = pixels / (128 * 1024);
    }
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(num_threads, wanted)));
}

struct RowRingCache {
    float* base = nullptr;
    int64_t row_stride = 0;
    int slots = 0;
    int64_t cached_y[5] = {-1, -1, -1, -1, -1};

    void init(float* buf, int64_t stride, int n_slots) {
        base = buf;
        row_stride = stride;
        slots = n_slots;
        for (int i = 0; i < 5; ++i) {
            cached_y[i] = -1;
        }
    }

    template <typename ComputeFn>
    float* get(int64_t sy, ComputeFn&& compute_row) {
        const int slot = static_cast<int>(sy % slots);
        float* ptr = base + static_cast<int64_t>(slot) * row_stride;
        if (cached_y[slot] != sy) {
            compute_row(sy, ptr);
            cached_y[slot] = sy;
        }
        return ptr;
    }
};

inline ArrayView make_one_row_f32_view(float* ptr, int64_t width, int64_t channels) {
    ArrayView v{};
    v.data = ptr;
    v.shape[0] = 1;
    v.shape[1] = width;
    v.shape[2] = channels;
    v.stride[0] = width * channels;
    v.stride[1] = channels;
    v.stride[2] = 1;
    v.ndim = 3;
    v.itemsize = sizeof(float);
    v.is_signed = true;
    v.is_float = true;
    return v;
}

void up_horizontal_impl(
    const ArrayView& coarse,
    const ArrayView& scratch,
    int64_t origin,
    int64_t rows
);

void parallel_down_ring_raw(
    const ArrayView& source,
    const ArrayView& output,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    float factor,
    int num_threads
);

void parallel_down_ring_f32(
    const ArrayView& source,
    const ArrayView& output,
    float* scratch_pool,
    int64_t scratch_stride_floats,
    int num_threads
);

}  // namespace pyr_detail
}  // namespace openfocus
