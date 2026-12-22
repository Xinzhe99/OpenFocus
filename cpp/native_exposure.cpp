#include "native_exposure.hpp"

#include "openfocus_ab.hpp"
#include "openfocus_pipeline.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace openfocus {
namespace native_exposure {
namespace {

constexpr double kMinMeanFloor = 1e-6;
constexpr double kUnitSnapTol = 1e-6;

ArrayView make_rgb_view(
    const uint8_t* raw,
    int64_t height,
    int64_t width,
    int itemsize
) noexcept {
    ArrayView v{};
    v.data = const_cast<uint8_t*>(raw);
    v.shape[0] = height;
    v.shape[1] = width;
    v.shape[2] = 3;
    v.stride[0] = width * 3;
    v.stride[1] = 3;
    v.stride[2] = 1;
    v.ndim = 3;
    v.itemsize = itemsize;
    v.is_signed = false;
    v.is_float = false;
    return v;
}

std::array<double, 3> compute_rgb_channel_means_u8(
    const uint8_t* raw,
    int64_t height,
    int64_t width,
    int n_threads
) {
    const int64_t pixels = height * width;
    if (pixels <= 0) {
        return {0.0, 0.0, 0.0};
    }
    constexpr int64_t kBand = 128;
    const int threads = (pixels * 3 >= 262144) ? std::max(1, n_threads) : 1;
    const int64_t n_tasks = (height + kBand - 1) / kBand;
    std::vector<std::array<uint64_t, 3>> partials(
        static_cast<size_t>(n_tasks), std::array<uint64_t, 3>{0u, 0u, 0u});

    auto sum_band = [&](int64_t y0, int64_t y1) {
        uint64_t sr = 0u;
        uint64_t sg = 0u;
        uint64_t sb = 0u;
        for (int64_t y = y0; y < y1; ++y) {
            const uint8_t* row = raw + static_cast<size_t>(y * width) * 3u;
            for (int64_t x = 0; x < width; ++x) {
                sr += row[x * 3 + 0];
                sg += row[x * 3 + 1];
                sb += row[x * 3 + 2];
            }
        }
        partials[static_cast<size_t>(y0 / kBand)] = {sr, sg, sb};
    };

    if (threads == 1 || n_tasks <= 1) {
        for (int64_t y0 = 0; y0 < height; y0 += kBand) {
            sum_band(y0, std::min(y0 + kBand, height));
        }
    } else {
        openfocus::parallel_bands(height, kBand, threads, sum_band);
    }

    uint64_t total_r = 0u;
    uint64_t total_g = 0u;
    uint64_t total_b = 0u;
    for (const auto& part : partials) {
        total_r += part[0];
        total_g += part[1];
        total_b += part[2];
    }
    const double inv_px = 1.0 / static_cast<double>(pixels);
    return {
        static_cast<double>(total_r) * inv_px,
        static_cast<double>(total_g) * inv_px,
        static_cast<double>(total_b) * inv_px,
    };
}

std::array<double, 3> compute_rgb_channel_means_u16(
    const uint8_t* raw,
    int64_t height,
    int64_t width,
    int n_threads
) {
    const int64_t pixels = height * width;
    if (pixels <= 0) {
        return {0.0, 0.0, 0.0};
    }
    constexpr int64_t kBand = 128;
    const int threads = (pixels * 3 >= 262144) ? std::max(1, n_threads) : 1;
    const int64_t n_tasks = (height + kBand - 1) / kBand;
    std::vector<std::array<double, 3>> partials(
        static_cast<size_t>(n_tasks), std::array<double, 3>{0.0, 0.0, 0.0});
    const uint16_t* raw16 = reinterpret_cast<const uint16_t*>(raw);

    auto sum_band = [&](int64_t y0, int64_t y1) {
        ArrayView strip{};
        strip.data = const_cast<uint16_t*>(raw16 + static_cast<size_t>(y0 * width) * 3u);
        strip.shape[0] = y1 - y0;
        strip.shape[1] = width;
        strip.shape[2] = 3;
        strip.stride[0] = width * 3;
        strip.stride[1] = 3;
        strip.stride[2] = 1;
        strip.ndim = 3;
        strip.itemsize = 2;
        strip.is_signed = false;
        strip.is_float = false;
        double sums[3] = {0.0, 0.0, 0.0};
        openfocus::of_exposure_u16_rgb_sums_cpp(strip, sums);
        partials[static_cast<size_t>(y0 / kBand)] = {sums[0], sums[1], sums[2]};
    };

    if (threads == 1 || n_tasks <= 1) {
        for (int64_t y0 = 0; y0 < height; y0 += kBand) {
            sum_band(y0, std::min(y0 + kBand, height));
        }
    } else {
        openfocus::parallel_bands(height, kBand, threads, sum_band);
    }

    double total[3] = {0.0, 0.0, 0.0};
    for (const auto& part : partials) {
        total[0] += part[0];
        total[1] += part[1];
        total[2] += part[2];
    }
    const double inv_px = 1.0 / static_cast<double>(pixels);
    return {total[0] * inv_px, total[1] * inv_px, total[2] * inv_px};
}

float safe_gain_ratio(double value, double goal) noexcept {
    if (!std::isfinite(value) || !std::isfinite(goal)
            || goal <= kMinMeanFloor || value <= kMinMeanFloor) {
        return 1.0f;
    }
    const double g = goal / value;
    if (!std::isfinite(g) || g <= 0.0) {
        return 1.0f;
    }
    if (std::abs(g - 1.0) <= kUnitSnapTol) {
        return 1.0f;
    }
    return static_cast<float>(g);
}

}  // namespace

std::array<double, 3> compute_frame_rgb_means(
    const uint8_t* raw,
    int itemsize,
    int64_t height,
    int64_t width,
    bool match_rgb,
    int n_threads
) {
    if (raw == nullptr) {
        throw std::invalid_argument("compute_frame_rgb_means: raw buffer must not be null");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("compute_frame_rgb_means: itemsize must be 1 or 2");
    }
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("compute_frame_rgb_means: invalid image dimensions");
    }

    const int threads = std::max(1, n_threads);
    if (!match_rgb) {
        const ArrayView view = make_rgb_view(raw, height, width, itemsize);
        const double mean = openfocus::of_exposure_mean_cpp(
            view, /*normalize_uint16=*/(itemsize == 2), threads);
        return {mean, mean, mean};
    }

    if (itemsize == 1) {
        return compute_rgb_channel_means_u8(raw, height, width, threads);
    }
    return compute_rgb_channel_means_u16(raw, height, width, threads);
}

NativeExposureResult compute_gains_from_means(
    const std::vector<std::array<double, 3>>& frame_means,
    size_t ref_frame,
    bool match_rgb
) {
    const size_t count = frame_means.size();
    NativeExposureResult result{};
    result.gains.assign(count * 3u, 1.0f);
    result.ref_frame = (count > 0u) ? std::min(ref_frame, count - 1u) : 0u;
    result.match_rgb = match_rgb;
    if (count < 2u) {
        return result;
    }

    const std::array<double, 3> target = frame_means[result.ref_frame];
    const double target_scalar = (target[0] + target[1] + target[2]) / 3.0;
    for (size_t i = 0u; i < count; ++i) {
        if (i == result.ref_frame) {
            result.gains[i * 3u + 0u] = 1.0f;
            result.gains[i * 3u + 1u] = 1.0f;
            result.gains[i * 3u + 2u] = 1.0f;
            continue;
        }
        if (match_rgb) {
            for (int c = 0; c < 3; ++c) {
                result.gains[i * 3u + static_cast<size_t>(c)] =
                    safe_gain_ratio(frame_means[i][static_cast<size_t>(c)],
                                    target[static_cast<size_t>(c)]);
            }
        } else {
            const double frame_scalar =
                (frame_means[i][0] + frame_means[i][1] + frame_means[i][2]) / 3.0;
            const float g = safe_gain_ratio(frame_scalar, target_scalar);
            result.gains[i * 3u + 0u] = g;
            result.gains[i * 3u + 1u] = g;
            result.gains[i * 3u + 2u] = g;
        }
    }
    return result;
}

NativeExposureResult estimate_tiff_stack_exposure(
    const std::vector<TiffFrameSpec>& specs,
    int itemsize,
    int64_t height,
    int64_t width,
    bool match_rgb,
    int n_threads,
    const std::function<bool()>& is_cancelled,
    const std::function<void(int, int)>& on_progress
) {
    const size_t count = specs.size();
    const size_t ref_idx = count / 2u;
    NativeExposureResult result{};
    result.gains.assign(count * 3u, 1.0f);
    result.ref_frame = ref_idx;
    result.match_rgb = match_rgb;

    if (count < 2u || height <= 0 || width <= 0) {
        return result;
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("estimate_tiff_stack_exposure: itemsize must be 1 or 2");
    }

    auto cancelled_now = [&]() -> bool {
        return is_cancelled && is_cancelled();
    };
    if (cancelled_now()) {
        result.cancelled = true;
        return result;
    }

    const uint64_t pixels64 = static_cast<uint64_t>(height) * static_cast<uint64_t>(width);
    const uint64_t frame_bytes64 = pixels64 * 3u * static_cast<uint64_t>(itemsize);
    if (pixels64 == 0u || frame_bytes64 > std::numeric_limits<size_t>::max()) {
        throw std::bad_alloc();
    }

    const int threads = std::max(1, n_threads);
    const size_t frame_bytes = static_cast<size_t>(frame_bytes64);
    std::vector<uint8_t> raw_buf(frame_bytes);
    std::vector<std::array<double, 3>> means(count, std::array<double, 3>{0.0, 0.0, 0.0});

    for (size_t i = 0u; i < count; ++i) {
        if (cancelled_now()) {
            result.cancelled = true;
            return result;
        }
        openfocus::read_rgb_tiff_into(
            specs[i], raw_buf.data(), frame_bytes, itemsize, height, width, threads, true);
        if (cancelled_now()) {
            result.cancelled = true;
            return result;
        }
        means[i] = compute_frame_rgb_means(
            raw_buf.data(), itemsize, height, width, match_rgb, threads);
        if (on_progress) {
            on_progress(static_cast<int>(i + 1u), static_cast<int>(count));
        }
        if (cancelled_now()) {
            result.cancelled = true;
            return result;
        }
    }

    return compute_gains_from_means(means, ref_idx, match_rgb);
}

}  // namespace native_exposure
}  // namespace openfocus
