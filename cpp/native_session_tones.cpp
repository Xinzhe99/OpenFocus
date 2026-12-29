#include "native_session.hpp"

#include "compositing_kernels.hpp"
#include "retouch_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace openfocus {
namespace session {

bool tone_settings_identity(const ToneSettings& settings) noexcept {
    return settings.exposure == 0.0f && settings.contrast == 0.0f
        && settings.highlights == 0.0f && settings.shadows == 0.0f
        && settings.saturation == 0.0f && settings.temperature == 0.0f
        && settings.sharpen == 0.0f;
}

void validate_tone_settings(const ToneSettings& settings) {
    const float values[] = {
        settings.exposure,
        settings.contrast,
        settings.highlights,
        settings.shadows,
        settings.saturation,
        settings.temperature,
        settings.sharpen,
    };
    for (const float value : values) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("tone settings must be finite");
        }
    }
    const float unitValues[] = {
        settings.highlights,
        settings.shadows,
        settings.saturation,
        settings.temperature,
    };
    for (const float value : unitValues) {
        if (value < -1.0f || value > 1.0f) {
            throw std::invalid_argument("tone highlights, shadows, saturation, and temperature must be between -1 and 1");
        }
    }
    if (std::fabs(settings.exposure) > 8.0f || std::fabs(settings.contrast) > 8.0f) {
        throw std::invalid_argument("tone exposure and contrast must be between -8 and 8");
    }
    if (settings.sharpen < 0.0f || settings.sharpen > 200.0f) {
        throw std::invalid_argument("tone sharpen must be between 0 and 200");
    }
}

std::shared_ptr<const OutputBuffer> NativeSession::present_toned_output_locked(
    std::shared_ptr<const OutputBuffer> original) const {
    if (!original || !original->data || tone_settings_identity(tone_settings_)) {
        return original;
    }
    const ToneSettings& tones = tone_settings_;
    const bool has_tone = tones.exposure != 0.0f || tones.contrast != 0.0f
        || tones.highlights != 0.0f || tones.shadows != 0.0f
        || tones.saturation != 0.0f || tones.temperature != 0.0f;
    const bool has_sharpen = tones.sharpen != 0.0f;
    if (!has_tone && !has_sharpen) {
        return original;
    }
    if (original->width == 0u || original->height == 0u) {
        return original;
    }
    if (original->bits_per_sample != 8u && original->bits_per_sample != 16u) {
        throw std::logic_error("tone adjustment requires 8-bit or 16-bit output");
    }
    if (original->width > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())
            || original->height > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        throw std::logic_error("tone adjustment dimensions exceed int32 range");
    }

    const size_t itemsize = original->bits_per_sample == 16u ? 2u : 1u;
    const size_t row_bytes = static_cast<size_t>(original->width) * 3u * itemsize;
    const size_t stride = original->row_stride_bytes != 0u
        ? original->row_stride_bytes : row_bytes;
    if (stride != row_bytes) {
        throw std::logic_error("tone adjustment requires tightly packed output rows");
    }
    const uint64_t total64 = static_cast<uint64_t>(row_bytes) * original->height;
    if (total64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::bad_alloc();
    }
    const size_t total = static_cast<size_t>(total64);

    auto dst = std::make_shared<OutputBuffer>();
    dst->width = original->width;
    dst->height = original->height;
    dst->bits_per_sample = original->bits_per_sample;
    dst->row_stride_bytes = row_bytes;
    dst->minv = original->minv;
    dst->gains = original->gains;
    dst->any_non_identity_warp = original->any_non_identity_warp;
    dst->any_non_unit_gain = original->any_non_unit_gain;
    dst->data = std::make_unique<uint8_t[]>(total);

    const int32_t height = static_cast<int32_t>(original->height);
    const int32_t width = static_cast<int32_t>(original->width);
    const int32_t elem_kind = original->bits_per_sample == 16u
        ? static_cast<int32_t>(openfocus::RetouchElemKind::RETOUCH_U16)
        : static_cast<int32_t>(openfocus::RetouchElemKind::RETOUCH_U8);
    const float maximum = original->bits_per_sample == 16u ? 65535.0f : 255.0f;
    const int64_t stride_elems = static_cast<int64_t>(row_bytes / itemsize);

    auto apply_tone = [&](const void* src, void* out) -> int32_t {
        return openfocus::of_retouch_adjust_tones(
            src, stride_elems, out, stride_elems, height, width, 3, elem_kind,
            maximum, tones.exposure, tones.contrast, tones.highlights, tones.shadows,
            tones.saturation, tones.temperature, 0);
    };
    auto apply_sharpen = [&](const void* src, void* out) -> int32_t {
        return openfocus::of_unsharp_mask_sigma1(
            src, out, height, width, 3, elem_kind, tones.sharpen / 200.0f, 0);
    };

    int32_t rc = 0;
    if (has_tone && has_sharpen) {
        std::vector<uint8_t> intermediate(total);
        rc = apply_tone(original->data.get(), intermediate.data());
        if (rc == 0) {
            rc = apply_sharpen(intermediate.data(), dst->data.get());
        }
    } else if (has_tone) {
        rc = apply_tone(original->data.get(), dst->data.get());
    } else {
        rc = apply_sharpen(original->data.get(), dst->data.get());
    }
    if (rc != 0) {
        throw std::runtime_error("tone adjustment kernel failed");
    }
    return dst;
}

void NativeSession::set_tone_settings(const ToneSettings& settings) {
    validate_tone_settings(settings);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto prev = tone_settings_;
    tone_settings_ = settings;
    if (!original_output_ || !original_output_->data) {
        return;
    }
    try {
        output_buffer_ = present_toned_output_locked(original_output_);
    } catch (...) {
        tone_settings_ = prev;
        throw;
    }
    ++output_generation_;
    const uint64_t gen = output_generation_;
    std::lock_guard<std::mutex> plock(pyramid_mutex_);
    clear_pyramids_locked(gen);
}

ToneSettings NativeSession::tone_settings() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tone_settings_;
}

}  // namespace session
}  // namespace openfocus
