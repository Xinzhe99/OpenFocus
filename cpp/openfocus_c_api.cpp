#include "openfocus_c_api.h"
#include "openfocus_c_api_internal.hpp"

#include "async_pipeline.hpp"
#include "native_ecc_align.hpp"
#include "native_exposure.hpp"
#include "native_openfocus_align.hpp"
#include "native_tiff_io.hpp"
#include "openfocus_a_weber.hpp"
#include "openfocus_ab.hpp"
#include "openfocus_c.hpp"
#include "openfocus_pipeline.hpp"
#include "simd_dispatch.hpp"
#include "thread_scratch.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef OPENFOCUS_NATIVE_VERSION
#define OPENFOCUS_NATIVE_VERSION "0.0.0"
#endif

#define OF_STR_IMPL(x) #x
#define OF_STR(x) OF_STR_IMPL(x)
#define OF_C_API_VERSION_STRING \
    OF_STR(OF_C_API_VERSION_MAJOR) "." OF_STR(OF_C_API_VERSION_MINOR) "." OF_STR(OF_C_API_VERSION_PATCH)

struct of_cancel_token_t {
    std::atomic<bool> cancelled{false};
};

namespace openfocus {
namespace c_api_detail {

constexpr size_t kErrorBufferSize = 1024u;

struct ThreadErrorState {
    char message[kErrorBufferSize]{};
};

void clear_last_error() noexcept {
    try {
        openfocus::thread_scratch<ThreadErrorState>().message[0] = '\0';
    } catch (...) {
    }
}

void set_last_error(const char* text) noexcept {
    try {
        auto& state = openfocus::thread_scratch<ThreadErrorState>();
        if (text == nullptr) {
            state.message[0] = '\0';
            return;
        }
        const size_t len = std::strlen(text);
        const size_t copy_len = std::min(len, kErrorBufferSize - 1u);
        if (copy_len > 0u) {
            std::memcpy(state.message, text, copy_len);
        }
        state.message[copy_len] = '\0';
    } catch (...) {
    }
}

void set_last_error(const std::string& text) noexcept {
    set_last_error(text.c_str());
}

of_status_t translate_current_exception(bool runtime_is_io) noexcept {
    try {
        throw;
    } catch (const CancelledError& exc) {
        set_last_error(exc.what());
        return OF_STATUS_CANCELLED;
    } catch (const UnsupportedError& exc) {
        set_last_error(exc.what());
        return OF_STATUS_UNSUPPORTED;
    } catch (const IoError& exc) {
        set_last_error(exc.what());
        return OF_STATUS_IO_ERROR;
    } catch (const std::invalid_argument& exc) {
        set_last_error(exc.what());
        return OF_STATUS_INVALID_ARG;
    } catch (const std::bad_alloc&) {
        set_last_error("out of memory");
        return OF_STATUS_OUT_OF_MEMORY;
    } catch (const std::runtime_error& exc) {
        set_last_error(exc.what());
        return runtime_is_io ? OF_STATUS_IO_ERROR : OF_STATUS_INTERNAL;
    } catch (const std::exception& exc) {
        set_last_error(exc.what());
        return OF_STATUS_INTERNAL;
    } catch (...) {
        set_last_error("unexpected native failure");
        return OF_STATUS_INTERNAL;
    }
}

}  // namespace c_api_detail
}  // namespace openfocus

namespace {

using openfocus::c_api_detail::CancelledError;
using openfocus::c_api_detail::IoError;
using openfocus::c_api_detail::ThreadErrorState;
using openfocus::c_api_detail::UnsupportedError;
using openfocus::c_api_detail::clear_last_error;
using openfocus::c_api_detail::set_last_error;
using openfocus::c_api_detail::translate_current_exception;

bool token_is_cancelled(const of_cancel_token_t* token) noexcept {
    return token != nullptr && token->cancelled.load(std::memory_order_acquire);
}

void emit_progress(
    of_progress_fn progress,
    int current_frame,
    int total_frames,
    const char* stage,
    void* user_data
) {
    if (progress != nullptr) {
        progress(current_frame, total_frames, stage, user_data);
    }
}

int resolve_threads(int requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0u ? static_cast<int>(hw) : 4;
}

struct RingPlan {
    size_t num_slots = 2u;
    int producer_workers = 1;
    int warp_threads = 1;
    int fuse_threads = 1;
};

RingPlan choose_ring_concurrency(int n_threads, size_t num_frames, size_t frame_bytes) noexcept {
    const int threads = std::max(1, n_threads);
    const int frames = static_cast<int>(std::max<size_t>(1u, num_frames));
    RingPlan plan{};
    plan.num_slots = 2u;
    if (frame_bytes >= 32u * 1024u * 1024u || threads >= 4) {
        plan.producer_workers = 1;
        plan.warp_threads = std::max(1, threads / 2);
        plan.fuse_threads = std::max(1, threads - plan.warp_threads);
    } else {
        plan.producer_workers = std::min({4, std::max(1, threads / 2), frames});
        plan.warp_threads = 1;
        plan.fuse_threads = threads > 1 ? std::max(1, threads - plan.producer_workers) : 1;
    }
    return plan;
}

openfocus::ArrayView make_3d_view(
    void* data,
    int64_t h,
    int64_t w,
    int itemsize,
    bool is_signed,
    bool is_float
) noexcept {
    openfocus::ArrayView v{};
    v.data = data;
    v.shape[0] = h;
    v.shape[1] = w;
    v.shape[2] = 3;
    v.stride[0] = w * 3;
    v.stride[1] = 3;
    v.stride[2] = 1;
    v.ndim = 3;
    v.itemsize = itemsize;
    v.is_signed = is_signed;
    v.is_float = is_float;
    return v;
}

struct AxisPlan {
    std::vector<int32_t> indices;
    std::vector<float> weights;
    std::vector<int32_t> counts;
    int64_t taps = 0;
};

AxisPlan build_axis_plan(int64_t src_len, int64_t dst_len, bool linear) {
    const int64_t taps = linear ? 2 : 8;
    const size_t total = static_cast<size_t>(dst_len * taps);
    std::vector<int64_t> idx64(total, 0);
    std::vector<int64_t> cnt64(static_cast<size_t>(dst_len), 0);
    AxisPlan plan{};
    plan.taps = taps;
    plan.weights.assign(total, 0.0f);
    if (linear) {
        openfocus::of_fill_linear_axis_cpp(
            src_len, dst_len, idx64.data(), plan.weights.data(), cnt64.data());
    } else {
        openfocus::of_fill_half_axis_cpp(
            src_len, dst_len, idx64.data(), plan.weights.data(), cnt64.data());
    }
    plan.indices.resize(total);
    for (size_t i = 0; i < total; ++i) {
        plan.indices[i] = static_cast<int32_t>(idx64[i]);
    }
    plan.counts.resize(static_cast<size_t>(dst_len));
    for (int64_t i = 0; i < dst_len; ++i) {
        plan.counts[static_cast<size_t>(i)] = static_cast<int32_t>(cnt64[static_cast<size_t>(i)]);
    }
    return plan;
}

uint32_t depth_iir_weight(float radius) noexcept {
    const float r = std::max(radius, 1e-6f);
    const float half = r / 3.0f;
    const float exponent = 1.0f / (half + half);
    const float value = std::pow(0.045999825f, exponent) * 4096.0f;
    const int truncated = std::max(1, static_cast<int>(value)) & ~1;
    return static_cast<uint32_t>(std::max(truncated, 2));
}

int axis_iir_threads(int64_t pixels, int axis, int limit) noexcept {
    constexpr int64_t kRowPixelsPerThread = 128 * 1024;
    constexpr int64_t kColPixelsPerThread = 128 * 1024;
    constexpr int64_t kColSerialPixels = 256 * 1024;
    int64_t wanted = 1;
    if (axis != 0) {
        wanted = pixels / kRowPixelsPerThread;
    } else if (pixels < kColSerialPixels) {
        wanted = 1;
    } else {
        wanted = pixels / kColPixelsPerThread;
    }
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(limit, wanted)));
}

void fuse_openfocus_b_tiff_ring(
    const std::vector<openfocus::TiffFrameSpec>& specs,
    int itemsize,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    int radius,
    double user_smoothing,
    int feather,
    int n_threads,
    const of_cancel_token_t* cancel,
    of_progress_fn progress,
    void* user_data,
    uint8_t* out_bytes
) {
    const size_t count = specs.size();
    if (count < 2u || count > 65536u) {
        throw std::invalid_argument("OpenFocus B requires between 2 and 65536 frames");
    }
    if (token_is_cancelled(cancel)) {
        throw CancelledError();
    }

    bool any_non_identity_warp = false;
    if (minv != nullptr) {
        for (size_t i = 0u; i < count; ++i) {
            if (!openfocus::is_identity_warp(minv + i * 9u, height, width, height, width)) {
                any_non_identity_warp = true;
                break;
            }
        }
    }
    bool any_non_unit_gain = false;
    if (gains != nullptr) {
        for (size_t i = 0u; i < count; ++i) {
            if (!openfocus::is_unit_gain(gains + i * 3u)) {
                any_non_unit_gain = true;
                break;
            }
        }
    }
    const bool needs_slot_transform = any_non_identity_warp || any_non_unit_gain;

    const int64_t hh = std::max<int64_t>(1, height / 2);
    const int64_t hw = std::max<int64_t>(1, width / 2);
    const size_t half_elems = static_cast<size_t>(hh) * static_cast<size_t>(hw);
    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const int64_t src_scale = (itemsize == 1) ? 256 : 1;

    const AxisPlan v_half = build_axis_plan(height, hh, false);
    const AxisPlan h_half = build_axis_plan(width, hw, false);

    const int r_clamped = std::max(1, radius);
    const double param = static_cast<double>(r_clamped) * static_cast<double>(0.075f);
    const float fine_param = static_cast<float>(param * 0.5);
    const float coarse_param = static_cast<float>(param * 2.0);
    const float extent = static_cast<float>(std::max(hh, hw));

    auto radius_params = [](float ext, float p, int64_t& r_out, uint32_t& q_out, uint32_t& t_out) {
        const float rf = (ext * p) / 100.0f;
        if (rf == 0.0f) {
            r_out = 0;
            q_out = 0u;
            t_out = 0u;
            return;
        }
        q_out = depth_iir_weight(rf);
        t_out = (4096u - q_out) >> 1;
        r_out = static_cast<int64_t>(rf);
    };

    int64_t r_fine = 0;
    uint32_t q_fine = 0u;
    uint32_t t_fine = 0u;
    radius_params(extent, fine_param, r_fine, q_fine, t_fine);

    int64_t r_coarse = 0;
    uint32_t q_coarse = 0u;
    uint32_t t_coarse = 0u;
    radius_params(extent, coarse_param, r_coarse, q_coarse, t_coarse);

    const double depth_smoothing = user_smoothing * 0.24;
    const float eff_smoothing = static_cast<float>(depth_smoothing * (5.0 / 1.2));
    const float smooth_p = (eff_smoothing * 0.75f) * 0.03125f;
    const float scale = (extent * smooth_p) / 100.0f;
    const bool use_votes = (scale != 0.0f);

    const int64_t step = 65535 / static_cast<int64_t>(count - 1u);
    const int64_t reciprocal = ((int64_t{1} << 32) + static_cast<int64_t>(count) - 1)
        / static_cast<int64_t>(count);

    const RingPlan conf = choose_ring_concurrency(n_threads, count, frame_bytes);

    std::vector<uint16_t> best(half_elems, 0u);
    std::vector<uint16_t> depth(half_elems, 0u);
    std::vector<uint16_t> votes(use_votes ? half_elems : 0u, 0u);
    std::vector<uint16_t> detail_best(half_elems, 0u);
    std::vector<uint16_t> detail_second(half_elems, 0u);
    std::vector<uint16_t> detail_winner(half_elems, 0u);

    {
        std::vector<uint16_t> work_buf(half_elems, 0u);
        std::vector<uint16_t> half_buf(half_elems, 0u);
        std::vector<uint16_t> detail_buf(half_elems, 0u);
        openfocus::FrameRingBuffer ring(conf.num_slots, frame_bytes, count);
        std::unique_ptr<openfocus::WorkerScratchBuffers> scratch;
        if (any_non_identity_warp) {
            scratch = std::make_unique<openfocus::WorkerScratchBuffers>(
                static_cast<size_t>(std::max(1, conf.producer_workers)), frame_bytes);
        }

        const auto produce_depth = [&](size_t frame, uint8_t* slot, size_t bytes, int worker) {
            if (!needs_slot_transform) {
                openfocus::read_rgb_tiff_into(
                    specs[frame], slot, bytes, itemsize, height, width, conf.warp_threads, true);
            } else {
                uint8_t* worker_scratch = scratch ? scratch->data(static_cast<size_t>(worker)) : nullptr;
                openfocus::produce_tiff_frame_into_slot(
                    specs.data(), frame, slot, worker_scratch,
                    itemsize, height, width, height, width,
                    minv + frame * 9u, gains + frame * 3u, wtab, true, conf.warp_threads);
            }
        };
        const auto consume_depth = [&](size_t frame, const uint8_t* slot, size_t) {
            const bool first = (frame == 0u);
            uint16_t* det_target = first ? detail_best.data() : detail_buf.data();
            const openfocus::ArrayView src = make_3d_view(
                const_cast<uint8_t*>(slot), height, width, itemsize, false, false);
            openfocus::of_b_prepare_half_and_detail_cpp(
                src, half_buf.data(), hw, hh, hw, det_target, hw,
                v_half.indices.data(), v_half.taps, v_half.taps,
                v_half.weights.data(), v_half.taps, v_half.counts.data(),
                h_half.indices.data(), h_half.taps, h_half.taps,
                h_half.weights.data(), h_half.taps, h_half.counts.data(),
                src_scale, conf.fuse_threads);
            openfocus::of_b_activity_and_select_cpp(
                half_buf.data(), hw,
                first ? best.data() : work_buf.data(), hw,
                det_target, hw,
                best.data(), hw,
                depth.data(), hw,
                use_votes ? votes.data() : nullptr, hw,
                detail_best.data(), hw,
                detail_second.data(), hw,
                detail_winner.data(), hw,
                hh, hw,
                q_fine, t_fine, r_fine,
                q_coarse, t_coarse, r_coarse,
                static_cast<uint16_t>(static_cast<int64_t>(frame) * step),
                reciprocal, first, true, conf.fuse_threads);
            emit_progress(progress, static_cast<int>(frame + 1u), static_cast<int>(count),
                          "depth", user_data);
            if (token_is_cancelled(cancel)) {
                ring.cancel();
            }
        };
        const auto cancel_fn = [&](size_t) { return token_is_cancelled(cancel); };
        const bool completed = openfocus::run_ordered_ring_pipeline_with_worker(
            ring, count, conf.producer_workers, produce_depth, consume_depth, cancel_fn);
        if (!completed || token_is_cancelled(cancel)) {
            throw CancelledError();
        }
    }

    std::vector<int64_t> hist(use_votes ? 65536u : 0u, 0);
    openfocus::of_depth_post_confidence_and_hist_cpp(
        best.data(), hw,
        use_votes ? votes.data() : nullptr, hw,
        detail_best.data(), hw,
        detail_second.data(), hw,
        use_votes ? hist.data() : nullptr,
        hh, hw, n_threads);
    detail_best.clear();
    detail_best.shrink_to_fit();
    votes.clear();
    votes.shrink_to_fit();

    if (token_is_cancelled(cancel)) {
        throw CancelledError();
    }

    if (use_votes) {
        const float size_f = static_cast<float>(half_elems);
        const int64_t threshold = static_cast<int64_t>(size_f * 0.009999999776482582f);
        int64_t lo = 0;
        int64_t hi = 65535;
        if (threshold > 0) {
            int64_t acc = 0;
            lo = 65536;
            for (int64_t i = 0; i < 65536; ++i) {
                acc += hist[static_cast<size_t>(i)];
                if (acc >= threshold) {
                    lo = i;
                    break;
                }
            }
            acc = 0;
            int64_t rev_idx = 65536;
            for (int64_t i = 0; i < 65536; ++i) {
                acc += hist[static_cast<size_t>(65535 - i)];
                if (acc >= threshold) {
                    rev_idx = i;
                    break;
                }
            }
            hi = 65535 - rev_idx;
        }
        hist.clear();
        hist.shrink_to_fit();

        std::vector<float> guide_lut(4096u);
        const double span = static_cast<double>(std::max<int64_t>(hi - lo, 1));
        for (size_t i = 0; i < 4096u; ++i) {
            const double pos = static_cast<double>(i) * 65535.0 / 4095.0;
            const double norm = std::clamp((pos - static_cast<double>(lo)) / span, 0.0, 1.0);
            guide_lut[i] = static_cast<float>(65535.0 * std::sqrt(norm));
        }
        openfocus::of_depth_guide_parallel_cpp(best.data(), hw, guide_lut.data(), hh, hw, n_threads);

        const float low = (extent * (smooth_p * 64.0f)) / 100.0f;
        const uint32_t tm = (4096u - depth_iir_weight(scale)) >> 1;
        const uint32_t tl = (4096u - depth_iir_weight(low)) >> 1;
        const int64_t r_guide = static_cast<int64_t>(scale);
        const int t_x = axis_iir_threads(hh * hw, 1, n_threads);
        const int t_y = axis_iir_threads(hh * hw, 0, n_threads);
        std::vector<uint16_t> guided_tmp(half_elems, 0u);
        for (int iter = 0; iter < 2; ++iter) {
            if (token_is_cancelled(cancel)) {
                throw CancelledError();
            }
            openfocus::of_depth_axis_iir_cpp(
                depth.data(), hw, best.data(), hw, guided_tmp.data(), hw,
                hh, hw, 0u, 0u, tm, tl, r_guide, 1, t_x);
            openfocus::of_depth_axis_iir_cpp(
                guided_tmp.data(), hw, best.data(), hw, depth.data(), hw,
                hh, hw, 0u, 0u, tm, tl, r_guide, 0, t_y);
        }
    }
    best.clear();
    best.shrink_to_fit();

    if (token_is_cancelled(cancel)) {
        throw CancelledError();
    }

    std::vector<int32_t> snap_lut;
    const bool has_snap = ((step >> 1) != 0);
    if (has_snap) {
        snap_lut.resize(1025u);
        const float exp_f = (13.0f - static_cast<float>(feather)) / 3.0f;
        for (int k = 0; k <= 1024; ++k) {
            snap_lut[static_cast<size_t>(k)] = static_cast<int32_t>(
                std::pow(static_cast<float>(k) / 1024.0f, exp_f) * 1024.0f);
        }
    }
    openfocus::of_depth_snap_and_detail_parallel_cpp(
        depth.data(), hw,
        has_snap ? snap_lut.data() : nullptr, step,
        detail_second.data(), hw,
        detail_winner.data(), hw,
        hh, hw, n_threads);
    detail_second.clear();
    detail_second.shrink_to_fit();
    detail_winner.clear();
    detail_winner.shrink_to_fit();

    std::vector<uint16_t> full_depth(static_cast<size_t>(height) * static_cast<size_t>(width), 0u);
    {
        const AxisPlan v_up = build_axis_plan(hh, height, true);
        const AxisPlan h_up = build_axis_plan(hw, width, true);
        openfocus::of_resample_u16_parallel_cpp(
            depth.data(), hw, hw,
            full_depth.data(), width, height, width,
            v_up.indices.data(), v_up.taps, v_up.taps,
            v_up.weights.data(), v_up.taps, v_up.counts.data(),
            h_up.indices.data(), h_up.taps, h_up.taps,
            h_up.weights.data(), h_up.taps, h_up.counts.data(),
            n_threads);
    }
    depth.clear();
    depth.shrink_to_fit();

    emit_progress(progress, static_cast<int>(count), static_cast<int>(count),
                  "depth_post", user_data);
    if (token_is_cancelled(cancel)) {
        throw CancelledError();
    }

    constexpr int64_t kMergeTile = 128;
    constexpr size_t kMaxMergeMaskBytes = 4u * 1024u * 1024u;
    const int64_t n_bands = (height + kMergeTile - 1) / kMergeTile;
    const int64_t n_cols = (width + kMergeTile - 1) / kMergeTile;
    const size_t mask_bytes = static_cast<size_t>(n_bands) * static_cast<size_t>(n_cols) * count;
    const bool use_tiles = (mask_bytes <= kMaxMergeMaskBytes);

    std::vector<uint8_t> active(count, 0u);
    active[0] = 1u;
    std::vector<uint8_t> tiles(use_tiles ? mask_bytes : 0u, 0u);
    openfocus::of_b_active_sources_parallel_cpp(
        full_depth.data(), width, height, width, step,
        active.data(), static_cast<int64_t>(count),
        use_tiles ? tiles.data() : nullptr, kMergeTile, n_threads);

    std::vector<size_t> active_frames;
    active_frames.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (active[i] != 0u) {
            active_frames.push_back(i);
        }
    }

    const size_t rgb_elems = static_cast<size_t>(height) * static_cast<size_t>(width) * 3u;
    std::vector<uint16_t> temp_acc;
    uint16_t* acc_ptr = nullptr;
    if (itemsize == 2) {
        std::memset(out_bytes, 0, rgb_elems * sizeof(uint16_t));
        acc_ptr = reinterpret_cast<uint16_t*>(out_bytes);
    } else {
        temp_acc.assign(rgb_elems, 0u);
        acc_ptr = temp_acc.data();
    }
    const openfocus::ArrayView acc_view = make_3d_view(acc_ptr, height, width, 2, false, false);

    {
        const RingPlan merge_conf = choose_ring_concurrency(
            n_threads, active_frames.size(), frame_bytes);
        openfocus::FrameRingBuffer ring(merge_conf.num_slots, frame_bytes, active_frames.size());
        std::unique_ptr<openfocus::WorkerScratchBuffers> scratch;
        if (any_non_identity_warp) {
            scratch = std::make_unique<openfocus::WorkerScratchBuffers>(
                static_cast<size_t>(std::max(1, merge_conf.producer_workers)), frame_bytes);
        }
        std::vector<uint8_t> frame_tiles(
            use_tiles ? static_cast<size_t>(n_bands * n_cols) : 0u, 0u);

        const auto produce_merge = [&](size_t pos, uint8_t* slot, size_t bytes, int worker) {
            const size_t frame_idx = active_frames[pos];
            if (!needs_slot_transform) {
                openfocus::read_rgb_tiff_into(
                    specs[frame_idx], slot, bytes, itemsize, height, width,
                    merge_conf.warp_threads, true);
            } else {
                uint8_t* worker_scratch = scratch ? scratch->data(static_cast<size_t>(worker)) : nullptr;
                openfocus::produce_tiff_frame_into_slot(
                    specs.data(), frame_idx, slot, worker_scratch,
                    itemsize, height, width, height, width,
                    minv + frame_idx * 9u, gains + frame_idx * 3u, wtab, true,
                    merge_conf.warp_threads);
            }
        };
        const auto consume_merge = [&](size_t pos, const uint8_t* slot, size_t) {
            const size_t frame_idx = active_frames[pos];
            const bool first = (frame_idx == 0u);
            const uint8_t* tile_ptr = nullptr;
            if (use_tiles && !first) {
                const size_t total_tiles = static_cast<size_t>(n_bands * n_cols);
                for (size_t ti = 0; ti < total_tiles; ++ti) {
                    frame_tiles[ti] = tiles[ti * count + frame_idx];
                }
                tile_ptr = frame_tiles.data();
            }
            const openfocus::ArrayView img_view = make_3d_view(
                const_cast<uint8_t*>(slot), height, width, itemsize, false, false);
            openfocus::of_b_merge_frame_parallel_cpp(
                acc_view, img_view, full_depth.data(), width,
                static_cast<int64_t>(frame_idx), step, src_scale, first,
                tile_ptr, n_cols, kMergeTile, merge_conf.fuse_threads);
            emit_progress(progress, static_cast<int>(pos + 1u),
                          static_cast<int>(active_frames.size()), "merge", user_data);
            if (token_is_cancelled(cancel)) {
                ring.cancel();
            }
        };
        const auto cancel_fn = [&](size_t) { return token_is_cancelled(cancel); };
        const bool completed = openfocus::run_ordered_ring_pipeline_with_worker(
            ring, active_frames.size(), merge_conf.producer_workers,
            produce_merge, consume_merge, cancel_fn);
        if (!completed || token_is_cancelled(cancel)) {
            throw CancelledError();
        }
    }

    if (itemsize == 1) {
        const openfocus::ArrayView out_view = make_3d_view(out_bytes, height, width, 1, false, false);
        openfocus::of_output_codes_parallel_cpp(
            acc_view, out_view, true, false, static_cast<float>(255.0 / 65535.0), n_threads);
    }
}

}  // namespace

extern "C" {

OF_API const char* of_c_api_version(void) {
    return OF_C_API_VERSION_STRING;
}

OF_API const char* of_engine_version(void) {
    return OPENFOCUS_NATIVE_VERSION;
}

OF_API const char* of_simd_isa_name(void) {
    try {
        if (openfocus::simd::use_avx512()) {
            return "AVX-512";
        }
        if (openfocus::simd::use_avx2()) {
            return "AVX2";
        }
        if (openfocus::simd::use_neon()) {
            return "NEON";
        }
        return "Scalar";
    } catch (...) {
        return "Scalar";
    }
}

OF_API const char* of_last_error_message(void) {
    try {
        return openfocus::thread_scratch<ThreadErrorState>().message;
    } catch (...) {
        return "";
    }
}

OF_API of_cancel_token_t* of_cancel_token_create(void) {
    try {
        return new (std::nothrow) of_cancel_token_t{};
    } catch (...) {
        return nullptr;
    }
}

OF_API void of_cancel_token_cancel(of_cancel_token_t* token) {
    if (token != nullptr) {
        token->cancelled.store(true, std::memory_order_release);
    }
}

OF_API int of_cancel_token_is_cancelled(const of_cancel_token_t* token) {
    return token_is_cancelled(token) ? 1 : 0;
}

OF_API void of_cancel_token_destroy(of_cancel_token_t* token) {
    delete token;
}

OF_API of_status_t of_inspect_tiff(const char* path, of_tiff_info_t* out_info) {
    clear_last_error();
    if (path == nullptr || path[0] == '\0') {
        set_last_error("of_inspect_tiff: path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    if (out_info == nullptr) {
        set_last_error("of_inspect_tiff: out_info must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    try {
        const auto info = openfocus::native_cli::inspect_tiff(std::string(path));
        const bool streamable = openfocus::native_cli::is_streamable_rgb_tiff(info, nullptr);

        std::memset(out_info, 0, sizeof(of_tiff_info_t));
        out_info->struct_size = static_cast<uint32_t>(sizeof(of_tiff_info_t));
        out_info->width = info.width;
        out_info->height = info.height;
        out_info->rows_per_strip = info.rows_per_strip;
        out_info->strip_count = info.strip_offsets.size() > std::numeric_limits<uint32_t>::max()
            ? std::numeric_limits<uint32_t>::max()
            : static_cast<uint32_t>(info.strip_offsets.size());
        out_info->bits_per_sample = info.bits_per_sample;
        out_info->channels = info.samples_per_pixel;
        out_info->photometric = info.photometric;
        out_info->compression = info.compression;
        out_info->planar_config = info.planar_config;
        out_info->predictor = info.predictor;
        out_info->sample_format = info.sample_format;
        out_info->orientation = info.orientation;
        out_info->big_endian = info.big_endian ? 1u : 0u;
        out_info->is_bigtiff = info.is_bigtiff ? 1u : 0u;
        out_info->is_tiled = info.is_tiled ? 1u : 0u;
        out_info->multi_page = info.multi_page ? 1u : 0u;
        out_info->file_size = info.file_size;
        out_info->total_strip_bytes = info.total_strip_bytes;
        out_info->is_streamable = streamable ? 1u : 0u;
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API void of_image_buffer_destroy(of_image_buffer_t* image) {
    if (image == nullptr) {
        return;
    }
    delete[] image->data;
    delete image;
}

OF_API of_status_t of_image_buffer_write_tiff(
    const of_image_buffer_t* image,
    const char* output_path
) {
    clear_last_error();
    if (image == nullptr || image->data == nullptr) {
        set_last_error("of_image_buffer_write_tiff: image and image->data must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (output_path == nullptr || output_path[0] == '\0') {
        set_last_error("of_image_buffer_write_tiff: output_path must be a non-empty string");
        return OF_STATUS_INVALID_ARG;
    }
    if (image->width == 0u || image->height == 0u) {
        set_last_error("of_image_buffer_write_tiff: image width and height must be positive");
        return OF_STATUS_INVALID_ARG;
    }
    if (image->channels != 3u) {
        set_last_error("of_image_buffer_write_tiff: only 3-channel RGB buffers are supported");
        return OF_STATUS_UNSUPPORTED;
    }
    if (image->bits_per_sample != 8u && image->bits_per_sample != 16u) {
        set_last_error("of_image_buffer_write_tiff: only 8-bit and 16-bit buffers are supported");
        return OF_STATUS_UNSUPPORTED;
    }

    try {
        const uint64_t itemsize = static_cast<uint64_t>(image->bits_per_sample / 8u);
        const uint64_t row_bytes64 = static_cast<uint64_t>(image->width) * 3u * itemsize;
        if (row_bytes64 > std::numeric_limits<size_t>::max()) {
            throw std::bad_alloc();
        }
        const size_t row_bytes = static_cast<size_t>(row_bytes64);
        if (image->row_stride_bytes < row_bytes) {
            throw std::invalid_argument(
                "of_image_buffer_write_tiff: row_stride_bytes is smaller than one packed RGB row");
        }

        const std::string sw_tag = std::string("OpenFocus ") + OPENFOCUS_NATIVE_VERSION;
        const void* pixel_ptr = image->data;
        std::vector<uint8_t> packed;
        if (image->row_stride_bytes != row_bytes) {
            const uint64_t total_bytes64 = row_bytes64 * static_cast<uint64_t>(image->height);
            if (total_bytes64 > std::numeric_limits<size_t>::max()) {
                throw std::bad_alloc();
            }
            packed.resize(static_cast<size_t>(total_bytes64));
            for (uint32_t y = 0; y < image->height; ++y) {
                std::memcpy(
                    packed.data() + static_cast<size_t>(y) * row_bytes,
                    image->data + static_cast<size_t>(y) * image->row_stride_bytes,
                    row_bytes);
            }
            pixel_ptr = packed.data();
        }

        openfocus::native_cli::write_rgb_tiff_atomic(
            std::string(output_path),
            pixel_ptr,
            image->width,
            image->height,
            static_cast<uint16_t>(image->bits_per_sample),
            sw_tag);
        return OF_STATUS_OK;
    } catch (...) {
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

OF_API of_status_t of_fuse_options_init_defaults(of_fuse_options_t* opts) {
    clear_last_error();
    if (opts == nullptr) {
        set_last_error("of_fuse_options_init_defaults: opts must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    std::memset(opts, 0, sizeof(of_fuse_options_t));
    opts->struct_size = static_cast<uint32_t>(sizeof(of_fuse_options_t));
    opts->method = OF_METHOD_B;
    opts->radius = 8;
    opts->feather = 3;
    opts->smoothing = 4.0;
    opts->num_threads = 0;
    opts->flags = 0u;
    opts->align_mode = OF_ALIGN_NONE;
    opts->reserved_v11 = 0u;
    return OF_STATUS_OK;
}

OF_API of_status_t of_fuse_tiff_stack(
    const char* const* paths,
    int num_frames,
    const of_fuse_options_t* opts,
    of_cancel_token_t* cancel,
    of_progress_fn progress,
    void* user_data,
    of_image_buffer_t** out_image
) {
    clear_last_error();
    if (out_image == nullptr) {
        set_last_error("of_fuse_tiff_stack: out_image must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    *out_image = nullptr;

    if (paths == nullptr) {
        set_last_error("of_fuse_tiff_stack: paths must not be NULL");
        return OF_STATUS_INVALID_ARG;
    }
    if (num_frames < 2 || num_frames > 65536) {
        set_last_error("of_fuse_tiff_stack: num_frames must be between 2 and 65536");
        return OF_STATUS_INVALID_ARG;
    }

    constexpr uint32_t kFuseOptionsV10Size =
        static_cast<uint32_t>(offsetof(of_fuse_options_t, align_mode));
    constexpr uint32_t kFuseOptionsV11Size =
        static_cast<uint32_t>(sizeof(of_fuse_options_t));

    of_fuse_options_t effective{};
    of_fuse_options_init_defaults(&effective);
    bool is_v10_caller = false;
    if (opts != nullptr) {
        if (opts->struct_size == kFuseOptionsV10Size) {
            is_v10_caller = true;
            std::memcpy(&effective, opts, kFuseOptionsV10Size);
            effective.struct_size = kFuseOptionsV11Size;
            effective.align_mode = OF_ALIGN_NONE;
            effective.reserved_v11 = 0u;
        } else if (opts->struct_size == kFuseOptionsV11Size) {
            effective = *opts;
        } else {
            set_last_error(
                "of_fuse_tiff_stack: invalid opts->struct_size; call of_fuse_options_init_defaults()");
            return OF_STATUS_INVALID_ARG;
        }
    }

    if (effective.method != OF_METHOD_A
            && effective.method != OF_METHOD_B
            && effective.method != OF_METHOD_C) {
        set_last_error("of_fuse_tiff_stack: invalid fusion method (expected OF_METHOD_A, OF_METHOD_B, or OF_METHOD_C)");
        return OF_STATUS_INVALID_ARG;
    }
    if (effective.radius < 1 || effective.radius > 50) {
        set_last_error("of_fuse_tiff_stack: radius must be between 1 and 50");
        return OF_STATUS_INVALID_ARG;
    }
    if (!std::isfinite(effective.smoothing) || effective.smoothing < 0.0 || effective.smoothing > 34.0) {
        set_last_error("of_fuse_tiff_stack: smoothing must be finite and between 0.0 and 34.0");
        return OF_STATUS_INVALID_ARG;
    }
    if (effective.feather < 0 || effective.feather > 10) {
        set_last_error("of_fuse_tiff_stack: feather must be between 0 and 10");
        return OF_STATUS_INVALID_ARG;
    }
    if (effective.num_threads < 0) {
        set_last_error("of_fuse_tiff_stack: num_threads must be >= 0");
        return OF_STATUS_INVALID_ARG;
    }
    constexpr uint32_t kSupportedFuseFlags =
        OF_FUSE_FLAG_MATCH_EXPOSURE | OF_FUSE_FLAG_MATCH_EXPOSURE_RGB;
    if (is_v10_caller && effective.flags != 0u) {
        set_last_error("of_fuse_tiff_stack: unsupported non-zero options flags");
        return OF_STATUS_UNSUPPORTED;
    }
    if ((effective.flags & ~kSupportedFuseFlags) != 0u || effective.reserved_v11 != 0u) {
        set_last_error("of_fuse_tiff_stack: unsupported non-zero options flags");
        return OF_STATUS_UNSUPPORTED;
    }
    if (effective.align_mode != OF_ALIGN_NONE
            && effective.align_mode != OF_ALIGN_ECC
            && effective.align_mode != OF_ALIGN_OPENFOCUS) {
        set_last_error(
            "of_fuse_tiff_stack: invalid align_mode (expected OF_ALIGN_NONE, OF_ALIGN_ECC, or OF_ALIGN_OPENFOCUS)");
        return OF_STATUS_INVALID_ARG;
    }

    for (int i = 0; i < num_frames; ++i) {
        if (paths[i] == nullptr || paths[i][0] == '\0') {
            set_last_error("of_fuse_tiff_stack: frame path must be a non-empty string");
            return OF_STATUS_INVALID_ARG;
        }
    }

    if (token_is_cancelled(cancel)) {
        set_last_error("operation cancelled");
        return OF_STATUS_CANCELLED;
    }

    try {
        const size_t count = static_cast<size_t>(num_frames);
        std::vector<openfocus::TiffFrameSpec> specs;
        specs.reserve(count);

        uint32_t width = 0u;
        uint32_t height = 0u;
        uint16_t bps = 0u;

        for (int i = 0; i < num_frames; ++i) {
            if (token_is_cancelled(cancel)) {
                throw CancelledError();
            }
            const std::string frame_path(paths[i]);
            openfocus::native_cli::TiffImageInfo info;
            try {
                info = openfocus::native_cli::inspect_tiff(frame_path);
            } catch (const std::runtime_error& exc) {
                throw IoError(exc.what());
            }

            std::string reason;
            if (!openfocus::native_cli::is_streamable_rgb_tiff(info, &reason)) {
                throw UnsupportedError("Unsupported TIFF '" + frame_path + "': " + reason);
            }

            auto spec = openfocus::native_cli::make_tiff_frame_spec(info, /*swap_rb=*/false);
            if (i == 0) {
                width = info.width;
                height = info.height;
                bps = info.bits_per_sample;
            } else if (info.width != width || info.height != height || info.bits_per_sample != bps) {
                throw std::invalid_argument(
                    "Frame '" + frame_path + "' (" + std::to_string(info.width) + "x"
                    + std::to_string(info.height) + ", " + std::to_string(info.bits_per_sample)
                    + "-bit) does not match first frame (" + std::to_string(width) + "x"
                    + std::to_string(height) + ", " + std::to_string(bps) + "-bit)");
            }
            specs.push_back(std::move(spec));
            emit_progress(progress, i + 1, num_frames, "inspect", user_data);
            if (token_is_cancelled(cancel)) {
                throw CancelledError();
            }
        }

        const int itemsize = static_cast<int>(bps / 8u);
        const uint64_t pixels64 = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
        const uint64_t rgb_elems64 = pixels64 * 3u;
        const uint64_t frame_bytes64 = rgb_elems64 * static_cast<uint64_t>(itemsize);
        const uint64_t row_bytes64 = static_cast<uint64_t>(width) * 3u * static_cast<uint64_t>(itemsize);
        if (pixels64 == 0u
                || rgb_elems64 / 3u != pixels64
                || frame_bytes64 / static_cast<uint64_t>(itemsize) != rgb_elems64
                || frame_bytes64 > std::numeric_limits<size_t>::max()
                || row_bytes64 > std::numeric_limits<size_t>::max()) {
            throw std::bad_alloc();
        }

        const int64_t h = static_cast<int64_t>(height);
        const int64_t w = static_cast<int64_t>(width);
        const size_t rgb_elems = static_cast<size_t>(rgb_elems64);
        const size_t frame_bytes = static_cast<size_t>(frame_bytes64);
        const int n_threads = resolve_threads(effective.num_threads);

        std::vector<double> minv(count * 9u, 0.0);
        for (size_t i = 0; i < count; ++i) {
            minv[i * 9u + 0u] = 1.0;
            minv[i * 9u + 4u] = 1.0;
            minv[i * 9u + 8u] = 1.0;
        }
        std::vector<float> gains(count * 3u, 1.0f);
        const float dummy_wtab[1] = {0.0f};
        const void* wtab = dummy_wtab;

        const bool want_exposure = (effective.flags & kSupportedFuseFlags) != 0u;
        const bool exposure_rgb = (effective.flags & OF_FUSE_FLAG_MATCH_EXPOSURE_RGB) != 0u;
        std::vector<std::array<double, 3>> collected_means;
        bool means_collected_during_align = false;

        if (effective.align_mode == OF_ALIGN_ECC) {
            const auto align_cancel = [&]() { return token_is_cancelled(cancel); };
            const auto align_progress = [&](int cur, int tot) {
                emit_progress(progress, cur, tot, "align", user_data);
            };
            auto align_res = openfocus::native_align::solve_tiff_stack_ecc(
                specs, itemsize, h, w, n_threads, align_cancel, align_progress,
                want_exposure ? &collected_means : nullptr, exposure_rgb);
            if (align_res.cancelled || token_is_cancelled(cancel)) {
                throw CancelledError();
            }
            minv = std::move(align_res.minv);
            wtab = openfocus::native_align::lanczos4_weight_table(itemsize);
            means_collected_during_align = want_exposure && h >= 16 && w >= 16;
        } else if (effective.align_mode == OF_ALIGN_OPENFOCUS) {
            const auto align_cancel = [&]() { return token_is_cancelled(cancel); };
            const auto align_progress = [&](int cur, int tot) {
                emit_progress(progress, cur, tot, "align", user_data);
            };
            openfocus::native_align::NativeOpenFocusAlignOptions of_opts{};
            auto align_res = openfocus::native_align::solve_tiff_stack_openfocus(
                specs, itemsize, h, w, n_threads, of_opts, align_cancel, align_progress,
                want_exposure ? &collected_means : nullptr, exposure_rgb);
            if (align_res.cancelled || token_is_cancelled(cancel)) {
                throw CancelledError();
            }
            minv = std::move(align_res.minv);
            wtab = openfocus::native_align::lanczos4_weight_table(itemsize);
            means_collected_during_align = want_exposure && h >= 16 && w >= 16;
        }

        if (want_exposure) {
            if (means_collected_during_align && collected_means.size() == count) {
                auto exp_res = openfocus::native_exposure::compute_gains_from_means(
                    collected_means, count / 2u, exposure_rgb);
                gains = std::move(exp_res.gains);
                emit_progress(progress, num_frames, num_frames, "exposure", user_data);
            } else {
                const auto exp_cancel = [&]() { return token_is_cancelled(cancel); };
                const auto exp_progress = [&](int cur, int tot) {
                    emit_progress(progress, cur, tot, "exposure", user_data);
                };
                auto exp_res = openfocus::native_exposure::estimate_tiff_stack_exposure(
                    specs, itemsize, h, w, exposure_rgb, n_threads, exp_cancel, exp_progress);
                if (exp_res.cancelled || token_is_cancelled(cancel)) {
                    throw CancelledError();
                }
                gains = std::move(exp_res.gains);
            }
        }

        std::unique_ptr<uint8_t[]> pixel_storage(new uint8_t[frame_bytes]);
        std::unique_ptr<of_image_buffer_t> result(new of_image_buffer_t{});
        result->width = width;
        result->height = height;
        result->channels = 3u;
        result->bits_per_sample = bps;
        result->row_stride_bytes = static_cast<size_t>(row_bytes64);
        result->data = nullptr;

        if (effective.method == OF_METHOD_A || effective.method == OF_METHOD_C) {
            const RingPlan conf = choose_ring_concurrency(n_threads, count, frame_bytes);

            std::vector<float> out_f32;
            uint8_t* out_ptr = nullptr;
            if (itemsize == 1) {
                out_ptr = pixel_storage.get();
            } else {
                out_f32.resize(rgb_elems);
                out_ptr = reinterpret_cast<uint8_t*>(out_f32.data());
            }

            const auto on_frame = [&](size_t consumed_count) -> bool {
                emit_progress(progress, static_cast<int>(consumed_count), num_frames,
                              "fuse", user_data);
                return token_is_cancelled(cancel);
            };

            if (effective.method == OF_METHOD_A) {
                const auto summary = openfocus::of_fuse_openfocus_a_tiff_ring_cpp(
                    specs.data(), itemsize, count, h, w,
                    minv.data(), gains.data(), wtab, out_ptr, h, w,
                    effective.radius, effective.smoothing,
                    conf.num_slots, conf.producer_workers, conf.fuse_threads,
                    true, -1, conf.warp_threads, on_frame);
                if (summary.cancelled || token_is_cancelled(cancel)) {
                    throw CancelledError();
                }
                if (!summary.order_ok || !summary.checksum_ok || summary.consumed != count) {
                    throw std::logic_error("OpenFocus A ring fusion did not complete cleanly");
                }
            } else {
                const auto summary = openfocus::of_fuse_openfocus_c_tiff_ring_cpp(
                    specs.data(), itemsize, count, h, w,
                    minv.data(), gains.data(), wtab, out_ptr, nullptr, h, w,
                    effective.smoothing * 0.6,
                    conf.num_slots, conf.producer_workers, conf.fuse_threads,
                    true, -1, -1, -1, -1, conf.warp_threads, on_frame);
                if (summary.cancelled || token_is_cancelled(cancel)) {
                    throw CancelledError();
                }
                if (!summary.order_ok || !summary.checksum_ok || summary.consumed != count) {
                    throw std::logic_error("OpenFocus C ring fusion did not complete cleanly");
                }
            }

            if (itemsize == 2) {
                if (token_is_cancelled(cancel)) {
                    throw CancelledError();
                }
                const openfocus::ArrayView src_f32 = make_3d_view(out_f32.data(), h, w, 4, true, true);
                const openfocus::ArrayView dst_u16 = make_3d_view(
                    pixel_storage.get(), h, w, 2, false, false);
                openfocus::of_quantize_output_cpp(src_f32, dst_u16, true, n_threads);
            }
        } else {
            fuse_openfocus_b_tiff_ring(
                specs, itemsize, h, w, minv.data(), gains.data(), wtab,
                effective.radius, effective.smoothing, effective.feather,
                n_threads, cancel, progress, user_data, pixel_storage.get());
        }

        if (token_is_cancelled(cancel)) {
            throw CancelledError();
        }

        result->data = pixel_storage.release();
        *out_image = result.release();
        return OF_STATUS_OK;
    } catch (...) {
        *out_image = nullptr;
        return translate_current_exception(/*runtime_is_io=*/true);
    }
}

}  // extern "C"
