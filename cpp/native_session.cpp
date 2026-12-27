#include "native_session.hpp"

#include "native_ecc_align.hpp"
#include "native_exposure.hpp"
#include "native_openfocus_align.hpp"
#include "compositing_kernels.hpp"
#include "openfocus_a_weber.hpp"
#include "openfocus_ab.hpp"
#include "openfocus_c.hpp"
#include "openfocus_pipeline.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <new>
#include <sstream>
#include <utility>

#ifndef OPENFOCUS_NATIVE_VERSION
#define OPENFOCUS_NATIVE_VERSION "0.0.0"
#endif

namespace openfocus {
namespace session {

namespace {

bool is_ascii_digit(char ch) noexcept {
    return ch >= '0' && ch <= '9';
}

char lower_ascii_char(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = lower_ascii_char(ch);
    }
    return s;
}

bool is_tiff_extension(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().u8string());
    return ext == ".tif" || ext == ".tiff";
}

bool check_cancelled(const std::function<bool()>& is_cancelled) {
    return static_cast<bool>(is_cancelled) && is_cancelled();
}

void emit_progress(
    const std::function<void(int, int, const char*)>& on_progress,
    int current_frame,
    int total_frames,
    const char* stage
) {
    if (static_cast<bool>(on_progress)) {
        on_progress(current_frame, total_frames, stage);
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
    bool any_non_identity_warp,
    bool any_non_unit_gain,
    int radius,
    double user_smoothing,
    int feather,
    int n_threads,
    const std::function<bool()>& is_cancelled,
    const std::function<void(int, int, const char*)>& on_progress,
    uint8_t* out_bytes,
    std::vector<uint16_t>* captured_depth,
    uint16_t* captured_scale
) {
    const size_t count = specs.size();
    if (count < 2u || count > 65536u) {
        throw std::invalid_argument("OpenFocus B requires between 2 and 65536 frames");
    }
    if (check_cancelled(is_cancelled)) {
        throw CancelledError();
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
            emit_progress(on_progress, static_cast<int>(frame + 1u), static_cast<int>(count), "depth");
            if (check_cancelled(is_cancelled)) {
                ring.cancel();
            }
        };
        const auto cancel_fn = [&](size_t) { return check_cancelled(is_cancelled); };
        const bool completed = openfocus::run_ordered_ring_pipeline_with_worker(
            ring, count, conf.producer_workers, produce_depth, consume_depth, cancel_fn);
        if (!completed || check_cancelled(is_cancelled)) {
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

    if (check_cancelled(is_cancelled)) {
        throw CancelledError();
    }

    if (use_votes) {
        std::array<int64_t, 1024> bins{};
        for (size_t i = 0; i < 65536u; ++i) {
            bins[i >> 6u] += hist[i];
        }
        hist.clear();
        hist.shrink_to_fit();

        const float size_f = static_cast<float>(half_elems);
        const int64_t threshold = static_cast<int64_t>(size_f * 0.05f);
        int64_t lo = 0;
        int64_t hi = 1023;
        if (threshold > 0) {
            int64_t acc = 0;
            lo = 1023;
            for (int64_t i = 0; i < 1024; ++i) {
                acc += bins[static_cast<size_t>(i)];
                if (acc >= threshold) {
                    lo = i;
                    break;
                }
            }
            acc = 0;
            int64_t rev_idx = 1023;
            for (int64_t i = 0; i < 1024; ++i) {
                acc += bins[static_cast<size_t>(1023 - i)];
                if (acc >= threshold) {
                    rev_idx = i;
                    break;
                }
            }
            hi = 1023 - rev_idx;
        }

        std::vector<float> guide_lut(4096u);
        const int64_t span_i = std::max<int64_t>(1, (hi - lo) * 64);
        const double low_norm = static_cast<double>(static_cast<float>(lo * 64) / 65535.0f);
        const double gain = static_cast<double>(65535.0f / static_cast<float>(span_i));
        for (size_t i = 0; i < 4096u; ++i) {
            const double x = static_cast<double>(i) / 4095.0;
            const double norm = std::clamp((x - low_norm) * gain, 0.0, 1.0);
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
            if (check_cancelled(is_cancelled)) {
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

    if (check_cancelled(is_cancelled)) {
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

    emit_progress(on_progress, static_cast<int>(count), static_cast<int>(count), "depth_post");
    if (check_cancelled(is_cancelled)) {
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
            emit_progress(on_progress, static_cast<int>(pos + 1u),
                          static_cast<int>(active_frames.size()), "merge");
            if (check_cancelled(is_cancelled)) {
                ring.cancel();
            }
        };
        const auto cancel_fn = [&](size_t) { return check_cancelled(is_cancelled); };
        const bool completed = openfocus::run_ordered_ring_pipeline_with_worker(
            ring, active_frames.size(), merge_conf.producer_workers,
            produce_merge, consume_merge, cancel_fn);
        if (!completed || check_cancelled(is_cancelled)) {
            throw CancelledError();
        }
    }

    if (itemsize == 1) {
        const openfocus::ArrayView out_view = make_3d_view(out_bytes, height, width, 1, false, false);
        openfocus::of_output_codes_parallel_cpp(
            acc_view, out_view, true, false, static_cast<float>(255.0 / 65535.0), n_threads);
    }

    if (captured_depth != nullptr && captured_scale != nullptr) {
        *captured_scale = static_cast<uint16_t>(step * static_cast<int64_t>(count - 1u));
        *captured_depth = std::move(full_depth);
    }
}

std::shared_ptr<const openfocus::canvas::DisplayPyramid> build_rgb_pyramid(
    const uint8_t* data,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    int32_t num_threads
) {
    const int32_t w = static_cast<int32_t>(width);
    const int32_t h = static_cast<int32_t>(height);
    const int64_t row_elems = static_cast<int64_t>(w) * 3;
    if (bits_per_sample == 8u) {
        return std::make_shared<openfocus::canvas::DisplayPyramid>(
            openfocus::canvas::DisplayPyramid::build_u8(
                data, w, h, row_elems, openfocus::canvas::PixelFormat::RGB, 256, num_threads));
    }
    return std::make_shared<openfocus::canvas::DisplayPyramid>(
        openfocus::canvas::DisplayPyramid::build_u16(
            reinterpret_cast<const uint16_t*>(data),
            w, h, row_elems, openfocus::canvas::PixelFormat::RGB, 256, num_threads));
}

}  // namespace

void validate_fuse_options(const FuseOptions& opts) {
    if (opts.method != static_cast<int32_t>(FuseMethod::OpenFocusA)
            && opts.method != static_cast<int32_t>(FuseMethod::OpenFocusB)
            && opts.method != static_cast<int32_t>(FuseMethod::OpenFocusC)) {
        throw std::invalid_argument(
            "invalid fusion method (expected OF_METHOD_A, OF_METHOD_B, or OF_METHOD_C)");
    }
    if (opts.radius < 1 || opts.radius > 50) {
        throw std::invalid_argument("radius must be between 1 and 50");
    }
    if (!std::isfinite(opts.smoothing) || opts.smoothing < 0.0 || opts.smoothing > 34.0) {
        throw std::invalid_argument("smoothing must be finite and between 0.0 and 34.0");
    }
    if (opts.feather < 0 || opts.feather > 10) {
        throw std::invalid_argument("feather must be between 0 and 10");
    }
    if (opts.num_threads < 0) {
        throw std::invalid_argument("num_threads must be >= 0");
    }
    if ((opts.flags & ~kSupportedFuseFlags) != 0u) {
        throw UnsupportedError("unsupported non-zero options flags");
    }
    if (opts.align_mode != static_cast<int32_t>(AlignMode::None)
            && opts.align_mode != static_cast<int32_t>(AlignMode::Ecc)
            && opts.align_mode != static_cast<int32_t>(AlignMode::OpenFocus)) {
        throw std::invalid_argument(
            "invalid align_mode (expected OF_ALIGN_NONE, OF_ALIGN_ECC, or OF_ALIGN_OPENFOCUS)");
    }
    if ((opts.reverse_order != 0 && opts.reverse_order != 1)
            || (opts.base_frame_correct != 0 && opts.base_frame_correct != 1)
            || (opts.sharpen_output != 0 && opts.sharpen_output != 1)) {
        throw std::invalid_argument("render flags must be 0 or 1");
    }
    if (opts.sharpen_strength < 0 || opts.sharpen_strength > 200) {
        throw std::invalid_argument("sharpen_strength must be between 0 and 200");
    }
}

bool natural_less(const std::string& a, const std::string& b) noexcept {
    size_t ia = 0u;
    size_t ib = 0u;
    const size_t na = a.size();
    const size_t nb = b.size();
    while (ia < na && ib < nb) {
        if (is_ascii_digit(a[ia]) && is_ascii_digit(b[ib])) {
            const size_t start_a = ia;
            const size_t start_b = ib;
            while (ia < na && is_ascii_digit(a[ia])) {
                ++ia;
            }
            while (ib < nb && is_ascii_digit(b[ib])) {
                ++ib;
            }
            size_t nz_a = start_a;
            while (nz_a < ia && a[nz_a] == '0') {
                ++nz_a;
            }
            size_t nz_b = start_b;
            while (nz_b < ib && b[nz_b] == '0') {
                ++nz_b;
            }
            const size_t len_a = ia - nz_a;
            const size_t len_b = ib - nz_b;
            if (len_a != len_b) {
                return len_a < len_b;
            }
            for (size_t k = 0u; k < len_a; ++k) {
                if (a[nz_a + k] != b[nz_b + k]) {
                    return a[nz_a + k] < b[nz_b + k];
                }
            }
            const size_t raw_a = ia - start_a;
            const size_t raw_b = ib - start_b;
            if (raw_a != raw_b) {
                return raw_a < raw_b;
            }
        } else {
            const unsigned char ca = static_cast<unsigned char>(lower_ascii_char(a[ia]));
            const unsigned char cb = static_cast<unsigned char>(lower_ascii_char(b[ib]));
            if (ca != cb) {
                return ca < cb;
            }
            ++ia;
            ++ib;
        }
    }
    if (ia != na || ib != nb) {
        return ia == na;
    }
    return a < b;
}

std::vector<std::string> expand_tiff_paths(const std::vector<std::string>& raw_inputs) {
    std::vector<std::string> expanded;
    expanded.reserve(raw_inputs.size());
    for (const std::string& arg : raw_inputs) {
        if (arg.empty()) {
            throw std::invalid_argument("frame path must be a non-empty string");
        }
        std::error_code ec;
        const std::filesystem::path p = std::filesystem::u8path(arg);
        if (std::filesystem::is_directory(p, ec) && !ec) {
            std::vector<std::pair<std::string, std::string>> entries;
            std::filesystem::directory_iterator it(p, ec);
            if (ec) {
                throw IoError("cannot read directory '" + arg + "': " + ec.message());
            }
            for (const auto& entry : it) {
                std::error_code entry_ec;
                if (!entry.is_regular_file(entry_ec) || entry_ec) {
                    continue;
                }
                const std::filesystem::path ep = entry.path();
                const std::string fname = ep.filename().u8string();
                if (fname.empty() || fname[0] == '.') {
                    continue;
                }
                if (!is_tiff_extension(ep)) {
                    continue;
                }
                entries.emplace_back(fname, ep.u8string());
            }
            if (entries.empty()) {
                throw IoError("no .tif/.tiff files found in directory '" + arg + "'");
            }
            std::sort(entries.begin(), entries.end(),
                      [](const auto& lhs, const auto& rhs) {
                          if (lhs.first != rhs.first) {
                              return natural_less(lhs.first, rhs.first);
                          }
                          return lhs.second < rhs.second;
                      });
            for (auto& item : entries) {
                expanded.push_back(std::move(item.second));
            }
        } else {
            expanded.push_back(arg);
        }
    }
    return expanded;
}

namespace {

int reflect_border(int index, int size) {
    if (size <= 1) return 0;
    while (index < 0 || index >= size) {
        if (index < 0) index = -index;
        if (index >= size) index = 2 * size - 2 - index;
    }
    return index;
}

void gaussian_blur_rgb(std::vector<float>& image, int height, int width, float sigma) {
    if (sigma <= 0.0f || height <= 0 || width <= 0) return;
    const int radius = std::max(1, static_cast<int>(std::ceil(4.0f * sigma)));
    std::vector<float> kernel(static_cast<size_t>(2 * radius + 1));
    double total = 0.0;
    for (int i = -radius; i <= radius; ++i) {
        const double value = std::exp(-0.5 * std::pow(static_cast<double>(i) / sigma, 2.0));
        kernel[static_cast<size_t>(i + radius)] = static_cast<float>(value);
        total += value;
    }
    for (float& value : kernel) value = static_cast<float>(value / total);
    std::vector<float> temp(image.size());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum[3] = {0.0f, 0.0f, 0.0f};
            for (int i = -radius; i <= radius; ++i) {
                const int sx = reflect_border(x + i, width);
                const size_t src = (static_cast<size_t>(y) * width + sx) * 3u;
                const float weight = kernel[static_cast<size_t>(i + radius)];
                for (int c = 0; c < 3; ++c) sum[c] += image[src + c] * weight;
            }
            const size_t dst = (static_cast<size_t>(y) * width + x) * 3u;
            for (int c = 0; c < 3; ++c) temp[dst + c] = sum[c];
        }
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum[3] = {0.0f, 0.0f, 0.0f};
            for (int i = -radius; i <= radius; ++i) {
                const int sy = reflect_border(y + i, height);
                const size_t src = (static_cast<size_t>(sy) * width + x) * 3u;
                const float weight = kernel[static_cast<size_t>(i + radius)];
                for (int c = 0; c < 3; ++c) sum[c] += temp[src + c] * weight;
            }
            const size_t dst = (static_cast<size_t>(y) * width + x) * 3u;
            for (int c = 0; c < 3; ++c) image[dst + c] = sum[c];
        }
    }
}

void area_resize_rgb(const std::vector<float>& src, int h, int w, std::vector<float>& dst,
                     int oh, int ow) {
    std::vector<float> horizontal(static_cast<size_t>(h) * ow * 3u, 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int dx = 0; dx < ow; ++dx) {
            const double sx0 = static_cast<double>(dx) * w / ow;
            const double sx1 = static_cast<double>(dx + 1) * w / ow;
            const double span = sx1 - sx0;
            float sum[3] = {0.0f, 0.0f, 0.0f};
            for (int sx = static_cast<int>(std::floor(sx0)); sx < static_cast<int>(std::ceil(sx1)); ++sx) {
                const double overlap = std::min(sx1, static_cast<double>(sx + 1))
                    - std::max(sx0, static_cast<double>(sx));
                if (overlap <= 0.0) continue;
                const size_t index = (static_cast<size_t>(y) * w + sx) * 3u;
                for (int c = 0; c < 3; ++c) sum[c] += src[index + c] * static_cast<float>(overlap / span);
            }
            const size_t index = (static_cast<size_t>(y) * ow + dx) * 3u;
            for (int c = 0; c < 3; ++c) horizontal[index + c] = sum[c];
        }
    }
    dst.assign(static_cast<size_t>(oh) * ow * 3u, 0.0f);
    for (int dy = 0; dy < oh; ++dy) {
        const double sy0 = static_cast<double>(dy) * h / oh;
        const double sy1 = static_cast<double>(dy + 1) * h / oh;
        const double span = sy1 - sy0;
        for (int x = 0; x < ow; ++x) {
            float sum[3] = {0.0f, 0.0f, 0.0f};
            for (int sy = static_cast<int>(std::floor(sy0)); sy < static_cast<int>(std::ceil(sy1)); ++sy) {
                const double overlap = std::min(sy1, static_cast<double>(sy + 1))
                    - std::max(sy0, static_cast<double>(sy));
                if (overlap <= 0.0) continue;
                const size_t index = (static_cast<size_t>(sy) * ow + x) * 3u;
                for (int c = 0; c < 3; ++c) sum[c] += horizontal[index + c] * static_cast<float>(overlap / span);
            }
            const size_t index = (static_cast<size_t>(dy) * ow + x) * 3u;
            for (int c = 0; c < 3; ++c) dst[index + c] = sum[c];
        }
    }
}

void bilinear_upsample_rgb(const std::vector<float>& src, int sh, int sw,
                           std::vector<float>& dst, int dh, int dw) {
    dst.assign(static_cast<size_t>(dh) * dw * 3u, 0.0f);
    for (int y = 0; y < dh; ++y) {
        const float fy = (static_cast<float>(y) + 0.5f) * sh / dh - 0.5f;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, sh - 1);
        const int y1 = std::clamp(y0 + 1, 0, sh - 1);
        const float wy = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
        for (int x = 0; x < dw; ++x) {
            const float fx = (static_cast<float>(x) + 0.5f) * sw / dw - 0.5f;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, sw - 1);
            const int x1 = std::clamp(x0 + 1, 0, sw - 1);
            const float wx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
            const size_t i00 = (static_cast<size_t>(y0) * sw + x0) * 3u;
            const size_t i01 = (static_cast<size_t>(y0) * sw + x1) * 3u;
            const size_t i10 = (static_cast<size_t>(y1) * sw + x0) * 3u;
            const size_t i11 = (static_cast<size_t>(y1) * sw + x1) * 3u;
            const size_t out = (static_cast<size_t>(y) * dw + x) * 3u;
            for (int c = 0; c < 3; ++c) {
                const float top = src[i00 + c] * (1.0f - wx) + src[i01 + c] * wx;
                const float bottom = src[i10 + c] * (1.0f - wx) + src[i11 + c] * wx;
                dst[out + c] = top * (1.0f - wy) + bottom * wy;
            }
        }
    }
}

void apply_base_correction_output(
        uint8_t* pixels, const TiffFrameSpec& base_spec, uint32_t width, uint32_t height,
        uint16_t bits, const float* gains, int n_threads,
        const std::function<bool()>& is_cancelled) {
    if (!pixels || width == 0u || height == 0u) return;
    const int itemsize = bits == 16u ? 2 : 1;
    const size_t elem_count = static_cast<size_t>(width) * height * 3u;
    std::vector<uint8_t> raw(elem_count * static_cast<size_t>(itemsize));
    openfocus::read_rgb_tiff_into(
        base_spec, raw.data(), raw.size(), itemsize,
        static_cast<int64_t>(height), static_cast<int64_t>(width), n_threads, true);
    if (check_cancelled(is_cancelled)) throw CancelledError();

    std::vector<float> fused(elem_count);
    std::vector<float> base(elem_count);
    const float peak = bits == 16u ? 65535.0f : 255.0f;
    const float to_255 = 255.0f / peak;
    if (bits == 16u) {
        const auto* raw16 = reinterpret_cast<const uint16_t*>(raw.data());
        const auto* pix16 = reinterpret_cast<const uint16_t*>(pixels);
        for (size_t i = 0; i < elem_count; ++i) {
            fused[i] = static_cast<float>(pix16[i]) * to_255;
            const float gain = gains ? gains[i % 3u] : 1.0f;
            base[i] = std::clamp(static_cast<float>(raw16[i]) * to_255 * gain, 0.0f, 255.0f);
        }
    } else {
        for (size_t i = 0; i < elem_count; ++i) {
            fused[i] = static_cast<float>(pixels[i]);
            const float gain = gains ? gains[i % 3u] : 1.0f;
            base[i] = std::clamp(static_cast<float>(raw[i]) * gain, 0.0f, 255.0f);
        }
    }

    const int w = static_cast<int>(width);
    const int h = static_cast<int>(height);
    std::vector<float> corrected = fused;
    if (static_cast<int64_t>(w) * h < 65536) {
        const std::vector<float> fused_original = fused;
        gaussian_blur_rgb(fused, h, w, 32.0f);
        gaussian_blur_rgb(base, h, w, 32.0f);
        for (size_t i = 0; i < elem_count; ++i) {
            corrected[i] = fused_original[i] + (base[i] - fused[i]);
        }
    } else {
        const int sw = std::max(1, w / 8);
        const int sh = std::max(1, h / 8);
        std::vector<float> fused_small, base_small;
        area_resize_rgb(fused, h, w, fused_small, sh, sw);
        area_resize_rgb(base, h, w, base_small, sh, sw);
        gaussian_blur_rgb(fused_small, sh, sw, 4.0f);
        gaussian_blur_rgb(base_small, sh, sw, 4.0f);
        std::vector<float> diff_small(fused_small.size());
        for (size_t i = 0; i < fused_small.size(); ++i) diff_small[i] = base_small[i] - fused_small[i];
        std::vector<float> diff;
        bilinear_upsample_rgb(diff_small, sh, sw, diff, h, w);
        corrected.assign(elem_count, 0.0f);
        for (size_t i = 0; i < elem_count; ++i) corrected[i] = fused[i] + diff[i];
    }
    if (check_cancelled(is_cancelled)) throw CancelledError();
    if (bits == 16u) {
        auto* pix16 = reinterpret_cast<uint16_t*>(pixels);
        for (size_t i = 0; i < elem_count; ++i) {
            const float value = std::clamp(corrected[i], 0.0f, 255.0f);
            pix16[i] = static_cast<uint16_t>(std::clamp<long>(std::lrint(value * (65535.0f / 255.0f)), 0, 65535));
        }
    } else {
        for (size_t i = 0; i < elem_count; ++i) {
            pixels[i] = static_cast<uint8_t>(std::clamp(corrected[i], 0.0f, 255.0f));
        }
    }
}

void apply_output_sharpen(uint8_t* pixels, uint32_t width, uint32_t height, uint16_t bits,
                          int strength, int n_threads) {
    if (!pixels || strength == 0) return;
    const int itemsize = bits == 16u ? 2 : 1;
    const size_t frame_bytes = static_cast<size_t>(width) * height * 3u * static_cast<size_t>(itemsize);
    std::vector<uint8_t> dst(frame_bytes);
    const int elem_kind = bits == 16u ? 1 : 0;
    if (openfocus::of_unsharp_mask_sigma1(
            pixels, dst.data(), static_cast<int>(height), static_cast<int>(width), 3,
            elem_kind, static_cast<float>(strength) / 200.0f, n_threads) != 0) {
        throw std::runtime_error("output sharpen kernel failed");
    }
    std::memcpy(pixels, dst.data(), frame_bytes);
}

}  // namespace

OutputBuffer fuse_tiff_stack_specs(
    const std::vector<openfocus::TiffFrameSpec>& specs,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    const FuseOptions& opts,
    const std::function<bool()>& is_cancelled,
    const std::function<void(int, int, const char*)>& on_progress,
    std::vector<uint16_t>* depth_codes,
    uint16_t* depth_scale,
    uint32_t* depth_frame_count
) {
    validate_fuse_options(opts);
    const size_t count = specs.size();
    if (count < 2u || count > 65536u) {
        throw std::invalid_argument("num_frames must be between 2 and 65536");
    }
    if (width == 0u || height == 0u || (bits_per_sample != 8u && bits_per_sample != 16u)) {
        throw std::invalid_argument("invalid stack dimensions or bit depth");
    }
    if (check_cancelled(is_cancelled)) {
        throw CancelledError();
    }

    std::vector<TiffFrameSpec> reversed_specs;
    const std::vector<TiffFrameSpec>* ordered = &specs;
    if (opts.reverse_order != 0 && count > 1u) {
        reversed_specs.assign(specs.rbegin(), specs.rend());
        ordered = &reversed_specs;
    }
    const std::vector<TiffFrameSpec>& active_specs = *ordered;

    const int num_frames = static_cast<int>(count);
    const int itemsize = static_cast<int>(bits_per_sample / 8u);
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
    const int n_threads = resolve_threads(opts.num_threads);

    std::vector<double> minv(count * 9u, 0.0);
    for (size_t i = 0; i < count; ++i) {
        minv[i * 9u + 0u] = 1.0;
        minv[i * 9u + 4u] = 1.0;
        minv[i * 9u + 8u] = 1.0;
    }
    std::vector<float> gains(count * 3u, 1.0f);
    const float dummy_wtab[1] = {0.0f};
    const void* wtab = dummy_wtab;
    std::vector<uint16_t> captured_depth;
    uint16_t captured_depth_scale = 0u;
    const bool want_depth_capture = depth_codes != nullptr && depth_scale != nullptr
        && depth_frame_count != nullptr;

    const bool want_exposure = (opts.flags & kSupportedFuseFlags) != 0u;
    const bool exposure_rgb = (opts.flags & kFuseFlagMatchExposureRgb) != 0u;
    std::vector<std::array<double, 3>> collected_means;
    bool means_collected_during_align = false;

    if (opts.align_mode == static_cast<int32_t>(AlignMode::Ecc)) {
        const auto align_cancel = [&]() { return check_cancelled(is_cancelled); };
        const auto align_progress = [&](int cur, int tot) {
            emit_progress(on_progress, cur, tot, "align");
        };
        auto align_res = openfocus::native_align::solve_tiff_stack_ecc(
            active_specs, itemsize, h, w, n_threads, align_cancel, align_progress,
            want_exposure ? &collected_means : nullptr, exposure_rgb);
        if (align_res.cancelled || check_cancelled(is_cancelled)) {
            throw CancelledError();
        }
        minv = std::move(align_res.minv);
        wtab = openfocus::native_align::lanczos4_weight_table(itemsize);
        means_collected_during_align = want_exposure && h >= 16 && w >= 16;
    } else if (opts.align_mode == static_cast<int32_t>(AlignMode::OpenFocus)) {
        const auto align_cancel = [&]() { return check_cancelled(is_cancelled); };
        const auto align_progress = [&](int cur, int tot) {
            emit_progress(on_progress, cur, tot, "align");
        };
        openfocus::native_align::NativeOpenFocusAlignOptions of_opts{};
        auto align_res = openfocus::native_align::solve_tiff_stack_openfocus(
            active_specs, itemsize, h, w, n_threads, of_opts, align_cancel, align_progress,
            want_exposure ? &collected_means : nullptr, exposure_rgb);
        if (align_res.cancelled || check_cancelled(is_cancelled)) {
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
            emit_progress(on_progress, num_frames, num_frames, "exposure");
        } else {
            const auto exp_cancel = [&]() { return check_cancelled(is_cancelled); };
            const auto exp_progress = [&](int cur, int tot) {
                emit_progress(on_progress, cur, tot, "exposure");
            };
            auto exp_res = openfocus::native_exposure::estimate_tiff_stack_exposure(
                active_specs, itemsize, h, w, exposure_rgb, n_threads, exp_cancel, exp_progress);
            if (exp_res.cancelled || check_cancelled(is_cancelled)) {
                throw CancelledError();
            }
            gains = std::move(exp_res.gains);
        }
    }

    bool any_non_identity_warp = false;
    for (size_t i = 0u; i < count; ++i) {
        if (!openfocus::is_identity_warp(minv.data() + i * 9u, h, w, h, w)) {
            any_non_identity_warp = true;
            break;
        }
    }
    bool any_non_unit_gain = false;
    for (size_t i = 0u; i < count; ++i) {
        if (!openfocus::is_unit_gain(gains.data() + i * 3u)) {
            any_non_unit_gain = true;
            break;
        }
    }

    std::unique_ptr<uint8_t[]> pixel_storage(new uint8_t[frame_bytes]);

    if (opts.method == static_cast<int32_t>(FuseMethod::OpenFocusA)
            || opts.method == static_cast<int32_t>(FuseMethod::OpenFocusC)) {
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
            emit_progress(on_progress, static_cast<int>(consumed_count), num_frames, "fuse");
            return check_cancelled(is_cancelled);
        };

        if (opts.method == static_cast<int32_t>(FuseMethod::OpenFocusA)) {
            const auto summary = openfocus::of_fuse_openfocus_a_tiff_ring_cpp(
                active_specs.data(), itemsize, count, h, w,
                minv.data(), gains.data(), wtab, out_ptr, h, w,
                opts.radius, opts.smoothing,
                conf.num_slots, conf.producer_workers, conf.fuse_threads,
                true, -1, conf.warp_threads, on_frame);
            if (summary.cancelled || check_cancelled(is_cancelled)) {
                throw CancelledError();
            }
            if (!summary.order_ok || !summary.checksum_ok || summary.consumed != count) {
                throw std::logic_error("OpenFocus A ring fusion did not complete cleanly");
            }
        } else {
            const auto summary = openfocus::of_fuse_openfocus_c_tiff_ring_cpp(
                active_specs.data(), itemsize, count, h, w,
                minv.data(), gains.data(), wtab, out_ptr, nullptr, h, w,
                opts.smoothing * 0.6,
                conf.num_slots, conf.producer_workers, conf.fuse_threads,
                true, -1, -1, -1, -1, conf.warp_threads, on_frame);
            if (summary.cancelled || check_cancelled(is_cancelled)) {
                throw CancelledError();
            }
            if (!summary.order_ok || !summary.checksum_ok || summary.consumed != count) {
                throw std::logic_error("OpenFocus C ring fusion did not complete cleanly");
            }
        }

        if (itemsize == 2) {
            if (check_cancelled(is_cancelled)) {
                throw CancelledError();
            }
            const openfocus::ArrayView src_f32 = make_3d_view(out_f32.data(), h, w, 4, true, true);
            const openfocus::ArrayView dst_u16 = make_3d_view(
                pixel_storage.get(), h, w, 2, false, false);
            openfocus::of_quantize_output_cpp(src_f32, dst_u16, true, n_threads);
        }
    } else {
        fuse_openfocus_b_tiff_ring(
            active_specs, itemsize, h, w, minv.data(), gains.data(), wtab,
            any_non_identity_warp, any_non_unit_gain,
            opts.radius, opts.smoothing, opts.feather,
            n_threads, is_cancelled, on_progress, pixel_storage.get(),
            want_depth_capture ? &captured_depth : nullptr,
            want_depth_capture ? &captured_depth_scale : nullptr);
        if (want_depth_capture && !captured_depth.empty()) {
            *depth_codes = std::move(captured_depth);
            *depth_scale = captured_depth_scale;
            *depth_frame_count = static_cast<uint32_t>(count);
        }
    }

    if (check_cancelled(is_cancelled)) {
        throw CancelledError();
    }
    if (opts.base_frame_correct != 0 && !active_specs.empty()) {
        apply_base_correction_output(
            pixel_storage.get(), active_specs.front(), width, height, bits_per_sample,
            want_exposure ? gains.data() : nullptr, n_threads, is_cancelled);
    }
    if (opts.sharpen_output != 0) {
        apply_output_sharpen(pixel_storage.get(), width, height, bits_per_sample,
                             opts.sharpen_strength, n_threads);
    }
    if (check_cancelled(is_cancelled)) {
        throw CancelledError();
    }

    OutputBuffer result{};
    result.width = width;
    result.height = height;
    result.bits_per_sample = bits_per_sample;
    result.row_stride_bytes = static_cast<size_t>(row_bytes64);
    result.data = std::move(pixel_storage);
    result.minv = std::move(minv);
    result.gains = std::move(gains);
    result.any_non_identity_warp = any_non_identity_warp;
    result.any_non_unit_gain = any_non_unit_gain;
    return result;
}

NativeSession::NativeSession(size_t max_pyramid_cache_bytes) noexcept
    : max_pyramid_cache_bytes_(max_pyramid_cache_bytes) {}

NativeSession::~NativeSession() noexcept {
    cancel_render();
    std::lock_guard<std::mutex> tlock(thread_mutex_);
    if (worker_thread_.joinable()) {
        try {
            worker_thread_.join();
        } catch (...) {
        }
    }
}

void NativeSession::set_stack_paths(const std::vector<std::string>& raw_paths) {
    // Stage 1: expand & inspect completely outside all locks (strong exception safety).
    std::vector<std::string> expanded;
    std::vector<openfocus::native_cli::TiffImageInfo> infos;
    std::vector<openfocus::TiffFrameSpec> specs;
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint16_t bps = 0u;

    if (!raw_paths.empty()) {
        expanded = expand_tiff_paths(raw_paths);
        if (expanded.size() > 65536u) {
            throw std::invalid_argument("stack exceeds maximum of 65536 frames");
        }
        infos.resize(expanded.size());
        specs.reserve(expanded.size());
        std::vector<std::exception_ptr> inspect_errors(expanded.size());
        const int inspect_threads = std::max(1, std::min(8, resolve_threads(0)));
        openfocus::parallel_for(
            static_cast<int64_t>(expanded.size()),
            1,
            inspect_threads,
            [&](int64_t start, int64_t stop) {
                for (int64_t index = start; index < stop; ++index) {
                    const size_t i = static_cast<size_t>(index);
                    try {
                        infos[i] = openfocus::native_cli::inspect_tiff(expanded[i]);
                    } catch (...) {
                        inspect_errors[i] = std::current_exception();
                    }
                }
            });
        for (size_t i = 0u; i < expanded.size(); ++i) {
            if (inspect_errors[i]) {
                try {
                    std::rethrow_exception(inspect_errors[i]);
                } catch (const std::runtime_error& exc) {
                    throw IoError(exc.what());
                }
            }
            const std::string& frame_path = expanded[i];
            const openfocus::native_cli::TiffImageInfo& info = infos[i];
            std::string reason;
            if (!openfocus::native_cli::is_streamable_rgb_tiff(info, &reason)) {
                throw UnsupportedError("Unsupported TIFF '" + frame_path + "': " + reason);
            }
            auto spec = openfocus::native_cli::make_tiff_frame_spec(info, /*swap_rb=*/false);
            if (i == 0u) {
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
        }
    }

    install_stack(std::move(expanded), std::move(infos), std::move(specs), width, height, bps);
}

void NativeSession::install_stack(
    std::vector<std::string> paths,
    std::vector<openfocus::native_cli::TiffImageInfo> infos,
    std::vector<openfocus::TiffFrameSpec> specs,
    uint32_t width,
    uint32_t height,
    uint16_t bps
) {
    // Stage 2: cancel & deterministically join any in-flight render before replacing stack state.
    cancel_render();
    std::lock_guard<std::mutex> tlock(thread_mutex_);
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }

    // Stage 3: atomically install new stack and reset stale output / pyramids.
    std::lock_guard<std::mutex> lock(mutex_);
    stack_paths_ = std::move(paths);
    stack_infos_ = std::move(infos);
    stack_specs_ = std::move(specs);
    stack_width_ = width;
    stack_height_ = height;
    stack_bps_ = bps;
    project_options_ = FuseOptions{};

    render_active_ = false;
    cancel_requested_.store(false, std::memory_order_release);
    state_ = RenderState::Idle;
    current_frame_ = 0;
    total_frames_ = static_cast<int32_t>(stack_specs_.size());
    stage_.clear();
    last_error_.clear();
    final_elapsed_ms_ = 0.0;

    output_buffer_.reset();
    original_output_.reset();
    depth_map_.reset();
    ++output_generation_;
    const uint64_t gen = output_generation_;
    {
        std::lock_guard<std::mutex> plock(pyramid_mutex_);
        clear_pyramids_locked(gen);
    }
}

void NativeSession::set_stack_rgb_frames(
    const std::vector<std::shared_ptr<const std::vector<uint8_t>>>& frames,
    uint32_t width,
    uint32_t height,
    uint16_t bits_per_sample,
    const std::vector<std::string>& source_paths
) {
    if (frames.empty()) {
        if (!source_paths.empty()) {
            throw std::invalid_argument("source paths require at least one RGB frame");
        }
        install_stack({}, {}, {}, 0u, 0u, 0u);
        return;
    }
    if (frames.size() > 65536u) {
        throw std::invalid_argument("stack exceeds maximum of 65536 frames");
    }
    if (width == 0u || height == 0u || width > 65536u || height > 65536u) {
        throw std::invalid_argument("RGB frame dimensions must be in 1..65536");
    }
    if (bits_per_sample != 8u && bits_per_sample != 16u) {
        throw std::invalid_argument("RGB frames must be 8-bit or 16-bit");
    }
    if (!source_paths.empty() && source_paths.size() != frames.size()) {
        throw std::invalid_argument("source paths must be empty or match the RGB frame count");
    }
    const uint64_t itemsize = static_cast<uint64_t>(bits_per_sample / 8u);
    const uint64_t row_bytes = static_cast<uint64_t>(width) * 3u * itemsize;
    if (row_bytes == 0u
            || static_cast<uint64_t>(height) > std::numeric_limits<uint64_t>::max() / row_bytes) {
        throw std::invalid_argument("RGB frame byte size overflow");
    }
    const uint64_t expected_bytes = row_bytes * static_cast<uint64_t>(height);
    if (expected_bytes > (uint64_t{2} << 30)) {
        throw std::invalid_argument("RGB frame exceeds 2 GiB in-memory limit");
    }

    std::vector<std::string> paths;
    std::vector<openfocus::native_cli::TiffImageInfo> infos;
    std::vector<openfocus::TiffFrameSpec> specs;
    paths.reserve(frames.size());
    infos.reserve(frames.size());
    specs.reserve(frames.size());
    for (size_t i = 0u; i < frames.size(); ++i) {
        if (!frames[i] || frames[i]->size() != expected_bytes) {
            throw std::invalid_argument(
                "RGB frame " + std::to_string(i) + " byte size mismatch");
        }
        const std::string label = source_paths.empty()
            ? ("frame_" + std::to_string(i))
            : source_paths[i];
        if (label.empty()) {
            throw std::invalid_argument("RGB source path entries must be non-empty strings");
        }
        openfocus::native_cli::TiffImageInfo info{};
        info.path = label;
        info.file_size = expected_bytes;
        info.width = width;
        info.height = height;
        info.bits_per_sample = bits_per_sample;
        info.uniform_bits_per_sample = true;
        info.samples_per_pixel = 3u;
        info.photometric = 2u;
        info.compression = 1u;
        info.planar_config = 1u;
        info.predictor = 1u;
        info.sample_format = 1u;
        info.orientation = 1u;
        info.rows_per_strip = height;
        info.strip_offsets = {0u};
        info.strip_byte_counts = {expected_bytes};
        info.total_strip_bytes = expected_bytes;
        auto spec = openfocus::native_cli::make_tiff_frame_spec(info, /*swap_rb=*/false);
        spec.memory = frames[i];
        paths.push_back(label);
        infos.push_back(std::move(info));
        specs.push_back(std::move(spec));
    }
    install_stack(std::move(paths), std::move(infos), std::move(specs),
                  width, height, bits_per_sample);
}

size_t NativeSession::frame_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return stack_infos_.size();
}

openfocus::native_cli::TiffImageInfo NativeSession::frame_info(size_t index) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (index >= stack_infos_.size()) {
        throw std::invalid_argument("frame_index out of range");
    }
    return stack_infos_[index];
}

void NativeSession::start_render_async(const FuseOptions& opts) {
    validate_fuse_options(opts);

    std::lock_guard<std::mutex> tlock(thread_mutex_);

    // Join any finished or cancelling previous worker thread before spawning a new one.
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (render_active_) {
            if (!cancel_requested_.load(std::memory_order_acquire)) {
                throw std::invalid_argument("a render is already in progress");
            }
            lock.unlock();
            if (worker_thread_.joinable()) {
                worker_thread_.join();
            }
            lock.lock();
        } else if (worker_thread_.joinable()) {
            lock.unlock();
            worker_thread_.join();
            lock.lock();
        }

        if (stack_specs_.size() < 2u || stack_specs_.size() > 65536u) {
            throw std::invalid_argument("session requires between 2 and 65536 loaded frames to render");
        }
        project_options_ = opts;

        auto specs_copy = stack_specs_;
        const uint32_t width = stack_width_;
        const uint32_t height = stack_height_;
        const uint16_t bps = stack_bps_;

        output_buffer_.reset();
        original_output_.reset();
        depth_map_.reset();
        const bool capture_depth = depth_capture_;
        ++output_generation_;
        const uint64_t gen = output_generation_;
        {
            std::lock_guard<std::mutex> plock(pyramid_mutex_);
            clear_pyramids_locked(gen);
        }

        cancel_requested_.store(false, std::memory_order_release);
        render_active_ = true;
        state_ = RenderState::Running;
        current_frame_ = 0;
        total_frames_ = static_cast<int32_t>(specs_copy.size());
        stage_ = "starting";
        last_error_.clear();
        render_start_ = Clock::now();
        final_elapsed_ms_ = 0.0;

        lock.unlock();

        try {
            worker_thread_ = std::thread(
                &NativeSession::run_render_worker,
                this,
                std::move(specs_copy),
                width,
                height,
                bps,
                opts,
                capture_depth);
        } catch (...) {
            std::lock_guard<std::mutex> rlock(mutex_);
            render_active_ = false;
            state_ = RenderState::Failed;
            stage_ = "failed";
            last_error_ = "failed to spawn render worker thread";
            final_elapsed_ms_ = 0.0;
            cv_.notify_all();
            throw;
        }
    }
}

void NativeSession::run_render_worker(
    std::vector<openfocus::TiffFrameSpec> specs,
    uint32_t width,
    uint32_t height,
    uint16_t bps,
    FuseOptions opts,
    bool capture_depth
) noexcept {
    const auto is_cancelled = [this]() -> bool {
        return cancel_requested_.load(std::memory_order_acquire);
    };
    const auto on_progress = [this](int cur, int tot, const char* stg) {
        std::lock_guard<std::mutex> lock(mutex_);
        current_frame_ = cur;
        total_frames_ = tot;
        if (stg != nullptr) {
            stage_ = stg;
        }
    };

    try {
        std::vector<uint16_t> depth_codes;
        uint16_t depth_scale = 0u;
        uint32_t depth_frame_count = 0u;
        OutputBuffer out = fuse_tiff_stack_specs(
            specs, width, height, bps, opts, is_cancelled, on_progress,
            capture_depth ? &depth_codes : nullptr,
            capture_depth ? &depth_scale : nullptr,
            capture_depth ? &depth_frame_count : nullptr);
        auto shared_out = std::make_shared<OutputBuffer>(std::move(out));

        std::lock_guard<std::mutex> lock(mutex_);
        const double elapsed = std::chrono::duration<double, std::milli>(
            Clock::now() - render_start_).count();
        if (cancel_requested_.load(std::memory_order_acquire)) {
            state_ = RenderState::Cancelled;
            stage_ = "cancelled";
            last_error_ = "operation cancelled";
            final_elapsed_ms_ = elapsed;
            render_active_ = false;
            cv_.notify_all();
            return;
        }

        if (capture_depth && depth_capture_ && !depth_codes.empty() && depth_scale != 0u) {
            auto depth = std::make_shared<DepthMap>();
            depth->width = width;
            depth->height = height;
            depth->frame_count = depth_frame_count;
            depth->scale = depth_scale;
            depth->codes = std::move(depth_codes);
            depth_map_ = std::move(depth);
        } else {
            depth_map_.reset();
        }
        original_output_ = shared_out;
        output_buffer_ = present_toned_output_locked(shared_out);
        ++output_generation_;
        const uint64_t gen = output_generation_;
        {
            std::lock_guard<std::mutex> plock(pyramid_mutex_);
            clear_pyramids_locked(gen);
        }

        state_ = RenderState::Completed;
        stage_ = "done";
        last_error_.clear();
        final_elapsed_ms_ = elapsed;
        render_active_ = false;
        cv_.notify_all();
    } catch (const CancelledError&) {
        std::lock_guard<std::mutex> lock(mutex_);
        final_elapsed_ms_ = std::chrono::duration<double, std::milli>(
            Clock::now() - render_start_).count();
        state_ = RenderState::Cancelled;
        stage_ = "cancelled";
        last_error_ = "operation cancelled";
        render_active_ = false;
        cv_.notify_all();
    } catch (const std::exception& exc) {
        std::lock_guard<std::mutex> lock(mutex_);
        final_elapsed_ms_ = std::chrono::duration<double, std::milli>(
            Clock::now() - render_start_).count();
        state_ = RenderState::Failed;
        stage_ = "failed";
        last_error_ = exc.what();
        render_active_ = false;
        cv_.notify_all();
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        final_elapsed_ms_ = std::chrono::duration<double, std::milli>(
            Clock::now() - render_start_).count();
        state_ = RenderState::Failed;
        stage_ = "failed";
        last_error_ = "unexpected native failure";
        render_active_ = false;
        cv_.notify_all();
    }
}

RenderSnapshot NativeSession::snapshot_locked() const {
    RenderSnapshot snap{};
    snap.state = state_;
    snap.current_frame = current_frame_;
    snap.total_frames = total_frames_;
    snap.stage = stage_;
    snap.last_error = last_error_;
    if (state_ == RenderState::Running) {
        snap.elapsed_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - render_start_).count();
    } else {
        snap.elapsed_ms = final_elapsed_ms_;
    }
    return snap;
}

RenderSnapshot NativeSession::get_render_state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_locked();
}

void NativeSession::cancel_render() noexcept {
    cancel_requested_.store(true, std::memory_order_release);
}

void NativeSession::join_finished_worker_locked() noexcept {
    // Caller must hold thread_mutex_ and NOT hold mutex_.
    bool active = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        active = render_active_;
    }
    if (!active && worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

RenderSnapshot NativeSession::wait_render(int32_t timeout_ms) {
    if (timeout_ms < 0) {
        std::lock_guard<std::mutex> tlock(thread_mutex_);
        if (worker_thread_.joinable()) {
            worker_thread_.join();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        return snapshot_locked();
    }

    bool finished = false;
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (timeout_ms == 0) {
            finished = !render_active_;
        } else {
            finished = cv_.wait_for(
                lock,
                std::chrono::milliseconds(timeout_ms),
                [this]() { return !render_active_; });
        }
        if (!finished) {
            return snapshot_locked();
        }
    }

    std::lock_guard<std::mutex> tlock(thread_mutex_);
    join_finished_worker_locked();
    std::lock_guard<std::mutex> lock(mutex_);
    return snapshot_locked();
}

void NativeSession::clear_pyramids_locked(uint64_t new_generation) noexcept {
    pyramid_generation_ = new_generation;
    output_pyramid_.reset();
    output_pyramid_bytes_ = 0u;
    ref_lru_.clear();
    ref_index_.clear();
    ref_cache_bytes_ = 0u;
}

void NativeSession::evict_ref_pyramids_to_budget_locked(size_t reserve_bytes) noexcept {
    while (!ref_lru_.empty()
            && (output_pyramid_bytes_ + ref_cache_bytes_ + reserve_bytes > max_pyramid_cache_bytes_)) {
        const auto& oldest = ref_lru_.back();
        ref_cache_bytes_ = (ref_cache_bytes_ >= oldest.bytes) ? (ref_cache_bytes_ - oldest.bytes) : 0u;
        ref_index_.erase(oldest.frame_index);
        ref_lru_.pop_back();
    }
}

std::shared_ptr<const openfocus::canvas::DisplayPyramid> NativeSession::get_or_build_output_pyramid(
    int32_t num_threads
) {
    {
        std::lock_guard<std::mutex> plock(pyramid_mutex_);
        if (output_pyramid_) {
            return output_pyramid_;
        }
    }

    std::shared_ptr<const OutputBuffer> out;
    uint64_t gen = 0u;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!output_buffer_ || !output_buffer_->data) {
            throw std::invalid_argument("no completed render output available");
        }
        out = output_buffer_;
        gen = output_generation_;
    }

    auto built = build_rgb_pyramid(
        out->data.get(), out->width, out->height, out->bits_per_sample, num_threads);
    const size_t built_bytes = built->memory_bytes();

    {
        std::lock_guard<std::mutex> plock(pyramid_mutex_);
        if (pyramid_generation_ == gen && !output_pyramid_) {
            if (built_bytes <= max_pyramid_cache_bytes_) {
                evict_ref_pyramids_to_budget_locked(built_bytes);
                output_pyramid_ = built;
                output_pyramid_bytes_ = built_bytes;
            } else {
                // Output pyramid alone exceeds cache budget: evict all ref pyramids and
                // return the freshly built pyramid without caching it persistently.
                ref_lru_.clear();
                ref_index_.clear();
                ref_cache_bytes_ = 0u;
            }
        } else if (pyramid_generation_ == gen && output_pyramid_) {
            return output_pyramid_;
        }
    }
    return built;
}

std::shared_ptr<const openfocus::canvas::DisplayPyramid> NativeSession::get_or_build_ref_pyramid(
    size_t frame_index,
    int32_t num_threads
) {
    uint64_t expected_gen = 0u;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (frame_index >= stack_specs_.size()) {
            throw std::invalid_argument("frame_index out of range");
        }
        expected_gen = output_generation_;
    }

    {
        std::lock_guard<std::mutex> plock(pyramid_mutex_);
        if (pyramid_generation_ == expected_gen) {
            auto it = ref_index_.find(frame_index);
            if (it != ref_index_.end()) {
                ref_lru_.splice(ref_lru_.begin(), ref_lru_, it->second);
                return it->second->pyramid;
            }
        }
    }

    openfocus::TiffFrameSpec spec{};
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint16_t bps = 0u;
    std::array<double, 9> minv_frame{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    std::array<float, 3> gain_frame{1.0f, 1.0f, 1.0f};
    bool needs_warp = false;
    bool needs_gain = false;
    uint64_t gen = 0u;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (frame_index >= stack_specs_.size()) {
            throw std::invalid_argument("frame_index out of range");
        }
        spec = stack_specs_[frame_index];
        width = stack_width_;
        height = stack_height_;
        bps = stack_bps_;
        gen = output_generation_;
        if (output_buffer_
                && output_buffer_->minv.size() == stack_specs_.size() * 9u
                && output_buffer_->gains.size() == stack_specs_.size() * 3u) {
            std::memcpy(minv_frame.data(), output_buffer_->minv.data() + frame_index * 9u,
                        9u * sizeof(double));
            std::memcpy(gain_frame.data(), output_buffer_->gains.data() + frame_index * 3u,
                        3u * sizeof(float));
            needs_warp = !openfocus::is_identity_warp(
                minv_frame.data(), static_cast<int64_t>(height), static_cast<int64_t>(width),
                static_cast<int64_t>(height), static_cast<int64_t>(width));
            needs_gain = !openfocus::is_unit_gain(gain_frame.data());
        }
    }

    const int itemsize = static_cast<int>(bps / 8u);
    const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height)
        * 3u * static_cast<size_t>(itemsize);
    std::vector<uint8_t> raw_buf(frame_bytes);
    const int n_threads = resolve_threads(num_threads);

    if (!needs_warp && !needs_gain) {
        openfocus::read_rgb_tiff_into(
            spec, raw_buf.data(), frame_bytes, itemsize,
            static_cast<int64_t>(height), static_cast<int64_t>(width),
            n_threads, true);
    } else {
        std::vector<uint8_t> scratch;
        uint8_t* scratch_ptr = nullptr;
        if (needs_warp) {
            scratch.resize(frame_bytes);
            scratch_ptr = scratch.data();
        }
        const void* wtab = needs_warp
            ? openfocus::native_align::lanczos4_weight_table(itemsize)
            : nullptr;
        openfocus::produce_tiff_frame_into_slot(
            &spec, 0u, raw_buf.data(), scratch_ptr,
            itemsize,
            static_cast<int64_t>(height), static_cast<int64_t>(width),
            static_cast<int64_t>(height), static_cast<int64_t>(width),
            minv_frame.data(), gain_frame.data(), wtab, true, n_threads);
    }

    auto built = build_rgb_pyramid(raw_buf.data(), width, height, bps, num_threads);
    const size_t built_bytes = built->memory_bytes();

    {
        std::lock_guard<std::mutex> plock(pyramid_mutex_);
        if (pyramid_generation_ == gen) {
            auto existing = ref_index_.find(frame_index);
            if (existing != ref_index_.end()) {
                ref_lru_.splice(ref_lru_.begin(), ref_lru_, existing->second);
                return existing->second->pyramid;
            }
            if (output_pyramid_bytes_ + built_bytes <= max_pyramid_cache_bytes_) {
                evict_ref_pyramids_to_budget_locked(built_bytes);
                ref_lru_.push_front(RefPyramidEntry{frame_index, built, built_bytes});
                ref_index_[frame_index] = ref_lru_.begin();
                ref_cache_bytes_ += built_bytes;
            }
        }
    }
    return built;
}

void NativeSession::render_output_viewport_bgra(
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const openfocus::canvas::ViewportSpec& vp,
    int32_t num_threads
) {
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be >= 0");
    }
    auto pyr = get_or_build_output_pyramid(num_threads);
    openfocus::canvas::render_viewport_bgra(
        *pyr, out_bgra, vw, vh, out_stride_bytes, vp, num_threads);
}

void NativeSession::render_source_viewport_bgra(
    size_t frame_index,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const openfocus::canvas::ViewportSpec& vp,
    int32_t num_threads
) {
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be >= 0");
    }
    auto pyr = get_or_build_ref_pyramid(frame_index, num_threads);
    openfocus::canvas::render_viewport_bgra(
        *pyr, out_bgra, vw, vh, out_stride_bytes, vp, num_threads);
}

void NativeSession::render_wipe_viewport_bgra(
    size_t frame_index,
    uint8_t* out_bgra,
    int32_t vw,
    int32_t vh,
    int64_t out_stride_bytes,
    const openfocus::canvas::ViewportSpec& vp,
    const openfocus::canvas::WipeSpec& wipe,
    int32_t num_threads
) {
    if (num_threads < 0) {
        throw std::invalid_argument("num_threads must be >= 0");
    }
    auto output_pyr = get_or_build_output_pyramid(num_threads);
    auto ref_pyr = get_or_build_ref_pyramid(frame_index, num_threads);
    openfocus::canvas::render_wipe_viewport_bgra(
        *ref_pyr, *output_pyr, out_bgra, vw, vh, out_stride_bytes, vp, wipe, num_threads);
}

void NativeSession::set_output_calibration_um(double um_per_px) {
    if (!std::isfinite(um_per_px) || um_per_px < 0.0 || (um_per_px > 0.0 && (um_per_px < 1e-4 || um_per_px > 1e3))) throw std::invalid_argument("calibration must be 0 or within 1e-4..1e3 um/px");
    std::lock_guard<std::mutex> lock(mutex_); output_calibration_um_per_pixel_ = um_per_px;
}
double NativeSession::output_calibration_um() const { std::lock_guard<std::mutex> lock(mutex_); return output_calibration_um_per_pixel_; }

void NativeSession::export_output_tiff(const std::string& output_path) const {
    if (output_path.empty()) {
        throw std::invalid_argument("output_path must be a non-empty string");
    }
    std::shared_ptr<const OutputBuffer> out;
    double calibration_um = 0.0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!output_buffer_ || !output_buffer_->data) {
            throw std::invalid_argument("no completed render output available to export");
        }
        out = output_buffer_;
        calibration_um = output_calibration_um_per_pixel_;
    }

    const std::string sw_tag = std::string("OpenFocus ") + OPENFOCUS_NATIVE_VERSION;
    try {
        openfocus::native_cli::write_rgb_tiff_atomic(
            output_path,
            out->data.get(),
            out->width,
            out->height,
            out->bits_per_sample,
            sw_tag,
            0u,
            calibration_um);
    } catch (const std::runtime_error& exc) {
        throw IoError(exc.what());
    }
}

void NativeSession::export_output_region_tiff(
    const std::string& output_path, int32_t x, int32_t y, int32_t width, int32_t height) const {
    export_output_region(output_path, x, y, width, height, false);
}

void NativeSession::export_output_region_png(
    const std::string& output_path, int32_t x, int32_t y, int32_t width, int32_t height) const {
    export_output_region(output_path, x, y, width, height, true);
}

void NativeSession::export_output_region(
    const std::string& output_path, int32_t x, int32_t y, int32_t width, int32_t height,
    bool as_png) const {
    if (output_path.empty()) {
        throw std::invalid_argument("output_path must be a non-empty string");
    }
    if (x < 0 || y < 0 || width <= 0 || height <= 0) {
        throw std::invalid_argument("output region must have non-negative origin and positive dimensions");
    }
    std::shared_ptr<const OutputBuffer> out;
    double calibration_um = 0.0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!output_buffer_ || !output_buffer_->data) {
            throw std::invalid_argument("no completed render output available to export");
        }
        out = output_buffer_;
        calibration_um = output_calibration_um_per_pixel_;
    }
    if (static_cast<uint64_t>(x) + static_cast<uint64_t>(width) > out->width
            || static_cast<uint64_t>(y) + static_cast<uint64_t>(height) > out->height) {
        throw std::invalid_argument("output region exceeds completed output bounds");
    }
    const size_t bytes_per_pixel = out->bits_per_sample == 16u ? 6u : 3u;
    const size_t src_stride = out->row_stride_bytes != 0u
        ? out->row_stride_bytes : static_cast<size_t>(out->width) * bytes_per_pixel;
    const uint8_t* first_pixel = out->data.get()
        + static_cast<size_t>(y) * src_stride
        + static_cast<size_t>(x) * bytes_per_pixel;
    try {
        if (as_png) {
            openfocus::native_cli::write_rgb_png_atomic(
                output_path, first_pixel, static_cast<uint32_t>(width),
                static_cast<uint32_t>(height), out->bits_per_sample, src_stride);
        } else {
            const std::string sw_tag = std::string("OpenFocus ") + OPENFOCUS_NATIVE_VERSION;
            openfocus::native_cli::write_rgb_tiff_atomic(
                output_path, first_pixel, static_cast<uint32_t>(width),
                static_cast<uint32_t>(height), out->bits_per_sample, sw_tag, src_stride,
                calibration_um);
        }
    } catch (const std::runtime_error& exc) {
        throw IoError(exc.what());
    }
}

void NativeSession::export_output_png(const std::string& output_path) const {
    if (output_path.empty()) {
        throw std::invalid_argument("output_path must be a non-empty string");
    }
    std::shared_ptr<const OutputBuffer> out;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!output_buffer_ || !output_buffer_->data) {
            throw std::invalid_argument("no completed render output available to export");
        }
        out = output_buffer_;
    }
    try {
        openfocus::native_cli::write_rgb_png_atomic(
            output_path,
            out->data.get(),
            out->width,
            out->height,
            out->bits_per_sample);
    } catch (const std::runtime_error& exc) {
        throw IoError(exc.what());
    }
}

FuseOptions NativeSession::project_options() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return project_options_;
}

size_t NativeSession::pyramid_cache_bytes() const noexcept {
    std::lock_guard<std::mutex> plock(pyramid_mutex_);
    return output_pyramid_bytes_ + ref_cache_bytes_;
}

}  // namespace session
}  // namespace openfocus
