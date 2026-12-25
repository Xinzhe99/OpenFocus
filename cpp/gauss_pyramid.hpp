#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace openfocus {

struct GaussAxisPlan {
    int64_t in_len = 0;
    int64_t out_len = 0;
    int32_t max_taps = 0;
    std::vector<int32_t> indices;  // out_len * max_taps
    std::vector<float> weights;    // out_len * max_taps
};

std::vector<std::pair<int64_t, int64_t>> gauss_pyramid_dims(int64_t height, int64_t width, int64_t min_size);

GaussAxisPlan make_gauss_axis_plan(int64_t in_len, int64_t out_len, bool corner_aligned = false);
GaussAxisPlan make_bilinear_axis_plan(int64_t in_len, int64_t out_len);

void gauss_resample_u16(
    const uint16_t* src, int64_t sh, int64_t sw, int64_t channels,
    uint16_t* dst, int64_t dh, int64_t dw,
    const GaussAxisPlan& v_plan, const GaussAxisPlan& h_plan,
    std::vector<float>& tmp_vert, int num_threads
);

void gauss_resample_f32(
    const float* src, int64_t sh, int64_t sw, int64_t channels,
    float* dst, int64_t dh, int64_t dw,
    const GaussAxisPlan& v_plan, const GaussAxisPlan& h_plan,
    std::vector<float>& tmp_vert, int num_threads
);

void gauss_resample_u16_to_f32(
    const uint16_t* src, int64_t sh, int64_t sw, int64_t channels,
    float* dst, int64_t dh, int64_t dw,
    const GaussAxisPlan& v_plan, const GaussAxisPlan& h_plan,
    std::vector<float>& tmp_vert, int num_threads
);

// Streaming O(1)-memory accumulator for multi-scale power-law gamma pyramid fusion (OpenFocus C).
class OpenFocusCGammaSession {
public:
    OpenFocusCGammaSession(int64_t height, int64_t width, int64_t channels,
                           double smoothing, bool track_winner, int num_threads,
                           bool is_8bit = true);

    void process_frame(const ArrayView& frame, int64_t frame_index, int num_threads);
    void finalize(const ArrayView& out, bool is_u8, int num_threads);
    const std::vector<uint16_t>& winner() const { return winner_; }
    int64_t height() const { return height_; }
    int64_t width() const { return width_; }
    int64_t channels() const { return channels_; }
    void release();

private:
    int64_t height_ = 0;
    int64_t width_ = 0;
    int64_t channels_ = 0;
    bool track_winner_ = false;
    bool is_8bit_ = true;
    std::vector<std::pair<int64_t, int64_t>> dims_;
    std::vector<GaussAxisPlan> down_v_, down_h_, up_v_, up_h_;
    std::vector<std::vector<float>> curves_;
    std::vector<std::vector<float>> accum_;        // per level: H_l * W_l * (C + 1)
    std::vector<std::vector<float>> max_diff_;     // per level (0..nlev-2): H_l * W_l
    std::vector<uint16_t> winner_;             // optional level-0 winner index
    std::vector<uint16_t> cur_raw_, next_raw_;
    std::vector<float> up_f32_;
    std::vector<float> tmp_vert_;
};

// Streaming O(1)-memory accumulator for multi-scale depth-map pyramid merge (OpenFocus B).
class OpenFocusBPyramidSession {
public:
    OpenFocusBPyramidSession(int64_t height, int64_t width, int64_t channels,
                             const uint16_t* depth, int64_t frame_count, int num_threads,
                             bool is_8bit = true);

    void merge_frame(const ArrayView& frame, int64_t frame_index, int num_threads);
    void finalize(const ArrayView& out, bool is_u8, int num_threads);
    void release();

private:
    int64_t height_ = 0;
    int64_t width_ = 0;
    int64_t channels_ = 0;
    int64_t frame_count_ = 0;
    int64_t step_ = 0;
    bool is_8bit_ = true;
    std::vector<std::pair<int64_t, int64_t>> dims_;
    std::vector<GaussAxisPlan> down_v_, down_h_, up_v_, up_h_;
    std::vector<std::vector<uint16_t>> depth_pyr_;
    std::vector<std::vector<uint16_t>> merged_;
    std::vector<uint16_t> cur_raw_, next_raw_, up_raw_, detail_buf_;
    std::vector<float> up_f32_;
    std::vector<float> tmp_vert_;
};

}  // namespace openfocus
