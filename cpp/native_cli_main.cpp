#include "async_pipeline.hpp"
#include "gpu_opencl_runtime.hpp"
#include "native_ecc_align.hpp"
#include "native_exposure.hpp"
#include "native_openfocus_align.hpp"
#include "native_tiff_io.hpp"
#include "openfocus_a_weber.hpp"
#include "openfocus_ab.hpp"
#include "openfocus_c.hpp"
#include "openfocus_pipeline.hpp"
#include "simd_dispatch.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#else
#include <sys/resource.h>
#endif

#ifndef OPENFOCUS_NATIVE_VERSION
#define OPENFOCUS_NATIVE_VERSION "0.0.0"
#endif

namespace {

constexpr int kExitOk = 0;
constexpr int kExitError = 1;
constexpr int kExitUsage = 2;

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) noexcept {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

uint64_t peak_rss_bytes() noexcept {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.PeakWorkingSetSize);
    }
    return 0u;
#else
#if defined(__linux__)
    // /proc/self/status VmHWM reflects only the exec'd process image, whereas
    // getrusage().ru_maxrss inherits the parent's peak RSS across fork()+exec().
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmHWM:", 0u) == 0u) {
            std::istringstream iss(line.substr(6u));
            uint64_t kib = 0u;
            if (iss >> kib && kib > 0u) {
                return kib * 1024u;
            }
            break;
        }
    }
#endif
    struct rusage ru{};
    if (::getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0u;
    }
#if defined(__APPLE__)
    return static_cast<uint64_t>(ru.ru_maxrss);
#else
    return static_cast<uint64_t>(ru.ru_maxrss) * 1024u;
#endif
#endif
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8u);
    for (unsigned char ch : input) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return s;
}

bool is_ascii_digit(char ch) noexcept {
    return ch >= '0' && ch <= '9';
}

char lower_ascii_char(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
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

bool is_tiff_extension(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().u8string());
    return ext == ".tif" || ext == ".tiff";
}

std::string output_format_from_extension(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().u8string());
    if (ext == ".png") {
        return "png";
    }
    if (ext == ".tif" || ext == ".tiff" || ext.empty()) {
        return "tiff";
    }
    throw std::invalid_argument(
        "unsupported output extension '" + ext + "' (expected .tif, .tiff, or .png; use --format to override)");
}

std::vector<std::string> expand_input_paths(const std::vector<std::string>& raw_inputs,
                                            size_t max_files = 0) {
    auto too_many = [&]() {
        throw std::runtime_error(
            "input expands to more than " + std::to_string(max_files) + " files");
    };
    if (max_files > 0u && raw_inputs.size() > max_files) {
        too_many();
    }
    std::vector<std::string> expanded;
    expanded.reserve(raw_inputs.size());
    for (const std::string& arg : raw_inputs) {
        std::error_code ec;
        const std::filesystem::path p = std::filesystem::u8path(arg);
        if (std::filesystem::is_directory(p, ec) && !ec) {
            std::vector<std::pair<std::string, std::string>> entries;
            std::filesystem::directory_iterator it(p, ec);
            if (ec) {
                throw std::runtime_error("cannot read directory '" + arg + "': " + ec.message());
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
                if (max_files > 0u && expanded.size() + entries.size() >= max_files) {
                    too_many();
                }
                entries.emplace_back(fname, ep.u8string());
            }
            if (entries.empty()) {
                throw std::runtime_error("no .tif/.tiff files found in directory '" + arg + "'");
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
            if (max_files > 0u && expanded.size() >= max_files) {
                too_many();
            }
            expanded.push_back(arg);
        }
    }
    return expanded;
}

bool parse_int_arg(const std::string& text, int& out) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    const long val = std::strtol(text.c_str(), &end, 10);
    if (end == text.c_str() || *end != '\0'
            || val < std::numeric_limits<int>::min()
            || val > std::numeric_limits<int>::max()) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

bool parse_double_arg(const std::string& text, double& out) {
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    const double val = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

// Automatic selection follows the shared pool cap for A; B's frame pipeline
// settles at a lower cap. C benefits from the cap up to 4K-class frames but
// scales better with all hardware threads on 8K-class frames.
constexpr int kAutoThreadsOpenFocusB = 16;
constexpr int64_t kAutoThreadsCapMaxPixels = 12'000'000;

int resolve_threads(int requested, std::string_view method = {}, int64_t pixels = 0) noexcept {
    if (requested > 0) {
        return requested;
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    const int available = hw > 0u ? static_cast<int>(hw) : 4;
    if (method == "b") {
        return std::min(available, kAutoThreadsOpenFocusB);
    }
    if (method == "c" && pixels > kAutoThreadsCapMaxPixels) {
        return available;
    }
    return std::min(available, openfocus::kMaxAutoPoolThreads);
}

constexpr size_t kMaxInspectFiles = 65536u;

bool argv_wants_json(const std::vector<std::string>& args) noexcept {
    for (const std::string& arg : args) {
        if (arg == "--") {
            break;
        }
        if (arg == "--json") {
            return true;
        }
    }
    return false;
}

void emit_cli_json_error(const std::string& command, int exit_code,
                         const std::string& code, const std::string& message) {
    std::cout << "{\"schema\":\"openfocus/error/1\",\"ok\":false,\"exit_code\":"
              << exit_code << ",\"error\":{\"code\":\"" << json_escape(code)
              << "\",\"message\":\"" << json_escape(message) << "\"},\"command\":\""
              << json_escape(command) << "\"}\n";
}

const char* simd_name() noexcept {
    return openfocus::simd::use_avx512() ? "AVX-512"
        : openfocus::simd::use_avx2() ? "AVX2"
        : openfocus::simd::use_neon() ? "NEON"
        : "Scalar";
}

const char* platform_name() noexcept {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__linux__)
    return "linux";
#else
    return "unknown";
#endif
}

const char* machine_name() noexcept {
#if defined(_M_X64) || defined(__x86_64__)
    return "x86_64";
#elif defined(_M_ARM64) || defined(__aarch64__)
    return "arm64";
#else
    return "unknown";
#endif
}

std::string tiff_dtype_name(const openfocus::native_cli::TiffImageInfo& info) {
    const char* prefix = info.sample_format == 2u ? "int"
        : info.sample_format == 3u ? "float"
        : "uint";
    return std::string(prefix) + std::to_string(info.bits_per_sample);
}

struct RamSnapshot {
    uint64_t total_bytes = 0;
    uint64_t available_bytes = 0;
};

RamSnapshot query_ram() noexcept {
    RamSnapshot ram{};
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        ram.total_bytes = status.ullTotalPhys;
        ram.available_bytes = status.ullAvailPhys;
    }
#elif defined(__linux__)
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    uint64_t total_kib = 0;
    uint64_t available_kib = 0;
    while (std::getline(meminfo, line)) {
        auto read_kib = [&](const char* key, uint64_t& out) {
            const size_t key_len = std::strlen(key);
            if (line.compare(0u, key_len, key) == 0) {
                std::istringstream iss(line.substr(key_len));
                iss >> out;
                return true;
            }
            return false;
        };
        if (read_kib("MemTotal:", total_kib)) {
            continue;
        }
        if (read_kib("MemAvailable:", available_kib)) {
            continue;
        }
        if (total_kib > 0u && available_kib > 0u) {
            break;
        }
    }
    if (total_kib > 0u) {
        ram.total_bytes = total_kib * 1024u;
        ram.available_bytes = available_kib * 1024u;
    }
#endif
    return ram;
}

struct RingPlan {
    size_t num_slots = 2;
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
    std::vector<uint8_t>& out_u8,
    std::vector<uint16_t>& out_u16
) {
    const size_t count = specs.size();
    if (count < 2u || count > 65536u) {
        throw std::invalid_argument("OpenFocus B requires between 2 and 65536 frames");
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
        };
        const auto never_cancel = [](size_t) { return false; };
        openfocus::run_ordered_ring_pipeline_with_worker(
            ring, count, conf.producer_workers, produce_depth, consume_depth, never_cancel);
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
    std::vector<uint16_t> accumulator(rgb_elems, 0u);
    const openfocus::ArrayView acc_view = make_3d_view(
        accumulator.data(), height, width, 2, false, false);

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
        };
        const auto never_cancel = [](size_t) { return false; };
        openfocus::run_ordered_ring_pipeline_with_worker(
            ring, active_frames.size(), merge_conf.producer_workers,
            produce_merge, consume_merge, never_cancel);
    }

    if (itemsize == 1) {
        out_u8.resize(rgb_elems);
        const openfocus::ArrayView out_view = make_3d_view(
            out_u8.data(), height, width, 1, false, false);
        openfocus::of_output_codes_parallel_cpp(
            acc_view, out_view, true, false, static_cast<float>(255.0 / 65535.0), n_threads);
    } else {
        out_u16 = std::move(accumulator);
    }
}

void print_help() {
    std::cout
        << "openfocus-native " << OPENFOCUS_NATIVE_VERSION
        << " — standalone pure-C++17 focus-stacking CLI\n\n"
        << "Usage:\n"
        << "  openfocus-native --version | --help\n"
        << "  openfocus-native devices [--json]\n"
        << "  openfocus-native info [--json] <file.tif|dir> [file2.tif ...]\n"
        << "  openfocus-native inspect [--json] <file.tif|dir> [file2.tif ...]\n"
        << "  openfocus-native doctor [--json]\n"
        << "  openfocus-native fuse [options] --output <out.tif|out.png> <frame1.tif ... | dir>\n\n"
        << "Fuse options:\n"
        << "  -m, --method <a|b|c>             Fusion method: a (OpenFocus A), b (OpenFocus B), c (OpenFocus C)\n"
        << "                                   (default: b)\n"
        << "      --align <none|ecc|openfocus> Pre-fusion alignment mode (default: none)\n"
        << "      --exposure                   Match frame exposure (scalar intensity) to middle reference frame\n"
        << "      --exposure-rgb               Match per-channel RGB exposure to middle reference frame\n"
        << "  -o, --output <path>              Output RGB TIFF or PNG file path (required; written atomically)\n"
        << "      --format <tif|tiff|png>      Output format (default: inferred from --output extension; TIFF if none)\n"
        << "  -r, --radius <N>                 Focus radius for methods a/b (1..50, default: 8)\n"
        << "  -s, --smoothing <N>              Smoothing level for methods a/b/c (default: 4.0)\n"
        << "      --feather <N>                Transition feather for method b (0..10, default: 3)\n"
        << "  -t, --threads <N>                Worker thread cap (0 = automatic: 32, B 16; C uncapped >12 MP)\n"
        << "      --json                       Emit structured JSON summary to stdout\n"
        << "      --benchmark                  Include stage timings, throughput, and peak RSS\n";
}

void print_info_json(const openfocus::native_cli::TiffImageInfo& info) {
    std::string reason;
    const bool streamable = openfocus::native_cli::is_streamable_tiff(info, &reason);
    std::cout << "{"
              << "\"path\":\"" << json_escape(info.path) << "\","
              << "\"width\":" << info.width << ","
              << "\"height\":" << info.height << ","
              << "\"bits_per_sample\":" << info.bits_per_sample << ","
              << "\"channels\":" << info.samples_per_pixel << ","
              << "\"photometric\":\"" << openfocus::native_cli::photometric_name(info.photometric) << "\","
              << "\"compression\":\"" << openfocus::native_cli::compression_name(info.compression) << "\","
              << "\"compression_code\":" << info.compression << ","
              << "\"planar_config\":" << info.planar_config << ","
              << "\"predictor\":" << info.predictor << ","
              << "\"sample_format\":\"" << openfocus::native_cli::sample_format_name(info.sample_format) << "\","
              << "\"orientation\":" << info.orientation << ","
              << "\"endian\":\"" << (info.big_endian ? "big" : "little") << "\","
              << "\"bigtiff\":" << (info.is_bigtiff ? "true" : "false") << ","
              << "\"tiled\":" << (info.is_tiled ? "true" : "false") << ","
              << "\"multi_page\":" << (info.multi_page ? "true" : "false") << ","
              << "\"rows_per_strip\":" << info.rows_per_strip << ","
              << "\"strip_count\":" << info.strip_offsets.size() << ","
              << "\"total_strip_bytes\":" << info.total_strip_bytes << ","
              << "\"file_size\":" << info.file_size << ","
              << "\"streamable\":" << (streamable ? "true" : "false");
    if (!streamable) {
        std::cout << ",\"streamable_reason\":\"" << json_escape(reason) << "\"";
    }
    std::cout << "}";
}

void print_info_human(const openfocus::native_cli::TiffImageInfo& info) {
    std::string reason;
    const bool streamable = openfocus::native_cli::is_streamable_tiff(info, &reason);
    std::cout << "file: " << info.path << "\n"
              << "  dimensions:     " << info.width << " x " << info.height << "\n"
              << "  bit_depth:      " << info.bits_per_sample << "-bit ("
              << openfocus::native_cli::sample_format_name(info.sample_format) << ")\n"
              << "  channels:       " << info.samples_per_pixel << " ("
              << openfocus::native_cli::photometric_name(info.photometric) << ", "
              << (info.planar_config == 1u ? "chunky" : "planar") << ")\n"
              << "  compression:    " << openfocus::native_cli::compression_name(info.compression)
              << " (" << info.compression << ")\n"
              << "  orientation:    " << info.orientation << "\n"
              << "  endian:         " << (info.big_endian ? "big" : "little")
              << (info.is_bigtiff ? " (BigTIFF)" : " (Classic TIFF)") << "\n"
              << "  layout:         " << (info.is_tiled ? "tiled" : "strips")
              << " (strips=" << info.strip_offsets.size()
              << ", rows_per_strip=" << info.rows_per_strip
              << ", strip_bytes=" << info.total_strip_bytes << ")\n"
              << "  file_size:      " << info.file_size << " bytes\n"
              << "  streamable:     " << (streamable ? "yes" : ("no (" + reason + ")")) << "\n";
}

int run_info(const std::vector<std::string>& args) {
    bool json_mode = false;
    bool end_of_opts = false;
    std::vector<std::string> raw_files;
    for (const std::string& arg : args) {
        if (!end_of_opts && arg == "--") {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts && (arg == "-h" || arg == "--help")) {
            std::cout << "Usage: openfocus-native info [--json] <file.tif|dir> [file2.tif ...]\n";
            return kExitOk;
        }
        if (!end_of_opts && arg == "--json") {
            json_mode = true;
            continue;
        }
        if (!end_of_opts && !arg.empty() && arg[0] == '-') {
            std::cerr << "error: unknown option for info: " << arg << "\n";
            return kExitUsage;
        }
        raw_files.push_back(arg);
    }
    if (raw_files.empty()) {
        std::cerr << "error: info requires at least one TIFF file or directory path\n";
        return kExitUsage;
    }

    const std::vector<std::string> files = expand_input_paths(raw_files);
    std::vector<openfocus::native_cli::TiffImageInfo> infos;
    infos.reserve(files.size());
    for (const std::string& file : files) {
        infos.push_back(openfocus::native_cli::inspect_tiff(file));
    }

    if (json_mode) {
        if (infos.size() == 1u) {
            print_info_json(infos[0]);
            std::cout << "\n";
        } else {
            std::cout << "[";
            for (size_t i = 0; i < infos.size(); ++i) {
                if (i > 0u) {
                    std::cout << ",";
                }
                print_info_json(infos[i]);
            }
            std::cout << "]\n";
        }
    } else {
        for (const auto& info : infos) {
            print_info_human(info);
        }
    }
    return kExitOk;
}

int run_inspect(const std::vector<std::string>& args) {
    bool json_mode = argv_wants_json(args);
    bool end_of_opts = false;
    std::vector<std::string> raw_inputs;
    auto fail_usage = [&](const std::string& message) {
        if (json_mode) {
            emit_cli_json_error("inspect", kExitUsage, "usage_error", message);
        } else {
            std::cerr << "error: " << message << "\n";
        }
        return kExitUsage;
    };
    for (const std::string& arg : args) {
        if (!end_of_opts && arg == "--") {
            end_of_opts = true;
            continue;
        }
        if (!end_of_opts && (arg == "-h" || arg == "--help")) {
            std::cout << "Usage: openfocus-native inspect [--json] <file.tif|dir> [file2.tif ...]\n";
            return kExitOk;
        }
        if (!end_of_opts && arg == "--json") {
            json_mode = true;
            continue;
        }
        if (!end_of_opts && !arg.empty() && arg[0] == '-') {
            return fail_usage("unknown option for inspect: " + arg);
        }
        raw_inputs.push_back(arg);
    }
    if (raw_inputs.empty()) {
        return fail_usage("inspect requires at least one TIFF file or directory path");
    }

    try {
        std::error_code ec;
        const bool single_dir = raw_inputs.size() == 1u
            && std::filesystem::is_directory(std::filesystem::u8path(raw_inputs[0]), ec) && !ec;
        const std::string input_kind = single_dir ? "folder" : "files";
        const std::string frame_order = single_dir ? "name" : "explicit";
        const std::vector<std::string> files = expand_input_paths(raw_inputs, kMaxInspectFiles);

        std::vector<std::pair<uint32_t, uint32_t>> sizes;
        std::vector<std::string> dtypes;
        std::vector<uint16_t> channels;
        sizes.reserve(files.size());
        dtypes.reserve(files.size());
        channels.reserve(files.size());
        size_t streamable_count = 0u;
        size_t multi_page_count = 0u;
        openfocus::native_cli::TiffImageInfo first{};
        for (size_t i = 0u; i < files.size(); ++i) {
            const auto info = openfocus::native_cli::inspect_tiff(files[i]);
            if (i == 0u) {
                first = info;
            }
            sizes.emplace_back(
                openfocus::native_cli::tiff_oriented_height(info),
                openfocus::native_cli::tiff_oriented_width(info));
            dtypes.push_back(tiff_dtype_name(info));
            channels.push_back(info.samples_per_pixel);
            if (info.multi_page) {
                ++multi_page_count;
            }
            if (openfocus::native_cli::is_streamable_tiff(info)) {
                ++streamable_count;
            }
        }

        auto sort_unique = [](auto& values) {
            std::sort(values.begin(), values.end());
            values.erase(std::unique(values.begin(), values.end()), values.end());
        };
        sort_unique(sizes);
        sort_unique(dtypes);
        sort_unique(channels);
        const bool uniform_size = sizes.size() == 1u;
        const bool has_alpha = std::find(channels.begin(), channels.end(), uint16_t{4})
            != channels.end();
        const std::string dtype = tiff_dtype_name(first);

        std::vector<std::string> notes;
        if (!uniform_size) {
            notes.emplace_back(
                "Mixed frame dimensions detected; openfocus-native fuse requires uniform frame dimensions.");
        }
        if (streamable_count < files.size()) {
            notes.emplace_back(
                std::to_string(files.size() - streamable_count)
                + " file(s) are not directly streamable by openfocus-native fuse; run info for per-file reasons.");
        }

        if (json_mode) {
            std::cout << "{\"schema\":\"openfocus-native/inspect/1\",\"ok\":true,"
                      << "\"input_kind\":\"" << input_kind << "\","
                      << "\"inputs\":[";
            for (size_t i = 0u; i < raw_inputs.size(); ++i) {
                if (i > 0u) {
                    std::cout << ",";
                }
                std::cout << "\"" << json_escape(raw_inputs[i]) << "\"";
            }
            std::cout << "],"
                      << "\"file_count\":" << files.size() << ","
                      << "\"frame_count\":" << files.size() << ","
                      << "\"frame_order\":\"" << frame_order << "\","
                      << "\"width\":" << openfocus::native_cli::tiff_oriented_width(first) << ","
                      << "\"height\":" << openfocus::native_cli::tiff_oriented_height(first) << ","
                      << "\"uniform_size\":" << (uniform_size ? "true" : "false") << ","
                      << "\"unique_sizes\":[";
            for (size_t i = 0u; i < sizes.size(); ++i) {
                if (i > 0u) {
                    std::cout << ",";
                }
                std::cout << "{\"height\":" << sizes[i].first
                          << ",\"width\":" << sizes[i].second << "}";
            }
            std::cout << "],"
                      << "\"dtype\":\"" << dtype << "\","
                      << "\"dtypes\":[";
            for (size_t i = 0u; i < dtypes.size(); ++i) {
                if (i > 0u) {
                    std::cout << ",";
                }
                std::cout << "\"" << json_escape(dtypes[i]) << "\"";
            }
            std::cout << "],"
                      << "\"bit_depth\":" << first.bits_per_sample << ","
                      << "\"channels\":[";
            for (size_t i = 0u; i < channels.size(); ++i) {
                if (i > 0u) {
                    std::cout << ",";
                }
                std::cout << channels[i];
            }
            std::cout << "],"
                      << "\"has_alpha\":" << (has_alpha ? "true" : "false") << ","
                      << "\"raw_file_count\":0,"
                      << "\"multi_page_file_count\":" << multi_page_count << ","
                      << "\"streamable_count\":" << streamable_count << ","
                      << "\"storage_estimate\":null,"
                      << "\"recommendation\":{\"method\":\"b\",\"align\":\"none\",\"notes\":[";
            for (size_t i = 0u; i < notes.size(); ++i) {
                if (i > 0u) {
                    std::cout << ",";
                }
                std::cout << "\"" << json_escape(notes[i]) << "\"";
            }
            std::cout << "]}}\n";
        } else {
            std::cout << "Stack:       " << input_kind << " (" << files.size() << " frames, "
                      << files.size() << " files)\n"
                      << "Geometry:    " << openfocus::native_cli::tiff_oriented_width(first)
                      << "x" << openfocus::native_cli::tiff_oriented_height(first)
                      << " (" << (uniform_size ? "uniform" : "mixed") << "), "
                      << first.bits_per_sample << "-bit (" << dtype << "), channels=[";
            for (size_t i = 0u; i < channels.size(); ++i) {
                if (i > 0u) {
                    std::cout << ", ";
                }
                std::cout << channels[i];
            }
            std::cout << "]\n"
                      << "Order / RAW: " << frame_order << " | RAW files: 0 | Alpha: "
                      << (has_alpha ? "yes" : "no") << "\n"
                      << "Native:      header-only IFD0 scan; " << streamable_count << "/"
                      << files.size() << " streamable";
            if (multi_page_count > 0u) {
                std::cout << ", " << multi_page_count << " multi-page file(s)";
            }
            std::cout << "\n";
            for (const std::string& note : notes) {
                std::cout << "Note:        " << note << "\n";
            }
        }
        return kExitOk;
    } catch (const std::exception& exc) {
        if (json_mode) {
            emit_cli_json_error("inspect", kExitError, "processing_error", exc.what());
        } else {
            std::cerr << "error: " << exc.what() << "\n";
        }
        return kExitError;
    }
}

int run_doctor(const std::vector<std::string>& args) {
    bool json_mode = argv_wants_json(args);
    auto fail_usage = [&](const std::string& message) {
        if (json_mode) {
            emit_cli_json_error("doctor", kExitUsage, "usage_error", message);
        } else {
            std::cerr << "error: " << message << "\n";
        }
        return kExitUsage;
    };
    for (const std::string& arg : args) {
        if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: openfocus-native doctor [--json]\n";
            return kExitOk;
        }
        if (arg == "--json") {
            json_mode = true;
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            return fail_usage("unknown option for doctor: " + arg);
        }
        return fail_usage("unexpected positional argument for doctor: " + arg);
    }

    try {
        const auto devices = openfocus::of_gpu_discover_devices();
        const bool ocl_available = !devices.empty();
        size_t gpu_count = 0u;
        for (const auto& dev : devices) {
            if (dev.device_type == openfocus::gpu::DeviceType::GPU) {
                ++gpu_count;
            }
        }
        const unsigned int hw_threads = std::thread::hardware_concurrency();
        const int cpu_count = hw_threads > 0u ? static_cast<int>(hw_threads) : 1;
        const int auto_threads = resolve_threads(0);
        const RamSnapshot ram = query_ram();
        const bool has_ram = ram.total_bytes > 0u;
        const uint64_t available_bytes = std::min(ram.available_bytes, ram.total_bytes);
        const double percent_used = has_ram
            ? 100.0 * static_cast<double>(ram.total_bytes - available_bytes)
                / static_cast<double>(ram.total_bytes)
            : 0.0;
        const uint64_t total_mb = ram.total_bytes / (1024u * 1024u);
        const uint64_t available_mb = available_bytes / (1024u * 1024u);

        if (json_mode) {
            std::ostringstream pct_stream;
            pct_stream.setf(std::ios::fixed);
            pct_stream.precision(1);
            pct_stream << percent_used;
            std::cout << "{\"schema\":\"openfocus-native/doctor/1\",\"ok\":true,"
                      << "\"version\":\"" << json_escape(OPENFOCUS_NATIVE_VERSION) << "\","
                      << "\"platform\":\"" << platform_name() << "\","
                      << "\"machine\":\"" << machine_name() << "\","
                      << "\"cpu_count\":" << cpu_count << ","
                      << "\"cpu\":{\"simd\":\"" << simd_name() << "\","
                      << "\"threads\":" << auto_threads << "},"
                      << "\"ram\":{";
            if (has_ram) {
                std::cout << "\"total_mb\":" << total_mb << ","
                          << "\"available_mb\":" << available_mb << ","
                          << "\"percent_used\":" << pct_stream.str();
            }
            std::cout << "},"
                      << "\"native_extension\":{\"available\":true,"
                      << "\"simd\":\"" << simd_name() << "\"},"
                      << "\"opencl\":{\"available\":" << (ocl_available ? "true" : "false")
                      << ",\"device_count\":" << devices.size()
                      << ",\"gpu_devices\":[";
            bool first_gpu = true;
            for (const auto& dev : devices) {
                if (dev.device_type != openfocus::gpu::DeviceType::GPU) {
                    continue;
                }
                if (!first_gpu) {
                    std::cout << ",";
                }
                first_gpu = false;
                std::cout << "{\"platform\":\"" << json_escape(dev.platform_name)
                          << "\",\"name\":\"" << json_escape(dev.device_name)
                          << "\",\"vram_mb\":"
                          << (dev.global_mem_bytes / (1024u * 1024u)) << "}";
            }
            std::cout << "]}}\n";
        } else {
            std::cout << "OpenFocus " << OPENFOCUS_NATIVE_VERSION
                      << " | standalone native C++17 CLI | " << platform_name()
                      << " (" << machine_name() << ", " << cpu_count << " CPUs)\n";
            if (has_ram) {
                std::cout << "[OK]   RAM: " << available_mb << " MB free / " << total_mb
                          << " MB total (" << static_cast<unsigned int>(percent_used + 0.5)
                          << "% used)\n";
            } else {
                std::cout << "[INFO] RAM: unavailable on this platform\n";
            }
            std::cout << "[OK]   Native C++17 kernels: built-in (" << simd_name()
                      << ", " << auto_threads << " auto threads)\n";
            if (gpu_count > 0u) {
                std::cout << "[OK]   OpenCL GPU: ";
                bool first_gpu = true;
                for (const auto& dev : devices) {
                    if (dev.device_type != openfocus::gpu::DeviceType::GPU) {
                        continue;
                    }
                    if (!first_gpu) {
                        std::cout << ", ";
                    }
                    first_gpu = false;
                    std::cout << dev.device_name << " ("
                              << (dev.global_mem_bytes / (1024u * 1024u)) << " MB)";
                }
                std::cout << "\n";
            } else {
                std::cout << "[INFO] OpenCL GPU: none (CPU mode active)\n";
            }
            std::cout << "[INFO] Python dependencies: none (standalone native binary)\n";
        }
        return kExitOk;
    } catch (const std::exception& exc) {
        if (json_mode) {
            emit_cli_json_error("doctor", kExitError, "processing_error", exc.what());
        } else {
            std::cerr << "error: " << exc.what() << "\n";
        }
        return kExitError;
    }
}

int run_fuse(const std::vector<std::string>& args) {
    std::string method = "b";
    std::string align_mode = "none";
    bool match_exposure = false;
    bool match_exposure_rgb = false;
    std::string output_path;
    std::string format_arg;
    int radius = 8;
    double smoothing = 4.0;
    int feather = 3;
    int threads_arg = 0;
    bool json_mode = false;
    bool benchmark = false;
    bool end_of_opts = false;
    std::vector<std::string> raw_inputs;

    auto require_value = [&](size_t& i, const std::string& flag) -> std::string {
        if (i + 1u >= args.size()) {
            throw std::invalid_argument("missing value for " + flag);
        }
        return args[++i];
    };

    try {
        for (size_t i = 0; i < args.size(); ++i) {
            const std::string& arg = args[i];
            if (!end_of_opts && arg == "--") {
                end_of_opts = true;
                continue;
            }
            if (!end_of_opts && (arg == "-h" || arg == "--help")) {
                print_help();
                return kExitOk;
            }
            if (!end_of_opts && (arg == "-m" || arg == "--method")) {
                method = to_lower_ascii(require_value(i, arg));
                continue;
            }
            if (!end_of_opts && arg == "--align") {
                align_mode = to_lower_ascii(require_value(i, arg));
                continue;
            }
            if (!end_of_opts && arg == "--exposure") {
                match_exposure = true;
                continue;
            }
            if (!end_of_opts && arg == "--exposure-rgb") {
                match_exposure = true;
                match_exposure_rgb = true;
                continue;
            }
            if (!end_of_opts && (arg == "-o" || arg == "--output")) {
                output_path = require_value(i, arg);
                continue;
            }
            if (!end_of_opts && arg == "--format") {
                format_arg = to_lower_ascii(require_value(i, arg));
                continue;
            }
            if (!end_of_opts && (arg == "-r" || arg == "--radius")) {
                if (!parse_int_arg(require_value(i, arg), radius)) {
                    throw std::invalid_argument("invalid integer for --radius");
                }
                continue;
            }
            if (!end_of_opts && (arg == "-s" || arg == "--smoothing")) {
                if (!parse_double_arg(require_value(i, arg), smoothing)) {
                    throw std::invalid_argument("invalid number for --smoothing");
                }
                continue;
            }
            if (!end_of_opts && arg == "--feather") {
                if (!parse_int_arg(require_value(i, arg), feather)) {
                    throw std::invalid_argument("invalid integer for --feather");
                }
                continue;
            }
            if (!end_of_opts && (arg == "-t" || arg == "--threads")) {
                if (!parse_int_arg(require_value(i, arg), threads_arg)) {
                    throw std::invalid_argument("invalid integer for --threads");
                }
                continue;
            }
            if (!end_of_opts && arg == "--json") {
                json_mode = true;
                continue;
            }
            if (!end_of_opts && arg == "--benchmark") {
                benchmark = true;
                continue;
            }
            if (!end_of_opts && !arg.empty() && arg[0] == '-') {
                throw std::invalid_argument("unknown option: " + arg);
            }
            raw_inputs.push_back(arg);
        }
    } catch (const std::invalid_argument& exc) {
        std::cerr << "error: " << exc.what() << "\n";
        return kExitUsage;
    }

    if (method == "openfocus_a") {
        method = "a";
    } else if (method == "openfocus_b") {
        method = "b";
    } else if (method == "openfocus_c") {
        method = "c";
    }
    if (method != "a" && method != "b" && method != "c") {
        std::cerr << "error: invalid --method '" << method << "' (expected a, b, or c)\n";
        return kExitUsage;
    }
    if (align_mode != "none" && align_mode != "ecc" && align_mode != "openfocus") {
        std::cerr << "error: invalid --align '" << align_mode
                  << "' (expected none, ecc, or openfocus)\n";
        return kExitUsage;
    }
    if (output_path.empty()) {
        std::cerr << "error: --output <out.tif|out.png> is required\n";
        return kExitUsage;
    }
    std::string output_format;
    if (!format_arg.empty()) {
        if (format_arg == "tif" || format_arg == "tiff") {
            output_format = "tiff";
        } else if (format_arg == "png") {
            output_format = "png";
        } else {
            std::cerr << "error: unsupported output format '" << format_arg
                      << "' (expected tif, tiff, or png)\n";
            return kExitUsage;
        }
    } else {
        try {
            output_format = output_format_from_extension(std::filesystem::u8path(output_path));
        } catch (const std::invalid_argument& exc) {
            std::cerr << "error: " << exc.what() << "\n";
            return kExitUsage;
        }
    }
    if (raw_inputs.empty()) {
        std::cerr << "error: fuse requires between 2 and 65536 input TIFF frames\n";
        return kExitUsage;
    }
    if (radius < 1 || radius > 50) {
        std::cerr << "error: --radius must be between 1 and 50\n";
        return kExitUsage;
    }
    if (smoothing < 0.0 || smoothing > 34.0) {
        std::cerr << "error: --smoothing must be between 0 and 34\n";
        return kExitUsage;
    }
    if (feather < 0 || feather > 10) {
        std::cerr << "error: --feather must be between 0 and 10\n";
        return kExitUsage;
    }
    if (threads_arg < 0) {
        std::cerr << "error: --threads must be >= 0\n";
        return kExitUsage;
    }

    const std::vector<std::string> inputs = expand_input_paths(raw_inputs);
    if (inputs.size() < 2u || inputs.size() > 65536u) {
        std::cerr << "error: fuse requires between 2 and 65536 input TIFF frames\n";
        return kExitUsage;
    }

    const Clock::time_point t_total_start = Clock::now();

    std::vector<openfocus::TiffFrameSpec> specs;
    specs.reserve(inputs.size());
    uint32_t width = 0u;
    uint32_t height = 0u;
    uint16_t bps = 0u;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto info = openfocus::native_cli::inspect_tiff(inputs[i]);
        auto spec = openfocus::native_cli::make_tiff_frame_spec(info, /*swap_rb=*/false);
        const uint32_t frame_width = openfocus::native_cli::tiff_oriented_width(info);
        const uint32_t frame_height = openfocus::native_cli::tiff_oriented_height(info);
        if (i == 0u) {
            width = frame_width;
            height = frame_height;
            bps = info.bits_per_sample;
        } else if (frame_width != width || frame_height != height || info.bits_per_sample != bps) {
            throw std::runtime_error(
                "Frame '" + inputs[i] + "' (" + std::to_string(frame_width) + "x"
                + std::to_string(frame_height) + ", " + std::to_string(info.bits_per_sample)
                + "-bit) does not match first frame (" + std::to_string(width) + "x"
                + std::to_string(height) + ", " + std::to_string(bps) + "-bit)");
        }
        specs.push_back(std::move(spec));
    }
    const Clock::time_point t_inspect_end = Clock::now();

    const int itemsize = static_cast<int>(bps / 8u);
    const int64_t h = static_cast<int64_t>(height);
    const int64_t w = static_cast<int64_t>(width);
    const int n_threads = resolve_threads(threads_arg, method, h * w);
    const size_t rgb_elems = static_cast<size_t>(h) * static_cast<size_t>(w) * 3u;
    const size_t frame_bytes = rgb_elems * static_cast<size_t>(itemsize);

    std::vector<double> minv(specs.size() * 9u, 0.0);
    for (size_t i = 0; i < specs.size(); ++i) {
        minv[i * 9u + 0u] = 1.0;
        minv[i * 9u + 4u] = 1.0;
        minv[i * 9u + 8u] = 1.0;
    }
    std::vector<float> gains(specs.size() * 3u, 1.0f);
    const float dummy_wtab[1] = {0.0f};
    const void* wtab = dummy_wtab;

    std::vector<std::array<double, 3>> collected_means;
    bool means_collected_during_align = false;

    if (align_mode == "ecc") {
        auto align_res = openfocus::native_align::solve_tiff_stack_ecc(
            specs, itemsize, h, w, n_threads, {}, {},
            match_exposure ? &collected_means : nullptr, match_exposure_rgb);
        minv = std::move(align_res.minv);
        wtab = openfocus::native_align::lanczos4_weight_table(itemsize);
        means_collected_during_align = match_exposure && h >= 16 && w >= 16;
    } else if (align_mode == "openfocus") {
        openfocus::native_align::NativeOpenFocusAlignOptions of_opts{};
        auto align_res = openfocus::native_align::solve_tiff_stack_openfocus(
            specs, itemsize, h, w, n_threads, of_opts, {}, {},
            match_exposure ? &collected_means : nullptr, match_exposure_rgb);
        minv = std::move(align_res.minv);
        wtab = openfocus::native_align::lanczos4_weight_table(itemsize);
        means_collected_during_align = match_exposure && h >= 16 && w >= 16;
    }
    const Clock::time_point t_align_end = Clock::now();

    if (match_exposure) {
        if (means_collected_during_align && collected_means.size() == specs.size()) {
            auto exp_res = openfocus::native_exposure::compute_gains_from_means(
                collected_means, specs.size() / 2u, match_exposure_rgb);
            gains = std::move(exp_res.gains);
        } else {
            auto exp_res = openfocus::native_exposure::estimate_tiff_stack_exposure(
                specs, itemsize, h, w, match_exposure_rgb, n_threads);
            gains = std::move(exp_res.gains);
        }
    }
    const Clock::time_point t_exposure_end = Clock::now();

    std::vector<uint8_t> out_u8;
    std::vector<uint16_t> out_u16;

    if (method == "a" || method == "c") {
        const RingPlan conf = choose_ring_concurrency(n_threads, specs.size(), frame_bytes);

        std::vector<float> out_f32;
        uint8_t* out_ptr = nullptr;
        if (itemsize == 1) {
            out_u8.resize(rgb_elems);
            out_ptr = out_u8.data();
        } else {
            out_f32.resize(rgb_elems);
            out_ptr = reinterpret_cast<uint8_t*>(out_f32.data());
        }

        if (method == "a") {
            const auto summary = openfocus::of_fuse_openfocus_a_tiff_ring_cpp(
                specs.data(), itemsize, specs.size(), h, w,
                minv.data(), gains.data(), wtab, out_ptr, h, w,
                radius, smoothing, conf.num_slots, conf.producer_workers,
                conf.fuse_threads, true, -1, conf.warp_threads);
            if (summary.cancelled || !summary.order_ok || !summary.checksum_ok
                    || summary.consumed != specs.size()) {
                throw std::runtime_error("OpenFocus A ring fusion did not complete cleanly");
            }
        } else {
            const auto summary = openfocus::of_fuse_openfocus_c_tiff_ring_cpp(
                specs.data(), itemsize, specs.size(), h, w,
                minv.data(), gains.data(), wtab, out_ptr, nullptr, h, w,
                smoothing * 0.6, conf.num_slots, conf.producer_workers,
                conf.fuse_threads, true, -1, -1, -1, -1, conf.warp_threads);
            if (summary.cancelled || !summary.order_ok || !summary.checksum_ok
                    || summary.consumed != specs.size()) {
                throw std::runtime_error("OpenFocus C ring fusion did not complete cleanly");
            }
        }

        if (itemsize == 2) {
            out_u16.resize(rgb_elems);
            const openfocus::ArrayView src_f32 = make_3d_view(out_f32.data(), h, w, 4, true, true);
            const openfocus::ArrayView dst_u16 = make_3d_view(out_u16.data(), h, w, 2, false, false);
            openfocus::of_quantize_output_cpp(src_f32, dst_u16, true, n_threads);
        }
    } else {
        fuse_openfocus_b_tiff_ring(
            specs, itemsize, h, w, minv.data(), gains.data(), wtab,
            radius, smoothing, feather, n_threads, out_u8, out_u16);
    }
    const Clock::time_point t_fuse_end = Clock::now();

    const void* pixel_ptr = (itemsize == 1)
        ? static_cast<const void*>(out_u8.data())
        : static_cast<const void*>(out_u16.data());
    const std::string sw_tag = std::string("OpenFocus ") + OPENFOCUS_NATIVE_VERSION;
    if (output_format == "png") {
        openfocus::native_cli::write_rgb_png_atomic(output_path, pixel_ptr, width, height, bps);
    } else {
        openfocus::native_cli::write_rgb_tiff_atomic(output_path, pixel_ptr, width, height, bps, sw_tag);
    }
    const Clock::time_point t_write_end = Clock::now();

    const double inspect_ms = elapsed_ms(t_total_start, t_inspect_end);
    const double align_ms = elapsed_ms(t_inspect_end, t_align_end);
    const double exposure_ms = elapsed_ms(t_align_end, t_exposure_end);
    const double fuse_ms = elapsed_ms(t_exposure_end, t_fuse_end);
    const double write_ms = elapsed_ms(t_fuse_end, t_write_end);
    const double total_ms = elapsed_ms(t_total_start, t_write_end);
    const double megapixels_total = (static_cast<double>(width) * static_cast<double>(height)
                                     * static_cast<double>(specs.size())) / 1.0e6;
    const double mp_per_sec = fuse_ms > 0.0 ? (megapixels_total / (fuse_ms / 1000.0)) : 0.0;
    const uint64_t rss_bytes = peak_rss_bytes();
    const char* simd_name = openfocus::simd::use_avx512() ? "AVX-512"
        : openfocus::simd::use_avx2() ? "AVX2"
        : openfocus::simd::use_neon() ? "NEON"
        : "Scalar";
    const char* exposure_mode = !match_exposure ? "none"
        : (match_exposure_rgb ? "rgb" : "scalar");

    if (json_mode) {
        std::cout << std::fixed << std::setprecision(3)
                  << "{"
                  << "\"status\":\"ok\","
                  << "\"version\":\"" << json_escape(OPENFOCUS_NATIVE_VERSION) << "\","
                  << "\"method\":\"openfocus_" << method << "\","
                  << "\"align\":\"" << align_mode << "\","
                  << "\"exposure\":\"" << exposure_mode << "\","
                  << "\"frames\":" << specs.size() << ","
                  << "\"width\":" << width << ","
                  << "\"height\":" << height << ","
                  << "\"bits_per_sample\":" << bps << ","
                  << "\"channels\":3,"
                  << "\"format\":\"" << output_format << "\","
                  << "\"radius\":" << radius << ","
                  << "\"smoothing\":" << smoothing << ","
                  << "\"feather\":" << feather << ","
                  << "\"threads\":" << n_threads << ","
                  << "\"simd\":\"" << simd_name << "\","
                  << "\"output\":\"" << json_escape(output_path) << "\"";
        if (benchmark) {
            std::cout << ",\"benchmark\":{"
                      << "\"inspect_ms\":" << inspect_ms << ","
                      << "\"align_ms\":" << align_ms << ","
                      << "\"exposure_ms\":" << exposure_ms << ","
                      << "\"fuse_ms\":" << fuse_ms << ","
                      << "\"write_ms\":" << write_ms << ","
                      << "\"total_ms\":" << total_ms << ","
                      << "\"megapixels_per_sec\":" << mp_per_sec << ","
                      << "\"peak_rss_bytes\":" << rss_bytes
                      << "}";
        }
        std::cout << "}\n";
    } else {
        std::cout << "fused " << specs.size() << " frames (" << width << "x" << height
                  << ", " << bps << "-bit RGB) via openfocus_" << method
                  << " [align=" << align_mode << ", exposure=" << exposure_mode
                  << ", " << simd_name << ", "
                  << n_threads << " threads] -> "
                  << output_path << "\n";
        if (benchmark) {
            std::cout << std::fixed << std::setprecision(2)
                      << "benchmark: inspect=" << inspect_ms << " ms, align=" << align_ms
                      << " ms, exposure=" << exposure_ms
                      << " ms, fuse=" << fuse_ms
                      << " ms (" << mp_per_sec << " MP/s), write=" << write_ms
                      << " ms, total=" << total_ms << " ms, peak_rss="
                      << (static_cast<double>(rss_bytes) / (1024.0 * 1024.0)) << " MiB\n";
        }
    }
    return kExitOk;
}

int run_devices(const std::vector<std::string>& args) {
    bool json_mode = false;
    for (const std::string& arg : args) {
        if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: openfocus-native devices [--json]\n";
            return kExitOk;
        }
        if (arg == "--json") {
            json_mode = true;
            continue;
        }
        if (!arg.empty() && arg[0] == '-') {
            std::cerr << "error: unknown option for devices: " << arg << "\n";
            return kExitUsage;
        }
        std::cerr << "error: unexpected positional argument for devices: " << arg << "\n";
        return kExitUsage;
    }

    const char* simd_name = openfocus::simd::use_avx512() ? "AVX-512"
        : openfocus::simd::use_avx2() ? "AVX2"
        : openfocus::simd::use_neon() ? "NEON"
        : "Scalar";
    const int auto_threads = resolve_threads(0);
    const auto& lib = openfocus::gpu::OpenClLibrary::shared();
    const auto devices = openfocus::of_gpu_discover_devices();
    const bool ocl_available = !devices.empty();

    if (json_mode) {
        std::cout << "{"
                  << "\"version\":\"" << json_escape(OPENFOCUS_NATIVE_VERSION) << "\","
                  << "\"cpu\":{"
                  << "\"simd\":\"" << simd_name << "\","
                  << "\"threads\":" << auto_threads
                  << "},"
                  << "\"opencl\":{"
                  << "\"available\":" << (ocl_available ? "true" : "false") << ","
                  << "\"library_path\":\"" << json_escape(lib.loaded_path()) << "\","
                  << "\"device_count\":" << devices.size() << ","
                  << "\"devices\":[";
        for (size_t i = 0; i < devices.size(); ++i) {
            const auto& dev = devices[i];
            if (i > 0u) {
                std::cout << ",";
            }
            std::cout << "{"
                      << "\"index\":" << i << ","
                      << "\"platform\":\"" << json_escape(dev.platform_name) << "\","
                      << "\"name\":\"" << json_escape(dev.device_name) << "\","
                      << "\"vendor\":\"" << json_escape(dev.vendor) << "\","
                      << "\"type\":\"" << openfocus::gpu::device_type_name(dev.device_type) << "\","
                      << "\"is_gpu\":" << (dev.device_type == openfocus::gpu::DeviceType::GPU ? "true" : "false") << ","
                      << "\"compute_units\":" << dev.compute_units << ","
                      << "\"global_mem_bytes\":" << dev.global_mem_bytes << ","
                      << "\"max_alloc_bytes\":" << dev.max_alloc_bytes << ","
                      << "\"has_fp64\":" << (dev.fp64_supported ? "true" : "false") << ","
                      << "\"unified_memory\":" << (dev.host_unified_memory ? "true" : "false") << ","
                      << "\"driver_version\":\"" << json_escape(dev.driver_version) << "\","
                      << "\"device_version\":\"" << json_escape(dev.device_version) << "\""
                      << "}";
        }
        std::cout << "]}}\n";
    } else {
        std::cout << "CPU:\n"
                  << "  simd:           " << simd_name << "\n"
                  << "  threads:        " << auto_threads << "\n"
                  << "OpenCL:\n"
                  << "  available:      " << (ocl_available ? "yes" : "no")
                  << " (" << devices.size() << " device" << (devices.size() == 1u ? "" : "s") << ")\n";
        if (!lib.loaded_path().empty()) {
            std::cout << "  icd_library:    " << lib.loaded_path() << "\n";
        }
        for (size_t i = 0; i < devices.size(); ++i) {
            const auto& dev = devices[i];
            const double mem_mib = static_cast<double>(dev.global_mem_bytes) / (1024.0 * 1024.0);
            const double max_alloc_mib = static_cast<double>(dev.max_alloc_bytes) / (1024.0 * 1024.0);
            std::cout << "  [" << i << "] " << dev.device_name
                      << " (" << openfocus::gpu::device_type_name(dev.device_type)
                      << ", platform=" << dev.platform_name
                      << ", vendor=" << dev.vendor
                      << ", CU=" << dev.compute_units
                      << ", mem=" << std::fixed << std::setprecision(1) << mem_mib << " MiB"
                      << ", max_alloc=" << max_alloc_mib << " MiB"
                      << ", fp64=" << (dev.fp64_supported ? "yes" : "no")
                      << ", unified=" << (dev.host_unified_memory ? "yes" : "no")
                      << ")\n";
        }
    }
    return kExitOk;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::vector<std::string> args;
#if defined(_WIN32)
        int wargc = 0;
        LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
        if (wargv != nullptr) {
            args.reserve(static_cast<size_t>(wargc > 0 ? wargc : 0));
            for (int i = 0; i < wargc; ++i) {
                const int needed = WideCharToMultiByte(
                    CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
                if (needed > 1) {
                    std::string utf8(static_cast<size_t>(needed - 1), '\0');
                    WideCharToMultiByte(
                        CP_UTF8, 0, wargv[i], -1, utf8.data(), needed, nullptr, nullptr);
                    args.push_back(std::move(utf8));
                } else {
                    args.emplace_back();
                }
            }
            LocalFree(wargv);
        } else {
            args.reserve(static_cast<size_t>(argc > 0 ? argc : 0));
            for (int i = 0; i < argc; ++i) {
                args.emplace_back(argv[i]);
            }
        }
#else
        args.reserve(static_cast<size_t>(argc > 0 ? argc : 0));
        for (int i = 0; i < argc; ++i) {
            args.emplace_back(argv[i]);
        }
#endif
        if (args.size() <= 1u) {
            print_help();
            return kExitUsage;
        }
        const std::string& cmd = args[1];
        if (cmd == "--version" || cmd == "-V" || cmd == "version") {
            std::cout << "openfocus-native " << OPENFOCUS_NATIVE_VERSION << "\n";
            return kExitOk;
        }
        if (cmd == "--help" || cmd == "-h" || cmd == "help") {
            print_help();
            return kExitOk;
        }
        std::vector<std::string> rest;
        rest.reserve(args.size() - 2u);
        for (size_t i = 2u; i < args.size(); ++i) {
            rest.push_back(args[i]);
        }
        if (cmd == "devices") {
            return run_devices(rest);
        }
        if (cmd == "info") {
            return run_info(rest);
        }
        if (cmd == "inspect") {
            return run_inspect(rest);
        }
        if (cmd == "doctor") {
            return run_doctor(rest);
        }
        if (cmd == "fuse") {
            return run_fuse(rest);
        }
        std::cerr << "error: unknown command '" << cmd
                  << "' (expected devices, info, inspect, doctor, fuse, --version, or --help)\n";
        return kExitUsage;
    } catch (const std::exception& exc) {
        std::cerr << "error: " << exc.what() << "\n";
        return kExitError;
    } catch (...) {
        std::cerr << "error: unexpected native failure\n";
        return kExitError;
    }
}
