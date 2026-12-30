#include "sensor_cleanup.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace openfocus {
namespace {

constexpr int64_t kClusterSpan = 5;
constexpr int64_t kClusterArea = 20;
constexpr int kNeighborDy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
constexpr int kNeighborDx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};

template <typename T>
inline int high_byte(T value) {
    if constexpr (std::is_same_v<T, uint16_t>) {
        return static_cast<int>(value >> 8);
    } else {
        return static_cast<int>(value);
    }
}

template <typename T>
void scan_tile_typed(const T* tile, int64_t th, int64_t tw,
                     int64_t r0, int64_t r1, int64_t c0, int64_t c1,
                     int channels, int pc, int color_channels,
                     bool use_median7, int num_threads, uint8_t* out) {
    constexpr bool is_u16 = std::is_same_v<T, uint16_t>;
    const int ceiling = is_u16 ? 65535 : 255;
    const int threshold = is_u16 ? 32 * 257 : 32;
    const int64_t out_w = c1 - c0;
    parallel_bands(r1 - r0, 8, num_threads, [&](int64_t b0, int64_t b1) {
        std::array<std::array<uint8_t, 256>, 3> hist;
        for (int64_t rr = b0; rr < b1; ++rr) {
            const int64_t r = r0 + rr;
            uint8_t* row_out = out + rr * out_w;
            if (use_median7) {
                int median[3] = {0, 0, 0};
                int below[3] = {0, 0, 0};
                for (auto& row_hist : hist) {
                    row_hist.fill(0);
                }
                // The reference clamps the median center to [3, size - 4] instead of
                // replicating the border, so edge pixels use the nearest interior window.
                const int64_t center_r = std::clamp<int64_t>(r, 3, th - 4);
                const int64_t center_c0 = std::clamp<int64_t>(c0, 3, tw - 4);
                for (int ch = 0; ch < channels; ++ch) {
                    for (int dy = -3; dy <= 3; ++dy) {
                        const int64_t y = center_r + dy;
                        const T* rowp = tile + (y * tw) * pc + ch;
                        for (int dx = -3; dx <= 3; ++dx) {
                            ++hist[ch][high_byte(rowp[(center_c0 + dx) * pc])];
                        }
                    }
                    int acc = 0;
                    int m = 0;
                    while (acc + hist[ch][m] <= 24) {
                        acc += hist[ch][m];
                        ++m;
                    }
                    median[ch] = m;
                    below[ch] = acc;
                }
                for (int64_t c = c0; c < c1; ++c) {
                    const int64_t offset = (r * tw + c) * pc;
                    uint8_t bits = 0;
                    for (int ch = 0; ch < channels; ++ch) {
                        const int center_full = static_cast<int>(tile[offset + ch]);
                        const int center = high_byte(tile[offset + ch]);
                        const int diff = center - median[ch];
                        bool hot = diff >= 32;
                        bool cold = diff <= -32;
                        if constexpr (std::is_same_v<T, uint16_t>) {
                            int max_nbr = 0;
                            int min_nbr = ceiling;
                            for (int k = 0; k < 8; ++k) {
                                const int64_t y = r + kNeighborDy[k];
                                const int64_t x = c + kNeighborDx[k];
                                if (y < 0 || y >= th || x < 0 || x >= tw) {
                                    continue;
                                }
                                const int v = static_cast<int>(tile[(y * tw + x) * pc + ch]);
                                max_nbr = std::max(max_nbr, v);
                                min_nbr = std::min(min_nbr, v);
                            }
                            hot = hot || (center_full - max_nbr) >= 32 * 257;
                            cold = cold || (min_nbr - center_full) >= 32 * 257;
                        }
                        if (hot) {
                            bits = static_cast<uint8_t>(bits | (1u << (2 * ch)));
                        }
                        if (cold) {
                            bits = static_cast<uint8_t>(bits | (1u << (2 * ch + 1)));
                        }
                    }
                    if (channels == 1 && color_channels == 3) {
                        bits = static_cast<uint8_t>(bits * 0x15);
                    }
                    row_out[c - c0] = bits;
                    const int64_t center_c = std::clamp<int64_t>(c, 3, tw - 4);
                    const int64_t next_center_c = std::clamp<int64_t>(c + 1, 3, tw - 4);
                    if (c + 1 < c1 && next_center_c != center_c) {
                        const int64_t x_remove = center_c - 3;
                        const int64_t x_add = next_center_c + 3;
                        for (int dy = -3; dy <= 3; ++dy) {
                            const T* rowp = tile + ((center_r + dy) * tw) * pc;
                            for (int ch = 0; ch < channels; ++ch) {
                                const int old_value = high_byte(rowp[x_remove * pc + ch]);
                                --hist[ch][old_value];
                                below[ch] -= static_cast<int>(old_value < median[ch]);
                                const int new_value = high_byte(rowp[x_add * pc + ch]);
                                ++hist[ch][new_value];
                                below[ch] += static_cast<int>(new_value < median[ch]);
                            }
                        }
                        for (int ch = 0; ch < channels; ++ch) {
                            while (below[ch] > 24) {
                                --median[ch];
                                below[ch] -= static_cast<int>(hist[ch][median[ch]]);
                            }
                            while (below[ch] + static_cast<int>(hist[ch][median[ch]]) <= 24) {
                                below[ch] += static_cast<int>(hist[ch][median[ch]]);
                                ++median[ch];
                            }
                        }
                    }
                }
            } else {
                for (int64_t c = c0; c < c1; ++c) {
                    const int64_t offset = (r * tw + c) * pc;
                    uint8_t bits = 0;
                    for (int ch = 0; ch < channels; ++ch) {
                        int max_nbr = 0;
                        int min_nbr = ceiling;
                        for (int k = 0; k < 8; ++k) {
                            const int64_t y = r + kNeighborDy[k];
                            const int64_t x = c + kNeighborDx[k];
                            if (y < 0 || y >= th || x < 0 || x >= tw) {
                                continue;
                            }
                            const int v = static_cast<int>(tile[(y * tw + x) * pc + ch]);
                            max_nbr = std::max(max_nbr, v);
                            min_nbr = std::min(min_nbr, v);
                        }
                        const int center = static_cast<int>(tile[offset + ch]);
                        const bool hot = (center - max_nbr) >= threshold;
                        const bool cold = (min_nbr - center) >= threshold;
                        if (hot) {
                            bits = static_cast<uint8_t>(bits | (1u << (2 * ch)));
                        }
                        if (cold) {
                            bits = static_cast<uint8_t>(bits | (1u << (2 * ch + 1)));
                        }
                    }
                    if (channels == 1 && color_channels == 3) {
                        bits = static_cast<uint8_t>(bits * 0x15);
                    }
                    row_out[c - c0] = bits;
                }
            }
        }
    });
}

template <typename T>
void eval_sites_typed(const T* image, int64_t h, int64_t w,
                      const int64_t* sites, int64_t n,
                      int channels, int pc, int color_channels,
                      bool use_median7, bool high_byte_diff,
                      int num_threads, uint8_t* out) {
    constexpr bool is_u16 = std::is_same_v<T, uint16_t>;
    const int ceiling = is_u16 ? 65535 : 255;
    const int threshold = is_u16 ? 32 * 257 : 32;
    parallel_bands(n, 512, num_threads, [&](int64_t s0, int64_t s1) {
        for (int64_t i = s0; i < s1; ++i) {
            const int64_t site = sites[i];
            const int64_t r = site / w;
            const int64_t c = site % w;
            const int64_t center_offset = site * pc;
            uint8_t bits = 0;
            for (int ch = 0; ch < channels; ++ch) {
                bool hot = false;
                bool cold = false;
                if (use_median7) {
                    const int64_t cr = std::clamp<int64_t>(r, 3, h - 4);
                    const int64_t cc = std::clamp<int64_t>(c, 3, w - 4);
                    const int center_high = high_byte(image[center_offset + ch]);
                    // hot/cold only need the 25th smallest value against the
                    // center, so count tails instead of sorting the 7x7 patch.
                    const int hot_level = center_high - 32;
                    const int cold_level = center_high + 32;
                    int hot_count = 0;
                    int cold_count = 0;
                    for (int dy = -3; dy <= 3; ++dy) {
                        const T* rowp = image + ((cr + dy) * w) * pc + ch;
                        for (int dx = -3; dx <= 3; ++dx) {
                            const int v = high_byte(rowp[(cc + dx) * pc]);
                            hot_count += v <= hot_level;
                            cold_count += v >= cold_level;
                        }
                    }
                    hot = hot_count >= 25;
                    cold = cold_count >= 25;
                }
                if (!use_median7 || std::is_same_v<T, uint16_t>) {
                    int max_nbr = 0;
                    int min_nbr = ceiling;
                    for (int k = 0; k < 8; ++k) {
                        const int64_t y = r + kNeighborDy[k];
                        const int64_t x = c + kNeighborDx[k];
                        if (y < 0 || y >= h || x < 0 || x >= w) {
                            continue;
                        }
                        const int v = static_cast<int>(image[(y * w + x) * pc + ch]);
                        max_nbr = std::max(max_nbr, v);
                        min_nbr = std::min(min_nbr, v);
                    }
                    const int center = static_cast<int>(image[center_offset + ch]);
                    hot = hot || (center - max_nbr) >= threshold;
                    cold = cold || (min_nbr - center) >= threshold;
                    if constexpr (std::is_same_v<T, uint16_t>) {
                        if (high_byte_diff && !use_median7) {
                            hot = hot || ((center >> 8) - (max_nbr >> 8)) >= 32;
                            cold = cold || ((min_nbr >> 8) - (center >> 8)) >= 32;
                        }
                    }
                }
                if (hot) {
                    bits = static_cast<uint8_t>(bits | (1u << (2 * ch)));
                }
                if (cold) {
                    bits = static_cast<uint8_t>(bits | (1u << (2 * ch + 1)));
                }
            }
            if (channels == 1 && color_channels == 3) {
                bits = static_cast<uint8_t>(bits * 0x15);
            }
            out[i] = bits;
        }
    });
}

template <typename T>
void repair_isolated_range(const T* src, T* dst, int64_t h, int64_t w, int pc, int channels,
                           const int64_t* sites, int64_t begin, int64_t end) {
    if (end <= begin) {
        return;
    }
    const T ceiling = std::numeric_limits<T>::max();
    for (int64_t i = begin; i < end; ++i) {
        const int64_t site = sites[i];
        const int64_t r = site / w;
        const int64_t c = site % w;
        for (int ch = 0; ch < channels; ++ch) {
            T values[8];
            int count = 0;
            for (int k = 0; k < 8; ++k) {
                const int64_t y = r + kNeighborDy[k];
                const int64_t x = c + kNeighborDx[k];
                if (y < 0 || y >= h || x < 0 || x >= w) {
                    continue;
                }
                values[count++] = src[(y * w + x) * pc + ch];
            }
            T result;
            if (count == 0) {
                result = ceiling;
            } else {
                std::sort(values, values + count);
                const T lower = values[(count - 1) / 2];
                const T upper = values[count / 2];
                result = static_cast<T>(
                    std::nearbyint((static_cast<float>(lower) + static_cast<float>(upper)) * 0.5f));
            }
            dst[site * pc + ch] = result;
        }
    }
}

template <typename T, typename M>
void repair_window_range(const T* src, T* dst, int64_t h, int64_t w, int pc, int channels,
                         const int64_t* sites, int64_t begin, int64_t end,
                         const M* bad_mask, int radius) {
    if (end <= begin) {
        return;
    }
    if (radius == 1) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t site = sites[i];
            const int64_t r = site / w;
            const int64_t c = site % w;
            for (int ch = 0; ch < channels; ++ch) {
                T values[9];
                int count = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int64_t y = r + dy;
                        const int64_t x = c + dx;
                        if (y < 0 || y >= h || x < 0 || x >= w) {
                            continue;
                        }
                        if (bad_mask != nullptr) {
                            if (bad_mask[y * w + x] != 0) {
                                continue;
                            }
                        } else if (dy == 0 && dx == 0) {
                            continue;
                        }
                        values[count++] = src[(y * w + x) * pc + ch];
                    }
                }
                if (count == 0) {
                    continue;
                }
                std::sort(values, values + count);
                const double blended =
                    (static_cast<double>(values[(count - 1) / 2]) + static_cast<double>(values[count / 2])) * 0.5;
                dst[site * pc + ch] = static_cast<T>(std::nearbyint(blended));
            }
        }
        return;
    }
    const int64_t ylen = std::min<int64_t>(h, 2 * radius + 1);
    const int64_t xlen = std::min<int64_t>(w, 2 * radius + 1);
    std::vector<T> values(static_cast<size_t>(ylen * xlen));
    for (int64_t i = begin; i < end; ++i) {
        const int64_t site = sites[i];
        const int64_t r = site / w;
        const int64_t c = site % w;
        const int64_t y0 = std::clamp<int64_t>(r - radius, 0, h - ylen);
        const int64_t x0 = std::clamp<int64_t>(c - radius, 0, w - xlen);
        const int64_t center_y = r - y0;
        const int64_t center_x = c - x0;
        for (int ch = 0; ch < channels; ++ch) {
            int count = 0;
            for (int64_t yy = 0; yy < ylen; ++yy) {
                for (int64_t xx = 0; xx < xlen; ++xx) {
                    const int64_t y = y0 + yy;
                    const int64_t x = x0 + xx;
                    if (bad_mask != nullptr) {
                        if (bad_mask[y * w + x] != 0) {
                            continue;
                        }
                    } else if (yy == center_y && xx == center_x) {
                        continue;
                    }
                    values[static_cast<size_t>(count++)] = src[(y * w + x) * pc + ch];
                }
            }
            if (count == 0) {
                continue;
            }
            std::sort(values.begin(), values.begin() + count);
            const double blended =
                (static_cast<double>(values[static_cast<size_t>((count - 1) / 2)])
                 + static_cast<double>(values[static_cast<size_t>(count / 2)])) * 0.5;
            dst[site * pc + ch] = static_cast<T>(std::nearbyint(blended));
        }
    }
}

template <typename T, typename M>
void repair_mask_typed(const T* src, T* dst, int64_t h, int64_t w, int pc, int channels,
                       const M* bad, const uint8_t* cluster_bad, int radius, int num_threads) {
    const int64_t tiles_x = (w + 255) / 256;
    const int64_t tiles_y = (h + 255) / 256;
    parallel_bands(tiles_y * tiles_x, 1, num_threads, [&](int64_t t0, int64_t t1) {
        std::vector<int64_t> isolated;
        std::vector<int64_t> clusters;
        for (int64_t t = t0; t < t1; ++t) {
            const int64_t y0 = (t / tiles_x) * 256;
            const int64_t x0 = (t % tiles_x) * 256;
            const int64_t y1 = std::min(y0 + 256, h);
            const int64_t x1 = std::min(x0 + 256, w);
            isolated.clear();
            clusters.clear();
            for (int64_t y = y0; y < y1; ++y) {
                for (int64_t x = x0; x < x1; ++x) {
                    const int64_t site = y * w + x;
                    if (bad[site] == 0) {
                        continue;
                    }
                    if (cluster_bad != nullptr && cluster_bad[site] != 0) {
                        clusters.push_back(site);
                    } else {
                        isolated.push_back(site);
                    }
                }
            }
            repair_isolated_range(src, dst, h, w, pc, channels,
                                  isolated.data(), 0, static_cast<int64_t>(isolated.size()));
            repair_window_range(src, dst, h, w, pc, channels,
                                clusters.data(), 0, static_cast<int64_t>(clusters.size()), bad, radius);
        }
    });
}

template <typename T, typename M>
void repair_sites_typed(const T* src, T* dst, int64_t h, int64_t w, int pc, int channels,
                        const int64_t* isolated, int64_t isolated_count,
                        const int64_t* clusters, int64_t cluster_count,
                        const M* cluster_mask, int radius, int num_threads) {
    parallel_bands(isolated_count, 1024, num_threads, [&](int64_t a, int64_t b) {
        repair_isolated_range(src, dst, h, w, pc, channels, isolated, a, b);
    });
    parallel_bands(cluster_count, 512, num_threads, [&](int64_t a, int64_t b) {
        repair_window_range(src, dst, h, w, pc, channels, clusters, a, b, cluster_mask, radius);
    });
}

template <typename T>
void dispatch_repair(const void* src, void* dst, int64_t h, int64_t w, int pc, int channels,
                     const int64_t* isolated, int64_t isolated_count,
                     const int64_t* clusters, int64_t cluster_count,
                     const void* cluster_mask, bool cluster_mask_u16,
                     const void* isolated_mask, bool isolated_mask_u16,
                     int radius, int num_threads) {
    const T* s = static_cast<const T*>(src);
    T* d = static_cast<T*>(dst);
    if (isolated_mask != nullptr) {
        // The mask path always pairs a defect bitmap with a uint8 cluster bitmap.
        if (isolated_mask_u16) {
            repair_mask_typed(s, d, h, w, pc, channels, static_cast<const uint16_t*>(isolated_mask),
                              static_cast<const uint8_t*>(cluster_mask), radius, num_threads);
        } else {
            repair_mask_typed(s, d, h, w, pc, channels, static_cast<const uint8_t*>(isolated_mask),
                              static_cast<const uint8_t*>(cluster_mask), radius, num_threads);
        }
        return;
    }
    if (cluster_mask_u16) {
        repair_sites_typed(s, d, h, w, pc, channels, isolated, isolated_count,
                           clusters, cluster_count, static_cast<const uint16_t*>(cluster_mask),
                           radius, num_threads);
    } else {
        repair_sites_typed(s, d, h, w, pc, channels, isolated, isolated_count,
                           clusters, cluster_count, static_cast<const uint8_t*>(cluster_mask),
                           radius, num_threads);
    }
}

}  // namespace

void sensor_scan_tile(const void* tile, int64_t tile_h, int64_t tile_w,
                      int64_t row_start, int64_t row_stop,
                      int64_t col_start, int64_t col_stop,
                      int channels, int pixel_channels, int color_channels,
                      bool is_u16, bool use_median7, int num_threads, uint8_t* out) {
    if (is_u16) {
        scan_tile_typed(static_cast<const uint16_t*>(tile), tile_h, tile_w, row_start, row_stop,
                        col_start, col_stop, channels, pixel_channels, color_channels,
                        use_median7, num_threads, out);
    } else {
        scan_tile_typed(static_cast<const uint8_t*>(tile), tile_h, tile_w, row_start, row_stop,
                        col_start, col_stop, channels, pixel_channels, color_channels,
                        use_median7, num_threads, out);
    }
}

void sensor_eval_sites(const void* image, int64_t height, int64_t width,
                       const int64_t* sites, int64_t count,
                       int channels, int pixel_channels, int color_channels,
                       bool is_u16, bool use_median7, bool high_byte_diff,
                       int num_threads, uint8_t* out) {
    if (count <= 0) {
        return;
    }
    if (is_u16) {
        eval_sites_typed(static_cast<const uint16_t*>(image), height, width, sites, count,
                         channels, pixel_channels, color_channels, use_median7,
                         high_byte_diff, num_threads, out);
    } else {
        eval_sites_typed(static_cast<const uint8_t*>(image), height, width, sites, count,
                         channels, pixel_channels, color_channels, use_median7,
                         high_byte_diff, num_threads, out);
    }
}

SensorComponents sensor_filter_components(const int64_t* sites, int64_t count,
                                          int64_t height, int64_t width) {
    SensorComponents result;
    result.offsets.push_back(0);
    if (count <= 0) {
        return result;
    }
    std::vector<int32_t> parent(static_cast<size_t>(count));
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&parent](int32_t a) {
        while (parent[static_cast<size_t>(a)] != a) {
            parent[static_cast<size_t>(a)] = parent[static_cast<size_t>(parent[static_cast<size_t>(a)])];
            a = parent[static_cast<size_t>(a)];
        }
        return a;
    };
    for (int32_t i = 0; i < count; ++i) {
        const int64_t r = sites[i] / width;
        const int64_t c = sites[i] % width;
        for (int k = 0; k < 8; ++k) {
            const int64_t y = r + kNeighborDy[k];
            const int64_t x = c + kNeighborDx[k];
            if (y < 0 || y >= height || x < 0 || x >= width) {
                continue;
            }
            const int64_t target = y * width + x;
            const int64_t* found = std::lower_bound(sites, sites + count, target);
            if (found == sites + count || *found != target) {
                continue;
            }
            int32_t a = find(i);
            int32_t b = find(static_cast<int32_t>(found - sites));
            if (a != b) {
                parent[static_cast<size_t>(b)] = a;
            }
        }
    }
    std::unordered_map<int32_t, int32_t> root_to_component;
    std::vector<std::vector<int64_t>> members;
    for (int32_t i = 0; i < count; ++i) {
        const int32_t root = find(i);
        auto [it, inserted] = root_to_component.emplace(root, static_cast<int32_t>(members.size()));
        if (inserted) {
            members.emplace_back();
        }
        members[static_cast<size_t>(it->second)].push_back(i);
    }
    for (const auto& comp : members) {
        int32_t min_r = static_cast<int32_t>(height);
        int32_t max_r = -1;
        int32_t min_c = static_cast<int32_t>(width);
        int32_t max_c = -1;
        for (const int64_t pos : comp) {
            const int64_t site = sites[pos];
            const int32_t r = static_cast<int32_t>(site / width);
            const int32_t c = static_cast<int32_t>(site % width);
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            min_c = std::min(min_c, c);
            max_c = std::max(max_c, c);
        }
        if (max_c - min_c + 1 > kClusterSpan || max_r - min_r + 1 > kClusterSpan
                || static_cast<int64_t>(comp.size()) > kClusterArea) {
            continue;
        }
        result.indices.insert(result.indices.end(), comp.begin(), comp.end());
        result.offsets.push_back(static_cast<int64_t>(result.indices.size()));
        result.min_r.push_back(min_r);
        result.max_r.push_back(max_r);
        result.min_c.push_back(min_c);
        result.max_c.push_back(max_c);
    }
    return result;
}
namespace {

void eval_frame_sites(const SensorFrameView& frame, const int64_t* sites, int64_t count,
                      int channels, int color_channels, bool use_median7,
                      bool high_byte_diff, int num_threads, uint8_t* out) {
    if (count <= 0) {
        return;
    }
    if (frame.is_u16) {
        eval_sites_typed<uint16_t>(static_cast<const uint16_t*>(frame.data), frame.height,
                                   frame.width, sites, count, channels, frame.pixel_channels,
                                   color_channels, use_median7, high_byte_diff, num_threads, out);
    } else {
        eval_sites_typed<uint8_t>(static_cast<const uint8_t*>(frame.data), frame.height,
                                  frame.width, sites, count, channels, frame.pixel_channels,
                                  color_channels, use_median7, high_byte_diff, num_threads, out);
    }
}

struct SingleCandidate {
    int64_t site = 0;
    uint8_t hot = 0;
    uint8_t cold = 0;
};

struct ClusterCandidate {
    int64_t y0 = 0;
    int64_t y1 = 0;
    int64_t x0 = 0;
    int64_t x1 = 0;
    int64_t bh = 0;
    int64_t bw = 0;
    int64_t mask_r = 0;
    int64_t mask_c = 0;
    std::vector<uint8_t> mask;
    std::vector<uint8_t> ring;
    std::array<bool, 3> hot{};
    std::array<bool, 3> cold{};
    std::vector<int64_t> payload;
};

}  // namespace

SensorVerifyResult sensor_verify_candidates(
    const std::vector<SensorFrameView>& frames, const int64_t* sites, int64_t count,
    int channels, int color_channels, bool use_median7, int min_votes, int num_threads) {
    SensorVerifyResult result;
    if (count <= 0 || frames.empty()) {
        return result;
    }
    const int64_t height = frames.front().height;
    const int64_t width = frames.front().width;
    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("sensor frames must be non-empty");
    }
    if (channels < 1 || channels > 3) {
        throw std::invalid_argument("sensor channel count must be 1..3");
    }
    if (use_median7 && (height < 7 || width < 7)) {
        throw std::invalid_argument("median7 requires frames of at least 7x7");
    }
    for (const auto& frame : frames) {
        if (frame.height != height || frame.width != width) {
            throw std::invalid_argument("sensor frames must share one resolution");
        }
        if (frame.pixel_channels < channels) {
            throw std::invalid_argument("sensor frame has fewer planes than requested channels");
        }
    }
    // Aggregate polarity votes. A site is dropped as soon as even perfect
    // agreement on the remaining frames cannot reach min_votes (exact pruning).
    std::vector<uint32_t> votes(static_cast<size_t>(count * 6), 0);
    std::vector<uint8_t> flags(static_cast<size_t>(count));
    std::vector<int64_t> order(static_cast<size_t>(count));
    std::iota(order.begin(), order.end(), 0);
    std::vector<int64_t> frame_sites(static_cast<size_t>(count));
    for (size_t f = 0; f < frames.size(); ++f) {
        const int64_t current = static_cast<int64_t>(order.size());
        for (int64_t i = 0; i < current; ++i) {
            frame_sites[static_cast<size_t>(i)] = sites[order[static_cast<size_t>(i)]];
        }
        eval_frame_sites(frames[f], frame_sites.data(), current, channels, color_channels,
                         use_median7, false, num_threads, flags.data());
        parallel_bands(current, 1024, num_threads, [&](int64_t b0, int64_t b1) {
            for (int64_t i = b0; i < b1; ++i) {
                const uint8_t fbits = flags[static_cast<size_t>(i)];
                if (!fbits) {
                    continue;
                }
                uint32_t* row = votes.data() + static_cast<size_t>(order[static_cast<size_t>(i)]) * 6;
                for (int bit = 0; bit < 6; ++bit) {
                    if ((fbits >> bit) & 1u) {
                        ++row[bit];
                    }
                }
            }
        });
        const int64_t remaining = static_cast<int64_t>(frames.size()) - 1 - static_cast<int64_t>(f);
        if (remaining > 0) {
            int64_t kept = 0;
            for (int64_t i = 0; i < current; ++i) {
                const uint32_t* row = votes.data() + static_cast<size_t>(order[static_cast<size_t>(i)]) * 6;
                uint32_t best = 0;
                for (int bit = 0; bit < 6; ++bit) {
                    best = std::max(best, row[bit]);
                }
                if (static_cast<int64_t>(best) + remaining >= min_votes) {
                    order[static_cast<size_t>(kept++)] = order[static_cast<size_t>(i)];
                }
            }
            order.resize(static_cast<size_t>(kept));
        }
    }
    // Active candidates: at least one polarity bit reached min_votes.
    std::vector<int64_t> active_sites;
    std::vector<uint8_t> active_hot;
    std::vector<uint8_t> active_cold;
    active_sites.reserve(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        const uint32_t* row = votes.data() + static_cast<size_t>(i) * 6;
        uint8_t hot = 0;
        uint8_t cold = 0;
        for (int ch = 0; ch < 3; ++ch) {
            if (row[2 * ch] >= static_cast<uint32_t>(min_votes)) {
                hot = static_cast<uint8_t>(hot | (1u << ch));
            }
            if (row[2 * ch + 1] >= static_cast<uint32_t>(min_votes)) {
                cold = static_cast<uint8_t>(cold | (1u << ch));
            }
        }
        if (hot | cold) {
            active_sites.push_back(sites[i]);
            active_hot.push_back(hot);
            active_cold.push_back(cold);
        }
    }
    if (active_sites.empty()) {
        return result;
    }
    const SensorComponents comps = sensor_filter_components(
        active_sites.data(), static_cast<int64_t>(active_sites.size()), height, width);
    const int64_t raw_limit = std::max<int64_t>(1, (height * width) / 2);
    int64_t raw_total = 0;
    std::vector<SingleCandidate> singles;
    std::vector<ClusterCandidate> clusters;
    const int64_t comp_count = static_cast<int64_t>(comps.offsets.size()) - 1;
    for (int64_t k = 0; k < comp_count; ++k) {
        const int64_t begin = comps.offsets[static_cast<size_t>(k)];
        const int64_t end = comps.offsets[static_cast<size_t>(k + 1)];
        uint8_t hot = 0;
        uint8_t cold = 0;
        for (int64_t j = begin; j < end; ++j) {
            const int64_t pos = comps.indices[static_cast<size_t>(j)];
            hot = static_cast<uint8_t>(hot | active_hot[static_cast<size_t>(pos)]);
            cold = static_cast<uint8_t>(cold | active_cold[static_cast<size_t>(pos)]);
        }
        if (hot & cold) {
            continue;
        }
        raw_total += end - begin;
        if (raw_total > raw_limit) {
            return result;
        }
        if (end - begin == 1) {
            singles.push_back({active_sites[static_cast<size_t>(comps.indices[static_cast<size_t>(begin)])],
                               hot, cold});
            continue;
        }
        ClusterCandidate cand;
        const int64_t min_r = comps.min_r[static_cast<size_t>(k)];
        const int64_t max_r = comps.max_r[static_cast<size_t>(k)];
        const int64_t min_c = comps.min_c[static_cast<size_t>(k)];
        const int64_t max_c = comps.max_c[static_cast<size_t>(k)];
        cand.bh = max_r - min_r + 1;
        cand.bw = max_c - min_c + 1;
        cand.mask_r = min_r;
        cand.mask_c = min_c;
        cand.mask.assign(static_cast<size_t>(cand.bh * cand.bw), 0);
        for (int64_t j = begin; j < end; ++j) {
            const int64_t site = active_sites[static_cast<size_t>(comps.indices[static_cast<size_t>(j)])];
            cand.mask[static_cast<size_t>((site / width - min_r) * cand.bw + (site % width - min_c))] = 1;
            cand.payload.push_back(site);
        }
        cand.y0 = std::max<int64_t>(0, min_r - 1);
        cand.y1 = std::min<int64_t>(height, max_r + 2);
        cand.x0 = std::max<int64_t>(0, min_c - 1);
        cand.x1 = std::min<int64_t>(width, max_c + 2);
        const int64_t pad_h = cand.y1 - cand.y0;
        const int64_t pad_w = cand.x1 - cand.x0;
        cand.ring.assign(static_cast<size_t>(pad_h * pad_w), 0);
        for (int64_t j = begin; j < end; ++j) {
            const int64_t site = active_sites[static_cast<size_t>(comps.indices[static_cast<size_t>(j)])];
            const int64_t r = site / width;
            const int64_t c = site % width;
            for (int step = 0; step < 8; ++step) {
                const int64_t nr = r + kNeighborDy[step];
                const int64_t nc = c + kNeighborDx[step];
                if (nr < 0 || nr >= height || nc < 0 || nc >= width) {
                    continue;
                }
                if (nr >= min_r && nr <= max_r && nc >= min_c && nc <= max_c
                        && cand.mask[static_cast<size_t>((nr - min_r) * cand.bw + (nc - min_c))]) {
                    continue;
                }
                cand.ring[static_cast<size_t>((nr - cand.y0) * pad_w + (nc - cand.x0))] = 1;
            }
        }
        cand.hot = {static_cast<bool>(hot & 1u), static_cast<bool>(hot & 2u), static_cast<bool>(hot & 4u)};
        cand.cold = {static_cast<bool>(cold & 1u), static_cast<bool>(cold & 2u), static_cast<bool>(cold & 4u)};
        clusters.push_back(std::move(cand));
    }
    // Isolated singles: nbr3 flags per frame, counted against their polarity bits.
    const int64_t single_count = static_cast<int64_t>(singles.size());
    if (single_count > 0) {
        std::vector<int64_t> single_sites(static_cast<size_t>(single_count));
        std::vector<uint8_t> single_hot(static_cast<size_t>(single_count));
        std::vector<uint8_t> single_cold(static_cast<size_t>(single_count));
        for (int64_t i = 0; i < single_count; ++i) {
            single_sites[static_cast<size_t>(i)] = singles[static_cast<size_t>(i)].site;
            single_hot[static_cast<size_t>(i)] = singles[static_cast<size_t>(i)].hot;
            single_cold[static_cast<size_t>(i)] = singles[static_cast<size_t>(i)].cold;
        }
        std::vector<uint32_t> single_votes(static_cast<size_t>(single_count * 6), 0);
        std::vector<uint8_t> single_flags(static_cast<size_t>(single_count));
        for (const auto& frame : frames) {
            eval_frame_sites(frame, single_sites.data(), single_count, channels, 3, false,
                             true, num_threads, single_flags.data());
            parallel_bands(single_count, 512, num_threads, [&](int64_t b0, int64_t b1) {
                for (int64_t i = b0; i < b1; ++i) {
                    const uint8_t f = single_flags[static_cast<size_t>(i)];
                    if (!f) {
                        continue;
                    }
                    const uint8_t hot = single_hot[static_cast<size_t>(i)];
                    const uint8_t cold = single_cold[static_cast<size_t>(i)];
                    uint32_t* row = single_votes.data() + static_cast<size_t>(i) * 6;
                    for (int ch = 0; ch < 3; ++ch) {
                        if (((hot >> ch) & 1u) && ((f >> (2 * ch)) & 1u)) {
                            ++row[2 * ch];
                        }
                        if (((cold >> ch) & 1u) && ((f >> (2 * ch + 1)) & 1u)) {
                            ++row[2 * ch + 1];
                        }
                    }
                }
            });
        }
        for (int64_t i = 0; i < single_count; ++i) {
            const uint32_t* row = single_votes.data() + static_cast<size_t>(i) * 6;
            uint32_t best = 0;
            for (int bit = 0; bit < 6; ++bit) {
                best = std::max(best, row[bit]);
            }
            if (best >= static_cast<uint32_t>(min_votes)) {
                result.isolated.push_back(single_sites[static_cast<size_t>(i)]);
            }
        }
    }
    // Compact clusters: per frame, the component must stand out from its ring
    // for at least one active polarity mode.
    const int64_t cluster_count = static_cast<int64_t>(clusters.size());
    if (cluster_count > 0) {
        std::vector<uint8_t> kept(static_cast<size_t>(cluster_count), 0);
        parallel_bands(cluster_count, 1, num_threads, [&](int64_t b0, int64_t b1) {
            for (int64_t idx = b0; idx < b1; ++idx) {
                const ClusterCandidate& cand = clusters[static_cast<size_t>(idx)];
                std::vector<int> mode_ch;
                std::vector<uint8_t> mode_hot;
                for (int ch = 0; ch < 3; ++ch) {
                    if (cand.hot[static_cast<size_t>(ch)]) {
                        mode_ch.push_back(ch);
                        mode_hot.push_back(1);
                    }
                    if (cand.cold[static_cast<size_t>(ch)]) {
                        mode_ch.push_back(ch);
                        mode_hot.push_back(0);
                    }
                }
                bool ring_present = false;
                for (uint8_t v : cand.ring) {
                    if (v) {
                        ring_present = true;
                        break;
                    }
                }
                if (mode_ch.empty() || !ring_present) {
                    continue;
                }
                std::vector<int> counts(mode_ch.size(), 0);
                const int64_t pad_w = cand.x1 - cand.x0;
                for (const auto& frame : frames) {
                    const int64_t pc = frame.pixel_channels;
                    for (size_t m = 0; m < mode_ch.size(); ++m) {
                        const int plane = channels == 1 ? 0 : mode_ch[m];
                        const uint8_t* base8 = static_cast<const uint8_t*>(frame.data) + plane;
                        const uint16_t* base16 = static_cast<const uint16_t*>(frame.data) + plane;
                        auto at = [&](int64_t y, int64_t x) -> int {
                            const int64_t offset = (y * width + x) * pc;
                            return frame.is_u16 ? static_cast<int>(base16[offset])
                                                : static_cast<int>(base8[offset]);
                        };
                        int comp_min = std::numeric_limits<int>::max();
                        int comp_max = std::numeric_limits<int>::min();
                        for (int64_t yy = 0; yy < cand.bh; ++yy) {
                            for (int64_t xx = 0; xx < cand.bw; ++xx) {
                                if (!cand.mask[static_cast<size_t>(yy * cand.bw + xx)]) {
                                    continue;
                                }
                                const int v = at(cand.mask_r + yy, cand.mask_c + xx);
                                comp_min = std::min(comp_min, v);
                                comp_max = std::max(comp_max, v);
                            }
                        }
                        int ring_min = std::numeric_limits<int>::max();
                        int ring_max = std::numeric_limits<int>::min();
                        for (int64_t yy = 0; yy < cand.y1 - cand.y0; ++yy) {
                            for (int64_t xx = 0; xx < pad_w; ++xx) {
                                if (!cand.ring[static_cast<size_t>(yy * pad_w + xx)]) {
                                    continue;
                                }
                                const int v = at(cand.y0 + yy, cand.x0 + xx);
                                ring_min = std::min(ring_min, v);
                                ring_max = std::max(ring_max, v);
                            }
                        }
                        const int a_val = mode_hot[m] ? comp_max : ring_min;
                        const int b_val = mode_hot[m] ? ring_max : comp_min;
                        const bool hit = frame.is_u16
                            ? (a_val - b_val >= 32 * 257 || ((a_val >> 8) - (b_val >> 8) >= 32))
                            : (a_val - b_val >= 32);
                        if (hit) {
                            ++counts[m];
                        }
                    }
                }
                int best = 0;
                for (int v : counts) {
                    best = std::max(best, v);
                }
                if (best >= min_votes) {
                    kept[static_cast<size_t>(idx)] = 1;
                }
            }
        });
        for (int64_t idx = 0; idx < cluster_count; ++idx) {
            if (!kept[static_cast<size_t>(idx)]) {
                continue;
            }
            const std::vector<int64_t>& payload = clusters[static_cast<size_t>(idx)].payload;
            result.cluster.insert(result.cluster.end(), payload.begin(), payload.end());
        }
    }
    std::sort(result.isolated.begin(), result.isolated.end());
    std::sort(result.cluster.begin(), result.cluster.end());
    const int64_t max_total = std::max<int64_t>(1, (height * width) / 10);
    if (static_cast<int64_t>(result.isolated.size() + result.cluster.size()) > max_total) {
        return SensorVerifyResult{};
    }
    return result;
}
void sensor_repair_frame(const void* src, void* dst, int64_t height, int64_t width,
                         int pixel_channels, int channels, bool is_u16,
                         const int64_t* isolated, int64_t isolated_count,
                         const int64_t* clusters, int64_t cluster_count,
                         const void* cluster_mask, bool cluster_mask_u16,
                         const void* isolated_mask, bool isolated_mask_u16,
                         int radius, int num_threads) {
    if (height <= 0 || width <= 0 || pixel_channels <= 0 || channels <= 0) {
        return;
    }
    if (is_u16) {
        dispatch_repair<uint16_t>(src, dst, height, width, pixel_channels, channels,
                                  isolated, isolated_count, clusters, cluster_count,
                                  cluster_mask, cluster_mask_u16, isolated_mask, isolated_mask_u16,
                                  radius, num_threads);
    } else {
        dispatch_repair<uint8_t>(src, dst, height, width, pixel_channels, channels,
                                 isolated, isolated_count, clusters, cluster_count,
                                 cluster_mask, cluster_mask_u16, isolated_mask, isolated_mask_u16,
                                 radius, num_threads);
    }
}

void sensor_fill_marks(const void* src, void* dst, int64_t height, int64_t width,
                       int pixel_channels, int channels, bool is_u16,
                       const int64_t* sites, int64_t site_count,
                       const uint8_t* bad_mask, int radius, int num_threads) {
    if (height <= 0 || width <= 0 || pixel_channels <= 0 || channels <= 0 ||
        site_count <= 0 || radius < 0) {
        return;
    }
    const int span = 2 * radius + 1;
    std::vector<double> weights(static_cast<size_t>(span) * static_cast<size_t>(span));
    for (int dy = -radius; dy <= radius; ++dy) {
        const size_t row = static_cast<size_t>(dy + radius) * static_cast<size_t>(span);
        for (int dx = -radius; dx <= radius; ++dx) {
            const int d2 = std::max(1, dy * dy + dx * dx);
            const double f = static_cast<double>(d2);
            weights[row + static_cast<size_t>(dx + radius)] = 1.0 / (f * f);
        }
    }
    const double top = is_u16 ? 65535.0 : 255.0;
    auto process = [&](const auto* source, auto* target) {
        using T = std::remove_pointer_t<decltype(target)>;
        parallel_bands(site_count, 512, num_threads, [&](int64_t b0, int64_t b1) {
            std::vector<double> sum(static_cast<size_t>(channels));
            for (int64_t i = b0; i < b1; ++i) {
                const int64_t idx = sites[i];
                if (idx < 0 || idx >= height * width) {
                    continue;
                }
                const int64_t r = idx / width;
                const int64_t c = idx % width;
                for (int ch = 0; ch < channels; ++ch) {
                    sum[static_cast<size_t>(ch)] = 0.0;
                }
                double total = 0.0;
                for (int dy = -radius; dy <= radius; ++dy) {
                    const int64_t y = r + dy;
                    if (y < 0 || y >= height) {
                        continue;
                    }
                    const int64_t row = y * width;
                    const size_t wrow = static_cast<size_t>(dy + radius) * static_cast<size_t>(span);
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const int64_t x = c + dx;
                        if (x < 0 || x >= width) {
                            continue;
                        }
                        const int64_t p = row + x;
                        if (bad_mask[p] != 0) {
                            continue;
                        }
                        const double w = weights[wrow + static_cast<size_t>(dx + radius)];
                        total += w;
                        const int64_t base = p * pixel_channels;
                        for (int ch = 0; ch < channels; ++ch) {
                            sum[static_cast<size_t>(ch)] +=
                                w * static_cast<double>(source[base + ch]);
                        }
                    }
                }
                if (total > 0.0) {
                    const int64_t base = idx * pixel_channels;
                    for (int ch = 0; ch < channels; ++ch) {
                        double value = std::nearbyint(sum[static_cast<size_t>(ch)] / total);
                        if (value < 0.0) {
                            value = 0.0;
                        } else if (value > top) {
                            value = top;
                        }
                        target[base + ch] = static_cast<T>(value);
                    }
                }
            }
        });
    };
    if (is_u16) {
        process(static_cast<const uint16_t*>(src), static_cast<uint16_t*>(dst));
    } else {
        process(static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst));
    }
}

void fixed_marks_judge_u8(
    const uint8_t* patches, int32_t count, int32_t num_marks, int32_t num_pixels,
    int32_t channels, const float* level_mat, const uint8_t* ring_mask,
    const uint8_t* near_mask, int32_t need, float clear_t, float steady_t,
    float alike_t, float alone_t, float far_alone_t, int32_t widest_t,
    uint8_t* out_good, uint8_t* out_cover, int32_t num_threads) {
    if (num_marks <= 0) {
        return;
    }
    const int K = static_cast<int>(num_pixels);
    const int C = static_cast<int>(channels);
    const int P = static_cast<int>(count);
    if (P <= 0 || C <= 0 || K <= 0) {
        std::fill(out_good, out_good + num_marks, static_cast<uint8_t>(0));
        std::fill(out_cover, out_cover + static_cast<size_t>(num_marks) * K,
                  static_cast<uint8_t>(0));
        return;
    }

    std::vector<int> ring_idx;
    std::vector<int> near_idx;
    std::vector<uint8_t> is_ring(static_cast<size_t>(K), 0);
    for (int k = 0; k < K; ++k) {
        if (ring_mask[k] != 0) {
            ring_idx.push_back(k);
            is_ring[static_cast<size_t>(k)] = 1;
        }
        if (near_mask[k] != 0) {
            near_idx.push_back(k);
        }
    }
    const int ring_n = static_cast<int>(ring_idx.size());
    const int near_n = static_cast<int>(near_idx.size());
    if (ring_n <= 0 || near_n <= 0) {
        std::fill(out_good, out_good + num_marks, static_cast<uint8_t>(0));
        std::fill(out_cover, out_cover + static_cast<size_t>(num_marks) * K,
                  static_cast<uint8_t>(0));
        return;
    }

    std::vector<float> level_t(static_cast<size_t>(ring_n) * K);
    for (int k = 0; k < K; ++k) {
        const float* row = level_mat + static_cast<size_t>(k) * ring_n;
        for (int r = 0; r < ring_n; ++r) {
            level_t[static_cast<size_t>(r) * K + k] = row[r];
        }
    }

    auto median_of = [](std::vector<float>& values, int n) -> float {
        std::sort(values.begin(), values.begin() + n);
        if (n % 2 == 1) {
            return values[static_cast<size_t>(n / 2)];
        }
        return 0.5f * (values[static_cast<size_t>(n / 2 - 1)]
                       + values[static_cast<size_t>(n / 2)]);
    };

    const size_t photo_stride = static_cast<size_t>(num_marks) * K * C;
    const size_t mark_stride = static_cast<size_t>(K) * C;
    const int scratch_n = std::max(P, ring_n);

    parallel_bands(num_marks, 8, num_threads, [&](int64_t m0, int64_t m1) {
        std::vector<float> lev(static_cast<size_t>(P) * C * K);
        std::vector<float> dot(static_cast<size_t>(K));
        std::vector<float> ring_vals(static_cast<size_t>(ring_n));
        std::vector<float> scratch(static_cast<size_t>(scratch_n));
        std::vector<float> max_near(static_cast<size_t>(P) * C);
        std::vector<float> min_near(static_cast<size_t>(P) * C);
        std::vector<float> contrast(static_cast<size_t>(P) * C);
        std::vector<float> usual(static_cast<size_t>(C));
        std::vector<float> sign(static_cast<size_t>(C));
        std::vector<float> around(static_cast<size_t>(P));
        std::vector<float> alone(static_cast<size_t>(P));
        std::vector<float> alike(static_cast<size_t>(P));
        std::vector<float> cover_t(static_cast<size_t>(P));
        std::vector<float> med_main(static_cast<size_t>(K));

        for (int64_t mi = m0; mi < m1; ++mi) {
            const int m = static_cast<int>(mi);
            for (int p = 0; p < P; ++p) {
                const uint8_t* photo_patch =
                    patches + static_cast<size_t>(p) * photo_stride
                    + static_cast<size_t>(m) * mark_stride;
                for (int c = 0; c < C; ++c) {
                    for (int r = 0; r < ring_n; ++r) {
                        ring_vals[static_cast<size_t>(r)] =
                            static_cast<float>(photo_patch[
                                static_cast<size_t>(ring_idx[static_cast<size_t>(r)]) * C + c]);
                    }
                    std::fill(dot.begin(), dot.end(), 0.0f);
                    for (int r = 0; r < ring_n; ++r) {
                        const float coef = ring_vals[static_cast<size_t>(r)];
                        const float* row = level_t.data() + static_cast<size_t>(r) * K;
                        for (int k = 0; k < K; ++k) {
                            dot[static_cast<size_t>(k)] += coef * row[k];
                        }
                    }
                    float* lev_pc = lev.data()
                        + (static_cast<size_t>(p) * C + c) * K;
                    for (int k = 0; k < K; ++k) {
                        lev_pc[k] = static_cast<float>(
                            photo_patch[static_cast<size_t>(k) * C + c])
                            - dot[static_cast<size_t>(k)];
                    }
                    float mx = -std::numeric_limits<float>::infinity();
                    float mn = std::numeric_limits<float>::infinity();
                    for (int r = 0; r < near_n; ++r) {
                        const float v = lev_pc[near_idx[static_cast<size_t>(r)]];
                        if (v > mx) {
                            mx = v;
                        }
                        if (v < mn) {
                            mn = v;
                        }
                    }
                    max_near[static_cast<size_t>(p) * C + c] = mx;
                    min_near[static_cast<size_t>(p) * C + c] = mn;
                }
            }

            for (int c = 0; c < C; ++c) {
                for (int p = 0; p < P; ++p) {
                    scratch[static_cast<size_t>(p)] =
                        max_near[static_cast<size_t>(p) * C + c];
                }
                const float med_max = median_of(scratch, P);
                for (int p = 0; p < P; ++p) {
                    scratch[static_cast<size_t>(p)] =
                        min_near[static_cast<size_t>(p) * C + c];
                }
                const float med_min = median_of(scratch, P);
                sign[static_cast<size_t>(c)] = (med_max >= -med_min) ? 1.0f : -1.0f;
                const float sgn = sign[static_cast<size_t>(c)];
                for (int p = 0; p < P; ++p) {
                    contrast[static_cast<size_t>(p) * C + c] =
                        sgn > 0.0f
                        ? max_near[static_cast<size_t>(p) * C + c]
                        : -min_near[static_cast<size_t>(p) * C + c];
                }
                for (int p = 0; p < P; ++p) {
                    scratch[static_cast<size_t>(p)] =
                        contrast[static_cast<size_t>(p) * C + c];
                }
                usual[static_cast<size_t>(c)] = median_of(scratch, P);
            }

            int best_c = 0;
            for (int c = 1; c < C; ++c) {
                if (usual[static_cast<size_t>(c)] > usual[static_cast<size_t>(best_c)]) {
                    best_c = c;
                }
            }
            const float usual_best = usual[static_cast<size_t>(best_c)];
            const float sgn_best = sign[static_cast<size_t>(best_c)];

            for (int p = 0; p < P; ++p) {
                const float* lp = lev.data()
                    + (static_cast<size_t>(p) * C + best_c) * K;
                for (int r = 0; r < ring_n; ++r) {
                    scratch[static_cast<size_t>(r)] =
                        std::fabs(lp[ring_idx[static_cast<size_t>(r)]]);
                }
                std::sort(scratch.begin(), scratch.begin() + ring_n);
                const double pos = 0.95 * static_cast<double>(ring_n - 1);
                const int lo = static_cast<int>(std::floor(pos));
                const int hi = std::min(lo + 1, ring_n - 1);
                const double value = static_cast<double>(scratch[static_cast<size_t>(lo)])
                    + (pos - static_cast<double>(lo))
                    * (static_cast<double>(scratch[static_cast<size_t>(hi)])
                       - static_cast<double>(scratch[static_cast<size_t>(lo)]));
                around[static_cast<size_t>(p)] = static_cast<float>(value);
                alone[static_cast<size_t>(p)] =
                    contrast[static_cast<size_t>(p) * C + best_c]
                    / std::max(around[static_cast<size_t>(p)], 1.0f);
            }

            for (int k = 0; k < K; ++k) {
                for (int p = 0; p < P; ++p) {
                    const float* lp = lev.data()
                        + (static_cast<size_t>(p) * C + best_c) * K;
                    scratch[static_cast<size_t>(p)] = lp[k] * sgn_best;
                }
                med_main[static_cast<size_t>(k)] = median_of(scratch, P);
            }

            int wide_cnt = 0;
            for (int k = 0; k < K; ++k) {
                if (is_ring[static_cast<size_t>(k)] == 0
                        && med_main[static_cast<size_t>(k)] >= 0.5f * usual_best) {
                    ++wide_cnt;
                }
            }

            double med_norm_sq = 0.0;
            for (int r = 0; r < near_n; ++r) {
                const double v = med_main[static_cast<size_t>(near_idx[static_cast<size_t>(r)])];
                med_norm_sq += v * v;
            }
            const double med_norm = std::sqrt(med_norm_sq);
            int same_cnt = 0;
            for (int p = 0; p < P; ++p) {
                const float* lp = lev.data()
                    + (static_cast<size_t>(p) * C + best_c) * K;
                double dot_near = 0.0;
                double main_norm_sq = 0.0;
                for (int r = 0; r < near_n; ++r) {
                    const int k = near_idx[static_cast<size_t>(r)];
                    const double a = static_cast<double>(lp[k] * sgn_best);
                    const double b = static_cast<double>(med_main[static_cast<size_t>(k)]);
                    dot_near += a * b;
                    main_norm_sq += a * a;
                }
                const double main_norm = std::sqrt(main_norm_sq);
                const double denom = std::max(main_norm * med_norm, 1e-3);
                alike[static_cast<size_t>(p)] = static_cast<float>(dot_near / denom);

                const float steady = steady_t * usual_best;
                if (contrast[static_cast<size_t>(p) * C + best_c] >= steady
                        && (alike[static_cast<size_t>(p)] >= alike_t
                            || alone[static_cast<size_t>(p)] >= far_alone_t)) {
                    ++same_cnt;
                }
            }

            for (int p = 0; p < P; ++p) {
                scratch[static_cast<size_t>(p)] = alone[static_cast<size_t>(p)];
            }
            const float median_alone = median_of(scratch, P);
            const bool good = usual_best >= clear_t
                && same_cnt >= need
                && median_alone >= alone_t
                && wide_cnt <= widest_t;
            out_good[static_cast<size_t>(m)] = good ? static_cast<uint8_t>(1)
                                                     : static_cast<uint8_t>(0);

            const float lim = std::max(3.0f, 0.08f * usual_best);
            for (int p = 0; p < P; ++p) {
                cover_t[static_cast<size_t>(p)] =
                    std::max(lim, 1.5f * around[static_cast<size_t>(p)]);
            }
            uint8_t* cover_row = out_cover + static_cast<size_t>(m) * K;
            for (int k = 0; k < K; ++k) {
                if (is_ring[static_cast<size_t>(k)] != 0) {
                    cover_row[k] = 0;
                    continue;
                }
                int hits = 0;
                for (int p = 0; p < P; ++p) {
                    float peak = 0.0f;
                    for (int c = 0; c < C; ++c) {
                        const float* lp = lev.data()
                            + (static_cast<size_t>(p) * C + c) * K;
                        const float v = std::fabs(lp[k]);
                        if (v > peak) {
                            peak = v;
                        }
                    }
                    if (peak >= cover_t[static_cast<size_t>(p)]) {
                        ++hits;
                    }
                }
                cover_row[k] = hits >= 2 ? static_cast<uint8_t>(1)
                                         : static_cast<uint8_t>(0);
            }
        }
    });
}

}
