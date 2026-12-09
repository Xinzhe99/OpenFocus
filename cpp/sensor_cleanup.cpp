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
                        if constexpr (is_u16) {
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
                    uint8_t patch[49];
                    int k = 0;
                    for (int dy = -3; dy <= 3; ++dy) {
                        const T* rowp = image + ((cr + dy) * w) * pc + ch;
                        for (int dx = -3; dx <= 3; ++dx) {
                            patch[k++] = static_cast<uint8_t>(high_byte(rowp[(cc + dx) * pc]));
                        }
                    }
                    std::nth_element(patch, patch + 24, patch + 49);
                    const int diff = high_byte(image[center_offset + ch]) - static_cast<int>(patch[24]);
                    hot = diff >= 32;
                    cold = diff <= -32;
                }
                if (!use_median7 || is_u16) {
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
                    if constexpr (is_u16) {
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

}
