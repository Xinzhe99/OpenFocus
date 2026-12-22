#pragma once

#include "openfocus_ab.hpp"

#include <cstdint>
#include <vector>

namespace openfocus {
namespace ab_detail {

struct OpenFocusRowScratch {
    std::vector<uint16_t> depth_first_u16, gray_strip, pooled_detail;
    std::vector<uint32_t> depth_first_u32, depth_acc;
    std::vector<int32_t> detail_columns;
    std::vector<float> resample_row;
};

inline int64_t read_int(const ArrayView& v, int64_t y, int64_t x, int64_t c = 0) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + (v.ndim == 3 ? c * v.stride[2] : 0);
    if (v.itemsize == 1) {
        return static_cast<const uint8_t*>(v.data)[off];
    }
    if (v.itemsize == 2) {
        return static_cast<const uint16_t*>(v.data)[off];
    }
    return static_cast<const int32_t*>(v.data)[off];
}

inline void write_int(const ArrayView& v, int64_t y, int64_t x, int64_t val, int64_t c = 0) {
    const int64_t off = y * v.stride[0] + x * v.stride[1] + (v.ndim == 3 ? c * v.stride[2] : 0);
    if (v.itemsize == 1) {
        static_cast<uint8_t*>(v.data)[off] = static_cast<uint8_t>(val);
    } else if (v.itemsize == 2) {
        static_cast<uint16_t*>(v.data)[off] = static_cast<uint16_t>(val);
    } else {
        static_cast<int32_t*>(v.data)[off] = static_cast<int32_t>(val);
    }
}

inline int64_t read_2d(const ArrayView& v, int64_t y, int64_t x) {
    const int64_t off = y * v.stride[0] + x * v.stride[1];
    return (v.itemsize == 2)
        ? static_cast<int64_t>(static_cast<const uint16_t*>(v.data)[off])
        : static_cast<int64_t>(static_cast<const int32_t*>(v.data)[off]);
}

inline void write_2d(const ArrayView& v, int64_t y, int64_t x, int64_t val) {
    const int64_t off = y * v.stride[0] + x * v.stride[1];
    if (v.itemsize == 2) {
        static_cast<uint16_t*>(v.data)[off] = static_cast<uint16_t>(val);
    } else {
        static_cast<int32_t*>(v.data)[off] = static_cast<int32_t>(val);
    }
}

}  // namespace ab_detail
}  // namespace openfocus
