#pragma once

#include <cstdint>

namespace openfocus {
namespace bayer_ahd_rows {

struct ColorRow {
    const uint16_t* above;
    const uint16_t* centre;
    const uint16_t* below;
    const uint16_t* green_above;
    const uint16_t* green_centre;
    const uint16_t* green_below;
    uint16_t* red;
    uint16_t* blue;
    int16_t* lab_l;
    int16_t* lab_a;
    int16_t* lab_b;
    int green_parity;
    int row_color;
    const float (*xyz_cam)[3];
    const float* cube_root;
};

struct HomogeneityRow {
    const int16_t* lab[2][3][3];
    uint8_t* homo[2];
};

struct CombineRow {
    const uint8_t* homo[2][3];
    const uint16_t* red[2];
    const uint16_t* green[2];
    const uint16_t* blue[2];
    uint16_t* rgb;
};

int color_row_avx2(const ColorRow& row, int x, int x_end);
int homogeneity_row_avx2(const HomogeneityRow& row, int x, int x_end);
int combine_row_avx2(const CombineRow& row, int x, int x_end);

}
}
