#include "compositing_kernels_py.hpp"
#include "compositing_kernels.hpp"
#include <nanobind/ndarray.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace openfocus {
namespace { namespace nb = nanobind;
using Input = nb::ndarray<nb::ro, nb::device::cpu>;
using Output = nb::ndarray<nb::device::cpu>;
int kind(const nb::dlpack::dtype& d) { if (d == nb::dtype<uint8_t>()) return 0; if (d == nb::dtype<uint16_t>()) return 1; if (d == nb::dtype<float>()) return 2; throw std::invalid_argument("expected uint8, uint16, or float32"); }
int32_t dim(int64_t n) { if (n < 0 || n > std::numeric_limits<int32_t>::max()) throw std::invalid_argument("dimension exceeds int32 range"); return static_cast<int32_t>(n); }
int blend_py(Output base, Input ring, Input fill, float opacity, float maximum, bool white_ink, int threads) {
    if ((base.ndim() != 2 && base.ndim() != 3) || ring.ndim() != 2 || fill.ndim() != 2) throw std::invalid_argument("base must be 2-D/3-D; ring and fill must be 2-D");
    const int32_t h = dim(base.shape(0)), w = dim(base.shape(1)), ch = base.ndim() == 3 ? dim(base.shape(2)) : 1;
    if (ch != 1 && ch != 3 && ch != 4) throw std::invalid_argument("base channels must be 1, 3, or 4");
    if (ring.shape(0) != h || ring.shape(1) != w || fill.shape(0) != h || fill.shape(1) != w || ring.dtype() != nb::dtype<uint8_t>() || fill.dtype() != nb::dtype<uint8_t>()) throw std::invalid_argument("ring/fill must be matching uint8 planes");
    auto valid_plane = [](Input a) { return a.stride(1) == 1 && a.stride(0) >= static_cast<int64_t>(a.shape(1)); };
    if (!valid_plane(ring) || !valid_plane(fill)) throw std::invalid_argument("ring/fill require unit column stride and positive row stride");
    if (base.ndim() == 3 && base.stride(2) != 1) throw std::invalid_argument("base innermost stride must be one");
    if (base.ndim() == 2 && base.stride(1) != 1) throw std::invalid_argument("base innermost stride must be one");
    const int64_t row_stride = base.stride(0);
    const int k = kind(base.dtype());
    if (base.ndim() == 3 && base.stride(1) != ch) throw std::invalid_argument("base pixels must be packed");
    void* bp = base.data(); const auto* rp = static_cast<const uint8_t*>(ring.data()); const auto* fp = static_cast<const uint8_t*>(fill.data());
    nb::gil_scoped_release release;
    return of_watermark_blend_patch(bp, row_stride, rp, ring.stride(0), fp, fill.stride(0), h, w, ch, k, opacity, maximum, white_ink, threads);
}
int composite_py(Input src, Output dst, nb::object alpha_obj, double ox, double oy, double sx, double sy, int threads) {
    if ((src.ndim() != 3) || src.dtype() != nb::dtype<uint8_t>() || (src.shape(2) != 3 && src.shape(2) != 4)) throw std::invalid_argument("src must be uint8 BGR or BGRA");
    const int32_t h = dim(src.shape(0)), w = dim(src.shape(1)), ch = dim(src.shape(2));
    if (src.stride(2) != 1 || src.stride(1) != ch || dst.ndim() != 3 || dst.dtype() != nb::dtype<uint8_t>() || dst.shape(0) != h || dst.shape(1) != w || dst.shape(2) != 3 || dst.stride(2) != 1 || dst.stride(1) != 3 || (h > 1 && dst.stride(0) != static_cast<int64_t>(w) * 3)) throw std::invalid_argument("invalid packed dst or source layout");
    const uint8_t* alpha = nullptr; int64_t as = 0;
    if (ch == 3) { if (alpha_obj.is_none()) throw std::invalid_argument("3-channel src requires alpha_plane"); Input a = nb::cast<Input>(alpha_obj); if (a.ndim() != 2 || a.dtype() != nb::dtype<uint8_t>() || a.shape(0) != h || a.shape(1) != w || a.stride(1) != 1) throw std::invalid_argument("alpha_plane must be matching uint8 HxW"); alpha = static_cast<const uint8_t*>(a.data()); as = a.stride(0); }
    else if (!alpha_obj.is_none()) throw std::invalid_argument("BGRA src uses embedded alpha");
    const auto* sp = static_cast<const uint8_t*>(src.data()); auto* dp = static_cast<uint8_t*>(dst.data());
    nb::gil_scoped_release release; return of_composite_checkerboard_alpha(sp, src.stride(0), alpha, as, dp, h, w, ch, ox, oy, sx, sy, threads);
}
int unsharp_py(Input src, Output dst, float amount, int threads) {
    if ((src.ndim() != 2 && src.ndim() != 3) || src.dtype() != dst.dtype() || (dst.ndim() != src.ndim())) throw std::invalid_argument("src/dst must have matching 2-D/3-D dtype");
    const int32_t h = dim(src.shape(0)), w = dim(src.shape(1)), ch = src.ndim() == 3 ? dim(src.shape(2)) : 1;
    if (ch != 1 && ch != 3 && ch != 4) throw std::invalid_argument("channels must be 1, 3, or 4");
    if (dst.shape(0) != h || dst.shape(1) != w || (src.ndim() == 3 && dst.shape(2) != ch) || (h > 1 && (src.stride(0) != static_cast<int64_t>(w) * ch || dst.stride(0) != static_cast<int64_t>(w) * ch)) || !((src.ndim() == 2 && src.stride(1) == 1 && dst.stride(1) == 1) || (src.ndim() == 3 && src.stride(2) == 1 && dst.stride(2) == 1 && src.stride(1) == ch && dst.stride(1) == ch))) throw std::invalid_argument("src/dst must be packed and shape matched");
    const int k = kind(src.dtype()); const void* sp = src.data(); void* dp = dst.data();
    nb::gil_scoped_release release; return of_unsharp_mask_sigma1(sp, dp, h, w, ch, k, amount, threads);
}
int32_t mask_rasterize_py(int32_t left, int32_t top, int32_t right, int32_t bottom, Input source_3x3, Input clip_mats, Input clip_dims, Input seg_geom, Input seg_boxes, Input seg_erase, Output out_painted, int threads) {
    if (right < left || bottom < top) throw std::invalid_argument("invalid tile bounds");
    const int32_t th = bottom - top, tw = right - left;
    if (source_3x3.ndim() != 1 || source_3x3.shape(0) != 9 || source_3x3.dtype() != nb::dtype<double>() || source_3x3.stride(0) != 1) throw std::invalid_argument("source_3x3 must be packed float64[9]");
    if (clip_mats.ndim() != 2 || clip_mats.shape(1) != 9 || clip_mats.dtype() != nb::dtype<double>() || (clip_mats.shape(0) > 0 && clip_mats.stride(1) != 1) || (clip_mats.shape(0) > 1 && clip_mats.stride(0) != 9)) throw std::invalid_argument("clip_mats must be packed float64[K,9]");
    if (clip_dims.ndim() != 2 || clip_dims.shape(0) != clip_mats.shape(0) || clip_dims.shape(1) != 2 || clip_dims.dtype() != nb::dtype<int32_t>() || (clip_dims.shape(0) > 0 && clip_dims.stride(1) != 1) || (clip_dims.shape(0) > 1 && clip_dims.stride(0) != 2)) throw std::invalid_argument("clip_dims must be packed int32[K,2]");
    if (seg_geom.ndim() != 2 || seg_geom.shape(1) != 6 || seg_geom.dtype() != nb::dtype<double>() || (seg_geom.shape(0) > 0 && seg_geom.stride(1) != 1) || (seg_geom.shape(0) > 1 && seg_geom.stride(0) != 6)) throw std::invalid_argument("seg_geom must be packed float64[S,6]");
    if (seg_boxes.ndim() != 2 || seg_boxes.shape(0) != seg_geom.shape(0) || seg_boxes.shape(1) != 4 || seg_boxes.dtype() != nb::dtype<int32_t>() || (seg_boxes.shape(0) > 0 && seg_boxes.stride(1) != 1) || (seg_boxes.shape(0) > 1 && seg_boxes.stride(0) != 4)) throw std::invalid_argument("seg_boxes must be packed int32[S,4]");
    if (seg_erase.ndim() != 1 || seg_erase.shape(0) != seg_geom.shape(0) || seg_erase.dtype() != nb::dtype<uint8_t>() || (seg_erase.shape(0) > 1 && seg_erase.stride(0) != 1)) throw std::invalid_argument("seg_erase must be packed uint8[S]");
    if (out_painted.ndim() != 2 || out_painted.shape(0) != th || out_painted.shape(1) != tw || out_painted.dtype() != nb::dtype<uint8_t>() || (th > 0 && tw > 0 && out_painted.stride(1) != 1) || (th > 1 && out_painted.stride(0) != tw)) throw std::invalid_argument("out_painted must be packed uint8[H,W]");
    const int32_t n_clips = dim(clip_mats.shape(0)), n_segs = dim(seg_geom.shape(0));
    const double* sp = static_cast<const double*>(source_3x3.data());
    const double* cm = static_cast<const double*>(clip_mats.data());
    const int32_t* cd = static_cast<const int32_t*>(clip_dims.data());
    const double* sg = static_cast<const double*>(seg_geom.data());
    const int32_t* sb = static_cast<const int32_t*>(seg_boxes.data());
    const uint8_t* se = static_cast<const uint8_t*>(seg_erase.data());
    auto* op = static_cast<uint8_t*>(out_painted.data());
    nb::gil_scoped_release release;
    return of_mask_rasterize_tile_u8(left, top, right, bottom, sp, cm, cd, n_clips, sg, sb, se, n_segs, op, threads);
}
}
void register_compositing_kernels(nb::module_& m) {
 m.def("of_watermark_blend_patch", &blend_py, nb::arg("base"), nb::arg("ring"), nb::arg("fill"), nb::arg("opacity"), nb::arg("maximum"), nb::arg("white_ink"), nb::arg("num_threads") = 0);
 m.def("of_composite_checkerboard_alpha", &composite_py, nb::arg("src"), nb::arg("dst"), nb::arg("alpha_plane") = nb::none(), nb::arg("origin_x") = 0.0, nb::arg("origin_y") = 0.0, nb::arg("scale_x") = 1.0, nb::arg("scale_y") = 1.0, nb::arg("num_threads") = 0);
 m.def("of_unsharp_mask_sigma1", &unsharp_py, nb::arg("src"), nb::arg("dst"), nb::arg("amount"), nb::arg("num_threads") = 0);
 m.def("of_mask_rasterize_tile_u8", &mask_rasterize_py, nb::arg("left"), nb::arg("top"), nb::arg("right"), nb::arg("bottom"), nb::arg("source_3x3"), nb::arg("clip_mats"), nb::arg("clip_dims"), nb::arg("seg_geom"), nb::arg("seg_boxes"), nb::arg("seg_erase"), nb::arg("out_painted"), nb::arg("num_threads") = 0);
}
}
