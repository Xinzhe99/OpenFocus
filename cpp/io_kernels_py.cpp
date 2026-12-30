#include "io_kernels_py.hpp"

#include "io_kernels.hpp"

#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

#include <cstdint>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstAnyCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;
using ConstU8ContigArray =
        nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using U8ContigArray =
        nb::ndarray<std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using ConstU8Array1D =
        nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::device::cpu>;
using ConstU8Array2D =
        nb::ndarray<const std::uint8_t, nb::ndim<2>, nb::device::cpu>;
using ConstU16Array2D =
        nb::ndarray<const std::uint16_t, nb::ndim<2>, nb::device::cpu>;
using ContigArray = nb::ndarray<nb::device::cpu, nb::c_contig>;

template <typename NDArray>
ArrayView make_view(const NDArray& arr) {
    ArrayView view{};
    view.data = const_cast<void*>(static_cast<const void*>(arr.data()));
    view.ndim = static_cast<int>(arr.ndim());
    if (view.ndim < 1 || view.ndim > 3) {
        throw std::invalid_argument("Unsupported array ndim");
    }
    for (int i = 0; i < view.ndim; ++i) {
        view.shape[i] = static_cast<int64_t>(arr.shape(i));
        view.stride[i] = static_cast<int64_t>(arr.stride(i));
    }
    const auto dt = arr.dtype();
    if (dt == nb::dtype<uint8_t>()) {
        view.itemsize = 1;
    } else if (dt == nb::dtype<uint16_t>()) {
        view.itemsize = 2;
    } else if (dt == nb::dtype<int16_t>()) {
        view.itemsize = 2;
        view.is_signed = true;
    } else if (dt == nb::dtype<int32_t>()) {
        view.itemsize = 4;
        view.is_signed = true;
    } else if (dt == nb::dtype<int64_t>()) {
        view.itemsize = 8;
        view.is_signed = true;
    } else if (dt == nb::dtype<float>()) {
        view.itemsize = 4;
        view.is_signed = true;
        view.is_float = true;
    } else if (dt == nb::dtype<double>()) {
        view.itemsize = 8;
        view.is_signed = true;
        view.is_float = true;
    } else {
        throw std::invalid_argument("Unsupported ndarray dtype");
    }
    return view;
}

void of_io_tiff_postprocess_inplace_py(ContigArray arr, bool byteswap, bool unpredict_hdiff,
                                       bool swap_rb, int num_threads) {
    const ArrayView view = make_view(arr);
    nb::gil_scoped_release release;
    io::tiff_postprocess_inplace(view, byteswap, unpredict_hdiff, swap_rb, num_threads);
}

nb::bytes to_nb_bytes(const std::vector<std::uint8_t>& bytes) {
    if (bytes.empty()) {
        return nb::bytes("", 0);
    }
    return nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

nb::bytes of_io_packbits_encode_py(ConstU8ContigArray src) {
    const ArrayView src_view = make_view(src);
    std::vector<std::uint8_t> out;
    {
        nb::gil_scoped_release release;
        out = io::packbits_encode(src_view);
    }
    return to_nb_bytes(out);
}

std::tuple<nb::bytes, nb::bytes> of_io_packbits_encode_rows_py(
    ConstU8Array2D src,
    int32_t count_bytes
) {
    const ArrayView src_view = make_view(src);
    std::vector<std::uint8_t> counts;
    std::vector<std::uint8_t> packed;
    {
        nb::gil_scoped_release release;
        auto result = io::packbits_encode_rows(src_view, count_bytes);
        counts = std::move(result.first);
        packed = std::move(result.second);
    }
    return {to_nb_bytes(counts), to_nb_bytes(packed)};
}

int32_t of_io_png_scanline_opaque_py(ConstU8Array1D buf, int64_t offset, int64_t row_bytes,
                                     int64_t row_idx, int64_t bpp, int64_t sample_bytes) {
    const ArrayView buf_view = make_view(buf);
    nb::gil_scoped_release release;
    return io::png_scanline_opaque(buf_view, offset, row_bytes, row_idx, bpp, sample_bytes);
}

int64_t of_io_packbits_decode_py(ConstU8ContigArray src, U8ContigArray dst) {
    const ArrayView src_view = make_view(src);
    const ArrayView dst_view = make_view(dst);
    nb::gil_scoped_release release;
    return io::packbits_decode(src_view, dst_view);
}

void of_io_psd_score_rows_py(ConstAnyCpuArray src, ConstAnyCpuArray reference,
                             ConstAnyCpuArray lap, AnyCpuArray out) {
    const ArrayView sv = make_view(src);
    const ArrayView rv = make_view(reference);
    const ArrayView lv = make_view(lap);
    const ArrayView ov = make_view(out);
    nb::gil_scoped_release release;
    io::psd_score_rows(sv, rv, lv, ov);
}

void of_io_psd_winner_update_py(ConstAnyCpuArray score, AnyCpuArray best, AnyCpuArray winner,
                                int64_t frame_index) {
    const ArrayView sv = make_view(score);
    const ArrayView bv = make_view(best);
    const ArrayView wv = make_view(winner);
    nb::gil_scoped_release release;
    io::psd_winner_update(sv, bv, wv, frame_index);
}

void of_io_bayer_luma_half_py(
        nb::ndarray<const std::uint16_t, nb::ndim<2>, nb::device::cpu> vis,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        ContigArray srgb_lut, ContigArray out, int num_threads) {
    const ArrayView vis_view = make_view(vis);
    const ArrayView lut_view = make_view(srgb_lut);
    const ArrayView out_view = make_view(out);
    nb::gil_scoped_release release;
    io::bayer_luma_half(vis_view, rr, rc, g0r, g0c, g1r, g1c, br, bc,
                        blk_r, blk_g0, blk_g1, blk_b, white_val, wb_r, wb_b, exp_shift,
                        lut_view, out_view, num_threads);
}

void of_io_bayer_bgr_half_py(
        nb::ndarray<const std::uint16_t, nb::ndim<2>, nb::device::cpu> vis,
        int rr, int rc, int g0r, int g0c, int g1r, int g1c, int br, int bc,
        double blk_r, double blk_g0, double blk_g1, double blk_b,
        double white_val, double wb_r, double wb_b, double exp_shift,
        ContigArray srgb_lut, ContigArray out, int num_threads) {
    const ArrayView vis_view = make_view(vis);
    const ArrayView lut_view = make_view(srgb_lut);
    const ArrayView out_view = make_view(out);
    nb::gil_scoped_release release;
    io::bayer_bgr_half(vis_view, rr, rc, g0r, g0c, g1r, g1c, br, bc,
                       blk_r, blk_g0, blk_g1, blk_b, white_val, wb_r, wb_b, exp_shift,
                       lut_view, out_view, num_threads);
}

void of_io_mono_luma_full_py(
        ConstU16Array2D vis, ContigArray srgb_lut, ContigArray out,
        double black_val, double white_val, double exp_shift, int num_threads) {
    const ArrayView vis_view = make_view(vis);
    const ArrayView lut_view = make_view(srgb_lut);
    const ArrayView out_view = make_view(out);
    nb::gil_scoped_release release;
    io::mono_luma_full(vis_view, black_val, white_val, exp_shift, lut_view, out_view, num_threads);
}

void of_io_xtrans_luma_half_py(
        nb::ndarray<const std::uint16_t, nb::ndim<2>, nb::device::cpu> vis,
        nb::ndarray<const std::uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> colors_6x6,
        double blk_r, double blk_g, double blk_b,
        double white_val, double wb_r, double wb_g, double wb_b, double exp_shift,
        ContigArray srgb_lut, ContigArray out, int num_threads) {
    const ArrayView vis_view = make_view(vis);
    const ArrayView colors_view = make_view(colors_6x6);
    const ArrayView lut_view = make_view(srgb_lut);
    const ArrayView out_view = make_view(out);
    nb::gil_scoped_release release;
    io::xtrans_luma_half(vis_view, colors_view, blk_r, blk_g, blk_b,
                         white_val, wb_r, wb_g, wb_b, exp_shift,
                         lut_view, out_view, num_threads);
}

void of_io_psd_build_layer_mask_py(
        ConstAnyCpuArray winner_map, int32_t layer_idx, int32_t ox, int32_t oy,
        ContigArray out_mask, int num_threads) {
    const ArrayView winner_view = make_view(winner_map);
    const ArrayView out_view = make_view(out_mask);
    nb::gil_scoped_release release;
    io::psd_build_layer_mask(winner_view, layer_idx, ox, oy, out_view, num_threads);
}

}  // namespace

void register_io_kernels(nb::module_& m) {
    m.def("of_io_tiff_postprocess_inplace", &of_io_tiff_postprocess_inplace_py,
          nb::arg("arr"), nb::arg("byteswap") = false,
          nb::arg("unpredict_hdiff") = false, nb::arg("swap_rb") = false,
          nb::arg("num_threads") = 0);
    m.def("of_io_packbits_encode", &of_io_packbits_encode_py,
          nb::arg("src"));
    m.def("of_io_packbits_encode_rows", &of_io_packbits_encode_rows_py,
          nb::arg("src"), nb::arg("count_bytes"));
    m.def("of_io_packbits_decode", &of_io_packbits_decode_py,
          nb::arg("src"), nb::arg("dst"));
    m.def("of_io_png_scanline_opaque", &of_io_png_scanline_opaque_py,
          nb::arg("buf"), nb::arg("offset"), nb::arg("row_bytes"),
          nb::arg("row_idx"), nb::arg("bpp"), nb::arg("sample_bytes"));
    m.def("of_io_psd_score_rows", &of_io_psd_score_rows_py,
          nb::arg("src"), nb::arg("reference"), nb::arg("lap"), nb::arg("out"));
    m.def("of_io_psd_winner_update", &of_io_psd_winner_update_py,
          nb::arg("score"), nb::arg("best"), nb::arg("winner"), nb::arg("frame_index"));
    m.def("of_io_psd_build_layer_mask", &of_io_psd_build_layer_mask_py,
          nb::arg("winner_map"), nb::arg("layer_idx"),
          nb::arg("ox"), nb::arg("oy"), nb::arg("out_mask"),
          nb::arg("num_threads") = 0);
    m.def("of_io_bayer_luma_half", &of_io_bayer_luma_half_py,
          nb::arg("vis"), nb::arg("rr"), nb::arg("rc"),
          nb::arg("g0r"), nb::arg("g0c"), nb::arg("g1r"), nb::arg("g1c"),
          nb::arg("br"), nb::arg("bc"),
          nb::arg("blk_r"), nb::arg("blk_g0"), nb::arg("blk_g1"), nb::arg("blk_b"),
          nb::arg("white_val"), nb::arg("wb_r"), nb::arg("wb_b"), nb::arg("exp_shift"),
          nb::arg("srgb_lut"), nb::arg("out"), nb::arg("num_threads") = 0);
    m.def("of_io_bayer_bgr_half", &of_io_bayer_bgr_half_py,
          nb::arg("vis"), nb::arg("rr"), nb::arg("rc"),
          nb::arg("g0r"), nb::arg("g0c"), nb::arg("g1r"), nb::arg("g1c"),
          nb::arg("br"), nb::arg("bc"),
          nb::arg("blk_r"), nb::arg("blk_g0"), nb::arg("blk_g1"), nb::arg("blk_b"),
          nb::arg("white_val"), nb::arg("wb_r"), nb::arg("wb_b"), nb::arg("exp_shift"),
          nb::arg("srgb_lut"), nb::arg("out"), nb::arg("num_threads") = 0);
    m.def("of_io_mono_luma_full", &of_io_mono_luma_full_py,
          nb::arg("vis"), nb::arg("srgb_lut"), nb::arg("out"),
          nb::arg("black_val"), nb::arg("white_val"), nb::arg("exp_shift"),
          nb::arg("num_threads") = 0);
    m.def("of_io_xtrans_luma_half", &of_io_xtrans_luma_half_py,
          nb::arg("vis"), nb::arg("colors_6x6"),
          nb::arg("blk_r"), nb::arg("blk_g"), nb::arg("blk_b"),
          nb::arg("white_val"), nb::arg("wb_r"), nb::arg("wb_g"), nb::arg("wb_b"),
          nb::arg("exp_shift"), nb::arg("srgb_lut"), nb::arg("out"),
          nb::arg("num_threads") = 0);
}

}  // namespace openfocus
