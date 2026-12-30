#include "stereo_3d_kernels_py.hpp"

#include "stereo_3d_kernels.hpp"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace openfocus {
namespace {

namespace nb = nanobind;

using ConstCpuArray = nb::ndarray<nb::ro, nb::device::cpu>;
using AnyCpuArray = nb::ndarray<nb::device::cpu>;

template <typename NDArray>
bool is_c_contiguous(const NDArray& arr) {
    int64_t expected = 1;
    for (int i = static_cast<int>(arr.ndim()) - 1; i >= 0; --i) {
        const int64_t dim = static_cast<int64_t>(arr.shape(i));
        if (dim == 1) {
            continue;
        }
        if (static_cast<int64_t>(arr.stride(i)) != expected) {
            return false;
        }
        expected *= dim;
    }
    return true;
}

template <typename NDArray>
void require_c_contiguous(const NDArray& arr, const char* name) {
    if (!is_c_contiguous(arr)) {
        throw std::invalid_argument(std::string(name) + " must be C-contiguous");
    }
}

int32_t of_stereo_warp_eye_py(ConstCpuArray bgr, ConstCpuArray depth, AnyCpuArray out,
                              double sign, double disparity_px, double convergence,
                              int num_threads) {
    if (bgr.ndim() != 3 || bgr.shape(2) != 3) {
        throw std::invalid_argument("bgr must have shape (height, width, 3)");
    }
    if (depth.ndim() != 2) {
        throw std::invalid_argument("depth01 must be 2-D");
    }
    if (out.ndim() != 3 || out.shape(0) != bgr.shape(0) || out.shape(1) != bgr.shape(1) ||
        out.shape(2) != 3) {
        throw std::invalid_argument("out must match bgr shape");
    }
    if (bgr.dtype() != nb::dtype<uint8_t>() || out.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("bgr and out must be uint8");
    }
    if (depth.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("depth01 must be float32");
    }
    if (depth.shape(0) != bgr.shape(0) || depth.shape(1) != bgr.shape(1)) {
        throw std::invalid_argument("depth01 shape must match bgr height/width");
    }
    require_c_contiguous(bgr, "bgr");
    require_c_contiguous(depth, "depth01");
    require_c_contiguous(out, "out");
    const auto* bgr_ptr = static_cast<const uint8_t*>(bgr.data());
    const auto* depth_ptr = static_cast<const float*>(depth.data());
    auto* out_ptr = static_cast<uint8_t*>(out.data());
    const auto height = static_cast<int32_t>(bgr.shape(0));
    const auto width = static_cast<int32_t>(bgr.shape(1));
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_stereo_warp_eye(bgr_ptr, depth_ptr, out_ptr, height, width,
                                static_cast<float>(sign), static_cast<float>(disparity_px),
                                static_cast<float>(convergence),
                                num_threads > 0 ? num_threads : 1);
    }
    return rc;
}

int32_t of_heightfield_normals_py(ConstCpuArray z, AnyCpuArray nx, AnyCpuArray ny,
                                  AnyCpuArray nz, double relief, double blur_sigma,
                                  int num_threads) {
    if (z.ndim() != 2) {
        throw std::invalid_argument("z must be 2-D");
    }
    if (z.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("z must be float32");
    }
    const int64_t height = z.shape(0);
    const int64_t width = z.shape(1);
    const int64_t total = height * width;
    const AnyCpuArray* outs[3] = {&nx, &ny, &nz};
    const char* names[3] = {"nx", "ny", "nz"};
    for (int i = 0; i < 3; ++i) {
        const AnyCpuArray& arr = *outs[i];
        if (arr.dtype() != nb::dtype<float>()) {
            throw std::invalid_argument(std::string(names[i]) + " must be float32");
        }
        if (arr.size() != static_cast<size_t>(total)) {
            throw std::invalid_argument(std::string(names[i]) + " must have height*width elements");
        }
        require_c_contiguous(arr, names[i]);
    }
    require_c_contiguous(z, "z");
    const auto* z_ptr = static_cast<const float*>(z.data());
    auto* nx_ptr = static_cast<float*>(nx.data());
    auto* ny_ptr = static_cast<float*>(ny.data());
    auto* nz_ptr = static_cast<float*>(nz.data());
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_heightfield_normals(z_ptr, nx_ptr, ny_ptr, nz_ptr,
                                    static_cast<int32_t>(height), static_cast<int32_t>(width),
                                    static_cast<float>(relief), static_cast<float>(blur_sigma),
                                    num_threads > 0 ? num_threads : 1);
    }
    return rc;
}

int32_t of_heightfield_scatter_zbuf_py(ConstCpuArray px, ConstCpuArray py,
                                       ConstCpuArray depth, ConstCpuArray valid,
                                       int64_t x0, int64_t y0, int64_t rw, int64_t rh,
                                       double dmin, double dmax, AnyCpuArray zbuf_roi) {
    if (px.dtype() != nb::dtype<int32_t>() || py.dtype() != nb::dtype<int32_t>()) {
        throw std::invalid_argument("px and py must be int32");
    }
    if (depth.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("depth must be float32");
    }
    if (valid.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("valid must be uint8");
    }
    if (zbuf_roi.dtype() != nb::dtype<uint64_t>()) {
        throw std::invalid_argument("zbuf_roi must be uint64");
    }
    if (rw < 0 || rh < 0) {
        throw std::invalid_argument("rw and rh must be non-negative");
    }
    const int64_t n = static_cast<int64_t>(px.size());
    if (static_cast<int64_t>(py.size()) != n || static_cast<int64_t>(depth.size()) != n ||
        static_cast<int64_t>(valid.size()) != n) {
        throw std::invalid_argument("px, py, depth and valid must have the same size");
    }
    if (zbuf_roi.size() != static_cast<size_t>(rw) * static_cast<size_t>(rh)) {
        throw std::invalid_argument("zbuf_roi must have rw*rh elements");
    }
    require_c_contiguous(px, "px");
    require_c_contiguous(py, "py");
    require_c_contiguous(depth, "depth");
    require_c_contiguous(valid, "valid");
    require_c_contiguous(zbuf_roi, "zbuf_roi");
    const auto* px_ptr = static_cast<const int32_t*>(px.data());
    const auto* py_ptr = static_cast<const int32_t*>(py.data());
    const auto* depth_ptr = static_cast<const float*>(depth.data());
    const auto* valid_ptr = static_cast<const uint8_t*>(valid.data());
    auto* zbuf_ptr = static_cast<uint64_t*>(zbuf_roi.data());
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_heightfield_scatter_zbuf(
            px_ptr, py_ptr, depth_ptr, valid_ptr, n,
            static_cast<int32_t>(x0), static_cast<int32_t>(y0),
            static_cast<int32_t>(rw), static_cast<int32_t>(rh),
            static_cast<float>(dmin), static_cast<float>(dmax), zbuf_ptr);
    }
    return rc;
}

int32_t of_zbuf_fill_holes_py(AnyCpuArray zbuf_roi, ConstCpuArray inside_surface,
                              int max_passes) {
    if (zbuf_roi.ndim() != 2 || inside_surface.ndim() != 2) {
        throw std::invalid_argument("zbuf_roi and inside_surface must be 2-D");
    }
    if (zbuf_roi.dtype() != nb::dtype<uint64_t>()) {
        throw std::invalid_argument("zbuf_roi must be uint64");
    }
    if (inside_surface.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("inside_surface must be uint8");
    }
    if (zbuf_roi.shape(0) != inside_surface.shape(0) ||
        zbuf_roi.shape(1) != inside_surface.shape(1)) {
        throw std::invalid_argument("inside_surface shape must match zbuf_roi");
    }
    require_c_contiguous(zbuf_roi, "zbuf_roi");
    require_c_contiguous(inside_surface, "inside_surface");
    auto* zbuf_ptr = static_cast<uint64_t*>(zbuf_roi.data());
    const auto* inside_ptr = static_cast<const uint8_t*>(inside_surface.data());
    const auto rh = static_cast<int32_t>(zbuf_roi.shape(0));
    const auto rw = static_cast<int32_t>(zbuf_roi.shape(1));
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_zbuf_fill_holes(zbuf_ptr, inside_ptr, rh, rw,
                                static_cast<int32_t>(max_passes));
    }
    return rc;
}

int32_t of_heightfield_shade_colors_py(ConstCpuArray albedo_rgb, ConstCpuArray nx,
                                       ConstCpuArray ny, ConstCpuArray nz, int64_t n,
                                       float lkx, float lky, float lkz, float lfx, float lfy,
                                       float lfz, float ambient, float key_intensity,
                                       float fill_intensity, float spec_gain, float hx,
                                       float hy, float hz, float shininess, AnyCpuArray out_rgb,
                                       int32_t num_threads) {
    if (albedo_rgb.ndim() != 2 || out_rgb.ndim() != 2) {
        throw std::invalid_argument("albedo_rgb and out_rgb must be 2-D");
    }
    if (nx.ndim() != 1 || ny.ndim() != 1 || nz.ndim() != 1) {
        throw std::invalid_argument("nx, ny and nz must be 1-D");
    }
    if (albedo_rgb.dtype() != nb::dtype<uint8_t>() || out_rgb.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("albedo_rgb and out_rgb must be uint8");
    }
    if (nx.dtype() != nb::dtype<float>() || ny.dtype() != nb::dtype<float>() ||
        nz.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("nx, ny and nz must be float32");
    }
    if (n < 0 || static_cast<int64_t>(albedo_rgb.shape(0)) != n ||
        static_cast<int64_t>(out_rgb.shape(0)) != n || albedo_rgb.shape(1) != 3 ||
        out_rgb.shape(1) != 3) {
        throw std::invalid_argument("albedo_rgb and out_rgb must have shape (n, 3)");
    }
    if (static_cast<int64_t>(nx.shape(0)) != n || static_cast<int64_t>(ny.shape(0)) != n ||
        static_cast<int64_t>(nz.shape(0)) != n) {
        throw std::invalid_argument("nx, ny and nz must have length n");
    }
    require_c_contiguous(albedo_rgb, "albedo_rgb");
    require_c_contiguous(nx, "nx");
    require_c_contiguous(ny, "ny");
    require_c_contiguous(nz, "nz");
    require_c_contiguous(out_rgb, "out_rgb");
    const auto* albedo_ptr = static_cast<const uint8_t*>(albedo_rgb.data());
    const auto* nx_ptr = static_cast<const float*>(nx.data());
    const auto* ny_ptr = static_cast<const float*>(ny.data());
    const auto* nz_ptr = static_cast<const float*>(nz.data());
    auto* out_ptr = static_cast<uint8_t*>(out_rgb.data());
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_heightfield_shade_colors(albedo_ptr, nx_ptr, ny_ptr, nz_ptr, n, lkx, lky, lkz,
                                         lfx, lfy, lfz, ambient, key_intensity, fill_intensity,
                                         spec_gain, hx, hy, hz, shininess, out_ptr, num_threads);
    }
    return rc;
}

int32_t of_heightfield_resolve_canvas_py(ConstCpuArray zbuf_roi, ConstCpuArray shaded_rgb,
                                         int64_t n_verts, AnyCpuArray canvas_rgb,
                                         int32_t canvas_w, int32_t x0, int32_t y0, int32_t rw,
                                         int32_t rh, int32_t num_threads) {
    if (zbuf_roi.ndim() != 2 || shaded_rgb.ndim() != 2 || canvas_rgb.ndim() != 3) {
        throw std::invalid_argument("zbuf_roi and shaded_rgb must be 2-D; canvas_rgb must be 3-D");
    }
    if (zbuf_roi.dtype() != nb::dtype<uint64_t>()) {
        throw std::invalid_argument("zbuf_roi must be uint64");
    }
    if (shaded_rgb.dtype() != nb::dtype<uint8_t>() ||
        canvas_rgb.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("shaded_rgb and canvas_rgb must be uint8");
    }
    if (static_cast<int32_t>(zbuf_roi.shape(0)) != rh ||
        static_cast<int32_t>(zbuf_roi.shape(1)) != rw) {
        throw std::invalid_argument("zbuf_roi shape must match (rh, rw)");
    }
    if (n_verts < 0 || static_cast<int64_t>(shaded_rgb.shape(0)) != n_verts ||
        shaded_rgb.shape(1) != 3) {
        throw std::invalid_argument("shaded_rgb must have shape (n_verts, 3)");
    }
    if (static_cast<int32_t>(canvas_rgb.shape(1)) != canvas_w || canvas_rgb.shape(2) != 3) {
        throw std::invalid_argument("canvas_rgb must have shape (h, canvas_w, 3)");
    }
    require_c_contiguous(zbuf_roi, "zbuf_roi");
    require_c_contiguous(shaded_rgb, "shaded_rgb");
    require_c_contiguous(canvas_rgb, "canvas_rgb");
    const auto* zbuf_ptr = static_cast<const uint64_t*>(zbuf_roi.data());
    const auto* shaded_ptr = static_cast<const uint8_t*>(shaded_rgb.data());
    auto* canvas_ptr = static_cast<uint8_t*>(canvas_rgb.data());
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_heightfield_resolve_canvas(zbuf_ptr, shaded_ptr, n_verts, canvas_ptr, canvas_w,
                                           x0, y0, rw, rh, num_threads);
    }
    return rc;
}

int32_t of_html3d_pack_heightfield_bgra_py(ConstCpuArray z01, ConstCpuArray valid,
                                           AnyCpuArray out_bgra, bool invert_depth,
                                           int num_threads) {
    if (z01.ndim() != 2) {
        throw std::invalid_argument("z01 must be 2-D");
    }
    const int32_t height = static_cast<int32_t>(z01.shape(0));
    const int32_t width = static_cast<int32_t>(z01.shape(1));
    if (valid.ndim() != 2 || static_cast<int32_t>(valid.shape(0)) != height ||
        static_cast<int32_t>(valid.shape(1)) != width) {
        throw std::invalid_argument("valid must match z01 shape");
    }
    if (out_bgra.ndim() != 3 || static_cast<int32_t>(out_bgra.shape(0)) != height ||
        static_cast<int32_t>(out_bgra.shape(1)) != width || out_bgra.shape(2) != 4) {
        throw std::invalid_argument("out_bgra must have shape (height, width, 4)");
    }
    if (z01.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("z01 must be float32");
    }
    if (valid.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("valid must be uint8");
    }
    if (out_bgra.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("out_bgra must be uint8");
    }
    require_c_contiguous(z01, "z01");
    require_c_contiguous(valid, "valid");
    require_c_contiguous(out_bgra, "out_bgra");
    const auto* z01_ptr = static_cast<const float*>(z01.data());
    const auto* valid_ptr = static_cast<const uint8_t*>(valid.data());
    auto* out_ptr = static_cast<uint8_t*>(out_bgra.data());
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_html3d_pack_heightfield_bgra(z01_ptr, valid_ptr, out_ptr, height, width,
                                             invert_depth, num_threads);
    }
    return rc;
}

int32_t of_html3d_despike_mad_f32_py(ConstCpuArray filled, ConstCpuArray med5,
                                     ConstCpuArray valid, AnyCpuArray out,
                                     int num_threads) {
    if (filled.ndim() != 2 || med5.ndim() != 2 || out.ndim() != 2 || valid.ndim() != 2) {
        throw std::invalid_argument("filled, med5, valid, and out must be 2-D");
    }
    const int32_t height = static_cast<int32_t>(filled.shape(0));
    const int32_t width = static_cast<int32_t>(filled.shape(1));
    if (static_cast<int32_t>(med5.shape(0)) != height ||
        static_cast<int32_t>(med5.shape(1)) != width ||
        static_cast<int32_t>(out.shape(0)) != height ||
        static_cast<int32_t>(out.shape(1)) != width ||
        static_cast<int32_t>(valid.shape(0)) != height ||
        static_cast<int32_t>(valid.shape(1)) != width) {
        throw std::invalid_argument("filled, med5, valid, and out must have matching shapes");
    }
    if (filled.dtype() != nb::dtype<float>() || med5.dtype() != nb::dtype<float>() ||
        out.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("filled, med5, and out must be float32");
    }
    if (valid.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("valid must be uint8");
    }
    require_c_contiguous(filled, "filled");
    require_c_contiguous(med5, "med5");
    require_c_contiguous(valid, "valid");
    require_c_contiguous(out, "out");
    const auto* filled_ptr = static_cast<const float*>(filled.data());
    const auto* med5_ptr = static_cast<const float*>(med5.data());
    const auto* valid_ptr = static_cast<const uint8_t*>(valid.data());
    auto* out_ptr = static_cast<float*>(out.data());
    int32_t rc;
    {
        nb::gil_scoped_release release;
        rc = of_html3d_despike_mad_f32(filled_ptr, med5_ptr, valid_ptr, out_ptr, height,
                                       width, num_threads);
    }
    return rc;
}

int32_t of_mesh_build_stl_facets_py(ConstCpuArray xs, ConstCpuArray ys,
                                    ConstCpuArray height, ConstCpuArray cells,
                                    int32_t row_start, int32_t row_end,
                                    ConstCpuArray row_offsets, double z_scale,
                                    AnyCpuArray out_bytes, int num_threads) {
    if (xs.ndim() != 1 || ys.ndim() != 1 || row_offsets.ndim() != 1 ||
        out_bytes.ndim() != 1) {
        throw std::invalid_argument("xs, ys, row_offsets and out_bytes must be 1-D");
    }
    if (height.ndim() != 2 || cells.ndim() != 2) {
        throw std::invalid_argument("height and cells must be 2-D");
    }
    if (xs.dtype() != nb::dtype<double>() || ys.dtype() != nb::dtype<double>()) {
        throw std::invalid_argument("xs and ys must be float64");
    }
    if (height.dtype() != nb::dtype<float>()) {
        throw std::invalid_argument("height must be float32");
    }
    if (cells.dtype() != nb::dtype<uint8_t>() ||
        out_bytes.dtype() != nb::dtype<uint8_t>()) {
        throw std::invalid_argument("cells and out_bytes must be uint8");
    }
    if (row_offsets.dtype() != nb::dtype<int32_t>()) {
        throw std::invalid_argument("row_offsets must be int32");
    }
    const int64_t gh = static_cast<int64_t>(height.shape(0));
    const int64_t gw = static_cast<int64_t>(height.shape(1));
    if (gh < 2 || gw < 2) {
        throw std::invalid_argument("height grid must be at least 2x2");
    }
    if (static_cast<int64_t>(xs.size()) != gw || static_cast<int64_t>(ys.size()) != gh) {
        throw std::invalid_argument("xs and ys must match height grid dimensions");
    }
    if (static_cast<int64_t>(cells.shape(0)) != gh - 1 ||
        static_cast<int64_t>(cells.shape(1)) != gw - 1) {
        throw std::invalid_argument("cells must have shape (gh - 1, gw - 1)");
    }
    if (row_start < 0 || row_end < row_start ||
        static_cast<int64_t>(row_end) > gh - 1) {
        throw std::invalid_argument("invalid row range");
    }
    const int64_t nrows = static_cast<int64_t>(row_end) - static_cast<int64_t>(row_start);
    if (static_cast<int64_t>(row_offsets.size()) != nrows) {
        throw std::invalid_argument("row_offsets must have row_end - row_start entries");
    }
    require_c_contiguous(xs, "xs");
    require_c_contiguous(ys, "ys");
    require_c_contiguous(height, "height");
    require_c_contiguous(cells, "cells");
    require_c_contiguous(row_offsets, "row_offsets");
    require_c_contiguous(out_bytes, "out_bytes");
    const auto* xs_ptr = static_cast<const double*>(xs.data());
    const auto* ys_ptr = static_cast<const double*>(ys.data());
    const auto* height_ptr = static_cast<const float*>(height.data());
    const auto* cells_ptr = static_cast<const uint8_t*>(cells.data());
    const auto* offsets_ptr = static_cast<const int32_t*>(row_offsets.data());
    auto* out_ptr = static_cast<uint8_t*>(out_bytes.data());
    size_t expected_cells = 0;
    if (nrows > 0) {
        const int32_t last_start = offsets_ptr[nrows - 1];
        if (last_start < 0) {
            throw std::invalid_argument("row_offsets must be non-negative");
        }
        const uint8_t* last_row = cells_ptr +
            static_cast<size_t>(row_end - 1) * static_cast<size_t>(gw - 1);
        int64_t last_count = 0;
        for (int64_t c = 0; c < gw - 1; ++c) {
            if (last_row[c] != 0) {
                ++last_count;
            }
        }
        expected_cells = static_cast<size_t>(last_start) + static_cast<size_t>(last_count);
    }
    if (static_cast<int64_t>(out_bytes.size()) != static_cast<int64_t>(expected_cells * 100u)) {
        throw std::invalid_argument("out_bytes size must match 100 * valid cell count");
    }
    int32_t rc = 0;
    {
        nb::gil_scoped_release release;
        of_mesh_build_stl_facets_cpp(xs_ptr, static_cast<int32_t>(gw), ys_ptr,
                                     static_cast<int32_t>(gh), height_ptr, cells_ptr,
                                     row_start, row_end, offsets_ptr, z_scale, out_ptr,
                                     num_threads);
    }
    return rc;
}

}  // namespace

void register_stereo_3d_kernels(nb::module_& m) {
    m.def("of_stereo_warp_eye", &of_stereo_warp_eye_py, nb::arg("bgr"), nb::arg("depth01"),
          nb::arg("out"), nb::arg("sign"), nb::arg("disparity_px"), nb::arg("convergence"),
          nb::arg("num_threads") = 0);
    m.def("of_heightfield_normals", &of_heightfield_normals_py, nb::arg("z"), nb::arg("nx"),
          nb::arg("ny"), nb::arg("nz"), nb::arg("relief"), nb::arg("blur_sigma") = 1.0,
          nb::arg("num_threads") = 0);
    m.def("of_heightfield_scatter_zbuf", &of_heightfield_scatter_zbuf_py,
          nb::arg("px"), nb::arg("py"), nb::arg("depth"), nb::arg("valid"),
          nb::arg("x0"), nb::arg("y0"), nb::arg("rw"), nb::arg("rh"),
          nb::arg("dmin"), nb::arg("dmax"), nb::arg("zbuf_roi"));
    m.def("of_zbuf_fill_holes", &of_zbuf_fill_holes_py, nb::arg("zbuf_roi"),
          nb::arg("inside_surface"), nb::arg("max_passes"));
    m.def("of_heightfield_shade_colors", &of_heightfield_shade_colors_py,
          nb::arg("albedo_rgb"), nb::arg("nx"), nb::arg("ny"), nb::arg("nz"), nb::arg("n"),
          nb::arg("lkx"), nb::arg("lky"), nb::arg("lkz"), nb::arg("lfx"), nb::arg("lfy"),
          nb::arg("lfz"), nb::arg("ambient"), nb::arg("key_intensity"),
          nb::arg("fill_intensity"), nb::arg("spec_gain"), nb::arg("hx"), nb::arg("hy"),
          nb::arg("hz"), nb::arg("shininess"), nb::arg("out_rgb"),
          nb::arg("num_threads") = 0);
    m.def("of_heightfield_resolve_canvas", &of_heightfield_resolve_canvas_py,
          nb::arg("zbuf_roi"), nb::arg("shaded_rgb"), nb::arg("n_verts"),
          nb::arg("canvas_rgb"), nb::arg("canvas_w"), nb::arg("x0"), nb::arg("y0"),
          nb::arg("rw"), nb::arg("rh"), nb::arg("num_threads") = 0);
    m.def("of_html3d_pack_heightfield_bgra", &of_html3d_pack_heightfield_bgra_py,
          nb::arg("z01"), nb::arg("valid"), nb::arg("out_bgra"),
          nb::arg("invert_depth"), nb::arg("num_threads") = 0);
    m.def("of_html3d_despike_mad_f32", &of_html3d_despike_mad_f32_py,
          nb::arg("filled"), nb::arg("med5"), nb::arg("valid"), nb::arg("out"),
          nb::arg("num_threads") = 0);
    m.def("of_mesh_build_stl_facets", &of_mesh_build_stl_facets_py,
          nb::arg("xs"), nb::arg("ys"), nb::arg("height"), nb::arg("cells"),
          nb::arg("row_start"), nb::arg("row_end"), nb::arg("row_offsets"),
          nb::arg("z_scale"), nb::arg("out_bytes"), nb::arg("num_threads") = 0);
}

}  // namespace openfocus
