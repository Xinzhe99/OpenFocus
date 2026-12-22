#pragma once

#include "canvas_engine.hpp"
#include "native_session.hpp"
#include "native_tiff_io.hpp"
#include "openfocus_c_api.h"

#include <stdexcept>
#include <string>

namespace openfocus {
namespace c_api_detail {

using CancelledError = openfocus::session::CancelledError;
using UnsupportedError = openfocus::session::UnsupportedError;
using IoError = openfocus::session::IoError;

void clear_last_error() noexcept;
void set_last_error(const char* text) noexcept;
void set_last_error(const std::string& text) noexcept;
of_status_t translate_current_exception(bool runtime_is_io) noexcept;

void fill_c_tiff_info(
    const openfocus::native_cli::TiffImageInfo& info,
    of_tiff_info_t* out_info
) noexcept;

// Parses an optional C fuse options struct (handling v1.0/v1.1/v1.2+ struct_size)
// into a validated openfocus::session::FuseOptions. Throws std::invalid_argument
// or UnsupportedError on invalid/unsupported inputs.
openfocus::session::FuseOptions parse_c_fuse_options(
    const of_fuse_options_t* opts,
    const char* api_name
);

openfocus::canvas::ViewportSpec parse_c_viewport_spec(const of_viewport_spec_t* vp);
openfocus::canvas::WipeSpec parse_c_wipe_spec(const of_wipe_spec_t* wipe);

}  // namespace c_api_detail
}  // namespace openfocus
