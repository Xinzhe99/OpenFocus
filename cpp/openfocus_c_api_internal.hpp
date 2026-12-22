#pragma once

#include "openfocus_c_api.h"

#include <stdexcept>
#include <string>

namespace openfocus {
namespace c_api_detail {

struct CancelledError : std::runtime_error {
    explicit CancelledError(const char* msg = "operation cancelled")
        : std::runtime_error(msg) {}
};

struct UnsupportedError : std::runtime_error {
    explicit UnsupportedError(const std::string& msg)
        : std::runtime_error(msg) {}
};

struct IoError : std::runtime_error {
    explicit IoError(const std::string& msg)
        : std::runtime_error(msg) {}
};

void clear_last_error() noexcept;
void set_last_error(const char* text) noexcept;
void set_last_error(const std::string& text) noexcept;
of_status_t translate_current_exception(bool runtime_is_io) noexcept;

}  // namespace c_api_detail
}  // namespace openfocus
