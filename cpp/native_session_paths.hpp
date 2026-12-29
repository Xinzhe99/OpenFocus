#pragma once

#include "native_session.hpp"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace openfocus {
namespace session {

namespace paths_detail {

inline bool is_ascii_digit(char ch) noexcept {
    return ch >= '0' && ch <= '9';
}

inline char lower_ascii_char(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = lower_ascii_char(ch);
    }
    return s;
}

inline bool is_tiff_extension(const std::filesystem::path& p) {
    const std::string ext = to_lower_ascii(p.extension().u8string());
    return ext == ".tif" || ext == ".tiff";
}

}  // namespace paths_detail

inline bool natural_less(const std::string& a, const std::string& b) noexcept {
    using paths_detail::is_ascii_digit;
    using paths_detail::lower_ascii_char;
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

inline std::vector<std::string> expand_tiff_paths(const std::vector<std::string>& raw_inputs,
                                                  size_t max_files) {
    using paths_detail::is_tiff_extension;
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
        if (arg.empty()) {
            throw std::invalid_argument("frame path must be a non-empty string");
        }
        std::error_code ec;
        const std::filesystem::path p = std::filesystem::u8path(arg);
        if (std::filesystem::is_directory(p, ec) && !ec) {
            std::vector<std::pair<std::string, std::string>> entries;
            std::filesystem::directory_iterator it(p, ec);
            if (ec) {
                throw IoError("cannot read directory '" + arg + "': " + ec.message());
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
                throw IoError("no .tif/.tiff files found in directory '" + arg + "'");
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

}  // namespace session
}  // namespace openfocus
