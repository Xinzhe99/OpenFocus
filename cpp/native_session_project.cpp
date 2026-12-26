#include "native_session.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace openfocus {
namespace session {

namespace {

constexpr uintmax_t kMaxProjectFileBytes = 64u * 1024u * 1024u;

std::string encode_project_path_hex(const std::string& path) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(path.size() * 2u);
    for (const unsigned char byte : path) {
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0x0fu]);
    }
    return out;
}

int project_hex_nibble(char ch) noexcept {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return ch - 'a' + 10;
    }
    if (ch >= 'A' && ch <= 'F') {
        return ch - 'A' + 10;
    }
    return -1;
}

std::string decode_project_path_hex(const std::string& hex, const std::string& project_path) {
    if (hex.empty() || (hex.size() % 2u) != 0u) {
        throw IoError("Invalid project file '" + project_path + "': malformed frame path");
    }
    std::string path;
    path.reserve(hex.size() / 2u);
    for (size_t i = 0u; i < hex.size(); i += 2u) {
        const int hi = project_hex_nibble(hex[i]);
        const int lo = project_hex_nibble(hex[i + 1u]);
        if (hi < 0 || lo < 0) {
            throw IoError("Invalid project file '" + project_path + "': malformed frame path");
        }
        path.push_back(static_cast<char>((hi << 4) | lo));
    }
    return path;
}

}  // namespace

void NativeSession::save_project(const std::string& output_path) const {
    if (output_path.empty()) {
        throw std::invalid_argument("output_path must be a non-empty string");
    }
    std::vector<std::string> paths;
    FuseOptions opts{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        paths = stack_paths_;
        opts = project_options_;
    }

    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "OPENFOCUS_PROJECT 2\n";
    out << "method " << opts.method << '\n';
    out << "radius " << opts.radius << '\n';
    out << "feather " << opts.feather << '\n';
    out << "smoothing " << std::setprecision(17) << opts.smoothing << '\n';
    out << "num_threads " << opts.num_threads << '\n';
    out << "flags " << opts.flags << '\n';
    out << "align_mode " << opts.align_mode << '\n';
    out << "reverse_order " << opts.reverse_order << '\n';
    out << "base_frame_correct " << opts.base_frame_correct << '\n';
    out << "sharpen_output " << opts.sharpen_output << '\n';
    out << "sharpen_strength " << opts.sharpen_strength << '\n';
    out << "frames " << paths.size() << '\n';
    for (const std::string& path : paths) {
        out << "path " << encode_project_path_hex(path) << '\n';
    }

    try {
        openfocus::native_cli::write_text_atomic(output_path, out.str());
    } catch (const std::runtime_error& exc) {
        throw IoError(exc.what());
    }
}

void NativeSession::load_project(const std::string& input_path) {
    if (input_path.empty()) {
        throw std::invalid_argument("input_path must be a non-empty string");
    }
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::u8path(input_path);
    if (!std::filesystem::exists(path, ec) || ec
            || !std::filesystem::is_regular_file(path, ec) || ec) {
        throw IoError("Project file not found: '" + input_path + "'");
    }
    const uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec) {
        throw IoError("Cannot read project file '" + input_path + "': " + ec.message());
    }
    if (size > kMaxProjectFileBytes) {
        throw IoError("Project file is too large: '" + input_path + "'");
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw IoError("Cannot open project file: '" + input_path + "'");
    }
    std::string text(static_cast<size_t>(size), '\0');
    if (!text.empty()) {
        file.read(text.data(), static_cast<std::streamsize>(text.size()));
        if (!file) {
            throw IoError("Failed reading project file: '" + input_path + "'");
        }
    }

    std::istringstream in(text);
    in.imbue(std::locale::classic());
    auto fail = [&](const std::string& detail) {
        return IoError("Invalid project file '" + input_path + "': " + detail);
    };
    auto require_key = [&](const char* expected) {
        std::string key;
        if (!(in >> key) || key != expected) {
            throw fail(std::string("expected '") + expected + "'");
        }
    };
    auto read_i32 = [&](const char* key) -> int32_t {
        require_key(key);
        long long value = 0;
        if (!(in >> value)
                || value < std::numeric_limits<int32_t>::min()
                || value > std::numeric_limits<int32_t>::max()) {
            throw fail(std::string("invalid ") + key);
        }
        return static_cast<int32_t>(value);
    };
    auto read_u32 = [&](const char* key) -> uint32_t {
        require_key(key);
        unsigned long long value = 0;
        if (!(in >> value) || value > std::numeric_limits<uint32_t>::max()) {
            throw fail(std::string("invalid ") + key);
        }
        return static_cast<uint32_t>(value);
    };

    std::string magic;
    int version = 0;
    if (!(in >> magic >> version) || magic != "OPENFOCUS_PROJECT" || (version != 1 && version != 2)) {
        throw fail("unsupported header");
    }

    FuseOptions opts{};
    opts.method = read_i32("method");
    opts.radius = read_i32("radius");
    opts.feather = read_i32("feather");
    require_key("smoothing");
    if (!(in >> opts.smoothing)) {
        throw fail("invalid smoothing");
    }
    opts.num_threads = read_i32("num_threads");
    opts.flags = read_u32("flags");
    opts.align_mode = read_i32("align_mode");
    if (version >= 2) {
        opts.reverse_order = read_i32("reverse_order");
        opts.base_frame_correct = read_i32("base_frame_correct");
        opts.sharpen_output = read_i32("sharpen_output");
        opts.sharpen_strength = read_i32("sharpen_strength");
    }
    const int32_t frame_count = read_i32("frames");
    if (frame_count < 0 || frame_count > 65536) {
        throw fail("frame count out of range");
    }

    std::vector<std::string> paths;
    paths.reserve(static_cast<size_t>(frame_count));
    for (int32_t i = 0; i < frame_count; ++i) {
        require_key("path");
        std::string hex;
        if (!(in >> hex)) {
            throw fail("missing frame path");
        }
        std::string decoded = decode_project_path_hex(hex, input_path);
        if (decoded.empty() || decoded.find('\0') != std::string::npos) {
            throw fail("invalid frame path");
        }
        paths.push_back(std::move(decoded));
    }
    std::string trailing;
    if (in >> trailing) {
        throw fail("unexpected trailing data");
    }

    try {
        validate_fuse_options(opts);
    } catch (const std::runtime_error& exc) {
        throw fail(std::string("invalid render options: ") + exc.what());
    }

    set_stack_paths(paths);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        project_options_ = opts;
    }
}

}  // namespace session
}  // namespace openfocus
