#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace openfocus::onnx_mini {

struct TensorF32 {
    std::string name;
    std::vector<int64_t> dims;
    std::vector<float> data;
};

namespace detail {

inline uint64_t read_varint(const uint8_t* buf, size_t len, size_t& pos) {
    uint64_t val = 0;
    unsigned shift = 0;
    while (pos < len) {
        uint8_t b = buf[pos++];
        val |= static_cast<uint64_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) {
            return val;
        }
        shift += 7;
        if (shift >= 64) {
            throw std::runtime_error("onnx_mini: varint overflow");
        }
    }
    throw std::runtime_error("onnx_mini: truncated varint");
}

inline void skip_field(const uint8_t* buf, size_t len, size_t& pos, uint32_t wire_type) {
    switch (wire_type) {
        case 0:
            (void)read_varint(buf, len, pos);
            break;
        case 1:
            if (len - pos < 8) throw std::runtime_error("onnx_mini: truncated 64-bit field");
            pos += 8;
            break;
        case 2: {
            uint64_t n = read_varint(buf, len, pos);
            if (n > len - pos) throw std::runtime_error("onnx_mini: truncated length-delimited field");
            pos += static_cast<size_t>(n);
            break;
        }
        case 5:
            if (len - pos < 4) throw std::runtime_error("onnx_mini: truncated 32-bit field");
            pos += 4;
            break;
        default:
            throw std::runtime_error("onnx_mini: unsupported wire type");
    }
}

inline TensorF32 parse_tensor_proto(const uint8_t* buf, size_t len, int32_t& out_data_type) {
    TensorF32 t;
    out_data_type = 0;
    size_t pos = 0;
    const uint8_t* raw_ptr = nullptr;
    size_t raw_len = 0;

    while (pos < len) {
        uint64_t tag = read_varint(buf, len, pos);
        uint32_t field_num = static_cast<uint32_t>(tag >> 3);
        uint32_t wire_type = static_cast<uint32_t>(tag & 7);

        if (field_num == 1 && wire_type == 0) {
            t.dims.push_back(static_cast<int64_t>(read_varint(buf, len, pos)));
        } else if (field_num == 1 && wire_type == 2) {
            uint64_t n = read_varint(buf, len, pos);
            if (n > len - pos) throw std::runtime_error("onnx_mini: truncated packed dims");
            size_t end = pos + static_cast<size_t>(n);
            while (pos < end) {
                t.dims.push_back(static_cast<int64_t>(read_varint(buf, len, pos)));
            }
        } else if (field_num == 2 && wire_type == 0) {
            out_data_type = static_cast<int32_t>(read_varint(buf, len, pos));
        } else if (field_num == 4 && wire_type == 2) {
            uint64_t n = read_varint(buf, len, pos);
            if (n > len - pos || (n % 4) != 0) throw std::runtime_error("onnx_mini: bad float_data");
            size_t count = static_cast<size_t>(n) / 4;
            size_t old_size = t.data.size();
            t.data.resize(old_size + count);
            std::memcpy(t.data.data() + old_size, buf + pos, static_cast<size_t>(n));
            pos += static_cast<size_t>(n);
        } else if (field_num == 4 && wire_type == 5) {
            if (len - pos < 4) throw std::runtime_error("onnx_mini: truncated float");
            float v = 0.0f;
            std::memcpy(&v, buf + pos, 4);
            t.data.push_back(v);
            pos += 4;
        } else if (field_num == 8 && wire_type == 2) {
            uint64_t n = read_varint(buf, len, pos);
            if (n > len - pos) throw std::runtime_error("onnx_mini: truncated name");
            t.name.assign(reinterpret_cast<const char*>(buf + pos), static_cast<size_t>(n));
            pos += static_cast<size_t>(n);
        } else if (field_num == 9 && wire_type == 2) {
            uint64_t n = read_varint(buf, len, pos);
            if (n > len - pos) throw std::runtime_error("onnx_mini: truncated raw_data");
            raw_ptr = buf + pos;
            raw_len = static_cast<size_t>(n);
            pos += static_cast<size_t>(n);
        } else {
            skip_field(buf, len, pos, wire_type);
        }
    }

    if (raw_ptr != nullptr && out_data_type == 1) {
        if ((raw_len % 4) != 0) throw std::runtime_error("onnx_mini: misaligned raw_data");
        t.data.resize(raw_len / 4);
        std::memcpy(t.data.data(), raw_ptr, raw_len);
    }
    return t;
}

inline std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("onnx_mini: cannot open file: " + path);
    }
    const std::streamsize size = f.tellg();
    if (size <= 0) {
        throw std::runtime_error("onnx_mini: empty file: " + path);
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    f.seekg(0, std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), size)) {
        throw std::runtime_error("onnx_mini: failed reading file: " + path);
    }
    return bytes;
}

inline void locate_graph(const std::vector<uint8_t>& bytes, const uint8_t*& graph_ptr, size_t& graph_len) {
    graph_ptr = nullptr;
    graph_len = 0;
    size_t pos = 0;
    while (pos < bytes.size()) {
        uint64_t tag = read_varint(bytes.data(), bytes.size(), pos);
        uint32_t field_num = static_cast<uint32_t>(tag >> 3);
        uint32_t wire_type = static_cast<uint32_t>(tag & 7);
        if (field_num == 7 && wire_type == 2) {
            uint64_t n = read_varint(bytes.data(), bytes.size(), pos);
            if (n > bytes.size() - pos) throw std::runtime_error("onnx_mini: truncated graph");
            graph_ptr = bytes.data() + pos;
            graph_len = static_cast<size_t>(n);
            return;
        }
        skip_field(bytes.data(), bytes.size(), pos, wire_type);
    }
    throw std::runtime_error("onnx_mini: no GraphProto in ONNX file");
}

}  // namespace detail

inline std::vector<TensorF32> load_onnx_f32_initializers_seq(const std::string& onnx_path) {
    auto bytes = detail::read_file_bytes(onnx_path);
    const uint8_t* graph_ptr = nullptr;
    size_t graph_len = 0;
    detail::locate_graph(bytes, graph_ptr, graph_len);

    std::vector<TensorF32> result;
    size_t gpos = 0;
    while (gpos < graph_len) {
        uint64_t tag = detail::read_varint(graph_ptr, graph_len, gpos);
        uint32_t field_num = static_cast<uint32_t>(tag >> 3);
        uint32_t wire_type = static_cast<uint32_t>(tag & 7);
        if (field_num == 5 && wire_type == 2) {
            uint64_t n = detail::read_varint(graph_ptr, graph_len, gpos);
            if (n > graph_len - gpos) throw std::runtime_error("onnx_mini: truncated initializer");
            int32_t dtype = 0;
            TensorF32 t = detail::parse_tensor_proto(graph_ptr + gpos, static_cast<size_t>(n), dtype);
            gpos += static_cast<size_t>(n);
            if (dtype == 1 && !t.data.empty()) {
                result.push_back(std::move(t));
            }
        } else {
            detail::skip_field(graph_ptr, graph_len, gpos, wire_type);
        }
    }
    return result;
}

inline std::unordered_map<std::string, TensorF32> load_onnx_f32_initializers(const std::string& onnx_path) {
    auto seq = load_onnx_f32_initializers_seq(onnx_path);
    std::unordered_map<std::string, TensorF32> map;
    map.reserve(seq.size() * 2);
    for (auto& t : seq) {
        if (!t.name.empty()) {
            std::string key = t.name;
            map.emplace(std::move(key), std::move(t));
        }
    }
    return map;
}

}  // namespace openfocus::onnx_mini
