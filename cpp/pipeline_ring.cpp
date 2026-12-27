#include "async_pipeline.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "io_kernels.hpp"
#include "lanczos_warp.hpp"
#include "thread_pool.hpp"

namespace openfocus {
namespace {

uint8_t* aligned_alloc_64(size_t bytes) {
    const size_t request = bytes == 0 ? 1 : bytes;
#if defined(_WIN32)
    void* ptr = _aligned_malloc(request, 64);
#else
    const size_t rounded = (request + 63u) & ~static_cast<size_t>(63u);
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, rounded == 0 ? 64 : rounded) != 0) {
        ptr = nullptr;
    }
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return static_cast<uint8_t*>(ptr);
}

void aligned_free_64(void* ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline uint16_t bswap16_value(uint16_t v) {
    return static_cast<uint16_t>((v >> 8) | (v << 8));
}

bool host_is_big_endian() noexcept {
    const uint16_t probe = 1;
    return *reinterpret_cast<const uint8_t*>(&probe) == 0;
}

void swap_tiff_channels_inplace(uint8_t* dst, size_t expected_bytes, int itemsize,
                                bool swap_bytes, bool swap_rb, int warp_threads) {
    const int threads = warp_threads > 0 ? warp_threads : 1;
    const bool parallel = threads > 1 && expected_bytes >= (static_cast<size_t>(1) << 20);
    auto run_chunks = [&](int64_t total, auto&& chunk) {
        if (!parallel) {
            chunk(0, total);
            return;
        }
        const int64_t slices = static_cast<int64_t>(threads) * 4;
        const int64_t band = std::max<int64_t>(1, (total + slices - 1) / slices);
        openfocus::parallel_for(total, band, threads, chunk);
    };
    if (itemsize == 1) {
        if (!swap_rb) {
            return;
        }
        const size_t pixels = expected_bytes / 3u;
        run_chunks(static_cast<int64_t>(pixels), [&](int64_t begin, int64_t end) {
            for (size_t i = static_cast<size_t>(begin); i < static_cast<size_t>(end); ++i) {
                uint8_t* p = dst + i * 3u;
                std::swap(p[0], p[2]);
            }
        });
        return;
    }
    uint16_t* p16 = reinterpret_cast<uint16_t*>(dst);
    const size_t pixels = expected_bytes / 6u;
    if (swap_bytes && swap_rb) {
        run_chunks(static_cast<int64_t>(pixels), [&](int64_t begin, int64_t end) {
            for (size_t i = static_cast<size_t>(begin); i < static_cast<size_t>(end); ++i) {
                uint16_t* p = p16 + i * 3u;
                const uint16_t r = bswap16_value(p[0]);
                const uint16_t g = bswap16_value(p[1]);
                const uint16_t b = bswap16_value(p[2]);
                p[0] = b;
                p[1] = g;
                p[2] = r;
            }
        });
    } else if (swap_bytes) {
        const size_t samples = pixels * 3u;
        run_chunks(static_cast<int64_t>(samples), [&](int64_t begin, int64_t end) {
            for (size_t i = static_cast<size_t>(begin); i < static_cast<size_t>(end); ++i) {
                p16[i] = bswap16_value(p16[i]);
            }
        });
    } else if (swap_rb) {
        run_chunks(static_cast<int64_t>(pixels), [&](int64_t begin, int64_t end) {
            for (size_t i = static_cast<size_t>(begin); i < static_cast<size_t>(end); ++i) {
                uint16_t* p = p16 + i * 3u;
                std::swap(p[0], p[2]);
            }
        });
    }
}

uint8_t ring_selftest_pattern(size_t frame, size_t index) {
    return static_cast<uint8_t>(
        (frame * 131u + index * 17u + (index >> 3) * 29u + ((frame ^ index) >> 2)) & 0xFFu);
}

class ScopedFd {
public:
    ScopedFd() noexcept = default;
    explicit ScopedFd(int fd) noexcept : fd_(fd) {}
    ~ScopedFd() { close(); }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&& other) noexcept : fd_(other.fd_) { other.fd_ = -1; }
    ScopedFd& operator=(ScopedFd&& other) noexcept {
        if (this != &other) {
            close();
            fd_ = other.fd_;
            other.fd_ = -1;
        }
        return *this;
    }

    int get() const noexcept { return fd_; }

    void close() noexcept {
        if (fd_ >= 0) {
#if defined(_WIN32)
            _close(fd_);
#else
            ::close(fd_);
#endif
            fd_ = -1;
        }
    }

private:
    int fd_ = -1;
};

ScopedFd open_tiff_readonly(const std::string& path) {
    const std::filesystem::path fs_path = std::filesystem::u8path(path);
#if defined(_WIN32)
    const int fd = _wopen(fs_path.c_str(), _O_RDONLY | _O_BINARY);
#else
    const int fd = ::open(fs_path.c_str(), O_RDONLY);
#endif
    if (fd < 0) {
        throw std::runtime_error("tiff ring: cannot open '" + path + "'");
    }
    return ScopedFd(fd);
}

void seek_fd(int fd, uint64_t offset, const std::string& path) {
#if defined(_WIN32)
    if (offset > static_cast<uint64_t>(std::numeric_limits<__int64>::max())) {
        throw std::runtime_error("tiff ring: data offset out of range for '" + path + "'");
    }
    const __int64 position = _lseeki64(fd, static_cast<__int64>(offset), SEEK_SET);
#else
    if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
        throw std::runtime_error("tiff ring: data offset out of range for '" + path + "'");
    }
    const off_t position = ::lseek(fd, static_cast<off_t>(offset), SEEK_SET);
#endif
    if (position < 0 || static_cast<uint64_t>(position) != offset) {
        throw std::runtime_error("tiff ring: seek failed for '" + path + "'");
    }
}

void read_exact_fd(int fd, uint8_t* dst, size_t bytes, const std::string& path) {
    uint8_t* cursor = dst;
    size_t remaining = bytes;
    while (remaining > 0) {
        const size_t chunk = remaining > (static_cast<size_t>(1) << 30)
            ? (static_cast<size_t>(1) << 30) : remaining;
#if defined(_WIN32)
        const int got = _read(fd, cursor, static_cast<unsigned int>(chunk));
        if (got <= 0) {
            throw std::runtime_error("tiff ring: short read for '" + path + "'");
        }
#else
        const ssize_t got = ::read(fd, cursor, chunk);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("tiff ring: short read for '" + path + "'");
        }
        if (got == 0) {
            throw std::runtime_error("tiff ring: short read for '" + path + "'");
        }
#endif
        cursor += got;
        remaining -= static_cast<size_t>(got);
    }
}

}  // namespace

FrameRingBuffer::FrameRingBuffer(size_t num_slots, size_t slot_bytes, size_t total_frames)
    : num_slots_(std::max<size_t>(2, num_slots)),
      slot_bytes_(slot_bytes),
      total_frames_(total_frames),
      states_(std::max<size_t>(2, num_slots), kEmpty),
      slot_frames_(std::max<size_t>(2, num_slots), 0),
      reserved_frames_(std::max<size_t>(2, num_slots), 0) {
    if (slot_bytes_ > std::numeric_limits<size_t>::max() / num_slots_) {
        throw std::bad_alloc();
    }
    buffers_.reserve(num_slots_);
    try {
        for (size_t slot = 0; slot < num_slots_; ++slot) {
            buffers_.push_back(aligned_alloc_64(slot_bytes_));
        }
    } catch (...) {
        for (uint8_t* buffer : buffers_) {
            aligned_free_64(buffer);
        }
        buffers_.clear();
        throw;
    }
}

FrameRingBuffer::~FrameRingBuffer() {
    for (uint8_t* buffer : buffers_) {
        aligned_free_64(buffer);
    }
}

WorkerScratchBuffers::WorkerScratchBuffers(size_t num_buffers, size_t bytes_per_buffer)
    : num_buffers_(num_buffers), bytes_per_buffer_(bytes_per_buffer) {
    if (num_buffers_ > 0 && bytes_per_buffer_ > std::numeric_limits<size_t>::max() / num_buffers_) {
        throw std::bad_alloc();
    }
    buffers_.reserve(num_buffers_);
    try {
        for (size_t i = 0; i < num_buffers_; ++i) {
            buffers_.push_back(aligned_alloc_64(bytes_per_buffer_));
        }
    } catch (...) {
        for (uint8_t* buffer : buffers_) {
            aligned_free_64(buffer);
        }
        buffers_.clear();
        throw;
    }
}

WorkerScratchBuffers::~WorkerScratchBuffers() {
    for (uint8_t* buffer : buffers_) {
        aligned_free_64(buffer);
    }
}

uint8_t* WorkerScratchBuffers::data(size_t worker) {
    return worker < buffers_.size() ? buffers_[worker] : nullptr;
}

const uint8_t* WorkerScratchBuffers::data(size_t worker) const {
    return worker < buffers_.size() ? buffers_[worker] : nullptr;
}

uint8_t* FrameRingBuffer::slot_data(size_t slot) {
    return slot < buffers_.size() ? buffers_[slot] : nullptr;
}

const uint8_t* FrameRingBuffer::slot_data(size_t slot) const {
    return slot < buffers_.size() ? buffers_[slot] : nullptr;
}

int FrameRingBuffer::acquire_write(size_t frame_index) {
    const size_t slot = frame_index % num_slots_;
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&]() {
        if (cancelled_.load(std::memory_order_relaxed) || error_) {
            return true;
        }
        if (frame_index >= total_frames_ || frame_index < next_consume_index_) {
            return true;
        }
        if (frame_index - next_consume_index_ >= num_slots_) {
            return false;
        }
        return states_[slot] == kEmpty;
    });
    if (cancelled_.load(std::memory_order_relaxed) || error_) {
        return -1;
    }
    if (frame_index >= total_frames_ || frame_index < next_consume_index_
            || frame_index - next_consume_index_ >= num_slots_
            || states_[slot] != kEmpty) {
        return -1;
    }
    states_[slot] = kReserved;
    reserved_frames_[slot] = frame_index;
    return static_cast<int>(slot);
}

void FrameRingBuffer::commit_write(int slot, size_t frame_index) {
    if (slot < 0 || static_cast<size_t>(slot) >= num_slots_) {
        throw std::out_of_range("FrameRingBuffer: commit slot out of range");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t index = static_cast<size_t>(slot);
        if (states_[index] != kReserved || reserved_frames_[index] != frame_index) {
            throw std::logic_error("FrameRingBuffer: commit of unacquired slot");
        }
        states_[index] = kReady;
        slot_frames_[index] = frame_index;
    }
    cv_.notify_all();
}

int FrameRingBuffer::acquire_read(size_t& out_frame_index) {
    std::unique_lock<std::mutex> lock(mutex_);
    const size_t slot = next_consume_index_ % num_slots_;
    cv_.wait(lock, [&]() {
        if (cancelled_.load(std::memory_order_relaxed) || error_) {
            return true;
        }
        if (next_consume_index_ >= total_frames_) {
            return true;
        }
        return states_[slot] == kReady && slot_frames_[slot] == next_consume_index_;
    });
    if (cancelled_.load(std::memory_order_relaxed) || error_) {
        return -1;
    }
    if (next_consume_index_ >= total_frames_) {
        return -1;
    }
    if (states_[slot] != kReady || slot_frames_[slot] != next_consume_index_) {
        return -1;
    }
    out_frame_index = next_consume_index_;
    return static_cast<int>(slot);
}

void FrameRingBuffer::release_read(int slot) {
    if (slot < 0 || static_cast<size_t>(slot) >= num_slots_) {
        throw std::out_of_range("FrameRingBuffer: release slot out of range");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t index = static_cast<size_t>(slot);
        if (states_[index] != kReady || slot_frames_[index] != next_consume_index_) {
            throw std::logic_error("FrameRingBuffer: release of unread slot");
        }
        states_[index] = kEmpty;
        ++next_consume_index_;
    }
    cv_.notify_all();
}

void FrameRingBuffer::cancel() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
}

void FrameRingBuffer::set_error(std::exception_ptr ep) {
    if (!ep) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_) {
            error_ = std::move(ep);
        }
    }
    cv_.notify_all();
}

bool FrameRingBuffer::has_error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<bool>(error_);
}

void FrameRingBuffer::rethrow_if_error() {
    std::exception_ptr error;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        error = error_;
    }
    if (error) {
        std::rethrow_exception(error);
    }
}

bool FrameRingBuffer::is_cancelled() const {
    return cancelled_.load(std::memory_order_acquire);
}

RingSelfTestResult of_ring_self_test_cpp(
    size_t num_frames,
    size_t num_slots,
    int num_workers,
    size_t slot_bytes,
    int64_t cancel_at,
    int64_t fail_at
) {
    FrameRingBuffer ring(num_slots, slot_bytes, num_frames);
    std::atomic<size_t> consumed_atomic{0};
    bool order_ok = true;
    bool checksum_ok = true;

    const auto produce_fn = [&](size_t frame, uint8_t* data, size_t bytes) {
        if (fail_at >= 0 && frame == static_cast<size_t>(fail_at)) {
            throw std::runtime_error("ring self-test injected producer failure");
        }
        if (num_workers > 1) {
            std::this_thread::yield();
            const unsigned delay = static_cast<unsigned>((frame * 7u + 3u) % 5u);
            if (delay == 0u) {
                std::this_thread::sleep_for(std::chrono::microseconds(60));
            } else if (delay == 1u) {
                std::this_thread::sleep_for(std::chrono::microseconds(15));
            }
        }
        for (size_t index = 0; index < bytes; ++index) {
            data[index] = ring_selftest_pattern(frame, index);
        }
    };

    const auto consume_fn = [&](size_t frame, const uint8_t* data, size_t bytes) {
        if (frame != consumed_atomic.load(std::memory_order_relaxed)) {
            order_ok = false;
        }
        for (size_t index = 0; index < bytes; ++index) {
            if (data[index] != ring_selftest_pattern(frame, index)) {
                checksum_ok = false;
                break;
            }
        }
        consumed_atomic.store(frame + 1, std::memory_order_relaxed);
    };

    const auto cancel_fn = [&](size_t) {
        return cancel_at >= 0
            && static_cast<size_t>(cancel_at) < num_frames
            && consumed_atomic.load(std::memory_order_relaxed) >= static_cast<size_t>(cancel_at);
    };

    run_ordered_ring_pipeline(ring, num_frames, num_workers, produce_fn, consume_fn, cancel_fn);

    return RingSelfTestResult{
        consumed_atomic.load(std::memory_order_relaxed),
        ring.total_allocated_bytes(),
        order_ok,
        checksum_ok,
        ring.is_cancelled(),
    };
}

RingWarpGainSummary of_ring_warp_gain_reduce_cpp(
    const uint8_t* frames,
    int itemsize,
    size_t num_frames,
    int64_t height,
    int64_t width,
    const double* minv,
    const float* gains,
    const void* wtab,
    uint8_t* output,
    int64_t out_h,
    int64_t out_w,
    size_t num_slots,
    int num_workers,
    bool allow_simd,
    int64_t cancel_at
) {
    if (frames == nullptr || minv == nullptr || gains == nullptr || wtab == nullptr) {
        throw std::invalid_argument("ring warp: missing frame, matrix, gain or weight data");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("ring warp: uint8 or uint16 RGB frames required");
    }
    if (height <= 0 || width <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("ring warp: invalid image geometry");
    }

    const size_t frame_bytes = static_cast<size_t>(height) * static_cast<size_t>(width)
        * 3u * static_cast<size_t>(itemsize);
    const size_t slot_bytes = static_cast<size_t>(out_h) * static_cast<size_t>(out_w)
        * 3u * static_cast<size_t>(itemsize);
    if (num_frames > 0 && slot_bytes > std::numeric_limits<size_t>::max() / num_frames) {
        throw std::bad_alloc();
    }
    const size_t output_bytes = num_frames * slot_bytes;

    FrameRingBuffer ring(num_slots, slot_bytes, num_frames);
    std::atomic<size_t> consumed_atomic{0};
    bool order_ok = true;
    bool checksum_ok = true;

    const auto produce_fn = [&](size_t frame, uint8_t* slot, size_t bytes) {
        (void)bytes;
        ArrayView src{};
        src.data = const_cast<uint8_t*>(frames + frame * frame_bytes);
        src.shape[0] = height;
        src.shape[1] = width;
        src.shape[2] = 3;
        src.stride[0] = width * 3;
        src.stride[1] = 3;
        src.stride[2] = 1;
        src.ndim = 3;
        src.itemsize = itemsize;
        src.is_signed = false;
        src.is_float = false;

        ArrayView dst{};
        dst.data = slot;
        dst.shape[0] = out_h;
        dst.shape[1] = out_w;
        dst.shape[2] = 3;
        dst.stride[0] = out_w * 3;
        dst.stride[1] = 3;
        dst.stride[2] = 1;
        dst.ndim = 3;
        dst.itemsize = itemsize;
        dst.is_signed = false;
        dst.is_float = false;

        of_lanczos4_warp_rows_cpp(
            src, dst, minv + frame * 9u, wtab, 0, out_h, allow_simd,
            nullptr, 0, gains + frame * 3u);
    };

    const auto consume_fn = [&](size_t frame, const uint8_t* slot, size_t bytes) {
        if (frame != consumed_atomic.load(std::memory_order_relaxed)) {
            order_ok = false;
        }
        if (slot == nullptr || bytes != slot_bytes
                || (frame + 1) * slot_bytes > output_bytes) {
            checksum_ok = false;
        } else if (output != nullptr) {
            std::memcpy(output + frame * slot_bytes, slot, slot_bytes);
        }
        consumed_atomic.store(frame + 1, std::memory_order_relaxed);
    };

    const auto cancel_fn = [&](size_t) {
        return cancel_at >= 0
            && static_cast<size_t>(cancel_at) < num_frames
            && consumed_atomic.load(std::memory_order_relaxed) >= static_cast<size_t>(cancel_at);
    };

    run_ordered_ring_pipeline(ring, num_frames, num_workers, produce_fn, consume_fn, cancel_fn);

    return RingWarpGainSummary{
        consumed_atomic.load(std::memory_order_relaxed),
        ring.total_allocated_bytes(),
        order_ok,
        checksum_ok,
        ring.is_cancelled(),
    };
}

void apply_exposure_gain_inplace(
    uint8_t* dst,
    size_t pixels,
    int itemsize,
    const float* gains,
    bool normalize_gain,
    int warp_threads
) {
    const int threads = warp_threads > 0 ? warp_threads : 1;
    const size_t expected_bytes = pixels * 3u * static_cast<size_t>(itemsize);
    const bool parallel = threads > 1 && expected_bytes >= (static_cast<size_t>(1) << 20);
    auto run_chunks = [&](int64_t total, auto&& chunk) {
        if (!parallel) {
            chunk(0, total);
            return;
        }
        const int64_t slices = static_cast<int64_t>(threads) * 4;
        const int64_t band = std::max<int64_t>(1, (total + slices - 1) / slices);
        openfocus::parallel_for(total, band, threads, chunk);
    };
    if (itemsize == 1) {
        uint8_t lut[3][256];
        for (int k = 0; k < 3; ++k) {
            const float g = gains[k];
            for (int v = 0; v < 256; ++v) {
                const float scaled = std::nearbyintf(static_cast<float>(v) * g);
                lut[k][v] = static_cast<uint8_t>(std::min(std::max(scaled, 0.0f), 255.0f));
            }
        }
        run_chunks(static_cast<int64_t>(pixels), [&](int64_t begin, int64_t end) {
            for (size_t i = static_cast<size_t>(begin); i < static_cast<size_t>(end); ++i) {
                uint8_t* p = dst + i * 3u;
                p[0] = lut[0][p[0]];
                p[1] = lut[1][p[1]];
                p[2] = lut[2][p[2]];
            }
        });
        return;
    }
    uint16_t* p16 = reinterpret_cast<uint16_t*>(dst);
    run_chunks(static_cast<int64_t>(pixels), [&](int64_t begin, int64_t end) {
        for (size_t i = static_cast<size_t>(begin); i < static_cast<size_t>(end); ++i) {
            uint16_t* p = p16 + i * 3u;
            for (int k = 0; k < 3; ++k) {
                if (normalize_gain) {
                    const float normalized = static_cast<float>(p[k]) * static_cast<float>(255.0 / 65535.0);
                    const float adjusted = std::min(std::max(normalized * gains[k], 0.0f), 255.0f);
                    p[k] = static_cast<uint16_t>(std::min(
                        std::max(std::nearbyintf(adjusted * static_cast<float>(65535.0 / 255.0)), 0.0f),
                        65535.0f));
                } else {
                    p[k] = static_cast<uint16_t>(std::min(
                        std::max(std::nearbyintf(static_cast<float>(p[k]) * gains[k]), 0.0f), 65535.0f));
                }
            }
        }
    });
}

namespace {

void copy_oriented_pixel(uint8_t* dst, const uint8_t* src, int src_channels, int itemsize,
                         bool swap_bytes, bool swap_rb) noexcept {
    if (src_channels == 1) {
        if (itemsize == 1) {
            const uint8_t v = src[0];
            dst[0] = v;
            dst[1] = v;
            dst[2] = v;
            return;
        }
        const uint8_t lo = swap_bytes ? src[1] : src[0];
        const uint8_t hi = swap_bytes ? src[0] : src[1];
        dst[0] = lo;
        dst[1] = hi;
        dst[2] = lo;
        dst[3] = hi;
        dst[4] = lo;
        dst[5] = hi;
        return;
    }
    if (itemsize == 1) {
        if (swap_rb) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        } else {
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
        }
        return;
    }
    const int order[3] = {swap_rb ? 2 : 0, 1, swap_rb ? 0 : 2};
    for (int k = 0; k < 3; ++k) {
        const uint8_t* s = src + static_cast<size_t>(order[k]) * 2u;
        uint8_t* d = dst + static_cast<size_t>(k) * 2u;
        d[0] = swap_bytes ? s[1] : s[0];
        d[1] = swap_bytes ? s[0] : s[1];
    }
}

void expand_gray_bytes(uint8_t* dst, const uint8_t* src, size_t raw_bytes,
                       int itemsize, bool swap_bytes) noexcept {
    if (itemsize == 1) {
        for (size_t i = 0; i < raw_bytes; ++i) {
            const uint8_t v = src[i];
            uint8_t* d = dst + i * 3u;
            d[0] = v;
            d[1] = v;
            d[2] = v;
        }
        return;
    }
    const size_t samples = raw_bytes / 2u;
    for (size_t i = 0; i < samples; ++i) {
        const uint8_t a = src[i * 2u];
        const uint8_t b = src[i * 2u + 1u];
        const uint8_t lo = swap_bytes ? b : a;
        const uint8_t hi = swap_bytes ? a : b;
        uint8_t* d = dst + i * 6u;
        d[0] = lo;
        d[1] = hi;
        d[2] = lo;
        d[3] = hi;
        d[4] = lo;
        d[5] = hi;
    }
}

void write_oriented_raw_row(
    uint8_t* dst,
    const uint8_t* raw_row,
    int64_t raw_r,
    uint16_t orientation,
    int64_t raw_h,
    int64_t raw_w,
    int64_t logical_w,
    int src_channels,
    int itemsize,
    bool swap_bytes,
    bool swap_rb
) noexcept {
    const size_t src_pixel_bytes = static_cast<size_t>(src_channels * itemsize);
    const size_t dst_pixel_bytes = static_cast<size_t>(3 * itemsize);
    const size_t dst_row_bytes = static_cast<size_t>(logical_w) * dst_pixel_bytes;
    auto emit = [&](int64_t out_r, int64_t out_c, const uint8_t* src) {
        copy_oriented_pixel(
            dst + static_cast<size_t>(out_r) * dst_row_bytes
                + static_cast<size_t>(out_c) * dst_pixel_bytes,
            src, src_channels, itemsize, swap_bytes, swap_rb);
    };
    switch (orientation) {
        case 2:
            for (int64_t c = 0; c < raw_w; ++c) {
                emit(raw_r, raw_w - 1 - c, raw_row + static_cast<size_t>(c) * src_pixel_bytes);
            }
            break;
        case 3:
            for (int64_t c = 0; c < raw_w; ++c) {
                emit(raw_h - 1 - raw_r, raw_w - 1 - c, raw_row + static_cast<size_t>(c) * src_pixel_bytes);
            }
            break;
        case 4:
            for (int64_t c = 0; c < raw_w; ++c) {
                emit(raw_h - 1 - raw_r, c, raw_row + static_cast<size_t>(c) * src_pixel_bytes);
            }
            break;
        case 5:
            for (int64_t c = 0; c < raw_w; ++c) {
                emit(c, raw_r, raw_row + static_cast<size_t>(c) * src_pixel_bytes);
            }
            break;
        case 6:
            for (int64_t c = 0; c < raw_w; ++c) {
                emit(c, raw_h - 1 - raw_r, raw_row + static_cast<size_t>(c) * src_pixel_bytes);
            }
            break;
        case 7:
            for (int64_t c = 0; c < raw_w; ++c) {
                emit(raw_w - 1 - c, raw_h - 1 - raw_r, raw_row + static_cast<size_t>(c) * src_pixel_bytes);
            }
            break;
        case 8:
            for (int64_t c = 0; c < raw_w; ++c) {
                emit(raw_w - 1 - c, raw_r, raw_row + static_cast<size_t>(c) * src_pixel_bytes);
            }
            break;
        default:
            break;
    }
}

template <typename EmitRows>
void stream_raw_tiff_rows(
    const TiffFrameSpec& spec,
    int64_t raw_h,
    size_t raw_row_bytes,
    int64_t chunk_rows,
    EmitRows&& emit_rows
) {
    const uint64_t raw_frame_bytes = static_cast<uint64_t>(raw_h)
        * static_cast<uint64_t>(raw_row_bytes);
    if (spec.compression == 1u && spec.strip_offsets.empty()) {
        if (spec.data_bytes != raw_frame_bytes) {
            throw std::runtime_error("tiff ring: byte count mismatch for '" + spec.path + "'");
        }
        std::vector<uint8_t> row_buf(static_cast<size_t>(chunk_rows) * raw_row_bytes);
        ScopedFd fd = open_tiff_readonly(spec.path);
        seek_fd(fd.get(), spec.data_offset, spec.path);
        int64_t raw_r = 0;
        while (raw_r < raw_h) {
            const int64_t n = std::min<int64_t>(chunk_rows, raw_h - raw_r);
            read_exact_fd(fd.get(), row_buf.data(),
                          static_cast<size_t>(n) * raw_row_bytes, spec.path);
            emit_rows(row_buf.data(), raw_r, n);
            raw_r += n;
        }
        fd.close();
        return;
    }
    if (spec.compression == 1u) {
        uint64_t total_strip_bytes = 0;
        for (uint64_t count : spec.strip_byte_counts) {
            if (count > std::numeric_limits<uint64_t>::max() - total_strip_bytes) {
                throw std::runtime_error("tiff ring: strip byte count overflow for '" + spec.path + "'");
            }
            total_strip_bytes += count;
        }
        if (total_strip_bytes != raw_frame_bytes) {
            throw std::runtime_error("tiff ring: byte count mismatch for '" + spec.path + "'");
        }
        const int64_t rps = spec.rows_per_strip > 0u
            ? std::min<int64_t>(static_cast<int64_t>(spec.rows_per_strip), raw_h)
            : raw_h;
        const int64_t expected_strips = (raw_h + rps - 1) / rps;
        if (static_cast<int64_t>(spec.strip_offsets.size()) != expected_strips) {
            throw std::runtime_error("tiff ring: strip count mismatch for '" + spec.path + "'");
        }
        std::vector<uint8_t> row_buf(static_cast<size_t>(chunk_rows) * raw_row_bytes);
        ScopedFd fd = open_tiff_readonly(spec.path);
        bool has_pos = false;
        uint64_t file_pos = 0;
        int64_t raw_r = 0;
        for (size_t s = 0; s < spec.strip_offsets.size(); ++s) {
            const uint64_t strip_off = spec.strip_offsets[s];
            const uint64_t strip_cnt = spec.strip_byte_counts[s];
            const int64_t strip_rows = std::min<int64_t>(rps, raw_h - raw_r);
            const uint64_t expected_strip = static_cast<uint64_t>(strip_rows)
                * static_cast<uint64_t>(raw_row_bytes);
            if (strip_cnt != expected_strip) {
                throw std::runtime_error(
                    "tiff ring: strip byte count mismatch for '" + spec.path + "'");
            }
            if (!has_pos || strip_off != file_pos) {
                seek_fd(fd.get(), strip_off, spec.path);
                has_pos = true;
                file_pos = strip_off;
            }
            int64_t done = 0;
            while (done < strip_rows) {
                const int64_t n = std::min<int64_t>(chunk_rows, strip_rows - done);
                read_exact_fd(fd.get(), row_buf.data(),
                              static_cast<size_t>(n) * raw_row_bytes, spec.path);
                emit_rows(row_buf.data(), raw_r + done, n);
                done += n;
                file_pos += static_cast<uint64_t>(n) * raw_row_bytes;
            }
            raw_r += strip_rows;
        }
        fd.close();
        return;
    }
    const uint64_t single_off = spec.data_offset;
    const uint64_t single_cnt = spec.data_bytes;
    const uint64_t* offsets_ptr = spec.strip_offsets.empty()
        ? &single_off : spec.strip_offsets.data();
    const uint64_t* counts_ptr = spec.strip_byte_counts.empty()
        ? &single_cnt : spec.strip_byte_counts.data();
    const size_t num_strips = spec.strip_offsets.empty() ? 1u : spec.strip_offsets.size();
    const int64_t rps = spec.rows_per_strip > 0u
        ? std::min<int64_t>(static_cast<int64_t>(spec.rows_per_strip), raw_h)
        : raw_h;
    const int64_t expected_strips = (raw_h + rps - 1) / rps;
    if (static_cast<int64_t>(num_strips) != expected_strips) {
        throw std::runtime_error("tiff ring: PackBits strip count mismatch for '" + spec.path + "'");
    }
    ScopedFd fd = open_tiff_readonly(spec.path);
    bool has_pos = false;
    uint64_t file_pos = 0;
    int64_t raw_r = 0;
    std::vector<uint8_t> comp_buf;
    std::vector<uint8_t> strip_buf;
    for (size_t s = 0; s < num_strips; ++s) {
        const uint64_t strip_off = offsets_ptr[s];
        const uint64_t strip_cnt = counts_ptr[s];
        const int64_t strip_rows = std::min<int64_t>(rps, raw_h - raw_r);
        const uint64_t expected_strip = static_cast<uint64_t>(strip_rows)
            * static_cast<uint64_t>(raw_row_bytes);
        if (strip_cnt == 0u || strip_cnt > static_cast<uint64_t>(
                std::numeric_limits<size_t>::max())
                || expected_strip > static_cast<uint64_t>(
                    std::numeric_limits<size_t>::max())) {
            throw std::runtime_error(
                "tiff ring: corrupt PackBits strip size for '" + spec.path + "'");
        }
        comp_buf.resize(static_cast<size_t>(strip_cnt));
        strip_buf.resize(static_cast<size_t>(expected_strip));
        if (!has_pos || strip_off != file_pos) {
            seek_fd(fd.get(), strip_off, spec.path);
            has_pos = true;
            file_pos = strip_off;
        }
        read_exact_fd(fd.get(), comp_buf.data(), comp_buf.size(), spec.path);
        file_pos += strip_cnt;

        ArrayView src_view{};
        src_view.data = comp_buf.data();
        src_view.shape[0] = static_cast<int64_t>(strip_cnt);
        src_view.stride[0] = 1;
        src_view.ndim = 1;
        src_view.itemsize = 1;
        src_view.is_signed = false;
        src_view.is_float = false;

        ArrayView dst_view{};
        dst_view.data = strip_buf.data();
        dst_view.shape[0] = static_cast<int64_t>(expected_strip);
        dst_view.stride[0] = 1;
        dst_view.ndim = 1;
        dst_view.itemsize = 1;
        dst_view.is_signed = false;
        dst_view.is_float = false;

        const int64_t decoded = openfocus::io::packbits_decode(src_view, dst_view);
        if (decoded != static_cast<int64_t>(expected_strip)) {
            throw std::runtime_error(
                "tiff ring: short or corrupt PackBits strip for '" + spec.path + "'");
        }
        emit_rows(strip_buf.data(), raw_r, strip_rows);
        raw_r += strip_rows;
    }
    fd.close();
}

void read_tiff_rows_into_rgb(
    const TiffFrameSpec& spec,
    uint8_t* dst,
    size_t expected_bytes,
    int itemsize,
    int64_t in_h,
    int64_t in_w,
    uint16_t orientation,
    uint16_t src_channels,
    bool apply_swap_rb
) {
    if (in_h <= 0 || in_w <= 0) {
        throw std::invalid_argument(
            "tiff ring: positive image dimensions required for oriented or grayscale TIFF '"
            + spec.path + "'");
    }
    const uint64_t itemsize64 = static_cast<uint64_t>(itemsize);
    const uint64_t logical_h = static_cast<uint64_t>(in_h);
    const uint64_t logical_w = static_cast<uint64_t>(in_w);
    const uint64_t output_pixel_bytes = 3u * itemsize64;
    if (logical_h > std::numeric_limits<uint64_t>::max() / output_pixel_bytes
            || logical_w > std::numeric_limits<uint64_t>::max()
                / (logical_h * output_pixel_bytes)
            || logical_h * logical_w * output_pixel_bytes
                != static_cast<uint64_t>(expected_bytes)) {
        throw std::runtime_error("tiff ring: geometry byte count mismatch for '" + spec.path + "'");
    }
    const bool swap_axes = tiff_orientation_swaps_dimensions(orientation);
    const int64_t raw_h = static_cast<int64_t>(swap_axes ? logical_w : logical_h);
    const int64_t raw_w = static_cast<int64_t>(swap_axes ? logical_h : logical_w);
    const uint64_t raw_row_bytes64 = static_cast<uint64_t>(raw_w)
        * static_cast<uint64_t>(src_channels) * itemsize64;
    if (raw_row_bytes64 == 0u
            || static_cast<uint64_t>(raw_h) > std::numeric_limits<uint64_t>::max() / raw_row_bytes64) {
        throw std::runtime_error("tiff ring: geometry byte count mismatch for '" + spec.path + "'");
    }
    const size_t raw_row_bytes = static_cast<size_t>(raw_row_bytes64);
    const bool swap_bytes = (itemsize == 2) && (spec.big_endian != host_is_big_endian());
    const bool swap_rb = apply_swap_rb && src_channels == 3u;
    const int64_t max_chunk_bytes = 8 << 20;
    const int64_t chunk_rows = std::max<int64_t>(
        1, std::min<int64_t>(
            raw_h, std::max<int64_t>(
                1, max_chunk_bytes / static_cast<int64_t>(raw_row_bytes))));
    auto emit_rows = [&](const uint8_t* buf, int64_t first_row, int64_t rows, bool bytes_swap) {
        if (orientation == 1u) {
            expand_gray_bytes(
                dst + static_cast<size_t>(first_row)
                    * static_cast<size_t>(logical_w) * static_cast<size_t>(3 * itemsize),
                buf, static_cast<size_t>(rows) * raw_row_bytes, itemsize, bytes_swap);
            return;
        }
        for (int64_t k = 0; k < rows; ++k) {
            write_oriented_raw_row(
                dst, buf + static_cast<size_t>(k) * raw_row_bytes, first_row + k,
                orientation, raw_h, raw_w, static_cast<int64_t>(logical_w), src_channels,
                itemsize, bytes_swap, swap_rb);
        }
    };
    if (spec.memory) {
        if (spec.memory->size() != expected_bytes) {
            throw std::runtime_error(
                "tiff ring: in-memory frame byte count mismatch for '" + spec.path + "'");
        }
        // In-memory payloads are contractually native-endian packed RGB.
        if (orientation == 1u) {
            std::memcpy(dst, spec.memory->data(), expected_bytes);
        } else {
            emit_rows(spec.memory->data(), 0, raw_h, false);
        }
        return;
    }
    stream_raw_tiff_rows(spec, raw_h, raw_row_bytes, chunk_rows,
                         [&](const uint8_t* buf, int64_t first_row, int64_t rows) {
                             emit_rows(buf, first_row, rows, swap_bytes);
                         });
}

}  // namespace

void read_rgb_tiff_into(
    const TiffFrameSpec& spec,
    uint8_t* dst,
    size_t expected_bytes,
    int itemsize,
    int64_t in_h,
    int64_t in_w,
    int warp_threads,
    bool apply_swap_rb
) {
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("tiff ring: uint8 or uint16 RGB frames required");
    }
    if (dst == nullptr) {
        throw std::invalid_argument("tiff ring: destination buffer is null");
    }
    if (spec.compression != 1u && spec.compression != 32773u) {
        throw std::invalid_argument("tiff ring: unsupported TIFF compression for '" + spec.path + "'");
    }
    if (spec.strip_offsets.size() != spec.strip_byte_counts.size()) {
        throw std::invalid_argument(
            "tiff ring: strip offsets and byte counts length mismatch for '" + spec.path + "'");
    }
    if (expected_bytes % (3u * static_cast<size_t>(itemsize)) != 0u) {
        throw std::runtime_error("tiff ring: non-RGB byte count for '" + spec.path + "'");
    }
    if (spec.orientation < 1u || spec.orientation > 8u) {
        throw std::invalid_argument(
            "tiff ring: unsupported TIFF orientation (" + std::to_string(spec.orientation)
            + ") for '" + spec.path + "'");
    }
    const uint16_t stored_channels = spec.memory ? 3u : spec.channels;
    if (stored_channels != 1u && stored_channels != 3u) {
        throw std::invalid_argument(
            "tiff ring: expected 1 or 3 stored channels for '" + spec.path + "'");
    }
    if (spec.orientation != 1u || stored_channels != 3u) {
        read_tiff_rows_into_rgb(spec, dst, expected_bytes, itemsize, in_h, in_w,
                                spec.orientation, stored_channels,
                                spec.swap_rb && apply_swap_rb);
        return;
    }
    if (spec.memory) {
        if (spec.memory->size() != expected_bytes) {
            throw std::runtime_error(
                "tiff ring: in-memory frame byte count mismatch for '" + spec.path + "'");
        }
        std::memcpy(dst, spec.memory->data(), expected_bytes);
        swap_tiff_channels_inplace(dst, expected_bytes, itemsize, false,
                                   spec.swap_rb && apply_swap_rb, warp_threads);
        return;
    }

    if (spec.compression == 1u && spec.strip_offsets.empty()) {
        if (spec.data_bytes != static_cast<uint64_t>(expected_bytes)) {
            throw std::runtime_error("tiff ring: byte count mismatch for '" + spec.path + "'");
        }
        ScopedFd fd = open_tiff_readonly(spec.path);
        seek_fd(fd.get(), spec.data_offset, spec.path);
        read_exact_fd(fd.get(), dst, expected_bytes, spec.path);
        fd.close();
    } else if (spec.compression == 1u) {
        uint64_t total_strip_bytes = 0;
        for (uint64_t count : spec.strip_byte_counts) {
            if (count > std::numeric_limits<uint64_t>::max() - total_strip_bytes) {
                throw std::runtime_error("tiff ring: strip byte count overflow for '" + spec.path + "'");
            }
            total_strip_bytes += count;
        }
        if (total_strip_bytes != static_cast<uint64_t>(expected_bytes)) {
            throw std::runtime_error("tiff ring: byte count mismatch for '" + spec.path + "'");
        }
        ScopedFd fd = open_tiff_readonly(spec.path);
        bool has_pos = false;
        uint64_t file_pos = 0;
        size_t dst_offset = 0;
        for (size_t s = 0; s < spec.strip_offsets.size(); ++s) {
            const uint64_t strip_off = spec.strip_offsets[s];
            const uint64_t strip_cnt = spec.strip_byte_counts[s];
            if (strip_cnt == 0u) {
                continue;
            }
            if (!has_pos || strip_off != file_pos) {
                seek_fd(fd.get(), strip_off, spec.path);
                has_pos = true;
                file_pos = strip_off;
            }
            read_exact_fd(fd.get(), dst + dst_offset, static_cast<size_t>(strip_cnt), spec.path);
            dst_offset += static_cast<size_t>(strip_cnt);
            file_pos += strip_cnt;
        }
        fd.close();
    } else {
        if (in_h <= 0 || in_w <= 0) {
            throw std::invalid_argument("tiff ring: positive image dimensions required for PackBits");
        }
        const uint64_t row_bytes = static_cast<uint64_t>(in_w) * 3u * static_cast<uint64_t>(itemsize);
        if (row_bytes == 0u
                || static_cast<uint64_t>(in_h) > std::numeric_limits<uint64_t>::max() / row_bytes
                || static_cast<uint64_t>(in_h) * row_bytes != static_cast<uint64_t>(expected_bytes)) {
            throw std::runtime_error("tiff ring: geometry byte count mismatch for '" + spec.path + "'");
        }
        const uint64_t single_off = spec.data_offset;
        const uint64_t single_cnt = spec.data_bytes;
        const uint64_t* offsets_ptr = spec.strip_offsets.empty() ? &single_off : spec.strip_offsets.data();
        const uint64_t* counts_ptr = spec.strip_byte_counts.empty() ? &single_cnt : spec.strip_byte_counts.data();
        const size_t num_strips = spec.strip_offsets.empty() ? 1u : spec.strip_offsets.size();

        const uint64_t rps = spec.rows_per_strip > 0u
            ? std::min<uint64_t>(static_cast<uint64_t>(spec.rows_per_strip), static_cast<uint64_t>(in_h))
            : static_cast<uint64_t>(in_h);
        const uint64_t expected_strips = (static_cast<uint64_t>(in_h) + rps - 1u) / rps;
        if (static_cast<uint64_t>(num_strips) != expected_strips) {
            throw std::runtime_error("tiff ring: PackBits strip count mismatch for '" + spec.path + "'");
        }

        std::vector<size_t> comp_offsets(num_strips);
        uint64_t total_comp_bytes = 0;
        const uint64_t max_buf = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        for (size_t s = 0; s < num_strips; ++s) {
            if (counts_ptr[s] > max_buf - total_comp_bytes
                    || total_comp_bytes + counts_ptr[s] > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                throw std::runtime_error("tiff ring: compressed strip byte count overflow for '" + spec.path + "'");
            }
            comp_offsets[s] = static_cast<size_t>(total_comp_bytes);
            total_comp_bytes += counts_ptr[s];
        }

        std::vector<uint8_t> comp_buf(static_cast<size_t>(total_comp_bytes));
        {
            ScopedFd fd = open_tiff_readonly(spec.path);
            bool has_pos = false;
            uint64_t file_pos = 0;
            for (size_t s = 0; s < num_strips; ++s) {
                const uint64_t strip_off = offsets_ptr[s];
                const uint64_t strip_cnt = counts_ptr[s];
                if (strip_cnt == 0u) {
                    continue;
                }
                if (!has_pos || strip_off != file_pos) {
                    seek_fd(fd.get(), strip_off, spec.path);
                    has_pos = true;
                    file_pos = strip_off;
                }
                read_exact_fd(fd.get(), comp_buf.data() + comp_offsets[s],
                              static_cast<size_t>(strip_cnt), spec.path);
                file_pos += strip_cnt;
            }
        }

        auto decode_strip_range = [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const size_t s = static_cast<size_t>(idx);
                const uint64_t row_start = static_cast<uint64_t>(s) * rps;
                const uint64_t strip_rows = std::min<uint64_t>(
                    rps, static_cast<uint64_t>(in_h) - row_start);
                const size_t dst_off = static_cast<size_t>(row_start * row_bytes);
                const size_t expected_strip_bytes = static_cast<size_t>(strip_rows * row_bytes);

                ArrayView src_view{};
                src_view.data = comp_buf.data() + comp_offsets[s];
                src_view.shape[0] = static_cast<int64_t>(counts_ptr[s]);
                src_view.stride[0] = 1;
                src_view.ndim = 1;
                src_view.itemsize = 1;
                src_view.is_signed = false;
                src_view.is_float = false;

                ArrayView dst_view{};
                dst_view.data = dst + dst_off;
                dst_view.shape[0] = static_cast<int64_t>(expected_strip_bytes);
                dst_view.stride[0] = 1;
                dst_view.ndim = 1;
                dst_view.itemsize = 1;
                dst_view.is_signed = false;
                dst_view.is_float = false;

                const int64_t decoded = openfocus::io::packbits_decode(src_view, dst_view);
                if (decoded != static_cast<int64_t>(expected_strip_bytes)) {
                    throw std::runtime_error(
                        "tiff ring: short or corrupt PackBits strip for '" + spec.path + "'");
                }
            }
        };

        const int threads = warp_threads > 0 ? warp_threads : 1;
        if (num_strips < 4u || threads <= 1) {
            decode_strip_range(0, static_cast<int64_t>(num_strips));
        } else {
            openfocus::parallel_for(static_cast<int64_t>(num_strips), 1, threads, decode_strip_range);
        }
    }

    const bool swap_bytes = (itemsize == 2) && (spec.big_endian != host_is_big_endian());
    swap_tiff_channels_inplace(dst, expected_bytes, itemsize, swap_bytes, spec.swap_rb && apply_swap_rb, warp_threads);
}

void read_uncompressed_rgb_tiff_into(
    const TiffFrameSpec& spec,
    uint8_t* dst,
    size_t expected_bytes,
    int itemsize,
    int warp_threads,
    bool apply_swap_rb
) {
    read_rgb_tiff_into(spec, dst, expected_bytes, itemsize, 0, 0, warp_threads, apply_swap_rb);
}

bool is_identity_warp(
    const double* minv,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w
) {
    if (minv == nullptr) {
        return false;
    }
    if (in_h != out_h || in_w != out_w) {
        return false;
    }
    constexpr double kIdentity[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    for (int i = 0; i < 9; ++i) {
        if (minv[i] != kIdentity[i]) {
            return false;
        }
    }
    return true;
}

bool is_unit_gain(const float* gains) {
    if (gains == nullptr) {
        return false;
    }
    return gains[0] == 1.0f && gains[1] == 1.0f && gains[2] == 1.0f;
}

void produce_tiff_frame_into_slot(
    const TiffFrameSpec* specs,
    size_t frame,
    uint8_t* slot,
    uint8_t* scratch,
    int itemsize,
    int64_t in_h,
    int64_t in_w,
    int64_t out_h,
    int64_t out_w,
    const double* minv,
    const float* gains,
    const void* wtab,
    bool allow_simd,
    int warp_threads
) {
    if (specs == nullptr || slot == nullptr || minv == nullptr || gains == nullptr || wtab == nullptr) {
        throw std::invalid_argument("tiff ring: missing spec, slot, matrix, gain or weight data");
    }
    if (itemsize != 1 && itemsize != 2) {
        throw std::invalid_argument("tiff ring: uint8 or uint16 RGB frames required");
    }
    if (in_h <= 0 || in_w <= 0 || out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("tiff ring: invalid image geometry");
    }
    const size_t frame_bytes = static_cast<size_t>(in_h) * static_cast<size_t>(in_w)
        * 3u * static_cast<size_t>(itemsize);
    const size_t slot_bytes = static_cast<size_t>(out_h) * static_cast<size_t>(out_w)
        * 3u * static_cast<size_t>(itemsize);
    const TiffFrameSpec& spec = specs[frame];

    const int threads = warp_threads > 0 ? warp_threads : 1;
    if (is_identity_warp(minv, in_h, in_w, out_h, out_w)) {
        read_rgb_tiff_into(spec, slot, slot_bytes, itemsize, in_h, in_w, threads);
        if (is_unit_gain(gains)) {
            return;
        }
        apply_exposure_gain_inplace(
            slot, static_cast<size_t>(out_h) * static_cast<size_t>(out_w),
            itemsize, gains, spec.normalize_gain, threads);
        return;
    }
    if (scratch == nullptr) {
        throw std::invalid_argument("tiff ring: missing producer scratch buffer");
    }
    const bool swap_bytes = (itemsize == 2) && (spec.big_endian != host_is_big_endian());
    const bool fused_swap_rb = spec.swap_rb && !swap_bytes;
    read_rgb_tiff_into(
        spec, scratch, frame_bytes, itemsize, in_h, in_w, threads, !fused_swap_rb);

    ArrayView src{};
    src.data = scratch;
    src.shape[0] = in_h;
    src.shape[1] = in_w;
    src.shape[2] = 3;
    src.stride[0] = in_w * 3;
    src.stride[1] = 3;
    src.stride[2] = 1;
    src.ndim = 3;
    src.itemsize = itemsize;
    src.is_signed = false;
    src.is_float = false;

    ArrayView dst{};
    dst.data = slot;
    dst.shape[0] = out_h;
    dst.shape[1] = out_w;
    dst.shape[2] = 3;
    dst.stride[0] = out_w * 3;
    dst.stride[1] = 3;
    dst.stride[2] = 1;
    dst.ndim = 3;
    dst.itemsize = itemsize;
    dst.is_signed = false;
    dst.is_float = false;

    if (threads > 1 && out_h >= 64) {
        const int64_t band = std::max<int64_t>(1, (out_h + threads - 1) / threads);
        openfocus::parallel_for(out_h, band, threads, [&](int64_t row_start, int64_t row_stop) {
            of_lanczos4_warp_rows_cpp(
                src, dst, minv, wtab, row_start, row_stop, allow_simd,
                nullptr, 0, gains, spec.normalize_gain, fused_swap_rb);
        });
    } else {
        of_lanczos4_warp_rows_cpp(
            src, dst, minv, wtab, 0, out_h, allow_simd, nullptr, 0, gains,
            spec.normalize_gain, fused_swap_rb);
    }
}

}  // namespace openfocus
