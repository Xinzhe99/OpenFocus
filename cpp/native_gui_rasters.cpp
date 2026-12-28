#include "native_gui_rasters.hpp"

#include "native_gui_batch.hpp"

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QImageReader>
#include <QObject>
#include <QRgba64>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace openfocus::native_gui {

namespace {

constexpr int kMaxRasterDimension = 16384;
constexpr uint64_t kMaxRasterFrameBytes = uint64_t{512} << 20;
// 16-bit RGB is packed at 6 bytes/pixel but QImage decodes it as RGBX64 at
// 8 bytes/pixel, so valid frames within kMaxRasterFrameBytes need at most
// 4/3 of the packed cap while decoding.
constexpr uint64_t kMaxDecodedRasterImageBytes = (kMaxRasterFrameBytes * 4u) / 3u;
constexpr int kMaxDecodedRasterImageMiB = static_cast<int>(
    (kMaxDecodedRasterImageBytes + (uint64_t{1} << 20) - 1) / (uint64_t{1} << 20));
constexpr uint64_t kMaxRasterTotalBytes = uint64_t{2} << 30;
constexpr int kMaxRasterFrames = 65536;

void set_error(QString* error, const QString& text) {
    if (error) *error = text;
}

QString extension_lower(const QString& path) {
    return QFileInfo(path).suffix().toLower();
}

QString frame_limit_text() {
    return QStringLiteral("Raster frames must be at most %1 px per side, %2 MiB per frame, and %3 GiB total; reduce dimensions or frame count.")
        .arg(kMaxRasterDimension)
        .arg(kMaxRasterFrameBytes / (uint64_t{1} << 20))
        .arg(kMaxRasterTotalBytes / (uint64_t{1} << 30));
}

bool rgba64_is_opaque_rgb(const QImage& image) {
    for (int y = 0; y < image.height(); ++y) {
        const QRgba64* row = reinterpret_cast<const QRgba64*>(image.constScanLine(y));
        for (int x = 0; x < image.width(); ++x) {
            if (row[x].alpha() != 65535u) return false;
        }
    }
    return true;
}

bool decode_raster_frame(
    const QString& path,
    int page,
    std::vector<uint8_t>* packed,
    int* out_width,
    int* out_height,
    int* out_bits,
    QString* error) {
    QImageReader reader(path);
    reader.setAutoTransform(true);
    if (!reader.canRead()) {
        QString detail = reader.errorString();
        if (detail.isEmpty()) detail = QStringLiteral("unsupported or unreadable image format");
        set_error(error, QStringLiteral("Could not read raster frame '%1': %2").arg(path, detail));
        return false;
    }
    if (page > 0 && !reader.jumpToImage(page)) {
        set_error(error, QStringLiteral("Could not select TIFF page %1 of '%2'.").arg(page + 1).arg(path));
        return false;
    }
    const QSize advertised = reader.size();
    if (advertised.isValid() && (advertised.width() > kMaxRasterDimension || advertised.height() > kMaxRasterDimension)) {
        set_error(error, QStringLiteral("Raster frame '%1' is %2x%3; %4")
                        .arg(path).arg(advertised.width()).arg(advertised.height()).arg(frame_limit_text()));
        return false;
    }
    if (advertised.isValid()) {
        const uint64_t advertised_pixels = static_cast<uint64_t>(advertised.width())
            * static_cast<uint64_t>(advertised.height());
        // Worst-case decoded QImage size is 8 bytes/pixel (16-bit RGBX64).
        // Reject advertised dimensions that cannot fit the packed frame cap
        // before QImageReader allocates the decoded image.
        if (advertised_pixels > kMaxDecodedRasterImageBytes / 8u) {
            set_error(error, QStringLiteral("Raster frame '%1' is too large; %2")
                            .arg(path).arg(frame_limit_text()));
            return false;
        }
    }
    const QImage image = reader.read();
    if (image.isNull()) {
        QString detail = reader.errorString();
        if (detail.isEmpty()) detail = QStringLiteral("decode failed");
        set_error(error, QStringLiteral("Could not decode raster frame '%1': %2").arg(path, detail));
        return false;
    }
    if (image.width() <= 0 || image.height() <= 0
            || image.width() > kMaxRasterDimension || image.height() > kMaxRasterDimension) {
        set_error(error, QStringLiteral("Raster frame '%1' has unsupported dimensions %2x%3; %4")
                        .arg(path).arg(image.width()).arg(image.height()).arg(frame_limit_text()));
        return false;
    }

    const QImage::Format format = image.format();
    const bool is_rgbx64 = format == QImage::Format_RGBX64;
    const bool is_rgba64 = format == QImage::Format_RGBA64
        || format == QImage::Format_RGBA64_Premultiplied;
    const bool is_gray16 = format == QImage::Format_Grayscale16;
    int bits = 8;

    if (is_rgbx64 || is_rgba64 || is_gray16) {
        bits = 16;
        if (is_rgba64 && !rgba64_is_opaque_rgb(image)) {
            set_error(error, QStringLiteral("Unsupported alpha channel in raster frame '%1': raster stacks require RGB or grayscale without transparency.").arg(path));
            return false;
        }
    } else {
        if (image.hasAlphaChannel()) {
            set_error(error, QStringLiteral("Unsupported alpha channel in raster frame '%1': raster stacks require RGB or grayscale without transparency.").arg(path));
            return false;
        }
        if (image.depth() > 32) {
            set_error(error, QStringLiteral("Unsupported raster frame '%1': only 8-bit RGB/grayscale or exact 16-bit RGB/grayscale frames are supported.").arg(path));
            return false;
        }
    }

    const int width = image.width();
    const int height = image.height();
    const uint64_t frame_bytes = static_cast<uint64_t>(width) * static_cast<uint64_t>(height)
        * 3u * static_cast<uint64_t>(bits / 8);
    if (frame_bytes > kMaxRasterFrameBytes) {
        set_error(error, QStringLiteral("Raster frame '%1' is too large; %2").arg(path, frame_limit_text()));
        return false;
    }
    packed->assign(static_cast<size_t>(frame_bytes), 0u);

    if (bits == 16) {
        const size_t pixel_stride = 6u;
        for (int y = 0; y < height; ++y) {
            const uchar* row = image.constScanLine(y);
            uint8_t* dst = packed->data() + static_cast<size_t>(y) * static_cast<size_t>(width) * pixel_stride;
            if (is_gray16) {
                for (int x = 0; x < width; ++x) {
                    uint16_t value = 0;
                    std::memcpy(&value, row + static_cast<size_t>(x) * 2u, sizeof(uint16_t));
                    std::memcpy(dst + static_cast<size_t>(x) * pixel_stride, &value, sizeof(uint16_t));
                    std::memcpy(dst + static_cast<size_t>(x) * pixel_stride + 2u, &value, sizeof(uint16_t));
                    std::memcpy(dst + static_cast<size_t>(x) * pixel_stride + 4u, &value, sizeof(uint16_t));
                }
            } else {
                const QRgba64* pixels = reinterpret_cast<const QRgba64*>(row);
                for (int x = 0; x < width; ++x) {
                    const uint16_t r = pixels[x].red();
                    const uint16_t g = pixels[x].green();
                    const uint16_t b = pixels[x].blue();
                    uint8_t* out = dst + static_cast<size_t>(x) * pixel_stride;
                    std::memcpy(out, &r, sizeof(uint16_t));
                    std::memcpy(out + 2u, &g, sizeof(uint16_t));
                    std::memcpy(out + 4u, &b, sizeof(uint16_t));
                }
            }
        }
    } else {
        const QImage rgb = image.convertToFormat(QImage::Format_RGB888);
        if (rgb.isNull() || rgb.width() != width || rgb.height() != height) {
            set_error(error, QStringLiteral("Could not convert raster frame '%1' to packed 8-bit RGB.").arg(path));
            return false;
        }
        const size_t row_bytes = static_cast<size_t>(width) * 3u;
        for (int y = 0; y < height; ++y) {
            std::memcpy(packed->data() + static_cast<size_t>(y) * row_bytes,
                        rgb.constScanLine(y), row_bytes);
        }
    }
    *out_width = width;
    *out_height = height;
    *out_bits = bits;
    return true;
}

}  // namespace

void configure_raster_decode_limits() {
    QImageReader::setAllocationLimit(kMaxDecodedRasterImageMiB);
}

bool is_tiff_stack_path(const QString& path) {
    const QString ext = extension_lower(path);
    return ext == QStringLiteral("tif") || ext == QStringLiteral("tiff");
}

bool is_raster_stack_path(const QString& path) {
    const QString ext = extension_lower(path);
    return ext == QStringLiteral("png") || ext == QStringLiteral("jpg")
        || ext == QStringLiteral("jpeg") || ext == QStringLiteral("bmp")
        || ext == QStringLiteral("webp");
}

bool is_supported_stack_path(const QString& path) {
    return is_tiff_stack_path(path) || is_raster_stack_path(path);
}

bool is_supported_stack_extension(const std::filesystem::path& path) {
    const QString ext = QString::fromStdString(path.extension().u8string()).toLower();
    return ext == QStringLiteral(".tif") || ext == QStringLiteral(".tiff")
        || ext == QStringLiteral(".png") || ext == QStringLiteral(".jpg")
        || ext == QStringLiteral(".jpeg") || ext == QStringLiteral(".bmp")
        || ext == QStringLiteral(".webp");
}

bool load_session_stack_from_paths(
    of_session_t* session,
    const QStringList& includedPaths,
    QString* error,
    const QList<int>& includedPages) {
    const bool havePages = includedPages.size() == includedPaths.size();
    if (!session) {
        set_error(error, QStringLiteral("Native session unavailable."));
        return false;
    }
    if (includedPaths.isEmpty()) {
        const of_status_t rc = of_session_set_stack_paths(session, nullptr, 0);
        if (rc != OF_STATUS_OK) {
            const char* msg = of_last_error_message();
            set_error(error, QString::fromUtf8(msg ? msg : "Could not clear stack"));
            return false;
        }
        return true;
    }

    bool all_tiff = true;
    for (const QString& path : includedPaths) {
        if (!is_tiff_stack_path(path)) {
            all_tiff = false;
            break;
        }
    }
    if (all_tiff) {
        std::vector<QByteArray> storage;
        storage.reserve(static_cast<size_t>(includedPaths.size()));
        for (const QString& path : includedPaths) storage.push_back(path.toUtf8());
        std::vector<const char*> pointers;
        pointers.reserve(storage.size());
        for (const QByteArray& bytes : storage) pointers.push_back(bytes.constData());
        std::vector<int32_t> pageValues;
        pageValues.reserve(static_cast<size_t>(includedPaths.size()));
        for (int i = 0; i < includedPaths.size(); ++i) {
            pageValues.push_back(havePages ? std::max(0, includedPages.at(i)) : 0);
        }
        const of_status_t rc = havePages
            ? of_session_set_stack_tiff_pages(
                session, pointers.data(), pageValues.data(), static_cast<int32_t>(pointers.size()))
            : of_session_set_stack_paths(
                session, pointers.data(), static_cast<int32_t>(pointers.size()));
        if (rc != OF_STATUS_OK) {
            const char* msg = of_last_error_message();
            set_error(error, QString::fromUtf8(msg ? msg : "Could not open TIFF stack"));
            return false;
        }
        return true;
    }

    if (includedPaths.size() > kMaxRasterFrames) {
        set_error(error, QStringLiteral("Raster stack exceeds the maximum of %1 frames.").arg(kMaxRasterFrames));
        return false;
    }
    for (const QString& path : includedPaths) {
        if (!is_supported_stack_path(path)) {
            set_error(error, QStringLiteral("Unsupported stack frame format '%1'. Supported formats are TIFF, PNG, JPEG, BMP, and WebP.").arg(path));
            return false;
        }
    }

    std::vector<std::vector<uint8_t>> buffers;
    buffers.reserve(static_cast<size_t>(includedPaths.size()));
    int width = 0;
    int height = 0;
    int bits = 0;
    uint64_t total_bytes = 0;
    for (int i = 0; i < includedPaths.size(); ++i) {
        const QString& path = includedPaths.at(i);
        std::vector<uint8_t> packed;
        int frame_w = 0, frame_h = 0, frame_bits = 0;
        QString decode_error;
        const int page = havePages ? std::max(0, includedPages.at(i)) : 0;
        if (!decode_raster_frame(path, page, &packed, &frame_w, &frame_h, &frame_bits, &decode_error)) {
            set_error(error, decode_error);
            return false;
        }
        if (i == 0) {
            width = frame_w;
            height = frame_h;
            bits = frame_bits;
        } else if (frame_w != width || frame_h != height || frame_bits != bits) {
            set_error(error, QStringLiteral("Raster frame '%1' (%2x%3, %4-bit) does not match first frame (%5x%6, %7-bit).")
                            .arg(path).arg(frame_w).arg(frame_h).arg(frame_bits)
                            .arg(width).arg(height).arg(bits));
            return false;
        }
        total_bytes += packed.size();
        if (total_bytes > kMaxRasterTotalBytes) {
            set_error(error, QStringLiteral("Raster stack exceeds the total decoded memory limit; %1").arg(frame_limit_text()));
            return false;
        }
        buffers.push_back(std::move(packed));
    }

    std::vector<const uint8_t*> frame_pointers;
    std::vector<uint64_t> frame_sizes;
    frame_pointers.reserve(buffers.size());
    frame_sizes.reserve(buffers.size());
    for (const auto& buffer : buffers) {
        frame_pointers.push_back(buffer.data());
        frame_sizes.push_back(static_cast<uint64_t>(buffer.size()));
    }
    std::vector<QByteArray> path_storage;
    path_storage.reserve(static_cast<size_t>(includedPaths.size()));
    for (const QString& path : includedPaths) path_storage.push_back(path.toUtf8());
    std::vector<const char*> path_pointers;
    path_pointers.reserve(path_storage.size());
    for (const QByteArray& bytes : path_storage) path_pointers.push_back(bytes.constData());

    const of_status_t rc = of_session_set_stack_rgb(
        session,
        static_cast<int32_t>(frame_pointers.size()),
        frame_pointers.data(),
        frame_sizes.data(),
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(height),
        static_cast<uint16_t>(bits),
        path_pointers.data());
    if (rc != OF_STATUS_OK) {
        const char* msg = of_last_error_message();
        set_error(error, QString::fromUtf8(msg ? msg : "Could not install decoded raster stack"));
        return false;
    }
    return true;
}

bool run_raster_smoke_or_exit(
    QWidget* parent,
    const QString& basePath,
    const std::function<bool(const QStringList&, const QList<int>&)>& openRasterPaths,
    const std::function<bool()>& renderStack,
    const std::function<bool(const QString&)>& exportFn) {
    auto fail = [](const QString& message) {
        std::fprintf(stderr, "smoke: raster failed: %s\n", qPrintable(message));
        QCoreApplication::exit(2);
        return false;
    };
    auto readBytes = [](const QString& path) {
        QFile file(path);
        if (!file.open(QIODevice::ReadOnly)) return QByteArray();
        return file.readAll();
    };

    QStringList rasterPaths;
    for (int i = 0; i < 3; ++i) {
        QImage frame(48, 36, QImage::Format_RGB888);
        if (frame.isNull()) return fail(QStringLiteral("could not allocate raster fixture"));
        for (int y = 0; y < frame.height(); ++y) {
            uchar* row = frame.scanLine(y);
            for (int x = 0; x < frame.width(); ++x) {
                const int band = (x + i * 9) % 48;
                row[x * 3] = static_cast<uchar>((40 + band * 4 + i * 17) % 256);
                row[x * 3 + 1] = static_cast<uchar>((70 + y * 4 + band * 2 + i * 11) % 256);
                row[x * 3 + 2] = static_cast<uchar>((90 + x * 3 + y * 5 + i * 23) % 256);
            }
        }
        const bool isJpeg = (i == 1);
        const QString path = basePath + QStringLiteral(".raster-%1.%2")
            .arg(i).arg(isJpeg ? QStringLiteral("jpg") : QStringLiteral("png"));
        if (!frame.save(path, isJpeg ? "JPG" : "PNG", 95)) {
            return fail(QStringLiteral("could not write raster fixture '%1'").arg(path));
        }
        rasterPaths.append(path);
    }

    const QString basePng = basePath + QStringLiteral(".raster-full.png");
    const QString excludedPng = basePath + QStringLiteral(".raster-excluded.png");
    const QString restoredPng = basePath + QStringLiteral(".raster-restored.png");
    const QString batchPng = basePath + QStringLiteral(".raster-batch.png");
    auto cleanup = [&]() {
        for (const QString& path : rasterPaths) QFile::remove(path);
        for (const QString& path : {basePng, excludedPng, restoredPng, batchPng}) QFile::remove(path);
    };

    if (!openRasterPaths(rasterPaths, QList<int>())) {
        return fail(QStringLiteral("opening mixed PNG/JPEG raster stack failed"));
    }
    if (!renderStack() || !exportFn(basePng)) {
        return fail(QStringLiteral("rendering raster stack failed"));
    }
    const QByteArray fullBytes = readBytes(basePng);
    const QImage fullImage = QImageReader(basePng).read();
    if (fullBytes.isEmpty() || fullImage.isNull() || fullImage.size() != QSize(48, 36)) {
        return fail(QStringLiteral("raster baseline output was missing or wrong size"));
    }

    if (!openRasterPaths(rasterPaths, QList<int>() << 1)) {
        return fail(QStringLiteral("opening raster stack with excluded JPEG failed"));
    }
    if (!renderStack() || !exportFn(excludedPng)) {
        return fail(QStringLiteral("rendering excluded raster stack failed"));
    }
    const QByteArray excludedBytes = readBytes(excludedPng);
    const QImage excludedImage = QImageReader(excludedPng).read();
    if (excludedBytes.isEmpty() || excludedBytes == fullBytes || excludedImage.isNull()
            || excludedImage.size() != fullImage.size()) {
        return fail(QStringLiteral("raster frame exclusion did not change output"));
    }
    if (!openRasterPaths(rasterPaths, QList<int>())) {
        return fail(QStringLiteral("restoring raster stack inclusion failed"));
    }
    if (!renderStack() || !exportFn(restoredPng)) {
        return fail(QStringLiteral("rendering restored raster stack failed"));
    }
    if (readBytes(restoredPng) != fullBytes) {
        return fail(QStringLiteral("restoring raster inclusion did not restore baseline bytes"));
    }

    of_fuse_options_t fuse{};
    if (of_fuse_options_init_defaults(&fuse) != OF_STATUS_OK) {
        return fail(QStringLiteral("raster batch fuse defaults failed"));
    }
    BatchJob job = batch_job_snapshot(
        rasterPaths, 1, 90, false, 0, 0, 0, 0, fuse, of_tone_settings_t{},
        default_annotation_settings(), default_scalebar_settings(),
        default_brush_settings(), QList<int>());
    job.outputPath = batchPng;
    int batchState = -1;
    QString batchMessage;
    BatchWorker worker(QList<BatchJob>() << job);
    QObject::connect(&worker, &BatchWorker::jobFinished, parent,
                     [&batchState, &batchMessage](int, int state, const QString& message, double) {
                         batchState = state;
                         batchMessage = message;
                     });
    worker.start();
    QElapsedTimer timer;
    timer.start();
    while (worker.isRunning() && timer.elapsed() < 30000) QCoreApplication::processEvents();
    worker.wait(1000);
    if (worker.isRunning()) {
        worker.requestCancel();
        worker.wait(30000);
    }
    QCoreApplication::processEvents();
    if (batchState != static_cast<int>(BatchJobState::Completed)
            || !QFileInfo::exists(batchPng)) {
        return fail(QStringLiteral("raster batch job failed: ") + batchMessage);
    }
    const QImage batchImage = QImageReader(batchPng).read();
    if (batchImage.isNull() || batchImage.size() != fullImage.size()) {
        return fail(QStringLiteral("raster batch job produced invalid output"));
    }
    cleanup();
    return true;
}

}  // namespace openfocus::native_gui
