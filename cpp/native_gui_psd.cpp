#include "native_gui_psd.hpp"

#include "native_gui_annotation.hpp"

#include <QColor>
#include <QComboBox>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QSaveFile>
#include <QWidget>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace openfocus::native_gui {
namespace {

void append_u16(QByteArray& out, uint32_t value) {
    out.append(static_cast<char>((value >> 8) & 0xFFu));
    out.append(static_cast<char>(value & 0xFFu));
}

void append_u32(QByteArray& out, uint32_t value) {
    out.append(static_cast<char>((value >> 24) & 0xFFu));
    out.append(static_cast<char>((value >> 16) & 0xFFu));
    out.append(static_cast<char>((value >> 8) & 0xFFu));
    out.append(static_cast<char>(value & 0xFFu));
}

bool fail(QString* error, const QString& message) {
    if (error) *error = message;
    return false;
}

void append_packbits_row(const uint8_t* row, int width, QByteArray& packed) {
    int i = 0;
    while (i < width) {
        int run = 1;
        while (i + run < width && run < 128 && row[i + run] == row[i]) ++run;
        if (run >= 3) {
            packed.append(static_cast<char>(257 - run));
            packed.append(static_cast<char>(row[i]));
            i += run;
            continue;
        }
        const int start = i;
        int literal = 0;
        while (i < width && literal < 128) {
            int ahead = 1;
            while (i + ahead < width && ahead < 128 && row[i + ahead] == row[i]) ++ahead;
            if (ahead >= 3) break;
            const int take = std::min(ahead, 128 - literal);
            i += take;
            literal += take;
        }
        if (literal == 0) {
            packed.append(static_cast<char>(257 - run));
            packed.append(static_cast<char>(row[i]));
            i += run;
            continue;
        }
        packed.append(static_cast<char>(literal - 1));
        packed.append(reinterpret_cast<const char*>(row + start), literal);
    }
}

bool decode_packbits_row(const uint8_t* src, int srcLen, uint8_t* dst, int width) {
    int si = 0;
    int di = 0;
    while (si < srcLen && di < width) {
        const int header = static_cast<int8_t>(src[si++]);
        if (header >= 0) {
            const int count = header + 1;
            if (si + count > srcLen || di + count > width) return false;
            std::copy(src + si, src + si + count, dst + di);
            si += count;
            di += count;
        } else if (header != -128) {
            if (si >= srcLen || di >= width) return false;
            const int count = 1 - header;
            if (di + count > width) return false;
            std::fill(dst + di, dst + di + count, src[si++]);
            di += count;
        }
    }
    return di == width;
}

struct EncodedPlane {
    QByteArray counts;
    QByteArray data;
};

bool encode_planes(const QImage& rgb, std::vector<EncodedPlane>* planes, QString* error) {
    const int w = rgb.width();
    const int h = rgb.height();
    planes->assign(3, EncodedPlane{});
    for (int c = 0; c < 3; ++c) {
        EncodedPlane& plane = (*planes)[static_cast<size_t>(c)];
        std::vector<uint8_t> row(static_cast<size_t>(w));
        for (int y = 0; y < h; ++y) {
            const uint8_t* src = rgb.constScanLine(y);
            for (int x = 0; x < w; ++x) row[static_cast<size_t>(x)] = src[x * 3 + c];
            const int before = plane.data.size();
            append_packbits_row(row.data(), w, plane.data);
            const int encoded = plane.data.size() - before;
            if (encoded > 0xFFFF) {
                return fail(error, QStringLiteral("PSD RLE row exceeds the 16-bit row length limit."));
            }
            append_u16(plane.counts, static_cast<uint32_t>(encoded));
        }
    }
    return true;
}

bool read_u16(const QByteArray& b, int* pos, uint32_t* out) {
    if (*pos < 0 || *pos + 2 > b.size()) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(b.constData() + *pos);
    *out = (static_cast<uint32_t>(p[0]) << 8) | p[1];
    *pos += 2;
    return true;
}

bool read_u32(const QByteArray& b, int* pos, uint32_t* out) {
    if (*pos < 0 || *pos + 4 > b.size()) return false;
    const auto* p = reinterpret_cast<const uint8_t*>(b.constData() + *pos);
    *out = (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16)
        | (static_cast<uint32_t>(p[2]) << 8) | p[3];
    *pos += 4;
    return true;
}

bool skip(const QByteArray& b, int* pos, uint32_t length) {
    if (length > static_cast<uint32_t>(b.size() - *pos)) return false;
    *pos += static_cast<int>(length);
    return true;
}

}  // namespace

QByteArray encode_psd_rgb(const QImage& image, const QString& layerName, QString* error) {
    if (error) error->clear();
    if (image.isNull() || image.width() <= 0 || image.height() <= 0) {
        fail(error, QStringLiteral("PSD export requires a non-empty image."));
        return {};
    }
    const QImage::Format sourceFormat = image.format();
    if (sourceFormat == QImage::Format_Grayscale8 || sourceFormat == QImage::Format_Grayscale16
            || sourceFormat == QImage::Format_Alpha8 || sourceFormat == QImage::Format_Mono
            || sourceFormat == QImage::Format_MonoLSB
            || (sourceFormat == QImage::Format_Indexed8 && image.isGrayscale())) {
        fail(error, QStringLiteral("PSD export requires an RGB image, not grayscale."));
        return {};
    }
    if (image.width() > 30000 || image.height() > 30000) {
        fail(error, QStringLiteral("PSD v1 supports dimensions up to 30000 x 30000."));
        return {};
    }
    const QImage rgb = image.convertToFormat(QImage::Format_RGB888);
    if (rgb.isNull() || rgb.width() != image.width() || rgb.height() != image.height()) {
        fail(error, QStringLiteral("PSD export requires an 8-bit RGB image."));
        return {};
    }
    const uint32_t w = static_cast<uint32_t>(rgb.width());
    const uint32_t h = static_cast<uint32_t>(rgb.height());
    std::vector<EncodedPlane> planes;
    if (!encode_planes(rgb, &planes, error)) return {};
    std::vector<uint32_t> channelLengths;
    channelLengths.reserve(3);
    for (const EncodedPlane& plane : planes) {
        const uint64_t len = 2u + static_cast<uint64_t>(plane.counts.size()) + plane.data.size();
        if (len > 0xFFFFFFFFu) {
            fail(error, QStringLiteral("PSD channel data exceeds the 4 GiB PSD v1 limit."));
            return {};
        }
        channelLengths.push_back(static_cast<uint32_t>(len));
    }

    QByteArray name = layerName.trimmed().toLatin1();
    if (name.isEmpty()) name = QByteArrayLiteral("Merged");
    if (name.size() > 255) name.truncate(255);

    QByteArray extra;
    append_u32(extra, 0);  // layer mask data length
    append_u32(extra, 0);  // layer blending ranges length
    extra.append(static_cast<char>(name.size()));
    extra.append(name);
    while (extra.size() % 4 != 0) extra.append('\0');

    QByteArray layerInfo;
    append_u16(layerInfo, 1);  // one layer
    append_u32(layerInfo, 0); append_u32(layerInfo, 0);
    append_u32(layerInfo, h); append_u32(layerInfo, w);
    append_u16(layerInfo, 3);
    for (uint32_t c = 0; c < 3; ++c) {
        append_u16(layerInfo, c);
        append_u32(layerInfo, channelLengths[c]);
    }
    layerInfo.append("8BIM", 4);
    layerInfo.append("norm", 4);
    layerInfo.append(static_cast<char>(255));  // opacity
    layerInfo.append(static_cast<char>(0));    // clipping
    layerInfo.append(static_cast<char>(0));    // flags: visible
    layerInfo.append(static_cast<char>(0));    // filler
    append_u32(layerInfo, static_cast<uint32_t>(extra.size()));
    layerInfo.append(extra);
    for (uint32_t c = 0; c < 3; ++c) {
        append_u16(layerInfo, 1);  // PackBits RLE
        layerInfo.append(planes[c].counts);
        layerInfo.append(planes[c].data);
    }
    if (layerInfo.size() % 2 != 0) layerInfo.append('\0');

    QByteArray out;
    uint64_t reserve = 64u + static_cast<uint64_t>(layerInfo.size()) + 16u;
    for (const EncodedPlane& plane : planes) reserve += plane.counts.size() + plane.data.size();
    out.reserve(static_cast<int>(std::min<uint64_t>(reserve, 0x7FFFFFFFu)));

    out.append("8BPS", 4);
    append_u16(out, 1);  // PSD version
    out.append(6, '\0');
    append_u16(out, 3);  // RGB channels
    append_u32(out, h);
    append_u32(out, w);
    append_u16(out, 8);  // bits per channel
    append_u16(out, 3);  // RGB color mode
    append_u32(out, 0);  // color mode data length
    append_u32(out, 0);  // image resources length
    append_u32(out, static_cast<uint32_t>(layerInfo.size() + 4 + 4));
    append_u32(out, static_cast<uint32_t>(layerInfo.size()));
    out.append(layerInfo);
    append_u32(out, 0);  // global layer mask info length
    append_u16(out, 1);  // merged composite PackBits RLE
    for (const EncodedPlane& plane : planes) out.append(plane.counts);
    for (const EncodedPlane& plane : planes) out.append(plane.data);
    return out;
}

bool write_psd_rgb(const QImage& image, const QString& path, const QString& layerName,
                   QString* error) {
    if (error) error->clear();
    if (path.trimmed().isEmpty()) return fail(error, QStringLiteral("PSD output path is empty."));
    const QString absolute = QFileInfo(path).absoluteFilePath();
    if (!QDir().mkpath(QFileInfo(absolute).absolutePath())) {
        return fail(error, QStringLiteral("Could not create output directory."));
    }
    const QString name = layerName.isEmpty() ? QFileInfo(absolute).completeBaseName() : layerName;
    const QByteArray bytes = encode_psd_rgb(image, name, error);
    if (bytes.isEmpty()) return false;
    QSaveFile file(absolute);
    if (!file.open(QIODevice::WriteOnly)) return fail(error, file.errorString());
    if (file.write(bytes) != bytes.size()) {
        file.cancelWriting();
        return fail(error, file.errorString());
    }
    if (!file.commit()) return fail(error, file.errorString());
    return true;
}

bool decode_psd_merged_rgb(const QByteArray& bytes, QImage* image, QString* error) {
    if (error) error->clear();
    if (image) *image = QImage();
    int pos = 0;
    if (bytes.size() < 26 || bytes.left(4) != QByteArrayLiteral("8BPS")) {
        return fail(error, QStringLiteral("Not a PSD file (missing 8BPS signature)."));
    }
    pos = 4;
    uint32_t version = 0, channels = 0, h = 0, w = 0, depth = 0, mode = 0;
    if (!read_u16(bytes, &pos, &version) || version != 1
            || !skip(bytes, &pos, 6)
            || !read_u16(bytes, &pos, &channels) || !read_u32(bytes, &pos, &h)
            || !read_u32(bytes, &pos, &w) || !read_u16(bytes, &pos, &depth)
            || !read_u16(bytes, &pos, &mode)) {
        return fail(error, QStringLiteral("Truncated PSD header."));
    }
    if (channels != 3 || depth != 8 || mode != 3) {
        return fail(error, QStringLiteral("PSD is not 8-bit RGB with 3 channels."));
    }
    if (w == 0 || h == 0 || w > 30000 || h > 30000) {
        return fail(error, QStringLiteral("PSD dimensions are invalid."));
    }
    const uint64_t rgbBytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * 3u;
    const uint64_t rgbStride = static_cast<uint64_t>(w) * 3u;
    if (rgbBytes > static_cast<uint64_t>(std::numeric_limits<int>::max())
            || rgbStride > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        return fail(error, QStringLiteral("PSD merged RGB image is too large to decode."));
    }
    uint32_t length = 0;
    if (!read_u32(bytes, &pos, &length) || !skip(bytes, &pos, length)
            || !read_u32(bytes, &pos, &length) || !skip(bytes, &pos, length)
            || !read_u32(bytes, &pos, &length) || !skip(bytes, &pos, length)) {
        return fail(error, QStringLiteral("Truncated PSD sections."));
    }
    uint32_t compression = 0;
    if (!read_u16(bytes, &pos, &compression) || compression != 1) {
        return fail(error, QStringLiteral("PSD merged composite is not PackBits RLE."));
    }
    const uint64_t countBytes = static_cast<uint64_t>(channels) * h * 2u;
    if (countBytes > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        return fail(error, QStringLiteral("PSD RLE row counts are too large."));
    }
    if (countBytes > static_cast<uint64_t>(bytes.size() - pos)) {
        return fail(error, QStringLiteral("Truncated PSD RLE row counts."));
    }
    const uint8_t* counts = reinterpret_cast<const uint8_t*>(bytes.constData() + pos);
    pos += static_cast<int>(countBytes);
    QByteArray rgb(static_cast<int>(rgbBytes), '\0');
    std::vector<uint8_t> row(static_cast<size_t>(w));
    for (uint32_t c = 0; c < channels; ++c) {
        for (uint32_t y = 0; y < h; ++y) {
            const size_t ci = (static_cast<size_t>(c) * h + y) * 2u;
            const int rowLen = (static_cast<int>(counts[ci]) << 8) | counts[ci + 1];
            if (rowLen > std::numeric_limits<int>::max() - pos
                    || rowLen > bytes.size() - pos) {
                return fail(error, QStringLiteral("Truncated PSD RLE row data."));
            }
            if (!decode_packbits_row(reinterpret_cast<const uint8_t*>(bytes.constData() + pos),
                                     rowLen, row.data(), static_cast<int>(w))) {
                return fail(error, QStringLiteral("Invalid PSD PackBits row."));
            }
            pos += rowLen;
            uint8_t* dst = reinterpret_cast<uint8_t*>(rgb.data())
                + (static_cast<uint64_t>(y) * w * 3u);
            for (uint32_t x = 0; x < w; ++x) dst[static_cast<size_t>(x) * 3u + c] = row[x];
        }
    }
    QImage decoded(reinterpret_cast<const uchar*>(rgb.constData()), static_cast<int>(w),
                   static_cast<int>(h), static_cast<int>(rgbStride), QImage::Format_RGB888);
    if (image) *image = decoded.copy();
    return true;
}

bool run_psd_smoke_or_exit(
        QWidget* parent,
        QComboBox* formatCombo,
        int psdFormatCode,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath) {
    QString error;
    const int oldFormat = formatCombo ? formatCombo->currentIndex() : -1;
    int psdIndex = -1;
    if (formatCombo) {
        for (int i = 0; i < formatCombo->count(); ++i) {
            if (formatCombo->itemText(i) == QStringLiteral("PSD")) {
                psdIndex = i;
                break;
            }
        }
    }
    if (!formatCombo || psdIndex < 0 || !formatCombo->itemData(psdIndex).isValid()
            || formatCombo->itemData(psdIndex).toInt() != psdFormatCode) {
        qCritical("PSD smoke failed: PSD format item is missing or has the wrong code.");
        return false;
    }
    formatCombo->setCurrentIndex(psdIndex);
    const bool selected = formatCombo->currentText() == QStringLiteral("PSD")
        && formatCombo->currentData().toInt() == psdFormatCode;
    formatCombo->setCurrentIndex(oldFormat);
    const bool roundtrip = formatCombo->currentIndex() == oldFormat;
    formatCombo->setCurrentIndex(psdIndex);
    if (!selected || !roundtrip) {
        qCritical("PSD smoke failed: format selection roundtrip.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }

    {
        QImage grayRgb(8, 8, QImage::Format_RGB888);
        grayRgb.fill(QColor(128, 128, 128));
        const QByteArray grayBytes = encode_psd_rgb(grayRgb, QStringLiteral("gray"), &error);
        QImage grayDecoded;
        if (grayBytes.isEmpty()
                || !decode_psd_merged_rgb(grayBytes, &grayDecoded, &error)
                || grayDecoded.size() != grayRgb.size()
                || grayDecoded.pixelColor(3, 3).red() != 128) {
            qCritical("PSD smoke failed: neutral RGB image was rejected or did not roundtrip: %s",
                      qPrintable(error));
            formatCombo->setCurrentIndex(oldFormat);
            return false;
        }
        QImage grayFormat(4, 4, QImage::Format_Grayscale8);
        if (!encode_psd_rgb(grayFormat, QStringLiteral("gray"), &error).isEmpty()) {
            qCritical("PSD smoke failed: grayscale-format input was accepted.");
            formatCombo->setCurrentIndex(oldFormat);
            return false;
        }
    }

    {
        QByteArray oversized;
        oversized.append("8BPS", 4);
        append_u16(oversized, 1);
        oversized.append(6, '\0');
        append_u16(oversized, 3);
        append_u32(oversized, 30000);
        append_u32(oversized, 30000);
        append_u16(oversized, 8);
        append_u16(oversized, 3);
        append_u32(oversized, 0);
        append_u32(oversized, 0);
        append_u32(oversized, 0);
        append_u16(oversized, 1);
        oversized.append(QByteArray(3 * 30000 * 2, '\0'));
        QImage oversizedDecoded;
        if (decode_psd_merged_rgb(oversized, &oversizedDecoded, &error)
                || !oversizedDecoded.isNull()) {
            qCritical("PSD smoke failed: 30000x30000 merged RGB decode was not rejected.");
            formatCombo->setCurrentIndex(oldFormat);
            return false;
        }
    }

    auto readHeaderOk = [](const QByteArray& bytes) {
        return bytes.size() >= 26 && bytes.left(4) == QByteArrayLiteral("8BPS")
            && static_cast<uint8_t>(bytes.at(4)) == 0 && static_cast<uint8_t>(bytes.at(5)) == 1
            && static_cast<uint8_t>(bytes.at(12)) == 0 && static_cast<uint8_t>(bytes.at(13)) == 3
            && static_cast<uint8_t>(bytes.at(22)) == 0 && static_cast<uint8_t>(bytes.at(23)) == 8
            && static_cast<uint8_t>(bytes.at(24)) == 0 && static_cast<uint8_t>(bytes.at(25)) == 3;
    };

    struct ArtifactCleanup {
        std::vector<QString> paths;
        ~ArtifactCleanup() {
            for (const QString& path : paths) QFile::remove(path);
        }
    } cleanup;
    const QString directPath = basePath + QStringLiteral(".psd");
    QFile::remove(directPath);
    cleanup.paths.push_back(directPath);
    if (!exportFn(directPath)) {
        qCritical("PSD smoke failed: output-controller PSD export failed.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    QFile psdFile(directPath);
    if (!psdFile.open(QIODevice::ReadOnly)) {
        qCritical("PSD smoke failed: cannot open exported PSD.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    const QByteArray bytes = psdFile.readAll();
    psdFile.close();
    if (!readHeaderOk(bytes)) {
        qCritical("PSD smoke failed: header is not 8BPS v1 RGB 8-bit 3-channel.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    QImage decoded;
    if (!decode_psd_merged_rgb(bytes, &decoded, &error) || decoded.isNull()) {
        qCritical("PSD smoke failed: merged RLE decode: %s", qPrintable(error));
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    const QString pngPath = basePath + QStringLiteral("-reference.png");
    cleanup.paths.push_back(pngPath);
    if (!exportFn(pngPath)) {
        qCritical("PSD smoke failed: reference PNG export failed.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    const QImage reference = QImage(pngPath).convertToFormat(QImage::Format_RGB888);
    if (reference.isNull() || reference.size() != decoded.size()
            || reference.constBits() == nullptr) {
        qCritical("PSD smoke failed: reference pixels unavailable.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    const QImage decodedRgb = decoded.convertToFormat(QImage::Format_RGB888);
    bool pixelsMatch = true;
    for (int y = 0; y < reference.height() && pixelsMatch; ++y) {
        const QByteArray a = QByteArray::fromRawData(
            reinterpret_cast<const char*>(reference.constScanLine(y)), reference.width() * 3);
        const QByteArray b = QByteArray::fromRawData(
            reinterpret_cast<const char*>(decodedRgb.constScanLine(y)), decodedRgb.width() * 3);
        if (a != b) pixelsMatch = false;
    }
    if (!pixelsMatch) {
        qCritical("PSD smoke failed: merged composite pixels differ from output.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }

    // Format-code-only path (no suffix, active PSD selection) must produce PSD.
    const QString noSuffix = QDir(QFileInfo(basePath).absolutePath()).filePath(QStringLiteral("psd-format-smoke"));
    QFile::remove(noSuffix);
    cleanup.paths.push_back(noSuffix);
    if (!exportFn(noSuffix)) {
        qCritical("PSD smoke failed: format-selected export failed.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    QFile noSuffixFile(noSuffix);
    if (!noSuffixFile.open(QIODevice::ReadOnly)
            || !readHeaderOk(noSuffixFile.read(32))) {
        qCritical("PSD smoke failed: format-selected export is not PSD.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    noSuffixFile.close();

    // Active annotation overlay must compose into the PSD composite.
    const AnnotationSettings previous = annotation_snapshot(parent);
    AnnotationSettings overlay = default_annotation_settings();
    overlay.enabled = true;
    overlay.text = QStringLiteral("PSD Overlay");
    overlay.position = QStringLiteral("center");
    overlay.opacity = 1.0;
    overlay.sizePercent = 18.0;
    overlay.color = QStringLiteral("white");
    set_annotation_settings(parent, overlay);
    const QString overlayPath = basePath + QStringLiteral("-overlay.psd");
    QFile::remove(overlayPath);
    cleanup.paths.push_back(overlayPath);
    const bool overlayExported = exportFn(overlayPath);
    set_annotation_settings(parent, previous);
    if (!overlayExported) {
        qCritical("PSD smoke failed: overlay PSD export failed.");
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    QFile overlayFile(overlayPath);
    QImage overlayDecoded;
    if (!overlayFile.open(QIODevice::ReadOnly)
            || !decode_psd_merged_rgb(overlayFile.readAll(), &overlayDecoded, &error)
            || overlayDecoded.size() != decoded.size()) {
        qCritical("PSD smoke failed: overlay PSD decode failed: %s", qPrintable(error));
        formatCombo->setCurrentIndex(oldFormat);
        return false;
    }
    overlayFile.close();
    const QImage overlayRgb = overlayDecoded.convertToFormat(QImage::Format_RGB888);
    bool overlayChanged = false;
    for (int y = 0; y < overlayRgb.height() && !overlayChanged; ++y) {
        const QByteArray a = QByteArray::fromRawData(
            reinterpret_cast<const char*>(decodedRgb.constScanLine(y)), decodedRgb.width() * 3);
        const QByteArray b = QByteArray::fromRawData(
            reinterpret_cast<const char*>(overlayRgb.constScanLine(y)), overlayRgb.width() * 3);
        if (a != b) overlayChanged = true;
    }
    formatCombo->setCurrentIndex(oldFormat);
    if (!overlayChanged) {
        qCritical("PSD smoke failed: active overlay did not change PSD pixels.");
        return false;
    }
    qInfo("native-gui PSD smoke ok");
    return true;
}

}  // namespace openfocus::native_gui
