#include "native_gui_annotation.hpp"

#include "native_gui_annotation_macros.hpp"
#include "native_gui_exclude.hpp"

#include <QDate>
#include <QFile>
#include <QHash>
#include <QRegularExpression>
#include <QTime>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace openfocus::native_gui {
namespace {

constexpr int kMaxAnnotationText = 80;
constexpr qsizetype kMaxTiffMetadataBytes = 1 << 20;
constexpr quint64 kMaxTiffTagCount = 65536;
constexpr quint64 kMaxTiffIfdEntries = 4096;

struct TiffTagData {
    quint16 type = 0;
    quint64 count = 0;
    QByteArray inlineBytes;
};

quint16 tiffU16(const QByteArray& data, qsizetype offset, bool be) {
    const auto* p = reinterpret_cast<const uint8_t*>(data.constData() + offset);
    return be ? static_cast<quint16>((static_cast<quint16>(p[0]) << 8) | p[1])
              : static_cast<quint16>((static_cast<quint16>(p[1]) << 8) | p[0]);
}

quint32 tiffU32(const QByteArray& data, qsizetype offset, bool be) {
    const auto* p = reinterpret_cast<const uint8_t*>(data.constData() + offset);
    if (be) return (static_cast<quint32>(p[0]) << 24) | (static_cast<quint32>(p[1]) << 16)
        | (static_cast<quint32>(p[2]) << 8) | p[3];
    return (static_cast<quint32>(p[3]) << 24) | (static_cast<quint32>(p[2]) << 16)
        | (static_cast<quint32>(p[1]) << 8) | p[0];
}

quint64 tiffU64(const QByteArray& data, qsizetype offset, bool be) {
    if (be) return (static_cast<quint64>(tiffU32(data, offset, true)) << 32)
        | static_cast<quint64>(tiffU32(data, offset + 4, true));
    return (static_cast<quint64>(tiffU32(data, offset + 4, false)) << 32)
        | static_cast<quint64>(tiffU32(data, offset, false));
}

int tiffTypeSize(quint16 type) {
    switch (type) {
        case 1: case 2: case 6: case 7: return 1;
        case 3: case 8: return 2;
        case 4: case 9: case 11: return 4;
        case 5: case 10: case 12: case 16: case 17: case 18: return 8;
        default: return 0;
    }
}

bool tiffReadAt(QFile& file, qint64 offset, qint64 length, QByteArray* out, qint64 fileSize) {
    if (!out || offset < 0 || length < 0 || length > kMaxTiffMetadataBytes
            || offset > fileSize || length > fileSize - offset) {
        return false;
    }
    out->resize(static_cast<qsizetype>(length));
    if (length == 0) return true;
    if (!file.seek(offset)) return false;
    qint64 got = 0;
    while (got < length) {
        const qint64 read = file.read(out->data() + got, length - got);
        if (read <= 0) return false;
        got += read;
    }
    return true;
}

bool tiffParseIfd(QFile& file, qint64 ifdOffset, bool be, bool big, qint64 fileSize,
                  QHash<quint16, TiffTagData>* tags) {
    if (!tags || ifdOffset < 0 || ifdOffset >= fileSize) return false;
    const qint64 countBytes = big ? 8 : 2;
    const qint64 entryBytes = big ? 20 : 12;
    QByteArray countData;
    if (!tiffReadAt(file, ifdOffset, countBytes, &countData, fileSize)) return false;
    const quint64 entries = big ? tiffU64(countData, 0, be) : tiffU16(countData, 0, be);
    if (entries == 0 || entries > kMaxTiffIfdEntries) return false;
    const qint64 tableBytes = static_cast<qint64>(entries) * entryBytes;
    const qint64 tableOffset = ifdOffset + countBytes;
    if (tableBytes > kMaxTiffMetadataBytes) return false;
    QByteArray table;
    if (!tiffReadAt(file, tableOffset, tableBytes, &table, fileSize)) return false;
    for (quint64 i = 0; i < entries; ++i) {
        const qsizetype off = static_cast<qsizetype>(i * entryBytes);
        const quint16 id = tiffU16(table, off, be);
        if (tags->contains(id)) continue;
        TiffTagData tag;
        tag.type = tiffU16(table, off + 2, be);
        tag.inlineBytes = QByteArray(8, '\0');
        if (big) {
            tag.count = tiffU64(table, off + 4, be);
            std::memcpy(tag.inlineBytes.data(), table.constData() + off + 12, 8);
        } else {
            tag.count = tiffU32(table, off + 4, be);
            std::memcpy(tag.inlineBytes.data(), table.constData() + off + 8, 4);
        }
        tags->insert(id, tag);
    }
    return true;
}

bool tiffTagBytes(QFile& file, const QHash<quint16, TiffTagData>& tags, quint16 id,
                  bool be, bool big, qint64 fileSize, QByteArray* out) {
    const auto it = tags.find(id);
    if (it == tags.end()) return false;
    const TiffTagData& tag = it.value();
    const int elemSize = tiffTypeSize(tag.type);
    if (elemSize <= 0 || tag.count == 0 || tag.count > kMaxTiffTagCount) return false;
    const quint64 total = tag.count * static_cast<quint64>(elemSize);
    if (total > static_cast<quint64>(kMaxTiffMetadataBytes)) return false;
    const qint64 inlineLimit = big ? 8 : 4;
    if (static_cast<qint64>(total) <= inlineLimit) {
        *out = tag.inlineBytes.left(static_cast<qsizetype>(total));
        return true;
    }
    const quint64 offset = big ? tiffU64(tag.inlineBytes, 0, be) : tiffU32(tag.inlineBytes, 0, be);
    if (offset > static_cast<quint64>(fileSize) || total > static_cast<quint64>(fileSize) - offset) {
        return false;
    }
    return tiffReadAt(file, static_cast<qint64>(offset), static_cast<qint64>(total), out, fileSize);
}

bool tiffAscii(QFile& file, const QHash<quint16, TiffTagData>& tags, quint16 id,
               bool be, bool big, qint64 fileSize, QString* out) {
    QByteArray bytes;
    if (!tiffTagBytes(file, tags, id, be, big, fileSize, &bytes)) return false;
    QString text = QString::fromUtf8(bytes);
    text.remove(QChar(0)).remove(QChar::Null);
    text = text.trimmed();
    if (text.isEmpty()) return false;
    *out = text;
    return true;
}

bool tiffTagDouble(QFile& file, const QHash<quint16, TiffTagData>& tags, quint16 id,
                   bool be, bool big, qint64 fileSize, double* out) {
    QByteArray bytes;
    if (!tiffTagBytes(file, tags, id, be, big, fileSize, &bytes)) return false;
    const auto it = tags.constFind(id);
    const quint16 type = it.value().type;
    double value = 0.0;
    switch (type) {
        case 1: value = static_cast<uint8_t>(bytes.at(0)); break;
        case 3: value = tiffU16(bytes, 0, be); break;
        case 4: value = tiffU32(bytes, 0, be); break;
        case 5: {
            const quint32 num = tiffU32(bytes, 0, be), den = tiffU32(bytes, 4, be);
            if (den == 0) return false;
            value = static_cast<double>(num) / static_cast<double>(den);
            break;
        }
        case 6: value = static_cast<double>(static_cast<int8_t>(bytes.at(0))); break;
        case 8: value = static_cast<double>(static_cast<int16_t>(tiffU16(bytes, 0, be))); break;
        case 9: value = static_cast<double>(static_cast<int32_t>(tiffU32(bytes, 0, be))); break;
        case 10: {
            const int32_t num = static_cast<int32_t>(tiffU32(bytes, 0, be));
            const int32_t den = static_cast<int32_t>(tiffU32(bytes, 4, be));
            if (den == 0) return false;
            value = static_cast<double>(num) / static_cast<double>(den);
            break;
        }
        case 11: {
            const quint32 bits = tiffU32(bytes, 0, be);
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            value = static_cast<double>(f);
            break;
        }
        case 12: {
            const quint64 bits = tiffU64(bytes, 0, be);
            std::memcpy(&value, &bits, sizeof(value));
            break;
        }
        case 16: value = static_cast<double>(tiffU64(bytes, 0, be)); break;
        default: return false;
    }
    if (!std::isfinite(value)) return false;
    *out = value;
    return true;
}

bool tiffTagInteger(QFile& file, const QHash<quint16, TiffTagData>& tags, quint16 id,
                    bool be, bool big, qint64 fileSize, quint64* out) {
    const auto it = tags.find(id);
    if (it == tags.end()) return false;
    QByteArray bytes;
    if (!tiffTagBytes(file, tags, id, be, big, fileSize, &bytes)) return false;
    const quint16 type = it.value().type;
    if (type == 3) { *out = tiffU16(bytes, 0, be); return true; }
    if (type == 4) { *out = tiffU32(bytes, 0, be); return true; }
    if (type == 16 || type == 18) { *out = tiffU64(bytes, 0, be); return true; }
    return false;
}

bool tiffRationalPair(QFile& file, const QHash<quint16, TiffTagData>& tags, quint16 id,
                      bool be, bool big, qint64 fileSize, double* value,
                      long long* numOut, long long* denOut, bool* pairOut) {
    const auto it = tags.find(id);
    if (it == tags.end()) return false;
    QByteArray bytes;
    if (!tiffTagBytes(file, tags, id, be, big, fileSize, &bytes)) return false;
    const quint16 type = it.value().type;
    if (type == 5) {
        const quint32 num = tiffU32(bytes, 0, be), den = tiffU32(bytes, 4, be);
        if (den == 0) return false;
        *value = static_cast<double>(num) / static_cast<double>(den);
        *numOut = num;
        *denOut = den;
        *pairOut = true;
        return std::isfinite(*value) && *value > 0.0;
    }
    if (type == 10) {
        const int32_t num = static_cast<int32_t>(tiffU32(bytes, 0, be));
        const int32_t den = static_cast<int32_t>(tiffU32(bytes, 4, be));
        if (den == 0 || num <= 0) return false;
        *value = static_cast<double>(num) / static_cast<double>(den);
        *numOut = num;
        *denOut = den;
        *pairOut = true;
        return std::isfinite(*value) && *value > 0.0;
    }
    if (!tiffTagDouble(file, tags, id, be, big, fileSize, value)) return false;
    *pairOut = false;
    return *value > 0.0;
}

QString macroCleanText(QString text) {
    text.remove(QChar(0)).remove(QChar::Null);
    return text.trimmed();
}

QString macroFormatG(double value, int precision) {
    return QString::number(value, 'g', precision);
}

QString macroFormatDate(QString text) {
    text = macroCleanText(text);
    if (text.isEmpty()) return {};
    static const QRegularExpression re(QStringLiteral("^(\\d{4}):(\\d{2}):(\\d{2})(.*)$"));
    const QRegularExpressionMatch match = re.match(text);
    return match.hasMatch() ? match.captured(1) + QStringLiteral("-") + match.captured(2)
        + QStringLiteral("-") + match.captured(3) + match.captured(4) : text;
}

QString macroFormatClock(int hour, int minute, int second, const QString& subRaw) {
    const QString time = QStringLiteral("%1:%2:%3")
        .arg(hour, 2, 10, QLatin1Char('0'))
        .arg(minute, 2, 10, QLatin1Char('0'))
        .arg(second, 2, 10, QLatin1Char('0'));
    QString digits;
    for (const QChar ch : subRaw) {
        if (ch >= QLatin1Char('0') && ch <= QLatin1Char('9')) digits += ch;
    }
    if (digits.isEmpty()) return time;
    return time + QStringLiteral(".") + (digits + QStringLiteral("000")).left(3);
}

bool macroSplitDateTime(const QString& dateText, const QString& subRaw,
                        QString* timeOut, QString* timeMsOut, QString* datetimeOut) {
    static const QRegularExpression re(QStringLiteral(
        "^(\\d{4})[-:](\\d{2})[-:](\\d{2})(?:[T ](\\d{2}):(\\d{2}):(\\d{2})(?:\\.(\\d{1,6}))?)?$"));
    const QRegularExpressionMatch match = re.match(macroCleanText(dateText));
    if (!match.hasMatch()) return false;
    const int y = match.captured(1).toInt(), mo = match.captured(2).toInt(), d = match.captured(3).toInt();
    const QDate date(y, mo, d);
    if (!date.isValid() || y < 1900 || y > 2199) return false;
    if (!match.hasCaptured(4)) return false;
    const int h = match.captured(4).toInt(), mi = match.captured(5).toInt(), s = match.captured(6).toInt();
    const QTime time(h, mi, s);
    if (!time.isValid()) return false;
    if (timeOut) *timeOut = QStringLiteral("%1:%2:%3")
        .arg(h, 2, 10, QLatin1Char('0')).arg(mi, 2, 10, QLatin1Char('0')).arg(s, 2, 10, QLatin1Char('0'));
    if (timeMsOut) *timeMsOut = macroFormatClock(h, mi, s, macroCleanText(subRaw).isEmpty()
        ? match.captured(7) : subRaw);
    if (datetimeOut) *datetimeOut = date.toString(QStringLiteral("yyyy-MM-dd")) + QStringLiteral(" ")
        + (timeOut ? *timeOut : QStringLiteral("%1:%2:%3")
            .arg(h, 2, 10, QLatin1Char('0')).arg(mi, 2, 10, QLatin1Char('0')).arg(s, 2, 10, QLatin1Char('0')));
    return true;
}

QString macroBasename(QString path) {
    path.replace(QLatin1Char('\\'), QLatin1Char('/'));
    const qsizetype slash = path.lastIndexOf(QLatin1Char('/'));
    return (slash >= 0 ? path.mid(slash + 1) : path).trimmed();
}

QString macroFormatShutter(double value, bool hasPair, long long pairNum, long long pairDen) {
    if (!std::isfinite(value) || value <= 0.0) return {};
    if (value >= 1.0) {
        return macroFormatG(std::round(value * 100.0) / 100.0, 6) + QStringLiteral("s");
    }
    const double inv = 1.0 / value;
    const double rounded = std::round(inv);
    if (rounded >= 2.0 && std::abs(inv - rounded) < 0.02 * inv) {
        return QStringLiteral("1/") + QString::number(static_cast<long long>(rounded)) + QStringLiteral("s");
    }
    long long num = 0, den = 1;
    auto gcd = [](long long a, long long b) {
        while (b != 0) { const long long t = a % b; a = b; b = t; }
        return a > 0 ? a : 1LL;
    };
    auto fromDouble = [&]() {
        double x = value;
        long long n0 = 0, d0 = 1, n1 = 1, d1 = 0;
        for (int i = 0; i < 32; ++i) {
            const double a = std::floor(x);
            const long long ai = static_cast<long long>(a);
            const long long n2 = ai * n1 + n0, d2 = ai * d1 + d0;
            if (d2 > 10000 || d2 <= 0) break;
            n0 = n1; d0 = d1; n1 = n2; d1 = d2;
            const double frac = x - a;
            if (frac < 1e-12) break;
            x = 1.0 / frac;
        }
        num = n1; den = d1;
    };
    if (hasPair && pairNum > 0 && pairDen > 0) {
        const long long g = gcd(pairNum, pairDen);
        num = pairNum / g; den = pairDen / g;
        if (den > 10000) fromDouble();
    } else {
        fromDouble();
    }
    if (num <= 0 || den <= 0) return {};
    return QStringLiteral("%1/%2s").arg(num).arg(den);
}

void macroExtractTiffMetadata(const QString& path, AnnotationMacroContext* out) {
    if (!out || path.isEmpty()) return;
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return;
    const qint64 fileSize = file.size();
    if (fileSize < 8) return;
    QByteArray header;
    if (!tiffReadAt(file, 0, 8, &header, fileSize)) return;
    bool be = false;
    if (header.at(0) == 'I' && header.at(1) == 'I') be = false;
    else if (header.at(0) == 'M' && header.at(1) == 'M') be = true;
    else return;
    const quint16 magic = tiffU16(header, 2, be);
    bool big = false;
    qint64 ifdOffset = 0;
    if (magic == 42) {
        ifdOffset = static_cast<qint64>(tiffU32(header, 4, be));
    } else if (magic == 43) {
        big = true;
        if (!tiffReadAt(file, 0, 16, &header, fileSize)) return;
        ifdOffset = static_cast<qint64>(tiffU64(header, 8, be));
    } else {
        return;
    }
    QHash<quint16, TiffTagData> ifd0;
    if (!tiffParseIfd(file, ifdOffset, be, big, fileSize, &ifd0)) return;
    QHash<quint16, TiffTagData> exif;
    quint64 exifOffset = 0;
    if (tiffTagInteger(file, ifd0, 0x8769u, be, big, fileSize, &exifOffset)
            && exifOffset > 0 && exifOffset < static_cast<quint64>(fileSize)) {
        tiffParseIfd(file, static_cast<qint64>(exifOffset), be, big, fileSize, &exif);
    }
    QString make, model;
    tiffAscii(file, ifd0, 271u, be, big, fileSize, &make);
    tiffAscii(file, ifd0, 272u, be, big, fileSize, &model);
    make = macroCleanText(make);
    model = macroCleanText(model);
    if (!make.isEmpty() && !model.isEmpty()) {
        out->camera = model.startsWith(make, Qt::CaseInsensitive) ? model : make + QStringLiteral(" ") + model;
    } else {
        out->camera = !model.isEmpty() ? model : make;
    }
    const struct { bool fromExif; quint16 dateTag; quint16 subTag; } dateCandidates[] = {
        {true, 36867u, 37521u}, {true, 36868u, 37522u}, {false, 306u, 37520u},
    };
    for (const auto& candidate : dateCandidates) {
        QString raw;
        const QHash<quint16, TiffTagData>& source = candidate.fromExif ? exif : ifd0;
        if (!tiffAscii(file, source, candidate.dateTag, be, big, fileSize, &raw)) continue;
        raw = macroFormatDate(raw);
        if (raw.isEmpty()) continue;
        out->date = raw;
        QString subRaw;
        tiffAscii(file, exif, candidate.subTag, be, big, fileSize, &subRaw);
        QString time, timeMs, datetime;
        if (macroSplitDateTime(raw, subRaw, &time, &timeMs, &datetime)) {
            out->time = time;
            out->timeMs = timeMs;
            out->datetime = datetime;
        }
        break;
    }
    QString lens;
    if (tiffAscii(file, exif, 42036u, be, big, fileSize, &lens)
            || tiffAscii(file, exif, 42035u, be, big, fileSize, &lens)) {
        out->lens = macroCleanText(lens);
    }
    bool hasFNumber = false;
    double fnumber = 0.0;
    if (tiffTagDouble(file, exif, 33437u, be, big, fileSize, &fnumber)) {
        hasFNumber = true;
    } else {
        double apertureValue = 0.0;
        if (tiffTagDouble(file, exif, 37378u, be, big, fileSize, &apertureValue)) {
            fnumber = std::pow(2.0, apertureValue / 2.0);
            hasFNumber = true;
        }
    }
    if (hasFNumber && fnumber > 0.0) {
        out->aperture = QStringLiteral("f/") + macroFormatG(std::round(fnumber * 100.0) / 100.0, 6);
    }
    double exposure = 0.0;
    long long exNum = 0, exDen = 0;
    bool exPair = false;
    if (tiffRationalPair(file, exif, 33434u, be, big, fileSize, &exposure, &exNum, &exDen, &exPair)) {
        out->shutter = macroFormatShutter(exposure, exPair, exNum, exDen);
    }
    const quint16 isoTags[] = {34855u, 34867u, 34866u};
    for (quint16 tag : isoTags) {
        double iso = 0.0;
        if (tiffTagDouble(file, exif, tag, be, big, fileSize, &iso)) {
            if (iso > 0.0) out->iso = QStringLiteral("ISO ") + QString::number(static_cast<long long>(std::llround(iso)));
            break;
        }
    }
    double focal = 0.0;
    if (tiffTagDouble(file, exif, 37386u, be, big, fileSize, &focal) && focal > 0.0) {
        out->focalLength = macroFormatG(std::round(focal * 10.0) / 10.0, 6) + QStringLiteral("mm");
    }
}

struct FilenameTimestamp {
    QString date, time, timeMs, datetime;
};

bool macroValidDateParts(const QString& ys, const QString& ms, const QString& ds, QDate* dateOut) {
    const int y = ys.toInt(), m = ms.toInt(), d = ds.toInt();
    if (y < 1900 || y > 2199 || m < 1 || m > 12 || d < 1 || d > 31) return false;
    const QDate date(y, m, d);
    if (!date.isValid()) return false;
    if (dateOut) *dateOut = date;
    return true;
}

bool macroValidTimeParts(const QString& hs, const QString& mins, const QString& ss) {
    const int h = hs.toInt(), m = mins.toInt(), s = ss.toInt();
    return h >= 0 && h <= 23 && m >= 0 && m <= 59 && s >= 0 && s <= 59;
}

FilenameTimestamp macroParseFilenameTimestamp(const QString& filenameOrPath) {
    FilenameTimestamp result;
    QString name = macroBasename(filenameOrPath);
    static const QRegularExpression extRe(QStringLiteral("\\.[A-Za-z][A-Za-z0-9]{0,5}$"));
    const QRegularExpressionMatch ext = extRe.match(name);
    if (ext.hasMatch()) name = name.left(name.size() - ext.capturedLength());
    if (name.isEmpty() || !std::any_of(name.cbegin(), name.cend(), [](QChar ch) { return ch.isDigit(); })) {
        return result;
    }
    struct Span { qsizetype start = 0; qsizetype end = 0; };
    auto overlaps = [](qsizetype start, qsizetype end, const QList<Span>& spans) {
        for (const Span& span : spans) {
            if (start < span.end && end > span.start) return true;
        }
        return false;
    };
    auto matchSub = [](const QRegularExpressionMatch& match) {
        if (match.hasCaptured(QStringLiteral("sub_dot"))) return match.captured(QStringLiteral("sub_dot"));
        if (match.hasCaptured(QStringLiteral("sub_us"))) return match.captured(QStringLiteral("sub_us"));
        return QString();
    };
    const QString sub = QStringLiteral("(?:\\.(?<sub_dot>\\d{1,6})|_(?<sub_us>\\d{3}|\\d{6}))?");
    static const QList<QRegularExpression> fullPatterns = {
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>[12]\\d{3})(?<M>\\d{2})(?<D>\\d{2})[Tt](?<h>\\d{2})(?<m>\\d{2})(?<s>\\d{2})") + sub + QStringLiteral("[Zz]?(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>[12]\\d{3})(?<dsep>[-_.])(?<M>\\d{2})(?P=dsep)(?<D>\\d{2})[Tt _-]+(?<h>\\d{2})(?<tsep>[-_.:])(?<m>\\d{2})(?P=tsep)(?<s>\\d{2})") + sub + QStringLiteral("[Zz]?(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>[12]\\d{3})(?<dsep>[-_.])(?<M>\\d{2})(?P=dsep)(?<D>\\d{2})[Tt _-](?<h>\\d{2})(?<m>\\d{2})(?<s>\\d{2})") + sub + QStringLiteral("[Zz]?(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>[12]\\d{3})(?<M>\\d{2})(?<D>\\d{2})[Tt _-](?<h>\\d{2})(?<tsep>[-_.:])(?<m>\\d{2})(?P=tsep)(?<s>\\d{2})") + sub + QStringLiteral("[Zz]?(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>[12]\\d{3})(?<M>\\d{2})(?<D>\\d{2})[_ -](?<h>\\d{2})(?<m>\\d{2})(?<s>\\d{2})") + sub + QStringLiteral("(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>[12]\\d{3})(?<M>\\d{2})(?<D>\\d{2})(?<h>\\d{2})(?<m>\\d{2})(?<s>\\d{2})") + sub + QStringLiteral("(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?:IMG|DSC|VID|PXL|MOV)(?<Y>[12]\\d{3})(?<M>\\d{2})(?<D>\\d{2})[_ -]?(?<h>\\d{2})(?<m>\\d{2})(?<s>\\d{2})") + sub + QStringLiteral("(?![0-9A-Za-z])")),
    };
    struct FullMatch {
        bool found = false;
        qsizetype start = 0;
        int hasSub = 1;
        qsizetype length = 0;
        int y = 0, mo = 0, d = 0, h = 0, mi = 0, s = 0;
        QString sub;
    } best;
    QList<Span> invalidSpans;
    for (const QRegularExpression& re : fullPatterns) {
        auto it = re.globalMatch(name);
        while (it.hasNext()) {
            const QRegularExpressionMatch match = it.next();
            if (!macroValidDateParts(match.captured("Y"), match.captured("M"), match.captured("D"), nullptr)
                    || !macroValidTimeParts(match.captured("h"), match.captured("m"), match.captured("s"))) {
                invalidSpans.append(Span{match.capturedStart(0), match.capturedEnd(0)});
                continue;
            }
            const QString subMatched = matchSub(match);
            const qsizetype start = match.capturedStart("Y");
            const int hasSub = subMatched.isEmpty() ? 1 : 0;
            const qsizetype length = match.capturedLength(0);
            if (!best.found || start < best.start
                    || (start == best.start && hasSub < best.hasSub)
                    || (start == best.start && hasSub == best.hasSub && length > best.length)) {
                best.found = true;
                best.start = start;
                best.hasSub = hasSub;
                best.length = length;
                best.y = match.captured("Y").toInt(); best.mo = match.captured("M").toInt();
                best.d = match.captured("D").toInt(); best.h = match.captured("h").toInt();
                best.mi = match.captured("m").toInt(); best.s = match.captured("s").toInt();
                best.sub = subMatched;
            }
        }
    }
    if (best.found) {
        result.date = QStringLiteral("%1-%2-%3")
            .arg(best.y, 4, 10, QLatin1Char('0')).arg(best.mo, 2, 10, QLatin1Char('0')).arg(best.d, 2, 10, QLatin1Char('0'));
        result.time = QStringLiteral("%1:%2:%3")
            .arg(best.h, 2, 10, QLatin1Char('0')).arg(best.mi, 2, 10, QLatin1Char('0')).arg(best.s, 2, 10, QLatin1Char('0'));
        result.timeMs = macroFormatClock(best.h, best.mi, best.s, best.sub);
        result.datetime = result.date + QStringLiteral(" ") + result.time;
        return result;
    }
    static const QList<QRegularExpression> datePatterns = {
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>19\\d\\d|2[01]\\d\\d)(?<dsep>[-_.])(?<M>\\d{2})(?P=dsep)(?<D>\\d{2})(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<Y>19\\d\\d|2[01]\\d\\d)(?<M>\\d{2})(?<D>\\d{2})(?![0-9A-Za-z])")),
    };
    struct DateMatch {
        bool found = false;
        qsizetype start = 0;
        qsizetype matchStart = 0;
        qsizetype matchEnd = 0;
        qsizetype length = 0;
        int y = 0, mo = 0, d = 0;
    } bestDate;
    for (const QRegularExpression& re : datePatterns) {
        auto it = re.globalMatch(name);
        while (it.hasNext()) {
            const QRegularExpressionMatch match = it.next();
            const qsizetype matchStart = match.capturedStart(0);
            const qsizetype matchEnd = match.capturedEnd(0);
            if (overlaps(matchStart, matchEnd, invalidSpans)) continue;
            if (!macroValidDateParts(match.captured("Y"), match.captured("M"), match.captured("D"), nullptr)) {
                invalidSpans.append(Span{matchStart, matchEnd});
                continue;
            }
            const qsizetype start = match.capturedStart("Y");
            const qsizetype length = match.capturedLength(0);
            if (!bestDate.found || start < bestDate.start
                    || (start == bestDate.start && length > bestDate.length)) {
                bestDate.found = true;
                bestDate.start = start;
                bestDate.matchStart = matchStart;
                bestDate.matchEnd = matchEnd;
                bestDate.length = length;
                bestDate.y = match.captured("Y").toInt(); bestDate.mo = match.captured("M").toInt();
                bestDate.d = match.captured("D").toInt();
            }
        }
    }
    if (bestDate.found) {
        result.date = QStringLiteral("%1-%2-%3")
            .arg(bestDate.y, 4, 10, QLatin1Char('0')).arg(bestDate.mo, 2, 10, QLatin1Char('0')).arg(bestDate.d, 2, 10, QLatin1Char('0'));
    }
    QList<Span> excluded = invalidSpans;
    if (bestDate.found) excluded.append(Span{bestDate.matchStart, bestDate.matchEnd});
    static const QList<QRegularExpression> timePatterns = {
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])[Tt](?<h>\\d{2})(?<m>\\d{2})(?<s>\\d{2})") + sub + QStringLiteral("[Zz]?(?![0-9A-Za-z])")),
        QRegularExpression(QStringLiteral("(?<![0-9A-Za-z])(?<h>\\d{2})(?<tsep>[-_.:])(?<m>\\d{2})(?P=tsep)(?<s>\\d{2})") + sub + QStringLiteral("[Zz]?(?![0-9A-Za-z])")),
    };
    struct TimeMatch {
        bool found = false;
        qsizetype start = 0;
        int hasSub = 1;
        qsizetype length = 0;
        int h = 0, mi = 0, s = 0;
        QString sub;
    } bestTime;
    for (const QRegularExpression& re : timePatterns) {
        auto it = re.globalMatch(name);
        while (it.hasNext()) {
            const QRegularExpressionMatch match = it.next();
            if (overlaps(match.capturedStart(0), match.capturedEnd(0), excluded)) continue;
            if (!macroValidTimeParts(match.captured("h"), match.captured("m"), match.captured("s"))) continue;
            const QString subMatched = matchSub(match);
            const qsizetype start = match.capturedStart("h");
            const int hasSub = subMatched.isEmpty() ? 1 : 0;
            const qsizetype length = match.capturedLength(0);
            if (!bestTime.found || start < bestTime.start
                    || (start == bestTime.start && hasSub < bestTime.hasSub)
                    || (start == bestTime.start && hasSub == bestTime.hasSub && length > bestTime.length)) {
                bestTime.found = true;
                bestTime.start = start;
                bestTime.hasSub = hasSub;
                bestTime.length = length;
                bestTime.h = match.captured("h").toInt(); bestTime.mi = match.captured("m").toInt();
                bestTime.s = match.captured("s").toInt();
                bestTime.sub = subMatched;
            }
        }
    }
    if (bestTime.found) {
        result.time = QStringLiteral("%1:%2:%3")
            .arg(bestTime.h, 2, 10, QLatin1Char('0')).arg(bestTime.mi, 2, 10, QLatin1Char('0')).arg(bestTime.s, 2, 10, QLatin1Char('0'));
        result.timeMs = macroFormatClock(bestTime.h, bestTime.mi, bestTime.s, bestTime.sub);
        if (!result.date.isEmpty()) result.datetime = result.date + QStringLiteral(" ") + result.time;
    }
    return result;
}

QString macroDateCompact(const QString& value) {
    if (value.size() < 10) return {};
    const QDate date = QDate::fromString(value.left(10), QStringLiteral("yyyy-MM-dd"));
    return date.isValid() ? date.toString(QStringLiteral("yyyyMMdd")) : QString();
}

QString macroTimeShort(const QString& value) {
    static const QRegularExpression re(QStringLiteral("^(\\d{2}):(\\d{2})(?::(\\d{2}))?"));
    const QRegularExpressionMatch match = re.match(macroCleanText(value));
    if (!match.hasMatch()) return {};
    const int h = match.captured(1).toInt(), m = match.captured(2).toInt();
    if (h > 23 || m > 59) return {};
    return QStringLiteral("%1:%2").arg(h, 2, 10, QLatin1Char('0')).arg(m, 2, 10, QLatin1Char('0'));
}

QString macroExpandTemplate(const QString& text, const QHash<QString, QString>& values) {
    QString out;
    out.reserve(text.size() + 32);
    qsizetype i = 0;
    while (i < text.size()) {
        if (text.at(i) == QLatin1Char('{')) {
            const qsizetype close = text.indexOf(QLatin1Char('}'), i + 1);
            if (close > i) {
                const QString name = text.mid(i + 1, close - i - 1);
                if (annotation_macro_token_exact(name)) {
                    const auto it = values.constFind(name);
                    if (it != values.constEnd()) out += it.value();
                    i = close + 1;
                    continue;
                }
            }
        }
        out += text.at(i);
        ++i;
    }
    return out;
}

}  // namespace

AnnotationMacroContext annotation_macro_context_for_files(
        const QStringList& includedPaths, int frames, int methodIndex) {
    AnnotationMacroContext context;
    const QString first = includedPaths.isEmpty() ? QString() : includedPaths.first();
    context.filename = first;
    context.frames = frames >= 0 ? frames : static_cast<int>(includedPaths.size());
    context.value = 1;
    context.method = methodIndex == 0 ? QStringLiteral("OpenFocus A")
        : (methodIndex == 2 ? QStringLiteral("OpenFocus C") : QStringLiteral("OpenFocus B"));
    if (!first.isEmpty()) {
        macroExtractTiffMetadata(first, &context);
        const FilenameTimestamp ts = macroParseFilenameTimestamp(first);
        context.filenameDate = ts.date;
        context.filenameTime = ts.time;
        context.filenameTimeMs = ts.timeMs;
        context.filenameDatetime = ts.datetime;
    }
    return context;
}

AnnotationMacroContext annotation_macro_context_for_stack(
        const QStringList& stackPaths, const QList<int>& excludedFrames, int methodIndex) {
    QStringList original;
    QString error;
    if (!resolve_stack_frames(stackPaths, &original, &error)) original = stackPaths;
    QStringList included;
    if (!included_paths_for_exclusions(original, excludedFrames, &included, &error)) {
        included = original;
    }
    return annotation_macro_context_for_files(included, static_cast<int>(included.size()), methodIndex);
}

QString annotation_expand_macro_text(const QString& text, const AnnotationMacroContext& context,
                                     bool preserveValueToken, bool extractTimeFromFilename) {
    QString rawDate = macroFormatDate(context.date);
    QString explicitTime = macroCleanText(context.time);
    QString rawTimeMs = macroCleanText(context.timeMs);
    QString rawDatetime = macroCleanText(context.datetime);
    if (extractTimeFromFilename) {
        const QString filenameDate = macroFormatDate(context.filenameDate);
        if (rawDate.isEmpty() && !filenameDate.isEmpty()) rawDate = filenameDate;
        const QString filenameTime = macroCleanText(context.filenameTime);
        if (!filenameTime.isEmpty()) explicitTime = filenameTime;
        const QString filenameTimeMs = macroCleanText(context.filenameTimeMs);
        if (!filenameTimeMs.isEmpty()) rawTimeMs = filenameTimeMs;
        const QString filenameDatetime = macroCleanText(context.filenameDatetime);
        if (!filenameDatetime.isEmpty()) rawDatetime = filenameDatetime;
    }
    QString splitTime, splitTimeMs, splitDatetime;
    macroSplitDateTime(rawDate, QString(), &splitTime, &splitTimeMs, &splitDatetime);
    const QString timeVal = !explicitTime.isEmpty() ? explicitTime : splitTime;
    QString timeMsVal = rawTimeMs;
    if (timeMsVal.isEmpty()) timeMsVal = !explicitTime.isEmpty() ? explicitTime : splitTimeMs;
    if (timeMsVal.isEmpty()) timeMsVal = splitTime;
    QString datetimeVal = rawDatetime;
    if (datetimeVal.isEmpty()) datetimeVal = splitDatetime;
    const QString dateVal = !rawDate.isEmpty() ? rawDate : datetimeVal;
    QHash<QString, QString> values;
    values.insert(QStringLiteral("value"),
                  preserveValueToken ? QStringLiteral("{value}") : QString::number(context.value));
    values.insert(QStringLiteral("filename"), macroBasename(context.filename));
    values.insert(QStringLiteral("date"), macroCleanText(dateVal));
    values.insert(QStringLiteral("date_compact"), macroDateCompact(dateVal));
    values.insert(QStringLiteral("time"), macroCleanText(timeVal));
    values.insert(QStringLiteral("time_short"), macroTimeShort(timeVal));
    values.insert(QStringLiteral("time_ms"), macroCleanText(timeMsVal));
    values.insert(QStringLiteral("datetime"), macroCleanText(datetimeVal));
    values.insert(QStringLiteral("camera"), macroCleanText(context.camera));
    values.insert(QStringLiteral("lens"), macroCleanText(context.lens));
    values.insert(QStringLiteral("aperture"), macroCleanText(context.aperture));
    values.insert(QStringLiteral("shutter"), macroCleanText(context.shutter));
    values.insert(QStringLiteral("iso"), macroCleanText(context.iso));
    values.insert(QStringLiteral("focal_length"), macroCleanText(context.focalLength));
    values.insert(QStringLiteral("method"), macroCleanText(context.method));
    values.insert(QStringLiteral("frames"), QString::number(context.frames));
    return macroExpandTemplate(text, values);
}

AnnotationSettings resolved_annotation_settings(
        const AnnotationSettings& settings, const AnnotationMacroContext& context) {
    if (!annotation_text_has_supported_macro(settings.text)) return settings;
    if (!annotation_macro_text_supported(settings.text, settings.mode)) return settings;
    const QString expanded = annotation_expand_macro_text(settings.text, context).trimmed();
    AnnotationSettings resolved = settings;
    if (expanded.isEmpty()) {
        resolved.text.clear();
        resolved.enabled = false;
        return resolved;
    }
    resolved.text = expanded.left(kMaxAnnotationText);
    return resolved;
}

}  // namespace openfocus::native_gui
