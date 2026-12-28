#include "native_gui_scalebar.hpp"

#include "native_gui_annotation.hpp"
#include "native_gui_batch.hpp"
#include "native_gui_canvas.hpp"
#include "native_gui_i18n.hpp"
#include "openfocus_c_api.h"

#include <QAction>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QCoreApplication>
#include <QDialog>
#include <QElapsedTimer>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileInfo>
#include <QFont>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QImageReader>
#include <QImageWriter>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QJsonValue>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPainter>
#include <QPair>
#include <QPainterPath>
#include <QPen>
#include <QPointer>
#include <QPushButton>
#include <QSettings>
#include <QSignalBlocker>
#include <QStringList>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace openfocus::native_gui {

namespace {

bool g_scalebar_smoke_failed = false;

constexpr double kBarFraction = 0.12;
constexpr int kMaxScaleBarUndo = 64;

bool valid_position(const QString& position) {
    static const QStringList positions = {
        QStringLiteral("bottom-right"), QStringLiteral("bottom-left"),
        QStringLiteral("top-right"), QStringLiteral("top-left"),
    };
    return positions.contains(position);
}

bool valid_color(const QString& color) {
    return color == QStringLiteral("auto") || color == QStringLiteral("white")
        || color == QStringLiteral("black");
}

bool parse_double_value(const QJsonValue& value, double* out) {
    if (!value.isDouble()) return false;
    const double number = value.toDouble();
    if (!std::isfinite(number)) return false;
    *out = number;
    return true;
}

ScaleBarSettings canonical_applied(const ScaleBarSettings& settings) {
    ScaleBarSettings out = normalized_scalebar_settings(settings);
    if (!(out.umPerPixel > 0.0) || !std::isfinite(out.umPerPixel)) {
        out.umPerPixel = out.umPerPixel > 0.0 && std::isfinite(out.umPerPixel) ? out.umPerPixel : 0.0;
        out.enabled = false;
    }
    return out;
}

QString format_number(double value) {
    return QString::number(value, 'g', 6);
}

double next_shorter_nice(double value) {
    if (value <= 0.0) return 0.0;
    const double base = std::pow(10.0, std::floor(std::log10(value)));
    for (double multiplier : {5.0, 2.0, 1.0}) {
        const double candidate = multiplier * base;
        if (candidate < value * 0.999) return candidate;
    }
    return std::pow(10.0, std::floor(std::log10(value)) - 1.0);
}

double nice_bar_um(double targetUm) {
    if (targetUm <= 0.0) return 1.0;
    const double base = std::pow(10.0, std::floor(std::log10(targetUm)));
    for (double multiplier : {1.0, 2.0, 5.0}) {
        const double candidate = multiplier * base;
        if (candidate >= targetUm * 0.75) return candidate;
    }
    return base * 10.0;
}

QString format_length(double um) {
    if (um >= 1000.0) return format_number(um / 1000.0) + QStringLiteral(" mm");
    if (um < 1.0) return format_number(um * 1000.0) + QStringLiteral(" nm");
    return format_number(um) + QStringLiteral(" µm");
}

struct ScaleBarLayout {
    bool ok = false;
    int width = 0;
    int height = 0;
    int fontPx = 0;
    int stroke = 1;
    int strokeW = 1;
    QString label;
    QRectF barInk;
    QRectF barEdge;
    QRectF sampleRect;
    QPainterPath textPath;
};

ScaleBarLayout compute_layout(int w, int h, const ScaleBarSettings& settings) {
    ScaleBarLayout out;
    if (w <= 0 || h <= 0 || !(settings.umPerPixel > 0.0)
            || !std::isfinite(settings.umPerPixel)) {
        return out;
    }
    const int thickness = std::min(std::max(2, static_cast<int>(std::nearbyint(h * 0.004))),
                                   std::max(1, h / 3));
    const int margin = std::min({std::max(10, static_cast<int>(std::nearbyint(std::min(h, w) * 0.02))),
                                 std::max(1, h / 4), std::max(1, w / 4)});
    const int availablePx = std::max(0, w - 2 * margin);
    const double targetUm = availablePx > 0
        ? std::min(w * settings.umPerPixel * kBarFraction, availablePx * settings.umPerPixel)
        : w * settings.umPerPixel * kBarFraction;
    double barUm = nice_bar_um(targetUm);
    int barPx = static_cast<int>(std::nearbyint(barUm / settings.umPerPixel));
    while (barPx > availablePx && barUm > 0.0) {
        barUm = next_shorter_nice(barUm);
        barPx = static_cast<int>(std::nearbyint(barUm / settings.umPerPixel));
    }
    if (barPx < 4 || barPx > availablePx) return out;

    const int captionRoom = h - 2 * margin - thickness;
    const int defaultFont = std::max(10, static_cast<int>(std::nearbyint(std::min(w, h) / 30.0)));
    int fontPx = 0;
    if (settings.fontSize > 0.0) {
        fontPx = std::max(6, std::min(static_cast<int>(std::nearbyint(settings.fontSize)),
                                       std::max(8, captionRoom / 2)));
    } else {
        fontPx = std::max(8, std::min(defaultFont, static_cast<int>(captionRoom / 2.6)));
    }
    const QString label = format_length(barUm);
    QFont font;
    font.setPixelSize(std::max(1, fontPx));
    font.setBold(settings.fontBold);
    font.setStyleStrategy(QFont::PreferAntialias);
    QPainterPath rawPath;
    rawPath.addText(0.0, 0.0, font, label);
    const QRectF bounds = rawPath.boundingRect();
    const int textW = std::max(1, static_cast<int>(std::nearbyint(bounds.width())));
    const int textH = std::max(1, static_cast<int>(std::nearbyint(bounds.height())));
    const int strokeW = std::max(1, fontPx / 14);
    const int gap = std::max(4, fontPx / 3) + strokeW;
    const int stroke = thickness <= 3 ? 1 : 2;
    if (textW + 2 * strokeW > w || textH + gap + thickness + 2 * strokeW > h) return out;

    const bool right = settings.position.endsWith(QStringLiteral("-right"));
    int barX1 = right ? (w - margin - barPx) : margin;
    int barX2 = barX1 + barPx;
    int textX = right ? (barX2 - textW) : barX1;
    int barY1 = 0;
    int barY2 = 0;
    int textY = 0;
    if (settings.position.startsWith(QStringLiteral("bottom"))) {
        barY2 = h - margin;
        barY1 = barY2 - thickness;
        textY = barY1 - gap - textH;
        if (textY < 0) {
            barY1 -= textY;
            barY2 = std::min(h - 1, barY2 - textY);
            textY = 0;
        }
    } else {
        barY1 = margin;
        barY2 = barY1 + thickness;
        textY = margin + thickness + gap;
    }
    const int lowX = stroke;
    const int highX = std::max(lowX, w - barPx - stroke);
    barX1 = std::clamp(barX1, lowX, highX);
    barX2 = barX1 + barPx;
    const int lower = std::min(textY - strokeW, barY1 - stroke);
    const int upper = std::max(textY + textH + strokeW, barY2 + stroke);
    if (upper - lower > h) return out;
    const int shift = std::max(0, -lower) - std::max(0, upper - h);
    textY += shift;
    barY1 += shift;
    barY2 += shift;
    const int txMax = std::max(strokeW, w - textW - strokeW);
    textX = std::clamp(textX, strokeW, txMax);

    out.ok = true;
    out.width = w;
    out.height = h;
    out.fontPx = fontPx;
    out.stroke = stroke;
    out.strokeW = strokeW;
    out.label = label;
    out.barInk = QRectF(barX1, barY1, barPx, thickness);
    out.barEdge = QRectF(barX1 - stroke, barY1 - stroke, barPx + 2 * stroke, thickness + 2 * stroke);
    out.textPath = rawPath.translated(textX - bounds.left(), textY - bounds.top());
    out.sampleRect = QRectF(barX1 - margin, barY1 - margin,
                            (barX2 + margin) - (barX1 - margin), (barY2 + margin) - (barY1 - margin));
    return out;
}

double sample_region_mean(const QImage* image, const QRectF& targetRect, const QRectF& localRect) {
    if (!image || image->isNull()) return 128.0;
    const int x1 = std::clamp(static_cast<int>(std::floor(targetRect.left() + localRect.left())),
                              0, image->width());
    const int y1 = std::clamp(static_cast<int>(std::floor(targetRect.top() + localRect.top())),
                              0, image->height());
    const int x2 = std::clamp(static_cast<int>(std::ceil(targetRect.left() + localRect.right())),
                              0, image->width());
    const int y2 = std::clamp(static_cast<int>(std::ceil(targetRect.top() + localRect.bottom())),
                              0, image->height());
    if (x2 <= x1 || y2 <= y1) return 128.0;
    double sum = 0.0;
    qint64 count = 0;
    for (int y = y1; y < y2; ++y) {
        for (int x = x1; x < x2; ++x) {
            const QRgb pixel = image->pixel(x, y);
            sum += qRed(pixel) + qGreen(pixel) + qBlue(pixel);
            count += 3;
        }
    }
    return count > 0 ? sum / static_cast<double>(count) : 128.0;
}

QJsonObject preference_to_json(const ScaleBarSettings& settings) {
    QJsonObject object;
    object.insert(QStringLiteral("enabled"), settings.enabled);
    object.insert(QStringLiteral("um_per_px"), settings.umPerPixel);
    object.insert(QStringLiteral("position"), settings.position);
    object.insert(QStringLiteral("color"), settings.color);
    object.insert(QStringLiteral("font_size"), settings.fontSize);
    object.insert(QStringLiteral("font_bold"), settings.fontBold);
    return object;
}

ScaleBarSettings preference_from_json(const QJsonObject& object, bool* valid) {
    if (valid) *valid = false;
    if (!object.contains(QStringLiteral("enabled")) && !object.contains(QStringLiteral("um_per_px"))
            && !object.contains(QStringLiteral("position"))) {
        return default_scalebar_settings();
    }
    if (object.contains(QStringLiteral("enabled")) && !object.value(QStringLiteral("enabled")).isBool()) {
        return default_scalebar_settings();
    }
    ScaleBarSettings out = default_scalebar_settings();
    out.enabled = object.value(QStringLiteral("enabled")).toBool(false);
    double umPerPixel = 0.0;
    if (object.contains(QStringLiteral("um_per_px"))) {
        if (!parse_double_value(object.value(QStringLiteral("um_per_px")), &umPerPixel)) {
            return default_scalebar_settings();
        }
    }
    out.umPerPixel = umPerPixel;
    out.position = object.value(QStringLiteral("position")).toString(out.position);
    out.color = object.value(QStringLiteral("color")).toString(out.color);
    double fontSize = 0.0;
    if (object.contains(QStringLiteral("font_size"))) {
        if (!parse_double_value(object.value(QStringLiteral("font_size")), &fontSize)) {
            return default_scalebar_settings();
        }
    }
    out.fontSize = fontSize;
    if (object.contains(QStringLiteral("font_bold")) && !object.value(QStringLiteral("font_bold")).isBool()) {
        return default_scalebar_settings();
    }
    out.fontBold = object.value(QStringLiteral("font_bold")).toBool(false);
    if (valid) *valid = true;
    return canonical_applied(out);
}

bool parse_project_scalebar(const QJsonObject& settings, ScaleBarSettings* out, bool* unsupported) {
    if (unsupported) *unsupported = false;
    bool enabled = false;
    if (settings.contains(QStringLiteral("scale_bar_enabled"))) {
        const QJsonValue value = settings.value(QStringLiteral("scale_bar_enabled"));
        if (!value.isBool()) return false;
        enabled = value.toBool();
    }
    double umPerPixel = 0.0;
    if (settings.contains(QStringLiteral("scale_um_per_px_manual"))) {
        if (!parse_double_value(settings.value(QStringLiteral("scale_um_per_px_manual")), &umPerPixel)) {
            return false;
        }
    }
    if (enabled && !(umPerPixel > 0.0)) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (enabled && settings.contains(QStringLiteral("scale_bar_calibration_mode"))) {
        const QJsonValue value = settings.value(QStringLiteral("scale_bar_calibration_mode"));
        if (!value.isString()) return false;
        if (value.toString() != QStringLiteral("manual")) {
            if (unsupported) *unsupported = true;
            return false;
        }
    }
    QString position = settings.value(QStringLiteral("scale_bar_position"))
        .toString(QStringLiteral("bottom-right"));
    QString color = settings.value(QStringLiteral("scale_bar_color")).toString(QStringLiteral("auto"));
    double fontSize = 0.0;
    if (settings.contains(QStringLiteral("scale_bar_font_size"))) {
        if (!parse_double_value(settings.value(QStringLiteral("scale_bar_font_size")), &fontSize)) {
            return false;
        }
    }
    bool fontBold = false;
    if (settings.contains(QStringLiteral("scale_bar_font_bold"))) {
        const QJsonValue value = settings.value(QStringLiteral("scale_bar_font_bold"));
        if (!value.isBool()) return false;
        fontBold = value.toBool();
    }
    if (enabled) {
        const QString target = settings.value(QStringLiteral("scale_bar_target"))
            .toString(QStringLiteral("output"));
        if (target != QStringLiteral("output")) {
            if (unsupported) *unsupported = true;
            return false;
        }
        if (settings.contains(QStringLiteral("scale_bar_font_family"))) {
            const QJsonValue value = settings.value(QStringLiteral("scale_bar_font_family"));
            if (!value.isString()) return false;
            if (!value.toString().isEmpty()) {
                if (unsupported) *unsupported = true;
                return false;
            }
        }
        if (settings.contains(QStringLiteral("scale_bar_text_align"))) {
            const QJsonValue value = settings.value(QStringLiteral("scale_bar_text_align"));
            if (!value.isString()) return false;
            if (value.toString() != QStringLiteral("auto")) {
                if (unsupported) *unsupported = true;
                return false;
            }
        }
        if (!valid_position(position)) {
            if (unsupported) *unsupported = true;
            return false;
        }
        if (!valid_color(color)) {
            if (unsupported) *unsupported = true;
            return false;
        }
        if (!(fontSize >= 0.0) || !std::isfinite(fontSize)) return false;
    }
    ScaleBarSettings parsed;
    parsed.enabled = enabled;
    parsed.umPerPixel = umPerPixel;
    parsed.position = valid_position(position) ? position : QStringLiteral("bottom-right");
    parsed.color = valid_color(color) ? color : QStringLiteral("auto");
    parsed.fontSize = fontSize >= 0.0 && std::isfinite(fontSize) ? fontSize : 0.0;
    parsed.fontBold = fontBold;
    *out = canonical_applied(parsed);
    return true;
}

void smoke_fail(const QString& message) {
    g_scalebar_smoke_failed = true;
    std::fprintf(stderr, "smoke: scalebar failed: %s\n", qPrintable(message));
    QCoreApplication::exit(2);
}

QByteArray read_file_bytes(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return file.readAll();
}

void append_le16(QByteArray& bytes, quint16 value) {
    bytes.append(static_cast<char>(value & 0xFFu));
    bytes.append(static_cast<char>((value >> 8) & 0xFFu));
}

void append_le32(QByteArray& bytes, quint32 value) {
    bytes.append(static_cast<char>(value & 0xFFu));
    bytes.append(static_cast<char>((value >> 8) & 0xFFu));
    bytes.append(static_cast<char>((value >> 16) & 0xFFu));
    bytes.append(static_cast<char>((value >> 24) & 0xFFu));
}

bool write_smoke_calibration_tiff(const QString& path) {
    const QByteArray desc = QByteArrayLiteral("ImageJ=1.54\nunit=mm\n");
    const quint32 descCount = static_cast<quint32>(desc.size() + 1);
    const quint32 entryCount = 13u;
    const quint32 dataStart = 8u + 2u + entryCount * 12u + 4u;
    const quint32 bitsOffset = dataStart;
    const quint32 descOffset = bitsOffset + 6u;
    const quint32 rationalOffset = descOffset + descCount;
    const quint32 pixelsOffset = rationalOffset + 8u;
    QByteArray bytes;
    bytes.append("II", 2);
    append_le16(bytes, 42);
    append_le32(bytes, 8);
    append_le16(bytes, static_cast<quint16>(entryCount));
    auto entry = [&](quint16 tag, quint16 type, quint32 count, quint32 value) {
        append_le16(bytes, tag); append_le16(bytes, type); append_le32(bytes, count);
        if (type == 3 && count == 1) { append_le16(bytes, static_cast<quint16>(value)); append_le16(bytes, 0); }
        else { append_le32(bytes, value); }
    };
    entry(256, 4, 1, 1); entry(257, 4, 1, 1); entry(258, 3, 3, bitsOffset);
    entry(259, 3, 1, 1); entry(262, 3, 1, 2); entry(270, 2, descCount, descOffset);
    entry(273, 4, 1, pixelsOffset); entry(277, 3, 1, 3); entry(278, 4, 1, 1);
    entry(279, 4, 1, 3); entry(282, 5, 1, rationalOffset); entry(284, 3, 1, 1);
    entry(296, 3, 1, 2);
    append_le32(bytes, 0);
    append_le16(bytes, 8); append_le16(bytes, 8); append_le16(bytes, 8);
    bytes.append(desc);
    bytes.append('\0');
    append_le32(bytes, 4);
    append_le32(bytes, 1);
    bytes.append("RGB", 3);
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly)) return false;
    return file.write(bytes) == bytes.size();
}

bool image_differs(const QImage& a, const QImage& b) {
    if (a.isNull() || b.isNull() || a.size() != b.size()) return false;
    const QImage left = a.convertToFormat(QImage::Format_ARGB32);
    const QImage right = b.convertToFormat(QImage::Format_ARGB32);
    if (left.isNull() || right.isNull() || left.size() != right.size()) return false;
    for (int y = 0; y < left.height(); ++y) {
        for (int x = 0; x < left.width(); ++x) {
            if (left.pixel(x, y) != right.pixel(x, y)) return true;
        }
    }
    return false;
}

}  // namespace

ScaleBarSettings default_scalebar_settings() { return ScaleBarSettings{}; }

ScaleBarSettings normalized_scalebar_settings(const ScaleBarSettings& settings) {
    ScaleBarSettings out = settings;
    if (!std::isfinite(out.umPerPixel) || out.umPerPixel < 0.0) out.umPerPixel = 0.0;
    if (!valid_position(out.position)) out.position = QStringLiteral("bottom-right");
    if (!valid_color(out.color)) out.color = QStringLiteral("auto");
    if (!std::isfinite(out.fontSize) || out.fontSize < 0.0) out.fontSize = 0.0;
    out.fontSize = std::min(out.fontSize, 1000.0);
    return out;
}

bool same_scalebar_settings(const ScaleBarSettings& a, const ScaleBarSettings& b) {
    return a.enabled == b.enabled && a.umPerPixel == b.umPerPixel && a.position == b.position
        && a.color == b.color && a.fontSize == b.fontSize && a.fontBold == b.fontBold;
}

bool scalebar_active(const ScaleBarSettings& settings) {
    return settings.enabled && std::isfinite(settings.umPerPixel) && settings.umPerPixel > 0.0
        && valid_position(settings.position) && valid_color(settings.color);
}

void paint_scalebar_overlay(
        QPainter& painter,
        const QRectF& targetRect,
        const ScaleBarSettings& settings,
        const QImage* sampleImage) {
    if (!scalebar_active(settings) || targetRect.width() <= 0.0 || targetRect.height() <= 0.0) return;
    const ScaleBarSettings cfg = normalized_scalebar_settings(settings);
    const int w = static_cast<int>(std::nearbyint(targetRect.width()));
    const int h = static_cast<int>(std::nearbyint(targetRect.height()));
    const ScaleBarLayout layout = compute_layout(w, h, cfg);
    if (!layout.ok) return;
    QString chosen = cfg.color;
    if (chosen == QStringLiteral("auto")) {
        const double mean = sample_region_mean(sampleImage, targetRect, layout.sampleRect);
        chosen = mean < 128.0 ? QStringLiteral("white") : QStringLiteral("black");
    }
    const bool whiteInk = chosen != QStringLiteral("black");
    const QColor ink = whiteInk ? QColor(255, 255, 255) : QColor(0, 0, 0);
    const QColor edge = whiteInk ? QColor(0, 0, 0) : QColor(255, 255, 255);
    painter.save();
    painter.setClipRect(targetRect);
    painter.translate(targetRect.left(), targetRect.top());
    painter.fillRect(layout.barEdge, edge);
    painter.fillRect(layout.barInk, ink);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(edge, std::max(1, layout.strokeW * 2), Qt::SolidLine, Qt::RoundCap,
                        Qt::RoundJoin));
    painter.drawPath(layout.textPath);
    painter.setPen(Qt::NoPen);
    painter.setBrush(ink);
    painter.drawPath(layout.textPath);
    painter.restore();
}

QImage apply_scalebar_overlay(QImage image, const ScaleBarSettings& settings) {
    if (image.isNull() || !scalebar_active(settings)) return image;
    if (image.format() != QImage::Format_ARGB32) {
        image = image.convertToFormat(QImage::Format_ARGB32);
    }
    image.detach();
    QPainter painter(&image);
    paint_scalebar_overlay(painter, QRectF(image.rect()), settings, &image);
    painter.end();
    return image;
}

class ScaleBarDialog final : public QDialog {
public:
    using PreviewCallback = std::function<void(const ScaleBarSettings&)>;
    using ApplyCallback = std::function<void(const ScaleBarSettings&)>;

    explicit ScaleBarDialog(QWidget* parent, std::function<QString()> firstFramePath = {})
        : QDialog(parent), m_firstFramePath(std::move(firstFramePath)) {
        setWindowTitle(QStringLiteral("Scale Bar"));
        setModal(false);
        setMinimumWidth(460);
        auto* layout = new QVBoxLayout(this);
        auto* form = new QFormLayout();
        m_enabled = new QCheckBox(QStringLiteral("Enable scale bar"), this);
        m_enabled->setObjectName(QStringLiteral("scalebarEnabled"));
        layout->addWidget(m_enabled);
        m_calibration = new QDoubleSpinBox(this);
        m_calibration->setRange(0.0, 100000.0);
        m_calibration->setDecimals(6);
        m_calibration->setSingleStep(0.01);
        m_calibration->setSuffix(QStringLiteral(" µm/px"));
        m_calibration->setKeyboardTracking(false);
        m_calibration->setObjectName(QStringLiteral("scalebarCalibration"));
        m_calibration->setToolTip(QStringLiteral(
            "Manual calibration in micrometres per pixel; a positive value is required to draw the bar."));
        auto* calibrationRow = new QHBoxLayout();
        calibrationRow->setContentsMargins(0, 0, 0, 0);
        calibrationRow->addWidget(m_calibration, 1);
        m_metadata = new QPushButton(QStringLiteral("From metadata"), this);
        m_metadata->setObjectName(QStringLiteral("scalebarFromMetadata"));
        m_metadata->setToolTip(QStringLiteral(
            "Read calibration from the first stack frame's TIFF metadata."));
        calibrationRow->addWidget(m_metadata);
        form->addRow(QStringLiteral("Calibration (µm/px)"), calibrationRow);
        m_position = new QComboBox(this);
        m_position->setObjectName(QStringLiteral("scalebarPosition"));
        const struct {
            const char* key;
            const char* label;
        } positions[] = {
            {"bottom-right", "Bottom Right"},
            {"bottom-left", "Bottom Left"},
            {"top-right", "Top Right"},
            {"top-left", "Top Left"},
        };
        for (const auto& item : positions) {
            m_position->addItem(QString::fromUtf8(item.label), QString::fromLatin1(item.key));
        }
        form->addRow(QStringLiteral("Position"), m_position);
        m_color = new QComboBox(this);
        m_color->setObjectName(QStringLiteral("scalebarColor"));
        m_color->addItem(QStringLiteral("Auto"), QStringLiteral("auto"));
        m_color->addItem(QStringLiteral("White"), QStringLiteral("white"));
        m_color->addItem(QStringLiteral("Black"), QStringLiteral("black"));
        form->addRow(QStringLiteral("Color"), m_color);
        m_fontSize = new QDoubleSpinBox(this);
        m_fontSize->setRange(0.0, 500.0);
        m_fontSize->setDecimals(0);
        m_fontSize->setSingleStep(1.0);
        m_fontSize->setSuffix(QStringLiteral(" px"));
        m_fontSize->setKeyboardTracking(false);
        m_fontSize->setObjectName(QStringLiteral("scalebarFontSize"));
        m_fontSize->setToolTip(QStringLiteral("Font size in output pixels; 0 selects an automatic size."));
        form->addRow(QStringLiteral("Font size (px)"), m_fontSize);
        m_bold = new QCheckBox(QStringLiteral("Bold"), this);
        m_bold->setObjectName(QStringLiteral("scalebarBold"));
        form->addRow(QString(), m_bold);
        layout->addLayout(form);
        m_status = new QLabel(this);
        m_status->setObjectName(QStringLiteral("mutedLabel"));
        layout->addWidget(m_status);
        auto* buttons = new QHBoxLayout();
        m_reset = new QPushButton(QStringLiteral("Reset"), this);
        m_reset->setToolTip(QStringLiteral(
            "Set the scale bar to disabled defaults and restore unannotated exports."));
        connect(m_reset, &QPushButton::clicked, this, [this]() { resetAll(); });
        buttons->addWidget(m_reset);
        m_undo = new QPushButton(QStringLiteral("Undo"), this);
        m_undo->setToolTip(QStringLiteral("Undo the last scale bar edit."));
        connect(m_undo, &QPushButton::clicked, this, [this]() { undoLast(); });
        buttons->addWidget(m_undo);
        buttons->addStretch(1);
        auto* cancelButton = new QPushButton(QStringLiteral("Cancel"), this);
        cancelButton->setToolTip(QStringLiteral(
            "Discard this dialog's scale bar preview and restore the applied overlay."));
        connect(cancelButton, &QPushButton::clicked, this, [this]() { reject(); });
        buttons->addWidget(cancelButton);
        auto* applyButton = new QPushButton(QStringLiteral("Apply"), this);
        applyButton->setObjectName(QStringLiteral("primary"));
        applyButton->setToolTip(QStringLiteral(
            "Keep the current live preview as the applied scale bar overlay."));
        connect(applyButton, &QPushButton::clicked, this, [this]() {
            if (m_applyCallback) m_applyCallback(m_pending);
            accept();
        });
        buttons->addWidget(applyButton);
        layout->addLayout(buttons);
        connect(m_metadata, &QPushButton::clicked, this, [this]() { detectFromMetadata(); });
        connect(m_enabled, &QCheckBox::toggled, this, [this](bool) { previewChanged(); });
        connect(m_calibration, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { previewChanged(); });
        connect(m_position, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { previewChanged(); });
        connect(m_color, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { previewChanged(); });
        connect(m_fontSize, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { previewChanged(); });
        connect(m_bold, &QCheckBox::toggled, this, [this](bool) { previewChanged(); });
    }

    void setCallbacks(PreviewCallback onPreview, ApplyCallback onApply) {
        m_onPreview = std::move(onPreview);
        m_applyCallback = std::move(onApply);
    }

    void syncFrom(const ScaleBarSettings& applied) {
        m_syncing = true;
        const ScaleBarSettings cfg = normalized_scalebar_settings(applied);
        setControls(cfg);
        m_syncing = false;
        m_pending = cfg;
        m_baseline = cfg;
        m_history.clear();
        updateButtons();
    }

    void reject() override {
        if (m_onPreview) m_onPreview(m_baseline);
        m_pending = m_baseline;
        m_syncing = true;
        setControls(m_baseline);
        m_syncing = false;
        updateButtons();
        QDialog::reject();
    }

private:
    void setControls(const ScaleBarSettings& settings) {
        const ScaleBarSettings cfg = normalized_scalebar_settings(settings);
        m_enabled->setChecked(cfg.enabled);
        m_calibration->setValue(cfg.umPerPixel);
        const int positionIndex = m_position->findData(cfg.position);
        m_position->setCurrentIndex(positionIndex >= 0 ? positionIndex : 0);
        const int colorIndex = m_color->findData(cfg.color);
        m_color->setCurrentIndex(colorIndex >= 0 ? colorIndex : 0);
        m_fontSize->setValue(cfg.fontSize);
        m_bold->setChecked(cfg.fontBold);
    }

    ScaleBarSettings controlsValue() const {
        ScaleBarSettings out;
        out.enabled = m_enabled->isChecked();
        out.umPerPixel = m_calibration->value();
        out.position = m_position->currentData().toString();
        out.color = m_color->currentData().toString();
        out.fontSize = m_fontSize->value();
        out.fontBold = m_bold->isChecked();
        return normalized_scalebar_settings(out);
    }

    void pushHistory(const ScaleBarSettings& value) {
        m_history.append(value);
        while (m_history.size() > kMaxScaleBarUndo) m_history.removeFirst();
    }

    void previewChanged() {
        if (m_syncing) return;
        const ScaleBarSettings next = controlsValue();
        if (same_scalebar_settings(next, m_pending)) return;
        pushHistory(m_pending);
        m_pending = next;
        if (m_onPreview) m_onPreview(m_pending);
        updateButtons();
    }

    void detectFromMetadata() {
        const QString path = m_firstFramePath ? m_firstFramePath() : QString();
        double um = 0.0;
        QString error;
        if (!detect_scalebar_metadata_calibration(path, &um, &error)) {
            set_localized_text(m_status, error.isEmpty()
                ? QStringLiteral("No calibration metadata found in the first frame.") : error);
            return;
        }
        m_syncing = true;
        m_enabled->setChecked(true);
        m_calibration->setValue(std::clamp(um, m_calibration->minimum(), m_calibration->maximum()));
        m_syncing = false;
        ScaleBarSettings next = controlsValue();
        if (!same_scalebar_settings(next, m_pending)) {
            pushHistory(m_pending);
            m_pending = next;
            if (m_onPreview) m_onPreview(m_pending);
        }
        updateButtons();
        set_localized_text(m_status, QStringLiteral("Metadata calibration applied; scale bar enabled."));
    }

    void resetAll() {
        const ScaleBarSettings defaults = default_scalebar_settings();
        if (same_scalebar_settings(m_pending, defaults)) {
            m_syncing = true;
            setControls(defaults);
            m_syncing = false;
            updateButtons();
            return;
        }
        pushHistory(m_pending);
        m_pending = defaults;
        m_syncing = true;
        setControls(defaults);
        m_syncing = false;
        if (m_onPreview) m_onPreview(m_pending);
        updateButtons();
    }

    void undoLast() {
        if (m_history.isEmpty()) return;
        m_pending = m_history.takeLast();
        m_syncing = true;
        setControls(m_pending);
        m_syncing = false;
        if (m_onPreview) m_onPreview(m_pending);
        updateButtons();
    }

    void updateButtons() {
        const ScaleBarSettings defaults = default_scalebar_settings();
        m_reset->setEnabled(!same_scalebar_settings(m_pending, defaults) || !m_history.isEmpty());
        m_undo->setEnabled(!m_history.isEmpty());
        if (!m_pending.enabled) {
            set_localized_text(m_status, QStringLiteral("Identity — no scale bar overlay"));
        } else if (!(m_pending.umPerPixel > 0.0)) {
            set_localized_text(m_status, QStringLiteral("Enter a positive calibration to enable the scale bar."));
        } else {
            set_localized_text(m_status, QStringLiteral("Preview active — scale bar applies to exports"));
        }
    }

    PreviewCallback m_onPreview;
    ApplyCallback m_applyCallback;
    QCheckBox* m_enabled = nullptr;
    QDoubleSpinBox* m_calibration = nullptr;
    QComboBox* m_position = nullptr;
    QComboBox* m_color = nullptr;
    QDoubleSpinBox* m_fontSize = nullptr;
    QCheckBox* m_bold = nullptr;
    QLabel* m_status = nullptr;
    QPushButton* m_metadata = nullptr;
    QPushButton* m_reset = nullptr;
    QPushButton* m_undo = nullptr;
    std::function<QString()> m_firstFramePath;
    QList<ScaleBarSettings> m_history;
    ScaleBarSettings m_pending;
    ScaleBarSettings m_baseline;
    bool m_syncing = false;
};

namespace {

QPointer<QObject> g_scalebar_controller;

class ScaleBarController final : public QObject {
public:
    ScaleBarController(QWidget* parent, std::function<QString()> firstFramePath = {},
                       of_session_t* session = nullptr)
        : QObject(parent), m_parent(parent), m_firstFramePath(std::move(firstFramePath)),
          m_session(session) {
        g_scalebar_controller = this;
        apply_to_canvas(m_parent, m_applied);
        syncCalibration();
    }

    ~ScaleBarController() override {
        if (g_scalebar_controller == this) g_scalebar_controller = nullptr;
    }

    ScaleBarSettings settings() const { return m_applied; }

    void addToMenu(QMenu* menu) {
        if (!menu) return;
        QAction* action = new QAction(QStringLiteral("Scale &Bar..."), this);
        action->setToolTip(QStringLiteral(
            "Add a calibrated scale bar overlay to exported output with live preview."));
        connect(action, &QAction::triggered, this, [this]() { openDialog(); });
        menu->addAction(action);
        m_resetAction = new QAction(QStringLiteral("Reset Scale &Bar"), this);
        m_resetAction->setToolTip(QStringLiteral(
            "Disable the scale bar and restore unannotated output."));
        connect(m_resetAction, &QAction::triggered, this, [this]() { reset(); });
        menu->addAction(m_resetAction);
        updateResetAction();
    }

    void setSettings(const ScaleBarSettings& settings) {
        m_applied = canonical_applied(settings);
        apply_to_canvas(m_parent, m_applied);
        syncCalibration();
        updateResetAction();
        if (m_dialog && m_dialog->isVisible()) {
            static_cast<ScaleBarDialog*>(m_dialog.data())->syncFrom(m_applied);
        }
    }

    void openDialog() {
        if (!m_dialog) {
            auto* dialog = new ScaleBarDialog(m_parent, m_firstFramePath);
            dialog->setCallbacks(
                [this](const ScaleBarSettings& value) { preview(value); },
                [this](const ScaleBarSettings& value) { commit(value); });
            connect(dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
            m_dialog = dialog;
        }
        auto* dialog = static_cast<ScaleBarDialog*>(m_dialog.data());
        dialog->syncFrom(m_applied);
        dialog->show();
        dialog->raise();
        dialog->activateWindow();
    }

    void reset() { setSettings(default_scalebar_settings()); }

private:
    static void apply_to_canvas(QWidget* parent, const ScaleBarSettings& settings) {
        if (!parent) return;
        if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
            canvas->setScaleBarSettings(settings);
            canvas->update();
        }
    }

    void preview(const ScaleBarSettings& settings) {
        apply_to_canvas(m_parent, normalized_scalebar_settings(settings));
    }

    void commit(const ScaleBarSettings& settings) {
        m_applied = canonical_applied(settings);
        apply_to_canvas(m_parent, m_applied);
        syncCalibration();
        updateResetAction();
    }

    void syncCalibration() {
        const QString first = m_firstFramePath ? m_firstFramePath() : QString();
        sync_session_output_calibration(m_parent, m_session, first);
    }

    void updateResetAction() {
        if (m_resetAction) {
            m_resetAction->setEnabled(!same_scalebar_settings(m_applied, default_scalebar_settings()));
        }
    }

    QWidget* m_parent = nullptr;
    std::function<QString()> m_firstFramePath;
    of_session_t* m_session = nullptr;
    ScaleBarSettings m_applied;
    QPointer<QDialog> m_dialog;
    QAction* m_resetAction = nullptr;
};

ScaleBarController* active_controller(const QWidget* parent) {
    Q_UNUSED(parent);
    return static_cast<ScaleBarController*>(g_scalebar_controller.data());
}

}  // namespace

void install_scalebar_controls(
        QWidget* parent,
        QMenu* menu,
        std::function<QString()> firstFramePath,
        of_session_t* session) {
    if (!parent || !menu || !g_scalebar_controller.isNull()) return;
    auto* controller = new ScaleBarController(parent, std::move(firstFramePath), session);
    controller->addToMenu(menu);
}

bool detect_scalebar_metadata_calibration(
        const QString& firstFramePath,
        double* umPerPixel,
        QString* error) {
    if (error) error->clear();
    if (umPerPixel) *umPerPixel = 0.0;
    if (firstFramePath.trimmed().isEmpty()) {
        if (error) *error = QStringLiteral("No stack frame is available for metadata calibration.");
        return false;
    }
    double value = 0.0;
    const QByteArray encoded = QFile::encodeName(firstFramePath);
    const of_status_t rc = of_detect_tiff_calibration_um(encoded.constData(), &value);
    if (rc == OF_STATUS_OK && std::isfinite(value) && value > 0.0) {
        if (umPerPixel) *umPerPixel = value;
        return true;
    }
    if (error) *error = QStringLiteral("No calibration metadata found in the first frame.");
    return false;
}

double resolve_output_calibration_um(const QWidget* parent, const QString& firstFramePath) {
    const ScaleBarSettings settings = scalebar_snapshot(parent);
    if (std::isfinite(settings.umPerPixel) && settings.umPerPixel >= 1e-4
            && settings.umPerPixel <= 1e3) {
        return settings.umPerPixel;
    }
    double detected = 0.0;
    if (!firstFramePath.trimmed().isEmpty()
            && detect_scalebar_metadata_calibration(firstFramePath, &detected)
            && std::isfinite(detected) && detected >= 1e-4 && detected <= 1e3) {
        return detected;
    }
    return 0.0;
}

void sync_session_output_calibration(
        const QWidget* parent,
        of_session_t* session,
        const QString& firstFramePath) {
    if (!session) return;
    of_session_set_output_calibration_um(
        session, resolve_output_calibration_um(parent, firstFramePath));
}

double session_output_calibration_um(const of_session_t* session) {
    double value = 0.0;
    if (session && of_session_get_output_calibration_um(session, &value) == OF_STATUS_OK
            && std::isfinite(value) && value >= 1e-4 && value <= 1e3) {
        return value;
    }
    return 0.0;
}

ScaleBarSettings scalebar_snapshot(const QWidget* parent) {
    const ScaleBarController* controller = active_controller(parent);
    return controller ? controller->settings() : default_scalebar_settings();
}

bool scalebar_is_active(const QWidget* parent) {
    return scalebar_active(scalebar_snapshot(parent));
}

void set_scalebar_settings(QWidget* parent, const ScaleBarSettings& settings) {
    if (ScaleBarController* controller = active_controller(parent)) {
        controller->setSettings(settings);
    } else if (parent) {
        if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
            canvas->setScaleBarSettings(canonical_applied(settings));
            canvas->update();
        }
    }
}

QString scalebar_preference_string(const QWidget* parent) {
    const ScaleBarSettings settings = scalebar_snapshot(parent);
    return QString::fromUtf8(
        QJsonDocument(preference_to_json(settings)).toJson(QJsonDocument::Compact));
}

void restore_scalebar_preference(QWidget* parent, const QString& value) {
    if (value.trimmed().isEmpty()) return;
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(value.toUtf8(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) return;
    bool valid = false;
    const ScaleBarSettings settings = preference_from_json(doc.object(), &valid);
    if (!valid) return;
    set_scalebar_settings(parent, settings);
}

void store_scalebar_project_settings(QWidget* parent, QJsonObject* settings) {
    if (!settings) return;
    const ScaleBarSettings applied = canonical_applied(scalebar_snapshot(parent));
    settings->insert(QStringLiteral("scale_bar_enabled"), applied.enabled);
    settings->insert(QStringLiteral("scale_um_per_px_manual"), applied.umPerPixel);
    settings->insert(QStringLiteral("scale_bar_position"), applied.position);
    settings->insert(QStringLiteral("scale_bar_color"), applied.color);
    settings->insert(QStringLiteral("scale_bar_font_size"), applied.fontSize);
    settings->insert(QStringLiteral("scale_bar_font_bold"), applied.fontBold);
    settings->insert(QStringLiteral("scale_bar_font_family"), QString());
    settings->insert(QStringLiteral("scale_bar_text_align"), QStringLiteral("auto"));
    settings->insert(QStringLiteral("scale_bar_target"), QStringLiteral("output"));
    settings->insert(QStringLiteral("scale_bar_custom_x"), 0.95);
    settings->insert(QStringLiteral("scale_bar_custom_y"), 0.95);
    settings->insert(QStringLiteral("scale_bar_calibration_mode"), QStringLiteral("manual"));
}

bool parse_scalebar_project_settings(const QJsonObject& settings, ScaleBarSettings* out,
                                     bool* unsupported) {
    return parse_project_scalebar(settings, out, unsupported);
}

bool restore_scalebar_project_settings(QWidget* parent, const QJsonObject& settings) {
    ScaleBarSettings parsed;
    bool unsupported = false;
    if (!parse_scalebar_project_settings(settings, &parsed, &unsupported)) return false;
    set_scalebar_settings(parent, parsed);
    return true;
}

void run_scalebar_smoke_impl(
        QWidget* parent,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath,
        const QStringList& inputs) {
    auto fail = [](const QString& message) { smoke_fail(message); };
    ScaleBarController* controller = active_controller(parent);
    if (!parent || !controller || !exportFn) {
        fail(QStringLiteral("scalebar controls were not installed"));
        return;
    }
    const ScaleBarSettings original = controller->settings();
    const AnnotationSettings originalAnnotation = annotation_snapshot(parent);
    QStringList suffixes = {QStringLiteral("png"), QStringLiteral("tif"), QStringLiteral("jpg"),
                            QStringLiteral("bmp")};
    if (QImageWriter::supportedImageFormats().contains("webp")) suffixes << QStringLiteral("webp");
    const QStringList extra = {QStringLiteral("off"), QStringLiteral("on"), QStringLiteral("off2"),
                               QStringLiteral("wm"), QStringLiteral("sb"), QStringLiteral("both"),
                               QStringLiteral("batch")};
    auto cleanup = [&]() {
        for (const QString& suffix : suffixes) {
            for (const QString& tag : extra) {
                QFile::remove(basePath + QStringLiteral(".") + tag + QStringLiteral(".") + suffix);
            }
        }
        QFile::remove(basePath + QStringLiteral(".ini"));
        QFile::remove(basePath + QStringLiteral(".meta.tif"));
    };
    cleanup();
    if (nice_bar_um(3.84) != 5.0 || next_shorter_nice(5.0) != 2.0
            || format_length(0.5) != QStringLiteral("500 nm")
            || format_length(5.0) != QStringLiteral("5 µm")
            || format_length(5000.0) != QStringLiteral("5 mm")) {
        fail(QStringLiteral("scale bar nice length or formatted caption mismatch"));
        return;
    }
    {
        const QString metaPath = basePath + QStringLiteral(".meta.tif");
        QFile::remove(metaPath);
        double detected = 0.0;
        QString metaError;
        if (!write_smoke_calibration_tiff(metaPath)
                || !detect_scalebar_metadata_calibration(metaPath, &detected, &metaError)
                || std::abs(detected - 250.0) > 1e-9) {
            fail(QStringLiteral("metadata calibration auto-detection failed: ") + metaError);
            cleanup();
            return;
        }
        if (detect_scalebar_metadata_calibration(basePath + QStringLiteral(".meta-missing.tif"),
                                                 &detected, &metaError)) {
            fail(QStringLiteral("missing calibration metadata was not reported"));
            cleanup();
            return;
        }
        ScaleBarDialog dialog(parent, [metaPath]() { return metaPath; });
        auto* toMeta = dialog.findChild<QPushButton*>(QStringLiteral("scalebarFromMetadata"));
        auto* enabled = dialog.findChild<QCheckBox*>(QStringLiteral("scalebarEnabled"));
        auto* calibration = dialog.findChild<QDoubleSpinBox*>(QStringLiteral("scalebarCalibration"));
        if (!toMeta || !enabled || !calibration) {
            fail(QStringLiteral("From metadata button is missing from the scale bar dialog"));
            cleanup();
            return;
        }
        toMeta->click();
        if (!enabled->isChecked() || std::abs(calibration->value() - 250.0) > 1e-9) {
            fail(QStringLiteral("From metadata did not fill and enable the manual calibration"));
            cleanup();
            return;
        }
        ScaleBarDialog missingDialog(parent, [basePath]() {
            return basePath + QStringLiteral(".meta-missing.tif");
        });
        auto* missingButton = missingDialog.findChild<QPushButton*>(QStringLiteral("scalebarFromMetadata"));
        auto* status = missingDialog.findChild<QLabel*>(QStringLiteral("mutedLabel"));
        if (!missingButton || !status) {
            fail(QStringLiteral("From metadata failure status label is missing"));
            cleanup();
            return;
        }
        missingButton->click();
        if (status->text().trimmed().isEmpty()) {
            fail(QStringLiteral("From metadata failure did not show a status message"));
            cleanup();
            return;
        }
    }

    ScaleBarSettings test;
    test.enabled = true;
    test.umPerPixel = 0.5;
    test.position = QStringLiteral("bottom-right");
    test.color = QStringLiteral("auto");
    test.fontSize = 12.0;
    test.fontBold = true;
    set_scalebar_settings(parent, default_scalebar_settings());
    set_annotation_settings(parent, default_annotation_settings());
    QList<QByteArray> baselineBytes;
    for (const QString& suffix : suffixes) {
        const QString path = basePath + QStringLiteral(".off.") + suffix;
        if (!exportFn(path)) {
            fail(QStringLiteral("baseline export failed for ") + suffix);
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            return;
        }
        const QByteArray bytes = read_file_bytes(path);
        if (bytes.isEmpty()) {
            fail(QStringLiteral("baseline export produced empty bytes for ") + suffix);
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            return;
        }
        baselineBytes.append(bytes);
    }

    set_scalebar_settings(parent, test);
    if (!same_scalebar_settings(scalebar_snapshot(parent), canonical_applied(test))) {
        fail(QStringLiteral("enabled scale bar settings did not roundtrip"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        return;
    }
    for (int i = 0; i < suffixes.size(); ++i) {
        const QString suffix = suffixes.at(i);
        const QString onPath = basePath + QStringLiteral(".on.") + suffix;
        const QString offPath = basePath + QStringLiteral(".off.") + suffix;
        set_scalebar_settings(parent, test);
        set_annotation_settings(parent, default_annotation_settings());
        if (!exportFn(onPath)) {
            fail(QStringLiteral("scale bar export failed for ") + suffix);
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            return;
        }
        const QByteArray onBytes = read_file_bytes(onPath);
        if (onBytes.isEmpty() || onBytes == baselineBytes.at(i)) {
            fail(QStringLiteral("scale bar did not change output for ") + suffix);
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            return;
        }
        if (suffix == QStringLiteral("tif")) {
            of_tiff_info_t offInfo{};
            of_tiff_info_t onInfo{};
            const QByteArray offUtf8 = QFileInfo(offPath).absoluteFilePath().toUtf8();
            const QByteArray onUtf8 = QFileInfo(onPath).absoluteFilePath().toUtf8();
            if (of_inspect_tiff(offUtf8.constData(), &offInfo) != OF_STATUS_OK
                    || of_inspect_tiff(onUtf8.constData(), &onInfo) != OF_STATUS_OK
                    || offInfo.width != onInfo.width || offInfo.height != onInfo.height
                    || onInfo.bits_per_sample != 8) {
                fail(QStringLiteral("scale bar TIFF dimensions or bit depth mismatch"));
                set_scalebar_settings(parent, original);
                set_annotation_settings(parent, originalAnnotation);
                return;
            }
        } else {
            QImageReader offReader(offPath);
            QImageReader onReader(onPath);
            const QImage offImage = offReader.read();
            const QImage onImage = onReader.read();
            if (offImage.isNull() || onImage.isNull() || offImage.size() != onImage.size()
                    || !image_differs(offImage, onImage)) {
                fail(QStringLiteral("scale bar did not visibly change pixels for ") + suffix);
                set_scalebar_settings(parent, original);
                set_annotation_settings(parent, originalAnnotation);
                return;
            }
        }
        set_scalebar_settings(parent, default_scalebar_settings());
        const QString off2Path = basePath + QStringLiteral(".off2.") + suffix;
        if (!exportFn(off2Path)) {
            fail(QStringLiteral("disable export failed for ") + suffix);
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            return;
        }
        const QByteArray off2Bytes = read_file_bytes(off2Path);
        if (off2Bytes != baselineBytes.at(i)) {
            fail(QStringLiteral("disabling scale bar did not restore exact bytes for ") + suffix);
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            return;
        }
    }

    AnnotationSettings annotationTest;
    annotationTest.enabled = true;
    annotationTest.text = QStringLiteral("WM");
    annotationTest.position = QStringLiteral("top_left");
    annotationTest.opacity = 0.85;
    annotationTest.sizePercent = 12.0;
    annotationTest.color = QStringLiteral("white");
    const QString bothPath = basePath + QStringLiteral(".both.png");
    const QString wmPath = basePath + QStringLiteral(".wm.png");
    const QString sbPath = basePath + QStringLiteral(".sb.png");
    set_annotation_settings(parent, annotationTest);
    set_scalebar_settings(parent, test);
    if (!exportFn(bothPath)) {
        fail(QStringLiteral("composed watermark+scalebar export failed"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        return;
    }
    set_scalebar_settings(parent, default_scalebar_settings());
    set_annotation_settings(parent, annotationTest);
    if (!exportFn(wmPath)) {
        fail(QStringLiteral("watermark-only export failed"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        return;
    }
    set_annotation_settings(parent, default_annotation_settings());
    set_scalebar_settings(parent, test);
    if (!exportFn(sbPath)) {
        fail(QStringLiteral("scalebar-only export failed"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        return;
    }
    const QByteArray bothBytes = read_file_bytes(bothPath);
    const QByteArray wmBytes = read_file_bytes(wmPath);
    const QByteArray sbBytes = read_file_bytes(sbPath);
    if (bothBytes.isEmpty() || wmBytes.isEmpty() || sbBytes.isEmpty()
            || bothBytes == wmBytes || bothBytes == sbBytes || wmBytes == sbBytes) {
        fail(QStringLiteral("watermark and scale bar did not compose distinctly"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        return;
    }

    set_scalebar_settings(parent, test);
    const QString preference = scalebar_preference_string(parent);
    if (preference.isEmpty()) {
        fail(QStringLiteral("scale bar preference serialization failed"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        return;
    }
    const QString iniPath = basePath + QStringLiteral(".ini");
    QFile::remove(iniPath);
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        settings.setValue(QStringLiteral("native-gui/scalebar"), preference);
        settings.sync();
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_scalebar_settings(parent, default_scalebar_settings());
        restore_scalebar_preference(parent, settings.value(QStringLiteral("native-gui/scalebar")).toString());
        if (!same_scalebar_settings(scalebar_snapshot(parent), canonical_applied(test))) {
            fail(QStringLiteral("scale bar preference did not roundtrip through QSettings"));
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            cleanup();
            return;
        }
    }
    QFile::remove(iniPath);

    set_scalebar_settings(parent, test);
    QJsonObject projectSettings;
    store_scalebar_project_settings(parent, &projectSettings);
    if (!projectSettings.value(QStringLiteral("scale_bar_enabled")).toBool(false)
            || projectSettings.value(QStringLiteral("scale_bar_target")).toString() != QStringLiteral("output")
            || projectSettings.value(QStringLiteral("scale_bar_calibration_mode")).toString() != QStringLiteral("manual")
            || projectSettings.value(QStringLiteral("scale_um_per_px_manual")).toDouble() != 0.5) {
        fail(QStringLiteral("scale bar project settings serialization failed"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        cleanup();
        return;
    }
    set_scalebar_settings(parent, default_scalebar_settings());
    if (!restore_scalebar_project_settings(parent, projectSettings)
            || !same_scalebar_settings(scalebar_snapshot(parent), canonical_applied(test))) {
        fail(QStringLiteral("scale bar project settings did not roundtrip"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        cleanup();
        return;
    }
    const QList<QPair<QString, QJsonValue>> unsupportedCases = {
        {QStringLiteral("target-source"), QJsonValue(QStringLiteral("source"))},
        {QStringLiteral("target-registered"), QJsonValue(QStringLiteral("registered"))},
        {QStringLiteral("target-all"), QJsonValue(QStringLiteral("all"))},
        {QStringLiteral("position-custom"), QJsonValue(QStringLiteral("custom"))},
        {QStringLiteral("font-family"), QJsonValue(QStringLiteral("Arial"))},
        {QStringLiteral("text-align"), QJsonValue(QStringLiteral("right"))},
        {QStringLiteral("calibration-mode"), QJsonValue(QStringLiteral("metadata"))},
    };
    for (const auto& item : unsupportedCases) {
        QJsonObject bad = projectSettings;
        const QString key = item.first;
        if (key == QStringLiteral("target-source") || key == QStringLiteral("target-registered")
                || key == QStringLiteral("target-all")) {
            bad.insert(QStringLiteral("scale_bar_target"), item.second);
        } else if (key == QStringLiteral("position-custom")) {
            bad.insert(QStringLiteral("scale_bar_position"), item.second);
        } else if (key == QStringLiteral("font-family")) {
            bad.insert(QStringLiteral("scale_bar_font_family"), item.second);
        } else if (key == QStringLiteral("text-align")) {
            bad.insert(QStringLiteral("scale_bar_text_align"), item.second);
        } else if (key == QStringLiteral("calibration-mode")) {
            bad.insert(QStringLiteral("scale_bar_calibration_mode"), item.second);
        }
        set_scalebar_settings(parent, default_scalebar_settings());
        if (restore_scalebar_project_settings(parent, bad)) {
            fail(QStringLiteral("unsupported scale bar project configuration was accepted: ") + key);
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            cleanup();
            return;
        }
    }
    {
        QJsonObject noManual = projectSettings;
        noManual.insert(QStringLiteral("scale_um_per_px_manual"), 0.0);
        set_scalebar_settings(parent, default_scalebar_settings());
        if (restore_scalebar_project_settings(parent, noManual)) {
            fail(QStringLiteral("enabled scale bar without manual calibration was accepted"));
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            cleanup();
            return;
        }
    }

    of_fuse_options_t batchFuse{};
    if (of_fuse_options_init_defaults(&batchFuse) != OF_STATUS_OK) {
        fail(QStringLiteral("batch fuse defaults failed"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        cleanup();
        return;
    }
    const QString batchPath = basePath + QStringLiteral(".batch.png");
    BatchJob snapshot = batch_job_snapshot(
        inputs, 1, 90, false, 0, 0, 0, 0,
        batchFuse, of_tone_settings_t{}, default_annotation_settings(), canonical_applied(test));
    snapshot.outputPath = batchPath;
    if (!same_scalebar_settings(snapshot.scalebar, canonical_applied(test))) {
        fail(QStringLiteral("batch job scale bar snapshot did not roundtrip"));
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        cleanup();
        return;
    }
    int batchState = -1;
    QString batchMessage;
    BatchWorker worker(QList<BatchJob>() << snapshot);
    QObject::connect(&worker, &BatchWorker::jobFinished, parent,
                     [&batchState, &batchMessage](int, int state, const QString& message, double) {
                         batchState = state;
                         batchMessage = message;
                     });
    worker.start();
    QElapsedTimer batchTimer;
    batchTimer.start();
    while (worker.isRunning() && batchTimer.elapsed() < 30000) QCoreApplication::processEvents();
    worker.wait(1000);
    if (worker.isRunning()) {
        worker.requestCancel();
        worker.wait(30000);
    }
    QCoreApplication::processEvents();
    if (batchState != static_cast<int>(BatchJobState::Completed) || !QFileInfo::exists(batchPath)) {
        fail(QStringLiteral("batch scale bar overlay export failed: ") + batchMessage);
        set_scalebar_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        cleanup();
        return;
    }
    {
        QImageReader reader(batchPath);
        if (!reader.canRead() || reader.read().isNull()) {
            fail(QStringLiteral("batch scale bar output image did not decode"));
            set_scalebar_settings(parent, original);
            set_annotation_settings(parent, originalAnnotation);
            cleanup();
            return;
        }
    }

    set_scalebar_settings(parent, original);
    set_annotation_settings(parent, originalAnnotation);
    cleanup();
}

bool run_tiff_calibration_smoke_or_exit(
        QWidget* parent,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath,
        const QStringList& inputs,
        const std::function<void()>& syncCalibration,
        of_session_t* session) {
    const ScaleBarSettings original = scalebar_snapshot(parent);
    auto cleanup = [&]() {
        for (const QString& suffix : {QStringLiteral("off.tif"), QStringLiteral("on.tif"),
                                      QStringLiteral("off2.tif"), QStringLiteral("overlay.tif"),
                                      QStringLiteral("region.tif"),
                                      QStringLiteral("batch-direct.tif"),
                                      QStringLiteral("batch-overlay.tif")}) {
            QFile::remove(basePath + QLatin1Char('.') + suffix);
        }
    };
    auto fail = [&](const QString& message) {
        set_scalebar_settings(parent, original);
        if (syncCalibration) syncCalibration();
        cleanup();
        std::fprintf(stderr, "smoke: tiff calibration failed: %s\n", message.toUtf8().constData());
        QCoreApplication::exit(2);
        return false;
    };
    auto readBytes = [](const QString& path) {
        QFile file(path);
        return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray();
    };
    auto detect = [](const QString& path, double* value) {
        *value = 0.0;
        const QByteArray utf8 = QFileInfo(path).absoluteFilePath().toUtf8();
        return of_detect_tiff_calibration_um(utf8.constData(), value) == OF_STATUS_OK;
    };
    auto setCalibration = [&](double umPerPixel, bool enabled) {
        ScaleBarSettings next = original;
        next.umPerPixel = umPerPixel;
        next.enabled = enabled;
        set_scalebar_settings(parent, next);
        if (syncCalibration) syncCalibration();
    };
    cleanup();
    if (!inputs.isEmpty() && syncCalibration) syncCalibration();

    setCalibration(0.0, false);
    const QString offPath = basePath + QStringLiteral(".off.tif");
    if (!exportFn(offPath)) return fail(QStringLiteral("disabled calibration TIFF export failed"));
    const QByteArray baselineBytes = readBytes(offPath);
    double detected = -1.0;
    if (baselineBytes.isEmpty() || detect(offPath, &detected)) {
        return fail(QStringLiteral("disabled calibration TIFF unexpectedly contains calibration tags"));
    }

    setCalibration(0.25, false);
    const QString onPath = basePath + QStringLiteral(".on.tif");
    if (!exportFn(onPath)) return fail(QStringLiteral("calibrated TIFF export failed"));
    const QByteArray onBytes = readBytes(onPath);
    if (onBytes.isEmpty() || onBytes == baselineBytes
            || !detect(onPath, &detected) || std::abs(detected - 0.25) > 1e-4) {
        return fail(QStringLiteral("calibrated TIFF did not roundtrip 0.25 um/px"));
    }
    if (!session) return fail(QStringLiteral("session unavailable for TIFF region calibration"));
    const QString regionPath = basePath + QStringLiteral(".region.tif");
    const QByteArray regionUtf8 = QFileInfo(regionPath).absoluteFilePath().toUtf8();
    if (of_session_export_output_region_tiff(session, 0, 0, 8, 8, regionUtf8.constData()) != OF_STATUS_OK
            || !detect(regionPath, &detected) || std::abs(detected - 0.25) > 1e-4) {
        return fail(QStringLiteral("calibrated TIFF region export did not roundtrip tags"));
    }
    of_tiff_info_t regionInfo{};
    if (of_inspect_tiff(regionUtf8.constData(), &regionInfo) != OF_STATUS_OK
            || regionInfo.width != 8u || regionInfo.height != 8u) {
        return fail(QStringLiteral("calibrated TIFF region dimensions mismatch"));
    }

    setCalibration(0.0, false);
    const QString off2Path = basePath + QStringLiteral(".off2.tif");
    if (!exportFn(off2Path) || readBytes(off2Path) != baselineBytes
            || detect(off2Path, &detected)) {
        return fail(QStringLiteral("disabled calibration did not restore exact baseline TIFF bytes"));
    }

    setCalibration(0.125, true);
    const QString overlayPath = basePath + QStringLiteral(".overlay.tif");
    if (!exportFn(overlayPath)) return fail(QStringLiteral("calibrated overlay TIFF export failed"));
    if (readBytes(overlayPath) == onBytes || !detect(overlayPath, &detected)
            || std::abs(detected - 0.125) > 1e-4) {
        return fail(QStringLiteral("calibrated annotated TIFF export did not roundtrip tags"));
    }
    set_scalebar_settings(parent, original);
    if (syncCalibration) syncCalibration();

    if (inputs.isEmpty()) return fail(QStringLiteral("batch calibration smoke requires inputs"));
    of_fuse_options_t batchFuse{};
    if (of_fuse_options_init_defaults(&batchFuse) != OF_STATUS_OK) {
        return fail(QStringLiteral("batch fuse defaults failed"));
    }
    auto runBatch = [&](BatchJob job, const QString& path) {
        job.outputPath = path;
        int state = -1;
        BatchWorker worker(QList<BatchJob>() << job);
        QObject::connect(&worker, &BatchWorker::jobFinished, parent,
                         [&state](int, int value, const QString&, double) { state = value; });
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
        return state == static_cast<int>(BatchJobState::Completed) && QFileInfo::exists(path);
    };
    BatchJob directJob = batch_job_snapshot(
        inputs, 0, 90, false, 0, 0, 0, 0, batchFuse, of_tone_settings_t{},
        default_annotation_settings(), default_scalebar_settings(), BrushSettings{},
        QList<int>(), default_labels_settings(), 0.25);
    const QString batchDirectPath = basePath + QStringLiteral(".batch-direct.tif");
    if (!same_scalebar_settings(directJob.scalebar, default_scalebar_settings())
            || !runBatch(directJob, batchDirectPath)
            || !detect(batchDirectPath, &detected) || std::abs(detected - 0.25) > 1e-4) {
        return fail(QStringLiteral("batch direct TIFF calibration roundtrip failed"));
    }
    ScaleBarSettings batchScale;
    batchScale.enabled = true;
    batchScale.umPerPixel = 0.5;
    BatchJob overlayJob = batch_job_snapshot(
        inputs, 0, 90, false, 0, 0, 0, 0, batchFuse, of_tone_settings_t{},
        default_annotation_settings(), batchScale, BrushSettings{},
        QList<int>(), default_labels_settings(), 0.5);
    const QString batchOverlayPath = basePath + QStringLiteral(".batch-overlay.tif");
    if (!runBatch(overlayJob, batchOverlayPath)
            || !detect(batchOverlayPath, &detected) || std::abs(detected - 0.5) > 1e-4) {
        return fail(QStringLiteral("batch annotated TIFF calibration roundtrip failed"));
    }

    set_scalebar_settings(parent, original);
    if (syncCalibration) syncCalibration();
    cleanup();
    return true;
}

bool run_scalebar_smoke_or_exit(
        QWidget* parent,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath,
        const QStringList& inputs) {
    g_scalebar_smoke_failed = false;
    run_scalebar_smoke_impl(parent, exportFn, basePath, inputs);
    return !g_scalebar_smoke_failed;
}

}  // namespace openfocus::native_gui
