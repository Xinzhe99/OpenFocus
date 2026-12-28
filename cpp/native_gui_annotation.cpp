#include "native_gui_annotation.hpp"

#include "native_gui_annotation_macros.hpp"
#include "native_gui_exclude.hpp"

#include "native_gui_batch.hpp"
#include "native_gui_canvas.hpp"
#include "native_gui_i18n.hpp"
#include "native_tiff_io.hpp"
#include "openfocus_c_api.h"

#include <QAction>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QCoreApplication>
#include <QDate>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileInfo>
#include <QFont>
#include <QFontMetricsF>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QHash>
#include <QImageReader>
#include <QImageWriter>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QJsonValue>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QRegularExpression>
#include <QTime>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPointer>
#include <QPushButton>
#include <QSaveFile>
#include <QSettings>
#include <QSignalBlocker>
#include <QStringList>
#include <QTransform>
#include <QVBoxLayout>
#include <QWidget>

#include "native_gui_psd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace openfocus::native_gui {

namespace {

constexpr int kMaxAnnotationText = 80;
constexpr double kMinAnnotationOpacity = 0.05;
constexpr double kMaxAnnotationOpacity = 0.90;
constexpr double kMinAnnotationSize = 1.0;
constexpr double kMaxAnnotationSize = 12.0;
constexpr double kMinAnnotationAngle = -60.0;
constexpr double kMaxAnnotationAngle = 60.0;
constexpr int kMaxAnnotationCells = 8000;
constexpr int kMaxAnnotationUndo = 64;
constexpr int kMaxAnnotationFontFamily = 256;

const QStringList& annotation_positions() {
    static const QStringList positions = {
        QStringLiteral("bottom_right"), QStringLiteral("bottom_left"),
        QStringLiteral("top_right"), QStringLiteral("top_left"),
        QStringLiteral("center"), QStringLiteral("custom"),
    };
    return positions;
}

bool valid_position(const QString& position) {
    return annotation_positions().contains(position);
}

bool valid_color(const QString& color) {
    return color == QStringLiteral("white") || color == QStringLiteral("black");
}

bool valid_mode(const QString& mode) {
    return mode == QStringLiteral("single") || mode == QStringLiteral("tiled");
}

bool valid_density(const QString& density) {
    return density == QStringLiteral("sparse") || density == QStringLiteral("standard")
        || density == QStringLiteral("dense");
}

double density_gap(const QString& density) {
    if (density == QStringLiteral("sparse")) return 1.900;
    if (density == QStringLiteral("dense")) return 1.080;
    return 1.400;
}

bool has_control_chars(const QString& text) {
    for (const QChar ch : text) {
        const QChar::Category category = ch.category();
        if (category == QChar::Other_Control || ch.unicode() == 0x2028 || ch.unicode() == 0x2029) {
            return true;
        }
    }
    return false;
}

bool valid_font_family(const QString& family) {
    return family.size() <= kMaxAnnotationFontFamily && !has_control_chars(family);
}

bool allowed_style_key(const QString& key) {
    static const QStringList keys = {
        QStringLiteral("text"), QStringLiteral("font_family"),
        QStringLiteral("size_percent"), QStringLiteral("opacity"),
        QStringLiteral("color"), QStringLiteral("angle"), QStringLiteral("density"),
        QStringLiteral("copyright_enabled"), QStringLiteral("copyright_position"),
        QStringLiteral("mode"), QStringLiteral("position"),
        QStringLiteral("custom_x"), QStringLiteral("custom_y"),
    };
    return keys.contains(key);
}

bool allowed_watermark_key(const QString& key) {
    return allowed_style_key(key) || key == QStringLiteral("enabled")
        || key == QStringLiteral("targets") || key == QStringLiteral("source")
        || key == QStringLiteral("registered") || key == QStringLiteral("output")
        || key == QStringLiteral("outputs");
}

bool parse_double_value(const QJsonValue& value, double* out) {
    if (!value.isDouble()) return false;
    const double number = value.toDouble();
    if (!std::isfinite(number)) return false;
    *out = number;
    return true;
}

AnnotationSettings canonical_applied(const AnnotationSettings& settings) {
    AnnotationSettings out = normalized_annotation_settings(settings);
    if (out.text.trimmed().isEmpty()) {
        out.text.clear();
        out.enabled = false;
    }
    return out;
}

QString last_error_text() {
    const char* message = of_last_error_message();
    return message == nullptr ? QString() : QString::fromUtf8(message);
}

void apply_to_canvas(QWidget* parent, const AnnotationSettings& settings,
                     const AnnotationMacroContext* context = nullptr) {
    if (!parent) return;
    if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
        canvas->setAnnotationSettings(settings);
        if (context) canvas->setAnnotationMacroContext(*context);
        canvas->update();
    }
}

QJsonObject style_to_project_json(const AnnotationSettings& settings) {
    QJsonObject style;
    style.insert(QStringLiteral("text"), settings.text);
    style.insert(QStringLiteral("font_family"), settings.fontFamily);
    style.insert(QStringLiteral("size_percent"), settings.sizePercent);
    style.insert(QStringLiteral("opacity"), settings.opacity);
    style.insert(QStringLiteral("color"), settings.color);
    style.insert(QStringLiteral("angle"), settings.angle);
    style.insert(QStringLiteral("density"), settings.density);
    style.insert(QStringLiteral("copyright_enabled"), false);
    style.insert(QStringLiteral("copyright_position"), QStringLiteral("prefix"));
    style.insert(QStringLiteral("mode"), settings.mode);
    style.insert(QStringLiteral("position"), settings.position);
    style.insert(QStringLiteral("custom_x"), settings.customX);
    style.insert(QStringLiteral("custom_y"), settings.customY);
    return style;
}

QJsonObject preference_to_json(const AnnotationSettings& settings) {
    QJsonObject object;
    object.insert(QStringLiteral("enabled"), settings.enabled);
    object.insert(QStringLiteral("text"), settings.text);
    object.insert(QStringLiteral("position"), settings.position);
    object.insert(QStringLiteral("opacity"), settings.opacity);
    object.insert(QStringLiteral("size_percent"), settings.sizePercent);
    object.insert(QStringLiteral("color"), settings.color);
    object.insert(QStringLiteral("mode"), settings.mode);
    object.insert(QStringLiteral("angle"), settings.angle);
    object.insert(QStringLiteral("density"), settings.density);
    object.insert(QStringLiteral("font_family"), settings.fontFamily);
    object.insert(QStringLiteral("custom_x"), settings.customX);
    object.insert(QStringLiteral("custom_y"), settings.customY);
    return object;
}

AnnotationSettings preference_from_json(const QJsonObject& object, bool* valid) {
    if (valid) *valid = false;
    if (!object.contains(QStringLiteral("text")) && !object.contains(QStringLiteral("enabled"))
            && !object.contains(QStringLiteral("position"))) {
        return default_annotation_settings();
    }
    AnnotationSettings out = default_annotation_settings();
    out.enabled = object.value(QStringLiteral("enabled")).toBool(false);
    if (!object.value(QStringLiteral("enabled")).isBool() && object.contains(QStringLiteral("enabled"))) {
        return default_annotation_settings();
    }
    out.text = object.value(QStringLiteral("text")).toString();
    out.position = object.value(QStringLiteral("position")).toString(out.position);
    out.color = object.value(QStringLiteral("color")).toString(out.color);
    double opacity = out.opacity;
    if (object.contains(QStringLiteral("opacity"))) {
        if (!parse_double_value(object.value(QStringLiteral("opacity")), &opacity)) {
            return default_annotation_settings();
        }
    }
    double size = out.sizePercent;
    if (object.contains(QStringLiteral("size_percent"))) {
        if (!parse_double_value(object.value(QStringLiteral("size_percent")), &size)) {
            return default_annotation_settings();
        }
    }
    out.opacity = opacity;
    out.sizePercent = size;
    if (object.contains(QStringLiteral("mode"))) {
        if (!object.value(QStringLiteral("mode")).isString()
                || !valid_mode(object.value(QStringLiteral("mode")).toString())) {
            return default_annotation_settings();
        }
        out.mode = object.value(QStringLiteral("mode")).toString();
    }
    if (object.contains(QStringLiteral("angle"))) {
        if (!parse_double_value(object.value(QStringLiteral("angle")), &out.angle)
                || out.angle < kMinAnnotationAngle || out.angle > kMaxAnnotationAngle) {
            return default_annotation_settings();
        }
    }
    if (object.contains(QStringLiteral("density"))) {
        if (!object.value(QStringLiteral("density")).isString()
                || !valid_density(object.value(QStringLiteral("density")).toString())) {
            return default_annotation_settings();
        }
        out.density = object.value(QStringLiteral("density")).toString();
    }
    if (!annotation_macro_text_supported(out.text, out.mode)) {
        return default_annotation_settings();
    }
    if (object.contains(QStringLiteral("font_family"))) {
        const QJsonValue value = object.value(QStringLiteral("font_family"));
        if (!value.isString() && !value.isNull()) return default_annotation_settings();
        out.fontFamily = value.isString() ? value.toString().trimmed() : QString();
        if (!valid_font_family(out.fontFamily)) return default_annotation_settings();
    }
    if (object.contains(QStringLiteral("custom_x"))) {
        if (!parse_double_value(object.value(QStringLiteral("custom_x")), &out.customX)
                || out.customX < 0.0 || out.customX > 1.0) {
            return default_annotation_settings();
        }
    }
    if (object.contains(QStringLiteral("custom_y"))) {
        if (!parse_double_value(object.value(QStringLiteral("custom_y")), &out.customY)
                || out.customY < 0.0 || out.customY > 1.0) {
            return default_annotation_settings();
        }
    }
    if (valid) *valid = true;
    return out;
}

bool parse_active_style(const QJsonObject& style, AnnotationSettings* out, bool* unsupported) {
    if (unsupported) *unsupported = false;
    for (auto it = style.begin(); it != style.end(); ++it) {
        if (!allowed_style_key(it.key())) {
            if (unsupported) *unsupported = true;
            return false;
        }
    }
    AnnotationSettings parsed = default_annotation_settings();
    parsed.enabled = true;
    const QJsonValue textValue = style.value(QStringLiteral("text"));
    if (!textValue.isString()) return false;
    parsed.text = textValue.toString();
    if (parsed.text.trimmed().isEmpty() || parsed.text.size() > kMaxAnnotationText
            || has_control_chars(parsed.text)) {
        return false;
    }
    const QJsonValue modeValue = style.value(QStringLiteral("mode"));
    parsed.mode = modeValue.isUndefined() ? QStringLiteral("single") : modeValue.toString();
    if (!modeValue.isUndefined() && !modeValue.isString()) return false;
    if (!valid_mode(parsed.mode)) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (!annotation_macro_text_supported(parsed.text, parsed.mode)) {
        if (unsupported && annotation_text_has_macro_like_token(parsed.text)) *unsupported = true;
        return false;
    }
    if (style.contains(QStringLiteral("font_family"))) {
        const QJsonValue fontValue = style.value(QStringLiteral("font_family"));
        if (!fontValue.isString() && !fontValue.isNull()) return false;
        parsed.fontFamily = fontValue.isString() ? fontValue.toString().trimmed() : QString();
        if (!valid_font_family(parsed.fontFamily)) return false;
    }
    if (style.value(QStringLiteral("copyright_enabled")).toBool(false)) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (style.contains(QStringLiteral("copyright_enabled"))
            && !style.value(QStringLiteral("copyright_enabled")).isBool()) {
        return false;
    }
    if (style.contains(QStringLiteral("copyright_position"))) {
        const QJsonValue pos = style.value(QStringLiteral("copyright_position"));
        if (!pos.isString() || pos.toString() != QStringLiteral("prefix")) {
            if (unsupported) *unsupported = true;
            return false;
        }
    }
    if (style.contains(QStringLiteral("custom_x"))) {
        if (!parse_double_value(style.value(QStringLiteral("custom_x")), &parsed.customX)
                || parsed.customX < 0.0 || parsed.customX > 1.0) {
            return false;
        }
    }
    if (style.contains(QStringLiteral("custom_y"))) {
        if (!parse_double_value(style.value(QStringLiteral("custom_y")), &parsed.customY)
                || parsed.customY < 0.0 || parsed.customY > 1.0) {
            return false;
        }
    }
    if (style.contains(QStringLiteral("angle"))) {
        if (!parse_double_value(style.value(QStringLiteral("angle")), &parsed.angle)) return false;
        if (parsed.angle < kMinAnnotationAngle || parsed.angle > kMaxAnnotationAngle) return false;
    } else {
        parsed.angle = 0.0;
    }
    if (style.contains(QStringLiteral("density"))) {
        if (!style.value(QStringLiteral("density")).isString()) return false;
        parsed.density = style.value(QStringLiteral("density")).toString();
        if (!valid_density(parsed.density)) return false;
    } else {
        parsed.density = QStringLiteral("standard");
    }
    if (style.contains(QStringLiteral("position")) && !style.value(QStringLiteral("position")).isString()) {
        return false;
    }
    parsed.position = style.value(QStringLiteral("position")).toString(parsed.position);
    if (!valid_position(parsed.position)) {
        if (unsupported) *unsupported = true;
        return false;
    }
    parsed.color = style.value(QStringLiteral("color")).toString(parsed.color);
    if (!valid_color(parsed.color)) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (style.contains(QStringLiteral("opacity"))) {
        if (!parse_double_value(style.value(QStringLiteral("opacity")), &parsed.opacity)) return false;
        if (parsed.opacity < kMinAnnotationOpacity || parsed.opacity > kMaxAnnotationOpacity) return false;
    }
    if (style.contains(QStringLiteral("size_percent"))) {
        if (!parse_double_value(style.value(QStringLiteral("size_percent")), &parsed.sizePercent)) return false;
        if (parsed.sizePercent < kMinAnnotationSize || parsed.sizePercent > kMaxAnnotationSize) return false;
    }
    *out = parsed;
    return true;
}

bool parse_watermark_project(const QJsonObject& watermark, AnnotationSettings* out, bool* unsupported) {
    if (unsupported) *unsupported = false;
    if (watermark.isEmpty()) {
        *out = default_annotation_settings();
        return true;
    }
    for (auto it = watermark.begin(); it != watermark.end(); ++it) {
        if (!allowed_watermark_key(it.key())) {
            if (unsupported) *unsupported = true;
            return false;
        }
    }
    const QJsonValue sourceValue = watermark.value(QStringLiteral("source"));
    if (sourceValue.isObject()) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (!sourceValue.isUndefined() && !sourceValue.isNull()) return false;
    const QJsonValue registeredValue = watermark.value(QStringLiteral("registered"));
    if (registeredValue.isObject()) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (!registeredValue.isUndefined() && !registeredValue.isNull()) return false;
    const QJsonValue outputsValue = watermark.value(QStringLiteral("outputs"));
    if (outputsValue.isObject() && !outputsValue.toObject().isEmpty()) {
        if (unsupported) *unsupported = true;
        return false;
    }
    bool hasOutputObject = false;
    QJsonObject outputObject;
    if (watermark.contains(QStringLiteral("output"))) {
        const QJsonValue value = watermark.value(QStringLiteral("output"));
        if (value.isObject()) {
            hasOutputObject = true;
            outputObject = value.toObject();
        } else if (!value.isNull()) {
            return false;
        }
    }
    bool outputTarget = false;
    if (watermark.contains(QStringLiteral("targets"))) {
        const QJsonValue value = watermark.value(QStringLiteral("targets"));
        if (!value.isArray()) return false;
        for (const QJsonValue& item : value.toArray()) {
            if (!item.isString()) return false;
            if (item.toString() == QStringLiteral("output")) {
                outputTarget = true;
            } else if (item.toString() == QStringLiteral("source")
                    || item.toString() == QStringLiteral("registered")) {
                if (unsupported) *unsupported = true;
                return false;
            } else {
                return false;
            }
        }
    }
    bool active = false;
    if (watermark.contains(QStringLiteral("enabled"))) {
        const QJsonValue value = watermark.value(QStringLiteral("enabled"));
        if (!value.isBool()) return false;
        active = value.toBool();
    } else if (hasOutputObject || outputTarget) {
        active = true;
    }
    if (active) {
        QJsonObject style = hasOutputObject ? outputObject : watermark;
        if (!hasOutputObject) {
            QJsonObject rootStyle;
            for (auto it = watermark.begin(); it != watermark.end(); ++it) {
                if (allowed_style_key(it.key())) rootStyle.insert(it.key(), it.value());
            }
            style = rootStyle;
        }
        AnnotationSettings parsed;
        if (!parse_active_style(style, &parsed, unsupported)) return false;
        *out = canonical_applied(parsed);
        return true;
    }
    AnnotationSettings draft = default_annotation_settings();
    draft.enabled = false;
    draft.text = watermark.value(QStringLiteral("text")).toString();
    if (draft.text.size() > kMaxAnnotationText) draft.text = draft.text.left(kMaxAnnotationText);
    if (has_control_chars(draft.text)) draft.text.clear();
    if (watermark.contains(QStringLiteral("position"))) {
        if (!watermark.value(QStringLiteral("position")).isString()) return false;
        draft.position = watermark.value(QStringLiteral("position")).toString();
        if (!valid_position(draft.position)) return false;
    }
    if (watermark.contains(QStringLiteral("font_family"))) {
        const QJsonValue value = watermark.value(QStringLiteral("font_family"));
        if (!value.isString() && !value.isNull()) return false;
        draft.fontFamily = value.isString() ? value.toString().trimmed() : QString();
        if (!valid_font_family(draft.fontFamily)) return false;
    }
    if (watermark.contains(QStringLiteral("custom_x"))) {
        if (!parse_double_value(watermark.value(QStringLiteral("custom_x")), &draft.customX)
                || draft.customX < 0.0 || draft.customX > 1.0) {
            return false;
        }
    }
    if (watermark.contains(QStringLiteral("custom_y"))) {
        if (!parse_double_value(watermark.value(QStringLiteral("custom_y")), &draft.customY)
                || draft.customY < 0.0 || draft.customY > 1.0) {
            return false;
        }
    }
    draft.color = watermark.value(QStringLiteral("color")).toString(draft.color);
    if (!valid_color(draft.color)) draft.color = QStringLiteral("white");
    if (watermark.contains(QStringLiteral("mode"))) {
        const QString mode = watermark.value(QStringLiteral("mode")).toString();
        if (valid_mode(mode)) draft.mode = mode;
    }
    if (watermark.contains(QStringLiteral("angle"))) {
        double angle = 0.0;
        if (parse_double_value(watermark.value(QStringLiteral("angle")), &angle)) {
            draft.angle = std::clamp(angle, kMinAnnotationAngle, kMaxAnnotationAngle);
        }
    }
    if (watermark.contains(QStringLiteral("density"))) {
        const QString density = watermark.value(QStringLiteral("density")).toString();
        if (valid_density(density)) draft.density = density;
    }
    if (!annotation_macro_text_supported(draft.text, draft.mode)) draft.text.clear();
    double opacity = 0.28;
    if (parse_double_value(watermark.value(QStringLiteral("opacity")), &opacity)) {
        draft.opacity = std::clamp(opacity, kMinAnnotationOpacity, kMaxAnnotationOpacity);
    }
    double size = 3.5;
    if (parse_double_value(watermark.value(QStringLiteral("size_percent")), &size)) {
        draft.sizePercent = std::clamp(size, kMinAnnotationSize, kMaxAnnotationSize);
    }
    *out = canonical_applied(draft);
    return true;
}

QPointF annotation_position_for(const QRectF& bounds, const QString& position,
                                const QRectF& targetRect,
                                double customX = 0.95, double customY = 0.95) {
    const double width = targetRect.width();
    const double height = targetRect.height();
    const double margin = std::max(8.0, std::round(std::min(width, height) * 0.03));
    const double maxLeft = std::max(0.0, width - bounds.width());
    const double maxTop = std::max(0.0, height - bounds.height());
    double left = 0.0;
    double top = 0.0;
    if (position == QStringLiteral("bottom_left")) {
        left = margin;
        top = height - margin - bounds.height();
    } else if (position == QStringLiteral("top_right")) {
        left = width - margin - bounds.width();
        top = margin;
    } else if (position == QStringLiteral("top_left")) {
        left = margin;
        top = margin;
    } else if (position == QStringLiteral("center")) {
        left = maxLeft / 2.0;
        top = maxTop / 2.0;
    } else if (position == QStringLiteral("custom")) {
        left = customX * maxLeft;
        top = customY * maxTop;
    } else {
        left = width - margin - bounds.width();
        top = height - margin - bounds.height();
    }
    return QPointF(std::clamp(left, 0.0, maxLeft), std::clamp(top, 0.0, maxTop));
}

bool g_annotation_smoke_failed = false;

void smoke_fail(const QString& message) {
    g_annotation_smoke_failed = true;
    std::fprintf(stderr, "smoke: annotation failed: %s\n", qPrintable(message));
    QCoreApplication::exit(2);
}

QByteArray read_file_bytes(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return file.readAll();
}

}  // namespace

AnnotationSettings default_annotation_settings() { return AnnotationSettings{}; }

AnnotationSettings normalized_annotation_settings(const AnnotationSettings& settings) {
    AnnotationSettings out = settings;
    out.text = out.text.left(kMaxAnnotationText);
    if (out.text.trimmed().isEmpty()) out.text.clear();
    if (!valid_position(out.position)) out.position = QStringLiteral("bottom_right");
    if (!valid_color(out.color)) out.color = QStringLiteral("white");
    if (!valid_mode(out.mode)) out.mode = QStringLiteral("single");
    if (!valid_density(out.density)) out.density = QStringLiteral("standard");
    if (!std::isfinite(out.opacity)) out.opacity = 0.28;
    if (!std::isfinite(out.sizePercent)) out.sizePercent = 3.5;
    if (!std::isfinite(out.angle)) out.angle = 0.0;
    out.opacity = std::clamp(out.opacity, kMinAnnotationOpacity, kMaxAnnotationOpacity);
    out.sizePercent = std::clamp(out.sizePercent, kMinAnnotationSize, kMaxAnnotationSize);
    out.angle = std::clamp(out.angle, kMinAnnotationAngle, kMaxAnnotationAngle);
    out.fontFamily = out.fontFamily.trimmed();
    if (!valid_font_family(out.fontFamily)) out.fontFamily.clear();
    if (!std::isfinite(out.customX)) out.customX = 0.95;
    if (!std::isfinite(out.customY)) out.customY = 0.95;
    out.customX = std::clamp(out.customX, 0.0, 1.0);
    out.customY = std::clamp(out.customY, 0.0, 1.0);
    return out;
}

bool same_annotation_settings(const AnnotationSettings& a, const AnnotationSettings& b) {
    return a.enabled == b.enabled && a.text == b.text && a.position == b.position
        && a.opacity == b.opacity && a.sizePercent == b.sizePercent && a.color == b.color
        && a.mode == b.mode && a.angle == b.angle && a.density == b.density
        && a.fontFamily == b.fontFamily && a.customX == b.customX && a.customY == b.customY;
}

bool annotation_active(const AnnotationSettings& settings) {
    return settings.enabled && !settings.text.trimmed().isEmpty()
        && valid_position(settings.position) && valid_color(settings.color)
        && valid_mode(settings.mode) && valid_density(settings.density)
        && annotation_macro_text_supported(settings.text, settings.mode)
        && std::isfinite(settings.angle) && settings.angle >= kMinAnnotationAngle
        && settings.angle <= kMaxAnnotationAngle
        && valid_font_family(settings.fontFamily)
        && std::isfinite(settings.customX) && settings.customX >= 0.0 && settings.customX <= 1.0
        && std::isfinite(settings.customY) && settings.customY >= 0.0 && settings.customY <= 1.0;
}

void paint_annotation_overlay(
        QPainter& painter,
        const QRectF& targetRect,
        const AnnotationSettings& settings) {
    if (!annotation_active(settings) || targetRect.width() <= 0.0 || targetRect.height() <= 0.0) {
        return;
    }
    const AnnotationSettings cfg = normalized_annotation_settings(settings);
    const double minEdge = std::min(targetRect.width(), targetRect.height());
    const int fontPx = std::max(6, static_cast<int>(std::round(minEdge * cfg.sizePercent / 100.0)));
    QFont font;
    if (!cfg.fontFamily.isEmpty()) font.setFamily(cfg.fontFamily);
    font.setPixelSize(fontPx);
    font.setStyleStrategy(QFont::PreferAntialias);
    QPainterPath path;
    path.addText(0.0, 0.0, font, cfg.text);
    const QRectF bounds = path.boundingRect();
    if (bounds.width() <= 0.0 || bounds.height() <= 0.0) return;
    const bool whiteInk = cfg.color != QStringLiteral("black");
    const QColor ink = whiteInk ? QColor(255, 255, 255) : QColor(0, 0, 0);
    const QColor edge = whiteInk ? QColor(0, 0, 0) : QColor(255, 255, 255);
    const QPen edgePen(edge, std::max(1.0, std::round(fontPx * 0.07)),
                       Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
    painter.save();
    painter.setClipRect(targetRect);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setOpacity(cfg.opacity);
    painter.setBrush(Qt::NoBrush);
    painter.setPen(edgePen);
    if (cfg.mode == QStringLiteral("single") && cfg.angle == 0.0) {
        // Legacy single-position path: keep the exact prior geometry/bytes.
        const QPointF topLeft = annotation_position_for(
            bounds, cfg.position, targetRect, cfg.customX, cfg.customY);
        const QPainterPath placed = path.translated(
            targetRect.left() + topLeft.x() - bounds.left(),
            targetRect.top() + topLeft.y() - bounds.top());
        painter.drawPath(placed);
        painter.setPen(Qt::NoPen);
        painter.setBrush(ink);
        painter.drawPath(placed);
        painter.restore();
        return;
    }
    QPainterPath local = path.translated(-bounds.left(), -bounds.top());
    if (cfg.angle != 0.0) {
        QTransform rotation;
        rotation.rotate(cfg.angle);
        local = rotation.map(local);
        const QRectF rotated = local.boundingRect();
        local = local.translated(-rotated.left(), -rotated.top());
    }
    const QRectF stampBounds = local.boundingRect();
    if (stampBounds.width() <= 0.0 || stampBounds.height() <= 0.0) {
        painter.restore();
        return;
    }
    auto drawStamp = [&](const QPointF& topLeft) {
        const QPainterPath placed = local.translated(topLeft.x(), topLeft.y());
        painter.setPen(edgePen);
        painter.setBrush(Qt::NoBrush);
        painter.drawPath(placed);
        painter.setPen(Qt::NoPen);
        painter.setBrush(ink);
        painter.drawPath(placed);
    };
    if (cfg.mode == QStringLiteral("single")) {
        const QPointF topLeft = annotation_position_for(
            stampBounds, cfg.position, targetRect, cfg.customX, cfg.customY);
        drawStamp(QPointF(targetRect.left() + topLeft.x(), targetRect.top() + topLeft.y()));
        painter.restore();
        return;
    }
    const double gap = density_gap(cfg.density);
    const double stampW = stampBounds.width();
    const double stampH = stampBounds.height();
    const double rowPitch = std::max(stampH + 0.5, stampH * gap);
    const double colPitch = std::max(stampW + 0.5, stampW * gap);
    const double rad = cfg.angle * 3.14159265358979323846 / 180.0;
    const double ux = std::cos(rad), uy = std::sin(rad);
    const double vx = -std::sin(rad), vy = std::cos(rad);
    const double w = targetRect.width();
    const double h = targetRect.height();
    const double radius = 0.5 * std::hypot(w, h);
    const int nRows = static_cast<int>(std::ceil((radius + stampH) / rowPitch));
    const int nCols = static_cast<int>(std::ceil((radius + stampW) / colPitch));
    if (static_cast<long long>(2 * nRows + 1) * (2 * nCols + 1) > kMaxAnnotationCells) {
        painter.restore();
        return;
    }
    const double cx = targetRect.center().x();
    const double cy = targetRect.center().y();
    painter.setPen(edgePen);
    painter.setBrush(Qt::NoBrush);
    for (int row = -nRows; row <= nRows; ++row) {
        for (int col = -nCols; col <= nCols; ++col) {
            const double offsetCol = col + (row & 1) * 0.5;
            const double cellX = cx + offsetCol * colPitch * ux + row * rowPitch * vx;
            const double cellY = cy + offsetCol * colPitch * uy + row * rowPitch * vy;
            const QRectF stampRect(cellX - stampW / 2.0, cellY - stampH / 2.0, stampW, stampH);
            if (!stampRect.intersects(targetRect)) continue;
            const QPainterPath placed = local.translated(stampRect.left(), stampRect.top());
            painter.drawPath(placed);
        }
    }
    painter.setPen(Qt::NoPen);
    painter.setBrush(ink);
    for (int row = -nRows; row <= nRows; ++row) {
        for (int col = -nCols; col <= nCols; ++col) {
            const double offsetCol = col + (row & 1) * 0.5;
            const double cellX = cx + offsetCol * colPitch * ux + row * rowPitch * vx;
            const double cellY = cy + offsetCol * colPitch * uy + row * rowPitch * vy;
            const QRectF stampRect(cellX - stampW / 2.0, cellY - stampH / 2.0, stampW, stampH);
            if (!stampRect.intersects(targetRect)) continue;
            painter.drawPath(local.translated(stampRect.left(), stampRect.top()));
        }
    }
    painter.restore();
}

QImage apply_annotation_overlay(QImage image, const AnnotationSettings& settings) {
    if (image.isNull() || !annotation_active(settings)) return image;
    if (image.format() != QImage::Format_ARGB32) {
        image = image.convertToFormat(QImage::Format_ARGB32);
    }
    image.detach();
    QPainter painter(&image);
    paint_annotation_overlay(painter, QRectF(image.rect()), settings);
    painter.end();
    return image;
}

bool write_annotated_image(
        const QImage& image,
        const QString& path,
        const QString& format,
        int quality,
        double calibrationUmPerPixel) {
    if (image.isNull() || path.trimmed().isEmpty()) return false;
    QString effective = format.trimmed().toLower();
    if (effective.isEmpty()) effective = QFileInfo(path).suffix().toLower();
    if (effective == QStringLiteral("jpg")) effective = QStringLiteral("jpeg");
    if (effective == QStringLiteral("tiff")) effective = QStringLiteral("tif");
    QImage rgb = image.convertToFormat(QImage::Format_RGB888);
    if (rgb.isNull()) return false;
    if (effective == QStringLiteral("psd")) {
        return write_psd_rgb(rgb, path, QFileInfo(path).completeBaseName());
    }
    if (effective == QStringLiteral("tif")) {
        if (rgb.width() <= 0 || rgb.height() <= 0) return false;
        if (std::isfinite(calibrationUmPerPixel) && calibrationUmPerPixel > 0.0) {
            try {
                openfocus::native_cli::write_rgb_tiff_atomic(
                    QFileInfo(path).absoluteFilePath().toUtf8().toStdString(),
                    rgb.constBits(),
                    static_cast<uint32_t>(rgb.width()),
                    static_cast<uint32_t>(rgb.height()),
                    8u,
                    std::string("OpenFocus ") + OPENFOCUS_NATIVE_VERSION,
                    static_cast<size_t>(rgb.bytesPerLine()),
                    calibrationUmPerPixel);
                return true;
            } catch (...) {
                return false;
            }
        }
        of_image_buffer_t buffer{};
        buffer.width = static_cast<uint32_t>(rgb.width());
        buffer.height = static_cast<uint32_t>(rgb.height());
        buffer.channels = 3;
        buffer.bits_per_sample = 8;
        buffer.row_stride_bytes = static_cast<size_t>(rgb.bytesPerLine());
        buffer.data = rgb.bits();
        const QByteArray utf8 = QFileInfo(path).absoluteFilePath().toUtf8();
        return of_image_buffer_write_tiff(&buffer, utf8.constData()) == OF_STATUS_OK;
    }
    if (effective != QStringLiteral("png") && effective != QStringLiteral("jpeg")
            && effective != QStringLiteral("bmp") && effective != QStringLiteral("webp")) {
        return false;
    }
    if (!QImageWriter::supportedImageFormats().contains(effective.toUtf8())) return false;
    QSaveFile file(QFileInfo(path).absoluteFilePath());
    if (!file.open(QIODevice::WriteOnly)) return false;
    QImageWriter writer(&file, effective.toUtf8());
    writer.setQuality(std::clamp(quality, 1, 100));
    if (!writer.write(rgb)) {
        file.cancelWriting();
        return false;
    }
    return file.commit();
}

QImage session_output_image(
        of_session_t* session,
        int width,
        int height,
        bool cropped,
        int cropX,
        int cropY,
        int cropW,
        int cropH,
        QString* error) {
    if (!session) {
        if (error) *error = QStringLiteral("Native session unavailable.");
        return {};
    }
    const int w = cropped ? cropW : width;
    const int h = cropped ? cropH : height;
    if (w <= 0 || h <= 0) {
        if (error) *error = QStringLiteral("Output dimensions are not supported by the native GUI.");
        return {};
    }
    QImage image(w, h, QImage::Format_ARGB32);
    if (image.isNull()) {
        if (error) *error = QStringLiteral("Out of memory rendering the full-resolution output.");
        return {};
    }
    of_viewport_spec_t vp{};
    vp.struct_size = static_cast<uint32_t>(sizeof(vp));
    vp.interp = OF_INTERP_NEAREST;
    vp.src_x = cropped ? static_cast<double>(cropX) : 0.0;
    vp.src_y = cropped ? static_cast<double>(cropY) : 0.0;
    vp.zoom = 1.0;
    vp.bg_color = {0, 0, 0, 255};
    if (of_session_render_output_viewport_bgra(
            session, image.bits(), w, h, image.bytesPerLine(), &vp, 0) != OF_STATUS_OK) {
        if (error) *error = last_error_text();
        return {};
    }
    return image;
}

class AnnotationDialog final : public QDialog {
public:
    using PreviewCallback = std::function<void(const AnnotationSettings&)>;
    using ApplyCallback = std::function<void(const AnnotationSettings&)>;

    explicit AnnotationDialog(QWidget* parent)
        : QDialog(parent) {
        setWindowTitle(QStringLiteral("Text Watermark"));
        setModal(false);
        setMinimumWidth(440);
        auto* layout = new QVBoxLayout(this);
        auto* form = new QFormLayout();
        m_enabled = new QCheckBox(QStringLiteral("Enable text watermark"), this);
        m_enabled->setObjectName(QStringLiteral("annotationEnabled"));
        layout->addWidget(m_enabled);
        m_text = new QLineEdit(this);
        m_text->setMaxLength(kMaxAnnotationText);
        m_text->setPlaceholderText(QStringLiteral("Watermark text"));
        m_text->setObjectName(QStringLiteral("annotationText"));
        form->addRow(QStringLiteral("Text"), m_text);
        m_fontFamily = new QLineEdit(this);
        m_fontFamily->setMaxLength(kMaxAnnotationFontFamily);
        m_fontFamily->setPlaceholderText(QStringLiteral("Qt default"));
        m_fontFamily->setToolTip(QStringLiteral(
            "Optional font family; empty uses the Qt default font with fallback."));
        m_fontFamily->setObjectName(QStringLiteral("annotationFontFamily"));
        form->addRow(QStringLiteral("Font family"), m_fontFamily);
        m_position = new QComboBox(this);
        m_position->setObjectName(QStringLiteral("annotationPosition"));
        const struct {
            const char* key;
            const char* label;
        } positions[] = {
            {"bottom_right", "Bottom Right"},
            {"bottom_left", "Bottom Left"},
            {"top_right", "Top Right"},
            {"top_left", "Top Left"},
            {"center", "Center"},
            {"custom", "Custom"},
        };
        for (const auto& item : positions) {
            m_position->addItem(QString::fromUtf8(item.label), QString::fromLatin1(item.key));
        }
        form->addRow(QStringLiteral("Position"), m_position);
        m_customX = new QDoubleSpinBox(this);
        m_customX->setRange(0.0, 1.0);
        m_customX->setDecimals(2);
        m_customX->setSingleStep(0.05);
        m_customX->setKeyboardTracking(false);
        m_customX->setToolTip(QStringLiteral(
            "Custom single-mode horizontal position: 0 is left, 1 is right."));
        m_customX->setObjectName(QStringLiteral("annotationCustomX"));
        form->addRow(QStringLiteral("Custom X"), m_customX);
        m_customY = new QDoubleSpinBox(this);
        m_customY->setRange(0.0, 1.0);
        m_customY->setDecimals(2);
        m_customY->setSingleStep(0.05);
        m_customY->setKeyboardTracking(false);
        m_customY->setToolTip(QStringLiteral(
            "Custom single-mode vertical position: 0 is top, 1 is bottom."));
        m_customY->setObjectName(QStringLiteral("annotationCustomY"));
        form->addRow(QStringLiteral("Custom Y"), m_customY);
        m_mode = new QComboBox(this);
        m_mode->setObjectName(QStringLiteral("annotationMode"));
        m_mode->addItem(QStringLiteral("Single"), QStringLiteral("single"));
        m_mode->addItem(QStringLiteral("Tiled"), QStringLiteral("tiled"));
        form->addRow(QStringLiteral("Mode"), m_mode);
        m_density = new QComboBox(this);
        m_density->setObjectName(QStringLiteral("annotationDensity"));
        m_density->addItem(QStringLiteral("Sparse"), QStringLiteral("sparse"));
        m_density->addItem(QStringLiteral("Standard"), QStringLiteral("standard"));
        m_density->addItem(QStringLiteral("Dense"), QStringLiteral("dense"));
        form->addRow(QStringLiteral("Density"), m_density);
        m_angle = new QDoubleSpinBox(this);
        m_angle->setRange(kMinAnnotationAngle, kMaxAnnotationAngle);
        m_angle->setDecimals(1);
        m_angle->setSingleStep(1.0);
        m_angle->setSuffix(QStringLiteral("°"));
        m_angle->setKeyboardTracking(false);
        m_angle->setObjectName(QStringLiteral("annotationAngle"));
        form->addRow(QStringLiteral("Angle"), m_angle);
        m_opacity = new QDoubleSpinBox(this);
        m_opacity->setRange(5.0, 90.0);
        m_opacity->setDecimals(0);
        m_opacity->setSingleStep(1.0);
        m_opacity->setSuffix(QStringLiteral("%"));
        m_opacity->setKeyboardTracking(false);
        m_opacity->setObjectName(QStringLiteral("annotationOpacity"));
        form->addRow(QStringLiteral("Opacity"), m_opacity);
        m_size = new QDoubleSpinBox(this);
        m_size->setRange(kMinAnnotationSize, kMaxAnnotationSize);
        m_size->setDecimals(1);
        m_size->setSingleStep(0.5);
        m_size->setSuffix(QStringLiteral(" %"));
        m_size->setKeyboardTracking(false);
        m_size->setObjectName(QStringLiteral("annotationSize"));
        form->addRow(QStringLiteral("Font size"), m_size);
        m_color = new QComboBox(this);
        m_color->setObjectName(QStringLiteral("annotationColor"));
        m_color->addItem(QStringLiteral("White"), QStringLiteral("white"));
        m_color->addItem(QStringLiteral("Black"), QStringLiteral("black"));
        form->addRow(QStringLiteral("Color"), m_color);
        layout->addLayout(form);
        m_status = new QLabel(this);
        m_status->setObjectName(QStringLiteral("mutedLabel"));
        layout->addWidget(m_status);
        auto* buttons = new QHBoxLayout();
        m_reset = new QPushButton(QStringLiteral("Reset"), this);
        m_reset->setToolTip(QStringLiteral(
            "Set the watermark to disabled defaults and restore unannotated exports."));
        connect(m_reset, &QPushButton::clicked, this, [this]() { resetAll(); });
        buttons->addWidget(m_reset);
        m_undo = new QPushButton(QStringLiteral("Undo"), this);
        m_undo->setToolTip(QStringLiteral("Undo the last watermark edit."));
        connect(m_undo, &QPushButton::clicked, this, [this]() { undoLast(); });
        buttons->addWidget(m_undo);
        buttons->addStretch(1);
        auto* cancelButton = new QPushButton(QStringLiteral("Cancel"), this);
        cancelButton->setToolTip(QStringLiteral(
            "Discard this dialog's watermark preview and restore the applied overlay."));
        connect(cancelButton, &QPushButton::clicked, this, [this]() { reject(); });
        buttons->addWidget(cancelButton);
        m_apply = new QPushButton(QStringLiteral("Apply"), this);
        m_apply->setObjectName(QStringLiteral("primary"));
        m_apply->setToolTip(QStringLiteral(
            "Keep the current live preview as the applied watermark overlay."));
        connect(m_apply, &QPushButton::clicked, this, [this]() {
            if (m_invalidMacro || !annotation_macro_text_supported(m_pending.text, m_pending.mode)) {
                return;
            }
            if (m_applyCallback) m_applyCallback(m_pending);
            accept();
        });
        buttons->addWidget(m_apply);
        layout->addLayout(buttons);
        connect(m_enabled, &QCheckBox::toggled, this, [this](bool) { previewChanged(); });
        connect(m_text, &QLineEdit::textChanged, this, [this](const QString&) { previewChanged(); });
        connect(m_fontFamily, &QLineEdit::textChanged, this, [this](const QString&) { previewChanged(); });
        connect(m_position, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { previewChanged(); });
        connect(m_customX, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { previewChanged(); });
        connect(m_customY, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { previewChanged(); });
        connect(m_mode, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { previewChanged(); });
        connect(m_density, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { previewChanged(); });
        connect(m_angle, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { previewChanged(); });
        connect(m_opacity, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { previewChanged(); });
        connect(m_size, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { previewChanged(); });
        connect(m_color, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { previewChanged(); });
    }

    void setCallbacks(PreviewCallback onPreview, ApplyCallback onApply) {
        m_onPreview = std::move(onPreview);
        m_applyCallback = std::move(onApply);
    }

    void syncFrom(const AnnotationSettings& applied) {
        m_syncing = true;
        const AnnotationSettings cfg = normalized_annotation_settings(applied);
        m_enabled->setChecked(cfg.enabled);
        m_text->setText(cfg.text);
        m_fontFamily->setText(cfg.fontFamily);
        const int positionIndex = m_position->findData(cfg.position);
        m_position->setCurrentIndex(positionIndex >= 0 ? positionIndex : 0);
        const int modeIndex = m_mode->findData(cfg.mode);
        m_mode->setCurrentIndex(modeIndex >= 0 ? modeIndex : 0);
        const int densityIndex = m_density->findData(cfg.density);
        m_density->setCurrentIndex(densityIndex >= 0 ? densityIndex : 1);
        m_angle->setValue(cfg.angle);
        m_opacity->setValue(std::round(cfg.opacity * 100.0));
        m_size->setValue(cfg.sizePercent);
        m_customX->setValue(cfg.customX);
        m_customY->setValue(cfg.customY);
        const int colorIndex = m_color->findData(cfg.color);
        m_color->setCurrentIndex(colorIndex >= 0 ? colorIndex : 0);
        updateCustomFields();
        m_syncing = false;
        m_pending = cfg;
        m_baseline = cfg;
        m_history.clear();
        m_invalidMacro = false;
        updateButtons();
    }

    void reject() override {
        if (m_onPreview) m_onPreview(m_baseline);
        m_pending = m_baseline;
        m_syncing = true;
        setControls(m_baseline);
        m_syncing = false;
        m_invalidMacro = false;
        updateButtons();
        QDialog::reject();
    }

private:
    AnnotationSettings controlsValue() const {
        AnnotationSettings out;
        out.enabled = m_enabled->isChecked();
        out.text = m_text->text();
        out.fontFamily = m_fontFamily->text();
        out.customX = m_customX->value();
        out.customY = m_customY->value();
        out.position = m_position->currentData().toString();
        out.opacity = m_opacity->value() / 100.0;
        out.sizePercent = m_size->value();
        out.color = m_color->currentData().toString();
        out.mode = m_mode->currentData().toString();
        out.density = m_density->currentData().toString();
        out.angle = m_angle->value();
        return normalized_annotation_settings(out);
    }

    void setControls(const AnnotationSettings& settings) {
        const AnnotationSettings cfg = normalized_annotation_settings(settings);
        m_enabled->setChecked(cfg.enabled);
        m_text->setText(cfg.text);
        m_fontFamily->setText(cfg.fontFamily);
        const int positionIndex = m_position->findData(cfg.position);
        m_position->setCurrentIndex(positionIndex >= 0 ? positionIndex : 0);
        const int modeIndex = m_mode->findData(cfg.mode);
        m_mode->setCurrentIndex(modeIndex >= 0 ? modeIndex : 0);
        const int densityIndex = m_density->findData(cfg.density);
        m_density->setCurrentIndex(densityIndex >= 0 ? densityIndex : 1);
        m_angle->setValue(cfg.angle);
        m_opacity->setValue(std::round(cfg.opacity * 100.0));
        m_size->setValue(cfg.sizePercent);
        m_customX->setValue(cfg.customX);
        m_customY->setValue(cfg.customY);
        const int colorIndex = m_color->findData(cfg.color);
        m_color->setCurrentIndex(colorIndex >= 0 ? colorIndex : 0);
        updateCustomFields();
        m_invalidMacro = false;
    }

    void updateCustomFields() {
        const bool custom = m_position->currentData().toString() == QStringLiteral("custom");
        m_customX->setEnabled(custom);
        m_customY->setEnabled(custom);
    }

    void pushHistory(const AnnotationSettings& value) {
        m_history.append(value);
        while (m_history.size() > kMaxAnnotationUndo) m_history.removeFirst();
    }

    void previewChanged() {
        if (m_syncing) return;
        updateCustomFields();
        const AnnotationSettings next = controlsValue();
        if (!annotation_macro_text_supported(next.text, next.mode)) {
            if (!m_invalidMacro) {
                m_invalidMacro = true;
                updateButtons();
            }
            return;
        }
        if (m_invalidMacro) {
            m_invalidMacro = false;
            if (same_annotation_settings(next, m_pending)) {
                updateButtons();
                return;
            }
        }
        if (same_annotation_settings(next, m_pending)) return;
        pushHistory(m_pending);
        m_pending = next;
        if (m_onPreview) m_onPreview(m_pending);
        updateButtons();
    }

    void resetAll() {
        const AnnotationSettings defaults = default_annotation_settings();
        if (same_annotation_settings(m_pending, defaults)) {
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
        const AnnotationSettings defaults = default_annotation_settings();
        const bool macroInvalid = m_invalidMacro
            || !annotation_macro_text_supported(m_pending.text, m_pending.mode);
        m_reset->setEnabled(!same_annotation_settings(m_pending, defaults) || !m_history.isEmpty());
        m_undo->setEnabled(!m_history.isEmpty());
        if (m_apply) m_apply->setEnabled(!macroInvalid);
        if (macroInvalid) {
            set_localized_text(m_status,
                QStringLiteral("Unsupported watermark macro — use lowercase {token} names."));
        } else if (!m_pending.enabled) {
            set_localized_text(m_status, QStringLiteral("Identity — no watermark overlay"));
        } else if (m_pending.text.trimmed().isEmpty()) {
            set_localized_text(m_status, QStringLiteral("Enter watermark text to enable overlay."));
        } else {
            set_localized_text(m_status, QStringLiteral("Preview active — overlay applies to exports"));
        }
    }

    PreviewCallback m_onPreview;
    ApplyCallback m_applyCallback;
    QCheckBox* m_enabled = nullptr;
    QLineEdit* m_text = nullptr;
    QLineEdit* m_fontFamily = nullptr;
    QComboBox* m_position = nullptr;
    QDoubleSpinBox* m_customX = nullptr;
    QDoubleSpinBox* m_customY = nullptr;
    QComboBox* m_mode = nullptr;
    QComboBox* m_density = nullptr;
    QDoubleSpinBox* m_angle = nullptr;
    QDoubleSpinBox* m_opacity = nullptr;
    QDoubleSpinBox* m_size = nullptr;
    QComboBox* m_color = nullptr;
    QLabel* m_status = nullptr;
    QPushButton* m_reset = nullptr;
    QPushButton* m_undo = nullptr;
    QPushButton* m_apply = nullptr;
    QList<AnnotationSettings> m_history;
    AnnotationSettings m_pending;
    AnnotationSettings m_baseline;
    bool m_syncing = false;
    bool m_invalidMacro = false;
};

namespace {

QPointer<QObject> g_controller;

class AnnotationController final : public QObject {
public:
    explicit AnnotationController(QWidget* parent)
        : QObject(parent), m_parent(parent) {
        g_controller = this;
        apply_to_canvas(m_parent, m_applied, &m_context);
    }

    ~AnnotationController() override {
        if (g_controller == this) g_controller = nullptr;
    }

    AnnotationSettings settings() const { return m_applied; }
    AnnotationMacroContext macroContext() const { return m_context; }
    void setMacroContext(const AnnotationMacroContext& context) {
        m_context = context;
        apply_to_canvas(m_parent, m_applied, &m_context);
    }

    void addToMenu(QMenu* menu) {
        if (!menu) return;
        QAction* action = new QAction(QStringLiteral("Text &Watermark..."), this);
        action->setToolTip(QStringLiteral(
            "Add a text watermark/caption overlay to exported output with live preview."));
        connect(action, &QAction::triggered, this, [this]() { openDialog(); });
        menu->addAction(action);
        m_resetAction = new QAction(QStringLiteral("Reset Text &Watermark"), this);
        m_resetAction->setToolTip(QStringLiteral(
            "Disable the text watermark and restore unannotated output."));
        connect(m_resetAction, &QAction::triggered, this, [this]() { reset(); });
        menu->addAction(m_resetAction);
        updateResetAction();
    }

    void setSettings(const AnnotationSettings& settings) {
        m_applied = canonical_applied(settings);
        apply_to_canvas(m_parent, m_applied, &m_context);
        updateResetAction();
        if (m_dialog && m_dialog->isVisible()) {
            static_cast<AnnotationDialog*>(m_dialog.data())->syncFrom(m_applied);
        }
    }

    void openDialog() {
        if (!m_dialog) {
            auto* dialog = new AnnotationDialog(m_parent);
            dialog->setCallbacks(
                [this](const AnnotationSettings& value) { preview(value); },
                [this](const AnnotationSettings& value) { commit(value); });
            connect(dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
            m_dialog = dialog;
        }
        auto* dialog = static_cast<AnnotationDialog*>(m_dialog.data());
        dialog->syncFrom(m_applied);
        dialog->show();
        dialog->raise();
        dialog->activateWindow();
    }

    void reset() { setSettings(default_annotation_settings()); }

private:
    void preview(const AnnotationSettings& settings) {
        apply_to_canvas(m_parent, normalized_annotation_settings(settings), &m_context);
    }

    void commit(const AnnotationSettings& settings) {
        m_applied = canonical_applied(settings);
        apply_to_canvas(m_parent, m_applied, &m_context);
        updateResetAction();
    }

    void updateResetAction() {
        if (m_resetAction) {
            m_resetAction->setEnabled(!same_annotation_settings(m_applied, default_annotation_settings()));
        }
    }

    QWidget* m_parent = nullptr;
    AnnotationSettings m_applied;
    AnnotationMacroContext m_context;
    QPointer<QDialog> m_dialog;
    QAction* m_resetAction = nullptr;
};

AnnotationController* active_controller(const QWidget* parent) {
    Q_UNUSED(parent);
    return static_cast<AnnotationController*>(g_controller.data());
}

}  // namespace

void install_annotation_controls(QWidget* parent, QMenu* menu) {
    if (!parent || !menu || !g_controller.isNull()) return;
    auto* controller = new AnnotationController(parent);
    controller->addToMenu(menu);
}

AnnotationSettings annotation_snapshot(const QWidget* parent) {
    const AnnotationController* controller = active_controller(parent);
    return controller ? controller->settings() : default_annotation_settings();
}

AnnotationMacroContext annotation_macro_context(const QWidget* parent) {
    const AnnotationController* controller = active_controller(parent);
    return controller ? controller->macroContext() : AnnotationMacroContext{};
}

AnnotationSettings annotation_resolved_snapshot(const QWidget* parent) {
    return resolved_annotation_settings(annotation_snapshot(parent), annotation_macro_context(parent));
}

bool annotation_is_active(const QWidget* parent) {
    return annotation_active(annotation_snapshot(parent));
}

void set_annotation_settings(QWidget* parent, const AnnotationSettings& settings) {
    if (AnnotationController* controller = active_controller(parent)) {
        controller->setSettings(settings);
    } else {
        apply_to_canvas(parent, canonical_applied(settings));
    }
}

void set_annotation_macro_context(QWidget* parent, const AnnotationMacroContext& context) {
    if (AnnotationController* controller = active_controller(parent)) {
        controller->setMacroContext(context);
    } else if (parent) {
        if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
            canvas->setAnnotationMacroContext(context);
        }
    }
}

QString annotation_preference_string(const QWidget* parent) {
    const AnnotationSettings settings = annotation_snapshot(parent);
    return QString::fromUtf8(
        QJsonDocument(preference_to_json(settings)).toJson(QJsonDocument::Compact));
}

void restore_annotation_preference(QWidget* parent, const QString& value) {
    if (value.trimmed().isEmpty()) return;
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(value.toUtf8(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) return;
    bool valid = false;
    const AnnotationSettings settings = preference_from_json(doc.object(), &valid);
    if (!valid) return;
    set_annotation_settings(parent, settings);
}

void store_annotation_project_settings(QWidget* parent, QJsonObject* settings) {
    if (!settings) return;
    const AnnotationSettings applied = canonical_applied(annotation_snapshot(parent));
    const QJsonObject style = style_to_project_json(applied);
    QJsonObject watermark = style;
    watermark.insert(QStringLiteral("enabled"), applied.enabled);
    QJsonArray targets;
    if (applied.enabled) targets.append(QStringLiteral("output"));
    watermark.insert(QStringLiteral("targets"), targets);
    watermark.insert(QStringLiteral("source"), QJsonValue::Null);
    watermark.insert(QStringLiteral("registered"), QJsonValue::Null);
    if (applied.enabled) {
        watermark.insert(QStringLiteral("output"), style);
    } else {
        watermark.insert(QStringLiteral("output"), QJsonValue::Null);
    }
    settings->insert(QStringLiteral("watermark"), watermark);
}

bool parse_annotation_project_settings(const QJsonObject& watermark, AnnotationSettings* out,
                                      bool* unsupported) {
    return parse_watermark_project(watermark, out, unsupported);
}

bool restore_annotation_project_settings(QWidget* parent, const QJsonObject& watermark) {
    AnnotationSettings parsed;
    bool unsupported = false;
    if (!parse_annotation_project_settings(watermark, &parsed, &unsupported)) return false;
    set_annotation_settings(parent, parsed);
    return true;
}

void run_annotation_smoke_impl(
        QWidget* parent,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath) {
    auto fail = [](const QString& message) {
        smoke_fail(message);
    };
    AnnotationController* controller = active_controller(parent);
    if (!parent || !controller || !exportFn) {
        fail(QStringLiteral("annotation controls were not installed"));
        return;
    }
    const AnnotationSettings original = controller->settings();
    auto safe_remove = [&](const QString& path) { QFile::remove(path); };
    const QStringList suffixes = {QStringLiteral("png"), QStringLiteral("tif"), QStringLiteral("jpg")};
    for (const QString& suffix : suffixes) {
        safe_remove(basePath + QStringLiteral(".off.") + suffix);
        safe_remove(basePath + QStringLiteral(".on.") + suffix);
        safe_remove(basePath + QStringLiteral(".off2.") + suffix);
    }
    safe_remove(basePath + QStringLiteral(".ini"));

    auto image_differs = [](const QImage& a, const QImage& b) {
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
    };

    set_annotation_settings(parent, default_annotation_settings());
    QList<QByteArray> baselineBytes;
    for (const QString& suffix : suffixes) {
        const QString path = basePath + QStringLiteral(".off.") + suffix;
        if (!exportFn(path)) {
            fail(QStringLiteral("baseline export failed for ") + suffix);
            set_annotation_settings(parent, original);
            return;
        }
        const QByteArray bytes = read_file_bytes(path);
        if (bytes.isEmpty()) {
            fail(QStringLiteral("baseline export produced empty bytes for ") + suffix);
            set_annotation_settings(parent, original);
            return;
        }
        baselineBytes.append(bytes);
    }

    AnnotationSettings test;
    test.enabled = true;
    test.text = QStringLiteral("OF Smoke");
    test.position = QStringLiteral("bottom_right");
    test.opacity = 0.85;
    test.sizePercent = 12.0;
    test.color = QStringLiteral("white");
    set_annotation_settings(parent, test);
    if (!same_annotation_settings(annotation_snapshot(parent), canonical_applied(test))) {
        fail(QStringLiteral("enabled watermark settings did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }

    for (int i = 0; i < suffixes.size(); ++i) {
        const QString suffix = suffixes.at(i);
        const QString onPath = basePath + QStringLiteral(".on.") + suffix;
        const QString offPath = basePath + QStringLiteral(".off.") + suffix;
        set_annotation_settings(parent, test);
        if (!exportFn(onPath)) {
            fail(QStringLiteral("annotated export failed for ") + suffix);
            set_annotation_settings(parent, original);
            return;
        }
        const QByteArray onBytes = read_file_bytes(onPath);
        if (onBytes.isEmpty() || onBytes == baselineBytes.at(i)) {
            fail(QStringLiteral("watermark did not change output for ") + suffix);
            set_annotation_settings(parent, original);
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
                fail(QStringLiteral("annotated TIFF dimensions or bit depth mismatch"));
                set_annotation_settings(parent, original);
                return;
            }
        } else {
            QImageReader offReader(offPath);
            QImageReader onReader(onPath);
            const QImage offImage = offReader.read();
            const QImage onImage = onReader.read();
            if (offImage.isNull() || onImage.isNull() || offImage.size() != onImage.size()
                    || !image_differs(offImage, onImage)) {
                fail(QStringLiteral("annotated image did not visibly change pixels for ") + suffix);
                set_annotation_settings(parent, original);
                return;
            }
        }
        set_annotation_settings(parent, default_annotation_settings());
        const QString off2Path = basePath + QStringLiteral(".off2.") + suffix;
        if (!exportFn(off2Path)) {
            fail(QStringLiteral("disable export failed for ") + suffix);
            set_annotation_settings(parent, original);
            return;
        }
        const QByteArray off2Bytes = read_file_bytes(off2Path);
        safe_remove(off2Path);
        if (off2Bytes != baselineBytes.at(i)) {
            fail(QStringLiteral("disabling watermark did not restore exact bytes for ") + suffix);
            set_annotation_settings(parent, original);
            return;
        }
    }

    set_annotation_settings(parent, test);
    const QString preference = annotation_preference_string(parent);
    if (preference.isEmpty()) {
        fail(QStringLiteral("annotation preference serialization failed"));
        set_annotation_settings(parent, original);
        return;
    }
    const QString iniPath = basePath + QStringLiteral(".ini");
    QFile::remove(iniPath);
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        settings.setValue(QStringLiteral("native-gui/annotation"), preference);
        settings.sync();
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_annotation_settings(parent, default_annotation_settings());
        restore_annotation_preference(parent, settings.value(QStringLiteral("native-gui/annotation")).toString());
        if (!same_annotation_settings(annotation_snapshot(parent), canonical_applied(test))) {
            fail(QStringLiteral("annotation preference did not roundtrip through QSettings"));
            QFile::remove(iniPath);
            set_annotation_settings(parent, original);
            return;
        }
    }
    QFile::remove(iniPath);

    {
        const QString legacy = QStringLiteral(
            "{\"enabled\":true,\"text\":\"Legacy\",\"position\":\"bottom_right\","
            "\"opacity\":0.28,\"size_percent\":3.5,\"color\":\"white\"}");
        set_annotation_settings(parent, default_annotation_settings());
        restore_annotation_preference(parent, legacy);
        const AnnotationSettings restored = annotation_snapshot(parent);
        if (!restored.enabled || restored.text != QStringLiteral("Legacy")
                || restored.mode != QStringLiteral("single") || restored.angle != 0.0
                || restored.density != QStringLiteral("standard")
                || !restored.fontFamily.isEmpty()
                || restored.customX != 0.95 || restored.customY != 0.95) {
            fail(QStringLiteral("legacy QSettings annotation defaults were not preserved"));
            set_annotation_settings(parent, original);
            return;
        }
    }

    set_annotation_settings(parent, test);
    QJsonObject projectSettings;
    store_annotation_project_settings(parent, &projectSettings);
    const QJsonObject watermark = projectSettings.value(QStringLiteral("watermark")).toObject();
    if (watermark.isEmpty() || watermark.value(QStringLiteral("mode")).toString() != QStringLiteral("single")
            || !watermark.value(QStringLiteral("output")).isObject()) {
        fail(QStringLiteral("annotation project watermark serialization failed"));
        set_annotation_settings(parent, original);
        return;
    }
    set_annotation_settings(parent, default_annotation_settings());
    if (!restore_annotation_project_settings(parent, watermark)
            || !same_annotation_settings(annotation_snapshot(parent), canonical_applied(test))) {
        fail(QStringLiteral("annotation project watermark did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }

    AnnotationSettings custom = test;
    custom.position = QStringLiteral("custom");
    custom.customX = 0.20;
    custom.customY = 0.35;
    custom.fontFamily = QStringLiteral("DejaVu Sans");
    set_annotation_settings(parent, custom);
    if (!same_annotation_settings(annotation_snapshot(parent), canonical_applied(custom))) {
        fail(QStringLiteral("custom watermark settings did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }
    const QString customPng = basePath + QStringLiteral(".custom.png");
    safe_remove(customPng);
    if (!exportFn(customPng)) {
        fail(QStringLiteral("custom watermark export failed"));
        set_annotation_settings(parent, original);
        return;
    }
    {
        const QImage baseOn = QImageReader(basePath + QStringLiteral(".on.png")).read();
        const QImage customImage = QImageReader(customPng).read();
        if (baseOn.isNull() || customImage.isNull() || !image_differs(baseOn, customImage)) {
            fail(QStringLiteral("custom watermark position did not move pixels"));
            set_annotation_settings(parent, original);
            return;
        }
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        settings.setValue(QStringLiteral("native-gui/annotation"), annotation_preference_string(parent));
        settings.sync();
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_annotation_settings(parent, default_annotation_settings());
        restore_annotation_preference(parent, settings.value(QStringLiteral("native-gui/annotation")).toString());
        if (!same_annotation_settings(annotation_snapshot(parent), canonical_applied(custom))) {
            fail(QStringLiteral("custom annotation preference did not roundtrip through QSettings"));
            QFile::remove(iniPath);
            set_annotation_settings(parent, original);
            return;
        }
    }
    QFile::remove(iniPath);
    store_annotation_project_settings(parent, &projectSettings);
    const QJsonObject customWatermark = projectSettings.value(QStringLiteral("watermark")).toObject();
    const QJsonObject customStyle = customWatermark.value(QStringLiteral("output")).toObject();
    if (customStyle.value(QStringLiteral("font_family")).toString() != QStringLiteral("DejaVu Sans")
            || customStyle.value(QStringLiteral("position")).toString() != QStringLiteral("custom")
            || std::fabs(customStyle.value(QStringLiteral("custom_x")).toDouble() - 0.20) > 1e-9
            || std::fabs(customStyle.value(QStringLiteral("custom_y")).toDouble() - 0.35) > 1e-9) {
        fail(QStringLiteral("custom watermark project fields did not serialize"));
        set_annotation_settings(parent, original);
        return;
    }
    set_annotation_settings(parent, default_annotation_settings());
    if (!restore_annotation_project_settings(parent, customWatermark)
            || !same_annotation_settings(annotation_snapshot(parent), canonical_applied(custom))) {
        fail(QStringLiteral("custom/font watermark project did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }
    BatchJob customSnapshot = batch_job_snapshot(
        QStringList() << QStringLiteral("input.tif"), 0, 90, false, 0, 0, 0, 0,
        of_fuse_options_t{}, of_tone_settings_t{}, canonical_applied(custom));
    if (!same_annotation_settings(customSnapshot.annotation, canonical_applied(custom))) {
        fail(QStringLiteral("custom/font batch watermark snapshot did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }

    AnnotationSettings tiled = test;
    tiled.mode = QStringLiteral("tiled");
    tiled.angle = -25.0;
    tiled.density = QStringLiteral("dense");
    const QString tilePng = basePath + QStringLiteral(".tile.png");
    const QString tilePng2 = basePath + QStringLiteral(".tile2.png");
    const QString tileAnglePng = basePath + QStringLiteral(".tile-angle.png");
    safe_remove(tilePng);
    safe_remove(tilePng2);
    safe_remove(tileAnglePng);
    safe_remove(customPng);
    set_annotation_settings(parent, tiled);
    if (!exportFn(tilePng) || !exportFn(tilePng2)) {
        fail(QStringLiteral("tiled watermark export failed"));
        set_annotation_settings(parent, original);
        return;
    }
    const QByteArray tileBytes = read_file_bytes(tilePng);
    if (tileBytes.isEmpty() || tileBytes != read_file_bytes(tilePng2)) {
        fail(QStringLiteral("tiled watermark export is not deterministic"));
        set_annotation_settings(parent, original);
        return;
    }
    const QImage singleImage = QImageReader(basePath + QStringLiteral(".on.png")).read();
    const QImage tileImage = QImageReader(tilePng).read();
    if (singleImage.isNull() || tileImage.isNull() || !image_differs(singleImage, tileImage)) {
        fail(QStringLiteral("tiled watermark did not change pixels versus single mode"));
        set_annotation_settings(parent, original);
        return;
    }
    AnnotationSettings angled = tiled;
    angled.angle = 20.0;
    set_annotation_settings(parent, angled);
    if (!exportFn(tileAnglePng) || tileBytes == read_file_bytes(tileAnglePng)) {
        fail(QStringLiteral("watermark angle change did not change output"));
        set_annotation_settings(parent, original);
        return;
    }
    set_annotation_settings(parent, tiled);
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        settings.setValue(QStringLiteral("native-gui/annotation"), annotation_preference_string(parent));
        settings.sync();
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_annotation_settings(parent, default_annotation_settings());
        restore_annotation_preference(parent, settings.value(QStringLiteral("native-gui/annotation")).toString());
        if (!same_annotation_settings(annotation_snapshot(parent), canonical_applied(tiled))) {
            fail(QStringLiteral("tiled annotation preference did not roundtrip through QSettings"));
            set_annotation_settings(parent, original);
            return;
        }
    }
    store_annotation_project_settings(parent, &projectSettings);
    const QJsonObject tiledWatermark = projectSettings.value(QStringLiteral("watermark")).toObject();
    set_annotation_settings(parent, default_annotation_settings());
    if (!restore_annotation_project_settings(parent, tiledWatermark)
            || !same_annotation_settings(annotation_snapshot(parent), canonical_applied(tiled))) {
        fail(QStringLiteral("tiled watermark project did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }
    BatchJob tiledSnapshot = batch_job_snapshot(
        QStringList() << QStringLiteral("input.tif"), 0, 90, false, 0, 0, 0, 0,
        of_fuse_options_t{}, of_tone_settings_t{}, canonical_applied(tiled));
    if (!same_annotation_settings(tiledSnapshot.annotation, canonical_applied(tiled))) {
        fail(QStringLiteral("tiled batch watermark snapshot did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }

    auto rejected = [&](const QString& field, const QJsonValue& value) {
        QJsonObject candidate = tiledWatermark;
        if (candidate.value(QStringLiteral("output")).isObject()) {
            QJsonObject output = candidate.value(QStringLiteral("output")).toObject();
            output.insert(field, value);
            candidate.insert(QStringLiteral("output"), output);
        }
        candidate.insert(field, value);
        set_annotation_settings(parent, default_annotation_settings());
        return !restore_annotation_project_settings(parent, candidate) && !annotation_snapshot(parent).enabled;
    };
    if (!rejected(QStringLiteral("position"), QStringLiteral("unknown"))
            || !rejected(QStringLiteral("custom_x"), 1.5)
            || !rejected(QStringLiteral("custom_y"), -0.1)
            || !rejected(QStringLiteral("custom_x"), QStringLiteral("0.2"))
            || !rejected(QStringLiteral("font_family"), 123)
            || !rejected(QStringLiteral("unknown_watermark_field"), true)
            || !rejected(QStringLiteral("angle"), 90.0)
            || !rejected(QStringLiteral("density"), QStringLiteral("ultra"))) {
        fail(QStringLiteral("invalid or out-of-range watermark project configuration was accepted"));
        set_annotation_settings(parent, original);
        return;
    }
    set_annotation_settings(parent, default_annotation_settings());
    if (!restore_annotation_project_settings(parent, customWatermark)) {
        fail(QStringLiteral("custom/font watermark project configuration was rejected"));
        set_annotation_settings(parent, original);
        return;
    }

    {
        AnnotationMacroContext synthetic;
        synthetic.filename = QStringLiteral("IMG_20260102_030405.tif");
        synthetic.method = QStringLiteral("OpenFocus B");
        synthetic.frames = 3;
        synthetic.value = 1;
        synthetic.date = QStringLiteral("2024-05-06 07:08:09");
        synthetic.time = QStringLiteral("07:08:09");
        synthetic.timeMs = QStringLiteral("07:08:09.123");
        synthetic.datetime = QStringLiteral("2024-05-06 07:08:09");
        synthetic.camera = QStringLiteral("TestCam Model 5");
        synthetic.lens = QStringLiteral("Lens 50mm");
        synthetic.aperture = QStringLiteral("f/2.8");
        synthetic.shutter = QStringLiteral("1/125s");
        synthetic.iso = QStringLiteral("ISO 100");
        synthetic.focalLength = QStringLiteral("50mm");
        const QList<QPair<QString, QString>> expected = {
            {QStringLiteral("{filename}"), QStringLiteral("IMG_20260102_030405.tif")},
            {QStringLiteral("{date}"), QStringLiteral("2024-05-06 07:08:09")},
            {QStringLiteral("{date_compact}"), QStringLiteral("20240506")},
            {QStringLiteral("{time}"), QStringLiteral("07:08:09")},
            {QStringLiteral("{time_short}"), QStringLiteral("07:08")},
            {QStringLiteral("{time_ms}"), QStringLiteral("07:08:09.123")},
            {QStringLiteral("{datetime}"), QStringLiteral("2024-05-06 07:08:09")},
            {QStringLiteral("{camera}"), QStringLiteral("TestCam Model 5")},
            {QStringLiteral("{lens}"), QStringLiteral("Lens 50mm")},
            {QStringLiteral("{aperture}"), QStringLiteral("f/2.8")},
            {QStringLiteral("{shutter}"), QStringLiteral("1/125s")},
            {QStringLiteral("{iso}"), QStringLiteral("ISO 100")},
            {QStringLiteral("{focal_length}"), QStringLiteral("50mm")},
            {QStringLiteral("{method}"), QStringLiteral("OpenFocus B")},
            {QStringLiteral("{frames}"), QStringLiteral("3")},
            {QStringLiteral("{value}"), QStringLiteral("1")},
        };
        AnnotationSettings macroTemplate = test;
        for (const QString& mode : {QStringLiteral("single"), QStringLiteral("tiled")}) {
            macroTemplate.mode = mode;
            for (const auto& entry : expected) {
                macroTemplate.text = entry.first;
                const AnnotationSettings expanded = resolved_annotation_settings(macroTemplate, synthetic);
                if (expanded.text != entry.second) {
                    fail(QStringLiteral("watermark macro expansion mismatch for ") + entry.first
                         + QStringLiteral(" (") + mode + QStringLiteral(")"));
                    set_annotation_settings(parent, original);
                    return;
                }
            }
        }
        if (!annotation_macro_text_supported(QStringLiteral("{filename}"), QStringLiteral("tiled"))
                || !annotation_macro_text_supported(QStringLiteral("{filename} {frames}"), QStringLiteral("single"))
                || annotation_macro_text_supported(QStringLiteral("{FILENAME}"), QStringLiteral("single"))
                || annotation_macro_text_supported(QStringLiteral("{FILENAME}"), QStringLiteral("tiled"))
                || annotation_macro_text_supported(QStringLiteral("{filename} {FILENAME}"), QStringLiteral("tiled"))
                || annotation_macro_text_supported(QStringLiteral("{filename}"), QStringLiteral("unknown"))) {
            fail(QStringLiteral("watermark macro mode/case validation mismatch"));
            set_annotation_settings(parent, original);
            return;
        }
        const AnnotationMacroContext liveContext = annotation_macro_context(parent);
        if (liveContext.filename.isEmpty() || liveContext.frames <= 0) {
            fail(QStringLiteral("watermark macro stack context unavailable"));
            set_annotation_settings(parent, original);
            return;
        }
        AnnotationSettings macro = test;
        macro.text = QStringLiteral("{filename} F{frames} {method} V{value}");
        set_annotation_settings(parent, macro);
        const AnnotationSettings resolvedMacro = annotation_resolved_snapshot(parent);
        if (resolvedMacro.text == macro.text
                || !resolvedMacro.text.contains(QStringLiteral("F%1").arg(liveContext.frames))) {
            fail(QStringLiteral("watermark macro did not resolve from current stack"));
            set_annotation_settings(parent, original);
            return;
        }
        QJsonObject macroProject;
        store_annotation_project_settings(parent, &macroProject);
        const QJsonObject macroWatermark = macroProject.value(QStringLiteral("watermark")).toObject();
        set_annotation_settings(parent, default_annotation_settings());
        if (!restore_annotation_project_settings(parent, macroWatermark)
                || !same_annotation_settings(annotation_snapshot(parent), canonical_applied(macro))) {
            fail(QStringLiteral("single watermark macro project did not roundtrip"));
            set_annotation_settings(parent, original);
            return;
        }
        const QString macroPng = basePath + QStringLiteral(".macro.png");
        safe_remove(macroPng);
        if (!exportFn(macroPng)) {
            fail(QStringLiteral("macro watermark export failed"));
            set_annotation_settings(parent, original);
            return;
        }
        if (read_file_bytes(macroPng) == baselineBytes.at(0)) {
            fail(QStringLiteral("macro watermark did not change output pixels"));
            set_annotation_settings(parent, original);
            return;
        }
        safe_remove(macroPng);
        AnnotationSettings tiledMacro = macro;
        tiledMacro.mode = QStringLiteral("tiled");
        tiledMacro.angle = -25.0;
        tiledMacro.density = QStringLiteral("dense");
        set_annotation_settings(parent, tiledMacro);
        if (annotation_resolved_snapshot(parent).text != resolvedMacro.text) {
            fail(QStringLiteral("tiled watermark macro did not expand like single mode"));
            set_annotation_settings(parent, original);
            return;
        }
        const QString tiledMacroPng = basePath + QStringLiteral(".macro-tile.png");
        const QString literalTiledPng = basePath + QStringLiteral(".macro-tile-literal.png");
        safe_remove(tiledMacroPng);
        safe_remove(literalTiledPng);
        if (!exportFn(tiledMacroPng)) {
            fail(QStringLiteral("tiled macro watermark export failed"));
            set_annotation_settings(parent, original);
            return;
        }
        AnnotationSettings literalTiled = tiledMacro;
        literalTiled.text = resolvedMacro.text;
        set_annotation_settings(parent, literalTiled);
        if (!exportFn(literalTiledPng)
                || read_file_bytes(tiledMacroPng) != read_file_bytes(literalTiledPng)) {
            fail(QStringLiteral("tiled watermark macro export did not match literal expanded text"));
            set_annotation_settings(parent, original);
            return;
        }
        safe_remove(tiledMacroPng);
        safe_remove(literalTiledPng);
        set_annotation_settings(parent, tiledMacro);
        QJsonObject tiledMacroProject;
        store_annotation_project_settings(parent, &tiledMacroProject);
        const QJsonObject tiledMacroWatermark = tiledMacroProject.value(QStringLiteral("watermark")).toObject();
        set_annotation_settings(parent, default_annotation_settings());
        if (!restore_annotation_project_settings(parent, tiledMacroWatermark)
                || !same_annotation_settings(annotation_snapshot(parent), canonical_applied(tiledMacro))) {
            fail(QStringLiteral("tiled watermark macro project did not roundtrip"));
            set_annotation_settings(parent, original);
            return;
        }
        QJsonObject wrongCase = tiledMacroWatermark;
        wrongCase.insert(QStringLiteral("text"), QStringLiteral("{FILENAME}"));
        if (wrongCase.value(QStringLiteral("output")).isObject()) {
            QJsonObject output = wrongCase.value(QStringLiteral("output")).toObject();
            output.insert(QStringLiteral("text"), QStringLiteral("{FILENAME}"));
            wrongCase.insert(QStringLiteral("output"), output);
        }
        set_annotation_settings(parent, default_annotation_settings());
        if (restore_annotation_project_settings(parent, wrongCase)) {
            fail(QStringLiteral("wrong-case watermark macro project was accepted"));
            set_annotation_settings(parent, original);
            return;
        }
    }
    {
        AnnotationDialog dialog(parent);
        AnnotationSettings start = test;
        start.text = QStringLiteral("{filename}");
        dialog.syncFrom(start);
        bool applied = false;
        AnnotationSettings appliedSettings;
        dialog.setCallbacks({}, [&](const AnnotationSettings& value) {
            applied = true;
            appliedSettings = value;
        });
        auto* textEdit = dialog.findChild<QLineEdit*>(QStringLiteral("annotationText"));
        auto* applyButton = dialog.findChild<QPushButton*>(QStringLiteral("primary"));
        if (!textEdit || !applyButton) {
            fail(QStringLiteral("watermark dialog controls unavailable"));
            set_annotation_settings(parent, original);
            return;
        }
        textEdit->setText(QStringLiteral("{FILENAME}"));
        applyButton->click();
        if (applied || applyButton->isEnabled()) {
            fail(QStringLiteral("wrong-case watermark macro edit was applied"));
            set_annotation_settings(parent, original);
            return;
        }
        textEdit->setText(QStringLiteral("{filename} {frames}"));
        if (!applyButton->isEnabled()) {
            fail(QStringLiteral("valid watermark edit did not re-enable Apply"));
            set_annotation_settings(parent, original);
            return;
        }
        applyButton->click();
        if (!applied || appliedSettings.text != QStringLiteral("{filename} {frames}")) {
            fail(QStringLiteral("valid watermark dialog edit did not apply"));
            set_annotation_settings(parent, original);
            return;
        }
    }

    set_annotation_settings(parent, original);
    for (const QString& suffix : suffixes) {
        safe_remove(basePath + QStringLiteral(".off.") + suffix);
        safe_remove(basePath + QStringLiteral(".on.") + suffix);
        safe_remove(basePath + QStringLiteral(".off2.") + suffix);
    }
    safe_remove(tilePng);
    safe_remove(tilePng2);
    safe_remove(tileAnglePng);
    safe_remove(customPng);

    BatchJob snapshot = batch_job_snapshot(
        QStringList() << QStringLiteral("input.tif"), 0, 90, false, 0, 0, 0, 0,
        of_fuse_options_t{}, of_tone_settings_t{}, canonical_applied(test));
    if (!same_annotation_settings(snapshot.annotation, canonical_applied(test))) {
        fail(QStringLiteral("batch job annotation snapshot did not roundtrip"));
        set_annotation_settings(parent, original);
        return;
    }

    set_annotation_settings(parent, original);
    for (const QString& suffix : suffixes) {
        safe_remove(basePath + QStringLiteral(".off.") + suffix);
        safe_remove(basePath + QStringLiteral(".on.") + suffix);
        safe_remove(basePath + QStringLiteral(".off2.") + suffix);
    }
    safe_remove(basePath + QStringLiteral(".offcheck.tif"));
    safe_remove(iniPath);
}

bool run_annotation_smoke_or_exit(
        QWidget* parent,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath) {
    g_annotation_smoke_failed = false;
    run_annotation_smoke_impl(parent, exportFn, basePath);
    return !g_annotation_smoke_failed;
}

}  // namespace openfocus::native_gui
