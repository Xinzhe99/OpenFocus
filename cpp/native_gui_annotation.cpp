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
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileInfo>
#include <QFont>
#include <QFontMetricsF>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QImageReader>
#include <QImageWriter>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QJsonValue>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QPainter>
#include <QPainterPath>
#include <QPen>
#include <QPointer>
#include <QPushButton>
#include <QSaveFile>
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
#include <new>
#include <utility>
#include <vector>

namespace openfocus::native_gui {

namespace {

constexpr int kMaxAnnotationText = 80;
constexpr double kMinAnnotationOpacity = 0.05;
constexpr double kMaxAnnotationOpacity = 0.90;
constexpr double kMinAnnotationSize = 1.0;
constexpr double kMaxAnnotationSize = 12.0;
constexpr int kMaxAnnotationUndo = 64;

const QStringList& annotation_positions() {
    static const QStringList positions = {
        QStringLiteral("bottom_right"), QStringLiteral("bottom_left"),
        QStringLiteral("top_right"), QStringLiteral("top_left"),
        QStringLiteral("center"),
    };
    return positions;
}

bool valid_position(const QString& position) {
    return annotation_positions().contains(position);
}

bool valid_color(const QString& color) {
    return color == QStringLiteral("white") || color == QStringLiteral("black");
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

bool has_exif_macro(const QString& text) {
    static const QStringList tokens = {
        QStringLiteral("{value}"), QStringLiteral("{filename}"), QStringLiteral("{date}"),
        QStringLiteral("{date_compact}"), QStringLiteral("{time}"), QStringLiteral("{time_short}"),
        QStringLiteral("{time_ms}"), QStringLiteral("{datetime}"), QStringLiteral("{camera}"),
        QStringLiteral("{lens}"), QStringLiteral("{aperture}"), QStringLiteral("{shutter}"),
        QStringLiteral("{iso}"), QStringLiteral("{focal_length}"), QStringLiteral("{method}"),
        QStringLiteral("{frames}"),
    };
    for (const QString& token : tokens) {
        if (text.contains(token, Qt::CaseInsensitive)) return true;
    }
    return false;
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

void apply_to_canvas(QWidget* parent, const AnnotationSettings& settings) {
    if (!parent) return;
    if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
        canvas->setAnnotationSettings(settings);
        canvas->update();
    }
}

QJsonObject style_to_project_json(const AnnotationSettings& settings) {
    QJsonObject style;
    style.insert(QStringLiteral("text"), settings.text);
    style.insert(QStringLiteral("font_family"), QString());
    style.insert(QStringLiteral("size_percent"), settings.sizePercent);
    style.insert(QStringLiteral("opacity"), settings.opacity);
    style.insert(QStringLiteral("color"), settings.color);
    style.insert(QStringLiteral("angle"), 0.0);
    style.insert(QStringLiteral("density"), QStringLiteral("standard"));
    style.insert(QStringLiteral("copyright_enabled"), false);
    style.insert(QStringLiteral("copyright_position"), QStringLiteral("prefix"));
    style.insert(QStringLiteral("mode"), QStringLiteral("single"));
    style.insert(QStringLiteral("position"), settings.position);
    style.insert(QStringLiteral("custom_x"), 0.95);
    style.insert(QStringLiteral("custom_y"), 0.95);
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
    if (valid) *valid = true;
    return out;
}

bool parse_active_style(const QJsonObject& style, AnnotationSettings* out, bool* unsupported) {
    if (unsupported) *unsupported = false;
    AnnotationSettings parsed = default_annotation_settings();
    parsed.enabled = true;
    const QJsonValue textValue = style.value(QStringLiteral("text"));
    if (!textValue.isString()) return false;
    parsed.text = textValue.toString();
    if (parsed.text.trimmed().isEmpty() || parsed.text.size() > kMaxAnnotationText
            || has_control_chars(parsed.text) || has_exif_macro(parsed.text)) {
        if (unsupported && has_exif_macro(parsed.text)) *unsupported = true;
        return false;
    }
    const QString mode = style.value(QStringLiteral("mode")).toString();
    if (mode != QStringLiteral("single")) {
        if (unsupported) *unsupported = true;
        return false;
    }
    const QString fontFamily = style.value(QStringLiteral("font_family")).toString();
    if (!fontFamily.isEmpty()) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (style.value(QStringLiteral("copyright_enabled")).toBool(false)) {
        if (unsupported) *unsupported = true;
        return false;
    }
    if (style.contains(QStringLiteral("copyright_enabled"))
            && !style.value(QStringLiteral("copyright_enabled")).isBool()) {
        return false;
    }
    double angle = 0.0;
    if (style.contains(QStringLiteral("angle"))) {
        if (!parse_double_value(style.value(QStringLiteral("angle")), &angle)) return false;
        if (std::fabs(angle) > 1e-3) {
            if (unsupported) *unsupported = true;
            return false;
        }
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
        const QJsonObject style = hasOutputObject ? outputObject : watermark;
        AnnotationSettings parsed;
        if (!parse_active_style(style, &parsed, unsupported)) return false;
        *out = canonical_applied(parsed);
        return true;
    }
    AnnotationSettings draft = default_annotation_settings();
    draft.enabled = false;
    draft.text = watermark.value(QStringLiteral("text")).toString();
    if (draft.text.size() > kMaxAnnotationText) draft.text = draft.text.left(kMaxAnnotationText);
    if (has_control_chars(draft.text) || has_exif_macro(draft.text)) draft.text.clear();
    draft.position = watermark.value(QStringLiteral("position")).toString(draft.position);
    if (!valid_position(draft.position)) draft.position = QStringLiteral("bottom_right");
    draft.color = watermark.value(QStringLiteral("color")).toString(draft.color);
    if (!valid_color(draft.color)) draft.color = QStringLiteral("white");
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
                                const QRectF& targetRect) {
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
    if (!std::isfinite(out.opacity)) out.opacity = 0.28;
    if (!std::isfinite(out.sizePercent)) out.sizePercent = 3.5;
    out.opacity = std::clamp(out.opacity, kMinAnnotationOpacity, kMaxAnnotationOpacity);
    out.sizePercent = std::clamp(out.sizePercent, kMinAnnotationSize, kMaxAnnotationSize);
    return out;
}

bool same_annotation_settings(const AnnotationSettings& a, const AnnotationSettings& b) {
    return a.enabled == b.enabled && a.text == b.text && a.position == b.position
        && a.opacity == b.opacity && a.sizePercent == b.sizePercent && a.color == b.color;
}

bool annotation_active(const AnnotationSettings& settings) {
    return settings.enabled && !settings.text.trimmed().isEmpty()
        && valid_position(settings.position) && valid_color(settings.color);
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
    font.setPixelSize(fontPx);
    font.setStyleStrategy(QFont::PreferAntialias);
    QPainterPath path;
    path.addText(0.0, 0.0, font, cfg.text);
    const QRectF bounds = path.boundingRect();
    if (bounds.width() <= 0.0 || bounds.height() <= 0.0) return;
    const QPointF topLeft = annotation_position_for(bounds, cfg.position, targetRect);
    const QPainterPath placed = path.translated(
        targetRect.left() + topLeft.x() - bounds.left(),
        targetRect.top() + topLeft.y() - bounds.top());
    const bool whiteInk = cfg.color != QStringLiteral("black");
    const QColor ink = whiteInk ? QColor(255, 255, 255) : QColor(0, 0, 0);
    const QColor edge = whiteInk ? QColor(0, 0, 0) : QColor(255, 255, 255);
    painter.save();
    painter.setClipRect(targetRect);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setOpacity(cfg.opacity);
    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(edge, std::max(1.0, std::round(fontPx * 0.07)),
                        Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.drawPath(placed);
    painter.setPen(Qt::NoPen);
    painter.setBrush(ink);
    painter.drawPath(placed);
    painter.restore();
}

QImage apply_annotation_overlay(const QImage& image, const AnnotationSettings& settings) {
    if (image.isNull() || !annotation_active(settings)) return image;
    QImage out = image.convertToFormat(QImage::Format_ARGB32);
    out.detach();
    QPainter painter(&out);
    paint_annotation_overlay(painter, QRectF(out.rect()), settings);
    painter.end();
    return out;
}

bool write_annotated_image(
        const QImage& image,
        const QString& path,
        const QString& format,
        int quality) {
    if (image.isNull() || path.trimmed().isEmpty()) return false;
    QString effective = format.trimmed().toLower();
    if (effective.isEmpty()) effective = QFileInfo(path).suffix().toLower();
    if (effective == QStringLiteral("jpg")) effective = QStringLiteral("jpeg");
    if (effective == QStringLiteral("tiff")) effective = QStringLiteral("tif");
    QImage rgb = image.convertToFormat(QImage::Format_RGB888);
    if (rgb.isNull()) return false;
    if (effective == QStringLiteral("tif")) {
        if (rgb.width() <= 0 || rgb.height() <= 0) return false;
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
    std::vector<uint8_t> bgra;
    try {
        bgra.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0u);
    } catch (const std::bad_alloc&) {
        if (error) *error = QStringLiteral("Out of memory rendering the full-resolution output.");
        return {};
    } catch (...) {
        if (error) *error = QStringLiteral("Could not allocate the full-resolution output buffer.");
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
            session, bgra.data(), w, h, static_cast<int64_t>(w) * 4, &vp, 0) != OF_STATUS_OK) {
        if (error) *error = last_error_text();
        return {};
    }
    const QImage view(bgra.data(), w, h, w * 4, QImage::Format_ARGB32);
    return view.isNull() ? QImage() : view.copy();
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
        };
        for (const auto& item : positions) {
            m_position->addItem(QString::fromUtf8(item.label), QString::fromLatin1(item.key));
        }
        form->addRow(QStringLiteral("Position"), m_position);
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
        m_status->setStyleSheet(QStringLiteral("color:#8b93a5;"));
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
        auto* applyButton = new QPushButton(QStringLiteral("Apply"), this);
        applyButton->setObjectName(QStringLiteral("primary"));
        applyButton->setToolTip(QStringLiteral(
            "Keep the current live preview as the applied watermark overlay."));
        connect(applyButton, &QPushButton::clicked, this, [this]() {
            if (m_applyCallback) m_applyCallback(m_pending);
            accept();
        });
        buttons->addWidget(applyButton);
        layout->addLayout(buttons);
        connect(m_enabled, &QCheckBox::toggled, this, [this](bool) { previewChanged(); });
        connect(m_text, &QLineEdit::textChanged, this, [this](const QString&) { previewChanged(); });
        connect(m_position, QOverload<int>::of(&QComboBox::currentIndexChanged), this,
                [this](int) { previewChanged(); });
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
        const int positionIndex = m_position->findData(cfg.position);
        m_position->setCurrentIndex(positionIndex >= 0 ? positionIndex : 0);
        m_opacity->setValue(std::round(cfg.opacity * 100.0));
        m_size->setValue(cfg.sizePercent);
        const int colorIndex = m_color->findData(cfg.color);
        m_color->setCurrentIndex(colorIndex >= 0 ? colorIndex : 0);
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
    AnnotationSettings controlsValue() const {
        AnnotationSettings out;
        out.enabled = m_enabled->isChecked();
        out.text = m_text->text();
        out.position = m_position->currentData().toString();
        out.opacity = m_opacity->value() / 100.0;
        out.sizePercent = m_size->value();
        out.color = m_color->currentData().toString();
        return normalized_annotation_settings(out);
    }

    void setControls(const AnnotationSettings& settings) {
        const AnnotationSettings cfg = normalized_annotation_settings(settings);
        m_enabled->setChecked(cfg.enabled);
        m_text->setText(cfg.text);
        const int positionIndex = m_position->findData(cfg.position);
        m_position->setCurrentIndex(positionIndex >= 0 ? positionIndex : 0);
        m_opacity->setValue(std::round(cfg.opacity * 100.0));
        m_size->setValue(cfg.sizePercent);
        const int colorIndex = m_color->findData(cfg.color);
        m_color->setCurrentIndex(colorIndex >= 0 ? colorIndex : 0);
    }

    void pushHistory(const AnnotationSettings& value) {
        m_history.append(value);
        while (m_history.size() > kMaxAnnotationUndo) m_history.removeFirst();
    }

    void previewChanged() {
        if (m_syncing) return;
        const AnnotationSettings next = controlsValue();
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
        m_reset->setEnabled(!same_annotation_settings(m_pending, defaults) || !m_history.isEmpty());
        m_undo->setEnabled(!m_history.isEmpty());
        if (!m_pending.enabled) {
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
    QComboBox* m_position = nullptr;
    QDoubleSpinBox* m_opacity = nullptr;
    QDoubleSpinBox* m_size = nullptr;
    QComboBox* m_color = nullptr;
    QLabel* m_status = nullptr;
    QPushButton* m_reset = nullptr;
    QPushButton* m_undo = nullptr;
    QList<AnnotationSettings> m_history;
    AnnotationSettings m_pending;
    AnnotationSettings m_baseline;
    bool m_syncing = false;
};

namespace {

QPointer<QObject> g_controller;

class AnnotationController final : public QObject {
public:
    explicit AnnotationController(QWidget* parent)
        : QObject(parent), m_parent(parent) {
        g_controller = this;
        apply_to_canvas(m_parent, m_applied);
    }

    ~AnnotationController() override {
        if (g_controller == this) g_controller = nullptr;
    }

    AnnotationSettings settings() const { return m_applied; }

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
        apply_to_canvas(m_parent, m_applied);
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
        apply_to_canvas(m_parent, normalized_annotation_settings(settings));
    }

    void commit(const AnnotationSettings& settings) {
        m_applied = canonical_applied(settings);
        apply_to_canvas(m_parent, m_applied);
        updateResetAction();
    }

    void updateResetAction() {
        if (m_resetAction) {
            m_resetAction->setEnabled(!same_annotation_settings(m_applied, default_annotation_settings()));
        }
    }

    QWidget* m_parent = nullptr;
    AnnotationSettings m_applied;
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

bool restore_annotation_project_settings(QWidget* parent, const QJsonObject& watermark) {
    AnnotationSettings parsed;
    bool unsupported = false;
    if (!parse_watermark_project(watermark, &parsed, &unsupported)) return false;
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
    QStringList baselineBytes;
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
    QJsonObject unsupported = watermark;
    unsupported.insert(QStringLiteral("mode"), QStringLiteral("tiled"));
    if (watermark.value(QStringLiteral("output")).isObject()) {
        QJsonObject output = watermark.value(QStringLiteral("output")).toObject();
        output.insert(QStringLiteral("mode"), QStringLiteral("tiled"));
        unsupported.insert(QStringLiteral("output"), output);
    }
    set_annotation_settings(parent, default_annotation_settings());
    if (restore_annotation_project_settings(parent, unsupported)) {
        fail(QStringLiteral("unsupported tiled watermark project configuration was accepted"));
        set_annotation_settings(parent, original);
        return;
    }
    if (annotation_snapshot(parent).enabled) {
        fail(QStringLiteral("rejected project configuration mutated the active overlay"));
        set_annotation_settings(parent, original);
        return;
    }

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
