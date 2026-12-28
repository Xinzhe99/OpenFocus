#include "native_gui_brush.hpp"

#include "native_gui_annotation.hpp"
#include "native_gui_batch.hpp"
#include "native_gui_canvas.hpp"
#include "native_gui_i18n.hpp"
#include "native_gui_scalebar.hpp"
#include "openfocus_c_api.h"
#include "retouch_kernels.hpp"
#include "stack_ops_kernels.hpp"

#include <QAction>
#include <QCheckBox>
#include <QColor>
#include <QCoreApplication>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QImageReader>
#include <QImageWriter>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QJsonValue>
#include <QLabel>
#include <QMenu>
#include <QObject>
#include <QPair>
#include <QPointer>
#include <QPointF>
#include <QPushButton>
#include <QSettings>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace openfocus::native_gui {

namespace {

bool g_brush_smoke_failed = false;

constexpr double kMinBrushDiameter = 0.001;
constexpr double kMaxBrushDiameter = 1.0;
constexpr double kMaxBrushExposure = 2.0;
constexpr int kMaxBrushStrokes = 2048;
constexpr int kBrushFormatVersion = 1;

bool finite_in_range(double value, double low, double high) {
    return std::isfinite(value) && value >= low && value <= high;
}

bool valid_stroke(const BrushStroke& stroke) {
    return finite_in_range(stroke.x, 0.0, 1.0)
        && finite_in_range(stroke.y, 0.0, 1.0)
        && finite_in_range(stroke.diameter, kMinBrushDiameter, kMaxBrushDiameter)
        && finite_in_range(stroke.hardness, 0.0, 1.0)
        && finite_in_range(stroke.opacity, 0.0, 1.0)
        && finite_in_range(stroke.exposure, -kMaxBrushExposure, kMaxBrushExposure);
}

bool valid_tool(const BrushSettings& settings) {
    return finite_in_range(settings.diameter, kMinBrushDiameter, kMaxBrushDiameter)
        && finite_in_range(settings.hardness, 0.0, 1.0)
        && finite_in_range(settings.opacity, 0.0, 1.0)
        && finite_in_range(settings.exposure, -kMaxBrushExposure, kMaxBrushExposure);
}

double clamp_measure(double value, double low, double high, double fallback) {
    if (!std::isfinite(value)) return fallback;
    return std::clamp(value, low, high);
}

BrushSettings canonical_settings(const BrushSettings& settings) {
    BrushSettings out = normalized_brush_settings(settings);
    return out;
}

bool parse_number(const QJsonValue& value, double* out) {
    if (!value.isDouble()) return false;
    const double number = value.toDouble();
    if (!std::isfinite(number)) return false;
    *out = number;
    return true;
}

bool parse_stroke_json(const QJsonValue& value, BrushStroke* out) {
    if (!value.isObject()) return false;
    const QJsonObject object = value.toObject();
    BrushStroke stroke;
    const struct {
        const char* key;
        double* target;
    } fields[] = {
        {"x", &stroke.x}, {"y", &stroke.y}, {"diameter", &stroke.diameter},
        {"hardness", &stroke.hardness}, {"opacity", &stroke.opacity},
        {"exposure", &stroke.exposure},
    };
    for (const auto& field : fields) {
        const QString key = QString::fromLatin1(field.key);
        if (!object.contains(key) || !parse_number(object.value(key), field.target)) return false;
    }
    if (!valid_stroke(stroke)) return false;
    *out = stroke;
    return true;
}

QJsonObject stroke_to_json(const BrushStroke& stroke) {
    QJsonObject object;
    object.insert(QStringLiteral("x"), stroke.x);
    object.insert(QStringLiteral("y"), stroke.y);
    object.insert(QStringLiteral("diameter"), stroke.diameter);
    object.insert(QStringLiteral("hardness"), stroke.hardness);
    object.insert(QStringLiteral("opacity"), stroke.opacity);
    object.insert(QStringLiteral("exposure"), stroke.exposure);
    return object;
}

QJsonObject settings_to_json(const BrushSettings& settings) {
    const BrushSettings cfg = canonical_settings(settings);
    QJsonObject object;
    object.insert(QStringLiteral("version"), kBrushFormatVersion);
    object.insert(QStringLiteral("diameter"), cfg.diameter);
    object.insert(QStringLiteral("hardness"), cfg.hardness);
    object.insert(QStringLiteral("opacity"), cfg.opacity);
    object.insert(QStringLiteral("exposure"), cfg.exposure);
    QJsonArray strokes;
    for (const BrushStroke& stroke : cfg.strokes) strokes.append(stroke_to_json(stroke));
    object.insert(QStringLiteral("strokes"), strokes);
    return object;
}

bool parse_settings_json(const QJsonObject& object, BrushSettings* out) {
    const QJsonValue versionValue = object.value(QStringLiteral("version"));
    if (!versionValue.isDouble() || versionValue.toDouble() != kBrushFormatVersion) return false;
    BrushSettings parsed = default_brush_settings();
    const struct {
        const char* key;
        double* target;
    } toolFields[] = {
        {"diameter", &parsed.diameter},
        {"hardness", &parsed.hardness},
        {"opacity", &parsed.opacity},
        {"exposure", &parsed.exposure},
    };
    for (const auto& field : toolFields) {
        const QString key = QString::fromLatin1(field.key);
        if (!object.contains(key) || !parse_number(object.value(key), field.target)) return false;
    }
    if (!valid_tool(parsed)) return false;
    const QJsonValue strokesValue = object.value(QStringLiteral("strokes"));
    if (!strokesValue.isArray()) return false;
    const QJsonArray strokes = strokesValue.toArray();
    if (strokes.size() > kMaxBrushStrokes) return false;
    parsed.strokes.reserve(strokes.size());
    for (const QJsonValue& value : strokes) {
        BrushStroke stroke;
        if (!parse_stroke_json(value, &stroke)) return false;
        parsed.strokes.append(stroke);
    }
    *out = parsed;
    return true;
}

void smoke_fail(const QString& message) {
    g_brush_smoke_failed = true;
    std::fprintf(stderr, "smoke: brush failed: %s\n", qPrintable(message));
    QCoreApplication::exit(2);
}

QByteArray read_file_bytes(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return {};
    return file.readAll();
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

QImage uniform_image(int width, int height, int value) {
    QImage image(width, height, QImage::Format_ARGB32);
    image.fill(QColor(value, value, value, 255));
    return image;
}

int channel_value(const QImage& image, int x, int y) {
    const QImage argb = image.convertToFormat(QImage::Format_ARGB32);
    const QRgb pixel = argb.pixel(x, y);
    return qRed(pixel);
}

BrushStroke make_stroke(
        double x, double y, double diameter, double hardness, double opacity, double exposure) {
    BrushStroke stroke;
    stroke.x = x;
    stroke.y = y;
    stroke.diameter = diameter;
    stroke.hardness = hardness;
    stroke.opacity = opacity;
    stroke.exposure = exposure;
    return stroke;
}

}  // namespace

BrushSettings default_brush_settings() { return BrushSettings{}; }

BrushSettings normalized_brush_settings(const BrushSettings& settings) {
    BrushSettings out = settings;
    out.diameter = clamp_measure(out.diameter, kMinBrushDiameter, kMaxBrushDiameter, 0.08);
    out.hardness = clamp_measure(out.hardness, 0.0, 1.0, 0.4);
    out.opacity = clamp_measure(out.opacity, 0.0, 1.0, 1.0);
    out.exposure = clamp_measure(out.exposure, -kMaxBrushExposure, kMaxBrushExposure, 0.5);
    QList<BrushStroke> strokes;
    const int strokeCount = std::min(static_cast<int>(out.strokes.size()), kMaxBrushStrokes);
    strokes.reserve(strokeCount);
    for (int i = 0; i < strokeCount; ++i) {
        BrushStroke stroke = out.strokes.at(i);
        stroke.x = clamp_measure(stroke.x, 0.0, 1.0, 0.5);
        stroke.y = clamp_measure(stroke.y, 0.0, 1.0, 0.5);
        stroke.diameter = clamp_measure(stroke.diameter, kMinBrushDiameter, kMaxBrushDiameter, 0.08);
        stroke.hardness = clamp_measure(stroke.hardness, 0.0, 1.0, 0.4);
        stroke.opacity = clamp_measure(stroke.opacity, 0.0, 1.0, 1.0);
        stroke.exposure = clamp_measure(stroke.exposure, -kMaxBrushExposure, kMaxBrushExposure, 0.5);
        strokes.append(stroke);
    }
    out.strokes = std::move(strokes);
    return out;
}

bool same_brush_stroke(const BrushStroke& a, const BrushStroke& b) {
    return a.x == b.x && a.y == b.y && a.diameter == b.diameter && a.hardness == b.hardness
        && a.opacity == b.opacity && a.exposure == b.exposure;
}

bool same_brush_settings(const BrushSettings& a, const BrushSettings& b) {
    if (a.diameter != b.diameter || a.hardness != b.hardness || a.opacity != b.opacity
            || a.exposure != b.exposure || a.strokes.size() != b.strokes.size()) {
        return false;
    }
    for (int i = 0; i < a.strokes.size(); ++i) {
        if (!same_brush_stroke(a.strokes.at(i), b.strokes.at(i))) return false;
    }
    return true;
}

bool brush_active(const BrushSettings& settings) {
    return !settings.strokes.isEmpty();
}

QImage apply_brush_overlay(QImage image, const BrushSettings& settings, const QRectF& imageRegion) {
    if (image.isNull() || !brush_active(settings)) return image;
    const BrushSettings cfg = canonical_settings(settings);
    if (cfg.strokes.isEmpty()) return image;
    if (image.format() != QImage::Format_ARGB32) {
        image = image.convertToFormat(QImage::Format_ARGB32);
    }
    QImage out = std::move(image);
    if (out.isNull()) return out;
    out.detach();
    const QRectF map = imageRegion.isNull() || imageRegion.isEmpty()
        ? QRectF(out.rect()) : imageRegion;
    if (map.width() <= 0.0 || map.height() <= 0.0) return out;
    const int iw = out.width();
    const int ih = out.height();
    const int clipX1 = std::clamp(static_cast<int>(std::floor(map.left() + 0.5)), 0, iw);
    const int clipY1 = std::clamp(static_cast<int>(std::floor(map.top() + 0.5)), 0, ih);
    const int clipX2 = std::clamp(static_cast<int>(std::floor(map.left() + map.width() + 0.5)),
                                  0, iw);
    const int clipY2 = std::clamp(static_cast<int>(std::floor(map.top() + map.height() + 0.5)),
                                  0, ih);
    if (clipX1 >= clipX2 || clipY1 >= clipY2) return out;
    const double shortEdge = std::min(map.width(), map.height());
    const int stride = out.bytesPerLine();
    uchar* bits = out.bits();
    if (!bits) return out;

    std::vector<float> mask;
    int cachedDiameter = -1;
    double cachedHardness = -1.0;
    std::vector<float> blend;
    std::vector<uint8_t> packed;
    for (const BrushStroke& stroke : cfg.strokes) {
        if (stroke.opacity <= 0.0 || stroke.exposure == 0.0) continue;
        const int diameter = std::max(1, static_cast<int>(std::nearbyint(stroke.diameter * shortEdge)));
        const double cx = map.left() + stroke.x * map.width();
        const double cy = map.top() + stroke.y * map.height();
        const int x0 = static_cast<int>(std::floor(cx - diameter / 2.0 + 0.5));
        const int y0 = static_cast<int>(std::floor(cy - diameter / 2.0 + 0.5));
        const int tx0 = std::max({x0, 0, clipX1});
        const int ty0 = std::max({y0, 0, clipY1});
        const int tx1 = std::min({x0 + diameter, iw, clipX2});
        const int ty1 = std::min({y0 + diameter, ih, clipY2});
        if (tx0 >= tx1 || ty0 >= ty1) continue;
        if (cachedDiameter != diameter || cachedHardness != stroke.hardness) {
            mask.resize(static_cast<size_t>(diameter) * static_cast<size_t>(diameter));
            if (openfocus::of_retouch_brush_mask(
                    mask.data(), diameter, stroke.hardness, 0) != 0) {
                continue;
            }
            cachedDiameter = diameter;
            cachedHardness = stroke.hardness;
        }
        const int rw = tx1 - tx0;
        const int rh = ty1 - ty0;
        blend.resize(static_cast<size_t>(rw) * static_cast<size_t>(rh));
        const float opacity = static_cast<float>(std::clamp(stroke.opacity, 0.0, 1.0));
        for (int yy = 0; yy < rh; ++yy) {
            const size_t maskRow = static_cast<size_t>(ty0 - y0 + yy) * static_cast<size_t>(diameter);
            const size_t blendRow = static_cast<size_t>(yy) * static_cast<size_t>(rw);
            for (int xx = 0; xx < rw; ++xx) {
                const size_t maskIndex = maskRow + static_cast<size_t>(tx0 - x0 + xx);
                blend[blendRow + static_cast<size_t>(xx)] = mask[maskIndex] * opacity;
            }
        }
        const float gain = static_cast<float>(std::pow(2.0, stroke.exposure));
        packed.resize(static_cast<size_t>(rw) * static_cast<size_t>(rh) * 3u);
        for (int yy = 0; yy < rh; ++yy) {
            const uchar* srcRow = bits + static_cast<qsizetype>(ty0 + yy) * stride
                + static_cast<qsizetype>(tx0) * 4;
            uchar* dstRow = packed.data() + static_cast<size_t>(yy) * static_cast<size_t>(rw) * 3u;
            for (int xx = 0; xx < rw; ++xx) {
                dstRow[xx * 3 + 0] = srcRow[xx * 4 + 0];
                dstRow[xx * 3 + 1] = srcRow[xx * 4 + 1];
                dstRow[xx * 3 + 2] = srcRow[xx * 4 + 2];
            }
        }
        const int64_t packedStride = static_cast<int64_t>(rw) * 3;
        openfocus::of_retouch_apply_dab_gain(
            packed.data(), packedStride, packed.data(), packedStride, blend.data(), rw,
            rh, rw, 3, 3, static_cast<int32_t>(openfocus::RETOUCH_U8),
            static_cast<int32_t>(openfocus::RETOUCH_U8), 1.0f, gain, 0);
        for (int yy = 0; yy < rh; ++yy) {
            uchar* dstRow = bits + static_cast<qsizetype>(ty0 + yy) * stride
                + static_cast<qsizetype>(tx0) * 4;
            const uchar* srcRow = packed.data() + static_cast<size_t>(yy) * static_cast<size_t>(rw) * 3u;
            for (int xx = 0; xx < rw; ++xx) {
                dstRow[xx * 4 + 0] = srcRow[xx * 3 + 0];
                dstRow[xx * 4 + 1] = srcRow[xx * 3 + 1];
                dstRow[xx * 4 + 2] = srcRow[xx * 3 + 2];
            }
        }
    }
    return out;
}

class BrushDialog final : public QDialog {
public:
    using PreviewCallback = std::function<void(const BrushSettings&)>;
    using ApplyCallback = std::function<void(const BrushSettings&)>;
    using ModeCallback = std::function<void(bool)>;

    explicit BrushDialog(QWidget* parent) : QDialog(parent) {
        setWindowTitle(QStringLiteral("Retouch Brush"));
        setModal(false);
        setMinimumWidth(470);
        auto* layout = new QVBoxLayout(this);
        m_paint = new QCheckBox(QStringLiteral("Paint on canvas"), this);
        m_paint->setObjectName(QStringLiteral("brushPaintMode"));
        m_paint->setToolTip(QStringLiteral("When enabled, left-drag on the preview to paint local exposure dabs."));
        layout->addWidget(m_paint);
        auto* hint = new QLabel(this);
        hint->setObjectName(QStringLiteral("mutedLabel"));
        set_localized_text(hint, QStringLiteral("Left-drag on the preview to paint local exposure dabs."));
        layout->addWidget(hint);
        auto* form = new QFormLayout();
        m_diameter = new QDoubleSpinBox(this);
        m_diameter->setRange(0.1, 100.0);
        m_diameter->setDecimals(1);
        m_diameter->setSingleStep(1.0);
        m_diameter->setSuffix(QStringLiteral(" %"));
        m_diameter->setKeyboardTracking(false);
        m_diameter->setObjectName(QStringLiteral("brushDiameter"));
        m_diameter->setToolTip(QStringLiteral("Brush diameter as a percentage of the output short edge."));
        form->addRow(QStringLiteral("Diameter (% of short edge)"), m_diameter);
        m_hardness = new QDoubleSpinBox(this);
        m_hardness->setRange(0.0, 100.0);
        m_hardness->setDecimals(0);
        m_hardness->setSingleStep(5.0);
        m_hardness->setSuffix(QStringLiteral(" %"));
        m_hardness->setKeyboardTracking(false);
        m_hardness->setObjectName(QStringLiteral("brushHardness"));
        m_hardness->setToolTip(QStringLiteral("Hardness of the brush falloff (0 = soft, 100 = hard)."));
        form->addRow(QStringLiteral("Hardness"), m_hardness);
        m_opacity = new QDoubleSpinBox(this);
        m_opacity->setRange(0.0, 100.0);
        m_opacity->setDecimals(0);
        m_opacity->setSingleStep(5.0);
        m_opacity->setSuffix(QStringLiteral(" %"));
        m_opacity->setKeyboardTracking(false);
        m_opacity->setObjectName(QStringLiteral("brushOpacity"));
        m_opacity->setToolTip(QStringLiteral("Opacity folded into the brush mask."));
        form->addRow(QStringLiteral("Opacity (%)"), m_opacity);
        m_exposure = new QDoubleSpinBox(this);
        m_exposure->setRange(-2.0, 2.0);
        m_exposure->setDecimals(2);
        m_exposure->setSingleStep(0.1);
        m_exposure->setSuffix(QStringLiteral(" EV"));
        m_exposure->setKeyboardTracking(false);
        m_exposure->setObjectName(QStringLiteral("brushExposure"));
        m_exposure->setToolTip(QStringLiteral("Local exposure gain in EV (2^x), clipped to the output range."));
        form->addRow(QStringLiteral("Exposure (EV)"), m_exposure);
        layout->addLayout(form);
        m_status = new QLabel(this);
        m_status->setObjectName(QStringLiteral("mutedLabel"));
        layout->addWidget(m_status);
        auto* buttons = new QHBoxLayout();
        m_undo = new QPushButton(QStringLiteral("Undo"), this);
        m_undo->setToolTip(QStringLiteral("Undo the last brush stroke."));
        connect(m_undo, &QPushButton::clicked, this, [this]() { undoLast(); });
        buttons->addWidget(m_undo);
        m_clear = new QPushButton(QStringLiteral("Clear"), this);
        m_clear->setToolTip(QStringLiteral("Remove all pending brush strokes."));
        connect(m_clear, &QPushButton::clicked, this, [this]() { clearStrokes(); });
        buttons->addWidget(m_clear);
        m_reset = new QPushButton(QStringLiteral("Reset"), this);
        m_reset->setToolTip(QStringLiteral(
            "Set the brush to empty defaults and restore unannotated exports."));
        connect(m_reset, &QPushButton::clicked, this, [this]() { resetAll(); });
        buttons->addWidget(m_reset);
        buttons->addStretch(1);
        auto* cancelButton = new QPushButton(QStringLiteral("Cancel"), this);
        cancelButton->setToolTip(QStringLiteral(
            "Discard this dialog's brush preview and restore the applied strokes."));
        connect(cancelButton, &QPushButton::clicked, this, [this]() { reject(); });
        buttons->addWidget(cancelButton);
        auto* applyButton = new QPushButton(QStringLiteral("Apply"), this);
        applyButton->setObjectName(QStringLiteral("primary"));
        applyButton->setToolTip(QStringLiteral(
            "Keep the current live preview as the applied brush strokes."));
        connect(applyButton, &QPushButton::clicked, this, [this]() {
            if (m_applyCallback) m_applyCallback(canonical_settings(m_pending));
            accept();
        });
        buttons->addWidget(applyButton);
        layout->addLayout(buttons);
        connect(m_paint, &QCheckBox::toggled, this, [this](bool on) {
            if (m_syncing) return;
            if (m_onMode) m_onMode(on);
        });
        connect(m_diameter, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { toolChanged(); });
        connect(m_hardness, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { toolChanged(); });
        connect(m_opacity, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { toolChanged(); });
        connect(m_exposure, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
                [this](double) { toolChanged(); });
    }

    void setCallbacks(PreviewCallback onPreview, ApplyCallback onApply, ModeCallback onMode) {
        m_onPreview = std::move(onPreview);
        m_applyCallback = std::move(onApply);
        m_onMode = std::move(onMode);
    }

    void syncFrom(const BrushSettings& applied) {
        m_syncing = true;
        const BrushSettings cfg = canonical_settings(applied);
        m_baseline = cfg;
        m_pending = cfg;
        setControls(cfg);
        updateStatus();
        updateButtons();
        m_syncing = false;
    }

    void setPaintEnabled(bool enabled) {
        m_syncing = true;
        m_paint->setChecked(enabled);
        m_syncing = false;
    }

    bool paintEnabled() const { return m_paint->isChecked(); }
    BrushSettings pending() const { return m_pending; }

    void appendStrokeAt(const QPointF& normalized) {
        if (m_syncing || m_pending.strokes.size() >= kMaxBrushStrokes) return;
        m_pending.strokes.append(make_stroke(
            std::clamp(normalized.x(), 0.0, 1.0), std::clamp(normalized.y(), 0.0, 1.0),
            m_pending.diameter, m_pending.hardness, m_pending.opacity, m_pending.exposure));
        preview();
    }

    void reject() override {
        if (m_onPreview) m_onPreview(m_baseline);
        if (m_onMode) m_onMode(false);
        m_syncing = true;
        m_pending = m_baseline;
        setControls(m_pending);
        updateStatus();
        updateButtons();
        m_syncing = false;
        QDialog::reject();
    }

private:
    void setControls(const BrushSettings& settings) {
        const BrushSettings cfg = canonical_settings(settings);
        m_diameter->setValue(cfg.diameter * 100.0);
        m_hardness->setValue(cfg.hardness * 100.0);
        m_opacity->setValue(cfg.opacity * 100.0);
        m_exposure->setValue(cfg.exposure);
    }

    void toolChanged() {
        if (m_syncing) return;
        m_pending.diameter = m_diameter->value() / 100.0;
        m_pending.hardness = m_hardness->value() / 100.0;
        m_pending.opacity = m_opacity->value() / 100.0;
        m_pending.exposure = m_exposure->value();
        m_pending = normalized_brush_settings(m_pending);
        if (m_onPreview) m_onPreview(m_pending);
        updateButtons();
    }

    void preview() {
        if (m_onPreview) m_onPreview(m_pending);
        updateStatus();
        updateButtons();
    }

    void undoLast() {
        if (m_pending.strokes.isEmpty()) return;
        m_pending.strokes.removeLast();
        preview();
    }

    void clearStrokes() {
        if (m_pending.strokes.isEmpty()) return;
        m_pending.strokes.clear();
        preview();
    }

    void resetAll() {
        const BrushSettings defaults = default_brush_settings();
        if (same_brush_settings(m_pending, defaults)) {
            m_syncing = true;
            setControls(defaults);
            m_syncing = false;
            updateStatus();
            updateButtons();
            return;
        }
        m_pending = defaults;
        m_syncing = true;
        setControls(defaults);
        m_syncing = false;
        preview();
    }

    void updateStatus() {
        set_localized_text(m_status, QStringLiteral("Strokes: %1").arg(m_pending.strokes.size()));
    }

    void updateButtons() {
        m_undo->setEnabled(!m_pending.strokes.isEmpty());
        m_clear->setEnabled(!m_pending.strokes.isEmpty());
        m_reset->setEnabled(!same_brush_settings(m_pending, default_brush_settings()));
    }

    PreviewCallback m_onPreview;
    ApplyCallback m_applyCallback;
    ModeCallback m_onMode;
    QCheckBox* m_paint = nullptr;
    QDoubleSpinBox* m_diameter = nullptr;
    QDoubleSpinBox* m_hardness = nullptr;
    QDoubleSpinBox* m_opacity = nullptr;
    QDoubleSpinBox* m_exposure = nullptr;
    QLabel* m_status = nullptr;
    QPushButton* m_undo = nullptr;
    QPushButton* m_clear = nullptr;
    QPushButton* m_reset = nullptr;
    BrushSettings m_pending;
    BrushSettings m_baseline;
    bool m_syncing = false;
};

namespace {

QPointer<QObject> g_brush_controller;

class BrushController final : public QObject {
public:
    explicit BrushController(QWidget* parent) : QObject(parent), m_parent(parent) {
        g_brush_controller = this;
        connect_canvas();
        apply_to_canvas(m_parent, m_applied);
    }

    ~BrushController() override {
        if (g_brush_controller == this) g_brush_controller = nullptr;
    }

    BrushSettings settings() const { return m_applied; }

    void addToMenu(QMenu* menu) {
        if (!menu) return;
        QAction* action = new QAction(QStringLiteral("Retouch &Brush..."), this);
        action->setToolTip(QStringLiteral(
            "Add local exposure dabs to exported output; empty strokes leave output unchanged."));
        connect(action, &QAction::triggered, this, [this]() { openDialog(); });
        menu->addAction(action);
        m_resetAction = new QAction(QStringLiteral("Reset Retouch &Brush"), this);
        m_resetAction->setToolTip(QStringLiteral(
            "Clear local exposure strokes and restore unannotated output."));
        connect(m_resetAction, &QAction::triggered, this, [this]() { reset(); });
        menu->addAction(m_resetAction);
        updateResetAction();
    }

    void setSettings(const BrushSettings& settings) {
        m_applied = canonical_settings(settings);
        apply_to_canvas(m_parent, m_applied);
        updateResetAction();
        if (m_dialog && m_dialog->isVisible()) {
            auto* dialog = static_cast<BrushDialog*>(m_dialog.data());
            dialog->syncFrom(m_applied);
            if (auto* canvas = canvas_widget()) {
                canvas->setBrushSettings(dialog->pending());
                canvas->setBrushMode(dialog->paintEnabled());
            }
        }
    }

    void openDialog() {
        connect_canvas();
        if (!m_dialog) {
            auto* dialog = new BrushDialog(m_parent);
            dialog->setCallbacks(
                [this](const BrushSettings& value) { preview(value); },
                [this](const BrushSettings& value) { commit(value); },
                [this](bool on) { if (auto* canvas = canvas_widget()) canvas->setBrushMode(on); });
            connect(dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
            m_dialog = dialog;
        }
        auto* dialog = static_cast<BrushDialog*>(m_dialog.data());
        dialog->syncFrom(m_applied);
        dialog->setPaintEnabled(true);
        if (auto* canvas = canvas_widget()) {
            canvas->setBrushSettings(dialog->pending());
            canvas->setBrushMode(true);
        }
        dialog->show();
        dialog->raise();
        dialog->activateWindow();
    }

    void reset() {
        m_applied = default_brush_settings();
        apply_to_canvas(m_parent, m_applied);
        if (auto* canvas = canvas_widget()) canvas->setBrushMode(false);
        updateResetAction();
        if (m_dialog && m_dialog->isVisible()) {
            auto* dialog = static_cast<BrushDialog*>(m_dialog.data());
            dialog->syncFrom(m_applied);
            dialog->setPaintEnabled(false);
        }
    }

private:
    CanvasWidget* canvas_widget() const {
        return m_parent ? m_parent->findChild<::CanvasWidget*>() : nullptr;
    }

    void connect_canvas() {
        CanvasWidget* canvas = canvas_widget();
        if (!canvas || m_connectedCanvas == canvas) return;
        m_connectedCanvas = canvas;
        connect(canvas, &CanvasWidget::brushDabPainted, this,
                [this](const QPointF& normalized) { handleCanvasDab(normalized); });
    }

    void handleCanvasDab(const QPointF& normalized) {
        if (!m_dialog || !m_dialog->isVisible()) return;
        auto* dialog = static_cast<BrushDialog*>(m_dialog.data());
        if (!dialog->paintEnabled()) return;
        dialog->appendStrokeAt(normalized);
    }

    static void apply_to_canvas(QWidget* parent, const BrushSettings& settings) {
        if (!parent) return;
        if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
            canvas->setBrushSettings(settings);
            canvas->update();
        }
    }

    void preview(const BrushSettings& settings) {
        apply_to_canvas(m_parent, settings);
    }

    void commit(const BrushSettings& settings) {
        m_applied = canonical_settings(settings);
        apply_to_canvas(m_parent, m_applied);
        if (auto* canvas = canvas_widget()) canvas->setBrushMode(false);
        updateResetAction();
    }

    void updateResetAction() {
        if (m_resetAction) {
            m_resetAction->setEnabled(!same_brush_settings(m_applied, default_brush_settings()));
        }
    }

    QWidget* m_parent = nullptr;
    BrushSettings m_applied;
    QPointer<QDialog> m_dialog;
    QPointer<CanvasWidget> m_connectedCanvas;
    QAction* m_resetAction = nullptr;
};

BrushController* active_controller(const QWidget* parent) {
    Q_UNUSED(parent);
    return static_cast<BrushController*>(g_brush_controller.data());
}

}  // namespace

void install_brush_controls(QWidget* parent, QMenu* menu) {
    if (!parent || !menu || !g_brush_controller.isNull()) return;
    auto* controller = new BrushController(parent);
    controller->addToMenu(menu);
}

BrushSettings brush_snapshot(const QWidget* parent) {
    const BrushController* controller = active_controller(parent);
    return controller ? controller->settings() : default_brush_settings();
}

bool brush_is_active(const QWidget* parent) {
    return brush_active(brush_snapshot(parent));
}

void set_brush_settings(QWidget* parent, const BrushSettings& settings) {
    if (BrushController* controller = active_controller(parent)) {
        controller->setSettings(settings);
    } else if (parent) {
        if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
            canvas->setBrushSettings(canonical_settings(settings));
            canvas->update();
        }
    }
}

QString brush_preference_string(const QWidget* parent) {
    const BrushSettings settings = brush_snapshot(parent);
    return QString::fromUtf8(
        QJsonDocument(settings_to_json(settings)).toJson(QJsonDocument::Compact));
}

void restore_brush_preference(QWidget* parent, const QString& value) {
    if (value.trimmed().isEmpty()) return;
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(value.toUtf8(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) return;
    BrushSettings parsed;
    if (!parse_settings_json(doc.object(), &parsed)) return;
    set_brush_settings(parent, parsed);
}

void store_brush_project_settings(QWidget* parent, QJsonObject* settings) {
    if (!settings) return;
    settings->insert(QStringLiteral("native_gui_brush"), settings_to_json(brush_snapshot(parent)));
}

bool parse_brush_project_settings(const QJsonObject& settings, BrushSettings* out) {
    if (!out) return false;
    if (!settings.contains(QStringLiteral("native_gui_brush"))) {
        *out = default_brush_settings();
        return true;
    }
    const QJsonValue value = settings.value(QStringLiteral("native_gui_brush"));
    if (!value.isObject()) return false;
    return parse_settings_json(value.toObject(), out);
}

bool restore_brush_project_settings(QWidget* parent, const QJsonObject& settings) {
    BrushSettings parsed;
    if (!parse_brush_project_settings(settings, &parsed)) return false;
    set_brush_settings(parent, parsed);
    return true;
}

void run_brush_smoke_impl(
        QWidget* parent,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath,
        const QStringList& inputs) {
    auto fail = [](const QString& message) { smoke_fail(message); };
    BrushController* controller = active_controller(parent);
    if (!parent || !controller || !exportFn) {
        fail(QStringLiteral("brush controls were not installed"));
        return;
    }
    const BrushSettings original = controller->settings();
    const AnnotationSettings originalAnnotation = annotation_snapshot(parent);
    const ScaleBarSettings originalScalebar = scalebar_snapshot(parent);
    QStringList suffixes = {QStringLiteral("png"), QStringLiteral("tif"), QStringLiteral("jpg"),
                            QStringLiteral("bmp")};
    if (QImageWriter::supportedImageFormats().contains("webp")) suffixes << QStringLiteral("webp");
    const QStringList tags = {QStringLiteral("off"), QStringLiteral("on"), QStringLiteral("off2"),
                              QStringLiteral("single"), QStringLiteral("undo"),
                              QStringLiteral("combo"), QStringLiteral("overlays"),
                              QStringLiteral("brushonly"), QStringLiteral("batch")};
    auto cleanup = [&]() {
        for (const QString& suffix : suffixes) {
            for (const QString& tag : tags) {
                QFile::remove(basePath + QStringLiteral(".") + tag + QStringLiteral(".") + suffix);
            }
        }
        QFile::remove(basePath + QStringLiteral(".ini"));
    };
    auto restore = [&]() {
        set_brush_settings(parent, original);
        set_annotation_settings(parent, originalAnnotation);
        set_scalebar_settings(parent, originalScalebar);
        cleanup();
    };
    auto fail_and_restore = [&](const QString& message) {
        fail(message);
        restore();
    };
    cleanup();

    // Synthetic checks: hard vs soft falloff, opacity-folded gain, exposure clipping,
    // and sequential stroke application through the shared native kernels.
    {
        const BrushStroke hardStroke = make_stroke(0.5, 0.5, 0.5, 1.0, 1.0, 1.0);
        const BrushStroke softStroke = make_stroke(0.5, 0.5, 0.5, 0.0, 1.0, 1.0);
        BrushSettings hard;
        hard.strokes.append(hardStroke);
        BrushSettings soft = hard;
        soft.strokes.clear();
        soft.strokes.append(softStroke);
        const QImage gray = uniform_image(128, 128, 128);
        const QImage hardOut = apply_brush_overlay(gray, hard);
        const QImage softOut = apply_brush_overlay(gray, soft);
        if (hardOut.format() != QImage::Format_ARGB32 || qAlpha(hardOut.pixel(64, 64)) != 255
                || channel_value(hardOut, 64, 64) != 255) {
            fail_and_restore(QStringLiteral("hard brush mask center or alpha mismatch"));
            return;
        }
        const int hardEdge = channel_value(hardOut, 88, 64);
        const int softEdge = channel_value(softOut, 88, 64);
        if (hardEdge != 255 || softEdge == hardEdge || softEdge <= 128 || softEdge >= 240) {
            fail_and_restore(QStringLiteral("soft brush mask falloff mismatch hard=%1 soft=%2")
                .arg(hardEdge).arg(softEdge));
            return;
        }
        BrushSettings opacity;
        opacity.strokes.append(make_stroke(0.5, 0.5, 0.5, 1.0, 0.5, 1.0));
        const int opacityValue = channel_value(
            apply_brush_overlay(uniform_image(128, 128, 100), opacity), 64, 64);
        if (opacityValue < 149 || opacityValue > 151) {
            fail_and_restore(QStringLiteral("brush opacity was not folded into the mask"));
            return;
        }
        BrushSettings bright;
        bright.strokes.append(make_stroke(0.5, 0.5, 0.5, 1.0, 1.0, 2.0));
        const int clippedHigh = channel_value(
            apply_brush_overlay(uniform_image(128, 128, 200), bright), 64, 64);
        BrushSettings dark;
        dark.strokes.append(make_stroke(0.5, 0.5, 0.5, 1.0, 1.0, -2.0));
        const int clippedLow = channel_value(
            apply_brush_overlay(uniform_image(128, 128, 200), dark), 64, 64);
        if (clippedHigh != 255 || clippedLow != 50) {
            fail_and_restore(QStringLiteral("brush exposure clipping mismatch"));
            return;
        }
        BrushSettings sequential;
        sequential.strokes.append(make_stroke(0.5, 0.5, 0.5, 1.0, 1.0, 1.0));
        sequential.strokes.append(make_stroke(0.5, 0.5, 0.5, 1.0, 1.0, 1.0));
        const int seqValue = channel_value(
            apply_brush_overlay(uniform_image(128, 128, 100), sequential), 64, 64);
        if (seqValue != 255) {
            fail_and_restore(QStringLiteral("sequential brush stroke gain mismatch"));
            return;
        }
    }

    set_brush_settings(parent, default_brush_settings());
    set_annotation_settings(parent, default_annotation_settings());
    set_scalebar_settings(parent, default_scalebar_settings());
    QList<QByteArray> baselineBytes;
    for (const QString& suffix : suffixes) {
        const QString path = basePath + QStringLiteral(".off.") + suffix;
        if (!exportFn(path)) {
            fail_and_restore(QStringLiteral("baseline export failed for ") + suffix);
            return;
        }
        const QByteArray bytes = read_file_bytes(path);
        if (bytes.isEmpty()) {
            fail_and_restore(QStringLiteral("baseline export produced empty bytes for ") + suffix);
            return;
        }
        baselineBytes.append(bytes);
    }

    BrushSettings test;
    test.diameter = 0.35;
    test.hardness = 0.5;
    test.opacity = 0.8;
    test.exposure = 1.25;
    test.strokes.append(make_stroke(0.35, 0.35, 0.4, 0.5, 0.8, 1.25));
    test.strokes.append(make_stroke(0.65, 0.65, 0.3, 0.0, 1.0, -1.0));
    set_brush_settings(parent, test);
    if (!same_brush_settings(brush_snapshot(parent), canonical_settings(test))) {
        fail_and_restore(QStringLiteral("brush settings did not roundtrip"));
        return;
    }
    for (int i = 0; i < suffixes.size(); ++i) {
        const QString suffix = suffixes.at(i);
        const QString onPath = basePath + QStringLiteral(".on.") + suffix;
        const QString offPath = basePath + QStringLiteral(".off.") + suffix;
        set_brush_settings(parent, test);
        if (!exportFn(onPath)) {
            fail_and_restore(QStringLiteral("brush export failed for ") + suffix);
            return;
        }
        const QByteArray onBytes = read_file_bytes(onPath);
        if (onBytes.isEmpty() || onBytes == baselineBytes.at(i)) {
            fail_and_restore(QStringLiteral("brush did not change output for ") + suffix);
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
                fail_and_restore(QStringLiteral("brush TIFF dimensions or bit depth mismatch"));
                return;
            }
        } else {
            QImageReader offReader(offPath);
            QImageReader onReader(onPath);
            const QImage offImage = offReader.read();
            const QImage onImage = onReader.read();
            if (offImage.isNull() || onImage.isNull() || offImage.size() != onImage.size()
                    || !image_differs(offImage, onImage)) {
                fail_and_restore(QStringLiteral("brush did not visibly change pixels for ") + suffix);
                return;
            }
        }
        BrushSettings empty = test;
        empty.strokes.clear();
        set_brush_settings(parent, empty);
        const QString off2Path = basePath + QStringLiteral(".off2.") + suffix;
        if (!exportFn(off2Path)) {
            fail_and_restore(QStringLiteral("brush clear export failed for ") + suffix);
            return;
        }
        const QByteArray off2Bytes = read_file_bytes(off2Path);
        if (off2Bytes != baselineBytes.at(i)) {
            fail_and_restore(QStringLiteral("clearing brush strokes did not restore exact bytes for ") + suffix);
            return;
        }
    }

    BrushSettings single = test;
    single.strokes.removeLast();
    const QString onPng = basePath + QStringLiteral(".on.png");
    const QString offPng = basePath + QStringLiteral(".off.png");
    const QString singlePath = basePath + QStringLiteral(".single.png");
    const QString undoPath = basePath + QStringLiteral(".undo.png");
    set_brush_settings(parent, single);
    if (!exportFn(singlePath)) {
        fail_and_restore(QStringLiteral("single-stroke brush export failed"));
        return;
    }
    set_brush_settings(parent, test);
    if (!exportFn(onPng)) {
        fail_and_restore(QStringLiteral("two-stroke brush export failed"));
        return;
    }
    set_brush_settings(parent, single);
    if (!exportFn(undoPath)) {
        fail_and_restore(QStringLiteral("undo brush export failed"));
        return;
    }
    const QByteArray onBytes = read_file_bytes(onPng);
    const QByteArray singleBytes = read_file_bytes(singlePath);
    const QByteArray undoBytes = read_file_bytes(undoPath);
    if (onBytes.isEmpty() || singleBytes.isEmpty() || undoBytes.isEmpty()
            || singleBytes == baselineBytes.at(0) || onBytes == singleBytes
            || undoBytes != singleBytes) {
        fail_and_restore(QStringLiteral("brush undo last stroke did not restore the prior state"));
        return;
    }

    AnnotationSettings annotationTest;
    annotationTest.enabled = true;
    annotationTest.text = QStringLiteral("WM");
    annotationTest.position = QStringLiteral("top_left");
    annotationTest.opacity = 0.85;
    annotationTest.sizePercent = 12.0;
    annotationTest.color = QStringLiteral("white");
    ScaleBarSettings scalebarTest;
    scalebarTest.enabled = true;
    scalebarTest.umPerPixel = 0.5;
    scalebarTest.position = QStringLiteral("bottom-right");
    scalebarTest.color = QStringLiteral("white");
    scalebarTest.fontSize = 12.0;
    const QString comboPath = basePath + QStringLiteral(".combo.png");
    const QString overlaysPath = basePath + QStringLiteral(".overlays.png");
    const QString brushOnlyPath = basePath + QStringLiteral(".brushonly.png");
    set_brush_settings(parent, test);
    set_annotation_settings(parent, annotationTest);
    set_scalebar_settings(parent, scalebarTest);
    if (!exportFn(comboPath)) {
        fail_and_restore(QStringLiteral("composed brush/watermark/scalebar export failed"));
        return;
    }
    set_brush_settings(parent, default_brush_settings());
    if (!exportFn(overlaysPath)) {
        fail_and_restore(QStringLiteral("watermark/scalebar overlay export failed"));
        return;
    }
    set_brush_settings(parent, test);
    set_annotation_settings(parent, default_annotation_settings());
    set_scalebar_settings(parent, default_scalebar_settings());
    if (!exportFn(brushOnlyPath)) {
        fail_and_restore(QStringLiteral("brush-only export failed"));
        return;
    }
    const QByteArray comboBytes = read_file_bytes(comboPath);
    const QByteArray overlayBytes = read_file_bytes(overlaysPath);
    const QByteArray brushOnlyBytes = read_file_bytes(brushOnlyPath);
    if (comboBytes.isEmpty() || overlayBytes.isEmpty() || brushOnlyBytes.isEmpty()
            || comboBytes == overlayBytes || comboBytes == brushOnlyBytes
            || overlayBytes == brushOnlyBytes) {
        fail_and_restore(QStringLiteral("brush did not compose distinctly with watermark/scalebar"));
        return;
    }

    set_brush_settings(parent, test);
    const QString preference = brush_preference_string(parent);
    if (preference.isEmpty()) {
        fail_and_restore(QStringLiteral("brush preference serialization failed"));
        return;
    }
    const QString iniPath = basePath + QStringLiteral(".ini");
    QFile::remove(iniPath);
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        settings.setValue(QStringLiteral("native-gui/brush"), preference);
        settings.sync();
    }
    {
        QSettings settings(iniPath, QSettings::IniFormat);
        set_brush_settings(parent, default_brush_settings());
        restore_brush_preference(parent, settings.value(QStringLiteral("native-gui/brush")).toString());
        if (!same_brush_settings(brush_snapshot(parent), canonical_settings(test))) {
            fail_and_restore(QStringLiteral("brush preference did not roundtrip through QSettings"));
            return;
        }
    }
    QFile::remove(iniPath);

    set_brush_settings(parent, test);
    QJsonObject projectSettings;
    store_brush_project_settings(parent, &projectSettings);
    const QJsonObject brushObject = projectSettings.value(QStringLiteral("native_gui_brush")).toObject();
    if (brushObject.isEmpty() || brushObject.value(QStringLiteral("version")).toInt() != 1
            || brushObject.value(QStringLiteral("strokes")).toArray().size() != 2) {
        fail_and_restore(QStringLiteral("brush project settings serialization failed"));
        return;
    }
    set_brush_settings(parent, default_brush_settings());
    if (!restore_brush_project_settings(parent, projectSettings)
            || !same_brush_settings(brush_snapshot(parent), canonical_settings(test))) {
        fail_and_restore(QStringLiteral("brush project settings did not roundtrip"));
        return;
    }
    {
        QJsonArray badStrokes;
        badStrokes.append(QStringLiteral("not-an-object"));
        QJsonObject badObject = brushObject;
        badObject.insert(QStringLiteral("strokes"), badStrokes);
        QJsonObject badSettings;
        badSettings.insert(QStringLiteral("native_gui_brush"), badObject);
        set_brush_settings(parent, default_brush_settings());
        if (restore_brush_project_settings(parent, badSettings)
                || brush_is_active(parent) || !brush_snapshot(parent).strokes.isEmpty()) {
            fail_and_restore(QStringLiteral("malformed brush project stroke was accepted"));
            return;
        }
    }
    const QList<QPair<QString, QJsonValue>> badCases = {
        {QStringLiteral("non-object"), QJsonValue(QStringLiteral("bad"))},
        {QStringLiteral("version"), QJsonValue(2)},
        {QStringLiteral("strokes-not-array"), QJsonValue(QStringLiteral("bad"))},
    };
    for (const auto& item : badCases) {
        QJsonObject badObject = brushObject;
        if (item.first == QStringLiteral("non-object")) {
            QJsonObject badSettings;
            badSettings.insert(QStringLiteral("native_gui_brush"), item.second);
            set_brush_settings(parent, default_brush_settings());
            if (restore_brush_project_settings(parent, badSettings)) {
                fail_and_restore(QStringLiteral("malformed brush project config was accepted"));
                return;
            }
        } else if (item.first == QStringLiteral("version")) {
            badObject.insert(QStringLiteral("version"), item.second);
            QJsonObject badSettings;
            badSettings.insert(QStringLiteral("native_gui_brush"), badObject);
            set_brush_settings(parent, default_brush_settings());
            if (restore_brush_project_settings(parent, badSettings)) {
                fail_and_restore(QStringLiteral("unsupported brush project version was accepted"));
                return;
            }
        } else {
            badObject.insert(QStringLiteral("strokes"), item.second);
            QJsonObject badSettings;
            badSettings.insert(QStringLiteral("native_gui_brush"), badObject);
            set_brush_settings(parent, default_brush_settings());
            if (restore_brush_project_settings(parent, badSettings)) {
                fail_and_restore(QStringLiteral("non-array brush strokes were accepted"));
                return;
            }
        }
    }
    const QList<QPair<QString, QJsonValue>> outOfRange = {
        {QStringLiteral("x"), QJsonValue(1.5)},
        {QStringLiteral("y"), QJsonValue(-0.01)},
        {QStringLiteral("diameter"), QJsonValue(0.0)},
        {QStringLiteral("hardness"), QJsonValue(1.2)},
        {QStringLiteral("opacity"), QJsonValue(-0.1)},
        {QStringLiteral("exposure"), QJsonValue(2.1)},
        {QStringLiteral("x"), QJsonValue(QStringLiteral("0.5"))},
    };
    for (const auto& item : outOfRange) {
        QJsonObject badObject = brushObject;
        QJsonArray strokes = badObject.value(QStringLiteral("strokes")).toArray();
        QJsonObject stroke = strokes.at(0).toObject();
        stroke.insert(item.first, item.second);
        strokes.replace(0, stroke);
        badObject.insert(QStringLiteral("strokes"), strokes);
        QJsonObject badSettings;
        badSettings.insert(QStringLiteral("native_gui_brush"), badObject);
        set_brush_settings(parent, default_brush_settings());
        if (restore_brush_project_settings(parent, badSettings) || brush_is_active(parent)) {
            fail_and_restore(QStringLiteral("out-of-range brush stroke was accepted: ") + item.first);
            return;
        }
    }
    {
        QJsonObject badObject = brushObject;
        badObject.insert(QStringLiteral("diameter"), 2.0);
        QJsonObject badSettings;
        badSettings.insert(QStringLiteral("native_gui_brush"), badObject);
        set_brush_settings(parent, default_brush_settings());
        if (restore_brush_project_settings(parent, badSettings)) {
            fail_and_restore(QStringLiteral("out-of-range brush tool diameter was accepted"));
            return;
        }
    }
    {
        QJsonObject badObject = brushObject;
        QJsonArray bigStrokes;
        const QJsonObject templateStroke = brushObject.value(QStringLiteral("strokes"))
            .toArray().at(0).toObject();
        for (int i = 0; i <= kMaxBrushStrokes; ++i) bigStrokes.append(templateStroke);
        badObject.insert(QStringLiteral("strokes"), bigStrokes);
        QJsonObject badSettings;
        badSettings.insert(QStringLiteral("native_gui_brush"), badObject);
        set_brush_settings(parent, default_brush_settings());
        if (restore_brush_project_settings(parent, badSettings)) {
            fail_and_restore(QStringLiteral("oversized brush stroke list was accepted"));
            return;
        }
    }
    {
        set_brush_settings(parent, test);
        restore_brush_preference(parent, QStringLiteral(
            "{\"version\":1,\"diameter\":0.08,\"hardness\":0.4,\"opacity\":1.0,"
            "\"exposure\":0.5,\"strokes\":[{\"x\":2.0,\"y\":0.5,\"diameter\":0.1,"
            "\"hardness\":0.4,\"opacity\":1.0,\"exposure\":0.5}]}"));
        if (!same_brush_settings(brush_snapshot(parent), canonical_settings(test))) {
            fail_and_restore(QStringLiteral("malformed QSettings brush preference mutated active strokes"));
            return;
        }
    }

    of_fuse_options_t batchFuse{};
    if (of_fuse_options_init_defaults(&batchFuse) != OF_STATUS_OK) {
        fail_and_restore(QStringLiteral("batch fuse defaults failed"));
        return;
    }
    const QString batchPath = basePath + QStringLiteral(".batch.png");
    BatchJob snapshot = batch_job_snapshot(
        inputs, 1, 90, false, 0, 0, 0, 0, batchFuse, of_tone_settings_t{},
        default_annotation_settings(), default_scalebar_settings(), canonical_settings(test));
    snapshot.outputPath = batchPath;
    if (!same_brush_settings(snapshot.brush, canonical_settings(test))) {
        fail_and_restore(QStringLiteral("batch job brush snapshot did not roundtrip"));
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
        fail_and_restore(QStringLiteral("batch brush overlay export failed: ") + batchMessage);
        return;
    }
    {
        QImageReader reader(batchPath);
        if (!reader.canRead() || reader.read().isNull()) {
            fail_and_restore(QStringLiteral("batch brush output image did not decode"));
            return;
        }
    }

    restore();
}

bool run_brush_smoke_or_exit(
        QWidget* parent,
        const std::function<bool(const QString&)>& exportFn,
        const QString& basePath,
        const QStringList& inputs) {
    g_brush_smoke_failed = false;
    run_brush_smoke_impl(parent, exportFn, basePath, inputs);
    return !g_brush_smoke_failed;
}

}  // namespace openfocus::native_gui
