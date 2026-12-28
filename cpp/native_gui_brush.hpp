#pragma once

#include <QImage>
#include <QJsonObject>
#include <QList>
#include <QRectF>
#include <QString>
#include <QStringList>

#include <functional>

class QMenu;
class QWidget;

namespace openfocus::native_gui {

// One non-destructive local exposure dab in normalized output coordinates.
// x/y map to [0, 1] across the exported output (cropped output when a crop is
// active); diameter is a fraction of the output short edge. The local gain is
// 2**exposure EV with opacity folded into the brush mask.
struct BrushStroke {
    double x = 0.5;
    double y = 0.5;
    double diameter = 0.08;
    double hardness = 0.4;
    double opacity = 1.0;
    double exposure = 0.5;
};

struct BrushSettings {
    QList<BrushStroke> strokes;
    double diameter = 0.08;
    double hardness = 0.4;
    double opacity = 1.0;
    double exposure = 0.5;
};

BrushSettings default_brush_settings();
BrushSettings normalized_brush_settings(const BrushSettings& settings);
bool same_brush_stroke(const BrushStroke& a, const BrushStroke& b);
bool same_brush_settings(const BrushSettings& a, const BrushSettings& b);
bool brush_active(const BrushSettings& settings);

bool brush_is_active(const QWidget* parent);
BrushSettings brush_snapshot(const QWidget* parent);
void set_brush_settings(QWidget* parent, const BrushSettings& settings);
void install_brush_controls(QWidget* parent, QMenu* menu);

QString brush_preference_string(const QWidget* parent);
void restore_brush_preference(QWidget* parent, const QString& value);
void store_brush_project_settings(QWidget* parent, QJsonObject* settings);
bool parse_brush_project_settings(const QJsonObject& settings, BrushSettings* out);
bool restore_brush_project_settings(QWidget* parent, const QJsonObject& settings);

// Applies all strokes sequentially to a copy of image (ARGB32 for exports;
// other 32-bit formats are converted) and returns the result. imageRegion maps
// normalized output coordinates into image pixel coordinates; an empty rect
// means the whole image. Empty stroke lists return the image without copying.
QImage apply_brush_overlay(
    QImage image,
    const BrushSettings& settings,
    const QRectF& imageRegion = QRectF());

bool run_brush_smoke_or_exit(
    QWidget* parent,
    const std::function<bool(const QString&)>& exportFn,
    const QString& basePath,
    const QStringList& inputs = QStringList{});

}  // namespace openfocus::native_gui
