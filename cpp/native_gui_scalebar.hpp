#pragma once

#include <QImage>
#include <QJsonObject>
#include <QString>
#include <QStringList>

#include <functional>

class QPainter;
class QMenu;
class QRectF;
class QWidget;

namespace openfocus::native_gui {

struct ScaleBarSettings {
    bool enabled = false;
    double umPerPixel = 0.0;
    QString position = QStringLiteral("bottom-right");
    QString color = QStringLiteral("auto");
    double fontSize = 0.0;
    bool fontBold = false;
};

ScaleBarSettings default_scalebar_settings();
ScaleBarSettings normalized_scalebar_settings(const ScaleBarSettings& settings);
bool same_scalebar_settings(const ScaleBarSettings& a, const ScaleBarSettings& b);
bool scalebar_active(const ScaleBarSettings& settings);

bool scalebar_is_active(const QWidget* parent);
ScaleBarSettings scalebar_snapshot(const QWidget* parent);
void set_scalebar_settings(QWidget* parent, const ScaleBarSettings& settings);
void install_scalebar_controls(
    QWidget* parent,
    QMenu* menu,
    std::function<QString()> firstFramePath = {});

// Reads calibration from the first stack frame's TIFF metadata through the
// additive native C ABI (OF_STATUS_OK). Returns false with an English status
// message when no frame/calibration is available; nothing is persisted.
bool detect_scalebar_metadata_calibration(
    const QString& firstFramePath,
    double* umPerPixel,
    QString* error = nullptr);

QString scalebar_preference_string(const QWidget* parent);
void restore_scalebar_preference(QWidget* parent, const QString& value);
void store_scalebar_project_settings(QWidget* parent, QJsonObject* settings);
bool restore_scalebar_project_settings(QWidget* parent, const QJsonObject& settings);

void paint_scalebar_overlay(
    QPainter& painter,
    const QRectF& targetRect,
    const ScaleBarSettings& settings,
    const QImage* sampleImage = nullptr);
QImage apply_scalebar_overlay(QImage image, const ScaleBarSettings& settings);

bool run_scalebar_smoke_or_exit(
    QWidget* parent,
    const std::function<bool(const QString&)>& exportFn,
    const QString& basePath,
    const QStringList& inputs = QStringList{});

}  // namespace openfocus::native_gui
