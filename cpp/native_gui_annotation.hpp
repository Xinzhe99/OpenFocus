#pragma once

#include <QImage>
#include <QJsonObject>
#include <QString>

#include <functional>

class QPainter;
class QMenu;
class QRectF;
class QWidget;
struct of_session_t;

namespace openfocus::native_gui {

// GUI-side text watermark/caption overlay applied after session rendering.
// It implements the output-target subset of the PyQt watermark feature:
// single-position (legacy default) and tiled modes with angle and density.
// Font families, custom positions, EXIF macros, labels and source/registered
// scopes remain unsupported and are rejected during project loading.
struct AnnotationSettings {
    bool enabled = false;
    QString text;
    QString position = QStringLiteral("bottom_right");
    double opacity = 0.28;
    double sizePercent = 3.5;
    QString color = QStringLiteral("white");
    QString mode = QStringLiteral("single");
    double angle = 0.0;
    QString density = QStringLiteral("standard");
};

AnnotationSettings default_annotation_settings();
AnnotationSettings normalized_annotation_settings(const AnnotationSettings& settings);
bool same_annotation_settings(const AnnotationSettings& a, const AnnotationSettings& b);
bool annotation_active(const AnnotationSettings& settings);

bool annotation_is_active(const QWidget* parent);
AnnotationSettings annotation_snapshot(const QWidget* parent);
void set_annotation_settings(QWidget* parent, const AnnotationSettings& settings);
void install_annotation_controls(QWidget* parent, QMenu* menu);

QString annotation_preference_string(const QWidget* parent);
void restore_annotation_preference(QWidget* parent, const QString& value);
void store_annotation_project_settings(QWidget* parent, QJsonObject* settings);
bool restore_annotation_project_settings(QWidget* parent, const QJsonObject& watermark);

void paint_annotation_overlay(
    QPainter& painter,
    const QRectF& targetRect,
    const AnnotationSettings& settings);
QImage apply_annotation_overlay(QImage image, const AnnotationSettings& settings);
bool write_annotated_image(
    const QImage& image,
    const QString& path,
    const QString& format,
    int quality,
    double calibrationUmPerPixel = 0.0);
QImage session_output_image(
    of_session_t* session,
    int width,
    int height,
    bool cropped,
    int cropX,
    int cropY,
    int cropW,
    int cropH,
    QString* error = nullptr);

bool run_annotation_smoke_or_exit(
    QWidget* parent,
    const std::function<bool(const QString&)>& exportFn,
    const QString& basePath);

}  // namespace openfocus::native_gui
