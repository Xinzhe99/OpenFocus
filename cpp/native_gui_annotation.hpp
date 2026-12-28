#pragma once

#include <QImage>
#include <QJsonObject>
#include <QList>
#include <QString>
#include <QStringList>

#include <functional>

class QPainter;
class QMenu;
class QRectF;
class QWidget;
struct of_session_t;

namespace openfocus::native_gui {

// GUI-side text watermark/caption overlay applied after session rendering.
// It implements the output-target subset of the PyQt watermark feature:
// single-position (legacy default, five anchors plus custom x/y) and tiled
// modes with angle, density, and optional Qt font family. The bounded EXIF/file
// macro subset ({filename}, date/time, TIFF/EXIF camera tags, {frames},
// {method}, {value}) is supported in single and tiled modes; labels,
// source/registered scopes, and malformed token spellings fail closed.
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
    QString fontFamily;
    double customX = 0.95;
    double customY = 0.95;
};

// Runtime metadata used to expand EXIF/file macros in single and tiled modes.
// Persisted watermark settings keep the raw token template; this context is derived from
// the current included stack (first frame TIFF/EXIF tags + filename timestamp,
// frame count, and fusion method display name).
struct AnnotationMacroContext {
    QString filename;
    QString method;
    QString date;
    QString time;
    QString timeMs;
    QString datetime;
    // Filename-derived timestamp fields are merged during expansion only when
    // extract_time_from_filename is enabled (labels support opting out per label).
    QString filenameDate;
    QString filenameTime;
    QString filenameTimeMs;
    QString filenameDatetime;
    QString camera;
    QString lens;
    QString aperture;
    QString shutter;
    QString iso;
    QString focalLength;
    int frames = 0;
    int value = 1;
};

AnnotationSettings default_annotation_settings();
AnnotationSettings normalized_annotation_settings(const AnnotationSettings& settings);
bool same_annotation_settings(const AnnotationSettings& a, const AnnotationSettings& b);
bool annotation_active(const AnnotationSettings& settings);
AnnotationMacroContext annotation_macro_context_for_files(
    const QStringList& includedPaths, int frames, int methodIndex);
AnnotationMacroContext annotation_macro_context_for_stack(
    const QStringList& stackPaths, const QList<int>& excludedFrames, int methodIndex);
AnnotationSettings resolved_annotation_settings(
    const AnnotationSettings& settings, const AnnotationMacroContext& context);
// Expands the bounded EXIF/file macro subset in text from context. When
// preserveValueToken is true the {value} token is preserved for callers
// (labels) that expand per-frame values themselves. When
// extractTimeFromFilename is false the filename timestamp fields are ignored.
QString annotation_expand_macro_text(const QString& text, const AnnotationMacroContext& context,
                                     bool preserveValueToken = false,
                                     bool extractTimeFromFilename = true);

bool annotation_is_active(const QWidget* parent);
AnnotationSettings annotation_snapshot(const QWidget* parent);
AnnotationSettings annotation_resolved_snapshot(const QWidget* parent);
void set_annotation_settings(QWidget* parent, const AnnotationSettings& settings);
void set_annotation_macro_context(QWidget* parent, const AnnotationMacroContext& context);
AnnotationMacroContext annotation_macro_context(const QWidget* parent);
void install_annotation_controls(QWidget* parent, QMenu* menu);

QString annotation_preference_string(const QWidget* parent);
void restore_annotation_preference(QWidget* parent, const QString& value);
void store_annotation_project_settings(QWidget* parent, QJsonObject* settings);
bool parse_annotation_project_settings(const QJsonObject& watermark, AnnotationSettings* out,
                                      bool* unsupported = nullptr);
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
