#pragma once

#include <QColor>
#include <QImage>
#include <QJsonObject>
#include <QList>
#include <QString>

#include <functional>

class QPainter;
class QMenu;
class QRectF;
class QWidget;

namespace openfocus::native_gui {

// Native output-label overlay subset of Python labels_v2 / LabelConfig.
// Only output-target labels (target=output, target_stack=1), All range,
// no output_id/frame_ids, literal text and {value} expansion are supported.
struct LabelSpec {
    QString id;
    bool enabled = true;
    QString format = QStringLiteral("{value}");
    QString text;
    int startingValue = 1;
    int interval = 1;
    int xLocation = 20;
    int yLocation = 80;
    int fontSize = 80;
    QString fontFamily = QStringLiteral("Arial");
    bool transparentBg = true;
    QColor bgColor = QColor(0, 0, 0);
    QColor fontColor = QColor(255, 255, 255);
    bool extractTimeFromFilename = true;
};

struct LabelsSettings {
    QList<LabelSpec> labels;
};

LabelsSettings default_labels_settings();
LabelsSettings normalized_labels_settings(const LabelsSettings& settings);
bool same_labels_settings(const LabelsSettings& a, const LabelsSettings& b);
bool labels_active(const LabelsSettings& settings);

LabelsSettings labels_snapshot(const QWidget* parent);
void set_labels_settings(QWidget* parent, const LabelsSettings& settings);
void install_labels_controls(QWidget* parent, QMenu* menu);

QString label_text_for(const LabelSpec& label);
QJsonObject labels_settings_to_project_json(const LabelsSettings& settings);
bool parse_labels_project_json(const QJsonObject& labels, LabelsSettings* out,
                               QString* error = nullptr);
bool validate_labels_project_guard(const QJsonObject& root, QString* error = nullptr);

QString labels_preference_string(const QWidget* parent);
void restore_labels_preference(QWidget* parent, const QString& value);
QJsonObject labels_project_json(const QWidget* parent);
bool restore_labels_project_settings(QWidget* parent, const QJsonObject& labels,
                                     QString* error = nullptr);

void paint_labels_overlay(
    QPainter& painter,
    const QRectF& targetRect,
    const LabelsSettings& settings,
    int logicalWidth = 0,
    int logicalHeight = 0);
QImage apply_labels_overlay(QImage image, const LabelsSettings& settings);

bool run_labels_smoke_or_exit(
    QWidget* parent,
    const std::function<bool(const QString&)>& exportFn,
    const QString& basePath);

}  // namespace openfocus::native_gui
