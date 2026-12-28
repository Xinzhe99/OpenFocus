#pragma once

#include <QByteArray>
#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonValue>
#include <QList>
#include <QString>
#include <QStringList>

#include "native_gui_annotation.hpp"
#include "native_gui_brush.hpp"
#include "native_gui_exclude.hpp"
#include "native_gui_filename_template.hpp"
#include "native_gui_i18n.hpp"
#include "native_gui_labels.hpp"
#include "native_gui_project_guard.hpp"
#include "native_gui_render_settings.hpp"
#include "native_gui_scalebar.hpp"
#include "native_gui_templates.hpp"
#include "native_gui_theme.hpp"
#include "native_gui_tone.hpp"

#include <memory>
#include <vector>

namespace openfocus::native_gui {

struct SessionDeleter {
    void operator()(of_session_t* session) const noexcept { of_session_destroy(session); }
};
using SessionPtr = std::unique_ptr<of_session_t, SessionDeleter>;

inline int export_format_code(const QComboBox* combo) {
    if (!combo) return 0;
    const QVariant data = combo->currentData();
    return data.isValid() ? data.toInt() : combo->currentIndex();
}

inline QString settings_file() {
    if (qEnvironmentVariableIsSet("OPENFOCUS_NATIVE_GUI_SETTINGS")) {
        const QString dir = qEnvironmentVariable("OPENFOCUS_NATIVE_GUI_SETTINGS");
        if (!dir.isEmpty()) {
            QDir().mkpath(dir);
            return QDir(dir).filePath(QString("settings.ini"));
        }
    }
    const QString dataDirEnv = qEnvironmentVariable("OPENFOCUS_DATA_DIR");
    if (!dataDirEnv.isEmpty()) {
        const QString dir = QDir(QDir::cleanPath(dataDirEnv)).absolutePath();
        QDir().mkpath(dir);
        return QDir(dir).filePath(QString("settings.ini"));
    }
    const QString appDir = QCoreApplication::applicationDirPath();
    for (const QString& base : {appDir, QDir::cleanPath(appDir + QString("/.."))}) {
        if (!QFileInfo(QDir(base).filePath(QString("OpenFocus.portable"))).exists()) continue;
        const QString dataDir = QDir(base).filePath(QString("OpenFocusData"));
        if (!QDir().mkpath(dataDir)) continue;
        QFile probe(QDir(dataDir).filePath(QString(".write_test")));
        if (!probe.open(QIODevice::WriteOnly)) continue;
        probe.write("ok");
        probe.close();
        probe.remove();
        return QDir(dataDir).filePath(QString("settings.ini"));
    }
    return QString();
}

inline QString serialize_recent_stacks(const QList<QStringList>& stacks) {
    QJsonArray root;
    for (const QStringList& stack : stacks) {
        QJsonArray item;
        for (const QString& path : stack) item.append(path);
        root.append(item);
    }
    return QString::fromUtf8(QJsonDocument(root).toJson(QJsonDocument::Compact));
}

inline QList<QStringList> parse_recent_stacks(const QString& value, int limit = 8) {
    QList<QStringList> stacks;
    const QJsonDocument recent = QJsonDocument::fromJson(value.toUtf8());
    if (!recent.isArray()) return stacks;
    for (const QJsonValue& entry : recent.array()) {
        if (stacks.size() >= limit) break;
        if (!entry.isArray()) continue;
        QStringList stack;
        for (const QJsonValue& path : entry.toArray()) {
            const QString text = path.toString();
            if (!text.isEmpty()) stack.append(text);
        }
        if (!stack.isEmpty()) stacks.append(stack);
    }
    return stacks;
}

inline QString fusion_method_name(int index) {
    switch (index) {
        case 0: return QString("openfocus_a");
        case 1: return QString("openfocus_b");
        case 2: return QString("openfocus_c");
        default: return QString();
    }
}

inline int fusion_method_index(const QString& name) {
    if (name == QString("openfocus_a")) return 0;
    if (name == QString("openfocus_b")) return 1;
    if (name == QString("openfocus_c")) return 2;
    return -1;
}

inline QString alignment_method_name(int index) {
    if (index == 1) return QString("ecc");
    if (index == 2) return QString("openfocus");
    return QString("none");
}

inline int alignment_method_index(const QString& name) {
    if (name == QString("none")) return 0;
    if (name == QString("ecc")) return 1;
    if (name == QString("openfocus")) return 2;
    return -1;
}

struct NativeProjectUiSettings {
    LabelsSettings labels;
    AnnotationSettings watermark;
    ScaleBarSettings scalebar;
    BrushSettings brush;
    of_tone_settings_t tone{};
};

inline bool parse_native_project_ui_settings(
        const QJsonObject& root, NativeProjectUiSettings* out, QString* error) {
    if (!out) return false;
    const QJsonObject settings = root.value(QStringLiteral("settings")).toObject();
    QString labelsError;
    if (!parse_labels_project_json(root.value(QStringLiteral("labels")).toObject(),
                                   &out->labels, &labelsError)) {
        if (error) {
            *error = labelsError.isEmpty()
                ? QStringLiteral("Native GUI does not support this label project configuration.")
                : labelsError;
        }
        return false;
    }
    if (!parse_annotation_project_settings(settings.value(QStringLiteral("watermark")).toObject(),
                                           &out->watermark)) {
        if (error) *error = QStringLiteral("Native GUI does not support this watermark project configuration.");
        return false;
    }
    if (!parse_scalebar_project_settings(settings, &out->scalebar)) {
        if (error) *error = QStringLiteral("Native GUI does not support this scale-bar project configuration.");
        return false;
    }
    if (!parse_brush_project_settings(settings, &out->brush)) {
        if (error) *error = QStringLiteral("Native GUI does not support this retouch brush project configuration.");
        return false;
    }
    if (!parse_tone_project_settings(settings, &out->tone)) {
        if (error) *error = QStringLiteral("Project tone settings are invalid.");
        return false;
    }
    return true;
}

inline bool apply_native_project_ui_settings(
        QWidget* parent, of_session_t* session, const NativeProjectUiSettings& settings) {
    if (!session || of_session_set_tone_settings(session, &settings.tone) != OF_STATUS_OK) {
        return false;
    }
    set_labels_settings(parent, settings.labels);
    set_annotation_settings(parent, settings.watermark);
    set_scalebar_settings(parent, settings.scalebar);
    set_brush_settings(parent, settings.brush);
    return true;
}

inline std::vector<const char*> utf8_pointers(
    const QStringList& items, std::vector<QByteArray>& storage) {
    storage.clear();
    storage.reserve(items.size());
    for (const QString& item : items) storage.push_back(item.toUtf8());
    std::vector<const char*> pointers;
    pointers.reserve(storage.size());
    for (const QByteArray& encoded : storage) pointers.push_back(encoded.constData());
    return pointers;
}

}  // namespace openfocus::native_gui
