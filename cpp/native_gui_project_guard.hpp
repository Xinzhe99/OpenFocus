#pragma once

#include <QJsonArray>
#include <QJsonObject>
#include <QList>
#include <QString>
#include <QStringList>

namespace openfocus::native_gui {

// Reject v4 project fields whose non-default values the native GUI cannot
// preserve yet, so opening and re-saving never silently drops data.
bool validate_native_project_load(const QJsonObject& root, QString* error);

// Write the Python project schema defaults for unsupported fields and remove
// unsupported per-frame/root markers before native save writes the project.
void apply_native_project_save_defaults(QJsonObject* root, QJsonObject* settings);

// Builds the Python project v4 sources/source_folders/frame_order arrays from
// native stack frames, preserving per-frame TIFF page indices.
void build_native_project_frame_order(
    const QStringList& stackPaths,
    const QList<int>& stackPages,
    QJsonArray* sources,
    QJsonArray* sourceFolders,
    QJsonArray* frameOrder);

// Parses a project frame_order page value (absent/null -> 0). Returns false
// with an error message for non-integral or negative page indices.
bool parse_native_frame_page(const QJsonValue& value, int* outPage, QString* error);

} // namespace openfocus::native_gui
