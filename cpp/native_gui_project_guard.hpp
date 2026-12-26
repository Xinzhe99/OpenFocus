#pragma once

#include <QJsonObject>
#include <QString>

namespace openfocus::native_gui {

// Reject v4 project fields whose non-default values the native GUI cannot
// preserve yet, so opening and re-saving never silently drops data.
bool validate_native_project_load(const QJsonObject& root, QString* error);

// Write the Python project schema defaults for unsupported fields and remove
// unsupported per-frame/root markers before native save writes the project.
void apply_native_project_save_defaults(QJsonObject* root, QJsonObject* settings);

} // namespace openfocus::native_gui
