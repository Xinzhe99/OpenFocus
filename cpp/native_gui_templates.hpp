#pragma once

#include <QJsonObject>
#include <QString>

#include <functional>

class QComboBox;
class QDoubleSpinBox;
class QMenu;
class QSpinBox;
class QWidget;

namespace openfocus::native_gui {

struct RenderSettingsControls;

struct TemplateControls {
    QComboBox* method = nullptr;
    QSpinBox* radius = nullptr;
    QSpinBox* feather = nullptr;
    QDoubleSpinBox* smoothing = nullptr;
    QComboBox* align = nullptr;
    QComboBox* exposure = nullptr;
    QSpinBox* threads = nullptr;
    RenderSettingsControls* renderSettings = nullptr;
};

// Captures/normalizes the supported subset of Python TEMPLATE_SETTINGS.
QJsonObject capture_template_settings(const TemplateControls& controls,
                                      QString* error = nullptr);

// Saves/loads Python-compatible {openfocus_template:2, settings:{...}} JSON.
// Load also accepts a project JSON (settings extracted without sources) or a
// recipe JSON with project_settings. Validation is fail-closed and atomic.
bool save_template_file(const TemplateControls& controls, const QString& path,
                        QString* error = nullptr);
bool load_template_file(const QString& path, QJsonObject* settings,
                        QString* error = nullptr);
bool apply_template_settings(const TemplateControls& controls, const QJsonObject& settings,
                             bool* changed = nullptr, QString* error = nullptr);

// Adds File-menu actions with dialogs, shortcuts, and localized callbacks.
void install_template_controls(
    QMenu* fileMenu,
    QWidget* parent,
    const TemplateControls& controls,
    std::function<QString()> initialDir,
    std::function<void(const QString&)> onSaved,
    std::function<void(const QString&)> onApplied,
    std::function<void(const QString&)> onError);

bool run_template_smoke_or_exit(const TemplateControls& controls, const QString& basePath);

}  // namespace openfocus::native_gui
