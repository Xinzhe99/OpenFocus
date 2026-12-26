#pragma once

#include <QJsonObject>
#include <QString>
#include <functional>

#include "openfocus_c_api.h"

class QCheckBox;
class QComboBox;
class QFormLayout;
class QSettings;
class QSpinBox;
class QWidget;

namespace openfocus::native_gui {

struct RenderSettingsControls {
    QCheckBox* reverseOrder = nullptr;
    QCheckBox* baseFrameCorrect = nullptr;
    QCheckBox* sharpenOutput = nullptr;
    QSpinBox* sharpenStrength = nullptr;
    QComboBox* alignment = nullptr;
};

// Adds reverse-order, base-frame correction, and output-sharpen controls to the
// native render form. The alignment combo is referenced for smoke validation.
RenderSettingsControls* add_render_settings(
    QWidget* parent, QFormLayout* form, QComboBox* alignment);

void reset_render_settings(const RenderSettingsControls* controls);
void apply_render_settings_to_options(
    const RenderSettingsControls* controls, of_fuse_options_t* opts);
void load_render_settings(const RenderSettingsControls* controls, QSettings& settings);
void save_render_settings(const RenderSettingsControls* controls, QSettings& settings);
void load_render_settings_project(
    const RenderSettingsControls* controls, const QJsonObject& settings);
void store_render_settings_project(
    const RenderSettingsControls* controls, QJsonObject* settings);

// Smoke verification for the render-settings subset: default alignment
// OpenFocus, option capture, QSettings/project/batch round-trips.
bool run_render_settings_smoke_or_exit(
    const RenderSettingsControls* controls, const QString& settingsPath,
    const std::function<of_fuse_options_t()>& captureOptions);

} // namespace openfocus::native_gui
