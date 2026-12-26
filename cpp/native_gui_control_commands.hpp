#pragma once

#include "native_gui_control.hpp"

class QComboBox;
class QDoubleSpinBox;
class QSpinBox;

namespace openfocus::native_gui {

struct RenderSettingsControls;

QJsonValue control_option_value(const ControlSnapshot& snap, const QString& name);
QJsonObject control_method_parameters(const ControlSnapshot& snap, const QString& id);
QJsonObject control_stack_info(const ControlSnapshot& snap);

bool control_apply_method(QComboBox* method, QSpinBox* radius, QSpinBox* feather,
                          QDoubleSpinBox* smoothing, const QString& id,
                          const QJsonObject& parameters, QString* error);
bool control_apply_align(QComboBox* align, const QString& id, const QJsonObject& parameters,
                         QString* error);
bool control_apply_option(QComboBox* exposure, QSpinBox* threads,
                          RenderSettingsControls* settings, bool* previewDefault,
                          const QString& name, const QJsonValue& value,
                          QJsonValue* normalized, QString* error);

ControlCommandResult handle_control_command(const QString& command, const QJsonObject& args,
                                            const ControlHost& host);

}  // namespace openfocus::native_gui
