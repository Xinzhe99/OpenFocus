#include "native_gui_control_commands.hpp"

#include "native_gui_render_settings.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonValue>
#include <QSpinBox>

#include <algorithm>
#include <cmath>
#include <limits>

namespace openfocus::native_gui {
namespace {

QString method_id_for(int index) {
    static const QStringList ids = {
        QStringLiteral("openfocus_a"), QStringLiteral("openfocus_b"), QStringLiteral("openfocus_c"),
    };
    return ids.value(std::clamp(index, 0, 2), QStringLiteral("openfocus_b"));
}

QString align_id_for(int index) {
    static const QStringList ids = {
        QStringLiteral("none"), QStringLiteral("ecc"), QStringLiteral("openfocus"),
    };
    return ids.value(std::clamp(index, 0, 2), QStringLiteral("none"));
}

int method_index_for(const QString& id) {
    if (id == QStringLiteral("openfocus_a")) return 0;
    if (id == QStringLiteral("openfocus_b")) return 1;
    if (id == QStringLiteral("openfocus_c")) return 2;
    return -1;
}

int align_index_for(const QString& id) {
    if (id == QStringLiteral("none")) return 0;
    if (id == QStringLiteral("ecc")) return 1;
    if (id == QStringLiteral("openfocus")) return 2;
    return -1;
}

bool is_integer_value(const QJsonValue& value) {
    if (!value.isDouble()) return false;
    const double number = value.toDouble();
    return std::isfinite(number) && std::floor(number) == number
        && number >= -2147483648.0 && number <= 2147483647.0;
}

bool is_number_value(const QJsonValue& value) {
    if (!value.isDouble()) return false;
    const double number = value.toDouble();
    return std::isfinite(number);
}

bool ok_string_value(const QJsonValue& value, bool required, QString* out, QString* error,
                     const QString& key) {
    if (value.isUndefined() || value.isNull()) {
        if (required) {
            if (error) *error = key + QStringLiteral(" must be a non-empty string");
            return false;
        }
        return true;
    }
    if (!value.isString() || (required && value.toString().trimmed().isEmpty())) {
        if (error) *error = key + QStringLiteral(" must be a non-empty string");
        return false;
    }
    *out = value.toString();
    return true;
}

bool ok_bool_value(const QJsonObject& args, const QString& key, bool required, bool defaultValue,
                   bool* out, QString* error) {
    const QJsonValue value = args.value(key);
    if (value.isUndefined() || value.isNull()) {
        if (required) {
            if (error) *error = key + QStringLiteral(" must be a boolean");
            return false;
        }
        *out = defaultValue;
        return true;
    }
    if (!value.isBool()) {
        if (error) *error = key + QStringLiteral(" must be a boolean");
        return false;
    }
    *out = value.toBool();
    return true;
}

bool ok_integer_arg(const QJsonObject& args, const QString& key, bool required, int defaultValue,
                    int minimum, bool* present, int* out, QString* error) {
    const QJsonValue value = args.value(key);
    *present = !value.isUndefined() && !value.isNull();
    if (!*present) {
        if (required) {
            if (error) *error = key + QStringLiteral(" is required");
            return false;
        }
        *out = defaultValue;
        return true;
    }
    if (!is_integer_value(value)) {
        if (error) *error = key + QStringLiteral(" must be an integer");
        return false;
    }
    const int number = static_cast<int>(value.toDouble());
    if (number < minimum) {
        if (error) *error = QStringLiteral("%1 must be >= %2").arg(key).arg(minimum);
        return false;
    }
    *out = number;
    return true;
}

bool ok_number_arg(const QJsonObject& args, const QString& key, double defaultValue, double* out,
                   QString* error) {
    const QJsonValue value = args.value(key);
    if (value.isUndefined() || value.isNull()) {
        *out = defaultValue;
        return true;
    }
    if (!is_number_value(value)) {
        if (error) *error = key + QStringLiteral(" must be a number");
        return false;
    }
    *out = value.toDouble();
    return true;
}

QJsonObject parameter_spec(const QString& key, const QString& label, const QJsonValue& defaultValue,
                           const QJsonValue& minimum, const QJsonValue& maximum, double step,
                           int decimals) {
    return QJsonObject{
        {QStringLiteral("key"), key},
        {QStringLiteral("label"), label},
        {QStringLiteral("default"), defaultValue},
        {QStringLiteral("minimum"), minimum},
        {QStringLiteral("maximum"), maximum},
        {QStringLiteral("step"), step},
        {QStringLiteral("decimals"), decimals},
        {QStringLiteral("choices"), QJsonArray{}},
    };
}

QJsonObject stack_info_for(const ControlSnapshot& snap) {
    QJsonArray names;
    QJsonArray included;
    for (int i = 0; i < snap.stackPaths.size(); ++i) {
        names.append(QFileInfo(snap.stackPaths.at(i)).fileName());
        if (!snap.excludedFrames.contains(i)) included.append(i);
    }
    of_tiff_info_t info{};
    bool hasInfo = false;
    if (snap.session && of_session_frame_count(snap.session) > 0) {
        info = of_tiff_info_t{};
        hasInfo = of_session_frame_info(snap.session, 0, &info) == OF_STATUS_OK;
    }
    QString folder;
    if (!snap.stackPaths.isEmpty()) folder = QFileInfo(snap.stackPaths.first()).absolutePath();
    QJsonValue shape = QJsonValue::Null;
    QJsonValue dtype = QJsonValue::Null;
    if (hasInfo) {
        shape = QJsonArray{static_cast<qint64>(info.height), static_cast<qint64>(info.width), 3};
        dtype = info.bits_per_sample > 8 ? QStringLiteral("uint16") : QStringLiteral("uint8");
    }
    return QJsonObject{
        {QStringLiteral("count"), static_cast<int>(snap.stackPaths.size())},
        {QStringLiteral("names"), names},
        {QStringLiteral("included"), included},
        {QStringLiteral("folder"), folder},
        {QStringLiteral("scale"), 1.0},
        {QStringLiteral("shape"), shape},
        {QStringLiteral("dtype"), dtype},
    };
}

QJsonObject selected_output_record(const ControlSnapshot& snap, int index) {
    const int count = snap.outputs.empty() ? (snap.outputReady ? 1 : 0) : static_cast<int>(snap.outputs.size());
    if (index < 0 || index >= count) return {};
    if (!snap.outputs.empty()) {
        const ControlOutputInfo& output = snap.outputs[static_cast<size_t>(index)];
        return QJsonObject{
            {QStringLiteral("index"), index},
            {QStringLiteral("id"), output.id},
            {QStringLiteral("label"), output.label},
            {QStringLiteral("kind"), QJsonValue::Null},
            {QStringLiteral("exported"), false},
            {QStringLiteral("retouchable"), false},
            {QStringLiteral("export_path"), QJsonValue::Null},
            {QStringLiteral("shape"),
             QJsonArray{static_cast<qint64>(output.height), static_cast<qint64>(output.width), 3}},
            {QStringLiteral("dtype"),
             output.bits_per_sample > 8 ? QStringLiteral("uint16") : QStringLiteral("uint8")},
        };
    }
    of_tiff_info_t info{};
    bool hasInfo = false;
    if (snap.session && of_session_frame_count(snap.session) > 0) {
        hasInfo = of_session_frame_info(snap.session, 0, &info) == OF_STATUS_OK;
    }
    QJsonValue dtype = QJsonValue::Null;
    if (hasInfo) dtype = info.bits_per_sample > 8 ? QStringLiteral("uint16") : QStringLiteral("uint8");
    return QJsonObject{
        {QStringLiteral("index"), 0},
        {QStringLiteral("label"), QStringLiteral("Fused output")},
        {QStringLiteral("kind"), QJsonValue::Null},
        {QStringLiteral("exported"), false},
        {QStringLiteral("retouchable"), false},
        {QStringLiteral("export_path"), QJsonValue::Null},
        {QStringLiteral("shape"),
         QJsonArray{static_cast<qint64>(snap.outputHeight), static_cast<qint64>(snap.outputWidth), 3}},
        {QStringLiteral("dtype"), dtype},
    };
}

ControlCommandResult failure(const QString& code, const QString& message,
                             const QString& hint = QString()) {
    ControlCommandResult result;
    result.ok = false;
    result.errorCode = code;
    result.errorMessage = message;
    result.errorHint = hint;
    return result;
}

ControlCommandResult host_failure(const ControlErrorInfo& error) {
    return failure(error.code.isEmpty() ? QStringLiteral("invalid_argument") : error.code,
                   error.message.isEmpty() ? QStringLiteral("Command failed") : error.message,
                   error.hint);
}

ControlCommandResult success(const QJsonObject& result) {
    ControlCommandResult out;
    out.result = result;
    return out;
}

}  // namespace

QJsonValue control_option_value(const ControlSnapshot& snap, const QString& name) {
    if (name == QStringLiteral("base_correct")) return snap.baseCorrect;
    if (name == QStringLiteral("exposure_match")) return snap.exposureMatch;
    if (name == QStringLiteral("reverse_order")) return snap.reverseOrder;
    if (name == QStringLiteral("sharpen_output")) return snap.sharpenOutput;
    if (name == QStringLiteral("sharpen_strength")) return snap.sharpenStrength;
    if (name == QStringLiteral("preview")) return snap.previewDefault;
    if (name == QStringLiteral("thread_count")) return snap.threadCount;
    return QJsonValue::Undefined;
}

QJsonObject control_method_parameters(const ControlSnapshot& snap, const QString& id) {
    if (id == QStringLiteral("none")) {
        return QJsonObject{{QStringLiteral("id"), id},
                           {QStringLiteral("parameters"), QJsonObject{}},
                           {QStringLiteral("specs"), QJsonArray{}},
                           {QStringLiteral("depth"), false}};
    }
    QJsonArray specs;
    QJsonObject parameters;
    const bool current = id == method_id_for(snap.methodIndex);
    const int radius = current ? snap.radius : 8;
    const int feather = current ? snap.feather : 3;
    const double smoothing = current ? snap.smoothing : 4.0;
    if (id == QStringLiteral("openfocus_a") || id == QStringLiteral("openfocus_b")) {
        specs.append(parameter_spec(QStringLiteral("radius"), QStringLiteral("label_of_radius"),
                                    8, 1, 50, 1.0, 0));
        parameters.insert(QStringLiteral("radius"), radius);
    }
    const double maxSmoothing = id == QStringLiteral("openfocus_a") ? 10.0
        : id == QStringLiteral("openfocus_b") ? 34.0 : 14.0;
    specs.append(parameter_spec(QStringLiteral("smoothing"), QStringLiteral("label_of_smoothing"),
                                4.0, 1.0, maxSmoothing, 0.0, 6));
    parameters.insert(QStringLiteral("smoothing"), smoothing);
    if (id == QStringLiteral("openfocus_b")) {
        specs.append(parameter_spec(QStringLiteral("feather"), QStringLiteral("label_of_feather"),
                                    3, 0, 10, 1.0, 0));
        parameters.insert(QStringLiteral("feather"), feather);
    }
    return QJsonObject{{QStringLiteral("id"), id},
                       {QStringLiteral("parameters"), parameters},
                       {QStringLiteral("specs"), specs},
                       {QStringLiteral("depth"), id == QStringLiteral("openfocus_b")}};
}

bool control_apply_method(QComboBox* method, QSpinBox* radius, QSpinBox* feather,
                          QDoubleSpinBox* smoothing, const QString& id,
                          const QJsonObject& parameters, QString* error) {
    const int index = method_index_for(id);
    if (index < 0) {
        if (error) *error = QStringLiteral("Unsupported native fusion method: %1").arg(id);
        return false;
    }
    const double maxSmoothing = id == QStringLiteral("openfocus_a") ? 10.0
        : id == QStringLiteral("openfocus_b") ? 34.0 : 14.0;
    int nextRadius = radius ? radius->value() : 8;
    int nextFeather = feather ? feather->value() : 3;
    double nextSmoothing = smoothing ? smoothing->value() : 4.0;
    for (auto it = parameters.begin(); it != parameters.end(); ++it) {
        const QString key = it.key();
        const QJsonValue value = it.value();
        if (key == QStringLiteral("radius") && id != QStringLiteral("openfocus_c")) {
            if (!is_integer_value(value) || value.toDouble() < 1 || value.toDouble() > 50) {
                if (error) *error = QStringLiteral("radius must be an integer between 1 and 50");
                return false;
            }
            nextRadius = static_cast<int>(value.toDouble());
        } else if (key == QStringLiteral("feather") && id == QStringLiteral("openfocus_b")) {
            if (!is_integer_value(value) || value.toDouble() < 0 || value.toDouble() > 10) {
                if (error) *error = QStringLiteral("feather must be an integer between 0 and 10");
                return false;
            }
            nextFeather = static_cast<int>(value.toDouble());
        } else if (key == QStringLiteral("smoothing")) {
            if (!is_number_value(value) || value.toDouble() < 1.0 || value.toDouble() > maxSmoothing) {
                if (error) *error = QStringLiteral("smoothing is out of range for %1").arg(id);
                return false;
            }
            nextSmoothing = value.toDouble();
        } else {
            if (error) *error = QStringLiteral("Unknown parameter for %1: %2").arg(id, key);
            return false;
        }
    }
    if (!std::isfinite(nextSmoothing)) nextSmoothing = 4.0;
    nextSmoothing = std::clamp(nextSmoothing, 1.0, maxSmoothing);
    nextRadius = std::clamp(nextRadius, 1, 50);
    nextFeather = std::clamp(nextFeather, 0, 10);
    if (method) method->setCurrentIndex(index);
    if (radius) radius->setValue(nextRadius);
    if (feather) feather->setValue(nextFeather);
    if (smoothing) smoothing->setValue(nextSmoothing);
    return true;
}

bool control_apply_align(QComboBox* align, const QString& id, const QJsonObject& parameters,
                         QString* error) {
    const int index = align_index_for(id);
    if (index < 0) {
        if (error) *error = QStringLiteral("Unsupported native alignment method: %1").arg(id);
        return false;
    }
    if (!parameters.isEmpty()) {
        if (error) *error = QStringLiteral("Alignment parameters are not supported by the native GUI.");
        return false;
    }
    if (align) align->setCurrentIndex(index);
    return true;
}

bool control_apply_option(QComboBox* exposure, QSpinBox* threads,
                          RenderSettingsControls* settings, bool* previewDefault,
                          const QString& name, const QJsonValue& value,
                          QJsonValue* normalized, QString* error) {
    if (name == QStringLiteral("base_correct") || name == QStringLiteral("reverse_order")
            || name == QStringLiteral("sharpen_output") || name == QStringLiteral("preview")) {
        if (!value.isBool()) {
            if (error) *error = name + QStringLiteral(" must be a boolean");
            return false;
        }
        const bool enabled = value.toBool();
        if (name == QStringLiteral("base_correct") && settings && settings->baseFrameCorrect) {
            settings->baseFrameCorrect->setChecked(enabled);
        } else if (name == QStringLiteral("reverse_order") && settings && settings->reverseOrder) {
            settings->reverseOrder->setChecked(enabled);
        } else if (name == QStringLiteral("sharpen_output") && settings && settings->sharpenOutput) {
            settings->sharpenOutput->setChecked(enabled);
        } else if (name == QStringLiteral("preview") && previewDefault) {
            *previewDefault = enabled;
        } else {
            if (error) *error = QStringLiteral("Option is not available: %1").arg(name);
            return false;
        }
        if (normalized) *normalized = enabled;
        return true;
    }
    if (name == QStringLiteral("exposure_match")) {
        if (!value.isBool()) {
            if (error) *error = QStringLiteral("exposure_match must be a boolean");
            return false;
        }
        if (!exposure) {
            if (error) *error = QStringLiteral("Exposure control is unavailable");
            return false;
        }
        const bool enabled = value.toBool();
        if (!enabled) exposure->setCurrentIndex(0);
        else if (exposure->currentIndex() == 0) exposure->setCurrentIndex(1);
        if (normalized) *normalized = exposure->currentIndex() != 0;
        return true;
    }
    if (name == QStringLiteral("sharpen_strength")) {
        if (!is_integer_value(value) || value.toDouble() < 0 || value.toDouble() > 200) {
            if (error) *error = QStringLiteral("sharpen_strength must be an integer between 0 and 200");
            return false;
        }
        if (!settings || !settings->sharpenStrength) {
            if (error) *error = QStringLiteral("Option is not available: sharpen_strength");
            return false;
        }
        const int strength = static_cast<int>(value.toDouble());
        settings->sharpenStrength->setValue(strength);
        if (normalized) *normalized = strength;
        return true;
    }
    if (name == QStringLiteral("thread_count")) {
        if (!is_integer_value(value) || value.toDouble() < 0 || value.toDouble() > 64) {
            if (error) *error = QStringLiteral("thread_count must be an integer between 0 and 64");
            return false;
        }
        if (!threads) {
            if (error) *error = QStringLiteral("Option is not available: thread_count");
            return false;
        }
        const int count = static_cast<int>(value.toDouble());
        threads->setValue(count);
        if (normalized) *normalized = count;
        return true;
    }
    if (error) *error = QStringLiteral("Unknown option: %1").arg(name);
    return false;
}

ControlCommandResult handle_control_command(const QString& command, const QJsonObject& args,
                                            const ControlHost& host) {
    QString error;
    ControlErrorInfo hostError;
    const ControlSnapshot snap = host.snapshot ? host.snapshot() : ControlSnapshot{};
    if (command == QStringLiteral("stack.load")) {
        QString folder, video;
        if (!ok_string_value(args.value(QStringLiteral("folder")), false, &folder, &error,
                             QStringLiteral("folder"))) return failure(QStringLiteral("invalid_argument"), error);
        if (!ok_string_value(args.value(QStringLiteral("video")), false, &video, &error,
                             QStringLiteral("video"))) return failure(QStringLiteral("invalid_argument"), error);
        QStringList files;
        const QJsonValue filesValue = args.value(QStringLiteral("files"));
        if (!filesValue.isUndefined() && !filesValue.isNull()) {
            if (!filesValue.isArray()) return failure(QStringLiteral("invalid_argument"), QStringLiteral("files must be a list of paths"));
            for (const QJsonValue& value : filesValue.toArray()) {
                if (!value.isString() || value.toString().isEmpty()) {
                    return failure(QStringLiteral("invalid_argument"), QStringLiteral("files must be a list of paths"));
                }
                files.append(value.toString());
            }
        }
        if (folder.isEmpty() && video.isEmpty() && files.isEmpty()) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("Provide folder, video or files"));
        }
        double scale = 1.0;
        if (!ok_number_arg(args, QStringLiteral("scale"), 1.0, &scale, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        if (!std::isfinite(scale) || scale <= 0.0) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("scale must be positive"));
        }
        bool append = false, linearRaw = false;
        if (!ok_bool_value(args, QStringLiteral("append"), false, false, &append, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        if (!ok_bool_value(args, QStringLiteral("linear_raw"), false, false, &linearRaw, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        if (linearRaw && !video.isEmpty()) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("linear_raw requires a folder or files"));
        }
        if (snap.renderBusy || snap.batchActive) {
            return failure(QStringLiteral("busy"), QStringLiteral("A render is still running"),
                           QStringLiteral("Wait for render.state to finish, or cancel the render."));
        }
        if (scale != 1.0) {
            return failure(QStringLiteral("unsupported"), QStringLiteral("Scaled loading is not supported by the native GUI."));
        }
        if (append) {
            return failure(QStringLiteral("unsupported"), QStringLiteral("Appending stacks is not supported by the native GUI."));
        }
        if (linearRaw) {
            return failure(QStringLiteral("unsupported"), QStringLiteral("Linear RAW loading is not supported by the native GUI."));
        }
        if (!video.isEmpty()) {
            return failure(QStringLiteral("unsupported"), QStringLiteral("Video loading is not supported by the native GUI."));
        }
        QStringList paths;
        QJsonValue source;
        if (!folder.isEmpty()) {
            paths << folder;
            source = folder;
        } else {
            paths = files;
            QJsonArray array;
            for (const QString& file : files) array.append(file);
            source = array;
        }
        if (!host.stackLoad) return failure(QStringLiteral("unsupported"), QStringLiteral("Stack loading is unavailable"));
        host.stackLoad(paths);
        const ControlSnapshot after = host.snapshot();
        return success(QJsonObject{
            {QStringLiteral("loading"), true},
            {QStringLiteral("source"), source},
            {QStringLiteral("load_id"), after.loadId},
            {QStringLiteral("baseline_count"), after.loadBaseline},
        });
    }
    if (command == QStringLiteral("stack.clear")) {
        if (host.stackClear) host.stackClear();
        return success(QJsonObject{{QStringLiteral("cleared"), true}});
    }
    if (command == QStringLiteral("stack.include")) {
        const QJsonValue indicesValue = args.value(QStringLiteral("indices"));
        if (!indicesValue.isArray()) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("indices must be integers"));
        }
        bool include = true;
        if (!ok_bool_value(args, QStringLiteral("include"), false, true, &include, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        const int count = static_cast<int>(snap.stackPaths.size());
        QList<int> indices;
        for (const QJsonValue& value : indicesValue.toArray()) {
            if (!is_integer_value(value)) {
                return failure(QStringLiteral("invalid_argument"), QStringLiteral("indices must be integers"));
            }
            const int index = static_cast<int>(value.toDouble());
            if (index < 0 || index >= count) {
                return failure(QStringLiteral("invalid_argument"),
                               QStringLiteral("Frame index out of range: %1").arg(index));
            }
            indices.append(index);
        }
        QList<int> excluded = snap.excludedFrames;
        for (int index : indices) {
            if (include) excluded.removeAll(index);
            else if (!excluded.contains(index)) excluded.append(index);
        }
        std::sort(excluded.begin(), excluded.end());
        if (count > 0 && excluded.size() >= count) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("At least one frame must remain included."));
        }
        if (!host.stackInclude || !host.stackInclude(excluded, &hostError)) return host_failure(hostError);
        return success(stack_info_for(host.snapshot()));
    }
    if (command == QStringLiteral("method.parameters")) {
        QString id;
        if (!ok_string_value(args.value(QStringLiteral("id")), false, &id, &error,
                             QStringLiteral("id"))) return failure(QStringLiteral("invalid_argument"), error);
        if (id.isEmpty()) id = method_id_for(snap.methodIndex);
        if (id != QStringLiteral("none") && method_index_for(id) < 0) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("Unknown fusion method: %1").arg(id));
        }
        return success(control_method_parameters(snap, id));
    }
    if (command == QStringLiteral("method.set")) {
        QString id;
        if (!ok_string_value(args.value(QStringLiteral("id")), true, &id, &error,
                             QStringLiteral("id"))) return failure(QStringLiteral("invalid_argument"), error);
        QJsonObject parameters;
        const QJsonValue paramsValue = args.value(QStringLiteral("parameters"));
        if (!paramsValue.isUndefined() && !paramsValue.isNull()) {
            if (!paramsValue.isObject()) {
                return failure(QStringLiteral("invalid_argument"), QStringLiteral("parameters must be an object"));
            }
            parameters = paramsValue.toObject();
        }
        if (!host.methodSet || !host.methodSet(id, parameters, &hostError)) return host_failure(hostError);
        const ControlSnapshot after = host.snapshot();
        return success(QJsonObject{
            {QStringLiteral("id"), id},
            {QStringLiteral("parameters"), control_method_parameters(after, id).value(QStringLiteral("parameters"))},
        });
    }
    if (command == QStringLiteral("align.set")) {
        QString id;
        if (!ok_string_value(args.value(QStringLiteral("id")), true, &id, &error,
                             QStringLiteral("id"))) return failure(QStringLiteral("invalid_argument"), error);
        QJsonObject parameters;
        const QJsonValue paramsValue = args.value(QStringLiteral("parameters"));
        if (!paramsValue.isUndefined() && !paramsValue.isNull()) {
            if (!paramsValue.isObject()) {
                return failure(QStringLiteral("invalid_argument"), QStringLiteral("parameters must be an object"));
            }
            parameters = paramsValue.toObject();
        }
        if (!host.alignSet || !host.alignSet(id, parameters, &hostError)) return host_failure(hostError);
        return success(QJsonObject{{QStringLiteral("id"), id}, {QStringLiteral("parameters"), QJsonObject{}}});
    }
    if (command == QStringLiteral("option.set")) {
        QString name;
        if (!ok_string_value(args.value(QStringLiteral("name")), true, &name, &error,
                             QStringLiteral("name"))) return failure(QStringLiteral("invalid_argument"), error);
        if (!args.contains(QStringLiteral("value"))) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("value is required"));
        }
        QJsonValue normalized;
        if (!host.optionSet || !host.optionSet(name, args.value(QStringLiteral("value")), &normalized,
                                               &hostError)) return host_failure(hostError);
        if (normalized.isUndefined()) normalized = control_option_value(host.snapshot(), name);
        return success(QJsonObject{{QStringLiteral("name"), name}, {QStringLiteral("value"), normalized}});
    }
    if (command == QStringLiteral("render.start")) {
        bool preview = snap.previewDefault;
        if (!ok_bool_value(args, QStringLiteral("preview"), false, snap.previewDefault, &preview, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        bool confirm = false;
        if (!ok_bool_value(args, QStringLiteral("confirm"), false, false, &confirm, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        Q_UNUSED(confirm);
        QString roiMode;
        if (!ok_string_value(args.value(QStringLiteral("roi_mode")), false, &roiMode, &error,
                             QStringLiteral("roi_mode"))) return failure(QStringLiteral("invalid_argument"), error);
        if (!roiMode.isEmpty() && roiMode != QStringLiteral("crop") && roiMode != QStringLiteral("paste")) {
            return failure(QStringLiteral("invalid_argument"), QStringLiteral("roi_mode must be 'crop' or 'paste'"));
        }
        bool roiBasePresent = false;
        int roiBaseIndex = 0;
        if (!ok_integer_arg(args, QStringLiteral("roi_base_index"), false, 0, 0, &roiBasePresent,
                            &roiBaseIndex, &error)) return failure(QStringLiteral("invalid_argument"), error);
        if (!roiMode.isEmpty()) {
            return failure(QStringLiteral("invalid_argument"),
                           QStringLiteral("ROI renders are not supported by the native GUI."));
        }
        if (!host.renderStart || !host.renderStart(preview, &hostError)) return host_failure(hostError);
        const ControlSnapshot after = host.snapshot();
        return success(QJsonObject{
            {QStringLiteral("started"), true},
            {QStringLiteral("render_id"), after.renderId},
            {QStringLiteral("method"), method_id_for(after.methodIndex)},
            {QStringLiteral("alignment"), align_id_for(after.alignIndex)},
            {QStringLiteral("preview"), false},
        });
    }
    if (command == QStringLiteral("render.cancel")) {
        bool cancelling = false;
        if (!host.renderCancel || !host.renderCancel(&cancelling, &hostError)) return host_failure(hostError);
        if (!cancelling) return success(QJsonObject{{QStringLiteral("cancelling"), false}});
        const ControlSnapshot after = host.snapshot();
        return success(QJsonObject{
            {QStringLiteral("cancelling"), true},
            {QStringLiteral("render_id"), after.renderId},
        });
    }
    if (command == QStringLiteral("render.result")) {
        const ControlSnapshot current = host.snapshot ? host.snapshot() : snap;
        of_session_render_state_t state{};
        state.struct_size = sizeof(state);
        if (current.session) of_session_get_render_state(current.session, &state);
        QJsonObject result;
        if (current.outputReady || state.state == OF_SESSION_STATE_COMPLETED) {
            result = QJsonObject{
                {QStringLiteral("width"), current.outputWidth},
                {QStringLiteral("height"), current.outputHeight},
                {QStringLiteral("bits_per_sample"),
                 !current.outputs.empty() && current.selectedOutput >= 0
                     ? current.outputs[static_cast<size_t>(std::clamp(current.selectedOutput, 0,
                         static_cast<int>(current.outputs.size()) - 1))].bits_per_sample : 0},
                {QStringLiteral("elapsed_ms"), state.elapsed_ms},
            };
        }
        const int selected = current.outputs.empty() ? (current.outputReady ? 0 : -1)
                                                     : current.selectedOutput;
        const QJsonObject output = selected >= 0 ? selected_output_record(current, selected) : QJsonObject{};
        result.insert(QStringLiteral("output"), output.isEmpty() ? QJsonValue(QJsonValue::Null) : QJsonValue(output));
        if (!output.isEmpty()) {
            result.insert(QStringLiteral("shape"), output.value(QStringLiteral("shape")));
            result.insert(QStringLiteral("dtype"), output.value(QStringLiteral("dtype")));
        }
        return success(result);
    }
    if (command == QStringLiteral("output.select")) {
        bool present = false;
        int index = 0;
        if (!ok_integer_arg(args, QStringLiteral("index"), true, 0, 0, &present, &index, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        const int count = snap.outputs.empty() ? (snap.outputReady ? 1 : 0)
                                               : static_cast<int>(snap.outputs.size());
        if (index < 0 || index >= count) {
            return failure(QStringLiteral("not_found"), QStringLiteral("No output at index %1").arg(index));
        }
        if (!host.outputSelect || !host.outputSelect(index, &hostError)) return host_failure(hostError);
        const ControlSnapshot after = host.snapshot();
        QString label;
        if (!after.outputs.empty() && after.selectedOutput >= 0
                && after.selectedOutput < static_cast<int>(after.outputs.size())) {
            label = after.outputs[static_cast<size_t>(after.selectedOutput)].label;
        }
        return success(QJsonObject{{QStringLiteral("selected"), index}, {QStringLiteral("label"), label}});
    }
    if (command == QStringLiteral("output.display")) {
        bool present = false;
        int index = 0;
        if (!ok_integer_arg(args, QStringLiteral("index"), true, 0, 0, &present, &index, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        const int count = snap.outputs.empty() ? (snap.outputReady ? 1 : 0)
                                               : static_cast<int>(snap.outputs.size());
        if (index < 0 || index >= count) {
            return failure(QStringLiteral("not_found"), QStringLiteral("No output at index %1").arg(index));
        }
        if (!host.outputDisplay || !host.outputDisplay(index, &hostError)) return host_failure(hostError);
        return success(QJsonObject{{QStringLiteral("displayed"), true}});
    }
    if (command == QStringLiteral("output.delete")) {
        bool present = false;
        int index = 0;
        if (!ok_integer_arg(args, QStringLiteral("index"), true, 0, 0, &present, &index, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        bool force = false;
        if (!ok_bool_value(args, QStringLiteral("force"), false, false, &force, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        const int count = snap.outputs.empty() ? (snap.outputReady ? 1 : 0)
                                               : static_cast<int>(snap.outputs.size());
        if (index < 0 || index >= count) {
            return failure(QStringLiteral("not_found"), QStringLiteral("No output at index %1").arg(index));
        }
        bool protectedOut = false;
        if (!host.outputDelete || !host.outputDelete(index, force, &protectedOut, &hostError)) {
            if (protectedOut) {
                return failure(QStringLiteral("confirm_required"),
                               hostError.message.isEmpty()
                                   ? QStringLiteral("The output is protected")
                                   : hostError.message,
                               QStringLiteral("Export it first, or retry with force=true to discard it."));
            }
            return host_failure(hostError);
        }
        return success(QJsonObject{{QStringLiteral("deleted"), true}, {QStringLiteral("index"), index}});
    }
    if (command == QStringLiteral("output.export")) {
        QString path;
        if (!ok_string_value(args.value(QStringLiteral("path")), true, &path, &error,
                             QStringLiteral("path"))) return failure(QStringLiteral("invalid_argument"), error);
        bool present = false;
        int index = snap.selectedOutput;
        if (!ok_integer_arg(args, QStringLiteral("index"), false, index, 0, &present, &index, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        const int count = snap.outputs.empty() ? (snap.outputReady ? 1 : 0)
                                               : static_cast<int>(snap.outputs.size());
        if (index < 0 || index >= count) {
            return failure(QStringLiteral("not_found"), QStringLiteral("No output at index %1").arg(index));
        }
        QString writtenPath;
        if (!host.outputExport || !host.outputExport(index, path, &writtenPath, &hostError)) {
            return host_failure(hostError);
        }
        return success(QJsonObject{{QStringLiteral("path"), writtenPath},
                                   {QStringLiteral("written"), true},
                                   {QStringLiteral("index"), index}});
    }
    if (command == QStringLiteral("batch.cancel")) {
        bool cancelling = false;
        if (host.batchCancel && !host.batchCancel(&cancelling, &hostError)) return host_failure(hostError);
        return success(QJsonObject{{QStringLiteral("cancelling"), cancelling}});
    }
    if (command == QStringLiteral("project.save")) {
        QString path;
        if (args.contains(QStringLiteral("path"))) {
            const QJsonValue value = args.value(QStringLiteral("path"));
            if (!value.isString() || value.toString().trimmed().isEmpty()) {
                return failure(QStringLiteral("invalid_argument"), QStringLiteral("path must be a non-empty string"));
            }
            path = value.toString();
        } else {
            path = snap.projectPath;
        }
        if (path.trimmed().isEmpty()) {
            return failure(QStringLiteral("invalid_argument"),
                           QStringLiteral("No path given and no project open"),
                           QStringLiteral("Pass path=... or open a project first."));
        }
        QString savedPath;
        if (!host.projectSave || !host.projectSave(path, &savedPath, &hostError)) return host_failure(hostError);
        return success(QJsonObject{{QStringLiteral("saved"), true}, {QStringLiteral("path"), savedPath}});
    }
    if (command == QStringLiteral("project.open")) {
        QString path;
        if (!ok_string_value(args.value(QStringLiteral("path")), true, &path, &error,
                             QStringLiteral("path"))) return failure(QStringLiteral("invalid_argument"), error);
        bool force = false;
        if (!ok_bool_value(args, QStringLiteral("force"), false, false, &force, &error)) {
            return failure(QStringLiteral("invalid_argument"), error);
        }
        if (snap.projectDirty && !force) {
            return failure(QStringLiteral("confirm_required"),
                           QStringLiteral("The open project has unsaved changes"),
                           QStringLiteral("Save it with project.save, or retry with force=true to discard the changes."));
        }
        if (!host.projectOpen || !host.projectOpen(path, force, &hostError)) return host_failure(hostError);
        const ControlSnapshot after = host.snapshot();
        return success(QJsonObject{{QStringLiteral("loading"), true},
                                   {QStringLiteral("path"), path},
                                   {QStringLiteral("load_id"), after.loadId},
                                   {QStringLiteral("discarded_unsaved"), force}});
    }
    return failure(QStringLiteral("unsupported"),
                   QStringLiteral("The native GUI does not implement control command: ") + command);
}

}  // namespace openfocus::native_gui
