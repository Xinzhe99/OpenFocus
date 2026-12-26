#include "native_gui_templates.hpp"

#include "native_gui_i18n.hpp"
#include "native_gui_project_guard.hpp"
#include "native_gui_render_settings.hpp"

#include <QAction>
#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QDir>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonParseError>
#include <QJsonValue>
#include <QKeySequence>
#include <QMenu>
#include <QSaveFile>
#include <QSet>
#include <QSpinBox>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>

namespace openfocus::native_gui {
namespace {

constexpr int kTemplateVersion = 2;
constexpr qint64 kMaxTemplateBytes = 64 * 1024 * 1024;
constexpr int kDefaultRadius = 8;
constexpr int kDefaultFeather = 3;
constexpr double kDefaultSmoothing = 4.0;
constexpr int kDefaultSharpen = 100;
constexpr int kTileBlockSize = 1024;
constexpr int kTileOverlap = 128;
constexpr int kTileThreshold = 2048;
constexpr int kRegDownscale = 1024;
constexpr int kAiBatchSize = 2;

struct Values {
    int methodIndex = 1;
    int radius = kDefaultRadius;
    int feather = kDefaultFeather;
    double smoothing = kDefaultSmoothing;
    int alignIndex = 2;
    bool reverseOrder = false;
    bool baseCorrect = false;
    bool sharpenOutput = false;
    int sharpenStrength = kDefaultSharpen;
    int exposureIndex = 0;
    int threads = 0;
};

QSet<QString> template_fields() {
    return {
        QStringLiteral("fusion_method"), QStringLiteral("alignment_method"),
        QStringLiteral("stack_reverse_order"), QStringLiteral("base_frame_correct"),
        QStringLiteral("exposure_match"), QStringLiteral("exposure_match_rgb"),
        QStringLiteral("thread_count"), QStringLiteral("tile_enabled"),
        QStringLiteral("tile_block_size"), QStringLiteral("tile_overlap"),
        QStringLiteral("tile_threshold"), QStringLiteral("reg_downscale_width"),
        QStringLiteral("ai_batch_size"), QStringLiteral("method_parameters"),
        QStringLiteral("registration_parameters"), QStringLiteral("brightness_by_method"),
        QStringLiteral("sharpen_output"), QStringLiteral("sharpen_strength"),
        QStringLiteral("sensor_denoise"), QStringLiteral("auto_defect_repair"),
    };
}

bool reject(QString* error, const QString& message) {
    if (error) *error = message;
    return false;
}

QString fusion_name(int index) {
    switch (index) {
        case 0: return QStringLiteral("openfocus_a");
        case 1: return QStringLiteral("openfocus_b");
        case 2: return QStringLiteral("openfocus_c");
        default: return QStringLiteral("openfocus_b");
    }
}

int fusion_index(const QString& name) {
    if (name == QStringLiteral("openfocus_a")) return 0;
    if (name == QStringLiteral("openfocus_b")) return 1;
    if (name == QStringLiteral("openfocus_c")) return 2;
    return -1;
}

QString align_name(int index) {
    switch (index) {
        case 0: return QStringLiteral("none");
        case 1: return QStringLiteral("ecc");
        case 2: return QStringLiteral("openfocus");
        default: return QStringLiteral("openfocus");
    }
}

int align_index(const QString& name) {
    if (name == QStringLiteral("none")) return 0;
    if (name == QStringLiteral("ecc")) return 1;
    if (name == QStringLiteral("openfocus")) return 2;
    return -1;
}

bool read_bool(const QJsonObject& object, const QString& key, bool defaultValue,
               bool* out, QString* error) {
    if (!object.contains(key)) {
        *out = defaultValue;
        return true;
    }
    const QJsonValue value = object.value(key);
    if (!value.isBool()) return reject(error, QStringLiteral("Invalid template field: ") + key);
    *out = value.toBool();
    return true;
}

bool read_int(const QJsonObject& object, const QString& key, int defaultValue,
              int minimum, int maximum, int* out, QString* error) {
    const QJsonValue value = object.value(key);
    if (value.isUndefined()) {
        *out = defaultValue;
        return true;
    }
    if (!value.isDouble()) return reject(error, QStringLiteral("Invalid template field: ") + key);
    const double number = value.toDouble();
    if (!std::isfinite(number) || std::floor(number) != number
            || number < minimum || number > maximum) {
        return reject(error, QStringLiteral("Invalid template field: ") + key);
    }
    *out = static_cast<int>(number);
    return true;
}

bool read_double(const QJsonObject& object, const QString& key, double defaultValue,
                 double minimum, double maximum, double* out, QString* error) {
    const QJsonValue value = object.value(key);
    if (value.isUndefined()) {
        *out = defaultValue;
        return true;
    }
    if (!value.isDouble()) return reject(error, QStringLiteral("Invalid template field: ") + key);
    const double number = value.toDouble();
    if (!std::isfinite(number) || number < minimum || number > maximum) {
        return reject(error, QStringLiteral("Invalid template field: ") + key);
    }
    *out = number;
    return true;
}

QJsonValue default_registration_view(const QString& algorithm, const QString& key) {
    const QJsonObject perspective{
        {QStringLiteral("auto_crop"), true},
        {QStringLiteral("failure_policy"), QStringLiteral("fail")},
        {QStringLiteral("interpolation"), QStringLiteral("lanczos")},
        {QStringLiteral("max_rotation_deg"), 15.0},
        {QStringLiteral("max_scale_change"), 0.15},
        {QStringLiteral("max_shift_x_ratio"), 0.25},
        {QStringLiteral("max_shift_y_ratio"), 0.25},
    };
    QJsonObject ecc = perspective;
    ecc.insert(QStringLiteral("epsilon"), 0.0001);
    ecc.insert(QStringLiteral("iterations"), 50);
    QJsonObject openfocus{
        {QStringLiteral("auto_crop"), true},
        {QStringLiteral("failure_policy"), QStringLiteral("fail")},
        {QStringLiteral("interpolation"), QStringLiteral("lanczos")},
        {QStringLiteral("magnification"), 5.0},
        {QStringLiteral("max_shift_x_ratio"), 0.03},
        {QStringLiteral("max_shift_y_ratio"), 0.03},
        {QStringLiteral("reference_frame"), 1},
        {QStringLiteral("rotation"), 0.0},
    };
    if (algorithm == QStringLiteral("ecc")) return ecc.value(key);
    if (algorithm == QStringLiteral("both")) return ecc.value(key);
    if (algorithm == QStringLiteral("homography")) return perspective.value(key);
    if (algorithm == QStringLiteral("openfocus")) return openfocus.value(key);
    return {};
}

bool default_registration_object(const QString& algorithm, QJsonObject* out) {
    QJsonObject expected;
    if (algorithm == QStringLiteral("none")) {
        *out = expected;
        return true;
    }
    for (const QString& key : {QStringLiteral("auto_crop"), QStringLiteral("failure_policy"),
                               QStringLiteral("interpolation"), QStringLiteral("max_rotation_deg"),
                               QStringLiteral("max_scale_change"), QStringLiteral("max_shift_x_ratio"),
                               QStringLiteral("max_shift_y_ratio"), QStringLiteral("epsilon"),
                               QStringLiteral("iterations"), QStringLiteral("magnification"),
                               QStringLiteral("reference_frame"), QStringLiteral("rotation")}) {
        const QJsonValue value = default_registration_view(algorithm, key);
        if (!value.isUndefined()) expected.insert(key, value);
    }
    if (expected.isEmpty()) return false;
    *out = expected;
    return true;
}

bool validate_registration_parameters(const QJsonObject& object, QString* error) {
    for (auto it = object.begin(); it != object.end(); ++it) {
        const QString key = it.key();
        if (!it.value().isObject()) {
            return reject(error, QStringLiteral("Invalid template field: registration_parameters"));
        }
        const QJsonObject actual = it.value().toObject();
        if (key != QStringLiteral("both") && key != QStringLiteral("ecc")
                && key != QStringLiteral("homography") && key != QStringLiteral("none")
                && key != QStringLiteral("openfocus")) {
            return reject(error, QStringLiteral("Unsupported template registration parameter: ") + key);
        }
        QJsonObject expected;
        if (!default_registration_object(key, &expected)) {
            return reject(error, QStringLiteral("Unsupported template registration parameter: ") + key);
        }
        if (!actual.isEmpty() && actual != expected) {
            return reject(error, QStringLiteral("Unsupported template registration parameter: ") + key);
        }
    }
    return true;
}

bool validate_method_parameters(const QJsonObject& object, int currentMethod,
                                int* radius, int* feather, double* smoothing,
                                QString* error) {
    int currentRadius = kDefaultRadius;
    int currentFeather = kDefaultFeather;
    double currentSmoothing = kDefaultSmoothing;
    for (auto it = object.begin(); it != object.end(); ++it) {
        const int method = fusion_index(it.key());
        if (method < 0) {
            return reject(error, QStringLiteral("Unsupported template method: ") + it.key());
        }
        if (!it.value().isObject()) {
            return reject(error, QStringLiteral("Invalid template field: method_parameters"));
        }
        const QJsonObject params = it.value().toObject();
        for (auto p = params.begin(); p != params.end(); ++p) {
            const QString key = p.key();
            bool allowed = false;
            if (method == 0) allowed = key == QStringLiteral("radius") || key == QStringLiteral("smoothing");
            else if (method == 1) allowed = key == QStringLiteral("radius")
                || key == QStringLiteral("feather") || key == QStringLiteral("smoothing");
            else allowed = key == QStringLiteral("smoothing");
            if (!allowed) {
                return reject(error, QStringLiteral("Unsupported template method parameter: ") + key);
            }
        }
        int r = kDefaultRadius;
        int f = method == 1 ? kDefaultFeather : 0;
        double s = kDefaultSmoothing;
        if (params.contains(QStringLiteral("radius"))
                && !read_int(params, QStringLiteral("radius"), kDefaultRadius, 1, 50, &r, error)) {
            return false;
        }
        if (params.contains(QStringLiteral("feather"))
                && !read_int(params, QStringLiteral("feather"), kDefaultFeather, 0, 10, &f, error)) {
            return false;
        }
        const double maxSmoothing = method == 0 ? 10.0 : (method == 1 ? 34.0 : 14.0);
        if (!read_double(params, QStringLiteral("smoothing"), kDefaultSmoothing,
                         1.0, maxSmoothing, &s, error)) {
            return false;
        }
        if (method == currentMethod) {
            currentRadius = r;
            currentFeather = f;
            currentSmoothing = s;
        }
    }
    *radius = currentRadius;
    *feather = currentFeather;
    *smoothing = currentSmoothing;
    return true;
}

bool validate_brightness(const QJsonObject& object, int currentMethod, bool exposureMatch,
                         bool baseCorrect, QString* error) {
    for (auto it = object.begin(); it != object.end(); ++it) {
        if (it.key() != QStringLiteral("base_correct")
                && it.key() != QStringLiteral("exposure_match")) {
            return reject(error, QStringLiteral("Unsupported template brightness option: ") + it.key());
        }
        if (!it.value().isObject()) {
            return reject(error, QStringLiteral("Invalid template field: brightness_by_method"));
        }
        const bool topLevel = it.key() == QStringLiteral("base_correct") ? baseCorrect : exposureMatch;
        const QJsonObject methods = it.value().toObject();
        for (auto m = methods.begin(); m != methods.end(); ++m) {
            if (!m.value().isBool()) {
                return reject(error, QStringLiteral("Invalid template field: brightness_by_method"));
            }
            const int method = fusion_index(m.key());
            if (method < 0) {
                if (m.value().toBool()) {
                    return reject(error, QStringLiteral("Unsupported template method: ") + m.key());
                }
                continue;
            }
            if (method == currentMethod) {
                if (m.value().toBool() != topLevel) {
                    return reject(error, QStringLiteral("Invalid template field: brightness_by_method"));
                }
            } else if (m.value().toBool()) {
                return reject(error, QStringLiteral("Unsupported template method: ") + m.key());
            }
        }
    }
    return true;
}

bool normalize_settings(const QJsonObject& input, Values* values, QJsonObject* normalized,
                        QString* error) {
    const QSet<QString> allowed = template_fields();
    for (auto it = input.begin(); it != input.end(); ++it) {
        if (!allowed.contains(it.key())) {
            return reject(error, QStringLiteral("Unsupported template field: ") + it.key());
        }
    }
    Values v;
    const QJsonValue methodValue = input.value(QStringLiteral("fusion_method"));
    if (!methodValue.isString()) {
        return reject(error, QStringLiteral("Invalid template field: fusion_method"));
    }
    v.methodIndex = fusion_index(methodValue.toString());
    if (v.methodIndex < 0) {
        return reject(error, QStringLiteral("Unsupported template fusion method: ")
            + methodValue.toString());
    }
    const QJsonValue alignValue = input.value(QStringLiteral("alignment_method"));
    if (alignValue.isUndefined()) {
        v.alignIndex = 0;
    } else if (!alignValue.isString()) {
        return reject(error, QStringLiteral("Invalid template field: alignment_method"));
    } else {
        v.alignIndex = align_index(alignValue.toString());
        if (v.alignIndex < 0) {
            return reject(error, QStringLiteral("Unsupported template alignment method: ")
                + alignValue.toString());
        }
    }
    if (!read_bool(input, QStringLiteral("stack_reverse_order"), false, &v.reverseOrder, error)
            || !read_bool(input, QStringLiteral("base_frame_correct"), false, &v.baseCorrect, error)) {
        return false;
    }
    bool exposureMatch = false;
    bool exposureRgb = false;
    bool tileEnabled = true;
    bool sharpenOutput = false;
    bool sensorDenoise = false;
    bool autoDefect = false;
    if (!read_bool(input, QStringLiteral("exposure_match"), false, &exposureMatch, error)
            || !read_bool(input, QStringLiteral("exposure_match_rgb"), false, &exposureRgb, error)
            || !read_bool(input, QStringLiteral("sharpen_output"), false, &sharpenOutput, error)
            || !read_bool(input, QStringLiteral("tile_enabled"), true, &tileEnabled, error)
            || !read_bool(input, QStringLiteral("sensor_denoise"), false, &sensorDenoise, error)
            || !read_bool(input, QStringLiteral("auto_defect_repair"), false, &autoDefect, error)) {
        return false;
    }
    if (exposureRgb && !exposureMatch) {
        return reject(error, QStringLiteral("Invalid template field: exposure_match_rgb"));
    }
    v.exposureIndex = exposureMatch ? (exposureRgb ? 2 : 1) : 0;
    v.sharpenOutput = sharpenOutput;
    if (!read_int(input, QStringLiteral("sharpen_strength"), kDefaultSharpen,
                  0, 200, &v.sharpenStrength, error)
            || !read_int(input, QStringLiteral("thread_count"), 0,
                         0, 1 << 20, &v.threads, error)) {
        return false;
    }
    if (!tileEnabled) {
        return reject(error, QStringLiteral("Unsupported template option: tile_enabled"));
    }
    int tileBlock = kTileBlockSize, tileOverlap = kTileOverlap, tileThreshold = kTileThreshold;
    int regDownscale = kRegDownscale, aiBatch = kAiBatchSize;
    if (!read_int(input, QStringLiteral("tile_block_size"), kTileBlockSize, 64, 16384, &tileBlock, error)
            || !read_int(input, QStringLiteral("tile_overlap"), kTileOverlap, 0, 4096, &tileOverlap, error)
            || !read_int(input, QStringLiteral("tile_threshold"), kTileThreshold, 256, 131072, &tileThreshold, error)
            || !read_int(input, QStringLiteral("ai_batch_size"), kAiBatchSize, 1, 1 << 20, &aiBatch, error)) {
        return false;
    }
    const QJsonValue regValue = input.value(QStringLiteral("reg_downscale_width"));
    if (!regValue.isUndefined() && !regValue.isNull()) {
        if (!regValue.isDouble() || !std::isfinite(regValue.toDouble())
                || std::floor(regValue.toDouble()) != regValue.toDouble()) {
            return reject(error, QStringLiteral("Invalid template field: reg_downscale_width"));
        }
        regDownscale = static_cast<int>(regValue.toDouble());
    }
    if (tileBlock != kTileBlockSize) return reject(error, QStringLiteral("Unsupported template option: tile_block_size"));
    if (tileOverlap != kTileOverlap) return reject(error, QStringLiteral("Unsupported template option: tile_overlap"));
    if (tileThreshold != kTileThreshold) return reject(error, QStringLiteral("Unsupported template option: tile_threshold"));
    if (!regValue.isNull() && !regValue.isUndefined() && regDownscale != kRegDownscale) {
        return reject(error, QStringLiteral("Unsupported template option: reg_downscale_width"));
    }
    if (aiBatch != kAiBatchSize) return reject(error, QStringLiteral("Unsupported template option: ai_batch_size"));
    if (sensorDenoise) return reject(error, QStringLiteral("Unsupported template option: sensor_denoise"));
    if (autoDefect) return reject(error, QStringLiteral("Unsupported template option: auto_defect_repair"));

    const QJsonValue methodParamsValue = input.value(QStringLiteral("method_parameters"));
    if (!methodParamsValue.isUndefined() && !methodParamsValue.isObject()) {
        return reject(error, QStringLiteral("Invalid template field: method_parameters"));
    }
    if (!validate_method_parameters(methodParamsValue.toObject(), v.methodIndex,
                                    &v.radius, &v.feather, &v.smoothing, error)) {
        return false;
    }
    const QJsonValue regParamsValue = input.value(QStringLiteral("registration_parameters"));
    if (!regParamsValue.isUndefined()) {
        if (!regParamsValue.isObject()) {
            return reject(error, QStringLiteral("Invalid template field: registration_parameters"));
        }
        if (!validate_registration_parameters(regParamsValue.toObject(), error)) return false;
    }
    const QJsonValue brightnessValue = input.value(QStringLiteral("brightness_by_method"));
    if (!brightnessValue.isUndefined()) {
        if (!brightnessValue.isObject()) {
            return reject(error, QStringLiteral("Invalid template field: brightness_by_method"));
        }
        if (!validate_brightness(brightnessValue.toObject(), v.methodIndex,
                                 exposureMatch, v.baseCorrect, error)) {
            return false;
        }
    }

    QJsonObject params;
    params.insert(QStringLiteral("smoothing"), v.smoothing);
    if (v.methodIndex != 2) params.insert(QStringLiteral("radius"), v.radius);
    if (v.methodIndex == 1) params.insert(QStringLiteral("feather"), v.feather);
    QJsonObject methodParams;
    methodParams.insert(fusion_name(v.methodIndex), params);
    QJsonObject normalizedSettings{
        {QStringLiteral("fusion_method"), fusion_name(v.methodIndex)},
        {QStringLiteral("alignment_method"), align_name(v.alignIndex)},
        {QStringLiteral("stack_reverse_order"), v.reverseOrder},
        {QStringLiteral("base_frame_correct"), v.baseCorrect},
        {QStringLiteral("exposure_match"), exposureMatch},
        {QStringLiteral("exposure_match_rgb"), exposureRgb},
        {QStringLiteral("thread_count"), v.threads},
        {QStringLiteral("tile_enabled"), true},
        {QStringLiteral("tile_block_size"), kTileBlockSize},
        {QStringLiteral("tile_overlap"), kTileOverlap},
        {QStringLiteral("tile_threshold"), kTileThreshold},
        {QStringLiteral("reg_downscale_width"), kRegDownscale},
        {QStringLiteral("ai_batch_size"), kAiBatchSize},
        {QStringLiteral("method_parameters"), methodParams},
        {QStringLiteral("registration_parameters"), QJsonObject{}},
        {QStringLiteral("brightness_by_method"), QJsonObject{
            {QStringLiteral("base_correct"), QJsonObject{}},
            {QStringLiteral("exposure_match"), QJsonObject{}}}},
        {QStringLiteral("sharpen_output"), sharpenOutput},
        {QStringLiteral("sharpen_strength"), v.sharpenStrength},
        {QStringLiteral("sensor_denoise"), false},
        {QStringLiteral("auto_defect_repair"), false},
    };
    if (values) *values = v;
    if (normalized) *normalized = normalizedSettings;
    return true;
}

bool read_file_bounded(const QString& path, QByteArray* bytes, QString* error) {
    QFileInfo info(path);
    if (!info.exists() || !info.isFile()) {
        return reject(error, QStringLiteral("Invalid template file."));
    }
    if (info.size() > kMaxTemplateBytes) {
        return reject(error, QStringLiteral("Template file is too large."));
    }
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return reject(error, QStringLiteral("Could not read template file: ") + file.errorString());
    }
    *bytes = file.readAll();
    if (bytes->size() > kMaxTemplateBytes) {
        return reject(error, QStringLiteral("Template file is too large."));
    }
    return true;
}

QJsonObject template_root(const QJsonObject& settings) {
    return QJsonObject{
        {QStringLiteral("openfocus_template"), kTemplateVersion},
        {QStringLiteral("settings"), settings},
    };
}

void set_controls(const TemplateControls& c, const Values& v) {
    if (c.method) c.method->setCurrentIndex(v.methodIndex);
    if (c.radius) c.radius->setValue(v.radius);
    if (c.feather) c.feather->setValue(v.feather);
    if (c.smoothing) c.smoothing->setValue(v.smoothing);
    if (c.align) c.align->setCurrentIndex(v.alignIndex);
    if (c.exposure) c.exposure->setCurrentIndex(v.exposureIndex);
    if (c.threads) c.threads->setValue(std::clamp(v.threads, c.threads->minimum(), c.threads->maximum()));
    if (c.renderSettings) {
        if (c.renderSettings->reverseOrder) c.renderSettings->reverseOrder->setChecked(v.reverseOrder);
        if (c.renderSettings->baseFrameCorrect) c.renderSettings->baseFrameCorrect->setChecked(v.baseCorrect);
        if (c.renderSettings->sharpenOutput) c.renderSettings->sharpenOutput->setChecked(v.sharpenOutput);
        if (c.renderSettings->sharpenStrength) c.renderSettings->sharpenStrength->setValue(v.sharpenStrength);
    }
}

}  // namespace

QJsonObject capture_template_settings(const TemplateControls& controls, QString* error) {
    if (error) error->clear();
    Values v;
    v.methodIndex = std::clamp(controls.method ? controls.method->currentIndex() : 1, 0, 2);
    v.radius = std::clamp(controls.radius ? controls.radius->value() : kDefaultRadius, 1, 50);
    v.feather = std::clamp(controls.feather ? controls.feather->value() : kDefaultFeather, 0, 10);
    v.smoothing = controls.smoothing ? controls.smoothing->value() : kDefaultSmoothing;
    v.alignIndex = std::clamp(controls.align ? controls.align->currentIndex() : 2, 0, 2);
    v.exposureIndex = std::clamp(controls.exposure ? controls.exposure->currentIndex() : 0, 0, 2);
    v.threads = std::max(0, controls.threads ? controls.threads->value() : 0);
    v.reverseOrder = controls.renderSettings && controls.renderSettings->reverseOrder
        && controls.renderSettings->reverseOrder->isChecked();
    v.baseCorrect = controls.renderSettings && controls.renderSettings->baseFrameCorrect
        && controls.renderSettings->baseFrameCorrect->isChecked();
    v.sharpenOutput = controls.renderSettings && controls.renderSettings->sharpenOutput
        && controls.renderSettings->sharpenOutput->isChecked();
    v.sharpenStrength = controls.renderSettings && controls.renderSettings->sharpenStrength
        ? controls.renderSettings->sharpenStrength->value() : kDefaultSharpen;
    QJsonObject params;
    params.insert(QStringLiteral("smoothing"), v.smoothing);
    if (v.methodIndex != 2) params.insert(QStringLiteral("radius"), v.radius);
    if (v.methodIndex == 1) params.insert(QStringLiteral("feather"), v.feather);
    QJsonObject raw{
        {QStringLiteral("fusion_method"), fusion_name(v.methodIndex)},
        {QStringLiteral("alignment_method"), align_name(v.alignIndex)},
        {QStringLiteral("stack_reverse_order"), v.reverseOrder},
        {QStringLiteral("base_frame_correct"), v.baseCorrect},
        {QStringLiteral("exposure_match"), v.exposureIndex != 0},
        {QStringLiteral("exposure_match_rgb"), v.exposureIndex == 2},
        {QStringLiteral("thread_count"), v.threads},
        {QStringLiteral("tile_enabled"), true},
        {QStringLiteral("tile_block_size"), kTileBlockSize},
        {QStringLiteral("tile_overlap"), kTileOverlap},
        {QStringLiteral("tile_threshold"), kTileThreshold},
        {QStringLiteral("reg_downscale_width"), kRegDownscale},
        {QStringLiteral("ai_batch_size"), kAiBatchSize},
        {QStringLiteral("method_parameters"), QJsonObject{{fusion_name(v.methodIndex), params}}},
        {QStringLiteral("registration_parameters"), QJsonObject{}},
        {QStringLiteral("brightness_by_method"), QJsonObject{
            {QStringLiteral("base_correct"), QJsonObject{}},
            {QStringLiteral("exposure_match"), QJsonObject{}}}},
        {QStringLiteral("sharpen_output"), v.sharpenOutput},
        {QStringLiteral("sharpen_strength"), v.sharpenStrength},
        {QStringLiteral("sensor_denoise"), false},
        {QStringLiteral("auto_defect_repair"), false},
    };
    QJsonObject normalized;
    if (!normalize_settings(raw, nullptr, &normalized, error)) return {};
    return normalized;
}

bool save_template_file(const TemplateControls& controls, const QString& path, QString* error) {
    if (error) error->clear();
    if (path.trimmed().isEmpty()) return reject(error, QStringLiteral("Invalid template file."));
    const QJsonObject settings = capture_template_settings(controls, error);
    if (settings.isEmpty()) return false;
    const QString absolute = QFileInfo(path).absoluteFilePath();
    if (!QDir().mkpath(QFileInfo(absolute).absolutePath())) {
        return reject(error, QStringLiteral("Could not write template file: ")
            + QFileInfo(absolute).absolutePath());
    }
    QSaveFile file(absolute);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        return reject(error, QStringLiteral("Could not write template file: ") + file.errorString());
    }
    const QByteArray payload = QJsonDocument(template_root(settings)).toJson(QJsonDocument::Indented)
        + QByteArrayLiteral("\n");
    if (file.write(payload) != payload.size()) {
        file.cancelWriting();
        return reject(error, QStringLiteral("Could not write template file: ") + file.errorString());
    }
    if (!file.commit()) {
        return reject(error, QStringLiteral("Could not write template file: ") + file.errorString());
    }
    return true;
}

bool load_template_file(const QString& path, QJsonObject* settings, QString* error) {
    if (error) error->clear();
    if (settings) *settings = QJsonObject();
    QByteArray bytes;
    if (!read_file_bounded(path, &bytes, error)) return false;
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(bytes, &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) {
        return reject(error, QStringLiteral("Invalid template file."));
    }
    const QJsonObject root = doc.object();
    QJsonObject rawSettings;
    if (root.contains(QStringLiteral("openfocus_project"))) {
        if (!validate_native_project_load(root, error)) return false;
        const QJsonValue settingsValue = root.value(QStringLiteral("settings"));
        if (!settingsValue.isObject()) return reject(error, QStringLiteral("Invalid template field: settings"));
        const QJsonObject projectSettings = settingsValue.toObject();
        for (auto it = projectSettings.begin(); it != projectSettings.end(); ++it) {
            if (template_fields().contains(it.key())) rawSettings.insert(it.key(), it.value());
        }
    } else if (root.contains(QStringLiteral("version"))) {
        const QJsonValue projectSettings = root.value(QStringLiteral("project_settings"));
        if (!projectSettings.isObject()) {
            return reject(error, QStringLiteral("Recipe has no project settings."));
        }
        rawSettings = projectSettings.toObject();
    } else {
        if (root.size() != 2 || !root.contains(QStringLiteral("openfocus_template"))
                || !root.contains(QStringLiteral("settings"))) {
            return reject(error, QStringLiteral("Unsupported template or recipe file."));
        }
        const QJsonValue version = root.value(QStringLiteral("openfocus_template"));
        if (!version.isDouble() || !std::isfinite(version.toDouble())
                || std::floor(version.toDouble()) != version.toDouble()
                || static_cast<int>(version.toDouble()) != kTemplateVersion) {
            return reject(error, QStringLiteral("Unsupported template version: ")
                + QString::number(version.toDouble()));
        }
        if (!root.value(QStringLiteral("settings")).isObject()) {
            return reject(error, QStringLiteral("Invalid template field: settings"));
        }
        rawSettings = root.value(QStringLiteral("settings")).toObject();
    }
    QJsonObject normalized;
    if (!normalize_settings(rawSettings, nullptr, &normalized, error)) return false;
    if (settings) *settings = normalized;
    return true;
}

bool apply_template_settings(const TemplateControls& controls, const QJsonObject& settings,
                             bool* changed, QString* error) {
    if (error) error->clear();
    if (changed) *changed = false;
    Values v;
    if (!normalize_settings(settings, &v, nullptr, error)) return false;
    const int targetThreads = std::clamp(v.threads,
        controls.threads ? controls.threads->minimum() : 0,
        controls.threads ? controls.threads->maximum() : v.threads);
    const bool differs = (controls.method && controls.method->currentIndex() != v.methodIndex)
        || (controls.radius && controls.radius->value() != v.radius)
        || (controls.feather && controls.feather->value() != v.feather)
        || (controls.smoothing && std::abs(controls.smoothing->value() - v.smoothing) > 1e-12)
        || (controls.align && controls.align->currentIndex() != v.alignIndex)
        || (controls.exposure && controls.exposure->currentIndex() != v.exposureIndex)
        || (controls.threads && controls.threads->value() != targetThreads)
        || (controls.renderSettings && controls.renderSettings->reverseOrder
            && controls.renderSettings->reverseOrder->isChecked() != v.reverseOrder)
        || (controls.renderSettings && controls.renderSettings->baseFrameCorrect
            && controls.renderSettings->baseFrameCorrect->isChecked() != v.baseCorrect)
        || (controls.renderSettings && controls.renderSettings->sharpenOutput
            && controls.renderSettings->sharpenOutput->isChecked() != v.sharpenOutput)
        || (controls.renderSettings && controls.renderSettings->sharpenStrength
            && controls.renderSettings->sharpenStrength->value() != v.sharpenStrength);
    set_controls(controls, v);
    if (changed) *changed = differs;
    return true;
}

void install_template_controls(
        QMenu* fileMenu,
        QWidget* parent,
        const TemplateControls& controls,
        std::function<QString()> initialDir,
        std::function<void(const QString&)> onSaved,
        std::function<void(const QString&)> onApplied,
        std::function<void(const QString&)> onError) {
    if (!fileMenu || !parent) return;
    auto* saveAction = new QAction(QStringLiteral("Save Processing Template..."), fileMenu);
    saveAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+Alt+S")));
    saveAction->setToolTip(QStringLiteral("Save current processing settings without source paths."));
    QObject::connect(saveAction, &QAction::triggered, parent, [parent, controls, initialDir, onSaved, onError]() {
        const QString dir = initialDir ? initialDir() : QString();
        QString path = QFileDialog::getSaveFileName(parent,
            translate_text(QStringLiteral("Save Processing Template")),
            dir.isEmpty() ? QDir::homePath() : dir,
            QStringLiteral("OpenFocus template (*.oftemplate);;All files (*)"));
        if (path.isEmpty()) return;
        if (QFileInfo(path).suffix().isEmpty()) path += QStringLiteral(".oftemplate");
        QString error;
        if (!save_template_file(controls, path, &error)) {
            if (onError) onError(error.isEmpty() ? QStringLiteral("Invalid template file.") : error);
            return;
        }
        if (onSaved) onSaved(QFileInfo(path).absoluteFilePath());
    });
    fileMenu->addAction(saveAction);
    auto* openAction = new QAction(QStringLiteral("Apply Processing Template..."), fileMenu);
    openAction->setShortcut(QKeySequence(QStringLiteral("Ctrl+Alt+O")));
    openAction->setToolTip(QStringLiteral("Apply processing settings to the loaded stack without replacing sources."));
    QObject::connect(openAction, &QAction::triggered, parent, [parent, controls, initialDir, onApplied, onError]() {
        const QString dir = initialDir ? initialDir() : QString();
        const QString path = QFileDialog::getOpenFileName(parent,
            translate_text(QStringLiteral("Open Processing Template")),
            dir.isEmpty() ? QDir::homePath() : dir,
            QStringLiteral("OpenFocus template (*.oftemplate);;OpenFocus project (*.ofproj);;Recipe (*.json);;All files (*)"));
        if (path.isEmpty()) return;
        QString error;
        QJsonObject settings;
        if (!load_template_file(path, &settings, &error)) {
            if (onError) onError(error.isEmpty() ? QStringLiteral("Invalid template file.") : error);
            return;
        }
        if (!apply_template_settings(controls, settings, nullptr, &error)) {
            if (onError) onError(error.isEmpty() ? QStringLiteral("Invalid template file.") : error);
            return;
        }
        if (onApplied) onApplied(QFileInfo(path).absoluteFilePath());
    });
    fileMenu->addAction(openAction);
}

bool run_template_smoke_or_exit(const TemplateControls& controls, const QString& basePath) {
    auto fail = [](const QString& message) {
        std::fprintf(stderr, "smoke: template failed: %s\n", qPrintable(message));
        QCoreApplication::exit(2);
        return false;
    };
    if (!controls.method || !controls.radius || !controls.feather || !controls.smoothing
            || !controls.align || !controls.exposure || !controls.threads
            || !controls.renderSettings) {
        return fail(QStringLiteral("template controls unavailable"));
    }
    QString originalError;
    const QJsonObject original = capture_template_settings(controls, &originalError);
    if (original.isEmpty()) return fail(originalError);
    const QString customPath = basePath + QStringLiteral(".oftemplate");
    const QString defaultsPath = basePath + QStringLiteral("-defaults.oftemplate");
    const QString invalidPath = basePath + QStringLiteral("-invalid.oftemplate");
    const QString keepPath = qEnvironmentVariable("OPENFOCUS_NATIVE_GUI_SMOKE_TEMPLATE");
    const QString savedPath = keepPath.isEmpty() ? customPath : keepPath;
    QFile::remove(savedPath);
    QFile::remove(defaultsPath);
    QFile::remove(invalidPath);

    controls.method->setCurrentIndex(1);
    controls.radius->setValue(12);
    controls.feather->setValue(4);
    controls.smoothing->setValue(7.5);
    controls.align->setCurrentIndex(2);
    controls.exposure->setCurrentIndex(2);
    controls.threads->setValue(3);
    controls.renderSettings->reverseOrder->setChecked(true);
    controls.renderSettings->baseFrameCorrect->setChecked(true);
    controls.renderSettings->sharpenOutput->setChecked(true);
    controls.renderSettings->sharpenStrength->setValue(145);
    QString error;
    if (!save_template_file(controls, savedPath, &error)) return fail(error);
    QFile savedFile(savedPath);
    if (!savedFile.open(QIODevice::ReadOnly)) return fail(QStringLiteral("saved template cannot be read"));
    const QJsonDocument savedDoc = QJsonDocument::fromJson(savedFile.readAll());
    if (!savedDoc.isObject()) return fail(QStringLiteral("saved template is not JSON"));
    const QJsonObject savedRoot = savedDoc.object();
    const QJsonObject savedSettings = savedRoot.value(QStringLiteral("settings")).toObject();
    if (savedRoot.value(QStringLiteral("openfocus_template")).toInt(-1) != kTemplateVersion
            || savedSettings.value(QStringLiteral("fusion_method")).toString() != QStringLiteral("openfocus_b")
            || savedSettings.value(QStringLiteral("alignment_method")).toString() != QStringLiteral("openfocus")
            || savedSettings.value(QStringLiteral("thread_count")).toInt(-1) != 3
            || savedSettings.value(QStringLiteral("exposure_match")).toBool() != true
            || savedSettings.value(QStringLiteral("exposure_match_rgb")).toBool() != true
            || savedSettings.value(QStringLiteral("stack_reverse_order")).toBool() != true
            || savedSettings.value(QStringLiteral("base_frame_correct")).toBool() != true
            || savedSettings.value(QStringLiteral("sharpen_output")).toBool() != true
            || savedSettings.value(QStringLiteral("sharpen_strength")).toInt() != 145
            || !savedSettings.value(QStringLiteral("tile_enabled")).toBool()
            || savedSettings.value(QStringLiteral("tile_block_size")).toInt() != kTileBlockSize
            || savedSettings.value(QStringLiteral("tile_overlap")).toInt() != kTileOverlap
            || savedSettings.value(QStringLiteral("tile_threshold")).toInt() != kTileThreshold
            || savedSettings.value(QStringLiteral("reg_downscale_width")).toInt() != kRegDownscale
            || savedSettings.value(QStringLiteral("ai_batch_size")).toInt() != kAiBatchSize
            || savedSettings.value(QStringLiteral("sensor_denoise")).toBool()
            || savedSettings.value(QStringLiteral("auto_defect_repair")).toBool()) {
        return fail(QStringLiteral("saved template fields mismatch"));
    }
    const QJsonObject savedParams = savedSettings.value(QStringLiteral("method_parameters"))
        .toObject().value(QStringLiteral("openfocus_b")).toObject();
    if (savedParams.value(QStringLiteral("radius")).toInt() != 12
            || savedParams.value(QStringLiteral("feather")).toInt() != 4
            || std::abs(savedParams.value(QStringLiteral("smoothing")).toDouble() - 7.5) > 1e-9) {
        return fail(QStringLiteral("saved template method parameters mismatch"));
    }

    controls.method->setCurrentIndex(0);
    controls.radius->setValue(5);
    controls.feather->setValue(0);
    controls.smoothing->setValue(2.5);
    controls.align->setCurrentIndex(0);
    controls.exposure->setCurrentIndex(0);
    controls.threads->setValue(0);
    controls.renderSettings->reverseOrder->setChecked(false);
    controls.renderSettings->baseFrameCorrect->setChecked(false);
    controls.renderSettings->sharpenOutput->setChecked(false);
    controls.renderSettings->sharpenStrength->setValue(100);
    QJsonObject loaded;
    bool changed = false;
    if (!load_template_file(savedPath, &loaded, &error)
            || !apply_template_settings(controls, loaded, &changed, &error)
            || !changed
            || controls.method->currentIndex() != 1
            || controls.radius->value() != 12 || controls.feather->value() != 4
            || std::abs(controls.smoothing->value() - 7.5) > 1e-9
            || controls.align->currentIndex() != 2 || controls.exposure->currentIndex() != 2
            || controls.threads->value() != 3
            || !controls.renderSettings->reverseOrder->isChecked()
            || !controls.renderSettings->baseFrameCorrect->isChecked()
            || !controls.renderSettings->sharpenOutput->isChecked()
            || controls.renderSettings->sharpenStrength->value() != 145) {
        return fail(error.isEmpty() ? QStringLiteral("template apply roundtrip mismatch") : error);
    }

    controls.method->setCurrentIndex(1);
    controls.radius->setValue(kDefaultRadius);
    controls.feather->setValue(kDefaultFeather);
    controls.smoothing->setValue(kDefaultSmoothing);
    controls.align->setCurrentIndex(2);
    controls.exposure->setCurrentIndex(0);
    controls.threads->setValue(0);
    controls.renderSettings->reverseOrder->setChecked(false);
    controls.renderSettings->baseFrameCorrect->setChecked(false);
    controls.renderSettings->sharpenOutput->setChecked(false);
    controls.renderSettings->sharpenStrength->setValue(kDefaultSharpen);
    if (!save_template_file(controls, defaultsPath, &error)) return fail(error);
    QJsonObject defaultsLoaded;
    if (!load_template_file(defaultsPath, &defaultsLoaded, &error)) return fail(error);
    controls.method->setCurrentIndex(2);
    controls.radius->setValue(33);
    controls.feather->setValue(9);
    controls.smoothing->setValue(12.0);
    controls.align->setCurrentIndex(0);
    controls.exposure->setCurrentIndex(1);
    controls.threads->setValue(7);
    controls.renderSettings->sharpenOutput->setChecked(true);
    controls.renderSettings->sharpenStrength->setValue(180);
    changed = false;
    if (!apply_template_settings(controls, defaultsLoaded, &changed, &error) || !changed
            || controls.method->currentIndex() != 1 || controls.radius->value() != kDefaultRadius
            || controls.feather->value() != kDefaultFeather
            || std::abs(controls.smoothing->value() - kDefaultSmoothing) > 1e-9
            || controls.align->currentIndex() != 2 || controls.exposure->currentIndex() != 0
            || controls.threads->value() != 0
            || controls.renderSettings->sharpenOutput->isChecked()
            || controls.renderSettings->sharpenStrength->value() != kDefaultSharpen) {
        return fail(QStringLiteral("template defaults roundtrip mismatch"));
    }

    const QString projectPath = basePath + QStringLiteral("-project.ofproj");
    const QString recipePath = basePath + QStringLiteral("-recipe.json");
    QFile::remove(projectPath);
    QFile::remove(recipePath);
    {
        QFile file(projectPath);
        if (!file.open(QIODevice::WriteOnly)) return fail(QStringLiteral("project fixture cannot be written"));
        const QJsonObject project{
            {QStringLiteral("openfocus_project"), 4},
            {QStringLiteral("settings"), QJsonObject{
                {QStringLiteral("fusion_method"), QStringLiteral("openfocus_a")},
                {QStringLiteral("alignment_method"), QStringLiteral("ecc")},
                {QStringLiteral("method_parameters"), QJsonObject{
                    {QStringLiteral("openfocus_a"), QJsonObject{
                        {QStringLiteral("radius"), 6}, {QStringLiteral("smoothing"), 3.5}}}}},
                {QStringLiteral("stack_reverse_order"), true},
                {QStringLiteral("sharpen_output"), true},
                {QStringLiteral("sharpen_strength"), 130},
            }},
        };
        file.write(QJsonDocument(project).toJson(QJsonDocument::Compact));
    }
    if (!load_template_file(projectPath, &loaded, &error)
            || !apply_template_settings(controls, loaded, &changed, &error)
            || !changed || controls.method->currentIndex() != 0 || controls.radius->value() != 6
            || std::abs(controls.smoothing->value() - 3.5) > 1e-9
            || controls.align->currentIndex() != 1 || !controls.renderSettings->sharpenOutput->isChecked()
            || controls.renderSettings->sharpenStrength->value() != 130) {
        return fail(error.isEmpty() ? QStringLiteral("project template extraction mismatch") : error);
    }
    {
        QFile file(recipePath);
        if (!file.open(QIODevice::WriteOnly)) return fail(QStringLiteral("recipe fixture cannot be written"));
        const QJsonObject recipe{
            {QStringLiteral("version"), 1},
            {QStringLiteral("project_settings"), QJsonObject{
                {QStringLiteral("fusion_method"), QStringLiteral("openfocus_c")},
                {QStringLiteral("alignment_method"), QStringLiteral("none")},
                {QStringLiteral("method_parameters"), QJsonObject{
                    {QStringLiteral("openfocus_c"), QJsonObject{{QStringLiteral("smoothing"), 5.5}}}}},
                {QStringLiteral("thread_count"), 2},
            }},
        };
        file.write(QJsonDocument(recipe).toJson(QJsonDocument::Compact));
    }
    if (!load_template_file(recipePath, &loaded, &error)
            || !apply_template_settings(controls, loaded, &changed, &error)
            || controls.method->currentIndex() != 2
            || std::abs(controls.smoothing->value() - 5.5) > 1e-9
            || controls.align->currentIndex() != 0 || controls.threads->value() != 2) {
        return fail(error.isEmpty() ? QStringLiteral("recipe template extraction mismatch") : error);
    }
    QFile::remove(projectPath);
    QFile::remove(recipePath);

    QFile invalidFile(invalidPath);
    if (!invalidFile.open(QIODevice::WriteOnly)) return fail(QStringLiteral("invalid fixture cannot be written"));
    invalidFile.write("{\"openfocus_template\":2,\"settings\":{\"fusion_method\":\"dct\"}}");
    invalidFile.close();
    const QJsonObject beforeInvalid = capture_template_settings(controls, &error);
    if (beforeInvalid.isEmpty()) return fail(error);
    if (load_template_file(invalidPath, &loaded, &error) || error.isEmpty()) {
        return fail(QStringLiteral("invalid template was accepted"));
    }
    error.clear();
    if (apply_template_settings(controls, QJsonObject{
            {QStringLiteral("fusion_method"), QStringLiteral("dct")}}, &changed, &error)
            || changed || error.isEmpty()) {
        return fail(QStringLiteral("invalid template apply was accepted"));
    }
    if (capture_template_settings(controls, &error) != beforeInvalid) {
        return fail(QStringLiteral("invalid template changed controls"));
    }
    QFile::remove(defaultsPath);
    QFile::remove(invalidPath);
    if (keepPath.isEmpty()) QFile::remove(customPath);

    if (!apply_template_settings(controls, original, &changed, &error)) return fail(error);
    return true;
}

}  // namespace openfocus::native_gui
