#include "native_gui_project_guard.hpp"
#include "native_gui_labels.hpp"

#include <QJsonArray>
#include <QJsonValue>
#include <QSet>
#include <cmath>

namespace openfocus::native_gui {
namespace {

constexpr double kTileBlockSize = 1024.0;
constexpr double kTileOverlap = 128.0;
constexpr double kTileThreshold = 2048.0;
constexpr double kRegDownscaleWidth = 1024.0;
constexpr double kAiBatchSize = 2.0;
bool integral_number(const QJsonValue& value, double expected) {
    if (!value.isDouble()) return false;
    const double number = value.toDouble();
    return std::isfinite(number) && std::floor(number) == number && number == expected;
}

bool default_number_or_null(const QJsonValue& value, double expected) {
    return value.isNull() || integral_number(value, expected);
}

bool empty_container_or_null(const QJsonValue& value) {
    if (value.isUndefined() || value.isNull()) return true;
    if (value.isArray()) return value.toArray().isEmpty();
    if (value.isObject()) return value.toObject().isEmpty();
    return false;
}

bool reject_field(QString* error, const QString& field) {
    if (error) {
        *error = QStringLiteral("Native GUI does not support non-default project field: ") + field;
    }
    return false;
}

QJsonObject default_registration_parameters() {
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
    return QJsonObject{
        {QStringLiteral("both"), ecc},
        {QStringLiteral("ecc"), ecc},
        {QStringLiteral("homography"), perspective},
        {QStringLiteral("none"), QJsonObject{}},
        {QStringLiteral("openfocus"), openfocus},
    };
}

QJsonObject default_brightness_by_method() {
    return QJsonObject{
        {QStringLiteral("base_correct"), QJsonObject{}},
        {QStringLiteral("exposure_match"), QJsonObject{}},
    };
}

bool validate_frame_order(const QJsonObject& root, QString* error) {
    if (!root.contains(QStringLiteral("frame_order"))) return true;
    const QJsonValue framesValue = root.value(QStringLiteral("frame_order"));
    if (!framesValue.isArray()) return reject_field(error, QStringLiteral("frame_order"));
    const QJsonArray frames = framesValue.toArray();
    for (qsizetype index = 0; index < frames.size(); ++index) {
        const QString prefix = QStringLiteral("frame_order[%1]").arg(index);
        if (!frames.at(index).isObject()) return reject_field(error, prefix);
        const QJsonObject frame = frames.at(index).toObject();
        if (frame.contains(QStringLiteral("fusion_mask"))
                && !empty_container_or_null(frame.value(QStringLiteral("fusion_mask")))) {
            return reject_field(error, prefix + QStringLiteral(".fusion_mask"));
        }
        if (frame.contains(QStringLiteral("page"))) {
            const QJsonValue page = frame.value(QStringLiteral("page"));
            if (!page.isNull() && !integral_number(page, 0.0)) {
                return reject_field(error, prefix + QStringLiteral(".page"));
            }
        }
        if (frame.contains(QStringLiteral("scale"))
                && !integral_number(frame.value(QStringLiteral("scale")), 1.0)) {
            return reject_field(error, prefix + QStringLiteral(".scale"));
        }
        if (frame.contains(QStringLiteral("snapshot_scale"))
                && !integral_number(frame.value(QStringLiteral("snapshot_scale")), 1.0)) {
            return reject_field(error, prefix + QStringLiteral(".snapshot_scale"));
        }
        if (frame.contains(QStringLiteral("snapshot"))
                && (!frame.value(QStringLiteral("snapshot")).isBool()
                    || frame.value(QStringLiteral("snapshot")).toBool())) {
            return reject_field(error, prefix + QStringLiteral(".snapshot"));
        }
        if (frame.contains(QStringLiteral("transforms"))) {
            const QJsonValue transforms = frame.value(QStringLiteral("transforms"));
            if (!transforms.isArray() || !transforms.toArray().isEmpty()) {
                return reject_field(error, prefix + QStringLiteral(".transforms"));
            }
        }
    }
    return true;
}

bool validate_brightness(const QJsonValue& value, QString* error) {
    if (!value.isObject()) return reject_field(error, QStringLiteral("settings.brightness_by_method"));
    const QJsonObject brightness = value.toObject();
    for (auto it = brightness.begin(); it != brightness.end(); ++it) {
        if (it.key() != QStringLiteral("base_correct") && it.key() != QStringLiteral("exposure_match")) {
            return reject_field(error, QStringLiteral("settings.brightness_by_method"));
        }
        if (!it.value().isObject() || !it.value().toObject().isEmpty()) {
            return reject_field(error, QStringLiteral("settings.brightness_by_method"));
        }
    }
    return true;
}

bool validate_registrations(const QJsonValue& value, QString* error) {
    if (!value.isObject()) return reject_field(error, QStringLiteral("settings.registration_parameters"));
    const QJsonObject defaults = default_registration_parameters();
    const QJsonObject registrations = value.toObject();
    for (auto it = registrations.begin(); it != registrations.end(); ++it) {
        if (!defaults.contains(it.key()) || !it.value().isObject()) {
            return reject_field(error, QStringLiteral("settings.registration_parameters"));
        }
        const QJsonObject expected = defaults.value(it.key()).toObject();
        const QJsonObject actual = it.value().toObject();
        for (auto param = actual.begin(); param != actual.end(); ++param) {
            if (!expected.contains(param.key()) || expected.value(param.key()) != param.value()) {
                return reject_field(error, QStringLiteral("settings.registration_parameters"));
            }
        }
    }
    return true;
}

bool validate_settings(const QJsonObject& root, QString* error) {
    if (!root.contains(QStringLiteral("settings"))) return true;
    const QJsonValue settingsValue = root.value(QStringLiteral("settings"));
    if (!settingsValue.isObject()) return reject_field(error, QStringLiteral("settings"));
    const QJsonObject settings = settingsValue.toObject();

    auto rejectIf = [&](const QString& key, bool bad) {
        return !bad || reject_field(error, QStringLiteral("settings.") + key);
    };
    for (const QString& key : {QStringLiteral("stack_reverse_order"),
                               QStringLiteral("base_frame_correct"),
                               QStringLiteral("sharpen_output")}) {
        if (settings.contains(key)
                && !rejectIf(key, !settings.value(key).isBool())) {
            return false;
        }
    }
    if (settings.contains(QStringLiteral("sharpen_strength"))) {
        const QJsonValue strength = settings.value(QStringLiteral("sharpen_strength"));
        const double value = strength.toDouble(-1.0);
        const bool bad = !strength.isDouble() || !std::isfinite(value)
            || std::floor(value) != value || value < 0.0 || value > 200.0;
        if (!rejectIf(QStringLiteral("sharpen_strength"), bad)) return false;
    }
    if (settings.contains(QStringLiteral("defect_mask_sha256"))) {
        const QJsonValue digest = settings.value(QStringLiteral("defect_mask_sha256"));
        const bool bad = !(digest.isNull() || (digest.isString() && digest.toString().isEmpty()));
        if (!rejectIf(QStringLiteral("defect_mask_sha256"), bad)) return false;
    }
    if (settings.contains(QStringLiteral("exposure_reference_index"))
            && !rejectIf(QStringLiteral("exposure_reference_index"),
                         !settings.value(QStringLiteral("exposure_reference_index")).isNull())) {
        return false;
    }
    if (settings.contains(QStringLiteral("tile_enabled"))) {
        const QJsonValue enabled = settings.value(QStringLiteral("tile_enabled"));
        if (!rejectIf(QStringLiteral("tile_enabled"), !enabled.isBool() || !enabled.toBool())) return false;
    }
    const struct { const char* key; double value; } numericDefaults[] = {
        {"tile_block_size", kTileBlockSize},
        {"tile_overlap", kTileOverlap},
        {"tile_threshold", kTileThreshold},
        {"reg_downscale_width", kRegDownscaleWidth},
        {"ai_batch_size", kAiBatchSize},
    };
    for (const auto& entry : numericDefaults) {
        const QString key = QString::fromLatin1(entry.key);
        if (settings.contains(key)
                && !rejectIf(key, !default_number_or_null(settings.value(key), entry.value))) {
            return false;
        }
    }
    if (settings.contains(QStringLiteral("brightness_by_method"))
            && !validate_brightness(settings.value(QStringLiteral("brightness_by_method")), error)) {
        return false;
    }
    if (settings.contains(QStringLiteral("registration_parameters"))
            && !validate_registrations(settings.value(QStringLiteral("registration_parameters")), error)) {
        return false;
    }
    if (settings.contains(QStringLiteral("current_index"))) {
        const QJsonValue current = settings.value(QStringLiteral("current_index"));
        if (!rejectIf(QStringLiteral("current_index"), !current.isNull() && !integral_number(current, -1.0))) {
            return false;
        }
    }
    return true;
}

} // namespace

bool validate_native_project_load(const QJsonObject& root, QString* error) {
    if (error) error->clear();
    const QJsonValue versionValue = root.value(QStringLiteral("openfocus_project"));
    const double versionDouble = versionValue.toDouble(-1.0);
    const int version = static_cast<int>(versionDouble);
    if (!versionValue.isDouble() || !std::isfinite(versionDouble) || versionDouble != version
            || version < 1 || version > 4) {
        if (error) *error = QStringLiteral("Unsupported OpenFocus project format version.");
        return false;
    }
    if (root.contains(QStringLiteral("retouch_session"))) {
        if (error) *error = QStringLiteral("Native GUI does not support resumable retouch projects.");
        return false;
    }
    if (root.contains(QStringLiteral("recovery_document"))) {
        if (error) *error = QStringLiteral("Native GUI does not support project recovery documents.");
        return false;
    }
    static const QSet<QString> allowedRoots = {
        QStringLiteral("openfocus_project"), QStringLiteral("app_version"), QStringLiteral("sources"),
        QStringLiteral("source_folders"), QStringLiteral("scale_factor"), QStringLiteral("source_px_um"),
        QStringLiteral("linear_raw"), QStringLiteral("settings"), QStringLiteral("labels"),
        QStringLiteral("frame_order"), QStringLiteral("source_transforms"),
        QStringLiteral("unrecoverable_source_changes"), QStringLiteral("roi_selection"),
        QStringLiteral("alignment_roi"), QStringLiteral("owned_sidecars"),
    };
    for (auto it = root.begin(); it != root.end(); ++it) {
        if (!allowedRoots.contains(it.key())) {
            if (error) {
                *error = QStringLiteral("Unsupported OpenFocus project root field: ") + it.key();
            }
            return false;
        }
    }
    if (root.contains(QStringLiteral("source_px_um"))
            && !root.value(QStringLiteral("source_px_um")).isNull()) {
        return reject_field(error, QStringLiteral("source_px_um"));
    }
    if (root.contains(QStringLiteral("owned_sidecars"))) {
        const QJsonValue owned = root.value(QStringLiteral("owned_sidecars"));
        if (!owned.isArray()) return reject_field(error, QStringLiteral("owned_sidecars"));
        if (!owned.toArray().isEmpty()) {
            if (error) *error = QStringLiteral("Native GUI does not support owned project sidecars.");
            return false;
        }
    }
    if (!validate_frame_order(root, error)) return false;
    if (!validate_settings(root, error)) return false;
    return validate_labels_project_guard(root, error);
}

void apply_native_project_save_defaults(QJsonObject* root, QJsonObject* settings) {
    if (!root || !settings) return;
    QJsonObject updatedSettings = *settings;
    updatedSettings.insert(QStringLiteral("stack_reverse_order"),
                           updatedSettings.value(QStringLiteral("stack_reverse_order")).toBool(false));
    updatedSettings.insert(QStringLiteral("base_frame_correct"),
                           updatedSettings.value(QStringLiteral("base_frame_correct")).toBool(false));
    updatedSettings.insert(QStringLiteral("sharpen_output"),
                           updatedSettings.value(QStringLiteral("sharpen_output")).toBool(false));
    if (!updatedSettings.contains(QStringLiteral("sharpen_strength"))) {
        updatedSettings.insert(QStringLiteral("sharpen_strength"), 100);
    }
    updatedSettings.insert(QStringLiteral("defect_mask_sha256"), QString());
    updatedSettings.insert(QStringLiteral("exposure_reference_index"), QJsonValue::Null);
    updatedSettings.insert(QStringLiteral("tile_enabled"), true);
    updatedSettings.insert(QStringLiteral("tile_block_size"), static_cast<int>(kTileBlockSize));
    updatedSettings.insert(QStringLiteral("tile_overlap"), static_cast<int>(kTileOverlap));
    updatedSettings.insert(QStringLiteral("tile_threshold"), static_cast<int>(kTileThreshold));
    updatedSettings.insert(QStringLiteral("reg_downscale_width"), static_cast<int>(kRegDownscaleWidth));
    updatedSettings.insert(QStringLiteral("ai_batch_size"), static_cast<int>(kAiBatchSize));
    updatedSettings.insert(QStringLiteral("brightness_by_method"), default_brightness_by_method());
    updatedSettings.insert(QStringLiteral("registration_parameters"), default_registration_parameters());
    updatedSettings.insert(QStringLiteral("current_index"), -1);

    QJsonArray updatedFrames;
    const QJsonArray frames = root->value(QStringLiteral("frame_order")).toArray();
    for (const QJsonValue& value : frames) {
        QJsonObject frame = value.toObject();
        frame.remove(QStringLiteral("fusion_mask"));
        frame.remove(QStringLiteral("snapshot"));
        frame.remove(QStringLiteral("snapshot_scale"));
        frame.insert(QStringLiteral("page"), QJsonValue::Null);
        frame.insert(QStringLiteral("scale"), 1.0);
        frame.insert(QStringLiteral("transforms"), QJsonArray());
        updatedFrames.append(frame);
    }
    root->insert(QStringLiteral("frame_order"), updatedFrames);
    root->insert(QStringLiteral("source_px_um"), QJsonValue::Null);
    root->insert(QStringLiteral("owned_sidecars"), QJsonArray());
    root->remove(QStringLiteral("recovery_document"));
    root->remove(QStringLiteral("retouch_session"));
    root->insert(QStringLiteral("settings"), updatedSettings);
    *settings = updatedSettings;
}

} // namespace openfocus::native_gui
