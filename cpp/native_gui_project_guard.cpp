#include "native_gui_project_guard.hpp"
#include "native_gui_annotation_macros.hpp"
#include "native_gui_labels.hpp"

#include <QFileInfo>
#include <QJsonArray>
#include <QJsonValue>
#include <QSet>
#include <cmath>
#include <limits>
#include <utility>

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

bool watermark_control_chars(const QString& text) {
    for (const QChar ch : text) {
        const QChar::Category category = ch.category();
        if (category == QChar::Other_Control || ch.unicode() == 0x2028 || ch.unicode() == 0x2029) {
            return true;
        }
    }
    return false;
}

bool watermark_style_key(const QString& key) {
    static const QSet<QString> keys = {
        QStringLiteral("text"), QStringLiteral("font_family"),
        QStringLiteral("size_percent"), QStringLiteral("opacity"),
        QStringLiteral("color"), QStringLiteral("angle"), QStringLiteral("density"),
        QStringLiteral("copyright_enabled"), QStringLiteral("copyright_position"),
        QStringLiteral("mode"), QStringLiteral("position"),
        QStringLiteral("custom_x"), QStringLiteral("custom_y"),
    };
    return keys.contains(key);
}

bool validate_watermark_style(const QJsonObject& style, const QString& prefix, QString* error) {
    for (auto it = style.begin(); it != style.end(); ++it) {
        if (!watermark_style_key(it.key())) return reject_field(error, prefix + it.key());
    }
    auto validString = [&](const QString& key, const QStringList& allowed) {
        if (!style.contains(key)) return true;
        const QJsonValue value = style.value(key);
        return value.isString() && allowed.contains(value.toString());
    };
    if (!validString(QStringLiteral("position"),
            {QStringLiteral("bottom_right"), QStringLiteral("bottom_left"),
             QStringLiteral("top_right"), QStringLiteral("top_left"),
             QStringLiteral("center"), QStringLiteral("custom")})
            || !validString(QStringLiteral("color"),
                            {QStringLiteral("white"), QStringLiteral("black")})
            || !validString(QStringLiteral("density"),
                            {QStringLiteral("sparse"), QStringLiteral("standard"),
                             QStringLiteral("dense")})
            || !validString(QStringLiteral("mode"),
                            {QStringLiteral("single"), QStringLiteral("tiled")})
            || !validString(QStringLiteral("copyright_position"), {QStringLiteral("prefix")})) {
        return reject_field(error, prefix + QStringLiteral("style"));
    }
    if (style.contains(QStringLiteral("font_family"))) {
        const QJsonValue value = style.value(QStringLiteral("font_family"));
        if (!value.isNull() && (!value.isString() || value.toString().size() > 256
                || watermark_control_chars(value.toString()))) {
            return reject_field(error, prefix + QStringLiteral("font_family"));
        }
    }
    if (style.contains(QStringLiteral("text"))) {
        const QJsonValue value = style.value(QStringLiteral("text"));
        if (!value.isString() || value.toString().size() > 80
                || watermark_control_chars(value.toString())) {
            return reject_field(error, prefix + QStringLiteral("text"));
        }
        const QString effectiveMode = style.contains(QStringLiteral("mode"))
            ? style.value(QStringLiteral("mode")).toString() : QStringLiteral("single");
        if (!annotation_macro_text_supported(value.toString(), effectiveMode)) {
            return reject_field(error, prefix + QStringLiteral("text"));
        }
    }
    if (style.contains(QStringLiteral("copyright_enabled"))) {
        const QJsonValue value = style.value(QStringLiteral("copyright_enabled"));
        if (!value.isBool() || value.toBool()) {
            return reject_field(error, prefix + QStringLiteral("copyright_enabled"));
        }
    }
    auto validNumber = [&](const QString& key, double low, double high) {
        if (!style.contains(key)) return true;
        const QJsonValue value = style.value(key);
        const double number = value.toDouble(std::numeric_limits<double>::quiet_NaN());
        return value.isDouble() && std::isfinite(number) && number >= low && number <= high;
    };
    for (const auto& entry : {
             std::pair<const char*, std::pair<double, double>>{"opacity", {0.05, 0.90}},
             std::pair<const char*, std::pair<double, double>>{"size_percent", {1.0, 12.0}},
             std::pair<const char*, std::pair<double, double>>{"angle", {-60.0, 60.0}},
             std::pair<const char*, std::pair<double, double>>{"custom_x", {0.0, 1.0}},
             std::pair<const char*, std::pair<double, double>>{"custom_y", {0.0, 1.0}}}) {
        const QString key = QString::fromLatin1(entry.first);
        if (!validNumber(key, entry.second.first, entry.second.second)) {
            return reject_field(error, prefix + key);
        }
    }
    return true;
}

bool validate_watermark(const QJsonObject& settings, QString* error) {
    if (!settings.contains(QStringLiteral("watermark"))) return true;
    const QJsonValue watermarkValue = settings.value(QStringLiteral("watermark"));
    if (watermarkValue.isNull()) return true;
    if (!watermarkValue.isObject()) return reject_field(error, QStringLiteral("settings.watermark"));
    const QJsonObject watermark = watermarkValue.toObject();
    if (watermark.isEmpty()) return true;
    const QString prefix = QStringLiteral("settings.watermark.");
    for (auto it = watermark.begin(); it != watermark.end(); ++it) {
        if (!watermark_style_key(it.key()) && it.key() != QStringLiteral("enabled")
                && it.key() != QStringLiteral("targets") && it.key() != QStringLiteral("source")
                && it.key() != QStringLiteral("registered") && it.key() != QStringLiteral("output")
                && it.key() != QStringLiteral("outputs")) {
            return reject_field(error, prefix + it.key());
        }
    }
    for (const QString& key : {QStringLiteral("source"), QStringLiteral("registered")}) {
        if (watermark.contains(key) && !watermark.value(key).isUndefined()
                && !watermark.value(key).isNull()) {
            return reject_field(error, prefix + key);
        }
    }
    if (watermark.contains(QStringLiteral("outputs"))) {
        const QJsonValue outputs = watermark.value(QStringLiteral("outputs"));
        if (!outputs.isNull() && !(outputs.isObject() && outputs.toObject().isEmpty())) {
            return reject_field(error, prefix + QStringLiteral("outputs"));
        }
    }
    if (watermark.contains(QStringLiteral("enabled")) && !watermark.value(QStringLiteral("enabled")).isBool()) {
        return reject_field(error, prefix + QStringLiteral("enabled"));
    }
    if (watermark.contains(QStringLiteral("targets"))) {
        const QJsonValue targets = watermark.value(QStringLiteral("targets"));
        if (!targets.isArray()) return reject_field(error, prefix + QStringLiteral("targets"));
        for (const QJsonValue& item : targets.toArray()) {
            if (!item.isString() || item.toString() != QStringLiteral("output")) {
                return reject_field(error, prefix + QStringLiteral("targets"));
            }
        }
    }
    if (watermark.contains(QStringLiteral("output"))) {
        const QJsonValue output = watermark.value(QStringLiteral("output"));
        if (!output.isNull()) {
            if (!output.isObject()) return reject_field(error, prefix + QStringLiteral("output"));
            if (!validate_watermark_style(output.toObject(), prefix + QStringLiteral("output."), error)) {
                return false;
            }
        }
    }
    QJsonObject rootStyle;
    for (auto it = watermark.begin(); it != watermark.end(); ++it) {
        if (watermark_style_key(it.key())) rootStyle.insert(it.key(), it.value());
    }
    return validate_watermark_style(rootStyle, prefix, error);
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
            if (!page.isNull()) {
                const double value = page.toDouble();
                if (!page.isDouble() || !std::isfinite(value) || std::floor(value) != value
                        || value < 0.0 || value > 2147483647.0) {
                    return reject_field(error, prefix + QStringLiteral(".page"));
                }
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
    if (!validate_watermark(settings, error)) return false;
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
        if (!frame.contains(QStringLiteral("page"))) {
            frame.insert(QStringLiteral("page"), QJsonValue::Null);
        }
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

void build_native_project_frame_order(
        const QStringList& stackPaths,
        const QList<int>& stackPages,
        QJsonArray* sources,
        QJsonArray* sourceFolders,
        QJsonArray* frameOrder) {
    if (!sources || !sourceFolders || !frameOrder) return;
    QStringList absolutePaths;
    absolutePaths.reserve(stackPaths.size());
    for (const QString& path : stackPaths) {
        absolutePaths.append(QFileInfo(path).absoluteFilePath());
    }
    QStringList uniqueSources;
    for (qsizetype i = 0; i < absolutePaths.size(); ++i) {
        const QString& absolute = absolutePaths.at(i);
        int sourceIndex = uniqueSources.indexOf(absolute);
        if (sourceIndex < 0) {
            sourceIndex = static_cast<int>(uniqueSources.size());
            uniqueSources.append(absolute);
            sources->append(absolute);
            sourceFolders->append(QFileInfo(absolute).absolutePath());
        }
        int samePathCount = 0;
        for (const QString& other : absolutePaths) {
            if (other == absolute) ++samePathCount;
        }
        const QString suffix = QFileInfo(absolute).suffix().toLower();
        const bool tiff = suffix == QStringLiteral("tif") || suffix == QStringLiteral("tiff");
        const int page = stackPages.value(i, 0);
        QJsonObject frame;
        frame.insert(QStringLiteral("source"), sourceIndex);
        if (samePathCount > 1 && tiff) {
            const QString stem = QFileInfo(absolute).completeBaseName();
            frame.insert(QStringLiteral("name"),
                QStringLiteral("%1_page_%2.tif").arg(stem).arg(page + 1, 3, 10, QLatin1Char('0')));
        } else {
            frame.insert(QStringLiteral("name"), QFileInfo(absolute).fileName());
        }
        frame.insert(QStringLiteral("page"), page);
        frameOrder->append(frame);
    }
}

bool parse_native_frame_page(const QJsonValue& value, int* outPage, QString* error) {
    if (!outPage) return false;
    *outPage = 0;
    if (value.isUndefined() || value.isNull()) return true;
    const double real = value.toDouble();
    if (!value.isDouble() || !std::isfinite(real) || std::floor(real) != real
            || real < 0.0 || real > 2147483647.0) {
        if (error) *error = QStringLiteral("Project frame order has an invalid TIFF page index.");
        return false;
    }
    *outPage = static_cast<int>(real);
    return true;
}

} // namespace openfocus::native_gui
