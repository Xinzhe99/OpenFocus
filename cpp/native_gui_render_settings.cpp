#include "native_gui_render_settings.hpp"

#include "native_gui_batch.hpp"
#include "native_gui_i18n.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QCoreApplication>
#include <QFile>
#include <QFormLayout>
#include <QJsonValue>
#include <QSettings>
#include <QSpinBox>
#include <QWidget>

#include <algorithm>
#include <cstdio>

namespace openfocus::native_gui {
namespace {

constexpr int kDefaultSharpenStrength = 100;
constexpr int kMaxSharpenStrength = 200;
constexpr int kOpenFocusAlignment = 2;

int clamp_strength(int value) {
    return std::clamp(value, 0, kMaxSharpenStrength);
}

} // namespace

RenderSettingsControls* add_render_settings(
        QWidget* parent, QFormLayout* form, QComboBox* alignment) {
    auto* controls = new RenderSettingsControls();
    controls->alignment = alignment;
    controls->reverseOrder = new QCheckBox(parent);
    controls->reverseOrder->setObjectName(QStringLiteral("chk_reverse_order"));
    controls->reverseOrder->setText(translate_text(QStringLiteral("Reverse frame order")));
    controls->reverseOrder->setToolTip(translate_text(
        QStringLiteral("Reverse the frame order before alignment and stacking.")));
    controls->reverseOrder->setChecked(false);
    form->addRow(QStringLiteral("Frame order"), controls->reverseOrder);

    controls->baseFrameCorrect = new QCheckBox(parent);
    controls->baseFrameCorrect->setObjectName(QStringLiteral("chk_base_correct"));
    controls->baseFrameCorrect->setText(translate_text(QStringLiteral("Base-frame correction")));
    controls->baseFrameCorrect->setToolTip(translate_text(
        QStringLiteral("Blend the first frame's low-frequency tones into the fused output.")));
    controls->baseFrameCorrect->setChecked(false);
    form->addRow(QString(), controls->baseFrameCorrect);

    controls->sharpenOutput = new QCheckBox(parent);
    controls->sharpenOutput->setObjectName(QStringLiteral("chk_sharpen_output"));
    controls->sharpenOutput->setText(translate_text(QStringLiteral("Sharpen output")));
    controls->sharpenOutput->setToolTip(translate_text(
        QStringLiteral("Apply an unsharp mask to the fused output.")));
    controls->sharpenOutput->setChecked(false);
    form->addRow(QString(), controls->sharpenOutput);

    controls->sharpenStrength = new QSpinBox(parent);
    controls->sharpenStrength->setObjectName(QStringLiteral("spin_sharpen_strength"));
    controls->sharpenStrength->setRange(0, kMaxSharpenStrength);
    controls->sharpenStrength->setValue(kDefaultSharpenStrength);
    controls->sharpenStrength->setSuffix(QStringLiteral("%"));
    controls->sharpenStrength->setToolTip(translate_text(
        QStringLiteral("Output sharpening strength 0–200%.")));
    form->addRow(QStringLiteral("Sharpen strength"), controls->sharpenStrength);
    QObject::connect(controls->sharpenOutput, &QCheckBox::toggled, controls->sharpenOutput,
                     [controls](bool enabled) {
                         if (controls->sharpenStrength) controls->sharpenStrength->setEnabled(enabled);
                     });
    controls->sharpenStrength->setEnabled(false);
    return controls;
}

void reset_render_settings(const RenderSettingsControls* controls) {
    if (!controls) return;
    if (controls->reverseOrder) controls->reverseOrder->setChecked(false);
    if (controls->baseFrameCorrect) controls->baseFrameCorrect->setChecked(false);
    if (controls->sharpenOutput) controls->sharpenOutput->setChecked(false);
    if (controls->sharpenStrength) controls->sharpenStrength->setValue(kDefaultSharpenStrength);
}

void apply_render_settings_to_options(
        const RenderSettingsControls* controls, of_fuse_options_t* opts) {
    if (!controls || !opts) return;
    opts->reverse_order = controls->reverseOrder && controls->reverseOrder->isChecked() ? 1 : 0;
    opts->base_frame_correct =
        controls->baseFrameCorrect && controls->baseFrameCorrect->isChecked() ? 1 : 0;
    opts->sharpen_output =
        controls->sharpenOutput && controls->sharpenOutput->isChecked() ? 1 : 0;
    opts->sharpen_strength = controls->sharpenStrength
        ? clamp_strength(controls->sharpenStrength->value()) : kDefaultSharpenStrength;
}

void load_render_settings(const RenderSettingsControls* controls, QSettings& settings) {
    if (!controls) return;
    if (controls->reverseOrder) {
        controls->reverseOrder->setChecked(
            settings.value(QStringLiteral("native-gui/reverse_order"), false).toBool());
    }
    if (controls->baseFrameCorrect) {
        controls->baseFrameCorrect->setChecked(
            settings.value(QStringLiteral("native-gui/base_frame_correct"), false).toBool());
    }
    if (controls->sharpenOutput) {
        controls->sharpenOutput->setChecked(
            settings.value(QStringLiteral("native-gui/sharpen_output"), false).toBool());
    }
    if (controls->sharpenStrength) {
        controls->sharpenStrength->setValue(clamp_strength(
            settings.value(QStringLiteral("native-gui/sharpen_strength"),
                           kDefaultSharpenStrength).toInt()));
    }
}

void save_render_settings(const RenderSettingsControls* controls, QSettings& settings) {
    if (!controls) return;
    settings.setValue(QStringLiteral("native-gui/reverse_order"),
                      controls->reverseOrder && controls->reverseOrder->isChecked());
    settings.setValue(QStringLiteral("native-gui/base_frame_correct"),
                      controls->baseFrameCorrect && controls->baseFrameCorrect->isChecked());
    settings.setValue(QStringLiteral("native-gui/sharpen_output"),
                      controls->sharpenOutput && controls->sharpenOutput->isChecked());
    settings.setValue(QStringLiteral("native-gui/sharpen_strength"),
                      controls->sharpenStrength
                          ? clamp_strength(controls->sharpenStrength->value())
                          : kDefaultSharpenStrength);
}

void load_render_settings_project(
        const RenderSettingsControls* controls, const QJsonObject& settings) {
    if (!controls) return;
    if (controls->reverseOrder) {
        controls->reverseOrder->setChecked(
            settings.value(QStringLiteral("stack_reverse_order")).toBool(false));
    }
    if (controls->baseFrameCorrect) {
        controls->baseFrameCorrect->setChecked(
            settings.value(QStringLiteral("base_frame_correct")).toBool(false));
    }
    if (controls->sharpenOutput) {
        controls->sharpenOutput->setChecked(
            settings.value(QStringLiteral("sharpen_output")).toBool(false));
    }
    if (controls->sharpenStrength) {
        const int strength = settings.value(QStringLiteral("sharpen_strength"))
            .toInt(kDefaultSharpenStrength);
        controls->sharpenStrength->setValue(clamp_strength(strength));
    }
}

void store_render_settings_project(
        const RenderSettingsControls* controls, QJsonObject* settings) {
    if (!settings) return;
    settings->insert(QStringLiteral("stack_reverse_order"),
                     controls && controls->reverseOrder && controls->reverseOrder->isChecked());
    settings->insert(QStringLiteral("base_frame_correct"),
                     controls && controls->baseFrameCorrect
                         && controls->baseFrameCorrect->isChecked());
    settings->insert(QStringLiteral("sharpen_output"),
                     controls && controls->sharpenOutput && controls->sharpenOutput->isChecked());
    settings->insert(QStringLiteral("sharpen_strength"),
                     controls && controls->sharpenStrength
                         ? clamp_strength(controls->sharpenStrength->value())
                         : kDefaultSharpenStrength);
}

bool run_render_settings_smoke_or_exit(
        const RenderSettingsControls* controls, const QString& settingsPath,
        const std::function<of_fuse_options_t()>& captureOptions) {
    auto fail = [](const QString& message) {
        std::fprintf(stderr, "smoke: render settings: %s\n", message.toUtf8().constData());
        QCoreApplication::exit(2);
        return false;
    };
    if (!controls || !controls->reverseOrder || !controls->baseFrameCorrect
            || !controls->sharpenOutput || !controls->sharpenStrength || !captureOptions) {
        return fail(QStringLiteral("missing controls"));
    }
    if (controls->alignment && controls->alignment->currentIndex() != kOpenFocusAlignment) {
        return fail(QStringLiteral("default alignment is not OpenFocus"));
    }
    const int originalReverse = controls->reverseOrder->isChecked() ? 1 : 0;
    const int originalBase = controls->baseFrameCorrect->isChecked() ? 1 : 0;
    const int originalSharpen = controls->sharpenOutput->isChecked() ? 1 : 0;
    const int originalStrength = controls->sharpenStrength->value();

    of_fuse_options_t defaults = captureOptions();
    if (defaults.struct_size != static_cast<uint32_t>(sizeof(of_fuse_options_t))
            || defaults.align_mode != OF_ALIGN_OPENFOCUS
            || defaults.reverse_order != 0 || defaults.base_frame_correct != 0
            || defaults.sharpen_output != 0 || defaults.sharpen_strength != kDefaultSharpenStrength) {
        return fail(QStringLiteral("default options mismatch"));
    }
    controls->reverseOrder->setChecked(true);
    controls->baseFrameCorrect->setChecked(true);
    controls->sharpenOutput->setChecked(true);
    controls->sharpenStrength->setValue(123);
    const of_fuse_options_t custom = captureOptions();
    if (custom.reverse_order != 1 || custom.base_frame_correct != 1
            || custom.sharpen_output != 1 || custom.sharpen_strength != 123) {
        return fail(QStringLiteral("capture options mismatch"));
    }

    QFile::remove(settingsPath);
    {
        QSettings settings(settingsPath, QSettings::IniFormat);
        save_render_settings(controls, settings);
        reset_render_settings(controls);
        load_render_settings(controls, settings);
        settings.sync();
    }
    if (!controls->reverseOrder->isChecked() || !controls->baseFrameCorrect->isChecked()
            || !controls->sharpenOutput->isChecked()
            || controls->sharpenStrength->value() != 123) {
        return fail(QStringLiteral("settings roundtrip mismatch"));
    }

    QJsonObject projectSettings;
    store_render_settings_project(controls, &projectSettings);
    reset_render_settings(controls);
    load_render_settings_project(controls, projectSettings);
    if (!controls->reverseOrder->isChecked() || !controls->baseFrameCorrect->isChecked()
            || !controls->sharpenOutput->isChecked()
            || controls->sharpenStrength->value() != 123) {
        return fail(QStringLiteral("project roundtrip mismatch"));
    }

    const BatchJob job = batch_job_snapshot(
        QStringList() << QStringLiteral("smoke.tif"), 0, 90, false, 0, 0, 0, 0, custom);
    if (job.fuse.reverse_order != 1 || job.fuse.base_frame_correct != 1
            || job.fuse.sharpen_output != 1 || job.fuse.sharpen_strength != 123) {
        return fail(QStringLiteral("batch snapshot mismatch"));
    }

    controls->reverseOrder->setChecked(originalReverse != 0);
    controls->baseFrameCorrect->setChecked(originalBase != 0);
    controls->sharpenOutput->setChecked(originalSharpen != 0);
    controls->sharpenStrength->setValue(originalStrength);
    QFile::remove(settingsPath);
    return true;
}

} // namespace openfocus::native_gui
