#include "native_gui_tone.hpp"

#include "native_gui_canvas.hpp"
#include "native_gui_i18n.hpp"

#include <QAction>
#include <QCoreApplication>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFile>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QImage>
#include <QImageReader>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QJsonValue>
#include <QLabel>
#include <QList>
#include <QMenu>
#include <QPushButton>
#include <QStringList>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace openfocus::native_gui {

namespace {

constexpr int kMaxUndoStates = 64;
constexpr int kExposureRangeHundredths = 200; // +/-2 EV, matching retouch UI.
constexpr int kContrastRangeHundredths = 100; // +/-1 EV, matching retouch UI.
constexpr int kUnitRangeHundredths = 100;     // [-1, 1] for highlights/shadows/saturation/temperature.
constexpr int kSharpenMaxPercent = 200;       // Matches utils/output_sharpen.py.

QString last_error_text() {
    const char* message = of_last_error_message();
    return message == nullptr ? QString() : QString::fromUtf8(message);
}

of_tone_settings_t identity_tones() {
    of_tone_settings_t out{};
    of_tone_settings_init_defaults(&out);
    return out;
}

bool same_tone(float a, float b) noexcept {
    return a == b;
}

bool same_tone_settings(const of_tone_settings_t& a, const of_tone_settings_t& b) noexcept {
    return same_tone(a.exposure, b.exposure) && same_tone(a.contrast, b.contrast)
        && same_tone(a.highlights, b.highlights) && same_tone(a.shadows, b.shadows)
        && same_tone(a.saturation, b.saturation) && same_tone(a.temperature, b.temperature)
        && same_tone(a.sharpen, b.sharpen);
}

bool close_tone_settings(const of_tone_settings_t& a, const of_tone_settings_t& b) noexcept {
    auto close = [](float x, float y) { return std::fabs(x - y) <= 1e-6f; };
    return close(a.exposure, b.exposure) && close(a.contrast, b.contrast)
        && close(a.highlights, b.highlights) && close(a.shadows, b.shadows)
        && close(a.saturation, b.saturation) && close(a.temperature, b.temperature)
        && close(a.sharpen, b.sharpen);
}

bool read_tone_float(const QJsonObject& object, const char* key, float* out) {
    const QJsonValue value = object.value(QString::fromLatin1(key));
    if (value.isUndefined()) {
        *out = 0.0f;
        return true;
    }
    if (!value.isDouble()) return false;
    const double real = value.toDouble();
    if (!std::isfinite(real) || real < -1e9 || real > 1e9) return false;
    *out = static_cast<float>(real);
    return true;
}

bool tone_from_json(const QJsonObject& object, of_tone_settings_t* out) {
    of_tone_settings_t tone = identity_tones();
    if (!read_tone_float(object, "exposure", &tone.exposure)
            || !read_tone_float(object, "contrast", &tone.contrast)
            || !read_tone_float(object, "highlights", &tone.highlights)
            || !read_tone_float(object, "shadows", &tone.shadows)
            || !read_tone_float(object, "saturation", &tone.saturation)
            || !read_tone_float(object, "temperature", &tone.temperature)
            || !read_tone_float(object, "sharpen", &tone.sharpen)) {
        return false;
    }
    *out = tone;
    return true;
}

QJsonObject tone_to_json(const of_tone_settings_t& tone) {
    QJsonObject object;
    object.insert(QString("exposure"), tone.exposure);
    object.insert(QString("contrast"), tone.contrast);
    object.insert(QString("highlights"), tone.highlights);
    object.insert(QString("shadows"), tone.shadows);
    object.insert(QString("saturation"), tone.saturation);
    object.insert(QString("temperature"), tone.temperature);
    object.insert(QString("sharpen"), tone.sharpen);
    return object;
}

void repaint_canvas(QWidget* parent) {
    if (parent == nullptr) return;
    if (auto* canvas = parent->findChild<::CanvasWidget*>()) {
        canvas->update();
    }
}

void set_error(QString* error, const QString& message) {
    if (error != nullptr) *error = message;
}

void smoke_fail(const QString& message) {
    std::fprintf(stderr, "smoke: retouch tones failed: %s\n", qPrintable(message));
    QCoreApplication::exit(2);
}

}  // namespace

class ToneDialog final : public QDialog {
public:
    ToneDialog(of_session_t* session, QWidget* parent)
        : QDialog(parent), m_session(session) {
        setWindowTitle(QString("Retouch Tones"));
        setModal(false);
        setMinimumWidth(440);

        QVBoxLayout* layout = new QVBoxLayout(this);
        QFormLayout* form = new QFormLayout();
        m_exposure = addSpin(form, QString("Exposure"), -kExposureRangeHundredths / 100.0,
            kExposureRangeHundredths / 100.0, 0.05, 2, QString(" EV"), QString("toneExposure"),
            QString("Exposure/brightness in EV (2^x), matching native adjust_tones."));
        m_contrast = addSpin(form, QString("Contrast"), -kContrastRangeHundredths / 100.0,
            kContrastRangeHundredths / 100.0, 0.05, 2, QString(" EV"), QString("toneContrast"),
            QString("Contrast in EV (2^x), matching native adjust_tones."));
        m_highlights = addSpin(form, QString("Highlights"), -1.0, 1.0, 0.05, 2, QString(),
            QString("toneHighlights"), QString("Highlight adjustment in [-1, 1]."));
        m_shadows = addSpin(form, QString("Shadows"), -1.0, 1.0, 0.05, 2, QString(),
            QString("toneShadows"), QString("Shadow adjustment in [-1, 1]."));
        m_saturation = addSpin(form, QString("Saturation"), -1.0, 1.0, 0.05, 2, QString(),
            QString("toneSaturation"), QString("Saturation adjustment in [-1, 1]."));
        m_temperature = addSpin(form, QString("Temperature"), -1.0, 1.0, 0.05, 2, QString(),
            QString("toneTemperature"), QString("Warm/cool color temperature in [-1, 1]."));
        m_sharpen = addSpin(form, QString("Sharpen"), 0.0, kSharpenMaxPercent, 5.0, 0, QString("%"),
            QString("toneSharpen"), QString("Global unsharp strength percent (0-200), matching output sharpen."));
        layout->addLayout(form);
        m_status = new QLabel(this);
        m_status->setObjectName(QString("mutedLabel"));
        layout->addWidget(m_status);

        QHBoxLayout* buttons = new QHBoxLayout();
        m_reset = new QPushButton(QString("Reset"), this);
        m_reset->setToolTip(QString("Set all tone controls to identity and restore the original fused output."));
        connect(m_reset, &QPushButton::clicked, this, [this]() { resetAll(); });
        buttons->addWidget(m_reset);
        m_undo = new QPushButton(QString("Undo"), this);
        m_undo->setToolTip(QString("Undo the last tone preview change."));
        connect(m_undo, &QPushButton::clicked, this, [this]() { undoLast(); });
        buttons->addWidget(m_undo);
        buttons->addStretch(1);
        QPushButton* cancelButton = new QPushButton(QString("Cancel"), this);
        cancelButton->setToolTip(QString("Discard this dialog's tone preview and restore the previous settings."));
        connect(cancelButton, &QPushButton::clicked, this, [this]() { reject(); });
        buttons->addWidget(cancelButton);
        QPushButton* applyButton = new QPushButton(QString("Apply"), this);
        applyButton->setObjectName(QString("primary"));
        applyButton->setToolTip(QString("Keep the current live preview as the applied tone settings."));
        connect(applyButton, &QPushButton::clicked, this, [this]() {
            stopPreviewTimer();
            if (m_previewPending && !applyPending()) return;
            m_baseline = m_pending;
            m_history.clear();
            accept();
        });
        buttons->addWidget(applyButton);
        layout->addLayout(buttons);
        m_previewTimer = new QTimer(this);
        m_previewTimer->setSingleShot(true);
        m_previewTimer->setInterval(60);
        connect(m_previewTimer, &QTimer::timeout, this, [this]() { applyPending(); });
    }

    void syncFromSession() {
        stopPreviewTimer();
        m_previewPending = false;
        of_tone_settings_t current = identity_tones();
        if (m_session != nullptr) {
            if (of_session_get_tone_settings(m_session, &current) != OF_STATUS_OK) {
                current = identity_tones();
            }
        }
        m_syncing = true;
        setControls(current);
        m_syncing = false;
        m_pending = current;
        m_baseline = current;
        m_history.clear();
        updateButtons();
    }

    void reject() override {
        stopPreviewTimer();
        m_previewPending = false;
        if (m_session != nullptr) {
            of_session_set_tone_settings(m_session, &m_baseline);
        }
        m_pending = m_baseline;
        m_syncing = true;
        setControls(m_baseline);
        m_syncing = false;
        repaint_canvas(parentWidget());
        QDialog::reject();
    }

private:
    QDoubleSpinBox* addSpin(
        QFormLayout* form,
        const QString& label,
        double minValue,
        double maxValue,
        double step,
        int decimals,
        const QString& suffix,
        const QString& objectName,
        const QString& tooltip) {
        QDoubleSpinBox* spin = new QDoubleSpinBox(this);
        spin->setRange(minValue, maxValue);
        spin->setSingleStep(step);
        spin->setDecimals(decimals);
        spin->setSuffix(suffix);
        spin->setObjectName(objectName);
        spin->setToolTip(tooltip);
        spin->setKeyboardTracking(false);
        connect(spin, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this,
            [this](double) { previewChanged(); });
        form->addRow(label, spin);
        return spin;
    }

    void setControls(const of_tone_settings_t& tone) {
        m_exposure->setValue(tone.exposure);
        m_contrast->setValue(tone.contrast);
        m_highlights->setValue(tone.highlights);
        m_shadows->setValue(tone.shadows);
        m_saturation->setValue(tone.saturation);
        m_temperature->setValue(tone.temperature);
        m_sharpen->setValue(tone.sharpen);
    }

    of_tone_settings_t controlsValue() const {
        of_tone_settings_t tone = identity_tones();
        tone.exposure = static_cast<float>(m_exposure->value());
        tone.contrast = static_cast<float>(m_contrast->value());
        tone.highlights = static_cast<float>(m_highlights->value());
        tone.shadows = static_cast<float>(m_shadows->value());
        tone.saturation = static_cast<float>(m_saturation->value());
        tone.temperature = static_cast<float>(m_temperature->value());
        tone.sharpen = static_cast<float>(m_sharpen->value());
        return tone;
    }

    void updateButtons() {
        const of_tone_settings_t identity = identity_tones();
        m_reset->setEnabled(!same_tone_settings(m_pending, identity) || !m_history.isEmpty());
        m_undo->setEnabled(!m_history.isEmpty());
        set_localized_text(m_status, same_tone_settings(m_pending, identity)
            ? QString("Identity — original fused output")
            : QString("Preview active — non-destructive"));
    }

    void stopPreviewTimer() {
        if (m_previewTimer != nullptr) m_previewTimer->stop();
    }

    bool applyPending() {
        m_previewPending = false;
        if (m_session == nullptr) return false;
        if (of_session_set_tone_settings(m_session, &m_pending) != OF_STATUS_OK) {
            set_localized_text(m_status, QString("Tone preview failed: ") + last_error_text());
            return false;
        }
        repaint_canvas(parentWidget());
        return true;
    }

    void pushHistory(const of_tone_settings_t& value) {
        m_history.append(value);
        while (m_history.size() > kMaxUndoStates) m_history.removeFirst();
    }

    void previewChanged() {
        if (m_syncing) return;
        const of_tone_settings_t next = controlsValue();
        if (same_tone_settings(next, m_pending)) return;
        pushHistory(m_pending);
        m_pending = next;
        m_previewPending = true;
        if (m_previewTimer != nullptr) m_previewTimer->start();
        updateButtons();
    }

    void resetAll() {
        const of_tone_settings_t identity = identity_tones();
        if (same_tone_settings(m_pending, identity)) {
            m_syncing = true;
            setControls(identity);
            m_syncing = false;
            updateButtons();
            return;
        }
        stopPreviewTimer();
        m_previewPending = false;
        pushHistory(m_pending);
        m_pending = identity;
        m_syncing = true;
        setControls(identity);
        m_syncing = false;
        applyPending();
        updateButtons();
    }

    void undoLast() {
        if (m_history.isEmpty()) return;
        stopPreviewTimer();
        m_previewPending = false;
        m_pending = m_history.takeLast();
        m_syncing = true;
        setControls(m_pending);
        m_syncing = false;
        applyPending();
        updateButtons();
    }

    of_session_t* m_session = nullptr;
    QDoubleSpinBox* m_exposure = nullptr;
    QDoubleSpinBox* m_contrast = nullptr;
    QDoubleSpinBox* m_highlights = nullptr;
    QDoubleSpinBox* m_shadows = nullptr;
    QDoubleSpinBox* m_saturation = nullptr;
    QDoubleSpinBox* m_temperature = nullptr;
    QDoubleSpinBox* m_sharpen = nullptr;
    QLabel* m_status = nullptr;
    QPushButton* m_reset = nullptr;
    QPushButton* m_undo = nullptr;
    QList<of_tone_settings_t> m_history;
    QTimer* m_previewTimer = nullptr;
    of_tone_settings_t m_pending{};
    of_tone_settings_t m_baseline{};
    bool m_syncing = false;
    bool m_previewPending = false;
};

ToneController::ToneController(of_session_t* session, QWidget* parent)
    : QObject(parent), m_session(session), m_parent(parent) {}

void ToneController::addToMenu(QMenu* menu) {
    if (menu == nullptr) return;
    QAction* tonesAction = new QAction(QString("Retouch &Tones..."), this);
    tonesAction->setToolTip(QString(
        "Global brightness/exposure, contrast, saturation, highlights, shadows, temperature, "
        "and sharpen controls with live non-destructive preview."));
    connect(tonesAction, &QAction::triggered, this, [this]() { openDialog(); });
    menu->addAction(tonesAction);

    m_resetAction = new QAction(QString("Reset Retouch &Tones"), this);
    m_resetAction->setToolTip(QString(
        "Reset all retouch tones to identity and restore the original fused output."));
    connect(m_resetAction, &QAction::triggered, this, [this]() { resetTones(); });
    menu->addAction(m_resetAction);
}

void ToneController::openDialog() {
    if (m_dialog == nullptr) {
        m_dialog = new ToneDialog(m_session, m_parent);
        connect(m_dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
    }
    auto* dialog = static_cast<ToneDialog*>(m_dialog);
    dialog->syncFromSession();
    dialog->show();
    dialog->raise();
    dialog->activateWindow();
}

void ToneController::resetTones() {
    const of_tone_settings_t defaults = identity_tones();
    if (m_session != nullptr) {
        of_session_set_tone_settings(m_session, &defaults);
    }
    repaint_canvas(m_parent);
    if (m_dialog != nullptr && m_dialog->isVisible()) {
        static_cast<ToneDialog*>(m_dialog)->syncFromSession();
    }
}

void ToneController::refresh() {
    if (m_dialog != nullptr && m_dialog->isVisible()) {
        static_cast<ToneDialog*>(m_dialog)->syncFromSession();
    }
}

void store_tone_project_settings(of_session_t* session, QJsonObject* settings) {
    if (session == nullptr || settings == nullptr) return;
    const of_tone_settings_t tone = tone_settings_for_snapshot(session);
    settings->insert(QString("native_gui_tone"), tone_to_json(tone));
}

bool parse_tone_project_settings(const QJsonObject& settings, of_tone_settings_t* out) {
    if (out == nullptr) return false;
    of_tone_settings_t tone = identity_tones();
    if (settings.contains(QString("native_gui_tone"))) {
        const QJsonValue value = settings.value(QString("native_gui_tone"));
        if (!value.isObject() || !tone_from_json(value.toObject(), &tone)) return false;
    }
    *out = tone;
    return true;
}

bool restore_tone_project_settings(of_session_t* session, const QJsonObject& settings) {
    if (session == nullptr) return false;
    of_tone_settings_t tone = identity_tones();
    if (!parse_tone_project_settings(settings, &tone)) return false;
    return of_session_set_tone_settings(session, &tone) == OF_STATUS_OK;
}

QString tone_preference_string(const of_session_t* session) {
    if (session == nullptr) return QString();
    const of_tone_settings_t tone = tone_settings_for_snapshot(session);
    return QString::fromUtf8(QJsonDocument(tone_to_json(tone)).toJson(QJsonDocument::Compact));
}

void restore_tone_preference(of_session_t* session, const QString& value) {
    if (session == nullptr || value.trimmed().isEmpty()) return;
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(value.toUtf8(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) return;
    of_tone_settings_t tone = identity_tones();
    if (!tone_from_json(doc.object(), &tone)) return;
    of_session_set_tone_settings(session, &tone);
}

of_tone_settings_t tone_settings_for_snapshot(const of_session_t* session) {
    of_tone_settings_t out = identity_tones();
    if (session != nullptr) {
        of_session_get_tone_settings(session, &out);
    }
    return out;
}

bool seed_tone_project_smoke_or_exit(of_session_t* session) {
    if (session == nullptr) {
        smoke_fail(QString("session unavailable"));
        return false;
    }
    of_tone_settings_t tone = identity_tones();
    tone.exposure = 0.75f;
    tone.contrast = -0.25f;
    tone.highlights = 0.25f;
    tone.shadows = -0.25f;
    tone.saturation = 0.5f;
    tone.temperature = -0.5f;
    tone.sharpen = 100.0f;
    if (of_session_set_tone_settings(session, &tone) != OF_STATUS_OK) {
        smoke_fail(QString("seed tone settings failed: ") + last_error_text());
        return false;
    }
    of_tone_settings_t actual{};
    if (of_session_get_tone_settings(session, &actual) != OF_STATUS_OK
            || !same_tone_settings(actual, tone)) {
        smoke_fail(QString("seeded tone settings did not roundtrip"));
        return false;
    }
    return true;
}

bool run_tone_project_smoke_or_exit(
        of_session_t* session,
        const std::function<bool()>& save_project,
        const std::function<bool()>& open_project) {
    if (!seed_tone_project_smoke_or_exit(session)) return false;
    if (!save_project()) {
        QCoreApplication::exit(2);
        return false;
    }
    if (!open_project()) {
        QCoreApplication::exit(2);
        return false;
    }
    return verify_tone_project_smoke_or_exit(session);
}

bool verify_tone_project_smoke_or_exit(of_session_t* session) {
    if (session == nullptr) {
        smoke_fail(QString("session unavailable"));
        return false;
    }
    of_tone_settings_t expected = identity_tones();
    expected.exposure = 0.75f;
    expected.contrast = -0.25f;
    expected.highlights = 0.25f;
    expected.shadows = -0.25f;
    expected.saturation = 0.5f;
    expected.temperature = -0.5f;
    expected.sharpen = 100.0f;
    of_tone_settings_t actual{};
    if (of_session_get_tone_settings(session, &actual) != OF_STATUS_OK
            || !close_tone_settings(actual, expected)) {
        smoke_fail(QString("project tone settings were not restored"));
        return false;
    }
    const of_tone_settings_t defaults = identity_tones();
    if (of_session_set_tone_settings(session, &defaults) != OF_STATUS_OK
            || of_session_get_tone_settings(session, &actual) != OF_STATUS_OK
            || !same_tone_settings(actual, defaults)) {
        smoke_fail(QString("tone reset after project verify failed"));
        return false;
    }
    return true;
}

namespace {

bool render_preview_bgra(
    of_session_t* session,
    int width,
    int height,
    std::vector<uint8_t>* out,
    QString* error) {
    if (width <= 0 || height <= 0) {
        set_error(error, QString("invalid output dimensions"));
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixels > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 4u)) {
        set_error(error, QString("output dimensions too large"));
        return false;
    }
    try {
        out->assign(static_cast<size_t>(pixels * 4u), 0u);
    } catch (const std::bad_alloc&) {
        set_error(error, QString("out of memory for tone preview"));
        return false;
    }
    of_viewport_spec_t vp{};
    vp.struct_size = static_cast<uint32_t>(sizeof(of_viewport_spec_t));
    vp.interp = OF_INTERP_NEAREST;
    vp.src_x = 0.0;
    vp.src_y = 0.0;
    vp.zoom = 1.0;
    if (of_session_render_output_viewport_bgra(
            session, out->data(), width, height, static_cast<int64_t>(width) * 4, &vp, 0) != OF_STATUS_OK) {
        set_error(error, QString("tone preview failed: ") + last_error_text());
        return false;
    }
    return true;
}

bool read_file_bytes(const QString& path, QByteArray* out) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return false;
    *out = file.readAll();
    return !out->isEmpty();
}

bool ensure_completed_output(of_session_t* session, QString* error) {
    of_session_render_state_t state{};
    if (of_session_get_render_state(session, &state) != OF_STATUS_OK) {
        set_error(error, QString("could not read render state: ") + last_error_text());
        return false;
    }
    if (state.state == OF_SESSION_STATE_COMPLETED) return true;
    if (state.state != OF_SESSION_STATE_RUNNING) {
        if (of_session_start_render(session, nullptr) != OF_STATUS_OK) {
            set_error(error, QString("tone smoke render start failed: ") + last_error_text());
            return false;
        }
    }
    if (of_session_wait_render(session, -1, &state) != OF_STATUS_OK
            || state.state != OF_SESSION_STATE_COMPLETED) {
        set_error(error, QString("tone smoke render failed: %1")
            .arg(QString::fromUtf8(state.last_error)));
        return false;
    }
    return true;
}

bool png_matches_preview(
    const QString& pngPath,
    const std::vector<uint8_t>& preview,
    int width,
    int height,
    bool sixteenBit,
    QString* error) {
    QImageReader reader(pngPath);
    if (!reader.canRead() || reader.size() != QSize(width, height)) {
        set_error(error, QString("tone PNG dimensions unavailable"));
        return false;
    }
    const QImage image = reader.read().convertToFormat(QImage::Format_RGB888);
    if (image.isNull() || image.width() != width || image.height() != height) {
        set_error(error, QString("tone PNG decode failed"));
        return false;
    }
    const int tolerance = sixteenBit ? 1 : 0;
    for (int y = 0; y < height; ++y) {
        const uint8_t* previewRow = preview.data()
            + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
        const uchar* pngRow = image.constScanLine(y);
        for (int x = 0; x < width; ++x) {
            if (previewRow[3] != 255u) {
                set_error(error, QString("tone preview alpha is not opaque"));
                return false;
            }
            for (int channel = 0; channel < 3; ++channel) {
                const int previewChannel = previewRow[2 - channel];
                const int exported = pngRow[x * 3 + channel];
                if (std::abs(previewChannel - exported) > tolerance) {
                    set_error(error, QString("tone PNG pixels do not match preview"));
                    return false;
                }
            }
            previewRow += 4;
        }
    }
    return true;
}

}  // namespace

bool run_tone_smoke_or_exit(of_session_t* session, const QString& pngPath) {
    auto fail = [](const QString& message) {
        smoke_fail(message);
        return false;
    };
    if (session == nullptr) return fail(QString("session unavailable"));
    struct Cleanup {
        QStringList paths;
        ~Cleanup() {
            for (const QString& path : paths) {
                if (!path.isEmpty()) QFile::remove(path);
            }
        }
    } cleanup;
    const QString tonedPng = pngPath;
    const QString originalPng = pngPath + QString(".orig");
    const QString resetPng = pngPath + QString(".reset");
    const QString tonedTiff = pngPath + QString(".tif");
    const QString originalTiff = pngPath + QString(".orig.tif");
    const QString resetTiff = pngPath + QString(".reset.tif");
    cleanup.paths << tonedPng << originalPng << resetPng << tonedTiff << originalTiff << resetTiff;

    QString error;
    if (!ensure_completed_output(session, &error)) return fail(error);
    of_tiff_info_t frame{};
    if (of_session_frame_info(session, 0, &frame) != OF_STATUS_OK
            || frame.width == 0u || frame.height == 0u
            || frame.width > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())
            || frame.height > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        set_error(&error, QString("tone smoke output dimensions unavailable"));
        return fail(error);
    }
    const int width = static_cast<int>(frame.width);
    const int height = static_cast<int>(frame.height);
    const bool sixteenBit = frame.bits_per_sample == 16u;

    of_tone_settings_t identity = identity_tones();
    if (of_session_set_tone_settings(session, &identity) != OF_STATUS_OK) {
        return fail(QString("tone identity setup failed: ") + last_error_text());
    }
    of_tone_settings_t actual{};
    if (of_session_get_tone_settings(session, &actual) != OF_STATUS_OK
            || !same_tone_settings(actual, identity)) {
        return fail(QString("tone settings did not default to identity"));
    }

    std::vector<uint8_t> originalPreview;
    if (!render_preview_bgra(session, width, height, &originalPreview, &error)) return fail(error);
    if (of_session_export_output_png(session, originalPng.toUtf8().constData()) != OF_STATUS_OK
            || of_session_export_output_tiff(session, originalTiff.toUtf8().constData()) != OF_STATUS_OK) {
        return fail(QString("original output export failed: ") + last_error_text());
    }
    QByteArray originalPngBytes;
    QByteArray originalTiffBytes;
    if (!read_file_bytes(originalPng, &originalPngBytes)
            || !read_file_bytes(originalTiff, &originalTiffBytes)) {
        return fail(QString("original output export was empty"));
    }

    of_tone_settings_t tone = identity_tones();
    tone.exposure = 0.75f;
    tone.contrast = -0.5f;
    tone.highlights = 0.35f;
    tone.shadows = -0.35f;
    tone.saturation = 0.6f;
    tone.temperature = -0.4f;
    tone.sharpen = 120.0f;
    if (of_session_set_tone_settings(session, &tone) != OF_STATUS_OK) {
        return fail(QString("tone preview apply failed: ") + last_error_text());
    }
    if (of_session_get_tone_settings(session, &actual) != OF_STATUS_OK
            || !same_tone_settings(actual, tone)) {
        return fail(QString("tone settings get mismatch"));
    }
    std::vector<uint8_t> tonedPreview;
    if (!render_preview_bgra(session, width, height, &tonedPreview, &error)) return fail(error);
    if (tonedPreview == originalPreview) {
        return fail(QString("tone settings did not change the displayed preview"));
    }
    if (of_session_export_output_png(session, tonedPng.toUtf8().constData()) != OF_STATUS_OK
            || of_session_export_output_tiff(session, tonedTiff.toUtf8().constData()) != OF_STATUS_OK) {
        return fail(QString("toned output export failed: ") + last_error_text());
    }
    QByteArray tonedPngBytes;
    QByteArray tonedTiffBytes;
    if (!read_file_bytes(tonedPng, &tonedPngBytes) || !read_file_bytes(tonedTiff, &tonedTiffBytes)) {
        return fail(QString("toned output export was empty"));
    }
    if (tonedPngBytes == originalPngBytes || tonedTiffBytes == originalTiffBytes) {
        return fail(QString("toned export did not change PNG/TIFF output"));
    }
    if (!png_matches_preview(tonedPng, tonedPreview, width, height, sixteenBit, &error)) {
        return fail(error);
    }

    if (of_session_set_tone_settings(session, &identity) != OF_STATUS_OK
            || of_session_get_tone_settings(session, &actual) != OF_STATUS_OK
            || !same_tone_settings(actual, identity)) {
        return fail(QString("tone reset failed"));
    }
    std::vector<uint8_t> resetPreview;
    if (!render_preview_bgra(session, width, height, &resetPreview, &error)) return fail(error);
    if (resetPreview != originalPreview) {
        return fail(QString("tone reset did not restore the exact original preview"));
    }
    if (of_session_export_output_png(session, resetPng.toUtf8().constData()) != OF_STATUS_OK
            || of_session_export_output_tiff(session, resetTiff.toUtf8().constData()) != OF_STATUS_OK) {
        return fail(QString("reset output export failed: ") + last_error_text());
    }
    QByteArray resetPngBytes;
    QByteArray resetTiffBytes;
    if (!read_file_bytes(resetPng, &resetPngBytes) || !read_file_bytes(resetTiff, &resetTiffBytes)
            || resetPngBytes != originalPngBytes || resetTiffBytes != originalTiffBytes) {
        return fail(QString("tone reset export did not restore exact original bytes"));
    }
    return true;
}

void install_tone_controls(of_session_t* session, QWidget* parent, QMenu* menu) {
    if (parent == nullptr || menu == nullptr) return;
    auto* controller = new ToneController(session, parent);
    controller->addToMenu(menu);
}

void refresh_tone_controls(QWidget* parent) {
    if (parent == nullptr) return;
    if (auto* controller = parent->findChild<ToneController*>()) {
        controller->refresh();
    }
}

}  // namespace openfocus::native_gui
