#include "native_gui_depth.hpp"

#include "native_gui_i18n.hpp"

#include <QAction>
#include <QByteArray>
#include <QCheckBox>
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QImageReader>
#include <QLabel>
#include <QMenu>
#include <QMessageBox>
#include <QPixmap>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

namespace openfocus::native_gui {

namespace {

QString last_error_text() {
    const char* message = of_last_error_message();
    return message == nullptr ? QString() : QString::fromUtf8(message);
}

void show_unavailable(QLabel* preview, QLabel* info, QPushButton* exportButton,
                      const QString& message) {
    if (preview != nullptr) {
        preview->setPixmap(QPixmap());
        set_localized_text(preview, message);
    }
    if (info != nullptr) {
        set_localized_text(info, message);
    }
    if (exportButton != nullptr) {
        exportButton->setEnabled(false);
    }
}

}  // namespace

DepthMapDialog::DepthMapDialog(
    of_session_t* session,
    QWidget* parent,
    std::function<void(bool)> onCaptureChanged)
    : QDialog(parent),
      m_session(session),
      m_onCaptureChanged(std::move(onCaptureChanged)) {
    setWindowTitle(QString("Depth Map"));
    setMinimumSize(560, 440);

    QVBoxLayout* layout = new QVBoxLayout(this);
    m_preview = new QLabel(this);
    m_preview->setAlignment(Qt::AlignCenter);
    m_preview->setMinimumSize(480, 320);
    m_preview->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
    m_preview->setStyleSheet(QString("background:#111317; border:1px solid #2a2f38; color:#8b93a5;"));
    m_preview->setToolTip(QString("Turbo-colorized OpenFocus B depth map."));
    layout->addWidget(m_preview, 1);

    m_info = new QLabel(this);
    m_info->setTextFormat(Qt::PlainText);
    layout->addWidget(m_info);

    m_capture = new QCheckBox(QString("Capture depth map on render (OpenFocus B)"), this);
    m_capture->setToolTip(QString(
        "Retain OpenFocus B depth codes for the depth preview and PNG export. Off by default."));
    connect(m_capture, &QCheckBox::toggled, this, [this](bool on) {
        if (!m_syncing) {
            setCapture(on);
        }
    });
    layout->addWidget(m_capture);

    QHBoxLayout* buttons = new QHBoxLayout();
    buttons->addStretch(1);
    m_export = new QPushButton(QString("Export PNG..."), this);
    m_export->setObjectName(QString("primary"));
    m_export->setToolTip(QString("Export the turbo-colorized depth map as an 8-bit PNG."));
    connect(m_export, &QPushButton::clicked, this, [this]() { exportPng(); });
    buttons->addWidget(m_export);
    QPushButton* closeButton = new QPushButton(QString("Close"), this);
    connect(closeButton, &QPushButton::clicked, this, &QDialog::close);
    buttons->addWidget(closeButton);
    layout->addLayout(buttons);

    refresh();
}

void DepthMapDialog::setCapture(bool enabled) {
    if (m_session != nullptr) {
        of_session_set_depth_capture(m_session, enabled ? 1 : 0);
    }
    if (m_onCaptureChanged) {
        m_onCaptureChanged(enabled);
    } else {
        refresh();
    }
}

void DepthMapDialog::refresh() {
    if (m_session == nullptr || m_capture == nullptr || m_preview == nullptr
            || m_info == nullptr || m_export == nullptr) {
        return;
    }

    int capture = 0;
    if (of_session_get_depth_capture(m_session, &capture) == OF_STATUS_OK) {
        m_syncing = true;
        m_capture->setChecked(capture != 0);
        m_syncing = false;
    }

    of_depth_info_t info{};
    const bool infoOk = of_session_get_depth_info(m_session, &info) == OF_STATUS_OK;
    if (!infoOk || info.available == 0 || info.width <= 0 || info.height <= 0) {
        show_unavailable(m_preview, m_info, m_export,
            QString("Depth map unavailable — enable capture and render with OpenFocus B."));
        return;
    }

    const quint64 pixels = static_cast<quint64>(info.width) * static_cast<quint64>(info.height);
    if (pixels == 0
            || pixels > static_cast<quint64>(std::numeric_limits<qsizetype>::max() / 4)) {
        show_unavailable(m_preview, m_info, m_export, QString("Depth map dimensions are too large."));
        return;
    }
    QByteArray bgra(static_cast<qsizetype>(pixels * 4), '\0');
    const int64_t stride = static_cast<int64_t>(info.width) * 4;
    if (of_session_render_depth_bgra(
            m_session,
            reinterpret_cast<uint8_t*>(bgra.data()),
            stride,
            0) != OF_STATUS_OK) {
        show_unavailable(m_preview, m_info, m_export,
            QString("Depth map preview failed: ") + last_error_text());
        return;
    }

    const double previewScale = std::min({1.0, 480.0 / info.width, 320.0 / info.height});
    const int previewWidth = std::max(1, static_cast<int>(std::lround(info.width * previewScale)));
    const int previewHeight = std::max(1, static_cast<int>(std::lround(info.height * previewScale)));
    QImage preview(previewWidth, previewHeight, QImage::Format_RGBA8888);
    if (preview.isNull()) {
        show_unavailable(m_preview, m_info, m_export, QString("Could not allocate depth preview."));
        return;
    }
    for (int y = 0; y < previewHeight; ++y) {
        const int sourceY = static_cast<int>((static_cast<int64_t>(y) * info.height) / previewHeight);
        const uchar* srcRow = reinterpret_cast<const uchar*>(bgra.constData())
            + static_cast<qsizetype>(sourceY) * info.width * 4;
        uchar* dst = preview.scanLine(y);
        for (int x = 0; x < previewWidth; ++x) {
            const int sourceX = static_cast<int>((static_cast<int64_t>(x) * info.width) / previewWidth);
            const uchar* src = srcRow + static_cast<qsizetype>(sourceX) * 4;
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = src[3];
            dst += 4;
        }
    }
    m_preview->setPixmap(QPixmap::fromImage(preview));
    set_localized_text(m_info, QString("Depth map %1×%2 · %3 frames · Turbo colorization")
        .arg(info.width).arg(info.height).arg(info.frame_count));
    m_export->setEnabled(true);
}

void DepthMapDialog::exportPng() {
    if (m_session == nullptr) {
        return;
    }
    of_depth_info_t info{};
    if (of_session_get_depth_info(m_session, &info) != OF_STATUS_OK || info.available == 0) {
        return;
    }
    QString path = QFileDialog::getSaveFileName(
        this,
        translate_text(QString("Export Depth Map PNG")),
        QDir(QDir::homePath()).filePath(QString("depth.png")),
        QString("PNG Image (*.png)"));
    if (path.isEmpty()) {
        return;
    }
    if (!path.endsWith(QString(".png"), Qt::CaseInsensitive)) {
        path += QString(".png");
    }
    const QByteArray utf8 = path.toUtf8();
    if (of_session_export_depth_png(m_session, utf8.constData()) != OF_STATUS_OK) {
        QMessageBox::warning(this, translate_text(QString("Depth Map Export")), last_error_text());
        return;
    }
    set_localized_text(m_info, QString("Depth map exported: %1").arg(QFileInfo(path).fileName()));
}

DepthMapController::DepthMapController(of_session_t* session, QWidget* parent)
    : QObject(parent), m_session(session), m_parent(parent) {}

void DepthMapController::addToMenu(QMenu* menu) {
    if (menu == nullptr) {
        return;
    }
    m_captureAction = new QAction(QString("Capture &Depth Map (OpenFocus B)"), this);
    m_captureAction->setCheckable(true);
    m_captureAction->setToolTip(QString(
        "Retain OpenFocus B depth codes on the next render (disabled by default)."));
    int capture = 0;
    if (m_session != nullptr && of_session_get_depth_capture(m_session, &capture) == OF_STATUS_OK) {
        m_captureAction->setChecked(capture != 0);
    }
    connect(m_captureAction, &QAction::toggled, this, [this](bool on) { setCapture(on); });
    menu->addAction(m_captureAction);

    QAction* dialogAction = new QAction(QString("Depth &Map..."), this);
    dialogAction->setToolTip(QString("Preview and export the OpenFocus B depth map."));
    connect(dialogAction, &QAction::triggered, this, [this]() { openDialog(); });
    menu->addAction(dialogAction);
}

void DepthMapController::setCapture(bool enabled) {
    if (m_session != nullptr) {
        of_session_set_depth_capture(m_session, enabled ? 1 : 0);
    }
    if (m_captureAction != nullptr) {
        const QSignalBlocker blocker(m_captureAction);
        m_captureAction->setChecked(enabled);
    }
    if (m_dialog != nullptr && m_dialog->isVisible()) {
        m_dialog->refresh();
    }
}

void DepthMapController::openDialog() {
    if (m_dialog == nullptr) {
        m_dialog = new DepthMapDialog(
            m_session, m_parent, [this](bool on) { setCapture(on); });
        connect(m_dialog, &QObject::destroyed, this, [this]() { m_dialog = nullptr; });
    }
    m_dialog->refresh();
    m_dialog->show();
    m_dialog->raise();
    m_dialog->activateWindow();
}

void DepthMapController::refresh() {
    if (m_captureAction != nullptr && m_session != nullptr) {
        int capture = 0;
        if (of_session_get_depth_capture(m_session, &capture) == OF_STATUS_OK) {
            const QSignalBlocker blocker(m_captureAction);
            m_captureAction->setChecked(capture != 0);
        }
    }
    if (m_dialog != nullptr && m_dialog->isVisible()) {
        m_dialog->refresh();
    }
}

bool run_depth_smoke(of_session_t* session, const QString& pngPath, QString* error) {
    auto fail = [error](const QString& message) {
        if (error != nullptr) {
            *error = message;
        }
        return false;
    };
    if (session == nullptr) {
        return fail(QString("session unavailable"));
    }
    struct Cleanup {
        QString path;
        ~Cleanup() {
            if (!path.isEmpty()) {
                QFile::remove(path);
            }
        }
    } cleanup{pngPath};

    of_fuse_options_t opts{};
    if (of_fuse_options_init_defaults(&opts) != OF_STATUS_OK) {
        return fail(QString("default options init failed"));
    }
    auto renderAndWait = [&](const QString& label) -> bool {
        if (of_session_start_render(session, &opts) != OF_STATUS_OK) {
            return fail(QString("%1 start failed: %2").arg(label, last_error_text()));
        }
        of_session_render_state_t state{};
        if (of_session_wait_render(session, -1, &state) != OF_STATUS_OK
                || state.state != OF_SESSION_STATE_COMPLETED) {
            return fail(QString("%1 render failed: %2")
                .arg(label, QString::fromUtf8(state.last_error)));
        }
        return true;
    };

    int capture = 0;
    if (of_session_get_depth_capture(session, &capture) != OF_STATUS_OK || capture != 0) {
        return fail(QString("depth capture should default off"));
    }
    opts.method = OF_METHOD_B;
    if (!renderAndWait(QString("baseline B"))) {
        return false;
    }
    of_depth_info_t none{};
    if (of_session_get_depth_info(session, &none) != OF_STATUS_OK || none.available != 0) {
        return fail(QString("normal B render retained a depth map"));
    }
    if (of_session_export_depth_png(session, pngPath.toUtf8().constData()) != OF_STATUS_UNSUPPORTED) {
        return fail(QString("normal B depth export should be unsupported"));
    }

    if (of_session_set_depth_capture(session, 1) != OF_STATUS_OK) {
        return fail(QString("enable depth capture failed: ") + last_error_text());
    }
    if (of_session_get_depth_capture(session, &capture) != OF_STATUS_OK || capture != 1) {
        return fail(QString("depth capture flag was not enabled"));
    }
    opts.method = OF_METHOD_B;
    if (!renderAndWait(QString("B depth"))) {
        return false;
    }
    of_depth_info_t info{};
    if (of_session_get_depth_info(session, &info) != OF_STATUS_OK || info.available != 1
            || info.width <= 0 || info.height <= 0 || info.frame_count < 2) {
        return fail(QString("B depth info unavailable"));
    }
    of_tiff_info_t frame{};
    if (of_session_frame_info(session, 0, &frame) != OF_STATUS_OK
            || frame.width != static_cast<uint32_t>(info.width)
            || frame.height != static_cast<uint32_t>(info.height)
            || info.frame_count != of_session_frame_count(session)) {
        return fail(QString("depth dimensions or frame count mismatch"));
    }
    const quint64 pixels = static_cast<quint64>(info.width) * static_cast<quint64>(info.height);
    if (pixels == 0
            || pixels > static_cast<quint64>(std::numeric_limits<qsizetype>::max() / 4)) {
        return fail(QString("depth map dimensions invalid"));
    }
    std::vector<float> normalized(static_cast<size_t>(pixels));
    if (of_session_copy_depth_normalized(
            session, normalized.data(), static_cast<int64_t>(pixels)) != OF_STATUS_OK) {
        return fail(QString("normalized depth copy failed: ") + last_error_text());
    }
    for (const float value : normalized) {
        if (!std::isfinite(value) || value < 0.0f || value > 1.0f) {
            return fail(QString("normalized depth value outside [0, 1]"));
        }
    }

    QByteArray bgra(static_cast<qsizetype>(pixels * 4), '\0');
    if (of_session_render_depth_bgra(
            session,
            reinterpret_cast<uint8_t*>(bgra.data()),
            static_cast<int64_t>(info.width) * 4,
            0) != OF_STATUS_OK) {
        return fail(QString("depth preview render failed: ") + last_error_text());
    }
    const QByteArray pngUtf8 = pngPath.toUtf8();
    if (of_session_export_depth_png(session, pngUtf8.constData()) != OF_STATUS_OK) {
        return fail(QString("depth PNG export failed: ") + last_error_text());
    }
    QImageReader reader(pngPath);
    if (!reader.canRead() || reader.size() != QSize(info.width, info.height)) {
        return fail(QString("depth PNG dimensions unavailable"));
    }
    const QImage exported = reader.read().convertToFormat(QImage::Format_RGB888);
    if (exported.isNull() || exported.width() != info.width || exported.height() != info.height) {
        return fail(QString("depth PNG decode failed"));
    }
    for (int y = 0; y < info.height; ++y) {
        const uchar* previewRow = reinterpret_cast<const uchar*>(bgra.constData())
            + static_cast<qsizetype>(y) * info.width * 4;
        const uchar* pngRow = exported.constScanLine(y);
        for (int x = 0; x < info.width; ++x) {
            if (previewRow[3] != 255u
                    || pngRow[0] != previewRow[2]
                    || pngRow[1] != previewRow[1]
                    || pngRow[2] != previewRow[0]) {
                return fail(QString("depth PNG pixels do not match BGRA preview"));
            }
            previewRow += 4;
            pngRow += 3;
        }
    }

    opts.method = OF_METHOD_A;
    if (!renderAndWait(QString("A with capture"))) {
        return false;
    }
    of_depth_info_t unavailable{};
    if (of_session_get_depth_info(session, &unavailable) != OF_STATUS_OK
            || unavailable.available != 0) {
        return fail(QString("method A unexpectedly retained depth"));
    }
    if (of_session_export_depth_png(session, pngUtf8.constData()) != OF_STATUS_UNSUPPORTED
            || of_session_copy_depth_normalized(
                session, normalized.data(), static_cast<int64_t>(pixels)) != OF_STATUS_UNSUPPORTED
            || of_session_render_depth_bgra(
                session, reinterpret_cast<uint8_t*>(bgra.data()),
                static_cast<int64_t>(info.width) * 4, 0) != OF_STATUS_UNSUPPORTED) {
        return fail(QString("method A depth access should report unsupported"));
    }

    if (of_session_set_depth_capture(session, 0) != OF_STATUS_OK
            || of_session_get_depth_capture(session, &capture) != OF_STATUS_OK || capture != 0) {
        return fail(QString("disable depth capture failed"));
    }
    opts.method = OF_METHOD_B;
    if (!renderAndWait(QString("normal B after disable"))) {
        return false;
    }
    of_depth_info_t after{};
    if (of_session_get_depth_info(session, &after) != OF_STATUS_OK || after.available != 0) {
        return fail(QString("disabled capture retained a depth map"));
    }
    if (of_session_export_depth_png(session, pngUtf8.constData()) != OF_STATUS_UNSUPPORTED) {
        return fail(QString("disabled capture depth export should be unsupported"));
    }
    return true;
}

bool run_depth_smoke_or_exit(of_session_t* session, const QString& pngPath) {
    QString error;
    if (run_depth_smoke(session, pngPath, &error)) {
        return true;
    }
    std::fprintf(stderr, "smoke: depth map failed%s%s\n",
                 error.isEmpty() ? "" : ": ", qPrintable(error));
    QCoreApplication::exit(2);
    return false;
}

void install_depth_map_controls(of_session_t* session, QWidget* parent, QMenu* menu) {
    if (parent == nullptr || menu == nullptr) {
        return;
    }
    auto* controller = new DepthMapController(session, parent);
    controller->addToMenu(menu);
}

void refresh_depth_map(QWidget* parent) {
    if (parent == nullptr) {
        return;
    }
    if (auto* controller = parent->findChild<DepthMapController*>()) {
        controller->refresh();
    }
}

}  // namespace openfocus::native_gui
