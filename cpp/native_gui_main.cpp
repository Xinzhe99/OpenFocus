/*
 * OpenFocus native Qt6 C++ desktop frontend.
 *
 * Additive first stage of the progressive PyQt/Python-UI retirement: a
 * self-contained Qt6 Widgets application over the zero-Python openfocus_core
 * C ABI.  It opens TIFF stacks, runs background alignment/exposure/fusion on
 * the stateful NativeSession, renders the fused output and wipe comparisons
 * through the session DisplayPyramid cache, exports TIFF/PNG plus Qt-encoded
 * JPEG/BMP/WebP, and reads/writes Python-compatible .ofproj v4 subsets.  The
 * existing PyQt desktop remains unchanged until the native frontend reaches
 * feature parity.
 */

#include <QApplication>
#include <QMainWindow>
#include <QWidget>
#include <QImage>
#include <QImageReader>
#include <QImageWriter>
#include <QColor>
#include <QPalette>
#include <QRect>
#include <QRectF>
#include <QSize>
#include <QPixmap>
#include <QScreen>
#include <QGuiApplication>
#include <QCoreApplication>
#include <QDebug>
#include <QTimer>
#include <QFileDialog>
#include <QMessageBox>
#include <QListWidget>
#include <QListWidgetItem>
#include <QComboBox>
#include <QSpinBox>
#include <QDoubleSpinBox>
#include <QCheckBox>
#include <QSlider>
#include <QPushButton>
#include <QLabel>
#include <QProgressBar>
#include <QStatusBar>
#include <QMenu>
#include <QMenuBar>
#include <QAction>
#include <QShortcut>
#include <QKeySequence>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QVBoxLayout>
#include <QDir>
#include <QFileInfo>
#include <QFile>
#include <QString>
#include <QStringList>
#include <QByteArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QSaveFile>
#include <QSettings>
#include <QCloseEvent>
#include <QElapsedTimer>
#include <QThread>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "native_gui_batch.hpp"
#include "native_gui_canvas.hpp"
#include "native_gui_control.hpp"
#include "native_gui_control_commands.hpp"
#include "native_gui_outputs.hpp"
#include "native_gui_depth.hpp"
#include "native_gui_instance.hpp"
#include "native_gui_shell_server.hpp"
#include "native_gui_profiles.hpp"
#include "native_gui_project_guard.hpp"
#include "native_gui_psd.hpp"
#include "native_gui_rasters.hpp"
#include "native_gui_support.hpp"
#include "native_gui_tone.hpp"
#include "native_gui_watch.hpp"
#include "openfocus_c_api.h"

using namespace openfocus::native_gui;

namespace {

struct SessionDeleter {
    void operator()(of_session_t* session) const noexcept { of_session_destroy(session); }
};
using SessionPtr = std::unique_ptr<of_session_t, SessionDeleter>;

}  // namespace

class MainWindow final : public QMainWindow {
public:
    explicit MainWindow(const QString& settingsFile = QString())
        : QMainWindow(nullptr), m_session(of_session_create()) {
        m_settingsFile = settingsFile;
        setWindowTitle(QString("OpenFocus Native — ") + QString::fromUtf8(of_engine_version())
                        + QString(" · C ABI ") + QString::fromUtf8(of_c_api_version())
                        + QString(" · ") + QString::fromUtf8(of_simd_isa_name()));
        setupUi();
        loadSettings();
        m_timer = new QTimer(this);
        m_timer->setInterval(50);
        connect(m_timer, &QTimer::timeout, this, [this]() { pollState(); });
        m_timer->start();
    }

    ~MainWindow() override {
        if (m_watchController) m_watchController->shutdown();
        if (m_batchRunner) {
            m_batchRunner->requestCancel();
            m_batchRunner->wait();
            delete m_batchRunner;
            m_batchRunner = nullptr;
        }
    }

    bool openPaths(const QStringList& paths, const QList<int>& requestedExcluded = QList<int>(), bool recordRecent = true, const QList<int>& explicitPages = QList<int>()) {
        if (paths.isEmpty()) {
            if (m_session) of_session_set_stack_paths(m_session.get(), nullptr, 0);
            m_stackPaths.clear(); m_stackPages.clear(); m_excludedFrames.clear(); m_frameCount = 0; m_stackList->clear(); m_canvas->setFrameCount(0); m_canvas->setOutputReady(false); m_outputReady = false; if (m_outputs) m_outputs->clear(); clearCrop(); m_startButton->setEnabled(false); m_cancelButton->setEnabled(false); m_exportButton->setEnabled(false); m_projectPath.clear(); m_projectDirty = false; m_loadError.clear(); m_loadFinished = true; set_annotation_macro_context(this, AnnotationMacroContext{}); set_localized_text(m_statusLabel, QString("Ready — open a TIFF stack")); updateWipeLabels(); updateBatchUi(); return true;
        }
        if (!m_session) return false;
        QStringList originalPaths;
        QString resolveError;
        if (!resolve_stack_frames(paths, &originalPaths, &resolveError)) { error(QString("Open Stack"), resolveError); return false; }
        QList<int> pages;
        if (explicitPages.size() == originalPaths.size()) {
            pages = explicitPages;
        } else {
            QStringList expandedPaths;
            QString expandError;
            if (!expand_stack_pages(originalPaths, &expandedPaths, &pages, &expandError)) { error(QString("Open Stack"), expandError); return false; }
            originalPaths = expandedPaths;
        }
        QList<int> excluded;
        QString excludeError;
        if (!normalize_excluded_frames(requestedExcluded, static_cast<int>(originalPaths.size()), &excluded, &excludeError)) { error(QString("Open Stack"), excludeError); return false; }
        QStringList includedPaths;
        if (!included_paths_for_exclusions(originalPaths, excluded, &includedPaths, &excludeError)) { error(QString("Open Stack"), excludeError); return false; }
        QList<int> includedPages;
        for (qsizetype i = 0; i < originalPaths.size(); ++i) {
            if (!is_excluded_frame(excluded, static_cast<int>(i))) includedPages.append(pages.value(i, 0));
        }
        QString loadError;
        if (!load_session_stack_from_paths(m_session.get(), includedPaths, &loadError, includedPages)) { error(QString("Open Stack"), loadError); return false; }
        m_stackPaths = originalPaths;
        m_stackPages = pages;
        m_excludedFrames = excluded;
        set_annotation_macro_context(this, annotation_macro_context_for_stack(m_stackPaths, m_excludedFrames, m_method ? m_method->currentIndex() : 1));
        const int count = of_session_frame_count(m_session.get());
        m_frameCount = count;
        if (count > 0) {
            const QFileInfo first(paths.first());
            m_lastOpenDir = first.isDir() ? QDir(paths.first()).absolutePath() : first.absolutePath();
            if (recordRecent) recordRecentStack(paths);
        }
        m_stackList->clear();
        int sessionIndex = 0;
        for (qsizetype originalIndex = 0; originalIndex < m_stackPaths.size(); ++originalIndex) {
            const QString path = m_stackPaths.at(originalIndex);
            const QFileInfo file(path);
            const int page = m_stackPages.value(originalIndex, 0);
            const QString displayName = page > 0
                ? QString("%1 [page %2]").arg(file.fileName()).arg(page + 1)
                : file.fileName();
            if (is_excluded_frame(excluded, static_cast<int>(originalIndex))) {
                auto* item = new QListWidgetItem(displayName + QString(" — ") + translate_text(QString("Excluded")), m_stackList);
                item->setFlags(item->flags() & ~(Qt::ItemIsEnabled | Qt::ItemIsSelectable));
                continue;
            }
            if (sessionIndex >= count) break;
            of_tiff_info_t info{};
            if (of_session_frame_info(m_session.get(), sessionIndex, &info) != OF_STATUS_OK) { ++sessionIndex; continue; }
            const QString label = QString("%1 — %2×%3 · %4-bit").arg(displayName).arg(info.width).arg(info.height).arg(info.bits_per_sample);
            m_stackList->addItem(new QListWidgetItem(label, m_stackList));
            if (sessionIndex == 0) m_canvas->setOutputDimensions(info.width, info.height);
            ++sessionIndex;
        }
        m_canvas->setFrameCount(count);
        m_canvas->setOutputReady(false);
        m_cropActive = false;
        m_cropX = m_cropY = m_cropW = m_cropH = 0;
        m_canvas->setCropRect(QRect());
        m_canvas->setCropSelecting(false);
        if (m_cropAction) {
            m_cropAction->setChecked(false);
            m_cropAction->setEnabled(count > 0);
        }
        if (m_clearCropAction) m_clearCropAction->setEnabled(false);
        if (count > 0 && m_canvas->isVisible()) m_canvas->fitToWindow();
        m_canvas->setWipeEnabled(m_wipeBox->isChecked());
        m_canvas->setWipeFrame(0);
        m_wipeFrameSlider->setRange(0, std::max(0, count - 1));
        m_wipeFrameSlider->setValue(0);
        m_wipeFrame = 0;
        m_wipeFrameSlider->setEnabled(true);
        m_wipeSplitSlider->setEnabled(true);
        m_wipeOrientation->setEnabled(true);
        m_wipeBox->setEnabled(count > 0);
        m_stackList->setEnabled(count > 0);
        m_outputReady = false;
        if (m_outputs) m_outputs->clear();
        m_reportedState = -1;
        m_progress->setRange(0, 0);
        m_progress->setValue(0);
        m_startButton->setEnabled(count >= 2);
        m_cancelButton->setEnabled(false);
        m_exportButton->setEnabled(false);
        set_localized_text(m_statusLabel, count > 0
            ? (excluded.isEmpty() ? QString("Stack: %1 frames — ready to render").arg(count)
                                  : QString("Stack: %1 frames (%2 excluded) — ready to render").arg(count).arg(excluded.size()))
            : QString("Ready — open a TIFF stack"));
        setWindowTitle(QString("OpenFocus Native — %1 frames · ").arg(count)
                        + QString::fromUtf8(of_engine_version()));
        set_exclude_stack(this, m_stackPaths, excluded);
        if (count > 0) m_stackList->setCurrentRow(first_included_original_index(m_stackPaths, excluded));
        updateWipeLabels();
        updateBatchUi(); sync_session_output_calibration(this, m_session.get(), m_stackPaths.isEmpty() ? QString() : m_stackPaths.first());
        return true;
    }

    bool applyStackExclusions(const QList<int>& excluded) { return openPaths(m_stackPaths, excluded, false, m_stackPages); }

    ControlSnapshot controlSnapshot() {
        if (m_session && !m_batchActive) { of_session_render_state_t st{}; if (of_session_get_render_state(m_session.get(), &st) == OF_STATUS_OK && st.state == OF_SESSION_STATE_COMPLETED && m_reportedState != st.state) pollState(); }
        ControlSnapshot s;
        s.session = m_session.get(); s.stackPaths = m_stackPaths; s.excludedFrames = m_excludedFrames;
        s.frameCount = m_frameCount; s.renderId = m_renderId; s.outputReady = m_outputReady; s.batchActive = m_batchActive;
        s.outputWidth = m_canvas ? m_canvas->outputWidth() : 0; s.outputHeight = m_canvas ? m_canvas->outputHeight() : 0;
        s.methodIndex = m_method ? m_method->currentIndex() : 1; s.alignIndex = m_align ? m_align->currentIndex() : 0;
        s.radius = m_radius ? m_radius->value() : 8; s.feather = m_feather ? m_feather->value() : 3; s.smoothing = m_smoothing ? m_smoothing->value() : 4.0;
        s.exposureMatch = m_exposure && m_exposure->currentIndex() != 0; s.exposureRgb = m_exposure && m_exposure->currentIndex() == 2; s.threadCount = m_threads ? m_threads->value() : 0; s.previewDefault = m_previewDefault;
        s.baseCorrect = m_renderSettings && m_renderSettings->baseFrameCorrect && m_renderSettings->baseFrameCorrect->isChecked(); s.reverseOrder = m_renderSettings && m_renderSettings->reverseOrder && m_renderSettings->reverseOrder->isChecked();
        s.sharpenOutput = m_renderSettings && m_renderSettings->sharpenOutput && m_renderSettings->sharpenOutput->isChecked(); s.sharpenStrength = m_renderSettings && m_renderSettings->sharpenStrength ? m_renderSettings->sharpenStrength->value() : 100;
        s.projectPath = m_projectPath; s.projectDirty = m_projectDirty; s.loadId = m_loadId; s.loadBaseline = m_loadBaseline; s.loadFinished = m_loadFinished; s.loadError = m_loadError;
        of_session_render_state_t rs{}; if (m_session && of_session_get_render_state(m_session.get(), &rs) == OF_STATUS_OK) s.renderBusy = rs.state == OF_SESSION_STATE_RUNNING;
        if (m_outputs) m_outputs->fillControlSnapshot(&s);
        return s;
    }

    ControlHost controlHost() {
        ControlHost h;
        h.stackLoad = [this](const QStringList& paths) { const QStringList oldPaths = m_stackPaths; const QList<int> oldExcluded = m_excludedFrames; const int oldCount = static_cast<int>(m_stackPaths.size()), oldFrameCount = m_frameCount; ++m_loadId; m_loadBaseline = oldCount; const bool prev = m_silent; m_silent = true; m_lastControlError.clear(); const bool ok = openPaths(paths); m_silent = prev; m_loadFinished = true; m_loadError = ok ? QString() : (m_lastControlError.isEmpty() ? QStringLiteral("Could not load stack") : m_lastControlError); if (ok) { m_projectPath.clear(); m_projectDirty = false; } else { m_stackPaths = oldPaths; m_excludedFrames = oldExcluded; m_frameCount = oldFrameCount; } };
        h.stackClear = [this]() { openPaths(QStringList()); ++m_loadId; m_loadBaseline = 0; m_loadFinished = true; m_loadError.clear(); };
        h.stackInclude = [this](const QList<int>& excluded, ControlErrorInfo* e) { const bool prev = m_silent; m_silent = true; m_lastControlError.clear(); const bool ok = applyStackExclusions(excluded); m_silent = prev; if (!ok) { e->message = m_lastControlError.isEmpty() ? QStringLiteral("Could not update included frames") : m_lastControlError; return false; } m_projectDirty = true; return true; };
        h.methodSet = [this](const QString& id, const QJsonObject& p, ControlErrorInfo* e) { QString err; const bool ok = control_apply_method(m_method, m_radius, m_feather, m_smoothing, id, p, &err); if (!ok) e->message = err; else m_projectDirty = true; return ok; };
        h.alignSet = [this](const QString& id, const QJsonObject& p, ControlErrorInfo* e) { QString err; const bool ok = control_apply_align(m_align, id, p, &err); if (!ok) e->message = err; else m_projectDirty = true; return ok; };
        h.optionSet = [this](const QString& n, const QJsonValue& v, QJsonValue* out, ControlErrorInfo* e) { QString err; const bool ok = control_apply_option(m_exposure, m_threads, m_renderSettings, &m_previewDefault, n, v, out, &err); if (!ok) e->message = err; else m_projectDirty = true; return ok; };
        h.renderStart = [this](bool preview, ControlErrorInfo* e) { if (preview) { e->code = QStringLiteral("invalid_argument"); e->message = QStringLiteral("Preview renders are not supported by the native GUI."); return false; } if (m_batchActive) { e->code = QStringLiteral("busy"); e->message = QStringLiteral("A batch is running"); return false; } of_session_render_state_t s{}; if (m_session) of_session_get_render_state(m_session.get(), &s); if (s.state == OF_SESSION_STATE_RUNNING) { e->code = QStringLiteral("busy"); e->message = QStringLiteral("A render is already running"); e->hint = QStringLiteral("Wait for render.state to leave 'rendering' or call render.cancel."); return false; } if (!m_session || m_frameCount < 2) { e->message = QStringLiteral("At least two usable frames are required"); e->hint = QStringLiteral("Load a stack or include more frames first."); return false; } if (!startRender()) { e->message = m_lastControlError.isEmpty() ? QStringLiteral("Render did not start") : m_lastControlError; return false; } return true; };
        h.renderCancel = [this](bool* cancelling, ControlErrorInfo*) { of_session_render_state_t s{}; const bool running = m_session && of_session_get_render_state(m_session.get(), &s) == OF_STATUS_OK && s.state == OF_SESSION_STATE_RUNNING; if (running) cancelRender(); if (cancelling) *cancelling = running; return true; };
        h.outputSelect = [this](int index, ControlErrorInfo* e) { if (m_outputs && m_outputs->selectOutputAt(index)) return true; e->code = QStringLiteral("not_found"); e->message = QStringLiteral("No output at index %1").arg(index); return false; }; h.outputDisplay = h.outputSelect;
        h.outputExport = [this](int index, const QString& path, QString* written, ControlErrorInfo* e) { if (!m_outputs) { e->message = QStringLiteral("No output available"); return false; }     QString err; const bool ok = m_outputs->exportAt(index, path, export_format_code(m_format), m_quality ? m_quality->value() : 90, m_cropActive, m_cropX, m_cropY, m_cropW, m_cropH, &err); if (!ok) { e->message = err.isEmpty() ? QStringLiteral("Export failed") : err; return false; } if (written) *written = QFileInfo(path).absoluteFilePath(); return true; }; h.outputDelete = [this](int index, bool force, bool* protectedOut, ControlErrorInfo* e) { QString err; bool prot = false; if (m_outputs && m_outputs->removeOutputAt(index, force, &prot, &err)) return true; if (protectedOut) *protectedOut = prot; e->code = prot ? QStringLiteral("confirm_required") : QStringLiteral("invalid_argument"); e->message = err.isEmpty() ? QStringLiteral("Could not delete output") : err; return false; }; h.batchCancel = [this](bool* cancelling, ControlErrorInfo*) { const bool active = m_batchActive && m_batchRunner && m_batchRunner->isRunning(); if (active) cancelBatch(); if (cancelling) *cancelling = active; return true; };
        h.projectSave = [this](const QString& path, QString* savedPath, ControlErrorInfo* e) { const bool prev = m_silent; m_silent = true; m_lastControlError.clear(); const bool ok = saveProjectTo(path); m_silent = prev; if (!ok) { e->message = m_lastControlError.isEmpty() ? QStringLiteral("Project was not saved") : m_lastControlError; return false; } m_projectPath = path; m_projectDirty = false; if (savedPath) *savedPath = path; return true; };
        h.projectOpen = [this](const QString& path, bool, ControlErrorInfo* e) { const bool prev = m_silent; m_silent = true; m_lastControlError.clear(); const bool ok = loadProjectFrom(path); m_silent = prev; if (!ok) { e->message = m_lastControlError.isEmpty() ? QStringLiteral("Project is invalid") : m_lastControlError; return false; } m_projectPath = path; m_projectDirty = false; ++m_loadId; m_loadBaseline = static_cast<int>(m_stackPaths.size()); m_loadFinished = true; m_loadError.clear(); return true; };
        return h;
    }

    bool applyCropRect(int x, int y, int width, int height) {
        if (!m_canvas) return false;
        const int ow = m_canvas->outputWidth();
        const int oh = m_canvas->outputHeight();
        if (ow <= 0 || oh <= 0 || x < 0 || y < 0 || width <= 0 || height <= 0
                || x + width > ow || y + height > oh) {
            return false;
        }
        const bool full = (x == 0 && y == 0 && width == ow && height == oh);
        m_cropActive = !full;
        if (full) {
            m_cropX = m_cropY = m_cropW = m_cropH = 0;
            m_canvas->setCropRect(QRect());
        } else {
            m_cropX = x;
            m_cropY = y;
            m_cropW = width;
            m_cropH = height;
            m_canvas->setCropRect(QRect(x, y, width, height));
        }
        m_canvas->setCropSelecting(false);
        if (m_cropAction) m_cropAction->setChecked(false);
        if (m_clearCropAction) m_clearCropAction->setEnabled(m_cropActive);
        if (m_statusLabel) {
            set_localized_text(m_statusLabel, m_cropActive
                ? QString("Crop ROI %1×%2 at %3,%4").arg(width).arg(height).arg(x).arg(y)
                : QString("Crop cleared"));
        }
        return true;
    }

    void clearCrop() {
        if (m_canvas) {
            m_canvas->setCropRect(QRect());
            m_canvas->setCropSelecting(false);
        }
        m_cropActive = false;
        m_cropX = m_cropY = m_cropW = m_cropH = 0;
        if (m_cropAction) m_cropAction->setChecked(false);
        if (m_clearCropAction) m_clearCropAction->setEnabled(false);
        if (m_statusLabel) set_localized_text(m_statusLabel, QString("Crop cleared"));
    }

    bool captureFuseOptions(of_fuse_options_t* opts) const {
        if (!opts || of_fuse_options_init_defaults(opts) != OF_STATUS_OK) return false;
        opts->method = static_cast<int32_t>(m_method->currentIndex());
        opts->radius = m_radius->value();
        opts->feather = m_feather->value();
        opts->smoothing = m_smoothing->value();
        opts->num_threads = m_threads->value();
        opts->align_mode = static_cast<int32_t>(m_align->currentIndex()); apply_render_settings_to_options(m_renderSettings, opts);
        const int exposure = m_exposure->currentIndex();
        opts->flags = exposure == 1 ? OF_FUSE_FLAG_MATCH_EXPOSURE
            : exposure == 2 ? OF_FUSE_FLAG_MATCH_EXPOSURE_RGB : OF_FUSE_FLAG_NONE;
        return true;
    }

    bool startRender() {
        if (m_batchActive) return false;
        if (!m_session || m_frameCount < 2) {
            error(QString("Render"), QString("Open at least two TIFF or raster frames."));
            return false;
        }
        of_fuse_options_t opts{};
        if (!captureFuseOptions(&opts)) return false;
        set_annotation_macro_context(this, annotation_macro_context_for_stack(m_stackPaths, m_excludedFrames, opts.method));
        sync_session_output_calibration(this, m_session.get(), m_stackPaths.isEmpty() ? QString() : m_stackPaths.first()); const of_status_t rc = of_session_start_render(m_session.get(), &opts);
        if (rc != OF_STATUS_OK) {
            error(QString("Render"), QString::fromUtf8(of_last_error_message()));
            return false;
        }
        ++m_renderId;
        if (m_outputs) m_outputs->beginRender(opts);
        m_outputReady = false;
        m_canvas->setOutputReady(false);
        m_reportedState = -1;
        m_startButton->setEnabled(false);
        m_cancelButton->setEnabled(true);
        m_exportButton->setEnabled(false);
        m_progress->setRange(0, std::max(1, m_frameCount));
        m_progress->setValue(0);
        set_localized_text(m_statusLabel, "Rendering...");
        m_timer->start();
        return true;
    }

    void cancelRender() {
        if (!m_session) return;
        of_session_cancel_render(m_session.get());
        m_cancelButton->setEnabled(false);
        set_localized_text(m_statusLabel, "Cancelling...");
    }

    void resetParameters() {
        m_method->setCurrentIndex(1);
        m_radius->setValue(8);
        m_feather->setValue(3);
        m_smoothing->setValue(4.0);
        m_align->setCurrentIndex(2);
        m_exposure->setCurrentIndex(0);
        m_threads->setValue(0);
        m_format->setCurrentIndex(0);
        m_quality->setValue(90); reset_render_settings(m_renderSettings);
        clearCrop();
        set_localized_text(m_statusLabel, "Parameters reset to defaults");
    }

    void pollState() {
        if (!m_session || m_batchActive) return;
        of_session_render_state_t state{};
        if (of_session_get_render_state(m_session.get(), &state) != OF_STATUS_OK) return;
        switch (state.state) {
        case OF_SESSION_STATE_IDLE:
            if (m_frameCount == 0) set_localized_text(m_statusLabel, "Ready — open a TIFF stack");
            break;
        case OF_SESSION_STATE_RUNNING: {
            const int total = std::max(1, state.total_frames);
            m_progress->setRange(0, total);
            m_progress->setValue(std::clamp(state.current_frame, 0, total));
            set_localized_text(m_statusLabel, QString("Rendering %1/%2 · %3 · %4 ms")
                .arg(state.current_frame).arg(state.total_frames)
                .arg(QString::fromUtf8(state.stage)).arg(state.elapsed_ms, 0, 'f', 0));
            break;
        }
        case OF_SESSION_STATE_COMPLETED:
            if (m_reportedState == state.state) break;
            m_reportedState = state.state;
            m_progress->setValue(std::max(1, state.total_frames));
            m_outputReady = true;
            if (m_outputs) m_outputs->recordCompleted(m_canvas->outputWidth(), m_canvas->outputHeight());
            m_canvas->setOutputReady(true);
            m_canvas->fitToWindow(); refresh_depth_map(this); refresh_tone_controls(this);
            m_startButton->setEnabled(m_frameCount >= 2);
            m_cancelButton->setEnabled(false);
            m_exportButton->setEnabled(true);
            set_localized_text(m_statusLabel, QString("Done — %1 frames · %2 ms")
                .arg(state.total_frames).arg(state.elapsed_ms, 0, 'f', 0));
            m_timer->stop();
            break;
        case OF_SESSION_STATE_CANCELLED:
            if (m_reportedState == state.state) break;
            m_reportedState = state.state;
            m_progress->setValue(0);
            m_startButton->setEnabled(m_frameCount >= 2);
            m_cancelButton->setEnabled(false);
            set_localized_text(m_statusLabel, QString("Cancelled — %1 ms").arg(state.elapsed_ms, 0, 'f', 0));
            m_timer->stop();
            break;
        case OF_SESSION_STATE_FAILED:
            if (m_reportedState == state.state) break;
            m_reportedState = state.state;
            m_progress->setValue(0);
            m_startButton->setEnabled(m_frameCount >= 2);
            m_cancelButton->setEnabled(false);
            set_localized_text(m_statusLabel, QString("Failed — %1 ms").arg(state.elapsed_ms, 0, 'f', 0));
            error(QString("Render failed"), QString::fromUtf8(state.last_error));
            m_timer->stop();
            break;
        default:
            break;
        }
    }

    void saveProject() {
        if (m_stackPaths.isEmpty()) {
            error(QString("Save Project"), QString("Open a stack before saving a project."));
            return;
        }
        QString path = QFileDialog::getSaveFileName(this, translate_text(QString("Save OpenFocus Project")),
            m_lastOpenDir.isEmpty() ? QDir::homePath() : m_lastOpenDir,
            QString("OpenFocus project (*.ofproj);;All files (*)"));
        if (path.isEmpty()) return;
        if (QFileInfo(path).suffix().isEmpty()) path += ".ofproj";
        if (saveProjectTo(path)) m_lastOpenDir = QFileInfo(path).absolutePath();
    }

    void openProject() {
        const QString path = QFileDialog::getOpenFileName(this, translate_text(QString("Open OpenFocus Project")),
            m_lastOpenDir.isEmpty() ? QDir::homePath() : m_lastOpenDir,
            QString("OpenFocus project (*.ofproj);;All files (*)"));
        if (path.isEmpty()) return;
        if (loadProjectFrom(path)) m_lastOpenDir = QFileInfo(path).absolutePath();
    }

    bool saveProjectTo(const QString& path) {
        if (!m_session || m_stackPaths.isEmpty()) return false;
        const int methodIndex = std::clamp(m_method->currentIndex(), 0, 2);
        const QString method = fusion_method_name(methodIndex);
        const double smoothing = m_smoothing->value();
        const double maxSmoothing = methodIndex == 0 ? 10.0 : (methodIndex == 1 ? 34.0 : 14.0);
        if (!std::isfinite(smoothing) || smoothing < 1.0 || smoothing > maxSmoothing) {
            error(QString("Save Project"),
                  QString("OpenFocus smoothing must be between 1 and %1 to save a Python-compatible project.")
                      .arg(maxSmoothing, 0, 'f', 0));
            return false;
        }
        QJsonObject params;
        params.insert(QString("smoothing"), smoothing);
        if (methodIndex != 2) params.insert(QString("radius"), std::clamp(m_radius->value(), 1, 50));
        if (methodIndex == 1) params.insert(QString("feather"), std::clamp(m_feather->value(), 0, 10));
        QJsonObject methodParams;
        methodParams.insert(method, params);
        QJsonArray sources, sourceFolders, frameOrder;
        build_native_project_frame_order(m_stackPaths, m_stackPages, &sources, &sourceFolders, &frameOrder);
        QJsonObject settings;
        settings.insert(QString("fusion_method"), method);
        settings.insert(QString("alignment_method"), alignment_method_name(m_align->currentIndex()));
        settings.insert(QString("exposure_match"), m_exposure->currentIndex() != 0);
        settings.insert(QString("exposure_match_rgb"), m_exposure->currentIndex() == 2);
        store_render_settings_project(m_renderSettings, &settings);
        settings.insert(QString("sensor_denoise"), false);
        settings.insert(QString("auto_defect_repair"), false);
        settings.insert(QString("defect_mask_path"), QString());
        settings.insert(QString("thread_count"), m_threads->value());
        settings.insert(QString("current_index"), -1);
        store_excluded_frames(&settings, m_excludedFrames);
        settings.insert(QString("method_parameters"), methodParams);
        settings.insert(QString("registration_parameters"), QJsonObject());
        settings.insert(QString("brightness_by_method"), QJsonObject());
        QJsonObject root;
        root.insert(QString("openfocus_project"), 4);
        root.insert(QString("app_version"), QString::fromUtf8(of_engine_version()));
        root.insert(QString("sources"), sources);
        root.insert(QString("source_folders"), sourceFolders);
        root.insert(QString("frame_order"), frameOrder);
        root.insert(QString("scale_factor"), 1.0);
        root.insert(QString("linear_raw"), false);
        root.insert(QString("labels"), labels_project_json(this));
        if (m_cropActive) {
            QJsonObject roi;
            roi.insert(QString("active"), true);
            QJsonArray size;
            size.append(m_canvas ? m_canvas->outputWidth() : 0);
            size.append(m_canvas ? m_canvas->outputHeight() : 0);
            QJsonArray rect;
            rect.append(m_cropX);
            rect.append(m_cropY);
            rect.append(m_cropW);
            rect.append(m_cropH);
            roi.insert(QString("size"), size);
            roi.insert(QString("rect"), rect);
            root.insert(QString("roi_selection"), roi);
        }
        root.insert(QString("source_transforms"), QJsonArray());
        root.insert(QString("unrecoverable_source_changes"), QJsonArray());
        store_tone_project_settings(m_session.get(), &settings); store_annotation_project_settings(this, &settings); store_scalebar_project_settings(this, &settings); store_brush_project_settings(this, &settings); apply_native_project_save_defaults(&root, &settings);
        root.insert(QString("settings"), settings);
        QSaveFile file(QFileInfo(path).absoluteFilePath());
        if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
            error(QString("Save Project"), file.errorString());
            return false;
        }
        const QByteArray payload = QJsonDocument(root).toJson(QJsonDocument::Compact);
        if (file.write(payload) != payload.size()) {
            error(QString("Save Project"), file.errorString());
            return false;
        }
        if (!file.commit()) {
            error(QString("Save Project"), file.errorString());
            return false;
        }
        set_localized_text(m_statusLabel, QString("Saved project %1").arg(QFileInfo(path).fileName())); m_projectPath = QFileInfo(path).absoluteFilePath(); m_projectDirty = false;
        return true;
    }

    bool loadLegacyProjectFrom(const QJsonObject& root, const QString& path) {
        const QJsonArray frames = root.value(QString("frames")).toArray();
        QStringList paths;
        for (qsizetype i = 0; i < frames.size(); ++i) {
            const QString frame = frames.at(i).toString();
            if (!frame.isEmpty()) paths.append(frame);
        }
        if (paths.isEmpty() || !openPaths(paths)) {
            error(QString("Open Project"), QString("Project contains no readable image frames."));
            return false;
        }
        const QJsonObject fusion = root.value(QString("fusion")).toObject();
        m_method->setCurrentIndex(fusion.value(QString("method")).toInt());
        m_radius->setValue(fusion.value(QString("radius")).toInt());
        m_feather->setValue(fusion.value(QString("feather")).toInt());
        m_smoothing->setValue(fusion.value(QString("smoothing")).toDouble());
        m_align->setCurrentIndex(fusion.value(QString("align")).toInt());
        m_exposure->setCurrentIndex(fusion.value(QString("exposure")).toInt());
        m_threads->setValue(fusion.value(QString("threads")).toInt());
        m_format->setCurrentIndex(fusion.value(QString("format")).toInt());
        set_localized_text(m_statusLabel, QString("Loaded project %1").arg(QFileInfo(path).fileName()));
        return true;
    }

    bool loadV4ProjectFrom(const QJsonObject& root, const QString& path) {
        QString guardError; if (!validate_native_project_load(root, &guardError)) { error(QString("Open Project"), guardError); return false; }
        const QJsonValue versionValue = root.value(QString("openfocus_project"));
        const double versionDouble = versionValue.toDouble(-1.0);
        const int version = static_cast<int>(versionDouble);
        if (!versionValue.isDouble() || versionDouble != version || version < 1 || version > 4) {
            error(QString("Open Project"), QString("Unsupported OpenFocus project format version."));
            return false;
        }
        const QJsonArray sources = root.value(QString("sources")).toArray();
        if (sources.isEmpty()) {
            error(QString("Open Project"), QString("Project contains no sources."));
            return false;
        }
        const QJsonArray folders = root.value(QString("source_folders")).toArray();
        const QString projectDir = QFileInfo(path).absolutePath();
        QStringList resolvedSources;
        for (qsizetype i = 0; i < sources.size(); ++i) {
            const QString recorded = sources.at(i).toString();
            if (recorded.isEmpty()) {
                error(QString("Open Project"), QString("Project contains an empty source path."));
                return false;
            }
            QString resolved = recorded;
            if (!QFileInfo(recorded).isAbsolute()) {
                const QString folder = i < folders.size() ? folders.at(i).toString() : QString();
                QStringList candidates;
                if (!folder.isEmpty()) {
                    const QString base = QFileInfo(folder).isAbsolute() ? folder : QDir(projectDir).filePath(folder);
                    candidates << QDir(base).filePath(QFileInfo(recorded).fileName());
                }
                candidates << QDir(projectDir).filePath(recorded);
                resolved.clear();
                for (const QString& candidate : candidates) {
                    if (QFileInfo(candidate).isFile()) {
                        resolved = QFileInfo(candidate).absoluteFilePath();
                        break;
                    }
                }
                if (resolved.isEmpty()) resolved = candidates.last();
            } else {
                resolved = QFileInfo(resolved).absoluteFilePath();
            }
            if (!QFileInfo(resolved).isFile()) {
                error(QString("Open Project"), QString("Project source file is missing: %1").arg(resolved));
                return false;
            }
            resolvedSources << resolved;
        }
        const QJsonArray frameOrder = root.value(QString("frame_order")).toArray();
        QStringList paths;
        QList<int> framePages;
        if (!frameOrder.isEmpty()) {
            for (qsizetype i = 0; i < frameOrder.size(); ++i) {
                const QJsonObject frame = frameOrder.at(i).toObject();
                const int source = frame.value(QString("source")).toInt(-1);
                if (source < 0 || source >= resolvedSources.size()) {
                    error(QString("Open Project"), QString("Project frame order references an invalid source."));
                    return false;
                }
                if (frame.value(QString("snapshot")).toBool(false)
                        || !frame.value(QString("transforms")).toArray().isEmpty()) {
                    error(QString("Open Project"), QString("Native GUI does not yet support snapshot or transformed frames."));
                    return false;
                }
                int page = 0;
                QString pageError;
                if (!parse_native_frame_page(frame.value(QString("page")), &page, &pageError)) {
                    error(QString("Open Project"), pageError);
                    return false;
                }
                paths << resolvedSources.at(source);
                framePages << page;
            }
        } else {
            paths = resolvedSources;
        }
        if (paths.isEmpty()) {
            error(QString("Open Project"), QString("Project contains no readable image frames."));
            return false;
        }
        if (!std::isfinite(root.value(QString("scale_factor")).toDouble(1.0))
                || std::abs(root.value(QString("scale_factor")).toDouble(1.0) - 1.0) > 1e-9
                || root.value(QString("linear_raw")).toBool(false)
                || !root.value(QString("source_transforms")).toArray().isEmpty()
                || !root.value(QString("unrecoverable_source_changes")).toArray().isEmpty()) {
            error(QString("Open Project"), QString("Native GUI does not yet support scaled, transformed, or linear RAW projects."));
            return false;
        }
        bool roiActive = false;
        int roiFullW = 0, roiFullH = 0, roiX = 0, roiY = 0, roiW = 0, roiH = 0;
        if (root.contains(QString("roi_selection"))) {
            if (!root.value(QString("roi_selection")).isObject()) {
                error(QString("Open Project"), QString("Project ROI data is malformed."));
                return false;
            }
            const QJsonObject roi = root.value(QString("roi_selection")).toObject();
            const QJsonValue activeValue = roi.value(QString("active"));
            if (!activeValue.isUndefined() && !activeValue.isBool()) {
                error(QString("Open Project"), QString("Project ROI active flag is malformed."));
                return false;
            }
            if (activeValue.toBool(false)) {
                const QJsonValue sizeValue = roi.value(QString("size"));
                const QJsonValue rectValue = roi.value(QString("rect"));
                const QJsonArray size = sizeValue.toArray();
                const QJsonArray rect = rectValue.toArray();
                auto readInt = [](const QJsonValue& value, int& out) {
                    const double real = value.toDouble();
                    if (!value.isDouble() || !std::isfinite(real) || std::floor(real) != real
                            || real < -2147483647.0 || real > 2147483647.0) return false;
                    out = static_cast<int>(real);
                    return true;
                };
                if (!sizeValue.isArray() || !rectValue.isArray() || size.size() != 2 || rect.size() != 4
                        || !readInt(size.at(0), roiFullW) || !readInt(size.at(1), roiFullH)
                        || !readInt(rect.at(0), roiX) || !readInt(rect.at(1), roiY)
                        || !readInt(rect.at(2), roiW) || !readInt(rect.at(3), roiH)
                        || roiFullW <= 0 || roiFullH <= 0 || roiW <= 0 || roiH <= 0
                        || roiX < 0 || roiY < 0 || roiX + roiW > roiFullW || roiY + roiH > roiFullH) {
                    error(QString("Open Project"), QString("Project ROI selection is outside image bounds."));
                    return false;
                }
                roiActive = true;
            }
        }
        if (root.contains(QString("alignment_roi"))) {
            error(QString("Open Project"), QString("Native GUI does not yet support alignment-ROI projects."));
            return false;
        }
        QString labelsError;
        if (!restore_labels_project_settings(this, root.value(QString("labels")).toObject(), &labelsError)) {
            error(QString("Open Project"), labelsError.isEmpty() ? QString("Native GUI does not support this label project configuration.") : labelsError); return false;
        }
        const QJsonObject settings = root.value(QString("settings")).toObject();
        if (settings.value(QString("sensor_denoise")).toBool(false)
                || settings.value(QString("auto_defect_repair")).toBool(false)
                || !settings.value(QString("defect_mask_path")).toString().isEmpty()) {
            error(QString("Open Project"), QString("Native GUI does not yet support sensor cleanup or automatic defect repair."));
            return false;
        }
        QList<int> excludedFrames;
        QString excludedError;
        if (!parse_excluded_frames(settings.value(QString("excluded_frames")), static_cast<int>(paths.size()), &excludedFrames, &excludedError)) {
            error(QString("Open Project"), excludedError);
            return false;
        }
        if (!restore_annotation_project_settings(this, settings.value(QString("watermark")).toObject())) { error(QString("Open Project"), QString("Native GUI does not support this watermark project configuration.")); return false; }
        if (!restore_scalebar_project_settings(this, settings)) { error(QString("Open Project"), QString("Native GUI does not support this scale-bar project configuration.")); return false; }
        if (!restore_brush_project_settings(this, settings)) { error(QString("Open Project"), QString("Native GUI does not support this retouch brush project configuration.")); return false; }
        load_render_settings_project(m_renderSettings, settings);
        const QString method = settings.value(QString("fusion_method")).toString();
        const int methodIndex = fusion_method_index(method);
        if (methodIndex < 0) {
            error(QString("Open Project"), QString("Unsupported native GUI fusion method: %1").arg(method));
            return false;
        }
        const int alignIndex = alignment_method_index(settings.value(QString("alignment_method")).toString());
        if (alignIndex < 0) {
            error(QString("Open Project"), QString("Unsupported native GUI alignment method: %1")
                  .arg(settings.value(QString("alignment_method")).toString()));
            return false;
        }
        const QJsonObject methodParams = settings.value(QString("method_parameters")).toObject();
        if (!methodParams.contains(method) || !methodParams.value(method).isObject()) {
            error(QString("Open Project"), QString("Project has no parameters for %1.").arg(method));
            return false;
        }
        QJsonObject params = methodParams.value(method).toObject();
        double radius = params.value(QString("radius")).toDouble(8.0);
        double feather = params.value(QString("feather")).toDouble(methodIndex == 1 ? 3.0 : 0.0);
        double smoothing = params.value(QString("smoothing")).toDouble(4.0);
        if (version < 4) {
            const double kernel = params.value(QString("kernel_size")).toDouble(0.0);
            if (params.contains(QString("kernel_size"))) {
                const int ki = static_cast<int>(kernel);
                if (kernel != ki || ki < 1 || (ki % 2) == 0 || methodIndex == 2) {
                    error(QString("Open Project"), QString("Invalid legacy OpenFocus kernel size."));
                    return false;
                }
                radius = std::max(1, ki / 2);
            }
            const QString oldKey = methodIndex == 1 ? QString("depth_smoothing") : QString("blend_smoothing");
            const QString rawKey = params.contains(oldKey) ? oldKey
                : (params.contains(QString("smoothing")) ? QString("smoothing") : QString());
            if (!rawKey.isEmpty()) {
                const double raw = params.value(rawKey).toDouble(-1.0);
                if (!std::isfinite(raw) || raw < 0.0 || raw > 8.0) {
                    error(QString("Open Project"), QString("Invalid legacy OpenFocus smoothing value."));
                    return false;
                }
                const double scale = methodIndex == 1 ? 0.24 : (methodIndex == 2 ? 0.6 : 1.0);
                smoothing = std::max(1.0, raw / scale);
            }
            if (methodIndex == 1 && !params.contains(QString("feather"))) {
                feather = 0.0;
            }
        }
        const double maxSmoothing = methodIndex == 0 ? 10.0 : (methodIndex == 1 ? 34.0 : 14.0);
        if (!std::isfinite(radius) || radius < 1.0 || radius > 50.0
                || !std::isfinite(feather) || feather < 0.0 || feather > 10.0
                || !std::isfinite(smoothing) || smoothing < 1.0 || smoothing > maxSmoothing) {
            error(QString("Open Project"), QString("Project algorithm parameters are outside native GUI ranges."));
            return false;
        }
        const bool exposureMatch = settings.value(QString("exposure_match")).toBool(false);
        const bool exposureRgb = settings.value(QString("exposure_match_rgb")).toBool(false);
        if (exposureRgb && !exposureMatch) {
            error(QString("Open Project"), QString("RGB exposure matching requires exposure matching enabled."));
            return false;
        }
        const int exposureIndex = exposureMatch ? (exposureRgb ? 2 : 1) : 0;
        const int threads = settings.value(QString("thread_count")).toInt(0);
        if (threads < 0) {
            error(QString("Open Project"), QString("Invalid project thread count."));
            return false;
        }
        if (!openPaths(paths, excludedFrames, true, framePages)) {
            error(QString("Open Project"), QString("Project contains no readable image frames."));
            return false;
        }
        if (!restore_tone_project_settings(m_session.get(), settings)) { error(QString("Open Project"), QString("Project tone settings are invalid.")); return false; }
        if (roiActive && (roiFullW != m_canvas->outputWidth() || roiFullH != m_canvas->outputHeight()
                || !applyCropRect(roiX, roiY, roiW, roiH))) {
            error(QString("Open Project"), QString("Project ROI selection does not match the loaded image."));
            return false;
        }
        m_method->setCurrentIndex(methodIndex);
        m_radius->setValue(static_cast<int>(std::llround(radius)));
        m_feather->setValue(static_cast<int>(std::llround(feather)));
        m_smoothing->setValue(smoothing);
        m_align->setCurrentIndex(alignIndex);
        m_exposure->setCurrentIndex(exposureIndex);
        m_threads->setValue(std::clamp(threads, m_threads->minimum(), m_threads->maximum()));
        set_localized_text(m_statusLabel, QString("Loaded OpenFocus project %1").arg(QFileInfo(path).fileName())); m_projectPath = QFileInfo(path).absoluteFilePath(); m_projectDirty = false; sync_session_output_calibration(this, m_session.get(), m_stackPaths.isEmpty() ? QString() : m_stackPaths.first());
        return true;
    }

    bool loadProjectFrom(const QString& path) {
        QFile file(QFileInfo(path).absoluteFilePath());
        if (!file.open(QIODevice::ReadOnly)) {
            error(QString("Open Project"), file.errorString());
            return false;
        }
        QJsonParseError parse{};
        const QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &parse);
        if (parse.error != QJsonParseError::NoError) {
            error(QString("Open Project"), parse.errorString());
            return false;
        }
        const QJsonObject root = doc.object();
        if (root.value(QString("schema")).toString() == QString("openfocus-project-v1")) {
            return loadLegacyProjectFrom(root, path);
        }
        if (root.contains(QString("openfocus_project"))) {
            return loadV4ProjectFrom(root, path);
        }
        error(QString("Open Project"), QString("Not an OpenFocus project file."));
        return false;
    }

    void exportImage() {
        if (m_batchActive) return;
        if (!m_outputReady) {
            error(QString("Export"), QString("Render a stack before exporting."));
            return;
        }
        QString defaultSuffix = QString(".tif");
        switch (export_format_code(m_format)) {
            case 1: defaultSuffix = QString(".png"); break;
            case 2: defaultSuffix = QString(".jpg"); break;
            case 3: defaultSuffix = QString(".bmp"); break;
            case 4: defaultSuffix = QString(".webp"); break;
            case 5: defaultSuffix = QString(".psd"); break;
            default: break;
        }
        QString path = QFileDialog::getSaveFileName(this,
            translate_text(QString("Export Output Image")),
            m_lastSaveDir.isEmpty() ? QDir::homePath() : m_lastSaveDir,
            QString("All images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.webp *.psd);;"
                    "TIFF image (*.tif *.tiff);;PNG image (*.png);;JPEG image (*.jpg *.jpeg);;"
                    "BMP image (*.bmp);;WebP image (*.webp);;PSD image (*.psd);;All files (*)"));
        if (path.isEmpty()) return;
        if (QFileInfo(path).suffix().isEmpty()) path += defaultSuffix;
        if (exportTo(path)) m_lastSaveDir = QFileInfo(path).absolutePath();
    }

    bool exportTo(const QString& path) {
        if (!m_session || !m_outputReady) return false; sync_session_output_calibration(this, m_session.get(), m_stackPaths.isEmpty() ? QString() : m_stackPaths.first());
        QString exportError;
        if (m_outputs && m_outputs->exportSelected(path, export_format_code(m_format),
                m_quality ? m_quality->value() : 90, m_cropActive, m_cropX, m_cropY, m_cropW, m_cropH,
                &exportError)) return true;
        if (!exportError.isEmpty()) error(QString("Export failed"), exportError);
        return false;
    }

    BatchJob makeBatchJob(const QStringList& inputs, const QList<int>& excludedFrames = QList<int>(), const QList<int>& inputPages = QList<int>()) const {
        of_fuse_options_t fuse{};
        captureFuseOptions(&fuse); sync_session_output_calibration(this, m_session.get(), m_stackPaths.isEmpty() ? QString() : m_stackPaths.first());
        return batch_job_snapshot(inputs,
            export_format_code(m_format),
            m_quality ? m_quality->value() : 90,
            m_cropActive && m_cropW > 0 && m_cropH > 0,
            m_cropX, m_cropY, m_cropW, m_cropH, fuse, tone_settings_for_snapshot(m_session.get()), annotation_snapshot(this), scalebar_snapshot(this), brush_snapshot(this), excludedFrames, labels_snapshot(this), session_output_calibration_um(m_session.get()), m_batchFilenameTemplate, inputPages);
    }

    bool appendBatchInputs(const QStringList& inputs, QString* outError, const QList<int>& excludedFrames = QList<int>(), const QList<int>& inputPages = QList<int>()) {
        if (m_batchActive || inputs.isEmpty()) return false;
        BatchJob job = makeBatchJob(inputs, excludedFrames, inputPages);
        if (job.fuse.struct_size != static_cast<uint32_t>(sizeof(job.fuse))) {
            if (outError) *outError = QString("Could not initialize fusion parameters.");
            return false;
        }
        const QString output = batch_default_output_path(inputs, m_batchOutputDir, job.format, m_batchJobs, m_batchFilenameTemplate, job.fuse, excludedFrames);
        const QFileInfo outInfo(output);
        if (!QDir().mkpath(outInfo.absolutePath())) {
            if (outError) {
                *outError = QString("Could not create output folder: %1").arg(outInfo.absolutePath());
            }
            return false;
        }
        job.outputPath = outInfo.absoluteFilePath();
        job.label = QString("%1 → %2").arg(batch_input_summary(inputs), outInfo.fileName());
        m_batchJobs.append(job);
        refreshBatchList();
        return true;
    }

    bool addBatchInputs(const QStringList& inputs, const QList<int>& excludedFrames = QList<int>(), const QList<int>& inputPages = QList<int>()) {
        QString message;
        if (appendBatchInputs(inputs, &message, excludedFrames, inputPages)) return true;
        if (!message.isEmpty()) error(QString("Batch Queue"), message);
        return false;
    }

    bool addCurrentStackToBatch() {
        if (m_batchActive) return false;
        if (m_stackPaths.isEmpty() || m_frameCount < 2) {
            error(QString("Batch Queue"), QString("Open at least two TIFF or raster frames before adding a batch job."));
            return false;
        }
        return addBatchInputs(m_stackPaths, m_excludedFrames, m_stackPages);
    }

    void addBatchFolder() {
        if (m_batchActive) return;
        const QString dir = QFileDialog::getExistingDirectory(this,
            translate_text(QString("Add Stack Folder to Batch Queue")),
            m_lastOpenDir.isEmpty() ? QDir::homePath() : m_lastOpenDir);
        if (dir.isEmpty()) return;
        const QString absolute = QDir(dir).absolutePath();
        if (addBatchInputs(QStringList() << absolute)) m_lastOpenDir = absolute;
    }

    void chooseWatchFolder() {
        if (!m_watchController) return;
        const QString dir = choose_watch_folder(this, m_watchController->folder().isEmpty() ? m_lastOpenDir : m_watchController->folder());
        if (dir.isEmpty()) return;
        m_watchController->setFolder(dir);
        m_lastOpenDir = dir;
    }

    void chooseBatchOutputDir() {
        if (m_batchActive) return;
        const QString dir = QFileDialog::getExistingDirectory(this, translate_text(QString("Batch Output Folder")),
            m_batchOutputDir.isEmpty()
                ? (m_lastSaveDir.isEmpty() ? QDir::homePath() : m_lastSaveDir)
                : m_batchOutputDir);
        if (dir.isEmpty()) return;
        m_batchOutputDir = QDir(dir).absolutePath();
        updateBatchUi();
    }

    void resetBatchOutputDir() {
        if (m_batchActive) return;
        m_batchOutputDir.clear();
        updateBatchUi();
    }

    void removeBatchJob() {
        if (m_batchActive || !m_batchDialog) return;
        const int row = m_batchDialog->currentRow();
        if (row < 0 || row >= m_batchJobs.size()) return;
        m_batchJobs.removeAt(row);
        refreshBatchList();
    }

    void clearBatchQueue() {
        if (m_batchActive) return;
        m_batchJobs.clear();
        refreshBatchList();
    }

    void openBatchDialog() {
        if (!m_batchDialog) return;
        m_batchDialog->show();
        m_batchDialog->raise();
        m_batchDialog->activateWindow();
    }

    void refreshBatchList() {
        if (m_batchDialog) m_batchDialog->refresh(m_batchJobs);
        updateBatchUi();
    }

    void updateBatchItem(int index) {
        if (m_batchDialog) m_batchDialog->updateItem(index, m_batchJobs);
    }

    void updateBatchUi() {
        if (m_batchDialog) {
            m_batchDialog->updateState(m_batchActive,
                !m_stackPaths.isEmpty() && m_frameCount >= 2, m_batchJobs, m_batchOutputDir);
        }
    }

    bool startBatch() {
        if (m_batchActive || !m_session || m_batchJobs.isEmpty()) return false;
        if (m_batchRunner) {
            if (m_batchRunner->isRunning()) return false;
            m_batchRunner->wait();
            delete m_batchRunner;
            m_batchRunner = nullptr;
        }
        pollState();
        of_session_render_state_t state{};
        if (of_session_get_render_state(m_session.get(), &state) != OF_STATUS_OK
                || state.state == OF_SESSION_STATE_RUNNING) {
            error(QString("Batch Queue"),
                  QString("Wait for the active render to finish or cancel it before starting a batch."));
            return false;
        }
        for (BatchJob& job : m_batchJobs) {
            job.status = BatchJobState::Queued;
            job.message.clear();
            job.elapsedMs = 0.0;
            job.currentFrame = 0;
            job.totalFrames = 0;
        }
        refreshBatchList();
        m_batchActive = true;
        m_timer->stop();
        m_startButton->setEnabled(false);
        m_cancelButton->setEnabled(false);
        m_exportButton->setEnabled(false);
        m_progress->setRange(0, std::max(1, static_cast<int>(m_batchJobs.size())));
        m_progress->setValue(0);
        m_batchRunner = new BatchWorker(m_batchJobs);
        connect(m_batchRunner, &BatchWorker::jobStarted, this,
                [this](int index) { onBatchJobStarted(index); });
        connect(m_batchRunner, &BatchWorker::jobProgress, this,
                [this](int index, int current, int total, const QString& stage) {
                    onBatchJobProgress(index, current, total, stage);
                });
        connect(m_batchRunner, &BatchWorker::jobFinished, this,
                [this](int index, int jobState, const QString& message, double elapsedMs) {
                    onBatchJobFinished(index, jobState, message, elapsedMs);
                });
        connect(m_batchRunner, &BatchWorker::batchFinished, this,
                [this](bool allCompleted, int completedCount, int failedCount, bool cancelled) {
                    onBatchFinished(allCompleted, completedCount, failedCount, cancelled);
                });
        m_batchRunner->start();
        updateBatchUi();
        set_localized_text(m_statusLabel, QString("Batch — %1 job(s) queued").arg(m_batchJobs.size()));
        return true;
    }

    void cancelBatch() {
        if (!m_batchActive || !m_batchRunner) return;
        m_batchRunner->requestCancel();
        if (m_batchDialog) m_batchDialog->setCancelEnabled(false);
        if (m_statusLabel) set_localized_text(m_statusLabel, "Cancelling batch...");
    }

    void onBatchJobStarted(int index) {
        if (index < 0 || index >= m_batchJobs.size()) return;
        BatchJob& job = m_batchJobs[index];
        job.status = BatchJobState::Running;
        job.currentFrame = 0;
        job.totalFrames = 0;
        job.message.clear();
        updateBatchItem(index);
        if (m_statusLabel) {
            set_localized_text(m_statusLabel, QString("Batch %1/%2 · %3")
                .arg(index + 1).arg(m_batchJobs.size()).arg(job.label));
        }
    }

    void onBatchJobProgress(int index, int current, int total, const QString& stage) {
        if (index < 0 || index >= m_batchJobs.size()) return;
        BatchJob& job = m_batchJobs[index];
        job.currentFrame = current;
        job.totalFrames = total;
        updateBatchItem(index);
        if (m_progress) {
            const int span = std::max(1, total);
            m_progress->setRange(0, span);
            m_progress->setValue(std::clamp(current, 0, span));
        }
        if (m_statusLabel) {
            set_localized_text(m_statusLabel, QString("Batch %1/%2 · %3 · %4/%5 · %6")
                .arg(index + 1).arg(m_batchJobs.size()).arg(job.label)
                .arg(current).arg(total).arg(stage));
        }
    }

    void onBatchJobFinished(int index, int jobState, const QString& message, double elapsedMs) {
        if (index < 0 || index >= m_batchJobs.size()) return;
        BatchJob& job = m_batchJobs[index];
        const int clamped = std::clamp(jobState,
            static_cast<int>(BatchJobState::Queued), static_cast<int>(BatchJobState::Cancelled));
        job.status = static_cast<BatchJobState>(clamped);
        job.message = message;
        job.elapsedMs = elapsedMs;
        if (job.status == BatchJobState::Completed && job.totalFrames > 0) {
            job.currentFrame = job.totalFrames;
        }
        updateBatchItem(index);
    }

    void onBatchFinished(bool allCompleted, int completedCount, int failedCount, bool cancelled) {
        Q_UNUSED(allCompleted);
        m_batchActive = false;
        double totalMs = 0.0;
        QString details;
        for (const BatchJob& job : m_batchJobs) {
            totalMs += job.elapsedMs;
            if (job.status == BatchJobState::Failed && !job.message.isEmpty()) {
                details += QString("%1: %2\n").arg(job.label, job.message);
            }
        }
        QString summary;
        if (cancelled) {
            summary = QString("Batch cancelled — %1 done, %2 failed").arg(completedCount).arg(failedCount);
        } else if (failedCount > 0) {
            summary = QString("Batch finished — %1 done, %2 failed").arg(completedCount).arg(failedCount);
        } else {
            summary = QString("Batch finished — %1 job(s) exported").arg(completedCount);
        }
        summary += QString(" · %1 ms").arg(totalMs, 0, 'f', 0);
        if (m_statusLabel) set_localized_text(m_statusLabel, summary);
        if (m_startButton) m_startButton->setEnabled(m_frameCount >= 2);
        if (m_cancelButton) m_cancelButton->setEnabled(false);
        if (m_exportButton) m_exportButton->setEnabled(m_outputReady);
        if (m_progress) {
            if (m_outputReady) {
                const int span = std::max(1, m_frameCount);
                m_progress->setRange(0, span);
                m_progress->setValue(span);
            } else {
                m_progress->setRange(0, 1);
                m_progress->setValue(0);
            }
        }
        updateBatchUi();
        if (failedCount > 0 && !m_silent) {
            QMessageBox::warning(this, QString("Batch Queue"),
                details.trimmed().isEmpty() ? summary : summary + QString("\n\n") + details.trimmed());
        }
    }

    void openFiles() {
        const QStringList paths = QFileDialog::getOpenFileNames(this, translate_text(QString("Open Focus TIFF or Raster Stack")),
            m_lastOpenDir.isEmpty() ? QDir::homePath() : m_lastOpenDir,
            QString("TIFF or raster image (*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.webp);;TIFF image (*.tif *.tiff);;All files (*)"));
        if (paths.isEmpty()) return;
        openPaths(paths);
    }

    void openFolder() {
        const QString dir = QFileDialog::getExistingDirectory(this, translate_text(QString("Open Focus Folder")),
            m_lastOpenDir.isEmpty() ? QDir::homePath() : m_lastOpenDir);
        if (dir.isEmpty()) return;
        QStringList paths;
        paths << dir;
        openPaths(paths);
    }

    bool openDropped(const QStringList& paths) {
        if (paths.size() == 1 && paths.first().endsWith(QString(".ofproj"), Qt::CaseInsensitive)) {
            if (!loadProjectFrom(paths.first())) return false;
            m_lastOpenDir = QFileInfo(paths.first()).absolutePath();
            return true;
        }
        return openPaths(paths);
    }

    void stackSelectionChanged(int row) {
        const int included = row >= 0 && row < m_stackPaths.size() && !is_excluded_frame(m_excludedFrames, row)
            ? included_index_for_original(m_excludedFrames, row) : -1;
        if (included < 0 || included >= m_frameCount) return;
        m_wipeFrame = included;
        m_wipeFrameSlider->setValue(included);
        m_canvas->setWipeFrame(included);
        updateWipeLabels();
    }

    void wipeChanged(bool on) {
        m_canvas->setWipeEnabled(on);
        updateWipeLabels();
    }

    void wipeOrientationChanged(int index) {
        m_canvas->setWipeOrientation(index == 1 ? 1 : 0);
    }

    void wipeFrameChanged(int value) {
        m_wipeFrame = value;
        m_canvas->setWipeFrame(value);
        updateWipeLabels();
    }

    void wipeSplitChanged(int value) {
        m_wipeSplitValue = value;
        m_canvas->setWipeSplit(value / 100.0);
        updateWipeLabels();
    }

    void toggleWipe() {
        m_wipeBox->setChecked(!m_wipeBox->isChecked());
        wipeChanged(m_wipeBox->isChecked());
    }

    void updateWipeLabels() {
        const int frame = m_frameCount > 0 ? std::clamp(m_wipeFrame, 0, m_frameCount - 1) + 1 : 0;
        set_localized_text(m_frameLabel, m_frameCount > 0
            ? QString("Wipe frame %1/%2").arg(frame).arg(m_frameCount)
            : QString("Wipe frame —"));
        set_localized_text(m_splitLabel, QString("Split %1%").arg(m_wipeSplitValue));
    }

    void error(const QString& title, const QString& message) {
        if (m_silent) { m_lastControlError = message; std::fprintf(stderr, "%s: %s\n", title.toUtf8().constData(), message.toUtf8().constData()); return; }
        QMessageBox::warning(this, translate_text(title), translate_text(message));
    }

    void close() { QWidget::close(); }

    bool runSmoke(const QStringList& args) {
        if (!args.contains(QString("--smoke"))) return false;
        const qsizetype at = args.indexOf(QString("--smoke"));
        const QStringList paths = args.mid(at + 1);
        if (paths.isEmpty()) {
            std::fprintf(stderr, "smoke: no stack paths\n");
            QCoreApplication::exit(2);
            return true;
        }
        m_silent = true;
        if (!openPaths(paths)) { QCoreApplication::exit(2); return true; }
        const bool settingsCheck = !m_settingsFile.isEmpty();
        if (settingsCheck) {
            const int originalRadius = m_radius->value();
            const int probeRadius = originalRadius == 12 ? 13 : 12;
            m_radius->setValue(probeRadius);
            saveSettings();
            m_radius->setValue(originalRadius);
            loadSettings();
            if (m_radius->value() != probeRadius) {
                std::fprintf(stderr, "smoke: settings roundtrip failed\n");
                QCoreApplication::exit(2);
                return true;
            }
            if (m_recentStacks.isEmpty() || m_recentMenu->actions().isEmpty()) {
                std::fprintf(stderr, "smoke: recent stacks roundtrip failed\n");
                QCoreApplication::exit(2);
                return true;
            }
            m_radius->setValue(originalRadius);
        }
        m_method->setCurrentIndex(0);
        m_radius->setValue(17);
        resetParameters();
        if (m_method->currentIndex() != 1 || m_radius->value() != 8
                || m_feather->value() != 3 || m_align->currentIndex() != 2
                || m_exposure->currentIndex() != 0 || m_threads->value() != 0
                || m_format->currentIndex() != 0) {
            std::fprintf(stderr, "smoke: reset parameters failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        QByteArray sourceRgba;
        quint32 sourceChecksum = 0;
        if (!m_canvas->renderSourceInto(320, 200, &sourceRgba, &sourceChecksum)) {
            std::fprintf(stderr, "smoke: source preview failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        if (!startRender()) { QCoreApplication::exit(2); return true; }
        of_session_render_state_t state{};
        if (of_session_wait_render(m_session.get(), -1, &state) != OF_STATUS_OK
            || state.state != OF_SESSION_STATE_COMPLETED) {
            std::fprintf(stderr, "smoke: render failed state=%d error=%s\n",
                         state.state, state.last_error);
            QCoreApplication::exit(2);
            return true;
        }
        pollState();
        QByteArray rgba;
        quint32 checksum = 0;
        if (!m_canvas->renderInto(320, 200, &rgba, &checksum)) {
            std::fprintf(stderr, "smoke: canvas render failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        const QString out = QFileInfo(paths.at(0)).absoluteFilePath() + ".gui-smoke.tif";
        if (!exportTo(out)) { QCoreApplication::exit(2); return true; }
        QFile::remove(out);
        const QString outPng = QFileInfo(paths.at(0)).absoluteFilePath() + ".gui-smoke.png";
        if (!exportTo(outPng)) { QCoreApplication::exit(2); return true; }
        QFile::remove(outPng);
        const int fullW = m_canvas->outputWidth();
        const int fullH = m_canvas->outputHeight();
        if (fullW <= 0 || fullH <= 0) {
            std::fprintf(stderr, "smoke: output dimensions unavailable\n");
            QCoreApplication::exit(2);
            return true;
        }
        const int cropW = std::max(1, fullW / 2);
        const int cropH = std::max(1, fullH / 2);
        const int cropX = std::min(1, fullW - cropW);
        const int cropY = std::min(1, fullH - cropH);
        if (!applyCropRect(cropX, cropY, cropW, cropH)) {
            std::fprintf(stderr, "smoke: crop selection failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        QByteArray cropRgba;
        quint32 cropChecksum = 0;
        if (!m_canvas->renderInto(320, 200, &cropRgba, &cropChecksum)
                || !m_canvas->renderSourceInto(320, 200, &cropRgba, &cropChecksum)) {
            std::fprintf(stderr, "smoke: cropped preview render failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        const QString outCrop = QFileInfo(paths.at(0)).absoluteFilePath() + ".gui-smoke-crop.tif";
        if (!exportTo(outCrop)) { QCoreApplication::exit(2); return true; }
        of_tiff_info_t cropInfo{};
        const QByteArray cropPathUtf8 = outCrop.toUtf8();
        const bool cropExportOk = of_inspect_tiff(cropPathUtf8.constData(), &cropInfo) == OF_STATUS_OK
            && cropInfo.width == static_cast<uint32_t>(cropW)
            && cropInfo.height == static_cast<uint32_t>(cropH);
        QFile::remove(outCrop);
        if (!cropExportOk) {
            std::fprintf(stderr, "smoke: cropped export dimensions mismatch\n");
            QCoreApplication::exit(2);
            return true;
        }
        QStringList qtFormats;
        qtFormats << QString("jpg") << QString("bmp");
        if (QImageWriter::supportedImageFormats().contains("webp")) qtFormats << QString("webp");
        for (const QString& suffix : qtFormats) {
            const QString outQt = QFileInfo(paths.at(0)).absoluteFilePath() + ".gui-smoke." + suffix;
            if (!exportTo(outQt)) { QCoreApplication::exit(2); return true; }
            QImageReader reader(outQt);
            const bool readable = reader.canRead() && reader.size() == QSize(cropW, cropH);
            QFile::remove(outQt);
            if (!readable) {
                std::fprintf(stderr, "smoke: exported image did not decode at cropped dimensions: %s\n", qPrintable(suffix));
                QCoreApplication::exit(2);
                return true;
            }
        }
        auto outputsRenderVariant = [this](int method, int radius) { m_method->setCurrentIndex(method); m_radius->setValue(radius); if (!startRender()) return false; of_session_render_state_t s{}; if (of_session_wait_render(m_session.get(), -1, &s) != OF_STATUS_OK || s.state != OF_SESSION_STATE_COMPLETED) return false; pollState(); return true; };
        if (!run_outputs_smoke_or_exit(m_outputs, outputsRenderVariant, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-outputs"))) return true;
        m_method->setCurrentIndex(1); m_radius->setValue(8);
        if (!run_annotation_smoke_or_exit(this, [this](const QString& path) { return exportTo(path); }, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-annotation"))) return true;
        if (!run_labels_smoke_or_exit(this, [this](const QString& path) { return exportTo(path); }, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-labels"))) return true;
        if (!run_scalebar_smoke_or_exit(this, [this](const QString& path) { return exportTo(path); }, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-scalebar"), paths)) return true;
        if (!run_tiff_calibration_smoke_or_exit(this, [this](const QString& path) { return exportTo(path); }, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-tiff-cal"), paths, [this]() { sync_session_output_calibration(this, m_session.get(), m_stackPaths.isEmpty() ? QString() : m_stackPaths.first()); }, m_session.get())) return true;
        if (!run_brush_smoke_or_exit(this, [this](const QString& path) { return exportTo(path); }, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-brush"), paths)) return true;
        if (!run_psd_smoke_or_exit(this, m_format, 5, [this](const QString& path) { return exportTo(path); }, QFileInfo(paths.at(0)).absoluteFilePath() + QStringLiteral(".gui-smoke-psd"))) { std::fprintf(stderr, "smoke: psd export failed\n"); QCoreApplication::exit(2); return true; }
        QString projectPath = QFileInfo(paths.at(0)).absoluteFilePath() + ".gui-smoke.ofproj";
        const bool keepProject = qEnvironmentVariableIsSet("OPENFOCUS_NATIVE_GUI_SMOKE_PROJECT");
        if (keepProject) {
            const QString configured = qEnvironmentVariable("OPENFOCUS_NATIVE_GUI_SMOKE_PROJECT");
            if (!configured.isEmpty()) projectPath = configured;
        }
        if (!run_tone_project_smoke_or_exit(m_session.get(), [this, projectPath]() { return saveProjectTo(projectPath); }, [this, projectPath]() { return openDropped(QStringList() << projectPath); })) return true;
        const bool cropRoundtrip = m_cropActive && m_cropX == cropX && m_cropY == cropY
            && m_cropW == cropW && m_cropH == cropH;
        clearCrop();
        if (!keepProject) QFile::remove(projectPath);
        if (!cropRoundtrip) {
            std::fprintf(stderr, "smoke: crop project roundtrip failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        const QString batchDir = QDir(QFileInfo(paths.at(0)).absolutePath())
            .filePath(QFileInfo(paths.at(0)).fileName() + QString(".gui-smoke-batch"));
        QDir(batchDir).removeRecursively();
        bool batchOk = QDir().mkpath(batchDir);
        m_batchOutputDir = batchDir;
        m_format->setCurrentIndex(0);
        batchOk = batchOk && addCurrentStackToBatch();
        batchOk = batchOk && applyCropRect(cropX, cropY, cropW, cropH);
        m_format->setCurrentIndex(1);
        batchOk = batchOk && addCurrentStackToBatch();
        m_format->setCurrentIndex(2);
        batchOk = batchOk && addCurrentStackToBatch();
        m_format->setCurrentIndex(0);
        batchOk = batchOk && startBatch();
        if (batchOk) {
            QElapsedTimer batchTimer;
            batchTimer.start();
            while (m_batchActive && batchTimer.elapsed() < 120000) {
                QCoreApplication::processEvents();
                QThread::msleep(5);
            }
            QCoreApplication::processEvents();
            batchOk = !m_batchActive && m_batchJobs.size() == 3;
            for (int i = 0; batchOk && i < m_batchJobs.size(); ++i) {
                batchOk = m_batchJobs.at(i).status == BatchJobState::Completed
                    && QFileInfo::exists(m_batchJobs.at(i).outputPath);
            }
            if (batchOk) {
                of_tiff_info_t batchInfo{};
                const QByteArray batchTiff = m_batchJobs.at(0).outputPath.toUtf8();
                QImageReader pngReader(m_batchJobs.at(1).outputPath);
                QImageReader jpgReader(m_batchJobs.at(2).outputPath);
                batchOk = of_inspect_tiff(batchTiff.constData(), &batchInfo) == OF_STATUS_OK
                    && batchInfo.width == static_cast<uint32_t>(fullW)
                    && batchInfo.height == static_cast<uint32_t>(fullH)
                    && pngReader.canRead() && pngReader.size() == QSize(cropW, cropH)
                    && jpgReader.canRead() && jpgReader.size() == QSize(cropW, cropH);
            }
        }
        QDir(batchDir).removeRecursively();
        m_batchOutputDir.clear();
        clearCrop();
        clearBatchQueue();
        if (!batchOk) {
            std::fprintf(stderr, "smoke: batch render/export queue failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        if (!run_batch_filename_smoke_or_exit(paths, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-batch-name"))) return true;
        WatchSmokeHooks watchHooks;
        watchHooks.verifyQueued = [this]() { return batch_jobs_queued(m_batchJobs, 3); };
        if (settingsCheck) {
            watchHooks.saveReload = [this]() {
                saveSettings();
                m_watchController->setEnabled(false);
                m_watchController->setFolder(QString());
                loadSettings();
            };
        }
        QString watchError;
        const bool watchOk = run_watch_smoke(*m_watchController, paths, watchHooks, &watchError);
        clearBatchQueue();
        if (!watchOk) {
            std::fprintf(stderr, "smoke: watch folder queue failed%s%s\n", watchError.isEmpty() ? "" : ": ", qPrintable(watchError));
            QCoreApplication::exit(2);
            return true;
        }
        if (!run_exclude_smoke_or_exit(this, [this](const QList<int>& e) { return applyStackExclusions(e); }, [this]() { if (!startRender()) return false; of_session_render_state_t s{}; if (of_session_wait_render(m_session.get(), -1, &s) != OF_STATUS_OK || s.state != OF_SESSION_STATE_COMPLETED) return false; pollState(); return true; }, [this](const QString& p) { return exportTo(p); }, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-exclude"), [this](const QString& p) { return saveProjectTo(p); }, [this](const QString& p) { return openDropped(QStringList() << p); })) return true;
        if (!run_depth_smoke_or_exit(m_session.get(), QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-depth.png"))) return true;
        if (!run_profiles_smoke_or_exit(ProfileControls{m_method, m_radius, m_feather, m_smoothing, m_align, m_exposure, m_threads, m_format, m_quality}, QFileInfo(paths.at(0)).absoluteFilePath() + ".gui-smoke-profiles.ini")) return true;
        if (!run_tone_smoke_or_exit(m_session.get(), QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-tone.png"))) return true;
        run_i18n_smoke_or_exit(this, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-i18n.ini")); if (!run_render_settings_smoke_or_exit(m_renderSettings, QFileInfo(projectPath).absoluteFilePath() + QString(".render-settings-smoke.ini"), [this]() { of_fuse_options_t opts{}; captureFuseOptions(&opts); return opts; })) return true;
        if (!run_template_smoke_or_exit(TemplateControls{m_method, m_radius, m_feather, m_smoothing, m_align, m_exposure, m_threads, m_renderSettings}, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-template"))) return true;
        if (!run_theme_smoke_or_exit(this, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-theme.ini"))) return true;
        if (!run_raster_smoke_or_exit(this, QFileInfo(paths.at(0)).absoluteFilePath() + QString(".gui-smoke-raster"), [this](const QStringList& p, const QList<int>& e) { return openPaths(p, e, false); }, [this]() { if (!startRender()) return false; of_session_render_state_t s{}; if (of_session_wait_render(m_session.get(), -1, &s) != OF_STATUS_OK || s.state != OF_SESSION_STATE_COMPLETED) return false; pollState(); return true; }, [this](const QString& p) { return exportTo(p); })) return true;
        std::printf("native-gui smoke ok frames=%d source=%u rgba=%u export=ok export_png=ok export_qt=ok project=ok render=ok crop=ok reset=ok batch=ok batch_name=ok watch=ok depth=ok profiles=ok tone=ok i18n=ok annotation=ok annotation_tile=ok annotation_custom=ok annotation_macro=ok annotation_tile_macro=ok labels=ok labels_input=ok labels_macro=ok theme=ok exclude=ok scalebar=ok scalebar_meta=ok tiff_cal=ok outputs=ok psd=ok template=ok raster=ok brush=ok%s\n",
                    static_cast<int>(state.total_frames),
                    static_cast<unsigned>(sourceChecksum),
                    static_cast<unsigned>(checksum),
                    settingsCheck ? " settings=ok" : "");
        QCoreApplication::exit(0);
        return true;
    }

    bool runShot(const QStringList& args) {
        if (!args.contains(QString("--shot"))) return false;
        const qsizetype at = args.indexOf(QString("--shot"));
        if (at + 1 >= args.size()) return false;
        const QString png = QFileInfo(args.at(at + 1)).absoluteFilePath();
        const QStringList paths = args.mid(at + 2);
        if (paths.isEmpty()) {
            std::fprintf(stderr, "shot: no stack paths\n");
            QCoreApplication::exit(2);
            return true;
        }
        m_silent = true;
        if (!openPaths(paths)) { QCoreApplication::exit(2); return true; }
        if (!startRender()) { QCoreApplication::exit(2); return true; }
        of_session_render_state_t state{};
        if (of_session_wait_render(m_session.get(), -1, &state) != OF_STATUS_OK
            || state.state != OF_SESSION_STATE_COMPLETED) {
            std::fprintf(stderr, "shot: render failed state=%d error=%s\n",
                         state.state, state.last_error);
            QCoreApplication::exit(2);
            return true;
        }
        pollState();
        show();
        QCoreApplication::processEvents();
        QScreen* screen = QGuiApplication::primaryScreen();
        bool saved = false;
        if (screen) {
            const QRect region = geometry();
            const QPixmap shot = screen->grabWindow(winId(), region.x(), region.y(), region.width(), region.height());
            if (!shot.isNull()) saved = shot.save(png, "PNG");
        }
        if (!saved) {
            std::fprintf(stderr, "shot: screen grab failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        std::printf("native-gui shot ok frames=%d png=%s\n", static_cast<int>(state.total_frames),
                    png.toUtf8().constData());
        QCoreApplication::exit(0);
        return true;
    }

protected:
    void closeEvent(QCloseEvent* event) override {
        saveSettings();
        QMainWindow::closeEvent(event);
    }

private:
    void recordRecentStack(const QStringList& paths) {
        if (paths.isEmpty()) return;
        QStringList normalized;
        normalized.reserve(paths.size());
        for (const QString& path : paths) normalized.append(QFileInfo(path).absoluteFilePath());
        m_recentStacks.removeAll(normalized);
        m_recentStacks.prepend(normalized);
        while (m_recentStacks.size() > 8) m_recentStacks.removeLast();
        rebuildRecentMenu();
    }

    void rebuildRecentMenu() {
        if (!m_recentMenu) return;
        m_recentMenu->clear();
        for (const QStringList& stack : m_recentStacks) {
            QString label;
            if (stack.size() == 1) {
                const QFileInfo info(stack.first());
                label = info.fileName().isEmpty() ? stack.first() : info.fileName();
            } else {
                label = QString("%1 files — %2").arg(stack.size())
                    .arg(QFileInfo(stack.first()).dir().dirName());
            }
            QAction* action = m_recentMenu->addAction(label);
            action->setToolTip(stack.join(QString("\n")));
            connect(action, &QAction::triggered, this, [this, stack]() { openPaths(stack); });
        }
        if (!m_recentStacks.isEmpty()) {
            m_recentMenu->addSeparator();
            QAction* clear = m_recentMenu->addAction(translate_text(QString("Clear Recent Stacks")));
            connect(clear, &QAction::triggered, this, [this]() {
                m_recentStacks.clear();
                rebuildRecentMenu();
            });
        }
        m_recentMenu->setEnabled(!m_recentStacks.isEmpty());
    }

    std::unique_ptr<QSettings> openSettings() const {
        if (!m_settingsFile.isEmpty()) {
            return std::make_unique<QSettings>(m_settingsFile, QSettings::IniFormat);
        }
        return std::make_unique<QSettings>();
    }

    void loadSettings() {
        const auto settingsPtr = openSettings();
        QSettings& settings = *settingsPtr;
        restore_theme_preference(this, settings);
        m_method->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/method"), 1).toInt(), 0, m_method->count() - 1));
        m_radius->setValue(settings.value(QString("native-gui/radius"), 8).toInt());
        m_feather->setValue(settings.value(QString("native-gui/feather"), 3).toInt());
        m_smoothing->setValue(settings.value(QString("native-gui/smoothing"), 4.0).toDouble());
        m_align->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/align"), 2).toInt(), 0, m_align->count() - 1));
        m_exposure->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/exposure"), 0).toInt(), 0, m_exposure->count() - 1));
        m_threads->setValue(settings.value(QString("native-gui/threads"), 0).toInt());
        m_format->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/format"), 0).toInt(), 0, m_format->count() - 1));
        m_quality->setValue(std::clamp(
            settings.value(QString("native-gui/quality"), 90).toInt(), 1, 100));
        restore_tone_preference(m_session.get(), settings.value(QString("native-gui/tones")).toString()); restore_annotation_preference(this, settings.value(QString("native-gui/annotation")).toString()); restore_scalebar_preference(this, settings.value(QString("native-gui/scalebar")).toString()); restore_brush_preference(this, settings.value(QString("native-gui/brush")).toString()); restore_labels_preference(this, settings.value(QString("native-gui/labels")).toString()); load_render_settings(m_renderSettings, settings); sync_session_output_calibration(this, m_session.get(), m_stackPaths.isEmpty() ? QString() : m_stackPaths.first()); m_batchFilenameTemplate = settings.value(QString("native-gui/batch_filename_template"), QString()).toString().trimmed();
        if (m_batchDialog) m_batchDialog->setFilenameTemplate(m_batchFilenameTemplate, filename_template_example_preview(m_batchFilenameTemplate));
        m_lastOpenDir = settings.value(QString("ui/last_stack_folder"), QString()).toString();
        if (m_lastOpenDir.isEmpty()) m_lastOpenDir = QDir::homePath();
        m_lastSaveDir = settings.value(QString("ui/last_image_save_dir"), QString()).toString();
        if (m_lastSaveDir.isEmpty()) m_lastSaveDir = QDir::homePath();
        const QByteArray geometry = settings.value(QString("native-gui/geometry")).toByteArray();
        if (!geometry.isEmpty()) restoreGeometry(geometry);
        m_recentStacks = parse_recent_stacks(settings.value(QString("native-gui/recent_stacks")).toString());
        rebuildRecentMenu();
        const QString watchFolder = settings.value(QString("native-gui/watch_folder"), QString()).toString();
        const bool watchEnabled = settings.value(QString("native-gui/watch_enabled"), false).toBool();
        if (m_watchController && !watchFolder.isEmpty()) m_watchController->setFolder(watchFolder);
        if (m_watchController && watchEnabled && !watchFolder.isEmpty()) m_watchController->setEnabled(true);
    }

    void saveSettings() const {
        const auto settingsPtr = openSettings();
        QSettings& settings = *settingsPtr;
        store_theme_preference(this, settings); save_render_settings(m_renderSettings, settings);
        settings.setValue(QString("native-gui/geometry"), saveGeometry());
        settings.setValue(QString("native-gui/method"), m_method->currentIndex());
        settings.setValue(QString("native-gui/radius"), m_radius->value());
        settings.setValue(QString("native-gui/feather"), m_feather->value());
        settings.setValue(QString("native-gui/smoothing"), m_smoothing->value());
        settings.setValue(QString("native-gui/align"), m_align->currentIndex());
        settings.setValue(QString("native-gui/exposure"), m_exposure->currentIndex());
        settings.setValue(QString("native-gui/threads"), m_threads->value());
        settings.setValue(QString("native-gui/format"), m_format->currentIndex());
        settings.setValue(QString("native-gui/quality"), m_quality->value());
        settings.setValue(QString("native-gui/tones"), tone_preference_string(m_session.get())); settings.setValue(QString("native-gui/annotation"), annotation_preference_string(this)); settings.setValue(QString("native-gui/scalebar"), scalebar_preference_string(this)); settings.setValue(QString("native-gui/brush"), brush_preference_string(this)); settings.setValue(QString("native-gui/labels"), labels_preference_string(this)); settings.setValue(QString("native-gui/batch_filename_template"), m_batchFilenameTemplate);
        settings.setValue(QString("ui/last_stack_folder"), m_lastOpenDir);
        settings.setValue(QString("ui/last_image_save_dir"), m_lastSaveDir);
        settings.setValue(QString("native-gui/recent_stacks"), serialize_recent_stacks(m_recentStacks));
        settings.setValue(QString("native-gui/watch_folder"),
                          m_watchController ? m_watchController->folder() : QString());
        settings.setValue(QString("native-gui/watch_enabled"),
                          m_watchController && m_watchController->isEnabled());
        settings.sync();
    }

    void setupUi() {
        resize(1120, 760);
        QWidget* central = new QWidget(this);
        QHBoxLayout* root = new QHBoxLayout(central);
        root->setContentsMargins(0, 0, 0, 0);
        root->setSpacing(0);

        QWidget* side = new QWidget(central);
        side->setFixedWidth(320);
        QVBoxLayout* column = new QVBoxLayout(side);
        column->setContentsMargins(10, 10, 10, 10);
        column->setSpacing(8);

        QLabel* stackHeader = new QLabel(side);
        stackHeader->setText("Stack");
        column->addWidget(stackHeader);

        m_stackList = new QListWidget(side);
        m_stackList->setMinimumHeight(160);
        column->addWidget(m_stackList, 1);
        connect(m_stackList, &QListWidget::currentRowChanged, this,
                [this](int row) { stackSelectionChanged(row); });

        QCheckBox* sourcePreview = new QCheckBox(side);
        sourcePreview->setText("Show source frame");
        sourcePreview->setToolTip("Preview the selected stack frame instead of the fused output.");
        sourcePreview->setChecked(false);
        connect(sourcePreview, &QCheckBox::toggled, this,
                [this](bool on) { m_canvas->setSourcePreviewEnabled(on); });
        column->addWidget(sourcePreview);

        QLabel* fusionHeader = new QLabel(side);
        fusionHeader->setText("Fusion");
        column->addWidget(fusionHeader);

        QFormLayout* form = new QFormLayout();
        m_method = new QComboBox(side);
        m_method->addItems(QStringList() << "A" << "B" << "C");
        m_method->setCurrentIndex(1);
        m_method->setToolTip("Fusion method: A, B, or C.");
        form->addRow(QString("Method"), m_method);
        m_radius = new QSpinBox(side);
        m_radius->setRange(1, 50);
        m_radius->setValue(8);
        m_radius->setToolTip("Focus radius 1–50.");
        form->addRow(QString("Radius"), m_radius);
        m_feather = new QSpinBox(side);
        m_feather->setRange(0, 10);
        m_feather->setValue(3);
        m_feather->setToolTip("Transition feather 0–10.");
        form->addRow(QString("Feather"), m_feather);
        m_smoothing = new QDoubleSpinBox(side);
        m_smoothing->setRange(0.0, 34.0);
        m_smoothing->setDecimals(1);
        m_smoothing->setSingleStep(0.5);
        m_smoothing->setValue(4.0);
        m_smoothing->setToolTip("Smoothing 0–34.");
        form->addRow(QString("Smoothing"), m_smoothing);
        m_align = new QComboBox(side);
        m_align->addItems(QStringList() << "None" << "ECC" << "OpenFocus");
        m_align->setCurrentIndex(2);
        m_align->setToolTip("Alignment: off, ECC, or OpenFocus.");
        form->addRow(QString("Alignment"), m_align);
        m_exposure = new QComboBox(side);
        m_exposure->addItems(QStringList() << "Off" << "Scalar" << "RGB");
        m_exposure->setCurrentIndex(0);
        m_exposure->setToolTip("Exposure matching: off, scalar, or RGB gains.");
        form->addRow(QString("Exposure"), m_exposure);
        m_threads = new QSpinBox(side);
        m_threads->setRange(0, 64);
        m_threads->setValue(0);
        m_threads->setSpecialValueText("Auto");
        m_threads->setToolTip("Worker threads: 0 = automatic.");
        form->addRow(QString("Threads"), m_threads);
        m_format = new QComboBox(side);
        QStringList formats;
        formats << "TIFF" << "PNG" << "JPEG" << "BMP";
        if (QImageWriter::supportedImageFormats().contains("webp")) formats << "WebP";
        formats << "PSD";
        m_format->addItems(formats);
        m_format->setItemData(m_format->findText("PSD"), 5);
        m_format->setCurrentIndex(0);
        m_format->setToolTip("Export format: TIFF/PNG are lossless; JPEG/BMP/WebP/PSD are 8-bit.");
        form->addRow(QString("Export format"), m_format);
        m_quality = new QSpinBox(side);
        m_quality->setRange(1, 100);
        m_quality->setValue(90);
        m_quality->setToolTip("Encoder quality for JPEG and WebP.");
        form->addRow(QString("Quality"), m_quality);
        m_renderSettings = add_render_settings(side, form, m_align);
        column->addLayout(form);

        QHBoxLayout* buttons = new QHBoxLayout();
        m_startButton = new QPushButton(side);
        m_startButton->setText("Render");
        m_startButton->setObjectName("primary");
        m_startButton->setEnabled(false);
        m_startButton->setToolTip("Fuse the stack (Ctrl+R).");
        connect(m_startButton, &QPushButton::clicked, this, [this]() { startRender(); });
        buttons->addWidget(m_startButton);
        m_cancelButton = new QPushButton(side);
        m_cancelButton->setText("Cancel");
        m_cancelButton->setEnabled(false);
        m_cancelButton->setToolTip("Cancel the active render.");
        connect(m_cancelButton, &QPushButton::clicked, this, [this]() { cancelRender(); });
        buttons->addWidget(m_cancelButton);
        column->addLayout(buttons);
        m_exportButton = new QPushButton(side);
        m_exportButton->setText("Export Image");
        m_exportButton->setObjectName("primary");
        m_exportButton->setEnabled(false);
        m_exportButton->setToolTip("Write the fused output as TIFF, PNG, JPEG, BMP, or WebP (Ctrl+E).");
        connect(m_exportButton, &QPushButton::clicked, this, [this]() { exportImage(); });
        column->addWidget(m_exportButton);

        m_wipeBox = new QCheckBox(side);
        m_wipeBox->setText("Wipe compare");
        m_wipeBox->setToolTip("Compare a source frame with the fused output (Ctrl+W).");
        connect(m_wipeBox, &QCheckBox::toggled, this, [this](bool on) { wipeChanged(on); });
        column->addWidget(m_wipeBox);
        m_wipeOrientation = new QComboBox(side);
        m_wipeOrientation->addItems(QStringList() << "Vertical" << "Horizontal");
        m_wipeOrientation->setCurrentIndex(0);
        m_wipeOrientation->setToolTip("Wipe split: left/right or top/bottom.");
        connect(m_wipeOrientation, &QComboBox::currentIndexChanged, this,
                [this](int index) { wipeOrientationChanged(index); });
        column->addWidget(m_wipeOrientation);
        m_wipeFrameSlider = new QSlider(Qt::Horizontal, side);
        m_wipeFrameSlider->setRange(0, 0);
        m_wipeFrameSlider->setValue(0);
        connect(m_wipeFrameSlider, &QSlider::valueChanged, this,
                [this](int value) { wipeFrameChanged(value); });
        column->addWidget(m_wipeFrameSlider);
        m_frameLabel = new QLabel(side);
        m_frameLabel->setObjectName(QString("mutedLabel"));
        column->addWidget(m_frameLabel);
        m_wipeSplitSlider = new QSlider(Qt::Horizontal, side);
        m_wipeSplitSlider->setRange(0, 100);
        m_wipeSplitSlider->setValue(50);
        connect(m_wipeSplitSlider, &QSlider::valueChanged, this,
                [this](int value) { wipeSplitChanged(value); });
        column->addWidget(m_wipeSplitSlider);
        m_splitLabel = new QLabel(side);
        m_splitLabel->setObjectName(QString("mutedLabel"));
        column->addWidget(m_splitLabel);
        updateWipeLabels();

        m_canvas = new CanvasWidget(m_session.get(), central);
        connect(m_canvas, &CanvasWidget::filesDropped, this,
                [this](const QStringList& paths) { openDropped(paths); });
        connect(m_canvas, &CanvasWidget::cropSelected, this, [this](const QRectF& rect) {
            if (!m_canvas) return;
            const int ow = m_canvas->outputWidth(), oh = m_canvas->outputHeight();
            const int x1 = std::clamp(qRound(rect.left()), 0, ow);
            const int y1 = std::clamp(qRound(rect.top()), 0, oh);
            const int x2 = std::clamp(qRound(rect.right()), 0, ow);
            const int y2 = std::clamp(qRound(rect.bottom()), 0, oh);
            if (x2 <= x1 || y2 <= y1 || !applyCropRect(x1, y1, x2 - x1, y2 - y1)) {
                set_localized_text(m_statusLabel, QString("Crop selection ignored"));
            }
        });
        root->addWidget(side);
        root->addWidget(m_canvas, 1);
        setCentralWidget(central);
        m_outputs = new OutputController(m_session.get(), m_canvas, this, OutputController::Callbacks{
            [this](const QString& text) { if (m_statusLabel) set_localized_text(m_statusLabel, text); },
            [this]() { exportImage(); },
            [this](const QString& folder, QString* exportError) {
                return m_outputs->exportAll(folder, export_format_code(m_format),
                    m_quality ? m_quality->value() : 90, m_cropActive, m_cropX, m_cropY, m_cropW, m_cropH,
                    exportError);
            },
        });
        m_profiles = new ProfileController(m_settingsFile, ProfileControls{m_method, m_radius, m_feather, m_smoothing, m_align, m_exposure, m_threads, m_format, m_quality}, this);

        QMenu* fileMenu = menuBar()->addMenu(QString("&File"));
        QAction* openFilesAction = new QAction(QString("&Open Files..."), this);
        connect(openFilesAction, &QAction::triggered, this, [this]() { openFiles(); });
        fileMenu->addAction(openFilesAction);
        QAction* openFolderAction = new QAction(QString("&Open Folder..."), this);
        connect(openFolderAction, &QAction::triggered, this, [this]() { openFolder(); });
        fileMenu->addAction(openFolderAction);
        QAction* saveProjectAction = new QAction(QString("&Save Project..."), this);
        connect(saveProjectAction, &QAction::triggered, this, [this]() { saveProject(); });
        fileMenu->addAction(saveProjectAction);
        QAction* openProjectAction = new QAction(QString("Open &Project..."), this);
        connect(openProjectAction, &QAction::triggered, this, [this]() { openProject(); });
        fileMenu->addAction(openProjectAction); install_template_controls(fileMenu, this, TemplateControls{m_method, m_radius, m_feather, m_smoothing, m_align, m_exposure, m_threads, m_renderSettings}, [this]() { return m_lastOpenDir; }, [this](const QString& path) { m_lastOpenDir = QFileInfo(path).absolutePath(); set_localized_text(m_statusLabel, QStringLiteral("Processing template saved.")); }, [this](const QString& path) { m_lastOpenDir = QFileInfo(path).absolutePath(); m_projectDirty = true; set_localized_text(m_statusLabel, QStringLiteral("Processing template applied.")); }, [this](const QString& message) { error(QStringLiteral("Processing Template"), message); });
        m_recentMenu = fileMenu->addMenu(QString("Recent &Stacks"));
        m_recentMenu->setEnabled(false);
        QAction* exportAction = new QAction(QString("Export Output &Image..."), this);
        connect(exportAction, &QAction::triggered, this, [this]() { exportImage(); });
        fileMenu->addAction(exportAction);
        QAction* quitAction = new QAction(QString("&Quit"), this);
        connect(quitAction, &QAction::triggered, this, [this]() { close(); });
        fileMenu->addAction(quitAction);

        QMenu* viewMenu = menuBar()->addMenu(QString("&View"));
        QAction* sourceAction = new QAction(QString("Show &Source Frame"), this);
        sourceAction->setCheckable(true);
        connect(sourceAction, &QAction::toggled, sourcePreview, &QCheckBox::setChecked);
        connect(sourcePreview, &QCheckBox::toggled, sourceAction, &QAction::setChecked);
        viewMenu->addAction(sourceAction);
        QAction* fitAction = new QAction(QString("&Fit to Window"), this);
        connect(fitAction, &QAction::triggered, this, [this]() { m_canvas->fitToWindow(); });
        viewMenu->addAction(fitAction);
        QAction* zoomInAction = new QAction(QString("Zoom &In"), this);
        connect(zoomInAction, &QAction::triggered, this, [this]() { m_canvas->zoomBy(1.25); });
        viewMenu->addAction(zoomInAction);
        QAction* zoomOutAction = new QAction(QString("Zoom &Out"), this);
        connect(zoomOutAction, &QAction::triggered, this, [this]() { m_canvas->zoomBy(0.8); });
        viewMenu->addAction(zoomOutAction);
        m_cropAction = new QAction(QString("Select Crop &ROI"), this);
        m_cropAction->setCheckable(true);
        m_cropAction->setEnabled(false);
        connect(m_cropAction, &QAction::toggled, this, [this](bool on) {
            if (m_canvas) m_canvas->setCropSelecting(on);
        });
        viewMenu->addAction(m_cropAction);
        m_clearCropAction = new QAction(QString("&Clear Crop"), this);
        m_clearCropAction->setEnabled(false);
        connect(m_clearCropAction, &QAction::triggered, this, [this]() { clearCrop(); });
        viewMenu->addAction(m_clearCropAction);
        viewMenu->addSeparator(); install_depth_map_controls(m_session.get(), this, viewMenu); install_language_controls(this, viewMenu, m_settingsFile); install_theme_controls(this, viewMenu, m_settingsFile); install_exclude_controls(this, viewMenu, [this](const QList<int>& e) { return applyStackExclusions(e); }, [this]() { return m_stackList ? m_stackList->currentRow() : -1; });

        QMenu* renderMenu = menuBar()->addMenu(QString("&Render"));
        QAction* startAction = new QAction(QString("&Start Render"), this);
        connect(startAction, &QAction::triggered, this, [this]() { startRender(); });
        renderMenu->addAction(startAction);
        QAction* cancelAction = new QAction(QString("&Cancel Render"), this);
        connect(cancelAction, &QAction::triggered, this, [this]() { cancelRender(); });
        renderMenu->addAction(cancelAction);
        QAction* wipeAction = new QAction(QString("&Toggle Wipe Compare"), this);
        connect(wipeAction, &QAction::triggered, this, [this]() { toggleWipe(); });
        renderMenu->addAction(wipeAction);
        QAction* resetAction = new QAction(QString("Reset &Parameters"), this);
        connect(resetAction, &QAction::triggered, this, [this]() { resetParameters(); });
        renderMenu->addAction(resetAction);
        m_profiles->addToMenu(renderMenu);
        QAction* batchAction = new QAction(QString("Batch / &Watch Queue..."), this);
        connect(batchAction, &QAction::triggered, this, [this]() { openBatchDialog(); });
        renderMenu->addAction(batchAction);
        install_tone_controls(m_session.get(), this, renderMenu); install_annotation_controls(this, renderMenu); install_labels_controls(this, renderMenu); install_scalebar_controls(this, renderMenu, [this]() { return m_stackPaths.isEmpty() ? QString() : m_stackPaths.first(); }, m_session.get()); install_brush_controls(this, renderMenu); m_outputs->addToMenu(renderMenu);

        QShortcut* openKeys = new QShortcut(QKeySequence("Ctrl+O"), this);
        connect(openKeys, &QShortcut::activated, this, [this]() { openFiles(); });
        QShortcut* startKeys = new QShortcut(QKeySequence("Ctrl+R"), this);
        connect(startKeys, &QShortcut::activated, this, [this]() { startRender(); });
        QShortcut* saveKeys = new QShortcut(QKeySequence("Ctrl+S"), this);
        connect(saveKeys, &QShortcut::activated, this, [this]() { saveProject(); });
        QShortcut* openProjectKeys = new QShortcut(QKeySequence("Ctrl+Shift+O"), this);
        connect(openProjectKeys, &QShortcut::activated, this, [this]() { openProject(); });
        QShortcut* exportKeys = new QShortcut(QKeySequence("Ctrl+E"), this);
        connect(exportKeys, &QShortcut::activated, this, [this]() { exportImage(); });
        QShortcut* themeKeys = new QShortcut(QKeySequence("Ctrl+T"), this);
        connect(themeKeys, &QShortcut::activated, this, [this]() { cycle_theme(this); });
        QShortcut* fitKeys = new QShortcut(QKeySequence("Ctrl+0"), this);
        connect(fitKeys, &QShortcut::activated, this, [this]() { m_canvas->fitToWindow(); });
        QShortcut* zoomInKeys = new QShortcut(QKeySequence("Ctrl+="), this);
        connect(zoomInKeys, &QShortcut::activated, this, [this]() { m_canvas->zoomBy(1.25); });
        QShortcut* zoomOutKeys = new QShortcut(QKeySequence("Ctrl+-"), this);
        connect(zoomOutKeys, &QShortcut::activated, this, [this]() { m_canvas->zoomBy(0.8); });
        QShortcut* wipeKeys = new QShortcut(QKeySequence("Ctrl+W"), this);
        connect(wipeKeys, &QShortcut::activated, this, [this]() { toggleWipe(); });

        m_statusLabel = new QLabel(this);
        set_localized_text(m_statusLabel, "Ready — open a TIFF stack");
        m_statusLabel->setObjectName(QString("mutedLabel"));
        statusBar()->addWidget(m_statusLabel, 1);
        m_progress = new QProgressBar(this);
        m_progress->setRange(0, 0);
        m_progress->setValue(0);
        m_progress->setTextVisible(false);
        statusBar()->addPermanentWidget(m_progress);

        m_batchDialog = new BatchQueueDialog(this);
        BatchQueueDialog::Callbacks batchCallbacks;
        batchCallbacks.addStack = [this]() { addCurrentStackToBatch(); };
        batchCallbacks.addFolder = [this]() { addBatchFolder(); };
        batchCallbacks.remove = [this]() { removeBatchJob(); };
        batchCallbacks.clear = [this]() { clearBatchQueue(); };
        batchCallbacks.chooseOutput = [this]() { chooseBatchOutputDir(); };
        batchCallbacks.defaultOutput = [this]() { resetBatchOutputDir(); };
        batchCallbacks.run = [this]() { startBatch(); };
        batchCallbacks.cancel = [this]() { cancelBatch(); };
        batchCallbacks.chooseWatchFolder = [this]() { chooseWatchFolder(); };
        batchCallbacks.clearWatchFolder = [this]() { m_watchController->setFolder(QString()); };
        batchCallbacks.watchToggled = [this](bool on) { m_watchController->setEnabled(on); };
        batchCallbacks.scanWatch = [this]() { m_watchController->scanNow(); };
        batchCallbacks.filenameTemplateChanged = [this](const QString& text) { m_batchFilenameTemplate = text.trimmed(); if (m_batchDialog) m_batchDialog->setFilenameTemplate(m_batchFilenameTemplate, filename_template_example_preview(m_batchFilenameTemplate)); };
        batchCallbacks.resetFilenameTemplate = [this]() { m_batchFilenameTemplate.clear(); if (m_batchDialog) m_batchDialog->setFilenameTemplate(m_batchFilenameTemplate, filename_template_example_preview(m_batchFilenameTemplate)); };
        m_batchDialog->setCallbacks(batchCallbacks);
        m_watchController = new WatchFolderController(this);
        m_watchController->setEnqueueHandler([this](const WatchCandidate& candidate) {
            return appendBatchInputs(candidate.inputs, nullptr);
        });
        connect(m_watchController, &WatchFolderController::stateChanged, this, [this]() {
            if (m_batchDialog && m_watchController) {
                m_batchDialog->setWatchState(m_watchController->folder(),
                    m_watchController->isEnabled(), m_watchController->statusText());
            }
        });
        connect(m_watchController, &WatchFolderController::scanCompleted, this,
                [this](int enqueued, int, const QString& message, bool manual) {
                    if (!m_statusLabel) return;
                    if (!message.isEmpty()) set_localized_text(m_statusLabel, QString("Watch: ") + message);
                    else if (enqueued > 0) set_localized_text(m_statusLabel,
                        QString("Watch queued %1 stack(s) — press Run Batch to render").arg(enqueued));
                    else if (manual) set_localized_text(m_statusLabel, "Watch scan: no new stacks");
                });
        updateBatchUi();
    }

    SessionPtr m_session;
    QString m_settingsFile;
    QString m_lastOpenDir;
    QString m_lastSaveDir;
    QList<QStringList> m_recentStacks;
    QMenu* m_recentMenu = nullptr;
    QTimer* m_timer = nullptr;
    QListWidget* m_stackList = nullptr;
    QComboBox* m_method = nullptr;
    QSpinBox* m_radius = nullptr;
    QSpinBox* m_feather = nullptr;
    QDoubleSpinBox* m_smoothing = nullptr;
    QComboBox* m_align = nullptr;
    QComboBox* m_exposure = nullptr;
    RenderSettingsControls* m_renderSettings = nullptr;
    QSpinBox* m_threads = nullptr;
    QComboBox* m_format = nullptr;
    QSpinBox* m_quality = nullptr;
    QStringList m_stackPaths;
    QList<int> m_stackPages;
    QList<int> m_excludedFrames;
    QPushButton* m_startButton = nullptr;
    QPushButton* m_cancelButton = nullptr;
    QPushButton* m_exportButton = nullptr;
    QCheckBox* m_wipeBox = nullptr;
    QComboBox* m_wipeOrientation = nullptr;
    QSlider* m_wipeFrameSlider = nullptr;
    QSlider* m_wipeSplitSlider = nullptr;
    QLabel* m_frameLabel = nullptr;
    QLabel* m_splitLabel = nullptr;
    QLabel* m_statusLabel = nullptr;
    QProgressBar* m_progress = nullptr;
    CanvasWidget* m_canvas = nullptr;
    int m_frameCount = 0;
    int m_wipeFrame = 0;
    int m_wipeSplitValue = 50;
    bool m_outputReady = false;
    int m_reportedState = -1;
    int m_renderId = 0;
    bool m_silent = false;
    bool m_cropActive = false;
    int m_cropX = 0;
    int m_cropY = 0;
    int m_cropW = 0;
    int m_cropH = 0;
    QAction* m_cropAction = nullptr;
    QAction* m_clearCropAction = nullptr;
    BatchQueueDialog* m_batchDialog = nullptr;
    QList<BatchJob> m_batchJobs;
    BatchWorker* m_batchRunner = nullptr;
    WatchFolderController* m_watchController = nullptr;
    ProfileController* m_profiles = nullptr;
    OutputController* m_outputs = nullptr;
    QString m_projectPath, m_lastControlError, m_loadError;
    bool m_projectDirty = false, m_previewDefault = false, m_loadFinished = true;
    int m_loadId = 0, m_loadBaseline = 0;
    QString m_batchOutputDir;
    QString m_batchFilenameTemplate;
    bool m_batchActive = false;
};

int main(int argc, char** argv) {
    if (shell_server_args_requested(argc, argv)) return run_shell_server(shell_server_executable_path()); QApplication app(argc, argv);
    configure_raster_decode_limits();
    QCoreApplication::setOrganizationName(QString("OpenFocus"));
    QCoreApplication::setApplicationName(QString("OpenFocus"));
    const QStringList args = QCoreApplication::arguments();
    const bool instanceDisabled = single_instance_disabled(args); const ShellImportLaunch shellLaunch = process_shell_import_launch(args, instanceDisabled, single_instance_control_mode(args));
    if (shellLaunch.isShellImport && !shellLaunch.error.isEmpty()) { std::fprintf(stderr, "shell-import: %s\n", shellLaunch.error.toUtf8().constData()); return 2; } if ((shellLaunch.isShellImport && shellLaunch.handled) || (!shellLaunch.isShellImport && !instanceDisabled && !single_instance_control_mode(args) && SingleInstance::forwardIfRunning(single_instance_forward_paths(args)))) return 0;
    MainWindow window(settings_file());
    SingleInstance instance;
    if (!instanceDisabled) { QString instanceError; instance.setRaiseCallback([&window]() { window.raise(); window.activateWindow(); }); if (!instance.start([&window](const QStringList& paths) { window.openDropped(paths); }, &instanceError)) qWarning().noquote() << "instance:" << instanceError; }
    const bool runSmoke = args.contains(QString("--smoke"));
    const bool runShot = args.contains(QString("--shot"));
    if (runSmoke || runShot) {
        QTimer::singleShot(0, &window, [&window, args, runSmoke, runShot]() {
            if (runSmoke && window.runSmoke(args)) return;
            if (runShot && window.runShot(args)) return;
            QCoreApplication::exit(2);
        });
        return app.exec();
    }
    QStringList inputs;
    QString controlSocket;
    bool control = false;
    for (int i = 1; i < args.size(); ++i) {
        const QString a = args.at(i);
        if (a == QString("--control")) control = true;
        else if ((a == QString("--socket") || a == QString("--control-socket")) && i + 1 < args.size()) { control = true; controlSocket = args.at(++i); }
        else if (a.startsWith(QString("--socket=")) || a.startsWith(QString("--control-socket="))) { control = true; controlSocket = a.mid(a.indexOf('=') + 1); }
        else if (a == QString("--shell-import")) ++i; else if (a.startsWith(QString("--shell-import="))) {} else if (!a.startsWith(QString("-"))) inputs.append(a);
    }
    std::unique_ptr<ControlServer> controlServer;
    if (control) { QString controlError; controlServer = ControlServer::start(&window, controlSocket, [&window]() { return window.controlSnapshot(); }, &controlError, window.controlHost()); if (!controlServer) { qCritical().noquote() << "control:" << controlError; return 2; } }
    if (shellLaunch.isShellImport) inputs = shellLaunch.paths; window.show();
    if (!inputs.isEmpty()) {
        QCoreApplication::processEvents();
        window.openDropped(inputs);
    }
    return app.exec();
}
