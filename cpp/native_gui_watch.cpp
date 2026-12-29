#include "native_gui_watch.hpp"

#include "native_gui_batch.hpp"
#include "native_gui_i18n.hpp"
#include "native_gui_rasters.hpp"

#include <QCollator>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QFileSystemWatcher>
#include <QImage>
#include <QImageReader>
#include <QObject>
#include <QTimer>
#include <QWidget>

#include <algorithm>
#include <utility>

namespace openfocus::native_gui {

namespace {

constexpr int kDebounceMs = 650;
constexpr int kPollMs = 1600;
constexpr qint64 kSettleMs = 900;

bool is_hidden_name(const QString& name) {
    return name.startsWith(QChar('.')) || name.startsWith(QChar('~'));
}

bool is_temp_name(const QString& name) {
    static const QStringList kSuffixes = {
        QString(".tmp"), QString(".temp"), QString(".part"), QString(".partial"),
        QString(".crdownload"), QString(".download"), QString(".bak")
    };
    const QString lower = name.toLower();
    for (const QString& suffix : kSuffixes) {
        if (lower.endsWith(suffix)) return true;
    }
    return false;
}

bool is_derived_output_name(const QString& name) {
    const QString stem = QFileInfo(name).completeBaseName().toLower();
    const qsizetype at = stem.lastIndexOf(QString("_fused"));
    if (at < 0) return false;
    const QString tail = stem.mid(at + 6);
    if (tail.isEmpty()) return true;
    if (tail.size() < 2 || !tail.startsWith(QChar('_'))) return false;
    for (qsizetype i = 1; i < tail.size(); ++i) {
        if (!tail.at(i).isDigit()) return false;
    }
    return true;
}

QString normalize_path(const QString& path) {
    if (path.trimmed().isEmpty()) return {};
    const QFileInfo info(path);
    const QString canonical = info.canonicalFilePath();
    QString normalized = QDir::cleanPath(canonical.isEmpty() ? info.absoluteFilePath() : canonical);
#ifdef Q_OS_WIN
    normalized = normalized.toLower();
#endif
    return normalized;
}

QStringList list_stack_files(const QDir& dir, qint64 settleMs, qint64 nowMs) {
    QStringList files;
    const QFileInfoList entries = dir.entryInfoList(QDir::Files | QDir::NoDotAndDotDot, QDir::NoSort);
    for (const QFileInfo& info : entries) {
        const QString name = info.fileName();
        if (info.isSymLink() || info.isHidden() || is_hidden_name(name)) continue;
        if (is_temp_name(name) || !is_supported_stack_path(name) || is_derived_output_name(name)) continue;
        if (info.size() <= 0) continue;
        if (settleMs > 0) {
            const QDateTime modified = info.lastModified();
            if (!modified.isValid()) continue;
            const qint64 ageMs = nowMs - modified.toMSecsSinceEpoch();
            if (ageMs < settleMs) continue;
        }
        files << info.absoluteFilePath();
    }
    QCollator collator;
    collator.setCaseSensitivity(Qt::CaseInsensitive);
    collator.setNumericMode(true);
    std::sort(files.begin(), files.end(), [&](const QString& left, const QString& right) {
        const int byName = collator.compare(QFileInfo(left).fileName(), QFileInfo(right).fileName());
        if (byName != 0) return byName < 0;
        return left < right;
    });
    return files;
}

}  // namespace

QString choose_watch_folder(QWidget* parent, const QString& startDir) {
    const QString dir = QFileDialog::getExistingDirectory(parent,
        translate_text(QString("Watch Folder")),
        startDir.isEmpty() ? QDir::homePath() : startDir);
    return dir.isEmpty() ? QString() : QDir(dir).absolutePath();
}

WatchScanResult scan_watch_folder(const QString& folder, qint64 min_file_age_ms) {
    WatchScanResult result;
    if (folder.trimmed().isEmpty()) {
        result.error = QString("No watch folder selected.");
        return result;
    }
    const QFileInfo rootInfo(folder);
    if (!rootInfo.exists() || !rootInfo.isDir() || rootInfo.isSymLink()) {
        result.error = QString("Watch folder unavailable.");
        return result;
    }
    const QDir root(rootInfo.absoluteFilePath());
    const QString rootKey = normalize_path(root.absolutePath());
    const qint64 nowMs = QDateTime::currentMSecsSinceEpoch();
    result.watchedDirs << root.absolutePath();

    const QStringList flat = list_stack_files(root, min_file_age_ms, nowMs);
    if (flat.size() >= 2) {
        WatchCandidate candidate;
        candidate.name = rootInfo.fileName().isEmpty()
            ? root.absolutePath() : rootInfo.fileName();
        candidate.inputs = flat;
        QStringList names;
        names.reserve(flat.size());
        for (const QString& path : flat) names << QFileInfo(path).fileName();
        candidate.key = QString("files:%1|%2").arg(rootKey, names.join(QChar('\n')));
        result.candidates << candidate;
    }

    const QFileInfoList dirs = root.entryInfoList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::NoSort);
    for (const QFileInfo& dirInfo : dirs) {
        const QString name = dirInfo.fileName();
        if (dirInfo.isSymLink() || dirInfo.isHidden() || is_hidden_name(name)) continue;
        const QString childPath = dirInfo.absoluteFilePath();
        result.watchedDirs << childPath;
        const QStringList files = list_stack_files(QDir(childPath), min_file_age_ms, nowMs);
        if (files.size() < 2) continue;
        WatchCandidate candidate;
        candidate.key = QString("folder:%1").arg(normalize_path(childPath));
        candidate.name = name;
        // Keep the filtered explicit frame list so derived *_fused outputs that
        // were ignored by the scan are also excluded when the batch worker runs.
        candidate.inputs = files;
        result.candidates << candidate;
    }
    return result;
}

WatchFolderController::WatchFolderController(QObject* parent) : QObject(parent) {
    m_watcher = new QFileSystemWatcher(this);
    m_debounce = new QTimer(this);
    m_debounce->setSingleShot(true);
    m_debounce->setInterval(kDebounceMs);
    m_poll = new QTimer(this);
    m_poll->setInterval(kPollMs);
    connect(m_watcher, &QFileSystemWatcher::directoryChanged, this, [this](const QString&) {
        if (m_enabled && !m_folder.isEmpty()) scheduleScan();
    });
    connect(m_debounce, &QTimer::timeout, this, [this]() {
        m_debounce->stop();
        if (m_enabled) runScan(false);
    });
    connect(m_poll, &QTimer::timeout, this, [this]() {
        if (m_enabled && !m_folder.isEmpty()) scheduleScan();
    });
}

WatchFolderController::~WatchFolderController() { shutdown(); }

void WatchFolderController::shutdown() {
    stopTimers();
    if (m_watcher) {
        const QStringList dirs = m_watcher->directories();
        if (!dirs.isEmpty()) m_watcher->removePaths(dirs);
        const QStringList files = m_watcher->files();
        if (!files.isEmpty()) m_watcher->removePaths(files);
    }
    m_watchedDirs.clear();
    m_enabled = false;
}

void WatchFolderController::setEnqueueHandler(EnqueueHandler handler) {
    m_handler = std::move(handler);
}

void WatchFolderController::setFolder(const QString& folder) {
    QString normalized;
    if (!folder.trimmed().isEmpty()) {
        normalized = QDir::cleanPath(QDir(folder).absolutePath());
    }
    if (normalized == m_folder) return;
    stopTimers();
    refreshWatchers(QStringList());
    m_folder = normalized;
    m_seen.clear();
    m_queuedCount = 0;
    m_lastError.clear();
    if (m_folder.isEmpty()) {
        m_enabled = false;
    } else if (m_enabled && seedBaseline()) {
        startTimers();
    }
    emit stateChanged();
}

void WatchFolderController::setEnabled(bool enabled) {
    if (enabled == m_enabled) return;
    if (enabled) {
        if (m_folder.isEmpty()) {
            m_enabled = false;
            m_lastError = QString("Choose a watch folder first.");
            stopTimers();
            refreshWatchers(QStringList());
        } else if (seedBaseline()) {
            m_enabled = true;
            startTimers();
        } else {
            m_enabled = false;
            stopTimers();
            refreshWatchers(QStringList());
        }
    } else {
        m_enabled = false;
        stopTimers();
        refreshWatchers(QStringList());
        m_lastError.clear();
    }
    emit stateChanged();
}

bool WatchFolderController::seedBaseline() {
    const WatchScanResult baseline = scan_watch_folder(m_folder, 0);
    if (!baseline.error.isEmpty()) {
        m_lastError = baseline.error;
        return false;
    }
    for (const WatchCandidate& candidate : baseline.candidates) m_seen.insert(candidate.key);
    m_lastError.clear();
    refreshWatchers(baseline.watchedDirs);
    return true;
}

bool WatchFolderController::scanNow() {
    runScan(true);
    return m_lastError.isEmpty();
}

QString WatchFolderController::statusText() const {
    if (m_folder.isEmpty()) return QString("Watch off");
    if (!m_lastError.isEmpty()) return QString("Watch error: %1").arg(m_lastError);
    if (!m_enabled) {
        return m_queuedCount > 0
            ? QString("Watch off · %1 queued").arg(m_queuedCount)
            : QString("Watch off");
    }
    return m_queuedCount > 0
        ? QString("Watching · %1 queued").arg(m_queuedCount)
        : QString("Watching · 0 queued");
}

void WatchFolderController::scheduleScan() {
    if (!m_enabled || m_folder.isEmpty() || !m_debounce) return;
    m_debounce->start();
}

void WatchFolderController::runScan(bool manual) {
    if (m_scanning) return;
    if (m_folder.isEmpty()) {
        m_lastError = QString("Choose a watch folder first.");
        emit scanCompleted(0, 0, m_lastError, manual);
        emit stateChanged();
        return;
    }
    m_scanning = true;
    const WatchScanResult result = scan_watch_folder(m_folder, manual ? 0 : kSettleMs);
    m_scanning = false;
    if (!result.error.isEmpty()) {
        m_lastError = result.error;
        stopTimers();
        refreshWatchers(QStringList());
        emit scanCompleted(0, 0, m_lastError, manual);
        emit stateChanged();
        return;
    }
    m_lastError.clear();
    int enqueued = 0;
    for (const WatchCandidate& candidate : result.candidates) {
        if (m_seen.contains(candidate.key)) continue;
        if (!m_handler || !m_handler(candidate)) continue;
        m_seen.insert(candidate.key);
        ++m_queuedCount;
        ++enqueued;
    }
    if (m_enabled) {
        refreshWatchers(result.watchedDirs);
        startTimers();
    } else {
        stopTimers();
        refreshWatchers(QStringList());
    }
    emit stateChanged();
    if (manual || enqueued > 0) {
        emit scanCompleted(enqueued, result.candidates.size(), QString(), manual);
    }
}

void WatchFolderController::refreshWatchers(const QStringList& dirs) {
    if (!m_watcher) return;
    QStringList unique;
    for (const QString& dir : dirs) {
        const QString clean = QDir::cleanPath(dir);
        if (clean.isEmpty()) continue;
        if (!unique.contains(clean, Qt::CaseInsensitive)) unique << clean;
    }
    const QStringList existing = m_watcher->directories();
    QStringList removePaths;
    for (const QString& path : existing) {
        if (!unique.contains(path, Qt::CaseInsensitive)) removePaths << path;
    }
    if (!removePaths.isEmpty()) m_watcher->removePaths(removePaths);
    QStringList addPaths;
    for (const QString& path : unique) {
        if (!existing.contains(path, Qt::CaseInsensitive)) addPaths << path;
    }
    if (!addPaths.isEmpty()) m_watcher->addPaths(addPaths);
    m_watchedDirs = unique;
}

void WatchFolderController::startTimers() {
    if (!m_enabled || m_folder.isEmpty()) return;
    if (m_poll && !m_poll->isActive()) m_poll->start();
}

void WatchFolderController::stopTimers() {
    if (m_debounce) m_debounce->stop();
    if (m_poll) m_poll->stop();
}

bool run_watch_smoke(
    WatchFolderController& controller,
    const QStringList& sourceTiffs,
    const WatchSmokeHooks& hooks,
    QString* error) {
    if (sourceTiffs.size() < 2) {
        if (error) *error = QString("need at least two source frames");
        return false;
    }
    const QFileInfo first(sourceTiffs.at(0));
    const QString watchRoot = QDir(first.absolutePath())
        .filePath(first.fileName() + QString(".gui-smoke-watch"));
    QDir rootDir(watchRoot);
    auto cleanup = [&]() {
        controller.setEnabled(false);
        controller.setFolder(QString());
        QDir(watchRoot).removeRecursively();
    };
    auto fail = [&](const QString& text) {
        cleanup();
        if (error) *error = text;
        return false;
    };
    auto writeRaster = [&](const QString& path, int seed) {
        QImage frame(48, 36, QImage::Format_RGB888);
        if (frame.isNull()) return false;
        for (int y = 0; y < frame.height(); ++y) {
            uchar* row = frame.scanLine(y);
            for (int x = 0; x < frame.width(); ++x) {
                row[x * 3] = static_cast<uchar>((35 + x * 4 + seed * 29) % 256);
                row[x * 3 + 1] = static_cast<uchar>((65 + y * 5 + seed * 17) % 256);
                row[x * 3 + 2] = static_cast<uchar>((95 + (x + y) * 3 + seed * 41) % 256);
            }
        }
        const bool jpeg = path.endsWith(QStringLiteral(".jpg"), Qt::CaseInsensitive);
        return frame.save(path, jpeg ? "JPG" : "PNG", 95);
    };
    rootDir.removeRecursively();
    if (!QDir().mkpath(watchRoot)) return fail(QString("could not create synthetic watch folder"));
    controller.setEnabled(false);
    controller.setFolder(QString());
    controller.setFolder(QDir(watchRoot).absolutePath());
    controller.setEnabled(true);
    if (controller.queuedCount() != 0) return fail(QString("watch baseline enqueued existing stacks"));
    const QString stackDir = rootDir.filePath(QString("stack_a"));
    const QString rasterDir = rootDir.filePath(QString("stack_raster"));
    if (!QDir().mkpath(stackDir) || !QDir().mkpath(rasterDir)) {
        return fail(QString("could not create synthetic stack subfolders"));
    }
    if (!QFile::copy(sourceTiffs.at(0), QDir(stackDir).filePath(QString("a.tif")))
            || !QFile::copy(sourceTiffs.at(1), QDir(stackDir).filePath(QString("b.tif")))) {
        return fail(QString("could not seed synthetic TIFF stack subfolder"));
    }
    if (!QFile::copy(sourceTiffs.at(0), rootDir.filePath(QString("flat_1.tif")))
            || !QFile::copy(sourceTiffs.at(1), rootDir.filePath(QString("flat_2.tif")))) {
        return fail(QString("could not seed synthetic direct TIFF files"));
    }
    if (!writeRaster(QDir(rasterDir).filePath(QString("r01.png")), 0)
            || !writeRaster(QDir(rasterDir).filePath(QString("r02.jpg")), 1)
            || !writeRaster(QDir(rasterDir).filePath(QString("r03.png")), 2)
            || !QFile::copy(QDir(rasterDir).filePath(QString("r01.png")),
                            QDir(rasterDir).filePath(QString("r01_fused.png")))
            || !writeRaster(rootDir.filePath(QString("flat_3.png")), 3)
            || !writeRaster(rootDir.filePath(QString("flat_4.jpg")), 4)) {
        return fail(QString("could not seed synthetic raster watch files"));
    }

    const QList<WatchCandidate> settling = scan_watch_folder(rootDir.absolutePath(), 60000).candidates;
    if (!settling.isEmpty()) return fail(QString("fresh watch files bypassed settle-time filter"));

    const WatchScanResult scan = scan_watch_folder(rootDir.absolutePath(), 0);
    if (!scan.error.isEmpty()) return fail(QString("direct watch scan failed: %1").arg(scan.error));
    QStringList rasterInputs;
    QStringList flatInputs;
    for (const WatchCandidate& candidate : scan.candidates) {
        if (candidate.name == QStringLiteral("stack_raster") || candidate.name == QStringLiteral("stack_a")) {
            if (candidate.name == QStringLiteral("stack_raster")) rasterInputs = candidate.inputs;
        } else if (candidate.name == rootDir.dirName()) {
            flatInputs = candidate.inputs;
        }
    }
    const QStringList expectedRaster = {
        QDir(rasterDir).filePath(QStringLiteral("r01.png")),
        QDir(rasterDir).filePath(QStringLiteral("r02.jpg")),
        QDir(rasterDir).filePath(QStringLiteral("r03.png")),
    };
    if (rasterInputs != expectedRaster) {
        return fail(QString("raster child stack grouping/natural order/derived filter mismatch"));
    }
    if (flatInputs.size() != 4
            || QFileInfo(flatInputs.at(0)).fileName() != QStringLiteral("flat_1.tif")
            || QFileInfo(flatInputs.at(1)).fileName() != QStringLiteral("flat_2.tif")
            || QFileInfo(flatInputs.at(2)).fileName() != QStringLiteral("flat_3.png")
            || QFileInfo(flatInputs.at(3)).fileName() != QStringLiteral("flat_4.jpg")) {
        return fail(QString("flat TIFF+raster natural grouping mismatch"));
    }

    if (!controller.scanNow()) {
        return fail(QString("manual watch scan failed: %1").arg(controller.lastError()));
    }
    if (controller.queuedCount() != 3) {
        return fail(QString("expected 3 watched stacks (TIFF folder, flat mixed, raster folder), got %1")
                        .arg(controller.queuedCount()));
    }
    if (hooks.verifyQueued && !hooks.verifyQueued()) {
        return fail(QString("watched stacks were not queued into the batch queue"));
    }
    if (!controller.scanNow()) return fail(QString("second manual watch scan failed"));
    if (controller.queuedCount() != 3) {
        return fail(QString("duplicate watched stacks were enqueued"));
    }

    of_fuse_options_t fuse{};
    if (of_fuse_options_init_defaults(&fuse) != OF_STATUS_OK) {
        return fail(QString("watch batch fuse defaults failed"));
    }
    BatchJob job = batch_job_snapshot(
        rasterInputs, 1, 90, false, 0, 0, 0, 0, fuse);
    const QString batchPath = rootDir.filePath(QStringLiteral("stack_raster_fused_out.png"));
    job.outputPath = batchPath;
    int batchState = -1;
    QString batchMessage;
    BatchWorker worker(QList<BatchJob>() << job);
    QObject::connect(&worker, &BatchWorker::jobFinished, &controller,
                     [&batchState, &batchMessage](int, int state, const QString& message, double) {
                         batchState = state;
                         batchMessage = message;
                     });
    worker.start();
    QElapsedTimer timer;
    timer.start();
    while (worker.isRunning() && timer.elapsed() < 30000) QCoreApplication::processEvents();
    worker.wait(1000);
    if (worker.isRunning()) {
        worker.requestCancel();
        worker.wait(30000);
    }
    QCoreApplication::processEvents();
    if (batchState != static_cast<int>(BatchJobState::Completed)
            || !QFileInfo::exists(batchPath)) {
        return fail(QString("watched raster batch render failed: ") + batchMessage);
    }
    const QImage batchImage = QImageReader(batchPath).read();
    if (batchImage.isNull() || batchImage.size() != QSize(48, 36)) {
        return fail(QString("watched raster batch render output was invalid"));
    }

    if (hooks.saveReload) {
        hooks.saveReload();
        if (!controller.isEnabled()
                || QDir::cleanPath(controller.folder()) != QDir::cleanPath(QDir(watchRoot).absolutePath())) {
            return fail(QString("watch folder state did not roundtrip through settings"));
        }
    }
    cleanup();
    return true;
}

}  // namespace openfocus::native_gui
