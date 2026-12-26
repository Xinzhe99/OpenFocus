#pragma once

#include <QList>
#include <QObject>
#include <QSet>
#include <QString>
#include <QStringList>

#include <functional>

class QFileSystemWatcher;
class QTimer;
class QWidget;

namespace openfocus::native_gui {

struct WatchCandidate {
    QString key;
    QString name;
    QStringList inputs;
};

struct WatchScanResult {
    QList<WatchCandidate> candidates;
    QStringList watchedDirs;
    QString error;
};

// Scans one folder level: direct TIFF/raster files grouped as one flat stack,
// plus each direct stack subfolder containing at least two TIFF/raster frames.
// Derived *_fused
// outputs, hidden/temp files, symlinks, empty files, and files newer than
// min_file_age_ms are ignored. Keys are stable/case-normalized on Windows.
WatchScanResult scan_watch_folder(const QString& folder, qint64 min_file_age_ms = 0);

QString choose_watch_folder(QWidget* parent, const QString& startDir);

class WatchFolderController final : public QObject {
    Q_OBJECT
public:
    using EnqueueHandler = std::function<bool(const WatchCandidate&)>;

    explicit WatchFolderController(QObject* parent = nullptr);
    ~WatchFolderController() override;

    void setEnqueueHandler(EnqueueHandler handler);
    void setFolder(const QString& folder);
    QString folder() const { return m_folder; }
    void setEnabled(bool enabled);
    bool isEnabled() const { return m_enabled; }
    bool scanNow();
    int queuedCount() const { return m_queuedCount; }
    QString statusText() const;
    QString lastError() const { return m_lastError; }
    void shutdown();

signals:
    void stateChanged();
    void scanCompleted(int enqueued, int total, const QString& error, bool manual);

private:
    void scheduleScan();
    void runScan(bool manual);
    bool seedBaseline();
    void refreshWatchers(const QStringList& dirs);
    void startTimers();
    void stopTimers();

    EnqueueHandler m_handler;
    QString m_folder;
    bool m_enabled = false;
    bool m_scanning = false;
    int m_queuedCount = 0;
    QString m_lastError;
    QSet<QString> m_seen;
    QStringList m_watchedDirs;
    QFileSystemWatcher* m_watcher = nullptr;
    QTimer* m_debounce = nullptr;
    QTimer* m_poll = nullptr;
};

struct WatchSmokeHooks {
    std::function<bool()> verifyQueued;
    std::function<void()> saveReload;
};

// Synthetic watch-folder smoke check: creates a temporary watch root beside
// sourceTiffs[0], enables watching, seeds TIFF and raster stack subfolders plus
// direct TIFF/raster files, verifies settle-time/derived filtering and manual
// Scan Now enqueueing three stacks once without duplicates, and renders the
// watched raster stack through BatchWorker. Cleans all synthetic state.
bool run_watch_smoke(
    WatchFolderController& controller,
    const QStringList& sourceTiffs,
    const WatchSmokeHooks& hooks,
    QString* error);

}  // namespace openfocus::native_gui
