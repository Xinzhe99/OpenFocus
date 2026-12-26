#pragma once

#include <QDialog>
#include <QList>
#include <QString>
#include <QStringList>
#include <QThread>

#include <atomic>
#include <functional>

class QLabel;
class QListWidget;
class QPushButton;

#include "openfocus_c_api.h"

namespace openfocus::native_gui {

enum class BatchJobState {
    Queued = 0,
    Running = 1,
    Completed = 2,
    Failed = 3,
    Cancelled = 4,
};

// Immutable input/options snapshot plus mutable execution status for one queued
// stack render/export job.  Jobs run sequentially on a private NativeSession.
struct BatchJob {
    QString label;
    QStringList inputs;
    QString outputPath;
    int format = 0;  // Matches the GUI export-format selector: 0 tif, 1 png, 2 jpg, 3 bmp, 4 webp.
    int quality = 90;
    bool cropActive = false;
    int cropX = 0;
    int cropY = 0;
    int cropW = 0;
    int cropH = 0;
    of_fuse_options_t fuse{};
    BatchJobState status = BatchJobState::Queued;
    QString message;
    double elapsedMs = 0.0;
    int currentFrame = 0;
    int totalFrames = 0;
};

QString batch_format_suffix(int format);

// Builds an auto-named output path next to the inputs (or inside outputDir when
// set), appending a numeric suffix when the file or a queued job already uses it.
QString batch_default_output_path(
    const QStringList& inputs,
    const QString& outputDir,
    int format,
    const QList<BatchJob>& pending);

class BatchWorker final : public QThread {
    Q_OBJECT
public:
    explicit BatchWorker(QList<BatchJob> jobs, QObject* parent = nullptr);

    void requestCancel() noexcept;

signals:
    void jobStarted(int index);
    void jobProgress(int index, int currentFrame, int totalFrames, const QString& stage);
    void jobFinished(int index, int state, const QString& message, double elapsedMs);
    void batchFinished(bool allCompleted, int completedCount, int failedCount, bool cancelled);

protected:
    void run() override;

private:
    QList<BatchJob> m_jobs;
    std::atomic<bool> m_cancel{false};
};

class BatchQueueDialog final : public QDialog {
public:
    struct Callbacks {
        std::function<void()> addStack;
        std::function<void()> addFolder;
        std::function<void()> remove;
        std::function<void()> clear;
        std::function<void()> chooseOutput;
        std::function<void()> defaultOutput;
        std::function<void()> run;
        std::function<void()> cancel;
    };

    explicit BatchQueueDialog(QWidget* parent = nullptr);

    void setCallbacks(Callbacks callbacks);
    void refresh(const QList<BatchJob>& jobs);
    void updateItem(int index, const QList<BatchJob>& jobs);
    void updateState(bool active, bool hasStack, const QList<BatchJob>& jobs, const QString& outputDir);
    void setCancelEnabled(bool enabled);
    int currentRow() const;

private:
    Callbacks m_callbacks;
    bool m_active = false;
    QLabel* m_outputLabel = nullptr;
    QListWidget* m_list = nullptr;
    QPushButton* m_addStackButton = nullptr;
    QPushButton* m_addFolderButton = nullptr;
    QPushButton* m_removeButton = nullptr;
    QPushButton* m_clearButton = nullptr;
    QPushButton* m_outputButton = nullptr;
    QPushButton* m_defaultOutputButton = nullptr;
    QPushButton* m_runButton = nullptr;
    QPushButton* m_cancelButton = nullptr;
};

}  // namespace openfocus::native_gui
