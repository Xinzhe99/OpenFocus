#pragma once

#include <QDialog>
#include <QList>
#include <QString>
#include <QStringList>
#include <QThread>

#include <atomic>
#include <functional>

class QCheckBox;
class QLabel;
class QLineEdit;
class QListWidget;
class QPushButton;

#include "native_gui_annotation.hpp"
#include "native_gui_brush.hpp"
#include "native_gui_exclude.hpp"
#include "native_gui_labels.hpp"
#include "native_gui_scalebar.hpp"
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
    QList<int> inputPages;  // Parallel TIFF page indices when inputs are an expanded stack.
    QString outputPath;
    int format = 0;  // Matches the GUI export-format selector: 0 tif, 1 png, 2 jpg, 3 bmp, 4 webp.
    int quality = 90;
    bool cropActive = false;
    int cropX = 0;
    int cropY = 0;
    int cropW = 0;
    int cropH = 0;
    of_fuse_options_t fuse{};
    of_tone_settings_t tone{};
    AnnotationSettings annotation;
    ScaleBarSettings scalebar;
    BrushSettings brush;
    LabelsSettings labels;
    double outputCalibrationUmPerPixel = 0.0;
    QString filenameTemplate;
    QList<int> excludedFrames;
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
    const QList<BatchJob>& pending,
    const QString& filenameTemplate = QString(),
    const of_fuse_options_t& fuse = of_fuse_options_t{},
    const QList<int>& excludedFrames = QList<int>());

BatchJob batch_job_snapshot(
    const QStringList& inputs,
    int format,
    int quality,
    bool cropActive,
    int cropX,
    int cropY,
    int cropW,
    int cropH,
    const of_fuse_options_t& fuse,
    const of_tone_settings_t& tone = of_tone_settings_t{},
    const AnnotationSettings& annotation = AnnotationSettings{},
    const ScaleBarSettings& scalebar = ScaleBarSettings{},
    const BrushSettings& brush = BrushSettings{},
    const QList<int>& excludedFrames = QList<int>(),
    const LabelsSettings& labels = LabelsSettings{},
    double outputCalibrationUmPerPixel = 0.0,
    const QString& filenameTemplate = QString(),
    const QList<int>& inputPages = QList<int>());

QString batch_input_summary(const QStringList& inputs);

bool batch_jobs_queued(const QList<BatchJob>& jobs, int expectedCount);

QString format_batch_eta_suffix(int doneCount, int totalCount, qint64 elapsedMs);
QString format_batch_started_status(int index, int total, const QString& label, const QString& etaSuffix);
QString format_batch_progress_status(int index, int total, const QString& label, int current, int totalFrames, const QString& stage, const QString& etaSuffix);
QString format_batch_finished_summary(int completedCount, int failedCount, bool cancelled);
QString format_watch_scan_status(int enqueued, const QString& message, bool manual);

void reset_batch_jobs(QList<BatchJob>& jobs);
void batch_apply_job_started(BatchJob& job);
void batch_apply_job_progress(BatchJob& job, int currentFrame, int totalFrames);
void batch_apply_job_finished(BatchJob& job, int jobState, const QString& message, double elapsedMs);

struct BatchFinishedReport {
    double totalMs = 0.0;
    QString details;
};

BatchFinishedReport batch_finished_report(const QList<BatchJob>& jobs);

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
        std::function<void()> chooseWatchFolder;
        std::function<void()> clearWatchFolder;
        std::function<void(bool)> watchToggled;
        std::function<void()> scanWatch;
        std::function<void(const QString&)> filenameTemplateChanged;
        std::function<void()> resetFilenameTemplate;
    };

    explicit BatchQueueDialog(QWidget* parent = nullptr);

    void setCallbacks(Callbacks callbacks);
    void refresh(const QList<BatchJob>& jobs);
    void updateItem(int index, const QList<BatchJob>& jobs);
    void updateState(bool active, bool hasStack, const QList<BatchJob>& jobs, const QString& outputDir);
    void setWatchState(const QString& folder, bool enabled, const QString& status);
    void setFilenameTemplate(const QString& filenameTemplate, const QString& preview);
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
    QLabel* m_watchFolderLabel = nullptr;
    QLabel* m_watchStatusLabel = nullptr;
    QCheckBox* m_watchCheck = nullptr;
    QPushButton* m_watchChooseButton = nullptr;
    QPushButton* m_watchClearButton = nullptr;
    QPushButton* m_watchScanButton = nullptr;
    QLineEdit* m_templateEdit = nullptr;
    QLabel* m_templatePreview = nullptr;
    QPushButton* m_templateResetButton = nullptr;
};

bool run_batch_filename_smoke_or_exit(
    const QStringList& inputs,
    const QString& basePath);

}  // namespace openfocus::native_gui
