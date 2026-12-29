#include "native_gui_batch.hpp"

#include <QChar>
#include <QCoreApplication>

#include <cmath>
#include <cstdio>

using namespace openfocus::native_gui;

namespace {

int fail(const char* message) {
    std::fprintf(stderr, "batch-test: %s\n", message);
    return 1;
}

BatchJob make_job(const QString& label, BatchJobState status) {
    BatchJob job;
    job.label = label;
    job.status = status;
    return job;
}

bool near(double a, double b) {
    return std::fabs(a - b) <= 1e-6;
}

}  // namespace

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);

    const QString sep = QStringLiteral(" ") + QChar(0x00b7) + QStringLiteral(" ");
    const QString dash = QString(QChar(0x2014));

    if (!format_batch_eta_suffix(0, 3, 1000).isEmpty()
            || !format_batch_eta_suffix(2, 2, 1000).isEmpty()
            || !format_batch_eta_suffix(1, 2, -1).isEmpty()) {
        return fail("eta suffix should be empty for zero done, zero remaining, or negative elapsed");
    }
    const QString etaShort = format_batch_eta_suffix(1, 3, 5000);
    if (etaShort != sep + QStringLiteral("00:05 / ~00:10")) {
        return fail("sub-hour eta suffix mismatch");
    }
    const QString etaLong = format_batch_eta_suffix(1, 2, 3605000);
    if (etaLong != sep + QStringLiteral("1:00:05 / ~1:00:05")) {
        return fail("hour-plus eta suffix mismatch");
    }

    if (format_batch_started_status(0, 3, QStringLiteral("Stack A"), etaShort)
            != QStringLiteral("Batch 1/3") + sep + QStringLiteral("Stack A") + etaShort) {
        return fail("started status mismatch");
    }
    if (format_batch_progress_status(0, 2, QStringLiteral("Stack A"), 5, 10,
                                     QStringLiteral("Rendering"), etaShort)
            != QStringLiteral("Batch 1/2") + sep + QStringLiteral("Stack A") + sep
                + QStringLiteral("5/10") + sep + QStringLiteral("Rendering") + etaShort) {
        return fail("progress status mismatch");
    }

    if (format_batch_finished_summary(3, 0, false)
                != QStringLiteral("Batch finished ") + dash + QStringLiteral(" 3 job(s) exported")
            || format_batch_finished_summary(3, 2, false)
                != QStringLiteral("Batch finished ") + dash + QStringLiteral(" 3 done, 2 failed")
            || format_batch_finished_summary(2, 0, true)
                != QStringLiteral("Batch cancelled ") + dash + QStringLiteral(" 2 done, 0 failed")) {
        return fail("finished summary mismatch");
    }

    if (format_watch_scan_status(2, QStringLiteral("scanned 3 stacks"), false)
                != QStringLiteral("Watch: scanned 3 stacks")
            || format_watch_scan_status(2, QString(), false)
                != QStringLiteral("Watch queued 2 stack(s) ") + dash
                    + QStringLiteral(" press Run Batch to render")
            || format_watch_scan_status(0, QString(), true)
                != QStringLiteral("Watch scan: no new stacks")
            || !format_watch_scan_status(0, QString(), false).isEmpty()) {
        return fail("watch scan status mismatch");
    }

    QList<BatchJob> jobs;
    BatchJob queued = make_job(QStringLiteral("Stack A"), BatchJobState::Failed);
    queued.message = QStringLiteral("old error");
    queued.elapsedMs = 12.5;
    queued.currentFrame = 3;
    queued.totalFrames = 8;
    jobs.append(queued);
    reset_batch_jobs(jobs);
    if (jobs.size() != 1 || jobs[0].label != QStringLiteral("Stack A")
            || jobs[0].status != BatchJobState::Queued || !jobs[0].message.isEmpty()
            || jobs[0].elapsedMs != 0.0 || jobs[0].currentFrame != 0
            || jobs[0].totalFrames != 0) {
        return fail("reset_batch_jobs mismatch");
    }

    BatchJob started = make_job(QStringLiteral("Stack B"), BatchJobState::Failed);
    started.message = QStringLiteral("stale");
    started.currentFrame = 4;
    started.totalFrames = 9;
    batch_apply_job_started(started);
    if (started.status != BatchJobState::Running || !started.message.isEmpty()
            || started.currentFrame != 0 || started.totalFrames != 0) {
        return fail("batch_apply_job_started mismatch");
    }
    batch_apply_job_progress(started, 4, 10);
    if (started.currentFrame != 4 || started.totalFrames != 10) {
        return fail("batch_apply_job_progress mismatch");
    }

    BatchJob clampedLow = make_job(QStringLiteral("Stack C"), BatchJobState::Running);
    clampedLow.currentFrame = 4;
    clampedLow.totalFrames = 10;
    batch_apply_job_finished(clampedLow, -5, QStringLiteral("low"), 1.5);
    if (clampedLow.status != BatchJobState::Queued || clampedLow.message != QStringLiteral("low")
            || !near(clampedLow.elapsedMs, 1.5) || clampedLow.currentFrame != 4) {
        return fail("batch_apply_job_finished low clamp mismatch");
    }
    batch_apply_job_finished(clampedLow, 999, QStringLiteral("high"), 2.5);
    if (clampedLow.status != BatchJobState::Cancelled || !near(clampedLow.elapsedMs, 2.5)) {
        return fail("batch_apply_job_finished high clamp mismatch");
    }

    BatchJob failed = make_job(QStringLiteral("Stack D"), BatchJobState::Running);
    failed.currentFrame = 4;
    failed.totalFrames = 10;
    batch_apply_job_finished(failed, static_cast<int>(BatchJobState::Failed),
                             QStringLiteral("boom"), 3.5);
    if (failed.status != BatchJobState::Failed || failed.currentFrame != 4
            || failed.message != QStringLiteral("boom") || !near(failed.elapsedMs, 3.5)) {
        return fail("batch_apply_job_finished failed mismatch");
    }

    BatchJob completed = make_job(QStringLiteral("Stack E"), BatchJobState::Running);
    completed.currentFrame = 4;
    completed.totalFrames = 10;
    batch_apply_job_finished(completed, static_cast<int>(BatchJobState::Completed),
                             QStringLiteral("ok"), 4.5);
    if (completed.status != BatchJobState::Completed || completed.currentFrame != 10
            || completed.totalFrames != 10 || completed.message != QStringLiteral("ok")
            || !near(completed.elapsedMs, 4.5)) {
        return fail("batch_apply_job_finished completed sync mismatch");
    }
    BatchJob completedNoFrames = make_job(QStringLiteral("Stack F"), BatchJobState::Running);
    batch_apply_job_finished(completedNoFrames, static_cast<int>(BatchJobState::Completed),
                             QString(), 0.5);
    if (completedNoFrames.status != BatchJobState::Completed
            || completedNoFrames.currentFrame != 0) {
        return fail("batch_apply_job_finished completed without frames mismatch");
    }

    jobs.clear();
    BatchJob done = make_job(QStringLiteral("A"), BatchJobState::Completed);
    done.elapsedMs = 1000.5;
    BatchJob failedWithMessage = make_job(QStringLiteral("B"), BatchJobState::Failed);
    failedWithMessage.message = QStringLiteral("disk full");
    failedWithMessage.elapsedMs = 250.25;
    BatchJob failedWithoutMessage = make_job(QStringLiteral("C"), BatchJobState::Failed);
    failedWithoutMessage.elapsedMs = 50.0;
    BatchJob cancelled = make_job(QStringLiteral("D"), BatchJobState::Cancelled);
    cancelled.elapsedMs = 10.0;
    jobs << done << failedWithMessage << failedWithoutMessage << cancelled;

    const BatchFinishedReport report = batch_finished_report(jobs);
    if (!near(report.totalMs, 1310.75)
            || report.details != QStringLiteral("B: disk full\n")) {
        return fail("batch_finished_report mismatch");
    }

    return 0;
}
