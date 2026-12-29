#include "native_gui_batch.hpp"

#include "native_gui_filename_template.hpp"
#include "native_gui_rasters.hpp"
#include "native_gui_support.hpp"

#include <QCheckBox>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QImageReader>
#include <QLineEdit>
#include <QFontMetrics>
#include <QHBoxLayout>
#include <QImage>
#include <QImageWriter>
#include <QLabel>
#include <QListWidget>
#include <QPushButton>
#include <QSaveFile>
#include <QSignalBlocker>
#include <QSizePolicy>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace openfocus::native_gui {

namespace {

QString batch_method_token(int method) {
    switch (method) {
        case 0: return QStringLiteral("openfocus_a");
        case 1: return QStringLiteral("openfocus_b");
        case 2: return QStringLiteral("openfocus_c");
        default: return QStringLiteral("openfocus_b");
    }
}

QString batch_align_token(int alignMode) {
    switch (alignMode) {
        case 1: return QStringLiteral("ecc");
        case 2: return QStringLiteral("openfocus");
        default: return QStringLiteral("none");
    }
}

FilenameTemplateContext batch_filename_context(
        const QStringList& inputs,
        const of_fuse_options_t& fuse,
        const QList<int>& excludedFrames) {
    FilenameTemplateContext context;
    QStringList resolved;
    QString error;
    if (!resolve_stack_frames(inputs, &resolved, &error) || resolved.isEmpty()) {
        resolved = inputs;
    }
    QStringList included;
    if (!included_paths_for_exclusions(resolved, excludedFrames, &included, &error)
            || included.isEmpty()) {
        included = resolved;
    }
    context.sourceFiles = included;
    if (!inputs.isEmpty()) {
        const QFileInfo firstInput(inputs.first());
        context.folder = firstInput.isDir() ? firstInput.fileName()
                                             : firstInput.dir().dirName();
    }
    if (context.folder.isEmpty() && !included.isEmpty()) {
        context.folder = QFileInfo(included.first()).dir().dirName();
    }
    context.frames = static_cast<int>(included.size());
    context.method = batch_method_token(fuse.method);
    context.align = batch_align_token(fuse.align_mode);
    context.radius = fuse.radius;
    context.hasRadius = fuse.radius > 0;
    context.smoothing = fuse.smoothing;
    context.hasSmoothing = fuse.struct_size != 0u || fuse.smoothing != 0.0;
    if (!included.isEmpty()) {
        const QString firstPath = included.first();
        const QString suffix = QFileInfo(firstPath).suffix().toLower();
        if (suffix == QStringLiteral("tif") || suffix == QStringLiteral("tiff")) {
            of_tiff_info_t info{};
            const QByteArray utf8 = QFileInfo(firstPath).absoluteFilePath().toUtf8();
            if (of_inspect_tiff(utf8.constData(), &info) == OF_STATUS_OK) {
                context.width = static_cast<int>(info.width);
                context.height = static_cast<int>(info.height);
            }
        } else {
            QImageReader reader(firstPath);
            const QSize size = reader.size();
            if (size.isValid()) {
                context.width = size.width();
                context.height = size.height();
            }
        }
    }
    return context;
}

}  // namespace

QString batch_default_output_path(
    const QStringList& inputs,
    const QString& outputDir,
    int format,
    const QList<BatchJob>& pending,
    const QString& filenameTemplate,
    const of_fuse_options_t& fuse,
    const QList<int>& excludedFrames) {
    if (inputs.isEmpty()) return {};
    const QFileInfo first(inputs.first());
    const QString base = first.isDir() ? first.fileName() : first.completeBaseName();
    const QString stem = base.isEmpty() ? QString("stack") : base;
    const QString dir = outputDir.isEmpty() ? first.absolutePath() : QDir(outputDir).absolutePath();
    const QString ext = output_format_suffix(format);
    const QDir host(dir);
#ifdef Q_OS_WIN
    const Qt::CaseSensitivity pathCase = Qt::CaseInsensitive;
#else
    const Qt::CaseSensitivity pathCase = Qt::CaseSensitive;
#endif
    auto taken = [&](const QString& path) {
        if (QFileInfo::exists(path)) return true;
        for (const BatchJob& job : pending) {
            if (job.outputPath.compare(path, pathCase) == 0) return true;
        }
        return false;
    };
    const QString fallbackStem = QStringLiteral("%1_fused").arg(stem);
    const QString stemBase = filenameTemplate.trimmed().isEmpty()
        ? fallbackStem
        : format_output_filename(filenameTemplate,
                                batch_filename_context(inputs, fuse, excludedFrames),
                                fallbackStem);
    QString candidate = host.filePath(QString("%1.%2").arg(stemBase, ext));
    for (int suffix = 2; taken(candidate); ++suffix) {
        candidate = host.filePath(QString("%1_%2.%3").arg(stemBase).arg(suffix).arg(ext));
    }
    return candidate;
}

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
    const of_tone_settings_t& tone,
    const AnnotationSettings& annotation,
    const ScaleBarSettings& scalebar,
    const BrushSettings& brush,
    const QList<int>& excludedFrames,
    const LabelsSettings& labels,
    double outputCalibrationUmPerPixel,
    const QString& filenameTemplate,
    const QList<int>& inputPages) {
    BatchJob job;
    job.inputs = inputs;
    job.inputPages = inputPages;
    job.format = format;
    job.quality = quality;
    job.cropActive = cropActive;
    job.cropX = cropX;
    job.cropY = cropY;
    job.cropW = cropW;
    job.cropH = cropH;
    job.fuse = fuse;
    job.tone = tone;
    job.annotation = annotation;
    job.scalebar = scalebar;
    job.brush = brush;
    job.labels = labels;
    job.filenameTemplate = filenameTemplate;
    job.outputCalibrationUmPerPixel = std::isfinite(outputCalibrationUmPerPixel)
            && outputCalibrationUmPerPixel >= 1e-4 && outputCalibrationUmPerPixel <= 1e3
        ? outputCalibrationUmPerPixel : 0.0;
    job.excludedFrames = excludedFrames;
    return job;
}

QString batch_input_summary(const QStringList& inputs) {
    if (inputs.isEmpty()) return QString();
    const QFileInfo first(inputs.first());
    if (inputs.size() == 1) {
        return first.isDir() ? QString("Folder %1").arg(first.fileName()) : first.fileName();
    }
    return QString("%1 +%2").arg(first.fileName()).arg(inputs.size() - 1);
}

bool run_batch_filename_smoke_or_exit(
        const QStringList& inputs,
        const QString& basePath) {
    auto fail = [&](const QString& message) {
        std::fprintf(stderr, "smoke: batch filename failed: %s\n", message.toUtf8().constData());
        QCoreApplication::exit(2);
        return false;
    };
    if (inputs.isEmpty()) return fail(QStringLiteral("inputs unavailable"));
    const QString dir = basePath + QStringLiteral(".dir");
    QDir(dir).removeRecursively();
    if (!QDir().mkpath(dir)) return fail(QStringLiteral("cannot create smoke directory"));

    FilenameTemplateContext context;
    context.sourceFiles = {QStringLiteral("/tmp/IMG_0001.JPG"), QStringLiteral("/tmp/IMG_0015.JPG")};
    context.folder = QStringLiteral("/tmp/Specimen_01");
    context.method = QStringLiteral("openfocus_b");
    context.align = QStringLiteral("ecc");
    context.frames = 15;
    context.date = QStringLiteral("20261015");
    context.time = QStringLiteral("120000");
    context.width = 4000;
    context.height = 3000;
    context.radius = 8;
    context.hasRadius = true;
    context.smoothing = 4.0;
    context.hasSmoothing = true;
    if (format_output_filename(QStringLiteral("[FIRST_FILE]_[LAST_FILE]_[FRAMES]_[WIDTH]x[HEIGHT].png"),
                               context, QStringLiteral("fb"))
                != QStringLiteral("IMG_0001_IMG_0015_15_4000x3000")
            || format_output_filename(
                   QStringLiteral("[DATE]_[TIME]_[METHOD]_[ALIGN]_[FOLDER]_[RADIUS]_[SMOOTHING]_[PARAMS]"),
                   context, QStringLiteral("fb"))
                != QStringLiteral("20261015_120000_openfocus_b_ecc_Specimen_01_8_4_R8_S4")
            || format_output_filename(QStringLiteral("A[UNKNOWN]B"), context, QStringLiteral("fb"))
                != QStringLiteral("AB")
            || format_output_filename(QStringLiteral("  ...?  "), context, QStringLiteral("fb"))
                != QStringLiteral("fb")) {
        return fail(QStringLiteral("token expansion or unknown-token handling mismatch"));
    }
    if (sanitize_filename_component(QStringLiteral("a<>:\"/\\\\|?*b..c__d--e - f. "))
                != QStringLiteral("a_b_c_d-e - f")
            || sanitize_filename_component(QStringLiteral(" CON ")) != QStringLiteral("CON_file")
            || sanitize_filename_component(QStringLiteral("NUL")) != QStringLiteral("NUL_file")
            || sanitize_filename_component(QStringLiteral("COM7")) != QStringLiteral("COM7_file")
            || sanitize_filename_component(QStringLiteral("LPT9")) != QStringLiteral("LPT9_file")
            || sanitize_filename_component(QString(200, QLatin1Char('a'))).size() != 180) {
        return fail(QStringLiteral("sanitization or Windows reserved-name handling mismatch"));
    }

    const QString stem = QFileInfo(inputs.first()).completeBaseName();
    const QString defaultPath = batch_default_output_path(inputs, dir, 0, QList<BatchJob>{});
    if (QFileInfo(defaultPath).fileName() != QStringLiteral("%1_fused.tif").arg(stem)) {
        return fail(QStringLiteral("empty template changed default _fused naming"));
    }
    BatchJob collisionSeed;
    collisionSeed.outputPath = defaultPath;
    const QString collisionPath = batch_default_output_path(
        inputs, dir, 0, QList<BatchJob>() << collisionSeed);
    if (QFileInfo(collisionPath).fileName() != QStringLiteral("%1_fused_2.tif").arg(stem)) {
        return fail(QStringLiteral("default collision suffix mismatch"));
    }

    of_fuse_options_t fuse{};
    if (of_fuse_options_init_defaults(&fuse) != OF_STATUS_OK) {
        return fail(QStringLiteral("fuse defaults failed"));
    }
    fuse.method = 1;
    fuse.radius = 8;
    fuse.smoothing = 4.0;
    fuse.align_mode = 0;
    const QString tpl = QStringLiteral("[FRAMES]_[METHOD]_[PARAMS]_[WIDTH]x[HEIGHT]");
    const FilenameTemplateContext inputContext = batch_filename_context(inputs, fuse, QList<int>());
    if (inputContext.frames != inputs.size() || inputContext.width <= 0 || inputContext.height <= 0) {
        return fail(QStringLiteral("batch template context inputs/chunks unavailable"));
    }
    const QString expectedStem = QStringLiteral("%1_openfocus_b_R8_S4_%2x%3")
        .arg(inputContext.frames).arg(inputContext.width).arg(inputContext.height);
    const QString customPath = batch_default_output_path(
        inputs, dir, 0, QList<BatchJob>{}, tpl, fuse);
    if (QFileInfo(customPath).fileName() != expectedStem + QStringLiteral(".tif")) {
        return fail(QStringLiteral("custom template path mismatch: %1")
                        .arg(QFileInfo(customPath).fileName()));
    }
    BatchJob pendingJob;
    pendingJob.outputPath = customPath;
    const QString customCollision = batch_default_output_path(
        inputs, dir, 0, QList<BatchJob>() << pendingJob, tpl, fuse);
    if (QFileInfo(customCollision).fileName() != expectedStem + QStringLiteral("_2.tif")) {
        return fail(QStringLiteral("custom template collision suffix mismatch"));
    }

    BatchJob job = batch_job_snapshot(
        inputs, 0, 90, false, 0, 0, 0, 0, fuse, of_tone_settings_t{},
        default_annotation_settings(), default_scalebar_settings(), BrushSettings{},
        QList<int>(), default_labels_settings(), 0.0, tpl);
    job.outputPath = customPath;
    if (job.filenameTemplate != tpl) return fail(QStringLiteral("batch snapshot template did not roundtrip"));
    int batchState = -1;
    BatchWorker worker(QList<BatchJob>() << job);
    QObject::connect(&worker, &BatchWorker::jobFinished, QCoreApplication::instance(),
                     [&batchState](int, int state, const QString&, double) { batchState = state; });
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
    const bool batchOk = batchState == static_cast<int>(BatchJobState::Completed)
        && QFileInfo::exists(customPath);
    QDir(dir).removeRecursively();
    if (!batchOk) return fail(QStringLiteral("templated batch output was not written"));
    return true;
}

bool batch_jobs_queued(const QList<BatchJob>& jobs, int expectedCount) {
    if (jobs.size() != expectedCount) return false;
    for (const BatchJob& job : jobs) {
        if (job.status != BatchJobState::Queued || job.outputPath.isEmpty() || job.inputs.isEmpty()) {
            return false;
        }
    }
    return true;
}

namespace {

using ProgressFn = std::function<void(int, int, const QString&)>;

BatchJobState runBatchJob(
    of_session_t* session,
    const BatchJob& job,
    const std::atomic<bool>& cancel,
    const ProgressFn& progress,
    QString* message,
    double* elapsedMs) {
    *elapsedMs = 0.0;
    auto fail = [&](const QString& text) {
        *message = text;
        return BatchJobState::Failed;
    };
    if (!session) return fail(QString("Native session unavailable."));
    if (job.inputs.isEmpty()) return fail(QString("Batch job has no input paths."));
    if (job.outputPath.trimmed().isEmpty()) return fail(QString("Batch job has no output path."));

    QStringList resolvedPaths;
    QString pathError;
    if (!resolve_stack_frames(job.inputs, &resolvedPaths, &pathError)) return fail(pathError);
    QStringList originalPaths;
    QList<int> originalPages;
    if (job.inputPages.size() == resolvedPaths.size()) {
        originalPaths = resolvedPaths;
        originalPages = job.inputPages;
    } else if (!expand_stack_pages(resolvedPaths, &originalPaths, &originalPages, &pathError)) {
        return fail(pathError);
    }
    QStringList includedPaths;
    if (!included_paths_for_exclusions(originalPaths, job.excludedFrames, &includedPaths, &pathError)) {
        return fail(pathError);
    }
    QList<int> includedPages;
    for (qsizetype i = 0; i < originalPaths.size(); ++i) {
        if (!is_excluded_frame(job.excludedFrames, static_cast<int>(i))) {
            includedPages.append(originalPages.value(i, 0));
        }
    }
    QString loadError;
    if (!load_session_stack_from_paths(session, includedPaths, &loadError, includedPages)) return fail(loadError);
    const int frameCount = of_session_frame_count(session);
    const AnnotationMacroContext macroContext =
        annotation_macro_context_for_files(includedPaths, frameCount, job.fuse.method);
    const AnnotationSettings annotation = resolved_annotation_settings(job.annotation, macroContext);
    const LabelsSettings resolvedLabels = resolved_labels_settings(job.labels, macroContext);
    if (frameCount < 2) {
        return fail(QString("Open at least two TIFF or raster frames (found %1).").arg(frameCount));
    }
    of_tiff_info_t info{};
    if (of_session_frame_info(session, 0, &info) != OF_STATUS_OK) {
        return fail(QString::fromUtf8(of_last_error_message()));
    }
    if (info.width == 0 || info.height == 0
            || info.width > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())
            || info.height > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        return fail(QString("Output dimensions are not supported by the native GUI."));
    }
    const qint64 fullW = static_cast<qint64>(info.width);
    const qint64 fullH = static_cast<qint64>(info.height);
    if (job.cropActive && (job.cropX < 0 || job.cropY < 0 || job.cropW <= 0 || job.cropH <= 0
            || static_cast<qint64>(job.cropX) + job.cropW > fullW
            || static_cast<qint64>(job.cropY) + job.cropH > fullH)) {
        return fail(QString("Crop ROI %1×%2 at %3,%4 is outside output %5×%6.")
            .arg(job.cropW).arg(job.cropH).arg(job.cropX).arg(job.cropY).arg(fullW).arg(fullH));
    }
    const bool cropped = job.cropActive && job.cropW > 0 && job.cropH > 0;
    QString qtFormat;
    switch (job.format) {
        case 0: case 1: break;
        case 2: qtFormat = QString("jpeg"); break;
        case 3: qtFormat = QString("bmp"); break;
        case 4: qtFormat = QString("webp"); break;
        case 5: break;
        default: return fail(QString("Unsupported batch export format."));
    }
    if (!qtFormat.isEmpty() && !QImageWriter::supportedImageFormats().contains(qtFormat.toUtf8())) {
        return fail(QString("Image format is not supported in this build: %1").arg(qtFormat));
    }
    if (cancel.load()) {
        *message = QString("Cancelled");
        return BatchJobState::Cancelled;
    }

    QElapsedTimer timer;
    timer.start();
    if (of_session_start_render(session, &job.fuse) != OF_STATUS_OK) {
        *elapsedMs = timer.elapsed();
        return fail(QString::fromUtf8(of_last_error_message()));
    }
    of_session_render_state_t state{};
    int lastFrame = -1;
    QString lastStage;
    qint64 lastEmit = -1000;
    for (;;) {
        if (cancel.load()) of_session_cancel_render(session);
        const of_status_t waitRc = of_session_wait_render(session, 30, &state);
        if (waitRc != OF_STATUS_OK) {
            *elapsedMs = timer.elapsed();
            return fail(QString::fromUtf8(of_last_error_message()));
        }
        if (state.state == OF_SESSION_STATE_COMPLETED || state.state == OF_SESSION_STATE_CANCELLED
                || state.state == OF_SESSION_STATE_FAILED || state.state == OF_SESSION_STATE_IDLE) {
            break;
        }
        if (progress) {
            const QString stage = QString::fromUtf8(state.stage);
            const qint64 now = timer.elapsed();
            if (state.current_frame != lastFrame || stage != lastStage || now - lastEmit >= 150) {
                progress(state.current_frame, state.total_frames, stage);
                lastFrame = state.current_frame;
                lastStage = stage;
                lastEmit = now;
            }
        }
    }
    if (state.state == OF_SESSION_STATE_CANCELLED) {
        *message = QString("Cancelled");
        *elapsedMs = timer.elapsed();
        return BatchJobState::Cancelled;
    }
    if (state.state == OF_SESSION_STATE_FAILED) {
        *elapsedMs = timer.elapsed();
        return fail(state.last_error[0] != '\0' ? QString::fromUtf8(state.last_error)
                                                : QString("Render failed."));
    }
    if (state.state != OF_SESSION_STATE_COMPLETED) {
        *elapsedMs = timer.elapsed();
        return fail(QString("Render ended unexpectedly (state %1).").arg(state.state));
    }

    if (job.tone.struct_size != 0u
            && of_session_set_tone_settings(session, &job.tone) != OF_STATUS_OK) {
        *elapsedMs = timer.elapsed();
        return fail(QString::fromUtf8(of_last_error_message()));
    }
    if (of_session_set_output_calibration_um(session, job.outputCalibrationUmPerPixel) != OF_STATUS_OK) {
        *elapsedMs = timer.elapsed();
        return fail(QString::fromUtf8(of_last_error_message()));
    }
    if (progress) progress(state.total_frames, state.total_frames, QString("Exporting"));
    const QString absolute = QFileInfo(job.outputPath).absoluteFilePath();
    if (!QDir().mkpath(QFileInfo(absolute).absolutePath())) {
        *elapsedMs = timer.elapsed();
        return fail(QString("Could not create output directory: %1")
            .arg(QFileInfo(absolute).absolutePath()));
    }
    const QByteArray utf8Path = absolute.toUtf8();
    if (!annotation_active(annotation) && !scalebar_active(job.scalebar)
            && !brush_active(job.brush) && !labels_active(resolvedLabels)
            && (job.format == 0 || job.format == 1)) {
        const of_status_t rc = job.format == 1
            ? (cropped
                ? of_session_export_output_region_png(
                    session, job.cropX, job.cropY, job.cropW, job.cropH, utf8Path.constData())
                : of_session_export_output_png(session, utf8Path.constData()))
            : (cropped
                ? of_session_export_output_region_tiff(
                    session, job.cropX, job.cropY, job.cropW, job.cropH, utf8Path.constData())
                : of_session_export_output_tiff(session, utf8Path.constData()));
        *elapsedMs = timer.elapsed();
        if (rc != OF_STATUS_OK) return fail(QString::fromUtf8(of_last_error_message()));
        return BatchJobState::Completed;
    }

    const int w = cropped ? job.cropW : static_cast<int>(info.width);
    const int h = cropped ? job.cropH : static_cast<int>(info.height);
    std::vector<uint8_t> bgra;
    try {
        bgra.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0u);
    } catch (const std::bad_alloc&) {
        *elapsedMs = timer.elapsed();
        return fail(QString("Out of memory rendering the full-resolution output."));
    } catch (...) {
        *elapsedMs = timer.elapsed();
        return fail(QString("Could not allocate the full-resolution output buffer."));
    }
    of_viewport_spec_t vp{};
    vp.struct_size = static_cast<uint32_t>(sizeof(vp));
    vp.interp = OF_INTERP_NEAREST;
    vp.src_x = cropped ? static_cast<double>(job.cropX) : 0.0;
    vp.src_y = cropped ? static_cast<double>(job.cropY) : 0.0;
    vp.zoom = 1.0;
    if (of_session_render_output_viewport_bgra(
            session, bgra.data(), w, h, static_cast<int64_t>(w) * 4, &vp, 0) != OF_STATUS_OK) {
        *elapsedMs = timer.elapsed();
        return fail(QString::fromUtf8(of_last_error_message()));
    }
    const QImage image(bgra.data(), w, h, w * 4, QImage::Format_ARGB32);
    if (image.isNull()) {
        *elapsedMs = timer.elapsed();
        return fail(QString("Could not render the full-resolution output image."));
    }
    if (annotation_active(annotation) || scalebar_active(job.scalebar)
            || brush_active(job.brush) || labels_active(resolvedLabels) || job.format == 5) {
        QString outFormat;
        switch (job.format) {
            case 0: outFormat = QString("tif"); break;
            case 1: outFormat = QString("png"); break;
            case 2: outFormat = QString("jpeg"); break;
            case 3: outFormat = QString("bmp"); break;
            case 4: outFormat = QString("webp"); break;
            case 5: outFormat = QString("psd"); break;
            default: return fail(QString("Unsupported batch export format."));
        }
        if (!write_annotated_image(apply_scalebar_overlay(
                apply_annotation_overlay(
                    apply_labels_overlay(apply_brush_overlay(image, job.brush), resolvedLabels),
                    annotation),
                job.scalebar), absolute, outFormat, job.quality,
                job.outputCalibrationUmPerPixel)) {
            *elapsedMs = timer.elapsed();
            return fail(QString("Could not write annotated output image."));
        }
        *elapsedMs = timer.elapsed();
        return BatchJobState::Completed;
    }
    QSaveFile file(absolute);
    if (!file.open(QIODevice::WriteOnly)) {
        *elapsedMs = timer.elapsed();
        return fail(file.errorString());
    }
    QImageWriter writer(&file, qtFormat.toUtf8());
    writer.setQuality(std::clamp(job.quality, 1, 100));
    if (!writer.write(image)) {
        *elapsedMs = timer.elapsed();
        return fail(writer.errorString());
    }
    if (!file.commit()) {
        *elapsedMs = timer.elapsed();
        return fail(file.errorString());
    }
    *elapsedMs = timer.elapsed();
    return BatchJobState::Completed;
}

}  // namespace

BatchWorker::BatchWorker(QList<BatchJob> jobs, QObject* parent)
    : QThread(parent), m_jobs(std::move(jobs)) {}

void BatchWorker::requestCancel() noexcept { m_cancel.store(true); }

void BatchWorker::run() {
    of_session_t* session = of_session_create();
    if (!session) {
        for (int i = 0; i < m_jobs.size(); ++i) {
            emit jobFinished(i, static_cast<int>(BatchJobState::Failed),
                             QString("Could not create the native session."), 0.0);
        }
        emit batchFinished(false, 0, m_jobs.size(), false);
        return;
    }
    int completed = 0;
    int failed = 0;
    bool cancelled = false;
    for (int i = 0; i < m_jobs.size(); ++i) {
        if (m_cancel.load()) {
            cancelled = true;
            emit jobFinished(i, static_cast<int>(BatchJobState::Cancelled),
                             QString("Cancelled"), 0.0);
            continue;
        }
        emit jobStarted(i);
        QString message;
        double elapsedMs = 0.0;
        const BatchJobState state = runBatchJob(
            session, m_jobs.at(i), m_cancel,
            [this, i](int current, int total, const QString& stage) {
                emit jobProgress(i, current, total, stage);
            },
            &message, &elapsedMs);
        if (state == BatchJobState::Completed) ++completed;
        else if (state == BatchJobState::Failed) ++failed;
        else cancelled = true;
        emit jobFinished(i, static_cast<int>(state), message, elapsedMs);
    }
    of_session_destroy(session);
    emit batchFinished(failed == 0 && !cancelled, completed, failed, cancelled);
}

namespace {

QString batchJobText(const BatchJob& job) {
    QString state;
    switch (job.status) {
        case BatchJobState::Queued: state = QString("Queued"); break;
        case BatchJobState::Running:
            state = job.totalFrames > 0
                ? QString("Rendering %1/%2").arg(job.currentFrame).arg(job.totalFrames)
                : QString("Rendering");
            break;
        case BatchJobState::Completed: state = QString("Done"); break;
        case BatchJobState::Failed: state = QString("Failed"); break;
        case BatchJobState::Cancelled: state = QString("Cancelled"); break;
    }
    return QString("%1 · %2").arg(state, job.label);
}

QString batchJobTooltip(const BatchJob& job) {
    QString tip = QString("Inputs:\n%1\nOutput:\n%2")
        .arg(job.inputs.join(QChar('\n')), job.outputPath);
    if (!job.message.isEmpty()) tip += QString("\n%1").arg(job.message);
    return tip;
}

}  // namespace

QString format_batch_eta_suffix(int doneCount, int totalCount, qint64 elapsedMs) {
    const int rem = totalCount - doneCount;
    if (elapsedMs < 0 || doneCount <= 0 || rem <= 0) return {};
    const double el = std::max(0.0, static_cast<double>(elapsedMs) / 1000.0);
    auto fmt = [](qint64 s) {
        return s >= 3600
            ? QString("%1:%2:%3").arg(s / 3600).arg((s % 3600) / 60, 2, 10, QChar('0')).arg(s % 60, 2, 10, QChar('0'))
            : QString("%1:%2").arg(s / 60, 2, 10, QChar('0')).arg(s % 60, 2, 10, QChar('0'));
    };
    return QString(" · %1 / ~%2").arg(fmt(static_cast<qint64>(el)),
        fmt(static_cast<qint64>(std::round(el * rem / doneCount))));
}

QString format_batch_started_status(int index, int total, const QString& label, const QString& etaSuffix) {
    return QString("Batch %1/%2 · %3%4").arg(index + 1).arg(total).arg(label, etaSuffix);
}

QString format_batch_progress_status(int index, int total, const QString& label, int current, int totalFrames, const QString& stage, const QString& etaSuffix) {
    return QString("Batch %1/%2 · %3 · %4/%5 · %6%7")
        .arg(index + 1).arg(total).arg(label)
        .arg(current).arg(totalFrames).arg(stage, etaSuffix);
}

QString format_batch_finished_summary(int completedCount, int failedCount, bool cancelled) {
    if (cancelled) {
        return QString("Batch cancelled — %1 done, %2 failed").arg(completedCount).arg(failedCount);
    }
    if (failedCount > 0) {
        return QString("Batch finished — %1 done, %2 failed").arg(completedCount).arg(failedCount);
    }
    return QString("Batch finished — %1 job(s) exported").arg(completedCount);
}

QString format_watch_scan_status(int enqueued, const QString& message, bool manual) {
    if (!message.isEmpty()) return QString("Watch: ") + message;
    if (enqueued > 0) return QString("Watch queued %1 stack(s) — press Run Batch to render").arg(enqueued);
    if (manual) return QString("Watch scan: no new stacks");
    return {};
}

void reset_batch_jobs(QList<BatchJob>& jobs) {
    for (BatchJob& job : jobs) {
        job.status = BatchJobState::Queued;
        job.message.clear();
        job.elapsedMs = 0.0;
        job.currentFrame = 0;
        job.totalFrames = 0;
    }
}

void batch_apply_job_started(BatchJob& job) {
    job.status = BatchJobState::Running;
    job.currentFrame = 0;
    job.totalFrames = 0;
    job.message.clear();
}

void batch_apply_job_progress(BatchJob& job, int currentFrame, int totalFrames) {
    job.currentFrame = currentFrame;
    job.totalFrames = totalFrames;
}

void batch_apply_job_finished(BatchJob& job, int jobState, const QString& message, double elapsedMs) {
    const int clamped = std::clamp(jobState,
        static_cast<int>(BatchJobState::Queued), static_cast<int>(BatchJobState::Cancelled));
    job.status = static_cast<BatchJobState>(clamped);
    job.message = message;
    job.elapsedMs = elapsedMs;
    if (job.status == BatchJobState::Completed && job.totalFrames > 0) {
        job.currentFrame = job.totalFrames;
    }
}

BatchFinishedReport batch_finished_report(const QList<BatchJob>& jobs) {
    BatchFinishedReport report;
    for (const BatchJob& job : jobs) {
        report.totalMs += job.elapsedMs;
        if (job.status == BatchJobState::Failed && !job.message.isEmpty()) {
            report.details += QString("%1: %2\n").arg(job.label, job.message);
        }
    }
    return report;
}

BatchQueueDialog::BatchQueueDialog(QWidget* parent) : QDialog(parent) {
    setWindowTitle(QString("Batch / Watch Queue"));
    resize(560, 430);
    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(10, 10, 10, 10);
    layout->setSpacing(8);
    auto* watchRow = new QHBoxLayout();
    m_watchChooseButton = new QPushButton(QString("Watch Folder..."), this);
    m_watchChooseButton->setToolTip("Choose a folder to monitor for new image stacks (flat TIFF/raster files or stack subfolders).");
    connect(m_watchChooseButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.chooseWatchFolder) m_callbacks.chooseWatchFolder();
    });
    watchRow->addWidget(m_watchChooseButton);
    m_watchCheck = new QCheckBox(QString("Watch for new stacks"), this);
    m_watchCheck->setToolTip("Automatically queue new stacks detected in the watch folder. Jobs are queued only; press Run Batch to render.");
    connect(m_watchCheck, &QCheckBox::toggled, this, [this](bool on) {
        if (m_callbacks.watchToggled) m_callbacks.watchToggled(on);
    });
    watchRow->addWidget(m_watchCheck);
    m_watchClearButton = new QPushButton(QString("Clear"), this);
    m_watchClearButton->setToolTip("Stop watching and clear the watch folder.");
    connect(m_watchClearButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.clearWatchFolder) m_callbacks.clearWatchFolder();
    });
    watchRow->addWidget(m_watchClearButton);
    m_watchScanButton = new QPushButton(QString("Scan Now"), this);
    m_watchScanButton->setToolTip("Rescan the watch folder immediately and queue any new stacks.");
    connect(m_watchScanButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.scanWatch) m_callbacks.scanWatch();
    });
    watchRow->addWidget(m_watchScanButton);
    layout->addLayout(watchRow);
    auto* watchInfoRow = new QHBoxLayout();
    m_watchFolderLabel = new QLabel(QString("Watch folder: not set"), this);
    m_watchFolderLabel->setObjectName(QString("mutedLabel"));
    m_watchFolderLabel->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    watchInfoRow->addWidget(m_watchFolderLabel, 1);
    m_watchStatusLabel = new QLabel(QString("Watch off"), this);
    m_watchStatusLabel->setObjectName(QString("mutedLabel"));
    watchInfoRow->addWidget(m_watchStatusLabel);
    layout->addLayout(watchInfoRow);
    setWatchState(QString(), false, QString("Watch off"));
    layout->addWidget(new QLabel(QString("Batch queue"), this));
    m_outputLabel = new QLabel(this);
    m_outputLabel->setObjectName(QString("mutedLabel"));
    layout->addWidget(m_outputLabel);
    m_list = new QListWidget(this);
    layout->addWidget(m_list, 1);
    connect(m_list, &QListWidget::currentRowChanged, this, [this](int) {
        if (m_removeButton) {
            m_removeButton->setEnabled(!m_active && m_list->currentRow() >= 0);
        }
    });
    auto* addRow = new QHBoxLayout();
    m_addStackButton = new QPushButton(QString("Add Current Stack"), this);
    m_addStackButton->setToolTip(
        "Queue the open stack with the current fusion parameters, format, quality, and crop ROI.");
    connect(m_addStackButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.addStack) m_callbacks.addStack();
    });
    addRow->addWidget(m_addStackButton);
    m_addFolderButton = new QPushButton(QString("Add Folder..."), this);
    m_addFolderButton->setToolTip("Queue a folder of TIFF or raster frames as one stack.");
    connect(m_addFolderButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.addFolder) m_callbacks.addFolder();
    });
    addRow->addWidget(m_addFolderButton);
    m_removeButton = new QPushButton(QString("Remove"), this);
    m_removeButton->setToolTip("Remove the selected queued job.");
    connect(m_removeButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.remove) m_callbacks.remove();
    });
    addRow->addWidget(m_removeButton);
    m_clearButton = new QPushButton(QString("Clear"), this);
    m_clearButton->setToolTip("Remove every queued batch job.");
    connect(m_clearButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.clear) m_callbacks.clear();
    });
    addRow->addWidget(m_clearButton);
    layout->addLayout(addRow);
    auto* outputRow = new QHBoxLayout();
    m_outputButton = new QPushButton(QString("Output Folder..."), this);
    m_outputButton->setToolTip("Choose the folder for jobs added from now on.");
    connect(m_outputButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.chooseOutput) m_callbacks.chooseOutput();
    });
    outputRow->addWidget(m_outputButton);
    m_defaultOutputButton = new QPushButton(QString("Same as Input"), this);
    m_defaultOutputButton->setToolTip("Write each job next to its input stack.");
    connect(m_defaultOutputButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.defaultOutput) m_callbacks.defaultOutput();
    });
    outputRow->addWidget(m_defaultOutputButton);
    outputRow->addStretch(1);
    layout->addLayout(outputRow);
    auto* templateRow = new QHBoxLayout();
    templateRow->addWidget(new QLabel(translate_text(QStringLiteral("Output filename template")), this));
    m_templateEdit = new QLineEdit(this);
    m_templateEdit->setObjectName(QStringLiteral("batchFilenameTemplate"));
    m_templateEdit->setPlaceholderText(filename_template_default());
    m_templateEdit->setToolTip(translate_text(QStringLiteral(
        "Optional template for newly queued output names; empty keeps the existing <stem>_fused naming. "
        "Tokens: [SOURCE_FILE_NAME] [FIRST_FILE] [LAST_FILE] [FOLDER] [METHOD] [ALIGN] [FRAMES] "
        "[DATE] [TIME] [WIDTH] [HEIGHT] [RADIUS] [SMOOTHING] [PARAMS].")));
    connect(m_templateEdit, &QLineEdit::textChanged, this, [this](const QString& text) {
        if (m_templateEdit->property("of_syncing").toBool()) return;
        if (m_callbacks.filenameTemplateChanged) m_callbacks.filenameTemplateChanged(text);
    });
    templateRow->addWidget(m_templateEdit, 1);
    m_templateResetButton = new QPushButton(translate_text(QStringLiteral("Reset template")), this);
    m_templateResetButton->setToolTip(translate_text(QStringLiteral(
        "Clear the template and restore default <stem>_fused output naming.")));
    connect(m_templateResetButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.resetFilenameTemplate) m_callbacks.resetFilenameTemplate();
    });
    templateRow->addWidget(m_templateResetButton);
    layout->addLayout(templateRow);
    m_templatePreview = new QLabel(this);
    m_templatePreview->setObjectName(QStringLiteral("mutedLabel"));
    layout->addWidget(m_templatePreview);
    auto* runRow = new QHBoxLayout();
    m_runButton = new QPushButton(QString("Run Batch"), this);
    m_runButton->setObjectName(QString("primary"));
    m_runButton->setToolTip("Render and export every queued job sequentially.");
    connect(m_runButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.run) m_callbacks.run();
    });
    runRow->addWidget(m_runButton);
    m_cancelButton = new QPushButton(QString("Cancel Batch"), this);
    m_cancelButton->setToolTip("Cancel the active batch job and skip remaining jobs.");
    connect(m_cancelButton, &QPushButton::clicked, this, [this]() {
        if (m_callbacks.cancel) m_callbacks.cancel();
    });
    runRow->addWidget(m_cancelButton);
    auto* closeButton = new QPushButton(QString("Close"), this);
    connect(closeButton, &QPushButton::clicked, this, [this]() { hide(); });
    runRow->addWidget(closeButton);
    layout->addLayout(runRow);
}

void BatchQueueDialog::setCallbacks(Callbacks callbacks) { m_callbacks = std::move(callbacks); }

void BatchQueueDialog::refresh(const QList<BatchJob>& jobs) {
    const int selected = m_list->currentRow();
    m_list->clear();
    for (const BatchJob& job : jobs) {
        auto* item = new QListWidgetItem(translate_text(batchJobText(job)), m_list);
        item->setToolTip(translate_text(batchJobTooltip(job)));
    }
    if (selected >= 0 && selected < m_list->count()) m_list->setCurrentRow(selected);
    if (m_list->count() > 0 && m_list->currentRow() < 0) m_list->setCurrentRow(0);
}

void BatchQueueDialog::updateItem(int index, const QList<BatchJob>& jobs) {
    if (index < 0 || index >= jobs.size() || index >= m_list->count()) return;
    const BatchJob& job = jobs.at(index);
    QListWidgetItem* item = m_list->item(index);
    item->setText(translate_text(batchJobText(job)));
    item->setToolTip(translate_text(batchJobTooltip(job)));
}

void BatchQueueDialog::setWatchState(const QString& folder, bool enabled, const QString& status) {
    set_localized_text(m_watchFolderLabel, folder.isEmpty()
        ? QString("Watch folder: not set")
        : m_watchFolderLabel->fontMetrics().elidedText(
            QString("Watch folder: %1").arg(QDir::toNativeSeparators(folder)),
            Qt::ElideMiddle, 320));
    m_watchFolderLabel->setToolTip(folder);
    set_localized_text(m_watchStatusLabel, status);
    m_watchStatusLabel->setToolTip(translate_text(status));
    {
        const QSignalBlocker blocker(m_watchCheck);
        m_watchCheck->setChecked(enabled);
    }
    m_watchCheck->setEnabled(!folder.isEmpty());
    m_watchClearButton->setEnabled(!folder.isEmpty());
    m_watchScanButton->setEnabled(!folder.isEmpty());
}

void BatchQueueDialog::updateState(
    bool active, bool hasStack, const QList<BatchJob>& jobs, const QString& outputDir) {
    m_active = active;
    set_localized_text(m_outputLabel, outputDir.isEmpty()
        ? QString("Output folder: next to each input")
        : QString("Output folder: %1").arg(outputDir));
    m_addStackButton->setEnabled(!active && hasStack);
    m_addFolderButton->setEnabled(!active);
    m_removeButton->setEnabled(!active && m_list->currentRow() >= 0);
    m_clearButton->setEnabled(!active && !jobs.isEmpty());
    m_outputButton->setEnabled(!active);
    m_defaultOutputButton->setEnabled(!active);
    m_runButton->setEnabled(!active && !jobs.isEmpty());
    m_cancelButton->setEnabled(active);
}

void BatchQueueDialog::setFilenameTemplate(const QString& filenameTemplate, const QString& preview) {
    if (!m_templateEdit) return;
    m_templateEdit->setProperty("of_syncing", true);
    const QSignalBlocker blocker(m_templateEdit);
    if (m_templateEdit->text() != filenameTemplate) m_templateEdit->setText(filenameTemplate);
    m_templateEdit->setProperty("of_syncing", false);
    set_localized_text(m_templatePreview,
        translate_text(QStringLiteral("Example:")) + QStringLiteral(" ") + preview);
    m_templateResetButton->setEnabled(!filenameTemplate.trimmed().isEmpty());
}

void BatchQueueDialog::setCancelEnabled(bool enabled) { m_cancelButton->setEnabled(enabled); }

int BatchQueueDialog::currentRow() const { return m_list ? m_list->currentRow() : -1; }

}  // namespace openfocus::native_gui
