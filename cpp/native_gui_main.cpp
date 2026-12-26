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
#include <QPainter>
#include <QImage>
#include <QImageReader>
#include <QImageWriter>
#include <QColor>
#include <QPalette>
#include <QFont>
#include <QPoint>
#include <QPointF>
#include <QRect>
#include <QRectF>
#include <QPen>
#include <QSize>
#include <QPixmap>
#include <QScreen>
#include <QGuiApplication>
#include <QCoreApplication>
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
#include <QMenuBar>
#include <QMenu>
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
#include <QUrl>
#include <QMimeData>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QWheelEvent>
#include <QMouseEvent>
#include <QObject>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QSaveFile>
#include <QSettings>
#include <QCloseEvent>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "native_gui_support.hpp"
#include "openfocus_c_api.h"

using namespace openfocus::native_gui;

namespace {

struct SessionDeleter {
    void operator()(of_session_t* session) const noexcept { of_session_destroy(session); }
};
using SessionPtr = std::unique_ptr<of_session_t, SessionDeleter>;

}  // namespace

class CanvasWidget final : public QWidget {
    Q_OBJECT
public:
    explicit CanvasWidget(of_session_t* session, QWidget* parent = nullptr)
        : QWidget(parent), m_session(session) {
        setAcceptDrops(true);
        setFocusPolicy(Qt::StrongFocus);
        setMinimumSize(320, 240);
    }

    void setOutputReady(bool ready) {
        m_hasOutput = ready;
        if (!ready) { m_zoom = 1.0; m_srcX = 0.0; m_srcY = 0.0; }
        update();
    }

    QImage fullOutputImage() {
        if (!m_session || !m_hasOutput || m_outputW <= 0 || m_outputH <= 0) return {};
        const int w = viewWidth(), h = viewHeight();
        if (w <= 0 || h <= 0) return {};
        std::vector<uint8_t> bgra;
        try {
            bgra.assign(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u, 0u);
        } catch (...) {
            return {};
        }
        of_viewport_spec_t vp = viewportSpec(w, h);
        vp.interp = OF_INTERP_NEAREST;
        vp.src_x = m_cropActive ? static_cast<double>(m_crop.x()) : 0.0;
        vp.src_y = m_cropActive ? static_cast<double>(m_crop.y()) : 0.0;
        vp.zoom = 1.0;
        if (of_session_render_output_viewport_bgra(m_session, bgra.data(), w, h,
                static_cast<int64_t>(w) * 4, &vp, 0) != OF_STATUS_OK) {
            return {};
        }
        const QImage view(bgra.data(), w, h, w * 4, QImage::Format_ARGB32);
        return view.copy();
    }
    void setOutputDimensions(int width, int height) { m_outputW = width; m_outputH = height; }
    void setFrameCount(int count) { m_frameCount = count; }
    void setCropRect(const QRect& rect) {
        if (rect.isValid() && rect.width() > 0 && rect.height() > 0) {
            m_cropActive = true;
            m_crop = rect;
        } else {
            m_cropActive = false;
            m_crop = QRect();
        }
        m_srcX = 0.0;
        m_srcY = 0.0;
        if (m_session && m_frameCount > 0) fitToWindow();
        update();
    }
    void setCropSelecting(bool on) {
        m_cropSelecting = on;
        m_selecting = false;
        m_selection = QRectF();
        if (on) setCursor(Qt::CrossCursor);
        else unsetCursor();
        update();
    }
    int outputWidth() const { return m_outputW; }
    int outputHeight() const { return m_outputH; }
    void setSourcePreviewEnabled(bool on) { m_sourcePreview = on; update(); }
    void setWipeEnabled(bool on) { m_wipeEnabled = on; update(); }
    void setWipeFrame(int frame) { m_wipeFrame = frame; update(); }
    void setWipeSplit(double split) { m_wipeSplit = std::clamp(split, 0.0, 1.0); update(); }
    void setWipeOrientation(int orientation) { m_orientation = orientation; update(); }

    void fitToWindow() {
        if (!m_session || m_frameCount <= 0 || m_outputW <= 0 || m_outputH <= 0) return;
        const int viewW = viewWidth(), viewH = viewHeight();
        if (viewW <= 0 || viewH <= 0) return;
        const double zoom = std::min(width() / static_cast<double>(viewW),
                                     height() / static_cast<double>(viewH));
        if (!(zoom > 0.0) || !std::isfinite(zoom)) return;
        m_zoom = std::clamp(zoom, 0.05, 64.0);
        centerView();
        update();
    }

    void zoomBy(double factor) {
        if (!m_session || m_frameCount <= 0 || m_outputW <= 0 || m_outputH <= 0) return;
        if (width() <= 0 || height() <= 0 || !(factor > 0.0) || !std::isfinite(factor)) return;
        const double centerX = m_srcX + width() / (2.0 * m_zoom);
        const double centerY = m_srcY + height() / (2.0 * m_zoom);
        m_zoom = std::clamp(m_zoom * factor, 0.05, 64.0);
        m_srcX = centerX - width() / (2.0 * m_zoom);
        m_srcY = centerY - height() / (2.0 * m_zoom);
        clampView();
        update();
    }

    bool renderInto(int vw, int vh, QByteArray* out_rgba, quint32* out_checksum) {
        return renderIntoImpl(vw, vh, false, out_rgba, out_checksum);
    }

    bool renderSourceInto(int vw, int vh, QByteArray* out_rgba, quint32* out_checksum) {
        return renderIntoImpl(vw, vh, true, out_rgba, out_checksum);
    }

signals:
    void filesDropped(const QStringList& paths);
    void cropSelected(const QRectF& rect);

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.fillRect(rect(), QColor(18, 20, 24));
        const int vw = width(), vh = height();
        if (!m_session || m_frameCount <= 0 || vw <= 0 || vh <= 0) {
            paintMessage(painter, QString("Open a stack to preview"));
            return;
        }
        if (!prepareFrame(vw, vh, false)) {
            paintMessage(painter, QString("Preview failed — ") + QString::fromUtf8(of_last_error_message()));
            return;
        }
        const QImage image(reinterpret_cast<const uchar*>(m_rgba.constData()), vw, vh,
                           static_cast<qsizetype>(vw) * 4, QImage::Format_RGBA8888);
        if (image.isNull()) {
            paintMessage(painter, QString("Render failed — image is null"));
            return;
        }
        painter.drawImage(QPoint(0, 0), image);
        if (m_cropSelecting && !m_selection.isNull() && !m_selection.isEmpty()) {
            const QRectF overlay(sourceToCanvas(m_selection.topLeft()),
                                 sourceToCanvas(m_selection.bottomRight()));
            painter.fillRect(overlay, QColor(47, 128, 237, 64));
            painter.setPen(QPen(QColor(47, 128, 237), 2));
            painter.setBrush(Qt::NoBrush);
            painter.drawRect(overlay);
        }
    }

    void wheelEvent(QWheelEvent* event) override {
        if (!m_session || m_frameCount <= 0) { event->ignore(); return; }
        const int delta = event->angleDelta().y();
        if (delta == 0) { event->ignore(); return; }
        const double old_zoom = m_zoom;
        const QPointF cursor = event->position();
        const double source_x = m_srcX + cursor.x() / old_zoom;
        const double source_y = m_srcY + cursor.y() / old_zoom;
        m_zoom = std::clamp(old_zoom * std::pow(1.12, delta / 120.0), 0.05, 64.0);
        m_srcX = source_x - cursor.x() / m_zoom;
        m_srcY = source_y - cursor.y() / m_zoom;
        clampView();
        update();
        event->accept();
    }

    void mousePressEvent(QMouseEvent* event) override {
        if (!m_session || m_frameCount <= 0 || event->button() != Qt::LeftButton) { event->ignore(); return; }
        if (m_cropSelecting) {
            m_selecting = true;
            m_selAnchor = clampToOutput(canvasToSource(event->position()));
            m_selection = QRectF(m_selAnchor, m_selAnchor);
            update();
            event->accept();
            return;
        }
        m_dragging = true;
        m_dragAnchor = event->position();
        event->accept();
    }

    void mouseMoveEvent(QMouseEvent* event) override {
        if (m_selecting) {
            const QPointF point = clampToOutput(canvasToSource(event->position()));
            m_selection = QRectF(m_selAnchor, point).normalized();
            update();
            event->accept();
            return;
        }
        if (!m_dragging) { event->ignore(); return; }
        const QPointF delta = event->position() - m_dragAnchor;
        m_dragAnchor = event->position();
        m_srcX -= delta.x() / m_zoom;
        m_srcY -= delta.y() / m_zoom;
        clampView();
        update();
        event->accept();
    }

    void mouseReleaseEvent(QMouseEvent* event) override {
        if (event->button() == Qt::LeftButton && m_selecting) {
            m_selecting = false;
            const QPointF point = clampToOutput(canvasToSource(event->position()));
            m_selection = QRectF(m_selAnchor, point).normalized();
            if (m_selection.width() >= 1.0 && m_selection.height() >= 1.0) {
                emit cropSelected(m_selection);
            }
            update();
            event->accept();
            return;
        }
        if (event->button() == Qt::LeftButton) { m_dragging = false; event->accept(); }
        else event->ignore();
    }

    void mouseDoubleClickEvent(QMouseEvent* event) override {
        if (m_cropSelecting) { event->accept(); return; }
        if (event->button() == Qt::LeftButton) { fitToWindow(); event->accept(); }
        else event->ignore();
    }

    void dragEnterEvent(QDragEnterEvent* event) override {
        if (event->mimeData() && event->mimeData()->hasUrls()) event->accept();
        else event->ignore();
    }

    void dropEvent(QDropEvent* event) override {
        if (!event->mimeData() || !event->mimeData()->hasUrls()) { event->ignore(); return; }
        QStringList paths;
        for (const QUrl& url : event->mimeData()->urls()) paths << url.toLocalFile();
        if (paths.isEmpty()) { event->ignore(); return; }
        emit filesDropped(paths);
        event->accept();
    }

public:
    void setTheme(bool dark) { m_darkTheme = dark; }
private:
    bool prepareFrame(int vw, int vh, bool forceSource) {
        if (!m_session || m_frameCount <= 0 || vw <= 0 || vh <= 0) return false;
        if (!ensureBuffer(static_cast<size_t>(vw) * static_cast<size_t>(vh) * 4u)) return false;
        const of_viewport_spec_t vp = viewportSpec(vw, vh);
        const int frame = std::clamp(m_wipeFrame, 0, std::max(0, m_frameCount - 1));
        of_status_t rc = OF_STATUS_OK;
        if (forceSource || m_sourcePreview || !m_hasOutput) {
            rc = of_session_render_source_viewport_bgra(
                m_session, frame, m_buffer.data(), vw, vh, static_cast<int64_t>(vw) * 4, &vp, 0);
        } else if (m_wipeEnabled) {
            const of_wipe_spec_t wp = wipeSpec();
            rc = of_session_render_wipe_viewport_bgra(
                m_session, frame, m_buffer.data(), vw, vh, static_cast<int64_t>(vw) * 4, &vp, &wp, 0);
        } else {
            rc = of_session_render_output_viewport_bgra(
                m_session, m_buffer.data(), vw, vh, static_cast<int64_t>(vw) * 4, &vp, 0);
        }
        if (rc != OF_STATUS_OK) return false;
        convertToRgba(vw, vh);
        return true;
    }

    bool renderIntoImpl(int vw, int vh, bool forceSource, QByteArray* out_rgba, quint32* out_checksum) {
        if (!m_session || m_frameCount <= 0 || m_outputW <= 0 || m_outputH <= 0
                || vw <= 0 || vh <= 0) return false;
        const int viewW = viewWidth(), viewH = viewHeight();
        if (viewW <= 0 || viewH <= 0) return false;
        if (!forceSource && !m_sourcePreview && !m_hasOutput) return false;
        const double zoom = std::min(vw / static_cast<double>(viewW),
                                     vh / static_cast<double>(viewH));
        if (!(zoom > 0.0) || !std::isfinite(zoom)) return false;
        m_zoom = std::clamp(zoom, 0.05, 64.0);
        m_srcX = (viewW - vw / m_zoom) / 2.0;
        m_srcY = (viewH - vh / m_zoom) / 2.0;
        if (!prepareFrame(vw, vh, forceSource)) return false;
        *out_rgba = QByteArray(m_rgba.constData(), static_cast<qsizetype>(vw) * vh * 4);
        uint32_t hash = 2166136261u;
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(m_rgba.constData());
        for (size_t i = 0, n = static_cast<size_t>(vw) * vh * 4; i < n; ++i) {
            hash ^= bytes[i];
            hash *= 16777619u;
        }
        *out_checksum = hash;
        return true;
    }

    void paintMessage(QPainter& painter, const QString& message) const {
        painter.setPen(QColor(125, 132, 145));
        painter.drawText(rect(), Qt::AlignCenter, message);
    }
    int viewWidth() const { return m_cropActive ? m_crop.width() : m_outputW; }
    int viewHeight() const { return m_cropActive ? m_crop.height() : m_outputH; }
    double viewOriginX() const { return (m_cropActive ? static_cast<double>(m_crop.x()) : 0.0) + m_srcX; }
    double viewOriginY() const { return (m_cropActive ? static_cast<double>(m_crop.y()) : 0.0) + m_srcY; }
    QPointF canvasToSource(const QPointF& point) const {
        return QPointF(viewOriginX() + point.x() / m_zoom, viewOriginY() + point.y() / m_zoom);
    }
    QPointF sourceToCanvas(const QPointF& point) const {
        return QPointF((point.x() - viewOriginX()) * m_zoom, (point.y() - viewOriginY()) * m_zoom);
    }
    QPointF clampToOutput(QPointF point) const {
        point.setX(std::clamp(point.x(), 0.0, static_cast<double>(std::max(0, m_outputW))));
        point.setY(std::clamp(point.y(), 0.0, static_cast<double>(std::max(0, m_outputH))));
        return point;
    }
    void centerView() {
        m_srcX = (viewWidth() - width() / m_zoom) / 2.0;
        m_srcY = (viewHeight() - height() / m_zoom) / 2.0;
    }
    void clampView() {
        if (viewWidth() <= 0 || viewHeight() <= 0 || !(m_zoom > 0.0)) return;
        const double span_x = viewWidth() - width() / m_zoom;
        const double span_y = viewHeight() - height() / m_zoom;
        m_srcX = std::clamp(m_srcX, std::min(0.0, span_x), std::max(0.0, span_x));
        m_srcY = std::clamp(m_srcY, std::min(0.0, span_y), std::max(0.0, span_y));
    }
    bool ensureBuffer(size_t count) {
        try {
            m_buffer.assign(count, static_cast<uint8_t>(0));
            m_rgba.resize(static_cast<qsizetype>(count));
        } catch (...) {
            return false;
        }
        return true;
    }
    of_viewport_spec_t viewportSpec(int vw, int vh) const {
        of_viewport_spec_t vp{};
        vp.struct_size = static_cast<uint32_t>(sizeof(vp));
        vp.interp = OF_INTERP_AUTO;
        vp.src_x = viewOriginX();
        vp.src_y = viewOriginY();
        vp.zoom = m_zoom;
        of_bgra_color_t bg{};
        if (m_darkTheme) bg = of_bgra_color_t{24, 20, 18, 255};
        else bg = of_bgra_color_t{245, 247, 250, 255};
        vp.bg_color = bg;
        return vp;
    }
    of_wipe_spec_t wipeSpec() const {
        of_wipe_spec_t wp{};
        wp.struct_size = static_cast<uint32_t>(sizeof(wp));
        wp.orientation = m_orientation == 1 ? OF_WIPE_HORIZONTAL : OF_WIPE_VERTICAL;
        wp.peek = OF_WIPE_PEEK_NONE;
        wp.divider_thickness = 2;
        wp.split_pos = m_wipeSplit;
        wp.divider_color = {0xED, 0x80, 0x2F, 255};
        return wp;
    }
    void convertToRgba(int vw, int vh) {
        const size_t count = static_cast<size_t>(vw) * static_cast<size_t>(vh);
        for (size_t i = 0; i < count; ++i) {
            const uint8_t* src = m_buffer.data() + i * 4u;
            uint8_t* dst = reinterpret_cast<uint8_t*>(m_rgba.data()) + i * 4u;
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
            dst[3] = src[3];
        }
    }

    of_session_t* m_session = nullptr;
    bool m_hasOutput = false;
    bool m_wipeEnabled = false;
    bool m_sourcePreview = false;
    int m_outputW = 0;
    int m_outputH = 0;
    int m_frameCount = 0;
    int m_wipeFrame = 0;
    int m_orientation = 0;
    double m_wipeSplit = 0.5;
    double m_zoom = 1.0;
    double m_srcX = 0.0;
    double m_srcY = 0.0;
    bool m_dragging = false;
    bool m_cropActive = false;
    bool m_cropSelecting = false;
    bool m_selecting = false;
    QRect m_crop;
    QRectF m_selection;
    QPointF m_selAnchor;
    bool m_darkTheme = true;
    QPointF m_dragAnchor;
    std::vector<uint8_t> m_buffer;
    QByteArray m_rgba;
};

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
        applyTheme();
        m_timer = new QTimer(this);
        m_timer->setInterval(50);
        connect(m_timer, &QTimer::timeout, this, [this]() { pollState(); });
        m_timer->start();
    }

    bool openPaths(const QStringList& paths) {
        if (paths.isEmpty() || !m_session) return false;
        m_stackPaths = paths;
        std::vector<QByteArray> storage;
        const auto pointers = utf8_pointers(paths, storage);
        const of_status_t rc = of_session_set_stack_paths(
            m_session.get(), pointers.data(), static_cast<int32_t>(pointers.size()));
        if (rc != OF_STATUS_OK) {
            error(QString("Open Stack"), QString::fromUtf8(of_last_error_message()));
            return false;
        }
        const int count = of_session_frame_count(m_session.get());
        m_frameCount = count;
        if (count > 0) {
            const QFileInfo first(paths.first());
            m_lastOpenDir = first.isDir() ? QDir(paths.first()).absolutePath() : first.absolutePath();
            recordRecentStack(paths);
        }
        m_stackList->clear();
        int index = 0;
        for (const QString& path : paths) {
            if (index >= count) break;
            of_tiff_info_t info{};
            if (of_session_frame_info(m_session.get(), index, &info) != OF_STATUS_OK) {
                ++index;
                continue;
            }
            const QFileInfo file(path);
            const QString label = QString("%1 — %2×%3 · %4-bit")
                .arg(file.fileName()).arg(info.width).arg(info.height).arg(info.bits_per_sample);
            m_stackList->addItem(new QListWidgetItem(label, m_stackList));
            if (index == 0) m_canvas->setOutputDimensions(info.width, info.height);
            ++index;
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
        m_reportedState = -1;
        m_progress->setRange(0, 0);
        m_progress->setValue(0);
        m_startButton->setEnabled(count >= 2);
        m_cancelButton->setEnabled(false);
        m_exportButton->setEnabled(false);
        m_statusLabel->setText(count > 0
            ? QString("Stack: %1 frames — ready to render").arg(count)
            : QString("Ready — open a TIFF stack"));
        setWindowTitle(QString("OpenFocus Native — %1 frames · ").arg(count)
                        + QString::fromUtf8(of_engine_version()));
        if (count > 0) m_stackList->setCurrentRow(0);
        updateWipeLabels();
        return true;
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
            m_statusLabel->setText(m_cropActive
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
        if (m_statusLabel) m_statusLabel->setText(QString("Crop cleared"));
    }

    bool startRender() {
        if (!m_session || m_frameCount < 2) {
            error(QString("Render"), QString("Open at least two TIFF frames."));
            return false;
        }
        of_fuse_options_t opts{};
        if (of_fuse_options_init_defaults(&opts) != OF_STATUS_OK) return false;
        opts.method = static_cast<int32_t>(m_method->currentIndex());
        opts.radius = m_radius->value();
        opts.feather = m_feather->value();
        opts.smoothing = m_smoothing->value();
        opts.num_threads = m_threads->value();
        opts.align_mode = static_cast<int32_t>(m_align->currentIndex());
        const int exposure = m_exposure->currentIndex();
        opts.flags = exposure == 1 ? OF_FUSE_FLAG_MATCH_EXPOSURE
            : exposure == 2 ? OF_FUSE_FLAG_MATCH_EXPOSURE_RGB : OF_FUSE_FLAG_NONE;
        const of_status_t rc = of_session_start_render(m_session.get(), &opts);
        if (rc != OF_STATUS_OK) {
            error(QString("Render"), QString::fromUtf8(of_last_error_message()));
            return false;
        }
        m_outputReady = false;
        m_canvas->setOutputReady(false);
        m_reportedState = -1;
        m_startButton->setEnabled(false);
        m_cancelButton->setEnabled(true);
        m_exportButton->setEnabled(false);
        m_progress->setRange(0, std::max(1, m_frameCount));
        m_progress->setValue(0);
        m_statusLabel->setText("Rendering...");
        m_timer->start();
        return true;
    }

    void cancelRender() {
        if (!m_session) return;
        of_session_cancel_render(m_session.get());
        m_cancelButton->setEnabled(false);
        m_statusLabel->setText("Cancelling...");
    }

    void resetParameters() {
        m_method->setCurrentIndex(1);
        m_radius->setValue(8);
        m_feather->setValue(3);
        m_smoothing->setValue(4.0);
        m_align->setCurrentIndex(0);
        m_exposure->setCurrentIndex(0);
        m_threads->setValue(0);
        m_format->setCurrentIndex(0);
        m_quality->setValue(90);
        clearCrop();
        m_statusLabel->setText("Parameters reset to defaults");
    }

    void pollState() {
        if (!m_session) return;
        of_session_render_state_t state{};
        if (of_session_get_render_state(m_session.get(), &state) != OF_STATUS_OK) return;
        switch (state.state) {
        case OF_SESSION_STATE_IDLE:
            if (m_frameCount == 0) m_statusLabel->setText("Ready — open a TIFF stack");
            break;
        case OF_SESSION_STATE_RUNNING: {
            const int total = std::max(1, state.total_frames);
            m_progress->setRange(0, total);
            m_progress->setValue(std::clamp(state.current_frame, 0, total));
            m_statusLabel->setText(QString("Rendering %1/%2 · %3 · %4 ms")
                .arg(state.current_frame).arg(state.total_frames)
                .arg(QString::fromUtf8(state.stage)).arg(state.elapsed_ms, 0, 'f', 0));
            break;
        }
        case OF_SESSION_STATE_COMPLETED:
            if (m_reportedState == state.state) break;
            m_reportedState = state.state;
            m_progress->setValue(std::max(1, state.total_frames));
            m_outputReady = true;
            m_canvas->setOutputReady(true);
            m_canvas->fitToWindow();
            m_startButton->setEnabled(m_frameCount >= 2);
            m_cancelButton->setEnabled(false);
            m_exportButton->setEnabled(true);
            m_statusLabel->setText(QString("Done — %1 frames · %2 ms")
                .arg(state.total_frames).arg(state.elapsed_ms, 0, 'f', 0));
            m_timer->stop();
            break;
        case OF_SESSION_STATE_CANCELLED:
            if (m_reportedState == state.state) break;
            m_reportedState = state.state;
            m_progress->setValue(0);
            m_startButton->setEnabled(m_frameCount >= 2);
            m_cancelButton->setEnabled(false);
            m_statusLabel->setText(QString("Cancelled — %1 ms").arg(state.elapsed_ms, 0, 'f', 0));
            m_timer->stop();
            break;
        case OF_SESSION_STATE_FAILED:
            if (m_reportedState == state.state) break;
            m_reportedState = state.state;
            m_progress->setValue(0);
            m_startButton->setEnabled(m_frameCount >= 2);
            m_cancelButton->setEnabled(false);
            m_statusLabel->setText(QString("Failed — %1 ms").arg(state.elapsed_ms, 0, 'f', 0));
            error(QString("Render failed"), QString::fromUtf8(state.last_error));
            m_timer->stop();
            break;
        default:
            break;
        }
    }

    void saveProject() {
        if (m_stackPaths.isEmpty()) {
            error(QString("Save Project"), QString("Open a TIFF stack before saving a project."));
            return;
        }
        QString path = QFileDialog::getSaveFileName(this, QString("Save OpenFocus Project"),
            m_lastOpenDir.isEmpty() ? QDir::homePath() : m_lastOpenDir,
            QString("OpenFocus project (*.ofproj);;All files (*)"));
        if (path.isEmpty()) return;
        if (QFileInfo(path).suffix().isEmpty()) path += ".ofproj";
        if (saveProjectTo(path)) m_lastOpenDir = QFileInfo(path).absolutePath();
    }

    void openProject() {
        const QString path = QFileDialog::getOpenFileName(this, QString("Open OpenFocus Project"),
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
        for (qsizetype i = 0; i < m_stackPaths.size(); ++i) {
            const QString absolute = QFileInfo(m_stackPaths.at(i)).absoluteFilePath();
            sources.append(absolute);
            sourceFolders.append(QFileInfo(absolute).absolutePath());
            QJsonObject frame;
            frame.insert(QString("source"), static_cast<int>(i));
            frame.insert(QString("name"), QFileInfo(absolute).fileName());
            frameOrder.append(frame);
        }
        QJsonObject settings;
        settings.insert(QString("fusion_method"), method);
        settings.insert(QString("alignment_method"), alignment_method_name(m_align->currentIndex()));
        settings.insert(QString("exposure_match"), m_exposure->currentIndex() != 0);
        settings.insert(QString("exposure_match_rgb"), m_exposure->currentIndex() == 2);
        settings.insert(QString("base_frame_correct"), false);
        settings.insert(QString("stack_reverse_order"), false);
        settings.insert(QString("sharpen_output"), false);
        settings.insert(QString("sharpen_strength"), 100);
        settings.insert(QString("sensor_denoise"), false);
        settings.insert(QString("auto_defect_repair"), false);
        settings.insert(QString("defect_mask_path"), QString());
        settings.insert(QString("thread_count"), m_threads->value());
        settings.insert(QString("current_index"), -1);
        settings.insert(QString("excluded_frames"), QJsonArray());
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
        root.insert(QString("labels"), QJsonObject());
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
        m_statusLabel->setText(QString("Saved project %1").arg(QFileInfo(path).fileName()));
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
            error(QString("Open Project"), QString("Project contains no readable TIFF frames."));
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
        m_statusLabel->setText(QString("Loaded project %1").arg(QFileInfo(path).fileName()));
        return true;
    }

    bool loadV4ProjectFrom(const QJsonObject& root, const QString& path) {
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
        if (!frameOrder.isEmpty()) {
            for (qsizetype i = 0; i < frameOrder.size(); ++i) {
                const QJsonObject frame = frameOrder.at(i).toObject();
                const int source = frame.value(QString("source")).toInt(-1);
                if (source < 0 || source >= resolvedSources.size()) {
                    error(QString("Open Project"), QString("Project frame order references an invalid source."));
                    return false;
                }
                if (frame.value(QString("page")).toInt(0) != 0
                        || frame.value(QString("snapshot")).toBool(false)
                        || !frame.value(QString("transforms")).toArray().isEmpty()) {
                    error(QString("Open Project"), QString("Native GUI does not yet support multi-page, snapshot, or transformed frames."));
                    return false;
                }
                paths << resolvedSources.at(source);
            }
        } else {
            paths = resolvedSources;
        }
        if (paths.isEmpty()) {
            error(QString("Open Project"), QString("Project contains no readable TIFF frames."));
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
        const QJsonObject labels = root.value(QString("labels")).toObject();
        const QJsonArray labelItems = labels.value(QString("labels_v2")).toArray();
        if (!labelItems.isEmpty()) {
            error(QString("Open Project"), QString("Native GUI does not yet support label annotations."));
            return false;
        }
        for (auto it = labels.begin(); it != labels.end(); ++it) {
            if (it.key() != QString("labels_v2") && it.key() != QString("version")) {
                error(QString("Open Project"), QString("Native GUI does not yet support project label data."));
                return false;
            }
        }
        const QJsonObject settings = root.value(QString("settings")).toObject();
        if (!settings.value(QString("excluded_frames")).toArray().isEmpty()
                || settings.value(QString("stack_reverse_order")).toBool(false)
                || settings.value(QString("base_frame_correct")).toBool(false)
                || settings.value(QString("sharpen_output")).toBool(false)
                || settings.value(QString("sensor_denoise")).toBool(false)
                || settings.value(QString("auto_defect_repair")).toBool(false)
                || !settings.value(QString("defect_mask_path")).toString().isEmpty()
                || settings.value(QString("scale_bar_enabled")).toBool(false)) {
            error(QString("Open Project"), QString("Native GUI does not yet support excluded frames, correction, sharpening, sensor cleanup, or scale bars."));
            return false;
        }
        const QJsonObject watermark = settings.value(QString("watermark")).toObject();
        if (!watermark.value(QString("text")).toString().trimmed().isEmpty()
                || watermark.value(QString("copyright_enabled")).toBool(false)) {
            error(QString("Open Project"), QString("Native GUI does not yet support watermark projects."));
            return false;
        }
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
        if (!openPaths(paths)) {
            error(QString("Open Project"), QString("Project contains no readable TIFF frames."));
            return false;
        }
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
        m_statusLabel->setText(QString("Loaded OpenFocus project %1").arg(QFileInfo(path).fileName()));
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
        if (!m_outputReady) {
            error(QString("Export"), QString("Render a stack before exporting."));
            return;
        }
        QString defaultSuffix = QString(".tif");
        switch (m_format ? m_format->currentIndex() : 0) {
            case 1: defaultSuffix = QString(".png"); break;
            case 2: defaultSuffix = QString(".jpg"); break;
            case 3: defaultSuffix = QString(".bmp"); break;
            case 4: defaultSuffix = QString(".webp"); break;
            default: break;
        }
        QString path = QFileDialog::getSaveFileName(this,
            QString("Export Output Image"),
            m_lastSaveDir.isEmpty() ? QDir::homePath() : m_lastSaveDir,
            QString("All images (*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.webp);;"
                    "TIFF image (*.tif *.tiff);;PNG image (*.png);;JPEG image (*.jpg *.jpeg);;"
                    "BMP image (*.bmp);;WebP image (*.webp);;All files (*)"));
        if (path.isEmpty()) return;
        if (QFileInfo(path).suffix().isEmpty()) path += defaultSuffix;
        if (exportTo(path)) m_lastSaveDir = QFileInfo(path).absolutePath();
    }

    bool exportTo(const QString& path) {
        if (!m_session || !m_outputReady) return false;
        const QString absolute = QFileInfo(path).absoluteFilePath();
        const QString suffix = QFileInfo(absolute).suffix().toLower();
        const QString effective = suffix.isEmpty()
            ? (m_format && m_format->currentIndex() == 1 ? QString("png")
               : m_format && m_format->currentIndex() == 2 ? QString("jpg")
               : m_format && m_format->currentIndex() == 3 ? QString("bmp")
               : m_format && m_format->currentIndex() == 4 ? QString("webp") : QString("tif"))
            : suffix;
        if (effective == QString("tif") || effective == QString("tiff") || effective == QString("png")) {
            const QByteArray utf8 = absolute.toUtf8();
            const bool cropped = m_cropActive && m_cropW > 0 && m_cropH > 0;
            const of_status_t rc = effective == QString("png")
                ? (cropped
                    ? of_session_export_output_region_png(m_session.get(), m_cropX, m_cropY, m_cropW, m_cropH, utf8.constData())
                    : of_session_export_output_png(m_session.get(), utf8.constData()))
                : (cropped
                    ? of_session_export_output_region_tiff(m_session.get(), m_cropX, m_cropY, m_cropW, m_cropH, utf8.constData())
                    : of_session_export_output_tiff(m_session.get(), utf8.constData()));
            if (rc != OF_STATUS_OK) {
                error(QString("Export failed"), QString::fromUtf8(of_last_error_message()));
                return false;
            }
            m_statusLabel->setText(QString("Exported %1").arg(QFileInfo(absolute).fileName()));
            return true;
        }
        QString format;
        if (effective == QString("jpg") || effective == QString("jpeg")) format = QString("jpeg");
        else if (effective == QString("bmp") || effective == QString("webp")) format = effective;
        else {
            error(QString("Export failed"), QString("Unsupported image format: %1").arg(effective));
            return false;
        }
        const QImage image = m_canvas->fullOutputImage();
        if (image.isNull()) {
            error(QString("Export failed"), QString("Could not render the full-resolution output image."));
            return false;
        }
        if (!QImageWriter::supportedImageFormats().contains(format.toUtf8())) {
            error(QString("Export failed"), QString("Image format is not supported in this build: %1").arg(format));
            return false;
        }
        QSaveFile file(absolute);
        if (!file.open(QIODevice::WriteOnly)) {
            error(QString("Export failed"), file.errorString());
            return false;
        }
        QImageWriter writer(&file, format.toUtf8());
        writer.setQuality(m_quality ? m_quality->value() : 90);
        if (!writer.write(image)) {
            error(QString("Export failed"), writer.errorString());
            return false;
        }
        if (!file.commit()) {
            error(QString("Export failed"), file.errorString());
            return false;
        }
        m_statusLabel->setText(QString("Exported %1").arg(QFileInfo(absolute).fileName()));
        return true;
    }

    void openFiles() {
        const QStringList paths = QFileDialog::getOpenFileNames(this, QString("Open Focus TIFF Stack"),
            m_lastOpenDir.isEmpty() ? QDir::homePath() : m_lastOpenDir,
            QString("TIFF image (*.tif *.tiff);;All files (*)"));
        if (paths.isEmpty()) return;
        openPaths(paths);
    }

    void openFolder() {
        const QString dir = QFileDialog::getExistingDirectory(this, QString("Open Focus Folder"),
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
        if (row < 0 || row >= m_frameCount) return;
        m_wipeFrame = row;
        m_wipeFrameSlider->setValue(row);
        m_canvas->setWipeFrame(row);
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
        m_frameLabel->setText(m_frameCount > 0
            ? QString("Wipe frame %1/%2").arg(frame).arg(m_frameCount)
            : QString("Wipe frame —"));
        m_splitLabel->setText(QString("Split %1%").arg(m_wipeSplitValue));
    }

    void error(const QString& title, const QString& message) {
        if (m_silent) {
            std::fprintf(stderr, "%s: %s\n", title.toUtf8().constData(), message.toUtf8().constData());
            return;
        }
        QMessageBox::warning(this, title, message);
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
                || m_feather->value() != 3 || m_align->currentIndex() != 0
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
        QString projectPath = QFileInfo(paths.at(0)).absoluteFilePath() + ".gui-smoke.ofproj";
        const bool keepProject = qEnvironmentVariableIsSet("OPENFOCUS_NATIVE_GUI_SMOKE_PROJECT");
        if (keepProject) {
            const QString configured = qEnvironmentVariable("OPENFOCUS_NATIVE_GUI_SMOKE_PROJECT");
            if (!configured.isEmpty()) projectPath = configured;
        }
        if (!saveProjectTo(projectPath)) { QCoreApplication::exit(2); return true; }
        if (!openDropped(QStringList() << projectPath)) { QCoreApplication::exit(2); return true; }
        const bool cropRoundtrip = m_cropActive && m_cropX == cropX && m_cropY == cropY
            && m_cropW == cropW && m_cropH == cropH;
        clearCrop();
        if (!keepProject) QFile::remove(projectPath);
        if (!cropRoundtrip) {
            std::fprintf(stderr, "smoke: crop project roundtrip failed\n");
            QCoreApplication::exit(2);
            return true;
        }
        std::printf("native-gui smoke ok frames=%d source=%u rgba=%u export=ok export_png=ok export_qt=ok project=ok crop=ok reset=ok%s\n",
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
            QAction* clear = m_recentMenu->addAction(QString("Clear Recent Stacks"));
            connect(clear, &QAction::triggered, this, [this]() {
                m_recentStacks.clear();
                rebuildRecentMenu();
            });
        }
        m_recentMenu->setEnabled(!m_recentStacks.isEmpty());
    }

    QString serializeRecentStacks() const {
        QJsonArray root;
        for (const QStringList& stack : m_recentStacks) {
            QJsonArray item;
            for (const QString& path : stack) item.append(path);
            root.append(item);
        }
        return QString::fromUtf8(QJsonDocument(root).toJson(QJsonDocument::Compact));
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
        const QString theme = settings.value(QString("ui/theme"), QString("dark")).toString();
        if (theme == QString("dark")) {
            m_darkTheme = true;
        } else if (theme == QString("system")) {
            m_darkTheme = palette().color(QPalette::Window).lightness() < 128;
        } else {
            m_darkTheme = false;
        }
        m_method->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/method"), 1).toInt(), 0, m_method->count() - 1));
        m_radius->setValue(settings.value(QString("native-gui/radius"), 8).toInt());
        m_feather->setValue(settings.value(QString("native-gui/feather"), 3).toInt());
        m_smoothing->setValue(settings.value(QString("native-gui/smoothing"), 4.0).toDouble());
        m_align->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/align"), 0).toInt(), 0, m_align->count() - 1));
        m_exposure->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/exposure"), 0).toInt(), 0, m_exposure->count() - 1));
        m_threads->setValue(settings.value(QString("native-gui/threads"), 0).toInt());
        m_format->setCurrentIndex(std::clamp(
            settings.value(QString("native-gui/format"), 0).toInt(), 0, m_format->count() - 1));
        m_quality->setValue(std::clamp(
            settings.value(QString("native-gui/quality"), 90).toInt(), 1, 100));
        m_lastOpenDir = settings.value(QString("ui/last_stack_folder"), QString()).toString();
        if (m_lastOpenDir.isEmpty()) m_lastOpenDir = QDir::homePath();
        m_lastSaveDir = settings.value(QString("ui/last_image_save_dir"), QString()).toString();
        if (m_lastSaveDir.isEmpty()) m_lastSaveDir = QDir::homePath();
        const QByteArray geometry = settings.value(QString("native-gui/geometry")).toByteArray();
        if (!geometry.isEmpty()) restoreGeometry(geometry);
        m_recentStacks.clear();
        const QJsonDocument recent = QJsonDocument::fromJson(
            settings.value(QString("native-gui/recent_stacks")).toString().toUtf8());
        if (recent.isArray()) {
            for (const QJsonValue& value : recent.array()) {
                if (m_recentStacks.size() >= 8) break;
                QStringList stack;
                for (const QJsonValue& path : value.toArray()) {
                    const QString text = path.toString();
                    if (!text.isEmpty()) stack.append(text);
                }
                if (!stack.isEmpty()) m_recentStacks.append(stack);
            }
        }
        rebuildRecentMenu();
    }

    void saveSettings() const {
        const auto settingsPtr = openSettings();
        QSettings& settings = *settingsPtr;
        settings.setValue(QString("ui/theme"), m_darkTheme ? QString("dark") : QString("light"));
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
        settings.setValue(QString("ui/last_stack_folder"), m_lastOpenDir);
        settings.setValue(QString("ui/last_image_save_dir"), m_lastSaveDir);
        settings.setValue(QString("native-gui/recent_stacks"), serializeRecentStacks());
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
        m_align->setCurrentIndex(0);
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
        m_format->addItems(formats);
        m_format->setCurrentIndex(0);
        m_format->setToolTip("Export format: TIFF/PNG are lossless; JPEG/BMP/WebP are 8-bit.");
        form->addRow(QString("Export format"), m_format);
        m_quality = new QSpinBox(side);
        m_quality->setRange(1, 100);
        m_quality->setValue(90);
        m_quality->setToolTip("Encoder quality for JPEG and WebP.");
        form->addRow(QString("Quality"), m_quality);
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
        m_frameLabel->setStyleSheet("color:#8b93a5;");
        column->addWidget(m_frameLabel);
        m_wipeSplitSlider = new QSlider(Qt::Horizontal, side);
        m_wipeSplitSlider->setRange(0, 100);
        m_wipeSplitSlider->setValue(50);
        connect(m_wipeSplitSlider, &QSlider::valueChanged, this,
                [this](int value) { wipeSplitChanged(value); });
        column->addWidget(m_wipeSplitSlider);
        m_splitLabel = new QLabel(side);
        m_splitLabel->setStyleSheet("color:#8b93a5;");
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
                m_statusLabel->setText(QString("Crop selection ignored"));
            }
        });
        root->addWidget(side);
        root->addWidget(m_canvas, 1);
        setCentralWidget(central);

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
        fileMenu->addAction(openProjectAction);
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
        viewMenu->addSeparator();
        QAction* themeAction = new QAction(QString("Toggle &Theme"), this);
        connect(themeAction, &QAction::triggered, this, [this]() { toggleTheme(); });
        viewMenu->addAction(themeAction);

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
        connect(themeKeys, &QShortcut::activated, this, [this]() { toggleTheme(); });
        QShortcut* fitKeys = new QShortcut(QKeySequence("Ctrl+0"), this);
        connect(fitKeys, &QShortcut::activated, this, [this]() { m_canvas->fitToWindow(); });
        QShortcut* zoomInKeys = new QShortcut(QKeySequence("Ctrl+="), this);
        connect(zoomInKeys, &QShortcut::activated, this, [this]() { m_canvas->zoomBy(1.25); });
        QShortcut* zoomOutKeys = new QShortcut(QKeySequence("Ctrl+-"), this);
        connect(zoomOutKeys, &QShortcut::activated, this, [this]() { m_canvas->zoomBy(0.8); });
        QShortcut* wipeKeys = new QShortcut(QKeySequence("Ctrl+W"), this);
        connect(wipeKeys, &QShortcut::activated, this, [this]() { toggleWipe(); });

        m_statusLabel = new QLabel(this);
        m_statusLabel->setText("Ready — open a TIFF stack");
        m_statusLabel->setStyleSheet("color:#8b93a5;");
        statusBar()->addWidget(m_statusLabel, 1);
        m_progress = new QProgressBar(this);
        m_progress->setRange(0, 0);
        m_progress->setValue(0);
        m_progress->setTextVisible(false);
        statusBar()->addPermanentWidget(m_progress);
    }

    void toggleTheme() {
        m_darkTheme = !m_darkTheme;
        applyTheme();
    }

    void applyTheme() {
        QPalette pal;
        if (m_darkTheme) {
            pal.setColor(QPalette::Window, QColor(28, 30, 34));
            pal.setColor(QPalette::WindowText, QColor(228, 231, 236));
            pal.setColor(QPalette::Base, QColor(17, 19, 22));
            pal.setColor(QPalette::AlternateBase, QColor(32, 36, 42));
            pal.setColor(QPalette::Text, QColor(228, 231, 236));
            pal.setColor(QPalette::Button, QColor(42, 46, 52));
            pal.setColor(QPalette::ButtonText, QColor(228, 231, 236));
            pal.setColor(QPalette::Highlight, QColor(47, 128, 237));
            pal.setColor(QPalette::HighlightedText, QColor(255, 255, 255));
            pal.setColor(QPalette::PlaceholderText, QColor(125, 132, 145));
            pal.setColor(QPalette::ToolTipBase, QColor(28, 30, 34));
            pal.setColor(QPalette::ToolTipText, QColor(228, 231, 236));
        } else {
            pal.setColor(QPalette::Window, QColor(245, 247, 250));
            pal.setColor(QPalette::WindowText, QColor(31, 35, 41));
            pal.setColor(QPalette::Base, QColor(255, 255, 255));
            pal.setColor(QPalette::AlternateBase, QColor(238, 242, 247));
            pal.setColor(QPalette::Text, QColor(31, 35, 41));
            pal.setColor(QPalette::Button, QColor(238, 242, 247));
            pal.setColor(QPalette::ButtonText, QColor(31, 35, 41));
            pal.setColor(QPalette::Highlight, QColor(47, 128, 237));
            pal.setColor(QPalette::HighlightedText, QColor(255, 255, 255));
            pal.setColor(QPalette::PlaceholderText, QColor(95, 107, 122));
            pal.setColor(QPalette::ToolTipBase, QColor(245, 247, 250));
            pal.setColor(QPalette::ToolTipText, QColor(31, 35, 41));
        }
        pal.setColor(QPalette::Link, QColor(47, 128, 237));
        setPalette(pal);
        if (m_canvas) m_canvas->setTheme(m_darkTheme);
        setStyleSheet(m_darkTheme
            ? QString("QPushButton#primary { background:#2f80ed; color:#ffffff; border:none; border-radius:4px; padding:6px 12px; } QPushButton#primary:disabled { background:#3a4250; color:#9aa3b2; }")
            : QString("QPushButton#primary { background:#2f80ed; color:#ffffff; border:none; border-radius:4px; padding:6px 12px; } QPushButton#primary:disabled { background:#d7e3f4; color:#7d8a9a; }"));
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
    QSpinBox* m_threads = nullptr;
    QComboBox* m_format = nullptr;
    QSpinBox* m_quality = nullptr;
    QStringList m_stackPaths;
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
    bool m_darkTheme = true;
    QProgressBar* m_progress = nullptr;
    CanvasWidget* m_canvas = nullptr;
    int m_frameCount = 0;
    int m_wipeFrame = 0;
    int m_wipeSplitValue = 50;
    bool m_outputReady = false;
    int m_reportedState = -1;
    bool m_silent = false;
    bool m_cropActive = false;
    int m_cropX = 0;
    int m_cropY = 0;
    int m_cropW = 0;
    int m_cropH = 0;
    QAction* m_cropAction = nullptr;
    QAction* m_clearCropAction = nullptr;
};

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    QCoreApplication::setOrganizationName(QString("OpenFocus"));
    QCoreApplication::setApplicationName(QString("OpenFocus"));
    MainWindow window(settings_file());
    const QStringList args = QCoreApplication::arguments();
    if (window.runSmoke(args) || window.runShot(args)) return 0;
    QStringList inputs;
    for (int i = 1; i < args.size(); ++i) {
        if (!args.at(i).startsWith(QString("-"))) inputs.append(args.at(i));
    }
    window.show();
    if (!inputs.isEmpty()) {
        QCoreApplication::processEvents();
        window.openDropped(inputs);
    }
    return app.exec();
}

#include "native_gui_main.moc"
