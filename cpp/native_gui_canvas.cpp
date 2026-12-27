#include "native_gui_canvas.hpp"

#include "native_gui_i18n.hpp"

#include <QColor>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QEvent>
#include <QImage>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPen>
#include <QUrl>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>

CanvasWidget::CanvasWidget(of_session_t* session, QWidget* parent)
    : QWidget(parent), m_session(session) {
    setAcceptDrops(true);
    setFocusPolicy(Qt::StrongFocus);
    setMinimumSize(320, 240);
}

void CanvasWidget::setOutputReady(bool ready) {
    m_hasOutput = ready;
    if (!ready) { m_zoom = 1.0; m_srcX = 0.0; m_srcY = 0.0; }
    update();
}

void CanvasWidget::setStoredOutput(const QImage& image) {
    if (image.isNull()) m_storedOutput = QImage();
    else m_storedOutput = image.format() == QImage::Format_ARGB32
        ? image : image.convertToFormat(QImage::Format_ARGB32);
    update();
}

void CanvasWidget::setOutputComparison(const QImage& first, const QImage& second, bool enabled,
                                       int orientation, double split) {
    m_compareFirst = first.isNull() ? QImage()
        : (first.format() == QImage::Format_ARGB32 ? first : first.convertToFormat(QImage::Format_ARGB32));
    m_compareSecond = second.isNull() ? QImage()
        : (second.format() == QImage::Format_ARGB32 ? second : second.convertToFormat(QImage::Format_ARGB32));
    m_compareOrientation = orientation == 1 ? 1 : 0;
    m_compareSplit = std::clamp(split, 0.0, 1.0);
    m_outputCompare = enabled && !m_compareFirst.isNull() && !m_compareSecond.isNull();
    update();
}

void CanvasWidget::setOutputComparisonSplit(double split, int orientation) {
    m_compareSplit = std::clamp(split, 0.0, 1.0);
    m_compareOrientation = orientation == 1 ? 1 : 0;
    if (m_outputCompare) update();
}

bool CanvasWidget::outputComparisonActive() const { return m_outputCompare; }

QImage CanvasWidget::fullOutputImage() {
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

void CanvasWidget::setOutputDimensions(int width, int height) {
    m_outputW = width;
    m_outputH = height;
}

void CanvasWidget::setFrameCount(int count) { m_frameCount = count; }

void CanvasWidget::setCropRect(const QRect& rect) {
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

void CanvasWidget::setCropSelecting(bool on) {
    m_cropSelecting = on;
    m_selecting = false;
    m_selection = QRectF();
    if (on) setCursor(Qt::CrossCursor);
    else unsetCursor();
    update();
}

int CanvasWidget::outputWidth() const { return m_outputW; }
int CanvasWidget::outputHeight() const { return m_outputH; }
void CanvasWidget::setSourcePreviewEnabled(bool on) { m_sourcePreview = on; update(); }
void CanvasWidget::setWipeEnabled(bool on) { m_wipeEnabled = on; update(); }
void CanvasWidget::setWipeFrame(int frame) { m_wipeFrame = frame; update(); }
void CanvasWidget::setWipeSplit(double split) { m_wipeSplit = std::clamp(split, 0.0, 1.0); update(); }
void CanvasWidget::setWipeOrientation(int orientation) { m_orientation = orientation; update(); }
void CanvasWidget::setUiTheme(openfocus::native_gui::ResolvedTheme theme) {
    m_uiTheme = theme;
    update();
}
openfocus::native_gui::ResolvedTheme CanvasWidget::uiTheme() const { return m_uiTheme; }
void CanvasWidget::setAnnotationSettings(
        const openfocus::native_gui::AnnotationSettings& settings) {
    m_annotation = openfocus::native_gui::normalized_annotation_settings(settings);
    update();
}
void CanvasWidget::setAnnotationMacroContext(
        const openfocus::native_gui::AnnotationMacroContext& context) {
    m_annotationContext = context;
    update();
}
void CanvasWidget::setLabelsSettings(const openfocus::native_gui::LabelsSettings& settings) {
    m_labels = openfocus::native_gui::normalized_labels_settings(settings);
    update();
}
void CanvasWidget::setScaleBarSettings(
        const openfocus::native_gui::ScaleBarSettings& settings) {
    m_scalebar = openfocus::native_gui::normalized_scalebar_settings(settings);
    update();
}
void CanvasWidget::setBrushSettings(const openfocus::native_gui::BrushSettings& settings) {
    m_brush = openfocus::native_gui::normalized_brush_settings(settings);
    update();
}
void CanvasWidget::setBrushMode(bool on) {
    m_brushMode = on;
    m_brushPainting = false;
    if (!on) m_brushHasHover = false;
    setMouseTracking(on);
    if (on) setCursor(Qt::CrossCursor);
    else if (m_cropSelecting) setCursor(Qt::CrossCursor);
    else unsetCursor();
    update();
}
void CanvasWidget::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    const openfocus::native_gui::ThemeTokens tokens = openfocus::native_gui::theme_tokens(m_uiTheme);
    painter.fillRect(rect(), tokens.canvas);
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
    const bool showOutput = m_hasOutput && !m_sourcePreview && !m_wipeEnabled
        && !m_outputCompare && m_outputW > 0 && m_outputH > 0;
    const QRectF target = showOutput ? outputTargetRect() : QRectF();
    QImage paintedImage;
    const QImage* displayImage = &image;
    if (showOutput && target.width() > 0.0 && target.height() > 0.0
            && openfocus::native_gui::brush_active(m_brush)) {
        paintedImage = openfocus::native_gui::apply_brush_overlay(image, m_brush, target);
        if (!paintedImage.isNull()) displayImage = &paintedImage;
    }
    painter.drawImage(QPoint(0, 0), *displayImage);
    const openfocus::native_gui::LabelsSettings resolvedLabels =
        openfocus::native_gui::labels_active(m_labels)
            ? openfocus::native_gui::resolved_labels_settings(m_labels, m_annotationContext)
            : openfocus::native_gui::LabelsSettings{};
    if (showOutput
            && (openfocus::native_gui::labels_active(resolvedLabels)
                || openfocus::native_gui::annotation_active(m_annotation)
                || openfocus::native_gui::scalebar_active(m_scalebar))) {
        if (openfocus::native_gui::labels_active(resolvedLabels)) {
            openfocus::native_gui::paint_labels_overlay(
                painter, target, resolvedLabels, m_outputW, m_outputH);
        }
        const openfocus::native_gui::AnnotationSettings resolvedAnnotation =
            openfocus::native_gui::resolved_annotation_settings(m_annotation, m_annotationContext);
        if (openfocus::native_gui::annotation_active(resolvedAnnotation)) {
            openfocus::native_gui::paint_annotation_overlay(painter, target, resolvedAnnotation);
        }
        if (openfocus::native_gui::scalebar_active(m_scalebar) && target.width() > 0.0
                && target.height() > 0.0 && viewWidth() > 0 && viewHeight() > 0) {
            const double scale = std::min(target.width() / viewWidth(), target.height() / viewHeight());
            if (scale > 0.0) {
                openfocus::native_gui::ScaleBarSettings preview = m_scalebar;
                preview.umPerPixel /= scale;
                if (preview.fontSize > 0.0) preview.fontSize *= scale;
                openfocus::native_gui::paint_scalebar_overlay(painter, target, preview, displayImage);
            }
        }
    }
    if (m_sourcePreview || !m_hasOutput) {
        paintSourceLabelsOverlay(painter, false);
    } else if (!m_outputCompare && m_wipeEnabled) {
        paintSourceLabelsOverlay(painter, true);
    }
    if (m_cropSelecting && !m_selection.isNull() && !m_selection.isEmpty()) {
        const QRectF overlay(sourceToCanvas(m_selection.topLeft()),
                             sourceToCanvas(m_selection.bottomRight()));
        QColor accent = tokens.accent;
        accent.setAlpha(64);
        painter.fillRect(overlay, accent);
        painter.setPen(QPen(tokens.accent, 2));
        painter.setBrush(Qt::NoBrush);
        painter.drawRect(overlay);
    }
    if (m_brushMode && m_brushHasHover && showOutput && target.contains(m_brushHover)) {
        const double diameter = m_brush.diameter * std::min(target.width(), target.height());
        const double radius = std::max(2.0, diameter * 0.5);
        painter.save();
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.setBrush(Qt::NoBrush);
        painter.setPen(QPen(QColor(0, 0, 0, 210), 3.0));
        painter.drawEllipse(m_brushHover, radius, radius);
        painter.setPen(QPen(tokens.accent, 1.5));
        painter.drawEllipse(m_brushHover, radius, radius);
        painter.restore();
    }
}

void CanvasWidget::wheelEvent(QWheelEvent* event) {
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

void CanvasWidget::mousePressEvent(QMouseEvent* event) {
    if (!m_session || m_frameCount <= 0 || event->button() != Qt::LeftButton) { event->ignore(); return; }
    if (m_brushMode) {
        if (m_hasOutput && !m_sourcePreview && !m_wipeEnabled) {
            const QRectF target = outputTargetRect();
            if (target.width() > 0.0 && target.height() > 0.0 && target.contains(event->position())) {
                emit brushDabPainted(normalizeOutputPoint(event->position(), target));
                m_brushPainting = true;
                m_brushHover = event->position();
                m_brushHasHover = true;
                m_brushLastEmit = event->position();
                update();
            }
        }
        event->accept();
        return;
    }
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

void CanvasWidget::mouseMoveEvent(QMouseEvent* event) {
    if (m_brushMode) {
        const QRectF target = outputTargetRect();
        m_brushHover = event->position();
        m_brushHasHover = m_hasOutput && !m_sourcePreview && !m_wipeEnabled
            && target.width() > 0.0 && target.height() > 0.0 && target.contains(m_brushHover);
        if (m_brushPainting && (event->buttons() & Qt::LeftButton) && m_brushHasHover) {
            const double spacing = std::max(3.0, m_brush.diameter
                * std::min(target.width(), target.height()) * 0.35);
            const double dx = event->position().x() - m_brushLastEmit.x();
            const double dy = event->position().y() - m_brushLastEmit.y();
            if (std::hypot(dx, dy) >= spacing) {
                emit brushDabPainted(normalizeOutputPoint(event->position(), target));
                m_brushLastEmit = event->position();
            }
        }
        update();
        event->accept();
        return;
    }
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

void CanvasWidget::mouseReleaseEvent(QMouseEvent* event) {
    if (m_brushMode) {
        if (event->button() == Qt::LeftButton) {
            m_brushPainting = false;
            update();
            event->accept();
        } else {
            event->ignore();
        }
        return;
    }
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

void CanvasWidget::mouseDoubleClickEvent(QMouseEvent* event) {
    if (m_brushMode) { event->accept(); return; }
    if (m_cropSelecting) { event->accept(); return; }
    if (event->button() == Qt::LeftButton) { fitToWindow(); event->accept(); }
    else event->ignore();
}

void CanvasWidget::leaveEvent(QEvent* event) {
    if (m_brushMode) {
        m_brushHasHover = false;
        update();
    }
    QWidget::leaveEvent(event);
}

QRectF CanvasWidget::outputTargetRect() const {
    const QRectF region = m_cropActive ? QRectF(m_crop) : QRectF(0, 0, m_outputW, m_outputH);
    return QRectF(sourceToCanvas(region.topLeft()), sourceToCanvas(region.bottomRight()));
}

QPointF CanvasWidget::normalizeOutputPoint(const QPointF& point, const QRectF& target) const {
    if (target.width() <= 0.0 || target.height() <= 0.0) return QPointF(0.5, 0.5);
    return QPointF(std::clamp((point.x() - target.left()) / target.width(), 0.0, 1.0),
                   std::clamp((point.y() - target.top()) / target.height(), 0.0, 1.0));
}

void CanvasWidget::dragEnterEvent(QDragEnterEvent* event) {
    if (event->mimeData() && event->mimeData()->hasUrls()) event->accept();
    else event->ignore();
}

void CanvasWidget::dropEvent(QDropEvent* event) {
    if (!event->mimeData() || !event->mimeData()->hasUrls()) { event->ignore(); return; }
    QStringList paths;
    for (const QUrl& url : event->mimeData()->urls()) paths << url.toLocalFile();
    if (paths.isEmpty()) { event->ignore(); return; }
    emit filesDropped(paths);
    event->accept();
}

void CanvasWidget::fitToWindow() {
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

void CanvasWidget::zoomBy(double factor) {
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

bool CanvasWidget::renderInto(int vw, int vh, QByteArray* out_rgba, quint32* out_checksum) {
    return renderIntoImpl(vw, vh, false, out_rgba, out_checksum);
}

bool CanvasWidget::renderSourceInto(int vw, int vh, QByteArray* out_rgba, quint32* out_checksum) {
    return renderIntoImpl(vw, vh, true, out_rgba, out_checksum);
}

QImage CanvasWidget::renderSourcePreviewSnapshot(int vw, int vh) {
    if (!m_session || m_frameCount <= 0 || m_outputW <= 0 || m_outputH <= 0
            || vw <= 0 || vh <= 0) return {};
    const int viewW = viewWidth(), viewH = viewHeight();
    if (viewW <= 0 || viewH <= 0) return {};
    const double zoom = std::min(vw / static_cast<double>(viewW), vh / static_cast<double>(viewH));
    if (!(zoom > 0.0) || !std::isfinite(zoom)) return {};
    m_zoom = std::clamp(zoom, 0.05, 64.0);
    m_srcX = (viewW - vw / m_zoom) / 2.0;
    m_srcY = (viewH - vh / m_zoom) / 2.0;
    if (!prepareFrame(vw, vh, true)) return {};
    const QImage source(reinterpret_cast<const uchar*>(m_rgba.constData()), vw, vh,
                        static_cast<qsizetype>(vw) * 4, QImage::Format_RGBA8888);
    if (source.isNull()) return {};
    QImage snapshot = source.convertToFormat(QImage::Format_ARGB32);
    if (snapshot.isNull()) return {};
    QPainter painter(&snapshot);
    paintSourceLabelsOverlay(painter, false);
    painter.end();
    return snapshot;
}

bool CanvasWidget::prepareFrame(int vw, int vh, bool forceSource) {
    if (!m_session || m_frameCount <= 0 || vw <= 0 || vh <= 0) return false;
    if (!ensureBuffer(static_cast<size_t>(vw) * static_cast<size_t>(vh) * 4u)) return false;
    const of_viewport_spec_t vp = viewportSpec(vw, vh);
    const int frame = std::clamp(m_wipeFrame, 0, std::max(0, m_frameCount - 1));
    of_status_t rc = OF_STATUS_OK;
    if (forceSource || m_sourcePreview || !m_hasOutput) {
        rc = of_session_render_source_viewport_bgra(
            m_session, frame, m_buffer.data(), vw, vh, static_cast<int64_t>(vw) * 4, &vp, 0);
    } else if (m_outputCompare) {
        return renderStoredImagesToBuffer(vw, vh, true);
    } else if (m_wipeEnabled) {
        const of_wipe_spec_t wp = wipeSpec();
        rc = of_session_render_wipe_viewport_bgra(
            m_session, frame, m_buffer.data(), vw, vh, static_cast<int64_t>(vw) * 4, &vp, &wp, 0);
    } else if (!m_storedOutput.isNull()) {
        return renderStoredImagesToBuffer(vw, vh, false);
    } else {
        rc = of_session_render_output_viewport_bgra(
            m_session, m_buffer.data(), vw, vh, static_cast<int64_t>(vw) * 4, &vp, 0);
    }
    if (rc != OF_STATUS_OK) return false;
    convertToRgba(vw, vh);
    return true;
}

bool CanvasWidget::renderStoredImagesToBuffer(int vw, int vh, bool compare) {
    if (!ensureBuffer(static_cast<size_t>(vw) * static_cast<size_t>(vh) * 4u)) return false;
    QImage canvas(m_buffer.data(), vw, vh, vw * 4, QImage::Format_ARGB32);
    const of_viewport_spec_t vp = viewportSpec(vw, vh);
    canvas.fill(QColor(vp.bg_color.r, vp.bg_color.g, vp.bg_color.b));
    QPainter painter(&canvas);
    painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
    const auto drawOne = [&](const QImage& source) {
        if (source.isNull()) return;
        painter.save();
        painter.translate(-viewOriginX() * m_zoom, -viewOriginY() * m_zoom);
        painter.scale(m_zoom, m_zoom);
        painter.drawImage(QPointF(0.0, 0.0), source);
        painter.restore();
    };
    if (!compare) {
        drawOne(m_storedOutput);
    } else {
        const double split = std::clamp(m_compareSplit, 0.0, 1.0);
        if (m_compareOrientation == 0) {
            painter.save();
            painter.setClipRect(QRectF(0.0, 0.0, vw * split, vh));
            drawOne(m_compareFirst);
            painter.restore();
            painter.save();
            painter.setClipRect(QRectF(vw * split, 0.0, vw * (1.0 - split), vh));
            drawOne(m_compareSecond);
            painter.restore();
        } else {
            painter.save();
            painter.setClipRect(QRectF(0.0, 0.0, vw, vh * split));
            drawOne(m_compareFirst);
            painter.restore();
            painter.save();
            painter.setClipRect(QRectF(0.0, vh * split, vw, vh * (1.0 - split)));
            drawOne(m_compareSecond);
            painter.restore();
        }
        const QColor accent = openfocus::native_gui::theme_tokens(m_uiTheme).accent;
        painter.setPen(QPen(accent, 2.0));
        if (m_compareOrientation == 0) painter.drawLine(QPointF(vw * split, 0.0), QPointF(vw * split, vh));
        else painter.drawLine(QPointF(0.0, vh * split), QPointF(vw, vh * split));
    }
    painter.end();
    convertToRgba(vw, vh);
    return true;
}

bool CanvasWidget::renderIntoImpl(int vw, int vh, bool forceSource, QByteArray* out_rgba, quint32* out_checksum) {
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

void CanvasWidget::paintMessage(QPainter& painter, const QString& message) const {
    painter.setPen(openfocus::native_gui::theme_tokens(m_uiTheme).canvasText);
    painter.drawText(rect(), Qt::AlignCenter, openfocus::native_gui::translate_text(message));
}

QRectF CanvasWidget::sourceTargetRect() const {
    if (m_outputW <= 0 || m_outputH <= 0) return QRectF();
    return QRectF(sourceToCanvas(QPointF(0.0, 0.0)),
                  sourceToCanvas(QPointF(static_cast<double>(m_outputW),
                                         static_cast<double>(m_outputH)))).normalized();
}

int CanvasWidget::sourceFrameIndex() const {
    return std::clamp(m_wipeFrame, 0, std::max(0, m_frameCount - 1));
}

void CanvasWidget::paintSourceLabelsOverlay(QPainter& painter, bool wipeSource) const {
    if (!openfocus::native_gui::input_labels_active(m_labels)) return;
    const QRectF target = sourceTargetRect();
    if (target.width() <= 0.0 || target.height() <= 0.0) return;
    const openfocus::native_gui::LabelsSettings resolvedLabels =
        openfocus::native_gui::resolved_labels_settings(m_labels, m_annotationContext);
    if (!openfocus::native_gui::input_labels_active(resolvedLabels)) return;
    if (wipeSource) {
        const double split = std::clamp(m_wipeSplit, 0.0, 1.0);
        painter.save();
        if (m_orientation == 1) {
            const int splitY = std::clamp(static_cast<int>(std::lround(split * height())),
                                          0, height());
            painter.setClipRect(QRectF(0.0, 0.0, static_cast<double>(width()),
                                       static_cast<double>(std::max(0, splitY - 1))),
                                Qt::IntersectClip);
        } else {
            const int splitX = std::clamp(static_cast<int>(std::lround(split * width())),
                                          0, width());
            painter.setClipRect(QRectF(0.0, 0.0, static_cast<double>(std::max(0, splitX - 1)),
                                       static_cast<double>(height())),
                                Qt::IntersectClip);
        }
    }
    openfocus::native_gui::paint_input_labels_overlay(
        painter, target, resolvedLabels, m_outputW, m_outputH, sourceFrameIndex());
    if (wipeSource) painter.restore();
}

int CanvasWidget::viewWidth() const { return m_cropActive ? m_crop.width() : m_outputW; }
int CanvasWidget::viewHeight() const { return m_cropActive ? m_crop.height() : m_outputH; }
double CanvasWidget::viewOriginX() const { return (m_cropActive ? static_cast<double>(m_crop.x()) : 0.0) + m_srcX; }
double CanvasWidget::viewOriginY() const { return (m_cropActive ? static_cast<double>(m_crop.y()) : 0.0) + m_srcY; }

QPointF CanvasWidget::canvasToSource(const QPointF& point) const {
    return QPointF(viewOriginX() + point.x() / m_zoom, viewOriginY() + point.y() / m_zoom);
}

QPointF CanvasWidget::sourceToCanvas(const QPointF& point) const {
    return QPointF((point.x() - viewOriginX()) * m_zoom, (point.y() - viewOriginY()) * m_zoom);
}

QPointF CanvasWidget::clampToOutput(QPointF point) const {
    point.setX(std::clamp(point.x(), 0.0, static_cast<double>(std::max(0, m_outputW))));
    point.setY(std::clamp(point.y(), 0.0, static_cast<double>(std::max(0, m_outputH))));
    return point;
}

void CanvasWidget::centerView() {
    m_srcX = (viewWidth() - width() / m_zoom) / 2.0;
    m_srcY = (viewHeight() - height() / m_zoom) / 2.0;
}

void CanvasWidget::clampView() {
    if (viewWidth() <= 0 || viewHeight() <= 0 || !(m_zoom > 0.0)) return;
    const double span_x = viewWidth() - width() / m_zoom;
    const double span_y = viewHeight() - height() / m_zoom;
    m_srcX = std::clamp(m_srcX, std::min(0.0, span_x), std::max(0.0, span_x));
    m_srcY = std::clamp(m_srcY, std::min(0.0, span_y), std::max(0.0, span_y));
}

bool CanvasWidget::ensureBuffer(size_t count) {
    try {
        m_buffer.assign(count, static_cast<uint8_t>(0));
        m_rgba.resize(static_cast<qsizetype>(count));
    } catch (...) {
        return false;
    }
    return true;
}

of_viewport_spec_t CanvasWidget::viewportSpec(int vw, int vh) const {
    (void)vw;
    (void)vh;
    of_viewport_spec_t vp{};
    vp.struct_size = static_cast<uint32_t>(sizeof(vp));
    vp.interp = OF_INTERP_AUTO;
    vp.src_x = viewOriginX();
    vp.src_y = viewOriginY();
    vp.zoom = m_zoom;
    const QColor background = openfocus::native_gui::theme_tokens(m_uiTheme).canvas;
    vp.bg_color = of_bgra_color_t{
        static_cast<uint8_t>(background.blue()),
        static_cast<uint8_t>(background.green()),
        static_cast<uint8_t>(background.red()), 255};
    return vp;
}

of_wipe_spec_t CanvasWidget::wipeSpec() const {
    of_wipe_spec_t wp{};
    wp.struct_size = static_cast<uint32_t>(sizeof(wp));
    wp.orientation = m_orientation == 1 ? OF_WIPE_HORIZONTAL : OF_WIPE_VERTICAL;
    wp.peek = OF_WIPE_PEEK_NONE;
    wp.divider_thickness = 2;
    wp.split_pos = m_wipeSplit;
    const QColor accent = openfocus::native_gui::theme_tokens(m_uiTheme).accent;
    wp.divider_color = {static_cast<uint8_t>(accent.blue()), static_cast<uint8_t>(accent.green()),
        static_cast<uint8_t>(accent.red()), 255};
    return wp;
}

void CanvasWidget::convertToRgba(int vw, int vh) {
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
