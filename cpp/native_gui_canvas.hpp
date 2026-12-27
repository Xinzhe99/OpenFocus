#pragma once

#include <QByteArray>
#include <QImage>
#include <QPointF>
#include <QRect>
#include <QRectF>
#include <QStringList>
#include <QWidget>

#include <cstdint>
#include <vector>

#include "native_gui_annotation.hpp"
#include "native_gui_brush.hpp"
#include "native_gui_labels.hpp"
#include "native_gui_scalebar.hpp"
#include "native_gui_theme.hpp"
#include "openfocus_c_api.h"

class QPainter;
class QPaintEvent;
class QWheelEvent;
class QMouseEvent;
class QDragEnterEvent;
class QDropEvent;

class CanvasWidget final : public QWidget {
    Q_OBJECT
public:
    explicit CanvasWidget(of_session_t* session, QWidget* parent = nullptr);

    void setOutputReady(bool ready);
    QImage fullOutputImage();
    void setStoredOutput(const QImage& image);
    void setOutputComparison(const QImage& first, const QImage& second, bool enabled,
                             int orientation, double split);
    void setOutputComparisonSplit(double split, int orientation);
    bool outputComparisonActive() const;
    void setOutputDimensions(int width, int height);
    void setFrameCount(int count);
    void setCropRect(const QRect& rect);
    void setCropSelecting(bool on);
    int outputWidth() const;
    int outputHeight() const;
    void setSourcePreviewEnabled(bool on);
    void setWipeEnabled(bool on);
    void setWipeFrame(int frame);
    void setWipeSplit(double split);
    void setWipeOrientation(int orientation);
    void fitToWindow();
    void zoomBy(double factor);
    bool renderInto(int vw, int vh, QByteArray* out_rgba, quint32* out_checksum);
    bool renderSourceInto(int vw, int vh, QByteArray* out_rgba, quint32* out_checksum);
    QImage renderSourcePreviewSnapshot(int vw, int vh);
    void setUiTheme(openfocus::native_gui::ResolvedTheme theme);
    openfocus::native_gui::ResolvedTheme uiTheme() const;
    void setAnnotationSettings(const openfocus::native_gui::AnnotationSettings& settings);
    void setAnnotationMacroContext(const openfocus::native_gui::AnnotationMacroContext& context);
    void setLabelsSettings(const openfocus::native_gui::LabelsSettings& settings);
    void setScaleBarSettings(const openfocus::native_gui::ScaleBarSettings& settings);
    void setBrushSettings(const openfocus::native_gui::BrushSettings& settings);
    void setBrushMode(bool on);

signals:
    void filesDropped(const QStringList& paths);
    void cropSelected(const QRectF& rect);
    void brushDabPainted(const QPointF& normalized);

protected:
    void paintEvent(QPaintEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void leaveEvent(QEvent* event) override;
    void dragEnterEvent(QDragEnterEvent* event) override;
    void dropEvent(QDropEvent* event) override;

private:
    bool prepareFrame(int vw, int vh, bool forceSource);
    bool renderStoredImagesToBuffer(int vw, int vh, bool compare);
    bool renderIntoImpl(int vw, int vh, bool forceSource, QByteArray* out_rgba, quint32* out_checksum);
    void paintMessage(QPainter& painter, const QString& message) const;
    void paintSourceLabelsOverlay(QPainter& painter, bool wipeSource) const;
    QRectF sourceTargetRect() const;
    int sourceFrameIndex() const;
    int viewWidth() const;
    int viewHeight() const;
    double viewOriginX() const;
    double viewOriginY() const;
    QPointF canvasToSource(const QPointF& point) const;
    QPointF sourceToCanvas(const QPointF& point) const;
    QPointF clampToOutput(QPointF point) const;
    QRectF outputTargetRect() const;
    QPointF normalizeOutputPoint(const QPointF& point, const QRectF& target) const;
    void centerView();
    void clampView();
    bool ensureBuffer(size_t count);
    of_viewport_spec_t viewportSpec(int vw, int vh) const;
    of_wipe_spec_t wipeSpec() const;
    void convertToRgba(int vw, int vh);

    of_session_t* m_session = nullptr;
    bool m_hasOutput = false;
    bool m_wipeEnabled = false;
    QImage m_storedOutput;
    QImage m_compareFirst;
    QImage m_compareSecond;
    bool m_outputCompare = false;
    int m_compareOrientation = 0;
    double m_compareSplit = 0.5;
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
    openfocus::native_gui::ResolvedTheme m_uiTheme = openfocus::native_gui::ResolvedTheme::Dark;
    QPointF m_dragAnchor;
    openfocus::native_gui::AnnotationSettings m_annotation;
    openfocus::native_gui::AnnotationMacroContext m_annotationContext;
    openfocus::native_gui::LabelsSettings m_labels;
    openfocus::native_gui::ScaleBarSettings m_scalebar;
    openfocus::native_gui::BrushSettings m_brush;
    bool m_brushMode = false;
    bool m_brushPainting = false;
    bool m_brushHasHover = false;
    QPointF m_brushHover;
    QPointF m_brushLastEmit;
    std::vector<uint8_t> m_buffer;
    QByteArray m_rgba;
};
