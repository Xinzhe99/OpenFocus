#pragma once

#include <QByteArray>
#include <QImage>
#include <QString>

#include <functional>

class QComboBox;
class QWidget;

namespace openfocus::native_gui {

// Native flat/single-layer Adobe PSD v1 writer (8-bit RGB, PackBits/RLE).
// The native subset writes one visible merged layer plus the merged composite;
// layered winner masks, ICC/EXIF/XMP resources, and PSB remain unsupported.
QByteArray encode_psd_rgb(const QImage& image, const QString& layerName = QString(),
                          QString* error = nullptr);
bool write_psd_rgb(const QImage& image, const QString& path,
                   const QString& layerName = QString(), QString* error = nullptr);

// Parses a PSD and decodes the RLE-compressed merged RGB composite (for smoke/tests).
bool decode_psd_merged_rgb(const QByteArray& bytes, QImage* image, QString* error = nullptr);

bool run_psd_smoke_or_exit(
    QWidget* parent,
    QComboBox* formatCombo,
    int psdFormatCode,
    const std::function<bool(const QString&)>& exportFn,
    const QString& basePath);

}  // namespace openfocus::native_gui
