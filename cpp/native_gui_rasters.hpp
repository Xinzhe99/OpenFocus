#pragma once

#include "openfocus_c_api.h"

#include <QList>
#include <QString>
#include <QStringList>

#include <filesystem>
#include <functional>

class QWidget;

namespace openfocus::native_gui {

// Raises Qt's QImageReader allocation ceiling to the largest temporary image
// a valid raster frame within kMaxRasterFrameBytes can require.
void configure_raster_decode_limits();

// Stack input classification. TIFF keeps the existing native TIFF path;
// raster inputs (PNG/JPEG/BMP/WebP) and mixed TIFF+raster stacks are decoded
// through Qt QImageReader and installed via the additive C ABI 1.8.0
// of_session_set_stack_rgb API without temp files.
bool is_tiff_stack_path(const QString& path);
bool is_raster_stack_path(const QString& path);
bool is_supported_stack_path(const QString& path);
bool is_supported_stack_extension(const std::filesystem::path& path);

// Installs `includedPaths` into `session`: all-TIFF uses the native TIFF stack
// API (with per-frame physical page indices from `includedPages` when provided,
// otherwise page 0 per path); raster/mixed decodes 8-bit RGB/grayscale or
// exact 16-bit frames (no alpha; bounded dimensions/frame count/total bytes)
// and calls of_session_set_stack_rgb with the original source paths.
// Returns false with a clear localized-ready error in *error on failure.
bool load_session_stack_from_paths(
    of_session_t* session,
    const QStringList& includedPaths,
    QString* error,
    const QList<int>& includedPages = QList<int>());

// Smoke coverage for GUI raster input: writes 3 PNG/JPEG fixtures, opens
// them through the GUI stack loader, verifies baseline/excluded/restored
// export bytes and a raster BatchWorker job, then cleans up fixtures.
bool run_raster_smoke_or_exit(
    QWidget* parent,
    const QString& basePath,
    const std::function<bool(const QStringList&, const QList<int>&)>& openRasterPaths,
    const std::function<bool()>& renderStack,
    const std::function<bool(const QString&)>& exportFn);

}  // namespace openfocus::native_gui
