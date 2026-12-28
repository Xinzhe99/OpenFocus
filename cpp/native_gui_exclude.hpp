#pragma once

#include <QJsonObject>
#include <QJsonValue>
#include <QList>
#include <QString>
#include <QStringList>

#include <functional>

class QMenu;
class QWidget;

namespace openfocus::native_gui {

// Expands directory entries the same way the native session does (natural
// filename order, immediate .tif/.tiff files) while keeping file inputs in
// their given order. The returned list is the stable original stack index map.
bool resolve_stack_frames(
    const QStringList& inputs,
    QStringList* originalPaths,
    QString* error = nullptr);

// Expands resolved file paths into one entry per source frame: multi-page TIFF
// files contribute their non-auxiliary physical pages (via the native TIFF
// page API) and other files contribute page 0. `framePaths` keeps `resolvedPaths`
// order, repeating a TIFF path once per selected page.
bool expand_stack_pages(
    const QStringList& resolvedPaths,
    QStringList* framePaths,
    QList<int>* framePages,
    QString* error = nullptr);

// Strictly validates and normalizes original stack indices: integers only,
// no out-of-range entries, sorted/unique, and at least one frame included.
bool normalize_excluded_frames(
    const QList<int>& excluded,
    int frameCount,
    QList<int>* normalized,
    QString* error = nullptr);

bool parse_excluded_frames(
    const QJsonValue& value,
    int frameCount,
    QList<int>* excluded,
    QString* error = nullptr);

void store_excluded_frames(QJsonObject* settings, const QList<int>& excluded);

bool included_paths_for_exclusions(
    const QStringList& originalPaths,
    const QList<int>& excluded,
    QStringList* includedPaths,
    QString* error = nullptr);

bool is_excluded_frame(const QList<int>& excluded, int originalIndex);
int included_index_for_original(const QList<int>& excluded, int originalIndex);
int first_included_original_index(
    const QStringList& originalPaths,
    const QList<int>& excluded);

bool toggle_excluded_frame(
    const QList<int>& excluded,
    int originalIndex,
    int frameCount,
    QList<int>* updated,
    QString* error = nullptr);

void install_exclude_controls(
    QWidget* parent,
    QMenu* menu,
    std::function<bool(const QList<int>&)> applyExcluded,
    std::function<int()> currentFrame = {});

void set_exclude_stack(
    QWidget* parent,
    const QStringList& originalPaths,
    const QList<int>& excluded);
QStringList exclude_original_paths(const QWidget* parent);
QList<int> exclude_snapshot(const QWidget* parent);

bool run_exclude_smoke_or_exit(
    QWidget* parent,
    const std::function<bool(const QList<int>&)>& applyExcluded,
    const std::function<bool()>& renderStack,
    const std::function<bool(const QString&)>& exportFn,
    const QString& basePath,
    const std::function<bool(const QString&)>& saveProject = {},
    const std::function<bool(const QString&)>& openProject = {});

}  // namespace openfocus::native_gui
