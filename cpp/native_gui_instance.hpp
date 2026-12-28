#pragma once

#include <QObject>
#include <QString>
#include <QStringList>

#include <functional>
#include <memory>

namespace openfocus::native_gui {

// Smoke/shot/help/version and explicit opt-outs never forward or host; control
// launches skip forwarding so they stay independent but may still host the
// per-data-directory instance server when no normal primary owns it.
bool single_instance_disabled(const QStringList& args);
bool single_instance_control_mode(const QStringList& args);
QStringList single_instance_forward_paths(const QStringList& args);

// Prints usage for --help/-h or OPENFOCUS_NATIVE_VERSION for --version/-v
// without constructing QApplication. Returns 0 when handled, or -1 otherwise.
int handle_info_args(int argc, char** argv);

struct ShellImportLaunch {
    bool isShellImport = false;
    bool handled = false;
    QStringList paths;
    QString error;
};

// Windows Explorer out-of-process drop target launches the GUI with
// `--shell-import <request.json>`. Reads a bounded JSON array of paths only
// from a regular non-symlink file named openfocus-shell-*.json in the user's
// temp directory, removes the consumed request file, and forwards the decoded
// paths to a live primary unless single-instance is disabled or control mode
// directly starts this process as the primary.
ShellImportLaunch process_shell_import_launch(
    const QStringList& args, bool instanceDisabled, bool controlMode);
bool load_shell_import_request(const QString& requestPath, QStringList* paths, QString* error);
void cleanup_shell_import_request(const QString& requestPath);

class SingleInstance final : public QObject {
public:
    explicit SingleInstance(QObject* parent = nullptr);
    ~SingleInstance() override;
    SingleInstance(const SingleInstance&) = delete;
    SingleInstance& operator=(const SingleInstance&) = delete;

    // Client side: returns true when an existing primary accepted the launch
    // (including an empty path list to raise the window); false when none was
    // reachable and the caller should become the primary.
    static bool forwardIfRunning(const QStringList& paths, QString* error = nullptr);

    void setRaiseCallback(std::function<void()> raise);
    bool start(const std::function<void(const QStringList&)>& onPaths, QString* error = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

}  // namespace openfocus::native_gui
