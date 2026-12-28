#pragma once

#include <QString>
#include <QStringList>

#include <functional>

namespace openfocus::native_gui {

// Windows Explorer out-of-process drop target. The installed LocalServer32
// registration launches the stable root `OpenFocus.exe --shell-server`, which
// forwards to `openfocus-gui.exe --shell-server`; main handles that flag before
// constructing QApplication so no GUI platform plugin is loaded.
constexpr const char* kShellServerClsid = "{08A1D5C2-DB59-4A62-AC2B-ED9E960A986E}";

bool shell_server_args_requested(int argc, char** argv);
QString shell_server_executable_path();
int run_shell_server(const QString& executablePath, int timeoutMs = 60000);

namespace shell_server_testing {

using Launcher = std::function<bool(
    const QString& executablePath, const QStringList& arguments, QString* error)>;

struct Options {
    QString executablePath;
    QString clsid = QStringLiteral("{08A1D5C2-DB59-4A62-AC2B-ED9E960A986E}");
    int timeoutMs = 60000;
    bool showErrors = true;
    Launcher launcher;
};

// Runs the COM LocalServer registration/message-pump loop with injectable
// options. Used by the standalone helper test; production calls
// run_shell_server, which uses the fixed Explorer CLSID and detached launcher.
int run_server_with_options(const Options& options);

struct SelfTestResult {
    bool ok = false;
    bool factory_interfaces_ok = false;
    bool drop_ok = false;
    bool effect_copy = false;
    bool request_created = false;
    bool request_name_valid = false;
    bool request_in_temp = false;
    bool request_json_matches = false;
    bool request_consumed_by_launcher = false;
    bool executable_forwarded = false;
    bool request_args_forwarded = false;
    bool launch_failure_e_fail = false;
    bool launch_failure_effect_zero = false;
    bool launch_failure_cleaned = false;
    bool empty_selection_rejected = false;
    bool timeout_returned_zero = false;
    bool timeout_waited = false;
    qint64 timeout_elapsed_ms = 0;
    QString request_path;
    QString request_content;
    QString error;
};

// In-process COM class-factory + synthetic CF_HDROP IDataObject + timeout
// self-test. Returns structured results for the standalone test executable.
SelfTestResult run_self_test(const QString& executablePath, int timeoutMs = 150);

}  // namespace shell_server_testing

}  // namespace openfocus::native_gui
