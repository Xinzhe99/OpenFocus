#include "native_gui_shell_server.hpp"

#include <QString>

#include <cstdio>

using namespace openfocus::native_gui;

int main() {
#ifndef Q_OS_WIN
    const shell_server_testing::SelfTestResult result =
        shell_server_testing::run_self_test(QString(), 0);
    std::printf("shell-server test skipped on non-Windows: %s\n",
                result.error.toUtf8().constData());
    return 0;
#else
    const QString executable = QStringLiteral("C:/OpenFocus/openfocus-gui.exe");
    const shell_server_testing::SelfTestResult result =
        shell_server_testing::run_self_test(executable, 150);
    const struct {
        const char* name;
        bool ok;
    } checks[] = {
        {"factory_interfaces_ok", result.factory_interfaces_ok},
        {"drop_ok", result.drop_ok},
        {"effect_copy", result.effect_copy},
        {"request_created", result.request_created},
        {"request_name_valid", result.request_name_valid},
        {"request_in_temp", result.request_in_temp},
        {"request_json_matches", result.request_json_matches},
        {"request_consumed_by_launcher", result.request_consumed_by_launcher},
        {"executable_forwarded", result.executable_forwarded},
        {"request_args_forwarded", result.request_args_forwarded},
        {"launch_failure_e_fail", result.launch_failure_e_fail},
        {"launch_failure_effect_zero", result.launch_failure_effect_zero},
        {"launch_failure_cleaned", result.launch_failure_cleaned},
        {"empty_selection_rejected", result.empty_selection_rejected},
        {"timeout_returned_zero", result.timeout_returned_zero},
        {"timeout_waited", result.timeout_waited},
    };
    bool ok = result.ok;
    char serverArg[] = "--shell-server";
    char smokeArg[] = "--smoke";
    char controlArg[] = "--control";
    char* serverOnly[] = {const_cast<char*>("openfocus-gui.exe"), serverArg};
    char* serverSmoke[] = {const_cast<char*>("openfocus-gui.exe"), serverArg, smokeArg};
    char* serverControl[] = {const_cast<char*>("openfocus-gui.exe"), serverArg, controlArg};
    char* smokeOnly[] = {const_cast<char*>("openfocus-gui.exe"), smokeArg};
    const bool argsCheck = shell_server_args_requested(2, serverOnly)
        && !shell_server_args_requested(3, serverSmoke)
        && !shell_server_args_requested(3, serverControl)
        && !shell_server_args_requested(2, smokeOnly);
    std::printf("args_bypass=%s\n", argsCheck ? "ok" : "FAIL");
    ok = ok && argsCheck;
    for (const auto& check : checks) {
        std::printf("%s=%s\n", check.name, check.ok ? "ok" : "FAIL");
        ok = ok && check.ok;
    }
    std::printf("timeout_elapsed_ms=%lld\n", static_cast<long long>(result.timeout_elapsed_ms));
    if (!result.request_path.isEmpty()) {
        std::printf("request_path=%s\n", result.request_path.toUtf8().constData());
    }
    if (!result.error.isEmpty()) {
        std::fprintf(stderr, "shell-server test: %s\n", result.error.toUtf8().constData());
    }
    return ok ? 0 : 1;
#endif
}
