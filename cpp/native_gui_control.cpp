#include "native_gui_control.hpp"
#include "native_gui_control_commands.hpp"

#include <QAbstractButton>
#include <QAbstractSpinBox>
#include <QAction>
#include <QApplication>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QGroupBox>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QPair>
#include <QPlainTextEdit>
#include <QPoint>
#include <QProgressBar>
#include <QSpinBox>
#include <QSlider>
#include <QStackedWidget>
#include <QTabWidget>
#include <QTextEdit>
#include <QCoreApplication>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QLocalServer>
#include <QLocalSocket>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QPointer>
#include <QRandomGenerator>
#include <QSysInfo>
#include <QTimer>
#include <QUuid>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <typeinfo>
#include <utility>
#if defined(__GNUG__) || defined(__clang__)
#include <cxxabi.h>
#endif

#ifdef Q_OS_WIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <sddl.h>
#include <vector>
#else
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace openfocus::native_gui {
namespace {

constexpr qint64 kMaxLine = 1024 * 1024;
constexpr int kDefaultTreeDepth = 8;
constexpr int kMaxTreeDepth = 16;
constexpr int kMaxTreeNodes = 4096;
constexpr int kMaxFindDepth = 24;
constexpr int kMaxFindVisited = 20000;
constexpr int kMaxFindMatches = 256;
constexpr int kMaxPathSearchDepth = 64;
constexpr int kMaxPathSearchVisited = 4096;
constexpr int kMaxWidgetPathChars = 4096;
constexpr int kMaxWidgetPathSegments = 64;
constexpr int kMaxWidgetSetTextChars = 65536;
const QString kSchema = QStringLiteral("openfocus/control/1");
const QStringList kCommands = {
    QStringLiteral("ping"), QStringLiteral("app.info"), QStringLiteral("app.state"),
    QStringLiteral("app.quit"), QStringLiteral("stack.load"), QStringLiteral("stack.frames"),
    QStringLiteral("stack.clear"), QStringLiteral("stack.include"), QStringLiteral("method.set"),
    QStringLiteral("method.parameters"), QStringLiteral("align.set"), QStringLiteral("option.set"),
    QStringLiteral("render.start"), QStringLiteral("render.cancel"), QStringLiteral("render.state"),
    QStringLiteral("render.result"), QStringLiteral("output.list"), QStringLiteral("output.select"),
    QStringLiteral("output.display"), QStringLiteral("output.export"), QStringLiteral("output.delete"),
    QStringLiteral("project.save"), QStringLiteral("project.open"), QStringLiteral("dialog.open"),
    QStringLiteral("dialog.list"), QStringLiteral("dialog.close"), QStringLiteral("dialog.accept"),
    QStringLiteral("dialog.reject"), QStringLiteral("dialog.file"), QStringLiteral("dialog.color"),
    QStringLiteral("batch.state"), QStringLiteral("batch.cancel"), QStringLiteral("ui.actions"),
    QStringLiteral("ui.trigger"), QStringLiteral("ui.tree"), QStringLiteral("ui.find"),
    QStringLiteral("ui.click"), QStringLiteral("ui.set"), QStringLiteral("ui.grab"),
    QStringLiteral("ui.context"), QStringLiteral("ui.focus"), QStringLiteral("ui.mouse"),
    QStringLiteral("ui.key"), QStringLiteral("ui.type"), QStringLiteral("ui.menu"),
};
const QStringList kSupported = {
    QStringLiteral("ping"), QStringLiteral("app.info"), QStringLiteral("app.state"),
    QStringLiteral("app.quit"), QStringLiteral("stack.load"), QStringLiteral("stack.frames"),
    QStringLiteral("stack.clear"), QStringLiteral("stack.include"), QStringLiteral("method.set"),
    QStringLiteral("method.parameters"), QStringLiteral("align.set"), QStringLiteral("option.set"),
    QStringLiteral("render.start"), QStringLiteral("render.cancel"), QStringLiteral("render.state"),
    QStringLiteral("render.result"), QStringLiteral("output.list"), QStringLiteral("output.select"),
    QStringLiteral("output.display"), QStringLiteral("output.export"), QStringLiteral("output.delete"),
    QStringLiteral("project.save"), QStringLiteral("project.open"),
    QStringLiteral("batch.state"), QStringLiteral("batch.cancel"),
    QStringLiteral("dialog.list"), QStringLiteral("dialog.close"),
    QStringLiteral("ui.actions"), QStringLiteral("ui.trigger"), QStringLiteral("ui.tree"),
    QStringLiteral("ui.find"), QStringLiteral("ui.context"), QStringLiteral("ui.click"),
    QStringLiteral("ui.set"),
};

QString expand_home(QString path) {
    if (path == QStringLiteral("~")) return QDir::homePath();
    if (path.startsWith(QStringLiteral("~/"))) return QDir::home().filePath(path.mid(2));
    return path;
}

QString discovery_path() {
    const QString override = qEnvironmentVariable("OPENFOCUS_CONTROL_FILE");
    if (!override.isEmpty()) return QDir::cleanPath(expand_home(override));
    const QString dataOverride = qEnvironmentVariable("OPENFOCUS_DATA_DIR");
    if (!dataOverride.isEmpty()) {
        return QDir(QDir::cleanPath(expand_home(dataOverride))).filePath(QStringLiteral("control.json"));
    }
    const QString appDir = QCoreApplication::applicationDirPath();
    for (const QString& base : {appDir, QDir::cleanPath(appDir + QStringLiteral("/.."))}) {
        if (!QFileInfo(QDir(base).filePath(QStringLiteral("OpenFocus.portable"))).exists()) continue;
        return QDir(base).filePath(QStringLiteral("OpenFocusData/control.json"));
    }
#ifdef Q_OS_WIN
    const QString appData = qEnvironmentVariable("APPDATA");
    const QString root = appData.isEmpty() ? QDir::home().filePath(QStringLiteral("AppData/Roaming"))
                                           : appData;
    return QDir(root).filePath(QStringLiteral("OpenFocus/control.json"));
#elif defined(Q_OS_MACOS)
    return QDir::home().filePath(QStringLiteral("Library/Application Support/OpenFocus/control.json"));
#else
    const QString xdg = qEnvironmentVariable("XDG_DATA_HOME");
    const QString root = xdg.isEmpty() ? QDir::home().filePath(QStringLiteral(".local/share")) : xdg;
    return QDir(root).filePath(QStringLiteral("OpenFocus/control.json"));
#endif
}

QString random_token() {
    return QUuid::createUuid().toString(QUuid::WithoutBraces).remove(QLatin1Char('-')).toLower();
}

bool write_private_file(const QString& path, const QByteArray& data, QString* error) {
#ifdef Q_OS_WIN
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) {
        if (error) *error = QStringLiteral("OpenProcessToken failed: ") + qt_error_string(GetLastError());
        return false;
    }
    DWORD size = 0;
    GetTokenInformation(token, TokenUser, nullptr, 0, &size);
    std::vector<BYTE> buffer(size);
    if (!size || !GetTokenInformation(token, TokenUser, buffer.data(), size, &size)) {
        if (error) *error = QStringLiteral("GetTokenInformation failed: ") + qt_error_string(GetLastError());
        CloseHandle(token);
        return false;
    }
    const auto* user = reinterpret_cast<TOKEN_USER*>(buffer.data());
    LPWSTR sid = nullptr;
    if (!ConvertSidToStringSidW(user->User.Sid, &sid)) {
        if (error) *error = QStringLiteral("ConvertSidToStringSidW failed: ") + qt_error_string(GetLastError());
        CloseHandle(token);
        return false;
    }
    const QString sddl = QStringLiteral("D:P(A;;FA;;;") + QString::fromWCharArray(sid) + QStringLiteral(")");
    LocalFree(sid);
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(
            reinterpret_cast<LPCWSTR>(sddl.utf16()), SDDL_REVISION_1, &descriptor, nullptr)) {
        if (error) *error = QStringLiteral("Security descriptor failed: ") + qt_error_string(GetLastError());
        CloseHandle(token);
        return false;
    }
    SECURITY_ATTRIBUTES attributes{sizeof(SECURITY_ATTRIBUTES), descriptor, FALSE};
    const std::wstring nativePath = path.toStdWString();
    HANDLE file = CreateFileW(nativePath.c_str(), GENERIC_WRITE, 0, &attributes, CREATE_NEW,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    LocalFree(descriptor);
    CloseHandle(token);
    if (file == INVALID_HANDLE_VALUE) {
        if (error) *error = QStringLiteral("CreateFileW failed: ") + qt_error_string(GetLastError());
        return false;
    }
    DWORD written = 0;
    const BOOL ok = WriteFile(file, data.constData(), static_cast<DWORD>(data.size()), &written, nullptr);
    CloseHandle(file);
    if (!ok || written != static_cast<DWORD>(data.size())) {
        if (error) *error = QStringLiteral("Could not write discovery file: ") + qt_error_string(GetLastError());
        return false;
    }
    return true;
#else
    const QByteArray encoded = QFile::encodeName(path);
    const int fd = ::open(encoded.constData(), O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd < 0) {
        if (error) *error = QString::fromLocal8Bit(std::strerror(errno));
        return false;
    }
    const char* ptr = data.constData();
    ssize_t remaining = static_cast<ssize_t>(data.size());
    while (remaining > 0) {
        const ssize_t n = ::write(fd, ptr, static_cast<size_t>(remaining));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        ptr += n;
        remaining -= n;
    }
    const int closeRc = ::close(fd);
    if (remaining != 0 || closeRc != 0) {
        if (error) *error = QStringLiteral("Could not write discovery file");
        return false;
    }
    return true;
#endif
}

bool write_discovery(const QString& path, const QString& socketName, const QString& token,
                     const QString& version, QString* error) {
    const QFileInfo info(path);
    if (!QDir().mkpath(info.absolutePath())) {
        if (error) *error = QStringLiteral("Could not create control directory: ") + info.absolutePath();
        return false;
    }
    QJsonObject payload{
        {QStringLiteral("schema"), kSchema},
        {QStringLiteral("version"), version},
        {QStringLiteral("pid"), static_cast<double>(QCoreApplication::applicationPid())},
        {QStringLiteral("socket"), socketName},
        {QStringLiteral("token"), token},
        {QStringLiteral("started_at"),
         QDateTime::currentDateTime().toString(QStringLiteral("yyyy-MM-ddTHH:mm:ss"))},
    };
    const QByteArray data = QJsonDocument(payload).toJson(QJsonDocument::Indented);
    const QString temporary = info.absolutePath() + QStringLiteral("/.") + info.fileName()
        + QStringLiteral(".") + token + QStringLiteral(".tmp");
    QString writeError;
    if (!write_private_file(temporary, data, &writeError)) {
        QFile::remove(temporary);
        if (error) *error = writeError;
        return false;
    }
    QFile::remove(path);
    if (!QFile::rename(temporary, path)) {
        QFile::remove(temporary);
        if (error) *error = QStringLiteral("Could not publish control file: ") + path;
        return false;
    }
    return true;
}

void clear_discovery(const QString& path, qint64 pid) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) return;
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll());
    file.close();
    if (!doc.isObject()) return;
    if (doc.object().value(QStringLiteral("pid")).toInteger(-1) != pid) return;
    QFile::remove(path);
}

QString method_id(int index) {
    static const QStringList ids = {
        QStringLiteral("openfocus_a"), QStringLiteral("openfocus_b"), QStringLiteral("openfocus_c"),
    };
    return ids.value(std::clamp(index, 0, 2), QStringLiteral("openfocus_b"));
}

QString method_label(int index) {
    static const QStringList labels = {
        QStringLiteral("OpenFocus A"), QStringLiteral("OpenFocus B"), QStringLiteral("OpenFocus C"),
    };
    return labels.value(std::clamp(index, 0, 2), QStringLiteral("OpenFocus B"));
}

QString align_id(int index) {
    static const QStringList ids = {
        QStringLiteral("none"), QStringLiteral("ecc"), QStringLiteral("openfocus"),
    };
    return ids.value(std::clamp(index, 0, 2), QStringLiteral("none"));
}

bool first_frame_info(const ControlSnapshot& snap, of_tiff_info_t* info) {
    if (!snap.session || of_session_frame_count(snap.session) <= 0) return false;
    *info = of_tiff_info_t{};
    return of_session_frame_info(snap.session, 0, info) == OF_STATUS_OK;
}

QJsonValue shape_value(const of_tiff_info_t& info, bool available) {
    if (!available) return QJsonValue::Null;
    return QJsonArray{static_cast<qint64>(info.height), static_cast<qint64>(info.width), 3};
}

QJsonValue dtype_value(const of_tiff_info_t& info, bool available) {
    if (!available) return QJsonValue::Null;
    return info.bits_per_sample > 8 ? QStringLiteral("uint16") : QStringLiteral("uint8");
}

QJsonObject stack_info(const ControlSnapshot& snap) {
    QJsonArray names;
    QJsonArray included;
    for (int i = 0; i < snap.stackPaths.size(); ++i) {
        names.append(QFileInfo(snap.stackPaths.at(i)).fileName());
        if (!snap.excludedFrames.contains(i)) included.append(i);
    }
    const int count = static_cast<int>(snap.stackPaths.size());
    of_tiff_info_t info{};
    const bool hasInfo = first_frame_info(snap, &info);
    QString folder;
    if (!snap.stackPaths.isEmpty()) folder = QFileInfo(snap.stackPaths.first()).absolutePath();
    return QJsonObject{
        {QStringLiteral("count"), count},
        {QStringLiteral("names"), names},
        {QStringLiteral("included"), included},
        {QStringLiteral("folder"), folder},
        {QStringLiteral("scale"), 1.0},
        {QStringLiteral("shape"), shape_value(info, hasInfo)},
        {QStringLiteral("dtype"), dtype_value(info, hasInfo)},
    };
}

QJsonObject load_info(const ControlSnapshot& snap) {
    return QJsonObject{
        {QStringLiteral("id"), snap.loadId},
        {QStringLiteral("active"), false},
        {QStringLiteral("finished"), snap.loadFinished},
        {QStringLiteral("error"), snap.loadError.isEmpty() ? QJsonValue(QJsonValue::Null)
                                                           : QJsonValue(snap.loadError)},
        {QStringLiteral("baseline_count"), snap.loadBaseline},
    };
}

QString render_state_name(const of_session_render_state_t& state, bool outputReady) {
    switch (state.state) {
    case OF_SESSION_STATE_RUNNING: return QStringLiteral("rendering");
    case OF_SESSION_STATE_COMPLETED: return QStringLiteral("done");
    case OF_SESSION_STATE_CANCELLED: return QStringLiteral("cancelled");
    case OF_SESSION_STATE_FAILED: return QStringLiteral("error");
    case OF_SESSION_STATE_IDLE:
    default: return outputReady ? QStringLiteral("done") : QStringLiteral("idle");
    }
}

QJsonObject render_state(const ControlSnapshot& snap) {
    of_session_render_state_t state{};
    state.struct_size = sizeof(state);
    if (snap.session) of_session_get_render_state(snap.session, &state);
    const bool busy = state.state == OF_SESSION_STATE_RUNNING;
    const QString name = render_state_name(state, snap.outputReady);
    QJsonValue stage = QJsonValue::Null;
    if (busy && state.stage[0] != '\0') stage = QString::fromUtf8(state.stage);
    QJsonValue progress = QJsonValue::Null;
    if (busy && state.total_frames > 0) {
        progress = QJsonObject{{QStringLiteral("done"), state.current_frame},
                               {QStringLiteral("total"), state.total_frames}};
    }
    const QString errorText = QString::fromUtf8(state.last_error);
    QJsonValue error = errorText.isEmpty() ? QJsonValue::Null : QJsonValue(errorText);
    QJsonValue result = QJsonValue::Null;
    if (name == QStringLiteral("done") || snap.outputReady) {
        of_tiff_info_t info{};
        const bool hasInfo = first_frame_info(snap, &info);
        const QJsonValue dtype = dtype_value(info, hasInfo);
        result = QJsonObject{
            {QStringLiteral("width"), snap.outputWidth},
            {QStringLiteral("height"), snap.outputHeight},
            {QStringLiteral("bits_per_sample"), hasInfo ? info.bits_per_sample : 0},
            {QStringLiteral("shape"),
             hasInfo ? QJsonValue(QJsonArray{static_cast<qint64>(snap.outputHeight),
                                             static_cast<qint64>(snap.outputWidth), 3})
                     : QJsonValue(QJsonValue::Null)},
            {QStringLiteral("dtype"), dtype},
            {QStringLiteral("elapsed_ms"), state.elapsed_ms},
        };
    }
    return QJsonObject{
        {QStringLiteral("state"), name},
        {QStringLiteral("render_id"), snap.renderId},
        {QStringLiteral("busy"), busy},
        {QStringLiteral("stage"), stage},
        {QStringLiteral("progress"), progress},
        {QStringLiteral("method"), method_id(snap.methodIndex)},
        {QStringLiteral("preview"), false},
        {QStringLiteral("result"), result},
        {QStringLiteral("error"), error},
    };
}

int output_count(const ControlSnapshot& snap) {
    if (!snap.outputs.empty()) return static_cast<int>(snap.outputs.size());
    return snap.outputReady ? 1 : 0;
}

QJsonObject output_list(const ControlSnapshot& snap) {
    QJsonArray records;
    of_tiff_info_t info{};
    const bool hasInfo = first_frame_info(snap, &info);
    if (!snap.outputs.empty()) {
        for (int i = 0; i < static_cast<int>(snap.outputs.size()); ++i) {
            const ControlOutputInfo& output = snap.outputs[static_cast<size_t>(i)];
            records.append(QJsonObject{
                {QStringLiteral("index"), i},
                {QStringLiteral("id"), output.id},
                {QStringLiteral("label"), output.label},
                {QStringLiteral("kind"), QJsonValue::Null},
                {QStringLiteral("exported"), false},
                {QStringLiteral("retouchable"), false},
                {QStringLiteral("export_path"), QJsonValue::Null},
                {QStringLiteral("shape"),
                 QJsonArray{static_cast<qint64>(output.height), static_cast<qint64>(output.width), 3}},
                {QStringLiteral("dtype"),
                 output.bits_per_sample > 8 ? QStringLiteral("uint16") : QStringLiteral("uint8")},
            });
        }
    } else if (snap.outputReady) {
        records.append(QJsonObject{
            {QStringLiteral("index"), 0},
            {QStringLiteral("label"), QStringLiteral("Fused output")},
            {QStringLiteral("kind"), QJsonValue::Null},
            {QStringLiteral("exported"), false},
            {QStringLiteral("retouchable"), false},
            {QStringLiteral("export_path"), QJsonValue::Null},
            {QStringLiteral("shape"),
             QJsonArray{static_cast<qint64>(snap.outputHeight), static_cast<qint64>(snap.outputWidth), 3}},
            {QStringLiteral("dtype"), dtype_value(info, hasInfo)},
        });
    }
    const int count = output_count(snap);
    int selected = snap.selectedOutput;
    if (selected < 0 || selected >= count) selected = count > 0 ? 0 : -1;
    return QJsonObject{
        {QStringLiteral("count"), count},
        {QStringLiteral("selected"), selected},
        {QStringLiteral("records"), records},
    };
}

QJsonObject batch_state(const ControlSnapshot& snap) {
    return QJsonObject{
        {QStringLiteral("busy"), snap.batchActive},
        {QStringLiteral("results"), QJsonValue::Null},
        {QStringLiteral("error"), QJsonValue::Null},
    };
}

QJsonObject app_state(const ControlSnapshot& snap) {
    const QJsonObject stack = stack_info(snap);
    const int outputs = output_count(snap);
    const QString method = method_id(snap.methodIndex);
    int selected = snap.selectedOutput;
    if (selected < 0 || selected >= outputs) selected = outputs > 0 ? 0 : -1;
    return QJsonObject{
        {QStringLiteral("stack"), stack},
        {QStringLiteral("method"),
         QJsonObject{{QStringLiteral("id"), method},
                     {QStringLiteral("label"), method_label(snap.methodIndex)},
                     {QStringLiteral("unavailable_reason"), QJsonValue::Null},
                     {QStringLiteral("parameters"),
                      control_method_parameters(snap, method).value(QStringLiteral("parameters"))}}},
        {QStringLiteral("alignment"),
         QJsonObject{{QStringLiteral("id"), align_id(snap.alignIndex)},
                     {QStringLiteral("parameters"), QJsonObject{}}}},
        {QStringLiteral("options"),
         QJsonObject{{QStringLiteral("base_correct"), snap.baseCorrect},
                     {QStringLiteral("exposure_match"), snap.exposureMatch},
                     {QStringLiteral("reverse_order"), snap.reverseOrder},
                     {QStringLiteral("sharpen_output"), snap.sharpenOutput},
                     {QStringLiteral("sharpen_strength"), snap.sharpenStrength},
                     {QStringLiteral("preview"), snap.previewDefault},
                     {QStringLiteral("thread_count"), snap.threadCount}}},
        {QStringLiteral("render"), render_state(snap)},
        {QStringLiteral("outputs"),
         QJsonObject{{QStringLiteral("count"), outputs},
                     {QStringLiteral("selected"), selected}}},
        {QStringLiteral("dialogs"), QJsonArray{}},
        {QStringLiteral("view"), QJsonObject{}},
        {QStringLiteral("context"), QJsonObject{}},
        {QStringLiteral("batch"), batch_state(snap)},
    };
}

QJsonObject app_info(const QString& socketName) {
    QJsonArray methods;
    for (int i = 0; i < 3; ++i) {
        const QString id = method_id(i);
        methods.append(QJsonObject{
            {QStringLiteral("id"), id},
            {QStringLiteral("label"), method_label(i)},
            {QStringLiteral("category"), QStringLiteral("openfocus")},
            {QStringLiteral("experimental"), false},
            {QStringLiteral("legacy"), false},
            {QStringLiteral("neural"), false},
            {QStringLiteral("order_sensitive"), true},
            {QStringLiteral("depth_map"), i == 1},
            {QStringLiteral("weights"), QString()},
            {QStringLiteral("parameters"),
             control_method_parameters(ControlSnapshot{}, id).value(QStringLiteral("specs"))},
            {QStringLiteral("available"), true},
            {QStringLiteral("unavailable_reason"), QJsonValue::Null},
        });
    }
    QJsonArray registrations;
    for (int i = 0; i < 3; ++i) registrations.append(align_id(i));
    return QJsonObject{
        {QStringLiteral("version"), QString::fromUtf8(of_engine_version())},
        {QStringLiteral("pid"), static_cast<double>(QCoreApplication::applicationPid())},
        {QStringLiteral("platform"), QSysInfo::prettyProductName()},
        {QStringLiteral("python"), QJsonValue::Null},
        {QStringLiteral("methods"), methods},
        {QStringLiteral("registrations"), registrations},
        {QStringLiteral("capabilities"),
         QJsonObject{{QStringLiteral("native"), true}, {QStringLiteral("pyqt"), false}}},
        {QStringLiteral("control"),
         QJsonObject{{QStringLiteral("schema"), kSchema},
                     {QStringLiteral("socket"), socketName},
                     {QStringLiteral("token_required"), true},
                     {QStringLiteral("commands"), QJsonArray::fromStringList(kSupported)}}},
    };
}

QJsonObject error_object(const QString& code, const QString& message, const QString& hint = QString()) {
    QJsonObject error{{QStringLiteral("code"), code}, {QStringLiteral("message"), message}};
    if (!hint.isEmpty()) error.insert(QStringLiteral("hint"), hint);
    return error;
}

QJsonObject error_response(const QString& id, const QString& code, const QString& message,
                           const QString& hint = QString()) {
    return QJsonObject{
        {QStringLiteral("id"), id},
        {QStringLiteral("ok"), false},
        {QStringLiteral("error"), error_object(code, message, hint)},
    };
}

QString request_id(const QJsonValue& value) {
    if (value.isString()) return value.toString();
    if (value.isDouble()) {
        const double number = value.toDouble();
        if (std::isfinite(number) && std::floor(number) == number
                && number >= -9223372036854775808.0 && number < 9223372036854775808.0) {
            return QString::number(static_cast<qint64>(number));
        }
        return QString::number(number, 'g', 15);
    }
    return QStringLiteral("0");
}

constexpr auto kActionKeyProperty = "_openfocus_control_action_key";

struct MenuLeafAction {
    QAction* action = nullptr;
    QString key;
    QString menu;
};

QString clean_ui_text(const QString& text) {
    return text.simplified();
}

QString clean_menu_segment(const QString& text) {
    QString cleaned = text;
    cleaned.remove(QLatin1Char('&'));
    return cleaned.simplified();
}

void collect_menu_actions(const QList<QAction*>& actions, const QStringList& path,
                          QList<MenuLeafAction>* leaves) {
    if (!leaves) return;
    for (QAction* action : actions) {
        if (!action || action->isSeparator()) continue;
        if (QMenu* submenu = action->menu()) {
            QStringList next = path;
            const QString segment = clean_menu_segment(action->text());
            if (!segment.isEmpty()) next.append(segment);
            collect_menu_actions(submenu->actions(), next, leaves);
        } else {
            MenuLeafAction entry;
            entry.action = action;
            entry.menu = path.join(QStringLiteral(" / "));
            leaves->append(entry);
        }
    }
}

bool parse_action_key_number(const QString& key, int* number = nullptr) {
    static const QString prefix = QStringLiteral("menu_action_");
    if (!key.startsWith(prefix)) return false;
    const QString suffix = key.mid(prefix.size());
    if (suffix.isEmpty()) return false;
    for (const QChar character : suffix) {
        if (character < QLatin1Char('0') || character > QLatin1Char('9')) return false;
    }
    bool ok = false;
    const int value = suffix.toInt(&ok, 10);
    if (!ok || value < 0) return false;
    if (number != nullptr) *number = value;
    return true;
}

QList<MenuLeafAction> menu_leaf_actions(QObject* window) {
    QList<MenuLeafAction> leaves;
    if (auto* mainWindow = qobject_cast<QMainWindow*>(window)) {
        if (QMenuBar* menuBar = mainWindow->menuBar()) {
            collect_menu_actions(menuBar->actions(), QStringList(), &leaves);
        }
    }
    int highest = -1;
    for (const MenuLeafAction& leaf : leaves) {
        const QString existing = leaf.action->property(kActionKeyProperty).toString();
        int number = -1;
        if (parse_action_key_number(existing, &number) && number > highest) highest = number;
    }
    for (MenuLeafAction& leaf : leaves) {
        QString key = leaf.action->property(kActionKeyProperty).toString();
        if (key.isEmpty()) {
            key = QStringLiteral("menu_action_%1").arg(++highest);
            leaf.action->setProperty(kActionKeyProperty, key);
        }
        leaf.key = key;
    }
    return leaves;
}

QJsonObject menu_action_record(const MenuLeafAction& leaf) {
    QAction* action = leaf.action;
    return QJsonObject{
        {QStringLiteral("key"), leaf.key},
        {QStringLiteral("text"), clean_ui_text(action->text())},
        {QStringLiteral("enabled"), action->isEnabled()},
        {QStringLiteral("checkable"), action->isCheckable()},
        {QStringLiteral("checked"), action->isChecked()},
        {QStringLiteral("shortcut"), action->shortcut().toString()},
        {QStringLiteral("source"), QStringLiteral("menu")},
        {QStringLiteral("menu"), leaf.menu},
    };
}

QJsonArray menu_action_catalog(QObject* window) {
    QList<QJsonObject> records;
    const QList<MenuLeafAction> leaves = menu_leaf_actions(window);
    records.reserve(leaves.size());
    for (const MenuLeafAction& leaf : leaves) {
        records.append(menu_action_record(leaf));
    }
    std::sort(records.begin(), records.end(), [](const QJsonObject& left, const QJsonObject& right) {
        return left.value(QStringLiteral("key")).toString()
            < right.value(QStringLiteral("key")).toString();
    });
    QJsonArray result;
    for (const QJsonObject& record : records) result.append(record);
    return result;
}

QAction* menu_action_for_key(QObject* window, const QString& key) {
    if (!parse_action_key_number(key)) return nullptr;
    const QList<MenuLeafAction> leaves = menu_leaf_actions(window);
    for (const MenuLeafAction& leaf : leaves) {
        if (leaf.key == key) return leaf.action;
    }
    return nullptr;
}

struct VisibleWindowEntry {
    QWidget* widget = nullptr;
    QString root;
    QString title;
    bool popup = false;
};

QString top_level_class_name(const QWidget* widget) {
    QString name;
#if defined(__GNUG__) || defined(__clang__)
    int status = 0;
    char* demangled = abi::__cxa_demangle(typeid(*widget).name(), nullptr, nullptr, &status);
    if (status == 0 && demangled) {
        name = QString::fromLatin1(demangled);
        std::free(demangled);
    }
#endif
    if (name.isEmpty()) {
        name = QString::fromLatin1(widget->metaObject()->className());
        name.remove(QStringLiteral("class "));
    }
    const qsizetype separator = name.lastIndexOf(QStringLiteral("::"));
    if (separator >= 0) name = name.mid(separator + 2);
    return name;
}

QString top_level_title(const QWidget* widget) {
    QString title = widget->windowTitle();
    if (title.isEmpty()) title = widget->objectName();
    if (title.isEmpty()) title = top_level_class_name(widget);
    return title;
}

QList<VisibleWindowEntry> visible_window_entries(QObject* mainObject) {
    QWidget* mainWindow = qobject_cast<QWidget*>(mainObject);
    QList<VisibleWindowEntry> dialogs;
    QList<VisibleWindowEntry> popups;
    for (QWidget* widget : QApplication::topLevelWidgets()) {
        if (!widget || widget == mainWindow || !widget->isVisible() || !widget->isWindow()) continue;
        VisibleWindowEntry entry;
        entry.widget = widget;
        entry.title = top_level_title(widget);
        entry.popup = widget->windowType() == Qt::Popup;
        if (entry.popup) popups.append(entry);
        else dialogs.append(entry);
    }
    const auto dialog_less = [](const VisibleWindowEntry& left, const VisibleWindowEntry& right) {
        const QString leftTitle = clean_ui_text(left.title);
        const QString rightTitle = clean_ui_text(right.title);
        if (leftTitle != rightTitle) return leftTitle < rightTitle;
        const QString leftClass = top_level_class_name(left.widget);
        const QString rightClass = top_level_class_name(right.widget);
        if (leftClass != rightClass) return leftClass < rightClass;
        return left.widget->objectName() < right.widget->objectName();
    };
    const auto popup_less = [](const VisibleWindowEntry& left, const VisibleWindowEntry& right) {
        const QString leftName = clean_ui_text(left.widget->objectName());
        const QString rightName = clean_ui_text(right.widget->objectName());
        if (leftName != rightName) return leftName < rightName;
        const QString leftTitle = clean_ui_text(left.title);
        const QString rightTitle = clean_ui_text(right.title);
        if (leftTitle != rightTitle) return leftTitle < rightTitle;
        return top_level_class_name(left.widget) < top_level_class_name(right.widget);
    };
    std::stable_sort(dialogs.begin(), dialogs.end(), dialog_less);
    std::stable_sort(popups.begin(), popups.end(), popup_less);
    QList<VisibleWindowEntry> result;
    result.reserve(dialogs.size() + popups.size());
    for (int i = 0; i < dialogs.size(); ++i) {
        VisibleWindowEntry entry = dialogs.at(i);
        entry.root = QStringLiteral("dialog[%1]").arg(i);
        result.append(entry);
    }
    for (int i = 0; i < popups.size(); ++i) {
        VisibleWindowEntry entry = popups.at(i);
        entry.root = QStringLiteral("popup[%1]").arg(i);
        result.append(entry);
    }
    return result;
}

QJsonObject visible_window_record(const VisibleWindowEntry& entry, int index) {
    QWidget* widget = entry.widget;
    const bool active = QApplication::activeModalWidget() == widget
        || QApplication::activeWindow() == widget;
    return QJsonObject{
        {QStringLiteral("index"), index},
        {QStringLiteral("root"), entry.root},
        {QStringLiteral("title"), entry.title},
        {QStringLiteral("class"), top_level_class_name(widget)},
        {QStringLiteral("visible"), widget->isVisible()},
        {QStringLiteral("modal"), widget->isModal()},
        {QStringLiteral("popup"), entry.popup},
        {QStringLiteral("active"), active},
    };
}

QJsonArray visible_window_list(QObject* window) {
    QJsonArray result;
    const QList<VisibleWindowEntry> entries = visible_window_entries(window);
    for (int i = 0; i < entries.size(); ++i) {
        result.append(visible_window_record(entries.at(i), i));
    }
    return result;
}

struct WidgetRoot {
    QString name;
    QWidget* widget = nullptr;
};

struct WidgetChild {
    QWidget* widget = nullptr;
    QString segment;
};

QList<WidgetRoot> widget_roots(QObject* window) {
    QList<WidgetRoot> roots;
    if (auto* main = qobject_cast<QWidget*>(window)) {
        roots.append(WidgetRoot{QStringLiteral("main"), main});
    }
    const QList<VisibleWindowEntry> entries = visible_window_entries(window);
    for (const VisibleWindowEntry& entry : entries) {
        roots.append(WidgetRoot{entry.root, entry.widget});
    }
    return roots;
}

QWidget* widget_root_named(const QList<WidgetRoot>& roots, const QString& name) {
    for (const WidgetRoot& root : roots) {
        if (root.name == name) return root.widget;
    }
    return nullptr;
}

QString widget_control_id(QWidget* widget) {
    if (!widget) return {};
    const QVariant value = widget->property("controlId");
    if (!value.isValid() || value.isNull()) return {};
    return value.toString();
}

QList<WidgetChild> widget_children(QWidget* parent) {
    QList<WidgetChild> result;
    if (!parent) return result;
    QList<QPair<QWidget*, QString>> base;
    QHash<QString, int> classCounts;
    for (QObject* object : parent->children()) {
        QWidget* child = qobject_cast<QWidget*>(object);
        if (!child || child->isWindow()) continue;
        const QString cls = top_level_class_name(child);
        const int classIndex = classCounts.value(cls, 0);
        classCounts.insert(cls, classIndex + 1);
        QString identifier = widget_control_id(child);
        if (identifier.isEmpty()) identifier = child->objectName();
        QString segment;
        if (!identifier.isEmpty()) {
            segment = identifier;
            segment.replace(QLatin1Char('/'), QLatin1Char('_'));
        } else {
            segment = QStringLiteral("%1[%2]").arg(cls).arg(classIndex);
        }
        base.append(qMakePair(child, segment));
    }
    QHash<QString, int> totals;
    for (const auto& item : base) totals[item.second] += 1;
    QHash<QString, int> seen;
    result.reserve(base.size());
    for (const auto& item : base) {
        if (totals.value(item.second) <= 1) {
            result.append(WidgetChild{item.first, item.second});
        } else {
            const int occurrence = seen.value(item.second, 0);
            seen.insert(item.second, occurrence + 1);
            result.append(WidgetChild{item.first,
                                      QStringLiteral("%1[%2]").arg(item.second).arg(occurrence)});
        }
    }
    return result;
}

QString widget_text(QWidget* widget) {
    if (!widget) return {};
    if (auto* button = qobject_cast<QAbstractButton*>(widget)) {
        return clean_ui_text(button->text());
    }
    if (auto* label = qobject_cast<QLabel*>(widget)) {
        return clean_ui_text(label->text());
    }
    if (auto* group = qobject_cast<QGroupBox*>(widget)) {
        return clean_ui_text(group->title());
    }
    if (auto* edit = qobject_cast<QLineEdit*>(widget)) {
        return clean_ui_text(edit->text());
    }
    if (auto* spin = qobject_cast<QAbstractSpinBox*>(widget)) {
        return clean_ui_text(spin->text());
    }
    if (auto* progress = qobject_cast<QProgressBar*>(widget)) {
        return clean_ui_text(progress->text());
    }
    if (auto* menu = qobject_cast<QMenu*>(widget)) {
        const QString title = clean_ui_text(menu->title());
        if (!title.isEmpty()) return title;
    }
    if (auto* combo = qobject_cast<QComboBox*>(widget)) {
        const QString current = clean_ui_text(combo->currentText());
        if (!current.isEmpty()) return current;
    }
    return clean_ui_text(widget->windowTitle());
}

QJsonValue widget_value(QWidget* widget) {
    if (!widget) return QJsonValue(QJsonValue::Null);
    if (auto* button = qobject_cast<QAbstractButton*>(widget)) {
        return button->isChecked();
    }
    if (auto* combo = qobject_cast<QComboBox*>(widget)) {
        const QVariant data = combo->currentData();
        if (!data.isValid() || data.isNull()) return QJsonValue(QJsonValue::Null);
        return QJsonValue::fromVariant(data);
    }
    if (auto* doubleSpin = qobject_cast<QDoubleSpinBox*>(widget)) {
        return doubleSpin->value();
    }
    if (auto* spin = qobject_cast<QSpinBox*>(widget)) {
        return spin->value();
    }
    if (auto* slider = qobject_cast<QSlider*>(widget)) {
        return slider->value();
    }
    if (auto* edit = qobject_cast<QLineEdit*>(widget)) {
        return edit->text();
    }
    if (auto* plain = qobject_cast<QPlainTextEdit*>(widget)) {
        return QJsonObject{{QStringLiteral("text_length"), plain->toPlainText().size()}};
    }
    if (auto* textEdit = qobject_cast<QTextEdit*>(widget)) {
        return QJsonObject{{QStringLiteral("text_length"), textEdit->toPlainText().size()}};
    }
    if (auto* tabs = qobject_cast<QTabWidget*>(widget)) {
        return tabs->currentIndex();
    }
    if (auto* stack = qobject_cast<QStackedWidget*>(widget)) {
        return stack->currentIndex();
    }
    if (auto* list = qobject_cast<QListWidget*>(widget)) {
        return QJsonObject{{QStringLiteral("row"), list->currentRow()},
                           {QStringLiteral("count"), static_cast<int>(list->count())}};
    }
    return QJsonValue(QJsonValue::Null);
}

QJsonObject widget_summary(QWidget* widget, const QString& path) {
    const QString objectName = widget ? widget->objectName() : QString();
    const QString controlId = widget_control_id(widget);
    const QJsonValue objectNameValue = objectName.isEmpty()
        ? QJsonValue(QJsonValue::Null) : QJsonValue(objectName);
    const QJsonValue controlIdValue = controlId.isEmpty()
        ? QJsonValue(QJsonValue::Null) : QJsonValue(controlId);
    auto* button = qobject_cast<QAbstractButton*>(widget);
    const bool checkable = button && button->isCheckable();
    const bool checked = checkable && button->isChecked();
    const QPoint origin = widget ? widget->mapToGlobal(QPoint(0, 0)) : QPoint();
    QJsonObject node{
        {QStringLiteral("path"), path},
        {QStringLiteral("class"), top_level_class_name(widget)},
        {QStringLiteral("objectName"), objectNameValue},
        {QStringLiteral("object_name"), objectNameValue},
        {QStringLiteral("controlId"), controlIdValue},
        {QStringLiteral("control_id"), controlIdValue},
        {QStringLiteral("text"), widget_text(widget)},
        {QStringLiteral("enabled"), widget && widget->isEnabled()},
        {QStringLiteral("visible"), widget && widget->isVisible()},
        {QStringLiteral("focus"), widget && widget->hasFocus()},
        {QStringLiteral("checkable"), checkable},
        {QStringLiteral("checked"), checked},
        {QStringLiteral("value"), widget_value(widget)},
        {QStringLiteral("geometry"),
         QJsonObject{{QStringLiteral("x"), widget ? widget->x() : 0},
                     {QStringLiteral("y"), widget ? widget->y() : 0},
                     {QStringLiteral("width"), widget ? widget->width() : 0},
                     {QStringLiteral("height"), widget ? widget->height() : 0}}},
        {QStringLiteral("global_origin"),
         QJsonArray{static_cast<qint64>(origin.x()), static_cast<qint64>(origin.y())}},
    };
    if (auto* tabs = qobject_cast<QTabWidget*>(widget)) {
        QJsonArray tabList;
        for (int index = 0; index < tabs->count(); ++index) {
            tabList.append(QJsonObject{
                {QStringLiteral("text"), tabs->tabText(index)},
                {QStringLiteral("enabled"), tabs->isTabEnabled(index)},
                {QStringLiteral("visible"), tabs->isTabVisible(index)},
            });
        }
        node.insert(QStringLiteral("tabs"), tabList);
    }
    return node;
}

bool find_widget_path(QWidget* current, const QString& path, QWidget* target, QString* out,
                      int depth, int* visited) {
    if (!current || !target || *visited <= 0) return false;
    --*visited;
    if (current == target) {
        *out = path;
        return true;
    }
    if (depth <= 0) return false;
    for (const WidgetChild& child : widget_children(current)) {
        if (find_widget_path(child.widget, path + QLatin1Char('/') + child.segment, target, out,
                             depth - 1, visited)) {
            return true;
        }
    }
    return false;
}

QString widget_path_in_roots(const QList<WidgetRoot>& roots, QWidget* target) {
    if (!target) return {};
    for (const WidgetRoot& root : roots) {
        QString path;
        int visited = kMaxPathSearchVisited;
        if (find_widget_path(root.widget, root.name, target, &path, kMaxPathSearchDepth, &visited)) {
            return path;
        }
    }
    return {};
}

QJsonObject widget_tree_node(QWidget* widget, const QString& path, int depth, int* budget) {
    QJsonObject node = widget_summary(widget, path);
    QJsonArray children;
    bool truncated = false;
    if (*budget <= 0) {
        node.insert(QStringLiteral("children"), children);
        node.insert(QStringLiteral("truncated"), true);
        return node;
    }
    --*budget;
    if (depth > 0) {
        for (const WidgetChild& child : widget_children(widget)) {
            if (*budget <= 0) {
                truncated = true;
                break;
            }
            const QJsonObject childNode = widget_tree_node(
                child.widget, path + QLatin1Char('/') + child.segment, depth - 1, budget);
            children.append(childNode);
            if (childNode.value(QStringLiteral("truncated")).toBool()) {
                truncated = true;
                break;
            }
        }
    }
    node.insert(QStringLiteral("children"), children);
    if (truncated) node.insert(QStringLiteral("truncated"), true);
    return node;
}

struct WidgetFilter {
    QString controlId;
    bool hasControlId = false;
    QString objectName;
    bool hasObjectName = false;
    QString className;
    bool hasClass = false;
    QString text;
    bool hasText = false;
};

bool widget_matches_filter(QWidget* widget, const WidgetFilter& filter) {
    if (filter.hasControlId && widget_control_id(widget) != filter.controlId) return false;
    if (filter.hasObjectName && widget->objectName() != filter.objectName) return false;
    if (filter.hasClass && top_level_class_name(widget) != filter.className) return false;
    if (filter.hasText && !widget_text(widget).contains(filter.text, Qt::CaseInsensitive)) {
        return false;
    }
    return true;
}

void collect_widget_matches(QWidget* widget, const QString& path, int depth,
                            const WidgetFilter& filter, int* visited, int* matchCount,
                            QJsonArray* matches, bool* truncated) {
    if (*visited <= 0) {
        *truncated = true;
        return;
    }
    --*visited;
    if (widget_matches_filter(widget, filter)) {
        if (*matchCount >= kMaxFindMatches) {
            *truncated = true;
            return;
        }
        matches->append(widget_summary(widget, path));
        ++*matchCount;
    }
    const QList<WidgetChild> children = widget_children(widget);
    if (children.isEmpty()) return;
    if (depth <= 0) {
        *truncated = true;
        return;
    }
    for (const WidgetChild& child : children) {
        if (*visited <= 0) {
            *truncated = true;
            break;
        }
        collect_widget_matches(child.widget, path + QLatin1Char('/') + child.segment, depth - 1,
                               filter, visited, matchCount, matches, truncated);
    }
}

bool read_optional_widget_string(const QJsonObject& args, const QString& key, QString* value,
                                 bool* present, QString* error) {
    *present = false;
    value->clear();
    const QJsonValue raw = args.value(key);
    if (raw.isUndefined() || raw.isNull()) return true;
    if (!raw.isString() || raw.toString().trimmed().isEmpty()) {
        if (error) *error = key + QStringLiteral(" must be a non-empty string");
        return false;
    }
    *value = raw.toString();
    *present = true;
    return true;
}

bool read_tree_depth(const QJsonObject& args, int* depth, QString* error) {
    *depth = kDefaultTreeDepth;
    const QJsonValue raw = args.value(QStringLiteral("depth"));
    if (raw.isUndefined() || raw.isNull()) return true;
    if (raw.isBool() || !raw.isDouble()) {
        if (error) *error = QStringLiteral("depth must be an integer");
        return false;
    }
    const double number = raw.toDouble();
    if (!std::isfinite(number) || std::floor(number) != number) {
        if (error) *error = QStringLiteral("depth must be an integer");
        return false;
    }
    if (number < 0 || number > kMaxTreeDepth) {
        if (error) {
            *error = QStringLiteral("depth must be between 0 and %1").arg(kMaxTreeDepth);
        }
        return false;
    }
    *depth = static_cast<int>(number);
    return true;
}

QJsonObject widget_context(QObject* window) {
    const QList<WidgetRoot> roots = widget_roots(window);
    QWidget* mainWidget = qobject_cast<QWidget*>(window);
    QWidget* active = QApplication::activeModalWidget();
    QString level = QStringLiteral("modal");
    if (!active) {
        active = QApplication::activePopupWidget();
        if (active) {
            level = QStringLiteral("popup");
        } else {
            active = QApplication::activeWindow();
            if (!active) active = mainWidget;
            level = active && active != mainWidget ? QStringLiteral("dialog")
                                                   : QStringLiteral("main");
        }
    }
    QJsonValue activeRoot(QJsonValue::Null);
    for (const WidgetRoot& root : roots) {
        if (root.widget == active) {
            activeRoot = root.name;
            break;
        }
    }
    const QString activePath = active ? widget_path_in_roots(roots, active) : QString();
    const QJsonValue activePathValue = activePath.isEmpty()
        ? QJsonValue(QJsonValue::Null) : QJsonValue(activePath);
    QJsonObject activeObject{
        {QStringLiteral("root"), activeRoot},
        {QStringLiteral("path"), activePathValue},
        {QStringLiteral("title"), active ? clean_ui_text(active->windowTitle()) : QString()},
        {QStringLiteral("class"), active ? QJsonValue(top_level_class_name(active))
                                        : QJsonValue(QJsonValue::Null)},
    };
    QWidget* focus = QApplication::focusWidget();
    if (!focus && mainWidget) focus = mainWidget->focusWidget();
    const QString focusPath = focus ? widget_path_in_roots(roots, focus) : QString();
    const QString focusObjectName = focus ? focus->objectName() : QString();
    const QString focusControlId = focus ? widget_control_id(focus) : QString();
    const QJsonValue focusObjectNameValue = focusObjectName.isEmpty()
        ? QJsonValue(QJsonValue::Null) : QJsonValue(focusObjectName);
    const QJsonValue focusControlIdValue = focusControlId.isEmpty()
        ? QJsonValue(QJsonValue::Null) : QJsonValue(focusControlId);
    QJsonObject focusObject{
        {QStringLiteral("path"), focusPath.isEmpty() ? QJsonValue(QJsonValue::Null)
                                                    : QJsonValue(focusPath)},
        {QStringLiteral("class"), focus ? QJsonValue(top_level_class_name(focus))
                                       : QJsonValue(QJsonValue::Null)},
        {QStringLiteral("object_name"), focusObjectNameValue},
        {QStringLiteral("objectName"), focusObjectNameValue},
        {QStringLiteral("control_id"), focusControlIdValue},
        {QStringLiteral("controlId"), focusControlIdValue},
        {QStringLiteral("text"), focus ? widget_text(focus) : QString()},
    };
    QJsonArray rootNames;
    for (const WidgetRoot& root : roots) rootNames.append(root.name);
    return QJsonObject{
        {QStringLiteral("level"), level},
        {QStringLiteral("active"), activeObject},
        {QStringLiteral("focus"), focusObject},
        {QStringLiteral("roots"), rootNames},
        {QStringLiteral("dialogs"), visible_window_list(window)},
    };
}

ControlCommandResult window_failure(const QString& code, const QString& message) {
    ControlCommandResult result;
    result.ok = false;
    result.errorCode = code;
    result.errorMessage = message;
    return result;
}

QWidget* resolve_widget_path(QObject* window, const QString& path, QString* code,
                             QString* message) {
    if (path.size() > kMaxWidgetPathChars) {
        *code = QStringLiteral("invalid_argument");
        *message = QStringLiteral("path is too long (max %1 characters)").arg(kMaxWidgetPathChars);
        return nullptr;
    }
    const QStringList segments = path.split(QLatin1Char('/'));
    if (segments.size() > kMaxWidgetPathSegments) {
        *code = QStringLiteral("invalid_argument");
        *message = QStringLiteral("path has too many segments (max %1)").arg(kMaxWidgetPathSegments);
        return nullptr;
    }
    for (const QString& segment : segments) {
        if (segment.isEmpty()) {
            *code = QStringLiteral("invalid_argument");
            *message = QStringLiteral("path contains an empty segment");
            return nullptr;
        }
    }
    const QList<WidgetRoot> roots = widget_roots(window);
    QWidget* current = widget_root_named(roots, segments.first());
    if (!current) {
        *code = QStringLiteral("not_found");
        *message = QStringLiteral("Unknown window: ") + segments.first();
        return nullptr;
    }
    for (int index = 1; index < segments.size(); ++index) {
        QWidget* next = nullptr;
        for (const WidgetChild& child : widget_children(current)) {
            if (child.segment == segments.at(index)) {
                next = child.widget;
                break;
            }
        }
        if (!next) {
            *code = QStringLiteral("not_found");
            *message = QStringLiteral("Unknown widget path: ") + path;
            return nullptr;
        }
        current = next;
    }
    return current;
}

ControlCommandResult click_widget_command(QObject* window, const QJsonObject& args) {
    QString path;
    bool pathPresent = false;
    QString key;
    bool keyPresent = false;
    QString parseError;
    if (!read_optional_widget_string(args, QStringLiteral("path"), &path, &pathPresent, &parseError)
        || !read_optional_widget_string(args, QStringLiteral("key"), &key, &keyPresent, &parseError)) {
        return window_failure(QStringLiteral("invalid_argument"), parseError);
    }
    if (pathPresent == keyPresent) {
        return window_failure(QStringLiteral("invalid_argument"),
                              pathPresent ? QStringLiteral("Provide either path or key, not both")
                                          : QStringLiteral("path or key is required"));
    }
    const QJsonValue asyncValue = args.value(QStringLiteral("async"));
    if (!asyncValue.isUndefined() && !asyncValue.isNull()) {
        if (!asyncValue.isBool()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("async must be a boolean"));
        }
        if (!asyncValue.toBool()) {
            return window_failure(
                QStringLiteral("invalid_argument"),
                QStringLiteral("Native ui.click always schedules; omit async or pass true"));
        }
    }
    if (keyPresent) {
        QAction* action = menu_action_for_key(window, key);
        if (!action) {
            return window_failure(QStringLiteral("not_found"), QStringLiteral("Unknown action: ") + key);
        }
        if (!action->isEnabled()) {
            return window_failure(QStringLiteral("busy"), QStringLiteral("Action is disabled: ") + key);
        }
        QPointer<QAction> guard(action);
        QTimer::singleShot(100, action, [guard]() {
            if (guard && guard->isEnabled()) guard->trigger();
        });
        ControlCommandResult result;
        result.result = QJsonObject{{QStringLiteral("scheduled"), true}};
        return result;
    }
    QString code;
    QString message;
    QWidget* widget = resolve_widget_path(window, path, &code, &message);
    if (!widget) return window_failure(code, message);
    auto* button = qobject_cast<QAbstractButton*>(widget);
    if (!button) {
        return window_failure(
            QStringLiteral("invalid_argument"),
            QStringLiteral("Cannot click %1; only QAbstractButton widgets are supported")
                .arg(top_level_class_name(widget)));
    }
    if (!widget->isEnabled()) {
        return window_failure(QStringLiteral("busy"), QStringLiteral("Widget is disabled: ") + path);
    }
    if (!widget->isVisible()) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("Widget is not visible: ") + path);
    }
    QPointer<QAbstractButton> guard(button);
    QTimer::singleShot(100, button, [guard]() {
        if (guard && guard->isEnabled() && guard->isVisible()) guard->click();
    });
    ControlCommandResult result;
    result.result = QJsonObject{{QStringLiteral("scheduled"), true}};
    return result;
}

ControlCommandResult set_widget_command(QObject* window, const QJsonObject& args) {
    QString path;
    bool pathPresent = false;
    QString parseError;
    if (!read_optional_widget_string(args, QStringLiteral("path"), &path, &pathPresent,
                                     &parseError)) {
        return window_failure(QStringLiteral("invalid_argument"), parseError);
    }
    if (!pathPresent) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("path is required"));
    }
    if (!args.contains(QStringLiteral("value"))) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("value is required"));
    }
    const QJsonValue value = args.value(QStringLiteral("value"));
    if (value.isUndefined() || value.isNull()) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("value must not be null"));
    }
    QString code;
    QString message;
    QWidget* widget = resolve_widget_path(window, path, &code, &message);
    if (!widget) return window_failure(code, message);
    const bool supported = qobject_cast<QLineEdit*>(widget)
        || qobject_cast<QAbstractButton*>(widget)
        || qobject_cast<QComboBox*>(widget)
        || qobject_cast<QTabWidget*>(widget);
    if (!supported) {
        return window_failure(
            QStringLiteral("invalid_argument"),
            QStringLiteral("Cannot set a value on %1; supported widgets are QLineEdit, "
                           "checkable QAbstractButton (QCheckBox/QRadioButton), QComboBox, "
                           "and QTabWidget")
                .arg(top_level_class_name(widget)));
    }
    if (!widget->isEnabled()) {
        return window_failure(QStringLiteral("busy"), QStringLiteral("Widget is disabled: ") + path);
    }
    if (!widget->isVisible()) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("Widget is not visible: ") + path);
    }
    if (auto* edit = qobject_cast<QLineEdit*>(widget)) {
        if (edit->isReadOnly()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("Widget is read-only: ") + path);
        }
        if (!value.isString()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("value must be a string for QLineEdit: ") + path);
        }
        const QString text = value.toString();
        const int limit = edit->maxLength() > 0
            ? std::min(edit->maxLength(), kMaxWidgetSetTextChars)
            : kMaxWidgetSetTextChars;
        if (text.size() > limit) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("value exceeds %1 characters: ").arg(limit) + path);
        }
        // Direct setters run synchronously on the GUI thread (signals included).
        edit->setText(text);
        ControlCommandResult result;
        result.result = QJsonObject{{QStringLiteral("path"), path},
                                    {QStringLiteral("value"), edit->text()}};
        return result;
    }
    if (auto* button = qobject_cast<QAbstractButton*>(widget)) {
        if (!button->isCheckable()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("%1 is not checkable; use ui.click")
                                      .arg(top_level_class_name(widget)));
        }
        if (!value.isBool()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("value must be a boolean for %1")
                                      .arg(top_level_class_name(widget)));
        }
        button->setChecked(value.toBool());
        ControlCommandResult result;
        result.result = QJsonObject{{QStringLiteral("path"), path},
                                    {QStringLiteral("value"), button->isChecked()}};
        return result;
    }
    if (auto* combo = qobject_cast<QComboBox*>(widget)) {
        int index = -1;
        if (value.isDouble()) {
            const double number = value.toDouble();
            if (!std::isfinite(number) || std::floor(number) != number) {
                return window_failure(QStringLiteral("invalid_argument"),
                                      QStringLiteral("QComboBox index must be an integer"));
            }
            if (number < 0 || number >= combo->count()) {
                return window_failure(QStringLiteral("invalid_argument"),
                                      QStringLiteral("QComboBox index out of range: %1")
                                          .arg(number));
            }
            index = static_cast<int>(number);
        } else if (value.isString()) {
            const QString text = value.toString();
            index = text.isEmpty() ? -1 : combo->findData(QVariant(text));
            if (index < 0) index = text.isEmpty() ? -1 : combo->findText(text, Qt::MatchExactly);
            if (index < 0) {
                return window_failure(QStringLiteral("invalid_argument"),
                                      QStringLiteral("QComboBox has no item matching '") + text
                                          + QStringLiteral("'"));
            }
        } else {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("value must be an index or item text for QComboBox"));
        }
        combo->setCurrentIndex(index);
        ControlCommandResult result;
        result.result = QJsonObject{{QStringLiteral("path"), path},
                                    {QStringLiteral("value"), combo->currentIndex()},
                                    {QStringLiteral("text"), combo->currentText()}};
        return result;
    }
    auto* tabs = qobject_cast<QTabWidget*>(widget);
    if (!value.isDouble()) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("value must be an integer tab index for QTabWidget"));
    }
    const double number = value.toDouble();
    if (!std::isfinite(number) || std::floor(number) != number) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("QTabWidget index must be an integer"));
    }
    if (number < 0 || number >= tabs->count()) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("QTabWidget index out of range: %1").arg(number));
    }
    const int tabIndex = static_cast<int>(number);
    if (!tabs->isTabEnabled(tabIndex) || !tabs->isTabVisible(tabIndex)) {
        return window_failure(QStringLiteral("invalid_argument"),
                              QStringLiteral("QTabWidget tab is unavailable: %1").arg(tabIndex));
    }
    tabs->setCurrentIndex(tabIndex);
    ControlCommandResult result;
    result.result = QJsonObject{{QStringLiteral("path"), path},
                                {QStringLiteral("value"), tabs->currentIndex()}};
    return result;
}

ControlCommandResult close_visible_window(QObject* window, const QJsonObject& args) {
    bool indexPresent = false;
    int index = 0;
    const QJsonValue indexValue = args.value(QStringLiteral("index"));
    if (!indexValue.isUndefined() && !indexValue.isNull()) {
        if (!indexValue.isDouble()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("index must be an integer"));
        }
        const double number = indexValue.toDouble();
        if (!std::isfinite(number) || std::floor(number) != number) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("index must be an integer"));
        }
        if (number < 0) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("index must be >= 0"));
        }
        if (number > 2147483647.0) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("index is out of range"));
        }
        index = static_cast<int>(number);
        indexPresent = true;
    }
    bool titlePresent = false;
    QString title;
    const QJsonValue titleValue = args.value(QStringLiteral("title"));
    if (!titleValue.isUndefined() && !titleValue.isNull()) {
        if (!titleValue.isString() || titleValue.toString().trimmed().isEmpty()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("title must be a non-empty string"));
        }
        title = titleValue.toString();
        titlePresent = true;
    }
    bool rootPresent = false;
    QString root;
    const QJsonValue rootValue = args.value(QStringLiteral("root"));
    if (!rootValue.isUndefined() && !rootValue.isNull()) {
        if (!rootValue.isString() || rootValue.toString().trimmed().isEmpty()) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("root must be a non-empty string"));
        }
        root = rootValue.toString();
        rootPresent = true;
    }

    const QList<VisibleWindowEntry> entries = visible_window_entries(window);
    int selected = -1;
    if (rootPresent) {
        for (int i = 0; i < entries.size(); ++i) {
            if (entries.at(i).root == root) {
                selected = i;
                break;
            }
        }
        if (selected < 0) {
            return window_failure(QStringLiteral("not_found"),
                                  QStringLiteral("No window root: ") + root);
        }
    } else if (indexPresent) {
        if (index >= entries.size()) {
            return window_failure(QStringLiteral("not_found"),
                                  QStringLiteral("No window at index %1").arg(index));
        }
        selected = index;
    } else if (titlePresent) {
        QList<int> matches;
        for (int i = 0; i < entries.size(); ++i) {
            if (entries.at(i).title.contains(title, Qt::CaseInsensitive)) matches.append(i);
        }
        if (matches.isEmpty()) {
            return window_failure(QStringLiteral("not_found"),
                                  QStringLiteral("No dialog titled '") + title + QStringLiteral("'"));
        }
        if (matches.size() > 1) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("Several windows match '") + title
                                      + QStringLiteral("'; provide index"));
        }
        selected = matches.first();
    } else {
        if (entries.isEmpty()) {
            return window_failure(QStringLiteral("not_found"),
                                  QStringLiteral("No dialog or popup is open"));
        }
        if (entries.size() > 1) {
            return window_failure(QStringLiteral("invalid_argument"),
                                  QStringLiteral("Several windows are open; provide index or title"));
        }
        selected = 0;
    }
    const bool closed = entries.at(selected).widget && entries.at(selected).widget->close();
    ControlCommandResult result;
    result.result = QJsonObject{{QStringLiteral("closed"), closed}};
    return result;
}

} // namespace

struct ControlServer::Impl {
    QObject* window = nullptr;
    std::function<ControlSnapshot()> snapshot;
    QString discoveryPath;
    QString socketName;
    QString token;
    QLocalServer* server = nullptr;
    QHash<QLocalSocket*, QByteArray> buffers;
    QList<QLocalSocket*> connections;
    ControlHost host;

    ~Impl() {
        if (server) QObject::disconnect(server, nullptr, nullptr, nullptr);
        for (QLocalSocket* connection : connections) {
            if (!connection) continue;
            QObject::disconnect(connection, nullptr, nullptr, nullptr);
            connection->close();
            if (connection->parent() == nullptr) delete connection;
        }
        connections.clear();
        buffers.clear();
        if (server) {
            server->close();
            delete server;
            server = nullptr;
        }
        clear_discovery(discoveryPath, QCoreApplication::applicationPid());
    }

#ifdef Q_OS_WIN
    static bool client_is_local(QLocalSocket* connection) {
        if (!connection || connection->socketDescriptor() == -1) return false;
        wchar_t clientName[256] = {};
        wchar_t localName[256] = {};
        DWORD localSize = 256;
        SetLastError(0);
        if (!GetNamedPipeClientComputerNameW(reinterpret_cast<HANDLE>(connection->socketDescriptor()),
                                             clientName, sizeof(clientName))) {
            return GetLastError() == ERROR_PIPE_LOCAL;
        }
        if (!GetComputerNameW(localName, &localSize)) return false;
        QString client = QString::fromWCharArray(clientName);
        while (client.startsWith(QLatin1Char('\\'))) client.remove(0, 1);
        return client.compare(QString::fromWCharArray(localName), Qt::CaseInsensitive) == 0;
    }
#else
    static bool client_is_local(QLocalSocket*) { return true; }
#endif

    void accept() {
        while (server && server->hasPendingConnections()) {
            QLocalSocket* connection = server->nextPendingConnection();
            if (!connection) continue;
            if (!client_is_local(connection)) {
                connection->abort();
                connection->deleteLater();
                continue;
            }
            connections.append(connection);
            buffers.insert(connection, QByteArray());
            connection->setReadBufferSize(kMaxLine + 1);
            QObject::connect(connection, &QLocalSocket::readyRead, connection,
                             [this, connection]() { read(connection); });
            QObject::connect(connection, &QLocalSocket::disconnected, connection,
                             [this, connection]() {
                                 buffers.remove(connection);
                                 connections.removeAll(connection);
                                 connection->deleteLater();
                             });
            if (connection->bytesAvailable() > 0) read(connection);
        }
    }

    void reject_too_large(QLocalSocket* connection) {
        const QJsonObject response = error_response(QStringLiteral("0"), QStringLiteral("bad_request"),
                                                    QStringLiteral("Request line is too large"));
        const QByteArray data = QJsonDocument(response).toJson(QJsonDocument::Compact) + '\n';
        if (connection->state() == QLocalSocket::ConnectedState) {
            connection->write(data);
            connection->flush();
            connection->disconnectFromServer();
        }
    }

    void read(QLocalSocket* connection) {
        QPointer<QLocalSocket> guard(connection);
        auto it = buffers.find(connection);
        if (it == buffers.end()) return;
        QList<QByteArray> lines;
        {
            QByteArray& buffer = it.value();
            while (buffer.contains('\n') || connection->bytesAvailable() > 0) {
                if (!buffer.contains('\n')) {
                    const qint64 remaining = kMaxLine + 1 - buffer.size();
                    if (remaining <= 0) {
                        reject_too_large(connection);
                        return;
                    }
                    const QByteArray chunk = connection->read(std::min<qint64>(65536, remaining));
                    if (chunk.isEmpty()) break;
                    buffer += chunk;
                }
                while (true) {
                    const int newline = buffer.indexOf('\n');
                    if (newline < 0) break;
                    const QByteArray line = buffer.left(newline);
                    buffer.remove(0, newline + 1);
                    if (line.size() > kMaxLine) {
                        reject_too_large(connection);
                        return;
                    }
                    if (!line.trimmed().isEmpty()) lines.append(line);
                }
                if (buffer.size() > kMaxLine) {
                    reject_too_large(connection);
                    return;
                }
            }
        }
        for (const QByteArray& line : lines) {
            if (!guard) return;
            const QJsonObject response = handle_line(line);
            if (!guard) return;
            const QByteArray data = QJsonDocument(response).toJson(QJsonDocument::Compact) + '\n';
            if (guard->state() == QLocalSocket::ConnectedState) {
                guard->write(data);
                guard->flush();
            }
        }
    }

    QJsonObject handle_line(const QByteArray& line) {
        QElapsedTimer timer;
        timer.start();
        QString id = QStringLiteral("0");
        QJsonParseError parseError;
        const QJsonDocument document = QJsonDocument::fromJson(line, &parseError);
        if (parseError.error != QJsonParseError::NoError || !document.isObject()) {
            return error_response(id, QStringLiteral("bad_request"),
                                  QStringLiteral("Malformed JSON: ") + parseError.errorString());
        }
        const QJsonObject request = document.object();
        id = request_id(request.value(QStringLiteral("id")));
        const QJsonValue tokenValue = request.value(QStringLiteral("token"));
        if (!tokenValue.isString() || tokenValue.toString() != token) {
            return error_response(id, QStringLiteral("unauthorized"), QStringLiteral("Invalid control token"));
        }
        const QJsonValue commandValue = request.value(QStringLiteral("cmd"));
        if (!commandValue.isString() || commandValue.toString().isEmpty()) {
            return error_response(id, QStringLiteral("bad_request"), QStringLiteral("cmd is required"));
        }
        const QString command = commandValue.toString();
        QJsonObject args;
        const QJsonValue argsValue = request.value(QStringLiteral("args"));
        if (!argsValue.isUndefined() && !argsValue.isNull()) {
            if (!argsValue.isObject()) {
                return error_response(id, QStringLiteral("bad_request"), QStringLiteral("args must be an object"));
            }
            args = argsValue.toObject();
        }
        if (!kCommands.contains(command)) {
            return error_response(id, QStringLiteral("not_found"), QStringLiteral("Unknown command: ") + command,
                                  QStringLiteral("Known commands: ") + kCommands.join(QStringLiteral(", ")));
        }
        if (!kSupported.contains(command)) {
            return error_response(
                id, QStringLiteral("unsupported"),
                QStringLiteral("The native GUI does not implement control command: ") + command,
                QStringLiteral("Supported commands: ") + kSupported.join(QStringLiteral(", ")));
        }
        QJsonValue result;
        if (command == QStringLiteral("ping")) {
            result = QJsonObject{
                {QStringLiteral("pong"), true},
                {QStringLiteral("version"), QString::fromUtf8(of_engine_version())},
                {QStringLiteral("schema"), kSchema},
            };
        } else if (command == QStringLiteral("app.info")) {
            result = app_info(socketName);
        } else if (command == QStringLiteral("app.state")) {
            result = app_state(snapshot());
        } else if (command == QStringLiteral("stack.frames")) {
            const ControlSnapshot snap = snapshot();
            QJsonObject frames = stack_info(snap);
            frames.insert(QStringLiteral("load"), load_info(snap));
            result = frames;
        } else if (command == QStringLiteral("render.state")) {
            result = render_state(snapshot());
        } else if (command == QStringLiteral("output.list")) {
            result = output_list(snapshot());
        } else if (command == QStringLiteral("batch.state")) {
            result = batch_state(snapshot());
        } else if (command == QStringLiteral("dialog.list")) {
            result = QJsonObject{{QStringLiteral("dialogs"), visible_window_list(window)}};
        } else if (command == QStringLiteral("dialog.close")) {
            const ControlCommandResult closeResult = close_visible_window(window, args);
            if (!closeResult.ok) {
                return error_response(id, closeResult.errorCode, closeResult.errorMessage,
                                      closeResult.errorHint);
            }
            result = closeResult.result;
        } else if (command == QStringLiteral("ui.actions")) {
            result = QJsonObject{{QStringLiteral("actions"), menu_action_catalog(window)}};
        } else if (command == QStringLiteral("ui.trigger")) {
            const QJsonValue keyValue = args.value(QStringLiteral("key"));
            if (!keyValue.isString() || keyValue.toString().trimmed().isEmpty()) {
                return error_response(id, QStringLiteral("invalid_argument"),
                                      QStringLiteral("key must be a non-empty string"));
            }
            const QString key = keyValue.toString();
            QAction* action = menu_action_for_key(window, key);
            if (!action) {
                return error_response(id, QStringLiteral("not_found"),
                                      QStringLiteral("Unknown action: ") + key);
            }
            if (!action->isEnabled()) {
                return error_response(id, QStringLiteral("busy"),
                                      QStringLiteral("Action is disabled: ") + key);
            }
            QPointer<QAction> guard(action);
            QTimer::singleShot(100, action, [guard]() {
                if (guard && guard->isEnabled()) guard->trigger();
            });
            result = QJsonObject{{QStringLiteral("scheduled"), true}};
        } else if (command == QStringLiteral("ui.click")) {
            const ControlCommandResult clickResult = click_widget_command(window, args);
            if (!clickResult.ok) {
                return error_response(id, clickResult.errorCode, clickResult.errorMessage,
                                      clickResult.errorHint);
            }
            result = clickResult.result;
        } else if (command == QStringLiteral("ui.set")) {
            const ControlCommandResult setResult = set_widget_command(window, args);
            if (!setResult.ok) {
                return error_response(id, setResult.errorCode, setResult.errorMessage,
                                      setResult.errorHint);
            }
            result = setResult.result;
        } else if (command == QStringLiteral("ui.tree")) {
            QString windowName;
            bool windowPresent = false;
            QString parseError;
            if (!read_optional_widget_string(args, QStringLiteral("window"), &windowName,
                                             &windowPresent, &parseError)) {
                return error_response(id, QStringLiteral("invalid_argument"), parseError);
            }
            int depth = kDefaultTreeDepth;
            if (!read_tree_depth(args, &depth, &parseError)) {
                return error_response(id, QStringLiteral("invalid_argument"), parseError);
            }
            const QList<WidgetRoot> roots = widget_roots(window);
            int budget = kMaxTreeNodes;
            if (windowPresent) {
                QWidget* selected = widget_root_named(roots, windowName);
                if (!selected) {
                    return error_response(id, QStringLiteral("not_found"),
                                          QStringLiteral("Unknown window: ") + windowName);
                }
                result = widget_tree_node(selected, windowName, depth, &budget);
            } else {
                QJsonArray trees;
                for (const WidgetRoot& root : roots) {
                    trees.append(widget_tree_node(root.widget, root.name, depth, &budget));
                }
                result = trees;
            }
        } else if (command == QStringLiteral("ui.find")) {
            QString controlId;
            bool controlIdPresent = false;
            QString objectName;
            bool objectNamePresent = false;
            QString className;
            bool classPresent = false;
            QString text;
            bool textPresent = false;
            QString windowName;
            bool windowPresent = false;
            QString parseError;
            if (!read_optional_widget_string(args, QStringLiteral("control_id"), &controlId,
                                             &controlIdPresent, &parseError)
                || !read_optional_widget_string(args, QStringLiteral("object_name"), &objectName,
                                                &objectNamePresent, &parseError)
                || !read_optional_widget_string(args, QStringLiteral("class"), &className,
                                                &classPresent, &parseError)
                || !read_optional_widget_string(args, QStringLiteral("text"), &text,
                                                &textPresent, &parseError)
                || !read_optional_widget_string(args, QStringLiteral("window"), &windowName,
                                                &windowPresent, &parseError)) {
                return error_response(id, QStringLiteral("invalid_argument"), parseError);
            }
            WidgetFilter filter;
            filter.hasControlId = controlIdPresent;
            filter.controlId = controlId;
            filter.hasObjectName = objectNamePresent;
            filter.objectName = objectName;
            filter.hasClass = classPresent;
            filter.className = className;
            filter.hasText = textPresent;
            filter.text = text;
            const QList<WidgetRoot> roots = widget_roots(window);
            QList<WidgetRoot> selectedRoots = roots;
            if (windowPresent) {
                QWidget* selected = widget_root_named(roots, windowName);
                if (!selected) {
                    return error_response(id, QStringLiteral("not_found"),
                                          QStringLiteral("Unknown window: ") + windowName);
                }
                selectedRoots.clear();
                selectedRoots.append(WidgetRoot{windowName, selected});
            }
            QJsonArray matches;
            int visited = kMaxFindVisited;
            int matchCount = 0;
            bool truncated = false;
            for (const WidgetRoot& root : selectedRoots) {
                collect_widget_matches(root.widget, root.name, kMaxFindDepth, filter, &visited,
                                       &matchCount, &matches, &truncated);
                if (visited <= 0) {
                    truncated = true;
                    break;
                }
            }
            QJsonObject findResult{{QStringLiteral("matches"), matches}};
            if (truncated) findResult.insert(QStringLiteral("truncated"), true);
            result = findResult;
        } else if (command == QStringLiteral("ui.context")) {
            QJsonObject context = widget_context(window);
            const ControlSnapshot snap = snapshot();
            context.insert(QStringLiteral("view"), QJsonObject{});
            context.insert(QStringLiteral("stack"), stack_info(snap));
            context.insert(QStringLiteral("render"), render_state(snap));
            result = context;
        } else if (host.snapshot && (command == QStringLiteral("stack.load")
                || command == QStringLiteral("stack.clear") || command == QStringLiteral("stack.include")
                || command == QStringLiteral("method.set") || command == QStringLiteral("method.parameters")
                || command == QStringLiteral("align.set") || command == QStringLiteral("option.set")
                || command == QStringLiteral("render.start") || command == QStringLiteral("render.cancel")
                || command == QStringLiteral("render.result") || command == QStringLiteral("output.select")
                || command == QStringLiteral("output.display") || command == QStringLiteral("output.export")
                || command == QStringLiteral("output.delete") || command == QStringLiteral("project.save")
                || command == QStringLiteral("project.open") || command == QStringLiteral("batch.cancel"))) {
            const ControlCommandResult commandResult = handle_control_command(command, args, host);
            if (!commandResult.ok) {
                return error_response(id, commandResult.errorCode, commandResult.errorMessage,
                                      commandResult.errorHint);
            }
            result = commandResult.result;
        } else if (command == QStringLiteral("app.quit")) {
            const QJsonValue forceValue = args.value(QStringLiteral("force"));
            if (!forceValue.isUndefined() && !forceValue.isBool()) {
                return error_response(id, QStringLiteral("invalid_argument"),
                                      QStringLiteral("force must be a boolean"));
            }
            const bool force = forceValue.toBool(false);
            QPointer<QObject> target(window);
            if (force) {
                QTimer::singleShot(100, qApp, []() { QCoreApplication::quit(); });
            } else {
                QTimer::singleShot(100, window, [target]() {
                    if (target) QMetaObject::invokeMethod(target, "close", Qt::QueuedConnection);
                });
            }
            result = QJsonObject{{QStringLiteral("quitting"), true}, {QStringLiteral("force"), force}};
        }
        const double elapsedMs = static_cast<double>(timer.nsecsElapsed()) / 1000000.0;
        return QJsonObject{
            {QStringLiteral("id"), id},
            {QStringLiteral("ok"), true},
            {QStringLiteral("result"), result},
            {QStringLiteral("elapsed_ms"), std::round(elapsedMs * 1000.0) / 1000.0},
        };
    }
};

ControlServer::ControlServer(std::unique_ptr<Impl> impl) : m_impl(std::move(impl)) {}
ControlServer::~ControlServer() = default;

QString ControlServer::socketName() const { return m_impl ? m_impl->socketName : QString(); }

std::unique_ptr<ControlServer> ControlServer::start(QObject* window, const QString& requestedName,
                                                     std::function<ControlSnapshot()> snapshot,
                                                     QString* error, ControlHost host) {
    auto impl = std::make_unique<Impl>();
    impl->window = window;
    impl->snapshot = std::move(snapshot);
    impl->host = std::move(host);
    impl->host.snapshot = impl->snapshot;
    impl->discoveryPath = discovery_path();
    const qint64 pid = QCoreApplication::applicationPid();
    impl->socketName = requestedName.isEmpty()
        ? QStringLiteral("OpenFocus-control-") + QString::number(pid)
        : requestedName;
#ifndef Q_OS_WIN
    if (!impl->socketName.startsWith(QLatin1Char('/'))) {
        impl->socketName = QDir::temp().filePath(impl->socketName);
    }
#endif
    auto* server = new QLocalServer();
    server->setSocketOptions(QLocalServer::UserAccessOption);
    bool listening = server->listen(impl->socketName);
#ifdef Q_OS_WIN
    if (!listening) {
        QLocalServer::removeServer(impl->socketName);
        listening = server->listen(impl->socketName);
    }
#endif
    if (!listening) {
        if (error) *error = QStringLiteral("Could not listen on ") + impl->socketName + QStringLiteral(": ")
            + server->errorString();
        delete server;
        return nullptr;
    }
    impl->server = server;
    QObject::connect(server, &QLocalServer::newConnection, server, [raw = impl.get()]() { raw->accept(); });
    impl->token = random_token();
    QString writeError;
    if (!write_discovery(impl->discoveryPath, impl->socketName, impl->token,
                         QString::fromUtf8(of_engine_version()), &writeError)) {
        if (error) *error = writeError;
        return nullptr;
    }
    return std::unique_ptr<ControlServer>(new ControlServer(std::move(impl)));
}

} // namespace openfocus::native_gui
