#include "native_gui_control.hpp"
#include "native_gui_control_commands.hpp"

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
#include <QPointer>
#include <QRandomGenerator>
#include <QSysInfo>
#include <QTimer>
#include <QUuid>
#include <QWidget>

#include <algorithm>
#include <cmath>
#include <utility>

#ifdef Q_OS_WIN
#include <windows.h>
#include <sddl.h>
#include <vector>
#endif

namespace openfocus::native_gui {
namespace {

constexpr qint64 kMaxLine = 1024 * 1024;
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
    QFile file(path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::NewOnly)) {
        if (error) *error = file.errorString();
        return false;
    }
    file.setPermissions(QFileDevice::ReadOwner | QFileDevice::WriteOwner);
    const qint64 written = file.write(data);
    file.close();
    if (written != data.size()) {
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
        if (std::isfinite(number) && std::floor(number) == number) return QString::number(static_cast<qint64>(number));
        return QString::number(number, 'g', 15);
    }
    return QStringLiteral("0");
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
                                             clientName, 256)) {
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
        auto it = buffers.find(connection);
        if (it == buffers.end()) return;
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
                if (line.trimmed().isEmpty()) continue;
                const QJsonObject response = handle_line(line);
                const QByteArray data = QJsonDocument(response).toJson(QJsonDocument::Compact) + '\n';
                if (connection->state() == QLocalSocket::ConnectedState) {
                    connection->write(data);
                    connection->flush();
                }
            }
            if (buffer.size() > kMaxLine) {
                reject_too_large(connection);
                return;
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
        QJsonObject result;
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
            result = stack_info(snap);
            result.insert(QStringLiteral("load"), load_info(snap));
        } else if (command == QStringLiteral("render.state")) {
            result = render_state(snapshot());
        } else if (command == QStringLiteral("output.list")) {
            result = output_list(snapshot());
        } else if (command == QStringLiteral("batch.state")) {
            result = batch_state(snapshot());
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
            QTimer::singleShot(100, window, [target]() {
                if (target) QMetaObject::invokeMethod(target, "close", Qt::QueuedConnection);
            });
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
