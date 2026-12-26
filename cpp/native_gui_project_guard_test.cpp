#include "native_gui_project_guard.hpp"

#include <QCoreApplication>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QStringList>
#include <cstdio>

using namespace openfocus::native_gui;

namespace {

bool read_json(const QString& path, QJsonObject* root, QString* error) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        *error = file.errorString();
        return false;
    }
    QJsonParseError parse{};
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &parse);
    if (parse.error != QJsonParseError::NoError || !doc.isObject()) {
        *error = parse.error != QJsonParseError::NoError ? parse.errorString()
                                                        : QStringLiteral("project must be a JSON object");
        return false;
    }
    *root = doc.object();
    return true;
}

} // namespace

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    const QStringList args = QCoreApplication::arguments();
    if (args.size() >= 3 && args.at(1) == QStringLiteral("validate")) {
        QJsonObject root;
        QString error;
        if (!read_json(args.at(2), &root, &error)) {
            std::printf("error: %s\n", error.toUtf8().constData());
            return 2;
        }
        if (!validate_native_project_load(root, &error)) {
            std::printf("error: %s\n", error.toUtf8().constData());
            return 1;
        }
        std::printf("ok\n");
        return 0;
    }
    if (args.size() >= 4 && args.at(1) == QStringLiteral("save-defaults")) {
        QJsonObject root;
        QString error;
        if (!read_json(args.at(2), &root, &error)) {
            std::printf("error: %s\n", error.toUtf8().constData());
            return 2;
        }
        QJsonObject settings = root.value(QStringLiteral("settings")).toObject();
        apply_native_project_save_defaults(&root, &settings);
        QFile out(args.at(3));
        if (!out.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
            std::printf("error: %s\n", out.errorString().toUtf8().constData());
            return 2;
        }
        out.write(QJsonDocument(root).toJson(QJsonDocument::Compact));
        out.close();
        std::printf("ok\n");
        return 0;
    }
    std::printf("usage: openfocus-gui-project-guard-test validate PROJECT | save-defaults IN OUT\n");
    return 2;
}
