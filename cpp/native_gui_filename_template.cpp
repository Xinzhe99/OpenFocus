#include "native_gui_filename_template.hpp"

#include <QDateTime>
#include <QHash>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <cmath>

namespace openfocus::native_gui {

namespace {

QString clean_path_base(const QString& value) {
    QString text = value.trimmed();
    text.replace(QLatin1Char('\\'), QLatin1Char('/'));
    while (text.size() > 1 && text.endsWith(QLatin1Char('/'))) text.chop(1);
    if (text.isEmpty()) return {};
    const qsizetype slash = text.lastIndexOf(QLatin1Char('/'));
    return slash >= 0 ? text.mid(slash + 1) : text;
}

QString strip_file_stem(const QString& value) {
    const QString base = clean_path_base(value);
    if (base.isEmpty()) return {};
    const qsizetype dot = base.lastIndexOf(QLatin1Char('.'));
    if (dot > 0) return base.left(dot);
    return base;
}

QString format_number(double value) {
    if (!std::isfinite(value)) return {};
    if (std::floor(value) == value && std::abs(value) < 1e15) {
        return QString::number(static_cast<qint64>(value));
    }
    return QString::number(value, 'g', 6);
}

QString resolved_date(const FilenameTemplateContext& context) {
    if (!context.date.isEmpty()) return context.date.trimmed();
    return QDateTime::currentDateTime().toString(QStringLiteral("yyyyMMdd"));
}

QString resolved_time(const FilenameTemplateContext& context) {
    if (!context.time.isEmpty()) return context.time.trimmed();
    return QDateTime::currentDateTime().toString(QStringLiteral("HHmmss"));
}

QString strip_known_extension(const QString& rendered) {
    static const QSet<QString> known = {
        QStringLiteral("png"), QStringLiteral("jpg"), QStringLiteral("jpeg"),
        QStringLiteral("tif"), QStringLiteral("tiff"), QStringLiteral("bmp"),
        QStringLiteral("webp"), QStringLiteral("dng"),
    };
    const qsizetype dot = rendered.lastIndexOf(QLatin1Char('.'));
    if (dot < 0) return rendered;
    const qsizetype slash = std::max(rendered.lastIndexOf(QLatin1Char('/')),
                                     rendered.lastIndexOf(QLatin1Char('\\')));
    if (dot <= slash) return rendered;
    if (known.contains(rendered.mid(dot + 1).trimmed().toLower())) return rendered.left(dot);
    return rendered;
}

}  // namespace

QString filename_template_default() {
    return QStringLiteral("[DATE]_[TIME]_[METHOD]_[PARAMS]");
}

QStringList filename_template_tokens() {
    return {
        QStringLiteral("[SOURCE_FILE_NAME]"), QStringLiteral("[FIRST_FILE]"),
        QStringLiteral("[LAST_FILE]"), QStringLiteral("[FOLDER]"),
        QStringLiteral("[METHOD]"), QStringLiteral("[ALIGN]"), QStringLiteral("[FRAMES]"),
        QStringLiteral("[DATE]"), QStringLiteral("[TIME]"), QStringLiteral("[WIDTH]"),
        QStringLiteral("[HEIGHT]"), QStringLiteral("[RADIUS]"), QStringLiteral("[SMOOTHING]"),
        QStringLiteral("[PARAMS]"),
    };
}

QString sanitize_filename_component(const QString& input, int maxLength) {
    if (input.isEmpty()) return {};
    QString cleaned = input;
    cleaned.replace(QStringLiteral(".."), QStringLiteral("_"));
    cleaned.replace(QRegularExpression(QStringLiteral("[<>:\"/\\\\|?*\\x00-\\x1f]+")),
                    QStringLiteral("_"));
    cleaned.replace(QRegularExpression(QStringLiteral("\\s{2,}")), QStringLiteral(" "));
    cleaned.replace(QRegularExpression(QStringLiteral("\\s*_\\s*")), QStringLiteral("_"));
    cleaned.replace(QRegularExpression(QStringLiteral("_{2,}")), QStringLiteral("_"));
    cleaned.replace(QRegularExpression(QStringLiteral("-{2,}")), QStringLiteral("-"));
    // Python keeps the first character of any mixed [-_]{2,} run.
    {
        QString collapsed;
        collapsed.reserve(cleaned.size());
        for (qsizetype i = 0; i < cleaned.size(); ++i) {
            const QChar ch = cleaned.at(i);
            if (i > 0 && (ch == QLatin1Char('-') || ch == QLatin1Char('_'))
                    && (cleaned.at(i - 1) == QLatin1Char('-') || cleaned.at(i - 1) == QLatin1Char('_'))) {
                continue;
            }
            collapsed.append(ch);
        }
        cleaned = collapsed;
    }
    const QString trimChars = QStringLiteral(" ._-");
    qsizetype begin = 0;
    while (begin < cleaned.size() && trimChars.contains(cleaned.at(begin))) ++begin;
    qsizetype end = cleaned.size();
    while (end > begin && trimChars.contains(cleaned.at(end - 1))) --end;
    cleaned = cleaned.mid(begin, end - begin);
    if (cleaned.isEmpty()) return {};
    if (maxLength > 0 && cleaned.size() > maxLength) {
        cleaned = cleaned.left(maxLength);
        end = cleaned.size();
        while (end > 0 && trimChars.contains(cleaned.at(end - 1))) --end;
        cleaned = cleaned.left(end);
    }
    if (cleaned.isEmpty()) return {};
    static const QSet<QString> reserved = [] {
        QSet<QString> values = {
            QStringLiteral("CON"), QStringLiteral("PRN"), QStringLiteral("AUX"), QStringLiteral("NUL"),
        };
        for (int i = 1; i <= 9; ++i) {
            values.insert(QStringLiteral("COM%1").arg(i));
            values.insert(QStringLiteral("LPT%1").arg(i));
        }
        return values;
    }();
    const QString stem = cleaned.section(QLatin1Char('.'), 0, 0).trimmed().toUpper();
    if (reserved.contains(stem)) return cleaned + QStringLiteral("_file");
    return cleaned;
}

QString format_fusion_params_tag(
        const QString& method,
        int radius,
        bool hasRadius,
        double smoothing,
        bool hasSmoothing) {
    const QString methodId = method.trimmed();
    if (methodId.isEmpty() || methodId.compare(QStringLiteral("none"), Qt::CaseInsensitive) == 0) {
        return {};
    }
    QStringList parts;
    if (hasRadius) parts.append(QStringLiteral("R%1").arg(radius));
    if (hasSmoothing) parts.append(QStringLiteral("S%1").arg(format_number(smoothing)));
    return sanitize_filename_component(parts.join(QLatin1Char('_')));
}

QString format_output_filename(
        const QString& filenameTemplate,
        const FilenameTemplateContext& context,
        const QString& fallback) {
    const QStringList files = context.sourceFiles;
    const QString firstFile = files.isEmpty() ? QString() : strip_file_stem(files.first());
    const QString lastFile = files.isEmpty() ? firstFile : strip_file_stem(files.last());
    const QString sourceFile = firstFile;
    const QString folder = clean_path_base(context.folder);
    const QString date = resolved_date(context);
    const QString time = resolved_time(context);
    QString params = context.params.trimmed();
    if (params.isEmpty()) {
        params = format_fusion_params_tag(context.method, context.radius, context.hasRadius,
                                          context.smoothing, context.hasSmoothing);
    }
    const QHash<QString, QString> values = {
        {QStringLiteral("SOURCE_FILE_NAME"), sourceFile},
        {QStringLiteral("FIRST_FILE"), firstFile},
        {QStringLiteral("LAST_FILE"), lastFile},
        {QStringLiteral("FOLDER"), folder},
        {QStringLiteral("METHOD"), context.method.trimmed()},
        {QStringLiteral("ALIGN"), context.align.trimmed()},
        {QStringLiteral("FRAMES"), context.frames >= 0 ? QString::number(context.frames) : QString()},
        {QStringLiteral("DATE"), date},
        {QStringLiteral("TIME"), time},
        {QStringLiteral("WIDTH"), context.width > 0 ? QString::number(context.width) : QString()},
        {QStringLiteral("HEIGHT"), context.height > 0 ? QString::number(context.height) : QString()},
        {QStringLiteral("RADIUS"), context.hasRadius ? QString::number(context.radius) : QString()},
        {QStringLiteral("SMOOTHING"), context.hasSmoothing ? format_number(context.smoothing) : QString()},
        {QStringLiteral("PARAMS"), params},
    };
    const QString rawTemplate = filenameTemplate.trimmed();
    if (!rawTemplate.isEmpty()) {
        const QRegularExpression pattern(QStringLiteral("\\[([A-Za-z0-9_]+)\\]"));
        QString rendered;
        qsizetype previous = 0;
        QRegularExpressionMatchIterator it = pattern.globalMatch(rawTemplate);
        while (it.hasNext()) {
            const QRegularExpressionMatch match = it.next();
            rendered.append(rawTemplate.mid(previous, match.capturedStart() - previous));
            rendered.append(values.value(match.captured(1).toUpper(), QString()));
            previous = match.capturedEnd();
        }
        rendered.append(rawTemplate.mid(previous));
        rendered = strip_known_extension(rendered);
        const QString sanitized = sanitize_filename_component(rendered);
        if (!sanitized.isEmpty()) return sanitized;
    }
    if (!fallback.isEmpty()) {
        const QString sanitizedFallback = sanitize_filename_component(fallback);
        if (!sanitizedFallback.isEmpty()) return sanitizedFallback;
    }
    const QString generated = sanitize_filename_component(
        QStringLiteral("OpenFocus_%1_%2").arg(date, time));
    return generated.isEmpty() ? QStringLiteral("OpenFocus_result") : generated;
}

QString filename_template_example_preview(const QString& filenameTemplate) {
    FilenameTemplateContext context;
    context.sourceFiles = {QStringLiteral("IMG_0001.JPG"), QStringLiteral("IMG_0015.JPG")};
    context.folder = QStringLiteral("Specimen_01");
    context.method = QStringLiteral("OpenFocusB");
    context.align = QStringLiteral("ECC");
    context.frames = 15;
    context.date = QStringLiteral("20261015");
    context.time = QStringLiteral("120000");
    context.width = 4000;
    context.height = 3000;
    context.radius = 8;
    context.hasRadius = true;
    context.smoothing = 4.0;
    context.hasSmoothing = true;
    const QString tpl = filenameTemplate.trimmed().isEmpty()
        ? filename_template_default() : filenameTemplate;
    return format_output_filename(tpl, context, QStringLiteral("OpenFocus_result"));
}

}  // namespace openfocus::native_gui
