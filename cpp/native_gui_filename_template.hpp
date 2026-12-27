#pragma once

#include <QString>
#include <QStringList>

namespace openfocus::native_gui {

// Python-compatible subset of core/filename_template.py used by native batch
// output naming. Unknown [TOKEN] placeholders expand to an empty string;
// illegal filename characters and duplicate separators are sanitized.
struct FilenameTemplateContext {
    QStringList sourceFiles;
    QString folder;
    QString method = QStringLiteral("openfocus_b");
    QString align = QStringLiteral("none");
    int frames = -1;
    QString date;
    QString time;
    int width = -1;
    int height = -1;
    int radius = -1;
    bool hasRadius = false;
    double smoothing = 0.0;
    bool hasSmoothing = false;
    QString params;
};

QString filename_template_default();
QStringList filename_template_tokens();
QString sanitize_filename_component(const QString& text, int maxLength = 180);
QString format_fusion_params_tag(
    const QString& method,
    int radius,
    bool hasRadius,
    double smoothing,
    bool hasSmoothing);
QString format_output_filename(
    const QString& filenameTemplate,
    const FilenameTemplateContext& context,
    const QString& fallback = QString());
QString filename_template_example_preview(const QString& filenameTemplate);

}  // namespace openfocus::native_gui
