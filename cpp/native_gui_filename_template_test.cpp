#include "native_gui_filename_template.hpp"

#include <QCoreApplication>

#include <cstdio>

using namespace openfocus::native_gui;

namespace {

int fail(const char* message) {
    std::fprintf(stderr, "filename-template-test: %s\n", message);
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    FilenameTemplateContext context;
    context.sourceFiles = {QStringLiteral("/tmp/IMG_0001.JPG"), QStringLiteral("/tmp/IMG_0015.JPG")};
    context.folder = QStringLiteral("/tmp/Specimen_01");
    context.method = QStringLiteral("openfocus_b");
    context.align = QStringLiteral("ecc");
    context.frames = 15;
    context.date = QStringLiteral("20261015");
    context.time = QStringLiteral("120000");
    context.width = 4000;
    context.height = 3000;
    context.radius = 8;
    context.hasRadius = true;
    context.smoothing = 4.0;
    context.hasSmoothing = true;
    if (format_output_filename(QStringLiteral("[FIRST_FILE]_[LAST_FILE]_[FRAMES]_[WIDTH]x[HEIGHT].png"),
                               context, QStringLiteral("fb"))
                != QStringLiteral("IMG_0001_IMG_0015_15_4000x3000")) {
        return fail("token expansion or extension stripping mismatch");
    }
    if (format_output_filename(
                QStringLiteral("[DATE]_[TIME]_[METHOD]_[ALIGN]_[FOLDER]_[RADIUS]_[SMOOTHING]_[PARAMS]"),
                context, QStringLiteral("fb"))
                != QStringLiteral("20261015_120000_openfocus_b_ecc_Specimen_01_8_4_R8_S4")) {
        return fail("date/time/method/align/params token mismatch");
    }
    if (format_output_filename(QStringLiteral("A[UNKNOWN]B"), context, QStringLiteral("fb"))
                != QStringLiteral("AB")
            || format_output_filename(QStringLiteral("  ...?  "), context, QStringLiteral("fb"))
                != QStringLiteral("fb")
            || format_output_filename(QStringLiteral(" [DATE] "), context, QStringLiteral("fb"))
                != QStringLiteral("20261015")) {
        return fail("unknown-token or fallback behavior mismatch");
    }
    if (sanitize_filename_component(QStringLiteral("a<>:\"/\\\\|?*b..c__d--e - f. "))
                != QStringLiteral("a_b_c_d-e - f")
            || sanitize_filename_component(QStringLiteral(" CON ")) != QStringLiteral("CON_file")
            || sanitize_filename_component(QStringLiteral("PRN")) != QStringLiteral("PRN_file")
            || sanitize_filename_component(QStringLiteral("AUX")) != QStringLiteral("AUX_file")
            || sanitize_filename_component(QStringLiteral("NUL")) != QStringLiteral("NUL_file")
            || sanitize_filename_component(QStringLiteral("COM7")) != QStringLiteral("COM7_file")
            || sanitize_filename_component(QStringLiteral("LPT9")) != QStringLiteral("LPT9_file")
            || sanitize_filename_component(QString(200, QLatin1Char('a'))).size() != 180
            || sanitize_filename_component(QStringLiteral(" ... ")) != QString()) {
        return fail("sanitization, truncation, or reserved-name behavior mismatch");
    }
    if (format_fusion_params_tag(QStringLiteral("none"), 8, true, 4.0, true) != QString()
            || format_fusion_params_tag(QStringLiteral("openfocus_b"), 8, true, 4.5, true)
                != QStringLiteral("R8_S4.5")
            || format_fusion_params_tag(QStringLiteral("openfocus_b"), 0, false, 0.0, false)
                != QString())
        return fail("fusion parameter tag mismatch");
    if (filename_template_tokens().size() != 14
            || filename_template_default() != QStringLiteral("[DATE]_[TIME]_[METHOD]_[PARAMS]")
            || filename_template_example_preview(QString()).isEmpty()) {
        return fail("token/default/example metadata mismatch");
    }

    return 0;
}
