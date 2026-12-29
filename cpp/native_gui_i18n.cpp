#include "native_gui_i18n.hpp"

#include <QAbstractButton>
#include <QAction>
#include <QActionGroup>
#include <QApplication>
#include <QByteArray>
#include <QComboBox>
#include <QEvent>
#include <QFile>
#include <QGroupBox>
#include <QHash>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QObject>
#include <QPointer>
#include <QRegularExpression>
#include <QSettings>
#include <QSignalBlocker>
#include <QTimer>
#include <QVariant>
#include <QWidget>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace openfocus::native_gui {

namespace {

constexpr auto kLanguageKey = "native-gui/language";

const QHash<QString, QString>& translations() {
    static const QHash<QString, QString> map = [] {
        QHash<QString, QString> m;
        auto add = [&m](const char* english, const char* chinese) {
            m.insert(QString::fromUtf8(english), QString::fromUtf8(chinese));
        };

        // Main window menus, actions, labels, buttons, and tooltips.
        add("File", "文件");
        add("Open Files...", "打开文件...");
        add("Open Folder...", "打开文件夹...");
        add("Save Project...", "保存项目...");
        add("Open Project...", "打开项目...");
        add("Recent Stacks", "最近栈");
        add("Export Output Image...", "导出输出图像...");
        add("Quit", "退出");
        add("View", "视图");
        add("Show Source Frame", "显示源帧");
        add("Fit to Window", "适应窗口");
        add("Zoom In", "放大");
        add("Zoom Out", "缩小");
        add("Select Crop ROI", "选择裁剪区域");
        add("Clear Crop", "清除裁剪");
        add("Language", "语言");
        add("Theme", "主题");
        add("Light", "浅色");
        add("Dark", "深色");
        add("Neutral Gray", "中性灰");
        add("Render", "渲染");
        add("Start Render", "开始渲染");
        add("Cancel Render", "取消渲染");
        add("Toggle Wipe Compare", "切换擦除比较");
        add("Reset Parameters", "重置参数");
        add("Batch / Watch Queue...", "批处理 / 监视队列...");
        add("Parameter Profiles...", "参数配置文件...");
        add("Retouch Tones...", "修饰色调...");
        add("Reset Retouch Tones", "重置修饰色调");
        add("Text Watermark...", "文字水印...");
        add("Reset Text Watermark", "重置文字水印");
        add("Text Watermark", "文字水印");
        add("Enable text watermark", "启用文字水印");
        add("Mode", "模式");
        add("Single", "单个");
        add("Tiled", "平铺");
        add("Density", "密度");
        add("Sparse", "稀疏");
        add("Standard", "标准");
        add("Dense", "密集");
        add("Angle", "角度");
        add("Text", "文本");
        add("Watermark text", "水印文本");
        add("Position", "位置");
        add("Opacity", "不透明度");
        add("Font size", "字体大小");
        add("Color", "颜色");
        add("White", "白色");
        add("Black", "黑色");
        add("Bottom Right", "右下");
        add("Bottom Left", "左下");
        add("Top Right", "右上");
        add("Top Left", "左上");
        add("Center", "居中");
        add("Custom", "自定义");
        add("Custom X", "自定义 X");
        add("Custom Y", "自定义 Y");
        add("Qt default", "Qt 默认");
        add("Optional font family; empty uses the Qt default font with fallback.",
            "可选字体族；留空则使用 Qt 默认字体及其回退。");
        add("Custom single-mode horizontal position: 0 is left, 1 is right.",
            "自定义单模式水平位置：0 为最左，1 为最右。");
        add("Custom single-mode vertical position: 0 is top, 1 is bottom.",
            "自定义单模式垂直位置：0 为最上，1 为最下。");
        add("Identity — no watermark overlay", "恒等 — 无水印叠加");
        add("Preview active — overlay applies to exports", "预览已启用 — 叠加将应用于导出");
        add("Enter watermark text to enable overlay.", "请输入水印文本以启用叠加。");
        add("Add a text watermark/caption overlay to exported output with live preview.",
            "为导出输出添加文字水印/标题叠加，并支持实时预览。");
        add("Disable the text watermark and restore unannotated output.",
            "禁用文字水印并恢复未叠加的输出。");
        add("Set the watermark to disabled defaults and restore unannotated exports.",
            "将水印重置为禁用默认值并恢复未叠加的导出。");
        add("Undo the last watermark edit.", "撤销上一次水印编辑。");
        add("Discard this dialog's watermark preview and restore the applied overlay.",
            "放弃此对话框的水印预览并恢复已应用的叠加。");
        add("Keep the current live preview as the applied watermark overlay.",
            "将当前实时预览保留为已应用的水印叠加。");
        add("Output filename template", "输出文件名模板");
        add("Reset template", "重置模板");
        add("Example:", "示例：");
        add("Clear the template and restore default <stem>_fused output naming.",
            "清除模板并恢复默认的 <stem>_fused 输出命名。");
        add("Labels...", "标签...");
        add("Reset Labels", "重置标签");
        add("Labels", "标签");
        add("Enabled", "启用");
        add("Target", "目标");
        add("Output", "输出");
        add("Input", "输入");
        add("Format", "格式");
        add("Starting value", "起始值");
        add("Interval", "间隔");
        add("Font family", "字体族");
        add("Font color", "字体颜色");
        add("Transparent background", "透明背景");
        add("Background color", "背景颜色");
        add("Label text with optional {value} placeholder.", "标签文本，可使用 {value} 占位符。");
        add("Fallback literal text when Format is empty.", "格式为空时使用的备用文本。");
        add("Invalid font color; use #rrggbb.", "字体颜色无效；请使用 #rrggbb。");
        add("Invalid background color; use #rrggbb.", "背景颜色无效；请使用 #rrggbb。");
        add("Add, edit, remove, enable, and style output and source-frame input text labels.",
            "添加、编辑、移除、启用输出及源帧输入文本标签并设置样式。");
        add("Scale Bar...", "比例尺...");
        add("Reset Scale Bar", "重置比例尺");
        add("Scale Bar", "比例尺");
        add("Enable scale bar", "启用比例尺");
        add("Calibration (µm/px)", "校准（µm/px）");
        add("Font size (px)", "字体大小 (px)");
        add("Bold", "粗体");
        add("Auto", "自动");
        add("Identity — no scale bar overlay", "恒等 — 无比例尺叠加");
        add("Preview active — scale bar applies to exports", "预览已启用 — 比例尺将应用于导出");
        add("Enter a positive calibration to enable the scale bar.",
            "请输入正的校准值以启用比例尺。");
        add("Manual calibration in micrometres per pixel; a positive value is required to draw the bar.",
            "以微米/像素为单位的手动校准；需为正值才能绘制比例尺。");
        add("From metadata", "从元数据读取");
        add("Read calibration from the first stack frame's TIFF metadata.",
            "从首个栈帧的 TIFF 元数据读取校准。");
        add("Metadata calibration applied; scale bar enabled.",
            "已应用元数据校准；比例尺已启用。");
        add("No stack frame is available for metadata calibration.",
            "没有可用于元数据校准的栈帧。");
        add("No calibration metadata found in the first frame.",
            "首个帧中未找到校准元数据。");
        add("Font size in output pixels; 0 selects an automatic size.",
            "输出像素中的字体大小；0 表示自动选择大小。");
        add("Add a calibrated scale bar overlay to exported output with live preview.",
            "为导出输出添加校准比例尺叠加，并支持实时预览。");
        add("Disable the scale bar and restore unannotated output.",
            "禁用比例尺并恢复未叠加的输出。");
        add("Set the scale bar to disabled defaults and restore unannotated exports.",
            "将比例尺重置为禁用默认值并恢复未叠加的导出。");
        add("Undo the last scale bar edit.", "撤销上一次比例尺编辑。");
        add("Discard this dialog's scale bar preview and restore the applied overlay.",
            "放弃此对话框的比例尺预览并恢复已应用的叠加。");
        add("Keep the current live preview as the applied scale bar overlay.",
            "将当前实时预览保留为已应用的比例尺叠加。");
        add("Retouch Brush...", "修饰画笔...");
        add("Reset Retouch Brush", "重置修饰画笔");
        add("Retouch Brush", "修饰画笔");
        add("Paint on canvas", "在画布上绘制");
        add("Diameter (% of short edge)", "直径（短边百分比）");
        add("Hardness", "硬度");
        add("Opacity (%)", "不透明度 (%)");
        add("Exposure (EV)", "曝光 (EV)");
        add("When enabled, left-drag on the preview to paint local exposure dabs.",
            "启用后，在预览上按住左键拖动以绘制局部曝光笔触。");
        add("Left-drag on the preview to paint local exposure dabs.",
            "在预览上按住左键拖动以绘制局部曝光笔触。");
        add("Brush diameter as a percentage of the output short edge.",
            "画笔直径占输出短边的百分比。");
        add("Hardness of the brush falloff (0 = soft, 100 = hard).",
            "画笔衰减硬度（0 = 柔和，100 = 硬边）。");
        add("Opacity folded into the brush mask.", "不透明度，已合入画笔蒙版。");
        add("Local exposure gain in EV (2^x), clipped to the output range.",
            "局部曝光增益，单位为 EV (2^x)，并裁剪到输出范围。");
        add("Add local exposure dabs to exported output; empty strokes leave output unchanged.",
            "为导出输出添加局部曝光笔触；空笔触列表不会改变输出。");
        add("Clear local exposure strokes and restore unannotated output.",
            "清除局部曝光笔触并恢复未叠加的输出。");
        add("Undo the last brush stroke.", "撤销上一个画笔笔触。");
        add("Remove all pending brush strokes.", "清除所有待应用的画笔笔触。");
        add("Set the brush to empty defaults and restore unannotated exports.",
            "将画笔重置为空默认值并恢复未叠加的导出。");
        add("Discard this dialog's brush preview and restore the applied strokes.",
            "放弃此对话框的画笔预览并恢复已应用的笔触。");
        add("Keep the current live preview as the applied brush strokes.",
            "将当前实时预览保留为已应用的画笔笔触。");
        add("Excluded Frames...", "排除帧...");
        add("Toggle Current Frame Exclusion", "切换当前帧排除状态");
        add("Excluded Frames", "排除帧");
        add("Excluded", "已排除");
        add("Check the source frames to exclude from fusion, rendering, previews, batch jobs, and exports. At least one frame must remain included.",
            "勾选要从融合、渲染、预览、批处理和导出中排除的源帧。必须至少保留一帧。");
        add("Choose source frames to exclude from fusion, previews, batch jobs, and exports.",
            "选择要从融合、预览、批处理和导出中排除的源帧。");
        add("Exclude or include the currently selected source frame while keeping at least one frame included.",
            "排除或包含当前选中的源帧，同时至少保留一帧。");
        add("Clear all exclusion checkmarks.", "清除所有排除勾选。");
        add("Excluded frame index is out of range.", "排除帧索引超出范围。");
        add("Excluded frames must be a JSON array of frame indices.",
            "排除帧必须是帧索引的 JSON 数组。");
        add("Excluded frame indices must be integers.", "排除帧索引必须是整数。");
        add("At least one frame must remain included.", "必须至少保留一帧。");
        add("The stack contains no frames.", "栈中没有帧。");
        add("No TIFF or raster frames were provided.", "未提供 TIFF 或栅格帧。");
        add("The selected folder contains no TIFF or raster frames.", "所选文件夹中没有 TIFF 或栅格帧。");
        add("Stack path is empty.", "栈路径为空。");
        add("Could not read stack directory: %1", "无法读取栈目录：%1");
        add("Select a frame to toggle exclusion.", "请选择要切换排除状态的帧。");
        add("Open a stack before editing excluded frames.", "请先打开栈，再编辑排除帧。");
        add("Could not write annotated output image.", "无法写入带叠加的输出图像。");
        add("Capture Depth Map (OpenFocus B)", "捕获深度图 (OpenFocus B)");
        add("Depth Map...", "深度图...");
        add("Clear Recent Stacks", "清除最近栈");
        add("System", "跟随系统");

        add("Stack", "栈");
        add("Fusion", "融合");
        add("Method", "方法");
        add("Radius", "半径");
        add("Feather", "羽化");
        add("Smoothing", "平滑");
        add("Alignment", "对齐");
        add("Exposure", "曝光");
        add("Threads", "线程");
        add("Export format", "导出格式");
        add("Quality", "质量");
        add("Cancel", "取消");
        add("Export Image", "导出图像");
        add("Wipe compare", "擦除比较");
        add("Vertical", "垂直");
        add("Horizontal", "水平");
        add("None", "无");
        add("Off", "关闭");
        add("Scalar", "标量");
        add("Reset", "重置");
        add("Undo", "撤销");
        add("Apply", "应用");
        add("Delete", "删除");
        add("Close", "关闭");
        add("OK", "确定");
        add("Clear", "清除");
        add("Remove", "移除");
        add("Show source frame", "显示源帧");
        add("Watch Folder...", "监视文件夹...");
        add("Watch for new stacks", "监视新栈");
        add("Scan Now", "立即扫描");
        add("Batch queue", "批处理队列");
        add("Add Current Stack", "添加当前栈");
        add("Add Folder...", "添加文件夹...");
        add("Output Folder...", "输出文件夹...");
        add("Same as Input", "与输入相同");
        add("Run Batch", "运行批处理");
        add("Cancel Batch", "取消批处理");
        add("Watch folder: not set", "监视文件夹：未设置");
        add("Watch off", "监视关闭");
        add("Watching · 0 queued", "监视中 · 0 个已排队");
        add("Output folder: next to each input", "输出文件夹：与每个输入相同目录");
        add("Retouch Tones", "修饰色调");
        add("Contrast", "对比度");
        add("Highlights", "高光");
        add("Shadows", "阴影");
        add("Saturation", "饱和度");
        add("Temperature", "色温");
        add("Sharpen", "锐化");
        add("Depth Map", "深度图");
        add("Parameter Profiles", "参数配置文件");
        add("Save Current...", "保存当前...");
        add("Delete Parameter Profile", "删除参数配置");
        add("Save Parameter Profile", "保存参数配置");
        add("Profile name:", "配置名称：");
        add("Watch Folder", "监视文件夹");
        add("Open Stack", "打开栈");
        add("Open Focus TIFF or Raster Stack", "打开 OpenFocus TIFF 或栅格栈");
        add("Open Focus Folder", "打开 OpenFocus 文件夹");
        add("Save OpenFocus Project", "保存 OpenFocus 项目");
        add("Open OpenFocus Project", "打开 OpenFocus 项目");
        add("Save Processing Template...", "保存处理模板...");
        add("Apply Processing Template...", "应用处理模板...");
        add("Save Processing Template", "保存处理模板");
        add("Open Processing Template", "打开处理模板");
        add("Processing Template", "处理模板");
        add("Save current processing settings without source paths.",
            "保存当前处理设置，不包含源路径。");
        add("Apply processing settings to the loaded stack without replacing sources.",
            "将处理设置应用到已加载的图像栈，不替换源图。");
        add("Processing template saved.", "处理模板已保存。");
        add("Processing template applied.", "处理模板已应用。");
        add("Invalid template file.", "模板文件无效。");
        add("Template file is too large.", "模板文件过大。");
        add("Unsupported template or recipe file.", "不支持的模板或配方文件。");
        add("Recipe has no project settings.", "配方不包含工程设置。");
        add("Export Output Image", "导出输出图像");
        add("Open Project", "打开项目");
        add("Render failed", "渲染失败");
        add("Export failed", "导出失败");
        add("Export", "导出");
        add("Batch Queue", "批处理队列");
        add("Batch Output Folder", "批处理输出文件夹");
        add("Add Stack Folder to Batch Queue", "添加栈文件夹到批处理队列");
        add("Depth Map Export", "深度图导出");
        add("Export Depth Map PNG", "导出深度图 PNG");
        add("Delete profile", "删除配置");
        add("Open at least two TIFF or raster frames.", "请至少打开两个 TIFF 或栅格帧。");
        add("Open at least two TIFF or raster frames before adding a batch job.",
            "添加批处理任务前请至少打开两个 TIFF 或栅格帧。");
        add("Open a stack before saving a project.", "保存项目前请打开一个图像栈。");
        add("Project contains no readable image frames.", "项目不包含可读取的图像帧。");
        add("Project contains no sources.", "项目不包含源文件。");
        add("Project contains an empty source path.", "项目包含空的源文件路径。");
        add("Unsupported OpenFocus project format version.", "不支持的 OpenFocus 项目格式版本。");
        add("Native GUI does not support resumable retouch projects.", "原生 GUI 不支持可恢复的修饰项目。");
        add("Native GUI does not support project recovery documents.", "原生 GUI 不支持项目恢复文档。");
        add("Native GUI does not support owned project sidecars.", "原生 GUI 不支持项目自有附属文件。");
        add("Not an OpenFocus project file.", "不是 OpenFocus 项目文件。");
        add("Render a stack before exporting.", "导出前请先渲染栈。");
        add("Could not render the full-resolution output image.", "无法渲染全分辨率输出图像。");
        add("Wait for the active render to finish or cancel it before starting a batch.",
            "开始批处理前请等待当前渲染完成或将其取消。");
        add("Project tone settings are invalid.", "项目色调设置无效。");
        add("Invalid project thread count.", "项目线程数无效。");
        add("Project ROI data is malformed.", "项目 ROI 数据格式错误。");
        add("Project ROI active flag is malformed.", "项目 ROI 启用标志格式错误。");
        add("Project ROI selection is outside image bounds.", "项目 ROI 选择超出图像范围。");
        add("Project ROI selection does not match the loaded image.", "项目 ROI 选择与已加载图像不匹配。");
        add("Could not write parameter profiles to settings.", "无法将参数配置文件写入设置。");
        add("Save Project", "保存项目");
        add("Project frame order references an invalid source.", "项目帧顺序引用了无效的源文件。");
        add("Native GUI does not yet support scaled, transformed, or linear RAW projects.",
            "原生 GUI 尚不支持缩放、变换或线性 RAW 项目。");
        add("Native GUI does not yet support alignment-ROI projects.",
            "原生 GUI 尚不支持对齐 ROI 项目。");
        add("Native GUI does not yet support sensor cleanup or automatic defect repair.",
            "原生 GUI 尚不支持传感器清理或自动缺陷修复。");
        add("Outputs...", "输出...");
        add("Outputs", "输出");
        add("Manage retained outputs, export, and compare outputs.",
            "管理保留的输出、导出并比较输出。");
        add("Outputs: %1/%2 · selected %3 · %4 MiB",
            "输出：%1/%2 · 已选 %3 · %4 MiB");
        add("Rename...", "重命名...");
        add("Rename Output", "重命名输出");
        add("Output name:", "输出名称：");
        add("Remove", "移除");
        add("Export Selected...", "导出所选...");
        add("Export All...", "全部导出...");
        add("Export All Outputs", "导出全部输出");
        add("Export failed", "导出失败");
        add("Close", "关闭");
        add("Compare outputs (wipe)", "比较输出（擦除）");
        add("Wipe compare outputs", "擦除比较输出");
        add("Compare with", "比较对象");
        add("Orientation", "方向");
        add("Vertical", "垂直");
        add("Horizontal", "水平");
        add("Split %1%", "分隔 %1%");
        add("Stored outputs keep the toned pixels from when they were rendered; overlays and brush apply at display and export.",
            "保留的输出会保存渲染时的调色像素；叠加和画笔在显示与导出时应用。");
        add("Output removed", "输出已移除");
        add("Output renamed", "输出已重命名");
        add("Exported %1 output(s) to %2", "已将 %1 个输出导出到 %2");
        add("Reverse frame order", "反转帧顺序");
        add("Frame order", "帧顺序");
        add("Reverse the frame order before alignment and stacking.",
            "在对齐和融合前反转帧顺序。");
        add("Base-frame correction", "基准帧校正");
        add("Blend the first frame's low-frequency tones into the fused output.",
            "将首帧低频影调融合到输出图像。");
        add("Sharpen output", "锐化输出");
        add("Apply an unsharp mask to the fused output.", "对融合输出应用反锐化掩模。");
        add("Sharpen strength", "锐化强度");
        add("Output sharpening strength 0–200%.", "输出锐化强度 0–200%。");
        add("Invalid legacy OpenFocus kernel size.", "旧版 OpenFocus 核大小无效。");
        add("Invalid legacy OpenFocus smoothing value.", "旧版 OpenFocus 平滑值无效。");
        add("Project algorithm parameters are outside native GUI ranges.",
            "项目算法参数超出原生 GUI 范围。");
        add("RGB exposure matching requires exposure matching enabled.",
            "RGB 曝光匹配需要先启用曝光匹配。");
        add("Profile fusion method is out of range.", "配置融合方法超出范围。");
        add("Profile radius is out of range.", "配置半径超出范围。");
        add("Profile feather is out of range.", "配置羽化超出范围。");
        add("Profile smoothing is out of range.", "配置平滑超出范围。");
        add("Profile alignment is out of range.", "配置对齐超出范围。");
        add("Profile exposure matching is out of range.", "配置曝光匹配超出范围。");
        add("Profile thread count is out of range.", "配置线程数超出范围。");
        add("Profile export format is out of range.", "配置导出格式超出范围。");
        add("Profile encoder quality is out of range.", "配置编码质量超出范围。");
        add("Profile name contains invalid characters.", "配置名称包含无效字符。");
        add("Native session unavailable.", "原生会话不可用。");
        add("Batch job has no input paths.", "批处理任务没有输入路径。");
        add("Batch job has no output path.", "批处理任务没有输出路径。");
        add("Output dimensions are not supported by the native GUI.",
            "原生 GUI 不支持该输出尺寸。");
        add("Unsupported batch export format.", "不支持的批处理导出格式。");
        add("Render failed.", "渲染失败。");
        add("Exporting", "导出中");
        add("Out of memory rendering the full-resolution output.",
            "渲染全分辨率输出时内存不足。");
        add("Could not allocate the full-resolution output buffer.",
            "无法分配全分辨率输出缓冲区。");
        add("Could not create the native session.", "无法创建原生会话。");

        add("Preview the selected stack frame instead of the fused output.",
            "预览所选栈帧，而不是融合输出。");
        add("Fusion method: A, B, or C.", "融合方法：A、B 或 C。");
        add("Focus radius 1–50.", "焦点半径 1–50。");
        add("Transition feather 0–10.", "过渡羽化 0–10。");
        add("Smoothing 0–34.", "平滑 0–34。");
        add("Alignment: off, ECC, or OpenFocus.", "对齐：关闭、ECC 或 OpenFocus。");
        add("Exposure matching: off, scalar, or RGB gains.", "曝光匹配：关闭、标量或 RGB 增益。");
        add("Worker threads: 0 = automatic.", "工作线程：0 表示自动。");
        add("Export format: TIFF/PNG are lossless; JPEG/BMP/WebP/PSD are 8-bit.",
            "导出格式：TIFF/PNG 无损；JPEG/BMP/WebP/PSD 为 8 位。");
        add("Encoder quality for JPEG and WebP.", "JPEG 和 WebP 的编码质量。");
        add("Fuse the stack (Ctrl+R).", "融合栈 (Ctrl+R)。");
        add("Cancel the active render.", "取消当前渲染。");
        add("Write the fused output as TIFF, PNG, JPEG, BMP, WebP, or PSD (Ctrl+E).",
            "将融合输出写入 TIFF、PNG、JPEG、BMP、WebP 或 PSD (Ctrl+E)。");
        add("Compare a source frame with the fused output (Ctrl+W).",
            "将源帧与融合输出进行比较 (Ctrl+W)。");
        add("Wipe split: left/right or top/bottom.", "擦除分割：左/右 或 上/下。");

        add("Unavailable", "不可用");
        add("Ready — open a stack", "就绪 — 请打开一个图像栈");
        add("Rendering...", "渲染中...");
        add("Cancelling...", "取消中...");
        add("Cancelling batch...", "正在取消批处理...");
        add("Parameters reset to defaults", "参数已重置为默认值");
        add("Crop cleared", "裁剪已清除");
        add("Crop selection ignored", "已忽略裁剪选择");
        add("Watch scan: no new stacks", "监视扫描：没有新栈");
        add("Wipe frame —", "擦除帧 —");
        add("Identity — original fused output", "恒等 — 原始融合输出");
        add("Preview active — non-destructive", "预览已启用 — 非破坏性");
        add("Open a stack to preview", "请打开栈以预览");
        add("Render failed — image is null", "渲染失败 — 图像为空");
        add("No saved profiles", "暂无保存的配置");
        add("1 saved profile", "1 个已保存配置");
        add("No watch folder selected.", "未选择监视文件夹。");
        add("Watch folder unavailable.", "监视文件夹不可用。");
        add("Choose a watch folder first.", "请先选择监视文件夹。");

        // Depth map dialog and actions.
        add("Turbo-colorized OpenFocus B depth map.", "Turbo 着色的 OpenFocus B 深度图。");
        add("Capture depth map on render (OpenFocus B)", "渲染时捕获深度图 (OpenFocus B)");
        add("Retain OpenFocus B depth codes for the depth preview and PNG export. Off by default.",
            "保留 OpenFocus B 深度编码用于深度预览和 PNG 导出。默认关闭。");
        add("Export PNG...", "导出 PNG...");
        add("Export the turbo-colorized depth map as an 8-bit PNG.",
            "将 Turbo 着色深度图导出为 8 位 PNG。");
        add("Depth map unavailable", "深度图不可用");
        add("Depth map unavailable — enable capture and render with OpenFocus B.",
            "深度图不可用 — 请启用捕获并使用 OpenFocus B 渲染。");
        add("Depth map dimensions are too large.", "深度图尺寸过大。");
        add("Could not allocate depth preview.", "无法分配深度图预览。");
        add("Retain OpenFocus B depth codes on the next render (disabled by default).",
            "在下一次渲染时保留 OpenFocus B 深度编码（默认禁用）。");
        add("Preview and export the OpenFocus B depth map.", "预览并导出 OpenFocus B 深度图。");

        // Retouch tones dialog and actions.
        add("Exposure/brightness in EV (2^x), matching native adjust_tones.",
            "曝光/亮度，单位为 EV (2^x)，与原生 adjust_tones 一致。");
        add("Contrast in EV (2^x), matching native adjust_tones.",
            "对比度，单位为 EV (2^x)，与原生 adjust_tones 一致。");
        add("Highlight adjustment in [-1, 1].", "高光调整，范围 [-1, 1]。");
        add("Shadow adjustment in [-1, 1].", "阴影调整，范围 [-1, 1]。");
        add("Saturation adjustment in [-1, 1].", "饱和度调整，范围 [-1, 1]。");
        add("Warm/cool color temperature in [-1, 1].", "冷暖色温，范围 [-1, 1]。");
        add("Global unsharp strength percent (0-200), matching output sharpen.",
            "全局锐化强度百分比 (0-200)，与输出锐化一致。");
        add("Set all tone controls to identity and restore the original fused output.",
            "将所有色调控件设为恒等并恢复原始融合输出。");
        add("Undo the last tone preview change.", "撤销上一次色调预览更改。");
        add("Discard this dialog's tone preview and restore the previous settings.",
            "放弃此对话框的色调预览并恢复之前的设置。");
        add("Keep the current live preview as the applied tone settings.",
            "将当前实时预览保留为已应用的色调设置。");
        add("Global brightness/exposure, contrast, saturation, highlights, shadows, temperature, "
            "and sharpen controls with live non-destructive preview.",
            "全局亮度/曝光、对比度、饱和度、高光、阴影、色温和锐化控件，支持实时非破坏性预览。");
        add("Reset all retouch tones to identity and restore the original fused output.",
            "将所有修饰色调重置为恒等并恢复原始融合输出。");

        // Profile dialog and actions.
        add("Save, apply, and delete named fusion and export parameter profiles.",
            "保存、应用和删除命名的融合及导出参数配置文件。");
        add("Save the current fusion, alignment, exposure, thread, export format, and quality "
            "settings as a named profile.",
            "将当前融合、对齐、曝光、线程、导出格式和质量设置保存为命名配置。");
        add("Apply the selected profile to the current controls.",
            "将所选配置应用到当前控件。");
        add("Delete the selected profile.", "删除所选配置。");
        add("Profile name must not be empty.", "配置名称不能为空。");

        // Batch queue dialog and watch statuses.
        add("Choose a folder to monitor for new image stacks (flat TIFF/raster files or stack subfolders).",
            "选择要监视新图像栈的文件夹（平铺 TIFF/栅格文件或栈子文件夹）。");
        add("Automatically queue new stacks detected in the watch folder. Jobs are queued only; "
            "press Run Batch to render.",
            "自动将监视文件夹中检测到的新栈加入队列。任务仅排队；请按“运行批处理”进行渲染。");
        add("Stop watching and clear the watch folder.", "停止监视并清除监视文件夹。");
        add("Rescan the watch folder immediately and queue any new stacks.",
            "立即重新扫描监视文件夹并将任何新栈加入队列。");
        add("Queue the open stack with the current fusion parameters, format, quality, and crop ROI.",
            "将当前打开的栈按当前融合参数、格式、质量和裁剪区域加入队列。");
        add("Queue a folder of TIFF or raster frames as one stack.", "将一个 TIFF 或栅格帧文件夹作为一个栈加入队列。");
        add("Remove the selected queued job.", "移除所选的排队任务。");
        add("Remove every queued batch job.", "移除所有排队的批处理任务。");
        add("Choose the folder for jobs added from now on.", "选择此后添加任务的输出文件夹。");
        add("Write each job next to its input stack.", "将每个任务输出到其输入栈旁边。");
        add("Render and export every queued job sequentially.", "依次渲染并导出所有排队任务。");
        add("Cancel the active batch job and skip remaining jobs.",
            "取消当前批处理任务并跳过剩余任务。");
        add("Queued", "已排队");
        add("Rendering", "渲染中");
        add("Done", "完成");
        add("Failed", "失败");
        add("Cancelled", "已取消");
        add("Inputs:", "输入：");
        add("Output:", "输出：");
        return m;
    }();
    return map;
}

struct CatalogRow {
    const char* english;
    const char* ja;
    const char* ko;
    const char* fr;
    const char* de;
    const char* es;
    const char* ru;
    const char* pt;
    const char* it;
    const char* nl;
    const char* pl;
};

const CatalogRow kCatalogRows[] = {
#include "native_gui_i18n_catalog.inc"
};

enum class ResolvedLanguage {
    English,
    Chinese,
    Japanese,
    Korean,
    French,
    German,
    Spanish,
    Russian,
    Portuguese,
    Italian,
    Dutch,
    Polish,
};

const CatalogRow* catalog_row(const QString& english) {
    static const QHash<QString, const CatalogRow*> rows = [] {
        QHash<QString, const CatalogRow*> out;
        for (const CatalogRow& row : kCatalogRows) {
            out.insert(QString::fromUtf8(row.english), &row);
        }
        return out;
    }();
    const auto found = rows.constFind(english);
    return found == rows.constEnd() ? nullptr : found.value();
}

const char* catalog_translation(const CatalogRow& row, ResolvedLanguage language) {
    switch (language) {
        case ResolvedLanguage::Japanese: return row.ja;
        case ResolvedLanguage::Korean: return row.ko;
        case ResolvedLanguage::French: return row.fr;
        case ResolvedLanguage::German: return row.de;
        case ResolvedLanguage::Spanish: return row.es;
        case ResolvedLanguage::Russian: return row.ru;
        case ResolvedLanguage::Portuguese: return row.pt;
        case ResolvedLanguage::Italian: return row.it;
        case ResolvedLanguage::Dutch: return row.nl;
        case ResolvedLanguage::Polish: return row.pl;
        case ResolvedLanguage::Chinese:
        case ResolvedLanguage::English:
            break;
    }
    return nullptr;
}

QString strip_mnemonic(const QString& text, bool* hasMnemonic, QChar* mnemonic) {
    QString out;
    out.reserve(text.size());
    bool found = false;
    QChar marker;
    for (int i = 0; i < text.size(); ++i) {
        const QChar ch = text.at(i);
        if (ch == QChar('&') && i + 1 < text.size()) {
            if (text.at(i + 1) == QChar('&')) {
                out += QChar('&');
                ++i;
                continue;
            }
            marker = text.at(i + 1);
            found = true;
            continue;
        }
        out += ch;
    }
    if (hasMnemonic) *hasMnemonic = found;
    if (mnemonic) *mnemonic = marker;
    return out;
}

QString apply_mnemonic(const QString& translated, bool hasMnemonic, QChar mnemonic) {
    if (!hasMnemonic || mnemonic.isNull() || translated.contains(QChar('&'))) return translated;
    const QString marker = QStringLiteral(" (&%1)").arg(mnemonic);
    if (translated.endsWith(QStringLiteral("..."))) {
        return translated.left(translated.size() - 3) + marker + QStringLiteral("...");
    }
    return translated + marker;
}

struct DynamicRule {
    QRegularExpression pattern;
    std::function<QString(const QRegularExpressionMatch&)> format;
};

const QList<DynamicRule>& dynamic_rules() {
    static const QList<DynamicRule> rules = [] {
        QList<DynamicRule> out;
        auto add = [&out](const char* pattern,
                          std::function<QString(const QRegularExpressionMatch&)> fn) {
            out.append({QRegularExpression(QString::fromUtf8(pattern)), std::move(fn)});
        };

        add("^Folder (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("文件夹 %1").arg(m.captured(1));
        });
        add("^Native GUI does not support non-default project field: (.+)$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("原生 GUI 不支持非默认项目字段：%1").arg(m.captured(1));
            });
        add("^Unsupported OpenFocus project root field: (.+)$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("不支持的 OpenFocus 项目根字段：%1").arg(m.captured(1));
            });
        add("^Strokes: (\\d+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("笔触：%1").arg(m.captured(1));
        });
        add("^Stack: (\\d+) frames \\((\\d+) excluded\\) — ready to render$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("栈：%1 帧（已排除 %2 帧）— 可以渲染")
                    .arg(m.captured(1), m.captured(2));
            });
        add("^Open at least two TIFF or raster frames \\(found (\\d+)\\)\\.$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("请至少打开两个 TIFF 或栅格帧（找到 %1 个）。").arg(m.captured(1));
            });
        add("^Render ended unexpectedly \\(state (\\d+)\\)\\.$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("渲染意外结束（状态 %1）。").arg(m.captured(1));
            });
        add("^Crop ROI (\\d+)×(\\d+) at (\\d+),(\\d+) is outside output (\\d+)×(\\d+)\\.$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("裁剪区域 %1×%2 位于 %3,%4，超出输出 %5×%6。")
                    .arg(m.captured(1), m.captured(2), m.captured(3),
                         m.captured(4), m.captured(5), m.captured(6));
            });
        add("^OpenFocus smoothing must be between 1 and (\\d+) to save a "
            "Python-compatible project\\.$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("OpenFocus 平滑值必须在 1 到 %1 之间才能保存为 "
                                         "Python 兼容项目。").arg(m.captured(1));
            });
        add("^Project has no parameters for (.+)\\.$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("项目没有 %1 的参数。").arg(m.captured(1));
        });
        add("^Profile name must be (\\d+) characters or fewer\\.$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("配置名称不得超过 %1 个字符。").arg(m.captured(1));
            });
        add("^A profile named \"(.*)\" already exists\\.$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("名为“%1”的配置已存在。").arg(m.captured(1));
            });
        add("^OpenFocus Native — (\\d+) frames · (.*)$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("OpenFocus 原生 — %1 帧 · %2")
                    .arg(m.captured(1), m.captured(2));
            });
        add("^OpenFocus Native — (.*)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("OpenFocus 原生 — %1").arg(m.captured(1));
        });
        add("^Stack: (\\d+) frames — ready to render$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("栈：%1 帧 — 可以渲染").arg(m.captured(1));
        });
        add("^Rendering (\\d+)/(\\d+) · (.*) · (\\d+) ms$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("渲染中 %1/%2 · %3 · %4 ms")
                .arg(m.captured(1), m.captured(2), m.captured(3), m.captured(4));
        });
        add("^Done — (\\d+) frames · (\\d+) ms$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("完成 — %1 帧 · %2 ms").arg(m.captured(1), m.captured(2));
        });
        add("^Cancelled — (\\d+) ms$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("已取消 — %1 ms").arg(m.captured(1));
        });
        add("^Failed — (\\d+) ms$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("失败 — %1 ms").arg(m.captured(1));
        });
        add("^Crop ROI (\\d+)×(-?\\d+) at (-?\\d+),(-?\\d+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("裁剪区域 %1×%2 位于 (%3,%4)")
                .arg(m.captured(1), m.captured(2), m.captured(3), m.captured(4));
        });
        add("^Saved project (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("已保存项目 %1").arg(m.captured(1));
        });
        add("^Loaded OpenFocus project (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("已加载 OpenFocus 项目 %1").arg(m.captured(1));
        });
        add("^Loaded project (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("已加载项目 %1").arg(m.captured(1));
        });
        add("^Exported (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("已导出 %1").arg(m.captured(1));
        });
        add("^Batch — (\\d+) job\\(s\\) queued$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("批处理 — 已排队 %1 个任务").arg(m.captured(1));
        });
        add("^Batch (\\d+)/(\\d+) · (.*) · (\\d+)/(\\d+) · (.*)$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("批处理 %1/%2 · %3 · %4/%5 · %6")
                    .arg(m.captured(1), m.captured(2), m.captured(3),
                         m.captured(4), m.captured(5), m.captured(6));
            });
        add("^Batch (\\d+)/(\\d+) · (.*)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("批处理 %1/%2 · %3")
                .arg(m.captured(1), m.captured(2), m.captured(3));
        });
        add("^Batch cancelled — (\\d+) done, (\\d+) failed · (\\d+) ms$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("批处理已取消 — 完成 %1，失败 %2 · %3 ms")
                    .arg(m.captured(1), m.captured(2), m.captured(3));
            });
        add("^Batch finished — (\\d+) done, (\\d+) failed · (\\d+) ms$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("批处理完成 — 完成 %1，失败 %2 · %3 ms")
                    .arg(m.captured(1), m.captured(2), m.captured(3));
            });
        add("^Batch finished — (\\d+) job\\(s\\) exported · (\\d+) ms$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("批处理完成 — 已导出 %1 个任务 · %2 ms")
                    .arg(m.captured(1), m.captured(2));
            });
        add("^Depth map (\\d+)×(\\d+) · (\\d+) frames · Turbo colorization$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("深度图 %1×%2 · %3 帧 · Turbo 着色")
                    .arg(m.captured(1), m.captured(2), m.captured(3));
            });
        add("^Depth map exported: (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("深度图已导出：%1").arg(m.captured(1));
        });
        add("^Watch folder: (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("监视文件夹：%1").arg(m.captured(1));
        });
        add("^Output folder: (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("输出文件夹：%1").arg(m.captured(1));
        });
        add("^Watch off · (\\d+) queued$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("监视关闭 · %1 个已排队").arg(m.captured(1));
        });
        add("^Watching · (\\d+) queued$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("监视中 · %1 个已排队").arg(m.captured(1));
        });
        add("^Watch error: (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("监视错误：%1").arg(translate_text(m.captured(1)));
        });
        add("^Watch queued (\\d+) stack\\(s\\) — press Run Batch to render$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("监视已排队 %1 个栈 — 按“运行批处理”渲染").arg(m.captured(1));
            });
        add("^(\\d+) saved profiles$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("%1 个已保存配置").arg(m.captured(1));
        });
        add("^Wipe frame (\\d+)/(\\d+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("擦除帧 %1/%2").arg(m.captured(1), m.captured(2));
        });
        add("^Split (\\d+)%$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("分割 %1%").arg(m.captured(1));
        });
        add("^Delete profile \"(.*)\"\\?$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("删除配置“%1”？").arg(m.captured(1));
        });
        add("^Rendering (\\d+)/(\\d+) · (.+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("渲染中 %1/%2 · %3")
                .arg(m.captured(1), m.captured(2), m.captured(3));
        });
        add("^Rendering (\\d+)/(\\d+)$", [](const QRegularExpressionMatch& m) {
            return QString::fromUtf8("渲染中 %1/%2").arg(m.captured(1), m.captured(2));
        });
        add("^(Queued|Rendering|Done|Failed|Cancelled) · (.+)$",
            [](const QRegularExpressionMatch& m) {
                return translate_text(m.captured(1)) + QStringLiteral(" · ") + m.captured(2);
            });
        add("^Inputs:\\n([\\s\\S]*)\\nOutput:\\n([\\s\\S]*)$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("输入：\n%1\n输出：\n%2")
                    .arg(m.captured(1), m.captured(2));
            });
        add("^Method (.+) · radius (\\d+) · feather (\\d+(?:\\.\\d+)?) · smoothing "
            "(\\d+(?:\\.\\d+)?) · align (.+) · exposure (.+) · threads (-?\\d+) · (.+) q(\\d+)$",
            [](const QRegularExpressionMatch& m) {
                return QString::fromUtf8("方法 %1 · 半径 %2 · 羽化 %3 · 平滑 %4 · 对齐 %5 · "
                                         "曝光 %6 · 线程 %7 · %8 q%9")
                    .arg(m.captured(1), m.captured(2), m.captured(3), m.captured(4),
                         m.captured(5), m.captured(6), m.captured(7), m.captured(8),
                         m.captured(9));
            });
        return out;
    }();
    return rules;
}

const QVector<QPair<QString, QString>>& prefix_translations() {
    static const QVector<QPair<QString, QString>> prefixes = {
        {QStringLiteral("Watch: "), QString::fromUtf8("监视：")},
        {QStringLiteral("manual watch scan failed: "), QString::fromUtf8("手动监视扫描失败：")},
        {QStringLiteral("Profile not found: "), QString::fromUtf8("未找到配置：")},
        {QStringLiteral("Project source file is missing: "), QString::fromUtf8("项目源文件缺失：")},
        {QStringLiteral("Unsupported image format: "), QString::fromUtf8("不支持的图像格式：")},
        {QStringLiteral("Unsupported template field: "), QString::fromUtf8("不支持的模板字段：")},
        {QStringLiteral("Invalid template field: "), QString::fromUtf8("无效的模板字段：")},
        {QStringLiteral("Unsupported template version: "), QString::fromUtf8("不支持的模板版本：")},
        {QStringLiteral("Unsupported template fusion method: "), QString::fromUtf8("不支持的模板融合方法：")},
        {QStringLiteral("Unsupported template alignment method: "), QString::fromUtf8("不支持的模板对齐方法：")},
        {QStringLiteral("Unsupported template method: "), QString::fromUtf8("不支持的模板方法：")},
        {QStringLiteral("Unsupported template method parameter: "), QString::fromUtf8("不支持的模板方法参数：")},
        {QStringLiteral("Unsupported template option: "), QString::fromUtf8("不支持的模板选项：")},
        {QStringLiteral("Unsupported template registration parameter: "), QString::fromUtf8("不支持的模板配准参数：")},
        {QStringLiteral("Unsupported template brightness option: "), QString::fromUtf8("不支持的模板亮度选项：")},
        {QStringLiteral("Could not read template file: "), QString::fromUtf8("无法读取模板文件：")},
        {QStringLiteral("Could not write template file: "), QString::fromUtf8("无法写入模板文件：")},
        {QStringLiteral("Image format is not supported in this build: "),
         QString::fromUtf8("此构建不支持该图像格式：")},
        {QStringLiteral("Unsupported native GUI fusion method: "),
         QString::fromUtf8("不支持的原生 GUI 融合方法：")},
        {QStringLiteral("Unsupported native GUI alignment method: "),
         QString::fromUtf8("不支持的原生 GUI 对齐方法：")},
        {QStringLiteral("Could not create output directory: "),
         QString::fromUtf8("无法创建输出目录：")},
        {QStringLiteral("Depth map preview failed: "), QString::fromUtf8("深度图预览失败：")},
        {QStringLiteral("Tone preview failed: "), QString::fromUtf8("色调预览失败：")},
        {QStringLiteral("Preview failed — "), QString::fromUtf8("预览失败 — ")},
        {QStringLiteral("Export failed: "), QString::fromUtf8("导出失败：")},
        {QStringLiteral("Failed: "), QString::fromUtf8("失败：")},
        {QStringLiteral("Error: "), QString::fromUtf8("错误：")},
    };
    return prefixes;
}

constexpr int kLanguageCount = 13;

bool g_installed = false;
ResolvedLanguage g_resolved_language = ResolvedLanguage::English;
UiLanguage g_selection = UiLanguage::System;
QString g_settings_file;
QPointer<QMenu> g_language_menu;
QPointer<QAction> g_actions[kLanguageCount];
QPointer<QObject> g_controller;

UiLanguage language_from_name(const QString& name) {
    const QString normalized = name.trimmed().toLower();
    if (normalized == QStringLiteral("english")) return UiLanguage::English;
    if (normalized == QStringLiteral("chinese") || normalized == QStringLiteral("zh") ||
        normalized == QStringLiteral("简体中文")) {
        return UiLanguage::Chinese;
    }
    if (normalized == QStringLiteral("japanese") || normalized == QStringLiteral("ja") ||
        normalized == QStringLiteral("日本語")) {
        return UiLanguage::Japanese;
    }
    if (normalized == QStringLiteral("korean") || normalized == QStringLiteral("ko") ||
        normalized == QStringLiteral("한국어")) {
        return UiLanguage::Korean;
    }
    if (normalized == QStringLiteral("french") || normalized == QStringLiteral("fr") ||
        normalized == QStringLiteral("français") || normalized == QStringLiteral("francais")) {
        return UiLanguage::French;
    }
    if (normalized == QStringLiteral("german") || normalized == QStringLiteral("de") ||
        normalized == QStringLiteral("deutsch")) {
        return UiLanguage::German;
    }
    if (normalized == QStringLiteral("spanish") || normalized == QStringLiteral("es") ||
        normalized == QStringLiteral("español") || normalized == QStringLiteral("espanol")) {
        return UiLanguage::Spanish;
    }
    if (normalized == QStringLiteral("russian") || normalized == QStringLiteral("ru") ||
        normalized == QStringLiteral("русский")) {
        return UiLanguage::Russian;
    }
    if (normalized == QStringLiteral("portuguese") || normalized == QStringLiteral("pt") ||
        normalized == QStringLiteral("português") || normalized == QStringLiteral("portugues")) {
        return UiLanguage::Portuguese;
    }
    if (normalized == QStringLiteral("italian") || normalized == QStringLiteral("it") ||
        normalized == QStringLiteral("italiano")) {
        return UiLanguage::Italian;
    }
    if (normalized == QStringLiteral("dutch") || normalized == QStringLiteral("nl") ||
        normalized == QStringLiteral("nederlands")) {
        return UiLanguage::Dutch;
    }
    if (normalized == QStringLiteral("polish") || normalized == QStringLiteral("pl") ||
        normalized == QStringLiteral("polski")) {
        return UiLanguage::Polish;
    }
    return UiLanguage::System;
}

QString language_to_name(UiLanguage language) {
    switch (language) {
        case UiLanguage::English: return QStringLiteral("english");
        case UiLanguage::Chinese: return QStringLiteral("chinese");
        case UiLanguage::Japanese: return QStringLiteral("japanese");
        case UiLanguage::Korean: return QStringLiteral("korean");
        case UiLanguage::French: return QStringLiteral("french");
        case UiLanguage::German: return QStringLiteral("german");
        case UiLanguage::Spanish: return QStringLiteral("spanish");
        case UiLanguage::Russian: return QStringLiteral("russian");
        case UiLanguage::Portuguese: return QStringLiteral("portuguese");
        case UiLanguage::Italian: return QStringLiteral("italian");
        case UiLanguage::Dutch: return QStringLiteral("dutch");
        case UiLanguage::Polish: return QStringLiteral("polish");
        case UiLanguage::System: break;
    }
    return QStringLiteral("system");
}

std::unique_ptr<QSettings> make_settings(const QString& settingsFile) {
    if (!settingsFile.isEmpty()) {
        return std::make_unique<QSettings>(settingsFile, QSettings::IniFormat);
    }
    return std::make_unique<QSettings>();
}

UiLanguage read_language_setting(const QString& settingsFile) {
    auto settings = make_settings(settingsFile);
    return language_from_name(settings->value(QString::fromLatin1(kLanguageKey),
                                              QStringLiteral("system")).toString());
}

void write_language_setting(const QString& settingsFile, UiLanguage language) {
    auto settings = make_settings(settingsFile);
    settings->setValue(QString::fromLatin1(kLanguageKey), language_to_name(language));
    settings->sync();
}

ResolvedLanguage resolve_language(UiLanguage selection, const QLocale& locale) {
    switch (selection) {
        case UiLanguage::English: return ResolvedLanguage::English;
        case UiLanguage::Chinese: return ResolvedLanguage::Chinese;
        case UiLanguage::Japanese: return ResolvedLanguage::Japanese;
        case UiLanguage::Korean: return ResolvedLanguage::Korean;
        case UiLanguage::French: return ResolvedLanguage::French;
        case UiLanguage::German: return ResolvedLanguage::German;
        case UiLanguage::Spanish: return ResolvedLanguage::Spanish;
        case UiLanguage::Russian: return ResolvedLanguage::Russian;
        case UiLanguage::Portuguese: return ResolvedLanguage::Portuguese;
        case UiLanguage::Italian: return ResolvedLanguage::Italian;
        case UiLanguage::Dutch: return ResolvedLanguage::Dutch;
        case UiLanguage::Polish: return ResolvedLanguage::Polish;
        case UiLanguage::System: break;
    }
    switch (locale.language()) {
        case QLocale::Chinese: return ResolvedLanguage::Chinese;
        case QLocale::Japanese: return ResolvedLanguage::Japanese;
        case QLocale::Korean: return ResolvedLanguage::Korean;
        case QLocale::French: return ResolvedLanguage::French;
        case QLocale::German: return ResolvedLanguage::German;
        case QLocale::Spanish: return ResolvedLanguage::Spanish;
        case QLocale::Russian: return ResolvedLanguage::Russian;
        case QLocale::Portuguese: return ResolvedLanguage::Portuguese;
        case QLocale::Italian: return ResolvedLanguage::Italian;
        case QLocale::Dutch: return ResolvedLanguage::Dutch;
        case QLocale::Polish: return ResolvedLanguage::Polish;
        default: return ResolvedLanguage::English;
    }
}

QString sync_property_key(const char* role, const char* suffix) {
    return QStringLiteral("_of_i18n_%1_%2").arg(QLatin1String(role), QLatin1String(suffix));
}

template <typename Getter, typename Setter>
void sync_text_property(QObject* object, const char* role, Getter getter, Setter setter) {
    if (!object) return;
    const QByteArray srcKey = sync_property_key(role, "src").toUtf8();
    const QByteArray outKey = sync_property_key(role, "out").toUtf8();
    const QString current = getter();
    const QVariant srcValue = object->property(srcKey.constData());
    const QVariant outValue = object->property(outKey.constData());
    QString source = srcValue.toString();
    const QString applied = outValue.toString();
    if (!srcValue.isValid() || (current != applied && current != source)) {
        source = current;
    }
    const QString translated = translate_text(source);
    if (current != translated) setter(translated);
    object->setProperty(srcKey.constData(), source);
    object->setProperty(outKey.constData(), translated);
}

void translate_combo_items(QComboBox* combo) {
    if (!combo) return;
    QStringList current;
    current.reserve(combo->count());
    for (int i = 0; i < combo->count(); ++i) current << combo->itemText(i);
    const QByteArray srcKey = sync_property_key("combo_items", "src").toUtf8();
    const QByteArray outKey = sync_property_key("combo_items", "out").toUtf8();
    const QVariant srcValue = combo->property(srcKey.constData());
    const QVariant outValue = combo->property(outKey.constData());
    QStringList source = srcValue.toStringList();
    const QStringList applied = outValue.toStringList();
    if (!srcValue.isValid() || (current != applied && current != source)) {
        source = current;
    }
    QStringList translated;
    translated.reserve(source.size());
    for (const QString& item : source) translated << translate_text(item);
    if (translated != current) {
        const QSignalBlocker blocker(combo);
        for (int i = 0; i < translated.size() && i < combo->count(); ++i) {
            combo->setItemText(i, translated.at(i));
        }
    }
    combo->setProperty(srcKey.constData(), source);
    combo->setProperty(outKey.constData(), translated);
}

void translate_action(QAction* action) {
    if (!action) return;
    sync_text_property(action, "action_text", [action]() { return action->text(); },
                       [action](const QString& text) { action->setText(text); });
    sync_text_property(action, "action_tip", [action]() { return action->toolTip(); },
                       [action](const QString& text) { action->setToolTip(text); });
}

void translate_widget(QWidget* widget) {
    if (!widget) return;
    sync_text_property(widget, "window_title", [widget]() { return widget->windowTitle(); },
                       [widget](const QString& text) { widget->setWindowTitle(text); });
    sync_text_property(widget, "tooltip", [widget]() { return widget->toolTip(); },
                       [widget](const QString& text) { widget->setToolTip(text); });
    if (auto* menu = qobject_cast<QMenu*>(widget)) {
        translate_action(menu->menuAction());
    }
    if (auto* label = qobject_cast<QLabel*>(widget)) {
        sync_text_property(label, "label_text", [label]() { return label->text(); },
                           [label](const QString& text) { label->setText(text); });
    }
    if (auto* button = qobject_cast<QAbstractButton*>(widget)) {
        sync_text_property(button, "button_text", [button]() { return button->text(); },
                           [button](const QString& text) { button->setText(text); });
    }
    if (auto* group = qobject_cast<QGroupBox*>(widget)) {
        sync_text_property(group, "group_title", [group]() { return group->title(); },
                           [group](const QString& text) { group->setTitle(text); });
    }
    if (auto* combo = qobject_cast<QComboBox*>(widget)) {
        translate_combo_items(combo);
    }
    if (auto* line = qobject_cast<QLineEdit*>(widget)) {
        sync_text_property(line, "placeholder",
                           [line]() { return line->placeholderText(); },
                           [line](const QString& text) { line->setPlaceholderText(text); });
    }
}

void translate_tree(QObject* root) {
    if (!root) return;
    // Top-level QMenuBar menu actions may not be QObject children of the window,
    // so translate them explicitly (e.g. File -> ファイル / Fichier / Datei).
    if (auto* main = qobject_cast<QMainWindow*>(root)) {
        if (QMenuBar* bar = main->menuBar()) {
            for (QAction* action : bar->actions()) translate_action(action);
        }
    }
    QList<QObject*> objects;
    objects << root;
    objects.append(root->findChildren<QObject*>());
    for (QObject* object : objects) {
        if (auto* widget = qobject_cast<QWidget*>(object)) translate_widget(widget);
        if (auto* action = qobject_cast<QAction*>(object)) translate_action(action);
    }
}

class LanguageEventFilter final : public QObject {
public:
    explicit LanguageEventFilter(QObject* parent) : QObject(parent) {}

    bool eventFilter(QObject* watched, QEvent* event) override {
        if (event && event->type() == QEvent::Show) {
            if (auto* widget = qobject_cast<QWidget*>(watched)) {
                if (widget->isWindow()) translate_tree(widget);
            }
        }
        return QObject::eventFilter(watched, event);
    }
};

void apply_language_selection(UiLanguage selection, bool persist, const QString& settingsOverride) {
    g_selection = selection;
    g_resolved_language = resolve_language(selection, QLocale::system());
    if (persist) {
        write_language_setting(settingsOverride.isEmpty() ? g_settings_file : settingsOverride,
                               selection);
    }
    for (int i = 0; i < kLanguageCount; ++i) {
        if (!g_actions[i]) continue;
        const QSignalBlocker blocker(g_actions[i]);
        g_actions[i]->setChecked(g_actions[i]->data().toInt() == static_cast<int>(selection));
    }
    retranslate_all();
}

void collect_ui_texts(QWidget* window, QStringList* out) {
    if (!window || !out) return;
    QList<QObject*> objects;
    objects << window;
    objects.append(window->findChildren<QObject*>());
    auto add = [out](const QString& text) { out->append(text); };
    for (QObject* object : objects) {
        if (auto* widget = qobject_cast<QWidget*>(object)) {
            add(widget->windowTitle());
            add(widget->toolTip());
            if (auto* label = qobject_cast<QLabel*>(widget)) add(label->text());
            if (auto* button = qobject_cast<QAbstractButton*>(widget)) add(button->text());
            if (auto* group = qobject_cast<QGroupBox*>(widget)) add(group->title());
            if (auto* combo = qobject_cast<QComboBox*>(widget)) {
                for (int i = 0; i < combo->count(); ++i) add(combo->itemText(i));
            }
            if (auto* line = qobject_cast<QLineEdit*>(widget)) add(line->placeholderText());
        }
        if (auto* action = qobject_cast<QAction*>(object)) {
            add(action->text());
            add(action->toolTip());
        }
    }
}

bool run_i18n_smoke(QWidget* window, const QString& tempSettingsFile, QString* error) {
    auto fail = [error](const QString& message) {
        if (error) *error = message;
        return false;
    };

    const auto& table = translations();
    if (table.size() < 80) return fail(QStringLiteral("translation table is unexpectedly small"));
    for (auto it = table.cbegin(); it != table.cend(); ++it) {
        if (it.key().isEmpty() || it.value().isEmpty()) {
            return fail(QStringLiteral("translation table contains an empty key or value"));
        }
    }
    const struct {
        UiLanguage selection;
        const char* locale;
        ResolvedLanguage expected;
    } resolutionCases[] = {
        {UiLanguage::System, "zh_CN", ResolvedLanguage::Chinese},
        {UiLanguage::System, "zh_TW", ResolvedLanguage::Chinese},
        {UiLanguage::System, "ja_JP", ResolvedLanguage::Japanese},
        {UiLanguage::System, "ko_KR", ResolvedLanguage::Korean},
        {UiLanguage::System, "fr_FR", ResolvedLanguage::French},
        {UiLanguage::System, "de_DE", ResolvedLanguage::German},
        {UiLanguage::System, "es_ES", ResolvedLanguage::Spanish},
        {UiLanguage::System, "en_US", ResolvedLanguage::English},
        {UiLanguage::System, "ru_RU", ResolvedLanguage::Russian},
        {UiLanguage::System, "pt_BR", ResolvedLanguage::Portuguese},
        {UiLanguage::System, "it_IT", ResolvedLanguage::Italian},
        {UiLanguage::System, "nl_NL", ResolvedLanguage::Dutch},
        {UiLanguage::System, "pl_PL", ResolvedLanguage::Polish},
        {UiLanguage::English, "zh_CN", ResolvedLanguage::English},
        {UiLanguage::Chinese, "en_US", ResolvedLanguage::Chinese},
        {UiLanguage::Japanese, "en_US", ResolvedLanguage::Japanese},
        {UiLanguage::Korean, "en_US", ResolvedLanguage::Korean},
        {UiLanguage::French, "en_US", ResolvedLanguage::French},
        {UiLanguage::German, "en_US", ResolvedLanguage::German},
        {UiLanguage::Spanish, "en_US", ResolvedLanguage::Spanish},
        {UiLanguage::Russian, "en_US", ResolvedLanguage::Russian},
        {UiLanguage::Portuguese, "en_US", ResolvedLanguage::Portuguese},
        {UiLanguage::Italian, "en_US", ResolvedLanguage::Italian},
        {UiLanguage::Dutch, "en_US", ResolvedLanguage::Dutch},
        {UiLanguage::Polish, "en_US", ResolvedLanguage::Polish},
    };
    for (const auto& item : resolutionCases) {
        if (resolve_language(item.selection, QLocale(QString::fromLatin1(item.locale))) !=
            item.expected) {
            return fail(QStringLiteral("System language resolution is incorrect"));
        }
    }

    if (!window || !g_installed) return fail(QStringLiteral("language controls were not installed"));
    const QMenu* languageMenu = window->findChild<QMenu*>(QStringLiteral("nativeGuiLanguageMenu"));
    if (!languageMenu || languageMenu->actions().size() < kLanguageCount) {
        return fail(QStringLiteral("View language submenu is missing or incomplete"));
    }
    if (!g_language_menu || g_language_menu->actions().size() < kLanguageCount) {
        return fail(QStringLiteral("language menu controller is not attached"));
    }

    QFile::remove(tempSettingsFile);
    write_language_setting(tempSettingsFile, UiLanguage::Chinese);
    if (read_language_setting(tempSettingsFile) != UiLanguage::Chinese) {
        return fail(QStringLiteral("Chinese language setting did not persist"));
    }
    write_language_setting(tempSettingsFile, UiLanguage::English);
    if (read_language_setting(tempSettingsFile) != UiLanguage::English) {
        return fail(QStringLiteral("English language setting did not persist"));
    }
    write_language_setting(tempSettingsFile, UiLanguage::System);
    if (read_language_setting(tempSettingsFile) != UiLanguage::System) {
        return fail(QStringLiteral("System language setting did not persist"));
    }
    const UiLanguage catalogLanguages[] = {
        UiLanguage::Japanese, UiLanguage::Korean, UiLanguage::French,
        UiLanguage::German, UiLanguage::Spanish, UiLanguage::Russian,
        UiLanguage::Portuguese, UiLanguage::Italian, UiLanguage::Dutch,
        UiLanguage::Polish,
    };
    for (UiLanguage language : catalogLanguages) {
        write_language_setting(tempSettingsFile, language);
        if (read_language_setting(tempSettingsFile) != language) {
            return fail(QStringLiteral("catalog language setting did not persist"));
        }
    }
    {
        auto settings = make_settings(tempSettingsFile);
        settings->setValue(QStringLiteral("native-gui/language"), QStringLiteral("not-a-language"));
        settings->sync();
        if (read_language_setting(tempSettingsFile) != UiLanguage::System) {
            return fail(QStringLiteral("invalid language setting did not fall back to System"));
        }
    }
    QFile::remove(tempSettingsFile);

    const UiLanguage original = g_selection;
    apply_language_selection(UiLanguage::English, false, QString());
    QStringList englishTexts;
    collect_ui_texts(window, &englishTexts);
    const QString englishMenuTitle = g_language_menu ? g_language_menu->title() : QString();

    apply_language_selection(UiLanguage::Chinese, false, QString());
    QStringList chineseTexts;
    collect_ui_texts(window, &chineseTexts);
    if (englishTexts.size() != chineseTexts.size()) {
        apply_language_selection(original, false, QString());
        return fail(QStringLiteral("UI text inventory changed size after translation"));
    }
    int nonEmptyEnglish = 0;
    int nonEmptyChinese = 0;
    int changed = 0;
    for (int i = 0; i < englishTexts.size(); ++i) {
        if (!englishTexts.at(i).isEmpty()) ++nonEmptyEnglish;
        if (!chineseTexts.at(i).isEmpty()) ++nonEmptyChinese;
        if (!englishTexts.at(i).isEmpty() && chineseTexts.at(i).isEmpty()) {
            apply_language_selection(original, false, QString());
            return fail(QStringLiteral("a visible UI string became empty after translation"));
        }
        if (englishTexts.at(i) != chineseTexts.at(i)) ++changed;
    }
    if (nonEmptyEnglish <= 0 || nonEmptyEnglish != nonEmptyChinese || changed < 10) {
        apply_language_selection(original, false, QString());
        return fail(QStringLiteral("Chinese translation did not update enough visible UI strings"));
    }
    const QString chineseMenuTitle = g_language_menu ? g_language_menu->title() : QString();
    if (chineseMenuTitle.isEmpty() || chineseMenuTitle == englishMenuTitle) {
        apply_language_selection(original, false, QString());
        return fail(QStringLiteral("language menu title did not retranslate"));
    }
    if (translate_text(QStringLiteral("__untranslated_fallback_sentinel__")) !=
        QStringLiteral("__untranslated_fallback_sentinel__")) {
        apply_language_selection(original, false, QString());
        return fail(QStringLiteral("English fallback for missing translations is broken"));
    }

    const struct {
        UiLanguage selection;
        const char* fileText;
        const char* languageText;
    } catalogCases[] = {
        {UiLanguage::Japanese, "ファイル", "言語"},
        {UiLanguage::Korean, "파일", "언어"},
        {UiLanguage::French, "Fichier", "Langue"},
        {UiLanguage::German, "Datei", "Sprache"},
        {UiLanguage::Spanish, "Archivo", "Idioma"},
        {UiLanguage::Russian, "Файл", "Язык"},
        {UiLanguage::Portuguese, "Arquivo", "Idioma"},
        {UiLanguage::Italian, "File", "Lingua"},
        {UiLanguage::Dutch, "Bestand", "Taal"},
        {UiLanguage::Polish, "Plik", "Język"},
    };
    for (const auto& item : catalogCases) {
        apply_language_selection(item.selection, false, QString());
        if (translate_text(QStringLiteral("File")) != QString::fromUtf8(item.fileText) ||
            translate_text(QStringLiteral("Language")) != QString::fromUtf8(item.languageText)) {
            apply_language_selection(original, false, QString());
            return fail(QStringLiteral("catalog translation lookup mismatch"));
        }
        if (translate_text(QStringLiteral("__untranslated_fallback_sentinel__")) !=
            QStringLiteral("__untranslated_fallback_sentinel__")) {
            apply_language_selection(original, false, QString());
            return fail(QStringLiteral("English fallback for missing catalog translations is broken"));
        }
        QStringList catalogTexts;
        collect_ui_texts(window, &catalogTexts);
        if (catalogTexts.size() != englishTexts.size()) {
            apply_language_selection(original, false, QString());
            return fail(QStringLiteral("UI text inventory changed size after catalog translation"));
        }
        int nonEmptyCatalog = 0;
        int catalogChanged = 0;
        for (int i = 0; i < catalogTexts.size(); ++i) {
            if (!catalogTexts.at(i).isEmpty()) ++nonEmptyCatalog;
            if (!englishTexts.at(i).isEmpty() && catalogTexts.at(i).isEmpty()) {
                apply_language_selection(original, false, QString());
                return fail(QStringLiteral("a visible UI string became empty after catalog translation"));
            }
            if (englishTexts.at(i) != catalogTexts.at(i)) ++catalogChanged;
        }
        if (nonEmptyEnglish != nonEmptyCatalog || catalogChanged < 1) {
            apply_language_selection(original, false, QString());
            return fail(QStringLiteral("catalog translation did not update visible UI strings"));
        }
        const QString catalogMenuTitle = g_language_menu ? g_language_menu->title() : QString();
        if (catalogMenuTitle.isEmpty() || catalogMenuTitle == englishMenuTitle ||
            catalogMenuTitle != QString::fromUtf8(item.languageText)) {
            apply_language_selection(original, false, QString());
            return fail(QStringLiteral("language menu title did not retranslate for catalog language"));
        }
    }
    apply_language_selection(UiLanguage::English, false, QString());
    QStringList restoredTexts;
    collect_ui_texts(window, &restoredTexts);
    if (restoredTexts != englishTexts ||
        (g_language_menu ? g_language_menu->title() : QString()) != englishMenuTitle) {
        apply_language_selection(original, false, QString());
        return fail(QStringLiteral("switching back to English did not restore UI strings"));
    }

    apply_language_selection(original, false, QString());
    QFile::remove(tempSettingsFile);
    return true;
}

}  // namespace

QString translate_text(const QString& english) {
    if (english.isEmpty() || g_resolved_language == ResolvedLanguage::English) return english;
    bool hasMnemonic = false;
    QChar mnemonic;
    const QString key = strip_mnemonic(english, &hasMnemonic, &mnemonic);
    if (g_resolved_language != ResolvedLanguage::Chinese) {
        if (const CatalogRow* row = catalog_row(key)) {
            if (const char* text = catalog_translation(*row, g_resolved_language)) {
                if (*text) return apply_mnemonic(QString::fromUtf8(text), hasMnemonic, mnemonic);
            }
        }
        return english;
    }
    const auto& table = translations();
    const auto found = table.constFind(key);
    if (found != table.constEnd()) {
        return apply_mnemonic(found.value(), hasMnemonic, mnemonic);
    }
    for (const auto& prefix : prefix_translations()) {
        if (key.startsWith(prefix.first)) {
            const QString rest = key.mid(prefix.first.size());
            if (rest.isEmpty()) return english;
            return apply_mnemonic(prefix.second + translate_text(rest), hasMnemonic, mnemonic);
        }
    }
    for (const auto& rule : dynamic_rules()) {
        const QRegularExpressionMatch match = rule.pattern.match(english);
        if (match.hasMatch()) {
            const QString result = rule.format(match);
            if (!result.isEmpty()) return apply_mnemonic(result, hasMnemonic, mnemonic);
        }
    }
    return english;
}

void set_localized_text(QLabel* label, const QString& english) {
    if (!label) return;
    const QString translated = translate_text(english);
    const QByteArray srcKey = sync_property_key("label_text", "src").toUtf8();
    const QByteArray outKey = sync_property_key("label_text", "out").toUtf8();
    label->setProperty(srcKey.constData(), english);
    label->setProperty(outKey.constData(), translated);
    if (label->text() != translated) label->setText(translated);
}

void retranslate_all() {
    const QWidgetList tops = QApplication::topLevelWidgets();
    for (QWidget* top : tops) {
        translate_tree(top);
        QList<QWidget*> widgets;
        widgets << top;
        widgets.append(top->findChildren<QWidget*>());
        for (QWidget* widget : widgets) {
            if (widget) widget->update();
        }
    }
}

void install_language_controls(QWidget* parent, QMenu* viewMenu, const QString& settingsFile) {
    if (!parent || !viewMenu || g_installed) return;
    g_installed = true;
    g_settings_file = settingsFile;
    g_selection = read_language_setting(settingsFile);
    g_resolved_language = resolve_language(g_selection, QLocale::system());

    QMenu* languageMenu = viewMenu->addMenu(QStringLiteral("Language"));
    languageMenu->setObjectName(QStringLiteral("nativeGuiLanguageMenu"));
    g_language_menu = languageMenu;
    auto* group = new QActionGroup(languageMenu);
    group->setExclusive(true);
    const struct {
        UiLanguage language;
        const char* label;
    } items[] = {
        {UiLanguage::System, "System"},
        {UiLanguage::English, "English"},
        {UiLanguage::Chinese, "简体中文"},
        {UiLanguage::Japanese, "日本語"},
        {UiLanguage::Korean, "한국어"},
        {UiLanguage::French, "Français"},
        {UiLanguage::German, "Deutsch"},
        {UiLanguage::Spanish, "Español"},
        {UiLanguage::Russian, "Русский"},
        {UiLanguage::Portuguese, "Português"},
        {UiLanguage::Italian, "Italiano"},
        {UiLanguage::Dutch, "Nederlands"},
        {UiLanguage::Polish, "Polski"},
    };
    for (int i = 0; i < kLanguageCount; ++i) {
        QAction* action = languageMenu->addAction(QString::fromUtf8(items[i].label));
        action->setCheckable(true);
        action->setActionGroup(group);
        action->setData(static_cast<int>(items[i].language));
        action->setChecked(items[i].language == g_selection);
        const UiLanguage selection = items[i].language;
        QObject::connect(action, &QAction::triggered, languageMenu, [selection](bool) {
            apply_language_selection(selection, true, QString());
        });
        g_actions[i] = action;
    }
    auto* filter = new LanguageEventFilter(parent);
    qApp->installEventFilter(filter);
    g_controller = filter;
    translate_tree(parent);
    QTimer::singleShot(0, parent, [parent]() {
        if (parent) translate_tree(parent);
    });
}

void run_i18n_smoke_or_exit(QWidget* window, const QString& tempSettingsFile) {
    QString error;
    const bool ok = run_i18n_smoke(window, tempSettingsFile, &error);
    QFile::remove(tempSettingsFile);
    if (!ok) {
        std::fprintf(stderr, "native-gui i18n smoke failed: %s\n",
                     error.toUtf8().constData());
        std::fflush(stderr);
        std::exit(2);
    }
}

}  // namespace openfocus::native_gui
