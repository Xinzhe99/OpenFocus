<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>每个焦平面，一张全清晰图像。</strong></p>

<p align="center">
  十一种融合算法、五种配准选项（含不配准），以及为微距、显微与工业图像栈准备的源帧修饰工作区。端到端 16 位、无界面 CLI，界面支持十二种语言。
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="许可：Apache 2.0 与模型条款"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 桌面版与 CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">下载</a> ·
  <a href="../USER_MANUAL_ZH.md">文档</a> ·
  <a href="../../CHANGELOG.md">更新日志</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <strong>简体中文</strong> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.ru.md">Русский</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.pt.md">Português</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="OpenFocus 界面" width="880">
</p>

## 📢 最新动态

> [!NOTE]
> **OpenFocus 2.1.2** 新增桌面端与命令行批处理视频输入（与图像堆栈文件夹混排）、支持最大化与 F11 全屏的响应式功能窗口（深度图画布优先并支持按需展开多光源控制），大幅优化大图输出/堆栈预览（1:1 按需取原图并保持标注与 ICC 一致）及深度图、对比、修饰、实时预览响应速度，加速 RAW 解码、融合、配准与 StackMFF V4 CUDA 流式推理，升级持久坏点簇修复与全不透明 Alpha PNG 兼容，并为 Windows、Apple Silicon macOS 与 Linux x86-64 的 2.1.1 用户提供更小的应用内增量更新。[下载](https://openfocus.top/#download) · [更新日志](../../CHANGELOG.md#212---2026-12-02)

更早的版本见 [更新日志](../../CHANGELOG.md)。

📸 如果使用 OpenFocus 生成的图片对外发布，欢迎注明：

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

并非强制要求，但非常感谢。

<a id="features"></a>
## 功能

<table>
<tr>
<td width="46%" valign="middle">

### AI 融合

StackMFF V4 使用流式 AI 混合或选择最清晰的源像素并估计焦点深度。下方演示展示 StackMFF V3。

[融合方法 →](../../docs/FUSION_METHODS.md) · [基准脚本 →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="同一图像栈上的 StackMFF V3 与引导滤波" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 滑动 (Wipe) 对比

拖动分割线，直接对比源帧与融合结果。

[用户手册 →](../USER_MANUAL_ZH.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="源帧与融合结果的 A/B 滑动对比" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 方法对比

并排比较融合方法，采用选中的结果或将其设置应用到主窗口。

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="八种融合方法的并排对比" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 深度图与 3D

支持八种具备深度输出能力的算法，生成深度图、标定物理 Z、测量标定折线剖面与台阶高度（CSV）、导出彩色 PNG 或 32 位浮点 TIFF 深度图，并导出带纹理的 3D OBJ 表面。

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="同一图像栈的深度图与 3D 曲面" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 源帧修饰

使用参与融合的源帧进行画笔修饰，可在融合前逐帧涂抹排除不需要的区域，并保存包含融合结果、源帧与完整撤销/重做历史的可恢复修饰工程。自动背景会用一张真实源帧替换杂乱的堆叠背景，并标出没有任何帧拍清晰的区域。

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="源帧与结果并列的修饰工作区" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 批处理

同时处理多个图像栈文件夹与视频文件（MP4、AVI、MOV、MKV、WMV、FLV、WebM），支持大栈分组融合，并在监控文件夹到达时检查重复帧、大位移与对焦步长缺口。

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="批处理对话框" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 出版级比例尺

通过 TIFF 元数据或手动输入标定比例尺，并将其绘制到导出图像中。

[用户手册 →](../USER_MANUAL_ZH.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="带实时预览的比例尺对话框" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 标签与图注

为源图、对齐栈或输出添加具有独立帧范围和样式的标签与图注。

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="标签与图注" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 可由 Agent 驱动

通过受令牌保护的本地通道，让 Agent 控制窗口、处理图像并导出结果。

[协议 →](../../docs/AGENT_CONTROL_SPEC.md) · [技能 →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agent 驱动实时 GUI：加载、AI 渲染、对比、修饰、滑动对比、深度与标签" width="100%" /></picture></a>

</td>
</tr>
</table>

**另外还有：**

- **工作流**——图像栈浏览、清晰度曲线、原始像素缩放与放大镜、ROI、逐帧排除蒙版、曝光参考帧选择、监控文件夹到达检查以及可复用设置。
- **显微就绪**——端到端 16 位处理、TIFF 与 OME-TIFF Z 栈、标定显微扫描拼接（TIFF/BigTIFF）、RGB 分通道曝光均衡、自动持久坏点修复、比例尺标定与灰尘校正。
- **图像格式与色彩**——基于显示器 ICC 配置的桌面预览色彩管理、混合色彩配置文件的 16 位广色域工作空间融合、透明与不透明 RGBA PNG、RAW/HEIC、视频文件与 ICC 配置文件保留。
- **无界面 CLI**——批处理文件夹与视频文件、darktable CLI 导出/回传工作流、可复用配方、EXIF 对焦步数排序、自动背景、`--experimental` / `--legacy` 算法层级与 JSON 输出。
- **工程与恢复**——`.ofproj` 会话文件、可恢复修饰工程、保存逐帧排除蒙版、撤销/重做与崩溃恢复。
- **十二种界面语言**——按系统区域自动检测，可通过 `locales/<code>.py` 添加语言。
- **内存管理**——按 RAM 预算限制帧或分块并发，使用磁盘中间存储，并仅在选用 AI 方法时加载模型。

OpenFocus A、B、C 以及引导滤波（Guided Filter）、GFG-FGF、DCT 和 DTCWT 为稳定融合方法。StackMFF V4 需在高级设置中启用**实验性功能**，或在 CLI 中传入 `--experimental`；StackMFF V1/V2/V3 需启用**遗留功能**或传入 `--legacy`。

StackMFF V1–V4 默认使用内置 ONNX Runtime。**设置 → AI 加速组件**可在兼容的 Windows NVIDIA 系统上安装 TensorRT 与 PyTorch CUDA，在 Linux NVIDIA 系统上安装 PyTorch CUDA，在 Apple Silicon 上使用 PyTorch MPS。启用 GPU 加速后，OpenFocus 会依次尝试已安装的原生引擎、可用的 ONNX Runtime 加速器，最后回退到 CPU；诊断报告会记录实际执行引擎。详见 [GPU 支持](../GPU_SUPPORT.md)。

JPEG/RAW 显示预览优先读取可用的内嵌图像；正式处理和原始像素检查会独立读取
源数据，预览图不会替代融合输入。请为所选原图、处理工作区和完整结果保留足够的
内存与临时磁盘空间。

<a id="install"></a>
## ⬇️ 安装

官网提供 Windows x64、macOS Apple Silicon 和 Linux x86-64 桌面稳定版。Linux 版解压后运行 `OpenFocus/OpenFocus`，也可在官网下载新版并手动更新。桌面默认接收稳定版更新，在高级设置或欢迎页可选择接收较新的测试版。[官网下载](https://openfocus.top/#download) · [历史版本](https://github.com/Xinzhe99/OpenFocus/releases)

安装和故障排除请参阅[用户手册](../USER_MANUAL_ZH.md)。

也可以从终端安装：Linux 安装无界面 CLI；macOS 需要 Apple Silicon，DMG 安装到 `/Applications`，终端安装到 `~/Applications`。

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run
curl -fsSL https://openfocus.top/install.sh | sh
```

Windows 可在 PowerShell 中运行安装脚本：

```powershell
irm https://openfocus.top/install.ps1 | iex
```

也可以直接下载 Windows 安装包：

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Agent 集成

桌面版会自动启动受令牌保护的本地 Agent 通道。用 `openfocus ctl` 对运行中的窗口发送类型化命令或通用界面操作。Agent 可以加载图像栈、渲染、导出、打开并填写对话框、应答文件选择器、发送鼠标键盘事件并截图。

- 技能：[`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- 协议与命令参考：[`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- 端到端运行器：`python tools/agent_gui_smoke.py --launch`
- 全菜单动作扫描：`python tools/agent_action_sweep.py --launch`

### 💻 命令行

也可以在 Windows、macOS 与 Linux 上安装 CLI——同一套管线，不需要图形栈：

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

自动背景可同时保留融合原图和缺失数据图：

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

文件夹中的帧在都有 EXIF 对焦步数且能确定近远方向时按近到远排序，否则使用自然文件名顺序；
`--frame-order name` 可强制按文件名排序。显式列出的文件保持传入顺序。
配方会保留原生 RAW 转换模式和批量输出格式；临时的重复帧检查与对齐报告应通过
直接 CLI 命令运行。

详见[命令行手册](../USER_MANUAL_ZH.md#14-命令行界面)。

<a id="community"></a>
## 社区与支持

有问题、建议或反馈？欢迎扫码加入 Discord 社区。我们位于北京（UTC+8），会尽快回复。

- **文档** — [用户手册](../USER_MANUAL_ZH.md)（十二种语言） · [更新日志](../../CHANGELOG.md) · [性能](../../docs/PERFORMANCE.md) · [融合算法](../../docs/FUSION_METHODS.md)
- **官网** — [openfocus.top](https://openfocus.top/)，提供下载、安装脚本与镜像
- **引用** — [CITATION.cff](../../CITATION.cff)；每个版本都归档在 Zenodo（[DOI](https://doi.org/10.5281/zenodo.23050823)）
- **反馈** — 通过 [issue](https://github.com/Xinzhe99/OpenFocus/issues) 报告缺陷、提出想法或算法改进
- **致谢** — 各融合/配准算法遵循其原始研究许可；StackMFF V3 位于 [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

扫码加入 OpenFocus 微信交流群或 Discord 社区，或关注微信公众号。

<table>
  <tr>
    <th align="center">微信交流群</th>
    <th align="center">微信公众号</th>
    <th align="center">Discord</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-group" alt="OpenFocus 微信交流群二维码" width="260"></td>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-official-account" alt="OpenFocus 微信公众号二维码" width="260"></td>
    <td align="center" valign="top"><a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="加入 OpenFocus Discord 社区的二维码" width="260"></a></td>
  </tr>
</table>

**支持项目：** 如果你觉得 OpenFocus 不错，欢迎在国内通过支付宝或在海外通过 [PayPal](https://paypal.me/XinZEN0602) 请我们喝杯咖啡。如果在付款备注中留下用户名，我们会将其永久记录在项目中，表达感谢。

<table>
  <tr>
    <th align="center">支付宝 · 国内</th>
    <th align="center">PayPal · 海外</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/alipay" alt="通过支付宝支持 OpenFocus 的二维码" width="260"></td>
    <td align="center" valign="top"><a href="https://paypal.me/XinZEN0602"><img src="https://account.openfocus.top/v1/qr/paypal" alt="中心带 PayPal 标志的二维码；扫码或点击，通过 PayPal 支持 OpenFocus" width="260"></a><br><a href="https://paypal.me/XinZEN0602">扫码或点击，通过 PayPal 捐赠</a></td>
  </tr>
</table>

<a id="license"></a>
## 许可

OpenFocus 应用以 [Apache 2.0 许可](../../LICENSE)发布，见 [NOTICE](../../NOTICE)。StackMFF 组件适用各自的许可条款。

重训的 StackMFF V1 和 V2 模型、权重及相关封装和推理代码适用 [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives)。重新分发这些组件（含从 OpenFocus 提取的副本）、将其整合进对组织外部提供的软件或项目，或用于商业用途，须事先获得许可方的书面授权。

随附的原版 StackMFF V3 v2.0 快照采用 MIT 许可。完整的组件来源和第三方许可条款见 [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md)。

<a id="developing"></a>
## 开发

从源码运行：

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

安装与 CI 共用的开发依赖，再运行回归测试：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

完整测试在单个进程中耗时较长。CI 将测试按顺序切分为连续的若干段，每个 CPU 核心并行运行一段：

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

可用 `--jobs N` 限制并行进程数。

无显示环境应设置 `QT_QPA_PLATFORM=offscreen`。处理、取消或界面状态的改动还需
实际运行 CLI 或桌面程序，打包后的程序也需单独验证。

算法描述统一放在 `core/algorithms.py`，共享处理逻辑放在 `core` / `utils`，
控制器负责捕获界面状态和组织对话框。新增算法只声明一次参数、资源估算与能力，
各处选择器自动读取同一描述；保持位深、源帧顺序、协作取消和线程/RAM 预算。
接入流程见[贡献指南](../../CONTRIBUTING.md)。

使用 PyInstaller 打包见 [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)。

<a id="star-history"></a>
## ⭐ Star 历史

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
