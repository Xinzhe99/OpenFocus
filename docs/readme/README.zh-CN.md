<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>专业级景深堆栈工作站的新纪元。</strong></p>

<p align="center">
  十一种融合算法、五种配准选项、交互式实时预览、3D 深度曲面与源帧修饰工作区——为微距、显微与工业图像栈打造。端到端 16 位处理、无界面 CLI，界面支持十二种语言。
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3fb950" alt="许可：Apache 2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%26%20Intel-000000?logo=apple&logoColor=white" alt="macOS (Apple Silicon / Intel)">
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
  <img src="../../assets/ui.png" alt="OpenFocus 主界面：29 帧 2K 示例图像栈与滑动对比" width="880"><br>
  <sub>示例图像栈摄影 © 悦悦GAKU · 可在桌面端通过 <b>文件 → 载入示例图像栈</b> 获取。</sub>
</p>

## 📢 最新动态

> [!NOTE]
> **OpenFocus 2.1.4** 带来 GPU 加速的 OpenFocus A/B/C 融合、交互式实时预览、3D 曲面与交互式 HTML5 深度导出、逐帧融合排除蒙版、堆栈视频导出、OME-TIFF 与标定显微扫描拼接、显示器 ICC 色彩管理、darktable CLI 联动以及按需下载的 2K 示例图像栈。[官网下载](https://openfocus.top/#download) · [更新日志](../../CHANGELOG.md)

📸 如果使用 OpenFocus 生成的图片对外发布，欢迎注明：

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

并非强制要求，但非常感谢。

<a id="features"></a>
## 核心功能

<table>
<tr>
<td width="46%" valign="middle">

### 高速融合与实时预览

在正式全尺寸渲染前，实时拖动并调节 OpenFocus A/B/C 的半径、平滑度与羽化参数，支持分割对比即时查看效果。

[融合算法 →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="实时预览窗口动态调节 OpenFocus B 参数" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 滑动 (Wipe) 对比与 1:1 检视

沿清晰度曲线浏览源帧，自由拖动分隔线在任意源帧与融合结果之间实时对比，并支持真 1:1 原始像素检视。

[用户手册 →](../USER_MANUAL_ZH.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="源帧与融合结果的 A/B 滑动对比及 1:1 像素检视" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 算法对比

一次运行多种经典与 AI 融合算法，在同一局部裁切处并排审视结果；择优直接采用，或将最佳参数一键回填到主窗口。

[基准脚本 →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="同一裁切处多种融合算法并排对比" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 深度图、3D 曲面与物理测量

支持八种具备深度输出能力的算法，提供物理 Z 标定、折线剖面与台阶高度测量（CSV），以及 32 位浮点 TIFF、带纹理 OBJ、立体图、旋转视频和交互式 3D HTML 导出。

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="彩色深度图与交互式 3D 曲面查看器" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 源帧修饰与自动背景

从实际参与融合的源帧直接取回细节，支持双画布同步平移缩放、逐笔撤销、清晰度/深度叠加、自动背景清理，以及可恢复修饰工程。

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="源帧与融合结果并排的修饰工作区" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 排除蒙版与图像栈筛选

支持拖动范围勾选、指定曝光参考帧，并在源画布上逐帧绘制排除蒙版，在融合前精准剔除杂物或不需要的区域。

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="逐帧融合排除蒙版画笔与图像栈筛选" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 批处理、渲染队列与监控文件夹

同时批量处理多个图像栈文件夹与视频文件，支持大栈分组融合、持久化渲染队列调度，以及监控文件夹到达检查。

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="同时处理文件夹与视频输入的批处理对话框" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 堆栈视频导出、比例尺与水印标注

带实时预览的出版级比例尺、样式化图注与水印，以及支持 MP4/HEVC/ProRes/GIF 与多页 TIFF 的源栈/已配准栈视频导出。

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="比例尺、水印与堆栈视频导出对话框" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 可由 Agent 驱动的桌面端

通过受令牌保护的本地控制通道（`openfocus ctl`）自动化驱动实时桌面应用：载入堆栈、切换算法、执行渲染、打开对话框与截图。

[协议 →](../../docs/AGENT_CONTROL_SPEC.md) · [技能 →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agent 通过 openfocus ctl 驱动实时 GUI" width="100%" /></picture></a>

</td>
</tr>
</table>

**更多特性：**

- **显微与拼接** — 16 位 OME-TIFF Z 栈、标定显微扫描拼接（TIFF/BigTIFF）与自动持久传感器坏点修复。如需使用图像拼接，请在高级设置中启用实验性功能。
- **RAW 与色彩管理** — 相机 RAW/HEIC 解码、原生 AHD 去马赛克、显示器 ICC 预览色彩管理与混合配置 16 位广色域融合。
- **无界面 CLI 与 darktable** — 可复用配方、EXIF 对焦步数排序、视频输入、darktable 导出回传、`--dry-run`、`--resume` 与 JSON 输出。
- **工程与恢复** — 保存逐帧排除蒙版、可恢复修饰工程、撤销/重做、崩溃恢复与 12 种界面语言。

**算法与运行时：**

- **融合与配准** — 7 种稳定经典方法（OpenFocus A/B/C、引导滤波、GFG-FGF、DCT、DTCWT）、实验性神经网络 **StackMFF V4**（`--experimental`）、遗留模型 **StackMFF V1–V3**（`--legacy`）与 5 种配准模式。详见 [融合方法](../../docs/FUSION_METHODS.md)。
- **硬件加速** — 经典算法支持 OpenCL GPU 与原生 CPU 内核加速；StackMFF 模型使用内置 ONNX Runtime，并可安装 TensorRT、PyTorch CUDA 或 PyTorch MPS 加速包，资源不足时自动回退 CPU。详见 [GPU 支持](../../docs/GPU_SUPPORT.md)。
- **大栈管线** — 正式渲染与 1:1 检视始终独立解码源像素（绝不使用缩略预览图替代融合输入），结合自适应分块与磁盘暂存控制大栈内存占用。

<a id="install"></a>
## ⬇️ 安装

在 [OpenFocus 官网](https://openfocus.top/#download) 或 [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases) 下载 Windows x64、macOS (Apple Silicon / Intel) 与 Linux x86-64 桌面版。桌面端默认接收稳定版更新，可在高级设置中开启测试版。

在 macOS（Apple Silicon / Intel）或 Linux（无界面 CLI）上通过终端安装：

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Windows 可在 PowerShell 中运行安装脚本：

```powershell
irm https://openfocus.top/install.ps1 | iex
```

仅下载 Windows 安装程序：

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

安装与首次启动排查请见[用户手册](../USER_MANUAL_ZH.md#16-故障排除)。

### 🤖 Agent 集成

桌面版会自动启动受令牌保护的本地控制通道。使用 `openfocus ctl`（如通过无界面 PyPI 包调用需安装 `PyQt6`）即可驱动运行中的桌面窗口，或运行内置自动化脚本：

- 技能文档：[`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- 协议与命令参考：[`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- 端到端验证：`python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 命令行用法

在 Windows、macOS 或 Linux 上安装无界面 CLI：

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

执行无人值守自动背景替换并保留原始融合图与缺失数据图：

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

文件夹输入在具备 EXIF 对焦步数时按近到远排序，否则按自然文件名顺序（可用 `--frame-order name` 强制）。详见[命令行手册](../USER_MANUAL_ZH.md#14-命令行界面)。

<a id="community"></a>
## 社区与支持

有问题、建议或疑难图像栈？欢迎加入 Discord 或微信社群交流（位于北京 UTC+8，看到后尽快回复）。

- **文档** — [用户手册](../USER_MANUAL_ZH.md)（12 种语言） · [更新日志](../../CHANGELOG.md) · [性能](../../docs/PERFORMANCE.md) · [融合算法](../../docs/FUSION_METHODS.md) · [隐私政策](../../docs/PRIVACY.md)
- **引用** — [CITATION.cff](../../CITATION.cff)；每个版本均归档至 Zenodo（[DOI](https://doi.org/10.5281/zenodo.23050823)）
- **反馈** — 前往 [Issues](https://github.com/Xinzhe99/OpenFocus/issues) 提交缺陷、示例堆栈或功能建议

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

**支持项目：** 如果 OpenFocus 为你的创作或科研省下了时间，欢迎通过支付宝或海外 [PayPal](https://paypal.me/XinZEN0602) 请我们喝杯咖啡。在备注中写下你的用户名，我们会在项目中永久鸣谢。

<table>
  <tr>
    <th align="center">支付宝 · 国内</th>
    <th align="center">PayPal · 海外</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/alipay" alt="通过支付宝支持 OpenFocus 的二维码" width="260"></td>
    <td align="center" valign="top"><a href="https://paypal.me/XinZEN0602"><img src="https://account.openfocus.top/v1/qr/paypal" alt="中心带 PayPal 标志的二维码；扫码或点击通过 PayPal 支持 OpenFocus" width="260"></a><br><a href="https://paypal.me/XinZEN0602">扫码或点击，通过 PayPal 捐赠</a></td>
  </tr>
</table>

<a id="license"></a>
## 许可协议

OpenFocus 应用程序（桌面端与 CLI）、**OpenFocus A / B / C** 融合算法以及内置 **StackMFF** 系列（V1–V4）模型与推理封装均基于 [Apache License, Version 2.0](../../LICENSE) 发布，详见 [NOTICE](../../NOTICE)。

其余内置融合与配准算法（如引导滤波、GFG-FGF、DCT、DTCWT 及基于 OpenCV 的配准方法）和第三方依赖库均遵循其各自的原始协议，详见 [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md)。

<a id="developing"></a>
## 开发

从源码运行：

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

安装开发依赖并运行测试：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

或运行 CI 使用的并行测试脚本：

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

无显示环境需设置 `QT_QPA_PLATFORM=offscreen`。算法描述统一定义在 `core/algorithms.py`，共享处理逻辑在 `core` / `utils`，界面协调逻辑在 `controllers`。

- PyInstaller 打包：[docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- 新增融合/配准算法：[CONTRIBUTING.md](../../CONTRIBUTING.md) · [扩展规范](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Star 历史

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
