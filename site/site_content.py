"""Copy and release metadata for the OpenFocus website.

The build script (tools/build_site.py) renders one page per entry in
LOCALES.  Adding a language means adding one dict here and a
locales/<code>.py entry is *not* needed: the site is independent of the
application's UI language packs.

Placeholders are resolved by dotted key, so every ``{{key}}`` in
template.html must exist under the matching locale.
"""

import os


REPO = "https://github.com/Xinzhe99/OpenFocus"
RELEASES = f"{REPO}/releases"
MANUAL = {
    "en": f"{REPO}/blob/main/docs/USER_MANUAL_EN.md",
    "zh": f"{REPO}/blob/main/docs/USER_MANUAL_ZH.md",
}

# Download endpoints resolve the newest complete release even without JavaScript.
ORIGIN = os.environ.get("SITE_ORIGIN", "").strip().rstrip("/") or "https://openfocus.top"
RELEASE = {
    "page": f"{RELEASES}/latest",
    "windows_setup": f"{ORIGIN}/download/latest/windows-setup",
    "windows_zip": f"{ORIGIN}/download/latest/windows-zip",
    "macos_dmg": f"{ORIGIN}/download/latest/macos-dmg",
    "macos_zip": f"{ORIGIN}/download/latest/macos-zip",
    "pypi": "https://pypi.org/project/openfocus/",
}


def _en() -> dict:
    return {
        "code": "en",
        "html_lang": "en",
        "og_locale": "en_US",
        "path": "",
        "switch_label": "English",
        "skip": "Skip to content",
        "title": "OpenFocus — focus stacking, pixel by pixel",
        "desc": (
            "OpenFocus aligns a focus stack and fuses it into one all-in-focus "
            "image, choosing each pixel from its sharpest source frame: ten "
            "fusion algorithms including neural StackMFF V3, 16-bit end to "
            "end, depth maps, retouch and a headless CLI."
        ),
        "nav": {
            "features": "Features",
            "workflow": "Workflow",
            "benchmark": "Benchmark",
            "cli": "CLI",
            "contributors": "Contributors",
            "docs": "Docs",
            "github": "GitHub",
            "account": "Sign in",
            "account_url": "https://account.openfocus.top/account?lang=en",
            "download": "Download",
            "theme": "Theme",
            "language": "Language",
            "menu": "Menu",
        },
        "hero": {
            "title": 'Every pixel,<br>its sharpest frame.',
            "lede": (
                "A focus stack is a pile of near-misses. OpenFocus aligns the "
                "frames, decides which one is sharpest at every pixel, and "
                "blends them into a single image — for macro, microscopy and "
                "industrial inspection."
            ),
            "chips": [
                "10 fusion methods",
                "5 alignment modes",
                "16-bit end to end",
                "12 UI languages",
                "MIT application · StackMFF series model terms vary by release",
            ],
            "cta_windows": "Download for Windows",
            "cta_macos": "Download for macOS",
            "cta_linux": "Linux desktop",
            "cta_github": "View on GitHub",
            "desktop_label": "Stable desktop downloads:",
            "meta": "Windows 10/11 · macOS Apple Silicon · Linux x86-64 desktop & CLI",
            "shot_alt": (
                "The OpenFocus window: a nine-frame stack, a wipe comparison "
                "and a 50 mm scale bar on the fused result."
            ),
        },
        "why": {
            "eyebrow": "Why OpenFocus",
            "title": "Focus stacking, without the guesswork.",
            "sub": (
                "Ten fusion algorithms, a registration step that fits your "
                "rig, and a workspace that shows you the result at every zoom."
            ),
            "features": [
                {
                    "title": "AI fusion and classical methods",
                    "body": (
                        "StackMFF V3 is OpenFocus's current state-of-the-art AI "
                        "fusion model, estimating the best source frame for each "
                        "pixel. V2 and V1 join Guided Filter, DCT, DTCWT, GFG-FGF "
                        "and OpenFocus A/B/C."
                    ),
                },
                {
                    "title": "Alignment that matches the rig",
                    "body": (
                        "No alignment, SIFT homography, ECC, homography refined "
                        "by ECC, or a bounded similarity search for translation, "
                        "rotation and scale."
                    ),
                },
                {
                    "title": "16-bit, end to end",
                    "body": (
                        "Load, fuse and export without dropping to 8-bit. µm/px "
                        "can come from TIFF metadata, and multi-page TIFF Z-stacks "
                        "stay intact."
                    ),
                },
                {
                    "title": "Compare, then commit",
                    "body": (
                        "Render every method once and inspect them at a shared "
                        "crop. Adopt the winner, or copy its parameters back to "
                        "the main window."
                    ),
                },
                {
                    "title": "Retouch from the source",
                    "body": (
                        "Paint detail back from the frame that actually had it: "
                        "shared zoom and pan, soft and restore brushes, "
                        "whole-stroke undo."
                    ),
                },
                {
                    "title": "Headless when you need it",
                    "body": (
                        "The same pipeline as <code>openfocus</code>, with batch "
                        "mode, <code>--dry-run</code>, <code>--resume</code> and "
                        "JSON output for scripting."
                    ),
                },
            ],
        },
        "workflow": {
            "eyebrow": "Workflow",
            "title": "Load. Align. Fuse. Retouch.",
            "sub": (
                "The stack browser and sharpness curve tell you which frame "
                "owns which detail before you render."
            ),
            "bullets": [
                {
                    "b": "Wipe compare",
                    "t": "Drag the divider between a source frame and the result at any zoom.",
                },
                {
                    "b": "Method comparison",
                    "t": "Fuse the full image once per method, then compare the same detail side by side.",
                },
                {
                    "b": "Depth map & 3D",
                    "t": "Seven depth-capable methods, colour maps, manual physical Z calibration and textured OBJ export.",
                },
                {
                    "b": "Scale bars and labels",
                    "t": "Calibrate scale bars from metadata or enter a value, and add labels to results.",
                },
            ],
            "img_alt": "Side-by-side comparison of the fusion methods at the same crop.",
        },
        "detail": {
            "eyebrow": "Retouch",
            "title": "Fix the one percent the blend got wrong.",
            "sub": (
                "The retouch workspace is locked to the frames that produced the "
                "result, so every stroke is traceable. Depth maps come from the "
                "same stack."
            ),
            "bullets": [
                {
                    "b": "Source-locked brush",
                    "t": "Pick the frame, paint, and the result updates in place.",
                },
                {
                    "b": "Restore and undo",
                    "t": "Soft brush, restore brush, whole-stroke undo, and a guard for pixels that will not be exported.",
                },
                {
                    "b": "Depth and surface",
                    "t": "Seven depth-capable methods, research colour maps, and a textured OBJ of the surface.",
                },
            ],
            "img_alt": "The retouch workspace with a source frame beside the fused result.",
        },
        "bench": {
            "eyebrow": "Benchmark",
            "title": "Measured against ground truth.",
            "sub": (
                "A 16-frame synthetic stack with noise σ = 3, rendered through a "
                "known depth map. Higher PSNR/SSIM and a lower ghost ratio are "
                "better."
            ),
            "img_alt": (
                "Benchmark chart: StackMFF V3 leads the fusion methods with "
                "37.13 dB PSNR, 0.9910 SSIM and 0.97% ghosting."
            ),
            "link": "Reproduce with tools/synthetic_benchmark.py",
        },
        "cli": {
            "eyebrow": "Headless",
            "title": "The same pipeline, without the window.",
            "sub": (
                "The separate PyPI package provides a headless CLI, not the desktop app. "
                "Install it on Windows, macOS or Linux; the model, its weights, "
                "HEIC and camera-RAW decoding are all in one wheel."
            ),
            "install": "pip install openfocus",
            "copy": "Copy",
            "copied": "Copied",
            "lines": [
                "openfocus -i ./stack -o fused.png",
                "openfocus -i ./stackA ./stackB -d results -m stackmffv3",
                "openfocus -i ./stack -m dtcwt -a ecc --threads 8",
            ],
            "note": (
                "<code>--dry-run</code>, <code>--resume</code>, "
                "<code>--json</code> and every fusion and registration "
                "parameter are available."
            ),
            "link": "Command reference",
        },
        "download": {
            "eyebrow": "Download",
            "title": "Install OpenFocus",
            "sub": (
                "Windows builds are unsigned and may trigger a SmartScreen warning. "
                "Verify your download using the SHA-256 hash in the release manifest. "
                "The first start can take 30–60 seconds. On macOS, run xattr -cr, "
                "or allow the app in System Settings → Privacy & Security → "
                "Open Anyway."
            ),
            "cards": [
                {
                    "os": "Windows 10/11 · x64",
                    "kind": "Installer",
                    "kind_id": "windows-setup",
                    "url": RELEASE["windows_setup"],
                    "primary": True,
                },
                {
                    "os": "Windows 10/11 · x64",
                    "kind": "Portable ZIP",
                    "kind_id": "windows-zip",
                    "url": RELEASE["windows_zip"],
                },
                {
                    "os": "macOS Apple Silicon",
                    "kind": "Disk image",
                    "kind_id": "macos-dmg",
                    "url": RELEASE["macos_dmg"],
                    "primary": True,
                },
                {
                    "os": "macOS Apple Silicon",
                    "kind": "Portable ZIP",
                    "kind_id": "macos-zip",
                    "url": RELEASE["macos_zip"],
                },
                {
                    "os": "Windows / macOS / Linux",
                    "kind": "Headless CLI · pip install openfocus",
                    "size": "PyPI",
                    "url": RELEASE["pypi"],
                },
            ],
            "action": "Download",
            "linux_title": "Linux x86-64 desktop",
            "linux_intro": "Requires glibc 2.35 or newer and a graphical X11 or Wayland session. The PyPI package provides a separate headless CLI.",
            "linux_unknown": "Desktop download availability could not be checked. Check your connection, enable JavaScript and reload.",
            "linux_unavailable": "The current stable release has no Linux desktop archive.",
            "linux_available": "A Linux desktop archive is available for the current stable release.",
            "linux_action": "Download Linux x86-64 desktop",
            "linux_extract": "After downloading, open a terminal in the download directory and run these commands to extract and launch the app.",
            "linux_menu": "To add an application-menu entry for your user, run the optional installer from the extracted directory.",
            "script_label": "Terminal install · macOS desktop / Linux headless CLI from PyPI (not the Linux desktop app)",
            "ps_label": "PowerShell · Windows",
            "copy": "Copy",
            "copied": "Copied",
            "all": "Stable release notes and checksums",
            "channel_notice": "This site serves stable desktop releases. You can opt in to beta updates in the desktop app. The PyPI CLI has its own releases.",
            "note": "Stable desktop downloads",
        },
        "community": {
            "title": "Community",
            "group_title": "WeChat group",
            "group_intro": "Scan in WeChat to join the discussion.",
            "qr_alt": "QR code for the OpenFocus WeChat group",
            "official_title": "WeChat Official Account",
            "official_intro": "Scan in WeChat to follow OpenFocus updates.",
            "official_qr_alt": "QR code for the OpenFocus WeChat Official Account",
            "discord_intro": "Scan to join the discussion and share your work.",
            "discord_qr_alt": "QR code to join the OpenFocus Discord community",
            "discord_qr_unavailable": "The Discord QR code is temporarily unavailable.",
        },
        "privacy": {
            "title": "Privacy",
            "accounts": "Desktop use requires an account. Sign in online once on each device; a saved local session permits offline use until sign-out or removal. The account service stores your email address, display name, linked sign-in provider identifiers, sessions and device labels, consent choices and the service records needed to operate your account. These records are separate from desktop usage statistics and are not covered by the 90-day statistics retention period.",
            "reports": "Optional diagnostic reports can include software and device details, image counts and dimensions, processing settings, interface actions and sanitized error information. They exclude image pixels, image and project files, file names, paths and account credentials. You can review manual reports before sending them; after desktop sign-in, automatic error reporting is enabled by default unless you previously disabled it. You can change it in Advanced Settings. Reports may be sent anonymously or linked to your account.",
            "controls": "You can revoke sessions or delete your account from the account page. Deletion removes your contact profile, linked sign-in identities and sessions; some account, consent and administrative records may remain. Product email is optional: choose whether to opt in during account setup, and use the unsubscribe link in those emails to opt out. Sign-in links and service notices are separate.",
            "manage": "Manage your account",
            "cookies": "The website remembers your language in a cookie and your theme in local storage. The account area also uses cookies for sign-in sessions, request protection, pending sign-in and language preferences.",
            "providers": "Cloudflare hosts the website and account service. If you choose a third-party sign-in provider, that provider processes your sign-in. Resend delivers account and notification emails. These services may process request or delivery information separately. For personal-data requests, contact support@openfocus.top.",
            "downloads": "When website statistics are enabled, the website keeps daily totals of homepage views and groups desktop download starts by package platform. Optional detailed download statistics also group starts by version, asset type, route and source. Retries, scanners and incomplete downloads can count as starts.",
            "usage": "Desktop usage reporting is enabled by default when no preference exists; a previous explicit opt-out is preserved. Usage reports send only a random installation ID, application version and operating system to estimate active installations. They do not include images, paths, hardware details or logs. Turn reporting off in Settings → Advanced Settings → Share usage statistics, then choose OK, to stop future reports and delete the local ID. Cancel discards changes. A request already in flight may still complete.",
            "retention": "Usage records are kept for up to 90 UTC calendar days; operational failures can delay deletion. Homepage and download totals remain until an operator deletes them. The statistics database does not store IP addresses, user agents or hardware identifiers. Cloudflare may keep separate request logs, including network information.",
        },
        "contributors_page": {
            "title": "Contributors — OpenFocus",
            "desc": (
                "Community contributors who reported bugs, shared edge cases, and "
                "inspired OpenFocus releases, linked version by version."
            ),
            "eyebrow": "Community",
            "heading": "Contributors",
            "lede": (
                "OpenFocus is shaped by the people who tell us what broke, share tricky "
                "focus stacks, and ask for what is missing. Every change below traces back "
                "to the version where it landed."
            ),
            "stats_fmt": "{people} community contributors · {changes} inspired changes · excluding maintainer issues",
            "cta_report": "Report an issue or suggest a feature",
            "col_who": "Who",
            "col_changes": "Inspired changes, newest first",
            "next_version": "Next (main)",
            "more_fmt": "{n} more",
            "how_title": "How this list is built",
            "how_body": (
                "Automatically synchronized from closed public GitHub issues opened by "
                "community members (excluding maintainer-filed and bot issues). Each item "
                "links to the OpenFocus release where the fix or feature shipped, and "
                "Next (main) entries promote to the release tag automatically when shipped."
            ),
            "optout_title": "Want to be removed or credited differently?",
            "optout_body": (
                "If you would prefer not to be listed or want a different attribution, "
                "comment on the linked GitHub issue or email support@openfocus.top and we "
                "will update it promptly."
            ),
        },
        "footer": {
            "tagline": "Every pixel, its sharpest frame.",
            "links": [
                ("GitHub", REPO),
                ("Docs", MANUAL["en"]),
                ("Contributors", "/contributors/"),
                ("Changelog", f"{REPO}/blob/main/CHANGELOG.md"),
                ("Community", "#community"),
                ("Privacy", "#privacy"),
                ("Terms of Service", "https://account.openfocus.top/terms?lang=en"),
                ("Cite", "https://doi.org/10.5281/zenodo.23050823"),
            ],
            "license": (
                "© 2026 OpenFocus Contributors · The OpenFocus application is MIT-licensed. "
                "StackMFF series models follow the terms of their specific releases. The bundled "
                "StackMFF V3 v2.0 snapshot remains MIT-licensed. The retrained V1/V2 wrappers "
                "and weights are under StackMFF V3 License 1.0. Redistribution, incorporation into "
                "projects made available outside your organisation, and commercial use require "
                "prior written permission."
            ),
            "license_details": "Third-party notices and full license terms",
        },
        "notfound": {
            "title": "That page is out of focus.",
            "body": "The link may have moved. The home page is a good place to refocus.",
            "home": "Back to OpenFocus",
        },
    }


def _zh() -> dict:
    return {
        "code": "zh",
        "html_lang": "zh-CN",
        "og_locale": "zh_CN",
        "path": "zh/",
        "switch_label": "简体中文",
        "skip": "跳到主要内容",
        "title": "OpenFocus — 像素级焦点堆栈融合",
        "desc": (
            "OpenFocus 先对齐焦点堆栈，再将多张不同焦点的照片融合为一张"
            "全清晰图像：支持十种融合算法（包括 AI 模型 StackMFF V3）、"
            "16 位处理、深度图、源帧修饰和命令行批处理。"
        ),
        "nav": {
            "features": "功能",
            "workflow": "工作流",
            "benchmark": "基准",
            "cli": "命令行",
            "contributors": "贡献墙",
            "docs": "文档",
            "github": "GitHub",
            "account": "登录",
            "account_url": "https://account.openfocus.top/account?lang=zh",
            "download": "下载",
            "theme": "主题",
            "language": "语言",
            "menu": "菜单",
        },
        "hero": {
            "title": "每一像素，<br>皆取自最清晰的一帧。",
            "lede": (
                "焦点堆栈，是一叠“此处清晰、彼处模糊”的照片。OpenFocus 先对齐"
                "每一帧，再逐像素判断何处最清晰，最终融成一张全清晰图像——微距、"
                "显微与工业检测皆可适用。"
            ),
            "chips": [
                "十种融合算法",
                "五种配准模式",
                "全程 16-bit",
                "十二种界面语言",
                "MIT 应用 · StackMFF 系列模型按各发行版本的条款授权",
            ],
            "cta_windows": "下载 Windows 版",
            "cta_macos": "下载 macOS 版",
            "cta_linux": "Linux 桌面版",
            "cta_github": "查看源码",
            "desktop_label": "稳定版桌面下载：",
            "meta": "Windows 10/11 · macOS Apple Silicon · Linux x86-64 桌面版与命令行",
            "shot_alt": "OpenFocus 主窗口：九帧源图、拖拽对比，以及融合结果上的 50 mm 比例尺。",
        },
        "why": {
            "eyebrow": "为何选择 OpenFocus",
            "title": "焦点堆叠，不必靠猜。",
            "sub": "十种融合算法、贴合不同拍摄方式的配准，以及可在任意缩放下逐像素检视的工作区。",
            "features": [
                {
                    "title": "AI 融合与经典算法",
                    "body": (
                        "StackMFF V3 是 OpenFocus 目前最先进的 AI 融合模型，"
                        "逐像素判断最合适的源帧；也可选择 V2、V1、引导滤波、"
                        "DCT、DTCWT、GFG-FGF 和 OpenFocus A/B/C。"
                    ),
                },
                {
                    "title": "配准，随拍摄方式而定",
                    "body": (
                        "不对齐、SIFT 单应性、ECC、单应性→ECC 精修，或用于平移、旋转"
                        "和缩放的受限相似变换搜索——总有一种适合你的拍摄方式。"
                    ),
                },
                {
                    "title": "全程 16-bit",
                    "body": (
                        "从载入、融合到导出，全程不降至 8-bit；可从 TIFF 元数据 "
                        "读取 µm/px，多页 TIFF Z 堆栈保持原样。"
                    ),
                },
                {
                    "title": "先比较，再定稿",
                    "body": (
                        "一次渲染全部算法，于同一裁切处并排审视；择其优者定稿，"
                        "或将其参数回填至主窗口。"
                    ),
                },
                {
                    "title": "从源帧修饰结果",
                    "body": (
                        "从清晰的源帧取回细节：同步缩放和平移，"
                        "使用柔边画笔或恢复画笔，并可逐笔撤销。"
                    ),
                },
                {
                    "title": "需要时，可完全无界面运行",
                    "body": (
                        "与 <code>openfocus</code> 同一套流程，支持批处理、"
                        "<code>--dry-run</code>、<code>--resume</code> 与 JSON "
                        "输出，便于脚本化。"
                    ),
                },
            ],
        },
        "workflow": {
            "eyebrow": "工作流程",
            "title": "载入、对齐、融合、修饰。",
            "sub": "借助源图列表和清晰度曲线，在渲染前了解各帧的清晰程度。",
            "bullets": [
                {
                    "b": "拖拽对比",
                    "t": "在任意缩放下拖动分隔线，比较源帧与融合结果。",
                },
                {
                    "b": "算法对比",
                    "t": "每种算法默认融合整图，再并排查看相同的局部细节。",
                },
                {
                    "b": "深度图与 3D",
                    "t": "七种方法可估计焦点位置，支持科研级配色、手动标定物理 Z 及纹理 OBJ 导出。",
                },
                {
                    "b": "比例尺与标注",
                    "t": "从元数据标定比例尺或手动输入尺寸，并为结果添加标注。",
                },
            ],
            "img_alt": "同一裁切处并排比较各融合算法的结果。",
        },
        "detail": {
            "eyebrow": "修饰",
            "title": "融合后的细节，由你完善。",
            "sub": "修饰工作区只使用实际参与融合的源帧，每一笔都可追溯，方便找回细节、修复光晕；深度图也同样来自这组源帧。",
            "bullets": [
                {
                    "b": "源帧画笔",
                    "t": "选择一张源帧，在结果上涂抹即可取回对应细节。",
                },
                {
                    "b": "恢复与撤销",
                    "t": "支持柔边画笔、恢复画笔和逐笔撤销；源帧没有有效像素的边缘会自动跳过。",
                },
                {
                    "b": "深度与表面",
                    "t": "七种方法可估计焦点位置，支持科研级配色和带纹理的表面 OBJ。",
                },
            ],
            "img_alt": "修饰工作区：源帧与融合结果并排显示。",
        },
        "bench": {
            "eyebrow": "基准测试",
            "title": "用已知真值评估效果。",
            "sub": "基准使用经已知深度图渲染的 16 帧合成图像，噪声 σ = 3；PSNR、SSIM 越高，重影比例越低，效果越好。",
            "img_alt": "基准图：StackMFF V3 以 37.13 dB PSNR、0.9910 SSIM 和 0.97% 的重影比例领先各融合算法。",
            "link": "以 tools/synthetic_benchmark.py 复现",
        },
        "cli": {
            "eyebrow": "命令行",
            "title": "同一套流程，无需窗口。",
            "sub": "独立的 PyPI 安装包提供无界面命令行，不是桌面应用。Windows、macOS、Linux 皆可安装；模型、权重、HEIC 与相机 RAW 解码，皆在同一安装包内。",
            "install": "pip install openfocus",
            "copy": "复制",
            "copied": "已复制",
            "lines": [
                "openfocus -i ./stack -o fused.png",
                "openfocus -i ./stackA ./stackB -d results -m stackmffv3",
                "openfocus -i ./stack -m dtcwt -a ecc --threads 8",
            ],
            "note": (
                "支持 <code>--dry-run</code>、<code>--resume</code>、"
                "<code>--json</code>，以及全部融合与配准参数。"
            ),
            "link": "命令参考",
        },
        "download": {
            "eyebrow": "下载",
            "title": "安装 OpenFocus",
            "sub": "Windows 版本未签名，首次启动时可能出现 SmartScreen 提示。可用发布清单中的 SHA-256 校验下载文件。首次启动可能需要 30–60 秒。macOS 请执行 xattr -cr，或在“系统设置 → 隐私与安全性”中点“仍要打开”。",
            "cards": [
                {
                    "os": "Windows 10/11 · x64",
                    "kind": "安装程序",
                    "kind_id": "windows-setup",
                    "url": RELEASE["windows_setup"],
                    "primary": True,
                },
                {
                    "os": "Windows 10/11 · x64",
                    "kind": "便携 ZIP",
                    "kind_id": "windows-zip",
                    "url": RELEASE["windows_zip"],
                },
                {
                    "os": "macOS Apple Silicon",
                    "kind": "磁盘映像",
                    "kind_id": "macos-dmg",
                    "url": RELEASE["macos_dmg"],
                    "primary": True,
                },
                {
                    "os": "macOS Apple Silicon",
                    "kind": "便携 ZIP",
                    "kind_id": "macos-zip",
                    "url": RELEASE["macos_zip"],
                },
                {
                    "os": "Windows / macOS / Linux",
                    "kind": "无界面命令行 · pip install openfocus",
                    "size": "PyPI",
                    "url": RELEASE["pypi"],
                },
            ],
            "action": "下载",
            "linux_title": "Linux x86-64 桌面版",
            "linux_intro": "需要 glibc 2.35 或更高版本以及 X11 或 Wayland 图形会话。PyPI 软件包单独提供无界面命令行工具。",
            "linux_unknown": "无法确认桌面版下载是否可用。请检查网络、启用 JavaScript 并刷新页面。",
            "linux_unavailable": "当前稳定版暂无 Linux 桌面压缩包。",
            "linux_available": "当前稳定版已提供 Linux 桌面压缩包。",
            "linux_action": "下载 Linux x86-64 桌面版",
            "linux_extract": "下载后，在下载目录打开终端，运行以下命令解压并启动应用。",
            "linux_menu": "如需为当前用户添加应用菜单项，可在解压目录运行可选的安装脚本。",
            "script_label": "终端安装 · macOS 桌面版 / Linux PyPI 无界面命令行（不是 Linux 桌面版）",
            "ps_label": "PowerShell · Windows",
            "copy": "复制",
            "copied": "已复制",
            "all": "稳定版发行说明与校验值",
            "channel_notice": "本站提供桌面稳定版。桌面用户可在应用内选择接收测试版更新。PyPI 命令行版独立发布。",
            "note": "桌面稳定版下载",
        },
        "community": {
            "title": "用户社区",
            "group_title": "微信群",
            "group_intro": "微信扫码，加入 OpenFocus 交流群。",
            "qr_alt": "OpenFocus 微信交流群二维码",
            "official_title": "微信公众号",
            "official_intro": "微信扫码，关注 OpenFocus 更新。",
            "official_qr_alt": "OpenFocus 微信公众号二维码",
            "discord_intro": "扫码加入 Discord，交流使用问题、分享作品。",
            "discord_qr_alt": "加入 OpenFocus Discord 社区的二维码",
            "discord_qr_unavailable": "Discord 二维码暂不可用。",
        },
        "privacy": {
            "title": "隐私",
            "accounts": "桌面应用需要账号。请在每台设备上先联网登录一次；保存的本地会话可供离线使用，直到退出登录或移除会话。账号服务为提供账号功能，会保存你的邮箱、显示名称、关联登录平台的用户标识、会话与设备标签、同意选择，以及运营账号所需的服务记录。这些记录与桌面使用统计分开保存，不适用统计数据的 90 天保留期限。", 
            "reports": "可选错误报告可能包含软件和设备信息、图像数量与尺寸、处理设置、界面操作及脱敏后的错误信息，不包含图像像素、图像或项目文件、文件名、路径或账号凭据。手动发送前可查看报告；登录桌面应用后，默认启用自动错误报告，此前明确关闭的设置会保留。你可以在高级设置中更改此选项。报告可以匿名发送，也可以关联账号。",
            "controls": "你可以在账号页面撤销会话或删除账号。删除会清除联系资料、关联登录身份和会话；部分账号、同意和管理记录可能保留。产品邮件为可选项：可在账号设置流程中自主选择接收，并通过邮件中的退订链接取消订阅。登录链接和服务通知另行发送。",
            "manage": "管理你的账号",
            "cookies": "网站使用 Cookie 记住语言偏好，使用本地存储记住主题。账号区还使用 Cookie 维持登录会话、提供请求保护、跟踪待完成的登录和记住语言偏好。",
            "providers": "Cloudflare 托管网站及账号服务。若选择第三方登录平台，该平台会处理你的登录。Resend 负责发送账号及通知邮件。这些服务可能另行处理请求或投递信息。如需提出个人信息相关请求，请联系 support@openfocus.top。",
            "downloads": "启用官网统计后，网站按自然日统计中英文首页的浏览次数，并按安装包平台汇总桌面软件下载发起次数。可选的详细下载统计还会按版本、文件类型、下载路径和来源汇总。重试、扫描和未完成的下载也可能计入。",
            "usage": "未保存偏好时，桌面使用统计默认开启；此前明确关闭的偏好会保留。使用统计报告仅发送随机安装标识、应用版本和操作系统，用于估计活跃安装量，不包含图像、路径、硬件信息或日志。可在“设置 → 高级设置 → 分享使用统计”关闭并确定，停止后续报告并删除本地标识；取消则放弃修改。已经发出的请求仍可能完成。",
            "retention": "使用记录最多保留 90 个 UTC 日历日；系统故障可能延迟删除。首页和下载汇总保留到管理员删除为止。统计数据库不保存 IP 地址、用户代理或硬件标识。Cloudflare 可能另行保存包含网络信息的请求日志。"
        },
        "contributors_page": {
            "title": "贡献墙 — OpenFocus",
            "desc": "感谢通过 GitHub Issue 反馈缺陷、提供疑难堆栈与提出新功能建议的社区贡献者，每一项灵感与改进都与对应版本一一关联。",
            "eyebrow": "社区共建",
            "heading": "贡献墙",
            "lede": "OpenFocus 由每一位认真反馈问题、分享棘手堆栈并提出改进想法的用户共同塑造。下面列出了社区伙伴通过 Issue 推动并已在版本中落地的每一项改动。",
            "stats_fmt": "{people} 位社区贡献者 · {changes} 项关联改动 · 仅收录社区反馈，不含维护者自提",
            "cta_report": "去 GitHub 提 Issue 或建议",
            "col_who": "谁",
            "col_changes": "带来的改动，新的在前",
            "next_version": "下个版本 (main)",
            "more_fmt": "还有 {n} 项",
            "how_title": "名单怎么来的",
            "how_body": "每当有社区成员提交的公开 GitHub Issue 关闭、或新版本正式发布时，自动化工作流都会同步更新名单（已排除维护者自提与机器人账号），并与改动落地的 OpenFocus 版本一一对应；主分支中尚未打标的修复先标为“下个版本 (main)”，发版后会自动关联到对应版本号。",
            "optout_title": "不想被列出，或想修改署名？",
            "optout_body": "如果你不希望出现在本页，或想调整显示名称与链接，欢迎直接在对应 Issue 下留言或发送邮件至 support@openfocus.top，我们会第一时间处理。",
        },
        "footer": {
            "tagline": "每一像素，皆取自最清晰的一帧。",
            "links": [
                ("GitHub", REPO),
                ("文档", MANUAL["zh"]),
                ("贡献墙", "/zh/contributors/"),
                ("更新日志", f"{REPO}/blob/main/CHANGELOG.md"),
                ("用户社区", "#community"),
                ("隐私", "#privacy"),
                ("服务条款", "https://account.openfocus.top/terms?lang=zh"),
                ("引用", "https://doi.org/10.5281/zenodo.23050823"),
            ],
            "license": (
                "© 2026 OpenFocus Contributors · OpenFocus 应用采用 MIT 许可证。"
                "StackMFF 系列模型适用各发行版本的许可条款。随附的 StackMFF V3 v2.0 快照仍采用 MIT 许可证。"
                "重新训练的 V1/V2 封装代码与权重适用 StackMFF V3 License 1.0。"
                "再分发、并入向组织外部提供的项目或用于商业用途，均须事先取得许可方的书面许可。"
            ),
            "license_details": "第三方声明与完整许可条款",
        },
        "notfound": {
            "title": "这个页面失焦了。",
            "body": "页面可能已移动，请返回首页。",
            "home": "返回 OpenFocus 首页",
        },
    }


LOCALES = {"en": _en(), "zh": _zh()}

