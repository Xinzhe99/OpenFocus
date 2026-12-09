<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>プロ向けの深度合成ワークステーションの新時代。</strong></p>

<p align="center">
  11種類の融合アルゴリズム、5つの位置合わせモード、リアルタイムのライブプレビュー、3D深度サーフェス、ソース固定レタッチを備えた、マクロ・顕微鏡・産業用スタック向けアプリ。全工程16ビット、ヘッドレスCLI、12言語UI対応。
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-3fb950" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%26%20Intel-000000?logo=apple&logoColor=white" alt="macOS (Apple Silicon / Intel)">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">ダウンロード</a> ·
  <a href="../USER_MANUAL_JA.md">ドキュメント</a> ·
  <a href="../../CHANGELOG.md">変更履歴</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <strong>日本語</strong> ·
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
  <img src="../../assets/ui.png" alt="29枚の2Kデモスタックとワイプ比較を表示する OpenFocus メイン画面" width="880"><br>
  <sub>デモスタック撮影 © 悦悦GAKU · アプリ内の <b>File → Load Demo Stack</b> から利用できます。</sub>
</p>

## 📢 お知らせ

> [!NOTE]
> **OpenFocus 2.1.4** では、OpenCL/ネイティブ高速化 OpenFocus A/B/C、ライブプレビュー、3DサーフェスおよびインタラクティブHTML5深度書き出し、フレーム別除外マスク、スタック動画書き出し、OME-TIFF・顕微鏡スキャン結合、モニターICCカラー管理、darktable CLI 連携、オンデマンド2Kデモスタックに対応しました。[ダウンロード](https://openfocus.top/#download) · [変更履歴](../../CHANGELOG.md)

📸 OpenFocus で作成した画像を公開される際は、差し支えなければ以下の表記をご検討ください（任意）：

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## 主な機能

<table>
<tr>
<td width="46%" valign="middle">

### 高速融合 & ライブプレビュー

本レンダリング前に、OpenFocus A/B/C の半径・平滑化・フェザーを分割比較付きでリアルタイム調整できます。

[融合手法 →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="OpenFocus B パラメータをリアルタイム調整するライブプレビュー" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### ワイプ比較 & 1:1 検視

鮮鋭度カーブに沿ってフレームを移動し、境界線をドラッグして元フレームと結果を比較、真の1:1等倍ピクセルで確認できます。

[マニュアル →](../USER_MANUAL_JA.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="ドラッグ可能なA/Bワイプ比較と1:1ピクセル検視" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 手法比較

クラシック手法とAI手法を一括で実行し、同じ切り出し範囲で並べて比較。最良の結果やパラメーターをメイン画面へ反映できます。

[ベンチマーク →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="同じ切り出し範囲での融合手法の並列比較" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 深度マップ・3Dサーフェス & 計測

8手法で深度を推定し、物理Z校正、ラインプロファイルと段差計測（CSV）、32bit float TIFF・テクスチャ付きOBJ・ステレオ・ターンテーブル・3D HTMLを書き出します。

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="カラー深度マップと3Dサーフェスビューアー" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### ソース固定レタッチ & 自動背景

元フレームから連動ズーム/パンで細部を描き戻し、ストローク単位の取り消し、鮮鋭度/深度オーバーレイ、自動背景クリーニング、再開可能なプロジェクトに対応します。

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="デュアルキャンバスとフィルムストリップを備えたレタッチ画面" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 除外マスク & スタック選別

範囲選択や露出基準フレームの指定に加え、ソース画面に直接フレーム別の除外マスクを描画して不要領域を融合から除外できます。

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="フレーム別除外マスクブラシとスタック選別" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 一括処理・レンダーキュー & 監視フォルダー

複数の画像フォルダと動画ファイルをまとめて処理し、大規模スタックのグループ融合、永続レンダーキュー、監視フォルダー確認に対応します。

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="スタックフォルダと動画入力を扱う一括処理ダイアログ" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### スタック動画・スケールバー & オーバーレイ

ライブプレビュー付きで校正済みスケールバーやラベル・透かしを追加し、入力/位置合わせ済みスタックをMP4/HEVC/ProRes/GIFやマルチページTIFFに書き出せます。

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="スケールバー・透かし・スタック動画書き出しダイアログ" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Agent 駆動のデスクトップ

トークン保護されたローカルチャネル（<code>openfocus ctl</code>）からライブGUIを自動操作：読み込み、設定、レンダリング、ダイアログ操作、スクリーンショット取得が可能です。

[プロトコル →](../../docs/AGENT_CONTROL_SPEC.md) · [スキル →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="openfocus ctl でライブGUIを駆動するエージェント" width="100%" /></picture></a>

</td>
</tr>
</table>

**その他の特長：**

- **顕微鏡 & スティッチング** — 16bit OME-TIFF Zスタック、校正済み顕微鏡スキャン結合（TIFF/BigTIFF）、永続的なセンサー欠陥の自動修復。スティッチングを使用するには、詳細設定で実験的機能を有効にします。
- **RAW & カラー管理** — カメラRAW/HEICデコード、ネイティブAHDデモザイク、モニターICC管理、混在プロファイル16bit広色域融合。
- **ヘッドレス CLI & darktable** — 再利用レシピ、EXIFフォーカス順、動画入力、darktable連携、`--dry-run`、`--resume`、JSON出力。
- **プロジェクト & 復旧** — 保存可能な除外マスク、再開可能なレタッチプロジェクト、元に戻す/やり直し、クラッシュ復旧、12言語UI。

**手法とランタイム：**

- **融合 & 位置合わせ** — 安定版クラシック7手法（OpenFocus A/B/C、ガイド付きフィルタ、GFG-FGF、DCT、DTCWT）、実験的AIモデル **StackMFF V4**（`--experimental`）、レガシー **StackMFF V1–V3**（`--legacy`）、5つの位置合わせモード。詳細：[融合手法](../../docs/FUSION_METHODS.md)。
- **ハードウェア高速化** — クラシック手法のOpenCL GPU + ネイティブCPU最適化、StackMFF用の内蔵ONNX Runtimeおよび任意のTensorRT / PyTorch CUDA / MPSパック（自動CPUフォールバック付き）。詳細：[GPUサポート](../../docs/GPU_SUPPORT.md)。
- **大規模スタック処理** — 表示プレビューではなく原画像を独立デコードし、適応的タイリングとディスク一時領域でメモリ使用量を制御します。

<a id="install"></a>
## ⬇️ インストール

[OpenFocus 公式サイト](https://openfocus.top/#download) または [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases) から Windows x64、macOS (Apple Silicon / Intel)、Linux x86-64 版をダウンロードできます。

macOS（Apple Silicon / Intel）または Linux（ヘッドレス CLI）のターミナルインストール：

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Windows PowerShell インストール：

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Windows インストーラーのみダウンロード：

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

初回起動とトラブルシューティングは [ユーザーマニュアル](../USER_MANUAL_JA.md#16-troubleshooting) をご覧ください。

### 🤖 Agent 連携

デスクトップ版はトークン保護されたローカル制御チャネルを自動起動します。`openfocus ctl`（PyPIのヘッドレス版から呼ぶ場合は `PyQt6` も導入）でライブウィンドウを操作できます。

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 コマンドライン

Windows、macOS、Linux でヘッドレス CLI をインストール：

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

元の融合結果と欠損マップを保持したまま自動背景クリーニングを実行：

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

フォルダ入力は EXIF フォーカスステップがあれば近→遠順、なければ自然ファイル名順を使用します（`--frame-order name` で固定可能）。詳細は [CLI マニュアル](../USER_MANUAL_JA.md#14-command-line-interface) をご覧ください。

<a id="community"></a>
## コミュニティ & サポート

ご質問やご要望は Discord または WeChat コミュニティへ（北京 UTC+8 より順次お答えします）。

- **ドキュメント** — [User Manual](../USER_MANUAL_JA.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **引用** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **フィードバック** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

<table>
  <tr>
    <th align="center">WeChat group</th>
    <th align="center">Official account</th>
    <th align="center">Discord</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-group" alt="WeChat group QR" width="260"></td>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/wechat-official-account" alt="WeChat official account QR" width="260"></td>
    <td align="center" valign="top"><a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Discord QR" width="260"></a></td>
  </tr>
</table>

**OpenFocus を支援する：** お役に立てましたら、Alipay または [PayPal](https://paypal.me/XinZEN0602) でコーヒー1杯ご支援いただけます。備考にユーザー名を添えていただければプロジェクトに永続記載いたします。

<table>
  <tr>
    <th align="center">Alipay · China</th>
    <th align="center">PayPal · International</th>
  </tr>
  <tr>
    <td align="center" valign="top"><img src="https://account.openfocus.top/v1/qr/alipay" alt="Alipay QR" width="260"></td>
    <td align="center" valign="top"><a href="https://paypal.me/XinZEN0602"><img src="https://account.openfocus.top/v1/qr/paypal" alt="PayPal QR" width="260"></a><br><a href="https://paypal.me/XinZEN0602">PayPal</a></td>
  </tr>
</table>

<a id="license"></a>
## ライセンス

OpenFocus（デスクトップ・CLIアプリ、**OpenFocus A/B/C**、および同梱の **StackMFF** シリーズ V1–V4 モデル・ラッパーを含む）は [Apache License, Version 2.0](../../LICENSE) のもとで公開されています。[NOTICE](../../NOTICE) をご参照ください。

その他の同梱融合・位置合わせアルゴリズム（Guided Filter、GFG-FGF、DCT、DTCWT、OpenCVベースの位置合わせ等）およびサードパーティライブラリはそれぞれのライセンスに従います。詳細は [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md) をご覧ください。

<a id="developing"></a>
## 開発

ソースからの実行：

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

開発用依存関係とテストの実行：

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

CI で使用される並列テストランナー：

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

ヘッドレス環境では `QT_QPA_PLATFORM=offscreen` を設定してください。アルゴリズム定義は `core/algorithms.py`、共通処理は `core`/`utils`、UI制御は `controllers` に配置します。

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Star 履歴

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
