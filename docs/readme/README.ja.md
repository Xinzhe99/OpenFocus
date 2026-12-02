<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>すべての焦点面を、1 枚の全焦点画像に。</strong></p>

<p align="center">
  11 種類の融合アルゴリズム、5 つの位置合わせオプション（位置合わせなしを含む）、マクロ・顕微鏡・産業用スタック向けのソース固定レタッチ。16 ビットを一貫して保持し、ヘッドレス CLI と 12 言語の UI を備えます。
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="ライセンス：Apache 2.0 とモデルの条件"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 のデスクトップ版と CLI">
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
  <img src="../../assets/ui.png" alt="OpenFocus の画面" width="880">
</p>

## 📢 お知らせ

> [!NOTE]
> **OpenFocus 2.1.2** では、デスクトップおよび CLI の一括処理での動画ファイル対応、最大化・F11 全画面表示に対応したワークスペースダイアログ（プレビュー優先の深度マップと折りたたみ可能な照明コントロール）、大きなスタック・出力の高速プレビューと 1:1 オンデマンド表示、深度マップ・比較・レタッチ・ライブプレビューの応答性向上、RAW デコード・融合・位置合わせ・StackMFF V4 CUDA ストリーミングの高速化、持続欠陥クラスター修復の強化、完全不透明アルファ PNG 対応、および Windows・Apple Silicon Mac・Linux x86-64 向け 2.1.1 からの小型差分アップデートを追加しました。[ダウンロード](https://openfocus.top/#download) · [変更履歴](../../CHANGELOG.md#212---2026-12-02)

以前のリリースは [変更履歴](../../CHANGELOG.md) にあります。

📸 OpenFocus で作成した画像を公開する場合は、次のような注記を添えていただけると幸いです。

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

必須ではありませんが、大変ありがたく思います。

<a id="features"></a>
## 機能

<table>
<tr>
<td width="46%" valign="middle">

### AI 融合

StackMFF V4 は合焦したソース画素をストリーミングで選択・合成し、フォーカス深度を推定します。デモでは StackMFF V3 を使用しています。

[融合手法 →](../../docs/FUSION_METHODS.md) · [ベンチマーク →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="同じスタックでの StackMFF V3 とガイドフィルタ" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### A/B ワイプ比較

分割線を動かして、ソースフレームと融合結果を直接比較できます。

[ユーザーマニュアル →](../USER_MANUAL_JA.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="ソースフレームと融合結果の A/B 比較" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 手法比較

融合手法を並べて比較し、選んだ結果を出力に採用するか、設定をメインウィンドウに適用できます。

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="8 つの融合手法の並列比較" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 深度マップと 3D

8 種類の深度対応手法で深度マップを生成し、物理 Z 校正、ラインプロファイルと段差測定（CSV）、カラー PNG / 32 ビット float TIFF 深度書き出し、テクスチャ付き 3D OBJ 書き出しに対応します。

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="同じスタックの深度マップと 3D 曲面" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### ソース固定レタッチ

結果の生成に使ったソースフレームからブラシでレタッチし、融合前にフレーム単位で除外マスクを塗ることができ、融合結果・ソース・undo/redo 履歴を保持したまま再開可能なレタッチプロジェクトとして保存できます。自動背景は乱れた背景を実際の1フレームに置き換え、どのフレームも鮮明でない領域を示します。

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="ソースフレームと結果を並べたレタッチ作業領域" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### バッチ処理

複数のスタックフォルダーと動画ファイル（MP4、AVI、MOV、MKV、WMV、FLV、WebM）を一括処理し、グループ融合や監視フォルダーの到着チェック（重複フレーム・大きなズレ・フォーカスステップ欠損の検出）に対応します。

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="バッチ処理ダイアログ" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 出版向けスケールバー

TIFF メタデータまたは手入力で校正したスケールバーを画像に書き出せます。

[ユーザーマニュアル →](../USER_MANUAL_JA.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="ライブプレビュー付きスケールバーダイアログ" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### ラベルとキャプション

ソース、位置合わせ済みスタック、出力に、フレーム範囲とスタイルを指定したラベルやキャプションを追加できます。

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="ラベルとキャプション" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Agent から操作可能

トークンで保護されたローカルチャネルを通じて、Agent がウィンドウ操作、画像処理、結果の書き出しを行えます。

[プロトコル →](../../docs/AGENT_CONTROL_SPEC.md) · [スキル →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agent が実 GUI を操作：読み込み、AI レンダリング、比較、レタッチ、ワイプ、深度、ラベル" width="100%" /></picture></a>

</td>
</tr>
</table>

**そのほか：**

- **作業フロー**——スタック閲覧、シャープネス曲線、実画素ズームとルーペ、ROI、フレーム別除外マスク、露出基準フレーム選択、監視フォルダー到着チェック、再利用可能な設定。
- **顕微鏡向け**——16 ビット一貫処理、TIFF・OME-TIFF Z スタック、校正済み顕微鏡スキャン結合（TIFF/BigTIFF）、RGB チャンネル別露出補正、自動永続欠陥修復、スケールバー校正、ダスト補正。
- **画像形式とカラー**——モニター ICC 表示カラーマネジメント、混在プロファイル 16 ビット広色域融合、透過・不透過 RGBA PNG スタック、RAW/HEIC、動画ファイル、ICC プロファイル保持。
- **ヘッドレス CLI**——スタックフォルダーと動画のバッチ処理、darktable CLI 連携、再利用可能レシピ、EXIF フォーカス順並べ替え、自動背景、`--experimental` / `--legacy` 指定、JSON 出力。
- **プロジェクトと復元**——`.ofproj` セッション、再開可能なレタッチプロジェクト、フレーム別除外マスクの保存、undo/redo、クラッシュ復元。
- **12 の UI 言語**——システムロケールから自動判定し、`locales/<code>.py` で言語を追加できます。
- **省メモリ**——フレーム・タイルの並列数を予算内に抑え、ディスク中間ファイルを活用し、ニューラル重みは選択時のみ読み込みます。

OpenFocus A、OpenFocus B、OpenFocus C、ガイドフィルタ、GFG-FGF、DCT、DTCWT が安定版の融合手法です。StackMFF V4 は詳細設定で**実験的機能を有効にする**（または CLI で `--experimental`）、StackMFF V1/V2/V3 は**レガシー機能を有効にする**（または `--legacy`）を有効にして使用します。

StackMFF V1–V4 は同梱の ONNX Runtime で動作します。**設定 → AI アクセラレーションコンポーネント**から、互換性のある Windows NVIDIA 環境では TensorRT と PyTorch CUDA、Linux NVIDIA 環境では PyTorch CUDA、Apple Silicon では PyTorch MPS を導入できます。GPU アクセラレーション有効時はネイティブエンジン、ONNX Runtime アクセラレータ、CPU の順に試行し、使用されたエンジンは診断情報に記録されます。詳細は [GPU サポート](../GPU_SUPPORT.md) をご覧ください。

<a id="install"></a>
## ⬇️ インストール

[OpenFocus のダウンロードページ](https://openfocus.top/#download)では、Windows・macOS・Linux x86_64 向けの最新の安定版デスクトップアプリを入手できます。Linux ではアーカイブを展開して `OpenFocus/OpenFocus` を実行してください。Linux のデスクトップ版は同じページから最新版を入手して手動で更新します。

デスクトップ版の更新は既定で安定版のみです。プレリリースを受け取るには、詳細設定またはウェルカムダイアログで**ベータ版の更新を受け取る**を有効にしてください。以前のバージョンとプレリリースは [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases) にあります。

インストールとトラブルシューティングは[ユーザーマニュアル](../USER_MANUAL_JA.md)を参照してください。

macOS のデスクトップ版には Apple Silicon が必要です。DMG からは `/Applications` に、次のコマンドからは `~/Applications` にインストールします。Linux で次のコマンドを実行するとヘッドレス CLI が入ります。

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run
curl -fsSL https://openfocus.top/install.sh | sh
```

Windows では PowerShell からインストーラーを実行します。

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Windows のセットアップを直接取得することもできます。

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Agent 連携

デスクトップ版はトークン保護されたローカル Agent チャネルを自動で開始します。`openfocus ctl` を使うと、実行中のウィンドウに型付きコマンドや汎用 UI 操作を送れます。Agent はスタックの読み込み、レンダリング、書き出し、ダイアログの表示と入力、ファイル選択への応答、マウス・キーボードイベントの送信、スクリーンショットの取得ができます。

- スキル：[`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- プロトコルとコマンドリファレンス：[`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- エンドツーエンド実行：`python tools/agent_gui_smoke.py --launch`
- 全メニュー操作のスイープ：`python tools/agent_action_sweep.py --launch`

### 💻 コマンドライン

Windows・macOS・Linux では、ヘッドレス CLI を `pip` で個別にインストールできます。同じパイプラインを GUI なしで動かせます。

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

詳しくは[CLI マニュアル](../USER_MANUAL_JA.md#14-コマンドラインインターフェース)を参照してください。

<a id="community"></a>
## コミュニティとサポート

質問やご意見は、QR コードを読み取って Discord コミュニティへお寄せください。北京時間（UTC+8）で、できるだけ早く返信します。

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="OpenFocus の Discord コミュニティに参加する QR コード" width="260"></a>

- **ドキュメント** — [ユーザーマニュアル](../USER_MANUAL_JA.md)（12 言語） · [変更履歴](../../CHANGELOG.md) · [パフォーマンス](../../docs/PERFORMANCE.md) · [融合手法](../../docs/FUSION_METHODS.md)
- **公式サイト** — [openfocus.top](https://openfocus.top/)（ダウンロード、インストールスクリプト、ミラー）
- **引用** — [CITATION.cff](../../CITATION.cff)。各リリースは Zenodo に保存されています（[DOI](https://doi.org/10.5281/zenodo.23050823)）
- **フィードバック** — 不具合、提案、アルゴリズムの改善は [issue](https://github.com/Xinzhe99/OpenFocus/issues) へ
- **クレジット** — 各融合・位置合わせアルゴリズムは元の研究ライセンスに従います。StackMFF V3 は [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3) にあります

<a id="license"></a>
## ライセンス

OpenFocus アプリケーションは [Apache License, Version 2.0](../../LICENSE) で公開されています。[NOTICE](../../NOTICE) を参照してください。StackMFF コンポーネントにはそれぞれのライセンス条件が適用されます。

再学習した StackMFF V1 と V2 のモデル、重み、および関連するラッパー・推論コードには [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives) が適用されます。OpenFocus から抽出したコピーを含むこれらのコンポーネントの再配布、組織外に提供されるプロジェクトへの組み込み、商用利用には、ライセンサーの事前の書面による許可が必要です。

同梱のオリジナルの StackMFF V3 v2.0 スナップショットには MIT ライセンスが適用されます。出所とライセンス条件の全文は [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md) を参照してください。

<a id="developing"></a>
## 開発

チェックアウトから実行：

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

PyInstaller でのパッケージングは [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md) を参照してください。

<a id="star-history"></a>
## ⭐ Star 履歴

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
