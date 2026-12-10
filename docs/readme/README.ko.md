<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>전문가용 포커스 스태킹 워크스테이션의 새로운 시대.</strong></p>

<p align="center">
  11가지 융합 알고리즘, 5가지 정렬 옵션, 실시간 라이브 미리보기, 3D 깊이 표면 및 원본 고정 리터치를 제공하는 매크로·현미경·산업용 포커스 스태킹 앱. 전 구간 16비트, 헤드리스 CLI, 12개 언어 UI.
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
  <a href="#install">다운로드</a> ·
  <a href="../USER_MANUAL_KO.md">문서</a> ·
  <a href="../../CHANGELOG.md">변경 기록</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.ru.md">Русский</a> ·
  <strong>한국어</strong> ·
  <a href="README.pt.md">Português</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="29프레임 2K 데모 스택과 와이프 비교가 표시된 OpenFocus 작업 화면" width="880"><br>
  <sub>데모 스택 사진 © 悦悦GAKU · 앱 내 <b>File → Load Demo Stack</b>에서 사용할 수 있습니다.</sub>
</p>

## 📢 새 소식

> [!NOTE]
> **OpenFocus 2.1.4**는 GPU 가속 OpenFocus A/B/C, 인터랙티브 라이브 미리보기, 3D 표면 및 HTML5 깊이 내보내기, 프레임별 제외 마스크, 스택 비디오 내보내기, OME-TIFF·현미경 스캔 스티칭, 모니터 ICC 색상 관리, darktable CLI 연동, 온디맨드 2K 데모 스택을 제공합니다. [다운로드](https://openfocus.top/#download) · [변경 기록](../../CHANGELOG.md)

📸 OpenFocus로 만든 이미지를 공개할 때 아래와 같이 출처를 남겨주시면 감사하겠습니다(선택 사항):

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## 주요 기능

<table>
<tr>
<td width="46%" valign="middle">

### 고속 융합 & 라이브 미리보기

전체 해상도 렌더링 전에 OpenFocus A/B/C 반경·스무딩·페더 값을 분할 비교와 함께 실시간으로 조정할 수 있습니다.

[융합 방식 →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="OpenFocus B 파라미터를 실시간 조정하는 라이브 미리보기" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 와이프 비교 & 1:1 픽셀 검사

선명도 곡선을 따라 프레임을 탐색하고 A/B 구분선을 드래그해 원본과 결과를 비교하며 실제 1:1 픽셀을 확인합니다.

[매뉴얼 →](../USER_MANUAL_KO.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="드래그 가능한 A/B 와이프 비교와 1:1 픽셀 검사" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 알고리즘 비교

클래식 및 AI 방식을 한 번에 렌더링해 동일한 확대 영역에서 나란히 비교하고 최적 결과나 설정을 메인 창으로 가져옵니다.

[벤치마크 →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="동일 영역에서의 융합 방식 병렬 비교" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 깊이 맵, 3D 표면 & 측정

8가지 방식의 깊이 추정, 물리 Z 보정, 선 프로파일·단차 측정(CSV), 32비트 float TIFF, 텍스처 OBJ, 스테레오 및 3D HTML 내보내기를 지원합니다.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="컬러 깊이 맵 및 인터랙티브 3D 표면 뷰어" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 원본 고정 리터치 & 자동 배경

실제 기여 프레임에서 동기화된 줌/이동으로 디테일을 칠하고 스트로크 단위 실행 취소, 선명도/깊이 오버레이, 자동 배경 정리를 제공합니다.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="이중 캔버스와 필름스트립이 있는 리터치 작업 공간" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 제외 마스크 & 스택 선별

범위 선택과 노출 기준 프레임 지정, 캔버스 위 프레임별 제외 마스크 브러시로 불필요한 영역을 융합 전 제외합니다.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="프레임별 제외 마스크 브러시 및 스택 선별" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 일괄 처리, 렌더 큐 & 감시 폴더

여러 스택 폴더와 비디오 파일을 함께 처리하며 서브스택 그룹 융합, 영구 렌더 큐, 감시 폴더 도착 검토를 지원합니다.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="스택 폴더 및 비디오 입력 일괄 처리 대화상자" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 스택 비디오, 축척 막대 & 오버레이

실시간 미리보기로 축척 막대·라벨·워터마크를 추가하거나 입력/정렬 스택을 MP4/HEVC/ProRes/GIF 및 멀티페이지 TIFF로 내보냅니다.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="축척 막대, 워터마크 및 스택 비디오 내보내기" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### 에이전트 제어 데스크톱

토큰으로 보호되는 로컬 채널(<code>openfocus ctl</code>)을 통해 라이브 GUI를 자동 제어합니다.

[프로토콜 →](../../docs/AGENT_CONTROL_SPEC.md) · [스킬 →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="openfocus ctl로 라이브 GUI를 제어하는 에이전트" width="100%" /></picture></a>

</td>
</tr>
</table>

**추가 기능:**

- **현미경 & 스티칭** — 16비트 OME-TIFF Z-스택, 보정된 현미경 스캔 스티칭(TIFF/BigTIFF), 지속적 센서 결함 자동 복구. 스티칭을 사용하려면 고급 설정에서 실험적 기능을 활성화하세요.
- **RAW & 색상 관리** — 카메라 RAW/HEIC 디코딩, 네이티브 AHD 디모자이크, 모니터 ICC 관리, 혼합 프로파일 16비트 광색역 융합.
- **헤드리스 CLI & darktable** — 재사용 레시피, EXIF 초점 정렬, 비디오 입력, darktable 연동, `--dry-run`, `--resume`, JSON 출력.
- **프로젝트 & 복구** — 저장되는 제외 마스크, 이어서 작업 가능한 리터치 프로젝트, 실행 취소/다시 실행, 충돌 복구, 12개 언어 UI.

**방식 및 런타임:**

- **융합 & 정렬** — 안정적인 클래식 7종(OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), 실험적 AI **StackMFF V4**(`--experimental`), 레거시 **StackMFF V1–V3**(`--legacy`), 5가지 정렬 모드. [융합 방식](../../docs/FUSION_METHODS.md) 참조.
- **가속** — 클래식 방식의 OpenCL GPU + 네이티브 CPU 커널, StackMFF용 내장 ONNX Runtime 및 선택적 TensorRT / PyTorch CUDA / MPS 팩(자동 CPU 폴백). [GPU 지원](../../docs/GPU_SUPPORT.md) 참조.
- **대용량 스택** — 미리보기가 아닌 원본 전체 디코딩, 적응형 타일링, 디스크 기반 중간 저장으로 메모리를 제한합니다.

<a id="install"></a>
## ⬇️ 설치

[OpenFocus 웹사이트](https://openfocus.top/#download) 또는 [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases)에서 Windows x64, macOS (Apple Silicon / Intel), Linux x86-64 빌드를 다운로드하세요.

macOS(Apple Silicon / Intel) 또는 Linux(헤드리스 CLI) 터미널 설치:

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Windows PowerShell 설치:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Windows 설치 파일만 다운로드:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

첫 실행 안내는 [사용자 매뉴얼](../USER_MANUAL_KO.md#16-troubleshooting)을 참고하세요.

### 🤖 에이전트 통합

데스크톱 앱은 토큰 보호 로컬 제어 채널을 자동 시작합니다. `openfocus ctl`로 실행 중인 창을 제어할 수 있습니다.

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 명령줄 사용법

Windows, macOS, Linux용 헤드리스 CLI 설치:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

원본 융합과 누락 데이터 맵을 유지한 채 자동 배경 정리 실행:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

폴더 입력은 EXIF 초점 단계가 있으면 근→원 순으로, 없으면 자연 파일명 순으로 정렬합니다(`--frame-order name`). [CLI 매뉴얼](../USER_MANUAL_KO.md#14-command-line-interface) 참조.

<a id="community"></a>
## 커뮤니티 및 지원

질문이나 제안이 있으시면 Discord 또는 WeChat 커뮤니티에 참여하세요(베이징 UTC+8 기준 순차 답변).

- **문서** — [User Manual](../USER_MANUAL_KO.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **인용** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **피드백** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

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

**OpenFocus 후원:** 도움이 되셨다면 Alipay 또는 [PayPal](https://paypal.me/XinZEN0602)로 커피 한 잔 후원해 주세요(메모에 사용자명을 남기시면 영구 기록됩니다).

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
## 라이선스

OpenFocus(데스크톱·CLI 앱, **OpenFocus A/B/C**, 내장 **StackMFF** 시리즈 V1–V4 모델 및 래퍼 포함)는 [Apache License, Version 2.0](../../LICENSE)으로 배포됩니다. [NOTICE](../../NOTICE)를 참조하세요.

그 외 포함된 융합·정렬 알고리즘(Guided Filter, GFG-FGF, DCT, DTCWT, OpenCV 기반 정렬) 및 서드파티 라이브러리는 각자의 라이선스를 따릅니다. 자세한 내용은 [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md)를 확인하세요.

<a id="developing"></a>
## 개발

소스에서 실행:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

개발 도구 설치 및 테스트 실행:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

CI 병렬 테스트 실행:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

헤드리스 환경에서는 `QT_QPA_PLATFORM=offscreen`을 설정하세요. 알고리즘 디스크립터는 `core/algorithms.py`, 공용 처리는 `core`/`utils`, UI 조정은 `controllers`에 둡니다.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Star 기록

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
