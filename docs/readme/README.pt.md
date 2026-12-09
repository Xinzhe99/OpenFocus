<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Uma nova era para estações de trabalho profissionais de focus stacking.</strong></p>

<p align="center">
  Onze algoritmos de fusão, cinco modos de alinhamento, Live Preview interativo, superfícies 3D de profundidade e retoque vinculado à origem para macro, microscopia e indústria — 16 bits ponta a ponta, CLI headless e interface em doze idiomas.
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
  <a href="#install">Baixar</a> ·
  <a href="../USER_MANUAL_PT.md">Docs</a> ·
  <a href="../../CHANGELOG.md">Changelog</a> ·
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
  <a href="README.ko.md">한국어</a> ·
  <strong>Português</strong> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="Interface do OpenFocus com pilha demo 2K de 29 quadros e comparação deslizante" width="880"><br>
  <sub>Fotografia da pilha demo © 悦悦GAKU · disponível no app via <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 Novidades

> [!NOTE]
> **OpenFocus 2.1.4** traz fusão OpenFocus A/B/C acelerada por GPU, Live Preview interativo, exportação de profundidade 3D e HTML5, máscaras de exclusão por quadro, exportação em vídeo da pilha, OME-TIFF e costura calibrada de microscopia, gerenciamento ICC de monitor, integração CLI com darktable e pilha demo 2K sob demanda. [Baixar](https://openfocus.top/#download) · [Changelog](../../CHANGELOG.md)

📸 Se publicar imagens criadas com o OpenFocus, considere incluir uma nota como:

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Recursos

<table>
<tr>
<td width="46%" valign="middle">

### Fusão rápida e Live Preview

Ajuste raio, suavização e difusão do OpenFocus A/B/C em tempo real com comparação dividida antes de renderizar em resolução total.

[Métodos →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Live Preview ajustando parâmetros do OpenFocus B" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparação deslizante e inspeção 1:1

Navegue pelos quadros na curva de nitidez, arraste o divisor A/B entre quadro e resultado e inspecione pixels 1:1.

[Manual →](../USER_MANUAL_PT.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Comparador A/B deslizante e inspeção 1:1" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparação de métodos

Execute métodos clássicos e IA de uma só vez e compare lado a lado no mesmo recorte. Adote o vencedor ou copie seus parâmetros.

[Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Comparação lado a lado entre métodos de fusão" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mapa de profundidade, 3D e medições

Estime profundidade com oito métodos, calibre Z físico, meça perfis e degraus (CSV) e exporte TIFF float 32 bits, OBJ texturizado, estéreo ou HTML 3D.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Mapa de profundidade e visualizador 3D" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retoque vinculado à origem e Auto Background

Pinte detalhes dos quadros reais com zoom/pan sincronizados, desfazer por traço, camadas de nitidez/profundidade, Auto Background e projetos retomáveis.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Espaço de retoque com dois quadros e tira de filmes" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Máscaras de exclusão e curadoria da pilha

Selecione intervalos e referência de exposição e pinte máscaras de exclusão por quadro diretamente no quadro de origem.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Pincel de máscara de exclusão por quadro" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Lote, Fila de renderização e Pasta vigiada

Processe várias pastas e vídeos juntos com fusão agrupada por subpilhas, Fila persistente e revisão na Pasta vigiada.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Processamento em lote com pastas e vídeos" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Vídeo de pilha, barras de escala e sobreposições

Adicione barras de escala calibradas, legendas e marcas d'água com prévia ao vivo, ou exporte pilhas em MP4/HEVC/ProRes/GIF e TIFF multipágina.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Barra de escala, marca d'água e exportação de vídeo" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Desktop controlável por agente

Automatize o app via canal local protegido por token (<code>openfocus ctl</code>) para carregar, configurar, renderizar e capturar.

[Protocolo →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agente controlando a GUI via openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**Também incluído:**

- **Microscopia e costura** — pilhas Z OME-TIFF 16 bits, costura calibrada (TIFF/BigTIFF) e reparo automático de defeitos persistentes. Ative os recursos experimentais nas configurações avançadas para usar a união de imagens.
- **RAW e gerenciamento de cores** — decodificação RAW/HEIC, demosaicing AHD nativo, perfis ICC de monitor e fusão 16 bits multiperfil.
- **CLI headless e darktable** — receitas reutilizáveis, ordenação EXIF, vídeos, integração darktable, `--dry-run`, `--resume` e JSON.
- **Projetos e recuperação** — máscaras salvas, projetos de retoque retomáveis, desfazer/refazer, recuperação de falhas e 12 idiomas.

**Métodos e execução:**

- **Fusão e alinhamento** — 7 métodos clássicos estáveis (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), neural experimental **StackMFF V4** (`--experimental`), legados **StackMFF V1–V3** (`--legacy`) e 5 modos de alinhamento. Veja [métodos de fusão](../../docs/FUSION_METHODS.md).
- **Aceleração** — GPU OpenCL + CPU nativa para métodos clássicos; ONNX Runtime integrado e pacotes opcionais TensorRT, PyTorch CUDA e MPS com fallback automático para CPU. Veja [suporte GPU](../../docs/GPU_SUPPORT.md).
- **Pilhas grandes** — decodificação completa independente da fonte (nunca substituída por miniaturas), ladrilhamento adaptativo e arquivos temporários em disco.

<a id="install"></a>
## ⬇️ Instalação

Baixe compilações para Windows x64, macOS (Apple Silicon / Intel) e Linux x86-64 no [site do OpenFocus](https://openfocus.top/#download) ou no [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Instalação via terminal no macOS (Apple Silicon / Intel) ou Linux (CLI headless):

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Instalação no Windows via PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Baixar apenas o instalador do Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Veja o [manual do usuário](../USER_MANUAL_PT.md#16-troubleshooting) para a primeira execução.

### 🤖 Integração com agentes

O app inicia automaticamente um canal local protegido por token. Use `openfocus ctl` (com `PyQt6` instalado se usar via PyPI).

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Linha de comando

Instale a CLI headless no Windows, macOS ou Linux:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Limpeza automática de fundo mantendo a fusão original e o mapa de dados ausentes:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Pastas usam passos de foco EXIF quando disponíveis ou ordem natural de nomes (`--frame-order name`). Veja o [manual CLI](../USER_MANUAL_PT.md#14-command-line-interface).

<a id="community"></a>
## Comunidade e Suporte

Dúvidas ou sugestões? Entre no Discord ou WeChat (respostas de Pequim, UTC+8).

- **Docs** — [User Manual](../USER_MANUAL_PT.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Citação** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **Feedback** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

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

**Apoie o OpenFocus:** Se o OpenFocus economiza seu tempo, pague-nos um café via Alipay ou [PayPal](https://paypal.me/XinZEN0602) incluindo seu nome de usuário.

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
## Licença

O OpenFocus — incluindo o aplicativo desktop e CLI, **OpenFocus A, B e C**, e os modelos e wrappers **StackMFF** (V1–V4) — é lançado sob a [Apache License, Version 2.0](../../LICENSE). Veja [NOTICE](../../NOTICE).

Outros algoritmos de fusão e registro incluídos (Guided Filter, GFG-FGF, DCT, DTCWT e métodos baseados em OpenCV) e bibliotecas de terceiros seguem suas respectivas licenças; veja [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Desenvolvimento

Executar a partir do código-fonte:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Instalar ferramentas de desenvolvimento e rodar os testes:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Execução paralela usada no CI:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

Em hosts headless, defina `QT_QPA_PLATFORM=offscreen`. Mantenha descritores em `core/algorithms.py`, processamento compartilhado em `core`/`utils` e coordenação de UI em `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Histórico de estrelas

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
