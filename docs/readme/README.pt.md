<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Cada pixel, do seu quadro mais nítido.</strong></p>

<p align="center">
  Onze algoritmos de fusão, cinco opções de alinhamento (incluindo nenhum) e um espaço de retoque vinculado à fonte para macro, microscopia e pilhas industriais. 16 bits de ponta a ponta, uma CLI sem interface gráfica e uma interface em doze idiomas.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Versão"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Estrelas"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Licença: Apache 2.0 e condições dos modelos"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 para desktop e CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Baixar</a> ·
  <a href="../USER_MANUAL_PT.md">Documentação</a> ·
  <a href="../../CHANGELOG.md">Alterações</a> ·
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
  <img src="../../assets/ui.png" alt="Interface do OpenFocus" width="880">
</p>

## 📢 Novidades

> [!NOTE]
> **OpenFocus 2.1.2** adiciona suporte a vídeos ao lado de pastas de pilhas no processamento em lote (desktop e CLI), janelas de trabalho maximizáveis e em ecrã inteiro com F11 com mapa de profundidade focado na prévia e controlos de iluminação expansíveis, prévias mais rápidas para pilhas grandes com detalhe 1:1 sob demanda, maior fluidez no Mapa de Profundidade, Comparação, Retoque e Pré-visualização ao Vivo, descodificação RAW, fusão, alinhamento e streaming CUDA StackMFF V4 mais rápidos, reparo aprimorado de grupos de defeitos persistentes, suporte a PNGs opacos com canal alfa e atualizações menores na aplicação a partir da 2.1.1 no Windows, macOS Apple Silicon e Linux x86-64. [Baixar](https://openfocus.top/#download) · [Alterações](../../CHANGELOG.md#212---2026-12-02)

As versões anteriores estão no [registro de alterações](../../CHANGELOG.md).

📸 Se você publicar imagens criadas com o OpenFocus, considere adicionar uma nota como:

> Criado com OpenFocus — https://github.com/Xinzhe99/OpenFocus

Não é obrigatório, mas é muito apreciado.

<a id="features"></a>
## Recursos

<table>
<tr>
<td width="46%" valign="middle">

### Fusão por IA

O StackMFF V4 seleciona ou mistura em streaming os pixels mais nítidos de origem e estima a profundidade focal. A demonstração exibe o StackMFF V3.

[Métodos de fusão →](../../docs/FUSION_METHODS.md) · [Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 contra o filtro guiado na mesma pilha" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparação cortina

Arraste o divisor para comparar um quadro de origem com o resultado fundido.

[Manual →](../USER_MANUAL_PT.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Comparação A/B entre um quadro de origem e o resultado fundido" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparação de métodos

Compare os métodos lado a lado e reutilize o resultado ou as configurações escolhidas.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Comparação lado a lado de oito métodos de fusão" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mapa de profundidade e 3D

Crie mapas de profundidade com oito métodos compatíveis, calibre o Z físico, meça perfis lineares e alturas de degrau (CSV), exporte mapas PNG em cores ou TIFF float de 32 bits e exporte superfícies 3D OBJ texturizadas.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Mapa de profundidade e superfície 3D da mesma pilha" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retoque vinculado à fonte

Pinte detalhes dos quadros de origem sobre o resultado, mascare áreas indesejadas por quadro antes da fusão e salve projetos de retoque retomáveis com histórico completo de desfazer/refazer. O fundo automático substitui um fundo empilhado irregular por um quadro real e mostra onde nenhum quadro captou a cena com nitidez.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Espaço de retoque com quadro de origem e resultado" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Processamento em lote

Processe várias pastas de pilhas e arquivos de vídeo (MP4, AVI, MOV, MKV, WMV, FLV, WebM) de uma vez, com fusão agrupada opcional e revisão de chegadas na Pasta Monitorada.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Diálogo de processamento em lote" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Barras de escala para publicação

Adicione barras de escala calibradas por metadados TIFF ou inseridas manualmente.

[Manual →](../USER_MANUAL_PT.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Diálogo da barra de escala com prévia" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Rótulos e legendas

Adicione rótulos e legendas com escopo, intervalo de quadros e estilo definidos.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Gerenciador de rótulos com prévia" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Controlável por agente

Um agente pode controlar o aplicativo por um canal local protegido por token.

[Protocolo →](../AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Um agente controla a interface ao vivo" width="100%" /></picture></a>

</td>
</tr>
</table>

**Também incluído:**

- **Fluxo de trabalho** — navegador de pilhas, curva de nitidez, zoom em pixel original e lupa, ROI, máscaras de exclusão por quadro, seleção de referência de exposição, revisão na Pasta Monitorada e ajustes reutilizáveis.
- **Microscopia** — processamento em 16 bits, pilhas Z TIFF e OME-TIFF, costura calibrada de varreduras microscópicas (TIFF/BigTIFF), balanceamento de exposição RGB por canal, reparo automático de defeitos persistentes, calibração e remoção de poeira.
- **Formatos e cor** — gerenciamento de cor ICC do monitor, fusão 16 bits em espaço amplo para perfis mistos, pilhas PNG RGBA transparentes e opacas, RAW/HEIC, arquivos de vídeo e preservação de perfis ICC.
- **CLI sem interface** — pastas e vídeos em lote, integração CLI com darktable, receitas reutilizáveis, ordenação EXIF por passo de foco, fundo automático, modos `--experimental` / `--legacy` e saída JSON.
- **Projetos e recuperação** — sessões `.ofproj`, projetos de retoque retomáveis, máscaras de exclusão salvas, desfazer/refazer e recuperação após falhas.
- **Doze idiomas** — detecção automática e inclusão por arquivo `locales/<code>.py`.
- **Memória** — trabalho limitado por quadro/bloco, intermediários em disco e modelos neurais carregados somente quando selecionados.

OpenFocus A, B e C, Filtro guiado, GFG-FGF, DCT e DTCWT são os métodos de fusão estáveis. O StackMFF V4 exige **Ativar recursos experimentais** em Configurações avançadas ou `--experimental` na CLI; StackMFF V1/V2/V3 exigem **Ativar recursos legados** ou `--legacy`.

Os modelos StackMFF V1–V4 rodam no ONNX Runtime integrado. **Configurações → Componentes de aceleração de IA** instala TensorRT e PyTorch CUDA em sistemas Windows NVIDIA compatíveis, PyTorch CUDA em Linux NVIDIA e PyTorch MPS no Apple Silicon. Com GPU ativada, o OpenFocus tenta o motor nativo instalado, depois um acelerador ONNX Runtime disponível e, por fim, a CPU; o diagnóstico registra o motor utilizado. Veja [suporte a GPU](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Instalação

A [página de downloads do OpenFocus](https://openfocus.top/#download) oferece a versão estável mais recente do aplicativo de desktop para Windows, macOS e Linux x86_64. Extraia o arquivo para Linux e execute `OpenFocus/OpenFocus`. No Linux, instale manualmente as atualizações do aplicativo pela mesma página.

As atualizações do aplicativo de desktop usam o canal estável por padrão. Para receber versões preliminares, ative **Receber atualizações beta** nas configurações avançadas ou na janela de boas-vindas. As versões anteriores e preliminares estão no [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Consulte o [manual](../USER_MANUAL_PT.md) para instalação e solução de problemas.

No macOS com Apple Silicon, o comando abaixo instala o aplicativo em `~/Applications`. No Linux, o comando instala a CLI sem interface gráfica.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run # opcional: prévia
curl -fsSL https://openfocus.top/install.sh | sh
```

No Windows, execute o instalador pelo PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Download direto do instalador do Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Integração com agentes

O aplicativo de desktop inicia automaticamente um canal local de agente protegido por token. Use `openfocus ctl` para comandos tipados ou ações genéricas de interface na janela ao vivo. Agentes podem carregar pilhas, renderizar, exportar, abrir e preencher diálogos, responder a seletores de arquivos, enviar eventos de mouse e teclado e tirar capturas de tela.

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Protocolo e referência de comandos: [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- Executor de ponta a ponta: `python tools/agent_gui_smoke.py --launch`
- Varredura de todas as ações: `python tools/agent_action_sweep.py --launch`

### 💻 Uso pela linha de comando

Instale a CLI sem interface gráfica separadamente com `pip` no Windows, macOS ou Linux. Ela oferece o mesmo fluxo de processamento sem a interface gráfica.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Consulte o [manual da CLI](../USER_MANUAL_PT.md#14-interface-de-linha-de-comando).

<a id="community"></a>
## Comunidade e suporte

Dúvidas, ideias ou sugestões? Leia o código QR para participar da nossa comunidade no Discord. Respondemos assim que possível a partir de Pequim (UTC+8).

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Código QR da comunidade OpenFocus no Discord" width="260"></a>

- **Documentação** — [Manual](../USER_MANUAL_PT.md) (doze idiomas) · [Alterações](../../CHANGELOG.md) · [Desempenho](../PERFORMANCE.md) · [Métodos de fusão](../FUSION_METHODS.md)
- **Citação** — [CITATION.cff](../../CITATION.cff); cada versão é arquivada no Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Feedback** — abra uma [issue](https://github.com/Xinzhe99/OpenFocus/issues) para bugs, ideias e trabalho nos algoritmos
- **Créditos** — cada algoritmo de fusão e registro mantém sua licença de pesquisa original; o StackMFF V3 fica em [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Licença

O aplicativo OpenFocus é distribuído sob a [licença Apache, versão 2.0](../../LICENSE). Consulte [NOTICE](../../NOTICE). Os componentes StackMFF têm condições de licença próprias.

Os modelos retreinados StackMFF V1 e V2, seus pesos e o código associado de integração e inferência estão sujeitos à [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). Redistribuir esses componentes, inclusive cópias extraídas do OpenFocus, integrá-los a projetos disponíveis fora da sua organização ou usá-los para fins comerciais exige autorização prévia por escrito do licenciante.

A versão original do StackMFF V3 v2.0 incluída é distribuída sob a licença MIT. Consulte [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md) para ver a procedência e as condições de licença completas.

<a id="developing"></a>
## Desenvolvimento

Executar a partir de um clone:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Empacotamento com PyInstaller: [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Adicionar um algoritmo de fusão ou registro: [CONTRIBUTING.md](../../CONTRIBUTING.md).
A [especificação de extensibilidade](../ALGORITHM_EXTENSIBILITY_SPEC.md) define os contratos compartilhados de registro, parâmetros, execução e persistência.

<a id="star-history"></a>
## ⭐ Histórico de estrelas

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
