<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Una nueva era para las estaciones de trabajo profesionales de focus stacking.</strong></p>

<p align="center">
  Once algoritmos de fusión, cinco modos de alineación, vista previa en vivo, superficies 3D de profundidad y retoque vinculado al origen para macro, microscopía e industria — 16 bits de principio a fin, CLI sin interfaz gráfica e interfaz en doce idiomas.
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
  <a href="#install">Descargar</a> ·
  <a href="../USER_MANUAL_ES.md">Documentación</a> ·
  <a href="../../CHANGELOG.md">Cambios</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <strong>Español</strong> ·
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
  <img src="../../assets/ui.png" alt="Espacio de trabajo de OpenFocus con pila demo 2K de 29 fotogramas y comparación deslizable" width="880"><br>
  <sub>Fotografía de la pila demo © 悦悦GAKU · disponible en la app mediante <b>File → Load Demo Stack</b>.</sub>
</p>

## 📢 Novedades

> [!NOTE]
> **OpenFocus 2.1.4** incorpora fusión OpenFocus A/B/C acelerada por GPU, vista previa interactiva en vivo, exportación de profundidad 3D y HTML5, máscaras de exclusión por fotograma, exportación de vídeo de pila, OME-TIFF y unión calibrada de microscopía, gestión de color ICC, integración CLI con darktable y pila demo 2K bajo demanda. [Descargar](https://openfocus.top/#download) · [Registro de cambios](../../CHANGELOG.md)

📸 Si publicas imágenes creadas con OpenFocus, agradecemos (de forma opcional) añadir una nota como:

> Created with OpenFocus — https://github.com/Xinzhe99/OpenFocus

<a id="features"></a>
## Características

<table>
<tr>
<td width="46%" valign="middle">

### Fusión rápida y Vista previa en vivo

Ajusta radio, suavizado y calado de OpenFocus A/B/C en tiempo real con comparación dividida antes de renderizar a resolución completa.

[Métodos de fusión →](../../docs/FUSION_METHODS.md)

</td>
<td width="54%">

<a href="../../assets/readme/live-preview.mp4"><picture><source srcset="../../assets/readme/live-preview.gif" type="image/gif"><img src="../../assets/readme/live-preview_poster.jpg" alt="Vista previa en vivo ajustando parámetros de OpenFocus B" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparador deslizante e inspección 1:1

Recorre la pila sobre la curva de nitidez, desliza el divisor A/B entre cualquier fotograma y el resultado, e inspecciona píxeles reales 1:1.

[Manual →](../USER_MANUAL_ES.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Comparador A/B deslizable e inspección 1:1" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparación de métodos

Renderiza métodos clásicos e IA una sola vez y compáralos lado a lado en el mismo recorte. Adopta el mejor resultado o sus parámetros.

[Benchmark →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Comparación lado a lado entre métodos de fusión" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mapa de profundidad, 3D y medidas

Estima profundidad con ocho métodos, calibra Z física, mide perfiles de línea y escalones (CSV) y exporta TIFF float 32-bit, OBJ texturizado, estéreo, mesa giratoria o HTML 3D.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Mapa de profundidad y visor de superficie 3D" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retoque vinculado al origen y Fondo automático

Pinta detalles desde los fotogramas reales con zoom/paneo sincronizado, deshacer por trazo, mapas de nitidez/profundidad, limpieza Auto Background y proyectos reanudables.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Espacio de retoque con lienzo doble y tira de fotogramas" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Máscaras de exclusión y curado de pila

Selecciona rangos y fotograma de referencia de exposición, y pinta máscaras de exclusión por fotograma para omitir zonas no deseadas antes de fusionar.

</td>
<td width="54%">

<a href="../../assets/readme/masks.mp4"><picture><source srcset="../../assets/readme/masks.gif" type="image/gif"><img src="../../assets/readme/masks_poster.jpg" alt="Pincel de máscara de exclusión por fotograma" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Procesamiento por lotes, Cola y Carpeta vigilada

Procesa múltiples carpetas y vídeos a la vez con fusión agrupada por subpilas, Cola de renderizado persistente y revisión en Carpeta vigilada.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Procesamiento por lotes con carpetas y vídeos" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Vídeo de pila, barras de escala y superposiciones

Añade barras de escala calibradas, etiquetas y marcas de agua en vivo, o exporta pilas como MP4/HEVC/ProRes/GIF y TIFF multipágina.

</td>
<td width="54%">

<a href="../../assets/readme/overlays.mp4"><picture><source srcset="../../assets/readme/overlays.gif" type="image/gif"><img src="../../assets/readme/overlays_poster.jpg" alt="Diálogos de barra de escala, marca de agua y vídeo de pila" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Escritorio controlable por agentes

Automatiza la aplicación de escritorio mediante un canal local con token (<code>openfocus ctl</code>) para cargar, configurar, renderizar y capturar.

[Protocolo →](../../docs/AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Agente controlando la GUI mediante openfocus ctl" width="100%" /></picture></a>

</td>
</tr>
</table>

**También incluido:**

- **Microscopía y unión** — pilas Z OME-TIFF de 16 bits, unión calibrada de barridos (TIFF/BigTIFF) y reparación automática de defectos persistentes del sensor. Active las funciones experimentales en los ajustes avanzados para usar la unión de imágenes.
- **RAW y gestión de color** — decodificación RAW/HEIC, demosaico AHD nativo, perfiles ICC de monitor y fusión 16 bits de perfiles mixtos.
- **CLI sin GUI y darktable** — recetas reutilizables, orden por enfoque EXIF, entrada de vídeo, flujo darktable, `--dry-run`, `--resume` y salida JSON.
- **Proyectos y recuperación** — máscaras guardadas, proyectos de retoque reanudables, deshacer/rehacer, recuperación ante fallos y 12 idiomas.

**Métodos y ejecución:**

- **Fusión y alineación** — 7 métodos clásicos estables (OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT), neuronal experimental **StackMFF V4** (`--experimental`), heredados **StackMFF V1–V3** (`--legacy`) y 5 modos de alineación. Ver [métodos de fusión](../../docs/FUSION_METHODS.md).
- **Aceleración** — GPU OpenCL + CPU nativa para métodos clásicos; ONNX Runtime integrado más paquetes opcionales TensorRT, PyTorch CUDA y MPS para modelos neuronales con respaldo automático a CPU. Ver [soporte GPU](../../docs/GPU_SUPPORT.md).
- **Pilas grandes** — decodificación completa independiente del archivo fuente (nunca sustituida por miniaturas), teselado adaptativo e intermedios en disco.

<a id="install"></a>
## ⬇️ Instalación

Descarga OpenFocus para Windows x64, macOS (Apple Silicon / Intel) y Linux x86-64 en la [web de OpenFocus](https://openfocus.top/#download) o en [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Instalación desde terminal en macOS (Apple Silicon / Intel) o Linux (CLI sin GUI):

```bash
curl -fsSL https://openfocus.top/install.sh | sh
```

Instalación en Windows con PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Descargar solo el instalador de Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

Consulta el [manual de usuario](../USER_MANUAL_ES.md#16-troubleshooting) para el primer inicio.

### 🤖 Integración con agentes

La app inicia automáticamente un canal de control local protegido por token. Usa `openfocus ctl` (con `PyQt6` si llamas desde PyPI).

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Spec: [`docs/AGENT_CONTROL_SPEC.md`](../../docs/AGENT_CONTROL_SPEC.md)
- Smoke & sweep: `python tools/agent_gui_smoke.py --launch` · `python tools/agent_action_sweep.py --launch`

### 💻 Uso por línea de comandos

Instala la CLI en Windows, macOS o Linux:

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Limpieza automática de fondo conservando la fusión original y el mapa de datos faltantes:

```bash
openfocus -i ./stack_folder -o ./result/fused.tif --auto-background auto --save-stacked --missing-data-map
```

Las carpetas usan pasos EXIF cuando están disponibles o el orden natural de nombres (`--frame-order name`). Ver [manual CLI](../USER_MANUAL_ES.md#14-command-line-interface).

<a id="community"></a>
## Comunidad y soporte

¿Dudas o sugerencias? Únete a Discord o WeChat (respondemos desde Pekín, UTC+8).

- **Documentación** — [User Manual](../USER_MANUAL_ES.md) · [Changelog](../../CHANGELOG.md) · [Performance](../../docs/PERFORMANCE.md) · [Fusion methods](../../docs/FUSION_METHODS.md) · [Privacy](../../docs/PRIVACY.md)
- **Cita** — [CITATION.cff](../../CITATION.cff) · [Zenodo DOI](https://doi.org/10.5281/zenodo.23050823)
- **Comentarios** — [GitHub Issues](https://github.com/Xinzhe99/OpenFocus/issues)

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

**Apoya a OpenFocus:** Si te resulta útil, puedes invitarnos a un café mediante Alipay o [PayPal](https://paypal.me/XinZEN0602) indicando tu usuario en la nota.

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
## Licencia

OpenFocus — incluyendo la aplicación de escritorio y CLI, **OpenFocus A, B y C**, y los modelos y envoltorios **StackMFF** (V1–V4) — se publica bajo la [Apache License, Version 2.0](../../LICENSE). Consulta [NOTICE](../../NOTICE).

Otros algoritmos de fusión y registro incluidos (Guided Filter, GFG-FGF, DCT, DTCWT y métodos basados en OpenCV) y las dependencias de terceros conservan sus respectivas licencias; consulta [THIRD_PARTY_NOTICES.md](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Desarrollo

Ejecutar desde el repositorio:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Instalar herramientas de desarrollo y ejecutar pruebas:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q --timeout=90 --timeout-method=thread
```

Ejecutor paralelo usado en CI:

```bash
python tools/parallel_tests.py --timeout=180 --timeout-method=thread
```

En entornos sin pantalla usa `QT_QPA_PLATFORM=offscreen`. Los descriptores residen en `core/algorithms.py`, la lógica compartida en `core`/`utils` y la orquestación UI en `controllers`.

- PyInstaller: [docs/BUILD_COMMANDS.md](../../docs/BUILD_COMMANDS.md)
- Contributing: [CONTRIBUTING.md](../../CONTRIBUTING.md) · [Extensibility spec](../../docs/ALGORITHM_EXTENSIBILITY_SPEC.md)

<a id="star-history"></a>
## ⭐ Historial de estrellas

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
