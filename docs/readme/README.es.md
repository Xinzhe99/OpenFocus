<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Cada píxel, desde su fotograma más nítido.</strong></p>

<p align="center">
  Once algoritmos de fusión, cinco opciones de alineación (incluida ninguna) y un espacio de retoque ligado a la fuente para macro, microscopía e imágenes industriales. 16 bits de extremo a extremo, una CLI sin interfaz gráfica y una interfaz en doce idiomas.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Versión"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Estrellas"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Licencia: Apache 2.0 y términos de los modelos"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 para escritorio y CLI">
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
  <img src="../../assets/ui.png" alt="Interfaz de OpenFocus" width="880">
</p>

## 📢 Novedades

> [!NOTE]
> **OpenFocus 2.1.2** añade compatibilidad con vídeos junto a carpetas de pilas en el procesamiento por lotes (escritorio y CLI), diálogos de trabajo maximizables y en pantalla completa con F11 con mapa de profundidad centrado en la vista previa y controles de iluminación desplegables, vistas previas rápidas para pilas grandes con detalle 1:1 bajo demanda, mayor fluidez en Mapa de profundidad, Comparación, Retoque y Vista previa en vivo, decodificación RAW, fusión, alineación y streaming CUDA de StackMFF V4 más rápidos, reparación mejorada de cúmulos de defectos persistentes, soporte para PNG opacos con canal alfa y actualizaciones más pequeñas desde 2.1.1 en Windows, macOS Apple Silicon y Linux x86-64. [Descargar](https://openfocus.top/#download) · [Cambios](../../CHANGELOG.md#212---2026-12-02)

Las versiones anteriores están en el [registro de cambios](../../CHANGELOG.md).

📸 Si publicas imágenes creadas con OpenFocus, considera añadir una nota como:

> Creado con OpenFocus — https://github.com/Xinzhe99/OpenFocus

No es obligatorio, pero se agradece mucho.

<a id="features"></a>
## Funciones

<table>
<tr>
<td width="46%" valign="middle">

### Fusión con IA

StackMFF V4 selecciona o combina en streaming los píxeles más nítidos de origen y estima la profundidad de enfoque. La demostración muestra StackMFF V3.

[Métodos de fusión →](../../docs/FUSION_METHODS.md) · [Banco de pruebas →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 frente al filtro guiado en la misma pila" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparación Wipe (cortina)

Arrastra el divisor para comparar un fotograma de origen con el resultado fusionado.

[Manual →](../USER_MANUAL_ES.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Comparación A/B entre un fotograma y el resultado fusionado" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Comparación de métodos

Compara los métodos lado a lado y reutiliza el resultado o los ajustes que prefieras.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Comparación lado a lado de ocho métodos de fusión" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Mapa de profundidad y 3D

Crea mapas de profundidad con ocho métodos compatibles, calibra Z físico, mide perfiles lineales y alturas de escalón (CSV), exporta mapas PNG a color o TIFF float de 32 bits y superficies 3D OBJ texturizadas.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Mapa de profundidad y superficie 3D de la misma pila" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Retoque ligado a la fuente

Pinta detalles desde los fotogramas de origen sobre el resultado, enmascara zonas por fotograma antes de fusionar y guarda proyectos de retoque reanudables con su historial de deshacer/rehacer. El fondo automático sustituye un fondo apilado irregular por un fotograma real y señala dónde ningún fotograma captó la escena con nitidez.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Espacio de retoque con fotograma de origen y resultado" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Procesamiento por lotes

Procesa varias carpetas de pilas y archivos de vídeo (MP4, AVI, MOV, MKV, WMV, FLV, WebM) a la vez, con fusión agrupada opcional y revisión de llegadas en Carpeta vigilada.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Diálogo de procesamiento por lotes" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Barras de escala para publicación

Añade barras de escala calibradas mediante metadatos TIFF o introducidas manualmente.

[Manual →](../USER_MANUAL_ES.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Diálogo de barra de escala con vista previa" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Etiquetas y leyendas

Añade etiquetas y leyendas con ámbito, intervalo de fotogramas y estilo definidos.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Gestor de etiquetas con vista previa" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Controlable por agentes

Un agente puede controlar la aplicación mediante un canal local protegido por token.

[Protocolo →](../AGENT_CONTROL_SPEC.md) · [Skill →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Un agente controla la interfaz en vivo" width="100%" /></picture></a>

</td>
</tr>
</table>

**También incluye:**

- **Flujo de trabajo** — explorador de pilas, curva de nitidez, zoom a píxel original y lupa, ROI, máscaras de exclusión por fotograma, selección de referencia de exposición, revisión en Carpeta vigilada y ajustes reutilizables.
- **Microscopía** — procesamiento de 16 bits, pilas Z TIFF y OME-TIFF, unión calibrada de escaneos microscópicos (TIFF/BigTIFF), equilibrio de exposición RGB por canal, reparación automática de defectos persistentes, calibración de escala y corrección de polvo.
- **Formatos y color** — gestión de color ICC del monitor, fusión de 16 bits en espacio amplio para perfiles mixtos, pilas PNG RGBA transparentes y opacas, RAW/HEIC, archivos de vídeo y conservación de perfiles ICC.
- **CLI sin interfaz** — carpetas y vídeos por lotes, integración CLI con darktable, recetas reutilizables, ordenación EXIF por paso de enfoque, fondo automático, niveles `--experimental` / `--legacy` y salida JSON.
- **Proyectos y recuperación** — sesiones `.ofproj`, proyectos de retoque reanudables, máscaras de exclusión guardadas, deshacer/rehacer y recuperación tras cierres.
- **Doce idiomas** — detección automática y ampliación mediante archivos `locales/<code>.py`.
- **Memoria** — trabajo acotado por fotogramas/bloques, intermedios en disco y modelos neuronales cargados solo cuando se seleccionan.

OpenFocus A, B y C, Filtro guiado, GFG-FGF, DCT y DTCWT son los métodos de fusión estables. StackMFF V4 requiere **Activar funciones experimentales** en Ajustes avanzados o `--experimental` en la CLI; StackMFF V1/V2/V3 requieren **Habilitar funciones heredadas** o `--legacy`.

StackMFF V1–V4 se ejecutan con ONNX Runtime incluido. **Ajustes → Componentes de aceleración IA** instala TensorRT y PyTorch CUDA en sistemas Windows NVIDIA compatibles, PyTorch CUDA en Linux NVIDIA y PyTorch MPS en Apple Silicon. Con aceleración GPU activa, OpenFocus prueba el motor nativo, luego un acelerador ONNX Runtime y después CPU; el diagnóstico registra el motor utilizado. Consulta [soporte GPU](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Instalación

La [página de descargas de OpenFocus](https://openfocus.top/#download) ofrece la última versión estable de escritorio para Windows, macOS y Linux x86_64. Extrae el archivo de Linux y ejecuta `OpenFocus/OpenFocus`. Para actualizar la aplicación en Linux, descarga la nueva versión manualmente desde la misma página.

Las actualizaciones de escritorio usan el canal estable de forma predeterminada. Para recibir versiones preliminares, activa **Recibir actualizaciones beta** en los ajustes avanzados o en el cuadro de bienvenida. Encontrarás versiones anteriores y preliminares en [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Consulta el [manual](../USER_MANUAL_ES.md) para la instalación y la resolución de problemas.

En macOS con Apple Silicon, el siguiente comando instala la aplicación en `~/Applications`. En Linux, instala la CLI sin interfaz.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run # opcional: vista previa
curl -fsSL https://openfocus.top/install.sh | sh
```

En Windows, ejecuta el instalador desde PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Descarga directa del instalador de Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Integración con agentes

La aplicación de escritorio inicia automáticamente un canal local de agente protegido por token. Usa `openfocus ctl` para enviar comandos tipados o acciones genéricas de interfaz a la ventana en vivo. Los agentes pueden cargar pilas, renderizar, exportar, abrir y rellenar diálogos, responder a selectores de archivos, enviar eventos de ratón y teclado y tomar capturas de pantalla.

- Skill: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Protocolo y referencia de comandos: [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- Ejecutor de extremo a extremo: `python tools/agent_gui_smoke.py --launch`
- Barrido de todas las acciones: `python tools/agent_action_sweep.py --launch`

### 💻 Uso desde la línea de comandos

Instala la CLI sin interfaz por separado con `pip` en Windows, macOS o Linux. Ofrece el mismo flujo de procesamiento sin interfaz gráfica.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

Consulta el [manual de la CLI](../USER_MANUAL_ES.md#14-interfaz-de-línea-de-comandos).

<a id="community"></a>
## Comunidad y soporte

¿Preguntas, ideas o comentarios? Escanea el código QR para unirte a nuestra comunidad de Discord. Respondemos lo antes posible desde Pekín (UTC+8).

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="Código QR de la comunidad OpenFocus en Discord" width="260"></a>

- **Documentación** — [Manual](../USER_MANUAL_ES.md) (doce idiomas) · [Cambios](../../CHANGELOG.md) · [Rendimiento](../PERFORMANCE.md) · [Métodos de fusión](../FUSION_METHODS.md)
- **Citación** — [CITATION.cff](../../CITATION.cff); cada versión se archiva en Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Comentarios** — abre un [issue](https://github.com/Xinzhe99/OpenFocus/issues) para fallos, ideas y mejoras de algoritmos
- **Créditos** — cada algoritmo de fusión y registro conserva su licencia de investigación original; StackMFF V3 está en [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Licencia

La aplicación OpenFocus se distribuye bajo la [licencia Apache, versión 2.0](../../LICENSE). Consulta [NOTICE](../../NOTICE). Los componentes de StackMFF tienen sus propias condiciones de licencia.

Los modelos reentrenados de StackMFF V1 y V2, sus pesos y el código asociado de integración e inferencia se rigen por la [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). Redistribuir estos componentes, incluidas las copias extraídas de OpenFocus, integrarlos en proyectos disponibles fuera de tu organización o usarlos con fines comerciales requiere autorización previa y por escrito del licenciante.

La versión original de StackMFF V3 v2.0 incluida se distribuye bajo licencia MIT. Consulta [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md) para ver la procedencia y las condiciones de licencia completas.

<a id="developing"></a>
## Desarrollo

Ejecutar desde un clon:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Empaquetado con PyInstaller: [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Añadir un algoritmo de fusión o registro: [CONTRIBUTING.md](../../CONTRIBUTING.md).
La [especificación de extensibilidad](../ALGORITHM_EXTENSIBILITY_SPEC.md) define los contratos compartidos de registro, parámetros, ejecución y persistencia.

<a id="star-history"></a>
## ⭐ Historial de estrellas

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
