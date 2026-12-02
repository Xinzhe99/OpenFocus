<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus">
    <img src="../../assets/OpenFocus.png" alt="OpenFocus" width="128">
  </a>
</p>

<h1 align="center">OpenFocus</h1>

<p align="center"><strong>Каждый пиксель — из самого резкого кадра.</strong></p>

<p align="center">
  Одиннадцать алгоритмов объединения, пять вариантов совмещения (включая отсутствие совмещения) и рабочее пространство ретуши с привязкой к исходным кадрам для макро-, микроскопической и промышленной съёмки. 16 бит по всей цепочке, headless-CLI и интерфейс на двенадцати языках.
</p>

<p align="center">
  <a href="https://github.com/Xinzhe99/OpenFocus/releases"><img src="https://img.shields.io/github/v/release/Xinzhe99/OpenFocus?label=release&color=2f81f7" alt="Release"></a>
  <a href="https://github.com/Xinzhe99/OpenFocus/stargazers"><img src="https://img.shields.io/github/stars/Xinzhe99/OpenFocus?color=e3b341" alt="Stars"></a>
  <a href="../../docs/THIRD_PARTY_NOTICES.md"><img src="https://img.shields.io/badge/license-Apache--2.0%20%2B%20model%20terms-3fb950" alt="Лицензия: Apache 2.0 и условия для моделей"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Windows-10%2F11-0078D7?logo=windows&logoColor=white" alt="Windows 10/11">
  <img src="https://img.shields.io/badge/macOS-Apple%20Silicon-000000?logo=apple&logoColor=white" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Linux-x86--64-FCC624?logo=linux&logoColor=black" alt="Linux x86-64 — настольное приложение и CLI">
  <a href="https://pypi.org/project/openfocus/"><img src="https://img.shields.io/badge/PyPI-openfocus-3775A9?logo=pypi&logoColor=white" alt="PyPI"></a>
</p>

<p align="center">
  <a href="#install">Скачать</a> ·
  <a href="../USER_MANUAL_RU.md">Документация</a> ·
  <a href="../../CHANGELOG.md">История изменений</a> ·
  <a href="https://doi.org/10.5281/zenodo.23050823">DOI</a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.es.md">Español</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <strong>Русский</strong> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.pt.md">Português</a> ·
  <a href="README.it.md">Italiano</a> ·
  <a href="README.nl.md">Nederlands</a> ·
  <a href="README.pl.md">Polski</a>
</p>

<p align="center">
  <img src="../../assets/ui.png" alt="Интерфейс OpenFocus" width="880">
</p>

## 📢 Новости

> [!NOTE]
> **OpenFocus 2.1.2** добавляет поддержку видеофайлов наряду с папками стеков в пакетной обработке (в приложении и CLI), разворачиваемые и полноэкранные по F11 рабочие окна с приоритетом области просмотра карты глубины и раскрываемым освещением, ускоренный предпросмотр больших стеков с подгрузкой оригинала 1:1 по запросу, более отзывчивую работу карты глубины, сравнения, ретуши и живого предпросмотра, ускоренное декодирование RAW, слияние, выравнивание и CUDA-стриминг StackMFF V4, улучшенное исправление кластеров постоянных дефектов, корректную обработку непрозрачных PNG с альфа-каналом и более компактные обновления в приложении с версии 2.1.1 на Windows, macOS Apple Silicon и Linux x86-64. [Скачать](https://openfocus.top/#download) · [История изменений](../../CHANGELOG.md#212---2026-12-02)

Предыдущие выпуски — в [истории изменений](../../CHANGELOG.md).

📸 Если вы публикуете изображения, созданные в OpenFocus, по возможности добавьте примечание:

> Создано в OpenFocus — https://openfocus.top

Это не обязательно, но мы будем очень признательны.

<a id="features"></a>
## Возможности

<table>
<tr>
<td width="46%" valign="middle">

### ИИ-объединение

StackMFF V4 в потоковом режиме отбирает или смешивает резкие пиксели исходных кадров и оценивает глубину фокуса. В демонстрации показан StackMFF V3.

[Методы объединения →](../../docs/FUSION_METHODS.md) · [Бенчмарк →](../../tools/synthetic_benchmark.py)

</td>
<td width="54%">

<a href="../../assets/readme/ai.mp4"><picture><source srcset="../../assets/readme/ai.gif" type="image/gif"><img src="../../assets/readme/ai_poster.jpg" alt="StackMFF V3 и Guided Filter на одном стеке" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Сравнение «Шторка»

Сравнивайте исходный кадр и результат объединения с помощью подвижного разделителя.

[Руководство →](../USER_MANUAL_RU.md)

</td>
<td width="54%">

<a href="../../assets/readme/wipe.mp4"><picture><source srcset="../../assets/readme/wipe.gif" type="image/gif"><img src="../../assets/readme/wipe_poster.jpg" alt="Сравнение «Шторка» между исходным кадром и результатом" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Сравнение методов

Сравнивайте методы рядом и используйте выбранный результат или его настройки.

</td>
<td width="54%">

<a href="../../assets/readme/method-comparison.mp4"><picture><source srcset="../../assets/readme/method-comparison.gif" type="image/gif"><img src="../../assets/readme/method-comparison_poster.jpg" alt="Восемь методов объединения рядом" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Карта глубины и 3D

Создавайте карты глубины с помощью восьми методов с поддержкой глубины, калибруйте физическую ось Z, измеряйте профили линий и перепады высот (CSV), экспортируйте цветные PNG и 32-битные float TIFF карты глубины, а также текстурированные 3D-поверхности OBJ.

</td>
<td width="54%">

<a href="../../assets/readme/depth.mp4"><picture><source srcset="../../assets/readme/depth.gif" type="image/gif"><img src="../../assets/readme/depth_poster.jpg" alt="Карта глубины и 3D-поверхность одного стека" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Ретушь с привязкой к источникам

Переносите детали кистью с исходных кадров на результат, задавайте покадровые маски исключения до слияния и сохраняйте возобновляемые проекты ретуши с историей отмены и повтора. Автофон заменяет неровный фон одним реальным кадром и показывает зоны, где ни один кадр не был резким.

</td>
<td width="54%">

<a href="../../assets/readme/retouch.mp4"><picture><source srcset="../../assets/readme/retouch.gif" type="image/gif"><img src="../../assets/readme/retouch_poster.jpg" alt="Рабочее пространство ретуши с исходным кадром и результатом" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Пакетная обработка

Обрабатывайте сразу несколько папок стеков и видеофайлов (MP4, AVI, MOV, MKV, WMV, FLV, WebM) с возможностью группового слияния и проверкой поступлений в отслеживаемой папке.

</td>
<td width="54%">

<a href="../../assets/readme/batch.mp4"><picture><source srcset="../../assets/readme/batch.gif" type="image/gif"><img src="../../assets/readme/batch_poster.jpg" alt="Диалог пакетной обработки" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Масштабные линейки для публикаций

Добавляйте к экспортируемым изображениям масштабные линейки с калибровкой вручную или по метаданным TIFF.

[Руководство →](../USER_MANUAL_RU.md)

</td>
<td width="54%">

<a href="../../assets/readme/scalebar.mp4"><picture><source srcset="../../assets/readme/scalebar.gif" type="image/gif"><img src="../../assets/readme/scalebar_poster.jpg" alt="Диалог масштабной линейки с живым предпросмотром" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Подписи и аннотации

Управляйте подписями и аннотациями с собственными областью действия и стилем.

</td>
<td width="54%">

<a href="../../assets/readme/labels.mp4"><picture><source srcset="../../assets/readme/labels.gif" type="image/gif"><img src="../../assets/readme/labels_poster.jpg" alt="Менеджер подписей с живым предпросмотром" width="100%" /></picture></a>

</td>
</tr>
<tr>
<td width="46%" valign="middle">

### Управление агентом

Управляйте приложением через локальный канал агента, защищённый токеном.

[Протокол →](../AGENT_CONTROL_SPEC.md) · [Навык →](../../skills/openfocus-control/SKILL.md)

</td>
<td width="54%">

<a href="../../assets/readme/agent.mp4"><picture><source srcset="../../assets/readme/agent.gif" type="image/gif"><img src="../../assets/readme/agent_poster.jpg" alt="Агент управляет живым интерфейсом: загрузка, ИИ-рендер, сравнение, ретушь, «Шторка», глубина, подписи" width="100%" /></picture></a>

</td>
</tr>
</table>

**Также в комплекте:**

- **Рабочий процесс** — обзор стека, кривая резкости, просмотр 1:1 и лупа, ROI, покадровые маски исключения, выбор эталона экспозиции, проверка поступлений в отслеживаемой папке и повторно используемые настройки.
- **Микроскопия** — 16-битная обработка, Z-стеки TIFF и OME-TIFF, калиброванная сшивка сканов микроскопа (TIFF/BigTIFF), поканальный баланс экспозиции RGB, автоматическое исправление постоянных дефектов, калибровка масштаба и коррекция пыли.
- **Форматы и цвет** — управление цветом предпросмотра по ICC-профилю монитора, 16-битное слияние смешанных профилей в широком цветовом пространстве, прозрачные и непрозрачные RGBA PNG, RAW/HEIC, видеофайлы и сохранение ICC.
- **Headless-CLI** — пакетная обработка папок и видео, интеграция с darktable, рецепты, сортировка по шагам фокуса EXIF, автофон, режимы `--experimental` / `--legacy` и вывод JSON.
- **Проекты и восстановление** — сеансы `.ofproj`, возобновляемые проекты ретуши, сохранённые маски исключения, отмена/повтор и восстановление после сбоя.
- **Двенадцать языков интерфейса** — автоматическое определение; новые языки добавляются в `locales/<code>.py`.
- **Память** — ограниченная по кадрам и плиткам обработка, дисковые буферы и загрузка нейросетей только при выборе.

OpenFocus A, B и C, Guided Filter, GFG-FGF, DCT и DTCWT — стабильные методы объединения. StackMFF V4 требует включения **Включить экспериментальные функции** в Дополнительных настройках или `--experimental` в CLI; для StackMFF V1/V2/V3 выберите **Включить устаревшие функции** или `--legacy`.

StackMFF V1–V4 работают на встроенном ONNX Runtime. В разделе **Настройки → Компоненты ускорения ИИ** можно установить TensorRT и PyTorch CUDA для совместимых Windows NVIDIA, PyTorch CUDA для Linux NVIDIA и PyTorch MPS для Apple Silicon. При включённом ускорении GPU OpenFocus сначала пробует нативный движок, затем доступный ускоритель ONNX Runtime, затем CPU; используемый движок фиксируется в отчёте диагностики. Подробнее в [поддержке GPU](../GPU_SUPPORT.md).

<a id="install"></a>
## ⬇️ Установка

На [странице загрузки OpenFocus](https://openfocus.top/#download) доступна последняя стабильная версия настольного приложения для Windows, macOS и Linux x86_64. Распакуйте архив для Linux и запустите `OpenFocus/OpenFocus`. В Linux устанавливайте обновления настольного приложения вручную с этой же страницы.

По умолчанию настольное приложение получает стабильные обновления. Чтобы получать предварительные выпуски, включите **Получать бета-обновления** в дополнительных настройках или в окне приветствия. Предыдущие версии и предварительные выпуски доступны на странице [GitHub Releases](https://github.com/Xinzhe99/OpenFocus/releases).

Инструкции по установке и устранению неполадок приведены в [руководстве](../USER_MANUAL_RU.md).

Для настольного приложения в macOS требуется Apple Silicon. Приложение из DMG устанавливается в `/Applications`, а с помощью команды ниже — в `~/Applications`. В Linux эта команда устанавливает CLI без графического интерфейса.

```bash
curl -fsSL https://openfocus.top/install.sh | sh -s -- --dry-run
curl -fsSL https://openfocus.top/install.sh | sh
```

В системе Windows запустите установщик из PowerShell:

```powershell
irm https://openfocus.top/install.ps1 | iex
```

Прямая загрузка установщика Windows:

```powershell
curl.exe -fL https://openfocus.top/download/latest/windows-setup -o OpenFocus-setup.exe
```

### 🤖 Интеграция с агентами

Настольное приложение автоматически запускает локальный канал для агентов,
защищённый токеном. Используйте `openfocus ctl` для типизированных команд или
универсальных действий с интерфейсом работающего окна. Агенты могут загружать
стеки, рендерить, экспортировать, открывать и заполнять диалоги, отвечать на
выбор файлов, отправлять события мыши и клавиатуры и делать снимки экрана.

- Навык: [`skills/openfocus-control/SKILL.md`](../../skills/openfocus-control/SKILL.md)
- Протокол и справочник команд: [`docs/AGENT_CONTROL_SPEC.md`](../AGENT_CONTROL_SPEC.md)
- Сквозной раннер: `python tools/agent_gui_smoke.py --launch`
- Обход всех действий: `python tools/agent_action_sweep.py --launch`

### 💻 Использование командной строки

Отдельный пакет CLI можно установить с помощью `pip` в Windows, macOS и Linux. Он обеспечивает тот же процесс обработки без графического интерфейса.

```bash
pip install openfocus
openfocus -i ./stack_folder -o ./result/fused.png
```

См. [руководство по CLI](../USER_MANUAL_RU.md#14-интерфейс-командной-строки).

<a id="community"></a>
## Сообщество и поддержка

Есть вопросы, идеи или отзывы? Отсканируйте QR-код, чтобы присоединиться к нашему сообществу в Discord. Мы отвечаем как можно скорее по пекинскому времени (UTC+8).

<a href="https://account.openfocus.top/v1/qr/discord"><img src="https://account.openfocus.top/v1/qr/discord" alt="QR-код сообщества OpenFocus в Discord" width="260"></a>

- **Документация** — [руководство пользователя](../USER_MANUAL_RU.md) (двенадцать языков) · [история изменений](../../CHANGELOG.md) · [производительность](../PERFORMANCE.md) · [методы объединения](../FUSION_METHODS.md)
- **Цитирование** — [CITATION.cff](../../CITATION.cff); каждый выпуск архивируется на Zenodo ([DOI](https://doi.org/10.5281/zenodo.23050823))
- **Обратная связь** — [issue](https://github.com/Xinzhe99/OpenFocus/issues) для ошибок, идей и работы над алгоритмами
- **Благодарности** — каждый алгоритм объединения и совмещения сохраняет свою исходную исследовательскую лицензию; StackMFF V3 живёт в [Xinzhe99/StackMFF-V3](https://github.com/Xinzhe99/StackMFF-V3)

<a id="license"></a>
## Лицензия

Приложение OpenFocus распространяется по [лицензии Apache, версия 2.0](../../LICENSE). См. [NOTICE](../../NOTICE). Для компонентов StackMFF действуют отдельные условия лицензирования.

Переобученные модели StackMFF V1 и V2, их веса и связанный код обёрток и инференса распространяются по [StackMFF V3 License 1.0](../../docs/THIRD_PARTY_NOTICES.md#stackmff-v3-license-10-retrained-v1v2-derivatives). Для повторного распространения этих компонентов, включая извлечённые из OpenFocus копии, включения в проекты, доступные за пределами вашей организации, и коммерческого использования требуется предварительное письменное разрешение лицензиара.

Включённая оригинальная версия StackMFF V3 v2.0 распространяется по лицензии MIT. Сведения о происхождении и полные условия лицензирования приведены в [THIRD_PARTY_NOTICES](../../docs/THIRD_PARTY_NOTICES.md).

<a id="developing"></a>
## Разработка

Запуск из репозитория:

```bash
conda create -n openfocus python=3.12
conda activate openfocus
pip install -r requirements.txt
python main.py
```

Упаковка через PyInstaller: [docs/BUILD_COMMANDS.md](../BUILD_COMMANDS.md).

Добавление алгоритма объединения или совмещения: [CONTRIBUTING.md](../../CONTRIBUTING.md).
[Спецификация расширяемости](../ALGORITHM_EXTENSIBILITY_SPEC.md) определяет общие
контракты совмещения, параметров, выполнения и сохранения.

<a id="star-history"></a>
## ⭐ История звёзд

[![Star History Chart](https://api.star-history.com/svg?repos=Xinzhe99/OpenFocus&type=Date)](https://star-history.com/#Xinzhe99/OpenFocus&Date)
