"""Curated in-app release summaries, translated before a release is published.

Keep each version's twelve bodies together. The release workflow refuses an
incomplete entry; the same catalog supplies offline notes in desktop bundles.
Older GitHub releases without translations keep their original source text.
"""
import re

LANGUAGES = ("en", "zh", "ja", "es", "de", "fr", "ru", "ko", "pt", "it", "nl", "pl")

RELEASE_NOTES = {
    "2.2.3": {
        "en": """- Multi-instance desktop windows: open independent windows via File → New Window (`Ctrl+Shift+N`), `--new-window`, or clicking the app icon while another window is busy, backed by isolated OS-locked crash recovery, session-only secondary queues, and cross-process resource leases.
- Batch per-stack frame range & head/tail trim: configure fixed frame ranges or head/tail trims per stack in Batch Processing with a resizable sharpness-curve preview dialog, dual-handle range slider, sample-stack switcher, and pre-decode slicing across folder, Linear DNG, OME-TIFF, and video stacks.
- Instant registered stack scrubbing & Ctrl+Wheel thumbnail zoom: scrub aligned and `Align & Crop` stacks flicker-free at ~2.2 ms/frame (34.6× faster, 37% lower peak RAM), resize source thumbnails (`24–160 px`) with `Ctrl+Wheel` (`⌘+Wheel` on macOS), and preview frames live while drag-selecting rows.
- Full batch output retention & align-only exposure matching: disk-backed batch outputs and batch-aligned stacks are no longer truncated at 20 items in the Output list, and Match exposure / Inter-frame RGB balancing now apply lazily across align-only, `Align & Crop`, Batch, Watch Folder, and Render Queue outputs.
- Network, export, streaming & UI reliability fixes: added dual-stack IPv6-to-IPv4 HTTPS fallback and update-check error logging, fixed menu-triggered stack exports, scale bars, watermarks, labels, and `.ofproj` alignment ROI persistence, resolved streaming align+fuse depth/lease/CLI regressions, and fixed 30+ UI, dialog, control-channel, Retouch, Depth Map, recovery, Gallery Hub, and settings issues.
- Time-Series Fused vs. Unfused Comparison Video tool: generate side-by-side and split comparison videos comparing fused focus-stacked outputs against unfused source frames across time-series sequences.
- OpenFocus B/A 4-edge border sharpness fix: eliminated border blur along all four edges in OpenFocus B/A streaming GPU align+fuse when frames shift or scale under focus breathing.
- 3D surface reconstruction & interactive 3D viewer overhaul: added confidence-aware depth despiking and multi-scale macro surface smoothing, and overhauled the HTML5 WebGL and desktop 3D viewers with live 60 fps smoothing, surface approximation LOD, View/File tabs, toggleable bounding box, dark studio background, and multi-format 3D export.
- Incremental in-app updates: eligible 2.1.8–2.2.2 installations across Windows x64, macOS Apple silicon, macOS Intel, and Linux x86-64 receive a smaller delta download.""",
        "zh": """- 多实例桌面窗口：支持通过「文件 → 新建窗口（`Ctrl+Shift+N`）」、`--new-window` 或再次点击应用图标打开独立桌面窗口，多工程可与渲染/批处理并行工作；内置隔离的操作系统锁崩溃恢复、独立会话渲染队列与跨进程重任务资源租约。
- 批处理单栈帧范围与首尾裁切（含交互预览）：在批处理中支持固定帧范围与首尾裁切，提供可缩放的清晰度曲线预览弹窗、双滑块范围选择、样例栈切换，以及文件夹、Linear DNG、OME-TIFF 与视频栈的解码前切片。
- 配准栈无闪烁瞬时拖动与 `Ctrl+滚轮` 缩略图缩放：配准栈与「对齐并裁切」栈拖动提速至约 2.2 ms/帧（提速 34.6×、峰值内存降 37%）且不再闪烁加载提示；源列表支持 `Ctrl+滚轮`（macOS 为 `⌘+滚轮`）在 `24–160 px` 间无级缩放缩略图，拖选行时左侧画布实时跟随预览。
- 批处理输出完整保留与仅对齐曝光匹配：磁盘批处理结果与批量配准栈在输出列表中不再受 20 条历史上限截断；「匹配曝光」与「帧间 RGB 均衡」现已完整支持仅对齐、对齐并裁切、批处理、监控文件夹与渲染队列。
- 网络、导出、流式管线与界面可靠性修复：新增双栈 IPv6 回退 IPv4 与更新检查错误日志；修复菜单触发栈导出、比例尺、水印、帧标签与工程对齐区域持久化；修复流式对齐融合深度图、租约计数与 CLI 回归，并修复 30 余项 UI、弹窗、控制通道、局部修图、深度图、崩溃恢复、图库与设置问题。
- 时序融合/未融合对比视频工具：支持生成时序序列的融合结果与未融合源帧并排/分屏对比视频。
- OpenFocus B/A 呼吸效应四边边缘清晰度修复：消除 OpenFocus B/A 流式 GPU 对齐融合在镜头呼吸效应导致平移或缩放时的四边模糊问题。
- 3D 表面重建与交互式 3D 查看器全面升级：新增基于置信度的 3D 深度去噪尖刺抑制与多尺度微距表面平滑，重构 HTML5 WebGL 与桌面端 3D 查看器，支持 60 fps 实时平滑、表面近似 LOD、视图/文件标签页、可切换包围盒、深色影棚背景与多格式 3D 导出。
- 应用内增量更新：Windows x64、Apple 芯片 Mac、Intel Mac 与 Linux x86-64 上的 2.1.8–2.2.2 均可下载更小的增量更新包。""",
        "ja": """- マルチインスタンスデスクトップウィンドウ：「ファイル → 新しいウィンドウ（`Ctrl+Shift+N`）」、`--new-window`、または別ウィンドウが作業中でもアイコン起動で独立ウィンドウを開けます。OS ロック付きクラッシュ復旧、セッション限定キュー、プロセス間リソースリースを備えています。
- バッチごとのフレーム範囲指定・前後トリムと対話プレビュー：バッチ処理で固定フレーム範囲や前後トリムを設定でき、鮮鋭度カーブとデュアルスライダーを備えたサイズ変更可能なプレビューダイアログや、フォルダ・Linear DNG・OME-TIFF・動画のデコード前スライスに対応しました。
- 位置合わせ済みスタックの瞬時スクラブと `Ctrl+ホイール` サムネイル拡大縮小：位置合わせおよび「位置合わせ＆トリミング」スタックをちらつきなく約 2.2 ms/フレーム（34.6× 高速・ピークメモリ 37% 削減）で操作でき、ソース一覧のサムネイルを `24–160 px` で拡大縮小・ドラッグ選択中のリアルタイムプレビューが可能です。
- バッチ出力の全件保持と位置合わせのみの露出マッチング：ディスク保存のバッチ出力およびバッチ位置合わせスタックが出力リストの 20 件上限で切り捨てられなくなり、露出マッチングとフレーム間 RGB バランスが位置合わせのみ・位置合わせ＆トリミング・バッチ・監視フォルダ・レンダーキューで機能します。
- ネットワーク・書き出し・ストリーミング・UI の信頼性修正：デュアルスタック IPv6→IPv4 フォールバックと更新確認エラー記録を追加し、メニュー経由のスタック書き出し・スケールバー・透かし・ラベル・`.ofproj` 位置合わせ ROI 保存、ストリーミング深度/リース/CLI 回帰、30 件以上の UI・ダイアログ・制御チャネル・レタッチ・深度マップ・復旧・ギャラリー・設定の不具合を修正しました。
- 時系列 融合／未融合 比較動画ツール：時系列シーケンス全体で深度合成済み出力と未合成ソースフレームを並置・分割比較する動画を作成できます。
- OpenFocus B/A フォーカスブリージング時の 4 辺境界鮮鋭度修正：フォーカスブリージングによる移動・拡大縮小時に OpenFocus B/A ストリーミング GPU 位置合わせ＋融合の 4 辺に生じるぼけを解消しました。
- 3D サーフェス再構成と対話型 3D ビューア刷新：信頼度ベースの深度スパイク除去とマルチスケールマクロ表面平滑化を追加し、HTML5 WebGL およびデスクトップ 3D ビューアを刷新して 60 fps ライブ平滑化、サーフェス近似 LOD、表示／ファイルタブ、バウンディングボックス、ダークスタジオ背景、複数形式の 3D 書き出しに対応しました。
- アプリ内差分更新：Windows x64・Apple シリコン Mac・Intel Mac・Linux x86-64 の 2.1.8–2.2.2 はより小さな差分更新を利用できます。""",
        "es": """- Ventanas de escritorio multiinstancia: abre ventanas independientes con Archivo → Nueva ventana (`Ctrl+Shift+N`), `--new-window` o al iniciar la app mientras otra ventana trabaja, con recuperación aislada bloqueada por el SO, colas secundarias por sesión y cuotas de recursos entre procesos.
- Rango de fotogramas y recorte inicial/final por pila en Lotes: configura rangos fijos o recortes de extremos en Procesamiento por lotes con diálogo de vista previa redimensionable con curva de nitidez, deslizador doble, selector de pilas de muestra y recorte previo a la decodificación en carpetas, Linear DNG, OME-TIFF y vídeo.
- Desplazamiento instantáneo sin parpadeo y zoom de miniaturas con `Ctrl+Rueda`: recorre pilas alineadas y `Align & Crop` a ~2.2 ms/fotograma (34.6× más rápido y 37% menos RAM pico), ajusta miniaturas de origen (`24–160 px`) con `Ctrl+Rueda` (`⌘+Rueda` en macOS) y previsualiza en vivo al arrastrar para seleccionar.
- Retención completa de salidas por lotes y coincidencia de exposición en solo-alineación: las salidas por lotes ya no se truncan a 20 elementos en la lista de salidas, y Coincidir exposición / Equilibrio RGB entre fotogramas ahora se aplican en solo-alineación, `Align & Crop`, Lotes, Carpeta vigilada y Cola de render.
- Correcciones de red, exportación, streaming e interfaz: respaldo HTTPS dual-stack IPv6 a IPv4 con registro de errores de actualización, correcciones en exportaciones de pilas desde menús, barras de escala, marcas de agua, etiquetas y persistencia de ROI en `.ofproj`, regresiones de profundidad/cuotas/CLI en streaming y más de 30 correcciones en UI, diálogos, canal de control, Retoque, Mapa de profundidad, recuperación, Galería y ajustes.
- Herramienta de vídeo comparativo de series temporales (fusionado vs. sin fusionar): genera vídeos lado a lado o divididos comparando resultados apilados frente a fotogramas originales en secuencias temporales.
- Corrección de nitidez en los 4 bordes de OpenFocus B/A con respiración de enfoque: se eliminó el desenfoque en los cuatro bordes durante la alineación+fusión GPU en streaming cuando los fotogramas se desplazan o escalan.
- Reconstrucción de superficies 3D y renovación del visor 3D interactivo: se añadió eliminación de picos de profundidad basada en confianza y suavizado macro multiescala, además de renovar los visores 3D HTML5 WebGL y de escritorio con suavizado en vivo a 60 fps, LOD de aproximación de superficie, pestañas Vista/Archivo, caja delimitadora, fondo oscuro de estudio y exportación 3D multiformato.
- Actualizaciones incrementales: las instalaciones 2.1.8–2.2.2 elegibles en Windows x64, macOS Apple Silicon, macOS Intel y Linux x86-64 reciben una descarga delta más pequeña.""",
        "de": """- Multi-Instanz-Desktopfenster: Öffnen Sie unabhängige Fenster über Datei → Neues Fenster (`Ctrl+Shift+N`), `--new-window` oder App-Start, während ein anderes Fenster arbeitet – mit isolierter OS-gesperrter Absturzwiederherstellung, sitzungsbezogener Sekundär-Warteschlange und prozessübergreifenden Ressourcen-Leases.
- Bildbereich & Anfangs-/Endzuschnitt pro Stapel in der Stapelverarbeitung: Legen Sie feste Bildbereiche oder Zuschnitte fest – mit skalierbarem Vorschau-Dialog inkl. Schärfekurve, Doppelregler, Beispielstapel-Auswahl und Vorab-Slicing vor dem Dekodieren für Ordner, Linear DNG, OME-TIFF und Videos.
- Sofortiges flimmerfreies Scrubbing & `Ctrl+Mausrad`-Miniaturzoom: Durchlaufen Sie ausgerichtete und `Align & Crop`-Stapel mit ~2.2 ms/Bild (34.6× schneller, 37% weniger RAM-Spitze), skalieren Sie Quell-Miniaturen (`24–160 px`) per `Ctrl+Mausrad` (`⌘+Mausrad` unter macOS) und sehen Sie Live-Vorschauen beim Ziehen-Auswählen.
- Vollständige Batch-Ausgabeliste & Belichtungsanpassung bei Nur-Ausrichtung: Datenträgerbasierte Batch-Ausgaben werden in der Ausgabeliste nicht mehr bei 20 Einträgen abgeschnitten; Belichtungsanpassung und Inter-Frame-RGB-Ausgleich greifen nun auch bei Nur-Ausrichtung, `Align & Crop`, Batch, überwachtem Ordner und Render-Warteschlange.
- Netzwerk-, Export-, Streaming- & UI-Korrekturen: Dual-Stack-IPv6-zu-IPv4-HTTPS-Fallback mit Fehlerprotokollierung bei Update-Prüfungen, Fixes für Menü-Stapelexporte, Maßstabsbalken, Wasserzeichen, Beschriftungen und `.ofproj`-Ausrichtungs-ROI, Streaming-Tiefen-/Lease-/CLI-Fixes sowie über 30 Korrekturen in UI, Dialogen, Steuerkanal, Retusche, Tiefenkarte, Wiederherstellung, Galerie und Einstellungen.
- Zeitreihen-Vergleichsvideo-Werkzeug (Fusioniert vs. Unfusioniert): Erstellt Nebeneinander- und Split-Vergleichsvideos aus gestapelten Ergebnissen und ungestapelten Quellbildern über Zeitreihen hinweg.
- Schärfekorrektur an allen 4 Rändern für OpenFocus B/A bei Fokus-Breathing: Beseitigt Randunschärfe entlang aller vier Kanten beim Streaming-GPU-Align+Fuse unter Fokus-Breathing-Verschiebung oder -Skalierung.
- 3D-Oberflächenrekonstruktion & runderneuerter interaktiver 3D-Viewer: Konfidenzbasierte Tiefen-Ausreißerunterdrückung und mehrskalige Makro-Oberflächenglättung sowie überarbeitete HTML5-WebGL- und Desktop-3D-Viewer mit Live-60-fps-Glättung, Oberflächen-Approximations-LOD, Ansicht/Datei-Tabs, umschaltbarer Bounding Box, dunklem Studio-Hintergrund und Multiformat-3D-Export.
- Inkrementelle In-App-Updates: Berechtigte 2.1.8–2.2.2-Installationen unter Windows x64, macOS Apple Silicon, macOS Intel und Linux x86-64 erhalten einen kleineren Delta-Download.""",
        "fr": """- Fenêtres de bureau multi-instances : ouvrez des fenêtres indépendantes via Fichier → Nouvelle fenêtre (`Ctrl+Shift+N`), `--new-window` ou en relançant l'application pendant qu'une autre fenêtre travaille, avec récupération après plantage verrouillée par l'OS, file secondaire par session et baux de ressources inter-processus.
- Plage d'images et rognage début/fin par pile en traitement par lots : définissez une plage fixe ou un rognage aux extrémités avec une fenêtre d'aperçu redimensionnable dotée d'une courbe de netteté, d'un curseur double, d'un sélecteur de pile témoin et d'un découpage avant décodage pour dossiers, Linear DNG, OME-TIFF et vidéos.
- Défilement instantané sans scintillement et zoom des vignettes (`Ctrl+Molette`) : parcourez les piles alignées et `Align & Crop` à ~2.2 ms/image (34.6× plus rapide, -37% de RAM max), redimensionnez les vignettes sources (`24–160 px`) avec `Ctrl+Molette` (`⌘+Molette` sur macOS) et prévisualisez en direct lors d'une sélection par glisser.
- Conservation complète des sorties par lots et harmonisation d'exposition en alignement seul : les sorties par lots ne sont plus tronquées à 20 entrées dans la liste des sorties, et l'harmonisation d'exposition / l'équilibrage RVB inter-images s'appliquent désormais à l'alignement seul, `Align & Crop`, Lots, Dossier surveillé et File de rendu.
- Correctifs réseau, export, streaming et interface : repli HTTPS dual-stack IPv6 vers IPv4 avec journalisation des erreurs de mise à jour, correctifs d'exports de piles depuis les menus, barres d'échelle, filigranes, étiquettes et persistance de ROI dans `.ofproj`, régressions profondeur/baux/CLI du streaming et plus de 30 correctifs UI, dialogues, canal de contrôle, Retouche, Carte de profondeur, récupération, Galerie et paramètres.
- Outil de vidéo comparative chronologique (fusionné vs non fusionné) : génère des vidéos côte à côte ou partagées comparant les rendus empilés aux images sources sur des séquences temporelles.
- Correction de la netteté sur les 4 bords dans OpenFocus B/A avec focus breathing : suppression du flou sur les quatre bordures en alignement+fusion GPU streaming lorsque les images se décalent ou changent d'échelle.
- Reconstruction de surface 3D et refonte de la visionneuse 3D interactive : ajout de la suppression des pics de profondeur basée sur la confiance et du lissage macro multi-échelle, ainsi qu'une refonte des visionneuses 3D HTML5 WebGL et bureau avec lissage en direct à 60 ips, LOD d'approximation de surface, onglets Vue/Fichier, boîte englobante, fond sombre de studio et export 3D multiformat.
- Mises à jour incrémentielles : les installations 2.1.8–2.2.2 éligibles sous Windows x64, macOS Apple Silicon, macOS Intel et Linux x86-64 reçoivent un téléchargement delta réduit.""",
        "ru": """- Многооконный режим рабочего стола: открывайте независимые окна через Файл → Новое окно (`Ctrl+Shift+N`), `--new-window` или повторный запуск приложения во время работы другого окна — с изолированным восстановлением под блокировкой ОС, сессионной очередью и межпроцессным распределением ресурсов.
- Диапазон кадров и обрезка начала/конца в пакетной обработке: задавайте фиксированный диапазон или обрезку краёв для каждого стека с изменяемым диалогом предпросмотра с кривой резкости, двойным ползунком, переключением образцовых стеков и срезом до декодирования для папок, Linear DNG, OME-TIFF и видео.
- Мгновенная прокрутка выровненных стеков и зум миниатюр `Ctrl+Колесо`: прокручивайте выровненные стеки и `Align & Crop` без мерцания за ~2.2 мс/кадр (в 34.6× быстрее, на 37% меньше пиковой ОЗУ), масштабируйте миниатюры (`24–160 px`) через `Ctrl+Колесо` (`⌘+Колесо` на macOS) и смотрите живой предпросмотр при выделении протягиванием.
- Полное сохранение пакетных результатов и выравнивание экспозиции при одном выравнивании: пакетные выходы больше не обрезаются лимитом в 20 записей в списке результатов, а согласование экспозиции и межкадровый баланс RGB работают в режимах «только выравнивание», `Align & Crop`, пакетной обработке, папке наблюдения и очереди рендера.
- Исправления сети, экспорта, потокового конвейера и UI: добавлен откат HTTPS с IPv6 на IPv4 и логирование ошибок проверки обновлений, исправлены экспорты стеков из меню, масштабные линейки, водяные знаки, подписи и сохранение ROI в `.ofproj`, регрессии глубины/лизов/CLI потокового выравнивания+слияния и более 30 ошибок в интерфейсе, диалогах, канале управления, ретуши, карте глубины, восстановлении, галерее и настройках.
- Инструмент сравнительного видео временных рядов (сведённые и исходные кадры): создаёт видео бок о бок или с разделением экрана для сравнения результатов стекинга с несведёнными кадрами.
- Исправление резкости по всем 4 краям в OpenFocus B/A при дыхании фокуса: устранено размытие вдоль всех четырёх границ в потоковом GPU-выравнивании+слиянии при сдвиге или масштабировании кадров.
- Реконструкция 3D-поверхности и обновлённый интерактивный 3D-просмотрщик: добавлены подавление выбросов глубины с учётом достоверности и многомасштабное макросглаживание, а HTML5 WebGL и настольный 3D-просмотрщики переработаны с живым сглаживанием 60 к/с, LOD аппроксимации поверхности, вкладками Вид/Файл, ограничивающим параллелепипедом, тёмным студийным фоном и экспортом 3D в разные форматы.
- Инкрементальные обновления: установки 2.1.8–2.2.2 на Windows x64, macOS Apple Silicon, macOS Intel и Linux x86-64 получают уменьшенный дельта-пакет.""",
        "ko": """- 멀티 인스턴스 데스크톱 창: 파일 → 새 창(`Ctrl+Shift+N`), `--new-window` 또는 다른 창이 작업 중일 때 앱 아이콘 실행으로 독립 창을 열 수 있으며, OS 잠금 기반 격리 충돌 복구, 세션 전용 보조 큐, 프로세스 간 리소스 리스를 지원합니다.
- 배치 스택별 프레임 범위 및 앞/뒤 자르기와 대화형 미리보기: 배치 처리에서 고정 프레임 범위 또는 앞/뒤 자르기를 설정할 수 있으며, 선명도 곡선·이중 핸들 슬라이더·샘플 스택 전환을 갖춘 크기 조절 가능 미리보기 창과 폴더·Linear DNG·OME-TIFF·동영상 디코딩 전 슬라이싱을 지원합니다.
- 즉시 무깜빡임 정합 스택 스크러빙 및 `Ctrl+휠` 썸네일 확대/축소: 정합 및 `Align & Crop` 스택을 약 2.2 ms/프레임(34.6× 고속, 최대 RAM 37% 절감)으로 깜빡임 없이 탐색하고, `Ctrl+휠`(macOS `⌘+휠`)로 소스 썸네일(`24–160 px`) 크기를 조절하며 드래그 선택 중 실시간 미리보기를 확인할 수 있습니다.
- 배치 출력 전체 유지 및 정렬 전용 노출 매칭: 디스크 기반 배치 출력과 배치 정렬 스택이 출력 목록의 20개 제한으로 잘리지 않으며, 노출 일치 및 프레임 간 RGB 균형이 정렬 전용·`Align & Crop`·배치·감시 폴더·렌더 큐에 모두 적용됩니다.
- 네트워크·내보내기·스트리밍·UI 안정성 수정: 듀얼 스택 IPv6→IPv4 HTTPS 폴백 및 업데이트 확인 오류 로깅을 추가하고, 메뉴 스택 내보내기·스케일 바·워터마크·라벨·`.ofproj` 정렬 ROI 저장, 스트리밍 깊이/리스/CLI 회귀 및 30건 이상의 UI·대화상자·제어 채널·리터치·깊이 맵·복구·갤러리·설정 오류를 수정했습니다.
- 시계열 합성/비합성 비교 동영상 도구: 시계열 시퀀스에서 초점 합성 결과와 원본 프레임을 나란히 또는 분할 화면으로 비교하는 동영상을 생성합니다.
- 초점 브리딩 시 OpenFocus B/A 4면 가장자리 선명도 수정: 프레임 이동·배율 변화가 발생하는 OpenFocus B/A 스트리밍 GPU 정합+합성에서 네 가장자리 흐림 현상을 제거했습니다.
- 3D 표면 재구성 및 대화형 3D 뷰어 전면 개편: 신뢰도 기반 깊이 스파이크 제거와 다중 스케일 매크로 표면 스무딩을 추가하고, HTML5 WebGL 및 데스크톱 3D 뷰어를 개편하여 실시간 60 fps 스무딩, 표면 근사 LOD, 보기/파일 탭, 바운딩 박스, 다크 스튜디오 배경 및 다중 포맷 3D 내보내기를 지원합니다.
- 앱 내 증분 업데이트: Windows x64, macOS Apple Silicon, macOS Intel, Linux x86-64의 2.1.8–2.2.2 설치는 더 작은 델타 업데이트를 내려받습니다.""",
        "pt": """- Janelas de desktop multi-instância: abra janelas independentes por Arquivo → Nova janela (`Ctrl+Shift+N`), `--new-window` ou abrindo o app enquanto outra janela trabalha, com recuperação isolada bloqueada pelo SO, fila secundária por sessão e concessões de recursos entre processos.
- Intervalo de quadros e corte de início/fim por pilha em Lote: defina intervalos fixos ou cortes nas extremidades no Processamento em lote com prévia redimensionável com curva de nitidez, controle deslizante duplo, troca de pilhas de amostra e corte antes da decodificação para pastas, Linear DNG, OME-TIFF e vídeos.
- Navegação instantânea sem cintilação e zoom de miniaturas com `Ctrl+Roda`: percorra pilhas alinhadas e `Align & Crop` a ~2.2 ms/quadro (34.6× mais rápido, 37% menos pico de RAM), redimensione miniaturas de origem (`24–160 px`) com `Ctrl+Roda` (`⌘+Roda` no macOS) e visualize ao vivo ao arrastar para selecionar.
- Retenção completa de saídas em lote e correspondência de exposição em apenas alinhar: saídas em lote não são mais cortadas no limite de 20 itens da lista de saídas, e Correspondência de exposição / Balanceamento RGB entre quadros agora se aplicam a apenas alinhar, `Align & Crop`, Lote, Pasta monitorada e Fila de render.
- Correções de rede, exportação, streaming e interface: fallback HTTPS dual-stack IPv6 para IPv4 com registro de erros de atualização, correções em exportações de pilha por menu, barras de escala, marcas d'água, rótulos e persistência de ROI em `.ofproj`, regressões de profundidade/concessões/CLI em streaming e mais de 30 correções em UI, diálogos, canal de controle, Retoque, Mapa de profundidade, recuperação, Galeria e configurações.
- Ferramenta de vídeo comparativo de séries temporais (fundido vs. não fundido): cria vídeos lado a lado ou divididos comparando saídas empilhadas com quadros originais em sequências temporais.
- Correção de nitidez nas 4 bordas do OpenFocus B/A sob focus breathing: eliminou o desfoque ao longo das quatro bordas no alinhamento+fusão GPU em streaming quando há deslocamento ou escala de quadros.
- Reconstrução de superfície 3D e novo visualizador 3D interativo: adição de remoção de picos de profundidade baseada em confiança e suavização macro multiescala, além da reformulação dos visualizadores 3D HTML5 WebGL e desktop com suavização ao vivo a 60 fps, LOD de aproximação de superfície, abas Visualizar/Arquivo, caixa delimitadora, fundo escuro de estúdio e exportação 3D em múltiplos formatos.
- Atualizações incrementais: instalações 2.1.8–2.2.2 elegíveis no Windows x64, macOS Apple Silicon, macOS Intel e Linux x86-64 recebem um download delta menor.""",
        "it": """- Finestre desktop multi-istanza: apri finestre indipendenti tramite File → Nuova finestra (`Ctrl+Shift+N`), `--new-window` o avviando l'app mentre un'altra finestra è occupata, con ripristino isolato bloccato dal SO, coda secondaria di sessione e quote risorse tra processi.
- Intervallo fotogrammi e taglio iniziale/finale per stack in Batch: imposta intervalli fissi o tagli agli estremi in Elaborazione batch con dialogo di anteprima ridimensionabile dotato di curva di nitidezza, cursore doppio, selettore di stack campione e taglio prima della decodifica per cartelle, Linear DNG, OME-TIFF e video.
- Scorrimento istantaneo senza sfarfallio e zoom miniature con `Ctrl+Rotella`: scorri stack allineati e `Align & Crop` a ~2.2 ms/fotogramma (34.6× più veloce, -37% RAM di picco), ridimensiona le miniature sorgente (`24–160 px`) con `Ctrl+Rotella` (`⌘+Rotella` su macOS) e visualizza l'anteprima dal vivo durante la selezione a trascinamento.
- Conservazione completa degli output batch e corrispondenza esposizione per solo allineamento: gli output batch su disco non vengono più troncati a 20 voci nell'elenco output, e Corrispondenza esposizione / Bilanciamento RGB inter-fotogramma ora valgono anche per solo allineamento, `Align & Crop`, Batch, Cartella monitorata e Coda di rendering.
- Correzioni di rete, esportazione, streaming e interfaccia: fallback HTTPS dual-stack IPv6→IPv4 con registrazione errori di aggiornamento, correzioni a esportazioni stack da menu, barre di scala, filigrane, etichette e salvataggio ROI in `.ofproj`, regressioni di profondità/quote/CLI in streaming e oltre 30 correzioni in UI, finestre di dialogo, canale di controllo, Ritocco, Mappa di profondità, ripristino, Galleria e impostazioni.
- Strumento video comparativo per serie temporali (fuso vs. non fuso): genera video affiancati o divisi per confrontare i risultati impilati con i fotogrammi sorgente lungo sequenze temporali.
- Correzione della nitidezza sui 4 bordi in OpenFocus B/A con focus breathing: eliminata la sfocatura lungo tutti e quattro i bordi nell'allineamento+fusione GPU in streaming in presenza di spostamento o ridimensionamento.
- Ricostruzione di superfici 3D e nuovo visualizzatore 3D interattivo: aggiunta la rimozione dei picchi di profondità basata sulla confidenza e la levigatura macro multiscala, con visualizzatori 3D HTML5 WebGL e desktop rinnovati dotati di levigatura live a 60 fps, LOD di approssimazione della superficie, schede Vista/File, bounding box, sfondo studio scuro ed esportazione 3D multiformato.
- Aggiornamenti incrementali: le installazioni 2.1.8–2.2.2 idonee su Windows x64, macOS Apple Silicon, macOS Intel e Linux x86-64 ricevono un download delta ridotto.""",
        "nl": """- Multi-instantie desktopvensters: open onafhankelijke vensters via Bestand → Nieuw venster (`Ctrl+Shift+N`), `--new-window` of het opnieuw starten van de app terwijl een ander venster bezig is, met geïsoleerd OS-vergrendeld crashherstel, sessiewachtrij en procesoverschrijdende resource-leases.
- Framebereik en begin-/eindinkorting per stapel in Batch: stel vaste framebereiken of inkorting aan begin/einde in bij Batchverwerking met een schaalbaar voorbeeldvenster met scherptecurve, dubbele schuifregelaar, voorbeeldstapelkiezer en vooraf bijsnijden vóór decodering voor mappen, Linear DNG, OME-TIFF en video's.
- Direct flikkervrij scrollen door uitgelijnde stapels en `Ctrl+Wiel` miniatuurzoom: blader door uitgelijnde en `Align & Crop`-stapels met ~2.2 ms/frame (34.6× sneller, 37% minder piek-RAM), pas bronminiaturen (`24–160 px`) aan met `Ctrl+Wiel` (`⌘+Wiel` op macOS) en bekijk frames live tijdens sleepselectie.
- Volledig behoud van batch-uitvoer en belichtingsafstemming bij alleen uitlijnen: batch-uitvoer op schijf wordt niet langer afgekapt op 20 items in de uitvoerlijst, en Belichting afstemmen / Inter-frame RGB-balans werken nu ook voor alleen uitlijnen, `Align & Crop`, Batch, Bewaakte map en Renderwachtrij.
- Netwerk-, export-, streaming- en UI-verbeteringen: dual-stack IPv6-naar-IPv4 HTTPS-fallback met foutrapportage voor updatecontroles, fixes voor menu-stapelexports, schaalbalken, watermerken, labels en `.ofproj` uitlijnings-ROI, streaming diepte-/lease-/CLI-regressies en ruim 30 fixes in UI, dialogen, besturingskanaal, Retoucheren, Dieptekaart, herstel, Galerij en instellingen.
- Tijdreeks-vergelijkingsvideo (gefuseerd vs. ongefuseerd): maak naast-elkaar- of gesplitste vergelijkingsvideo's van gestapelde resultaten tegenover originele bronframes over tijdreeksen.
- Scherptefix langs alle 4 randen in OpenFocus B/A bij focus breathing: randonscherpte langs alle vier de randen in streaming GPU align+fuse bij verschuiving of schaling verholpen.
- 3D-oppervlaktereconstructie en vernieuwde interactieve 3D-viewer: betrouwbaarheidsgebaseerde diepte-ontpieking en meerschalige macro-oppervlaktegladmaking toegevoegd, plus vernieuwde HTML5 WebGL- en desktop-3D-viewers met live 60 fps gladmaking, oppervlaktebenadering-LOD, Beeld/Bestand-tabbladen, schakelbare bounding box, donkere studio-achtergrond en 3D-export in meerdere formaten.
- Incrementele updates: geschikte 2.1.8–2.2.2-installaties op Windows x64, macOS Apple Silicon, macOS Intel en Linux x86-64 ontvangen een kleinere delta-download.""",
        "pl": """- Wiele okien aplikacji na pulpicie: otwieraj niezależne okna przez Plik → Nowe okno (`Ctrl+Shift+N`), `--new-window` lub ponowne uruchomienie aplikacji, gdy inne okno pracuje — z izolowanym odzyskiwaniem po awarii z blokadą systemu, kolejką sesyjną i międzyprocesowymi przydziałami zasobów.
- Zakres klatek i przycinanie początku/końca stosu w przetwarzaniu wsadowym: ustawiaj stały zakres klatek lub przycinanie skrajnych klatek z oknem podglądu o zmiennym rozmiarze, krzywą ostrości, podwójnym suwakiem, przełącznikiem stosów próbnych i przycinaniem przed dekodowaniem dla folderów, Linear DNG, OME-TIFF i wideo.
- Natychmiastowe przewijanie wyrównanych stosów i powiększanie miniatur `Ctrl+Kółko`: przewijaj stosy wyrównane i `Align & Crop` bez migotania w ~2.2 ms/klatkę (34.6× szybciej, 37% mniej szczytowego RAM), skaluj miniatury źródeł (`24–160 px`) skrótem `Ctrl+Kółko` (`⌘+Kółko` na macOS) i oglądaj podgląd na żywo przy zaznaczaniu przeciąganiem.
- Pełna lista wyników wsadowych i dopasowanie ekspozycji w trybie samego wyrównywania: wyniki wsadowe na dysku nie są już ucinane po 20 pozycjach na liście wyników, a Dopasuj ekspozycję i Równoważenie RGB między klatkami działają w samym wyrównywaniu, `Align & Crop`, wsadzie, folderze obserwowanym i kolejce renderowania.
- Poprawki sieci, eksportu, strumieniowania i interfejsu: dodano przełączanie HTTPS IPv6 na IPv4 i logowanie błędów sprawdzania aktualizacji, poprawiono eksporty stosów z menu, podziałki skali, znaki wodne, etykiety i zapis ROI w `.ofproj`, regresje głębi/przydziałów/CLI strumieniowego łączenia oraz ponad 30 błędów w UI, oknach dialogowych, kanale sterowania, retuszu, mapie głębi, odzyskiwaniu, galerii i ustawieniach.
- Narzędzie wideo porównawczego serii czasowych (połączone vs niepołączone): tworzy filmy porównawcze obok siebie lub z podziałem ekranu zestawiające wyniki łączenia z klatkami źródłowymi.
- Poprawka ostrości na 4 krawędziach w OpenFocus B/A przy oddychaniu ostrości: usunięto rozmycie wzdłuż wszystkich czterech krawędzi podczas strumieniowego wyrównywania i łączenia GPU przy przesunięciu lub skalowaniu klatek.
- Rekonstrukcja powierzchni 3D i odświeżona interaktywna przeglądarka 3D: dodano usuwanie szpilek głębi z uwzględnieniem pewności oraz wieloskalowe wygładzanie powierzchni makro, a przeglądarki 3D HTML5 WebGL i desktop zyskały płynne wygładzanie na żywo 60 kl./s, aproksymację powierzchni LOD, karty Widok/Plik, przełączaną ramkę ograniczającą, ciemne tło studyjne i eksport 3D w wielu formatach.
- Aktualizacje przyrostowe: kwalifikujące się instalacje 2.1.8–2.2.2 w Windows x64, macOS Apple Silicon, macOS Intel oraz Linux x86-64 otrzymują mniejszą paczkę delta.""",
    },
    "2.2.2": {
        "en": """- Match Frame Sizes (Align & Crop): align and crop mixed-resolution image stacks into a uniform canvas across GUI, Render Queue, Batch Processing, Watch Folder, CLI, Recipes, and Project Files.
- Direct two-render Wipe Compare: pick either Side A or Side B output by name to compare any two renders directly (with Space-hold peek preserved), while "Selected output" continues to follow the Output list.
- Expanded video support (.mkv and 18 formats): import and batch-process `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob`, and `.asf` across GUI, Batch folder-of-videos discovery, Watch Folder, and CLI with automatic FFmpeg fallback.
- C++17 8K DisplayPyramid Canvas Engine & faster source lists: accelerated Wipe Compare, Retouch, Main Preview, and Method Compare canvas rendering, plus 6× faster 1,000-frame source list batch toggles.
- Pure C++17 native engine & desktop reliability: decoupled `openfocus_core`, standalone `openfocus-native` CLI, C11 ABI v1.3.0 (`libopenfocus_c`), zero-SDK OpenCL 1.2 runtime, headless PyQt6 decoupling, and fixes for `RenderQueueStore` late results, deferred Qt deletion, single-instance socket GC races, batch preflight rescans, and delayed gallery startup timers.
- Incremental in-app updates: eligible 2.1.7–2.2.1 installations across Windows x64, macOS Apple silicon, macOS Intel, and Linux x86-64 receive a smaller delta download.""",
        "zh": """- 统一帧尺寸（对齐并裁切）：支持不同分辨率混合图像栈的自动对齐与公共区域裁切，全链路覆盖主界面、渲染队列、批处理、监控文件夹、CLI、配方与工程文件。
- 分屏对比直接比较任意两次渲染：分屏 A/B 两侧均可按名称选择输出图像直接对比（完整保留按住空格键原位切换），默认“当前选中输出”继续跟随输出列表。
- 全面扩展视频栈支持（`.mkv` 及 18 种常见格式）：在主界面、批处理（支持批量识别文件夹内多个视频）、监控文件夹与 CLI 中原生支持 `.mkv`、`.mp4`、`.mov`、`.avi`、`.webm`、`.m4v`、`.mts`、`.m2ts`、`.ts`、`.flv`、`.wmv`、`.mpg`、`.mpeg`、`.3gp`、`.ogv`、`.mxf`、`.vob`、`.asf`，并提供自动 FFmpeg 回退与元数据容错。
- C++17 8K `DisplayPyramid` 画布引擎与源列表提速：全面加速分屏对比、局部修图、主预览与多方法对比的缩放/平移/笔刷绘制，1,000 帧源列表批量勾选提速 6×。
- 纯 C++17 原生引擎与桌面稳定性修复：完成零 Python 的 `openfocus_core`、独立 `openfocus-native` CLI、C11 ABI v1.3.0（`libopenfocus_c`）、零 SDK 动态 OpenCL 1.2 运行时及无头核心与 PyQt6 彻底解耦；修复渲染队列延迟回调、Qt 延迟销毁、单实例套接字回收竞态、批处理预检重扫与图库延迟启动竞态。
- 应用内增量更新：Windows x64、Apple 芯片 Mac、Intel Mac 与 Linux x86-64 上的 2.1.7–2.2.1 均可下载更小的增量更新包。""",
        "ja": """- フレームサイズ統一（位置合わせ＆トリミング）：異なる解像度が混在するスタックを自動で位置合わせし共通領域にトリミング。GUI・レンダーキュー・バッチ・監視フォルダ・CLI・レシピ・プロジェクトで一貫対応します。
- 任意の 2 出力を直接ワイプ比較：ワイプの A/B 両側で出力を名前指定できるようになり、2 つのレンダリング結果を直接比較可能（Space 長押し反転も維持）。「選択中の出力」は従来どおり出力リストに追従します。
- 動画フォーマット対応を大幅拡充（`.mkv` ほか 18 形式）：GUI・バッチ（複数動画フォルダ自動展開）・監視フォルダ・CLI で `.mkv`、`.mp4`、`.mov`、`.avi`、`.webm`、`.m4v`、`.mts`、`.m2ts`、`.ts`、`.flv`、`.wmv`、`.mpg`、`.mpeg`、`.3gp`、`.ogv`、`.mxf`、`.vob`、`.asf` をサポートし、自動 FFmpeg フォールバックを備えました。
- C++17 8K `DisplayPyramid` キャンバスエンジンとソース一覧高速化：ワイプ比較・レタッチ・メインプレビュー・方式比較の描画を高速化し、1,000 枚スタックのソース一覧一括切替を 6× 高速化しました。
- 純 C++17 ネイティブエンジンと安定性改善：Python 非依存 `openfocus_core`、単体 `openfocus-native` CLI、C11 ABI v1.3.0（`libopenfocus_c`）、ゼロ SDK 動的 OpenCL 1.2 ランタイム、ヘッドレス層の PyQt6 分離を実現し、レンダーキュー遅延結果・Qt 遅延破棄・単一インスタンスソケット GC 競合・ギャラリー遅延起動競合を修正しました。
- アプリ内差分更新：Windows x64・Apple シリコン Mac・Intel Mac・Linux x86-64 の 2.1.7–2.2.1 はより小さな差分更新を利用できます。""",
        "es": """- Igualar tamaños de fotograma (Alinear y recortar): alinea y recorta pilas con resoluciones mixtas a un lienzo uniforme en la interfaz, cola de render, lotes, carpeta vigilada, CLI, recetas y proyectos.
- Comparación Wipe directa entre dos renders: elige por nombre la salida del lado A o B para comparar dos resultados directamente (manteniendo la vista rápida con Espacio), mientras «Salida seleccionada» sigue la lista de salidas.
- Soporte ampliado de vídeo (`.mkv` y 18 formatos): importa y procesa `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` y `.asf` en GUI, lotes (detección de carpetas con vídeos), carpeta vigilada y CLI con respaldo automático de FFmpeg.
- Motor de lienzo C++17 8K `DisplayPyramid` y lista de fuentes más rápida: acelera Wipe, Retoque, Vista previa principal y Comparación de métodos, y agiliza 6× el cambio por lotes en listas de 1.000 fotogramas.
- Motor nativo C++17 puro y estabilidad de escritorio: `openfocus_core` sin Python, CLI independiente `openfocus-native`, ABI C11 v1.3.0 (`libopenfocus_c`), OpenCL 1.2 dinámico sin SDK, desacoplamiento completo de PyQt6 en el núcleo sin interfaz y correcciones en resultados tardíos de la cola, borrado diferido de Qt, socket de instancia única y temporizador de inicio de galería.
- Actualizaciones incrementales: las instalaciones 2.1.7–2.2.1 elegibles en Windows x64, macOS Apple Silicon, macOS Intel y Linux x86-64 reciben una descarga delta más pequeña.""",
        "de": """- Bildgrößen angleichen (Ausrichten & Zuschneiden): Richtet Stapel mit gemischten Auflösungen aus und beschneidet sie auf ein gemeinsames Format in GUI, Render-Warteschlange, Stapelverarbeitung, überwachtem Ordner, CLI, Rezepten und Projekten.
- Direkter Zwei-Render-Wischvergleich: Wählen Sie auf Seite A oder B beliebige Ausgaben per Namen zum direkten Vergleich (inkl. Leertasten-Umschaltung), während „Ausgewählte Ausgabe“ weiter der Ausgabeliste folgt.
- Erweiterte Videounterstützung (`.mkv` und 18 Formate): Verarbeitet `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` und `.asf` in GUI, Stapelverarbeitung (Erkennung von Videoordnern), überwachtem Ordner und CLI mit automatischem FFmpeg-Fallback.
- C++17-8K-`DisplayPyramid`-Canvas-Engine & schnellere Quellenliste: Beschleunigt Wischvergleich, Retusche, Hauptvorschau und Methodenvergleich sowie 6× schnelleres Stapel-Umschalten bei 1.000 Bildern.
- Reine C++17-Engine & Desktop-Stabilität: Python-freies `openfocus_core`, eigenständige `openfocus-native`-CLI, C11-ABI v1.3.0 (`libopenfocus_c`), dynamische OpenCL-1.2-Laufzeit ohne SDK, vollständige PyQt6-Entkopplung im Headless-Kern sowie Fixes für späte Render-Queue-Ergebnisse, verzögertes Qt-Löschen, Single-Instance-Socket-Races und verzögerten Galerie-Starttimer.
- Inkrementelle In-App-Updates: Berechtigte 2.1.7–2.2.1-Installationen unter Windows x64, macOS Apple Silicon, macOS Intel und Linux x86-64 erhalten einen kleineren Delta-Download.""",
        "fr": """- Harmoniser la taille des images (Aligner et recadrer) : aligne et recadre les piles de résolutions mixtes sur un cadre commun dans l'interface, la file de rendu, le traitement par lots, le dossier surveillé, la CLI, les recettes et les projets.
- Comparaison directe de deux rendus en vue Balayage : choisissez par nom la sortie affichée sur le côté A ou B (en conservant la bascule avec Espace), tandis que « Sortie sélectionnée » continue de suivre la liste des sorties.
- Prise en charge vidéo étendue (`.mkv` et 18 formats) : importez et traitez `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` et `.asf` dans l'interface, les lots (découverte de dossiers de vidéos), le dossier surveillé et la CLI avec repli FFmpeg automatique.
- Moteur de canevas C++17 8K `DisplayPyramid` et liste de sources accélérée : accélère le Balayage, la Retouche, l'Aperçu principal et la Comparaison de méthodes, avec un basculement par lots 6× plus rapide sur 1 000 images.
- Moteur natif C++17 pur et fiabilité bureau : `openfocus_core` sans Python, CLI autonome `openfocus-native`, ABI C11 v1.3.0 (`libopenfocus_c`), OpenCL 1.2 dynamique sans SDK, découplage complet de PyQt6 du cœur headless et correctifs pour les résultats tardifs de la file, la suppression différée Qt, le socket d'instance unique et le démarrage différé de la galerie.
- Mises à jour incrémentielles : les installations 2.1.7–2.2.1 éligibles sous Windows x64, macOS Apple Silicon, macOS Intel et Linux x86-64 reçoivent un téléchargement delta réduit.""",
        "ru": """- Согласование размеров кадров (Выравнивание и обрезка): выравнивает и обрезает стеки с разным разрешением кадров к общему полю в GUI, очереди рендера, пакетной обработке, папке наблюдения, CLI, рецептах и проектах.
- Прямое сравнение двух рендеров в «Шторке»: выбирайте по имени вывод для стороны A или B, чтобы напрямую сравнивать два результата (с сохранением переключения по Пробелу), а пункт «Выбранный результат» по-прежнему следует за списком выводов.
- Расширенная поддержка видео (`.mkv` и 18 форматов): обработка `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` и `.asf` в GUI, пакетной обработке (распознавание папок с видео), папке наблюдения и CLI с автоматическим откатом на FFmpeg.
- Движок холста C++17 8K `DisplayPyramid` и ускоренный список кадров: ускорена отрисовка в «Шторке», ретуши, главном предпросмотре и сравнении методов, а массовое переключение списка из 1 000 кадров стало в 6× быстрее.
- Чистый нативный движок C++17 и стабильность приложения: независимая библиотека `openfocus_core`, автономная CLI `openfocus-native`, C11 ABI v1.3.0 (`libopenfocus_c`), динамический OpenCL 1.2 без SDK, полное отделение безголового ядра от PyQt6 и исправления поздних результатов очереди, отложенного удаления Qt, гонок сокета одиночного экземпляра и таймера запуска галереи.
- Инкрементальные обновления: установки 2.1.7–2.2.1 на Windows x64, macOS Apple Silicon, macOS Intel и Linux x86-64 получают уменьшенный дельта-пакет.""",
        "ko": """- 프레임 크기 일치(정렬 및 자르기): 해상도가 섞인 이미지 스택을 자동으로 정렬해 공통 영역으로 잘라내며 GUI, 렌더 큐, 배치 처리, 감시 폴더, CLI, 레시피, 프로젝트 전반에 일관 적용됩니다.
- 두 렌더링 결과 직접 와이프 비교: 와이프 A/B 양쪽 모두 출력 이름으로 선택해 두 결과를 바로 비교할 수 있으며(Space 누르기 전환 유지), '선택한 출력'은 기존처럼 출력 목록을 따릅니다.
- 동영상 스택 지원 확대(`.mkv` 및 18개 포맷): GUI, 배치(동영상 폴더 자동 탐색), 감시 폴더, CLI에서 `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob`, `.asf`를 지원하며 자동 FFmpeg 폴백을 제공합니다.
- C++17 8K `DisplayPyramid` 캔버스 엔진 및 소스 목록 가속: 와이프 비교, 리터치, 메인 미리보기, 방식 비교 렌더링을 가속하고 1,000프레임 소스 목록 일괄 전환 속도를 6× 높였습니다.
- 순수 C++17 네이티브 엔진 및 데스크톱 안정성 개선: Python 비의존 `openfocus_core`, 독립 `openfocus-native` CLI, C11 ABI v1.3.0(`libopenfocus_c`), 제로 SDK 동적 OpenCL 1.2 런타임, 헤드리스 계층 PyQt6 완전 분리를 달성하고 렌더 큐 지연 결과, Qt 지연 삭제, 단일 인스턴스 소켓 GC 경합, 갤러리 지연 시작 타이머 경합을 수정했습니다.
- 앱 내 증분 업데이트: Windows x64, macOS Apple Silicon, macOS Intel, Linux x86-64의 2.1.7–2.2.1 설치는 더 작은 델타 업데이트를 내려받습니다.""",
        "pt": """- Igualar tamanhos de quadro (Alinhar e recortar): alinha e recorta pilhas com resoluções mistas em uma tela uniforme na interface, fila de render, lote, pasta monitorada, CLI, receitas e projetos.
- Comparação direta de dois renders na Cortina: escolha por nome a saída do lado A ou B para comparar dois resultados diretamente (mantendo a alternância com Espaço), enquanto «Saída selecionada» continua seguindo a lista de saídas.
- Suporte expandido a vídeos (`.mkv` e 18 formatos): processe `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` e `.asf` na interface, lote (descoberta de pastas de vídeos), pasta monitorada e CLI com fallback automático de FFmpeg.
- Motor de tela C++17 8K `DisplayPyramid` e lista de fontes mais rápida: acelera Cortina, Retoque, Prévia principal e Comparação de métodos, com alternância em lote 6× mais rápida para 1.000 quadros.
- Motor nativo C++17 puro e estabilidade no desktop: `openfocus_core` sem Python, CLI independente `openfocus-native`, ABI C11 v1.3.0 (`libopenfocus_c`), runtime OpenCL 1.2 dinâmico sem SDK, desacoplamento completo de PyQt6 no núcleo headless e correções para resultados tardios da fila, exclusão adiada do Qt, corrida de socket de instância única e temporizador inicial da galeria.
- Atualizações incrementais: instalações 2.1.7–2.2.1 elegíveis no Windows x64, macOS Apple Silicon, macOS Intel e Linux x86-64 recebem um download delta menor.""",
        "it": """- Uniforma dimensioni fotogrammi (Allinea e ritaglia): allinea e ritaglia stack con risoluzioni miste su un formato comune in GUI, coda di rendering, batch, cartella monitorata, CLI, ricette e progetti.
- Confronto Wipe diretto tra due render: scegli per nome l'output del lato A o B per confrontare direttamente due risultati (mantenendo il ribaltamento con Spazio), mentre «Output selezionato» continua a seguire l'elenco degli output.
- Supporto video esteso (`.mkv` e 18 formati): elabora `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` e `.asf` in GUI, batch (rilevamento di cartelle video), cartella monitorata e CLI con fallback automatico FFmpeg.
- Motore canvas C++17 8K `DisplayPyramid` ed elenco sorgenti più rapido: accelera Wipe, Ritocco, Anteprima principale e Confronto metodi, con commutazione batch 6× più veloce su 1.000 fotogrammi.
- Motore nativo C++17 puro e stabilità desktop: `openfocus_core` senza Python, CLI autonoma `openfocus-native`, ABI C11 v1.3.0 (`libopenfocus_c`), runtime OpenCL 1.2 dinamico senza SDK, completo disaccoppiamento di PyQt6 dal core headless e correzioni per risultati tardivi della coda, eliminazione differita Qt, race del socket istanza singola e timer di avvio della galleria.
- Aggiornamenti incrementali: le installazioni 2.1.7–2.2.1 idonee su Windows x64, macOS Apple Silicon, macOS Intel e Linux x86-64 ricevono un download delta ridotto.""",
        "nl": """- Framegroottes gelijktrekken (Uitlijnen en bijsnijden): lijnt stapels met gemengde resoluties uit en snijdt ze bij tot een uniform kader in GUI, renderwachtrij, batch, bewaakte map, CLI, recepten en projecten.
- Direct twee renders vergelijken in Vegen: kies voor zijde A of B een uitvoer op naam om twee resultaten direct te vergelijken (met behoud van Spatie-wissel), terwijl 'Geselecteerde uitvoer' de uitvoerlijst blijft volgen.
- Uitgebreide video-ondersteuning (`.mkv` en 18 formaten): verwerk `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` en `.asf` in GUI, batch (detectie van videomappen), bewaakte map en CLI met automatische FFmpeg-fallback.
- C++17 8K `DisplayPyramid`-canvasengine en snellere bronlijst: versnelt Vegen, Retoucheren, Hoofdvoorbeeld en Methodevergelijking, met 6× sneller groepsgewijs schakelen voor 1.000 frames.
- Zuivere C++17-engine en desktopstabiliteit: Python-vrije `openfocus_core`, zelfstandige `openfocus-native` CLI, C11 ABI v1.3.0 (`libopenfocus_c`), dynamische OpenCL 1.2-runtime zonder SDK, volledige PyQt6-ontkoppeling in de headless-kern en fixes voor late wachtrijresultaten, uitgestelde Qt-verwijdering, single-instance-socketraces en vertraagde galerij-starttimer.
- Incrementele updates: geschikte 2.1.7–2.2.1-installaties op Windows x64, macOS Apple Silicon, macOS Intel en Linux x86-64 ontvangen een kleinere delta-download.""",
        "pl": """- Dopasuj rozmiar klatek (Wyrównaj i przytnij): wyrównuje i przycina stosy o mieszanych rozdzielczościach do wspólnego kadru w GUI, kolejce renderowania, przetwarzaniu wsadowym, folderze obserwowanym, CLI, przepisach i projektach.
- Bezpośrednie porównanie dwóch renderów w widoku suwaka: wybierz po nazwie wynik dla strony A lub B, aby porównać dwa obrazy bezpośrednio (z zachowaniem przełączania Spacją), podczas gdy „Wybrany wynik” nadal podąża za listą wyników.
- Rozszerzona obsługa wideo (`.mkv` i 18 formatów): obsługuje `.mkv`, `.mp4`, `.mov`, `.avi`, `.webm`, `.m4v`, `.mts`, `.m2ts`, `.ts`, `.flv`, `.wmv`, `.mpg`, `.mpeg`, `.3gp`, `.ogv`, `.mxf`, `.vob` oraz `.asf` w GUI, przetwarzaniu wsadowym (wykrywanie folderów z wideo), folderze obserwowanym i CLI z automatycznym przełączeniem na FFmpeg.
- Silnik płótna C++17 8K `DisplayPyramid` i szybsza lista źródeł: przyspiesza widok suwaka, retusz, podgląd główny i porównanie metod oraz 6× przyspiesza zbiorcze przełączanie 1 000 klatek.
- Czysty silnik natywny C++17 i stabilność aplikacji: niezależna biblioteka `openfocus_core`, samodzielne `openfocus-native` CLI, C11 ABI v1.3.0 (`libopenfocus_c`), dynamiczny runtime OpenCL 1.2 bez SDK, pełne oddzielenie rdzenia bez GUI od PyQt6 oraz poprawki opóźnionych wyników kolejki, odroczonego usuwania Qt, wyścigu gniazda pojedynczej instancji i timera startowego galerii.
- Aktualizacje przyrostowe: kwalifikujące się instalacje 2.1.7–2.2.1 w Windows x64, macOS Apple Silicon, macOS Intel oraz Linux x86-64 otrzymują mniejszą paczkę delta.""",
    },
    "2.2.1": {
        "en": """- Anonymous-first launch & Space-hold Wipe peek: open the full desktop workspace without signing in (optional account for cloud/community features), and hold Space over Wipe, Retouch Global Tones wipe, or Live Preview split compare to flip A/B in place at the same zoom and pan.
- Zero-GIL C++17 disk-streaming TIFF ring & RAW session reuse: uncompressed, multi-strip, and PackBits RGB TIFFs stream with live progress and cancellation (56 × 6.8K 16-bit RGB in ~12.8 s / 2.07 GiB on OpenFocus C, ~14.0 s / 2.25 GiB on OpenFocus A), and ECC-aligned camera RAW stacks reuse unpacked sensor data across alignment and fusion (110-frame 20 MP ORF: C 286 s → 182 s, B 278 s → 247 s).
- Leaner installers & faster startup/exit: dropped `scipy`, `dtcwt==0.14.0`, `six`, residual Numba/`llvmlite`, `onnxruntime.dll`, unused `imagecodecs`/`imageio`, and extra Qt6 modules (~30 MB smaller raw Windows bundle on top of `scipy` removal), with 7.8× faster idle exit (425 ms → 54 ms), 3.2× faster CLI `--help` (956 ms → 300 ms), and ~14% faster cold start.
- Higher quality & full-speed default pipeline: fixed OpenFocus C dark-edge halos and shadow/bokeh color shifts via fine-focus-guided pooling, fixed OpenFocus B RAW proxy reference matching, unified full-speed defaults (no `--precision` flag needed), and added native 2D DTCWT (Python 3.13+) and AVX2/NEON hot kernels.
- Cross-platform reliability & UI polish: fixed AVX2 ECC tail `maskload`, GFG/GFF GPU macro-strip fallback, OpenCL ECC reduction/`cl_khr_fp64` guard, MinGW TLS heap cleanup, MSVC/Clang-CL FP parity, Retouch shutdown worker draining, Linux control socket permissions, export cancel UX, Watch Folder reference isolation, Live Preview Space-peek focus, native title-bar sync, Command Finder (`Ctrl+K` / `⌘K`), and 12-locale catalog/manual sync.
- Incremental in-app updates: eligible 2.1.6–2.2.0 installations on Windows x64, macOS Apple silicon, and Linux x86-64 (2.1.7–2.2.0 on macOS Intel) receive a smaller delta download.""",
        "zh": """- 匿名免登录启动与按住空格键原位切换对比：无需登录即可直接打开完整桌面工作区（账户仅用于云端/社区功能）；在分屏对比、局部修图全局色调分屏与实时预览分屏上按住空格键即可原位切换 A/B，松开恢复分屏。
- 零 GIL C++17 磁盘流式 TIFF 环与 RAW 会话复用：支持未压缩、多条带与 PackBits RGB TIFF 流式读取、实时进度与中途取消（56 × 6.8K 16 位 RGB：OpenFocus C ~12.8 s / 2.07 GiB，OpenFocus A ~14.0 s / 2.25 GiB）；ECC 配准的 RAW 堆栈在配准与融合间复用解包传感器数据（110 帧 20MP ORF：C 286 s → 182 s，B 278 s → 247 s）。
- 安装包大幅瘦身、启动退出全面提速：移除 `scipy`、`dtcwt==0.14.0`、`six`、残留 Numba/`llvmlite`、`onnxruntime.dll`、未使用的 `imagecodecs`/`imageio` 与多余 Qt6 模块（Windows 解压体积再降约 30 MB），空闲退出提速 7.8×（425 ms → 54 ms），CLI `--help` 提速 3.2×（956 ms → 300 ms），冷启动提速约 14%。
- 画质提升与开箱全速默认管线：修复 OpenFocus C 高反差暗边白晕与暗部/散景偏色（细层焦点引导金字塔）、修复 OpenFocus B RAW 代理参考帧曝光不一致，统一默认全速模式（无需 `--precision`），内置 2D DTCWT（原生支持 Python 3.13+）与 AVX2/NEON 热路径内核。
- 跨平台可靠性与界面打磨：修复 AVX2 ECC 尾部 `maskload`、GFG/GFF GPU 宏条带回退、OpenCL ECC 归约与 `cl_khr_fp64` 保护、MinGW TLS 堆清理、MSVC/Clang-CL 浮点一致性、修图退出线程回收、Linux 控制套接字权限、导出取消体验、监控文件夹参考索引隔离、实时预览空格焦点、原生标题栏深浅色同步、命令搜索（`Ctrl+K` / `⌘K`）与 12 语言词库/手册同步。
- 应用内增量更新：Windows x64、Apple 芯片 Mac 与 Linux x86-64 上的 2.1.6–2.2.0（Intel Mac 2.1.7–2.2.0）可下载更小的增量更新包。""",
        "ja": """- 匿名ファースト起動と Space 長押し比較切り替え：サインイン不要でフル機能ワークスペースをすぐ利用可能（アカウントはクラウド・コミュニティ機能のみ任意）。ワイプ、レタッチの全体トーンワイプ、ライブプレビュー分割で Space を長押しすると、同じズームと位置のまま A/B をその場で反転表示できます。
- ゼロ GIL C++17 ディスクストリーミング TIFF リングと RAW セッション再利用：非圧縮・マルチストリップ・PackBits RGB TIFF をリアルタイム進捗とキャンセル対応でストリーミング（56 × 6.8K 16bit RGB：OpenFocus C 約 12.8 秒 / 2.07 GiB、OpenFocus A 約 14.0 秒 / 2.25 GiB）。ECC 位置合わせ RAW スタックで展開済みセンサーデータを再利用（110 枚 20MP ORF：C 286 秒 → 182 秒、B 278 秒 → 247 秒）。
- インストーラー軽量化と起動・終了高速化：`scipy`、`dtcwt==0.14.0`、`six`、残留 Numba/`llvmlite`、`onnxruntime.dll`、未使用の `imagecodecs`/`imageio`、余分な Qt6 モジュールを削除（Windows 非圧縮バンドルをさらに約 30 MB 削減）。アイドル終了 7.8× 高速化（425 ms → 54 ms）、CLI `--help` 3.2× 高速化（956 ms → 300 ms）、コールド起動約 14% 短縮。
- 画質改善と全速デフォルトパイプライン：細フォーカス誘導プーリングで OpenFocus C の暗エッジ白ハローとシャドー/ボケ色ずれを修正し、OpenFocus B の RAW プロキシ参照フレーム不一致を解消。既定を全速実行に統一（`--precision` 不要）し、内蔵 2D DTCWT（Python 3.13+ 標準対応）と AVX2/NEON カーネルを追加。
- クロスプラットフォーム信頼性と UI 改善：AVX2 ECC 末尾 `maskload`、GFG/GFF GPU マクロストリップフォールバック、OpenCL ECC リダクション/`cl_khr_fp64` ガード、MinGW TLS クリーンアップ、MSVC/Clang-CL 浮動小数点一致、レタッチ終了時ワーカー回収、Linux 制御ソケット権限、書き出しキャンセル UX、監視フォルダ参照分離、ライブプレビュー Space フォーカス、ネイティブタイトルバー同期、コマンド検索（`Ctrl+K` / `⌘K`）、12 言語カタログ・マニュアル同期を実施。
- アプリ内差分更新：Windows x64・Apple シリコン Mac・Linux x86-64 の 2.1.6–2.2.0（Intel Mac は 2.1.7–2.2.0）はより小さな差分更新を利用できます。""",
        "es": """- Inicio anónimo sin cuenta y vista rápida con Espacio: abre todo el espacio de trabajo de escritorio sin iniciar sesión (la cuenta es opcional para funciones en la nube/comunidad) y mantén Espacio en la vista Wipe, tonos globales de Retoque o división de Vista previa en vivo para alternar A/B en el sitio con el mismo zoom y encuadre.
- Anillo TIFF en streaming C++17 sin GIL y reutilización RAW: lee TIFF RGB sin comprimir, multitira y PackBits con progreso y cancelación en vivo (56 × 6.8K RGB 16 bits: OpenFocus C ~12.8 s / 2.07 GiB, OpenFocus A ~14.0 s / 2.25 GiB). Las pilas RAW alineadas con ECC reutilizan los datos del sensor entre alineación y fusión (110 ORF 20 MP: C 286 s → 182 s, B 278 s → 247 s).
- Instaladores más ligeros y arranque/cierre más rápidos: se eliminaron `scipy`, `dtcwt==0.14.0`, `six`, restos de Numba/`llvmlite`, `onnxruntime.dll`, `imagecodecs`/`imageio` no usados y módulos Qt6 sobrantes (~30 MB menos en el paquete Windows sin comprimir), logrando cierre inactivo 7.8× más rápido (425 ms → 54 ms), CLI `--help` 3.2× más rápido (956 ms → 300 ms) y arranque en frío ~14% más rápido.
- Mayor calidad y pipeline predeterminado a máxima velocidad: corregidos los halos oscuros y desvíos de color en sombras/bokeh de OpenFocus C mediante pooling guiado por enfoque fino y el desajuste de referencia RAW de OpenFocus B; valores predeterminados unificados a máxima velocidad (sin `--precision`), DTCWT 2D integrada (Python 3.13+) y núcleos AVX2/NEON.
- Fiabilidad multiplataforma y pulido de UI: corregidos `maskload` final de ECC AVX2, respaldo GPU de macrotiras GFG/GFF, reducción ECC OpenCL y guarda `cl_khr_fp64`, limpieza TLS de MinGW, paridad de coma flotante MSVC/Clang-CL, drenado de workers de Retoque al cerrar, permisos de socket en Linux, UX de cancelación de exportación, aislamiento en Carpeta vigilada, foco de Espacio en Vista previa, barra de título nativa, Buscador de comandos (`Ctrl+K` / `⌘K`) y sincronización de 12 idiomas y manuales.
- Actualizaciones incrementales: las instalaciones 2.1.6–2.2.0 elegibles en Windows x64, macOS Apple Silicon y Linux x86-64 (2.1.7–2.2.0 en macOS Intel) reciben una descarga delta más pequeña.""",
        "de": """- Anonymer Start & Leertasten-Umschaltung im Vergleich: Der vollständige Desktop-Arbeitsbereich startet ohne Anmeldung (Konto optional nur für Cloud-/Community-Funktionen). Halten Sie die Leertaste in Wischansicht, Retusche-Globaltöne-Wipe oder Live-Vorschau-Teilung gedrückt, um A/B an derselben Position und Zoomstufe umzuschalten.
- Zero-GIL-C++17-TIFF-Streaming-Ring & RAW-Wiederverwendung: Unkomprimierte, Multi-Strip- und PackBits-RGB-TIFFs streamen mit Live-Fortschritt und Abbruch (56 × 6.8K 16-Bit-RGB: OpenFocus C ~12.8 s / 2.07 GiB, OpenFocus A ~14.0 s / 2.25 GiB). ECC-ausgerichtete RAW-Stapel nutzen entpackte Sensordaten für Fusion wieder (110 ORF 20 MP: C 286 s → 182 s, B 278 s → 247 s).
- Schlankere Pakete & schnellerer Start/Beenden: Entfernt wurden `scipy`, `dtcwt==0.14.0`, `six`, Numba/`llvmlite`-Reste, `onnxruntime.dll`, ungenutzte `imagecodecs`/`imageio`-Teile und extra Qt6-Module (~30 MB kleineres Windows-Bundle). Leerlauf-Beenden 7.8× schneller (425 ms → 54 ms), CLI `--help` 3.2× schneller (956 ms → 300 ms) und Kaltstart ~14% schneller.
- Bessere Qualität & Volllast-Standardpipeline: Behoben wurden dunkle Kanten-Halos und Schatten-/Bokeh-Farbstiche in OpenFocus C sowie die RAW-Proxy-Referenzabweichung in OpenFocus B; einheitliche Volllast-Defaults (ohne `--precision`), integrierte 2D-DTCWT (Python 3.13+) und AVX2/NEON-Kerne.
- Plattformzuverlässigkeit & UI-Feinschliff: Behoben wurden AVX2-ECC-`maskload`-Ende, GFG/GFF-GPU-Makrostreifen-Fallback, OpenCL-ECC-Reduktion/`cl_khr_fp64`-Schutz, MinGW-TLS-Bereinigung, MSVC/Clang-CL-FP-Parität, Retusche-Worker-Abschluss beim Schließen, Linux-Control-Socket-Rechte, Export-Abbruch-UX, Referenzisolation im überwachten Ordner, Live-Preview-Leertastenfokus, native Titelleisten-Synchronisierung, Command Finder (`Ctrl+K` / `⌘K`) sowie 12-Sprachen-Katalog-/Handbuch-Abgleich.
- Inkrementelle In-App-Updates: Berechtigte 2.1.6–2.2.0-Installationen unter Windows x64, macOS Apple Silicon und Linux x86-64 (2.1.7–2.2.0 auf macOS Intel) erhalten einen kleineren Delta-Download.""",
        "fr": """- Lancement anonyme et bascule Espace dans la comparaison : ouvrez tout l'espace de travail sans connexion (compte facultatif uniquement pour les fonctions cloud/communauté) et maintenez Espace sur la vue Balayage, le balayage des tons globaux de Retouche ou la division d'Aperçu en direct pour basculer A/B sur place au même zoom.
- Anneau TIFF streaming C++17 sans GIL et réutilisation RAW : les TIFF RGB non compressés, multi-bandes et PackBits diffusent avec progression et annulation (56 × 6.8K RGB 16 bits : OpenFocus C ~12.8 s / 2.07 GiB, OpenFocus A ~14.0 s / 2.25 GiB). Les piles RAW alignées ECC réutilisent les données capteur (110 ORF 20 MP : C 286 s → 182 s, B 278 s → 247 s).
- Installeurs allégés et démarrage/arrêt accélérés : suppression de `scipy`, `dtcwt==0.14.0`, `six`, des restes Numba/`llvmlite`, `onnxruntime.dll`, `imagecodecs`/`imageio` inutilisés et de modules Qt6 superflus (~30 MB gagnés sur le bundle Windows). Fermeture inactive 7.8× plus rapide (425 ms → 54 ms), CLI `--help` 3.2× plus rapide (956 ms → 300 ms) et démarrage à froid ~14% plus rapide.
- Qualité améliorée et pipeline plein régime par défaut : correction des halos sombres et dérives couleur ombres/bokeh d'OpenFocus C et de l'écart de référence proxy RAW d'OpenFocus B ; pleine vitesse unifiée par défaut (sans `--precision`), DTCWT 2D intégrée (Python 3.13+) et noyaux AVX2/NEON.
- Fiabilité multiplateforme et finition UI : correctifs `maskload` fin ECC AVX2, repli GPU macro-bandes GFG/GFF, réduction ECC OpenCL/`cl_khr_fp64`, nettoyage TLS MinGW, parité flottante MSVC/Clang-CL, vidage des workers de Retouche à la fermeture, droits socket Linux, UX d'annulation d'export, isolation dossier surveillé, focus Espace en aperçu, barre de titre native, Recherche de commandes (`Ctrl+K` / `⌘K`) et synchro 12 langues/manuels.
- Mises à jour incrémentielles : les installations 2.1.6–2.2.0 éligibles sous Windows x64, macOS Apple Silicon et Linux x86-64 (2.1.7–2.2.0 sur macOS Intel) reçoivent un téléchargement delta réduit.""",
        "ru": """- Анонимный запуск и быстрое переключение по Пробелу: рабочее пространство открывается без входа (аккаунт нужен только для облачных/сообщества функций), а удержание Пробела в режиме «Шторка», ретуши общих тонов и разделённого живого предпросмотра мгновенно переключает A/B в том же масштабе и положении.
- Потоковое кольцо TIFF C++17 без GIL и повторное использование RAW: несжатые, многополосные и PackBits RGB TIFF читаются потоково с прогрессом и отменой (56 × 6.8K 16-бит RGB: OpenFocus C ~12.8 с / 2.07 GiB, OpenFocus A ~14.0 с / 2.25 GiB). RAW-стеки с ECC-выравниванием переиспользуют распакованные данные сенсора (110 ORF 20 МП: C 286 с → 182 с, B 278 с → 247 с).
- Меньший размер и быстрый запуск/выход: удалены `scipy`, `dtcwt==0.14.0`, `six`, остатки Numba/`llvmlite`, `onnxruntime.dll`, лишние `imagecodecs`/`imageio` и модули Qt6 (~30 MB экономии в распакованном пакете Windows). Выход в простое быстрее в 7.8× (425 мс → 54 мс), CLI `--help` быстрее в 3.2× (956 мс → 300 мс), холодный запуск быстрее на ~14%.
- Повышение качества и полноскоростной конвейер по умолчанию: исправлены тёмные ореолы и сдвиги цвета теней/боке в OpenFocus C и несоответствие опорного RAW-прокси в OpenFocus B; единые быстрые настройки по умолчанию (без `--precision`), встроенный 2D DTCWT (Python 3.13+) и ядра AVX2/NEON.
- Надёжность и полировка интерфейса: исправлены хвостовой `maskload` ECC AVX2, GPU-fallback макрополос GFG/GFF, редукция ECC OpenCL и защита `cl_khr_fp64`, очистка TLS в MinGW, паритет FP MSVC/Clang-CL, завершение воркеров ретуши при выходе, права сокета Linux, UX отмены экспорта, изоляция ссылок папки наблюдения, фокус Пробела в предпросмотре, тема заголовков окон, Поиск команд (`Ctrl+K` / `⌘K`) и синхронизация 12 локалей/руководств.
- Инкрементальные обновления: установки 2.1.6–2.2.0 на Windows x64, macOS Apple Silicon и Linux x86-64 (2.1.7–2.2.0 на macOS Intel) получают уменьшенный дельта-пакет.""",
        "ko": """- 익명 우선 실행 및 Space 누르기 비교 전환: 로그인 없이 바로 전체 데스크톱 작업 공간을 열 수 있으며(계정은 클라우드·커뮤니티 기능용 선택 사항), 와이프·리터치 전역 톤 와이프·라이브 프리뷰 분할 화면에서 Space를 누르고 있으면 같은 확대/이동 상태에서 A/B를 제자리에서 전환합니다.
- 제로 GIL C++17 디스크 스트리밍 TIFF 링 및 RAW 세션 재사용: 비압축·멀티스트립·PackBits RGB TIFF를 실시간 진행률과 취소 지원으로 스트리밍하며(56 × 6.8K 16비트 RGB: OpenFocus C ~12.8초 / 2.07 GiB, OpenFocus A ~14.0초 / 2.25 GiB), ECC 정합 RAW 스택은 언팩된 센서 데이터를 재사용합니다(110장 20MP ORF: C 286초 → 182초, B 278초 → 247초).
- 설치 파일 경량화 및 시작/종료 가속: `scipy`, `dtcwt==0.14.0`, `six`, 잔여 Numba/`llvmlite`, `onnxruntime.dll`, 미사용 `imagecodecs`/`imageio`, 여분 Qt6 모듈을 제거해(Windows 비압축 번들 약 30 MB 추가 절감) 유휴 종료 7.8×(425 ms → 54 ms), CLI `--help` 3.2×(956 ms → 300 ms), 콜드 스타트 약 14% 단축했습니다.
- 화질 개선 및 전속 기본 파이프라인: 미세 초점 기반 풀링으로 OpenFocus C 어두운 경계 헤일로와 그림자/보케 색 쏠림을 수정하고 OpenFocus B RAW 프록시 기준 프레임 불일치를 해소했으며, 전속 기본값(`--precision` 불필요), 내장 2D DTCWT(Python 3.13+) 및 AVX2/NEON 커널을 추가했습니다.
- 크로스 플랫폼 안정성 및 UI 개선: AVX2 ECC 꼬리 `maskload`, GFG/GFF GPU 매크로스트립 폴백, OpenCL ECC 리덕션/`cl_khr_fp64` 가드, MinGW TLS 정리, MSVC/Clang-CL 부동소수점 일관성, 리터치 종료 시 워커 회수, Linux 제어 소켓 권한, 내보내기 취소 UX, 감시 폴더 참조 격리, 라이브 프리뷰 Space 포커스, 네이티브 제목 표시줄 동기화, 명령 찾기(`Ctrl+K` / `⌘K`), 12개 언어 카탈로그/매뉴얼 동기화를 마쳤습니다.
- 앱 내 증분 업데이트: Windows x64, macOS Apple Silicon, Linux x86-64의 2.1.6–2.2.0(Intel Mac 2.1.7–2.2.0)은 더 작은 델타 업데이트를 내려받습니다.""",
        "pt": """- Início anônimo e alternância rápida com Espaço: abra todo o espaço de trabalho sem entrar em uma conta (login opcional apenas para recursos em nuvem/comunidade) e segure Espaço na visualização Cortina, tons globais do Retoque ou divisão da Prévia ao vivo para alternar A/B no mesmo zoom e posição.
- Anel TIFF streaming C++17 sem GIL e reutilização RAW: TIFFs RGB sem compressão, multitira e PackBits fazem streaming com progresso e cancelamento (56 × 6.8K RGB 16 bits: OpenFocus C ~12.8 s / 2.07 GiB, OpenFocus A ~14.0 s / 2.25 GiB). Pilhas RAW alinhadas com ECC reutilizam dados do sensor entre alinhamento e fusão (110 ORF 20 MP: C 286 s → 182 s, B 278 s → 247 s).
- Instaladores mais leves e início/saída mais rápidos: removidos `scipy`, `dtcwt==0.14.0`, `six`, sobras de Numba/`llvmlite`, `onnxruntime.dll`, `imagecodecs`/`imageio` não usados e módulos Qt6 extras (~30 MB a menos no pacote Windows descompactado). Saída ociosa 7.8× mais rápida (425 ms → 54 ms), CLI `--help` 3.2× mais rápida (956 ms → 300 ms) e início a frio ~14% mais rápido.
- Mais qualidade e pipeline padrão em velocidade máxima: corrigidos halos escuros e desvios de cor em sombras/bokeh do OpenFocus C e a referência de proxy RAW do OpenFocus B; padrões unificados em velocidade máxima (sem `--precision`), DTCWT 2D integrada (Python 3.13+) e kernels AVX2/NEON.
- Confiabilidade multiplataforma e polimento de UI: corrigidos `maskload` final ECC AVX2, fallback GPU de macrotiras GFG/GFF, redução ECC OpenCL/`cl_khr_fp64`, limpeza TLS MinGW, paridade FP MSVC/Clang-CL, drenagem de workers de Retoque ao fechar, permissões de socket Linux, UX de cancelamento de exportação, isolamento de pasta monitorada, foco Espaço na Prévia, barra de título nativa, Localizador de comandos (`Ctrl+K` / `⌘K`) e sincronização de 12 idiomas e manuais.
- Atualizações incrementais: instalações 2.1.6–2.2.0 elegíveis no Windows x64, macOS Apple Silicon e Linux x86-64 (2.1.7–2.2.0 no macOS Intel) recebem um download delta menor.""",
        "it": """- Avvio anonimo e confronto rapido con Spazio: apri l'intero spazio di lavoro senza accedere (account facoltativo solo per funzioni cloud/community) e tieni premuto Spazio in vista Wipe, toni globali di Ritocco o divisione Anteprima dal vivo per invertire A/B sul posto con lo stesso zoom e spostamento.
- Anello TIFF streaming C++17 senza GIL e riutilizzo RAW: i TIFF RGB non compressi, multi-strip e PackBits vengono letti in streaming con avanzamento e annullamento (56 × 6.8K RGB 16 bit: OpenFocus C ~12.8 s / 2.07 GiB, OpenFocus A ~14.0 s / 2.25 GiB). Gli stack RAW allineati con ECC riutilizzano i dati sensore (110 ORF 20 MP: C 286 s → 182 s, B 278 s → 247 s).
- Installer più leggeri e avvio/chiusura più rapidi: rimossi `scipy`, `dtcwt==0.14.0`, `six`, residui Numba/`llvmlite`, `onnxruntime.dll`, `imagecodecs`/`imageio` inutilizzati e moduli Qt6 extra (~30 MB risparmiati nel bundle Windows decompresso). Uscita inattiva 7.8× più veloce (425 ms → 54 ms), CLI `--help` 3.2× più veloce (956 ms → 300 ms) e avvio a freddo ~14% più rapido.
- Qualità migliore e pipeline predefinita a piena velocità: corretti aloni scuri e dominanti in ombre/bokeh di OpenFocus C e il riferimento proxy RAW di OpenFocus B; impostazioni predefinite a piena velocità (senza `--precision`), DTCWT 2D integrata (Python 3.13+) e kernel AVX2/NEON.
- Affidabilità multipiattaforma e rifiniture UI: corretti `maskload` finale ECC AVX2, fallback GPU macro-strip GFG/GFF, riduzione ECC OpenCL/`cl_khr_fp64`, pulizia TLS MinGW, parità FP MSVC/Clang-CL, chiusura worker Ritocco, permessi socket Linux, UX annullamento export, isolamento riferimenti cartella monitorata, focus Spazio in Anteprima, barra del titolo nativa, Localizzatore comandi (`Ctrl+K` / `⌘K`) e sincronizzazione di 12 lingue/manuali.
- Aggiornamenti incrementali: le installazioni 2.1.6–2.2.0 idonee su Windows x64, macOS Apple Silicon e Linux x86-64 (2.1.7–2.2.0 su macOS Intel) ricevono un download delta ridotto.""",
        "nl": """- Anoniem starten en snel wisselen met Spatie: open de volledige desktopwerkruimte zonder in te loggen (account optioneel voor cloud-/communityfuncties) en houd Spatie ingedrukt in Vegen, Retoucheer-globale-tonen of Live Preview-splitsing om A/B op dezelfde zoom en positie om te wisselen.
- Zero-GIL C++17 TIFF-streamingring en RAW-hergebruik: ongecomprimeerde, multi-strip en PackBits RGB-TIFF's streamen met live voortgang en annulering (56 × 6.8K 16-bit RGB: OpenFocus C ~12.8 s / 2.07 GiB, OpenFocus A ~14.0 s / 2.25 GiB). ECC-uitgelijnde RAW-stapels hergebruiken uitgepakte sensorgegevens (110 ORF 20 MP: C 286 s → 182 s, B 278 s → 247 s).
- Slankere pakketten en snellere start/sluiting: `scipy`, `dtcwt==0.14.0`, `six`, Numba/`llvmlite`-resten, `onnxruntime.dll`, ongebruikte `imagecodecs`/`imageio` en extra Qt6-modules verwijderd (~30 MB kleiner uitgepakt Windows-pakket). Inactief afsluiten 7.8× sneller (425 ms → 54 ms), CLI `--help` 3.2× sneller (956 ms → 300 ms) en koude start ~14% sneller.
- Betere kwaliteit en standaard op volle snelheid: donkere randhalo's en schaduw-/bokeh-kleurverschuivingen in OpenFocus C en RAW-proxy-referentieafwijking in OpenFocus B opgelost; uniforme standaard op volle snelheid (zonder `--precision`), ingebouwde 2D-DTCWT (Python 3.13+) en AVX2/NEON-kernels.
- Cross-platformbetrouwbaarheid en UI-afwerking: AVX2 ECC `maskload`-einde, GFG/GFF GPU-macrostrip-fallback, OpenCL ECC-reductie/`cl_khr_fp64`-beveiliging, MinGW TLS-opruiming, MSVC/Clang-CL FP-pariteit, Retoucheer-worker-afsluiting, Linux-socketrechten, export-annuleer-UX, referentie-isolatie in bewaakte mappen, Live Preview Spatie-focus, native titelbalksync, Command Finder (`Ctrl+K` / `⌘K`) en 12-talige catalogus-/handleidingsync.
- Incrementele updates: geschikte 2.1.6–2.2.0-installaties op Windows x64, macOS Apple Silicon en Linux x86-64 (2.1.7–2.2.0 op macOS Intel) ontvangen een kleinere delta-download.""",
        "pl": """- Anonimowe uruchamianie i szybkie przełączanie Spacją: pełne środowisko robocze otwiera się bez logowania (konto opcjonalne dla funkcji chmury/społeczności), a przytrzymanie Spacji w widoku suwaka, retuszu tonów globalnych i podziale podglądu na żywo przełącza A/B w miejscu przy tym samym powiększeniu i kadrze.
- Strumieniowy pierścień TIFF C++17 bez GIL i ponowne użycie RAW: nieskompresowane, wielopasmowe i PackBits RGB TIFF streamują się z postępem i anulowaniem (56 × 6.8K RGB 16-bit: OpenFocus C ~12.8 s / 2.07 GiB, OpenFocus A ~14.0 s / 2.25 GiB). Stosy RAW wyrównywane przez ECC ponownie używają rozpakowanych danych matrycy (110 ORF 20 MP: C 286 s → 182 s, B 278 s → 247 s).
- Lżejsze instalatory i szybszy start/zamknięcie: usunięto `scipy`, `dtcwt==0.14.0`, `six`, resztki Numba/`llvmlite`, `onnxruntime.dll`, nieużywane `imagecodecs`/`imageio` oraz zbędne moduły Qt6 (~30 MB mniejszy rozpakowany pakiet Windows). Zamykanie w spoczynku 7.8× szybsze (425 ms → 54 ms), CLI `--help` 3.2× szybsze (956 ms → 300 ms) i zimny start ~14% szybszy.
- Lepsza jakość i pełnoprędkościowy potok domyślny: naprawiono ciemne aureole i przesunięcia kolorów cieni/bokeh w OpenFocus C oraz rozbieżność klatki referencyjnej RAW w OpenFocus B; ujednolicono domyślne pełne tempo (bez `--precision`), dodano wbudowaną 2D DTCWT (Python 3.13+) i jądra AVX2/NEON.
- Niezawodność i szlify UI: naprawiono końcowe `maskload` ECC AVX2, fallback GPU makropasków GFG/GFF, redukcję ECC OpenCL/`cl_khr_fp64`, czyszczenie TLS MinGW, spójność FP MSVC/Clang-CL, zamykanie wątków Retuszu, uprawnienia gniazda Linux, UX anulowania eksportu, izolację odniesień folderu obserwowanego, fokus Spacji w podglądzie, natywną synchronizację paska tytułu, Wyszukiwarkę poleceń (`Ctrl+K` / `⌘K`) oraz synchronizację 12 lokalizacji i podręczników.
- Aktualizacje przyrostowe: kwalifikujące się instalacje 2.1.6–2.2.0 w Windows x64, macOS Apple Silicon i Linux x86-64 (2.1.7–2.2.0 w macOS Intel) otrzymują mniejszą paczkę delta.""",
    },
    "2.2.0": {
        "en": """- Single-pass zero-wait streaming alignment and fusion across all seven methods—unified across GUI, Render Queue, Batch, Watch Folder, and CLI—plus upgraded OpenFocus A/B/C quality and coarse-to-fine alignment stability.
- Pure C++17 native runtime (dropping Numba/llvmlite from installers) with new native kernels for OpenFocus A, Guided Filter, DCT, Live Preview, StackMFF-V2, and 11 Apple silicon ARM64 NEON kernels, alongside ~16+ MB leaner installers.
- ~2× faster cold startup and instant exit (~60 ms), single-open reduced-DCT JPEG previews, faster grayscale alignment/exposure matching and PNG export, GPU zero-copy device ingest and on-device live preview tracking, and tighter 8K Live Preview memory bounds.
- Redesigned unified CLI (`openfocus` and `python -m core.cli`) with zero login required, slider fusion controls with per-stack reset, streamlined registration UI (advanced options moved to Advanced Settings), and shorter default output names.
- Eligible OpenFocus 2.1.5–2.1.9 installations on Windows x64, macOS Apple silicon, and Linux x86-64 (and 2.1.7–2.1.9 on macOS Intel) can update in the app with a smaller incremental download.""",
        "zh": """- 全部 7 种融合算法接入单遍零等待流式对齐与融合管线（主界面、渲染队列、批处理、监控文件夹与 CLI 全端统一），并全面提升 OpenFocus A/B/C 通用画质与粗到精配准稳定性。
- 全面升级为纯 C++17 原生运行时（安装包移除 Numba/llvmlite），新增 OpenFocus A、Guided Filter、DCT、实时彩色预览、StackMFF-V2 原生内核及 11 个 Apple 芯片 ARM64 NEON 内核，并进一步精简 16+ MB 安装包体积。
- 冷启动提速约 2×、退出提速至 ~60 ms（窗口 <5 ms 即隐藏），新增单次打开直解 JPEG 缩略图、灰度降采样对齐/曝光匹配、更快 PNG 导出、GPU 零拷贝直入与片上实时预览追踪，并显著收紧 8K 实时预览峰值内存。
- 全新重构统一 CLI（`openfocus` 与 `python -m core.cli`，无头运行免登录），新增参数滑动条与换栈自动重置，精简主面板配准控件（详细参数移至高级设置），并缩短默认输出文件名。
- Windows x64、Apple 芯片 Mac 与 Linux x86-64 上符合条件的 OpenFocus 2.1.5–2.1.9（以及 Intel Mac 上的 2.1.7–2.1.9）均可在应用内下载更小的增量更新包。""",
        "ja": """- 全 7 種類の融合方式に待機時間ゼロの単一パス・ストリーミング位置合わせ＋融合を統合（GUI・レンダーキュー・バッチ・監視フォルダ・CLI 共通）し、OpenFocus A/B/C の画質と粗密位置合わせの安定性も向上しました。
- Numba/llvmlite を不要にした純 C++17 ネイティブ実行環境へ移行し、OpenFocus A・Guided Filter・DCT・ライブプレビュー・StackMFF-V2 用カーネルと 11 個の Apple シリコン NEON カーネルを追加。インストーラーもさらに約 16 MB 以上軽量化しました。
- コールド起動を約 2 倍高速化し終了も約 60 ms に短縮。単一オープン縮小 DCT JPEG プレビュー、グレースケール位置合わせ／露出補正、高速 PNG 書き出し、GPU ゼロコピー入力、8K ライブプレビューの省メモリ化を実現しました。
- ログイン不要で使える統合 CLI（`openfocus` / `python -m core.cli`）を全面刷新し、スライダー式パラメータ操作とスタック切替時リセット、詳細設定への位置合わせ項目整理、より簡潔な既定ファイル名を導入しました。
- 対応する Windows x64、Apple シリコン Mac、Linux x86-64 の OpenFocus 2.1.5–2.1.9（Intel Mac は 2.1.7–2.1.9）では、アプリ内から小さい差分更新を利用できます。""",
        "es": """- Alineación y fusión en streaming de una sola pasada sin espera en los siete métodos—unificadas en interfaz, cola, lotes, carpeta vigilada y CLI—junto con mayor calidad en OpenFocus A/B/C y estabilidad de alineación.
- Entorno nativo puro en C++17 (eliminando Numba/llvmlite de los instaladores) con nuevos núcleos para OpenFocus A, Guided Filter, DCT, Vista previa en vivo, StackMFF-V2 y 11 núcleos ARM64 NEON en Apple Silicon, además de instaladores >16 MB más ligeros.
- Arranque en frío ~2× más rápido y cierre instantáneo (~60 ms), vistas previas JPEG DCT en una sola apertura, alineación/exposición en escala de grises y exportación PNG más rápidas, ingesta GPU sin copias y menor pico de RAM en Vista previa en vivo 8K.
- CLI unificada rediseñada (`openfocus` y `python -m core.cli`) sin inicio de sesión, controles deslizantes de fusión con reinicio por pila, panel de registro simplificado y nombres de archivo predeterminados más cortos.
- Las instalaciones compatibles de OpenFocus 2.1.5–2.1.9 en Windows x64, macOS Apple Silicon y Linux x86-64 (y 2.1.7–2.1.9 en macOS Intel) pueden actualizarse desde la aplicación con una descarga incremental más pequeña.""",
        "de": """- Einstufiges Streaming-Ausrichten und -Fusionieren ohne Wartezeit für alle sieben Verfahren—einheitlich in GUI, Warteschlange, Stapelverarbeitung, Überwachungsordner und CLI—samt verbesserter OpenFocus-A/B/C-Qualität und stabilerer Ausrichtung.
- Reine native C++17-Laufzeit (ohne Numba/llvmlite im Installer) mit neuen Kernen für OpenFocus A, Guided Filter, DCT, Live-Vorschau, StackMFF-V2 und 11 Apple-Silicon-NEON-Kernen sowie über 16 MB schlankeren Paketen.
- Rund 2× schnellerer Kaltstart und sofortiges Beenden (~60 ms), Single-Open-DCT-JPEG-Vorschauen, schnellere Graustufen-Ausrichtung/-Belichtung und PNG-Exporte, Zero-Copy-GPU-Ingest sowie enger begrenzter 8K-Live-Vorschau-RAM.
- Neu gestaltete einheitliche CLI (`openfocus` / `python -m core.cli`) ohne Anmeldung, Schieberegler für Fusionsparameter mit Reset pro Stapel, aufgeräumte Ausrichtungs-UI und kürzere Standard-Dateinamen.
- Geeignete OpenFocus-Installationen 2.1.5–2.1.9 unter Windows x64, macOS Apple Silicon und Linux x86-64 (sowie 2.1.7–2.1.9 unter macOS Intel) können sich in der App mit einem kleineren inkrementellen Download aktualisieren.""",
        "fr": """- Alignement et fusion en streaming sans attente sur les sept méthodes—unifiés entre interface, file de rendu, traitement par lots, dossier surveillé et CLI—avec qualité OpenFocus A/B/C renforcée et alignement plus stable.
- Exécution 100 % native en C++17 (suppression de Numba/llvmlite des paquets) avec de nouveaux noyaux pour OpenFocus A, Guided Filter, DCT, Aperçu en direct, StackMFF-V2 et 11 noyaux ARM64 NEON Apple Silicon, pour des installeurs allégés de plus de 16 Mo.
- Démarrage à froid ~2× plus rapide et fermeture quasi instantanée (~60 ms), aperçus JPEG DCT en une ouverture, alignement/exposition en niveaux de gris et export PNG accélérés, transfert GPU sans copie et mémoire mieux bornée en Aperçu 8K.
- CLI unifiée entièrement refondue (`openfocus` et `python -m core.cli`) sans connexion requise, curseurs de paramètres avec réinitialisation par pile, panneau d’alignement épuré et noms de sortie plus concis.
- Les installations compatibles d’OpenFocus 2.1.5–2.1.9 sous Windows x64, macOS Apple Silicon et Linux x86-64 (et 2.1.7–2.1.9 sur macOS Intel) peuvent se mettre à jour depuis l’application avec un téléchargement incrémentiel plus léger.""",
        "ru": """- Однопроходное потоковое выравнивание и слияние без ожидания для всех семи алгоритмов — единообразно в GUI, очереди, пакетной обработке, папке наблюдения и CLI — вместе с улучшением качества OpenFocus A/B/C и точности выравнивания.
- Чисто нативная среда C++17 (без Numba/llvmlite в установщиках) с новыми ядрами для OpenFocus A, Guided Filter, DCT, живого предпросмотра, StackMFF-V2 и 11 ядрами ARM64 NEON для Apple Silicon, а также облегчением дистрибутивов более чем на 16 МБ.
- Холодный запуск ускорен ~в 2 раза, выход занимает ~60 мс; добавлено декодирование JPEG-миниатюр за одно открытие, ускорены выравнивание, выравнивание экспозиции, экспорт PNG, загрузка на GPU без копий и снижен пик ОЗУ в 8K-предпросмотре.
- Полностью переработан единый CLI (`openfocus` и `python -m core.cli`) без входа в аккаунт, добавлены ползунки параметров со сбросом для нового стека, упрощена панель выравнивания и сокращены имена выходных файлов по умолчанию.
- Совместимые установки OpenFocus 2.1.5–2.1.9 на Windows x64, macOS Apple Silicon и Linux x86-64 (а также 2.1.7–2.1.9 на macOS Intel) можно обновить в приложении с помощью меньшего инкрементального пакета.""",
        "ko": """- 7가지 모든 융합 방식에 대기 없는 단일 패스 스트리밍 정합·융합을 통합(GUI·렌더 큐·배치·감시 폴더·CLI 공통)하고 OpenFocus A/B/C 화질과 정합 안정성을 한층 높였습니다.
- 설치 패키지에서 Numba/llvmlite를 제거한 순수 C++17 네이티브 런타임으로 전환하며 OpenFocus A, Guided Filter, DCT, 실시간 미리보기, StackMFF-V2 네이티브 커널 및 Apple Silicon ARM64 NEON 커널 11종을 추가하고 설치 용량을 16 MB 이상 줄였습니다.
- 콜드 스타트 ~2배 단축과 즉시 종료(~60 ms), 단일 오픈 축소 DCT JPEG 미리보기, 빠른 그레이스케일 정합·노출 보정 및 PNG 내보내기, GPU 제로카피 입력과 8K 실시간 미리보기 메모리 절감을 구현했습니다.
- 로그인 없이 실행되는 통합 CLI(`openfocus`, `python -m core.cli`)를 전면 개편하고, 슬라이더 파라미터 제어와 스택별 초기화, 간소화된 정합 패널 및 더 짧은 기본 출력 파일명을 도입했습니다.
- Windows x64, macOS Apple Silicon, Linux x86-64의 지원되는 OpenFocus 2.1.5–2.1.9 설치(macOS Intel은 2.1.7–2.1.9)에서는 앱 안에서 더 작은 증분 패키지로 업데이트할 수 있습니다.""",
        "pt": """- Alinhamento e fusão em streaming de passagem única sem espera nos sete métodos—unificados em GUI, fila, lote, pasta monitorada e CLI—além de qualidade aprimorada no OpenFocus A/B/C e alinhamento mais estável.
- Runtime 100% nativo em C++17 (removendo Numba/llvmlite dos instaladores) com novos núcleos para OpenFocus A, Guided Filter, DCT, Prévia ao Vivo, StackMFF-V2 e 11 núcleos ARM64 NEON no Apple Silicon, deixando os instaladores >16 MB menores.
- Inicialização a frio ~2× mais rápida e encerramento instantâneo (~60 ms), prévias JPEG DCT em abertura única, alinhamento/exposição em tons de cinza e exportação PNG mais rápidos, ingestão GPU sem cópia e menor pico de RAM na Prévia 8K.
- CLI unificada redesenhada (`openfocus` e `python -m core.cli`) sem necessidade de login, controles deslizantes com redefinição por pilha, painel de registro simplificado e nomes de saída padrão mais curtos.
- Instalações compatíveis do OpenFocus 2.1.5–2.1.9 no Windows x64, macOS Apple Silicon e Linux x86-64 (e 2.1.7–2.1.9 no macOS Intel) podem atualizar no aplicativo com um download incremental menor.""",
        "it": """- Allineamento e fusione in streaming a passaggio singolo senza attesa su tutti e sette i metodi—unificati tra GUI, coda di rendering, batch, cartella monitorata e CLI—con qualità OpenFocus A/B/C migliorata e allineamento più stabile.
- Runtime nativo puro in C++17 (senza Numba/llvmlite nei pacchetti) con nuovi kernel per OpenFocus A, Guided Filter, DCT, Anteprima dal vivo, StackMFF-V2 e 11 kernel ARM64 NEON per Apple Silicon, riducendo gli installer di oltre 16 MB.
- Avvio a freddo ~2× più veloce e chiusura istantanea (~60 ms), anteprime JPEG DCT a singola apertura, allineamento/esposizione in scala di grigi ed export PNG più rapidi, acquisizione GPU zero-copy e RAM più contenuta nell’Anteprima 8K.
- CLI unificata ridisegnata (`openfocus` e `python -m core.cli`) senza login, cursori per i parametri con ripristino per stack, pannello di registrazione semplificato e nomi file predefiniti più compatti.
- Le installazioni compatibili di OpenFocus 2.1.5–2.1.9 su Windows x64, macOS Apple Silicon e Linux x86-64 (e 2.1.7–2.1.9 su macOS Intel) possono aggiornarsi dall’app con un download incrementale più piccolo.""",
        "nl": """- Enkelvoudige streaming-uitlijning en fusie zonder wachttijd voor alle zeven methoden—uniform over GUI, renderwachtrij, batch, mapbewaking en CLI—met hogere OpenFocus A/B/C-kwaliteit en stabielere uitlijning.
- Volledig native C++17-runtime (zonder Numba/llvmlite in installers) met nieuwe kernels voor OpenFocus A, Guided Filter, DCT, Live Preview, StackMFF-V2 en 11 Apple Silicon ARM64 NEON-kernels, plus ruim 16 MB kleinere pakketten.
- ~2× snellere koude start en direct afsluiten (~60 ms), JPEG-DCT-voorvertoningen in één bestandsopening, snellere grijswaardenuitlijning/-belichting en PNG-export, zero-copy GPU-invoer en strakker 8K Live Preview-geheugengebruik.
- Vernieuwde uniforme CLI (`openfocus` en `python -m core.cli`) zonder inloggen, schuifregelaars met reset per stack, opgeruimd uitlijnpaneel en kortere standaard bestandsnamen.
- Geschikte installaties van OpenFocus 2.1.5–2.1.9 op Windows x64, macOS Apple Silicon en Linux x86-64 (en 2.1.7–2.1.9 op macOS Intel) kunnen in de app bijwerken met een kleinere incrementele download.""",
        "pl": """- Jednoprzebiegowe strumieniowe wyrównywanie i fuzja bez czekania dla wszystkich siedmiu metod — spójne w GUI, kolejce, przetwarzaniu wsadowym, folderze obserwowanym i CLI — wraz z wyższą jakością OpenFocus A/B/C i stabilniejszym wyrównaniem.
- Czysto natywne środowisko C++17 (bez Numba/llvmlite w instalatorach) z nowymi jądrami dla OpenFocus A, Guided Filter, DCT, Podglądu na żywo, StackMFF-V2 i 11 jądrami Apple Silicon ARM64 NEON oraz instalatorami lżejszymi o ponad 16 MB.
- ~2× szybszy zimny start i natychmiastowe zamykanie (~60 ms), podglądy JPEG DCT przy jednym otwarciu pliku, szybsze wyrównywanie w skali szarości, dopasowanie ekspozycji i eksport PNG, zero-copy GPU oraz niższy szczyt RAM w Podglądzie 8K.
- Przebudowane ujednolicone CLI (`openfocus` i `python -m core.cli`) bez logowania, suwaki parametrów z resetem dla nowego stosu, uproszczony panel wyrównywania i krótsze domyślne nazwy plików.
- Zgodne instalacje OpenFocus 2.1.5–2.1.9 w systemach Windows x64, macOS Apple Silicon i Linux x86-64 (oraz 2.1.7–2.1.9 na macOS Intel) mogą aktualizować się z aplikacji za pomocą mniejszej paczki przyrostowej.""",
    },
    "2.1.9": {
        "en": """- Bounded-memory 8K and 300-frame fusion with new native C++17 kernels across Guided Filter, GFG-FGF, DTCWT, and OpenFocus B, plus faster OpenFocus A CPU fusion and parallel JPEG loading.
- Fixed OpenFocus A dark-background rendering with real smoothing on CPU, GPU, and Live Preview, streamlined OpenFocus A/B/C parameter controls, and added compact parameter tags to default output filenames.
- Fixed the Live Preview Large-mode resolution cap and image-preparation bottleneck, normalized render progress to total frame count across all fusion methods, and fixed nine desktop and export reliability bugs.
- Added Command Palette (Ctrl+K) and searchable Advanced Settings, and refined preview and status layout across dialogs.
- Eligible OpenFocus 2.1.4–2.1.8 installations on Windows x64, macOS Apple silicon, and Linux x86-64 (and 2.1.7–2.1.8 on macOS Intel) can update in the app with a smaller incremental download.""",
        "zh": """- Guided Filter、GFG-FGF、DTCWT 与 OpenFocus B 全面实现 8K/300 帧有界内存融合并新增原生 C++17 加速内核，同时大幅提升 OpenFocus A CPU 融合与并行 JPEG 加载速度。
- 修复 OpenFocus A 暗部发灰斑块并在 CPU、GPU 与实时预览中接入真实平滑参数，统一 OpenFocus A/B/C 参数面板，默认导出文件名新增简明参数标签。
- 修复实时预览“大”尺寸分辨率异常偏小与图像准备缓慢问题，统一全部融合算法左下角进度分母为总张数，并修复九项桌面端与导出稳定性问题。
- 新增命令面板（Ctrl+K）与可搜索的高级设置，优化多个对话框的预览与状态布局。
- Windows x64、Apple 芯片 Mac 与 Linux x86-64 上符合条件的 OpenFocus 2.1.4–2.1.8（以及 Intel Mac 上的 2.1.7–2.1.8）均可在应用内下载更小的增量更新包。""",
        "ja": """- Guided Filter、GFG-FGF、DTCWT、OpenFocus B で 8K・300 枚スタックの有界メモリ処理とネイティブ C++17 カーネルを導入し、OpenFocus A の CPU 融合と並列 JPEG 読み込みも高速化しました。
- OpenFocus A の暗部アーティファクトを修正して CPU・GPU・ライブプレビューで平滑化を有効化し、OpenFocus A/B/C の設定項目を整理するとともに、既定の出力ファイル名にパラメータタグを追加しました。
- ライブプレビュー「大」サイズの解像度低下と準備遅延を修正し、すべての融合方式で進捗表示の分母を総枚数に統一したほか、デスクトップと書き出しの 9 件の不具合を修正しました。
- コマンドパレット（Ctrl+K）と検索可能な詳細設定を追加し、各ダイアログのプレビューとステータス表示を改善しました。
- 対応する Windows x64、Apple シリコン Mac、Linux x86-64 の OpenFocus 2.1.4–2.1.8（Intel Mac は 2.1.7–2.1.8）では、アプリ内から小さい差分更新を利用できます。""",
        "es": """- Fusión con memoria acotada para pilas 8K de 300 fotogramas y nuevos núcleos nativos C++17 en Guided Filter, GFG-FGF, DTCWT y OpenFocus B, además de fusión CPU más rápida en OpenFocus A y carga JPEG en paralelo.
- Corregido el renderizado de fondos oscuros en OpenFocus A con suavizado real en CPU, GPU y Vista previa en vivo, controles simplificados en OpenFocus A/B/C y etiquetas compactas de parámetros en los nombres de salida predeterminados.
- Corregido el límite de resolución en el modo Grande de Vista previa en vivo y el cuello de botella al preparar imágenes, unificado el denominador de progreso al total de fotogramas en todos los métodos y resueltos nueve fallos de escritorio y exportación.
- Añadida la paleta de comandos (Ctrl+K) y búsqueda en Ajustes avanzados, con diseño mejorado de vistas previas y estado en los diálogos.
- Las instalaciones compatibles de OpenFocus 2.1.4–2.1.8 en Windows x64, macOS Apple Silicon y Linux x86-64 (y 2.1.7–2.1.8 en macOS Intel) pueden actualizarse desde la aplicación con una descarga incremental más pequeña.""",
        "de": """- Begrenzter Speicherverbrauch bei 8K- und 300-Bilder-Stapeln mit neuen nativen C++17-Kernen für Guided Filter, GFG-FGF, DTCWT und OpenFocus B sowie schnellerer OpenFocus-A-CPU-Fusion und parallelem JPEG-Laden.
- Fehlerhafte dunkle Hintergründe in OpenFocus A behoben und echte Glättung auf CPU, GPU und Live-Vorschau aktiviert, Parameter von OpenFocus A/B/C vereinheitlicht und kompakte Parameter-Tags zu den Standard-Dateinamen hinzugefügt.
- Auflösungslimit im Modus „Groß“ der Live-Vorschau und Engpass bei der Bildvorbereitung behoben, den Fortschrittsnenner über alle Verfahren auf die Gesamtbildzahl vereinheitlicht und neun Desktop- sowie Exportfehler beseitigt.
- Befehlspalette (Strg+K) und durchsuchbare Erweiterte Einstellungen hinzugefügt sowie Vorschau- und Statuslayout in Dialogen verfeinert.
- Geeignete OpenFocus-Installationen 2.1.4–2.1.8 unter Windows x64, macOS Apple Silicon und Linux x86-64 (sowie 2.1.7–2.1.8 unter macOS Intel) können sich in der App mit einem kleineren inkrementellen Download aktualisieren.""",
        "fr": """- Fusion à mémoire bornée pour les piles 8K de 300 images avec nouveaux noyaux C++17 natifs pour Guided Filter, GFG-FGF, DTCWT et OpenFocus B, ainsi qu’une fusion CPU OpenFocus A et un chargement JPEG parallèle plus rapides.
- Correction des zones sombres délavées dans OpenFocus A avec lissage réel sur CPU, GPU et Aperçu en direct, contrôles unifiés pour OpenFocus A/B/C et ajout de balises compactes de paramètres dans les noms de fichiers par défaut.
- Correction du plafond de résolution en mode Grand de l’Aperçu en direct et du ralentissement de préparation d’images, normalisation du dénominateur de progression au nombre total d’images pour toutes les méthodes et correction de neuf bogues bureau et export.
- Ajout de la palette de commandes (Ctrl+K), de la recherche dans les Paramètres avancés et d’une mise en page affinée des boîtes de dialogue.
- Les installations compatibles d’OpenFocus 2.1.4–2.1.8 sous Windows x64, macOS Apple Silicon et Linux x86-64 (et 2.1.7–2.1.8 sur macOS Intel) peuvent se mettre à jour depuis l’application avec un téléchargement incrémentiel plus léger.""",
        "ru": """- Ограниченное потребление памяти на 8K-стеках из 300 кадров и новые нативные ядра C++17 для Guided Filter, GFG-FGF, DTCWT и OpenFocus B, а также ускорение CPU-слияния OpenFocus A и параллельной загрузки JPEG.
- Исправлены светлые пятна на тёмном фоне в OpenFocus A с реальным сглаживанием на CPU, GPU и в живом предпросмотре, упорядочены параметры OpenFocus A/B/C и добавлены компактные теги параметров в имена выходных файлов по умолчанию.
- Исправлено заниженное разрешение режима «Большой» в живом предпросмотре и замедление подготовки изображений, знаменатель прогресса приведён к общему числу кадров во всех алгоритмах, а также исправлено девять ошибок интерфейса и экспорта.
- Добавлены палитра команд (Ctrl+K) и поиск в расширенных настройках, улучшена компоновка предпросмотра и статусов в диалогах.
- Совместимые установки OpenFocus 2.1.4–2.1.8 на Windows x64, macOS Apple Silicon и Linux x86-64 (а также 2.1.7–2.1.8 на macOS Intel) можно обновить в приложении с помощью меньшего инкрементального пакета.""",
        "ko": """- Guided Filter, GFG-FGF, DTCWT, OpenFocus B에 8K·300프레임 제한 메모리 융합과 네이티브 C++17 커널을 도입했으며 OpenFocus A CPU 융합과 병렬 JPEG 로딩도 빨라졌습니다.
- OpenFocus A 어두운 배경 번짐 현상을 수정해 CPU·GPU·실시간 미리보기에 실제 스무딩을 적용하고, OpenFocus A/B/C 파라미터 구성을 정리했으며 기본 출력 파일명에 간결한 파라미터 태그를 추가했습니다.
- 실시간 미리보기 ‘크게’ 모드의 해상도 저하와 이미지 준비 병목을 해결하고, 모든 융합 방식의 진행률 분모를 전체 프레임 수로 통일했으며 데스크톱 및 내보내기 오류 9건을 수정했습니다.
- 명령 팔레트(Ctrl+K)와 검색 가능한 고급 설정을 추가하고 대화상자의 미리보기 및 상태 배치를 개선했습니다.
- Windows x64, macOS Apple Silicon, Linux x86-64의 지원되는 OpenFocus 2.1.4–2.1.8 설치(macOS Intel은 2.1.7–2.1.8)에서는 앱 안에서 더 작은 증분 패키지로 업데이트할 수 있습니다.""",
        "pt": """- Fusão com memória limitada para pilhas 8K de 300 quadros com novos núcleos nativos C++17 em Guided Filter, GFG-FGF, DTCWT e OpenFocus B, além de fusão CPU mais rápida no OpenFocus A e carregamento JPEG paralelo.
- Corrigidos artefatos em fundos escuros no OpenFocus A com suavização real em CPU, GPU e Prévia ao Vivo, controles simplificados em OpenFocus A/B/C e rótulos compactos de parâmetros nos nomes de arquivo padrão.
- Corrigido o limite de resolução no modo Grande da Prévia ao Vivo e o gargalo na preparação de imagens, padronizado o denominador de progresso para o total de quadros em todos os métodos e corrigidos nove erros de desktop e exportação.
- Adicionadas a Paleta de Comandos (Ctrl+K) e busca nas Configurações Avançadas, com melhorias de prévia e status nos diálogos.
- Instalações compatíveis do OpenFocus 2.1.4–2.1.8 no Windows x64, macOS Apple Silicon e Linux x86-64 (e 2.1.7–2.1.8 no macOS Intel) podem atualizar no aplicativo com um download incremental menor.""",
        "it": """- Fusione a memoria limitata per stack 8K da 300 fotogrammi con nuovi kernel nativi C++17 per Guided Filter, GFG-FGF, DTCWT e OpenFocus B, oltre a fusione CPU più rapida per OpenFocus A e caricamento JPEG parallelo.
- Risolte le macchie sugli sfondi scuri in OpenFocus A con levigatura reale su CPU, GPU e Anteprima dal vivo, semplificati i controlli di OpenFocus A/B/C e aggiunti tag compatti dei parametri nei nomi file predefiniti.
- Risolti il limite di risoluzione in modalità Grande dell’Anteprima dal vivo e il collo di bottiglia nella preparazione immagini, uniformato il denominatore di avanzamento al numero totale di fotogrammi per tutti i metodi e corretti nove bug desktop ed export.
- Aggiunta la tavolozza comandi (Ctrl+K) e la ricerca nelle Impostazioni avanzate, con anteprime e stati più chiari nei dialoghi.
- Le installazioni compatibili di OpenFocus 2.1.4–2.1.8 su Windows x64, macOS Apple Silicon e Linux x86-64 (e 2.1.7–2.1.8 su macOS Intel) possono aggiornarsi dall’app con un download incrementale più piccolo.""",
        "nl": """- Begrensd geheugengebruik voor 8K- en 300-beelds stacks met nieuwe native C++17-kernels voor Guided Filter, GFG-FGF, DTCWT en OpenFocus B, plus snellere OpenFocus A CPU-fusie en parallel JPEG-laden.
- Melkachtige donkere achtergronden in OpenFocus A verholpen met echte verzachting op CPU, GPU en Live Preview, OpenFocus A/B/C-parameters vereenvoudigd en compacte parametertags toegevoegd aan standaard bestandsnamen.
- De resolutiebeperking in de modus Groot van Live Preview en vertraging bij beeldvoorbereiding opgelost, de voortgangsnoemer over alle methoden gelijkgesteld aan het totaal aantal frames en negen desktop- en exportbugs verholpen.
- Opdrachtenpalet (Ctrl+K) en doorzoekbare Geavanceerde instellingen toegevoegd, met verbeterde voorbeelden en statusweergave in dialoogvensters.
- Geschikte installaties van OpenFocus 2.1.4–2.1.8 op Windows x64, macOS Apple Silicon en Linux x86-64 (en 2.1.7–2.1.8 op macOS Intel) kunnen in de app bijwerken met een kleinere incrementele download.""",
        "pl": """- Fuzja z ograniczonym zużyciem pamięci dla stosów 8K po 300 klatek oraz nowe natywne jądra C++17 dla Guided Filter, GFG-FGF, DTCWT i OpenFocus B, a także szybsza fuzja CPU OpenFocus A i równoległe wczytywanie JPEG.
- Naprawiono rozjaśnione plamy na ciemnym tle w OpenFocus A z rzeczywistym wygładzaniem na CPU, GPU i w Podglądzie na żywo, uproszczono parametry OpenFocus A/B/C oraz dodano zwięzłe znaczniki parametrów do domyślnych nazw plików.
- Naprawiono zaniżoną rozdzielczość trybu Duży w Podglądzie na żywo oraz spowolnienie przygotowania obrazów, ujednolicono mianownik postępu do całkowitej liczby klatek we wszystkich metodach i usunięto dziewięć błędów interfejsu oraz eksportu.
- Dodano paletę poleceń (Ctrl+K) i wyszukiwanie w Ustawieniach zaawansowanych oraz dopracowano układ podglądu i statusu w oknach dialogowych.
- Zgodne instalacje OpenFocus 2.1.4–2.1.8 w systemach Windows x64, macOS Apple Silicon i Linux x86-64 (oraz 2.1.7–2.1.8 na macOS Intel) mogą aktualizować się z aplikacji za pomocą mniejszej paczki przyrostowej.""",
    },
    "2.1.8": {
        "en": """- OpenFocus alignment is now the desktop default with refined accuracy and streaming memory efficiency, keeping ECC and archived Homography options available.
- Major speed and memory reductions across OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT, and StackMFF V4 on 8K and multi-hundred-frame stacks, plus native ARM64 NEON SIMD on Apple silicon and Linux aarch64.
- Live Preview now supports all classical methods, progressive render previews update on the canvas while fusing, and Sensor Cleanup moves to Render Settings with single-frame post-fusion denoising.
- Faster RAW previews and broader camera support, cancellable streaming large-image exports, bounded output history RAM, and fewer false memory rejections on 16 GB+ machines.
- Eligible OpenFocus 2.1.7 installations on Windows x64, macOS (Apple silicon and Intel), and Linux x86-64 can update in the app with a smaller download.""",
        "zh": """- OpenFocus 配准成为新的桌面端默认配准方式，精修精度更高、流式内存占用更低，同时继续保留 ECC 及归档的单应性配准选项。
- OpenFocus A/B/C、Guided Filter、GFG-FGF、DCT、DTCWT 与 StackMFF V4 在 8K 与数百帧大栈上全面提速并大幅降低峰值内存，并在 Apple 芯片 Mac 与 Linux ARM64 上新增原生 NEON SIMD 加速。
- 实时预览现已覆盖全部经典算法，融合过程支持主画布渐进式实时预览；传感器清理移至渲染设置，传感器降噪改为对融合结果单帧去噪。
- 全面升级 RAW 预览提取与相机格式支持，修复大尺寸结果导出卡死问题并支持随时取消，限制输出历史内存占用，减少 16 GB 以上机型的内存误拒。
- Windows x64、macOS（Apple 芯片与 Intel）及 Linux x86-64 上符合条件的 OpenFocus 2.1.7 均可在应用内下载体积更小的增量更新包。""",
        "ja": """- OpenFocus 位置合わせがデスクトップ版の新しいデフォルトとなり、精度と省メモリ性が向上しました。ECC やアーカイブ済みのホモグラフィ方式も引き続き利用できます。
- OpenFocus A/B/C、Guided Filter、GFG-FGF、DCT、DTCWT、StackMFF V4 の 8K・数百枚スタック処理が大幅に高速化・省メモリ化され、Apple シリコンおよび Linux ARM64 向けのネイティブ NEON SIMD にも対応しました。
- ライブプレビューがすべての従来方式に対応し、融合中の段階的なプレビュー表示を追加しました。センサークリーニングはレンダリング設定へ移動し、融合後の単一フレームに対してノイズ除去を行います。
- RAW プレビュー抽出と対応カメラを拡充し、大容量画像書き出しのフリーズ解消とキャンセル対応、出力履歴メモリの制限、16 GB 以上環境でのメモリ誤判定を改善しました。
- 対応する Windows x64、macOS（Apple シリコンおよび Intel）、Linux x86-64 の OpenFocus 2.1.7 では、アプリ内から容量の小さい差分更新を利用できます。""",
        "es": """- La alineación OpenFocus pasa a ser la opción predeterminada de escritorio con mayor precisión y uso de memoria en streaming, manteniendo disponibles ECC y las opciones archivadas de homografía.
- Grandes mejoras de velocidad y consumo de memoria en OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT y StackMFF V4 para pilas 8K y de cientos de fotogramas, además de SIMD NEON nativo en Apple Silicon y Linux ARM64.
- La vista previa en vivo ahora admite todos los métodos clásicos, el lienzo muestra avances progresivos durante la fusión y la limpieza del sensor pasa a los ajustes de renderizado con reducción de ruido posterior en un solo fotograma.
- Vistas previas RAW más rápidas y mayor compatibilidad de cámaras, exportación en streaming cancelable para imágenes grandes, historial de resultados con límite de RAM y menos rechazos falsos de memoria en equipos de 16 GB o más.
- Las instalaciones compatibles de OpenFocus 2.1.7 en Windows x64, macOS (Apple Silicon e Intel) y Linux x86-64 pueden actualizarse desde la aplicación con una descarga más pequeña.""",
        "de": """- Die OpenFocus-Ausrichtung ist jetzt die neue Desktop-Standardeinstellung mit verbesserter Genauigkeit und sparsamem Streaming-Speicher; ECC und archivierte Homografie-Optionen bleiben verfügbar.
- Deutlich höhere Geschwindigkeit und geringerer Spitzen-RAM bei OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT und StackMFF V4 auf 8K- und großen Bildstapeln sowie natives ARM64-NEON-SIMD auf Apple Silicon und Linux ARM64.
- Die Live-Vorschau unterstützt jetzt alle klassischen Verfahren, während der Fusion erscheinen progressive Vorschauen direkt auf der Arbeitsfläche, und die Sensorreinigung wandert in die Rendereinstellungen mit Entrauschung des fertigen Bildes.
- Schnellere RAW-Vorschauen und breitere Kameraunterstützung, abbrechbare Streaming-Exporte für große Dateien, begrenzter RAM für den Ausgabeverlauf und weniger unnötige Speicherablehnungen auf Systemen ab 16 GB RAM.
- Geeignete OpenFocus-2.1.7-Installationen unter Windows x64, macOS (Apple Silicon und Intel) sowie Linux x86-64 können sich in der App mit einem kleineren Download aktualisieren.""",
        "fr": """- L’alignement OpenFocus devient le mode par défaut sur ordinateur avec une précision affinée et une empreinte mémoire réduite en flux continu, tout en conservant ECC et les options d’homographie archivées.
- Gains majeurs de vitesse et de mémoire vive pour OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT et StackMFF V4 sur les piles 8K et de plusieurs centaines d’images, avec accélération native ARM64 NEON sur Apple Silicon et Linux ARM64.
- L’aperçu en direct prend désormais en charge toutes les méthodes classiques, un aperçu progressif s’affiche pendant la fusion et le nettoyage du capteur rejoint les réglages de rendu avec débruitage sur l’image finale.
- Aperçus RAW plus rapides et prise en charge élargie des boîtiers, exports en flux annulables pour les très grandes images, historique de sortie borné en RAM et moins de refus mémoire injustifiés dès 16 Go de RAM.
- Les installations compatibles d’OpenFocus 2.1.7 sous Windows x64, macOS (Apple Silicon et Intel) et Linux x86-64 peuvent se mettre à jour depuis l’application avec un téléchargement plus léger.""",
        "ru": """- Выравнивание OpenFocus стало методом по умолчанию в настольном приложении с повышенной точностью и потоковым расходом памяти; ECC и архивные методы гомографии остаются доступны.
- Значительно ускорены и оптимизированы по памяти OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT и StackMFF V4 на стеках 8K и в сотни кадров, а для Apple Silicon и Linux ARM64 добавлено нативное ускорение NEON SIMD.
- Живой предпросмотр теперь поддерживает все классические алгоритмы, во время слияния отображается прогрессивный предпросмотр на холсте, а очистка матрицы перенесена в настройки рендеринга с шумоподавлением готового кадра.
- Ускорен просмотр RAW и расширена поддержка камер, экспорт больших изображений стал потоковым и отменяемым, ограничена память истории результатов и сокращены ложные отказы по памяти на системах от 16 ГБ ОЗУ.
- Совместимые установки OpenFocus 2.1.7 на Windows x64, macOS (Apple Silicon и Intel) и Linux x86-64 можно обновить из приложения с меньшим объёмом загрузки.""",
        "ko": """- OpenFocus 정합이 향상된 정밀도와 스트리밍 메모리 효율을 갖춘 새 데스크톱 기본값이 되었으며, ECC 및 보관된 호모그래피 옵션도 계속 사용할 수 있습니다.
- 8K 및 수백 프레임 대용량 스택에서 OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT, StackMFF V4의 속도와 최대 메모리 사용량을 크게 개선했고, Apple Silicon 및 Linux ARM64용 네이티브 NEON SIMD를 추가했습니다.
- 실시간 미리보기가 모든 클래식 방식을 지원하며 융합 중 점진적 미리보기를 캔버스에 표시합니다. 센서 정리는 렌더링 설정으로 이동해 융합 결과 단일 프레임에 노이즈 제거를 적용합니다.
- 더 빠른 RAW 미리보기와 확장된 카메라 지원, 중단 가능한 대용량 스트리밍 내보내기, 출력 기록 메모리 상한 적용 및 16 GB 이상 환경의 메모리 오탐 감소를 제공합니다.
- Windows x64, macOS(Apple Silicon 및 Intel), Linux x86-64의 지원되는 OpenFocus 2.1.7 설치에서는 앱 안에서 더 작은 파일을 내려받아 업데이트할 수 있습니다.""",
        "pt": """- O alinhamento OpenFocus agora é o padrão no desktop, com precisão refinada e uso eficiente de memória em streaming, mantendo ECC e as opções arquivadas de homografia disponíveis.
- Grandes ganhos de velocidade e redução no pico de RAM em OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT e StackMFF V4 em pilhas 8K e com centenas de quadros, além de SIMD NEON nativo no Apple Silicon e Linux ARM64.
- A Prévia ao Vivo agora suporta todos os métodos clássicos, prévias progressivas aparecem na tela durante a fusão e a Limpeza de Sensor passou para os Ajustes de Renderização com redução de ruído no quadro final.
- Prévias RAW mais rápidas e suporte ampliado a câmeras, exportação em streaming cancelável para imagens grandes, limite de RAM no histórico de saídas e menos recusas indevidas de memória em máquinas com 16 GB ou mais.
- As instalações compatíveis do OpenFocus 2.1.7 no Windows x64, macOS (Apple Silicon e Intel) e Linux x86-64 podem ser atualizadas pelo aplicativo com um download menor.""",
        "it": """- L’allineamento OpenFocus è ora l’impostazione predefinita su desktop con precisione migliorata e gestione della memoria in streaming, mantenendo disponibili ECC e le opzioni di omografia archiviate.
- Notevoli miglioramenti di velocità e picco di RAM per OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT e StackMFF V4 su stack 8K e da centinaia di fotogrammi, oltre a SIMD NEON nativo su Apple Silicon e Linux ARM64.
- L’anteprima dal vivo supporta ora tutti i metodi classici, la tela mostra anteprime progressive durante la fusione e la Pulizia sensore si sposta nelle Impostazioni di rendering con denoising sul fotogramma finale.
- Anteprime RAW più rapide e maggiore compatibilità fotocamere, esportazioni in streaming annullabili per immagini grandi, cronologia risultati con limite di RAM e meno rifiuti di memoria su sistemi da 16 GB o più.
- Le installazioni compatibili di OpenFocus 2.1.7 su Windows x64, macOS (Apple Silicon e Intel) e Linux x86-64 possono aggiornarsi dall’app con un download più piccolo.""",
        "nl": """- OpenFocus-uitlijning is nu de nieuwe desktopstandaard met verfijnde nauwkeurigheid en zuinig streaming-geheugengebruik; ECC en gearchiveerde homografie-opties blijven beschikbaar.
- Grote snelheidswinst en lager piekgeheugen bij OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT en StackMFF V4 op 8K- en grote stacks, plus native ARM64 NEON SIMD op Apple Silicon en Linux ARM64.
- Live Preview ondersteunt nu alle klassieke methoden, tijdens het fuseren verschijnen progressieve voorbeelden op het canvas en Sensorreiniging verhuist naar Renderinstellingen met ruisonderdrukking op het eindbeeld.
- Snellere RAW-voorbeelden en bredere camera-ondersteuning, annuleerbare streaming-exports voor grote bestanden, begrensd geheugen voor uitvoergeschiedenis en minder onterechte geheugenweigeringen vanaf 16 GB RAM.
- Geschikte installaties van OpenFocus 2.1.7 op Windows x64, macOS (Apple Silicon en Intel) en Linux x86-64 kunnen vanuit de app bijwerken met een kleinere download.""",
        "pl": """- Wyrównywanie OpenFocus jest teraz nowym ustawieniem domyślnym w wersji desktopowej z wyższą precyzją i strumieniowym zarządzaniem pamięcią, przy zachowaniu ECC oraz archiwalnych opcji homografii.
- Duże przyspieszenie i niższe szczytowe zużycie RAM w OpenFocus A/B/C, Guided Filter, GFG-FGF, DCT, DTCWT i StackMFF V4 na stosach 8K i kilkusetklatkowych oraz natywne ARM64 NEON SIMD na Apple Silicon i Linux ARM64.
- Podgląd na żywo obsługuje teraz wszystkie metody klasyczne, podczas fuzji wyświetlany jest progresywny podgląd na płótnie, a Czyszczenie matrycy przeniesiono do Ustawień renderowania z odszumianiem gotowej klatki.
- Szybsze podglądy RAW i szersza obsługa aparatów, strumieniowy eksport dużych obrazów z możliwością anulowania, ograniczenie RAM dla historii wyników oraz mniej fałszywych odmów pamięci na komputerach z 16 GB RAM i więcej.
- Zgodne instalacje OpenFocus 2.1.7 w systemach Windows x64, macOS (Apple Silicon i Intel) oraz Linux x86-64 można zaktualizować z aplikacji, pobierając mniejszy pakiet.""",
    },
    "2.1.7": {
        "en": """- Method Compare opens with a large preview you can resize by dragging the splitter; the settings stay in their own scrolling area. Zooming out on the main canvas now keeps your panned position.
- Rendering and registration are faster. Precision is bit-exact by default; pass `--precision fast` to enable approximate computing.
- Native macOS Intel (x86-64) builds are available for the first time as full downloads.
- Eligible OpenFocus 2.1.6 installations on Windows x64, macOS with Apple silicon, and Linux x86-64 can update in the app with a smaller download. Intel Macs use the full package in this release.""",
        "zh": """- 方法对比默认显示大面积预览，可拖动分隔条调整设置区高度；设置区独立滚动。主画布缩小后不再弹回中心，保留平移位置。
- 渲染与配准速度更快。默认采用 bit-exact 精度；使用 `--precision fast` 可显式启用近似计算。
- macOS Intel（x86-64）首次提供完整安装包与便携包下载。
- Windows x64、Apple 芯片 Mac 和 Linux x86-64 上符合条件的 OpenFocus 2.1.6 可在应用内下载体积更小的增量包。Intel Mac 本次使用完整包更新。""",
        "ja": """- 方法比較は大きいプレビューで開き、区切りバーをドラッグして高さを調整できます。設定は独立してスクロールします。メインキャンバスを縮小しても、移動した位置が中心に戻らなくなります。
- レンダリングと位置合わせが高速化しました。精度はデフォルトで bit-exact です。近似計算を使う場合は `--precision fast` を明示してください。
- macOS Intel（x86-64）版が初めて完全パッケージとして提供されます。
- 対応する Windows x64、Apple シリコン搭載 Mac、Linux x86-64 の OpenFocus 2.1.6 では、アプリ内から容量の小さい差分更新を利用できます。Intel Mac では完全パッケージで更新します。""",
        "es": """- La comparación de métodos se abre con una vista previa grande que puedes redimensionar arrastrando el divisor; los ajustes se desplazan en su propia área. Al reducir el zoom en el lienzo principal, la posición desplazada se conserva.
- La renderización y el registro son más rápidos. La precisión es bit-exact por defecto; pasa `--precision fast` para activar los cálculos aproximados.
- Las compilaciones nativas para macOS Intel (x86-64) están disponibles por primera vez como paquetes completos.
- Las instalaciones compatibles de OpenFocus 2.1.6 en Windows x64, macOS con Apple Silicon y Linux x86-64 pueden actualizarse desde la aplicación con una descarga más pequeña. En esta versión, los Mac Intel usan el paquete completo.""",
        "de": """- Der Methodenvergleich öffnet mit einer großen Vorschau, deren Höhe sich per Trennleiste anpassen lässt; die Einstellungen scrollen in ihrem eigenen Bereich. Beim Herauszoomen bleibt die verschobene Ansicht auf der Hauptfläche erhalten.
- Rendern und Ausrichtung sind schneller. Die Standardpräzision ist bit-exact; mit `--precision fast` aktivierst du explizit die angenäherten Berechnungen.
- Native macOS-Intel-Builds (x86-64) sind erstmals als vollständige Downloads verfügbar.
- Geeignete OpenFocus-2.1.6-Installationen unter Windows x64, macOS mit Apple-Chip und Linux x86-64 können sich in der App mit einem kleineren Download aktualisieren. Intel-Macs verwenden in dieser Version das vollständige Paket.""",
        "fr": """- La comparaison des méthodes s’ouvre sur un grand aperçu redimensionnable en faisant glisser le séparateur ; les réglages défilent dans leur propre zone. En zoomant arrière sur le canevas principal, la position déplacée est conservée.
- Le rendu et l’alignement sont plus rapides. La précision par défaut est bit-exact ; passe `--precision fast` pour activer explicitement les calculs approximatifs.
- Les builds natifs macOS Intel (x86-64) sont disponibles pour la première fois en téléchargements complets.
- Les installations compatibles d’OpenFocus 2.1.6 sous Windows x64, macOS avec puce Apple et Linux x86-64 peuvent se mettre à jour depuis l’application avec un téléchargement plus léger. Cette version utilise le paquet complet sur Mac Intel.""",
        "ru": """- Сравнение методов открывается с большой областью предпросмотра, высоту которой можно менять перетаскиванием разделителя; настройки прокручиваются в своей области. При уменьшении масштаба на главном холсте смещённое положение сохраняется.
- Рендеринг и выравнивание стали быстрее. Точность по умолчанию — bit-exact; передайте `--precision fast`, чтобы явно включить приближённые вычисления.
- Нативные сборки для macOS Intel (x86-64) впервые доступны в виде полных пакетов.
- Совместимые установки OpenFocus 2.1.6 на Windows x64, macOS с чипом Apple и Linux x86-64 можно обновить из приложения с меньшим объёмом загрузки. В этой версии Mac Intel обновляются полным пакетом.""",
        "ko": """- 방법 비교는 큰 미리보기로 열리며 구분선을 끌어 높이를 조절할 수 있습니다. 설정은 별도 영역에서 스크롤됩니다. 메인 캔버스에서 축소해도 이동한 위치가 유지됩니다.
- 렌더링과 정합 속도가 빨라졌습니다. 기본 정밀도는 bit-exact이며, 근사 계산을 쓰려면 `--precision fast`를 명시하세요.
- macOS Intel(x86-64)용 네이티브 빌드가 완전 패키지로 처음 제공됩니다.
- Windows x64, Apple Silicon Mac, Linux x86-64의 지원되는 OpenFocus 2.1.6 설치에서는 앱 안에서 더 작은 파일을 내려받아 업데이트할 수 있습니다. 이번 버전에서 Intel Mac은 전체 패키지를 사용합니다.""",
        "pt": """- A comparação de métodos abre com uma prévia grande que você pode redimensionar arrastando o divisor; os ajustes rolam em sua própria área. Ao reduzir o zoom na tela principal, a posição deslocada é mantida.
- A renderização e o alinhamento estão mais rápidos. A precisão padrão é bit-exact; passe `--precision fast` para ativar explicitamente os cálculos aproximados.
- Compilações nativas para macOS Intel (x86-64) estão disponíveis pela primeira vez como downloads completos.
- As instalações compatíveis do OpenFocus 2.1.6 no Windows x64, macOS com Apple Silicon e Linux x86-64 podem ser atualizadas pelo aplicativo com um download menor. Nesta versão, Macs Intel usam o pacote completo.""",
        "it": """- Il confronto tra metodi si apre con un'anteprima grande ridimensionabile trascinando il divisore; le impostazioni scorrono nella propria area. Riducendo lo zoom sulla tela principale, la posizione spostata viene mantenuta.
- Rendering e allineamento sono più veloci. La precisione predefinita è bit-exact; passa `--precision fast` per attivare esplicitamente i calcoli approssimativi.
- Le build native per macOS Intel (x86-64) sono disponibili per la prima volta come download completi.
- Le installazioni compatibili di OpenFocus 2.1.6 su Windows x64, macOS con chip Apple e Linux x86-64 possono aggiornarsi dall’app con un download più piccolo. In questa versione i Mac Intel usano il pacchetto completo.""",
        "nl": """- Methodevergelijking opent met een grote preview die je kunt aanpassen door de scheidingsbalk te slepen; instellingen scrollen in hun eigen gebied. Bij uitzoomen op het hoofdcanvas blijft de verschoven positie behouden.
- Renderen en uitlijnen zijn sneller. De standaardprecisie is bit-exact; geef `--precision fast` op om de benaderende berekeningen expliciet in te schakelen.
- Native macOS Intel-builds (x86-64) zijn voor het eerst beschikbaar als volledige downloads.
- Geschikte installaties van OpenFocus 2.1.6 op Windows x64, macOS met Apple silicon en Linux x86-64 kunnen vanuit de app bijwerken met een kleinere download. Intel-Macs gebruiken in deze versie het volledige pakket.""",
        "pl": """- Porównanie metod otwiera się z dużym podglądem, którego wysokość można regulować, przeciągając rozdzielacz; ustawienia przewijają się we własnym obszarze. Przy oddalaniu na głównym płótnie zachowana zostaje przesunięta pozycja.
- Renderowanie i wyrównywanie są szybsze. Domyślna precyzja to bit-exact; przekaż `--precision fast`, aby jawnie włączyć obliczenia przybliżone.
- Natywne kompilacje macOS Intel (x86-64) są po raz pierwszy dostępne jako pełne pakiety do pobrania.
- Zgodne instalacje OpenFocus 2.1.6 w systemach Windows x64, macOS z układem Apple i Linux x86-64 można zaktualizować z aplikacji, pobierając mniejszy pakiet. W tej wersji komputery Mac Intel korzystają z pełnego pakietu.""",
    },
    "2.1.6": {
        "en": """- Drag the source or result image to pan. Hold still to open the magnifier. On supported touchpads, scroll with two fingers to pan the main canvases, Wipe, and Method Compare. Hold Ctrl while scrolling to zoom.
- The downsampling preview shows the resized image inside the original frame. Confirmation dialogs use a consistent button order and highlight the affirmative action.
- Registered Retouch source frames preserve black image areas. Source previews appear while progressive JPEG stacks load.
- Eligible OpenFocus 2.1.5 installations on Windows x64, macOS with Apple silicon, and Linux x86-64 can update in the app with a smaller download. The full package is downloaded if the incremental update is unavailable or incompatible.""",
        "zh": """- 直接拖动源图或输出图即可平移，按住不动可打开放大镜。在支持的触摸板上，双指滚动可平移主画布、卷帘对比和方法对比。按住 Ctrl 滚动可缩放。
- 下采样预览在原始画框内显示缩小后的图像。确认对话框统一按钮顺序，并突出确认操作。
- 修饰工具保留配准源帧中的黑色图像区域。加载渐进式 JPEG 图像栈时即可看到源图预览。
- Windows x64、Apple 芯片 Mac 和 Linux x86-64 上符合条件的 OpenFocus 2.1.5 可在应用内下载体积更小的增量包。增量包不可用或不兼容时，应用会下载完整包。""",
        "ja": """- 元画像や結果画像をドラッグすると表示位置を移動でき、動かさずに押し続けると拡大鏡が開きます。対応するタッチパッドでは、2 本指のスクロールでメインキャンバス、ワイプ比較、方式比較を移動でき、Ctrl キーを押しながらスクロールするとズームできます。
- ダウンサンプリングのプレビューでは、縮小後の画像を元の画像枠内に表示します。確認ダイアログのボタン順を統一し、確定するボタンを強調しました。
- レタッチで位置合わせ済みの元画像に含まれる黒い領域を保持します。プログレッシブ JPEG のスタックを読み込みながらプレビューを表示します。
- 対応する Windows x64、Apple シリコン搭載 Mac、Linux x86-64 の OpenFocus 2.1.5 では、アプリ内でダウンロード容量の小さい差分更新を利用できます。差分更新が利用できない場合や互換性がない場合は、完全版をダウンロードします。""",
        "es": """- Arrastra la imagen de origen o el resultado para desplazar la vista. Mantén pulsado sin mover el puntero para abrir la lupa. En paneles táctiles compatibles, desplaza dos dedos para mover los lienzos principales y las vistas de comparación. Mantén pulsada Ctrl al desplazar para cambiar el zoom.
- La vista previa de reducción muestra la imagen redimensionada dentro del marco original. Los cuadros de confirmación mantienen el mismo orden de botones y resaltan la acción afirmativa.
- El retoque conserva las zonas negras en las imágenes de origen alineadas. Las vistas previas aparecen mientras se cargan las pilas de JPEG progresivo.
- Las instalaciones compatibles de OpenFocus 2.1.5 en Windows x64, macOS con Apple Silicon y Linux x86-64 pueden actualizarse desde la aplicación con una descarga más pequeña. Si la actualización incremental no está disponible o es incompatible, se descarga el paquete completo.""",
        "de": """- Ziehen am Quell- oder Ergebnisbild verschiebt die Ansicht. Gedrückthalten ohne Bewegung öffnet die Lupe. Auf unterstützten Touchpads verschiebt Scrollen mit zwei Fingern die Hauptansichten, den Wischvergleich und den Methodenvergleich. Scrollen mit gedrückter Strg-Taste ändert den Zoom.
- Die Vorschau für die Bildverkleinerung zeigt das verkleinerte Bild im ursprünglichen Rahmen. Bestätigungsdialoge verwenden eine einheitliche Schaltflächenreihenfolge und heben die bestätigende Aktion hervor.
- Die Retusche erhält schwarze Bildbereiche in ausgerichteten Quellbildern. Vorschaubilder erscheinen bereits beim Laden von Stapeln aus progressiven JPEG-Dateien.
- Geeignete OpenFocus-2.1.5-Installationen unter Windows x64, macOS mit Apple-Chip und Linux x86-64 können sich in der App mit einem kleineren Download aktualisieren. Ist das inkrementelle Update nicht verfügbar oder nicht kompatibel, wird das vollständige Paket heruntergeladen.""",
        "fr": """- Faites glisser l’image source ou le résultat pour déplacer la vue. Maintenez la pression sans bouger pour ouvrir la loupe. Sur les pavés tactiles compatibles, le défilement à deux doigts déplace les vues principales, la comparaison par volet et la comparaison des méthodes. Maintenez Ctrl enfoncée pour zoomer en défilant.
- L’aperçu de la réduction affiche l’image redimensionnée dans le cadre d’origine. Les boîtes de confirmation conservent le même ordre des boutons et mettent en évidence l’action de confirmation.
- La retouche préserve les zones noires des images sources alignées. Les aperçus des sources s’affichent pendant le chargement des piles de JPEG progressifs.
- Les installations compatibles d’OpenFocus 2.1.5 sous Windows x64, macOS avec puce Apple et Linux x86-64 peuvent se mettre à jour depuis l’application avec un téléchargement plus léger. Le paquet complet est téléchargé si la mise à jour incrémentielle est indisponible ou incompatible.""",
        "ru": """- Перетаскивайте исходное изображение или результат, чтобы сместить вид. Нажмите и удерживайте указатель неподвижно, чтобы открыть лупу. На поддерживаемых сенсорных панелях прокрутка двумя пальцами смещает основные виды, сравнение со шторкой и сравнение методов. Прокрутка с нажатой Ctrl меняет масштаб.
- Предпросмотр уменьшения показывает уменьшенное изображение в исходной рамке. В диалогах подтверждения кнопки расположены в едином порядке, а действие подтверждения выделено.
- Ретушь сохраняет чёрные области в выровненных исходных кадрах. Предпросмотры появляются во время загрузки стека прогрессивных JPEG.
- Совместимые установки OpenFocus 2.1.5 на Windows x64, macOS с чипом Apple и Linux x86-64 можно обновить из приложения с меньшим объёмом загрузки. Если инкрементальное обновление недоступно или несовместимо, приложение загрузит полный пакет.""",
        "ko": """- 원본 또는 결과 이미지를 끌어 화면을 이동합니다. 누른 채 움직이지 않으면 돋보기가 열립니다. 지원되는 터치패드에서는 두 손가락 스크롤로 기본 캔버스, 와이프 비교 및 방법 비교 화면을 이동하고, Ctrl 키를 누른 채 스크롤하여 확대하거나 축소할 수 있습니다.
- 다운샘플링 미리 보기는 원래 프레임 안에 크기를 줄인 이미지를 표시합니다. 확인 대화상자의 버튼 순서를 통일하고 확인 동작을 강조했습니다.
- 리터치에서 정합된 원본 프레임의 검은 영역을 유지합니다. 프로그레시브 JPEG 스택을 불러오는 동안 원본 미리 보기가 표시됩니다.
- Windows x64, Apple Silicon Mac, Linux x86-64의 지원되는 OpenFocus 2.1.5 설치에서는 앱 안에서 더 작은 파일을 내려받아 업데이트할 수 있습니다. 증분 업데이트를 사용할 수 없거나 호환되지 않으면 전체 패키지를 내려받습니다.""",
        "pt": """- Arraste a imagem de origem ou o resultado para deslocar a visualização. Mantenha pressionado sem mover o ponteiro para abrir a lupa. Em touchpads compatíveis, role com dois dedos para mover as telas principais, a comparação por cortina e a comparação de métodos. Role com Ctrl pressionado para ajustar o zoom.
- A prévia da redução mostra a imagem redimensionada dentro do quadro original. Os diálogos de confirmação têm a mesma ordem de botões e destacam a ação de confirmação.
- O retoque preserva as áreas pretas nas imagens de origem alinhadas. As prévias aparecem durante o carregamento de pilhas de JPEG progressivo.
- As instalações compatíveis do OpenFocus 2.1.5 no Windows x64, macOS com Apple Silicon e Linux x86-64 podem ser atualizadas pelo aplicativo com um download menor. O pacote completo é baixado se a atualização incremental estiver indisponível ou for incompatível.""",
        "it": """- Trascina l’immagine sorgente o il risultato per spostare la vista. Tieni premuto senza muovere il puntatore per aprire la lente. Sui touchpad compatibili, scorri con due dita per spostare le viste principali, il confronto a tendina e il confronto dei metodi. Scorri tenendo premuto Ctrl per regolare lo zoom.
- L’anteprima della riduzione mostra l’immagine ridimensionata all’interno del riquadro originale. Le finestre di conferma mantengono lo stesso ordine dei pulsanti ed evidenziano l’azione di conferma.
- Il ritocco conserva le aree nere delle immagini sorgente allineate. Le anteprime compaiono durante il caricamento di stack di JPEG progressivi.
- Le installazioni compatibili di OpenFocus 2.1.5 su Windows x64, macOS con chip Apple e Linux x86-64 possono aggiornarsi dall’app con un download più piccolo. Se l’aggiornamento incrementale non è disponibile o è incompatibile, viene scaricato il pacchetto completo.""",
        "nl": """- Sleep het bron- of resultaatbeeld om de weergave te verschuiven. Houd stil ingedrukt om het vergrootglas te openen. Op ondersteunde touchpads verschuift scrollen met twee vingers de hoofdweergaven, de schuifvergelijking en de methodevergelijking. Houd Ctrl ingedrukt tijdens het scrollen om te zoomen.
- Het voorbeeld van de verkleining toont de verkleinde afbeelding in het oorspronkelijke kader. Bevestigingsvensters gebruiken dezelfde knopvolgorde en markeren de bevestigingsactie.
- Retoucheren behoudt zwarte gebieden in uitgelijnde bronbeelden. Voorbeelden van de bronbeelden verschijnen tijdens het laden van stapels progressieve JPEG-bestanden.
- Geschikte installaties van OpenFocus 2.1.5 op Windows x64, macOS met Apple silicon en Linux x86-64 kunnen vanuit de app bijwerken met een kleinere download. Als de incrementele update niet beschikbaar of niet compatibel is, wordt het volledige pakket gedownload.""",
        "pl": """- Przeciągnij obraz źródłowy lub wynik, aby przesunąć widok. Przytrzymaj przycisk bez poruszania wskaźnikiem, aby otworzyć lupę. Na obsługiwanych gładzikach przewijanie dwoma palcami przesuwa główne widoki, porównanie z przesuwaną linią i porównanie metod. Przewijaj z wciśniętym Ctrl, aby zmienić powiększenie.
- Podgląd zmniejszania pokazuje pomniejszony obraz w jego oryginalnej ramce. Okna potwierdzenia mają stałą kolejność przycisków i wyróżniają akcję potwierdzającą.
- Retusz zachowuje czarne obszary w wyrównanych obrazach źródłowych. Podglądy pojawiają się podczas wczytywania stosów progresywnych plików JPEG.
- Zgodne instalacje OpenFocus 2.1.5 w systemach Windows x64, macOS z układem Apple i Linux x86-64 można zaktualizować z aplikacji, pobierając mniejszy pakiet. Gdy aktualizacja przyrostowa jest niedostępna lub niezgodna, aplikacja pobiera pełny pakiet.""",
    },
    "2.1.5": {
        "en": """- The desktop app shows service announcements and release recommendations. Signed-in users can review and accept updated terms when the service requires it.
- A crash report prompt appears once per incident and stops appearing after a normal exit.
- Eligible OpenFocus 2.1.4 installations on Windows x64, macOS with Apple silicon and Linux x86-64 can update in the app with a smaller download.""",
        "zh": """- 桌面端可显示服务公告和版本推荐。服务要求重新同意条款时，已登录用户可在应用内查看并确认新版条款。
- 每次崩溃只提示一次崩溃报告，正常退出后不再提示旧的崩溃。
- Windows x64、Apple 芯片 Mac 和 Linux x86-64 上符合条件的 OpenFocus 2.1.4 可在应用内使用体积更小的增量更新。""",
        "ja": """- デスクトップアプリにサービスのお知らせとおすすめバージョンが表示されます。サービスから求められた場合、ログイン中のユーザーは改定された利用規約を確認して同意できます。
- クラッシュレポートの確認は各クラッシュにつき一度だけ表示され、正常終了後は過去の確認が再表示されません。
- 対応する Windows x64、Apple シリコン搭載 Mac、Linux x86-64 の OpenFocus 2.1.4 では、アプリ内からダウンロード容量の小さい差分更新を利用できます。""",
        "es": """- La aplicación de escritorio muestra avisos del servicio y versiones recomendadas. Los usuarios con sesión iniciada pueden revisar y aceptar los términos actualizados cuando el servicio lo requiera.
- La solicitud de un informe de cierre inesperado aparece una vez por incidente y deja de mostrarse después de un cierre normal.
- Las instalaciones compatibles de OpenFocus 2.1.4 en Windows x64, macOS con Apple Silicon y Linux x86-64 pueden actualizarse desde la aplicación con una descarga más pequeña.""",
        "de": """- Die Desktop-App zeigt Dienstmeldungen und empfohlene Versionen an. Angemeldete Nutzer können bei Bedarf die aktualisierten Nutzungsbedingungen prüfen und akzeptieren.
- Die Anfrage für einen Absturzbericht erscheint pro Vorfall einmal. Nach einem normalen Beenden werden keine älteren Abstürze mehr gemeldet.
- Geeignete OpenFocus-2.1.4-Installationen unter Windows x64, macOS mit Apple-Chip und Linux x86-64 können sich in der App mit einem kleineren Download aktualisieren.""",
        "fr": """- L’application affiche les annonces du service et les versions recommandées. Les utilisateurs connectés peuvent consulter et accepter les conditions mises à jour lorsque le service l’exige.
- La demande de rapport de plantage apparaît une fois par incident et cesse de s’afficher après une fermeture normale.
- Les installations compatibles d’OpenFocus 2.1.4 sous Windows x64, macOS avec puce Apple et Linux x86-64 peuvent se mettre à jour depuis l’application avec un téléchargement plus léger.""",
        "ru": """- Приложение показывает объявления сервиса и рекомендуемые версии. Пользователи, вошедшие в аккаунт, могут ознакомиться с обновлёнными условиями и принять их, когда этого требует сервис.
- Запрос на отправку отчёта о сбое появляется один раз для каждого сбоя. После обычного выхода прежние запросы больше не показываются.
- Совместимые установки OpenFocus 2.1.4 на Windows x64, macOS с чипом Apple и Linux x86-64 можно обновить из приложения с меньшим объёмом загрузки.""",
        "ko": """- 데스크톱 앱에 서비스 공지와 권장 버전이 표시됩니다. 서비스에서 요구할 경우 로그인한 사용자는 변경된 약관을 검토하고 동의할 수 있습니다.
- 충돌 보고 안내는 충돌당 한 번만 표시되며, 정상적으로 종료하면 이전 충돌 안내가 다시 표시되지 않습니다.
- Windows x64, Apple Silicon Mac, Linux x86-64의 지원되는 OpenFocus 2.1.4 설치에서는 앱 안에서 더 작은 파일을 내려받아 업데이트할 수 있습니다.""",
        "pt": """- O aplicativo para desktop mostra avisos do serviço e versões recomendadas. Usuários conectados podem consultar e aceitar os termos atualizados quando o serviço exigir.
- O pedido de relatório de falha aparece uma vez por incidente e deixa de aparecer após um encerramento normal.
- As instalações compatíveis do OpenFocus 2.1.4 no Windows x64, macOS com Apple Silicon e Linux x86-64 podem ser atualizadas pelo aplicativo com um download menor.""",
        "it": """- L’app desktop mostra gli avvisi del servizio e le versioni consigliate. Gli utenti che hanno effettuato l’accesso possono leggere e accettare i termini aggiornati quando il servizio lo richiede.
- La richiesta di un rapporto di arresto anomalo appare una volta per evento. Dopo una chiusura normale non vengono più mostrati avvisi per eventi precedenti.
- Le installazioni compatibili di OpenFocus 2.1.4 su Windows x64, macOS con chip Apple e Linux x86-64 possono aggiornarsi dall’app con un download più piccolo.""",
        "nl": """- De desktopapp toont servicemeldingen en aanbevolen versies. Ingelogde gebruikers kunnen de bijgewerkte voorwaarden bekijken en accepteren als de dienst dat vereist.
- De vraag om een crashrapport verschijnt één keer per incident en komt na normaal afsluiten niet meer terug.
- Geschikte installaties van OpenFocus 2.1.4 op Windows x64, macOS met Apple silicon en Linux x86-64 kunnen vanuit de app bijwerken met een kleinere download.""",
        "pl": """- Aplikacja wyświetla komunikaty usługi oraz zalecane wersje. Zalogowani użytkownicy mogą przejrzeć i zaakceptować zaktualizowane warunki, gdy wymaga tego usługa.
- Prośba o raport awarii pojawia się raz dla danego zdarzenia. Po normalnym zamknięciu aplikacji pytania o wcześniejsze awarie nie wracają.
- Zgodne instalacje OpenFocus 2.1.4 w systemach Windows x64, macOS z układem Apple i Linux x86-64 można zaktualizować z aplikacji, pobierając mniejszy pakiet.""",
    },
    "2.1.4": {
        "en": """- Unchecked source frames are left out of the preview, sharpness curve and stack exports. Use Match Frame Sizes (Crop Only) to center-crop frames to common dimensions without registration.
- Export stack videos from the desktop or CLI. Choose frame stride, target duration, holds, repeats and output size. The desktop shows which codecs your encoder supports.
- Restore render queues and substack plans after restarting. Retry failed batch and Watch Folder jobs. Retouch adds an undo memory budget, checkpoint previews and configurable depth overlays.
- Inspect developed RAW pixels at 1:1. Rotate and pan the 3D depth surface, preview stereo exports and save meshes as binary STL.
- Load the new 2K demo stack on demand. The photographs are credited to ©悦悦GAKU.
- Interrupted update downloads can resume. Eligible OpenFocus 2.1.3 builds on Windows x64, macOS Apple Silicon and Linux x86-64 can use a smaller in-app update.""",
        "zh": """- 取消勾选的源帧会从预览、清晰度曲线和堆栈导出中移除。使用配准下拉菜单中的「统一画幅（仅裁切）」可将图像居中裁切到相同尺寸，无需配准。
- 桌面端与 CLI 均可导出堆栈视频，支持抽帧步长、目标时长、首尾定格、循环次数和输出尺寸。桌面端会显示当前编码器支持的格式。
- 重启后可恢复渲染队列和子堆栈计划，也可重试批处理和监控文件夹中的失败任务。修图支持设置撤销内存预算、查看检查点详情和调整深度叠加样式。
- RAW 显影支持 1:1 检查显影后的像素。3D 深度曲面支持旋转和平移，可预览立体图像并将网格保存为二进制 STL。
- 新的 2K 示例图像栈按需下载，照片署名为 ©悦悦GAKU。
- 更新下载中断后可续传。Windows x64、Apple 芯片 Mac 和 Linux x86-64 上符合条件的 OpenFocus 2.1.3 可在应用内使用体积更小的增量更新。""",
        "ja": """- チェックを外したソース画像はプレビュー、鮮鋭度グラフ、スタックの書き出しから除外されます。切り抜きのみのモードで、位置合わせをせずに中央を同じサイズに切り抜けます。
- デスクトップと CLI でスタックを動画に書き出せます。フレーム間隔、目標時間、先頭と末尾の停止時間、繰り返し、出力サイズを設定できます。デスクトップには利用できるコーデックが表示されます。
- 再起動後にレンダーキューとサブスタックの計画を復元し、失敗した一括処理や監視フォルダーの処理を再試行できます。レタッチでは取り消し履歴のメモリ上限、チェックポイントの詳細、深度オーバーレイを設定できます。
- 現像済み RAW を 1:1 で確認できます。3D 深度サーフェスの回転や移動、ステレオ書き出しのプレビュー、バイナリ STL の保存に対応しました。
- 新しい 2K デモスタックを必要なときにダウンロードできます。写真は ©悦悦GAKU です。
- 中断した更新を再開できます。対応する Windows x64、Apple シリコン搭載 Mac、Linux x86-64 の OpenFocus 2.1.3 では、アプリ内から小さい差分更新を利用できます。""",
        "es": """- Los fotogramas desmarcados se excluyen de la vista previa, la curva de nitidez y la exportación de pilas. El modo de solo recorte centra todos los fotogramas al mismo tamaño sin alinearlos.
- Exporta pilas a vídeo desde la aplicación o la CLI. Ajusta el intervalo entre fotogramas, la duración, las pausas, las repeticiones y el tamaño. La aplicación muestra los códecs disponibles.
- Recupera la cola de renderizado y los planes de subpilas al reiniciar. Reintenta los trabajos fallidos de lotes o carpetas vigiladas. El retoque ofrece un límite de memoria para deshacer, detalles de los puntos de control y una superposición de profundidad configurable.
- Inspecciona el RAW revelado a 1:1. Gira y desplaza la superficie 3D, previsualiza la exportación estéreo y guarda mallas como STL binario.
- Descarga bajo demanda la nueva pila de demostración 2K, con fotografías de ©悦悦GAKU.
- Las descargas de actualizaciones interrumpidas se pueden reanudar. Las instalaciones compatibles de OpenFocus 2.1.3 en Windows x64, macOS con Apple Silicon y Linux x86-64 pueden usar una actualización incremental desde la aplicación.""",
        "de": """- Abgewählte Quellbilder entfallen in Vorschau, Schärfekurve und Stapelexport. Der Modus zum reinen Zuschneiden bringt die Bilder ohne Ausrichtung mittig auf dieselbe Größe.
- Exportieren Sie Stapel am Desktop oder per CLI als Video. Stellen Sie Bildintervall, Zieldauer, Standzeiten, Wiederholungen und Ausgabegröße ein. Die Desktop-App zeigt verfügbare Codecs an.
- Stellen Sie Renderwarteschlangen und Teilstapelpläne nach einem Neustart wieder her. Fehlgeschlagene Stapelaufträge und Aufgaben aus überwachten Ordnern sind erneut ausführbar. Die Retusche bietet ein Speicherbudget für Rückgängig, Details zu Checkpoints und anpassbare Tiefenüberlagerungen.
- Prüfen Sie entwickelte RAW-Pixel in 1:1. Drehen und verschieben Sie die 3D-Tiefenfläche, prüfen Sie Stereoexporte in der Vorschau und speichern Sie Netze als binäre STL-Dateien.
- Laden Sie den neuen 2K-Demostapel bei Bedarf herunter. Die Fotos stammen von ©悦悦GAKU.
- Unterbrochene Update-Downloads lassen sich fortsetzen. Geeignete OpenFocus-2.1.3-Installationen für Windows x64, macOS mit Apple-Chip und Linux x86-64 können kleinere Updates direkt in der App laden.""",
        "fr": """- Les images décochées sont exclues de l’aperçu, de la courbe de netteté et des exports de pile. Le mode recadrage seul centre les images aux mêmes dimensions sans alignement.
- Exportez une pile en vidéo depuis l’application ou la CLI. Réglez le pas entre les images, la durée cible, les pauses, le nombre de répétitions et la taille de sortie. L’application affiche les codecs disponibles.
- Retrouvez la file de rendu et les plans de sous-piles après redémarrage. Relancez les tâches par lot ou les dossiers surveillés en échec. La retouche propose un budget mémoire pour l’annulation, les détails des points de reprise et un calque de profondeur réglable.
- Inspectez les pixels RAW développés à l’échelle 1:1. Faites pivoter et glisser la surface 3D, prévisualisez les exports stéréo et enregistrez les maillages en STL binaire.
- Téléchargez à la demande la nouvelle pile de démonstration 2K, photographiée par ©悦悦GAKU.
- Les téléchargements de mise à jour interrompus peuvent reprendre. Les versions compatibles d’OpenFocus 2.1.3 pour Windows x64, macOS avec puce Apple et Linux x86-64 peuvent utiliser une mise à jour incrémentielle dans l’application.""",
        "ru": """- Кадры со снятым флажком исключаются из предпросмотра, графика резкости и экспорта стека. Режим обрезки по центру приводит кадры к общему размеру без выравнивания.
- Экспортируйте стеки в видео из приложения или CLI. Настраивайте шаг кадров, длительность, паузы, повторы и размер. В приложении видны доступные кодеки.
- После перезапуска восстанавливаются очередь рендеринга и планы подстеков. Неудачные задания пакетной обработки и наблюдения за папками можно повторить. Для ретуши доступны лимит памяти истории отмены, просмотр контрольных точек и настройки слоя глубины.
- Просматривайте проявленные RAW в масштабе 1:1. Вращайте и перемещайте 3D-поверхность, проверяйте стереоэкспорт перед сохранением и записывайте сетки в двоичный STL.
- Новый демонстрационный стек 2K загружается по запросу. Автор фотографий — ©悦悦GAKU.
- Прерванную загрузку обновления можно продолжить. Поддерживаемые сборки OpenFocus 2.1.3 для Windows x64, Mac с чипом Apple и Linux x86-64 могут загрузить компактное обновление из приложения.""",
        "ko": """- 체크를 해제한 원본 프레임은 미리보기, 선명도 곡선, 스택 내보내기에서 제외됩니다. 자르기 전용 모드는 정합 없이 중앙을 같은 크기로 자릅니다.
- 데스크톱과 CLI에서 스택을 동영상으로 내보낼 수 있습니다. 프레임 간격, 목표 재생 시간, 정지 시간, 반복 횟수, 출력 크기를 설정할 수 있습니다. 데스크톱에 사용 가능한 코덱이 표시됩니다.
- 다시 시작한 뒤 렌더링 대기열과 하위 스택 계획을 복원하고, 실패한 일괄 처리와 폴더 감시 작업을 다시 실행할 수 있습니다. 리터치에 실행 취소 메모리 한도, 체크포인트 상세 보기, 깊이 오버레이 설정이 추가되었습니다.
- 현상된 RAW 픽셀을 1:1로 확인할 수 있습니다. 3D 깊이 표면을 회전하고 이동하거나 스테레오 결과를 미리 보고 메시를 바이너리 STL로 저장할 수 있습니다.
- 새로운 2K 데모 스택은 필요할 때 다운로드합니다. 사진은 ©悦悦GAKU 제공입니다.
- 중단된 업데이트 다운로드를 재개할 수 있습니다. Windows x64, Apple Silicon Mac, Linux x86-64의 지원되는 OpenFocus 2.1.3은 앱에서 더 작은 증분 업데이트를 사용할 수 있습니다.""",
        "pt": """- Quadros desmarcados são excluídos da prévia, da curva de nitidez e das exportações da pilha. O modo de recorte central deixa os quadros com o mesmo tamanho sem alinhá-los.
- Exporte pilhas para vídeo pelo aplicativo ou pela CLI. Ajuste o intervalo entre quadros, a duração, as pausas, as repetições e o tamanho. O aplicativo mostra os codecs disponíveis.
- Recupere filas de renderização e planos de subpilhas ao reiniciar. Repita os trabalhos que falharam em lotes ou pastas monitoradas. O retoque inclui limite de memória para desfazer, detalhes de pontos de restauração e sobreposição de profundidade ajustável.
- Inspecione os pixels RAW revelados em 1:1. Gire e desloque a superfície 3D, visualize as exportações estéreo e salve malhas em STL binário.
- Baixe sob demanda a nova pilha de demonstração 2K, com fotos de ©悦悦GAKU.
- Downloads de atualização interrompidos podem continuar. Instalações compatíveis do OpenFocus 2.1.3 no Windows x64, macOS com Apple Silicon e Linux x86-64 podem usar uma atualização incremental pelo aplicativo.""",
        "it": """- I fotogrammi deselezionati vengono esclusi dall’anteprima, dalla curva di nitidezza e dalle esportazioni dello stack. La modalità di solo ritaglio centra i fotogrammi e li porta alle stesse dimensioni senza allinearli.
- Esporta gli stack video dall’applicazione o dalla CLI. Imposta il passo dei fotogrammi, la durata, le pause, le ripetizioni e la dimensione. L’applicazione mostra i codec disponibili.
- Ripristina la coda di rendering e i piani dei sottostack al riavvio. Riprova i lavori non riusciti nelle elaborazioni in serie e nelle cartelle monitorate. Il ritocco offre un limite di memoria per l’annullamento, dettagli dei punti di ripristino e una sovrapposizione della profondità regolabile.
- Esamina i pixel RAW sviluppati in scala 1:1. Ruota e sposta la superficie 3D, controlla le anteprime stereo e salva le mesh in STL binario.
- Scarica su richiesta il nuovo stack dimostrativo 2K, con fotografie di ©悦悦GAKU.
- I download interrotti possono riprendere. Le installazioni compatibili di OpenFocus 2.1.3 su Windows x64, macOS con Apple Silicon e Linux x86-64 possono usare un aggiornamento incrementale nell’applicazione.""",
        "nl": """- Uitgevinkte bronbeelden blijven buiten de voorvertoning, scherptecurve en stapelexport. Snijd beelden gecentreerd bij tot dezelfde afmetingen zonder ze uit te lijnen.
- Exporteer stapels als video vanuit de app of CLI. Stel het beeldinterval, de duur, pauzes, herhalingen en afmetingen in. De app toont de beschikbare codecs.
- Herstel renderwachtrijen en plannen voor deelstapels na een herstart. Probeer mislukte batch- en bewakingstaken opnieuw. Retouche biedt een geheugenlimiet voor ongedaan maken, details van herstelpunten en een instelbare dieptelaag.
- Bekijk ontwikkelde RAW-pixels op 1:1. Draai en verschuif het 3D-diepteoppervlak, bekijk stereo-export vooraf en sla mazen op als binaire STL.
- Download de nieuwe 2K-demostapel wanneer je die nodig hebt. De foto’s zijn van ©悦悦GAKU.
- Onderbroken updatedownloads kunnen worden hervat. Geschikte installaties van OpenFocus 2.1.3 op Windows x64, macOS met Apple Silicon en Linux x86-64 kunnen een kleinere update via de app downloaden.""",
        "pl": """- Odznaczone klatki są pomijane w podglądzie, na wykresie ostrości i w eksporcie stosu. Tryb samego kadrowania przycina obrazy od środka do wspólnych wymiarów bez wyrównywania.
- Eksportuj stos jako film z aplikacji lub CLI. Ustaw odstęp klatek, czas trwania, pauzy, liczbę powtórzeń i rozmiar. Aplikacja pokazuje dostępne kodeki.
- Przywracaj kolejkę renderowania i plany podstosów po restarcie. Ponawiaj nieudane zadania wsadowe i zadania w obserwowanych folderach. Retusz pozwala ustawić limit pamięci dla cofania, sprawdzić punkty przywracania i dostosować nakładkę głębi.
- Oglądaj wywołane pliki RAW w skali 1:1. Obracaj i przesuwaj powierzchnię 3D, sprawdzaj podgląd stereo i zapisuj siatki w binarnym formacie STL.
- Pobierz na żądanie nowy stos demonstracyjny 2K ze zdjęciami ©悦悦GAKU.
- Przerwane pobieranie aktualizacji można wznowić. Obsługiwane instalacje OpenFocus 2.1.3 na Windows x64, macOS z układem Apple Silicon i Linux x86-64 mogą pobrać mniejszą aktualizację z aplikacji.""",
    },
    "2.1.3": {
        "en": """- Export input or registered image stacks as video from File → Save Stack.
- Drag across the source list to select frames, use a selected checkbox or Space to toggle their inclusion in rendering, and use Ctrl+Drag to reorder. Labels can use timestamps from filenames. You can also copy source paths or reveal the files.
- Use a 16-bit ECC proxy for more accurate alignment of dark RAW stacks. Bayer RAW scaling now accounts for all four black levels.
- Speed up RAW preparation and OpenFocus A/B/C fusion and depth-map processing. OpenFocus C uses less GPU memory with OpenCL.
- Keep desktop sign-in responsive, improve Gallery handling, and prevent duplicate automatic reports when imports or renders fail.""",
        "zh": """- 在「文件 → 保存堆栈」中将源图像堆栈或已配准堆栈导出为视频。
- 在源图像列表中拖动可连续多选，点击已选行的复选框或按空格可批量切换是否参与渲染，按住 Ctrl 拖动可调整顺序。标签可使用文件名中的时间戳，也可从列表复制源路径或在文件管理器中显示源文件。
- ECC 使用 16 位代理图像提高暗部 RAW 堆栈的配准精度。拜耳 RAW 缩放会计入全部四个黑位。
- 加快 RAW 准备、OpenFocus A/B/C 融合及深度图处理，并降低 OpenFocus C 使用 OpenCL 时的显存占用。
- 保持桌面登录流畅，改善图库内容处理，并防止导入或渲染失败时重复发送自动报告。""",
        "ja": """- 「ファイル → スタックを保存」から、入力スタックまたは位置合わせ済みスタックを動画に書き出せます。
- ソース一覧では、ドラッグで範囲選択、チェックボックスまたは Space キーで一括切り替え、Ctrl+ドラッグで並べ替えができます。ファイル名の日時をラベルに使ったり、ソースのパスをコピーしたり、ファイルの場所を開いたりできます。
- 暗い RAW スタックの ECC 位置合わせに 16 ビットの縮小画像を使い、精度を高めました。ベイヤー RAW の階調変換には 4 つの黒レベルすべてを使用します。
- RAW の準備、OpenFocus A/B/C の合成、深度マップ処理を高速化しました。OpenFocus C の OpenCL 処理に必要な GPU メモリも減りました。
- デスクトップでのサインインとギャラリー表示を改善し、読み込みやレンダリングの失敗ごとに自動レポートを 1 件だけ送信します。""",
        "es": """- Exporta como vídeo una pila de entrada o alineada desde Archivo → Guardar pila.
- Arrastra para seleccionar fotogramas en la lista de origen. Usa una casilla o la barra espaciadora para cambiar el estado del grupo y Ctrl+arrastrar para reordenar. Las etiquetas pueden usar la fecha y hora del nombre de archivo. También puedes copiar las rutas o mostrar los archivos.
- La alineación ECC usa una imagen reducida de 16 bits para mejorar la precisión en pilas RAW oscuras. La escala tonal de los RAW Bayer considera los cuatro niveles de negro.
- Se aceleran la preparación de RAW, la fusión OpenFocus A/B/C y el mapa de profundidad. OpenFocus C usa menos memoria de GPU con OpenCL.
- El inicio de sesión y la Galería funcionan mejor. Cada fallo de importación o renderizado genera un solo informe automático.""",
        "de": """- Exportieren Sie Eingabe- oder ausgerichtete Bilderstapel über Datei → Stapel speichern als Video.
- Ziehen Sie in der Quellliste über mehrere Bilder, schalten Sie die Auswahl mit einem Kontrollkästchen oder der Leertaste um und sortieren Sie mit Strg+Ziehen. Beschriftungen können Zeitstempel aus Dateinamen übernehmen. Quellpfade lassen sich kopieren und Dateien im Dateimanager anzeigen.
- Die ECC-Ausrichtung verwendet ein verkleinertes 16-Bit-Bild für dunkle RAW-Stapel. Die Skalierung von Bayer-RAWs berücksichtigt alle vier Schwarzpegel.
- RAW-Vorbereitung, OpenFocus-A/B/C-Fusion und Tiefenkarte sind schneller. OpenFocus C benötigt mit OpenCL weniger GPU-Speicher.
- Die Anmeldung bleibt reaktionsschnell, die Galerie wurde verbessert und pro Import- oder Renderfehler wird ein automatischer Bericht gesendet.""",
        "fr": """- Exportez en vidéo une pile source ou alignée depuis Fichier → Enregistrer la pile.
- Faites glisser le pointeur dans la liste source pour sélectionner des images. Une case à cocher ou la barre d’espace change l’état du groupe et Ctrl+glisser modifie l’ordre. Les légendes peuvent reprendre la date et l’heure du nom de fichier. Vous pouvez aussi copier les chemins ou afficher les fichiers.
- L’alignement ECC utilise une image réduite 16 bits pour mieux aligner les piles RAW sombres. L’échelle tonale des RAW Bayer tient compte des quatre niveaux de noir.
- Accélération de la préparation des RAW, de la fusion OpenFocus A/B/C et des cartes de profondeur. OpenFocus C utilise moins de mémoire GPU avec OpenCL.
- La connexion reste réactive et la Galerie est améliorée. Chaque échec d’importation ou de rendu déclenche un seul rapport automatique.""",
        "ru": """- Экспортируйте исходный или выровненный стек в видео через меню «Файл → Сохранить стек».
- Выделяйте кадры в списке перетаскиванием. Флажок или пробел изменяет состояние всей группы, а Ctrl с перетаскиванием меняет порядок кадров. В подписи можно вставлять дату и время из имени файла. Пути можно копировать, а файлы — показывать в файловом менеджере.
- Для точного выравнивания тёмных стеков RAW методом ECC используются уменьшенные 16-битные изображения. При масштабировании Bayer RAW учитываются все четыре уровня чёрного.
- Ускорены подготовка RAW, слияние OpenFocus A/B/C и расчёт карты глубины. OpenFocus C потребляет меньше видеопамяти при работе через OpenCL.
- Улучшены вход в аккаунт и просмотр Галереи. При сбое импорта или рендеринга отправляется один автоматический отчёт.""",
        "ko": """- 파일 → 스택 저장에서 입력 스택 또는 정합된 스택을 동영상으로 내보낼 수 있습니다.
- 소스 목록에서 드래그해 여러 프레임을 선택하고, 체크박스나 스페이스바로 한 번에 전환하며, Ctrl 키를 누른 채 드래그해 순서를 바꿀 수 있습니다. 라벨에 파일명의 날짜와 시간을 넣거나 소스 경로를 복사하고 파일 위치를 열 수 있습니다.
- 어두운 RAW 스택의 ECC 정합에 16비트 축소 이미지를 사용해 정확도를 높였습니다. Bayer RAW의 밝기 범위에는 네 가지 블랙 레벨이 모두 반영됩니다.
- RAW 준비, OpenFocus A/B/C 합성, 깊이 맵 처리가 빨라졌습니다. OpenFocus C의 OpenCL 처리에 필요한 GPU 메모리도 줄었습니다.
- 데스크톱 로그인과 갤러리를 개선했으며 가져오기나 렌더링 실패마다 자동 보고서를 한 번만 보냅니다.""",
        "pt": """- Exporte a pilha de entrada ou a pilha alinhada como vídeo em Arquivo → Salvar pilha.
- Arraste sobre a lista de origem para selecionar quadros. Use uma caixa de seleção ou a barra de espaço para alternar o grupo e Ctrl+arrastar para reordenar. Os rótulos podem usar a data e a hora do nome do arquivo. Também é possível copiar os caminhos ou mostrar os arquivos.
- O alinhamento ECC usa uma imagem reduzida de 16 bits para obter maior precisão em pilhas RAW escuras. A escala tonal dos RAW Bayer considera os quatro níveis de preto.
- A preparação de RAW, a fusão OpenFocus A/B/C e o mapa de profundidade estão mais rápidos. O OpenFocus C usa menos memória da GPU com OpenCL.
- O acesso à conta e a Galeria foram melhorados. Cada falha de importação ou renderização gera apenas um relatório automático.""",
        "it": """- Esporta lo stack di input o allineato come video da File → Salva stack.
- Trascina nell’elenco sorgente per selezionare più fotogrammi. Una casella o la barra spaziatrice modifica tutto il gruppo e Ctrl+trascinamento cambia l’ordine. Le etichette possono usare data e ora dal nome file. Puoi anche copiare i percorsi o mostrare i file.
- L’allineamento ECC usa un’immagine ridotta a 16 bit per una maggiore precisione negli stack RAW scuri. La scala tonale dei RAW Bayer tiene conto di tutti e quattro i livelli del nero.
- Preparazione RAW, fusione OpenFocus A/B/C e mappe di profondità sono più rapide. OpenFocus C usa meno memoria GPU con OpenCL.
- L’accesso e la Galleria sono stati migliorati. Ogni errore di importazione o rendering genera un solo rapporto automatico.""",
        "nl": """- Exporteer de invoerstapel of uitgelijnde stapel als video via Bestand → Stapel opslaan.
- Sleep over de bronlijst om beelden te selecteren. Gebruik een selectievakje of de spatiebalk om de groep om te schakelen en Ctrl+slepen om de volgorde te wijzigen. Labels kunnen de datum en tijd uit bestandsnamen gebruiken. Je kunt ook bronpaden kopiëren of de bestanden tonen.
- ECC gebruikt een verkleind 16-bits beeld om donkere RAW-stapels nauwkeuriger uit te lijnen. De toonschaal van Bayer-RAW’s houdt rekening met alle vier de zwartniveaus.
- RAW-voorbereiding, OpenFocus A/B/C-samenvoeging en dieptekaarten zijn sneller. OpenFocus C gebruikt minder GPU-geheugen met OpenCL.
- Aanmelden en de Galerij werken beter. Per mislukte import- of rendertaak wordt één automatisch rapport verzonden.""",
        "pl": """- Zapisuj stos wejściowy lub wyrównany jako film w menu Plik → Zapisz stos.
- Przeciągnij po liście źródeł, aby zaznaczyć klatki. Pole wyboru lub spacja zmienia stan całej grupy, a Ctrl z przeciąganiem zmienia kolejność. Etykiety mogą korzystać z daty i godziny w nazwie pliku. Można też kopiować ścieżki lub wyświetlać pliki źródłowe.
- Wyrównywanie ECC wykorzystuje pomniejszony obraz 16-bitowy, co poprawia dokładność w ciemnych stosach RAW. Skala tonalna plików Bayer RAW uwzględnia wszystkie cztery poziomy czerni.
- Przyspieszono przygotowanie RAW, scalanie OpenFocus A/B/C i tworzenie map głębi. OpenFocus C zużywa mniej pamięci GPU podczas pracy z OpenCL.
- Usprawniono logowanie i Galerię. Każdy nieudany import lub renderowanie powoduje wysłanie jednego automatycznego zgłoszenia.""",
    },
    "2.1.2": {
        "en": """- Batch processing accepts video files alongside image-stack folders in the desktop app and CLI. Fully opaque PNGs with an alpha channel work like ordinary color images.
- Maximize workspace dialogs or press F11 for fullscreen. The Depth Map workspace gives more space to the preview and keeps lighting controls collapsed until needed.
- Large stacks and outputs open with smaller previews. Zoom to 1:1 for original detail, with labels, scale bars, watermarks, and monitor-color previews kept consistent.
- Faster RAW preparation and improved fusion and alignment. Align only within the selected part of the image, and avoid spurious TIFF errors when opening camera-linear RAW files.
- OpenFocus 2.1.1 can download a smaller in-app update on Windows, macOS Apple Silicon, and Linux x86-64.""",
        "zh": """- 桌面端与命令行的批量处理支持视频文件和图像堆栈文件夹。带 Alpha 通道但完全不透明的 PNG 可按普通彩色图像处理。
- 工作区对话框支持最大化，也可按 F11 全屏。深度图为预览保留更多空间，灯光控件可按需展开。
- 大堆栈和输出先显示较小的预览。以 1:1 查看原始细节时，标签、比例尺、水印和显示器色彩预览保持一致。
- 加快 RAW 准备并改善融合和配准。配准仅使用选区落在图像内的部分，读取相机线性 RAW 时也减少了无关的 TIFF 报错。
- Windows、Apple 芯片 Mac 和 Linux x86-64 上的 OpenFocus 2.1.1 可通过应用内更新下载体积更小的增量包。""",
        "ja": """- デスクトップアプリと CLI の一括処理で、画像スタックのフォルダーに加えて動画ファイルも使用できます。アルファチャンネルがあっても完全に不透明な PNG は、通常のカラー画像として扱われます。
- ワークスペースのダイアログは最大化でき、F11 で全画面表示に切り替えられます。深度マップではプレビュー領域が広がり、照明設定は必要なときに展開できます。
- 大きなスタックや出力は小さなプレビューで開きます。1:1 で元の細部を表示し、ラベル、スケールバー、透かし、モニターの色を一貫して確認できます。
- RAW の準備が速くなり、合成と位置合わせが改善されました。選択範囲のうち画像内の部分だけを位置合わせに使い、カメラリニア RAW で不要な TIFF エラーが出る問題を修正しました。
- Windows、Apple シリコン搭載 Mac、Linux x86-64 の OpenFocus 2.1.1 は、アプリ内から小さい差分更新をダウンロードできます。""",
        "es": """- El procesamiento por lotes admite vídeos junto con carpetas de pilas de imágenes en la aplicación y la CLI. Los PNG completamente opacos con canal alfa se tratan como imágenes de color normales.
- Maximiza los diálogos de trabajo o pulsa F11 para verlos a pantalla completa. El mapa de profundidad deja más espacio a la vista previa y permite desplegar los controles de iluminación cuando hagan falta.
- Las pilas y los resultados grandes se abren con vistas previas reducidas. Amplía a 1:1 para ver el detalle original y mantener la coherencia de las etiquetas, las barras de escala, las marcas de agua y el color del monitor.
- Se ha acelerado la preparación RAW y se han mejorado la fusión y la alineación. Solo se alinea la parte seleccionada que está dentro de la imagen y se evitan avisos TIFF incorrectos al abrir RAW lineales de cámara.
- OpenFocus 2.1.1 puede descargar una actualización más pequeña desde la aplicación en Windows, macOS con Apple Silicon y Linux x86-64.""",
        "de": """- Die Stapelverarbeitung akzeptiert in der Desktop-App und der CLI auch Videodateien. Vollständig deckende PNG-Dateien mit Alphakanal werden wie normale Farbbilder verarbeitet.
- Maximieren Sie Arbeitsdialoge oder wechseln Sie mit F11 in den Vollbildmodus. Die Tiefenkarte bietet mehr Platz für die Vorschau und blendet die Beleuchtungseinstellungen bei Bedarf ein.
- Große Stapel und Ergebnisse öffnen sich mit verkleinerten Vorschauen. In der 1:1-Ansicht bleiben Beschriftungen, Maßstabsbalken, Wasserzeichen und Monitorfarben konsistent.
- RAW-Vorbereitung, Fusion und Ausrichtung wurden verbessert. Die Ausrichtung verwendet nur den ausgewählten Bereich innerhalb des Bildes. Beim Öffnen kamerlinearer RAW-Dateien entfallen irreführende TIFF-Fehler.
- OpenFocus 2.1.1 kann unter Windows, macOS auf Apple Silicon und Linux x86-64 ein kleineres Update direkt in der App herunterladen.""",
        "fr": """- Le traitement par lots accepte les vidéos en plus des dossiers de piles d’images dans l’application et la CLI. Les PNG entièrement opaques avec canal alpha sont traités comme des images couleur ordinaires.
- Agrandissez les fenêtres de travail ou passez en plein écran avec F11. La carte de profondeur laisse plus de place à l’aperçu et permet de déplier les réglages d’éclairage au besoin.
- Les grandes piles et les grands résultats s’ouvrent avec des aperçus réduits. Affichez les détails à 1:1 avec des légendes, des barres d’échelle, des filigranes et des couleurs d’écran cohérents.
- La préparation des RAW est plus rapide, et la fusion et l’alignement ont été améliorés. L’alignement utilise la partie de la sélection située dans l’image, et l’ouverture des RAW linéaires de l’appareil évite les erreurs TIFF injustifiées.
- OpenFocus 2.1.1 peut télécharger une mise à jour plus légère depuis l’application sous Windows, macOS sur Apple Silicon et Linux x86-64.""",
        "ru": """- Пакетная обработка принимает видео наряду с папками стеков в приложении и CLI. Полностью непрозрачные PNG с альфа-каналом обрабатываются как обычные цветные изображения.
- Рабочие окна можно развернуть или переключить в полноэкранный режим клавишей F11. В карте глубины больше места для просмотра, а параметры освещения раскрываются по необходимости.
- Большие стеки и результаты открываются с уменьшенным предпросмотром. При масштабе 1:1 сохраняются подписи, масштабные линейки, водяные знаки и цвета монитора.
- Ускорена подготовка RAW, улучшены слияние и выравнивание. Для выравнивания используется часть выделения внутри изображения, а при открытии линейных RAW больше не выводятся лишние ошибки TIFF.
- OpenFocus 2.1.1 может загрузить уменьшенное обновление из приложения на Windows, macOS с Apple Silicon и Linux x86-64.""",
        "ko": """- 데스크톱 앱과 CLI의 일괄 처리에서 이미지 스택 폴더와 동영상 파일을 함께 사용할 수 있습니다. 알파 채널이 있어도 완전히 불투명한 PNG는 일반 컬러 이미지로 처리합니다.
- 작업 창을 최대화하거나 F11로 전체 화면을 전환할 수 있습니다. 깊이 맵은 미리보기 공간을 넓히고 조명 설정은 필요할 때 펼칠 수 있습니다.
- 큰 스택과 결과는 축소 미리보기로 열립니다. 1:1에서 원본 세부 사항을 보면서 라벨, 스케일 바, 워터마크, 모니터 색을 일관되게 확인할 수 있습니다.
- RAW 준비가 빨라졌고 융합과 정합이 개선되었습니다. 이미지 안쪽에 있는 선택 영역만 정합에 사용하며, 카메라 선형 RAW를 열 때 불필요한 TIFF 오류가 발생하지 않습니다.
- Windows, Apple Silicon macOS, Linux x86-64의 OpenFocus 2.1.1에서 더 작은 업데이트를 앱 내에서 다운로드할 수 있습니다.""",
        "pt": """- O processamento em lote aceita vídeos além de pastas de pilhas de imagens na aplicação e na CLI. Os PNG totalmente opacos com canal alfa são tratados como imagens coloridas comuns.
- Maximize as janelas de trabalho ou use F11 para entrar no modo de ecrã inteiro. O mapa de profundidade dá mais espaço à prévia e permite abrir os controlos de iluminação quando necessário.
- As pilhas e os resultados grandes abrem com prévias reduzidas. Veja os detalhes originais a 1:1 com rótulos, barras de escala, marcas de água e cores do monitor consistentes.
- A preparação de RAW é mais rápida e a fusão e o alinhamento foram melhorados. O alinhamento usa a parte selecionada dentro da imagem, e a abertura de RAW lineares da câmara evita erros TIFF indevidos.
- O OpenFocus 2.1.1 pode descarregar uma atualização menor na própria aplicação no Windows, no macOS com Apple Silicon e no Linux x86-64.""",
        "it": """- L’elaborazione in serie accetta video oltre alle cartelle di stack di immagini, sia nell’app sia nella CLI. I PNG completamente opachi con canale alfa sono trattati come normali immagini a colori.
- Ingrandisci le finestre di lavoro o passa a schermo intero con F11. La mappa di profondità lascia più spazio all’anteprima e mostra i controlli di illuminazione quando li apri.
- Gli stack e i risultati grandi si aprono con anteprime ridotte. A 1:1 puoi vedere i dettagli originali mantenendo coerenti etichette, barre di scala, filigrane e colori del monitor.
- La preparazione RAW è più rapida e fusione e allineamento sono stati migliorati. Per l’allineamento viene usata solo la parte selezionata interna all’immagine. L’apertura di RAW lineari della fotocamera evita errori TIFF impropri.
- OpenFocus 2.1.1 può scaricare un aggiornamento più piccolo direttamente dall’app su Windows, macOS con Apple Silicon e Linux x86-64.""",
        "nl": """- Batchverwerking accepteert naast mappen met afbeeldingsstapels ook videobestanden, zowel in de desktop-app als via de CLI. Volledig ondoorzichtige PNG’s met een alfakanaal worden als gewone kleurenafbeeldingen verwerkt.
- Maximaliseer werkvensters of schakel met F11 naar het volledige scherm. De dieptekaart biedt meer ruimte aan de voorvertoning en toont de belichtingsinstellingen wanneer je ze uitklapt.
- Grote stapels en resultaten openen met een verkleinde voorvertoning. Op 1:1 blijven labels, schaalbalken, watermerken en schermkleuren consistent.
- De voorbereiding van RAW is sneller en samenvoeging en uitlijning zijn verbeterd. Alleen het deel van de selectie binnen de afbeelding telt mee voor de uitlijning. Het openen van lineaire camera-RAW’s geeft geen onterechte TIFF-fouten meer.
- OpenFocus 2.1.1 kan in de app een kleinere update downloaden op Windows, macOS met Apple Silicon en Linux x86-64.""",
        "pl": """- Przetwarzanie wsadowe przyjmuje pliki wideo obok folderów ze stosami zdjęć, zarówno w aplikacji, jak i w CLI. Całkowicie nieprzezroczyste PNG z kanałem alfa są traktowane jak zwykłe obrazy kolorowe.
- Okna robocze można maksymalizować i przełączać w tryb pełnoekranowy klawiszem F11. Mapa głębi zostawia więcej miejsca na podgląd, a ustawienia oświetlenia można rozwinąć w razie potrzeby.
- Duże stosy i wyniki otwierają się z pomniejszonym podglądem. W skali 1:1 etykiety, podziałki, znaki wodne i kolory monitora pozostają spójne.
- Przygotowanie RAW jest szybsze, a scalanie i wyrównywanie działają lepiej. Wyrównywanie wykorzystuje część zaznaczenia wewnątrz obrazu. Otwarcie liniowych plików RAW z aparatu nie wywołuje zbędnych błędów TIFF.
- OpenFocus 2.1.1 może pobrać w aplikacji mniejszą aktualizację w systemach Windows, macOS z Apple Silicon i Linux x86-64.""",
    },
    "2.1.1": {
        "en": """- Choose an exposure reference from your source frames, balance exposure per RGB channel, repair persistent hot and dead pixels, and paint per-frame fusion exclusion masks.
- Fuse Z stacks from OME-TIFF series, channels, and time points. Stitch calibrated microscope scans into TIFF or BigTIFF and keep physical spacing and origin.
- Export depth as color PNG or 32-bit float TIFF, measure calibrated line profiles and step heights, and save retouch projects with their undo and redo history.
- Review possible duplicate frames, large shifts, and missing numbered focus steps in Watch Folder Monitor. Use monitor color profiles in desktop previews and send developed images from darktable through the CLI.
- Faster TIFF decoding and OpenCL alignment warps reduce preparation time. The desktop reuses a warmed StackMFF V4 CUDA worker on supported systems. The website and manuals are available in all 12 desktop languages.""",
        "zh": """- 从源图中选择曝光参考，按 RGB 通道平衡曝光，自动修复持续出现的热像素和坏点，并为单帧绘制融合排除蒙版。
- 按系列、通道和时间点融合 OME-TIFF 的 Z 堆栈。将经过校准的显微扫描拼接为 TIFF 或 BigTIFF，保留物理间距和原点。
- 将深度导出为彩色 PNG 或 32 位浮点 TIFF，测量经校准的线剖面和台阶高度，并保存带撤销和重做历史的修饰工程。
- 在监控文件夹中查看疑似重复帧、较大位移和编号缺失的焦点步。桌面预览使用显示器色彩配置，CLI 支持处理从 darktable 导出的显影图像。
- TIFF 解码和 OpenCL 配准变换提速。支持 CUDA 的桌面环境可复用已预热的 StackMFF V4 工作进程。官网和手册覆盖桌面版的全部 12 种语言。""",
        "ja": """- ソースフレームから露出の基準を選び、RGB チャンネルごとに露出を調整できます。常時現れるホットピクセルやデッドピクセルを補正し、フレームごとに合成除外マスクを描画できます。
- OME-TIFF のシリーズ、チャンネル、時点ごとに Z スタックを合成できます。校正済みの顕微鏡スキャンを、物理間隔と原点を保持した TIFF または BigTIFF に結合できます。
- 深度をカラー PNG または 32 ビット浮動小数点 TIFF に書き出し、校正済みの線プロファイルや段差を測定できます。レタッチプロジェクトには取り消しとやり直しの履歴も保存されます。
- フォルダー監視で、重複の疑いがあるフレーム、大きなずれ、連番の欠落を確認できます。デスクトップのプレビューにモニターのカラープロファイルを使用し、darktable で現像した画像を CLI で処理できます。
- TIFF のデコードと OpenCL による位置合わせの変換が高速になりました。対応環境では起動済みの StackMFF V4 CUDA ワーカーを再利用します。ウェブサイトとマニュアルはデスクトップ版の全 12 言語に対応します。""",
        "es": """- Elige un fotograma de referencia, equilibra la exposición por canal RGB, corrige píxeles calientes y muertos persistentes y pinta máscaras de exclusión de fusión por fotograma.
- Fusiona pilas Z de OME-TIFF por serie, canal e instante. Une escaneos de microscopio calibrados en archivos TIFF o BigTIFF conservando el espaciado físico y el origen.
- Exporta profundidad como PNG en color o TIFF de coma flotante de 32 bits, mide perfiles de línea y alturas de escalón calibrados y guarda proyectos de retoque con su historial de deshacer y rehacer.
- Revisa posibles duplicados, desplazamientos grandes y saltos de numeración de enfoque en la vigilancia de carpetas. Las vistas previas usan el perfil del monitor y la CLI procesa imágenes reveladas en darktable.
- Se aceleran la decodificación TIFF y las transformaciones de alineación con OpenCL. En equipos compatibles, la aplicación reutiliza el proceso CUDA de StackMFF V4 ya inicializado. El sitio web y los manuales están disponibles en los 12 idiomas de la aplicación.""",
        "de": """- Wählen Sie ein Quellbild als Belichtungsreferenz, gleichen Sie RGB-Kanäle einzeln ab, korrigieren Sie dauerhaft helle und ausgefallene Pixel und zeichnen Sie Ausschlussmasken pro Bild.
- Fusionieren Sie Z-Stapel aus OME-TIFF nach Serie, Kanal und Zeitpunkt. Setzen Sie kalibrierte Mikroskopscans als TIFF oder BigTIFF mit physischem Abstand und Ursprung zusammen.
- Exportieren Sie Tiefendaten als Farb-PNG oder 32-Bit-Gleitkomma-TIFF, messen Sie kalibrierte Linienprofile und Stufenhöhen und speichern Sie Retuscheprojekte mit dem Verlauf für Rückgängig und Wiederholen.
- Prüfen Sie in der Ordnerüberwachung mögliche Duplikate, große Verschiebungen und Lücken in nummerierten Fokusschritten. Vorschauen verwenden das Monitorprofil und die CLI verarbeitet in darktable entwickelte Bilder.
- TIFF-Dekodierung und OpenCL-Transformationen für die Ausrichtung sind schneller. Auf unterstützten Systemen verwendet die Desktop-App den bereits initialisierten StackMFF-V4-CUDA-Prozess erneut. Website und Handbücher stehen in allen 12 Desktop-Sprachen bereit.""",
        "fr": """- Choisissez une image de référence, équilibrez l’exposition par canal RVB, corrigez les pixels chauds et morts persistants et peignez des masques d’exclusion de fusion par image.
- Fusionnez les piles Z OME-TIFF par série, canal et instant. Assemblez les acquisitions microscopiques calibrées en TIFF ou BigTIFF en conservant l’espacement physique et l’origine.
- Exportez la profondeur en PNG couleur ou en TIFF flottant 32 bits, mesurez des profils linéaires et des hauteurs de marche calibrés et enregistrez les projets de retouche avec leur historique d’annulation et de rétablissement.
- Repérez les doublons possibles, les grands décalages et les pas de mise au point numérotés manquants dans le moniteur de dossiers. Les aperçus utilisent le profil de l’écran et la CLI traite les images développées dans darktable.
- Le décodage TIFF et les transformations d’alignement OpenCL sont plus rapides. Sur les systèmes compatibles, l’application réutilise le processus CUDA de StackMFF V4 déjà initialisé. Le site et les manuels couvrent les 12 langues de l’application.""",
        "ru": """- Выбирайте исходный кадр для сопоставления экспозиции, балансируйте каналы RGB, исправляйте устойчивые горячие и битые пиксели и рисуйте маски исключения для отдельных кадров.
- Объединяйте Z-стеки OME-TIFF по сериям, каналам и моментам съёмки. Сшивайте калиброванные микроскопические сканы в TIFF или BigTIFF с сохранением физических интервалов и начала координат.
- Экспортируйте глубину в цветной PNG или 32-битный TIFF с плавающей точкой, измеряйте калиброванные линейные профили и высоты ступеней и сохраняйте проекты ретуши с историей отмены и повтора.
- Проверяйте возможные дубликаты, большие смещения и пропущенные номера шагов фокусировки в отслеживаемых папках. Предпросмотр учитывает профиль монитора, а CLI обрабатывает изображения, проявленные в darktable.
- Ускорены декодирование TIFF и преобразования выравнивания на OpenCL. На поддерживаемых системах приложение повторно использует запущенный процесс StackMFF V4 CUDA. Сайт и руководства доступны на всех 12 языках приложения.""",
        "ko": """- 원본 프레임에서 노출 기준을 선택하고 RGB 채널별로 노출을 맞추며, 지속적으로 나타나는 핫 픽셀과 데드 픽셀을 보정하고 프레임별 융합 제외 마스크를 칠할 수 있습니다.
- OME-TIFF의 시리즈, 채널, 시간대별 Z 스택을 융합할 수 있습니다. 보정된 현미경 스캔을 물리적 간격과 원점을 유지한 TIFF 또는 BigTIFF로 이어 붙일 수 있습니다.
- 깊이를 컬러 PNG 또는 32비트 부동소수점 TIFF로 내보내고 보정된 선 프로파일과 단차 높이를 측정할 수 있습니다. 리터치 프로젝트에 실행 취소 및 다시 실행 기록도 저장됩니다.
- 폴더 감시에서 중복 의심 프레임, 큰 위치 차이, 누락된 초점 단계 번호를 확인할 수 있습니다. 미리보기에 모니터 색상 프로필을 적용하고, darktable에서 현상한 이미지를 CLI로 처리할 수 있습니다.
- TIFF 디코딩과 OpenCL 정합 변환이 빨라졌습니다. 지원 환경에서는 초기화된 StackMFF V4 CUDA 작업 프로세스를 재사용합니다. 웹사이트와 설명서는 데스크톱의 12개 언어를 모두 지원합니다.""",
        "pt": """- Escolha um quadro de referência, equilibre a exposição por canal RGB, corrija pixels quentes e mortos persistentes e pinte máscaras de exclusão de fusão por quadro.
- Combine pilhas Z do OME-TIFF por série, canal e instante. Monte digitalizações calibradas de microscópio em TIFF ou BigTIFF, preservando o espaçamento físico e a origem.
- Exporte profundidade como PNG colorido ou TIFF de ponto flutuante de 32 bits, meça perfis de linha e alturas de degrau calibrados e salve projetos de retoque com histórico de desfazer e refazer.
- Revise possíveis duplicatas, deslocamentos grandes e números de etapas de foco ausentes nas pastas monitoradas. As prévias usam o perfil do monitor e a CLI processa imagens reveladas no darktable.
- A decodificação TIFF e as transformações de alinhamento com OpenCL estão mais rápidas. Em sistemas compatíveis, o aplicativo reutiliza o processo CUDA do StackMFF V4 já inicializado. O site e os manuais estão disponíveis nos 12 idiomas do aplicativo.""",
        "it": """- Scegli un fotogramma di riferimento, bilancia l’esposizione per canale RGB, correggi pixel caldi e morti persistenti e dipingi maschere di esclusione dalla fusione per singoli fotogrammi.
- Fondi pile Z OME-TIFF per serie, canale e istante. Unisci scansioni al microscopio calibrate in TIFF o BigTIFF conservando la spaziatura fisica e l’origine.
- Esporta la profondità come PNG a colori o TIFF a virgola mobile a 32 bit, misura profili lineari e altezze di gradino calibrati e salva i progetti di ritocco con la cronologia di annullamento e ripristino.
- Verifica possibili duplicati, spostamenti ampi e salti nella numerazione dei passi di messa a fuoco nelle cartelle monitorate. Le anteprime usano il profilo del monitor e la CLI elabora le immagini sviluppate in darktable.
- La decodifica TIFF e le trasformazioni di allineamento OpenCL sono più rapide. Sui sistemi supportati l’app riutilizza il processo CUDA di StackMFF V4 già inizializzato. Il sito e i manuali sono disponibili in tutte le 12 lingue dell’app.""",
        "nl": """- Kies een bronbeeld als belichtingsreferentie, balanceer belichting per RGB-kanaal, herstel aanhoudende hete en dode pixels en schilder per beeld een masker om gebieden van fusie uit te sluiten.
- Fuseer OME-TIFF Z-stapels per serie, kanaal en tijdstip. Voeg gekalibreerde microscoopscans samen tot TIFF of BigTIFF met behoud van fysieke afstanden en oorsprong.
- Exporteer diepte als kleuren-PNG of 32-bits floatingpoint-TIFF, meet gekalibreerde lijnprofielen en staphoogtes en sla retoucheerprojecten op met hun geschiedenis voor ongedaan maken en opnieuw uitvoeren.
- Bekijk mogelijke duplicaten, grote verschuivingen en ontbrekende focusstapnummers in bewaakte mappen. Voorbeelden gebruiken het monitorprofiel en de CLI verwerkt beelden die met darktable zijn ontwikkeld.
- TIFF-decodering en OpenCL-transformaties voor uitlijning zijn sneller. Op ondersteunde systemen hergebruikt de app het opgewarmde StackMFF V4 CUDA-proces. Website en handleidingen zijn in alle 12 desktoptalen beschikbaar.""",
        "pl": """- Wybierz klatkę odniesienia dla ekspozycji, wyrównuj ekspozycję w poszczególnych kanałach RGB, koryguj stale występujące gorące i martwe piksele oraz maluj maski wykluczające dla poszczególnych klatek.
- Scalaj stosy Z OME-TIFF według serii, kanału i chwili rejestracji. Łącz skalibrowane skany mikroskopowe w TIFF lub BigTIFF z zachowaniem fizycznych odstępów i początku układu współrzędnych.
- Eksportuj głębię jako kolorowy PNG lub 32-bitowy zmiennoprzecinkowy TIFF, mierz skalibrowane profile liniowe i wysokości stopni oraz zapisuj projekty retuszu z historią cofania i ponawiania operacji.
- Sprawdzaj możliwe duplikaty, duże przesunięcia i brakujące numery kroków ostrości w obserwowanych folderach. Podgląd uwzględnia profil monitora, a CLI przetwarza obrazy wywołane w darktable.
- Przyspieszono dekodowanie TIFF i przekształcenia wyrównujące OpenCL. Na obsługiwanych systemach aplikacja ponownie wykorzystuje zainicjowany proces CUDA StackMFF V4. Witryna i podręczniki są dostępne we wszystkich 12 językach aplikacji.""",
    },
    "2.1.0": {
        "en": """- Major speed and scalability upgrades across OpenFocus A, B, and C, ECC and OpenFocusAlign registration, GFG-FGF, and DCT/DTCWT, with DCT, DTCWT, Guided Filter, and GFG-FGF now graduated as standard fusion methods alongside OpenFocus A/B/C.
- Desktop ECC can use larger scale changes when the match is reliable and keeps all frames when it falls back. Camera previews load faster for Olympus ORF and Canon CR3. Auto Background preserves soft foreground details.
- New experimental StackMFF V4 Flash neural focus stacking and depth estimation (`stackmffv4`) with bundled weights; legacy StackMFF V1-V3 models remain accessible under Settings -> Advanced Settings -> Enable legacy features.
- Upgraded interactive HTML5 exports: standalone HTML5 WebGL 3D depth viewer export, and HTML5 animation exports with a desktop-parity magnifier loupe and 12-language offline switcher.
- Expanded output workflows: Batch Processing and Watch Folders now support Linear DNG export, large layered PSD/PSB v2 (64-bit) exports run in bounded memory with progress reporting, and the Result panel adds 1:1 / Fit-to-Window / continuous zoom controls.
- Compact right-hand control panel, refreshed Retouch workflow with faster bounded sharpness maps, interactive Context Help (`H` / menubar beacon) across dialogs, and incremental `.ofdelta.zip` / `2.0.0` patch updates across Windows, macOS, and Linux.""",
        "zh": """- 全面提升 OpenFocus A/B/C、ECC 与 OpenFocusAlign 配准、GFG-FGF 及 DCT/DTCWT 的性能与大图可扩展性；DCT、DTCWT、引导滤波与 GFG-FGF 已转正为常规融合算法。
- 桌面 ECC 在匹配可靠时可放宽缩放限制，回退时保留全部帧继续融合。奥林巴斯 ORF 和佳能 CR3 的预览更快，自动背景会保留虚化的近处前景细节。
- 新增实验性 StackMFF V4 Flash 神经融合与深度估计模型（`stackmffv4`）并随安装包内置权重；历史 StackMFF V1–V3 模型可在「设置 → 高级设置 → 启用遗留功能」中按需开启。
- 交互式 HTML5 导出升级：新增独立 HTML5 WebGL 3D 深度查看器导出，HTML5 动画导出新增与桌面端一致的局部放大镜及 12 种语言离线切换。
- 输出与界面流程增强：批处理与监控文件夹新增 Linear DNG 输出，大型分层 PSD/PSB v2（64 位）支持有界内存进度导出；结果视图新增 1:1、适应窗口与连续缩放工具栏。
- 新增紧凑右侧控制面板、优化的修饰工作区与有界锐度图计算、全对话框上下文帮助（按住 `H` 或拖拽帮助信标），并支持面向 v2.0.0 与 Beta 通道的增量更新包。""",
        "ja": """- OpenFocus A/B/C、ECC・OpenFocusAlign 位置合わせ、GFG-FGF、DCT/DTCWT を高速化・省メモリ化し、DCT、DTCWT、Guided Filter、GFG-FGF を標準手法に昇格しました。
- デスクトップ版の ECC は、信頼できるマッチングでは大きな拡大縮小を許容し、代替処理でも全フレームを合成に使用します。Olympus ORF と Canon CR3 のプレビューを高速化し、自動背景ではぼけた前景のディテールを保持します。
- 実験的な StackMFF V4 Flash ニューラル融合・深度推定（`stackmffv4`）を同梱ウェイト付きで追加し、従来の V1–V3 モデルは「設定 → 詳細設定」のレガシー機能から利用できます。
- 対話型 HTML5 出力を強化：単体動作する HTML5 WebGL 3D 深度ビューア書き出し、ならびに拡大ルーペと 12 言語切り替えを備えた HTML5 アニメーション書き出しを追加しました。
- バッチ処理と監視フォルダーで Linear DNG 書き出しに対応し、大容量レイヤー PSD/PSB v2（64bit）の進捗付き省メモリ書き出し、結果ビューの 1:1 / 全体表示 / 連続ズームを追加しました。
- コンパクトな右側パネル、改善されたレタッチ作業画面、全ダイアログ対応のコンテキストヘルプ（`H` キー）、v2.0.0 向けパッチと `.ofdelta.zip` 差分更新を提供します。""",
        "es": """- Importantes mejoras de velocidad y uso de memoria en OpenFocus A/B/C, registro ECC y OpenFocusAlign, GFG-FGF y DCT/DTCWT; DCT, DTCWT, Filtro Guiado y GFG-FGF pasan a ser métodos estándar.
- ECC admite cambios de escala mayores cuando la coincidencia es fiable y conserva todos los fotogramas si recurre a un ajuste alternativo. Las vistas previas de Olympus ORF y Canon CR3 se abren más rápido. Fondo automático conserva los detalles desenfocados del primer plano.
- Nuevo modelo experimental StackMFF V4 Flash (`stackmffv4`) con pesos incluidos; los modelos heredados StackMFF V1–V3 siguen disponibles activando funciones heredadas en Configuración avanzada.
- Exportaciones HTML5 interactivas mejoradas: visor 3D WebGL independiente para mapas de profundidad y visor HTML5 animado con lupa de escritorio y selector sin conexión de 12 idiomas.
- Procesamiento por lotes y carpetas vigiladas compatibles con Linear DNG, exportación PSD/PSB v2 de 64 bits con memoria acotada y nueva barra de zoom 1:1 / Ajustar en Resultados.
- Panel derecho compacto, espacio de Retoque optimizado, Ayuda contextual interactiva (`H`) en todos los diálogos y actualizaciones incrementales `.ofdelta.zip` / parche desde v2.0.0.""",
        "de": """- Deutliche Geschwindigkeits- und Speicheroptimierungen für OpenFocus A/B/C, ECC- und OpenFocusAlign-Registrierung, GFG-FGF sowie DCT/DTCWT; DCT, DTCWT, Guided Filter und GFG-FGF sind nun Standardmethoden.
- ECC erlaubt bei zuverlässiger Übereinstimmung größere Maßstabsänderungen und behält bei einer Ersatzlösung alle Bilder für die Fusion. Olympus-ORF- und Canon-CR3-Vorschauen erscheinen schneller. Der automatische Hintergrund erhält unscharfe Vordergrunddetails.
- Neues experimentelles StackMFF V4 Flash Modell (`stackmffv4`) mit integrierten Gewichten; ältere StackMFF V1–V3 Modelle bleiben über Einstellungen → Erweiterte Einstellungen → Legacy-Funktionen verfügbar.
- Erweiterte interaktive HTML5-Exporte: eigenständiger HTML5-WebGL-3D-Tiefenbetrachter sowie animierter HTML5-Export mit Lupe und 12-Sprachen-Umschalter offline.
- Stapelverarbeitung und Überwachungsordner unterstützen nun Linear DNG; große PSD/PSB v2 (64-Bit)-Exporte laufen speicherbegrenzt mit Fortschritt; Ergebnisansicht mit 1:1-, Einpassen- und stufenlosem Zoom.
- Kompaktes rechtes Bedienfeld, überarbeitete Retusche-Oberfläche, vollständige Kontexthilfe (`H`) in allen Dialogen sowie inkrementelle `.ofdelta.zip`- und v2.0.0-Patch-Updates.""",
        "fr": """- Gains majeurs de vitesse et de mémoire sur OpenFocus A/B/C, l'alignement ECC et OpenFocusAlign, GFG-FGF et DCT/DTCWT ; DCT, DTCWT, Filtre guidé et GFG-FGF deviennent des méthodes standard.
- L’alignement ECC accepte de plus grands écarts d’échelle lorsque la correspondance est fiable et conserve toutes les images en cas de repli. Les aperçus Olympus ORF et Canon CR3 s’affichent plus vite. L’arrière-plan automatique préserve les détails flous du premier plan.
- Nouveau modèle expérimental StackMFF V4 Flash (`stackmffv4`) avec poids intégrés ; les anciens modèles StackMFF V1–V3 restent accessibles via Paramètres → Paramètres avancés → Fonctions héritées.
- Exports HTML5 interactifs améliorés : visionneuse 3D WebGL autonome de carte de profondeur, et animation HTML5 dotée d'une loupe fidèle au bureau et d'un sélecteur hors ligne en 12 langues.
- Traitement par lots et dossiers surveillés compatibles Linear DNG, export PSD/PSB v2 64 bits à mémoire bornée avec progression, et contrôles de zoom 1:1 / Ajuster / continu dans Résultat.
- Panneau droit compact, atelier Retouche amélioré, aide contextuelle interactive (`H`) sur tous les dialogues et mises à jour différentielles `.ofdelta.zip` / correctif depuis v2.0.0.""",
        "ru": """- Значительное ускорение и снижение потребления памяти в OpenFocus A/B/C, выравнивании ECC и OpenFocusAlign, GFG-FGF и DCT/DTCWT; DCT, DTCWT, Guided Filter и GFG-FGF переведены в основные методы.
- ECC допускает большие изменения масштаба при надёжном совпадении и сохраняет все кадры при переходе на запасной вариант. Предпросмотры Olympus ORF и Canon CR3 открываются быстрее. Автофон сохраняет размытые детали переднего плана.
- Новая экспериментальная нейросеть StackMFF V4 Flash (`stackmffv4`) со встроенными весами; прежние модели StackMFF V1–V3 доступны при включении устаревших функций в расширенных настройках.
- Обновлённый интерактивный экспорт HTML5: автономный 3D-просмотрщик карты глубины на WebGL и HTML5-анимация с лупой настольного уровня и офлайн-переключением 12 языков.
- Экспорт Linear DNG в пакетной обработке и отслеживаемых папках, многослойный PSD/PSB v2 (64-бит) с ограниченной памятью и панель масштаба 1:1 / по окну в окне результата.
- Компактная правая панель, обновлённая ретушь, контекстная справка (`H`) во всех диалогах и инкрементальные обновления `.ofdelta.zip` / патч с v2.0.0.""",
        "ko": """- OpenFocus A/B/C, ECC 및 OpenFocusAlign 정합, GFG-FGF, DCT/DTCWT의 속도와 메모리 효율이 크게 향상되었으며 DCT, DTCWT, Guided Filter, GFG-FGF가 정식 메서드로 승격되었습니다.
- ECC는 정합이 신뢰할 만할 때 더 큰 배율 변화를 허용하며 대체 변환을 적용할 때도 모든 프레임을 융합에 사용합니다. Olympus ORF와 Canon CR3 미리보기가 빨라졌고, 자동 배경은 흐릿한 전경 디테일을 보존합니다.
- 가중치가 포함된 실험적 StackMFF V4 Flash 신경망 융합/깊이 모델(`stackmffv4`)을 추가했으며, 기존 V1–V3 모델은 고급 설정의 레거시 기능 활성화로 계속 사용할 수 있습니다.
- 대화형 HTML5 내보내기 강화: 독립형 HTML5 WebGL 3D 깊이 뷰어 내보내기와 데스크톱 동일 수준의 돋보기 및 12개 언어 오프라인 전환을 지원하는 HTML5 애니메이션 내보내기를 제공합니다.
- 일괄 처리 및 감시 폴더의 Linear DNG 내보내기, 대용량 레이어드 PSD/PSB v2(64비트) 제한 메모리 내보내기, 결과 창의 1:1·창 맞춤·연속 줌 도구를 추가했습니다.
- 컴팩트한 우측 제어 패널, 개선된 리터치 작업 공간, 전체 대화상자 상황별 도움말(`H`), v2.0.0 패치 및 `.ofdelta.zip` 증분 업데이트를 지원합니다.""",
        "pt": """- Grandes ganhos de velocidade e memória em OpenFocus A/B/C, alinhamento ECC e OpenFocusAlign, GFG-FGF e DCT/DTCWT; DCT, DTCWT, Filtro Guiado e GFG-FGF agora são métodos padrão.
- O ECC aceita variações maiores de escala quando a correspondência é confiável e mantém todos os quadros ao usar o alinhamento alternativo. As prévias Olympus ORF e Canon CR3 abrem mais rápido. Fundo automático preserva detalhes desfocados no primeiro plano.
- Novo modelo experimental StackMFF V4 Flash (`stackmffv4`) com pesos incluídos; os modelos legados StackMFF V1–V3 continuam disponíveis ativando recursos legados nas Configurações Avançadas.
- Exportações HTML5 interativas aprimoradas: visualizador 3D WebGL independente do mapa de profundidade e animação HTML5 com lupa equivalente à do desktop e troca offline entre 12 idiomas.
- Processamento em lote e pastas monitoradas com suporte a Linear DNG, exportação PSD/PSB v2 de 64 bits com memória limitada e barra de zoom 1:1 / Ajustar na visualização de Resultados.
- Painel direito compacto, Retoque aprimorado, ajuda contextual interativa (`H`) em todos os diálogos e atualizações incrementais `.ofdelta.zip` / patch a partir da v2.0.0.""",
        "it": """- Notevoli miglioramenti di velocità e memoria per OpenFocus A/B/C, allineamento ECC e OpenFocusAlign, GFG-FGF e DCT/DTCWT; DCT, DTCWT, Guided Filter e GFG-FGF diventano metodi standard.
- L’allineamento ECC accetta variazioni di scala più ampie con una corrispondenza affidabile e mantiene tutti i fotogrammi quando usa una trasformazione di ripiego. Le anteprime Olympus ORF e Canon CR3 si aprono più rapidamente. Sfondo automatico conserva i dettagli sfocati in primo piano.
- Nuovo modello sperimentale StackMFF V4 Flash (`stackmffv4`) con pesi inclusi; i modelli precedenti StackMFF V1–V3 restano disponibili abilitando le funzioni legacy nelle Impostazioni avanzate.
- Esportazioni HTML5 interattive potenziate: visualizzatore 3D WebGL autonomo della mappa di profondità e animazione HTML5 con lente d'ingrandimento pari al desktop e selettore offline in 12 lingue.
- Elaborazione batch e cartelle monitorate con esportazione Linear DNG, esportazione PSD/PSB v2 a 64 bit a memoria limitata e nuova barra zoom 1:1 / Adatta nel pannello Risultato.
- Pannello destro compatto, Ritocco aggiornato, guida contestuale interattiva (`H`) in tutte le finestre e aggiornamenti incrementali `.ofdelta.zip` / patch da v2.0.0.""",
        "nl": """- Grote snelheids- en geheugenverbeteringen in OpenFocus A/B/C, ECC- en OpenFocusAlign-uitlijning, GFG-FGF en DCT/DTCWT; DCT, DTCWT, Guided Filter en GFG-FGF zijn nu standaardmethoden.
- ECC staat grotere schaalverschillen toe bij een betrouwbare overeenkomst en behoudt alle frames als een eerdere transformatie nodig is. Olympus ORF- en Canon CR3-voorbeelden openen sneller. Automatische achtergrond behoudt onscherpe details op de voorgrond.
- Nieuw experimenteel StackMFF V4 Flash-model (`stackmffv4`) met meegeleverde gewichten; oudere StackMFF V1–V3-modellen blijven beschikbaar via Geavanceerde instellingen → Legacy-functies inschakelen.
- Vernieuwde interactieve HTML5-exports: zelfstandige HTML5 WebGL 3D-diepteviewer en HTML5-animatie-export met desktop-loep en offline taalwisselaar voor 12 talen.
- Batchverwerking en bewaakte mappen ondersteunen nu Linear DNG-export, grote PSD/PSB v2 (64-bit)-exports draaien met begrensd geheugen en het Resultaatpaneel biedt 1:1 / Passend / vloeiende zoom.
- Compact rechterpaneel, vernieuwde Retoucheer-werkruimte, interactieve contextuele hulp (`H`) in alle dialoogvensters en incrementele `.ofdelta.zip`- en v2.0.0-patch-updates.""",
        "pl": """- Znaczne przyspieszenie i optymalizacja pamięci w OpenFocus A/B/C, wyrównywaniu ECC i OpenFocusAlign, GFG-FGF oraz DCT/DTCWT; DCT, DTCWT, filtr kierowany i GFG-FGF są teraz standardowymi metodami.
- Wyrównanie ECC dopuszcza większe zmiany skali przy wiarygodnym dopasowaniu i zachowuje wszystkie klatki przy użyciu transformacji zastępczej. Podglądy plików Olympus ORF i Canon CR3 otwierają się szybciej. Automatyczne tło zachowuje nieostre szczegóły pierwszego planu.
- Nowy eksperymentalny model StackMFF V4 Flash (`stackmffv4`) z wbudowanymi wagami; starsze modele StackMFF V1–V3 są nadal dostępne po włączeniu funkcji starszych w Ustawieniach zaawansowanych.
- Rozbudowane interaktywne eksporty HTML5: samodzielna przeglądarka 3D WebGL mapy głębi oraz eksport animacji HTML5 z lupą na wzór aplikacji desktopowej i przełącznikiem 12 języków offline.
- Przetwarzanie wsadowe i obserwowane foldery obsługują eksport Linear DNG, eksport warstwowy PSD/PSB v2 (64-bit) działa w ograniczonej pamięci z raportowaniem postępu, a widok wyniku zyskał kontrolki 1:1 / Dopasuj.
- Kompaktowy panel prawy, odświeżony tryb Retuszu, pełna pomoc kontekstowa (`H`) we wszystkich oknach oraz przyrostowe aktualizacje `.ofdelta.zip` i łatka z wersji v2.0.0.""",
    },
    "2.0.0": {
        "en": """- OpenFocus A, B and C are the stable fusion methods. To use other methods, choose Settings → Advanced Settings → Enable experimental features, or pass `--experimental` in the headless CLI. Experimental DTCWT can use OpenCL on compatible devices with a working driver.
- Inspect original pixels in the loupe and side-by-side previews. Method Comparison opens in whole-image view and reuses compatible workspace results with their original settings and alignment. At 100%, one image pixel maps to one physical display pixel, including on high-DPI screens.
- Retouch Result can open workspace outputs or existing image files. Auto background replaces the stacked background using a source frame, and the Source Brush lets you retouch selected areas from source images.
- The desktop app requires sign-in and can reopen offline with a saved session. Installed, portable and source builds share one account device slot for the same Windows user.
- The website detects your platform for the latest stable desktop download. Windows 10/11 x64 and Apple Silicon macOS builds are unsigned, so SmartScreen or Gatekeeper may warn. The Linux x86_64 desktop archive requires glibc 2.35 or later and an X11 or Wayland session. Install the headless CLI separately with `pip install openfocus` on Windows, macOS or Linux.
- Compatible Windows x64 systems with NVIDIA GPUs can install optional TensorRT and PyTorch CUDA components for experimental StackMFF from Setup or Settings. Engine availability depends on hardware, drivers and memory. OpenFocus reports the engine actually used.""",
        "zh": """- OpenFocus A、B 和 C 是稳定版融合方法。要使用其他方法，请在「设置 → 高级设置」中选择「启用实验性功能」，或在无界面 CLI 中添加 `--experimental`。实验性 DTCWT 可在驱动正常的兼容设备上使用 OpenCL。
- 放大镜和并排预览可查看原始像素。「方法对比」默认以整图视图打开，复用工作区中兼容的结果及其原有设置和对齐状态。在 100% 视图中，一个图像像素对应一个物理屏幕像素，高分屏也是如此。
- 「修饰结果」可以打开工作区输出或已有图像文件。「自动背景」使用源帧替换融合背景，也可用源图画笔从源图中选取内容来修饰局部区域。
- 桌面版需要登录，保存的会话可用于离线打开应用。同一 Windows 用户的安装版、便携版和源码运行版共用一个账户设备名额。
- 官网自动识别平台并提供最新稳定版桌面下载。Windows 10/11 x64 和 Apple 芯片 macOS 版本未签名，SmartScreen 或 Gatekeeper 可能发出提示。Linux x86_64 桌面压缩包需要 glibc 2.35 或更高版本，以及 X11 或 Wayland 会话。在 Windows、macOS 或 Linux 上可另用 `pip install openfocus` 安装无界面 CLI。
- 配备兼容 NVIDIA GPU 的 Windows x64 系统可从安装程序或设置中为实验性 StackMFF 安装可选的 TensorRT 和 PyTorch CUDA 组件。可用引擎取决于硬件、驱动和内存，OpenFocus 会显示实际使用的引擎。""",
        "ja": """- OpenFocus A、B、C が安定版の融合手法です。他の手法を使うには「設定 → 詳細設定」で「実験的機能を有効にする」を選ぶか、ヘッドレス CLI に `--experimental` を指定してください。実験的な DTCWT は、対応デバイスと正常に動作するドライバーがあれば OpenCL を利用できます。
- ルーペや並列プレビューで元の画素を確認できます。「手法比較」は画像全体を表示して開き、互換性のあるワークスペースの結果を元の設定と位置合わせのまま再利用します。100% 表示では、高 DPI 画面でも画像の 1 画素が物理画面の 1 ピクセルに対応します。
- 「結果のレタッチ」では、ワークスペースの出力や既存の画像ファイルを開けます。自動背景はソースフレームで合成背景を置き換え、ソースブラシはソース画像を使って選択した箇所をレタッチできます。
- デスクトップ版にはサインインが必要です。保存済みのセッションはオフラインでも使えます。同じ Windows ユーザーのインストール版、ポータブル版、ソースからの起動は、アカウントのデバイス登録枠を 1 つ共有します。
- 公式サイトがプラットフォームを判別し、最新の安定版デスクトップ用ダウンロードを案内します。Windows 10/11 x64 版と Apple シリコン搭載 Mac 版は署名されていないため、SmartScreen や Gatekeeper が警告することがあります。Linux x86_64 のデスクトップアーカイブには glibc 2.35 以降と X11 または Wayland のセッションが必要です。ヘッドレス CLI は Windows、macOS、Linux で `pip install openfocus` から別途インストールできます。
- 対応する NVIDIA GPU を備えた Windows x64 では、セットアップまたは設定から実験的な StackMFF 用の TensorRT と PyTorch CUDA を追加できます。利用可能なエンジンはハードウェア、ドライバー、メモリに依存します。OpenFocus は実際に使ったエンジンを表示します。""",
        "es": """- OpenFocus A, B y C son los métodos de fusión estables. Para usar otros métodos, elige Ajustes → Ajustes avanzados → Activar funciones experimentales o pasa `--experimental` en la CLI sin interfaz gráfica. El método experimental DTCWT puede usar OpenCL en dispositivos compatibles con un controlador operativo.
- Examina los píxeles originales con la lupa y las vistas previas en paralelo. Comparación de métodos se abre con la imagen completa y reutiliza los resultados compatibles del espacio de trabajo con sus ajustes y alineación originales. Al 100 %, cada píxel de imagen corresponde a un píxel físico de la pantalla, incluso en pantallas de alta densidad.
- Retocar resultado puede abrir salidas del espacio de trabajo o archivos de imagen existentes. Fondo automático sustituye el fondo fusionado por un fotograma fuente y el pincel de origen permite retocar zonas concretas con las imágenes fuente.
- La aplicación de escritorio requiere iniciar sesión y puede abrirse sin conexión con una sesión guardada. Las versiones instalada, portátil y ejecutada desde el código fuente ocupan una sola plaza de dispositivo en la cuenta para el mismo usuario de Windows.
- El sitio web detecta tu plataforma y ofrece la última descarga estable de escritorio. Las ediciones para Windows 10/11 x64 y macOS con Apple Silicon no están firmadas, por lo que SmartScreen o Gatekeeper pueden mostrar un aviso. El archivo de escritorio para Linux x86_64 necesita glibc 2.35 o posterior y una sesión X11 o Wayland. Instala por separado la CLI sin interfaz gráfica con `pip install openfocus` en Windows, macOS o Linux.
- Los equipos Windows x64 con una GPU NVIDIA compatible pueden instalar desde el instalador o Ajustes los componentes opcionales TensorRT y PyTorch CUDA para el método experimental StackMFF. La disponibilidad de cada motor depende del hardware, los controladores y la memoria. OpenFocus indica el motor que se utilizó.""",
        "de": """- OpenFocus A, B und C sind die stabilen Fusionsmethoden. Andere Methoden lassen sich unter Einstellungen → Erweiterte Einstellungen → Experimentelle Funktionen aktivieren oder in der Headless-CLI mit `--experimental` freischalten. Die experimentelle DTCWT-Methode kann OpenCL auf kompatiblen Geräten mit funktionierendem Treiber nutzen.
- Lupe und nebeneinander angeordnete Vorschauen zeigen Originalpixel. Der Methodenvergleich öffnet sich in der Ganzbildansicht und verwendet kompatible Arbeitsbereichsergebnisse mit ihren ursprünglichen Einstellungen und ihrer Ausrichtung erneut. Bei 100 % entspricht ein Bildpixel einem physischen Bildschirmpixel, auch auf hochauflösenden Displays.
- Ergebnis retuschieren öffnet Ausgaben aus dem Arbeitsbereich oder vorhandene Bilddateien. Der automatische Hintergrund ersetzt den fusionierten Hintergrund durch ein Quellbild, und mit dem Quellpinsel lassen sich einzelne Bereiche aus Quellbildern retuschieren.
- Die Desktop-App erfordert eine Anmeldung und lässt sich mit einer gespeicherten Sitzung offline öffnen. Installierte, portable und aus dem Quellcode gestartete Versionen belegen beim selben Windows-Benutzer gemeinsam einen Geräteplatz im Konto.
- Die Website erkennt die Plattform und bietet den aktuellen stabilen Desktop-Download an. Die Versionen für Windows 10/11 x64 und macOS auf Apple Silicon sind unsigniert, daher können SmartScreen oder Gatekeeper warnen. Das Desktop-Archiv für Linux x86_64 benötigt glibc 2.35 oder neuer und eine X11- oder Wayland-Sitzung. Die Headless-CLI lässt sich unter Windows, macOS oder Linux separat mit `pip install openfocus` installieren.
- Auf kompatiblen Windows-x64-Systemen mit NVIDIA-GPU lassen sich TensorRT und PyTorch CUDA für das experimentelle StackMFF über das Installationsprogramm oder die Einstellungen nachrüsten. Welche Engine verfügbar ist, hängt von Hardware, Treibern und Speicher ab. OpenFocus zeigt die tatsächlich verwendete Engine an.""",
        "fr": """- OpenFocus A, B et C sont les méthodes de fusion stables. Pour accéder aux autres méthodes, choisissez Paramètres → Paramètres avancés → Activer les fonctions expérimentales ou utilisez `--experimental` dans la CLI sans interface graphique. La méthode expérimentale DTCWT peut utiliser OpenCL sur les appareils compatibles dotés d’un pilote fonctionnel.
- La loupe et les aperçus côte à côte affichent les pixels d’origine. La comparaison de méthodes s’ouvre sur l’image entière et réutilise les résultats compatibles de l’espace de travail avec leurs réglages et leur recalage d’origine. À 100 %, un pixel d’image correspond à un pixel physique de l’écran, même en haute densité.
- Retoucher le résultat permet d’ouvrir les sorties de l’espace de travail ou des fichiers image existants. L’arrière-plan automatique remplace le fond fusionné par une image source, et le pinceau source permet de retoucher des zones choisies à partir des images sources.
- L’application de bureau exige une connexion au compte et peut se rouvrir hors ligne avec une session enregistrée. Les versions installée, portable et exécutée depuis les sources occupent une seule place d’appareil dans le compte pour un même utilisateur Windows.
- Le site détecte votre plateforme et propose le dernier téléchargement stable pour ordinateur. Les versions Windows 10/11 x64 et macOS sur Apple Silicon ne sont pas signées, donc SmartScreen ou Gatekeeper peuvent afficher un avertissement. L’archive de bureau Linux x86_64 nécessite glibc 2.35 ou ultérieure et une session X11 ou Wayland. La CLI sans interface graphique s’installe séparément avec `pip install openfocus` sous Windows, macOS ou Linux.
- Les systèmes Windows x64 dotés d’un GPU NVIDIA compatible peuvent ajouter TensorRT et PyTorch CUDA pour StackMFF expérimental depuis le programme d’installation ou les paramètres. La disponibilité des moteurs dépend du matériel, des pilotes et de la mémoire. OpenFocus indique le moteur réellement utilisé.""",
        "ru": """- OpenFocus A, B и C — стабильные методы слияния. Чтобы использовать другие методы, выберите «Настройки → Дополнительные настройки → Включить экспериментальные функции» или передайте `--experimental` в CLI без графического интерфейса. Экспериментальный метод DTCWT может использовать OpenCL на совместимом устройстве с рабочим драйвером.
- Лупа и предпросмотр рядом показывают исходные пиксели. «Сравнение методов» открывается в режиме просмотра всего изображения и повторно использует совместимые результаты рабочего пространства с исходными настройками и выравниванием. При масштабе 100% один пиксель изображения соответствует одному физическому пикселю даже на экране с высокой плотностью.
- «Ретушь результата» открывает результаты рабочего пространства и существующие файлы изображений. Автоматический фон заменяет фон результата исходным кадром, а кисть источника позволяет ретушировать отдельные области с помощью исходных изображений.
- Для настольного приложения нужен вход в аккаунт. Сохранённый сеанс позволяет открыть приложение без сети. Установленная, переносимая и запущенная из исходного кода версии для одного пользователя Windows занимают одно место в списке устройств аккаунта.
- Сайт определяет платформу и предлагает последнюю стабильную настольную версию. Сборки для Windows 10/11 x64 и macOS на Apple Silicon не подписаны, поэтому SmartScreen или Gatekeeper могут показать предупреждение. Настольный архив для Linux x86_64 требует glibc 2.35 или новее и сеанс X11 либо Wayland. CLI без графического интерфейса устанавливается отдельно командой `pip install openfocus` на Windows, macOS и Linux.
- На Windows x64 с совместимым GPU NVIDIA можно добавить TensorRT и PyTorch CUDA для экспериментального StackMFF через программу установки или настройки. Доступность движков зависит от оборудования, драйверов и памяти. OpenFocus показывает, какой движок использовался.""",
        "ko": """- OpenFocus A, B, C는 안정 버전의 융합 방식입니다. 다른 방식을 사용하려면 설정 → 고급 설정 → 실험적 기능 활성화를 선택하거나 헤드리스 CLI에서 `--experimental`을 지정하세요. 실험적 DTCWT는 정상 동작하는 드라이버가 설치된 호환 장치에서 OpenCL을 사용할 수 있습니다.
- 확대경과 나란히 표시되는 미리보기에서 원본 픽셀을 확인할 수 있습니다. 방법 비교는 전체 이미지 보기로 열리며 호환되는 작업 영역 결과를 원래 설정과 정합 상태 그대로 다시 사용합니다. 100% 보기에서는 고밀도 화면에서도 이미지 픽셀 하나가 화면의 물리 픽셀 하나에 대응합니다.
- 결과 리터치에서 작업 영역의 출력이나 기존 이미지 파일을 열 수 있습니다. 자동 배경은 융합된 배경을 원본 프레임으로 교체하고, 원본 브러시로 원본 이미지의 내용을 가져와 원하는 영역을 리터치할 수 있습니다.
- 데스크톱 앱은 로그인이 필요하며 저장된 세션으로 오프라인에서 다시 열 수 있습니다. 같은 Windows 사용자 계정으로 실행한 설치형, 휴대용, 소스 빌드는 OpenFocus 계정의 기기 등록 슬롯 하나를 공유합니다.
- 웹사이트에서 플랫폼을 감지해 최신 안정 데스크톱 버전의 다운로드를 제공합니다. Windows 10/11 x64 및 Apple Silicon macOS 빌드는 서명되지 않아 SmartScreen 또는 Gatekeeper 경고가 표시될 수 있습니다. Linux x86_64 데스크톱 아카이브에는 glibc 2.35 이상과 X11 또는 Wayland 세션이 필요합니다. Windows, macOS, Linux에서 `pip install openfocus`로 헤드리스 CLI를 별도로 설치할 수 있습니다.
- 호환 NVIDIA GPU를 갖춘 Windows x64 시스템에서는 설치 프로그램이나 설정에서 실험적 StackMFF용 TensorRT 및 PyTorch CUDA 구성 요소를 선택적으로 설치할 수 있습니다. 엔진을 사용할 수 있는지는 하드웨어, 드라이버, 메모리에 따라 달라집니다. OpenFocus에는 실제로 사용한 엔진이 표시됩니다.""",
        "pt": """- OpenFocus A, B e C são os métodos de fusão estáveis. Para usar os demais métodos, escolha Configurações → Configurações avançadas → Ativar recursos experimentais ou use `--experimental` na CLI sem interface gráfica. O método experimental DTCWT pode usar OpenCL em dispositivos compatíveis com um driver funcional.
- Confira os pixels originais na lupa e nas prévias lado a lado. A Comparação de métodos abre com a imagem inteira e reutiliza resultados compatíveis do espaço de trabalho com suas configurações e seu alinhamento originais. Em 100%, cada pixel da imagem corresponde a um pixel físico da tela, inclusive em telas de alta densidade.
- Retocar resultado abre saídas do espaço de trabalho ou arquivos de imagem existentes. O fundo automático substitui o fundo da fusão por um quadro de origem, e o pincel de origem permite retocar áreas selecionadas com imagens de origem.
- O aplicativo de desktop exige login e pode ser reaberto sem internet com uma sessão salva. As versões instalada, portátil e executada a partir do código-fonte ocupam uma única vaga de dispositivo na conta para o mesmo usuário do Windows.
- O site detecta sua plataforma e oferece o download da versão estável de desktop mais recente. As versões para Windows 10/11 x64 e macOS em Apple Silicon não são assinadas, então o SmartScreen ou o Gatekeeper pode exibir um aviso. O arquivo de desktop para Linux x86_64 exige glibc 2.35 ou mais recente e uma sessão X11 ou Wayland. Instale a CLI sem interface gráfica separadamente com `pip install openfocus` no Windows, macOS ou Linux.
- Em sistemas Windows x64 com GPU NVIDIA compatível, o instalador e as configurações oferecem os componentes opcionais TensorRT e PyTorch CUDA para o StackMFF experimental. A disponibilidade de cada mecanismo depende do hardware, dos drivers e da memória. O OpenFocus informa qual mecanismo foi usado.""",
        "it": """- OpenFocus A, B e C sono i metodi di fusione stabili. Per usare gli altri metodi, scegli Impostazioni → Impostazioni avanzate → Attiva funzioni sperimentali oppure passa `--experimental` alla CLI senza interfaccia grafica. Il metodo sperimentale DTCWT può usare OpenCL sui dispositivi compatibili con un driver funzionante.
- La lente e le anteprime affiancate mostrano i pixel originali. Confronto metodi si apre a immagine intera e riutilizza i risultati compatibili dell’area di lavoro con le impostazioni e l’allineamento originali. Al 100%, ogni pixel dell’immagine corrisponde a un pixel fisico dello schermo, anche sui display ad alta densità.
- Ritocca risultato può aprire i risultati dell’area di lavoro o file immagine esistenti. Lo sfondo automatico sostituisce lo sfondo fuso con un fotogramma sorgente, mentre il pennello sorgente permette di ritoccare zone selezionate usando le immagini sorgente.
- L’app desktop richiede l’accesso e si riapre offline se la sessione è stata salvata. Le versioni installata, portatile e avviata da sorgente occupano un solo posto nell’elenco dei dispositivi dell’account per lo stesso utente Windows.
- Il sito rileva la piattaforma e propone l’ultima versione desktop stabile. Le build per Windows 10/11 x64 e macOS su Apple Silicon non sono firmate, perciò SmartScreen o Gatekeeper possono mostrare un avviso. L’archivio desktop per Linux x86_64 richiede glibc 2.35 o successiva e una sessione X11 o Wayland. La CLI senza interfaccia grafica si installa separatamente con `pip install openfocus` su Windows, macOS o Linux.
- Sui sistemi Windows x64 con GPU NVIDIA compatibile, il programma di installazione e le impostazioni offrono i componenti opzionali TensorRT e PyTorch CUDA per StackMFF sperimentale. La disponibilità dei motori dipende da hardware, driver e memoria. OpenFocus mostra quale motore è stato utilizzato.""",
        "nl": """- OpenFocus A, B en C zijn de stabiele fusiemethoden. Voor andere methoden kies je Instellingen → Geavanceerde instellingen → Experimentele functies inschakelen of geef je `--experimental` mee aan de headless CLI. De experimentele DTCWT-methode kan OpenCL gebruiken op compatibele apparaten met een werkend stuurprogramma.
- Bekijk de oorspronkelijke pixels met de loep en de voorbeelden naast elkaar. Methodenvergelijking opent met het volledige beeld en hergebruikt compatibele resultaten uit de werkruimte met hun oorspronkelijke instellingen en uitlijning. Bij 100% komt één beeldpixel overeen met één fysieke schermpixel, ook op schermen met een hoge pixeldichtheid.
- Met Resultaat retoucheren open je uitvoer uit de werkruimte of bestaande afbeeldingsbestanden. De automatische achtergrond vervangt de gestapelde achtergrond door een bronframe, en met het bronpenseel retoucheer je geselecteerde gebieden met bronbeelden.
- Voor de desktopapp moet je je aanmelden. Met een opgeslagen sessie kun je de app offline openen. De geïnstalleerde, draagbare en vanuit broncode gestarte versies gebruiken voor dezelfde Windows-gebruiker één apparaatregistratie in het account.
- De website detecteert je platform en biedt de nieuwste stabiele desktopdownload aan. De versies voor Windows 10/11 x64 en macOS op Apple Silicon zijn niet ondertekend, waardoor SmartScreen of Gatekeeper kan waarschuwen. Het Linux x86_64-desktoparchief vereist glibc 2.35 of hoger en een X11- of Wayland-sessie. Installeer de headless CLI apart met `pip install openfocus` op Windows, macOS of Linux.
- Op Windows x64-systemen met een compatibele NVIDIA-GPU kun je de optionele onderdelen TensorRT en PyTorch CUDA voor experimentele StackMFF installeren via het installatieprogramma of de instellingen. Welke engines beschikbaar zijn, hangt af van de hardware, stuurprogramma’s en het geheugen. OpenFocus toont welke engine is gebruikt.""",
        "pl": """- OpenFocus A, B i C to stabilne metody fuzji. Aby skorzystać z pozostałych metod, wybierz Ustawienia → Ustawienia zaawansowane → Włącz funkcje eksperymentalne lub użyj opcji `--experimental` w CLI bez interfejsu graficznego. Eksperymentalna metoda DTCWT może używać OpenCL na zgodnym urządzeniu z działającym sterownikiem.
- Lupa i podglądy obok siebie pokazują oryginalne piksele. Porównanie metod otwiera widok całego obrazu i ponownie wykorzystuje zgodne wyniki z obszaru roboczego wraz z ich pierwotnymi ustawieniami i wyrównaniem. Przy powiększeniu 100% jeden piksel obrazu odpowiada jednemu fizycznemu pikselowi ekranu, także na wyświetlaczach o dużej gęstości pikseli.
- Retusz wyniku pozwala otwierać wyniki z obszaru roboczego lub istniejące pliki obrazów. Automatyczne tło zastępuje tło złożonego obrazu klatką źródłową, a pędzel źródłowy pozwala retuszować wybrane obszary za pomocą obrazów źródłowych.
- Aplikacja desktopowa wymaga zalogowania, a zapisana sesja pozwala otworzyć ją offline. Wersje zainstalowana, przenośna i uruchomiona z kodu źródłowego zajmują jedno miejsce na liście urządzeń konta tego samego użytkownika Windows.
- Witryna wykrywa platformę i oferuje najnowszą stabilną wersję desktopową. Kompilacje dla Windows 10/11 x64 i macOS na Apple Silicon są niepodpisane, więc SmartScreen lub Gatekeeper może wyświetlić ostrzeżenie. Archiwum desktopowe dla Linux x86_64 wymaga glibc 2.35 lub nowszej i sesji X11 albo Wayland. CLI bez interfejsu graficznego można zainstalować osobno poleceniem `pip install openfocus` w systemach Windows, macOS i Linux.
- W systemach Windows x64 ze zgodną kartą NVIDIA instalator lub ustawienia umożliwiają dodanie opcjonalnych komponentów TensorRT i PyTorch CUDA dla eksperymentalnego StackMFF. Dostępność silników zależy od sprzętu, sterowników i pamięci. OpenFocus wskazuje faktycznie użyty silnik.""",
    },
    "1.77.0": {
        "en": """- Auto background replaces a stacked background with a real source frame. Retouch checkpoints preserve exact edits, undo/redo and missing-data maps; repeated background changes keep subject edits and untouched floating-point pixels.
- OpenFocus B and C can use a compatible OpenCL GPU and fall back to CPU when needed. The status shows the GPU model when available and reports actual execution after rendering.
- Linux x86-64 joins the desktop releases. The app requires sign-in and can reopen offline with a saved session. Supported Windows and macOS builds download updates for your selected channel in the background and install when you choose to restart.
- Restore defaults after confirmation; keep loupe zoom and continuous native previews. Retouch moves to the output header, shortcut help is grouped, loading states are accurate, and clearing sources resets frame review.
- A/B/C process the whole image by default. Correct microscope mosaic scale/rotation, bound exposure and alignment scratch, and stream TIFF conversion while retaining supported metadata and bit depth.
- Open large JPEG/RAW stacks with bounded previews and inspect original pixels through zoom and the loupe. CPU fusion admits frame work within the RAM budget; alignment reports estimation and output progress. Actual GPU execution is shown separately from device availability.
- Fix grayscale and floating-point alignment, base correction after resizing and thin-image previews. Source replacement and cancellation preserve frame identity and existing loaded stacks; clearing a workspace releases idle source storage and removes stale recovery state.
- Keep redo after an unchanged brush stroke, discard stale render drafts after stack changes, mark modified projects dirty and restore navigation of aligned history. Saving a checkpoint or recipe protects original images and correction references.
- Batch exports use each stack's own EXIF and physical calibration. CLI folders can follow EXIF focus order; recipes preserve native RAW mode and batch format. Reject conflicting output paths and fractional control indices before changing files or outputs.
- Save dialogs remember the last export folder. Update notes follow the selected language, including offline use. Algorithm resize capabilities and shared development dependencies make extensions and validation more consistent.""",
        "zh": """- 自动背景使用真实源帧替换融合背景。修图检查点精确保留编辑、撤销/重做与缺失数据图；重复替换背景时保留主体笔刷编辑和未改动的浮点像素。
- OpenFocus B/C 可使用兼容的 OpenCL GPU，必要时自动切回 CPU。状态栏会显示可识别的 GPU 型号，并在渲染后报告实际执行设备。
- 新增 Linux x86-64 桌面发行包。桌面版需登录，已有会话可离线进入。支持原地更新的 Windows 和 macOS 版本按所选频道在空闲时预下载，用户选择重启后安装。
- 新增二次确认的恢复默认设置；放大镜持续显示图像并记住倍率。修饰入口移到输出标题行，快捷键帮助分组展示；加载状态准确显示，清空源图时重置检查帧状态。
- A/B/C 默认整图处理。修复显微拼接的倍率与旋转，限制曝光与配准工作内存，逐条带转换 TIFF 并保留支持的元数据和位深。
- 大型 JPEG/RAW 图像栈使用有内存上限的预览，可通过缩放和放大镜检查原始像素。CPU 融合按 RAM 预算并发，对齐显示估计与输出进度；设备可用性和实际 GPU 执行状态分别展示。
- 修复灰度与浮点对齐、缩放后的亮度基准校正及细长图像预览。源文件替换和取消操作保持帧身份与已加载图像栈；清空工作区会释放空闲源数据并移除过期恢复状态。
- 空画笔操作不再丢失重做历史，切换图像栈后清除过期渲染草稿，工程修改正确标记未保存，对齐历史可继续浏览。保存检查点或配方会保护原图与校正参考文件。
- 批量导出使用各图像栈自己的 EXIF 与物理标定。CLI 文件夹可按 EXIF 对焦步数排序，配方保留原生 RAW 模式与批量格式；冲突输出路径和小数控制索引会在修改前被拒绝。
- 保存对话框记住上次导出目录。更新说明按当前语言显示，也可离线查看；统一算法缩放能力和开发依赖，改善扩展与验证的一致性。""",
        "ja": """- 自動背景は実際のソースフレームで合成背景を置き換えます。レタッチのチェックポイントは編集、元に戻す・やり直し、欠損データマップを正確に保持し、背景を繰り返し変更しても被写体の編集と未変更の浮動小数点画素を保ちます。
- OpenFocus B/C は対応する OpenCL GPU を使い、必要に応じて CPU に切り替わります。利用できる GPU 名と、レンダリング後の実際の実行デバイスが表示されます。
- Linux x86-64 デスクトップ版を追加。サインインが必要ですが、保存済みセッションでオフライン起動できます。対応する Windows・macOS 版では、選択したチャンネルの更新をバックグラウンドでダウンロードし、再起動を選ぶとインストールします。
- 確認付きの設定初期化を追加し、ルーペ倍率と連続した原画プレビューを保持します。レタッチを出力見出しへ移し、ショートカットを分類表示します。読み込み状態を正しく表示し、ソース消去時にフレーム確認をリセットします。
- A/B/C は既定で画像全体を処理します。顕微鏡モザイクの倍率・回転を修正し、露出と位置合わせの作業メモリを制限します。TIFF は対応メタデータとビット深度を保ってストリップ単位で変換します。
- 大きな JPEG/RAW スタックをメモリ使用量を制限したプレビューで開き、ズームとルーペで元の画素を確認できます。CPU 融合は RAM 予算に従って並列化され、位置合わせは推定と出力の進捗を表示します。GPU の利用可能性と実際の実行状態を区別します。
- グレースケールと浮動小数点の位置合わせ、縮小後の基準補正、細長い画像のプレビューを修正しました。ソースの置換やキャンセルでも読み込み済みスタックを保ち、ワークスペースを空にすると不要なソース保存領域と古い復旧状態を解放します。
- 画素を変えないブラシ操作でもやり直し履歴を保持します。スタック変更後の古い下書きを破棄し、プロジェクトの未保存表示と位置合わせ履歴の閲覧を修正しました。チェックポイントとレシピの保存は元画像と補正参照を保護します。
- 一括出力は各スタック固有の EXIF と物理校正を使います。CLI は EXIF のフォーカス順を利用でき、レシピはネイティブ RAW モードと一括形式を保持します。出力パスの衝突と小数の制御インデックスを変更前に拒否します。
- 保存先フォルダーを記憶し、オフラインでも選択言語の更新説明を表示します。アルゴリズムのリサイズ能力と開発依存関係を統一し、拡張と検証の一貫性を改善しました。""",
        "es": """- Fondo automático sustituye el fondo apilado por un fotograma real. Los puntos de control conservan exactamente los retoques, deshacer/rehacer y los mapas de datos ausentes; los cambios repetidos de fondo mantienen las ediciones del sujeto y los píxeles flotantes intactos.
- OpenFocus B/C pueden usar una GPU OpenCL compatible y volver a la CPU. Se muestra el modelo de GPU disponible y, al renderizar, el dispositivo utilizado.
- Nueva edición de escritorio Linux x86-64. Se requiere iniciar sesión; una sesión guardada permite abrir la aplicación sin conexión. Las ediciones compatibles de Windows y macOS descargan las actualizaciones del canal elegido en segundo plano y las instalan al elegir reiniciar.
- Se restauran los ajustes tras confirmar y se conservan el aumento de la lupa y la vista original continua. Retoque pasa a la cabecera de salidas, la ayuda agrupa los atajos y los estados de carga son correctos; vaciar las fuentes reinicia la revisión.
- A/B/C procesan la imagen completa por defecto. Se corrigen escala y rotación del mosaico microscópico, se limita la memoria de exposición y alineación y se convierte TIFF por franjas conservando metadatos compatibles y profundidad.
- Las pilas JPEG/RAW grandes usan vistas previas con memoria limitada e inspección de píxeles originales mediante zoom y lupa. La fusión CPU respeta el presupuesto RAM y la alineación muestra el progreso de estimación y salida. Se distingue la GPU disponible de la ejecución real.
- Se corrigen la alineación en gris y flotante, la corrección de base tras redimensionar y las vistas previas estrechas. La sustitución de fuentes y la cancelación conservan la pila cargada; vaciar el espacio libera fuentes inactivas y elimina la recuperación obsoleta.
- Un trazo sin cambios conserva rehacer. Se descartan borradores antiguos al cambiar la pila, se marcan los proyectos modificados y se recupera la navegación del historial alineado. Guardar puntos de control o recetas protege originales y referencias de corrección.
- Cada exportación por lotes usa su propio EXIF y calibración física. CLI puede ordenar por enfoque EXIF y las recetas conservan RAW nativo y formato por lotes. Los conflictos de rutas y los índices fraccionarios se rechazan antes de modificar datos.
- Se recuerda la última carpeta de exportación y las notas siguen el idioma seleccionado, incluso sin conexión. Las capacidades de redimensionado y las dependencias de desarrollo compartidas mejoran la extensión y validación.""",
        "de": """- Der automatische Hintergrund ersetzt den gestapelten Hintergrund durch ein echtes Quellbild. Retusche-Prüfpunkte bewahren Änderungen, Rückgängig/Wiederholen und Fehlstellenkarten exakt; erneute Hintergrundwechsel erhalten Motivretuschen und unveränderte Gleitkommapixel.
- OpenFocus B/C können eine kompatible OpenCL-GPU nutzen und bei Bedarf auf die CPU zurückfallen. Die Anzeige nennt das verfügbare GPU-Modell und nach dem Rendern das tatsächlich genutzte Gerät.
- Neue Linux-x86-64-Desktop-Version. Eine Anmeldung ist erforderlich; eine gespeicherte Sitzung funktioniert offline. Unterstützte Windows- und macOS-Versionen laden Updates des gewählten Kanals im Hintergrund und installieren sie beim gewählten Neustart.
- Einstellungen werden nach Bestätigung zurückgesetzt; Lupenvergrößerung und kontinuierliche Originalvorschau bleiben erhalten. Retusche steht im Ausgabekopf, Tastenkürzel sind gruppiert und Ladezustände stimmen. Quellenleeren setzt die Bildprüfung zurück.
- A/B/C verarbeiten standardmäßig das ganze Bild. Maßstab und Drehung von Mikroskopmosaiken wurden korrigiert; Belichtung und Ausrichtung nutzen begrenzten Arbeitsspeicher. TIFF wird streifenweise mit unterstützten Metadaten und Bittiefe konvertiert.
- Große JPEG/RAW-Stapel öffnen mit begrenztem Vorschau-Speicher; Zoom und Lupe zeigen Originalpixel. CPU-Fusion hält das RAM-Budget ein, und die Ausrichtung zeigt Schätzung und Ausgabe an. Verfügbare GPU und tatsächliche Ausführung werden getrennt dargestellt.
- Graustufen- und Gleitkomma-Ausrichtung, Basiskorrektur nach Skalierung und schmale Vorschauen wurden korrigiert. Quellwechsel und Abbruch erhalten geladene Stapel; Leeren gibt unbenutzte Quelldaten frei und entfernt veraltete Wiederherstellung.
- Unveränderte Pinselstriche behalten den Wiederholen-Verlauf. Veraltete Entwürfe nach Stapelwechseln, Projekt-Änderungsmarkierungen und die Navigation ausgerichteter Ergebnisse wurden korrigiert. Prüfpunkte und Rezepte schützen Originale und Korrekturreferenzen.
- Jeder Stapel exportiert mit eigenen EXIF-Daten und physikalischer Kalibrierung. CLI kann nach EXIF-Fokus sortieren; Rezepte behalten nativen RAW-Modus und Stapelformat. Kollidierende Pfade und gebrochene Steuerindizes werden vor Änderungen abgewiesen.
- Der letzte Exportordner wird gemerkt; Aktualisierungshinweise folgen der gewählten Sprache auch offline. Einheitliche Skalierungsfähigkeiten und Entwicklungsabhängigkeiten erleichtern Erweiterung und Prüfung.""",
        "fr": """- L’arrière-plan automatique remplace le fond empilé par une vraie image source. Les points de contrôle conservent exactement les retouches, annulations/rétablissements et cartes de données manquantes ; les changements répétés préservent les retouches du sujet et les pixels flottants intacts.
- OpenFocus B/C peuvent utiliser un GPU OpenCL compatible et basculer sur le CPU. L’état affiche le modèle disponible puis le matériel réellement utilisé pour le rendu.
- Nouvelle édition de bureau Linux x86-64. La connexion est requise et une session enregistrée permet de démarrer hors ligne. Les versions Windows et macOS compatibles téléchargent les mises à jour du canal choisi en arrière-plan et les installent au redémarrage choisi.
- Le rétablissement des réglages demande confirmation ; le grossissement de la loupe et l’aperçu original continu sont conservés. Retouche passe dans l’en-tête des sorties, les raccourcis sont regroupés et les états de chargement sont exacts. Vider les sources réinitialise leur vérification.
- A/B/C traitent par défaut l’image entière. Correction de l’échelle et de la rotation des mosaïques microscopiques, mémoire de travail bornée pour exposition et recalage, conversion TIFF par bandes avec métadonnées prises en charge et profondeur conservées.
- Les grandes piles JPEG/RAW utilisent des aperçus à mémoire limitée et une inspection des pixels d’origine par zoom et loupe. La fusion CPU respecte le budget RAM et le recalage indique la progression de l’estimation et de la sortie. La disponibilité GPU est distinguée de l’exécution réelle.
- Correction du recalage en gris et flottant, de la correction de base après redimensionnement et des aperçus étroits. Le remplacement des sources et l’annulation préservent la pile chargée ; vider l’espace libère les sources inactives et efface la récupération obsolète.
- Un trait inchangé conserve le rétablissement. Les brouillons périmés sont supprimés après changement de pile, les projets modifiés sont signalés et l’historique recalé reste navigable. Points de contrôle et recettes protègent les originaux et références de correction.
- Chaque export par lot utilise ses propres EXIF et calibration physique. CLI peut suivre l’ordre de mise au point EXIF ; les recettes conservent RAW natif et format par lot. Les chemins incompatibles et indices fractionnaires sont refusés avant modification.
- Le dernier dossier d’export est mémorisé ; les notes suivent la langue choisie, même hors ligne. Les capacités de redimensionnement et dépendances de développement communes facilitent l’extension et la validation.""",
        "ru": """- Автоматический фон заменяет составной фон реальным исходным кадром. Контрольные точки точно сохраняют ретушь, отмену/повтор и карты недостающих данных; повторная смена фона сохраняет правки объекта и неизменённые пиксели с плавающей точкой.
- OpenFocus B/C могут использовать совместимый GPU OpenCL и при необходимости переключаться на CPU. В строке состояния видна модель GPU, а после рендеринга отображается фактически использованное устройство.
- Добавлена настольная версия для Linux x86-64. Для входа нужна учётная запись; сохранённый сеанс доступен без сети. Поддерживаемые версии Windows и macOS загружают обновления выбранного канала в фоне и устанавливают их по команде перезапуска.
- Сброс настроек требует подтверждения; масштаб лупы и непрерывный просмотр оригинала сохраняются. Ретушь перенесена в заголовок выходных данных, сочетания клавиш сгруппированы, состояния загрузки точны. Очистка источников сбрасывает проверку кадров.
- A/B/C по умолчанию обрабатывают целое изображение. Исправлены масштаб и поворот микроскопических мозаик, ограничена рабочая память экспозиции и выравнивания. TIFF преобразуется полосами с сохранением поддерживаемых метаданных и разрядности.
- Большие JPEG/RAW-стеки открываются с ограниченным расходом памяти предпросмотра; масштаб и лупа показывают исходные пиксели. Слияние CPU соблюдает бюджет RAM, выравнивание показывает оценку и вывод. Доступность GPU отделена от фактического выполнения.
- Исправлены выравнивание серых и вещественных изображений, коррекция базового кадра после изменения размера и узкие предпросмотры. Замена источников и отмена сохраняют загруженный стек; очистка освобождает неактивные данные и удаляет устаревшее восстановление.
- Мазок без изменений сохраняет повтор. Удаляются устаревшие черновики после смены стека, правильно отмечаются изменённые проекты и восстанавливается просмотр выровненной истории. Контрольные точки и рецепты защищают оригиналы и калибровочные файлы.
- Пакетный экспорт использует EXIF и физическую калибровку каждого стека. CLI поддерживает порядок фокусировки EXIF, рецепты сохраняют нативный RAW и пакетный формат. Конфликтующие пути и дробные индексы отклоняются до изменения данных.
- Запоминается последняя папка экспорта; описания обновлений следуют выбранному языку и доступны офлайн. Общие возможности масштабирования и зависимости разработки упрощают расширение и проверку.""",
        "ko": """- 자동 배경은 합성 배경을 실제 원본 프레임으로 바꿉니다. 체크포인트는 편집, 실행 취소/다시 실행, 누락 데이터 맵을 정확히 보존하며, 배경을 반복 변경해도 피사체 편집과 변경하지 않은 실수 픽셀을 유지합니다.
- OpenFocus B/C는 호환 OpenCL GPU를 사용하고 필요하면 CPU로 전환합니다. 사용 가능한 GPU 모델과 렌더링에 실제로 쓰인 장치를 표시합니다.
- Linux x86-64 데스크톱 배포판을 추가했습니다. 로그인해야 하며 저장된 세션으로는 오프라인에서 실행할 수 있습니다. 지원되는 Windows 및 macOS 빌드는 선택한 채널의 업데이트를 백그라운드에서 내려받고 재시작을 선택하면 설치합니다.
- 확인 후 기본 설정을 복원하며 돋보기 배율과 연속 원본 미리보기를 유지합니다. 리터치를 출력 머리글로 옮기고 단축키 도움말을 그룹화했습니다. 로드 상태를 정확히 표시하고 원본을 비우면 프레임 검토를 초기화합니다.
- A/B/C는 기본적으로 전체 이미지를 처리합니다. 현미경 모자이크의 배율과 회전을 수정하고 노출·정합 작업 메모리를 제한했습니다. TIFF는 지원 메타데이터와 비트 깊이를 유지하며 스트립 단위로 변환합니다.
- 큰 JPEG/RAW 스택은 메모리를 제한한 미리보기로 열고 확대와 돋보기로 원본 픽셀을 확인합니다. CPU 합성은 RAM 예산을 따르고 정합은 추정 및 출력 진행 상황을 표시합니다. GPU 가용성과 실제 실행 상태를 구분합니다.
- 회색조·실수 정합, 크기 변경 후 기준 보정, 가느다란 이미지 미리보기를 수정했습니다. 원본 교체와 취소는 로드된 스택을 보존하며, 작업 공간을 비우면 유휴 원본과 오래된 복구 상태를 제거합니다.
- 픽셀이 바뀌지 않은 브러시 작업은 다시 실행 기록을 보존합니다. 스택 교체 후 오래된 초안을 버리고 프로젝트 수정 상태와 정합 기록 탐색을 복원했습니다. 체크포인트와 레시피 저장은 원본과 보정 참조를 보호합니다.
- 일괄 내보내기는 각 스택의 EXIF와 물리 보정을 사용합니다. CLI는 EXIF 초점 순서를 지원하고 레시피는 네이티브 RAW와 일괄 형식을 보존합니다. 충돌 경로와 소수 제어 인덱스는 변경 전에 거부합니다.
- 마지막 내보내기 폴더를 기억하고 오프라인에서도 선택 언어로 업데이트 내용을 표시합니다. 공통 크기 변경 기능과 개발 의존성으로 확장 및 검증의 일관성을 높였습니다.""",
        "pt": """- Fundo automático substitui o fundo empilhado por um quadro real. Os pontos de controle preservam exatamente retoques, desfazer/refazer e mapas de dados ausentes; mudanças repetidas mantêm as edições do assunto e os pixels flutuantes intactos.
- OpenFocus B/C podem usar uma GPU OpenCL compatível e recorrer à CPU quando necessário. O estado indica o modelo disponível e, depois da renderização, o dispositivo usado de fato.
- Nova edição desktop Linux x86-64. É preciso entrar na conta, e uma sessão salva funciona offline. As versões compatíveis de Windows e macOS baixam atualizações do canal escolhido em segundo plano e as instalam quando você escolhe reiniciar.
- A restauração dos ajustes exige confirmação; o aumento da lupa e a prévia original contínua são mantidos. Retoque passa ao cabeçalho das saídas, os atalhos são agrupados e os estados de carregamento são corretos. Limpar fontes reinicia a revisão de quadros.
- A/B/C processam a imagem inteira por padrão. Corrigidas escala e rotação dos mosaicos microscópicos, com memória limitada para exposição e alinhamento. TIFF é convertido por faixas, preservando metadados compatíveis e profundidade de bits.
- Pilhas JPEG/RAW grandes usam prévias com memória limitada e inspeção dos pixels originais por zoom e lupa. A fusão CPU respeita o orçamento RAM e o alinhamento mostra estimativa e saída. A GPU disponível é distinguida da execução real.
- Corrigidos alinhamento em cinza e flutuante, correção de base após redimensionar e prévias estreitas. Troca de fontes e cancelamento preservam a pilha carregada; limpar libera fontes inativas e remove recuperação obsoleta.
- Um traço sem mudanças preserva refazer. Rascunhos antigos são descartados ao trocar a pilha, projetos alterados são marcados e o histórico alinhado pode ser percorrido. Pontos de controle e receitas protegem originais e referências de correção.
- Cada exportação em lote usa seu próprio EXIF e calibração física. CLI pode seguir a ordem de foco EXIF; receitas preservam RAW nativo e formato em lote. Caminhos conflitantes e índices fracionários são rejeitados antes de alterar dados.
- A última pasta de exportação é lembrada e as notas seguem o idioma selecionado, inclusive offline. Capacidades de redimensionamento e dependências de desenvolvimento comuns melhoram extensão e validação.""",
        "it": """- Lo sfondo automatico sostituisce lo sfondo impilato con un fotogramma reale. I checkpoint conservano esattamente ritocchi, annulla/ripeti e mappe dei dati mancanti; cambi ripetuti mantengono le modifiche al soggetto e i pixel in virgola mobile intatti.
- OpenFocus B/C possono usare una GPU OpenCL compatibile e passare alla CPU quando serve. Lo stato mostra il modello disponibile e, dopo il rendering, il dispositivo effettivamente usato.
- Nuova edizione desktop per Linux x86-64. È richiesto l’accesso e una sessione salvata funziona offline. Le versioni compatibili di Windows e macOS scaricano gli aggiornamenti del canale scelto in background e li installano quando si sceglie di riavviare.
- Il ripristino delle impostazioni richiede conferma; ingrandimento della lente e anteprima originale continua vengono mantenuti. Ritocco passa all’intestazione delle uscite, i tasti sono raggruppati e gli stati di caricamento sono corretti. Svuotare le sorgenti azzera la revisione dei fotogrammi.
- A/B/C elaborano l’immagine intera per impostazione predefinita. Corretti scala e rotazione dei mosaici microscopici, con memoria limitata per esposizione e allineamento. TIFF viene convertito a strisce conservando metadati supportati e profondità.
- Gli stack JPEG/RAW grandi usano anteprime con memoria limitata e ispezione dei pixel originali tramite zoom e lente. La fusione CPU rispetta il budget RAM e l’allineamento mostra stima e uscita. La GPU disponibile è distinta dall’esecuzione effettiva.
- Corretti allineamento in grigio e mobile, correzione di base dopo il ridimensionamento e anteprime sottili. Sostituzione delle sorgenti e annullamento preservano lo stack caricato; svuotare libera sorgenti inattive e rimuove recuperi obsoleti.
- Una pennellata invariata conserva Ripeti. Le bozze obsolete vengono eliminate al cambio di stack, i progetti modificati sono segnalati e la cronologia allineata torna navigabile. Checkpoint e ricette proteggono originali e riferimenti di correzione.
- Ogni esportazione in serie usa EXIF e calibrazione fisica del proprio stack. CLI può seguire l’ordine di fuoco EXIF; le ricette conservano RAW nativo e formato in serie. Percorsi incompatibili e indici frazionari sono rifiutati prima delle modifiche.
- La cartella di esportazione viene ricordata e le note seguono la lingua scelta anche offline. Capacità di ridimensionamento e dipendenze di sviluppo comuni migliorano estensione e verifica.""",
        "nl": """- Automatische achtergrond vervangt de gestapelde achtergrond door een echt bronbeeld. Controlepunten bewaren retouches, ongedaan maken/opnieuw en ontbrekende-data-kaarten exact; herhaalde achtergrondwissels behouden onderwerpbewerkingen en ongewijzigde zwevendekommapixels.
- OpenFocus B/C kunnen een geschikte OpenCL-GPU gebruiken en terugvallen op de CPU. De status toont het beschikbare GPU-model en na het renderen het gebruikte apparaat.
- Nieuwe desktopversie voor Linux x86-64. Aanmelden is vereist. Een opgeslagen sessie werkt offline. Ondersteunde Windows- en macOS-versies halen updates van het gekozen kanaal op de achtergrond op en installeren ze bij de gekozen herstart.
- Standaardinstellingen herstellen vraagt bevestiging; loepvergroting en doorlopende originele voorbeelden blijven behouden. Retouche staat bij de uitvoerkop, sneltoetsen zijn gegroepeerd en laadstatussen kloppen. Bronnen wissen herstelt de beeldcontrole.
- A/B/C verwerken standaard het hele beeld. Schaal en rotatie van microscoopmozaïeken zijn hersteld; belichting en uitlijning gebruiken begrensd werkgeheugen. TIFF wordt per strook omgezet met behoud van ondersteunde metadata en bitdiepte.
- Grote JPEG/RAW-stapels openen met begrensde voorbeelden; zoom en loep tonen originele pixels. CPU-fusie blijft binnen het RAM-budget en uitlijning toont schatting en uitvoer. Beschikbare GPU en werkelijke uitvoering worden apart weergegeven.
- Grijs- en zwevendekomma-uitlijning, basiscorrectie na schalen en smalle voorbeelden zijn hersteld. Bronvervanging en annuleren behouden de geladen stapel; leegmaken geeft inactieve bronnen vrij en verwijdert verouderd herstel.
- Een ongewijzigde penseelstreek behoudt Opnieuw. Oude concepten vervallen na stapelwissels, gewijzigde projecten worden gemarkeerd en uitgelijnde historie blijft doorzoekbaar. Controlepunten en recepten beschermen originelen en correctiereferenties.
- Elke batchuitvoer gebruikt eigen EXIF en fysieke kalibratie. CLI kan EXIF-focusvolgorde volgen; recepten behouden native RAW en batchformaat. Botsende paden en fractionele besturingsindices worden vóór wijzigingen geweigerd.
- De laatste exportmap wordt onthouden; notities volgen de gekozen taal, ook offline. Gedeelde schaalmogelijkheden en ontwikkelafhankelijkheden verbeteren uitbreidingen en validatie.""",
        "pl": """- Automatyczne tło zastępuje tło stosu rzeczywistą klatką źródłową. Punkty kontrolne dokładnie zachowują retusz, cofanie/ponawianie i mapy brakujących danych; kolejne zmiany tła zachowują edycje obiektu i niezmienione piksele zmiennoprzecinkowe.
- OpenFocus B/C mogą korzystać ze zgodnej karty OpenCL i w razie potrzeby przejść na CPU. Stan pokazuje dostępny model GPU, a po renderowaniu faktycznie użyte urządzenie.
- Nowa wersja desktopowa dla Linux x86-64. Wymagane jest logowanie, a zapisana sesja działa offline. Obsługiwane wersje Windows i macOS pobierają aktualizacje wybranego kanału w tle i instalują je po wybraniu ponownego uruchomienia.
- Przywracanie ustawień wymaga potwierdzenia; powiększenie lupy i ciągły podgląd oryginału są zachowywane. Retusz przeniesiono do nagłówka wyników, skróty pogrupowano, a stany ładowania są poprawne. Usunięcie źródeł resetuje przegląd klatek.
- A/B/C domyślnie przetwarzają cały obraz. Poprawiono skalę i obrót mozaik mikroskopowych oraz ograniczono pamięć roboczą ekspozycji i wyrównania. TIFF jest konwertowany pasami z zachowaniem obsługiwanych metadanych i głębi bitowej.
- Duże stosy JPEG/RAW używają podglądów z ograniczonym zużyciem pamięci; zoom i lupa pokazują oryginalne piksele. Fuzja CPU przestrzega budżetu RAM, a wyrównanie pokazuje szacowanie i zapis. Dostępność GPU jest oddzielona od rzeczywistego wykonania.
- Poprawiono wyrównanie obrazów szarych i zmiennoprzecinkowych, korekcję bazową po skalowaniu oraz wąskie podglądy. Wymiana źródeł i anulowanie zachowują załadowany stos; wyczyszczenie zwalnia nieaktywne źródła i usuwa stare dane odzyskiwania.
- Pociągnięcie bez zmian zachowuje ponawianie. Stare szkice są usuwane po zmianie stosu, zmodyfikowane projekty są oznaczane, a historia wyrównania pozostaje dostępna. Punkty kontrolne i przepisy chronią oryginały oraz odniesienia korekcji.
- Eksport wsadowy używa EXIF i kalibracji fizycznej właściwych dla danego stosu. CLI obsługuje kolejność ostrości EXIF; przepisy zachowują natywny RAW i format wsadowy. Konflikty ścieżek i ułamkowe indeksy są odrzucane przed zmianą danych.
- Zapamiętywany jest ostatni folder eksportu; opisy aktualizacji używają wybranego języka także offline. Wspólne możliwości skalowania i zależności deweloperskie usprawniają rozszerzenia i weryfikację.""",
    },
    "1.76.0": {
        "en": """- Choose a temporary data directory for imported frames and processing scratch. Large stacks now open with bounded previews; original pixels load on workers only when needed. Rendering, alignment and exports use disk-backed storage and check available memory and temporary disk space.
- Tools → Batch Image Converter supports Bayer/X-Trans CFA DNG, camera-linear LinearRaw, unchanged DNG copies and numbered TIFF pages, with parallel jobs, cancellation and collision-safe output names.
- Try the experimental microscope mosaic workspace: automatic feature alignment, manual coordinates, overlap preview and applied grid placement. Export 8/16-bit TIFF or PNG; large TIFF mosaics are composed and written in tiles.
- Open/save dialogs share an editable address bar. Drop local files or folders into converter and mosaic queues. Delete/Backspace affects the active queue, and import counts and errors remain visible.
- StackMFF V1/V2/V3 now use ONNX Runtime with three bundled ONNX models. V1 and V2 were retrained; their separate license terms are documented. Available providers and memory budgets determine acceleration and tile sizes; CPU fallback remains available. V2 spatial tiling approximates whole-image inference.
- Magnifiers stay centred at image edges and across zoom, pan and high-DPI displays. Hold the left mouse button and use Ctrl+wheel to resize them; the wheel alone changes magnification. Original pixels load asynchronously and stale requests are ignored.
- Improve RAW/DNG color profiles, orientation and metadata handling, grayscale/16-bit alignment, fractional mosaic edges, streamed GIF/TIFF exports and non-ASCII directory paths. Preserve original pixels for rendering and export even when a safe preview is unavailable.
- Settings → Advanced Settings includes default-on pseudonymous usage statistics, with an opt-out. Reports contain only a random installation ID, app version and OS; reporting stops at shutdown. Feedback archives contain bounded recent logs and a diagnostic index. Add PayPal support QR codes to the English and Chinese READMEs.""",
        "zh": """- 可为导入帧和处理临时数据选择存储目录。大图堆栈以有内存上限的预览打开，工作线程仅在需要时读取原始像素。渲染、对齐和导出可使用磁盘存储，并检查可用内存和临时磁盘空间。
- “工具 → 批量图像转换器”支持 Bayer/X-Trans CFA DNG、相机线性 LinearRaw、原样复制 DNG 和编号 TIFF 页面，提供并行任务、取消操作和避免重名覆盖的输出文件名。
- 新增实验性显微镜拼接工作区：支持基于特征的自动对齐、手动坐标、重叠预览和应用网格布局。可导出 8/16 位 TIFF 或 PNG；大型 TIFF 拼接结果采用分块合成和写入。
- 打开和保存对话框共用可编辑地址栏。可将本地文件或文件夹拖入转换器和拼接队列。Delete/Backspace 仅作用于当前队列，导入数量和错误信息清晰可见。
- StackMFF V1/V2/V3 改用 ONNX Runtime，随附三个 ONNX 模型。V1 和 V2 已重新训练，单独的许可条款已有说明。加速和分块大小取决于可用执行提供程序及内存预算，并保留 CPU 回退。V2 空间分块是整图推理的近似。
- 放大镜在图像边缘、缩放、平移和高 DPI 显示器上保持以鼠标为中心。按住鼠标左键并使用 Ctrl+滚轮可调整放大镜尺寸，单独滚动则改变倍率。原始像素异步读取，过期请求会被忽略。
- 改进 RAW/DNG 色彩配置、方向和元数据处理、灰度/16 位对齐、小数坐标拼接边缘、流式 GIF/TIFF 导出及非 ASCII 目录路径。即使无法安全生成预览，渲染和导出仍使用原始像素。
- “设置 → 高级设置”新增默认启用、可关闭的化名使用统计。报告仅包含随机安装 ID、应用版本和操作系统，退出时停止上报。反馈压缩包仅保留有大小限制的近期日志和诊断索引。英文和中文 README 新增 PayPal 支持二维码。""",
        "ja": """- 読み込んだフレームと処理用の一時データの保存先を選べます。大きなスタックはメモリ使用量を制限したプレビューで開き、元の画素は必要なときだけワーカーで読み込みます。レンダリング、位置合わせ、書き出しではディスク上の保存領域を使い、空きメモリと一時ディスク容量を確認します。
- 「ツール → 画像の一括変換」は Bayer/X-Trans CFA DNG、カメラリニアの LinearRaw、DNG の無変更コピー、番号付き TIFF ページに対応。並列処理、キャンセル、名前の衝突を避ける出力も利用できます。
- 実験的な顕微鏡モザイク作業画面を追加しました。特徴点による自動位置合わせ、座標の手動入力、重なりのプレビュー、グリッド配置の適用に対応します。8/16 ビット TIFF または PNG に書き出せ、大きな TIFF はタイル単位で合成・保存します。
- 開く・保存ダイアログに編集可能なアドレスバーを共通化しました。ローカルのファイルやフォルダーを変換・モザイクのキューへドロップできます。Delete/Backspace は選択中のキューだけに作用し、読み込み件数とエラーを表示します。
- StackMFF V1/V2/V3 は同梱の 3 つの ONNX モデルを ONNX Runtime で実行します。V1 と V2 は再学習済みで、個別のライセンス条件を記載しています。実行プロバイダーとメモリ予算に応じて高速化とタイルサイズを決め、CPU への切り替えも維持します。V2 の空間分割は画像全体の推論の近似です。
- 拡大鏡は画像の端、ズーム、移動、高 DPI 表示でもマウスを中心に保ちます。左ボタンを押しながら Ctrl+ホイールで大きさを変更し、ホイールだけで倍率を変更できます。元の画素は非同期で読み込み、古い要求は無視します。
- RAW/DNG の色プロファイル・向き・メタデータ、グレースケール/16 ビットの位置合わせ、モザイク端の小数座標、GIF/TIFF の逐次書き出し、非 ASCII のフォルダーパスを改善。安全なプレビューを作れなくても、処理と書き出しには元の画素を使います。
- 「設定 → 詳細設定」に、既定で有効な仮名の利用統計を追加しました。無効化できます。送信内容はランダムなインストール ID、アプリ版、OS のみで、終了時に停止します。フィードバックには容量を制限した最近のログと診断索引を含めます。英語・中国語 README に PayPal 支援 QR コードを追加しました。""",
        "es": """- Elige un directorio temporal para los fotogramas importados y los datos de procesamiento. Las pilas grandes se abren con vistas previas de memoria limitada; los píxeles originales se cargan en segundo plano cuando hacen falta. El renderizado, la alineación y la exportación usan almacenamiento en disco y comprueban la memoria y el espacio temporal disponibles.
- Herramientas → Conversor de imágenes por lotes admite DNG CFA Bayer/X-Trans, LinearRaw lineal de cámara, copias DNG sin cambios y páginas TIFF numeradas, con tareas paralelas, cancelación y nombres de salida sin colisiones.
- Prueba el espacio experimental de mosaicos de microscopio: alineación automática por características, coordenadas manuales, vista de solapamiento y aplicación de cuadrículas. Exporta TIFF o PNG de 8/16 bits; los mosaicos TIFF grandes se componen y escriben por teselas.
- Los diálogos de apertura y guardado comparten una barra de direcciones editable. Arrastra archivos o carpetas locales a las colas del conversor y de mosaicos. Supr/Retroceso solo actúa sobre la cola activa; se muestran los recuentos y errores de importación.
- StackMFF V1/V2/V3 usa ONNX Runtime con tres modelos ONNX incluidos. V1 y V2 se han reentrenado y sus licencias específicas están documentadas. Los proveedores disponibles y el presupuesto de memoria determinan la aceleración y las teselas, con alternativa por CPU. El teselado espacial de V2 aproxima la inferencia de imagen completa.
- Las lupas se mantienen centradas en el ratón junto a los bordes, al ampliar, desplazar y usar pantallas de alta densidad. Mantén el botón izquierdo y usa Ctrl+rueda para cambiar su tamaño; la rueda sola cambia el aumento. Los píxeles originales se cargan de forma asíncrona y se descartan solicitudes obsoletas.
- Mejoran los perfiles de color, orientación y metadatos RAW/DNG, la alineación en gris/16 bits, los bordes fraccionarios del mosaico, la exportación secuencial GIF/TIFF y las rutas con caracteres no ASCII. El renderizado y la exportación conservan los originales aunque no haya una vista previa segura.
- Ajustes → Ajustes avanzados incluye estadísticas de uso seudónimas, activadas inicialmente y desactivables. Solo se envían un ID de instalación aleatorio, la versión y el SO; los envíos paran al cerrar. Los archivos de comentarios incluyen registros recientes acotados y un índice de diagnóstico. Los README inglés y chino incorporan códigos QR de apoyo por PayPal.""",
        "de": """- Wählen Sie einen temporären Ordner für importierte Bilder und Verarbeitungsdaten. Große Stapel öffnen sich mit speicherbegrenzten Vorschauen; Originalpixel werden bei Bedarf in Hintergrundprozessen geladen. Rendern, Ausrichten und Exportieren nutzen Plattenspeicher und prüfen verfügbaren RAM sowie temporären Speicherplatz.
- Werkzeuge → Stapel-Bildkonverter unterstützt Bayer-/X-Trans-CFA-DNG, kamera-lineares LinearRaw, unveränderte DNG-Kopien und nummerierte TIFF-Seiten, mit parallelen Aufträgen, Abbruch und kollisionsfreien Ausgabenamen.
- Der experimentelle Mikroskop-Mosaikbereich bietet automatische merkmalsbasierte Ausrichtung, manuelle Koordinaten, Überlappungsvorschau und anwendbare Rasteranordnung. Exportieren Sie 8-/16-Bit-TIFF oder PNG; große TIFF-Mosaike werden kachelweise zusammengesetzt und geschrieben.
- Öffnen- und Speichern-Dialoge haben eine gemeinsame bearbeitbare Adressleiste. Lokale Dateien und Ordner lassen sich in Konverter- und Mosaiklisten ziehen. Entf/Rücktaste wirkt nur auf die aktive Liste; Importzahlen und Fehler bleiben sichtbar.
- StackMFF V1/V2/V3 nutzt ONNX Runtime mit drei mitgelieferten ONNX-Modellen. V1 und V2 wurden neu trainiert; ihre gesonderten Lizenzbedingungen sind dokumentiert. Verfügbare Ausführungsanbieter und Speicherbudgets bestimmen Beschleunigung und Kachelgröße; CPU-Fallback bleibt möglich. Die räumliche Kachelung von V2 nähert die Ganzbild-Inferenz an.
- Lupen bleiben an Bildrändern sowie bei Zoom, Verschieben und hoher Pixeldichte am Mauszeiger zentriert. Mit gedrückter linker Maustaste und Strg+Mausrad ändern Sie die Lupengröße; das Rad allein ändert die Vergrößerung. Originalpixel laden asynchron; veraltete Anfragen werden verworfen.
- Verbessert wurden RAW-/DNG-Farbprofile, Orientierung und Metadaten, Graustufen-/16-Bit-Ausrichtung, gebrochene Mosaikkanten, fortlaufender GIF-/TIFF-Export und nicht-ASCII-Ordnerpfade. Auch ohne sichere Vorschau verwenden Rendern und Export die Originalpixel.
- Einstellungen → Erweiterte Einstellungen enthält standardmäßig aktivierte, abschaltbare pseudonyme Nutzungsstatistik. Berichte enthalten nur zufällige Installations-ID, App-Version und Betriebssystem; beim Beenden stoppt die Übermittlung. Feedbackarchive enthalten begrenzte aktuelle Protokolle und einen Diagnoseindex. Englische und chinesische READMEs erhalten PayPal-Unterstützungs-QR-Codes.""",
        "fr": """- Choisissez un répertoire temporaire pour les images importées et les données de travail. Les grandes piles s’ouvrent avec des aperçus à mémoire limitée ; les pixels originaux ne sont chargés en arrière-plan qu’au besoin. Le rendu, l’alignement et l’export utilisent le disque et vérifient la mémoire et l’espace temporaire disponibles.
- Outils → Convertisseur d’images par lots prend en charge les DNG CFA Bayer/X-Trans, LinearRaw linéaire de caméra, les copies DNG inchangées et les pages TIFF numérotées, avec tâches parallèles, annulation et noms de sortie sans collision.
- Essayez l’espace expérimental de mosaïque de microscope : alignement automatique par caractéristiques, coordonnées manuelles, aperçu du chevauchement et application d’une grille. Exportez en TIFF ou PNG 8/16 bits ; les grandes mosaïques TIFF sont assemblées et écrites par tuiles.
- Les fenêtres d’ouverture et d’enregistrement partagent une barre d’adresse modifiable. Déposez des fichiers ou dossiers locaux dans les files du convertisseur et de la mosaïque. Suppr/Retour arrière agit uniquement sur la file active ; les nombres d’images importées et les erreurs restent visibles.
- StackMFF V1/V2/V3 utilise ONNX Runtime avec trois modèles ONNX fournis. V1 et V2 ont été réentraînés ; leurs conditions de licence distinctes sont documentées. Les fournisseurs disponibles et les budgets mémoire déterminent l’accélération et les tuiles, avec repli sur le CPU. Le découpage spatial de V2 est une approximation de l’inférence sur l’image entière.
- Les loupes restent centrées sur la souris aux bords de l’image, pendant le zoom, le déplacement et sur les écrans haute densité. Maintenez le bouton gauche et utilisez Ctrl+molette pour les redimensionner ; la molette seule change le grossissement. Les pixels originaux se chargent de façon asynchrone et les demandes périmées sont ignorées.
- Amélioration des profils couleur, de l’orientation et des métadonnées RAW/DNG, de l’alignement gris/16 bits, des bords fractionnaires de mosaïque, de l’export progressif GIF/TIFF et des chemins non ASCII. Le rendu et l’export gardent les pixels originaux même sans aperçu sûr.
- Paramètres → Paramètres avancés propose des statistiques pseudonymes activées par défaut, avec possibilité de refus. Seuls un identifiant d’installation aléatoire, la version et le système sont transmis ; l’envoi s’arrête à la fermeture. Les archives de retour contiennent des journaux récents de taille limitée et un index de diagnostic. Les README anglais et chinois ajoutent des QR codes de soutien PayPal.""",
        "ru": """- Выбирайте временную папку для импортированных кадров и рабочих данных. Большие стеки открываются с ограниченными по памяти превью; исходные пиксели загружаются фоновыми потоками только по мере необходимости. Рендеринг, выравнивание и экспорт используют дисковое хранилище и проверяют доступную память и временное место на диске.
- «Инструменты → Пакетный конвертер изображений» поддерживает Bayer/X-Trans CFA DNG, камерно-линейный LinearRaw, неизменённые копии DNG и нумерованные страницы TIFF, параллельные задания, отмену и имена файлов без конфликтов.
- Добавлена экспериментальная рабочая область микроскопических мозаик: автоматическое выравнивание по признакам, ручные координаты, просмотр перекрытий и применение сетки. Экспортируйте TIFF или PNG 8/16 бит; большие мозаики TIFF собираются и записываются плитками.
- Диалоги открытия и сохранения получили общую редактируемую адресную строку. Перетаскивайте локальные файлы и папки в очереди конвертера и мозаики. Delete/Backspace действует только на активную очередь; видны количество импортов и ошибки.
- StackMFF V1/V2/V3 работает через ONNX Runtime с тремя включёнными ONNX-моделями. V1 и V2 переобучены, отдельные условия их лицензий описаны в документации. Ускорение и размер плиток зависят от доступных провайдеров и бюджета памяти; сохраняется переход на CPU. Пространственное разбиение V2 приближает вывод для целого изображения.
- Лупы остаются под курсором у краёв изображения, при масштабировании, перемещении и на экранах высокого разрешения. Удерживая левую кнопку, нажмите Ctrl и вращайте колесо для изменения размера; одно колесо меняет увеличение. Исходные пиксели загружаются асинхронно, устаревшие запросы отбрасываются.
- Улучшены цветовые профили, ориентация и метаданные RAW/DNG, выравнивание серых/16-битных кадров, дробные границы мозаик, потоковый экспорт GIF/TIFF и пути с не-ASCII символами. Рендеринг и экспорт используют исходные пиксели даже без безопасного превью.
- В «Настройки → Дополнительные настройки» добавлена включённая по умолчанию псевдонимная статистика с возможностью отказа. Передаются только случайный ID установки, версия и ОС; при выходе отправка прекращается. Архивы обратной связи содержат недавние журналы ограниченного размера и диагностический индекс. В английском и китайском README добавлены QR-коды поддержки через PayPal.""",
        "ko": """- 가져온 프레임과 처리용 임시 데이터의 저장 폴더를 선택할 수 있습니다. 큰 스택은 메모리 사용량을 제한한 미리보기로 열리며, 원본 픽셀은 필요할 때 작업 스레드에서 불러옵니다. 렌더링, 정렬, 내보내기는 디스크 저장소를 사용하고 가용 메모리와 임시 디스크 공간을 확인합니다.
- 도구 → 일괄 이미지 변환기는 Bayer/X-Trans CFA DNG, 카메라 선형 LinearRaw, 변경 없는 DNG 복사, 번호가 붙은 TIFF 페이지를 지원합니다. 병렬 작업, 취소, 이름 충돌을 피하는 출력도 제공합니다.
- 실험적인 현미경 모자이크 작업 공간을 추가했습니다. 특징 기반 자동 정렬, 수동 좌표, 겹침 미리보기, 격자 배치 적용을 지원합니다. 8/16비트 TIFF 또는 PNG로 내보낼 수 있으며 큰 TIFF 모자이크는 타일 단위로 합성하고 저장합니다.
- 열기와 저장 대화상자에 편집 가능한 주소 표시줄을 공통 적용했습니다. 로컬 파일이나 폴더를 변환기 및 모자이크 대기열로 끌어 놓을 수 있습니다. Delete/Backspace는 활성 대기열에만 적용되며 가져온 개수와 오류를 표시합니다.
- StackMFF V1/V2/V3는 함께 제공되는 ONNX 모델 세 개를 ONNX Runtime으로 실행합니다. V1과 V2를 재학습했으며 별도 라이선스 조건을 문서화했습니다. 가용 실행 공급자와 메모리 예산에 따라 가속과 타일 크기를 결정하고 CPU 대체 실행을 유지합니다. V2 공간 타일링은 전체 이미지 추론의 근사입니다.
- 돋보기는 이미지 가장자리, 확대·축소, 이동, 고해상도 화면에서도 마우스를 중심으로 유지됩니다. 왼쪽 버튼을 누른 채 Ctrl+휠로 크기를 조절하고 휠만 돌리면 배율이 바뀝니다. 원본 픽셀은 비동기로 불러오며 오래된 요청은 무시합니다.
- RAW/DNG 색상 프로필·방향·메타데이터, 회색조/16비트 정렬, 모자이크의 소수 좌표 가장자리, GIF/TIFF 순차 내보내기, 비 ASCII 폴더 경로를 개선했습니다. 안전한 미리보기가 없어도 렌더링과 내보내기에는 원본 픽셀을 사용합니다.
- 설정 → 고급 설정에 기본으로 켜지는 가명 사용 통계를 추가했으며 끌 수 있습니다. 무작위 설치 ID, 앱 버전, 운영체제만 전송하고 종료 시 보고를 중단합니다. 피드백 압축 파일에는 크기를 제한한 최근 로그와 진단 색인이 포함됩니다. 영어 및 중국어 README에 PayPal 후원 QR 코드를 추가했습니다.""",
        "pt": """- Escolha uma pasta temporária para os quadros importados e os dados de processamento. Pilhas grandes abrem com prévias de memória limitada; os pixels originais são carregados em segundo plano apenas quando necessários. Renderização, alinhamento e exportação usam armazenamento em disco e verificam a memória e o espaço temporário disponíveis.
- Ferramentas → Conversor de imagens em lote aceita DNG CFA Bayer/X-Trans, LinearRaw linear da câmera, cópias DNG sem alterações e páginas TIFF numeradas, com tarefas paralelas, cancelamento e nomes de saída sem conflitos.
- Experimente o espaço de mosaico de microscópio: alinhamento automático por características, coordenadas manuais, prévia de sobreposição e aplicação de grade. Exporte TIFF ou PNG de 8/16 bits; mosaicos TIFF grandes são compostos e gravados por blocos. O recurso ainda é experimental.
- As janelas de abrir e salvar compartilham uma barra de endereços editável. Arraste arquivos ou pastas locais para as filas do conversor e do mosaico. Delete/Backspace atua somente na fila ativa; contagens e erros de importação ficam visíveis.
- StackMFF V1/V2/V3 usa ONNX Runtime com três modelos ONNX incluídos. V1 e V2 foram retreinados; suas licenças específicas estão documentadas. Os provedores disponíveis e o orçamento de memória determinam a aceleração e o tamanho dos blocos, com alternativa por CPU. O processamento espacial em blocos de V2 aproxima a inferência da imagem inteira.
- As lupas permanecem centradas no mouse nas bordas, ao ampliar, mover e usar telas de alta densidade. Segure o botão esquerdo e use Ctrl+roda para redimensioná-las; apenas a roda altera a ampliação. Os pixels originais carregam de forma assíncrona e pedidos antigos são ignorados.
- Melhorias nos perfis de cor, orientação e metadados RAW/DNG, alinhamento em cinza/16 bits, bordas fracionárias de mosaico, exportação sequencial GIF/TIFF e caminhos não ASCII. Renderização e exportação preservam os pixels originais mesmo sem uma prévia segura.
- Configurações → Configurações avançadas inclui estatísticas de uso pseudônimas ativadas por padrão, com opção de desativar. Os relatórios contêm apenas um ID aleatório da instalação, versão e sistema operacional; o envio para ao encerrar. Arquivos de feedback incluem logs recentes de tamanho limitado e um índice de diagnóstico. Os README em inglês e chinês recebem códigos QR de apoio via PayPal.""",
        "it": """- Scegli una cartella temporanea per i fotogrammi importati e i dati di elaborazione. Le pile grandi si aprono con anteprime a memoria limitata; i pixel originali vengono caricati in background solo quando servono. Rendering, allineamento ed esportazione usano il disco e verificano memoria e spazio temporaneo disponibili.
- Strumenti → Convertitore immagini in serie supporta DNG CFA Bayer/X-Trans, LinearRaw lineare della fotocamera, copie DNG inalterate e pagine TIFF numerate, con attività parallele, annullamento e nomi di uscita senza conflitti.
- Prova l’area sperimentale per mosaici al microscopio: allineamento automatico tramite caratteristiche, coordinate manuali, anteprima della sovrapposizione e applicazione di una griglia. Esporta TIFF o PNG a 8/16 bit; i mosaici TIFF grandi sono composti e scritti a tasselli.
- Le finestre di apertura e salvataggio condividono una barra degli indirizzi modificabile. Trascina file o cartelle locali nelle code del convertitore e del mosaico. Canc/Backspace agisce solo sulla coda attiva; conteggi ed errori di importazione restano visibili.
- StackMFF V1/V2/V3 usa ONNX Runtime con tre modelli ONNX inclusi. V1 e V2 sono stati riaddestrati e le loro licenze specifiche sono documentate. Provider disponibili e budget di memoria determinano accelerazione e dimensione dei tasselli, con ripiego sulla CPU. La suddivisione spaziale di V2 approssima l’inferenza sull’intera immagine.
- Le lenti restano centrate sul mouse ai bordi, durante zoom e spostamento e sugli schermi ad alta densità. Tieni premuto il pulsante sinistro e usa Ctrl+rotella per ridimensionarle; la sola rotella cambia l’ingrandimento. I pixel originali vengono caricati in modo asincrono e le richieste superate sono ignorate.
- Migliorati profili colore, orientamento e metadati RAW/DNG, allineamento in grigio/16 bit, bordi frazionari dei mosaici, esportazione sequenziale GIF/TIFF e percorsi non ASCII. Rendering ed esportazione mantengono i pixel originali anche senza un’anteprima sicura.
- Impostazioni → Impostazioni avanzate include statistiche d’uso pseudonime attive per impostazione iniziale, disattivabili. I rapporti contengono solo ID casuale dell’installazione, versione e sistema operativo; l’invio termina alla chiusura. Gli archivi di feedback contengono log recenti di dimensione limitata e un indice diagnostico. I README inglese e cinese aggiungono codici QR per il sostegno tramite PayPal.""",
        "nl": """- Kies een tijdelijke map voor geïmporteerde beelden en werkgegevens. Grote stapels openen met voorvertoningen met begrensd geheugengebruik; achtergrondtaken laden oorspronkelijke pixels alleen wanneer nodig. Renderen, uitlijnen en exporteren gebruiken schijfopslag en controleren beschikbaar geheugen en tijdelijke schijfruimte.
- Gereedschap → Afbeeldingen in batches converteren ondersteunt Bayer/X-Trans-CFA-DNG, camera-lineaire LinearRaw, ongewijzigde DNG-kopieën en genummerde TIFF-pagina’s, met parallelle taken, annuleren en uitvoernamen zonder conflicten.
- Probeer de experimentele werkruimte voor microscoopmozaïeken: automatische uitlijning op kenmerken, handmatige coördinaten, overlapvoorbeeld en toepasbare rasterplaatsing. Exporteer 8/16-bits TIFF of PNG; grote TIFF-mozaïeken worden per tegel samengesteld en geschreven.
- Open- en opslaandialogen delen een bewerkbare adresbalk. Sleep lokale bestanden of mappen naar de wachtrijen van de converter en het mozaïek. Delete/Backspace werkt alleen op de actieve wachtrij; importaantallen en fouten blijven zichtbaar.
- StackMFF V1/V2/V3 gebruikt ONNX Runtime met drie meegeleverde ONNX-modellen. V1 en V2 zijn opnieuw getraind; de afzonderlijke licentievoorwaarden zijn vastgelegd. Beschikbare uitvoerproviders en geheugenbudgetten bepalen versnelling en tegelgrootte, met terugval op de CPU. Ruimtelijke tegels in V2 benaderen inferentie op het hele beeld.
- Vergrootglazen blijven rond de muis gecentreerd aan beeldranden, bij zoomen, verschuiven en op schermen met hoge pixeldichtheid. Houd de linkermuisknop vast en gebruik Ctrl+wiel om de grootte te wijzigen; het wiel alleen verandert de vergroting. Oorspronkelijke pixels laden asynchroon en verouderde verzoeken worden genegeerd.
- Verbeteringen aan RAW/DNG-kleurprofielen, oriëntatie en metadata, grijswaarden-/16-bits uitlijning, gebroken mozaïekranden, stapsgewijze GIF/TIFF-export en niet-ASCII-mappaden. Renderen en exporteren behouden oorspronkelijke pixels, ook zonder veilige voorvertoning.
- Instellingen → Geavanceerde instellingen bevat standaard ingeschakelde, uitschakelbare pseudonieme gebruiksstatistieken. Rapporten bevatten alleen een willekeurige installatie-ID, appversie en besturingssysteem; verzenden stopt bij afsluiten. Feedbackarchieven bevatten begrensde recente logboeken en een diagnostische index. Engelse en Chinese README’s krijgen PayPal-steun-QR-codes.""",
        "pl": """- Wybierz katalog tymczasowy dla importowanych klatek i danych roboczych. Duże stosy otwierają się z podglądami o ograniczonym zużyciu pamięci; oryginalne piksele są wczytywane w tle tylko w razie potrzeby. Renderowanie, wyrównywanie i eksport korzystają z dysku oraz sprawdzają dostępną pamięć i miejsce tymczasowe.
- Narzędzia → Konwerter obrazów wsadowych obsługuje DNG CFA Bayer/X-Trans, liniowy zapis z aparatu LinearRaw, niezmienione kopie DNG i numerowane strony TIFF, z zadaniami równoległymi, anulowaniem oraz nazwami wyjściowymi bez kolizji.
- Wypróbuj eksperymentalny obszar mozaik mikroskopowych: automatyczne wyrównywanie według cech, ręczne współrzędne, podgląd nakładania i stosowanie siatki. Eksportuj TIFF lub PNG 8/16-bitowy; duże mozaiki TIFF są składane i zapisywane kafelkami.
- Okna otwierania i zapisu mają wspólny edytowalny pasek adresu. Przeciągaj lokalne pliki lub foldery do kolejek konwertera i mozaiki. Delete/Backspace działa wyłącznie na aktywną kolejkę; liczby importów i błędy pozostają widoczne.
- StackMFF V1/V2/V3 używa ONNX Runtime z trzema dołączonymi modelami ONNX. V1 i V2 wytrenowano ponownie, a ich osobne warunki licencyjne opisano w dokumentacji. Dostępni dostawcy wykonania i budżet pamięci określają przyspieszenie i wielkość kafelków; zachowano możliwość przejścia na CPU. Kafelkowanie przestrzenne V2 przybliża wnioskowanie dla całego obrazu.
- Lupy pozostają wyśrodkowane na myszy przy krawędziach obrazu, podczas powiększania, przesuwania i na ekranach o dużej gęstości pikseli. Przytrzymaj lewy przycisk i użyj Ctrl+kółka, aby zmienić rozmiar; samo kółko zmienia powiększenie. Oryginalne piksele są ładowane asynchronicznie, a nieaktualne żądania pomijane.
- Ulepszono profile kolorów, orientację i metadane RAW/DNG, wyrównywanie szarych/16-bitowych klatek, ułamkowe krawędzie mozaik, strumieniowy eksport GIF/TIFF i ścieżki ze znakami spoza ASCII. Renderowanie i eksport zachowują oryginalne piksele nawet bez bezpiecznego podglądu.
- Ustawienia → Ustawienia zaawansowane zawierają domyślnie włączone pseudonimowe statystyki z możliwością wyłączenia. Raporty obejmują tylko losowy ID instalacji, wersję i system operacyjny; wysyłanie kończy się przy zamykaniu. Archiwa opinii zawierają ograniczone ostatnie logi i indeks diagnostyczny. Angielski i chiński README otrzymały kody QR wsparcia przez PayPal.""",
    },
}

_BLOCK = re.compile(
    r"<!-- openfocus-notes:([a-z]{2}) -->\s*(.*?)\s*<!-- /openfocus-notes -->",
    re.S,
)


def localized_bodies(body):
    """Extract explicit language blocks from a GitHub release body."""
    return {lang: text.strip() for lang, text in _BLOCK.findall(body or "")
            if lang in LANGUAGES and text.strip()}


def release_notes_markdown(tag):
    """Generate publishable language blocks, refusing incomplete translations."""
    version = tag.lstrip("vV")
    bodies = RELEASE_NOTES.get(version, {})
    missing = [lang for lang in LANGUAGES if not bodies.get(lang, "").strip()]
    if missing:
        raise ValueError(f"Release {tag} needs translated notes: {', '.join(missing)}")
    return "\n\n".join(
        f"### {lang}\n\n<!-- openfocus-notes:{lang} -->\n{bodies[lang].strip()}\n<!-- /openfocus-notes -->"
        for lang in LANGUAGES
    )
