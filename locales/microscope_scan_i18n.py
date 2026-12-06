"""Desktop microscope scan text and illustrated CSV help."""

MICROSCOPE_SCAN_TRANSLATIONS = {
    'en': {
        'mosaic_source_decode_failed': 'Could not decode source: {path}',
        'mosaic_preview_creation_failed': 'Could not create the stitching preview.',
        'mosaic_mask_single_image': 'A source mask must contain exactly one image.',
        'mosaic_mask_native_dimensions': 'Mask dimensions must match the native source dimensions.',
        'microscope_scan': 'Import Microscope Scan…',
        'microscope_open_csv': 'Open Microscope Scan CSV',
        'microscope_csv_filter': 'Scan coordinates (*.csv)',
        'microscope_tiff_filter': 'TIFF image (*.tif *.tiff)',
        'microscope_tiff_only': 'Save a calibrated microscope mosaic as TIFF (.tif or .tiff).',
        'microscope_preview_title': 'Microscope Scan Preview',
        'microscope_start': 'Fuse and Place Views',
        'microscope_format_help': 'CSV Format',
        'microscope_inspecting': 'Reading scan coordinates…',
        'microscope_fusing': 'Fusing and placing microscope views…',
        'microscope_fused': 'Placed {count} views at their calibrated positions.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Planes found / expected',
        'microscope_view_status': 'View status',
        'microscope_missing_view': 'Missing',
        'microscope_incomplete_view': 'Incomplete',
        'microscope_complete_view': 'Complete',
        'microscope_declared_missing': 'The CSV declares this entire view missing.',
        'microscope_sorted_z': 'Available Z (µm), ascending: {z}',
        'microscope_missing_z': 'Missing Z (µm): {z}',
        'microscope_undeclared_planes': '{count} fewer declared planes than the deepest view.',
        'microscope_summary': ('{views} views · {planes} planes found · {missing} missing views · '
                               '{incomplete} incomplete views · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'The scan CSV needs these columns: {columns}.',
        'microscope_csv_row': 'Check the CSV format at row {row}.',
        'microscope_invalid_number': 'Enter a finite number in {column} at CSV row {row}.',
        'microscope_bad_spacing': 'Enter positive pixel sizes at CSV row {row}.',
        'microscope_changed_spacing': 'Pixel sizes must be the same throughout the scan (row {row}).',
        'microscope_duplicate_z': 'CSV row {row} repeats a Z position or conflicts with a missing-view row.',
        'microscope_duplicate_file': 'CSV row {row} reuses the source file {path}.',
        'microscope_csv_empty': 'The scan CSV needs at least one coordinate row and a pair of pixel sizes.',
        'microscope_no_planes': 'No image planes are available. Check the paths in the scan CSV.',
        'microscope_plane_type': 'Use one 8-bit or 16-bit grayscale or RGB image per plane: {path}',
        'microscope_plane_mismatch': 'Planes at the same XY must have matching image dimensions and bit depth: {path}',
        'microscope_profile_mismatch': 'Planes at the same XY must have the same color profile: {path}',
        'microscope_view_mismatch': 'View at X {x:g}, Y {y:g} has different image dimensions from the rest of the scan.',
        'microscope_extent_error': 'Scan coordinates are outside the supported pixel range.',
        'microscope_tiff_spacing': 'The exported pixel spacing is outside the TIFF resolution range.',
        'ctx_help_mosaic_scan_title': 'Import a calibrated microscope scan',
        'ctx_help_mosaic_scan_body': (
            'Open a UTF-8 comma-separated CSV in an empty mosaic. Use the columns '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY is the specimen location at the '
            'center of the top-left pixel of the oriented image. X increases right and Y increases down. '
            'Convert instrument stage axes into these camera coordinates first. All distances are in micrometers. '
            'Enter both pixel sizes together on at least one row. Other rows can leave both cells blank. '
            'Relative file paths start at the CSV folder. OpenFocus groups equal XY positions and fuses the '
            'available planes in ascending Z order.'),
        'ctx_help_mosaic_scan_tips': (
            'Leave the file cell empty with a numeric Z to declare a missing plane. Leave both cells empty '
            'to declare a missing XY view. A file that cannot be found also counts as missing. '
            'Plane counts are compared with the deepest declared view. OpenFocus places a single available '
            'plane directly and leaves uncovered areas transparent in automatic transparency mode.'
            '|Use the placement canvas, overlap alignment and control points to refine the imported positions. '
            'Save as TIFF to carry the X and Y pixel sizes and the physical origin of the output. '
            'Remove all scan views to return to ordinary image stitching.'),
    },
    'zh': {
        'mosaic_source_decode_failed': '无法解码源图像：{path}',
        'mosaic_preview_creation_failed': '无法创建拼接预览。',
        'mosaic_mask_single_image': '源掩膜必须只包含一张图像。',
        'mosaic_mask_native_dimensions': '掩膜尺寸必须与源图像的原始尺寸一致。',
        'microscope_scan': '导入显微扫描…',
        'microscope_open_csv': '打开显微扫描 CSV',
        'microscope_csv_filter': '扫描坐标 (*.csv)',
        'microscope_tiff_filter': 'TIFF 图像 (*.tif *.tiff)',
        'microscope_tiff_only': '请将已标定的显微拼接图保存为 TIFF（.tif 或 .tiff）。',
        'microscope_preview_title': '显微扫描预览',
        'microscope_start': '融合并放置视野',
        'microscope_format_help': 'CSV 格式',
        'microscope_inspecting': '正在读取扫描坐标…',
        'microscope_fusing': '正在融合并放置显微视野…',
        'microscope_fused': '已将 {count} 个视野放置到标定位置。',
        'microscope_x': 'X（µm）',
        'microscope_y': 'Y（µm）',
        'microscope_plane_count': '可用层数 / 预期层数',
        'microscope_view_status': '视野状态',
        'microscope_missing_view': '缺失',
        'microscope_incomplete_view': '不完整',
        'microscope_complete_view': '完整',
        'microscope_declared_missing': 'CSV 将此视野标记为完全缺失。',
        'microscope_sorted_z': '可用 Z 坐标（µm，升序）：{z}',
        'microscope_missing_z': '缺失的 Z 坐标（µm）：{z}',
        'microscope_undeclared_planes': '比已声明层数最多的视野少 {count} 层。',
        'microscope_summary': '{views} 个视野 · {planes} 个可用层面 · {missing} 个缺失视野 · {incomplete} 个不完整视野 · {x} × {y} µm/像素',
        'microscope_spacing': '{x} × {y} µm/像素',
        'microscope_csv_columns': '扫描 CSV 需要以下列：{columns}。',
        'microscope_csv_row': '请检查 CSV 第 {row} 行的格式。',
        'microscope_invalid_number': '请在 CSV 第 {row} 行的 {column} 列输入有限数值。',
        'microscope_bad_spacing': '请在 CSV 第 {row} 行输入大于零的像素尺寸。',
        'microscope_changed_spacing': '整次扫描的像素尺寸必须一致（第 {row} 行）。',
        'microscope_duplicate_z': 'CSV 第 {row} 行重复了 Z 坐标，或与声明缺失视野的行冲突。',
        'microscope_duplicate_file': 'CSV 第 {row} 行重复使用了源文件 {path}。',
        'microscope_csv_empty': '扫描 CSV 至少需要一行坐标和一对像素尺寸。',
        'microscope_no_planes': '没有可用的图像层面。请检查扫描 CSV 中的路径。',
        'microscope_plane_type': '每个层面应使用一张 8 位或 16 位灰度或 RGB 图像：{path}',
        'microscope_plane_mismatch': '同一 XY 位置的层面必须具有相同的图像尺寸和位深：{path}',
        'microscope_profile_mismatch': '同一 XY 位置的层面必须具有相同的色彩配置文件：{path}',
        'microscope_view_mismatch': 'X {x:g}、Y {y:g} 处的视野与扫描中其他视野的尺寸不同。',
        'microscope_extent_error': '扫描坐标超出了支持的像素范围。',
        'microscope_tiff_spacing': '导出像素间距超出了 TIFF 分辨率范围。',
        'ctx_help_mosaic_scan_title': '导入已标定的显微扫描',
        'ctx_help_mosaic_scan_body': (
            '在空白拼接工作区中打开采用 UTF-8 编码、逗号分隔的 CSV。使用以下列：'
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um。'
            'XY 表示图像方向校正后左上角像素中心对应的样品位置。X 向右增大，Y 向下增大。'
            '请先将设备载物台坐标转换为这一相机坐标系。所有距离均以微米为单位。'
            '至少在一行中同时填写两个像素尺寸，其他行可以将这两格留空。'
            '相对文件路径以 CSV 所在文件夹为起点。OpenFocus 按相同 XY 分组，并按 Z 升序融合可用的层面。'),
        'ctx_help_mosaic_scan_tips': (
            '填写数值 Z 并将文件单元格留空，可声明一个缺失层面。将文件和 Z 均留空，可声明一个缺失视野。'
            '找不到的文件也算作缺失。预期层数采用已声明层数最多的视野的层数。'
            '只有一层可用时直接放置该层，自动透明度模式会将无图像覆盖的区域保留为透明。'
            '|可使用放置画布、重叠对齐和控制点来微调导入的位置。'
            '保存为 TIFF 可保留 X 和 Y 像素尺寸及输出的物理原点。移除所有扫描视野即可返回普通图像拼接。'),
    },
    'de': {
        'mosaic_source_decode_failed': 'Quellbild konnte nicht dekodiert werden: {path}',
        'mosaic_preview_creation_failed': 'Die Vorschau der Bildmontage konnte nicht erstellt werden.',
        'mosaic_mask_single_image': 'Eine Quellmaske muss genau ein Bild enthalten.',
        'mosaic_mask_native_dimensions': 'Die Maske muss dieselben Abmessungen wie das Originalbild haben.',
        'microscope_scan': 'Mikroskopscan importieren…',
        'microscope_open_csv': 'CSV-Datei für Mikroskopscan öffnen',
        'microscope_csv_filter': 'Scankoordinaten (*.csv)',
        'microscope_tiff_filter': 'TIFF-Bild (*.tif *.tiff)',
        'microscope_tiff_only': 'Speichern Sie ein kalibriertes Mikroskopmosaik als TIFF (.tif oder .tiff).',
        'microscope_preview_title': 'Vorschau des Mikroskopscans',
        'microscope_start': 'Bildfelder fusionieren und platzieren',
        'microscope_format_help': 'CSV-Format',
        'microscope_inspecting': 'Scankoordinaten werden gelesen…',
        'microscope_fusing': 'Bildfelder werden fusioniert und platziert…',
        'microscope_fused': 'An kalibrierten Positionen platzierte Bildfelder: {count}.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Gefundene / erwartete Ebenen',
        'microscope_view_status': 'Status des Bildfelds',
        'microscope_missing_view': 'Fehlt',
        'microscope_incomplete_view': 'Unvollständig',
        'microscope_complete_view': 'Vollständig',
        'microscope_declared_missing': 'Dieses Bildfeld ist in der CSV-Datei als vollständig fehlend markiert.',
        'microscope_sorted_z': 'Verfügbare Z-Positionen (µm), aufsteigend: {z}',
        'microscope_missing_z': 'Fehlende Z-Positionen (µm): {z}',
        'microscope_undeclared_planes': '{count} Ebenen weniger angegeben als im Bildfeld mit den meisten Ebenen.',
        'microscope_summary': ('{views} Bildfelder · {planes} gefundene Ebenen · {missing} fehlende Bildfelder · '
                               '{incomplete} unvollständige Bildfelder · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'Die Scan-CSV benötigt folgende Spalten: {columns}.',
        'microscope_csv_row': 'Prüfen Sie das CSV-Format in Zeile {row}.',
        'microscope_invalid_number': 'Geben Sie in Zeile {row} der CSV-Datei in Spalte {column} eine endliche Zahl ein.',
        'microscope_bad_spacing': 'Geben Sie in Zeile {row} der CSV-Datei positive Pixelgrößen ein.',
        'microscope_changed_spacing': 'Die Pixelgrößen müssen im gesamten Scan gleich sein (Zeile {row}).',
        'microscope_duplicate_z': 'CSV-Zeile {row} wiederholt eine Z-Position oder widerspricht der Angabe eines fehlenden Bildfelds.',
        'microscope_duplicate_file': 'CSV-Zeile {row} verwendet die Quelldatei {path} erneut.',
        'microscope_csv_empty': 'Die Scan-CSV benötigt mindestens eine Koordinatenzeile und ein Paar Pixelgrößen.',
        'microscope_no_planes': 'Es sind keine Bildebenen verfügbar. Prüfen Sie die Dateipfade in der Scan-CSV.',
        'microscope_plane_type': 'Verwenden Sie pro Ebene ein Graustufen- oder RGB-Bild mit 8 oder 16 Bit: {path}',
        'microscope_plane_mismatch': 'Ebenen an derselben XY-Position müssen dieselben Bildabmessungen und dieselbe Bittiefe haben: {path}',
        'microscope_profile_mismatch': 'Ebenen an derselben XY-Position müssen dasselbe Farbprofil haben: {path}',
        'microscope_view_mismatch': 'Das Bildfeld bei X {x:g}, Y {y:g} hat andere Bildabmessungen als der restliche Scan.',
        'microscope_extent_error': 'Die Scankoordinaten liegen außerhalb des unterstützten Pixelbereichs.',
        'microscope_tiff_spacing': 'Der exportierte Pixelabstand liegt außerhalb des TIFF-Auflösungsbereichs.',
        'ctx_help_mosaic_scan_title': 'Einen kalibrierten Mikroskopscan importieren',
        'ctx_help_mosaic_scan_body': (
            'Öffnen Sie in einem leeren Mosaik eine kommagetrennte CSV-Datei in UTF-8. Verwenden Sie die Spalten '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY bezeichnet die Position auf der Probe, die der Mitte '
            'des Pixels links oben im ausgerichteten Bild entspricht. X nimmt nach rechts zu, Y nach unten. '
            'Rechnen Sie zuerst die Koordinaten des Mikroskoptischs in dieses Kamerakoordinatensystem um. '
            'Alle Abstände sind in Mikrometern angegeben. Geben Sie in mindestens einer Zeile beide Pixelgrößen an. '
            'In den übrigen Zeilen dürfen beide Zellen leer bleiben. Relative Dateipfade beziehen sich auf den Ordner der '
            'CSV-Datei. OpenFocus gruppiert identische XY-Positionen und fusioniert die verfügbaren Ebenen in aufsteigender Z-Reihenfolge.'),
        'ctx_help_mosaic_scan_tips': (
            'Lassen Sie bei einem numerischen Z-Wert die Dateizelle leer, um eine fehlende Ebene anzugeben. '
            'Lassen Sie beide Zellen leer, um ein fehlendes XY-Bildfeld anzugeben. Dateien, die nicht gefunden werden, '
            'gelten ebenfalls als fehlend. Als Vergleich dient das Bildfeld mit den meisten angegebenen Ebenen. '
            'Ist nur eine Ebene verfügbar, platziert OpenFocus sie direkt und lässt bei automatischer Transparenz '
            'unbedeckte Bereiche transparent.'
            '|Korrigieren Sie die importierten Positionen auf der Platzierungsfläche, durch Ausrichten der Überlappungen '
            'oder mit Kontrollpunkten. Speichern Sie als TIFF, um die Pixelgrößen in X und Y und den physischen Ursprung '
            'des Ausgabebildes zu erhalten. Entfernen Sie alle Scan-Bildfelder, um wieder gewöhnliche Bilder zusammenzufügen.'),
    },
    'es': {
        'mosaic_source_decode_failed': 'No se pudo decodificar la imagen de origen: {path}',
        'mosaic_preview_creation_failed': 'No se pudo crear la vista previa del mosaico.',
        'mosaic_mask_single_image': 'La máscara de origen debe contener una sola imagen.',
        'mosaic_mask_native_dimensions': 'La máscara debe tener las mismas dimensiones que la imagen original.',
        'microscope_scan': 'Importar escaneo de microscopio…',
        'microscope_open_csv': 'Abrir CSV del escaneo de microscopio',
        'microscope_csv_filter': 'Coordenadas de escaneo (*.csv)',
        'microscope_tiff_filter': 'Imagen TIFF (*.tif *.tiff)',
        'microscope_tiff_only': 'Guarde el mosaico microscópico calibrado como TIFF (.tif o .tiff).',
        'microscope_preview_title': 'Vista previa del escaneo de microscopio',
        'microscope_start': 'Fusionar y colocar campos',
        'microscope_format_help': 'Formato CSV',
        'microscope_inspecting': 'Leyendo coordenadas del escaneo…',
        'microscope_fusing': 'Fusionando y colocando campos microscópicos…',
        'microscope_fused': 'Campos colocados en sus posiciones calibradas: {count}.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Planos encontrados / previstos',
        'microscope_view_status': 'Estado del campo',
        'microscope_missing_view': 'Ausente',
        'microscope_incomplete_view': 'Incompleto',
        'microscope_complete_view': 'Completo',
        'microscope_declared_missing': 'El CSV indica que falta el campo completo.',
        'microscope_sorted_z': 'Posiciones Z disponibles (µm), en orden ascendente: {z}',
        'microscope_missing_z': 'Posiciones Z que faltan (µm): {z}',
        'microscope_undeclared_planes': '{count} planos declarados menos que en el campo con más planos.',
        'microscope_summary': ('{views} campos · {planes} planos encontrados · {missing} campos ausentes · '
                               '{incomplete} campos incompletos · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'El CSV del escaneo requiere estas columnas: {columns}.',
        'microscope_csv_row': 'Revise el formato en la fila {row} del CSV.',
        'microscope_invalid_number': 'Introduzca un número finito en la columna {column} de la fila {row} del CSV.',
        'microscope_bad_spacing': 'Introduzca tamaños de píxel positivos en la fila {row} del CSV.',
        'microscope_changed_spacing': 'Los tamaños de píxel deben ser iguales en todo el escaneo (fila {row}).',
        'microscope_duplicate_z': 'La fila {row} del CSV repite una posición Z o contradice una fila que declara un campo ausente.',
        'microscope_duplicate_file': 'La fila {row} del CSV vuelve a usar el archivo de origen {path}.',
        'microscope_csv_empty': 'El CSV del escaneo requiere al menos una fila de coordenadas y un par de tamaños de píxel.',
        'microscope_no_planes': 'No hay planos de imagen disponibles. Revise las rutas en el CSV del escaneo.',
        'microscope_plane_type': 'Use una imagen RGB o en escala de grises de 8 o 16 bits por plano: {path}',
        'microscope_plane_mismatch': 'Los planos de una misma posición XY deben tener las mismas dimensiones y profundidad de bits: {path}',
        'microscope_profile_mismatch': 'Los planos de una misma posición XY deben tener el mismo perfil de color: {path}',
        'microscope_view_mismatch': 'El campo en X {x:g}, Y {y:g} tiene dimensiones distintas a las del resto del escaneo.',
        'microscope_extent_error': 'Las coordenadas del escaneo están fuera del intervalo de píxeles admitido.',
        'microscope_tiff_spacing': 'El espaciado de píxeles exportado está fuera del intervalo de resolución de TIFF.',
        'ctx_help_mosaic_scan_title': 'Importar un escaneo de microscopio calibrado',
        'ctx_help_mosaic_scan_body': (
            'Abra en un mosaico vacío un CSV en UTF-8 con valores separados por comas. Use las columnas '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY indica la posición en la muestra que corresponde '
            'al centro del píxel superior izquierdo de la imagen orientada. X aumenta hacia la derecha e Y hacia abajo. '
            'Convierta primero las coordenadas de la platina a las de la cámara. Todas las distancias se expresan en '
            'micrómetros. Introduzca los dos tamaños de píxel en al menos una fila. En las demás puede dejar ambas celdas '
            'vacías. Las rutas relativas parten de la carpeta del CSV. OpenFocus agrupa las posiciones XY coincidentes '
            'y fusiona los planos disponibles en orden creciente de Z.'),
        'ctx_help_mosaic_scan_tips': (
            'Deje vacía la celda del archivo e indique un valor numérico de Z para declarar un plano ausente. '
            'Deje ambas celdas vacías para declarar un campo XY ausente. Los archivos que no se encuentran también '
            'cuentan como ausentes. El número de planos se compara con el del campo que tiene más planos declarados. '
            'Si solo hay un plano disponible, OpenFocus lo coloca directamente y deja las zonas sin cobertura '
            'transparentes en el modo de transparencia automática.'
            '|Ajuste las posiciones importadas en el lienzo de colocación, con la alineación de solapes y con los '
            'puntos de control. Guarde como TIFF para conservar los tamaños de píxel en X e Y y el origen físico de la '
            'imagen de salida. Quite todos los campos del escaneo para volver a la unión normal de imágenes.'),
    },
    'fr': {
        'mosaic_source_decode_failed': 'Impossible de décoder l’image source : {path}',
        'mosaic_preview_creation_failed': 'Impossible de créer l’aperçu de l’assemblage.',
        'mosaic_mask_single_image': 'Un masque source doit contenir une seule image.',
        'mosaic_mask_native_dimensions': 'Le masque doit avoir les mêmes dimensions que l’image d’origine.',
        'microscope_scan': 'Importer un balayage microscopique…',
        'microscope_open_csv': 'Ouvrir le CSV du balayage microscopique',
        'microscope_csv_filter': 'Coordonnées du balayage (*.csv)',
        'microscope_tiff_filter': 'Image TIFF (*.tif *.tiff)',
        'microscope_tiff_only': 'Enregistrez la mosaïque microscopique étalonnée au format TIFF (.tif ou .tiff).',
        'microscope_preview_title': 'Aperçu du balayage microscopique',
        'microscope_start': 'Fusionner et placer les champs',
        'microscope_format_help': 'Format CSV',
        'microscope_inspecting': 'Lecture des coordonnées du balayage…',
        'microscope_fusing': 'Fusion et placement des champs microscopiques…',
        'microscope_fused': 'Champs placés à leur position étalonnée : {count}.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Plans trouvés / attendus',
        'microscope_view_status': 'État du champ',
        'microscope_missing_view': 'Manquant',
        'microscope_incomplete_view': 'Incomplet',
        'microscope_complete_view': 'Complet',
        'microscope_declared_missing': 'Le CSV indique que ce champ est entièrement manquant.',
        'microscope_sorted_z': 'Positions Z disponibles (µm), par ordre croissant : {z}',
        'microscope_missing_z': 'Positions Z manquantes (µm) : {z}',
        'microscope_undeclared_planes': '{count} plans déclarés de moins que dans le champ qui en comporte le plus.',
        'microscope_summary': ('{views} champs · {planes} plans trouvés · {missing} champs manquants · '
                               '{incomplete} champs incomplets · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'Le CSV du balayage doit comporter les colonnes suivantes : {columns}.',
        'microscope_csv_row': 'Vérifiez le format du CSV à la ligne {row}.',
        'microscope_invalid_number': 'Saisissez un nombre fini dans la colonne {column} à la ligne {row} du CSV.',
        'microscope_bad_spacing': 'Saisissez des tailles de pixel positives à la ligne {row} du CSV.',
        'microscope_changed_spacing': 'Les tailles de pixel doivent être identiques dans tout le balayage (ligne {row}).',
        'microscope_duplicate_z': 'La ligne {row} du CSV répète une position Z ou contredit une ligne qui déclare un champ manquant.',
        'microscope_duplicate_file': 'La ligne {row} du CSV réutilise le fichier source {path}.',
        'microscope_csv_empty': 'Le CSV du balayage doit contenir au moins une ligne de coordonnées et deux tailles de pixel.',
        'microscope_no_planes': 'Aucun plan image disponible. Vérifiez les chemins des fichiers dans le CSV du balayage.',
        'microscope_plane_type': 'Utilisez une image en niveaux de gris ou RVB de 8 ou 16 bits par plan : {path}',
        'microscope_plane_mismatch': 'Les plans à la même position XY doivent avoir les mêmes dimensions et la même profondeur de bits : {path}',
        'microscope_profile_mismatch': 'Les plans à la même position XY doivent avoir le même profil colorimétrique : {path}',
        'microscope_view_mismatch': 'Le champ en X {x:g}, Y {y:g} a des dimensions différentes de celles des autres champs du balayage.',
        'microscope_extent_error': 'Les coordonnées du balayage dépassent la plage de pixels prise en charge.',
        'microscope_tiff_spacing': 'Le pas de pixel exporté dépasse la plage de résolutions du TIFF.',
        'ctx_help_mosaic_scan_title': 'Importer un balayage microscopique étalonné',
        'ctx_help_mosaic_scan_body': (
            'Ouvrez un CSV encodé en UTF-8 et séparé par des virgules dans une mosaïque vide. Utilisez les colonnes '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY désigne le point de l’échantillon qui correspond '
            'au centre du pixel supérieur gauche de l’image orientée. X augmente vers la droite et Y vers le bas. '
            'Convertissez d’abord les coordonnées de la platine en coordonnées de la caméra. Toutes les distances '
            'sont en micromètres. Renseignez les deux tailles de pixel sur au moins une ligne. Sur les autres lignes, '
            'vous pouvez laisser les deux cellules vides. Les chemins relatifs partent du dossier du CSV. OpenFocus '
            'regroupe les positions XY identiques et fusionne les plans disponibles par Z croissant.'),
        'ctx_help_mosaic_scan_tips': (
            'Pour signaler un plan manquant, laissez la cellule du fichier vide et indiquez une valeur numérique de Z. '
            'Laissez les deux cellules vides pour signaler un champ XY manquant. Les fichiers introuvables sont aussi '
            'considérés comme manquants. Le nombre de plans est comparé à celui du champ qui en déclare le plus. '
            'Si un seul plan est disponible, OpenFocus le place directement. En mode de transparence automatique, '
            'les zones sans image restent transparentes.'
            '|Affinez les positions importées avec le canevas de placement, l’alignement des recouvrements et les '
            'points de contrôle. Enregistrez en TIFF pour conserver les tailles de pixel en X et Y et l’origine '
            'physique de l’image de sortie. Retirez tous les champs du balayage pour revenir à l’assemblage d’images ordinaire.'),
    },
    'it': {
        'mosaic_source_decode_failed': 'Impossibile decodificare l’immagine sorgente: {path}',
        'mosaic_preview_creation_failed': 'Impossibile creare l’anteprima del mosaico.',
        'mosaic_mask_single_image': 'Una maschera sorgente deve contenere una sola immagine.',
        'mosaic_mask_native_dimensions': 'La maschera deve avere le stesse dimensioni dell’immagine originale.',
        'microscope_scan': 'Importa scansione al microscopio…',
        'microscope_open_csv': 'Apri il CSV della scansione al microscopio',
        'microscope_csv_filter': 'Coordinate della scansione (*.csv)',
        'microscope_tiff_filter': 'Immagine TIFF (*.tif *.tiff)',
        'microscope_tiff_only': 'Salva il mosaico microscopico calibrato come TIFF (.tif o .tiff).',
        'microscope_preview_title': 'Anteprima della scansione al microscopio',
        'microscope_start': 'Fondi e posiziona i campi',
        'microscope_format_help': 'Formato CSV',
        'microscope_inspecting': 'Lettura delle coordinate della scansione…',
        'microscope_fusing': 'Fusione e posizionamento dei campi microscopici…',
        'microscope_fused': 'Campi collocati nelle posizioni calibrate: {count}.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Piani trovati / previsti',
        'microscope_view_status': 'Stato del campo',
        'microscope_missing_view': 'Mancante',
        'microscope_incomplete_view': 'Incompleto',
        'microscope_complete_view': 'Completo',
        'microscope_declared_missing': 'Il CSV indica che manca l’intero campo.',
        'microscope_sorted_z': 'Posizioni Z disponibili (µm), in ordine crescente: {z}',
        'microscope_missing_z': 'Posizioni Z mancanti (µm): {z}',
        'microscope_undeclared_planes': '{count} piani dichiarati in meno rispetto al campo che ne dichiara di più.',
        'microscope_summary': ('{views} campi · {planes} piani trovati · {missing} campi mancanti · '
                               '{incomplete} campi incompleti · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'Il CSV della scansione richiede queste colonne: {columns}.',
        'microscope_csv_row': 'Controlla il formato del CSV alla riga {row}.',
        'microscope_invalid_number': 'Inserisci un numero finito nella colonna {column} alla riga {row} del CSV.',
        'microscope_bad_spacing': 'Inserisci dimensioni dei pixel positive alla riga {row} del CSV.',
        'microscope_changed_spacing': 'Le dimensioni dei pixel devono essere uguali in tutta la scansione (riga {row}).',
        'microscope_duplicate_z': 'La riga {row} del CSV ripete una posizione Z o è in conflitto con una riga che dichiara un campo mancante.',
        'microscope_duplicate_file': 'La riga {row} del CSV riutilizza il file sorgente {path}.',
        'microscope_csv_empty': 'Il CSV della scansione richiede almeno una riga di coordinate e una coppia di dimensioni dei pixel.',
        'microscope_no_planes': 'Nessun piano immagine disponibile. Controlla i percorsi nel CSV della scansione.',
        'microscope_plane_type': 'Usa un’immagine in scala di grigi o RGB a 8 o 16 bit per piano: {path}',
        'microscope_plane_mismatch': 'I piani nella stessa posizione XY devono avere dimensioni e profondità di bit uguali: {path}',
        'microscope_profile_mismatch': 'I piani nella stessa posizione XY devono avere lo stesso profilo colore: {path}',
        'microscope_view_mismatch': 'Il campo in X {x:g}, Y {y:g} ha dimensioni diverse dagli altri campi della scansione.',
        'microscope_extent_error': 'Le coordinate della scansione superano l’intervallo di pixel supportato.',
        'microscope_tiff_spacing': 'Il passo dei pixel esportato supera l’intervallo di risoluzioni del TIFF.',
        'ctx_help_mosaic_scan_title': 'Importare una scansione al microscopio calibrata',
        'ctx_help_mosaic_scan_body': (
            'Apri in un mosaico vuoto un CSV con codifica UTF-8 e valori separati da virgole. Usa le colonne '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY indica il punto del campione che corrisponde '
            'al centro del pixel in alto a sinistra dell’immagine orientata. X cresce verso destra e Y verso il basso. '
            'Converti prima le coordinate del tavolino del microscopio in quelle della fotocamera. Tutte le distanze '
            'sono in micrometri. Inserisci entrambe le dimensioni dei pixel in almeno una riga. Nelle altre righe puoi '
            'lasciare vuote entrambe le celle. I percorsi relativi partono dalla cartella del CSV. OpenFocus raggruppa '
            'le posizioni XY identiche e fonde i piani disponibili in ordine crescente di Z.'),
        'ctx_help_mosaic_scan_tips': (
            'Per indicare un piano mancante, lascia vuota la cella del file e inserisci un valore numerico di Z. '
            'Lascia vuote entrambe le celle per indicare un campo XY mancante. Anche i file non trovati sono '
            'considerati mancanti. Il numero di piani viene confrontato con quello del campo con più piani dichiarati. '
            'Se è disponibile un solo piano, OpenFocus lo posiziona direttamente. In modalità di trasparenza '
            'automatica, le aree prive di immagini rimangono trasparenti.'
            '|Rifinisci le posizioni importate con l’area di posizionamento, l’allineamento delle sovrapposizioni '
            'e i punti di controllo. Salva come TIFF per conservare le dimensioni dei pixel in X e Y e l’origine fisica '
            'dell’immagine di uscita. Rimuovi tutti i campi della scansione per tornare alla normale unione di immagini.'),
    },
    'ja': {
        'mosaic_source_decode_failed': '元画像をデコードできませんでした：{path}',
        'mosaic_preview_creation_failed': 'スティッチングのプレビューを作成できませんでした。',
        'mosaic_mask_single_image': '元画像のマスクには画像が1枚だけ必要です。',
        'mosaic_mask_native_dimensions': 'マスクの寸法は元画像の原寸と一致する必要があります。',
        'microscope_scan': '顕微鏡スキャンをインポート…',
        'microscope_open_csv': '顕微鏡スキャンの CSV を開く',
        'microscope_csv_filter': 'スキャン座標 (*.csv)',
        'microscope_tiff_filter': 'TIFF 画像 (*.tif *.tiff)',
        'microscope_tiff_only': '校正済みの顕微鏡モザイクは TIFF（.tif または .tiff）で保存してください。',
        'microscope_preview_title': '顕微鏡スキャンのプレビュー',
        'microscope_start': '視野を融合して配置',
        'microscope_format_help': 'CSV 形式',
        'microscope_inspecting': 'スキャン座標を読み込み中…',
        'microscope_fusing': '顕微鏡の視野を融合して配置中…',
        'microscope_fused': '{count} 個の視野を校正済みの位置に配置しました。',
        'microscope_x': 'X（µm）',
        'microscope_y': 'Y（µm）',
        'microscope_plane_count': '検出した面数 / 予定面数',
        'microscope_view_status': '視野の状態',
        'microscope_missing_view': '欠落',
        'microscope_incomplete_view': '一部欠落',
        'microscope_complete_view': '欠落なし',
        'microscope_declared_missing': 'CSV でこの視野全体が欠落として指定されています。',
        'microscope_sorted_z': '利用可能な Z 座標（µm、昇順）：{z}',
        'microscope_missing_z': '欠落した Z 座標（µm）：{z}',
        'microscope_undeclared_planes': '宣言された面数が最も多い視野より {count} 面少なくなっています。',
        'microscope_summary': ('{views} 視野 · 検出 {planes} 面 · 欠落 {missing} 視野 · '
                               '一部欠落 {incomplete} 視野 · {x} × {y} µm/ピクセル'),
        'microscope_spacing': '{x} × {y} µm/ピクセル',
        'microscope_csv_columns': 'スキャンの CSV には次の列が必要です：{columns}。',
        'microscope_csv_row': 'CSV の {row} 行目の形式を確認してください。',
        'microscope_invalid_number': 'CSV の {row} 行目の {column} 列に有限の数値を入力してください。',
        'microscope_bad_spacing': 'CSV の {row} 行目に正のピクセルサイズを入力してください。',
        'microscope_changed_spacing': 'スキャン全体で同じピクセルサイズを使用してください（{row} 行目）。',
        'microscope_duplicate_z': 'CSV の {row} 行目の Z 座標が重複しているか、視野の欠落を宣言する行と矛盾しています。',
        'microscope_duplicate_file': 'CSV の {row} 行目で元ファイル {path} が再利用されています。',
        'microscope_csv_empty': 'スキャンの CSV には少なくとも 1 行の座標と 1 組のピクセルサイズが必要です。',
        'microscope_no_planes': '利用可能な画像面がありません。スキャンの CSV に記載されたパスを確認してください。',
        'microscope_plane_type': '各面には 8 ビットまたは 16 ビットのグレースケール画像か RGB 画像を 1 枚使用してください：{path}',
        'microscope_plane_mismatch': '同じ XY 座標の面は画像サイズとビット深度が一致している必要があります：{path}',
        'microscope_profile_mismatch': '同じ XY 座標の面は同じカラープロファイルを使用してください：{path}',
        'microscope_view_mismatch': 'X {x:g}、Y {y:g} の視野はスキャン内の他の視野と画像サイズが異なります。',
        'microscope_extent_error': 'スキャン座標が対応するピクセル範囲を超えています。',
        'microscope_tiff_spacing': '出力するピクセル間隔が TIFF の解像度範囲を超えています。',
        'ctx_help_mosaic_scan_title': '校正済みの顕微鏡スキャンをインポートする',
        'ctx_help_mosaic_scan_body': (
            '空のモザイクで UTF-8 のカンマ区切り CSV を開きます。列は '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um を使用します。XY は向きを合わせた画像の左上の'
            'ピクセル中心に対応する試料上の位置です。X は右向き、Y は下向きに増加します。先に装置のステージ座標をこの'
            'カメラ座標系へ変換してください。距離の単位はすべてマイクロメートルです。少なくとも 1 行に両方の'
            'ピクセルサイズを入力してください。他の行では両方を空欄にできます。相対パスの基準は CSV のあるフォルダーです。'
            'OpenFocus は同じ XY 座標をまとめ、利用できる面を Z の昇順で融合します。'),
        'ctx_help_mosaic_scan_tips': (
            '面の欠落を示すには、ファイル欄を空にして Z に数値を入力します。両方を空にすると、該当する XY 視野が欠落と'
            'なります。見つからないファイルも欠落として扱います。面数は、宣言された面数が最も多い視野と比較します。'
            '利用できる面が 1 枚の場合、OpenFocus はその面を直接配置します。自動透明モードでは、画像のない領域は透明になります。'
            '|配置キャンバス、重なり部分の位置合わせ、コントロールポイントでインポートした位置を微調整できます。'
            'TIFF で保存すると、X と Y のピクセルサイズと出力画像の物理原点が保持されます。スキャンの視野をすべて'
            '削除すると、通常の画像合成に戻ります。'),
    },
    'ko': {
        'mosaic_source_decode_failed': '원본 이미지를 디코딩하지 못했습니다: {path}',
        'mosaic_preview_creation_failed': '스티칭 미리보기를 만들지 못했습니다.',
        'mosaic_mask_single_image': '원본 마스크에는 이미지가 한 장만 있어야 합니다.',
        'mosaic_mask_native_dimensions': '마스크 크기는 원본 이미지의 실제 크기와 일치해야 합니다.',
        'microscope_scan': '현미경 스캔 가져오기…',
        'microscope_open_csv': '현미경 스캔 CSV 열기',
        'microscope_csv_filter': '스캔 좌표 (*.csv)',
        'microscope_tiff_filter': 'TIFF 이미지 (*.tif *.tiff)',
        'microscope_tiff_only': '보정된 현미경 모자이크는 TIFF(.tif 또는 .tiff)로 저장하세요.',
        'microscope_preview_title': '현미경 스캔 미리 보기',
        'microscope_start': '시야 합성 및 배치',
        'microscope_format_help': 'CSV 형식',
        'microscope_inspecting': '스캔 좌표를 읽는 중…',
        'microscope_fusing': '현미경 시야를 합성하고 배치하는 중…',
        'microscope_fused': '시야 {count}개를 보정된 위치에 배치했습니다.',
        'microscope_x': 'X(µm)',
        'microscope_y': 'Y(µm)',
        'microscope_plane_count': '찾은 초점면 수 / 예상 초점면 수',
        'microscope_view_status': '시야 상태',
        'microscope_missing_view': '누락',
        'microscope_incomplete_view': '일부 누락',
        'microscope_complete_view': '완전함',
        'microscope_declared_missing': 'CSV에 이 시야 전체가 누락된 것으로 표시되어 있습니다.',
        'microscope_sorted_z': '사용 가능한 Z 좌표(µm, 오름차순): {z}',
        'microscope_missing_z': '누락된 Z 좌표(µm): {z}',
        'microscope_undeclared_planes': '초점면이 가장 많이 기록된 시야보다 {count}개 적게 기록되었습니다.',
        'microscope_summary': ('시야 {views}개 · 찾은 초점면 {planes}개 · 누락 시야 {missing}개 · '
                               '일부 누락 시야 {incomplete}개 · {x} × {y} µm/픽셀'),
        'microscope_spacing': '{x} × {y} µm/픽셀',
        'microscope_csv_columns': '스캔 CSV에 다음 열이 필요합니다: {columns}.',
        'microscope_csv_row': 'CSV의 {row}행 형식을 확인하세요.',
        'microscope_invalid_number': 'CSV의 {row}행 {column} 열에 유한한 수를 입력하세요.',
        'microscope_bad_spacing': 'CSV의 {row}행에 양수인 픽셀 크기를 입력하세요.',
        'microscope_changed_spacing': '스캔 전체에서 픽셀 크기가 같아야 합니다({row}행).',
        'microscope_duplicate_z': 'CSV의 {row}행에 Z 좌표가 중복되었거나 시야 누락을 표시한 행과 충돌합니다.',
        'microscope_duplicate_file': 'CSV의 {row}행에서 원본 파일 {path}을(를) 다시 사용합니다.',
        'microscope_csv_empty': '스캔 CSV에는 좌표 행이 하나 이상 있어야 하고 두 픽셀 크기가 모두 필요합니다.',
        'microscope_no_planes': '사용 가능한 초점면 이미지가 없습니다. 스캔 CSV의 경로를 확인하세요.',
        'microscope_plane_type': '초점면마다 8비트 또는 16비트 회색조 이미지나 RGB 이미지 한 장을 사용하세요: {path}',
        'microscope_plane_mismatch': 'XY 위치가 같은 초점면의 이미지 크기와 비트 심도는 같아야 합니다: {path}',
        'microscope_profile_mismatch': 'XY 위치가 같은 초점면에는 동일한 색상 프로파일을 사용해야 합니다: {path}',
        'microscope_view_mismatch': 'X {x:g}, Y {y:g}에 있는 시야의 이미지 크기가 스캔의 다른 시야와 다릅니다.',
        'microscope_extent_error': '스캔 좌표가 지원되는 픽셀 범위를 벗어났습니다.',
        'microscope_tiff_spacing': '내보낼 픽셀 간격이 TIFF 해상도 범위를 벗어났습니다.',
        'ctx_help_mosaic_scan_title': '보정된 현미경 스캔 가져오기',
        'ctx_help_mosaic_scan_body': (
            '빈 모자이크에서 쉼표로 구분된 UTF-8 CSV를 엽니다. 열 이름은 '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um을 사용하세요. XY는 방향을 맞춘 이미지의 왼쪽 위 '
            '픽셀 중심에 해당하는 시료의 위치입니다. X는 오른쪽으로, Y는 아래쪽으로 증가합니다. 먼저 현미경 스테이지의 '
            '좌표를 이 카메라 좌표계로 변환하세요. 모든 거리의 단위는 마이크로미터입니다. 하나 이상의 행에 두 픽셀 크기를 '
            '함께 입력하세요. 나머지 행에서는 두 셀을 모두 비워도 됩니다. 상대 파일 경로는 CSV가 있는 폴더를 기준으로 합니다. '
            'OpenFocus는 XY 위치가 같은 초점면을 묶고 사용 가능한 초점면을 Z 오름차순으로 합성합니다.'),
        'ctx_help_mosaic_scan_tips': (
            '초점면이 누락된 경우에는 파일 셀을 비우고 Z에 숫자를 입력하세요. 두 셀을 모두 비우면 해당 XY 시야가 누락된 것으로 '
            '표시됩니다. 찾을 수 없는 파일도 누락으로 처리됩니다. 초점면 수는 가장 많은 초점면이 기록된 시야와 비교합니다. '
            '사용 가능한 초점면이 하나뿐이면 OpenFocus가 해당 이미지를 바로 배치합니다. 자동 투명도 모드에서는 이미지가 없는 '
            '영역이 투명하게 유지됩니다.'
            '|배치 캔버스, 겹치는 영역 정렬 및 제어점으로 가져온 위치를 미세 조정하세요. X와 Y의 픽셀 크기와 출력 이미지의 '
            '물리적 원점을 유지하려면 TIFF로 저장하세요. 스캔 시야를 모두 제거하면 일반 이미지 이어 붙이기로 돌아갑니다.'),
    },
    'nl': {
        'mosaic_source_decode_failed': 'Kan de bronafbeelding niet decoderen: {path}',
        'mosaic_preview_creation_failed': 'Kan het mozaïekvoorbeeld niet maken.',
        'mosaic_mask_single_image': 'Een bronmasker moet precies één afbeelding bevatten.',
        'mosaic_mask_native_dimensions': 'Het masker moet dezelfde afmetingen hebben als de oorspronkelijke afbeelding.',
        'microscope_scan': 'Microscoopscan importeren…',
        'microscope_open_csv': 'CSV van microscoopscan openen',
        'microscope_csv_filter': 'Scancoördinaten (*.csv)',
        'microscope_tiff_filter': 'TIFF-afbeelding (*.tif *.tiff)',
        'microscope_tiff_only': 'Sla een gekalibreerd microscoopmozaïek op als TIFF (.tif of .tiff).',
        'microscope_preview_title': 'Voorbeeld van microscoopscan',
        'microscope_start': 'Beeldvelden fuseren en plaatsen',
        'microscope_format_help': 'CSV-indeling',
        'microscope_inspecting': 'Scancoördinaten worden gelezen…',
        'microscope_fusing': 'Beeldvelden worden gefuseerd en geplaatst…',
        'microscope_fused': 'Beeldvelden op hun gekalibreerde positie geplaatst: {count}.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Gevonden / verwachte vlakken',
        'microscope_view_status': 'Status van beeldveld',
        'microscope_missing_view': 'Ontbreekt',
        'microscope_incomplete_view': 'Onvolledig',
        'microscope_complete_view': 'Volledig',
        'microscope_declared_missing': 'Het CSV-bestand geeft aan dat dit beeldveld volledig ontbreekt.',
        'microscope_sorted_z': 'Beschikbare Z-posities (µm), oplopend: {z}',
        'microscope_missing_z': 'Ontbrekende Z-posities (µm): {z}',
        'microscope_undeclared_planes': '{count} minder opgegeven vlakken dan in het beeldveld met de meeste vlakken.',
        'microscope_summary': ('{views} beeldvelden · {planes} gevonden vlakken · {missing} ontbrekende beeldvelden · '
                               '{incomplete} onvolledige beeldvelden · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'Deze kolommen zijn vereist in het scan-CSV-bestand: {columns}.',
        'microscope_csv_row': 'Controleer de CSV-indeling op rij {row}.',
        'microscope_invalid_number': 'Vul een eindig getal in bij kolom {column} op rij {row} van het CSV-bestand.',
        'microscope_bad_spacing': 'Vul positieve pixelgroottes in op rij {row} van het CSV-bestand.',
        'microscope_changed_spacing': 'De pixelgroottes moeten in de hele scan gelijk zijn (rij {row}).',
        'microscope_duplicate_z': 'CSV-rij {row} herhaalt een Z-positie of is in strijd met een rij die een ontbrekend beeldveld aangeeft.',
        'microscope_duplicate_file': 'CSV-rij {row} gebruikt het bronbestand {path} opnieuw.',
        'microscope_csv_empty': 'Het scan-CSV-bestand heeft minimaal één coördinatenrij en een paar pixelgroottes nodig.',
        'microscope_no_planes': 'Er zijn geen beeldvlakken beschikbaar. Controleer de paden in het scan-CSV-bestand.',
        'microscope_plane_type': 'Gebruik per vlak één RGB- of grijswaardenafbeelding van 8 of 16 bits: {path}',
        'microscope_plane_mismatch': 'Vlakken op dezelfde XY-positie moeten dezelfde beeldafmetingen en bitdiepte hebben: {path}',
        'microscope_profile_mismatch': 'Vlakken op dezelfde XY-positie moeten hetzelfde kleurprofiel hebben: {path}',
        'microscope_view_mismatch': 'Het beeldveld op X {x:g}, Y {y:g} heeft andere beeldafmetingen dan de rest van de scan.',
        'microscope_extent_error': 'De scancoördinaten vallen buiten het ondersteunde pixelbereik.',
        'microscope_tiff_spacing': 'De geëxporteerde pixelafstand valt buiten het TIFF-resolutiebereik.',
        'ctx_help_mosaic_scan_title': 'Een gekalibreerde microscoopscan importeren',
        'ctx_help_mosaic_scan_body': (
            'Open in een leeg mozaïek een CSV-bestand in UTF-8 met komma’s als scheidingsteken. Gebruik de kolommen '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY is de positie op het preparaat die overeenkomt '
            'met het midden van de pixel linksboven in de georiënteerde afbeelding. X neemt toe naar rechts en Y '
            'naar beneden. Zet de coördinaten van de microscooptafel eerst om naar deze cameracoördinaten. Alle '
            'afstanden zijn in micrometers. Vul beide pixelgroottes in op minstens één rij. Op andere rijen mogen '
            'beide cellen leeg blijven. Relatieve paden beginnen in de map van het CSV-bestand. OpenFocus groepeert '
            'gelijke XY-posities en fuseert de beschikbare vlakken in oplopende Z-volgorde.'),
        'ctx_help_mosaic_scan_tips': (
            'Laat de bestandscel leeg en vul een numerieke Z-waarde in om een ontbrekend vlak aan te geven. Laat beide '
            'cellen leeg om een ontbrekend XY-beeldveld aan te geven. Onvindbare bestanden tellen ook als ontbrekend. '
            'Het aantal vlakken wordt vergeleken met het beeldveld met de meeste opgegeven vlakken. OpenFocus '
            'plaatst een enkel beschikbaar vlak rechtstreeks. Met automatische transparantie blijven gebieden '
            'zonder beelddekking transparant.'
            '|Verfijn de geïmporteerde posities op het plaatsingscanvas, door overlappende delen uit te lijnen of '
            'met controlepunten. Sla op als TIFF om de pixelgroottes in X en Y en de fysieke oorsprong van het '
            'uitvoerbeeld te behouden. Verwijder alle scanbeeldvelden om weer op de gewone manier afbeeldingen samen te voegen.'),
    },
    'pl': {
        'mosaic_source_decode_failed': 'Nie można zdekodować obrazu źródłowego: {path}',
        'mosaic_preview_creation_failed': 'Nie można utworzyć podglądu mozaiki.',
        'mosaic_mask_single_image': 'Maska źródłowa musi zawierać dokładnie jeden obraz.',
        'mosaic_mask_native_dimensions': 'Wymiary maski muszą odpowiadać oryginalnym wymiarom obrazu źródłowego.',
        'microscope_scan': 'Importuj skan mikroskopowy…',
        'microscope_open_csv': 'Otwórz CSV skanu mikroskopowego',
        'microscope_csv_filter': 'Współrzędne skanu (*.csv)',
        'microscope_tiff_filter': 'Obraz TIFF (*.tif *.tiff)',
        'microscope_tiff_only': 'Zapisz skalibrowaną mozaikę mikroskopową jako TIFF (.tif lub .tiff).',
        'microscope_preview_title': 'Podgląd skanu mikroskopowego',
        'microscope_start': 'Scal i rozmieść pola widzenia',
        'microscope_format_help': 'Format CSV',
        'microscope_inspecting': 'Odczytywanie współrzędnych skanu…',
        'microscope_fusing': 'Scalanie i rozmieszczanie pól widzenia…',
        'microscope_fused': 'Pola widzenia rozmieszczone w skalibrowanych położeniach: {count}.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Znalezione / oczekiwane płaszczyzny',
        'microscope_view_status': 'Stan pola widzenia',
        'microscope_missing_view': 'Brak',
        'microscope_incomplete_view': 'Niekompletne',
        'microscope_complete_view': 'Kompletne',
        'microscope_declared_missing': 'W pliku CSV oznaczono brak całego pola widzenia.',
        'microscope_sorted_z': 'Dostępne położenia Z (µm), rosnąco: {z}',
        'microscope_missing_z': 'Brakujące położenia Z (µm): {z}',
        'microscope_undeclared_planes': 'Zadeklarowano o {count} mniej płaszczyzn niż w polu z ich największą liczbą.',
        'microscope_summary': ('Pola widzenia: {views} · znalezione płaszczyzny: {planes} · brakujące pola: {missing} · '
                               'niekompletne pola: {incomplete} · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'Plik CSV skanu wymaga następujących kolumn: {columns}.',
        'microscope_csv_row': 'Sprawdź format pliku CSV w wierszu {row}.',
        'microscope_invalid_number': 'Wpisz liczbę skończoną w kolumnie {column} w wierszu {row} pliku CSV.',
        'microscope_bad_spacing': 'Wpisz dodatnie rozmiary pikseli w wierszu {row} pliku CSV.',
        'microscope_changed_spacing': 'Rozmiary pikseli muszą być jednakowe w całym skanie (wiersz {row}).',
        'microscope_duplicate_z': 'Wiersz {row} pliku CSV powtarza położenie Z lub koliduje z wierszem oznaczającym brak pola widzenia.',
        'microscope_duplicate_file': 'Wiersz {row} pliku CSV ponownie używa pliku źródłowego {path}.',
        'microscope_csv_empty': 'Plik CSV skanu wymaga co najmniej jednego wiersza współrzędnych i pary rozmiarów piksela.',
        'microscope_no_planes': 'Brak dostępnych płaszczyzn obrazu. Sprawdź ścieżki w pliku CSV skanu.',
        'microscope_plane_type': 'Dla każdej płaszczyzny użyj jednego obrazu 8- lub 16-bitowego w skali szarości albo RGB: {path}',
        'microscope_plane_mismatch': 'Obrazy płaszczyzn o tym samym położeniu XY muszą mieć takie same wymiary i głębię bitową: {path}',
        'microscope_profile_mismatch': 'Obrazy płaszczyzn o tym samym położeniu XY muszą mieć ten sam profil kolorów: {path}',
        'microscope_view_mismatch': 'Pole widzenia w położeniu X {x:g}, Y {y:g} ma inne wymiary obrazu niż pozostałe pola skanu.',
        'microscope_extent_error': 'Współrzędne skanu wykraczają poza obsługiwany zakres pikseli.',
        'microscope_tiff_spacing': 'Eksportowany odstęp między pikselami wykracza poza zakres rozdzielczości TIFF.',
        'ctx_help_mosaic_scan_title': 'Import skalibrowanego skanu mikroskopowego',
        'ctx_help_mosaic_scan_body': (
            'Otwórz w pustej mozaice plik CSV zakodowany w UTF-8 z danymi rozdzielonymi przecinkami. Użyj kolumn '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY oznacza punkt próbki odpowiadający środkowi '
            'lewego górnego piksela obrazu po uwzględnieniu jego orientacji. X rośnie w prawo, a Y w dół. Najpierw '
            'przelicz współrzędne stolika mikroskopu na ten układ współrzędnych kamery. Wszystkie odległości podaje się '
            'w mikrometrach. W co najmniej jednym wierszu wpisz oba rozmiary piksela. W pozostałych wierszach obie '
            'komórki mogą być puste. Ścieżki względne zaczynają się w folderze pliku CSV. OpenFocus grupuje jednakowe '
            'położenia XY i scala dostępne płaszczyzny w kolejności rosnącego Z.'),
        'ctx_help_mosaic_scan_tips': (
            'Aby oznaczyć brakującą płaszczyznę, pozostaw komórkę pliku pustą i wpisz liczbową wartość Z. Pozostaw '
            'obie komórki puste, aby oznaczyć brak pola widzenia XY. Pliki, których nie można znaleźć, również '
            'oznaczają brak. Liczbę płaszczyzn porównuje się z polem, w którym zadeklarowano ich najwięcej. Jeśli '
            'dostępna jest tylko jedna płaszczyzna, OpenFocus umieszcza ją bezpośrednio. W trybie automatycznej '
            'przezroczystości obszary bez obrazu pozostają przezroczyste.'
            '|Dopracuj zaimportowane położenia w obszarze rozmieszczania, korzystając z wyrównania nakładających się '
            'obszarów i punktów kontrolnych. Zapisz jako TIFF, aby zachować rozmiary piksela w osiach X i Y oraz '
            'fizyczny początek układu współrzędnych obrazu wynikowego. Usuń wszystkie pola skanu, aby wrócić do zwykłego łączenia obrazów.'),
    },
    'pt': {
        'mosaic_source_decode_failed': 'Não foi possível decodificar a imagem de origem: {path}',
        'mosaic_preview_creation_failed': 'Não foi possível criar a prévia do mosaico.',
        'mosaic_mask_single_image': 'Uma máscara de origem deve conter exatamente uma imagem.',
        'mosaic_mask_native_dimensions': 'A máscara deve ter as mesmas dimensões da imagem original.',
        'microscope_scan': 'Importar varredura de microscópio…',
        'microscope_open_csv': 'Abrir CSV da varredura de microscópio',
        'microscope_csv_filter': 'Coordenadas da varredura (*.csv)',
        'microscope_tiff_filter': 'Imagem TIFF (*.tif *.tiff)',
        'microscope_tiff_only': 'Salve o mosaico microscópico calibrado como TIFF (.tif ou .tiff).',
        'microscope_preview_title': 'Prévia da varredura de microscópio',
        'microscope_start': 'Fundir e posicionar campos',
        'microscope_format_help': 'Formato CSV',
        'microscope_inspecting': 'Lendo as coordenadas da varredura…',
        'microscope_fusing': 'Fundindo e posicionando os campos microscópicos…',
        'microscope_fused': 'Campos posicionados nas coordenadas calibradas: {count}.',
        'microscope_x': 'X (µm)',
        'microscope_y': 'Y (µm)',
        'microscope_plane_count': 'Planos encontrados / esperados',
        'microscope_view_status': 'Estado do campo',
        'microscope_missing_view': 'Ausente',
        'microscope_incomplete_view': 'Incompleto',
        'microscope_complete_view': 'Completo',
        'microscope_declared_missing': 'O CSV indica que este campo está totalmente ausente.',
        'microscope_sorted_z': 'Posições Z disponíveis (µm), em ordem crescente: {z}',
        'microscope_missing_z': 'Posições Z ausentes (µm): {z}',
        'microscope_undeclared_planes': '{count} planos declarados a menos que no campo com mais planos.',
        'microscope_summary': ('{views} campos · {planes} planos encontrados · {missing} campos ausentes · '
                               '{incomplete} campos incompletos · {x} × {y} µm/px'),
        'microscope_spacing': '{x} × {y} µm/px',
        'microscope_csv_columns': 'O CSV da varredura precisa destas colunas: {columns}.',
        'microscope_csv_row': 'Confira o formato na linha {row} do CSV.',
        'microscope_invalid_number': 'Insira um número finito na coluna {column} da linha {row} do CSV.',
        'microscope_bad_spacing': 'Insira tamanhos de pixel positivos na linha {row} do CSV.',
        'microscope_changed_spacing': 'Os tamanhos de pixel devem ser iguais em toda a varredura (linha {row}).',
        'microscope_duplicate_z': 'A linha {row} do CSV repete uma posição Z ou entra em conflito com uma linha que declara um campo ausente.',
        'microscope_duplicate_file': 'A linha {row} do CSV reutiliza o arquivo de origem {path}.',
        'microscope_csv_empty': 'O CSV da varredura precisa de pelo menos uma linha de coordenadas e um par de tamanhos de pixel.',
        'microscope_no_planes': 'Não há planos de imagem disponíveis. Confira os caminhos no CSV da varredura.',
        'microscope_plane_type': 'Use uma imagem RGB ou em tons de cinza de 8 ou 16 bits por plano: {path}',
        'microscope_plane_mismatch': 'Os planos na mesma posição XY devem ter as mesmas dimensões de imagem e a mesma profundidade de bits: {path}',
        'microscope_profile_mismatch': 'Os planos na mesma posição XY devem ter o mesmo perfil de cor: {path}',
        'microscope_view_mismatch': 'O campo em X {x:g}, Y {y:g} tem dimensões de imagem diferentes das dos outros campos da varredura.',
        'microscope_extent_error': 'As coordenadas da varredura estão fora do intervalo de pixels compatível.',
        'microscope_tiff_spacing': 'O espaçamento de pixels exportado está fora do intervalo de resolução do TIFF.',
        'ctx_help_mosaic_scan_title': 'Importar uma varredura de microscópio calibrada',
        'ctx_help_mosaic_scan_body': (
            'Abra, em um mosaico vazio, um CSV em UTF-8 com valores separados por vírgulas. Use as colunas '
            'file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY indica a posição da amostra que corresponde '
            'ao centro do pixel superior esquerdo da imagem orientada. X aumenta para a direita e Y para baixo. '
            'Primeiro converta as coordenadas da platina para esse sistema de coordenadas da câmera. Todas as '
            'distâncias são em micrômetros. Insira os dois tamanhos de pixel em pelo menos uma linha. Nas outras '
            'linhas, você pode deixar as duas células vazias. Os caminhos relativos partem da pasta do CSV. '
            'O OpenFocus agrupa posições XY iguais e funde os planos disponíveis em ordem crescente de Z.'),
        'ctx_help_mosaic_scan_tips': (
            'Deixe a célula do arquivo vazia e insira um valor numérico de Z para declarar um plano ausente. Deixe '
            'as duas células vazias para declarar um campo XY ausente. Arquivos que não forem encontrados também '
            'contam como ausentes. A quantidade de planos é comparada à do campo com mais planos declarados. '
            'Quando há apenas um plano disponível, o OpenFocus o posiciona diretamente. No modo de transparência '
            'automática, as áreas sem imagem permanecem transparentes.'
            '|Ajuste as posições importadas na área de posicionamento, com o alinhamento das sobreposições e os '
            'pontos de controle. Salve como TIFF para manter os tamanhos de pixel em X e Y e a origem física da imagem '
            'de saída. Remova todos os campos da varredura para voltar à união comum de imagens.'),
    },
    'ru': {
        'mosaic_source_decode_failed': 'Не удалось декодировать исходное изображение: {path}',
        'mosaic_preview_creation_failed': 'Не удалось создать предпросмотр сшивки.',
        'mosaic_mask_single_image': 'Маска источника должна содержать ровно одно изображение.',
        'mosaic_mask_native_dimensions': 'Размеры маски должны совпадать с исходными размерами изображения.',
        'microscope_scan': 'Импортировать скан микроскопа…',
        'microscope_open_csv': 'Открыть CSV скана микроскопа',
        'microscope_csv_filter': 'Координаты скана (*.csv)',
        'microscope_tiff_filter': 'Изображение TIFF (*.tif *.tiff)',
        'microscope_tiff_only': 'Сохраните калиброванную микроскопическую мозаику в формате TIFF (.tif или .tiff).',
        'microscope_preview_title': 'Просмотр скана микроскопа',
        'microscope_start': 'Объединить и разместить поля зрения',
        'microscope_format_help': 'Формат CSV',
        'microscope_inspecting': 'Чтение координат скана…',
        'microscope_fusing': 'Объединение и размещение полей зрения…',
        'microscope_fused': 'Полей зрения размещено в калиброванных позициях: {count}.',
        'microscope_x': 'X (мкм)',
        'microscope_y': 'Y (мкм)',
        'microscope_plane_count': 'Найденные / ожидаемые плоскости',
        'microscope_view_status': 'Состояние поля зрения',
        'microscope_missing_view': 'Отсутствует',
        'microscope_incomplete_view': 'Неполное',
        'microscope_complete_view': 'Полное',
        'microscope_declared_missing': 'В CSV указано, что это поле зрения отсутствует целиком.',
        'microscope_sorted_z': 'Доступные координаты Z (мкм) по возрастанию: {z}',
        'microscope_missing_z': 'Отсутствующие координаты Z (мкм): {z}',
        'microscope_undeclared_planes': 'По сравнению с полем с наибольшим числом указанных плоскостей здесь указано меньше на {count}.',
        'microscope_summary': ('Полей зрения: {views} · найдено плоскостей: {planes} · отсутствует полей: {missing} · '
                               'неполных полей: {incomplete} · {x} × {y} мкм/пикс.'),
        'microscope_spacing': '{x} × {y} мкм/пикс.',
        'microscope_csv_columns': 'В CSV скана нужны следующие столбцы: {columns}.',
        'microscope_csv_row': 'Проверьте формат строки {row} в CSV.',
        'microscope_invalid_number': 'Введите конечное число в столбец {column} строки {row} в CSV.',
        'microscope_bad_spacing': 'Укажите положительные размеры пикселя в строке {row} файла CSV.',
        'microscope_changed_spacing': 'Размеры пикселя должны быть одинаковыми во всём скане (строка {row}).',
        'microscope_duplicate_z': 'Строка {row} в CSV повторяет координату Z или противоречит строке, где указано отсутствие поля зрения.',
        'microscope_duplicate_file': 'В строке {row} CSV повторно используется исходный файл {path}.',
        'microscope_csv_empty': 'В CSV скана нужна хотя бы одна строка координат и пара размеров пикселя.',
        'microscope_no_planes': 'Нет доступных изображений плоскостей. Проверьте пути в CSV скана.',
        'microscope_plane_type': 'Для каждой плоскости используйте одно 8- или 16-битное изображение в оттенках серого или RGB: {path}',
        'microscope_plane_mismatch': 'Изображения плоскостей в одной позиции XY должны иметь одинаковые размеры и разрядность: {path}',
        'microscope_profile_mismatch': 'Изображения плоскостей в одной позиции XY должны иметь одинаковый цветовой профиль: {path}',
        'microscope_view_mismatch': 'Размеры изображения поля зрения в позиции X {x:g}, Y {y:g} отличаются от размеров остальных полей скана.',
        'microscope_extent_error': 'Координаты скана выходят за пределы поддерживаемого диапазона пикселей.',
        'microscope_tiff_spacing': 'Шаг пикселя при экспорте выходит за пределы диапазона разрешений TIFF.',
        'ctx_help_mosaic_scan_title': 'Импорт калиброванного скана микроскопа',
        'ctx_help_mosaic_scan_body': (
            'Откройте в пустой мозаике CSV-файл в кодировке UTF-8 с запятыми в качестве разделителей. Используйте '
            'столбцы file,x_um,y_um,z_um,pixel_size_x_um,pixel_size_y_um. XY — это точка образца, соответствующая '
            'центру верхнего левого пикселя изображения после его ориентации. X возрастает вправо, Y — вниз. '
            'Сначала переведите координаты предметного столика в эту систему координат камеры. Все расстояния '
            'указываются в микрометрах. Введите оба размера пикселя хотя бы в одной строке. В остальных строках '
            'обе ячейки можно оставить пустыми. Относительные пути отсчитываются от папки с CSV. OpenFocus '
            'группирует одинаковые позиции XY и объединяет доступные плоскости в порядке возрастания Z.'),
        'ctx_help_mosaic_scan_tips': (
            'Чтобы указать отсутствующую плоскость, оставьте ячейку файла пустой и введите числовое значение Z. '
            'Оставьте обе ячейки пустыми, чтобы отметить отсутствующее поле зрения XY. Файл, который не удалось '
            'найти, тоже считается отсутствующим. Число плоскостей сравнивается с полем, для которого указано '
            'больше всего плоскостей. Если доступна только одна плоскость, OpenFocus размещает её напрямую. '
            'В режиме автоматической прозрачности области без изображений остаются прозрачными.'
            '|Уточните импортированные позиции на холсте размещения, выровняв перекрытия и расставив контрольные точки. '
            'Сохраните результат как TIFF, чтобы сохранить размеры пикселя по X и Y и физическое начало координат '
            'выходного изображения. Удалите все поля зрения скана, чтобы вернуться к обычной сшивке изображений.'),
    },
}
