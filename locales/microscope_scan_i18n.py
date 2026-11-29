"""Desktop microscope scan text and illustrated CSV help."""

MICROSCOPE_SCAN_TRANSLATIONS = {
    'en': {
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
}
