-- SPDX-License-Identifier: Apache-2.0
local dt = require("darktable")

local id = "openfocus_stack"
local name = "OpenFocus Focus Stack"
local windows = dt.configuration.running_os == "windows"
local sep = windows and "\\" or "/"
local busy = false

local function join(dir, leaf)
  return dir .. (dir:match("[/\\]$") and "" or sep) .. leaf
end

local function setting(key, kind)
  return dt.preferences.read("darktable", "plugins/lighttable/export/" .. key, kind)
end

local language = dt.preferences.read("darktable", "ui_last/gui_language", "string")
if not language or language == "" then
  language = os.getenv("LANGUAGE") or os.getenv("LC_ALL") or os.getenv("LANG") or ""
end
local chinese = language:lower():match("^zh") ~= nil
local function text(en, zh)
  return chinese and zh or en
end

local function report(message, failure)
  local line = name .. " · " .. message
  dt.print(line)
  if failure then dt.print_error(line) else dt.print_log(line) end
end

local timings = os.getenv("OPENFOCUS_DARKTABLE_TIMINGS") == "1"
local function stage(value)
  if timings then dt.print_log(name .. " timing " .. value) end
end

local script = join(join(join(dt.configuration.config_dir, "lua"), "openfocus"), "stack_worker.ps1")
local powershell = windows and "powershell.exe -ExecutionPolicy Bypass" or "pwsh"
local alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"

local function base64(raw)
  local result = {}
  local function digit(n)
    return alphabet:sub(n + 1, n + 1)
  end
  for i = 1, #raw, 3 do
    local a, b, c = raw:byte(i, i + 2)
    b = b or 0
    c = c or 0
    result[#result + 1] = digit(a >> 2) .. digit(((a & 3) << 4) | (b >> 4))
      .. (i + 1 <= #raw and digit(((b & 15) << 2) | (c >> 6)) or "=")
      .. (i + 2 <= #raw and digit(c & 63) or "=")
  end
  return table.concat(result)
end

local function invoke(action, ...)
  -- Encode values as data, including smart quotes and shell metacharacters.
  local payload = base64(table.concat({ script, action, ... }, "\0"))
  local source = "$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue';$v=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"
    .. payload .. "')).Split([char]0);$a=$v[1..($v.Length-1)];& ($v[0]) @a;exit $LASTEXITCODE"
  local command = powershell .. " -NoLogo -NoProfile -NonInteractive -EncodedCommand " .. base64((source:gsub(".", "%0\0")))
  if windows and #command >= 8000 then return 8 end
  local status = dt.control.execute(command)
  -- system() returns the POSIX wait status and the bare exit code on Windows.
  if not windows and status >= 0 and status % 256 == 0 then return status // 256 end
  return status
end

local function export_settings()
  local resize = setting("resizing", "string")
  return {
    width = setting("width", "integer"),
    height = setting("height", "integer"),
    resize = resize,
    scale = resize == "scaling" and setting("resizing_factor", "string") or "",
    upscale = setting("upscale", "bool"),
    profile = setting("icctype", "integer"),
    profile_file = setting("iccprofile", "string"),
    masks = setting("export_masks", "bool"),
    high_quality = setting("high_quality_processing", "bool"),
  }
end

local failures = {
  [2] = text("Check the OpenFocus executable, destination folder and temporary folder.", "请检查 OpenFocus 可执行文件、目标文件夹和临时文件夹。"),
  [3] = text("Each export must be a single-page RGB TIFF with 16-bit unsigned samples and an ICC profile.", "每张导出图像都必须是带 ICC 配置文件的单页 16 位无符号 RGB TIFF。"),
  [4] = text("Developed images must have identical dimensions and the same embedded ICC profile.", "处理后的图像必须具有相同的尺寸和嵌入的 ICC 配置文件。"),
  [5] = text("OpenFocus did not produce a complete matching 16-bit TIFF. See the darktable log.", "OpenFocus 未生成完整且匹配的 16 位 TIFF。请查看 darktable 日志。"),
  [8] = text("The executable or folder path is too long for the Windows launcher.", "可执行文件或文件夹路径超出了 Windows 启动器的长度限制。"),
}
local cancelled_message = text("Export cancelled.", "导出已取消。")
local worker_error = text("Could not run the OpenFocus worker. Check the Lua installation and PowerShell.", "无法运行 OpenFocus 工作程序。请检查 Lua 扩展和 PowerShell。")

local function check(status)
  if status == 0 then return end
  error(status == 6 and cancelled_message or failures[status] or worker_error, 0)
end

local function run(format, images, settings, executable, destination)
  local token = string.format("%x-%08x%08x", os.time(), math.random(0, 0x7fffffff), math.random(0, 0x7fffffff))
  local work = join(dt.configuration.tmp_dir, "openfocus-" .. token)
  local result_dir = join(destination, ".openfocus-" .. token)
  local cancelled, prepared, fusing, cancelling = false, false, false, false
  local job = dt.gui.create_job(name, true, function()
    cancelled = true
    if fusing and not cancelling then
      cancelling = true
      local status = invoke("cancel", work)
      cancelling = false
      if status ~= 0 then dt.print_error(name .. " · " .. worker_error) end
    end
  end)
  local function check_cancelled()
    if cancelled or dt.control.ending then error(cancelled_message, 0) end
  end
  local ok, err = pcall(function()
    check_cancelled()
    stage("prepare_begin")
    check(invoke("prepare", work, result_dir, executable))
    prepared = true
    format.max_width = settings.resize == "scaling" and 0 or settings.width
    format.max_height = settings.resize == "scaling" and 0 or settings.height
    stage("render_begin")
    for index, image in ipairs(images) do
      check_cancelled()
      local current = export_settings()
      for k, v in pairs(settings) do
        if current[k] ~= v then
          error(text("Export settings changed during rendering. Export the stack again.", "渲染期间导出设置发生变化，请重新导出图像堆栈。"), 0)
        end
      end
      local path = join(join(work, "frames"), string.format("%08d.tif", index))
      if not format:write_image(image, path, settings.upscale) then
        error(text("darktable could not render %s.", "darktable 无法渲染 %s。"):format(image.filename), 0)
      end
      job.percent = 0.6 * index / #images
    end
    check_cancelled()
    stage("fuse_begin")
    report(text("Stacking the developed TIFFs in OpenFocus…", "正在 OpenFocus 中堆叠处理后的 TIFF…"))
    fusing = true
    local status = invoke("fuse", work, result_dir, executable, tostring(#images))
    fusing = false
    while cancelling do dt.control.sleep(50) end
    check_cancelled()
    check(status)
    job.percent = 0.95
    -- The cancellation boundary is the start of the atomic publication.
    job.valid = false
    stage("publish_begin")
    status = invoke("publish", result_dir, destination, token)
    local leaf
    if status == 100 then
      leaf = "OpenFocus Stack.tif"
    elseif status > 100 and status < 200 then
      leaf = string.format("OpenFocus Stack %d.tif", status - 100)
    elseif status == 200 then
      leaf = "OpenFocus Stack " .. token .. ".tif"
    else
      check(status ~= 0 and status or 5)
    end
    local path = join(destination, leaf)
    stage("import_begin")
    local imported, image = pcall(dt.database.import, path)
    if not imported or not image then
      error(text("The TIFF was saved but could not be imported. Import it from %s.", "TIFF 已保存，但无法导入。请从 %s 导入。"):format(path), 0)
    end
    stage("import_end")
    report(text("Imported %s.", "已导入 %s。"):format(leaf))
  end)
  if job.valid then job.valid = false end
  if prepared and invoke("cleanup", work, result_dir) ~= 0 then
    report(text("Could not remove the temporary folders %s and %s.", "无法删除临时文件夹 %s 和 %s。"):format(work, result_dir), true)
  end
  stage("cleanup_end")
  busy = false
  if not ok then report(tostring(err), err ~= cancelled_message) end
end

local function initialize(_, format, images)
  if busy then
    report(text("A stack export is already running.", "已有图像堆栈正在导出。"), true)
    return {}
  end
  if #images < 2 then
    report(text("Select at least two images to stack.", "请至少选择两张图像进行堆叠。"), true)
    return {}
  end
  local executable = dt.preferences.read(id, "executable", "file")
  if not executable or executable == "" then
    report(text("Choose the OpenFocus CLI executable in Lua preferences.", "请在 Lua 首选项中选择 OpenFocus 命令行可执行文件。"), true)
    return {}
  end
  local settings = export_settings()
  local float = dt.preferences.read("darktable", "plugins/imageio/format/tiff/pixelformat", "bool")
  local grayscale = dt.preferences.read("darktable", "plugins/imageio/format/tiff/shortfile", "bool")
  if format.bpp ~= 16 or float or grayscale or settings.masks then
    report(text("Choose 16-bit unsigned TIFF, with grayscale and mask export turned off.", "请选择 16 位无符号 TIFF，并关闭灰度导出和蒙版导出。"), true)
    return {}
  end
  local destination = dt.preferences.read(id, "destination", "directory")
  if not destination or destination == "" then destination = images[1].path end
  busy = true
  dt.control.dispatch(run, format, images, settings, executable, destination)
  -- The Lua format writer renders straight into the run's folder. Suppress
  -- the native storage pass, whose shared temporary names use source basenames.
  return {}
end

if dt.configuration.has_gui then
  dt.preferences.register(id, "executable", "file", text("OpenFocus CLI executable", "OpenFocus 命令行可执行文件"),
    text("Select the installed OpenFocus CLI executable.", "请选择已安装的 OpenFocus 命令行可执行文件。"), "")
  dt.preferences.register(id, "destination", "directory", text("OpenFocus result folder", "OpenFocus 结果文件夹"),
    text("Leave empty to save beside the first image in darktable's export sequence.", "留空则保存到 darktable 导出序列中第一张图像所在的文件夹。"), "")
  dt.register_storage(id, name, nil, nil, function(_, format) return format.plugin_name == "tiff" end, initialize)
end
