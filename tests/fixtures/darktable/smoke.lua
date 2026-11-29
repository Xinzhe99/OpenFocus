local dt = require("darktable")
require("openfocus/openfocus_stack")

dt.preferences.write("openfocus_stack", "executable", "file", fixture.executable)
dt.preferences.write("openfocus_stack", "destination", "directory", fixture.destination)

dt.control.dispatch(function()
  dt.styles.import(fixture.style)
  local style
  for _, item in ipairs(dt.styles) do
    if item.name == "OpenFocus smoke exposure" then style = item end
  end
  assert(style, "could not load the exposure fixture")
  local images = {}
  for _, path in ipairs(fixture.sources) do
    local image = dt.database.import(path)
    dt.styles.apply(style, image)
    images[#images + 1] = image
  end
  local collect = dt.gui.libs.collect
  local film = collect.new_rule()
  film.item = "DT_COLLECTION_PROP_FILMROLL"
  film.data = images[1].path
  collect.filter({ film })
  dt.gui.selection(images)
  dt.control.sleep(300)
  assert(#dt.gui.selection() == #images, "could not select the edited inputs")
  local function storage()
    return dt.preferences.read("darktable", "plugins/lighttable/export/storage_name", "string")
  end
  dt.gui.action("lib/export/target storage", "selection", "first", 1)
  dt.control.sleep(100)
  for _ = 1, 32 do
    if storage() == "openfocus_stack" then break end
    dt.gui.action("lib/export/target storage", "selection", "next", 1)
    dt.control.sleep(100)
  end
  assert(storage() == "openfocus_stack", "OpenFocus storage not selected")
  dt.gui.action("lib/export/start export", "", "activate", 1)
end)
