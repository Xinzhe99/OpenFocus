"""HTML and CSS template builders for the standalone HTML5 WebGL 3D viewer."""
from __future__ import annotations

from core._html_export_common import COMMON_VIEWER_CSS


def _slider_spin_html(
    rng_id: str,
    num_id: str,
    i18n_key: str,
    label: str,
    lo: int,
    hi: int,
    init: int,
    unit: str = "",
) -> str:
    u_span = f'<span class="spin-unit">{unit}</span>' if unit else ""
    return (
        f'<div class="ctrl-row"><div class="ctrl-head">'
        f'<label for="{rng_id}" data-i18n="{i18n_key}">{label}</label>'
        f'<div class="spin-wrap"><input type="number" class="num-in" id="{num_id}" '
        f'min="{lo}" max="{hi}" step="1" value="{init}">{u_span}</div></div>'
        f'<input type="range" id="{rng_id}" min="{lo}" max="{hi}" step="1" value="{init}"></div>'
    )


def _slider_html(
    rng_id: str, val_id: str, i18n_key: str, label: str, val: str, lo: int, hi: int, init: int,
) -> str:
    return (
        f'<div class="ctrl-row"><div class="ctrl-head"><span data-i18n="{i18n_key}">{label}</span>'
        f'<span class="ctrl-val" id="{val_id}">{val}</span></div>'
        f'<input type="range" id="{rng_id}" min="{lo}" max="{hi}" step="1" value="{init}"></div>'
    )


def _dpad_html(prefix: str, i18n_key: str, title: str, center_icon: str) -> str:
    return (
        f'<div class="pad-box"><div class="pad-lbl" data-i18n="{i18n_key}">{title}</div>'
        f'<div class="dpad">'
        f'<span></span><button type="button" class="pad-btn" data-pad="{prefix}" data-dir="up" aria-label="Up">▲</button><span></span>'
        f'<button type="button" class="pad-btn" data-pad="{prefix}" data-dir="left" aria-label="Left">◀</button>'
        f'<button type="button" class="pad-btn pad-mid" data-pad="{prefix}" data-dir="reset" aria-label="Reset">{center_icon}</button>'
        f'<button type="button" class="pad-btn" data-pad="{prefix}" data-dir="right" aria-label="Right">▶</button>'
        f'<span></span><button type="button" class="pad-btn" data-pad="{prefix}" data-dir="down" aria-label="Down">▼</button><span></span>'
        f'</div></div>'
    )


_LIGHT_SLIDERS_HTML = "".join([
    _slider_html("rngAz", "valAz", "azLbl", "Key Azimuth", "315°", 0, 360, 315),
    _slider_html("rngEl", "valEl", "elLbl", "Key Elevation", "50°", 5, 90, 50),
    _slider_html("rngKey", "valKey", "keyLbl", "Key Light", "75%", 0, 150, 75),
    _slider_html("rngAmb", "valAmb", "ambLbl", "Fill / Ambient", "35%", 0, 100, 35),
    _slider_html("rngSpec", "valSpec", "specLbl", "Specular Sheen", "16%", 0, 100, 16),
])

_PRESETS_HTML = "".join(
    f'<button type="button" class="icon-btn" data-preset="{k}" data-i18n="{k}">{lbl}</button>'
    for k, lbl in (("iso", "Iso"), ("top", "Top"), ("front", "Front"), ("side", "Side"))
)

_MODES_HTML = "".join(
    f'<button type="button" class="icon-btn" data-mode="{m}" data-i18n="{k}">{lbl}</button>'
    for m, k, lbl in (
        ("textured", "modeTextured", "Textured"),
        ("shaded_clay", "modeClay", "Clay"),
        ("depth_color", "modeDepth", "Depth"),
        ("wireframe", "modeWire", "Wireframe"),
        ("textured_wireframe", "modeTexWire", "Tex+Wire"),
    )
)

_HELP_ROWS_HTML = "".join(
    f'<span class="kbd" data-i18n="{kk}">{kl}</span><span data-i18n="{dk}">{dl}</span>'
    for kk, kl, dk, dl in (
        ("kOrbit", "Left Drag", "dOrbit", "Orbit 3D surface"),
        ("kPan", "Right / Shift Drag", "dPan", "Pan view"),
        ("kZoom", "Wheel / Pinch", "dZoom", "Zoom in / out"),
        ("kLight", "Alt + Drag", "dLight", "Move studio light"),
        ("kReset", "Double Click / R", "dReset", "Reset camera"),
        ("kPreset", "1 – 4", "dPreset", "Iso / Top / Front / Side"),
        ("kPlay", "Space", "dPlay", "Play / Pause turntable"),
        ("kMisc", "S / F / T / H", "dMisc", "Snapshot / Fullscreen / Theme / HUD"),
    )
)

_FILE_RADIOS_HTML = "".join(
    f'<label class="radio-row"><input type="radio" name="exportKind" value="{val}"{" checked" if chk else ""}>'
    f'<span data-i18n="{k}">{lbl}</span></label>'
    for val, k, lbl, chk in (
        ("snapshot", "expSnap", "Save snapshot (PNG)", True),
        ("stereo", "expStereo", "Save stereo pair (PNG)", False),
        ("video", "expVideo", "Save turntable video (WebM)", False),
        ("obj", "expObj", "Save 3D mesh (OBJ)", False),
        ("stl", "expStl", "Save 3D mesh (STL)", False),
    )
)

CSS_3D = (
    ':root{--bg:#000000;--panel:rgba(18,22,30,.90);--panel-solid:#141923;--border:rgba(240,246,252,.13);'
    '--text:#e6edf3;--muted:#8b949e;--accent:#4c8dff;--accent-soft:rgba(76,141,255,.18);--btn:rgba(255,255,255,.07);'
    '--btn-hover:rgba(255,255,255,.14);--shadow:0 12px 34px rgba(0,0,0,.55);--input-bg:rgba(255,255,255,.06);}'
    'html[data-theme="light"]{--panel:rgba(255,255,255,.92);--panel-solid:#ffffff;'
    '--border:rgba(15,23,42,.13);--text:#0f172a;--muted:#64748b;--accent:#2563eb;--accent-soft:rgba(37,99,235,.14);'
    '--btn:rgba(15,23,42,.06);--btn-hover:rgba(15,23,42,.11);--shadow:0 10px 28px rgba(15,23,42,.14);'
    '--input-bg:rgba(15,23,42,.05);}'
    + COMMON_VIEWER_CSS
    + 'html,body{width:100%;height:100%;overflow:hidden;background:var(--bg);font-size:12px;user-select:none;}'
    '#stage{position:fixed;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab;}'
    '#stage.dragging{cursor:grabbing;}#stage.lightdrag{cursor:crosshair;}'
    '.hud-item{transition:opacity .22s ease;}body.hud-hidden .hud-item{opacity:0;pointer-events:none;}'
    '.topbar{position:fixed;top:12px;left:12px;right:12px;display:flex;align-items:flex-start;justify-content:space-between;gap:10px;pointer-events:none;z-index:10;}'
    '.brand-pill,.actions-pill{pointer-events:auto;background:var(--panel);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);'
    'border:1px solid var(--border);border-radius:11px;box-shadow:var(--shadow);display:flex;align-items:center;gap:6px;padding:6px 10px;}'
    '.brand-pill{max-width:min(58vw,440px);flex-direction:column;align-items:flex-start;gap:2px;}'
    '.title-row{display:flex;align-items:center;gap:7px;width:100%;}'
    '.dot{width:8px;height:8px;border-radius:50%;background:var(--accent);flex:0 0 auto;box-shadow:0 0 0 3px var(--accent-soft);}'
    '.title-text{font-weight:600;font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}'
    '.meta-row{font-size:10.5px;color:var(--muted);display:flex;flex-wrap:wrap;gap:6px;}'
    '.icon-btn{appearance:none;border:1px solid transparent;background:var(--btn);color:var(--text);border-radius:7px;height:27px;min-width:27px;'
    'padding:0 8px;font-size:11px;font-weight:500;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;gap:5px;transition:background .15s,border-color .15s,color .15s;}'
    '.icon-btn:hover{background:var(--btn-hover);}.icon-btn.active{background:var(--accent-soft);border-color:var(--accent);color:var(--accent);}'
    '.icon-btn.primary{background:var(--accent);color:#fff;border-color:var(--accent);font-weight:600;}.icon-btn.primary:hover{filter:brightness(1.08);}'
    '.icon-btn:disabled{opacity:.45;cursor:not-allowed;}'
    '.icon-btn svg{width:14px;height:14px;stroke:currentColor;fill:none;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;}'
    '.dock{position:fixed;bottom:14px;left:50%;transform:translateX(-50%);z-index:10;background:var(--panel);backdrop-filter:blur(14px);'
    '-webkit-backdrop-filter:blur(14px);border:1px solid var(--border);border-radius:12px;box-shadow:var(--shadow);padding:5px;display:flex;align-items:center;gap:4px;max-width:calc(100vw - 24px);overflow-x:auto;}'
    '.dock-sep{width:1px;height:18px;background:var(--border);margin:0 2px;flex:0 0 auto;}'
    '.drawer{position:fixed;top:58px;right:12px;width:276px;max-height:calc(100vh - 128px);display:flex;flex-direction:column;'
    'background:var(--panel);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border:1px solid var(--border);border-radius:12px;box-shadow:var(--shadow);z-index:11;overflow:hidden;}'
    '.drawer.collapsed{display:none;}'
    '.tab-bar{display:grid;grid-template-columns:1fr 1fr;border-bottom:1px solid var(--border);background:var(--input-bg);flex:0 0 auto;}'
    '.tab-btn{appearance:none;border:none;background:transparent;color:var(--muted);padding:8px 10px;font-size:11.5px;font-weight:600;cursor:pointer;border-bottom:2px solid transparent;transition:color .15s,border-color .15s,background .15s;}'
    '.tab-btn:hover{color:var(--text);}.tab-btn.active{color:var(--accent);border-bottom-color:var(--accent);background:var(--accent-soft);}'
    '.tab-pane{display:none;flex-direction:column;gap:9px;padding:10px 11px 12px;overflow-y:auto;flex:1 1 auto;}.tab-pane.active{display:flex;}'
    '.sec-title{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600;margin-bottom:3px;display:flex;justify-content:space-between;align-items:center;}'
    '.ctrl-row{display:flex;flex-direction:column;gap:3px;}.ctrl-head{display:flex;justify-content:space-between;align-items:center;font-size:11px;gap:6px;}'
    '.ctrl-val{color:var(--muted);font-variant-numeric:tabular-nums;}'
    '.spin-wrap{display:inline-flex;align-items:center;gap:2px;}'
    '.num-in{width:50px;background:var(--input-bg);color:var(--text);border:1px solid var(--border);border-radius:5px;padding:1px 4px;font-size:11px;text-align:right;font-variant-numeric:tabular-nums;}'
    '.num-in:focus{outline:1px solid var(--accent);border-color:var(--accent);}.spin-unit{color:var(--muted);font-size:10.5px;}'
    'input[type="range"]{width:100%;height:4px;margin:2px 0;accent-color:var(--accent);}'
    'select{width:100%;background:var(--input-bg);color:var(--text);border:1px solid var(--border);border-radius:7px;padding:5px 7px;font-size:11.5px;outline:none;cursor:pointer;}'
    'select option{background:var(--panel-solid);color:var(--text);}'
    '.pads-row{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:2px 0;}'
    '.pad-box{background:var(--input-bg);border:1px solid var(--border);border-radius:9px;padding:6px;display:flex;flex-direction:column;align-items:center;gap:4px;}'
    '.pad-lbl{font-size:10px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.04em;}'
    '.dpad{display:grid;grid-template-columns:repeat(3,24px);grid-template-rows:repeat(3,22px);gap:2px;}'
    '.pad-btn{appearance:none;border:1px solid var(--border);background:var(--btn);color:var(--text);border-radius:5px;font-size:9.5px;cursor:pointer;display:flex;align-items:center;justify-content:center;padding:0;}'
    '.pad-btn:hover{background:var(--btn-hover);border-color:var(--accent);color:var(--accent);}.pad-mid{font-size:11px;}'
    '.chk-grid{display:flex;flex-direction:column;gap:4px;padding:2px 0;}'
    '.toggle-row{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:1px 0;font-size:11.5px;}'
    '.toggle-row input[type="checkbox"]{accent-color:var(--accent);width:14px;height:14px;cursor:pointer;}'
    '.color-row{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11.5px;}'
    '.color-wrap{display:inline-flex;align-items:center;gap:6px;}'
    'input[type="color"]{width:28px;height:22px;padding:0;border:1px solid var(--border);border-radius:5px;background:transparent;cursor:pointer;}'
    '.btn-row-2{display:grid;grid-template-columns:1fr 1fr;gap:6px;}'
    '.preset-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:4px;}'
    '.mode-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin-bottom:4px;}'
    'details.subsec{border-top:1px solid var(--border);padding-top:7px;}'
    'details.subsec>summary{cursor:pointer;font-size:10.5px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;list-style:none;display:flex;align-items:center;justify-content:space-between;}'
    'details.subsec>summary::after{content:"▸";font-size:11px;}details.subsec[open]>summary::after{content:"▾";}'
    'details.subsec .sub-body{display:flex;flex-direction:column;gap:7px;margin-top:7px;}'
    '.radio-list{display:flex;flex-direction:column;gap:6px;padding:4px 0;}'
    '.radio-row{display:flex;align-items:center;gap:8px;font-size:11.5px;cursor:pointer;padding:4px 6px;border-radius:6px;background:var(--input-bg);border:1px solid transparent;}'
    '.radio-row:hover{border-color:var(--border);}.radio-row input[type="radio"]{accent-color:var(--accent);cursor:pointer;}'
    '.depth-legend{position:fixed;left:12px;bottom:64px;z-index:9;background:var(--panel);backdrop-filter:blur(12px);border:1px solid var(--border);border-radius:9px;padding:7px 9px;box-shadow:var(--shadow);display:none;flex-direction:column;gap:4px;min-width:150px;}'
    '.depth-legend.visible{display:flex;}.legend-bar{height:10px;border-radius:4px;width:100%;border:1px solid var(--border);}'
    '.legend-labels{display:flex;justify-content:space-between;font-size:10px;color:var(--muted);font-variant-numeric:tabular-nums;}'
    '.footer-badge{position:fixed;right:12px;bottom:12px;z-index:8;color:var(--muted);font-size:10.5px;opacity:.76;pointer-events:none;}'
    '.toast{position:fixed;top:60px;left:50%;transform:translateX(-50%);z-index:15;background:var(--panel-solid);border:1px solid var(--border);border-radius:9px;padding:7px 13px;box-shadow:var(--shadow);font-size:11.5px;opacity:0;pointer-events:none;transition:opacity .2s ease;}'
    '.toast.show{opacity:1;}.help-modal{position:fixed;inset:0;z-index:20;background:rgba(0,0,0,.55);display:none;align-items:center;justify-content:center;padding:16px;}'
    '.help-modal.open{display:flex;}.help-card{background:var(--panel-solid);border:1px solid var(--border);border-radius:12px;box-shadow:var(--shadow);max-width:390px;width:100%;padding:16px;display:flex;flex-direction:column;gap:10px;}'
    '.help-grid{display:grid;grid-template-columns:auto 1fr;gap:6px 14px;font-size:11.5px;align-items:center;}.kbd{background:var(--btn);border:1px solid var(--border);border-radius:5px;padding:2px 6px;font-family:ui-monospace,Consolas,monospace;font-size:10.5px;text-align:center;}'
    '@media (max-width:720px){.footer-badge{display:none;}.drawer{left:10px;right:10px;width:auto;top:auto;bottom:64px;max-height:56vh;}}'
)


def build_html_3d_template(common_js: str, runtime_js: str) -> str:
    """Assemble the complete standalone HTML5 document template."""
    return f"""<!DOCTYPE html>
<html lang="__LANG__">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<title>__TITLE__</title>
<style>{CSS_3D}</style>
</head>
<body>
<canvas id="stage"></canvas>
<div class="topbar hud-item">
  <div class="brand-pill">
    <div class="title-row"><span class="dot"></span><span class="title-text" id="viewerTitle">__TITLE__</span></div>
    <div class="meta-row" id="metaLine"></div>
  </div>
  <div class="actions-pill">
    <button type="button" class="icon-btn" id="btnLightDrag" title="Drag on canvas to move studio light (or Alt+Drag)" data-i18n-title="lightDragTitle"><svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg><span data-i18n="lightBtn">Light</span></button>
    <button type="button" class="icon-btn" id="btnSnapshot" title="Save PNG Snapshot (S)" data-i18n-title="snapTitle"><svg viewBox="0 0 24 24"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg></button>
    <button type="button" class="icon-btn" id="btnTheme" title="Toggle Dark / Light Theme (T)" data-i18n-title="themeTitle"><svg viewBox="0 0 24 24"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg></button>
    <button type="button" class="icon-btn" id="btnFullscreen" title="Fullscreen (F)" data-i18n-title="fullTitle"><svg viewBox="0 0 24 24"><path d="M15 3h6v6M9 21H3v-6M21 3l-7 7M3 21l7-7"/></svg></button>
    <button type="button" class="icon-btn" id="btnHelp" title="Controls &amp; Shortcuts (?)" data-i18n-title="helpTitle">?</button>
    <button type="button" class="icon-btn active" id="btnInspector" title="Inspector Panel" data-i18n-title="inspectorTitle"><svg viewBox="0 0 24 24"><line x1="4" y1="6" x2="20" y2="6"/><line x1="4" y1="12" x2="20" y2="12"/><line x1="4" y1="18" x2="20" y2="18"/><circle cx="9" cy="6" r="2"/><circle cx="15" cy="12" r="2"/><circle cx="10" cy="18" r="2"/></svg></button>
  </div>
</div>

<div class="drawer hud-item" id="inspector">
  <div class="tab-bar">
    <button type="button" class="tab-btn active" data-tab="view" data-i18n="tabView">View</button>
    <button type="button" class="tab-btn" data-tab="file" data-i18n="tabFile">File</button>
  </div>

  <div class="tab-pane active" id="paneView">
    <div class="ctrl-row">
      <div class="ctrl-head"><label for="selQuality" data-i18n="surfApproxLbl">Surface approximation</label></div>
      <select id="selQuality">
        <option value="low" data-i18n="qualLow">Low</option>
        <option value="medium" data-i18n="qualMed">Medium</option>
        <option value="high" data-i18n="qualHigh" selected>High</option>
        <option value="ultra" data-i18n="qualUltra">Ultra</option>
      </select>
    </div>

    <div class="pads-row">
      {_dpad_html("cam", "padCam", "Camera", "⟲")}
      {_dpad_html("light", "padLight", "Light", "☀")}
    </div>

    {_slider_spin_html("rngZoom", "numZoom", "zoomLbl", "Zoom", 0, 100, 50, "%")}
    {_slider_spin_html("rngRotSpeed", "numRotSpeed", "rotSpeedLbl", "Rotation speed", 0, 100, 30)}
    {_slider_spin_html("rngRotAngle", "numRotAngle", "rotAngleLbl", "Rotation angle", 0, 180, 15, "°")}

    <div class="ctrl-row">
      <div class="ctrl-head"><label for="selMotion" data-i18n="motionSec">Motion</label></div>
      <select id="selMotion">
        <option value="off" data-i18n="mOff">Manual (Paused)</option>
        <option value="rock_25" data-i18n="mRock">Oscillate (±Angle)</option>
        <option value="turntable_360" data-i18n="m360">360° Turntable</option>
        <option value="orbit_pitch" data-i18n="mOrbit">360° Orbit + Pitch</option>
      </select>
    </div>

    {_slider_spin_html("rngRelief", "numRelief", "reliefLbl", "Relief amplifier", 0, 100, 50)}
    {_slider_spin_html("rngSmooth", "numSmooth", "smoothLbl", "Smoothing", 0, 100, 50)}

    <div class="chk-grid">
      <div class="toggle-row"><label for="chkInvert" data-i18n="invertLbl">Invert surface</label><input type="checkbox" id="chkInvert"></div>
      <div class="toggle-row" id="rowTexture"><label for="chkTexture" data-i18n="textureLbl">Texture</label><input type="checkbox" id="chkTexture" checked></div>
      <div class="toggle-row"><label for="chkBBox" data-i18n="bboxLbl">Draw bounding box</label><input type="checkbox" id="chkBBox"></div>
    </div>

    <div class="color-row">
      <label for="inpBgColor" data-i18n="bgColorLbl">Background</label>
      <div class="color-wrap"><span class="ctrl-val" id="valBgHex">#000000</span><input type="color" id="inpBgColor" value="#000000"></div>
    </div>

    <div class="btn-row-2">
      <button type="button" class="icon-btn" id="btnReload" data-i18n="reloadBtn">Reload</button>
      <button type="button" class="icon-btn" id="btnResetView" data-i18n="defaultViewBtn">Default view</button>
    </div>

    <details class="subsec" id="secShading">
      <summary data-i18n="shadingSec">Shading &amp; Lighting</summary>
      <div class="sub-body">
        <div class="mode-grid">{_MODES_HTML}</div>
        <div class="preset-grid">{_PRESETS_HTML}</div>
        <div class="toggle-row"><label for="chkPersp" data-i18n="perspLbl">Perspective Projection</label><input type="checkbox" id="chkPersp" checked></div>
        <div class="toggle-row" id="contourRow"><label for="chkContours" data-i18n="contoursLbl">Elevation Contours</label><input type="checkbox" id="chkContours" checked></div>
        <div class="sec-title"><span data-i18n="lightSec">Studio Lighting</span><button type="button" class="icon-btn" id="btnResetLight" data-i18n="resetLight" style="height:21px;padding:0 7px;font-size:10px;">Reset</button></div>
        {_LIGHT_SLIDERS_HTML}
      </div>
    </details>
  </div>

  <div class="tab-pane" id="paneFile">
    <div class="sec-title"><span data-i18n="exportSec">Export</span></div>
    <div class="radio-list">{_FILE_RADIOS_HTML}</div>
    <div class="ctrl-row">
      <div class="ctrl-head"><label for="selExportRes" data-i18n="saveResLbl">Save resolution</label></div>
      <select id="selExportRes">
        <option value="viewport" data-i18n="resViewport">Current viewport</option>
        <option value="640x480">640 × 480</option>
        <option value="1280x720" selected>1280 × 720 (HD)</option>
        <option value="1920x1080">1920 × 1080 (Full HD)</option>
        <option value="2560x1440">2560 × 1440 (2K)</option>
        <option value="3840x2160">3840 × 2160 (4K)</option>
      </select>
    </div>
    <button type="button" class="icon-btn primary" id="btnSaveExport" style="height:32px;width:100%;" data-i18n="saveBtn">Save…</button>

    <div class="sec-title" style="margin-top:8px;"><span data-i18n="prefsSec">Viewer</span></div>
    <div class="ctrl-row">
      <div class="ctrl-head"><label for="selLang" data-i18n="langLbl">Language</label></div>
      <select id="selLang" aria-label="Language" data-i18n-title="langTip"></select>
    </div>
    <button type="button" class="icon-btn" id="btnThemeFile" style="height:30px;width:100%;" data-i18n="themeTitle">Toggle Dark / Light Theme</button>
  </div>
</div>

<div class="depth-legend hud-item" id="depthLegend"><canvas class="legend-bar" id="legendCanvas" width="256" height="10"></canvas><div class="legend-labels"><span id="legLow" data-i18n="near">Near</span><span id="legHigh" data-i18n="far">Far</span></div></div>
<div class="dock hud-item" id="modeDock"><button type="button" class="icon-btn" id="btnPlay" title="Play / Pause Auto-Rotate (Space)" data-i18n-title="playTitle">Play</button><span class="dock-sep"></span><button type="button" class="icon-btn" id="btnHideHud" title="Hide HUD (H)" data-i18n="hudBtn" data-i18n-title="hudTitle">HUD</button></div>
<div class="footer-badge hud-item" id="footerBadge" data-i18n="footer">Exported with OpenFocus</div>
<div class="toast" id="toast"></div>
<div class="help-modal" id="helpModal"><div class="help-card"><div class="sec-title" style="margin:0;"><span data-i18n="helpHdr">3D Viewer Controls</span><button type="button" class="icon-btn" id="btnCloseHelp" data-i18n="closeBtn">Close</button></div><div class="help-grid">{_HELP_ROWS_HTML}</div></div></div>
<script>
(function(){{
"use strict";{common_js}{runtime_js}
</script>
</body>
</html>
"""
