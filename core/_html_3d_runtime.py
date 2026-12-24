"""UI controller, export actions, and boot runtime for the standalone HTML5 3D viewer."""
from __future__ import annotations

from core._html_3d_shaders import JS_3D_ENGINE

_JS_3D_CONTROLLER = r"""
const DATA = __PAYLOAD_JSON__;
const $ = (id) => document.getElementById(id);
const canvas = $("stage"), inspector = $("inspector"), toastEl = $("toast"), helpModal = $("helpModal"), depthLegend = $("depthLegend");

function showToast(msg){
  toastEl.textContent = msg; toastEl.classList.add("show");
  clearTimeout(showToast._t); showToast._t = setTimeout(() => toastEl.classList.remove("show"), 2400);
}
function hexToRgb01(hex){
  const m = /^#?([0-9a-f]{6})$/i.exec(String(hex || "").trim());
  if(!m) return [0, 0, 0];
  const v = parseInt(m[1], 16);
  return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
}
function reliefToSlider(r){ return Math.round(clampVal((Number(r) - 0.01) / 0.28, 0, 1) * 100); }
function sliderToRelief(v){ return 0.01 + (clampVal(Number(v), 0, 100) / 100) * 0.28; }
function zoomToSlider(z){
  const t = (Math.log(clampVal(Number(z), 0.25, 4.0)) - Math.log(0.25)) / (Math.log(4.0) - Math.log(0.25));
  return Math.round(clampVal(t, 0, 1) * 100);
}
function sliderToZoom(v){ return 0.25 * Math.pow(16.0, clampVal(Number(v), 0, 100) / 100); }

const root = document.documentElement;
let activeTheme = DATA.theme === "auto"
  ? (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark")
  : (DATA.theme === "light" ? "light" : "dark");
function applyTheme(theme){ activeTheme = theme; root.setAttribute("data-theme", theme); if(state.gl) scheduleDraw(); }

let i18n;
function t(k){ return i18n.t(k); }
function updateMetaLine(){
  const gw = state.activeW || DATA.gridW, gh = state.activeH || DATA.gridH;
  const parts = [`${gw}×${gh} ${t("gridWord")}`, `${((gw - 1) * (gh - 1) * 2).toLocaleString()} ${t("trisWord")}`];
  if(DATA.physicalZ) parts.push(`Z ${Math.abs(DATA.physicalZ[1] - DATA.physicalZ[0]).toFixed(1)} µm`);
  if(DATA.pixelSizeUm) parts.push(`${DATA.pixelSizeUm.toFixed(2)} µm/px`);
  $("metaLine").textContent = parts.join(" · ");
}
i18n = createViewerI18n(DATA, () => { updateMetaLine(); syncUI(); });

if(!DATA.showFooter) $("footerBadge").style.display = "none";
if(window.innerWidth < 760){ inspector.classList.add("collapsed"); $("btnInspector").classList.remove("active"); }
if(!DATA.hasTexture){
  ["textured", "textured_wireframe"].forEach((m) => { const b = document.querySelector(`[data-mode="${m}"]`); if(b) b.style.display = "none"; });
  $("rowTexture").style.display = "none";
}

const MODE_INDEX = {textured:0, shaded_clay:1, depth_color:2, wireframe:3, textured_wireframe:4};
const QUALITY_SCALE = {low:0.32, medium:0.55, high:0.78, ultra:1.0};
const initialYaw = DATA.yaw ?? -35, initialPitch = DATA.pitch ?? 42, initialZoom = DATA.zoom ?? 1.0;
const initialPanX = 2 * (DATA.pan?.[0] ?? 0), initialPanY = -2 * (DATA.pan?.[1] ?? 0);
const initialBg = /^#[0-9a-f]{6}$/i.test(DATA.bgColor || "") ? DATA.bgColor.toLowerCase() : "#000000";

const state = {
  gl:null, isWebGL2:false, hasDeriv:false, hasUint32:false,
  mode:DATA.mode||"textured", relief:DATA.relief ?? 0.15,
  smoothing:DATA.smoothing ?? 50, quality:DATA.surfaceQuality || "high",
  invert:Boolean(DATA.invertDepth), persp:true, contours:true, showBBox:Boolean(DATA.showBBox),
  bgColor:initialBg, bgRgb:hexToRgb01(initialBg), lightDrag:false,
  yaw:initialYaw, pitch:initialPitch, zoom:initialZoom, panX:initialPanX, panY:initialPanY,
  tYaw:initialYaw, tPitch:initialPitch, tZoom:initialZoom, tPanX:initialPanX, tPanY:initialPanY,
  motion:DATA.motion||"off", lastSavedMotion:(DATA.motion&&DATA.motion!=="off")?DATA.motion:"rock_25",
  rotSpeed:DATA.rotationSpeed ?? 30, rotAngle:DATA.rotationAngle ?? 15, motionT:0, lastTs:0,
  az:DATA.light.azimuth, el:DATA.light.elevation, key:DATA.light.key, fill:DATA.light.fill,
  ambient:DATA.light.ambient, specular:DATA.light.specular, shininess:DATA.light.shininess||24,
  interacting:false, recording:false, rafId:0,
  srcZ:null, srcValid:null, activeW:DATA.gridW, activeH:DATA.gridH,
  curVerts:null, curValid:null, curSmoothed:null, zTmp:null,
  batches:[], program:null, uniforms:{}, bboxProg:null, bboxU:{}, bboxVbo:null, texColor:null, texLut:null,
};
document.documentElement.style.setProperty("--bg", state.bgColor);
applyTheme(activeTheme);

const lutBytes = (() => {
  const hex = DATA.lutHex || "", out = new Uint8Array(256 * 4);
  for(let i = 0; i < 256; i++){
    const o = i * 6;
    out[i*4] = parseInt(hex.slice(o, o+2), 16) || 0; out[i*4+1] = parseInt(hex.slice(o+2, o+4), 16) || 0;
    out[i*4+2] = parseInt(hex.slice(o+4, o+6), 16) || 0; out[i*4+3] = 255;
  }
  return out;
})();

function drawLegend(){
  const ctx = $("legendCanvas").getContext("2d"), img = ctx.createImageData(256, 10);
  for(let y = 0; y < 10; y++){
    for(let x = 0; x < 256; x++){
      const di = (y * 256 + x) * 4, si = x * 4;
      img.data[di]=lutBytes[si]; img.data[di+1]=lutBytes[si+1]; img.data[di+2]=lutBytes[si+2]; img.data[di+3]=255;
    }
  }
  ctx.putImageData(img, 0, 0);
  if(DATA.physicalZ){
    const [z0, z1] = DATA.physicalZ;
    $("legLow").textContent = `${(state.invert ? z1 : z0).toFixed(1)} µm`;
    $("legHigh").textContent = `${(state.invert ? z0 : z1).toFixed(1)} µm`;
  } else {
    $("legLow").textContent = state.invert ? "1.0" : "0.0"; $("legHigh").textContent = state.invert ? "0.0" : "1.0";
  }
}
drawLegend();

const LIGHT_SLIDERS = [
  ["rngAz", "valAz", "az", 1, "°"], ["rngEl", "valEl", "el", 1, "°"],
  ["rngKey", "valKey", "key", 100, "%"], ["rngAmb", "valAmb", "ambient", 100, "%"],
  ["rngSpec", "valSpec", "specular", 100, "%"],
];

function syncUI(){
  document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
  depthLegend.classList.toggle("visible", state.mode === "depth_color");
  $("contourRow").style.display = state.mode === "depth_color" ? "flex" : "none";
  $("selQuality").value = state.quality;
  $("rngZoom").value = $("numZoom").value = String(zoomToSlider(state.tZoom));
  $("rngRotSpeed").value = $("numRotSpeed").value = String(Math.round(state.rotSpeed));
  $("rngRotAngle").value = $("numRotAngle").value = String(Math.round(state.rotAngle));
  $("rngRelief").value = $("numRelief").value = String(reliefToSlider(state.relief));
  $("rngSmooth").value = $("numSmooth").value = String(Math.round(state.smoothing));
  $("chkInvert").checked = state.invert;
  $("chkTexture").checked = state.mode === "textured" || state.mode === "textured_wireframe";
  $("chkBBox").checked = state.showBBox;
  $("chkPersp").checked = state.persp;
  $("chkContours").checked = state.contours;
  $("inpBgColor").value = state.bgColor;
  $("valBgHex").textContent = state.bgColor.toUpperCase();
  $("selMotion").value = state.motion;
  LIGHT_SLIDERS.forEach(([rId, vId, prop, mul, unit]) => {
    const val = Math.round(state[prop] * mul);
    $(rId).value = String(val); $(vId).textContent = `${val}${unit}`;
  });
  $("btnPlay").classList.toggle("active", state.motion !== "off");
  $("btnPlay").textContent = t(state.motion !== "off" ? "pause" : "play");
  $("btnLightDrag").classList.toggle("active", state.lightDrag);
  canvas.classList.toggle("lightdrag", state.lightDrag);
}

function loadImage(src){
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error("Failed to decode embedded asset"));
    im.src = src;
  });
}

function render2DFallback(texImg){
  const dpr = Math.min(window.devicePixelRatio || 1, 2), w = Math.max(1, window.innerWidth), h = Math.max(1, window.innerHeight);
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.fillStyle = state.bgColor; ctx.fillRect(0, 0, w, h);
  const s = Math.min((w * 0.8) / texImg.width, (h * 0.72) / texImg.height), dw = texImg.width * s, dh = texImg.height * s;
  ctx.drawImage(texImg, (w - dw) * 0.5, (h - dh) * 0.5, dw, dh);
  showToast(t("toastNoGl"));
}

function drawFrame(){
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(1, Math.round(window.innerWidth * dpr)), ch = Math.max(1, Math.round(window.innerHeight * dpr));
  if(canvas.width !== cw || canvas.height !== ch){ canvas.width = cw; canvas.height = ch; }
  drawScene(cw, ch);
}

function tick(ts){
  state.rafId = 0;
  const cont = state.lastTs !== 0, dt = cont ? Math.min(0.05, (ts - state.lastTs) / 1000.0) : 0.016;
  state.lastTs = ts;
  if(cont && state.motion !== "off" && !state.interacting && state.rotSpeed > 0){
    const spd = state.rotSpeed / 30.0;
    state.motionT += dt * spd;
    if(state.motion === "turntable_360"){
      state.tYaw += dt * 28.0 * spd; state.yaw = state.tYaw;
    } else if(state.motion === "rock_25"){
      state.tYaw = initialYaw + Math.sin(state.motionT * 1.4) * state.rotAngle;
      state.yaw = state.tYaw;
    } else if(state.motion === "orbit_pitch"){
      state.tYaw += dt * 26.0 * spd;
      const p = initialPitch + Math.sin(state.motionT * 1.1) * Math.min(30, state.rotAngle * 0.6);
      state.tPitch = Math.abs(initialPitch) <= 85 ? clampVal(p, -85, 85) : p;
      state.yaw = state.tYaw; state.pitch = state.tPitch;
    }
  }
  const damp = 1.0 - Math.exp(-16.0 * dt);
  state.yaw += (state.tYaw - state.yaw) * damp; state.pitch += (state.tPitch - state.pitch) * damp;
  state.zoom += (state.tZoom - state.zoom) * damp; state.panX += (state.tPanX - state.panX) * damp; state.panY += (state.tPanY - state.panY) * damp;
  drawFrame();
  const settled = Math.abs(state.tYaw - state.yaw) < 0.01 && Math.abs(state.tPitch - state.pitch) < 0.01
    && Math.abs(state.tZoom - state.zoom) < 0.0005 && Math.abs(state.tPanX - state.panX) < 0.0005 && Math.abs(state.tPanY - state.panY) < 0.0005;
  if((state.motion !== "off" && state.rotSpeed > 0) || state.interacting || !settled) state.rafId = requestAnimationFrame(tick);
  else state.lastTs = 0;
}
function scheduleDraw(){ if(!state.rafId && state.gl) state.rafId = requestAnimationFrame(tick); }

const PRESETS = { iso:[-35,42,1.0], top:[0,0,1.05], front:[0,78,1.05], side:[90,78,1.05] };
function setPreset(name){
  const p = PRESETS[name];
  if(p){ state.tPanX = state.tPanY = 0; [state.tYaw, state.tPitch, state.tZoom] = p; syncUI(); scheduleDraw(); }
}

function parseExportResolution(){
  const val = $("selExportRes").value;
  if(val === "viewport") return [canvas.width || 1280, canvas.height || 720];
  const parts = val.split("x").map(Number);
  return (parts.length === 2 && parts[0] > 0 && parts[1] > 0) ? parts : [1280, 720];
}
function downloadBlob(blob, filename){
  const url = URL.createObjectURL(blob), a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
function exportSnapshotAtRes(w, h){
  const prevW = canvas.width, prevH = canvas.height;
  canvas.width = w; canvas.height = h; drawScene(w, h);
  const dataUrl = canvas.toDataURL("image/png");
  canvas.width = prevW; canvas.height = prevH; drawFrame();
  const a = document.createElement("a"); a.href = dataUrl; a.download = `openfocus_3d_${w}x${h}.png`; a.click();
  showToast(t("toastSnap"));
}
function exportStereoAtRes(w, h){
  const halfW = Math.max(64, Math.floor(w / 2)), prevW = canvas.width, prevH = canvas.height;
  const out = document.createElement("canvas"); out.width = halfW * 2; out.height = h;
  const octx = out.getContext("2d");
  canvas.width = halfW; canvas.height = h;
  drawScene(halfW, h, state.yaw - 2.6); octx.drawImage(canvas, 0, 0);
  drawScene(halfW, h, state.yaw + 2.6); octx.drawImage(canvas, halfW, 0);
  canvas.width = prevW; canvas.height = prevH; drawFrame();
  const a = document.createElement("a"); a.href = out.toDataURL("image/png"); a.download = `openfocus_3d_stereo_${halfW * 2}x${h}.png`; a.click();
  showToast(t("toastStereo"));
}
function exportVideoAtRes(w, h){
  if(state.recording){ showToast(t("toastRecBusy")); return; }
  if(!canvas.captureStream || typeof MediaRecorder === "undefined"){ showToast(t("toastNoVideo")); return; }
  const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((m) => MediaRecorder.isTypeSupported(m));
  if(!mime){ showToast(t("toastNoVideo")); return; }
  state.recording = true; const btn = $("btnSaveExport"); btn.disabled = true; showToast(t("toastRecStart"));
  const prevW = canvas.width, prevH = canvas.height, prevMotion = state.motion;
  canvas.width = w; canvas.height = h;
  const stream = canvas.captureStream(30), chunks = [];
  const rec = new MediaRecorder(stream, {mimeType:mime, videoBitsPerSecond:6_000_000});
  rec.ondataavailable = (e) => { if(e.data && e.data.size > 0) chunks.push(e.data); };
  rec.onstop = () => {
    state.recording = false; btn.disabled = false; state.motion = prevMotion;
    canvas.width = prevW; canvas.height = prevH; drawFrame();
    downloadBlob(new Blob(chunks, {type:mime}), `openfocus_3d_${w}x${h}.webm`);
    showToast(t("toastVideoDone"));
  };
  rec.start();
  const totalFrames = 90, baseYaw = state.yaw; let f = 0;
  function step(){
    const u = f / totalFrames;
    const yaw = (prevMotion === "rock_25" || state.rotAngle < 180)
      ? baseYaw + Math.sin(u * Math.PI * 2) * Math.max(10, state.rotAngle) : baseYaw + u * 360.0;
    drawScene(w, h, yaw); f++;
    if(f < totalFrames) setTimeout(step, 33); else rec.stop();
  }
  step();
}
function exportObjMesh(){
  if(!state.curVerts || !state.curValid) return;
  const W = state.activeW, H = state.activeH, V = state.curVerts, valid = state.curValid;
  const idxMap = new Int32Array(W * H).fill(-1), lines = ["# Exported with OpenFocus Interactive 3D Viewer"];
  let vIdx = 1;
  for(let i = 0; i < W * H; i++){
    if(!valid[i]) continue;
    idxMap[i] = vIdx++;
    const o = i * 8, z = ((state.invert ? 1.0 - V[o+4] : V[o+4]) - 0.5) * 2.0 * state.relief;
    lines.push(`v ${V[o].toFixed(5)} ${V[o+1].toFixed(5)} ${z.toFixed(5)}`);
  }
  for(let r = 0; r < H - 1; r++){
    for(let c = 0; c < W - 1; c++){
      const a = r * W + c, b = a + 1, d = a + W, e = d + 1;
      if(idxMap[a] > 0 && idxMap[b] > 0 && idxMap[d] > 0 && idxMap[e] > 0){
        lines.push(`f ${idxMap[a]} ${idxMap[d]} ${idxMap[b]}`);
        lines.push(`f ${idxMap[b]} ${idxMap[d]} ${idxMap[e]}`);
      }
    }
  }
  downloadBlob(new Blob([lines.join("\n")], {type:"text/plain"}), "openfocus_3d_mesh.obj");
  showToast(t("toastMesh"));
}
function exportStlMesh(){
  if(!state.curVerts || !state.curValid) return;
  const W = state.activeW, H = state.activeH, V = state.curVerts, valid = state.curValid;
  let triCount = 0;
  for(let r = 0; r < H - 1; r++) for(let c = 0; c < W - 1; c++){
    const a = r * W + c; if(valid[a] && valid[a+1] && valid[a+W] && valid[a+W+1]) triCount += 2;
  }
  const buf = new ArrayBuffer(84 + triCount * 50), dv = new DataView(buf);
  dv.setUint32(80, triCount, true); let off = 84;
  const pt = (i) => { const o = i * 8; return [V[o], V[o+1], ((state.invert ? 1.0 - V[o+4] : V[o+4]) - 0.5) * 2.0 * state.relief]; };
  function writeTri(p0, p1, p2){
    const ux=p1[0]-p0[0], uy=p1[1]-p0[1], uz=p1[2]-p0[2], vx=p2[0]-p0[0], vy=p2[1]-p0[1], vz=p2[2]-p0[2];
    const nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx, len=Math.hypot(nx,ny,nz)||1.0;
    dv.setFloat32(off,nx/len,true); dv.setFloat32(off+4,ny/len,true); dv.setFloat32(off+8,nz/len,true);
    dv.setFloat32(off+12,p0[0],true); dv.setFloat32(off+16,p0[1],true); dv.setFloat32(off+20,p0[2],true);
    dv.setFloat32(off+24,p1[0],true); dv.setFloat32(off+28,p1[1],true); dv.setFloat32(off+32,p1[2],true);
    dv.setFloat32(off+36,p2[0],true); dv.setFloat32(off+40,p2[1],true); dv.setFloat32(off+44,p2[2],true);
    dv.setUint16(off+48,0,true); off += 50;
  }
  for(let r = 0; r < H - 1; r++) for(let c = 0; c < W - 1; c++){
    const a = r * W + c, b = a + 1, d = a + W, e = d + 1;
    if(valid[a] && valid[b] && valid[d] && valid[e]){
      const pa = pt(a), pb = pt(b), pd = pt(d), pe = pt(e);
      writeTri(pa, pd, pb); writeTri(pb, pd, pe);
    }
  }
  downloadBlob(new Blob([buf], {type:"application/octet-stream"}), "openfocus_3d_mesh.stl");
  showToast(t("toastMesh"));
}

const pointers = new Map();
let lastPinchDist = 0, lastCenter = null;
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
canvas.addEventListener("pointerdown", (e) => {
  canvas.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, {x:e.clientX, y:e.clientY, btn:e.button});
  state.interacting = true; canvas.classList.add("dragging");
  if(pointers.size === 2){
    const pts = Array.from(pointers.values());
    lastPinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
    lastCenter = {x:(pts[0].x + pts[1].x) * 0.5, y:(pts[0].y + pts[1].y) * 0.5};
  }
});
canvas.addEventListener("pointermove", (e) => {
  const prev = pointers.get(e.pointerId); if(!prev) return;
  const dx = e.clientX - prev.x, dy = e.clientY - prev.y; prev.x = e.clientX; prev.y = e.clientY;
  if(pointers.size === 1){
    if(state.lightDrag || e.altKey){
      state.az = (state.az + dx * 0.6 + 360) % 360; state.el = clampVal(state.el - dy * 0.45, 5, 90); syncUI(); scheduleDraw();
    } else if(prev.btn === 2 || prev.btn === 1 || e.shiftKey){
      const sc = 2.0 / Math.max(1, Math.min(window.innerWidth, window.innerHeight));
      state.tPanX += dx * sc; state.tPanY -= dy * sc; scheduleDraw();
    } else {
      state.tYaw += dx * 0.48;
      state.tPitch = clampVal(state.tPitch + dy * 0.48, Math.min(-89, state.tPitch), Math.max(89, state.tPitch));
      scheduleDraw();
    }
  } else if(pointers.size === 2){
    const pts = Array.from(pointers.values()), dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
    const center = {x:(pts[0].x + pts[1].x) * 0.5, y:(pts[0].y + pts[1].y) * 0.5};
    if(lastPinchDist > 4 && dist > 4) state.tZoom = clampVal(state.tZoom * (dist / lastPinchDist), 0.25, 4.0);
    if(lastCenter){
      const sc = 2.0 / Math.max(1, Math.min(window.innerWidth, window.innerHeight));
      state.tPanX += (center.x - lastCenter.x) * sc; state.tPanY -= (center.y - lastCenter.y) * sc;
    }
    lastPinchDist = dist; lastCenter = center; syncUI(); scheduleDraw();
  }
});
function endPointer(e){
  pointers.delete(e.pointerId);
  if(pointers.size === 0){ state.interacting = false; canvas.classList.remove("dragging"); lastPinchDist = 0; lastCenter = null; scheduleDraw(); }
}
canvas.addEventListener("pointerup", endPointer);
canvas.addEventListener("pointercancel", endPointer);
canvas.addEventListener("wheel", (e) => {
  e.preventDefault(); state.tZoom = clampVal(state.tZoom * (e.deltaY < 0 ? 1.12 : 1.0 / 1.12), 0.25, 4.0); syncUI(); scheduleDraw();
}, {passive:false});

function resetView(){
  state.yaw = state.tYaw = initialYaw; state.pitch = state.tPitch = initialPitch;
  state.zoom = state.tZoom = initialZoom; state.panX = state.tPanX = initialPanX;
  state.panY = state.tPanY = initialPanY; state.motionT = 0; state.lastTs = 0;
  syncUI(); scheduleDraw();
}
function reloadAll(){
  state.mode = DATA.mode || "textured"; state.relief = DATA.relief ?? 0.15;
  state.smoothing = DATA.smoothing ?? 50; state.quality = DATA.surfaceQuality || "high";
  state.invert = Boolean(DATA.invertDepth); state.showBBox = Boolean(DATA.showBBox);
  state.bgColor = initialBg; state.bgRgb = hexToRgb01(initialBg);
  document.documentElement.style.setProperty("--bg", state.bgColor);
  state.motion = DATA.motion || "off"; state.rotSpeed = DATA.rotationSpeed ?? 30; state.rotAngle = DATA.rotationAngle ?? 15;
  Object.assign(state, {az:DATA.light.azimuth, el:DATA.light.elevation, key:DATA.light.key, fill:DATA.light.fill, ambient:DATA.light.ambient, specular:DATA.light.specular});
  resetView(); drawLegend(); rebuildMesh(true);
}
canvas.addEventListener("dblclick", resetView);

document.querySelectorAll(".tab-btn").forEach((btn) => btn.addEventListener("click", () => {
  const tab = btn.dataset.tab;
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("paneView").classList.toggle("active", tab === "view"); $("paneFile").classList.toggle("active", tab === "file");
}));
function bindPair(rngId, numId, onVal){
  const r = $(rngId), n = $(numId);
  const apply = (raw) => { const v = clampVal(Math.round(Number(raw) || 0), Number(r.min), Number(r.max)); r.value = n.value = String(v); onVal(v); };
  r.addEventListener("input", (e) => apply(e.target.value)); n.addEventListener("change", (e) => apply(e.target.value));
}
bindPair("rngZoom", "numZoom", (v) => { state.tZoom = sliderToZoom(v); scheduleDraw(); });
bindPair("rngRotSpeed", "numRotSpeed", (v) => { state.rotSpeed = v; scheduleDraw(); });
bindPair("rngRotAngle", "numRotAngle", (v) => { state.rotAngle = v; scheduleDraw(); });
bindPair("rngRelief", "numRelief", (v) => { state.relief = sliderToRelief(v); scheduleDraw(); });
let smoothTimer = 0;
bindPair("rngSmooth", "numSmooth", (v) => {
  state.smoothing = v; if(!smoothTimer){ smoothTimer = requestAnimationFrame(() => { smoothTimer = 0; rebuildMesh(false); }); }
});

$("selQuality").addEventListener("change", (e) => { state.quality = e.target.value; rebuildMesh(true); });
$("selMotion").addEventListener("change", (e) => { state.motion = e.target.value; if(state.motion !== "off") state.lastSavedMotion = state.motion; syncUI(); scheduleDraw(); });
document.querySelectorAll("[data-pad]").forEach((btn) => btn.addEventListener("click", () => {
  const pad = btn.dataset.pad, dir = btn.dataset.dir;
  if(pad === "cam"){
    if(dir === "left") state.tYaw -= 12; else if(dir === "right") state.tYaw += 12;
    else if(dir === "up") state.tPitch = clampVal(state.tPitch - 10, -89, 89);
    else if(dir === "down") state.tPitch = clampVal(state.tPitch + 10, -89, 89);
    else { resetView(); return; }
    scheduleDraw();
  } else {
    if(dir === "left") state.az = (state.az - 15 + 360) % 360; else if(dir === "right") state.az = (state.az + 15) % 360;
    else if(dir === "up") state.el = clampVal(state.el + 10, 5, 90); else if(dir === "down") state.el = clampVal(state.el - 10, 5, 90);
    else { state.az = DATA.light.azimuth; state.el = DATA.light.elevation; }
    syncUI(); scheduleDraw();
  }
}));
document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => { state.mode = b.dataset.mode; syncUI(); scheduleDraw(); }));
document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", () => setPreset(b.dataset.preset)));
LIGHT_SLIDERS.forEach(([rId, , prop, mul]) => $(rId).addEventListener("input", (e) => { state[prop] = Number(e.target.value) / mul; syncUI(); scheduleDraw(); }));
$("chkInvert").addEventListener("change", (e) => { state.invert = e.target.checked; drawLegend(); scheduleDraw(); });
$("chkTexture").addEventListener("change", (e) => { state.mode = e.target.checked ? (DATA.hasTexture ? "textured" : "shaded_clay") : "shaded_clay"; syncUI(); scheduleDraw(); });
$("chkBBox").addEventListener("change", (e) => { state.showBBox = e.target.checked; scheduleDraw(); });
$("chkPersp").addEventListener("change", (e) => { state.persp = e.target.checked; scheduleDraw(); });
$("chkContours").addEventListener("change", (e) => { state.contours = e.target.checked; scheduleDraw(); });
$("inpBgColor").addEventListener("input", (e) => {
  state.bgColor = e.target.value.toLowerCase(); state.bgRgb = hexToRgb01(state.bgColor);
  $("valBgHex").textContent = state.bgColor.toUpperCase();
  document.documentElement.style.setProperty("--bg", state.bgColor); scheduleDraw();
});
$("btnSaveExport").addEventListener("click", () => {
  if(!state.gl){ showToast(t("toastNoSnap")); return; }
  const sel = document.querySelector('input[name="exportKind"]:checked'), kind = sel ? sel.value : "snapshot";
  const [w, h] = parseExportResolution();
  if(kind === "snapshot") exportSnapshotAtRes(w, h); else if(kind === "stereo") exportStereoAtRes(w, h);
  else if(kind === "video") exportVideoAtRes(w, h); else if(kind === "obj") exportObjMesh(); else if(kind === "stl") exportStlMesh();
});
[
  ["btnResetLight", () => { Object.assign(state, {az:DATA.light.azimuth, el:DATA.light.elevation, key:DATA.light.key, fill:DATA.light.fill, ambient:DATA.light.ambient, specular:DATA.light.specular}); syncUI(); scheduleDraw(); }],
  ["btnResetView", resetView], ["btnReload", reloadAll],
  ["btnPlay", () => { state.motion = state.motion === "off" ? state.lastSavedMotion : "off"; syncUI(); scheduleDraw(); }],
  ["btnLightDrag", () => { state.lightDrag = !state.lightDrag; syncUI(); }],
  ["btnTheme", () => applyTheme(activeTheme === "dark" ? "light" : "dark")],
  ["btnThemeFile", () => applyTheme(activeTheme === "dark" ? "light" : "dark")],
  ["btnInspector", () => $("btnInspector").classList.toggle("active", !inspector.classList.toggle("collapsed"))],
  ["btnHideHud", () => { document.body.classList.toggle("hud-hidden"); showToast(t("hudTitle")); }],
  ["btnFullscreen", () => !document.fullscreenElement ? document.documentElement.requestFullscreen?.() : document.exitFullscreen?.()],
  ["btnSnapshot", () => { if(!state.gl){ showToast(t("toastNoSnap")); return; } exportSnapshotAtRes(canvas.width || 1280, canvas.height || 720); }],
  ["btnHelp", () => helpModal.classList.add("open")], ["btnCloseHelp", () => helpModal.classList.remove("open")],
].forEach(([id, fn]) => $(id).addEventListener("click", fn));
helpModal.addEventListener("click", (e) => { if(e.target === helpModal) helpModal.classList.remove("open"); });

const KEY_ACTIONS = {
  r: () => resetView(), h: () => document.body.classList.toggle("hud-hidden"),
  f: () => $("btnFullscreen").click(), s: () => $("btnSnapshot").click(), t: () => $("btnTheme").click(),
  "?": () => helpModal.classList.toggle("open"), "1": () => setPreset("iso"), "2": () => setPreset("top"),
  "3": () => setPreset("front"), "4": () => setPreset("side"),
};
window.addEventListener("keydown", (e) => {
  if(e.target && (e.target.tagName === "INPUT" || e.target.tagName === "SELECT")) return;
  if(e.key === " "){ e.preventDefault(); $("btnPlay").click(); }
  else if(e.key === "Escape") helpModal.classList.remove("open");
  else if(KEY_ACTIONS[e.key.toLowerCase()]) KEY_ACTIONS[e.key.toLowerCase()]();
});
window.addEventListener("resize", () => scheduleDraw());

i18n.initLangSelect();
i18n.applyLang(i18n.getLang());

async function init(){
  i18n.applyLang(i18n.getLang());
  const [hImg, tImg] = await Promise.all([loadImage(DATA.heightUri), loadImage(DATA.textureUri)]);
  const src = decodeSourceHeight(hImg); state.srcZ = src.z01; state.srcValid = src.valid;
  const ctxOpts = {antialias:true, alpha:false, preserveDrawingBuffer:true, powerPreference:"high-performance"};
  let gl = canvas.getContext("webgl2", ctxOpts); const isWebGL2 = Boolean(gl);
  if(!gl) gl = canvas.getContext("webgl", ctxOpts) || canvas.getContext("experimental-webgl", ctxOpts);
  if(!gl){ render2DFallback(tImg); return; }
  state.gl = gl; state.isWebGL2 = isWebGL2;
  state.hasUint32 = isWebGL2 || Boolean(gl.getExtension("OES_element_index_uint"));
  state.hasDeriv = isWebGL2 || Boolean(gl.getExtension("OES_standard_derivatives"));
  const prog = buildProgram(gl, isWebGL2, state.hasDeriv); state.program = prog; gl.useProgram(prog);
  ["a_xy","a_uv","a_zga"].forEach((n) => { state.uniforms[n] = gl.getAttribLocation(prog, n); });
  ["rot","relief","invert","persp","zoom","pan","aspect","tex","lut","mode","gridDims",
   "lightDir","fillDir","lightP","shininess","accent","wireCol","contours"].forEach((n) => {
    state.uniforms[n] = gl.getUniformLocation(prog, "u_" + n);
  });
  state.bboxProg = buildBBoxProgram(gl, isWebGL2);
  state.bboxU.a_pos = gl.getAttribLocation(state.bboxProg, "a_pos");
  ["rot","relief","persp","zoom","pan","aspect","col"].forEach((n) => { state.bboxU[n] = gl.getUniformLocation(state.bboxProg, "u_" + n); });
  state.bboxVbo = createBBoxVbo(gl);
  state.texColor = createTexture2D(gl, tImg); state.texLut = createTexture2D(gl, lutBytes, 256, 1);
  gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LESS);
  rebuildMesh(true); syncUI();
}
init().catch((err) => showToast(String(err && err.message ? err.message : err)));
})();
"""

JS_3D_RUNTIME = _JS_3D_CONTROLLER.replace("function render2DFallback", JS_3D_ENGINE + "\nfunction render2DFallback", 1)
