"""WebGL / WebGL2 shaders, real-time smoothing, and geometry rendering JS for HTML5 3D viewer."""
from __future__ import annotations

JS_3D_ENGINE = r"""
function boxBlurH(src, dst, valid, W, H, rad){
  for(let r = 0; r < H; r++){
    const row = r * W;
    let sum = 0.0, cnt = 0;
    const end0 = Math.min(W - 1, rad);
    for(let c = 0; c <= end0; c++){
      if(valid[row + c]){ sum += src[row + c]; cnt++; }
    }
    for(let c = 0; c < W; c++){
      const idx = row + c;
      dst[idx] = (valid[idx] && cnt > 0) ? (sum / cnt) : src[idx];
      const outC = c - rad, inC = c + rad + 1;
      if(outC >= 0 && valid[row + outC]){ sum -= src[row + outC]; cnt--; }
      if(inC < W && valid[row + inC]){ sum += src[row + inC]; cnt++; }
    }
  }
}

function boxBlurV(src, dst, valid, W, H, rad){
  for(let c = 0; c < W; c++){
    let sum = 0.0, cnt = 0;
    const end0 = Math.min(H - 1, rad);
    for(let r = 0; r <= end0; r++){
      const idx = r * W + c;
      if(valid[idx]){ sum += src[idx]; cnt++; }
    }
    for(let r = 0; r < H; r++){
      const idx = r * W + c;
      dst[idx] = (valid[idx] && cnt > 0) ? (sum / cnt) : src[idx];
      const outR = r - rad, inR = r + rad + 1;
      if(outR >= 0 && valid[outR * W + c]){ sum -= src[outR * W + c]; cnt--; }
      if(inR < H && valid[inR * W + c]){ sum += src[inR * W + c]; cnt++; }
    }
  }
}

function smoothHeightGrid(zIn, valid, W, H, smoothing, outBuf, tmpBuf){
  const n = W * H;
  const out = (outBuf && outBuf.length === n) ? outBuf : new Float32Array(n);
  out.set(zIn);
  const s = clampVal(Number(smoothing), 0, 100) / 100.0;
  if(s <= 0.001) return out;
  const maxDim = Math.max(W, H);
  const sigma = maxDim * (0.004 + 0.056 * Math.pow(s, 1.35));
  const rad = Math.max(1, Math.min(Math.floor(maxDim * 0.12), Math.round(sigma)));
  const tmp = (tmpBuf && tmpBuf.length === n) ? tmpBuf : new Float32Array(n);
  for(let pass = 0; pass < 3; pass++){
    boxBlurH(out, tmp, valid, W, H, rad);
    boxBlurV(tmp, out, valid, W, H, rad);
  }
  return out;
}

function resampleGrid(srcZ, srcV, srcW, srcH, scale){
  const W = Math.max(24, Math.min(srcW, Math.round(srcW * scale)));
  const H = Math.max(24, Math.min(srcH, Math.round(srcH * scale)));
  if(W === srcW && H === srcH) return {z:srcZ, valid:srcV, W, H};
  const z = new Float32Array(W * H), valid = new Uint8Array(W * H);
  for(let r = 0; r < H; r++){
    const fy = (r / Math.max(1, H - 1)) * (srcH - 1);
    const y0 = Math.floor(fy), y1 = Math.min(srcH - 1, y0 + 1), wy = fy - y0;
    for(let c = 0; c < W; c++){
      const fx = (c / Math.max(1, W - 1)) * (srcW - 1);
      const x0 = Math.floor(fx), x1 = Math.min(srcW - 1, x0 + 1), wx = fx - x0;
      const i00 = y0 * srcW + x0, i10 = y0 * srcW + x1, i01 = y1 * srcW + x0, i11 = y1 * srcW + x1;
      let sum = 0.0, wsum = 0.0;
      const add = (idx, w) => { if(srcV[idx]){ sum += srcZ[idx] * w; wsum += w; } };
      add(i00, (1 - wx) * (1 - wy)); add(i10, wx * (1 - wy)); add(i01, (1 - wx) * wy); add(i11, wx * wy);
      const dst = r * W + c;
      if(wsum >= 0.45){ z[dst] = sum / wsum; valid[dst] = 1; }
    }
  }
  return {z, valid, W, H};
}

function decodeSourceHeight(img){
  const W = DATA.gridW, H = DATA.gridH, off = document.createElement("canvas");
  off.width = W; off.height = H;
  const ctx = off.getContext("2d", {willReadFrequently:true});
  ctx.drawImage(img, 0, 0, W, H);
  const px = ctx.getImageData(0, 0, W, H).data, n = W * H;
  const z01 = new Float32Array(n), valid = new Uint8Array(n);
  for(let i = 0; i < n; i++){
    const o = i * 4;
    if(px[o+2] >= 128){ const q = (px[o] << 8) | px[o+1]; z01[i] = q > 0 ? (q - 1) / 65534.0 : 0.0; valid[i] = 1; }
  }
  return {z01, valid, W, H};
}

function buildVertices(zRaw, valid, W, H, smoothing, vertsBuf, smBuf, tmpBuf){
  const sm = smoothHeightGrid(zRaw, valid, W, H, smoothing, smBuf, tmpBuf);
  const n = W * H;
  const dx = (2.0 * DATA.halfW) / Math.max(1, W - 1), dy = (2.0 * DATA.halfH) / Math.max(1, H - 1);
  const verts = (vertsBuf && vertsBuf.length === n * 8) ? vertsBuf : new Float32Array(n * 8);
  for(let r = 0; r < H; r++){
    const y = DATA.halfH - r * dy, v = r / Math.max(1, H - 1);
    for(let c = 0; c < W; c++){
      const idx = r * W + c, x = -DATA.halfW + c * dx, u = c / Math.max(1, W - 1);
      let gx = 0.0, gy = 0.0, ao = 1.0;
      if(valid[idx]){
        const l = c > 0 && valid[idx-1] ? sm[idx-1] : sm[idx], rr = c + 1 < W && valid[idx+1] ? sm[idx+1] : sm[idx];
        const up = r > 0 && valid[idx-W] ? sm[idx-W] : sm[idx], dn = r + 1 < H && valid[idx+W] ? sm[idx+W] : sm[idx];
        gx = (rr - l) / (((c > 0 && valid[idx-1] ? 1 : 0) + (c + 1 < W && valid[idx+1] ? 1 : 0) || 1) * dx);
        gy = (up - dn) / (((r > 0 && valid[idx-W] ? 1 : 0) + (r + 1 < H && valid[idx+W] ? 1 : 0) || 1) * dy);
        ao = clampVal(1.0 - Math.max(0.0, 0.25 * (l + rr + up + dn) - sm[idx]) * 6.0, 0.78, 1.0);
      }
      const o = idx * 8;
      verts[o]=x; verts[o+1]=y; verts[o+2]=u; verts[o+3]=v;
      verts[o+4]=sm[idx]; verts[o+5]=gx; verts[o+6]=gy; verts[o+7]=ao;
    }
  }
  return {verts, sm};
}

function createShader(gl, type, src){
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src); gl.compileShader(sh);
  if(!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) || "Shader compile error");
  return sh;
}

function buildProgram(gl, isWebGL2, hasDeriv){
  const vHead = isWebGL2 ? "#version 300 es\n#define IN in\n#define OUT out\n" : "#define IN attribute\n#define OUT varying\n";
  const fHead = isWebGL2
    ? "#version 300 es\nprecision highp float;\n#define VARY in\n#define TEX2D texture\n#define HAS_DERIV 1\nout vec4 outColor;\n#define FRAG_OUT outColor\n"
    : (hasDeriv ? "#extension GL_OES_standard_derivatives : enable\n#define HAS_DERIV 1\n" : "#define HAS_DERIV 0\n")
      + "precision highp float;\n#define VARY varying\n#define TEX2D texture2D\n#define FRAG_OUT gl_FragColor\n";
  const vsSrc = vHead + `
IN vec2 a_xy; IN vec2 a_uv; IN vec4 a_zga;
uniform mat3 u_rot; uniform float u_relief, u_invert, u_persp, u_zoom; uniform vec2 u_pan, u_aspect;
OUT vec2 v_uv; OUT vec3 v_norm; OUT float v_z01, v_ao; OUT vec3 v_posV;
void main(){
  float z01 = mix(a_zga.x, 1.0 - a_zga.x, u_invert), flip = mix(1.0, -1.0, u_invert);
  vec3 p = u_rot * vec3(a_xy, (z01 - 0.5) * 2.0 * u_relief);
  v_norm = u_rot * normalize(vec3(-a_zga.y * 2.0 * u_relief * flip, -a_zga.z * 2.0 * u_relief * flip, 1.0));
  v_uv = a_uv; v_z01 = z01; v_ao = a_zga.w; v_posV = p;
  float denom = max(0.28, 1.0 - p.z * u_persp), s = u_zoom / 1.22;
  gl_Position = vec4(vec2(p.x / denom * s + u_pan.x, p.y / denom * s + u_pan.y) / u_aspect, -p.z * 0.35, 1.0);
}`;
  const fsSrc = fHead + `
uniform sampler2D u_tex, u_lut; uniform int u_mode; uniform vec2 u_gridDims;
uniform vec3 u_lightDir, u_fillDir, u_accent, u_wireCol; uniform vec4 u_lightP; uniform float u_shininess, u_contours;
VARY vec2 v_uv; VARY vec3 v_norm; VARY float v_z01, v_ao; VARY vec3 v_posV;
void main(){
  vec3 N = normalize(v_norm); if(N.z < 0.0) N = -N;
  vec3 V = normalize(vec3(0.0, 0.0, 1.0) - v_posV * 0.15), L1 = normalize(u_lightDir), L2 = normalize(u_fillDir);
  float ndl = max(dot(N, L1), 0.0), ndl2 = max(dot(N, L2), 0.0);
  float wrap = dot(N, L1) * 0.5 + 0.5;
  float halfSpec = pow(max(dot(N, normalize(L1 + V)), 0.0), max(2.0, u_shininess));
  vec3 baseCol;
  float shade, spec;
  if(u_mode == 0 || u_mode == 4){
    baseCol = TEX2D(u_tex, v_uv).rgb;
    float keyScale = u_lightP.x / 0.75;
    float ambScale = 0.78 + 0.16 * clamp(u_lightP.z / 0.35, 0.0, 1.4);
    float aoSoft = mix(1.0, v_ao, 0.45);
    shade = (ambScale + 0.22 * wrap * keyScale + 0.06 * ndl2) * aoSoft;
    spec = halfSpec * u_lightP.w * 0.16;
  } else {
    float rim = pow(1.0 - max(N.z, 0.0), 2.2) * 0.18;
    float specPow = (u_mode == 1) ? u_lightP.w * 1.15 : u_lightP.w * 0.65;
    spec = halfSpec * specPow;
    shade = (u_lightP.z + u_lightP.x * ndl + u_lightP.y * ndl2 + rim) * v_ao;
    if(u_mode == 1) baseCol = vec3(0.84, 0.86, 0.89);
    else if(u_mode == 2){
      baseCol = TEX2D(u_lut, vec2(clamp(v_z01, 0.0, 1.0), 0.5)).rgb;
      if(u_contours > 0.5){
#if HAS_DERIV
        float cC = v_z01 * 12.0, cL = 1.0 - smoothstep(0.0, 1.35, abs(fract(cC - 0.5) - 0.5) / max(fwidth(cC), 1e-4));
#else
        float cL = abs(fract(v_z01 * 12.0 - 0.5) - 0.5) < 0.045 ? 1.0 : 0.0;
#endif
        baseCol = mix(baseCol, vec3(0.06, 0.08, 0.11), cL * 0.42);
      }
    } else baseCol = TEX2D(u_tex, v_uv).rgb;
  }
  vec3 lit = clamp(baseCol * shade + vec3(spec), 0.0, 1.0);
  if(u_mode == 3 || u_mode == 4){
#if HAS_DERIV
    vec2 g = v_uv * (u_gridDims - 1.0), gd = abs(fract(g - 0.5) - 0.5) / max(fwidth(g), vec2(1e-4));
    float wLine = 1.0 - smoothstep(0.0, 1.25, min(gd.x, gd.y));
#else
    vec2 gd = abs(fract(v_uv * (u_gridDims - 1.0) - 0.5) - 0.5);
    float wLine = min(gd.x, gd.y) < 0.06 ? 1.0 : 0.0;
#endif
    if(u_mode == 3){
      FRAG_OUT = vec4(mix(lit * 0.16, mix(baseCol * 0.28, u_wireCol * (0.45 + 0.55 * shade), wLine), max(0.35, wLine)), 1.0);
      return;
    }
    lit = mix(lit, u_accent, wLine * 0.55);
  }
  FRAG_OUT = vec4(lit, 1.0);
}`;
  const prog = gl.createProgram();
  gl.attachShader(prog, createShader(gl, gl.VERTEX_SHADER, vsSrc));
  gl.attachShader(prog, createShader(gl, gl.FRAGMENT_SHADER, fsSrc));
  gl.linkProgram(prog);
  if(!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) || "Program link error");
  return prog;
}

function buildBBoxProgram(gl, isWebGL2){
  const vHead = isWebGL2 ? "#version 300 es\n#define IN in\n" : "#define IN attribute\n";
  const fHead = isWebGL2 ? "#version 300 es\nprecision mediump float;\nout vec4 outColor;\n#define FRAG_OUT outColor\n" : "precision mediump float;\n#define FRAG_OUT gl_FragColor\n";
  const vs = vHead + `
IN vec3 a_pos;
uniform mat3 u_rot; uniform float u_relief, u_persp, u_zoom; uniform vec2 u_pan, u_aspect;
void main(){
  vec3 p = u_rot * vec3(a_pos.xy, a_pos.z * u_relief);
  float denom = max(0.28, 1.0 - p.z * u_persp), s = u_zoom / 1.22;
  gl_Position = vec4(vec2(p.x / denom * s + u_pan.x, p.y / denom * s + u_pan.y) / u_aspect, -p.z * 0.35, 1.0);
}`;
  const fs = fHead + `uniform vec3 u_col; void main(){ FRAG_OUT = vec4(u_col, 1.0); }`;
  const prog = gl.createProgram();
  gl.attachShader(prog, createShader(gl, gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, createShader(gl, gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  return prog;
}

function createBBoxVbo(gl){
  const hw = DATA.halfW, hh = DATA.halfH;
  const c = [
    [-hw,-hh,-1],[hw,-hh,-1],[hw,hh,-1],[-hw,hh,-1],
    [-hw,-hh, 1],[hw,-hh, 1],[hw,hh, 1],[-hw,hh, 1],
  ];
  const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
  const arr = new Float32Array(edges.length * 6);
  let p = 0;
  for(const [a, b] of edges){
    arr[p++]=c[a][0]; arr[p++]=c[a][1]; arr[p++]=c[a][2];
    arr[p++]=c[b][0]; arr[p++]=c[b][1]; arr[p++]=c[b][2];
  }
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
  return vbo;
}

function freeBatches(gl){
  for(const b of state.batches){
    if(b.vbo) gl.deleteBuffer(b.vbo);
    if(b.ibo) gl.deleteBuffer(b.ibo);
  }
  state.batches = [];
}

function uploadGeometry(gl, verts, valid, W, H, useUint32){
  freeBatches(gl);
  const batches = [];
  function buildBatch(subVerts, r0, r1, ArrayCtor, idxType){
    const raw = new ArrayCtor((r1 - r0) * (W - 1) * 6);
    let ptr = 0;
    for(let r = r0; r < r1; r++){
      const localRow = (r - r0) * W, globRow = r * W;
      for(let c = 0; c < W - 1; c++){
        const ga = globRow + c;
        if(valid[ga] && valid[ga+1] && valid[ga+W] && valid[ga+W+1]){
          const la = localRow + c, lb = la + 1, ld = la + W, le = ld + 1;
          raw[ptr++]=la; raw[ptr++]=ld; raw[ptr++]=lb; raw[ptr++]=lb; raw[ptr++]=ld; raw[ptr++]=le;
        }
      }
    }
    if(!ptr) return;
    const vbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bufferData(gl.ARRAY_BUFFER, subVerts, gl.DYNAMIC_DRAW);
    const ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, raw.subarray(0, ptr), gl.STATIC_DRAW);
    batches.push({vbo, ibo, count:ptr, type:idxType, r0, r1});
  }
  if(useUint32){
    buildBatch(verts, 0, H - 1, Uint32Array, gl.UNSIGNED_INT);
  } else {
    const maxRows = Math.max(2, Math.floor(65535 / W));
    for(let r0 = 0; r0 < H - 1; r0 += maxRows - 1){
      const r1 = Math.min(H - 1, r0 + maxRows - 1);
      buildBatch(verts.subarray(r0 * W * 8, (r1 + 1) * W * 8), r0, r1, Uint16Array, gl.UNSIGNED_SHORT);
    }
  }
  state.batches = batches;
}

function rebuildMesh(rebuildTopology){
  if(!state.srcZ || !state.gl) return;
  const scale = QUALITY_SCALE[state.quality] || 0.78;
  if(rebuildTopology || !state.curValid){
    const grid = resampleGrid(state.srcZ, state.srcValid, DATA.gridW, DATA.gridH, scale);
    state.activeW = grid.W; state.activeH = grid.H;
    state.curRawZ = grid.z; state.curValid = grid.valid;
    const n = grid.W * grid.H;
    state.curVerts = new Float32Array(n * 8);
    state.curSmoothed = new Float32Array(n);
    state.zTmp = new Float32Array(n);
  }
  const {verts, sm} = buildVertices(
    state.curRawZ, state.curValid, state.activeW, state.activeH, state.smoothing,
    state.curVerts, state.curSmoothed, state.zTmp
  );
  state.curVerts = verts; state.curSmoothed = sm;
  if(rebuildTopology || state.batches.length === 0){
    uploadGeometry(state.gl, verts, state.curValid, state.activeW, state.activeH, state.hasUint32);
  } else {
    const gl = state.gl, W = state.activeW;
    for(const b of state.batches){
      gl.bindBuffer(gl.ARRAY_BUFFER, b.vbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, verts.subarray(b.r0 * W * 8, (b.r1 + 1) * W * 8));
    }
  }
  updateMetaLine();
  scheduleDraw();
}

function createTexture2D(gl, src, w, h){
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  if(src instanceof Uint8Array) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, src);
  else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
  return tex;
}

function drawScene(cw, ch, yawOverride){
  const gl = state.gl;
  if(!gl || !state.program) return;
  gl.viewport(0, 0, cw, ch);
  gl.clearColor(state.bgRgb[0], state.bgRgb[1], state.bgRgb[2], 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.useProgram(state.program);

  const yawDeg = yawOverride !== undefined ? yawOverride : state.yaw;
  const yawR = yawDeg * Math.PI / 180.0, pitR = state.pitch * Math.PI / 180.0;
  const cy = Math.cos(yawR), sy = Math.sin(yawR), cp = Math.cos(pitR), sp = Math.sin(pitR);
  const rotMat = new Float32Array([cy, sy * cp, sy * sp, -sy, cy * cp, cy * sp, 0.0, -sp, cp]);
  const azR = state.az * Math.PI / 180.0, elR = state.el * Math.PI / 180.0;
  const lx = Math.cos(elR) * Math.cos(azR), ly = Math.cos(elR) * Math.sin(azR), lz = Math.sin(elR);
  const aspect = cw / Math.max(1, ch);
  const aspX = aspect >= 1.0 ? aspect : 1.0, aspY = aspect >= 1.0 ? 1.0 : 1.0 / aspect;
  const perspVal = state.persp ? 0.22 : 0.0;
  const U = state.uniforms;
  gl.uniformMatrix3fv(U.rot, false, rotMat);
  gl.uniform1f(U.relief, state.relief); gl.uniform1f(U.invert, state.invert ? 1.0 : 0.0);
  gl.uniform1f(U.persp, perspVal); gl.uniform1f(U.zoom, state.zoom);
  gl.uniform2f(U.pan, state.panX, state.panY); gl.uniform2f(U.aspect, aspX, aspY);
  gl.uniform1i(U.mode, MODE_INDEX[state.mode] ?? 0); gl.uniform2f(U.gridDims, state.activeW, state.activeH);
  gl.uniform3f(U.lightDir, lx, ly, lz); gl.uniform3f(U.fillDir, -lx * 0.7, -ly * 0.7, 0.55);
  gl.uniform4f(U.lightP, state.key, state.fill, state.ambient, state.specular);
  gl.uniform1f(U.shininess, state.shininess); gl.uniform1f(U.contours, state.contours ? 1.0 : 0.0);
  gl.uniform3f(U.accent, ...(activeTheme === "light" ? [0.145, 0.388, 0.922] : [0.298, 0.553, 1.0]));
  gl.uniform3f(U.wireCol, ...(activeTheme === "light" ? [0.145, 0.388, 0.922] : [0.45, 0.68, 1.0]));

  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, state.texColor); gl.uniform1i(U.tex, 0);
  gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, state.texLut); gl.uniform1i(U.lut, 1);

  for(const b of state.batches){
    gl.bindBuffer(gl.ARRAY_BUFFER, b.vbo);
    [[U.a_xy, 2, 0], [U.a_uv, 2, 8], [U.a_zga, 4, 16]].forEach(([loc, sz, off]) => {
      gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, sz, gl.FLOAT, false, 32, off);
    });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.ibo);
    gl.drawElements(gl.TRIANGLES, b.count, b.type, 0);
  }

  if(state.showBBox && state.bboxProg && state.bboxVbo){
    gl.useProgram(state.bboxProg);
    const BU = state.bboxU;
    gl.uniformMatrix3fv(BU.rot, false, rotMat);
    gl.uniform1f(BU.relief, state.relief); gl.uniform1f(BU.persp, perspVal);
    gl.uniform1f(BU.zoom, state.zoom); gl.uniform2f(BU.pan, state.panX, state.panY);
    gl.uniform2f(BU.aspect, aspX, aspY);
    const luma = 0.299 * state.bgRgb[0] + 0.587 * state.bgRgb[1] + 0.114 * state.bgRgb[2];
    gl.uniform3f(BU.col, ...(luma > 0.5 ? [0.22, 0.28, 0.38] : [0.46, 0.66, 0.96]));
    gl.bindBuffer(gl.ARRAY_BUFFER, state.bboxVbo);
    gl.enableVertexAttribArray(BU.a_pos);
    gl.vertexAttribPointer(BU.a_pos, 3, gl.FLOAT, false, 12, 0);
    gl.drawArrays(gl.LINES, 0, 24);
  }
}
"""
