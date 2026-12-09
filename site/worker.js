/**
 * OpenFocus site worker: localized routing, release/update APIs, R2 downloads, analytics, and QR proxy.
 */

import languages from "./languages.json" with { type: "json" };

const REPO = "Xinzhe99/OpenFocus";
const RELEASE_API = `https://api.github.com/repos/${REPO}/releases/latest`;
const CACHE_URL = "https://openfocus.internal/latest-release-v2.json";
const MIRROR_MANIFEST = "openfocus-meta/latest-release.json";
const PREVIEW_MANIFEST = "openfocus-meta/beta-release.json";
const DOWNLOAD_PREFIX = "/download/latest/";
const VERSIONED_DOWNLOAD_PREFIX = "/download/releases/";
const DOWNLOAD_SUFFIXES = {
  "windows-setup": "setup.exe",
  "windows-zip": "windows-x64.zip",
  "macos-dmg": "macos.dmg",
  "macos-zip": "macos-arm64.zip",
  "macos-intel-dmg": "macos-x86_64.dmg",
  "macos-intel-zip": "macos-x86_64.zip",
  "linux-desktop": "linux-x86_64.tar.gz",
};
const DELTA_FULL_KINDS = new Map([["windows-x64", "windows-zip"], ["macos-arm64", "macos-zip"], ["macos-x86_64", "macos-intel-zip"], ["linux-x86_64", "linux-desktop"]]);
const DOWNLOAD_KINDS = new Set(Object.keys(DOWNLOAD_SUFFIXES));
const EDGE_CACHE_SECONDS = 300;
const NO_STORE = "no-store";
const DOWNLOAD_VERIFICATION_TTL = 24 * 60 * 60;
const UUID_V4 = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;
const STABLE_TAG_RE = /^v[0-9]+(?:\.[0-9]+)*$/;
const BETA_TAG_RE = /^(v[0-9]+(?:\.[0-9]+)*)-beta\.([1-9][0-9]*)$/;
const SHA256_RE = /^sha256:[0-9a-fA-F]{64}$/;
const QR_ORIGIN = "https://account.openfocus.top";
const QR_ROUTES = new Map([["/wechat-group.png", "wechat-group"], ["/wechat-official-account.jpg", "wechat-official-account"], ["/discord-qr.png", "discord"]]);
const QR_MAX_BYTES = 512 * 1024;
const QR_MAX_DIMENSION = 1024;
const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const CONTRIBUTORS_KEY = "openfocus-meta/contributors.json";
const CONTRIBUTORS_CACHE_URL = "https://openfocus.internal/contributors-v1.json";
const CONTRIBUTORS_MAX_BYTES = 256 * 1024;
const DEFAULT_EXCLUDED_CONTRIBUTORS = new Set(["xinzhe99"]);
const SEC_HEADERS = { "Cache-Control": NO_STORE, "X-Content-Type-Options": "nosniff" };
const enc = new TextEncoder();

const localizedPath = (code, suffix) => (code === "en" ? `/${suffix}` : `/${code}/${suffix}`);
const isReservedTag = (tag) => tag.split("-beta.")[0].split(".").some((p) => /^0*999999999$/.test(p));
const isStableTag = (tag) => typeof tag === "string" && STABLE_TAG_RE.test(tag) && !isReservedTag(tag);
const isPrefetch = (req) => req.headers.get("Sec-Purpose")?.includes("prefetch") || req.headers.get("Purpose") === "prefetch";
const isJsonReq = (req) => /^application\/json(?:\s*;|\s*$)/i.test(req.headers.get("Content-Type") || "");
const jsonHeaders = () => ({ "Content-Type": "application/json; charset=utf-8", ...SEC_HEADERS });
const beijingDay = (epochS) => Math.floor((epochS + 8 * 3600) / 86400);
const edgeCache = () => (typeof caches !== "undefined" ? caches.default : null);
const safeObjectKey = (v) => (typeof v === "string" && v.length <= 512 && /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(v) ? v : null);

const LOCALIZED_ROUTES = new Map();
for (const code of Object.keys(languages)) {
  for (const suffix of ["", "contributors/", "privacy/"]) {
    const pathname = localizedPath(code, suffix);
    const route = { lang: code === "en" ? null : code, suffix };
    LOCALIZED_ROUTES.set(pathname, route);
    if (pathname !== "/") LOCALIZED_ROUTES.set(pathname.slice(0, -1), route);
  }
}

function textResponse(message, status, headers = {}, method = "GET") {
  const merged = new Headers(headers);
  if (!merged.has("Content-Type")) merged.set("Content-Type", "text/plain; charset=utf-8");
  if (!merged.has("Cache-Control")) merged.set("Cache-Control", NO_STORE);
  merged.set("X-Content-Type-Options", "nosniff");
  merged.set("Content-Length", String(enc.encode(message).byteLength));
  return new Response(method === "HEAD" ? null : message, { status, headers: merged });
}

function jsonResponse(data, status = 200, extra = {}, method = "GET") {
  const body = typeof data === "string" ? data : JSON.stringify(data);
  return new Response(method === "HEAD" ? null : body, { status, headers: { ...jsonHeaders(), ...extra } });
}

function badGateway(message, method = "GET") {
  const body = JSON.stringify({ error: message });
  return jsonResponse(body, 502, { "Content-Length": String(enc.encode(body).byteLength), "Retry-After": "60" }, method);
}

const retryLater = (message, method = "GET") => textResponse(message, 503, { "Retry-After": "60" }, method);
const requireMethod = (method, ...allowed) =>
  (allowed.includes(method) ? null : textResponse("Method Not Allowed", 405, { Allow: allowed.join(", ") }, method));
const headResponse = (res, method) =>
  (method === "HEAD" ? new Response(null, { status: res.status, statusText: res.statusText, headers: res.headers }) : res);

function waitUntilQuiet(ctx, fn) {
  if (!ctx?.waitUntil) return;
  try {
    ctx.waitUntil(Promise.resolve().then(fn).catch(() => {}));
  } catch {}
}

async function r2Op(env, op, key, arg) {
  if (typeof env?.DOWNLOADS?.[op] !== "function") return undefined;
  try {
    return await env.DOWNLOADS[op](key, arg);
  } catch {
    return undefined;
  }
}

async function cacheMatch(url) {
  try {
    return await edgeCache()?.match(new Request(url));
  } catch {
    return null;
  }
}

async function cachePut(ctx, url, body, awaitWithoutCtx = false) {
  const cache = edgeCache();
  if (!cache) return;
  const key = new Request(url);
  const entry = new Response(body, {
    status: 200,
    headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": `public, max-age=${EDGE_CACHE_SECONDS}` },
  });
  try {
    if (ctx?.waitUntil) waitUntilQuiet(ctx, () => cache.put(key, entry));
    else if (awaitWithoutCtx) await cache.put(key, entry).catch(() => {});
  } catch {}
}

async function readStream(body, maxBytes) {
  const reader = body?.getReader();
  if (!reader) return null;
  const chunks = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      reader.cancel().catch(() => {});
      return null;
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

async function readBoundedText(source, maxBytes) {
  if (typeof source.size === "number" && source.size > maxBytes) return null;
  const bytes = await readStream(source.body, maxBytes);
  return bytes ? new TextDecoder("utf-8", { fatal: true }).decode(bytes) : null;
}

async function readJsonBody(request, maxBytes, invalidMsg) {
  if (!isJsonReq(request)) return { error: textResponse("Expected JSON", 415) };
  const declared = request.headers.get("Content-Length");
  if (declared !== null && (!/^\d+$/.test(declared) || Number(declared) > maxBytes)) {
    return { error: textResponse("Request too large", 413) };
  }
  if (!request.body) return { error: textResponse(invalidMsg, 400) };
  try {
    const text = await readBoundedText(request, maxBytes);
    return text === null ? { error: textResponse("Request too large", 413) } : { data: JSON.parse(text) };
  } catch {
    return { error: textResponse(invalidMsg, 400) };
  }
}

async function readQrPng(response) {
  const declared = response.headers.get("Content-Length");
  const limit = declared === null ? QR_MAX_BYTES : Number(declared);
  if (!response.body || limit < 45 || limit > QR_MAX_BYTES ||
      (declared !== null && !/^\d+$/.test(declared)) ||
      response.headers.get("Content-Type")?.toLowerCase() !== "image/png") {
    response.body?.cancel().catch(() => {});
    return null;
  }
  const buf = await readStream(response.body, limit);
  const sz = buf?.byteLength || 0;
  if (!buf || sz < 45 || (declared !== null && sz !== limit) || !PNG_SIGNATURE.every((b, i) => buf[i] === b)) return null;
  const dv = new DataView(buf.buffer, buf.byteOffset, sz);
  if (dv.getUint32(8) !== 13 || dv.getUint32(12) !== 0x49484452 ||
      dv.getUint32(sz - 12) !== 0 || dv.getUint32(sz - 8) !== 0x49454e44 ||
      dv.getUint32(sz - 4) !== 0xae426082) return null;
  const w = dv.getUint32(16), h = dv.getUint32(20);
  return w > 0 && h > 0 && w <= QR_MAX_DIMENSION && h <= QR_MAX_DIMENSION ? buf : null;
}

async function proxyQr(id, method) {
  const denied = requireMethod(method, "GET", "HEAD");
  if (denied) return denied;
  try {
    const upstream = await fetch(`${QR_ORIGIN}/v1/qr/${id}`, {
      method: "GET",
      headers: { Accept: "image/png", "User-Agent": "OpenFocus/Website" },
      credentials: "omit",
      redirect: "manual",
      cache: "no-store",
    });
    if (upstream.status !== 200) {
      upstream.body?.cancel().catch(() => {});
      if (upstream.status === 404) return textResponse("QR code is unpublished", 404, {}, method);
    } else {
      const png = await readQrPng(upstream);
      if (png) {
        return new Response(method === "HEAD" ? null : png, {
          headers: { "Content-Type": "image/png", "Content-Length": String(png.byteLength), ...SEC_HEADERS },
        });
      }
    }
  } catch {}
  return textResponse("QR code service is unavailable", 502, {}, method);
}

function preferredLanguage(request) {
  const cookie = request.headers.get("Cookie") || "";
  for (const [, code] of cookie.matchAll(/(?:^|;\s*)lang=([^;]*)/g)) {
    if (Object.hasOwn(languages, code)) return code;
  }
  const tags = (request.headers.get("Accept-Language") || "")
    .split(",")
    .map((part) => {
      const [tag, ...params] = part.trim().split(";");
      const qParam = params.map((p) => p.trim().match(/^q=([0-9.]+)$/)).find(Boolean);
      return { code: tag.trim().toLowerCase().split("-", 1)[0], q: qParam ? Number(qParam[1]) : 1 };
    })
    .filter((entry) => Object.hasOwn(languages, entry.code) && entry.q > 0)
    .sort((a, b) => b.q - a.q);
  return tags[0]?.code || "en";
}

function githubAssetUrl(value) {
  if (typeof value !== "string") return null;
  try {
    const parsed = new URL(value);
    return parsed.protocol === "https:" && parsed.hostname === "github.com" &&
      parsed.pathname.startsWith(`/${REPO}/releases/download/`) ? parsed.toString() : null;
  } catch {
    return null;
  }
}

function linuxRequired(tag) {
  if (!STABLE_TAG_RE.test(tag)) return false;
  const [major, minor = 0] = tag.slice(1).split(".").map(Number);
  return major > 1 || (major === 1 && minor >= 77);
}

function validLinuxAsset(asset, tag) {
  const name = `OpenFocus-${tag}-${DOWNLOAD_SUFFIXES["linux-desktop"]}`;
  const remote = asset && githubAssetUrl(asset.url);
  return !!asset && asset.name === name && safeObjectKey(name) &&
    Number.isSafeInteger(asset.size) && asset.size > 0 &&
    remote === `https://github.com/${REPO}/releases/download/${tag}/${name}` &&
    (!asset.digest || SHA256_RE.test(asset.digest));
}

const MACOS_INTEL_KINDS = ["macos-intel-dmg", "macos-intel-zip"];
// First stable release that ships Intel macOS builds; older tags may omit them.
const MACOS_INTEL_MIN_VERSION = [2, 1, 7];

function macosIntelRequired(tag) {
  if (!STABLE_TAG_RE.test(tag)) return false;
  const [major = 0, minor = 0, patch = 0] = tag.slice(1).split(".").map(Number);
  const [minMajor, minMinor, minPatch] = MACOS_INTEL_MIN_VERSION;
  return major > minMajor || (major === minMajor && (minor > minMinor || (minor === minMinor && patch >= minPatch)));
}

function validMacosIntelAsset(asset, tag, kind) {
  if (!MACOS_INTEL_KINDS.includes(kind)) return false;
  const name = `OpenFocus-${tag}-${DOWNLOAD_SUFFIXES[kind]}`;
  const remote = asset && githubAssetUrl(asset.url);
  return !!asset && asset.name === name && safeObjectKey(name) &&
    Number.isSafeInteger(asset.size) && asset.size > 0 &&
    remote === `https://github.com/${REPO}/releases/download/${tag}/${name}` &&
    (!asset.digest || SHA256_RE.test(asset.digest));
}

function releasePayload(release) {
  const assets = Array.isArray(release.assets) ? release.assets : [];
  const out = {};
  for (const [kind, suffix] of Object.entries(DOWNLOAD_SUFFIXES)) {
    const isLinux = kind === "linux-desktop";
    const re = new RegExp(`-${suffix.replaceAll(".", "\\.")}$`, "i");
    const item = assets.find((a) => (isLinux ? a?.name === `OpenFocus-${release.tag_name}-${suffix}` : typeof a?.name === "string" && re.test(a.name)));
    const entry = item ? {
      name: item.name,
      size: isLinux ? item.size : Number(item.size) || 0,
      url: githubAssetUrl(item.browser_download_url),
      ...((isLinux ? item.digest : typeof item.digest === "string" && SHA256_RE.test(item.digest)) ? { digest: item.digest } : {}),
    } : null;
    out[kind] = isLinux && !validLinuxAsset(entry, release.tag_name) ? null : entry;
  }
  return { tag: release.tag_name, published: release.published_at || null, assets: out };
}

async function mirroredRelease(env, key = MIRROR_MANIFEST) {
  const object = await r2Op(env, "get", key);
  if (!object?.body || object.size > 5000000) return null;
  try {
    const data = await new Response(object.body).json();
    if (!data || typeof data.tag !== "string") return null;
    if (key === MIRROR_MANIFEST && (!isStableTag(data.tag) || data.actual_tag)) return null;
    if (key === PREVIEW_MANIFEST && (!BETA_TAG_RE.test(data.tag) || isReservedTag(data.tag))) return null;
    for (const [kind, suffix] of Object.entries(DOWNLOAD_SUFFIXES)) {
      if (kind === "linux-desktop" || MACOS_INTEL_KINDS.includes(kind)) continue;
      const asset = data.assets?.[kind], expected = `OpenFocus-${data.tag}-${suffix}`, remote = asset && githubAssetUrl(asset.url);
      const mirrorOnly = asset?.source === "r2" && asset.url === null && kind.startsWith("windows-") && SHA256_RE.test(asset.digest || "");
      if (!asset || asset.name !== expected || !safeObjectKey(asset.name) || !Number.isSafeInteger(asset.size) || asset.size <= 0) return null;
      if (!mirrorOnly && (!remote || decodeURIComponent(new URL(remote).pathname) !== `/${REPO}/releases/download/${data.tag}/${expected}`)) return null;
    }
    const linux = data.assets?.["linux-desktop"];
    if (linux && (!validLinuxAsset(linux, data.tag) || !SHA256_RE.test(linux.digest || ""))) delete data.assets["linux-desktop"];
    for (const kind of MACOS_INTEL_KINDS) {
      const asset = data.assets?.[kind];
      if (asset && (!validMacosIntelAsset(asset, data.tag, kind) || !SHA256_RE.test(asset.digest || ""))) delete data.assets[kind];
    }
    if ("deltas" in data) data.deltas = validDeltas(data);
    if (key === MIRROR_MANIFEST && Array.isArray(data.releases)) data.releases = data.releases.filter((r) => r && isStableTag(r.tag_name));
    return data;
  } catch {
    return null;
  }
}

async function latestFailure(message, env) {
  const mirror = await mirroredRelease(env);
  if (!mirror) return badGateway(message);
  delete mirror.deltas;
  return jsonResponse(mirror, 200, { "X-OpenFocus-Release-Source": "mirror" });
}

async function stableRelease(ctx, env) {
  const hit = await cacheMatch(CACHE_URL);
  if (hit) {
    const cached = await hit.json().catch(() => null);
    if (cached && isStableTag(cached.tag) && !cached.actual_tag) return jsonResponse(cached);
  }
  const upstream = await fetch(RELEASE_API, {
    headers: { "User-Agent": "openfocus-site", Accept: "application/vnd.github+json" },
  }).catch(() => null);
  if (!upstream) return latestFailure("GitHub release API is unreachable", env);
  if (!upstream.ok) return latestFailure(`GitHub release API returned ${upstream.status}`, env);

  const release = await upstream.json().catch(() => null);
  if (!release) return latestFailure("GitHub release API returned invalid JSON", env);
  if (!isStableTag(release.tag_name) || release.prerelease || release.draft || !Array.isArray(release.assets)) {
    return latestFailure("GitHub release API returned an incomplete release", env);
  }

  const payload = releasePayload(release);
  const requiredKinds = [...DOWNLOAD_KINDS].filter((k) =>
    (k !== "linux-desktop" || linuxRequired(payload.tag)) &&
    (!MACOS_INTEL_KINDS.includes(k) || macosIntelRequired(payload.tag)));
  if (requiredKinds.some((k) => !payload.assets[k])) {
    const mirror = await mirroredRelease(env);
    if (mirror?.tag === payload.tag) {
      for (const k of DOWNLOAD_KINDS) if (!payload.assets[k] && mirror.assets[k]) payload.assets[k] = mirror.assets[k];
    }
  }
  const body = JSON.stringify(payload);
  if (requiredKinds.every((k) => payload.assets[k])) await cachePut(ctx, CACHE_URL, body, true);
  return jsonResponse(body);
}

function compareVersions(left, right) {
  const parse = (tag) => {
    const match = /^v([0-9]+(?:\.[0-9]+)*)(?:-beta\.([1-9][0-9]*))?$/.exec(tag);
    return match && { parts: match[1].split("."), beta: match[2] };
  };
  const a = parse(left), b = parse(right);
  if (!a || !b) return null;
  const cmp = (x, y) => {
    x = x.replace(/^0+/, "") || "0";
    y = y.replace(/^0+/, "") || "0";
    return x.length - y.length || (x < y ? -1 : x > y ? 1 : 0);
  };
  for (let i = 0; i < Math.max(a.parts.length, b.parts.length); i++) {
    const d = cmp(a.parts[i] || "0", b.parts[i] || "0");
    if (d) return d;
  }
  return !a.beta || !b.beta ? (a.beta ? -1 : b.beta ? 1 : 0) : cmp(a.beta, b.beta);
}

function deltaName(tag, base, platform) {
  const pattern = /^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-beta\.[1-9][0-9]*)?$/;
  if (typeof tag !== "string" || typeof base !== "string" ||
      !pattern.test(tag) || !pattern.test(base) || isReservedTag(tag) || isReservedTag(base) ||
      compareVersions(base, tag) >= 0 || !DELTA_FULL_KINDS.has(platform)) return null;
  if (base.includes("-beta.") && base.split("-beta.")[0] !== tag.split("-beta.")[0]) return null;
  return `OpenFocus-${tag}-${platform}-from-${base}.ofdelta.zip`;
}

function validDeltas(data) {
  if (!Array.isArray(data.deltas)) return [];
  const deltas = new Map(), duplicates = new Set();
  for (const entry of data.deltas) {
    if (!entry) continue;
    const { name, size, digest, from, platform } = entry;
    const full = data.assets[DELTA_FULL_KINDS.get(platform)];
    if (!full || !name || name !== deltaName(data.tag, from, platform) ||
        !Number.isSafeInteger(size) || size <= 0 || size >= full.size ||
        size >= 2147483648 || typeof digest !== "string" || !SHA256_RE.test(digest)) continue;
    if (deltas.has(name)) duplicates.add(name);
    deltas.set(name, { name, size, digest, from, platform });
  }
  return [...deltas.values()].filter((entry) => !duplicates.has(entry.name));
}

function betaAlias(tag) {
  const match = BETA_TAG_RE.exec(tag);
  return match && !isReservedTag(match[1]) ? `${match[1]}.999999999.${match[2]}` : null;
}

function previewUpdate(preview) {
  const alias = betaAlias(preview.tag);
  if (!alias || Object.values(preview.assets).some((a) => !a || !SHA256_RE.test(a.digest || ""))) return null;
  const assets = Object.fromEntries(Object.entries(DOWNLOAD_SUFFIXES)
    .filter(([kind]) => preview.assets[kind])
    .map(([kind, suffix]) => [kind, { ...preview.assets[kind], name: `OpenFocus-${alias}-${suffix}` }]));
  const result = { ...preview, tag: alias, actual_tag: preview.tag, assets };
  if (Array.isArray(preview.releases)) {
    result.releases = preview.releases.flatMap((r) => {
      const tag = typeof r?.tag_name === "string" && (betaAlias(r.tag_name) || (STABLE_TAG_RE.test(r.tag_name) ? r.tag_name : null));
      return tag ? [{ ...r, tag_name: tag }] : [];
    });
  }
  return result;
}

function parseRange(value, size) {
  const match = /^\s*bytes\s*=\s*(.*)$/i.exec(value);
  if (!match) return null;
  const spec = match[1].trim(), parts = /^(\d*)\s*-\s*(\d*)$/.exec(spec);
  if (!spec || spec.includes(",") || !parts || (!parts[1] && !parts[2]) || !Number.isSafeInteger(size) || size <= 0) {
    return { unsatisfiable: true };
  }
  if (!parts[1]) {
    const suffix = Number(parts[2]);
    return !Number.isSafeInteger(suffix) || suffix <= 0
      ? { unsatisfiable: true }
      : { offset: size - Math.min(suffix, size), length: Math.min(suffix, size) };
  }
  const offset = Number(parts[1]), reqEnd = parts[2] === "" ? size - 1 : Number(parts[2]);
  if (!Number.isSafeInteger(offset) || offset >= size || !Number.isSafeInteger(reqEnd) || reqEnd < offset) {
    return { unsatisfiable: true };
  }
  return { offset, length: Math.min(reqEnd, size - 1) - offset + 1 };
}

function entityTag(object) {
  if (typeof object?.httpEtag === "string" && object.httpEtag) return object.httpEtag;
  if (typeof object?.etag === "string" && object.etag) return object.etag.startsWith('"') ? object.etag : `"${object.etag}"`;
  return null;
}

const stripWeak = (tag) => (tag.startsWith("W/") ? tag.slice(2) : tag);

function ifNoneMatchMatches(header, etag) {
  if (!header) return false;
  const candidates = header.split(",").map((p) => p.trim()).filter(Boolean);
  if (candidates.includes("*")) return true;
  if (!etag) return false;
  const current = stripWeak(etag.trim());
  return candidates.some((c) => stripWeak(c) === current);
}

function ifRangeMatches(header, etag, uploaded) {
  const value = header.trim();
  if (!value) return false;
  if (value.startsWith('"') || value.startsWith("W/")) return !value.startsWith("W/") && etag !== null && value === etag;
  const date = Date.parse(value);
  const modified = uploaded instanceof Date ? uploaded.getTime() : Date.parse(uploaded);
  return Number.isFinite(date) && Number.isFinite(modified) && modified <= date + 1000;
}

async function r2Download(request, env, key, name) {
  const head = await r2Op(env, "head", key);
  if (!head) return null;

  const method = (request.method || "GET").toUpperCase(), size = Number(head.size) || 0, etag = entityTag(head);
  if (ifNoneMatchMatches(request.headers.get("If-None-Match"), etag)) {
    const headers = new Headers({ ...SEC_HEADERS, "Accept-Ranges": "bytes" });
    if (etag) headers.set("ETag", etag);
    return new Response(null, { status: 304, headers });
  }

  let range = null;
  const rangeHeader = request.headers.get("Range"), ifRange = request.headers.get("If-Range");
  if (rangeHeader && (ifRange === null || ifRangeMatches(ifRange, etag, head.uploaded))) {
    range = parseRange(rangeHeader, size);
  }

  const headers = new Headers();
  if (typeof head.writeHttpMetadata === "function") head.writeHttpMetadata(headers);
  for (const [k, v] of Object.entries({
    "Content-Type": "application/octet-stream", "Content-Disposition": `attachment; filename="${name}"`,
    "Accept-Ranges": "bytes", ...SEC_HEADERS,
  })) headers.set(k, v);
  if (head.uploaded instanceof Date) headers.set("Last-Modified", head.uploaded.toUTCString());
  if (etag) headers.set("ETag", etag);

  if (range?.unsatisfiable) {
    headers.delete("Content-Disposition");
    headers.set("Content-Range", `bytes */${size}`);
    headers.set("Content-Length", "0");
    return new Response(null, { status: 416, headers });
  }
  headers.set("Content-Length", String(range ? range.length : size));
  if (range) headers.set("Content-Range", `bytes ${range.offset}-${range.offset + range.length - 1}/${size}`);

  const status = range ? 206 : 200;
  if (method === "HEAD" || size === 0) return new Response(null, { status, headers });

  const object = await r2Op(env, "get", key, range ? { range: { offset: range.offset, length: range.length } } : undefined);
  if (!object?.body) return null;
  const fetchedTag = entityTag(object);
  return etag && fetchedTag && etag !== fetchedTag ? null : new Response(object.body, { status, headers });
}

function recordWebsiteTraffic(db, ctx, { pageView = false, startedKind, click = false, now = Math.floor(Date.now() / 1000) }) {
  const platform = startedKind?.slice(0, startedKind.indexOf("-"));
  const legacy = pageView || Boolean(startedKind);
  waitUntilQuiet(ctx, () => db.prepare(`INSERT INTO website_traffic_daily
    (day, page_views, download_starts, windows_downloads, macos_downloads, linux_downloads, download_clicks)
    VALUES (date(?, 'unixepoch', '+8 hours'), ?, ?, ?, ?, ?, ?)
    ON CONFLICT(day) DO UPDATE SET page_views = page_views + excluded.page_views,
    download_starts = download_starts + excluded.download_starts,
    windows_downloads = COALESCE(windows_downloads + excluded.windows_downloads, windows_downloads, excluded.windows_downloads),
    macos_downloads = COALESCE(macos_downloads + excluded.macos_downloads, macos_downloads, excluded.macos_downloads),
    linux_downloads = COALESCE(linux_downloads + excluded.linux_downloads, linux_downloads, excluded.linux_downloads),
    download_clicks = COALESCE(download_clicks + excluded.download_clicks, download_clicks, excluded.download_clicks)`)
    .bind(now, Number(pageView), Number(Boolean(startedKind)),
      legacy ? Number(platform === "windows") : null, legacy ? Number(platform === "macos") : null,
      legacy ? Number(platform === "linux") : null, pageView || click ? Number(click) : null)
    .run());
}

async function handleDownloadVerification(request, url, db, visit) {
  const denied = requireMethod(request.method, "POST");
  if (denied) return denied;
  if (url.hostname !== "openfocus.top" || request.headers.get("Origin") !== url.origin || isPrefetch(request)) {
    return textResponse("Forbidden", 403);
  }
  if (!db) return textResponse("Download verification unavailable", 503);
  const now = Math.floor(Date.now() / 1000);
  if (visit) {
    try {
      if (request.body && await readBoundedText(request, 0) !== "") return textResponse("Unexpected request body", 400);
      const id = crypto.randomUUID();
      await db.prepare(`INSERT INTO website_download_verification_visits (id, day, expires_at)
        VALUES (?, date(?, 'unixepoch', '+8 hours'), ?)`).bind(id, now, now + DOWNLOAD_VERIFICATION_TTL).run();
      return Response.json({ visit_id: id }, { status: 201, headers: jsonHeaders() });
    } catch {
      return textResponse("Download verification unavailable", 503);
    }
  }
  const { data: payload, error } = await readJsonBody(request, 128, "Invalid receipt");
  if (error) return error;
  if (typeof payload?.receipt !== "string" || !UUID_V4.test(payload.receipt) || Object.keys(payload).length !== 2 ||
      !Number.isSafeInteger(payload.bytes) || payload.bytes <= 0) {
    return textResponse("Invalid receipt", 400);
  }
  try {
    const accepted = await db.prepare(`UPDATE website_download_verification_attempts SET completed = 1
      WHERE id = ? AND bytes = ? AND EXISTS (
        SELECT 1 FROM website_download_verification_visits
        WHERE id = website_download_verification_attempts.visit_id AND expires_at > ?
      ) RETURNING id`).bind(payload.receipt.toLowerCase(), payload.bytes, now).first();
    return accepted ? new Response(null, { status: 204, headers: { "Cache-Control": NO_STORE } })
      : textResponse("Receipt unavailable", 404);
  } catch {
    return textResponse("Download verification unavailable", 503);
  }
}

const downloadStarted = (res) =>
  res.status === 200 || res.status === 302 || (res.status === 206 && /^bytes 0-\d+\/\d+$/.test(res.headers.get("Content-Range") || ""));

function recordDownload(request, response, env, ctx, version, kind, channel, source) {
  if (!env?.ANALYTICS || request.method !== "GET" || !downloadStarted(response)) return;
  if (typeof version !== "string" || !/^v[0-9A-Za-z._+-]{1,80}$/.test(version)) return;
  waitUntilQuiet(ctx, () => env.ANALYTICS.prepare(
    "INSERT INTO download_counts (day, version, kind, channel, source, count) VALUES (date('now'), ?, ?, ?, ?, 1) " +
    "ON CONFLICT(day, version, kind, channel, source) DO UPDATE SET count = count + 1"
  ).bind(version, kind, channel, source).run());
}

async function usageRequest(request, env) {
  const denied = requireMethod(request.method, "POST");
  if (denied) return denied;
  if (!env?.ANALYTICS) return textResponse("Analytics unavailable", 503);
  const { data: payload, error } = await readJsonBody(request, 1024, "Invalid JSON");
  if (error) return error;
  if (!payload || typeof payload !== "object" || Array.isArray(payload) ||
      Object.keys(payload).sort().join(",") !== "installation_id,platform,version" ||
      typeof payload.installation_id !== "string" || !UUID_V4.test(payload.installation_id) ||
      typeof payload.version !== "string" || !/^[0-9]+(?:\.[0-9]+){1,3}(?:-beta\.[1-9][0-9]*)?$/.test(payload.version) ||
      payload.version.length > 40 || !["windows", "macos", "linux"].includes(payload.platform)) {
    return textResponse("Invalid usage report", 400);
  }
  try {
    await env.ANALYTICS.batch([
      env.ANALYTICS.prepare("DELETE FROM active_installations WHERE day < date('now', '-89 days')"),
      env.ANALYTICS.prepare("INSERT INTO active_installations (day, installation_id, version, platform) VALUES (date('now'), ?, ?, ?) ON CONFLICT(day, installation_id, version, platform) DO NOTHING")
        .bind(payload.installation_id.toLowerCase(), payload.version, payload.platform),
    ]);
    return new Response(null, { status: 204, headers: { "Cache-Control": NO_STORE } });
  } catch {
    return textResponse("Analytics unavailable", 503);
  }
}

async function adminStats(request, env) {
  const denied = requireMethod(request.method, "GET");
  if (denied) return denied;
  if (typeof env?.ANALYTICS_ADMIN_SECRET !== "string" || !env.ANALYTICS_ADMIN_SECRET || !env.ANALYTICS) {
    return textResponse("Analytics unavailable", 503);
  }
  const auth = request.headers.get("Authorization") || "";
  const candidate = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  const [expected, actual] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(env.ANALYTICS_ADMIN_SECRET)),
    crypto.subtle.digest("SHA-256", enc.encode(candidate)),
  ]);
  const a = new Uint8Array(expected), b = new Uint8Array(actual);
  let diff = 0;
  for (let i = 0; i < a.length; i++) diff |= a[i] ^ b[i];
  if (!candidate || diff !== 0) return textResponse("Unauthorized", 401, { "WWW-Authenticate": "Bearer" });
  try {
    const [downloads, active] = await env.ANALYTICS.batch([
      env.ANALYTICS.prepare("SELECT day, version, kind, channel, source, count FROM download_counts ORDER BY day DESC, version, kind, channel, source"),
      env.ANALYTICS.prepare("SELECT version, platform, COUNT(DISTINCT installation_id) AS installations FROM active_installations WHERE day >= date('now', '-29 days') AND day <= date('now') GROUP BY version, platform ORDER BY version, platform"),
    ]);
    return jsonResponse({ downloads: downloads.results, active_30_days: active.results });
  } catch {
    return textResponse("Analytics unavailable", 503);
  }
}

async function handleDownload(request, env, ctx, method, url) {
  const kind = url.pathname.slice(DOWNLOAD_PREFIX.length);
  if (!DOWNLOAD_KINDS.has(kind)) return textResponse("Unknown download kind", 404, {}, method);

  const db = env?.SITE_ANALYTICS;
  if (!db || !ctx?.waitUntil || method !== "GET" || url.hostname !== "openfocus.top" || isPrefetch(request)) {
    return serveLatestDownload(request, env, ctx, method, kind);
  }
  const range = request.headers.get("Range");
  const click = range === null || /^\s*bytes\s*=\s*0+\s*-\s*\d*\s*$/i.test(range);
  const now = click ? Math.floor(Date.now() / 1000) : undefined;
  const response = await serveLatestDownload(request, env, ctx, method, kind);
  let startedKind = downloadStarted(response) ? kind : undefined;
  if (!click && !startedKind) return response;
  if (click && startedKind) {
    const startedAt = Math.floor(Date.now() / 1000);
    if (beijingDay(startedAt) !== beijingDay(now)) {
      recordWebsiteTraffic(db, ctx, { startedKind, now: startedAt });
      startedKind = undefined;
    }
  }
  recordWebsiteTraffic(db, ctx, { startedKind, click, now });
  const visit = request.headers.get("X-OpenFocus-Download-Visit");
  if (range !== null || !UUID_V4.test(visit) || response.status === 304) return response;
  const length = Number(response.headers.get("Content-Length"));
  const bytes = response.status === 200 && response.body && Number.isSafeInteger(length) && length > 0 ? length : null;
  try {
    const id = crypto.randomUUID();
    const attempt = await db.prepare(`INSERT INTO website_download_verification_attempts (id, visit_id, day, bytes)
      SELECT ?, id, date(?, 'unixepoch', '+8 hours'), ? FROM website_download_verification_visits
      WHERE id = ? AND expires_at > ? RETURNING id`)
      .bind(id, now, bytes, visit.toLowerCase(), Math.floor(Date.now() / 1000)).first();
    if (attempt && bytes !== null) response.headers.set("X-OpenFocus-Download-Receipt", id);
  } catch {}
  return response;
}

async function serveLatestDownload(request, env, ctx, method, kind) {
  const latest = await stableRelease(ctx, env).catch(() => null);
  if (!latest) return badGateway("Latest release lookup failed", method);
  if (!latest.ok) return headResponse(latest, method);

  const data = await latest.json().catch(() => null);
  if (!data) return badGateway("Latest release metadata is invalid", method);
  const asset = data?.assets?.[kind];
  if (!asset) return retryLater(`The latest ${kind} download is not ready; retry the download.`, method);
  const name = safeObjectKey(asset.name), remote = githubAssetUrl(asset.url);
  if (!name || (!remote && asset.source !== "r2")) return badGateway("The latest release has an invalid asset URL", method);

  const mirrored = await r2Download(request, env, name, name);
  if (mirrored) {
    recordDownload(request, mirrored, env, ctx, data.tag, kind, "website", "r2");
    return mirrored;
  }
  if (!remote || request.headers.get("Range")) {
    return retryLater(remote ? "The download mirror is not ready for this range; retry the download."
      : "The download mirror is not ready; retry or use the release page for recovery.", method);
  }
  const response = new Response(null, { status: 302, headers: { Location: remote, "Cache-Control": NO_STORE } });
  recordDownload(request, response, env, ctx, data.tag, kind, "website", "github");
  return response;
}

async function serveR2Mirror(request, env, ctx, method, key, downloadName, unavailableMsg, track) {
  const response = await r2Download(request, env, key, downloadName);
  if (response && track) recordDownload(request, response, env, ctx, ...track);
  return response || retryLater(unavailableMsg, method);
}

async function handleVersionedDownload(request, env, ctx, method, url) {
  const parts = url.pathname.slice(VERSIONED_DOWNLOAD_PREFIX.length).split("/");
  const [tag, kind] = parts;
  if (kind === "delta") {
    const name = parts.length === 4 && deltaName(tag, parts[2], parts[3]);
    return name ? serveR2Mirror(request, env, ctx, method, name, name, "The delta mirror is not ready; retry the download.", [tag, kind, "in-app", "r2"])
      : textResponse("Unknown release delta", 404, {}, method);
  }
  const alias = /^(v[0-9]+(?:\.[0-9]+)*)\.999999999\.([1-9][0-9]*)$/.exec(tag);
  const objectTag = alias && !isReservedTag(alias[1]) ? `${alias[1]}-beta.${alias[2]}` : tag;
  if (parts.length !== 2 || (!STABLE_TAG_RE.test(tag) && !BETA_TAG_RE.test(tag)) ||
      (isReservedTag(tag) && !alias) || (alias && objectTag === tag) || !DOWNLOAD_KINDS.has(kind)) {
    return textResponse("Unknown release download", 404, {}, method);
  }
  return serveR2Mirror(request, env, ctx, method, `OpenFocus-${objectTag}-${DOWNLOAD_SUFFIXES[kind]}`,
    `OpenFocus-${tag}-${DOWNLOAD_SUFFIXES[kind]}`, "The download mirror is not ready; retry the download.", [tag, kind, "in-app", "r2"]);
}

function validContributorsPayload(data) {
  if (!data || typeof data !== "object" || !Array.isArray(data.contributors)) return null;
  const blocked = new Set(DEFAULT_EXCLUDED_CONTRIBUTORS);
  for (const field of ["excluded_authors", "opt_out_authors"]) {
    for (const item of Array.isArray(data[field]) ? data[field] : []) {
      if (typeof item === "string" && item.trim()) blocked.add(item.trim().toLowerCase());
    }
  }
  const blockedIssues = new Set(Array.isArray(data.excluded_issues) ? data.excluded_issues.map(Number).filter(Number.isSafeInteger) : []);
  const contributors = [];
  for (const person of data.contributors) {
    if (!person || typeof person !== "object") continue;
    const handle = typeof person.handle === "string" ? person.handle.trim() : "";
    const url = typeof person.url === "string" ? person.url.trim() : "";
    if (!handle || blocked.has(handle.toLowerCase()) || handle.toLowerCase().endsWith("[bot]") ||
        !/^https:\/\/github\.com\/[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$/.test(url)) continue;
    const items = (Array.isArray(person.contributions) ? person.contributions : []).flatMap((entry) => {
      if (!entry || typeof entry !== "object") return [];
      const issue = Number(entry.issue), version = typeof entry.version === "string" ? entry.version.trim() : "";
      const [date, en, zh] = ["date", "en", "zh"].map((k) => (typeof entry[k] === "string" ? entry[k].trim() : ""));
      if (!Number.isSafeInteger(issue) || issue <= 0 || blockedIssues.has(issue) ||
          (version !== "next" && !STABLE_TAG_RE.test(version)) || !date || !en || !zh) return [];
      return [{ issue, version, date, kind: typeof entry.kind === "string" ? entry.kind : "feedback", en, zh }];
    });
    if (items.length) {
      contributors.push({ handle, platform: typeof person.platform === "string" && person.platform.trim() ? person.platform.trim() : "GitHub", url, contributions: items });
    }
  }
  return { contributors };
}

async function handleContributors(env, ctx, method) {
  const cached = await cacheMatch(CONTRIBUTORS_CACHE_URL);
  if (cached) {
    return new Response(method === "HEAD" ? null : cached.body, {
      status: cached.status, headers: { ...jsonHeaders(), "X-OpenFocus-Contributors-Source": "r2" },
    });
  }
  const object = await r2Op(env, "get", CONTRIBUTORS_KEY);
  if (object === undefined) return retryLater("Contributors data is unavailable", method);
  if (!object) return jsonResponse({ error: "Not found" }, 404, {}, method);

  let parsed = null;
  try {
    const raw = await readBoundedText(object, CONTRIBUTORS_MAX_BYTES);
    if (raw !== null) parsed = validContributorsPayload(JSON.parse(raw));
  } catch {}
  if (!parsed) return retryLater("Contributors data is invalid", method);

  const body = JSON.stringify(parsed);
  await cachePut(ctx, CONTRIBUTORS_CACHE_URL, body);
  return jsonResponse(body, 200, { "X-OpenFocus-Contributors-Source": "r2" }, method);
}

async function handleUpdates(env, method, url) {
  const channel = url.searchParams.get("channel") || "stable";
  if ((channel !== "stable" && channel !== "beta") || url.searchParams.getAll("channel").length > 1) {
    return textResponse("Unknown update channel", 400, {}, method);
  }
  const [stable, preview] = await Promise.all([mirroredRelease(env), channel === "beta" ? mirroredRelease(env, PREVIEW_MANIFEST) : null]);
  const candidate = preview && previewUpdate(preview);
  const mirror = candidate && (!stable || compareVersions(preview.tag, stable.tag) > 0) ? candidate : stable;
  return mirror ? jsonResponse(mirror, 200, { "X-OpenFocus-Release-Source": "mirror" }, method)
    : retryLater("Update mirror is unavailable", method);
}

export default {
  async scheduled(_event, env, ctx) {
    if (env?.ANALYTICS) {
      waitUntilQuiet(ctx, () => env.ANALYTICS.prepare("DELETE FROM active_installations WHERE day < date('now', '-89 days')").run());
    }
    if (env?.SITE_ANALYTICS) {
      waitUntilQuiet(ctx, () => env.SITE_ANALYTICS.prepare("DELETE FROM website_download_verification_visits WHERE expires_at <= ?")
        .bind(Math.floor(Date.now() / 1000)).run());
    }
  },
  async fetch(request, env, ctx) {
    const url = new URL(request.url), method = (request.method || "GET").toUpperCase();
    const qrId = QR_ROUTES.get(url.pathname);
    if (qrId) return proxyQr(qrId, method);
    if (url.hostname === "www.openfocus.top") {
      const target = new URL(request.url);
      Object.assign(target, { protocol: "https:", hostname: "openfocus.top", port: "" });
      return new Response(null, { status: 301, headers: { Location: target.toString(), "Cache-Control": "public, max-age=3600" } });
    }
    if (url.pathname === "/api/usage") return usageRequest(request, env);
    if (url.pathname === "/api/admin/stats") return adminStats(request, env);
    if (url.pathname === "/api/download-verification/visit" || url.pathname === "/api/download-verification/complete") {
      return handleDownloadVerification(request, url, env?.SITE_ANALYTICS, url.pathname.endsWith("/visit"));
    }

    const readRoutes = [
      [url.pathname === "/api/contributors", () => handleContributors(env, ctx, method)],
      [url.pathname === "/api/updates", () => handleUpdates(env, method, url)],
      [url.pathname === "/api/latest", async () => headResponse(await stableRelease(ctx, env), method)],
      [url.pathname.startsWith(VERSIONED_DOWNLOAD_PREFIX), () => handleVersionedDownload(request, env, ctx, method, url)],
      [url.pathname === "/download/demo-stack/v1.zip", () => serveR2Mirror(
        request, env, ctx, method, "openfocus-demo/demo-stack-v1.zip",
        "openfocus-demo-stack-v1.zip", "The demo stack is unavailable; retry the download.")],
      [url.pathname.startsWith(DOWNLOAD_PREFIX), () => handleDownload(request, env, ctx, method, url)],
    ];
    for (const [matched, handler] of readRoutes) {
      if (matched) return requireMethod(method, "GET", "HEAD") || handler();
    }

    let languageHeaders = null;
    const route = LOCALIZED_ROUTES.get(url.pathname);
    if (route && (method === "GET" || method === "HEAD")) {
      const query = url.searchParams.get("lang"), explicit = Object.hasOwn(languages, query);
      const lang = explicit ? query : route.lang || preferredLanguage(request);
      const pathname = localizedPath(lang, route.suffix);
      if (!route.lang || explicit || url.pathname !== pathname) {
        languageHeaders = new Headers({ Vary: "Accept-Language, Cookie", "Cache-Control": NO_STORE });
        if (explicit) {
          languageHeaders.set("Set-Cookie", `lang=${lang}; Path=/; Max-Age=31536000; SameSite=Lax${url.protocol === "https:" ? "; Secure" : ""}`);
        }
      }
      if (url.pathname !== pathname) {
        languageHeaders.set("Location", pathname + url.search);
        return new Response(null, { status: 302, headers: languageHeaders });
      }
    }
    if (!env?.ASSETS || typeof env.ASSETS.fetch !== "function") return textResponse("Not Found", 404, {}, method);

    const response = await env.ASSETS.fetch(request);
    if (env.SITE_ANALYTICS && route?.suffix === "" && url.hostname === "openfocus.top" && method === "GET" &&
        (response.status === 304 || (response.status === 200 && response.headers.get("Content-Type")?.startsWith("text/html"))) &&
        !isPrefetch(request)) {
      recordWebsiteTraffic(env.SITE_ANALYTICS, ctx, { pageView: true });
    }
    if (!languageHeaders) return response;
    const headers = new Headers(response.headers);
    for (const [k, v] of languageHeaders) headers.set(k, v);
    return headResponse(new Response(response.body, { status: response.status, statusText: response.statusText, headers }), method);
  },
};
