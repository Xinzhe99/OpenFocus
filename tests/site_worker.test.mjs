import test, { after } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

const root = new URL("../", import.meta.url);
const nativeFetch = globalThis.fetch;
const sqlite = await import("node:sqlite").catch((error) => {
  if (error.code !== "ERR_UNKNOWN_BUILTIN_MODULE") throw error;
  return null;
});
const tempDir = await mkdtemp(path.join(tmpdir(), "openfocus-worker-"));
const modulePath = path.join(tempDir, "worker.mjs");
await writeFile(modulePath, await readFile(new URL("site/worker.js", root), "utf8"));
await writeFile(path.join(tempDir, "languages.json"), await readFile(new URL("site/languages.json", root), "utf8"));
const { default: worker } = await import(pathToFileURL(modulePath).href);

after(async () => {
  globalThis.fetch = nativeFetch;
  await rm(tempDir, { recursive: true, force: true }).catch(() => {});
});

const TAG = "v1.0.0";
const ETAG = '"r2-etag-1"';
const PAYLOAD = Uint8Array.from({ length: 10 }, (_, index) => 48 + index);
const NAMES = {
  "windows-setup": `OpenFocus-${TAG}-setup.exe`,
  "windows-zip": `OpenFocus-${TAG}-windows-x64.zip`,
  "macos-dmg": `OpenFocus-${TAG}-macos.dmg`,
  "macos-zip": `OpenFocus-${TAG}-macos-arm64.zip`,
};

function releaseBody() {
  return {
    tag_name: TAG,
    published_at: "2026-01-02T03:04:05Z",
    assets: Object.entries(NAMES).map(([, name]) => ({
      name,
      size: PAYLOAD.length,
      browser_download_url:
        `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${name}`,
    })),
  };
}

function manifestFor(tag) {
  return {
    tag,
    assets: Object.fromEntries(Object.entries(NAMES).map(([kind, name]) => {
      name = name.replace(TAG, tag);
      return [kind, {
        name, size: PAYLOAD.length, digest: `sha256:${"a".repeat(64)}`,
        url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${name}`,
      }];
    })),
  };
}

function manifestBytes(manifest) {
  return new TextEncoder().encode(JSON.stringify(manifest));
}

function installCache() {
  const entries = new Map();
  Object.defineProperty(globalThis, "caches", {
    configurable: true,
    writable: true,
    value: {
      default: {
        async match(request) {
          const key = typeof request === "string" ? request : request.url;
          const hit = entries.get(key);
          return hit ? hit.clone() : undefined;
        },
        async put(request, response) {
          const key = typeof request === "string" ? request : request.url;
          entries.set(key, response.clone());
        },
      },
    },
  });
  return entries;
}

function installReleaseFetch({ fail = false, release = releaseBody() } = {}) {
  let calls = 0;
  globalThis.fetch = async (input) => {
    calls += 1;
    const url = typeof input === "string" ? input : input.url;
    if (!url.includes("api.github.com")) {
      throw new Error(`unexpected fetch: ${url}`);
    }
    if (fail) return new Response("upstream unavailable", { status: 503 });
    return new Response(JSON.stringify(release), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };
  return () => calls;
}

function fakeObject(bytes) {
  return {
    size: bytes.length,
    etag: ETAG.slice(1, -1),
    httpEtag: ETAG,
    uploaded: new Date("2026-01-02T03:04:05Z"),
    writeHttpMetadata(headers) {
      headers.set("Content-Type", "application/octet-stream");
      headers.set("Cache-Control", "public, max-age=31536000");
    },
  };
}

function bucket(objects = {}) {
  const stored = new Map(
    Object.entries(objects).map(([key, bytes]) => [key, fakeObject(bytes)]),
  );
  return {
    async head(key) {
      return stored.get(key) || null;
    },
    async get(key, options) {
      const object = stored.get(key);
      if (!object) return null;
      let bytes = objects[key];
      const range = options && options.range;
      if (range) bytes = bytes.slice(range.offset, range.offset + range.length);
      return {
        ...object,
        body: new Blob([bytes]).stream(),
      };
    },
  };
}

function assets() {
  const calls = [];
  return {
    calls,
    async fetch(request) {
      const pathname = new URL(request.url).pathname;
      calls.push(pathname);
      return new Response(`asset:${pathname}`, { status: 200 });
    },
  };
}

function makeEnv(objects = {}) {
  return { DOWNLOADS: bucket(objects), ASSETS: assets() };
}

async function run(url, { method = "GET", headers = {}, body, env, consume } = {}) {
  const request = new Request(url, { method, headers, body });
  const pending = [];
  const response = await worker.fetch(request, env, {
    waitUntil(promise) {
      pending.push(promise);
    },
  });
  if (consume) await consume(response);
  await Promise.all(pending);
  return response;
}

test("single byte ranges return 206 with exact bytes and a valid Content-Range", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  const response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { Range: "bytes=2-4" },
    env,
  });

  assert.equal(response.status, 206);
  assert.equal(response.headers.get("content-range"), "bytes 2-4/10");
  assert.equal(response.headers.get("content-length"), "3");
  assert.equal(response.headers.get("accept-ranges"), "bytes");
  assert.equal(response.headers.get("etag"), ETAG);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.equal(await response.text(), "234");
});

test("suffix ranges address the tail without emitting an empty Content-Range", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  let response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { Range: "bytes=-3" },
    env,
  });
  assert.equal(response.status, 206);
  assert.equal(response.headers.get("content-range"), "bytes 7-9/10");
  assert.equal(await response.text(), "789");

  response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { Range: "bytes=-50" },
    env,
  });
  assert.equal(response.status, 206);
  assert.equal(response.headers.get("content-range"), "bytes 0-9/10");
  assert.equal(await response.text(), "0123456789");
});

test("malformed, multi and out-of-bounds ranges return 416 with bytes */size", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  for (const range of ["bytes=10-", "bytes=5-4", "bytes=-0", "bytes=0-1,4-5"]) {
    const response = await run("https://openfocus.top/download/latest/windows-setup", {
      headers: { Range: range },
      env,
    });
    assert.equal(response.status, 416, range);
    assert.equal(response.headers.get("content-range"), "bytes */10", range);
    assert.equal(await response.text(), "", range);
  }
});

test("If-Range only authorises a resume for the same strong ETag", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  let response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { Range: "bytes=2-4", "If-Range": ETAG },
    env,
  });
  assert.equal(response.status, 206);
  assert.equal(await response.text(), "234");

  response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { Range: "bytes=2-4", "If-Range": '"another-release"' },
    env,
  });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("content-range"), null);
  assert.equal(response.headers.get("etag"), ETAG);
  assert.equal(response.headers.get("content-length"), "10");
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.equal(await response.text(), "0123456789");

  response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { Range: "bytes=2-4", "If-Range": `W/${ETAG}` },
    env,
  });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "0123456789");
});

test("If-None-Match returns 304 for the current object", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  const response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { "If-None-Match": ETAG },
    env,
  });
  assert.equal(response.status, 304);
  assert.equal(response.headers.get("etag"), ETAG);
  assert.equal(await response.text(), "");
});

test("HEAD mirrors GET status and headers without a body", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  let response = await run("https://openfocus.top/download/latest/windows-setup", {
    method: "HEAD",
    env,
  });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("content-length"), "10");
  assert.equal(await response.text(), "");

  response = await run("https://openfocus.top/download/latest/windows-setup", {
    method: "HEAD",
    headers: { Range: "bytes=0-3" },
    env,
  });
  assert.equal(response.status, 206);
  assert.equal(response.headers.get("content-range"), "bytes 0-3/10");
  assert.equal(response.headers.get("content-length"), "4");
  assert.equal(await response.text(), "");
});

test("an absent R2 object redirects a plain GET but refuses to guess at a range", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv();

  let response = await run("https://openfocus.top/download/latest/windows-setup", { env });
  assert.equal(response.status, 302);
  assert.equal(
    response.headers.get("location"),
    `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${NAMES["windows-setup"]}`,
  );
  assert.equal(response.headers.get("cache-control"), "no-store");

  response = await run("https://openfocus.top/download/latest/windows-setup", {
    headers: { Range: "bytes=0-3" },
    env,
  });
  assert.equal(response.status, 503);
  assert.equal(response.headers.get("location"), null);
  assert.match(await response.text(), /range/i);
});

test("upstream release failures stay 502 instead of becoming 404", async () => {
  installCache();
  installReleaseFetch({ fail: true });
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  let response = await run("https://openfocus.top/download/latest/windows-setup", { env });
  assert.equal(response.status, 502);
  assert.equal(response.headers.get("cache-control"), "no-store");
  assert.match(await response.text(), /GitHub release API returned 503/);

  response = await run("https://openfocus.top/api/latest", { env });
  assert.equal(response.status, 502);
  assert.match(await response.text(), /503/);
});

test("mirror metadata keeps downloads available when GitHub is rate limited", async () => {
  installCache();
  installReleaseFetch({ fail: true });
  const release = releaseBody();
  const manifest = {
    tag: release.tag_name,
    published: release.published_at,
    assets: Object.fromEntries(Object.entries(NAMES).map(([kind, name]) => {
      const asset = release.assets.find((item) => item.name === name);
      return [kind, { name, size: asset.size, url: asset.browser_download_url }];
    })),
  };
  const env = makeEnv({
    "openfocus-meta/latest-release.json": new TextEncoder().encode(JSON.stringify(manifest)),
    [NAMES["windows-setup"]]: PAYLOAD,
  });
  const latest = await run("https://openfocus.top/api/latest", { env });
  assert.equal(latest.status, 200);
  assert.equal(latest.headers.get("x-openfocus-release-source"), "mirror");
  assert.equal((await latest.json()).tag, TAG);
  const download = await run("https://openfocus.top/download/latest/windows-setup", {
    env, headers: { Range: "bytes=2-4" },
  });
  assert.equal(download.status, 206);
  assert.equal(download.headers.get("content-range"), "bytes 2-4/10");
  assert.equal(await download.text(), "234");
});

test("opted-in updates select the newest version and stable wins ties", async () => {
  for (const [stableTag, previewTag, expected] of [
    ["v1.76.9", "v1.77.0-beta.3", "v1.77.0.999999999.3"],
    ["v1.78.0", "v1.77.0-beta.3", "v1.78.0"],
    ["v1.77.0", "v1.77.0-beta.3", "v1.77.0"],
    ["v1.9.0", "v1.10.0-beta.12", "v1.10.0.999999999.12"],
    ["v1.77", "v1.77.0-beta.3", "v1.77"],
  ]) {
    installCache();
    const stable = manifestFor(stableTag);
    installReleaseFetch({ release: {
      tag_name: stableTag,
      assets: Object.values(stable.assets).map((asset) => ({
        name: asset.name, size: asset.size, browser_download_url: asset.url,
      })),
    } });
    const env = makeEnv({
      "openfocus-meta/latest-release.json": manifestBytes(stable),
      "openfocus-meta/beta-release.json": manifestBytes(manifestFor(previewTag)),
    });
    const response = await run("https://openfocus.top/api/updates?channel=beta", { env });
    assert.equal((await response.json()).tag, expected);
    for (const url of ["/api/latest", "/api/updates", "/api/updates?channel=stable"]) {
      assert.equal((await (await run(`https://openfocus.top${url}`, { env })).json()).tag, stableTag);
    }
  }
});

test("delta metadata and ranges use pinned official tags for stable and beta", async () => {
  installCache();
  const github = installReleaseFetch({ fail: true });
  const stable = manifestFor("v2.0.1");
  const beta = manifestFor("v2.0.2-beta.3");
  const delta = (tag, from, platform = "windows-x64") => ({
    name: `OpenFocus-${tag}-${platform}-from-${from}.ofdelta.zip`,
    size: 4, digest: `sha256:${"b".repeat(64)}`, from, platform,
  });
  const stablePatch = delta(stable.tag, "v2.0.0");
  const betaPatch = delta(beta.tag, "v2.0.2-beta.2");
  const duplicate = delta(stable.tag, "v1.99.0", "macos-arm64");
  stable.deltas = [stablePatch, { ...delta(stable.tag, "v1.99.0"), size: PAYLOAD.length },
    { ...delta(stable.tag, "v1.99.1"), digest: "invalid" }, delta(stable.tag, stable.tag),
    delta(stable.tag, "v2.0.0-beta.1"), delta(stable.tag, "v2.0.0", "linux-x86_64"),
    duplicate, duplicate];
  beta.deltas = [betaPatch, { ...delta(beta.tag, "v2.0.0"), name: "/bad" }];
  const env = makeEnv({
    "openfocus-meta/latest-release.json": manifestBytes(stable),
    "openfocus-meta/beta-release.json": manifestBytes(beta),
    [stablePatch.name]: PAYLOAD.slice(0, 4),
    [betaPatch.name]: PAYLOAD.slice(0, 4),
  });
  for (const [channel, tag, patch] of [["stable", stable.tag, stablePatch], ["beta", beta.tag, betaPatch]]) {
    const metadata = await (await run(`https://openfocus.top/api/updates?channel=${channel}`, { env })).json();
    assert.deepEqual(metadata.deltas, [patch]);
    assert.equal(metadata.actual_tag || metadata.tag, tag);
    const url = `https://openfocus.top/download/releases/${tag}/delta/${patch.from}/${patch.platform}`;
    const head = await run(url, { env, method: "HEAD" });
    assert.equal(head.status, 200);
    assert.equal(head.headers.get("content-length"), "4");
    assert.equal(await head.text(), "");
    const response = await run(url, { env, headers: { Range: "bytes=1-2" } });
    assert.equal(response.status, 206);
    assert.equal(response.headers.get("content-range"), "bytes 1-2/4");
    assert.equal(await response.text(), "12");
  }
  for (const invalid of ["v2.0.1/delta/v2.0.1/windows-x64", "v2.0.1/delta/v2.0.0/windows-x64/",
    "v2.0.2.999999999.3/delta/v2.0.0/windows-x64", "v2.0.1/delta/v2.0.0/windows-setup"]) {
    assert.equal((await run(`https://openfocus.top/download/releases/${invalid}`, { env })).status, 404);
  }
  const missing = await run("https://openfocus.top/download/releases/v2.0.1/delta/v2.0.0/macos-arm64", { env });
  assert.equal(missing.status, 503);
  assert.equal(github(), 0);
  const legacy = await (await run("https://openfocus.top/api/latest", { env })).json();
  assert.equal(legacy.tag, stable.tag);
  assert.equal(Object.hasOwn(legacy, "deltas"), false);
});

test("preview downloads and update aliases work offline", async () => {
  installCache();
  installReleaseFetch({ fail: true });
  const stable = manifestFor(TAG);
  const preview = manifestFor("v1.77.0-beta.3");
  preview.releases = [{ tag_name: preview.tag, body: "Beta notes" }];
  const name = preview.assets["windows-setup"].name;
  const env = makeEnv({
    "openfocus-meta/latest-release.json": manifestBytes(stable),
    "openfocus-meta/beta-release.json": manifestBytes(preview),
    [name]: PAYLOAD,
    [NAMES["windows-setup"]]: PAYLOAD,
  });
  const latest = await run("https://openfocus.top/api/latest", { env });
  assert.equal((await latest.json()).tag, stable.tag);
  for (const [method, headers, status, body] of [
    ["GET", {}, 200, "0123456789"],
    ["HEAD", {}, 200, ""],
    ["GET", { Range: "bytes=2-4" }, 206, "234"],
    ["HEAD", { Range: "bytes=2-4" }, 206, ""],
  ]) {
    const response = await run("https://openfocus.top/download/latest/windows-setup", { env, method, headers });
    assert.equal(response.status, status);
    assert.equal(response.headers.get("cache-control"), "no-store");
    if (status === 206) assert.equal(response.headers.get("content-range"), "bytes 2-4/10");
    assert.equal(await response.text(), body);
  }
  const updates = await run("https://openfocus.top/api/updates?channel=beta", { env });
  const update = await updates.json();
  assert.equal(update.tag, "v1.77.0.999999999.3");
  assert.equal(update.actual_tag, preview.tag);
  assert.equal(update.assets["windows-setup"].name, `OpenFocus-${update.tag}-setup.exe`);
  assert.equal(update.assets["windows-setup"].digest, preview.assets["windows-setup"].digest);
  assert.equal(update.releases[0].tag_name, update.tag);
  const versioned = await run(`https://openfocus.top/download/releases/${TAG}/windows-setup`, { env });
  assert.equal(versioned.status, 200);
  assert.equal(await versioned.text(), "0123456789");
  const betaUrl = `https://openfocus.top/download/releases/${preview.tag}/windows-setup`;
  const aliasUrl = `https://openfocus.top/download/releases/${update.tag}/windows-setup`;
  for (const url of [betaUrl, aliasUrl]) {
    for (const method of ["GET", "HEAD"]) {
      const response = await run(url, { env, method, headers: { Range: "bytes=2-4" } });
      assert.equal(response.status, 206);
      assert.equal(response.headers.get("content-range"), "bytes 2-4/10");
      assert.equal(await response.text(), method === "GET" ? "234" : "");
    }
  }
  for (const tag of ["v1.77.0-beta.0", "v1.77.0-beta.03", "v1.77.0-rc.1", "v1.77.0-beta.3-extra", "v1.77.0.999999999.0", "v1.77.0.999999999.03", "v1.77.0.999999999.3.4", "v1.77.0.999999999.2.999999999.3"]) {
    const response = await run(`https://openfocus.top/download/releases/${tag}/windows-setup`, { env });
    assert.equal(response.status, 404);
  }
  const finalEnv = makeEnv({
    "openfocus-meta/latest-release.json": manifestBytes(manifestFor("v1.77.0")),
    "openfocus-meta/beta-release.json": manifestBytes(preview),
    [name]: PAYLOAD,
  });
  const finalUpdate = await run("https://openfocus.top/api/updates?channel=beta", { env: finalEnv });
  assert.equal((await finalUpdate.json()).tag, "v1.77.0");
  const pinned = await run(aliasUrl, { env: finalEnv });
  assert.equal(await pinned.text(), "0123456789");
});

test("updates fall back to stable for older or unverifiable previews", async () => {
  installReleaseFetch({ fail: true });
  const stable = manifestFor("v1.77.0");
  const older = manifestFor("v1.76.9-beta.4");
  const incomplete = manifestFor("v1.78.0-beta.4");
  delete incomplete.assets["windows-zip"].digest;
  for (const preview of [older, incomplete]) {
    const env = makeEnv({
      "openfocus-meta/latest-release.json": manifestBytes(stable),
      "openfocus-meta/beta-release.json": manifestBytes(preview),
    });
    const response = await run("https://openfocus.top/api/updates?channel=beta", { env });
    assert.deepEqual(await response.json(), stable);
  }
});

test("invalid or missing preview never pollutes the stable edge cache", async () => {
  installCache();
  const calls = installReleaseFetch();
  const valid = manifestFor("v1.77.0-beta.3");
  const invalid = [
    { ...valid, tag: "v1.77.0-rc.1" },
    { ...valid, tag: "v1.77.0-beta.0" },
    { ...valid, assets: { ...valid.assets, "windows-setup": { ...valid.assets["windows-setup"], name: "unverified.exe" } } },
    { ...valid, assets: { ...valid.assets, "windows-setup": { ...valid.assets["windows-setup"], url: "https://example.com/file" } } },
    { ...valid, assets: {} },
  ];
  const previewKey = "openfocus-meta/beta-release.json";
  let response = await run("https://openfocus.top/api/latest", { env: makeEnv({ [previewKey]: manifestBytes(valid) }) });
  assert.equal((await response.json()).tag, TAG);
  for (const bad of invalid) {
    response = await run("https://openfocus.top/api/latest", { env: makeEnv({ [previewKey]: manifestBytes(bad) }) });
    assert.equal((await response.json()).tag, TAG);
  }
  response = await run("https://openfocus.top/api/latest", { env: makeEnv() });
  assert.equal((await response.json()).tag, TAG);
  assert.equal(calls(), 1);
  response = await run("https://openfocus.top/api/updates?channel=other", { env: makeEnv() });
  assert.equal(response.status, 400);
  const poisoned = makeEnv({ "openfocus-meta/latest-release.json": manifestBytes(valid) });
  response = await run("https://openfocus.top/api/updates", { env: poisoned });
  assert.equal(response.status, 503);
});

test("beta channel can use a verified preview when stable metadata is unavailable", async () => {
  const preview = manifestFor("v1.78.0-beta.1");
  const env = makeEnv({ "openfocus-meta/beta-release.json": manifestBytes(preview) });
  assert.equal((await run("https://openfocus.top/api/updates", { env })).status, 503);
  const response = await run("https://openfocus.top/api/updates?channel=beta", { env });
  assert.equal((await response.json()).actual_tag, preview.tag);
});

test("split Windows release is served from its complete, verified mirror", async () => {
  installCache();
  const release = releaseBody();
  release.assets = release.assets.filter((asset) => asset.name !== NAMES["windows-zip"]);
  installReleaseFetch({ release });
  const manifest = {
    tag: TAG,
    assets: Object.fromEntries(Object.entries(NAMES).map(([kind, name]) => [kind, {
      name, size: PAYLOAD.length, digest: `sha256:${"a".repeat(64)}`,
      ...(kind === "windows-zip" ? { source: "r2", url: null } : {
        url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${name}`,
      }),
    }])),
  };
  const metadata = new TextEncoder().encode(JSON.stringify(manifest));
  const env = makeEnv({
    "openfocus-meta/latest-release.json": metadata,
    [NAMES["windows-zip"]]: PAYLOAD,
  });
  const latest = await run("https://openfocus.top/api/latest", { env });
  assert.equal((await latest.json()).assets["windows-zip"].source, "r2");
  const download = await run("https://openfocus.top/download/latest/windows-zip", {
    env, headers: { Range: "bytes=2-4" },
  });
  assert.equal(download.status, 206);
  assert.equal(await download.text(), "234");
  const updates = await run("https://openfocus.top/api/updates", { env });
  assert.equal((await updates.json()).assets["windows-zip"].digest,
               `sha256:${"a".repeat(64)}`);
});

test("a missing split mirror returns 503 instead of redirecting to a nonexistent file", async () => {
  installCache();
  const release = releaseBody();
  release.assets = release.assets.filter((asset) => asset.name !== NAMES["windows-zip"]);
  installReleaseFetch({ release });
  const manifest = {
    tag: TAG,
    assets: Object.fromEntries(Object.entries(NAMES).map(([kind, name]) => [kind, {
      name, size: PAYLOAD.length, digest: `sha256:${"b".repeat(64)}`,
      ...(kind === "windows-zip" ? { source: "r2", url: null } : {
        url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${name}`,
      }),
    }])),
  };
  const env = makeEnv({
    "openfocus-meta/latest-release.json": new TextEncoder().encode(JSON.stringify(manifest)),
  });
  for (const headers of [{}, { Range: "bytes=0-2" }]) {
    const response = await run("https://openfocus.top/download/latest/windows-zip", { env, headers });
    assert.equal(response.status, 503);
    assert.equal(response.headers.get("location"), null);
  }
});

test("an older mirror never supplies assets for a newer GitHub release", async () => {
  installCache();
  const release = releaseBody();
  release.tag_name = "v1.0.1";
  release.assets = release.assets.filter((asset) => asset.name !== NAMES["windows-zip"]);
  installReleaseFetch({ release });
  const manifest = {
    tag: TAG,
    assets: Object.fromEntries(Object.entries(NAMES).map(([kind, name]) => [kind, {
      name, size: PAYLOAD.length, digest: `sha256:${"c".repeat(64)}`,
      ...(kind === "windows-zip" ? { source: "r2", url: null } : {
        url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${name}`,
      }),
    }])),
  };
  const env = makeEnv({
    "openfocus-meta/latest-release.json": new TextEncoder().encode(JSON.stringify(manifest)),
  });
  const latest = await run("https://openfocus.top/api/latest", { env });
  const data = await latest.json();
  assert.equal(data.tag, "v1.0.1");
  assert.equal(data.assets["windows-zip"], null);
  const download = await run("https://openfocus.top/download/latest/windows-zip", { env });
  assert.equal(download.status, 503);
  assert.equal(download.headers.get("Retry-After"), "60");
});


test("invalid mirror metadata cannot redirect downloads", async () => {
  installCache();
  installReleaseFetch({ fail: true });
  const env = makeEnv({
    "openfocus-meta/latest-release.json": new TextEncoder().encode(JSON.stringify({tag: TAG, assets: {}})),
  });
  const response = await run("https://openfocus.top/api/latest", { env });
  assert.equal(response.status, 502);
  assert.match(await response.text(), /GitHub release API returned 503/);
});

test("split mirror metadata without a SHA-256 is rejected", async () => {
  installCache();
  installReleaseFetch({ fail: true });
  const manifest = {
    tag: TAG,
    assets: Object.fromEntries(Object.entries(NAMES).map(([kind, name]) => [kind, {
      name, size: PAYLOAD.length,
      ...(kind === "windows-zip" ? { source: "r2", url: null } : {
        url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${name}`,
      }),
    }])),
  };
  const env = makeEnv({
    "openfocus-meta/latest-release.json": new TextEncoder().encode(JSON.stringify(manifest)),
  });
  const response = await run("https://openfocus.top/api/updates", { env });
  assert.equal(response.status, 503);
});

test("updates serves only the R2 manifest, including optional release notes and digests", async () => {
  const calls = installReleaseFetch({ fail: true });
  const release = releaseBody();
  const manifest = {
    tag: TAG,
    published: release.published_at,
    assets: Object.fromEntries(Object.entries(NAMES).map(([kind, name]) => [kind, {
      name, size: PAYLOAD.length,
      url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${name}`,
      digest: `sha256:${"a".repeat(64)}`,
    }])),
    releases: [{ tag_name: TAG, body: "Release notes" }],
  };
  const key = "openfocus-meta/latest-release.json";
  const env = makeEnv({ [key]: new TextEncoder().encode(JSON.stringify(manifest)) });
  let response = await run("https://openfocus.top/api/updates", { env });
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), manifest);
  response = await run("https://openfocus.top/api/updates", { env, method: "HEAD" });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "");
  assert.equal(calls(), 0);

  manifest.releases = Array.from({ length: 30 }, (_, index) => ({
    tag_name: `v1.0.${index}`,
    body: "Release notes ".repeat(320),
  }));
  const largeManifest = new TextEncoder().encode(JSON.stringify(manifest));
  assert.ok(largeManifest.length > 100000);
  response = await run("https://openfocus.top/api/updates", { env: makeEnv({ [key]: largeManifest }) });
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), manifest);

  delete manifest.releases;
  for (const asset of Object.values(manifest.assets)) delete asset.digest;
  const legacy = makeEnv({ [key]: new TextEncoder().encode(JSON.stringify(manifest)) });
  response = await run("https://openfocus.top/api/updates", { env: legacy });
  assert.deepEqual(await response.json(), manifest);
  for (const unavailable of [makeEnv(), makeEnv({ [key]: new TextEncoder().encode("{}") }), { DOWNLOADS: { get: async () => { throw new Error("R2 unavailable"); } } }]) {
    response = await run("https://openfocus.top/api/updates", { env: unavailable });
    assert.equal(response.status, 503);
    assert.equal(response.headers.get("location"), null);
  }
  response = await run("https://openfocus.top/api/updates", { env, method: "POST" });
  assert.equal(response.status, 405);
  assert.equal(response.headers.get("allow"), "GET, HEAD");
  assert.equal(calls(), 0);
});

test("versioned downloads use only R2 with range, validators and HEAD", async () => {
  const calls = installReleaseFetch({ fail: true });
  const env = makeEnv(Object.fromEntries(Object.values(NAMES).map((name) => [name, PAYLOAD])));
  for (const kind of Object.keys(NAMES)) {
    const url = `https://openfocus.top/download/releases/${TAG}/${kind}`;
    let response = await run(url, { env, headers: { Range: "bytes=2-4" } });
    assert.equal(response.status, 206);
    assert.equal(response.headers.get("content-range"), "bytes 2-4/10");
    assert.equal(await response.text(), "234");
    response = await run(url, { env, method: "HEAD" });
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("etag"), ETAG);
    assert.equal(await response.text(), "");
    response = await run(url, { env, headers: { "If-None-Match": ETAG } });
    assert.equal(response.status, 304);
  }
  const twoPartEnv = makeEnv({ "OpenFocus-v1.10-setup.exe": PAYLOAD });
  const twoPart = await run("https://openfocus.top/download/releases/v1.10/windows-setup", { env: twoPartEnv });
  assert.equal(twoPart.status, 200);
  assert.equal(await twoPart.text(), "0123456789");
  const missing = `https://openfocus.top/download/releases/v9.9.9/windows-setup`;
  for (const method of ["GET", "HEAD"]) {
    const response = await run(missing, { env, method });
    assert.equal(response.status, 503);
    assert.equal(response.headers.get("location"), null);
  }
  for (const path of ["v1.0.0/linux-deb", "v1.0.0-rc1/windows-setup", "v1..0/windows-setup", "v1.0.0/windows-setup/extra"]) {
    const response = await run(`https://openfocus.top/download/releases/${path}`, { env });
    assert.equal(response.status, 404);
  }
  const response = await run(`https://openfocus.top/download/releases/${TAG}/windows-setup`, { env, method: "POST" });
  assert.equal(response.status, 405);
  assert.equal(response.headers.get("allow"), "GET, HEAD");
  assert.equal(calls(), 0);
});

const DEMO_URL = "https://openfocus.top/download/demo-stack/v1.zip";
const DEMO_KEY = "openfocus-demo/demo-stack-v1.zip";

test("demo stack downloads have attachment metadata, validators and byte ranges", async () => {
  const calls = installReleaseFetch({ fail: true });
  const env = makeEnv({ [DEMO_KEY]: PAYLOAD });
  const analyticsCalls = [];
  const analytics = { prepare(sql) { analyticsCalls.push(sql); throw new Error("Unexpected analytics write"); } };
  env.ANALYTICS = env.SITE_ANALYTICS = analytics;

  const full = await run(`${DEMO_URL}?key=openfocus-meta/latest-release.json`, { env });
  assert.equal(full.status, 200);
  assert.equal(full.headers.get("content-disposition"), 'attachment; filename="openfocus-demo-stack-v1.zip"');
  assert.equal(full.headers.get("content-type"), "application/octet-stream");
  assert.equal(full.headers.get("content-length"), "10");
  assert.equal(full.headers.get("last-modified"), "Fri, 02 Jan 2026 03:04:05 GMT");
  assert.equal(full.headers.get("etag"), ETAG);
  assert.equal(full.headers.get("accept-ranges"), "bytes");
  assert.equal(await full.text(), "0123456789");

  const head = await run(DEMO_URL, { env, method: "HEAD" });
  assert.equal(head.status, 200);
  assert.deepEqual([...head.headers], [...full.headers]);
  assert.equal(head.body, null);

  const ranged = await run(DEMO_URL, { env, headers: { Range: "bytes=0-2", "If-Range": ETAG } });
  assert.equal(ranged.status, 206);
  assert.equal(ranged.headers.get("content-range"), "bytes 0-2/10");
  assert.equal(await ranged.text(), "012");

  const conditional = await run(DEMO_URL, { env, headers: { "If-None-Match": ETAG } });
  assert.equal(conditional.status, 304);
  assert.equal(conditional.body, null);
  assert.equal(calls(), 0);
  assert.deepEqual(analyticsCalls, []);
});

test("demo stack routing only accepts GET and HEAD at the fixed path", async () => {
  const env = { DOWNLOADS: { async head() { assert.fail("Unexpected R2 lookup"); } } };
  for (const method of ["POST", "OPTIONS"]) {
    const response = await run(DEMO_URL, { env, method });
    assert.equal(response.status, 405);
    assert.equal(response.headers.get("allow"), "GET, HEAD");
  }
  for (const pathname of ["/download/demo-stack/v1.zip/", "/download/demo-stack/v2.zip", "/download/demo-stack/openfocus-meta/latest-release.json"]) {
    const response = await run(`https://openfocus.top${pathname}`, { env });
    assert.equal(response.status, 404);
  }
});

test("demo stack downloads return retryable errors for missing R2 and object races", async () => {
  const calls = installReleaseFetch({ fail: true });
  const stored = bucket({ [DEMO_KEY]: PAYLOAD });
  const failingHead = { async head() { throw new Error("R2 unavailable"); } };
  for (const DOWNLOADS of [undefined, bucket(), failingHead]) {
    for (const method of ["GET", "HEAD"]) {
      const response = await run(DEMO_URL, { env: { DOWNLOADS }, method });
      assert.equal(response.status, 503);
      assert.equal(response.headers.get("retry-after"), "60");
      assert.equal(response.headers.get("location"), null);
      if (method === "HEAD") assert.equal(response.body, null);
    }
  }
  for (const get of [async () => null, async () => ({ ...await stored.get(DEMO_KEY), httpEtag: '"replacement"' })]) {
    const response = await run(DEMO_URL, { env: { DOWNLOADS: { ...stored, get } } });
    assert.equal(response.status, 503);
    assert.equal(response.headers.get("retry-after"), "60");
  }
  assert.equal(calls(), 0);
});

test("unknown kinds are 404 and non-read methods are 405", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });

  let response = await run("https://openfocus.top/download/latest/linux-deb", { env });
  assert.equal(response.status, 404);

  response = await run("https://openfocus.top/download/latest/windows-setup", {
    method: "POST",
    env,
  });
  assert.equal(response.status, 405);
  assert.equal(response.headers.get("allow"), "GET, HEAD");
});

test("latest metadata is no-store for clients while the edge caches it", async () => {
  installCache();
  const release = releaseBody();
  const installer = release.assets.find((asset) => asset.name === NAMES["windows-setup"]);
  installer.digest = `sha256:${"A".repeat(64)}`;
  const calls = installReleaseFetch({ release });
  const env = makeEnv();

  let response = await run("https://openfocus.top/api/latest", { env });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("cache-control"), "no-store");
  const data = await response.json();
  assert.equal(data.tag, TAG);
  assert.equal(data.assets["windows-setup"].name, NAMES["windows-setup"]);
  assert.equal(data.assets["windows-setup"].digest, installer.digest);
  assert.equal(calls(), 1);

  response = await run("https://openfocus.top/api/latest", { env });
  assert.equal(response.status, 200);
  const cached = await response.json();
  assert.equal(cached.tag, TAG);
  assert.equal(cached.assets["windows-setup"].digest, installer.digest);
  assert.equal(calls(), 1, "the second request should come from the edge cache");
});

test("www canonicalises static paths before they reach the asset binding", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv();

  const response = await run("https://www.openfocus.top/zh/style.css?theme=dark", { env });
  assert.equal(response.status, 301);
  assert.equal(
    response.headers.get("location"),
    "https://openfocus.top/zh/style.css?theme=dark",
  );
  assert.deepEqual(env.ASSETS.calls, []);
});

const FIRST_QR = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAAAABJRU5ErkJggg==", "base64",
);
const REPLACEMENT_QR = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAAAAADRSSBWAAAAC0lEQVR4nGP4/x8AAwAB//wl3FEAAAAASUVORK5CYII=", "base64",
);

test("Community QR routes fetch current PNGs anonymously from fixed account endpoints", async () => {
  const env = makeEnv();
  const calls = [];
  let current = FIRST_QR;
  globalThis.fetch = async (url, options) => {
    calls.push(url);
    assert.equal(options.method, "GET");
    assert.equal(options.redirect, "manual");
    assert.equal(options.credentials, "omit");
    assert.equal(options.cache, "no-store");
    const headers = new Headers(options.headers);
    assert.equal(headers.get("accept"), "image/png");
    for (const header of ["authorization", "cookie", "range", "if-none-match"]) {
      assert.equal(headers.get(header), null);
    }
    return new Response(current, { headers: {
      "Content-Type": "image/png",
      ...(current === FIRST_QR ? { "Content-Length": String(current.length) } : {}),
      "Cache-Control": "public, max-age=3600",
      "Set-Cookie": "qr_fixture=1",
      ETag: '"upstream"',
    } });
  };
  const headers = {
    Authorization: "Bearer incoming",
    Cookie: "session=incoming",
    Range: "bytes=0-10",
    "If-None-Match": '"old"',
  };
  const discordUrl = "https://openfocus.top/discord-qr.png?source=https://external.example";
  const first = await run(discordUrl, { headers, env });
  assert.equal(first.status, 200);
  assert.deepEqual(Buffer.from(await first.arrayBuffer()), FIRST_QR);
  current = REPLACEMENT_QR;
  const replacement = await run(discordUrl, { env });
  assert.equal(replacement.status, 200);
  assert.deepEqual(Buffer.from(await replacement.arrayBuffer()), REPLACEMENT_QR);

  const group = await run("https://openfocus.top/wechat-group.png", { env });
  assert.equal(group.status, 200);
  assert.deepEqual(Buffer.from(await group.arrayBuffer()), REPLACEMENT_QR);
  const official = await run("https://openfocus.top/wechat-official-account.jpg", { env });
  assert.equal(official.status, 200);
  assert.deepEqual(Buffer.from(await official.arrayBuffer()), REPLACEMENT_QR);
  const head = await run("https://www.openfocus.top/discord-qr.png", { method: "HEAD", env });
  assert.equal(head.status, 200);
  assert.equal(head.body, null);
  for (const response of [first, replacement, group, official, head]) {
    assert.equal(response.headers.get("content-type"), "image/png");
    const expectedLength = response === first ? FIRST_QR.length : REPLACEMENT_QR.length;
    assert.equal(response.headers.get("content-length"), String(expectedLength));
    assert.equal(response.headers.get("cache-control"), "no-store");
    assert.equal(response.headers.get("x-content-type-options"), "nosniff");
    for (const header of ["set-cookie", "etag", "location"]) {
      assert.equal(response.headers.get(header), null);
    }
  }
  assert.deepEqual(calls, [
    "https://account.openfocus.top/v1/qr/discord",
    "https://account.openfocus.top/v1/qr/discord",
    "https://account.openfocus.top/v1/qr/wechat-group",
    "https://account.openfocus.top/v1/qr/wechat-official-account",
    "https://account.openfocus.top/v1/qr/discord",
  ]);
  assert.deepEqual(env.ASSETS.calls, []);
});

test("Community QR errors distinguish unpublished codes and never use static assets", async () => {
  const env = makeEnv();
  const url = "https://openfocus.top/discord-qr.png";
  let fetches = 0;
  let status = 404;
  globalThis.fetch = async () => {
    fetches++;
    if (status === 0) throw new Error("connection failed");
    return new Response("internal response", { status, headers: {
      Location: "https://external.example/qr",
      "Set-Cookie": "qr_fixture=1",
    } });
  };
  const denied = await run(url, { method: "POST", env });
  assert.equal(denied.status, 405);
  assert.equal(denied.headers.get("allow"), "GET, HEAD");
  assert.equal(denied.headers.get("cache-control"), "no-store");
  assert.equal(fetches, 0);

  for (const [upstream, expected, message] of [
    [404, 404, "QR code is unpublished"],
    [302, 502, "QR code service is unavailable"],
    [503, 502, "QR code service is unavailable"],
    [0, 502, "QR code service is unavailable"],
  ]) {
    status = upstream;
    const get = await run(url, { env });
    const head = await run(url, { method: "HEAD", env });
    for (const response of [get, head]) {
      assert.equal(response.status, expected);
      assert.equal(response.headers.get("cache-control"), "no-store");
      assert.equal(response.headers.get("content-length"), String(message.length));
      assert.equal(response.headers.get("location"), null);
      assert.equal(response.headers.get("set-cookie"), null);
    }
    assert.equal(await get.text(), message);
    assert.equal(head.body, null);
  }
  assert.deepEqual(env.ASSETS.calls, []);
});

test("WeChat QR proxy rejects oversized, mislabeled and truncated upstream bodies", async () => {
  const env = makeEnv();
  const limit = 512 * 1024;
  let canceled = false;
  const wideQr = Buffer.from(FIRST_QR);
  wideQr.writeUInt32BE(1025, 16);
  for (const [body, headers] of [
    [new ReadableStream({
      start(controller) {
        controller.enqueue(FIRST_QR);
        controller.enqueue(new Uint8Array(limit));
      },
      cancel() { canceled = true; },
    }), {}],
    [FIRST_QR, { "Content-Length": String(limit + 1) }],
    [FIRST_QR, { "Content-Length": String(FIRST_QR.length + 1) }],
    [FIRST_QR, { "Content-Type": "image/jpeg" }],
    [new Uint8Array(FIRST_QR.length), {}],
    [FIRST_QR.subarray(0, -1), {}],
    [wideQr, {}],
  ]) {
    globalThis.fetch = async () => new Response(body, { headers: { "Content-Type": "image/png", ...headers } });
    const response = await run("https://openfocus.top/wechat-group.png", { env });
    assert.equal(response.status, 502);
    assert.equal(response.headers.get("cache-control"), "no-store");
  }
  assert.equal(canceled, true);
  assert.deepEqual(env.ASSETS.calls, []);
});

test("Chinese preference redirects / to /zh/ and other static paths pass through", async () => {
  installCache();
  installReleaseFetch();
  const env = makeEnv();

  let response = await run("https://openfocus.top/", {
    headers: { "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8" },
    env,
  });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("location"), "/zh/");

  response = await run("https://openfocus.top/zh/", { env });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "asset:/zh/");
});

test("explicit English overrides Chinese preferences and persists without browser scripts", async () => {
  const env = makeEnv();
  const response = await run("https://openfocus.top/?lang=en", {
    headers: { "Accept-Language": "zh-CN", Cookie: "lang=zh" },
    env,
  });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "asset:/");
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.equal(response.headers.get("Vary"), "Accept-Language, Cookie");
  assert.match(response.headers.get("Set-Cookie"), /^lang=en; Path=\/; Max-Age=31536000; SameSite=Lax; Secure$/);
});

test("language redirects preserve query parameters and persist the explicit choice", async () => {
  const env = makeEnv();
  let response = await run("https://openfocus.top/?lang=zh&from=account", {
    headers: { "Accept-Language": "en-US", Cookie: "lang=en" },
    env,
  });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/zh/?lang=zh&from=account");
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.match(response.headers.get("Set-Cookie"), /^lang=zh;/);
  assert.deepEqual(env.ASSETS.calls, []);

  response = await run("https://openfocus.top/zh/?lang=en&from=account", { env });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/?lang=en&from=account");
  assert.match(response.headers.get("Set-Cookie"), /^lang=en;/);

  response = await run("https://openfocus.top/?from=account", {
    headers: { "Accept-Language": "zh-CN" }, env,
  });
  assert.equal(response.headers.get("Location"), "/zh/?from=account");
  assert.equal(response.headers.get("Set-Cookie"), null);
});

test("invalid language queries use cookie preference and English responses vary without caching", async () => {
  const env = makeEnv();
  const response = await run("https://openfocus.top/?lang=unknown", {
    headers: { "Accept-Language": "zh-CN", Cookie: "other=1; lang=en" }, env,
  });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("Set-Cookie"), null);
  assert.equal(response.headers.get("Vary"), "Accept-Language, Cookie");
  assert.equal(response.headers.get("Cache-Control"), "no-store");
});

test("HEAD locale pages retain selection headers without an asset body", async () => {
  for (const [pathname, lang] of [["/?lang=en", "en"], ["/zh/?lang=zh", "zh"], ["/ja/?lang=ja", "ja"]]) {
    const response = await run(`https://openfocus.top${pathname}`, {
      method: "HEAD", env: makeEnv(),
    });
    assert.equal(response.status, 200);
    assert.equal(await response.text(), "");
    assert.equal(response.headers.get("Cache-Control"), "no-store");
    assert.match(response.headers.get("Set-Cookie"), new RegExp(`^lang=${lang};`));
  }
});

test("negotiation selects the highest-priority supported language", async () => {
  for (const [header, expected] of [
    ["fr-CA,zh-CN;q=0.9,en;q=0.8", "/fr/"],
    ["sv-SE,pt-BR;q=0.9,fr;q=0.8", "/pt/"],
    ["ja;q=0.4,ko-KR;q=0.8", "/ko/"],
    ["fr;q=0,en;q=0.5", null],
    ["sv-SE,cs;q=0.8", null],
  ]) {
    const response = await run("https://openfocus.top/", {
      headers: { "Accept-Language": header }, env: makeEnv(),
    });
    assert.equal(response.headers.get("Location"), expected);
    assert.equal(response.status, expected ? 302 : 200);
  }
});

test("localized paths take precedence over cookies and browser languages", async () => {
  const env = makeEnv();
  const headers = { Cookie: "lang=de", "Accept-Language": "ja-JP" };
  let response = await run("https://openfocus.top/", { headers, env });
  assert.equal(response.headers.get("Location"), "/de/");
  assert.equal(response.headers.get("Set-Cookie"), null);

  response = await run("https://openfocus.top/ru/?lang=unknown", { headers, env });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "asset:/ru/");
  assert.equal(response.headers.get("Set-Cookie"), null);
  assert.equal(response.headers.get("Vary"), null);

  response = await run("https://openfocus.top/ru?lang=nl&ref=manual", { headers, env });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/nl/?lang=nl&ref=manual");
  assert.match(response.headers.get("Set-Cookie"), /^lang=nl;/);
});

test("contributors pages negotiate languages consistently with homepages", async () => {
  const env = makeEnv();
  let response = await run("https://openfocus.top/contributors/", {
    headers: { "Accept-Language": "it-IT,zh;q=0.9,en;q=0.8" },
    env,
  });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/it/contributors/");

  response = await run("https://openfocus.top/contributors", {
    headers: { "Accept-Language": "en-US" },
    env,
  });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/contributors/");

  response = await run("https://openfocus.top/contributors/?lang=en", {
    headers: { "Accept-Language": "zh-CN", Cookie: "lang=zh" },
    env,
  });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "asset:/contributors/");
  assert.equal(response.headers.get("Vary"), "Accept-Language, Cookie");
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.match(response.headers.get("Set-Cookie"), /^lang=en; Path=\/; Max-Age=31536000; SameSite=Lax; Secure$/);

  response = await run("https://openfocus.top/zh/contributors/?lang=en&ref=gh", { env });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/contributors/?lang=en&ref=gh");
  assert.match(response.headers.get("Set-Cookie"), /^lang=en;/);

  response = await run("https://openfocus.top/pl/contributors", {
    headers: { Cookie: "lang=fr", "Accept-Language": "es" }, env,
  });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/pl/contributors/");

  response = await run("https://openfocus.top/pl/contributors/", { env });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "asset:/pl/contributors/");
});

test("privacy routes keep readers on the policy when switching language", async () => {
  const env = makeEnv();
  let response = await run("https://openfocus.top/privacy", {
    headers: { Cookie: "lang=ja", "Accept-Language": "en" }, env,
  });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/ja/privacy/");
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.equal(response.headers.get("Vary"), "Accept-Language, Cookie");

  response = await run("https://openfocus.top/ja/privacy/", {
    headers: { Cookie: "lang=fr" }, env,
  });
  assert.equal(response.status, 200);
  assert.equal(await response.text(), "asset:/ja/privacy/");

  response = await run("https://openfocus.top/ja/privacy/?lang=zh&from=policy", { env });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("Location"), "/zh/privacy/?lang=zh&from=policy");
  assert.match(response.headers.get("Set-Cookie"), /^lang=zh;/);
});

test("contributors API serves sanitized JSON from R2, caches at edge, and excludes maintainer accounts", async () => {
  installCache();
  const payload = {
    excluded_authors: ["Xinzhe99"],
    opt_out_authors: ["optedOutUser"],
    excluded_issues: [999],
    contributors: [
      {
        handle: "Xinzhe99",
        platform: "GitHub",
        url: "https://github.com/Xinzhe99",
        contributions: [{ issue: 1, version: "v1.0", date: "2026-01-01", en: "self", zh: "自提" }],
      },
      {
        handle: "optedOutUser",
        platform: "GitHub",
        url: "https://github.com/optedOutUser",
        contributions: [{ issue: 2, version: "v1.0", date: "2026-01-01", en: "optout", zh: "退出" }],
      },
      {
        handle: "dependabot[bot]",
        platform: "GitHub",
        url: "https://github.com/dependabot",
        contributions: [{ issue: 3, version: "v1.0", date: "2026-01-01", en: "bot", zh: "bot" }],
      },
      {
        handle: "AlanRockefeller",
        platform: "GitHub",
        url: "https://github.com/AlanRockefeller",
        contributions: [
          { issue: 329, version: "next", date: "2026-11-28", en: "Fix regression", zh: "修复回归" },
          { issue: 999, version: "next", date: "2026-11-28", en: "Hidden issue", zh: "隐藏" },
        ],
      },
    ],
  };
  const key = "openfocus-meta/contributors.json";
  const env = makeEnv({ [key]: new TextEncoder().encode(JSON.stringify(payload)) });

  let response = await run("https://openfocus.top/api/contributors", { env });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.equal(response.headers.get("X-Content-Type-Options"), "nosniff");
  assert.equal(response.headers.get("X-OpenFocus-Contributors-Source"), "r2");
  const data = await response.json();
  assert.equal(data.contributors.length, 1);
  assert.equal(data.contributors[0].handle, "AlanRockefeller");
  assert.deepEqual(data.contributors[0].contributions.map((c) => c.issue), [329]);

  const head = await run("https://openfocus.top/api/contributors", { method: "HEAD", env: makeEnv() });
  assert.equal(head.status, 200);
  assert.equal(await head.text(), "");

  installCache();
  assert.equal((await run("https://openfocus.top/api/contributors", { env: makeEnv() })).status, 404);
  assert.equal((await run("https://openfocus.top/api/contributors", {
    env: makeEnv({ [key]: new TextEncoder().encode("{not-json") }),
  })).status, 503);
  const denied = await run("https://openfocus.top/api/contributors", { method: "POST", env });
  assert.equal(denied.status, 405);
  assert.equal(denied.headers.get("Allow"), "GET, HEAD");
});


function analyticsDb() {
  const writes = [];
  const batches = [];
  return {
    writes, batches,
    prepare(sql) {
      return {
        sql, values: [],
        bind(...values) { this.values = values; return this; },
        async run() { writes.push({ sql: this.sql, values: this.values }); return { success: true }; },
      };
    },
    async batch(statements) {
      batches.push(statements.map(({ sql, values }) => ({ sql, values })));
      return statements.map(() => ({ success: true, results: [] }));
    },
  };
}

test("website traffic counts served homepages without redirects, prefetches or previews", async () => {
  const stats = analyticsDb();
  const env = { SITE_ANALYTICS: stats, ASSETS: {
    async fetch(request) {
      if (request.headers.has("If-None-Match")) return new Response(null, { status: 304 });
      const url = new URL(request.url);
      return new Response("page", { status: url.searchParams.has("missing") ? 404 : 200, headers: { "Content-Type": "text/html" } });
    },
  } };
  const origin = "https://openfocus.top";
  for (const [url, options, status] of [
    [`${origin}/?lang=en`, {}, 200],
    [`${origin}/?lang=zh`, {}, 302],
    [`${origin}/zh/?lang=zh`, {}, 200],
    [`${origin}/fr/`, {}, 200],
    [`${origin}/fr/contributors/`, {}, 200],
    [`${origin}/fr/privacy/`, {}, 200],
    [`${origin}/zh/`, { headers: { "If-None-Match": ETAG } }, 304],
    [`${origin}/`, { method: "HEAD" }, 200],
    [`${origin}/`, { headers: { "Sec-Purpose": "prefetch;prerender" } }, 200],
    [`${origin}/zh/?missing`, {}, 404],
    [`${origin}/404.html`, {}, 200],
    ["https://preview.example.test/", {}, 200],
    ["https://www.openfocus.top/", {}, 301],
  ]) assert.equal((await run(url, { ...options, env })).status, status);
  assert.deepEqual(stats.writes.map(({ values }) => values.slice(1)), Array.from({ length: 4 }, () => [1, 0, 0, 0, 0, 0]));
  env.SITE_ANALYTICS = { prepare() { throw new Error("database down"); } };
  assert.equal(await (await run(`${origin}/`, { env })).text(), "page");
});

test("download analytics counts only successful starts with resolved version, route and source", async () => {
  installCache();
  installReleaseFetch();
  const db = analyticsDb();
  const stats = analyticsDb();
  const env = { ...makeEnv({ [NAMES["windows-zip"]]: PAYLOAD }), ANALYTICS: db, SITE_ANALYTICS: stats };
  const latest = "https://openfocus.top/download/latest/windows-zip";
  const pinned = `https://openfocus.top/download/releases/${TAG}/windows-zip`;
  const consume = async (response) => assert.deepEqual(new Uint8Array(await response.arrayBuffer()), PAYLOAD);
  assert.equal((await run(latest, { env, consume })).status, 200);
  assert.equal((await run(latest, { env, headers: { Range: "bytes=0-2" } })).status, 206);
  assert.equal((await run(latest, { env, headers: { Range: "bytes=2-" } })).status, 206);
  assert.equal((await run(latest, { env, headers: { Range: "bytes=20-" } })).status, 416);
  assert.equal((await run(latest, { env, headers: { "If-None-Match": ETAG } })).status, 304);
  assert.equal((await run(latest, { env, method: "HEAD" })).status, 200);
  assert.equal((await run(pinned, { env })).status, 200);
  assert.equal((await run("https://openfocus.top/download/latest/macos-dmg", { env })).status, 302);
  assert.equal((await run("https://openfocus.top/download/latest/macos-dmg", { env, method: "HEAD" })).status, 302);
  assert.deepEqual(db.writes.map((write) => write.values), [
    [TAG, "windows-zip", "website", "r2"],
    [TAG, "windows-zip", "website", "r2"],
    [TAG, "windows-zip", "in-app", "r2"],
    [TAG, "macos-dmg", "website", "github"],
  ]);
  assert.deepEqual(stats.writes.map(({ values }) => values.slice(1)), [
    [0, 1, 1, 0, 0, 1], [0, 1, 1, 0, 0, 1],
    [0, 0, null, null, null, 1], [0, 1, 0, 1, 0, 1],
  ]);
  assert.match(db.writes[0].sql, /ON CONFLICT.*count = count \+ 1/);
  env.ANALYTICS = { prepare() { throw new Error("database down"); } };
  assert.equal((await run(latest, { env, consume })).status, 200);
  delete env.ANALYTICS;
  assert.equal((await run(latest, { env, consume })).status, 200);
  assert.equal(stats.writes.length, 6);
  assert.equal((await run(latest, { env, headers: { Purpose: "prefetch" } })).status, 200);
  assert.equal((await run("https://preview.example.test/download/latest/windows-zip", { env })).status, 200);
  assert.equal(stats.writes.length, 6);
  assert.equal((await run("https://openfocus.top/api/admin/stats", { env })).status, 503);
});

test("website download totals group Windows and macOS packages and Linux archives", async () => {
  installCache();
  const linux = `OpenFocus-${TAG}-linux-x86_64.tar.gz`;
  const intel = [`OpenFocus-${TAG}-macos-x86_64.dmg`, `OpenFocus-${TAG}-macos-x86_64.zip`];
  const release = releaseBody();
  for (const name of [linux, ...intel]) release.assets.push({
    name, size: PAYLOAD.length,
    browser_download_url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${TAG}/${name}`,
  });
  installReleaseFetch({ release });
  const stats = analyticsDb();
  const env = { ...makeEnv({ [linux]: PAYLOAD }), SITE_ANALYTICS: stats };
  for (const [kind, status] of [["windows-setup", 302], ["windows-zip", 302], ["macos-dmg", 302], ["macos-zip", 302],
    ["macos-intel-dmg", 302], ["macos-intel-zip", 302], ["linux-desktop", 206]]) {
    const headers = kind === "linux-desktop" ? { Range: "bytes=0-1", "User-Agent": "Windows" } : {};
    assert.equal((await run(`https://openfocus.top/download/latest/${kind}`, { env, headers })).status, status);
  }
  assert.deepEqual(stats.writes.map(({ values }) => values.slice(1)), [
    [0, 1, 1, 0, 0, 1], [0, 1, 1, 0, 0, 1], [0, 1, 0, 1, 0, 1],
    [0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1], [0, 1, 0, 0, 1, 1],
  ]);
  env.SITE_ANALYTICS = { prepare() { throw new Error("database down"); } };
  const response = await run("https://openfocus.top/download/latest/linux-desktop", { env, headers: { Range: "bytes=0-1" } });
  assert.equal(response.status, 206);
  assert.equal(await response.text(), "01");
});

test("website download receipts count saved packages and distinct eligible visits on their Beijing dates", { skip: !sqlite }, async (t) => {
  installCache();
  installReleaseFetch();
  const db = new sqlite.DatabaseSync(":memory:");
  t.after(() => db.close());
  db.exec("PRAGMA foreign_keys = ON");
  for (const migration of ["0002_website_traffic.sql", "0003_website_download_platforms.sql", "0004_website_download_completion.sql"]) {
    db.exec(await readFile(new URL(`site/migrations/${migration}`, root), "utf8"));
  }
  db.exec(`INSERT INTO website_traffic_daily (day, page_views, download_starts, download_clicks, download_completions, download_tracking_views)
    VALUES ('2025-12-31', 12, 7, 7, 4, 10)`);
  db.exec(await readFile(new URL("site/migrations/0005_verified_website_downloads.sql", root), "utf8"));

  const beforeMidnight = Date.parse("2026-01-01T15:59:59Z");
  let now = beforeMidnight;
  t.mock.method(Date, "now", () => now);
  const stats = {
    prepare(sql) {
      return { bind: (...values) => ({
        async run() { db.prepare(sql).run(...values); },
        async first() { return db.prepare(sql).get(...values) ?? null; },
      }) };
    },
  };
  const counts = db.prepare(`SELECT download_clicks, download_completions, verified_download_attempts,
    verified_download_completions, verified_download_views, verified_download_converted_views
    FROM website_traffic_daily WHERE day = ?`);
  const totals = (day) => Object.values(counts.get(day));
  const origin = "https://openfocus.top";
  const visitRoute = `${origin}/api/download-verification/visit`;
  const completeRoute = `${origin}/api/download-verification/complete`;
  const latest = `${origin}/download/latest/windows-zip`;
  const env = { ...makeEnv({ [NAMES["windows-zip"]]: PAYLOAD }), SITE_ANALYTICS: stats };
  const visit = await run(visitRoute, { env, method: "POST", headers: { Origin: origin }, body: "" });
  assert.equal(visit.status, 201);
  assert.equal(visit.headers.get("Cache-Control"), "no-store");
  const { visit_id: visitId } = await visit.json();
  const headers = { "X-OpenFocus-Download-Visit": visitId };
  const complete = (receipt, bytes) => run(completeRoute, { env, method: "POST",
    headers: { Origin: origin, "Content-Type": "application/json" }, body: JSON.stringify({ receipt, bytes }) });
  const receiptHeader = "X-OpenFocus-Download-Receipt";

  const ordinary = await run(latest, { env });
  assert.equal(ordinary.headers.get(receiptHeader), null);
  assert.equal(await ordinary.text(), "0123456789");
  assert.deepEqual(totals("2026-01-01"), [1, null, null, null, 1, 0]);
  assert.deepEqual(totals("2025-12-31"), [7, 4, null, null, null, null]);

  const first = await run(latest, { env, headers });
  const firstReceipt = first.headers.get(receiptHeader);
  assert.equal(first.headers.get("Content-Length"), "10");
  assert.equal(await first.text(), "0123456789");
  assert.deepEqual(totals("2026-01-01"), [2, null, 1, 0, 1, 0]);
  assert.ok(firstReceipt);
  assert.equal((await complete(firstReceipt, 3)).status, 404);
  assert.equal((await complete(firstReceipt, 3.5)).status, 400);
  assert.deepEqual(totals("2026-01-01"), [2, null, 1, 0, 1, 0]);

  now += 2_000;
  const repeated = await Promise.all([complete(firstReceipt, 10), complete(firstReceipt, 10)]);
  assert.deepEqual(repeated.map((reply) => reply.status), [204, 204]);
  assert.deepEqual(totals("2026-01-01"), [2, null, 1, 1, 1, 1]);
  const second = await run(latest, { env, headers });
  const secondReceipt = second.headers.get(receiptHeader);
  assert.notEqual(secondReceipt, firstReceipt);
  assert.equal(await second.text(), "0123456789");
  assert.equal((await complete(secondReceipt, 10)).status, 204);
  assert.deepEqual(totals("2026-01-01"), [2, null, 1, 1, 1, 1]);
  assert.deepEqual(totals("2026-01-02"), [1, null, 1, 1, null, null]);

  for (const [url, options, status] of [
    [latest, { headers: { ...headers, Range: "bytes=0-" } }, 206],
    [latest, { headers: { ...headers, Range: "bytes=2-", "If-Range": '"old"' } }, 200],
    [latest, { method: "HEAD", headers }, 200],
    [latest, { headers: { ...headers, "If-None-Match": ETAG } }, 304],
    [latest, { headers: { ...headers, Purpose: "prefetch" } }, 200],
    [latest, { headers: { "X-OpenFocus-Download-Visit": crypto.randomUUID() } }, 200],
    [`${origin}/download/latest/macos-dmg`, { headers }, 302],
    [`${origin}/download/latest/linux-desktop`, { headers }, 503],
  ]) {
    const response = await run(url, { env, ...options });
    assert.equal(response.status, status);
    assert.equal(response.headers.get(receiptHeader), null);
    await response.body?.cancel();
  }
  assert.deepEqual(totals("2026-01-02"), [6, null, 3, 1, null, null]);
  env.DOWNLOADS.get = async () => ({ ...fakeObject(PAYLOAD), body: new Blob([PAYLOAD.subarray(0, 3)]).stream() });
  const short = await run(latest, { env, headers });
  assert.equal(await short.text(), "012");
  assert.equal((await complete(short.headers.get(receiptHeader), 3)).status, 404);
  assert.deepEqual(totals("2026-01-02"), [7, null, 4, 1, null, null]);

  now = beforeMidnight + 86_400_000;
  assert.equal((await complete(firstReceipt, 10)).status, 404);
  const afterExpiry = await run(latest, { env, headers });
  assert.equal(afterExpiry.headers.get(receiptHeader), null);
  await afterExpiry.body.cancel();
  const pending = [];
  await worker.scheduled({}, env, { waitUntil(promise) { pending.push(promise); } });
  await Promise.all(pending);
  assert.equal(db.prepare("SELECT COUNT(*) AS count FROM website_download_verification_visits").get().count, 0);
  assert.equal(db.prepare("SELECT COUNT(*) AS count FROM website_download_verification_attempts").get().count, 0);
  assert.deepEqual(totals("2026-01-01"), [2, null, 1, 1, 1, 1]);
  assert.deepEqual(totals("2026-01-02"), [8, null, 4, 1, null, null]);
});

test("download verification rejects cross-origin and oversized reports without blocking the native file", async () => {
  installCache();
  installReleaseFetch();
  const broken = { prepare() { throw new Error("analytics unavailable"); } };
  const env = { ...makeEnv({ [NAMES["windows-zip"]]: PAYLOAD }), SITE_ANALYTICS: broken };
  const origin = "https://openfocus.top";
  const visit = `${origin}/api/download-verification/visit`;
  const complete = `${origin}/api/download-verification/complete`;
  assert.equal((await run(visit, { env })).status, 405);
  assert.equal((await run(visit, { env, method: "POST", headers: { Origin: "https://example.test" } })).status, 403);
  assert.equal((await run(visit, { env, method: "POST", headers: { Origin: origin }, body: "unexpected" })).status, 400);
  assert.equal((await run(visit, { env, method: "POST", headers: { Origin: origin } })).status, 503);
  assert.equal((await run(complete, { env, method: "POST", headers: { Origin: origin } })).status, 415);
  assert.equal((await run(complete, { env, method: "POST", headers: { Origin: origin, "Content-Type": "application/json" }, body: "x".repeat(129) })).status, 413);
  const file = await run(`${origin}/download/latest/windows-zip`, { env, headers: { "X-OpenFocus-Download-Visit": crypto.randomUUID() } });
  assert.equal(file.status, 200);
  assert.equal(file.headers.get("X-OpenFocus-Download-Receipt"), null);
  assert.deepEqual(new Uint8Array(await file.arrayBuffer()), PAYLOAD);
});

test("usage accepts only bounded reports and stores no request metadata", async () => {
  const db = analyticsDb();
  const env = { ANALYTICS: db };
  const url = "https://openfocus.top/api/usage";
  const payload = { installation_id: "8d5d5ea6-9e3c-4a5e-9e7d-444444444444", version: "1.2.3", platform: "windows" };
  const post = (value, headers = {}) => run(url, { method: "POST", env, headers: { "Content-Type": "application/json", ...headers }, body: JSON.stringify(value) });
  assert.equal((await run(url, { env })).status, 405);
  assert.equal((await post(payload, { "User-Agent": "private-agent", "CF-Connecting-IP": "192.0.2.1" })).status, 204);
  assert.equal((await post(payload)).status, 204);
  assert.deepEqual(db.batches[0][1].values, Object.values(payload));
  assert.match(db.batches[0][1].sql, /ON CONFLICT.*DO NOTHING/);
  assert.match(db.batches[0][0].sql, /-89 days/);
  for (const version of ["2.1.2", "2.1.2.0", "2.1.2-beta.1", "2.1.2-beta.12"]) {
    assert.equal((await post({ ...payload, version })).status, 204, version);
    assert.deepEqual(db.batches.at(-1)[1].values, [payload.installation_id, version, payload.platform], version);
  }
  assert.equal((await post({ ...payload, filename: "private" })).status, 400);
  assert.equal((await post({ ...payload, installation_id: "8d5d5ea6-9e3c-1a5e-9e7d-444444444444" })).status, 400);
  for (const version of ["1.2.3/extra", "2.1.2-beta.0", "2.1.2-beta.01", "2.1.2-alpha.1", "2.1.2-BETA.1", "2.1.2-beta", "2.1.2-rc.1"]) {
    assert.equal((await post({ ...payload, version })).status, 400, version);
  }
  assert.equal((await post({ ...payload, platform: "other" })).status, 400);
  assert.equal((await post({ ...payload, version: "1".repeat(1100) })).status, 413);
  assert.equal((await run(url, { method: "POST", env, body: "{}" })).status, 415);
  assert.equal((await run(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })).status, 503);
  assert.equal((await post(payload, { "Content-Length": "9999" })).status, 413);
  const failing = { ANALYTICS: { prepare: db.prepare, async batch() { throw new Error("offline"); } } };
  assert.equal((await run(url, { method: "POST", env: failing, headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) })).status, 503);
});

test("private statistics require a configured bearer secret and are read-only", async () => {
  const db = analyticsDb();
  const url = "https://openfocus.top/api/admin/stats";
  const env = { ANALYTICS: db, ANALYTICS_ADMIN_SECRET: "secret-for-test" };
  assert.equal((await run(url, { env: { ANALYTICS: db } })).status, 503);
  assert.equal((await run(url, { env })).status, 401);
  assert.equal((await run(url, { env, headers: { Authorization: "Bearer incorrect" } })).status, 401);
  assert.equal((await run(url, { env, method: "POST" })).status, 405);
  const response = await run(url, { env, headers: { Authorization: "Bearer secret-for-test" } });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("Cache-Control"), "no-store");
  assert.deepEqual(await response.json(), { downloads: [], active_30_days: [] });
  assert.ok(db.batches[0].every(({ sql }) => /^SELECT /.test(sql)));
  assert.match(db.batches[0][1].sql, /COUNT\(DISTINCT installation_id\)/);
});

test("scheduled cleanup removes expired pseudonymous activity", async () => {
  const db = analyticsDb();
  const pending = [];
  await worker.scheduled({}, { ANALYTICS: db }, { waitUntil(promise) { pending.push(promise); } });
  await Promise.all(pending);
  assert.equal(db.writes.length, 1);
  assert.match(db.writes[0].sql, /^DELETE FROM active_installations WHERE day < date\('now', '-89 days'\)$/);
});

test("Linux desktop metadata and downloads preserve historical releases", async () => {
  installCache();
  installReleaseFetch();
  const legacyEnv = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });
  let response = await run("https://openfocus.top/api/latest", { env: legacyEnv });
  assert.equal((await response.json()).assets["linux-desktop"], null);
  response = await run("https://openfocus.top/download/latest/linux-desktop", { env: legacyEnv });
  assert.equal(response.status, 503);
  assert.equal(response.headers.get("location"), null);
  response = await run("https://openfocus.top/download/latest/windows-setup", { env: legacyEnv });
  assert.equal(response.status, 200);

  installCache();
  const tag = "v1.77.0";
  const current = releaseBody();
  current.tag_name = tag;
  current.assets = current.assets.map((asset) => {
    const name = asset.name.replace(TAG, tag);
    return { ...asset, name, browser_download_url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${name}` };
  });
  const name = `OpenFocus-${tag}-linux-x86_64.tar.gz`;
  const linux = { name, size: PAYLOAD.length, digest: `sha256:${"a".repeat(64)}`,
    browser_download_url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${name}` };
  current.assets.push(linux);
  installReleaseFetch({ release: current });
  const env = makeEnv({ [name]: PAYLOAD });
  response = await run("https://openfocus.top/api/latest", { env });
  assert.equal((await response.json()).assets["linux-desktop"].name, name);
  for (const url of ["https://openfocus.top/download/latest/linux-desktop", `https://openfocus.top/download/releases/${tag}/linux-desktop`]) {
    response = await run(url, { env, headers: { Range: "bytes=2-4" } });
    assert.equal(response.status, 206);
    assert.equal(await response.text(), "234");
  }
  installCache();
  linux.browser_download_url += "?redirect=evil";
  response = await run("https://openfocus.top/api/latest", { env });
  assert.equal((await response.json()).assets["linux-desktop"], null);
});

test("Linux mirror metadata preserves other platforms and supports beta", async () => {
  installReleaseFetch({ fail: true });
  for (const tag of ["v1.76.0", "v1.77.0-beta.7", "v1.77.0"]) {
    const beta = tag.includes("-beta.");
    const key = beta ? "openfocus-meta/beta-release.json" : "openfocus-meta/latest-release.json";
    const api = `https://openfocus.top/api/updates${beta ? "?channel=beta" : ""}`;
    const manifest = manifestFor(tag);
    const env = () => makeEnv({ [key]: manifestBytes(manifest) });
    let response = await run(api, { env: env() });
    assert.equal(response.status, 200);
    assert.ok((await response.json()).assets["windows-setup"]);
    const name = `OpenFocus-${tag}-linux-x86_64.tar.gz`;
    manifest.assets["linux-desktop"] = { name, size: PAYLOAD.length,
      url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${name}`,
      digest: `sha256:${"a".repeat(64)}` };
    response = await run(api, { env: env() });
    assert.equal(response.status, 200);
    const downloadEnv = makeEnv({ [name]: PAYLOAD });
    response = await run(`https://openfocus.top/download/releases/${tag}/linux-desktop`,
      { env: downloadEnv, headers: { Range: "bytes=2-4" } });
    assert.equal(response.status, 206);
    assert.equal(await response.text(), "234");
    manifest.assets["linux-desktop"].digest = "sha256:bad";
    response = await run(api, { env: env() });
    assert.equal(response.status, 200);
    const update = await response.json();
    assert.ok(update.assets["windows-setup"]);
    assert.equal(update.assets["linux-desktop"], undefined);
  }
});

test("macOS Intel metadata and downloads preserve historical releases", async () => {
  installCache();
  installReleaseFetch();
  const legacyEnv = makeEnv({ [NAMES["windows-setup"]]: PAYLOAD });
  let response = await run("https://openfocus.top/api/latest", { env: legacyEnv });
  assert.equal((await response.json()).assets["macos-intel-dmg"], null);
  response = await run("https://openfocus.top/download/latest/macos-intel-dmg", { env: legacyEnv });
  assert.equal(response.status, 503);
  assert.equal(response.headers.get("location"), null);
  response = await run("https://openfocus.top/download/latest/windows-setup", { env: legacyEnv });
  assert.equal(response.status, 200);

  installCache();
  const tag = "v2.1.7";
  const current = releaseBody();
  current.tag_name = tag;
  current.assets = current.assets.map((asset) => {
    const name = asset.name.replace(TAG, tag);
    return { ...asset, name, browser_download_url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${name}` };
  });
  const intel = {
    "macos-intel-dmg": `OpenFocus-${tag}-macos-x86_64.dmg`,
    "macos-intel-zip": `OpenFocus-${tag}-macos-x86_64.zip`,
  };
  for (const name of Object.values(intel)) {
    current.assets.push({ name, size: PAYLOAD.length,
      browser_download_url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${name}` });
  }
  installReleaseFetch({ release: current });
  const env = makeEnv({ [intel["macos-intel-zip"]]: PAYLOAD });
  response = await run("https://openfocus.top/api/latest", { env });
  const assets = (await response.json()).assets;
  assert.equal(assets["macos-intel-dmg"].name, intel["macos-intel-dmg"]);
  assert.equal(assets["macos-intel-zip"].name, intel["macos-intel-zip"]);
  response = await run("https://openfocus.top/download/latest/macos-intel-dmg", { env });
  assert.equal(response.status, 302);
  assert.equal(response.headers.get("location"),
    `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${intel["macos-intel-dmg"]}`);
  for (const url of ["https://openfocus.top/download/latest/macos-intel-zip",
    `https://openfocus.top/download/releases/${tag}/macos-intel-zip`]) {
    response = await run(url, { env, headers: { Range: "bytes=2-4" } });
    assert.equal(response.status, 206);
    assert.equal(await response.text(), "234");
  }
});

test("macOS Intel mirror metadata is optional for historical manifests", async () => {
  installReleaseFetch({ fail: true });
  for (const tag of ["v2.1.6", "v2.1.7"]) {
    const manifest = manifestFor(tag);
    const env = () => makeEnv({ "openfocus-meta/latest-release.json": manifestBytes(manifest) });
    let response = await run("https://openfocus.top/api/latest", { env: env() });
    assert.equal(response.status, 200);
    let update = await response.json();
    assert.ok(update.assets["windows-setup"]);
    assert.equal(update.assets["macos-intel-dmg"], undefined);

    const names = {
      "macos-intel-dmg": `OpenFocus-${tag}-macos-x86_64.dmg`,
      "macos-intel-zip": `OpenFocus-${tag}-macos-x86_64.zip`,
    };
    for (const [kind, name] of Object.entries(names)) {
      manifest.assets[kind] = { name, size: PAYLOAD.length, digest: `sha256:${"a".repeat(64)}`,
        url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${name}` };
    }
    response = await run("https://openfocus.top/api/latest", { env: env() });
    assert.equal(response.status, 200);
    update = await response.json();
    assert.equal(update.assets["macos-intel-dmg"].name, names["macos-intel-dmg"]);
    assert.equal(update.assets["macos-intel-zip"].name, names["macos-intel-zip"]);

    manifest.assets["macos-intel-zip"].digest = "sha256:bad";
    response = await run("https://openfocus.top/api/latest", { env: env() });
    assert.equal(response.status, 200);
    update = await response.json();
    assert.ok(update.assets["windows-setup"]);
    assert.equal(update.assets["macos-intel-zip"], undefined);
  }
});

test("macOS Intel deltas require the Intel zip as their full asset", async () => {
  installCache();
  installReleaseFetch({ fail: true });
  const tag = "v2.1.7", base = "v2.1.0";
  const stable = manifestFor(tag);
  const zip = `OpenFocus-${tag}-macos-x86_64.zip`;
  const patch = { name: `OpenFocus-${tag}-macos-x86_64-from-${base}.ofdelta.zip`, size: 4,
    digest: `sha256:${"b".repeat(64)}`, from: base, platform: "macos-x86_64" };
  stable.deltas = [patch];
  const env = () => makeEnv({
    "openfocus-meta/latest-release.json": manifestBytes(stable),
    [patch.name]: PAYLOAD.slice(0, 4),
  });
  let metadata = await (await run("https://openfocus.top/api/updates", { env: env() })).json();
  assert.deepEqual(metadata.deltas, []);

  stable.assets["macos-intel-zip"] = { name: zip, size: PAYLOAD.length, digest: `sha256:${"a".repeat(64)}`,
    url: `https://github.com/Xinzhe99/OpenFocus/releases/download/${tag}/${zip}` };
  metadata = await (await run("https://openfocus.top/api/updates", { env: env() })).json();
  assert.deepEqual(metadata.deltas, [patch]);
  const response = await run(`https://openfocus.top/download/releases/${tag}/delta/${base}/macos-x86_64`,
    { env: env(), headers: { Range: "bytes=1-2" } });
  assert.equal(response.status, 206);
  assert.equal(response.headers.get("content-range"), "bytes 1-2/4");
  assert.equal(await response.text(), "12");
});
