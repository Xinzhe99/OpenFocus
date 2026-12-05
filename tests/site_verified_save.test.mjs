import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

const script = await readFile(new URL('../site/app.js', import.meta.url), 'utf8');
const visit = '/api/download-verification/visit';
const complete = '/api/download-verification/complete';
const download = '/download/latest/windows-zip';
const visitId = '9afc42e3-8558-4133-b85e-a4b6db8f37d7';
const receiptId = 'c88c80f3-7f0a-4a62-b6b9-a01e2fcbf4c9';
const tag = 'v1.78.0';
const filename = `OpenFocus-${tag}-windows-x64.zip`;
const tick = () => new Promise((resolve) => setImmediate(resolve));

async function openHomepage({
  bytes = [1, 2, 3], receipt = receiptId, downloadedName = filename, cancel = false, close,
  prerendering = false, pickerSupported = true, visitStatus = 201,
} = {}) {
  const requests = [];
  const file = [];
  const outcomes = [];
  const id = 'windows-zip';
  const control = { hidden: true };
  const status = { dataset: { saving: 'saving', saved: 'saved', failed: 'failed' }, textContent: '' };
  const button = {
    addEventListener(_event, handler) { this.click = handler; },
    getAttribute() { return this.disabled; },
    setAttribute(_attribute, value) { this.disabled = value; },
    removeAttribute() { delete this.disabled; },
  };
  const packages = { value: id, options: [{ value: id }] };
  const document = {
    prerendering,
    querySelector(selector) {
      return {
        '#verified-save': control, '#verified-package': packages,
        '#verified-save-button': button, '#verified-save-status': status,
      }[selector] || null;
    },
    querySelectorAll(selector) { return selector === '[data-release-tag]' ? [{}] : []; },
    addEventListener(event, handler) {
      assert.equal(event, 'prerenderingchange');
      this.activate = () => { this.prerendering = false; handler(); };
    },
  };
  const window = {};
  if (pickerSupported) window.showSaveFilePicker = async ({ suggestedName }) => {
    outcomes.push('picker');
    assert.equal(suggestedName, filename);
    if (cancel) throw new DOMException('Cancelled', 'AbortError');
    return {
      createWritable: async () => new WritableStream({
        write(chunk) { file.push(...chunk); },
        async close() { await close?.(); outcomes.push('closed'); },
        abort() { outcomes.push('aborted'); },
      }),
    };
  };
  const fetch = async (path, options) => {
    requests.push(path);
    switch (path) {
      case '/api/latest': return Response.json({ tag });
      case '/api/updates?channel=stable':
        return Response.json({ tag, assets: { [id]: { name: filename, size: 3 } } });
      case visit:
        assert.equal(options.method, 'POST');
        assert.equal(options.body, undefined);
        return Response.json({ visit_id: visitId }, { status: visitStatus });
      case download:
        assert.equal(options.headers['X-OpenFocus-Download-Visit'], visitId);
        assert.equal(options.redirect, 'error');
        return new Response(new ReadableStream({
          start(controller) {
            for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
            controller.close();
          },
        }), { headers: { 'Content-Length': '3', 'Content-Disposition': `attachment; filename="${downloadedName}"`,
          ...(receipt ? { 'X-OpenFocus-Download-Receipt': receipt } : {}) } });
      case complete:
        assert.equal(options.method, 'POST');
        assert.deepEqual(JSON.parse(options.body), { receipt: receiptId, bytes: 3 });
        outcomes.push('receipt');
        return new Response(null, { status: 204 });
      default: throw new Error(`Unexpected request ${path}`);
    }
  };
  vm.runInNewContext(script, { document, window, fetch, AbortController, TransformStream });
  await tick();
  return { document, control, button, status, requests, file, outcomes };
}

test('homepage opens the picker immediately and sends the receipt only after file commit', async () => {
  let finishClose;
  const page = await openHomepage({ close: () => new Promise((resolve) => { finishClose = resolve; }) });
  assert.equal(page.control.hidden, false);
  const saving = page.button.click();
  assert.deepEqual(page.outcomes, ['picker']);
  await tick();
  assert.deepEqual(page.file, [1, 2, 3]);
  assert.equal(page.requests.includes(complete), false);
  finishClose();
  await saving;
  assert.deepEqual(page.outcomes, ['picker', 'closed', 'receipt']);
  assert.equal(page.status.textContent, 'saved');
});

test('short and oversized bodies abort without committing or sending a receipt', async () => {
  for (const bytes of [[1, 2], [1, 2, 3, 4]]) {
    const page = await openHomepage({ bytes });
    await page.button.click();
    assert.deepEqual(page.outcomes, ['picker', 'aborted']);
    assert.equal(page.requests.includes(complete), false);
    assert.equal(page.status.textContent, 'failed');
  }
});

test('a newer package of the same size cannot be saved under the previous release name', async () => {
  const page = await openHomepage({ downloadedName: 'OpenFocus-v1.79.0-windows-x64.zip' });
  await page.button.click();
  assert.deepEqual(page.outcomes, ['picker']);
  assert.equal(page.requests.includes(complete), false);
  assert.equal(page.status.textContent, 'failed');
});

test('a rejected file commit does not send a receipt', async () => {
  const page = await openHomepage({ close: () => { throw new DOMException('Blocked', 'AbortError'); } });
  await page.button.click();
  assert.equal(page.requests.includes(complete), false);
  assert.equal(page.status.textContent, 'failed');
});

test('picker cancellation leaves the page ready without requesting the package', async () => {
  const page = await openHomepage({ cancel: true });
  await page.button.click();
  assert.deepEqual(page.outcomes, ['picker']);
  assert.equal(page.requests.includes(download), false);
  assert.equal(page.requests.includes(complete), false);
  assert.equal(page.button.getAttribute(), undefined);
});

test('a response without a receipt can still be saved', async () => {
  const page = await openHomepage({ receipt: null });
  await page.button.click();
  assert.deepEqual(page.file, [1, 2, 3]);
  assert.deepEqual(page.outcomes, ['picker', 'closed']);
  assert.equal(page.requests.includes(complete), false);
  assert.equal(page.status.textContent, 'saved');
});

test('visit creation waits for prerender activation', async () => {
  const page = await openHomepage({ prerendering: true });
  assert.equal(page.control.hidden, true);
  assert.equal(page.requests.includes(visit), false);
  page.document.activate();
  await tick();
  assert.equal(page.control.hidden, false);
  assert.equal(page.requests.filter((request) => request === visit).length, 1);
});

test('verified controls stay hidden with no picker or unavailable visit API', async () => {
  const unsupported = await openHomepage({ pickerSupported: false });
  assert.equal(unsupported.control.hidden, true);
  assert.equal(unsupported.requests.includes(visit), false);
  const unavailable = await openHomepage({ visitStatus: 503 });
  assert.equal(unavailable.control.hidden, true);
});
