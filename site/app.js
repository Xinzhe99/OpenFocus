(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, cls, text, attrs = {}) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined) node[k] = v;
    return node;
  };
  const sameOriginFetch = (url, opts = {}) =>
    fetch(url, { mode: 'same-origin', redirect: 'error', credentials: 'omit', ...opts });
  const fetchJson = async (url, opts) => {
    const res = await (opts?.sameOrigin ? sameOriginFetch(url) : fetch(url, { headers: { accept: 'application/json' } }));
    return res.ok ? res.json() : null;
  };

  const themeBtn = $('#theme');
  if (themeBtn && window.__theme && window.__themeMode) {
    themeBtn.addEventListener('click', () => {
      const order = ['light', 'dark', 'system'];
      window.__theme(order[(order.indexOf(window.__themeMode()) + 1) % order.length]);
    });
    themeBtn.dataset.enhanced = '';
  }

  // The navigation download marker kept for test_theme_state_uses_template_script.
  const dlButtons = Array.from(document.querySelectorAll('[data-url-win]'));
  const applyDownload = () => {
    if (!dlButtons.length) return;
    const os = /Mac/i.test(navigator.userAgent) ? 'mac' : /Win/i.test(navigator.userAgent) ? 'win' : 'linux';
    document.documentElement.dataset.os = os;
    const key = 'url' + os[0].toUpperCase() + os.slice(1);
    dlButtons.forEach((btn) => { if (btn.dataset[key]) btn.href = btn.dataset[key]; });
  };
  applyDownload();

  document.querySelectorAll('.copy').forEach((copyBtn) => {
    const source = copyBtn.closest('.install')?.querySelector('code');
    copyBtn.addEventListener('click', async () => {
      const text = (source ? source.textContent : '').replace(/^\$\s*/, '').trim();
      let ok = false;
      try {
        await navigator.clipboard.writeText(text);
        ok = true;
      } catch {
        const area = el('textarea', '', text, { readOnly: true });
        Object.assign(area.style, { position: 'fixed', opacity: '0' });
        document.body.appendChild(area);
        area.select();
        ok = document.execCommand('copy');
        area.remove();
      }
      if (!ok) return;
      const original = copyBtn.textContent;
      copyBtn.textContent = copyBtn.dataset.copied || original;
      copyBtn.classList.add('done');
      setTimeout(() => { copyBtn.textContent = original; copyBtn.classList.remove('done'); }, 1600);
    });
  });

  const nav = $('#nav'), menuBtn = $('#menu'), languagePicker = $('.langs');
  const closeNav = () => {
    nav.classList.remove('open');
    menuBtn.setAttribute('aria-expanded', 'false');
  };
  if (nav && menuBtn) {
    menuBtn.addEventListener('click', () => {
      const open = nav.classList.toggle('open');
      menuBtn.setAttribute('aria-expanded', String(open));
      if (open && languagePicker) languagePicker.open = false;
    });
    nav.querySelectorAll('.links a').forEach((a) => a.addEventListener('click', closeNav));
    languagePicker?.addEventListener('toggle', () => { if (languagePicker.open) closeNav(); });
    nav.dataset.enhanced = '';
  }
  if (languagePicker) {
    const links = languagePicker.querySelectorAll('a[hreflang]');
    const updateLanguageLinks = () => links.forEach((link) => {
      const target = new URL(link.href);
      target.hash = window.location.hash;
      link.href = target.href;
    });
    updateLanguageLinks();
    window.addEventListener('hashchange', updateLanguageLinks);
    document.addEventListener('click', (e) => {
      if (languagePicker.open && !languagePicker.contains(e.target)) languagePicker.open = false;
    });
  }
  if ((nav && menuBtn) || languagePicker) {
    document.addEventListener('keydown', (e) => {
      if (e.key !== 'Escape') return;
      if (nav && menuBtn && nav.classList.contains('open')) { closeNav(); menuBtn.focus(); }
      if (languagePicker?.open) { languagePicker.open = false; $('summary', languagePicker).focus(); }
    });
  }
  if (nav) {
    const onScroll = () => nav.classList.toggle('scrolled', window.scrollY > 4);
    window.addEventListener('scroll', onScroll, { passive: true });
    onScroll();
  }

  const discordQr = $('#discord-qr');
  if (discordQr) {
    const image = $('img', discordQr);
    const unavailable = () => { discordQr.hidden = true; $('#discord-qr-unavailable').hidden = false; };
    image.addEventListener('error', unavailable, { once: true });
    if (image.complete && !image.naturalWidth) unavailable();
  }

  const downloadId = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

  async function saveVerifiedDownload(handle, kind, asset, visitId) {
    const transfer = new AbortController();
    let receipt, bytes = 0;
    try {
      const response = await sameOriginFetch('/download/latest/' + kind, {
        cache: 'no-store', headers: { 'X-OpenFocus-Download-Visit': visitId }, signal: transfer.signal,
      });
      const length = response.headers.get('Content-Length');
      if (response.status !== 200 || !response.body || !/^\d+$/.test(length || '') || Number(length) !== asset.size ||
          response.headers.get('Content-Disposition') !== `attachment; filename="${asset.name}"`) {
        throw new Error('Unexpected download response');
      }
      receipt = response.headers.get('X-OpenFocus-Download-Receipt');
      const writable = await handle.createWritable();
      const checked = new TransformStream({
        transform(chunk, controller) {
          bytes += chunk.byteLength;
          if (bytes > asset.size) throw new Error('Download exceeds declared length');
          controller.enqueue(chunk);
        },
        flush() { if (bytes !== asset.size) throw new Error('Incomplete download'); },
      });
      await response.body.pipeThrough(checked).pipeTo(writable);
    } catch (error) {
      transfer.abort();
      throw error;
    }
    if (receipt && downloadId.test(receipt)) {
      void sameOriginFetch('/api/download-verification/complete', {
        method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ receipt, bytes }),
      }).catch(() => {});
    }
  }

  async function enableVerifiedSave(tag) {
    const control = $('#verified-save');
    if (!control || typeof window.showSaveFilePicker !== 'function') return;
    if (document.prerendering) {
      await new Promise((resolve) => document.addEventListener('prerenderingchange', resolve, { once: true }));
    }
    const mirror = await fetchJson('/api/updates?channel=stable', { sameOrigin: true });
    if (mirror?.tag !== tag || mirror.actual_tag) return;

    const packages = $('#verified-package');
    for (const option of Array.from(packages.options)) {
      const asset = mirror.assets?.[option.value];
      if (!asset || typeof asset.name !== 'string' || !asset.name.startsWith(`OpenFocus-${tag}-`) ||
          !/^[\w.-]+$/.test(asset.name) || !Number.isSafeInteger(asset.size) || asset.size <= 0) option.remove();
    }
    if (!packages.options.length) return;

    const visit = await sameOriginFetch('/api/download-verification/visit', { method: 'POST', cache: 'no-store' });
    if (visit.status !== 201) return;
    const { visit_id: visitId } = await visit.json();
    if (typeof visitId !== 'string' || !downloadId.test(visitId)) return;

    const button = $('#verified-save-button'), status = $('#verified-save-status');
    button.addEventListener('click', async () => {
      if (button.getAttribute('aria-disabled') === 'true') return;
      const kind = packages.value, asset = mirror.assets[kind];
      button.setAttribute('aria-disabled', 'true');
      status.textContent = '';
      try {
        const handle = await window.showSaveFilePicker({ suggestedName: asset.name });
        status.textContent = status.dataset.saving;
        await saveVerifiedDownload(handle, kind, asset, visitId);
        status.textContent = status.dataset.saved;
      } catch (error) {
        if (error.name !== 'AbortError' || status.textContent) status.textContent = status.dataset.failed;
      } finally {
        button.removeAttribute('aria-disabled');
      }
    });
    control.hidden = false;
  }

  (async () => {
    const releaseTags = document.querySelectorAll('[data-release-tag]');
    if (!releaseTags.length) return;
    try {
      const data = await fetchJson('/api/latest');
      if (!data || typeof data.tag !== 'string' || !/^v\d+(?:\.\d+)*$/.test(data.tag) ||
          data.tag.split('.').some((part) => /^0*999999999$/.test(part)) || data.actual_tag) return;
      releaseTags.forEach((node) => { node.textContent = data.tag + ' · '; });
      const linuxStatus = $('#linux-status'), linuxDownload = $('#linux-download');
      if (linuxStatus && linuxDownload && data.assets && typeof data.assets === 'object') {
        const available = !!data.assets['linux-desktop'];
        linuxStatus.textContent = available ? linuxStatus.dataset.available : linuxStatus.dataset.unavailable;
        linuxDownload.hidden = !available;
        if (available) {
          const dir = `openfocus-${data.tag}`, archive = `OpenFocus-${data.tag}-linux-x86_64.tar.gz`;
          $('#linux-command').textContent = `mkdir ${dir} &&\ntar -xzf ${archive} -C ${dir} &&\ncd ${dir} &&\n./OpenFocus/OpenFocus`;
          $('#linux-install').hidden = false;
        }
      }
      document.querySelectorAll('a[data-kind]').forEach((a) => {
        const asset = data.assets?.[a.dataset.kind];
        if (!asset?.url) return;
        a.href = '/download/latest/' + a.dataset.kind;
        const size = a.querySelector('span');
        if (size && asset.size) size.textContent += ' · ' + Math.max(1, Math.round(asset.size / 1000000)) + ' MB';
      });
      dlButtons.forEach((btn) => {
        if (data.assets?.['windows-setup']) btn.dataset.urlWin = '/download/latest/windows-setup';
        if (data.assets?.['macos-dmg']) btn.dataset.urlMac = '/download/latest/macos-dmg';
      });
      applyDownload();
      void enableVerifiedSave(data.tag).catch(() => {});
    } catch {}
  })();

  (async () => {
    const table = $('#contrib-table'), container = $('#contrib-rows');
    if (!table || !container) return;
    const lang = table.dataset.lang === 'zh' ? 'zh' : 'en';
    const repo = table.dataset.repo || 'https://github.com/Xinzhe99/OpenFocus';
    const nextLabel = table.dataset.next || 'Next (main)', moreFmt = table.dataset.more || '{n} more';
    const statsFmt = table.dataset.statsFmt || '';
    const profileRe = /^https:\/\/github\.com\/[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$/, tagRe = /^v[0-9]+(?:\.[0-9]+)*$/;
    const buildItemsList = (entries) => {
      const ul = el('ul', 'contrib-items');
      for (const entry of entries) {
        const issueNum = Number(entry?.issue), ver = typeof entry?.version === 'string' ? entry.version.trim() : '';
        const text = typeof entry?.[lang] === 'string' ? entry[lang].trim() : '';
        if (!Number.isSafeInteger(issueNum) || issueNum <= 0 || !text || (ver !== 'next' && !tagRe.test(ver))) continue;
        const li = el('li', 'contrib-item');
        li.append(
          el('a', ver === 'next' ? 'contrib-ver is-next' : 'contrib-ver', ver === 'next' ? nextLabel : ver,
            { rel: 'noopener', href: ver === 'next' ? `${repo}/commits/main` : `${repo}/releases/tag/${ver}` }),
          el('span', 'contrib-text', text, { lang: table.dataset.lang !== lang ? lang : undefined }),
          el('a', 'contrib-issue', `#${issueNum}`, { rel: 'noopener', href: `${repo}/issues/${issueNum}` }),
        );
        ul.appendChild(li);
      }
      return ul;
    };
    try {
      const data = await fetchJson('/api/contributors');
      if (!Array.isArray(data?.contributors) || !data.contributors.length) return;
      const rows = [];
      let totalChanges = 0;
      for (const person of data.contributors) {
        const handle = typeof person?.handle === 'string' ? person.handle.trim() : '';
        const url = typeof person?.url === 'string' ? person.url.trim() : '';
        const items = Array.isArray(person?.contributions) ? person.contributions : [];
        if (!handle || !profileRe.test(url) || !items.length) continue;
        const row = el('div', 'contrib-row'), who = el('div', 'contrib-who'), changes = el('div', 'contrib-changes');
        who.append(
          el('a', 'contrib-handle', `@${handle}`, { href: url, rel: 'noopener' }),
          el('span', 'contrib-tag', typeof person.platform === 'string' && person.platform.trim() ? person.platform.trim() : 'GitHub'),
        );
        const headList = buildItemsList(items.slice(0, 3)), tail = items.slice(3);
        changes.appendChild(headList);
        totalChanges += headList.childElementCount;
        if (tail.length) {
          const details = el('details', 'contrib-more'), tailList = buildItemsList(tail);
          details.append(el('summary', '', moreFmt.replace('{n}', String(tail.length))), tailList);
          changes.appendChild(details);
          totalChanges += tailList.childElementCount;
        }
        row.append(who, changes);
        rows.push(row);
      }
      if (!rows.length) return;
      container.replaceChildren(...rows);
      const statsEl = $('#contrib-stats');
      if (statsEl && statsFmt) {
        statsEl.textContent = statsFmt.replace('{people}', String(rows.length)).replace('{changes}', String(totalChanges));
      }
    } catch {}
  })();
})();
