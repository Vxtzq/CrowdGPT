#!/usr/bin/env node
/**
 * Zero-dependency headless Chromium (CDP) auditable QA browser recorder.
 *
 * Drives real Chromium over Chrome DevTools Protocol (native Node WebSocket) with real mouse
 * moves, clicks, typing, screen navigation, and live SSE/WebSocket events, capturing real browser
 * frames via Page.startScreencast into H.264 MP4 videos via ffmpeg.
 *
 * Usage:
 *   node scripts/qa_record_browser.mjs --info /path/visual_servers.json --out-dir /path/qa_videos
 */

import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

function findChrome() {
  const candidates = [
    process.env.CROWDGPT_QA_CHROME,
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
    '/usr/bin/google-chrome',
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  const pwDir = path.join(os.homedir(), '.cache', 'ms-playwright');
  if (fs.existsSync(pwDir)) {
    for (const entry of fs.readdirSync(pwDir).sort().reverse()) {
      if (entry.startsWith('chromium-')) {
        const bin = path.join(pwDir, entry, 'chrome-linux64', 'chrome');
        if (fs.existsSync(bin)) return bin;
      }
    }
  }
  throw new Error('No Chromium/Chrome binary found (set CROWDGPT_QA_CHROME or install chromium)');
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

class CdpSession {
  constructor(wsUrl) {
    this.wsUrl = wsUrl;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();
  }
  async connect() {
    this.ws = new WebSocket(this.wsUrl);
    await new Promise((res, rej) => {
      this.ws.addEventListener('open', res, { once: true });
      this.ws.addEventListener('error', rej, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(String(ev.data));
      if (msg.id) {
        const p = this.pending.get(msg.id);
        if (p) {
          this.pending.delete(msg.id);
          if (msg.error) p.rej(new Error(`${msg.error.message} (${msg.error.code})`));
          else p.res(msg.result);
        }
      } else if (msg.method) {
        const arr = this.listeners.get(msg.method) || [];
        for (const fn of arr) fn(msg.params);
      }
    });
  }
  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((res, rej) => {
      this.pending.set(id, { res, rej });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }
  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, []);
    this.listeners.get(method).push(fn);
  }
  close() {
    try { this.ws.close(); } catch (_) {}
  }
}

class BrowserRecorder {
  constructor(chromeBin, width = 1280, height = 800) {
    this.chromeBin = chromeBin;
    this.width = width;
    this.height = height;
    this.frames = [];
    this.recording = false;
    this.frameDir = null;
    this.cursorX = 640;
    this.cursorY = 400;
  }

  async start() {
    this.userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'crowdgpt-qa-chrome-'));
    this.proc = spawn(this.chromeBin, [
      '--headless=new',
      '--no-sandbox',
      '--disable-gpu',
      '--disable-dev-shm-usage',
      '--remote-debugging-port=0',
      `--user-data-dir=${this.userDir}`,
      `--window-size=${this.width},${this.height}`,
      'about:blank',
    ], { stdio: ['ignore', 'pipe', 'pipe'] });

    // Parse DevTools listening URL from stderr
    let wsBrowser = null;
    const deadline = Date.now() + 15000;
    let stderrBuf = '';
    this.proc.stderr.on('data', chunk => { stderrBuf += chunk.toString('utf8'); });
    while (Date.now() < deadline) {
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) { wsBrowser = m[1]; break; }
      await sleep(50);
    }
    if (!wsBrowser) throw new Error('Chrome DevTools never started:\n' + stderrBuf);

    const port = new URL(wsBrowser).port;
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const pageTarget = targets.find(t => t.type === 'page');
    if (!pageTarget) throw new Error('No page target found');

    this.cdp = new CdpSession(pageTarget.webSocketDebuggerUrl);
    await this.cdp.connect();
    await this.cdp.send('Page.enable');
    await this.cdp.send('Runtime.enable');
    await this.cdp.send('Emulation.setDeviceMetricsOverride', {
      width: this.width, height: this.height, deviceScaleFactor: 1, mobile: false,
    });

    this.cdp.on('Page.screencastFrame', async (params) => {
      try {
        await this.cdp.send('Page.screencastFrameAck', { sessionId: params.sessionId });
        if (!this.recording || !this.frameDir) return;
        const idx = this.frames.length;
        const p = path.join(this.frameDir, `f${String(idx).padStart(5, '0')}.jpg`);
        fs.writeFileSync(p, Buffer.from(params.data, 'base64'));
        this.frames.push({ path: p, ts: Date.now() });
      } catch (_) {}
    });
  }

  async stop() {
    if (this.cdp) this.cdp.close();
    if (this.proc) {
      this.proc.kill('SIGTERM');
      await sleep(200);
      try { this.proc.kill('SIGKILL'); } catch (_) {}
    }
    if (this.userDir) fs.rmSync(this.userDir, { recursive: true, force: true });
  }

  async evalJs(expression) {
    const r = await this.cdp.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw new Error('JS error: ' + JSON.stringify(r.exceptionDetails));
    return r.result ? r.result.value : undefined;
  }

  async injectQaHud(title) {
    await this.evalJs(`(() => {
      if (!document.getElementById('__qa_hud')) {
        const hud = document.createElement('div');
        hud.id = '__qa_hud';
        hud.style.cssText = 'position:fixed;bottom:14px;right:14px;z-index:999999;background:rgba(15,23,42,0.92);color:#f8fafc;border:1px solid #38bdf8;border-radius:8px;padding:8px 14px;font:600 13px/1.35 system-ui,sans-serif;box-shadow:0 8px 24px rgba(0,0,0,0.45);pointer-events:none;max-width:460px;';
        hud.innerHTML = '<div style="font-size:10px;color:#38bdf8;letter-spacing:0.06em;text-transform:uppercase;margin-bottom:2px;">' + ${JSON.stringify(title)} + '</div><div id="__qa_step">Starting...</div>';
        document.body.appendChild(hud);
      }
      if (!document.getElementById('__qa_cur')) {
        const cur = document.createElement('div');
        cur.id = '__qa_cur';
        cur.style.cssText = 'position:fixed;left:640px;top:400px;width:18px;height:18px;margin:-9px 0 0 -9px;border-radius:50%;background:rgba(56,189,248,0.35);border:2.5px solid #38bdf8;box-shadow:0 0 10px rgba(56,189,248,0.8);z-index:999999;pointer-events:none;transition:left 0.18s ease,top 0.18s ease,transform 0.12s ease;';
        document.body.appendChild(cur);
      }
    })()`);
  }

  async hudStep(title, text) {
    await this.injectQaHud(title);
    await this.evalJs(`(() => { const el = document.getElementById('__qa_step'); if (el) el.textContent = ${JSON.stringify(text)}; })()`);
    await this.snapNow();
  }

  async startRecording() {
    this.frameDir = fs.mkdtempSync(path.join(os.tmpdir(), 'crowdgpt-qa-bframes-'));
    this.frames = [];
    this.recording = true;
    await this.cdp.send('Page.startScreencast', { format: 'jpeg', quality: 88, maxWidth: this.width, maxHeight: this.height, everyNthFrame: 1 });
    await this.snapNow();
  }

  async snapNow() {
    if (!this.recording || !this.frameDir) return;
    const r = await this.cdp.send('Page.captureScreenshot', { format: 'jpeg', quality: 88 });
    const idx = this.frames.length;
    const p = path.join(this.frameDir, `f${String(idx).padStart(5, '0')}.jpg`);
    fs.writeFileSync(p, Buffer.from(r.data, 'base64'));
    this.frames.push({ path: p, ts: Date.now() });
  }

  async stopRecording(outMp4) {
    await this.snapNow();
    this.recording = false;
    try { await this.cdp.send('Page.stopScreencast'); } catch (_) {}
    fs.mkdirSync(path.dirname(outMp4), { recursive: true });

    const lines = [];
    for (let i = 0; i < this.frames.length; i++) {
      const f = this.frames[i];
      const next = this.frames[i + 1];
      let dur = next ? (next.ts - f.ts) / 1000 : 1.5;
      dur = Math.max(0.05, Math.min(dur, 2.0));
      lines.push(`file '${f.path}'\nduration ${dur.toFixed(3)}\n`);
    }
    lines.push(`file '${this.frames[this.frames.length - 1].path}'\n`);
    const listFile = path.join(this.frameDir, 'frames.txt');
    fs.writeFileSync(listFile, lines.join(''));

    const res = spawnSync('ffmpeg', [
      '-y', '-f', 'concat', '-safe', '0', '-i', listFile,
      '-vf', 'fps=20,format=yuv420p',
      '-c:v', 'libx264', '-preset', 'fast', '-crf', '22',
      '-movflags', '+faststart', outMp4,
    ], { encoding: 'utf8' });
    fs.rmSync(this.frameDir, { recursive: true, force: true });
    this.frameDir = null;
    if (res.status !== 0) throw new Error('ffmpeg failed:\n' + res.stderr);
    return outMp4;
  }

  async navigate(url) {
    await this.cdp.send('Page.navigate', { url });
    await sleep(600);
    await this.waitUntil(() => this.evalJs("document.readyState === 'complete'"), 10000);
    await sleep(250);
  }

  async waitUntil(pred, timeoutMs = 60000, stepMs = 150) {
    const end = Date.now() + timeoutMs;
    while (Date.now() < end) {
      if (await pred()) return true;
      await sleep(stepMs);
    }
    return false;
  }

  async dismissMotdIfShown(waitMs = 0) {
    if (waitMs > 0) {
      await this.waitUntil(() => this.evalJs("!!document.querySelector('#motd-overlay.show #motd-close')"), waitMs, 100);
    }
    const shown = await this.evalJs("!!document.querySelector('#motd-overlay.show #motd-close')");
    if (shown) {
      await this.moveAndClick('#motd-close', 350, true);
    }
  }

  async moveAndClick(selector, pauseAfterMs = 450, skipMotdCheck = false) {
    if (!skipMotdCheck && selector !== '#motd-close') {
      await this.dismissMotdIfShown(0);
    }
    const box = await this.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      if (!el) return null;
      el.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = el.getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    })()`);
    if (!box) throw new Error('Selector not found: ' + selector);
    await this.evalJs(`(() => { const c = document.getElementById('__qa_cur'); if (c) { c.style.left = ${box.x} + 'px'; c.style.top = ${box.y} + 'px'; } })()`);
    await this.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: box.x, y: box.y });
    await sleep(220);
    await this.evalJs(`(() => { const c = document.getElementById('__qa_cur'); if (c) c.style.transform = 'scale(1.5)'; })()`);
    await this.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', x: box.x, y: box.y, button: 'left', clickCount: 1 });
    await this.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: box.x, y: box.y, button: 'left', clickCount: 1 });
    await sleep(120);
    await this.evalJs(`(() => { const c = document.getElementById('__qa_cur'); if (c) c.style.transform = 'scale(1)'; })()`);
    await this.snapNow();
    await sleep(pauseAfterMs);
  }

  async clearAndType(selector, text) {
    await this.moveAndClick(selector, 120);
    await this.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      el.focus(); el.value = ''; el.dispatchEvent(new Event('input', {bubbles:true}));
    })()`);
    const step = Math.max(1, Math.ceil(text.length / 8));
    for (let i = 0; i < text.length; i += step) {
      await this.cdp.send('Input.insertText', { text: text.slice(i, i + step) });
      await sleep(55);
    }
    await this.snapNow();
    await sleep(220);
  }

  async selectOption(selector, value) {
    await this.dismissMotdIfShown(0);
    const meta = await this.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      if (!el) return null;
      el.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = el.getBoundingClientRect();
      return {
        x: r.left + r.width / 2,
        y: r.top + r.height / 2,
        left: r.left,
        top: r.top,
        bottom: r.bottom,
        width: r.width,
        cur: el.value,
      };
    })()`);
    if (!meta) throw new Error('Selector not found: ' + selector);

    // 1. Move cursor onto the <select> box and click it visually.
    await this.evalJs(`(() => { const c = document.getElementById('__qa_cur'); if (c) { c.style.left = ${meta.x} + 'px'; c.style.top = ${meta.y} + 'px'; } })()`);
    await this.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: meta.x, y: meta.y });
    await sleep(220);

    // 2. Render a flicker-free DOM mirror of the real <select> options directly under the control.
    //    (Headless Chromium's native OS <select> popup renders in a separate compositor layer that
    //    flickers or disappears in CDP Page.startScreencast frames, while this mirror displays the
    //    exact live DOM <option> texts, values, disabled states, and selection.)
    const targetBox = await this.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      const cur = document.getElementById('__qa_cur');
      if (cur) cur.style.transform = 'scale(1.45)';
      el.focus();
      el.style.outline = '2px solid #38bdf8';
      el.style.outlineOffset = '2px';

      const prev = document.getElementById('__qa_dropdown');
      if (prev) prev.remove();

      const r = el.getBoundingClientRect();
      const menu = document.createElement('div');
      menu.id = '__qa_dropdown';
      const maxH = Math.min(280, Math.max(120, window.innerHeight - r.bottom - 20));
      const openUp = (window.innerHeight - r.bottom) < 160 && r.top > 200;
      menu.style.cssText = [
        'position:fixed',
        'left:' + Math.round(r.left) + 'px',
        openUp ? ('bottom:' + Math.round(window.innerHeight - r.top + 4) + 'px') : ('top:' + Math.round(r.bottom + 4) + 'px'),
        'min-width:' + Math.round(Math.max(r.width, 220)) + 'px',
        'max-width:420px',
        'max-height:' + maxH + 'px',
        'overflow-y:auto',
        'z-index:999998',
        'background:#0f172a',
        'color:#f8fafc',
        'border:1.5px solid #38bdf8',
        'border-radius:8px',
        'padding:4px',
        'box-shadow:0 14px 32px rgba(0,0,0,0.65)',
        'font:500 13px/1.35 system-ui,-apple-system,sans-serif',
      ].join(';');

      let targetRect = null;
      for (const opt of Array.from(el.options)) {
        const row = document.createElement('div');
        row.dataset.val = opt.value;
        const isCurrent = opt.value === el.value;
        const isDisabled = !!opt.disabled;
        row.style.cssText = [
          'display:flex',
          'align-items:center',
          'justify-content:space-between',
          'gap:10px',
          'padding:7px 10px',
          'border-radius:5px',
          'white-space:nowrap',
          'overflow:hidden',
          'text-overflow:ellipsis',
          isDisabled ? 'color:#64748b;opacity:0.6;' : 'color:#e2e8f0;',
          isCurrent ? 'background:rgba(148,163,184,0.16);font-weight:600;' : '',
        ].join(';');
        const label = document.createElement('span');
        label.textContent = opt.textContent || opt.value;
        const mark = document.createElement('span');
        mark.className = '__qa_mark';
        mark.style.cssText = 'font-size:11px;color:#38bdf8;flex-shrink:0;';
        mark.textContent = isCurrent ? '✓' : (isDisabled ? 'unavailable' : '');
        row.appendChild(label);
        row.appendChild(mark);
        menu.appendChild(row);
      }
      document.body.appendChild(menu);

      const tRow = Array.from(menu.children).find(n => n.dataset.val === ${JSON.stringify(value)});
      if (tRow) {
        tRow.scrollIntoView({ block: 'nearest' });
        const tr = tRow.getBoundingClientRect();
        targetRect = { x: tr.left + tr.width / 2, y: tr.top + tr.height / 2 };
      }
      return targetRect;
    })()`);

    await this.snapNow();
    await sleep(140);
    await this.evalJs("(() => { const c = document.getElementById('__qa_cur'); if (c) c.style.transform = 'scale(1)'; })()");
    await this.snapNow();
    await sleep(420);

    // 3. Move cursor down onto the target option and highlight it cleanly.
    if (targetBox) {
      await this.evalJs(`(() => {
        const c = document.getElementById('__qa_cur');
        if (c) { c.style.left = ${targetBox.x} + 'px'; c.style.top = ${targetBox.y} + 'px'; }
      })()`);
      await this.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: targetBox.x, y: targetBox.y });
      await sleep(260);
      await this.evalJs(`(() => {
        const menu = document.getElementById('__qa_dropdown');
        if (!menu) return;
        for (const row of Array.from(menu.children)) {
          if (row.dataset.val === ${JSON.stringify(value)}) {
            row.style.background = 'rgba(56,189,248,0.28)';
            row.style.color = '#ffffff';
            row.style.fontWeight = '700';
            row.style.outline = '1px solid #38bdf8';
          }
        }
      })()`);
      await this.snapNow();
      await sleep(480);
    }

    // 4. Click target option -> update real <select>, fire real input + change events, show checkmark.
    await this.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      const c = document.getElementById('__qa_cur');
      if (c) c.style.transform = 'scale(1.45)';
      if (el) {
        el.value = ${JSON.stringify(value)};
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
      }
      const menu = document.getElementById('__qa_dropdown');
      if (menu) {
        for (const row of Array.from(menu.children)) {
          const m = row.querySelector('.__qa_mark');
          if (m && m.textContent !== 'unavailable') {
            m.textContent = row.dataset.val === ${JSON.stringify(value)} ? '✓' : '';
          }
        }
      }
    })()`);
    await this.snapNow();
    await sleep(220);

    // 5. Close dropdown menu and restore focus styling.
    await this.evalJs(`(() => {
      const el = document.querySelector(${JSON.stringify(selector)});
      const c = document.getElementById('__qa_cur');
      const menu = document.getElementById('__qa_dropdown');
      if (menu) menu.remove();
      if (c) c.style.transform = 'scale(1)';
      if (el) { el.style.outline = ''; el.style.outlineOffset = ''; el.blur(); }
    })()`);
    await this.snapNow();
    await sleep(320);
  }
}

// ── Visual QA Scenarios ───────────────────────────────────────────────────────────────────────────

async function recordWebUi(rec, info, outDir) {
  const accel = info.accel || { backend: 'cpu', gpu_name: 'CPU' };
  const targetBackend = accel.backend || 'cpu';
  const title = `GP-6 · Web UI User (--web + ${targetBackend.toUpperCase()} Live Round)`;
  const baseUrl = `http://127.0.0.1:${info.web.port}`;
  await rec.navigate(baseUrl + '/');
  await rec.startRecording();

  await rec.hudStep(title, '1/6 Unauthenticated visit hits Web UI token gate (401)');
  await sleep(900);

  await rec.hudStep(title, '2/6 Enter web access token and click Open -> 303 + HttpOnly cookie');
  await rec.clearAndType('input[name="token"]', info.web.token);
  await rec.moveAndClick('button', 700);
  await rec.waitUntil(() => rec.evalJs("!!document.getElementById('login-user')"), 10000);
  await rec.hudStep(title, '2b/6 Dismiss version notice popup if shown');
  await rec.dismissMotdIfShown(1200);

  await rec.hudStep(title, '3/6 Sign in as contributor alice via real login form');
  await rec.clearAndType('#login-server', info.coord_url);
  await rec.clearAndType('#login-user', 'alice');
  await rec.clearAndType('#login-pass', 'password123');
  await rec.moveAndClick('#btn-login', 500);
  const loggedIn = await rec.waitUntil(() => rec.evalJs("document.getElementById('view-dashboard').classList.contains('active')"), 15000);
  await sleep(500);

  // Wait for hwprobe to finish populating real available backends in #backend-select
  await rec.waitUntil(
    () => rec.evalJs(`(() => { const o = document.querySelector('#backend-select option[value="${targetBackend}"]'); return !!o && !o.disabled; })()`),
    20000
  );

  await rec.hudStep(title, `4/6 Settings: select real ${targetBackend.toUpperCase()} (${accel.gpu_name}) & VRAM -> 4 GB`);
  await rec.moveAndClick('#dz-nav button[data-page="settings"]', 600);
  await rec.selectOption('#backend-select', targetBackend);
  await rec.selectOption('#vram-select', '4');
  await rec.moveAndClick('#dz-nav button[data-page="overview"]', 600);

  await rec.hudStep(title, `5/6 Start training -> real ${targetBackend.toUpperCase()} round + live SSE progress`);
  await rec.evalJs(`(() => {
    window.__qaDone = false;
    const orig = window.handleEvent;
    window.handleEvent = (ev, d) => { if (ev === 'task_end') window.__qaDone = true; orig(ev, d); };
  })()`);
  await rec.moveAndClick('#btn-start', 400);

  const startTs = Date.now();
  let done = false;
  while (Date.now() - startTs < 120000) {
    done = await rec.evalJs('!!window.__qaDone');
    await rec.snapNow();
    if (done) break;
    await sleep(300);
  }
  await sleep(900);

  await rec.hudStep(title, '6/6 Round accepted! Click Log out to return to login screen');
  await rec.moveAndClick('#dz-nav button[data-page="settings"]', 400);
  await rec.moveAndClick('#btn-logout', 600);
  const loggedOut = await rec.waitUntil(() => rec.evalJs("document.getElementById('view-login').classList.contains('active')"), 10000);
  await rec.hudStep(title, loggedIn && done && loggedOut ? `PASS · Live ${targetBackend.toUpperCase()} Web UI round & logout verified` : 'FAIL');
  await sleep(1200);

  const mp4 = await rec.stopRecording(path.join(outDir, 'gp6_web_ui_live.mp4'));
  return {
    id: 'gp6_web_ui_live',
    ok: !!(loggedIn && done && loggedOut),
    video: mp4,
    details: { backend: targetBackend, gpu_name: accel.gpu_name },
    mocks: [{
      what: `Local FakeCoordinator (alice account) + TINY_OVERRIDES 2-layer model (installed --web server, token gate, Chromium, SSE & real ${targetBackend.toUpperCase()} PyTorch round on ${accel.gpu_name} are real)`,
      why: 'Tests the real browser + --web server + real local accelerator training offline without touching production or waiting hours on full weights',
    }],
  };
}

async function recordDockerManagedUi(rec, info, outDir) {
  const title = 'GP-7 · Docker Managed Web UI (--web --no-update)';
  const baseUrl = `http://127.0.0.1:${info.docker.port}`;
  await rec.navigate(baseUrl + info.docker.path);
  await rec.startRecording();
  await rec.waitUntil(() => rec.evalJs("!!document.getElementById('btn-anon')"), 10000);
  await rec.dismissMotdIfShown(1200);

  await rec.hudStep(title, '1/4 Authenticated Docker Web UI -> continue anonymously');
  await sleep(600);
  await rec.moveAndClick('#btn-anon', 600);
  const loggedInAnon = await rec.waitUntil(() => rec.evalJs("document.getElementById('view-dashboard').classList.contains('active')"), 10000);
  await sleep(500);

  await rec.hudStep(title, '2/4 Navigate across all 5 screens (Contributions, Network, Leaderboard, Settings)');
  for (const p of ['contrib', 'network', 'board', 'settings', 'overview']) {
    await rec.moveAndClick(`#dz-nav button[data-page="${p}"]`, 650);
  }

  await rec.hudStep(title, '3/4 Inspect managed container footer & hidden update controls');
  const foot = await rec.evalJs("document.getElementById('app-foot').textContent");
  const hasUpd = await rec.evalJs("!!document.getElementById('btn-upd')");
  await sleep(700);

  await rec.hudStep(title, '4/4 Verify POST /api/repair is refused in managed container mode');
  const repairCode = await rec.evalJs(`(async () => {
    let code = null;
    const orig = window.handleEvent;
    window.handleEvent = (ev, d) => { if (ev === 'repair_result') code = d && d.code; orig(ev, d); };
    await fetch('/api/repair', { method: 'POST', credentials: 'same-origin', headers: {'Content-Type':'application/json'}, body: '[]' });
    for (let i = 0; i < 40 && !code; i++) await new Promise(r => setTimeout(r, 100));
    return code;
  })()`);
  const ok = loggedInAnon && foot.includes('Updates managed by the launcher') && !hasUpd && repairCode === 'managed';
  await rec.hudStep(title, ok ? 'PASS · Docker managed UI, 5 screens & repair refusal verified' : 'FAIL');
  await sleep(1200);

  const mp4 = await rec.stopRecording(path.join(outDir, 'gp7_docker_managed_ui.mp4'));
  return {
    id: 'gp7_docker_managed_ui',
    ok,
    video: mp4,
    mocks: [{
      what: 'Local FakeCoordinator + --web --no-update run directly outside a Docker daemon (installed --web server, Chromium, SSE & /api/repair managed refusal are real)',
      why: 'Verifies managed-container UI flags and repair refusal without requiring Docker installed on the test host',
    }],
    details: { repairCode, hasUpd },
  };
}

async function recordDesktopGui(rec, info, outDir) {
  const accel = info.accel || { backend: 'cpu', gpu_name: 'CPU' };
  const targetBackend = accel.backend || 'cpu';
  const title = `GP-8 · Local Desktop GUI (real Api + ${targetBackend.toUpperCase()})`;
  const baseUrl = `http://127.0.0.1:${info.desktop.port}`;
  await rec.navigate(baseUrl + info.desktop.path);
  await rec.startRecording();
  await rec.waitUntil(() => rec.evalJs("!!document.getElementById('btn-login')"), 10000);
  await rec.dismissMotdIfShown(1200);

  await rec.hudStep(title, '1/7 Auth validation: wrong password -> real 401 error, switch to Register & back');
  await rec.clearAndType('#login-server', info.coord_url);
  await rec.clearAndType('#login-user', 'alice');
  await rec.clearAndType('#login-pass', 'wrongpass');
  await rec.moveAndClick('#btn-login', 700);
  await rec.waitUntil(() => rec.evalJs("document.getElementById('login-error').classList.contains('show')"), 10000);
  await rec.moveAndClick('#go-to-register', 600);
  await rec.moveAndClick('#go-to-login', 500);

  await rec.hudStep(title, '2/7 Valid login opens Desktop dashboard with real hwprobe & dev-mode bar');
  await rec.clearAndType('#login-pass', 'password123');
  await rec.moveAndClick('#btn-login', 700);
  const loggedIn = await rec.waitUntil(() => rec.evalJs("document.getElementById('view-dashboard').classList.contains('active')"), 15000);

  // Wait for real hwprobe child to report the local GPU/CPU backend
  await rec.waitUntil(
    () => rec.evalJs(`(() => { const o = document.querySelector('#backend-select option[value="${targetBackend}"]'); return !!o && !o.disabled; })()`),
    25000
  );

  await rec.hudStep(title, '3/7 Navigate all 5 screens (Contributions, Network, Leaderboard, Settings)');
  for (const p of ['contrib', 'network', 'board', 'settings']) {
    await rec.moveAndClick(`#dz-nav button[data-page="${p}"]`, 600);
  }
  await rec.hudStep(title, `4/7 Settings: pick real ${targetBackend.toUpperCase()} (${accel.gpu_name}) & VRAM -> 4 GB`);
  await rec.selectOption('#backend-select', targetBackend);
  await rec.selectOption('#vram-select', '4');
  await rec.moveAndClick('#dz-nav button[data-page="overview"]', 500);
  await rec.moveAndClick('#dz-n-loss-tabs button[data-m="live"]', 400);

  await rec.hudStep(title, `5/7 Start training -> real ${targetBackend.toUpperCase()} round + live GPU stats & SVG loss`);
  await rec.evalJs(`(() => {
    window.__qaDesktopDone = false;
    const orig = window.handleEvent;
    window.handleEvent = (ev, d) => { if (ev === 'task_end') window.__qaDesktopDone = true; orig(ev, d); };
  })()`);
  await rec.moveAndClick('#btn-start', 400);
  const tStart = Date.now();
  let trained = false;
  while (Date.now() - tStart < 120000) {
    trained = await rec.evalJs('!!window.__qaDesktopDone');
    await rec.snapNow();
    if (trained) break;
    await sleep(350);
  }
  await sleep(900);

  await rec.hudStep(title, '6/7 Desktop Update Settings modal ("Ask me first") -> real update_policy');
  await rec.moveAndClick('#btn-upd', 550);
  await rec.moveAndClick('#upd-choices .upd-opt[data-mode="ask"]', 550);

  await rec.hudStep(title, '7/7 Log out returns cleanly to login screen');
  await rec.moveAndClick('#dz-nav button[data-page="settings"]', 450);
  await rec.moveAndClick('#btn-logout', 600);
  const backLogin = await rec.waitUntil(() => rec.evalJs("document.getElementById('view-login').classList.contains('active')"), 10000);
  const ok = !!(loggedIn && trained && backLogin);
  await rec.hudStep(title, ok ? `PASS · Desktop GUI + real ${targetBackend.toUpperCase()} training verified` : 'FAIL');
  await sleep(1200);

  const mp4 = await rec.stopRecording(path.join(outDir, 'gp8_desktop_gui.mp4'));
  return {
    id: 'gp8_desktop_gui',
    ok,
    video: mp4,
    details: { backend: targetBackend, gpu_name: accel.gpu_name },
    mocks: [{
      what: `Thin localhost HTTP/SSE bridge for window.pywebview.api (no native OS window) + local FakeCoordinator + TINY_OVERRIDES 2-layer model (Desktop client.html, real jsapi.Api(), real hwprobe & real ${targetBackend.toUpperCase()} PyTorch training on ${accel.gpu_name} are real — NO mocked GPUs)`,
      why: 'Native pywebview OS windows do not run in headless Chromium/CI; bridging window.pywebview.api to the real in-process jsapi.Api() exercises Desktop-only controls and real local GPU training in Chromium',
    }],
  };
}

async function main() {
  const args = process.argv.slice(2);
  const getArg = (name, def) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : def; };
  const infoPath = getArg('--info', '/tmp/crowdgpt_visual_qa.json');
  const outDir = getArg('--out-dir', 'qa_artifacts');
  const only = getArg('--only', null);
  const info = JSON.parse(fs.readFileSync(infoPath, 'utf8'));
  const chromeBin = findChrome();

  const results = [];
  for (const [name, fn] of [
    ['gp6_web_ui_live', recordWebUi],
    ['gp7_docker_managed_ui', recordDockerManagedUi],
    ['gp8_desktop_gui', recordDesktopGui],
  ]) {
    if (only && !only.split(',').includes(name)) continue;
    console.error(`[QA-Browser] Recording ${name}...`);
    const rec = new BrowserRecorder(chromeBin);
    await rec.start();
    try {
      const res = await fn(rec, info, outDir);
      results.push(res);
      console.error(`[QA-Browser] ${res.id}: ${res.ok ? 'PASS' : 'FAIL'} -> ${res.video}`);
    } finally {
      await rec.stop();
    }
  }
  process.stdout.write(JSON.stringify({ all_passed: results.every(r => r.ok), scenarios: results }, null, 2) + '\n');
  if (!results.every(r => r.ok)) process.exit(1);
}

main().catch(err => {
  console.error(err.stack || err);
  process.exit(1);
});
