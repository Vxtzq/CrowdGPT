/**
 * Zero-dependency Node.js DOM + EventSource + fetch test harness for client.html.
 *
 * Parses the real rendered HTML (Desktop pywebview, Web --web, or Docker managed --web),
 * executes its real <script> blocks inside a vm context, supports clicking controls, changing
 * selects/checkboxes, navigating screens, receiving PywebviewSink handleEvent() calls OR live
 * HTTP /api/* + SSE /events from a running `--web` server, and outputs JSON assertions.
 *
 * Input (JSON via stdin):
 *   {
 *     "mode": "desktop" | "web",
 *     "html": "...",            // for desktop mode (or pre-fetched HTML)
 *     "baseUrl": "http://...",  // for web mode (live --web server)
 *     "token": "...",           // optional web auth token
 *     "apiBehavior": { ... },   // optional desktop pywebview.api behavior
 *     "scenario": "desktop_full" | "web_live_round" | "docker_managed"
 *   }
 */

import vm from 'node:vm';

// ── Minimal hierarchical DOM supporting every API client.html touches ──────────────────────────────

class ClassList {
  constructor(el) {
    this._el = el;
    this._set = new Set();
  }
  _syncFromAttr(val) {
    this._set = new Set(String(val || '').split(/\s+/).filter(Boolean));
  }
  _syncToAttr() {
    this._el._attrs.set('class', [...this._set].join(' '));
  }
  add(...cs) {
    for (const c of cs) if (c) this._set.add(c);
    this._syncToAttr();
  }
  remove(...cs) {
    for (const c of cs) this._set.delete(c);
    this._syncToAttr();
  }
  toggle(c, force) {
    if (force === undefined) {
      if (this._set.has(c)) { this._set.delete(c); this._syncToAttr(); return false; }
      this._set.add(c); this._syncToAttr(); return true;
    }
    if (force) this._set.add(c); else this._set.delete(c);
    this._syncToAttr();
    return !!force;
  }
  contains(c) { return this._set.has(c); }
}

function toCamel(s) {
  return s.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
}
function toKebab(s) {
  return s.replace(/[A-Z]/g, c => '-' + c.toLowerCase());
}

class Element {
  constructor(tag, doc) {
    this.tagName = tag.toUpperCase();
    this.nodeName = this.tagName;
    this.nodeType = 1;
    this.ownerDocument = doc;
    this._attrs = new Map();
    this.classList = new ClassList(this);
    this.children = [];
    this.parentNode = null;
    this._listeners = new Map();
    this._text = '';
    this._innerHTML = '';
    this.style = {
      setProperty: (k, v) => { this.style[toCamel(k)] = v; },
      getPropertyValue: (k) => this.style[toCamel(k)] || '',
    };
    this.value = '';
    this.checked = false;
    this.selected = false;
    this.disabled = false;
    this.hidden = false;
    this.scrollTop = 0;
    this.clientWidth = 640;
    this.clientHeight = 240;
    this.offsetWidth = 120;
    this.files = [];
    this.width = 640;
    this.height = 240;
    this.dataset = new Proxy({}, {
      get: (_, prop) => {
        if (typeof prop !== 'string') return undefined;
        const k = 'data-' + toKebab(prop);
        return this._attrs.has(k) ? this._attrs.get(k) : undefined;
      },
      set: (_, prop, val) => {
        if (typeof prop === 'string') this._attrs.set('data-' + toKebab(prop), String(val));
        return true;
      },
      has: (_, prop) => typeof prop === 'string' && this._attrs.has('data-' + toKebab(prop)),
      deleteProperty: (_, prop) => {
        if (typeof prop === 'string') this._attrs.delete('data-' + toKebab(prop));
        return true;
      },
    });
  }
  get id() { return this._attrs.get('id') || ''; }
  set id(v) {
    const old = this._attrs.get('id');
    if (old && this.ownerDocument._byId.get(old) === this) this.ownerDocument._byId.delete(old);
    this._attrs.set('id', String(v));
    if (v) this.ownerDocument._byId.set(String(v), this);
  }
  get className() { return this._attrs.get('class') || ''; }
  set className(v) { this.classList._syncFromAttr(v); this._attrs.set('class', String(v)); }
  get parentElement() { return this.parentNode; }
  get firstChild() { return this.children[0] || null; }
  get lastChild() { return this.children[this.children.length - 1] || null; }
  get firstElementChild() { return this.children[0] || null; }
  get lastElementChild() { return this.children[this.children.length - 1] || null; }
  get nextSibling() {
    if (!this.parentNode) return null;
    const i = this.parentNode.children.indexOf(this);
    return i >= 0 && i + 1 < this.parentNode.children.length ? this.parentNode.children[i + 1] : null;
  }
  get nextElementSibling() { return this.nextSibling; }
  get options() { return this.children.filter(c => c.tagName === 'OPTION'); }
  get textContent() {
    if (this.children.length === 0) return this._text;
    return this._text + this.children.map(c => c.textContent).join('');
  }
  set textContent(v) {
    this._unregisterSubtree();
    this.children = [];
    this._text = v == null ? '' : String(v);
    this._innerHTML = this._text;
  }
  get innerHTML() { return this._innerHTML || this.textContent; }
  set innerHTML(html) {
    this._unregisterSubtree();
    this.children = [];
    this._text = '';
    this._innerHTML = String(html || '');
    if (this._innerHTML) parseHtmlInto(this._innerHTML, this, this.ownerDocument);
  }
  _unregisterSubtree() {
    for (const ch of this.children) {
      if (ch.id && this.ownerDocument._byId.get(ch.id) === ch) this.ownerDocument._byId.delete(ch.id);
      ch._unregisterSubtree();
    }
  }
  setAttribute(k, v) {
    const key = k.toLowerCase();
    const val = String(v);
    this._attrs.set(key, val);
    if (key === 'id') this.id = val;
    else if (key === 'class') this.classList._syncFromAttr(val);
    else if (key === 'hidden') this.hidden = true;
    else if (key === 'disabled') this.disabled = true;
    else if (key === 'checked') this.checked = true;
    else if (key === 'selected') this.selected = true;
    else if (key === 'value') this.value = val;
  }
  getAttribute(k) {
    const key = k.toLowerCase();
    if (key === 'hidden') return this.hidden ? '' : null;
    if (key === 'disabled') return this.disabled ? '' : null;
    return this._attrs.has(key) ? this._attrs.get(key) : null;
  }
  hasAttribute(k) { return this.getAttribute(k) !== null; }
  removeAttribute(k) {
    const key = k.toLowerCase();
    this._attrs.delete(key);
    if (key === 'hidden') this.hidden = false;
    else if (key === 'disabled') this.disabled = false;
  }
  appendChild(child) {
    if (child.parentNode) child.remove();
    child.parentNode = this;
    this.children.push(child);
    if (this.tagName === 'SELECT' && child.tagName === 'OPTION') {
      if (child.selected || this.value === '') this.value = child.value;
    }
    return child;
  }
  insertBefore(child, ref) {
    if (child.parentNode) child.remove();
    child.parentNode = this;
    const i = ref ? this.children.indexOf(ref) : -1;
    if (i < 0) this.children.push(child);
    else this.children.splice(i, 0, child);
    return child;
  }
  prepend(...nodes) {
    for (let i = nodes.length - 1; i >= 0; i--) {
      const n = nodes[i];
      if (n instanceof Element) this.insertBefore(n, this.children[0] || null);
      else if (n != null) this._text = String(n) + this._text;
    }
  }
  append(...nodes) {
    for (const n of nodes) {
      if (n instanceof Element) this.appendChild(n);
      else if (n != null) this._text += String(n);
    }
  }
  removeChild(child) {
    const i = this.children.indexOf(child);
    if (i >= 0) { this.children.splice(i, 1); child.parentNode = null; }
    return child;
  }
  after(node) {
    if (!this.parentNode) return;
    const ref = this.nextSibling;
    this.parentNode.insertBefore(node, ref);
  }
  remove() {
    if (!this.parentNode) return;
    const i = this.parentNode.children.indexOf(this);
    if (i >= 0) this.parentNode.children.splice(i, 1);
    this.parentNode = null;
  }
  contains(other) {
    let cur = other;
    while (cur) { if (cur === this) return true; cur = cur.parentNode; }
    return false;
  }
  focus() { this.ownerDocument.activeElement = this; }
  select() {}
  getBoundingClientRect() { return { left: 0, top: 0, right: this.clientWidth, bottom: this.clientHeight, width: this.clientWidth, height: this.clientHeight }; }
  getContext() {
    return {
      setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
      stroke() {}, fill() {}, save() {}, restore() {}, clip() {}, drawImage() {}, fillText() {},
      createLinearGradient() { return { addColorStop() {} }; },
    };
  }
  toDataURL() { return 'data:image/png;base64,AA=='; }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  removeEventListener(type, fn) {
    const arr = this._listeners.get(type);
    if (arr) this._listeners.set(type, arr.filter(x => x !== fn));
  }
  dispatchEvent(ev) {
    ev.target = ev.target || this;
    ev.preventDefault = ev.preventDefault || (() => { ev.defaultPrevented = true; });
    ev.stopPropagation = ev.stopPropagation || (() => { ev._stopped = true; });
    let cur = this;
    while (cur && !ev._stopped) {
      ev.currentTarget = cur;
      const arr = cur._listeners.get(ev.type) || [];
      for (const fn of [...arr]) fn.call(cur, ev);
      cur = cur.parentNode;
    }
    if (!ev._stopped) {
      const dArr = this.ownerDocument._listeners.get(ev.type) || [];
      for (const fn of [...dArr]) fn.call(this.ownerDocument, ev);
    }
  }
  click() {
    if (this.disabled) return;
    if (this.tagName === 'INPUT' && this._attrs.get('type') === 'checkbox') {
      this.checked = !this.checked;
      this.dispatchEvent({ type: 'change' });
      return;
    }
    this.dispatchEvent({ type: 'click' });
  }
  matches(sel) { return matchesSelector(this, sel); }
  closest(sel) {
    let cur = this;
    while (cur) { if (matchesSelector(cur, sel)) return cur; cur = cur.parentNode; }
    return null;
  }
  querySelectorAll(sel) {
    const out = [];
    const walk = (node) => {
      for (const ch of node.children) {
        if (matchesSelector(ch, sel)) out.push(ch);
        walk(ch);
      }
    };
    walk(this);
    return out;
  }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
}

function matchesSimple(el, part) {
  let s = part.trim();
  if (!s || s === '*') return true;
  // Extract pseudo-classes like :checked
  let needChecked = false;
  if (s.includes(':checked')) { needChecked = true; s = s.replace(/:checked/g, ''); }
  if (needChecked && !el.checked) return false;
  // Extract attribute selectors [k="v"] or [k]
  const attrRe = /\[([^\]]+)\]/g;
  let m;
  while ((m = attrRe.exec(s))) {
    const inner = m[1];
    const eq = inner.indexOf('=');
    if (eq < 0) {
      if (!el.hasAttribute(inner.trim())) return false;
    } else {
      const k = inner.slice(0, eq).trim();
      const v = inner.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '');
      const got = k === 'value' ? String(el.value) : el.getAttribute(k);
      if (got !== v) return false;
    }
  }
  s = s.replace(attrRe, '');
  // Extract #id and .classes and tag
  const idMatch = s.match(/#([a-zA-Z0-9_-]+)/);
  if (idMatch && el.id !== idMatch[1]) return false;
  const clsMatches = [...s.matchAll(/\.([a-zA-Z0-9_-]+)/g)].map(x => x[1]);
  for (const c of clsMatches) if (!el.classList.contains(c)) return false;
  const tag = s.replace(/#[a-zA-Z0-9_-]+|\.[a-zA-Z0-9_-]+/g, '').trim();
  if (tag && el.tagName !== tag.toUpperCase()) return false;
  return true;
}

function matchesSelector(el, selector) {
  for (const branch of selector.split(',')) {
    const tokens = branch.trim().replace(/\s*>\s*/g, ' > ').split(/\s+/).filter(Boolean);
    if (!tokens.length) continue;
    let idx = tokens.length - 1;
    if (!matchesSimple(el, tokens[idx])) continue;
    idx--;
    let cur = el.parentNode;
    let ok = true;
    while (idx >= 0) {
      if (tokens[idx] === '>') {
        idx--;
        if (!cur || !matchesSimple(cur, tokens[idx])) { ok = false; break; }
        cur = cur.parentNode;
        idx--;
      } else {
        let found = false;
        while (cur) {
          if (matchesSimple(cur, tokens[idx])) { found = true; cur = cur.parentNode; break; }
          cur = cur.parentNode;
        }
        if (!found) { ok = false; break; }
        idx--;
      }
    }
    if (ok) return true;
  }
  return false;
}

const VOID_TAGS = new Set(['area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr']);

function decodeEntities(s) {
  return s.replace(/&amp;/g, '&').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&nbsp;/g, ' ');
}

function parseHtmlInto(html, root, doc) {
  const scripts = [];
  // Strip HTML comments
  const clean = html.replace(/<!--[\s\S]*?-->/g, '');
  const tagRe = /<script\b[^>]*>([\s\S]*?)<\/script>|<style\b[^>]*>([\s\S]*?)<\/style>|<\/([a-zA-Z0-9-]+)\s*>|<([a-zA-Z0-9-]+)((?:\s+[^<>]*?)?)\s*(\/?)>/gi;
  const stack = [root];
  let last = 0, m;
  while ((m = tagRe.exec(clean))) {
    const parent = stack[stack.length - 1];
    if (m.index > last) {
      const txt = decodeEntities(clean.slice(last, m.index));
      if (txt.trim() || parent.children.length === 0) parent._text += txt;
    }
    last = tagRe.lastIndex;
    if (m[1] !== undefined) {
      scripts.push(m[1]);
    } else if (m[2] !== undefined) {
      const st = new Element('style', doc);
      const idM = m[0].match(/\bid\s*=\s*["']([^"']+)["']/i);
      if (idM) st.id = idM[1];
      st._text = m[2];
      parent.appendChild(st);
    } else if (m[3] !== undefined) {
      const closeTag = m[3].toUpperCase();
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tagName === closeTag) { stack.length = i; break; }
      }
    } else if (m[4] !== undefined) {
      const tag = m[4].toLowerCase();
      const attrStr = m[5] || '';
      const selfClose = !!m[6] || VOID_TAGS.has(tag);
      const el = new Element(tag, doc);
      const aRe = /([a-zA-Z0-9_:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'>]+)))?/g;
      let am;
      while ((am = aRe.exec(attrStr))) {
        const k = am[1];
        const v = am[2] !== undefined ? am[2] : (am[3] !== undefined ? am[3] : (am[4] !== undefined ? am[4] : ''));
        el.setAttribute(k, decodeEntities(v));
      }
      parent.appendChild(el);
      if (!selfClose) stack.push(el);
    }
  }
  if (last < clean.length) {
    const tail = decodeEntities(clean.slice(last));
    if (tail.trim()) stack[stack.length - 1]._text += tail;
  }
  return scripts;
}

class Document {
  constructor() {
    this._byId = new Map();
    this._listeners = new Map();
    this.documentElement = new Element('html', this);
    this.head = new Element('head', this);
    this.body = new Element('body', this);
    this.documentElement.appendChild(this.head);
    this.documentElement.appendChild(this.body);
    this.activeElement = this.body;
    this.title = '';
    this.readyState = 'complete';
    this.fonts = { status: 'loaded', ready: Promise.resolve() };
  }
  getElementById(id) { return this._byId.get(id) || null; }
  createElement(tag) { return new Element(tag, this); }
  querySelector(sel) { return this.documentElement.querySelector(sel); }
  querySelectorAll(sel) { return this.documentElement.querySelectorAll(sel); }
  addEventListener(type, fn) {
    if (!this._listeners.has(type)) this._listeners.set(type, []);
    this._listeners.get(type).push(fn);
  }
  dispatchEvent(ev) {
    const arr = this._listeners.get(ev.type) || [];
    for (const fn of [...arr]) fn.call(this, ev);
  }
  execCommand() { return true; }
}

// ── Live SSE EventSource backed by native fetch() ────────────────────────────────────────────────

function makeEventSourceClass(baseUrl, cookieHeader) {
  const sources = [];
  class LiveEventSource {
    constructor(path) {
      this.url = path.startsWith('http') ? path : baseUrl + path;
      this.readyState = 0;
      this._abort = new AbortController();
      this.onopen = null;
      this.onmessage = null;
      this.onerror = null;
      sources.push(this);
      this._connect();
    }
    async _connect() {
      try {
        const headers = {};
        if (cookieHeader) headers['Cookie'] = cookieHeader;
        const resp = await fetch(this.url, { headers, signal: this._abort.signal });
        if (!resp.ok || !resp.body) {
          this.readyState = 2;
          if (this.onerror) this.onerror(new Error('HTTP ' + resp.status));
          return;
        }
        this.readyState = 1;
        if (this.onopen) this.onopen();
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let idx;
          while ((idx = buf.indexOf('\n\n')) >= 0) {
            const frame = buf.slice(0, idx);
            buf = buf.slice(idx + 2);
            const dataLines = frame.split('\n').filter(l => l.startsWith('data:')).map(l => l.slice(5).trim());
            if (dataLines.length && this.onmessage) {
              this.onmessage({ data: dataLines.join('\n') });
            }
          }
        }
      } catch (e) {
        if (e.name !== 'AbortError' && this.onerror) this.onerror(e);
      }
    }
    close() {
      this.readyState = 2;
      this._abort.abort();
    }
  }
  LiveEventSource.CLOSED = 2;
  return { LiveEventSource, closeAll: () => sources.forEach(s => s.close()) };
}

function buildContext(html, { baseUrl = null, cookieHeader = null, pywebviewApi = null } = {}) {
  const doc = new Document();
  const scripts = parseHtmlInto(html, doc.body, doc);

  const winListeners = new Map();
  const storageMap = new Map();
  const timers = new Set();
  const intervals = new Set();
  const { LiveEventSource, closeAll } = baseUrl
    ? makeEventSourceClass(baseUrl, cookieHeader)
    : { LiveEventSource: class { close() {} }, closeAll: () => {} };

  const wrappedFetch = async (url, opts = {}) => {
    if (!baseUrl) throw new Error('no baseUrl');
    const full = url.startsWith('http') ? url : baseUrl + url;
    const headers = Object.assign({}, opts.headers || {});
    if (cookieHeader) headers['Cookie'] = cookieHeader;
    return fetch(full, { ...opts, headers });
  };

  const sandbox = {
    console,
    Math, Date, Number, String, Boolean, Array, Object, Set, Map, RegExp, JSON, Error, Promise, Intl,
    parseInt, parseFloat, isFinite, isNaN, encodeURIComponent, decodeURIComponent,
    document: doc,
    localStorage: {
      getItem: k => storageMap.has(k) ? storageMap.get(k) : null,
      setItem: (k, v) => storageMap.set(k, String(v)),
      removeItem: k => storageMap.delete(k),
    },
    navigator: { platform: 'Linux x86_64', language: 'en-US', clipboard: { writeText: async () => {} } },
    location: { protocol: 'http:', host: baseUrl ? new URL(baseUrl).host : '127.0.0.1', reload() {} },
    devicePixelRatio: 1,
    EventSource: LiveEventSource,
    fetch: wrappedFetch,
    URL,
    Image: class { set src(_) {} },
    MutationObserver: class { observe() {} disconnect() {} },
    ResizeObserver: class { observe() {} disconnect() {} },
    Event: class { constructor(type) { this.type = type; } },
    getComputedStyle: () => ({ getPropertyValue: () => '#7c3aed' }),
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    requestAnimationFrame: fn => { const id = setTimeout(() => { timers.delete(id); try { fn(); } catch (_) {} }, 0); timers.add(id); return id; },
    setTimeout: (fn, ms) => { const id = setTimeout(() => { timers.delete(id); try { fn(); } catch (_) {} }, Math.min(ms || 0, 50)); timers.add(id); return id; },
    clearTimeout: id => { clearTimeout(id); timers.delete(id); },
    setInterval: (fn, ms) => { const id = setInterval(() => {}, ms || 30000); intervals.add(id); return id; },
    clearInterval: id => { clearInterval(id); intervals.delete(id); },
    open: () => {},
    addEventListener: (type, fn) => {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    dispatchEvent: (ev) => {
      const arr = winListeners.get(ev.type) || [];
      for (const fn of [...arr]) fn(ev);
    },
  };
  sandbox.window = sandbox;
  sandbox.self = sandbox;
  sandbox.globalThis = sandbox;
  if (pywebviewApi) sandbox.pywebview = { api: pywebviewApi };

  const ctx = vm.createContext(sandbox);
  for (const code of scripts) {
    vm.runInContext(code, ctx);
  }
  doc.dispatchEvent({ type: 'DOMContentLoaded' });
  const cleanup = () => {
    closeAll();
    for (const id of timers) clearTimeout(id);
    for (const id of intervals) clearInterval(id);
  };
  return { ctx, doc, win: sandbox, cleanup };
}

async function waitUntil(pred, timeoutMs = 60000, stepMs = 40) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    if (pred()) return true;
    await new Promise(r => setTimeout(r, stepMs));
  }
  return false;
}

// ── Scenarios ────────────────────────────────────────────────────────────────────────────────────

async function runDesktopFull(cfg) {
  const calls = [];
  const api = {};
  const methods = [
    'get_backends', 'set_gpu', 'set_vram', 'set_backend',
    'login', 'register', 'login_anon', 'logout',
    'start', 'stop', 'stop_after_current',
    'repair', 'set_update_policy', 'update_now', 'get_update_policy',
    'open_github', 'open_install_folder', 'set_ui_pref',
  ];
  for (const m of methods) {
    api[m] = (...args) => { calls.push([m, args]); return Promise.resolve(); };
  }

  const { doc, win, cleanup } = buildContext(cfg.html, { pywebviewApi: api });
  try {
    win.dispatchEvent({ type: 'pywebviewready' });
    await new Promise(r => setTimeout(r, 20));

    // 1. Dismiss version/system notice popup if displayed, then test auth screen navigation & errors
    doc.getElementById('motd-text').textContent = 'Client v4.49 changelog';
    doc.getElementById('motd-overlay').classList.add('show');
    const motdShown = doc.getElementById('motd-overlay').classList.contains('show');
    doc.getElementById('motd-close').click();
    const motdDismissed = !doc.getElementById('motd-overlay').classList.contains('show');

    const startOnLogin = doc.getElementById('view-login').classList.contains('active')
      && doc.getElementById('screen-login').classList.contains('active');
    doc.getElementById('btn-login').click();
    const emptyLoginErr = doc.getElementById('login-error').classList.contains('show');
    win.handleEvent('login_error', { code: 'invalid_credentials' });
    const badCredsMsg = doc.getElementById('login-error').textContent;

    doc.getElementById('go-to-register').click();
    const onRegister = doc.getElementById('screen-register').classList.contains('active');
    doc.getElementById('btn-register').click();
    const emptyRegErr = doc.getElementById('reg-error').classList.contains('show');
    win.handleEvent('login_error', { code: 'username_taken' });
    const dupUserMsg = doc.getElementById('reg-error').textContent;

    doc.getElementById('go-to-login').click();
    const backOnLogin = doc.getElementById('screen-login').classList.contains('active');

    // 2. Sign in & transition to dashboard
    doc.getElementById('login-server').value = 'http://127.0.0.1:9000';
    doc.getElementById('login-user').value = 'alice';
    doc.getElementById('login-pass').value = 'password123';
    doc.getElementById('btn-login').click();
    await new Promise(r => setTimeout(r, 10));
    win.handleEvent('login_success', { username: 'alice' });
    const onDashboard = doc.getElementById('view-dashboard').classList.contains('active')
      && !doc.getElementById('view-login').classList.contains('active');

    // 3. Navigate across all 5 dashboard pages + sub-tabs
    const pagesVisited = {};
    for (const p of ['contrib', 'network', 'board', 'settings', 'overview']) {
      const btn = doc.querySelector(`#dz-nav button[data-page="${p}"]`);
      btn.click();
      const visible = doc.querySelectorAll('#dz-pages>.dz-page').filter(d => !d.hidden).map(d => d.dataset.page);
      pagesVisited[p] = visible;
    }
    // Clicking user chip jumps straight to Settings
    doc.getElementById('dz-user').click();
    const userJumpPage = doc.querySelectorAll('#dz-pages>.dz-page').filter(d => !d.hidden).map(d => d.dataset.page);
    doc.querySelector('#dz-nav button[data-page="overview"]').click();

    // Switch loss chart tab to live and leaderboard tab to week
    doc.querySelector('#dz-n-loss-tabs button[data-m="live"]').click();
    const liveTabActive = doc.querySelector('#dz-n-loss-tabs button[data-m="live"]').classList.contains('on');
    doc.querySelector('#dz-nav button[data-page="board"]').click();
    doc.querySelector('#dz-b-tabs button[data-m="week"]').click();
    const weekTabActive = doc.querySelector('#dz-b-tabs button[data-m="week"]').classList.contains('on');
    doc.querySelector('#dz-nav button[data-page="overview"]').click();

    // 4. Hardware settings (backends, VRAM, multi-GPU selection)
    win.handleEvent('backends', { available: { cpu: true, cuda: true, rocm: false }, current: 'cpu', os: 'linux' });
    win.handleEvent('vram', { current: 8 });
    win.handleEvent('gpus', {
      current: 0,
      selected: [0],
      list: [
        { idx: 0, name: 'RTX 4090', vram_gb: 24, arch_ok: true, arch_needed: 'bf16' },
        { idx: 1, name: 'RTX 4090', vram_gb: 24, arch_ok: true, arch_needed: 'bf16' },
      ],
    });
    const gpuRowVisible = !doc.getElementById('dz-s-gpu-row').hidden;
    const bSel = doc.getElementById('backend-select');
    bSel.value = 'cuda';
    bSel.dispatchEvent({ type: 'change' });
    const vSel = doc.getElementById('vram-select');
    vSel.value = '4';
    vSel.dispatchEvent({ type: 'change' });
    const gpuBoxes = doc.querySelectorAll('#gpu-select input');
    gpuBoxes[1].checked = true;
    doc.getElementById('gpu-select').dispatchEvent({ type: 'change' });

    // 5. Start training + visual feedback (download overlay -> training stats + preview + live loss chart)
    doc.getElementById('btn-start').click();
    win.handleEvent('started', {});
    const startDisabled = doc.getElementById('btn-start').disabled;
    const stopEnabled = !doc.getElementById('btn-stop').disabled;

    win.handleEvent('status', 'downloading');
    win.handleEvent('overlay_show', { title_key: 'dl_weights', indeterminate: false });
    win.handleEvent('overlay_progress', { done: 50 * 1048576, total: 100 * 1048576 });
    const overlayShown = doc.getElementById('overlay').classList.contains('show');
    const overlayPct = doc.getElementById('overlay-pct').textContent;

    win.handleEvent('task', { taskId: 't_ui_1', round: 42, targetSteps: 16 });
    win.handleEvent('status', 'training');
    win.handleEvent('gpu_live', { used_gb: 6.5, total_gb: 24.0, temp_c: 61, precision: 'bf16' });
    win.handleEvent('stats', { step: 4, target: 16, loss: 3.10, tps: 420, time_left: 2, round: 42 });
    win.handleEvent('stats', { step: 8, target: 16, loss: 2.85, tps: 440, time_left: 1, round: 42 });
    win.handleEvent('model_preview', { step: 8, cards: [{ context: 'The quick ', pred: 'fox', target: 'fox', match: true, prob: 0.91 }] });
    win.handleEvent('log', 'Training step 8/16');
    await new Promise(r => setTimeout(r, 30));

    const overlayHiddenOnTrain = !doc.getElementById('overlay').classList.contains('show');
    const stepCur = doc.getElementById('stat-step-cur').textContent;
    const stepTot = doc.getElementById('stat-step-tot').textContent;
    const progressWidth = doc.getElementById('progress-bar').style.width;
    const pipePct = doc.getElementById('dz-tr-pct').textContent;
    const statLoss = doc.getElementById('stat-loss').textContent;
    const statTps = doc.getElementById('stat-tps').textContent;
    const previewHtml = doc.getElementById('model-preview').innerHTML;
    const liveChartSvg = doc.getElementById('dz-n-loss').innerHTML.includes('<polyline');

    // 6. Stop-after-current toggle + Stop confirmation dialog (Keep vs Confirm Stop)
    doc.getElementById('btn-stop-after-current').click();
    win.handleEvent('stop_after_current', { pending: true });
    const sacPending = doc.getElementById('btn-stop-after-current').classList.contains('pending');

    const stopsBefore = calls.filter(c => c[0] === 'stop').length;
    doc.getElementById('btn-stop').click();
    const confirmShown = doc.getElementById('stop-confirm').classList.contains('show');
    doc.getElementById('stop-keep').click();
    const stopsAfterKeep = calls.filter(c => c[0] === 'stop').length;
    doc.getElementById('btn-stop').click();
    doc.getElementById('stop-yes').click();
    const stopsAfterYes = calls.filter(c => c[0] === 'stop').length;

    win.handleEvent('status', 'uploading');
    win.handleEvent('task_end', { taskId: 't_ui_1', result: 'lost' });
    win.handleEvent('status', 'idle');
    const uploadFailedBadge = doc.getElementById('dz-p-up').classList.contains('badf')
      && doc.getElementById('dz-l-up').textContent === 'failed';
    const startReenabled = !doc.getElementById('btn-start').disabled;

    // 7. Desktop-only controls: update policy, repair notice, open install folder, UI pref persistence
    win.handleEvent('update_policy', { mode: 'auto', current: '4.38', managed: false });
    const canConfigUpd = !!doc.getElementById('btn-upd');
    if (canConfigUpd) {
      doc.getElementById('btn-upd').click();
      doc.querySelector('#upd-choices .upd-opt[data-mode="ask"]').click();
    }
    doc.getElementById('btn-open-install').click();
    win.localStorage.setItem('crowdgpt-theme', 'dark');
    // Repair notice when package_state is dev
    const devNoticeVisible = !doc.getElementById('dev-notice').hidden;
    if (devNoticeVisible) {
      doc.getElementById('dev-repair').click();
      doc.getElementById('repair-yes').click();
    }
    await new Promise(r => setTimeout(r, 25));

    // 8. Logout returns to login screen
    doc.getElementById('btn-logout').click();
    win.handleEvent('logged_out', {});
    const backToLoginAfterLogout = doc.getElementById('view-login').classList.contains('active')
      && !doc.getElementById('view-dashboard').classList.contains('active');

    return {
      motdShown, motdDismissed,
      startOnLogin, emptyLoginErr, badCredsMsg, onRegister, emptyRegErr, dupUserMsg, backOnLogin, onDashboard,
      pagesVisited, userJumpPage, liveTabActive, weekTabActive,
      gpuRowVisible, startDisabled, stopEnabled,
      overlayShown, overlayPct, overlayHiddenOnTrain,
      stepCur, stepTot, progressWidth, pipePct, statLoss, statTps,
      previewHasFox: previewHtml.includes('fox'),
      liveChartSvg,
      sacPending, confirmShown, stopsBefore, stopsAfterKeep, stopsAfterYes, uploadFailedBadge, startReenabled,
      canConfigUpd, devNoticeVisible, backToLoginAfterLogout,
      calls,
    };
  } finally {
    cleanup();
  }
}

async function fetchAuthenticatedIndex(baseUrl, token) {
  if (!token) {
    const resp = await fetch(baseUrl + '/');
    return { authRedirectStatus: null, indexStatus: resp.status, cookieHeader: null, html: await resp.text() };
  }
  const authResp = await fetch(`${baseUrl}/?token=${encodeURIComponent(token)}`, { redirect: 'manual' });
  const setCookie = authResp.headers.get('set-cookie') || '';
  const cookieHeader = setCookie ? setCookie.split(';')[0] : null;
  if (authResp.status >= 300 && authResp.status < 400) {
    const loc = authResp.headers.get('location') || '/';
    const pageUrl = loc.startsWith('http') ? loc : baseUrl + loc;
    const pageResp = await fetch(pageUrl, { headers: cookieHeader ? { Cookie: cookieHeader } : {} });
    return { authRedirectStatus: authResp.status, indexStatus: pageResp.status, cookieHeader, html: await pageResp.text() };
  }
  return { authRedirectStatus: authResp.status, indexStatus: authResp.status, cookieHeader, html: await authResp.text() };
}

async function runWebLiveRound(cfg) {
  // 1. Verify token gate rejects unauthenticated requests when token is configured
  let unauthIndex = null, unauthApi = null;
  if (cfg.token) {
    unauthIndex = (await fetch(cfg.baseUrl + '/')).status;
    unauthApi = (await fetch(cfg.baseUrl + '/api/start', { method: 'POST', body: '[]' })).status;
  }

  // 2. Authenticate via /?token=... (303 + HttpOnly cookie), then fetch rendered HTML with that cookie
  const { authRedirectStatus, indexStatus, cookieHeader, html } = await fetchAuthenticatedIndex(cfg.baseUrl, cfg.token);

  const { doc, win, cleanup } = buildContext(html, { baseUrl: cfg.baseUrl, cookieHeader });
  try {
    // Wait for SSE /events stream to open
    const sseOpened = await waitUntil(() => doc.documentElement.dataset.webConn === 'open', 10000);

    // Log in through the real HTML login form
    doc.getElementById('login-server').value = cfg.coordUrl;
    doc.getElementById('login-user').value = cfg.username;
    doc.getElementById('login-pass').value = cfg.password;
    doc.getElementById('btn-login').click();
    const loggedIn = await waitUntil(() => doc.getElementById('view-dashboard').classList.contains('active'), 15000);
    const displayedUser = doc.getElementById('user-info').textContent;

    // Navigate to Settings, pick CPU backend and VRAM limit, return to Overview
    doc.querySelector('#dz-nav button[data-page="settings"]').click();
    const onSettings = !doc.querySelector('#dz-pages>.dz-page[data-page="settings"]').hidden;
    const bSel = doc.getElementById('backend-select');
    bSel.value = 'cpu';
    bSel.dispatchEvent({ type: 'change' });
    const vSel = doc.getElementById('vram-select');
    vSel.value = '4';
    vSel.dispatchEvent({ type: 'change' });
    doc.querySelector('#dz-nav button[data-page="overview"]').click();

    // Track visual feedback observed during the live training round
    let sawTrainingOrProgress = false;
    let maxStepSeen = 0;
    const origHandle = win.handleEvent;
    const seenEvents = [];
    win.handleEvent = (ev, data) => {
      seenEvents.push(ev);
      origHandle(ev, data);
      const cur = Number(doc.getElementById('stat-step-cur').textContent || 0);
      if (cur > maxStepSeen) maxStepSeen = cur;
      if (ev === 'stats' || ev === 'status' && data === 'training') sawTrainingOrProgress = true;
    };

    // Start training via the real Start button -> POST /api/start -> real CPU round -> upload -> task_end
    doc.getElementById('btn-start').click();
    const started = await waitUntil(() => seenEvents.includes('started'), 15000);
    const finished = await waitUntil(() => seenEvents.includes('task_end'), 120000);
    await new Promise(r => setTimeout(r, 250));
    const finalStatus = doc.getElementById('status-indicator').textContent;
    const finalStep = doc.getElementById('stat-step-cur').textContent;

    // Log out via real Logout button -> POST /api/logout -> SSE logged_out -> login view
    doc.getElementById('btn-logout').click();
    const loggedOut = await waitUntil(() => doc.getElementById('view-login').classList.contains('active'), 10000);

    return {
      unauthIndex, unauthApi, authRedirectStatus, indexStatus, sseOpened, loggedIn, displayedUser,
      onSettings, started, finished, sawTrainingOrProgress, maxStepSeen,
      finalStatus, finalStep, loggedOut,
      hasWebShim: !!win.__CROWD_WEB__,
      canConfigUpdatesInWeb: !doc.getElementById('btn-upd'),
      seenEventTypes: [...new Set(seenEvents)],
    };
  } finally {
    cleanup();
  }
}

async function runDockerManaged(cfg) {
  const { authRedirectStatus, indexStatus, cookieHeader, html } = await fetchAuthenticatedIndex(cfg.baseUrl, cfg.token);

  const { doc, win, cleanup } = buildContext(html, { baseUrl: cfg.baseUrl, cookieHeader });
  try {
    const sseOpened = await waitUntil(() => doc.documentElement.dataset.webConn === 'open', 10000);
    // Continue anonymously via #btn-anon -> POST /api/login_anon -> SSE login_success
    doc.getElementById('btn-anon').click();
    const loggedInAnon = await waitUntil(() => doc.getElementById('view-dashboard').classList.contains('active'), 10000);
    await new Promise(r => setTimeout(r, 150));

    // Navigate all 5 screens inside the Docker managed Web UI
    const pagesVisited = {};
    for (const p of ['contrib', 'network', 'board', 'settings', 'overview']) {
      doc.querySelector(`#dz-nav button[data-page="${p}"]`).click();
      pagesVisited[p] = doc.querySelectorAll('#dz-pages>.dz-page').filter(d => !d.hidden).map(d => d.dataset.page);
    }

    const footText = doc.getElementById('app-foot').textContent;
    const hasUpdBtn = !!doc.getElementById('btn-upd');
    const devRepairHidden = doc.getElementById('dev-repair').hidden;
    const canRepairVal = win.canRepair ? win.canRepair() : false;

    // Direct POST /api/repair on a managed container must still be refused with repair_result code='managed'
    const repairEvents = [];
    const orig = win.handleEvent;
    win.handleEvent = (ev, data) => {
      if (ev === 'repair_result') repairEvents.push(data);
      orig(ev, data);
    };
    const headers = { 'Content-Type': 'application/json' };
    if (cookieHeader) headers['Cookie'] = cookieHeader;
    const repStatus = (await fetch(cfg.baseUrl + '/api/repair', { method: 'POST', headers, body: '[]' })).status;
    await waitUntil(() => repairEvents.length > 0, 5000);

    return {
      authRedirectStatus, indexStatus,
      sseOpened, loggedInAnon, pagesVisited, footText, hasUpdBtn, devRepairHidden, canRepairVal,
      repStatus, repairEvents,
    };
  } finally {
    cleanup();
  }
}

// Main entry: read JSON config from stdin, run requested scenario, print JSON result to stdout.
let raw = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', chunk => { raw += chunk; });
process.stdin.on('end', async () => {
  try {
    const cfg = JSON.parse(raw);
    let res;
    if (cfg.scenario === 'desktop_full') res = await runDesktopFull(cfg);
    else if (cfg.scenario === 'web_live_round') res = await runWebLiveRound(cfg);
    else if (cfg.scenario === 'docker_managed') res = await runDockerManaged(cfg);
    else throw new Error('unknown scenario: ' + cfg.scenario);
    process.stdout.write(JSON.stringify(res));
  } catch (err) {
    process.stderr.write(String(err.stack || err) + '\n');
    process.exit(1);
  }
});
