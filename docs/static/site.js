{
const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)]
const root = document.documentElement, UP = root.dataset.root || './', NS = 'http://www.w3.org/2000/svg'
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e }
const svg = (tag, attrs = {}, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; return e }
const LANG = root.lang || 'en', EN = LANG === 'en', tr = (s, v = {}) => (window.L10N?.[s] ?? s).replace(/\{(\w+)\}/g, (_, k) => v[k])   // tr: the words in the language of the page
const num = (n, d = 0, least = 0) => Number(n).toLocaleString(LANG, { maximumFractionDigits: d, minimumFractionDigits: least }), short = (n, digits = 1, fixed = false) => !EN ? Number(n).toLocaleString(LANG, { notation: 'compact', compactDisplay: 'long', maximumFractionDigits: digits, minimumFractionDigits: fixed ? digits : 0 }) : n >= 1e9 ? num(n / 1e9, digits, fixed ? digits : 0) + ' billion' : n >= 1e6 ? num(n / 1e6, digits, fixed ? digits : 0) + ' million' : num(n)
const clock = ts => new Date(ts * 1000).toLocaleString(EN ? 'en-GB' : LANG, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
const store = { get: k => { try { return localStorage.getItem(k) } catch { return null } }, set: (k, v) => { try { v ? localStorage.setItem(k, v) : localStorage.removeItem(k) } catch {} } }
const script = src => new Promise((ok, no) => { const s = el('script', { src: UP + src, onload: ok, onerror: no }); document.head.append(s) })

// ---- colours
for (const i of $$('input[name=theme]')) { i.checked = i.value === (store.get('theme') || ''); i.onchange = () => { store.set('theme', i.value); i.value ? root.dataset.theme = i.value : delete root.dataset.theme } }

// ---- one small box for details, shared by every picture
const tip = document.body.appendChild(el('div', { className: 'tip', hidden: true }))
const showTip = (x, y, head, ...rows) => { tip.replaceChildren(el('b', { textContent: head }), ...rows.flatMap((r, i) => i ? [el('br'), r] : [r])); tip.hidden = false; const v = window.visualViewport, sc = v ? v.scale : 1, vx = v ? v.offsetLeft : 0, vy = v ? v.offsetTop : 0, vw = v ? v.width : innerWidth, vh = v ? v.height : innerHeight; tip.style.transform = sc > 1 ? `scale(${1 / sc})` : ''; const b = tip.getBoundingClientRect(); tip.style.left = Math.max(vx + 6, Math.min(vx + vw - b.width - 6, x + 12)) + 'px'; tip.style.top = Math.max(vy + 4, Math.min(vy + vh - b.height - 4, y - b.height - 8 < vy + 4 ? y + 14 : y - b.height - 8)) + 'px' }
const hideTip = () => { tip.hidden = true }
addEventListener('scroll', hideTip, { passive: true }); window.visualViewport?.addEventListener('scroll', hideTip, { passive: true }); window.visualViewport?.addEventListener('resize', hideTip, { passive: true })

// ---- copy buttons
for (const b of $$('.copy')) b.onclick = async () => {
  const code = b.closest('.code').querySelector('code'); let ok = true
  try { await navigator.clipboard.writeText(code.textContent) } catch { const s = getSelection(); s.selectAllChildren(code); ok = document.execCommand?.('copy') }
  b.textContent = ok ? tr('Copied') : tr('Press Ctrl+C'); setTimeout(() => { b.textContent = tr('Copy') }, 1800)
}

// ---- tabs: start on the visitor's own system and remember another choice
const ua = navigator.userAgent, own = /Windows/.test(ua) ? 'Windows' : /Mac/.test(ua) ? 'macOS' : 'Linux'
for (const t of $$('[data-tabs]')) {
  const tabs = $$('[role=tab]', t), pick = (b, focus) => { for (const x of tabs) { const on = x === b; x.setAttribute('aria-selected', on); x.tabIndex = on ? 0 : -1; document.getElementById(x.getAttribute('aria-controls')).hidden = !on } if (focus) b.focus() }
  for (const [i, b] of tabs.entries()) { b.onclick = () => { pick(b); store.set('system', b.dataset.name); dispatchEvent(new CustomEvent('systemchange', { detail: b.dataset.name })) }; b.onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); pick(tabs[(i + d + tabs.length) % tabs.length], true) } } }
  const want = [store.get('system'), own].map(n => tabs.find(b => b.dataset.name === n)).find(Boolean); if (want) pick(want)
}

// ---- easy install: one button for the detected system, every installer behind a checkbox
{ const easy = $('[data-easy]'); if (easy) {
  const files = { win: 'https://github.com/Vxtzq/CrowdGPT/releases/download/CrowdGPT-app/CrowdGPT-Installer-windows-x86_64.exe', linux: 'https://github.com/Vxtzq/CrowdGPT/releases/download/CrowdGPT-app/CrowdGPT-Installer-linux-x86_64', macArm: 'https://github.com/Vxtzq/CrowdGPT/releases/download/CrowdGPT-app/CrowdGPT-Installer-darwin-aarch64.dmg', macX86: 'https://github.com/Vxtzq/CrowdGPT/releases/download/CrowdGPT-app/CrowdGPT-Installer-darwin-x86_64.dmg' }, names = { win: 'Windows (64-bit)', linux: 'Linux (x86_64)', macArm: 'macOS (Apple Silicon)', macX86: 'macOS (Intel)' }
  const primary = $('[data-easy-download]', easy), system = $('[data-easy-system]', easy), panel = $('[data-easy-all]', easy), toggle = $('[data-easy-toggle]', easy)
  const pick = key => { if (!files[key]) return false; primary.href = files[key]; $('span', primary).textContent = names[key]; if (system) system.textContent = names[key]; return true }
  if (toggle && panel) toggle.onchange = () => { panel.hidden = !toggle.checked }
  const phone = /Android|iPhone|iPad|Mobile/.test(ua)
  ;(async () => {
    let key = ''
    if (!phone) {
      if (own === 'Windows') key = 'win'
      else if (own === 'Linux') key = 'linux'
      else if (own === 'macOS') {
        let arch = ''
        try { arch = String((await navigator.userAgentData?.getHighEntropyValues?.(['architecture']))?.architecture || '').toLowerCase() } catch {}
        key = /x86|amd64/.test(arch) ? 'macX86' : 'macArm'
      }
    }
    if (!key || !pick(key)) { primary.hidden = true; if (toggle) { toggle.checked = true; toggle.disabled = true } if (panel) panel.hidden = false }
  })()
}}

// ---- easy install: show a small thank-you notice after any installer download starts
{ const thanks = $('[data-easy-thanks]'); if (thanks) for (const a of $$('a[href*="/releases/download/CrowdGPT-app/"]')) a.addEventListener('click', () => { thanks.hidden = false }) }

// ---- installation guide: show the steps for the visitor's system
{ const guide = $('[data-os-guide]'); if (guide) {
  const panels = $$('[data-os-guide-os]', guide), picks = $$('[data-guide-pick]', guide)
  const show = name => {
    for (const p of panels) p.hidden = p.dataset.osGuideOs !== name
    for (const a of picks) a.toggleAttribute('data-current', a.dataset.guidePick === name)
  }
  const saved = store.get('system'); show(['Windows', 'macOS', 'Linux'].includes(saved) ? saved : own)
  addEventListener('systemchange', e => show(e.detail))
  for (const a of picks) a.addEventListener('click', () => {
    const tab = $$('[role=tab]').find(b => b.dataset.name === a.dataset.guidePick)
    if (tab) tab.click(); else show(a.dataset.guidePick)
  })
}}

// ---- does this computer's card work? The browser gives the name; nothing is sent
const mine = $('#mine'); if (mine) {
  const win = own === 'Windows', SAY = {
    nv: [tr('Yes, it can take part.'), tr('The installer sets everything up for this card.')],
    nv10: [tr('Yes, it can take part.'), tr('It needs an older build of PyTorch, which the installer picks for you.')],
    nvold: [tr('Probably not.'), tr('The program is made for the GTX 10 series and newer. The processor can do the work instead, but slowly.')],
    amd: [tr('Yes, it can take part.'), win ? tr('On Windows it works through ROCm or DirectML.') : tr('On Linux it works through ROCm.')],
    amdold: [tr('Maybe.'), tr('Some older Radeon cards work, and some need extra steps. The installer shows what it found before you start.')],
    arc: [tr('Yes, it can take part.'), tr('Intel Arc cards have had less testing than the others.')],
    apple: [tr('Yes, it can take part.'), tr('It shares the memory of the whole computer.')],
    oldmac: [tr('Maybe.'), tr('On a Mac, the program is made for the M-series chips.')],
    cpu: [tr('It will run, but slowly.'), tr('The processor does the work, and it may not finish its tasks in time.')] }
  const show = (name, kind) => { const [a, b] = SAY[kind] || ['', '']; $('.mine-name', mine).textContent = name; $('.mine-say', mine).replaceChildren(...(a ? [el('b', { textContent: a }), ' ' + b] : [b])); mine.dataset.kind = kind || '' }
  const judge = n => /swiftshader|llvmpipe|basic render|or similar/i.test(n) ? '' : /apple m\d/i.test(n) ? 'apple' : /nvidia|geforce|quadro/i.test(n) ? (/rtx|gtx 16\d\d|\bmx[45]\d0\b|\bt\d{3,4}\b/i.test(n) ? 'nv' : /gtx 10\d\d|gt 10[13]0|\bmx(150|[23]\d0)\b|quadro p\d/i.test(n) ? 'nv10' : /\bg(t|tx|ts) ?[2-9]\d\dm?\b|\bmx1[123]0\b/i.test(n) ? 'nvold' : '') : /\barc\b/i.test(n) ? 'arc' : /intel/i.test(n) ? 'cpu' : /radeon rx ?[679]\d{3}/i.test(n) ? 'amd' : /radeon|\bamd\b/i.test(n) ? 'amdold' : ''
  let raw = ''; try { const g = document.createElement('canvas').getContext('webgl'), x = g.getExtension('WEBGL_debug_renderer_info'); raw = g.getParameter(x ? x.UNMASKED_RENDERER_WEBGL : g.RENDERER) || '' } catch {}
  const name = (/^ANGLE \([^,]+, (?:ANGLE Metal Renderer: )?(.+?)(?:,[^,]*)?\)$/.exec(raw)?.[1] || raw).replace(/\/PCIe.*| Direct3D.*| \(0x.*| \((?:radeonsi|RADV|TU|AD|GA|GP|LLVM).*|\((?:TM|R)\)/gi, '').replace(/\s+/g, ' ').trim(), phone = /Android|iPhone|iPad|Mobile/.test(ua), kind = phone ? '' : own === 'macOS' && /radeon|\bamd\b/i.test(name) ? 'oldmac' : judge(name)
  if (kind) show(name, kind); else if (phone) { $('.mine-say', mine).textContent = tr('Open this page on the computer you want to use, or choose its card here.'); $('.field', mine).firstChild.textContent = tr('Choose the card') } else if (name && /nvidia|radeon/i.test(name) && !/or similar/i.test(name)) { $('.mine-name', mine).textContent = name; $('.mine-say', mine).textContent = tr('This page doesn’t know this card. Choose the closest one.') } else { $('.mine-say', mine).textContent = tr('Your browser doesn’t say which card you have.'); $('.field', mine).firstChild.textContent = tr('Choose yours') }
  if (kind === 'cpu' || kind === 'amdold') $('.field', mine).firstChild.textContent = tr('Have a second card? Choose it')
  $('#mine-pick').onchange = e => { const o = e.target.selectedOptions[0]; if (o.value) show((o.parentElement.label && !/^(Others)$/.test(o.parentElement.label) ? o.parentElement.label + ' ' : '') + o.textContent, o.value) }
}

// ---- words explained in place
for (const d of $$('.def')) d.addEventListener('toggle', e => {
  if (e.newState !== 'open') return
  const b = $(`[popovertarget="${d.id}"]`).getBoundingClientRect(), w = d.offsetWidth, h = d.offsetHeight
  d.style.left = Math.max(16, Math.min(innerWidth - w - 16, b.left)) + 'px'; d.style.top = (b.bottom + h + 12 < innerHeight ? b.bottom + 8 : Math.max(8, b.top - h - 8)) + 'px'
})
addEventListener('scroll', () => { for (const d of $$('.def:popover-open')) d.hidePopover() }, { passive: true })

// ---- docs: all pages menu on phones, and where you are on the page
const side = $('[data-side]'); if (side) { const wide = matchMedia('(min-width:961px)'), set = () => { side.open = wide.matches }; set(); wide.addEventListener('change', set); const at = $('.side a[aria-current]'); if (at && wide.matches) { const box = at.closest('.side'); box.scrollTop = at.offsetTop - box.clientHeight / 2 } }
const toc = $$('.toc a'); if (toc.length) {
  const heads = toc.map(a => document.getElementById(decodeURIComponent(a.hash.slice(1)))), mark = () => { let k = 0; heads.forEach((h, i) => { if (h.getBoundingClientRect().top < 130) k = i }); if (innerHeight + scrollY > document.body.scrollHeight - 4) k = heads.length - 1; toc.forEach((a, i) => a.classList.toggle('at', i === k)) }
  addEventListener('scroll', mark, { passive: true }); mark()
}

// ---- search
const dlg = $('dialog.search'), q = $('#q'), hits = $('#hits'), hint = $('.search .hint'); let at = 0
const openSearch = async () => { if (dlg.open) return; dlg.showModal(); q.select(); if (!window.SEARCH) { try { await script(EN ? 'static/search.js' : `static/lang/${LANG.slice(0, 2)}-search.js`) } catch { hint.textContent = tr('The search list could not be loaded.'); return } } find() }
const find = () => {
  const words = q.value.toLowerCase().replace(/[’]/g, "'").split(/\s+/).filter(Boolean); at = 0; hits.replaceChildren()
  if (!words.length) { hint.textContent = tr('Type a word, such as “disk”, “pause” or “pool”.'); return }
  const found = window.SEARCH.map(e => {
    let s = 0; const t = e.t.toLowerCase(), h = e.h.toLowerCase(), x = e.x.toLowerCase()
    for (const w of words) { const a = t.includes(w) ? (e.h ? 4 : 14) : 0, b = h.includes(w) ? 10 + (h.startsWith(w) ? 4 : 0) : 0, c = x.includes(w) ? 2 + (new RegExp('\\b' + w.replace(/[^\w]/g, '\\$&')).test(x) ? 2 : 0) : 0; if (!(a + b + c)) return null; s += a + b + c }
    return { e, s }
  }).filter(Boolean).sort((a, b) => b.s - a.s).slice(0, 12)
  for (const [i, { e }] of found.entries()) {
    const near = Math.max(0, e.x.toLowerCase().indexOf(words[0]) - 40), k = near ? e.x.indexOf(' ', near) + 1 : 0, text = (k ? '…' : '') + e.x.slice(k, k + 150).replace(e.x.length > k + 150 ? /\s\S*$/ : /$^/, '').trim() + (e.x.length > k + 150 ? '…' : ''), p = el('p'), re = new RegExp('(' + words.map(w => w.replace(/[^\w]/g, '\\$&')).join('|') + ')', 'gi')
    text.split(re).forEach((s, j) => p.append(j % 2 ? el('mark', { textContent: s }) : s))
    const [path, hash] = e.u.slice(1).split('#'), a = el('a', { href: UP + path + (hash ? '#' + hash : '') }, el('b', { textContent: e.h || e.t }), el('small', { textContent: e.h ? e.t : e.s }), p)
    a.setAttribute('role', 'option'); a.setAttribute('aria-selected', !i); a.onclick = () => dlg.close(); hits.append(a)
  }
  hint.textContent = found.length ? tr('Arrow keys to move, Enter to open.') : tr('Nothing in the docs mentions “{q}”.', { q: q.value.trim() })
}
const move = d => { const a = [...hits.children]; if (!a.length) return; at = (at + d + a.length) % a.length; a.forEach((x, i) => x.setAttribute('aria-selected', i === at)); a[at].scrollIntoView({ block: 'nearest' }) }
$('.search-open').onclick = openSearch; q.oninput = () => window.SEARCH && find()
q.onkeydown = e => { if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); move(e.key === 'ArrowDown' ? 1 : -1) } if (e.key === 'Enter') { e.preventDefault(); hits.children[at]?.click() } }
dlg.onclick = e => { if (e.target === dlg) dlg.close() }
addEventListener('keydown', e => { if ((e.key === '/' && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName)) || (e.key === 'k' && (e.ctrlKey || e.metaKey))) { e.preventDefault(); openSearch() } })

// ---- numbers: a dash until the server answers. No old snapshot is shown.
const API = 'https://server.crowdgpt.net', views = []
window.kit = { API, $, $$, el, svg, num, short, store, showTip, hideTip, tr, LANG, EN }   // for console.js
let D = null
const draw = () => { for (const v of views) try { v(D) } catch (e) { console.error(e) } }
const refresh = async () => {
  try {
    const get = async p => { const r = await fetch(API + p, { signal: AbortSignal.timeout(15000) }); if (!r.ok) throw Error(p + ' ' + r.status); return r.json() }
    const [stats, loss, geo, log, ever] = await Promise.all([get('/api/stats'), get('/api/loss_history?rounds=5000'), get('/api/geo?mode=active'), get('/api/public_log'), get('/api/geo?mode=all_time')])
    if (!stats?.matchmaking) throw Error('the answer has no tasks in it')
    const pools = Array.isArray(loss?.pools) ? loss.pools : [], rounds = Array.isArray(loss?.rounds) ? loss.rounds : []
    D = { at: Date.now() / 1000, stats, pools, rounds, geo, ever: Object.keys(ever?.by_alpha2 || {}), log: Array.isArray(log?.events) ? log.events : [], live: true }; draw()
  } catch (e) {
    console.info('Live numbers unavailable:', e.message); if (D) return
    for (const when of $$('[data-n="when"]')) when.textContent = tr('The server can’t be reached right now. Try again in a moment.')
  }
}

// ---- tasks and tokens finished in each hour: last 24 hours or all time
const hours = $('.chart#hours'); if (hours) {
  const key = hours.appendChild(el('ul', { className: 'hours-key' })); key.setAttribute('aria-hidden', 'true')
  const pic = hours.appendChild(svg('svg', { role: 'img', tabindex: 0 })), H = 240, T = 14, B = 30
  let n = [], tok = [], hasTokens = false, k = -1, slot = 0, W = 0, L = 34, R = 0, Y, Ytok, span = 3600, from = i => i, range = ($('#hours-range input:checked') || {}).value || 'day'
  const hour = t => new Date(t * 1000).toLocaleTimeString(EN ? 'en-GB' : LANG, { hour: '2-digit', minute: '2-digit' })
  const dayLabel = t => new Date(t * 1000).toLocaleDateString(EN ? 'en-GB' : LANG, { day: 'numeric', month: 'short', timeZone: 'UTC' })
  const fmtTok = (v, axis = false) => window.CrowdRates.compactTokens(v, num, axis)
  const render = () => {
    W = hours.clientWidth; if (!W || !D || !window.CrowdRates?.activity) return
    const got = window.CrowdRates.activity(D.pools, D.rounds, D.at, range)
    n = got.tasks; tok = got.tokens; hasTokens = got.hasTokens; from = got.from; span = got.span; k = -1
    const N = n.length, most = Math.max(...n, 1), tokMost = hasTokens ? Math.max(...tok, 0) : 0
    const scale = window.CrowdRates.dualScale(most, tokMost)
    const leftLabels = Array.from({ length: scale.rows + 1 }, (_, j) => num(j * scale.taskStep))
    const rightLabels = hasTokens ? Array.from({ length: scale.rows + 1 }, (_, j) => fmtTok(j * scale.tokenStep, true)) : []
    L = Math.max(34, Math.ceil(12 + Math.max(...leftLabels.map(s => s.length)) * 8.2))
    R = hasTokens ? Math.max(46, Math.ceil(12 + Math.max(...rightLabels.map(s => s.length)) * 8.6)) : 0
    const plotW = Math.max(1, W - L - R); slot = N ? plotW / N : 0
    Y = v => T + (1 - v / scale.taskTop) * (H - T - B)
    Ytok = v => T + (1 - v / scale.tokenTop) * (H - T - B)
    hours.classList.toggle('dual', hasTokens)
    key.replaceChildren(
      el('li', {}, el('i', { className: 'k-tasks' }), tr(range === 'all' ? 'Tasks/day' : 'Tasks/hr')),
      ...(hasTokens ? [el('li', {}, el('i', { className: 'k-tokens' }), tr(range === 'all' ? 'Tokens/day' : 'Tokens/hr'))] : [])
    )
    pic.setAttribute('viewBox', `0 0 ${W} ${H}`)
    pic.setAttribute('aria-label', hasTokens
      ? (range === 'all'
        ? tr('Tasks and tokens finished each day since the beginning, between {a} and {b} tasks and {c} to {d} tokens a day. Use the arrow keys to read each day.', { a: num(N ? Math.min(...n) : 0), b: num(most), c: fmtTok(N ? Math.min(...tok) : 0), d: fmtTok(tokMost) })
        : tr('Tasks and tokens finished in each of the last 24 hours, between {a} and {b} tasks and {c} to {d} tokens an hour. Use the arrow keys to read each hour.', { a: num(N ? Math.min(...n) : 0), b: num(most), c: fmtTok(N ? Math.min(...tok) : 0), d: fmtTok(tokMost) }))
      : (range === 'all'
        ? tr('Tasks finished each day since the beginning, between {a} and {b} a day. Use the arrow keys to read each day.', { a: num(N ? Math.min(...n) : 0), b: num(most) })
        : tr('Tasks finished in each of the last 24 hours, between {a} and {b} an hour. Use the arrow keys to read each hour.', { a: num(N ? Math.min(...n) : 0), b: num(most) })))
    pic.replaceChildren()
    for (let j = 0; j <= scale.rows; j++) {
      const y = Y(j * scale.taskStep)
      pic.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: y, y2: y }), svg('text', { ...(hasTokens ? { class: 'ax-tasks' } : {}), x: L - 8, y: y + 5, 'text-anchor': 'end' }, leftLabels[j]))
      if (hasTokens) pic.append(svg('text', { class: 'ax-tokens', x: W - R + 8, y: y + 5 }, rightLabels[j]))
    }
    const w = Math.max(1, Math.min(28, slot - Math.max(2, slot * .28))), r = Math.min(4, w / 2)
    n.forEach((v, i) => { if (!v) return; const x = L + i * slot + (slot - w) / 2, y = Y(v), h = Math.min(r, Y(0) - y); pic.append(svg('path', { class: 'col', d: `M${x.toFixed(1)} ${Y(0)}V${(y + h).toFixed(1)}q0 ${-h} ${r} ${-h}h${(w - 2 * r).toFixed(1)}q${r} 0 ${r} ${h}V${Y(0)}Z`, 'data-i': i })) })
    if (hasTokens && N) {
      const cx = i => L + (i + .5) * slot
      if (N > 1) {
        const d = tok.map((v, i) => (i ? 'L' : 'M') + cx(i).toFixed(1) + ' ' + Ytok(v).toFixed(1)).join('')
        pic.append(svg('path', { class: 'tok-halo', d }), svg('path', { class: 'tok-line', d }))
      }
      if (N === 1 || slot >= 10) {
        const dr = slot < 16 ? 2.5 : 3.2
        tok.forEach((v, i) => pic.append(svg('circle', { class: 'tok-dot', cx: cx(i).toFixed(1), cy: Ytok(v).toFixed(1), r: dr })))
      }
    }
    if (range === 'all') {
      const ticks = [...new Set([0, Math.floor((N - 1) / 3), Math.floor(2 * (N - 1) / 3), N - 1])].filter(i => i >= 0)
      for (const i of ticks) pic.append(svg('text', { x: L + (i + .5) * slot, y: H - 8, 'text-anchor': N === 1 ? 'middle' : i === 0 ? 'start' : i === N - 1 ? 'end' : 'middle' }, dayLabel(from(i))))
    } else {
      for (const h of plotW < 520 ? [24, 12] : [24, 18, 12, 6]) pic.append(svg('text', { x: L + (24 - h) * slot, y: H - 8 }, tr('{n} hours ago', { n: h })))
      pic.append(svg('text', { x: W - R, y: H - 8, 'text-anchor': 'end' }, tr('Now')))
    }
  }
  const at = (i, x, y) => {
    for (const c of $$('.col.on', pic)) c.classList.remove('on')
    for (const c of $$('.tok-here', pic)) c.remove()
    k = i; if (i < 0 || i >= n.length) return hideTip()
    $(`[data-i="${i}"]`, pic)?.classList.add('on')
    const cx = L + (i + .5) * slot
    if (hasTokens) pic.append(svg('circle', { class: 'tok-here', cx: cx.toFixed(1), cy: Ytok(tok[i]).toFixed(1), r: 5.5 }))
    const b = pic.getBoundingClientRect(), t = from(i), label = range === 'all' ? dayLabel : hour
    const head = hasTokens
      ? (range === 'all'
        ? (n[i] === 1 ? tr('1 task/day') : tr('{n} tasks/day', { n: num(n[i]) }))
        : (n[i] === 1 ? tr('1 task/hr') : tr('{n} tasks/hr', { n: num(n[i]) })))
      : (n[i] === 1 ? tr('1 task') : tr('{n} tasks', { n: num(n[i]) }))
    const rows = hasTokens
      ? [tr(range === 'all' ? '{x} tokens/day' : '{x} tokens/hr', { x: fmtTok(tok[i]) }), tr('From {a} to {b}', { a: label(t), b: label(t + span) })]
      : [tr('From {a} to {b}', { a: label(t), b: label(t + span) })]
    showTip(x ?? b.left + cx * (b.width || W) / W, y ?? b.top + Math.min(Y(n[i]), hasTokens ? Ytok(tok[i]) : H) * (b.height || H) / H, head, ...rows)
  }
  pic.onpointermove = pic.onpointerdown = e => { if (!D || !slot) return; const b = pic.getBoundingClientRect(), x = (e.clientX - b.left) * W / (b.width || W), i = Math.floor((x - L) / slot); at(i >= 0 && i < n.length ? i : -1, e.clientX, e.clientY) }
  pic.onpointerleave = pic.onblur = () => at(-1); pic.onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d && D && n.length) { e.preventDefault(); at(k < 0 ? n.length - 1 : Math.max(0, Math.min(n.length - 1, k + d))) } }
  for (const b of $$('#hours-range input')) b.onchange = () => { range = b.value; k = -1; hideTip(); render() }
  new ResizeObserver(render).observe(hours); views.push(render)
}

// ---- plain numbers in the text
const perplexity = l => Math.round(Math.exp(l)), placed = d => Object.entries(d.geo?.by_alpha2 || {}).filter(([k, n]) => n && /^[A-Z]{2}$/.test(k) && !/^(XX|T1)$/.test(k))
// the first round published (step 83) had a mean of 5.89 but a pool measured 9.13, so the chart starts at 9.13
const startOf = r => r?.length ? Math.max(r[0].loss || 0, r[0].lossMax || 0) : 0
views.push(d => {
  const put = (k, v) => { for (const e of $$(`[data-n="${k}"]`)) e.textContent = v }, r = d.rounds, done = r.at(-1), mm = d.stats.matchmaking
  const hist = Array.isArray(d.stats.lossHistory) ? d.stats.lossHistory.map(Number).filter(Number.isFinite) : []
  const statLast = Number(d.stats.lastLoss)
  const lastVal = done ? Number(done.loss) : (Number.isFinite(statLast) && statLast !== 0 ? statLast : hist.length ? hist.at(-1) : (Number.isFinite(statLast) ? statLast : null))
  const firstVal = r.length ? startOf(r) : hist.length ? hist[0] : null
  const isPplMode = Boolean($('.chart#loss[data-mode="perplexity"]') && window.CrowdPerplexity)
  const pplChart = isPplMode ? window.CrowdPerplexity.buildSeries(r, d.stats.lossHistory) : null
  const fallbackLast = isPplMode ? window.CrowdPerplexity.safeLoss(d.stats.lastLoss) : (Number.isFinite(lastVal) ? lastVal : null)
  const choicesLast = isPplMode
    ? (pplChart.last ? window.CrowdPerplexity.formatPpl(pplChart.last.ppl, num) : (fallbackLast !== null ? window.CrowdPerplexity.formatPpl(Math.exp(fallbackLast), num) : '–'))
    : (Number.isFinite(lastVal) ? num(perplexity(lastVal)) : '–')
  const choicesFirst = isPplMode
    ? (pplChart.first ? window.CrowdPerplexity.formatPpl(pplChart.first.ppl, num) : '–')
    : (Number.isFinite(firstVal) && firstVal > 0 ? num(perplexity(firstVal)) : '–')
  put('computers', num(d.stats.activeGpus)); put('countries', num(placed(d).length)); put('tokens', short(d.stats.totalTokens, 2, true)); put('tokens-short', Number(d.stats.totalTokens).toLocaleString(LANG, { notation: 'compact', minimumFractionDigits: 2, maximumFractionDigits: 2 }).replace('mM', 'mil M')); put('step', num(d.stats.globalStep)); put('working', num(mm.trainingPools)); put('waiting', num(mm.formingPools)); put('loss', Number.isFinite(lastVal) ? num(lastVal, 2, 2) : '–'); put('loss-first', Number.isFinite(firstVal) && firstVal > 0 ? num(firstVal, 2, 2) : '–'); put('choices', choicesLast); put('choices-first', choicesFirst)
  put('day', num(d.pools.filter(p => d.at - p.ts < 86400).length)); put('when', d.live ? tr('Live from our server, {t}', { t: clock(d.at) }) : tr('The server can’t be reached right now. Try again in a moment.'))
  const sig3 = n => { const p = 10 ** Math.max(0, Math.floor(Math.log10(n)) - 2); return Math.round(n / p) * p }
  const rate = n => { const s = sig3(n); return s >= 1e6 ? num(s / 1e6, s >= 1e8 ? 0 : s >= 1e7 ? 1 : 2) + 'M' : s >= 1e3 ? num(s / 1e3, s >= 1e5 ? 0 : s >= 1e4 ? 1 : 2) + 'K' : num(s) }
  if ($('[data-n="tps"]') && window.CrowdRates) {
    const { checked } = window.CrowdRates.hourly(d.stats, d.pools, d.log, d.at)
    const display = metric => {
      if (metric == null) return '–'
      const value = metric.value > 0 && metric.value < 1 ? '<1' : rate(Math.round(metric.value))
      return (metric.estimate ? '≈' : '') + value
    }
    put('tps', display(checked))
    put('client-minutes', num((d.stats.activeClientWindowSeconds ?? 900) / 60))
  }
  for (const e of $$('[data-n="map-total"]')) e.textContent = tr('{n} computers in {countries} countries, training now', { n: num(d.stats.activeGpus), countries: num(placed(d).length) })
})

// ---- what the model would write next
const G = $('#guess'); if (G && window.GUESS) {
  const line = $('.sentence', G), list = $('.guess', G), starts = $('.pick', G), again = $('#again'), auto = $('#auto'); line.lang = 'en'; let s = 0, path = []
  const node = () => path.reduce((n, i) => n[i][2] || [], GUESS[s].n), pct = p => p >= 100 ? num(p / 100) + '%' : p >= 10 ? num(p / 100, 1) + '%' : tr('under 0.1%')
  const show = focus => {
    let n = GUESS[s].n; line.replaceChildren(GUESS[s].text); if (path.length) { const m = el('mark'); for (const i of path) { m.append(n[i][0]); n = n[i][2] || [] } line.append(m) } line.append(el('i')); const kids = node()
    list.replaceChildren(...kids.map(([t, p], i) => { const b = el('button', { type: 'button' }, el('b', { textContent: /^\s/.test(t) ? t.trim() || tr('a space') : t, lang: 'en' }), el('span', { textContent: pct(p) })); b.style.setProperty('--p', p / 100 + '%'); b.setAttribute('aria-label', `${t.trim() || tr('a space')}, ${pct(p)}`); b.onclick = () => { path.push(i); show(true) }; return b }))
    if (kids.length) list.append(el('div', { className: 'rest' }, tr('Any of {n} other pieces', { n: num(65532) }), el('span', { textContent: pct(10000 - kids.reduce((a, k) => a + k[1], 0)) })))
    else list.append(el('p', { textContent: tr('This page keeps five guesses for each sentence. Start again and take another path.') }))
    again.disabled = !path.length; auto.disabled = !kids.length; if (focus) (list.querySelector('button') || again).focus({ preventScroll: true })
    for (const [i, b] of $$('button', starts).entries()) b.setAttribute('aria-pressed', i === s)
  }
  starts.append(...GUESS.map((g, i) => el('button', { type: 'button', textContent: g.text + '…', lang: 'en', onclick: () => { s = i; path = []; show() } })))
  again.onclick = () => { path = []; show() }; auto.onclick = () => { if (node().length) { path.push(0); show(); if (!node().length) again.focus() } }; show()
}

// ---- electricity
const bill = $('.bill'); if (bill) { const f = () => { const [w, h, p] = $$('input', bill).map(i => Math.max(0, parseFloat(i.value.replace(',', '.')) || 0)), day = w * Math.min(h, 24) / 1000 * p; $('#cost').textContent = tr('{day} a day, about {month} a month', { day: num(day, 2, 2), month: num(day * 30, day * 30 < 10 ? 2 : 0) }) }; bill.oninput = f; f() }

// ---- network page
const NAMES = { pascal: tr('NVIDIA GTX 10 series'), turing: tr('NVIDIA RTX 20 and GTX 16 series'), ampere: tr('NVIDIA RTX 30 series'), ada: tr('NVIDIA RTX 40 series'), blackwell_rtx: tr('NVIDIA RTX 50 series'), blackwell_dc: tr('NVIDIA Blackwell GPUs'), rocm: tr('AMD cards'), rdna4: tr('AMD Radeon RX 9000 series'), rdna3: tr('AMD Radeon RX 7000 series'), rdna2: tr('AMD Radeon RX 6000 series'), rdna1: tr('AMD Radeon RX 5000 series'), polaris: tr('AMD Radeon RX 400 and 500 series'), cdna3: tr('AMD Instinct MI300 series'), cdna2: tr('AMD Instinct MI200 series'), cdna1: tr('AMD Instinct MI100 series'), vega: tr('AMD Vega cards'), amd_igpu: tr('AMD integrated graphics') }
const nameOf = k => { const p = k.split('-'), a = p.pop(); p.pop(); const b = p.join('-'); if (b === 'WEBGPU') return tr('Browsers (WebGPU)'); if (b === 'CPU' || b === 'BURN-CPU') return tr('Processor only'); if (b === 'MPS' || b === 'BURN-METAL') return tr('Apple computers'); if (b === 'XPU') return tr('Intel Arc cards'); if (b === 'ROCM' || b === 'DIRECTML' || b === 'BURN-ROCM') return NAMES[a] || (b === 'DIRECTML' ? tr('AMD cards on Windows') : NAMES.rocm); if (b === 'BURN-VULKAN') { if (['rdna1','rdna2','rdna3','rdna4','polaris','vega','cdna1','cdna2','cdna3','amd_igpu'].includes(a)) return NAMES[a] || NAMES.rocm; if (a === 'intel_arc') return tr('Intel Arc cards'); return NAMES[a] || tr('Other NVIDIA cards'); } return NAMES[a] || tr('Other NVIDIA cards') }
const bars = (box, rows) => { const top = Math.max(...rows.map(r => r[1])); box.replaceChildren(...rows.map(([n, v]) => { const i = el('i'); i.style.setProperty('--p', v / top * 82 + '%'); return el('li', {}, el('span', { textContent: n }), el('div', {}, i, String(v))) })) }
const hw = $('#hardware'); if (hw) views.push(d => { const m = new Map(); for (const [k, v] of Object.entries(d.stats.matchmaking.poolBreakdown || {})) if (v.clients) m.set(nameOf(k), (m.get(nameOf(k)) || 0) + v.clients); bars(hw, [...m].sort((a, b) => b[1] - a[1])) })
const lands = $('#countries'); if (lands) views.push(d => { const names = new Intl.DisplayNames([LANG], { type: 'region' }), all = placed(d).sort((a, b) => b[1] - a[1]), rest = all.slice(9).reduce((s, x) => s + x[1], 0); bars(lands, [...all.slice(0, 9).map(([k, v]) => [names.of(k), v]), ...(rest ? [[tr('Other countries'), rest]] : [])]) })
const SAY = {
  submission: e => e.filled === '2/2' ? [e.user, tr('sent a result, the last one the pair was waiting for')] : [e.user, tr('sent a result')],
  pool_start: e => ['', e.power_solo ? tr('An approved person started a task alone') : tr('A pair started a task')], pool_passed: e => ['', e.power_solo ? tr('A result made alone was accepted') : tr('Two results agreed')], aggregation: e => ['', tr('Change number {n} was made to the model', { n: num(e.step) })], hf_upload: e => ['', tr('The model was published, with {n} changes so far', { n: num(e.step) })],
  pool_discarded: e => ['', e.submitted < 2 ? tr('A task was dropped for lack of two usable results') : tr('Two results disagreed and were thrown away')] }
const logBox = $('#log'); if (logBox) views.push(d => {
  const ev = d.log.filter(e => SAY[e.type]).sort((a, b) => b.ts - a.ts)
  if (!ev.length) { $('#log-say').textContent = ''; logBox.replaceChildren(); return }
  const has = t => ev.filter(e => e.type === t).length, mins = Math.round((ev[0].ts - ev.at(-1).ts) / 60)
  const span = mins < 100 ? tr('{n} minutes', { n: num(mins) }) : tr('{n} hours', { n: num(Math.round(mins / 60)) }), gone = has('pool_discarded')
  $('#log-say').textContent = gone === 1 ? tr('In the last {t} on record, {a} results were accepted and 1 task was dropped.', { t: span, a: num(has('pool_passed')) }) : tr('In the last {t} on record, {a} results were accepted and {b} tasks were dropped.', { t: span, a: num(has('pool_passed')), b: num(gone) })
  logBox.replaceChildren(...ev.slice(0, 16).map(e => { const [who, text] = SAY[e.type](e); return el('li', { className: e.type }, el('time', { textContent: new Date(e.ts * 1000).toLocaleTimeString(EN ? 'en-GB' : LANG, { hour: '2-digit', minute: '2-digit' }) }), el('span', {}, ...(who ? [el('b', { textContent: who === 'anonymous' ? tr('Somebody without an account') : who }), ' '] : []), text)) }))
})
views.push(d => { const up = d.log.filter(e => e.type === 'hf_upload').sort((a, b) => a.ts - b.ts).at(-1); if (up) for (const e of $$('[data-n=published]')) e.textContent = tr('Last published on {t}, after {n} changes.', { t: clock(up.ts), n: num(up.step) }) })
// ---- stars on GitHub, asked for at most once an hour
const starred = $$('[data-stars]'); if (starred.length) { const put = n => { for (const s of starred) { s.textContent = num(n); s.setAttribute('aria-label', tr('{n} stars', { n: num(n) })); s.hidden = false } }, [n, at] = (store.get('stars') || '').split(' ').map(Number); if (n) put(n)
  if (!(Date.now() - at < 36e5)) fetch('https://api.github.com/repos/Vxtzq/CrowdGPT', { signal: AbortSignal.timeout(8000) }).then(r => r.ok ? r.json() : Promise.reject(Error(r.status))).then(d => { if (d.stargazers_count) { put(d.stargazers_count); store.set('stars', d.stargazers_count + ' ' + Date.now()) } }).catch(() => {}) }

// ---- how much of the planned training is done, a hexagon per billion tokens
const hexAt = (x, y, r) => `M${(x - r).toFixed(1)} ${y.toFixed(1)}L${(x - r / 2).toFixed(1)} ${(y - r * .866).toFixed(1)}H${(x + r / 2).toFixed(1)}L${(x + r).toFixed(1)} ${y.toFixed(1)}L${(x + r / 2).toFixed(1)} ${(y + r * .866).toFixed(1)}H${(x - r / 2).toFixed(1)}Z`
function billions(n, done, label, rest = 'off') {
  const cols = 20, r = 10, hh = r * Math.sqrt(3); let on = '', off = ''
  for (let i = 0; i < n; i++) { const c = Math.floor(i / 5), k = i % 5, p = hexAt(r + c * r * 1.5, (5 - k) * hh - hh / 2 + (c % 2 ? 0 : hh / 2), r - 1); i < done ? on += p : off += p }
  const s = svg('svg', { viewBox: `0 0 ${(cols - 1) * r * 1.5 + 2 * r} ${(5.5 * hh).toFixed(1)}`, ...(label ? { role: 'img', 'aria-label': label } : { 'aria-hidden': 'true' }) }); s.append(svg('path', { class: rest, d: off }), svg('path', { class: 'g', d: on })); return s }
views.push(d => {
  const pageTotal = Number(document.body.dataset.goalTotal || 100), tokens = Number(d.stats?.totalTokens || 0), done = Math.min(pageTotal, Math.floor(tokens / 1e9))
  for (const e of $$('[data-n=goal]')) e.textContent = done
  for (const e of $$('[data-bar] i')) e.style.width = Math.min(100, tokens / (pageTotal * 1e9) * 100) + '%'
  for (const b of $$('[data-goal]')) {
    const total = Number(b.dataset.total || pageTotal), bdone = Math.min(total, Math.floor(tokens / 1e9)), pct = Math.min(100, tokens / (total * 1e9) * 100)
    const label = total === 100 ? tr('{n} of 100 billion tokens', { n: bdone }) : tr('{n} of {total} billion tokens', { n: bdone, total })
    b.replaceChildren(billions(100, Math.floor(pct), label))
  }
})
// the runs on the roadmap use the same scale, so their lengths can be compared
for (const b of $$('[data-run]')) b.replaceChildren(billions(+b.dataset.run, 0, '', 'ever'))
const eta = $('#eta'); if (eta) Promise.all(['/api/leaderboard/daily?days=7&limit=1', '/api/stats'].map(p => fetch(API + p, { signal: AbortSignal.timeout(15000) }).then(r => r.ok ? r.json() : Promise.reject(Error(r.status))))).then(([week, stats]) => {
  const pace = week.totalTokens / (6 + Date.now() / 864e5 % 1), left = 100e9 - stats.totalTokens; if (!(pace > 0)) return
  eta.textContent = tr('In the last seven days we did about {n} billion a day.', { n: num(pace / 1e9, 1) }) + ' ' + (left > 0 ? tr('At that pace it would reach 100 billion around {d}.', { d: new Date(Date.now() + left / pace * 864e5).toLocaleDateString(EN ? 'en-GB' : LANG, { day: 'numeric', month: 'long', year: 'numeric' }) }) : tr('It has reached the 100 billion that were planned.')) }).catch(() => {})
// ---- the world in hexagons
const M = $('#map'); if (M && window.LAND) {
  const R = 5, hh = R * Math.sqrt(3), W = (LAND.cols - 1) * R * 1.5 + 2 * R, H = (LAND.rows + .5) * hh, pic = M.appendChild(svg('svg', { viewBox: `0 0 ${W} ${H.toFixed(1)}`, role: 'img' })), names = new Intl.DisplayNames([LANG], { type: 'region' }), cell = new Map(); let seen = new Set(), now = {}
  const xy = (c, k) => [R + c * R * 1.5, (k + .5 + (c % 2) / 2) * hh], draw = a => { let s = ''; for (let i = 0; i < a.length; i += 2) s += hexAt(...xy(a[i], a[i + 1]), R - .5); return s }
  for (const [iso, a] of Object.entries(LAND.at)) for (let i = 0; i < a.length; i += 2) cell.set(a[i] + ',' + a[i + 1], iso)
  const real = window.WORLD ? M.appendChild(svg('svg', { viewBox: '0 10 1000 400', role: 'img' })) : null, realP = {}
  if (real) real.style.display = 'none'
  let held = null, lit = null, realOn = false
  const tint = iso => now[iso] ? 'g' : seen.has(iso) ? 'ever' : 'off'
  const light = iso => { if (lit && lit !== iso && realP[lit]) realP[lit].setAttribute('class', tint(lit)); lit = iso; if (iso && realP[iso]) realP[iso].setAttribute('class', tint(iso) + ' lit') }
  if (real) for (const [iso, d] of Object.entries(window.WORLD)) { const q = svg('path', { d, class: 'off' }); real.appendChild(q); realP[iso] = q
    q.onpointermove = e => { if (e.pointerType === 'mouse' && !held) mark(iso, e.clientX, e.clientY) }
    q.onpointerdown = e => { if (iso === held) return letGo(); held = iso; mark(iso, e.clientX, e.clientY) }
    q.onpointerleave = e => { if (e.pointerType === 'mouse' && !held) mark(null) } }
  const paint = d => { now = d ? d.geo.by_alpha2 : {}; seen = new Set(d?.ever); const p = { off: '', ever: '', g: '' }; for (const [iso, a] of Object.entries(LAND.at)) p[now[iso] ? 'g' : seen.has(iso) ? 'ever' : 'off'] += draw(a); pic.replaceChildren(...Object.entries(p).map(([c, d]) => svg('path', { class: c, d }))); if (held) pic.append(svg('path', { class: 'on', d: draw(LAND.at[held]) })); pic.setAttribute('aria-label', d ? tr('Map of the world. Computers are training in {n} countries now.', { n: placed(d).length }) : '')
    if (real) for (const [iso, q] of Object.entries(realP)) q.setAttribute('class', iso === lit ? tint(iso) + ' lit' : tint(iso)) }
  paint(); views.push(paint)
  // a press (a tap on a phone) picks a country and keeps it in focus; a second press on it lets go
  const pickAt = e => { const b = pic.getBoundingClientRect(), x = (e.clientX - b.left) * W / b.width, y = (e.clientY - b.top) * H / b.height; let iso, near = 9; for (let c = Math.round((x - R) / R / 1.5) - 1, n = c + 2; c <= n; c++) { const k = Math.round(y / hh - .5 - (c % 2) / 2), [X, Y] = xy(c, k), q = Math.hypot(x - X, y - Y); if (q < near && cell.has(c + ',' + k)) { near = q; iso = cell.get(c + ',' + k) } } return iso }
  const info = el('p', { className: 'map-info' }); M.parentNode.appendChild(info)
  const setInfo = iso => { if (!iso) { info.textContent = tr('Touch or hover a country'); return } info.replaceChildren(el('b', { textContent: names.of(iso) }), ': ' + (D ? (now[iso] ? tr('{n} training now', { n: num(now[iso]) }) : seen.has(iso) ? tr('Nobody now, but somebody has been here before') : tr('Nobody yet')) : '')) }
  setInfo(null)
  const mark = (iso, cx, cy) => { $('.on', pic)?.remove(); light(iso); if (!iso) { setInfo(null); return hideTip() } pic.append(svg('path', { class: 'on ' + tint(iso), d: draw(LAND.at[iso]) })); setInfo(iso); hideTip() }
  const letGo = () => { held = null; light(null); $('.on', pic)?.remove(); setInfo(null); hideTip() }
  pic.onpointerdown = e => { const iso = pickAt(e); if (iso && iso === held) return letGo(); held = iso || null; if (iso) mark(iso, e.clientX, e.clientY); else { $('.on', pic)?.remove(); hideTip() } }
  pic.onpointermove = e => { if (e.pointerType === 'mouse') { if (!held) mark(pickAt(e), e.clientX, e.clientY) } else if (held) { const iso = pickAt(e); if (iso && iso !== held) { held = iso; mark(iso, e.clientX, e.clientY) } } }
  pic.onpointerleave = e => { if (e.pointerType === 'mouse' && !held) mark(null) }
  addEventListener('pointerdown', e => { if (held && !(pic.contains(e.target) || real?.contains(e.target))) letGo() }, true)
  if (real) {
    const cap = M.nextElementSibling?.classList.contains('tiles-when') ? M.nextElementSibling : M, net = cap.querySelector('a')
    const wrap = el('span', { className: 'map-alt' }), ask = wrap.appendChild(el('span', { textContent: tr('Allergic to hexagons?') + ' ' })), link = wrap.appendChild(el('a', { href: '#', role: 'button', textContent: tr('See the real map') }))
    if (net) { wrap.insertBefore(el('span', { textContent: ' · ' }), ask); wrap.insertBefore(net, wrap.firstChild) }
    cap.appendChild(wrap)
    link.onclick = e => { e.preventDefault(); realOn = !realOn; real.style.display = realOn ? '' : 'none'; pic.style.display = realOn ? 'none' : ''; ask.style.display = realOn ? 'none' : ''; link.textContent = realOn ? tr('Back to the hexagons') : tr('See the real map'); hideTip(); held = null; light(null); $('.on', pic)?.remove() }
  }
}
const chart = $('.chart#loss'); if (chart && chart.dataset.mode === 'perplexity' && window.CrowdPerplexity) {
  const CP = window.CrowdPerplexity
  const key = chart.appendChild(el('ul', { className: 'loss-key' })); key.setAttribute('aria-hidden', 'true')
  const pic = chart.appendChild(svg('svg', { role: 'img', tabindex: 0 }))
  const note = $('[data-loss-note]')
  let metric = ($('#loss-metric input:checked') || {}).value || 'ppl'
  let pts = [], k = -1, box = {}, hasHeldout = false
  const render = () => {
    if (k >= 0) { k = -1; hideTip() }
    const W = chart.clientWidth, H = 330, T = 12, B = 34, plotH = H - T - B
    const r = D?.rounds || []
    const series = CP.buildSeries(r, D?.stats?.lossHistory)
    hasHeldout = series.hasHeldout
    if (!W || !series.primary.length) { pts = []; key.replaceChildren(); pic.replaceChildren(); return }
    const isPpl = metric !== 'loss'
    const valOf = p => isPpl ? p.ppl : p.loss
    const hasSecondaryLine = series.secondary.length > 1
    const allVals = [...series.primary, ...(hasSecondaryLine ? series.secondary : [])].map(valOf)
    const scale = isPpl ? CP.logScale(allVals, plotH, 34) : CP.linearScale(allVals, plotH, 34)
    const tickLabels = isPpl ? scale.ticks.map(t => CP.formatPpl(t, num, true)) : scale.ticks.map(t => CP.formatLossTick(t, scale.step, num))
    const endLabel = isPpl ? CP.formatPpl(series.last.ppl, num, false) : num(series.last.loss, 2, 2)
    const L = Math.max(38, Math.ceil(14 + Math.max(...tickLabels.map(s => s.length)) * 8.4))
    const R = Math.max(70, Math.ceil(22 + endLabel.length * 9.5))
    const plotW = Math.max(1, W - L - R)
    const Y = isPpl
      ? v => T + (Math.log(scale.hi) - Math.log(Math.max(v, 1))) / (Math.log(scale.hi) - Math.log(scale.lo)) * plotH
      : v => T + (scale.hi - v) / (scale.hi - scale.lo) * plotH
    const X = series.useHist
      ? i => L + (series.primary.length === 1 ? .5 : i / (series.primary.length - 1)) * plotW
      : series.t1 === series.t0
        ? () => L + plotW / 2
        : t => L + (t - series.t0) / (series.t1 - series.t0) * plotW
    const xOf = p => series.useHist ? X(p.index) : X(p.ts)

    const primaryPts = series.primary.map(p => ({ x: xOf(p), y: Y(valOf(p)), p }))
    const secondaryPts = hasSecondaryLine ? series.secondary.map(p => ({ x: xOf(p), y: Y(valOf(p)), p })) : []
    pts = (hasSecondaryLine || !series.hasHeldout ? series.hover : series.primary).map(p => ({ x: xOf(p), y: Y(valOf(p)), p }))
    box = { L, R, T, B, H, W }

    key.replaceChildren(
      el('li', {}, el('i', { className: 'k-main' }), series.hasHeldout
        ? tr(isPpl ? 'Held-out perplexity (log)' : 'Held-out loss')
        : tr(isPpl ? 'Training perplexity (log)' : 'Training loss')),
      ...(hasSecondaryLine ? [el('li', {}, el('i', { className: 'k-ref' }), tr(isPpl ? 'Training perplexity' : 'Training loss'))] : [])
    )
    if (note) {
      note.textContent = series.hasHeldout
        ? (hasSecondaryLine
          ? tr('Measured on fixed held-out text the model never trains on. Dashed line: training text.')
          : tr('Measured on fixed held-out text the model never trains on.'))
        : tr('Measured on training text — the server is not publishing held-out evaluations yet. Held-out perplexity will become the main line automatically once enabled.')
    }

    const firstTxt = isPpl ? CP.formatPpl(series.first.ppl, num, false) : num(series.first.loss, 2, 2)
    const lastTxt = endLabel
    const aria = series.useHist
      ? (isPpl ? tr('Perplexity {n}', { n: lastTxt }) : tr('Loss {n}', { n: lastTxt }))
      : series.hasHeldout
        ? (isPpl
          ? tr('Held-out perplexity per round on a logarithmic scale, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.', { a: firstTxt, t: clock(series.first.ts), b: lastTxt, u: clock(series.last.ts) })
          : tr('Held-out loss per round, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.', { a: firstTxt, t: clock(series.first.ts), b: lastTxt, u: clock(series.last.ts) }))
        : (isPpl
          ? tr('Average perplexity per round on a logarithmic scale, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.', { a: firstTxt, t: clock(series.first.ts), b: lastTxt, u: clock(series.last.ts) })
          : tr('Average loss per round, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.', { a: firstTxt, t: clock(series.first.ts), b: lastTxt, u: clock(series.last.ts) }))
    pic.setAttribute('viewBox', `0 0 ${W} ${H}`)
    pic.setAttribute('aria-label', aria)
    pic.replaceChildren()

    const xEnd = L + plotW
    scale.ticks.forEach((v, i) => {
      const y = Y(v)
      pic.append(svg('line', { class: 'grid', x1: L, x2: xEnd, y1: y, y2: y }), svg('text', { x: L - 8, y: y + 5, 'text-anchor': 'end' }, tickLabels[i]))
    })
    if (!series.useHist && series.t1 > series.t0) {
      const totalDays = (series.t1 - series.t0) / 86400
      const maxLabels = Math.max(2, Math.floor(plotW / 76))
      const dayStep = Math.max(W < 600 ? 2 : 1, Math.ceil(totalDays / maxLabels))
      const day = new Date(series.t0 * 1000)
      day.setUTCHours(24, 0, 0, 0)
      let drawn = 0
      for (let guard = 0; guard < 64; guard++) {
        const t = day.getTime() / 1000
        if (!Number.isFinite(t) || t >= series.t1) break
        const x = X(t)
        if (x >= L + 22 && x <= xEnd - 22) {
          pic.append(svg('text', { x, y: H - 8, 'text-anchor': 'middle' }, day.toLocaleDateString(EN ? 'en-GB' : LANG, { day: 'numeric', month: 'short', timeZone: 'UTC' })))
          drawn++
        }
        day.setUTCDate(day.getUTCDate() + dayStep)
      }
      if (!drawn) {
        const fmt = ts => new Date(ts * 1000).toLocaleDateString(EN ? 'en-GB' : LANG, { day: 'numeric', month: 'short', timeZone: 'UTC' })
        pic.append(svg('text', { x: L, y: H - 8 }, fmt(series.t0)), svg('text', { x: xEnd, y: H - 8, 'text-anchor': 'end' }, fmt(series.t1)))
      }
    } else if (series.useHist && primaryPts.length > 1) {
      pic.append(svg('text', { x: L, y: H - 8 }, tr('Earlier')), svg('text', { x: xEnd, y: H - 8, 'text-anchor': 'end' }, tr('Now')))
    }
    if (secondaryPts.length > 1) {
      pic.append(svg('path', { class: 'line-ref', d: secondaryPts.map((pt, i) => (i ? 'L' : 'M') + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1)).join('') }))
    }
    if (primaryPts.length > 1) {
      pic.append(svg('path', { class: 'line', d: primaryPts.map((pt, i) => (i ? 'L' : 'M') + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1)).join('') }))
    }
    if (series.hasHeldout && primaryPts.length > 1 && primaryPts.length <= 24) {
      for (const pt of primaryPts.slice(0, -1)) pic.append(svg('circle', { class: 'dot', cx: pt.x, cy: pt.y, r: 3 }))
    }
    const e = primaryPts.at(-1)
    pic.append(svg('circle', { class: 'dot', cx: e.x, cy: e.y, r: 5 }), svg('text', { class: 'last', x: e.x + 12, y: e.y + 6 }, endLabel))
  }
  const at = (i, cx, cy) => {
    for (const n of $$('.cross,.here', pic)) n.remove()
    if (i < 0 || !pts[i]) return hideTip()
    const pt = pts[i], p = pt.p, b = pic.getBoundingClientRect(), isPpl = metric !== 'loss'
    pic.append(
      svg('line', { class: 'cross', x1: pt.x, x2: pt.x, y1: box.T, y2: box.H - box.B }),
      svg('circle', { class: (p.isHeldout || !hasHeldout ? 'dot' : 'dot-ref') + ' here', cx: pt.x, cy: pt.y, r: 6 })
    )
    let head, rows
    if (p.isHeldout) {
      const hp = CP.formatPpl(p.heldoutPpl, num, false), hl = num(p.heldoutLoss, 2, 2)
      head = isPpl ? tr('Held-out perplexity {n}', { n: hp }) : tr('Held-out loss {n}', { n: hl })
      rows = [isPpl ? tr('Held-out loss {n}', { n: hl }) : tr('Held-out perplexity {n}', { n: hp })]
      if (p.trainLoss != null) {
        const tp = CP.formatPpl(p.trainPpl, num, false), tl = num(p.trainLoss, 2, 2)
        rows.push(isPpl
          ? tr('Training perplexity {p} (loss {l})', { p: tp, l: tl })
          : tr('Training loss {l} (perplexity {p})', { l: tl, p: tp }))
      }
    } else {
      const tp = CP.formatPpl(p.ppl, num, false), tl = num(p.loss, 2, 2)
      head = hasHeldout
        ? (isPpl ? tr('Training perplexity {n}', { n: tp }) : tr('Training loss {n}', { n: tl }))
        : (isPpl ? tr('Perplexity {n}', { n: tp }) : tr('Loss {n}', { n: tl }))
      rows = [
        isPpl ? tr('Loss {n}', { n: tl }) : tr('Perplexity {n}', { n: tp }),
        tr('Like choosing between {n} words', { n: num(Math.round(p.ppl)) })
      ]
    }
    if (p.q) rows.push(p.q.deltas != null ? tr('{t}, {n} results', { t: clock(p.q.ts), n: num(p.q.deltas) }) : clock(p.q.ts))
    showTip(cx ?? b.left + pt.x * (b.width || box.W) / box.W, cy ?? b.top + pt.y * (b.height || box.H) / box.H, head, ...rows)
  }
  pic.onpointermove = pic.onpointerdown = e => { if (!pts.length) return; const b = pic.getBoundingClientRect(), x = (e.clientX - b.left) * box.W / (b.width || box.W); k = pts.reduce((best, p, i) => Math.abs(p.x - x) < Math.abs(pts[best].x - x) ? i : best, 0); at(k, e.clientX, e.clientY) }
  pic.onpointerleave = pic.onblur = () => { k = -1; at(-1) }
  pic.onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d && pts.length) { e.preventDefault(); k = k < 0 ? pts.length - 1 : Math.max(0, Math.min(pts.length - 1, k + d)); at(k) } }
  for (const b of $$('#loss-metric input')) b.onchange = () => { metric = b.value; k = -1; hideTip(); render() }
  const ro = new ResizeObserver(render); ro.observe(chart); views.push(render)
} else if (chart) {
  const pic = chart.appendChild(svg('svg', { role: 'img', tabindex: 0 })); let pts = [], k = -1, box = {}
  const render = () => {
    const W = chart.clientWidth, H = 330, L = 34, R = 70, T = 12, B = 34, r = D?.rounds || [], hist = Array.isArray(D?.stats?.lossHistory) ? D.stats.lossHistory.map(Number).filter(Number.isFinite) : []
    const useHist = hist.length > 0 && r.length < 2, vals = useHist ? (r.length === 1 ? [...hist, Number(r[0].loss)] : hist) : r.map((q, i) => i === 0 ? startOf(r) : q.loss)
    if (!W || !vals.length) { pts = []; pic.replaceChildren(); return }
    const lo = Math.floor(Math.min(...vals) - .1), hi0 = Math.ceil(Math.max(...vals, useHist ? vals[0] : startOf(r))), hi = hi0 <= lo ? lo + 1 : hi0
    const Y = v => T + (hi - v) / (hi - lo) * (H - T - B), t0 = !useHist && r.length ? r[0].ts : 0, t1 = !useHist && r.length ? r.at(-1).ts : 0
    const X = useHist ? i => L + (vals.length === 1 ? .5 : i / (vals.length - 1)) * (W - L - R) : r.length === 1 ? () => L + (W - L - R) / 2 : t => L + (t - t0) / (t1 - t0) * (W - L - R)
    pts = useHist ? vals.map((v, i) => ({ x: X(i), y: Y(v), v, q: r.length === 1 && i === vals.length - 1 ? r[0] : null })) : r.map((q, i) => ({ x: X(q.ts), y: Y(vals[i]), v: vals[i], q }))
    box = { L, R, T, B, H, W }; pic.setAttribute('viewBox', `0 0 ${W} ${H}`); pic.setAttribute('aria-label', useHist
      ? tr('Loss {n}', { n: num(vals.at(-1), 2, 2) })
      : tr('Average loss per round, from {a} on {t} to {b} on {u}. Lower is better. Use the arrow keys to read each round.', { a: num(startOf(r), 2, 2), t: clock(t0), b: num(r.at(-1).loss, 2, 2), u: clock(t1) })); pic.replaceChildren()
    for (let v = lo; v <= hi; v++) pic.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: Y(v), y2: Y(v) }), svg('text', { x: 0, y: Y(v) + 5 }, v))
    if (!useHist && r.length > 1) {
      const day = new Date(t0 * 1000); day.setHours(24, 0, 0, 0); const step = W < 600 ? 2 : 1; for (let i = 0, t = day / 1000; t < t1; t += 86400, i++) if (i % step === 0) pic.append(svg('text', { x: X(t), y: H - 8, 'text-anchor': 'middle' }, new Date(t * 1000).toLocaleDateString(EN ? 'en-GB' : LANG, { day: 'numeric', month: 'short' })))
    } else if (useHist && vals.length > 1) {
      pic.append(svg('text', { x: L, y: H - 8 }, tr('Earlier')), svg('text', { x: W - R, y: H - 8, 'text-anchor': 'end' }, tr('Now')))
    }
    const e = pts.at(-1)
    if (pts.length > 1) pic.append(svg('path', { class: 'line', d: pts.map((p, i) => (i ? 'L' : 'M') + p.x.toFixed(1) + ' ' + p.y.toFixed(1)).join('') }))
    pic.append(svg('circle', { class: 'dot', cx: e.x, cy: e.y, r: 5 }), svg('text', { class: 'last', x: e.x + 12, y: e.y + 6 }, num(e.v, 2, 2)))
  }
  const at = (i, cx, cy) => { for (const n of $$('.cross,.here', pic)) n.remove(); if (i < 0 || !pts[i]) return hideTip(); const p = pts[i], b = pic.getBoundingClientRect(); pic.append(svg('line', { class: 'cross', x1: p.x, x2: p.x, y1: box.T, y2: box.H - box.B }), svg('circle', { class: 'dot here', cx: p.x, cy: p.y, r: 6 })); const rows = [tr('Like choosing between {n} words', { n: num(perplexity(p.v)) })]; if (p.q) rows.push(tr('{t}, {n} results', { t: clock(p.q.ts), n: num(p.q.deltas) })); showTip(cx ?? b.left + p.x, cy ?? b.top + p.y, tr('Loss {n}', { n: num(p.v, 2, 2) }), ...rows) }
  pic.onpointermove = e => { if (!pts.length) return; const x = e.clientX - pic.getBoundingClientRect().left; k = pts.reduce((b, p, i) => Math.abs(p.x - x) < Math.abs(pts[b].x - x) ? i : b, 0); at(k, e.clientX, e.clientY) }
  pic.onpointerleave = pic.onblur = () => { k = -1; at(-1) }; pic.onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d && pts.length) { e.preventDefault(); k = k < 0 ? pts.length - 1 : Math.max(0, Math.min(pts.length - 1, k + d)); at(k) } }
  const ro = new ResizeObserver(render); ro.observe(chart); views.push(render)
}
// ---- people
const lb = $('#lb'); if (lb && window.PEOPLE) {
  const P = window.PEOPLE, who = $('#who'), more = $('#lb-more'), say = $('#lb-say'); let period = ($('#period input:checked') || {}).value || 'week', measure = ($('#measure input:checked') || {}).value || 'tokens', size = 15, ready = false, speedReady = false, speeds = {}
  const shield = () => { const s = svg('svg', { class: 'shield', viewBox: '0 0 24 24', role: 'img', 'aria-label': tr('Power user') }); s.append(svg('path', { d: 'M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z' })); s.onpointerenter = e => showTip(e.clientX, e.clientY, tr('Power user')); s.onpointerleave = hideTip; return s }
  const headTokens = $('.lb-head-tokens'), headSpeed = $('.lb-head-speed'), speedNote = $('#lb-speed-note')
  const pickMeasure = () => { const speed = measure === 'speed'; if (headTokens) headTokens.hidden = speed; if (headSpeed) headSpeed.hidden = !speed; if (speedNote) speedNote.hidden = !speed }
  const list = () => {
    if (!ready) return
    const q = who.value.trim().toLowerCase()
    if (measure === 'speed') {
      if (!speedReady) { lb.replaceChildren(); say.textContent = tr('Loading the list'); more.hidden = true; return }
      const allowed = new Set(P[period].map(u => u[0])), all = Object.entries(speeds).filter(([name]) => allowed.has(name)).sort((a, b) => b[1][0] - a[1][0]), found = q ? all.filter(([name]) => name.toLowerCase().includes(q)) : all
      lb.replaceChildren(...found.slice(0, size).map(([name, [v, n]], i) => el('tr', {}, el('td', { textContent: num(i + 1) }), el('td', { textContent: name }), el('td', {}, num(v), el('span', { textContent: ' tok/s' })), el('td', { textContent: num(n) }))))
      say.textContent = q ? (found.length === 1 ? tr('1 name with “{q}”.', { q: who.value.trim() }) : found.length ? tr('{n} names with “{q}”.', { n: num(found.length), q: who.value.trim() }) : tr('Nobody with “{q}” in this period.', { q: who.value.trim() })) : tr('{n} people with a speed.', { n: num(all.length) }); more.hidden = found.length <= size; return
    }
    const all = P[period].map((u, i) => [i + 1, ...u]), found = q ? all.filter(u => u[1].toLowerCase().includes(q)) : all, total = P[period].reduce((s, u) => s + u[1], 0)
    lb.replaceChildren(...found.slice(0, size).map(([i, name, tokens, tasks, power]) => { const n = el('td', { textContent: name }); if (power) n.append(shield()); return el('tr', {}, el('td', { textContent: num(i) }), n, el('td', { textContent: !EN ? short(tokens) : tokens >= 1e9 ? num(tokens / 1e9, 2) + ' billion' : tokens >= 1e6 ? num(Math.round(tokens / 1e6)) + ' million' : short(tokens) }), el('td', { textContent: num(tasks) })) }))
    say.textContent = q ? (found.length === 1 ? tr('1 name with “{q}”.', { q: who.value.trim() }) : found.length ? tr('{n} names with “{q}”.', { n: num(found.length), q: who.value.trim() }) : tr('Nobody with “{q}” in this period.', { q: who.value.trim() })) : tr('{n} people, {t} tokens.', { n: num(all.length), t: short(total) }); more.hidden = found.length <= size
  }
  for (const i of $$('#period input')) i.onchange = () => { period = i.value; size = 15; list() }
  for (const i of $$('#measure input')) i.onchange = () => { measure = i.value; size = 15; pickMeasure(); list() }
  who.oninput = () => { size = 15; list() }; more.onclick = () => { size += 50; list() }; more.hidden = true; say.textContent = tr('Loading the list'); pickMeasure()
  const row = u => [u.username, u.tokens ?? u.totalTokens, u.submissions ?? u.contributions, u.power ? 1 : 0], get = async p => { const r = await fetch(API + p, { signal: AbortSignal.timeout(15000) }); if (!r.ok) throw Error(r.status); return r.json() }
  Promise.all([get('/api/leaderboard/daily?days=1&limit=1000'), get('/api/leaderboard/daily?days=7&limit=1000'), get('/api/leaderboard')]).then(([a, b, c]) => { P.day = a.leaderboard.map(row); P.week = b.leaderboard.map(row); P.all = c.map(row).sort((x, y) => y[1] - x[1]) }).catch(e => console.info('Showing the saved list:', e.message)).finally(() => { ready = true; list() })
  // speed per person from the public log: tokens a second of each result, from its pool's start to its
  // delivery (the same figure the console shows), the mean over the results the log still holds
  Promise.all([get('/api/public_log?limit=2000'), get('/api/stats').catch(() => null)]).then(([d, stats]) => {
    const pools = new Map(), got = new Map()
    for (const e of d.events || []) {
      if (e.type === 'pool_start') pools.set(e.pool, e)
      else if (e.type === 'submission') {
        const p = pools.get(e.pool), count = window.CrowdRates.work(p, e, stats)
        if (!p || !count || e.ts <= p.ts) continue
        if (!got.has(e.user)) got.set(e.user, [])
        got.get(e.user).push(count / (e.ts - p.ts))
      }
    }
    for (const [u, a] of got) speeds[u] = [Math.round(a.reduce((s, x) => s + x, 0) / a.length), a.length]
  }).catch(() => {}).finally(() => { speedReady = true; if (measure === 'speed') list() })
}
{ const box = $('#coders'); if (box && window.PEOPLE) box.replaceChildren(...window.PEOPLE.code.map(n => el('li', {}, el('a', { href: 'https://github.com/' + encodeURIComponent(n), textContent: n, target: '_blank', rel: 'noopener' })))) }

// ---- giving text: sent only from the real address, never from a draft
const give = $('#give'); if (give) {
  const real = /(^|\.)crowdgpt\.net$/.test(location.hostname), files = $('#g-files'), say = $('#g-say'), listed = $('#g-list'), good = f => /\.(txt|md|json|jsonl|csv)$/i.test(f.name) && f.size <= 50 * 1024 * 1024, size = n => n < 1048576 ? num(n / 1024, 1) + ' KB' : num(n / 1048576, 1) + ' MB'
  files.onchange = () => listed.replaceChildren(...[...files.files].map(f => el('li', { textContent: `${f.name}, ${size(f.size)}` + (good(f) ? '' : '. ' + tr('This one can’t be sent: wrong type or too large')) })))
  give.onsubmit = async e => {
    e.preventDefault(); const text = $('#g-text').value.trim(), all = [...files.files], send = $('#g-send')
    if (!text && !all.length) { say.textContent = tr('Paste some text or choose a file first.'); return $('#g-text').focus() }
    if (!all.every(good)) { say.textContent = tr('Remove the files that can’t be sent and try again.'); return files.focus() }
    if (!$('#g-ok').checked) { say.textContent = tr('Please confirm that the text may be used.'); return $('#g-ok').focus() }
    if (!real) { say.textContent = tr('This is a draft of the site, so nothing was sent.'); return }
    const fd = new FormData(); if (text) fd.append('file', new Blob([text], { type: 'text/plain' }), `${Date.now()}_${$('#g-name').value.trim().replace(/[^a-z0-9]/gi, '_') || 'anon'}_text.txt`); for (const f of all) fd.append('file', f, f.name)
    send.disabled = true; say.textContent = tr('Sending…')
    try { const r = await fetch('https://upload.crowdgpt.net', { method: 'POST', body: fd, signal: AbortSignal.timeout(120000) }); if (!r.ok) throw Error(r.status); give.reset(); listed.replaceChildren(); say.textContent = tr('It arrived. Thank you. A maintainer will read it before it is used.') }
    catch { say.textContent = tr('It couldn’t be sent. Your text is still here, so you can try again in a moment.') } finally { send.disabled = false }
  }
}

// ---- a line of news from the maintainer: in the HTML for the first paint, then refreshed from announcement.txt
const news = $('.news'); if (news) {
  const p = $('p', news), btn = $('button', news)
  const apply = raw => {
    const t = String(raw || '').trim()
    if (!t) { news.hidden = true; return }
    if (p) p.textContent = t
    if ($('.draft') || store.get('news') === t) { news.hidden = true; return }
    news.hidden = false
    if (btn) btn.onclick = () => { store.set('news', t); news.hidden = true }
  }
  apply(p?.textContent)
  fetch(UP + 'announcement.txt?t=' + Math.floor(Date.now() / 60000)).then(r => r.ok ? r.text() : null).then(t => { if (t !== null) apply(t) }).catch(() => {})
}

{ const on = $('.side [aria-current]'), box = on?.closest('.side'); if (box && box.scrollHeight > box.clientHeight) box.scrollTop += on.getBoundingClientRect().top - box.getBoundingClientRect().top - box.clientHeight / 3 }

// ---- addresses of the previous site
if (document.body.classList.contains('home')) { const to = { roadmap: 'roadmap/', install: 'install/', about: 'docs/tasks/', status: 'status/', contributors: 'people/', leaderboard: 'leaderboard/', submit: 'give-text/', contact: 'contact/' }[location.hash.replace(/^#\/?/, '')]; if (to) location.replace(UP + to) }
// ---- languages: the menu opens under its button, and a choice made there is kept for the next pages (see the start of each page)
const pick = $('.lang-open'); if (pick) {
  const box = $('#langs');
  const place = () => {
    const pad = 8, b = pick.getBoundingClientRect(), vw = root.clientWidth;
    const w = Math.min(vw - pad * 2, box.getBoundingClientRect().width || 190);
    const left = Math.max(pad, Math.min(b.right - w, vw - w - pad));
    const top = Math.max(pad, b.bottom + 6);
    box.style.top = top + 'px';
    box.style.left = left + 'px';
    box.style.right = 'auto';
    box.style.maxHeight = 'calc(100dvh - ' + (top + pad) + 'px)';
  };
  box.addEventListener('beforetoggle', e => { if (e.newState === 'open') place() });
  box.addEventListener('toggle', e => { if (e.newState === 'open') place() });
  addEventListener('resize', () => { if (box.matches(':popover-open')) place() });
  for (const a of $$('[data-lang]')) a.addEventListener('click', () => { store.set('lang', a.dataset.lang); if (location.hash && a.dataset.offer !== undefined) a.hash = location.hash })
}
$('#menu').addEventListener('click', e => { if (e.target.closest('a') && e.currentTarget.matches(':popover-open')) e.currentTarget.hidePopover() })
$('#menu').addEventListener('beforetoggle', e => { if (e.newState === 'open') { const t = $('.top').getBoundingClientRect().bottom; e.currentTarget.style.top = t + 'px'; e.currentTarget.style.maxHeight = 'calc(100dvh - ' + t + 'px)' } })
for (const d of $$('details.more')) { const s = $('summary', d); addEventListener('click', e => { if (d.open && !d.contains(e.target)) d.open = false }); d.addEventListener('keydown', e => { if (e.key === 'Escape') { d.open = false; s.focus() } }); for (const a of $$('a', d)) a.addEventListener('click', () => { d.open = false }) }
{ const m = $('#menu'), small = matchMedia('(max-width:960px)'), set = () => { small.matches ? m.setAttribute('popover', '') : m.removeAttribute('popover') }; set(); small.addEventListener('change', set) }
if ($('[data-n],[data-goal],[data-bar],#map,.chart#hours,.chart#loss')) { refresh(); setInterval(() => { if (!document.hidden) refresh() }, 300000) }
}
