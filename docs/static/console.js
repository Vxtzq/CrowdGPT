// The console: log in, create an account, and see what happened to your own work.
// Everything shown comes from your account (/auth/me) and from the server's public log.
addEventListener('DOMContentLoaded', () => {
  const K = window.kit || {}, { API, $, $$, el, svg, num, short, store, showTip, hideTip } = K, con = $('#c-out'), inside = $('#c-in'), title = $('#c-title'), leave = $('#c-leave')
  // a cached site.js from before the console was translated has no tr/LANG/EN in window.kit
  const tr = K.tr || ((s, v = {}) => (window.L10N?.[s] ?? s).replace(/\{(\w+)\}/g, (_, k) => v[k])), LANG = K.LANG || document.documentElement.lang || 'en', EN = K.EN ?? LANG === 'en'
  // passwords are only asked for on the official address, or on a copy running on your own computer
  const real = location.protocol === 'https:' && /^(www\.)?crowdgpt\.net$/.test(location.hostname) || /^(localhost|127\.0\.0\.1)$/.test(location.hostname)
  const kept = { get: () => { try { return sessionStorage.getItem('session') } catch { return null } }, set: v => { try { v ? sessionStorage.setItem('session', v) : sessionStorage.removeItem('session') } catch {} } }
  const ask = async (path, body, token, method = body ? 'POST' : 'GET') => {
    let r; try { r = await fetch(API + path, { method, credentials: 'omit', headers: { ...(body && { 'Content-Type': 'application/json' }), ...(token && { Authorization: 'Bearer ' + token }) }, body: body && JSON.stringify(body), signal: AbortSignal.timeout(20000) }) } catch { throw Object.assign(Error('no answer'), { status: 0 }) }
    const d = await r.json().catch(() => ({})); if (!r.ok) throw Object.assign(Error(d.detail || r.status), { status: r.status }); return d
  }

  // ---- words
  const LATER = tr('The server can’t be reached right now. Try again in a moment.'), WORDS = { 'Username taken': tr('That name is already taken.'), 'Email registered': tr('There is already an account with this email.'), 'Username 3-20 chars': tr('The name needs 3 to 20 characters.'), 'Invalid chars': tr('The name can only have letters, numbers, - and _.'), 'Prohibited words': tr('Please choose another name.'), 'Invalid email': tr('Check the email address.'), 'Password too short': tr('The password needs at least 6 characters.') }
  const why = (e, fresh) => e.status === 401 ? tr('That name and password don’t match.') : e.status === 403 ? (fresh ? tr('That name can’t be used.') : tr('This account is suspended.')) : e.status === 429 ? (fresh ? tr('Too many tries from your connection. Try again in an hour.') : tr('Too many tries. Wait ten minutes and try again.')) : WORDS[e.message] || LATER
  // a text that depends on a number: the build finds both forms of every many(...) call, and each language picks its own with PluralRules
  const rule = new Intl.PluralRules(LANG), many = (n, one, more, v = {}) => tr(rule.select(n) === 'one' ? one : more, { n: num(n), ...v })
  const span = s => s < 5400 ? many(Math.max(1, Math.round(s / 60)), '{n} minute', '{n} minutes') : s < 172800 ? many(Math.round(s / 3600), '{n} hour', '{n} hours') : many(Math.round(s / 86400), '{n} day', '{n} days')
  const every = s => s < 5400 ? many(Math.max(1, Math.round(s / 60)), 'every minute', 'every {n} minutes') : s < 172800 ? many(Math.round(s / 3600), 'every hour', 'every {n} hours') : many(Math.round(s / 86400), 'every day', 'every {n} days')
  const lately = s => s < 5400 ? many(Math.max(1, Math.round(s / 60)), 'over the last minute', 'over the last {n} minutes') : s < 172800 ? many(Math.round(s / 3600), 'over the last hour', 'over the last {n} hours') : many(Math.round(s / 86400), 'over the last day', 'over the last {n} days')
  const pct = f => Number(f).toLocaleString(LANG, { style: 'percent', maximumFractionDigits: 0 })
  // sentences one after another: a space between them, except after the full stop of Chinese and Japanese
  const glue = (...a) => a.flat().filter(Boolean).join(' ').replace(/([。！？])\s+/g, '$1')
  const at = ts => new Date(ts * 1000).toLocaleTimeString(EN ? 'en-GB' : LANG, { hour: '2-digit', minute: '2-digit' }), median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length ? s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2 : 0 }
  const speed = v => num(v < 100 ? v : Math.round(v / 10) * 10)
  const show = (form, text = '') => { stop(); con.hidden = false; inside.hidden = true; leave.hidden = true; title.textContent = tr('Console'); document.title = tr('Console') + ' · CrowdGPT'; for (const f of $$('form', con)) f.hidden = f.id !== form; $(`#${form} .c-say`).textContent = text }

  // ---- the public log, put together again: who worked on what, with whom, and where it went
  const PER_STEP = 2 * 2048   // two texts of 2,048 tokens in each step
  const follow = (events, names) => {
    const pools = new Map(), joins = [], ups = [], ev = [...events].sort((a, b) => a.ts - b.ts)
    for (const e of ev) {
      if (e.type === 'pool_start') pools.set(e.pool, { id: e.pool, start: e.ts, tokens: e.steps * PER_STEP, chunk: e.chunk, subs: [] })
      else if (e.type === 'aggregation') joins.push(e); else if (e.type === 'hf_upload') ups.push(e)
      const p = pools.get(e.pool); if (!p) continue
      if (e.type === 'submission') p.subs.push({ user: e.user, ts: e.ts, speed: p.tokens / Math.max(1, e.ts - p.start) })
      else if (e.type === 'pool_passed') p.passed = e.ts; else if (e.type === 'pool_discarded') p.dropped = e.ts
    }
    const all = [...pools.values()], mine = []
    for (const p of all) {
      if (p.passed) { p.join = joins.find(j => j.ts >= p.passed); p.up = p.join && ups.find(u => u.ts >= p.join.ts && u.step >= p.join.step) }
      p.me = p.subs.find(s => names.includes(s.user)); p.other = p.subs.find(s => s !== p.me); if (p.me) mine.push(p)
    }
    return { all, mine: mine.sort((a, b) => a.me.ts - b.me.ts), from: ev[0]?.ts || 0 }
  }

  // what all your computers delivered together in their last two hours of work
  const together = mine => { const last = mine.at(-1), recent = mine.filter(p => last.me.ts - p.me.ts < 7200), from = Math.min(...recent.map(p => p.start)); return { rate: recent.reduce((a, p) => a + p.tokens, 0) / Math.max(1, last.me.ts - from), time: last.me.ts - from } }

  // ---- pictures
  const hex = (x, y, r) => { const h = r * .866, s = r / 2; return `M${(x - r).toFixed(1)} ${y.toFixed(1)}L${(x - s).toFixed(1)} ${(y - h).toFixed(1)}H${(x + s).toFixed(1)}L${(x + r).toFixed(1)} ${y.toFixed(1)}L${(x + s).toFixed(1)} ${(y + h).toFixed(1)}H${(x - s).toFixed(1)}Z` }
  const tells = (node, f) => { node.onpointermove = e => showTip(e.clientX, e.clientY, ...f()); node.onpointerleave = hideTip; return node }
  let chosen = null
  const river = (log, now) => {
    const box = $('#c-river'), W = box.clientWidth, seen = now - log.from, hours = Math.min(seen / 3600, W > 900 ? 24 : W > 600 ? 5 : 3), from = now - hours * 3600, x = t => (t - from) / (now - from) * (W - 12)
    const list = log.mine.filter(p => (p.passed || p.dropped || now) > from), end = p => p.passed || p.dropped || now, lanes = []
    for (const p of [...list].sort((a, b) => a.start - b.start)) { let k = lanes.findIndex(t => x(t) + 12 < x(p.start)); if (k < 0) k = lanes.push(0) - 1; lanes[k] = end(p); p.lane = k }
    const laneH = lanes.length > 6 ? 24 : lanes.length > 3 ? 32 : 42, top = 8, mid = top + Math.max(1, lanes.length) * laneH + 12, r = 9, dx = r * 1.5, hh = r * Math.sqrt(3), cols = new Map()
    for (const p of log.all) if (p.join && p.join.ts > from) { const c = Math.floor(x(p.join.ts) / dx); cols.has(c) ? cols.get(c).push(p) : cols.set(c, [p]) }
    const high = Math.max(3, ...[...cols.values()].map(c => c.length + .5)), base = mid + high * hh + 10, H = base + 26, pic = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'group', 'aria-label': tr('Your tasks over time, and where each one joined the model. Use the left and right arrow keys to go through them.') }); let off = '', on = ''
    const every = hours > 4 ? 3600 : 1800, zone = new Date().getTimezoneOffset() * 60
    for (let t = Math.ceil((from - zone) / every) * every + zone; x(t) < W - 56; t += every) pic.append(svg('line', { class: 'grid', x1: x(t), x2: x(t), y1: 0, y2: base }), svg('text', { x: x(t), y: H - 5, 'text-anchor': x(t) < 20 ? 'start' : 'middle' }, at(t)))
    pic.append(svg('text', { x: W, y: H - 5, 'text-anchor': 'end' }, tr('Now')))
    for (const [c, stack] of cols) stack.sort((a, b) => !!b.me - !!a.me).forEach((p, k) => { const X = (c + .5) * dx, Y = base - 2 - (k + .5 + (c % 2) / 2) * hh; if (p.me) on += hex(X, Y, r - .6); else off += hex(X, Y, r - .9) })
    pic.append(svg('path', { class: 'off', d: off }))
    const marks = list.map((p, i) => {
      const a = Math.max(0, x(p.start)), b = x(p.me.ts), e = x(end(p)), y = top + p.lane * laneH, thick = laneH > 30 ? 11 : 8, thin = laneH > 30 ? 5 : 4, two = y + thick + 2, g = svg('g', { class: 'task', role: 'button', tabindex: -1, 'aria-pressed': 'false', 'aria-label': glue(tr('Result at {t}, {v} tokens a second.', { t: at(p.me.ts), v: speed(p.me.speed) }), p.join ? tr('It joined the model as step {n}.', { n: num(p.join.step) }) : p.dropped ? tr('It wasn’t used.') : tr('Waiting for the other computer.')) })
      g.style.setProperty('--d', Math.round(i / list.length * 500) + 'ms')
      g.append(svg('rect', { class: 'back', x: a - 3, y: y - 5, width: Math.max(6, e - a) + 15, height: thick + thin + 12 }))
      g.append(svg('rect', { class: 'you', x: a, y, width: Math.max(2, b - a), height: thick })); if (p.other) g.append(svg('rect', { class: 'other', x: a, y: two, width: Math.max(2, x(p.other.ts) - a), height: thin })); else if (!p.dropped) g.append(svg('rect', { class: 'wait', x: a + 1, y: two + 1, width: Math.max(4, e - a - 2), height: thin - 2 }))
      tells(g, () => [tr('{v} tokens a second', { v: speed(p.me.speed) }), tr('{a} to {b}', { a: at(p.start), b: at(p.me.ts) }), p.join ? tr('Joined the model as step {n}', { n: num(p.join.step) }) : p.dropped ? (p.subs.length < 2 ? tr('Wasn’t used: the other computer didn’t finish') : tr('Wasn’t used: the two results disagreed')) : tr('Waiting for the other computer')])
      g.onclick = () => pick(p, true); g.onkeydown = k => { const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: list.length - 1 }[k.key]; if (to !== undefined && list[to]) { k.preventDefault(); pick(list[to], true); marks[to].focus() } else if (k.key === 'Enter' || k.key === ' ') { k.preventDefault(); pick(p, true) } }
      return g
    })
    pic.append(...marks, svg('path', { class: 'g', d: on, 'pointer-events': 'none' }), svg('line', { class: 'base', x1: 0, x2: W, y1: base, y2: base })); box.replaceChildren(pic); box.classList.toggle('first', !box.dataset.done); box.dataset.done = 1
    const pick = (p, own) => { if (own) chosen = p.id; marks.forEach((m, i) => { const on = list[i] === p; m.setAttribute('aria-pressed', on); m.setAttribute('tabindex', on ? 0 : -1) }); way(p, p === list.at(-1), now) }
    const joined = list.filter(p => p.passed).length; let busy = 0, until = from; for (const p of [...list].sort((a, b) => a.start - b.start)) { busy += Math.max(0, p.me.ts - Math.max(until, p.start)); until = Math.max(until, p.me.ts) }
    const shown = Math.max(1, Math.round(hours))
    $('#c-river-say').textContent = list.length ? glue(many(shown, 'The last hour.', 'The last {n} hours.'), many(joined, '{n} result of yours joined the model, out of {all} from everybody.', '{n} results of yours joined the model, out of {all} from everybody.', { all: num(log.all.filter(p => p.passed > from).length) }), tr('You were training {p} of that time.', { p: pct(Math.min(1, busy / Math.max(1, (list.at(-1)?.me.ts || now) - from))) }), tr('Choose a result to follow it.')) : many(shown, 'None of your results arrived in the last hour.', 'None of your results arrived in the last {n} hours.')
    const p = list.find(q => q.id === chosen) || list.at(-1); $('#c-way').hidden = $('#c-way-title').hidden = !p; if (p) pick(p)
  }

  // ---- one result, from start to publication
  const way = (p, last, now) => {
    const gap = p.other && p.other.ts - p.me.ts, li = (colour, ts, head, text, todo) => { const e = el('li', { className: todo ? 'todo' : '' }, el('time', { textContent: ts ? at(ts) : todo ? tr('Not yet') : tr('Earlier') }), el('b', { textContent: head }), el('span', {}, ...[text].flat())); e.style.setProperty('--c', `var(--${colour})`); return e }
    const list = [li('blue', p.start, tr('Started'), tr('{x} tokens to learn from, piece {n} of the text', { x: short(p.tokens), n: num(p.chunk) })), li('blue', p.me.ts, tr('Your computer finished'), tr('After {t}, at {v} tokens a second', { t: span(p.me.ts - p.start), v: speed(p.me.speed) }))]
    if (p.other) list.splice(gap < 0 ? 1 : 2, 0, li('yellow', p.other.ts, tr('The other computer finished'), Math.abs(gap) < 30 ? tr('At the same time as yours') : gap > 0 ? tr('{t} after yours', { t: span(gap) }) : tr('{t} before yours', { t: span(-gap) })))
    if (p.dropped) list.push(li('soft', p.dropped, tr('Not used'), p.subs.length < 2 ? tr('The other computer didn’t finish, so there was nothing to compare yours with. It isn’t your fault.') : tr('The two results were too different, so neither was used.')))
    else if (!p.passed) list.push(li('soft', 0, p.other ? tr('Being compared') : tr('Waiting for the other computer'), tr('Your part is done.'), true))
    else { list.push(p.join ? li('both', p.join.ts, tr('Joined the model'), tr('The two results agreed. Yours is in step {n}.', { n: num(p.join.step) })) : li('soft', 0, tr('Joining the model'), tr('The two results agreed.'), true)); if (p.join) { const [a, b, c] = tr('Anyone can <a>download the model</a> with your work in it.').split(/<\/?a>/); list.push(p.up || p.public ? li('both', p.up?.ts, tr('Published'), [a, el('a', { href: 'https://huggingface.co/Vxtzq/Crowd-v1.6', textContent: b }), c]) : li('soft', 0, tr('Publication'), tr('It goes out with the next version of the model.'), true)) } }
    $('#c-way').replaceChildren(...list); $('#c-way-title').textContent = last ? tr('Your latest result') : tr('Your result from {t}', { t: at(p.me.ts) })
  }

  // ---- how fast the results were: one bar per group of speeds, the groups with yours in green
  const swarm = (log, now) => {
    const box = $('#c-swarm'), W = box.clientWidth, all = log.all.flatMap(p => p.subs.map(s => ({ ...s, me: s === p.me }))), mine = all.filter(s => s.me), say = $('#c-swarm-say'); if (all.length < 10) { say.textContent = tr('There aren’t enough results yet to compare.'); return box.replaceChildren() }
    const sp = all.map(s => s.speed).filter(v => v > 0); if (!sp.length) return box.replaceChildren()
    const lo = Math.log10(Math.min(...sp) * .85), hi = Math.log10(Math.max(...sp) * 1.15), N = W < 520 ? 8 : 14, H = 220, T = 22, Bt = 30, bins = Array.from({ length: N }, () => ({ n: 0, me: 0 }))
    const binOf = v => Math.min(N - 1, Math.max(0, Math.floor((Math.log10(v) - lo) / (hi - lo) * N)))
    for (const s of all) if (s.speed > 0) { const b = bins[binOf(s.speed)]; b.n++; if (s.me) b.me++ }
    const high = Math.max(1, ...bins.map(b => b.n)), Y = v => T + (1 - v / high) * (H - T - Bt), bw = W / N, pic = svg('svg', { viewBox: `0 0 ${W} ${H}`, height: H, role: 'img' })
    for (let v = 0; v <= high; v += Math.max(1, Math.ceil(high / 4))) pic.append(svg('line', { class: 'grid', x1: 0, x2: W, y1: Y(v), y2: Y(v) }), svg('text', { x: 0, y: Y(v) - 4 }, String(v)))
    bins.forEach((b, i) => { if (b.n) pic.append(svg('rect', { class: b.me ? 'g' : 'off', x: i * bw + 1, y: Y(b.n), width: Math.max(1, bw - 2), height: Math.max(1, Y(0) - Y(b.n)), rx: 3 })) })
    const X = v => (Math.log10(v) - lo) / (hi - lo) * W
    for (const v of [30, 100, 300, 1000, 3000, 10000, 30000]) if (v > 10 ** lo && v < 10 ** hi) pic.append(svg('text', { x: X(v), y: H - 8, 'text-anchor': 'middle' }, num(v)))
    const fastest = mine.length ? Math.max(...mine.map(s => s.speed)) : 0, slower = fastest ? all.filter(s => !s.me && s.speed < fastest).length / Math.max(1, all.length - mine.length) : 0
    say.textContent = glue(tr('Tokens a second in each result of the last {t}, from start to delivery. One bar is a group of results; the green ones include yours.', { t: span(now - log.from) }), fastest && tr('Your fastest is ahead of {p} of the other results.', { p: pct(slower) }))
    pic.setAttribute('aria-label', say.textContent)
    pic.onpointermove = e => { const b = pic.getBoundingClientRect(), i = Math.min(N - 1, Math.max(0, Math.floor((e.clientX - b.left) / b.width * N))), r = bins[i]; if (!r.n) return hideTip(); showTip(e.clientX, e.clientY, tr('{a} to {b} tokens a second', { a: num(Math.round(10 ** (lo + (hi - lo) * i / N))), b: num(Math.round(10 ** (lo + (hi - lo) * (i + 1) / N))) }), r.me ? many(r.n, '{n} result, {m} of them yours', '{n} results, {m} of them yours', { m: num(r.me) }) : many(r.n, '{n} result', '{n} results')) }
    pic.onpointerleave = hideTip; box.replaceChildren(pic)
  }

  // ---- the places just above and below, and who is getting closer
  const race = (me, board, week) => {
    const sec = $('#c-race-sec'), list = [...board].sort((a, b) => b.totalTokens - a.totalTokens), you = list.find(u => u.uuid === me.uuid), i = you ? list.filter(u => u.totalTokens > you.totalTokens).length : 0; sec.hidden = !you?.totalTokens; if (sec.hidden) return
    const pace = u => (week.find(w => w.uuid === u.uuid)?.tokens || 0) / 7 / 86400, up = list[i - 1], down = list.find(u => u.totalTokens && u.totalTokens < you.totalTokens), when = (gap, v) => v > 0 && gap / v < 60 * 86400 ? span(gap / v) : null, say = []
    if (up) { const t = when(up.totalTokens - you.totalTokens, pace(you) - pace(up)); say.push(tr('{x} tokens to place {n}.', { x: short(up.totalTokens - you.totalTokens), n: num(i) }), t ? tr('At this week’s pace you get there in about {t}.', { t }) : tr('At this week’s pace it isn’t getting closer.')) } else say.push(tr('You are in first place.'), down && tr('The next one is {x} tokens behind.', { x: short(you.totalTokens - down.totalTokens) }))
    if (down) { const t = when(you.totalTokens - down.totalTokens, pace(down) - pace(you)); if (t) say.push(tr('The one behind you would pass you in about {t}.', { t })) }
    $('#c-race-say').textContent = glue(say)
    const box = $('#c-race'), W = box.clientWidth, ends = [down, you, up].filter(Boolean), lo = ends[0].totalTokens, hi = ends.at(-1).totalTokens, x = v => 14 + (hi > lo ? (v - lo) / (hi - lo) : .5) * (W - 28), pic = svg('svg', { viewBox: `0 0 ${W} 74`, height: 74, role: 'img', 'aria-label': glue(say) }), X = x(you.totalTokens)
    pic.append(svg('line', { class: 'base', x1: 0, x2: W, y1: 36, y2: 36 }))
    if (down) pic.append(svg('path', { class: 'mark', d: hex(x(lo), 36, 11) }), svg('text', { x: 0, y: 70 }, num(list.indexOf(down) + 1))); if (up) pic.append(svg('path', { class: 'mark', d: hex(x(hi), 36, 11) }), svg('text', { x: W, y: 70, 'text-anchor': 'end' }, num(i)))
    pic.append(svg('path', { class: 'you-mark', d: hex(X, 36, 15) }), svg('text', { class: 'you', x: Math.min(W - 34, Math.max(34, X)), y: 13, 'text-anchor': 'middle' }, tr('You, {n}', { n: num(i + 1) }))); box.replaceChildren(pic)
  }

  // ---- five weeks, day by day
  const days = me => {
    const s = me.stats || {}, box = $('#c-days'), W = Math.max(280, box.clientWidth), size = W > 620 ? 35 : 14, list = Array.from({ length: size }, (_, i) => { const day = new Date(Date.now() - (size - 1 - i) * 864e5).toISOString().slice(0, 10), r = s.daily?.[day] || {}; return { day, tokens: r.tokens || 0, tasks: r.submissions || 0 } })
    const H = 190, top = 26, foot = 26, step = W / size, w = Math.min(44, step - Math.max(3, step * .25)), high = Math.max(...list.map(d => d.tokens)), pic = svg('svg', { role: 'img', viewBox: `0 0 ${W} ${H}`, height: H, 'aria-label': tr('Tokens on each of the last {n} days. The table below has the numbers.', { n: num(size) }) }), name = d => new Date(d.day + 'T12:00Z').toLocaleString(EN ? 'en-GB' : LANG, { day: 'numeric', month: 'short', timeZone: 'UTC' }), mid = size >> 1
    list.forEach((d, i) => {
      const x = i * step + (step - w) / 2, h = high ? Math.max(d.tokens ? 2 : 0, d.tokens / high * (H - top - foot)) : 0, hit = svg('rect', { class: 'hit', x: i * step, y: 0, width: step, height: H - foot }); tells(hit, () => [name(d), d.tokens ? tr('{x} tokens', { x: short(d.tokens) }) : tr('No finished tasks'), ...(d.tokens ? [many(d.tasks, '{n} task', '{n} tasks')] : [])]); hit.onpointerdown = hit.onpointermove
      pic.append(hit, svg('rect', { class: 'g', x, y: H - foot - h, width: w, height: h, 'pointer-events': 'none' }))
      if (high && d.tokens === high && !$('.top', pic)) pic.append(svg('text', { class: 'top', x: Math.min(W - 70, Math.max(70, x + w / 2)), y: H - foot - h - 8, 'text-anchor': 'middle' }, tr('Best day, {x}', { x: short(d.tokens) })))
      if (i === 0 || i === size - 1 || (i === mid && W > 420)) pic.append(svg('text', { x: i === 0 ? 0 : i === mid ? x + w / 2 : W, y: H - 6, 'text-anchor': i === 0 ? 'start' : i === mid ? 'middle' : 'end' }, i === size - 1 ? tr('Today') : name(d)))
    })
    pic.append(svg('line', { x1: 0, x2: W, y1: H - foot, y2: H - foot })); box.replaceChildren(pic)
    $('#c-rows').replaceChildren(...[...list].reverse().map(d => el('tr', {}, el('td', { textContent: name(d) }), el('td', { textContent: num(d.tokens) }), el('td', { textContent: num(d.tasks) }))))
    $('#c-sum').textContent = s.totalTokens ? many(s.contributions || 0, '{x} tokens in {n} task since you started. Days are counted in UTC.', '{x} tokens in {n} tasks since you started. Days are counted in UTC.', { x: short(s.totalTokens) }) : tr('Numbers appear after your first task is accepted.')
  }

  // ---- the sentence at the top, and four numbers
  const top = (me, live, now) => {
    const s = me.stats || {}, say = $('#c-now'), key = 'seen:' + me.uuid, mine = live?.log.mine || [], last = mine.at(-1), age = last && now - last.me.ts, gaps = mine.slice(1).map((p, i) => p.me.ts - mine[i].me.ts), usual = gaps.length > 3 ? median(gaps) : 0, late = last && age > Math.max(3600, usual * 4)
    say.className = 'c-now' + (late ? ' late' : '')
    say.textContent = !s.contributions && !last ? tr('Welcome. Install the program, log in with this account and press Start. Your first result will show up here.') : !live ? tr('Your totals are below. The live part can’t be loaded right now.') : !last ? tr('Nothing has arrived from you in the last {t}. If a computer should be working, check that the program is open.', { t: span(now - live.log.from) }) : late ? glue(tr('Nothing has arrived for {t}.', { t: span(age) }), usual && tr('You usually send a result {every}.', { every: every(usual) }), tr('Check that the program is still open.')) : glue((!usual || age < usual * 2 + 300) && tr('Everything is working.'), usual ? tr('Your last result arrived {t} ago, and you usually send one {every}.', { t: span(age), every: every(usual) }) : tr('Your last result arrived {t} ago.', { t: span(age) }))
    let was = me.was || null; if (!me.example) try { was = JSON.parse(store.get(key)) } catch {}
    const board = live?.board || [], you = board.find(u => u.uuid === me.uuid), place = you ? board.filter(u => u.totalTokens > you.totalTokens).length + 1 : (s.totalTokens && me.globalRank ? me.globalRank : 0)
    const since = $('#c-since'), done = was ? (s.contributions || 0) - was.tasks : 0, moved = was?.place && place ? was.place - place : 0; if (!top.shown) { top.shown = true; since.hidden = !(was && now - was.t > 1800 && (done || moved)); if (!since.hidden) since.textContent = tr('Since your last visit, {t} ago: {list}.', { t: span(now - was.t), list: [done && many(done, '{n} task accepted', '{n} tasks accepted'), done && tr('{x} tokens', { x: short(s.totalTokens - was.tokens) }), moved > 0 && many(moved, 'up {n} place', 'up {n} places'), moved < 0 && many(-moved, 'down {n} place', 'down {n} places')].filter(Boolean).reduce((a, b) => tr('{a}, {b}', { a, b })) }) }
    if (!me.example && (!was || now - was.t > 1800)) store.set(key, JSON.stringify({ t: Math.round(now), tokens: s.totalTokens || 0, tasks: s.contributions || 0, place }))
    const day = k => s.daily?.[new Date(now * 1000 - k * 864e5).toISOString().slice(0, 10)]?.tokens || 0, before = [1, 2, 3, 4, 5, 6, 7].map(day), usualDay = before.reduce((a, b) => a + b, 0) / 7, v = last ? together(mine).rate : 0, ended = mine.filter(p => p.passed || p.dropped), used = ended.filter(p => p.passed).length, alone = ended.filter(p => p.dropped && p.subs.length < 2).length
    const cells = [[tr('Tokens a second'), v ? speed(v) : tr('None yet'), v ? (late ? tr('All your computers together, when they were last working') : tr('All your computers together, {last}', { last: lately(together(mine).time) })) : tr('Measured from your results')], [tr('Tokens today'), short(day(0)), usualDay ? tr('On a usual day, {x}', { x: short(usualDay) }) : tr('Days are counted in UTC')], [tr('Place'), place ? num(place) : tr('None yet'), you && board.length ? tr('Out of {n} people, by tokens since the beginning', { n: num(board.length) }) : tr('By tokens since the beginning')], [tr('Results used'), ended.length ? tr('{a} of {b}', { a: num(used), b: num(ended.length) }) : tr('None yet'), ended.length > used ? (alone === ended.length - used ? (!used ? tr('Your partner didn’t finish') : alone === 1 ? tr('In the other one, your partner didn’t finish') : tr('In the others, your partner didn’t finish')) : tr('The others disagreed or had no partner')) : ended.length ? tr('All of them, in the last hours') : tr('In the last hours')]]
    $('#c-nums').replaceChildren(...cells.map(([k, v, t]) => el('div', {}, el('dt', { textContent: k }), el('dd', { textContent: v }, el('small', { textContent: t })))))
    const trust = num(me.trustScore ?? 0, 2); $('#c-trust').textContent = s.byzantine_flags ? many(s.byzantine_flags, 'Trust: {x} out of 1, {n} flag', 'Trust: {x} out of 1, {n} flags', { x: trust }) : tr('Trust: {x} out of 1', { x: trust }); document.title = `${late ? tr('Nothing for {t}', { t: span(age) }) : v ? tr('{v} tokens a second', { v: speed(v) }) : me.username} · CrowdGPT`
  }

  // ---- open the console and keep it fresh
  const names = who => [who.username, ...(who.formerUsernames || [])]   // the log keeps the name each result was sent with
  let timer = 0, me = null, live = null, events = []
  const stop = () => { clearInterval(timer); timer = 0; me = live = null; events = []; chosen = null; top.shown = false; hideTip() }
  const paint = () => { const now = me.now || Date.now() / 1000; top(me, live, now); for (const e of $$('[data-live]', inside)) e.hidden = !live; values(); if ($('#c-over').hidden) return; if (live) { for (const p of live.log.mine) if (p.join && live.published >= p.join.step) p.public = true; river(live.log, now); swarm(live.log, now); race(me, live.board, live.week) } days(me) }
  const load = async () => {   // the log every minute, only what is new; the tables every ten minutes
    const who = me, last = events.at(-1)?.ts || 0, old = live && Date.now() - live.tables < 6e5 && live, [log, board, week, stats] = await Promise.all(['/api/public_log?limit=2000' + (last ? '&since=' + (last - 5) : ''), ...(old ? [] : ['/api/leaderboard', '/api/leaderboard/daily?days=7&limit=1000', '/api/stats'])].map(p => ask(p))); if (me !== who) return
    const had = new Set(events.map(e => JSON.stringify(e))); events = [...events, ...log.events.filter(e => !had.has(JSON.stringify(e)))].sort((a, b) => a.ts - b.ts).slice(-2500)
    live = { ...(old || { tables: Date.now(), board, week: week.leaderboard, weekAll: week.totalTokens, published: stats.huggingface?.revisionStep || 0 }), log: follow(events, names(me)) }
  }
  const open = async (who, made) => {
    stop(); me = who; title.textContent = me.username; con.hidden = true; inside.hidden = false; $('#c-example').hidden = !made; leave.hidden = false; tab(location.hash === '#settings'); values(); leave.textContent = made ? tr('Close the example') : tr('Log out'); delete $('#c-river').dataset.done; scrollTo(0, 0)
    if (made) { live = { ...made, log: follow(made.events, names(me)) }; return paint() }
    $('#c-now').textContent = tr('One moment…'); days(me); await load().catch(() => {}); if (me === who) paint()
    const fresh = async () => { if (document.hidden || !me) return; try { const token = kept.get(), was = me, n = await ask('/auth/me', null, token); if (me !== was) return; me = n; await load(); if (me === n) paint() } catch (e) { if (e.status === 401) { kept.set(null); show('c-login', tr('Please log in again.')) } } }
    timer = setInterval(fresh, 60000)
  }
  let width = innerWidth; addEventListener('resize', () => { if (innerWidth !== width && me) { width = innerWidth; paint() } })
  const enter = async () => { try { await open(await ask('/auth/me', null, kept.get())) } catch (e) { if (e.status === 401) kept.set(null); show('c-login', e.status === 401 ? tr('Please log in again.') : LATER) } }

  // ---- forms
  for (const b of $$('[data-to]', con)) b.onclick = () => { show(b.dataset.to); $$(`#${b.dataset.to} input`).find(i => i.offsetParent)?.focus() }
  const send = (id, path, read) => { const form = $('#' + id), say = $('.c-say', form), set = $('fieldset', form); form.onsubmit = async e => {
    e.preventDefault(); if (!real) return; const body = read(); set.disabled = true; say.textContent = tr('One moment…')
    try { const r = await ask(path, body); kept.set(r.token); form.reset(); say.textContent = ''; await enter() } catch (x) { say.textContent = why(x, id === 'c-new') } finally { set.disabled = false }
  } }
  send('c-login', '/auth/login', () => ({ username: $('#c-name').value.trim(), password: $('#c-pass').value }))
  send('c-new', '/auth/register', () => ({ username: $('#c-name2').value.trim(), email: $('#c-mail').value.trim(), password: $('#c-pass2').value }))
  // the server answers the same whether the email has an account or not, and so does this page
  const lost = $('#c-lost'), mailOn = on => { $('#c-lost-on').hidden = !on; $('#c-lost-off').hidden = on }
  lost.onsubmit = async e => {
    e.preventDefault(); if (!real) return; const set = $('fieldset', lost), say = $('.c-say', lost), email = $('#c-mail2').value.trim(); set.disabled = true; say.textContent = tr('One moment…')
    try { await ask('/auth/forgot-password', { email }); lost.reset(); say.textContent = tr('If that email has an account, the link is on its way. Check your spam folder too.') }
    catch (x) { say.textContent = x.status === 429 ? tr('Too many tries. Try again in an hour.') : x.status === 400 ? tr('Check the email address.') : LATER; if (x.status === 503 && /unavailable/.test(x.message)) { say.textContent = ''; mailOn(false) } } finally { set.disabled = false }
  }

  // ---- settings
  const tabs = [$('#c-tab-over'), $('#c-tab-set')], tab = set => { tabs.forEach((t, i) => { const on = !!set === !!i; t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1; $('#' + t.getAttribute('aria-controls')).hidden = !on }); if (set) close(); else if (me) paint() }
  const mark = set => { if (!me?.example) history.replaceState(null, '', set ? '#settings' : location.pathname) }
  tabs.forEach((t, i) => { t.onclick = () => { tab(i); mark(i) }; t.onkeydown = e => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { tab(1 - i); mark(1 - i); tabs[1 - i].focus() } } })
  const rows = $$('.c-rows section'), cover = mail => { const [a, b] = String(mail || '').split('@'); return b ? a.slice(0, 2) + '\u2026@' + b : tr('None') }
  const close = () => { for (const r of rows) { $('form', r).reset(); $('form', r).hidden = true; $('.talk', r).hidden = false; $('.c-done', r)?.remove() } }
  const values = () => { if (!me) return; const ready = !!me.example || Array.isArray(me.formerUsernames); $('#c-set-off').hidden = ready; $('#c-v-username').textContent = me.username; $('#c-v-email').textContent = cover(me.email); for (const r of rows) $('.talk', r).disabled = !ready }
  const SET = { 'Wrong password': tr('That isn’t your password.'), 'Too many name changes; try again later': tr('You changed your name several times this month. Try again in a few weeks.'), 'Too many attempts; try again later': tr('Too many tries. Wait ten minutes and try again.'), 'Password must be 6-128 characters': tr('The password needs 6 to 128 characters.'), 'Invalid password': tr('Choose another password.') }
  const DONE = { username: () => tr('Your new name is saved. The People page shows it in a few minutes.'), email: () => tr('Your new email is saved.'), newPassword: b => b.logoutOthers ? tr('Your new password is saved, and your other computers were logged out.') : tr('Your new password is saved. Your other computers keep training.'), others: (b, d) => d.ended ? many(d.ended, 'Done. {n} session was ended.', 'Done. {n} sessions were ended.') : tr('You weren’t logged in anywhere else.') }
  for (const r of rows) {
    const kind = r.dataset.set, form = $('form', r), start = $('.talk', r), say = el('p', { className: 'c-say', role: 'status' }), go = el('button', { className: 'press', textContent: kind === 'others' ? tr('Log out the others') : tr('Save') }), no = el('button', { type: 'button', className: 'plain-button', textContent: tr('Cancel') })
    form.append(el('div', { className: 'c-go' }, go, no), say)
    start.onclick = () => { close(); say.textContent = ''; form.hidden = false; start.hidden = true; ($('input', form) || go).focus() }
    no.onclick = () => { close(); start.focus() }
    form.onsubmit = async e => {
      e.preventDefault(); if (!me) return; if (me.example) { say.textContent = tr('This is an example, so nothing was changed.'); return }
      const body = kind === 'others' ? { others: true } : Object.fromEntries($$('input', form).map(i => [i.name, i.type === 'checkbox' ? i.checked : i.type === 'password' ? i.value : i.value.trim()])), who = me; go.disabled = true; say.textContent = tr('One moment…')
      try { const d = await ask(kind === 'others' ? '/auth/logout' : '/auth/me', body, kept.get(), kind === 'others' ? 'POST' : 'PATCH'); if (me !== who && me?.uuid !== who.uuid) return; if (kind !== 'others') { me = { ...me, ...d }; title.textContent = me.username; if (live) live.log = follow(events, names(me)); values() } close(); r.append(el('p', { className: 'c-done', role: 'status', textContent: DONE[kind](body, d) })); start.focus() }
      catch (x) { if (x.status === 401) { kept.set(null); show('c-login', tr('Please log in again.')) } else say.textContent = SET[x.message] || WORDS[x.message] || LATER } finally { go.disabled = false }
    }
  }
  leave.onclick = () => { const was = kept.get(); if (was && Array.isArray(me?.formerUsernames)) ask('/auth/logout', {}, was).catch(() => {}); close(); mark(0); kept.set(null); show('c-login', was ? tr('You are logged out.') : ''); for (const i of ['now', 'since', 'nums', 'river', 'river-say', 'way', 'way-title', 'swarm', 'swarm-say', 'race', 'race-say', 'sum', 'days', 'rows', 'trust', 'v-username', 'v-email']) $('#c-' + i).replaceChildren(); scrollTo(0, 0) }
  // the server may not be able to send emails, and then nobody should be told to wait for one
  if (real) fetch(API + '/auth/reset-password', { credentials: 'omit', signal: AbortSignal.timeout(8000) }).then(r => r.ok ? r.text() : '').then(t => { if (t) mailOn(t.includes('data-enabled="true"')) }).catch(() => {})
  if (real) { for (const f of $$('fieldset', con)) f.disabled = false; if (kept.get()) enter() } else $('#c-draft').hidden = false
  $('#c-try').onclick = () => example(open)
  if (location.hash === '#example') example(open)

  // ---- a made-up evening for people who are only looking
  function example(open) {
    let seed = 11; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, now = Math.floor(Date.now() / 1000), from = now - 7.2 * 3600, ev = [], you = 'your-name'; let step = 4020, upAt = from + 900
    const farm = [{ user: you, v: 2450, free: from + 200 }, { user: you, v: 1040, free: now - 4.1 * 3600 }, ...Array.from({ length: 44 }, (_, i) => ({ user: 'p' + i, v: Math.exp(5.6 + rnd() * 2.9), free: from + rnd() * 1500 }))]
    for (let n = 0; n < 900; n++) {
      farm.sort((a, b) => a.free - b.free); const a = farm[0], b = farm.slice(1, 14).filter(c => c.user !== a.user).sort((x, y) => Math.abs(Math.log(x.v / a.v)) - Math.abs(Math.log(y.v / a.v)))[0], start = Math.round(Math.max(a.free, b.free) + 15 + rnd() * 50); if (start > now) break
      const slow = Math.min(a.v, b.v), steps = Math.round(Math.max(60, Math.min(698, slow * (700 + rnd() * 900) / PER_STEP))), pool = 'x' + n, t = [a, b].map(c => Math.round(start + steps * PER_STEP / (c.v * (.9 + rnd() * .12)))), lost = rnd() < .05 && b.user !== you
      ev.push({ ts: start, type: 'pool_start', pool, chunk: 200 + n, steps }); [a, b].forEach((c, i) => { c.free = t[i] + 20 + rnd() * 120; if (t[i] <= now && !(lost && i)) ev.push({ ts: t[i], type: 'submission', user: c.user, pool }) })
      const end = Math.max(...t) + 2; if (lost) { if (t[0] + 2400 < now) ev.push({ ts: t[0] + 2400, type: 'pool_discarded', pool }) } else if (end < now) ev.push({ ts: end, type: 'pool_passed', pool })
    }
    for (const p of ev.filter(e => e.type === 'pool_passed').sort((a, b) => a.ts - b.ts)) { ev.push({ ts: p.ts + 6, type: 'aggregation', step: ++step }); if (p.ts > upAt + 1500) { upAt = p.ts; ev.push({ ts: p.ts + 120, type: 'hf_upload', step }) } }
    const daily = {}; let total = 0, tasks = 0; for (let i = 34; i >= 0; i--) { const n = i > 30 ? 0 : i % 7 === 5 ? 0 : Math.round((i === 0 ? .45 : 1) * (9 + rnd() * 16 + (30 - i) * .5)); if (n) { daily[new Date((now - i * 86400) * 1000).toISOString().slice(0, 10)] = { tokens: n * 2.86e6, submissions: n }; total += n * 2.86e6; tasks += n } }
    const board = [{ uuid: 'u', totalTokens: total * 1.031 }, { uuid: 'me', totalTokens: total }, { uuid: 'd', totalTokens: total * .955 }, ...Array.from({ length: 56 }, (_, i) => ({ uuid: 't' + i, totalTokens: total * (1.1 + i) }))]
    open({ uuid: 'me', username: you, email: 'your-name@example.org', example: true, now, stats: { contributions: tasks, totalTokens: total, daily }, trustScore: 1, globalRank: 58, was: { t: now - 32400, tokens: total - 21 * 2.86e6, tasks: tasks - 21, place: 60 } }, { events: ev, board, week: [{ uuid: 'me', tokens: total * .3 }, { uuid: 'u', tokens: total * .22 }, { uuid: 'd', tokens: total * .1 }], weekAll: total * .3 * 41, published: 0 })
  }
})
