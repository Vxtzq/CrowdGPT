// Counts are volunteer work, including the second member of a pair.
// The coordinator records submissions and verification at different times.
globalThis.CrowdRates = (() => {
  const valid = n => Number.isSafeInteger(n) && n > 0

  function work (start, submission, stats) {
    if (valid(submission?.workIds)) return submission.workIds
    // Older per-model logs predate per-result counts. Do not guess for
    // per-client batches or a model whose sequence length we don't know.
    const batch = start?.batchSize ?? stats?.crossCheck?.targetBatchSize
    const length = start?.seqLen ?? stats?.sequenceLength ?? ({ 'v1.6': 2048, 'v1.7': 4096 })[stats?.modelVersion]
    if (![start?.steps, batch, length].every(valid)) return null
    const n = start.steps * batch * length
    return valid(n) ? n : null
  }

  function hourly (stats, pools, events, now) {
    const snap = stats?.throughput
    const end = valid(snap?.asOf) ? snap.asOf : Math.floor(now)
    const recent = e => e.ts > end - 3600 && e.ts <= end
    const direct = count => snap?.windowSeconds === 3600 && Number.isSafeInteger(count) && count >= 0
    const rate = (count, estimate = false) => ({ value: count / 3600, estimate })
    // A clipped log or an orphan upload is not a zero-throughput hour.
    const covered = list => list.length < 2000 || list.some(e => e.ts <= end - 3600)
    function legacySubmitted () {
      if (!covered(events)) return null
      const starts = new Map(events.filter(e => e.type === 'pool_start').map(e => [e.pool, e]))
      let total = 0
      for (const e of events) {
        if (e.type !== 'submission' || !recent(e)) continue
        const n = work(starts.get(e.pool), e, stats)
        if (!valid(n)) return null
        total += n
      }
      return rate(total, true)
    }
    function legacyChecked () {
      if (!covered(pools)) return null
      const rows = pools.filter(recent)
      if (!rows.every(p => valid(p.tokens))) return null
      return rate(rows.reduce((n, p) => n + p.tokens, 0), true)
    }
    return {
      submitted: direct(snap?.submittedTokens) ? rate(snap.submittedTokens) : legacySubmitted(),
      checked: direct(snap?.checkedTokens) ? rate(snap.checkedTokens) : legacyChecked()
    }
  }

  function activity (pools, rounds, now, range = 'day') {
    const end = Number(now)
    if (range !== 'all') {
      const tasks = Array(24).fill(0), tokens = Array(24).fill(0)
      for (const p of Array.isArray(pools) ? pools : []) {
        if (!p || !Number.isFinite(Number(p.ts))) continue
        const h = Math.floor((end - Number(p.ts)) / 3600)
        if (h >= 0 && h < 24) {
          const i = 23 - h
          tasks[i]++
          const t = Number(p.tokens)
          if (Number.isFinite(t) && t > 0) tokens[i] += t
        }
      }
      return { tasks, tokens, hasTokens: tokens.some(v => v > 0), from: i => end - (24 - i) * 3600, span: 3600 }
    }
    if (!Number.isFinite(end)) return { tasks: [], tokens: [], hasTokens: false, from: () => 0, span: 86400 }
    const finiteTs = x => x && x.ts != null && x.ts !== '' && typeof x.ts !== 'boolean' && Number.isFinite(Number(x.ts))
    const hasRound = x => Number.isSafeInteger(x?.round)
    const roundTasks = r => Number.isSafeInteger(r.pools) && r.pools >= 0
      ? r.pools
      : Math.max(0, Number(r.deltas) || 0) / 2
    const posTokens = x => {
      const t = typeof x?.tokens === 'boolean' ? NaN : Number(x?.tokens)
      return Number.isFinite(t) && t > 0 ? t : 0
    }
    const byTimeRound = (a, b) => (Number(a.ts) - Number(b.ts)) || (hasRound(a) && hasRound(b) ? a.round - b.round : 0)

    const rawPools = Array.isArray(pools) ? pools : []
    const rs = (Array.isArray(rounds) ? rounds : [])
      .filter(finiteTs)
      .sort(byTimeRound)
    const ps = rawPools
      .filter(p => finiteTs(p) && Number(p.ts) <= end)
      .sort(byTimeRound)
    if (!rs.length && !ps.length) return { tasks: [], tokens: [], hasTokens: false, from: () => 0, span: 86400 }

    const roundFullyCovered = (r, rPools) => {
      if (!rPools.length) return false
      const tok = posTokens(r)
      if (tok > 0 && rPools.reduce((s, p) => s + posTokens(p), 0) < tok) return false
      if (Number.isSafeInteger(r.pools) && r.pools >= 0) return rPools.length >= r.pools
      const deltas = Math.max(0, Number(r.deltas) || 0)
      if (deltas > 0) {
        if (rPools.every(p => Number.isSafeInteger(p.n) && p.n > 0)) {
          return rPools.reduce((s, p) => s + p.n, 0) >= deltas
        }
        return rPools.length >= deltas / 2
      }
      return true
    }

    // Prefer exact per-pool completions where pools[] is complete (counts solo and paired
    // tasks equally, includes the current in-progress round, and survives mid-round
    // server restarts that reset round deltas/tokens). Because pools[] is capped at 2,000
    // entries, its oldest round may be partial; keep rounds[] through that boundary round
    // and switch cleanly to pools[] after it.
    let roundsUsed = rs, poolsUsed = []
    if (!rs.length) {
      poolsUsed = ps
    } else if (ps.length) {
      if (rs.every(hasRound) && ps.every(hasRound)) {
        let minPoolRound = ps[0].round
        for (const p of ps) if (p.round < minPoolRound) minPoolRound = p.round
        const boundaryMatches = rs.filter(r => r.round === minPoolRound)
        if (!boundaryMatches.length) {
          roundsUsed = rs.filter(r => r.round < minPoolRound)
          poolsUsed = ps
        } else if (
          boundaryMatches.length === 1 &&
          rs.every(r => r.round >= minPoolRound) &&
          rawPools.length < 2000 &&
          roundFullyCovered(boundaryMatches[0], ps.filter(p => p.round === minPoolRound))
        ) {
          roundsUsed = []
          poolsUsed = ps
        } else {
          roundsUsed = rs.filter(r => r.round <= minPoolRound)
          poolsUsed = ps.filter(p => p.round > minPoolRound)
        }
      } else {
        const firstPoolTs = Number(ps[0].ts)
        const k = rs.findIndex(r => Number(r.ts) >= firstPoolTs)
        if (k === -1) {
          roundsUsed = rs
          poolsUsed = ps
        } else if (
          k === 0 &&
          !(rs.length > 1 && Number(rs[1].ts) === Number(rs[0].ts)) &&
          rawPools.length < 2000 &&
          roundFullyCovered(rs[0], ps.filter(p => Number(p.ts) <= Number(rs[0].ts)))
        ) {
          roundsUsed = []
          poolsUsed = ps
        } else {
          const cutTs = Number(rs[k].ts)
          roundsUsed = rs.filter(r => Number(r.ts) <= cutTs)
          poolsUsed = ps.filter(p => Number(p.ts) > cutTs)
        }
      }
    }

    const roundStart = roundsUsed.length ? Number(roundsUsed[0].ts) - 3 * 3600 : Infinity
    const poolStart = poolsUsed.length ? Number(poolsUsed[0].ts) : Infinity
    const start = Math.min(roundStart, poolStart)
    const first = Math.floor(start / 86400) * 86400
    const lastEnd = (Math.ceil(end / 86400) - 1) * 86400
    const lastPool = poolsUsed.length
      ? Math.floor(Number(poolsUsed[poolsUsed.length - 1].ts) / 86400) * 86400
      : lastEnd
    const last = Math.max(lastEnd, lastPool)
    const len = Math.max(1, Math.round((last - first) / 86400) + 1), base = first / 86400
    const a = Array(len).fill(0), b = Array(len).fill(0)
    let prev = roundStart
    for (const r of roundsUsed) {
      const ts = Number(r.ts), a0 = Math.max(prev, roundStart), a1 = Math.min(ts, end)
      const dTasks = roundTasks(r), dTok = posTokens(r)
      if (a1 > a0 && (dTasks || dTok)) {
        for (let day = Math.floor(a0 / 86400); day <= Math.ceil(a1 / 86400) - 1; day++) {
          const lo = Math.max(a0, day * 86400), hi = Math.min(a1, (day + 1) * 86400), i = day - base
          if (i >= 0 && i < len) {
            const frac = (hi - lo) / (a1 - a0)
            a[i] += dTasks * frac
            b[i] += dTok * frac
          }
        }
      }
      prev = Math.max(prev, ts)
    }
    for (const p of poolsUsed) {
      const i = Math.floor(Number(p.ts) / 86400) - base
      if (i >= 0 && i < len) {
        a[i] += 1
        b[i] += posTokens(p)
      }
    }
    const tasks = a.map(v => Math.round(v)), tokens = b.map(v => Math.round(v))
    return { tasks, tokens, hasTokens: tokens.some(v => v > 0), from: i => first + i * 86400, span: 86400 }
  }

  function niceStep (target, allowHalf) {
    if (!(target > 0)) return 1
    const p = 10 ** Math.floor(Math.log10(target)), f = target / p
    const mults = allowHalf ? [1, 1.5, 2, 2.5, 5, 10] : (p >= 10 ? [1, 2, 2.5, 5, 10] : [1, 2, 5, 10])
    return (mults.find(m => f <= m + 1e-12) || 10) * p
  }

  function dualScale (taskMax, tokenMax) {
    const most = Math.max(Number(taskMax) || 0, 1)
    const taskStep = most <= 4 ? 1 : niceStep(most / 4, false)
    const taskTop = Math.ceil(most / taskStep) * taskStep
    const rows = Math.max(1, Math.round(taskTop / taskStep))
    const tokMost = Number(tokenMax) || 0
    if (!(tokMost > 0)) return { rows, taskStep, taskTop, tokenStep: 0, tokenTop: 0 }
    const tokenStep = niceStep(tokMost / rows, true)
    return { rows, taskStep, taskTop, tokenStep, tokenTop: tokenStep * rows }
  }

  function compactTokens (value, fmtNum = (n, d = 0) => Number(n).toLocaleString('en', { maximumFractionDigits: d }), axis = false) {
    const v = Number(value)
    if (!Number.isFinite(v) || v <= 0) return '0'
    const units = [[1e12, 'T'], [1e9, 'B'], [1e6, 'M'], [1e3, 'K']]
    for (let i = 0; i < units.length; i++) {
      const [div, suffix] = units[i]
      if (v >= div - 1e-9) {
        const x = v / div, d = axis ? 2 : (x >= 10 ? 1 : 2)
        const rounded = Number(x.toFixed(d))
        if (rounded >= 1000 && i > 0) return fmtNum(1, 0) + units[i - 1][1]
        return fmtNum(rounded, d) + suffix
      }
    }
    return fmtNum(axis ? Number(v.toFixed(2)) : Math.round(v), axis ? 2 : 0)
  }

  return { work, hourly, activity, dualScale, compactTokens }
})()
