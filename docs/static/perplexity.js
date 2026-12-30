// Pure helpers for the status page's log-scale held-out perplexity chart.
// Keeps scaling, series selection, and formatting testable under Node.js.
globalThis.CrowdPerplexity = (() => {
  const MAX_LOSS = 25

  function safeNumber (value) {
    if (typeof value === 'number') return Number.isFinite(value) ? value : null
    if (typeof value === 'string') {
      if (!value.trim()) return null
      const n = Number(value)
      return Number.isFinite(n) ? n : null
    }
    return null
  }

  function safeLoss (value) {
    const n = safeNumber(value)
    if (n === null || n < 0 || n > MAX_LOSS) return null
    return n
  }

  function safeTs (value) {
    const n = safeNumber(value)
    return n !== null && n > 0 ? n : null
  }

  function toPerplexity (loss) {
    const l = safeLoss(loss)
    return l === null ? null : Math.exp(l)
  }

  function cleanFloat (n) {
    return Number(n.toPrecision(10))
  }

  function byTimeRound (a, b) {
    const dt = Number(a.ts) - Number(b.ts)
    if (dt !== 0) return dt
    const ra = Number.isSafeInteger(a.round) ? a.round : 0
    const rb = Number.isSafeInteger(b.round) ? b.round : 0
    if (ra !== rb) return ra - rb
    const sa = Number.isSafeInteger(a.step) ? a.step : 0
    const sb = Number.isSafeInteger(b.step) ? b.step : 0
    return sa - sb
  }

  function buildSeries (rounds, lossHistory) {
    const rs = (Array.isArray(rounds) ? rounds : [])
      .filter(q => q && safeTs(q.ts) !== null)
      .slice()
      .sort(byTimeRound)
    const hist = (Array.isArray(lossHistory) ? lossHistory : [])
      .map(safeLoss)
      .filter(v => v !== null)

    const heldout = []
    const rawTraining = []

    for (let i = 0; i < rs.length; i++) {
      const q = rs[i]
      const ts = Number(q.ts)
      const hl = safeLoss(q.heldoutLoss)
      const tl = safeLoss(q.loss)
      const lm = safeLoss(q.lossMax)
      if (hl !== null) {
        heldout.push({
          ts,
          loss: hl,
          ppl: Math.exp(hl),
          trainLoss: tl,
          trainPpl: tl !== null ? Math.exp(tl) : null,
          isHeldout: true,
          q
        })
      }
      if (tl !== null) {
        rawTraining.push({
          ts,
          loss: tl,
          lossMax: lm,
          ppl: Math.exp(tl),
          heldoutLoss: hl,
          heldoutPpl: hl !== null ? Math.exp(hl) : null,
          isHeldout: false,
          q
        })
      }
    }

    const useHist = heldout.length === 0 && hist.length > 0 && rawTraining.length < 2
    if (useHist) {
      const vals = rawTraining.length === 1 ? [...hist, rawTraining[0].loss] : hist
      const pts = vals.map((v, i) => ({
        index: i,
        ts: null,
        loss: v,
        ppl: Math.exp(v),
        heldoutLoss: null,
        heldoutPpl: null,
        trainLoss: v,
        trainPpl: Math.exp(v),
        isHeldout: false,
        q: rawTraining.length === 1 && i === vals.length - 1 ? rawTraining[0].q : null
      }))
      return {
        hasHeldout: false,
        source: 'training',
        useHist: true,
        primary: pts,
        secondary: [],
        hover: pts,
        t0: 0,
        t1: Math.max(0, pts.length - 1),
        first: pts[0] || null,
        last: pts.at(-1) || null
      }
    }

    // Match the legacy training-loss chart's opening peak (lossMax) only on a
    // multi-round full-history training series — never on single-round runs,
    // useHist tails, or held-out series.
    const training = rawTraining.map((pt, i) => {
      if (i === 0 && rawTraining.length >= 2 && pt.lossMax !== null && pt.lossMax > pt.loss) {
        return { ...pt, loss: pt.lossMax, ppl: Math.exp(pt.lossMax) }
      }
      return pt
    })

    const hasHeldout = heldout.length > 0
    const primary = hasHeldout ? heldout : training
    // When held-out evaluation has 2+ points (including mid-run enablement),
    // scope the dashed training reference to the held-out time window so early
    // Day-1 training spikes do not compress the held-out curve, and so "at the
    // start of this chart" matches the left edge. Keep full training context
    // when only a single held-out point exists so it has a trajectory behind it.
    const scopeStart = heldout.length >= 2 ? heldout[0].ts : -Infinity
    const secondary = hasHeldout
      ? rawTraining.filter(pt => pt.ts >= scopeStart).map((pt, i, arr) => {
        if (scopeStart === -Infinity && i === 0 && arr.length >= 2 && pt.lossMax !== null && pt.lossMax > pt.loss) {
          return { ...pt, loss: pt.lossMax, ppl: Math.exp(pt.lossMax) }
        }
        return pt
      })
      : []

    const hoverByKey = new Map()
    const keyOf = p => `${p.ts}:${p.q?.round ?? ''}:${p.q?.step ?? ''}`
    for (const pt of secondary) {
      hoverByKey.set(keyOf(pt), {
        ts: pt.ts,
        heldoutLoss: pt.heldoutLoss,
        heldoutPpl: pt.heldoutPpl,
        trainLoss: pt.loss,
        trainPpl: pt.ppl,
        loss: pt.loss,
        ppl: pt.ppl,
        isHeldout: false,
        q: pt.q
      })
    }
    for (const pt of primary) {
      const k = keyOf(pt)
      const prev = hoverByKey.get(k)
      hoverByKey.set(k, {
        ts: pt.ts,
        heldoutLoss: pt.isHeldout ? pt.loss : (prev?.heldoutLoss ?? null),
        heldoutPpl: pt.isHeldout ? pt.ppl : (prev?.heldoutPpl ?? null),
        trainLoss: pt.isHeldout ? (pt.trainLoss ?? prev?.trainLoss ?? null) : pt.loss,
        trainPpl: pt.isHeldout ? (pt.trainPpl ?? prev?.trainPpl ?? null) : pt.ppl,
        loss: pt.loss,
        ppl: pt.ppl,
        isHeldout: pt.isHeldout,
        q: pt.q
      })
    }
    const hover = [...hoverByKey.values()].sort((a, b) => byTimeRound(
      { ts: a.ts, round: a.q?.round, step: a.q?.step },
      { ts: b.ts, round: b.q?.round, step: b.q?.step }
    ))

    const t0 = hover.length ? hover[0].ts : 0
    const t1 = hover.length ? hover.at(-1).ts : 0

    return {
      hasHeldout,
      source: hasHeldout ? 'heldout' : 'training',
      useHist: false,
      primary,
      secondary,
      hover,
      t0,
      t1,
      first: primary[0] || null,
      last: primary.at(-1) || null
    }
  }

  function logScale (values, plotHeight = 284, minGapPx = 34) {
    const H = Math.max(1, Number(plotHeight) || 284)
    const gap = Math.max(1, Number(minGapPx) || 34)
    const vals = (Array.isArray(values) ? values : [])
      .map(Number)
      .filter(v => Number.isFinite(v) && v >= 1)
    if (!vals.length) {
      return { lo: 1, hi: 10, ticks: H < gap * 1.5 ? [1, 10] : [1, 3, 10] }
    }
    let vMin = Math.min(...vals)
    let vMax = Math.max(...vals)
    if (vMax / vMin < 1.15) {
      vMin = Math.max(1, vMin / 1.12)
      vMax = vMax * 1.12
    }
    const decades = Math.log10(vMax / vMin)
    const mults = decades <= 0.35
      ? [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8]
      : decades <= 0.95
        ? [1, 1.5, 2, 3, 5, 7]
        : decades <= 2.2
          ? [1, 2, 5]
          : decades <= 4.2
            ? [1, 3]
            : [1]

    const eMin = Math.max(0, Math.floor(Math.log10(vMin)) - 1)
    const eMax = Math.ceil(Math.log10(vMax)) + 1
    const cands = []
    for (let e = eMin; e <= eMax; e++) {
      const pow = 10 ** e
      for (const m of mults) {
        const c = cleanFloat(m * pow)
        if (c >= 1 && (!cands.length || c > cands.at(-1))) cands.push(c)
      }
    }

    let lo = 1
    for (const c of cands) {
      if (c <= vMin * (1 + 1e-9)) lo = c
      else break
    }
    let hi = cands.find(c => c >= vMax * (1 - 1e-9)) ?? cleanFloat(10 ** (eMax + 1))
    if (hi <= lo) {
      hi = cands.find(c => c > lo) ?? cleanFloat(lo * 10)
    }

    const logLo = Math.log(lo)
    const logHi = Math.log(hi)
    const yOf = v => (logHi - Math.log(Math.max(v, 1))) / (logHi - logLo) * H

    const inside = cands.filter(c => c >= lo && c <= hi)
    const ticks = [lo]
    let lastY = yOf(lo)
    for (let i = 1; i < inside.length - 1; i++) {
      const t = inside[i]
      const y = yOf(t)
      if (lastY - y >= gap && y >= gap * 0.85) {
        ticks.push(t)
        lastY = y
      }
    }
    if (ticks.at(-1) !== hi) ticks.push(hi)
    return { lo, hi, ticks }
  }

  function linearScale (values, plotHeight = 284, minGapPx = 34) {
    const H = Math.max(1, Number(plotHeight) || 284)
    const gap = Math.max(1, Number(minGapPx) || 34)
    const vals = (Array.isArray(values) ? values : [])
      .map(Number)
      .filter(Number.isFinite)
    if (!vals.length) {
      return { lo: 0, hi: 1, ticks: [0, 0.5, 1], step: 0.5 }
    }
    const vMin = Math.min(...vals)
    const vMax = Math.max(...vals)
    const span = Math.max(vMax - vMin, 0.2)
    const maxIntervals = Math.max(1, Math.floor(H / gap))
    const mults = [1, 2, 2.5, 5, 10]
    let step = 1
    let lo = 0
    let hi = 1
    let rawStep = span / maxIntervals
    for (let attempt = 0; attempt < 4; attempt++) {
      const pow = 10 ** Math.floor(Math.log10(rawStep))
      const f = rawStep / pow
      const mult = mults.find(m => f <= m + 1e-12) || 10
      step = cleanFloat(mult * pow)
      lo = cleanFloat(Math.floor((vMin + 1e-9) / step) * step)
      if (lo < 0 && vMin >= 0) lo = 0
      hi = cleanFloat(Math.ceil((vMax - 1e-9) / step) * step)
      if (hi <= lo) hi = cleanFloat(lo + step)
      const nInt = Math.round((hi - lo) / step)
      if (nInt <= maxIntervals) break
      rawStep = step * 1.01
    }
    const ticks = []
    for (let k = 0; k <= 100; k++) {
      const t = cleanFloat(lo + k * step)
      if (t > hi + step * 1e-6) break
      ticks.push(t)
    }
    return { lo, hi, ticks, step }
  }

  function formatPpl (value, fmtNum = (n, d = 0, least = 0) => Number(n).toLocaleString('en', { maximumFractionDigits: d, minimumFractionDigits: least }), axis = false) {
    const v = Number(value)
    if (!Number.isFinite(v) || v <= 0) return '–'
    if (axis) {
      if (v >= 1e12) return v.toExponential(0).replace('+', '')
      const units = [[1e9, 'B', 999950000], [1e6, 'M', 999950], [1e3, 'K', 999.5]]
      for (const [div, suffix, cut] of units) {
        if (v >= cut) {
          const x = cleanFloat(Math.round(v / div * 10) / 10)
          return fmtNum(x, Number.isInteger(x) ? 0 : 1) + suffix
        }
      }
      if (v < 9.95 && !Number.isInteger(v)) return fmtNum(v, 1, 1)
      return fmtNum(Math.round(v), 0)
    }
    if (v >= 1e9) return v.toExponential(1).replace('+', '')
    if (v < 99.95) return fmtNum(v, 1, 1)
    return fmtNum(Math.round(v), 0)
  }

  function formatLossTick (value, step, fmtNum = (n, d = 0, least = 0) => Number(n).toLocaleString('en', { maximumFractionDigits: d, minimumFractionDigits: least })) {
    const s = Number.isFinite(step) && step > 0 ? String(cleanFloat(step)) : ''
    const d = s.includes('e-') ? Number(s.split('e-')[1]) : (s.includes('.') ? s.split('.')[1].length : 0)
    return fmtNum(value, d, d)
  }

  return {
    safeLoss,
    safeTs,
    toPerplexity,
    buildSeries,
    logScale,
    linearScale,
    formatPpl,
    formatLossTick
  }
})()
