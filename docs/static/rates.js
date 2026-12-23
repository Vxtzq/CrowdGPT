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

  return { work, hourly }
})()
