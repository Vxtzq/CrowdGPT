/* CrowdGPT forward pass on the browser WebGPU backend.
   Weights stay packed bf16 in VRAM; activations are fp32. Training caches only
   each block input and recomputes one block at a time during backward. */
{
const normCache = new WeakMap()

function ropeTables(kernels, headDim, seq) {
  const half = headDim / 2
  const cos = new Float32Array(seq * half)
  const sin = new Float32Array(seq * half)
  for (let t = 0; t < seq; t++) {
    for (let i = 0; i < half; i++) {
      const angle = t / Math.pow(10000, (2 * i) / headDim)
      cos[t * half + i] = Math.cos(angle)
      sin[t * half + i] = Math.sin(angle)
    }
  }
  return [kernels.tensor(cos, [seq, half]), kernels.tensor(sin, [seq, half])]
}

async function normF32(kernels, weights, name, dim) {
  let cache = normCache.get(weights)
  if (!cache) { cache = new Map(); normCache.set(weights, cache) }
  if (!cache.has(name)) {
    const packed = weights.viewModel(name)
    cache.set(name, await kernels.unpackBf16(packed, dim))
  }
  return cache.get(name)
}

function clearNormCache(weights) {
  const cache = normCache.get(weights)
  if (!cache) return
  for (const t of cache.values()) t.destroy()
  normCache.delete(weights)
}

function engramIndices(ids, batch, seq, buckets) {
  const out = new Uint32Array(batch * seq)
  for (let b = 0; b < batch; b++) {
    for (let t = 0; t < seq; t++) {
      const i = b * seq + t
      const cur = Number(ids[i])
      const prev = t > 0 ? Number(ids[i - 1]) : 0
      out[i] = (prev * 1000003 + cur) % buckets
    }
  }
  return out
}

async function runLayer(kernels, modelStore, cfg, x, cos, sin, batch, seq, tokens, layer, opts = {}) {
  const collect = Boolean(opts.collect)
  const dim = cfg.dim
  const nh = cfg.nHeads
  const nkv = cfg.nKvHeads
  const hd = cfg.headDim
  const mlp = cfg.mlpHidden
  const scale = 1 / Math.sqrt(hd)
  const p = `blocks.${layer}.`
  const data = collect ? {} : null
  let alive = new Set()
  const keep = (t) => { if (t) alive.add(t); return t }
  const take = (t) => { alive.delete(t); return t }
  const release = (t) => { if (t && alive.delete(t)) t.destroy() }

  try {
    const ln1w = await normF32(kernels, modelStore, p + 'ln_1.weight', dim)
    const ln1b = await normF32(kernels, modelStore, p + 'ln_1.bias', dim)
    const attnIn = keep(await kernels.layernorm(x, ln1w, ln1b, tokens, dim))
    const wq = modelStore.viewModel(p + 'attn.wq.weight')
    const wk = modelStore.viewModel(p + 'attn.wk.weight')
    const wv = modelStore.viewModel(p + 'attn.wv.weight')
    const wo = modelStore.viewModel(p + 'attn.wo.weight')
    const q = keep(await kernels.matmulBf16B(attnIn, wq, tokens, nh * hd, dim, { transposeB: true }))
    const k = keep(await kernels.matmulBf16B(attnIn, wk, tokens, nkv * hd, dim, { transposeB: true }))
    const v = keep(await kernels.matmulBf16B(attnIn, wv, tokens, nkv * hd, dim, { transposeB: true }))
    if (collect) data.attnIn = take(attnIn)
    else release(attnIn)

    const qr = keep(await kernels.rope(q, cos, sin, tokens, nh, seq, hd))
    const kr = keep(await kernels.rope(k, cos, sin, tokens, nkv, seq, hd))
    release(q); release(k)
    if (collect) { data.qr = take(qr); data.kr = take(kr) }
    const scores = keep(await kernels.attentionScores(qr, kr, batch, seq, nh, nkv, hd, scale))
    if (!collect) { release(qr); release(kr) }
    const probs = keep(await kernels.softmax(scores, batch * nh * seq, seq))
    release(scores)
    const attended = keep(await kernels.attentionApply(probs, v, batch, seq, nh, nkv, hd))
    if (collect) { data.probs = take(probs); data.v = take(v) }
    else { release(probs); release(v) }
    const projected = keep(await kernels.matmulBf16B(attended, wo, tokens, dim, nh * hd, { transposeB: true }))
    if (collect) data.attended = take(attended)
    else release(attended)
    const x1 = keep(await kernels.add(x, projected))
    release(projected)
    if (collect) data.x1 = take(x1)

    const ln2w = await normF32(kernels, modelStore, p + 'ln_2.weight', dim)
    const ln2b = await normF32(kernels, modelStore, p + 'ln_2.bias', dim)
    const mlpIn = keep(await kernels.layernorm(x1, ln2w, ln2b, tokens, dim))
    const w1 = modelStore.viewModel(p + 'mlp.w1.weight')
    const w2 = modelStore.viewModel(p + 'mlp.w2.weight')
    const w3 = modelStore.viewModel(p + 'mlp.w3.weight')
    const up = keep(await kernels.matmulBf16B(mlpIn, w1, tokens, mlp, dim, { transposeB: true }))
    const gate = keep(await kernels.matmulBf16B(mlpIn, w2, tokens, mlp, dim, { transposeB: true }))
    if (collect) data.mlpIn = take(mlpIn)
    else release(mlpIn)
    const activated = keep(await kernels.silu(up))
    if (collect) data.up = take(up)
    else release(up)
    const gated = keep(await kernels.mul(activated, gate))
    if (collect) { data.act = take(activated); data.gate = take(gate) }
    else { release(activated); release(gate) }

    if (collect) {
      data.gated = take(gated)
      return { output: null, data }
    }
    const down = keep(await kernels.matmulBf16B(gated, w3, tokens, dim, mlp, { transposeB: true }))
    release(gated)
    const next = await kernels.add(x1, down)
    release(x1); release(down)
    return { output: next, data: null }
  } finally {
    for (const t of alive) t.destroy()
    alive = new Set()
  }
}

async function recomputeLayer(kernels, modelStore, cfg, x0, cos, sin, batch, seq, tokens, layer) {
  const { data } = await runLayer(kernels, modelStore, cfg, x0, cos, sin, batch, seq, tokens, layer, { collect: true })
  return data
}

async function forward(kernels, weights, opts = {}) {
  const cfg = opts.config || window.CrowdGPTWebGPUModel?.configFromMeta(opts.meta) || window.CrowdGPTWebGPUModel?.CONFIG
  if (!cfg) throw new Error('CrowdGPT model config missing')
  if (cfg.architecture === 'CrowdV17' && window.CrowdGPTWebGPUV17) return window.CrowdGPTWebGPUV17.forward(kernels, weights, { ...opts, config: cfg })
  const batch = Number(opts.batch || 1)
  const seq = Number(opts.seq || 0)
  if (!Number.isInteger(batch) || batch <= 0) throw new Error('batch must be a positive integer')
  if (!Number.isInteger(seq) || seq <= 0) throw new Error('seq must be a positive integer')
  const tokens = batch * seq
  const dim = cfg.dim
  const vocab = cfg.vocabSize
  const modelStore = weights.model || weights
  const engramStore = weights.engram || null
  const ids = opts.inputIds instanceof Uint32Array ? opts.inputIds : Uint32Array.from(opts.inputIds || [])
  if (ids.length !== tokens) throw new Error(`inputIds must contain ${tokens} tokens`)
  const targets = opts.targets instanceof Uint32Array ? opts.targets : Uint32Array.from(opts.targets || [])
  if (targets.length !== tokens) throw new Error(`targets must contain ${tokens} tokens`)

  let alive = new Set()
  const keep = (t) => { if (t) alive.add(t); return t }
  const take = (t) => { alive.delete(t); return t }
  const release = (t) => { if (t && alive.delete(t)) t.destroy() }
  const cache = opts.returnCache
    ? {
        batch, seq, tokens, ids: Array.from(ids), targets: Array.from(targets), layers: [],
        lmLogits: opts.cacheLogits ? [] : null,
        logitsBudgetBytes: Number(opts.logitsBudgetBytes ?? Infinity),
        logitsCachedBytes: 0,
      }
    : null

  let cos = null
  let sin = null
  let succeeded = false
  try {
    const idsTensor = keep(kernels.u32Tensor(ids))
    const wte = modelStore.viewModel('wte.weight')
    let x = keep(await kernels.embeddingBf16(idsTensor, wte, tokens, dim))
    if (engramStore && opts.useEngram !== false) {
      const engram = engramStore.viewEngram()
      const engramIds = keep(kernels.u32Tensor(engramIndices(ids, batch, seq, cfg.engramBuckets)))
      const withEngram = keep(await kernels.embeddingAddBf16(engramIds, engram, x, tokens, dim))
      release(x); release(engramIds)
      x = withEngram
    }

    const tables = ropeTables(kernels, cfg.headDim, seq)
    cos = tables[0]; sin = tables[1]
    if (cache) { cache.cos = cos; cache.sin = sin }
    for (let layer = 0; layer < cfg.nLayers; layer++) {
      const lc = cache ? {} : null
      if (cache) lc.x0 = take(x)
      const { output } = await runLayer(kernels, modelStore, cfg, x, cos, sin, batch, seq, tokens, layer, { collect: false })
      release(x)
      x = keep(output)
      if (cache) cache.layers.push(lc)
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }

    if (cache) cache.preFinal = take(x)
    const finalW = await normF32(kernels, modelStore, 'ln_f.weight', dim)
    const finalB = await normF32(kernels, modelStore, 'ln_f.bias', dim)
    const finalHidden = keep(await kernels.layernorm(x, finalW, finalB, tokens, dim))
    if (cache) cache.finalHidden = take(finalHidden)
    else if (!opts.returnHidden) release(x)
    const hiddenForHead = finalHidden

    let lossValues
    let fullLogits = null
    let predictions = null
    if (opts.returnLogits) {
      const targetTensor = keep(kernels.u32Tensor(targets))
      fullLogits = keep(await kernels.matmulBf16B(hiddenForHead, wte, tokens, vocab, dim, { transposeB: true }))
      const losses = keep(await kernels.crossEntropy(fullLogits, targetTensor, tokens, vocab))
      lossValues = await losses.read()
      release(losses); release(targetTensor)
    } else {
      lossValues = new Float32Array(tokens)
      const rowBytes = dim * 4
      const aligned = (rowBytes % 256) === 0
      const chunkBytes = Number(opts.chunkBytes || 64 * 1024 * 1024)
      const rawChunk = Math.max(1, Math.floor(chunkBytes / (vocab * 4)))
      let chunkTokens = rawChunk >= 64 ? Math.floor(rawChunk / 64) * 64 : rawChunk
      if (!aligned) chunkTokens = tokens
      chunkTokens = Math.max(1, Math.min(tokens, chunkTokens))
      for (let start = 0; start < tokens; start += chunkTokens) {
        const n = Math.min(chunkTokens, tokens - start)
        const hiddenChunk = start === 0
          ? hiddenForHead
          : kernels.viewF32(hiddenForHead, start * dim, [n, dim])
        const logitsChunk = keep(await kernels.matmulBf16B(hiddenChunk, wte, n, vocab, dim, { transposeB: true }))
        const targetChunk = keep(kernels.u32Tensor(targets.subarray(start, start + n)))
        const lossChunk = keep(await kernels.crossEntropy(logitsChunk, targetChunk, n, vocab))
        const part = await lossChunk.read()
        lossValues.set(part, start)
        if (opts.capturePredictions && start + n >= tokens) {
          const row = new Float32Array(vocab)
          const rowOffset = (logitsChunk.offset || 0) + (n - 1) * vocab * 4
          await kernels.readSlice(logitsChunk.buffer, rowOffset, row)
          let maxVal = -Infinity
          for (let i = 0; i < vocab; i++) if (row[i] > maxVal) maxVal = row[i]
          let denom = 0
          for (let i = 0; i < vocab; i++) denom += Math.exp(row[i] - maxVal)
          const top = []
          for (let i = 0; i < vocab; i++) {
            const v = row[i]
            if (top.length < 5) {
              top.push({ id: i, value: v })
              top.sort((a, b) => b.value - a.value)
            } else if (v > top[4].value) {
              top[4] = { id: i, value: v }
              top.sort((a, b) => b.value - a.value)
            }
          }
          predictions = top.map(t => ({
            id: t.id,
            probability: Math.exp(t.value - maxVal) / denom,
          }))
        }
        if (cache && cache.lmLogits) {
          const chunkLogitsBytes = Number(logitsChunk.buffer?.size || n * vocab * 4)
          if (cache.logitsCachedBytes + chunkLogitsBytes <= cache.logitsBudgetBytes) {
            cache.lmLogits.push(take(logitsChunk))
            cache.logitsCachedBytes += chunkLogitsBytes
          } else {
            cache.lmLogits.push(null)
          }
        }
        release(logitsChunk); release(targetChunk); release(lossChunk)
        if (opts.yield) await opts.yield()
      }
    }

    let total = 0
    for (let i = 0; i < lossValues.length; i++) total += lossValues[i]
    const meanLoss = lossValues.length ? total / lossValues.length : 0
    const result = { loss: meanLoss, lossValues: Array.from(lossValues) }
    if (predictions) result.predictions = predictions
    if (opts.returnHidden) {
      result.hidden = hiddenForHead
      alive.delete(hiddenForHead)
    } else if (!cache) {
      release(hiddenForHead)
    }
    if (opts.returnLogits) {
      result.logits = fullLogits
      alive.delete(fullLogits)
    }
    if (cache) result.cache = cache
    for (const t of alive) t.destroy()
    alive = new Set()
    succeeded = true
    return result
  } finally {
    for (const t of alive) { try { t.destroy() } catch {} }
    alive = new Set()
    if (!succeeded) {
      const seen = new Set()
      const kill = (t) => { if (!t || seen.has(t)) return; seen.add(t); try { t.destroy() } catch {} }
      if (cache) {
        kill(cache.cos); kill(cache.sin); kill(cache.preFinal); kill(cache.finalHidden)
        for (const t of cache.lmLogits || []) kill(t)
        for (const lc of cache.layers || []) for (const k of Object.keys(lc)) kill(lc[k])
      }
      kill(cos); kill(sin)
    } else if (!cache) {
      try { cos.destroy() } catch {}
      try { sin.destroy() } catch {}
    }
  }
}

window.CrowdGPTWebGPUForward = {
  forward, ropeTables, engramIndices, normF32, clearNormCache, recomputeLayer,
}
}
