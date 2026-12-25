/* CrowdGPT base weights: flat bf16 safetensors layout and streaming GPU storage.
   The safetensors files hold one flat bf16 tensor in the same parameter order as PyTorch named_parameters(). */
{
const CONFIG = {
  modelVersion: 'v1.6', architecture: 'SotaGPT',
  vocabSize: 151669, dim: 1536, nLayers: 24, nHeads: 16, nKvHeads: 4,
  headDim: 96, maxSeqLen: 2048, mlpHidden: 2560, weightTying: true,
  engramBuckets: 227865, engramDim: 1536, embShared: 0.1,
}
const V17_CONFIG = {
  modelVersion: 'v1.7', architecture: 'CrowdV17',
  vocabSize: 65536, dim: 1536, nLayers: 20,
  numEntryLayers: 6, numCoreLayers: 8, numExitLayers: 6,
  numLoops: 2, maxLoops: 3, effectiveLayers: 28,
  nHeads: 16, nKvHeads: 4, headDim: 96, maxSeqLen: 4096, mlpHidden: 4352,
  ropeTheta: 50000, rmsNormEps: 1e-6, qkNorm: true, useLoopFilm: true,
  useValueResidual: true, useDeltanet: true, deltanetFullEvery: 4,
  deltanetChunkSize: 64, mtpWeight: 0.2, zLossWeight: 1e-4,
  chunkedCeTokens: 1024, engramBuckets: 683593, engramDim: 512,
  engramLayer: 2, embShared: 0.1, weightTying: true,
}
const DIM = CONFIG.dim
const BLOCK_SIZE = DIM * 2 + DIM * (CONFIG.nHeads * CONFIG.headDim)
  + DIM * (CONFIG.nKvHeads * CONFIG.headDim) * 2 + DIM * DIM + DIM * 2
  + DIM * CONFIG.mlpHidden * 2 + CONFIG.mlpHidden * DIM
const EXPECTED_MODEL_SIZE = CONFIG.vocabSize * DIM + CONFIG.nLayers * BLOCK_SIZE + DIM * 2
const EXPECTED_ENGRAM_SIZE = CONFIG.engramBuckets * DIM
const V17_MODEL_SIZE = 661049233
const layoutCache = new Map()

function isV17Config(cfg) {
  return Boolean(cfg) && (cfg.architecture === 'CrowdV17' || String(cfg.modelVersion || '').toLowerCase() === 'v1.7')
}
function configFromMeta(md) {
  const c = md?.modelConfig
  if (isV17Config(c) || String(md?.modelVersion || '').toLowerCase() === 'v1.7') return { ...V17_CONFIG, ...(c || {}) }
  return { ...CONFIG }
}
function engramDim(cfg = CONFIG) { return Number(cfg.engramDim || cfg.dim) }
function parameterLayout(cfg = CONFIG) {
  cfg = cfg || CONFIG
  const key = JSON.stringify([cfg.architecture || cfg.modelVersion, cfg.vocabSize, cfg.dim, cfg.nLayers,
    cfg.numEntryLayers, cfg.numCoreLayers, cfg.numExitLayers, cfg.maxLoops, cfg.nHeads, cfg.nKvHeads,
    cfg.headDim, cfg.mlpHidden, cfg.engramDim, cfg.weightTying, cfg.useLoopFilm, cfg.useValueResidual,
    cfg.useDeltanet, cfg.qkNorm])
  if (layoutCache.has(key)) return layoutCache.get(key)
  const out = []
  let offset = 0
  const add = (name, shape) => {
    const numel = shape.reduce((a, b) => a * b, 1)
    out.push({ name, shape: [...shape], offset, numel })
    offset += numel
  }
  const v17 = isV17Config(cfg)
  if (v17) {
    const d = cfg.dim, h = cfg.mlpHidden, hd = cfg.headDim
    const nh = cfg.nHeads, nkv = cfg.nKvHeads, qkvD = nh * hd
    const maxLoops = cfg.maxLoops || 3
    const useFilm = cfg.useLoopFilm !== false, useVres = cfg.useValueResidual !== false
    const qkNorm = cfg.qkNorm !== false, useDn = cfg.useDeltanet !== false
    const dnEvery = cfg.deltanetFullEvery || 4
    const nEntry = cfg.numEntryLayers ?? 6, nCore = cfg.numCoreLayers ?? 8, nExit = cfg.numExitLayers ?? 6
    add('embed_tokens.weight', [cfg.vocabSize, d])
    const addBlock = (prefix, isCore, isDn, acceptVres) => {
      if (isCore && useFilm) {
        add(`${prefix}loop_film_attn`, [maxLoops, d])
        add(`${prefix}loop_film_mlp`, [maxLoops, d])
      }
      if (!isDn && useVres && acceptVres) add(`${prefix}v_res_alpha`, [1])
      add(`${prefix}norm1.weight`, [d])
      add(`${prefix}norm2.weight`, [d])
      if (isDn) {
        add(`${prefix}deltanet.q_proj.weight`, [qkvD, d])
        add(`${prefix}deltanet.k_proj.weight`, [qkvD, d])
        add(`${prefix}deltanet.v_proj.weight`, [qkvD, d])
        add(`${prefix}deltanet.g_proj.weight`, [qkvD, d])
        add(`${prefix}deltanet.alpha_proj.weight`, [nh, d])
        add(`${prefix}deltanet.alpha_proj.bias`, [nh])
        add(`${prefix}deltanet.beta_proj.weight`, [nh, d])
        add(`${prefix}deltanet.beta_proj.bias`, [nh])
        add(`${prefix}deltanet.o_norm.weight`, [hd])
        add(`${prefix}deltanet.proj.weight`, [d, qkvD])
      } else {
        add(`${prefix}q_proj.weight`, [qkvD, d])
        add(`${prefix}k_proj.weight`, [nkv * hd, d])
        add(`${prefix}v_proj.weight`, [nkv * hd, d])
        add(`${prefix}o_proj.weight`, [d, qkvD])
        if (qkNorm) {
          add(`${prefix}q_norm.weight`, [hd])
          add(`${prefix}k_norm.weight`, [hd])
        }
      }
      add(`${prefix}gate_proj.weight`, [h, d])
      add(`${prefix}up_proj.weight`, [h, d])
      add(`${prefix}down_proj.weight`, [d, h])
    }
    for (let i = 0; i < nEntry; i++) addBlock(`entry_blocks.${i}.`, false, false, i > 0)
    for (let i = 0; i < nCore; i++) {
      const isDn = useDn && ((i + 1) % dnEvery !== 0)
      addBlock(`core_blocks.${i}.`, true, isDn, true)
    }
    for (let i = 0; i < nExit; i++) addBlock(`exit_blocks.${i}.`, false, false, true)
    add('loop_cond.loop_emb', [maxLoops, d])
    add('loop_cond.loop_alpha', [maxLoops])
    add('loop_cond.loop_norm.weight', [d])
    add('norm.weight', [d])
    add('mtp_head.norm_h.weight', [d])
    add('mtp_head.norm_e.weight', [d])
    add('mtp_head.proj.weight', [d, 2 * d])
    add('mtp_head.out_norm.weight', [d])
    if (cfg.engramBuckets > 0) {
      add('engram.gate', [1])
      add('engram.norm.weight', [engramDim(cfg)])
      add('engram.proj.weight', [d, engramDim(cfg)])
    }
    if (!cfg.weightTying) add('lm_head.weight', [cfg.vocabSize, d])
    if (cfg.dim === 1536 && cfg.numEntryLayers === 6 && cfg.numCoreLayers === 8 && cfg.numExitLayers === 6
        && cfg.vocabSize === 65536 && cfg.mlpHidden === 4352 && cfg.engramDim === 512
        && offset !== V17_MODEL_SIZE) throw new Error(`v1.7 layout mismatch: ${offset} != ${V17_MODEL_SIZE}`)
  } else {
    add('wte.weight', [cfg.vocabSize, cfg.dim])
    for (let i = 0; i < cfg.nLayers; i++) {
      const p = `blocks.${i}.`
      add(`${p}ln_1.weight`, [cfg.dim])
      add(`${p}ln_1.bias`, [cfg.dim])
      add(`${p}attn.wq.weight`, [cfg.nHeads * cfg.headDim, cfg.dim])
      add(`${p}attn.wk.weight`, [cfg.nKvHeads * cfg.headDim, cfg.dim])
      add(`${p}attn.wv.weight`, [cfg.nKvHeads * cfg.headDim, cfg.dim])
      add(`${p}attn.wo.weight`, [cfg.dim, cfg.dim])
      add(`${p}ln_2.weight`, [cfg.dim])
      add(`${p}ln_2.bias`, [cfg.dim])
      add(`${p}mlp.w1.weight`, [cfg.mlpHidden, cfg.dim])
      add(`${p}mlp.w2.weight`, [cfg.mlpHidden, cfg.dim])
      add(`${p}mlp.w3.weight`, [cfg.dim, cfg.mlpHidden])
    }
    add('ln_f.weight', [cfg.dim])
    add('ln_f.bias', [cfg.dim])
    if (offset !== EXPECTED_MODEL_SIZE) throw new Error(`layout mismatch: ${offset} != ${EXPECTED_MODEL_SIZE}`)
  }
  const layout = Object.freeze({
    params: Object.freeze(out.map(p => Object.freeze(p))),
    byName: new Map(out.map(p => [p.name, p])),
    size: offset,
    config: cfg,
    v17,
  })
  layoutCache.set(key, layout)
  return layout
}

function concatBytes(a, b) {
  if (!a.length) return b
  if (!b.length) return a
  const out = new Uint8Array(a.length + b.length)
  out.set(a); out.set(b, a.length)
  return out
}

function parseSafetensorsHeader(bytes) {
  if (bytes.byteLength < 8) throw new Error('safetensors header truncated')
  const view = new DataView(bytes.buffer, bytes.byteOffset, 8)
  const headerLen = Number(view.getBigUint64(0, true))
  if (!Number.isFinite(headerLen) || headerLen < 2 || headerLen > 4 * 1024 * 1024) {
    throw new Error(`safetensors header length is invalid: ${headerLen}`)
  }
  if (bytes.byteLength < 8 + headerLen) throw new Error('safetensors header is incomplete')
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLen)))
  const tensors = Object.entries(json).filter(([k]) => k !== '__metadata__')
  let name, entry
  for (const preferred of ['weights', 'flat']) {
    if (json[preferred]) { name = preferred; entry = json[preferred]; break }
  }
  if (!entry && tensors.length === 1) { [name, entry] = tensors[0] }
  if (!entry) throw new Error('cannot identify the flat tensor in safetensors file')
  if (!Array.isArray(entry.data_offsets) || entry.data_offsets.length !== 2) {
    throw new Error('safetensors tensor has no data_offsets')
  }
  return {
    headerLen,
    dataStart: 8 + headerLen,
    name,
    dtype: String(entry.dtype || '').toUpperCase(),
    shape: entry.shape || [],
    start: Number(entry.data_offsets[0]),
    end: Number(entry.data_offsets[1]),
  }
}

function buildSegmentSpecs(totalBytes, maxBytes, layout) {
  const limit = Math.max(4, Math.floor(maxBytes / 4) * 4)
  if (layout) {
    const segs = []
    const params = layout.params
    let segStart = 0
    let startByte = params[0] ? params[0].offset * 2 : 0
    let used = 0
    for (let i = 0; i < params.length; i++) {
      const p = params[i]
      const bytes = p.numel * 2
      if (bytes > limit) throw new Error(`parameter ${p.name} (${bytes} bytes) exceeds maxBufferSize ${limit}`)
      if (used > 0 && used + bytes > limit) {
        let j = i
        while (j > segStart && (((params[j].offset - params[segStart].offset) * 2) % 4) !== 0) j--
        if (j === segStart) j = i
        segs.push({ startByte, endByte: params[j].offset * 2 })
        segStart = j
        i = j - 1
        startByte = params[j].offset * 2
        used = 0
        continue
      }
      used += bytes
    }
    if (used > 0) segs.push({ startByte, endByte: startByte + used })
    if (segs.length && segs[segs.length - 1].endByte !== totalBytes) {
      throw new Error(`weight segment layout mismatch: ${segs[segs.length - 1].endByte} != ${totalBytes}`)
    }
    return segs
  }
  if (totalBytes <= limit) return [{ startByte: 0, endByte: totalBytes }]
  throw new Error(`weight tensor (${totalBytes} bytes) exceeds maxBufferSize ${limit}`)
}

async function streamSafetensorsToSegments(backend, response, specs, expectedBytes, label, onProgress, signal) {
  if (!response.body) throw new Error(`${label}: response body is not streamable`)
  const device = backend.device
  const total = expectedBytes
  const segments = specs.map(spec => ({
    startByte: spec.startByte,
    endByte: spec.endByte,
    buffer: device.createBuffer({
      size: Math.max(4, Math.ceil((spec.endByte - spec.startByte) / 4) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      label: `${label}:${spec.startByte}`,
    }),
  }))
  const reader = response.body.getReader()
  let prefix = new Uint8Array(0)
  let headerInfo = null
  let carry = new Uint8Array(0)
  let written = 0

  const writeChunk = (chunk) => {
    if (!chunk.length) return
    const data = carry.length ? concatBytes(carry, chunk) : chunk
    const n = data.length - (data.length % 4)
    if (n > 0) {
      let pos = 0
      let abs = written
      while (pos < n) {
        const seg = segments.find(s => abs >= s.startByte && abs < s.endByte)
        if (!seg) throw new Error(`${label}: write out of range at ${abs}`)
        const local = abs - seg.startByte
        let take = Math.min(n - pos, seg.endByte - abs)
        if (take % 4 !== 0) take -= take % 4
        if (take <= 0) throw new Error(`${label}: unaligned weight segment boundary at ${abs}`)
        device.queue.writeBuffer(seg.buffer, local, data, pos, take)
        pos += take
        abs += take
      }
      written += n
    }
    carry = n === data.length ? new Uint8Array(0) : data.subarray(n)
  }

  try {
    while (!headerInfo) {
      const { done, value } = await reader.read()
      if (value) prefix = concatBytes(prefix, value)
      if (prefix.length >= 8) {
        const headerLen = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true))
        if (headerLen > 4 * 1024 * 1024) throw new Error(`${label}: safetensors header too large`)
        if (prefix.length >= 8 + headerLen) {
          headerInfo = parseSafetensorsHeader(prefix)
          const dataStart = headerInfo.dataStart + headerInfo.start
          if (prefix.length > dataStart) writeChunk(prefix.subarray(dataStart))
          prefix = new Uint8Array(0)
          break
        }
      }
      if (done) throw new Error(`${label}: safetensors header truncated`)
    }
    if (headerInfo.dtype !== 'BF16') throw new Error(`${label}: expected BF16 safetensors, got ${headerInfo.dtype}`)
    if (headerInfo.end - headerInfo.start !== expectedBytes) {
      throw new Error(`${label}: tensor has ${headerInfo.end - headerInfo.start} bytes, expected ${expectedBytes}`)
    }
    onProgress?.({ phase: 'weights', loaded: written, total, label })
    while (true) {
      if (signal?.aborted) { try { await reader.cancel() } catch {} ; throw new DOMException('Aborted', 'AbortError') }
      const { done, value } = await reader.read()
      if (done) break
      writeChunk(value)
      onProgress?.({ phase: 'weights', loaded: written, total, label })
      if (written > total) throw new Error(`${label}: more bytes than expected`)
    }
    if (carry.length) {
      const abs = written
      const seg = segments.find(s => abs >= s.startByte && abs < s.endByte)
      if (!seg) throw new Error(`${label}: trailing bytes out of range`)
      const padded = new Uint8Array(4)
      padded.set(carry)
      device.queue.writeBuffer(seg.buffer, abs - seg.startByte, padded)
      written += carry.length
      carry = new Uint8Array(0)
    }
    if (written !== total) throw new Error(`${label}: got ${written} bytes, expected ${total}`)
    return segments
  } catch (e) {
    for (const seg of segments) seg.buffer.destroy()
    throw e
  }
}

async function streamSafetensorsToBuffer(backend, response, expectedBytes, label, onProgress, signal) {
  const specs = buildSegmentSpecs(expectedBytes, Math.max(4, expectedBytes), null)
  const segs = await streamSafetensorsToSegments(backend, response, specs, expectedBytes, label, onProgress, signal)
  return segs[0].buffer
}

async function streamSafetensorsToParamBuffers(backend, response, layout, expectedBytes, label, onProgress, signal) {
  if (!response.body) throw new Error(`${label}: response body is not streamable`)
  const device = backend.device
  const total = expectedBytes
  const maxBuf = Number(device?.limits?.maxBufferSize || 0)
  const params = layout.params
  const entries = []
  const reader = response.body.getReader()

  const feed = (bytes, state) => {
    let pos = 0
    while (pos < bytes.length) {
      if (state.paramIdx >= params.length) throw new Error(`${label}: more bytes than expected`)
      const p = params[state.paramIdx]
      const entry = entries[state.paramIdx]
      const paramBytes = p.numel * 2
      const remaining = paramBytes - state.received
      const take = Math.min(remaining, bytes.length - pos)
      const part = bytes.subarray(pos, pos + take)
      let off = 0
      if (state.remainder.length) {
        const need = 4 - state.remainder.length
        if (part.length < need) {
          state.remainder = concatBytes(state.remainder, part)
          state.received += part.length
          pos += take
          continue
        }
        const word = new Uint8Array(4)
        word.set(state.remainder)
        word.set(part.subarray(0, need), state.remainder.length)
        device.queue.writeBuffer(entry.buffer, state.gpuWritten, word)
        state.gpuWritten += 4
        off = need
        state.remainder = new Uint8Array(0)
      }
      const left = part.length - off
      const n4 = left - (left % 4)
      if (n4 > 0) {
        device.queue.writeBuffer(entry.buffer, state.gpuWritten, part.subarray(off, off + n4))
        state.gpuWritten += n4
        off += n4
      }
      if (off < part.length) state.remainder = part.slice(off)
      state.received += take
      pos += take
      if (state.received === paramBytes) {
        if (state.remainder.length) {
          const padded = new Uint8Array(4)
          padded.set(state.remainder)
          device.queue.writeBuffer(entry.buffer, state.gpuWritten, padded)
          state.gpuWritten += 4
          state.remainder = new Uint8Array(0)
        }
        state.paramIdx += 1
        state.received = 0
        state.gpuWritten = 0
      }
    }
    state.totalReceived += bytes.length
  }

  try {
    for (const p of params) {
      const byteLength = p.numel * 2
      const size = Math.max(4, Math.ceil(byteLength / 4) * 4)
      if (maxBuf > 0 && size > maxBuf) {
        throw new Error(`${label}: parameter ${p.name} (${size} bytes) exceeds maxBufferSize ${maxBuf}`)
      }
      entries.push({
        name: p.name,
        shape: [...p.shape],
        numel: p.numel,
        buffer: device.createBuffer({
          size,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
          label: `${label}:${p.name}`,
        }),
      })
    }
    const state = {
      paramIdx: 0, received: 0, gpuWritten: 0,
      remainder: new Uint8Array(0), totalReceived: 0,
    }
    let prefix = new Uint8Array(0)
    let headerInfo = null
    while (!headerInfo) {
      const { done, value } = await reader.read()
      if (value) prefix = concatBytes(prefix, value)
      if (prefix.length >= 8) {
        const headerLen = Number(new DataView(prefix.buffer, prefix.byteOffset, 8).getBigUint64(0, true))
        if (headerLen > 4 * 1024 * 1024) throw new Error(`${label}: safetensors header too large`)
        if (prefix.length >= 8 + headerLen) {
          headerInfo = parseSafetensorsHeader(prefix)
          const dataStart = headerInfo.dataStart + headerInfo.start
          if (prefix.length > dataStart) feed(prefix.subarray(dataStart), state)
          prefix = new Uint8Array(0)
          break
        }
      }
      if (done) throw new Error(`${label}: safetensors header truncated`)
    }
    if (headerInfo.dtype !== 'BF16') throw new Error(`${label}: expected BF16 safetensors, got ${headerInfo.dtype}`)
    if (headerInfo.end - headerInfo.start !== expectedBytes) {
      throw new Error(`${label}: tensor has ${headerInfo.end - headerInfo.start} bytes, expected ${expectedBytes}`)
    }
    onProgress?.({ phase: 'weights', loaded: state.totalReceived, total, label })
    while (true) {
      if (signal?.aborted) { try { await reader.cancel() } catch {} ; throw new DOMException('Aborted', 'AbortError') }
      const { done, value } = await reader.read()
      if (done) break
      feed(value, state)
      onProgress?.({ phase: 'weights', loaded: state.totalReceived, total, label })
      if (state.totalReceived > total) throw new Error(`${label}: more bytes than expected`)
    }
    if (state.paramIdx !== params.length || state.totalReceived !== total) {
      throw new Error(`${label}: got ${state.totalReceived} bytes, expected ${total}`)
    }
    return entries
  } catch (e) {
    for (const e2 of entries) { try { e2.buffer.destroy() } catch {} }
    throw e
  }
}

class GpuWeightStore {
  constructor(kernels, segments, role, config = CONFIG) {
    this.kernels = kernels
    this.role = role
    this.config = config
    this._paramMode = Boolean(role === 'model' && segments.length && segments[0] && segments[0].name)
    if (this._paramMode) {
      this.layout = parameterLayout(config)
      this.paramEntries = new Map(segments.map(s => [s.name, s]))
      this.segments = []
      this.buffer = null
    } else {
      this.segments = segments.map(s => ({
        buffer: s.buffer,
        startElem: s.startByte / 2,
        endElem: s.endByte / 2,
      }))
      this.buffer = this.segments.length === 1 ? this.segments[0].buffer : null
      this.layout = role === 'model' ? parameterLayout(config) : null
    }
  }
  resolveElemRange(start, count) {
    const end = start + count
    const seg = this.segments.find(s => start >= s.startElem && end <= s.endElem)
    if (!seg) throw new Error(`${this.role} parameter range ${start}..${end} crosses weight buffer segments`)
    return { buffer: seg.buffer, byteOffset: (start - seg.startElem) * 2 }
  }
  resolveByteRange(byteOffset, byteLength) {
    if (this._paramMode) {
      const startElem = byteOffset / 2
      const endElem = startElem + byteLength / 2
      const params = this.layout.params
      let lo = 0, hi = params.length - 1
      let found = null
      while (lo <= hi) {
        const mid = (lo + hi) >> 1
        const p = params[mid]
        if (p.offset + p.numel <= startElem) lo = mid + 1
        else if (p.offset > startElem) hi = mid - 1
        else { found = p; break }
      }
      if (!found || endElem > found.offset + found.numel) {
        throw new Error(`model byte range ${byteOffset}..${byteOffset + byteLength} crosses parameter boundaries`)
      }
      const entry = this.paramEntries.get(found.name)
      if (!entry) throw new Error(`missing model parameter buffer: ${found.name}`)
      return { buffer: entry.buffer, byteOffset: (startElem - found.offset) * 2 }
    }
    const r = this.resolveElemRange(byteOffset / 2, byteLength / 2)
    return { buffer: r.buffer, byteOffset: r.byteOffset }
  }
  viewModel(name) {
    if (this.role !== 'model') throw new Error('not a model weight store')
    const p = this.layout.byName.get(name)
    if (!p) throw new Error(`unknown model parameter: ${name}`)
    if (this._paramMode) {
      const entry = this.paramEntries.get(name)
      const { GpuTensor } = window.CrowdGPTWebGPUKernels
      return new GpuTensor(this.kernels, entry.buffer, p.shape, 0)
    }
    const ref = this.resolveElemRange(p.offset, p.numel)
    const { GpuTensor } = window.CrowdGPTWebGPUKernels
    return new GpuTensor(this.kernels, ref.buffer, p.shape, ref.byteOffset)
  }
  viewEngram() {
    if (this.role !== 'engram') throw new Error('not an engram weight store')
    if (this.segments.length !== 1) throw new Error('engram weights span multiple buffers')
    const shape = [this.config.engramBuckets, engramDim(this.config)]
    const { GpuTensor } = window.CrowdGPTWebGPUKernels
    return new GpuTensor(this.kernels, this.segments[0].buffer, shape, 0)
  }
  destroy() {
    if (this._destroyed) return
    this._destroyed = true
    const seen = new Set()
    const kill = (buf) => {
      if (!buf || seen.has(buf)) return
      seen.add(buf)
      try { buf.destroy() } catch {}
    }
    if (this._paramMode) {
      for (const entry of this.paramEntries.values()) kill(entry.buffer)
    }
    for (const seg of this.segments || []) kill(seg.buffer)
    kill(this.buffer)
  }
}

async function getCachedOrFetch(url, signal) {
  let cache = null
  try {
    if (typeof caches !== 'undefined' && location.protocol !== 'file:') cache = await caches.open('crowdgpt-weights-v1')
  } catch { cache = null }
  let response = null
  if (cache) {
    try { response = await cache.match(url) } catch { cache = null }
  }
  if (response) return { response, cached: true }
  let lastErr = null
  for (let attempt = 0; attempt < 4; attempt++) {
    try {
      response = await fetch(url, { signal })
      if (response.ok) {
        if (cache && response.body) {
          try {
            const [pass, save] = response.body.tee()
            cache.put(url, new Response(save, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(() => {})
            return { response: new Response(pass, { status: 200, headers: response.headers }), cached: false }
          } catch {}
        }
        return { response, cached: false }
      }
      lastErr = new Error(`weights HTTP ${response.status}`)
      if (response.status >= 400 && response.status < 500 && response.status !== 408 && response.status !== 429) throw lastErr
    } catch (e) {
      if (e.name === 'AbortError') throw e
      lastErr = e
      if (String(e.message || '').startsWith('weights HTTP 4')) throw e
    }
    await new Promise(r => setTimeout(r, 500 * 2 ** attempt))
  }
  throw lastErr || new Error('weights fetch failed')
}

async function loadOneWeightFile(kernels, url, expectedBytes, label, onProgress, signal, onRetry, opts = {}) {
  const backend = kernels.backend
  const device = backend.device
  const deviceMax = Number(device?.limits?.maxBufferSize || 0) || 1024 * 1024 * 1024
  const bindMax = Number(device?.limits?.maxStorageBufferBindingSize || 0) || deviceMax
  const safe = Math.floor(Math.min(deviceMax, bindMax) * 0.98 / 4) * 4
  const maxBytes = Math.max(4, Math.floor(Math.min(safe, Number(opts.maxBufferBytes || safe)) / 4) * 4)
  const specs = buildSegmentSpecs(expectedBytes, maxBytes, opts.layout || null)
  let lastErr = null
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      const resp = await getCachedOrFetch(url, signal)
      return await streamSafetensorsToSegments(backend, resp.response, specs, expectedBytes, label, onProgress, signal)
    } catch (e) {
      if (e?.name === 'AbortError') throw e
      lastErr = e
      if (attempt < 4) {
        onRetry?.(label, attempt + 1, e)
        await new Promise(r => setTimeout(r, 500 * 2 ** attempt))
      }
    }
  }
  throw lastErr || new Error(`${label} download failed`)
}

async function loadModelWeightFile(kernels, url, layout, label, onProgress, signal, onRetry) {
  const backend = kernels.backend
  let lastErr = null
  for (let attempt = 0; attempt < 5; attempt++) {
    try {
      const resp = await getCachedOrFetch(url, signal)
      return await streamSafetensorsToParamBuffers(
        backend, resp.response, layout, layout.size * 2, label, onProgress, signal,
      )
    } catch (e) {
      if (e?.name === 'AbortError') throw e
      lastErr = e
      if (attempt < 4) {
        onRetry?.(label, attempt + 1, e)
        await new Promise(r => setTimeout(r, 500 * 2 ** attempt))
      }
    }
  }
  throw lastErr || new Error(`${label} download failed`)
}

async function loadWeightsFromUrls(kernels, opts = {}) {
  const urls = opts.urls || {}
  if (!urls.model) throw new Error('model weights URL required')
  const cfg = opts.config || CONFIG
  const layout = parameterLayout(cfg)
  const onProgress = opts.onProgress || (() => {})
  const modelParams = await loadModelWeightFile(
    kernels, urls.model, layout, 'model weights', onProgress, opts.signal, opts.onRetry,
  )
  let engramStore = null
  try {
    if (urls.engram) {
      const engSegs = await loadOneWeightFile(
        kernels, urls.engram, cfg.engramBuckets * engramDim(cfg) * 2, 'engram weights', onProgress, opts.signal, opts.onRetry,
        { maxBufferBytes: opts.maxBufferBytes },
      )
      engramStore = new GpuWeightStore(kernels, engSegs, 'engram', cfg)
    }
    const model = new GpuWeightStore(kernels, modelParams, 'model', cfg)
    const weights = { model, engram: engramStore, config: cfg }
    weights.destroy = () => {
      try { model.destroy() } catch {}
      try { engramStore?.destroy() } catch {}
    }
    return weights
  } catch (e) {
    for (const entry of modelParams) { try { entry.buffer.destroy() } catch {} }
    try { engramStore?.destroy() } catch {}
    throw e
  }
}

window.CrowdGPTWebGPUModel = {
  CONFIG,
  V17_CONFIG,
  V17_MODEL_SIZE,
  EXPECTED_MODEL_SIZE,
  EXPECTED_ENGRAM_SIZE,
  isV17Config,
  configFromMeta,
  engramDim,
  parameterLayout,
  buildSegmentSpecs,
  parseSafetensorsHeader,
  streamSafetensorsToBuffer,
  streamSafetensorsToSegments,
  streamSafetensorsToParamBuffers,
  loadWeightsFromUrls,
  GpuWeightStore,
}
}
