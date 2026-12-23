/* Browser side of the CrowdGPT coordinator protocol.
   Talks to /fl/task as a WEBGPU/fp32 client, downloads the task's dataset slice from
   Hugging Face, and streams the base weights into Cache Storage for the trainer. */
{
const DEFAULT_SERVER = 'https://server.crowdgpt.net'
const MODELDATA_ENDPOINT = 'https://huggingface.co'
const CLIENT_VERSION = '4.40'
const MIB = 1024 * 1024
const COHORT_MAX_SLICE = 64 * MIB

const sleep = (ms, signal) => new Promise((resolve, reject) => {
  if (signal?.aborted) return reject(new DOMException('Aborted', 'AbortError'))
  const timer = setTimeout(() => { cleanup(); resolve() }, ms)
  const onAbort = () => { cleanup(); reject(new DOMException('Aborted', 'AbortError')) }
  const cleanup = () => { clearTimeout(timer); signal?.removeEventListener('abort', onAbort) }
  signal?.addEventListener('abort', onAbort, { once: true })
})

function makeDeviceId() {
  const key = 'crowdgpt_device_id'
  try {
    let id = localStorage.getItem(key)
    if (!id) {
      id = (crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(16).slice(2)}`)
      localStorage.setItem(key, id)
    }
    return id
  } catch {
    return `browser-${Date.now().toString(36)}`
  }
}

function savedToken() {
  try { return localStorage.getItem('crowdgpt_token') || null } catch { return null }
}

function savedServer() {
  try { return localStorage.getItem('crowdgpt_server') || DEFAULT_SERVER } catch { return DEFAULT_SERVER }
}

async function errorDetail(res) {
  try {
    const j = await res.json()
    const d = j.detail ?? j.message ?? j.reason ?? j.status ?? ''
    return typeof d === 'string' ? d : JSON.stringify(d)
  } catch {
    try { return (await res.text()).slice(0, 200) } catch { return '' }
  }
}

function mulberry32(seed) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6D2B79F5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function permutation(n, slot, epoch) {
  const out = new Uint32Array(n)
  for (let i = 0; i < n; i++) out[i] = i
  const rnd = mulberry32((slot ^ 0x9E3779B9) + Math.imul(epoch + 1, 0x85EBCA6B))
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rnd() * (i + 1))
    const t = out[i]; out[i] = out[j]; out[j] = t
  }
  return out
}

class CoordinatorError extends Error {
  constructor(message, status = 0, detail = '', reason = '') {
    super(message)
    this.name = 'CoordinatorError'
    this.status = status
    this.detail = detail
    this.reason = reason
  }
}

class Coordinator {
  constructor(opts = {}) {
    this.server = String(opts.server || savedServer()).replace(/\/+$/, '')
    this.backend = opts.backend || null
    this.token = opts.token !== undefined ? opts.token : savedToken()
    this.deviceId = opts.deviceId || makeDeviceId()
  }

  headers() {
    const b = this.backend || {}
    const info = b.info || {}
    const gpu = String(info.description || info.device || b.name || 'WebGPU adapter')
      .replace(/\s+/g, ' ').trim()
    const h = {
      'X-Client-Backend': 'WEBGPU',
      'X-Client-Batch-Size': '2',
      'X-Client-Batch-Size-Declared': '2',
      'X-Client-Oom-Downscales': '0',
      'X-Client-Vram-Gb': String(Number(b.vramTotal || 12).toFixed(2)),
      'X-Client-Gpu-Name': gpu,
      'X-Client-Autocast': 'fp32',
      'X-Client-Optim': 'adamw_fp32',
      'X-Client-Optim-Can-Fp32': '1',
      'X-Client-Optim-Can-8bit': '0',
      'X-Client-Engram': '1',
      'X-Client-Delta-Codec': 'sparse',
      'X-Client-Engram-Codec': 'q4',
      'X-Client-Target-Lr': '1',
      'X-Client-Target-Warmup': '1',
      'X-Client-Compiled': '0',
      'X-Client-Model-Versions': 'v1.6',
      'X-Client-DeltaNet-Kernel': 'torch',
      'X-Client-Device': this.deviceId,
      'X-Client-Compute-Cap': '',
      'X-Client-Version': CLIENT_VERSION,
    }
    if (this.token) h.Authorization = `Bearer ${this.token}`
    return h
  }

  async login(username, password) {
    const r = await fetch(`${this.server}/auth/login`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    })
    if (!r.ok) throw new CoordinatorError('Login failed.', r.status, await errorDetail(r))
    const j = await r.json()
    if (!j.token) throw new CoordinatorError('Login response had no token.', r.status)
    this.token = j.token
    try { localStorage.setItem('crowdgpt_token', j.token) } catch {}
    return j
  }

  async me() {
    if (!this.token) return null
    const r = await fetch(`${this.server}/auth/me`, { headers: { Authorization: `Bearer ${this.token}` } })
    if (r.status === 401) return null
    if (!r.ok) throw new CoordinatorError('Session check failed.', r.status, await errorDetail(r))
    return r.json()
  }

  async pollTask(opts = {}) {
    const signal = opts.signal
    const intervalMs = opts.intervalMs || 3000
    while (!signal?.aborted) {
      let r
      try {
        r = await fetch(`${this.server}/fl/task?format=fp32&skip_weights=true`, {
          headers: this.headers(), signal,
        })
      } catch (e) {
        if (e.name === 'AbortError') throw e
        throw new CoordinatorError(`Cannot reach ${this.server}: ${e.message}`)
      }
      if (r.status === 401) throw new CoordinatorError('Sign in again.', 401, await errorDetail(r))
      if (r.status === 403) throw new CoordinatorError('Coordinator rejected this browser.', 403, await errorDetail(r), 'forbidden')
      if (r.status === 426) {
        const detail = await errorDetail(r)
        throw new CoordinatorError(`Update required: ${detail}`, 426, detail, 'update_required')
      }
      if (!r.ok && ![429, 503, 504].includes(r.status)) {
        throw new CoordinatorError(`Task request failed (HTTP ${r.status}).`, r.status, await errorDetail(r))
      }
      const ct = (r.headers.get('content-type') || '').toLowerCase()
      if (r.headers.get('X-Status') === 'wait' && ct.includes('json')) {
        const body = await r.json().catch(() => ({}))
        const fill = Number(r.headers.get('X-Pool-Fill') || body.poolFill || 0)
        const size = Number(r.headers.get('X-Pool-Size') || body.poolSize || 2)
        opts.onWait?.({ fill, size, message: body.message || '' })
        await sleep(intervalMs, signal)
        continue
      }
      if (r.ok && ct.includes('json')) {
        const md = await r.json()
        if (md.status === 'wait') {
          opts.onWait?.({ fill: Number(md.poolFill || 0), size: Number(md.poolSize || 2), message: md.message || '' })
          await sleep(intervalMs, signal)
          continue
        }
        return md
      }
      if (r.status === 429 || r.status === 503 || r.status === 504) {
        opts.onWait?.({ fill: 0, size: 0, message: `Coordinator busy (HTTP ${r.status})` })
        await sleep(intervalMs, signal)
        continue
      }
      throw new CoordinatorError('Unexpected task response from coordinator.', r.status, await errorDetail(r))
    }
    throw new DOMException('Aborted', 'AbortError')
  }
}

function datasetSliceSpec(md, chunkSize) {
  const dc = md.datasetConfig || {}
  const cc = md.crossCheck || {}
  const sc = md.shardConfig || {}
  const tokenBytes = Number(dc.tokenBytes || (md.modelVersion === 'v1.7' ? 2 : 4)) === 2 ? 2 : 4
  const tps = Number(dc.tokensPerSample || 65)
  const steps = Number(cc.targetLocalSteps || 500)
  const bs = Number(cc.targetBatchSize || 2)
  const sub = Number(dc.subChunkSize || 10 * MIB)
  const cohort = Boolean(cc.enabled)
  const need = Math.ceil(Math.max(0, steps) * Math.max(0, bs) * tps * tokenBytes / MIB) * MIB
  const slice = cohort
    ? Math.max(1, Math.min(chunkSize, Math.max(sub, Math.min(need, COHORT_MAX_SLICE))))
    : Math.max(1, Math.min(chunkSize, sub))
  const slot = cohort ? Number(cc.targetSeed ?? sc.slot ?? 0) : Number(sc.slot ?? 0)
  const off = (slot % Math.max(1, Math.floor(chunkSize / slice))) * slice
  return {
    repoId: dc.repoId || 'Vxtzq/CrowdGPT',
    chunkIdx: Number(dc.chunkIdx || 0),
    tokenBytes, tps, steps, bs, slice, slot, off, cohort,
    end: Math.min(off + slice, chunkSize) - 1,
  }
}

async function findDatasetChunk(repoId, chunkIdx, signal) {
  const base = `${MODELDATA_ENDPOINT}/datasets/${repoId}/resolve/main/chunks/`
  let lastErr = null
  for (const name of [`chunk_${String(chunkIdx).padStart(4, '0')}.bin`, `chunk_${chunkIdx}.bin`]) {
    const url = base + name
    try {
      const h = await fetch(url, { method: 'HEAD', signal })
      if (h.ok) {
        const len = Number(h.headers.get('content-length') || 0)
        if (len > 0) return { url, size: len }
      }
    } catch (e) { lastErr = e; if (e.name === 'AbortError') throw e }
    try {
      const r = await fetch(url, { headers: { Range: 'bytes=0-0' }, signal })
      if (r.status === 206 || r.ok) {
        const cr = r.headers.get('content-range') || ''
        const total = Number((cr.match(/\/(\d+)$/) || [])[1] || 0)
        const cancel = r.body?.cancel?.()
        if (total > 0) return { url, size: total }
      }
    } catch (e) { lastErr = e; if (e.name === 'AbortError') throw e }
  }
  throw new Error(`No dataset chunk ${chunkIdx} found${lastErr ? `: ${lastErr.message}` : ''}`)
}

async function readStreamWithProgress(response, total, onProgress, signal) {
  const reader = response.body.getReader()
  const chunks = []
  let loaded = 0
  while (true) {
    if (signal?.aborted) { try { await reader.cancel() } catch {} ; throw new DOMException('Aborted', 'AbortError') }
    const { done, value } = await reader.read()
    if (done) break
    chunks.push(value)
    loaded += value.byteLength
    onProgress?.({ loaded, total: total || Number(response.headers.get('content-length') || 0) })
  }
  const out = new Uint8Array(loaded)
  let pos = 0
  for (const c of chunks) { out.set(c, pos); pos += c.byteLength }
  return out
}

async function downloadDataset(md, opts = {}) {
  const found = await findDatasetChunk(md.datasetConfig?.repoId || 'Vxtzq/CrowdGPT', md.datasetConfig?.chunkIdx || 0, opts.signal)
  const spec = datasetSliceSpec(md, found.size)
  opts.onProgress?.({ phase: 'dataset', loaded: 0, total: spec.end - spec.off + 1, label: 'dataset chunk' })
  const r = await fetch(found.url, { headers: { Range: `bytes=${spec.off}-${spec.end}` }, signal: opts.signal })
  if (!r.ok && r.status !== 206) throw new Error(`Dataset chunk HTTP ${r.status}`)
  const want = spec.end - spec.off + 1
  const raw = await readStreamWithProgress(r, want, p => opts.onProgress?.({ phase: 'dataset', ...p, label: 'dataset chunk' }), opts.signal)
  const usable = raw.byteLength - (raw.byteLength % spec.tokenBytes)
  const tokens = spec.tokenBytes === 2
    ? new Uint16Array(raw.buffer, raw.byteOffset, usable / 2)
    : new Uint32Array(raw.buffer, raw.byteOffset, usable / 4)
  const n = Math.floor(tokens.length / spec.tps)
  let currentEpoch = -1
  let perm = null
  return {
    ...spec,
    tokens,
    tokenCount: tokens.length,
    windows: n,
    getBatch(step, batchSize = spec.bs) {
      if (n === 0) throw new Error('Dataset slice has no windows.')
      const outX = [], outY = []
      for (let i = 0; i < batchSize; i++) {
        const pos = Number(step) * batchSize + i
        const ep = Math.floor(pos / n)
        if (!perm || ep !== currentEpoch) { perm = permutation(n, spec.slot, ep); currentEpoch = ep }
        const w = perm[pos % n]
        const start = w * spec.tps
        outX.push(tokens.subarray(start, start + spec.tps - 1))
        outY.push(tokens.subarray(start + 1, start + spec.tps))
      }
      return { input: outX, target: outY }
    },
  }
}

function weightUrls(md) {
  const w = md.weights || {}
  const repo = w.repo || 'Vxtzq/Crowd-v1.6'
  const rev = w.revision || 'main'
  const files = w.files || {}
  const out = []
  for (const role of ['model', 'engram']) {
    const info = files[role] || {}
    if (role === 'engram' && w.engram === false) continue
    const url = info.url || `${MODELDATA_ENDPOINT}/${repo}/resolve/${rev}/${role === 'model' ? 'model_bf16' : 'engram_bf16'}.safetensors`
    if (!/^https:\/\/huggingface\.co\//.test(url)) throw new Error(`Unexpected weights URL: ${url}`)
    out.push({ role, url, size: Number(info.size || 0), sha256: String(info.sha256 || '').toLowerCase() || null })
  }
  return out
}

async function downloadWeights(md, opts = {}) {
  const list = weightUrls(md)
  let cache = null
  try { if (typeof caches !== 'undefined') cache = await caches.open('crowdgpt-weights-v1') } catch {}
  const total = list.reduce((a, b) => a + (b.size || 0), 0)
  opts.onProgress?.({ phase: 'weights', loaded: 0, total, label: 'weights' })
  let overall = 0
  for (const item of list) {
    let response = cache ? await cache.match(item.url) : null
    if (response) {
      const len = Number(response.headers.get('content-length') || item.size || 0)
      overall += len
      opts.onProgress?.({ phase: 'weights', loaded: overall, total: total || overall, label: item.role })
      continue
    }
    const r = await fetch(item.url, { signal: opts.signal })
    if (!r.ok) throw new Error(`${item.role} weights HTTP ${r.status}`)
    const len = Number(r.headers.get('content-length') || item.size || 0)
    if (cache) {
      const [pass, save] = r.body.tee()
      const put = cache.put(item.url, new Response(save, { headers: { 'Content-Type': 'application/octet-stream' } }))
      const counted = new Response(pass)
      await readStreamWithProgress(counted, len, p => opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall + p.loaded, total: total || len }), opts.signal)
      await put
    } else {
      await readStreamWithProgress(r, len, p => opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall + p.loaded, total: total || len }), opts.signal)
    }
    overall += len
    opts.onProgress?.({ phase: 'weights', label: item.role, loaded: overall, total: total || overall })
  }
  return { files: list, totalBytes: overall, cached: Boolean(cache) }
}

window.CrowdGPTBrowserClient = {
  Coordinator,
  CoordinatorError,
  downloadDataset,
  downloadWeights,
  weightUrls,
  datasetSliceSpec,
  CLIENT_VERSION,
  DEFAULT_SERVER,
}
}
