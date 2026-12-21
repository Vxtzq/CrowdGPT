/* CrowdGPT base weights: flat bf16 safetensors layout and streaming GPU storage.
   The safetensors files hold one flat bf16 tensor in the same parameter order as PyTorch named_parameters(). */
{
const CONFIG = {
  vocabSize: 151669, dim: 1536, nLayers: 24, nHeads: 16, nKvHeads: 4,
  headDim: 96, maxSeqLen: 2048, mlpHidden: 2560, weightTying: true,
  engramBuckets: 227865,
}
const DIM = CONFIG.dim
const BLOCK_SIZE = DIM * 2 + DIM * (CONFIG.nHeads * CONFIG.headDim)
  + DIM * (CONFIG.nKvHeads * CONFIG.headDim) * 2 + DIM * DIM + DIM * 2
  + DIM * CONFIG.mlpHidden * 2 + CONFIG.mlpHidden * DIM
const EXPECTED_MODEL_SIZE = CONFIG.vocabSize * DIM + CONFIG.nLayers * BLOCK_SIZE + DIM * 2
const EXPECTED_ENGRAM_SIZE = CONFIG.engramBuckets * DIM

let layoutCache = null
function parameterLayout() {
  if (layoutCache) return layoutCache
  const out = []
  let offset = 0
  const add = (name, shape) => {
    const numel = shape.reduce((a, b) => a * b, 1)
    out.push({ name, shape: [...shape], offset, numel })
    offset += numel
  }
  add('wte.weight', [CONFIG.vocabSize, DIM])
  for (let i = 0; i < CONFIG.nLayers; i++) {
    const p = `blocks.${i}.`
    add(`${p}ln_1.weight`, [DIM])
    add(`${p}ln_1.bias`, [DIM])
    add(`${p}attn.wq.weight`, [CONFIG.nHeads * CONFIG.headDim, DIM])
    add(`${p}attn.wk.weight`, [CONFIG.nKvHeads * CONFIG.headDim, DIM])
    add(`${p}attn.wv.weight`, [CONFIG.nKvHeads * CONFIG.headDim, DIM])
    add(`${p}attn.wo.weight`, [DIM, DIM])
    add(`${p}ln_2.weight`, [DIM])
    add(`${p}ln_2.bias`, [DIM])
    add(`${p}mlp.w1.weight`, [CONFIG.mlpHidden, DIM])
    add(`${p}mlp.w2.weight`, [CONFIG.mlpHidden, DIM])
    add(`${p}mlp.w3.weight`, [DIM, CONFIG.mlpHidden])
  }
  add('ln_f.weight', [DIM])
  add('ln_f.bias', [DIM])
  if (offset !== EXPECTED_MODEL_SIZE) throw new Error(`layout mismatch: ${offset} != ${EXPECTED_MODEL_SIZE}`)
  layoutCache = Object.freeze({
    params: Object.freeze(out.map(p => Object.freeze(p))),
    byName: new Map(out.map(p => [p.name, p])),
    size: offset,
  })
  return layoutCache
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

async function streamSafetensorsToBuffer(backend, response, expectedBytes, label, onProgress, signal) {
  if (!response.body) throw new Error(`${label}: response body is not streamable`)
  const device = backend.device
  const maxBufferSize = Number(device.limits?.maxBufferSize || 0)
  if (maxBufferSize && expectedBytes > maxBufferSize) {
    throw new Error(`${label}: ${expectedBytes} bytes exceeds maxBufferSize ${maxBufferSize}`)
  }
  const buffer = device.createBuffer({
    size: Math.max(4, expectedBytes),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  })
  const reader = response.body.getReader()
  let prefix = new Uint8Array(0)
  let headerInfo = null
  let carry = new Uint8Array(0)
  let written = 0
  const total = expectedBytes

  const writeChunk = (chunk) => {
    if (!chunk.length) return
    let data = carry.length ? concatBytes(carry, chunk) : chunk
    const n = data.length - (data.length % 4)
    if (n > 0) {
      device.queue.writeBuffer(buffer, written, data, 0, n)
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
    if (carry.length) throw new Error(`${label}: trailing partial word`)
    if (written !== total) throw new Error(`${label}: got ${written} bytes, expected ${total}`)
    return buffer
  } catch (e) {
    buffer.destroy()
    throw e
  }
}

class GpuWeightStore {
  constructor(kernels, flatBuffer, role) {
    this.kernels = kernels
    this.role = role
    this.buffer = flatBuffer
    this.layout = role === 'model' ? parameterLayout() : null
  }
  viewModel(name) {
    if (this.role !== 'model') throw new Error('not a model weight store')
    const p = this.layout.byName.get(name)
    if (!p) throw new Error(`unknown model parameter: ${name}`)
    return this.kernels.viewBf16({ buffer: this.buffer }, p.offset, p.shape)
  }
  viewEngram() {
    if (this.role !== 'engram') throw new Error('not an engram weight store')
    const shape = [CONFIG.engramBuckets, DIM]
    const { GpuTensor } = window.CrowdGPTWebGPUKernels
    return new GpuTensor(this.kernels, this.buffer, shape, 0)
  }
}

async function getCachedOrFetch(url, signal) {
  let cache = null
  try { if (typeof caches !== 'undefined') cache = await caches.open('crowdgpt-weights-v1') } catch {}
  let response = cache ? await cache.match(url) : null
  if (response) return { response, cached: true }
  response = await fetch(url, { signal })
  if (!response.ok) throw new Error(`weights HTTP ${response.status}`)
  return { response, cached: false }
}

async function loadWeightsFromUrls(kernels, opts = {}) {
  const backend = kernels.backend
  const urls = opts.urls || {}
  if (!urls.model) throw new Error('model weights URL required')
  const onProgress = opts.onProgress || (() => {})
  const modelResp = await getCachedOrFetch(urls.model, opts.signal)
  const modelBuffer = await streamSafetensorsToBuffer(
    backend, modelResp.response, EXPECTED_MODEL_SIZE * 2, 'model weights', onProgress, opts.signal,
  )
  let engramStore = null
  if (urls.engram) {
    const engResp = await getCachedOrFetch(urls.engram, opts.signal)
    const engBuffer = await streamSafetensorsToBuffer(
      backend, engResp.response, EXPECTED_ENGRAM_SIZE * 2, 'engram weights', onProgress, opts.signal,
    )
    engramStore = new GpuWeightStore(kernels, engBuffer, 'engram')
  }
  return {
    model: new GpuWeightStore(kernels, modelBuffer, 'model'),
    engram: engramStore,
  }
}

window.CrowdGPTWebGPUModel = {
  CONFIG,
  EXPECTED_MODEL_SIZE,
  EXPECTED_ENGRAM_SIZE,
  parameterLayout,
  parseSafetensorsHeader,
  streamSafetensorsToBuffer,
  loadWeightsFromUrls,
  GpuWeightStore,
}
}
