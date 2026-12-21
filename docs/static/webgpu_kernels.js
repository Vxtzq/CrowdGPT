/* fp32 WGSL kernels for the CrowdGPT browser trainer.
   Every op runs on the WebGPU device with f32 storage and arithmetic only. */
{
const WGSL = {
  scale: `
struct Params { n: u32, scalar: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  out[i] = a[i] * p.scalar;
}`,
  add: `
struct Params { n: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  out[i] = a[i] + b[i];
}`,
  mul: `
struct Params { n: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  out[i] = a[i] * b[i];
}`,
  silu: `
struct Params { n: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  let x = a[i];
  out[i] = x / (1.0 + exp(-x));
}`,
  matmul: `
struct Params { M: u32, N: u32, K: u32, ta: u32, tb: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  let n = gid.y;
  if (m >= p.M || n >= p.N) { return; }
  var sum = 0.0;
  for (var k = 0u; k < p.K; k = k + 1u) {
    let ai = select(m * p.K + k, k * p.M + m, p.ta != 0u);
    let bi = select(k * p.N + n, n * p.K + k, p.tb != 0u);
    sum = sum + a[ai] * b[bi];
  }
  out[m * p.N + n] = sum;
}`,
  matmul_bf16_b: `
struct Params { M: u32, N: u32, K: u32, ta: u32, tb: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
fn bf16_at(idx: u32) -> f32 {
  let word = b_words[idx >> 1u];
  let bits = select(word & 0xFFFF0000u, word << 16u, (idx & 1u) == 0u);
  return bitcast<f32>(bits);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let m = gid.x;
  let n = gid.y;
  if (m >= p.M || n >= p.N) { return; }
  var sum = 0.0;
  for (var k = 0u; k < p.K; k = k + 1u) {
    let ai = select(m * p.K + k, k * p.M + m, p.ta != 0u);
    let bi = select(k * p.N + n, n * p.K + k, p.tb != 0u);
    sum = sum + a[ai] * bf16_at(bi);
  }
  out[m * p.N + n] = sum;
}`,
  layernorm: `
struct Params { rows: u32, dim: u32, pad: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> shared: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  var s = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) {
    s = s + x[row * p.dim + i];
  }
  shared[tid] = s;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { shared[tid] = shared[tid] + shared[tid + stride]; }
    workgroupBarrier();
  }
  let mean = shared[0] / f32(p.dim);
  var sq = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) {
    let d = x[row * p.dim + i] - mean;
    sq = sq + d * d;
  }
  shared[tid] = sq;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { shared[tid] = shared[tid] + shared[tid + stride]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(shared[0] / f32(p.dim) + p.eps);
  for (var i = tid; i < p.dim; i = i + 256u) {
    out[row * p.dim + i] = (x[row * p.dim + i] - mean) * inv * gamma[i] + beta[i];
  }
}`,
  softmax: `
struct Params { rows: u32, cols: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> shared: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  var mx = -3.402823e38;
  for (var i = tid; i < p.cols; i = i + 256u) {
    mx = max(mx, x[row * p.cols + i]);
  }
  shared[tid] = mx;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { shared[tid] = max(shared[tid], shared[tid + stride]); }
    workgroupBarrier();
  }
  let row_max = shared[0];
  var sum = 0.0;
  for (var i = tid; i < p.cols; i = i + 256u) {
    sum = sum + exp(x[row * p.cols + i] - row_max);
  }
  shared[tid] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { shared[tid] = shared[tid] + shared[tid + stride]; }
    workgroupBarrier();
  }
  let denom = shared[0];
  for (var i = tid; i < p.cols; i = i + 256u) {
    out[row * p.cols + i] = exp(x[row * p.cols + i] - row_max) / denom;
  }
}`,
  adamw: `
struct Params { n: u32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> w: array<f32>;
@group(0) @binding(2) var<storage, read> g: array<f32>;
@group(0) @binding(3) var<storage, read_write> m: array<f32>;
@group(0) @binding(4) var<storage, read_write> v: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  let grad = g[i];
  let mm = p.beta1 * m[i] + (1.0 - p.beta1) * grad;
  let vv = p.beta2 * v[i] + (1.0 - p.beta2) * grad * grad;
  m[i] = mm;
  v[i] = vv;
  let mh = mm / p.bc1;
  let vh = vv / p.bc2;
  w[i] = w[i] * (1.0 - p.lr * p.wd) - p.lr * mh / (sqrt(vh) + p.eps);
}`,
}

function f32ToBf16Bits(value) {
  const f = new Float32Array(1)
  const u = new Uint32Array(f.buffer)
  f[0] = Number(value)
  const bits = u[0]
  if ((bits & 0x7F800000) === 0x7F800000) return ((bits >>> 16) & 0x007F) | (bits & 0x8000) | 0x7F80
  const rounding = 0x7FFF + ((bits >>> 16) & 1)
  return ((bits + rounding) >>> 16) & 0xFFFF
}

function packBf16(values) {
  const arr = values instanceof Float32Array ? values : Float32Array.from(values)
  const words = new Uint32Array(Math.ceil(arr.length / 2))
  for (let i = 0; i < arr.length; i++) {
    words[i >> 1] |= f32ToBf16Bits(arr[i]) << ((i & 1) ? 16 : 0)
  }
  return words
}

class GpuTensor {
  constructor(kernels, buffer, shape, offset = 0) {
    this.kernels = kernels
    this.buffer = buffer
    this.shape = [...shape]
    this.length = shape.reduce((a, b) => a * b, 1)
    this.offset = offset
  }
  destroy() { this.buffer.destroy?.() }
  async read() {
    const out = new Float32Array(this.length)
    await this.kernels.readInto(this.buffer, out)
    return out
  }
}

class Kernels {
  constructor(backend) {
    this.backend = backend
    this.device = backend.device
    this.pipelines = new Map()
  }

  async _pipeline(name) {
    if (!this.pipelines.has(name)) {
      const module = this.device.createShaderModule({ code: WGSL[name], label: `crowdgpt-${name}` })
      const pipeline = await this.device.createComputePipelineAsync({
        layout: 'auto', compute: { module, entryPoint: 'main' }, label: `crowdgpt-${name}`,
      })
      this.pipelines.set(name, pipeline)
    }
    return this.pipelines.get(name)
  }

  tensor(data, shape) {
    const arr = data instanceof Float32Array ? data : Float32Array.from(data)
    const buffer = this.device.createBuffer({
      size: Math.max(4, arr.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.device.queue.writeBuffer(buffer, 0, arr)
    return new GpuTensor(this, buffer, shape || [arr.length])
  }

  tensorBf16(values, shape) {
    const words = packBf16(values)
    const buffer = this.device.createBuffer({
      size: Math.max(4, words.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.device.queue.writeBuffer(buffer, 0, words)
    const arr = values instanceof Float32Array ? values : Float32Array.from(values)
    return new GpuTensor(this, buffer, shape || [arr.length])
  }

  bf16Bytes(bytes, shape) {
    const paddedLength = Math.ceil(bytes.byteLength / 4) * 4
    const padded = new Uint8Array(paddedLength)
    padded.set(bytes)
    const buffer = this.device.createBuffer({
      size: Math.max(4, padded.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.device.queue.writeBuffer(buffer, 0, padded)
    return new GpuTensor(this, buffer, shape)
  }

  empty(shape) {
    const length = shape.reduce((a, b) => a * b, 1)
    const buffer = this.device.createBuffer({
      size: Math.max(4, length * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    return new GpuTensor(this, buffer, shape)
  }

  viewBf16(flatTensor, elemOffset, shape) {
    if (elemOffset % 2 !== 0) throw new Error('bf16 parameter offset must be even for 4-byte binding alignment')
    return new GpuTensor(this, flatTensor.buffer, shape, elemOffset * 2)
  }

  viewF32(flatTensor, elemOffset, shape) {
    return new GpuTensor(this, flatTensor.buffer, shape, elemOffset * 4)
  }

  _uniform(values, byteLength = 32) {
    const b = new ArrayBuffer(byteLength)
    const u32 = new Uint32Array(b), f32 = new Float32Array(b)
    for (const [offset, type, value] of values) {
      if (type === 'u32') u32[offset / 4] = value >>> 0
      else f32[offset / 4] = Number(value)
    }
    const buffer = this.device.createBuffer({ size: byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })
    this.device.queue.writeBuffer(buffer, 0, b)
    return buffer
  }

  async _run(name, entries, count) {
    const pipeline = await this._pipeline(name)
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((entry, binding) => ({
        binding,
        resource: entry.offset ? { buffer: entry.buffer, offset: entry.offset } : { buffer: entry.buffer },
      })),
    })
    const encoder = this.device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(pipeline)
    pass.setBindGroup(0, bindGroup)
    pass.dispatchWorkgroups(count[0], count[1] || 1, count[2] || 1)
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  async readInto(buffer, out) {
    const size = Math.max(4, out.byteLength)
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    const encoder = this.device.createCommandEncoder()
    encoder.copyBufferToBuffer(buffer, 0, staging, 0, size)
    this.device.queue.submit([encoder.finish()])
    await staging.mapAsync(GPUMapMode.READ)
    out.set(new Float32Array(staging.getMappedRange(), 0, out.length))
    staging.unmap()
    staging.destroy()
    return out
  }

  async scale(a, scalar) {
    const out = this.empty(a.shape)
    const p = this._uniform([[0, 'u32', a.length], [4, 'f32', scalar]], 8)
    await this._run('scale', [p, a, out], [Math.ceil(a.length / 64)])
    p.destroy()
    return out
  }

  async add(a, b) {
    if (a.length !== b.length) throw new Error('add shape mismatch')
    const out = this.empty(a.shape)
    const p = this._uniform([[0, 'u32', a.length]], 8)
    await this._run('add', [p, a, b, out], [Math.ceil(a.length / 64)])
    p.destroy()
    return out
  }

  async mul(a, b) {
    if (a.length !== b.length) throw new Error('mul shape mismatch')
    const out = this.empty(a.shape)
    const p = this._uniform([[0, 'u32', a.length]], 8)
    await this._run('mul', [p, a, b, out], [Math.ceil(a.length / 64)])
    p.destroy()
    return out
  }

  async silu(a) {
    const out = this.empty(a.shape)
    const p = this._uniform([[0, 'u32', a.length]], 8)
    await this._run('silu', [p, a, out], [Math.ceil(a.length / 64)])
    p.destroy()
    return out
  }

  async matmul(a, b, M, N, K, opts = {}) {
    const ta = opts.transposeA ? 1 : 0
    const tb = opts.transposeB ? 1 : 0
    const out = this.empty([M, N])
    const p = this._uniform([
      [0, 'u32', M], [4, 'u32', N], [8, 'u32', K], [12, 'u32', ta], [16, 'u32', tb],
    ], 32)
    await this._run('matmul', [p, a, b, out], [Math.ceil(M / 8), Math.ceil(N / 8)])
    p.destroy()
    return out
  }

  async matmulBf16B(a, bPacked, M, N, K, opts = {}) {
    const ta = opts.transposeA ? 1 : 0
    const tb = opts.transposeB ? 1 : 0
    const out = this.empty([M, N])
    const p = this._uniform([
      [0, 'u32', M], [4, 'u32', N], [8, 'u32', K], [12, 'u32', ta], [16, 'u32', tb],
    ], 32)
    await this._run('matmul_bf16_b', [p, a, bPacked, out], [Math.ceil(M / 8), Math.ceil(N / 8)])
    p.destroy()
    return out
  }

  async layernorm(x, gamma, beta, rows, dim, eps = 1e-5) {
    const out = this.empty([rows, dim])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [12, 'f32', eps]], 16)
    await this._run('layernorm', [p, x, gamma, beta, out], [rows])
    p.destroy()
    return out
  }

  async softmax(x, rows, cols) {
    const out = this.empty([rows, cols])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols]], 16)
    await this._run('softmax', [p, x, out], [rows])
    p.destroy()
    return out
  }

  async adamw(weight, grad, first, second, opts = {}) {
    const lr = opts.lr ?? 1e-4
    const beta1 = opts.beta1 ?? 0.9
    const beta2 = opts.beta2 ?? 0.95
    const eps = opts.eps ?? 1e-8
    const wd = opts.weightDecay ?? 0.01
    const step = Math.max(1, Number(opts.step || 1))
    const p = this._uniform([
      [0, 'u32', weight.length],
      [4, 'f32', lr], [8, 'f32', beta1], [12, 'f32', beta2],
      [16, 'f32', eps], [20, 'f32', wd],
      [24, 'f32', 1 - Math.pow(beta1, step)],
      [28, 'f32', 1 - Math.pow(beta2, step)],
    ], 32)
    await this._run('adamw', [p, weight, grad, first, second], [Math.ceil(weight.length / 64)])
    p.destroy()
  }

  async selfTest() {
    const a = this.tensor(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3])
    const b = this.tensor(new Float32Array([7, 8, 9, 10, 11, 12]), [3, 2])
    const c = await this.matmul(a, b, 2, 2, 3)
    const got = await c.read()
    const want = [58, 64, 139, 154]
    const bPacked = this.tensorBf16(new Float32Array([7, 8, 9, 10, 11, 12]), [3, 2])
    const c2 = await this.matmulBf16B(a, bPacked, 2, 2, 3)
    const got2 = await c2.read()
    a.destroy(); b.destroy(); c.destroy(); bPacked.destroy(); c2.destroy()
    return {
      matmul: want.every((v, i) => Math.abs(got[i] - v) < 1e-4),
      matmulBf16: want.every((v, i) => Math.abs(got2[i] - v) < 1e-4),
      got, got2,
    }
  }
}

window.CrowdGPTWebGPUKernels = {
  async create(backend) {
    const kernels = new Kernels(backend)
    await kernels._pipeline('matmul')
    await kernels._pipeline('matmul_bf16_b')
    return kernels
  },
  Kernels,
  GpuTensor,
  packBf16,
  f32ToBf16Bits,
}
}
