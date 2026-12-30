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
struct Params { M: u32, N: u32, K: u32, ta: u32, tb: u32, accum: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 1024>;
fn setTileA(k: u32, r: u32, val: f32) {
  tileA[k * 64u + r] = val;
}
fn setTileB(k: u32, c: u32, val: f32) {
  tileB[k * 64u + c] = val;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let m0 = wg.x * 64u;
  let n0 = wg.y * 64u;
  let tx = lid.x;
  let ty = lid.y;
  let el0 = ty * 16u + tx;
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  for (var k0 = 0u; k0 < p.K; k0 = k0 + 16u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      let el = el0 + j * 256u;
      let ar = select(el >> 4u, el & 63u, p.ta != 0u);
      let ak = select(el & 15u, el >> 6u, p.ta != 0u);
      let am = m0 + ar;
      let aK = k0 + ak;
      var av = 0.0;
      if (am < p.M && aK < p.K) {
        let ai = select(am * p.K + aK, aK * p.M + am, p.ta != 0u);
        av = a[ai];
      }
      setTileA(ak, ar, av);
      let br = select(el >> 6u, el & 15u, p.tb != 0u);
      let bn = select(el & 63u, el >> 4u, p.tb != 0u);
      let bk = k0 + br;
      let bN = n0 + bn;
      var bv = 0.0;
      if (bk < p.K && bN < p.N) {
        let bi = select(bk * p.N + bN, bN * p.K + bk, p.tb != 0u);
        bv = b[bi];
      }
      setTileB(br, bn, bv);
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let aBase = kk * 64u + ty * 4u;
      let bBase = kk * 64u + tx * 4u;
      let x0 = tileA[aBase]; let x1 = tileA[aBase + 1u]; let x2 = tileA[aBase + 2u]; let x3 = tileA[aBase + 3u];
      let y0 = tileB[bBase]; let y1 = tileB[bBase + 1u]; let y2 = tileB[bBase + 2u]; let y3 = tileB[bBase + 3u];
      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
      a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
      a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
      a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
    }
    workgroupBarrier();
  }
  var vals: array<f32, 16>;
  vals[0] = a00; vals[1] = a01; vals[2] = a02; vals[3] = a03;
  vals[4] = a10; vals[5] = a11; vals[6] = a12; vals[7] = a13;
  vals[8] = a20; vals[9] = a21; vals[10] = a22; vals[11] = a23;
  vals[12] = a30; vals[13] = a31; vals[14] = a32; vals[15] = a33;
  for (var r = 0u; r < 4u; r = r + 1u) {
    let m = m0 + ty * 4u + r;
    if (m < p.M) {
      for (var c = 0u; c < 4u; c = c + 1u) {
        let n = n0 + tx * 4u + c;
        if (n < p.N) {
          var val = vals[r * 4u + c];
          if (p.accum != 0u) { val = val + out[m * p.N + n]; }
          out[m * p.N + n] = val;
        }
      }
    }
  }
}`,
  matmul_bf16_b: `
struct Params { M: u32, N: u32, K: u32, ta: u32, tb: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 1024>;
fn bf16_at(idx: u32) -> f32 {
  let word = b_words[idx >> 1u];
  let bits = select(word & 0xFFFF0000u, word << 16u, (idx & 1u) == 0u);
  return bitcast<f32>(bits);
}
fn setTileA(k: u32, r: u32, val: f32) {
  tileA[k * 64u + r] = val;
}
fn setTileB(k: u32, c: u32, val: f32) {
  tileB[k * 64u + c] = val;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let m0 = wg.x * 64u;
  let n0 = wg.y * 64u;
  let tx = lid.x;
  let ty = lid.y;
  let el0 = ty * 16u + tx;
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  for (var k0 = 0u; k0 < p.K; k0 = k0 + 16u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      let el = el0 + j * 256u;
      let ar = select(el >> 4u, el & 63u, p.ta != 0u);
      let ak = select(el & 15u, el >> 6u, p.ta != 0u);
      let am = m0 + ar;
      let aK = k0 + ak;
      var av = 0.0;
      if (am < p.M && aK < p.K) {
        let ai = select(am * p.K + aK, aK * p.M + am, p.ta != 0u);
        av = a[ai];
      }
      setTileA(ak, ar, av);
      let br = select(el >> 6u, el & 15u, p.tb != 0u);
      let bn = select(el & 63u, el >> 4u, p.tb != 0u);
      let bk = k0 + br;
      let bN = n0 + bn;
      var bv = 0.0;
      if (bk < p.K && bN < p.N) {
        let bi = select(bk * p.N + bN, bN * p.K + bk, p.tb != 0u);
        bv = bf16_at(bi);
      }
      setTileB(br, bn, bv);
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let aBase = kk * 64u + ty * 4u;
      let bBase = kk * 64u + tx * 4u;
      let x0 = tileA[aBase]; let x1 = tileA[aBase + 1u]; let x2 = tileA[aBase + 2u]; let x3 = tileA[aBase + 3u];
      let y0 = tileB[bBase]; let y1 = tileB[bBase + 1u]; let y2 = tileB[bBase + 2u]; let y3 = tileB[bBase + 3u];
      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
      a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
      a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
      a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
    }
    workgroupBarrier();
  }
  var vals: array<f32, 16>;
  vals[0] = a00; vals[1] = a01; vals[2] = a02; vals[3] = a03;
  vals[4] = a10; vals[5] = a11; vals[6] = a12; vals[7] = a13;
  vals[8] = a20; vals[9] = a21; vals[10] = a22; vals[11] = a23;
  vals[12] = a30; vals[13] = a31; vals[14] = a32; vals[15] = a33;
  for (var r = 0u; r < 4u; r = r + 1u) {
    let m = m0 + ty * 4u + r;
    if (m < p.M) {
      for (var c = 0u; c < 4u; c = c + 1u) {
        let n = n0 + tx * 4u + c;
        if (n < p.N) {
          out[m * p.N + n] = vals[r * 4u + c];
        }
      }
    }
  }
}`,
  layernorm: `
struct Params { rows: u32, dim: u32, pad: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.dim;
  var v0 = 0.0;
  var v1 = 0.0;
  var v2 = 0.0;
  var v3 = 0.0;
  var v4 = 0.0;
  var v5 = 0.0;
  var sum = 0.0;
  if (tid < p.dim) { v0 = x[base + tid]; sum = sum + v0; }
  if (tid + 256u < p.dim) { v1 = x[base + tid + 256u]; sum = sum + v1; }
  if (tid + 512u < p.dim) { v2 = x[base + tid + 512u]; sum = sum + v2; }
  if (tid + 768u < p.dim) { v3 = x[base + tid + 768u]; sum = sum + v3; }
  if (tid + 1024u < p.dim) { v4 = x[base + tid + 1024u]; sum = sum + v4; }
  if (tid + 1280u < p.dim) { v5 = x[base + tid + 1280u]; sum = sum + v5; }
  scratch[tid] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = scratch[tid] + scratch[tid + stride]; }
    workgroupBarrier();
  }
  let mean = scratch[0] / f32(p.dim);
  workgroupBarrier();
  var sq = 0.0;
  if (tid < p.dim) { let d0 = v0 - mean; sq = sq + d0 * d0; }
  if (tid + 256u < p.dim) { let d1 = v1 - mean; sq = sq + d1 * d1; }
  if (tid + 512u < p.dim) { let d2 = v2 - mean; sq = sq + d2 * d2; }
  if (tid + 768u < p.dim) { let d3 = v3 - mean; sq = sq + d3 * d3; }
  if (tid + 1024u < p.dim) { let d4 = v4 - mean; sq = sq + d4 * d4; }
  if (tid + 1280u < p.dim) { let d5 = v5 - mean; sq = sq + d5 * d5; }
  scratch[tid] = sq;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = scratch[tid] + scratch[tid + stride]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(scratch[0] / f32(p.dim) + p.eps);
  if (tid < p.dim) { out[base + tid] = (v0 - mean) * inv * gamma[tid] + beta[tid]; }
  if (tid + 256u < p.dim) { out[base + tid + 256u] = (v1 - mean) * inv * gamma[tid + 256u] + beta[tid + 256u]; }
  if (tid + 512u < p.dim) { out[base + tid + 512u] = (v2 - mean) * inv * gamma[tid + 512u] + beta[tid + 512u]; }
  if (tid + 768u < p.dim) { out[base + tid + 768u] = (v3 - mean) * inv * gamma[tid + 768u] + beta[tid + 768u]; }
  if (tid + 1024u < p.dim) { out[base + tid + 1024u] = (v4 - mean) * inv * gamma[tid + 1024u] + beta[tid + 1024u]; }
  if (tid + 1280u < p.dim) { out[base + tid + 1280u] = (v5 - mean) * inv * gamma[tid + 1280u] + beta[tid + 1280u]; }
}`,
  softmax: `
struct Params { rows: u32, cols: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.cols;
  var v0 = 0.0; var v1 = 0.0; var v2 = 0.0; var v3 = 0.0;
  var v4 = 0.0; var v5 = 0.0; var v6 = 0.0; var v7 = 0.0;
  var mx = -3.402823e38;
  if (tid < p.cols) { v0 = x[base + tid]; mx = max(mx, v0); }
  if (tid + 256u < p.cols) { v1 = x[base + tid + 256u]; mx = max(mx, v1); }
  if (tid + 512u < p.cols) { v2 = x[base + tid + 512u]; mx = max(mx, v2); }
  if (tid + 768u < p.cols) { v3 = x[base + tid + 768u]; mx = max(mx, v3); }
  if (tid + 1024u < p.cols) { v4 = x[base + tid + 1024u]; mx = max(mx, v4); }
  if (tid + 1280u < p.cols) { v5 = x[base + tid + 1280u]; mx = max(mx, v5); }
  if (tid + 1536u < p.cols) { v6 = x[base + tid + 1536u]; mx = max(mx, v6); }
  if (tid + 1792u < p.cols) { v7 = x[base + tid + 1792u]; mx = max(mx, v7); }
  scratch[tid] = mx;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = max(scratch[tid], scratch[tid + stride]); }
    workgroupBarrier();
  }
  let rowMax = scratch[0];
  workgroupBarrier();
  var sum = 0.0;
  var e0 = 0.0; var e1 = 0.0; var e2 = 0.0; var e3 = 0.0;
  var e4 = 0.0; var e5 = 0.0; var e6 = 0.0; var e7 = 0.0;
  if (tid < p.cols) { e0 = exp(v0 - rowMax); sum = sum + e0; }
  if (tid + 256u < p.cols) { e1 = exp(v1 - rowMax); sum = sum + e1; }
  if (tid + 512u < p.cols) { e2 = exp(v2 - rowMax); sum = sum + e2; }
  if (tid + 768u < p.cols) { e3 = exp(v3 - rowMax); sum = sum + e3; }
  if (tid + 1024u < p.cols) { e4 = exp(v4 - rowMax); sum = sum + e4; }
  if (tid + 1280u < p.cols) { e5 = exp(v5 - rowMax); sum = sum + e5; }
  if (tid + 1536u < p.cols) { e6 = exp(v6 - rowMax); sum = sum + e6; }
  if (tid + 1792u < p.cols) { e7 = exp(v7 - rowMax); sum = sum + e7; }
  scratch[tid] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = scratch[tid] + scratch[tid + stride]; }
    workgroupBarrier();
  }
  let inv = 1.0 / scratch[0];
  if (tid < p.cols) { out[base + tid] = e0 * inv; }
  if (tid + 256u < p.cols) { out[base + tid + 256u] = e1 * inv; }
  if (tid + 512u < p.cols) { out[base + tid + 512u] = e2 * inv; }
  if (tid + 768u < p.cols) { out[base + tid + 768u] = e3 * inv; }
  if (tid + 1024u < p.cols) { out[base + tid + 1024u] = e4 * inv; }
  if (tid + 1280u < p.cols) { out[base + tid + 1280u] = e5 * inv; }
  if (tid + 1536u < p.cols) { out[base + tid + 1536u] = e6 * inv; }
  if (tid + 1792u < p.cols) { out[base + tid + 1792u] = e7 * inv; }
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
  unpack_bf16: `
struct Params { n: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> words: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  let word = words[i >> 1u];
  let bits = select(word & 0xFFFF0000u, word << 16u, (i & 1u) == 0u);
  out[i] = bitcast<f32>(bits);
}`,
  embed_bf16: `
struct Params { tokens: u32, dim: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> weights: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let n = p.tokens * p.dim;
  if (i >= n) { return; }
  let row = i / p.dim;
  let d = i % p.dim;
  let idx = ids[row] * p.dim + d;
  let word = weights[idx >> 1u];
  let bits = select(word & 0xFFFF0000u, word << 16u, (idx & 1u) == 0u);
  out[i] = bitcast<f32>(bits);
}`,
  embed_add_bf16: `
struct Params { tokens: u32, dim: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> ids: array<u32>;
@group(0) @binding(2) var<storage, read> weights: array<u32>;
@group(0) @binding(3) var<storage, read> base: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let n = p.tokens * p.dim;
  if (i >= n) { return; }
  let row = i / p.dim;
  let d = i % p.dim;
  let idx = ids[row] * p.dim + d;
  let word = weights[idx >> 1u];
  let bits = select(word & 0xFFFF0000u, word << 16u, (idx & 1u) == 0u);
  out[i] = base[i] + bitcast<f32>(bits);
}`,
  rope: `
struct Params { tokens: u32, heads: u32, headDim: u32, halfDim: u32, seq: u32, pad: u32, pad2: u32, pad3: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cosv: array<f32>;
@group(0) @binding(2) var<storage, read> sinv: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let half = p.halfDim;
  let n = p.tokens * p.heads * half;
  if (i >= n) { return; }
  let d = i % half;
  let h = (i / half) % p.heads;
  let token = i / (half * p.heads);
  let pos = token % p.seq;
  let base = (token * p.heads + h) * p.headDim;
  let c = cosv[pos * half + d];
  let s = sinv[pos * half + d];
  let a = x[base + d];
  let b = x[base + d + half];
  out[base + d] = a * c - b * s;
  out[base + d + half] = b * c + a * s;
}`,
  attn_scores: `
struct Params { batch: u32, seq: u32, nh: u32, nkv: u32, nrep: u32, headDim: u32, scale: f32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 1040>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let q0 = wg.x * 64u;
  let k0 = wg.y * 64u;
  if (q0 >= p.seq || k0 >= p.seq) { return; }
  let bh = wg.z;
  let b = bh / p.nh;
  let qh = bh % p.nh;
  let kvh = qh / p.nrep;
  let tx = lid.x;
  let ty = lid.y;
  let el0 = ty * 16u + tx;
  let headOut = bh * p.seq * p.seq;
  if (k0 > q0 + 63u) {
    for (var r = 0u; r < 4u; r = r + 1u) {
      let tq = q0 + ty * 4u + r;
      if (tq < p.seq) {
        for (var c = 0u; c < 4u; c = c + 1u) {
          let tk = k0 + tx * 4u + c;
          if (tk < p.seq) {
            out[headOut + tq * p.seq + tk] = -3.402823e38;
          }
        }
      }
    }
    return;
  }
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  for (var d0 = 0u; d0 < p.headDim; d0 = d0 + 16u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      let el = el0 + j * 256u;
      let row = el >> 4u;
      let dl = el & 15u;
      let dd = d0 + dl;
      let tq = q0 + row;
      let tk = k0 + row;
      var av = 0.0;
      if (tq < p.seq && dd < p.headDim) {
        av = q[((b * p.seq + tq) * p.nh + qh) * p.headDim + dd];
      }
      tileA[row * 16u + dl] = av;
      var bv = 0.0;
      if (tk < p.seq && dd < p.headDim) {
        bv = k[((b * p.seq + tk) * p.nkv + kvh) * p.headDim + dd];
      }
      tileB[dl * 65u + row] = bv;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let x0 = tileA[(ty * 4u) * 16u + kk];
      let x1 = tileA[(ty * 4u + 1u) * 16u + kk];
      let x2 = tileA[(ty * 4u + 2u) * 16u + kk];
      let x3 = tileA[(ty * 4u + 3u) * 16u + kk];
      let y0 = tileB[kk * 65u + tx * 4u];
      let y1 = tileB[kk * 65u + tx * 4u + 1u];
      let y2 = tileB[kk * 65u + tx * 4u + 2u];
      let y3 = tileB[kk * 65u + tx * 4u + 3u];
      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
      a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
      a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
      a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
    }
    workgroupBarrier();
  }
  var vals: array<f32, 16>;
  vals[0] = a00; vals[1] = a01; vals[2] = a02; vals[3] = a03;
  vals[4] = a10; vals[5] = a11; vals[6] = a12; vals[7] = a13;
  vals[8] = a20; vals[9] = a21; vals[10] = a22; vals[11] = a23;
  vals[12] = a30; vals[13] = a31; vals[14] = a32; vals[15] = a33;
  for (var r = 0u; r < 4u; r = r + 1u) {
    let tq = q0 + ty * 4u + r;
    if (tq < p.seq) {
      for (var c = 0u; c < 4u; c = c + 1u) {
        let tk = k0 + tx * 4u + c;
        if (tk < p.seq) {
          var val = vals[r * 4u + c] * p.scale;
          if (tk > tq) { val = -3.402823e38; }
          out[headOut + tq * p.seq + tk] = val;
        }
      }
    }
  }
}`,
  attn_apply: `
struct Params { batch: u32, seq: u32, nh: u32, nkv: u32, nrep: u32, headDim: u32, scale: f32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let q0 = wg.x * 64u;
  let d0 = wg.y * 64u;
  if (q0 >= p.seq || d0 >= p.headDim) { return; }
  let bh = wg.z;
  let b = bh / p.nh;
  let qh = bh % p.nh;
  let kvh = qh / p.nrep;
  let tx = lid.x;
  let ty = lid.y;
  let el0 = ty * 16u + tx;
  let headP = bh * p.seq * p.seq;
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  let kEnd = min(p.seq, q0 + 64u);
  for (var k0 = 0u; k0 < kEnd; k0 = k0 + 16u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      let el = el0 + j * 256u;
      let row = el >> 4u;
      let kl = el & 15u;
      let tq = q0 + row;
      let tk = k0 + kl;
      var pv = 0.0;
      if (tq < p.seq && tk < kEnd && tk <= tq) {
        pv = probs[headP + tq * p.seq + tk];
      }
      tileA[row * 16u + kl] = pv;
      let vk = el >> 6u;
      let vd = el & 63u;
      let tkv = k0 + vk;
      let td = d0 + vd;
      var vv = 0.0;
      if (tkv < kEnd && tkv < p.seq && td < p.headDim) {
        vv = v[((b * p.seq + tkv) * p.nkv + kvh) * p.headDim + td];
      }
      tileB[vk * 64u + vd] = vv;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let x0 = tileA[(ty * 4u) * 16u + kk];
      let x1 = tileA[(ty * 4u + 1u) * 16u + kk];
      let x2 = tileA[(ty * 4u + 2u) * 16u + kk];
      let x3 = tileA[(ty * 4u + 3u) * 16u + kk];
      let y0 = tileB[kk * 64u + tx * 4u];
      let y1 = tileB[kk * 64u + tx * 4u + 1u];
      let y2 = tileB[kk * 64u + tx * 4u + 2u];
      let y3 = tileB[kk * 64u + tx * 4u + 3u];
      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
      a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
      a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
      a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
    }
    workgroupBarrier();
  }
  var vals: array<f32, 16>;
  vals[0] = a00; vals[1] = a01; vals[2] = a02; vals[3] = a03;
  vals[4] = a10; vals[5] = a11; vals[6] = a12; vals[7] = a13;
  vals[8] = a20; vals[9] = a21; vals[10] = a22; vals[11] = a23;
  vals[12] = a30; vals[13] = a31; vals[14] = a32; vals[15] = a33;
  for (var r = 0u; r < 4u; r = r + 1u) {
    let tq = q0 + ty * 4u + r;
    if (tq < p.seq) {
      for (var c = 0u; c < 4u; c = c + 1u) {
        let td = d0 + tx * 4u + c;
        if (td < p.headDim) {
          out[((b * p.seq + tq) * p.nh + qh) * p.headDim + td] = vals[r * 4u + c] * p.scale;
        }
      }
    }
  }
}`,
  cross_entropy: `
struct Params { rows: u32, cols: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> losses: array<f32>;
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  var mx = -3.402823e38;
  for (var i = tid; i < p.cols; i = i + 256u) {
    mx = max(mx, logits[row * p.cols + i]);
  }
  scratch[tid] = mx;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = max(scratch[tid], scratch[tid + stride]); }
    workgroupBarrier();
  }
  let rowMax = scratch[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var i = tid; i < p.cols; i = i + 256u) {
    sum = sum + exp(logits[row * p.cols + i] - rowMax);
  }
  scratch[tid] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = scratch[tid] + scratch[tid + stride]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let tgt = targets[row];
    losses[row] = -(logits[row * p.cols + tgt] - rowMax - log(scratch[0]));
  }
}`,
  matmul_bf16_b_nt: `
struct Params { M: u32, N: u32, K: u32, ta: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 1024>;
fn bf16_at(idx: u32) -> f32 {
  let word = b_words[idx >> 1u];
  let bits = select(word & 0xFFFF0000u, word << 16u, (idx & 1u) == 0u);
  return bitcast<f32>(bits);
}
fn setTileA(k: u32, r: u32, val: f32) {
  tileA[k * 64u + r] = val;
}
fn setTileB(k: u32, c: u32, val: f32) {
  tileB[k * 64u + c] = val;
}
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let m0 = wg.x * 64u;
  let n0 = wg.y * 64u;
  let tx = lid.x;
  let ty = lid.y;
  let el0 = ty * 16u + tx;
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  for (var k0 = 0u; k0 < p.K; k0 = k0 + 16u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      let el = el0 + j * 256u;
      let ar = select(el >> 4u, el & 63u, p.ta != 0u);
      let ak = select(el & 15u, el >> 6u, p.ta != 0u);
      let am = m0 + ar;
      let aK = k0 + ak;
      var av = 0.0;
      if (am < p.M && aK < p.K) {
        let ai = select(am * p.K + aK, aK * p.M + am, p.ta != 0u);
        av = a[ai];
      }
      setTileA(ak, ar, av);
      let br = el >> 6u;
      let bn = el & 63u;
      let bk = k0 + br;
      let bN = n0 + bn;
      var bv = 0.0;
      if (bk < p.K && bN < p.N) {
        bv = bf16_at(bk * p.N + bN);
      }
      setTileB(br, bn, bv);
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let aBase = kk * 64u + ty * 4u;
      let bBase = kk * 64u + tx * 4u;
      let x0 = tileA[aBase]; let x1 = tileA[aBase + 1u]; let x2 = tileA[aBase + 2u]; let x3 = tileA[aBase + 3u];
      let y0 = tileB[bBase]; let y1 = tileB[bBase + 1u]; let y2 = tileB[bBase + 2u]; let y3 = tileB[bBase + 3u];
      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
      a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
      a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
      a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
    }
    workgroupBarrier();
  }
  var vals: array<f32, 16>;
  vals[0] = a00; vals[1] = a01; vals[2] = a02; vals[3] = a03;
  vals[4] = a10; vals[5] = a11; vals[6] = a12; vals[7] = a13;
  vals[8] = a20; vals[9] = a21; vals[10] = a22; vals[11] = a23;
  vals[12] = a30; vals[13] = a31; vals[14] = a32; vals[15] = a33;
  for (var r = 0u; r < 4u; r = r + 1u) {
    let m = m0 + ty * 4u + r;
    if (m < p.M) {
      for (var c = 0u; c < 4u; c = c + 1u) {
        let n = n0 + tx * 4u + c;
        if (n < p.N) {
          out[m * p.N + n] = vals[r * 4u + c];
        }
      }
    }
  }
}`,
  silu_backward: `
struct Params { n: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gradY: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  if (i >= p.n) { return; }
  let v = x[i];
  let s = 1.0 / (1.0 + exp(-v));
  out[i] = gradY[i] * s * (1.0 + v * (1.0 - s));
}`,
  layernorm_backward: `
struct Params { rows: u32, dim: u32, pad: u32, eps: f32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read> gradY: array<f32>;
@group(0) @binding(4) var<storage, read_write> gradX: array<f32>;
@group(0) @binding(5) var<storage, read_write> stats: array<f32>;
var<workgroup> s1: array<f32, 256>;
var<workgroup> s2: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  var sum = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) { sum = sum + x[row * p.dim + i]; }
  s1[tid] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { s1[tid] = s1[tid] + s1[tid + stride]; }
    workgroupBarrier();
  }
  let mean = s1[0] / f32(p.dim);
  workgroupBarrier();
  var sq = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) {
    let d = x[row * p.dim + i] - mean;
    sq = sq + d * d;
  }
  s1[tid] = sq;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { s1[tid] = s1[tid] + s1[tid + stride]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(s1[0] / f32(p.dim) + p.eps);
  workgroupBarrier();
  var sumDy = 0.0;
  var sumDyX = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) {
    let xhat = (x[row * p.dim + i] - mean) * inv;
    let g = gradY[row * p.dim + i];
    sumDy = sumDy + g;
    sumDyX = sumDyX + g * xhat;
  }
  s1[tid] = sumDyX;
  s2[tid] = sumDy;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) {
      s1[tid] = s1[tid] + s1[tid + stride];
      s2[tid] = s2[tid] + s2[tid + stride];
    }
    workgroupBarrier();
  }
  let sDy = s2[0];
  let sDyX = s1[0];
  if (tid == 0u) {
    stats[row * 2u] = mean;
    stats[row * 2u + 1u] = inv;
  }
  for (var i = tid; i < p.dim; i = i + 256u) {
    let xhat = (x[row * p.dim + i] - mean) * inv;
    gradX[row * p.dim + i] = gamma[i] * inv / f32(p.dim) *
      (f32(p.dim) * gradY[row * p.dim + i] - sDy - xhat * sDyX);
  }
}`,
  norm_param_grad: `
struct Params { rows: u32, dim: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gradY: array<f32>;
@group(0) @binding(3) var<storage, read> stats: array<f32>;
@group(0) @binding(4) var<storage, read_write> dgamma: array<f32>;
@group(0) @binding(5) var<storage, read_write> dbeta: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let d = id.x;
  if (d >= p.dim) { return; }
  var dg = 0.0;
  var db = 0.0;
  for (var r = 0u; r < p.rows; r = r + 1u) {
    let mean = stats[r * 2u];
    let inv = stats[r * 2u + 1u];
    let xhat = (x[r * p.dim + d] - mean) * inv;
    let g = gradY[r * p.dim + d];
    dg = dg + g * xhat;
    db = db + g;
  }
  dgamma[d] = dg;
  dbeta[d] = db;
}`,
  softmax_backward: `
struct Params { rows: u32, cols: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read> dprobs: array<f32>;
@group(0) @binding(3) var<storage, read_write> dscores: array<f32>;
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.cols;
  var pr0 = 0.0; var dp0 = 0.0;
  var pr1 = 0.0; var dp1 = 0.0;
  var pr2 = 0.0; var dp2 = 0.0;
  var pr3 = 0.0; var dp3 = 0.0;
  var pr4 = 0.0; var dp4 = 0.0;
  var pr5 = 0.0; var dp5 = 0.0;
  var pr6 = 0.0; var dp6 = 0.0;
  var pr7 = 0.0; var dp7 = 0.0;
  var acc = 0.0;
  if (tid < p.cols) { pr0 = probs[base + tid]; dp0 = dprobs[base + tid]; acc = acc + pr0 * dp0; }
  if (tid + 256u < p.cols) { pr1 = probs[base + tid + 256u]; dp1 = dprobs[base + tid + 256u]; acc = acc + pr1 * dp1; }
  if (tid + 512u < p.cols) { pr2 = probs[base + tid + 512u]; dp2 = dprobs[base + tid + 512u]; acc = acc + pr2 * dp2; }
  if (tid + 768u < p.cols) { pr3 = probs[base + tid + 768u]; dp3 = dprobs[base + tid + 768u]; acc = acc + pr3 * dp3; }
  if (tid + 1024u < p.cols) { pr4 = probs[base + tid + 1024u]; dp4 = dprobs[base + tid + 1024u]; acc = acc + pr4 * dp4; }
  if (tid + 1280u < p.cols) { pr5 = probs[base + tid + 1280u]; dp5 = dprobs[base + tid + 1280u]; acc = acc + pr5 * dp5; }
  if (tid + 1536u < p.cols) { pr6 = probs[base + tid + 1536u]; dp6 = dprobs[base + tid + 1536u]; acc = acc + pr6 * dp6; }
  if (tid + 1792u < p.cols) { pr7 = probs[base + tid + 1792u]; dp7 = dprobs[base + tid + 1792u]; acc = acc + pr7 * dp7; }
  scratch[tid] = acc;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = scratch[tid] + scratch[tid + stride]; }
    workgroupBarrier();
  }
  let dot = scratch[0];
  if (tid < p.cols) { dscores[base + tid] = pr0 * (dp0 - dot); }
  if (tid + 256u < p.cols) { dscores[base + tid + 256u] = pr1 * (dp1 - dot); }
  if (tid + 512u < p.cols) { dscores[base + tid + 512u] = pr2 * (dp2 - dot); }
  if (tid + 768u < p.cols) { dscores[base + tid + 768u] = pr3 * (dp3 - dot); }
  if (tid + 1024u < p.cols) { dscores[base + tid + 1024u] = pr4 * (dp4 - dot); }
  if (tid + 1280u < p.cols) { dscores[base + tid + 1280u] = pr5 * (dp5 - dot); }
  if (tid + 1536u < p.cols) { dscores[base + tid + 1536u] = pr6 * (dp6 - dot); }
  if (tid + 1792u < p.cols) { dscores[base + tid + 1792u] = pr7 * (dp7 - dot); }
}`,
  cross_entropy_backward: `
struct Params { rows: u32, cols: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  var mx = -3.402823e38;
  for (var i = tid; i < p.cols; i = i + 256u) {
    mx = max(mx, logits[row * p.cols + i]);
  }
  scratch[tid] = mx;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = max(scratch[tid], scratch[tid + stride]); }
    workgroupBarrier();
  }
  let rowMax = scratch[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var i = tid; i < p.cols; i = i + 256u) {
    sum = sum + exp(logits[row * p.cols + i] - rowMax);
  }
  scratch[tid] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride = stride / 2u) {
    if (tid < stride) { scratch[tid] = scratch[tid] + scratch[tid + stride]; }
    workgroupBarrier();
  }
  let denom = scratch[0];
  let tgt = targets[row];
  let invRows = 1.0 / f32(p.rows);
  for (var i = tid; i < p.cols; i = i + 256u) {
    var prob = exp(logits[row * p.cols + i] - rowMax) / denom;
    if (i == tgt) { prob = prob - 1.0; }
    out[row * p.cols + i] = prob * invRows;
  }
}`,
  rope_backward: `
struct Params { tokens: u32, heads: u32, headDim: u32, halfDim: u32, seq: u32, pad: u32, pad2: u32, pad3: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> cosv: array<f32>;
@group(0) @binding(2) var<storage, read> sinv: array<f32>;
@group(0) @binding(3) var<storage, read> gradY: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let half = p.halfDim;
  let n = p.tokens * p.heads * half;
  if (i >= n) { return; }
  let d = i % half;
  let h = (i / half) % p.heads;
  let token = i / (half * p.heads);
  let pos = token % p.seq;
  let base = (token * p.heads + h) * p.headDim;
  let c = cosv[pos * half + d];
  let s = sinv[pos * half + d];
  let a = gradY[base + d];
  let b = gradY[base + d + half];
  out[base + d] = a * c + b * s;
  out[base + d + half] = -a * s + b * c;
}`,
  attn_probs_backward: `
struct Params { batch: u32, seq: u32, nh: u32, nkv: u32, nrep: u32, headDim: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> datt: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> dprobs: array<f32>;
var<workgroup> tileA: array<f32, 1024>;
var<workgroup> tileB: array<f32, 1040>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let q0 = wg.x * 64u;
  let k0 = wg.y * 64u;
  if (q0 >= p.seq || k0 >= p.seq) { return; }
  let bh = wg.z;
  let b = bh / p.nh;
  let qh = bh % p.nh;
  let kvh = qh / p.nrep;
  let tx = lid.x;
  let ty = lid.y;
  let el0 = ty * 16u + tx;
  let headOut = bh * p.seq * p.seq;
  if (k0 > q0 + 63u) {
    for (var r = 0u; r < 4u; r = r + 1u) {
      let tq = q0 + ty * 4u + r;
      if (tq < p.seq) {
        for (var c = 0u; c < 4u; c = c + 1u) {
          let tk = k0 + tx * 4u + c;
          if (tk < p.seq) {
            dprobs[headOut + tq * p.seq + tk] = 0.0;
          }
        }
      }
    }
    return;
  }
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  for (var d0 = 0u; d0 < p.headDim; d0 = d0 + 16u) {
    for (var j = 0u; j < 4u; j = j + 1u) {
      let el = el0 + j * 256u;
      let row = el >> 4u;
      let dl = el & 15u;
      let dd = d0 + dl;
      let tq = q0 + row;
      let tk = k0 + row;
      var av = 0.0;
      if (tq < p.seq && dd < p.headDim) {
        av = datt[((b * p.seq + tq) * p.nh + qh) * p.headDim + dd];
      }
      tileA[row * 16u + dl] = av;
      var bv = 0.0;
      if (tk < p.seq && dd < p.headDim) {
        bv = v[((b * p.seq + tk) * p.nkv + kvh) * p.headDim + dd];
      }
      tileB[dl * 65u + row] = bv;
    }
    workgroupBarrier();
    for (var kk = 0u; kk < 16u; kk = kk + 1u) {
      let x0 = tileA[(ty * 4u) * 16u + kk];
      let x1 = tileA[(ty * 4u + 1u) * 16u + kk];
      let x2 = tileA[(ty * 4u + 2u) * 16u + kk];
      let x3 = tileA[(ty * 4u + 3u) * 16u + kk];
      let y0 = tileB[kk * 65u + tx * 4u];
      let y1 = tileB[kk * 65u + tx * 4u + 1u];
      let y2 = tileB[kk * 65u + tx * 4u + 2u];
      let y3 = tileB[kk * 65u + tx * 4u + 3u];
      a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
      a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
      a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
      a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
    }
    workgroupBarrier();
  }
  var vals: array<f32, 16>;
  vals[0] = a00; vals[1] = a01; vals[2] = a02; vals[3] = a03;
  vals[4] = a10; vals[5] = a11; vals[6] = a12; vals[7] = a13;
  vals[8] = a20; vals[9] = a21; vals[10] = a22; vals[11] = a23;
  vals[12] = a30; vals[13] = a31; vals[14] = a32; vals[15] = a33;
  for (var r = 0u; r < 4u; r = r + 1u) {
    let tq = q0 + ty * 4u + r;
    if (tq < p.seq) {
      for (var c = 0u; c < 4u; c = c + 1u) {
        let tk = k0 + tx * 4u + c;
        if (tk < p.seq) {
          var val = vals[r * 4u + c];
          if (tk > tq) { val = 0.0; }
          dprobs[headOut + tq * p.seq + tk] = val;
        }
      }
    }
  }
}`,
  attn_kv_backward: `
struct Params { batch: u32, seq: u32, nh: u32, nkv: u32, nrep: u32, headDim: u32, scale: f32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> srcA: array<f32>;
@group(0) @binding(2) var<storage, read> srcB: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> tileA: array<f32, 1088>;
var<workgroup> tileB: array<f32, 1024>;
@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tk0 = wg.x * 64u;
  let d0 = wg.y * 64u;
  if (tk0 >= p.seq || d0 >= p.headDim) { return; }
  let z = wg.z;
  let b = z / p.nkv;
  let kvh = z % p.nkv;
  let tx = lid.x;
  let ty = lid.y;
  let el0 = ty * 16u + tx;
  var a00 = 0.0; var a01 = 0.0; var a02 = 0.0; var a03 = 0.0;
  var a10 = 0.0; var a11 = 0.0; var a12 = 0.0; var a13 = 0.0;
  var a20 = 0.0; var a21 = 0.0; var a22 = 0.0; var a23 = 0.0;
  var a30 = 0.0; var a31 = 0.0; var a32 = 0.0; var a33 = 0.0;
  let tStart = (tk0 / 16u) * 16u;
  for (var r = 0u; r < p.nrep; r = r + 1u) {
    let qh = kvh * p.nrep + r;
    let headA = (b * p.nh + qh) * p.seq * p.seq;
    for (var t0 = tStart; t0 < p.seq; t0 = t0 + 16u) {
      for (var j = 0u; j < 4u; j = j + 1u) {
        let el = el0 + j * 256u;
        let tkl = el & 63u;
        let tql = el >> 6u;
        let tk = tk0 + tkl;
        let tq = t0 + tql;
        var av = 0.0;
        if (tk < p.seq && tq < p.seq && tq >= tk) {
          av = srcA[headA + tq * p.seq + tk];
        }
        tileA[tkl * 17u + tql] = av;
        let bql = el >> 6u;
        let bd = el & 63u;
        let tqb = t0 + bql;
        let td = d0 + bd;
        var bv = 0.0;
        if (tqb < p.seq && td < p.headDim) {
          bv = srcB[((b * p.seq + tqb) * p.nh + qh) * p.headDim + td];
        }
        tileB[bql * 64u + bd] = bv;
      }
      workgroupBarrier();
      for (var kk = 0u; kk < 16u; kk = kk + 1u) {
        let x0 = tileA[(ty * 4u) * 17u + kk];
        let x1 = tileA[(ty * 4u + 1u) * 17u + kk];
        let x2 = tileA[(ty * 4u + 2u) * 17u + kk];
        let x3 = tileA[(ty * 4u + 3u) * 17u + kk];
        let y0 = tileB[kk * 64u + tx * 4u];
        let y1 = tileB[kk * 64u + tx * 4u + 1u];
        let y2 = tileB[kk * 64u + tx * 4u + 2u];
        let y3 = tileB[kk * 64u + tx * 4u + 3u];
        a00 = a00 + x0 * y0; a01 = a01 + x0 * y1; a02 = a02 + x0 * y2; a03 = a03 + x0 * y3;
        a10 = a10 + x1 * y0; a11 = a11 + x1 * y1; a12 = a12 + x1 * y2; a13 = a13 + x1 * y3;
        a20 = a20 + x2 * y0; a21 = a21 + x2 * y1; a22 = a22 + x2 * y2; a23 = a23 + x2 * y3;
        a30 = a30 + x3 * y0; a31 = a31 + x3 * y1; a32 = a32 + x3 * y2; a33 = a33 + x3 * y3;
      }
      workgroupBarrier();
    }
  }
  var vals: array<f32, 16>;
  vals[0] = a00; vals[1] = a01; vals[2] = a02; vals[3] = a03;
  vals[4] = a10; vals[5] = a11; vals[6] = a12; vals[7] = a13;
  vals[8] = a20; vals[9] = a21; vals[10] = a22; vals[11] = a23;
  vals[12] = a30; vals[13] = a31; vals[14] = a32; vals[15] = a33;
  for (var rr = 0u; rr < 4u; rr = rr + 1u) {
    let tk = tk0 + ty * 4u + rr;
    if (tk < p.seq) {
      for (var cc = 0u; cc < 4u; cc = cc + 1u) {
        let td = d0 + tx * 4u + cc;
        if (td < p.headDim) {
          out[((b * p.seq + tk) * p.nkv + kvh) * p.headDim + td] = vals[rr * 4u + cc] * p.scale;
        }
      }
    }
  }
}`,
  scatter_rows_add_f32: `
struct Params { rows: u32, dim: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let n = p.rows * p.dim;
  if (i >= n) { return; }
  let r = i / p.dim;
  let d = i % p.dim;
  let row = indices[r];
  let at = row * p.dim + d;
  dst[at] = dst[at] + values[i];
}`,
  adamw_bf16: `
struct Params { n: u32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32, gscale: f32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> weights: array<u32>;
@group(0) @binding(2) var<storage, read> grad: array<u32>;
@group(0) @binding(3) var<storage, read_write> m: array<u32>;
@group(0) @binding(4) var<storage, read_write> v: array<u32>;
fn bf16_low(word: u32) -> f32 { return bitcast<f32>(word << 16u); }
fn bf16_high(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
fn pack_bf16(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  if ((b & 0x7F800000u) == 0x7F800000u) { return (b >> 16u) & 0xFFFFu; }
  let rounding = 0x7FFFu + ((b >> 16u) & 1u);
  return ((b + rounding) >> 16u) & 0xFFFFu;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let wordIdx = id.x + id.y * (nw.x * 64u);
  let nWords = (p.n + 1u) / 2u;
  if (wordIdx >= nWords) { return; }
  let i0 = wordIdx * 2u;
  let i1 = i0 + 1u;
  let gWord = grad[wordIdx];
  var mWord = m[wordIdx];
  var vWord = v[wordIdx];
  var word = weights[wordIdx];
  if (i0 < p.n) {
    let g = bf16_low(gWord) * p.gscale;
    let mm = p.beta1 * bf16_low(mWord) + (1.0 - p.beta1) * g;
    let vv = p.beta2 * bf16_low(vWord) + (1.0 - p.beta2) * g * g;
    mWord = (mWord & 0xFFFF0000u) | pack_bf16(mm);
    vWord = (vWord & 0xFFFF0000u) | pack_bf16(vv);
    let w = bf16_low(word) * (1.0 - p.lr * p.wd) - p.lr * (mm / p.bc1) / (sqrt(vv / p.bc2) + p.eps);
    word = (word & 0xFFFF0000u) | pack_bf16(w);
  }
  if (i1 < p.n) {
    let g = bf16_high(gWord) * p.gscale;
    let mm = p.beta1 * bf16_high(mWord) + (1.0 - p.beta1) * g;
    let vv = p.beta2 * bf16_high(vWord) + (1.0 - p.beta2) * g * g;
    mWord = (mWord & 0x0000FFFFu) | (pack_bf16(mm) << 16u);
    vWord = (vWord & 0x0000FFFFu) | (pack_bf16(vv) << 16u);
    let w = bf16_high(word) * (1.0 - p.lr * p.wd) - p.lr * (mm / p.bc1) / (sqrt(vv / p.bc2) + p.eps);
    word = (word & 0x0000FFFFu) | (pack_bf16(w) << 16u);
  }
  m[wordIdx] = mWord;
  v[wordIdx] = vWord;
  weights[wordIdx] = word;
}`,
  sumsq_bf16: `
struct Params { n: u32, outIndex: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let nWords = (p.n + 1u) / 2u;
  let stride = nw.x * 256u;
  var acc = 0.0;
  var i = wid.x * 256u + lid.x;
  loop {
    if (i >= nWords) { break; }
    let w = src[i];
    let a = bitcast<f32>(w << 16u);
    acc = acc + a * a;
    if (i * 2u + 1u < p.n) {
      let b = bitcast<f32>(w & 0xFFFF0000u);
      acc = acc + b * b;
    }
    i = i + stride;
  }
  part[lid.x] = acc;
  workgroupBarrier();
  var s = 128u;
  loop {
    if (s == 0u) { break; }
    if (lid.x < s) { part[lid.x] = part[lid.x] + part[lid.x + s]; }
    workgroupBarrier();
    s = s >> 1u;
  }
  if (lid.x == 0u) { out[p.outIndex + wid.x] = part[0]; }
}`,
  add_f32_into_bf16: `
struct Params { n: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> acc: array<u32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
fn pack_bf16(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  if ((b & 0x7F800000u) == 0x7F800000u) { return (b >> 16u) & 0xFFFFu; }
  let rounding = 0x7FFFu + ((b >> 16u) & 1u);
  return ((b + rounding) >> 16u) & 0xFFFFu;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x;
  let i0 = i * 2u;
  if (i0 >= p.n) { return; }
  let w = acc[i];
  var lo = bitcast<f32>(w << 16u) + src[i0];
  var hi = bitcast<f32>(w & 0xFFFF0000u);
  if (i0 + 1u < p.n) { hi = hi + src[i0 + 1u]; }
  acc[i] = pack_bf16(lo) | (pack_bf16(hi) << 16u);
}`,
  pack_f32_to_bf16: `
struct Params { n: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
fn pack_bf16(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  if ((b & 0x7F800000u) == 0x7F800000u) { return (b >> 16u) & 0xFFFFu; }
  let rounding = 0x7FFFu + ((b >> 16u) & 1u);
  return ((b + rounding) >> 16u) & 0xFFFFu;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
  let wordIdx = id.x + id.y * (nw.x * 64u);
  let nWords = (p.n + 1u) / 2u;
  if (wordIdx >= nWords) { return; }
  let i0 = wordIdx * 2u;
  let i1 = i0 + 1u;
  var word = 0u;
  if (i0 < p.n) { word = pack_bf16(src[i0]); }
  if (i1 < p.n) { word = word | (pack_bf16(src[i1]) << 16u); }
  dst[wordIdx] = word;
}`,
  scatter_rows_add_bf16: `
struct Params { rows: u32, dim: u32, pad: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> indices: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
fn bf16_low(word: u32) -> f32 { return bitcast<f32>(word << 16u); }
fn bf16_high(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
fn pack_bf16(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  if ((b & 0x7F800000u) == 0x7F800000u) { return (b >> 16u) & 0xFFFFu; }
  let rounding = 0x7FFFu + ((b >> 16u) & 1u);
  return ((b + rounding) >> 16u) & 0xFFFFu;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let pairsPerRow = p.dim / 2u;
  let pair = id.x;
  if (pair >= p.rows * pairsPerRow) { return; }
  let slot = pair / pairsPerRow;
  let d = (pair % pairsPerRow) * 2u;
  let row = indices[slot];
  let wordIdx = (row * p.dim + d) >> 1u;
  let word = dst[wordIdx];
  let v0 = bf16_low(word) + values[slot * p.dim + d];
  let v1 = bf16_high(word) + values[slot * p.dim + d + 1u];
  dst[wordIdx] = pack_bf16(v0) | (pack_bf16(v1) << 16u);
}`,
  adamw_bf16_sparse: `
struct Params { rows: u32, dim: u32, lr: f32, beta1: f32, beta2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32, pad0: u32, pad1: u32, pad2: u32 };
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> weights: array<u32>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> grad: array<f32>;
@group(0) @binding(4) var<storage, read_write> m: array<f32>;
@group(0) @binding(5) var<storage, read_write> v: array<f32>;
fn bf16_low(word: u32) -> f32 { return bitcast<f32>(word << 16u); }
fn bf16_high(word: u32) -> f32 { return bitcast<f32>(word & 0xFFFF0000u); }
fn pack_bf16(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  if ((b & 0x7F800000u) == 0x7F800000u) { return (b >> 16u) & 0xFFFFu; }
  let rounding = 0x7FFFu + ((b >> 16u) & 1u);
  return ((b + rounding) >> 16u) & 0xFFFFu;
}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let pairsPerRow = p.dim / 2u;
  let pair = id.x;
  if (pair >= p.rows * pairsPerRow) { return; }
  let slot = pair / pairsPerRow;
  let d = (pair % pairsPerRow) * 2u;
  let row = indices[slot];
  let wordIdx = (row * p.dim + d) >> 1u;
  var word = weights[wordIdx];
  let g0 = grad[slot * p.dim + d];
  let mm0 = p.beta1 * m[slot * p.dim + d] + (1.0 - p.beta1) * g0;
  let vv0 = p.beta2 * v[slot * p.dim + d] + (1.0 - p.beta2) * g0 * g0;
  m[slot * p.dim + d] = mm0;
  v[slot * p.dim + d] = vv0;
  let w0 = bf16_low(word) * (1.0 - p.lr * p.wd) - p.lr * (mm0 / p.bc1) / (sqrt(vv0 / p.bc2) + p.eps);
  let g1 = grad[slot * p.dim + d + 1u];
  let mm1 = p.beta1 * m[slot * p.dim + d + 1u] + (1.0 - p.beta1) * g1;
  let vv1 = p.beta2 * v[slot * p.dim + d + 1u] + (1.0 - p.beta2) * g1 * g1;
  m[slot * p.dim + d + 1u] = mm1;
  v[slot * p.dim + d + 1u] = vv1;
  let w1 = bf16_high(word) * (1.0 - p.lr * p.wd) - p.lr * (mm1 / p.bc1) / (sqrt(vv1 / p.bc2) + p.eps);
  word = (word & 0xFFFF0000u) | pack_bf16(w0);
  word = (word & 0x0000FFFFu) | (pack_bf16(w1) << 16u);
  weights[wordIdx] = word;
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

const LINEAR_KERNELS = {
  scale: 'i', add: 'i', mul: 'i', silu: 'i', adamw: 'i',
  unpack_bf16: 'i', embed_bf16: 'i', embed_add_bf16: 'i', rope: 'i',
  silu_backward: 'i', norm_param_grad: 'd',
  rope_backward: 'i', scatter_rows_add_f32: 'i',
  scatter_rows_add_bf16: 'pair', adamw_bf16_sparse: 'pair', add_f32_into_bf16: 'i',
}
const ROW_KERNELS = new Set([
  'layernorm', 'softmax', 'cross_entropy',
  'layernorm_backward', 'softmax_backward', 'cross_entropy_backward',
])

class Kernels {
  constructor(backend) {
    this.backend = backend
    this.device = backend.device
    this.pipelines = new Map()
  }

  async _pipeline(name) {
    if (!this.pipelines.has(name)) {
      let code = WGSL[name]
      if (LINEAR_KERNELS[name]) {
        const sig = '@builtin(global_invocation_id) id: vec3<u32>'
        const needle = `let ${LINEAR_KERNELS[name]} = id.x;`
        if (code.includes(sig) && code.includes(needle)) {
          code = code
            .replace(sig, `${sig}, @builtin(num_workgroups) nw: vec3<u32>`)
            .replace(needle, `let ${LINEAR_KERNELS[name]} = id.x + id.y * (nw.x * 64u);`)
        }
      } else if (ROW_KERNELS.has(name)) {
        const sig = '@builtin(workgroup_id) wid: vec3<u32>,'
        const needle = 'let row = wid.x;'
        if (code.includes(sig) && code.includes(needle)) {
          code = code
            .replace(sig, `${sig} @builtin(num_workgroups) nw: vec3<u32>,`)
            .replace(needle, 'let row = wid.x + wid.y * nw.x;')
        }
      }
      const module = this.device.createShaderModule({ code, label: `crowdgpt-${name}` })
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

  u32Tensor(values, shape) {
    const arr = values instanceof Uint32Array ? values : Uint32Array.from(values)
    const buffer = this.device.createBuffer({
      size: Math.max(4, arr.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    this.device.queue.writeBuffer(buffer, 0, arr)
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

  async _prepareRun(name, entries) {
    const pipeline = await this._pipeline(name)
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: entries.map((entry, binding) => {
        const resource = entry.buffer ? { buffer: entry.buffer } : { buffer: entry }
        if (entry.offset) resource.offset = entry.offset
        return { binding, resource }
      }),
    })
    return { pipeline, bindGroup }
  }

  _submitPrepared(run, count) {
    const encoder = this.device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    pass.setPipeline(run.pipeline)
    pass.setBindGroup(0, run.bindGroup)
    pass.dispatchWorkgroups(count[0], count[1] || 1, count[2] || 1)
    pass.end()
    this.device.queue.submit([encoder.finish()])
  }

  async _run(name, entries, count) {
    this._submitPrepared(await this._prepareRun(name, entries), count)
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

  async readSlice(buffer, byteOffset, out) {
    const size = Math.max(4, out.byteLength)
    const staging = this.device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ })
    const encoder = this.device.createCommandEncoder()
    encoder.copyBufferToBuffer(buffer, byteOffset, staging, 0, size)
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
    await this._run('scale', [p, a, out], this._linearGroups(a.length))
    p.destroy()
    return out
  }

  async add(a, b) {
    if (a.length !== b.length) throw new Error('add shape mismatch')
    const out = this.empty(a.shape)
    const p = this._uniform([[0, 'u32', a.length]], 8)
    await this._run('add', [p, a, b, out], this._linearGroups(a.length))
    p.destroy()
    return out
  }

  async mul(a, b) {
    if (a.length !== b.length) throw new Error('mul shape mismatch')
    const out = this.empty(a.shape)
    const p = this._uniform([[0, 'u32', a.length]], 8)
    await this._run('mul', [p, a, b, out], this._linearGroups(a.length))
    p.destroy()
    return out
  }

  async silu(a) {
    const out = this.empty(a.shape)
    const p = this._uniform([[0, 'u32', a.length]], 8)
    await this._run('silu', [p, a, out], this._linearGroups(a.length))
    p.destroy()
    return out
  }

  async matmul(a, b, M, N, K, opts = {}) {
    const ta = opts.transposeA ? 1 : 0
    const tb = opts.transposeB ? 1 : 0
    const accum = opts.accumulate ? 1 : 0
    const out = opts.out || this.empty([M, N])
    const p = this._uniform([
      [0, 'u32', M], [4, 'u32', N], [8, 'u32', K], [12, 'u32', ta], [16, 'u32', tb], [20, 'u32', accum],
    ], 32)
    await this._run('matmul', [p, a, b, out], [Math.ceil(M / 64), Math.ceil(N / 64)])
    p.destroy()
    return out
  }

  copyInto(dst, dstElemOffset, src) {
    const size = src.length * 4
    const encoder = this.device.createCommandEncoder()
    encoder.copyBufferToBuffer(
      src.buffer, src.offset || 0,
      dst.buffer, (dst.offset || 0) + dstElemOffset * 4,
      size,
    )
    this.device.queue.submit([encoder.finish()])
  }

  async matmulBf16B(a, bPacked, M, N, K, opts = {}) {
    const ta = opts.transposeA ? 1 : 0
    const tb = opts.transposeB ? 1 : 0
    const out = this.empty([M, N])
    const p = this._uniform([
      [0, 'u32', M], [4, 'u32', N], [8, 'u32', K], [12, 'u32', ta], [16, 'u32', tb],
    ], 32)
    await this._run('matmul_bf16_b', [p, a, bPacked, out], [Math.ceil(M / 64), Math.ceil(N / 64)])
    p.destroy()
    return out
  }

  async layernorm(x, gamma, beta, rows, dim, eps = 1e-5) {
    const out = this.empty([rows, dim])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [12, 'f32', eps]], 16)
    await this._run('layernorm', [p, x, gamma, beta, out], this._rowGroups(rows))
    p.destroy()
    return out
  }

  async softmax(x, rows, cols) {
    const out = this.empty([rows, cols])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols]], 16)
    await this._run('softmax', [p, x, out], this._rowGroups(rows))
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
    await this._run('adamw', [p, weight, grad, first, second], this._linearGroups(weight.length))
    p.destroy()
  }

  async unpackBf16(source, length) {
    const out = this.empty([length])
    const p = this._uniform([[0, 'u32', length]], 8)
    await this._run('unpack_bf16', [p, source, out], this._linearGroups(length))
    p.destroy()
    return out
  }

  async embeddingBf16(ids, weights, tokens, dim) {
    const out = this.empty([tokens, dim])
    const p = this._uniform([[0, 'u32', tokens], [4, 'u32', dim]], 16)
    await this._run('embed_bf16', [p, ids, weights, out], this._linearGroups(tokens * dim))
    p.destroy()
    return out
  }

  async embeddingAddBf16(ids, weights, base, tokens, dim) {
    const out = this.empty([tokens, dim])
    const p = this._uniform([[0, 'u32', tokens], [4, 'u32', dim]], 16)
    await this._run('embed_add_bf16', [p, ids, weights, base, out], this._linearGroups(tokens * dim))
    p.destroy()
    return out
  }

  async rope(x, cos, sin, tokens, heads, seq, headDim) {
    const half = headDim / 2
    const out = this.empty(x.shape)
    const p = this._uniform([
      [0, 'u32', tokens], [4, 'u32', heads], [8, 'u32', headDim],
      [12, 'u32', half], [16, 'u32', seq],
    ], 32)
    await this._run('rope', [p, cos, sin, x, out], this._linearGroups(tokens * heads * half))
    p.destroy()
    return out
  }

  async attentionScores(q, k, batch, seq, nh, nkv, headDim, scale) {
    const out = this.empty([batch, nh, seq, seq])
    const p = this._uniform([
      [0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', nkv],
      [16, 'u32', nh / nkv], [20, 'u32', headDim], [24, 'f32', scale],
    ], 32)
    await this._run('attn_scores', [p, q, k, out], [Math.ceil(seq / 64), Math.ceil(seq / 64), batch * nh])
    p.destroy()
    return out
  }

  async attentionApply(probs, v, batch, seq, nh, nkv, headDim) {
    const out = this.empty([batch, seq, nh, headDim])
    const p = this._uniform([
      [0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', nkv],
      [16, 'u32', nh / nkv], [20, 'u32', headDim], [24, 'f32', 1],
    ], 32)
    await this._run('attn_apply', [p, probs, v, out], [Math.ceil(seq / 64), Math.ceil(headDim / 64), batch * nh])
    p.destroy()
    return out
  }

  async crossEntropy(logits, targets, rows, cols) {
    const out = this.empty([rows])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols]], 16)
    await this._run('cross_entropy', [p, logits, targets, out], this._rowGroups(rows))
    p.destroy()
    return out
  }

  async matmulBf16BNT(a, bPacked, M, N, K, opts = {}) {
    const ta = opts.transposeA ? 1 : 0
    const out = this.empty([M, N])
    const p = this._uniform([
      [0, 'u32', M], [4, 'u32', N], [8, 'u32', K], [12, 'u32', ta],
    ], 32)
    await this._run('matmul_bf16_b_nt', [p, a, bPacked, out], [Math.ceil(M / 64), Math.ceil(N / 64)])
    p.destroy()
    return out
  }

  async siluBackward(dy, x) {
    const out = this.empty(x.shape)
    const p = this._uniform([[0, 'u32', x.length]], 8)
    await this._run('silu_backward', [p, dy, x, out], this._linearGroups(x.length))
    p.destroy()
    return out
  }

  async layernormBackward(x, gamma, dy, rows, dim, eps = 1e-5) {
    const dx = this.empty([rows, dim])
    const stats = this.empty([rows, 2])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [12, 'f32', eps]], 16)
    await this._run('layernorm_backward', [p, x, gamma, dy, dx, stats], this._rowGroups(rows))
    p.destroy()
    return { dx, stats }
  }

  async normParamGrad(x, dy, stats, rows, dim) {
    const dgamma = this.empty([dim])
    const dbeta = this.empty([dim])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim]], 16)
    await this._run('norm_param_grad', [p, x, dy, stats, dgamma, dbeta], this._linearGroups(dim))
    p.destroy()
    return { dgamma, dbeta }
  }

  async softmaxBackward(probs, dprobs, rows, cols) {
    const out = this.empty([rows, cols])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols]], 16)
    await this._run('softmax_backward', [p, probs, dprobs, out], this._rowGroups(rows))
    p.destroy()
    return out
  }

  async crossEntropyBackward(logits, targets, rows, cols) {
    const out = this.empty([rows, cols])
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols]], 16)
    await this._run('cross_entropy_backward', [p, logits, targets, out], this._rowGroups(rows))
    p.destroy()
    return out
  }

  async ropeBackward(dy, cos, sin, tokens, heads, seq, headDim) {
    const half = headDim / 2
    const out = this.empty(dy.shape)
    const p = this._uniform([
      [0, 'u32', tokens], [4, 'u32', heads], [8, 'u32', headDim],
      [12, 'u32', half], [16, 'u32', seq],
    ], 32)
    await this._run('rope_backward', [p, cos, sin, dy, out], this._linearGroups(tokens * heads * half))
    p.destroy()
    return out
  }

  async attentionProbsBackward(datt, v, batch, seq, nh, nkv, headDim) {
    const out = this.empty([batch, nh, seq, seq])
    const p = this._uniform([
      [0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', nkv],
      [16, 'u32', nh / nkv], [20, 'u32', headDim],
    ], 32)
    await this._run('attn_probs_backward', [p, datt, v, out], [Math.ceil(seq / 64), Math.ceil(seq / 64), batch * nh])
    p.destroy()
    return out
  }

  async attentionQBackward(dscores, kr, batch, seq, nh, nkv, headDim, scale) {
    const out = this.empty([batch, seq, nh, headDim])
    const p = this._uniform([
      [0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', nkv],
      [16, 'u32', nh / nkv], [20, 'u32', headDim], [24, 'f32', scale],
    ], 32)
    await this._run('attn_apply', [p, dscores, kr, out], [Math.ceil(seq / 64), Math.ceil(headDim / 64), batch * nh])
    p.destroy()
    return out
  }

  async attentionKBackward(dscores, qr, batch, seq, nh, nkv, headDim, scale) {
    const out = this.empty([batch, seq, nkv, headDim])
    const p = this._uniform([
      [0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', nkv],
      [16, 'u32', nh / nkv], [20, 'u32', headDim], [24, 'f32', scale],
    ], 32)
    await this._run('attn_kv_backward', [p, dscores, qr, out], [Math.ceil(seq / 64), Math.ceil(headDim / 64), batch * nkv])
    p.destroy()
    return out
  }

  async attentionVBackward(datt, probs, batch, seq, nh, nkv, headDim) {
    const out = this.empty([batch, seq, nkv, headDim])
    const p = this._uniform([
      [0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', nkv],
      [16, 'u32', nh / nkv], [20, 'u32', headDim], [24, 'f32', 1],
    ], 32)
    await this._run('attn_kv_backward', [p, probs, datt, out], [Math.ceil(seq / 64), Math.ceil(headDim / 64), batch * nkv])
    p.destroy()
    return out
  }

  async scatterRowsAddF32(indices, values, target, rows, dim) {
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim]], 16)
    await this._run('scatter_rows_add_f32', [p, indices, values, target], this._linearGroups(rows * dim))
    p.destroy()
  }

  async scatterRowsAddBf16(indices, values, target, rows, dim) {
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim]], 16)
    await this._run('scatter_rows_add_bf16', [p, indices, values, target], this._linearGroups(rows * dim / 2))
    p.destroy()
  }

  emptyBf16(shape) {
    const length = shape.reduce((a, b) => a * b, 1)
    const buffer = this.device.createBuffer({
      size: Math.max(4, Math.ceil(length / 2) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    })
    return new GpuTensor(this, buffer, shape || [length])
  }

  _linearGroups(count, workgroupSize = 64) {
    const groups = Math.max(1, Math.ceil(count / workgroupSize))
    const x = Math.min(65535, groups)
    const y = Math.ceil(groups / x)
    return [x, y]
  }

  _rowGroups(rows) {
    const x = Math.min(65535, Math.max(1, rows))
    const y = Math.ceil(Math.max(1, rows) / x)
    return [x, y]
  }

  async packF32ToBf16(src) {
    const out = this.emptyBf16(src.shape)
    const p = this._uniform([[0, 'u32', src.length]], 8)
    await this._run('pack_f32_to_bf16', [p, src, out], this._linearGroups(Math.ceil(src.length / 2)))
    p.destroy()
    return out
  }

  async adamwBf16(weight, grad, first, second, opts = {}) {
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
      [32, 'f32', opts.gradScale ?? 1],
    ], 48)
    await this._run('adamw_bf16', [p, weight, grad, first, second], this._linearGroups(Math.ceil(weight.length / 2)))
    p.destroy()
  }

  // Sum of squares of a packed bf16 tensor, written as `groups` partial sums at out[outIndex..].
  async sumSquaresBf16(src, n, out, outIndex, groups = 64) {
    const p = this._uniform([[0, 'u32', n], [4, 'u32', outIndex]], 16)
    await this._run('sumsq_bf16', [p, src, out], [groups, 1, 1])
    p.destroy()
  }

  // acc (packed bf16) += src (f32), element by element, without an f32 copy of acc.
  async addF32IntoBf16(acc, src) {
    const p = this._uniform([[0, 'u32', src.length]], 8)
    await this._run('add_f32_into_bf16', [p, acc, src], this._linearGroups(Math.ceil(src.length / 2)))
    p.destroy()
  }

  async adamwBf16Sparse(weightTable, indices, grad, first, second, rows, dim, opts = {}) {
    if (dim % 2 !== 0) throw new Error('sparse bf16 AdamW requires an even row dimension')
    const lr = opts.lr ?? 1e-4
    const beta1 = opts.beta1 ?? 0.9
    const beta2 = opts.beta2 ?? 0.95
    const eps = opts.eps ?? 1e-8
    const wd = opts.weightDecay ?? 0.01
    const step = Math.max(1, Number(opts.step || 1))
    const p = this._uniform([
      [0, 'u32', rows], [4, 'u32', dim],
      [8, 'f32', lr], [12, 'f32', beta1], [16, 'f32', beta2],
      [20, 'f32', eps], [24, 'f32', wd],
      [28, 'f32', 1 - Math.pow(beta1, step)],
      [32, 'f32', 1 - Math.pow(beta2, step)],
    ], 48)
    const pairs = rows * (dim / 2)
    await this._run('adamw_bf16_sparse', [p, weightTable, indices, grad, first, second], this._linearGroups(pairs))
    p.destroy()
  }

  async selfTest() {
    const close = (got, want, tol = 1e-3) => got.length === want.length &&
      want.every((v, i) => Math.abs(got[i] - v) <= tol)
    const a = this.tensor(new Float32Array([1, 2, 3, 4, 5, 6]), [2, 3])
    const b = this.tensor(new Float32Array([7, 8, 9, 10, 11, 12]), [3, 2])
    const c = await this.matmul(a, b, 2, 2, 3)
    const got = await c.read()
    const want = [58, 64, 139, 154]
    const bPacked = this.tensorBf16(new Float32Array([7, 8, 9, 10, 11, 12]), [3, 2])
    const c2 = await this.matmulBf16B(a, bPacked, 2, 2, 3)
    const got2 = await c2.read()

    const unit = this.tensor(new Float32Array([1, 1, 1, 1]), [4])
    const zero = this.tensor(new Float32Array([0, 0, 0, 0]), [4])
    const ln = await this.layernorm(this.tensor(new Float32Array([1, 2, 3, 4]), [1, 4]), unit, zero, 1, 4)
    const gotLn = await ln.read()
    const sm = await this.softmax(this.tensor(new Float32Array([1, 2, 3]), [1, 3]), 1, 3)
    const gotSm = await sm.read()
    const silu = await this.silu(this.tensor(new Float32Array([0, 1, -1]), [3]))
    const gotSilu = await silu.read()
    const scaled = await this.scale(this.tensor(new Float32Array([1, 2, 3]), [3]), 2)
    const gotScale = await scaled.read()
    const added = await this.add(this.tensor(new Float32Array([1, 2]), [2]), this.tensor(new Float32Array([3, 4]), [2]))
    const gotAdd = await added.read()
    const mulled = await this.mul(this.tensor(new Float32Array([1, 2]), [2]), this.tensor(new Float32Array([3, 4]), [2]))
    const gotMul = await mulled.read()
    const w = this.tensor(new Float32Array([1, 2]), [2])
    const grad = this.tensor(new Float32Array([0.5, -0.5]), [2])
    const m = this.empty([2])
    const v = this.empty([2])
    await this.adamw(w, grad, m, v, { lr: 0.1, weightDecay: 0, eps: 1e-8, step: 1 })
    const gotW = await w.read()
    const gotM = await m.read()

    const tensors = [a, b, c, bPacked, c2, unit, zero, ln, sm, silu, scaled, added, mulled, w, grad, m, v]
    for (const t of tensors) t.destroy()
    return {
      matmul: close(got, want, 1e-4),
      matmulBf16: close(got2, want, 1e-4),
      layernorm: close(gotLn, [-1.341641, -0.447214, 0.447214, 1.341641]),
      softmax: close(gotSm, [0.090031, 0.244729, 0.665241]),
      silu: close(gotSilu, [0, 0.731059, -0.268941]),
      scale: close(gotScale, [2, 4, 6], 1e-4),
      add: close(gotAdd, [4, 6], 1e-4),
      mul: close(gotMul, [3, 8], 1e-4),
      adamw: close(gotW, [0.9, 2.1]) && close(gotM, [0.05, -0.05]),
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
