/* Crowd-v1.7 forward runtime (CrowdV17) for the browser trainer. */
{
const SHADERS = {
v17_rmsnorm: `
struct P { rows: u32, dim: u32, gridX: u32, pad: u32, eps: f32, p2: f32, p3: f32, p4: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.dim;
  var s = 0.0;
  for (var i = tid; i < p.dim; i = i + 256u) { let v = x[base + i]; s = s + v * v; }
  scratch[tid] = s;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { scratch[tid] = scratch[tid] + scratch[tid + st]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(scratch[0] / f32(p.dim) + p.eps);
  for (var i = tid; i < p.dim; i = i + 256u) { out[base + i] = x[base + i] * inv * gamma[i]; }
}`,
v17_l2norm: `
struct P { rows: u32, dim: u32, gridX: u32, pad: u32, eps: f32, p2: f32, p3: f32, p4: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> scratch: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.dim;
  var s = 0.0;
  for (var i = tid; i < p.dim; i = i + 128u) { let v = x[base + i]; s = s + v * v; }
  scratch[tid] = s;
  workgroupBarrier();
  for (var st = 64u; st > 0u; st = st >> 1u) {
    if (tid < st) { scratch[tid] = scratch[tid] + scratch[tid + st]; }
    workgroupBarrier();
  }
  let inv = 1.0 / max(sqrt(scratch[0]), p.eps);
  for (var i = tid; i < p.dim; i = i + 128u) { out[base + i] = x[base + i] * inv; }
}`,
v17_rope_f: `
struct P { n: u32, gridX: u32, heads: u32, half: u32, hd: u32, seq: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> cosv: array<f32>;
@group(0) @binding(2) var<storage, read> sinv: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  let d = i % p.half;
  let h = (i / p.half) % p.heads;
  let tok = i / (p.half * p.heads);
  let pos = tok % p.seq;
  let base = (tok * p.heads + h) * p.hd;
  let c = cosv[pos * p.half + d];
  let s = sinv[pos * p.half + d];
  let a = x[base + 2u * d];
  let b = x[base + 2u * d + 1u];
  out[base + 2u * d] = a * c - b * s;
  out[base + 2u * d + 1u] = a * s + b * c;
}`,
v17_slice: `
struct P { n: u32, srcOff: u32, gridX: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  out[i] = src[p.srcOff + i];
}`,
v17_film: `
struct P { n: u32, gridX: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> base: array<f32>;
@group(0) @binding(2) var<storage, read> film: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  out[i] = base[i] * (1.0 + film[i]);
}`,
v17_vres_mix: `
struct P { n: u32, gridX: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x0: array<f32>;
@group(0) @binding(2) var<storage, read> x1: array<f32>;
@group(0) @binding(3) var<storage, read> alpha: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  let lam = 1.0 / (1.0 + exp(-alpha[0]));
  out[i] = (1.0 - lam) * x0[i] + lam * x1[i];
}`,
v17_vres_grad: `
struct P { n: u32, gridX: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> dv: array<f32>;
@group(0) @binding(2) var<storage, read> alpha: array<f32>;
@group(0) @binding(3) var<storage, read_write> d0: array<f32>;
@group(0) @binding(4) var<storage, read_write> d1: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  let lam = 1.0 / (1.0 + exp(-alpha[0]));
  d0[i] = (1.0 - lam) * dv[i];
  d1[i] = lam * dv[i];
}`,
v17_vres_alpha_grad: `
struct P { n: u32, p1: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> dv: array<f32>;
@group(0) @binding(2) var<storage, read> v0: array<f32>;
@group(0) @binding(3) var<storage, read> v0p: array<f32>;
@group(0) @binding(4) var<storage, read> alpha: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var s = 0.0;
  for (var i = tid; i < p.n; i = i + 256u) { s = s + dv[i] * (v0[i] - v0p[i]); }
  sh[tid] = s;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let lam = 1.0 / (1.0 + exp(-alpha[0]));
    out[0] = sh[0] * lam * (1.0 - lam);
  }
}`,
v17_softmax_ip: `
struct P { rows: u32, cols: u32, gridX: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> buf: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.cols;
  var v0 = 0.0; var v1 = 0.0; var v2 = 0.0; var v3 = 0.0;
  var v4 = 0.0; var v5 = 0.0; var v6 = 0.0; var v7 = 0.0;
  var v8 = 0.0; var v9 = 0.0; var v10 = 0.0; var v11 = 0.0;
  var v12 = 0.0; var v13 = 0.0; var v14 = 0.0; var v15 = 0.0;
  var mx = -3.402823e38;
  if (tid < p.cols) { v0 = buf[base + tid]; mx = max(mx, v0); }
  if (tid + 256u < p.cols) { v1 = buf[base + tid + 256u]; mx = max(mx, v1); }
  if (tid + 512u < p.cols) { v2 = buf[base + tid + 512u]; mx = max(mx, v2); }
  if (tid + 768u < p.cols) { v3 = buf[base + tid + 768u]; mx = max(mx, v3); }
  if (tid + 1024u < p.cols) { v4 = buf[base + tid + 1024u]; mx = max(mx, v4); }
  if (tid + 1280u < p.cols) { v5 = buf[base + tid + 1280u]; mx = max(mx, v5); }
  if (tid + 1536u < p.cols) { v6 = buf[base + tid + 1536u]; mx = max(mx, v6); }
  if (tid + 1792u < p.cols) { v7 = buf[base + tid + 1792u]; mx = max(mx, v7); }
  if (tid + 2048u < p.cols) { v8 = buf[base + tid + 2048u]; mx = max(mx, v8); }
  if (tid + 2304u < p.cols) { v9 = buf[base + tid + 2304u]; mx = max(mx, v9); }
  if (tid + 2560u < p.cols) { v10 = buf[base + tid + 2560u]; mx = max(mx, v10); }
  if (tid + 2816u < p.cols) { v11 = buf[base + tid + 2816u]; mx = max(mx, v11); }
  if (tid + 3072u < p.cols) { v12 = buf[base + tid + 3072u]; mx = max(mx, v12); }
  if (tid + 3328u < p.cols) { v13 = buf[base + tid + 3328u]; mx = max(mx, v13); }
  if (tid + 3584u < p.cols) { v14 = buf[base + tid + 3584u]; mx = max(mx, v14); }
  if (tid + 3840u < p.cols) { v15 = buf[base + tid + 3840u]; mx = max(mx, v15); }
  sh[tid] = mx;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = max(sh[tid], sh[tid + st]); }
    workgroupBarrier();
  }
  let rowMax = sh[0];
  workgroupBarrier();
  var e0 = 0.0; var e1 = 0.0; var e2 = 0.0; var e3 = 0.0;
  var e4 = 0.0; var e5 = 0.0; var e6 = 0.0; var e7 = 0.0;
  var e8 = 0.0; var e9 = 0.0; var e10 = 0.0; var e11 = 0.0;
  var e12 = 0.0; var e13 = 0.0; var e14 = 0.0; var e15 = 0.0;
  var sum = 0.0;
  if (tid < p.cols) { e0 = exp(v0 - rowMax); sum = sum + e0; }
  if (tid + 256u < p.cols) { e1 = exp(v1 - rowMax); sum = sum + e1; }
  if (tid + 512u < p.cols) { e2 = exp(v2 - rowMax); sum = sum + e2; }
  if (tid + 768u < p.cols) { e3 = exp(v3 - rowMax); sum = sum + e3; }
  if (tid + 1024u < p.cols) { e4 = exp(v4 - rowMax); sum = sum + e4; }
  if (tid + 1280u < p.cols) { e5 = exp(v5 - rowMax); sum = sum + e5; }
  if (tid + 1536u < p.cols) { e6 = exp(v6 - rowMax); sum = sum + e6; }
  if (tid + 1792u < p.cols) { e7 = exp(v7 - rowMax); sum = sum + e7; }
  if (tid + 2048u < p.cols) { e8 = exp(v8 - rowMax); sum = sum + e8; }
  if (tid + 2304u < p.cols) { e9 = exp(v9 - rowMax); sum = sum + e9; }
  if (tid + 2560u < p.cols) { e10 = exp(v10 - rowMax); sum = sum + e10; }
  if (tid + 2816u < p.cols) { e11 = exp(v11 - rowMax); sum = sum + e11; }
  if (tid + 3072u < p.cols) { e12 = exp(v12 - rowMax); sum = sum + e12; }
  if (tid + 3328u < p.cols) { e13 = exp(v13 - rowMax); sum = sum + e13; }
  if (tid + 3584u < p.cols) { e14 = exp(v14 - rowMax); sum = sum + e14; }
  if (tid + 3840u < p.cols) { e15 = exp(v15 - rowMax); sum = sum + e15; }
  sh[tid] = sum;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  let inv = 1.0 / sh[0];
  if (tid < p.cols) { buf[base + tid] = e0 * inv; }
  if (tid + 256u < p.cols) { buf[base + tid + 256u] = e1 * inv; }
  if (tid + 512u < p.cols) { buf[base + tid + 512u] = e2 * inv; }
  if (tid + 768u < p.cols) { buf[base + tid + 768u] = e3 * inv; }
  if (tid + 1024u < p.cols) { buf[base + tid + 1024u] = e4 * inv; }
  if (tid + 1280u < p.cols) { buf[base + tid + 1280u] = e5 * inv; }
  if (tid + 1536u < p.cols) { buf[base + tid + 1536u] = e6 * inv; }
  if (tid + 1792u < p.cols) { buf[base + tid + 1792u] = e7 * inv; }
  if (tid + 2048u < p.cols) { buf[base + tid + 2048u] = e8 * inv; }
  if (tid + 2304u < p.cols) { buf[base + tid + 2304u] = e9 * inv; }
  if (tid + 2560u < p.cols) { buf[base + tid + 2560u] = e10 * inv; }
  if (tid + 2816u < p.cols) { buf[base + tid + 2816u] = e11 * inv; }
  if (tid + 3072u < p.cols) { buf[base + tid + 3072u] = e12 * inv; }
  if (tid + 3328u < p.cols) { buf[base + tid + 3328u] = e13 * inv; }
  if (tid + 3584u < p.cols) { buf[base + tid + 3584u] = e14 * inv; }
  if (tid + 3840u < p.cols) { buf[base + tid + 3840u] = e15 * inv; }
}`,
v17_softmax_b_ip: `
struct P { rows: u32, cols: u32, gridX: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> probs: array<f32>;
@group(0) @binding(2) var<storage, read_write> dprobs: array<f32>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  let base = row * p.cols;
  var p0 = 0.0; var p1 = 0.0; var p2 = 0.0; var p3 = 0.0;
  var p4 = 0.0; var p5 = 0.0; var p6 = 0.0; var p7 = 0.0;
  var p8 = 0.0; var p9 = 0.0; var p10 = 0.0; var p11 = 0.0;
  var p12 = 0.0; var p13 = 0.0; var p14 = 0.0; var p15 = 0.0;
  var d0 = 0.0; var d1 = 0.0; var d2 = 0.0; var d3 = 0.0;
  var d4 = 0.0; var d5 = 0.0; var d6 = 0.0; var d7 = 0.0;
  var d8 = 0.0; var d9 = 0.0; var d10 = 0.0; var d11 = 0.0;
  var d12 = 0.0; var d13 = 0.0; var d14 = 0.0; var d15 = 0.0;
  var acc = 0.0;
  if (tid < p.cols) { p0 = probs[base + tid]; d0 = dprobs[base + tid]; acc = acc + p0 * d0; }
  if (tid + 256u < p.cols) { p1 = probs[base + tid + 256u]; d1 = dprobs[base + tid + 256u]; acc = acc + p1 * d1; }
  if (tid + 512u < p.cols) { p2 = probs[base + tid + 512u]; d2 = dprobs[base + tid + 512u]; acc = acc + p2 * d2; }
  if (tid + 768u < p.cols) { p3 = probs[base + tid + 768u]; d3 = dprobs[base + tid + 768u]; acc = acc + p3 * d3; }
  if (tid + 1024u < p.cols) { p4 = probs[base + tid + 1024u]; d4 = dprobs[base + tid + 1024u]; acc = acc + p4 * d4; }
  if (tid + 1280u < p.cols) { p5 = probs[base + tid + 1280u]; d5 = dprobs[base + tid + 1280u]; acc = acc + p5 * d5; }
  if (tid + 1536u < p.cols) { p6 = probs[base + tid + 1536u]; d6 = dprobs[base + tid + 1536u]; acc = acc + p6 * d6; }
  if (tid + 1792u < p.cols) { p7 = probs[base + tid + 1792u]; d7 = dprobs[base + tid + 1792u]; acc = acc + p7 * d7; }
  if (tid + 2048u < p.cols) { p8 = probs[base + tid + 2048u]; d8 = dprobs[base + tid + 2048u]; acc = acc + p8 * d8; }
  if (tid + 2304u < p.cols) { p9 = probs[base + tid + 2304u]; d9 = dprobs[base + tid + 2304u]; acc = acc + p9 * d9; }
  if (tid + 2560u < p.cols) { p10 = probs[base + tid + 2560u]; d10 = dprobs[base + tid + 2560u]; acc = acc + p10 * d10; }
  if (tid + 2816u < p.cols) { p11 = probs[base + tid + 2816u]; d11 = dprobs[base + tid + 2816u]; acc = acc + p11 * d11; }
  if (tid + 3072u < p.cols) { p12 = probs[base + tid + 3072u]; d12 = dprobs[base + tid + 3072u]; acc = acc + p12 * d12; }
  if (tid + 3328u < p.cols) { p13 = probs[base + tid + 3328u]; d13 = dprobs[base + tid + 3328u]; acc = acc + p13 * d13; }
  if (tid + 3584u < p.cols) { p14 = probs[base + tid + 3584u]; d14 = dprobs[base + tid + 3584u]; acc = acc + p14 * d14; }
  if (tid + 3840u < p.cols) { p15 = probs[base + tid + 3840u]; d15 = dprobs[base + tid + 3840u]; acc = acc + p15 * d15; }
  sh[tid] = acc;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; }
    workgroupBarrier();
  }
  let dot = sh[0];
  if (tid < p.cols) { dprobs[base + tid] = p0 * (d0 - dot); }
  if (tid + 256u < p.cols) { dprobs[base + tid + 256u] = p1 * (d1 - dot); }
  if (tid + 512u < p.cols) { dprobs[base + tid + 512u] = p2 * (d2 - dot); }
  if (tid + 768u < p.cols) { dprobs[base + tid + 768u] = p3 * (d3 - dot); }
  if (tid + 1024u < p.cols) { dprobs[base + tid + 1024u] = p4 * (d4 - dot); }
  if (tid + 1280u < p.cols) { dprobs[base + tid + 1280u] = p5 * (d5 - dot); }
  if (tid + 1536u < p.cols) { dprobs[base + tid + 1536u] = p6 * (d6 - dot); }
  if (tid + 1792u < p.cols) { dprobs[base + tid + 1792u] = p7 * (d7 - dot); }
  if (tid + 2048u < p.cols) { dprobs[base + tid + 2048u] = p8 * (d8 - dot); }
  if (tid + 2304u < p.cols) { dprobs[base + tid + 2304u] = p9 * (d9 - dot); }
  if (tid + 2560u < p.cols) { dprobs[base + tid + 2560u] = p10 * (d10 - dot); }
  if (tid + 2816u < p.cols) { dprobs[base + tid + 2816u] = p11 * (d11 - dot); }
  if (tid + 3072u < p.cols) { dprobs[base + tid + 3072u] = p12 * (d12 - dot); }
  if (tid + 3328u < p.cols) { dprobs[base + tid + 3328u] = p13 * (d13 - dot); }
  if (tid + 3584u < p.cols) { dprobs[base + tid + 3584u] = p14 * (d14 - dot); }
  if (tid + 3840u < p.cols) { dprobs[base + tid + 3840u] = p15 * (d15 - dot); }
}`,
v17_bias: `
struct P { n: u32, gridX: u32, dim: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  out[i] = x[i] + bias[i % p.dim];
}`,
v17_concat: `
struct P { n: u32, gridX: u32, dim: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  let row = i / (2u * p.dim);
  let col = i % (2u * p.dim);
  if (col < p.dim) { out[i] = a[row * p.dim + col]; }
  else { out[i] = b[row * p.dim + (col - p.dim)]; }
}`,
v17_cez: `
struct P { rows: u32, cols: u32, gridX: u32, zWeight: f32, p4: f32, p5: f32, p6: f32, p7: f32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
var<workgroup> scratch: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x + wid.y * p.gridX;
  if (row >= p.rows) { return; }
  let tid = lid.x;
  var mx = -3.402823e38;
  for (var i = tid; i < p.cols; i = i + 256u) { mx = max(mx, logits[row * p.cols + i]); }
  scratch[tid] = mx;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { scratch[tid] = max(scratch[tid], scratch[tid + st]); }
    workgroupBarrier();
  }
  let rowMax = scratch[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var i = tid; i < p.cols; i = i + 256u) { sum = sum + exp(logits[row * p.cols + i] - rowMax); }
  scratch[tid] = sum;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st = st >> 1u) {
    if (tid < st) { scratch[tid] = scratch[tid] + scratch[tid + st]; }
    workgroupBarrier();
  }
  if (tid == 0u) {
    let logZ = rowMax + log(scratch[0]);
    let tgt = targets[row];
    var loss = 0.0;
    if (tgt != 0xFFFFFFFFu) { loss = logZ - logits[row * p.cols + tgt] + p.zWeight * logZ * logZ; }
    out[row] = loss;
  }
}`,
v17_dec_pack: `
struct P { n: u32, gridX: u32, p2: u32, p3: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> alphaArr: array<f32>;
@group(0) @binding(2) var<storage, read> betaArr: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let i = (wid.x * 64u + lid.x) + wid.y * (p.gridX * 64u);
  if (i >= p.n) { return; }
  let a = alphaArr[i];
  let br = betaArr[i];
  let logSig = min(a, 0.0) - log(1.0 + exp(-abs(a)));
  let g = clamp(logSig, -8.0, 0.0);
  let decay = exp(g);
  let bt = 1.0 / (1.0 + exp(-br));
  let sigA = 1.0 / (1.0 + exp(-a));
  var dDa = 0.0;
  if (logSig > -8.0 && logSig < 0.0) { dDa = decay * (1.0 - sigA); }
  out[i] = decay;
  out[p.n + i] = bt;
  out[2u * p.n + i] = dDa;
}`,
v17_delta_f_shared: `
struct P { batch: u32, seq: u32, nh: u32, hd: u32, inner: u32, decStride: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> decPack: array<f32>;
@group(0) @binding(5) var<storage, read_write> out: array<f32>;
var<workgroup> mat: array<f32, 9312>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let c = lid.x;
  if (c >= p.hd) { return; }
  let stride = p.hd + 1u;
  let b = wid.x / p.nh;
  let h = wid.x % p.nh;
  for (var r = 0u; r < p.hd; r = r + 1u) { mat[r * stride + c] = 0.0; }
  for (var t = 0u; t < p.seq; t = t + 1u) {
    let tok = b * p.seq + t;
    let hi = tok * p.nh + h;
    let decay = decPack[hi];
    let bt = decPack[p.decStride + hi];
    let qb = tok * p.inner + h * p.hd;
    var pred = 0.0;
    for (var r = 0u; r < p.hd; r = r + 1u) {
      pred = pred + k[qb + r] * mat[r * stride + c];
    }
    let err = bt * (v[qb + c] - decay * pred);
    var acc = 0.0;
    for (var r = 0u; r < p.hd; r = r + 1u) {
      let idx = r * stride + c;
      let ns = decay * mat[idx] + k[qb + r] * err;
      mat[idx] = ns;
      acc = acc + q[qb + r] * ns;
    }
    out[qb + c] = acc;
  }
}`,
v17_delta_f: `
struct P { batch: u32, seq: u32, nh: u32, hd: u32, inner: u32, decStride: u32, p6: u32, p7: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> decPack: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read_write> ckptOut: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let c = lid.x;
  if (c >= p.hd) { return; }
  let b = wid.x / p.nh;
  let h = wid.x % p.nh;
  let baseState = wid.x * p.hd * p.hd;
  for (var t = 0u; t < p.seq; t = t + 1u) {
    if (p.p7 != 0u && (t % p.p6) == 0u) {
      let nChunks = (p.seq + p.p6 - 1u) / p.p6;
      let ck = t / p.p6;
      let baseCk = wid.x * nChunks * p.hd * p.hd + ck * p.hd * p.hd;
      for (var r = 0u; r < p.hd; r = r + 1u) {
        ckptOut[baseCk + r * p.hd + c] = state[baseState + r * p.hd + c];
      }
    }
    let tok = b * p.seq + t;
    let hi = tok * p.nh + h;
    let decay = decPack[hi];
    let bt = decPack[p.decStride + hi];
    let qb = tok * p.inner + h * p.hd;
    let vb = qb + c;
    var pred = 0.0;
    for (var r = 0u; r < p.hd; r = r + 1u) {
      pred = pred + k[qb + r] * state[baseState + r * p.hd + c];
    }
    let err = bt * (v[vb] - decay * pred);
    var acc = 0.0;
    for (var r = 0u; r < p.hd; r = r + 1u) {
      let idx = baseState + r * p.hd + c;
      let ns = decay * state[idx] + k[qb + r] * err;
      state[idx] = ns;
      acc = acc + q[qb + r] * ns;
    }
    out[vb] = acc;
  }
}`,
v17_delta_f_chunk: `
struct P {
  batch: u32, seq: u32, nh: u32, hd: u32, inner: u32,
  decStride: u32, chunk: u32, capture: u32, cIndex: u32,
  p9: u32, p10: u32, p11: u32
};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read> decPack: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read_write> ckptOut: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let c = lid.x;
  if (c >= p.hd) { return; }
  let cstart = p.cIndex * p.chunk;
  if (cstart >= p.seq) { return; }
  let b = wid.x / p.nh;
  let h = wid.x % p.nh;
  let baseState = wid.x * p.hd * p.hd;
  if (p.capture != 0u) {
    let nChunks = (p.seq + p.chunk - 1u) / p.chunk;
    let baseCk = wid.x * nChunks * p.hd * p.hd + p.cIndex * p.hd * p.hd;
    for (var r = 0u; r < p.hd; r = r + 1u) {
      ckptOut[baseCk + r * p.hd + c] = state[baseState + r * p.hd + c];
    }
  }
  let clen = min(p.chunk, p.seq - cstart);
  for (var lt = 0u; lt < clen; lt = lt + 1u) {
    let t = cstart + lt;
    let tok = b * p.seq + t;
    let hi = tok * p.nh + h;
    let decay = decPack[hi];
    let bt = decPack[p.decStride + hi];
    let qb = tok * p.inner + h * p.hd;
    let vb = qb + c;
    var pred = 0.0;
    for (var r = 0u; r < p.hd; r = r + 1u) {
      pred = pred + k[qb + r] * state[baseState + r * p.hd + c];
    }
    let err = bt * (v[vb] - decay * pred);
    var acc = 0.0;
    for (var r = 0u; r < p.hd; r = r + 1u) {
      let idx = baseState + r * p.hd + c;
      let ns = decay * state[idx] + k[qb + r] * err;
      state[idx] = ns;
      acc = acc + q[qb + r] * ns;
    }
    out[vb] = acc;
  }
}`,
}

const K = window.CrowdGPTWebGPUKernels.Kernels
const linearGrid = (n, threads) => {
  const groups = Math.ceil(n / threads)
  const x = Math.min(65535, Math.max(1, groups))
  return [x, Math.ceil(groups / x)]
}
const rowGrid = (rows) => {
  const x = Math.min(65535, Math.max(1, rows))
  return [x, Math.ceil(rows / x)]
}
if (K && !K.prototype._v17Patched) {
  const origPipeline = K.prototype._pipeline
  K.prototype._pipeline = async function(name) {
    if (this.pipelines.has(name)) return this.pipelines.get(name)
    const code = SHADERS[name]
    if (!code) return origPipeline.call(this, name)
    const module = this.device.createShaderModule({ code, label: `crowdgpt-${name}` })
    const pipeline = await this.device.createComputePipelineAsync({
      layout: 'auto', compute: { module, entryPoint: 'main' }, label: `crowdgpt-${name}`,
    })
    this.pipelines.set(name, pipeline)
    return pipeline
  }
  K.prototype.v17RmsNorm = async function(x, gamma, rows, dim, eps = 1e-6) {
    const out = this.empty([rows, dim])
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [8, 'u32', g[0]], [12, 'u32', 0], [16, 'f32', eps], [20, 'f32', 0], [24, 'f32', 0], [28, 'f32', 0]], 32)
    await this._run('v17_rmsnorm', [p, x, gamma, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17L2Norm = async function(x, rows, dim, eps = 1e-6) {
    const out = this.empty([rows, dim])
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', dim], [8, 'u32', g[0]], [12, 'u32', 0], [16, 'f32', eps], [20, 'f32', 0], [24, 'f32', 0], [28, 'f32', 0]], 32)
    await this._run('v17_l2norm', [p, x, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17Rope = async function(x, cos, sin, tokens, heads, seq, hd) {
    const out = this.empty(x.shape)
    const half = hd / 2
    const n = tokens * heads * half
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', heads], [12, 'u32', half], [16, 'u32', hd], [20, 'u32', seq], [24, 'u32', 0], [28, 'u32', 0]], 32)
    await this._run('v17_rope_f', [p, cos, sin, x, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17SliceF32 = async function(src, srcOffset, n) {
    const out = this.empty([n])
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', srcOffset], [8, 'u32', g[0]], [12, 'u32', 0]], 16)
    await this._run('v17_slice', [p, src, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17VResMix = async function(x0, x1, alpha, n) {
    const out = this.empty(x0.shape)
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_vres_mix', [p, x0, x1, alpha, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17VResGrad = async function(dv, alpha, n) {
    const d0 = this.empty(dv.shape)
    const d1 = this.empty(dv.shape)
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_vres_grad', [p, dv, alpha, d0, d1], g)
    p.destroy()
    return { d0, d1 }
  }
  K.prototype.v17VResAlphaGrad = async function(dv, v0, v0p, alpha, n) {
    const out = this.empty([1])
    const p = this._uniform([[0, 'u32', n], [4, 'u32', 0], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_vres_alpha_grad', [p, dv, v0, v0p, alpha, out], [1])
    p.destroy()
    return out
  }
  K.prototype.v17SoftmaxInPlace = async function(buf, rows, cols) {
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols], [8, 'u32', g[0]], [12, 'u32', 0]], 16)
    await this._run('v17_softmax_ip', [p, buf], g)
    p.destroy()
    return buf
  }
  K.prototype.v17SoftmaxBackwardInPlace = async function(probs, dprobs, rows, cols) {
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols], [8, 'u32', g[0]], [12, 'u32', 0]], 16)
    await this._run('v17_softmax_b_ip', [p, probs, dprobs], g)
    p.destroy()
    return dprobs
  }
  K.prototype.v17FilmApply = async function(base, film, n) {
    const out = this.empty([n])
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_film', [p, base, film, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17Bias = async function(x, bias, rows, dim) {
    const out = this.empty(x.shape)
    const n = rows * dim
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', dim], [12, 'u32', 0]], 16)
    await this._run('v17_bias', [p, x, bias, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17Concat = async function(a, b, rows, dim) {
    const out = this.empty([rows, 2 * dim])
    const n = rows * 2 * dim
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', dim], [12, 'u32', 0]], 16)
    await this._run('v17_concat', [p, a, b, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17Cez = async function(logits, targets, rows, cols, zWeight = 0) {
    const out = this.empty([rows])
    const g = rowGrid(rows)
    const p = this._uniform([[0, 'u32', rows], [4, 'u32', cols], [8, 'u32', g[0]], [12, 'f32', zWeight], [16, 'f32', 0], [20, 'f32', 0], [24, 'f32', 0], [28, 'f32', 0]], 32)
    await this._run('v17_cez', [p, logits, targets, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17DecPack = async function(alpha, beta, n) {
    const out = this.empty([3 * n])
    const g = linearGrid(n, 64)
    const p = this._uniform([[0, 'u32', n], [4, 'u32', g[0]], [8, 'u32', 0], [12, 'u32', 0]], 16)
    await this._run('v17_dec_pack', [p, alpha, beta, out], g)
    p.destroy()
    return out
  }
  K.prototype.v17DeltaNet = async function(qn, kn, v, alpha, beta, batch, seq, nh, hd, captureChunk = 0) {
    const tokens = batch * seq
    const inner = nh * hd
    const out = this.empty([tokens, inner])
    const decStride = tokens * nh
    const decPack = await this.v17DecPack(alpha, beta, decStride)
    const capture = captureChunk > 0
    const nChunks = capture ? Math.ceil(seq / captureChunk) : 0
    const ckpts = capture ? this.empty([batch * nh * nChunks * hd * hd]) : null
    const p = this._uniform([[0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', hd],
      [16, 'u32', inner], [20, 'u32', decStride], [24, 'u32', capture ? captureChunk : 0],
      [28, 'u32', capture ? 1 : 0]], 32)
    const sharedBytes = Number(this.device?.limits?.maxComputeWorkgroupStorageSize || 0)
    if (!capture && window.__v17UseShared === true && hd <= 96 && sharedBytes >= 37248) {
      await this._run('v17_delta_f_shared', [p, qn, kn, v, decPack, out], [batch * nh, 1, 1])
    } else {
      const state = this.tensor(new Float32Array(batch * nh * hd * hd), [batch * nh, hd, hd])
      const ckptOut = ckpts || this.empty([1])
      await this._run('v17_delta_f', [p, qn, kn, v, decPack, state, out, ckptOut], [batch * nh, 1, 1])
      state.destroy()
      if (!ckpts) ckptOut.destroy()
    }
    p.destroy()
    decPack.destroy()
    if (ckpts) out._ckpts = ckpts
    return out
  }
  K.prototype.v17DeltaNetChunked = async function(qn, kn, v, alpha, beta, batch, seq, nh, hd, chunkSize = 256, capture = true) {
    const tokens = batch * seq
    const inner = nh * hd
    const out = this.empty([tokens, inner])
    const decStride = tokens * nh
    const decPack = await this.v17DecPack(alpha, beta, decStride)
    const chunk = Math.max(1, Math.min(seq, Math.floor(chunkSize || 256)))
    const nChunks = Math.ceil(seq / chunk)
    const state = this.tensor(new Float32Array(batch * nh * hd * hd), [batch * nh * hd * hd])
    const ckpts = capture ? this.empty([batch * nh * nChunks * hd * hd]) : null
    const ckptOut = ckpts || this.empty([1])
    const p = this._uniform([[0, 'u32', batch], [4, 'u32', seq], [8, 'u32', nh], [12, 'u32', hd],
      [16, 'u32', inner], [20, 'u32', decStride], [24, 'u32', chunk], [28, 'u32', capture ? 1 : 0],
      [32, 'u32', 0], [36, 'u32', 0], [40, 'u32', 0], [44, 'u32', 0]], 48)
    const u32 = new Uint32Array(12)
    u32[0] = batch; u32[1] = seq; u32[2] = nh; u32[3] = hd
    u32[4] = inner; u32[5] = decStride; u32[6] = chunk; u32[7] = capture ? 1 : 0
    const run = await this._prepareRun('v17_delta_f_chunk', [p, qn, kn, v, decPack, state, out, ckptOut])
    for (let ci = 0; ci < nChunks; ci++) {
      u32[8] = ci
      this.device.queue.writeBuffer(p, 0, u32)
      this._submitPrepared(run, [batch * nh, 1, 1])
    }
    p.destroy()
    state.destroy()
    decPack.destroy()
    if (!ckpts) ckptOut.destroy()
    else out._ckpts = ckpts
    return out
  }
  K.prototype._v17Patched = true
}

let normCpuCache = new WeakMap()
function rawF32(kernels, store, name, length) {
  let m = normCpuCache.get(store)
  if (!m) { m = new Map(); normCpuCache.set(store, m) }
  if (m.has(name)) return m.get(name)
  return null
}
async function readBf16Values(kernels, store, name, shape) {
  const view = store.viewModel(name)
  const len = shape.reduce((a, b) => a * b, 1)
  const f32 = await kernels.unpackBf16(view, len)
  const arr = await f32.read()
  f32.destroy()
  return arr
}
async function vecF32(kernels, store, name, length) {
  const F = window.CrowdGPTWebGPUForward
  if (F && typeof F.normF32 === 'function') return F.normF32(kernels, store, name, length)
  let m = normCpuCache.get(store)
  if (!m) { m = new Map(); normCpuCache.set(store, m) }
  if (!m.has(name)) {
    const packed = store.viewModel(name)
    const tensor = await kernels.unpackBf16(packed, length)
    m.set(name, tensor)
  }
  return m.get(name)
}
async function scalarBf16(kernels, store, name) {
  const a = await readBf16Values(kernels, store, name, [1])
  return a[0]
}
function ropeTablesV17(kernels, hd, seq, base = 50000) {
  const half = hd / 2
  const c = new Float32Array(seq * half), s = new Float32Array(seq * half)
  for (let t = 0; t < seq; t++) for (let i = 0; i < half; i++) {
    const ang = t / Math.pow(base, (2 * i) / hd)
    c[t * half + i] = Math.cos(ang); s[t * half + i] = Math.sin(ang)
  }
  return [kernels.tensor(c, [seq, half]), kernels.tensor(s, [seq, half])]
}
function engramHashes(ids, buckets) {
  const n = ids.length
  const h2 = new Uint32Array(n), h3 = new Uint32Array(n), B = BigInt(buckets)
  for (let i = 0; i < n; i++) {
    const cur = BigInt(ids[i] >>> 0)
    const p1 = i > 0 ? BigInt(ids[i - 1] >>> 0) : 0n
    const p2 = i > 1 ? BigInt(ids[i - 2] >>> 0) : 0n
    const x2 = (cur * 1000003n) ^ (p1 * 2654435761n)
    const x3 = x2 ^ (p2 * 1597334677n)
    h2[i] = Number(((x2 % B) + B) % B)
    h3[i] = Number(((x3 % B) + B) % B)
  }
  return [h2, h3]
}
async function normGamma(kernels, store, name, dim) {
  const F = window.CrowdGPTWebGPUForward
  return F.normF32(kernels, store, name, dim)
}
async function loopFilmGamma(kernels, store, normName, filmName, lp, dim, maxLoops) {
  if (kernels.v17FilmApply) {
    const gamma = await vecF32(kernels, store, normName, dim)
    const film = await vecF32(kernels, store, filmName, maxLoops * dim)
    const elemOff = lp * dim
    const view = (elemOff * 4) % 256 === 0
      ? kernels.viewF32(film, elemOff, [dim])
      : await kernels.v17SliceF32(film, elemOff, dim)
    const out = await kernels.v17FilmApply(gamma, view, dim)
    if ((elemOff * 4) % 256 !== 0) view.destroy()
    return out
  }
  const gamma = await vecF32(kernels, store, normName, dim)
  const film = await readBf16Values(kernels, store, filmName, [maxLoops, dim])
  const g = await gamma.read()
  const out = new Float32Array(dim)
  const off = lp * dim
  for (let i = 0; i < dim; i++) out[i] = g[i] * (1 + film[off + i])
  return kernels.tensor(out, [dim])
}
async function forward(kernels, weights, opts = {}) {
  const cfg = opts.config || window.CrowdGPTWebGPUModel.configFromMeta(opts.meta)
  const batch = Number(opts.batch || 1), seq = Number(opts.seq || 0)
  if (batch !== 1) throw new Error('Crowd-v1.7 browser runtime currently requires batch=1')
  const tokens = batch * seq
  const modelStore = weights.model || weights
  const engramStore = weights.engram || null
  const dim = cfg.dim, nh = cfg.nHeads, nkv = cfg.nKvHeads, hd = cfg.headDim, inner = nh * hd, mlp = cfg.mlpHidden
  const ids = opts.inputIds instanceof Uint32Array ? opts.inputIds : Uint32Array.from(opts.inputIds || [])
  const targets = opts.targets instanceof Uint32Array ? opts.targets : Uint32Array.from(opts.targets || [])
  if (ids.length !== tokens || targets.length !== tokens) throw new Error('input/target size mismatch')
  const idsTensor = kernels.u32Tensor(ids)
  const wte = modelStore.viewModel('embed_tokens.weight')
  let x = await kernels.embeddingBf16(idsTensor, wte, tokens, dim)
  const cache = opts.returnCache ? { batch, seq, tokens, ids: Array.from(ids), targets: Array.from(targets), layers: [], _alive: [] } : null
  const keep = t => { if (cache && t) cache._alive = (cache._alive || []).concat([t]); return t }
  const [cos, sin] = ropeTablesV17(kernels, hd, seq, cfg.ropeTheta || 50000)
  const eps = cfg.rmsNormEps || 1e-6
  let v0 = null
  let xEntry = null
  const pushLayer = (kind, index, lp) => {
    if (!cache) return null
    const lc = { kind, index, lp, x0: x, deltaCkpts: null }
    cache.layers.push(lc)
    cache._alive.push(x)
    return lc
  }
  const gqaBlock = async (prefix, x0, loopIdx) => {
    const s1 = (loopIdx >= 0 && cfg.useLoopFilm) ? await loopFilmGamma(kernels, modelStore, prefix + 'norm1.weight', prefix + 'loop_film_attn', loopIdx, dim, cfg.maxLoops) : null
    const g1 = s1 || await normGamma(kernels, modelStore, prefix + 'norm1.weight', dim)
    const h = await kernels.v17RmsNorm(x0, g1, tokens, dim, eps)
    if (s1) s1.destroy()
    const q0 = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'q_proj.weight'), tokens, inner, dim, { transposeB: true })
    const k0 = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'k_proj.weight'), tokens, nkv * hd, dim, { transposeB: true })
    const v0p = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'v_proj.weight'), tokens, nkv * hd, dim, { transposeB: true })
    h.destroy()
    let q = q0, k = k0
    if (cfg.qkNorm) {
      const qg = await normGamma(kernels, modelStore, prefix + 'q_norm.weight', hd)
      const kg = await normGamma(kernels, modelStore, prefix + 'k_norm.weight', hd)
      const qn = await kernels.v17RmsNorm(q0, qg, tokens * nh, hd, eps); q0.destroy()
      const kn = await kernels.v17RmsNorm(k0, kg, tokens * nkv, hd, eps); k0.destroy()
      q = qn; k = kn
    }
    const qr = await kernels.v17Rope(q, cos, sin, tokens, nh, seq, hd)
    const kr = await kernels.v17Rope(k, cos, sin, tokens, nkv, seq, hd)
    q.destroy(); k.destroy()
    let v = v0p
    let vRaw = null
    if (prefix.startsWith('entry_blocks.0.')) vRaw = v
    if (cfg.useValueResidual && v0 && !prefix.endsWith('entry_blocks.0.')) {
      const alphaF = await vecF32(kernels, modelStore, prefix + 'v_res_alpha', 1)
      v = await kernels.v17VResMix(v0p, v0, alphaF, v0p.length)
      v0p.destroy()
    }
    const scale = 1 / Math.sqrt(hd)
    const scores = await kernels.attentionScores(qr, kr, batch, seq, nh, nkv, hd, scale)
    const probs = await kernels.v17SoftmaxInPlace(scores, batch * nh * seq, seq)
    const attended = await kernels.attentionApply(probs, v, batch, seq, nh, nkv, hd)
    const keepVRaw = vRaw !== null
    probs.destroy(); qr.destroy(); kr.destroy()
    if (!keepVRaw) v.destroy()
    const proj = await kernels.matmulBf16B(attended, modelStore.viewModel(prefix + 'o_proj.weight'), tokens, dim, inner, { transposeB: true })
    attended.destroy()
    const x1 = await kernels.add(x0, proj); proj.destroy()
    if (!cache && x0 !== xEntry) x0.destroy()
    const s2 = (loopIdx >= 0 && cfg.useLoopFilm) ? await loopFilmGamma(kernels, modelStore, prefix + 'norm2.weight', prefix + 'loop_film_mlp', loopIdx, dim, cfg.maxLoops) : null
    const g2 = s2 || await normGamma(kernels, modelStore, prefix + 'norm2.weight', dim)
    const h2 = await kernels.v17RmsNorm(x1, g2, tokens, dim, eps)
    if (s2) s2.destroy()
    const gate = await kernels.matmulBf16B(h2, modelStore.viewModel(prefix + 'gate_proj.weight'), tokens, mlp, dim, { transposeB: true })
    const up = await kernels.matmulBf16B(h2, modelStore.viewModel(prefix + 'up_proj.weight'), tokens, mlp, dim, { transposeB: true })
    h2.destroy()
    const act = await kernels.silu(gate)
    gate.destroy()
    const gated = await kernels.mul(act, up)
    act.destroy(); up.destroy()
    const down = await kernels.matmulBf16B(gated, modelStore.viewModel(prefix + 'down_proj.weight'), tokens, dim, mlp, { transposeB: true })
    gated.destroy()
    const out = await kernels.add(x1, down)
    x1.destroy(); down.destroy()
    return { out, vRaw }
  }
  const deltaBlock = async (prefix, x0, loopIdx) => {
    const s1 = (loopIdx >= 0 && cfg.useLoopFilm) ? await loopFilmGamma(kernels, modelStore, prefix + 'norm1.weight', prefix + 'loop_film_attn', loopIdx, dim, cfg.maxLoops) : null
    const g1 = s1 || await normGamma(kernels, modelStore, prefix + 'norm1.weight', dim)
    const h = await kernels.v17RmsNorm(x0, g1, tokens, dim, eps)
    if (s1) s1.destroy()
    const qraw = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'deltanet.q_proj.weight'), tokens, inner, dim, { transposeB: true })
    const kraw = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'deltanet.k_proj.weight'), tokens, inner, dim, { transposeB: true })
    const vraw = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'deltanet.v_proj.weight'), tokens, inner, dim, { transposeB: true })
    const graw = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'deltanet.g_proj.weight'), tokens, inner, dim, { transposeB: true })
    let araw = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'deltanet.alpha_proj.weight'), tokens, nh, dim, { transposeB: true })
    let braw = await kernels.matmulBf16B(h, modelStore.viewModel(prefix + 'deltanet.beta_proj.weight'), tokens, nh, dim, { transposeB: true })
    const abT = await vecF32(kernels, modelStore, prefix + 'deltanet.alpha_proj.bias', nh)
    const bbT = await vecF32(kernels, modelStore, prefix + 'deltanet.beta_proj.bias', nh)
    const a2 = await kernels.v17Bias(araw, abT, tokens, nh); araw.destroy()
    const b2 = await kernels.v17Bias(braw, bbT, tokens, nh); braw.destroy()
    const qn = await kernels.v17L2Norm(qraw, tokens * nh, hd, 1e-6); qraw.destroy()
    const kn = await kernels.v17L2Norm(kraw, tokens * nh, hd, 1e-6); kraw.destroy()
    const o = await kernels.v17DeltaNetChunked(qn, kn, vraw, a2, b2, batch, seq, nh, hd, 128, Boolean(cache))
    const deltaCkpts = o._ckpts || null
    if (deltaCkpts) delete o._ckpts
    qn.destroy(); kn.destroy(); vraw.destroy(); a2.destroy(); b2.destroy()
    const og = await normGamma(kernels, modelStore, prefix + 'deltanet.o_norm.weight', hd)
    const onorm = await kernels.v17RmsNorm(o, og, tokens * nh, hd, eps); o.destroy()
    const gout = await kernels.silu(graw); graw.destroy()
    const mul = await kernels.mul(onorm, gout); onorm.destroy(); gout.destroy()
    const proj = await kernels.matmulBf16B(mul, modelStore.viewModel(prefix + 'deltanet.proj.weight'), tokens, dim, inner, { transposeB: true })
    mul.destroy()
    const xattn = await kernels.add(x0, proj); proj.destroy()
    if (!cache && x0 !== xEntry) x0.destroy()
    const s2 = (loopIdx >= 0 && cfg.useLoopFilm) ? await loopFilmGamma(kernels, modelStore, prefix + 'norm2.weight', prefix + 'loop_film_mlp', loopIdx, dim, cfg.maxLoops) : null
    const g2 = s2 || await normGamma(kernels, modelStore, prefix + 'norm2.weight', dim)
    const h2 = await kernels.v17RmsNorm(xattn, g2, tokens, dim, eps)
    if (s2) s2.destroy()
    const gate = await kernels.matmulBf16B(h2, modelStore.viewModel(prefix + 'gate_proj.weight'), tokens, mlp, dim, { transposeB: true })
    const up = await kernels.matmulBf16B(h2, modelStore.viewModel(prefix + 'up_proj.weight'), tokens, mlp, dim, { transposeB: true })
    h2.destroy()
    const act = await kernels.silu(gate); gate.destroy()
    const gated = await kernels.mul(act, up); act.destroy(); up.destroy()
    const down = await kernels.matmulBf16B(gated, modelStore.viewModel(prefix + 'down_proj.weight'), tokens, dim, mlp, { transposeB: true })
    gated.destroy()
    const out = await kernels.add(xattn, down); xattn.destroy(); down.destroy()
    h.destroy()
    return { out, deltaCkpts }
  }
  // Entry blocks + Engram
  for (let i = 0; i < cfg.numEntryLayers; i++) {
    pushLayer('entry', i, -1)
    const prefix = `entry_blocks.${i}.`
    const r = await gqaBlock(prefix, x, -1)
    x = r.out
    if (i === 0 && r.vRaw) v0 = r.vRaw
    if (i === cfg.engramLayer - 1 && engramStore) {
      const [h2i, h3i] = engramHashes(ids, cfg.engramBuckets)
      const t2 = kernels.u32Tensor(h2i), t3 = kernels.u32Tensor(h3i)
      const table = engramStore.viewEngram()
      const ed = Number(cfg.engramDim || 512)
      const r2 = await kernels.embeddingBf16(t2, table, tokens, ed)
      const r3 = await kernels.embeddingBf16(t3, table, tokens, ed)
      t2.destroy(); t3.destroy()
      const sum = await kernels.add(r2, r3); r2.destroy(); r3.destroy()
      const e = await kernels.scale(sum, 0.5); sum.destroy()
      const eg = await normGamma(kernels, modelStore, 'engram.norm.weight', ed)
      const en = await kernels.v17RmsNorm(e, eg, tokens, ed, eps); e.destroy()
      const ep = await kernels.matmulBf16B(en, modelStore.viewModel('engram.proj.weight'), tokens, dim, ed, { transposeB: true }); en.destroy()
      const gate = Math.tanh(await scalarBf16(kernels, modelStore, 'engram.gate'))
      const scaled = await kernels.scale(ep, gate); ep.destroy()
      const xn = await kernels.add(x, scaled); scaled.destroy(); x.destroy(); x = xn
    }
    if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
    if (opts.yield) await opts.yield()
  }
  if (cache) {
    cache.v0 = v0; cache.x_entry = x; cache._alive.push(x)
    if (v0) cache._alive.push(v0)
  }
  xEntry = x
  const loopAlphaRaw = await readBf16Values(kernels, modelStore, 'loop_cond.loop_alpha', [cfg.maxLoops])
  const loopEmbFull = await vecF32(kernels, modelStore, 'loop_cond.loop_emb', cfg.maxLoops * dim)
  for (let lp = 0; lp < cfg.numLoops; lp++) {
    let xPrev = null
    if (lp > 0) {
      xPrev = x
      if (cache) {
        if (!cache.loop_xprev) cache.loop_xprev = []
        cache.loop_xprev[lp] = xPrev
        cache._alive.push(xPrev)
      }
      const alpha = 1 / (1 + Math.exp(-loopAlphaRaw[lp]))
      const a = await kernels.scale(xPrev, alpha)
      const b = await kernels.scale(xEntry, 1 - alpha)
      const mix = await kernels.add(a, b); a.destroy(); b.destroy()
      if (!cache) xPrev.destroy()
      const g = await normGamma(kernels, modelStore, 'loop_cond.loop_norm.weight', dim)
      const n = await kernels.v17RmsNorm(mix, g, tokens, dim, eps); mix.destroy(); x = n
    }
    const emb = (lp === 0 || (lp * dim * 4) % 256 === 0)
      ? kernels.viewF32(loopEmbFull, lp * dim, [dim])
      : await kernels.v17SliceF32(loopEmbFull, lp * dim, dim)
    const withEmb = await kernels.v17Bias(x, emb, tokens, dim)
    if (emb !== loopEmbFull && !(lp === 0 || (lp * dim * 4) % 256 === 0)) emb.destroy()
    if (lp > 0) x.destroy()
    x = withEmb
    for (let ci = 0; ci < cfg.numCoreLayers; ci++) {
      const lc = pushLayer('core', ci, lp)
      const prefix = `core_blocks.${ci}.`
      const isDN = cfg.useDeltanet && ((ci + 1) % cfg.deltanetFullEvery !== 0)
      const r = isDN ? await deltaBlock(prefix, x, lp) : await gqaBlock(prefix, x, lp)
      if (r.deltaCkpts && lc) lc.deltaCkpts = r.deltaCkpts
      x = r.out
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }
  }
  for (let ei = 0; ei < cfg.numExitLayers; ei++) {
    pushLayer('exit', ei, -1)
    const prefix = `exit_blocks.${ei}.`
    const r = await gqaBlock(prefix, x, -1)
    x = r.out
    if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
    if (opts.yield) await opts.yield()
  }
  if (cache) { cache.preFinal = x; cache._alive.push(x) }
  const finalG = await normGamma(kernels, modelStore, 'norm.weight', dim)
  const xe = await kernels.v17RmsNorm(x, finalG, tokens, dim, eps)
  if (cache) cache.finalHidden = xe
  const ceChunk = 512
  let predictions = null
  async function ceMean(hidden, rows, tgt, zWeight, capture = false) {
    let sum = 0
    for (let start = 0; start < rows; start += ceChunk) {
      const n = Math.min(ceChunk, rows - start)
      const hChunk = start === 0 ? hidden : kernels.viewF32(hidden, start * dim, [n, dim])
      const logits = await kernels.matmulBf16B(hChunk, wte, n, cfg.vocabSize, dim, { transposeB: true })
      if (capture && opts.capturePredictions && start + n >= rows && !predictions) {
        const row = new Float32Array(cfg.vocabSize)
        const rowOffset = (logits.offset || 0) + (n - 1) * cfg.vocabSize * 4
        await kernels.readSlice(logits.buffer, rowOffset, row)
        let maxVal = -Infinity
        for (let i = 0; i < cfg.vocabSize; i++) if (row[i] > maxVal) maxVal = row[i]
        let denom = 0
        for (let i = 0; i < cfg.vocabSize; i++) denom += Math.exp(row[i] - maxVal)
        const top = []
        for (let i = 0; i < cfg.vocabSize; i++) {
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
      const tgtT = kernels.u32Tensor(tgt.subarray(start, start + n))
      const lossT = await kernels.v17Cez(logits, tgtT, n, cfg.vocabSize, zWeight)
      const vals = await lossT.read()
      for (const v of vals) sum += v
      logits.destroy(); tgtT.destroy(); lossT.destroy()
      if (opts.sync !== false) await kernels.device.queue.onSubmittedWorkDone()
      if (opts.yield) await opts.yield()
    }
    return sum / rows
  }
  let loss = 0
  let inferenceLogits = null
  if (opts.inference) {
    // Chat generation only needs the last hidden row's logits; skip the training CE and MTP.
    const hLast = kernels.viewF32(xe, (tokens - 1) * dim, [1, dim])
    const logits = await kernels.matmulBf16B(hLast, wte, 1, cfg.vocabSize, dim, { transposeB: true })
    const row = new Float32Array(cfg.vocabSize)
    await kernels.readSlice(logits.buffer, logits.offset || 0, row)
    logits.destroy()
    inferenceLogits = row
  } else {
    loss = await ceMean(xe, tokens, targets, cfg.zLossWeight || 0, true)
    if ((cfg.mtpWeight || 0) > 0 && seq > 1) {
      const rows = seq - 1
      const hMtp = kernels.viewF32(xe, 0, [rows, dim])
      const nextIds = kernels.u32Tensor(ids.subarray(1))
      const nextEmb = await kernels.embeddingBf16(nextIds, wte, rows, dim)
      nextIds.destroy()
      const nhg = await normGamma(kernels, modelStore, 'mtp_head.norm_h.weight', dim)
      const neg = await normGamma(kernels, modelStore, 'mtp_head.norm_e.weight', dim)
      const nhOut = await kernels.v17RmsNorm(hMtp, nhg, rows, dim, eps)
      const neOut = await kernels.v17RmsNorm(nextEmb, neg, rows, dim, eps)
      nextEmb.destroy()
      const fused = await kernels.v17Concat(nhOut, neOut, rows, dim)
      nhOut.destroy(); neOut.destroy()
      const proj = await kernels.matmulBf16B(fused, modelStore.viewModel('mtp_head.proj.weight'), rows, dim, 2 * dim, { transposeB: true })
      fused.destroy()
      const plus = await kernels.add(hMtp, proj); proj.destroy()
      const og = await normGamma(kernels, modelStore, 'mtp_head.out_norm.weight', dim)
      const mtpHidden = await kernels.v17RmsNorm(plus, og, rows, dim, eps); plus.destroy()
      const mtpLoss = await ceMean(mtpHidden, rows, targets.subarray(1), 0)
      mtpHidden.destroy()
      loss += (cfg.mtpWeight || 0) * mtpLoss
    }
  }
  const result = inferenceLogits
    ? { lastLogits: inferenceLogits, predictions: [] }
    : { loss, lossValues: Array.from({ length: tokens }, () => loss / tokens), predictions: predictions || [] }
  if (cache) {
    cache.cos = cos; cache.sin = sin
    cache.idsTensor = idsTensor
    result.cache = cache
  } else {
    cos.destroy(); sin.destroy(); idsTensor.destroy()
  }
  if (cache) {
    for (const t of [x, xe]) if (t) cache._alive = (cache._alive || []).concat([t])
  } else {
    if (v0) v0.destroy()
    if (xEntry && xEntry !== x) xEntry.destroy()
    if (x && x !== xEntry) x.destroy()
    if (xe) xe.destroy()
  }
  return result
}
window.CrowdGPTWebGPUV17 = {
  forward, SHADERS, readBf16Values, vecF32, scalarBf16, ropeTablesV17, engramHashes,
  normGamma, loopFilmGamma, linearGrid, rowGrid,
}
}
