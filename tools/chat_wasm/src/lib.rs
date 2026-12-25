//! Crowd-v1.7 incremental CPU inference, compiled to WebAssembly for browsers without WebGPU.
//!
//! The model weights stay packed as BF16 in linear memory. Activations are FP32 and the GQA and
//! DeltaNet layers keep a per-block cache, so each new token runs one incremental forward pass.

use std::alloc::{alloc, handle_alloc_error, Layout as AllocLayout};

const DIM: usize = 1536;
const MLP: usize = 4352;
const NH: usize = 16;
const NKV: usize = 4;
const HD: usize = 96;
const INNER: usize = NH * HD;
const VOCAB: usize = 65536;
const N_ENTRY: usize = 6;
const N_CORE: usize = 8;
const N_EXIT: usize = 6;
const LOOPS: usize = 2;
const MAX_LOOPS: usize = 3;
const ENGRAM_BUCKETS: u64 = 683_593;
const ENGRAM_DIM: usize = 512;
const MAX_SEQ: usize = 4096;
const EPS: f32 = 1e-6;
const V17_MODEL_NUMEL: usize = 661_049_233;

#[derive(Clone, Default)]
struct BlockLayout {
    film_attn: Option<usize>,
    film_mlp: Option<usize>,
    v_res: Option<usize>,
    norm1: usize,
    norm2: usize,
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    q_norm: usize,
    k_norm: usize,
    dn_q: usize,
    dn_k: usize,
    dn_v: usize,
    dn_g: usize,
    dn_alpha_w: usize,
    dn_alpha_b: usize,
    dn_beta_w: usize,
    dn_beta_b: usize,
    dn_o_norm: usize,
    dn_proj: usize,
    gate: usize,
    up: usize,
    down: usize,
    is_dn: bool,
}

struct Layout {
    embed: usize,
    entry: Vec<BlockLayout>,
    core: Vec<BlockLayout>,
    exit: Vec<BlockLayout>,
    loop_emb: usize,
    loop_alpha: usize,
    loop_norm: usize,
    norm_final: usize,
    engram_gate: usize,
    engram_norm: usize,
    engram_proj: usize,
}

struct Builder {
    off: usize,
}
impl Builder {
    fn take(&mut self, n: usize) -> usize {
        let o = self.off;
        self.off += n;
        o
    }
    fn gqa_block(&mut self, film: bool, v_res: bool) -> BlockLayout {
        let mut b = BlockLayout::default();
        if film {
            b.film_attn = Some(self.take(MAX_LOOPS * DIM));
            b.film_mlp = Some(self.take(MAX_LOOPS * DIM));
        }
        if v_res {
            b.v_res = Some(self.take(1));
        }
        b.norm1 = self.take(DIM);
        b.norm2 = self.take(DIM);
        b.q = self.take(INNER * DIM);
        b.k = self.take(NKV * HD * DIM);
        b.v = self.take(NKV * HD * DIM);
        b.o = self.take(DIM * INNER);
        b.q_norm = self.take(HD);
        b.k_norm = self.take(HD);
        b.gate = self.take(MLP * DIM);
        b.up = self.take(MLP * DIM);
        b.down = self.take(DIM * MLP);
        b
    }
    fn dn_block(&mut self) -> BlockLayout {
        let mut b = BlockLayout::default();
        b.is_dn = true;
        b.film_attn = Some(self.take(MAX_LOOPS * DIM));
        b.film_mlp = Some(self.take(MAX_LOOPS * DIM));
        b.norm1 = self.take(DIM);
        b.norm2 = self.take(DIM);
        b.dn_q = self.take(INNER * DIM);
        b.dn_k = self.take(INNER * DIM);
        b.dn_v = self.take(INNER * DIM);
        b.dn_g = self.take(INNER * DIM);
        b.dn_alpha_w = self.take(NH * DIM);
        b.dn_alpha_b = self.take(NH);
        b.dn_beta_w = self.take(NH * DIM);
        b.dn_beta_b = self.take(NH);
        b.dn_o_norm = self.take(HD);
        b.dn_proj = self.take(DIM * INNER);
        b.gate = self.take(MLP * DIM);
        b.up = self.take(MLP * DIM);
        b.down = self.take(DIM * MLP);
        b
    }
}

impl Layout {
    fn new() -> Self {
        let mut b = Builder { off: 0 };
        let embed = b.take(VOCAB * DIM);
        let mut entry = Vec::with_capacity(N_ENTRY);
        for i in 0..N_ENTRY {
            entry.push(b.gqa_block(false, i > 0));
        }
        let mut core = Vec::with_capacity(N_CORE);
        for i in 0..N_CORE {
            let is_dn = (i + 1) % 4 != 0;
            if is_dn {
                core.push(b.dn_block());
            } else {
                core.push(b.gqa_block(true, true));
            }
        }
        let mut exit = Vec::with_capacity(N_EXIT);
        for _ in 0..N_EXIT {
            exit.push(b.gqa_block(false, true));
        }
        let loop_emb = b.take(MAX_LOOPS * DIM);
        let loop_alpha = b.take(MAX_LOOPS);
        let loop_norm = b.take(DIM);
        let norm_final = b.take(DIM);
        let _mtp_norm_h = b.take(DIM);
        let _mtp_norm_e = b.take(DIM);
        let _mtp_proj = b.take(DIM * 2 * DIM);
        let _mtp_out_norm = b.take(DIM);
        let engram_gate = b.take(1);
        let engram_norm = b.take(ENGRAM_DIM);
        let engram_proj = b.take(DIM * ENGRAM_DIM);
        assert_eq!(b.off, V17_MODEL_NUMEL, "v1.7 layout mismatch");
        Self {
            embed,
            entry,
            core,
            exit,
            loop_emb,
            loop_alpha,
            loop_norm,
            norm_final,
            engram_gate,
            engram_norm,
            engram_proj,
        }
    }
}

struct GqaKv {
    k: Vec<f32>,
    v: Vec<f32>,
    len: usize,
}
impl GqaKv {
    fn new() -> Self {
        let cap = MAX_SEQ * NKV * HD;
        Self {
            k: Vec::with_capacity(cap),
            v: Vec::with_capacity(cap),
            len: 0,
        }
    }
    fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
        self.len = 0;
    }
}

struct Engine {
    model: *const u16,
    engram: *const u16,
    layout: Layout,
    entry_kv: Vec<GqaKv>,
    core_kv: Vec<GqaKv>,
    exit_kv: Vec<GqaKv>,
    core_dn: Vec<Vec<f32>>,
    logits: Vec<f32>,
    seq: usize,
    prev1: u32,
    prev2: u32,
    rope_inv: [f32; HD / 2],
}
unsafe impl Send for Engine {}

#[inline(always)]
fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
unsafe fn w(base: *const u16, off: usize, idx: usize) -> f32 {
    bf16(*base.add(off + idx))
}

unsafe fn read_vec(base: *const u16, off: usize, out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = w(base, off, i);
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline(always)]
fn log_sigmoid(x: f32) -> f32 {
    let v = -(1.0 + (-x).exp()).ln();
    if v < -8.0 { -8.0 } else { v }
}

/// y[o] = sum_i W[o, i] * x[i], with W packed as BF16 rows.
unsafe fn matvec(base: *const u16, off: usize, out_dim: usize, in_dim: usize, x: &[f32], y: &mut [f32]) {
    let xp = x.as_ptr();
    let wp = base.add(off);
    for o in 0..out_dim {
        let row = wp.add(o * in_dim);
        let mut sum = 0f32;
        let mut i = 0usize;
        while i + 4 <= in_dim {
            let w0 = bf16(*row.add(i));
            let w1 = bf16(*row.add(i + 1));
            let w2 = bf16(*row.add(i + 2));
            let w3 = bf16(*row.add(i + 3));
            sum += w0 * *xp.add(i) + w1 * *xp.add(i + 1) + w2 * *xp.add(i + 2) + w3 * *xp.add(i + 3);
            i += 4;
        }
        while i < in_dim {
            sum += bf16(*row.add(i)) * *xp.add(i);
            i += 1;
        }
        *y.get_unchecked_mut(o) = sum;
    }
}

unsafe fn rms_norm(
    base: *const u16,
    gamma_off: usize,
    film: Option<&[f32]>,
    x: &[f32],
    out: &mut [f32],
    eps: f32,
) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = (ss / n as f32 + eps).sqrt().recip();
    for i in 0..n {
        let mut g = w(base, gamma_off, i);
        if let Some(f) = film {
            g *= 1.0 + f[i];
        }
        out[i] = x[i] * inv * g;
    }
}

unsafe fn l2_norm_head(vec: &mut [f32], offset: usize) {
    let mut ss = 0f32;
    for i in 0..HD {
        let v = vec[offset + i];
        ss += v * v;
    }
    let inv = 1.0 / ss.sqrt().max(EPS);
    for i in 0..HD {
        vec[offset + i] *= inv;
    }
}

fn apply_rope(v: &mut [f32], heads: usize, pos: usize, inv: &[f32; HD / 2]) {
    let pf = pos as f32;
    for h in 0..heads {
        let off = h * HD;
        for i in 0..HD / 2 {
            let ang = pf * inv[i];
            let (s, c) = (ang.sin(), ang.cos());
            let a = v[off + 2 * i];
            let b = v[off + 2 * i + 1];
            v[off + 2 * i] = a * c - b * s;
            v[off + 2 * i + 1] = a * s + b * c;
        }
    }
}

unsafe fn gqa_block(
    base: *const u16,
    blk: &BlockLayout,
    kv: &mut GqaKv,
    x: &mut [f32],
    pos: usize,
    film1: Option<&[f32]>,
    film2: Option<&[f32]>,
    rope_inv: &[f32; HD / 2],
    v0: Option<&[f32]>,
    capture_v: bool,
) -> Option<Vec<f32>> {
    let mut h = vec![0f32; DIM];
    rms_norm(base, blk.norm1, film1, x, &mut h, EPS);

    let mut q = vec![0f32; INNER];
    let mut k = vec![0f32; NKV * HD];
    let mut v = vec![0f32; NKV * HD];
    matvec(base, blk.q, INNER, DIM, &h, &mut q);
    matvec(base, blk.k, NKV * HD, DIM, &h, &mut k);
    matvec(base, blk.v, NKV * HD, DIM, &h, &mut v);

    for head in 0..NH {
        let o = head * HD;
        let mut tmp = vec![0f32; HD];
        rms_norm(base, blk.q_norm, None, &q[o..o + HD], &mut tmp, EPS);
        q[o..o + HD].copy_from_slice(&tmp);
    }
    for head in 0..NKV {
        let o = head * HD;
        let mut tmp = vec![0f32; HD];
        rms_norm(base, blk.k_norm, None, &k[o..o + HD], &mut tmp, EPS);
        k[o..o + HD].copy_from_slice(&tmp);
    }
    apply_rope(&mut q, NH, pos, rope_inv);
    apply_rope(&mut k, NKV, pos, rope_inv);

    let vraw = if capture_v { Some(v.clone()) } else { None };
    if let (Some(alpha_off), Some(v0)) = (blk.v_res, v0) {
        let lam = sigmoid(w(base, alpha_off, 0));
        for i in 0..v.len() {
            v[i] = (1.0 - lam) * v[i] + lam * v0[i];
        }
    }

    kv.k.extend_from_slice(&k);
    kv.v.extend_from_slice(&v);
    kv.len += 1;

    let mut attn = vec![0f32; INNER];
    let mut scores = vec![0f32; kv.len];
    let kv_width = NKV * HD;
    for head in 0..NH {
        let kvh = head / (NH / NKV);
        let qoff = head * HD;
        let qp = &q[qoff..qoff + HD];
        let mut max = f32::NEG_INFINITY;
        for p in 0..kv.len {
            let ko = p * kv_width + kvh * HD;
            let mut dot = 0f32;
            for i in 0..HD {
                dot += qp[i] * kv.k[ko + i];
            }
            let s = dot / (HD as f32).sqrt();
            scores[p] = s;
            if s > max {
                max = s;
            }
        }
        let mut denom = 0f32;
        for p in 0..kv.len {
            let e = (scores[p] - max).exp();
            scores[p] = e;
            denom += e;
        }
        let inv_d = 1.0 / denom;
        for i in 0..HD {
            let mut sum = 0f32;
            for p in 0..kv.len {
                sum += scores[p] * kv.v[p * kv_width + kvh * HD + i];
            }
            attn[qoff + i] = sum * inv_d;
        }
    }
    let mut proj = vec![0f32; DIM];
    matvec(base, blk.o, DIM, INNER, &attn, &mut proj);
    for i in 0..DIM {
        x[i] += proj[i];
    }

    let mut h2 = vec![0f32; DIM];
    rms_norm(base, blk.norm2, film2, x, &mut h2, EPS);
    let mut gate = vec![0f32; MLP];
    let mut up = vec![0f32; MLP];
    matvec(base, blk.gate, MLP, DIM, &h2, &mut gate);
    matvec(base, blk.up, MLP, DIM, &h2, &mut up);
    for i in 0..MLP {
        gate[i] = silu(gate[i]) * up[i];
    }
    let mut down = vec![0f32; DIM];
    matvec(base, blk.down, DIM, MLP, &gate, &mut down);
    for i in 0..DIM {
        x[i] += down[i];
    }
    vraw
}

unsafe fn dn_block(
    base: *const u16,
    blk: &BlockLayout,
    state: &mut [f32],
    x: &mut [f32],
    film1: Option<&[f32]>,
    film2: Option<&[f32]>,
) {
    let mut h = vec![0f32; DIM];
    rms_norm(base, blk.norm1, film1, x, &mut h, EPS);

    let mut q = vec![0f32; INNER];
    let mut k = vec![0f32; INNER];
    let mut v = vec![0f32; INNER];
    let mut g = vec![0f32; INNER];
    matvec(base, blk.dn_q, INNER, DIM, &h, &mut q);
    matvec(base, blk.dn_k, INNER, DIM, &h, &mut k);
    matvec(base, blk.dn_v, INNER, DIM, &h, &mut v);
    matvec(base, blk.dn_g, INNER, DIM, &h, &mut g);

    let mut alpha = [0f32; NH];
    let mut beta = [0f32; NH];
    let mut aw = vec![0f32; NH];
    let mut bw = vec![0f32; NH];
    matvec(base, blk.dn_alpha_w, NH, DIM, &h, &mut aw);
    matvec(base, blk.dn_beta_w, NH, DIM, &h, &mut bw);
    for i in 0..NH {
        let la = log_sigmoid(aw[i] + w(base, blk.dn_alpha_b, i));
        alpha[i] = la.exp();
        beta[i] = sigmoid(bw[i] + w(base, blk.dn_beta_b, i));
    }

    for head in 0..NH {
        l2_norm_head(&mut q, head * HD);
        l2_norm_head(&mut k, head * HD);
    }
    for i in 0..INNER {
        g[i] = silu(g[i]);
    }

    let mut out = vec![0f32; INNER];
    let mut pred = vec![0f32; HD];
    let mut obuf = vec![0f32; HD];
    let mut onorm = vec![0f32; HD];
    for head in 0..NH {
        let sbase = head * HD * HD;
        let s = &mut state[sbase..sbase + HD * HD];
        let a = alpha[head];
        let b = beta[head];
        for sv in s.iter_mut() {
            *sv *= a;
        }
        let koff = head * HD;
        for j in 0..HD {
            let mut sum = 0f32;
            for i in 0..HD {
                sum += s[i * HD + j] * k[koff + i];
            }
            pred[j] = v[koff + j] - sum;
        }
        for i in 0..HD {
            let kb = b * k[koff + i];
            let row = i * HD;
            for j in 0..HD {
                s[row + j] += kb * pred[j];
            }
        }
        for j in 0..HD {
            let mut sum = 0f32;
            for i in 0..HD {
                sum += s[i * HD + j] * q[koff + i];
            }
            obuf[j] = sum;
        }
        rms_norm(base, blk.dn_o_norm, None, &obuf, &mut onorm, EPS);
        for j in 0..HD {
            out[koff + j] = onorm[j] * g[koff + j];
        }
    }
    let mut proj = vec![0f32; DIM];
    matvec(base, blk.dn_proj, DIM, INNER, &out, &mut proj);
    for i in 0..DIM {
        x[i] += proj[i];
    }

    let mut h2 = vec![0f32; DIM];
    rms_norm(base, blk.norm2, film2, x, &mut h2, EPS);
    let mut gate = vec![0f32; MLP];
    let mut up = vec![0f32; MLP];
    matvec(base, blk.gate, MLP, DIM, &h2, &mut gate);
    matvec(base, blk.up, MLP, DIM, &h2, &mut up);
    for i in 0..MLP {
        gate[i] = silu(gate[i]) * up[i];
    }
    let mut down = vec![0f32; DIM];
    matvec(base, blk.down, DIM, MLP, &gate, &mut down);
    for i in 0..DIM {
        x[i] += down[i];
    }
}

fn core_dn_index(ci: usize) -> usize {
    match ci {
        0 => 0,
        1 => 1,
        2 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        _ => unreachable!(),
    }
}

fn core_gqa_index(ci: usize) -> usize {
    match ci {
        3 => 0,
        7 => 1,
        _ => unreachable!(),
    }
}

impl Engine {
    fn new(model: *const u16, engram: *const u16) -> Self {
        let layout = Layout::new();
        let entry_kv = (0..N_ENTRY).map(|_| GqaKv::new()).collect();
        let core_kv = (0..LOOPS * 2).map(|_| GqaKv::new()).collect();
        let exit_kv = (0..N_EXIT).map(|_| GqaKv::new()).collect();
        let core_dn = (0..LOOPS * 6).map(|_| vec![0f32; NH * HD * HD]).collect();
        let mut rope_inv = [0f32; HD / 2];
        for i in 0..HD / 2 {
            rope_inv[i] = 50_000f32.powf((2 * i) as f32 / HD as f32).recip();
        }
        Self {
            model,
            engram,
            layout,
            entry_kv,
            core_kv,
            exit_kv,
            core_dn,
            logits: vec![0f32; VOCAB],
            seq: 0,
            prev1: 0,
            prev2: 0,
            rope_inv,
        }
    }

    fn reset(&mut self) {
        for kv in self.entry_kv.iter_mut() {
            kv.reset();
        }
        for kv in self.core_kv.iter_mut() {
            kv.reset();
        }
        for kv in self.exit_kv.iter_mut() {
            kv.reset();
        }
        for s in self.core_dn.iter_mut() {
            for v in s.iter_mut() {
                *v = 0.0;
            }
        }
        self.seq = 0;
        self.prev1 = 0;
        self.prev2 = 0;
    }

    unsafe fn step(&mut self, token: u32) -> bool {
        if self.seq >= MAX_SEQ || token as usize >= VOCAB {
            return false;
        }
        let base = self.model;
        let pos = self.seq;
        let mut x = vec![0f32; DIM];
        read_vec(base, self.layout.embed + token as usize * DIM, &mut x);
        let mut v0: Option<Vec<f32>> = None;

        for i in 0..N_ENTRY {
            let blk = &self.layout.entry[i];
            let kv = &mut self.entry_kv[i];
            let captured = gqa_block(
                base,
                blk,
                kv,
                &mut x,
                pos,
                None,
                None,
                &self.rope_inv,
                v0.as_deref(),
                i == 0,
            );
            if i == 0 {
                v0 = captured;
            }
            if i == 1 && !self.engram.is_null() {
                let id = token as u64;
                let cur = id.wrapping_mul(1_000_003);
                let pair = cur ^ (self.prev1 as u64).wrapping_mul(2_654_435_761);
                let h2 = pair % ENGRAM_BUCKETS;
                let h3 = (pair ^ (self.prev2 as u64).wrapping_mul(1_597_334_677)) % ENGRAM_BUCKETS;
                let mut e = vec![0f32; ENGRAM_DIM];
                let eb = self.engram;
                let o2 = h2 as usize * ENGRAM_DIM;
                let o3 = h3 as usize * ENGRAM_DIM;
                for j in 0..ENGRAM_DIM {
                    e[j] = 0.5 * (w(eb, o2, j) + w(eb, o3, j));
                }
                let mut en = vec![0f32; ENGRAM_DIM];
                rms_norm(base, self.layout.engram_norm, None, &e, &mut en, EPS);
                let mut ep = vec![0f32; DIM];
                matvec(base, self.layout.engram_proj, DIM, ENGRAM_DIM, &en, &mut ep);
                let gate = w(base, self.layout.engram_gate, 0).tanh();
                for j in 0..DIM {
                    x[j] += gate * ep[j];
                }
            }
        }

        let x_entry = x.clone();
        for lp in 0..LOOPS {
            if lp > 0 {
                let alpha = sigmoid(w(base, self.layout.loop_alpha, lp));
                let mut mixed = vec![0f32; DIM];
                for i in 0..DIM {
                    mixed[i] = alpha * x[i] + (1.0 - alpha) * x_entry[i];
                }
                let mut normed = vec![0f32; DIM];
                rms_norm(base, self.layout.loop_norm, None, &mixed, &mut normed, EPS);
                x = normed;
            }
            for i in 0..DIM {
                x[i] += w(base, self.layout.loop_emb + lp * DIM, i);
            }
            for ci in 0..N_CORE {
                let blk = &self.layout.core[ci];
                let mut f1 = vec![0f32; DIM];
                let mut f2 = vec![0f32; DIM];
                read_vec(base, blk.film_attn.unwrap() + lp * DIM, &mut f1);
                read_vec(base, blk.film_mlp.unwrap() + lp * DIM, &mut f2);
                if blk.is_dn {
                    let di = lp * 6 + core_dn_index(ci);
                    let state = &mut self.core_dn[di];
                    dn_block(base, blk, state, &mut x, Some(&f1), Some(&f2));
                } else {
                    let ki = lp * 2 + core_gqa_index(ci);
                    let kv = &mut self.core_kv[ki];
                    gqa_block(
                        base,
                        blk,
                        kv,
                        &mut x,
                        pos,
                        Some(&f1),
                        Some(&f2),
                        &self.rope_inv,
                        v0.as_deref(),
                        false,
                    );
                }
            }
        }

        for i in 0..N_EXIT {
            let blk = &self.layout.exit[i];
            let kv = &mut self.exit_kv[i];
            gqa_block(
                base,
                blk,
                kv,
                &mut x,
                pos,
                None,
                None,
                &self.rope_inv,
                v0.as_deref(),
                false,
            );
        }

        let mut hfinal = vec![0f32; DIM];
        rms_norm(base, self.layout.norm_final, None, &x, &mut hfinal, EPS);
        matvec(base, self.layout.embed, VOCAB, DIM, &hfinal, &mut self.logits);

        self.seq += 1;
        self.prev2 = self.prev1;
        self.prev1 = token;
        true
    }
}

static mut ENGINE: *mut Engine = std::ptr::null_mut();

#[no_mangle]
pub extern "C" fn alloc_buffer(len: usize) -> u32 {
    if len == 0 {
        return 0;
    }
    let layout = match AllocLayout::from_size_align(len, 64) {
        Ok(l) => l,
        Err(_) => return 0,
    };
    let p = unsafe { alloc(layout) };
    if p.is_null() {
        handle_alloc_error(layout);
    }
    p as u32
}

#[no_mangle]
pub extern "C" fn init_engine(model_ptr: u32, engram_ptr: u32) -> u32 {
    unsafe {
        if !ENGINE.is_null() {
            drop(Box::from_raw(ENGINE));
            ENGINE = std::ptr::null_mut();
        }
        let e = Box::new(Engine::new(model_ptr as *const u16, engram_ptr as *const u16));
        ENGINE = Box::into_raw(e);
        1
    }
}

#[no_mangle]
pub extern "C" fn reset_engine() {
    unsafe {
        if !ENGINE.is_null() {
            (*ENGINE).reset();
        }
    }
}

#[no_mangle]
pub extern "C" fn step_token(token: u32) -> u32 {
    unsafe {
        if ENGINE.is_null() {
            return 0;
        }
        let e = &mut *ENGINE;
        if !e.step(token) {
            return 0;
        }
        e.logits.as_ptr() as u32
    }
}

#[no_mangle]
pub extern "C" fn current_pos() -> u32 {
    unsafe {
        if ENGINE.is_null() { 0 } else { (*ENGINE).seq as u32 }
    }
}
