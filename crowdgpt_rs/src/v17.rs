//! Crowd-v1.7 architecture configuration, parameter layout and SPK3 layout digest.
//!
//! Mirrors the official Python client's `CrowdV17` module registration order so
//! the flat server vector has the exact same offsets (285 core tensors,
//! 661,049,233 parameters, plus the local Engram table).

#[cfg(test)]
use anyhow::{Result, bail};
use serde_json::Value;

use crate::params::P;

pub const V17_MODEL_NUMEL: usize = 661_049_233;
pub const V17_ENGRAM_BUCKETS: usize = 683_593;
pub const V17_ENGRAM_DIM: usize = 512;
pub const V17_CONTROLS_NUMEL: usize = 151_441;
pub const V17_SPK3_COMPACT: usize = V17_MODEL_NUMEL - V17_CONTROLS_NUMEL;
pub const V17_SPK3_MAX_CONTROL_SIZE: usize = 6144;
pub const V17_SPK3_LAYOUT: &str =
    "4c422274e2b2d4f754664c1a5d03599ed083872ca3251a007f655e26cd8095ab";
pub const V17_SPK3_TAG: &str = "v17-fp32-1";

#[derive(Clone, Debug)]
pub struct V17Config {
    pub vocab: usize,
    pub dim: usize,
    pub num_entry: usize,
    pub num_core: usize,
    pub num_exit: usize,
    pub num_loops: usize,
    pub max_loops: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq: usize,
    pub mlp_hidden: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub qk_norm: bool,
    pub use_loop_film: bool,
    pub use_value_residual: bool,
    pub use_deltanet: bool,
    pub deltanet_full_every: usize,
    pub deltanet_chunk: usize,
    pub mtp_weight: f32,
    pub z_loss_weight: f32,
    pub chunked_ce_tokens: usize,
    pub engram_buckets: usize,
    pub engram_dim: usize,
    pub engram_layer: usize,
    pub emb_shared: f32,
    pub weight_tying: bool,
}

impl Default for V17Config {
    fn default() -> Self {
        Self {
            vocab: 65_536,
            dim: 1536,
            num_entry: 6,
            num_core: 8,
            num_exit: 6,
            num_loops: 2,
            max_loops: 3,
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: 96,
            max_seq: 4096,
            mlp_hidden: 4352,
            rope_theta: 50_000.0,
            rms_eps: 1e-6,
            qk_norm: true,
            use_loop_film: true,
            use_value_residual: true,
            use_deltanet: true,
            deltanet_full_every: 4,
            deltanet_chunk: 64,
            mtp_weight: 0.2,
            z_loss_weight: 1e-4,
            chunked_ce_tokens: 1024,
            engram_buckets: V17_ENGRAM_BUCKETS,
            engram_dim: V17_ENGRAM_DIM,
            engram_layer: 2,
            emb_shared: 0.1,
            weight_tying: true,
        }
    }
}

fn j_usize(v: Option<&Value>, d: usize) -> usize {
    v.and_then(|x| {
        x.as_u64()
            .map(|u| u as usize)
            .or_else(|| x.as_i64().and_then(|i| usize::try_from(i).ok()))
            .or_else(|| x.as_f64().filter(|f| f.is_finite()).map(|f| f as usize))
            .or_else(|| x.as_str().and_then(|s| s.trim().parse().ok()))
    })
    .unwrap_or(d)
}

fn j_f32(v: Option<&Value>, d: f32) -> f32 {
    v.and_then(|x| {
        x.as_f64()
            .or_else(|| x.as_str().and_then(|s| s.trim().parse().ok()))
            .map(|f| f as f32)
    })
    .filter(|f| f.is_finite())
    .unwrap_or(d)
}

fn j_bool(v: Option<&Value>, d: bool) -> bool {
    v.and_then(|x| {
        x.as_bool()
            .or_else(|| {
                x.as_str()
                    .map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            })
            .or_else(|| x.as_u64().map(|u| u != 0))
    })
    .unwrap_or(d)
}

/// True when task metadata (or a `modelConfig` object) describes Crowd-v1.7.
pub fn is_v17_cfg(v: &Value) -> bool {
    let Some(o) = v.as_object() else {
        return false;
    };
    let arch = o.get("architecture").and_then(|x| x.as_str()).unwrap_or("");
    if arch == "CrowdV17" {
        return true;
    }
    let ver = o
        .get("modelVersion")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    matches!(ver.as_str(), "v1.7" | "1.7")
}

/// Detect v1.7 from task metadata (`modelConfig` or the metadata itself).
pub fn task_is_v17(md: &Value) -> bool {
    if let Some(mc) = md.get("modelConfig")
        && is_v17_cfg(mc)
    {
        return true;
    }
    is_v17_cfg(md)
}

impl V17Config {
    pub fn from_meta(md: &Value) -> Self {
        let mut c = Self::default();
        let mc = md.get("modelConfig").filter(|v| v.is_object());
        if let Some(o) = mc.and_then(|v| v.as_object()) {
            c.vocab = j_usize(o.get("vocabSize"), c.vocab);
            c.dim = j_usize(o.get("dim"), c.dim);
            c.num_entry = j_usize(o.get("numEntryLayers"), c.num_entry);
            c.num_core = j_usize(o.get("numCoreLayers"), c.num_core);
            c.num_exit = j_usize(o.get("numExitLayers"), c.num_exit);
            c.max_loops = j_usize(o.get("maxLoops"), c.max_loops);
            let loops = j_usize(o.get("numLoops"), c.num_loops);
            c.num_loops = loops.max(1).min(c.max_loops.max(1));
            c.n_heads = j_usize(o.get("nHeads"), c.n_heads);
            c.n_kv_heads = j_usize(o.get("nKvHeads"), c.n_kv_heads);
            c.head_dim = j_usize(o.get("headDim"), c.head_dim);
            c.max_seq = j_usize(o.get("maxSeqLen"), c.max_seq);
            c.mlp_hidden = j_usize(o.get("mlpHidden"), c.mlp_hidden);
            c.rope_theta = j_f32(o.get("ropeTheta"), c.rope_theta);
            c.rms_eps = j_f32(o.get("rmsNormEps"), c.rms_eps);
            c.qk_norm = j_bool(o.get("qkNorm"), c.qk_norm);
            c.use_loop_film = j_bool(o.get("useLoopFilm"), c.use_loop_film);
            c.use_value_residual = j_bool(o.get("useValueResidual"), c.use_value_residual);
            c.use_deltanet = j_bool(o.get("useDeltanet"), c.use_deltanet);
            c.deltanet_full_every =
                j_usize(o.get("deltanetFullEvery"), c.deltanet_full_every).max(1);
            c.deltanet_chunk = j_usize(o.get("deltanetChunkSize"), c.deltanet_chunk).max(16);
            c.mtp_weight = j_f32(o.get("mtpWeight"), c.mtp_weight);
            c.z_loss_weight = j_f32(o.get("zLossWeight"), c.z_loss_weight);
            c.chunked_ce_tokens = j_usize(o.get("chunkedCeTokens"), c.chunked_ce_tokens);
            c.engram_buckets = j_usize(o.get("engramBuckets"), c.engram_buckets);
            c.engram_dim = j_usize(o.get("engramDim"), c.engram_dim);
            c.engram_layer = j_usize(o.get("engramLayer"), c.engram_layer);
            c.emb_shared = j_f32(o.get("embShared"), c.emb_shared);
            c.weight_tying = j_bool(o.get("weightTying"), c.weight_tying);
        }
        if let Some(gb) = md.get("engramParams").and_then(|v| v.as_u64())
            && c.engram_buckets > 0
            && (gb as usize) == c.engram_buckets * c.engram_dim
        {
            // consistent
        }
        c
    }

    pub fn engram_layer_idx(&self) -> usize {
        self.engram_layer.clamp(1, self.num_entry.max(1)) - 1
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn n_rep(&self) -> usize {
        self.n_heads / self.n_kv_heads.max(1)
    }

    pub fn effective_layers(&self) -> usize {
        self.num_entry + self.num_core * self.num_loops + self.num_exit
    }

    pub fn engram_numel(&self) -> usize {
        self.engram_buckets * self.engram_dim
    }
}

/// Which variant a physical block is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V17BlockKind {
    Entry,
    Core,
    Exit,
}

#[derive(Clone, Debug)]
pub struct V17BlockOffsets {
    /// Shown in `Debug` output (CROWDGPT_V17_LAYOUT); the flags below drive the engine.
    #[allow(dead_code)]
    pub kind: V17BlockKind,
    pub use_deltanet: bool,
    pub has_film: bool,
    pub accept_value_residual: bool,
    pub has_qk_norm: bool,
    /// Direct parameters (registered before children in `named_parameters`).
    pub loop_film_attn: Option<P>,
    pub loop_film_mlp: Option<P>,
    pub v_res_alpha: Option<P>,
    pub norm1_w: P,
    pub norm2_w: P,
    // GQA branch
    pub q_w: Option<P>,
    pub k_w: Option<P>,
    pub v_w: Option<P>,
    pub o_w: Option<P>,
    pub q_norm: Option<P>,
    pub k_norm: Option<P>,
    // DeltaNet branch
    pub dn_q: Option<P>,
    pub dn_k: Option<P>,
    pub dn_v: Option<P>,
    pub dn_g: Option<P>,
    pub dn_alpha_w: Option<P>,
    pub dn_alpha_b: Option<P>,
    pub dn_beta_w: Option<P>,
    pub dn_beta_b: Option<P>,
    pub dn_o_norm: Option<P>,
    pub dn_proj: Option<P>,
    // MLP
    pub gate_w: P,
    pub up_w: P,
    pub down_w: P,
}

impl V17BlockOffsets {}

#[derive(Clone, Debug)]
pub struct V17Offsets {
    pub cfg: V17Config,
    pub embed: P,
    pub entry: Vec<V17BlockOffsets>,
    pub core: Vec<V17BlockOffsets>,
    pub exit: Vec<V17BlockOffsets>,
    pub loop_emb: P,
    pub loop_alpha: P,
    pub loop_norm_w: P,
    pub norm_w: P,
    pub mtp_norm_h: Option<P>,
    pub mtp_norm_e: Option<P>,
    pub mtp_proj: Option<P>,
    pub mtp_out_norm: Option<P>,
    pub engram_gate: Option<P>,
    pub engram_norm: Option<P>,
    pub engram_proj: Option<P>,
    /// All server-visible parameters: (offset, len, apply weight decay).
    pub all: Vec<(P, bool)>,
    pub total: usize,
}

impl V17Offsets {
    pub fn new(cfg: V17Config) -> Self {
        let mut cur = 0usize;
        let mut all: Vec<(P, bool)> = Vec::new();
        let mut push = |len: usize, wd: bool| -> P {
            let p = P { off: cur, len };
            cur += len;
            all.push((p, wd));
            p
        };
        let d = cfg.dim;
        let mlp = cfg.mlp_hidden;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let eps = cfg.rms_eps;
        let _ = eps;

        let embed = push(cfg.vocab * d, false);

        let build_block = |kind: V17BlockKind,
                           is_core: bool,
                           accept_vres: bool,
                           use_dn: bool,
                           push: &mut dyn FnMut(usize, bool) -> P|
         -> V17BlockOffsets {
            let has_film = is_core && cfg.use_loop_film;
            let use_deltanet = use_dn && cfg.use_deltanet;
            let has_qk_norm = !use_deltanet && cfg.qk_norm;
            let accept_value_residual = accept_vres && cfg.use_value_residual && !use_deltanet;

            // Direct parameters first (named_parameters order).
            let loop_film_attn = if has_film {
                Some(push(cfg.max_loops * d, false))
            } else {
                None
            };
            let loop_film_mlp = if has_film {
                Some(push(cfg.max_loops * d, false))
            } else {
                None
            };
            // v_res_alpha is a direct parameter on GQA blocks that accept value residual.
            let v_res_alpha = if accept_value_residual {
                Some(push(1, false))
            } else {
                None
            };
            // Child modules in registration order.
            let norm1_w = push(d, false);
            let norm2_w = push(d, false);
            let mut q_w = None;
            let mut k_w = None;
            let mut v_w = None;
            let mut o_w = None;
            let mut q_norm = None;
            let mut k_norm = None;
            let mut dn_q = None;
            let mut dn_k = None;
            let mut dn_v = None;
            let mut dn_g = None;
            let mut dn_alpha_w = None;
            let mut dn_alpha_b = None;
            let mut dn_beta_w = None;
            let mut dn_beta_b = None;
            let mut dn_o_norm = None;
            let mut dn_proj = None;
            if use_deltanet {
                dn_q = Some(push(qd * d, true));
                dn_k = Some(push(qd * d, true));
                dn_v = Some(push(qd * d, true));
                dn_g = Some(push(qd * d, true));
                // alpha_proj / beta_proj (weight and bias) are excluded from weight decay.
                dn_alpha_w = Some(push(cfg.n_heads * d, false));
                dn_alpha_b = Some(push(cfg.n_heads, false));
                dn_beta_w = Some(push(cfg.n_heads * d, false));
                dn_beta_b = Some(push(cfg.n_heads, false));
                dn_o_norm = Some(push(cfg.head_dim, false));
                dn_proj = Some(push(d * qd, true));
            } else {
                q_w = Some(push(qd * d, true));
                k_w = Some(push(kvd * d, true));
                v_w = Some(push(kvd * d, true));
                o_w = Some(push(d * qd, true));
                if has_qk_norm {
                    q_norm = Some(push(cfg.head_dim, false));
                    k_norm = Some(push(cfg.head_dim, false));
                }
            }
            let gate_w = push(mlp * d, true);
            let up_w = push(mlp * d, true);
            let down_w = push(d * mlp, true);
            V17BlockOffsets {
                kind,
                use_deltanet,
                has_film,
                accept_value_residual,
                has_qk_norm,
                loop_film_attn,
                loop_film_mlp,
                v_res_alpha,
                norm1_w,
                norm2_w,
                q_w,
                k_w,
                v_w,
                o_w,
                q_norm,
                k_norm,
                dn_q,
                dn_k,
                dn_v,
                dn_g,
                dn_alpha_w,
                dn_alpha_b,
                dn_beta_w,
                dn_beta_b,
                dn_o_norm,
                dn_proj,
                gate_w,
                up_w,
                down_w,
            }
        };

        let mut entry = Vec::with_capacity(cfg.num_entry);
        for i in 0..cfg.num_entry {
            entry.push(build_block(
                V17BlockKind::Entry,
                false,
                i > 0,
                false,
                &mut push,
            ));
        }
        let mut core = Vec::with_capacity(cfg.num_core);
        for i in 0..cfg.num_core {
            let use_dn = cfg.use_deltanet && ((i + 1) % cfg.deltanet_full_every != 0);
            core.push(build_block(
                V17BlockKind::Core,
                true,
                true,
                use_dn,
                &mut push,
            ));
        }
        let mut exit = Vec::with_capacity(cfg.num_exit);
        for _ in 0..cfg.num_exit {
            exit.push(build_block(
                V17BlockKind::Exit,
                false,
                true,
                false,
                &mut push,
            ));
        }

        // Loop conditioner: direct params loop_emb, loop_alpha then child loop_norm.
        let loop_emb = push(cfg.max_loops * d, false);
        let loop_alpha = push(cfg.max_loops, false);
        let loop_norm_w = push(d, false);

        // Final norm.
        let norm_w = push(d, false);

        // MTP head (only when mtpWeight > 0).
        let (mtp_norm_h, mtp_norm_e, mtp_proj, mtp_out_norm) = if cfg.mtp_weight > 0.0 {
            (
                Some(push(d, false)),
                Some(push(d, false)),
                Some(push(d * 2 * d, true)),
                Some(push(d, false)),
            )
        } else {
            (None, None, None, None)
        };

        // Engram module: direct gate param, then child norm and proj. Table is local only.
        let (engram_gate, engram_norm, engram_proj) = if cfg.engram_buckets > 0 {
            (
                Some(push(1, false)),
                Some(push(cfg.engram_dim, false)),
                Some(push(d * cfg.engram_dim, true)),
            )
        } else {
            (None, None, None)
        };

        Self {
            cfg,
            embed,
            entry,
            core,
            exit,
            loop_emb,
            loop_alpha,
            loop_norm_w,
            norm_w,
            mtp_norm_h,
            mtp_norm_e,
            mtp_proj,
            mtp_out_norm,
            engram_gate,
            engram_norm,
            engram_proj,
            all,
            total: cur,
        }
    }

    /// SPK3 control spans `(start, size)` in model order: every server
    /// parameter with at most `V17_SPK3_MAX_CONTROL_SIZE` elements.
    pub fn spk3_ranges(&self) -> Vec<(u32, u32)> {
        self.all
            .iter()
            .filter(|(p, _)| p.len <= V17_SPK3_MAX_CONTROL_SIZE)
            .map(|(p, _)| (p.off as u32, p.len as u32))
            .collect()
    }

    #[cfg(test)]
    pub fn spk3_controls_numel(&self) -> usize {
        self.all
            .iter()
            .filter(|(p, _)| p.len <= V17_SPK3_MAX_CONTROL_SIZE)
            .map(|(p, _)| p.len)
            .sum()
    }

    #[cfg(test)]
    pub fn validate_spk3_layout(&self) -> Result<()> {
        if self.total != V17_MODEL_NUMEL {
            bail!(
                "v1.7 layout has {} parameters, expected {V17_MODEL_NUMEL}",
                self.total
            );
        }
        let ranges = self.spk3_ranges();
        if ranges.len() != 124 || self.spk3_controls_numel() != V17_CONTROLS_NUMEL {
            bail!(
                "unexpected SPK3 controls: {} spans / {} values",
                ranges.len(),
                self.spk3_controls_numel()
            );
        }
        let mut raw = Vec::with_capacity(ranges.len() * 8);
        for (s, n) in &ranges {
            raw.extend_from_slice(&s.to_le_bytes());
            raw.extend_from_slice(&n.to_le_bytes());
        }
        let digest = sha256_hex(&raw);
        if digest != V17_SPK3_LAYOUT {
            bail!("SPK3 layout digest mismatch: {digest}");
        }
        Ok(())
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Model parameter size/engram numel from task metadata, falling back to the
/// v1.7 defaults.
pub fn v17_sizes(md: &Value) -> (usize, usize) {
    let cfg = V17Config::from_meta(md);
    let model = md
        .get("modelSize")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(V17_MODEL_NUMEL);
    let engram = md
        .get("engramParams")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(cfg.engram_numel());
    (model, engram)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_layout_matches_spk3_digest() {
        let offs = V17Offsets::new(V17Config::default());
        assert_eq!(offs.total, V17_MODEL_NUMEL);
        assert_eq!(offs.all.len(), 285);
        assert_eq!(offs.spk3_ranges().len(), 124);
        assert_eq!(offs.spk3_controls_numel(), V17_CONTROLS_NUMEL);
        offs.validate_spk3_layout().unwrap();
    }

    #[test]
    fn detects_v17_metadata() {
        assert!(is_v17_cfg(&serde_json::json!({"architecture": "CrowdV17"})));
        assert!(is_v17_cfg(&serde_json::json!({"modelVersion": "v1.7"})));
        assert!(!is_v17_cfg(&serde_json::json!({"architecture": "SotaGPT"})));
        assert!(task_is_v17(&serde_json::json!({
            "modelConfig": {"architecture": "CrowdV17"}
        })));
    }
}
