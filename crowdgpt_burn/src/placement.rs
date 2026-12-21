//! Where the model's pieces go, from the memory the device has: client.py's
//! planner (`_plan_placement` and the helpers around it), with its formulas and
//! constants. The sizes are those of torch's training step in fp32 with fp32
//! AdamW, the only kind crowdgpt-burn trains.

use std::str::FromStr;

use burn::tensor::Device;

use crate::memory;
use crate::model::{Layout, ModelConfig};

const GIB: f64 = (1u64 << 30) as f64;
/// `SAFETY_MARGIN_GB`
const SAFETY_MARGIN_GB: f64 = 1.0;
/// `ALLOCATOR_RESERVE_GB`
const ALLOCATOR_RESERVE_GB: f64 = 0.5;
/// `PLACEMENT_SAFETY_GB`
const PLACEMENT_SAFETY_GB: f64 = 1.0;
/// `UMA_VRAM_SHARE_DEFAULT`: the share of system RAM an integrated GPU may plan with.
const UMA_VRAM_SHARE: f64 = 0.75;
/// `LOSS_CHUNK`
pub const LOSS_CHUNK: usize = 256;
/// `ALLOWED_BATCH_SIZES`
const BATCH_SIZES: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
/// Bytes of an fp32 activation, `_act_bytes_override` without autocast.
const ACT_BYTES: i64 = 4;
/// fp32 AdamW's two moments.
const OPT_BYTES: i64 = 8;

/// `memory_config["ram_gb"]` when nothing could be measured.
pub const UNMEASURED_GB: f64 = 12.0;

/// `_plan_placement`'s answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub head_gpu: bool,
    /// Blocks `0..gpu_layers` live on the device; the others are streamed from host RAM.
    pub gpu_layers: usize,
    pub loss_chunk: usize,
}

/// `_bytes_per_block_params`, which counts parameters despite its name.
fn block_params(c: &ModelConfig) -> i64 {
    let ModelConfig {
        dim,
        n_heads,
        n_kv_heads,
        head_dim,
        mlp_hidden,
        ..
    } = *c;
    (dim * 2
        + dim * n_heads * head_dim
        + 2 * dim * n_kv_heads * head_dim
        + dim * dim
        + dim * 2
        + 3 * dim * mlp_hidden) as i64
}

fn head_params(c: &ModelConfig) -> i64 {
    (c.vocab_size * c.dim) as i64
}

fn gib(gb: f64) -> i64 {
    (gb * GIB) as i64
}

/// Activations of one layer's working set, `bs * sl * (DIM * 12 + MLP_HIDDEN * 3) * 4`.
fn layer_activations(c: &ModelConfig, bs: usize, sl: usize) -> i64 {
    (bs * sl * (c.dim * 12 + c.mlp_hidden * 3) * 4) as i64
}

/// `estimate_vram_bytes`: everything on the device.
pub fn estimate_vram_bytes(c: &ModelConfig, bs: usize, sl: usize) -> i64 {
    let per_param = 4 + 4 + OPT_BYTES;
    let act = (c.n_layers * bs * sl * c.dim * 4) as i64 + layer_activations(c, bs, sl);
    let loss = (bs * LOSS_CHUNK * c.vocab_size * 4) as i64;
    let params = head_params(c) + c.n_layers as i64 * block_params(c);
    params * per_param + act + loss + gib(ALLOCATOR_RESERVE_GB)
}

/// `_placement_budget_gb`
pub fn placement_budget_gb(ram_gb: f64) -> f64 {
    (ram_gb - PLACEMENT_SAFETY_GB).max(0.25)
}

/// `_plan_placement` on an accelerator; on the CPU everything stays where it is.
/// `offload` keeps the optimizer state in host RAM.
pub fn plan(c: &ModelConfig, budget_gb: f64, bs: usize, sl: usize, offload: bool) -> Plan {
    let budget = gib(budget_gb.max(0.0));
    let per_block = block_params(c);
    let layers = c.n_layers as i64;
    let opt = if offload { 0 } else { OPT_BYTES };
    let fixed_cost = |lc: usize| {
        (c.n_layers * bs * sl * c.dim * 4) as i64
            + layer_activations(c, bs, sl)
            + per_block * ACT_BYTES * 2
            + (bs * lc * c.vocab_size * 4 * 3) as i64
            + gib(ALLOCATOR_RESERVE_GB)
    };
    let block_resident = per_block * (4 + 4 + opt);
    let head_resident = head_params(c) * (4 + 4 + opt);
    let head_stream = head_params(c) * ACT_BYTES * 2;
    let mut loss_chunk = LOSS_CHUNK;
    while loss_chunk > 32 && budget - fixed_cost(loss_chunk) <= head_stream {
        loss_chunk /= 2;
    }
    let remaining = budget - fixed_cost(loss_chunk);
    let (mut head_gpu, mut n) = (false, 0);
    if remaining > head_stream {
        n = ((remaining - head_stream) / block_resident).clamp(0, layers);
        if n == layers && remaining >= layers * block_resident + head_resident {
            head_gpu = true;
        } else if remaining >= head_resident + block_resident {
            // Keeping the head on the device costs less than copying it there every step.
            n = ((remaining - head_resident) / block_resident).clamp(0, layers - 1);
            head_gpu = true;
        }
    }
    Plan {
        head_gpu,
        gpu_layers: n as usize,
        loss_chunk,
    }
}

/// `recommend_batch_size` with fp32 AdamW: the largest batch the whole model
/// fits with. client.py caps it at 2 on the CPU.
pub fn recommend_batch_size(c: &ModelConfig, ram_gb: f64, sl: usize, cpu: bool) -> usize {
    let budget = gib(ram_gb);
    let best = BATCH_SIZES
        .into_iter()
        .take_while(|&bs| estimate_vram_bytes(c, bs, sl) <= budget)
        .last()
        .unwrap_or(1);
    if cpu { best.min(2) } else { best }
}

/// `_cohort_predegrade`: the pool's batch is more than this device was estimated
/// to hold, so the head goes to host RAM.
pub fn predegrade(target_bs: usize, estimate: usize) -> bool {
    target_bs > estimate
}

/// `_initial_use_ckpt`: whether the backward recomputes each block. Only a model
/// wholly on the device, with room for every layer's activations, skips it. The
/// engram table stays in host RAM, as client.py keeps it off ROCm.
pub fn recompute_blocks(
    c: &ModelConfig,
    plan: Plan,
    cpu: bool,
    bs: usize,
    sl: usize,
    ram_gb: f64,
) -> bool {
    if cpu || plan.gpu_layers < c.n_layers || !plan.head_gpu {
        return true;
    }
    // `_can_disable_checkpoint`, with `_checkpoint_extra_bytes`.
    let spare = gib(ram_gb.max(0.0)) - estimate_vram_bytes(c, bs, sl);
    let extra = (c.n_layers as i64 - 1) * layer_activations(c, bs, sl);
    !(spare as f64 > 1.25 * extra.max(0) as f64)
}

/// `cache_streamed_params`: a streamed block's device copy is kept from the
/// forward for the recompute when the device has room to spare.
pub fn cache_streamed(
    c: &ModelConfig,
    gpu_layers: usize,
    cpu: bool,
    bs: usize,
    sl: usize,
    ram_gb: f64,
) -> bool {
    !cpu && gpu_layers < c.n_layers
        && ram_gb * GIB - estimate_vram_bytes(c, bs, sl) as f64 > 2.5 * GIB
}

/// What client.py settles when it builds the model for a task.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub layout: Layout,
    pub loss_chunk: usize,
    /// `recommend_batch_size`: the task's `declaredBatchSize`.
    pub estimate: usize,
    /// The pool's batch is more than `estimate`.
    pub predegraded: bool,
}

/// `_build_model`'s placement in a pool round: `_plan_placement` at the pool's
/// batch, the head moved to host RAM when that batch is more than this device
/// was estimated to hold, then the recompute and cache choices. On the CPU
/// everything stays in RAM, which is the device.
pub fn place(c: &ModelConfig, ram_gb: f64, cpu: bool, bs: usize, sl: usize) -> Placed {
    let estimate = recommend_batch_size(c, ram_gb, sl, cpu);
    let predegraded = predegrade(bs, estimate);
    if cpu {
        return Placed {
            layout: Layout::DEVICE,
            loss_chunk: LOSS_CHUNK,
            estimate,
            predegraded,
        };
    }
    let plan = plan(c, placement_budget_gb(ram_gb), bs, sl, false);
    let head_gpu = plan.head_gpu && !predegraded;
    let layout = Layout {
        head_on_device: head_gpu,
        blocks_on_device: plan.gpu_layers,
        offload: false,
        offloaded_blocks: 0,
        recompute: recompute_blocks(c, Plan { head_gpu, ..plan }, cpu, bs, sl, ram_gb),
        cache_streamed: cache_streamed(c, plan.gpu_layers, cpu, bs, sl, ram_gb),
    };
    Placed {
        layout,
        loss_chunk: plan.loss_chunk,
        estimate,
        predegraded,
    }
}

/// For the log: where the pieces went.
pub fn describe(layout: &Layout, layers: usize) -> String {
    let head = if layout.head_on_device {
        "on the device"
    } else {
        "in host RAM"
    };
    let blocks = layout.blocks_on_device.min(layers);
    let optimizer = if layout.offload {
        " with AdamW in host RAM"
    } else {
        ""
    };
    let recompute = if layout.recompute {
        "recomputed"
    } else {
        "kept"
    };
    let cached = if layout.cache_streamed {
        ", streamed copies cached"
    } else {
        ""
    };
    format!(
        "head {head}, {blocks}/{layers} blocks on the device{optimizer}, activations {recompute}{cached}"
    )
}

/// `--layout`: client.py's planner, or a fixed layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    /// client.py's planner, from the device's memory.
    Auto,
    /// Head and optimizers in host RAM, every block on the device: for 4 GB cards.
    Offload,
    /// Fixed layouts, to check that each trains alike.
    Device,
    Kept,
    Streamed,
    Cached,
    Mixed,
    /// Planner with the measured budget, keeping the head on device whenever it fits.
    Head,
    /// Whole model on device when the measured budget can hold it; otherwise Auto.
    Max,
}

impl FromStr for Choice {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        Ok(match text {
            "auto" => Self::Auto,
            "offload" => Self::Offload,
            "device" => Self::Device,
            "kept" => Self::Kept,
            "streamed" => Self::Streamed,
            "cached" => Self::Cached,
            "mixed" => Self::Mixed,
            "head" => Self::Head,
            "max" => Self::Max,
            _ => {
                return Err(
                    "expected auto, offload, device, kept, streamed, cached, mixed, head or max"
                        .into(),
                );
            }
        })
    }
}

impl Choice {
    pub fn place(self, c: &ModelConfig, ram_gb: f64, cpu: bool, bs: usize, sl: usize) -> Placed {
        let auto = place(c, ram_gb, cpu, bs, sl);
        let streamed = Layout {
            head_on_device: false,
            blocks_on_device: 0,
            ..Layout::DEVICE
        };
        let layout = match self {
            Self::Auto => return auto,
            Self::Offload => Layout::OFFLOAD,
            Self::Device => Layout::DEVICE,
            Self::Kept => Layout {
                recompute: false,
                ..Layout::DEVICE
            },
            Self::Streamed => streamed,
            Self::Cached => Layout {
                cache_streamed: true,
                ..streamed
            },
            Self::Mixed => Layout {
                blocks_on_device: c.n_layers / 2,
                ..Layout::DEVICE
            },
            Self::Head => {
                if cpu {
                    return auto;
                }
                let plan = plan(c, ram_gb, bs, sl, false);
                let head_gpu = plan.head_gpu;
                Layout {
                    head_on_device: head_gpu,
                    blocks_on_device: plan.gpu_layers,
                    offload: false,
                    offloaded_blocks: 0,
                    recompute: recompute_blocks(c, Plan { head_gpu, ..plan }, cpu, bs, sl, ram_gb),
                    cache_streamed: cache_streamed(c, plan.gpu_layers, cpu, bs, sl, ram_gb),
                }
            }
            Self::Max => {
                if cpu {
                    return auto;
                }
                let whole_gb = estimate_vram_bytes(c, bs, sl) as f64 / GIB;
                if ram_gb >= whole_gb {
                    Layout::DEVICE
                } else if ram_gb >= 8.0 {
                    // All blocks on the device; offload block optimizers to host RAM.
                    Layout {
                        offloaded_blocks: c.n_layers,
                        ..Layout::DEVICE
                    }
                } else {
                    return auto;
                }
            }
        };
        let loss_chunk = match self {
            Self::Head => plan(c, ram_gb, bs, sl, false).loss_chunk,
            _ => LOSS_CHUNK,
        };
        Placed {
            layout,
            loss_chunk,
            ..auto
        }
    }
}

/// `--vram-gb` and `--layout`.
#[derive(Clone, Copy, clap::Args)]
// Its own group name: every command that flattens it is an `Args` too, and clap's debug
// checks refuse two groups of one name.
#[group(id = "placement")]
pub struct Args {
    /// At most this much GPU memory to plan with, in GB; it is measured, as client.py does.
    /// The coordinator gives a pool 500 steps per 8 GB of its smallest member's
    #[arg(long)]
    vram_gb: Option<f64>,

    /// auto: client.py's placement for the device's memory; offload: the head and the
    /// optimizers in host RAM and every block on the GPU, the layout for 4 GB cards
    #[arg(long, default_value = "auto")]
    pub layout: Choice,
}

impl Args {
    /// `memory_config["ram_gb"]` for `device`, after `--vram-gb`.
    pub fn memory(&self, device: &Device) -> f64 {
        let gb = capped(memory::measure(device), self.vram_gb);
        log::info!("Placement budget: {gb:.2} GB");
        gb
    }
}

/// `auto_detect_vram_budget` for a GPU: the smaller of its total and free memory
/// less the margins, and for an integrated GPU no more than its share of system RAM.
pub fn usable_gb(total: u64, free: u64, integrated_ram: Option<u64>) -> f64 {
    let (total, free) = (total as f64 / GIB, free as f64 / GIB);
    let mut usable = (total.min(free) - SAFETY_MARGIN_GB - ALLOCATOR_RESERVE_GB).max(0.25);
    if let Some(ram) = integrated_ram {
        let ceiling = ram as f64 * UMA_VRAM_SHARE / GIB;
        usable = usable.min(ceiling - SAFETY_MARGIN_GB).max(0.25);
    }
    round2(usable)
}

/// `auto_detect_vram_budget` on the CPU, from psutil's available memory.
pub fn cpu_gb(available: u64) -> f64 {
    round2((available as f64 / GIB - SAFETY_MARGIN_GB).max(0.5))
}

/// `apply_vram_override`: `--vram-gb` can only lower the measured memory.
pub fn capped(measured: f64, cap: Option<f64>) -> f64 {
    match cap {
        Some(cap) if cap > 0.0 => round2(measured.min(cap)),
        _ => measured,
    }
}

/// Python's `round(x, 2)`: both pick the decimal nearest the float's exact value.
fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().expect("a formatted float parses")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real() -> ModelConfig {
        ModelConfig::default()
    }

    #[test]
    fn max_offloads_block_optimizers_when_the_whole_model_does_not_fit() {
        let c = real();
        let tight = Choice::Max.place(&c, 9.25, false, 2, 2048);
        assert_eq!(tight.layout.blocks_on_device, usize::MAX);
        assert!(tight.layout.head_on_device);
        assert_eq!(tight.layout.offloaded_blocks, c.n_layers);
        let roomy = Choice::Max.place(&c, 12.0, false, 2, 2048);
        assert_eq!(roomy.layout.offloaded_blocks, 0);
        assert_eq!(roomy.layout.blocks_on_device, usize::MAX);
    }

    /// From client.py: `memory_config["ram_gb"]`, batch, offload => `_plan_placement`
    /// at seq 2048 with `_placement_budget_gb()`.
    #[rustfmt::skip]
    const PLANS: &[(f64, usize, bool, bool, usize, usize)] = &[
            (0.25, 1, false, false, 0, 32), (0.25, 1, true, false, 0, 32), (0.25, 2, false, false, 0, 32),
            (0.25, 2, true, false, 0, 32), (0.25, 4, false, false, 0, 32), (0.25, 4, true, false, 0, 32),
            (1.0, 1, false, false, 0, 32), (1.0, 1, true, false, 0, 32), (1.0, 2, false, false, 0, 32),
            (1.0, 2, true, false, 0, 32), (1.0, 4, false, false, 0, 32), (1.0, 4, true, false, 0, 32),
            (2.5, 1, false, false, 0, 32), (2.5, 1, true, false, 0, 32), (2.5, 2, false, false, 0, 32),
            (2.5, 2, true, false, 0, 32), (2.5, 4, false, false, 0, 32), (2.5, 4, true, false, 0, 32),
            (3.7, 1, false, false, 0, 32), (3.7, 1, true, false, 0, 32), (3.7, 2, false, false, 0, 32),
            (3.7, 2, true, false, 0, 32), (3.7, 4, false, false, 0, 32), (3.7, 4, true, false, 0, 32),
            (4.5, 1, false, false, 0, 256), (4.5, 1, true, true, 1, 256), (4.5, 2, false, false, 0, 32),
            (4.5, 2, true, false, 0, 32), (4.5, 4, false, false, 0, 32), (4.5, 4, true, false, 0, 32),
            (6.5, 1, false, true, 1, 256), (6.5, 1, true, true, 16, 256), (6.5, 2, false, false, 4, 256),
            (6.5, 2, true, true, 9, 256), (6.5, 4, false, false, 1, 128), (6.5, 4, true, true, 2, 128),
            (8.0, 1, false, true, 7, 256), (8.0, 1, true, true, 24, 256), (8.0, 2, false, true, 4, 256),
            (8.0, 2, true, true, 21, 256), (8.0, 4, false, false, 3, 256), (8.0, 4, true, true, 7, 256),
            (10.5, 1, false, true, 16, 256), (10.5, 1, true, true, 24, 256), (10.5, 2, false, true, 13, 256),
            (10.5, 2, true, true, 24, 256), (10.5, 4, false, true, 6, 256), (10.5, 4, true, true, 24, 256),
            (12.0, 1, false, true, 22, 256), (12.0, 1, true, true, 24, 256), (12.0, 2, false, true, 19, 256),
            (12.0, 2, true, true, 24, 256), (12.0, 4, false, true, 12, 256), (12.0, 4, true, true, 24, 256),
            (14.5, 1, false, true, 24, 256), (14.5, 1, true, true, 24, 256), (14.5, 2, false, true, 24, 256),
            (14.5, 2, true, true, 24, 256), (14.5, 4, false, true, 21, 256), (14.5, 4, true, true, 24, 256),
            (16.3, 1, false, true, 24, 256), (16.3, 1, true, true, 24, 256), (16.3, 2, false, true, 24, 256),
            (16.3, 2, true, true, 24, 256), (16.3, 4, false, true, 24, 256), (16.3, 4, true, true, 24, 256),
            (22.5, 1, false, true, 24, 256), (22.5, 1, true, true, 24, 256), (22.5, 2, false, true, 24, 256),
            (22.5, 2, true, true, 24, 256), (22.5, 4, false, true, 24, 256), (22.5, 4, true, true, 24, 256),
            (30.5, 1, false, true, 24, 256), (30.5, 1, true, true, 24, 256), (30.5, 2, false, true, 24, 256),
            (30.5, 2, true, true, 24, 256), (30.5, 4, false, true, 24, 256), (30.5, 4, true, true, 24, 256),
            (46.5, 1, false, true, 24, 256), (46.5, 1, true, true, 24, 256), (46.5, 2, false, true, 24, 256),
            (46.5, 2, true, true, 24, 256), (46.5, 4, false, true, 24, 256), (46.5, 4, true, true, 24, 256),
            (78.5, 1, false, true, 24, 256), (78.5, 1, true, true, 24, 256), (78.5, 2, false, true, 24, 256),
            (78.5, 2, true, true, 24, 256), (78.5, 4, false, true, 24, 256), (78.5, 4, true, true, 24, 256),
    ];

    /// From client.py's pool round and `SotaGPT.__init__`, composed alike: ram_gb, bs,
    /// seq, CPU => head on the device, blocks on the device, loss chunk, recompute,
    /// cache streamed blocks, `recommend_batch_size`, predegraded.
    #[rustfmt::skip]
    const PLACES: &[(f64, usize, usize, bool, bool, usize, usize, bool, bool, usize, bool)] = &[
            (0.25, 1, 2048, false, false, 0, 32, true, false, 1, false), (0.25, 1, 2048, true, false, 0, 256, true, false, 1, false),
            (0.25, 2, 2048, false, false, 0, 32, true, false, 1, true), (0.25, 2, 2048, true, false, 0, 256, true, false, 1, true),
            (0.25, 4, 2048, false, false, 0, 32, true, false, 1, true), (0.25, 4, 2048, true, false, 0, 256, true, false, 1, true),
            (0.25, 2, 512, false, false, 0, 32, true, false, 1, true), (0.25, 2, 512, true, false, 0, 256, true, false, 1, true),
            (0.25, 8, 2048, false, false, 0, 32, true, false, 1, true), (0.25, 8, 2048, true, false, 0, 256, true, false, 1, true),
            (2.5, 1, 2048, false, false, 0, 32, true, false, 1, false), (2.5, 1, 2048, true, false, 0, 256, true, false, 1, false),
            (2.5, 2, 2048, false, false, 0, 32, true, false, 1, true), (2.5, 2, 2048, true, false, 0, 256, true, false, 1, true),
            (2.5, 4, 2048, false, false, 0, 32, true, false, 1, true), (2.5, 4, 2048, true, false, 0, 256, true, false, 1, true),
            (2.5, 2, 512, false, false, 0, 32, true, false, 1, true), (2.5, 2, 512, true, false, 0, 256, true, false, 1, true),
            (2.5, 8, 2048, false, false, 0, 32, true, false, 1, true), (2.5, 8, 2048, true, false, 0, 256, true, false, 1, true),
            (4.5, 1, 2048, false, false, 0, 256, true, false, 1, false), (4.5, 1, 2048, true, false, 0, 256, true, false, 1, false),
            (4.5, 2, 2048, false, false, 0, 32, true, false, 1, true), (4.5, 2, 2048, true, false, 0, 256, true, false, 1, true),
            (4.5, 4, 2048, false, false, 0, 32, true, false, 1, true), (4.5, 4, 2048, true, false, 0, 256, true, false, 1, true),
            (4.5, 2, 512, false, false, 0, 256, true, false, 1, true), (4.5, 2, 512, true, false, 0, 256, true, false, 1, true),
            (4.5, 8, 2048, false, false, 0, 32, true, false, 1, true), (4.5, 8, 2048, true, false, 0, 256, true, false, 1, true),
            (6.5, 1, 2048, false, true, 1, 256, true, false, 1, false), (6.5, 1, 2048, true, false, 0, 256, true, false, 1, false),
            (6.5, 2, 2048, false, false, 4, 256, true, false, 1, true), (6.5, 2, 2048, true, false, 0, 256, true, false, 1, true),
            (6.5, 4, 2048, false, false, 1, 128, true, false, 1, true), (6.5, 4, 2048, true, false, 0, 256, true, false, 1, true),
            (6.5, 2, 512, false, false, 1, 256, true, false, 1, true), (6.5, 2, 512, true, false, 0, 256, true, false, 1, true),
            (6.5, 8, 2048, false, false, 0, 32, true, false, 1, true), (6.5, 8, 2048, true, false, 0, 256, true, false, 1, true),
            (8.0, 1, 2048, false, true, 7, 256, true, false, 1, false), (8.0, 1, 2048, true, false, 0, 256, true, false, 1, false),
            (8.0, 2, 2048, false, false, 4, 256, true, false, 1, true), (8.0, 2, 2048, true, false, 0, 256, true, false, 1, true),
            (8.0, 4, 2048, false, false, 3, 256, true, false, 1, true), (8.0, 4, 2048, true, false, 0, 256, true, false, 1, true),
            (8.0, 2, 512, false, false, 6, 256, true, false, 1, true), (8.0, 2, 512, true, false, 0, 256, true, false, 1, true),
            (8.0, 8, 2048, false, false, 1, 32, true, false, 1, true), (8.0, 8, 2048, true, false, 0, 256, true, false, 1, true),
            (10.5, 1, 2048, false, true, 16, 256, true, false, 1, false), (10.5, 1, 2048, true, false, 0, 256, true, false, 1, false),
            (10.5, 2, 2048, false, false, 13, 256, true, false, 1, true), (10.5, 2, 2048, true, false, 0, 256, true, false, 1, true),
            (10.5, 4, 2048, false, false, 6, 256, true, false, 1, true), (10.5, 4, 2048, true, false, 0, 256, true, false, 1, true),
            (10.5, 2, 512, false, false, 16, 256, true, false, 1, true), (10.5, 2, 512, true, false, 0, 256, true, false, 1, true),
            (10.5, 8, 2048, false, false, 5, 128, true, false, 1, true), (10.5, 8, 2048, true, false, 0, 256, true, false, 1, true),
            (12.0, 1, 2048, false, true, 22, 256, true, false, 2, false), (12.0, 1, 2048, true, false, 0, 256, true, false, 2, false),
            (12.0, 2, 2048, false, true, 19, 256, true, false, 2, false), (12.0, 2, 2048, true, false, 0, 256, true, false, 2, false),
            (12.0, 4, 2048, false, false, 12, 256, true, false, 2, true), (12.0, 4, 2048, true, false, 0, 256, true, false, 2, true),
            (12.0, 2, 512, false, true, 21, 256, true, false, 4, false), (12.0, 2, 512, true, false, 0, 256, true, false, 2, false),
            (12.0, 8, 2048, false, false, 4, 256, true, false, 2, true), (12.0, 8, 2048, true, false, 0, 256, true, false, 2, true),
            (14.5, 1, 2048, false, true, 24, 256, true, false, 4, false), (14.5, 1, 2048, true, false, 0, 256, true, false, 2, false),
            (14.5, 2, 2048, false, true, 24, 256, true, false, 4, false), (14.5, 2, 2048, true, false, 0, 256, true, false, 2, false),
            (14.5, 4, 2048, false, true, 21, 256, true, false, 4, false), (14.5, 4, 2048, true, false, 0, 256, true, false, 2, true),
            (14.5, 2, 512, false, true, 24, 256, false, false, 8, false), (14.5, 2, 512, true, false, 0, 256, true, false, 2, false),
            (14.5, 8, 2048, false, false, 7, 256, true, false, 4, true), (14.5, 8, 2048, true, false, 0, 256, true, false, 2, true),
            (16.3, 1, 2048, false, true, 24, 256, true, false, 8, false), (16.3, 1, 2048, true, false, 0, 256, true, false, 2, false),
            (16.3, 2, 2048, false, true, 24, 256, true, false, 8, false), (16.3, 2, 2048, true, false, 0, 256, true, false, 2, false),
            (16.3, 4, 2048, false, true, 24, 256, true, false, 8, false), (16.3, 4, 2048, true, false, 0, 256, true, false, 2, true),
            (16.3, 2, 512, false, true, 24, 256, false, false, 16, false), (16.3, 2, 512, true, false, 0, 256, true, false, 2, false),
            (16.3, 8, 2048, false, true, 14, 256, true, false, 8, false), (16.3, 8, 2048, true, false, 0, 256, true, false, 2, true),
            (22.5, 1, 2048, false, true, 24, 256, false, false, 16, false), (22.5, 1, 2048, true, false, 0, 256, true, false, 2, false),
            (22.5, 2, 2048, false, true, 24, 256, true, false, 16, false), (22.5, 2, 2048, true, false, 0, 256, true, false, 2, false),
            (22.5, 4, 2048, false, true, 24, 256, true, false, 16, false), (22.5, 4, 2048, true, false, 0, 256, true, false, 2, true),
            (22.5, 2, 512, false, true, 24, 256, false, false, 32, false), (22.5, 2, 512, true, false, 0, 256, true, false, 2, false),
            (22.5, 8, 2048, false, true, 24, 256, true, false, 16, false), (22.5, 8, 2048, true, false, 0, 256, true, false, 2, true),
            (30.5, 1, 2048, false, true, 24, 256, false, false, 32, false), (30.5, 1, 2048, true, false, 0, 256, true, false, 2, false),
            (30.5, 2, 2048, false, true, 24, 256, false, false, 32, false), (30.5, 2, 2048, true, false, 0, 256, true, false, 2, false),
            (30.5, 4, 2048, false, true, 24, 256, true, false, 32, false), (30.5, 4, 2048, true, false, 0, 256, true, false, 2, true),
            (30.5, 2, 512, false, true, 24, 256, false, false, 64, false), (30.5, 2, 512, true, false, 0, 256, true, false, 2, false),
            (30.5, 8, 2048, false, true, 24, 256, true, false, 32, false), (30.5, 8, 2048, true, false, 0, 256, true, false, 2, true),
            (46.5, 1, 2048, false, true, 24, 256, false, false, 32, false), (46.5, 1, 2048, true, false, 0, 256, true, false, 2, false),
            (46.5, 2, 2048, false, true, 24, 256, false, false, 32, false), (46.5, 2, 2048, true, false, 0, 256, true, false, 2, false),
            (46.5, 4, 2048, false, true, 24, 256, false, false, 32, false), (46.5, 4, 2048, true, false, 0, 256, true, false, 2, true),
            (46.5, 2, 512, false, true, 24, 256, false, false, 128, false), (46.5, 2, 512, true, false, 0, 256, true, false, 2, false),
            (46.5, 8, 2048, false, true, 24, 256, true, false, 32, false), (46.5, 8, 2048, true, false, 0, 256, true, false, 2, true),
            (78.5, 1, 2048, false, true, 24, 256, false, false, 64, false), (78.5, 1, 2048, true, false, 0, 256, true, false, 2, false),
            (78.5, 2, 2048, false, true, 24, 256, false, false, 64, false), (78.5, 2, 2048, true, false, 0, 256, true, false, 2, false),
            (78.5, 4, 2048, false, true, 24, 256, false, false, 64, false), (78.5, 4, 2048, true, false, 0, 256, true, false, 2, true),
            (78.5, 2, 512, false, true, 24, 256, false, false, 128, false), (78.5, 2, 512, true, false, 0, 256, true, false, 2, false),
            (78.5, 8, 2048, false, true, 24, 256, false, false, 64, false), (78.5, 8, 2048, true, false, 0, 256, true, false, 2, true),
    ];

    #[test]
    fn layouts_are_described() {
        let streamed = Layout {
            head_on_device: false,
            blocks_on_device: 13,
            cache_streamed: true,
            ..Layout::DEVICE
        };
        assert_eq!(
            describe(
                &Layout {
                    recompute: false,
                    ..Layout::DEVICE
                },
                24
            ),
            "head on the device, 24/24 blocks on the device, activations kept"
        );
        assert_eq!(
            describe(&Layout::OFFLOAD, 24),
            "head in host RAM, 24/24 blocks on the device with AdamW in host RAM, activations recomputed"
        );
        assert_eq!(
            describe(&streamed, 24),
            "head in host RAM, 13/24 blocks on the device, activations recomputed, streamed copies cached"
        );
    }

    /// On the CPU the whole model is on the device, which is host RAM.
    #[test]
    fn places_like_client() {
        let real = real();
        for &(
            ram,
            bs,
            sl,
            cpu,
            head,
            blocks,
            loss_chunk,
            recompute,
            cache,
            estimate,
            predegraded,
        ) in PLACES
        {
            let layout = match cpu {
                true => Layout {
                    recompute,
                    ..Layout::DEVICE
                },
                false => Layout {
                    head_on_device: head,
                    blocks_on_device: blocks,
                    offload: false,
                    offloaded_blocks: 0,
                    recompute,
                    cache_streamed: cache,
                },
            };
            let want = Placed {
                layout,
                loss_chunk,
                estimate,
                predegraded,
            };
            assert_eq!(
                place(&real, ram, cpu, bs, sl),
                want,
                "ram {ram} GB, bs {bs}, seq {sl}, cpu {cpu}"
            );
        }
    }

    #[test]
    fn plans_like_client() {
        let real = real();
        for &(ram, bs, offload, head_gpu, gpu_layers, loss_chunk) in PLANS {
            let got = plan(&real, placement_budget_gb(ram), bs, 2048, offload);
            assert_eq!(
                got,
                Plan {
                    head_gpu,
                    gpu_layers,
                    loss_chunk
                },
                "ram {ram} GB, bs {bs}, offload {offload}"
            );
        }
    }

    #[test]
    fn batch_sizes_like_client() {
        #[rustfmt::skip]
        let want = [
            (0.25, 1, 1), (1.0, 1, 1), (2.5, 1, 1), (3.7, 1, 1), (4.5, 1, 1), (6.5, 1, 1), (8.0, 1, 1),
            (10.5, 1, 1), (12.0, 2, 2), (14.5, 4, 2), (16.3, 8, 2), (22.5, 16, 2), (30.5, 32, 2),
            (46.5, 32, 2), (78.5, 64, 2),
        ];
        for (ram, gpu, cpu) in want {
            assert_eq!(
                recommend_batch_size(&real(), ram, 2048, false),
                gpu,
                "GPU, {ram} GB"
            );
            assert_eq!(
                recommend_batch_size(&real(), ram, 2048, true),
                cpu,
                "CPU, {ram} GB"
            );
        }
        assert!(predegrade(2, 1) && !predegrade(2, 2) && !predegrade(2, 16));
    }

    #[test]
    fn estimates_like_client() {
        for (bs, sl, bytes) in [
            (1, 2048, 11732628480),
            (2, 2048, 12403836928),
            (2, 512, 11629987840),
            (8, 2048, 16431087616),
        ] {
            assert_eq!(
                estimate_vram_bytes(&real(), bs, sl),
                bytes,
                "bs {bs}, seq {sl}"
            );
        }
    }

    /// From client.py: ram, batch, seq => `_initial_use_ckpt` for a model wholly
    /// on the device, and `cache_streamed_params`'s condition.
    #[test]
    fn recompute_and_cache_like_client() {
        #[rustfmt::skip]
        let want = [
            (12.0, 2, 2048, true, false), (14.5, 1, 2048, true, true), (14.5, 2, 512, false, true),
            (14.5, 8, 2048, true, false), (16.3, 2, 2048, true, true), (22.5, 1, 2048, false, true),
            (22.5, 2, 2048, true, true), (22.5, 8, 2048, true, true), (30.5, 2, 2048, false, true),
            (46.5, 8, 2048, true, true), (78.5, 8, 2048, false, true), (0.25, 2, 512, true, false),
        ];
        let resident = Plan {
            head_gpu: true,
            gpu_layers: real().n_layers,
            loss_chunk: LOSS_CHUNK,
        };
        for (ram, bs, sl, recompute, cache) in want {
            assert_eq!(
                recompute_blocks(&real(), resident, false, bs, sl, ram),
                recompute,
                "{ram} GB, bs {bs}, seq {sl}"
            );
            assert_eq!(
                cache_streamed(&real(), 0, false, bs, sl, ram),
                cache,
                "{ram} GB, bs {bs}, seq {sl}"
            );
        }
        let streamed = Plan {
            gpu_layers: real().n_layers - 1,
            ..resident
        };
        assert!(recompute_blocks(&real(), streamed, false, 1, 2048, 78.5));
        assert!(recompute_blocks(
            &real(),
            Plan {
                head_gpu: false,
                ..resident
            },
            false,
            1,
            2048,
            78.5
        ));
        assert!(recompute_blocks(&real(), resident, true, 1, 2048, 78.5));
        assert!(!cache_streamed(
            &real(),
            real().n_layers,
            false,
            1,
            2048,
            78.5
        ));
        assert!(!cache_streamed(&real(), 0, true, 1, 2048, 78.5));
    }

    #[test]
    fn memory_like_client() {
        const GB: u64 = 1 << 30;
        // A 24 GB card with 23.5 GB free, an 8 GB one with a desktop on it, and an
        // integrated GPU that sees 30 of 32 GB of RAM.
        assert_eq!(usable_gb(24 * GB, 47 * GB / 2, None), 22.0);
        assert_eq!(usable_gb(8 * GB, 6_700_000_000, None), 4.74);
        assert_eq!(usable_gb(30 * GB, 30 * GB, Some(32 * GB)), 23.0);
        assert_eq!(usable_gb(GB, GB, None), 0.25);
        assert_eq!(cpu_gb(10_000_000_000), 8.31);
        assert_eq!(cpu_gb(GB), 0.5);
        assert_eq!(capped(22.0, Some(8.0)), 8.0);
        assert_eq!(capped(4.74, Some(8.0)), 4.74);
        assert_eq!(capped(22.0, None), 22.0);
        assert_eq!(capped(22.0, Some(0.0)), 22.0);
        assert_eq!(round2(2.675), 2.67);
        assert_eq!(round2(0.125), 0.12);
    }
}
