//! Activation checkpointing for v1.7. A single block owns an autodiff graph at
//! a time. Preserve both skip edges (entry and first attention V), and add
//! gradients for the two visits to every shared core block before AdamW.
use super::*;
use crate::{
    engram::Engram,
    flat::Weights,
    model::{Master, ModelConfig, Schedule, Update, warmup_scale},
    task::Stop,
    v17::{ENGRAM_DIM, layout},
};
use burn::tensor::Gradients;
use std::borrow::Cow;

const WTE: &str = "embed_tokens.weight";
const TABLE: &str = "engram.table.weight";
const LOSS_ROWS: usize = 256;

enum Stage {
    Block(String, Option<usize>),
    Memory,
    Loop(usize),
    Norm,
}

fn stages() -> Vec<Stage> {
    let mut list = Vec::new();
    for i in 0..6 {
        list.push(Stage::Block(format!("entry_blocks.{i}"), None));
        if i == 1 {
            list.push(Stage::Memory);
        }
    }
    for lp in 0..2 {
        list.push(Stage::Loop(lp));
        for i in 0..8 {
            list.push(Stage::Block(format!("core_blocks.{i}"), Some(lp)));
        }
    }
    for i in 0..6 {
        list.push(Stage::Block(format!("exit_blocks.{i}"), None));
    }
    list.push(Stage::Norm);
    list
}

impl Stage {
    fn prefix(&self) -> String {
        match self {
            Self::Block(name, _) => format!("{name}."),
            Self::Memory => "engram.".into(),
            Self::Loop(_) => "loop_cond.".into(),
            Self::Norm => "norm.".into(),
        }
    }

    fn forward(&self, m: &Hybrid, x: X, first: &mut Option<X>, entry: &X, memory: &X) -> X {
        let d = x.dims()[2];
        match self {
            Self::Block(name, lp) => m.block(x, name.clone(), *lp, first),
            Self::Memory => x.add(m.memory(memory.clone())),
            Self::Norm => norm(x, m.get("norm.weight")),
            Self::Loop(lp) => {
                let x = if *lp == 0 {
                    x
                } else {
                    let a =
                        sigmoid(m.get("loop_cond.loop_alpha").narrow(0, *lp, 1)).reshape([1, 1, 1]);
                    norm(
                        x.mul(a.clone())
                            .add(entry.clone().mul(a.neg().add_scalar(1.))),
                        m.get("loop_cond.loop_norm.weight"),
                    )
                };
                x.add(
                    m.get("loop_cond.loop_emb")
                        .narrow(0, lp * d, d)
                        .reshape([1, 1, d]),
                )
            }
        }
    }
}

pub(crate) struct Trainer {
    config: ModelConfig,
    order: Vec<String>,
    masters: BTreeMap<String, Master>,
    pub(crate) table: Engram,
    grads: Host,
    device: Device,
    schedule: Schedule,
    sequences: usize,
    pub(crate) updates: u32,
}

fn decay(name: &str) -> bool {
    name.ends_with(".weight")
        && name != WTE
        && name != TABLE
        && !["norm", "alpha_proj", "beta_proj"]
            .iter()
            .any(|key| name.contains(key))
}

fn sum_into(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    for (x, y) in dst.iter_mut().zip(src) {
        *x += *y;
    }
}

fn add_embedding(out: &mut [f32], tokens: &[i64], grad: &[f32], d: usize) {
    for (&id, g) in tokens.iter().zip(grad.chunks_exact(d)) {
        let pos = id as usize * d;
        sum_into(&mut out[pos..pos + d], g);
    }
}

fn grad(x: &X, grads: &mut Gradients) -> X {
    x.grad_remove(grads)
        .expect("missing v1.7 activation gradient")
        .autodiff()
}

impl Trainer {
    pub(crate) fn new(weights: &mut Weights, device: &Device, schedule: Schedule) -> Self {
        Self::load(weights, device, schedule, ModelConfig::V17, ENGRAM_DIM)
    }

    fn load(
        weights: &mut Weights,
        device: &Device,
        schedule: Schedule,
        config: ModelConfig,
        ed: usize,
    ) -> Self {
        let mut masters = BTreeMap::new();
        let mut order = Vec::new();
        for (name, n) in layout::tensors(config, ed) {
            let w = weights.take(n, |_| unreachable!("v1.7 needs a checkpoint"));
            order.push(name.clone());
            masters.insert(name.clone(), Master::new(name.clone(), w, decay(&name)));
        }
        let table = Engram::new(config.engram_rows, ed, weights);
        Self {
            config,
            order,
            masters,
            table,
            grads: Host::new(),
            device: device.clone(),
            schedule,
            sequences: 0,
            updates: 0,
        }
    }

    pub(crate) fn base_weights(&self) -> Vec<Cow<'_, [f32]>> {
        self.order
            .iter()
            .map(|name| Cow::Borrowed(self.masters[name].weights.as_slice()))
            .collect()
    }

    fn module(&self, prefix: &str, backward: bool) -> Hybrid {
        let params = self
            .masters
            .range(prefix.to_owned()..)
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(k, m)| {
                let p = constant(&m.weights, &self.device);
                (k.clone(), if backward { p.require_grad() } else { p })
            })
            .collect();
        let c = self.config;
        Hybrid {
            params,
            heads: c.n_heads,
            kv: c.n_kv_heads,
            h: c.head_dim,
            vocab: c.vocab_size,
            buckets: c.engram_rows,
            ed: self.table.dim(),
        }
    }

    fn collect(&mut self, model: Hybrid, grads: &mut Gradients, first_loop: bool) {
        for (name, p) in model.params {
            if first_loop && name != "loop_cond.loop_emb" {
                continue;
            }
            let g = download(
                p.grad_remove(grads)
                    .unwrap_or_else(|| panic!("no gradient for {name}")),
            );
            if let Some(total) = self.grads.get_mut(&name) {
                sum_into(total, &g);
            } else {
                self.grads.insert(name, g);
            }
        }
    }

    // Main head and next-token-conditioned MTP share both readout and embedding.
    // Normalize separately over T and T-1, including a partial last chunk.
    fn heads(&mut self, hidden: X, emb: X, targets: &[i64], chunk: usize) -> (f32, f32, X) {
        let [_, t, d] = hidden.dims();
        let device = self.device.clone();
        let weight = constant(&self.masters[WTE].weights, &device);
        let mut dw: Option<Tensor<1>> = None;
        let mut dx = vec![0.; t * d];
        let mut de = vec![0.; t * d];
        let mut total = 0.;
        let mut next_token_ce = 0.;
        for offset in 0..=1 {
            let len = t - offset;
            for start in (0..len).step_by(chunk) {
                let n = (len - start).min(chunk);
                let x = hidden
                    .clone()
                    .narrow(1, start, n)
                    .inner()
                    .autodiff()
                    .require_grad();
                let w = weight.clone().inner().autodiff().require_grad();
                let mut aux = None;
                let (features, factor, z) = if offset == 0 {
                    (x.clone(), 1., 1e-4)
                } else {
                    let next = emb
                        .clone()
                        .narrow(1, start + 1, n)
                        .inner()
                        .autodiff()
                        .require_grad();
                    let m = self.module("mtp_head.", true);
                    let features = m.mtp(x.clone(), next.clone());
                    aux = Some((m, next));
                    (features, 0.2, 0.)
                };
                let begin = start + offset;
                let labels =
                    ids(targets[begin..begin + n].to_vec(), 1, n, &device).reshape([1, n, 1]);
                let (objective, nll) = cross_entropy(features, w.clone(), labels, z);
                let scale = factor * n as f32 / len as f32;
                let loss = objective.mul_scalar(scale);
                if offset == 0 {
                    // Report the detached t+1 mean before z-loss, in the same transfer.
                    let pair = Tensor::cat(vec![loss.clone().inner(), nll.inner().mean()], 0);
                    let values = download(pair);
                    total += values[0];
                    next_token_ce += values[1] * scale;
                } else {
                    total += download(loss.clone().inner())[0];
                }
                let mut g = loss.backward();
                sum_into(
                    &mut dx[start * d..(start + n) * d],
                    &download(grad(&x, &mut g).inner()),
                );
                let part = w.grad_remove(&mut g).expect("readout gradient");
                dw = Some(match dw {
                    Some(prev) => prev.add(part),
                    None => part,
                });
                if let Some((m, next)) = aux {
                    de[begin * d..(begin + n) * d]
                        .copy_from_slice(&download(grad(&next, &mut g).inner()));
                    self.collect(m, &mut g, false);
                }
            }
        }
        let mut readout = download(dw.unwrap());
        // Position i+1's input is target i. There is no input after the final position.
        add_embedding(&mut readout, &targets[..t - 1], &de[d..], d);
        if let Some(prev) = self.grads.get_mut(WTE) {
            sum_into(prev, &readout);
        } else {
            self.grads.insert(WTE.into(), readout);
        }
        (
            total,
            next_token_ce,
            constant(&dx, &device).reshape([1, t, d]),
        )
    }

    fn sequence(
        &mut self,
        tokens: &[i64],
        targets: &[i64],
        chunk: usize,
        stop: &impl Fn() -> bool,
    ) -> Result<(f32, f32), Stop> {
        let (t, d, ed) = (tokens.len(), self.config.dim, self.table.dim());
        let device = self.device.clone();
        let mut input = Vec::with_capacity(t * d);
        let weights = &self.masters[WTE].weights;
        for &id in tokens {
            let pos = id as usize * d;
            input.extend_from_slice(&weights[pos..pos + d]);
        }
        let emb = constant(&input, &device).reshape([1, t, d]);
        // Only transfer the hashed rows. Keep duplicates so their gradients sum.
        let rows: Vec<_> = hashes(tokens, t, self.config.engram_rows)
            .into_iter()
            .flatten()
            .map(|id| id as usize)
            .collect();
        let mut avg = vec![0.; t * ed];
        for (i, &row) in rows.iter().enumerate() {
            let pos = i % t * ed;
            sum_into(
                &mut avg[pos..pos + ed],
                &self.table.weights()[row * ed..(row + 1) * ed],
            );
        }
        let memory = constant(&avg, &device).reshape([1, t, ed]).mul_scalar(0.5);
        let mut entry = emb.clone();
        let mut first = None;
        let mut x = emb.clone();
        let stages = stages();
        let mut saved = Vec::new();
        for stage in &stages {
            if stop() {
                return Err(Stop::Skip("Interrupted before finishing v1.7 task".into()));
            }
            if matches!(stage, Stage::Loop(0)) {
                entry = x.clone();
            }
            saved.push(download(x.clone().inner()));
            let m = self.module(&stage.prefix(), false);
            x = stage
                .forward(&m, x, &mut first, &entry, &memory)
                .inner()
                .autodiff();
        }
        let (loss, next_token_ce, mut dx) = self.heads(x, emb, targets, chunk);
        if !loss.is_finite() || !next_token_ce.is_finite() {
            return Err(Stop::Skip("Non-finite v1.7 loss, dropping task".into()));
        }
        let mut dv: Option<X> = None;
        let mut skip = None;
        for (i, stage) in stages.iter().enumerate().rev() {
            if stop() {
                return Err(Stop::Skip("Interrupted before finishing v1.7 task".into()));
            }
            let m = self.module(&stage.prefix(), true);
            let x = constant(&saved.pop().unwrap(), &device)
                .reshape([1, t, d])
                .require_grad();
            let entry = entry.clone().inner().autodiff().require_grad();
            let memory = memory.clone().inner().autodiff().require_grad();
            let mut v = if i == 0 {
                None
            } else {
                first.clone().map(|x| x.inner().autodiff().require_grad())
            };
            let y = stage.forward(&m, x.clone(), &mut v, &entry, &memory);
            let mut objective = y.mul(dx).sum();
            if i == 0 {
                objective =
                    objective.add(v.as_ref().unwrap().clone().mul(dv.take().unwrap()).sum());
            }
            let mut g = objective.backward();
            dx = grad(&x, &mut g);
            if m.params.keys().any(|k| k.ends_with(".v_res_alpha")) {
                let part = grad(v.as_ref().unwrap(), &mut g);
                dv = Some(match dv {
                    Some(acc) => acc.add(part),
                    None => part,
                });
            }
            match stage {
                Stage::Loop(1) => skip = Some(grad(&entry, &mut g)),
                Stage::Loop(0) => dx = dx.add(skip.take().unwrap()),
                Stage::Memory => {
                    let part = download(grad(&memory, &mut g).mul_scalar(0.5).inner());
                    for ids in rows.chunks_exact(t) {
                        self.table.backward_rows(ids, &part);
                    }
                }
                _ => {}
            }
            self.collect(m, &mut g, matches!(stage, Stage::Loop(0)));
        }
        add_embedding(
            self.grads.get_mut(WTE).unwrap(),
            tokens,
            &download(dx.inner()),
            d,
        );
        self.sequences += 1;
        Ok((loss, next_token_ce))
    }

    pub(crate) fn backward(
        &mut self,
        inputs: &[i64],
        targets: &[i64],
        batch: usize,
        stop: &impl Fn() -> bool,
    ) -> Result<f32, Stop> {
        let t = inputs.len() / batch;
        let mut next_token_ce = 0.;
        for (x, y) in inputs.chunks_exact(t).zip(targets.chunks_exact(t)) {
            let (_, ce) = self.sequence(x, y, LOSS_ROWS, stop)?;
            next_token_ce += ce;
        }
        Ok(next_token_ce / batch as f32)
    }

    pub(crate) fn optimize(&mut self) -> Result<(), Stop> {
        let scale = 1. / self.sequences as f32;
        let mut norm = 0.;
        for g in self.grads.values_mut().flatten() {
            *g *= scale;
            norm += f64::from(*g).powi(2);
        }
        if !f64::is_finite(norm)
            || !self.table.grads_finite()
            || self.grads.len() != self.masters.len()
        {
            return Err(Stop::Skip(
                "Non-finite or incomplete v1.7 gradient, dropping task".into(),
            ));
        }
        let lr = self.schedule.lr * warmup_scale(self.updates, self.schedule.warmup);
        self.updates += 1;
        let update = Update::v17_step(self.updates, lr, norm.sqrt(), false);
        for (name, g) in std::mem::take(&mut self.grads) {
            let m = self.masters.get_mut(&name).unwrap();
            if name == WTE && self.schedule.emb_shared < 1.0 {
                let before = m.weights.clone();
                m.apply(&g, &update);
                let cols = self.config.dim;
                let mut change = vec![0.; cols];
                for (i, (a, b)) in m.weights.iter().zip(before).enumerate() {
                    change[i % cols] += f64::from(*a) - f64::from(b);
                }
                let factor = (1. - self.schedule.emb_shared) / self.config.vocab_size as f64;
                for (i, w) in m.weights.iter_mut().enumerate() {
                    *w -= (change[i % cols] * factor) as f32;
                }
            } else {
                m.apply(&g, &update);
            }
        }
        self.table.apply(lr, self.updates, scale);
        self.sequences = 0;
        Ok(())
    }
}

// Replay the exact trainer (including short final loss chunks and accumulation)
// against the small full-depth reference. Feed it a flat checkpoint in Python order.
pub(crate) fn check(case: &Value, device: &Device) -> crate::data::Result<()> {
    use crate::flat::{Format, Stream};
    let size = |name: &str| case["cfg"][name].as_u64().unwrap() as usize;
    let c = ModelConfig {
        dim: size("dim"),
        n_heads: size("nHeads"),
        n_kv_heads: size("nKvHeads"),
        head_dim: size("headDim"),
        mlp_hidden: size("mlpHidden"),
        vocab_size: size("vocabSize"),
        engram_rows: size("engramBuckets"),
        ..ModelConfig::V17
    };
    let ed = size("engramDim");
    let before: Host = serde_json::from_value(case["parameters"].clone())?;
    let expected: Host = serde_json::from_value(case["deltas"].clone())?;
    let mut flat = Vec::new();
    for (name, n) in layout::tensors(c, ed)
        .into_iter()
        .chain([(TABLE.into(), c.engram_rows * ed)])
    {
        if before[&name].len() != n {
            return Err(format!("shape mismatch {name}").into());
        }
        crate::flat::write(&mut flat, &before[&name])?;
    }
    let stream = Stream {
        len: flat.len() / 4,
        format: Format::F32,
        from: Box::new(std::io::Cursor::new(flat)),
    };
    let mut weights = Weights::Streams([stream].into());
    let schedule = Schedule {
        lr: case["lr"].as_f64().unwrap(),
        ..Schedule::CLIENT
    };
    let mut m = Trainer::load(&mut weights, device, schedule, c, ed);
    let rows: Vec<Vec<i64>> = serde_json::from_value(case["tokens"].clone())?;
    let mut loss = 0.;
    for row in &rows {
        loss += m
            .sequence(&row[..row.len() - 1], &row[1..], 7, &|| false)
            .map_err(|e| e.to_string())?
            .0;
    }
    let diff = (loss as f64 / rows.len() as f64 - case["loss"].as_f64().unwrap()).abs();
    m.optimize().map_err(|e| e.to_string())?;
    let (mut error, mut norm) = (0., 0.);
    for (name, old) in &before {
        let new = if name == TABLE {
            m.table.weights()
        } else {
            m.masters[name].weights.as_slice()
        };
        for ((new, old), target) in new.iter().zip(old).zip(&expected[name]) {
            error += f64::from(new - old - target).powi(2);
            norm += f64::from(*target).powi(2);
        }
    }
    let rel = (error / norm).sqrt();
    println!(
        "{}",
        json!({"checkpointed_loss_diff":diff,"checkpointed_update_rel_l2":rel})
    );
    if !diff.is_finite() || diff > 1e-4 || !rel.is_finite() || rel > 0.01 {
        return Err("checkpointed v1.7 training mismatch".into());
    }
    Ok(())
}

#[test]
fn shared_blocks_and_both_skip_gradients_match_full_graph() {
    use crate::flat::{Format, Stream};
    let c = ModelConfig {
        dim: 8,
        n_heads: 2,
        n_kv_heads: 1,
        head_dim: 4,
        mlp_hidden: 16,
        vocab_size: 16,
        engram_rows: 32,
        ..ModelConfig::V17
    };
    let ed = 4;
    let device = Device::flex();
    let mut flat = Vec::new();
    let mut params = Params::new();
    for (name, n) in layout::tensors(c, ed)
        .into_iter()
        .chain([(TABLE.into(), c.engram_rows * ed)])
    {
        let w: Vec<f32> = (0..n)
            .map(|i| {
                if name.contains("norm") {
                    1.
                } else {
                    0.05 * ((i + name.len()) as f32).sin()
                }
            })
            .collect();
        crate::flat::write(&mut flat, &w).unwrap();
        params.insert(name, constant(&w, &device).require_grad());
    }
    let stream = Stream {
        len: flat.len() / 4,
        format: Format::F32,
        from: Box::new(std::io::Cursor::new(flat)),
    };
    let mut weights = Weights::Streams([stream].into());
    let mut trainer = Trainer::load(&mut weights, &device, Schedule::CLIENT, c, ed);
    let mut cfg = crate::v17::preset();
    cfg["dim"] = json!(c.dim);
    let model = Hybrid {
        params,
        heads: c.n_heads,
        kv: c.n_kv_heads,
        h: c.head_dim,
        vocab: c.vocab_size,
        buckets: c.engram_rows,
        ed,
    };
    let rows = [vec![1, 3, 7, 3, 7, 9], vec![8, 1, 1, 1, 8, 7]];
    let mut ce_cfg = cfg.clone();
    ce_cfg["mtpWeight"] = json!(0.0);
    ce_cfg["zLossWeight"] = json!(0.0);
    let reference_ce = download(model.loss(&rows, &ce_cfg).0.inner())[0];
    let (loss, hidden) = model.loss(&rows, &cfg);
    drop(hidden);
    let reference = download(loss.clone().inner())[0];
    let mut g = loss.backward();
    let (mut actual, mut actual_ce) = (0., 0.);
    for row in &rows {
        let (objective, ce) = trainer
            .sequence(&row[..5], &row[1..], 3, &|| false)
            .unwrap();
        actual += objective * 0.5;
        actual_ce += ce * 0.5;
    }
    assert!((actual - reference).abs() < 1e-5);
    assert!((actual_ce - reference_ce).abs() < 1e-5);
    assert!(actual_ce < actual);
    let table = trainer.table.grad();
    let (mut sq, mut norm) = (0., 0.);
    for (name, p) in model.params {
        let expected = download(p.grad_remove(&mut g).unwrap());
        let gradient = if name == TABLE {
            &table
        } else {
            &trainer.grads[&name]
        };
        for (u, v) in gradient.iter().zip(expected) {
            sq += f64::from(u * 0.5 - v).powi(2);
            norm += f64::from(v).powi(2);
        }
    }
    assert!((sq / norm).sqrt() < 1e-4);
    trainer.optimize().unwrap();
    assert_eq!(trainer.updates, 1);
    assert_eq!(trainer.sequences, 0);
    assert!(trainer.grads.is_empty());
    assert!(
        trainer
            .sequence(&rows[0][..5], &rows[0][1..], 3, &|| true)
            .is_err()
    );
}
