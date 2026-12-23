//! Shared operations for the full-depth reference and the checkpointed trainer.
pub(crate) mod training;
use super::{Params, constant, download, forward, relative};
use burn::tensor::{
    Device, Int, Tensor, TensorData,
    activation::{log_softmax, sigmoid, silu, softmax},
    module::{embedding, linear},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

type X = Tensor<3>;

fn hashes(tokens: &[i64], t: usize, buckets: usize) -> [Vec<i64>; 2] {
    let mut two = Vec::new();
    let mut three = Vec::new();
    for row in tokens.chunks_exact(t) {
        let (mut last, mut previous) = (0, 0);
        for &id in row {
            let pair = (id * 1_000_003) ^ (last * 2_654_435_761);
            two.push(pair % buckets as i64);
            three.push((pair ^ (previous * 1_597_334_677)) % buckets as i64);
            previous = last;
            last = id;
        }
    }
    [two, three]
}

fn cross_entropy(
    features: X,
    weight: Tensor<1>,
    labels: Tensor<3, Int>,
    z: f32,
) -> (Tensor<1>, Tensor<3>) {
    let logits = proj(features, weight);
    let logp = log_softmax(logits.clone(), 2);
    let logsum = logits.narrow(2, 0, 1).sub(logp.clone().narrow(2, 0, 1));
    let nll = logp.gather(2, labels).neg();
    let objective = nll
        .clone()
        .add(logsum.clone().mul(logsum).mul_scalar(z))
        .mean();
    (objective, nll)
}

fn norm(x: X, gain: Tensor<1>) -> X {
    let width = x.dims()[2];
    let inv = x
        .clone()
        .mul(x.clone())
        .mean_dim(2)
        .add_scalar(1.0e-6)
        .sqrt()
        .recip();
    x.mul(inv).mul(gain.reshape([1, 1, width]))
}
fn proj(x: X, w: Tensor<1>) -> X {
    let width = x.dims()[2];
    let rows = w.dims()[0] / width;
    linear(x, w.reshape([rows, width]).transpose(), None)
}
fn ids(data: Vec<i64>, b: usize, t: usize, device: &Device) -> Tensor<2, Int> {
    Tensor::<2, Int>::from_data(TensorData::new(data, [b, t]), device)
}
fn rope(q: X) -> X {
    let [bh, t, h] = q.dims();
    let mut cos = Vec::new();
    let mut sin = Vec::new();
    for i in 0..t {
        for j in 0..h / 2 {
            let angle = i as f32 / 50000_f32.powf((2 * j) as f32 / h as f32);
            cos.push(angle.cos());
            sin.push(angle.sin());
        }
    }
    let c = constant(&cos, &q.device()).reshape([1, t, h / 2, 1]);
    let s = constant(&sin, &q.device()).reshape([1, t, h / 2, 1]);
    let pairs = q.reshape([bh, t, h / 2, 2]);
    let a = pairs.clone().narrow(3, 0, 1);
    let b = pairs.narrow(3, 1, 1);
    Tensor::cat(
        vec![
            a.clone().mul(c.clone()).sub(b.clone().mul(s.clone())),
            a.mul(s).add(b.mul(c)),
        ],
        3,
    )
    .reshape([bh, t, h])
}

/// Limit score tensors to a query tile and its visible prefix. One full
/// [16,4096,4096] FP32 attention matrix would be a single 1 GiB allocation.
fn causal_attention(q: X, k: X, v: X, tile: usize) -> X {
    let [_, t, h] = q.dims();
    let mut pieces = Vec::new();
    for start in (0..t).step_by(tile) {
        let n = tile.min(t - start);
        let end = start + n;
        let mask: Vec<_> = (0..n * end)
            .map(|i| {
                if start + i / end >= i % end {
                    0.0
                } else {
                    -1e9
                }
            })
            .collect();
        let mask = constant(&mask, &q.device()).reshape([1, n, end]);
        let scores = q
            .clone()
            .narrow(1, start, n)
            .matmul(k.clone().narrow(1, 0, end).swap_dims(1, 2))
            .div_scalar((h as f32).sqrt())
            .add(mask);
        pieces.push(softmax(scores, 2).matmul(v.clone().narrow(1, 0, end)));
    }
    Tensor::cat(pieces, 1)
}

#[test]
fn attention_tiles_match_one_matrix_including_backward() {
    let device = Device::flex();
    let run = |tile| {
        let input = |bias: f32| {
            let data: Vec<_> = (0..2 * 13 * 8)
                .map(|i| (i as f32 * 0.17 + bias).sin())
                .collect();
            constant(&data, &device).reshape([2, 13, 8]).require_grad()
        };
        let (q, k, v) = (input(0.), input(1.), input(2.));
        let y = causal_attention(q.clone(), k.clone(), v.clone(), tile);
        let mut g = y.clone().sum().backward();
        let mut values = download(y.inner());
        for x in [q, k, v] {
            values.extend(download(x.grad_remove(&mut g).unwrap()));
        }
        values
    };
    for (a, b) in run(5).iter().zip(run(13)) {
        assert!((a - b).abs() < 1e-5);
    }
}

struct Hybrid {
    params: Params,
    heads: usize,
    kv: usize,
    h: usize,
    vocab: usize,
    buckets: usize,
    ed: usize,
}

impl Hybrid {
    fn get(&self, name: &str) -> Tensor<1> {
        self.params[name].clone()
    }

    fn engram(&self, tokens: &[i64], b: usize, t: usize) -> X {
        let w = self
            .get("engram.table.weight")
            .reshape([self.buckets, self.ed]);
        let [two, three] = hashes(tokens, t, self.buckets);
        let dev = w.device();
        let a = embedding(w.clone(), ids(two, b, t, &dev));
        let z = embedding(w, ids(three, b, t, &dev));
        self.memory(a.add(z).mul_scalar(0.5))
    }

    fn memory(&self, x: X) -> X {
        let y = norm(x, self.get("engram.norm.weight"));
        proj(y, self.get("engram.proj.weight"))
            .mul(self.get("engram.gate").tanh().reshape([1, 1, 1]))
    }

    fn block(&self, x: X, name: String, lp: Option<usize>, first: &mut Option<X>) -> X {
        let [b, t, d] = x.dims();
        let (nh, nk, h) = (self.heads, self.kv, self.h);
        let param = |suffix: &str| self.get(&format!("{name}.{suffix}"));
        let gain = |n: &str, film: &str| {
            let w = param(n);
            if let Some(i) = lp {
                w.mul(param(film).narrow(0, i * d, d).add_scalar(1.))
            } else {
                w
            }
        };
        let z = norm(x.clone(), gain("norm1.weight", "loop_film_attn"));
        let prefix = format!("{name}.deltanet.");
        let attn = if self.params.contains_key(&format!("{prefix}q_proj.weight")) {
            let mut p: Params = self
                .params
                .iter()
                .filter_map(|(k, v)| {
                    k.strip_prefix(&prefix)
                        .map(|sub| (sub.to_string(), v.clone()))
                })
                .collect();
            p.insert("input".into(), z.reshape([b * t * d]));
            forward(&p, [b, t, d, nh, h])
        } else {
            let map = |suffix: &str, heads: usize| {
                proj(z.clone(), param(suffix))
                    .reshape([b, t, heads, h])
                    .swap_dims(1, 2)
                    .reshape([b * heads, t, h])
            };
            let repeat = |a: X| {
                a.reshape([b * nk, 1, t, h])
                    .repeat_dim(1, nh / nk)
                    .reshape([b * nh, t, h])
            };
            let q = rope(norm(map("q_proj.weight", nh), param("q_norm.weight")));
            let k = repeat(rope(norm(map("k_proj.weight", nk), param("k_norm.weight"))));
            let mut v = map("v_proj.weight", nk);
            if let Some(v0) = first.as_ref() {
                let mix = sigmoid(param("v_res_alpha")).reshape([1, 1, 1]);
                v = v.clone().add(mix.mul(v0.clone().sub(v)));
            } else {
                *first = Some(v.clone());
            }
            let a = causal_attention(q, k, repeat(v), 256)
                .reshape([b, nh, t, h])
                .swap_dims(1, 2)
                .reshape([b, t, nh * h]);
            proj(a, param("o_proj.weight"))
        };
        let x = x.add(attn);
        let z = norm(x.clone(), gain("norm2.weight", "loop_film_mlp"));
        let ff =
            silu(proj(z.clone(), param("gate_proj.weight"))).mul(proj(z, param("up_proj.weight")));
        x.add(proj(ff, param("down_proj.weight")))
    }

    fn mtp(&self, prior: X, next: X) -> X {
        let pair = X::cat(
            vec![
                norm(prior.clone(), self.get("mtp_head.norm_h.weight")),
                norm(next, self.get("mtp_head.norm_e.weight")),
            ],
            2,
        );
        norm(
            prior.add(proj(pair, self.get("mtp_head.proj.weight"))),
            self.get("mtp_head.out_norm.weight"),
        )
    }

    fn loss(&self, tokens: &[Vec<i64>], cfg: &Value) -> (Tensor<1>, X) {
        let b = tokens.len();
        let t = tokens[0].len() - 1;
        let d = cfg["dim"].as_u64().unwrap() as usize;
        let input: Vec<i64> = tokens
            .iter()
            .flat_map(|row| row[..t].iter().copied())
            .collect();
        let w = self.get("embed_tokens.weight");
        let device = w.device();
        let emb = embedding(
            w.clone().reshape([self.vocab, d]),
            ids(input.clone(), b, t, &device),
        );
        let mut x = emb.clone();
        let mut first = None;
        for i in 0..cfg["numEntryLayers"].as_u64().unwrap() {
            x = self.block(x, format!("entry_blocks.{i}"), None, &mut first);
            if i + 1 == cfg["engramLayer"].as_u64().unwrap() {
                x = x.add(self.engram(&input, b, t));
            }
        }
        let entry = x.clone();
        for lp in 0..cfg["numLoops"].as_u64().unwrap() as usize {
            if lp > 0 {
                let a =
                    sigmoid(self.get("loop_cond.loop_alpha").narrow(0, lp, 1)).reshape([1, 1, 1]);
                x = norm(
                    x.mul(a.clone())
                        .add(entry.clone().mul(a.neg().add_scalar(1.))),
                    self.get("loop_cond.loop_norm.weight"),
                );
            }
            x = x.add(
                self.get("loop_cond.loop_emb")
                    .narrow(0, lp * d, d)
                    .reshape([1, 1, d]),
            );
            for i in 0..cfg["numCoreLayers"].as_u64().unwrap() {
                x = self.block(x, format!("core_blocks.{i}"), Some(lp), &mut first);
            }
        }
        for i in 0..cfg["numExitLayers"].as_u64().unwrap() {
            x = self.block(x, format!("exit_blocks.{i}"), None, &mut first);
        }
        let hidden = norm(x, self.get("norm.weight"));
        let ce = |features: X, offset: usize, z: f32| {
            let targets = tokens
                .iter()
                .flat_map(|row| row[offset..].iter().copied())
                .collect();
            let labels = ids(targets, b, t + 1 - offset, &device).reshape([b, t + 1 - offset, 1]);
            cross_entropy(features, w.clone(), labels, z).0
        };
        let main = ce(
            hidden.clone(),
            1,
            cfg["zLossWeight"].as_f64().unwrap() as f32,
        );
        let prior = hidden.clone().narrow(1, 0, t - 1);
        let next = emb.narrow(1, 1, t - 1);
        let mtp = self.mtp(prior, next);
        (
            main.add(ce(mtp, 2, 0.).mul_scalar(cfg["mtpWeight"].as_f64().unwrap() as f32)),
            hidden,
        )
    }
}

type Host = BTreeMap<String, Vec<f32>>;

// Use the existing Burn client's FP32 AdamW. On a first step, untouched
// Engram rows remain unchanged with zero gradient and no weight decay.
fn step_error(case: &Value, gradients: &Host) -> crate::data::Result<f64> {
    use crate::model::{Master, Update};
    let before: Host = serde_json::from_value(case["parameters"].clone())?;
    let expected: Host = serde_json::from_value(case["deltas"].clone())?;
    let lr = case["lr"].as_f64().ok_or("missing LR")?;
    let cols = case["cfg"]["dim"].as_u64().unwrap() as usize;
    let norm = gradients
        .iter()
        .filter(|(k, _)| k.as_str() != "engram.table.weight")
        .flat_map(|(_, g)| g.iter())
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    let mut error = 0.;
    let mut total = 0.;
    for (name, old) in &before {
        let engram = name == "engram.table.weight";
        let embed = name == "embed_tokens.weight";
        let decay = name.ends_with(".weight")
            && !engram
            && !embed
            && !["norm", "alpha_proj", "beta_proj"]
                .iter()
                .any(|key| name.contains(key));
        let mut master = Master::new(name.clone(), old.clone(), decay);
        master.apply(&gradients[name], &Update::v17_step(1, lr, norm, engram));
        if embed {
            let mut shift = vec![0_f64; cols];
            for (i, (a, b)) in master.weights.iter().zip(old).enumerate() {
                shift[i % cols] += f64::from(*a) - f64::from(*b);
            }
            let rows = old.len() / cols;
            for (i, a) in master.weights.iter_mut().enumerate() {
                *a -= (shift[i % cols] * 0.9 / rows as f64) as f32;
            }
        }
        for ((new, prev), target) in master.weights.iter().zip(old).zip(&expected[name]) {
            error += f64::from((new - prev) - target).powi(2);
            total += f64::from(*target).powi(2);
        }
    }
    Ok((error / total).sqrt())
}

pub(super) fn check_model(case: &Value, device: &Device) -> crate::data::Result<()> {
    let cfg = &case["cfg"];
    let integer = |key: &str| cfg[key].as_u64().unwrap() as usize;
    let weights: BTreeMap<String, Vec<f32>> = serde_json::from_value(case["parameters"].clone())?;
    if weights.len() != 286 {
        return Err("expected 285 core tensors and one Engram table".into());
    }
    let params = weights
        .into_iter()
        .map(|(k, v)| (k, constant(&v, device).require_grad()))
        .collect();
    let hybrid = Hybrid {
        params,
        heads: integer("nHeads"),
        kv: integer("nKvHeads"),
        h: integer("headDim"),
        vocab: integer("vocabSize"),
        buckets: integer("engramBuckets"),
        ed: integer("engramDim"),
    };
    let tokens: Vec<Vec<i64>> = serde_json::from_value(case["tokens"].clone())?;
    let (loss, y) = hybrid.loss(&tokens, cfg);
    let value = download(loss.clone().inner())[0];
    let mut grads = loss.backward();
    let out = relative(&download(y.inner()), &case["hidden"])?;
    let loss_diff = (value as f64 - case["loss"].as_f64().unwrap()).abs();
    let mut worst = 0_f64;
    let mut worst_name = "";
    let mut sum = 0.;
    let mut den = 0.;
    let mut max_abs = 0_f64;
    let mut burn_grads = Host::new();
    for (name, p) in &hybrid.params {
        let grad = p
            .grad_remove(&mut grads)
            .ok_or_else(|| format!("missing gradient for {name}"))?;
        let values = download(grad);
        let err = relative(&values, &case["gradients"][name])?;
        if err > worst {
            worst = err;
            worst_name = name;
        }
        let expected: Vec<f32> = serde_json::from_value(case["gradients"][name].clone())?;
        for (u, v) in values.iter().zip(expected) {
            let diff = f64::from(*u - v);
            max_abs = max_abs.max(diff.abs());
            sum += diff * diff;
            den += f64::from(v).powi(2);
        }
        burn_grads.insert(name.to_owned(), values);
    }
    let rel = (sum / den).sqrt();
    println!(
        "{}",
        json!({"hybrid_loss":value,"loss_diff":loss_diff,"hidden_rel_l2":out,"all_grad_rel_l2":rel,"max_abs_gradient_diff":max_abs,"gradient_tensors":hybrid.params.len(),"worst":worst_name,"worst_rel_l2":worst})
    );
    if !value.is_finite()
        || !rel.is_finite()
        || loss_diff > 1.0e-4
        || out > 1.0e-4
        || rel > 1.0e-4
        || max_abs > 1.0e-4
    {
        return Err("v1.7 model mismatch".into());
    }
    let opt = step_error(case, &serde_json::from_value(case["gradients"].clone())?)?;
    let end_to_end = step_error(case, &burn_grads)?;
    println!(
        "{}",
        json!({"optimizer_rel_l2":opt,"end_to_end_update_rel_l2":end_to_end})
    );
    if !opt.is_finite() || !end_to_end.is_finite() || opt > 1.0e-4 || end_to_end > 0.01 {
        return Err("FP32 update mismatch".into());
    }
    Ok(())
}
