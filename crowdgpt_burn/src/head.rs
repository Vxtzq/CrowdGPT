//! The tied embedding/readout, in the server's row order. As in client.py it
//! lives on the device when the plan puts it there, AdamW's moments included;
//! otherwise it stays in host RAM as vocabulary slices, and only the slice in
//! use is on the device.

use std::borrow::Cow;
use std::io::{self, Write};
use std::ops::Range;

use burn::tensor::{DType, Device, IndexingUpdateOp, Int, Tensor, TensorData};

use crate::flat::{self, Weights};
use crate::model::{Master, Update, adamw_device, add_assign, download, sum_squares, upload};

struct Slice {
    master: Master,
    grad: Vec<f32>,
}

enum Store {
    /// `[vocab, dim]` weights, their gradient and AdamW's moments on the device.
    Device {
        value: Tensor<2>,
        exp_avg: Tensor<1>,
        exp_avg_sq: Tensor<1>,
        grad: Option<Tensor<2>>,
    },
    /// One slice per `chunk` rows, in host RAM.
    Host(Vec<Slice>),
}

pub struct Head {
    dim: usize,
    vocab: usize,
    /// Vocabulary rows per device job, and per slice in host RAM.
    chunk: usize,
    store: Store,
    device: Device,
    /// A bf16/f16 copy of a device-resident readout for mixed-precision compute.
    compute: Option<Tensor<2>>,
}

impl Head {
    /// `vocab_chunk` rows per job; 0 means the whole vocabulary.
    pub fn new(
        vocab: usize,
        dim: usize,
        vocab_chunk: usize,
        on_device: bool,
        weights: &mut Weights,
        device: &Device,
    ) -> Self {
        let chunk = if vocab_chunk == 0 {
            vocab
        } else {
            vocab_chunk.min(vocab)
        };
        // lm_head's init, as in client.py. Rows are drawn in order, so the
        // weights don't depend on the slicing.
        let bound = 1.0 / (dim as f32).sqrt();
        let store = if on_device {
            let value = upload(&weights.take(vocab * dim, |rng| rng.uniform(bound)), device);
            let zeros = value.zeros_like();
            Store::Device {
                value: value.reshape([vocab, dim]),
                exp_avg: zeros.clone(),
                exp_avg_sq: zeros,
                grad: None,
            }
        } else {
            let slices = (0..vocab)
                .step_by(chunk)
                .map(|start| {
                    let end = (start + chunk).min(vocab);
                    let weights = weights.take((end - start) * dim, |rng| rng.uniform(bound));
                    let grad = vec![0.0; weights.len()];
                    Slice {
                        master: Master::new(format!("wte.weight[{start}:{end}]"), weights, false),
                        grad,
                    }
                })
                .collect();
            Store::Host(slices)
        };
        Self {
            dim,
            vocab,
            chunk,
            store,
            device: device.clone(),
            compute: None,
        }
    }

    pub fn numel(&self) -> usize {
        self.vocab * self.dim
    }

    fn ranges(&self) -> impl Iterator<Item = Range<usize>> + use<> {
        let (vocab, chunk) = (self.vocab, self.chunk);
        (0..vocab)
            .step_by(chunk)
            .map(move |start| start..(start + chunk).min(vocab))
    }

    /// The readout rows of job `index`, on the device.
    fn readout(&self, index: usize, rows: Range<usize>) -> Tensor<2> {
        match &self.store {
            Store::Device { value, .. } => value.clone().narrow(0, rows.start, rows.len()),
            Store::Host(slices) => {
                upload(&slices[index].master.weights, &self.device).reshape([rows.len(), self.dim])
            }
        }
    }

    /// Logits of `hidden` (`[rows, dim]`) over the whole vocabulary, for the live preview.
    pub fn logits(&self, hidden: Tensor<2>) -> Tensor<2> {
        let hidden = if hidden.dtype() == DType::F32 {
            hidden
        } else {
            hidden.cast(DType::F32)
        };
        let mut parts = Vec::new();
        for (index, rows) in self.ranges().enumerate() {
            let readout = self.readout(index, rows).transpose();
            parts.push(hidden.clone().matmul(readout));
        }
        Tensor::cat(parts, 1)
    }

    /// A vocabulary slice in the compute dtype; device-resident weights keep a cached copy.
    fn readout_for(&mut self, index: usize, rows: Range<usize>, dtype: DType) -> Tensor<2> {
        if dtype != DType::F32 {
            let value = match &self.store {
                Store::Device { value, .. } => Some(value.clone()),
                Store::Host(_) => None,
            };
            if let Some(value) = value {
                if self.compute.is_none() {
                    self.compute = Some(value.cast(dtype));
                }
                return self
                    .compute
                    .as_ref()
                    .expect("cache filled")
                    .clone()
                    .narrow(0, rows.start, rows.len());
            }
        }
        let readout = self.readout(index, rows);
        if readout.dtype() == dtype {
            readout
        } else {
            readout.cast(dtype)
        }
    }

    /// The tokens' rows, `[tokens, dim]`, on the device.
    pub fn embed(&self, tokens: &[i64], dtype: DType) -> Tensor<2> {
        let out = match &self.store {
            Store::Device { value, .. } => value.clone().select(0, ids(tokens, &self.device)),
            Store::Host(slices) => {
                let mut rows = Vec::with_capacity(tokens.len() * self.dim);
                for &id in tokens {
                    let (slice, range) = self.row(id);
                    rows.extend_from_slice(&slices[slice].master.weights[range]);
                }
                upload(&rows, &self.device).reshape([tokens.len(), self.dim])
            }
        };
        if out.dtype() == dtype {
            out
        } else {
            out.cast(dtype)
        }
    }

    /// Slice and float range of a token's row in host RAM.
    fn row(&self, id: i64) -> (usize, Range<usize>) {
        let (slice, row) = (id as usize / self.chunk, id as usize % self.chunk);
        (slice, row * self.dim..(row + 1) * self.dim)
    }

    /// `grad` is the embedding's gradient, `[tokens, dim]`, on the device and in host RAM.
    pub fn embed_backward(&mut self, tokens: &[i64], grad: Tensor<2>, host: &[f32]) {
        let dim = self.dim;
        match &mut self.store {
            Store::Device {
                value, grad: total, ..
            } => {
                let grad = if grad.dtype() == DType::F32 {
                    grad
                } else {
                    grad.cast(DType::F32)
                };
                let base = total.take().unwrap_or_else(|| value.zeros_like());
                *total = Some(base.select_assign(
                    0,
                    ids(tokens, &self.device),
                    grad,
                    IndexingUpdateOp::Add,
                ));
            }
            Store::Host(slices) => {
                for (&id, part) in tokens.iter().zip(host.chunks(dim)) {
                    let (slice, row) = (id as usize / self.chunk, id as usize % self.chunk);
                    let total = &mut slices[slice].grad[row * dim..(row + 1) * dim];
                    total
                        .iter_mut()
                        .zip(part)
                        .for_each(|(total, value)| *total += value);
                }
            }
        }
    }

    /// Adds `part`, the gradient of job `index`'s rows, to the readout's.
    fn add_grad(&mut self, index: usize, rows: Range<usize>, part: Tensor<2>) {
        match &mut self.store {
            Store::Device { value, grad, .. } => {
                let part = if part.dtype() == DType::F32 {
                    part
                } else {
                    part.cast(DType::F32)
                };
                let total = grad.take().unwrap_or_else(|| value.zeros_like());
                let range = [rows, 0..self.dim];
                *grad = Some(
                    total
                        .clone()
                        .slice_assign(range.clone(), total.slice(range).add(part)),
                );
            }
            Store::Host(slices) => add_assign(&mut slices[index].grad, &download(part)),
        }
    }

    /// Cross-entropy of `hidden` (`[rows, dim]`), summed and times `scale`, and
    /// its gradient with respect to `hidden`; the readout's gradient stays here.
    /// No device job sees more than `job_rows` rows and `chunk` vocabulary rows.
    ///
    /// Two passes over the vocabulary: the first collects the logits and their
    /// log-sum-exp over the whole vocabulary, the second turns them into
    /// `softmax - one_hot`.
    pub fn loss_backward(
        &mut self,
        hidden: Tensor<2>,
        targets: &[i64],
        scale: f32,
        job_rows: usize,
    ) -> (f32, Tensor<2>) {
        let device = self.device.clone();
        let dtype = hidden.dtype();
        let jobs: Vec<(Tensor<2>, &[i64])> = targets
            .chunks(job_rows)
            .enumerate()
            .map(|(i, targets)| {
                (
                    hidden.clone().narrow(0, i * job_rows, targets.len()),
                    targets,
                )
            })
            .collect();
        let ranges: Vec<_> = self.ranges().collect();

        let mut logits: Vec<Vec<Tensor<2>>> = Vec::with_capacity(ranges.len());
        let mut slice_lse: Vec<Vec<Tensor<2>>> = vec![Vec::new(); jobs.len()];
        let mut target_logit: Vec<Option<Tensor<2>>> = vec![None; jobs.len()];
        for (index, rows) in ranges.iter().enumerate() {
            let readout = self.readout_for(index, rows.clone(), dtype).transpose();
            let mut slice_logits = Vec::with_capacity(jobs.len());
            for (job, (hidden, targets)) in jobs.iter().enumerate() {
                let scores = hidden.clone().matmul(readout.clone());
                slice_lse[job].push(log_sum_exp(scores.clone()));
                let (local, inside) = local_targets(rows, targets, &device);
                let inside = if inside.dtype() == dtype { inside } else { inside.cast(dtype) };
                add(
                    &mut target_logit[job],
                    scores.clone().gather(1, local).mul(inside),
                );
                slice_logits.push(scores);
            }
            logits.push(slice_logits);
            device.flush().expect("device failed");
        }

        let lse: Vec<Tensor<2>> = slice_lse
            .into_iter()
            .map(|parts| log_sum_exp(Tensor::cat(parts, 1)))
            .collect();
        let mut loss: Option<Tensor<1>> = None;
        for (lse, target) in lse.iter().zip(target_logit) {
            add(
                &mut loss,
                lse.clone()
                    .sub(target.expect("a slice holds the target"))
                    .sum(),
            );
        }

        let mut hidden_grad: Vec<Option<Tensor<2>>> = vec![None; jobs.len()];
        for ((index, rows), slice_logits) in ranges.into_iter().enumerate().zip(logits) {
            let readout = self.readout_for(index, rows.clone(), dtype);
            let mut grad: Option<Tensor<2>> = None;
            for (job, ((hidden, targets), scores)) in jobs.iter().zip(slice_logits).enumerate() {
                let (local, inside) = local_targets(&rows, targets, &device);
                let inside = if inside.dtype() == dtype { inside } else { inside.cast(dtype) };
                let delta = scores
                    .sub(lse[job].clone())
                    .exp()
                    .scatter(1, local, inside.neg(), IndexingUpdateOp::Add)
                    .mul_scalar(scale);
                add(&mut hidden_grad[job], delta.clone().matmul(readout.clone()));
                add(&mut grad, delta.transpose().matmul(hidden.clone()));
            }
            self.add_grad(index, rows, grad.expect("at least one job"));
        }

        let loss = download(loss.expect("at least one job"))[0] * scale;
        let hidden_grad = hidden_grad
            .into_iter()
            .map(|part| part.expect("at least one slice"))
            .collect();
        (loss, Tensor::cat(hidden_grad, 0))
    }

    /// On the host, in f64: the same on every device.
    pub fn grad_sum_squares(&self) -> f64 {
        match &self.store {
            Store::Device { grad, .. } => grad
                .clone()
                .map_or(0.0, |grad| sum_squares(&download(grad))),
            Store::Host(slices) => slices.iter().map(|slice| sum_squares(&slice.grad)).sum(),
        }
    }

    pub fn apply(&mut self, update: &Update) {
        let numel = self.numel();
        self.compute = None;
        match &mut self.store {
            Store::Device {
                value,
                exp_avg,
                exp_avg_sq,
                grad,
            } => {
                let grad = grad
                    .take()
                    .unwrap_or_else(|| value.zeros_like())
                    .reshape([numel]);
                let p = value.clone().reshape([numel]);
                let (p, m, v) =
                    adamw_device(p, grad, exp_avg.clone(), exp_avg_sq.clone(), update, false);
                (*value, *exp_avg, *exp_avg_sq) = (p.reshape([self.vocab, self.dim]), m, v);
            }
            Store::Host(slices) => {
                for slice in slices.iter_mut() {
                    slice.master.apply(&slice.grad, update);
                }
                self.zero_grad();
            }
        }
    }

    pub fn zero_grad(&mut self) {
        match &mut self.store {
            Store::Device { grad, .. } => *grad = None,
            Store::Host(slices) => slices.iter_mut().for_each(|slice| slice.grad.fill(0.0)),
        }
    }

    /// `_wte_row_mean`, in f64 throughout.
    pub fn row_mean(&self) -> Vec<f64> {
        let mut total = vec![0.0; self.dim];
        for piece in self.weights() {
            for row in piece.chunks(self.dim) {
                total
                    .iter_mut()
                    .zip(row)
                    .for_each(|(total, x)| *total += f64::from(*x));
            }
        }
        total
            .into_iter()
            .map(|total| total / self.vocab as f64)
            .collect()
    }

    /// `_wte_project_step`: of the update's shift shared by every row, keeps `beta`.
    pub fn keep_shared_shift(&mut self, mean_before: &[f64], beta: f64) {
        let mean_after = self.row_mean();
        let shift: Vec<f32> = mean_after
            .iter()
            .zip(mean_before)
            .map(|(a, b)| ((a - b) * (1.0 - beta)) as f32)
            .collect();
        match &mut self.store {
            Store::Device { value, .. } => {
                *value = value
                    .clone()
                    .sub(upload(&shift, &self.device).reshape([1, self.dim]));
            }
            Store::Host(slices) => {
                for row in slices
                    .iter_mut()
                    .flat_map(|slice| slice.master.weights.chunks_mut(self.dim))
                {
                    row.iter_mut()
                        .zip(&shift)
                        .for_each(|(x, shift)| *x -= shift);
                }
            }
        }
    }

    /// The weights in host RAM, in pieces.
    pub fn weights(&self) -> Vec<Cow<'_, [f32]>> {
        match &self.store {
            Store::Device { value, .. } => vec![Cow::Owned(download(value.clone()))],
            Store::Host(slices) => slices
                .iter()
                .map(|slice| Cow::Borrowed(slice.master.weights.as_slice()))
                .collect(),
        }
    }

    pub fn write_grads(&self, out: &mut impl Write) -> io::Result<()> {
        match &self.store {
            Store::Device { value, grad, .. } => flat::write(
                out,
                &download(grad.clone().unwrap_or_else(|| value.zeros_like())),
            ),
            Store::Host(slices) => slices
                .iter()
                .try_for_each(|slice| flat::write(out, &slice.grad)),
        }
    }

    #[cfg(test)]
    pub fn exp_avg(&self) -> Vec<f32> {
        match &self.store {
            Store::Device { exp_avg, .. } => download(exp_avg.clone()),
            Store::Host(slices) => slices
                .iter()
                .flat_map(|slice| slice.master.exp_avg.iter().copied())
                .collect(),
        }
    }

    #[cfg(test)]
    pub fn grad(&self) -> Vec<f32> {
        let mut out = Vec::new();
        self.write_grads(&mut out).expect("writing to memory");
        out.chunks(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().expect("4 bytes")))
            .collect()
    }
}

fn ids(tokens: &[i64], device: &Device) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(tokens.to_vec(), [tokens.len()]), device)
}

/// Row of each target inside `rows`, and 1 where it belongs to them (elsewhere
/// row 0 and weight 0).
fn local_targets(
    rows: &Range<usize>,
    targets: &[i64],
    device: &Device,
) -> (Tensor<2, Int>, Tensor<2>) {
    let range = rows.start as i64..rows.end as i64;
    let inside = |id: &i64| range.contains(id);
    let local: Vec<i64> = targets
        .iter()
        .map(|id| if inside(id) { id - range.start } else { 0 })
        .collect();
    let weight: Vec<f32> = targets.iter().map(|id| f32::from(inside(id))).collect();
    let shape = [targets.len(), 1];
    let local = Tensor::from_data(TensorData::new(local, shape), device);
    (
        local,
        Tensor::from_data(TensorData::new(weight, shape), device),
    )
}

/// Over dimension 1, keeping it.
fn log_sum_exp(x: Tensor<2>) -> Tensor<2> {
    let shift = x.clone().max_dim(1);
    x.sub(shift.clone()).exp().sum_dim(1).log().add(shift)
}

fn add<const D: usize>(total: &mut Option<Tensor<D>>, part: Tensor<D>) {
    *total = Some(match total.take() {
        Some(total) => total.add(part),
        None => part,
    });
}
