//! The tied embedding/readout. It stays in host RAM as vocabulary slices, in
//! the server's row order; only the slice in use is on the device.

use std::io::{self, Write};

use burn::tensor::{Device, IndexingUpdateOp, Int, Tensor, TensorData};

use crate::flat::{self, Weights};
use crate::model::{Master, Update, add_assign, sum_squares, upload};

struct Slice {
    start: usize,
    master: Master,
    grad: Vec<f32>,
}

impl Slice {
    fn upload(&self, dim: usize, device: &Device) -> Tensor<2> {
        let rows = self.master.weights.len() / dim;
        upload(&self.master.weights, device).reshape([rows, dim])
    }

    /// Row of each target inside the slice, and 1 where it belongs to it
    /// (elsewhere row 0 and weight 0).
    fn targets(&self, dim: usize, targets: &[i64], device: &Device) -> (Tensor<2, Int>, Tensor<2>) {
        let range = self.start as i64..(self.start + self.master.weights.len() / dim) as i64;
        let inside = |id: &i64| range.contains(id);
        let local: Vec<i64> = targets.iter().map(|id| if inside(id) { id - range.start } else { 0 }).collect();
        let weight: Vec<f32> = targets.iter().map(|id| f32::from(inside(id))).collect();
        let shape = [targets.len(), 1];
        (
            Tensor::from_data(TensorData::new(local, shape), device),
            Tensor::from_data(TensorData::new(weight, shape), device),
        )
    }
}

pub struct Head {
    dim: usize,
    slices: Vec<Slice>,
    device: Device,
}

impl Head {
    /// `vocab_chunk` rows per slice; 0 means a single slice.
    pub fn new(vocab: usize, dim: usize, vocab_chunk: usize, weights: &mut Weights, device: &Device) -> Self {
        let chunk = if vocab_chunk == 0 { vocab } else { vocab_chunk.min(vocab) };
        // lm_head's init, as in client.py. Rows are drawn in order, so the
        // weights don't depend on the slicing.
        let bound = 1.0 / (dim as f32).sqrt();
        let slices = (0..vocab)
            .step_by(chunk)
            .map(|start| {
                let end = (start + chunk).min(vocab);
                let weights = weights.take((end - start) * dim, |rng| rng.uniform(bound));
                let grad = vec![0.0; weights.len()];
                let master = Master::new(format!("wte.weight[{start}:{end}]"), weights, false);
                Slice { start, master, grad }
            })
            .collect();
        Self { dim, slices, device: device.clone() }
    }

    pub fn numel(&self) -> usize {
        self.slices.iter().map(|slice| slice.master.weights.len()).sum()
    }

    /// Slice and float range of a token's row.
    fn row(&self, id: i64) -> (usize, std::ops::Range<usize>) {
        let chunk = self.slices[0].master.weights.len() / self.dim;
        let (slice, row) = (id as usize / chunk, id as usize % chunk);
        (slice, row * self.dim..(row + 1) * self.dim)
    }

    /// The tokens' rows, one after the other.
    pub fn embed(&self, tokens: &[i64]) -> Vec<f32> {
        let mut rows = Vec::with_capacity(tokens.len() * self.dim);
        for &id in tokens {
            let (slice, range) = self.row(id);
            rows.extend_from_slice(&self.slices[slice].master.weights[range]);
        }
        rows
    }

    pub fn embed_backward(&mut self, tokens: &[i64], grad: &[f32]) {
        for (&id, part) in tokens.iter().zip(grad.chunks(self.dim)) {
            let (slice, range) = self.row(id);
            for (total, value) in self.slices[slice].grad[range].iter_mut().zip(part) {
                *total += value;
            }
        }
    }

    /// Cross-entropy of `hidden` (`[rows, dim]`), summed and times `scale`, and
    /// its gradient with respect to `hidden`; the readout's gradient stays here.
    /// No device job sees more than `job_rows` rows and one slice.
    ///
    /// Two passes over the slices: the first collects the logits and their
    /// log-sum-exp over the whole vocabulary, the second turns them into
    /// `softmax - one_hot`.
    pub fn loss_backward(
        &mut self,
        hidden: Tensor<2>,
        targets: &[i64],
        scale: f32,
        job_rows: usize,
    ) -> (f32, Tensor<2>) {
        let (dim, device) = (self.dim, self.device.clone());
        let jobs: Vec<(Tensor<2>, &[i64])> = targets
            .chunks(job_rows)
            .enumerate()
            .map(|(i, targets)| (hidden.clone().narrow(0, i * job_rows, targets.len()), targets))
            .collect();

        let mut logits: Vec<Vec<Tensor<2>>> = Vec::with_capacity(self.slices.len());
        let mut slice_lse: Vec<Vec<Tensor<2>>> = vec![Vec::new(); jobs.len()];
        let mut target_logit: Vec<Option<Tensor<2>>> = vec![None; jobs.len()];
        for slice in &self.slices {
            let readout = slice.upload(dim, &device).transpose();
            let mut slice_logits = Vec::with_capacity(jobs.len());
            for (job, (hidden, targets)) in jobs.iter().enumerate() {
                let scores = hidden.clone().matmul(readout.clone());
                slice_lse[job].push(log_sum_exp(scores.clone()));
                let (local, inside) = slice.targets(dim, targets, &device);
                add(&mut target_logit[job], scores.clone().gather(1, local).mul(inside));
                slice_logits.push(scores);
            }
            logits.push(slice_logits);
            device.flush().expect("device failed");
        }

        let lse: Vec<Tensor<2>> = slice_lse.into_iter().map(|parts| log_sum_exp(Tensor::cat(parts, 1))).collect();
        let mut loss: Option<Tensor<1>> = None;
        for (lse, target) in lse.iter().zip(target_logit) {
            add(&mut loss, lse.clone().sub(target.expect("a slice holds the target")).sum());
        }

        let mut hidden_grad: Vec<Option<Tensor<2>>> = vec![None; jobs.len()];
        for (slice, slice_logits) in self.slices.iter_mut().zip(logits) {
            let readout = slice.upload(dim, &device);
            let mut grad: Option<Tensor<2>> = None;
            for (job, ((hidden, targets), scores)) in jobs.iter().zip(slice_logits).enumerate() {
                let (local, inside) = slice.targets(dim, targets, &device);
                let delta = scores
                    .sub(lse[job].clone())
                    .exp()
                    .scatter(1, local, inside.neg(), IndexingUpdateOp::Add)
                    .mul_scalar(scale);
                add(&mut hidden_grad[job], delta.clone().matmul(readout.clone()));
                add(&mut grad, delta.transpose().matmul(hidden.clone()));
            }
            let data = grad.expect("at least one job").into_data();
            add_assign(&mut slice.grad, data.as_slice::<f32>().expect("fp32 gradient"));
        }

        let loss = loss.expect("at least one job").into_scalar::<f32>() * scale;
        let hidden_grad = hidden_grad.into_iter().map(|part| part.expect("at least one slice")).collect();
        (loss, Tensor::cat(hidden_grad, 0))
    }

    pub fn grad_sum_squares(&self) -> f64 {
        self.slices.iter().map(|slice| sum_squares(&slice.grad)).sum()
    }

    pub fn apply(&mut self, update: &Update) {
        for slice in &mut self.slices {
            slice.master.apply(&slice.grad, update);
        }
        self.zero_grad();
    }

    pub fn zero_grad(&mut self) {
        self.slices.iter_mut().for_each(|slice| slice.grad.fill(0.0));
    }

    /// `_wte_row_mean`, in f64 throughout.
    pub fn row_mean(&self) -> Vec<f64> {
        let mut total = vec![0.0; self.dim];
        for row in self.slices.iter().flat_map(|slice| slice.master.weights.chunks(self.dim)) {
            total.iter_mut().zip(row).for_each(|(total, x)| *total += f64::from(*x));
        }
        let rows = (self.numel() / self.dim) as f64;
        total.into_iter().map(|total| total / rows).collect()
    }

    /// `_wte_project_step`: of the update's shift shared by every row, keeps `beta`.
    pub fn keep_shared_shift(&mut self, mean_before: &[f64], beta: f64) {
        let mean_after = self.row_mean();
        let shift: Vec<f32> = mean_after.iter().zip(mean_before).map(|(a, b)| ((a - b) * (1.0 - beta)) as f32).collect();
        for row in self.slices.iter_mut().flat_map(|slice| slice.master.weights.chunks_mut(self.dim)) {
            row.iter_mut().zip(&shift).for_each(|(x, shift)| *x -= shift);
        }
    }

    pub fn weights_by_slice(&self) -> impl Iterator<Item = &[f32]> {
        self.slices.iter().map(|slice| slice.master.weights.as_slice())
    }

    pub fn write_grads(&self, out: &mut impl Write) -> io::Result<()> {
        self.slices.iter().try_for_each(|slice| flat::write(out, &slice.grad))
    }

    #[cfg(test)]
    pub fn weights(&self) -> Vec<f32> {
        self.slices.iter().flat_map(|slice| slice.master.weights.iter().copied()).collect()
    }

    #[cfg(test)]
    pub fn exp_avg(&self) -> Vec<f32> {
        self.slices.iter().flat_map(|slice| slice.master.exp_avg.iter().copied()).collect()
    }

    #[cfg(test)]
    pub fn grad(&self) -> Vec<f32> {
        self.slices.iter().flat_map(|slice| slice.grad.iter().copied()).collect()
    }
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
