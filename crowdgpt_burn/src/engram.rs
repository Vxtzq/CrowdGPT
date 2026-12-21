//! `EngramMemory`: each (previous, current) token pair hashes to a learned row,
//! added to the current token's embedding. The table stays in host RAM, with
//! client.py's `_EngramAdam`.

use std::collections::HashMap;
use std::io::{self, Write};

use crate::flat::{self, Weights};

const INIT_STD: f32 = 0.02;

/// `_EngramAdam`'s defaults; unlike the base model's AdamW, no weight decay.
const BETA1: f64 = 0.9;
const BETA2: f64 = 0.999;
const EPS: f64 = 1e-8;

pub struct Engram {
    dim: usize,
    weights: Vec<f32>,
    // Zeroed pages take no RAM until a row is touched.
    exp_avg: Vec<f32>,
    exp_avg_sq: Vec<f32>,
    /// By row; only the rows this step touched.
    grads: HashMap<usize, Vec<f32>>,
}

impl Engram {
    pub fn new(rows: usize, dim: usize, weights: &mut Weights) -> Self {
        let weights = weights.take(rows * dim, |rng| rng.normal(INIT_STD));
        let (exp_avg, exp_avg_sq) = (vec![0.0; weights.len()], vec![0.0; weights.len()]);
        Self {
            dim,
            weights,
            exp_avg,
            exp_avg_sq,
            grads: HashMap::new(),
        }
    }

    pub fn numel(&self) -> usize {
        self.weights.len()
    }

    /// Row of each position. A sequence's first token has 0 as its previous one.
    fn rows(&self, tokens: &[i64], seq: usize) -> Vec<usize> {
        let buckets = (self.weights.len() / self.dim) as i64;
        tokens
            .chunks(seq)
            .flat_map(|sequence| {
                let previous = std::iter::once(&0).chain(sequence);
                // Needs 64 bits: the product passes 1.5e11.
                previous
                    .zip(sequence)
                    .map(move |(previous, id)| ((previous * 1_000_003 + id) % buckets) as usize)
            })
            .collect()
    }

    /// Adds each position's row to its embedding.
    pub fn add_to(&self, embedded: &mut [f32], tokens: &[i64], seq: usize) {
        for (row, out) in self
            .rows(tokens, seq)
            .into_iter()
            .zip(embedded.chunks_mut(self.dim))
        {
            for (out, value) in out.iter_mut().zip(&self.weights[row * self.dim..]) {
                *out += value;
            }
        }
    }

    /// `grad` is the embedding's: the sum passes it on unchanged.
    pub fn backward(&mut self, tokens: &[i64], seq: usize, grad: &[f32]) {
        self.backward_rows(&self.rows(tokens, seq), grad);
    }

    pub(crate) fn backward_rows(&mut self, rows: &[usize], grad: &[f32]) {
        assert_eq!(rows.len() * self.dim, grad.len());
        for (&row, part) in rows.iter().zip(grad.chunks(self.dim)) {
            let total = self.grads.entry(row).or_insert_with(|| vec![0.0; self.dim]);
            for (total, value) in total.iter_mut().zip(part) {
                *total += value;
            }
        }
    }

    pub fn grads_finite(&self) -> bool {
        self.grads.values().flatten().all(|g| g.is_finite())
    }

    pub fn zero_grad(&mut self) {
        self.grads.clear();
    }

    /// Untouched rows keep their moments too, while `step` counts every step.
    /// Unlike `SparseAdam`, eps is added after the bias correction of `v`.
    pub fn apply(&mut self, lr: f64, step: u32, grad_scale: f32) {
        let step_size = (lr / (1.0 - BETA1.powi(step as i32))) as f32;
        let bias_correction2 = (1.0 - BETA2.powi(step as i32)) as f32;
        // Subtracted in f64, as torch does: 1 - 0.999 loses digits in f32.
        let (beta1, beta2, rate1, rate2) = (
            BETA1 as f32,
            BETA2 as f32,
            (1.0 - BETA1) as f32,
            (1.0 - BETA2) as f32,
        );
        for (row, grad) in self.grads.drain() {
            let range = row * self.dim..(row + 1) * self.dim;
            let (p, m) = (
                &mut self.weights[range.clone()],
                &mut self.exp_avg[range.clone()],
            );
            let v = &mut self.exp_avg_sq[range];
            for (i, g) in grad.into_iter().enumerate() {
                let g = g * grad_scale;
                m[i] = m[i] * beta1 + g * rate1;
                v[i] = v[i] * beta2 + g * g * rate2;
                p[i] -= m[i] / ((v[i] / bias_correction2).sqrt() + EPS as f32) * step_size;
            }
        }
    }

    pub fn write_weights(&self, out: &mut impl Write) -> io::Result<()> {
        flat::write(out, &self.weights)
    }

    /// Zeros in the rows this step did not touch.
    pub fn write_grads(&self, out: &mut impl Write) -> io::Result<()> {
        let zeros = vec![0.0; self.dim];
        (0..self.weights.len() / self.dim)
            .try_for_each(|row| flat::write(out, self.grads.get(&row).unwrap_or(&zeros)))
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    #[cfg(test)]
    pub fn exp_avg(&self) -> &[f32] {
        &self.exp_avg
    }

    /// Zeros in the rows this step did not touch.
    #[cfg(test)]
    pub fn grad(&self) -> Vec<f32> {
        let mut dense = vec![0.0; self.weights.len()];
        for (row, grad) in &self.grads {
            dense[row * self.dim..(row + 1) * self.dim].copy_from_slice(grad);
        }
        dense
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engram(rows: usize, dim: usize) -> Engram {
        Engram::new(rows, dim, &mut Weights::random(0))
    }

    /// Expected values from client.py's formula, in torch.
    #[test]
    fn rows_match_client() {
        let engram = engram(227_865, 1);
        let tokens = [151_668, 151_668, 5, 921, 342, 151_668];
        assert_eq!(
            engram.rows(&tokens, 3),
            [151_668, 67_617, 143_819, 921, 200_640, 127_329]
        );
    }

    /// Expected values from client.py's `_EngramAdam(lr=1e-4)`. Rows 0 and 1 skip
    /// the second step; row 1's gradients are small enough for eps to matter.
    #[test]
    fn updates_match_client() {
        let mut engram = engram(4, 2);
        engram.weights = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8];
        let steps: [&[(usize, [f32; 2])]; 3] = [
            &[(0, [0.5, -1.0]), (1, [1e-7, -3e-8]), (2, [2.0, 0.25])],
            &[(2, [-0.75, 3.0])],
            &[(0, [-0.125, 0.5]), (1, [-2e-7, 5e-8]), (2, [1.0, -1.5])],
        ];
        for (step, touched) in (1..).zip(steps) {
            engram.grads = touched
                .iter()
                .map(|(row, grad)| (*row, grad.to_vec()))
                .collect();
            engram.apply(1e-4, step, 1.0);
            assert!(engram.grads.is_empty());
        }
        let want = [
            0.099_859_7,
            -0.199_877_14,
            0.299_938_29,
            0.400_055_59,
            -0.500_189_36,
            0.599_793_67,
            0.7,
            -0.8,
        ];
        for (got, want) in engram.weights.iter().zip(want) {
            assert!((got - want).abs() < 1e-7, "{got} instead of {want}");
        }
    }

    #[test]
    fn init_is_normal() {
        let engram = engram(1000, 64);
        let n = engram.weights.len() as f32;
        let mean = engram.weights.iter().sum::<f32>() / n;
        let std = (engram
            .weights
            .iter()
            .map(|x| (x - mean).powi(2))
            .sum::<f32>()
            / n)
            .sqrt();
        assert!(
            mean.abs() < 5e-4 && (std - INIT_STD).abs() < 5e-4,
            "mean {mean}, std {std}"
        );
    }
}
