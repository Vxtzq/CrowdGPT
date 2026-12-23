//! `--check`: whether this machine can train, without weights and without the coordinator.
//!
//! Opening the device already loads the GPU libraries and compiles every kernel. The check
//! then runs one compiled kernel and one GEMM and compares both with the CPU, so a wrong
//! architecture, a missing NVRTC or cuBLAS, or a broken driver shows up here and not in the
//! middle of a round. The CrowdGPT client runs it before it picks crowdgpt-rs over Burn.

use crate::backend::{Arg, Device, KERNEL_NAMES};
use anyhow::{Context, Result, bail};

/// `C = A·B` for row-major `A` (m×k) and `B` (k×n), the layout of [`Device::gemm`].
pub fn cpu_gemm(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for l in 0..k {
            let av = a[i * k + l];
            for j in 0..n {
                c[i * n + j] += av * b[l * n + j];
            }
        }
    }
    c
}

/// Largest `|got - want| / max(|want|, 1)`, or infinity when the lengths differ or a value
/// is not finite.
pub fn max_rel_err(got: &[f32], want: &[f32]) -> f32 {
    if got.len() != want.len() {
        return f32::INFINITY;
    }
    let mut worst = 0.0f32;
    for (&g, &w) in got.iter().zip(want) {
        if !g.is_finite() || !w.is_finite() {
            return f32::INFINITY;
        }
        worst = worst.max((g - w).abs() / w.abs().max(1.0));
    }
    worst
}

/// The one line the check prints: `[check] ok <device>` or `[check] fail <reason>`.
pub fn line(result: &Result<String>) -> String {
    match result {
        Ok(device) => format!("[check] ok {device}"),
        Err(e) => {
            let reason = format!("{e:#}");
            format!(
                "[check] fail {}",
                reason.split_whitespace().collect::<Vec<_>>().join(" ")
            )
        }
    }
}

/// Multiples of 1/8 in [-1, 1]: exact in fp32, TF32 and bf16, so a correct GEMM of them is
/// exact too whatever math mode the library picks.
fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7 + seed * 3) % 17) as f32 / 8.0 - 1.0)
        .collect()
}

/// Run the kernel and the GEMM on `dev`. Returns the device name and backend version.
pub fn run(dev: &Device) -> Result<String> {
    for &name in KERNEL_NAMES {
        if !dev.has_kernel(name) {
            bail!("kernel {name} did not compile");
        }
    }

    let n = 1000;
    let x = values(n, 0);
    let buf = dev.clone_htod(&x).context("copying to the GPU")?;
    dev.launch(
        "k_scale",
        (n.div_ceil(256) as u32, 1, 1),
        (256, 1, 1),
        &[Arg::buf(&buf), Arg::I64(n as i64), Arg::F32(0.5)],
    )
    .context("running k_scale")?;
    dev.sync().context("running k_scale")?;
    let want: Vec<f32> = x.iter().map(|v| v * 0.5).collect();
    let err = max_rel_err(&dev.clone_dtoh(&buf)?, &want);
    if err != 0.0 {
        bail!("k_scale gave wrong values (relative error {err:.1e})");
    }

    let (m, n, k) = (64, 48, 32);
    let (a, b) = (values(m * k, 1), values(k * n, 2));
    let (da, db) = (dev.clone_htod(&a)?, dev.clone_htod(&b)?);
    let dc = dev.alloc_zeros(m * n)?;
    dev.gemm(false, false, m, n, k, 1.0, &da, &db, 0.0, &dc)
        .context("running a GEMM")?;
    dev.sync().context("running a GEMM")?;
    let err = max_rel_err(&dev.clone_dtoh(&dc)?, &cpu_gemm(&a, &b, m, n, k));
    if err > 1e-3 {
        bail!("the GEMM gave wrong values (relative error {err:.1e})");
    }
    Ok(format!("{} ({})", dev.name(), dev.backend_version()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, anyhow};

    #[test]
    fn cpu_gemm_matches_a_hand_computed_product() {
        // [1 2 3; 4 5 6] · [7 8; 9 10; 11 12]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        assert_eq!(cpu_gemm(&a, &b, 2, 2, 3), vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn max_rel_err_flags_one_wrong_value() {
        let want = [1.0, -2.0, 100.0, 0.0];
        assert_eq!(max_rel_err(&want, &want), 0.0);
        let got = [1.0, -2.0, 101.0, 0.0];
        assert!((max_rel_err(&got, &want) - 0.01).abs() < 1e-6);
        assert_eq!(max_rel_err(&[1.0], &want), f32::INFINITY);
        assert_eq!(
            max_rel_err(&[f32::NAN, -2.0, 100.0, 0.0], &want),
            f32::INFINITY
        );
    }

    #[test]
    fn line_is_one_line_for_ok_and_fail() {
        assert_eq!(
            line(&Ok("GPU 0 (CUDA 12.4)".into())),
            "[check] ok GPU 0 (CUDA 12.4)"
        );
        let err: Result<String> = Err(anyhow!("NVRTC compile for compute_75:\nbad arch"))
            .context("opening the CUDA device");
        let l = line(&err);
        assert!(l.starts_with("[check] fail opening the CUDA device"), "{l}");
        assert!(l.contains("bad arch") && !l.contains('\n'), "{l}");
    }
}
