//! `--check` run as the CrowdGPT client runs it, on machines without a usable GPU.

use std::process::Command;

fn check(device: &str) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_crowdgpt-rs"))
        .args(["--check", "--device", device])
        // No GPU is touched, even on a machine that has one.
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("HIP_VISIBLE_DEVICES", "")
        .env_remove("CROWDGPT_BACKEND")
        .output()
        .expect("the binary runs");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    (out.status.code().unwrap_or(-1), stdout)
}

#[test]
fn a_device_crowdgpt_rs_lacks_is_one_fail_line() {
    let (code, out) = check("vulkan");
    assert_eq!(code, 1, "{out}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 1, "{out}");
    assert!(
        lines[0].starts_with("[check] fail ") && lines[0].contains("Vulkan"),
        "{out}"
    );
}

#[test]
fn no_visible_gpu_is_one_fail_line() {
    let (code, out) = check("cuda");
    assert_eq!(code, 1, "{out}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 1, "{out}");
    assert!(lines[0].starts_with("[check] fail "), "{out}");
}

/// `cargo test --release --test check_cli -- --ignored` on a machine with a GPU. It runs the
/// binary itself, which finds NVRTC and cuBLAS the way the client's launch does.
#[test]
#[ignore]
fn check_passes_on_this_machine() {
    let out = Command::new(env!("CARGO_BIN_EXE_crowdgpt-rs"))
        .arg("--check")
        .output()
        .expect("the binary runs");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.starts_with("[check] ok "), "{stdout}");
    assert_eq!(out.status.code(), Some(0), "{stdout}");
}
