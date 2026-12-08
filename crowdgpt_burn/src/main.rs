//! crowdgpt-burn: CrowdGPT training on Burn, for GPUs PyTorch can't drive
//! (Vulkan, Metal, WebGPU). The Python client keeps the protocol, the data and
//! the uploads.

mod bench;
mod data;
mod devices;
mod dump;
mod engram;
mod flat;
mod head;
mod model;
mod net;
mod spk2;
mod upload;
mod weights;

use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// CrowdGPT training on Burn
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Tokens/s of the training step, as tools/bench_throughput.py reports it
    Bench(bench::Args),
    /// The GPUs this build can train on, as JSON
    Devices,
    /// Train on given weights and tokens, for tools/compare_burn.py
    Dump(dump::Args),
}

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::Bench(args) => bench::run(&args),
        Command::Devices => devices::run(),
        Command::Dump(args) => dump::run(&args),
    }
}
