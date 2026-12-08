//! crowdgpt-burn: the CrowdGPT client in Rust, training on Burn, for GPUs
//! PyTorch can't drive (Vulkan, Metal, WebGPU).

mod bench;
mod client;
mod coordinator;
mod data;
mod devices;
mod dump;
mod engram;
#[cfg(test)]
mod fake;
mod flat;
mod head;
mod heartbeat;
mod model;
mod net;
mod spk2;
mod state;
mod submit;
mod task;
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
    /// Train in the coordinator's rounds, as client.py --headless does
    Run(client::Args),
    /// Train a saved task and write its delta file, without the coordinator
    Task(task::Args),
}

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::Bench(args) => bench::run(&args),
        Command::Devices => devices::run(),
        Command::Dump(args) => dump::run(&args),
        Command::Run(args) => client::run(&args),
        Command::Task(args) => task::run(&args),
    }
}
