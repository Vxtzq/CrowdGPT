//! crowdgpt-burn: the CrowdGPT client in Rust, training on Burn, for GPUs
//! PyTorch can't drive (Vulkan, Metal, WebGPU).

mod account;
mod bench;
mod client;
mod coordinator;
mod dashboard;
mod data;
mod devices;
mod dump;
mod engram;
#[cfg(test)]
mod fake;
mod flat;
mod head;
mod heartbeat;
mod memory;
mod model;
mod net;
mod placement;
mod spk2;
mod spk3;
mod state;
mod submit;
mod task;
mod upload;
mod v17;
mod view;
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
    /// Compare the v1.7 trainer, Gated DeltaNet and data order with Python offline.
    V17Check(v17::Args),
    /// Tokens/s of the training step, as tools/bench_throughput.py reports it
    Bench(bench::Args),
    /// The GPUs this build can train on, as JSON
    Devices,
    /// Train on given weights and tokens, for tools/compare_burn.py
    Dump(dump::Args),
    /// Log in and save the session for `run`, as client.py --login does
    Login(account::LoginArgs),
    /// Create an account and save its session for `run`, as client.py --register does
    Register(account::RegisterArgs),
    /// Train in the coordinator's rounds, as client.py --headless does
    Run(client::Args),
    /// Train a saved task and write its delta file, without the coordinator
    Task(task::Args),
}

fn main() -> ExitCode {
    view::init();
    match Cli::parse().command {
        Command::V17Check(args) => v17::run(args),
        Command::Bench(args) => bench::run(&args),
        Command::Devices => devices::run(),
        Command::Dump(args) => dump::run(&args),
        Command::Login(args) => account::login(&args),
        Command::Register(args) => account::register(&args),
        Command::Run(args) => client::run(&args),
        Command::Task(args) => task::run(&args),
    }
}

#[test]
fn cli_accepts_v17_on_both_training_commands() {
    use clap::CommandFactory;
    Cli::command().debug_assert();
    assert!(Cli::try_parse_from(["crowdgpt-burn", "run", "--v17", "--anon"]).is_ok());
    assert!(Cli::try_parse_from(["crowdgpt-burn", "task", "--v17", "saved.json"]).is_ok());
    assert!(Cli::try_parse_from(["crowdgpt-burn", "run", "--v16", "--anon"]).is_ok());
    assert!(Cli::try_parse_from(["crowdgpt-burn", "task", "--v16", "saved.json"]).is_ok());
    assert!(Cli::try_parse_from(["crowdgpt-burn", "run", "--v17", "--v16"]).is_err());
}
