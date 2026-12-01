//! crowdgpt-burn: CrowdGPT training on Burn, for GPUs PyTorch can't drive
//! (Vulkan, Metal, WebGPU). The Python client keeps the protocol, the data and
//! the uploads.

mod bench;
mod devices;
mod model;

const USAGE: &str = "\
usage: crowdgpt-burn <command> [options]

commands:
  bench     tokens/s of the training step, as tools/bench_throughput.py reports it
  devices   the GPUs this build can train on, as JSON";

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("bench") => bench::main(&args[1..]),
        Some("devices") => devices::main(&args[1..]),
        Some("-h" | "--help") => {
            println!("{USAGE}");
            0
        }
        Some(other) => {
            eprintln!("crowdgpt-burn: unknown command {other:?}\n{USAGE}");
            2
        }
        None => {
            eprintln!("{USAGE}");
            2
        }
    };
    std::process::exit(code);
}
