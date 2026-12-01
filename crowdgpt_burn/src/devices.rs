//! `crowdgpt-burn devices` and the `--device` selector. The JSON is for the
//! client's GPU picker; `gpu:N` is entry N, like `cuda:N`.

use burn::tensor::{Device, DeviceKind};
use serde_json::json;

const USAGE: &str = "\
usage: crowdgpt-burn devices

Prints the GPUs this build can reach as JSON; `--device gpu:N` selects entry N.";

pub enum Selector {
    /// The GPU wgpu ranks first; `CUBECL_WGPU_DEFAULT_DEVICE` overrides it.
    Auto,
    Gpu(usize),
    /// Burn's CPU backend.
    Cpu,
}

impl Selector {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            _ => text
                .strip_prefix("gpu:")
                .and_then(|index| index.parse().ok())
                .map(Self::Gpu)
                .ok_or(format!("--device must be auto, cpu or gpu:N, not {text:?}")),
        }
    }

    /// For the JSON, like `str(torch.device)`.
    pub fn label(&self) -> String {
        match self {
            Self::Auto => "auto".into(),
            Self::Gpu(index) => format!("gpu:{index}"),
            Self::Cpu => "cpu".into(),
        }
    }

    pub fn open(&self) -> Result<Device, String> {
        match *self {
            Self::Auto => Ok(Device::wgpu(DeviceKind::DefaultDevice)),
            Self::Cpu => Ok(Device::flex()),
            Self::Gpu(index) => {
                let mut gpus = Device::enumerate_physical();
                if index >= gpus.len() {
                    return Err(format!(
                        "gpu:{index} does not exist: `crowdgpt-burn devices` lists {} GPU(s)",
                        gpus.len()
                    ));
                }
                gpus.swap_remove(index)
                    .devices
                    .into_vec()
                    .into_iter()
                    .next()
                    .ok_or(format!("gpu:{index} has no device this build can open"))
            }
        }
    }
}

pub fn main(argv: &[String]) -> i32 {
    if let Some(arg) = argv.first() {
        if arg == "-h" || arg == "--help" {
            println!("{USAGE}");
            return 0;
        }
        eprintln!("crowdgpt-burn devices: unknown option {arg:?}\n{USAGE}");
        return 2;
    }
    let gpus: Vec<_> = Device::enumerate_physical()
        .into_iter()
        .enumerate()
        .map(|(index, gpu)| {
            json!({
                "index": index,
                "name": gpu.name,
                "pciAddress": gpu.physical.pci_address.map(|address| address.to_string()),
                "vendor": gpu.physical.vendor.map(|vendor| vendor.to_string()),
            })
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&gpus).expect("the list serialises"));
    0
}
