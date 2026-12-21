//! `crowdgpt-burn devices` and the `--device` selector. The JSON is for the
//! client's GPU picker; `gpu:N` is entry N, like `cuda:N`.

use std::process::ExitCode;
use std::str::FromStr;

use burn::tensor::{Device, DeviceKind};
use serde_json::json;

#[derive(Clone, Copy)]
pub enum Selector {
    /// The GPU wgpu ranks first; `CUBECL_WGPU_DEFAULT_DEVICE` overrides it.
    Auto,
    Gpu(usize),
    /// Burn's CUDA runtime.
    Cuda,
    /// Burn's ROCm/HIP runtime.
    Rocm,
    /// Burn's Vulkan runtime.
    Vulkan,
    /// Burn's Metal runtime (macOS).
    Metal,
    /// Burn's CPU backend.
    Cpu,
}

impl FromStr for Selector {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        match text {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "cuda" | "burn-cuda" => Ok(Self::Cuda),
            "rocm" | "burn-rocm" => Ok(Self::Rocm),
            "vulkan" | "burn-vulkan" => Ok(Self::Vulkan),
            "metal" | "burn-metal" => Ok(Self::Metal),
            _ => text
                .strip_prefix("gpu:")
                .and_then(|index| index.parse().ok())
                .map(Self::Gpu)
                .ok_or("expected auto, cpu, cuda, rocm, vulkan, metal or gpu:N".into()),
        }
    }
}

impl Selector {
    /// For the JSON, like `str(torch.device)`.
    pub fn label(&self) -> String {
        match self {
            Self::Auto => "auto".into(),
            Self::Gpu(index) => format!("gpu:{index}"),
            Self::Cuda => "cuda".into(),
            Self::Rocm => "rocm".into(),
            Self::Vulkan => "vulkan".into(),
            Self::Metal => "metal".into(),
            Self::Cpu => "cpu".into(),
        }
    }

    /// `X-Client-Backend`: Burn and the runtime it trains on. The coordinator pools only
    /// clients whose names match, as kernels round differently.
    pub fn backend(&self) -> &'static str {
        match self {
            Self::Cpu => "BURN-CPU",
            Self::Cuda => "BURN-CUDA",
            Self::Rocm => "BURN-ROCM",
            Self::Vulkan => "BURN-VULKAN",
            Self::Metal => "BURN-METAL",
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            Self::Auto | Self::Gpu(_) => "BURN-METAL",
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            Self::Auto | Self::Gpu(_) => "BURN-VULKAN",
        }
    }

    pub fn open(&self) -> Result<Device, String> {
        match *self {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            Self::Auto => Ok(Device::metal(DeviceKind::DefaultDevice)),
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            Self::Auto => Ok(Device::wgpu(DeviceKind::DefaultDevice)),
            #[cfg(not(any(target_os = "ios", feature = "ipados")))]
            Self::Cuda => Ok(Device::cuda(0)),
            #[cfg(not(any(target_os = "ios", feature = "ipados")))]
            Self::Rocm => Ok(Device::rocm(0)),
            #[cfg(not(any(target_os = "ios", feature = "ipados")))]
            Self::Vulkan => Ok(Device::vulkan(DeviceKind::DefaultDevice)),
            // The iPadOS app's build has only Burn's Metal and CPU backends.
            #[cfg(any(target_os = "ios", feature = "ipados"))]
            Self::Cuda | Self::Rocm | Self::Vulkan => {
                Err(format!("{} is not available on iPadOS: use metal", self.label()))
            }
            Self::Metal => Ok(Device::metal(DeviceKind::DefaultDevice)),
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

/// Burn's CPU backend.
pub fn is_cpu(device: &Device) -> bool {
    device.identity().is_none()
}

/// The device's name, as `X-Client-Gpu-Name` sends it; `CPU` for Burn's CPU backend.
pub fn name(device: &Device) -> String {
    device
        .identity()
        .map_or_else(|| "CPU".into(), |identity| identity.name)
}

pub fn run() -> ExitCode {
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
    println!(
        "{}",
        serde_json::to_string_pretty(&gpus).expect("the list serialises")
    );
    ExitCode::SUCCESS
}
