//! The memory a device trains with, `memory_config["ram_gb"]`, measured as
//! client.py's `auto_detect_vram_budget` measures it: a GPU's free and total
//! memory, an integrated GPU's share of system RAM, the CPU's available RAM.
//! On Linux/Windows the GPU figure comes from Vulkan; on macOS it follows
//! client.py's unified-memory share of physical RAM.

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
use std::ffi::CStr;

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
use ash::vk;
use burn::tensor::Device;
use sysinfo::{MemoryRefreshKind, RefreshKind, System};

use crate::placement::{self, UNMEASURED_GB};

/// What a GPU's driver reports.
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
struct Gpu {
    total: u64,
    free: u64,
    integrated: bool,
}

/// `memory_config["ram_gb"]` for `device`, before `--vram-gb`. As in client.py,
/// a GPU that can't be measured falls back to the CPU's figure.
pub fn measure(device: &Device) -> f64 {
    let ram = RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram());
    let system = System::new_with_specifics(ram);
    #[cfg(target_os = "macos")]
    if device.identity().is_some() {
        return macos_gb(&system);
    }
    #[cfg(target_os = "ios")]
    if device.identity().is_some() {
        return ios_gb();
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let gpu = device.identity().and_then(|identity| {
            let pci = identity.physical.and_then(|physical| physical.pci_address);
            let pci = pci.map(|address| {
                (
                    address.domain,
                    address.bus,
                    address.device,
                    address.function,
                )
            });
            vulkan(&identity.name, pci)
                .inspect_err(|error| log::warn!("GPU memory unknown: {error}"))
                .ok()
        });
        if let Some(Gpu {
            total,
            free,
            integrated,
        }) = gpu
        {
            return placement::usable_gb(total, free, integrated.then(|| system.total_memory()));
        }
    }
    if system.available_memory() > 0 {
        placement::cpu_gb(system.available_memory())
    } else {
        UNMEASURED_GB
    }
}

/// Apple Silicon unified memory: `hw.memsize` times the UMA share, minus the
/// safety margin, as client.py does for MPS (`torch.mps.recommended_max_memory`
/// is about the same share of RAM).
#[cfg(target_os = "macos")]
fn macos_gb(system: &System) -> f64 {
    let share = std::env::var("CROWDGPT_UMA_VRAM_SHARE")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.75)
        .clamp(0.4, 1.0);
    let total_gb = system.total_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    let usable = (total_gb * share - 1.0).max(0.5);
    (usable * 100.0).round() / 100.0
}

/// iPadOS and iOS: what the system still lets this app allocate
/// (`os_proc_available_memory`, which the increased-memory-limit entitlement
/// raises), minus the safety margin. The GPU shares this memory, so it is
/// the whole budget.
#[cfg(target_os = "ios")]
fn ios_gb() -> f64 {
    unsafe extern "C" {
        fn os_proc_available_memory() -> usize;
    }
    // SAFETY: a plain query of libSystem, with no arguments (iOS 13 and later).
    let available = unsafe { os_proc_available_memory() } as u64;
    placement::cpu_gb(available)
}

/// The largest device-local heap of the Vulkan device at `pci` (or, without a
/// PCI address, named `name`). Its free memory is the budget left to this
/// process (`VK_EXT_memory_budget`), or the whole heap without that extension.
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn vulkan(name: &str, pci: Option<(u32, u8, u8, u8)>) -> Result<Gpu, String> {
    // SAFETY: the loader is the system's Vulkan; nothing it returns outlives the instance.
    let entry =
        unsafe { ash::Entry::load() }.map_err(|error| format!("no Vulkan loader: {error}"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
    // SAFETY: a plain instance, no layers or extensions, destroyed below.
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )
    }
    .map_err(|error| format!("Vulkan instance: {error}"))?;
    let found = find(&instance, name, pci);
    // SAFETY: no object made from the instance is alive.
    unsafe { instance.destroy_instance(None) };
    found
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
fn find(
    instance: &ash::Instance,
    name: &str,
    pci: Option<(u32, u8, u8, u8)>,
) -> Result<Gpu, String> {
    // SAFETY: `instance` is valid, and so is every handle it enumerates.
    let devices =
        unsafe { instance.enumerate_physical_devices() }.map_err(|error| error.to_string())?;
    for device in devices {
        let extensions =
            unsafe { instance.enumerate_device_extension_properties(device) }.unwrap_or_default();
        let has = |wanted: &CStr| {
            extensions
                .iter()
                .any(|ext| ext.extension_name_as_c_str() == Ok(wanted))
        };
        let properties = unsafe { instance.get_physical_device_properties(device) };
        let matches = match pci.filter(|_| has(vk::EXT_PCI_BUS_INFO_NAME)) {
            Some(wanted) => {
                let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
                let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut bus);
                unsafe { instance.get_physical_device_properties2(device, &mut all) };
                (
                    bus.pci_domain,
                    bus.pci_bus as u8,
                    bus.pci_device as u8,
                    bus.pci_function as u8,
                ) == wanted
            }
            None => properties
                .device_name_as_c_str()
                .is_ok_and(|own| own.to_string_lossy() == name),
        };
        if !matches {
            continue;
        }
        let with_budget = has(vk::EXT_MEMORY_BUDGET_NAME);
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let heaps = {
            let mut memory = vk::PhysicalDeviceMemoryProperties2::default();
            if with_budget {
                memory = memory.push_next(&mut budget);
            }
            unsafe { instance.get_physical_device_memory_properties2(device, &mut memory) };
            memory.memory_properties.memory_heaps_as_slice().to_vec()
        };
        let (index, heap) = heaps
            .iter()
            .enumerate()
            .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, heap)| heap.size)
            .ok_or("no device-local memory")?;
        let free = if with_budget {
            budget.heap_budget[index].saturating_sub(budget.heap_usage[index])
        } else {
            heap.size
        };
        let integrated = properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        return Ok(Gpu {
            total: heap.size,
            free,
            integrated,
        });
    }
    Err(format!("{name} is not among the Vulkan devices"))
}
