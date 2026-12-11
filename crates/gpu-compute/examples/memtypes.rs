//! Scratch: dump this device's memory types to check the selection heuristic.

#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::io::{self, Write};

use gpu_compute::vulkan::{Context, ash::vk};

/// Bits to shift a byte count by to obtain mebibytes ($1024^2 = 2^{20}$).
///
/// Heap sizes are reported in bytes and can exceed the 24 bits an `f32` holds exactly,
/// so the conversion goes through an integer mebibyte count: every heap Vulkan can
/// report fits in a `u32` of MiB (up to 4 PiB), which `f64` represents exactly.
const BYTES_TO_MIB_SHIFT: u32 = 20;
/// Number of mebibytes in one gibibyte.
const MIB_PER_GIB: f64 = 1024.0;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::stdout().lock();
    let ctx = Context::new()?;
    let device_name = ctx.device_name();
    writeln!(out, "device: {device_name}\n")?;

    let instance = ctx.raw_instance();
    let pd = ctx.raw_physical_device();
    // SAFETY: `pd` came from this instance and outlives the call.
    let props = unsafe { instance.get_physical_device_memory_properties(pd) };

    writeln!(out, "heaps:")?;
    let heap_count = usize::try_from(props.memory_heap_count).map_err(|err| {
        gpu_compute::vulkan::Error::CommandListState(format!("heap count fits in usize: {err}"))
    })?;
    for (i, heap) in props.memory_heaps.iter().take(heap_count).enumerate() {
        let mebibytes = u32::try_from(heap.size >> BYTES_TO_MIB_SHIFT).map_err(|err| {
            gpu_compute::vulkan::Error::CommandListState(format!("mebibytes fits in u32: {err}"))
        })?;
        let size_gib = f64::from(mebibytes) / MIB_PER_GIB;
        let flags = heap.flags;
        writeln!(out, "  [{i}] {size_gib:>8.2} GiB  {flags:?}")?;
    }

    writeln!(out, "\nmemory types:")?;
    let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let type_count = usize::try_from(props.memory_type_count).map_err(|err| {
        gpu_compute::vulkan::Error::CommandListState(format!("type count fits in usize: {err}"))
    })?;
    for (i, ty) in props.memory_types.iter().take(type_count).enumerate() {
        let usable = ty.property_flags.contains(required);
        let heap_index = ty.heap_index;
        let status = if usable { "USABLE" } else { "" };
        let property_flags = ty.property_flags;
        writeln!(
            out,
            "  [{i}] heap {heap_index} {status:<6} {property_flags:?}"
        )?;
    }

    Ok(())
}
