//! Prints the compute devices `gpu-compute` can see, and their relevant limits.
//!
//! ```sh
//! cargo run --example devices
//! ```

#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::io::{self, Write};

use gpu_compute::vulkan::Context;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::stdout().lock();
    let devices = Context::available_devices()?;
    if devices.is_empty() {
        writeln!(out, "no Vulkan devices found")?;
        return Ok(());
    }

    for (index, device) in devices.iter().enumerate() {
        writeln!(out, "[{index}] {} ({:?})", device.name, device.kind)?;
        writeln!(
            out,
            "      push constants  {} bytes",
            device.max_push_constant_size
        )?;
        writeln!(out, "      workgroup size  {:?}", device.max_workgroup_size)?;
        writeln!(
            out,
            "      workgroup count {:?}",
            device.max_workgroup_count
        )?;
        writeln!(
            out,
            "      invocations     {}",
            device.max_workgroup_invocations
        )?;
        writeln!(
            out,
            "      bindings        {} storage, {} uniform",
            device.max_storage_buffer_bindings, device.max_uniform_buffer_bindings
        )?;
    }

    // Without `device_index`, the builder picks the best available device.
    let ctx = Context::new()?;
    writeln!(out, "\nselected: {}", ctx.device_name())?;

    Ok(())
}
