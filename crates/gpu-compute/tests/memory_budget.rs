// verification-level: V5
//! Integration tests for memory budget reporting.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use gpu_compute::vulkan::Context;

#[test]
fn memory_budget_returns_report_when_supported() -> Result<(), gpu_compute::vulkan::Error> {
    let ctx = Context::builder().build()?;
    let budget = ctx.memory_budget();

    if let Some(report) = budget {
        assert!(!report.heaps.is_empty(), "heaps should not be empty");
        assert!(report.total() > 0, "total memory should be > 0");
        assert!(report.available() > 0, "available memory should be > 0");
        assert!(report.usage() <= report.total(), "usage should be <= total");
    }

    Ok(())
}
