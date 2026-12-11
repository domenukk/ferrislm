// verification-level: V5
//! Device discovery, selection and context lifetime.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::time::Duration;

use gpu_compute::vulkan::{Context, DeviceKind, Error};

#[test]
fn creates_a_context_on_the_default_device() -> Result<(), Error> {
    let ctx = Context::new()?;
    let info = ctx.device_info();

    assert_ne!(info.name, "");
    assert!(
        info.max_push_constant_size >= 128,
        "Vulkan guarantees >= 128 bytes"
    );
    assert!(info.max_workgroup_count.iter().all(|&c| c >= 65_535));
    assert!(info.max_workgroup_invocations >= 128);
    Ok(())
}

#[test]
fn lists_available_devices_best_first() -> Result<(), Error> {
    let devices = Context::available_devices()?;
    assert!(!devices.is_empty(), "at least one device must be present");

    let kinds: Vec<DeviceKind> = devices.iter().map(|d| d.kind).collect();
    let mut sorted = kinds.clone();
    sorted.sort_unstable();
    assert_eq!(kinds, sorted, "devices must be ranked best-first");
    Ok(())
}

#[test]
fn every_listed_device_can_be_selected_by_index() -> Result<(), Error> {
    let devices = Context::available_devices()?;
    for (index, info) in devices.iter().enumerate() {
        let ctx = Context::builder().device_index(index).build()?;
        assert_eq!(ctx.device_name(), info.name);
    }
    Ok(())
}

#[test]
fn rejects_an_out_of_range_device_index() -> Result<(), Error> {
    let available = Context::available_devices()?.len();
    let res = Context::builder().device_index(available + 10).build();

    assert!(
        matches!(res, Err(Error::DeviceIndexOutOfRange { requested, available: a })
            if requested == available + 10 && a == available),
        "unexpected result: {res:?}"
    );
    Ok(())
}

#[test]
fn exposes_the_configured_timeout() -> Result<(), Error> {
    let ctx = Context::builder()
        .app_name("timeout-test")
        .timeout(Duration::from_millis(1500))
        .build()?;
    assert_eq!(ctx.timeout(), Duration::from_millis(1500));
    Ok(())
}

#[test]
fn clones_share_one_device() -> Result<(), Error> {
    let ctx = Context::new()?;
    let clone = ctx.clone();
    assert_eq!(ctx.device_name(), clone.device_name());
    assert_eq!(ctx.raw_device().handle(), clone.raw_device().handle());

    drop(ctx);
    // The clone must keep the device alive.
    clone.wait_idle()?;
    Ok(())
}

#[test]
fn exposes_raw_handles_for_interop() -> Result<(), Error> {
    let ctx = Context::new()?;
    assert_ne!(ctx.raw_physical_device(), ash_null_physical_device());
    assert_ne!(ctx.raw_instance().handle(), ash::vk::Instance::null());
    let entry = ctx.raw_entry();
    assert!(!std::ptr::eq(entry, std::ptr::null()));
    let qfi = ctx.queue_family_index();
    assert!(qfi < 128);
    Ok(())
}

#[test]
fn reports_queue_family_and_async_transfer_info() -> Result<(), Error> {
    let ctx = Context::new()?;
    let info = ctx.device_info();

    // Verify consistency: has_async_transfer iff transfer_queue_family is Some, and
    // `DeviceInfo::transfer_queue_family` stays identical to the context's active
    // secondary queue family plan on both single-queue and multi-queue devices.
    assert_eq!(
        info.has_async_transfer,
        info.transfer_queue_family.is_some(),
        "has_async_transfer must match presence of transfer_queue_family"
    );
    assert_eq!(
        ctx.transfer_queue_family_index(),
        info.transfer_queue_family,
        "DeviceInfo::transfer_queue_family must match Context::transfer_queue_family_index"
    );
    assert_eq!(
        ctx.transfer_queue().is_some(),
        info.has_async_transfer,
        "Context::transfer_queue presence must match DeviceInfo::has_async_transfer"
    );

    if let Some(transfer_fam) = info.transfer_queue_family {
        assert!(ctx.transfer_queue().is_some());
        if let Some(transfer_queue) = ctx.transfer_queue() {
            assert_ne!(
                transfer_queue,
                ctx.compute_queue(),
                "secondary transfer queue handle must differ from primary compute queue"
            );
        }
        assert_eq!(
            ctx.has_dedicated_transfer_queue(),
            transfer_fam != ctx.queue_family_index(),
            "has_dedicated_transfer_queue must reflect whether transfer family differs from compute family"
        );
    } else {
        assert!(ctx.transfer_queue().is_none());
        assert!(!ctx.has_dedicated_transfer_queue());
    }
    let telemetry: gpu_compute::vulkan::StagingPoolTelemetry = ctx.staging_pool_telemetry();
    assert_eq!(telemetry.slot_count, 0);
    assert_eq!(telemetry.uses_transfer_queue, info.has_async_transfer);
    Ok(())
}

const fn ash_null_physical_device() -> ash::vk::PhysicalDevice {
    ash::vk::PhysicalDevice::null()
}
