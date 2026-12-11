// verification-level: V5
//! `L89.B.1`: Acceptance test for persistent descriptor set cache and zero steady-state allocations.
//!
//! Asserts that `descriptor_set_allocations == 0` across 16 consecutive decode steps after step 1 warmup,
//! and that `vkResetDescriptorPool` is never invoked per token.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::error::Error;

use ash::vk::Handle;
use gpu_compute::{
    dispatch::Dispatch,
    vulkan::{
        Context, Error as VulkanError,
        command::{BufferBindingKey, PersistentDescriptorCache},
    },
};

const NUM_ELEMENTS: usize = 256;
const STEPS_AFTER_WARMUP: usize = 16;

const KERNEL_A_WGSL: &str = include_str!("shaders/double_into.tmpl.wgsl");
const KERNEL_B_WGSL: &str = include_str!("shaders/add_seven_into.tmpl.wgsl");

#[test]
fn test_persistent_descriptor_cache_zero_alloc() -> Result<(), Box<dyn Error>> {
    let ctx = match Context::new() {
        Ok(c) => c,
        Err(VulkanError::LoaderUnavailable(_) | VulkanError::NoDevice | VulkanError::Vulkan(_)) => {
            eprintln!("Vulkan unavailable; skipping live device test");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };

    let kernel_a = ctx.kernel(KERNEL_A_WGSL)?;
    let kernel_b = ctx.kernel(KERNEL_B_WGSL)?;

    let initial = vec![1u32; NUM_ELEMENTS];
    let buf_in = ctx.storage_from(&initial)?;
    let buf_out = ctx.storage::<u32>(NUM_ELEMENTS)?;

    let mut cmd = ctx.command_list()?;

    // Step 1: Warmup step. Descriptors are allocated for the distinct layouts.
    cmd.begin()?;
    cmd.dispatch(&kernel_a, Dispatch::linear(4), &[&buf_in, &buf_out])?;
    cmd.barrier(
        gpu_compute::vulkan::Stage::Compute,
        gpu_compute::vulkan::Stage::Compute,
    )?;
    cmd.dispatch(&kernel_b, Dispatch::linear(4), &[&buf_out, &buf_in])?;
    cmd.submit()?;
    cmd.wait()?;

    let warmup_allocations = cmd.descriptor_set_allocations();
    assert!(
        warmup_allocations > 0,
        "Warmup step 1 must allocate initial descriptor sets, found {warmup_allocations}"
    );

    // Reset allocation counters to test steady-state t >= 2.
    cmd.reset_descriptor_allocation_counters();
    assert_eq!(cmd.descriptor_set_allocations(), 0);
    assert_eq!(cmd.descriptor_pool_resets(), 0);

    // Steps 2..17: 16 consecutive decode steps.
    for step in 2..=(STEPS_AFTER_WARMUP + 1) {
        cmd.begin()?;
        cmd.dispatch(&kernel_a, Dispatch::linear(4), &[&buf_in, &buf_out])?;
        cmd.barrier(
            gpu_compute::vulkan::Stage::Compute,
            gpu_compute::vulkan::Stage::Compute,
        )?;
        cmd.dispatch(&kernel_b, Dispatch::linear(4), &[&buf_out, &buf_in])?;
        cmd.submit()?;
        cmd.wait()?;

        let allocs = cmd.descriptor_set_allocations();
        let resets = cmd.descriptor_pool_resets();
        assert_eq!(
            allocs, 0,
            "Step {step}: steady-state decode must perform 0 vkAllocateDescriptorSets, found {allocs}"
        );
        assert_eq!(
            resets, 0,
            "Step {step}: steady-state decode must perform 0 vkResetDescriptorPool, found {resets}"
        );
    }

    assert_eq!(
        cmd.descriptor_set_allocations(),
        0,
        "Total allocations across 16 consecutive decode steps must be exactly 0"
    );
    assert_eq!(
        cmd.descriptor_pool_resets(),
        0,
        "Total pool resets across 16 consecutive decode steps must be exactly 0"
    );

    Ok(())
}

#[test]
fn test_buffer_binding_key_equality_and_hashing() {
    let key1 = BufferBindingKey::new(ash::vk::Buffer::from_raw(100), 0, 1024);
    let key2 = BufferBindingKey::new(ash::vk::Buffer::from_raw(100), 0, 1024);
    let key3 = BufferBindingKey::new(ash::vk::Buffer::from_raw(100), 64, 1024);

    assert_eq!(key1, key2);
    assert_ne!(key1, key3);
}

#[test]
fn test_persistent_descriptor_cache_initial_state() {
    let pool = ash::vk::DescriptorPool::from_raw(1);
    let cache = PersistentDescriptorCache::new(pool);
    assert_eq!(cache.descriptor_set_allocations(), 0);
    assert_eq!(cache.descriptor_pool_resets(), 0);
    assert_eq!(cache.cached_count(), 0);
    assert!(!cache.should_reset());
}
