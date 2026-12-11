//! Regression tests for [`super::PersistentDescriptorCache`].

use ash::vk::{self, Handle as _};

use super::*;
use crate::vulkan::{Context, Dispatch};

#[test]
fn buffer_binding_key_distinguishes_sampler_and_layout_without_xor_collision() {
    // Previously `range` held `sampler_raw ^ layout_raw`, so `(sampler=0x1, layout=0x2)` and
    // `(sampler=0x3, layout=0x0)` collided on `0x3`!
    let k1 = BufferBindingKey::new_image(
        vk::ImageView::from_raw(0x10),
        vk::Sampler::from_raw(0x01),
        vk::ImageLayout::from_raw(0x02),
    );
    let k2 = BufferBindingKey::new_image(
        vk::ImageView::from_raw(0x10),
        vk::Sampler::from_raw(0x03),
        vk::ImageLayout::from_raw(0x00),
    );
    assert_ne!(k1, k2);
}

#[test]
fn test_l174_b2_fallback_descriptor_bind_does_not_increment_push_descriptor_counter() -> Result<()>
{
    const WGSL: &str = include_str!("../../../../tests/shaders/write_param.tmpl.wgsl");
    let ctx = Context::new()?;
    let kernel = ctx.kernel(WGSL)?;
    let buf = ctx.storage_from(&[0_u32, 0_u32])?;
    let mut cmd = ctx.command_list()?;

    cmd.descriptor_cache.set_has_push_descriptors(true);
    cmd.descriptor_cache.reset_allocation_counters();

    cmd.descriptor_cache.record_push_or_bind_descriptors(
        &ctx.inner.instance,
        &ctx.inner.device,
        cmd.raw_command_buffer(),
        &kernel,
        &[&buf],
        false,
    )?;
    assert_eq!(
        cmd.descriptor_cache.push_descriptor_dispatches(),
        0,
        "record_push_or_bind_descriptors with push_layout_enabled=false must not increment push_descriptor_dispatches"
    );

    cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&buf], &[0_u32, 77_u32, 0, 0])?;
    assert_eq!(
        cmd.descriptor_cache.push_descriptor_dispatches(),
        0,
        "CommandList::dispatch_pushed fallback descriptor bind must keep push_descriptor_dispatches == 0"
    );
    cmd.submit()?.wait()?;
    assert_eq!(buf.read()?, vec![77_u32, 0_u32]);
    Ok(())
}

#[test]
fn test_gate_r_destroyed_vk_buffer_evicts_cached_descriptor_set_and_resets_secondary_pipeline()
-> Result<()> {
    const WGSL: &str = include_str!("../../../../tests/shaders/write_param.tmpl.wgsl");
    let ctx = Context::new()?;
    let kernel = ctx.kernel(WGSL)?;
    let mut cmd = ctx.command_list()?;
    cmd.descriptor_cache.set_has_push_descriptors(false);

    let buf_a = ctx.storage_from(&[1_u32, 2_u32])?;
    let raw_a = Binding::raw_buffer(&buf_a);
    let set_a = cmd
        .descriptor_cache
        .get_or_create(&ctx.inner.device, &kernel, &[&buf_a])?;
    assert_eq!(cmd.descriptor_cache.cached_count(), 1);

    // Dropping `buf_a` notifies `DESTROY_LOG`; even if the same raw `vk::Buffer` handle
    // is recycled for a new allocation, `evict_destroyed_handles` must purge the stale entry
    // into `retired_sets` (NOT immediately mutating/reusing `set_a` mid-CB!).
    drop(buf_a);
    let buf_b = ctx.storage_from(&[3_u32, 4_u32])?;
    assert!(!raw_a.is_null());
    let set_b = cmd
        .descriptor_cache
        .get_or_create(&ctx.inner.device, &kernel, &[&buf_b])?;
    assert!(!set_b.is_null());
    assert_ne!(
        set_a, set_b,
        "retired descriptor set must not be reused mid-recording before flush_retired_sets"
    );
    assert_eq!(cmd.descriptor_cache.cached_count(), 1);
    assert_eq!(cmd.descriptor_cache.retired_count(), 1);

    // Simulate explicit handle collision on `raw_b` via `notify_vk_buffer_destroyed`.
    let raw_b = Binding::raw_buffer(&buf_b);
    notify_vk_buffer_destroyed(ctx.inner.device.handle(), raw_b);
    cmd.descriptor_cache
        .evict_destroyed_handles(&ctx.inner.device);
    assert_eq!(
        cmd.descriptor_cache.cached_count(),
        0,
        "destroyed vk::Buffer handle must immediately evict its cached VkDescriptorSet"
    );
    assert_eq!(cmd.descriptor_cache.retired_count(), 2);

    // Flushing after CB is idle drains retired sets cleanly.
    cmd.descriptor_cache.flush_retired_sets(&ctx.inner.device);
    assert_eq!(cmd.descriptor_cache.retired_count(), 0);

    // Also verify `execute_secondary` rejects un-ended secondary list and resets primary bound_pipeline
    let mut sec = ctx.secondary_command_list()?;
    sec.dispatch_with_push_constants(
        &kernel,
        Dispatch::x(1),
        &[&buf_b],
        bytemuck::bytes_of(&[1_u32, 99_u32, 0_u32, 0_u32]),
    )?;
    assert!(
        cmd.execute_secondary(&sec).is_err(),
        "execute_secondary must reject secondary command list before end()"
    );
    sec.end()?;
    cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&buf_b], &[0_u32, 88_u32, 0, 0])?;
    assert_ne!(cmd.bound_pipeline, vk::Pipeline::null());
    cmd.execute_secondary(&sec)?;
    assert_eq!(
        cmd.bound_pipeline,
        vk::Pipeline::null(),
        "execute_secondary must invalidate primary bound_pipeline per Vulkan Spec §6.7"
    );
    cmd.dispatch_pushed(&kernel, Dispatch::x(1), &[&buf_b], &[0_u32, 55_u32, 0, 0])?;
    cmd.submit()?.wait()?;
    assert_eq!(buf_b.read()?, vec![55_u32, 99_u32]);

    // Verify sub-allocated `host_ptr` bounds check when `self.offset > self.size_bytes`
    let heap = ctx.heap(crate::vulkan::MemoryPolicy::Upload, 65_536)?;
    let pad = heap.storage::<u32>(4096)?; // 16 KiB offset
    assert_eq!(pad.len(), 4096);
    let small = heap.storage::<u32>(4)?; // 16 bytes at offset >= 16 KiB (`offset > size_bytes`)
    let small_dev: &dyn crate::buffer::DeviceBuffer = &small;
    assert!(
        small_dev.host_ptr(0).is_some(),
        "sub-allocated host_ptr(0) must succeed when self.offset > self.size_bytes"
    );
    assert!(
        small_dev.host_ptr(small_dev.size_bytes()).is_none(),
        "host_ptr(size_bytes) 1-past-end must return None"
    );
    Ok(())
}

#[test]
fn dropped_kernel_image_and_sampler_evict_cached_descriptor_sets() -> Result<()> {
    const WGSL: &str = include_str!("../../../../tests/shaders/write_param.tmpl.wgsl");
    let ctx = Context::new()?;
    let mut cmd = ctx.command_list()?;
    cmd.descriptor_cache.set_has_push_descriptors(false);

    let buf = ctx.storage_from(&[1_u32, 2_u32])?;
    let kernel = ctx.kernel(WGSL)?;
    let layout = kernel.raw_descriptor_set_layout();
    let _set = cmd
        .descriptor_cache
        .get_or_create(&ctx.inner.device, &kernel, &[&buf])?;
    assert_eq!(cmd.descriptor_cache.cached_count(), 1);

    // Drop the kernel; its `VkDescriptorSetLayout` notification evicts cache AND prevents
    // recycling under the dead layout.
    drop(kernel);
    cmd.descriptor_cache
        .evict_destroyed_handles(&ctx.inner.device);
    assert_eq!(cmd.descriptor_cache.cached_count(), 0);
    assert_eq!(cmd.descriptor_cache.retired_count(), 1);
    cmd.descriptor_cache.flush_retired_sets(&ctx.inner.device);
    assert!(
        !cmd.descriptor_cache.free_sets.contains_key(&layout),
        "descriptor set for destroyed layout must be freed, not recycled into free_sets"
    );

    // Direct synthetic notification coverage for `ImageView` and `Sampler` slots.
    let fake_view = vk::ImageView::from_raw(0xABCD_0001);
    let fake_sampler = vk::Sampler::from_raw(0xABCD_0002);
    let fake_layout = vk::DescriptorSetLayout::from_raw(0xABCD_0003);
    let mut k_view = [BufferBindingKey::default(); MAX_DESCRIPTOR_BINDINGS];
    if let Some(slot) = k_view.first_mut() {
        *slot =
            BufferBindingKey::new_image(fake_view, vk::Sampler::null(), vk::ImageLayout::GENERAL);
    }
    let key_view = DescriptorCacheKey {
        pipeline_layout: vk::PipelineLayout::from_raw(1),
        set_layout: fake_layout,
        binding_count: 1,
        bindings: k_view,
    };
    cmd.descriptor_cache.cache.insert(
        key_view,
        CacheEntry {
            set: vk::DescriptorSet::null(),
            pool: vk::DescriptorPool::null(),
            last_used: 1,
        },
    );
    let mut k_samp = [BufferBindingKey::default(); MAX_DESCRIPTOR_BINDINGS];
    if let Some(slot) = k_samp.first_mut() {
        *slot = BufferBindingKey::new_image(
            vk::ImageView::null(),
            fake_sampler,
            vk::ImageLayout::UNDEFINED,
        );
    }
    let key_samp = DescriptorCacheKey {
        pipeline_layout: vk::PipelineLayout::from_raw(2),
        set_layout: fake_layout,
        binding_count: 1,
        bindings: k_samp,
    };
    cmd.descriptor_cache.cache.insert(
        key_samp,
        CacheEntry {
            set: vk::DescriptorSet::null(),
            pool: vk::DescriptorPool::null(),
            last_used: 2,
        },
    );
    notify_vk_image_view_destroyed(ctx.inner.device.handle(), fake_view);
    cmd.descriptor_cache
        .evict_destroyed_handles(&ctx.inner.device);
    assert_eq!(cmd.descriptor_cache.cached_count(), 1);
    assert!(cmd.descriptor_cache.cache.contains_key(&key_samp));

    notify_vk_sampler_destroyed(ctx.inner.device.handle(), fake_sampler);
    cmd.descriptor_cache
        .evict_destroyed_handles(&ctx.inner.device);
    assert_eq!(cmd.descriptor_cache.cached_count(), 0);
    // Clear synthetic null entries so `destroy()` doesn't pass null handles to `free_descriptor_sets`.
    cmd.descriptor_cache.retired_sets.clear();
    Ok(())
}
