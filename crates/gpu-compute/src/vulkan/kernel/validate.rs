//! Kernel layout validation, descriptor pool sizing, and RAII construction cleanup.

use ash::vk;

#[cfg(feature = "wgsl")]
use crate::vulkan::Binding;
use crate::vulkan::{
    BindingType, DeviceInfo, Error, Result,
    buffer::BindingTypeExt,
    context::Inner,
    kernel::{
        SUBGROUP_SIZE_32, SUBGROUP_SIZE_64, SUBGROUP_SIZE_SPEC_CONSTANT_ID, SpecializationConstant,
        U32_BYTE_LEN,
    },
    layout::BindingInfo,
};

pub(crate) struct DescriptorResources {
    pub(crate) set_layout: vk::DescriptorSetLayout,
    pub(crate) descriptor_pool: vk::DescriptorPool,
    pub(crate) descriptor_set: vk::DescriptorSet,
}

pub(crate) fn resolve_required_subgroup_size(
    ctx: &Inner,
    workgroup_size: [u32; 3],
    spec_constants: &[SpecializationConstant],
) -> Option<u32> {
    let explicit = spec_constants.iter().find_map(|sc| {
        if sc.id == SUBGROUP_SIZE_SPEC_CONSTANT_ID && sc.data.len() == U32_BYTE_LEN {
            let mut bytes = [0u8; U32_BYTE_LEN];
            bytes.copy_from_slice(&sc.data);
            Some(u32::from_ne_bytes(bytes))
        } else {
            None
        }
    });
    let candidate = explicit.or({
        let dev_sg = ctx.info.subgroup_size;
        if dev_sg == SUBGROUP_SIZE_32 || dev_sg == SUBGROUP_SIZE_64 {
            Some(dev_sg)
        } else {
            None
        }
    })?;
    if candidate != SUBGROUP_SIZE_32 && candidate != SUBGROUP_SIZE_64 {
        return None;
    }
    let total_invocations = workgroup_size[0]
        .saturating_mul(workgroup_size[1])
        .saturating_mul(workgroup_size[2]);
    if total_invocations == 0 || !total_invocations.is_multiple_of(candidate) {
        return None;
    }
    let mut sg_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg_props);
    // SAFETY: `ctx.physical_device` is a valid physical device of `ctx.instance`.
    unsafe {
        ctx.instance
            .get_physical_device_properties2(ctx.physical_device, &mut props2);
    }
    let mut sg_features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut sg_features);
    // SAFETY: `ctx.physical_device` is a valid physical device of `ctx.instance`.
    unsafe {
        ctx.instance
            .get_physical_device_features2(ctx.physical_device, &mut features2);
    }
    let stage_ok = sg_props
        .required_subgroup_size_stages
        .contains(vk::ShaderStageFlags::COMPUTE);
    let range_ok =
        candidate >= sg_props.min_subgroup_size && candidate <= sg_props.max_subgroup_size;
    if sg_features.subgroup_size_control == vk::TRUE && stage_ok && range_ok {
        Some(candidate)
    } else {
        None
    }
}

pub(crate) fn create_descriptor_resources(
    device: &ash::Device,
    bindings: &[BindingInfo],
    counts: BindingCounts,
    guard: &mut Cleanup<'_>,
) -> Result<DescriptorResources> {
    let layout_bindings: Vec<vk::DescriptorSetLayoutBinding<'_>> = bindings
        .iter()
        .zip(0u32..)
        .map(|(binding, index)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(index)
                .descriptor_type(binding.kind.descriptor_type())
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();

    let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_bindings);
    // SAFETY: The bindings slice outlives the call.
    let set_layout = unsafe { device.create_descriptor_set_layout(&set_layout_info, None)? };
    guard.set_layout = Some(set_layout);

    let (pool_sizes_arr, pool_sizes_len) = pool_sizes(counts);
    let active_pool_sizes = pool_sizes_arr
        .get(..pool_sizes_len)
        .unwrap_or(&pool_sizes_arr);
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .pool_sizes(active_pool_sizes)
        .max_sets(1);
    // SAFETY: `active_pool_sizes` is non-empty and outlives the call.
    let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None)? };
    guard.descriptor_pool = Some(descriptor_pool);

    let set_layouts_for_alloc = [set_layout];
    let set_alloc = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&set_layouts_for_alloc);
    // SAFETY: The pool was created with capacity for exactly this one set.
    let descriptor_sets = unsafe { device.allocate_descriptor_sets(&set_alloc)? };
    let descriptor_set = descriptor_sets
        .first()
        .copied()
        .ok_or(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;

    Ok(DescriptorResources {
        set_layout,
        descriptor_pool,
        descriptor_set,
    })
}

pub(crate) fn create_pipeline_layout(
    device: &ash::Device,
    set_layout: vk::DescriptorSetLayout,
    push_constant_size: u32,
    guard: &mut Cleanup<'_>,
) -> Result<vk::PipelineLayout> {
    let set_layouts = [set_layout];
    let push_ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(push_constant_size)];
    let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    if push_constant_size > 0 {
        layout_info = layout_info.push_constant_ranges(&push_ranges);
    }
    // SAFETY: Both slices outlive the call.
    let pipeline_layout = unsafe { device.create_pipeline_layout(&layout_info, None)? };
    guard.pipeline_layout = Some(pipeline_layout);
    Ok(pipeline_layout)
}

/// Checks one bound buffer against the type the shader declared for that slot.
///
/// This is what catches a `Buffer<u32>` bound to an `array<f32>`: both are storage
/// buffers of the same size, so the descriptor class and the Vulkan validation layers
/// see nothing wrong, and the shader would simply reinterpret the bytes.
#[cfg(feature = "wgsl")]
pub(crate) fn check_element_layout(
    index: usize,
    expected: &BindingInfo,
    supplied: &dyn Binding,
) -> Result<()> {
    // `None` for a kernel built from raw SPIR-V: there is no reflected type to compare
    // against, so the descriptor class is all that can be checked.
    let Some(declared) = &expected.ty else {
        return Ok(());
    };
    let Some(supplied_layout) = supplied.element_layout() else {
        return Ok(());
    };

    if !declared.element().matches(supplied_layout) {
        return Err(Error::LayoutMismatch {
            index,
            binding: expected.described(),
            expected: declared.describe_fields(),
            actual: supplied.element_type_name().to_owned(),
        });
    }

    // A fixed-size `array<T, N>` indexes all N elements unconditionally, so a shorter
    // buffer would be read out of bounds.
    if let Some(required) = declared.required_elements()
        && supplied.element_count() < required
    {
        return Err(Error::BufferTooSmall {
            index,
            binding: expected.described(),
            required,
            len: supplied.element_count(),
        });
    }

    Ok(())
}

/// Rejects anything about a kernel that this device cannot support.
///
/// Runs before any Vulkan object is created, so that a rejected kernel leaves nothing
/// behind and every later failure is a genuine driver error.
pub(crate) fn validate(
    ctx: &Inner,
    bindings: &[BindingInfo],
    push_constant_size: u32,
    workgroup_size: [u32; 3],
) -> Result<BindingCounts> {
    let limit = ctx.info.max_push_constant_size;
    if push_constant_size > limit {
        return Err(Error::PushConstantLimit {
            size: push_constant_size,
            limit,
        });
    }

    // A zero-sized axis would make `workgroups_for` meaningless. Rejecting it here is
    // what lets `Kernel::linear` and `Kernel::grid` divide without guarding.
    if workgroup_size.contains(&0) {
        return Err(Error::InvalidWorkgroupSize {
            size: workgroup_size,
        });
    }
    let invocations = workgroup_size
        .iter()
        .try_fold(1u32, |acc, &axis| acc.checked_mul(axis));
    let within_limits = workgroup_size
        .iter()
        .zip(ctx.info.max_workgroup_size)
        .all(|(&axis, max)| axis <= max)
        && invocations.is_some_and(|total| total <= ctx.info.max_workgroup_invocations);
    if !within_limits {
        return Err(Error::WorkgroupSizeLimit {
            size: workgroup_size,
            max_size: ctx.info.max_workgroup_size,
            invocations: ctx.info.max_workgroup_invocations,
        });
    }

    // Checked before the descriptor set layout is built, so the `u32` binding indices
    // used there are always in range and can never be silently truncated.
    check_binding_limits(bindings, &ctx.info)
}

/// Number of descriptors of each kind a kernel's layout needs.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BindingCounts {
    pub(crate) storage: u32,
    pub(crate) uniform: u32,
    pub(crate) storage_image: u32,
    pub(crate) sampled_image: u32,
    pub(crate) sampler: u32,
}

/// Counts the descriptors of each kind and rejects layouts the device cannot bind.
///
/// Running this before the descriptor set layout is built is what guarantees every
/// binding index fits in a `u32`, so the indices used there and when writing
/// descriptors are exact rather than saturated.
pub(crate) fn check_binding_limits(
    bindings: &[BindingInfo],
    info: &DeviceInfo,
) -> Result<BindingCounts> {
    let mut storage = 0usize;
    let mut uniform = 0usize;
    let mut storage_image = 0usize;
    let mut sampled_image = 0usize;
    let mut sampler = 0usize;
    for binding in bindings {
        // Counters are bounded by `bindings.len`, so none can overflow.
        match binding.kind {
            BindingType::Storage | BindingType::StorageReadOnly => storage += 1,
            BindingType::Uniform => uniform += 1,
            BindingType::StorageImage2D => storage_image += 1,
            BindingType::SampledImage2D | BindingType::SampledImage3D => sampled_image += 1,
            BindingType::Sampler => sampler += 1,
        }
    }

    let checked = |count: usize, kind: BindingType, limit: u32| -> Result<u32> {
        match u32::try_from(count) {
            Ok(c) if c <= limit => Ok(c),
            _ => Err(Error::TooManyBindings { kind, count, limit }),
        }
    };

    Ok(BindingCounts {
        storage: checked(
            storage,
            BindingType::Storage,
            info.max_storage_buffer_bindings,
        )?,
        uniform: checked(
            uniform,
            BindingType::Uniform,
            info.max_uniform_buffer_bindings,
        )?,
        storage_image: checked(storage_image, BindingType::StorageImage2D, 64)?,
        sampled_image: checked(sampled_image, BindingType::SampledImage2D, 128)?,
        sampler: checked(sampler, BindingType::Sampler, 64)?,
    })
}

/// Returns a stack-allocated array of up to 5 [`vk::DescriptorPoolSize`] entries and the active count.
pub(crate) fn pool_sizes(counts: BindingCounts) -> ([vk::DescriptorPoolSize; 5], usize) {
    let mut sizes = [vk::DescriptorPoolSize::default(); 5];
    let mut len = 0usize;
    let mut push = |ty: vk::DescriptorType, count: u32| {
        if count > 0
            && let Some(slot) = sizes.get_mut(len)
        {
            *slot = vk::DescriptorPoolSize::default()
                .ty(ty)
                .descriptor_count(count);
            len += 1;
        }
    };
    push(vk::DescriptorType::STORAGE_BUFFER, counts.storage);
    push(vk::DescriptorType::UNIFORM_BUFFER, counts.uniform);
    push(vk::DescriptorType::STORAGE_IMAGE, counts.storage_image);
    push(vk::DescriptorType::SAMPLED_IMAGE, counts.sampled_image);
    push(vk::DescriptorType::SAMPLER, counts.sampler);

    // A pool must declare at least one size even for a kernel with no bindings.
    if len == 0 {
        sizes[0] = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1);
        len = 1;
    }
    (sizes, len)
}

/// Destroys partially built pipeline objects if construction fails part-way through.
pub(crate) struct Cleanup<'a> {
    pub(crate) device: &'a ash::Device,
    pub(crate) armed: bool,
    pub(crate) module: Option<vk::ShaderModule>,
    pub(crate) set_layout: Option<vk::DescriptorSetLayout>,
    pub(crate) descriptor_pool: Option<vk::DescriptorPool>,
    pub(crate) pipeline_layout: Option<vk::PipelineLayout>,
}

impl<'a> Cleanup<'a> {
    pub(crate) const fn new(device: &'a ash::Device) -> Self {
        Self {
            device,
            armed: true,
            module: None,
            set_layout: None,
            descriptor_pool: None,
            pipeline_layout: None,
        }
    }

    pub(crate) const fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for Cleanup<'_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if let Some(h) = self.pipeline_layout {
            // SAFETY: Handle was created on this device and failed construction is not referenced.
            unsafe {
                self.device.destroy_pipeline_layout(h, None);
            }
        }
        if let Some(h) = self.descriptor_pool {
            // SAFETY: Handle was created on this device and failed construction is not referenced.
            unsafe {
                self.device.destroy_descriptor_pool(h, None);
            }
        }
        if let Some(h) = self.set_layout {
            // SAFETY: Handle was created on this device and failed construction is not referenced.
            unsafe {
                self.device.destroy_descriptor_set_layout(h, None);
            }
        }
        if let Some(h) = self.module {
            // SAFETY: Handle was created on this device and failed construction is not referenced.
            unsafe {
                self.device.destroy_shader_module(h, None);
            }
        }
    }
}
