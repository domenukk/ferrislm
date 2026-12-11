//! Qualcomm Adreno `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` (`VK_FORMAT_R32G32B32A32_UINT`)
//! 128-bit vector fetch through the L1 texture pipe (`TP/L1`) (`L110.N.1`).

use std::{ffi::CString, sync::Arc};

use ash::vk;

use crate::vulkan::{Context, Error, Result, context::Inner};

/// PCI / Vulkan vendor ID for Qualcomm Adreno GPUs (`0x5143`).
pub const VENDOR_ID_QUALCOMM_ADRENO: u32 = 0x5143;

/// Number of `u32` words fetched per `VK_FORMAT_R32G32B32A32_UINT` 128-bit texel (`4`).
pub const U32_WORDS_PER_RGBA32_TEXEL: usize = 4;

/// SPIR-V opcode constants for `texture_1d<u32>` -> `SampledBuffer` (`uniform_texel_buffer`) lowering.
const SPV_OP_NOP: u32 = 0x0001_0000;
const SPV_OP_CAPABILITY: u32 = 17;
const SPV_CAPABILITY_SAMPLED_BUFFER: u32 = 10;
const SPV_OP_TYPE_IMAGE: u32 = 25;
const SPV_DIM_1D: u32 = 0;
const SPV_DIM_BUFFER: u32 = 5;
const SPV_OP_IMAGE_FETCH: u32 = 95;
const SPV_OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
const SPV_OP_IMAGE_QUERY_SIZE: u32 = 104;
const SPV_IMAGE_OPERAND_LOD: u32 = 0x2;

/// Returns `true` when `vendor_id` identifies a Qualcomm Adreno GPU (`0x5143`).
#[must_use]
pub const fn is_qualcomm_adreno_vendor(vendor_id: u32) -> bool {
    vendor_id == VENDOR_ID_QUALCOMM_ADRENO
}

fn find_host_visible_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    let required = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    for i in 0..props.memory_type_count {
        let idx = i as usize;
        if (type_bits & (1u32 << i)) != 0
            && props
                .memory_types
                .get(idx)
                .is_some_and(|mt| mt.property_flags.contains(required))
        {
            return Some(i);
        }
    }
    None
}

/// Patch a SPIR-V binary compiled from WGSL `texture_1d<u32>` (`textureLoad(tex, idx, 0)`)
/// into a Vulkan `SampledBuffer` (`OpTypeImage %uint Buffer`, `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER`).
#[must_use]
pub fn patch_spirv_texture_1d_to_uniform_texel_buffer(spv_words: &[u32]) -> Vec<u32> {
    let Some(header) = spv_words.get(..5) else {
        return spv_words.to_vec();
    };
    let mut out = Vec::with_capacity(spv_words.len() + 2);
    out.extend_from_slice(header);

    let mut pc = 5usize;
    let mut inserted_sampled_buffer_cap = false;

    while let Some(&word0) = spv_words.get(pc) {
        let word_count = ((word0 >> 16) as usize).max(1);
        let opcode = word0 & 0xFFFF;
        let Some(inst) = spv_words.get(pc..pc + word_count) else {
            if let Some(tail) = spv_words.get(pc..) {
                out.extend_from_slice(tail);
            }
            break;
        };

        if opcode == SPV_OP_CAPABILITY && !inserted_sampled_buffer_cap {
            out.extend_from_slice(inst);
            out.push((2u32 << 16) | SPV_OP_CAPABILITY);
            out.push(SPV_CAPABILITY_SAMPLED_BUFFER);
            inserted_sampled_buffer_cap = true;
        } else if opcode == SPV_OP_TYPE_IMAGE
            && let &[w0, w1, w2, SPV_DIM_1D, ref rest @ ..] = inst
            && rest.len() == 5
        {
            out.extend_from_slice(&[w0, w1, w2, SPV_DIM_BUFFER]);
            out.extend_from_slice(rest);
        } else if opcode == SPV_OP_IMAGE_QUERY_SIZE_LOD
            && let &[_, w1, w2, w3, _] = inst
        {
            out.extend_from_slice(&[
                (4u32 << 16) | SPV_OP_IMAGE_QUERY_SIZE,
                w1,
                w2,
                w3,
                SPV_OP_NOP,
            ]);
        } else if opcode == SPV_OP_IMAGE_FETCH
            && let &[_, w1, w2, w3, w4, SPV_IMAGE_OPERAND_LOD, _] = inst
        {
            out.extend_from_slice(&[
                (5u32 << 16) | SPV_OP_IMAGE_FETCH,
                w1,
                w2,
                w3,
                w4,
                SPV_OP_NOP,
                SPV_OP_NOP,
            ]);
        } else {
            out.extend_from_slice(inst);
        }

        pc += word_count;
    }

    out
}

/// Self-freeing Vulkan `VkBuffer` + `VkBufferView` (`VK_FORMAT_R32G32B32A32_UINT`) for 128-bit
/// `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` weight fetches (`L110.N.1`).
pub struct AdrenoUniformTexelBufferView {
    ctx: Arc<Inner>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    buffer_view: vk::BufferView,
    num_texels: usize,
    size_bytes: u64,
}

impl std::fmt::Debug for AdrenoUniformTexelBufferView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AdrenoUniformTexelBufferView")
            .field("format", &vk::Format::R32G32B32A32_UINT)
            .field("num_texels", &self.num_texels)
            .field("size_bytes", &self.size_bytes)
            .finish_non_exhaustive()
    }
}

impl AdrenoUniformTexelBufferView {
    /// Allocate a Vulkan buffer with `UNIFORM_TEXEL_BUFFER` usage and create a `VkBufferView`
    /// with `VK_FORMAT_R32G32B32A32_UINT` (`128`-bit `uvec4` texels) over `words`.
    ///
    /// # Errors
    ///
    /// Returns an error if `words` is empty, not a multiple of 4 `u32` words (`16` bytes),
    /// or if Vulkan buffer / buffer-view creation fails.
    pub fn new_r32g32b32a32_uint(ctx: &Context, words: &[u32]) -> Result<Self> {
        if words.is_empty() || !words.len().is_multiple_of(U32_WORDS_PER_RGBA32_TEXEL) {
            return Err(Error::AllocationTooLarge {
                elements: words.len(),
                element_size: size_of::<u32>(),
            });
        }

        let inner = Arc::clone(&ctx.inner);
        // Verify mandatory Vulkan 1.0 UNIFORM_TEXEL_BUFFER format feature on R32G32B32A32_UINT
        // SAFETY: inner.instance and inner.physical_device are valid handles owned by Context.
        let format_props = unsafe {
            inner.instance.get_physical_device_format_properties(
                inner.physical_device,
                vk::Format::R32G32B32A32_UINT,
            )
        };
        if !format_props
            .buffer_features
            .contains(vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER)
        {
            return Err(Error::Vulkan(vk::Result::ERROR_FORMAT_NOT_SUPPORTED));
        }

        let byte_len = size_of_val(words);
        let size_bytes = byte_len as u64;
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size_bytes)
            .usage(
                vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY: inner.device is valid and buffer_info is initialized.
        let buffer =
            unsafe { inner.device.create_buffer(&buffer_info, None) }.map_err(Error::Vulkan)?;
        // SAFETY: buffer was just created on inner.device.
        let mem_reqs = unsafe { inner.device.get_buffer_memory_requirements(buffer) };

        let Some(mem_type_idx) =
            find_host_visible_memory_type(&inner.memory_properties, mem_reqs.memory_type_bits)
        else {
            // SAFETY: buffer is unbound and destroyed on error.
            unsafe { inner.device.destroy_buffer(buffer, None) };
            return Err(Error::NoSuitableMemoryType { size: size_bytes });
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type_idx);

        // SAFETY: alloc_info uses valid memory_type_index from physical device properties.
        let memory = match unsafe { inner.device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(e) => {
                // SAFETY: buffer is destroyed before returning error.
                unsafe { inner.device.destroy_buffer(buffer, None) };
                return Err(Error::Vulkan(e));
            }
        };

        // SAFETY: buffer and memory are valid and unbound.
        if let Err(e) = unsafe { inner.device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: destroy unbound buffer on bind failure.
            unsafe { inner.device.destroy_buffer(buffer, None) };
            // SAFETY: free allocated memory on bind failure.
            unsafe { inner.device.free_memory(memory, None) };
            return Err(Error::Vulkan(e));
        }

        // Upload weight words into host-visible memory
        // SAFETY: memory is host-visible and coherent, size_bytes <= mem_reqs.size.
        let mapped = unsafe {
            inner
                .device
                .map_memory(memory, 0, size_bytes, vk::MemoryMapFlags::empty())
        }
        .map_err(Error::Vulkan)?;
        // SAFETY: words and mapped do not overlap and both cover byte_len bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                mapped.cast::<u8>(),
                byte_len,
            );
        }
        // SAFETY: memory was mapped immediately above.
        unsafe { inner.device.unmap_memory(memory) };

        let view_info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(vk::Format::R32G32B32A32_UINT)
            .offset(0)
            .range(size_bytes);

        // SAFETY: buffer was created with UNIFORM_TEXEL_BUFFER usage and bound to memory.
        let buffer_view = match unsafe { inner.device.create_buffer_view(&view_info, None) } {
            Ok(view) => view,
            Err(e) => {
                // SAFETY: destroy buffer if view creation fails.
                unsafe { inner.device.destroy_buffer(buffer, None) };
                // SAFETY: free memory if view creation fails.
                unsafe { inner.device.free_memory(memory, None) };
                return Err(Error::Vulkan(e));
            }
        };

        Ok(Self {
            ctx: inner,
            buffer,
            memory,
            buffer_view,
            num_texels: words.len().div_euclid(U32_WORDS_PER_RGBA32_TEXEL),
            size_bytes,
        })
    }

    /// Underlying `VkBufferView` handle (`VK_FORMAT_R32G32B32A32_UINT`).
    #[must_use]
    pub const fn raw_buffer_view(&self) -> vk::BufferView {
        self.buffer_view
    }

    /// Underlying `VkBuffer` handle.
    #[must_use]
    pub const fn raw_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Number of 128-bit `R32G32B32A32_UINT` texels in the view.
    #[must_use]
    pub const fn num_texels(&self) -> usize {
        self.num_texels
    }
}

impl Drop for AdrenoUniformTexelBufferView {
    fn drop(&mut self) {
        // SAFETY: buffer_view is owned exclusively by self.
        unsafe { self.ctx.device.destroy_buffer_view(self.buffer_view, None) };
        crate::vulkan::command::descriptor_cache::notify_vk_buffer_destroyed(
            self.ctx.device.handle(),
            self.buffer,
        );
        // SAFETY: buffer is owned exclusively by self and destroyed after buffer_view.
        unsafe { self.ctx.device.destroy_buffer(self.buffer, None) };
        // SAFETY: memory is owned exclusively by self and freed after buffer destruction.
        unsafe { self.ctx.device.free_memory(self.memory, None) };
    }
}

#[cfg(feature = "wgsl")]
fn compile_patched_texel_spirv(wgsl_source: &str, entry_point: &str) -> Result<Vec<u32>> {
    let module = naga::front::wgsl::parse_str(wgsl_source).map_err(|err| {
        tracing::warn!(error = %err, "Failed to parse WGSL for texel buffer shader");
        Error::Vulkan(vk::Result::ERROR_INVALID_SHADER_NV)
    })?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        crate::reflect::PRODUCTION_CAPABILITIES,
    )
    .validate(&module)
    .map_err(|err| {
        tracing::warn!(error = %err, "Failed to validate WGSL for texel buffer shader");
        Error::Vulkan(vk::Result::ERROR_INVALID_SHADER_NV)
    })?;

    let mut spv_options = naga::back::spv::Options::default();
    spv_options.bounds_check_policies.image_load = naga::proc::BoundsCheckPolicy::Unchecked;
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry_point.to_owned(),
    };
    let mut raw_spv =
        naga::back::spv::write_vec(&module, &info, &spv_options, Some(&pipeline_options)).map_err(
            |err| {
                tracing::warn!(error = %err, "Failed to emit SPIR-V for texel buffer shader");
                Error::Vulkan(vk::Result::ERROR_INVALID_SHADER_NV)
            },
        )?;
    let changes = crate::spirv_sanitize::strip_workgroup_array_strides(&mut raw_spv).map_err(
        |err| {
            tracing::warn!(error = %err, "Failed to normalize SPIR-V layout for texel buffer shader");
            Error::Vulkan(vk::Result::ERROR_INVALID_SHADER_NV)
        },
    )?;
    if changes > 0 {
        tracing::trace!(
            changes,
            "stripped SPIR-V workgroup layout decorations for texel buffer shader"
        );
    }

    Ok(patch_spirv_texture_1d_to_uniform_texel_buffer(&raw_spv))
}

/// Shader, dispatch grid, and push-constant specification for a `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER`
/// (`VK_FORMAT_R32G32B32A32_UINT`) compute execution (`L110.N.1`).
#[derive(Debug, Clone, Copy)]
pub struct UniformTexelBufferDispatchSpec<'a> {
    /// WGSL compute shader source (declaring `texture_1d<u32>` at `@binding(1)`).
    pub wgsl_source: &'a str,
    /// Compute shader entry point name.
    pub entry_point: &'a str,
    /// Number of workgroups along the X dimension (`output_len`).
    pub workgroups_x: u32,
    /// Two 32-bit push constant words (`[dim_0, dim_1]`).
    pub push_words: [u32; 2],
}

/// Strongly-typed pre-allocated GPU bindings for `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` dispatch (`L110.N.1`).
#[derive(Debug, Clone, Copy)]
pub struct UniformTexelBufferGpuBindings<'a> {
    /// Storage buffer bound at `@binding(0)`.
    pub binding_0: &'a crate::vulkan::Buffer<f32>,
    /// 128-bit `R32G32B32A32_UINT` uniform texel buffer view bound at `@binding(1)`.
    pub texel_binding_1: &'a AdrenoUniformTexelBufferView,
    /// Storage buffer bound at `@binding(2)`.
    pub binding_2: &'a crate::vulkan::Buffer<f32>,
    /// Storage buffer bound at `@binding(3)`.
    pub binding_3: &'a crate::vulkan::Buffer<f32>,
    /// Output storage buffer bound at `@binding(4)`.
    pub output_binding_4: &'a crate::vulkan::Buffer<f32>,
}

/// Strongly-typed host input slices and texel view for `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` dispatch (`L110.N.1`).
#[derive(Debug, Clone, Copy)]
pub struct UniformTexelBufferHostInputs<'a> {
    /// Host `f32` slice uploaded to `@binding(0)`.
    pub binding_0: &'a [f32],
    /// 128-bit `R32G32B32A32_UINT` uniform texel buffer view bound at `@binding(1)`.
    pub texel_binding_1: &'a AdrenoUniformTexelBufferView,
    /// Host `f32` slice uploaded to `@binding(2)`.
    pub binding_2: &'a [f32],
    /// Host `f32` slice uploaded to `@binding(3)`.
    pub binding_3: &'a [f32],
}

#[cfg(feature = "wgsl")]
struct TransientTexelResources<'a> {
    device: &'a ash::Device,
    shader_module: Option<vk::ShaderModule>,
    dsl: Option<vk::DescriptorSetLayout>,
    pipeline_layout: Option<vk::PipelineLayout>,
    pipeline: Option<vk::Pipeline>,
    desc_pool: Option<vk::DescriptorPool>,
    cmd_pool: Option<vk::CommandPool>,
}

#[cfg(feature = "wgsl")]
impl Drop for TransientTexelResources<'_> {
    fn drop(&mut self) {
        if let Some(pool) = self.cmd_pool.take() {
            // SAFETY: Owned transient command pool destroyed after submission completion or early exit.
            unsafe { self.device.destroy_command_pool(pool, None) };
        }
        if let Some(pool) = self.desc_pool.take() {
            // SAFETY: Owned transient descriptor pool destroyed after completion or early exit.
            unsafe { self.device.destroy_descriptor_pool(pool, None) };
        }
        if let Some(pipe) = self.pipeline.take() {
            // SAFETY: Owned compute pipeline destroyed after completion or early exit.
            unsafe { self.device.destroy_pipeline(pipe, None) };
        }
        if let Some(layout) = self.pipeline_layout.take() {
            // SAFETY: Owned pipeline layout destroyed after completion or early exit.
            unsafe { self.device.destroy_pipeline_layout(layout, None) };
        }
        if let Some(dsl) = self.dsl.take() {
            // SAFETY: Owned descriptor set layout destroyed after completion or early exit.
            unsafe { self.device.destroy_descriptor_set_layout(dsl, None) };
        }
        if let Some(module) = self.shader_module.take() {
            // SAFETY: Owned shader module destroyed after completion or early exit.
            unsafe { self.device.destroy_shader_module(module, None) };
        }
    }
}

#[cfg(feature = "wgsl")]
fn update_texel_descriptor_set(
    device: &ash::Device,
    desc_set: vk::DescriptorSet,
    bindings_gpu: &UniformTexelBufferGpuBindings<'_>,
) {
    let buf_x = bindings_gpu.binding_0;
    let buf_scales = bindings_gpu.binding_2;
    let buf_biases = bindings_gpu.binding_3;
    let buf_out = bindings_gpu.output_binding_4;
    let info_x = [vk::DescriptorBufferInfo::default()
        .buffer(buf_x.handle)
        .offset(buf_x.offset)
        .range(buf_x.size_bytes)];
    let info_view = [bindings_gpu.texel_binding_1.raw_buffer_view()];
    let info_scales = [vk::DescriptorBufferInfo::default()
        .buffer(buf_scales.handle)
        .offset(buf_scales.offset)
        .range(buf_scales.size_bytes)];
    let info_biases = [vk::DescriptorBufferInfo::default()
        .buffer(buf_biases.handle)
        .offset(buf_biases.offset)
        .range(buf_biases.size_bytes)];
    let info_out = [vk::DescriptorBufferInfo::default()
        .buffer(buf_out.handle)
        .offset(buf_out.offset)
        .range(buf_out.size_bytes)];
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_x),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .texel_buffer_view(&info_view),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_scales),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_biases),
        vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&info_out),
    ];
    // SAFETY: Caller guarantees all bound buffers and `texel_binding_1` outlive dispatch.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

/// Executes a compute shader on Vulkan using `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` (`L110.N.1`)
/// over pre-allocated GPU [`UniformTexelBufferGpuBindings`] with zero transient buffer allocations.
///
/// # Errors
///
/// Returns an error if WGSL compilation, SPIR-V module creation, descriptor binding, or dispatch fails.
#[cfg(feature = "wgsl")]
pub fn execute_uniform_texel_buffer_r32g32b32a32_uint_buffers(
    ctx: &Context,
    spec: &UniformTexelBufferDispatchSpec<'_>,
    bindings_gpu: &UniformTexelBufferGpuBindings<'_>,
) -> Result<()> {
    let patched_spv = compile_patched_texel_spirv(spec.wgsl_source, spec.entry_point)?;
    let out_features = spec.workgroups_x;
    let entry_point = spec.entry_point;

    let inner = &ctx.inner;
    let mut guards = TransientTexelResources {
        device: &inner.device,
        shader_module: None,
        dsl: None,
        pipeline_layout: None,
        pipeline: None,
        desc_pool: None,
        cmd_pool: None,
    };
    let shader_info = vk::ShaderModuleCreateInfo::default().code(&patched_spv);
    // SAFETY: patched_spv is a valid 32-bit aligned SPIR-V word slice.
    let shader_module =
        unsafe { inner.device.create_shader_module(&shader_info, None) }.map_err(Error::Vulkan)?;
    guards.shader_module = Some(shader_module);

    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    // SAFETY: bindings array is valid.
    let dsl = unsafe { inner.device.create_descriptor_set_layout(&dsl_info, None) }
        .map_err(Error::Vulkan)?;
    guards.dsl = Some(dsl);

    let pc_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(8)];
    let set_layouts = [dsl];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&pc_range);
    // SAFETY: dsl and pc_range are valid.
    let pipeline_layout = unsafe { inner.device.create_pipeline_layout(&layout_info, None) }
        .map_err(Error::Vulkan)?;
    guards.pipeline_layout = Some(pipeline_layout);

    let entry_cname = CString::new(entry_point).map_err(|_nul_err| Error::InvalidAppName)?;
    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(&entry_cname);
    let cp_info = [vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(pipeline_layout)];
    // SAFETY: shader_module and pipeline_layout are valid.
    let pipelines = unsafe {
        inner
            .device
            .create_compute_pipelines(vk::PipelineCache::null(), &cp_info, None)
    }
    .map_err(|(_, e)| Error::Vulkan(e))?;
    let pipeline = *pipelines
        .first()
        .ok_or(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
    guards.pipeline = Some(pipeline);

    let pool_sizes = [
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(4),
        vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
            .descriptor_count(1),
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(&pool_sizes);
    // SAFETY: pool_info is valid.
    let desc_pool =
        unsafe { inner.device.create_descriptor_pool(&pool_info, None) }.map_err(Error::Vulkan)?;
    guards.desc_pool = Some(desc_pool);

    let alloc_ds_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(desc_pool)
        .set_layouts(&set_layouts);
    // SAFETY: desc_pool and set_layouts are valid.
    let desc_sets =
        unsafe { inner.device.allocate_descriptor_sets(&alloc_ds_info) }.map_err(Error::Vulkan)?;
    let desc_set = *desc_sets
        .first()
        .ok_or(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;

    update_texel_descriptor_set(&inner.device, desc_set, bindings_gpu);

    // Record and submit one-shot compute command buffer
    let submit_guard = inner
        .submit
        .lock()
        .map_err(|_poison_err| Error::Vulkan(vk::Result::ERROR_DEVICE_LOST))?;
    let cmd_pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(inner.queue_family)
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: queue_family is valid.
    let cmd_pool =
        unsafe { inner.device.create_command_pool(&cmd_pool_info, None) }.map_err(Error::Vulkan)?;
    guards.cmd_pool = Some(cmd_pool);
    let cmd_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: cmd_pool is valid.
    let cmd_bufs =
        unsafe { inner.device.allocate_command_buffers(&cmd_alloc) }.map_err(Error::Vulkan)?;
    let cmd_buf = *cmd_bufs
        .first()
        .ok_or(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;

    let push_bytes: &[u8] = bytemuck::cast_slice(&spec.push_words);

    let begin_info =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: cmd_buf is freshly allocated and begin_info is valid.
    unsafe { inner.device.begin_command_buffer(cmd_buf, &begin_info) }.map_err(Error::Vulkan)?;
    // SAFETY: cmd_buf is in recording state and pipeline is valid.
    unsafe {
        inner
            .device
            .cmd_bind_pipeline(cmd_buf, vk::PipelineBindPoint::COMPUTE, pipeline);
    }
    // SAFETY: cmd_buf is recording and desc_set matches pipeline_layout.
    unsafe {
        inner.device.cmd_bind_descriptor_sets(
            cmd_buf,
            vk::PipelineBindPoint::COMPUTE,
            pipeline_layout,
            0,
            &[desc_set],
            &[],
        );
    }
    // SAFETY: push_bytes matches push constant range (8 bytes).
    unsafe {
        inner.device.cmd_push_constants(
            cmd_buf,
            pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            push_bytes,
        );
    }
    // SAFETY: compute pipeline and descriptor sets are bound.
    unsafe { inner.device.cmd_dispatch(cmd_buf, out_features, 1, 1) };
    // SAFETY: command buffer recording completed without error.
    unsafe { inner.device.end_command_buffer(cmd_buf) }.map_err(Error::Vulkan)?;

    let cmd_slice = [cmd_buf];
    let submit_info = [vk::SubmitInfo::default().command_buffers(&cmd_slice)];
    // SAFETY: submit_guard holds exclusive access to submit_guard.queue.
    unsafe {
        inner
            .device
            .queue_submit(submit_guard.queue, &submit_info, vk::Fence::null())
    }
    .map_err(Error::Vulkan)?;
    // SAFETY: wait for synchronous dispatch completion before freeing transient resources.
    unsafe { inner.device.queue_wait_idle(submit_guard.queue) }.map_err(Error::Vulkan)?;
    drop(guards);
    drop(submit_guard);

    Ok(())
}

/// Execute a compute shader on Vulkan using `VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER` (`L110.N.1`)
/// over host input slices [`UniformTexelBufferHostInputs`], returning the output `f32` vector.
///
/// # Errors
///
/// Returns an error if buffer upload, WGSL compilation, descriptor binding, dispatch, or readback fails.
#[cfg(feature = "wgsl")]
pub fn execute_uniform_texel_buffer_r32g32b32a32_uint(
    ctx: &Context,
    spec: &UniformTexelBufferDispatchSpec<'_>,
    inputs: &UniformTexelBufferHostInputs<'_>,
) -> Result<Vec<f32>> {
    let buf_in0 = ctx.storage_from(inputs.binding_0)?;
    let buf_in2 = ctx.storage_from(inputs.binding_2)?;
    let buf_in3 = ctx.storage_from(inputs.binding_3)?;
    let buf_out = ctx.storage::<f32>(spec.workgroups_x as usize)?;

    let gpu_bindings = UniformTexelBufferGpuBindings {
        binding_0: &buf_in0,
        texel_binding_1: inputs.texel_binding_1,
        binding_2: &buf_in2,
        binding_3: &buf_in3,
        output_binding_4: &buf_out,
    };
    execute_uniform_texel_buffer_r32g32b32a32_uint_buffers(ctx, spec, &gpu_bindings)?;
    buf_out.read()
}
