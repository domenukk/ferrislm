//! Compute pipelines and their execution.

mod builder;
mod validate;

use std::sync::Arc;

use ash::vk;
pub use builder::{KernelBuilder, SpecializationConstant};
#[cfg(feature = "wgsl")]
use validate::check_element_layout;
use validate::{
    Cleanup, create_descriptor_resources, create_pipeline_layout, resolve_required_subgroup_size,
    validate,
};

use crate::kernel::{ComputeKernel, KernelId};

/// Everything [`Kernel::create`] needs, assembled by [`KernelBuilder::build`].
#[derive(Debug)]
pub(crate) struct Built {
    pub(crate) id: KernelId,
    pub(crate) words: Vec<u32>,
    pub(crate) bindings: Vec<BindingInfo>,
    pub(crate) push_constant_size: u32,
    #[cfg(feature = "wgsl")]
    pub(crate) push_constants: Option<ReflectedType>,
    pub(crate) workgroup_size: [u32; 3],
    pub(crate) entry_point: String,
    pub(crate) spec_constants: Vec<SpecializationConstant>,
}

#[cfg(feature = "wgsl")]
use crate::vulkan::layout::ReflectedType;
use crate::vulkan::{
    Binding, BindingType, Context, Dispatch, Error, Result,
    buffer::BindingTypeExt,
    context::{Inner, Submit},
    dispatch::workgroups_for,
    layout::{BindingInfo, ShaderType},
};

/// A compiled compute pipeline, ready to dispatch.
///
/// Kernels are immutable and cheap to reuse: build one, then dispatch it repeatedly
/// against different buffers. Like [`crate::vulkan::Buffer`], a kernel keeps its
/// [`Context`] alive and releases its GPU objects when dropped.
pub struct Kernel {
    pub(crate) id: KernelId,
    ctx: Arc<Inner>,
    pipeline: vk::Pipeline,
    pipeline_layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    /// Allocated once and rewritten per dispatch; see `Kernel::create`.
    descriptor_set: vk::DescriptorSet,
    bindings: Vec<BindingInfo>,
    push_constant_size: u32,
    #[cfg(feature = "wgsl")]
    push_constants: Option<ReflectedType>,
    workgroup_size: [u32; 3],
    entry_point: String,
    words: Arc<[u32]>,
    spec_constants: Vec<SpecializationConstant>,
    required_subgroup_size: Option<u32>,
}

/// Specialization constant ID (`"SGSZ"`) allowing shaders to request an explicit
/// `VK_EXT_subgroup_size_control` subgroup width (`32` or `64`).
pub(crate) const SUBGROUP_SIZE_SPEC_CONSTANT_ID: u32 = 0x5347_535A;
pub(crate) const SUBGROUP_SIZE_32: u32 = 32;
pub(crate) const SUBGROUP_SIZE_64: u32 = 64;
pub(crate) const U32_BYTE_LEN: usize = 4;

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Kernel")
            .field("id", &self.id.as_str())
            .field("entry_point", &self.entry_point)
            .field("bindings", &self.bindings)
            .field("push_constant_size", &self.push_constant_size)
            .field("workgroup_size", &self.workgroup_size)
            .field("required_subgroup_size", &self.required_subgroup_size)
            .finish_non_exhaustive()
    }
}

impl Kernel {
    pub(crate) fn create(ctx: &Arc<Inner>, built: &Built) -> Result<Self> {
        let Built {
            id,
            words,
            bindings,
            push_constant_size,
            #[cfg(feature = "wgsl")]
            push_constants,
            workgroup_size,
            entry_point,
            spec_constants,
        } = built;
        let (push_constant_size, workgroup_size) = (*push_constant_size, *workgroup_size);

        // Everything the device could reject is checked before a single Vulkan object
        // is created, so the failure paths below are only ever genuine driver errors.
        let counts = validate(ctx, bindings, push_constant_size, workgroup_size)?;

        let normalized_words = crate::spirv_sanitize::normalize_spirv_words_cow(words)
            .map_err(|err| Error::ShaderCompilation(err.to_string()))?;
        let device = &ctx.device;
        let module_info = vk::ShaderModuleCreateInfo::default().code(normalized_words.as_ref());
        // SAFETY: `normalized_words` is validated SPIR-V with VUID-StandaloneSpirv-None-10684
        // layout conformance; the driver validates it and reports failures as an error code.
        let module = unsafe { device.create_shader_module(&module_info, None)? };
        let mut guard = Cleanup::new(device);
        guard.module = Some(module);

        let descriptors = create_descriptor_resources(device, bindings, counts, &mut guard)?;
        let pipeline_layout = create_pipeline_layout(
            device,
            descriptors.set_layout,
            push_constant_size,
            &mut guard,
        )?;
        let requested_sg = resolve_required_subgroup_size(ctx, workgroup_size, spec_constants);
        let (pipeline, required_subgroup_size) = Self::create_compute_pipeline(
            ctx,
            module,
            pipeline_layout,
            entry_point,
            spec_constants,
            requested_sg,
        )?;

        // The shader module is only needed during pipeline creation.
        guard.disarm();
        // SAFETY: The pipeline holds its own reference to the compiled code.
        unsafe { device.destroy_shader_module(module, None) };

        let kernel = Self {
            id: *id,
            ctx: Arc::clone(ctx),
            pipeline,
            pipeline_layout,
            set_layout: descriptors.set_layout,
            descriptor_pool: descriptors.descriptor_pool,
            descriptor_set: descriptors.descriptor_set,
            bindings: bindings.clone(),
            push_constant_size,
            #[cfg(feature = "wgsl")]
            push_constants: push_constants.clone(),
            workgroup_size,
            entry_point: entry_point.clone(),
            words: Arc::from(normalized_words.as_ref()),
            spec_constants: spec_constants.clone(),
            required_subgroup_size,
        };
        tracing::trace!(
            kernel_id = kernel.id.as_str(),
            required_subgroup_size = ?kernel.required_subgroup_size(),
            "compiled Vulkan compute pipeline"
        );
        Ok(kernel)
    }

    fn create_compute_pipeline(
        ctx: &Arc<Inner>,
        module: vk::ShaderModule,
        pipeline_layout: vk::PipelineLayout,
        entry_point: &str,
        spec_constants: &[SpecializationConstant],
        required_subgroup_size: Option<u32>,
    ) -> Result<(vk::Pipeline, Option<u32>)> {
        let entry_c = std::ffi::CString::new(entry_point).map_err(|err| {
            Error::Reflection(format!(
                "entry point name contains an interior NUL byte: {err}"
            ))
        })?;

        let mut map_entries = Vec::with_capacity(spec_constants.len());
        let mut spec_data = Vec::new();
        for sc in spec_constants {
            let offset = match u32::try_from(spec_data.len()) {
                Ok(off) => off,
                Err(err) => {
                    tracing::trace!(error = %err, "spec_data length exceeds u32; clamping to u32::MAX");
                    u32::MAX
                }
            };
            map_entries.push(vk::SpecializationMapEntry {
                constant_id: sc.id,
                offset,
                size: sc.data.len(),
            });
            spec_data.extend_from_slice(&sc.data);
        }
        let spec_info = vk::SpecializationInfo::default()
            .map_entries(&map_entries)
            .data(&spec_data);

        if let Some(req_sg_size) = required_subgroup_size {
            let mut sg_info = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(req_sg_size);
            let mut stage_with_sg = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(&entry_c)
                .push_next(&mut sg_info);
            if !map_entries.is_empty() {
                stage_with_sg = stage_with_sg.specialization_info(&spec_info);
            }
            let pipeline_info_with_sg = vk::ComputePipelineCreateInfo::default()
                .stage(stage_with_sg)
                .layout(pipeline_layout);
            let create_with_sg_res = {
                let cache_guard = ctx
                    .pipeline_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // SAFETY: The shader module, layout, entry point name, and `sg_info` outlive the
                // call; holding `ctx.pipeline_cache` serializes driver cache access across threads.
                unsafe {
                    ctx.device.create_compute_pipelines(
                        *cache_guard,
                        &[pipeline_info_with_sg],
                        None,
                    )
                }
            };
            match create_with_sg_res {
                Ok(pipelines) => {
                    if let Some(pipeline) = pipelines.first().copied() {
                        ctx.compile_counter
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return Ok((pipeline, Some(req_sg_size)));
                    }
                }
                Err((partial, err)) => {
                    for p in partial {
                        if p != vk::Pipeline::null() {
                            // SAFETY: Destroy any partial pipeline returned on error.
                            unsafe { ctx.device.destroy_pipeline(p, None) };
                        }
                    }
                    tracing::debug!(
                        error = %err,
                        required_subgroup_size = req_sg_size,
                        "driver rejected VkPipelineShaderStageRequiredSubgroupSizeCreateInfo; falling back to default subgroup stage"
                    );
                }
            }
        }

        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_c);
        if !map_entries.is_empty() {
            stage = stage.specialization_info(&spec_info);
        }

        let pipeline_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);

        let pipelines = {
            let cache_guard = ctx
                .pipeline_cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: The shader module, layout and entry point name all outlive the call;
            // holding `ctx.pipeline_cache` serializes driver cache access across threads.
            unsafe {
                ctx.device
                    .create_compute_pipelines(*cache_guard, &[pipeline_info], None)
            }
        }
        .map_err(|(_, err)| Error::Vulkan(err))?;

        ctx.compile_counter
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let pipeline = pipelines
            .first()
            .copied()
            .ok_or(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED))?;
        Ok((pipeline, None))
    }

    /// Returns the `VK_EXT_subgroup_size_control` subgroup width (`32` or `64`) bound to this
    /// compute pipeline when active.
    #[must_use]
    pub const fn required_subgroup_size(&self) -> Option<u32> {
        self.required_subgroup_size
    }

    /// Returns the stable identifier of this kernel.
    #[must_use]
    pub const fn id(&self) -> KernelId {
        self.id
    }

    /// Returns the compiled SPIR-V words for this kernel.
    #[must_use]
    pub fn spirv_words(&self) -> &[u32] {
        &self.words
    }

    /// Returns the specialization constants configured on this kernel.
    #[must_use]
    pub fn spec_constants(&self) -> &[SpecializationConstant] {
        &self.spec_constants
    }

    /// Creates a specialized variant of this kernel with different specialization constants.
    ///
    /// This reuses the same compiled SPIR-V module and layout, avoiding the cost of
    /// recompiling the shader source.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Vulkan`] if pipeline creation fails.
    pub fn specialize(&self, constants: &[SpecializationConstant]) -> Result<Self> {
        let built = Built {
            id: self.id,
            words: self.words.to_vec(),
            bindings: self.bindings.clone(),
            push_constant_size: self.push_constant_size,
            #[cfg(feature = "wgsl")]
            push_constants: self.push_constants.clone(),
            workgroup_size: self.workgroup_size,
            entry_point: self.entry_point.clone(),
            spec_constants: constants.to_vec(),
        };
        Self::create(&self.ctx, &built)
    }

    /// The descriptor layout the kernel expects, in binding order.
    #[must_use]
    pub fn bindings(&self) -> Vec<BindingType> {
        self.bindings.iter().map(|binding| binding.kind).collect()
    }

    /// Return the [`BindingType`] at `index` without allocating a [`Vec`].
    #[must_use]
    pub fn binding_kind_at(&self, index: usize) -> Option<BindingType> {
        self.bindings.get(index).map(|binding| binding.kind)
    }

    /// The shader's name for each binding, in binding order.
    ///
    /// Entries are `None` for a kernel built from raw SPIR-V, whose module carries no
    /// names. Such kernels cannot use [`Kernel::dispatch_named`].
    #[must_use]
    pub fn binding_names(&self) -> Vec<Option<&str>> {
        self.bindings
            .iter()
            .map(|binding| binding.name.as_deref())
            .collect()
    }

    /// The kernel's name as a string slice.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.id.as_str()
    }

    /// Returns `true` if the binding at `index` has write access (`var<storage, read_write>`).
    #[must_use]
    pub(crate) fn is_binding_write(&self, index: usize) -> bool {
        self.bindings
            .get(index)
            .is_none_or(|binding| binding.is_write)
    }

    /// The size of the shader's push constant block, in bytes. Zero if it has none.
    #[must_use]
    pub const fn push_constant_size(&self) -> u32 {
        self.push_constant_size
    }

    /// The shader's `@workgroup_size`.
    #[must_use]
    pub const fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }

    /// The name of the compiled entry point.
    #[must_use]
    pub fn entry_point(&self) -> &str {
        &self.entry_point
    }

    /// Number of workgroups needed to cover `items` invocations on the x axis.
    ///
    /// Rounds up, so the shader must ignore invocations past `items`:
    /// `if (id.x >= count) { return; }`.
    #[must_use]
    pub const fn linear(&self, items: u32) -> Dispatch {
        Dispatch::x(workgroups_for(items, self.workgroup_size[0]))
    }

    /// Number of workgroups needed to cover a `width` by `height` grid.
    ///
    /// Rounds up on both axes, so the shader must bounds-check its invocation id.
    #[must_use]
    pub const fn grid(&self, width: u32, height: u32) -> Dispatch {
        Dispatch::xy(
            workgroups_for(width, self.workgroup_size[0]),
            workgroups_for(height, self.workgroup_size[1]),
        )
    }

    /// Runs the kernel and blocks until the GPU has finished.
    ///
    /// `bindings` are matched to the shader's `@binding(0)`, `@binding(1)`, … by
    /// position. Each one is checked against the shader's declaration: the descriptor
    /// class, the element layout, and the element count for fixed-size arrays.
    ///
    /// What position *cannot* catch is two bindings of the same type being swapped —
    /// they check out identically. Use [`Kernel::dispatch_named`] when the shader has
    /// several bindings of the same type.
    ///
    /// After this returns, results are visible to [`crate::vulkan::Buffer::read`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::BindingCount`], [`Error::BindingTypeMismatch`],
    /// [`Error::LayoutMismatch`] or [`Error::BufferTooSmall`] if the bindings do not
    /// match the shader, [`Error::PushConstantSize`] if the shader expects push
    /// constants, [`Error::WorkgroupCountLimit`] if the dispatch is too large,
    /// [`Error::Timeout`] if the GPU does not finish in time, and [`Error::Vulkan`] if
    /// submission fails.
    pub fn dispatch(&self, dispatch: Dispatch, bindings: &[&dyn Binding]) -> Result<()> {
        self.dispatch_bytes(dispatch, bindings, &[])
    }

    /// Runs the kernel with a push constant block and blocks until the GPU finishes.
    ///
    /// `P` is checked against the shader's block field by field, not just by total
    /// size. This matters because WGSL's alignment rules differ from C's:
    /// `struct { a: f32, b: vec3<f32> }` puts `b` at offset 16, while the
    /// corresponding `#[repr(C)]` Rust struct puts it at offset 4. Both are 16 bytes,
    /// so a size-only check would pass and the shader would read the wrong values.
    ///
    /// # Errors
    ///
    /// As [`Kernel::dispatch`], plus [`Error::PushConstantSize`] or
    /// [`Error::LayoutMismatch`] when `P` does not match the shader's block.
    pub fn dispatch_with<P: ShaderType>(
        &self,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &P,
    ) -> Result<()> {
        #[cfg(feature = "wgsl")]
        self.check_push_constants::<P>()?;
        self.dispatch_bytes(dispatch, bindings, bytemuck::bytes_of(push_constants))
    }

    /// Runs the kernel with each binding matched to the shader by name.
    ///
    /// Prefer this to [`Kernel::dispatch`] whenever the shader declares more than one
    /// binding of the same type: positional matching cannot tell
    /// `@binding(0) a: array<f32>` from `@binding(1) b: array<f32>`, so passing them
    /// the wrong way round is silent. By name it is an error.
    ///
    /// Order is irrelevant; every binding the shader declares must be supplied exactly
    /// once.
    ///
    /// # Errors
    ///
    /// As [`Kernel::dispatch`], plus [`Error::UnknownBinding`],
    /// [`Error::MissingBinding`] and [`Error::DuplicateBinding`] for a name that the
    /// shader does not declare, is never supplied, or is supplied twice; and
    /// [`Error::UnnamedBinding`] if the module carries no names at all.
    pub fn dispatch_named(
        &self,
        dispatch: Dispatch,
        bindings: &[(&str, &dyn Binding)],
    ) -> Result<()> {
        let ordered = self.order_by_name(bindings)?;
        self.dispatch_bytes(dispatch, &ordered, &[])
    }

    /// [`Kernel::dispatch_named`] with a push constant block.
    ///
    /// # Errors
    ///
    /// As [`Kernel::dispatch_named`] and [`Kernel::dispatch_with`].
    pub fn dispatch_named_with<P: ShaderType>(
        &self,
        dispatch: Dispatch,
        bindings: &[(&str, &dyn Binding)],
        push_constants: &P,
    ) -> Result<()> {
        let ordered = self.order_by_name(bindings)?;
        #[cfg(feature = "wgsl")]
        self.check_push_constants::<P>()?;
        self.dispatch_bytes(dispatch, &ordered, bytemuck::bytes_of(push_constants))
    }

    /// Checks a host push constant type against the shader's block.
    ///
    /// The total size is compared separately, in [`Kernel::dispatch_bytes`]; this is
    /// the field-by-field comparison, which is the only thing that catches a block of
    /// the right size whose fields sit at the wrong offsets.
    ///
    /// Only compiled with the `wgsl` feature: without a reflector there is no
    /// shader-side block to compare against, and the size check is all there is.
    #[cfg(feature = "wgsl")]
    fn check_push_constants<P: ShaderType>(&self) -> Result<()> {
        if let Some(expected) = &self.push_constants
            && !expected.matches(&P::LAYOUT)
        {
            return Err(Error::PushConstantLayout {
                expected: expected.describe_fields(),
                actual: P::LAYOUT.describe_fields(),
            });
        }
        Ok(())
    }

    /// Sorts named bindings into the shader's binding order.
    fn order_by_name<'a>(
        &self,
        supplied: &[(&str, &'a dyn Binding)],
    ) -> Result<Vec<&'a dyn Binding>> {
        let declared: Vec<&str> = self
            .bindings
            .iter()
            .zip(0usize..)
            .map(|(binding, index)| {
                binding
                    .name
                    .as_deref()
                    .ok_or(Error::UnnamedBinding { index })
            })
            .collect::<Result<_>>()?;

        let mut slots: Vec<Option<&'a dyn Binding>> = vec![None; declared.len()];
        for (name, resource) in supplied {
            let index = declared
                .iter()
                .position(|declared| declared == name)
                .ok_or_else(|| Error::UnknownBinding {
                    name: (*name).to_owned(),
                    available: declared.iter().map(|s| (*s).to_owned()).collect(),
                })?;
            let slot = slots.get_mut(index).ok_or_else(|| Error::UnknownBinding {
                name: (*name).to_owned(),
                available: declared.iter().map(|s| (*s).to_owned()).collect(),
            })?;
            if slot.is_some() {
                return Err(Error::DuplicateBinding {
                    name: (*name).to_owned(),
                });
            }
            *slot = Some(*resource);
        }

        slots
            .into_iter()
            .zip(declared)
            .zip(0usize..)
            .map(|((slot, name), index)| {
                slot.ok_or_else(|| Error::MissingBinding {
                    index,
                    name: name.to_owned(),
                })
            })
            .collect()
    }

    fn dispatch_bytes(
        &self,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
    ) -> Result<()> {
        self.ctx.check_not_lost()?;

        if bindings.len() != self.bindings.len() {
            return Err(Error::BindingCount {
                expected: self.bindings.len(),
                actual: bindings.len(),
            });
        }
        for ((expected, supplied), index) in self.bindings.iter().zip(bindings).zip(0usize..) {
            let actual = supplied.binding_type().canonical_descriptor_kind();
            if expected.kind.canonical_descriptor_kind() != actual {
                return Err(Error::BindingTypeMismatch {
                    index,
                    expected: expected.kind,
                    actual,
                });
            }

            let req_align = match actual {
                BindingType::Storage | BindingType::StorageReadOnly => {
                    self.ctx.info.min_storage_buffer_offset_alignment
                }
                BindingType::Uniform => self.ctx.info.min_uniform_buffer_offset_alignment,
                BindingType::StorageImage2D
                | BindingType::SampledImage2D
                | BindingType::SampledImage3D
                | BindingType::Sampler => 0,
            };
            if req_align > 0 && supplied.offset_bytes() % req_align != 0 {
                return Err(Error::MisalignedBufferOffset {
                    offset: supplied.offset_bytes(),
                    alignment: req_align,
                    kind: actual,
                });
            }

            #[cfg(feature = "wgsl")]
            check_element_layout(index, expected, *supplied)?;
        }

        // Saturating cannot mask a mismatch here: `self.push_constant_size` was already
        // checked against `maxPushConstantsSize`, so a saturated `u32::MAX` can never
        // compare equal to it and is always reported below.
        let push_len = match u32::try_from(push_constants.len()) {
            Ok(l) => l,
            Err(err) => {
                tracing::trace!(error = %err, "push_constants length exceeds u32; clamping to u32::MAX");
                u32::MAX
            }
        };
        if push_len != self.push_constant_size {
            return Err(Error::PushConstantSize {
                kernel: self.id.as_str().to_owned(),
                expected: self.push_constant_size,
                actual: push_len,
            });
        }

        let limits = self.ctx.info.max_workgroup_count;
        for (axis, requested, limit) in [
            ('x', dispatch.x, limits[0]),
            ('y', dispatch.y, limits[1]),
            ('z', dispatch.z, limits[2]),
        ] {
            if requested > limit {
                return Err(Error::WorkgroupCountLimit {
                    axis,
                    requested,
                    limit,
                });
            }
        }

        // An empty grid is a no-op rather than an error, which keeps callers from
        // special-casing empty inputs.
        if dispatch.is_empty() {
            return Ok(());
        }

        let submit = self.ctx.submit.lock().map_err(|_err| Error::Poisoned)?;
        // SAFETY: The submission mutex gives us exclusive access to the queue, command
        // pool and this kernel's descriptor pool, satisfying Vulkan's external
        // synchronisation rules.
        unsafe { self.record_and_submit(&submit, dispatch, bindings, push_constants) }
    }

    /// # Safety
    ///
    /// The caller must hold the submission lock for the lifetime of the call.
    unsafe fn record_and_submit(
        &self,
        submit: &Submit,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
    ) -> Result<()> {
        let descriptor_set = self.descriptor_set;
        // SAFETY: The caller holds the submission lock, so the previous dispatch has
        // already waited on its fence and the set is not in use by the device.
        unsafe {
            self.record_and_submit_inner(submit, descriptor_set, dispatch, bindings, push_constants)
        }
    }

    /// Records compute pipeline dispatch and barriers into `cmd`.
    ///
    /// # Safety
    ///
    /// `cmd` must be a valid command buffer in recording or ready-to-reset state, and
    /// `descriptor_set` must match this pipeline layout.
    unsafe fn record_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        descriptor_set: vk::DescriptorSet,
        dispatch: Dispatch,
        push_constants: &[u8],
    ) -> Result<()> {
        let device = &self.ctx.device;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);

        // SAFETY: The command buffer was allocated from a RESET_COMMAND_BUFFER pool.
        unsafe {
            device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
        }
        // SAFETY: cmd is valid and reset.
        unsafe {
            device.begin_command_buffer(cmd, &begin)?;
        }
        // SAFETY: Pipeline belongs to this device.
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
        }
        // SAFETY: Descriptor set belongs to this device and matches layout.
        unsafe {
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[descriptor_set],
                &[],
            );
        }
        if !push_constants.is_empty() {
            // SAFETY: Push constants fit within layout limits.
            unsafe {
                device.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
        }
        // SAFETY: Dispatch dimensions are within device limits.
        unsafe {
            device.cmd_dispatch(cmd, dispatch.x, dispatch.y, dispatch.z);
        }

        // Host writes before a queue submission are made visible automatically, but
        // shader writes are not: without this barrier, mapping the buffer after the
        // fence signals may observe stale data.
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        // SAFETY: Pipeline barrier ensures host visibility of shader writes.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }

        // SAFETY: Recording is complete.
        unsafe {
            device.end_command_buffer(cmd)?;
        }
        Ok(())
    }

    /// # Safety
    ///
    /// The caller must hold the submission lock, and no submission may still be reading
    /// `descriptor_set`.
    unsafe fn record_and_submit_inner(
        &self,
        submit: &Submit,
        descriptor_set: vk::DescriptorSet,
        dispatch: Dispatch,
        bindings: &[&dyn Binding],
        push_constants: &[u8],
    ) -> Result<()> {
        const MAX_INLINE_BINDINGS: usize = 16;
        let device = &self.ctx.device;
        let cmd = submit.command_buffer;
        if bindings.len() <= MAX_INLINE_BINDINGS {
            let mut buffer_infos = [vk::DescriptorBufferInfo::default(); MAX_INLINE_BINDINGS];
            let mut image_infos = [vk::DescriptorImageInfo::default(); MAX_INLINE_BINDINGS];
            for (idx, b) in bindings.iter().enumerate() {
                if let Some(buf_slot) = buffer_infos.get_mut(idx) {
                    let range = if b.size_bytes() == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        b.size_bytes()
                    };
                    *buf_slot = vk::DescriptorBufferInfo::default()
                        .buffer(b.raw_buffer())
                        .offset(b.offset_bytes())
                        .range(range);
                }
                if let Some(img_slot) = image_infos.get_mut(idx) {
                    *img_slot = vk::DescriptorImageInfo::default()
                        .image_view(b.raw_image_view())
                        .sampler(b.raw_sampler())
                        .image_layout(b.image_layout());
                }
            }

            let mut writes = [vk::WriteDescriptorSet::default(); MAX_INLINE_BINDINGS];
            for (idx, (_supplied, binding)) in bindings.iter().zip(&self.bindings).enumerate() {
                let Ok(dst_binding) = u32::try_from(idx) else {
                    continue;
                };
                if let Some(write_slot) = writes.get_mut(idx) {
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_set)
                        .dst_binding(dst_binding)
                        .dst_array_element(0)
                        .descriptor_type(binding.kind.descriptor_type());
                    *write_slot = if binding.kind.is_buffer() {
                        let Some(buf_slice) = buffer_infos.get(idx..=idx) else {
                            continue;
                        };
                        write.buffer_info(buf_slice)
                    } else {
                        let Some(img_slice) = image_infos.get(idx..=idx) else {
                            continue;
                        };
                        write.image_info(img_slice)
                    };
                }
            }
            let active_writes = writes.get(..bindings.len()).unwrap_or(&writes);
            // SAFETY: Every descriptor references a live buffer and we hold the lock.
            unsafe { device.update_descriptor_sets(active_writes, &[]) };
        } else {
            let buffer_infos: Vec<vk::DescriptorBufferInfo> = bindings
                .iter()
                .map(|b| {
                    let range = if b.size_bytes() == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        b.size_bytes()
                    };
                    vk::DescriptorBufferInfo::default()
                        .buffer(b.raw_buffer())
                        .offset(b.offset_bytes())
                        .range(range)
                })
                .collect();

            let image_infos: Vec<vk::DescriptorImageInfo> = bindings
                .iter()
                .map(|b| {
                    vk::DescriptorImageInfo::default()
                        .image_view(b.raw_image_view())
                        .sampler(b.raw_sampler())
                        .image_layout(b.image_layout())
                })
                .collect();

            let writes: Vec<vk::WriteDescriptorSet<'_>> = bindings
                .iter()
                .zip(&self.bindings)
                .enumerate()
                .filter_map(|(idx, (_supplied, binding))| {
                    let Ok(dst_binding) = u32::try_from(idx) else {
                        return None;
                    };
                    let write = vk::WriteDescriptorSet::default()
                        .dst_set(descriptor_set)
                        .dst_binding(dst_binding)
                        .dst_array_element(0)
                        .descriptor_type(binding.kind.descriptor_type());
                    Some(if binding.kind.is_buffer() {
                        write.buffer_info(buffer_infos.get(idx..=idx)?)
                    } else {
                        write.image_info(image_infos.get(idx..=idx)?)
                    })
                })
                .collect();

            // SAFETY: Every descriptor references a live buffer and we hold the lock.
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }

        // SAFETY: cmd is allocated for this submission and descriptor_set matches layout.
        unsafe {
            self.record_dispatch(cmd, descriptor_set, dispatch, push_constants)?;
        }

        let command_buffers = [cmd];
        let submit_info = vk::SubmitInfo::default().command_buffers(&command_buffers);

        // SAFETY: The fence belongs to this device.
        unsafe {
            device.reset_fences(&[submit.fence])?;
        }
        // SAFETY: The command buffer is fully recorded and submit lock is held.
        unsafe {
            device.queue_submit(submit.queue, &[submit_info], submit.fence)?;
        }

        // `wait_for_fences` takes nanoseconds in a `u64`, which tops out at ~584 years.
        // Clamping a longer `Duration` to that is exactly the semantics the caller
        // asked for: wait effectively forever.
        let timeout_ns = match u64::try_from(self.ctx.timeout.as_nanos()) {
            Ok(ns) => ns,
            Err(err) => {
                tracing::trace!(error = %err, "timeout exceeds u64; clamping to u64::MAX");
                u64::MAX
            }
        };
        // SAFETY: The fence belongs to this device and was just submitted.
        match unsafe { device.wait_for_fences(&[submit.fence], true, timeout_ns) } {
            Ok(()) => Ok(()),
            Err(vk::Result::TIMEOUT) => {
                self.ctx.mark_lost();
                Err(Error::Timeout(self.ctx.timeout))
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.ctx.mark_lost();
                Err(Error::DeviceLost)
            }
            Err(e) => {
                self.ctx.mark_lost();
                Err(Error::Vulkan(e))
            }
        }
    }

    /// Escape hatch: the raw `VkPipeline` handle.
    #[must_use]
    pub const fn raw_pipeline(&self) -> vk::Pipeline {
        self.pipeline
    }

    /// Escape hatch: the raw `VkPipelineLayout` handle.
    #[must_use]
    pub const fn raw_pipeline_layout(&self) -> vk::PipelineLayout {
        self.pipeline_layout
    }

    /// Escape hatch: the raw `VkDescriptorSetLayout` handle.
    #[must_use]
    pub const fn raw_descriptor_set_layout(&self) -> vk::DescriptorSetLayout {
        self.set_layout
    }

    /// The number of resource bindings declared by this kernel.
    #[must_use]
    pub const fn binding_count(&self) -> usize {
        self.bindings.len()
    }

    /// Assigns a human-readable debug name to this compute pipeline via `VK_EXT_debug_utils`.
    ///
    /// If `VK_EXT_debug_utils` is not active, this call succeeds as a safe no-op.
    ///
    /// # Errors
    /// Returns [`Error::InvalidObjectName`] if `name` contains interior NUL bytes,
    /// or [`Error::Vulkan`] if setting the debug name fails.
    pub fn set_name(&self, name: &str) -> Result<()> {
        self.ctx.set_object_name(self.pipeline, name)
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        let device = &self.ctx.device;
        // SAFETY: Pipeline was created on this device and all dispatches have completed.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
        }
        // SAFETY: Pipeline layout was created on this device.
        unsafe {
            device.destroy_pipeline_layout(self.pipeline_layout, None);
        }
        // SAFETY: Descriptor pool was created on this device.
        unsafe {
            device.destroy_descriptor_pool(self.descriptor_pool, None);
        }
        crate::vulkan::command::descriptor_cache::notify_vk_descriptor_set_layout_destroyed(
            device.handle(),
            self.set_layout,
        );
        // SAFETY: Descriptor set layout was created on this device.
        unsafe {
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

impl Context {
    /// Compiles a WGSL compute shader into a ready-to-dispatch [`Kernel`].
    ///
    /// The descriptor layout, push constant size and workgroup size are read from the
    /// shader, so they never have to be repeated in Rust.
    ///
    /// # Errors
    ///
    /// See [`KernelBuilder::build`].
    #[cfg(feature = "wgsl")]
    pub fn kernel(&self, wgsl: &str) -> Result<Kernel> {
        self.kernel_builder().wgsl(wgsl).build()
    }

    /// Starts configuring a kernel, for raw SPIR-V or to override reflection.
    #[must_use]
    pub const fn kernel_builder(&self) -> KernelBuilder<'_> {
        KernelBuilder::new(self)
    }
}

impl ComputeKernel for Kernel {
    fn as_any(&self) -> &dyn core::any::Any {
        self
    }

    fn id(&self) -> KernelId {
        self.id
    }

    fn workgroup_size(&self) -> [u32; 3] {
        self.workgroup_size
    }

    fn bindings(&self) -> &[BindingInfo] {
        &self.bindings
    }

    fn binding_count(&self) -> usize {
        self.bindings.len()
    }

    fn push_constant_size(&self) -> u32 {
        self.push_constant_size
    }
}
