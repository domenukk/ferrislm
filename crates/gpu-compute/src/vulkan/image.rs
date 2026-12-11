//! GPU-backed 2D/3D Vulkan images (`VkImage` + `VkImageView`) and hardware [`Sampler`]s.
//!
//! Provides RAII, reference-counted image and sampler resources that implement [`Binding`]
//! so compute kernels can bind `texture_2d<f32>`, `texture_storage_2d<rgba16float, write>`,
//! `texture_3d<f32>`, and `sampler` alongside typed storage and uniform buffers.

use std::sync::Arc;

use ash::vk;

use crate::vulkan::{Binding, BindingType, Context, Error, Result, context::Inner};

const TYPE_NAME_IMAGE2D: &str = "Image2D";
const TYPE_NAME_IMAGE3D: &str = "Image3D";
const TYPE_NAME_SAMPLER: &str = "Sampler";

/// Default usages for an intermediate 2D compute image (`STORAGE | SAMPLED | TRANSFER_SRC | TRANSFER_DST`).
pub const INTERMEDIATE_IMAGE_2D_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::STORAGE.as_raw()
        | vk::ImageUsageFlags::SAMPLED.as_raw()
        | vk::ImageUsageFlags::TRANSFER_SRC.as_raw()
        | vk::ImageUsageFlags::TRANSFER_DST.as_raw(),
);

fn find_device_local_memory_type(
    mem_properties: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
) -> Option<u32> {
    let required = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    for i in 0..mem_properties.memory_type_count {
        let idx = i as usize;
        if (type_bits & (1u32 << i)) != 0
            && mem_properties
                .memory_types
                .get(idx)
                .is_some_and(|mt| mt.property_flags.contains(required))
        {
            return Some(i);
        }
    }
    // Fallback to any compatible memory type (e.g. software rasterizers).
    (0..mem_properties.memory_type_count).find(|&i| (type_bits & (1u32 << i)) != 0)
}

/// A 2D GPU image (`VkImage` + `VkDeviceMemory` + `VkImageView`) freed automatically on drop.
pub struct Image2D {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: vk::Format,
    pub(crate) allocation_bytes: u64,
}

impl std::fmt::Debug for Image2D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image2D")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("format", &self.format)
            .field("allocation_bytes", &self.allocation_bytes)
            .finish_non_exhaustive()
    }
}

impl Image2D {
    /// Allocates a new 2D device-local image with the given dimensions, format, and usage flags.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Vulkan`] or [`Error::NoSuitableMemoryType`] if creation or allocation fails.
    pub fn new(
        ctx: &Context,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        Self::new_inner(&ctx.inner, width, height, format, usage)
    }

    /// Allocates an `R16G16B16A16_SFLOAT` 2D image with `STORAGE | SAMPLED | TRANSFER_SRC | TRANSFER_DST` usage.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Vulkan`] or [`Error::NoSuitableMemoryType`] if creation or allocation fails.
    pub fn new_rgba16f(ctx: &Context, width: u32, height: u32) -> Result<Self> {
        Self::new(
            ctx,
            width,
            height,
            vk::Format::R16G16B16A16_SFLOAT,
            INTERMEDIATE_IMAGE_2D_USAGE,
        )
    }

    pub(crate) fn new_inner(
        ctx: &Arc<Inner>,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> Result<Self> {
        ctx.check_not_lost()?;
        let device = &ctx.device;

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D {
                width: width.max(1),
                height: height.max(1),
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: Valid device and image create info.
        let image = unsafe { device.create_image(&image_info, None)? };
        // SAFETY: Image was just created.
        let mem_req = unsafe { device.get_image_memory_requirements(image) };
        let Some(memory_type_index) =
            find_device_local_memory_type(&ctx.memory_properties, mem_req.memory_type_bits)
        else {
            // SAFETY: Image was created above and must be cleaned up.
            unsafe { device.destroy_image(image, None) };
            return Err(Error::NoSuitableMemoryType { size: mem_req.size });
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_req.size)
            .memory_type_index(memory_type_index);

        // SAFETY: Valid allocation parameters.
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(mem) => mem,
            Err(err) => {
                // SAFETY: Image must be destroyed on allocation failure.
                unsafe { device.destroy_image(image, None) };
                return Err(Error::from(err));
            }
        };

        // SAFETY: Image and memory belong to `device` and are not yet bound.
        if let Err(err) = unsafe { device.bind_image_memory(image, memory, 0) } {
            // SAFETY: Free allocated memory on bind failure.
            unsafe { device.free_memory(memory, None) };
            // SAFETY: Destroy unbound image on bind failure.
            unsafe { device.destroy_image(image, None) };
            return Err(Error::from(err));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        // SAFETY: Image is bound to memory and view parameters are valid.
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                // SAFETY: Destroy image on view creation failure.
                unsafe { device.destroy_image(image, None) };
                // SAFETY: Free memory on view creation failure.
                unsafe { device.free_memory(memory, None) };
                return Err(Error::from(err));
            }
        };

        ctx.record_device_alloc(mem_req.size);

        Ok(Self {
            ctx: Arc::clone(ctx),
            image,
            memory,
            view,
            width,
            height,
            format,
            allocation_bytes: mem_req.size,
        })
    }

    /// Width of the image in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Height of the image in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Format of the image.
    #[must_use]
    pub const fn format(&self) -> vk::Format {
        self.format
    }

    /// Returns the raw `VkImage` handle.
    #[must_use]
    pub const fn raw_image(&self) -> vk::Image {
        self.image
    }

    /// Returns the raw `VkImageView` handle.
    #[must_use]
    pub const fn raw_view(&self) -> vk::ImageView {
        self.view
    }

    /// Returns the raw `VkDeviceMemory` handle.
    #[must_use]
    pub const fn raw_memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Wraps this image to bind as a `texture_storage_2d<..., write>` (`VK_IMAGE_LAYOUT_GENERAL`).
    #[must_use]
    pub const fn as_storage(&self) -> StorageImage2DBinding<'_> {
        StorageImage2DBinding { image: self }
    }

    /// Wraps this image to bind as a `texture_2d<f32>` in `VK_IMAGE_LAYOUT_GENERAL`.
    #[must_use]
    pub const fn as_sampled(&self) -> SampledImage2DBinding<'_> {
        SampledImage2DBinding {
            image: self,
            layout: vk::ImageLayout::GENERAL,
        }
    }

    /// Wraps this image to bind as a `texture_2d<f32>` in `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`.
    #[must_use]
    pub const fn as_sampled_optimal(&self) -> SampledImage2DBinding<'_> {
        SampledImage2DBinding {
            image: self,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }
    }
}

impl Drop for Image2D {
    fn drop(&mut self) {
        crate::vulkan::command::descriptor_cache::notify_vk_image_view_destroyed(
            self.ctx.device.handle(),
            self.view,
        );
        // SAFETY: View belongs to `self.ctx.device` and is owned by `self`.
        unsafe { self.ctx.device.destroy_image_view(self.view, None) };
        // SAFETY: Image belongs to `self.ctx.device` and is owned by `self`.
        unsafe { self.ctx.device.destroy_image(self.image, None) };
        // SAFETY: Memory belongs to `self.ctx.device` and is owned by `self`.
        unsafe { self.ctx.device.free_memory(self.memory, None) };
        self.ctx.record_device_free(self.allocation_bytes);
    }
}

impl Binding for Image2D {
    fn binding_type(&self) -> BindingType {
        BindingType::StorageImage2D
    }

    fn raw_buffer(&self) -> vk::Buffer {
        vk::Buffer::null()
    }

    fn raw_image_view(&self) -> vk::ImageView {
        self.view
    }

    fn image_layout(&self) -> vk::ImageLayout {
        vk::ImageLayout::GENERAL
    }

    fn size_bytes(&self) -> u64 {
        self.allocation_bytes
    }

    fn element_count(&self) -> usize {
        (self.width as usize).saturating_mul(self.height as usize)
    }

    fn element_type_name(&self) -> &'static str {
        TYPE_NAME_IMAGE2D
    }
}

/// View wrapper that binds an [`Image2D`] as a [`BindingType::StorageImage2D`] (`GENERAL` layout).
#[derive(Debug, Clone, Copy)]
pub struct StorageImage2DBinding<'a> {
    image: &'a Image2D,
}

impl Binding for StorageImage2DBinding<'_> {
    fn binding_type(&self) -> BindingType {
        BindingType::StorageImage2D
    }

    fn raw_buffer(&self) -> vk::Buffer {
        vk::Buffer::null()
    }

    fn raw_image_view(&self) -> vk::ImageView {
        self.image.view
    }

    fn image_layout(&self) -> vk::ImageLayout {
        vk::ImageLayout::GENERAL
    }

    fn size_bytes(&self) -> u64 {
        self.image.allocation_bytes
    }

    fn element_count(&self) -> usize {
        self.image.element_count()
    }

    fn element_type_name(&self) -> &'static str {
        TYPE_NAME_IMAGE2D
    }
}

/// View wrapper that binds an [`Image2D`] as a [`BindingType::SampledImage2D`].
#[derive(Debug, Clone, Copy)]
pub struct SampledImage2DBinding<'a> {
    image: &'a Image2D,
    layout: vk::ImageLayout,
}

impl Binding for SampledImage2DBinding<'_> {
    fn binding_type(&self) -> BindingType {
        BindingType::SampledImage2D
    }

    fn raw_buffer(&self) -> vk::Buffer {
        vk::Buffer::null()
    }

    fn raw_image_view(&self) -> vk::ImageView {
        self.image.view
    }

    fn image_layout(&self) -> vk::ImageLayout {
        self.layout
    }

    fn size_bytes(&self) -> u64 {
        self.image.allocation_bytes
    }

    fn element_count(&self) -> usize {
        self.image.element_count()
    }

    fn element_type_name(&self) -> &'static str {
        TYPE_NAME_IMAGE2D
    }
}

/// A 3D GPU image (`VkImage` + `VkDeviceMemory` + `VkImageView`), e.g. for 3D color LUTs.
pub struct Image3D {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) size: u32,
    pub(crate) format: vk::Format,
    pub(crate) layout: vk::ImageLayout,
    pub(crate) allocation_bytes: u64,
}

impl std::fmt::Debug for Image3D {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image3D")
            .field("size", &self.size)
            .field("format", &self.format)
            .field("layout", &self.layout)
            .finish_non_exhaustive()
    }
}

impl Image3D {
    /// Allocates a zero-initialized cubic `size × size × size` 3D image (`R32G32B32A32_SFLOAT`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Vulkan`] or [`Error::NoSuitableMemoryType`] if creation fails.
    pub fn new(ctx: &Context, size: u32) -> Result<Self> {
        let dim = size.max(1);
        let total_floats = (dim as usize)
            .saturating_mul(dim as usize)
            .saturating_mul(dim as usize)
            .saturating_mul(4);
        let zeros = vec![0.0f32; total_floats];
        Self::with_data(ctx, dim, &zeros)
    }

    /// Allocates a cubic `size × size × size` 3D image (`R32G32B32A32_SFLOAT`) and uploads
    /// `data` in a single staging copy (`UNDEFINED -> TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `data.len() != (size.max(1)^3 * 4) as usize`,
    /// or [`Error::Vulkan`] / [`Error::NoSuitableMemoryType`] if creation or upload fails.
    pub fn with_data(ctx: &Context, size: u32, data: &[f32]) -> Result<Self> {
        let dim = size.max(1);
        let expected = (dim as usize)
            .saturating_mul(dim as usize)
            .saturating_mul(dim as usize)
            .saturating_mul(4);
        if data.len() != expected {
            return Err(Error::OutOfBounds {
                offset: 0,
                requested: data.len(),
                len: expected,
            });
        }
        let img = Self::allocate_uninitialized(ctx, dim)?;
        img.write_data(data)?;
        Ok(img)
    }

    fn allocate_uninitialized(ctx: &Context, dim: u32) -> Result<Self> {
        ctx.inner.check_not_lost()?;
        let device = &ctx.inner.device;

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_3D)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .extent(vk::Extent3D {
                width: dim,
                height: dim,
                depth: dim,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        // SAFETY: Valid device and create info.
        let image = unsafe { device.create_image(&image_info, None)? };
        // SAFETY: Image was just created.
        let mem_req = unsafe { device.get_image_memory_requirements(image) };
        let Some(memory_type_index) =
            find_device_local_memory_type(&ctx.inner.memory_properties, mem_req.memory_type_bits)
        else {
            // SAFETY: Image must be destroyed on failure.
            unsafe { device.destroy_image(image, None) };
            return Err(Error::NoSuitableMemoryType { size: mem_req.size });
        };

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_req.size)
            .memory_type_index(memory_type_index);

        // SAFETY: Valid allocation info.
        let memory = match unsafe { device.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(err) => {
                // SAFETY: Destroy image on allocation failure.
                unsafe { device.destroy_image(image, None) };
                return Err(Error::from(err));
            }
        };

        // SAFETY: Image and memory belong to `device`.
        if let Err(err) = unsafe { device.bind_image_memory(image, memory, 0) } {
            // SAFETY: Clean up memory on bind failure.
            unsafe { device.free_memory(memory, None) };
            // SAFETY: Clean up image on bind failure.
            unsafe { device.destroy_image(image, None) };
            return Err(Error::from(err));
        }

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_3D)
            .format(vk::Format::R32G32B32A32_SFLOAT)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        // SAFETY: Image is bound to memory.
        let view = match unsafe { device.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(err) => {
                // SAFETY: Clean up image on view creation failure.
                unsafe { device.destroy_image(image, None) };
                // SAFETY: Clean up memory on view creation failure.
                unsafe { device.free_memory(memory, None) };
                return Err(Error::from(err));
            }
        };

        ctx.inner.record_device_alloc(mem_req.size);

        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            image,
            memory,
            view,
            size: dim,
            format: vk::Format::R32G32B32A32_SFLOAT,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            allocation_bytes: mem_req.size,
        })
    }

    /// Uploads `data` (`size * size * size * 4` floats) into this 3D image and transitions
    /// its layout to `VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::OutOfBounds`] if `data.len() != (size * size * size * 4) as usize`,
    /// or a Vulkan error if staging buffer allocation or submission fails.
    pub fn write_data(&self, data: &[f32]) -> Result<()> {
        self.ctx.check_not_lost()?;
        let expected = (self.size as usize)
            .saturating_mul(self.size as usize)
            .saturating_mul(self.size as usize)
            .saturating_mul(4);
        if data.len() != expected {
            return Err(Error::OutOfBounds {
                offset: 0,
                requested: data.len(),
                len: expected,
            });
        }

        let staging =
            crate::vulkan::Buffer::<f32>::allocate(&self.ctx, data.len(), BindingType::Storage)?;
        staging.write(data)?;

        let submit = self.ctx.submit.lock().map_err(|_err| Error::Poisoned)?;
        let device = &self.ctx.device;
        let cmd = submit.command_buffer;

        // SAFETY: `submit` lock is held, so `cmd` is exclusively owned.
        unsafe { device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())? };
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` was just reset and is ready to begin recording.
        unsafe { device.begin_command_buffer(cmd, &begin_info)? };

        let to_dst = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `cmd` is recording and `self.image` is valid.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_dst],
            );
        }

        let region = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: self.size,
                height: self.size,
                depth: self.size,
            });
        // SAFETY: `staging` and `self.image` are valid and in `TRANSFER_DST_OPTIMAL` layout.
        unsafe {
            device.cmd_copy_buffer_to_image(
                cmd,
                staging.raw_buffer(),
                self.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
        }

        let to_read = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .image(self.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `cmd` is recording and `self.image` is valid.
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_read],
            );
        }

        // SAFETY: `cmd` is open and recording.
        unsafe { device.end_command_buffer(cmd)? };
        // SAFETY: `submit.fence` is exclusively owned under `submit` lock.
        unsafe { device.reset_fences(&[submit.fence])? };
        let cmds = [cmd];
        let submit_info = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: `submit.queue`, `cmd`, and `submit.fence` are valid.
        unsafe { device.queue_submit(submit.queue, &[submit_info], submit.fence)? };
        let timeout_ns = self
            .ctx
            .timeout
            .as_secs()
            .saturating_mul(1_000_000_000)
            .saturating_add(u64::from(self.ctx.timeout.subsec_nanos()));
        // SAFETY: `submit.fence` was submitted above.
        unsafe { device.wait_for_fences(&[submit.fence], true, timeout_ns)? };
        drop(submit);
        Ok(())
    }

    /// Returns the raw `VkImage` handle.
    #[must_use]
    pub const fn raw_image(&self) -> vk::Image {
        self.image
    }

    /// Returns the raw `VkImageView` handle.
    #[must_use]
    pub const fn raw_view(&self) -> vk::ImageView {
        self.view
    }

    /// Cubic dimension (`size × size × size`).
    #[must_use]
    pub const fn size(&self) -> u32 {
        self.size
    }
}

impl Drop for Image3D {
    fn drop(&mut self) {
        crate::vulkan::command::descriptor_cache::notify_vk_image_view_destroyed(
            self.ctx.device.handle(),
            self.view,
        );
        // SAFETY: View belongs to `self.ctx.device` and is owned by `self`.
        unsafe { self.ctx.device.destroy_image_view(self.view, None) };
        // SAFETY: Image belongs to `self.ctx.device` and is owned by `self`.
        unsafe { self.ctx.device.destroy_image(self.image, None) };
        // SAFETY: Memory belongs to `self.ctx.device` and is owned by `self`.
        unsafe { self.ctx.device.free_memory(self.memory, None) };
        self.ctx.record_device_free(self.allocation_bytes);
    }
}

impl Binding for Image3D {
    fn binding_type(&self) -> BindingType {
        BindingType::SampledImage3D
    }

    fn raw_buffer(&self) -> vk::Buffer {
        vk::Buffer::null()
    }

    fn raw_image_view(&self) -> vk::ImageView {
        self.view
    }

    fn image_layout(&self) -> vk::ImageLayout {
        self.layout
    }

    fn size_bytes(&self) -> u64 {
        self.allocation_bytes
    }

    fn element_count(&self) -> usize {
        let s = self.size as usize;
        s.saturating_mul(s).saturating_mul(s)
    }

    fn element_type_name(&self) -> &'static str {
        TYPE_NAME_IMAGE3D
    }
}

/// A hardware texture [`Sampler`] (`VkSampler`) freed automatically on drop.
pub struct Sampler {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) sampler: vk::Sampler,
}

impl std::fmt::Debug for Sampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sampler")
            .field("sampler", &self.sampler)
            .finish_non_exhaustive()
    }
}

impl Sampler {
    /// Creates a linear-filtering, clamp-to-edge [`Sampler`] suitable for 2D/3D LUT and image sampling.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Vulkan`] if sampler creation fails.
    pub fn new_linear_clamp(ctx: &Context) -> Result<Self> {
        ctx.inner.check_not_lost()?;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .anisotropy_enable(false)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR);

        // SAFETY: Valid device and sampler create info.
        let sampler = unsafe { ctx.inner.device.create_sampler(&sampler_info, None)? };
        Ok(Self {
            ctx: Arc::clone(&ctx.inner),
            sampler,
        })
    }

    /// Returns the raw `VkSampler` handle.
    #[must_use]
    pub const fn raw_sampler(&self) -> vk::Sampler {
        self.sampler
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        crate::vulkan::command::descriptor_cache::notify_vk_sampler_destroyed(
            self.ctx.device.handle(),
            self.sampler,
        );
        // SAFETY: Sampler belongs to `self.ctx.device` and is owned by `self`.
        unsafe {
            self.ctx.device.destroy_sampler(self.sampler, None);
        }
    }
}

impl Binding for Sampler {
    fn binding_type(&self) -> BindingType {
        BindingType::Sampler
    }

    fn raw_buffer(&self) -> vk::Buffer {
        vk::Buffer::null()
    }

    fn raw_sampler(&self) -> vk::Sampler {
        self.sampler
    }

    fn size_bytes(&self) -> u64 {
        0
    }

    fn element_count(&self) -> usize {
        1
    }

    fn element_type_name(&self) -> &'static str {
        TYPE_NAME_SAMPLER
    }
}
