//! Image barrier and transfer operations for Vulkan command lists.

use ash::vk;

use super::CommandList;
use crate::vulkan::{Binding, Error, Result};

/// Parameters for transitioning a 2D image between layouts and access masks.
#[derive(Debug, Clone, Copy)]
pub struct ImageBarrier {
    /// The target image to transition.
    pub image: vk::Image,
    /// Old image layout before barrier execution.
    pub old_layout: vk::ImageLayout,
    /// New image layout after barrier execution.
    pub new_layout: vk::ImageLayout,
    /// Source memory access mask.
    pub src_access: vk::AccessFlags,
    /// Destination memory access mask.
    pub dst_access: vk::AccessFlags,
    /// Source pipeline execution stage.
    pub src_stage: vk::PipelineStageFlags,
    /// Destination pipeline execution stage.
    pub dst_stage: vk::PipelineStageFlags,
}

impl ImageBarrier {
    /// Transitions `image` from `UNDEFINED` to `GENERAL` ready for compute shader writes.
    #[must_use]
    pub const fn to_general(image: &crate::vulkan::Image2D) -> Self {
        Self {
            image: image.raw_image(),
            old_layout: vk::ImageLayout::UNDEFINED,
            new_layout: vk::ImageLayout::GENERAL,
            src_access: vk::AccessFlags::empty(),
            dst_access: vk::AccessFlags::SHADER_WRITE,
            src_stage: vk::PipelineStageFlags::TOP_OF_PIPE,
            dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
        }
    }

    /// Transitions `image` from `GENERAL` (after compute shader write) to `SHADER_READ_ONLY_OPTIMAL`
    /// for subsequent compute shader sampling/loads.
    #[must_use]
    pub const fn general_to_shader_read(image: &crate::vulkan::Image2D) -> Self {
        Self {
            image: image.raw_image(),
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            src_access: vk::AccessFlags::SHADER_WRITE,
            dst_access: vk::AccessFlags::SHADER_READ,
            src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
            dst_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
        }
    }

    /// Transitions `image` from `GENERAL` (after compute shader write) to `TRANSFER_SRC_OPTIMAL`
    /// for copying into a host readback buffer.
    #[must_use]
    pub const fn general_to_transfer_src(image: &crate::vulkan::Image2D) -> Self {
        Self {
            image: image.raw_image(),
            old_layout: vk::ImageLayout::GENERAL,
            new_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            src_access: vk::AccessFlags::SHADER_WRITE,
            dst_access: vk::AccessFlags::TRANSFER_READ,
            src_stage: vk::PipelineStageFlags::COMPUTE_SHADER,
            dst_stage: vk::PipelineStageFlags::TRANSFER,
        }
    }
}

impl CommandList {
    /// Records a `vkCmdPipelineBarrier` transitioning a 2D image between layouts/access masks.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording.
    pub fn image_barrier(&mut self, barrier_desc: &ImageBarrier) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(
                "cannot insert image barrier: command list is not in recording state".to_owned(),
            ));
        }

        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(barrier_desc.old_layout)
            .new_layout(barrier_desc.new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(barrier_desc.image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(barrier_desc.src_access)
            .dst_access_mask(barrier_desc.dst_access);

        // SAFETY: Command buffer is actively recording and image handle is valid.
        unsafe {
            self.ctx.device.cmd_pipeline_barrier(
                self.command_buffer,
                barrier_desc.src_stage,
                barrier_desc.dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        }
        // NOTE: Do NOT clear `self.dirty_since_barrier`: a `VkImageMemoryBarrier` only makes
        // image accesses visible and does NOT flush pending compute `VkBuffer` writes.
        Ok(())
    }

    /// Records a copy from a buffer binding to a 2D image.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording.
    pub fn copy_buffer_to_image2d(
        &mut self,
        src: &dyn Binding,
        dst: &crate::vulkan::Image2D,
        dst_layout: vk::ImageLayout,
    ) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(
                "cannot copy buffer to image: command list is not in recording state".to_owned(),
            ));
        }

        let region = vk::BufferImageCopy::default()
            .buffer_offset(src.offset_bytes())
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: dst.width(),
                height: dst.height(),
                depth: 1,
            });

        self.flush_compute_for_transfer();
        // SAFETY: Command buffer is recording and src/dst handles are valid.
        unsafe {
            self.ctx.device.cmd_copy_buffer_to_image(
                self.command_buffer,
                src.raw_buffer(),
                dst.raw_image(),
                dst_layout,
                &[region],
            );
        }
        self.dirty_since_barrier = true;
        self.dirty_transfer_since_barrier = true;
        Ok(())
    }

    /// Records a copy from a 2D image to a buffer binding.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CommandListState`] if the list is not currently recording.
    pub fn copy_image2d_to_buffer(
        &mut self,
        src: &crate::vulkan::Image2D,
        src_layout: vk::ImageLayout,
        dst: &dyn Binding,
    ) -> Result<()> {
        self.ctx.check_not_lost()?;
        if !self.is_recording() {
            return Err(Error::CommandListState(
                "cannot copy image to buffer: command list is not in recording state".to_owned(),
            ));
        }

        let region = vk::BufferImageCopy::default()
            .buffer_offset(dst.offset_bytes())
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: src.width(),
                height: src.height(),
                depth: 1,
            });

        self.flush_compute_for_transfer();
        // SAFETY: Command buffer is recording and src/dst handles are valid.
        unsafe {
            self.ctx.device.cmd_copy_image_to_buffer(
                self.command_buffer,
                src.raw_image(),
                src_layout,
                dst.raw_buffer(),
                &[region],
            );
        }
        self.dirty_since_barrier = true;
        self.dirty_transfer_since_barrier = true;
        Ok(())
    }
}
