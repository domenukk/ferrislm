//! Apple Metal interop export helpers (`VK_EXT_metal_objects`) on [`super::Context`].

use ash::vk;

use super::{Context, inner::Inner};
use crate::metal::MetalObjectsExport;

impl Context {
    /// Exports native Apple Metal objects (`MTLDevice`, `MTLCommandQueue`, `MTLSharedEvent`)
    /// via `VK_EXT_metal_objects` if enabled on this logical Vulkan device.
    #[must_use]
    pub fn export_metal_objects(&self) -> Option<MetalObjectsExport> {
        if self.is_lost() || !self.supports_metal_objects() {
            return None;
        }
        let ext = ash::ext::metal_objects::Device::new(&self.inner.instance, &self.inner.device);
        let mut device_info = vk::ExportMetalDeviceInfoEXT::default();
        let mut queue_info =
            vk::ExportMetalCommandQueueInfoEXT::default().queue(self.inner.compute_queue);

        let sem_handle = {
            let Ok(mut guard) = self.inner.metal_timeline_semaphore.lock() else {
                return None;
            };
            if let Some(handle) = *guard {
                handle
            } else {
                let mut type_info = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                let mut export_create_info = vk::ExportMetalObjectCreateInfoEXT::default()
                    .export_object_type(vk::ExportMetalObjectTypeFlagsEXT::METAL_SHARED_EVENT);
                let create_info = vk::SemaphoreCreateInfo::default()
                    .push_next(&mut type_info)
                    .push_next(&mut export_create_info);
                // SAFETY: Device handle is valid and `VK_EXT_metal_objects` is enabled.
                let Ok(created_sem) =
                    (unsafe { self.inner.device.create_semaphore(&create_info, None) })
                else {
                    return None;
                };
                *guard = Some(created_sem);
                created_sem
            }
        };

        let mut shared_event_info =
            vk::ExportMetalSharedEventInfoEXT::default().semaphore(sem_handle);

        let mut export_info = vk::ExportMetalObjectsInfoEXT::default()
            .push_next(&mut device_info)
            .push_next(&mut queue_info)
            .push_next(&mut shared_event_info);

        // SAFETY: `VK_EXT_metal_objects` is verified enabled on the logical device and structs are initialized.
        unsafe {
            (ext.fp().export_metal_objects_ext)(self.inner.device.handle(), &raw mut export_info);
        }

        if device_info.mtl_device.is_null() || queue_info.mtl_command_queue.is_null() {
            return None;
        }

        Some(MetalObjectsExport::new(
            device_info.mtl_device,
            queue_info.mtl_command_queue,
            shared_event_info.mtl_shared_event,
        ))
    }

    /// Exports the native `MTLBuffer` handle backing a `VkDeviceMemory` allocation via `VK_EXT_metal_objects`.
    #[must_use]
    pub fn export_metal_buffer(
        &self,
        memory: vk::DeviceMemory,
    ) -> Option<crate::metal::MtlBufferHandle> {
        self.inner.export_metal_buffer(memory)
    }

    /// Exports the native `MTLBuffer` handle backing a [`crate::vulkan::Buffer`] via `VK_EXT_metal_objects`.
    #[must_use]
    pub fn export_metal_buffer_ref<T: crate::layout::ShaderType + Send + Sync + 'static>(
        &self,
        buffer: &crate::vulkan::Buffer<T>,
    ) -> Option<crate::metal::MtlBufferHandle> {
        self.export_metal_buffer(buffer.raw_memory())
    }
}

impl Inner {
    pub(crate) fn export_metal_buffer(
        &self,
        memory: vk::DeviceMemory,
    ) -> Option<crate::metal::MtlBufferHandle> {
        if self.is_lost() || !self.supports_metal_objects() {
            return None;
        }
        let ext = ash::ext::metal_objects::Device::new(&self.instance, &self.device);
        let mut buffer_info = vk::ExportMetalBufferInfoEXT::default().memory(memory);
        let mut export_info = vk::ExportMetalObjectsInfoEXT::default().push_next(&mut buffer_info);
        // SAFETY: `VK_EXT_metal_objects` is verified enabled on the logical device and buffer_info is initialized.
        unsafe {
            (ext.fp().export_metal_objects_ext)(self.device.handle(), &raw mut export_info);
        }
        if buffer_info.mtl_buffer.is_null() {
            None
        } else {
            Some(crate::metal::MtlBufferHandle::from_raw(
                buffer_info.mtl_buffer,
            ))
        }
    }
}
