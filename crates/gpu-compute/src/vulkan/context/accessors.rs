//! Public raw-handle and diagnostic accessor methods on [`super::Context`].

use ash::{Device, Entry, Instance, vk};

use super::Context;

impl Context {
    /// Escape hatch: the raw [`ash::Entry`] this context was loaded from.
    #[must_use]
    pub fn raw_entry(&self) -> &Entry {
        &self.inner.entry
    }

    /// Escape hatch: the raw [`ash::Instance`].
    #[must_use]
    pub fn raw_instance(&self) -> &Instance {
        &self.inner.instance
    }

    /// Escape hatch: the raw [`ash::Device`].
    #[must_use]
    pub fn raw_device(&self) -> &Device {
        &self.inner.device
    }

    /// Escape hatch: the raw `VkPhysicalDevice`.
    #[must_use]
    pub fn raw_physical_device(&self) -> vk::PhysicalDevice {
        self.inner.physical_device
    }

    /// Escape hatch: the index of the compute queue family in use.
    #[must_use]
    pub fn queue_family_index(&self) -> u32 {
        self.inner.queue_family
    }

    /// Escape hatch: the primary compute queue in use.
    #[must_use]
    pub fn compute_queue(&self) -> vk::Queue {
        self.inner.compute_queue
    }

    /// Returns the dedicated or concurrent transfer queue, if available.
    #[must_use]
    pub fn transfer_queue(&self) -> Option<vk::Queue> {
        self.inner.transfer_queue
    }

    /// Returns the queue family index of the transfer queue, if available.
    #[must_use]
    pub fn transfer_queue_family_index(&self) -> Option<u32> {
        self.inner.transfer_queue_family
    }

    /// Returns whether the transfer queue family is dedicated (physically separate from compute).
    #[must_use]
    pub fn has_dedicated_transfer_queue(&self) -> bool {
        self.inner.has_dedicated_transfer_queue
    }

    /// Returns the standard capabilities and execution limits of this device.
    #[must_use]
    pub fn caps(&self) -> &crate::caps::DeviceCaps {
        &self.inner.info.caps
    }

    /// Returns the detected hardware GPU architecture (`L142.B.1`).
    #[must_use]
    pub fn architecture(&self) -> crate::caps::GpuArchitecture {
        self.inner.info.caps.architecture
    }

    /// Returns the kernel execution tuning parameters (`L142.B.1`).
    #[must_use]
    pub fn kernel_tuning(&self) -> crate::caps::KernelTuning {
        self.inner.info.caps.kernel_tuning
    }

    /// Returns the device memory budget and current usage via `VK_EXT_memory_budget`,
    /// or `None` if the device/driver does not support or enable this extension.
    #[must_use]
    pub fn memory_budget(&self) -> Option<crate::vulkan::limits::MemoryBudgetReport> {
        if !self.inner.has_memory_budget {
            return None;
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        // SAFETY: `physical_device` belongs to `self.inner.instance`.
        unsafe {
            self.inner
                .instance
                .get_physical_device_memory_properties2(self.inner.physical_device, &mut props2);
        }
        let mem_props = props2.memory_properties;
        let Ok(count) = usize::try_from(mem_props.memory_heap_count) else {
            return None;
        };
        let mut total_device_memory = 0u64;
        let mut available_device_memory = 0u64;
        let mut total_device_usage = 0u64;
        let mut heaps = Vec::with_capacity(count);

        for i in 0..count {
            let Some(heap) = mem_props.memory_heaps.get(i) else {
                break;
            };
            let is_device_local = heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            let Some(budget) = budget_props.heap_budget.get(i).copied() else {
                break;
            };
            let Some(usage) = budget_props.heap_usage.get(i).copied() else {
                break;
            };
            let avail = budget.saturating_sub(usage);
            if is_device_local {
                total_device_memory = total_device_memory.saturating_add(budget);
                available_device_memory = available_device_memory.saturating_add(avail);
                total_device_usage = total_device_usage.saturating_add(usage);
            }
            let Ok(heap_index) = u32::try_from(i) else {
                break;
            };
            heaps.push(crate::vulkan::limits::HeapBudget {
                heap_index,
                budget,
                usage,
                is_device_local,
            });
        }

        Some(crate::vulkan::limits::MemoryBudgetReport {
            total_device_memory,
            available_device_memory,
            total_device_usage,
            heaps,
            is_integrated: self.inner.info.kind == super::DeviceKind::Integrated,
        })
    }

    /// Returns `true` if `VK_EXT_memory_priority` is enabled on the device (`L89.E.1`, `L180.D`).
    #[must_use]
    pub fn has_memory_priority(&self) -> bool {
        self.inner.has_memory_priority
    }

    /// Returns `true` if `VK_EXT_subgroup_size_control` is supported on the physical device (`L188.I`).
    #[must_use]
    pub fn supports_subgroup_size_control(&self) -> bool {
        self.inner
            .info
            .features
            .contains(super::Feature::SUBGROUP_SIZE_CONTROL)
    }

    /// Returns the default [`crate::device::MemoryPriority`] used for new Vulkan buffer allocations.
    #[must_use]
    pub fn default_memory_priority(&self) -> crate::device::MemoryPriority {
        self.inner.default_memory_priority()
    }

    /// Sets the default [`crate::device::MemoryPriority`] used for subsequent Vulkan buffer allocations.
    pub fn set_default_memory_priority(&self, priority: crate::device::MemoryPriority) {
        self.inner.set_default_memory_priority(priority);
    }

    /// Returns the number of `vkAllocateMemory` calls issued with `priority` on this device (`L180.D`).
    #[must_use]
    pub fn memory_priority_alloc_count(&self, priority: crate::device::MemoryPriority) -> u64 {
        self.inner.memory_priority_alloc_count(priority)
    }

    /// Returns the cumulative bytes passed to `vkAllocateMemory` with `priority` on this device (`L180.D`).
    #[must_use]
    pub fn memory_priority_alloc_bytes(&self, priority: crate::device::MemoryPriority) -> u64 {
        self.inner.memory_priority_alloc_bytes(priority)
    }

    /// Returns the number of `vkAllocateMemory` calls that chained `VkMemoryPriorityAllocateInfoEXT` (`L180.D`).
    #[must_use]
    pub fn memory_priority_hw_chained_count(&self) -> u64 {
        self.inner
            .memory_priority_hw_chained
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns the latest timeline serial signaled on the primary compute queue.
    #[must_use]
    pub fn compute_serial_value(&self) -> u64 {
        self.inner
            .last_compute_serial
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Returns the latest timeline serial signaled on the secondary transfer queue.
    #[must_use]
    pub fn transfer_serial_value(&self) -> u64 {
        self.inner
            .last_transfer_serial
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Returns the most recent transfer timeline serial waited on by the primary compute queue (`L180.D`).
    #[must_use]
    pub fn compute_waited_transfer_serial(&self) -> u64 {
        self.inner
            .submit
            .lock()
            .map_or(0, |submit| submit.last_waited_transfer_serial)
    }

    /// Returns staging-pool double-buffering telemetry `(slot_count, per_slot_submits, pipelined_overlaps)` (`L180.D`).
    #[must_use]
    pub fn staging_pool_telemetry(&self) -> crate::vulkan::buffer::staging::StagingPoolTelemetry {
        crate::vulkan::buffer::staging::staging_pool_telemetry(&self.inner)
    }
}
