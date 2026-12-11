// verification-level: V5
//! Acceptance tests for `L184.C`: `MoltenVK` driver detection and
//! `DeviceCaps::supports_aliased_storage_bindings` capability probing in
//! `crates/gpu-compute/src/vulkan/context/info.rs`.
//!
//! Covers:
//! 1. `vk::DriverId::MOLTENVK` detection across Apple Silicon and discrete-GPU Mac adapters.
//! 2. Fallback detection via `driver_name`, `driver_info`, `device_name`, and `VK_EXT_metal_objects`
//!    when `VK_KHR_driver_properties` leaves `driverID` unreported.
//! 3. Preservation of `supports_aliased_storage_bindings == true` on conformant native Vulkan ICDs
//!    (`RADV`, `Lavapipe`, `ANV`, `NVIDIA`, `Mali`, `PanVK`, `Adreno`, `Turnip`, `Honeykrisp`).
//! 4. Independent raw-`ash` `VkPhysicalDeviceDriverProperties` verification against live
//!    `Context::new()` and `Context::available_devices()` (on physical Vulkan GPU and `Lavapipe`).
//! 5. Live Vulkan two-stage `lm_head` `LoRA` compute parity through the
//!    `supports_aliased_storage_bindings == false` dedicated-scratch path with strict Metal
//!    sub-buffer aliasing rejection.
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::{
    any::Any,
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use ash::vk;
use gpu_compute::{
    BackendKind, BufferDesc, BufferRef, CommandRecorder, CommandStream, ComputeDevice,
    ComputeKernel, DeviceBuffer, DeviceCaps, DeviceError, Dispatch, KernelId, KernelSpec,
    ReadbackTicket, Stage, Submission, TypedBuffer,
    vulkan::{
        Context, Error as VkError, Feature,
        context::{
            info::{
                EXT_DRIVER_PROPERTIES, MOLTENVK_DRIVER_IDENTIFIER, VulkanDriverIdentity,
                vulkan_supports_aliased_storage_bindings,
            },
            load_entry,
        },
    },
};

const ENV_FLM_REQUIRE_GPU: &str = "FLM_REQUIRE_GPU";
const ENV_TRUTHY_ONE: &str = "1";
const TEST_APP_NAME: &std::ffi::CStr = c"test-l184c-moltenvk-aliasing";

const DRIVER_MOLTENVK_CANONICAL: &str = "MoltenVK";
const DRIVER_MOLTENVK_LOWER: &str = "moltenvk";
const DRIVER_MOLTENVK_VERSIONED: &str = "MOLTENVK-1.4.2";
const INFO_MOLTENVK_RELEASE: &str = "MoltenVK 0.2.2026 (Metal 3)";
const EMPTY_STR: &str = "";

const DEV_APPLE_M3_PRO: &str = "Apple M3 Pro";
const DEV_APPLE_A18_PRO: &str = "Apple A18 Pro";
const DEV_INTEL_MAC_AMD: &str = "AMD Radeon Pro 5500M";
const DEV_MOLTENVK_SUFFIXED: &str = "Apple M2 Max (MoltenVK)";
const DEV_ASAHI_HONEYKRISP: &str = "Apple M2 Pro (G14S C0)";
const DEV_AMD_RADV: &str = "AMD Radeon PRO W6400 (RADV NAVI24)";
const DEV_MESA_LAVAPIPE: &str = "llvmpipe (LLVM 19.1.7, 256 bits)";
const DEV_INTEL_ANV: &str = "Intel(R) Arc(TM) B580 Graphics (BMG G21)";
const DEV_NVIDIA: &str = "NVIDIA GeForce RTX 4090";
const DEV_ARM_MALI: &str = "Mali-G715-Immortalis MC11";
const DEV_MESA_PANVK: &str = "Mali-G610 (PanVK)";
const DEV_QUALCOMM_ADRENO: &str = "Adreno (TM) 750";
const DEV_MESA_TURNIP: &str = "Turnip Adreno (TM) 740";
const DEV_GENERIC_VK11: &str = "Generic Conformant Vulkan 1.1 GPU";

const DRIVER_RADV: &str = "radv";
const DRIVER_LAVAPIPE: &str = "llvmpipe";
const DRIVER_ANV: &str = "Intel open-source Mesa driver";
const DRIVER_NVIDIA: &str = "NVIDIA";
const DRIVER_MALI: &str = "Arm Mali Vulkan Driver";
const DRIVER_PANVK: &str = "panvk";
const DRIVER_ADRENO: &str = "Qualcomm Technologies Inc. Adreno Vulkan Driver";
const DRIVER_TURNIP: &str = "turnip Mesa driver";
const DRIVER_HONEYKRISP: &str = "Honeykrisp";
const INFO_MESA: &str = "Mesa 25.0.0";

const HIDDEN_DIM: u32 = 64;
const LORA_RANK: u32 = 16;
const VOCAB_SIZE: u32 = 96;
const LORA_SCALE: f32 = 0.25;
const PARITY_TOLERANCE: f32 = 1e-4;
const ARENA_ALIGN_ELEMS: usize = 64;

const LORA_A_WORKGROUP_SIZE: u32 = 16;
const LORA_B_WORKGROUP_SIZE: u32 = 32;

const WGSL_LORA_A: &str = include_str!("shaders/test_l184c_lora_a.tmpl.wgsl");
const WGSL_LORA_B_ADD: &str = include_str!("shaders/test_l184c_lora_b_add.tmpl.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LoraAParams {
    in_features: u32,
    rank: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LoraBParams {
    out_features: u32,
    rank: u32,
    scale: f32,
    pad: u32,
}

#[test]
fn moltenvk_driver_id_disables_aliased_storage_bindings() {
    assert_eq!(MOLTENVK_DRIVER_IDENTIFIER, DRIVER_MOLTENVK_LOWER);
    let cases = [
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MOLTENVK),
            DRIVER_MOLTENVK_CANONICAL,
            INFO_MOLTENVK_RELEASE,
            DEV_APPLE_M3_PRO,
            true,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MOLTENVK),
            DRIVER_MOLTENVK_CANONICAL,
            INFO_MOLTENVK_RELEASE,
            DEV_APPLE_A18_PRO,
            true,
        ),
        // Intel Mac discrete AMD adapter driven by MoltenVK, even if `driverName` is empty
        // and `VK_EXT_metal_objects` is absent.
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MOLTENVK),
            EMPTY_STR,
            EMPTY_STR,
            DEV_INTEL_MAC_AMD,
            false,
        ),
    ];

    for driver in cases {
        assert!(
            driver.is_moltenvk(),
            "DriverId::MOLTENVK case must be classified as MoltenVK: {driver:?}"
        );
        assert!(
            !vulkan_supports_aliased_storage_bindings(&driver),
            "MoltenVK must disable aliased storage bindings: {driver:?}"
        );
    }
}

#[test]
fn moltenvk_name_and_metal_objects_fallbacks_disable_aliased_bindings() {
    let fallback_cases = [
        VulkanDriverIdentity::new(
            None,
            DRIVER_MOLTENVK_CANONICAL,
            EMPTY_STR,
            DEV_APPLE_M3_PRO,
            false,
        ),
        VulkanDriverIdentity::new(
            None,
            DRIVER_MOLTENVK_LOWER,
            EMPTY_STR,
            DEV_APPLE_A18_PRO,
            false,
        ),
        VulkanDriverIdentity::new(
            None,
            DRIVER_MOLTENVK_VERSIONED,
            EMPTY_STR,
            DEV_INTEL_MAC_AMD,
            false,
        ),
        VulkanDriverIdentity::new(
            None,
            EMPTY_STR,
            INFO_MOLTENVK_RELEASE,
            DEV_APPLE_M3_PRO,
            false,
        ),
        VulkanDriverIdentity::new(None, EMPTY_STR, EMPTY_STR, DEV_MOLTENVK_SUFFIXED, false),
        VulkanDriverIdentity::new(None, EMPTY_STR, EMPTY_STR, DEV_APPLE_M3_PRO, true),
    ];

    for driver in fallback_cases {
        assert!(
            driver.is_moltenvk(),
            "MoltenVK fallback case must be recognized: {driver:?}"
        );
        assert!(
            !vulkan_supports_aliased_storage_bindings(&driver),
            "MoltenVK fallback case must disable aliased storage bindings: {driver:?}"
        );
    }
}

#[test]
fn conformant_native_vulkan_drivers_enable_aliased_storage_bindings() {
    let native_drivers = [
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MESA_RADV),
            DRIVER_RADV,
            INFO_MESA,
            DEV_AMD_RADV,
            false,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MESA_LLVMPIPE),
            DRIVER_LAVAPIPE,
            INFO_MESA,
            DEV_MESA_LAVAPIPE,
            false,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::INTEL_OPEN_SOURCE_MESA),
            DRIVER_ANV,
            INFO_MESA,
            DEV_INTEL_ANV,
            false,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::NVIDIA_PROPRIETARY),
            DRIVER_NVIDIA,
            EMPTY_STR,
            DEV_NVIDIA,
            false,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::ARM_PROPRIETARY),
            DRIVER_MALI,
            EMPTY_STR,
            DEV_ARM_MALI,
            false,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MESA_PANVK),
            DRIVER_PANVK,
            INFO_MESA,
            DEV_MESA_PANVK,
            false,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::QUALCOMM_PROPRIETARY),
            DRIVER_ADRENO,
            EMPTY_STR,
            DEV_QUALCOMM_ADRENO,
            false,
        ),
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MESA_TURNIP),
            DRIVER_TURNIP,
            INFO_MESA,
            DEV_MESA_TURNIP,
            false,
        ),
        // Native Linux Vulkan driver on Apple Silicon (not layered over Metal).
        VulkanDriverIdentity::new(
            Some(vk::DriverId::MESA_AGXV),
            DRIVER_HONEYKRISP,
            INFO_MESA,
            DEV_ASAHI_HONEYKRISP,
            false,
        ),
        // Pure Vulkan 1.1 ICD without VK_KHR_driver_properties or VK_EXT_metal_objects.
        VulkanDriverIdentity::new(None, EMPTY_STR, EMPTY_STR, DEV_GENERIC_VK11, false),
    ];

    for driver in native_drivers {
        assert!(
            !driver.is_moltenvk(),
            "native Vulkan driver must not be misclassified as MoltenVK: {driver:?}"
        );
        assert!(
            vulkan_supports_aliased_storage_bindings(&driver),
            "native Vulkan driver must preserve aliased storage bindings: {driver:?}"
        );
    }
}

fn require_or_open_vulkan_context() -> Option<Context> {
    let required = std::env::var(ENV_FLM_REQUIRE_GPU).is_ok_and(|v| v == ENV_TRUTHY_ONE);
    match Context::new() {
        Ok(ctx) => Some(ctx),
        Err(VkError::LoaderUnavailable(_) | VkError::NoDevice) if !required => None,
        Err(err) => {
            panic!("failed to initialize Vulkan Context (FLM_REQUIRE_GPU={required}): {err}")
        }
    }
}

struct RawDriverProbe {
    id: Option<vk::DriverId>,
    name: String,
    info: String,
    has_metal_objects: bool,
}

fn probe_raw_icd_driver(vendor_id: u32, device_id: u32, device_name: &str) -> RawDriverProbe {
    let entry = load_entry().expect("load Vulkan entry for independent probe");
    // SAFETY: `entry` is a valid loaded Vulkan entry point.
    let api_version = match unsafe { entry.try_enumerate_instance_version() } {
        Ok(Some(v)) if v >= vk::API_VERSION_1_3 => vk::API_VERSION_1_3,
        Ok(Some(v)) if v >= vk::API_VERSION_1_2 => vk::API_VERSION_1_2,
        _ => vk::API_VERSION_1_1,
    };
    let app_info = vk::ApplicationInfo::default()
        .application_name(TEST_APP_NAME)
        .api_version(api_version);
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    // SAFETY: `create_info` and `app_info` remain live across `create_instance`.
    let instance =
        unsafe { entry.create_instance(&create_info, None) }.expect("create probe Vulkan instance");

    let probe = {
        // SAFETY: `instance` was just created.
        let pds =
            unsafe { instance.enumerate_physical_devices() }.expect("enumerate physical devices");
        let matched = pds
            .into_iter()
            .find(|&pd| {
                // SAFETY: `pd` belongs to `instance`.
                let p = unsafe { instance.get_physical_device_properties(pd) };
                let pd_name = p
                    .device_name_as_c_str()
                    .expect("valid UTF-8/C deviceName")
                    .to_string_lossy();
                p.vendor_id == vendor_id && p.device_id == device_id && pd_name == device_name
            })
            .expect("match Context physical device in raw ICD enumeration");

        // SAFETY: `matched` belongs to `instance`.
        let props = unsafe { instance.get_physical_device_properties(matched) };
        // SAFETY: `matched` belongs to `instance`.
        let exts = unsafe { instance.enumerate_device_extension_properties(matched) }
            .expect("enumerate device extensions");
        let has_driver_ext = exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(EXT_DRIVER_PROPERTIES));
        let has_metal_objects = exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(gpu_compute::vulkan::EXT_METAL_OBJECTS));

        if props.api_version >= vk::API_VERSION_1_2 || has_driver_ext {
            let mut drv = vk::PhysicalDeviceDriverProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv);
            // SAFETY: `matched` belongs to `instance`, `drv` is stack-live.
            unsafe { instance.get_physical_device_properties2(matched, &mut props2) };
            RawDriverProbe {
                id: (drv.driver_id != vk::DriverId::default()).then_some(drv.driver_id),
                name: drv
                    .driver_name_as_c_str()
                    .expect("valid C driverName")
                    .to_string_lossy()
                    .into_owned(),
                info: drv
                    .driver_info_as_c_str()
                    .expect("valid C driverInfo")
                    .to_string_lossy()
                    .into_owned(),
                has_metal_objects,
            }
        } else {
            RawDriverProbe {
                id: None,
                name: String::new(),
                info: String::new(),
                has_metal_objects,
            }
        }
    };

    // SAFETY: No child handles were created from `instance`.
    unsafe { instance.destroy_instance(None) };
    probe
}

#[test]
fn live_vulkan_device_caps_match_raw_icd_driver_properties() {
    let Some(ctx) = require_or_open_vulkan_context() else {
        return;
    };
    let info = ctx.device_info();
    let raw = probe_raw_icd_driver(info.vendor_id, info.device_id, &info.name);
    assert_eq!(
        info.driver_id, raw.id,
        "probed driver_id must match raw ICD"
    );
    assert_eq!(
        info.driver_name, raw.name,
        "probed driver_name must match raw ICD"
    );
    assert_eq!(
        info.features.contains(Feature::METAL_OBJECTS),
        raw.has_metal_objects
    );

    let expected = vulkan_supports_aliased_storage_bindings(&VulkanDriverIdentity::new(
        raw.id,
        &raw.name,
        &raw.info,
        &info.name,
        raw.has_metal_objects,
    ));
    assert_eq!(
        ctx.caps().supports_aliased_storage_bindings,
        expected,
        "Context::caps().supports_aliased_storage_bindings mismatch for {} (driver={:?}/{:?})",
        info.name,
        info.driver_id,
        info.driver_name,
    );

    #[cfg(not(target_vendor = "apple"))]
    assert!(
        ctx.caps().supports_aliased_storage_bindings,
        "native non-Apple Vulkan driver {} ({:?} / {}) must report supports_aliased_storage_bindings == true",
        info.name,
        info.driver_id,
        info.driver_name,
    );

    let all_devices = Context::available_devices().expect("enumerate Context::available_devices");
    assert_ne!(all_devices.len(), 0);
    for dev in &all_devices {
        let dev_raw = probe_raw_icd_driver(dev.vendor_id, dev.device_id, &dev.name);
        let dev_expected = vulkan_supports_aliased_storage_bindings(&VulkanDriverIdentity::new(
            dev_raw.id,
            &dev_raw.name,
            &dev_raw.info,
            &dev.name,
            dev_raw.has_metal_objects,
        ));
        assert_eq!(dev.caps.supports_aliased_storage_bindings, dev_expected);
    }
}

/// Decorator turning off `supports_aliased_storage_bindings` on a live Vulkan [`Context`] and
/// rejecting any compute dispatch that binds the same underlying [`gpu_compute::BufferId`] more
/// than once.
#[derive(Debug)]
struct NonAliasingVulkanDevice {
    inner: Arc<dyn ComputeDevice>,
    caps: DeviceCaps,
    checked_dispatches: Arc<AtomicUsize>,
}

impl NonAliasingVulkanDevice {
    fn wrap(ctx: Context) -> Self {
        let mut caps = ctx.caps().clone();
        caps.supports_aliased_storage_bindings = false;
        Self {
            inner: Arc::new(ctx),
            caps,
            checked_dispatches: Arc::new(AtomicUsize::new(0)),
        }
    }
}

#[derive(Debug)]
struct NonAliasingRecorder {
    inner: Box<dyn CommandRecorder>,
    checked_dispatches: Arc<AtomicUsize>,
}

impl CommandRecorder for NonAliasingRecorder {
    fn dispatch(
        &mut self,
        kernel: &dyn ComputeKernel,
        grid: Dispatch,
        bindings: &[BufferRef<'_>],
        params: &[u8],
    ) -> Result<(), DeviceError> {
        let mut seen = HashSet::with_capacity(bindings.len());
        for (slot, binding) in bindings.iter().enumerate() {
            let addr = core::ptr::from_ref(binding.buffer).addr();
            if !seen.insert(addr) {
                return Err(DeviceError::Backend {
                    message: format!(
                        "slot {slot}: aliased storage buffer {addr:#x} rejected on MoltenVK path"
                    ),
                });
            }
        }
        self.checked_dispatches.fetch_add(1, Ordering::Relaxed);
        self.inner.dispatch(kernel, grid, bindings, params)
    }

    fn barrier(&mut self, src: Stage, dst: Stage) -> Result<(), DeviceError> {
        self.inner.barrier(src, dst)
    }

    fn copy(&mut self, src: BufferRef<'_>, dst: BufferRef<'_>) -> Result<(), DeviceError> {
        self.inner.copy(src, dst)
    }

    fn timestamp(&mut self, label: &str) -> Result<u32, DeviceError> {
        self.inner.timestamp(label)
    }

    fn submit(self: Box<Self>) -> Result<Box<dyn Submission>, DeviceError> {
        self.inner.submit()
    }
}

impl ComputeDevice for NonAliasingVulkanDevice {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn backend_kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn name(&self) -> &str {
        self.inner.name()
    }

    fn caps(&self) -> &DeviceCaps {
        &self.caps
    }

    fn alloc(&self, desc: &BufferDesc) -> Result<Arc<dyn DeviceBuffer>, DeviceError> {
        self.inner.alloc(desc)
    }

    fn compile(&self, spec: &KernelSpec<'_>) -> Result<Arc<dyn ComputeKernel>, DeviceError> {
        self.inner.compile(spec)
    }

    fn recorder(&self) -> Result<Box<dyn CommandRecorder>, DeviceError> {
        Ok(Box::new(NonAliasingRecorder {
            inner: self.inner.recorder()?,
            checked_dispatches: Arc::clone(&self.checked_dispatches),
        }))
    }

    fn enqueue_read(
        &self,
        buffer: &dyn DeviceBuffer,
        offset: usize,
        len: usize,
    ) -> Result<ReadbackTicket, DeviceError> {
        self.inner.enqueue_read(buffer, offset, len)
    }

    fn poll_read(&self, ticket: ReadbackTicket) -> Result<Option<Vec<u8>>, DeviceError> {
        self.inner.poll_read(ticket)
    }

    fn wait_read(&self, ticket: ReadbackTicket) -> Result<Vec<u8>, DeviceError> {
        self.inner.wait_read(ticket)
    }
}

#[test]
fn live_vulkan_non_aliased_lora_scratch_parity() {
    let Some(ctx) = require_or_open_vulkan_context() else {
        return;
    };
    let wrapped = Arc::new(NonAliasingVulkanDevice::wrap(ctx));
    let wrapped_clone = Arc::clone(&wrapped);
    let dev: Arc<dyn ComputeDevice> = wrapped_clone;
    assert!(!dev.caps().supports_aliased_storage_bindings);
    assert_eq!(dev.backend_kind(), BackendKind::Vulkan);

    let hidden = HIDDEN_DIM as usize;
    let rank = LORA_RANK as usize;
    let vocab = VOCAB_SIZE as usize;

    let seq_f32 = |n: usize, freq: f32, amp: f32, cosine: bool| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let idx = u16::try_from(i).expect("test sequence index fits in u16");
                let x = f32::from(idx) * freq;
                (if cosine { x.cos() } else { x.sin() }) * amp
            })
            .collect()
    };
    let host_x = seq_f32(hidden, 0.13, 1.0, false);
    let host_a = seq_f32(rank * hidden, 0.07, 0.2, true);
    let host_b = seq_f32(vocab * rank, 0.11, 0.3, false);
    let host_base_logits = seq_f32(vocab, 0.19, 1.0, true);

    let mut expected_mid = vec![0.0_f32; rank];
    for r in 0..rank {
        let mut acc = 0.0_f32;
        for k in 0..hidden {
            acc += host_x[k] * host_a[r * hidden + k];
        }
        expected_mid[r] = acc;
    }
    let mut expected_logits = host_base_logits.clone();
    for v in 0..vocab {
        let mut acc = 0.0_f32;
        for r in 0..rank {
            acc += expected_mid[r] * host_b[v * rank + r];
        }
        expected_logits[v] += acc * LORA_SCALE;
    }

    let kernel_a = dev
        .compile(&KernelSpec::new(KernelId::new("l184c_lora_a"), WGSL_LORA_A))
        .expect("compile lora_a kernel");
    let kernel_b = dev
        .compile(&KernelSpec::new(
            KernelId::new("l184c_lora_b_add"),
            WGSL_LORA_B_ADD,
        ))
        .expect("compile lora_b_add kernel");
    let down_weights_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &host_a).expect("lora_a");
    let up_weights_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &host_b).expect("lora_b");
    let out_logits =
        TypedBuffer::<f32>::storage_from(dev.as_ref(), &host_base_logits).expect("logits");

    let params_a = LoraAParams {
        in_features: HIDDEN_DIM,
        rank: LORA_RANK,
    };
    let params_b = LoraBParams {
        out_features: VOCAB_SIZE,
        rank: LORA_RANK,
        scale: LORA_SCALE,
        pad: 0,
    };

    // Gate R: sub-allocating `final_normed` (read) and `lora_scratch` (read_write) out of one
    // arena buffer must be rejected by the MoltenVK aliasing guard.
    let align_elems = usize::try_from(dev.caps().min_storage_buffer_offset_alignment.div_euclid(4))
        .unwrap_or(ARENA_ALIGN_ELEMS)
        .max(ARENA_ALIGN_ELEMS);
    let lora_offset = hidden.div_ceil(align_elems) * align_elems;
    let shared_arena =
        TypedBuffer::<f32>::storage(dev.as_ref(), lora_offset + align_elems).expect("arena");
    let aliased_normed = shared_arena.sub_view(0..hidden).expect("normed sub_view");
    let aliased_lora = shared_arena
        .sub_view(lora_offset..lora_offset + rank)
        .expect("lora sub_view");
    let mut bad_stream =
        CommandStream::recording(Arc::clone(&dev)).expect("create aliased command stream");
    let alias_err = bad_stream.dispatch_with(
        kernel_a.as_ref(),
        Dispatch::x(1),
        &[&aliased_normed, &down_weights_buf, &aliased_lora],
        bytemuck::bytes_of(&params_a),
    );
    assert!(
        alias_err.is_err(),
        "aliased sub-views of one arena must be rejected when validating MoltenVK rules"
    );

    // Dedicated per-region scratch selected when `!caps().supports_aliased_storage_bindings`
    // passes without aliasing and matches the CPU reference.
    let (final_normed_buf, lora_scratch_buf) = if dev.caps().supports_aliased_storage_bindings {
        (aliased_normed, aliased_lora)
    } else {
        (
            TypedBuffer::<f32>::storage_from(dev.as_ref(), &host_x)
                .expect("dedicated final_normed"),
            TypedBuffer::<f32>::storage(dev.as_ref(), rank).expect("dedicated lora_scratch"),
        )
    };
    assert_ne!(
        Arc::as_ptr(final_normed_buf.device_buffer()).addr(),
        Arc::as_ptr(lora_scratch_buf.device_buffer()).addr()
    );

    let mut cmd = CommandStream::recording(Arc::clone(&dev)).expect("create command stream");
    cmd.dispatch_with(
        kernel_a.as_ref(),
        Dispatch::x(LORA_RANK.div_ceil(LORA_A_WORKGROUP_SIZE)),
        &[&final_normed_buf, &down_weights_buf, &lora_scratch_buf],
        bytemuck::bytes_of(&params_a),
    )
    .expect("dispatch lora_a with dedicated scratch");
    cmd.barrier_compute()
        .expect("barrier between lora_a and lora_b");
    cmd.dispatch_with(
        kernel_b.as_ref(),
        Dispatch::x(VOCAB_SIZE.div_ceil(LORA_B_WORKGROUP_SIZE)),
        &[&lora_scratch_buf, &up_weights_buf, &out_logits],
        bytemuck::bytes_of(&params_b),
    )
    .expect("dispatch lora_b_add with dedicated scratch");
    cmd.submit_and_wait()
        .expect("submit and wait non-aliased LoRA head dispatches");

    assert_eq!(wrapped.checked_dispatches.load(Ordering::Relaxed), 2);
    let mut gpu_logits = vec![0.0_f32; vocab];
    out_logits
        .read_into(&mut gpu_logits)
        .expect("read back GPU logits");
    let max_diff = gpu_logits
        .iter()
        .zip(&expected_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < PARITY_TOLERANCE,
        "non-aliased Vulkan lm_head LoRA parity failed on {}: max_diff={max_diff}",
        dev.name()
    );
}
