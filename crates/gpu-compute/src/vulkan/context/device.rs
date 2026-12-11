//! Vulkan entry loading, instance creation, logical device and queue creation.

use std::ffi::c_char;

use ash::{Device, Entry, Instance, vk};

use super::{
    Submit,
    features::{
        EXT_COOPERATIVE_MATRIX, EXT_EXTERNAL_MEMORY_HOST, EXT_MEMORY_PRIORITY, EXT_METAL_OBJECTS,
        EXT_SHADER_INTEGER_DOT_PRODUCT, Feature,
    },
    info::{properties, query_supported_features},
};
use crate::vulkan::{Error, Result};

pub(crate) struct CreatedDevice {
    pub(crate) device: Device,
    pub(crate) enabled_features: Feature,
    pub(crate) has_memory_budget: bool,
    pub(crate) has_memory_priority: bool,
    pub(crate) has_host_query_reset: bool,
    pub(crate) transfer_queue: Option<vk::Queue>,
    pub(crate) transfer_queue_family: Option<u32>,
    pub(crate) has_dedicated_transfer_queue: bool,
}

/// Returns `true` if the platform Vulkan loader (`libvulkan` or `libMoltenVK`) can be loaded.
#[must_use]
pub fn is_loader_available() -> bool {
    match load_entry() {
        Ok(_entry) => true,
        Err(err) => {
            tracing::trace!(error = %err, "Vulkan loader unavailable");
            false
        }
    }
}

/// Loads the platform Vulkan entry point, trying system loaders and known platform candidate locations.
///
/// # Errors
///
/// Returns [`Error::LoaderUnavailable`] if no platform Vulkan loader library can be opened.
pub fn load_entry() -> Result<Entry> {
    static CACHED_ENTRY: std::sync::OnceLock<Entry> = std::sync::OnceLock::new();
    static INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if let Some(entry) = CACHED_ENTRY.get() {
        return Ok(entry.clone());
    }
    // Serialize first-time initialization: `configure_moltenvk_env` mutates the process
    // environment (`VK_ICD_FILENAMES`), which must never race with another thread's loader
    // reading it during `vkCreateInstance` (a driverless instance yields null instance-level
    // function pointers and ash panics on `vkEnumeratePhysicalDevices`).
    let _guard = INIT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = CACHED_ENTRY.get() {
        return Ok(entry.clone());
    }
    let entry = load_entry_uncached()?;
    Ok(CACHED_ENTRY.get_or_init(|| entry).clone())
}

fn load_entry_uncached() -> Result<Entry> {
    #[cfg(target_vendor = "apple")]
    configure_moltenvk_env();

    // SAFETY: Loading the platform Vulkan loader is inherently unsafe; failures are
    // reported as `LoadingError` rather than aborting.
    match unsafe { Entry::load() } {
        Ok(entry) => Ok(entry),
        Err(err) => {
            #[cfg(target_vendor = "apple")]
            {
                for path in apple_loader_candidates() {
                    if !path.exists() {
                        continue;
                    }
                    // SAFETY: The path was just verified to exist.
                    match unsafe { Entry::load_from(&path) } {
                        Ok(entry) => return Ok(entry),
                        Err(candidate_err) => {
                            tracing::debug!(
                                "failed to load Vulkan library from '{}': {candidate_err}",
                                path.display()
                            );
                        }
                    }
                }
            }
            Err(Error::LoaderUnavailable(err))
        }
    }
}

#[cfg(target_vendor = "apple")]
const ENV_GPU_COMPUTE_MOLTENVK_PATH: &str = "GPU_COMPUTE_MOLTENVK_PATH";
#[cfg(target_vendor = "apple")]
const ENV_LEGACY_MOLTENVK_PATH: &str = "FLM_MOLTENVK_PATH";
#[cfg(target_vendor = "apple")]
const ENV_VULKAN_SDK: &str = "VULKAN_SDK";
#[cfg(target_vendor = "apple")]
const ENV_HOME: &str = "HOME";
#[cfg(target_vendor = "apple")]
const APPLE_EXE_REL_LOADER_PATHS: &[&str] = &[
    "libMoltenVK.dylib",
    "../Frameworks/libMoltenVK.dylib",
    "../lib/libMoltenVK.dylib",
];
#[cfg(target_vendor = "apple")]
const APPLE_CWD_REL_LOADER_PATHS: &[&str] = &[
    "app/build/native/libMoltenVK.dylib",
    "build/native/libMoltenVK.dylib",
    "target/release/libMoltenVK.dylib",
    "target/debug/libMoltenVK.dylib",
];
#[cfg(target_vendor = "apple")]
const APPLE_HOME_REL_LOADER_PATHS: &[&str] = &[
    ".cache/gpu-compute/moltenvk/libMoltenVK.dylib",
    "Library/Caches/gpu-compute/moltenvk/libMoltenVK.dylib",
    ".cache/flm/moltenvk/libMoltenVK.dylib",
    "Library/Caches/flm/moltenvk/libMoltenVK.dylib",
];
#[cfg(target_vendor = "apple")]
const APPLE_LOADER_PATHS: &[&str] = &[
    "/opt/homebrew/lib/libMoltenVK.dylib",
    "/usr/local/lib/libMoltenVK.dylib",
    "/opt/local/lib/libMoltenVK.dylib",
    "/opt/homebrew/lib/libvulkan.dylib",
    "/usr/local/lib/libvulkan.dylib",
];

#[cfg(target_vendor = "apple")]
fn apple_loader_candidates() -> Vec<std::path::PathBuf> {
    let mut candidates = Vec::new();
    if let Some(custom) =
        std::env::var_os(ENV_GPU_COMPUTE_MOLTENVK_PATH).filter(|val| !val.is_empty())
    {
        candidates.push(std::path::PathBuf::from(custom));
    }
    if let Some(legacy) = std::env::var_os(ENV_LEGACY_MOLTENVK_PATH).filter(|val| !val.is_empty()) {
        tracing::warn!("FLM_MOLTENVK_PATH is deprecated; set GPU_COMPUTE_MOLTENVK_PATH instead");
        candidates.push(std::path::PathBuf::from(legacy));
    }
    if let Some(sdk) = std::env::var_os(ENV_VULKAN_SDK) {
        let sdk_dir = std::path::PathBuf::from(sdk);
        candidates.push(sdk_dir.join("lib/libMoltenVK.dylib"));
        candidates.push(sdk_dir.join("macOS/lib/libMoltenVK.dylib"));
        candidates.push(sdk_dir.join("lib/libvulkan.dylib"));
    }
    match std::env::current_exe() {
        Ok(exe) => {
            if let Some(exe_dir) = exe.parent() {
                for rel in APPLE_EXE_REL_LOADER_PATHS {
                    candidates.push(exe_dir.join(rel));
                }
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "Failed to query current_exe for MoltenVK candidate paths");
        }
    }
    match std::env::current_dir() {
        Ok(cwd) => {
            for rel in APPLE_CWD_REL_LOADER_PATHS {
                candidates.push(cwd.join(rel));
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "Failed to query current_dir for MoltenVK candidate paths");
        }
    }
    if let Some(home) = std::env::var_os(ENV_HOME) {
        let home_dir = std::path::PathBuf::from(home);
        for rel in APPLE_HOME_REL_LOADER_PATHS {
            candidates.push(home_dir.join(rel));
        }
    }
    for sys_path in APPLE_LOADER_PATHS {
        candidates.push(std::path::PathBuf::from(sys_path));
    }
    candidates
}

#[cfg(target_vendor = "apple")]
const APPLE_ICD_PATHS: &[&str] = &[
    "/opt/homebrew/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json",
    "/usr/local/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json",
    "/opt/homebrew/share/vulkan/icd.d/MoltenVK_icd.json",
    "/usr/local/share/vulkan/icd.d/MoltenVK_icd.json",
];

#[cfg(target_vendor = "apple")]
const ENV_VK_ICD_FILENAMES: &str = "VK_ICD_FILENAMES";

/// Points the Vulkan loader at a system MoltenVK ICD when the caller has not chosen one.
///
/// `MVK_CONFIG_PREFILL_METAL_COMMAND_BUFFERS` is deliberately left at MoltenVK's default (off).
/// Immediate encoding measured no prefill or decode throughput gain on Apple M1 Pro, still
/// executes recordings that are later abandoned through `vkResetCommandBuffer`, and holds one of
/// the queue's 64 `MTLCommandBuffer`s for every begun command buffer.
#[cfg(target_vendor = "apple")]
fn configure_moltenvk_env() {
    if std::env::var_os(ENV_VK_ICD_FILENAMES).is_some() {
        return;
    }
    for path in APPLE_ICD_PATHS {
        if std::path::Path::new(path).exists() {
            // SAFETY: Vulkan initialisation happens before any GPU work, and the
            // variable is only set when the user has not provided their own.
            unsafe { std::env::set_var(ENV_VK_ICD_FILENAMES, path) };
            return;
        }
    }
}

#[cfg(target_os = "windows")]
const ENV_VK_ICD_FILENAMES: &str = "VK_ICD_FILENAMES";
#[cfg(target_os = "windows")]
const ENV_PROGRAM_FILES: &str = "ProgramFiles";
#[cfg(target_os = "windows")]
const ENV_PROGRAM_FILES_X86: &str = "ProgramFiles(x86)";
#[cfg(target_os = "windows")]
const SWIFTSHADER_ICD_FILENAME: &str = "vk_swiftshader_icd.json";
#[cfg(target_os = "windows")]
const WINDOWS_SWIFTSHADER_SEARCH_SUBDIRS: &[&[&str]] = &[
    &["Google", "Chrome", "Application"],
    &["Microsoft", "Edge", "Application"],
];

#[cfg(target_os = "windows")]
static SWIFTSHADER_CONFIGURED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(target_os = "windows")]
fn try_configure_windows_swiftshader_icd() -> bool {
    static CONFIG_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if SWIFTSHADER_CONFIGURED.load(std::sync::atomic::Ordering::SeqCst) {
        return true;
    }
    let _guard = CONFIG_MUTEX
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if SWIFTSHADER_CONFIGURED.load(std::sync::atomic::Ordering::SeqCst) {
        return true;
    }
    if std::env::var_os(ENV_VK_ICD_FILENAMES).is_some() {
        SWIFTSHADER_CONFIGURED.store(true, std::sync::atomic::Ordering::SeqCst);
        return true;
    }
    for env_key in [ENV_PROGRAM_FILES, ENV_PROGRAM_FILES_X86] {
        let Some(base_os) = std::env::var_os(env_key) else {
            continue;
        };
        let base_dir = std::path::PathBuf::from(base_os);
        for rel_parts in WINDOWS_SWIFTSHADER_SEARCH_SUBDIRS {
            let mut app_dir = base_dir.clone();
            for part in *rel_parts {
                app_dir.push(part);
            }
            let direct_candidate = app_dir.join(SWIFTSHADER_ICD_FILENAME);
            if direct_candidate.is_file() {
                // SAFETY: Used only as a fallback when no hardware Vulkan ICD is registered.
                unsafe { std::env::set_var(ENV_VK_ICD_FILENAMES, &direct_candidate) };
                SWIFTSHADER_CONFIGURED.store(true, std::sync::atomic::Ordering::SeqCst);
                return true;
            }
            let entries = match std::fs::read_dir(&app_dir) {
                Ok(rd) => rd,
                Err(err) => {
                    tracing::trace!(
                        error = %err,
                        dir = %app_dir.display(),
                        "skipping absent browser Application dir"
                    );
                    continue;
                }
            };
            for entry_res in entries {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        tracing::trace!(error = %err, "skipping unreadable dir entry");
                        continue;
                    }
                };
                let candidate = entry.path().join(SWIFTSHADER_ICD_FILENAME);
                if candidate.is_file() {
                    // SAFETY: Used only as a fallback when no hardware Vulkan ICD is registered.
                    unsafe { std::env::set_var(ENV_VK_ICD_FILENAMES, &candidate) };
                    SWIFTSHADER_CONFIGURED.store(true, std::sync::atomic::Ordering::SeqCst);
                    return true;
                }
            }
        }
    }
    false
}

pub(crate) fn create_instance(
    entry: &Entry,
    app_name: &str,
    extra_extensions: &[&'static std::ffi::CStr],
) -> Result<Instance> {
    let app_name = std::ffi::CString::new(app_name).map_err(|_err| Error::InvalidAppName)?;
    // SAFETY: Entry is loaded and valid.
    let api_version = match unsafe { entry.try_enumerate_instance_version() } {
        Ok(Some(version)) if version >= vk::make_api_version(0, 1, 3, 0) => {
            vk::make_api_version(0, 1, 3, 0)
        }
        Ok(Some(version)) if version >= vk::make_api_version(0, 1, 2, 0) => {
            vk::make_api_version(0, 1, 2, 0)
        }
        _ => vk::make_api_version(0, 1, 1, 0),
    };

    let app_info = vk::ApplicationInfo::default()
        .application_name(&app_name)
        .application_version(0)
        .engine_name(c"gpu-compute")
        .engine_version(0)
        .api_version(api_version);

    // SAFETY: `entry` is a valid loaded Vulkan entry point; querying global instance
    // extension properties (`layer_name = None`) has no additional preconditions.
    let available_exts = match unsafe { entry.enumerate_instance_extension_properties(None) } {
        Ok(exts) => exts,
        Err(err) => {
            tracing::warn!(%err, "failed to enumerate Vulkan instance extension properties");
            Vec::new()
        }
    };
    let has_ext = |target: &std::ffi::CStr| {
        available_exts
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(target))
    };

    #[cfg(target_vendor = "apple")]
    let (mut extensions, flags) = {
        let mut exts = Vec::<*const c_char>::new();
        let mut flags = vk::InstanceCreateFlags::empty();
        if has_ext(ash::khr::portability_enumeration::NAME) {
            exts.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        if has_ext(ash::khr::get_physical_device_properties2::NAME) {
            exts.push(ash::khr::get_physical_device_properties2::NAME.as_ptr());
        }
        (exts, flags)
    };
    #[cfg(not(target_vendor = "apple"))]
    let (mut extensions, flags) = (
        Vec::<*const c_char>::new(),
        vk::InstanceCreateFlags::empty(),
    );

    for ext in extra_extensions {
        if has_ext(ext) && !extensions.contains(&ext.as_ptr()) {
            extensions.push(ext.as_ptr());
        }
    }

    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&extensions)
        .flags(flags);

    // SAFETY: `create_info` and all borrowed data outlive the call.
    match unsafe { entry.create_instance(&create_info, None) } {
        Ok(inst) => Ok(inst),
        #[cfg(target_os = "windows")]
        Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) if try_configure_windows_swiftshader_icd() => {
            // SAFETY: `create_info` and all borrowed data outlive the call.
            Ok(unsafe { entry.create_instance(&create_info, None)? })
        }
        Err(err) => Err(err.into()),
    }
}

/// Selects the preferred compute queue family index from `families`, favoring dedicated
/// async-compute (`COMPUTE` without `GRAPHICS`) over shared `GFX` queues.
#[must_use]
pub fn select_compute_family_index(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    // Prefer a dedicated async-compute queue family (`COMPUTE` without `GRAPHICS`, such as
    // `AMD_IP_COMPUTE` on RDNA/GCN) so long ML dispatches do not share the desktop compositor
    // `GFX` ring or inherit its 2.0s display TDR timeout on Linux `amdgpu` / Windows WDDM.
    let dedicated_compute = families
        .iter()
        .zip(0u32..)
        .find(|(f, _)| {
            f.queue_count > 0
                && f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
        })
        .map(|(_, index)| index);
    dedicated_compute.or_else(|| {
        families
            .iter()
            .zip(0u32..)
            .find(|(f, _)| f.queue_count > 0 && f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|(_, index)| index)
    })
}

pub(crate) fn compute_queue_family(instance: &Instance, pd: vk::PhysicalDevice) -> Result<u32> {
    // SAFETY: `pd` is a valid physical device of this instance.
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    select_compute_family_index(&families).ok_or(Error::NoComputeQueue)
}

/// Planned primary compute and secondary/transfer queue assignment derived from Vulkan queue families.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueuePlan {
    /// Selected primary compute queue family index.
    pub compute_family: u32,
    /// Number of hardware queues requested from `compute_family` (`1` or `2`).
    pub compute_queue_count: u32,
    /// Selected secondary/transfer queue family index, if concurrent async execution is available.
    pub transfer_family: Option<u32>,
    /// `true` when `transfer_family` is a distinct queue family from `compute_family`.
    pub is_dedicated: bool,
}

/// Pure Single Source of Truth mapping `families` and `primary_compute` onto [`QueuePlan`].
///
/// Shared by both `create_device` and `device_info` so `DeviceInfo` always
/// reports the exact `transfer_queue_family` and `has_async_transfer` flags instantiated on the
/// logical `VkDevice`.
#[must_use]
pub fn plan_queues_from_families(
    families: &[vk::QueueFamilyProperties],
    primary_compute: u32,
) -> QueuePlan {
    let primary_is_non_graphics = families
        .get(primary_compute as usize)
        .is_some_and(|f| !f.queue_flags.contains(vk::QueueFlags::GRAPHICS));
    let compute_count = families
        .get(primary_compute as usize)
        .map_or(1, |f| f.queue_count);
    // Prefer a second non-graphics `TRANSFER | COMPUTE` family first; if `primary_compute` is
    // already a multi-queue non-graphics compute engine (e.g. `AMD_IP_COMPUTE` with 4 queues),
    // use its second hardware queue rather than spilling secondary compute onto `GFX`.
    let non_gfx_secondary = (0_u32..)
        .zip(families.iter())
        .find(|&(i_u32, f)| {
            i_u32 != primary_compute
                && f.queue_flags
                    .contains(vk::QueueFlags::TRANSFER | vk::QueueFlags::COMPUTE)
                && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                && f.queue_count > 0
        })
        .map(|(i_u32, _)| i_u32);
    let any_secondary = (0_u32..)
        .zip(families.iter())
        .find(|&(i_u32, f)| {
            i_u32 != primary_compute
                && f.queue_flags
                    .contains(vk::QueueFlags::TRANSFER | vk::QueueFlags::COMPUTE)
                && f.queue_count > 0
        })
        .map(|(i_u32, _)| i_u32);
    let dedicated_transfer = if primary_is_non_graphics && compute_count >= 2 {
        non_gfx_secondary
    } else {
        non_gfx_secondary.or(any_secondary)
    };

    if let Some(transfer_family) = dedicated_transfer {
        QueuePlan {
            compute_family: primary_compute,
            compute_queue_count: 1,
            transfer_family: Some(transfer_family),
            is_dedicated: true,
        }
    } else if compute_count >= 2 {
        QueuePlan {
            compute_family: primary_compute,
            compute_queue_count: 2,
            transfer_family: Some(primary_compute),
            is_dedicated: false,
        }
    } else {
        QueuePlan {
            compute_family: primary_compute,
            compute_queue_count: 1,
            transfer_family: None,
            is_dedicated: false,
        }
    }
}

fn plan_queues(instance: &Instance, pd: vk::PhysicalDevice, primary_compute: u32) -> QueuePlan {
    // SAFETY: pd is valid.
    let families = unsafe { instance.get_physical_device_queue_family_properties(pd) };
    plan_queues_from_families(&families, primary_compute)
}

fn resolve_device_extensions(
    available: &[vk::ExtensionProperties],
    required_features: Feature,
    supported_features: Feature,
) -> (Vec<*const c_char>, bool, bool) {
    let has_ext = |target: &std::ffi::CStr| {
        available
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(target))
    };

    let mut extensions: Vec<*const c_char> = Vec::new();
    let portability = c"VK_KHR_portability_subset";
    if has_ext(portability) {
        extensions.push(portability.as_ptr());
    }

    let has_memory_budget = has_ext(c"VK_EXT_memory_budget");
    if has_memory_budget {
        extensions.push(c"VK_EXT_memory_budget".as_ptr());
    }
    let has_memory_priority = has_ext(EXT_MEMORY_PRIORITY);
    if has_memory_priority {
        extensions.push(EXT_MEMORY_PRIORITY.as_ptr());
    }
    if has_ext(c"VK_KHR_timeline_semaphore") {
        extensions.push(c"VK_KHR_timeline_semaphore".as_ptr());
    }
    if has_ext(c"VK_EXT_subgroup_size_control") {
        extensions.push(c"VK_EXT_subgroup_size_control".as_ptr());
    }
    if supported_features.contains(Feature::F16) {
        if has_ext(c"VK_KHR_shader_float16_int8") {
            extensions.push(c"VK_KHR_shader_float16_int8".as_ptr());
        }
        if has_ext(c"VK_KHR_16bit_storage") {
            extensions.push(c"VK_KHR_16bit_storage".as_ptr());
        }
    }
    if required_features.contains(Feature::BUFFER_DEVICE_ADDRESS) {
        if has_ext(c"VK_KHR_buffer_device_address") {
            extensions.push(c"VK_KHR_buffer_device_address".as_ptr());
        } else if has_ext(c"VK_EXT_buffer_device_address") {
            extensions.push(c"VK_EXT_buffer_device_address".as_ptr());
        }
    }
    if required_features.contains(Feature::EXTERNAL_MEMORY_HOST)
        && supported_features.contains(Feature::EXTERNAL_MEMORY_HOST)
        && has_ext(EXT_EXTERNAL_MEMORY_HOST)
    {
        extensions.push(EXT_EXTERNAL_MEMORY_HOST.as_ptr());
    }
    if supported_features.contains(Feature::INTEGER_DOT_PRODUCT)
        && has_ext(EXT_SHADER_INTEGER_DOT_PRODUCT)
    {
        extensions.push(EXT_SHADER_INTEGER_DOT_PRODUCT.as_ptr());
    }
    if supported_features.contains(Feature::METAL_OBJECTS) && has_ext(EXT_METAL_OBJECTS) {
        extensions.push(EXT_METAL_OBJECTS.as_ptr());
    }
    if supported_features.contains(Feature::COOPERATIVE_MATRIX) && has_ext(EXT_COOPERATIVE_MATRIX) {
        extensions.push(EXT_COOPERATIVE_MATRIX.as_ptr());
    }

    (extensions, has_memory_budget, has_memory_priority)
}

fn resolve_device_features(
    supported_features: Feature,
    required_features: Feature,
    has_memory_budget: bool,
    has_memory_priority: bool,
    available: &[vk::ExtensionProperties],
) -> (vk::PhysicalDeviceFeatures, Feature) {
    let has_ext = |target: &std::ffi::CStr| {
        available
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(target))
    };

    let mut device_features = vk::PhysicalDeviceFeatures::default();
    if supported_features.contains(Feature::INT64) {
        device_features.shader_int64 = vk::TRUE;
    }

    let mut enabled_features = supported_features
        & (Feature::TIMESTAMPS
            | Feature::ATOMICS
            | Feature::SUBGROUPS
            | Feature::INTEGER_DOT_PRODUCT
            | Feature::METAL_OBJECTS
            | Feature::COOPERATIVE_MATRIX);
    if has_memory_budget {
        enabled_features |= Feature::MEMORY_BUDGET;
    }
    if has_memory_priority {
        enabled_features |= Feature::MEMORY_PRIORITY;
    }
    if has_ext(c"VK_KHR_timeline_semaphore")
        && supported_features.contains(Feature::TIMELINE_SEMAPHORES)
    {
        enabled_features |= Feature::TIMELINE_SEMAPHORES;
    }
    if device_features.shader_int64 == vk::TRUE {
        enabled_features |= Feature::INT64;
    }
    if supported_features.contains(Feature::F16) {
        enabled_features |= Feature::F16;
    }
    if required_features.contains(Feature::BUFFER_DEVICE_ADDRESS)
        && supported_features.contains(Feature::BUFFER_DEVICE_ADDRESS)
    {
        enabled_features |= Feature::BUFFER_DEVICE_ADDRESS;
    }
    if required_features.contains(Feature::EXTERNAL_MEMORY_HOST)
        && supported_features.contains(Feature::EXTERNAL_MEMORY_HOST)
    {
        enabled_features |= Feature::EXTERNAL_MEMORY_HOST;
    }

    (device_features, enabled_features)
}

/// Returns `true` when `extensions` contains a NUL-terminated C string matching `target`
/// by **byte contents** rather than raw pointer identity (unmerged string literals in debug
/// builds can have distinct addresses for identical names).
///
/// # Safety
///
/// Every pointer in `extensions` must be non-null and point to a valid NUL-terminated C string
/// alive for the duration of the call.
unsafe fn ext_list_contains(extensions: &[*const c_char], target: &std::ffi::CStr) -> bool {
    let wanted = target.to_bytes();
    extensions.iter().any(|&ptr| {
        if ptr.is_null() {
            return false;
        }
        // SAFETY: Guaranteed non-null NUL-terminated C string by caller contract.
        unsafe { std::ffi::CStr::from_ptr(ptr) }.to_bytes() == wanted
    })
}

/// Removes any entries in `extensions` whose NUL-terminated contents equal `target`.
///
/// # Safety
///
/// Every pointer in `extensions` must be non-null and point to a valid NUL-terminated C string
/// alive for the duration of the call.
unsafe fn ext_list_remove(extensions: &mut Vec<*const c_char>, target: &std::ffi::CStr) {
    let wanted = target.to_bytes();
    extensions.retain(|&ptr| {
        if ptr.is_null() {
            return false;
        }
        // SAFETY: Guaranteed non-null NUL-terminated C string by caller contract.
        unsafe { std::ffi::CStr::from_ptr(ptr) }.to_bytes() != wanted
    });
}

pub(crate) fn create_device(
    instance: &Instance,
    pd: vk::PhysicalDevice,
    queue_family: u32,
    required_features: Feature,
    extra_extensions: &[&'static std::ffi::CStr],
) -> Result<CreatedDevice> {
    let plan = plan_queues(instance, pd, queue_family);

    let prio_single = [1.0_f32];
    let prio_double = [1.0_f32, 1.0_f32];
    let queue_infos = if plan.is_dedicated {
        let t_idx = plan.transfer_family.unwrap_or(queue_family);
        vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(plan.compute_family)
                .queue_priorities(&prio_single),
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(t_idx)
                .queue_priorities(&prio_single),
        ]
    } else if plan.compute_queue_count >= 2 {
        vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(plan.compute_family)
                .queue_priorities(&prio_double),
        ]
    } else {
        vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(plan.compute_family)
                .queue_priorities(&prio_single),
        ]
    };

    // SAFETY: `pd` is a valid physical device of this instance.
    let available = unsafe { instance.enumerate_device_extension_properties(pd)? };
    let props = properties(instance, pd);
    let (supported_features, _subgroup_size) =
        query_supported_features(instance, pd, &available, &props.limits);

    if !supported_features.contains(required_features) {
        let missing = required_features - supported_features;
        return Err(Error::UnsupportedFeature(missing));
    }

    let (mut extensions, has_memory_budget, ext_has_memory_priority) =
        resolve_device_extensions(&available, required_features, supported_features);
    let ext_host_query_reset = available
        .iter()
        .any(|e| e.extension_name_as_c_str() == Ok(c"VK_EXT_host_query_reset"));
    let can_query_host_query_reset =
        props.api_version >= vk::API_VERSION_1_2 || ext_host_query_reset;
    if props.api_version < vk::API_VERSION_1_2 && ext_host_query_reset {
        // SAFETY: All pointers in `extensions` are static NUL-terminated C string literals.
        if !unsafe { ext_list_contains(&extensions, c"VK_EXT_host_query_reset") } {
            extensions.push(c"VK_EXT_host_query_reset".as_ptr());
        }
    }
    for ext in extra_extensions {
        let is_avail = available
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(*ext));
        // SAFETY: All pointers in `extensions` are static NUL-terminated C string literals.
        if is_avail && !unsafe { ext_list_contains(&extensions, ext) } {
            extensions.push(ext.as_ptr());
        }
    }

    let mut query_sg_ctrl = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut query_mem_priority = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut query_host_reset = vk::PhysicalDeviceHostQueryResetFeatures::default();
    let mut query_feat2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut query_sg_ctrl);
    if ext_has_memory_priority {
        query_feat2 = query_feat2.push_next(&mut query_mem_priority);
    }
    if can_query_host_query_reset {
        query_feat2 = query_feat2.push_next(&mut query_host_reset);
    }
    // SAFETY: `pd` is a valid physical device of `instance`.
    unsafe {
        instance.get_physical_device_features2(pd, &mut query_feat2);
    }
    let has_memory_priority =
        ext_has_memory_priority && query_mem_priority.memory_priority == vk::TRUE;
    if ext_has_memory_priority && !has_memory_priority {
        // SAFETY: All pointers in `extensions` are static NUL-terminated C string literals.
        unsafe { ext_list_remove(&mut extensions, EXT_MEMORY_PRIORITY) };
    }
    let has_host_query_reset =
        can_query_host_query_reset && query_host_reset.host_query_reset == vk::TRUE;
    if props.api_version < vk::API_VERSION_1_2 && ext_host_query_reset && !has_host_query_reset {
        // SAFETY: All pointers in `extensions` are static NUL-terminated C string literals.
        unsafe { ext_list_remove(&mut extensions, c"VK_EXT_host_query_reset") };
    }
    let (device_features, enabled_features) = resolve_device_features(
        supported_features,
        required_features,
        has_memory_budget,
        has_memory_priority,
        &available,
    );
    // SAFETY: All pointers in `extensions` are static NUL-terminated C string literals.
    let has_subgroup_size_control =
        unsafe { ext_list_contains(&extensions, c"VK_EXT_subgroup_size_control") }
            && query_sg_ctrl.subgroup_size_control == vk::TRUE;

    let mut float16_features = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut storage_16bit_features = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut timeline_features = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut bda_features = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    let mut int_dot_features = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
    let mut memory_priority_features = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
    let mut subgroup_ctrl_features = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut host_query_reset_features = vk::PhysicalDeviceHostQueryResetFeatures::default();

    let mut create_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_infos)
        .enabled_extension_names(&extensions)
        .enabled_features(&device_features);

    if enabled_features.contains(Feature::F16) {
        float16_features.shader_float16 = vk::TRUE;
        storage_16bit_features.storage_buffer16_bit_access = vk::TRUE;
        create_info = create_info
            .push_next(&mut float16_features)
            .push_next(&mut storage_16bit_features);
    }
    if enabled_features.contains(Feature::TIMELINE_SEMAPHORES) {
        timeline_features.timeline_semaphore = vk::TRUE;
        create_info = create_info.push_next(&mut timeline_features);
    }
    if enabled_features.contains(Feature::BUFFER_DEVICE_ADDRESS) {
        bda_features.buffer_device_address = vk::TRUE;
        create_info = create_info.push_next(&mut bda_features);
    }
    if enabled_features.contains(Feature::INTEGER_DOT_PRODUCT) {
        int_dot_features.shader_integer_dot_product = vk::TRUE;
        create_info = create_info.push_next(&mut int_dot_features);
    }
    if has_memory_priority {
        memory_priority_features.memory_priority = vk::TRUE;
        create_info = create_info.push_next(&mut memory_priority_features);
    }
    if has_subgroup_size_control {
        subgroup_ctrl_features.subgroup_size_control = vk::TRUE;
        subgroup_ctrl_features.compute_full_subgroups = query_sg_ctrl.compute_full_subgroups;
        create_info = create_info.push_next(&mut subgroup_ctrl_features);
    }
    if has_host_query_reset {
        host_query_reset_features.host_query_reset = vk::TRUE;
        create_info = create_info.push_next(&mut host_query_reset_features);
    }

    // SAFETY: All borrowed data outlives the call and `queue_family` was validated.
    let device = unsafe { instance.create_device(pd, &create_info, None)? };

    let transfer_queue = if plan.is_dedicated {
        let t_idx = plan.transfer_family.unwrap_or(queue_family);
        // SAFETY: Dedicated transfer queue family index was verified and requested at index 0.
        Some(unsafe { device.get_device_queue(t_idx, 0) })
    } else if plan.compute_queue_count >= 2 {
        // SAFETY: Compute queue family was created with at least 2 queues, index 1 is valid.
        Some(unsafe { device.get_device_queue(plan.compute_family, 1) })
    } else {
        None
    };

    Ok(CreatedDevice {
        device,
        enabled_features,
        has_memory_budget,
        has_memory_priority,
        has_host_query_reset,
        transfer_queue,
        transfer_queue_family: plan.transfer_family,
        has_dedicated_transfer_queue: plan.is_dedicated,
    })
}

pub(crate) fn maybe_create_serial_timeline_semaphore(
    device: &Device,
    info: &super::info::DeviceInfo,
) -> Option<vk::Semaphore> {
    if !info.enabled_features.contains(Feature::TIMELINE_SEMAPHORES) {
        return None;
    }
    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let create_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
    // SAFETY: `device` is valid and `TIMELINE_SEMAPHORES` is enabled.
    match unsafe { device.create_semaphore(&create_info, None) } {
        Ok(sem) => Some(sem),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "Failed to create Vulkan serial timeline semaphore; continuing without serial semaphore"
            );
            None
        }
    }
}

/// Allocates the command pool, command buffer and fence reused by every dispatch.
pub(crate) fn create_submit(device: &Device, queue_family: u32) -> Result<Submit> {
    // SAFETY: `queue_family` was requested during device creation with one queue.
    let queue = unsafe { device.get_device_queue(queue_family, 0) };

    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(queue_family)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: The device and queue family index are valid.
    let pool = unsafe { device.create_command_pool(&pool_info, None)? };

    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: The pool was just created.
    let command_buffer = match unsafe { device.allocate_command_buffers(&alloc_info) } {
        Ok(buffers) => {
            if let Some(buf) = buffers.into_iter().next() {
                buf
            } else {
                // SAFETY: Only the pool exists at this point.
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(Error::Vulkan(vk::Result::ERROR_INITIALIZATION_FAILED));
            }
        }
        Err(e) => {
            // SAFETY: Only the pool exists at this point.
            unsafe { device.destroy_command_pool(pool, None) };
            return Err(e.into());
        }
    };

    // SAFETY: The device is valid; the fence starts unsignalled.
    let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
        Ok(fence) => fence,
        Err(e) => {
            // SAFETY: Destroying the pool also frees the command buffer above.
            unsafe { device.destroy_command_pool(pool, None) };
            return Err(e.into());
        }
    };

    Ok(Submit {
        queue,
        pool,
        command_buffer,
        fence,
        serial_semaphore: None,
        last_serial_value: 0,
        last_waited_transfer_serial: 0,
    })
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use ash::vk;

    use super::{
        QueuePlan, ext_list_contains, ext_list_remove, plan_queues_from_families,
        select_compute_family_index,
    };
    use crate::vulkan::context::info::planned_transfer_queue_info;

    fn qfp(flags: vk::QueueFlags, queue_count: u32) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties::default()
            .queue_flags(flags)
            .queue_count(queue_count)
    }

    #[test]
    fn extension_list_compares_bytes_not_raw_pointer_identity() {
        let s1 = CString::new("VK_EXT_subgroup_size_control").expect("valid CString");
        let s2 = CString::new("VK_KHR_timeline_semaphore").expect("valid CString");
        let target = CString::new("VK_EXT_subgroup_size_control").expect("valid CString");
        assert_ne!(
            s1.as_ptr(),
            target.as_ptr(),
            "test requires distinct heap addresses"
        );

        let mut exts = vec![s1.as_ptr(), s2.as_ptr()];
        // SAFETY: Both pointers reference live NUL-terminated `CString` allocations above.
        assert!(unsafe { ext_list_contains(&exts, &target) });
        // SAFETY: Same live pointers remain valid while removing.
        unsafe { ext_list_remove(&mut exts, &target) };
        // SAFETY: Remaining pointer in `exts` is `s2`, still alive.
        assert!(!unsafe { ext_list_contains(&exts, &target) });
        assert_eq!(exts.len(), 1);
    }

    #[test]
    fn queue_plan_matches_device_info_on_radv_navi24_topology() {
        // Exact AMD Radeon Pro W6400 (RADV NAVI24) queue family layout:
        // - family 0: GRAPHICS | COMPUTE | TRANSFER | SPARSE_BINDING x1
        // - family 1: COMPUTE | TRANSFER | SPARSE_BINDING x4
        // - family 2: VIDEO_DECODE_KHR x1
        // - family 3: SPARSE_BINDING x1
        let families = [
            qfp(
                vk::QueueFlags::GRAPHICS
                    | vk::QueueFlags::COMPUTE
                    | vk::QueueFlags::TRANSFER
                    | vk::QueueFlags::SPARSE_BINDING,
                1,
            ),
            qfp(
                vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER | vk::QueueFlags::SPARSE_BINDING,
                4,
            ),
            qfp(vk::QueueFlags::VIDEO_DECODE_KHR, 1),
            qfp(vk::QueueFlags::SPARSE_BINDING, 1),
        ];

        let primary = select_compute_family_index(&families);
        assert_eq!(primary, Some(1));

        let plan = plan_queues_from_families(&families, 1);
        assert_eq!(
            plan,
            QueuePlan {
                compute_family: 1,
                compute_queue_count: 2,
                transfer_family: Some(1),
                is_dedicated: false,
            }
        );
        assert_eq!(
            planned_transfer_queue_info(&families),
            (plan.transfer_family, true)
        );
    }

    #[test]
    fn queue_plan_matches_device_info_on_single_queue_software_topology() {
        let families = [qfp(
            vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
            1,
        )];

        assert_eq!(select_compute_family_index(&families), Some(0));
        let plan = plan_queues_from_families(&families, 0);
        assert_eq!(
            plan,
            QueuePlan {
                compute_family: 0,
                compute_queue_count: 1,
                transfer_family: None,
                is_dedicated: false,
            }
        );
        assert_eq!(planned_transfer_queue_info(&families), (None, false));
    }

    #[test]
    fn queue_plan_prefers_second_non_graphics_compute_transfer_family() {
        let families = [
            qfp(
                vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
                1,
            ),
            qfp(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, 4),
            qfp(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, 2),
        ];

        assert_eq!(select_compute_family_index(&families), Some(1));
        let plan = plan_queues_from_families(&families, 1);
        assert_eq!(
            plan,
            QueuePlan {
                compute_family: 1,
                compute_queue_count: 1,
                transfer_family: Some(2),
                is_dedicated: true,
            }
        );
        assert_eq!(planned_transfer_queue_info(&families), (Some(2), true));
    }

    #[test]
    fn queue_plan_falls_back_to_graphics_family_when_async_compute_has_one_queue() {
        let families = [
            qfp(
                vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
                1,
            ),
            qfp(vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER, 1),
        ];

        assert_eq!(select_compute_family_index(&families), Some(1));
        let plan = plan_queues_from_families(&families, 1);
        assert_eq!(
            plan,
            QueuePlan {
                compute_family: 1,
                compute_queue_count: 1,
                transfer_family: Some(0),
                is_dedicated: true,
            }
        );
        assert_eq!(planned_transfer_queue_info(&families), (Some(0), true));
    }

    #[test]
    fn queue_plan_reports_none_when_no_compute_family_exists() {
        let families = [
            qfp(vk::QueueFlags::TRANSFER, 2),
            qfp(vk::QueueFlags::COMPUTE, 0),
        ];

        assert_eq!(select_compute_family_index(&families), None);
        assert_eq!(planned_transfer_queue_info(&families), (None, false));
    }
}
