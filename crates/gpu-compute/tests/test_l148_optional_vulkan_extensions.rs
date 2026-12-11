// verification-level: V5
//! Acceptance test for `L148.E.1`: probing the optional `VK_NV_cooperative_matrix2` and
//! `VK_KHR_shader_bfloat16` device extensions (`docs/design/llama_cpp_parity.md` §2.2, §2.6).
//!
//! The list→bits step lives in the pure [`extension_list_features`] so it is exercised here with
//! mocked extension name lists and no device. The real-device test compares the probed
//! `DeviceCaps` bits against an **independent reference**: the raw device extension list
//! enumerated straight from the ICD through `ash`, matched to the context's physical device by
//! name / vendor / device id. A hard-coded "CPU ICD ⇒ both absent" expectation is deliberately
//! not used — Mesa `26.1` `llvmpipe` (`api_version 1.4.354`) advertises both extensions.
//!
//! `Gate R`: making [`extension_list_features`] ignore its input (return `Feature::NONE`) fails
//! [`extension_list_features_flips_each_optional_bit`] and, on an ICD advertising either
//! extension, [`real_device_probe_matches_raw_icd_extension_list`].
#![cfg(test)]
#![cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]

use std::ffi::{CStr, c_char};

use ash::vk;
use gpu_compute::vulkan::{
    Context, Feature,
    context::{
        features::{
            EXT_COOPERATIVE_MATRIX, EXT_COOPERATIVE_MATRIX2, EXT_SHADER_BFLOAT16,
            FEATURE_NAME_COOPERATIVE_MATRIX2, FEATURE_NAME_SHADER_BFLOAT16,
        },
        info::{EXTENSION_LIST_FEATURES, extension_list_features},
    },
};

/// Extension names a driver may advertise that must never set any optional bit.
const UNRELATED_EXTENSIONS: [&CStr; 3] = [
    c"VK_KHR_swapchain",
    c"VK_KHR_shader_float16_int8",
    c"VK_NV_cooperative_matrix",
];

/// The two optional extensions under test, paired with the bit each must flip.
const OPTIONAL_EXTENSIONS: [(&CStr, Feature); 2] = [
    (EXT_COOPERATIVE_MATRIX2, Feature::COOPERATIVE_MATRIX2),
    (EXT_SHADER_BFLOAT16, Feature::SHADER_BFLOAT16),
];

#[test]
fn extension_list_features_flips_each_optional_bit() {
    // Lacking every name: neither bit is set.
    let absent = extension_list_features(UNRELATED_EXTENSIONS);
    assert!(
        !absent.contains(Feature::COOPERATIVE_MATRIX2),
        "COOPERATIVE_MATRIX2 must be clear without VK_NV_cooperative_matrix2, got {absent}"
    );
    assert!(
        !absent.contains(Feature::SHADER_BFLOAT16),
        "SHADER_BFLOAT16 must be clear without VK_KHR_shader_bfloat16, got {absent}"
    );

    // Containing exactly one name: exactly that bit is set, the other stays clear.
    for (present_name, present_bit) in OPTIONAL_EXTENSIONS {
        let names = [
            UNRELATED_EXTENSIONS[0],
            present_name,
            UNRELATED_EXTENSIONS[1],
        ];
        let feat = extension_list_features(names);
        assert!(
            feat.contains(present_bit),
            "{present_name:?} must set {present_bit}, got {feat}"
        );
        for (other_name, other_bit) in OPTIONAL_EXTENSIONS {
            if other_name != present_name {
                assert!(
                    !feat.contains(other_bit),
                    "{present_name:?} must not set {other_bit}, got {feat}"
                );
            }
        }
    }

    // Containing both names: both bits are set and named in the rendered feature list.
    let both = extension_list_features([EXT_COOPERATIVE_MATRIX2, EXT_SHADER_BFLOAT16]);
    assert!(both.contains(Feature::COOPERATIVE_MATRIX2 | Feature::SHADER_BFLOAT16));
    let names = both.names();
    assert!(
        names.contains(&FEATURE_NAME_COOPERATIVE_MATRIX2),
        "{names:?}"
    );
    assert!(names.contains(&FEATURE_NAME_SHADER_BFLOAT16), "{names:?}");
}

#[test]
fn extension_list_features_keeps_khr_cooperative_matrix_independent() {
    // The KHR bit must neither imply nor be implied by the NV bit.
    let khr_only = extension_list_features([EXT_COOPERATIVE_MATRIX]);
    assert!(khr_only.contains(Feature::COOPERATIVE_MATRIX));
    assert!(!khr_only.contains(Feature::COOPERATIVE_MATRIX2));

    let nv_only = extension_list_features([EXT_COOPERATIVE_MATRIX2]);
    assert!(nv_only.contains(Feature::COOPERATIVE_MATRIX2));
    assert!(!nv_only.contains(Feature::COOPERATIVE_MATRIX));
}

#[test]
fn extension_list_table_bits_are_distinct_and_named() {
    // Every table row maps a distinct name to a distinct single bit that `names()` can render.
    for (idx, (name, bit)) in EXTENSION_LIST_FEATURES.iter().enumerate() {
        assert_eq!(bit.0.count_ones(), 1, "{name:?} must map to a single bit");
        assert_eq!(
            bit.names().len(),
            1,
            "{name:?} bit must have a feature name"
        );
        for (other_name, other_bit) in EXTENSION_LIST_FEATURES.iter().skip(idx + 1) {
            assert_ne!(name, other_name, "duplicate extension name in table");
            assert!(
                !bit.intersects(*other_bit),
                "{name:?} and {other_name:?} share a bit"
            );
        }
    }
    let all_names: Vec<&CStr> = EXTENSION_LIST_FEATURES.iter().map(|(n, _)| *n).collect();
    let all_bits = extension_list_features(all_names);
    for (name, bit) in EXTENSION_LIST_FEATURES {
        assert!(
            all_bits.contains(bit),
            "{name:?} missing from full-list probe"
        );
    }
}

/// Raw ICD extension names of one physical device, enumerated without going through
/// `gpu_compute`'s probe so they serve as an independent reference for it.
struct RawIcdDevice {
    name: String,
    vendor_id: u32,
    device_id: u32,
    extension_names: Vec<std::ffi::CString>,
}

impl RawIcdDevice {
    fn has(&self, name: &CStr) -> bool {
        self.extension_names
            .iter()
            .any(|ext| ext.as_c_str() == name)
    }
}

use gpu_compute::vulkan::context::load_entry;

/// Enumerates every physical device the loader exposes, straight through `ash`.
fn enumerate_raw_icd_devices() -> Result<Vec<RawIcdDevice>, Box<dyn std::error::Error>> {
    let entry = load_entry()?;
    #[cfg(target_vendor = "apple")]
    let (extensions, flags) = {
        // SAFETY: entry is a valid Vulkan loader Entry; querying instance extension properties is read-only.
        let available_exts = unsafe { entry.enumerate_instance_extension_properties(None) }?;
        let has_ext = |target: &CStr| {
            available_exts
                .iter()
                .any(|e| e.extension_name_as_c_str() == Ok(target))
        };
        let mut flags = vk::InstanceCreateFlags::empty();
        let mut extensions = Vec::<*const c_char>::new();
        if has_ext(ash::khr::portability_enumeration::NAME) {
            extensions.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        if has_ext(ash::khr::get_physical_device_properties2::NAME) {
            extensions.push(ash::khr::get_physical_device_properties2::NAME.as_ptr());
        }
        (extensions, flags)
    };
    #[cfg(not(target_vendor = "apple"))]
    let (extensions, flags) = (
        Vec::<*const c_char>::new(),
        vk::InstanceCreateFlags::empty(),
    );
    let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
    let create_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .flags(flags)
        .enabled_extension_names(&extensions);
    // SAFETY: `create_info` is a valid instance description.
    let instance = unsafe { entry.create_instance(&create_info, None)? };
    let enumerate = || -> Result<Vec<RawIcdDevice>, Box<dyn std::error::Error>> {
        // SAFETY: `instance` is alive for the whole closure.
        let physical_devices = unsafe { instance.enumerate_physical_devices()? };
        let mut out = Vec::with_capacity(physical_devices.len());
        for pd in physical_devices {
            // SAFETY: `pd` came from `enumerate_physical_devices` on this instance.
            let props = unsafe { instance.get_physical_device_properties(pd) };
            // SAFETY: as above.
            let exts = unsafe { instance.enumerate_device_extension_properties(pd)? };
            let extension_names = exts
                .iter()
                .map(|ext| ext.extension_name_as_c_str().map(CStr::to_owned))
                .collect::<Result<Vec<_>, _>>()?;
            let name = props.device_name_as_c_str()?.to_string_lossy().into_owned();
            out.push(RawIcdDevice {
                name,
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                extension_names,
            });
        }
        Ok(out)
    };
    let result = enumerate();
    // SAFETY: nothing derived from `instance` outlives this point; `out` holds owned copies.
    unsafe { instance.destroy_instance(None) };
    result
}

#[test]
fn real_device_probe_matches_raw_icd_extension_list() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new()?;
    let info = ctx.device_info();

    // `DeviceCaps` is derived from the probed `Feature` set on every device.
    assert_eq!(
        info.caps.supports_cooperative_matrix2,
        info.features.contains(Feature::COOPERATIVE_MATRIX2),
        "supports_cooperative_matrix2 must mirror Feature::COOPERATIVE_MATRIX2 ({})",
        info.features
    );
    assert_eq!(
        info.caps.supports_shader_bfloat16,
        info.features.contains(Feature::SHADER_BFLOAT16),
        "supports_shader_bfloat16 must mirror Feature::SHADER_BFLOAT16 ({})",
        info.features
    );

    // Independent reference: the ICD's own extension list for the same physical device.
    let raw_devices = enumerate_raw_icd_devices()?;
    let raw = raw_devices
        .iter()
        .find(|d| {
            d.name == info.name && d.vendor_id == info.vendor_id && d.device_id == info.device_id
        })
        .ok_or_else(|| {
            format!(
                "context device {:?} (vendor {:#x}, device {:#x}) not found among raw ICD devices {:?}",
                info.name,
                info.vendor_id,
                info.device_id,
                raw_devices.iter().map(|d| &d.name).collect::<Vec<_>>()
            )
        })?;

    assert_eq!(
        info.caps.supports_cooperative_matrix2,
        raw.has(EXT_COOPERATIVE_MATRIX2),
        "{}: supports_cooperative_matrix2 must equal the ICD advertising {EXT_COOPERATIVE_MATRIX2:?}",
        info.name
    );
    assert_eq!(
        info.caps.supports_shader_bfloat16,
        raw.has(EXT_SHADER_BFLOAT16),
        "{}: supports_shader_bfloat16 must equal the ICD advertising {EXT_SHADER_BFLOAT16:?}",
        info.name
    );
    // Every list-only bit in the probe table agrees with the raw list, not just the two new ones.
    for (ext_name, bit) in EXTENSION_LIST_FEATURES {
        assert_eq!(
            info.features.contains(bit),
            raw.has(ext_name),
            "{}: {bit} must equal the ICD advertising {ext_name:?}",
            info.name
        );
    }
    Ok(())
}
