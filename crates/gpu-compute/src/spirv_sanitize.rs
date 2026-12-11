//! SPIR-V word-stream layout normalization and Khronos `VUID-StandaloneSpirv-None-10684`
//! conformance auditing (`L192.B`, closing `L188.M(d)`).
//!
//! Re-exports the canonical zero-dependency normalizer and auditors from
//! [`wgsl_tmpl::build_support::spirv_sanitize`] and provides a copy-on-write adapter for borrowed
//! SPIR-V slices (such as build-time pre-baked modules passed to Vulkan `vkCreateShaderModule`).

#![forbid(unsafe_code)]

use std::borrow::Cow;

pub use wgsl_tmpl::build_support::spirv_sanitize::{
    DECORATION_ARRAY_STRIDE, DECORATION_MATRIX_STRIDE, DECORATION_OFFSET, SPIRV_HEADER_WORDS,
    STORAGE_CLASS_FUNCTION, STORAGE_CLASS_PHYSICAL_STORAGE_BUFFER, STORAGE_CLASS_PRIVATE,
    STORAGE_CLASS_PUSH_CONSTANT, STORAGE_CLASS_STORAGE_BUFFER, STORAGE_CLASS_UNIFORM,
    STORAGE_CLASS_WORKGROUP, SpirvSanitizeError, audit_no_non_explicit_layout_decorations,
    audit_no_workgroup_layout_decorations, strip_workgroup_array_strides,
};

/// Returns `words` borrowed with zero allocation when it already satisfies
/// [`audit_no_non_explicit_layout_decorations`], or clones and normalizes it with
/// [`strip_workgroup_array_strides`] otherwise.
///
/// # Errors
///
/// Returns [`SpirvSanitizeError`] if `words` requires normalization and is malformed.
pub fn normalize_spirv_words_cow(words: &[u32]) -> Result<Cow<'_, [u32]>, SpirvSanitizeError> {
    match audit_no_non_explicit_layout_decorations(words) {
        Ok(()) => Ok(Cow::Borrowed(words)),
        Err(violations) => {
            tracing::trace!(
                violations = violations.len(),
                "SPIR-V workgroup layout audit detected decorations to strip"
            );
            let mut owned = words.to_vec();
            let changes = strip_workgroup_array_strides(&mut owned)?;
            if changes > 0 {
                tracing::trace!(changes, "stripped SPIR-V workgroup layout decorations");
            }
            Ok(Cow::Owned(owned))
        }
    }
}
